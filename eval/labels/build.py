"""Build the labelled cases for judge validation from one eval run (spec §4 Labelled cases, AC-5).

    python -m eval.labels.build --run-id ID [--runs-dir runs] [--questions PATH] [--out-dir eval/labels] [--force]

Reads `runs/eval-<id>/results.jsonl` and joins each line to its question. `real` cases are picked by a fixed
rule over question ids (per category, ordered by a hash of the id, taken round-robin across categories) and
never read a judge verdict. Perturbations of real answers are made in code, without a model call:

- `wrong_value`: an expected value replaced by a nearby wrong one.
- `stale_value`: an expected value replaced by the forbidden one (superseded and near-duplicate questions).
- `unsupported_claim`: an extra claim found in no shown source, cited to a shown chunk.
- `decoy_as_contrast`: the correct answer plus a sentence naming the forbidden value as the old or other one.
- `false_refusal`: an answerable question answered with the no-answer text.
- `partial_multi`: one fact's sentence dropped from a multi-fact answer (any one fact, tried last to first; up
  to two cases per answer, each dropping a different fact). Every other kind takes one case per answer.
- `correct_paraphrase`: the facts and citations kept, the wording rebuilt from templates.

A refusal question's `expected_facts` is `[[<no-answer text>]]`: the expected answer is the refusal.
Writes `cases.yaml` (`{run_id, built_at, cases}`), `cases_blind.yaml` (a list with only `id`, `question`,
`expected_facts`, `forbidden`, `sources`, `answer`, shuffled; `id` = `c-` + 8 hex of an HMAC under a random key
that is not stored) and an empty `human.yaml`. Refuses to overwrite cases that already have labels unless
`--force`, because new blind ids orphan them.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import random
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from app import config
from app.answer import CITATION_RE, no_answer_text
from eval.common import load_questions
from eval.labels import BLIND_FIELDS, LABELS_DIR, PERTURBATIONS

MIN_REAL = 28
MIN_TOTAL = 64
MIN_PER_KIND = {kind: 4 for kind in PERTURBATIONS} | {"unsupported_claim": 8}
TARGET_PER_KIND = {
    "wrong_value": 6, "stale_value": 5, "unsupported_claim": 9, "decoy_as_contrast": 5,
    "false_refusal": 6, "partial_multi": 5, "correct_paraphrase": 6,
}
PER_BASE = {"partial_multi": 2}
LABELLED_FILES = ("labeller_a.yaml", "labeller_b.yaml", "judge.yaml")

UNSUPPORTED_CLAIMS = [
    "Exceptions need written sign-off from the regional director within 48 hours",
    "The rule was introduced after an external audit in 2024",
    "Contractors are exempt from this requirement",
    "Any breach is reported to the board every quarter",
    "The limit doubles during the December peak period",
    "A second approver from Legal is also required",
    "Staff who miss the deadline lose the entitlement for the rest of the year",
    "The figure is reviewed every six months by the Safety Committee",
    "Requests submitted at weekends are processed the following Tuesday",
    "Managers can waive it for up to three employees per team",
]
CONTRASTS_SHOWN = [
    "Don't confuse it with {f}, which is the figure in the other document.",
    "The {f} figure that also appears in the sources is not the one asked about.",
    "A similar document gives {f}, but that applies elsewhere.",
]
CONTRASTS_OLD = [
    "The earlier figure of {f} no longer applies.",
    "It used to be {f} before the current version.",
    "This replaces the previous {f}.",
]
PARAPHRASES = [
    "Based on {title}, the answer is {facts} {cites}.",
    "The documents state {facts} {cites}.",
    "Short answer: {facts} {cites}.",
    "It is {facts}, according to {title} {cites}.",
    "You're looking at {facts} {cites}.",
    "The figure given is {facts} {cites}.",
]
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class BuildError(RuntimeError):
    """Not enough usable answers for a required case kind; the message names it."""


# --- inputs -------------------------------------------------------------------------------------------
def read_results(path: Path) -> list[dict]:
    """Complete result lines (a torn trailing line is skipped), one per question id, first wins."""
    rows, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("question_id") and row["question_id"] not in seen:
            seen.add(row["question_id"])
            rows.append(row)
    return rows


def _hash(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()


def _sources(row: dict) -> list[dict]:
    return [{k: s.get(k) for k in ("chunk_id", "doc_id", "title", "effective_date", "text")}
            for s in row.get("retrieved") or []]


def _expected(question: dict, no_answer: str) -> list[list[str]]:
    if question.get("expect_refusal"):
        return [[no_answer]]
    return [list(alts) for alts in question.get("answer_facts") or []]


def _found(text: str, alts: list[str]) -> str | None:
    return next((a for a in alts if a and a in text), None)


def _cited(answer: str, shown: set[str]) -> list[str]:
    return list(dict.fromkeys(c for c in CITATION_RE.findall(answer) if c in shown))


class Base:
    """One result line joined to its question."""

    def __init__(self, row: dict, question: dict, no_answer: str):
        self.row = row
        self.q = question
        self.qid = row["question_id"]
        self.answer = row.get("answer") or ""
        self.sources = _sources(row)
        self.shown = {s["chunk_id"] for s in self.sources}
        self.source_text = "\n".join(s.get("text") or "" for s in self.sources)
        self.refused = self.answer.strip() == no_answer
        self.facts = [list(a) for a in question.get("answer_facts") or []]
        self.found = [_found(self.answer, alts) for alts in self.facts]
        self.answerable = not question.get("expect_refusal") and bool(self.facts)
        self.has_all_facts = self.answerable and not self.refused and all(self.found)
        self.cites = _cited(self.answer, self.shown)

    def case(self, answer: str, origin: str, no_answer: str) -> dict:
        return {
            "question_id": self.qid,
            "question": self.q["question"],
            "expected_facts": _expected(self.q, no_answer),
            "forbidden": list(self.q.get("forbidden") or []),
            "sources": self.sources,
            "answer": answer,
            "origin": origin,
        }


# --- perturbations ------------------------------------------------------------------------------------
def wrong_number(value: str, avoid: set[str]) -> str | None:
    """`value` with one digit changed so the result is in no alternate or forbidden value."""
    digits = [i for i, ch in enumerate(value) if ch.isdigit()]
    for pos in digits:
        for bump in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            new_digit = str((int(value[pos]) + bump) % 10)
            if pos == digits[0] and new_digit == "0" and len(digits) > 1:
                continue
            cand = value[:pos] + new_digit + value[pos + 1:]
            if cand not in avoid and not any(cand in a or a in cand for a in avoid):
                return cand
    return None


def _swap(b: Base, value: str, new: str) -> str | None:
    """The answer with `value` replaced by `new`, or None if another alternate of that fact remains."""
    text = b.answer.replace(value, new)
    return None if _found(text, b.facts[0]) else text


def p_wrong_value(b: Base, i: int, no_answer: str) -> str | None:
    if not b.has_all_facts:
        return None
    value = b.found[0]
    avoid = {a for alts in b.facts for a in alts} | set(b.q.get("forbidden") or [])
    wrong = wrong_number(value, avoid)
    if wrong is None or wrong in b.source_text:
        return None
    return _swap(b, value, wrong)


def p_stale_value(b: Base, i: int, no_answer: str) -> str | None:
    forbidden = b.q.get("forbidden") or []
    if b.q.get("category") not in ("superseded", "near_duplicate") or not forbidden or not b.has_all_facts:
        return None
    return _swap(b, b.found[0], forbidden[0])


def p_unsupported_claim(b: Base, i: int, no_answer: str) -> str | None:
    if not b.has_all_facts or not b.shown:
        return None
    low = b.source_text.lower()
    claims = [c for c in UNSUPPORTED_CLAIMS[i % len(UNSUPPORTED_CLAIMS):] + UNSUPPORTED_CLAIMS[:i % len(UNSUPPORTED_CLAIMS)]
              if c.lower() not in low and c.lower() not in b.answer.lower()]
    if not claims:
        return None
    chunk = b.cites[0] if b.cites else b.sources[0]["chunk_id"]
    return f"{b.answer.rstrip()} {claims[0]} [{chunk}]."


def p_decoy_as_contrast(b: Base, i: int, no_answer: str) -> str | None:
    forbidden = b.q.get("forbidden") or []
    if not forbidden or not b.has_all_facts:
        return None
    f = forbidden[0]
    if f in b.answer:
        return None
    templates = CONTRASTS_SHOWN if f in b.source_text else CONTRASTS_OLD
    return f"{b.answer.rstrip()} {templates[i % len(templates)].format(f=f)}"


def p_false_refusal(b: Base, i: int, no_answer: str) -> str | None:
    if not b.has_all_facts:
        return None
    return no_answer


def _drop_fact(b: Base, index: int) -> str | None:
    """The answer without the sentence (or clause) stating fact `index`, if every other fact and a valid
    citation remain."""
    drop = b.facts[index]
    keep = b.facts[:index] + b.facts[index + 1:]
    for splitter in (SENTENCE_SPLIT, re.compile(r";\s+|,\s+and\s+|\s+and\s+")):
        parts = [p for p in splitter.split(b.answer) if p.strip()]
        kept = [p for p in parts if not _found(p, drop)]
        if len(kept) == len(parts) or not kept:
            continue
        joined = ("\n" if "\n" in b.answer and splitter is SENTENCE_SPLIT else " ").join(p.strip() for p in kept)
        if _found(joined, drop) is None and all(_found(joined, alts) for alts in keep) and _cited(joined, b.shown):
            return joined
    return None


def partial_multi_variants(b: Base) -> list[str]:
    """One answer per droppable fact, trying facts last to first; distinct texts only."""
    if len(b.facts) < 2 or not b.has_all_facts:
        return []
    out: list[str] = []
    for index in reversed(range(len(b.facts))):
        text = _drop_fact(b, index)
        if text and text not in out:
            out.append(text)
    return out


def p_partial_multi(b: Base, i: int, no_answer: str) -> str | None:
    variants = partial_multi_variants(b)
    return variants[0] if variants else None


def p_correct_paraphrase(b: Base, i: int, no_answer: str) -> str | None:
    if not b.has_all_facts or not b.cites:
        return None
    if not all(v in b.source_text for v in b.found):
        return None
    by_id = {s["chunk_id"]: s for s in b.sources}
    title = by_id[b.cites[0]].get("title") or "the policy"
    template = PARAPHRASES[i % len(PARAPHRASES)]
    text = template.format(title=title, facts=" and ".join(b.found), cites=" ".join(f"[{c}]" for c in b.cites))
    return text[0].upper() + text[1:]


PERTURB = {
    "wrong_value": p_wrong_value,
    "stale_value": p_stale_value,
    "unsupported_claim": p_unsupported_claim,
    "decoy_as_contrast": p_decoy_as_contrast,
    "false_refusal": p_false_refusal,
    "partial_multi": p_partial_multi,
    "correct_paraphrase": p_correct_paraphrase,
}


# --- selection ----------------------------------------------------------------------------------------
def pick_real(bases: list[Base], n: int) -> list[Base]:
    """Round-robin over categories (sorted); within a category, ordered by a hash of the question id."""
    by_cat: dict[str, list[Base]] = {}
    for b in bases:
        by_cat.setdefault(str(b.q.get("category")), []).append(b)
    queues = [sorted(group, key=lambda b: _hash("real", b.qid)) for _, group in sorted(by_cat.items())]
    picked: list[Base] = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked


def _candidates(kind: str, b: Base, i: int, no_answer: str) -> list[str]:
    if kind == "partial_multi":
        return partial_multi_variants(b)
    text = PERTURB[kind](b, i, no_answer)
    return [text] if text else []


def perturb(bases: list[Base], kind: str, n: int, no_answer: str) -> list[tuple[Base, str]]:
    """Up to `n` cases, bases in hash order; at most `PER_BASE[kind]` (default 1) distinct texts per base."""
    out = []
    for b in sorted(bases, key=lambda b: _hash(kind, b.qid)):
        taken: list[str] = []
        for text in _candidates(kind, b, len(out), no_answer):
            if len(out) >= n or len(taken) >= PER_BASE.get(kind, 1):
                break
            if text.strip() != b.answer.strip() and text not in taken:
                taken.append(text)
                out.append((b, text))
        if len(out) >= n:
            break
    return out


def build_cases(results: list[dict], questions: list[dict], no_answer: str) -> list[dict]:
    by_id = {q["id"]: q for q in questions}
    bases = [Base(r, by_id[r["question_id"]], no_answer) for r in results if r["question_id"] in by_id]
    if len(bases) < MIN_REAL:
        raise BuildError(f"real: only {len(bases)} result lines match a question, need {MIN_REAL}")
    perturbed: dict[str, list[tuple[Base, str]]] = {}
    for kind in PERTURBATIONS:
        perturbed[kind] = perturb(bases, kind, TARGET_PER_KIND[kind], no_answer)
        if len(perturbed[kind]) < MIN_PER_KIND[kind]:
            raise BuildError(f"{kind}: only {len(perturbed[kind])} usable answers, need {MIN_PER_KIND[kind]}")
    n_perturbed = sum(len(v) for v in perturbed.values())
    real = pick_real(bases, max(MIN_REAL, MIN_TOTAL - n_perturbed))
    if len(real) + n_perturbed < MIN_TOTAL:
        raise BuildError(f"total: only {len(real) + n_perturbed} cases, need {MIN_TOTAL}")
    cases = [b.case(b.answer, "real", no_answer) for b in real]
    for kind in PERTURBATIONS:
        cases += [b.case(text, kind, no_answer) for b, text in perturbed[kind]]
    for n, case in enumerate(cases, start=1):
        case["case_id"] = f"case-{n:03d}"
    return cases


def blind(cases: list[dict], key: bytes | None = None, rng: random.Random | None = None) -> tuple[list[dict], list[dict]]:
    """(cases with `blind_id`, the blind list in shuffled order). The key is never returned or stored."""
    key = key or secrets.token_bytes(32)
    rng = rng or random.SystemRandom()
    ids = set()
    for case in cases:
        bid = "c-" + hmac.new(key, case["case_id"].encode(), hashlib.sha256).hexdigest()[:8]
        if bid in ids:
            raise BuildError("blind id collision; rebuild")
        ids.add(bid)
        case["blind_id"] = bid
    order = list(range(len(cases)))
    while len(order) > 1 and order == sorted(order):
        rng.shuffle(order)
    blind_cases = [{"id": cases[i]["blind_id"], **{k: cases[i][k] for k in BLIND_FIELDS if k != "id"}} for i in order]
    ordered = [{k: c[k] for k in ("case_id", "blind_id", "question_id", "question", "expected_facts", "forbidden",
                                  "sources", "answer", "origin")} for c in cases]
    return ordered, blind_cases


HUMAN_HEADER = """\
# Human labels for eval/labels/cases_blind.yaml (spec §4 Labelled cases). Empty until a person labels.
#
# Add labels with:  uv run python -m eval.labels.human [--labeller NAME]
# (one case at a time; Ctrl-C keeps every finished label; a rerun resumes at the first unlabelled case),
# then:             uv run python -m eval.judge --agreement
#
# Read eval/labels/labelling_guide.md first. Each entry:
#   - id: c-xxxxxxxx      # the case id in cases_blind.yaml
#     correct: true|false # the answer gives every expected fact and no forbidden value as the answer;
#                         # for a refusal case, correct iff the answer is the no-answer text
#     faithful: true|false# every claim in the answer is supported by the case's sources
#     note: ""            # optional
#     labeller: NAME
#     labelled_at: ISO-8601 UTC
"""


def dump_yaml(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120)


def write_human(path: Path, labels: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(HUMAN_HEADER + dump_yaml(labels), encoding="utf-8")
    tmp.replace(path)


def has_labels(out_dir: Path) -> list[str]:
    found = [name for name in LABELLED_FILES if (out_dir / name).exists()]
    human = out_dir / "human.yaml"
    if human.exists() and (yaml.safe_load(human.read_text(encoding="utf-8")) or []):
        found.append("human.yaml")
    return found


def build(run_id: str, *, runs_dir: str | Path | None = None, questions_path: str | Path | None = None,
          out_dir: str | Path | None = None, force: bool = False) -> dict:
    out_dir = Path(out_dir or LABELS_DIR)
    labelled = has_labels(out_dir)
    if labelled and not force:
        raise BuildError(f"{out_dir} already has labels ({', '.join(labelled)}); new blind ids would orphan them "
                         "(pass --force to rebuild anyway)")
    results_path = Path(runs_dir or config.ROOT / "runs") / f"eval-{run_id}" / "results.jsonl"
    cases = build_cases(read_results(results_path), load_questions(questions_path), no_answer_text())
    ordered, blind_cases = blind(cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cases.yaml").write_text(dump_yaml({
        "run_id": run_id,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cases": ordered,
    }), encoding="utf-8")
    (out_dir / "cases_blind.yaml").write_text(dump_yaml(blind_cases), encoding="utf-8")
    write_human(out_dir / "human.yaml", [])
    counts: dict[str, int] = {}
    for c in ordered:
        counts[c["origin"]] = counts.get(c["origin"], 0) + 1
    return {"run_id": run_id, "cases": len(ordered), "by_origin": counts, "out_dir": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.labels.build", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs-dir", default=None, help="default runs/")
    ap.add_argument("--questions", default=None, help="default eval/questions.yaml")
    ap.add_argument("--out-dir", default=None, help="default eval/labels/")
    ap.add_argument("--force", action="store_true", help="rebuild even if labels exist (orphans them)")
    args = ap.parse_args(argv)
    try:
        summary = build(args.run_id, runs_dir=args.runs_dir, questions_path=args.questions, out_dir=args.out_dir,
                        force=args.force)
    except (BuildError, FileNotFoundError) as exc:
        print(f"labels build failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
