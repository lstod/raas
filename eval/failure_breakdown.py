"""Answer-eval failures by question category and cause (spec §4 Failure definitions, Causes, Ranks, Breakdown):
free, no model calls.

    python -m eval.failure_breakdown ranks [--database NAME] [--source DIR] [--questions PATH] [--out PATH]
    python -m eval.failure_breakdown report --runs DIR... --ranks PATH [--questions PATH] [--out PATH]

`ranks` asks every answerable question once as its asker through the public `search_permitted(asker, question,
40)` (first hop only, SQL permission filter and source recheck on) on one connection, and records the top-40
chunk ids, the 1-based rank of every gold document's first chunk and of the first chunk holding an alternate
of every answer-fact set (`eval.metrics.contains`; null when not in the 40). Its HNSW graph is a different build
from every run it is later read against, which the file's `label` says. Exits 1 without writing when the
vector ranker used a generic plan on the run's connection.

`report` reads each run dir's `summary.json`, `results.jsonl` and, when present, `calls.jsonl`, gives every row
that fails `judge_correct` or refusal accuracy exactly one cause by the first matching rule of `RULES`, and
writes per-run and pooled views by cause and category (`hard` split by `hard_kind`), per-question rows and the
build-variance counts to `docs/evidence/failure-breakdown.json` (keys sorted; `created_at` is the only
wall-clock field). It exits 1 without writing when a run's failure counts don't reproduce its summary, and 2
when the runs' or the ranks file's corpus fingerprints differ. `breakdown()` is the library form, pairing each
run with its own build's ranks.

`recommendation` puts every pooled judge_correct failure in exactly one bucket (first match in `BUCKETS` order);
only the in-scope `second_hop_retrieval` can be chosen, the others are comparators with their reasons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from app import config, db, embed, retrieval
from eval import metrics
from eval import retrieval as rmod
from eval.common import load_questions, provenance, require_source
from eval.fingerprint import corpus_fingerprint

RANKS_K = 40
RANKS_LABEL = "local rerun: a different HNSW build from every run it is read against"
SHOWN_K = 8
DEFAULT_OUT = config.ROOT / "docs" / "evidence" / "failure-breakdown.json"
ARTIFACT = {"actions_run": 47742135412, "expires": "2027-03-07"}
FP_A_FP_B_DIFFERS = 10
METRIC_VIEWS = ("judge_correct", "refusal_accuracy")

CAUSES = (
    "retrieval_miss_outside_top40",
    "gold_ranked_9_40",
    "fact_shown_but_refused",
    "partial_answer",
    "citation_stripped_or_truncated",
    "unfaithful",
    "undetermined",
)
RANK_DERIVED = ("retrieval_miss_outside_top40", "gold_ranked_9_40", "undetermined:build_variance")
RERUN_NOTE = ("read from the rerun build (inputs.ranks: a local first-hop rerun, a different HNSW build from every "
              "run it is read against)")
DEFINITIONS = {
    "failure": {
        "judge_correct": "a judged row (judge verdict or judge_error) whose judge.correct is not true; count = judged "
                         "rows minus the judge_correct numerator",
        "refusal_accuracy": "is_refusal(answer) != expect_refusal; false_refusal = answerable and refused, unrefused "
                            "= expect_refusal and answered",
        "unfaithful_row": "a judged row with judge.faithful false",
        "fact_shown": "an answer-fact set has an alternate contained (case- and whitespace-insensitive) in the text "
                      "of one shown chunk",
        "one_cause": "a failing row gets one cause, the same in both metric views",
    },
    "causes": list(CAUSES),
    "rules": [
        "1. judge_error set -> undetermined (judge_error)",
        "2. expect_refusal -> undetermined (answered_expected_refusal if not refused, else "
        "judge_marked_refusal_incorrect)",
        "3. not refused and judge.faithful is false -> unfaithful",
        "4. some answer-fact set not shown -> retrieval_miss_outside_top40 if any missing set has rerun fact_rank "
        "null; else gold_ranked_9_40 if any has fact_rank >= 9; else undetermined (build_variance)",
        "5. refused, every fact shown -> with a raw reply: citation_stripped_or_truncated if stop_reason is "
        "max_tokens or the raw reply is not the no-answer text, else fact_shown_but_refused; without one: "
        "undetermined (no_raw_reply)",
        "6. answered, every fact shown -> citation_stripped_or_truncated if stop_reason is max_tokens; else "
        "partial_answer if the answer holds an alternate of at least one but not every fact set; else "
        "undetermined (wrong_or_unsupported_value)",
    ],
}


class Unreconciled(RuntimeError):
    """A run's failure counts don't reproduce its summary; exit 1."""


class FingerprintMismatch(RuntimeError):
    """The runs' or the ranks file's corpus fingerprints differ; exit 2."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: str | Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def holds_fact(text: str, alternates: list[str]) -> bool:
    return any(metrics.contains(text, alt) for alt in alternates)


# --- ranks --------------------------------------------------------------------------------------------------
def question_ranks(question: dict, hits: list) -> dict:
    """One question's §4 Ranks row from its ordered hits (anything with `chunk_id`, `doc_id`, `text`)."""
    hits = list(hits)[:RANKS_K]

    def first(pred) -> int | None:
        return next((i for i, h in enumerate(hits, start=1) if pred(h)), None)

    return {
        "question_id": question["id"],
        "top40": [h.chunk_id for h in hits],
        "gold_doc_ranks": {d: first(lambda h, d=d: h.doc_id == d) for d in question.get("gold_docs") or []},
        "fact_ranks": [first(lambda h, alts=alts: holds_fact(h.text, alts)) for alts in question.get("answer_facts") or []],
    }


def ranks(*, database: str | None = None, source_dir: str | Path | None = None,
          questions_path: str | Path | None = None, out: str | Path | None = None) -> tuple[int, dict]:
    """Returns (exit code, the ranks record); writes it to `out` (default `runs/gold-ranks-<ts>.json`) on 0."""
    source = require_source(source_dir)
    qpath = Path(questions_path) if questions_path else None
    questions = [q for q in load_questions(qpath) if not q.get("expect_refusal")]
    url = rmod.database_url(database)
    with db.connect(url, autocommit=True) as conn:
        rows = [question_ranks(q, retrieval.search_permitted(q["asker"], q["question"], RANKS_K, conn=conn,
                                                             source_dir=str(source)))
                for q in questions]
        generic = rmod.vector_generic_plans(conn)
    prov = provenance(url, source, embed.get_embedder().name)
    data = {
        "label": RANKS_LABEL,
        "git_sha": prov["git_sha"],
        "config_hash": prov["config_hash"],
        "corpus_fingerprint": corpus_fingerprint(source, qpath),
        "database": prov["database"],
        "embedder": prov["embedder"],
        "host": prov["host"],
        "k": RANKS_K,
        "vector_generic_plans": generic,
        "created_at": now(),
        "questions": rows,
    }
    if generic != 0:
        print(f"eval.failure_breakdown: vector_generic_plans is {generic} (must be 0); nothing written", file=sys.stderr)
        return 1, data
    path = Path(out) if out else config.ROOT / "runs" / f"gold-ranks-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    data["path"] = str(write_json(path, data))
    return 0, data


# --- inputs ---------------------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _main_checkout() -> Path | None:
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=config.ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return Path(common).parent


def display_path(path: str | Path) -> str:
    """Repo-relative when under this checkout or the main checkout (so evidence carries no local prefix)."""
    path = Path(path).resolve()
    for root in (config.ROOT.resolve(), _main_checkout()):
        if root is not None:
            try:
                return path.relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
    return str(path)


def load_ranks(ranks: str | Path | dict) -> tuple[dict, dict]:
    """(ranks record, its `inputs` entry)."""
    if isinstance(ranks, dict):
        data, info = ranks, {"path": display_path(ranks["path"]) if ranks.get("path") else None, "sha256": None}
    else:
        data = json.loads(Path(ranks).read_text(encoding="utf-8"))
        info = {"path": display_path(ranks), "sha256": sha256_file(ranks)}
    info.update({k: data.get(k) for k in ("label", "git_sha", "database", "corpus_fingerprint")})
    return data, info


def load_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows, seen = [], set()
    for row in read_jsonl(run_dir / "results.jsonl"):
        if row.get("question_id") not in seen:
            seen.add(row.get("question_id"))
            rows.append(row)
    calls_path = run_dir / "calls.jsonl"
    last_answer: dict[str, dict] = {}
    for call in read_jsonl(calls_path):
        if call.get("purpose") == "answer" and call.get("question_id"):
            last_answer[call["question_id"]] = call
    info = {
        "run_id": summary.get("run_id") or run_dir.name,
        "dir": display_path(run_dir),
        "results_sha256": sha256_file(run_dir / "results.jsonl"),
        "summary_sha256": sha256_file(run_dir / "summary.json"),
        "has_calls": calls_path.exists(),
        **{k: summary.get(k) for k in ("git_sha", "config_hash", "database", "platform")},
    }
    return {"info": info, "summary": summary, "rows": rows, "calls": last_answer}


# --- causes ---------------------------------------------------------------------------------------------------
def category_key(question: dict, row: dict | None = None) -> str:
    category = (row or {}).get("category") or question.get("category")
    if category == "hard" and question.get("hard_kind"):
        return f"hard:{question['hard_kind']}"
    return str(category)


def is_judged(row: dict) -> bool:
    return row.get("judge") is not None or bool(row.get("judge_error"))


def fails_judge_correct(row: dict) -> bool:
    return is_judged(row) and (row.get("judge") or {}).get("correct") is not True


def fails_refusal(row: dict) -> bool:
    return metrics.is_refusal(row.get("answer") or "") != bool(row.get("expect_refusal"))


def facts_shown(question: dict, shown: list[dict]) -> list[bool]:
    texts = [h.get("text") or "" for h in shown]
    return [any(holds_fact(t, alts) for t in texts) for alts in question.get("answer_facts") or []]


def assign_cause(row: dict, question: dict, rank_row: dict | None, call: dict | None) -> dict:
    """`{cause, reason}` for one failing row: the first matching §4 rule."""
    refused = metrics.is_refusal(row.get("answer") or "")
    verdict = row.get("judge") or {}
    if row.get("judge_error"):
        return {"cause": "undetermined", "reason": "judge_error"}
    if row.get("expect_refusal"):
        return {"cause": "undetermined",
                "reason": "judge_marked_refusal_incorrect" if refused else "answered_expected_refusal"}
    if not refused and verdict.get("faithful") is False:
        return {"cause": "unfaithful", "reason": "judge.faithful is false"}
    shown = facts_shown(question, row.get("retrieved") or [])
    missing = [i for i, ok in enumerate(shown) if not ok]
    if missing:
        if rank_row is None:
            return {"cause": "undetermined", "reason": "no_rank_row"}
        fact_ranks = rank_row.get("fact_ranks") or []
        ranks_of_missing = [fact_ranks[i] if i < len(fact_ranks) else None for i in missing]
        if any(r is None for r in ranks_of_missing):
            return {"cause": "retrieval_miss_outside_top40",
                    "reason": f"fact sets {missing} not shown; rerun fact_ranks {ranks_of_missing}"}
        if any(r >= SHOWN_K + 1 for r in ranks_of_missing):
            return {"cause": "gold_ranked_9_40",
                    "reason": f"fact sets {missing} not shown; rerun fact_ranks {ranks_of_missing}"}
        return {"cause": "undetermined", "reason": "build_variance"}
    raw = (call or {}).get("raw_text")
    stop = (call or {}).get("stop_reason") or row.get("stop_reason")
    if refused:
        if raw is None:
            return {"cause": "undetermined", "reason": "no_raw_reply"}
        if stop == "max_tokens":
            return {"cause": "citation_stripped_or_truncated", "reason": "stop_reason max_tokens"}
        if raw.strip() != metrics.no_answer_text():
            return {"cause": "citation_stripped_or_truncated", "reason": "raw reply is not the no-answer text"}
        return {"cause": "fact_shown_but_refused", "reason": "raw reply is the no-answer text"}
    if stop == "max_tokens":
        return {"cause": "citation_stripped_or_truncated", "reason": "stop_reason max_tokens"}
    held = [holds_fact(row.get("answer") or "", alts) for alts in question.get("answer_facts") or []]
    if any(held) and not all(held):
        return {"cause": "partial_answer", "reason": f"answer holds {sum(held)} of {len(held)} fact sets"}
    return {"cause": "undetermined", "reason": "wrong_or_unsupported_value", "judge_reason": verdict.get("reason", "")}


# --- views ----------------------------------------------------------------------------------------------------
def _summary_metric(summary: dict, name: str) -> tuple[float | None, int | None]:
    entry = (summary.get("metrics") or {}).get(name) or {}
    value = summary.get(name, entry.get("overall"))
    return value, entry.get("n")


def _empty_causes() -> dict:
    return {c: 0 for c in CAUSES}


def _view(failing: list[tuple[str, dict]], categories: list[str]) -> dict:
    """`failing`: (category key, cause record) per failing row."""
    by_cause = _empty_causes()
    by_category = {c: {"failures": 0, "by_cause": _empty_causes()} for c in categories}
    undetermined: dict[str, int] = {}
    for cat, cause in failing:
        by_cause[cause["cause"]] += 1
        slot = by_category.setdefault(cat, {"failures": 0, "by_cause": _empty_causes()})
        slot["failures"] += 1
        slot["by_cause"][cause["cause"]] += 1
        if cause["cause"] == "undetermined":
            undetermined[cause["reason"]] = undetermined.get(cause["reason"], 0) + 1
    rank_derived = {"retrieval_miss_outside_top40": by_cause["retrieval_miss_outside_top40"],
                    "gold_ranked_9_40": by_cause["gold_ranked_9_40"],
                    "undetermined:build_variance": undetermined.get("build_variance", 0)}
    return {"failures": len(failing), "by_cause": by_cause, "by_category": by_category,
            "undetermined_by_reason": undetermined,
            "rank_derived": {"counts": rank_derived, "note": RERUN_NOTE}}


def run_views(run: dict, questions: dict[str, dict], causes: dict[str, dict], categories: list[str]) -> dict:
    """Both metric views of one run, each reconciled against the run's summary."""
    rows = run["rows"]
    out = {}
    for name, fails, n in (("judge_correct", fails_judge_correct, sum(1 for r in rows if is_judged(r))),
                           ("refusal_accuracy", fails_refusal, len(rows))):
        failing = [(category_key(questions.get(r["question_id"], {}), r), causes[r["question_id"]])
                   for r in rows if fails(r)]
        value, summary_n = _summary_metric(run["summary"], name)
        expected = 0 if value is None else round((1 - value) * (summary_n if summary_n is not None else n))
        view = _view(failing, categories)
        view.update({"n": n, "summary_value": value, "summary_n": summary_n,
                     "reconciles": len(failing) == expected and (summary_n is None or summary_n == n)})
        out[name] = view
    return out


def pooled_views(per_run: dict, categories: list[str]) -> dict:
    out = {}
    for name in METRIC_VIEWS:
        views = [v[name] for v in per_run.values()]
        by_cause = _empty_causes()
        by_category = {c: {"failures": 0, "by_cause": _empty_causes()} for c in categories}
        undetermined: dict[str, int] = {}
        for v in views:
            for c, k in v["by_cause"].items():
                by_cause[c] += k
            for cat, slot in v["by_category"].items():
                dst = by_category.setdefault(cat, {"failures": 0, "by_cause": _empty_causes()})
                dst["failures"] += slot["failures"]
                for c, k in slot["by_cause"].items():
                    dst["by_cause"][c] += k
            for reason, k in v["undetermined_by_reason"].items():
                undetermined[reason] = undetermined.get(reason, 0) + k
        failures = sum(v["failures"] for v in views)
        n = sum(v["n"] for v in views)
        out[name] = {
            "failures": failures, "n": n, "n_runs": len(views),
            "summary_value": round(1 - failures / n, 6) if n else None,
            "reconciles": all(v["reconciles"] for v in views),
            "by_cause": by_cause, "by_category": by_category, "undetermined_by_reason": undetermined,
            "rank_derived": {"counts": {k: sum(v["rank_derived"]["counts"][k] for v in views) for k in RANK_DERIVED},
                             "note": RERUN_NOTE},
        }
    return out


def _top8(chunk_ids: list[str]) -> frozenset:
    return frozenset(chunk_ids[:SHOWN_K])


def build_variance(runs: list[dict], ranks_by_run: list[dict]) -> dict:
    shown = [{r["question_id"]: _top8([h["chunk_id"] for h in r.get("retrieved") or []]) for r in run["rows"]}
             for run in runs]
    pairwise = {}
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            common = sorted(set(shown[i]) & set(shown[j]))
            pairwise[f"{i + 1}-{j + 1}"] = sum(1 for q in common if shown[i][q] != shown[j][q])
    rerun = {}
    rerun_n = {}
    for run, s, rk in zip(runs, shown, ranks_by_run):
        rerun_top8 = {row["question_id"]: _top8(row.get("top40") or []) for row in rk.get("questions") or []}
        common = sorted(set(s) & set(rerun_top8))
        rerun[run["info"]["run_id"]] = sum(1 for q in common if s[q] != rerun_top8[q])
        rerun_n[run["info"]["run_id"]] = len(common)
    return {
        "artifact_pairwise_top8_differs": pairwise,
        "rerun_vs_artifact_top8_differs": rerun,
        "rerun_vs_artifact_n_questions": rerun_n,
        "reference_fp_a_fp_b": FP_A_FP_B_DIFFERS,
        "n_questions": max((len(s) for s in shown), default=0),
        "note": ("top 8 differs = the sets of shown chunk ids differ; run keys of the pairwise counts are positions "
                 "in inputs.runs; the rerun counts compare its top40[:8] over answerable questions and are "
                 + RERUN_NOTE + "; reference_fp_a_fp_b: two local HNSW builds differed on 10 of 90 questions"),
    }


# --- recommendation -------------------------------------------------------------------------------------------
IN_SCOPE = ("second_hop_retrieval",)
BUCKETS = {
    "second_hop_retrieval": {
        "in_scope": True,
        "reason": ("in scope: a hard:bridge failure with an answer fact unshown while its bridge document "
                   "(gold_docs[0]) was among that run's shown chunks; a second query on names from that document "
                   "can reach the answer document. Decided from the artifact build's shown chunks and text only, "
                   "never from the rerun"),
    },
    "raise_top_k_to_40": {
        "in_scope": False,
        "reason": ("out-of-scope comparator, cannot be chosen: spec §3 forbids changing top_k; cause "
                   "gold_ranked_9_40, " + RERUN_NOTE),
    },
    "embedding_model_or_reranker": {
        "in_scope": False,
        "reason": ("out of scope (intent Out of scope), cannot be chosen: cause retrieval_miss_outside_top40, no "
                   "chunk holding the fact is in the top 40 of either ranker, " + RERUN_NOTE),
    },
    "prompt_or_generation": {
        "in_scope": False,
        "reason": ("excluded, cannot be chosen: the fix must not live in the prompt (PR #7 traded refusals for "
                   "faithfulness); causes fact_shown_but_refused, citation_stripped_or_truncated, partial_answer, "
                   "unfaithful"),
    },
    "unattributed": {
        "in_scope": False,
        "reason": ("every undetermined cause; the A/B control arm, which keeps raw replies and same-build ranks, "
                   "resolves what the artifact cannot"),
    },
}
PROMPT_CAUSES = ("fact_shown_but_refused", "citation_stripped_or_truncated", "partial_answer", "unfaithful")
PARAPHRASE_REASON = ("hard:paraphrase failures by bucket: a gold fact outside the top 40 of both rankers is beyond "
                     "any in-scope change (no new embedding model, reranker or ranker change), and the second hop "
                     "needs a shown bridge document, which a paraphrase question does not have")


def bucket_of(row: dict, question: dict, cause: dict) -> str:
    """The first §4 Recommendation bucket a judge_correct failure matches."""
    if category_key(question, row) == "hard:bridge" and (question.get("gold_docs") or []):
        shown_rows = row.get("retrieved") or []
        missing = not all(facts_shown(question, shown_rows))
        bridge_shown = question["gold_docs"][0] in {h.get("doc_id") for h in shown_rows}
        if missing and bridge_shown:
            return "second_hop_retrieval"
    if cause["cause"] == "gold_ranked_9_40":
        return "raise_top_k_to_40"
    if cause["cause"] == "retrieval_miss_outside_top40":
        return "embedding_model_or_reranker"
    if cause["cause"] in PROMPT_CAUSES:
        return "prompt_or_generation"
    return "unattributed"


def recommendation(questions: dict[str, dict], rows_by_run: dict[str, dict[str, dict]],
                   causes_by_run: dict[str, dict[str, dict]]) -> dict:
    counts = {b: 0 for b in BUCKETS}
    by_run = {rid: {b: 0 for b in BUCKETS} for rid in rows_by_run}
    paraphrase = {b: 0 for b in BUCKETS}
    eligible: dict[str, list[str]] = {}
    total = 0
    for rid, rows in rows_by_run.items():
        for qid, row in rows.items():
            if not fails_judge_correct(row):
                continue
            q = questions.get(qid, {})
            bucket = bucket_of(row, q, causes_by_run[rid][qid])
            total += 1
            counts[bucket] += 1
            by_run[rid][bucket] += 1
            if category_key(q, row) == "hard:paraphrase":
                paraphrase[bucket] += 1
            if bucket == "second_hop_retrieval":
                eligible.setdefault(qid, []).append(rid)
    in_scope_counts = {b: counts[b] for b in IN_SCOPE}
    best = max(in_scope_counts.values(), default=0)
    first = next((b for b in IN_SCOPE if in_scope_counts[b] == best), None) if best > 0 else None
    return {
        "buckets": {b: {"count": counts[b], "in_scope": spec["in_scope"], "can_be_chosen": spec["in_scope"],
                        "reason": spec["reason"]} for b, spec in BUCKETS.items()},
        "by_run": by_run,
        "in_scope": list(IN_SCOPE),
        "comparators": [b for b in BUCKETS if b not in IN_SCOPE],
        "pooled_failures": total,
        "bucket_total": sum(counts.values()),
        "second_hop_eligible": {qid: eligible[qid] for qid in sorted(eligible)},
        "paraphrase_split": {"by_bucket": paraphrase, "failures": sum(paraphrase.values()), "reason": PARAPHRASE_REASON},
        "first_change": first,
        "confirmed": first == "second_hop_retrieval",
        "rule": ("every pooled judge_correct failure goes to the first matching bucket in the order listed; only "
                 "in-scope buckets compete; confirmed iff second_hop_retrieval's count is > 0 and the largest among "
                 "in-scope candidates; if not confirmed, no A/B build or paid run happens"),
    }


def breakdown(runs: list[tuple[str | Path, str | Path | dict]], *, questions_path: str | Path | None = None,
              artifact: dict | None = None) -> dict:
    """The §4 Breakdown record (no `created_at`) for `(run_dir, ranks)` pairs, each run read with its own ranks.

    Raises FingerprintMismatch or Unreconciled."""
    questions_list = load_questions(questions_path)
    questions = {q["id"]: q for q in questions_list}
    categories = list(dict.fromkeys(category_key(q) for q in questions_list))
    loaded = [load_run(d) for d, _ in runs]
    ranks_pairs = [load_ranks(rk) for _, rk in runs]
    fps = {lr["summary"].get("corpus_fingerprint") for lr in loaded} | {rd.get("corpus_fingerprint") for rd, _ in ranks_pairs}
    if len(fps) != 1:
        raise FingerprintMismatch(f"corpus fingerprints differ across runs and ranks: {sorted(map(str, fps))}")

    per_run, causes_by_run, rows_by_run = {}, {}, {}
    for run, (rk, _) in zip(loaded, ranks_pairs):
        rid = run["info"]["run_id"]
        rank_rows = {row["question_id"]: row for row in rk.get("questions") or []}
        causes = {r["question_id"]: assign_cause(r, questions.get(r["question_id"], {}), rank_rows.get(r["question_id"]),
                                                 run["calls"].get(r["question_id"]))
                  for r in run["rows"] if fails_judge_correct(r) or fails_refusal(r)}
        causes_by_run[rid] = causes
        rows_by_run[rid] = {r["question_id"]: r for r in run["rows"]}
        per_run[rid] = run_views(run, questions, causes, categories)
    bad = [f"{rid} {name}" for rid, views in per_run.items() for name, v in views.items() if not v["reconciles"]]
    if bad:
        raise Unreconciled("failure counts do not reproduce the summary for: " + ", ".join(bad))

    distinct_ranks = {json.dumps(info, sort_keys=True) for _, info in ranks_pairs}
    single = len(distinct_ranks) == 1
    question_rows = []
    for q in questions_list:
        qid = q["id"]
        entry = {
            "question_id": qid, "category": category_key(q), "hard_kind": q.get("hard_kind"),
            "failed_in": [rid for rid in per_run if qid in causes_by_run[rid]],
            "cause_by_run": {rid: causes_by_run[rid][qid] for rid in per_run if qid in causes_by_run[rid]},
            "facts_shown_by_run": {rid: facts_shown(q, rows_by_run[rid][qid].get("retrieved") or [])
                                   for rid in per_run if qid in rows_by_run[rid]},
            "shown_chunks_by_run": {rid: [h["chunk_id"] for h in rows_by_run[rid][qid].get("retrieved") or []]
                                    for rid in per_run if qid in rows_by_run[rid]},
        }
        by_run_ranks = {}
        for run, (rk, _) in zip(loaded, ranks_pairs):
            row = next((r for r in rk.get("questions") or [] if r["question_id"] == qid), None)
            by_run_ranks[run["info"]["run_id"]] = {"gold_doc_ranks": (row or {}).get("gold_doc_ranks"),
                                                   "fact_ranks": (row or {}).get("fact_ranks")}
        if single:
            entry.update(next(iter(by_run_ranks.values())))
        else:
            entry["ranks_by_run"] = by_run_ranks
        question_rows.append(entry)

    inputs = {"runs": [run["info"] for run in loaded]}
    if artifact is not None:
        inputs["artifact"] = artifact
    if single:
        inputs["ranks"] = ranks_pairs[0][1]
    else:
        inputs["ranks_by_run"] = {run["info"]["run_id"]: info for run, (_, info) in zip(loaded, ranks_pairs)}
    return {
        "git_sha": config.git_sha(),
        "inputs": inputs,
        "definitions": DEFINITIONS,
        "notes": {"gold_doc_ranks": RERUN_NOTE, "fact_ranks": RERUN_NOTE,
                  "rank_derived": "every count under a rank_derived key, and the by_cause counts of "
                                  "retrieval_miss_outside_top40 and gold_ranked_9_40, are " + RERUN_NOTE},
        "per_run": per_run,
        "pooled": pooled_views(per_run, categories),
        "questions": question_rows,
        "build_variance": build_variance(loaded, [rk for rk, _ in ranks_pairs]),
        "recommendation": recommendation(questions, rows_by_run, causes_by_run),
    }


def report(run_dirs: list[str | Path], ranks_path: str | Path, *, out: str | Path | None = None,
           questions_path: str | Path | None = None) -> tuple[int, dict | None]:
    try:
        data = breakdown([(d, ranks_path) for d in run_dirs], questions_path=questions_path, artifact=ARTIFACT)
    except FingerprintMismatch as exc:
        print(f"eval.failure_breakdown: {exc}", file=sys.stderr)
        return 2, None
    except Unreconciled as exc:
        print(f"eval.failure_breakdown: {exc}", file=sys.stderr)
        return 1, None
    data["created_at"] = now()
    write_json(Path(out) if out else DEFAULT_OUT, data)
    return 0, data


# --- CLI ------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.failure_breakdown", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ranks", help="gold document and answer-fact ranks from a local first-hop rerun")
    r.add_argument("--database", default=None, help="database name or URL (default DATABASE_URL)")
    r.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    r.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    r.add_argument("--out", default=None, help="output file (default runs/gold-ranks-<ts>.json)")
    p = sub.add_parser("report", help="failures by cause and category over eval run dirs")
    p.add_argument("--runs", nargs="+", required=True, help="eval run dirs (summary.json, results.jsonl)")
    p.add_argument("--ranks", required=True, help="a ranks file from `ranks`")
    p.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    p.add_argument("--out", default=None, help="output file (default docs/evidence/failure-breakdown.json)")
    args = ap.parse_args(argv)
    if args.cmd == "ranks":
        code, data = ranks(database=args.database, source_dir=args.source, questions_path=args.questions,
                           out=args.out)
        print(json.dumps({"path": data.get("path"), "questions": len(data["questions"]),
                          "vector_generic_plans": data["vector_generic_plans"]}))
        return code
    code, data = report(args.runs, args.ranks, out=args.out, questions_path=args.questions)
    if data is not None:
        print(json.dumps({rid: {m: [v[m]["failures"], v[m]["reconciles"]] for m in METRIC_VIEWS}
                          for rid, v in data["per_run"].items()}))
    return code


if __name__ == "__main__":
    sys.exit(main())
