"""Agreement between the judge and the labellers on `eval/labels/cases.yaml` (spec §4 Labelled cases, AC-7).

Labels are `[{id, correct, faithful, ...}]` keyed by the blind id; `cases.yaml` maps blind ids to case ids.
Sources: `judge` (`judge.yaml` verdicts), `labeller_a`, `labeller_b` and `human` (only when `human.yaml` is
non-empty; it may cover some cases). Per pair and per field: percent agreement and Cohen's kappa over the cases
both labelled (a judge error has no label). Reference per case and field = majority of the human labellers
present (labeller_a, labeller_b, human); two that disagree with no third is a tie, excluded from accuracy and
recall. `ties` counts cases tied on either field. `judge_validated` needs every §4 bar plus zero judge errors.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from eval.labels import LABELS_DIR

FIELDS = ("correct", "faithful")
SOURCES = ("judge", "labeller_a", "labeller_b", "human")
HUMANS = ("labeller_a", "labeller_b", "human")
LABELLERS = ("labeller_a", "labeller_b")
MAX_ITERATIONS = 3
TIES_MAX = 0.10
TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class AgreementError(ValueError):
    """Labels or judge verdicts are missing, incomplete or inconsistent with `cases.yaml`."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime(TS_FORMAT)


def parse_ts(value: str) -> datetime:
    return datetime.strptime(value, TS_FORMAT).replace(tzinfo=timezone.utc)


# --- statistics --------------------------------------------------------------------------------------------
def percent(a: list[bool], b: list[bool]) -> float | None:
    return round(sum(x == y for x, y in zip(a, b)) / len(a), 6) if a else None


def kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two binary raters. When expected agreement is 1 (both constant and equal) kappa is
    1.0 if observed agreement is 1, else 0.0."""
    if not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1 - pe), 6)


def pair_stats(x: dict[str, dict], y: dict[str, dict]) -> dict:
    common = sorted(set(x) & set(y))
    out: dict = {"n": len(common)}
    for f in FIELDS:
        a, b = [x[c][f] for c in common], [y[c][f] for c in common]
        out[f"agree_{f}"] = percent(a, b)
        out[f"kappa_{f}"] = kappa(a, b)
    return out


def majority(values: list[bool]) -> bool | None:
    yes = sum(values)
    no = len(values) - yes
    return None if yes == no else yes > no


def reference(labels: dict[str, dict[str, dict]], case_ids: list[str]) -> tuple[dict, dict]:
    """({case_id: {field: bool | None}}, {"cases": n tied on any field, "correct": n, "faithful": n})."""
    ref, ties = {}, {"cases": 0, **{f: 0 for f in FIELDS}}
    for cid in case_ids:
        present = [labels[h][cid] for h in HUMANS if cid in labels.get(h, {})]
        ref[cid] = {f: majority([p[f] for p in present]) if present else None for f in FIELDS}
        tied = [f for f in FIELDS if present and ref[cid][f] is None]
        for f in tied:
            ties[f] += 1
        ties["cases"] += bool(tied)
    return ref, ties


def judge_scores(judge: dict[str, dict], errors: set[str], ref: dict) -> tuple[dict, dict]:
    """Accuracy against the reference per field (a judge error counts as wrong) and recall on
    reference-incorrect and reference-unfaithful cases."""
    acc, rec = {}, {}
    for f, neg in (("correct", "incorrect"), ("faithful", "unfaithful")):
        scored = [c for c, r in ref.items() if r[f] is not None]
        right = sum(1 for c in scored if c not in errors and judge[c][f] == ref[c][f])
        acc[f] = round(right / len(scored), 6) if scored else None
        negatives = [c for c in scored if ref[c][f] is False]
        caught = sum(1 for c in negatives if c not in errors and judge[c][f] is False)
        rec[neg] = round(caught / len(negatives), 6) if negatives else None
    return acc, rec


def bar(value, threshold, *, at_most: bool = False) -> dict:
    ok = value is not None and (value <= threshold if at_most else value >= threshold)
    return {"value": value, "threshold": threshold, "ok": ok}


# --- files -------------------------------------------------------------------------------------------------
def load_cases(labels_dir: Path) -> list[dict]:
    path = labels_dir / "cases.yaml"
    if not path.is_file():
        raise AgreementError(f"{path} is missing; run eval.labels.build first")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cases = data.get("cases") if isinstance(data, dict) else data
    if not cases:
        raise AgreementError(f"{path} holds no cases")
    return cases


def load_labels(path: Path, blind_to_case: dict[str, str], *, complete: bool) -> dict[str, dict]:
    if not path.is_file():
        if complete:
            raise AgreementError(f"{path} is missing")
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(data, list):
        raise AgreementError(f"{path}: expected a list of labels")
    out: dict[str, dict] = {}
    for entry in data:
        bid = entry.get("id") if isinstance(entry, dict) else None
        if bid not in blind_to_case:
            raise AgreementError(f"{path}: unknown case id {bid!r}")
        if not all(isinstance(entry.get(f), bool) for f in FIELDS):
            raise AgreementError(f"{path}: {bid} needs boolean correct and faithful")
        out[blind_to_case[bid]] = {f: entry[f] for f in FIELDS}
    missing = len(blind_to_case) - len(out)
    if complete and missing:
        raise AgreementError(f"{path} misses {missing} of {len(blind_to_case)} cases")
    return out


def load_judge(path: Path, case_ids: set[str]) -> tuple[dict, dict[str, dict], set[str]]:
    if not path.is_file():
        raise AgreementError(f"{path} is missing; run eval.judge --validate first")
    meta = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    verdicts, errors = {}, set()
    for v in meta.get("verdicts") or []:
        cid = v.get("case_id")
        if v.get("judge_error") or not all(isinstance(v.get(f), bool) for f in FIELDS):
            errors.add(cid)
        else:
            verdicts[cid] = {f: v[f] for f in FIELDS}
    missing = case_ids - set(verdicts) - errors
    if missing:
        raise AgreementError(f"{path} misses {len(missing)} of {len(case_ids)} cases")
    return meta, verdicts, errors


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def iterations_done(labels_dir: Path) -> int:
    judge = labels_dir / "judge.yaml"
    meta = yaml.safe_load(judge.read_text(encoding="utf-8")) if judge.is_file() else None
    from_judge = int((meta or {}).get("iteration") or 0)
    agreement = read_json(labels_dir / "agreement.json") or {}
    from_agreement = max((int(i.get("iteration") or 0) for i in agreement.get("iterations") or []), default=0)
    return max(from_judge, from_agreement)


# --- compute -----------------------------------------------------------------------------------------------
def compute(labels_dir: str | Path | None = None, *, labellers_only: bool = False,
            current_prompt_sha: str | None = None) -> dict:
    labels_dir = Path(labels_dir or LABELS_DIR)
    cases = load_cases(labels_dir)
    blind_to_case = {c["blind_id"]: c["case_id"] for c in cases}
    case_ids = [c["case_id"] for c in cases]
    labels = {name: load_labels(labels_dir / f"{name}.yaml", blind_to_case, complete=True) for name in LABELLERS}
    human = load_labels(labels_dir / "human.yaml", blind_to_case, complete=False)
    if human:
        labels["human"] = human
    meta, errors = {}, set()
    if not labellers_only:
        meta, labels["judge"], errors = load_judge(labels_dir / "judge.yaml", set(case_ids))
        if current_prompt_sha and meta.get("judge_prompt_sha") != current_prompt_sha:
            raise AgreementError("judge.yaml was produced by a different judge.md; run eval.judge --validate again")
    names = [s for s in SOURCES if s in labels]
    pairs = {f"{a}~{b}": pair_stats(labels[a], labels[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    ref, ties = reference(labels, case_ids)
    ab = pairs["labeller_a~labeller_b"]["kappa_correct"]
    conditions = {
        "kappa_labeller_a_labeller_b_correct": bar(ab, 0.6),
        "ties_rate": bar(round(ties["cases"] / len(case_ids), 6), TIES_MAX, at_most=True),
    }
    out: dict = {"n_cases": len(case_ids), "human_labels": len(human), "pairs": pairs, "ties": ties["cases"],
                 "ties_by_field": {f: ties[f] for f in FIELDS}}
    if labellers_only:
        out.update(conditions=conditions, labellers_agree=all(c["ok"] for c in conditions.values()),
                   computed_at=utc_now())
        return out
    acc, rec = judge_scores(labels["judge"], errors, ref)
    conditions = {
        "judge_accuracy_correct": bar(acc["correct"], 0.85),
        "judge_accuracy_faithful": bar(acc["faithful"], 0.80),
        "judge_recall_incorrect": bar(rec["incorrect"], 0.75),
        "judge_recall_unfaithful": bar(rec["unfaithful"], 0.75),
        "kappa_judge_labeller_a_correct": bar(pairs["judge~labeller_a"]["kappa_correct"], 0.6),
        "kappa_judge_labeller_b_correct": bar(pairs["judge~labeller_b"]["kappa_correct"], 0.6),
        **conditions,
        "judge_errors": bar(len(errors), 0, at_most=True),
    }
    out.update(judge_accuracy=acc, judge_recall=rec, judge_errors=len(errors), conditions=conditions,
               judge_validated=all(c["ok"] for c in conditions.values()), validated_at=meta.get("validated_at"),
               judge_prompt_sha=meta.get("judge_prompt_sha"), iteration=meta.get("iteration"),
               computed_at=utc_now())
    return out


def iteration_record(result: dict) -> dict:
    return {k: result[k] for k in ("iteration", "judge_prompt_sha", "validated_at", "n_cases", "judge_accuracy",
                                   "judge_recall", "judge_errors", "ties", "judge_validated")} | {
        "kappa_correct": {p: s["kappa_correct"] for p, s in result["pairs"].items() if p.startswith("judge~")},
        "failed": sorted(k for k, c in result["conditions"].items() if not c["ok"]),
    }


def write_agreement(result: dict, labels_dir: str | Path | None = None) -> Path:
    """Write `agreement.json`, keeping every earlier iteration's record as it was and appending this one."""
    path = Path(labels_dir or LABELS_DIR) / "agreement.json"
    previous = (read_json(path) or {}).get("iterations") or []
    iterations = list(previous)
    if result["iteration"] not in {i.get("iteration") for i in previous}:
        iterations.append(iteration_record(result))
    path.write_text(json.dumps({**result, "iterations": iterations}, indent=2) + "\n", encoding="utf-8")
    return path
