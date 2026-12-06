"""Answer metrics over eval result lines (spec §4 Answer metrics).

Each metric is a fraction with its own denominator `n`; `summarize` reports it overall, per category and per
tier as `{overall, n, by_category: {cat: {value, n}}, by_tier: {...}}`, with `overall: None` when `n` is 0.
String match is reported next to the judge, never gated. For `expect_refusal` questions both string match and
the judge count an answer as correct only when it is the no-answer text.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

from app import config
from app.answer import CITATION_RE

METRICS = (
    "string_correct", "judge_correct", "judge_faithful", "refusal_accuracy", "false_refusal_rate",
    "wrong_version_rate", "raw_citation_validity", "citation_precision", "citation_recall",
)


def no_answer_text() -> str:
    return config.get("answer.no_answer")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def is_refusal(answer: str) -> bool:
    return (answer or "").strip() == no_answer_text()


def contains(answer: str, value: str) -> bool:
    return _norm(value) in _norm(answer)


def string_correct(answer: str, answer_facts: list[list[str]], forbidden: list[str], expect_refusal: bool) -> bool:
    """Every fact set has an alternate in the answer and no forbidden value appears; refusal questions: the
    answer is the no-answer text."""
    if expect_refusal:
        return is_refusal(answer)
    if is_refusal(answer):
        return False
    facts_ok = all(any(contains(answer, alt) for alt in alts) for alts in answer_facts or [])
    return facts_ok and not any(contains(answer, v) for v in forbidden or [])


# --- per-metric counts: each returns (numerator, denominator) for a list of rows -----------------------
Row = dict
Counter = Callable[[list[Row], dict[str, dict], dict[str, list[str]]], tuple[float, int]]


def _q(questions: dict[str, dict], row: Row) -> dict:
    return questions.get(row["question_id"], {})


def _string_correct(rows, questions, raw):
    return sum(1 for r in rows if r.get("string_correct")), len(rows)


def _judged(rows):
    return [r for r in rows if r.get("judge") is not None or r.get("judge_error")]


def _judge_correct(rows, questions, raw):
    judged = _judged(rows)
    return sum(1 for r in judged if (r.get("judge") or {}).get("correct") is True), len(judged)


def _judge_faithful(rows, questions, raw):
    judged = _judged(rows)
    return sum(1 for r in judged if (r.get("judge") or {}).get("faithful") is True), len(judged)


def _refusal_accuracy(rows, questions, raw):
    return sum(1 for r in rows if is_refusal(r["answer"]) == bool(r["expect_refusal"])), len(rows)


def _false_refusal_rate(rows, questions, raw):
    answerable = [r for r in rows if not r["expect_refusal"]]
    return sum(1 for r in answerable if is_refusal(r["answer"])), len(answerable)


def _wrong_version_rate(rows, questions, raw):
    sup = [r for r in rows if r.get("category") == "superseded"]
    return sum(1 for r in sup if any(contains(r["answer"], v) for v in _q(questions, r).get("forbidden") or [])), len(sup)


def _raw_citation_validity(rows, questions, raw):
    valid = cited = 0
    for r in rows:
        shown = {h["chunk_id"] for h in r.get("retrieved") or []}
        ids = raw.get(r["question_id"], [])
        cited += len(ids)
        valid += sum(1 for c in ids if c in shown)
    return valid, cited


def _cited_docs(row: Row) -> set[str]:
    return {c["doc_id"] for c in row.get("citations") or []}


def _citation_precision(rows, questions, raw):
    good = total = 0
    for r in rows:
        if r["expect_refusal"]:
            continue
        docs = _cited_docs(r)
        gold = set(_q(questions, r).get("gold_docs") or [])
        good += len(docs & gold)
        total += len(docs)
    return good, total


def _citation_recall(rows, questions, raw):
    hit = total = 0
    for r in rows:
        if r["expect_refusal"]:
            continue
        gold = set(_q(questions, r).get("gold_docs") or [])
        hit += len(_cited_docs(r) & gold)
        total += len(gold)
    return hit, total


COUNTERS: dict[str, Counter] = {
    "string_correct": _string_correct,
    "judge_correct": _judge_correct,
    "judge_faithful": _judge_faithful,
    "refusal_accuracy": _refusal_accuracy,
    "false_refusal_rate": _false_refusal_rate,
    "wrong_version_rate": _wrong_version_rate,
    "raw_citation_validity": _raw_citation_validity,
    "citation_precision": _citation_precision,
    "citation_recall": _citation_recall,
}


def raw_citations(calls: Iterable[dict]) -> dict[str, list[str]]:
    """Chunk ids cited in the raw reply of each question's last `answer` call (call-log order)."""
    out: dict[str, list[str]] = {}
    for call in calls:
        if call.get("purpose") == "answer" and call.get("question_id") and call.get("raw_text") is not None:
            out[call["question_id"]] = CITATION_RE.findall(call["raw_text"])
    return out


def _value(num: float, n: int) -> float | None:
    return round(num / n, 6) if n else None


def _metric(name: str, rows: list[Row], questions: dict[str, dict], raw: dict[str, list[str]]) -> dict:
    count = COUNTERS[name]
    num, n = count(rows, questions, raw)
    out = {"overall": _value(num, n), "n": n}
    for key, field in (("by_category", "category"), ("by_tier", "tier")):
        groups: dict[str, list[Row]] = {}
        for r in rows:
            groups.setdefault(str(r.get(field)), []).append(r)
        out[key] = {}
        for g in sorted(groups):
            gn, gd = count(groups[g], questions, raw)
            out[key][g] = {"value": _value(gn, gd), "n": gd}
    return out


def disagreements(rows: list[Row]) -> list[dict]:
    out = []
    for r in rows:
        verdict = r.get("judge") or {}
        if verdict.get("correct") is None:
            continue
        if bool(r.get("string_correct")) != verdict["correct"]:
            out.append({"question_id": r["question_id"], "string_correct": bool(r.get("string_correct")),
                        "judge_correct": verdict["correct"], "judge_reason": verdict.get("reason", "")})
    return out


def permission_denied(rows: list[Row]) -> dict:
    denied = [r for r in rows if r.get("category") == "permission_denied"]
    refused = [r for r in denied if is_refusal(r["answer"])]
    return {"n": len(denied), "refused": len(refused),
            "unrefused": [r["question_id"] for r in denied if not is_refusal(r["answer"])]}


def summarize(rows: list[Row], questions: dict[str, dict], calls: Iterable[dict]) -> dict:
    """Every answer metric, `judge_errors`, `disagreements` and the permission_denied refusal counts."""
    raw = raw_citations(calls)
    return {
        "metrics": {name: _metric(name, rows, questions, raw) for name in METRICS},
        "judge_errors": sum(1 for r in rows if r.get("judge_error")),
        "disagreements": disagreements(rows),
        "permission_denied": permission_denied(rows),
    }
