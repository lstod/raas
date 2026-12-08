"""The README's answer-quality figures are the committed baseline's means; the Q2 rows match their evidence."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_answer_quality_row_matches_the_baseline():
    baseline = json.loads((ROOT / "eval" / "baseline.json").read_text())
    row = next(line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith("| Answer quality"))
    for metric in ("judge_correct", "judge_faithful", "refusal_accuracy", "raw_citation_validity",
                   "citation_precision"):
        assert f"{baseline['metrics'][metric]['mean']:.3f}" in row, metric
    jc = baseline["metrics"]["judge_correct"]
    assert f"({jc['min']:.3f} to {jc['max']:.3f})" in row


def readme_row(prefix: str) -> str:
    return next(line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith(f"| {prefix}"))


def test_failure_breakdown_row_matches_its_evidence():
    data = json.loads((ROOT / "docs" / "evidence" / "failure-breakdown.json").read_text())
    row = readme_row("Failure breakdown (3 baseline runs)")
    assert "(docs/evidence/failure-breakdown.json)" in row
    jc = data["pooled"]["judge_correct"]
    assert f"{jc['failures']} judge-correct failures" in row
    assert f"{jc['by_cause']['retrieval_miss_outside_top40']} had no chunk" in row
    assert f"({data['recommendation']['buckets']['second_hop_retrieval']['count']} bridge failures" in row


def test_ab_row_states_the_result_and_links_both_evidence_files():
    data = json.loads((ROOT / "docs" / "evidence" / "second-hop-ab.json").read_text())
    row = readme_row("Second-hop retrieval A/B (pre-registered)")
    assert data["result"] in ("pass", "fail") and f"Result `{data['result']}`" in row
    assert "(docs/evidence/second-hop-ab.json)" in row and "(docs/evidence/failure-breakdown.json)" in row
    ci, allr = data["unfaithful"]["changed_input"], data["unfaithful"]["all_rows"]
    assert f"C {ci['C']}, T {ci['T']} (gated" in row and f"C {allr['C']}, T {allr['T']} (reported" in row
    held, ev = data["precheck"]["heldout"], data["precheck"]["eval_set_extraction"]
    assert f"extracted {held['intermediate_extracted_rate']:.3f}, kept after filter and cap {held['intermediate_kept_rate']:.3f}" in row
    assert f"extracted {ev['extracted_rate']:.3f}, kept {ev['kept_rate']:.3f}" in row
    assert held["note"] in row and data["tuning_note"] in row
    assert "CI's retrieval eval scores the merged list" in row
