"""The README's answer-quality figures are the committed baseline's means."""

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
