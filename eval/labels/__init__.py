"""Labelled cases for judge validation: build, human labelling, labeller transcript audit, agreement."""

from __future__ import annotations

from pathlib import Path

from app import config

LABELS_DIR = config.ROOT / "eval" / "labels"
ORIGINS = ("real", "wrong_value", "stale_value", "unsupported_claim", "decoy_as_contrast", "false_refusal",
           "partial_multi", "correct_paraphrase")
PERTURBATIONS = ORIGINS[1:]
BLIND_FIELDS = ("id", "question", "expected_facts", "forbidden", "sources", "answer")
CASE_FIELDS = ("case_id", "blind_id", "question_id", "question", "expected_facts", "forbidden", "sources",
               "answer", "origin")


def labels_path(name: str, labels_dir: str | Path | None = None) -> Path:
    return Path(labels_dir or LABELS_DIR) / name
