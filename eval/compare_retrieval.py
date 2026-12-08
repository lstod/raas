"""Retrieval against weaker search settings (spec §4, AC-2): free, one process, one connection.

    python -m eval.compare_retrieval [--database DB] [--source DIR] [--questions PATH]
                                     [--out docs/evidence/retrieval-comparison.json]

Runs the retrieval eval for hybrid k=8, keyword-only k=8, vector-only k=8 and hybrid k=3 and records
`separation`: `hard_recall_hybrid8` and, per weaker setting, its hard-tier recall and `margin_questions` =
(hard questions fully recalled by hybrid k=8) - (hard questions fully recalled by that setting);
`separates = hard_recall_hybrid8 < 1.0 and every margin_questions >= 1`. Exits 1 naming the failing settings
when `separates` is false (a corpus-indexer finding, never patched here by tuning retrieval). Also records
`vector_generic_plans` for the shared connection and exits 1 when it is not 0 (the measurement then depended on
the connection's history).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app import config, db, embed
from eval import retrieval as rmod
from eval.common import SourceTruth, load_questions, provenance, require_source
from eval.fingerprint import corpus_fingerprint

OUT = config.ROOT / "docs" / "evidence" / "retrieval-comparison.json"
BASELINE = "hybrid_k8"
SETTINGS = {
    "hybrid_k8": ("hybrid", 8),
    "keyword_k8": ("keyword", 8),
    "vector_k8": ("vector", 8),
    "hybrid_k3": ("hybrid", 3),
}


def hard_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["tier"] == "hard" and not r["expect_refusal"] and r["gold_docs"]]


def hard_recalled(rows: list[dict]) -> list[str]:
    return sorted(r["question_id"] for r in hard_rows(rows) if r["fully_recalled"])


def separation(rows_by_setting: dict[str, list[dict]]) -> dict:
    base = rows_by_setting[BASELINE]
    n_hard = len(hard_rows(base))
    base_recalled = len(hard_recalled(base))
    hard_recall = base_recalled / n_hard if n_hard else None
    weaker = {}
    for name, rows in rows_by_setting.items():
        if name == BASELINE:
            continue
        recalled = len(hard_recalled(rows))
        weaker[name] = {
            "hard_recall": recalled / n_hard if n_hard else None,
            "hard_fully_recalled": recalled,
            "margin_questions": base_recalled - recalled,
        }
    failing = []
    if hard_recall is None or hard_recall >= 1.0:
        failing.append(BASELINE)
    failing += [name for name, w in weaker.items() if w["margin_questions"] < 1]
    return {
        "n_hard": n_hard,
        "hard_recall_hybrid8": hard_recall,
        "hard_fully_recalled_hybrid8": base_recalled,
        "weaker": weaker,
        "failing": failing,
        "separates": not failing,
    }


def compare(questions: list[dict], *, conn, source: Path) -> dict[str, dict]:
    truth = SourceTruth(source)
    return {name: rmod.evaluate(questions, mode=mode, k=k, conn=conn, source=source, truth=truth)
            for name, (mode, k) in SETTINGS.items()}


def run(*, database: str | None = None, source_dir: str | Path | None = None,
        questions_path: str | Path | None = None, out: str | Path | None = None) -> dict:
    source = require_source(source_dir)
    qpath = Path(questions_path) if questions_path else None
    questions = load_questions(qpath)
    url = rmod.database_url(database)
    with db.connect(url, autocommit=True) as conn:
        results = compare(questions, conn=conn, source=source)
        generic = rmod.vector_generic_plans(conn)
        idx = rmod.index_embedder(conn)
    data = {
        **provenance(url, source, embed.get_embedder().name),
        "index_embedder": idx,
        "vector_generic_plans": generic,
        "corpus_fingerprint": corpus_fingerprint(source, qpath),
        "n_questions": len(questions),
        "settings": {
            name: {"mode": r["mode"], "k": r["k"], "second_hop": r["second_hop"], "metrics": r["metrics"],
                   "hard_fully_recalled": hard_recalled(r["questions"])}
            for name, r in results.items()
        },
        "separation": separation({name: r["questions"] for name, r in results.items()}),
    }
    data["path"] = str(rmod.write_json(Path(out) if out else OUT, data))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.compare_retrieval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--database", default=None, help="database name or URL (default DATABASE_URL)")
    ap.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    ap.add_argument("--out", default=None, help="output file (default docs/evidence/retrieval-comparison.json)")
    args = ap.parse_args(argv)
    data = run(database=args.database, source_dir=args.source, questions_path=args.questions, out=args.out)
    sep = data["separation"]
    print(json.dumps({"separation": sep, "vector_generic_plans": data["vector_generic_plans"], "path": data["path"]}))
    code = 0
    if data["vector_generic_plans"] != 0:
        print(f"vector_generic_plans is {data['vector_generic_plans']}, not 0: the vector ranker used a cached generic "
              "plan, so this measurement depends on connection history", file=sys.stderr)
        code = 1
    if not sep["separates"]:
        print(f"separation fails for: {', '.join(sep['failing'])} (report to corpus-indexer; do not tune retrieval)",
              file=sys.stderr)
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
