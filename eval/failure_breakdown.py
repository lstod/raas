"""Answer-eval failures by question category and cause (spec §4 Failure definitions, Causes, Ranks): free, no
model calls.

    python -m eval.failure_breakdown ranks [--database NAME] [--source DIR] [--questions PATH] [--out PATH]

`ranks` asks every answerable question once as its asker through the public `search_permitted(asker, question,
40)` (first hop only, SQL permission filter and source recheck on) on one connection, and records the top-40
chunk ids, the 1-based rank of every gold document's first chunk and of the first chunk holding an alternate
of every answer-fact set (`eval.metrics.contains`; null when not in the 40). Its HNSW graph is a different build
from every run it is later read against, which the file's `label` says. Exits 1 without writing when the
vector ranker used a generic plan on the run's connection.
"""

from __future__ import annotations

import argparse
import json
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


# --- CLI ------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.failure_breakdown", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ranks", help="gold document and answer-fact ranks from a local first-hop rerun")
    r.add_argument("--database", default=None, help="database name or URL (default DATABASE_URL)")
    r.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    r.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    r.add_argument("--out", default=None, help="output file (default runs/gold-ranks-<ts>.json)")
    args = ap.parse_args(argv)
    if args.cmd == "ranks":
        code, data = ranks(database=args.database, source_dir=args.source, questions_path=args.questions,
                           out=args.out)
        print(json.dumps({"path": data.get("path"), "questions": len(data["questions"]),
                          "vector_generic_plans": data["vector_generic_plans"]}))
        return code
    return 2


if __name__ == "__main__":
    sys.exit(main())
