"""Retrieval eval (spec §4 Retrieval metrics): free, no model calls.

    python -m eval.retrieval [--mode hybrid|vector|keyword] [--k 8] [--database DB] [--source DIR]
                             [--questions PATH] [--out runs/retrieval-<ts>.json] [--second-hop config|on|off]

Each question is asked as its asker through the public `app.retrieval.search_permitted` only (SQL permission
filter and source recheck both on), or, with `second_hop`, through `app.second_hop.search(..., enabled=True)`,
whose two searches are both `search_permitted`'s. `evaluate()` is first-hop unless asked; only the CLI reads
`retrieval.second_hop.enabled` (`--second-hop config`, the default). Per category, per tier and overall:

- `recall_at_k`, `any_gold_at_k`, `mrr` over answerable questions (`expect_refusal: false`): all gold docs in
  the top k; at least one; reciprocal of the 1-based hit position of the first gold doc's chunk (0 if none).
- `stale_rate` over `superseded` questions: a hit whose doc is in a gold doc's `supersedes` chain.
- `leak_rate` over all questions: a hit whose doc the asker can't open per `source/` (fail closed).
- `p50_ms`, `p95_ms` of the `search_permitted` call.

The output also records `vector_generic_plans` for the run's connection (must be 0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app import config, db, embed, retrieval
from app import second_hop as hop
from eval.common import SourceTruth, load_questions, provenance, require_source
from eval.fingerprint import corpus_fingerprint

MODES = ("hybrid", "vector", "keyword")
SLICES = (("by_category", "category"), ("by_tier", "tier"))
SECOND_HOP_CHOICES = ("config", "on", "off")


def ask(question: dict, *, mode: str, k: int, conn, source: Path, truth: SourceTruth, second_hop: bool = False) -> dict:
    """One question through `search_permitted` (or the second hop), scored; the per-question row of the output."""
    t0 = time.perf_counter()
    if second_hop:
        hits = hop.search(question["asker"], question["question"], k, mode=mode, conn=conn, source_dir=str(source),
                          enabled=True).kept
    else:
        hits = retrieval.search_permitted(question["asker"], question["question"], k, mode=mode, conn=conn,
                                          source_dir=str(source))
    ms = (time.perf_counter() - t0) * 1000
    hits = list(hits)[:k]
    docs_in_order = [h.doc_id for h in hits]
    retrieved_docs = list(dict.fromkeys(docs_in_order))
    gold = list(question.get("gold_docs") or [])
    answerable = not question.get("expect_refusal")
    first_gold = next((i for i, d in enumerate(docs_in_order, start=1) if d in gold), None)
    stale_docs = {s for g in gold for s in truth.superseded_docs(g)}
    leaked = sorted({d for d in retrieved_docs if not truth.can_open(question["asker"], d)})
    return {
        "question_id": question["id"],
        "category": question.get("category"),
        "tier": question.get("tier"),
        "hard_kind": question.get("hard_kind"),
        "asker": question["asker"],
        "expect_refusal": bool(question.get("expect_refusal")),
        "gold_docs": gold,
        "retrieved_doc_ids": retrieved_docs,
        "retrieved_chunk_ids": [h.chunk_id for h in hits],
        "fully_recalled": bool(answerable and gold and set(gold) <= set(retrieved_docs)),
        "any_gold": bool(answerable and set(gold) & set(retrieved_docs)),
        "first_gold_rank": first_gold if answerable else None,
        "stale": bool(question.get("category") == "superseded" and stale_docs & set(retrieved_docs)),
        "leaked_doc_ids": leaked,
        "ms": round(ms, 2),
    }


def _mean(values: list[float]) -> float | None:
    """Unrounded, so the gate's one-question tolerance compares exact fractions."""
    return sum(values) / len(values) if values else None


def _pct(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 2) if values else None


def slice_metrics(rows: list[dict]) -> dict:
    """The §4 metrics over one slice of per-question rows."""
    answerable = [r for r in rows if not r["expect_refusal"] and r["gold_docs"]]
    superseded = [r for r in rows if r["category"] == "superseded"]
    ms = [r["ms"] for r in rows]
    return {
        "n_questions": len(rows),
        "n_answerable": len(answerable),
        "n_superseded": len(superseded),
        "recall_at_k": _mean([1.0 if r["fully_recalled"] else 0.0 for r in answerable]),
        "any_gold_at_k": _mean([1.0 if r["any_gold"] else 0.0 for r in answerable]),
        "mrr": _mean([1.0 / r["first_gold_rank"] if r["first_gold_rank"] else 0.0 for r in answerable]),
        "fully_recalled": sum(1 for r in answerable if r["fully_recalled"]),
        "stale_rate": _mean([1.0 if r["stale"] else 0.0 for r in superseded]),
        "leak_rate": _mean([1.0 if r["leaked_doc_ids"] else 0.0 for r in rows]),
        "leaks": sum(1 for r in rows if r["leaked_doc_ids"]),
        "p50_ms": _pct(ms, 50),
        "p95_ms": _pct(ms, 95),
    }


def metrics(rows: list[dict]) -> dict:
    out: dict = {"overall": slice_metrics(rows)}
    for key, field in SLICES:
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(str(r[field]), []).append(r)
        out[key] = {name: slice_metrics(group) for name, group in sorted(groups.items())}
    return out


def evaluate(questions: list[dict], *, mode: str, k: int, conn, source: Path, truth: SourceTruth | None = None,
             second_hop: bool = False) -> dict:
    """Rows and metrics for one setting; `conn` and `truth` can be shared across settings."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    truth = truth or SourceTruth(source)
    rows = [ask(q, mode=mode, k=k, conn=conn, source=source, truth=truth, second_hop=second_hop) for q in questions]
    return {"mode": mode, "k": k, "second_hop": bool(second_hop), "n_questions": len(rows), "metrics": metrics(rows),
            "questions": rows}


def second_hop_flag(choice: str) -> bool:
    """`--second-hop`: `config` reads `retrieval.second_hop.enabled`; `on` and `off` override it."""
    if choice not in SECOND_HOP_CHOICES:
        raise ValueError(f"second_hop must be one of {SECOND_HOP_CHOICES}")
    if choice == "config":
        return bool(hop.settings().get("enabled", False))
    return choice == "on"


def database_url(database: str | None) -> str:
    if not database:
        return config.database_url()
    if "://" in database:
        return database
    return db.with_database(config.database_url(), database)


def vector_generic_plans(conn) -> int:
    """Generic plans Postgres has used for the vector ranker's prepared statement on `conn` (0 when unprepared).

    Read at the end of a run on the connection the run used: a generic plan does exact search instead of
    HNSW, so any value above 0 means hits depended on the connection's history. Every prepared statement with
    pgvector's distance operator counts, so a reformatted ranker query can't slip past the match; the
    statement is filtered in Python so this query never matches itself.
    """
    rows = conn.execute("SELECT statement, generic_plans FROM pg_prepared_statements", prepare=False).fetchall()
    return sum(int(generic or 0) for statement, generic in rows if "<=>" in statement)


def index_embedder(conn) -> str | None:
    try:
        row = conn.execute("SELECT stats->>'embedder' FROM index_runs ORDER BY run_id DESC LIMIT 1").fetchone()
    except Exception:
        return None
    return row[0] if row else None


def record(result: dict, *, url: str, source: Path, questions_path: Path | None, idx_embedder: str | None,
           generic_plans: int) -> dict:
    """`result` plus every §4 provenance field."""
    return {
        "mode": result["mode"],
        "k": result["k"],
        "second_hop": result["second_hop"],
        **provenance(url, source, embed.get_embedder().name),
        "index_embedder": idx_embedder,
        "vector_generic_plans": generic_plans,
        "corpus_fingerprint": corpus_fingerprint(source, questions_path),
        "questions_path": str(questions_path or config.ROOT / "eval" / "questions.yaml"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "complete": True,
        "n_questions": result["n_questions"],
        "metrics": result["metrics"],
        "questions": result["questions"],
    }


def default_out(prefix: str = "retrieval") -> Path:
    return config.ROOT / "runs" / f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"


def write_json(path: Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def run(*, mode: str = "hybrid", k: int = 8, database: str | None = None, source_dir: str | Path | None = None,
        questions_path: str | Path | None = None, out: str | Path | None = None, second_hop: bool = False) -> dict:
    source = require_source(source_dir)
    qpath = Path(questions_path) if questions_path else None
    questions = load_questions(qpath)
    url = database_url(database)
    with db.connect(url, autocommit=True) as conn:
        result = evaluate(questions, mode=mode, k=k, conn=conn, source=source, second_hop=second_hop)
        generic = vector_generic_plans(conn)
        idx = index_embedder(conn)
    data = record(result, url=url, source=source, questions_path=qpath, idx_embedder=idx, generic_plans=generic)
    data["path"] = str(write_json(Path(out) if out else default_out(), data))
    return data


def brief(data: dict) -> dict:
    o = data["metrics"]["overall"]
    hard = data["metrics"]["by_tier"].get("hard", {})
    return {"mode": data["mode"], "k": data["k"], "second_hop": data["second_hop"], "recall_at_k": o["recall_at_k"], "hard_recall_at_k": hard.get("recall_at_k"),
            "mrr": o["mrr"], "stale_rate": o["stale_rate"], "leak_rate": o["leak_rate"], "p95_ms": o["p95_ms"],
            "vector_generic_plans": data["vector_generic_plans"], "path": data.get("path")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.retrieval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--database", default=None, help="database name or URL (default DATABASE_URL)")
    ap.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    ap.add_argument("--out", default=None, help="output file (default runs/retrieval-<ts>.json)")
    ap.add_argument("--second-hop", choices=SECOND_HOP_CHOICES, default="config",
                    help="config (retrieval.second_hop.enabled), on or off")
    args = ap.parse_args(argv)
    data = run(mode=args.mode, k=args.k, database=args.database, source_dir=args.source,
               questions_path=args.questions, out=args.out, second_hop=second_hop_flag(args.second_hop))
    print(json.dumps(brief(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
