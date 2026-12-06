"""Full build of a scaled corpus (AC-18) -> docs/evidence/scale-10x.json (or scale-<N>x.json).

    python -m scripts.scale_run [--scale 10] [--embedder NAME] [--batch 100] [--workdir DIR] [--keep]

Generates the scale-N corpus into a work directory (never the canonical `source/`), checks that its planted
documents, plants manifest and questions are byte-identical to a scale-1 generation and to the committed
`eval/questions.yaml`, then runs a cold full build (empty embedding cache, configured real embedder) into
database `raas_10x` (`raas_<N>x` for other scales) while sampling the resident memory of the indexer process
and its children with psutil. Records documents, chunks, seconds split into embedding / database / other,
database and index sizes, peak RSS (bar: under 2 GB), host and provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import psycopg

from app import config
from corpus.generate import generate
from scripts import _evidence as ev
from scripts.mutate_corpus import doc_files, inventory

RSS_BAR_MB = 2048
SEED = 7


def planted_hash(source: Path) -> dict:
    """sha256 over every planted document (doc_id, connector, path, body bytes, sidecar bytes) in doc_id order."""
    planted = set(json.loads((source / "_plants.json").read_text())["planted_docs"])
    docs = sorted((d for d in inventory(source) if d["meta"]["doc_id"] in planted), key=lambda d: d["meta"]["doc_id"])
    h = hashlib.sha256()
    for d in docs:
        doc, side = doc_files(source, d["connector"], d["path"])
        for part in (d["meta"]["doc_id"], d["connector"], d["path"]):
            h.update(part.encode() + b"\0")
        h.update(doc.read_bytes() + b"\0" + side.read_bytes() + b"\0")
    return {"documents": len(docs), "expected": len(planted), "sha256": h.hexdigest()}


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sizes(url: str) -> dict:
    mb = lambda b: round(b / 2**20, 1)  # noqa: E731
    with psycopg.connect(url) as conn:
        db_bytes = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
        tables = {
            name: {"total_mb": mb(total), "table_mb": mb(table), "indexes_mb": mb(idx)}
            for name, total, table, idx in conn.execute(
                "SELECT c.relname, pg_total_relation_size(c.oid), pg_relation_size(c.oid), pg_indexes_size(c.oid) "
                "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = 'public' AND c.relkind = 'r' ORDER BY pg_total_relation_size(c.oid) DESC"
            ).fetchall()
        }
        indexes = {
            name: {"table": table, "mb": mb(size), "method": method}
            for name, table, size, method in conn.execute(
                "SELECT i.relname, t.relname, pg_relation_size(i.oid), am.amname FROM pg_index x "
                "JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_class t ON t.oid = x.indrelid "
                "JOIN pg_am am ON am.oid = i.relam JOIN pg_namespace n ON n.oid = t.relnamespace "
                "WHERE n.nspname = 'public' ORDER BY pg_relation_size(i.oid) DESC"
            ).fetchall()
        }
    return {"database_mb": mb(db_bytes), "tables": tables, "indexes": indexes}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.scale_run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", type=int, default=10)
    ap.add_argument("--embedder", default=None, help="default: retrieval.embedding_model")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--workdir", default=None, help="where to generate the corpora (default: a temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the generated corpora and the database")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    database = f"raas_{args.scale}x"
    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix=f"raas-scale{args.scale}-"))
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    gen = generate(work / "source", seed=SEED, scale=args.scale, questions_path=work / "questions-scaled.yaml")
    generate_seconds = round(time.perf_counter() - t0, 1)
    print(f"generated scale {args.scale}: {gen['documents']} documents in {generate_seconds}s", flush=True)
    generate(work / "source-1", seed=SEED, scale=1, questions_path=work / "questions-1.yaml")

    hashes = {
        "planted_docs": {"scaled": planted_hash(work / "source"), "scale_1": planted_hash(work / "source-1")},
        "plants_manifest": {"scaled": file_sha(work / "source" / "_plants.json"), "scale_1": file_sha(work / "source-1" / "_plants.json")},
        "questions": {
            "scaled": file_sha(work / "questions-scaled.yaml"),
            "scale_1": file_sha(work / "questions-1.yaml"),
            "committed": file_sha(config.ROOT / "eval" / "questions.yaml"),
        },
    }
    p = hashes["planted_docs"]
    planted_identical = (
        p["scaled"] == p["scale_1"] and p["scaled"]["documents"] == p["scaled"]["expected"]
        and hashes["plants_manifest"]["scaled"] == hashes["plants_manifest"]["scale_1"]
        and len(set(hashes["questions"].values())) == 1
    )
    shutil.rmtree(work / "source-1", ignore_errors=True)
    print(f"planted_identical={planted_identical}", flush=True)

    url = ev.fresh_database(database)
    result = ev.run_timed_indexer(work / "source", url, batch=args.batch, embedder=args.embedder, timeout=4 * 3600,
                                  extra_env={"RAAS_RUNS_DIR": str(work / "runs")})
    record = ev.run_record(result, url)
    space = sizes(url)
    embed_s = record["embedding_seconds"]
    out = {
        "scale": args.scale,
        "planted_identical": planted_identical,
        "peak_rss_mb": record["peak_rss_mb"],
        "peak_rss_bar_mb": RSS_BAR_MB,
        "rss_under_bar": record["peak_rss_mb"] < RSS_BAR_MB,
        "rss_measure": "psutil RSS of the indexer process plus its children, sampled every 0.25 s",
        "documents": record["documents"],
        "chunks": record["chunks"],
        "seconds": record["seconds"],
        "indexer_seconds": record["indexer_seconds"],
        "embedding_seconds": embed_s,
        "db_seconds": record["db_seconds"],
        "model_load_seconds": record["model_load_seconds"],
        "other_seconds": record["other_seconds"],
        "chunks_embedded": record["chunks_embedded"],
        "cache_hits": record["cache_hits"],
        "embedding_chunks_per_second": round(record["chunks_embedded"] / embed_s, 1) if embed_s else None,
        "host_slept_seconds": record["host_slept_seconds"],
        "embedder": result["summary"]["embedder"],
        "batch": args.batch,
        "database": database,
        "sizes": space,
        "generated": {k: gen[k] for k in ("documents", "sharepoint", "gcs", "planted", "restricted")},
        "generate_seconds": generate_seconds,
        "hashes": hashes,
        "build": record,
        "seconds_total": round(time.perf_counter() - t_start, 1),
        "host": ev.host_info(),
        **ev.provenance(),
    }
    name = "scale-10x" if args.scale == 10 else f"scale-{args.scale}x"
    path = ev.write_evidence(name, out)
    if not args.keep:
        ev.drop_database(database)
        if not args.workdir:
            shutil.rmtree(work, ignore_errors=True)
    print(f"documents={out['documents']} chunks={out['chunks']} seconds={out['seconds']} peak_rss_mb={out['peak_rss_mb']} "
          f"planted_identical={planted_identical} -> {path}")
    return 0 if planted_identical and out["rss_under_bar"] else 1


if __name__ == "__main__":
    sys.exit(main())
