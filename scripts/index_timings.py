"""Indexer timings (AC-16) -> docs/evidence/indexer-timings.json.

    python -m scripts.index_timings [--source source] [--embedder NAME] [--batch 100] [--seed 1] [--cache-out PATH] [--keep]

On a copy of the source in database `raas_evidence`, with the configured (real) embedder:
1. cold full build: fresh database, empty embedding cache;
2. warm full build: fresh database with the cold build's embedding cache exported and imported
   (`scripts.embedding_cache`), as CI restores it;
3. incremental run after a mixed batch (20 adds, 30 edits, 10 deletes, 40 acl edits, 50 touches);
4. no-change run.
Each run is a separate indexer process; `seconds` is its wall time including interpreter start-up and model
load, `indexer_seconds` the indexer's own summary, split into model load, embedding, database and other.
Bars: cold < 600 s, warm < 120 s, no-change < 10 s.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

from app import config
from scripts import _evidence as ev
from scripts.embedding_cache import export_cache, import_cache
from scripts.mutate_corpus import mutate

DATABASE = "raas_evidence"
MIXED_BATCH = {"adds": 20, "edits": 30, "deletes": 10, "acl": 40, "touch": 50}
EXPECTED_DELTA = {"new": 20, "changed": 30, "acl_only": 40, "deleted": 10}
BARS = {"cold": 600, "warm": 120, "no_change": 10}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.index_timings", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=str(config.ROOT / "source"))
    ap.add_argument("--embedder", default=None, help="default: retrieval.embedding_model")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1, help="mutation seed")
    ap.add_argument("--cache-out", default=None, help="also keep the cold build's embedding cache export here")
    ap.add_argument("--keep", action="store_true", help="keep the raas_evidence database and the source copy")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="raas-timings-"))
    runs_env = {"RAAS_RUNS_DIR": str(work / "runs")}
    src = ev.copy_source(args.source, work / "source")
    kw = {"batch": args.batch, "embedder": args.embedder, "extra_env": runs_env}

    def step(name: str, url: str, **extra) -> dict:
        result = ev.run_timed_indexer(src, url, **kw, **extra)
        record = ev.run_record(result, url)
        print(f"{name:10s} {record['seconds']:8.1f}s  new={record['new']} changed={record['changed']} "
              f"acl_only={record['acl_only']} deleted={record['deleted']} embedded={record['chunks_embedded']} "
              f"embed={record['embedding_seconds']}s db={record['db_seconds']}s", flush=True)
        return {"summary": result["summary"], "record": record}

    url = ev.fresh_database(DATABASE)
    cold = step("cold", url)

    cache_path = work / "embeddings.npz"
    t0 = time.perf_counter()
    exported = export_cache(cache_path, url)
    export_seconds = round(time.perf_counter() - t0, 3)
    if args.cache_out:
        Path(args.cache_out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache_path, args.cache_out)

    url = ev.fresh_database(DATABASE)
    t0 = time.perf_counter()
    imported = import_cache(cache_path, url)
    import_seconds = round(time.perf_counter() - t0, 3)
    warm = step("warm", url)

    mutation = mutate(src, seed=args.seed, **MIXED_BATCH)
    incremental = step("mixed", url, mode="delta")
    no_change = step("no_change", url, mode="delta")

    records = {"cold": cold["record"], "warm": warm["record"], "incremental": incremental["record"], "no_change": no_change["record"]}
    passed = {name: records[name]["seconds"] < bar for name, bar in BARS.items()}
    delta_counts = {k: incremental["record"][k] for k in EXPECTED_DELTA}
    embed_s = cold["record"]["embedding_seconds"]
    result = {
        "all_passed": all(passed.values()),
        "passed": passed,
        "bars_seconds": BARS,
        "bar_measure": "seconds = wall time of the indexer process (start-up, imports and model load included)",
        "database": DATABASE,
        "source_documents": cold["record"]["new"],
        "embedder": cold["summary"]["embedder"],
        "batch": args.batch,
        "cold": records["cold"],
        "warm": {**records["warm"], "cache_import": {"rows": imported, "seconds": import_seconds},
                 "cache_export": {"rows": exported, "seconds": export_seconds}},
        "incremental": {**records["incremental"], "mutation": {k: len(v) for k, v in mutation.items()}, "mutation_seed": args.seed,
                        "expected": EXPECTED_DELTA, "matches_expected": delta_counts == EXPECTED_DELTA},
        "no_change": {**records["no_change"], "zero_work": all(records["no_change"][k] == 0 for k in (*EXPECTED_DELTA, "chunks_embedded"))},
        "embedding_chunks_per_second": round(cold["record"]["chunks_embedded"] / embed_s, 1) if embed_s else None,
        "host_slept_seconds": round(sum(r["host_slept_seconds"] for r in records.values()), 1),
        "seconds": round(time.perf_counter() - t_start, 1),
        "host": ev.host_info(),
        **ev.provenance(),
    }
    path = ev.write_evidence("indexer-timings", result)
    if not args.keep:
        ev.drop_database(DATABASE)
        shutil.rmtree(work, ignore_errors=True)
    print(f"cold={records['cold']['seconds']}s warm={records['warm']['seconds']}s no_change={records['no_change']['seconds']}s "
          f"passed={passed} -> {path}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
