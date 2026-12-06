"""Indexer kill test (AC-12) -> docs/evidence/indexer-kill.json.

    python -m scripts.kill_test_indexer [--docs 600] [--embedder hash] [--seed 7]

For a full build and for a delta run that touches both connectors and the directory, kill `python -m
indexer.run` at each kill point (after_classify, mid_embed, after_upsert_before_cursor) and once with SIGKILL
after a seeded random delay, re-run it to completion, and compare the index fingerprint (documents, chunks,
group_members, cursors) with a clean build of the same source in another database.
"""

from __future__ import annotations

import argparse
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from app import config, db
from indexer.fingerprint import index_fingerprint
from indexer.run import KILL_POINTS
from scripts import _evidence as ev
from scripts.mutate_corpus import mutate

KILL_BATCH = 2
MUTATION = {"adds": 15, "edits": 25, "deletes": 8, "acl": 25, "touch": 15, "membership": 6}


def fingerprint(url: str) -> dict:
    with db.connect(url) as conn:
        return index_fingerprint(conn)


def committed_state(url: str) -> dict:
    with db.connect(url) as conn:
        return {
            "documents": conn.execute("SELECT count(*) FROM documents").fetchone()[0],
            "cursors": dict(conn.execute("SELECT connector, cursor FROM index_cursors ORDER BY connector").fetchall()),
        }


def timed_build(source: Path, url: str, **kw) -> tuple[dict, float]:
    t0 = time.perf_counter()
    summary = ev.run_indexer(source, url, **kw)
    return summary, round(time.perf_counter() - t0, 3)


def startup_seconds() -> float:
    """Wall time of starting the indexer process without doing any work (imports, arg parsing)."""
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", "indexer.run", "--help"], cwd=config.ROOT, env=ev.indexer_env(""),
                   capture_output=True, check=True)
    return round(time.perf_counter() - t0, 3)


def kill_case(source: Path, url: str, point: str, *, batch: int, embedder: str, delay: float | None) -> dict:
    cmd = ev.indexer_cmd(source, batch=batch, embedder=embedder)
    if point == "sigkill":
        proc = subprocess.Popen(cmd, cwd=config.ROOT, env=ev.indexer_env(url), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc.wait(timeout=delay)
            killed = False
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGKILL)
            proc.wait()
            killed = True
        return {"exit_code": proc.returncode, "killed": killed}
    env = ev.indexer_env(url, RAAS_KILL_AT=point, RAAS_KILL_BATCH=str(KILL_BATCH))
    proc = subprocess.run(cmd, cwd=config.ROOT, env=env, capture_output=True, text=True, timeout=3600)
    return {"exit_code": proc.returncode, "killed": proc.returncode == 137, "kill_batch": KILL_BATCH}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.kill_test_indexer", description=__doc__.split("\n\n")[0])
    ap.add_argument("--docs", type=int, default=600, help="generator document count (reduced corpus)")
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--seed", type=int, default=7, help="seed for the SIGKILL delays and the mutation")
    ap.add_argument("--batch", type=int, default=100, help="indexer batch size for the full build")
    ap.add_argument("--delta-batch", type=int, default=25, help="indexer batch size for the delta run")
    ap.add_argument("--keep", action="store_true", help="keep the raas_kill_* databases")
    args = ap.parse_args(argv)

    from corpus.generate import generate

    t_start = time.perf_counter()
    rng = random.Random(args.seed)
    work = Path(tempfile.mkdtemp(prefix="raas-kill-"))
    base = work / "base" / "source"
    generate(base, seed=7, n_docs=args.docs, questions_path=work / "questions.yaml")
    delta_src = ev.copy_source(base, work / "delta" / "source")
    mutation = mutate(delta_src, seed=args.seed, **MUTATION)
    touched = {m["connector"] for kind in ("adds", "edits", "deletes", "acl", "touch") for m in mutation[kind]}
    if touched != {"sharepoint", "gcs"}:
        raise SystemExit(f"mutation must touch both connectors, touched {sorted(touched)}")

    kw_full = {"batch": args.batch, "embedder": args.embedder}
    kw_delta = {"batch": args.delta_batch, "embedder": args.embedder}
    ref_full_url = ev.fresh_database("raas_kill_ref_full")
    ref_full_summary, full_wall = timed_build(base, ref_full_url, **kw_full)
    ref_full = fingerprint(ref_full_url)
    ref_delta_url = ev.fresh_database("raas_kill_ref_delta")
    timed_build(delta_src, ref_delta_url, **kw_full)
    ref_delta = fingerprint(ref_delta_url)
    base_url = ev.fresh_database("raas_kill_base")
    timed_build(base, base_url, **kw_full)
    probe_url = ev.clone_database("raas_kill_base", "raas_kill_case")
    probe_summary, delta_wall = timed_build(delta_src, probe_url, mode="delta", **kw_delta)
    ev.drop_database("raas_kill_case")
    startup = startup_seconds()

    cases = []
    for scenario in ("full", "delta"):
        source = base if scenario == "full" else delta_src
        kw = kw_full if scenario == "full" else kw_delta
        wall = full_wall if scenario == "full" else delta_wall
        reference = ref_full if scenario == "full" else ref_delta
        for point in (*KILL_POINTS, "sigkill"):
            url = ev.fresh_database("raas_kill_case") if scenario == "full" else ev.clone_database("raas_kill_base", "raas_kill_case")
            delay = round(startup + rng.uniform(0.1, 0.9) * max(wall - startup, 0.05), 3) if point == "sigkill" else None
            outcome = kill_case(source, url, point, delay=delay, **kw)
            after_kill = fingerprint(url)
            state_after_kill = committed_state(url)
            resume = ev.run_indexer(source, url, **kw)
            fp = fingerprint(url)
            cases.append({
                "scenario": scenario,
                "kill_point": point,
                **outcome,
                "delay_s": delay,
                "fingerprint_after_kill": after_kill["sha256"],
                "committed_at_kill": state_after_kill,
                "resume": {k: resume[k] for k in ("mode", "new", "changed", "acl_only", "deleted", "unchanged", "chunks_embedded", "cache_hits")},
                "fingerprint": fp["sha256"],
                "reference_fingerprint": reference["sha256"],
                "equal": fp["sha256"] == reference["sha256"],
            })
            ev.drop_database("raas_kill_case")
            status = "equal" if cases[-1]["equal"] else "DIFFERENT"
            print(f"{scenario:5s} {point:28s} killed={outcome['killed']!s:5s} exit={outcome['exit_code']} {status}", flush=True)

    if not args.keep:
        for name in ("raas_kill_ref_full", "raas_kill_ref_delta", "raas_kill_base"):
            ev.drop_database(name)
    all_equal = all(c["equal"] for c in cases)
    all_killed = all(c["killed"] for c in cases)
    result = {
        "all_equal": all_equal,
        "all_killed": all_killed,
        "seed": args.seed,
        "docs": args.docs,
        "documents_indexed": ref_full_summary["new"],
        "embedder": args.embedder,
        "batch": {"full": args.batch, "delta": args.delta_batch},
        "kill_points": [*KILL_POINTS, "sigkill"],
        "kill_batch": KILL_BATCH,
        "mutation": {k: len(v) for k, v in mutation.items()},
        "mutation_connectors": sorted(touched),
        "clean_build_seconds": {"full": full_wall, "delta": delta_wall},
        "process_startup_seconds": startup,
        "sigkill_delay_rule": "startup + uniform(0.1, 0.9) * (clean run seconds - startup), seeded",
        "delta_run": {k: probe_summary[k] for k in ("new", "changed", "acl_only", "deleted", "unchanged", "chunks_embedded")},
        "reference_fingerprints": {"full": ref_full, "delta": ref_delta},
        "cases": cases,
        "seconds": round(time.perf_counter() - t_start, 1),
        "host": ev.host_info(),
        **ev.provenance(),
    }
    path = ev.write_evidence("indexer-kill", result)
    print(f"all_equal={all_equal} all_killed={all_killed} -> {path}")
    return 0 if all_equal and all_killed else 1


if __name__ == "__main__":
    sys.exit(main())
