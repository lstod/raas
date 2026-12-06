"""Replay a day of source changes on a simulated clock (AC-17) -> docs/evidence/replay-20k.json.

    python -m scripts.replay_changes [--changes 20000] [--windows 96] [--source source] [--embedder NAME]
                                     [--seed 7] [--cache PATH] [--keep]

On a copy of the source in database `raas_replay`: build the index once, then split one simulated day into
`--windows` windows (96 = a delta run every 15 minutes). For each window, `scripts.mutate_corpus` applies that
window's share of the fixed mix (40% edits, 25% acl changes split evenly between sidecar ACL edits and group
membership changes, 15% adds, 10% deletes, 10% touches) and every journal event gets a simulated timestamp drawn
uniformly from the window. The window's delta run (a real indexer process with the real embedder and the
embedding cache) starts at the window's simulated end, or when the previous run finishes if that is later, and
an event's simulated lag is (run start - event timestamp) + the run's measured wall seconds.

Dropped events are events that never reach the index. After each run the script checks every event of the
window against the index (cursors at the journal heads; adds present; edits at the new content hash; deletes
gone; ACL edits with the new ACL; membership rows added or removed; touches with the new stat), and at the end
a `reconcile --full-hash` run must find nothing to fix and leave the fingerprint (cursors excluded) unchanged.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app import config, db
from connectors.base import read_journal
from connectors.gcs import GCSConnector
from connectors.sharepoint import SharePointConnector
from indexer.classify import content_hash
from indexer.fingerprint import index_fingerprint
from indexer.run import connector_cursors
from scripts import _evidence as ev
from scripts import mutate_corpus
from scripts.embedding_cache import import_cache

DATABASE = "raas_replay"
DAY_SECONDS = 86_400
ONE_HOUR = 3_600
EPOCH = datetime(2026, 11, 2, tzinfo=timezone.utc)
MIX = {"edits": 0.40, "acl": 0.125, "membership": 0.125, "adds": 0.15, "deletes": 0.10, "touch": 0.10}
TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


# --- pure helpers ---------------------------------------------------------------------------------------
def mix_counts(changes: int, mix: dict[str, float] = MIX) -> dict[str, int]:
    """Split `changes` by the mix fractions (largest remainder), summing exactly to `changes`."""
    raw = {k: changes * f for k, f in mix.items()}
    counts = {k: math.floor(v) for k, v in raw.items()}
    short = changes - sum(counts.values())
    for k in sorted(raw, key=lambda k: (counts[k] - raw[k], k))[:short]:
        counts[k] += 1
    return counts


def spread(total: int, windows: int) -> list[int]:
    """`total` split over `windows` as evenly as possible, in a fixed order."""
    return [(w + 1) * total // windows - w * total // windows for w in range(windows)]


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def next_run_start(window_end: float, previous_run_end: float) -> float:
    """A window's run starts at the window's end, or when the previous run finishes if that is later."""
    return max(window_end, previous_run_end)


def event_lags(event_times: list[float], run_start: float, run_seconds: float) -> list[float]:
    """Simulated lag of each event: wait until its run starts plus the run's duration."""
    return [round(run_start - t + run_seconds, 3) for t in event_times]


def lag_stats(lags: list[float]) -> dict:
    if not lags:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "n": len(lags),
        "p50": round(percentile(lags, 50), 1),
        "p95": round(percentile(lags, 95), 1),
        "max": round(max(lags), 1),
        "mean": round(sum(lags) / len(lags), 1),
    }


def sim_seconds(ts: str) -> float:
    return (datetime.strptime(ts, TS_FORMAT).replace(tzinfo=timezone.utc) - EPOCH).total_seconds()


def is_acl_event(journal: str, event: dict) -> bool:
    if journal == "directory":
        return True
    if journal == "sharepoint":
        return event.get("op") == "acl"
    return event.get("event") == "OBJECT_METADATA_UPDATE"


# --- simulated clock -------------------------------------------------------------------------------------
class SimClock:
    """Stands in for `mutate_corpus.now_ts`: each journal event gets a uniform random second of the window."""

    def __init__(self, seed: int):
        self.rng = random.Random(f"{seed}:replay-clock")
        self.start = 0
        self.length = 1

    def window(self, start: int, length: int) -> None:
        self.start, self.length = start, length

    def __call__(self) -> str:
        return (EPOCH + timedelta(seconds=self.start + self.rng.randrange(self.length))).strftime(TS_FORMAT)


# --- journals and verification ---------------------------------------------------------------------------
def journal_heads(source: Path) -> dict[str, int]:
    return {
        name: max((e["seq"] for e in read_journal(source / rel)), default=0)
        for name, rel in mutate_corpus.JOURNALS.items()
    }


def new_events(source: Path, heads: dict[str, int]) -> list[tuple[str, dict]]:
    return [
        (name, e)
        for name, rel in mutate_corpus.JOURNALS.items()
        for e in read_journal(source / rel)
        if e["seq"] > heads[name]
    ]


def verify_applied(url: str, source: Path, out: dict, heads: dict[str, int]) -> dict:
    """Count events of one window whose effect is missing from the index (dropped)."""
    connectors = {"sharepoint": SharePointConnector(source), "gcs": GCSConnector(source)}
    missing = {k: 0 for k in ("cursors", "adds", "edits", "deletes", "acl", "membership", "touch")}
    with db.connect(url) as conn:
        cursors = connector_cursors(conn)
        expected = {"sharepoint": f"sp:{heads['sharepoint']}", "gcs": f"gcs:{heads['gcs']}", "directory": f"dir:{heads['directory']}"}
        missing["cursors"] = sum(cursors.get(k) != v for k, v in expected.items())
        ids = [m["doc_id"] for kind in ("adds", "edits", "deletes", "acl", "touch") for m in out[kind]]
        rows = {
            r[0]: r[1:]
            for r in conn.execute(
                "SELECT doc_id, content_hash, acl, stat_size, stat_mtime_ns FROM documents WHERE doc_id = ANY(%s)", (ids,)
            ).fetchall()
        }
        members = set(conn.execute("SELECT group_id, member_id FROM group_members").fetchall())
    missing["adds"] = sum(m["doc_id"] not in rows for m in out["adds"])
    missing["deletes"] = sum(m["doc_id"] in rows for m in out["deletes"])
    for m in out["edits"]:
        text, meta = connectors[m["connector"]].read(m["path"])
        missing["edits"] += m["doc_id"] not in rows or rows[m["doc_id"]][0] != content_hash(str(meta.get("title") or ""), text)
    for m in out["acl"]:
        missing["acl"] += m["doc_id"] not in rows or sorted(rows[m["doc_id"]][1]) != sorted(m["acl"])
    for m in out["touch"]:
        ref = connectors[m["connector"]].stat(m["path"])
        missing["touch"] += m["doc_id"] not in rows or ref is None or tuple(rows[m["doc_id"]][2:]) != (ref.size, ref.mtime_ns)
    for m in out["membership"]:
        present = (m["group"], m["member"]) in members
        missing["membership"] += present != (m["op"] == "add_member")
    return missing


def fingerprint(url: str, include_cursors: bool = False) -> dict:
    with db.connect(url) as conn:
        return index_fingerprint(conn, include_cursors=include_cursors)


# --- main ------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.replay_changes", description=__doc__.split("\n\n")[0])
    ap.add_argument("--changes", type=int, default=20_000)
    ap.add_argument("--windows", type=int, default=96)
    ap.add_argument("--source", default=str(config.ROOT / "source"))
    ap.add_argument("--embedder", default=None, help="default: retrieval.embedding_model")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--cache", default=None,
        help="embedding cache .npz to import before the initial build; a file that does not name its embedder "
             "is refused unless --embedder is passed",
    )
    ap.add_argument("--keep", action="store_true", help="keep the raas_replay database and the source copy")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    cadence = DAY_SECONDS // args.windows
    totals = mix_counts(args.changes)
    per_window = {kind: spread(n, args.windows) for kind, n in totals.items()}

    work = Path(tempfile.mkdtemp(prefix="raas-replay-"))
    runs_env = {"RAAS_RUNS_DIR": str(work / "runs")}
    src = ev.copy_source(args.source, work / "source")
    kw = {"batch": args.batch, "embedder": args.embedder, "extra_env": runs_env}

    url = ev.fresh_database(DATABASE)
    cache_rows = import_cache(args.cache, url, embedder=args.embedder) if args.cache and Path(args.cache).exists() else 0
    base_result = ev.run_timed_indexer(src, url, **kw)
    base = ev.run_record(base_result, url)
    print(f"base build {base['seconds']}s new={base['new']} embedded={base['chunks_embedded']} (cache rows imported {cache_rows})", flush=True)

    clock = SimClock(args.seed)
    mutate_corpus.now_ts = clock
    windows: list[dict] = []
    acl_lags: list[float] = []
    all_lags: list[float] = []
    dropped_total = 0
    busy_until = float("-inf")
    for w in range(args.windows):
        start, end = w * cadence, (w + 1) * cadence
        clock.window(start, cadence)
        heads = journal_heads(src)
        counts = {kind: per_window[kind][w] for kind in MIX}
        t0 = time.perf_counter()
        out = mutate_corpus.mutate(src, seed=args.seed * 100_000 + w, **counts)
        mutate_seconds = time.perf_counter() - t0
        events = new_events(src, heads)
        if len(events) != sum(counts.values()):
            raise SystemExit(f"window {w}: expected {sum(counts.values())} journal events, found {len(events)}")
        after = journal_heads(src)

        result = ev.run_timed_indexer(src, url, mode="delta", **kw)
        rec = ev.run_record(result)
        run_start = next_run_start(end, busy_until)
        busy_until = run_start + rec["seconds"]
        lags = event_lags([sim_seconds(e["ts"]) for _, e in events], run_start, rec["seconds"])
        w_acl = [lag for (name, e), lag in zip(events, lags) if is_acl_event(name, e)]
        acl_lags += w_acl
        all_lags += lags
        missing = verify_applied(url, src, out, after)
        dropped = sum(v for k, v in missing.items() if k != "cursors")
        dropped_total += dropped + missing["cursors"]
        windows.append({
            "window": w,
            "sim_window_end_s": end,
            "sim_run_start_s": run_start,
            "changes": counts,
            "events": len(events),
            "acl_events": len(w_acl),
            "mutate_seconds": round(mutate_seconds, 3),
            "run_seconds": rec["seconds"],
            "indexer_seconds": rec["indexer_seconds"],
            "embedding_seconds": rec["embedding_seconds"],
            "db_seconds": rec["db_seconds"],
            "chunks_embedded": rec["chunks_embedded"],
            "cache_hits": rec["cache_hits"],
            "classified": {k: rec[k] for k in ("new", "changed", "acl_only", "deleted", "unchanged")},
            "max_acl_lag_s": max(w_acl, default=0.0),
            "dropped": dropped,
            "cursor_mismatches": missing["cursors"],
            "host_slept_seconds": rec["host_slept_seconds"],
        })
        print(f"window {w:2d}: {len(events)} events, run {rec['seconds']:.1f}s, embedded {rec['chunks_embedded']}, "
              f"max acl lag {max(w_acl, default=0.0):.0f}s, dropped {dropped}, cursor mismatches {missing['cursors']}", flush=True)

    before = fingerprint(url)
    check = ev.run_record(ev.run_timed_indexer(src, url, mode="reconcile", full_hash=True, **kw), url)
    after_fp = fingerprint(url)
    reconcile_clean = all(check[k] == 0 for k in ("new", "changed", "acl_only", "deleted", "chunks_embedded")) and before == after_fp

    acl = lag_stats(acl_lags)
    run_secs = [w["run_seconds"] for w in windows]
    result = {
        "meets_one_hour": acl["max"] < ONE_HOUR,
        "one_hour_seconds": ONE_HOUR,
        "headroom_seconds": round(ONE_HOUR - acl["max"], 1),
        "acl_lag_seconds": acl,
        "all_events_lag_seconds": lag_stats(all_lags),
        "dropped_events": dropped_total,
        "reconcile_check_clean": reconcile_clean,
        "changes": args.changes,
        "windows": args.windows,
        "cadence_seconds": cadence,
        "mix": {"fractions": MIX, "counts": totals},
        "simulated_clock": {
            "epoch": EPOCH.strftime(TS_FORMAT),
            "event_timestamps": "uniform random whole second of the event's window, written as the journal ts",
            "run_start": "window end, or the previous run's end if later",
            "lag": "(run start - event ts) + the run's wall seconds (process start-up and model load included)",
            "acl_events": "sidecar ACL edits (sharepoint op=acl, gcs OBJECT_METADATA_UPDATE) and directory membership changes",
        },
        "dropped_definition": "an event whose effect is not in the index after its window's run, or a cursor short of the journal head",
        "run_seconds": {
            "p50": round(percentile(run_secs, 50), 2),
            "p95": round(percentile(run_secs, 95), 2),
            "max": round(max(run_secs), 2),
            "total": round(sum(run_secs), 1),
        },
        "chunks_embedded": sum(w["chunks_embedded"] for w in windows),
        "embedding_seconds": round(sum(w["embedding_seconds"] for w in windows), 1),
        "host_slept_seconds": round(sum(w["host_slept_seconds"] for w in windows), 1),
        "db_seconds": round(sum(w["db_seconds"] for w in windows), 1),
        "database": DATABASE,
        "embedder": base_result["summary"]["embedder"],
        "base_build": {**base, "cache_rows_imported": cache_rows},
        "final_reconcile": {
            **{k: check[k] for k in ("seconds", "new", "changed", "acl_only", "deleted", "unchanged", "files_hashed", "chunks_embedded")},
            "documents": check["documents"],
            "chunks": check["chunks"],
            "fingerprint_before": before["sha256"],
            "fingerprint_after": after_fp["sha256"],
        },
        "per_window": windows,
        "seconds": round(time.perf_counter() - t_start, 1),
        "host": ev.host_info(),
        **ev.provenance(),
    }
    path = ev.write_evidence("replay-20k", result)
    if not args.keep:
        ev.drop_database(DATABASE)
        shutil.rmtree(work, ignore_errors=True)
    print(f"meets_one_hour={result['meets_one_hour']} acl lag p50={acl['p50']} p95={acl['p95']} max={acl['max']} "
          f"dropped={dropped_total} reconcile_clean={reconcile_clean} -> {path}")
    return 0 if result["meets_one_hour"] and dropped_total == 0 and reconcile_clean else 1


if __name__ == "__main__":
    sys.exit(main())
