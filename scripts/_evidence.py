"""Shared helpers for evidence scripts: source copies, throwaway databases, host and provenance, JSON output.

Evidence scripts never modify the canonical `source/` or the main `raas` database (spec §3): they copy the
source to a temp dir and use a separate database.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psycopg

from app import config, db

EVIDENCE_DIR = config.ROOT / "docs" / "evidence"


def copy_source(src: str | Path, dst: str | Path | None = None) -> Path:
    """Copy a source tree (preserving mtimes, so stat prefilters behave as on the original); returns the copy."""
    dst = Path(dst) if dst else Path(tempfile.mkdtemp(prefix="raas-src-")) / "source"
    shutil.copytree(src, dst, copy_function=shutil.copy2)
    return dst


def fresh_database(name: str) -> str:
    """Drop and recreate database `name` next to the configured one, migrated; returns its URL."""
    url = db.create_database(name, drop=True)
    db.migrate(url)
    return url


def clone_database(template: str, name: str) -> str:
    """Recreate `name` as a copy of `template` (CREATE DATABASE ... TEMPLATE); returns its URL."""
    admin = db.with_database(config.database_url(), "postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        for dbname in (template, name):
            conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                (dbname,),
            )
        conn.execute(f'DROP DATABASE IF EXISTS "{name}"')
        conn.execute(f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
    return db.with_database(config.database_url(), name)


def drop_database(name: str) -> None:
    admin = db.with_database(config.database_url(), "postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()", (name,)
        )
        conn.execute(f'DROP DATABASE IF EXISTS "{name}"')


def cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def host_info() -> dict:
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
        memory_gb = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        physical, memory_gb = None, None
    return {
        "cpu_model": cpu_model(),
        "cores_logical": os.cpu_count(),
        "cores_physical": physical,
        "memory_gb": memory_gb,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def provenance() -> dict:
    """git SHA, whether the tree had uncommitted changes outside docs/evidence (so the SHA alone doesn't
    describe the code that ran), and the config hash."""
    return {"git_sha": config.git_sha(), "git_dirty": config.git_dirty(), "config_hash": config.config_hash()}


def peak_rss_mb(children: bool = False) -> float:
    """Peak resident set size of this process (or of its waited-for children) in MB."""
    usage = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF).ru_maxrss
    return round(usage / (2**20 if sys.platform == "darwin" else 2**10), 1)


def write_evidence(name: str, data: dict) -> Path:
    data = {**data, **{k: v for k, v in provenance().items() if k not in data}}
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
    return path


def indexer_cmd(source: str | Path, *, mode: str = "auto", batch: int = 100, embedder: str | None = None, full_hash: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "indexer.run", "--mode", mode, "--source", str(source), "--batch", str(batch)]
    if embedder:
        cmd += ["--embedder", embedder]
    if full_hash:
        cmd.append("--full-hash")
    return cmd


def indexer_env(url: str, **extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAAS_KILL")}
    env.update({"DATABASE_URL": url, "PYTHONPATH": str(config.ROOT), **extra})
    return env


def run_indexer(source: str | Path, url: str, *, timeout: float = 3600, extra_env: dict | None = None, **kwargs) -> dict:
    """Run `python -m indexer.run` in a subprocess against `url`; returns its summary JSON."""
    proc = subprocess.run(
        indexer_cmd(source, **kwargs), cwd=config.ROOT, env=indexer_env(url, **(extra_env or {})),
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"indexer failed ({proc.returncode}): {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def process_tree_rss(pid: int) -> int:
    """Resident bytes of process `pid` plus all its descendants (0 once it has exited)."""
    import psutil

    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def run_timed_indexer(
    source: str | Path, url: str, *, timeout: float = 7200, rss_interval: float = 0.25, extra_env: dict | None = None, **kwargs
) -> dict:
    """Run `python -m scripts.timed_indexer` in a subprocess, sampling the RSS of its process tree.

    Returns {"summary": run summary incl. `timing`, "wall_seconds": process wall time including interpreter
    start-up and imports, "peak_rss_mb": max sampled RSS of the process and its children, "rss_samples": n,
    "host_slept_seconds": calendar time minus monotonic time (non-zero when the host slept mid-run)}.
    """
    import threading

    cmd = indexer_cmd(source, **kwargs)
    cmd[2] = "scripts.timed_indexer"
    t0, c0 = time.perf_counter(), time.time()
    proc = subprocess.Popen(
        cmd, cwd=config.ROOT, env=indexer_env(url, **(extra_env or {})), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    peak = {"rss": 0, "samples": 0}
    done = threading.Event()

    def sample() -> None:
        while not done.is_set():
            peak["rss"] = max(peak["rss"], process_tree_rss(proc.pid))
            peak["samples"] += 1
            done.wait(rss_interval)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        out, err = proc.communicate(timeout=timeout)
    finally:
        done.set()
        sampler.join()
    wall = time.perf_counter() - t0
    calendar = time.time() - c0
    if proc.returncode != 0:
        raise RuntimeError(f"indexer failed ({proc.returncode}): {err[-2000:]}")
    return {
        "summary": json.loads(out.strip().splitlines()[-1]),
        "wall_seconds": round(wall, 3),
        "peak_rss_mb": round(peak["rss"] / 2**20, 1),
        "rss_samples": peak["samples"],
        "host_slept_seconds": round(max(calendar - wall, 0.0), 1) if calendar - wall > 2 else 0.0,
    }


def run_record(result: dict, url: str | None = None) -> dict:
    """Flatten a `run_timed_indexer` result into the evidence shape; adds index row counts when `url` is given."""
    s, t = result["summary"], result["summary"]["timing"]
    record = {
        "seconds": result["wall_seconds"],
        "indexer_seconds": s["seconds"],
        "model_load_seconds": t["model_load_seconds"],
        "embedding_seconds": t["embedding_seconds"],
        "db_seconds": t["db_seconds"],
        "other_seconds": t["other_seconds"],
        "mode": s["mode"],
        **{k: s[k] for k in ("new", "changed", "acl_only", "deleted", "unchanged", "files_hashed", "chunks_embedded", "cache_hits")},
        "peak_rss_mb": result["peak_rss_mb"],
        "host_slept_seconds": result["host_slept_seconds"],
    }
    if url:
        with psycopg.connect(url) as conn:
            record["documents"] = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
            record["chunks"] = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return record
