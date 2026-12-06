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
    return {"git_sha": config.git_sha(), "config_hash": config.config_hash()}


def peak_rss_mb(children: bool = False) -> float:
    """Peak resident set size of this process (or of its waited-for children) in MB."""
    usage = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF).ru_maxrss
    return round(usage / (2**20 if sys.platform == "darwin" else 2**10), 1)


def write_evidence(name: str, data: dict) -> Path:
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
