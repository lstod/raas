"""Shared helpers for evidence scripts: source copies, throwaway databases, host and provenance, JSON output.

Evidence scripts never modify the canonical `source/` or the main `raas` database (spec §3): they copy the
source to a temp dir and use a separate database.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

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


# --- Load gate: every latency or runtime figure is taken in a window on a quiet host ---------------------
LOAD_START_1M = 3.0
LOAD_START_5M = 4.0
LOAD_BASE_1M = 3.0
# Measured once on a quiet machine and never raised; no flag or argument changes it.
OWN_ALLOWANCE = 1.5
OWN_ALLOWANCE_SOURCE = ".tollpoint/_followup-brief.md 66-72 (single-client window)"
SAMPLE_S = 5
MAX_WINDOWS = 5
SLEEP_TOLERANCE_S = 2
WINDOW_LIMIT_1M = LOAD_BASE_1M + OWN_ALLOWANCE


class LoadGateExhausted(RuntimeError):
    """No valid window in `MAX_WINDOWS` attempts; the caller exits non-zero without writing figures."""

    def __init__(self, windows: list[dict]):
        super().__init__(f"no valid load-gated window in {len(windows)} attempts")
        self.windows = windows


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).isoformat(timespec="seconds")


def gate_open(loadavg: Callable[[], tuple] = os.getloadavg) -> bool:
    l1, l5 = loadavg()[:2]
    return l1 <= LOAD_START_1M and l5 <= LOAD_START_5M


def wait_for_gate(loadavg: Callable[[], tuple] = os.getloadavg, sleep: Callable[[float], Any] = time.sleep,
                  poll_s: float = 30) -> None:
    """Return once the 1-minute load is <= 3.0 and the 5-minute load is <= 4.0."""
    while not gate_open(loadavg):
        sleep(poll_s)


class LoadWindow:
    """A timing window: samples the 1-minute load every `SAMPLE_S` s and checks it against the limit and for
    host sleep (calendar time minus monotonic time above `SLEEP_TOLERANCE_S`)."""

    def __init__(self, loadavg: Callable[[], tuple] = os.getloadavg, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time):
        self._loadavg, self._clock, self._wall = loadavg, clock, wall
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.started_at: str | None = None
        self.slept_s = 0.0

    def _sample(self) -> None:
        self.samples.append(float(self._loadavg()[0]))

    def _run(self) -> None:
        while not self._stop.wait(SAMPLE_S):
            self._sample()

    def __enter__(self) -> "LoadWindow":
        self._c0, self._w0 = self._clock(), self._wall()
        self.started_at = _iso(self._w0)
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        drift = (self._wall() - self._w0) - (self._clock() - self._c0)
        self.slept_s = round(drift, 3) if drift > SLEEP_TOLERANCE_S else 0.0

    @property
    def start_load_1m(self) -> float:
        return self.samples[0]

    @property
    def load_max_1m(self) -> float:
        return max(self.samples)

    @property
    def load_mean_1m(self) -> float:
        return sum(self.samples) / len(self.samples)

    @property
    def own_load_1m(self) -> float:
        return self.load_max_1m - self.start_load_1m

    @property
    def valid(self) -> bool:
        return self.load_max_1m <= WINDOW_LIMIT_1M and self.slept_s == 0.0

    def record(self) -> dict:
        return {"started_at": self.started_at, "sample_count": len(self.samples),
                "start_load_1m": round(self.start_load_1m, 3), "load_max_1m": round(self.load_max_1m, 3),
                "load_mean_1m": round(self.load_mean_1m, 3), "own_load_1m": round(self.own_load_1m, 3),
                "slept_s": self.slept_s, "valid": self.valid}


def run_gated(fn: Callable[[], Any], lock: contextlib.AbstractContextManager | None = None, *,
              loadavg: Callable[[], tuple] = os.getloadavg, sleep: Callable[[float], Any] = time.sleep,
              clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
              poll_s: float = 30) -> tuple[Any, list[dict]]:
    """Wait for the gate, run `fn` in a `LoadWindow`, retry invalid windows up to `MAX_WINDOWS` in total.

    Returns `(fn's result from the valid window, every window's record)`; raises `LoadGateExhausted`. `lock` is
    entered only after the gate opens (and released if the gate closed while it was being taken), so it is
    never held while waiting for the load gate; it is released when the window ends.
    """
    windows: list[dict] = []
    while len(windows) < MAX_WINDOWS:
        wait_for_gate(loadavg, sleep, poll_s)
        with lock if lock is not None else contextlib.nullcontext():
            if not gate_open(loadavg):
                continue
            with LoadWindow(loadavg, clock, wall) as w:
                result = fn()
        windows.append(w.record())
        if w.valid:
            return result, windows
    raise LoadGateExhausted(windows)


def load_gate_block(windows: list[dict], own_allowance_measured: dict | None) -> dict:
    """The `load_gate` block an evidence file records next to its figures."""
    measured = {k: v for k, v in (own_allowance_measured or {}).items() if k not in ("value", "source")}
    return {
        "start_thresholds": {"load_1m": LOAD_START_1M, "load_5m": LOAD_START_5M},
        "own_allowance": {"value": OWN_ALLOWANCE, "source": OWN_ALLOWANCE_SOURCE,
                          "measured_1m": measured.pop("measured_1m", None),
                          "measured_at": measured.pop("measured_at", None), **measured},
        "window_limit_1m": WINDOW_LIMIT_1M,
        "sample_s": SAMPLE_S,
        "sleep_tolerance_s": SLEEP_TOLERANCE_S,
        "max_windows": MAX_WINDOWS,
        "windows": [{k: w.get(k) for k in ("started_at", "sample_count", "start_load_1m", "load_max_1m",
                                           "load_mean_1m", "own_load_1m", "slept_s", "valid")} for w in windows],
    }


# --- Heavy lock: the shared convention between the Q1, Q2 and Q7 lanes -----------------------------------
LANE = "q7"
WAITS_ON = ("q1-window", "q2-heavy")
LOCK_POLL_S = 30


def _main_checkout_root() -> Path:
    """The dir of the git common dir: the main checkout, which every worktree shares."""
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=config.ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent


def lock_dir() -> Path:
    """`$RAAS_LOCK_DIR`, else `<dir of the git common dir>/runs/locks` (shared by every worktree)."""
    if os.environ.get("RAAS_LOCK_DIR"):
        return Path(os.environ["RAAS_LOCK_DIR"])
    return _main_checkout_root() / "runs" / "locks"


def recorded_lock_dir() -> str:
    """`lock_dir()` as evidence records it, never absolute: relative to the main checkout root (`runs/locks` by
    default), or `$RAAS_LOCK_DIR` when an override points outside that root."""
    try:
        return lock_dir().resolve().relative_to(_main_checkout_root().resolve()).as_posix()
    except ValueError:
        return "$RAAS_LOCK_DIR"


def _read_owner(lock: Path) -> dict | None:
    try:
        owner = json.loads((lock / "owner.json").read_text())
    except (OSError, ValueError):
        return None
    return owner if isinstance(owner, dict) else None


def _owner_pid(owner: dict | None) -> int | None:
    pid = (owner or {}).get("pid")
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None


def _is_stale(lock: Path) -> tuple[bool, dict | None]:
    """Stale only if `owner.json` parses, holds a pid, and that pid is gone. A missing, unreadable or pid-less
    owner file counts as live: `mkdir` comes before `owner.json` is written."""
    owner = _read_owner(lock)
    pid = _owner_pid(owner)
    if pid is None:
        return False, owner
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True, owner
    except OSError:
        return False, owner
    return False, owner


class HeavyLock:
    """`<lock dir>/<name>`, taken atomically with `os.mkdir` once none of `WAITS_ON` exists, re-checked after the
    `mkdir`, and removed on exit or on SIGINT/SIGTERM. Reusable: each `with` takes it afresh."""

    def __init__(self, name: str = "q7-heavy", step: str | None = None, *, poll_s: float = LOCK_POLL_S,
                 sleep: Callable[[float], Any] = time.sleep, _before_mkdir: Callable[[], Any] | None = None):
        self.name, self.step, self.poll_s, self._sleep = name, step, poll_s, sleep
        self._before_mkdir = _before_mkdir
        self.events: list[dict] = []
        self.holds: list[dict] = []
        self._path: Path | None = None
        self._prev_handlers: dict[int, Any] = {}

    def _event(self, d: Path, event: str, lock: str, owner: dict | None) -> None:
        rec = {"ts": _iso(time.time()), "lane": LANE, "event": event, "lock": lock, "owner": owner}
        self.events.append(rec)
        fd = os.open(d / "events.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (json.dumps(rec) + "\n").encode())
        finally:
            os.close(fd)

    def _clear_stale(self, d: Path) -> None:
        for name in (self.name, *WAITS_ON):
            lock = d / name
            if not lock.is_dir():
                continue
            stale, owner = _is_stale(lock)
            if stale:
                self._event(d, "stale_lock_removed", name, owner)
                shutil.rmtree(lock, ignore_errors=True)

    def __enter__(self) -> "HeavyLock":
        d = lock_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / self.name
        while True:
            while True:
                self._clear_stale(d)
                if not any((d / w).exists() for w in WAITS_ON):
                    break
                self._sleep(self.poll_s)
            if self._before_mkdir is not None:
                self._before_mkdir()
            try:
                os.mkdir(path)
            except FileExistsError:
                self._sleep(self.poll_s)
                continue
            owner = {"pid": os.getpid(), "step": self.step, "started_at": _iso(time.time())}
            tmp = path / "owner.json.tmp"
            tmp.write_text(json.dumps(owner))
            os.replace(tmp, path / "owner.json")
            blocker = next((w for w in WAITS_ON if (d / w).exists()), None)
            if blocker is None:
                break
            shutil.rmtree(path, ignore_errors=True)
            self._event(d, "backoff", blocker, _read_owner(d / blocker))
        self._path = path
        self.holds.append({"lock": self.name, "step": self.step, "pid": os.getpid(),
                           "acquired_at": owner["started_at"], "released_at": None})
        self._install_handlers()
        return self

    def _release(self) -> None:
        # Re-entrant: a signal arriving mid-rmtree runs this again and finishes the removal.
        path = self._path
        if path is None:
            return
        if _owner_pid(_read_owner(path)) in (os.getpid(), None):
            shutil.rmtree(path, ignore_errors=True)
        self._path = None
        if self.holds and self.holds[-1]["released_at"] is None:
            self.holds[-1]["released_at"] = _iso(time.time())

    def _on_signal(self, signum: int, frame: Any) -> None:
        prev = self._prev_handlers.get(signum)
        for sig in self._prev_handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            self._release()
        finally:
            self._restore_handlers()
        if callable(prev):
            prev(signum, frame)
        raise SystemExit(128 + signum)

    def _install_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            if signal.getsignal(sig) != signal.SIG_IGN:
                self._prev_handlers[sig] = signal.signal(sig, self._on_signal)

    def _restore_handlers(self) -> None:
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers = {}

    def __exit__(self, *exc: object) -> None:
        try:
            self._release()
        finally:
            self._restore_handlers()


def heavy_lock(name: str = "q7-heavy", step: str | None = None, **kwargs: Any) -> HeavyLock:
    return HeavyLock(name, step, **kwargs)


def locks_block(*locks: HeavyLock) -> dict:
    """The `locks` block an evidence file records: where the locks live, what Q7 waits on, every stale removal
    and backoff, and each hold."""
    return {"lock_dir": recorded_lock_dir(), "lane": LANE, "waits_on": list(WAITS_ON),
            "events": [e for lk in locks for e in lk.events], "holds": [h for lk in locks for h in lk.holds]}
