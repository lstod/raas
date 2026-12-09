"""Load gate, timing windows and the cross-lane lock convention for Q1's timed work (spec §3 Load gate, §4 Files).

A timing window starts only when the 1-minute load average is <= 3.0 and the 5-minute <= 4.0, and no process
outside the lock convention (`exclusive_patterns`) is running. `os.getloadavg()` is sampled every 5 s during
the window, which counts only if the largest 1-minute sample is <= 3.0 plus the harness's own allowance (1.5
for a query window; 1 + `max_parallel_maintenance_workers` for an index build) and the host did not sleep
(calendar minus monotonic time <= 2 s). An invalid window is redone, up to 5 attempts, each waiting at most
8 h; a 24 h total wait budget spans every Q1 subcommand.

Locks (shared with the Q2 and Q7 lanes) are directories under `<dir of the git common dir>/runs/locks`
(`RAAS_LOCK_DIR` overrides), created atomically with `mkdir`, each holding `owner.json` `{pid, id,
started_at}`. A lock is live unless `owner.json` parses, holds an integer `pid`, and `os.kill(pid, 0)` raises
`ProcessLookupError`; a missing, unreadable or pid-less `owner.json` is live. Only stale locks are removed, and
every removal or back-off is appended to `events.jsonl` as `{ts, lane: "q1", event, lock, owner}`.

Every load, foreign-CPU, `ps`, clock, sleep and liveness source is injectable for tests.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

LANE = "q1"
WINDOW_LOCK = "q1-window"
OTHER_LANE_LOCKS = ("q2-heavy", "q7-heavy")
EVENTS_FILE = "events.jsonl"
EXCLUSIVE_PATTERNS = ("latency_recheck", "scripts.scale_run", "eval.retrieval10x")
DOCKER_VM_MARKERS = ("com.docker.", "com.apple.Virtualization", "qemu", "OrbStack")
FOREIGN_TOP_N = 5


@dataclass(frozen=True)
class Thresholds:
    start_max_1m: float = 3.0
    start_max_5m: float = 4.0
    base_1m: float = 3.0
    own_allowance_query: float = 1.5
    own_allowance_build: float | None = None  # None: 1 + the server's max_parallel_maintenance_workers
    sample_s: float = 5
    poll_s: float = 30
    max_wait_s: float = 28800
    attempts: int = 5
    total_wait_budget_s: float = 86400
    sleep_tolerance_s: float = 2
    exclusive_patterns: tuple[str, ...] = EXCLUSIVE_PATTERNS

    def allowance(self, kind: str, workers: int | None = None) -> float:
        if kind == "build":
            if self.own_allowance_build is not None:
                return float(self.own_allowance_build)
            return 1.0 + float(2 if workers is None else workers)
        return float(self.own_allowance_query)

    def limit_1m(self, kind: str, workers: int | None = None) -> float:
        return self.base_1m + self.allowance(kind, workers)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["exclusive_patterns"] = list(self.exclusive_patterns)
        return d


class GateTimeout(RuntimeError):
    """The gate stayed closed for `max_wait_s` while one window waited."""


class GateBudgetExhausted(RuntimeError):
    """The cumulative wait across all Q1 subcommands reached `total_wait_budget_s`."""


@dataclass
class Clocks:
    mono: Callable[[], float] = time.monotonic
    wall: Callable[[], float] = time.time
    sleep: Callable[[float], Any] = time.sleep


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


@dataclass
class Budget:
    """The 24 h gate-wait budget. `persist` is called after every wait so the evidence file keeps it."""

    budget_s: float = 86400
    waited_s: float = 0.0
    exhausted_at: str | None = None
    unconfirmed_by_budget: list[str] = field(default_factory=list)
    persist: Callable[["Budget"], Any] | None = None

    @property
    def remaining(self) -> float:
        return max(0.0, self.budget_s - self.waited_s)

    @property
    def exhausted(self) -> bool:
        return self.waited_s >= self.budget_s

    def add(self, seconds: float, wall: Callable[[], float] = time.time) -> None:
        self.waited_s += max(0.0, float(seconds))
        if self.exhausted and self.exhausted_at is None:
            self.exhausted_at = iso(wall())
        if self.persist is not None:
            self.persist(self)

    def mark_unconfirmed(self, item: str) -> None:
        if item not in self.unconfirmed_by_budget:
            self.unconfirmed_by_budget.append(item)
        if self.persist is not None:
            self.persist(self)

    def to_dict(self) -> dict:
        return {"budget_s": self.budget_s, "waited_s": round(self.waited_s, 1), "exhausted": self.exhausted,
                "exhausted_at": self.exhausted_at, "unconfirmed_by_budget": list(self.unconfirmed_by_budget)}

    @classmethod
    def from_dict(cls, data: dict | None, budget_s: float = 86400, persist=None) -> "Budget":
        data = data or {}
        return cls(budget_s=float(data.get("budget_s", budget_s)), waited_s=float(data.get("waited_s", 0.0)),
                   exhausted_at=data.get("exhausted_at"),
                   unconfirmed_by_budget=list(data.get("unconfirmed_by_budget") or []), persist=persist)


# --- processes ----------------------------------------------------------------------------------------
def _ps(args: list[str]) -> str:
    return subprocess.run(["ps", *args], capture_output=True, text=True, check=False).stdout


def own_tree(rows: list[tuple[int, int]], root: int) -> set[int]:
    """`root` and every descendant, from (pid, ppid) rows."""
    children: dict[int, list[int]] = {}
    for pid, ppid in rows:
        children.setdefault(ppid, []).append(pid)
    tree, stack = set(), [root]
    while stack:
        pid = stack.pop()
        if pid in tree:
            continue
        tree.add(pid)
        stack.extend(children.get(pid, ()))
    return tree


def foreign_cpu(ps: Callable[[], str] | None = None, own_pid: int | None = None) -> float:
    """Summed %CPU of the 5 busiest processes outside this process tree and the Docker VM (which hosts Postgres)."""
    text = ps() if ps is not None else _ps(["-Ao", "pid,ppid,pcpu,comm"])
    parsed: list[tuple[int, int, float, str]] = []
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            parsed.append((int(parts[0]), int(parts[1]), float(parts[2]), parts[3]))
        except ValueError:
            continue  # header
    mine = own_tree([(p, pp) for p, pp, _, _ in parsed], os.getpid() if own_pid is None else own_pid)
    cpu = sorted((c for p, _, c, comm in parsed if p not in mine and not any(m in comm for m in DOCKER_VM_MARKERS)),
                 reverse=True)
    return round(sum(cpu[:FOREIGN_TOP_N]), 1)


def busy_processes(patterns: tuple[str, ...] | list[str], ps: Callable[[], str] | None = None,
                   own_pid: int | None = None) -> list[str]:
    """The patterns of `exclusive_patterns` some other process's command line contains (E2)."""
    text = ps() if ps is not None else _ps(["-Ao", "pid,command"])
    me = os.getpid() if own_pid is None else own_pid
    found: set[str] = set()
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit() or int(parts[0]) == me:
            continue
        found.update(p for p in patterns if p in parts[1])
    return sorted(found)


# --- the load gate ------------------------------------------------------------------------------------
def wait_for_gate(th: Thresholds, loadavg: Callable[[], tuple] = os.getloadavg, clock: Clocks | None = None,
                  busy: Callable[[], list[str]] | None = None, budget: Budget | None = None) -> dict:
    """Block until the 1m load <= start_max_1m, the 5m <= start_max_5m and no E2 process runs.

    Returns `{opened_at, waited_s, load_at_open, waited_for}`. Raises `GateBudgetExhausted` once the budget is
    spent (before any wait starts) and `GateTimeout` after `max_wait_s` for this window.
    """
    clock = clock or Clocks()
    budget = budget if budget is not None else Budget(th.total_wait_budget_s)
    if budget.exhausted:
        raise GateBudgetExhausted(f"gate-wait budget of {budget.budget_s:.0f} s spent")
    t0 = clock.mono()
    waited_for: set[str] = set()
    while True:
        one, five, fifteen = (float(x) for x in loadavg()[:3])
        hits = list(busy()) if busy is not None else []
        waited_for.update(hits)
        if one <= th.start_max_1m and five <= th.start_max_5m and not hits:
            return {"opened_at": iso(clock.wall()), "waited_s": round(clock.mono() - t0, 1),
                    "load_at_open": [round(one, 2), round(five, 2), round(fifteen, 2)],
                    "waited_for": sorted(waited_for)}
        elapsed = clock.mono() - t0
        if elapsed >= th.max_wait_s:
            raise GateTimeout(f"load gate closed for {elapsed:.0f} s (last 1m {one:.2f}, 5m {five:.2f})")
        if budget.exhausted:
            raise GateBudgetExhausted(f"gate-wait budget of {budget.budget_s:.0f} s spent")
        step = max(0.0, min(th.poll_s, budget.remaining, th.max_wait_s - elapsed))
        before = clock.mono()
        clock.sleep(step)
        budget.add(clock.mono() - before, clock.wall)


class Window:
    """A timing window: samples `[ts, l1, l5, l15, foreign_cpu]` at entry, every `sample_s`, and at exit."""

    def __init__(self, th: Thresholds, kind: str = "query", workers: int | None = None,
                 loadavg: Callable[[], tuple] = os.getloadavg, foreign: Callable[[], float] | None = None,
                 clocks: Clocks | None = None):
        if kind not in ("query", "build"):
            raise ValueError("kind must be query or build")
        self.th, self.kind, self.workers = th, kind, workers
        self._loadavg = loadavg
        self._foreign = foreign if foreign is not None else foreign_cpu
        self._clocks = clocks or Clocks()
        self.samples: list[list] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.slept_s = 0.0

    def _sample(self) -> None:
        l1, l5, l15 = (float(x) for x in self._loadavg()[:3])
        try:
            fc = float(self._foreign())
        except Exception:
            fc = None
        with self._lock:
            self.samples.append([iso(self._clocks.wall()), round(l1, 2), round(l5, 2), round(l15, 2), fc])

    def _run(self) -> None:
        while not self._stop.wait(self.th.sample_s):
            self._sample()

    def __enter__(self) -> "Window":
        self._m0, self._w0 = self._clocks.mono(), self._clocks.wall()
        self.started_at = iso(self._w0)
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        self.finished_at = iso(self._clocks.wall())
        drift = (self._clocks.wall() - self._w0) - (self._clocks.mono() - self._m0)
        self.slept_s = round(max(0.0, drift), 3)

    @property
    def limit_1m(self) -> float:
        return self.th.limit_1m(self.kind, self.workers)

    @property
    def load_max_1m(self) -> float:
        return max(s[1] for s in self.samples)

    @property
    def load_mean_1m(self) -> float:
        return sum(s[1] for s in self.samples) / len(self.samples)

    @property
    def invalid_reason(self) -> str | None:
        if self.slept_s > self.th.sleep_tolerance_s:
            return "slept"
        if self.load_max_1m > self.limit_1m:
            return "load"
        return None

    @property
    def valid(self) -> bool:
        return self.invalid_reason is None

    def record(self) -> dict:
        fc = [s[4] for s in self.samples if s[4] is not None]
        return {
            "kind": self.kind, "started_at": self.started_at, "finished_at": self.finished_at,
            "load_samples": [list(s) for s in self.samples],
            "load_max_1m": round(self.load_max_1m, 2), "load_mean_1m": round(self.load_mean_1m, 3),
            "limit_1m": self.limit_1m,
            "foreign_cpu_max": max(fc) if fc else None,
            "foreign_cpu_mean": round(sum(fc) / len(fc), 1) if fc else None,
            "slept_s": self.slept_s, "valid": self.valid, "invalid_reason": self.invalid_reason,
        }


# --- locks --------------------------------------------------------------------------------------------
def lock_dir(root: str | Path | None = None) -> Path:
    """`$RAAS_LOCK_DIR`, else `<dir of the git common dir>/runs/locks` (the same for every worktree)."""
    if os.environ.get("RAAS_LOCK_DIR"):
        return Path(os.environ["RAAS_LOCK_DIR"])
    cwd = Path(root) if root else Path(__file__).resolve().parent
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=cwd,
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent / "runs" / "locks"


def read_owner(path: Path) -> dict | None:
    try:
        owner = json.loads((Path(path) / "owner.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return owner if isinstance(owner, dict) else None


def owner_pid(owner: dict | None) -> int | None:
    pid = (owner or {}).get("pid")
    return pid if isinstance(pid, int) and not isinstance(pid, bool) else None


def is_stale(path: Path, kill: Callable[[int, int], Any] = os.kill) -> tuple[bool, dict | None]:
    """Stale only when `owner.json` parses, `pid` is an integer, and `kill(pid, 0)` raises ProcessLookupError."""
    owner = read_owner(path)
    pid = owner_pid(owner)
    if pid is None:
        return False, owner
    try:
        kill(pid, 0)
    except ProcessLookupError:
        return True, owner
    except Exception:
        return False, owner
    return False, owner


def log_event(event: str, lock: str, owner: dict | None, d: Path | None = None,
              wall: Callable[[], float] = time.time) -> dict:
    d = Path(d) if d is not None else lock_dir()
    d.mkdir(parents=True, exist_ok=True)
    rec = {"ts": iso(wall()), "lane": LANE, "event": event, "lock": lock, "owner": owner}
    fd = os.open(d / EVENTS_FILE, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(rec) + "\n").encode())
    finally:
        os.close(fd)
    return rec


def held_live(name: str, d: Path | None = None, kill: Callable[[int, int], Any] = os.kill,
              wall: Callable[[], float] = time.time) -> tuple[bool, dict | None]:
    """(live, owner) for lock `name`. A stale lock is removed, with a `stale_lock_removed` event, and is not live."""
    d = Path(d) if d is not None else lock_dir()
    path = d / name
    if not path.is_dir():
        return False, None
    stale, owner = is_stale(path, kill)
    if not stale:
        return True, owner
    log_event("stale_lock_removed", name, owner, d, wall)
    shutil.rmtree(path, ignore_errors=True)
    return False, owner


class Lock:
    """`<lock dir>/<name>`, taken with an atomic `mkdir` and `owner.json` written by temp file plus `os.replace`."""

    def __init__(self, name: str = WINDOW_LOCK, d: Path | None = None, kill: Callable[[int, int], Any] = os.kill,
                 wall: Callable[[], float] = time.time):
        self.name = name
        self.d = Path(d) if d is not None else lock_dir()
        self.path = self.d / name
        self._kill, self._wall = kill, wall
        self.held = False
        self.owner: dict | None = None

    def acquire(self, owner_id: str) -> bool:
        """True if taken. A stale lock is removed (logged) and taken; a live one, from any lane, never is."""
        self.d.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                os.mkdir(self.path)
            except FileExistsError:
                live, _ = held_live(self.name, self.d, self._kill, self._wall)
                if live:
                    return False
                continue
            owner = {"pid": os.getpid(), "id": owner_id, "started_at": iso(self._wall())}
            tmp = self.path / "owner.json.tmp"
            tmp.write_text(json.dumps(owner), encoding="utf-8")
            os.replace(tmp, self.path / "owner.json")
            self.held, self.owner = True, owner
            return True
        return False

    def release(self) -> None:
        if not self.held:
            return
        if owner_pid(read_owner(self.path)) in (os.getpid(), None):
            shutil.rmtree(self.path, ignore_errors=True)
        self.held = False


def live_lane_lock(d: Path, kill, wall) -> tuple[str | None, dict | None]:
    for name in OTHER_LANE_LOCKS:
        live, owner = held_live(name, d, kill, wall)
        if live:
            return name, owner
    return None, None


def wait_for_lanes(th: Thresholds, budget: Budget, d: Path | None = None, clock: Clocks | None = None,
                   kill: Callable[[int, int], Any] = os.kill, busy: Callable[[], list[str]] | None = None) -> dict:
    """Wait (never refuse) while `q2-heavy` or `q7-heavy` is held by a live pid, or an E2 process runs.

    The wait counts toward the budget; `GateBudgetExhausted` is raised only when a wait is needed and the
    budget is spent. Returns `{waited_s, waited_for}`.
    """
    clock = clock or Clocks()
    d = Path(d) if d is not None else lock_dir()
    t0 = clock.mono()
    waited_for: set[str] = set()
    while True:
        name, _ = live_lane_lock(d, kill, clock.wall)
        hits = list(busy()) if busy is not None else []
        if name is None and not hits:
            return {"waited_s": round(clock.mono() - t0, 1), "waited_for": sorted(waited_for)}
        waited_for.update([name] if name else [])
        waited_for.update(hits)
        if budget.exhausted:
            raise GateBudgetExhausted(f"waiting on {name or hits} with the gate-wait budget spent")
        step = max(0.0, min(th.poll_s, budget.remaining))
        before = clock.mono()
        clock.sleep(step)
        budget.add(clock.mono() - before, clock.wall)


@dataclass
class Slot:
    id: str
    kind: str
    gate: dict | None = None
    lanes: list[dict] = field(default_factory=list)
    backoffs: int = 0
    window: Window | None = None


@contextlib.contextmanager
def gated_slot(th: Thresholds, kind: str, id: str, budget: Budget, *, workers: int | None = None,
               loadavg: Callable[[], tuple] = os.getloadavg, foreign: Callable[[], float] | None = None,
               clocks: Clocks | None = None, busy: Callable[[], list[str]] | None = None, d: Path | None = None,
               kill: Callable[[int, int], Any] = os.kill) -> Iterator[Slot]:
    """The gated sequence: (1) load gate, holding no lock; (2) wait on live `q2-heavy`/`q7-heavy`, back to (1) if
    it waited; (3) take `q1-window`; (4) re-check the other lanes' locks, and on a hit release, log `backoff`,
    and go back to (1); (5) yield inside a `Window`; (6) release `q1-window` in a `finally`."""
    clocks = clocks or Clocks()
    d = Path(d) if d is not None else lock_dir()
    slot = Slot(id=id, kind=kind)
    while True:
        slot.gate = wait_for_gate(th, loadavg, clocks, busy, budget)
        lanes = wait_for_lanes(th, budget, d, clocks, kill, busy)
        if lanes["waited_for"]:
            slot.lanes.append(lanes)
            continue
        lock = Lock(WINDOW_LOCK, d, kill, clocks.wall)
        if not lock.acquire(id):
            if budget.exhausted:
                raise GateBudgetExhausted("q1-window held live with the gate-wait budget spent")
            before = clocks.mono()
            clocks.sleep(min(th.poll_s, budget.remaining))
            budget.add(clocks.mono() - before, clocks.wall)
            continue
        blocker, owner = live_lane_lock(d, kill, clocks.wall)
        if blocker is not None:
            lock.release()
            log_event("backoff", blocker, owner, d, clocks.wall)
            slot.backoffs += 1
            continue
        break
    try:
        slot.window = Window(th, kind, workers, loadavg, foreign, clocks)
        with slot.window:
            yield slot
    finally:
        lock.release()


def run_gated(fn: Callable[[Slot, Any], Any], th: Thresholds, kind: str, budget: Budget, *, id: str = "window",
              workers: int | None = None, prepare: Callable[[int], Any] | None = None,
              check: Callable[[Any, Any], str | None] | None = None, cleanup: Callable[[Any], Any] | None = None,
              loadavg: Callable[[], tuple] = os.getloadavg, foreign: Callable[[], float] | None = None,
              clocks: Clocks | None = None, busy: Callable[[], list[str]] | None = None, d: Path | None = None,
              kill: Callable[[int, int], Any] = os.kill) -> dict:
    """Up to `th.attempts` attempts of `fn(slot, prepared)` through `gated_slot`.

    `prepare(attempt)` runs before each attempt's gate wait, `check(prepared, result)` after `q1-window` is
    released (returning an invalid reason or None), `cleanup(prepared)` last. A lock-race back-off never
    spends an attempt. Returns `{attempts: [{attempt, window, result, valid, invalid_reason}], status:
    valid|unconfirmed, reason: attempts|gate_budget|None, valid_attempt}`.
    """
    attempts: list[dict] = []
    for n in range(1, th.attempts + 1):
        prepared = prepare(n) if prepare is not None else None
        try:
            try:
                with gated_slot(th, kind, f"{id}#{n}", budget, workers=workers, loadavg=loadavg, foreign=foreign,
                                clocks=clocks, busy=busy, d=d, kill=kill) as slot:
                    result = fn(slot, prepared)
            except GateBudgetExhausted:
                return {"attempts": attempts, "status": "unconfirmed", "reason": "gate_budget", "valid_attempt": None}
            except GateTimeout as exc:
                attempts.append({"attempt": n, "window": None, "result": None, "valid": False,
                                 "invalid_reason": "gate_timeout", "detail": str(exc)})
                continue
            record = slot.window.record()
            record.update({"gate": slot.gate, "lane_waits": slot.lanes, "backoffs": slot.backoffs})
            reason = record["invalid_reason"]
            extra = check(prepared, result) if check is not None else None
            if reason is None and extra:
                reason = extra
            record["valid"], record["invalid_reason"] = reason is None, reason
            attempts.append({"attempt": n, "window": record, "result": result, "valid": reason is None,
                             "invalid_reason": reason})
            if reason is None:
                return {"attempts": attempts, "status": "valid", "reason": None, "valid_attempt": n}
        finally:
            if cleanup is not None:
                cleanup(prepared)
    return {"attempts": attempts, "status": "unconfirmed", "reason": "attempts", "valid_attempt": None}
