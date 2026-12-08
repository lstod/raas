"""Q1 harness: load gate and locks (AC-16), pre-registration and refusal (AC-1, AC-2), research patches (AC-3,
AC-4, AC-6, AC-9), scoring (AC-4, AC-6, AC-8, AC-9), guard and builds (AC-11, AC-13, AC-14), cell protocol (AC-13
to AC-17), near-duplicates and displacement (AC-10, AC-12), analysis (AC-18 to AC-20), report and verify (AC-21,
AC-24), and an end-to-end run on the mini index (AC-17, AC-23, AC-24).

Offline: hash embedder, `app_index`, mini questions, injected load, `ps`, clocks and lock liveness. Every test
gets a temp `RAAS_LOCK_DIR`, so no test touches the real `raas/runs/locks/`.
"""

from __future__ import annotations

import json
import os
import threading

import pytest

from scripts import loadgate

QUIET = (1.0, 1.0, 1.0)


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    d = tmp_path / "locks"
    monkeypatch.setenv("RAAS_LOCK_DIR", str(d))
    return d


class FakeClock:
    """Monotonic and calendar clocks that only move when `sleep` is called (or `jump` for a host sleep)."""

    def __init__(self, wall: float = 1_800_000_000.0):
        self.m, self.w, self.slept = 0.0, wall, []

    def mono(self) -> float:
        return self.m

    def wall(self) -> float:
        return self.w

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.m += s
        self.w += s

    def clocks(self) -> loadgate.Clocks:
        return loadgate.Clocks(self.mono, self.wall, self.sleep)


FAST = loadgate.Thresholds(sample_s=0.01)


def seq(*values):
    """A load source returning `values` in turn, then repeating the last."""
    it = list(values)

    def loadavg():
        return it.pop(0) if len(it) > 1 else it[0]
    return loadavg


def no_foreign():
    return 0.0


def events(d) -> list[dict]:
    path = d / loadgate.EVENTS_FILE
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def make_lock(d, name, owner: dict | str | None):
    path = d / name
    path.mkdir(parents=True)
    if isinstance(owner, dict):
        (path / "owner.json").write_text(json.dumps(owner))
    elif isinstance(owner, str):
        (path / "owner.json").write_text(owner)
    return path


# --- AC-16: load gate --------------------------------------------------------------------------------
def test_loadgate_thresholds_are_the_spec_defaults():
    th = loadgate.Thresholds()
    assert (th.start_max_1m, th.start_max_5m, th.base_1m, th.own_allowance_query, th.own_allowance_build) == (
        3.0, 4.0, 3.0, 1.5, None)
    assert (th.sample_s, th.poll_s, th.max_wait_s, th.attempts, th.total_wait_budget_s, th.sleep_tolerance_s) == (
        5, 30, 28800, 5, 86400, 2)
    assert th.exclusive_patterns == ("latency_recheck", "scripts.scale_run", "eval.retrieval10x")
    assert th.limit_1m("query") == 4.5 and th.limit_1m("build", workers=2) == 6.0


def test_loadgate_no_start_while_load_high():
    clock = FakeClock()
    budget = loadgate.Budget()
    load = seq((3.1, 1.0, 1.0), (2.0, 4.1, 1.0), (3.0, 4.0, 9.0))
    gate = loadgate.wait_for_gate(FAST, load, clock.clocks(), budget=budget)
    assert gate["load_at_open"] == [3.0, 4.0, 9.0]
    assert gate["waited_s"] == 60 and budget.waited_s == 60 and clock.slept == [30, 30]


def test_loadgate_query_window_valid_at_limit_invalid_above():
    for load, valid in ((4.5, True), (4.6, False)):
        with loadgate.Window(FAST, "query", loadavg=seq((load, 1.0, 1.0)), foreign=no_foreign) as w:
            pass
        rec = w.record()
        assert rec["limit_1m"] == 4.5 and rec["valid"] is valid
        assert rec["invalid_reason"] == (None if valid else "load")


def test_loadgate_build_limit_follows_workers():
    for load, valid in ((6.0, True), (6.1, False)):
        with loadgate.Window(FAST, "build", workers=2, loadavg=seq((load, 1.0, 1.0)), foreign=no_foreign) as w:
            pass
        assert w.limit_1m == 6.0 and w.valid is valid
    with loadgate.Window(FAST, "build", workers=4, loadavg=seq((7.9, 1, 1)), foreign=no_foreign) as w:
        pass
    assert w.limit_1m == 8.0 and w.valid


def test_loadgate_sleep_invalidates_window():
    clock = FakeClock()
    with loadgate.Window(FAST, "query", loadavg=seq(QUIET), foreign=no_foreign, clocks=clock.clocks()) as w:
        clock.w += 2.5  # calendar time moves, monotonic time doesn't: the host slept
    assert w.slept_s == 2.5 and not w.valid and w.invalid_reason == "slept"
    clock2 = FakeClock()
    with loadgate.Window(FAST, "query", loadavg=seq(QUIET), foreign=no_foreign, clocks=clock2.clocks()) as w2:
        clock2.w += 1.5
    assert w2.valid


def test_loadgate_at_most_five_attempts(lock_dir):
    state = {"high": False, "calls": 0}

    def loadavg():
        return (5.0, 1.0, 1.0) if state["high"] else QUIET

    def fn(slot, prepared):
        state["calls"] += 1
        state["high"] = True  # the window's exit sample sees 5.0 > 4.5

    def prepare(n):
        state["high"] = False

    clock = FakeClock()
    out = loadgate.run_gated(fn, FAST, "query", loadgate.Budget(), id="c", prepare=prepare, loadavg=loadavg,
                             foreign=no_foreign, clocks=clock.clocks(), d=lock_dir)
    assert out["status"] == "unconfirmed" and out["reason"] == "attempts"
    assert state["calls"] == 5 and len(out["attempts"]) == 5
    assert all(a["invalid_reason"] == "load" for a in out["attempts"])
    assert not (lock_dir / loadgate.WINDOW_LOCK).exists()


def test_loadgate_check_invalidates_and_valid_stops(lock_dir):
    results = iter(["generic_plans", None])
    out = loadgate.run_gated(lambda slot, p: "ran", FAST, "query", loadgate.Budget(), id="c",
                             check=lambda p, r: next(results), loadavg=seq(QUIET), foreign=no_foreign,
                             clocks=FakeClock().clocks(), d=lock_dir)
    assert out["status"] == "valid" and out["valid_attempt"] == 2
    assert [a["invalid_reason"] for a in out["attempts"]] == ["generic_plans", None]


def test_loadgate_budget_exhaustion(lock_dir):
    """The cumulative wait across two subcommands reaches 86400 s; the pending window is unconfirmed by the
    budget, and no further wait starts."""
    stored: dict = {}

    def persist(b):
        stored["gate_budget"] = b.to_dict()

    clock = FakeClock()
    th = loadgate.Thresholds(sample_s=0.01, poll_s=600, max_wait_s=10**6)  # only the total budget binds here
    first = loadgate.Budget.from_dict(None, persist=persist)
    high = (9.0, 9.0, 9.0)
    load1 = seq(*([high] * 99), QUIET)  # 99 polls of 600 s = 59,400 s, then the gate opens
    out1 = loadgate.run_gated(lambda s, p: None, th, "query", first, id="a", loadavg=load1, foreign=no_foreign,
                              clocks=clock.clocks(), d=lock_dir)
    assert out1["status"] == "valid" and stored["gate_budget"]["waited_s"] == 59400

    second = loadgate.Budget.from_dict(stored["gate_budget"], persist=persist)  # the next subcommand
    calls = {"n": 0}
    out2 = loadgate.run_gated(lambda s, p: calls.__setitem__("n", 1), th, "query", second, id="b",
                              loadavg=seq(high), foreign=no_foreign, clocks=clock.clocks(), d=lock_dir)
    assert out2 == {"attempts": [], "status": "unconfirmed", "reason": "gate_budget", "valid_attempt": None}
    assert calls["n"] == 0 and second.exhausted and stored["gate_budget"]["exhausted"] is True
    assert stored["gate_budget"]["waited_s"] == 86400
    before = list(clock.slept)
    with pytest.raises(loadgate.GateBudgetExhausted):
        loadgate.wait_for_gate(th, seq(QUIET), clock.clocks(), budget=second)
    assert clock.slept == before


def test_loadgate_timeout_after_max_wait():
    th = loadgate.Thresholds(max_wait_s=100, poll_s=30)
    clock = FakeClock()
    with pytest.raises(loadgate.GateTimeout):
        loadgate.wait_for_gate(th, seq((9, 9, 9)), clock.clocks(), budget=loadgate.Budget())
    assert sum(clock.slept) == 100


def test_loadgate_foreign_cpu_recorded_not_gated():
    with loadgate.Window(FAST, "query", loadavg=seq(QUIET), foreign=lambda: 700.0) as w:
        pass
    rec = w.record()
    assert rec["valid"] and rec["foreign_cpu_max"] == 700.0 and rec["foreign_cpu_mean"] == 700.0
    assert all(len(s) == 5 and s[4] == 700.0 for s in rec["load_samples"])


def test_loadgate_foreign_cpu_excludes_own_tree_and_docker():
    ps = "\n".join([
        "  PID  PPID  %CPU COMM",
        "  100     1  90.0 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "  200     1 300.0 /Applications/Docker.app/Contents/MacOS/com.docker.backend",
        "  201     1 250.0 com.apple.Virtualization.VirtualMachine",
        "  300     1  80.0 mds_stores",
        "  400     1  10.0 a", "  401     1  10.0 b", "  402     1  10.0 c", "  403     1   5.0 d",
        "  500     1 400.0 python",       # the harness
        "  501   500 100.0 postgres-cli",  # its child
    ])
    assert loadgate.foreign_cpu(lambda: ps, own_pid=500) == 90.0 + 80.0 + 10.0 + 10.0 + 10.0


def test_loadgate_exclusive_pattern_delays_start():
    ps_out = iter(["  1 /usr/bin/python runs/followup/latency_recheck.py\n  2 zsh"] * 2 + ["  2 zsh"])

    def busy():
        return loadgate.busy_processes(loadgate.EXCLUSIVE_PATTERNS, lambda: next(ps_out), own_pid=99)

    budget, clock = loadgate.Budget(), FakeClock()
    gate = loadgate.wait_for_gate(FAST, seq(QUIET), clock.clocks(), busy=busy, budget=budget)
    assert gate["waited_for"] == ["latency_recheck"] and gate["waited_s"] == 60 and budget.waited_s == 60


# --- AC-16: cross-lane locks -------------------------------------------------------------------------
def test_lock_acquire_atomic(lock_dir):
    barrier, won = threading.Barrier(2), []

    def race(i):
        lock = loadgate.Lock(loadgate.WINDOW_LOCK, lock_dir)
        barrier.wait()
        won.append(lock.acquire(f"t{i}"))

    threads = [threading.Thread(target=race, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(won) == [False, True]
    owner = json.loads((lock_dir / loadgate.WINDOW_LOCK / "owner.json").read_text())
    assert owner["pid"] == os.getpid() and owner["id"] in ("t0", "t1") and owner["started_at"]


def test_lock_waits_on_live_q2_heavy(lock_dir):
    make_lock(lock_dir, "q2-heavy", {"pid": os.getpid(), "id": "q2-build", "started_at": "x"})
    clock = FakeClock()
    sleeps = {"n": 0}

    def sleep(s):
        clock.sleep(s)
        sleeps["n"] += 1
        if sleeps["n"] == 3:
            import shutil
            shutil.rmtree(lock_dir / "q2-heavy")

    clocks = loadgate.Clocks(clock.mono, clock.wall, sleep)
    budget = loadgate.Budget()
    with loadgate.gated_slot(FAST, "query", "S0.hybrid", budget, loadavg=seq(QUIET), foreign=no_foreign,
                             clocks=clocks, d=lock_dir) as slot:
        assert (lock_dir / loadgate.WINDOW_LOCK).is_dir()
    assert budget.waited_s == 90 and slot.lanes[0]["waited_for"] == ["q2-heavy"]
    assert not (lock_dir / loadgate.WINDOW_LOCK).exists() and events(lock_dir) == []


def test_lock_race_recheck(lock_dir, monkeypatch):
    """`q2-heavy` appears right after `q1-window` is taken: release, one backoff line, back to the load gate,
    and the attempt count is unchanged."""
    owner = {"pid": os.getpid(), "id": "q2-sweep", "started_at": "2026-12-07T21:00:00+00:00"}
    original = loadgate.Lock.acquire
    state = {"raced": False, "gate_calls": 0}

    def acquire(self, owner_id):
        ok = original(self, owner_id)
        if ok and not state["raced"]:
            state["raced"] = True
            make_lock(lock_dir, "q2-heavy", owner)
        return ok

    monkeypatch.setattr(loadgate.Lock, "acquire", acquire)

    def loadavg():
        state["gate_calls"] += 1
        return QUIET

    clock = FakeClock()

    def sleep(s):
        clock.sleep(s)
        import shutil
        shutil.rmtree(lock_dir / "q2-heavy", ignore_errors=True)

    out = loadgate.run_gated(lambda slot, p: slot.backoffs, FAST, "query", loadgate.Budget(), id="S0.hybrid",
                             loadavg=loadavg, foreign=no_foreign, clocks=loadgate.Clocks(clock.mono, clock.wall, sleep),
                             d=lock_dir)
    assert out["status"] == "valid" and len(out["attempts"]) == 1 and out["attempts"][0]["result"] == 1
    lines = events(lock_dir)
    assert len(lines) == 1
    assert {k: lines[0][k] for k in ("lane", "event", "lock", "owner")} == {
        "lane": "q1", "event": "backoff", "lock": "q2-heavy", "owner": owner}
    assert state["gate_calls"] >= 2  # went back to step 1
    assert not (lock_dir / loadgate.WINDOW_LOCK).exists()


def test_lock_stale_removed(lock_dir):
    gone = {"pid": 4_000_000, "id": "S1-200.hybrid#1", "started_at": "x"}
    make_lock(lock_dir, loadgate.WINDOW_LOCK, gone)

    def kill(pid, sig):
        raise ProcessLookupError(pid)

    lock = loadgate.Lock(loadgate.WINDOW_LOCK, lock_dir, kill=kill)
    assert lock.acquire("S0.hybrid#1")
    lines = events(lock_dir)
    assert len(lines) == 1 and lines[0]["lane"] == "q1" and lines[0]["event"] == "stale_lock_removed"
    assert lines[0]["lock"] == loadgate.WINDOW_LOCK and lines[0]["owner"] == gone
    assert json.loads((lock_dir / loadgate.WINDOW_LOCK / "owner.json").read_text())["id"] == "S0.hybrid#1"


@pytest.mark.parametrize("owner", [None, "{not json", json.dumps({"id": "q2", "started_at": "x"}),
                                   json.dumps({"pid": "123"})])
def test_lock_missing_or_bad_owner_is_live(lock_dir, owner):
    make_lock(lock_dir, "q2-heavy", owner)
    make_lock(lock_dir, loadgate.WINDOW_LOCK, owner)

    def kill(pid, sig):
        raise ProcessLookupError(pid)  # never consulted without an integer pid

    budget, clock = loadgate.Budget(budget_s=120), FakeClock()
    with pytest.raises(loadgate.GateBudgetExhausted):
        loadgate.wait_for_lanes(FAST, budget, lock_dir, clock.clocks(), kill=kill)
    assert budget.waited_s == 120
    assert not loadgate.Lock(loadgate.WINDOW_LOCK, lock_dir, kill=kill).acquire("S0.hybrid#1")
    assert (lock_dir / "q2-heavy").is_dir() and (lock_dir / loadgate.WINDOW_LOCK).is_dir()
    assert events(lock_dir) == []


def test_lock_permission_error_is_live(lock_dir):
    make_lock(lock_dir, "q7-heavy", {"pid": 1, "step": "x", "started_at": "x"})

    def kill(pid, sig):
        raise PermissionError(pid)

    assert loadgate.held_live("q7-heavy", lock_dir, kill) == (True, {"pid": 1, "step": "x", "started_at": "x"})
    assert events(lock_dir) == []


def test_lock_released_on_exception(lock_dir):
    with pytest.raises(RuntimeError):
        with loadgate.gated_slot(FAST, "query", "S0.hybrid", loadgate.Budget(), loadavg=seq(QUIET),
                                 foreign=no_foreign, clocks=FakeClock().clocks(), d=lock_dir):
            assert (lock_dir / loadgate.WINDOW_LOCK).is_dir()
            raise RuntimeError("boom")
    assert not (lock_dir / loadgate.WINDOW_LOCK).exists()


def test_no_lock_held_while_waiting_for_gate(lock_dir, monkeypatch):
    window = lock_dir / loadgate.WINDOW_LOCK
    seen: list[tuple[str, bool]] = []
    make_lock(lock_dir, "q7-heavy", {"pid": os.getpid(), "step": "x", "started_at": "x"})
    for name in ("wait_for_gate", "wait_for_lanes"):
        original = getattr(loadgate, name)

        def wrapped(*a, _orig=original, _name=name, **k):
            seen.append((_name, window.exists()))
            out = _orig(*a, **k)
            seen.append((_name, window.exists()))
            return out
        monkeypatch.setattr(loadgate, name, wrapped)

    clock = FakeClock()

    def sleep(s):
        seen.append(("sleep", window.exists()))
        clock.sleep(s)
        if sum(1 for n, _ in seen if n == "sleep") == 4:
            import shutil
            shutil.rmtree(lock_dir / "q7-heavy")

    loads = seq((5.0, 5.0, 5.0), (5.0, 5.0, 5.0), QUIET)
    with loadgate.gated_slot(FAST, "query", "S0.hybrid", loadgate.Budget(), loadavg=loads, foreign=no_foreign,
                             clocks=loadgate.Clocks(clock.mono, clock.wall, sleep), d=lock_dir):
        inside = window.exists()
    assert inside and not window.exists()
    assert {n for n, _ in seen} == {"wait_for_gate", "wait_for_lanes", "sleep"}
    assert all(held is False for _, held in seen)
