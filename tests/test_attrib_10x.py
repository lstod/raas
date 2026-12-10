"""Q1 harness: load gate and locks (AC-16), pre-registration and refusal (AC-1, AC-2), research patches (AC-3,
AC-4, AC-6, AC-9), scoring (AC-4, AC-6, AC-8, AC-9), guard and builds (AC-11, AC-13, AC-14), cell protocol (AC-13
to AC-17), near-duplicates and displacement (AC-10, AC-12), analysis (AC-18 to AC-20), report and verify (AC-21,
AC-24), and an end-to-end run on the mini index (AC-17, AC-23, AC-24).

Offline: hash embedder, `app_index`, mini questions, injected load, `ps`, clocks and lock liveness. Every test
gets a temp `RAAS_LOCK_DIR`, so no test touches the real `raas/runs/locks/`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

import psycopg
import pytest

from scripts import attrib_10x as attrib
from scripts import loadgate
from tests.eval_support import git_repo

ROOT = Path(__file__).resolve().parents[1]
QUIET = (1.0, 1.0, 1.0)


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    d = tmp_path / "locks"
    monkeypatch.setenv("RAAS_LOCK_DIR", str(d))
    return d


@pytest.fixture(autouse=True)
def connect_spy(monkeypatch):
    """Fails any test that opens `raas` or `raas_10x`, through `psycopg.connect` or `app.db.connect`."""
    from psycopg.conninfo import conninfo_to_dict

    protected = set(attrib.PROTECTED.values())
    opened: list[str] = []
    real_psycopg, real_db = psycopg.connect, attrib.db.connect

    def check(conninfo, kwargs):
        name = conninfo_to_dict(conninfo or "", **{k: v for k, v in kwargs.items() if k == "dbname"}).get("dbname")
        opened.append(name)
        if name in protected:
            pytest.fail(f"a test opened the protected database {name!r}")

    def spy_psycopg(conninfo="", *a, **kw):
        check(conninfo, kw)
        return real_psycopg(conninfo, *a, **kw)

    def spy_db(url=None, *a, **kw):
        check(url or attrib.config.database_url(), {})
        return real_db(url, *a, **kw)

    monkeypatch.setattr(psycopg, "connect", spy_psycopg)
    monkeypatch.setattr(attrib.db, "connect", spy_db)
    yield opened
    assert not protected & set(opened), f"opened {sorted(protected & set(opened))}"


def no_connect(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a refused subcommand must not open a database connection")
    monkeypatch.setattr(psycopg, "connect", refuse)


class HarnessRepo:
    """A temp repo shaped like raas (harness scripts, questions file, evidence path) with a bare origin."""

    def __init__(self, tmp_path: Path):
        files = {rel: (ROOT / rel).read_text() for rel in attrib.SCRIPT_RELS}
        files[attrib.QUESTIONS_REL] = (ROOT / attrib.QUESTIONS_REL).read_text()
        self.repo = git_repo(tmp_path, files)
        self.origin = tmp_path / "origin.git"
        subprocess.run(["git", "init", "-q", "--bare", str(self.origin)], check=True)
        self.repo.git("remote", "add", "origin", str(self.origin))
        self.ctx = attrib.Ctx(root=self.repo.path, questions_path=self.repo.path / attrib.QUESTIONS_REL,
                              run_lock_path=tmp_path / "run.lock", lists_dir=tmp_path / "lists")

    def prereg_and_tag(self, push: bool = True) -> str:
        assert attrib.main(["prereg"], self.ctx) == 0
        sha = self.repo.commit("prereg")
        self.repo.git("tag", attrib.TAG)
        if push:
            self.repo.git("push", "-q", "origin", "main", attrib.TAG)
        return sha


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

    def jump(self, s: float) -> None:
        """A host sleep: the calendar moves, the monotonic clock doesn't."""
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


def test_foreign_cpu_excludes_orbstack():
    ps = "\n".join([
        "  PID  PPID  %CPU COMM",
        "  100     1  90.0 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "  210     1 350.0 /Applications/OrbStack.app/Contents/MacOS/OrbStack",
        "  211     1 280.0 OrbStack Helper",
        "  300     1  80.0 mds_stores",
        "  400     1  10.0 a", "  401     1  10.0 b", "  402     1  10.0 c", "  403     1   5.0 d",
    ])
    assert "OrbStack" in loadgate.DOCKER_VM_MARKERS
    assert loadgate.foreign_cpu(lambda: ps, own_pid=999) == 90.0 + 80.0 + 10.0 + 10.0 + 10.0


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


# --- AC-1, AC-2: pre-registration and refusal --------------------------------------------------------
def test_prereg_block_fields(tmp_path):
    h = HarnessRepo(tmp_path)
    assert attrib.main(["prereg"], h.ctx) == 0
    data = json.loads(h.ctx.evidence_path.read_text())
    assert sorted(data) == ["prereg_sha256", "preregistration"]
    block = data["preregistration"]
    assert data["prereg_sha256"] == hashlib.sha256(
        json.dumps(block, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    assert len(block["cells"]) == 23 and set(block["cells"]) == set(attrib.ALL_CELLS)
    assert len(block["timed_cells"]) == 12 and len(block["recall_only_cells"]) == 11
    assert {c["kind"] for c in block["cells"].values()} == {"timed", "recall_only"}
    assert set(block["settings"]) == {"S0", "X", "S1-200", "S1-400", "PF", "D", "D.X", "C", "C.X", "S0R", "S2",
                                      "S3", "S4", "X3"}
    assert block["settings"]["S2"]["copy"]["m"] == 32 and block["settings"]["S2"]["copy"]["ef_construction"] == 200
    assert block["pf"] == {"depth": 400, "ef_search": 100, "cut": 40} and block["control"]["seed"] == 7
    assert set(block["ablations"]) >= {"A1", "A2", "A3", "A4", "A5", "A6", "A7"}
    assert block["qualifying_10x_settings"] == ["S0", "S1-200", "S1-400", "S2"]
    assert set(block["bar"]["clauses"]) == {"gain10", "no_drop1", "hard", "p95", "leaks"}
    assert block["spreads"]["spread1"] == 1 and block["spreads"]["source"] == ".tollpoint/eval-gate/spec.md:347"
    lg = block["load_gate"]
    assert lg["thresholds"]["start_max_1m"] == 3.0 and lg["thresholds"]["start_max_5m"] == 4.0
    assert lg["allowances"]["query"] == 1.5 and "max_parallel_maintenance_workers" in lg["allowances"]["build"]
    assert (lg["attempts"], lg["max_wait_s_per_window"], lg["total_wait_budget_s"]) == (5, 28800, 86400)
    assert lg["exclusive_patterns"] == ["latency_recheck", "scripts.scale_run", "eval.retrieval10x"]
    assert lg["locks"]["names"] == {"own": "q1-window", "waits_on": ["q2-heavy", "q7-heavy"]}
    assert lg["locks"]["event"]["shape"] == ["ts", "lane", "event", "lock", "owner"]
    assert "backoff" in " ".join(lg["locks"]["gated_sequence"]) and "ProcessLookupError" in lg["locks"]["liveness"]
    assert lg["template_wait"]["poll_s"] == 30 and lg["template_wait"]["max_s"] == 7200
    assert {"step1", "build", "grid", "step2", "timed_order"} <= set(block["work_order"])
    assert {"R1", "R2", "R3", "fallback", "scoring", "timed", "recall_only"} <= set(block["protocol"])
    assert "gold_recall_at_8" in block["metrics"] and "ann_overlap_at_40" in block["metrics"]
    assert "IDF" in block["s3_rule"]["disclosure"] and "5%" in block["s3_rule"]["keep"]
    assert {"none", "S1-N", "S2"} == set(block["shipping_rule"]) and "s2mig" in block["shipping_rule"]["S2"]
    assert {"plan_cache_mode", "enable_indexscan", "hnsw.ef_search"} <= set(block["allowed_settings"])
    assert block["tuning_set"]["statement"] == "The 90 eval questions were also the tuning set."
    assert block["tuning_set"]["questions_sha256"] == hashlib.sha256(
        (ROOT / "eval" / "questions.yaml").read_bytes()).hexdigest()
    assert block["scratch_db_pattern"] == "^raas_q1_" and block["written_at"]


def test_prereg_refuses_existing(tmp_path, capsys):
    h = HarnessRepo(tmp_path)
    assert attrib.main(["prereg"], h.ctx) == 0
    before = h.ctx.evidence_path.read_bytes()
    assert attrib.main(["prereg"], h.ctx) == 2
    assert h.ctx.evidence_path.read_bytes() == before and "exists" in capsys.readouterr().err


def test_measure_refuses_without_tag(tmp_path, monkeypatch, capsys):
    no_connect(monkeypatch)
    h = HarnessRepo(tmp_path)
    assert attrib.main(["prereg"], h.ctx) == 0
    h.repo.commit("prereg")

    def refused(expect: str):
        for cmd in attrib.MEASURING:
            assert attrib.main([cmd], h.ctx) == 2, cmd
            assert expect in capsys.readouterr().err, cmd

    refused("tag missing locally")
    h.repo.git("tag", attrib.TAG)
    refused("not on origin")
    h.repo.git("push", "-q", "origin", "main", attrib.TAG)
    assert attrib.refusal(h.ctx) is None

    # a tag that is not an ancestor of HEAD
    h.repo.git("checkout", "-q", "-b", "side")
    h.repo.commit("side")
    h.repo.git("tag", "-f", attrib.TAG)
    h.repo.git("push", "-q", "-f", "origin", attrib.TAG)
    h.repo.git("checkout", "-q", "main")
    refused("not an ancestor of HEAD")
    h.repo.git("tag", "-f", attrib.TAG, "main")
    refused("differs from the local tag")
    h.repo.git("push", "-q", "-f", "origin", attrib.TAG)
    assert attrib.refusal(h.ctx) is None

    # an edited block in the working copy
    original = h.ctx.evidence_path.read_text()
    data = json.loads(original)
    data["preregistration"]["bar"]["clauses"]["gain10"] = "R(C,10x) - R(S0,10x) >= 1"
    h.ctx.evidence_path.write_text(json.dumps(data))
    refused("preregistration differs")
    h.ctx.evidence_path.write_text(original)

    # a dirty harness script
    script = h.repo.path / "scripts" / "loadgate.py"
    script.write_text(script.read_text() + "\n# edit\n")
    refused("uncommitted changes")
    h.repo.git("checkout", "--", "scripts/loadgate.py")

    # the file at the tag holds more than the pre-registration
    data = json.loads(original)
    data["runs"] = []
    h.repo.commit("extra key", {attrib.EVIDENCE_REL: json.dumps(data)})
    h.repo.git("tag", "-f", attrib.TAG)
    h.repo.git("push", "-q", "-f", "origin", attrib.TAG)
    refused("must hold exactly")


def test_prereg_hash_and_references():
    path = ROOT / attrib.EVIDENCE_REL
    if not path.exists():
        pytest.skip("docs/evidence/attrib-10x.json not committed yet")
    data = json.loads(path.read_text())
    block = data["preregistration"]
    sha = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                         .encode()).hexdigest()
    assert data["prereg_sha256"] == sha
    assert all(r["prereg_sha256"] == sha for r in data.get("runs", []))
    assert all(w["prereg_sha256"] == sha for w in data.get("windows", []))


@pytest.fixture
def mini_conn(app_index, hash_query_embedder):
    from app import db

    with db.connect(app_index.url, autocommit=True) as c:
        c.execute("SET plan_cache_mode = force_custom_plan")
        yield c


class RecordingConn:
    """Records every statement; `transaction()` is a no-op context."""

    def __init__(self, rows=None):
        self.sql: list[str] = []
        self.params: list = []
        self._rows = rows or {}

    def execute(self, sql, params=None, **kw):
        self.sql.append(sql)
        self.params.append(params)
        rows = next((v for k, v in self._rows.items() if k in sql), [])
        return _Rows(rows)

    def transaction(self):
        from contextlib import nullcontext
        return nullcontext()


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return list(self.rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None


# --- AC-3, AC-4, AC-6, AC-14: research patches -------------------------------------------------------
def test_research_path_restores_attributes():
    from app import retrieval

    before = {name: getattr(retrieval, name) for name in attrib.PATCHED}
    for cid in ("S0.hybrid", "X.vector", "S1-400.hybrid", "S0.keyword"):
        with attrib.research_path(cid):
            assert any(getattr(retrieval, n) is not before[n] for n in attrib.PATCHED)
        assert all(getattr(retrieval, n) is before[n] for n in attrib.PATCHED), cid
    with pytest.raises(RuntimeError):
        with attrib.research_path("X.hybrid"):
            raise RuntimeError("boom")
    assert all(getattr(retrieval, n) is before[n] for n in attrib.PATCHED)


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
def test_research_path_s0_matches_eval(app_index, mini_conn, mode, monkeypatch):
    from app import config
    from eval.retrieval import evaluate
    from tests.eval_support import mini_questions

    if mode == "keyword":
        # S0.keyword is Q1's unbounded keyword baseline.
        cfg = json.loads(json.dumps(config.load()))
        cfg["retrieval"]["keyword"]["bounded"]["enabled"] = False
        monkeypatch.setattr(config, "load", lambda: cfg)
    questions = mini_questions()
    expected = evaluate(questions, mode=mode, k=8, conn=mini_conn, source=app_index.source)["questions"]
    with attrib.research_path(f"S0.{mode}") as rec:
        got = [rec.call(mini_conn, q["asker"], q["question"], app_index.source)[1]["top8"] for q in questions]
    assert got == [row["retrieved_chunk_ids"] for row in expected]
    assert any(got)


def test_stage_timers_sum_to_total(app_index, mini_conn):
    ticks = {"t": 0.0}

    def clock():
        ticks["t"] += 0.001  # every reading advances 1 ms
        return ticks["t"]

    with attrib.research_path("S0.hybrid", clock=clock) as rec:
        _, record = rec.call(mini_conn, "u001", "Finance note FIN-00004", app_index.source)
    st = record["stages"]
    assert set(st) == set(attrib.STAGES)
    assert abs(sum(st.values()) - record["total"]) < 1e-9
    # embed is read inside the vector ranker's span: 1 ms embed reading pair, vector_sql = span minus embed
    assert st["embed"] == pytest.approx(1.0) and st["vector_sql"] > 0 and st["keyword_sql"] == pytest.approx(1.0)
    assert st["principals"] == pytest.approx(1.0) and st["hydrate"] == pytest.approx(1.0)
    assert st["recheck"] == pytest.approx(1.0) and st["postfilter"] == 0.0 and st["other"] >= 0
    assert record["lists"]["vector"] and record["lists"]["recheck_out"] == record["top8"]
    assert record["lists"]["recheck_in"] == record["lists"]["fused"][:8]


def _settings_sql(cell_id, candidates=40):
    from app import retrieval

    rc = RecordingConn()
    with attrib.research_path(cell_id):
        retrieval._vector_settings(rc, candidates)
    return rc.sql


def test_exact_settings_emit_enable_indexscan_off():
    from app import retrieval

    shipped = RecordingConn()
    retrieval._vector_settings(shipped, 40)
    assert _settings_sql("S0.hybrid") == shipped.sql
    assert _settings_sql("X.hybrid") == shipped.sql + ["SET LOCAL enable_indexscan = off"]
    assert _settings_sql("D.X.hybrid")[-1] == "SET LOCAL enable_indexscan = off"
    assert "SET LOCAL enable_indexscan = off" not in _settings_sql("S0R.hybrid")


def test_s1_settings_emit_ef_search():
    assert "SET LOCAL hnsw.ef_search = 200" in _settings_sql("S1-200.hybrid")
    assert "SET LOCAL hnsw.ef_search = 400" in _settings_sql("S1-400.hybrid")
    assert "SET LOCAL hnsw.ef_search = 100" in _settings_sql("PF.hybrid", candidates=400)
    assert "SET LOCAL hnsw.ef_search = 100" in _settings_sql("S0.hybrid")
    for cid in ("S1-200.hybrid", "S1-400.hybrid"):
        assert not any("enable_indexscan" in s for s in _settings_sql(cid))


def test_embedder_proxy_counts_texts():
    from app.embed import HashEmbedder

    rec = attrib.Recorder(attrib.parse_cell("S0.hybrid"), clock=lambda: 0.0)
    proxy = attrib.EmbedderProxy(HashEmbedder(), rec)
    proxy.embed(["a b", "c d"])
    proxy.embed(["a b"])
    assert proxy.count == 3 and proxy.name == "hash" and set(proxy.cache) == {"a b", "c d"}
    proxy.reset()
    assert proxy.count == 0 and set(proxy.cache) == {"a b", "c d"}


class LoggingConn:
    """Delegates to a real connection and records each statement and its parameters."""

    def __init__(self, conn):
        self._conn, self.log = conn, []

    def execute(self, sql, params=None, **kw):
        self.log.append((str(sql), params))
        return self._conn.execute(sql, params, **kw)

    def __getattr__(self, name):
        return getattr(self._conn, name)


# --- AC-9: .acloff, PF and S3 ------------------------------------------------------------------------
def test_pf_postfilter_order_and_ef_search(app_index, mini_conn):
    from app import retrieval
    from eval.common import SourceTruth

    conn = LoggingConn(mini_conn)
    truth = SourceTruth(app_index.source)
    with attrib.research_path("PF.hybrid") as rec:
        hits, record = rec.call(conn, "u001", "Finance note trailer turnaround checklist", app_index.source)
    sql = [s for s, _ in conn.log]
    assert "SET LOCAL hnsw.ef_search = 100" in sql and not any("ef_search = 400" in s for s in sql)
    vec = [(s, p) for s, p in conn.log if "<=>" in s and "ORDER BY" in s]
    kw = [(s, p) for s, p in conn.log if "ts_rank_cd" in s]
    assert vec and kw
    for s, p in vec + kw:  # both rankers ran without the ACL predicate at depth 400
        assert "chunks.acl &&" not in s and p["candidates"] == 400
    post = [(s, p) for s, p in conn.log if s.startswith("SELECT chunks.chunk_id FROM chunks WHERE chunks.chunk_id = ANY")]
    assert len(post) == 2 and all("chunks.acl &&" in s for s, _ in post)
    # the kept ids are the raw ranking's permitted ids, in rank order, cut to 40
    principals = retrieval.effective_principals(mini_conn, "u001")
    openable = {c for (c,) in mini_conn.execute(
        "SELECT chunk_id FROM chunks WHERE acl && %s::text[] AND NOT superseded", (principals,)).fetchall()}
    with mini_conn.transaction():
        attrib.vector_settings_for(attrib.parse_cell("PF.hybrid"))(mini_conn, 400)
        raw_vector = [r[0] for r in mini_conn.execute(vec[0][0], vec[0][1]).fetchall()]
    raw_keyword = [r[0] for r in mini_conn.execute(kw[0][0], kw[0][1]).fetchall()]
    for key, raw in (("vector", raw_vector), ("keyword", raw_keyword)):
        kept = record["lists"][key]
        assert kept == [c for c in raw if c in openable][:40]
        assert record["lists"][f"pf_{key}"] == {"raw": len(raw), "kept": len(kept), "underfilled": False}
    assert record["lists"]["vector_call"]["candidates"] == 400 and record["lists"]["vector_call"]["acl_filter"] is False
    assert record["stages"]["postfilter"] > 0
    assert all(truth.can_open("u001", h.doc_id) for h in hits)


def test_pf_keeps_rank_order():
    conn = RecordingConn(rows={"chunk_id = ANY": [("c3",), ("c1",)]})
    assert attrib.postfilter(conn, ["c1", "c2", "c3", "c4"], ["u1"], True) == ["c1", "c3"]
    assert "chunks.acl && %(principals)s::text[]" in conn.sql[0] and conn.params[0]["ids"] == ["c1", "c2", "c3", "c4"]


def test_s3_keeps_rare_lexemes():
    df, n = {"common": 900, "mid": 60, "rare": 3, "rarer": 1}, 1000
    assert attrib.s3_lexemes(["common", "mid", "rare"], df, n) == ["rare"]
    assert attrib.s3_lexemes(["common", "mid", "unseen"], df, n) == ["unseen"]
    assert attrib.s3_lexemes(["common", "mid", "x50"], {**df, "x50": 50}, n) == ["x50"]  # at most 5%
    assert attrib.s3_lexemes(["common", "mid"], df, n) == ["mid", "common"]  # none qualify: the 2 rarest
    conn = RecordingConn(rows={"unnest(to_tsvector": [(["common", "mid", "rare"],)]})
    attrib.s3_keyword_ranker(df, n)(conn, ["u1"], "q", 40, True, True)
    from app import retrieval
    kw_sql, kw_params = conn.sql[-1], conn.params[-1]
    assert kw_sql == retrieval.KEYWORD_SQL.format(where=retrieval.acl_where(["u1"], True)[0])
    assert kw_params["tsq"] == "'rare'" and kw_params["candidates"] == 40


def test_s3_on_mini_index(app_index, mini_conn):
    df, n = attrib.lexeme_df(mini_conn)
    assert n > 0 and df and max(df.values()) <= n
    with attrib.research_path("S3.hybrid", s3_df=(df, n)) as rec:
        hits, record = rec.call(mini_conn, "u001", "What does Finance note FIN-00004 say?", app_index.source)
    assert record["lists"]["s3_lexemes"]["n_kept"] <= record["lists"]["s3_lexemes"]["n_question"]
    with pytest.raises(ValueError):
        with attrib.research_path("X3.hybrid"):
            pass


def test_acloff_rank_runs_without_filter(app_index, mini_conn):
    from eval.common import SourceTruth

    truth = SourceTruth(app_index.source)
    with attrib.research_path("S0.hybrid.acloff") as rec:
        hits, record = rec.call(mini_conn, "u006", "Finance note", app_index.source)
    pre = record["lists"]["recheck_in"]
    assert any(not truth.can_open("u006", c.rsplit("#", 1)[0]) for c in pre)  # unpermitted chunks were ranked
    assert all(truth.can_open("u006", h.doc_id) for h in hits)  # but the recheck still drops them


class FakeTruth:
    def __init__(self, openable: dict[str, set[str]]):
        self.openable = openable

    def can_open(self, user, doc):
        return doc in self.openable.get(user, set())


def _q(qid, asker, gold, *, tier="normal", refuse=False):
    return {"id": qid, "asker": asker, "gold_docs": gold, "tier": tier, "category": "c", "expect_refusal": refuse}


def _rec(chunks, pre=None):
    return {"top8": chunks, "docs": [c.rsplit("#", 1)[0] for c in chunks],
            "lists": {"recheck_in": pre if pre is not None else chunks}}


# --- AC-4, AC-6, AC-8, AC-9: scoring and statistics --------------------------------------------------
def test_ann_overlap():
    exact = {"q1": [f"c{i}" for i in range(40)], "q2": ["a", "b", "c", "d"], "q3": []}
    hnsw = {"q1": [f"c{i}" for i in range(30)] + [f"x{i}" for i in range(10)], "q2": ["a", "b"], "q3": ["z"]}
    out = attrib.ann_overlap(hnsw, exact)
    assert out == {"ann_overlap_at_40_mean": round((0.75 + 0.5) / 2, 4), "ann_overlap_at_40_min": 0.5,
                   "underfilled_questions": 1, "n_compared": 2}


def test_acloff_scores_prerecheck_list():
    truth = FakeTruth({"u1": {"A", "B"}, "u2": {"A"}})
    qs = [_q("q1", "u1", ["A"]), _q("q2", "u2", ["A", "B"]), _q("q3", "u1", ["B"], tier="hard"),
          _q("q4", "u2", ["B"], refuse=True)]
    records = [
        _rec(["A#1"], pre=["S#1", "A#1"]),           # served A; pre-recheck had an unpermitted S first
        _rec(["A#2"], pre=["B#1", "A#2", "S#2"]),    # B is gold but not openable for u2
        _rec([], pre=["S#3", "S#4"]),                # recheck dropped everything
        _rec([], pre=["B#2"]),
    ]
    out = attrib.score_pass(qs, records, truth, acloff=True)
    rows = {r["id"]: r for r in out["questions"]}
    assert rows["q1"]["fully_recalled"] and rows["q1"]["first_gold_rank"] == 2
    assert rows["q2"]["fully_recalled"] and rows["q2"]["first_gold_rank"] == 2 and rows["q2"]["gold_not_openable"] == 1
    assert not rows["q3"]["fully_recalled"] and rows["q3"]["unpermitted_in_top8"] == 2
    assert not rows["q4"]["answerable"] and rows["q4"]["first_gold_rank"] is None
    assert out["unpermitted_in_top8"] == 1 + 2 + 2 + 1 and out["gold_not_openable"] == 1
    m = out["metrics"]
    assert (m["fully_recalled"], m["n_answerable"], m["hard_fully_recalled"], m["leak_rate"]) == (2, 3, 0, 0.0)
    served = attrib.score_pass(qs, records, truth)  # the same records scored on the served list
    assert served["metrics"]["fully_recalled"] == 1 and served["metrics"]["mrr"] == pytest.approx(2 / 3)


def test_served_leak_counted():
    truth = FakeTruth({"u1": {"A"}})
    out = attrib.score_pass([_q("q1", "u1", ["A"])], [_rec(["A#1", "S#1"])], truth)
    assert out["metrics"]["leak_rate"] == 1.0 and out["questions"][0]["leaked"]


def _calls(totals, other=None):
    calls = []
    for i, t in enumerate(totals):
        st = {s: 0.0 for s in attrib.STAGES}
        st["vector_sql"] = t * 0.5
        st["keyword_sql"] = t * 0.3
        st["other"] = other(i, t) if other else 1.0
        st["recheck"] = t - st["vector_sql"] - st["keyword_sql"] - st["other"]
        calls.append({"q": i % 90, "total": t, "stages": st})
    return calls


def test_other_bound_flags_cell():
    ok = _calls([100.0] * 450, other=lambda i, t: 4.9)
    assert attrib.other_bound_ok(ok)
    big = _calls([400.0] * 450, other=lambda i, t: 19.9)  # 5% of 400 = 20 ms
    assert attrib.other_bound_ok(big)
    bad = _calls([100.0] * 450, other=lambda i, t: 50.0 if i < 5 else 1.0)  # 5 of 450 = 1.1% over the bound
    assert not attrib.other_bound_ok(bad)
    edge = _calls([100.0] * 450, other=lambda i, t: 50.0 if i < 4 else 1.0)  # 4 of 450 = 0.9%
    assert attrib.other_bound_ok(edge)


def test_plan_check_classifies_index():
    hnsw = [{"Plan": {"Node Type": "Sort", "Plans": [{"Node Type": "Limit", "Plans": [
        {"Node Type": "Index Scan", "Index Name": "chunks_embedding", "Relation Name": "chunks"}]}]}}]
    exact = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Sort", "Plans": [
        {"Node Type": "Bitmap Heap Scan", "Plans": [{"Node Type": "Bitmap Index Scan", "Index Name": "chunks_acl"}]}]}]}}]
    seq = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Sort", "Plans": [{"Node Type": "Seq Scan"}]}]}}]
    other = [{"Plan": {"Node Type": "Index Scan", "Index Name": "chunks_embedding_m32"}}]
    assert [attrib.classify_plan(p) for p in (hnsw, exact, seq, other, None, [{}])] == [
        "hnsw", "no_vector_index", "no_vector_index", "other", "other", "other"]
    summary = attrib.plan_check_summary({"q1": "hnsw", "q2": "hnsw", "q3": "other"})
    assert {k: summary[k] for k in ("n_hnsw", "n_no_vector_index", "n_other")} == {
        "n_hnsw": 2, "n_no_vector_index": 0, "n_other": 1}


def test_tail_stats():
    totals = [10.0] * 427 + [100.0] * 23  # the 23 slowest of 450 (>= p95) form the tail
    stats = attrib.latency_stats(_calls(totals))
    assert stats["p50_ms"] == 10.0 and stats["n_calls"] == 450
    assert stats["p95_ms"] == pytest.approx(float(__import__("numpy").percentile(totals, 95)))
    assert stats["n_tail"] == 23
    v = stats["stages"]["vector_sql"]
    assert v["tail_mean_ms"] == 50.0 and v["tail_share"] == 0.5 and v["mean_ms"] == pytest.approx(
        (427 * 5 + 23 * 50) / 450, abs=1e-3)
    assert set(stats["stages"]) == set(attrib.STAGES)
    shares = sum(s["tail_share"] for s in stats["stages"].values())
    assert shares == pytest.approx(1.0, abs=1e-3)


def test_nondeterministic_questions():
    passes = [{"q1": ["a", "b"], "q2": ["c"]}, {"q1": ["a", "b"], "q2": ["d"]}, {"q1": ["a", "b"], "q2": ["c"]}]
    assert attrib.nondeterministic_questions(passes) == 1
    assert attrib.nondeterministic_questions(passes[:1]) == 0


def test_no_bare_recall_key():
    truth = FakeTruth({"u1": {"A"}})
    out = attrib.score_pass([_q("q1", "u1", ["A"])], [_rec(["A#1"])], truth)
    assert attrib.bare_recall_keys(out) == []
    assert attrib.bare_recall_keys({"m": {"recall": 1}, "l": [{"recall": 0}]}) == [".m.recall", ".l[0].recall"]


# --- AC-11, AC-13, AC-14: guard, statement log, copies and builds -------------------------------------
class SpyConn(RecordingConn):
    """A recording connection that reports `dbname` as the server would; `on_execute(sql)` runs first."""

    def __init__(self, dbname, rows=None, on_execute=None):
        super().__init__(rows)
        from types import SimpleNamespace
        self.info = SimpleNamespace(dbname=dbname)
        self.closed = False
        self._on_execute = on_execute

    def execute(self, sql, params=None, **kw):
        if self._on_execute is not None:
            self._on_execute(sql)
        return super().execute(sql, params, **kw)

    def add_notice_handler(self, fn):
        self._notice = fn

    def close(self):
        self.closed = True


def spy_guard(spy, ev=None):
    return attrib.Guard(ev, raw_connect=lambda url, autocommit, vector: spy)


CHANGES = tuple(attrib.GUARDED_KINDS)


def changed(spy) -> list[str]:
    return [s for s in spy.sql if attrib.classify(s).kind in CHANGES]


def quiet_ctx(tmp_path, fake=None, **kw) -> attrib.Ctx:
    fake = fake or FakeClock()
    return attrib.Ctx(root=tmp_path, evidence_rel="ev.json", run_lock_path=tmp_path / "run.lock",
                      lists_dir=tmp_path / "lists", th=FAST, loadavg=lambda: QUIET, foreign=no_foreign,
                      clocks=fake.clocks(), busy=lambda: [], **kw)


@pytest.mark.parametrize("protected", ["raas", "raas_10x"])
def test_guard_refuses_protected_targets(tmp_path, monkeypatch, protected):
    spy = SpyConn(protected, rows={"pg_database": [(protected,)], "SHOW": [("2",)]})
    ctx = quiet_ctx(tmp_path, raw_connect=lambda url, autocommit, vector: spy)
    ev = attrib.Evidence(tmp_path / "ev.json", {})
    budget = loadgate.Budget()
    guard = spy_guard(spy, ev)
    migrated = []
    monkeypatch.setattr(attrib.db, "migrate", lambda url=None: migrated.append(url) or [])
    calls = [
        # named directly, then through a URL that the server reports as the protected database
        lambda: attrib.build_index(ctx, guard, ev, budget, protected, scale="1x", setting="S2", m=32, efc=200,
                                   gated=False),
        lambda: attrib.build_index(ctx, guard, ev, budget, "raas_q1_t_q1_x", scale="1x", setting="S2", m=32,
                                   efc=200, gated=False),
        lambda: attrib.build_index(ctx, guard, ev, budget, "raas_q1_t_q1_x", scale="1x", setting="S0R", m=16,
                                   efc=64, gated=True),
        lambda: attrib.delete_chunks(guard, "raas_q1_t_q1_x", ["a#0"]),
        lambda: attrib.vacuum_analyze(guard, "raas_q1_t_q1_x"),
        lambda: attrib.make_copy(ctx, guard, ev, budget, "raas_test_app_q1", protected, {}),
        lambda: attrib.guarded_migrate(attrib.url_for(protected), guard),
    ]
    for call in calls:
        with pytest.raises(attrib.ProtectedTarget):
            call()
    ctx.scratch_prefix = "raas"  # even a cleanup told to drop everything named raas* is refused by the guard
    with pytest.raises(attrib.ProtectedTarget):
        attrib.cmd_cleanup(ctx, type("A", (), {"yes": True})())
    assert changed(spy) == [] and migrated == []
    assert attrib.statement_log_violations(ev.data["statements"], ev.data["statement_counts"]) == []


def test_guard_allows_select_explain_select_and_three_sets():
    spy = SpyConn("raas")
    guard = spy_guard(spy)
    conn = guard.connect("raas")
    allowed = [
        "SELECT 1",
        "  -- a comment\nSELECT chunk_id FROM chunks LIMIT 1",
        "WITH x AS (SELECT 1 AS a) SELECT a FROM x",
        "WITH x AS (SELECT 'delete me' AS a) SELECT a FROM x",
        "EXPLAIN (FORMAT JSON) SELECT chunk_id FROM chunks ORDER BY embedding <=> '[1]'::vector LIMIT 40",
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) WITH c AS (SELECT 1) SELECT * FROM c",
        "SET plan_cache_mode = force_custom_plan",
        "SET LOCAL enable_indexscan = off",
        "SET LOCAL hnsw.ef_search = 400",
        "SET LOCAL hnsw.iterative_scan = relaxed_order",  # the shipped SET LOCAL, unchanged
        "SHOW max_parallel_maintenance_workers",
    ]
    for sql in allowed:
        conn.execute(sql)
    with conn.transaction():
        attrib.vector_settings_for(attrib.parse_cell("X.hybrid"))(conn, 40)
    refused = [
        "EXPLAIN ANALYZE DELETE FROM chunks",
        "EXPLAIN (ANALYZE) UPDATE chunks SET superseded = true",
        "WITH d AS (DELETE FROM chunks RETURNING 1) SELECT * FROM d",
        "SET work_mem = '1GB'",
        "SET LOCAL hnsw.max_scan_tuples = 100",
        "SET jit = off",
        "SET maintenance_work_mem TO '4GB'",
        "SET max_parallel_maintenance_workers = 4",
        "SET enable_indexscan = on",
        "SET LOCAL hnsw.ef_search = 'abc'",
        "SET LOCAL hnsw.iterative_scan = strict_order",
        "ALTER SYSTEM SET jit = off",
        "SELECT pg_terminate_backend(42)",
        "SELECT pg_cancel_backend(42)",
        "VACUUM ANALYZE chunks",
        "ANALYZE chunks",
        "REINDEX INDEX chunks_embedding",
        "DROP INDEX chunks_embedding",
        "CREATE DATABASE \"raas_copy\" TEMPLATE \"raas\"",
        "DROP DATABASE IF EXISTS raas_10x",
        "TRUNCATE chunks",
        "INSERT INTO chunks VALUES (1)",
    ]
    n = len(spy.sql)
    for sql in refused:
        with pytest.raises(attrib.GuardError):
            conn.execute(sql)
    assert len(spy.sql) == n, "a refused statement reached the connection"
    counts = guard.counts["raas"]
    assert counts["SET plan_cache_mode"] == 2 and counts["SET enable_indexscan"] == 2
    assert counts["SET hnsw.ef_search"] == 2 and counts["SET hnsw.iterative_scan"] == 2
    assert counts["TRANSACTION"] == 1
    assert [s["kind"] for s in guard.statements] == ["EXPLAIN", "EXPLAIN", "SHOW"]
    assert all(s["database"] == "raas" and s["target"] == "raas" for s in guard.statements)


def test_no_implicit_db_url():
    import ast

    tree = ast.parse((ROOT / "scripts/attrib_10x.py").read_text())
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def enclosing_function(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return None

    seen = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value.id if isinstance(node.func.value, ast.Name) else None
        name = (owner, node.func.attr)
        if name in (("db", "connect"), ("db", "migrate"), ("psycopg", "connect")):
            seen.append(name)
            has_url = bool(node.args) or any(k.arg in ("url", "conninfo") for k in node.keywords)
            assert has_url, f"line {node.lineno}: {owner}.{node.func.attr}() without an explicit URL"
            arg = node.args[0] if node.args else None
            assert not (isinstance(arg, ast.Constant) and arg.value is None), f"line {node.lineno}: URL None"
        if name == ("config", "database_url"):
            assert enclosing_function(node) == "url_for", f"line {node.lineno}: config.database_url() outside url_for"
    assert ("db", "connect") in seen and ("db", "migrate") in seen


def test_statement_log_flags_protected_target():
    admin = SpyConn("postgres")
    scratch = SpyConn("raas_q1_t_q1_new")
    guard = attrib.Guard(raw_connect=lambda url, autocommit, vector: admin if url.endswith("/postgres") else scratch)
    guard.admin().execute('CREATE DATABASE "raas_q1_t_q1_new" TEMPLATE "raas"')
    conn = guard.connect("raas_q1_t_q1_new")
    conn.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", (["a#0"],))
    conn.execute("VACUUM ANALYZE chunks")
    conn.execute("SET plan_cache_mode = force_custom_plan")
    log = guard.statements
    assert [(s["database"], s["target"], s["kind"]) for s in log] == [
        ("postgres", "raas_q1_t_q1_new", "CREATE"), ("raas_q1_t_q1_new", "raas_q1_t_q1_new", "DELETE"),
        ("raas_q1_t_q1_new", "raas_q1_t_q1_new", "VACUUM")]
    assert set(log[0]) == {"ts", "database", "target", "kind", "sql_head"}
    assert log[0]["sql_head"].startswith("CREATE DATABASE")
    assert attrib.statement_log_violations(log, guard.counts) == []
    bad = log + [{"ts": "t", "database": "raas", "target": "raas", "kind": "VACUUM", "sql_head": "VACUUM chunks"},
                 {"ts": "t", "database": "postgres", "target": "raas_10x", "kind": "DROP", "sql_head": "DROP ..."},
                 {"ts": "t", "database": "raas", "target": "raas", "kind": "MIGRATE", "sql_head": "apply 003"}]
    flagged = attrib.statement_log_violations(bad, {**guard.counts, "raas": {"SET work_mem": 1}})
    assert len(flagged) == 4 and "SET work_mem" in flagged[-1]
    assert attrib.statement_log_violations(log, {"raas": {"SET hnsw.ef_search": 3, "TRANSACTION": 9}}) == []


def test_template_wait_then_busy(tmp_path):
    fake = FakeClock()
    holder = (4242, "psql", "10.0.0.2", "someone", "2026-12-07 10:00:00+00", "idle")
    spy = SpyConn("postgres", rows={"pg_stat_activity": [holder]})
    ctx = quiet_ctx(tmp_path, fake)
    ev = attrib.Evidence(tmp_path / "ev.json", {})
    budget = loadgate.Budget()
    guard = spy_guard(spy, ev)
    record: dict = {}
    with pytest.raises(attrib.Stop) as stop:
        attrib.make_copy(ctx, guard, ev, budget, "raas_test_tpl", "raas_q1_t_q1_copy", record)
    assert stop.value.reason == "template_busy"
    wait = record["template_wait"]
    assert wait["result"] == "template_busy" and wait["polls"] == 7200 // 30 + 1
    assert fake.m == 7200 and budget.waited_s == 7200
    assert [h["pid"] for h in wait["holders"]] == [4242]
    assert set(wait["holders"][0]) >= {"pid", "application_name", "client_addr", "usename", "backend_start", "state"}
    assert not any("CREATE DATABASE" in s for s in spy.sql)
    assert not any(k in s for s in spy.sql for k in attrib.FORBIDDEN_CALLS)
    assert json.loads((tmp_path / "ev.json").read_text())  # saved before stopping

    # the holder leaves after three polls: the copy is made
    polls = {"n": 0}

    def rows_after(sql):
        if "pg_stat_activity" in sql:
            polls["n"] += 1
            spy2._rows = {"pg_stat_activity": [holder] if polls["n"] < 4 else []}
    spy2 = SpyConn("postgres", rows={"pg_stat_activity": [holder]}, on_execute=rows_after)
    record = {}
    out = attrib.make_copy(ctx, spy_guard(spy2, ev), ev, budget, "raas_test_tpl", "raas_q1_t_q1_copy", record)
    assert out["result"] == "created" and out["polls"] == 4 and out["waited_s"] == 90
    assert spy2.sql[-1] == 'CREATE DATABASE "raas_q1_t_q1_copy" TEMPLATE "raas_test_tpl"'
    assert not any(k in s for s in spy2.sql for k in attrib.FORBIDDEN_CALLS)


def test_build_timing_status(tmp_path):
    def build_spy(fake=None):
        def on_execute(sql):
            if fake is not None and sql.startswith("CREATE INDEX"):
                fake.jump(5)  # the host slept during the build: the window is invalid
        return SpyConn("raas_q1_t_q1_b", rows={"SHOW": [("2",)], "pg_relation_size": [(3 * 1048576,)]},
                       on_execute=on_execute)

    def run(spy, fake, gated, budget=None):
        ctx = quiet_ctx(tmp_path, fake)
        ev = attrib.Evidence(tmp_path / "ev.json", {"prereg_sha256": "p"})
        rec = attrib.build_index(ctx, spy_guard(spy, ev), ev, budget or loadgate.Budget(), "raas_q1_t_q1_b",
                                 scale="1x", setting="S2", m=32, efc=200, gated=gated)
        return rec, ev

    spy = build_spy()
    rec, ev = run(spy, FakeClock(), gated=True)
    assert rec["timing_status"] == "valid" and rec["seconds"] is not None and rec["workers"] == 2
    assert rec["index_mb"] == 3.0 and rec["method"] == "bulk" and (rec["m"], rec["ef_construction"]) == (32, 200)
    (w,) = ev.data["windows"]
    assert w["id"] == rec["window_ids"][0] and w["kind"] == "build" and w["limit_1m"] == 6.0 and w["valid"]
    assert w["prereg_sha256"] == "p" and w["load_samples"]
    assert "WITH (m = 32, ef_construction = 200)" in [s for s in spy.sql if s.startswith("CREATE INDEX")][0]
    assert spy.sql.index("DROP INDEX chunks_embedding") < next(
        i for i, s in enumerate(spy.sql) if s.startswith("CREATE INDEX"))

    fake = FakeClock()
    spy = build_spy(fake)
    rec, ev = run(spy, fake, gated=True)
    assert rec["timing_status"] == "unconfirmed" and rec["unconfirmed_reason"] == "attempts"
    assert rec["seconds"] is None and len(rec["window_ids"]) == 5
    assert [w["invalid_reason"] for w in ev.data["windows"]] == ["slept"] * 5
    assert sum(s.startswith("CREATE INDEX") for s in spy.sql) == 5

    spy = build_spy()
    budget = loadgate.Budget(budget_s=0)
    rec, ev = run(spy, FakeClock(), gated=True, budget=budget)
    assert (rec["timing_status"], rec["unconfirmed_reason"], rec["built_ungated_after"]) == (
        "unconfirmed", "gate_budget", "gate_budget")
    assert rec["seconds"] is None and rec["window_ids"] == [] and budget.unconfirmed_by_budget == [
        "build raas_q1_t_q1_b"]
    assert sum(s.startswith("CREATE INDEX") for s in spy.sql) == 1, "the index is still built for the cell"

    spy = build_spy()
    rec, ev = run(spy, FakeClock(), gated=False)
    assert rec["timing_status"] == "ungated" and rec["seconds"] is not None and rec["window_ids"] == []
    assert "windows" not in ev.data
    assert not (tmp_path / "locks" / loadgate.WINDOW_LOCK).exists()


def test_cleanup_drops_only_q1_scratch(tmp_path, db_url):
    prefix = "raas_q1_t_q1_cleanup_"
    keep = "rq1_t_q1_cleanup_keep"
    names = [prefix + "a", prefix + "b"]
    admin_url = attrib.db.with_database(db_url, "postgres")

    def existing():
        with psycopg.connect(admin_url, autocommit=True) as c:
            return {r[0] for r in c.execute("SELECT datname FROM pg_database WHERE datname = ANY(%s)",
                                            (names + [keep],)).fetchall()}
    with psycopg.connect(admin_url, autocommit=True) as c:
        for name in names + [keep]:
            c.execute(f'DROP DATABASE IF EXISTS "{name}"')
            c.execute(f'CREATE DATABASE "{name}"')
    try:
        ctx = attrib.Ctx(root=tmp_path, run_lock_path=tmp_path / "run.lock", scratch_prefix=prefix)
        assert attrib.main(["cleanup"], ctx) == 2
        assert existing() == set(names + [keep])
        assert attrib.main(["cleanup", "--yes"], ctx) == 0
        assert existing() == {keep}
    finally:
        with psycopg.connect(admin_url, autocommit=True) as c:
            for name in names + [keep]:
                c.execute(f'DROP DATABASE IF EXISTS "{name}"')


# --- AC-4, AC-13 to AC-17: cell runners and recording rules R1-R3 ------------------------------------
class CellEnv:
    def __init__(self, ctx, ev, fake, n):
        self.ctx, self.ev, self.fake, self.n = ctx, ev, fake, n
        self.guard = attrib.Guard(ev, raw_connect=ctx.raw_connect)

    def run(self, cell_id, scale="1x", budget=None):
        return attrib.run_cell(self.ctx, self.guard, self.ev, budget or loadgate.Budget(), cell_id, scale)

    def windows(self, cell_id):
        return [w for w in self.ev.data.get("windows", []) if w.get("cell") == cell_id]


@pytest.fixture
def cell_env(app_index, hash_query_embedder, tmp_path):
    import yaml

    from tests.eval_support import mini_questions

    qpath = tmp_path / "questions.yaml"
    qpath.write_text(yaml.safe_dump(mini_questions(), sort_keys=False))
    name = attrib.url_database(app_index.url)

    def make(fake=None, **kw):
        fake = fake or FakeClock()
        ctx = quiet_ctx(tmp_path, fake, databases={"1x": name, "10x": name},
                        sources={"1x": app_index.source, "10x": app_index.source}, questions_path=qpath, **kw)
        ev = attrib.Evidence(tmp_path / "ev.json", {"prereg_sha256": "p"})
        return CellEnv(ctx, ev, fake, len(mini_questions()))
    return make


def _counting_calls(monkeypatch):
    calls = []
    orig = attrib.Recorder.call

    def counting(self, *a, **k):
        calls.append(self.cell.id)
        return orig(self, *a, **k)
    monkeypatch.setattr(attrib.Recorder, "call", counting)
    return calls


def _plan_counts(monkeypatch, values):
    seq_ = list(values)
    monkeypatch.setattr(attrib, "generic_plan_counts", lambda conn: seq_.pop(0) if len(seq_) > 1 else seq_[0])


def test_protocol_counts(cell_env, monkeypatch):
    env = cell_env()
    n = env.n
    calls = _counting_calls(monkeypatch)
    timed = env.run("S0.hybrid")
    assert len(calls) == n + 5 * n, "a warm-up pass of n calls, then 5 timed passes"
    assert timed["metrics"]["n_calls"] == 5 * n and len(timed["calls"]["rows"]) == 5 * n
    assert timed["recall_from"] == "first_pass" and timed["latency_status"] == "valid"
    assert isinstance(timed["nondeterministic_questions"], int) and len(timed["questions"]) == n
    assert timed["recall_from_window_id"] == timed["window_ids"][0] == "w-1x-S0.hybrid-1"
    calls.clear()
    recall_only = env.run("S0.keyword")
    assert len(calls) == n and recall_only["metrics"]["n_calls"] == n
    assert (recall_only["recall_from"], recall_only["latency_status"]) == ("recall_only_pass", "not_timed")
    assert recall_only["nondeterministic_questions"] is None and recall_only["window_ids"] == []
    calls.clear()
    fallback = env.run("X.hybrid", budget=loadgate.Budget(budget_s=0))
    assert len(calls) == n and fallback["metrics"]["n_calls"] == n and fallback["recall_from"] == "fallback_pass"


def test_window_invalid_on_generic_plans(cell_env, monkeypatch):
    env = cell_env()
    _plan_counts(monkeypatch, [(1, 1), (0, 1), (0, 0)])
    entry = env.run("S0.hybrid")
    ws = env.windows("S0.hybrid")
    assert [(w["valid"], w["invalid_reason"]) for w in ws] == [(False, "generic_plans"), (False, "generic_plans"),
                                                                 (True, None)]
    assert [(w["generic_plans"], w["vector_generic_plans"]) for w in ws] == [(1, 1), (0, 1), (0, 0)]
    assert entry["latency_status"] == "valid" and entry["metrics"]["p95_ms"] is not None
    assert entry["recall_from_window_id"] == "w-1x-S0.hybrid-1", "recall comes from the first completed pass"
    assert all(w["relfilenode_start"] == w["relfilenode_end"] is not None for w in ws)

    env = cell_env()
    nodes = iter([1, 2] + [7] * 20)
    monkeypatch.setattr(attrib, "generic_plan_counts", lambda conn: (0, 0))
    monkeypatch.setattr(attrib, "relfilenode", lambda conn: next(nodes))
    env.run("S0.vector")
    assert [w["invalid_reason"] for w in env.windows("S0.vector")] == ["relfilenode_changed", None]


def test_resume_skips_done_cells(cell_env, monkeypatch):
    env = cell_env()
    env.run("S0.keyword")
    monkeypatch.setattr(attrib, "run_recall_only_cell", lambda *a, **k: pytest.fail("a finished cell was rerun"))
    assert env.run("S0.keyword")["recall_from"] == "recall_only_pass"

    orig = attrib.run_pass
    seen = {"n": 0}

    def crash(*a, **k):
        seen["n"] += 1
        if seen["n"] == 3:
            raise KeyboardInterrupt("interrupted mid-window")
        return orig(*a, **k)
    monkeypatch.setattr(attrib, "run_pass", crash)
    with pytest.raises(KeyboardInterrupt):
        env.run("S0.hybrid")
    on_disk = json.loads(env.ev.path.read_text())
    assert "1x/S0.hybrid" not in on_disk.get("cells", {}) and "1x/S0.hybrid" not in env.ev.data["cells"]
    assert env.windows("S0.hybrid") == [] and not (env.ctx.root / "locks" / loadgate.WINDOW_LOCK).exists()
    monkeypatch.setattr(attrib, "run_pass", orig)
    resumed = cell_env()
    resumed.ev = attrib.Evidence.load(env.ev.path)
    resumed.guard = attrib.Guard(resumed.ev)
    entry = resumed.run("S0.hybrid")
    assert entry["latency_status"] == "valid"
    assert [w["id"] for w in resumed.windows("S0.hybrid")] == ["w-1x-S0.hybrid-1"]
    assert "1x/S0.keyword" in resumed.ev.data["cells"]


def test_fallback_recall_pass(cell_env):
    env = cell_env()
    budget = loadgate.Budget(budget_s=0)
    entry = env.run("S0.hybrid", budget=budget)
    assert (entry["latency_status"], entry["unconfirmed_reason"], entry["recall_from"]) == (
        "unconfirmed", "gate_budget", "fallback_pass")
    assert entry["window_ids"] == [] and entry["recall_from_window_id"] is None
    (p,) = entry["passes"]
    assert p["kind"] == "fallback" and p["n_calls"] == env.n and p["embedded_texts"] == env.n
    assert (p["generic_plans"], p["vector_generic_plans"]) == (0, 0)
    pc = entry["plan_check"]
    assert pc["n_hnsw"] + pc["n_no_vector_index"] + pc["n_other"] == env.n
    assert entry["metrics"]["n_calls"] == env.n and entry["metrics"]["fully_recalled"] is not None
    assert entry["metrics"]["p95_ms"] is None and entry["stages"] is None and entry["other_bound_ok"] is None
    assert entry["nondeterministic_questions"] is None
    assert budget.unconfirmed_by_budget == ["1x/S0.hybrid"]
    r = entry["metrics"]["fully_recalled"]
    ref = {"metrics": {"fully_recalled": r - 2, "hard_fully_recalled": 0, "leak_rate": 0.0, "p95_ms": 100.0},
           "latency_status": "valid", "questions": []}
    cells = {"10x/S1-200.hybrid": entry, "1x/S1-200.hybrid": entry, "10x/S0.hybrid": ref, "10x/S0R.hybrid": ref,
             "1x/S0.hybrid": ref}
    b = attrib.bar(attrib.CellView(cells))["S1-200"]
    assert b["clauses"]["gain10"] == {"value": {"gain": 2, "spread10": 0}, "pass": True}
    assert b["clauses"]["no_drop1"]["pass"] is True and b["recall_from"]["10x"] == "fallback_pass"
    assert (b["result"], b["undecided"]) == ("undecided", ["p95"])


def test_unconfirmed_cell_records_no_stages(cell_env, monkeypatch):
    env = cell_env()
    _plan_counts(monkeypatch, [(1, 0)])
    entry = env.run("S0.hybrid")
    assert (entry["latency_status"], entry["unconfirmed_reason"]) == ("unconfirmed", "attempts")
    assert entry["stages"] is None and entry["other_bound_ok"] is None and entry["calls"] is None
    m = entry["metrics"]
    assert (m["p50_ms"], m["p95_ms"], m["p95_question_median_ms"]) == (None, None, None)
    assert entry["recall_from"] == "first_pass" and entry["recall_from_window_id"] == "w-1x-S0.hybrid-1"
    assert m["n_calls"] == 5 * env.n and isinstance(entry["nondeterministic_questions"], int)
    ws = env.windows("S0.hybrid")
    assert len(ws) == 5 and all(not w["valid"] and w["embedded_texts"] == 5 * env.n for w in ws)
    assert all("stages" not in w for w in ws)
    monkeypatch.undo()
    valid = cell_env().run("S0.vector")
    assert valid["latency_status"] == "valid" and set(valid["stages"]) == set(attrib.STAGES)
    assert isinstance(valid["other_bound_ok"], bool)


def test_embedded_texts_per_unit(cell_env):
    env = cell_env()
    n = env.n
    timed = env.run("S0.hybrid")
    assert [w["embedded_texts"] for w in env.windows("S0.hybrid")] == [5 * n], "warm-up not counted: 5n, not 6n"
    assert timed["embedded_texts"] == 5 * n
    vector = env.run("X.vector")
    keyword = env.run("S0.keyword")
    assert vector["embedded_texts"] == n and [p["embedded_texts"] for p in vector["passes"]] == [n]
    assert keyword["embedded_texts"] == 0 and [p["embedded_texts"] for p in keyword["passes"]] == [0]
    assert keyword["plan_check"] is None
    for p in vector["passes"] + keyword["passes"]:
        assert set(p) == {"pass_id", "kind", "started_at", "finished_at", "n_calls", "embedded_texts",
                          "generic_plans", "vector_generic_plans"}


def test_embedder_proxy_counts_texts_in_cells(cell_env, monkeypatch):
    env = cell_env()
    counts = []
    orig = attrib.EmbedderProxy.embed

    def spy(self, texts):
        counts.append(len(texts))
        return orig(self, texts)
    monkeypatch.setattr(attrib.EmbedderProxy, "embed", spy)
    timed = env.run("S1-200.hybrid")
    assert sum(counts) == 6 * env.n and timed["embedded_texts"] == 5 * env.n
    counts.clear()
    assert env.run("X.vector")["embedded_texts"] == env.n == sum(counts)


def test_cell_releases_window_lock_before_plan_check(cell_env, monkeypatch, lock_dir):
    env = cell_env()
    held = lambda: (lock_dir / loadgate.WINDOW_LOCK).exists()  # noqa: E731
    events_seen = []

    def wrap(name, expect_held):
        orig = getattr(attrib, name)

        def inner(*a, **k):
            events_seen.append((name, held()))
            assert held() is expect_held, f"{name} ran with q1-window {'free' if expect_held else 'held'}"
            return orig(*a, **k)
        monkeypatch.setattr(attrib, name, inner)
    wrap("plan_check", False)
    wrap("generic_plan_counts", False)
    wrap("run_pass", True)
    entry = env.run("S0.hybrid")
    assert entry["plan_check"] is not None and not held()
    assert [e for e in events_seen if e[0] == "run_pass"] == [("run_pass", True)] * 6
    assert ("plan_check", False) in events_seen and ("generic_plan_counts", False) in events_seen


def test_recall_only_waits_on_lane_lock(cell_env, lock_dir):
    import shutil

    other = make_lock(lock_dir, "q2-heavy", {"pid": os.getpid(), "id": "q2-build", "started_at": "t"})

    class OtherLaneFinishes(FakeClock):
        def sleep(self, s):
            super().sleep(s)
            if len(self.slept) == 3:
                shutil.rmtree(other)

    def connect(url, autocommit, vector):
        assert not other.exists(), "connected while q2-heavy was held"
        return attrib.db.connect(url, autocommit=autocommit, vector=vector)

    env = cell_env(OtherLaneFinishes(), raw_connect=connect)
    budget = loadgate.Budget()
    entry = env.run("S0.keyword", budget=budget)
    assert budget.waited_s == 3 * FAST.poll_s
    assert entry["lane_wait"]["waited_for"] == ["q2-heavy"] and entry["recall_from"] == "recall_only_pass"
    assert events(lock_dir) == [] and not (lock_dir / loadgate.WINDOW_LOCK).exists()


# --- AC-10, AC-12, AC-14: snapshot, near-duplicates and displacement ----------------------------------
def _db_npz(url, path, *, embedder=None, drop=0, shift=0.0):
    import numpy as np

    from indexer.run import recorded_embedder

    with attrib.db.connect(url) as c:
        rows = c.execute("SELECT DISTINCT ON (chunk_hash) chunk_hash, embedding FROM chunks ORDER BY chunk_hash").fetchall()
        name = recorded_embedder(c)
    rows = rows[drop:]
    np.savez_compressed(path, chunk_hash=np.array([h for h, _ in rows], dtype="U64"),
                        embedding=np.stack([attrib.as_vector(v) + shift for _, v in rows]),
                        embedder=np.array(embedder or name))
    return path


def test_snapshot_fields(app_index, tmp_path):
    name = attrib.url_database(app_index.url)
    npz = _db_npz(app_index.url, tmp_path / "e.npz")
    marker = tmp_path / "marker.json"
    ctx = attrib.Ctx(root=tmp_path, databases={"1x": name, "10x": name}, npz={"1x": npz, "10x": npz},
                     marker_path=marker)
    guard = attrib.Guard()
    with attrib.db.connect(app_index.url) as c:
        docs, chunks = (c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("documents", "chunks"))
    marker.write_text(json.dumps({"database": name, "documents": docs, "chunks": chunks}))
    snap = attrib.snapshot(ctx, guard)
    one = snap["databases"][name]
    assert set(one) == {"chunks_embedding_oid", "relfilenode", "indexdef", "reloptions", "mb", "documents", "chunks",
                        "embedding_cache"}
    assert "hnsw" in one["indexdef"] and "vector_cosine_ops" in one["indexdef"] and one["reloptions"] == "m=32,ef_construction=200"
    assert one["chunks"] == chunks and one["documents"] == docs and one["mb"] is not None
    assert snap["npz_sha256"]["1x"] == attrib.sha256_file(npz) and snap["marker_hit"] is True
    assert attrib.snapshot_equal(snap, attrib.snapshot(ctx, guard))
    marker.write_text(json.dumps({"database": name, "documents": docs + 1, "chunks": chunks}))
    assert attrib.snapshot(ctx, guard)["marker_hit"] is False
    assert guard.statements == [], "the snapshot only reads"


def _unit(dim, i, j=None, c=1.0):
    import numpy as np

    v = np.zeros(dim, dtype=np.float32)
    v[i] = c
    if j is not None:
        v[j] = (1 - c * c) ** 0.5
    return v


def _dup_fixture():
    rows = [
        ("A#0", "A", "hA0", _unit(64, 0)), ("A#1", "A", "hA1", _unit(64, 0, 1, 0.999)),  # same document: ignored
        ("A#2", "A", "hA0", _unit(64, 9)),  # same hash, same document: ignored
        ("B#0", "B", "hB", _unit(64, 2)), ("C#0", "C", "hC", _unit(64, 2, 3, 0.96)),  # cosine 0.96 across docs
        ("F#0", "F", "hF", _unit(64, 2, 4, 0.94)),  # 0.94 to B, 0.90 to C: not a near-duplicate
        ("D#0", "D", "h1", _unit(64, 5)), ("E#0", "E", "h1", _unit(64, 6)),  # same hash across documents
        ("P#0", "P", "hP", _unit(64, 7)), ("G#0", "G", "hG", _unit(64, 7, 8, 0.99)),  # P is planted
    ] + [(f"H{i:02d}#0", f"H{i:02d}", f"hH{i}", _unit(64, 10 + i)) for i in range(20)]
    ids, docs, hashes, vecs = (list(x) for x in zip(*rows))
    return ids, docs, hashes, vecs


def test_near_duplicate_sets():
    ids, docs, hashes, vecs = _dup_fixture()
    out = attrib.near_duplicate_sets(ids, docs, hashes, vecs, {"P"}, block=3, base_docs={"B", "C", "D"})
    assert sorted(out["excluded"]) == ["B#0", "C#0", "D#0", "E#0", "G#0"]
    assert "P#0" not in out["excluded"], "planted chunks are never excluded"
    c = out["counts"]
    assert (c["n_chunks"], c["n_hash_dup"], c["n_cos_dup"], c["n_near_dup"], c["n_planted_near_dup"]) == (30, 2, 4, 6, 1)
    assert c["n_excluded"] == 5 == c["n_control"] and c["n_excluded_by_origin"] == {"filler_1x": 3, "filler_new_10x": 2}
    assert (c["threshold"], c["control_seed"]) == (0.95, 7)
    whole = attrib.near_duplicate_sets(ids, docs, hashes, vecs, {"P"}, block=512)
    assert whole["excluded"] == out["excluded"] and whole["control"] == out["control"], "blocking changes nothing"


def test_control_set_disjoint():
    ids, docs, hashes, vecs = _dup_fixture()
    out = attrib.near_duplicate_sets(ids, docs, hashes, vecs, {"P"})
    near = {"B#0", "C#0", "D#0", "E#0", "G#0", "P#0"}
    assert len(out["control"]) == len(out["excluded"]) == 5 and len(set(out["control"])) == 5
    assert not set(out["control"]) & near and "P#0" not in out["control"]
    assert out["control"] == attrib.near_duplicate_sets(ids, docs, hashes, vecs, {"P"})["control"], "seed 7 fixed"
    with pytest.raises(ValueError):
        attrib.near_duplicate_sets(ids[:10], docs[:10], hashes[:10], vecs[:10], {"P"})


def test_npz_check_rejects_missing_hash(app_index, tmp_path):
    guard = attrib.Guard()
    name = attrib.url_database(app_index.url)
    with guard.connect(name) as conn:
        ok = attrib.npz_check(conn, _db_npz(app_index.url, tmp_path / "ok.npz"))
        assert ok["passed"] and ok["missing_hashes"] == 0 and ok["n_checked"] == 100 and ok["max_abs_diff"] <= 1e-6
        missing = attrib.npz_check(conn, _db_npz(app_index.url, tmp_path / "missing.npz", drop=1))
        assert not missing["passed"] and missing["missing_hashes"] >= 1 and "missing" in missing["reason"]
        other = attrib.npz_check(conn, _db_npz(app_index.url, tmp_path / "other.npz", embedder="minilm"))
        assert not other["passed"] and "embedder" in other["reason"]
        shifted = attrib.npz_check(conn, _db_npz(app_index.url, tmp_path / "shift.npz", shift=1e-3))
        assert not shifted["passed"] and shifted["max_abs_diff"] > 1e-6
        assert not attrib.npz_check(conn, tmp_path / "absent.npz")["passed"]


def test_npz_check_records_checkout_relative_path(app_index, tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    (checkout / ".cache").mkdir(parents=True)
    real = _db_npz(app_index.url, tmp_path / "export.npz")
    (checkout / ".cache" / "embeddings.npz").symlink_to(real)
    monkeypatch.setattr(attrib, "ROOT", checkout)
    with attrib.Guard().connect(attrib.url_database(app_index.url)) as conn:
        rec = attrib.npz_check(conn, checkout / ".cache" / "embeddings.npz")
    assert rec["passed"] and rec["path"] == ".cache/embeddings.npz", "relative, symlink not followed"
    assert attrib.display_path(real) == str(real), "a path outside the checkout is kept as given"
    assert attrib.display_path(attrib.Ctx().npz["1x"]) == ".cache/embeddings.npz"


def test_displacement_fields():
    import numpy as np

    v = {k: _unit(16, i) for i, k in enumerate(["q", "g1", "n1", "n2", "g2", "g3"])}
    near_g1 = _unit(16, 1, 0, 0.97)  # N1#0 is close to G1's best chunk
    questions = [{"id": "q1", "question": "Q one", "gold_docs": ["G1"], "tier": "hard", "category": "c"},
                 {"id": "q2", "question": "Q two", "gold_docs": ["G2"], "tier": "normal", "category": "c"},
                 {"id": "q3", "question": "Q three", "gold_docs": ["G3"], "tier": "normal", "category": "c"}]
    row = lambda ok, top8: {"answerable": True, "fully_recalled": ok, "top8": top8}  # noqa: E731
    rows = {"1x": {"q1": row(True, ["G1#0"]), "q2": row(True, ["G2#0"]), "q3": row(False, ["N2#0"])},
            "10x": {"q1": row(False, ["N1#0", "G9#0"]), "q2": row(False, ["N2#0"]), "q3": row(True, ["G3#0"])}}
    lists = {"1x": {"S0": {"q1": {"vector": ["G1#0"], "keyword": [], "fused": ["G1#0"]},
                           "q2": {"vector": ["G2#0"], "keyword": ["G2#0"], "fused": ["G2#0"]}},
                    "X": {"q1": {"vector": ["G1#0"]}, "q2": {"vector": ["G2#0"]}}},
             "10x": {"S0": {"q1": {"vector": ["N1#0"], "keyword": ["G1#0"], "fused": ["N1#0", "G1#0"]},
                            "q2": {"vector": ["N2#0"], "keyword": [], "fused": ["N2#0"]}},
                     "X": {"q1": {"vector": ["N1#0", "G1#0"]}, "q2": {"vector": ["N2#0"]}}}}
    chunks = {"G1#0": ("G1", v["g1"], "alpha beta gamma"), "G1#1": ("G1", _unit(16, 9), "zeta"),
              "N1#0": ("N1", near_g1, "alpha beta delta"), "G9#0": ("G9", _unit(16, 10), "x"),
              "N2#0": ("N2", v["n2"], "other words"), "G2#0": ("G2", v["g2"], "two"), "G3#0": ("G3", v["g3"], "3")}

    def doc_chunks(doc):
        return [(c, vec, text) for c, (d, vec, text) in chunks.items() if d == doc]

    def chunk_info(ids):
        return {c: chunks[c] for c in ids if c in chunks}

    def query_vec(text):
        return {"Q one": _unit(16, 1, 0, 0.6), "Q two": v["g2"], "Q three": v["g3"]}[text]

    questions[0]["gold_docs"] = ["G1", "G9"]  # G9 is gold and in the 10x top 8: not missing, not a displacer
    out = attrib.displacement(questions, rows, lists, doc_chunks, chunk_info, query_vec, base_docs={"G1", "N2"},
                              planted={"G1"})
    assert [e["id"] for e in out["lost"]] == ["q1", "q2"] and [e["id"] for e in out["gained"]] == ["q3"]
    (m,) = out["lost"][0]["missing"]
    assert m["gold_doc"] == "G1" and m["best_chunk"] == "G1#0"
    assert m["ranks"] == {"1x": {"hnsw_vector": 1, "exact_vector": 1, "keyword": None, "fused": 1},
                          "10x": {"hnsw_vector": None, "exact_vector": 2, "keyword": 1, "fused": 2}}
    (d,) = m["displacers"]
    assert d["chunk_id"] == "N1#0" and d["origin"] == "filler_new_10x" and d["planted"] is False
    assert d["cosine_to_gold"] == pytest.approx(0.97, abs=1e-3) and d["word_jaccard_to_gold"] == 0.5
    assert set(d["ranks"]["10x"]) == {"hnsw_vector", "exact_vector", "keyword", "fused"}
    assert out["lost"][0]["kind"] == "hnsw_miss" and out["lost"][1]["kind"] == "scale_competition"
    assert out["lost"][1]["missing"][0]["displacers"][0]["origin"] == "filler_1x"
    s = out["summary"]
    assert (s["n_lost"], s["n_gained"], s["lost_hnsw_misses"], s["lost_scale_competition"]) == (2, 1, 1, 1)
    assert s["displacers_by_origin"] == {"filler_1x": 1, "filler_new_10x": 1} and s["displacers_cosine_above_0_95"] == 1
    assert np.isfinite(m["best_chunk_query_cosine"])


# --- AC-5, AC-7, AC-11, AC-13, AC-16: measuring subcommands -------------------------------------------
class StubbedRun:
    """Every step and runner of the measuring subcommands replaced by a recorder of (what, scale, id)."""

    def __init__(self, monkeypatch, tmp_path, reproduce=None, s0_recalled=None):
        self.order: list[tuple] = []
        self.ctx = quiet_ctx(tmp_path, reproduce=reproduce or {"1x": 46, "10x": 38})
        self.ev = attrib.Evidence(tmp_path / "ev.json", {"preregistration": {}, "prereg_sha256": "p"})
        self.ev.save()
        s0 = s0_recalled or dict(self.ctx.reproduce)
        sets = {s: {"excluded": [f"{s}-d"], "control": [f"{s}-c"]} for s in attrib.SCALES}

        def runner(kind):
            def run(ctx, guard, ev, budget, cell, scale, *, s3_df=None):
                self.order.append((kind, scale, cell.id, s3_df is not None))
                r = s0[scale] if cell.id == "S0.hybrid" else 1
                return {"metrics": {"fully_recalled": r}, "latency_status": "valid" if kind == "timed" else "not_timed",
                        "recall_from": "first_pass" if kind == "timed" else "recall_only_pass"}
            return run

        monkeypatch.setattr(attrib, "run_timed_cell", runner("timed"))
        monkeypatch.setattr(attrib, "run_recall_only_cell", runner("recall_only"))
        monkeypatch.setattr(attrib, "snapshot", lambda ctx, guard: self.order.append(("snapshot",)) or {"x": 1})
        monkeypatch.setattr(attrib, "npz_step", lambda ctx, guard, ev: self.order.append(("npz_check",)))
        monkeypatch.setattr(attrib, "provenance", lambda ctx, guard: {})
        monkeypatch.setattr(attrib, "reference", lambda ctx: {})
        monkeypatch.setattr(attrib, "explain_step", lambda ctx, guard, ev, budget, scale: self.order.append(
            ("explain", scale)))
        monkeypatch.setattr(attrib, "calibrate", lambda ctx, guard, ev, budget: self.order.append(
            ("calibrate",)) or {"window_id": "w", "own_load_1m": 1.0, "allowance_query": 1.5,
                                "exceeds_allowance": False, "foreign_cpu_mean": 0.0})

        def copy_and_build(ctx, guard, ev, budget, copy, scale, *, delete=None):
            self.order.append(("build", scale, copy, delete))
            ev.data.setdefault("builds", {})[attrib.scratch_name(ctx, copy, scale)] = {"timing_status": "valid"}
        monkeypatch.setattr(attrib, "copy_and_build", copy_and_build)
        monkeypatch.setattr(attrib, "s3_frequencies", lambda ctx, guard, ev, budget, name: self.order.append(
            ("ts_stat", name)) or ({}, 1))
        monkeypatch.setattr(attrib, "near_duplicate_step", lambda ctx, guard, ev, budget, scale: self.order.append(
            ("near_duplicates", scale)))
        monkeypatch.setattr(attrib, "load_sets", lambda ctx, scale: sets[scale])
        monkeypatch.setattr(attrib, "displacement_step", lambda ctx, guard, ev: self.order.append(("displacement",)))
        monkeypatch.setattr(attrib, "refusal", lambda ctx: None)
        monkeypatch.setattr(attrib.Guard, "connect", lambda *a, **k: pytest.fail("a stubbed run opened a connection"))

    def run(self, cmd) -> int:
        self.order.clear()
        rc = attrib.main([cmd], self.ctx)
        self.ev = attrib.Evidence.load(self.ev.path)
        return rc

    def cells(self):
        return [(o[1], o[2]) for o in self.order if o[0] in ("timed", "recall_only")]


def _per_scale(*groups):
    return [(s, c) for group in groups for s in attrib.SCALES for c in group]


def test_subcommand_cell_sets(monkeypatch, tmp_path):
    run = StubbedRun(monkeypatch, tmp_path)
    prereg_cells = attrib.preregistration(run.ctx)["cells"]
    assert run.run("calibrate") == 0 and run.order == [("calibrate",)]
    assert run.ev.data["calibration"]["window_id"] == "w" and run.ev.data["runs"][-1]["cmd"] == "calibrate"

    assert run.run("step1") == 0
    s1 = [(s, c) for s in attrib.SCALES for c in attrib.STEP1_TIMED + attrib.STEP1_RECALL]
    assert run.cells() == s1
    assert run.order[:2] == [("snapshot",), ("npz_check",)], "snapshot and npz_check come before any window"
    assert run.order[-2:] == [("explain", "1x"), ("explain", "10x")]
    assert run.ev.data["reproduce"] == {s: {"expected": run.ctx.reproduce[s], "observed": run.ctx.reproduce[s],
                                            "passed": True} for s in attrib.SCALES}

    with pytest.raises(RuntimeError, match="run `build` first"):
        run.run("grid")
    assert run.run("build") == 0
    assert run.order == [("build", s, c, None) for s in attrib.SCALES for c in ("s0r", "s2")]
    assert run.run("grid") == 0
    assert [o for o in run.order if o[0] == "ts_stat"] == [
        ("ts_stat", "raas"), ("ts_stat", "raas_q1_s2_1x"), ("ts_stat", "raas_10x"), ("ts_stat", "raas_q1_s2_10x")]
    assert run.cells() == [(s, c) for s in attrib.SCALES for c in attrib.GRID_TIMED + attrib.GRID_RECALL]
    assert all(o[3] == (attrib.parse_cell(o[2]).spec["keyword"] == "bounded") for o in run.order
               if o[0] in ("timed", "recall_only")), "only S3, S4 and X3 get the lexeme frequencies"

    assert run.run("step2") == 0
    assert run.cells() == _per_scale(attrib.STEP2_ACLOFF) + _per_scale(attrib.STEP2_TIMED) + _per_scale(
        attrib.STEP2_RECALL)
    steps = [o[:2] if o[0] != "build" else o for o in run.order if o[0] not in ("timed", "recall_only")]
    assert steps == [("near_duplicates", "1x"), ("near_duplicates", "10x"),
                     ("build", "1x", "dedup", ["1x-d"]), ("build", "1x", "ctrl", ["1x-c"]),
                     ("build", "10x", "dedup", ["10x-d"]), ("build", "10x", "ctrl", ["10x-c"]), ("displacement",)]
    first_timed = run.order.index(next(o for o in run.order if o[0] == "timed"))
    assert all(run.order.index(o) < first_timed for o in run.order if o[0] == "build"), "copies before PF/D/C"

    cells = run.ev.data["cells"]
    assert sorted(cells) == sorted(attrib.cell_key(s, c) for s in attrib.SCALES for c in attrib.ALL_CELLS)
    for key in cells:
        cid = key.split("/", 1)[1]
        assert prereg_cells[cid]["kind"] == ("timed" if attrib.parse_cell(cid).timed else "recall_only")
    for cmd in ("step1", "grid", "step2"):
        assert run.run(cmd) == 0 and run.cells() == [], f"a rerun of {cmd} skips every finished cell"
    assert [r["cmd"] for r in run.ev.data["runs"]] == ["calibrate", "step1", "grid", "build", "grid", "step2",
                                                       "step1", "grid", "step2"]


def test_reproduce_mismatch_stops(monkeypatch, tmp_path, capsys):
    run = StubbedRun(monkeypatch, tmp_path, s0_recalled={"1x": 46, "10x": 37})
    assert run.run("step1") == 3
    assert "reproduce_mismatch" in capsys.readouterr().err
    assert run.cells() == [("1x", c) for c in attrib.STEP1_TIMED + attrib.STEP1_RECALL] + [("10x", "S0.hybrid")]
    assert run.ev.data["reproduce"]["10x"] == {"expected": 38, "observed": 37, "passed": False}
    assert ("explain", "1x") not in run.order, "nothing more is measured after the stop"
    run = StubbedRun(monkeypatch, tmp_path / "b", s0_recalled={"1x": 45, "10x": 38})
    assert run.run("step1") == 3 and run.cells() == [("1x", "S0.hybrid")]


def test_npz_mismatch_stops_before_any_window(monkeypatch, tmp_path, app_index):
    name = attrib.url_database(app_index.url)
    good = _db_npz(app_index.url, tmp_path / "ok.npz")
    bad = _db_npz(app_index.url, tmp_path / "bad.npz", drop=1)
    ctx = quiet_ctx(tmp_path, databases={"1x": name, "10x": name}, npz={"1x": good, "10x": bad})
    ev = attrib.Evidence(tmp_path / "ev.json", {})
    with pytest.raises(attrib.Stop) as exc:
        attrib.npz_step(ctx, attrib.Guard(ev), ev)
    assert exc.value.reason == "npz_mismatch"
    assert ev.data["npz_check"]["1x"]["passed"] and not ev.data["npz_check"]["10x"]["passed"]
    assert "windows" not in ev.data


EXPLAIN_JSON = [{
    "Plan": {"Node Type": "Limit", "Actual Rows": 40, "Actual Loops": 1, "Shared Hit Blocks": 120,
             "Shared Read Blocks": 7, "Plans": [
                 {"Node Type": "Index Scan", "Index Name": "chunks_embedding", "Actual Rows": 40, "Actual Loops": 1,
                  "Rows Removed by Filter": 310}]},
    "Planning Time": 0.4, "Execution Time": 12.5, "JIT": {"Functions": 3, "Timing": {"Total": 1.9}}}]


def test_explain_fields():
    s = attrib.explain_summary(EXPLAIN_JSON)
    assert (s["planning_ms"], s["execution_ms"], s["jit_ms"], s["jit_functions"]) == (0.4, 12.5, 1.9, 3)
    assert s["node_types"] == ["Limit", "Index Scan"] and s["index_names"] == ["chunks_embedding"]
    assert s["rows_removed_by_filter"] == 310 and (s["shared_hit_blocks"], s["shared_read_blocks"]) == (120, 7)
    assert s["actual_rows"][1] == {"node": "Index Scan", "index": "chunks_embedding", "actual_rows": 40, "loops": 1}
    assert attrib.explain_summary(json.dumps(EXPLAIN_JSON)) == s
    no_jit = attrib.explain_summary([{"Plan": {"Node Type": "Seq Scan"}, "Execution Time": 1.0}])
    assert no_jit["jit_ms"] is None and no_jit["rows_removed_by_filter"] == 0
    cols = attrib.CALL_COLUMNS
    vi = cols.index("vector_sql")
    rows = []
    for q, ms in enumerate([5, 50, 9, 30, 30]):
        for rep in range(5):
            r = [q, 100.0] + [0.0] * len(attrib.STAGES)
            r[vi] = ms + (rep if q == 0 else 0)
            rows.append(r)
    slow = attrib.slowest_questions({"calls": {"columns": cols, "rows": rows}}, "vector_sql", n=3)
    assert slow == [(1, 50.0), (3, 30.0), (4, 30.0)], "median per question, largest first, ties by index"


def test_explain_window_on_mini_index(cell_env):
    env = cell_env()
    env.run("S0.hybrid")
    budget = loadgate.Budget()
    logged = len(env.guard.statements)
    rec = attrib.explain_step(env.ctx, env.guard, env.ev, budget, "1x")
    n = min(attrib.EXPLAIN_N, env.n)
    assert rec["status"] == "valid" and rec["window_id"] == "w-1x-explain-1" and len(rec["vector"]) == n
    assert len(rec["keyword"]) == n
    v = rec["vector"][0]
    assert {"q", "id", "median_vector_sql_ms", "planning_ms", "execution_ms", "node_types", "index_names",
            "rows_removed_by_filter", "shared_hit_blocks", "shared_read_blocks", "jit_ms", "actual_rows"} <= set(v)
    assert v["node_types"] and v["execution_ms"] > 0 and v["actual_rows"][0]["actual_rows"] is not None
    k = next(r for r in rec["keyword"] if "skipped" not in r)
    assert k["lexeme_count"] >= 1 and k["tsquery_rows_before_acl"] >= 0 and "median_keyword_sql_ms" in k
    (w,) = [w for w in env.ev.data["windows"] if w["kind"] == "explain"]
    assert w["valid"] and w["explain"] == "S0.hybrid" and (w["generic_plans"], w["vector_generic_plans"]) == (0, 0)
    new = env.guard.statements[logged:]
    assert {s["kind"] for s in new} == {"EXPLAIN"} and len(new) == 2 * n - sum(
        1 for r in rec["keyword"] if "skipped" in r)
    assert attrib.explain_step(env.ctx, env.guard, env.ev, budget, "1x") is rec, "a finished scale is skipped"
    env.ev.data["cells"]["10x/S0.hybrid"] = {"latency_status": "unconfirmed", "calls": None}
    assert attrib.explain_step(env.ctx, env.guard, env.ev, budget, "10x")["status"] == "unconfirmed"


def test_exclusive_pattern_wait_recorded(cell_env):
    def busy_once():
        state = {"n": 0}

        def busy():
            state["n"] += 1
            return ["latency_recheck"] if state["n"] == 1 else []
        return busy

    env = cell_env()
    env.ctx.busy = busy_once()
    budget = loadgate.Budget()
    env.run("S0.vector", budget=budget)
    (w,) = env.windows("S0.vector")
    assert w["gate"]["waited_for"] == ["latency_recheck"] and w["valid"]
    assert budget.waited_s == FAST.poll_s
    env.ctx.busy = busy_once()
    entry = env.run("S0.keyword", budget=budget)
    assert entry["lane_wait"]["waited_for"] == ["latency_recheck"] and budget.waited_s == 2 * FAST.poll_s


def _lane_env(app_index, tmp_path, lock_dir, frees_after=2):
    import shutil

    other = make_lock(lock_dir, "q7-heavy", {"pid": os.getpid(), "id": "q7-sweep", "started_at": "t"})

    class OtherLaneFinishes(FakeClock):
        def sleep(self, s):
            super().sleep(s)
            if len(self.slept) == frees_after:
                shutil.rmtree(other, ignore_errors=True)

    def connect(url, autocommit, vector):
        assert not other.exists(), "connected while q7-heavy was held"
        return attrib.db.connect(url, autocommit=autocommit, vector=vector)

    name = attrib.url_database(app_index.url)
    npz = _db_npz(app_index.url, tmp_path / "e.npz")
    ctx = quiet_ctx(tmp_path, OtherLaneFinishes(), databases={"1x": name, "10x": name},
                    sources={"1x": app_index.source, "10x": app_index.source}, npz={"1x": npz, "10x": npz},
                    raw_connect=connect)
    ev = attrib.Evidence(tmp_path / "ev.json", {})
    return ctx, ev, attrib.Guard(ev, raw_connect=connect)


@pytest.mark.parametrize("step", ["ts_stat", "cosine_pass"])
def test_ungated_steps_wait_on_lane_lock(app_index, tmp_path, lock_dir, step):
    ctx, ev, guard = _lane_env(app_index, tmp_path, lock_dir)
    budget = loadgate.Budget()
    name = ctx.databases["1x"]
    if step == "ts_stat":
        df, n = attrib.s3_frequencies(ctx, guard, ev, budget, name)
        rec = ev.data["s3_df"][name]
        assert df and n == rec["n_chunks"] and rec["n_lexemes"] == len(df)
        assert attrib.s3_frequencies(ctx, guard, ev, budget, name) == (df, n), "resumed from the saved table"
    else:
        rec = attrib.near_duplicate_step(ctx, guard, ev, budget, "1x")
        assert rec["npz_check"]["passed"] and rec["n_control"] == rec["n_excluded"]
        assert attrib.load_sets(ctx, "1x") is not None
    assert rec["lane_wait"]["waited_for"] == ["q7-heavy"] and budget.waited_s == 2 * FAST.poll_s
    assert events(lock_dir) == [] and not (lock_dir / loadgate.WINDOW_LOCK).exists()
    assert guard.statements == [], "both steps only read"

    (tmp_path / "spent").mkdir()
    ctx, ev, guard = _lane_env(app_index, tmp_path / "spent", lock_dir, frees_after=99)
    fn = {"ts_stat": lambda: attrib.s3_frequencies(ctx, guard, ev, loadgate.Budget(budget_s=0), name),
          "cosine_pass": lambda: attrib.near_duplicate_step(ctx, guard, ev, loadgate.Budget(budget_s=0), "1x")}[step]
    with pytest.raises(attrib.Stop) as exc:
        fn()
    assert exc.value.reason == "lane_lock_after_budget"


# --- AC-18 to AC-20: attribution, bar, decision, answer -----------------------------------------------
def synth_cells(R: dict, *, p95=None, hard=None, leak=None, tails=None, shares=None, unconfirmed=(), recalled=None):
    """Cells keyed "<scale>/<cell>" from {(scale, cell): fully_recalled}; timed cells are valid when given a p95."""
    cells = {}
    for (scale, cid), r in R.items():
        timed = attrib.parse_cell(cid).timed
        p = (p95 or {}).get((scale, cid))
        status = ("unconfirmed" if (scale, cid) in unconfirmed or p is None else "valid") if timed else "not_timed"
        e = {"metrics": {"fully_recalled": r, "gold_recall_at_8": r / 74, "hard_fully_recalled": (hard or {}).get(
            (scale, cid), 10), "leak_rate": (leak or {}).get((scale, cid), 0.0),
            "p95_ms": p if status == "valid" else None},
             "latency_status": status, "stages": None, "recall_from": "first_pass" if timed else "recall_only_pass",
             "questions": [{"id": q, "fully_recalled": True} for q in (recalled or {}).get((scale, cid), [])]}
        if status == "valid" and tails and scale in tails and cid == "S0.hybrid":
            e["stages"] = {s: {"tail_mean_ms": tails[scale].get(s, 0.0),
                               "tail_share": (shares or {}).get(scale, {}).get(s, 0.0)} for s in attrib.STAGES}
        cells[attrib.cell_key(scale, cid)] = e
    return cells


ATTR_R = {
    ("1x", "S0.hybrid"): 46, ("1x", "X.hybrid"): 52, ("1x", "S0.vector"): 40, ("1x", "X.vector"): 45,
    ("1x", "PF.hybrid"): 47, ("1x", "S0.hybrid.acloff"): 48, ("1x", "X.hybrid.acloff"): 53,
    ("1x", "D.X.hybrid"): 53, ("1x", "C.X.hybrid"): 52, ("1x", "D.hybrid"): 46, ("1x", "C.hybrid"): 46,
    ("1x", "S1-200.hybrid"): 47, ("1x", "S1-400.hybrid"): 48, ("1x", "S2.hybrid"): 47,
    ("10x", "S0.hybrid"): 38, ("10x", "X.hybrid"): 47, ("10x", "S0.vector"): 30, ("10x", "X.vector"): 40,
    ("10x", "PF.hybrid"): 41, ("10x", "S0.hybrid.acloff"): 42, ("10x", "X.hybrid.acloff"): 48,
    ("10x", "D.X.hybrid"): 49, ("10x", "C.X.hybrid"): 47, ("10x", "D.hybrid"): 40, ("10x", "C.hybrid"): 39,
    ("10x", "S1-200.hybrid"): 41, ("10x", "S1-400.hybrid"): 42, ("10x", "S2.hybrid"): 40,
}
TAILS = {"1x": {"vector_sql": 30, "keyword_sql": 20, "embed": 10, "principals": 2, "hydrate": 3, "recheck": 5, "other": 1},
         "10x": {"vector_sql": 130, "keyword_sql": 160, "embed": 11, "principals": 2, "hydrate": 4, "recheck": 6,
                 "other": 1}}


def test_attribution_recall_rows():
    obs, rows = attrib.attribution_recall(attrib.CellView(synth_cells(ATTR_R)))
    assert obs == {"dR": 8}
    by = {r["candidate"]: r for r in rows}
    assert list(by) == ["hnsw_settings", "keyword_ranker", "acl_filter", "near_duplicates", "unexplained"]
    assert by["hnsw_settings"]["recall_effect"] == {"1x": 6, "10x": 9, "contribution": 3}
    assert by["hnsw_settings"]["also"]["S1-400"] == {"1x": 2, "10x": 4, "contribution": 2}
    assert by["keyword_ranker"]["recall_effect"] == {"1x": -6, "10x": -8, "contribution": -2}
    assert by["keyword_ranker"]["also"]["X.vector vs X.hybrid"] == {"1x": -7, "10x": -7, "contribution": 0}
    acl = by["acl_filter"]
    assert (acl["ablation"], acl["recall_effect"]) == ("PF.hybrid", {"1x": 1, "10x": 3, "contribution": 2})
    assert acl["also"]["hnsw_acl_interaction"] == {"1x": 1, "10x": 3, "contribution": 2}
    assert acl["also"]["no_filter_counterfactual"] == {"1x": 2, "10x": 4, "contribution": 2}
    nd = by["near_duplicates"]
    assert (nd["ablation"], nd["reference"], nd["recall_effect"]) == ("D.X.hybrid", "C.X.hybrid",
                                                                      {"1x": 1, "10x": 2, "contribution": 1})
    assert nd["also"]["D vs C"] == {"1x": 0, "10x": 1, "contribution": 1}
    assert by["unexplained"]["recall_effect"]["contribution"] == 8 - (3 - 2 + 2 + 1)
    partial = dict(ATTR_R)
    del partial[("10x", "D.X.hybrid")]
    _, rows = attrib.attribution_recall(attrib.CellView(synth_cells(partial)))
    assert rows[-1]["recall_effect"]["contribution"] is None, "no unexplained figure with a missing row"


def test_attribution_p95_stage_rows():
    p95 = {("1x", "S0.hybrid"): 100.0, ("10x", "S0.hybrid"): 200.0}
    v = attrib.CellView(synth_cells(ATTR_R, p95=p95, tails=TAILS))
    obs, rows = attrib.attribution_p95(v)
    assert obs == {"dP": 100.0}
    by = {r["stage"]: r for r in rows}
    assert list(by) == ["vector_sql", "keyword_sql", "query_embedding", "principals", "hydrate", "recheck", "other",
                        "unexplained"]
    assert (by["keyword_sql"]["tail_mean_1x"], by["keyword_sql"]["tail_mean_10x"], by["keyword_sql"]["contribution"]) == (
        20, 160, 140)
    assert by["query_embedding"]["source_stage"] == "embed" and by["vector_sql"]["contribution"] == 100
    assert by["unexplained"]["contribution"] == 100 - (100 + 140 + 1 + 0 + 1 + 1 + 0) < 0, "negative, reported as is"
    v = attrib.CellView(synth_cells(ATTR_R, p95={("1x", "S0.hybrid"): 100.0}, tails=TAILS))
    obs, rows = attrib.attribution_p95(v)
    assert obs["dP"] == "unconfirmed" and all(r["contribution"] == "unconfirmed" for r in rows)
    assert all(r["status"] == "unconfirmed" for r in rows[:-1])


def test_counterfactuals_not_summed():
    p95 = {("1x", "S0.hybrid"): 100.0, ("10x", "S0.hybrid"): 200.0, ("1x", "X.hybrid"): 900.0,
           ("10x", "X.hybrid"): 5000.0, ("1x", "C.hybrid"): 100.0, ("10x", "C.hybrid"): 210.0,
           ("1x", "D.hybrid"): 95.0, ("10x", "D.hybrid"): 190.0, ("1x", "S0.vector"): 80.0}
    with_cf = attrib.attribution(attrib.CellView(synth_cells(ATTR_R, p95=p95, tails=TAILS)))
    without = attrib.attribution(attrib.CellView(synth_cells(
        ATTR_R, p95={k: v for k, v in p95.items() if k[1] == "S0.hybrid"}, tails=TAILS)))
    assert with_cf["p95"] == without["p95"] and with_cf["recall"] == without["recall"]
    cf = with_cf["p95_counterfactuals"]
    assert set(cf) == set(attrib.COUNTERFACTUALS)
    assert cf["X.hybrid"] == {"1x": 800.0, "10x": 4800.0, "reference": "S0.hybrid"}
    assert cf["D.hybrid"] == {"1x": -5.0, "10x": -20.0, "reference": "C.hybrid"}
    assert cf["S0.vector"]["1x"] == -20.0 and cf["S0.vector"]["10x"] == "unconfirmed"
    assert any("never summed" in n for n in with_cf["notes"])


BAR_R = {("1x", "S0.hybrid"): 46, ("10x", "S0.hybrid"): 38, ("10x", "S0R.hybrid"): 37, ("1x", "S0R.hybrid"): 45,
         ("1x", "S1-200.hybrid"): 46, ("10x", "S1-200.hybrid"): 41}
BAR_P95 = {("1x", "S0.hybrid"): 100.0, ("10x", "S0.hybrid"): 300.0, ("1x", "S1-200.hybrid"): 105.0,
           ("10x", "S1-200.hybrid"): 320.0}


@pytest.mark.parametrize("change, result, failing", [
    ({}, "pass", []),
    ({"R": {("10x", "S1-200.hybrid"): 39}}, "fail", ["gain10"]),
    ({"R": {("10x", "S0R.hybrid"): 35}}, "fail", ["gain10"]),  # gain 3 is not above spread10 3
    ({"R": {("10x", "S1-200.hybrid"): 39, ("10x", "S0R.hybrid"): 38}}, "fail", ["gain10"]),  # above 0 but < 2
    ({"R": {("10x", "S1-200.hybrid"): 40, ("10x", "S0R.hybrid"): 38}}, "pass", []),  # 2 over spread 0
    ({"R": {("1x", "S1-200.hybrid"): 44}}, "fail", ["no_drop1"]),
    ({"hard": {("10x", "S1-200.hybrid"): 9}}, "fail", ["hard"]),
    ({"p95": {("10x", "S1-200.hybrid"): 331.0}}, "fail", ["p95"]),
    ({"leak": {("1x", "S1-200.hybrid"): 0.01}}, "fail", ["leaks"]),
    ({"unconfirmed": [("10x", "S1-200.hybrid")]}, "undecided", []),
    ({"unconfirmed": [("1x", "S0.hybrid")]}, "undecided", []),
    ({"unconfirmed": [("10x", "S1-200.hybrid")], "R": {("1x", "S1-200.hybrid"): 40}}, "fail", ["no_drop1"]),
])
def test_bar_clauses(change, result, failing):
    R = {**BAR_R, **change.get("R", {})}
    p95 = {**BAR_P95, **change.get("p95", {})}
    cells = synth_cells(R, p95=p95, hard=change.get("hard"), leak=change.get("leak"),
                        unconfirmed=tuple(change.get("unconfirmed", ())))
    out = attrib.bar(attrib.CellView(cells))
    assert out["spreads"]["spread1"] == 1 and out["spreads"]["spread1_source"] == attrib.SPREAD1_SOURCE
    b = out["S1-200"]
    assert (b["result"], b["failing"]) == (result, failing)
    assert set(b["clauses"]) == {"gain10", "no_drop1", "hard", "p95", "leaks"}
    if result == "undecided":
        assert b["undecided"] == ["p95"] and b["clauses"]["p95"]["pass"] is None
    assert set(out) == {"S1-200", "S1-400", "S2", "S3", "S4", "spreads"}
    assert out["S2"]["result"] == "undecided", "missing cells never pass"


def test_spreads_gross_flips():
    recalled = {("10x", "S0.hybrid"): ["a", "b", "c"], ("10x", "S0R.hybrid"): ["a", "d"],
                ("1x", "S0.hybrid"): ["a"], ("1x", "S0R.hybrid"): ["a"]}
    R = {k: len(v) for k, v in recalled.items()}
    sp = attrib.spreads(attrib.CellView(synth_cells(R, recalled=recalled)))
    assert (sp["spread10"], sp["gross_flips_10x"], sp["s0_vs_s0r_1x"], sp["gross_flips_1x"]) == (1, 3, 0, 0)


def _bar_out(**results):
    out = {c: {"result": "fail", "clauses": {"gain10": {"value": {"gain": 0}}}} for c in
           attrib.SHIP_CANDIDATES + attrib.REPORT_CANDIDATES}
    for c, (res, gain) in results.items():
        out[c.replace("_", "-")] = {"result": res, "clauses": {"gain10": {"value": {"gain": gain}}}}
    return out


def test_decision_rule():
    assert attrib.decide(_bar_out(S1_200=("pass", 3), S1_400=("pass", 4), S2=("pass", 9)))["shipped"] == "S1-400"
    assert attrib.decide(_bar_out(S1_200=("pass", 3), S1_400=("pass", 3)))["shipped"] == "S1-200"
    assert attrib.decide(_bar_out(S2=("pass", 5)))["shipped"] == "S2"
    assert attrib.decide(_bar_out(S1_400=("undecided", 5), S2=("fail", 5)))["shipped"] == "none"
    only_s3 = attrib.decide(_bar_out(S3=("pass", 6)))
    assert only_s3["shipped"] == "none"
    assert only_s3["reason"] == ("no ship candidate passes the bar; report-only settings that pass (S3) are "
                                 "reported as a next step")


def test_drives_p95_rule():
    assert attrib.drives_p95(0.25, 0.0, 100.0) is True
    assert attrib.drives_p95(0.2, 25.0, 100.0) is True
    assert attrib.drives_p95(0.2, 24.9, 100.0) is False
    assert attrib.drives_p95("unconfirmed", None, "unconfirmed") is None
    p95 = {("1x", "S0.hybrid"): 100.0, ("10x", "S0.hybrid"): 200.0}
    shares = {"1x": {"embed": 0.1, "recheck": 0.05}, "10x": {"embed": 0.3, "recheck": 0.01}}
    ev = {"cells": synth_cells(ATTR_R, p95=p95, tails=TAILS, shares=shares)}
    a = attrib.analyse(ev)["answer"]
    assert a["embedding_drives_p95"] is True and a["recheck_drives_p95"] is False
    assert a["embedding_tail_share"] == {"1x": 0.1, "10x": 0.3}
    assert a["p95_primary"].startswith("keyword_sql") and a["recall_primary"] in ("hnsw_settings", "no single candidate")
    for key in ("recall_change", "p95_change", "recall_primary", "p95_primary", "attribution_table", "settings_at_10x",
                "settings_at_1x", "valid_qualifying_10x", "recall_meanings", "embedding_tail_share",
                "recheck_tail_share", "embedding_drives_p95", "recheck_drives_p95", "bar_results", "shipped",
                "tuning_set_disclosure", "s3_history", "latency_reference_note"):
        assert key in a, key
    assert [r["row"] for r in a["attribution_table"]] == ["hnsw_settings", "keyword_ranker", "acl_filter",
                                                          "near_duplicates", "query_embedding", "recheck", "unexplained"]
    assert a["valid_qualifying_10x"]["count"] == 1 and a["valid_qualifying_10x"]["shortfall"]


def test_second_instance_refused(tmp_path, monkeypatch, capsys):
    no_connect(monkeypatch)
    h = HarnessRepo(tmp_path)
    h.prereg_and_tag()
    monkeypatch.setattr(attrib, "refusal", lambda ctx: None)
    fd = os.open(h.ctx.run_lock_path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert attrib.main(["calibrate"], h.ctx) == 2
        assert "already_running" in capsys.readouterr().err
    finally:
        os.close(fd)


# --- AC-2, AC-6 to AC-8, AC-14, AC-21, AC-24: report --post-ship and verify ---------------------------
class PostShip:
    """Evidence with a shipped setting and its cells, plus stubbed search, copy, catalog and scoring.

    `differ` maps a database to question ids whose unpatched top 8 differs; nothing opens a connection.
    """

    def __init__(self, tmp_path, monkeypatch, shipped, *, differ=None, catalog=(attrib.MIG_RELOPTIONS, True),
                 mig_recalled=40, spread10=2):
        def refuse(*a, **k):
            raise AssertionError("post-ship tests stub every database access")
        self.ctx = quiet_ctx(tmp_path, scratch_prefix="raas_q1_t_q1_", raw_connect=refuse)
        self.questions = attrib.load_questions(self.ctx)
        self.calls = {"pass": [], "copies": [], "migrate": []}
        cells = {}
        for scale in attrib.SCALES:
            rows = [{"id": q["id"], "top8": [f"{q['id']}#{scale}"], "fully_recalled": i < 40}
                    for i, q in enumerate(self.questions)]
            cells[attrib.cell_key(scale, f"{shipped}.hybrid")] = {
                "metrics": {"fully_recalled": 40, "hard_fully_recalled": 10}, "questions": rows}
        attrib.Evidence(self.ctx.evidence_path, {
            "prereg_sha256": "x", "cells": cells, "decision": {"shipped": shipped, "reason": "bar"},
            "bar": {"spreads": {"spread10": spread10}}, "answer": {"shipped": shipped}}).save()
        differ = differ or {}

        def unpatched_pass(ctx, guard, database, scale):
            self.calls["pass"].append(database)
            return [{"top8": ["other#0"] if q["id"] in differ.get(database, ()) else [f"{q['id']}#{scale}"]}
                    for q in self.questions]

        def make_copy(ctx, guard, ev, budget, template, name, record):
            self.calls["copies"].append((template, name))
            record["created"] = True
            return record

        def migrate(url):
            self.calls["migrate"].append(attrib.url_database(url))
            return ["003_hnsw_m32"]

        def score_pass(questions, records, truth, **kw):
            rows = [{"id": q["id"], "fully_recalled": i < mig_recalled} for i, q in enumerate(questions)]
            return {"metrics": {"fully_recalled": mig_recalled, "hard_fully_recalled": 9}, "questions": rows}

        monkeypatch.setattr(attrib, "unpatched_pass", unpatched_pass)
        monkeypatch.setattr(attrib, "make_copy", make_copy)
        monkeypatch.setattr(attrib.db, "migrate", migrate)
        monkeypatch.setattr(attrib, "index_catalog", lambda guard, database: {
            "reloptions": catalog[0], "indisvalid": catalog[1]})
        monkeypatch.setattr(attrib, "score_pass", score_pass)
        monkeypatch.setattr(attrib, "truth_for", lambda ctx, scale: None)

    def run(self, *extra) -> int:
        return attrib.main(["report", "--post-ship", *extra], self.ctx)

    @property
    def decision(self) -> dict:
        return json.loads(self.ctx.evidence_path.read_text())["decision"]


def test_post_ship_check_s1(tmp_path, monkeypatch, capsys):
    ps = PostShip(tmp_path / "a", monkeypatch, "S1-200")
    assert ps.run() == 0
    post = ps.decision["post_ship_check"]
    assert post["setting"] == "S1-200" and post["passed"] is True
    assert ps.calls["pass"] == ["raas", "raas_10x"], "S1 identity runs on the shipped databases, stubbed"
    assert {post["identity"][s]["n_identical"] for s in attrib.SCALES} == {len(ps.questions)}
    assert ps.calls["copies"] == [] and ps.calls["migrate"] == []
    assert ps.run("--ruling", "ship", "--ruling-ref", "gk, 2026-12-07") == 2, "rulings are for S2 only"

    q = ps.questions[3]["id"]
    ps = PostShip(tmp_path / "b", monkeypatch, "S1-400", differ={"raas_10x": {q}})
    assert ps.run() == 3
    assert "post_ship_identity" in capsys.readouterr().err
    post = ps.decision["post_ship_check"]
    assert post["passed"] is False and post["identity"]["10x"]["differing"] == [q]
    assert post["identity"]["1x"]["differing"] == []


def test_post_ship_check_s2(tmp_path, monkeypatch, capsys):
    s2 = {s: f"raas_q1_t_q1_s2_{s}" for s in attrib.SCALES}
    mig = "raas_q1_t_q1_s2mig_1x"

    ps = PostShip(tmp_path / "pass", monkeypatch, "S2", mig_recalled=42)
    assert ps.run() == 0
    post = ps.decision["post_ship_check"]
    assert post["passed"] is True and post["identity"]["passed"] is True
    assert ps.calls["pass"] == [s2["1x"], s2["10x"], mig]
    assert ps.calls["copies"] == [("raas", mig)]
    assert ps.calls["migrate"] == [mig], "migrate only ever runs on the s2mig URL"
    m = post["migrated_1x"]
    assert (m["fully_recalled"], m["s2_fully_recalled"], m["difference"], m["tolerance"]) == (42, 40, 2, 2)
    assert m["reloptions_ok"] and m["indisvalid"] is True and m["within_tolerance"]
    assert (m["hard_fully_recalled"], m["s2_hard_fully_recalled"], m["gross_flips"]) == (9, 10, 2)
    assert ps.run("--ruling", "no_ship", "--ruling-ref", "gk, 2026-12-07") == 2, "no ruling on a passed check"

    q = ps.questions[0]["id"]
    ps = PostShip(tmp_path / "ident", monkeypatch, "S2", differ={s2["1x"]: {q}})
    assert ps.run() == 3
    assert "post_ship_identity" in capsys.readouterr().err
    post = ps.decision["post_ship_check"]
    assert post["passed"] is False and post["migrated_1x"] is None
    assert ps.calls["copies"] == [] and ps.calls["migrate"] == []

    ps = PostShip(tmp_path / "tol", monkeypatch, "S2", mig_recalled=43)
    assert ps.run() == 0
    post = ps.decision["post_ship_check"]
    assert post["passed"] is False and post["migrated_1x"]["within_tolerance"] is False
    assert ps.decision["shipped"] == "S2", "a failed check ships S2 only by a ruling"
    assert ps.run("--ruling", "no_ship") == 2, "a ruling needs --ruling-ref"
    assert attrib.main(["report", "--ruling", "no_ship", "--ruling-ref", "x"], ps.ctx) == 2
    assert ps.run("--ruling", "no_ship", "--ruling-ref", "gk, 2026-12-07") == 0
    dec = json.loads(ps.ctx.evidence_path.read_text())
    assert dec["decision"]["shipped"] == "none" and dec["answer"]["shipped"] == "none"
    assert "no_ship" in dec["decision"]["reason"]
    assert dec["decision"]["post_ship_check"]["ruling"]["ref"] == "gk, 2026-12-07"
    assert set(ps.calls["migrate"]) == {mig}

    ps = PostShip(tmp_path / "unspread", monkeypatch, "S2", mig_recalled=41, spread10=None)
    assert ps.run() == 0 and ps.decision["post_ship_check"]["migrated_1x"]["tolerance"] == 1

    for name, catalog in (("rel", ("m=16,ef_construction=64", True)), ("invalid", (attrib.MIG_RELOPTIONS, False))):
        ps = PostShip(tmp_path / name, monkeypatch, "S2", catalog=catalog)
        assert ps.run() == 0
        assert ps.decision["post_ship_check"]["passed"] is False, name
        assert ps.calls["migrate"] == [mig]


def synthetic_evidence(ctx: attrib.Ctx, prereg: dict) -> dict:
    """A complete evidence file every `verify` check accepts: all cells valid or recall-only, except 10x S2.hybrid,
    unconfirmed by the gate budget and recalled from a fallback pass."""
    n = len(attrib.load_questions(ctx))
    sha, th, t = prereg["prereg_sha256"], ctx.th, attrib.now_iso()
    windows: list[dict] = []
    ids = [q["id"] for q in attrib.load_questions(ctx)]

    def window(wid, kind, subject, scale, limit, **kw):
        windows.append({"id": wid, "kind": kind, kind: subject, "scale": scale, "attempt": 1, "prereg_sha256": sha,
                        "started_at": t, "finished_at": t, "limit_1m": limit, "valid": True, "invalid_reason": None,
                        **kw})

    plans = {"generic_plans": 0, "vector_generic_plans": 0}
    cells, explain, builds = {}, {}, {}
    for scale in attrib.SCALES:
        for cid in attrib.ALL_CELLS:
            cell = attrib.parse_cell(cid)
            per_pass = n if cell.uses_vector else 0
            e = {"metrics": {"fully_recalled": 40, "gold_recall_at_8": 0.5, "hard_fully_recalled": 10,
                             "leak_rate": 0.0, "p50_ms": None, "p95_ms": None, "p95_question_median_ms": None},
                 "questions": [{"id": q, "fully_recalled": i < 40, "top8": [f"{q}#0"]} for i, q in enumerate(ids)],
                 "plan_check": None, "stages": None, "other_bound_ok": None, "nondeterministic_questions": None,
                 "passes": [], "window_ids": []}
            if cell.uses_vector:
                e["plan_check"] = ({"n_hnsw": 0, "n_no_vector_index": n, "n_other": 0} if cell.exact
                                   else {"n_hnsw": n, "n_no_vector_index": 0, "n_other": 0})
            if not cell.timed:
                e.update(latency_status="not_timed", recall_from="recall_only_pass", embedded_texts=per_pass,
                         passes=[{"pass_id": f"{scale}-{cid}-r", "kind": "recall_only", "n_calls": n,
                                  "embedded_texts": per_pass, **plans}])
                e["metrics"]["n_calls"] = n
            elif (scale, cid) == ("10x", "S2.hybrid"):
                e.update(latency_status="unconfirmed", unconfirmed_reason="gate_budget", recall_from="fallback_pass",
                         recall_from_window_id=None, embedded_texts=n,
                         passes=[{"pass_id": f"{scale}-{cid}-f", "kind": "fallback", "n_calls": n,
                                  "embedded_texts": n, **plans}])
                e["metrics"]["n_calls"] = n
            else:
                wid = f"{scale}-{cid}-w1"
                window(wid, "cell", cid, scale, th.limit_1m("query"), embedded_texts=attrib.TIMED_PASSES * n,
                       **plans)
                e.update(latency_status="valid", unconfirmed_reason=None, recall_from="first_pass",
                         recall_from_window_id=wid, window_ids=[wid], other_bound_ok=True,
                         nondeterministic_questions=0, embedded_texts=attrib.TIMED_PASSES * n,
                         stages={s: {"tail_mean_ms": 1.0, "tail_share": 0.1} for s in attrib.STAGES})
                e["metrics"].update(p50_ms=10.0, p95_ms=20.0, p95_question_median_ms=19.0,
                                    n_calls=attrib.TIMED_PASSES * n)
            if cell.search == "hnsw" and cell.uses_vector:
                e["ann"] = {"ann_overlap_at_40_mean": 0.9, "ann_overlap_at_40_min": 0.5, "underfilled_questions": 0}
            if cell.acloff:
                e.update(unpermitted_in_top8=0, gold_not_openable=0)
            if cell.acl == "post_filter":
                e["pf_underfilled"] = 0
            cells[attrib.cell_key(scale, cid)] = e
        wid = f"{scale}-explain-w1"
        window(wid, "explain", "S0.hybrid", scale, th.limit_1m("query"), **plans)
        row = {f: 1 for f in attrib.EXPLAIN_FIELDS}
        k = min(attrib.EXPLAIN_N, n)
        explain[scale] = {"status": "valid", "window_id": wid, "window_ids": [wid],
                          "vector": [dict(row) for _ in range(k)], "keyword": [dict(row) for _ in range(k)]}
        for copy, spec in attrib.COPIES.items():
            name = attrib.scratch_name(ctx, copy, scale)
            b = {"copy": copy, "template": ctx.databases[scale], "scale": scale, "setting": spec["setting"],
                 "m": spec["m"], "ef_construction": spec["ef_construction"], "seconds": 1.0, "window_ids": []}
            if spec["gated"]:
                bw = f"{scale}-build-{copy}-w1"
                window(bw, "build", name, scale, th.limit_1m("build", 2))
                b.update(workers=2, timing_status="valid", window_ids=[bw])
            else:
                b.update(timing_status="ungated", n_deleted=5, chunks_after=995)
            builds[name] = b
    window("calibration-w1", "calibration", "S0.hybrid", "10x", th.limit_1m("query"),
           embedded_texts=attrib.TIMED_PASSES * n, **plans)
    snap = {"databases": {ctx.databases[s]: {"chunks": 1000, "documents": 10} for s in attrib.SCALES},
            "npz_sha256": {"1x": "a" * 64, "10x": "b" * 64}, "marker_hit": True}
    data = {**prereg, "cells": cells, "windows": windows, "explain": explain, "builds": builds,
            "near_duplicates": {s: {"n_excluded": 5, "n_control": 5, "npz_check": {"passed": True}}
                                for s in attrib.SCALES},
            "displacement": {"summary": {"n_lost": 0}},
            "snapshot": {"before": snap, "after": json.loads(json.dumps(snap))},
            "statements": [{"ts": t, "database": "raas_q1_s2_1x", "target": "raas_q1_s2_1x", "kind": "CREATE INDEX",
                            "sql_head": "CREATE INDEX chunks_embedding"}],
            "statement_counts": {"raas": {"SET plan_cache_mode": 3, "SET hnsw.ef_search": 2, "TRANSACTION": 2}},
            "gate_budget": {"budget_s": th.total_wait_budget_s, "waited_s": 0.0, "exhausted": False,
                            "exhausted_at": None, "unconfirmed_by_budget": ["10x/S2.hybrid"]},
            "calibration": {"window_id": "calibration-w1", "status": "measured", "exceeds_allowance": False},
            "runs": [{"cmd": "step1", "started_at": t, "prereg_sha256": sha}]}
    out = attrib.analyse(data)
    dec = attrib.finalize_decision(out["decision"], None)
    out["answer"]["shipped"] = dec["shipped"]
    data.update(attribution=out["attribution"], bar=out["bar"], decision=dec, answer=out["answer"], complete=True)
    return data


@pytest.fixture(scope="module")
def verify_base(tmp_path_factory):
    h = HarnessRepo(tmp_path_factory.mktemp("verify"))
    h.prereg_and_tag()
    prereg = json.loads(h.ctx.evidence_path.read_text())
    return h.ctx, synthetic_evidence(h.ctx, prereg)


def run_verify(ctx, data) -> tuple[int, str]:
    import dataclasses
    import io

    ctx.evidence_path.write_text(json.dumps(data))
    buf = io.StringIO()
    code = attrib.main(["verify"], dataclasses.replace(ctx, out=buf))
    return code, buf.getvalue()


def test_verify_passes_synthetic(verify_base):
    ctx, data = verify_base
    code, out = run_verify(ctx, data)
    assert code == 0, out
    assert [line.split()[1] for line in out.splitlines() if line.startswith("ok ")] == [
        name for name, _ in attrib.VERIFY_CHECKS]
    assert "shipped none" in out


def _cell(key):
    return lambda d: d["cells"][key]


def _win(d, wid):
    return next(w for w in d["windows"] if w["id"] == wid)


def _attempts_unconfirmed(d):
    """10x S1-400 unconfirmed after five attempts, but still carrying its stage timings."""
    e = d["cells"]["10x/S1-400.hybrid"]
    e.update(latency_status="unconfirmed", unconfirmed_reason="attempts")
    e["metrics"].update(p50_ms=None, p95_ms=None, p95_question_median_ms=None)
    _win(d, e["window_ids"][0]).update(valid=False, invalid_reason="load")


VIOLATIONS = [
    ("complete", lambda d: d.update(complete=False)),
    ("cells", lambda d: d["cells"].pop("10x/X3.hybrid")),
    ("latency", lambda d: d["cells"]["1x/S0.hybrid"]["metrics"].update(p95_ms=None)),
    ("latency", lambda d: d["cells"]["1x/S0.keyword"]["metrics"].update(p50_ms=5.0)),
    ("latency", lambda d: _win(d, "1x-X.hybrid-w1").update(valid=False, invalid_reason="load")),
    ("generic_plans", lambda d: _win(d, "10x-S0.hybrid-w1").update(generic_plans=2)),
    ("generic_plans", lambda d: d["cells"]["1x/X.vector"]["passes"][0].update(vector_generic_plans=1)),
    ("snapshot", lambda d: d["snapshot"]["after"]["databases"]["raas"].update(chunks=999)),
    ("snapshot", lambda d: d["snapshot"]["after"]["npz_sha256"].update({"10x": "c" * 64})),
    ("snapshot", lambda d: d["snapshot"]["after"].update(marker_hit=False)),
    ("statement_log", lambda d: d["statements"].append({"ts": "t", "database": "raas", "target": "raas",
                                                        "kind": "DELETE", "sql_head": "DELETE FROM chunks"})),
    ("statement_log", lambda d: d["statement_counts"]["raas"].update({"SET work_mem": 1})),
    ("plan_check", lambda d: d["cells"]["10x/S1-200.hybrid"]["plan_check"].update(n_hnsw=89)),
    ("plan_check", lambda d: d["cells"]["1x/X.vector"]["plan_check"].update(n_no_vector_index=89)),
    ("other_bound", lambda d: d["cells"]["1x/S0.hybrid"].update(other_bound_ok=False)),
    ("other_bound", _attempts_unconfirmed),
    ("recall_from", lambda d: d["cells"]["10x/S2.hybrid"].update(unconfirmed_reason="attempts")),
    ("recall_from", lambda d: d["cells"]["1x/S0.hybrid"].update(recall_from="fallback_pass")),
    ("recall_from", lambda d: d["cells"]["1x/X.vector"].update(recall_from="first_pass")),
    ("n_calls", lambda d: d["cells"]["10x/S2.hybrid"]["metrics"].update(n_calls=450)),
    ("n_calls", lambda d: d["cells"]["10x/S2.hybrid"].update(nondeterministic_questions=0)),
    ("n_calls", lambda d: d["cells"]["1x/S0.hybrid"].update(nondeterministic_questions=None)),
    ("embedded_texts", lambda d: d["cells"]["1x/X.vector"]["passes"][0].pop("embedded_texts")),
    ("embedded_texts", lambda d: _win(d, "1x-S0.vector-w1").update(embedded_texts=540)),
    ("embedded_texts", lambda d: d["cells"]["1x/S0.keyword"].update(embedded_texts=90)),
    ("leaks", lambda d: d["cells"]["10x/PF.hybrid"]["metrics"].update(leak_rate=0.01)),
    ("leaks", lambda d: d["cells"]["1x/S0.hybrid"]["questions"][0].update(note="CNRY-0001")),
    ("bare_recall", lambda d: d["cells"]["1x/S0.hybrid"]["metrics"].update(recall=0.5)),
    ("explain", lambda d: d["explain"]["10x"]["vector"].pop()),
    ("explain", lambda d: d["explain"]["1x"]["keyword"][0].pop("index_names")),
    ("explain", lambda d: _win(d, "1x-explain-w1").update(valid=False, invalid_reason="load")),
    ("load_gate", lambda d: _win(d, "1x-S0.hybrid-w1").update(limit_1m=5.0)),
    ("load_gate", lambda d: d["gate_budget"].update(budget_s=1000.0)),
    ("load_gate", lambda d: d["calibration"].update(exceeds_allowance=None)),
    ("prereg", lambda d: d["runs"][0].update(prereg_sha256="0" * 64)),
    ("prereg", lambda d: _win(d, "calibration-w1").update(started_at="2000-01-01T00:00:00+00:00")),
    ("prereg", lambda d: d["preregistration"]["ablations"].update(A1="edited")),
    ("shipped", lambda d: d["decision"].update(shipped="S2")),
    ("shipped", lambda d: d["answer"].pop("s3_history")),
    ("shipped", lambda d: d["answer"]["valid_qualifying_10x"].update(count=4)),
    ("builds", lambda d: d["builds"]["raas_q1_ctrl_1x"].update(timing_status="valid")),
    ("builds", lambda d: d["builds"]["raas_q1_dedup_10x"].update(n_deleted=4)),
    ("builds", lambda d: d["builds"]["raas_q1_s2_10x"].update(m=16)),
    ("near_duplicates", lambda d: d["near_duplicates"]["1x"].update(n_control=4)),
    ("near_duplicates", lambda d: d["near_duplicates"]["10x"]["npz_check"].update(passed=False)),
    ("cell_fields", lambda d: d["cells"]["1x/S0.hybrid"].pop("ann")),
    ("cell_fields", lambda d: d["cells"]["10x/PF.vector"].pop("pf_underfilled")),
    ("cell_fields", lambda d: d["cells"]["1x/X.hybrid.acloff"].update(gold_not_openable=None)),
    ("evidence_size", lambda d: d.update(padding="x" * attrib.EVIDENCE_MAX_BYTES)),
]


def test_verify_violation_table_covers_every_check():
    assert {name for name, _ in VIOLATIONS} == {name for name, _ in attrib.VERIFY_CHECKS}


@pytest.mark.parametrize("check, mutate", VIOLATIONS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(VIOLATIONS)])
def test_verify_flags_each_violation(verify_base, check, mutate):
    ctx, base = verify_base
    data = json.loads(json.dumps(base))
    mutate(data)
    code, out = run_verify(ctx, data)
    assert code == 1
    assert out.splitlines()[-1].startswith(f"FAIL {check}:"), out


RULED = "1x/S1-400.hybrid"


def _exact_plan(d, key=RULED, n_hnsw=0, n_exact=90):
    d["cells"][key]["plan_check"].update(n_hnsw=n_hnsw, n_no_vector_index=n_exact, n_other=0)


@pytest.fixture(scope="module")
def ruled_base(verify_base):
    """The synthetic evidence with 1x S1-400 served by exact search and the ruling written by `report --plan-ruling`."""
    import dataclasses
    import io

    ctx, base = verify_base
    data = json.loads(json.dumps(base))
    _exact_plan(data)
    ctx.evidence_path.write_text(json.dumps(data))
    assert attrib.main(["report", "--plan-ruling", RULED, "--ruling-ref", "gate-keeper test", "--finding", "f",
                        "--effect", "e"], dataclasses.replace(ctx, out=io.StringIO())) == 0
    after = json.loads(ctx.evidence_path.read_text())

    def untouched(d):
        d = json.loads(json.dumps(d))
        for k in ("rulings", "runs", "answer"):
            d.pop(k, None)
        for k in ("search_used", "plan_note"):
            d["cells"][RULED].pop(k, None)
        also = next(r for r in d["attribution"]["recall"] if r["candidate"] == "hnsw_settings")["also"]["S1-400"]
        for entry in (also, d["attribution"]["p95_counterfactuals"]["S1-400.hybrid"], d["bar"]["S1-400"]):
            entry.pop("search_used", None)
            entry.pop("note", None)
        return d
    assert untouched(after) == untouched(data)
    assert [{k: r[k] for k in ("ref", "cell", "check", "finding", "effect")} for r in after["rulings"]] == [
        {"ref": "gate-keeper test", "cell": RULED, "check": "plan_check", "finding": "f", "effect": "e"}]
    assert after["runs"][:-1] == data["runs"]
    assert set(after["runs"][-1]) == {"cmd", "started_at", "git_sha", "script_sha256", "prereg_sha256"}
    assert after["runs"][-1]["cmd"] == "report --plan-ruling"
    assert after["cells"][RULED]["search_used"] == "exact_by_planner"
    assert after["cells"][RULED]["plan_note"].startswith("planner chose exact search at ef_search 400 on ")
    row = next(r for r in after["answer"]["settings_at_1x"] if r["setting"] == "S1-400")
    assert row["search_used"] == "exact_by_planner"
    assert all("search_used" not in r for r in after["answer"]["settings_at_1x"] if r["setting"] != "S1-400")
    assert all("search_used" not in r for r in after["answer"]["settings_at_10x"])
    per_scale = {"1x": "exact_by_planner", "10x": "hnsw"}
    hnsw = next(r for r in after["answer"]["attribution_table"] if r["row"] == "hnsw_settings")
    assert hnsw["p95_counterfactuals"]["S1-400.hybrid"]["search_used"] == per_scale
    also = next(r for r in after["attribution"]["recall"] if r["candidate"] == "hnsw_settings")["also"]["S1-400"]
    assert also["search_used"] == per_scale
    assert also["note"] == (f"1x figure is exact search, so this contribution ({also['contribution']}) mixes exact "
                            "(1x) with HNSW (10x) and is not an HNSW-settings effect.")
    assert after["attribution"]["p95_counterfactuals"]["S1-400.hybrid"]["search_used"] == per_scale
    bar = after["bar"]["S1-400"]
    assert bar["search_used"] == per_scale
    assert bar["note"].startswith("1x clause values (no_drop1, hard 1x, p95 1x) are exact-search figures")
    assert {k: bar[k] for k in ("result", "failing")} == {k: data["bar"]["S1-400"][k] for k in ("result", "failing")}
    assert "search_used" not in after["bar"]["S1-200"]
    return ctx, after


def _other_cell_ruling(d):
    d["rulings"][0]["cell"] = "10x/S1-400.hybrid"


PLAN_RULING_CASES = [
    ("ruled uniform exact plan", lambda d: None, True),
    ("no ruling", lambda d: d.pop("rulings"), False),
    ("ruling names another cell", _other_cell_ruling, False),
    ("mixed plan 45/45", lambda d: _exact_plan(d, n_hnsw=45, n_exact=45), False),
    ("no search_used", lambda d: d["cells"][RULED].pop("search_used"), False),
    ("ruled setting shipped", lambda d: d["decision"].update(shipped="S1-400"), False),
]


@pytest.mark.parametrize("case, mutate, passes", PLAN_RULING_CASES, ids=[c for c, _, _ in PLAN_RULING_CASES])
def test_verify_plan_check_ruling(ruled_base, case, mutate, passes):
    ctx, base = ruled_base
    data = json.loads(json.dumps(base))
    mutate(data)
    code, out = run_verify(ctx, data)
    if passes:
        assert code == 0, out
        assert f"ok plan_check (ruled: {RULED})" in out.splitlines()
    else:
        assert code == 1
        assert out.splitlines()[-1].startswith(f"FAIL plan_check: {RULED}:"), out


def test_plan_ruling_refuses_a_plan_that_is_not_uniformly_exact(verify_base, capsys):
    ctx, base = verify_base
    data = json.loads(json.dumps(base))
    _exact_plan(data, n_hnsw=45, n_exact=45)
    ctx.evidence_path.write_text(json.dumps(data))
    assert attrib.main(["report", "--plan-ruling", RULED, "--ruling-ref", "r", "--finding", "f", "--effect", "e"],
                       ctx) == 2
    assert "not uniformly exact" in capsys.readouterr().err
    assert json.loads(ctx.evidence_path.read_text()) == data


def _report(ctx, *argv) -> int:
    import dataclasses
    import io

    return attrib.main(["report", *argv], dataclasses.replace(ctx, out=io.StringIO()))


def test_annotate_records_a_run_and_rewrites_only_the_reason(verify_base):
    ctx, base = verify_base
    data = json.loads(json.dumps(base))
    data["decision"]["reason"] = "stale wording"
    ctx.evidence_path.write_text(json.dumps(data))
    assert _report(ctx, "--annotate") == 0
    after = json.loads(ctx.evidence_path.read_text())
    assert after["decision"]["reason"] == attrib.decide(data["bar"])["reason"]
    assert after["runs"][:-1] == data["runs"]
    run = after["runs"][-1]
    assert set(run) == {"cmd", "started_at", "git_sha", "script_sha256", "prereg_sha256"}
    assert (run["cmd"], run["prereg_sha256"]) == ("report --annotate", data["prereg_sha256"])
    for d in (after, data):
        d.pop("runs")
        d["decision"].pop("reason")
    assert after == data


def test_annotate_refuses_when_the_bar_gives_another_decision(verify_base, capsys):
    ctx, base = verify_base
    data = json.loads(json.dumps(base))
    data["decision"]["shipped"] = "S2"
    ctx.evidence_path.write_text(json.dumps(data))
    assert _report(ctx, "--annotate") == 2
    assert "never changes the decision" in capsys.readouterr().err
    assert json.loads(ctx.evidence_path.read_text()) == data


def test_cell_less_rulings_write_their_notes(verify_base):
    ctx, base = verify_base
    data = json.loads(json.dumps(base))
    data.setdefault("npz_check", {s: {"path": f".cache/{s}.npz", "passed": True} for s in attrib.SCALES})
    ctx.evidence_path.write_text(json.dumps(data))
    assert _report(ctx, "--ruling-check", "calibration", "--ruling-ref", "gk", "--note", "cal note") == 0
    assert _report(ctx, "--ruling-check", "npz_check", "--ruling-ref", "gk", "--note", "npz note") == 0
    assert _report(ctx, "--ruling-check", "npz_check", "--ruling-ref", "gk", "--note", "again") == 2
    after = json.loads(ctx.evidence_path.read_text())
    assert [(r["cell"], r["check"], r["note"]) for r in after["rulings"]] == [
        (None, "calibration", "cal note"), (None, "npz_check", "npz note")]
    assert after["calibration"]["note"] == "cal note"
    assert all(after["npz_check"][s]["note"] == "npz note" for s in attrib.SCALES)
    assert [r["cmd"] for r in after["runs"][len(data["runs"]):]] == [
        "report --ruling-check calibration", "report --ruling-check npz_check"]
    code, out = run_verify(ctx, after)
    assert code == 0, out


def test_verify_files_allowed_list(tmp_path):
    import dataclasses
    import io

    h = HarnessRepo(tmp_path)
    base = h.repo.head()
    h.prereg_and_tag()

    def files(shipped=None) -> tuple[int, str]:
        if shipped is not None:
            data = json.loads(h.ctx.evidence_path.read_text())
            data["decision"] = {"shipped": shipped}
            h.ctx.evidence_path.write_text(json.dumps(data))
        buf = io.StringIO()
        return attrib.main(["verify", "--files", base], dataclasses.replace(h.ctx, out=buf)), buf.getvalue()

    h.repo.commit("harness", {"scripts/attrib_10x.py": "# changed\n", "README.md": "readme\n",
                              "docs/design.md": "design\n", "tests/test_retrieval.py": "# t\n"})
    assert files() == (0, files()[1]) and "shipped none" in files()[1]
    h.repo.commit("s1", {"config/deployment.yaml": "ef_search: 200\n", "app/retrieval.py": "# r\n"})
    code, out = files()
    assert code == 1 and "config/deployment.yaml" in out and "app/retrieval.py" in out
    assert files("S1-200")[0] == 0
    assert files("S1-400")[0] == 0
    code, out = files("S2")
    assert code == 1 and out.strip().endswith("config/deployment.yaml")
    h.repo.commit("s2", {"app/migrations/003_hnsw_m32.sql": "-- m32\n"})
    code, out = files("S1-200")
    assert code == 1 and "app/migrations/003_hnsw_m32.sql" in out
    h.repo.write("app/other.py", "x\n")
    h.repo.commit("other")
    code, out = files("S2")
    assert code == 1 and "app/other.py" in out and "config/deployment.yaml" in out
    assert attrib.main(["verify", "--files", "no-such-ref"], dataclasses.replace(h.ctx, out=io.StringIO())) == 1


# --- AC-17, AC-23, AC-24: the whole pipeline on the mini index ---------------------------------------
E2E_PREFIX = "raas_q1_t_q1_e2e_"
E2E_TEMPLATES = {"1x": "rq1_t_q1_e2e_1x", "10x": "rq1_t_q1_e2e_10x"}  # protected to the guard: not ^raas_q1_


def _admin(url):
    return psycopg.connect(attrib.db.with_database(url, "postgres"), autocommit=True)


def _copy_template(url, template, name):
    import time

    with _admin(url) as c:
        c.execute(f'DROP DATABASE IF EXISTS "{name}"')
        for _ in range(40):
            try:
                c.execute(f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
                return
            except psycopg.errors.ObjectInUse:
                time.sleep(0.25)
    raise AssertionError(f"{template} stayed in use")


def _e2e_databases(url) -> list[str]:
    with _admin(url) as c:
        return [r[0] for r in c.execute("SELECT datname FROM pg_database WHERE starts_with(datname, %s) "
                                        "OR datname = ANY(%s) ORDER BY datname",
                                        (E2E_PREFIX, list(E2E_TEMPLATES.values()))).fetchall()]


def _drop_e2e(url):
    names = _e2e_databases(url)
    with _admin(url) as c:
        for name in names:
            c.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_pipeline_on_mini_index(app_index, hash_query_embedder, tmp_path, monkeypatch, lock_dir, connect_spy):
    """prereg, calibrate, step1, build, grid, step2, report and verify on two copies of the mini index, then a
    crash mid-step2 and a resume that repeats no finished cell or copy.

    The mini index is too small for the planner to pick HNSW under the in-query ACL filter, so the plan check's
    EXPLAINs run for real and are then reported as the at-scale plan (HNSW cells `hnsw`, exact cells
    `no_vector_index`); nothing else is patched.
    """
    import io

    import yaml

    from tests.eval_support import mini_questions

    _drop_e2e(app_index.url)
    for name in E2E_TEMPLATES.values():
        _copy_template(app_index.url, attrib.url_database(app_index.url), name)
    try:
        h = HarnessRepo(tmp_path)
        h.repo.commit("mini questions", {attrib.QUESTIONS_REL: yaml.safe_dump(mini_questions(), sort_keys=False)})
        urls = {s: attrib.url_for(n) for s, n in E2E_TEMPLATES.items()}
        npz = {s: _db_npz(urls[s], tmp_path / f"embeddings-{s}.npz") for s in attrib.SCALES}
        with attrib.db.connect(urls["10x"]) as c:
            docs, chunks = (c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("documents", "chunks"))
        marker = tmp_path / "10x-marker.json"
        marker.write_text(json.dumps({"database": E2E_TEMPLATES["10x"], "documents": docs, "chunks": chunks}))
        ctx = attrib.Ctx(root=h.repo.path, questions_path=h.repo.path / attrib.QUESTIONS_REL,
                         run_lock_path=tmp_path / "run.lock", lists_dir=tmp_path / "lists",
                         databases=dict(E2E_TEMPLATES), sources={s: app_index.source for s in attrib.SCALES},
                         npz=npz, marker_path=marker, latency_recheck_path=tmp_path / "no-recheck.json",
                         scratch_prefix=E2E_PREFIX, th=FAST, loadavg=lambda: QUIET, foreign=no_foreign,
                         clocks=FakeClock().clocks(), busy=lambda: [], template_poll_s=0.01, template_max_wait_s=1.0,
                         out=io.StringIO())
        guard = attrib.Guard()
        questions = attrib.load_questions(ctx)
        ctx.reproduce = {s: attrib.score_pass(questions, attrib.unpatched_pass(ctx, guard, E2E_TEMPLATES[s], s),
                                              attrib.truth_for(ctx, s))["metrics"]["fully_recalled"]
                         for s in attrib.SCALES}
        guard.close_all()
        h.ctx = ctx
        h.prereg_and_tag()

        real_plan_check, real_plans = attrib.plan_check, []

        def at_scale_plan(conn, cell, vector_calls, vectors):
            real = real_plan_check(conn, cell, vector_calls, vectors)
            if real is None:
                return None
            real_plans.append(real)
            kind = "no_vector_index" if cell.exact else "hnsw"
            return attrib.plan_check_summary({q: kind for q in real["by_question"]})
        monkeypatch.setattr(attrib, "plan_check", at_scale_plan)

        def run(*argv) -> int:
            return attrib.main(list(argv), ctx)

        for cmd in ("calibrate", "step1", "build", "grid"):
            assert run(cmd) == 0, ctx.out.getvalue()[-3000:]

        real_timed, real_recall, real_copy = attrib.run_timed_cell, attrib.run_recall_only_cell, attrib.make_copy

        def crash(c, guard, ev, budget, cell, scale, **kw):
            if (scale, cell.id) == ("10x", "PF.hybrid"):
                raise RuntimeError("injected mid-step2")
            return real_timed(c, guard, ev, budget, cell, scale, **kw)
        monkeypatch.setattr(attrib, "run_timed_cell", crash)
        with pytest.raises(RuntimeError, match="injected mid-step2"):
            run("step2")
        before = json.loads(ctx.evidence_path.read_text())
        finished = set(before["cells"])
        assert "1x/PF.hybrid" in finished and "10x/PF.hybrid" not in finished
        assert {attrib.scratch_name(ctx, c, s) for c in ("dedup", "ctrl") for s in attrib.SCALES} <= set(
            before["builds"])

        rerun, copies = [], []

        def recording(real):
            def run_one(c, guard, ev, budget, cell, scale, **kw):
                rerun.append(attrib.cell_key(scale, cell.id))
                return real(c, guard, ev, budget, cell, scale, **kw)
            return run_one
        monkeypatch.setattr(attrib, "run_timed_cell", recording(real_timed))
        monkeypatch.setattr(attrib, "run_recall_only_cell", recording(real_recall))
        monkeypatch.setattr(attrib, "make_copy", lambda *a, **k: copies.append(a[5]) or real_copy(*a, **k))
        assert run("step2") == 0, ctx.out.getvalue()[-3000:]
        step2 = {attrib.cell_key(s, c) for s in attrib.SCALES
                 for c in attrib.STEP2_ACLOFF + attrib.STEP2_TIMED + attrib.STEP2_RECALL}
        assert not set(rerun) & finished, "the resume repeated a finished cell"
        assert set(rerun) == step2 - finished and len(rerun) == len(set(rerun))
        assert copies == [], "the resume rebuilt a finished copy"

        assert run("report") == 0
        ctx.out = io.StringIO()
        assert run("verify") == 0, ctx.out.getvalue()
        assert ctx.out.getvalue().splitlines()[-1].startswith(f"verify: all {len(attrib.VERIFY_CHECKS)} checks passed")

        data = json.loads(ctx.evidence_path.read_text())
        assert data["complete"] is True
        assert sorted(data["cells"]) == sorted(attrib.cell_key(s, c) for s in attrib.SCALES for c in attrib.ALL_CELLS)
        assert [r["cmd"] for r in data["runs"]] == ["calibrate", "step1", "build", "grid", "step2", "step2", "report"]
        assert real_plans and all(p["n_hnsw"] + p["n_no_vector_index"] + p["n_other"] == len(questions)
                                  for p in real_plans)
        assert not lock_dir.exists() or not [p for p in lock_dir.iterdir() if p.is_dir()], "a lock remains"
        assert set(E2E_TEMPLATES.values()) <= set(connect_spy)
        assert not set(attrib.PROTECTED.values()) & set(connect_spy)

        assert run("cleanup", "--yes") == 0
        assert _e2e_databases(app_index.url) == sorted(E2E_TEMPLATES.values()), "cleanup dropped every scratch copy"
    finally:
        _drop_e2e(app_index.url)
    assert _e2e_databases(app_index.url) == []
