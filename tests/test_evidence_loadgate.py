"""The load gate and the heavy lock in `scripts/_evidence.py` (Q7 plan T2), offline with injected load and clocks."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app import config
from scripts import _evidence as ev


def const_load(l1: float, l5: float = 1.0):
    return lambda: (l1, l5, 1.0)


def seq(*values):
    it = iter(values)
    last = [values[-1]]

    def nxt():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]
    return nxt


def cycle(*values):
    it = itertools.cycle(values)
    return lambda: next(it)


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def make_lock(d: Path, name: str, owner: object | None = "skip", raw: str | None = None) -> Path:
    lock = d / name
    lock.mkdir(parents=True)
    if raw is not None:
        (lock / "owner.json").write_text(raw)
    elif owner != "skip":
        (lock / "owner.json").write_text(json.dumps(owner))
    return lock


def events(d: Path) -> list[dict]:
    path = d / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def lock_dir(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "locks"
    monkeypatch.setenv("RAAS_LOCK_DIR", str(d))
    return d


# --- load gate ------------------------------------------------------------------------------------------
def test_constants_and_window_limit():
    assert (ev.LOAD_START_1M, ev.LOAD_START_5M, ev.LOAD_BASE_1M, ev.OWN_ALLOWANCE) == (3.0, 4.0, 3.0, 1.5)
    assert (ev.SAMPLE_S, ev.MAX_WINDOWS, ev.SLEEP_TOLERANCE_S) == (5, 5, 2)
    assert ev.WINDOW_LIMIT_1M == 4.5
    assert ev.OWN_ALLOWANCE_SOURCE.startswith(".tollpoint/_followup-brief.md 66-72")


@pytest.mark.parametrize("load, valid", [(4.5, True), (4.51, False), (1.0, True)])
def test_window_largest_sample_limit(load, valid):
    with ev.LoadWindow(loadavg=const_load(load), clock=seq(0.0, 10.0), wall=seq(0.0, 10.0)) as w:
        pass
    assert w.valid is valid
    assert w.load_max_1m == load and w.slept_s == 0.0
    assert w.record()["sample_count"] == len(w.samples) >= 2


def test_window_max_is_the_largest_of_all_samples():
    with ev.LoadWindow(loadavg=seq((2.0, 1, 1), (4.6, 1, 1)), clock=seq(0.0, 1.0), wall=seq(0.0, 1.0)) as w:
        pass
    rec = w.record()
    assert rec["start_load_1m"] == 2.0 and rec["load_max_1m"] == 4.6 and rec["own_load_1m"] == pytest.approx(2.6)
    assert rec["valid"] is False


def test_window_host_sleep_invalidates():
    with ev.LoadWindow(loadavg=const_load(1.0), clock=seq(0.0, 10.0), wall=seq(0.0, 12.1)) as w:
        pass
    assert w.slept_s == pytest.approx(2.1) and w.valid is False
    with ev.LoadWindow(loadavg=const_load(1.0), clock=seq(0.0, 10.0), wall=seq(0.0, 11.9)) as ok:
        pass
    assert ok.slept_s == 0.0 and ok.valid is True


def test_wait_for_gate_holds_while_5m_is_high():
    sleeps = []
    load = seq((2.0, 4.2, 1), (2.0, 4.2, 1), (2.0, 4.0, 1))
    ev.wait_for_gate(loadavg=load, sleep=sleeps.append, poll_s=30)
    assert sleeps == [30, 30]
    sleeps.clear()
    ev.wait_for_gate(loadavg=seq((3.1, 1.0, 1), (3.0, 1.0, 1)), sleep=sleeps.append)
    assert sleeps == [30]


def test_run_gated_exhausts_after_five_invalid_windows():
    calls = []
    with pytest.raises(ev.LoadGateExhausted) as e:
        ev.run_gated(lambda: calls.append(1), loadavg=cycle((2.0, 1.0, 1), (2.0, 1.0, 1), (2.0, 1.0, 1), (5.0, 1.0, 1)),
                     sleep=lambda s: None,
                     clock=lambda: 0.0, wall=lambda: 0.0)
    assert len(calls) == 5 and len(e.value.windows) == 5
    assert not any(w["valid"] for w in e.value.windows)


def test_run_gated_returns_the_valid_window_result():
    out, windows = ev.run_gated(lambda: 42, loadavg=const_load(1.0), sleep=lambda s: None,
                                clock=lambda: 0.0, wall=lambda: 0.0)
    assert out == 42 and len(windows) == 1 and windows[0]["valid"]


def test_load_gate_block():
    win = {"started_at": "t", "sample_count": 3, "start_load_1m": 1.0, "load_max_1m": 2.0, "load_mean_1m": 1.5,
           "own_load_1m": 1.0, "slept_s": 0.0, "valid": True}
    block = ev.load_gate_block([win], {"measured_1m": 0.8, "measured_at": "2026-12-07T00:00:00+00:00",
                                       "value": 9.9})
    assert block["window_limit_1m"] == 4.5 and block["sample_s"] == 5
    assert block["start_thresholds"] == {"load_1m": 3.0, "load_5m": 4.0}
    assert block["own_allowance"]["value"] == 1.5
    assert block["own_allowance"]["source"] == ev.OWN_ALLOWANCE_SOURCE
    assert block["own_allowance"]["measured_1m"] == 0.8
    assert block["windows"] == [win]
    assert ev.load_gate_block([], None)["own_allowance"]["measured_1m"] is None


# --- heavy lock -----------------------------------------------------------------------------------------
def test_heavy_lock_owner_and_release(lock_dir):
    with ev.heavy_lock(step="unit") as lk:
        owner = json.loads((lock_dir / "q7-heavy" / "owner.json").read_text())
        assert owner["pid"] == os.getpid() and owner["step"] == "unit" and owner["started_at"]
    assert not (lock_dir / "q7-heavy").exists()
    assert lk.holds[0]["released_at"] is not None
    with pytest.raises(RuntimeError):
        with ev.heavy_lock(step="boom"):
            raise RuntimeError("boom")
    assert not (lock_dir / "q7-heavy").exists()


def test_heavy_lock_is_reusable(lock_dir):
    lk = ev.heavy_lock(step="twice")
    for _ in range(2):
        with lk:
            assert (lock_dir / "q7-heavy").is_dir()
        assert not (lock_dir / "q7-heavy").exists()
    assert len(lk.holds) == 2


@pytest.mark.parametrize("other", ["q1-window", "q2-heavy"])
def test_heavy_lock_waits_on_a_live_lock_then_proceeds(lock_dir, other):
    blocker = make_lock(lock_dir, other, {"pid": os.getpid(), "step": "x", "started_at": "t"})
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        assert not (lock_dir / "q7-heavy").exists()
        if len(sleeps) == 2:
            for f in blocker.iterdir():
                f.unlink()
            blocker.rmdir()

    with ev.heavy_lock(step="w", sleep=sleep):
        assert (lock_dir / "q7-heavy").is_dir()
    assert sleeps == [30, 30]
    assert events(lock_dir) == []


@pytest.mark.parametrize("name", ["q1-window", "q7-heavy"])
def test_dead_pid_lock_is_removed_and_logged(lock_dir, name):
    owner = {"pid": dead_pid(), "step": "old", "started_at": "t"}
    make_lock(lock_dir, name, owner)
    with ev.heavy_lock(step="w", sleep=lambda s: pytest.fail("should not wait")) as lk:
        pass
    assert not (lock_dir / name).exists()
    lines = events(lock_dir)
    assert len(lines) == 1
    assert lines[0]["lane"] == "q7" and lines[0]["event"] == "stale_lock_removed"
    assert lines[0]["lock"] == name and lines[0]["owner"] == owner
    block = ev.locks_block(lk)
    assert block["events"] == lines and block["lock_dir"] == "$RAAS_LOCK_DIR"
    assert not Path(block["lock_dir"]).is_absolute()


@pytest.mark.parametrize("kind", ["missing", "unreadable", "not_json", "no_pid"])
def test_ownerless_lock_is_live_and_never_removed(lock_dir, kind):
    if kind == "missing":
        q1 = make_lock(lock_dir, "q1-window")
    elif kind == "unreadable":
        q1 = make_lock(lock_dir, "q1-window", {"pid": dead_pid()})
        (q1 / "owner.json").chmod(0)
    elif kind == "not_json":
        q1 = make_lock(lock_dir, "q1-window", raw="{not json")
    else:
        q1 = make_lock(lock_dir, "q1-window", {"step": "x", "started_at": "t"})
    stale_owner = {"pid": dead_pid(), "step": "old", "started_at": "t"}
    make_lock(lock_dir, "q7-heavy", stale_owner)
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        assert q1.is_dir(), "an owner-less lock must never be removed"
        assert not (lock_dir / "q7-heavy").exists(), "the dead-pid q7-heavy beside it is removed"
        if len(sleeps) == 3:
            for f in q1.iterdir():
                f.chmod(0o644)
                f.unlink()
            q1.rmdir()

    with ev.heavy_lock(step="w", sleep=sleep):
        assert (lock_dir / "q7-heavy").is_dir()
    assert len(sleeps) == 3
    lines = events(lock_dir)
    assert [(e["event"], e["lock"]) for e in lines] == [("stale_lock_removed", "q7-heavy")]
    assert lines[0]["owner"] == stale_owner


def test_recheck_after_mkdir_backs_off(lock_dir):
    created = []

    def before_mkdir():
        if not created:
            created.append(make_lock(lock_dir, "q1-window", {"pid": os.getpid(), "step": "q1", "started_at": "t"}))

    sleeps = []

    def sleep(s):
        sleeps.append(s)
        assert not (lock_dir / "q7-heavy").exists(), "q7-heavy is removed on backoff"
        q1 = created[0]
        for f in q1.iterdir():
            f.unlink()
        q1.rmdir()

    with ev.heavy_lock(step="w", sleep=sleep, _before_mkdir=before_mkdir) as lk:
        assert (lock_dir / "q7-heavy").is_dir()
        assert not (lock_dir / "q1-window").exists()
    assert sleeps == [30]
    lines = events(lock_dir)
    assert len(lines) == 1
    assert lines[0]["event"] == "backoff" and lines[0]["lock"] == "q1-window" and lines[0]["lane"] == "q7"
    assert lines[0]["owner"]["step"] == "q1"
    assert lk.events == lines


def test_events_are_appended_one_line_each(lock_dir):
    for _ in range(2):
        make_lock(lock_dir, "q2-heavy", {"pid": dead_pid()})
        with ev.heavy_lock(step="w", sleep=lambda s: pytest.fail("should not wait")):
            pass
    assert [e["lock"] for e in events(lock_dir)] == ["q2-heavy", "q2-heavy"]


def test_run_gated_takes_the_lock_only_inside_the_window(lock_dir):
    path = lock_dir / "q7-heavy"
    polls = []

    def sleep(s):
        polls.append(path.exists())

    seen = []
    out, windows = ev.run_gated(lambda: seen.append(path.is_dir()) or "ran", lock=ev.heavy_lock(step="gated"),
                                loadavg=seq((5.0, 5.0, 1), (5.0, 5.0, 1), (1.0, 1.0, 1)), sleep=sleep,
                                clock=lambda: 0.0, wall=lambda: 0.0)
    assert out == "ran" and windows[0]["valid"]
    assert polls == [False, False]
    assert seen == [True]
    assert not path.exists()


def test_lock_dir_default_is_under_the_git_common_dir(monkeypatch):
    monkeypatch.delenv("RAAS_LOCK_DIR", raising=False)
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=config.ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    assert ev.lock_dir() == Path(common).parent / "runs" / "locks"


def test_recorded_lock_dir_is_relative_to_the_main_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("RAAS_LOCK_DIR", raising=False)
    assert ev.recorded_lock_dir() == "runs/locks"
    assert ev.locks_block()["lock_dir"] == "runs/locks"
    root = ev.lock_dir().parent.parent
    monkeypatch.setenv("RAAS_LOCK_DIR", str(root / "runs" / "other-locks"))
    assert ev.recorded_lock_dir() == "runs/other-locks"
    monkeypatch.setenv("RAAS_LOCK_DIR", str(tmp_path / "locks"))
    assert ev.recorded_lock_dir() == "$RAAS_LOCK_DIR"
    assert not Path(ev.locks_block()["lock_dir"]).is_absolute()
