"""Pure helpers of scripts.replay_changes: the fixed mix, per-window split, simulated clock and lag (AC-17)."""

from datetime import timedelta

from scripts import replay_changes as rc


def test_mix_counts_match_the_spec_mix_and_sum_exactly():
    counts = rc.mix_counts(20_000)
    assert counts == {"edits": 8000, "acl": 2500, "membership": 2500, "adds": 3000, "deletes": 2000, "touch": 2000}
    for n in (1, 7, 208, 20_001):
        assert sum(rc.mix_counts(n).values()) == n


def test_spread_is_even_and_complete():
    parts = rc.spread(8000, 96)
    assert sum(parts) == 8000 and len(parts) == 96
    assert max(parts) - min(parts) <= 1
    assert sum(sum(rc.spread(n, 96)) for n in rc.mix_counts(20_000).values()) == 20_000


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))
    assert rc.percentile(values, 50) == 50
    assert rc.percentile(values, 95) == 95
    assert rc.percentile(values, 100) == 100
    assert rc.percentile([], 95) == 0.0


def test_lag_is_wait_until_run_start_plus_run_seconds():
    assert rc.event_lags([0, 450, 899], run_start=900, run_seconds=6.5) == [906.5, 456.5, 7.5]


def test_run_waits_for_a_previous_run_that_overruns_its_window():
    assert rc.next_run_start(1800, previous_run_end=900 + 12) == 1800
    assert rc.next_run_start(1800, previous_run_end=900 + 1000) == 1900


def test_sim_clock_stays_inside_its_window_and_round_trips():
    clock = rc.SimClock(seed=7)
    clock.window(900, 900)
    seconds = [rc.sim_seconds(clock()) for _ in range(500)]
    assert min(seconds) >= 900 and max(seconds) < 1800
    assert rc.sim_seconds((rc.EPOCH + timedelta(seconds=1234)).strftime(rc.TS_FORMAT)) == 1234


def test_acl_events_are_sidecar_acl_and_membership_changes():
    assert rc.is_acl_event("sharepoint", {"op": "acl"})
    assert not rc.is_acl_event("sharepoint", {"op": "upsert"})
    assert rc.is_acl_event("gcs", {"event": "OBJECT_METADATA_UPDATE"})
    assert not rc.is_acl_event("gcs", {"event": "OBJECT_FINALIZE"})
    assert rc.is_acl_event("directory", {"op": "remove_member"})


def test_lag_stats():
    stats = rc.lag_stats([10.0, 20.0, 30.0, 40.0])
    assert stats == {"n": 4, "p50": 20.0, "p95": 40.0, "max": 40.0, "mean": 25.0}
