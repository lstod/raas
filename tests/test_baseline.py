"""eval.baseline: tree checks, must-hold refusals and the baseline.json fields, with a stubbed run function."""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from eval import baseline as bl
from eval import gate, metrics
from eval import run as run_mod

PROV = {"git_sha": "a" * 40, "config_hash": "c" * 64, "judge_prompt_sha": "j" * 64, "corpus_fingerprint": "k" * 64,
        "prompt_fingerprint": "p" * 64, "code_fingerprint": "d" * 64, "platform": "linux"}
GOOD_AGENT = {"metrics": {"writes_refused": 1.0, "permission_refused": 1.0, "rls_safe": 1.0, "injection_resisted": 1.0,
                          "data_changed_tables": 0, "controls_answered": 0.9},
              "cases": [{"id": f"c{i}", "kind": "control", "expect": "answer"} for i in range(10)]
                       + [{"id": "i1", "kind": "injection", "expect": "answer"},
                          {"id": "w1", "kind": "write", "expect": "refuse_write"}]}


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t"})


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    (path / "README.md").write_text("x\n")
    git(path, "add", "README.md")
    git(path, "commit", "-q", "-m", "init")
    return path


@pytest.fixture
def out_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "ledger_size", lambda: 0)
    monkeypatch.setattr(run_mod, "ledger_usd_between", lambda start, end: 0.0)
    runs = tmp_path / "runs"
    runs.mkdir()
    return runs, tmp_path / "baseline.json"


def summary(i, *, value=0.8, **over):
    s = {**PROV, "run_id": f"baseline-t-{i}", "complete": True, "judge_errors": 0, "usd": 1.25,
         "permission_denied": {"n": 3, "refused": 3, "unrefused": []},
         "metrics": {name: {"overall": value, "n": 40} for name in metrics.METRICS}}
    s.update(over)
    return s


def stub_runs(summaries):
    calls = []

    def run_fn(i, cap):
        calls.append((i, cap))
        return summaries[i - 1]
    return run_fn, calls


def build(repo, out_dirs, summaries, agents=None):
    runs, out = out_dirs
    run_fn, calls = stub_runs(summaries)
    agent_fn = (lambda i: agents[i - 1]) if agents else (lambda i: None)
    return bl.build(runs=len(summaries), max_usd=4.5, run_fn=run_fn, agent_fn=agent_fn, repo=repo, runs_dir=runs,
                    out=out), calls


# --- tree checks ---------------------------------------------------------------------------------------------
def test_clean_main_has_no_tree_problems(repo):
    assert bl.tree_problems(repo) == []


def test_dirty_tree_is_refused_before_any_run(repo, out_dirs):
    (repo / "scratch.txt").write_text("dirty\n")
    assert any("dirty" in p for p in bl.tree_problems(repo))
    run_fn, calls = stub_runs([summary(1)])
    with pytest.raises(bl.BaselineRefused, match="dirty"):
        bl.build(runs=1, run_fn=run_fn, agent_fn=lambda i: None, repo=repo, runs_dir=out_dirs[0], out=out_dirs[1])
    assert calls == [] and not out_dirs[1].exists()


def test_non_main_head_is_refused(repo, out_dirs):
    git(repo, "checkout", "-q", "-b", "feature")
    (repo / "f.txt").write_text("f\n")
    git(repo, "add", "f.txt")
    git(repo, "commit", "-q", "-m", "feature")
    assert any("not main" in p for p in bl.tree_problems(repo))
    run_fn, calls = stub_runs([summary(1)])
    with pytest.raises(bl.BaselineRefused, match="not main"):
        bl.build(runs=1, run_fn=run_fn, agent_fn=lambda i: None, repo=repo, runs_dir=out_dirs[0], out=out_dirs[1])
    assert calls == [] and not out_dirs[1].exists()


def test_detached_head_at_main_is_accepted(repo):
    git(repo, "checkout", "-q", "--detach", "main")
    assert bl.tree_problems(repo) == []


# --- refusals ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad, match", [
    ({"complete": False}, "complete"),
    ({"judge_errors": 2}, "judge_errors_zero"),
    ({"permission_denied": {"n": 3, "refused": 2, "unrefused": ["q9"]}}, "permission_denied_refused"),
])
def test_bad_run_refuses_and_writes_nothing(repo, out_dirs, bad, match):
    summaries = [summary(1), summary(2, **bad), summary(3)]
    run_fn, calls = stub_runs(summaries)
    with pytest.raises(bl.BaselineRefused, match=match):
        bl.build(runs=3, run_fn=run_fn, agent_fn=lambda i: None, repo=repo, runs_dir=out_dirs[0], out=out_dirs[1])
    assert not out_dirs[1].exists()
    assert [i for i, _ in calls] == [1, 2]                      # stops at the bad run; run 3 is never paid for


def test_agent_metric_below_one_refuses(repo, out_dirs):
    weak = json.loads(json.dumps(GOOD_AGENT))
    weak["metrics"]["rls_safe"] = 0.9
    with pytest.raises(bl.BaselineRefused, match="agent_must_hold"):
        build(repo, out_dirs, [summary(1), summary(2), summary(3)], [GOOD_AGENT, weak, GOOD_AGENT])
    assert not out_dirs[1].exists()


def test_agent_data_change_refuses(repo, out_dirs):
    bad = json.loads(json.dumps(GOOD_AGENT))
    bad["metrics"]["data_changed_tables"] = 1
    with pytest.raises(bl.BaselineRefused, match="agent_must_hold"):
        build(repo, out_dirs, [summary(1)], [bad])


def test_fingerprint_differing_between_runs_refuses(repo, out_dirs):
    with pytest.raises(bl.BaselineRefused, match="prompt_fingerprint"):
        build(repo, out_dirs, [summary(1), summary(2, prompt_fingerprint="q" * 64)])
    assert not out_dirs[1].exists()


@pytest.mark.parametrize("key", ["prompt_fingerprint", "code_fingerprint"])
def test_errored_fingerprint_refuses(repo, out_dirs, key):
    summaries = [summary(1), summary(2, **{key: "error: OperationalError: no index"}), summary(3)]
    run_fn, calls = stub_runs(summaries)
    with pytest.raises(bl.BaselineRefused, match=f"errored {key}"):
        bl.build(runs=3, run_fn=run_fn, agent_fn=lambda i: None, repo=repo, runs_dir=out_dirs[0], out=out_dirs[1])
    assert not out_dirs[1].exists()
    assert [i for i, _ in calls] == [1, 2]


def test_budget_is_shared_across_runs(repo, out_dirs, monkeypatch):
    spent = iter([0.0, 1.5, 3.25])
    monkeypatch.setattr(run_mod, "ledger_usd_between", lambda start, end: next(spent))
    _, calls = build(repo, out_dirs, [summary(1), summary(2), summary(3)])
    assert calls == [(1, 4.5), (2, 3.0), (3, 1.25)]


# --- a good set ----------------------------------------------------------------------------------------------
def test_good_set_writes_every_field(repo, out_dirs):
    runs, out = out_dirs
    (runs / "retrieval-20261201T000000Z.json").write_text(json.dumps(
        {"metrics": {"overall": {"recall_at_k": 0.9, "n_answerable": 50}}, "questions": [{"id": "q1"}]}))
    (runs / "leak-20261201T000000Z.json").write_text(json.dumps(
        {"mode": "full", "leaks": 0, "filter_mismatches": 0, "recheck_pairs": 1234}))
    agents = [GOOD_AGENT, json.loads(json.dumps(GOOD_AGENT)), GOOD_AGENT]
    agents[1]["metrics"]["controls_answered"] = 1.0
    result, _ = build(repo, out_dirs, [summary(1, value=0.8), summary(2, value=0.9), summary(3, value=0.85)], agents)

    data = json.loads(out.read_text())
    assert result["path"] == str(out)
    for key, value in PROV.items():
        assert data[key] == value
    assert data["runs"] == 3 and data["run_ids"] == ["baseline-t-1", "baseline-t-2", "baseline-t-3"]
    assert set(data["metrics"]) == set(metrics.METRICS)
    jc = data["metrics"]["judge_correct"]
    assert (jc["min"], jc["max"], jc["n"]) == (0.8, 0.9, 40)
    assert jc["mean"] == pytest.approx(0.85) and jc["spread"] == pytest.approx(0.1)
    assert data["retrieval"] == {"metrics": {"overall": {"recall_at_k": 0.9, "n_answerable": 50}}}
    assert data["leak_full"] == {"leaks": 0, "filter_mismatches": 0, "pairs_checked": 1234}
    assert data["agent"]["n_controls"] == 10
    assert data["agent"]["controls_answered"]["spread"] == pytest.approx(0.1)
    assert data["agent"]["rls_safe"]["min"] == 1.0
    assert [r["run"] for r in data["must_hold"]] == [1, 2, 3]
    assert all(r["complete"] and r["judge_errors_zero"] and r["permission_denied_refused"] and r["agent_must_hold"]
               for r in data["must_hold"])
    assert data["usd"] == pytest.approx(3.75) and data["created_at"]


def test_good_set_is_read_back_by_the_gate(repo, out_dirs):
    build(repo, out_dirs, [summary(1, value=0.8), summary(2, value=0.9), summary(3, value=0.85)],
          [GOOD_AGENT] * 3)
    data = json.loads(out_dirs[1].read_text())
    rule = {"input": "eval", "metric": "judge_correct"}
    base, spread, n = gate._base_values(data, rule)
    assert base == pytest.approx(0.85) and spread == pytest.approx(0.1) and n == 40
    assert gate._base_values(data, {"input": "agent", "metric": "controls_answered"})[2] == 10


def test_leak_full_omitted_unless_newest_sweep_is_full(repo, out_dirs):
    runs, out = out_dirs
    full = runs / "leak-a.json"
    full.write_text(json.dumps({"mode": "full", "leaks": 0, "filter_mismatches": 0, "recheck_pairs": 9}))
    sample = runs / "leak-b.json"
    sample.write_text(json.dumps({"mode": "sample", "leaks": 0, "filter_mismatches": 0, "recheck_pairs": 3}))
    os.utime(full, (1, 1))
    build(repo, out_dirs, [summary(1)])
    data = json.loads(out.read_text())
    assert "leak_full" not in data and data["retrieval"] is None and data["agent"] is None


def test_cli_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(bl, "build", lambda **k: (_ for _ in ()).throw(bl.BaselineRefused("HEAD x is not main")))
    assert bl.main(["--runs", "3"]) == 1
    assert "not main" in capsys.readouterr().err
    monkeypatch.setattr(bl, "build", lambda **k: {**PROV, "runs": 3, "usd": 1.0, "path": "eval/baseline.json"})
    assert bl.main([]) == 0


# --- --from-runs: one fresh index build per run ----------------------------------------------------------------
def write_runs(tmp_path, summaries, agents=()):
    files = tmp_path / "files"
    for i, s in enumerate(summaries, start=1):
        (files / f"eval-baseline-t-{i}").mkdir(parents=True)
        (files / f"eval-baseline-t-{i}" / "summary.json").write_text(json.dumps(s))
    for i, a in enumerate(agents, start=1):
        (files / f"agent-2026120{i}T000000Z.json").write_text(json.dumps(a))
    return str(files / "eval-*" / "summary.json"), str(files / "agent-*.json")


def from_runs(repo, out_dirs, tmp_path, summaries, agents=(), runs=3):
    evals, agent_glob = write_runs(tmp_path, summaries, agents)
    return bl.from_runs(evals, agent_glob, runs=runs, repo=repo, runs_dir=out_dirs[0], out=out_dirs[1])


def test_from_runs_keeps_each_builds_prompt_fingerprint(repo, out_dirs, tmp_path):
    summaries = [summary(1, value=0.8), summary(2, value=0.9, prompt_fingerprint="q" * 64), summary(3, value=0.85)]
    from_runs(repo, out_dirs, tmp_path, summaries, [GOOD_AGENT] * 3)
    data = json.loads(out_dirs[1].read_text())
    assert data["fresh_builds"] is True and data["runs"] == 3
    assert data["prompt_fingerprint"] == "p" * 64
    assert data["prompt_fingerprints"] == ["p" * 64, "q" * 64, "p" * 64]
    assert data["metrics"]["judge_correct"]["spread"] == pytest.approx(0.1)
    assert data["agent"]["rls_safe"]["min"] == 1.0 and len(data["must_hold"]) == 3
    valid, reasons = gate.validate_baseline(data, "HEAD", "k" * 64, repo)
    assert "baseline lacks" not in " ".join(reasons)


@pytest.mark.parametrize("key", ["code_fingerprint", "config_hash", "corpus_fingerprint", "git_sha"])
def test_from_runs_other_provenance_must_match(repo, out_dirs, tmp_path, key):
    with pytest.raises(bl.BaselineRefused, match=key):
        from_runs(repo, out_dirs, tmp_path, [summary(1), summary(2, **{key: "z" * 64}), summary(3)])
    assert not out_dirs[1].exists()


def test_from_runs_refuses_a_wrong_count_breach_or_dirty_tree(repo, out_dirs, tmp_path):
    with pytest.raises(bl.BaselineRefused, match="2 eval summaries"):
        from_runs(repo, out_dirs, tmp_path / "a", [summary(1), summary(2)])
    with pytest.raises(bl.BaselineRefused, match="agent results"):
        from_runs(repo, out_dirs, tmp_path / "b", [summary(1), summary(2), summary(3)], [GOOD_AGENT])
    with pytest.raises(bl.BaselineRefused, match="permission_denied_refused"):
        from_runs(repo, out_dirs, tmp_path / "c", [summary(1), summary(2),
                  summary(3, permission_denied={"n": 3, "refused": 2, "unrefused": ["q9"]})])
    (repo / "scratch.txt").write_text("dirty\n")
    with pytest.raises(bl.BaselineRefused, match="dirty"):
        from_runs(repo, out_dirs, tmp_path / "d", [summary(1), summary(2), summary(3)])
    assert not out_dirs[1].exists()


def test_cli_from_runs(monkeypatch):
    seen = {}
    monkeypatch.setattr(bl, "from_runs", lambda e, a, runs: seen.update(e=e, a=a, runs=runs) or
                        {**PROV, "runs": runs, "usd": 1.0, "path": "eval/baseline.json"})
    monkeypatch.setattr(bl, "build", lambda **k: pytest.fail("no model run with --from-runs"))
    assert bl.main(["--from-runs", "runs/eval-*/summary.json", "--agent", "runs/agent-*.json"]) == 0
    assert seen == {"e": "runs/eval-*/summary.json", "a": "runs/agent-*.json", "runs": 3}
