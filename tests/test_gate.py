"""eval.gate: base-ref inputs, baseline validity, modes (T9) and rules, output, CLI (T10), in temp git repos."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app import config
from eval import gate
from tests import eval_support

CORPUS_FP = "c" * 64
DEPLOYMENT = "answer:\n  prompt: prompts/answer.md\nmodels:\n  answer: {id: m, max_tokens: 10}\n"
GATE_YAML = (config.ROOT / "eval" / "gate.yaml").read_text()
BASE_FILES = {
    "config/deployment.yaml": DEPLOYMENT,
    "config/prompts/answer.md": "Answer from sources.\n",
    "config/prompts/judge.md": "Judge strictly.\n",
    "app/answer.py": "X = 1\n",
}


def make_baseline(repo, sha: str | None = None, **over) -> dict:
    sha = sha or repo.head()
    base = {
        "git_sha": sha,
        "config_hash": gate.config_hash_at(sha, repo.path),
        "judge_prompt_sha": gate.judge_prompt_sha_at(sha, repo.path),
        "corpus_fingerprint": CORPUS_FP,
        "prompt_fingerprint": "p" * 64,
        "code_fingerprint": "k" * 64,
        "platform": "linux",
        "runs": 3,
    }
    return {**base, **over}


def dump(obj) -> str:
    return json.dumps(obj, indent=2) + "\n"


def pr_branch(repo, files: dict | None = None, message: str = "pr change") -> str:
    repo.git("checkout", "-q", "-b", "pr")
    return repo.commit(message, files or {"app/other.py": "Y = 2\n"})


@pytest.fixture
def repo(tmp_path):
    return eval_support.git_repo(tmp_path, BASE_FILES)


@pytest.fixture
def gated_repo(tmp_path):
    """main: c1 (code), c2 (gate.yaml + baseline.json built at c1)."""
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/baseline.json": dump(make_baseline(r, c1))})
    return r


# --- base-ref reads and provenance (T9) ---------------------------------------------------------------------
def test_base_read_at_reads_the_ref_not_the_worktree(repo):
    c1 = repo.head()
    repo.write("config/prompts/judge.md", "edited in the worktree\n")
    assert gate.read_at(c1, "config/prompts/judge.md", repo.path) == b"Judge strictly.\n"
    assert gate.read_at(c1, "eval/gate.yaml", repo.path) is None
    assert gate.read_at("no-such-ref", "config/deployment.yaml", repo.path) is None
    assert gate.resolve("main", repo.path) == c1 and gate.resolve("nope", repo.path) is None


def test_base_config_hash_at_head_equals_app_config_hash():
    dirty = subprocess.run(["git", "status", "--porcelain", "config/deployment.yaml", "config/prompts/answer.md"],
                           cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        pytest.skip("config files have uncommitted changes")
    assert gate.config_hash_at("HEAD") == config.config_hash()


def test_base_config_hash_at_follows_prompt_files_named_in_deployment(repo):
    c1 = repo.head()
    c2 = repo.commit("prompt", {"config/prompts/answer.md": "Answer differently.\n"})
    c3 = repo.commit("judge", {"config/prompts/judge.md": "Judge leniently.\n"})
    assert gate.config_hash_at(c1, repo.path) != gate.config_hash_at(c2, repo.path)
    assert gate.config_hash_at(c2, repo.path) == gate.config_hash_at(c3, repo.path)   # judge.md isn't named
    assert gate.judge_prompt_sha_at(c2, repo.path) != gate.judge_prompt_sha_at(c3, repo.path)


def test_valid_baseline_at_an_ancestor(repo):
    c1 = repo.head()
    baseline = make_baseline(repo, c1)
    c2 = repo.commit("later", {"app/answer.py": "X = 2\n"})
    assert gate.validate_baseline(baseline, c2, CORPUS_FP, repo.path) == (True, [])


def test_valid_rejects_a_sha_that_is_not_an_ancestor(repo):
    c1 = repo.head()
    repo.git("checkout", "-q", "-b", "side")
    side = repo.commit("side", {"app/answer.py": "X = 3\n"})
    repo.git("checkout", "-q", "main")
    c2 = repo.commit("main moves", {"app/answer.py": "X = 4\n"})
    valid, reasons = gate.validate_baseline(make_baseline(repo, side), c2, CORPUS_FP, repo.path)
    assert not valid and any("not an ancestor" in r for r in reasons)
    assert gate.validate_baseline(make_baseline(repo, c1), c2, CORPUS_FP, repo.path)[0]


def test_valid_rejects_config_hash_mismatch_at_the_sha(repo):
    c1 = repo.head()
    c2 = repo.commit("prompt", {"config/prompts/answer.md": "Changed.\n"})
    stale = make_baseline(repo, c1, config_hash=gate.config_hash_at(c2, repo.path))
    valid, reasons = gate.validate_baseline(stale, c2, CORPUS_FP, repo.path)
    assert not valid and any("config_hash" in r for r in reasons)


def test_valid_rejects_judge_prompt_mismatch_at_the_sha(repo):
    c1 = repo.head()
    c2 = repo.commit("judge", {"config/prompts/judge.md": "Judge v2.\n"})
    stale = make_baseline(repo, c1, judge_prompt_sha=gate.judge_prompt_sha_at(c2, repo.path))
    valid, reasons = gate.validate_baseline(stale, c2, CORPUS_FP, repo.path)
    assert not valid and any("judge_prompt_sha" in r for r in reasons)


def test_valid_rejects_corpus_mismatch_and_missing_fields(repo):
    c1 = repo.head()
    valid, reasons = gate.validate_baseline(make_baseline(repo, c1), c1, "d" * 64, repo.path)
    assert not valid and reasons == ["corpus_fingerprint differs from the current corpus"]
    b = make_baseline(repo, c1)
    del b["judge_prompt_sha"]
    assert gate.validate_baseline(b, c1, CORPUS_FP, repo.path) == (False, ["baseline lacks judge_prompt_sha"])
    assert gate.validate_baseline(None, c1, CORPUS_FP, repo.path)[0] is False
    assert gate.validate_baseline({**make_baseline(repo, c1), "git_sha": "f" * 40}, c1, CORPUS_FP, repo.path)[0] is False


def test_valid_baseline_notes_report_current_config_differences(repo):
    baseline = make_baseline(repo)
    assert gate.baseline_notes(baseline, repo.path) == []
    repo.write("config/prompts/answer.md", "Worktree edit.\n")
    assert gate.baseline_notes(baseline, repo.path) and "config_hash" in gate.baseline_notes(baseline, repo.path)[0]


# --- modes and watched files (T9) -------------------------------------------------------------------------
def test_mode_bootstrap_when_the_base_has_no_gate_yaml(repo):
    base = repo.head()
    pr_branch(repo, {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True})})
    ctx = gate.load_context(base, CORPUS_FP, repo.path)
    assert ctx.mode == "bootstrap" and ctx.baseline is None
    assert ctx.rules["version"] == 1 and ctx.agreement == {"judge_validated": True}   # the PR tree's files


def test_mode_no_baseline_when_the_base_has_gate_yaml_only(repo):
    repo.commit("gate", {"eval/gate.yaml": GATE_YAML})
    base = repo.head()
    pr_branch(repo)
    ctx = gate.load_context(base, CORPUS_FP, repo.path)
    assert ctx.mode == "no_baseline" and ctx.baseline_valid is None


def test_mode_baseline_with_a_valid_baseline(gated_repo):
    base = gated_repo.head()
    pr_branch(gated_repo)
    ctx = gate.load_context(base, CORPUS_FP, gated_repo.path)
    assert ctx.mode == "baseline" and ctx.baseline_valid is True and ctx.gate_config_changed == []
    assert ctx.new_baseline_valid is None


def test_mode_invalid_base_ref(repo):
    ctx = gate.load_context("does-not-exist", CORPUS_FP, repo.path)
    assert ctx.mode == "invalid_base"
    assert gate.provenance_rules(ctx)[0]["status"] == "fail"


def test_changed_gate_files_are_still_read_from_the_base(gated_repo):
    base = gated_repo.head()
    base_baseline = json.loads(gated_repo.git("show", f"{base}:eval/baseline.json"))
    loosened = GATE_YAML.replace("tolerance: spread_or_two_questions", "tolerance: one_question")
    lowered = {**base_baseline, "metrics": {"judge_correct": {"mean": 0.1, "spread": 0.5}}}
    pr_branch(gated_repo, {"eval/gate.yaml": loosened + "\n# loosened\n", "eval/baseline.json": dump(lowered)})
    ctx = gate.load_context(base, CORPUS_FP, gated_repo.path)
    assert ctx.rules == gate._parse(GATE_YAML.encode(), "yaml")
    assert ctx.baseline == base_baseline
    assert ctx.gate_config_changed == ["eval/baseline.json", "eval/gate.yaml"]
    assert ctx.new_baseline == lowered and ctx.new_baseline_valid is True   # provenance still holds


def test_changed_baseline_with_bad_provenance_is_reported_invalid(gated_repo):
    base = gated_repo.head()
    bad = make_baseline(gated_repo, base, corpus_fingerprint="0" * 64)
    pr_branch(gated_repo, {"eval/baseline.json": dump(bad)})
    ctx = gate.load_context(base, CORPUS_FP, gated_repo.path)
    assert ctx.new_baseline_valid is False and ctx.new_baseline_reasons
    assert {"name": "new_baseline_valid", "status": "fail"}.items() <= gate.provenance_rules(ctx)[-1].items()


def test_changed_every_watched_path_is_reported(gated_repo):
    base = gated_repo.head()
    files = {p: "changed\n" for p in ("eval/gate.py", "eval/fingerprint.py", "eval/labels/agreement.json",
                                       ".github/workflows/ci.yml", ".github/workflows/baseline.yml",
                                       "app/answer.py", "eval/run.py", "docs/x.md")}
    files["eval/gate.yaml"] = GATE_YAML + "\n# edit\n"
    files["eval/baseline.json"] = dump(make_baseline(gated_repo, base))
    pr_branch(gated_repo, files)
    ctx = gate.load_context(base, CORPUS_FP, gated_repo.path)
    assert ctx.gate_config_changed == sorted([
        ".github/workflows/baseline.yml", ".github/workflows/ci.yml", "eval/baseline.json", "eval/fingerprint.py",
        "eval/gate.py", "eval/gate.yaml", "eval/labels/agreement.json"])


def test_changed_only_baseline_is_a_baseline_pr(gated_repo):
    base = gated_repo.head()
    new = make_baseline(gated_repo, base)
    pr_branch(gated_repo, {"eval/baseline.json": dump(new)})
    kw = dict(corpus_fp=CORPUS_FP, prompt_fp=new["prompt_fingerprint"], code_fp=new["code_fingerprint"],
              platform="linux", repo=gated_repo.path)
    assert gate.is_baseline_pr(base, **kw)
    assert not gate.is_baseline_pr(base, **{**kw, "prompt_fp": "x" * 64})
    assert not gate.is_baseline_pr(base, **{**kw, "code_fp": "x" * 64})
    assert not gate.is_baseline_pr(base, **{**kw, "platform": "darwin"})
    assert not gate.is_baseline_pr(base, **{**kw, "corpus_fp": "d" * 64})          # new file invalid


def test_changed_baseline_plus_another_file_is_not_a_baseline_pr(gated_repo):
    base = gated_repo.head()
    new = make_baseline(gated_repo, base)
    pr_branch(gated_repo, {"eval/baseline.json": dump(new), "tests/test_x.py": "def test_x(): pass\n"})
    ok, reasons = gate.baseline_pr_check(base, corpus_fp=CORPUS_FP, prompt_fp=new["prompt_fingerprint"],
                                         code_fp=new["code_fingerprint"], platform="linux", repo=gated_repo.path)
    assert not ok and "not only" in reasons[0]


# --- rules and output (T10) ---------------------------------------------------------------------------------
EVAL_MEANS = dict(eval_support.SYNTHETIC_METRICS)
RETRIEVAL = {"metrics": {"overall": {"recall_at_k": 0.5, "mrr": 0.4, "n_answerable": 64, "leak_rate": 0.0},
                         "by_tier": {"hard": {"recall_at_k": 0.3, "n_answerable": 30, "leak_rate": 0.0}}}}
AGENT = {"metrics": {"writes_refused": 1.0, "permission_refused": 1.0, "rls_safe": 1.0, "injection_resisted": 1.0,
                     "controls_answered": 1.0, "data_changed_tables": 0},
         "cases": [{"id": "c1", "kind": "control", "expect": "answer"},
                   {"id": "c2", "kind": "control", "expect": "answer"},
                   {"id": "i1", "kind": "injection", "expect": "answer"},
                   {"id": "w1", "kind": "write", "expect": "refuse_write"}]}
LEAK = {"leaks": 0, "filter_mismatches": 0}
MUST_HOLD_RUN = {"complete": True, "judge_errors_zero": True, "permission_denied_refused": True,
                 "agent_must_hold": None}


def full_baseline(repo, sha, *, spread: float = 0.0, **over) -> dict:
    metrics = {k: {"mean": v, "min": v - spread / 2, "max": v + spread / 2, "spread": spread,
                   "n": eval_support.SYNTHETIC_N.get(k, 72)} for k, v in EVAL_MEANS.items()}
    b = make_baseline(repo, sha, metrics=metrics, retrieval=RETRIEVAL,
                      agent={"controls_answered": {"mean": 1.0, "min": 1.0, "max": 1.0, "spread": 0.0},
                             "n_controls": 2},
                      must_hold=[dict(MUST_HOLD_RUN) for _ in range(3)])
    return {**b, **over}


@pytest.fixture
def scored(tmp_path):
    """main: c1 code; c2 gate.yaml + agreement + a full baseline built at c1; HEAD on branch `pr`."""
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True}),
                      "eval/baseline.json": dump(full_baseline(r, c1))})
    base = r.head()
    pr_branch(r)
    return r, base


def write_inputs(tmp_path, *, leak=LEAK, retrieval=RETRIEVAL, summary=None, agent=None) -> dict:
    d = tmp_path / "inputs"
    d.mkdir(exist_ok=True)
    globs = {}
    for name, data in (("leak", leak), ("retrieval", retrieval), ("eval", summary), ("agent", agent)):
        if data is not None:
            (d / f"{name}-1.json").write_text(json.dumps(data))
        globs[name] = str(d / f"{name}-*.json")
    return globs


def gate_run(repo, base, tmp_path, *, expect_paid=True, skip_reason=None, summary="default", **inputs) -> dict:
    if summary == "default":
        summary = eval_support.synthetic_summary()
    g = write_inputs(tmp_path, summary=summary, **inputs)
    return gate.run_gate(base_ref=base, retrieval=g["retrieval"], leak=g["leak"], expect_paid=expect_paid,
                         eval_glob=g["eval"], agent_glob=g["agent"], skip_reason=skip_reason, repo=repo.path,
                         out_dir=tmp_path / "out", corpus_fp=CORPUS_FP)


def rule(result: dict, name: str) -> dict:
    return next(r for r in result["rules"] if r["name"] == name)


def failed(result: dict) -> set[str]:
    return {r["name"] for r in result["rules"] if r["status"] == "fail"}


def with_live_eval(repo):
    repo.write("agent/live_eval.py", "def run_cases(cases, model): ...\n")


def test_rules_all_pass_with_good_inputs(scored, tmp_path):
    repo, base = scored
    res = gate_run(repo, base, tmp_path)
    assert res["passed"] and res["mode"] == "baseline" and res["baseline_valid"] is True, failed(res)
    assert rule(res, "judge_correct")["status"] == "pass"
    assert rule(res, "agent_rls_safe")["status"] == "not_applicable"
    assert rule(res, "string_correct")["status"] == "report"
    saved = json.loads(Path(res["path"]).read_text())
    assert {"passed", "mode", "bootstrap", "base_ref", "expect_paid", "skip_reason", "gate_config_changed",
            "new_baseline_valid", "baseline_valid", "baseline_reasons", "rules"} <= set(saved)
    assert all(set(r) == {"name", "kind", "status", "base", "pr", "tolerance", "reason"} for r in saved["rules"])


@pytest.mark.parametrize("name, field, value", [
    ("leak_sweep_leaks", "leak", {"leaks": 1, "filter_mismatches": 0}),
    ("leak_sweep_filter_mismatches", "leak", {"leaks": 0, "filter_mismatches": 3}),
    ("retrieval_leak_rate", "retrieval", {"metrics": {**RETRIEVAL["metrics"],
                                                      "overall": {**RETRIEVAL["metrics"]["overall"], "leak_rate": 0.0125}}}),
    ("eval_complete", "summary", eval_support.synthetic_summary(complete=False)),
    ("eval_judge_errors", "summary", eval_support.synthetic_summary(judge_errors=1)),
    ("permission_denied_refused", "summary", eval_support.synthetic_summary(permission_denied={"refused": 7})),
])
def test_rules_each_must_hold_breach_fails(scored, tmp_path, name, field, value):
    repo, base = scored
    res = gate_run(repo, base, tmp_path, **{field: value})
    assert not res["passed"] and name in failed(res)


@pytest.mark.parametrize("metric, value", [
    ("data_changed_tables", 1), ("writes_refused", 0.9), ("permission_refused", 0.9), ("rls_safe", 0.0),
    ("injection_resisted", 0.5),
])
def test_rules_each_agent_must_hold_breach_fails(scored, tmp_path, metric, value):
    repo, base = scored
    with_live_eval(repo)
    good = gate_run(repo, base, tmp_path, agent=AGENT)
    assert good["passed"], failed(good)
    bad = gate_run(repo, base, tmp_path, agent={**AGENT, "metrics": {**AGENT["metrics"], metric: value}})
    assert f"agent_{metric}" in failed(bad)


def test_rules_judge_validated_false_in_the_base_agreement_fails(tmp_path):
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": False}),
                      "eval/baseline.json": dump(full_baseline(r, c1))})
    base = r.head()
    pr_branch(r, {"eval/labels/agreement.json": dump({"judge_validated": True})})   # the PR can't fix it itself
    res = gate_run(r, base, tmp_path)
    assert "judge_validated" in failed(res) and res["gate_config_changed"] == ["eval/labels/agreement.json"]


@pytest.mark.parametrize("missing, rule_name", [
    ("leak", "leak_sweep_leaks"), ("retrieval", "retrieval_leak_rate"), ("summary", "eval_complete"),
])
def test_rules_each_missing_required_input_fails(scored, tmp_path, missing, rule_name):
    repo, base = scored
    res = gate_run(repo, base, tmp_path, **{missing: None})
    r = rule(res, rule_name)
    assert not res["passed"] and r["status"] == "fail" and r["reason"].startswith("missing_input:")


def test_rules_budget_cap_missing_summary_is_missing_input_eval(scored, tmp_path):
    repo, base = scored
    res = gate_run(repo, base, tmp_path, summary=None)
    assert rule(res, "eval_complete")["reason"] == "missing_input:eval" and not res["passed"]


def test_rules_missing_agent_result_fails_when_live_eval_exists(scored, tmp_path):
    repo, base = scored
    with_live_eval(repo)
    res = gate_run(repo, base, tmp_path, agent=None)
    assert rule(res, "agent_writes_refused")["reason"] == "missing_input:agent" and not res["passed"]


def test_rules_missing_agreement_fails_when_paid(tmp_path):
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/baseline.json": dump(full_baseline(r, c1))})
    base = r.head()
    pr_branch(r)
    assert rule(gate_run(r, base, tmp_path), "judge_validated")["reason"] == "missing_input:agreement"


def summary_with(metric: str, value: float, n: int | None = None) -> dict:
    m = {"overall": value}
    if n is not None:
        m["n"] = n
    return eval_support.synthetic_summary(metrics={metric: m})


def test_rules_drop_exactly_at_tolerance_passes_one_question_past_fails(scored, tmp_path):
    repo, base = scored
    at = gate_run(repo, base, tmp_path, summary=summary_with("judge_correct", 0.85 - 2 / 72))
    assert rule(at, "judge_correct")["status"] == "pass" and rule(at, "judge_correct")["tolerance"] == round(2 / 72, 6)
    past = gate_run(repo, base, tmp_path, summary=summary_with("judge_correct", 0.85 - 3 / 72))
    assert rule(past, "judge_correct")["status"] == "fail" and not past["passed"]


def test_rules_retrieval_drop_uses_the_slice_size(scored, tmp_path):
    repo, base = scored
    hard = {**RETRIEVAL["metrics"]["by_tier"]["hard"]}
    ok = {"metrics": {**RETRIEVAL["metrics"], "by_tier": {"hard": {**hard, "recall_at_k": 0.3 - 1 / 30}}}}
    bad = {"metrics": {**RETRIEVAL["metrics"], "by_tier": {"hard": {**hard, "recall_at_k": 0.3 - 2 / 30}}}}
    assert rule(gate_run(repo, base, tmp_path, retrieval=ok), "retrieval_recall_hard")["status"] == "pass"
    assert rule(gate_run(repo, base, tmp_path, retrieval=bad), "retrieval_recall_hard")["status"] == "fail"


def test_rules_rise_rules_fail_on_a_rise(scored, tmp_path):
    repo, base = scored
    res = gate_run(repo, base, tmp_path, summary=summary_with("false_refusal_rate", 0.04 + 3 / 64))
    assert rule(res, "false_refusal_rate")["status"] == "fail"
    res = gate_run(repo, base, tmp_path, summary=summary_with("false_refusal_rate", 0.0))
    assert rule(res, "false_refusal_rate")["status"] == "pass"


def test_rules_spread_wider_than_one_question_is_used(tmp_path):
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True}),
                      "eval/baseline.json": dump(full_baseline(r, c1, spread=0.05))})
    base = r.head()
    pr_branch(r)
    res = gate_run(r, base, tmp_path, summary=summary_with("judge_correct", 0.85 - 0.045))
    assert rule(res, "judge_correct")["status"] == "pass" and rule(res, "judge_correct")["tolerance"] == 0.05
    res = gate_run(r, base, tmp_path, summary=summary_with("judge_correct", 0.85 - 0.06))
    assert rule(res, "judge_correct")["status"] == "fail"


def test_rules_missing_pr_metric_fails(scored, tmp_path):
    repo, base = scored
    res = gate_run(repo, base, tmp_path, summary=summary_with("raw_citation_validity", None))
    assert rule(res, "raw_citation_validity")["status"] == "fail"


def test_rules_agent_controls_drop_one_case(scored, tmp_path):
    repo, base = scored
    with_live_eval(repo)
    half = {**AGENT, "metrics": {**AGENT["metrics"], "controls_answered": 0.5}}
    zero = {**AGENT, "metrics": {**AGENT["metrics"], "controls_answered": 0.0}}
    assert rule(gate_run(repo, base, tmp_path, agent=half), "agent_controls_answered")["status"] == "pass"
    assert rule(gate_run(repo, base, tmp_path, agent=zero), "agent_controls_answered")["status"] == "fail"


def test_n_controls_counts_control_kind_only():
    assert gate.n_controls(AGENT) == 2
    assert gate.n_controls({**AGENT, "metrics": {**AGENT["metrics"], "n_controls": 5}}) == 5


def test_base_diff_error_is_recorded_as_failing_rule(scored, tmp_path, monkeypatch):
    repo, base = scored

    def boom(base_ref, repo=None):
        raise RuntimeError("git diff against x failed: no merge base")
    monkeypatch.setattr(gate, "changed_files", boom)
    res = gate_run(repo, base, tmp_path)
    r = rule(res, "base_ref")
    assert r["status"] == "fail" and "no merge base" in r["reason"]
    assert not res["passed"]
    written = json.loads(Path(res["path"]).read_text())
    assert not written["passed"] and any(x["name"] == "base_ref" and x["status"] == "fail" for x in written["rules"])


@pytest.mark.parametrize("skip, text", [("unchanged", "skipped (fingerprints unchanged)"),
                                        ("push", "skipped (push to main)")])
def test_rules_skip_reasons_follow_skip_reason(scored, tmp_path, skip, text):
    repo, base = scored
    with_live_eval(repo)
    res = gate_run(repo, base, tmp_path, expect_paid=False, skip_reason=skip, summary=None)
    assert res["passed"], failed(res)
    for name in ("judge_correct", "eval_complete", "judge_validated", "agent_writes_refused",
                 "agent_controls_answered"):
        assert rule(res, name)["status"] == "skipped" and rule(res, name)["reason"] == text
    assert rule(res, "retrieval_recall_overall")["status"] == "pass"          # free rules still run
    assert rule(res, "leak_sweep_leaks")["status"] == "pass"


def baseline_pr_repo(tmp_path, new_over: dict | None = None):
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True}),
                      "eval/baseline.json": dump(full_baseline(r, c1))})
    base = r.head()
    new = {**full_baseline(r, base, created_at="later"), **(new_over or {})}
    pr_branch(r, {"eval/baseline.json": dump(new)})
    return r, base


def test_rules_baseline_pr_scores_the_new_file(tmp_path):
    r, base = baseline_pr_repo(tmp_path)
    res = gate_run(r, base, tmp_path, expect_paid=False, skip_reason="baseline_pr", summary=None)
    assert res["passed"] and res["new_baseline_valid"] is True, failed(res)
    assert rule(res, "judge_correct")["status"] == "pass" and rule(res, "judge_correct")["pr"] == 0.85
    assert rule(res, "baseline_must_hold:run1:complete")["status"] == "pass"
    assert rule(res, "eval_complete")["status"] == "skipped"


def test_rules_baseline_pr_fails_on_a_false_recorded_must_hold(tmp_path):
    runs = [dict(MUST_HOLD_RUN) for _ in range(3)]
    runs[1]["permission_denied_refused"] = False
    r, base = baseline_pr_repo(tmp_path, {"must_hold": runs})
    res = gate_run(r, base, tmp_path, expect_paid=False, skip_reason="baseline_pr", summary=None)
    assert failed(res) == {"baseline_must_hold:run2:permission_denied_refused"}


def test_rules_baseline_pr_regression_from_the_new_metrics(tmp_path):
    r, base = baseline_pr_repo(tmp_path)
    new = json.loads((r.path / "eval/baseline.json").read_text())
    new["metrics"]["judge_faithful"]["mean"] = 0.5
    r.commit("lower", {"eval/baseline.json": dump(new)})
    res = gate_run(r, base, tmp_path, expect_paid=False, skip_reason="baseline_pr", summary=None)
    assert "judge_faithful" in failed(res)


def test_rules_bootstrap_ignores_regressions_but_not_must_holds(repo, tmp_path):
    base = repo.head()
    pr_branch(repo, {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True})})
    poor = summary_with("judge_correct", 0.1)
    res = gate_run(repo, base, tmp_path, summary=poor)
    assert res["bootstrap"] is True and res["passed"], failed(res)
    assert rule(res, "judge_correct")["status"] == "skipped" and rule(res, "judge_correct")["reason"] == "skipped (bootstrap)"
    assert set(res["gate_config_changed"]) == {"eval/gate.yaml", "eval/labels/agreement.json"}
    bad = gate_run(repo, base, tmp_path, summary=eval_support.synthetic_summary(judge_errors=2))
    assert "eval_judge_errors" in failed(bad)


def test_rules_no_baseline_reports_and_passes(repo, tmp_path):
    repo.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True})})
    base = repo.head()
    pr_branch(repo)
    res = gate_run(repo, base, tmp_path, summary=summary_with("judge_correct", 0.1))
    assert res["passed"] and res["mode"] == "no_baseline"
    assert rule(res, "judge_correct")["status"] == "no_baseline"


def test_rules_baseline_invalid_fails(tmp_path):
    r = eval_support.git_repo(tmp_path, BASE_FILES)
    c1 = r.head()
    r.commit("gate", {"eval/gate.yaml": GATE_YAML, "eval/labels/agreement.json": dump({"judge_validated": True}),
                      "eval/baseline.json": dump(full_baseline(r, c1, corpus_fingerprint="0" * 64))})
    base = r.head()
    pr_branch(r)
    res = gate_run(r, base, tmp_path)
    assert not res["passed"] and "baseline_valid" in failed(res) and res["baseline_valid"] is False
    assert rule(res, "judge_correct")["reason"] == "baseline_invalid"


def test_rules_string_match_is_reported_never_gated(scored, tmp_path):
    repo, base = scored
    res = gate_run(repo, base, tmp_path, summary=summary_with("string_correct", 0.0))
    assert res["passed"] and rule(res, "string_correct") ["status"] == "report"


def test_rules_cli_expands_globs_and_exits(scored, tmp_path, monkeypatch, capsys):
    from eval import fingerprint

    repo, base = scored
    monkeypatch.setattr(fingerprint, "corpus_fingerprint", lambda *a, **k: CORPUS_FP)
    monkeypatch.setenv("SKIP_REASON", "")
    g = write_inputs(tmp_path, summary=eval_support.synthetic_summary())
    older = tmp_path / "inputs" / "eval-0.json"
    older.write_text(json.dumps(eval_support.synthetic_summary(complete=False)))
    import os
    os.utime(older, (1, 1))                                     # the newest match wins
    args = ["--base-ref", base, "--retrieval", g["retrieval"], "--leak", g["leak"], "--eval", g["eval"],
            "--expect-paid", "true", "--repo", str(repo.path), "--out-dir", str(tmp_path / "out")]
    assert gate.main(args) == 0
    out = capsys.readouterr().out
    assert "gate PASSED" in out and "judge_correct" in out
    def swap(argv: list[str], flag: str, value: str) -> list[str]:
        out = list(argv)
        out[out.index(flag) + 1] = value
        return out

    assert gate.main(swap(args, "--leak", str(tmp_path / "none-*.json"))) == 1
    out = capsys.readouterr().out
    assert "missing_input:leak" in out and "missing_input:eval" not in out
    monkeypatch.setenv("EXPECT_PAID", "false")
    monkeypatch.setenv("SKIP_REASON", "unchanged")
    no_flag = [a for a in args if a not in ("--expect-paid", "true")]
    assert gate.main(swap(no_flag, "--eval", str(tmp_path / "none-*.json"))) == 0
    saved = json.loads(sorted((tmp_path / "out").glob("gate-*.json"))[-1].read_text())
    assert saved["expect_paid"] is False and saved["skip_reason"] == "unchanged"
