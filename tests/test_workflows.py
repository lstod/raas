""".github/workflows/ci.yml and baseline.yml against spec §4 CI and §4 Baseline (AC-10, AC-11)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from scripts import ci_scope

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PATHS = ["**", "!**/*.md", "!docs/**", "!.tollpoint/**", "config/**", "eval/**"]
CACHE_KEY = "emb-${{ hashFiles('corpus/**', 'config/deployment.yaml', 'indexer/chunking.py') }}"
SKIP_IMPORT = "scripts.embedding_cache import --skip-mismatched"
BUILD = ["corpus.generate --check", "corpus.generate", "app.db migrate", SKIP_IMPORT, "indexer.run",
         "scripts.embedding_cache export"]
LEAK_FULL_EVIDENCE = ROOT / "docs" / "evidence" / "leak-sweep-full.json"
IN_SCOPE = "steps.scope.outputs.docs_only != 'true'"


def load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def triggers(wf: dict) -> dict:
    return wf.get("on", wf.get(True))                               # YAML 1.1 reads `on` as True


@pytest.fixture(scope="module")
def ci() -> dict:
    return load("ci.yml")


@pytest.fixture(scope="module")
def baseline() -> dict:
    return load("baseline.yml")


def job(wf: dict) -> dict:
    assert len(wf["jobs"]) == 1
    return next(iter(wf["jobs"].values()))


def steps(wf: dict) -> list[dict]:
    return job(wf)["steps"]


def find(wf: dict, *, name: str | None = None, uses: str | None = None, run: str | None = None) -> tuple[int, dict]:
    for i, s in enumerate(steps(wf)):
        if name is not None and s.get("name") == name:
            return i, s
        if uses is not None and s.get("uses", "").startswith(uses):
            return i, s
        if run is not None and re.search(rf"python -m {re.escape(run)}(\s|$)", s.get("run", "")):
            return i, s
    raise AssertionError(f"no step with name={name} uses={uses} run={run}")


def find_line(wf: dict, command: str) -> int:
    """Index of the step with a script line that is exactly `uv run python -m <command>`."""
    for i, s in enumerate(steps(wf)):
        if f"uv run python -m {command}" in (line.strip() for line in s.get("run", "").splitlines()):
            return i
    raise AssertionError(f"no step runs `{command}`")


def upload(wf: dict, artifact: str) -> dict:
    hits = [s for s in steps(wf) if s.get("uses", "").startswith("actions/upload-artifact")
            and s["with"]["name"] == artifact]
    assert len(hits) == 1, artifact
    return hits[0]


# --- rules for both files ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["ci.yml", "baseline.yml"])
def test_untrusted_strings_reach_scripts_only_through_env(name):
    wf = load(name)
    for s in steps(wf):
        assert "${{" not in s.get("run", ""), s.get("name")
        assert "ANTHROPIC_API_KEY" not in s.get("run", "")
    assert "ANTHROPIC_API_KEY" not in json.dumps(job(wf).get("env", {}))
    keyed = [s for s in steps(wf) if "ANTHROPIC_API_KEY" in (s.get("env") or {})]
    assert keyed and all(s["env"]["ANTHROPIC_API_KEY"] == "${{ secrets.ANTHROPIC_API_KEY }}" for s in keyed)
    assert "secrets." not in json.dumps([s for s in steps(wf) if s not in keyed])


@pytest.mark.parametrize("name", ["ci.yml", "baseline.yml"])
def test_build_steps_caches_secrets_ledger_and_seed(name):
    wf = load(name)
    assert wf["permissions"] == {"contents": "read"}
    j = job(wf)
    pg = j["services"]["postgres"]
    assert pg["image"] == "pgvector/pgvector:pg17" and pg["ports"] == ["5435:5432"]
    assert j["env"]["DATABASE_URL"].endswith("@localhost:5435/raas")
    _, checkout = find(wf, uses="actions/checkout")
    assert checkout["with"]["fetch-depth"] == 0
    _, uv = find(wf, uses="astral-sh/setup-uv")
    assert uv["with"]["enable-cache"] is True
    assert any(s.get("run", "").strip() == "uv sync --locked" for s in steps(wf))

    i_restore, restore = find(wf, uses="actions/cache/restore")
    assert restore["with"]["key"] == CACHE_KEY and restore["with"]["restore-keys"] == "emb-"
    cached = restore["with"]["path"].split()
    assert ".cache/embeddings.npz" in cached and ".cache/fastembed" in cached
    assert j["env"]["FASTEMBED_CACHE_PATH"].endswith("/.cache/fastembed")

    order = [find_line(wf, step) for step in BUILD]
    assert order == sorted(order) and len(set(order)) == len(order) and order[0] > i_restore
    i_save, save = find(wf, uses="actions/cache/save")
    assert i_save == order[-1] + 1                                   # right after the export
    assert save["with"]["path"] == restore["with"]["path"]
    assert save["with"]["key"] == "${{ steps.emb.outputs.cache-primary-key }}"

    i_sec, secrets = find(wf, name="per-run app secrets")
    script = secrets["run"]
    for needle in ("RAAS_TOKEN_SECRET", "RAAS_SQL_SECRET", "openssl rand -hex 32", "::add-mask::", '"$GITHUB_ENV"'):
        assert needle in script
    i_ledger, ledger = find(wf, name="cost ledger")
    assert "touch runs/costs.jsonl" in ledger["run"]
    i_seed, seed = find(wf, name="biz.seed")
    assert "if [ -f biz/seed.py ]; then" in seed["run"] and "python -m biz.seed" in seed["run"]
    assert i_save < i_sec < i_ledger < i_seed

    costs = upload(wf, "costs")
    assert costs["if"] in ("always()", f"always() && {IN_SCOPE}") and costs["with"]["path"] == "runs/costs.jsonl"


@pytest.mark.parametrize("name", ["ci.yml", "baseline.yml"])
def test_only_the_first_cache_import_skips_a_mismatched_file(name):
    """A restored cache of another embedder (the `emb-` fallback) is skipped, so CI embeds cold; any other
    import, like baseline.yml's import of build 1's own export, still refuses a mismatch."""
    wf = load(name)
    lines = [line.strip() for s in steps(wf) for line in s.get("run", "").splitlines()]
    imports = [line for line in lines if line.startswith("uv run python -m scripts.embedding_cache import")]
    assert imports[0] == f"uv run python -m {SKIP_IMPORT}"
    assert all("--skip-mismatched" not in line for line in imports[1:])
    assert (WORKFLOWS / name).read_text().count("--skip-mismatched") == 1


# --- ci.yml ----------------------------------------------------------------------------------------------------
def test_ci_triggers_concurrency_and_job(ci):
    on = triggers(ci)
    assert set(on) == {"pull_request", "push"}
    assert not on["pull_request"]                                    # every PR reports the required check
    assert on["push"]["paths"] == PATHS
    assert on["push"]["branches"] == ["main"]
    assert ci["concurrency"] == {"group": "ci-${{ github.ref }}", "cancel-in-progress": True}
    assert list(ci["jobs"]) == ["gate"] and ci["jobs"]["gate"]["timeout-minutes"] == 40
    assert ci["jobs"]["gate"]["env"]["BASE_REF"] == \
        "${{ github.event_name == 'push' && github.event.before || 'HEAD^1' }}"


def test_ci_scope_step_gates_every_later_step(ci):
    i_checkout, _ = find(ci, uses="actions/checkout")
    i_scope, scope = find(ci, name="scope")
    assert i_scope == i_checkout + 1 and scope["id"] == "scope"
    assert scope["run"].strip() == 'python3 -m scripts.ci_scope --base-ref "$BASE_REF" --event "$EVENT_NAME"'
    assert scope["env"] == {"EVENT_NAME": "${{ github.event_name }}"}
    assert "if" not in scope and "continue-on-error" not in scope
    for s in steps(ci)[i_scope + 1:]:
        assert IN_SCOPE in s.get("if", ""), s.get("name", s.get("uses"))


def test_ci_scope_patterns_match_the_push_filter(ci):
    assert list(ci_scope.PATTERNS) == triggers(ci)["push"]["paths"] == PATHS


def test_ci_free_checks_in_order(ci):
    i_seed, _ = find(ci, name="biz.seed")
    i_pytest, pytest_step = find(ci, name="pytest")
    assert pytest_step["run"].strip() == "uv run pytest -q"
    i_leak, leak = find(ci, run="eval.leak_sweep")
    assert "--sample 300" in leak["run"] and "seed=7" in leak["run"] and '"${SHA:0:8}"' in leak["run"]
    assert leak["env"] == {"EVENT_NAME": "${{ github.event_name }}", "SHA": "${{ github.sha }}"}
    i_ret, _ = find(ci, run="eval.retrieval")
    i_fp, fp = find(ci, run="eval.fingerprint")
    assert i_seed < i_pytest < i_leak < i_ret < i_fp
    assert fp["id"] == "fp" and fp["continue-on-error"] is True
    assert '--ci --base-ref "$BASE_REF"' in fp["run"]


def test_ci_paid_step(ci):
    i_fp, _ = find(ci, run="eval.fingerprint")
    i_paid, paid = find(ci, run="eval.run")
    assert i_paid == i_fp + 1
    assert paid["if"] == f"{IN_SCOPE} && steps.fp.outputs.paid != 'false'" and paid["continue-on-error"] is True
    assert "--model real --judge real --max-usd 1.5" in paid["run"]
    assert "if [ -f agent/live_eval.py ]; then" in paid["run"] and "agent.live_eval --max-usd 0.3" in paid["run"]


def test_ci_gate_last_with_env_and_artifacts(ci):
    i_gate, gate = find(ci, name="eval.gate")
    assert gate["if"] == f"${{{{ !cancelled() && {IN_SCOPE} }}}}"
    assert gate["env"] == {"EXPECT_PAID": "${{ steps.fp.outputs.paid || 'true' }}",
                           "SKIP_REASON": "${{ steps.fp.outputs.skip_reason }}"}
    for needle in ('--base-ref "$BASE_REF"', "--retrieval 'runs/retrieval-*.json'", "--leak 'runs/leak-*.json'",
                   "--eval 'runs/eval-*/summary.json'", "--agent 'runs/agent-*.json'"):
        assert needle in gate["run"]
    after = steps(ci)[i_gate + 1:]
    assert all(s.get("uses", "").startswith("actions/upload-artifact") and s["if"] == f"always() && {IN_SCOPE}"
               for s in after)
    assert all("run" not in s for s in after)                        # the gate is the last step that runs code
    results = upload(ci, "gate-results")
    assert results["with"]["path"].split() == ["runs/gate-*.json", "runs/eval-*/summary.json",
                                               "runs/eval-*/results.jsonl", "runs/retrieval-*.json",
                                               "runs/leak-*.json", "runs/agent-*.json"]
    i_costs = steps(ci).index(upload(ci, "costs"))
    assert find(ci, run="eval.run")[0] < i_costs < i_gate


# --- baseline.yml ----------------------------------------------------------------------------------------------
def test_baseline_trigger_checkout_and_job(baseline):
    assert set(triggers(baseline)) == {"workflow_dispatch"}
    assert job(baseline)["timeout-minutes"] == 75
    _, checkout = find(baseline, uses="actions/checkout")
    assert checkout["with"] == {"ref": "main", "fetch-depth": 0}
    assert baseline["concurrency"]["cancel-in-progress"] is False


def test_baseline_steps_and_artifacts(baseline):
    i_seed, _ = find(baseline, name="biz.seed")
    i_ret, _ = find(baseline, run="eval.retrieval")
    i_paid, paid = find(baseline, name="paid runs, one fresh index build each")
    i_base, base = find(baseline, run="eval.baseline")
    assert i_seed < i_ret < i_paid < i_base
    assert paid["env"] == {"ANTHROPIC_API_KEY": "${{ secrets.ANTHROPIC_API_KEY }}"} and "env" not in base
    script = [line.strip() for line in paid["run"].splitlines()]
    assert "for i in 1 2 3; do" in script and 'if [ "$i" -gt 1 ]; then' in script
    rebuild = script[script.index('if [ "$i" -gt 1 ]; then') + 1:script.index("fi")]
    assert rebuild == ["uv run python -m scripts.fresh_db", "uv run python -m scripts.embedding_cache import",
                       "uv run python -m indexer.run", "uv run python -m biz.seed"]
    assert any(line.startswith("uv run python -m eval.run --model real --judge real --max-usd 1.5 --run-id "
                               '"baseline-$stamp-$i"') for line in script)
    assert any(line.startswith("uv run python -m agent.live_eval --max-usd 0.3") for line in script)
    assert base["run"].split() == ["uv", "run", "python", "-m", "eval.baseline", "--runs", "3", "--from-runs",
                                   "'runs/eval-baseline-*/summary.json'", "--agent", "'runs/agent-*.json'"]
    art = upload(baseline, "baseline")
    assert art["if"] == "always()" and art["with"]["path"] == "eval/baseline.json"
    assert steps(baseline).index(art) > i_base
    results = upload(baseline, "baseline-results")
    assert results["if"] == "always()"
    assert results["with"]["path"].split() == ["runs/eval-*/summary.json", "runs/eval-*/results.jsonl",
                                               "runs/agent-*.json"]


def full_sweep_step(wf: dict) -> dict | None:
    hits = [s for s in steps(wf) if re.search(r"python -m eval\.leak_sweep\b.*--full", s.get("run", ""))]
    assert len(hits) <= 1
    return hits[0] if hits else None


def test_baseline_full_leak_sweep_is_bounded(baseline):
    step = full_sweep_step(baseline)
    if step is None:
        pytest.skip("no full leak sweep step")
    assert step["timeout-minutes"] == 45 and step["continue-on-error"] is True
    assert steps(baseline).index(step) < find(baseline, name="paid runs, one fresh index build each")[0]


def test_baseline_full_leak_sweep_matches_the_timing_rule(baseline):
    if not LEAK_FULL_EVIDENCE.exists():
        pytest.skip("docs/evidence/leak-sweep-full.json not on this branch yet")
    seconds = json.loads(LEAK_FULL_EVIDENCE.read_text())["seconds"]
    assert (full_sweep_step(baseline) is not None) == (seconds < 1320)


# --- README ------------------------------------------------------------------------------------------------------
def test_readme_release_gate_section():
    text = (ROOT / "README.md").read_text()
    section = text.split("## Release gate", 1)[1].split("\n## ", 1)[0]
    for needle in ("base ref", "baseline.yml", "prompt_fingerprint", "code_fingerprint", "required", "review"):
        assert needle in section
