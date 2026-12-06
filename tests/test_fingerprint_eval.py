"""Eval fingerprints (spec §4 Fingerprints, AC-8) and the eval scaffolding they rest on."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from app import config
from eval import fingerprint as fpmod
from eval.common import SourceMissing, SourceTruth, load_questions, provenance, require_source
from tests import eval_support
from tests.sourcegen import make_source


# --- scaffolding --------------------------------------------------------------------------------------
@pytest.fixture
def mini_source(tmp_path) -> Path:
    src = tmp_path / "source"
    make_source(src, **eval_support.MINI_SOURCE)
    return src


@pytest.mark.parametrize("missing", ["directory.json", "_plants.json"])
def test_corpus_source_preflight_rejects_a_dir_missing_a_required_file(mini_source, missing, capsys):
    (mini_source / missing).unlink()
    with pytest.raises(SourceMissing) as exc:
        require_source(mini_source)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert str(mini_source) in err and missing in err


def test_corpus_source_preflight_accepts_a_complete_dir_and_honours_the_env(mini_source, monkeypatch):
    assert require_source(mini_source) == mini_source
    monkeypatch.setenv("RAAS_SOURCE_DIR", str(mini_source))
    assert require_source(None) == mini_source


def test_corpus_source_preflight_rejects_an_empty_dir(tmp_path):
    with pytest.raises(SourceMissing):
        require_source(tmp_path)


@pytest.mark.parametrize("app_db, suffix", [
    ("raas_test_app_e1", "_e1"), ("raas_test_app", ""), ("other_db", "_other_db"),
])
def test_db_suffix_follows_raas_test_app_db(monkeypatch, app_db, suffix):
    monkeypatch.setenv("RAAS_TEST_APP_DB", app_db)
    assert eval_support.test_db_suffix() == suffix
    assert eval_support.test_db_name("eval") == f"raas_test_eval{suffix}"
    assert eval_support.test_db_name("fp_a") == f"raas_test_fp_a{suffix}"


def test_db_suffix_defaults_to_empty(monkeypatch):
    monkeypatch.delenv("RAAS_TEST_APP_DB", raising=False)
    assert eval_support.test_db_suffix() == ""


def test_mini_questions_match_the_sourcegen_tree(mini_source):
    truth = SourceTruth(mini_source)
    qs = eval_support.mini_questions()
    keys = set(load_questions()[0])
    assert all(set(q) == keys for q in qs)
    assert {q["category"] for q in qs} == {q["category"] for q in load_questions()}
    for q in qs:
        for doc in q["gold_docs"]:
            assert doc in truth.meta, (q["id"], doc)
        if q["category"] == "permission_denied":
            assert not any(truth.can_open(q["asker"], d) for d in q["gold_docs"]), q["id"]
        elif not q["expect_refusal"]:
            assert all(truth.can_open(q["asker"], d) for d in q["gold_docs"]), q["id"]
    assert not any(truth.can_open("u010", d) for d in truth.meta)
    sup = next(q for q in qs if q["category"] == "superseded")
    assert truth.superseded_docs(sup["gold_docs"][0]) == sup["forbidden"]


def test_source_truth_reads_acl_nesting_and_supersedes_chains(mini_source):
    truth = SourceTruth(mini_source)
    assert truth.can_open("u003", "FIN-00005")          # grp-finance-ap directly
    assert not truth.can_open("u001", "FIN-00005")      # grp-finance is the parent, not a member of -ap
    assert truth.can_open("u001", "FIN-00003")          # grp-proj-atlas
    assert not truth.can_open("u003", "FIN-00003")
    assert truth.can_open("u003", "FIN-00004")          # grp-finance-ap -> grp-finance -> grp-all-staff
    assert not truth.can_open("u003", "NOPE-00001")     # unknown doc fails closed
    assert truth.superseded_docs("FIN-00002") == ["FIN-00001"]
    assert truth.superseded_docs("FIN-00001") == []
    side = mini_source / "sharepoint" / "finance" / "policies" / "fin-00001.md.meta.json"
    meta = json.loads(side.read_text())
    meta["supersedes"] = "FIN-00002"                    # a cycle must not loop
    side.write_text(json.dumps(meta))
    assert SourceTruth(mini_source).superseded_docs("FIN-00002") == ["FIN-00001"]


def test_provenance_records_every_field(mini_source):
    p = provenance("postgresql://u:p@localhost:5435/raas_x?sslmode=disable", mini_source, "hash")
    assert set(p) == {"git_sha", "config_hash", "host", "embedder", "database", "source_dir"}
    assert p["database"] == "raas_x" and p["embedder"] == "hash" and p["source_dir"] == str(mini_source)
    assert p["config_hash"] == config.config_hash() and isinstance(p["host"], dict)


def test_build_index_uses_the_suffixed_database_and_serves_the_mini_questions(tmp_path, hash_query_embedder):
    from app import db
    from app.retrieval import search_permitted

    built = eval_support.build_index("eval", tmp_path)
    try:
        assert built.database == eval_support.test_db_name("eval")
        assert built.url.endswith("/" + built.database)
        with db.connect(built.url) as conn:
            assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 16
            for q in eval_support.mini_questions():
                hits = search_permitted(q["asker"], q["question"], 8, conn=conn, source_dir=str(built.source))
                docs = {h.doc_id for h in hits}
                if q["asker"] == "u010":
                    assert not hits
                elif q["category"] == "permission_denied":
                    assert hits and not docs & set(q["gold_docs"]), q["id"]
                elif q["gold_docs"]:
                    assert set(q["gold_docs"]) <= docs, (q["id"], docs)
    finally:
        eval_support.drop_index("eval")


def test_git_repo_and_synthetic_summary_helpers(tmp_path):
    repo = eval_support.git_repo(tmp_path, {"a.txt": "1"})
    first = repo.head()
    second = repo.commit("two", {"a.txt": "2"})
    assert first != second and repo.git("rev-parse", "--abbrev-ref", "HEAD") == "main"
    s = eval_support.synthetic_summary(complete=False, metrics={"judge_correct": {"overall": 0.5}})
    assert s["complete"] is False and s["metrics"]["judge_correct"] == {"overall": 0.5, "n": 72}
    assert s["metrics"]["judge_faithful"]["overall"] == 0.90
    assert eval_support.synthetic_summary()["metrics"]["judge_correct"]["overall"] == 0.85


# --- code fingerprint ---------------------------------------------------------------------------------
@pytest.fixture
def tree(tmp_path) -> Path:
    """A temp copy of the code the fingerprint covers plus files it must ignore."""
    root = tmp_path / "repo"
    for top in ("app", "eval"):
        shutil.copytree(config.ROOT / top, root / top, ignore=shutil.ignore_patterns("__pycache__"))
    for rel, text in {
        "eval/judge.py": "JUDGE = 1\n",
        "eval/metrics.py": "METRICS = 1\n",
        "eval/gate.py": "GATE = 1\n",
        "eval/ci_costs.py": "COSTS = 1\n",
        "eval/labels/__init__.py": "",
        "eval/labels/agreement.py": "KAPPA = 1\n",
        "eval/tests/test_x.py": "def test_x(): pass\n",
        "app/test_inline.py": "def test_y(): pass\n",
        "app/conftest.py": "",
        "tests/test_something.py": "def test_z(): pass\n",
        "tests/eval_support.py": "HELPER = 1\n",
        "docs/design.md": "# design\n",
        "scripts/tool.py": "TOOL = 1\n",
        "README.md": "readme\n",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _edit(root: Path, rel: str, text: str = "\n# edited\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)


def test_code_fingerprint_is_deterministic(tree):
    assert fpmod.code_fingerprint(tree) == fpmod.code_fingerprint(tree)
    assert len(fpmod.code_fingerprint(tree)) == 64


@pytest.mark.parametrize("rel", ["app/answer.py", "app/retrieval.py", "eval/judge.py", "eval/metrics.py",
                                 "eval/common.py", "eval/run.py", "agent/loop.py", "biz/seed.py"])
def test_code_fingerprint_changes_with_covered_code(tree, rel):
    before = fpmod.code_fingerprint(tree)
    _edit(tree, rel)
    assert fpmod.code_fingerprint(tree) != before


@pytest.mark.parametrize("rel", [
    "tests/test_something.py", "tests/eval_support.py", "docs/design.md", "scripts/tool.py", "README.md",
    "eval/gate.py", "eval/fingerprint.py", "eval/ci_costs.py", "eval/labels/agreement.py",
    "eval/labels/new_module.py", "eval/tests/test_x.py", "app/test_inline.py", "app/conftest.py",
    "eval/gate.yaml", "eval/labels/cases.yaml", "config/prompts/answer.md",
])
def test_code_fingerprint_ignores_tests_docs_scripts_and_gate_code(tree, rel):
    before = fpmod.code_fingerprint(tree)
    _edit(tree, rel)
    assert fpmod.code_fingerprint(tree) == before


def test_code_fingerprint_covers_paths_not_only_bytes(tree):
    before = fpmod.code_fingerprint(tree)
    (tree / "eval" / "metrics.py").rename(tree / "eval" / "metrics2.py")
    assert fpmod.code_fingerprint(tree) != before


def test_code_fingerprint_file_list(tree):
    files = fpmod.code_files(tree)
    assert files == sorted(files)
    assert "app/answer.py" in files and "eval/judge.py" in files and "eval/common.py" in files
    assert not any(f.startswith(("eval/labels/", "tests/", "scripts/")) for f in files)
    assert not {"eval/gate.py", "eval/fingerprint.py", "eval/ci_costs.py", "app/conftest.py"} & set(files)


def test_code_fingerprint_of_the_repo_runs_without_agent_or_biz():
    assert len(fpmod.code_fingerprint()) == 64


# --- corpus fingerprint -------------------------------------------------------------------------------
@pytest.fixture
def corpus(tmp_path, mini_source) -> tuple[Path, Path]:
    questions = tmp_path / "questions.yaml"
    shutil.copy(config.ROOT / "eval" / "questions.yaml", questions)
    return mini_source, questions


def test_corpus_fingerprint_is_deterministic(corpus):
    src, q = corpus
    assert fpmod.corpus_fingerprint(src, q) == fpmod.corpus_fingerprint(src, q)
    assert len(fpmod.corpus_fingerprint(src, q)) == 64


@pytest.mark.parametrize("which", ["questions", "_plants.json", "_canaries.json"])
def test_corpus_fingerprint_changes_with_each_input(corpus, which):
    src, q = corpus
    before = fpmod.corpus_fingerprint(src, q)
    path = q if which == "questions" else src / which
    path.write_bytes(path.read_bytes() + b"\n")
    assert fpmod.corpus_fingerprint(src, q) != before


def test_corpus_fingerprint_changes_when_canaries_are_absent(corpus):
    src, q = corpus
    before = fpmod.corpus_fingerprint(src, q)
    (src / "_canaries.json").unlink()
    assert fpmod.corpus_fingerprint(src, q) != before


def test_corpus_fingerprint_ignores_document_bodies_and_directory(corpus):
    src, q = corpus
    before = fpmod.corpus_fingerprint(src, q)
    _edit(src, "sharepoint/finance/policies/fin-00004.md")
    _edit(src, "directory.json", " ")
    assert fpmod.corpus_fingerprint(src, q) == before


def test_corpus_fingerprint_defaults_to_the_repo_questions_and_the_env_source(corpus, monkeypatch):
    src, _ = corpus
    monkeypatch.setenv("RAAS_SOURCE_DIR", str(src))
    assert fpmod.corpus_fingerprint() == fpmod.corpus_fingerprint(src, config.ROOT / "eval" / "questions.yaml")


# --- prompt fingerprint (T6) --------------------------------------------------------------------------
import copy  # noqa: E402
import importlib.machinery  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

from app import answer as answer_mod  # noqa: E402
from app import db, provider  # noqa: E402
from eval import judge as judge_mod  # noqa: E402


@pytest.fixture
def fp_env(app_index, hash_query_embedder, monkeypatch, tmp_path):
    """A connection to the session index (rolled back after the test) and its source, with the answer log in
    tmp and the real backend unreachable."""
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    monkeypatch.setattr(provider, "AnthropicBackend", lambda *a, **k: pytest.fail("real backend built"))
    monkeypatch.setattr(provider, "_real_backend", lambda: pytest.fail("real backend used"))
    conn = db.connect(app_index.url)
    try:
        yield conn, app_index.source
    finally:
        conn.rollback()
        conn.close()


def prompt_fp(env, questions=None, **kw) -> str:
    conn, source = env
    return fpmod.prompt_fingerprint(conn, source, questions or eval_support.mini_questions(), **kw)


@pytest.fixture
def config_copy(tmp_path, monkeypatch) -> Path:
    """A private copy of config/ that answer() and the judge read from."""
    cfg = tmp_path / "root" / "config"
    shutil.copytree(config.CONFIG_DIR, cfg)
    monkeypatch.setattr(config, "CONFIG_DIR", cfg)
    monkeypatch.setattr(config, "ROOT", cfg.parent)
    monkeypatch.setattr(judge_mod, "JUDGE_PROMPT", cfg / "prompts" / "judge.md")
    return cfg


def test_prompt_fingerprint_is_deterministic(fp_env):
    a, b = prompt_fp(fp_env), prompt_fp(fp_env)
    assert a == b and len(a) == 64


def test_prompt_fingerprint_captures_full_kwargs_and_no_call(fp_env):
    conn, source = fp_env
    calls = dict(fpmod.answer_calls(conn, source, eval_support.mini_questions()))
    assert calls["q-denied-001"] == fpmod.NO_CALL               # u010 can open nothing: no model call
    [kw] = calls["q-single-001"]
    assert set(kw) == {"purpose", "system", "messages", "tools", "model", "max_tokens"}
    assert kw["purpose"] == "answer" and kw["model"] is None    # the real-model path: model=None
    assert kw["system"] == answer_mod.system_prompt()
    assert "<sources>" in kw["messages"][0]["content"][0]["text"]


@pytest.mark.parametrize("prompt", ["answer.md", "judge.md"])
def test_prompt_fingerprint_changes_with_prompt_files(fp_env, config_copy, prompt):
    before = prompt_fp(fp_env)
    path = config_copy / "prompts" / prompt
    path.write_text(path.read_text() + "\nAlways be brief.\n")
    assert prompt_fp(fp_env) != before


@pytest.mark.parametrize("purpose, field, value", [
    ("answer", "id", "claude-other"), ("answer", "max_tokens", 601),
    ("judge", "id", "claude-other"), ("judge", "max_tokens", 401),
    ("agent", "id", "claude-other"), ("agent", "max_tokens", 801),
])
def test_prompt_fingerprint_changes_with_model_settings(fp_env, monkeypatch, purpose, field, value):
    before = prompt_fp(fp_env)
    changed = copy.deepcopy(config.load())
    changed["models"][purpose][field] = value
    monkeypatch.setattr(config, "load", lambda: changed)
    assert prompt_fp(fp_env) != before


def test_prompt_fingerprint_changes_with_an_extra_call_argument(fp_env, monkeypatch):
    before = prompt_fp(fp_env)

    def call_model_with_extra_arg(model, system, messages):
        return provider.complete(purpose="answer", system=system, messages=messages, model=None, max_tokens=999)

    monkeypatch.setattr(answer_mod, "_call_model", call_model_with_extra_arg)
    assert prompt_fp(fp_env) != before


def test_prompt_fingerprint_changes_with_retrieval_output(fp_env):
    conn, _ = fp_env
    before = prompt_fp(fp_env)
    conn.execute("UPDATE chunks SET text = text || ' (amended)' WHERE doc_id = 'FIN-00004'")
    assert prompt_fp(fp_env) != before
    conn.rollback()
    assert prompt_fp(fp_env) == before


def test_prompt_fingerprint_ignores_tests_and_docs_edits(fp_env, config_copy):
    before = prompt_fp(fp_env)
    root = config_copy.parent
    for rel in ("tests/test_new.py", "tests/eval_support.py", "docs/design.md", "README.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("# edited\n")
    assert prompt_fp(fp_env) == before


def stub_live_eval(monkeypatch, marker: dict):
    pkg = types.ModuleType("agent")
    pkg.__path__ = []
    pkg.__spec__ = importlib.machinery.ModuleSpec("agent", None, is_package=True)
    live = types.ModuleType("agent.live_eval")
    live.__spec__ = importlib.machinery.ModuleSpec("agent.live_eval", None)
    live.first_turn_inputs = lambda case: {"system": marker["system"], "tools": [],
                                           "messages": [{"role": "user", "content": case["message"]}]}
    monkeypatch.setitem(sys.modules, "agent", pkg)
    monkeypatch.setitem(sys.modules, "agent.live_eval", live)


def hide_agent_package(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name.split(".")[0] == "agent" else real(name, *a, **k))


def test_prompt_fingerprint_includes_live_agent_cases(fp_env, monkeypatch, tmp_path):
    cases = tmp_path / "agent_cases.yaml"
    cases.write_text("- {id: a-1, message: cancel order 7}\n- {id: a-2, message: list db users}\n")
    with monkeypatch.context() as m:
        hide_agent_package(m)
        absent = prompt_fp(fp_env, agent_cases=cases)
    marker = {"system": "agent prompt v1"}
    stub_live_eval(monkeypatch, marker)
    assert fpmod.agent_first_turns(cases)[1] == ["a-2", {"system": "agent prompt v1", "tools": [],
                                                       "messages": [{"role": "user", "content": "list db users"}]}]
    with_agent = prompt_fp(fp_env, agent_cases=cases)
    assert with_agent != absent
    marker["system"] = "agent prompt v2"
    assert prompt_fp(fp_env, agent_cases=cases) != with_agent


def test_prompt_fingerprint_without_agent_package_is_none(monkeypatch):
    hide_agent_package(monkeypatch)
    assert fpmod.agent_first_turns() is None


def test_prompt_fingerprint_reads_the_real_live_agent_cases():
    if importlib.util.find_spec("agent.live_eval") is None:
        pytest.skip("agent.live_eval not on this branch")
    cases = yaml.safe_load(fpmod.AGENT_CASES.read_text())
    turns = fpmod.agent_first_turns()
    assert [t[0] for t in turns] == [c["id"] for c in cases]
    assert all({"system", "tools", "messages"} <= set(t[1]) for t in turns)
    assert fpmod.agent_first_turns() == turns


def test_prompt_fingerprint_equal_across_two_fresh_builds(tmp_path, hash_query_embedder, monkeypatch):
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    values = []
    try:
        for name in ("fp_a", "fp_b"):
            built = eval_support.build_index(name, tmp_path / name)
            assert built.database == f"raas_test_{name}{eval_support.test_db_suffix()}"
            with db.connect(built.url) as conn:
                values.append(fpmod.prompt_fingerprint(conn, built.source, eval_support.mini_questions()))
    finally:
        eval_support.drop_index("fp_a")
        eval_support.drop_index("fp_b")
    assert values[0] == values[1]


def test_prompt_fingerprint_cli_prints_every_value(app_index, hash_query_embedder, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    qfile = tmp_path / "q.yaml"
    import yaml

    qfile.write_text(yaml.safe_dump(eval_support.mini_questions()[:3]))
    assert fpmod.main(["--source", str(app_index.source), "--database", app_index.url,
                       "--questions", str(qfile)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"prompt_fingerprint", "code_fingerprint", "corpus_fingerprint", "platform"}
    assert out["platform"] == fpmod.platform() and out["code_fingerprint"] == fpmod.code_fingerprint()


def test_prompt_fingerprint_cli_refuses_a_missing_source(tmp_path):
    with pytest.raises(SourceMissing):
        fpmod.main(["--source", str(tmp_path)])


# --- paid decision (T11) ------------------------------------------------------------------------------
from contextlib import contextmanager  # noqa: E402

from eval import gate  # noqa: E402

DECISION_FILES = {
    "config/deployment.yaml": "answer:\n  prompt: prompts/answer.md\n",
    "config/prompts/answer.md": "Answer.\n",
    "config/prompts/judge.md": "Judge.\n",
    "app/answer.py": "X = 1\n",
    "eval/run.py": "R = 1\n",
    "tests/eval_support.py": "HELPER = 1\n",
}
PROMPT_FP = "a" * 64


@pytest.fixture
def decision_repo(tmp_path, mini_source):
    """main: c1 code; c2 adds a linux baseline built at c1 whose fingerprints match the tree. HEAD on `pr`."""
    corpus = fpmod.corpus_fingerprint(mini_source)
    repo = eval_support.git_repo(tmp_path, DECISION_FILES)
    c1 = repo.head()
    baseline = {"git_sha": c1, "config_hash": gate.config_hash_at(c1, repo.path),
                "judge_prompt_sha": gate.judge_prompt_sha_at(c1, repo.path), "corpus_fingerprint": corpus,
                "prompt_fingerprint": PROMPT_FP, "code_fingerprint": fpmod.code_fingerprint(repo.path),
                "platform": "linux", "runs": 3}
    repo.commit("baseline", {"eval/baseline.json": json.dumps(baseline)})
    base = repo.head()
    repo.git("checkout", "-q", "-b", "pr")
    return repo, base, baseline, corpus


def pr_fps(repo, prompt=PROMPT_FP, platform="linux") -> dict:
    return {"prompt_fingerprint": prompt, "code_fingerprint": fpmod.code_fingerprint(repo.path), "platform": platform}


def test_decision_test_helper_change_is_unchanged(decision_repo):
    repo, base, _, corpus = decision_repo
    repo.commit("helper", {"tests/eval_support.py": "HELPER = 2\n", "tests/test_new.py": "def test_x(): pass\n"})
    d = fpmod.paid_decision(base, pr_fps(repo), corpus_fp=corpus, repo=repo.path)
    assert (d["paid"], d["skip_reason"]) == (False, "unchanged")


def test_decision_prompt_change_pays(decision_repo):
    repo, base, _, corpus = decision_repo
    repo.commit("prompt", {"config/prompts/answer.md": "Answer boldly.\n"})
    d = fpmod.paid_decision(base, pr_fps(repo, prompt="b" * 64), corpus_fp=corpus, repo=repo.path)
    assert d["paid"] is True and "prompt_fingerprint" in d["reason"]


def test_decision_code_change_pays(decision_repo):
    repo, base, _, corpus = decision_repo
    repo.commit("code", {"app/answer.py": "X = 2\n"})
    d = fpmod.paid_decision(base, pr_fps(repo), corpus_fp=corpus, repo=repo.path)
    assert d["paid"] is True and "code_fingerprint" in d["reason"]


def test_decision_missing_or_invalid_baseline_pays(decision_repo):
    repo, base, _, corpus = decision_repo
    repo.commit("x", {"tests/eval_support.py": "HELPER = 3\n"})
    d = fpmod.paid_decision(base, pr_fps(repo), corpus_fp="0" * 64, repo=repo.path)
    assert d["paid"] is True and d["reason"].startswith("baseline_invalid")
    first = repo.git("rev-list", "--max-parents=0", "HEAD")
    d = fpmod.paid_decision(first, pr_fps(repo), corpus_fp=corpus, repo=repo.path)
    assert d["paid"] is True and "no valid" in d["reason"]


def test_decision_other_platform_pays(decision_repo):
    repo, base, _, corpus = decision_repo
    d = fpmod.paid_decision(base, pr_fps(repo, platform="darwin"), corpus_fp=corpus, repo=repo.path)
    assert d["paid"] is True and "platform" in d["reason"]


def test_decision_baseline_pr_skips(decision_repo):
    repo, base, baseline, corpus = decision_repo
    new = {**baseline, "git_sha": base, "config_hash": gate.config_hash_at(base, repo.path), "created_at": "new"}
    repo.commit("new baseline", {"eval/baseline.json": json.dumps(new)})
    d = fpmod.paid_decision(base, pr_fps(repo), corpus_fp=corpus, repo=repo.path)
    assert (d["paid"], d["skip_reason"]) == (False, "baseline_pr")
    assert [r["source"] for r in d["table"]] == ["PR tree (this run)", "base eval/baseline.json", "PR eval/baseline.json"]
    assert d["table"][2]["prompt_fingerprint_equal"] == "yes" and d["table"][2]["code_fingerprint_equal"] == "yes"


@pytest.fixture
def ci_env(decision_repo, mini_source, tmp_path, monkeypatch):
    repo, base, baseline, corpus = decision_repo
    out, summary = tmp_path / "gh_output", tmp_path / "gh_summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)

    @contextmanager
    def fake_connect(*a, **k):
        yield None

    monkeypatch.setattr(db, "connect", fake_connect)
    monkeypatch.setattr(fpmod, "prompt_fingerprint", lambda conn, source, questions, **k: PROMPT_FP)
    monkeypatch.setattr(fpmod, "platform", lambda: "linux")      # as on the CI runner
    argv = ["--ci", "--base-ref", base, "--source", str(mini_source), "--repo", str(repo.path)]

    def outputs() -> dict:
        return dict(line.split("=", 1) for line in out.read_text().splitlines())

    return repo, argv, outputs, summary


def test_decision_ci_writes_outputs_and_summary_table(ci_env, capsys):
    repo, argv, outputs, summary = ci_env
    repo.commit("helper", {"tests/eval_support.py": "HELPER = 9\n"})
    assert fpmod.main(argv) == 0
    assert outputs() == {"paid": "false", "skip_reason": "unchanged"}
    text = summary.read_text()
    assert "PR tree (this run)" in text and "base eval/baseline.json" in text
    assert text.count(PROMPT_FP) == 2 and text.count(fpmod.code_fingerprint(repo.path)) == 2
    assert "| yes | yes |" in text and "paid=false" in capsys.readouterr().out


def test_decision_ci_injected_exception_pays_and_exits_0(ci_env, monkeypatch):
    repo, argv, outputs, summary = ci_env

    def boom(*a, **k):
        raise RuntimeError("index unreachable")

    monkeypatch.setattr(fpmod, "prompt_fingerprint", boom)
    assert fpmod.main(argv) == 0
    assert outputs() == {"paid": "true", "skip_reason": ""}
    assert "index unreachable" in summary.read_text()


def test_decision_ci_missing_source_pays(ci_env, tmp_path):
    repo, argv, outputs, summary = ci_env
    argv = [*argv[:4], str(tmp_path / "nowhere"), *argv[5:]]
    assert fpmod.main(argv) == 0 and outputs()["paid"] == "true"


def test_decision_ci_push_never_pays_even_on_error(ci_env, monkeypatch):
    repo, argv, outputs, summary = ci_env
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    assert fpmod.main(argv) == 0 and outputs() == {"paid": "false", "skip_reason": "push"}
    monkeypatch.setattr(fpmod, "prompt_fingerprint", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    assert fpmod.main(argv) == 0
    assert dict(line.split("=", 1) for line in summary.parent.joinpath("gh_output").read_text().splitlines()[-2:]) \
        == {"paid": "false", "skip_reason": "push"}


def test_decision_ci_code_change_pays(ci_env):
    repo, argv, outputs, summary = ci_env
    repo.commit("code", {"eval/run.py": "R = 2\n"})
    assert fpmod.main(argv) == 0 and outputs() == {"paid": "true", "skip_reason": ""}
    assert "| yes | no |" in summary.read_text()
