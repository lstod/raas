"""The pre-registered second-hop A/B harness (spec §4 A/B; AC-16 to AC-21, AC-25)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from corpus import plants
from corpus import text as textmod
from scripts import heldout_bridges as hb
from scripts import second_hop_ab as ab
from tests import eval_support
from tests.bridge_phrases import BRIDGE_PHRASES
from tests.sourcegen import make_source


# --- held-out generator (T10) ---------------------------------------------------------------------------------
def text_constants() -> set[str]:
    """Every string constant in `corpus/text.py`, casefolded."""
    tree = ast.parse(Path(textmod.__file__).read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value.casefold())
    return out


def test_heldout_generator_has_30_deterministic_pairs_with_a_seed_other_than_7():
    first, second = hb.generate(), hb.generate()
    assert first == second and len(first) >= 30 == hb.N_PAIRS
    assert hb.SEED != 7 and hb.SEED != plants_seed()
    assert len({r["pair_id"] for r in first}) == len(first)
    assert len({r["entity"] for r in first}) == len(first) and len({r["intermediate"] for r in first}) == len(first)
    for r in first:
        assert set(r) >= {"pair_id", "entity", "intermediate", "template_id", "question", "doc_text", "control_text"}
        assert r["question"] == hb.QUESTION_TEMPLATE.format(entity=r["entity"]) and r["entity"] in r["question"]
        assert r["doc_text"].count(r["intermediate"]) == 1 and r["doc_text"].startswith("# ")


def plants_seed() -> int:
    from app import config

    return int(config.get("corpus.seed"))


def test_heldout_generator_pools_are_disjoint_from_the_corpus_names():
    constants = text_constants()
    planted = {n.casefold() for n in [*plants.INTERMEDIATES, *plants.BRIDGE_ENTITIES, *plants.PLANTED_NAMES]}
    pools = [*hb.ENTITY_POOL, *hb.INTERMEDIATE_POOL]
    assert len({n.casefold() for n in pools}) == len(pools)                       # the two pools share nothing
    for name in pools:
        assert name.casefold() not in constants and name.casefold() not in planted, name
        assert not any(name.casefold() in p or p in name.casefold() for p in planted), name


def test_heldout_generator_pool_names_never_occur_in_the_corpus_generators():
    blob = (Path(textmod.__file__).read_text(encoding="utf-8") + Path(plants.__file__).read_text(encoding="utf-8")).casefold()
    for name in [*hb.ENTITY_POOL, *hb.INTERMEDIATE_POOL]:
        assert name.casefold() not in blob, name
        assert all(w[:1].isupper() and w[1:].islower() for w in name.split()), name


def test_heldout_generator_templates_use_no_bridge_relation_phrase():
    assert len(hb.TEMPLATES) >= 5
    for template_id, template in hb.TEMPLATES.items():
        for phrase in BRIDGE_PHRASES:
            assert phrase.casefold() not in template.casefold(), (template_id, phrase)
        assert template.count("{entity}") == 1 and template.count("{intermediate}") == 1


def test_heldout_generator_has_both_special_templates():
    split = re.compile(r"(?<=[.!?])\s+")
    first = hb.TEMPLATES[hb.INTERMEDIATE_FIRST]
    assert first.startswith("{intermediate}")
    sentences = split.split(hb.TEMPLATES[hb.TWO_SENTENCES])
    assert len(sentences) == 2
    assert ("{entity}" in sentences[0]) != ("{entity}" in sentences[1])
    assert ("{entity}" in sentences[0]) == ("{intermediate}" in sentences[1])
    used = {r["template_id"] for r in hb.generate()}
    assert used == set(hb.TEMPLATES)


def test_heldout_generator_control_is_the_doc_minus_the_bridge_sentence():
    for r in hb.generate():
        bridge = r["bridge_sentence"]
        assert r["doc_text"].count(bridge) == 1 and bridge not in r["control_text"]
        removed = {r["doc_text"].replace(bridge + " ", "", 1), r["doc_text"].replace(" " + bridge, "", 1),
                   r["doc_text"].replace(bridge, "", 1)}
        assert r["control_text"] in removed, r["pair_id"]
        assert r["entity"] not in r["control_text"] and r["intermediate"] not in r["control_text"]


def test_heldout_generator_source_hash_is_the_files_sha256():
    assert hb.source_sha256() == hashlib.sha256(Path(hb.__file__).read_bytes()).hexdigest()


# --- coord (T11) ----------------------------------------------------------------------------------------------
@pytest.fixture
def locks(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "locks"
    monkeypatch.setenv(ab.LOCK_DIR_ENV, str(root))
    monkeypatch.setattr(ab, "process_lines", lambda: [])
    return root


def put_lock(root: Path, name: str, pid: int) -> Path:
    lock = root / name
    lock.mkdir(parents=True)
    (lock / ab.OWNER).write_text(json.dumps({"pid": pid, "lane": name[:2], "step": "x", "ts": "t"}))
    return lock


def dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def child_cmd(marker: Path, code: int = 0) -> list[str]:
    """A child that records its coord step and whether q2-heavy exists while it runs, then exits `code`."""
    script = ("import json, os, sys; from pathlib import Path; "
              f"root = Path(os.environ['{ab.LOCK_DIR_ENV}']); "
              f"Path({str(marker)!r}).write_text(json.dumps([os.environ.get('{ab.COORD_ENV}'), "
              f"(root / '{ab.Q2_LOCK}').is_dir()])); sys.exit({code})")
    return [sys.executable, "-c", script]


@pytest.mark.parametrize("name", [ab.Q1_LOCK, ab.Q7_LOCK, ab.Q2_LOCK])
def test_coord_refuses_while_a_live_lock_is_held(locks, tmp_path, name):
    put_lock(locks, name, os.getpid())
    marker = tmp_path / "ran"
    assert ab.coord("ranks", child_cmd(marker), root=locks) == ab.REFUSED
    assert not marker.exists() and (locks / name).is_dir()
    assert ab.coord("ranks", [], check=True, root=locks) == ab.REFUSED


def test_coord_refuses_while_attrib_10x_runs(locks, tmp_path):
    marker = tmp_path / "ran"
    procs = lambda: ["/usr/bin/python3 -m scripts.attrib_10x window --n 5"]   # noqa: E731
    assert ab.coord("ranks", child_cmd(marker), root=locks, procs=procs) == ab.REFUSED
    assert ab.coord("ranks", child_cmd(marker), root=locks, procs=lambda: ["python scripts/attrib_10x.py"]) == ab.REFUSED
    assert not marker.exists() and not (locks / ab.Q2_LOCK).exists()
    assert ab.attrib_running(["uv run python -m scripts.second_hop_ab coord"]) is False


@pytest.mark.parametrize("code", [0, 5])
def test_coord_runs_the_child_under_its_lock_and_releases_it(locks, tmp_path, code):
    marker = tmp_path / "ran"
    assert ab.coord("ranks-raas", child_cmd(marker, code), root=locks) == code
    assert json.loads(marker.read_text()) == ["ranks-raas", True]
    assert not (locks / ab.Q2_LOCK).exists()
    assert ab.coord("ranks", [], check=True, root=locks) == 0


@pytest.mark.parametrize("name", [ab.Q2_LOCK, ab.Q1_LOCK])
def test_coord_removes_a_stale_lock_logs_it_and_runs(locks, tmp_path, name):
    pid = dead_pid()
    put_lock(locks, name, pid)
    marker = tmp_path / "ran"
    assert ab.coord("ranks", child_cmd(marker), root=locks) == 0
    assert marker.exists() and not (locks / name).exists() and not (locks / ab.Q2_LOCK).exists()
    events = [json.loads(line) for line in (locks / ab.EVENTS).read_text().splitlines()]
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "stale_lock_removed" and ev["lock"] == name and ev["owner"]["pid"] == pid
    assert ev["pid"] == os.getpid() and ev["ts"]


def test_coord_releases_and_refuses_when_q1_appears_after_it_locks(locks, tmp_path):
    marker = tmp_path / "ran"

    def q1_starts():
        assert (locks / ab.Q2_LOCK).is_dir()
        put_lock(locks, ab.Q1_LOCK, os.getpid())

    assert ab.coord("ranks", child_cmd(marker), root=locks, after_acquire=q1_starts) == ab.REFUSED
    assert not marker.exists() and not (locks / ab.Q2_LOCK).exists() and (locks / ab.Q1_LOCK).is_dir()


def test_coord_lock_has_the_owner_fields(locks):
    assert ab.acquire(locks, "fingerprint") is True and ab.acquire(locks, "again") is False
    owner = json.loads((locks / ab.Q2_LOCK / ab.OWNER).read_text())
    assert set(owner) == {"pid", "lane", "step", "ts"} and owner["pid"] == os.getpid()
    assert owner["lane"] == "q2" and owner["step"] == "fingerprint"
    ab.release(locks)
    assert not (locks / ab.Q2_LOCK).exists()


def test_coord_cli_strips_the_separator(locks, tmp_path):
    marker = tmp_path / "ran"
    assert ab.main(["coord", "--step", "s", "--", *child_cmd(marker, 4)]) == 4
    assert json.loads(marker.read_text()) == ["s", True]
    assert ab.main(["coord", "--check", "--step", "s"]) == 0


def git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com"}
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args], capture_output=True,
                          text=True, check=True, env=env).stdout.strip()


def test_coord_lock_dir_is_the_main_checkouts_for_every_worktree(tmp_path, monkeypatch):
    monkeypatch.delenv(ab.LOCK_DIR_ENV, raising=False)
    main = tmp_path / "main"
    main.mkdir()
    git(main, "init", "-q")
    git(main, "commit", "-q", "--allow-empty", "-m", "x")
    git(main, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
    assert ab.lock_dir(main) == ab.lock_dir(tmp_path / "wt") == main.resolve() / "runs" / "locks"


# --- preregistration (T11) ------------------------------------------------------------------------------------
# Commit A's config whichever commit is checked out: in commit B's worktree the flag line reads true.
DEPLOYMENT = re.sub(r"(?m)^(\s*enabled:\s*)true\b", r"\g<1>false",
                    (Path(ab.config.ROOT) / "config" / "deployment.yaml").read_text(), count=1)
assert DEPLOYMENT.count("    enabled: false") == 1


@pytest.fixture
def ab_repo(tmp_path) -> dict:
    """A repo whose commits A and B differ by the flag line only, with a bare origin."""
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    git(tmp_path, "init", "-q", "--bare", str(tmp_path / "origin.git"))
    git(repo, "init", "-q")
    git(repo, "remote", "add", "origin", str(tmp_path / "origin.git"))
    cfg = repo / "config" / "deployment.yaml"
    cfg.write_text(DEPLOYMENT)
    git(repo, "add", "config/deployment.yaml")
    git(repo, "commit", "-q", "-m", "A")
    a = git(repo, "rev-parse", "HEAD")
    cfg.write_text(DEPLOYMENT.replace("    enabled: false", "    enabled: true", 1))
    git(repo, "commit", "-q", "-am", "B")
    b = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", a)
    source = tmp_path / "source"
    make_source(source, **eval_support.MINI_SOURCE)
    return {"repo": repo, "a": a, "b": b, "source": source, "evidence": repo / ab.EVIDENCE_REL}


def test_prereg_block_has_every_field_and_a_stable_sha(ab_repo):
    block = ab.preregistration(ab_repo["a"], ab_repo["b"], repo=ab_repo["repo"], corpus_fp="f" * 64)
    assert set(block) == {"bar", "stopwords", "max_terms", "max_df", "max_df_principle", "slots", "commit_a",
                          "commit_b", "database", "order", "heldout_generator", "all_staff_asker",
                          "latency_allowance", "spend", "tuning_note", "corpus_fingerprint"}
    assert block["stopwords"] == ab.hop.STOPWORDS_TEXT and (block["max_terms"], block["max_df"], block["slots"]) == (6, 40, 3)
    assert block["database"] == "raas_q2ab" and block["commit_a"] == ab_repo["a"] and block["commit_b"] == ab_repo["b"]
    assert block["order"]["arms_per_build"] == {"1": ["control", "treatment"], "2": ["treatment", "control"],
                                                "3": ["control", "treatment"]}
    assert block["bar"]["improvement"]["judge_correct_count_delta_gt"] == 6
    assert block["bar"]["improvement"]["refusal_correct_count_delta_gt"] == 9
    assert block["bar"]["precheck"]["fully_recalled_on_minus_off_min"] == 3
    assert block["bar"]["must_hold"]["permission_denied_refused"]["value"] == 8
    gen = block["heldout_generator"]
    assert gen["seed"] == hb.SEED and gen["n_pairs"] == 30 and gen["source_sha256"] == hb.source_sha256()
    assert gen["templates"] == hb.TEMPLATES and gen["question_template"] == hb.QUESTION_TEMPLATE
    assert block["latency_allowance"]["allowance"] == 1.5 and "_followup-brief.md:66-72" in block["latency_allowance"]["source"]
    assert block["spend"]["planned_usd"] == {"ab": 4.14, "pr_gate": 0.69, "total": 4.83}
    assert block["spend"]["worst_case_usd"]["total"] == 9.66
    assert block["tuning_note"].startswith("The extractor rules were drafted after reading")
    again = ab.preregistration(ab_repo["a"], ab_repo["b"], repo=ab_repo["repo"], corpus_fp="f" * 64)
    assert ab.block_sha256(block) == ab.block_sha256(again) and len(ab.block_sha256(block)) == 64


def test_prereg_all_staff_asker_reaches_only_its_department_and_all_staff():
    from corpus.directory import build_directory, principals

    d = build_directory(7)
    uid = ab.all_staff_asker()
    user = next(u for u in d["users"] if u["id"] == uid)
    assert principals(d, uid) - {uid} == {f"grp-{user['dept']}", "grp-all-staff"}
    earlier = [u for u in d["users"] if u["id"] < uid]
    assert all(principals(d, u["id"]) - {u["id"]} != {f"grp-{u['dept']}", "grp-all-staff"} for u in earlier)


def test_prereg_writes_only_the_block_and_its_sha(ab_repo):
    out = ab_repo["evidence"]
    assert ab.preregister(ab_repo["a"], ab_repo["b"], repo=ab_repo["repo"], source_dir=ab_repo["source"], out=out) == 0
    data = json.loads(out.read_text())
    assert set(data) == {"preregistration", "preregistration_sha256"}
    assert data["preregistration_sha256"] == ab.block_sha256(data["preregistration"])
    from eval.fingerprint import corpus_fingerprint
    assert data["preregistration"]["corpus_fingerprint"] == corpus_fingerprint(ab_repo["source"])


@pytest.mark.parametrize("change", [
    lambda t: t.replace("    enabled: false", "    enabled: true", 1).replace("max_terms: 6", "max_terms: 7"),
    lambda t: t.replace("max_terms: 6", "max_terms: 7"),
    lambda t: t + "# trailing comment\n",
], ids=["two_lines", "other_line", "added_line"])
def test_prereg_refuses_anything_but_the_one_flag_line(ab_repo, change):
    repo = ab_repo["repo"]
    git(repo, "checkout", "-q", "-b", "other", ab_repo["a"])
    cfg = repo / "config" / "deployment.yaml"
    cfg.write_text(change(cfg.read_text()))
    git(repo, "commit", "-q", "-am", "C")
    c = git(repo, "rev-parse", "HEAD")
    out = ab_repo["evidence"]
    assert ab.preregister(ab_repo["a"], c, repo=repo, source_dir=ab_repo["source"], out=out) == 2
    assert not out.exists()
    assert ab.flag_diff(repo, ab_repo["a"], ab_repo["b"]) is None


def tag_and_push(ab_repo) -> str:
    repo = ab_repo["repo"]
    git(repo, "checkout", "-q", "-b", "prereg", ab_repo["a"])
    assert ab.preregister(ab_repo["a"], ab_repo["b"], repo=repo, source_dir=ab_repo["source"],
                          out=ab_repo["evidence"]) == 0
    git(repo, "add", ab.EVIDENCE_REL)
    git(repo, "commit", "-q", "-m", "prereg")
    git(repo, "tag", "-a", ab.PREREG_TAG, "-m", "prereg")
    return git(repo, "rev-parse", "HEAD")


def test_prereg_state_refuses_a_missing_tag(ab_repo):
    tag_and_push(ab_repo)
    state = ab.prereg_state(ab_repo["repo"], ab_repo["evidence"])
    assert state.error and "not on origin" in state.error
    with pytest.raises(SystemExit):
        ab.require_prereg(ab_repo["repo"], ab_repo["evidence"])


def test_prereg_state_matches_the_pushed_tag_and_refuses_an_altered_block(ab_repo):
    sha = tag_and_push(ab_repo)
    git(ab_repo["repo"], "push", "-q", "origin", "prereg", ab.PREREG_TAG)
    state = ab.require_prereg(ab_repo["repo"], ab_repo["evidence"])
    data = json.loads(ab_repo["evidence"].read_text())
    assert state.tag_sha == sha and state.block_sha256 == data["preregistration_sha256"] and state.error is None
    data["preregistration"]["max_df"] = 41
    ab_repo["evidence"].write_text(json.dumps(data))
    assert "differs" in ab.prereg_state(ab_repo["repo"], ab_repo["evidence"]).error
    data["preregistration"]["max_df"] = 40
    data["preregistration_sha256"] = "0" * 64
    ab_repo["evidence"].write_text(json.dumps(data))
    assert "differs" in ab.prereg_state(ab_repo["repo"], ab_repo["evidence"]).error


def test_prereg_state_refuses_a_local_tag_that_moved(ab_repo):
    tag_and_push(ab_repo)
    git(ab_repo["repo"], "push", "-q", "origin", "prereg", ab.PREREG_TAG)
    git(ab_repo["repo"], "commit", "-q", "--allow-empty", "-m", "later")
    git(ab_repo["repo"], "tag", "-f", "-a", ab.PREREG_TAG, "-m", "moved")
    assert "differs from origin" in ab.prereg_state(ab_repo["repo"], ab_repo["evidence"]).error


# --- build N and precheck (T12) -------------------------------------------------------------------------------
Q2AB_URL = "postgresql://postgres:postgres@localhost:5435/raas_q2ab"
BLOCK = {"max_df": 40, "max_terms": 6, "slots": 3, "all_staff_asker": "u099",
         "heldout_generator": {"source_sha256": hb.source_sha256()}}


@pytest.fixture
def stage(tmp_path, monkeypatch) -> dict:
    """An evidence file with a block, a tag that checks out, coord's env, and runs/ under tmp."""
    evidence = tmp_path / "second-hop-ab.json"
    evidence.write_text(json.dumps({"preregistration": BLOCK, "preregistration_sha256": "b" * 64}))
    monkeypatch.setattr(ab, "EVIDENCE", evidence)
    monkeypatch.setattr(ab, "WORK_ROOT", tmp_path)
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState("a" * 40, "b" * 64))
    monkeypatch.setenv(ab.COORD_ENV, "test")
    monkeypatch.setenv("DATABASE_URL", Q2AB_URL)
    source = tmp_path / "source"
    make_source(source, **eval_support.MINI_SOURCE)
    monkeypatch.setenv("RAAS_SOURCE_DIR", str(source))
    return {"evidence": evidence, "root": tmp_path, "source": source}


def evidence_of(stage) -> dict:
    return json.loads(stage["evidence"].read_text())


def set_evidence(stage, **fields) -> None:
    data = evidence_of(stage)
    data.update(fields)
    stage["evidence"].write_text(json.dumps(data))


def rq(qid, tier, fully, *, leak=False):
    return {"question_id": qid, "tier": tier, "fully_recalled": fully, "leaked_doc_ids": ["X"] if leak else []}


def retrieval_json(rows, *, flag="off", recall=None, hard_recall=None, mrr=0.5, leak_rate=0.0, n=20, n_hard=10):
    fully = sum(r["fully_recalled"] for r in rows)
    return {"second_hop": flag == "on", "vector_generic_plans": 0, "questions": rows,
            "metrics": {"overall": {"leak_rate": leak_rate, "fully_recalled": fully,
                                    "recall_at_k": fully / n if recall is None else recall, "mrr": mrr,
                                    "n_answerable": n},
                        "by_tier": {"hard": {"recall_at_k": 0.5 if hard_recall is None else hard_recall,
                                             "n_answerable": n_hard}}}}


def base_pair():
    off_rows = [rq(f"n{i}", "normal", i < 8) for i in range(10)] + [rq(f"h{i}", "hard", i < 5) for i in range(10)]
    on_rows = [rq(f"n{i}", "normal", i < 9) for i in range(10)] + [rq(f"h{i}", "hard", i < 7) for i in range(10)]
    return off_rows, on_rows


class Runner:
    def __init__(self, root: Path, fail_at: str | None = None, on_rows=None):
        self.root, self.fail_at, self.calls = root, fail_at, []
        self.off_rows, self.on_rows = base_pair() if on_rows is None else (on_rows[0], on_rows[1])

    def __call__(self, cmd, env):
        self.calls.append((cmd, env))
        if self.fail_at and self.fail_at in " ".join(cmd):
            return 7
        if "eval.retrieval" in cmd:
            flag = cmd[cmd.index("--second-hop") + 1]
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(retrieval_json(self.off_rows if flag == "off" else self.on_rows, flag=flag)))
        return 0


@pytest.mark.parametrize("url", [None, "", "postgresql://postgres:postgres@localhost:5435/raas",
                                 "postgresql://postgres:postgres@localhost:5435/raas_q2ab_x",
                                 "postgresql://postgres:postgres@localhost:5435/"],
                         ids=["unset", "empty", "raas", "raas_q2ab_x", "no_name"])
def test_build_refuses_any_database_but_raas_q2ab_before_any_subprocess(stage, monkeypatch, url):
    if url is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(ab, "_run", lambda cmd, env: pytest.fail(f"ran {cmd}"))
    monkeypatch.setattr(ab.subprocess, "run", lambda *a, **kw: pytest.fail("subprocess"))
    assert ab.main(["build", "1"]) == 2
    assert "builds" not in evidence_of(stage)


def test_build_refuses_outside_coord_and_before_the_tag(stage, monkeypatch):
    runner = Runner(stage["root"])
    monkeypatch.delenv(ab.COORD_ENV)
    with pytest.raises(ab.Refused, match="coord"):
        ab.build(1, runner=runner, chunk_count=lambda url: 1)
    monkeypatch.setenv(ab.COORD_ENV, "build-1")
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState(None, None, "tag missing"))
    with pytest.raises(ab.Refused, match="tag missing"):
        ab.build(1, runner=runner, chunk_count=lambda url: 1)
    assert runner.calls == []


def test_build_runs_every_step_with_raas_q2ab_and_records_the_build(stage):
    runner = Runner(stage["root"])
    assert ab.build(1, runner=runner, chunk_count=lambda url: 15881) == 0
    steps = [" ".join(c[1:4]) for c, _ in runner.calls]
    assert steps == ["-m scripts.fresh_db", "-m scripts.embedding_cache import", "-m indexer.run --source",
                     "-m eval.failure_breakdown ranks", "-m eval.retrieval --second-hop", "-m eval.retrieval --second-hop"]
    assert [c[c.index("--second-hop") + 1] for c, _ in runner.calls[4:]] == ["off", "on"]
    assert all(env["DATABASE_URL"] == Q2AB_URL and env["RAAS_SOURCE_DIR"] == str(stage["source"]) for _, env in runner.calls)
    assert "--database" in runner.calls[3][0] and runner.calls[3][0][runner.calls[3][0].index("--database") + 1] == "raas_q2ab"
    [b] = evidence_of(stage)["builds"]
    assert set(b) == {"n", "built_at", "prereg_sha", "prereg_block_sha256", "chunks", "ranks_path", "retrieval",
                      "changed_input_rows"}
    assert (b["n"], b["chunks"], b["prereg_sha"], b["prereg_block_sha256"]) == (1, 15881, "a" * 40, "b" * 64)
    assert b["ranks_path"] == "runs/q2ab/ranks-b1.json" and b["changed_input_rows"] == []
    assert b["retrieval"]["off"]["path"] == "runs/q2ab/retrieval-b1-off.json" and b["retrieval"]["on"]["second_hop"] is True
    assert b["retrieval"]["on"]["fully_recalled"] - b["retrieval"]["off"]["fully_recalled"] == 3


def test_build_stops_at_a_failing_step_and_records_nothing(stage):
    runner = Runner(stage["root"], fail_at="indexer.run")
    assert ab.build(1, runner=runner, chunk_count=lambda url: 1) == 7
    assert len(runner.calls) == 3 and "builds" not in evidence_of(stage)


def test_build_refuses_out_of_order(stage):
    runner = Runner(stage["root"])
    for n in (0, 2, 4):
        with pytest.raises(ab.Refused):
            ab.build(n, runner=runner, chunk_count=lambda url: 1)
    assert ab.build(1, runner=runner, chunk_count=lambda url: 1) == 0
    assert ab.build(1, runner=runner, chunk_count=lambda url: 2) == 0               # redo the latest, no paid record
    assert [b["chunks"] for b in evidence_of(stage)["builds"]] == [2]
    with pytest.raises(ab.Refused, match="precheck"):
        ab.build(2, runner=runner, chunk_count=lambda url: 1)
    set_evidence(stage, precheck={"passed": True}, runs=[{"arm": "control", "build": 1, "counted": True}])
    with pytest.raises(ab.Refused, match="paid records"):
        ab.build(1, runner=runner, chunk_count=lambda url: 1)
    with pytest.raises(ab.Refused, match="lacks a counted"):
        ab.build(2, runner=runner, chunk_count=lambda url: 1)
    set_evidence(stage, runs=[{"arm": "control", "build": 1, "counted": True},
                              {"arm": "treatment", "build": 1, "counted": True}])
    assert ab.build(2, runner=runner, chunk_count=lambda url: 1) == 0
    set_evidence(stage, runs=[])
    with pytest.raises(ab.Refused, match="out of order"):
        ab.build(1, runner=runner, chunk_count=lambda url: 1)


def test_precheck_passes_on_the_base_pair():
    off_rows, on_rows = base_pair()
    res = ab.precheck_checks(retrieval_json(off_rows), retrieval_json(on_rows, flag="on", hard_recall=0.7))
    assert res["passed"] is True and res["failed_checks"] == []
    assert [r["name"] for r in res["gate_retrieval_rules"]] == ["retrieval_recall_overall", "retrieval_recall_hard",
                                                                "retrieval_mrr"]
    assert all(r["tolerance"] == pytest.approx(1 / 20 if r["name"] != "retrieval_recall_hard" else 1 / 10)
               for r in res["gate_retrieval_rules"])


def test_precheck_each_criterion_fails_on_its_own():
    off_rows, on_rows = base_pair()
    off = retrieval_json(off_rows)

    def failed(on):
        return ab.precheck_checks(off, on)["failed_checks"]

    assert failed(retrieval_json(on_rows, flag="on", leak_rate=1 / 20)) == ["leak_rate_zero"]
    two_gained = [rq(f"n{i}", "normal", i < 8) for i in range(10)] + [rq(f"h{i}", "hard", i < 7) for i in range(10)]
    assert failed(retrieval_json(two_gained, flag="on")) == ["fully_recalled_gain"]
    loses_one = [rq(f"n{i}", "normal", i < 8 and i != 3) for i in range(10)] + \
        [rq(f"h{i}", "hard", i < 9) for i in range(10)]
    res = ab.precheck_checks(off, retrieval_json(loses_one, flag="on"))
    assert res["failed_checks"] == ["normal_recall_lost"] and res["checks"]["normal_recall_lost"]["questions"] == ["n3"]
    hard_past = retrieval_json(on_rows, flag="on", hard_recall=0.5 - 2 / 10)
    res = ab.precheck_checks(off, hard_past)
    assert res["failed_checks"] == ["gate_retrieval_rules"]
    assert res["checks"]["gate_retrieval_rules"]["failed"] == ["retrieval_recall_hard"]
    assert failed(retrieval_json(on_rows, flag="on", hard_recall=0.5 - 1 / 10)) == []      # one question: tolerated
    assert failed(retrieval_json(on_rows, flag="on", mrr=0.5 - 1 / 20 - 0.001)) == ["gate_retrieval_rules"]


def write_build1(stage, off, on) -> None:
    for flag, data in (("off", off), ("on", on)):
        path = stage["root"] / ab.retrieval_rel(1, flag)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    set_evidence(stage, builds=[{"n": 1, "retrieval": {f: {"path": ab.retrieval_rel(1, f)} for f in ("off", "on")}}])


def stub_extraction(monkeypatch) -> list:
    seen = []
    monkeypatch.setattr(ab, "heldout_metrics", lambda *a, **kw: seen.append(("heldout", a[2], kw)) or {"n_pairs": 30})
    monkeypatch.setattr(ab, "eval_set_extraction", lambda *a, **kw: seen.append(("eval_set", kw)) or {"n": 10})
    return seen


@pytest.mark.parametrize("passes", [True, False])
def test_precheck_records_its_result_and_always_computes_the_heldout_check(stage, monkeypatch, passes):
    off_rows, on_rows = base_pair()
    on = retrieval_json(on_rows if passes else off_rows, flag="on")
    write_build1(stage, retrieval_json(off_rows), on)
    seen = stub_extraction(monkeypatch)
    assert ab.precheck(conn=object(), questions=[]) == 0
    data = evidence_of(stage)
    pc = data["precheck"]
    assert {"prereg_sha", "prereg_block_sha256", "checks", "gate_retrieval_rules", "passed", "failed_checks",
            "heldout", "eval_set_extraction"} <= set(pc)
    assert pc["heldout"] == {"n_pairs": 30} and pc["eval_set_extraction"] == {"n": 10}
    assert seen[0][1] == "u099" and seen[0][2] == {"max_df": 40, "max_terms": 6}
    assert pc["passed"] is passes
    if passes:
        assert "result" not in data
    else:
        assert data["result"] == "fail" and data["failed_at"] == "precheck"
        assert pc["failed_checks"] == ["fully_recalled_gain"]


def test_precheck_refuses_before_the_tag_outside_coord_and_after_paid_runs(stage, monkeypatch):
    off_rows, on_rows = base_pair()
    write_build1(stage, retrieval_json(off_rows), retrieval_json(on_rows, flag="on"))
    stub_extraction(monkeypatch)
    set_evidence(stage, runs=[{"arm": "control", "build": 1, "counted": True}])
    with pytest.raises(ab.Refused, match="paid records"):
        ab.precheck(conn=object(), questions=[])
    set_evidence(stage, runs=[])
    monkeypatch.delenv(ab.COORD_ENV)
    with pytest.raises(ab.Refused, match="coord"):
        ab.precheck(conn=object(), questions=[])
    monkeypatch.setenv(ab.COORD_ENV, "precheck")
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState(None, None, "no tag"))
    assert ab.main(["precheck"]) == 2
    assert "precheck" not in evidence_of(stage)


def test_precheck_refuses_a_database_other_than_raas_q2ab(stage, monkeypatch):
    off_rows, on_rows = base_pair()
    write_build1(stage, retrieval_json(off_rows), retrieval_json(on_rows, flag="on"))
    stub_extraction(monkeypatch)
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5435/raas")
    with pytest.raises(ab.Refused, match="raas_q2ab"):
        ab.precheck(questions=[])


def test_precheck_refuses_a_heldout_generator_that_differs_from_the_registered_one(stage, monkeypatch):
    off_rows, on_rows = base_pair()
    write_build1(stage, retrieval_json(off_rows), retrieval_json(on_rows, flag="on"))
    seen = stub_extraction(monkeypatch)
    monkeypatch.setattr(ab.hb, "source_sha256", lambda: "e" * 64)
    with pytest.raises(ab.Refused, match="heldout_bridges.py hashes to e{64}, not the pre-registered"):
        ab.precheck(conn=object(), questions=[])
    assert seen == [] and "precheck" not in evidence_of(stage)
    assert ab.main(["precheck"]) == 2


def heldout_record(pair_id, template, sentence, intermediate, entity="Brennock"):
    question = hb.QUESTION_TEMPLATE.format(entity=entity)
    filler = "The yard team reviewed the dock schedule last week. Rotterdam Harbour Services sent a note."
    doc = f"# Title\n\n{filler} {sentence} Mention of the {entity} location and Ostrava Freight here."
    control = f"# Title\n\n{filler} Mention of the {entity} location and Ostrava Freight here."
    return {"pair_id": pair_id, "entity": entity, "intermediate": intermediate, "template_id": template,
            "question": question, "doc_text": doc, "control_text": control}


def test_heldout_metrics_on_synthetic_docs_with_a_stubbed_df():
    records = [
        heldout_record("p1", "falls_to", "At the Brennock location, day-to-day coordination falls to the Quillmere group.",
                       "Quillmere"),
        heldout_record("p2", "intermediate_first", "Vorstrand looks after everything that leaves the Brennock location.",
                       "Vorstrand"),
    ]
    calls = []

    def df(conn, user_id, terms, *, max_df, exclude_superseded):
        calls.append((user_id, list(terms), max_df, exclude_superseded))
        return {t: 0 if t in ("Quillmere", "Vorstrand") else (41 if t == "Ostrava Freight" else 3) for t in terms}

    res = ab.heldout_metrics(records, object(), "u099", max_df=40, max_terms=6, df=df)
    assert res["n_pairs"] == 2
    assert res["intermediate_extracted_rate"] == 0.5 and res["intermediate_kept_rate"] == 0.5
    assert res["control_fire_rate"] == 0.0                       # Ostrava Freight is over max_df
    assert res["mean_surviving_non_intermediate"] == 0.0
    assert [p["intermediate_df"] for p in res["pairs"]] == [0, 0] and res["intermediate_df_max"] == 0
    assert all(u == "u099" and m == 40 and ex is True for u, _, m, ex in calls)
    assert res["per_template"] == {"falls_to": {"n": 1, "extracted": 1}, "intermediate_first": {"n": 1, "extracted": 0}}


def test_heldout_metrics_cap_and_control_fire():
    sentence = ("At the Brennock location, day-to-day coordination falls to Aaa Co, Bbb Co, Ccc Co, Ddd Co, Eee Co, "
                "Fff Co and the Quillmere group.")
    res = ab.heldout_metrics([heldout_record("p1", "falls_to", sentence, "Quillmere")], object(), "u099",
                             max_df=40, max_terms=6, df=lambda c, u, terms, **kw: {t: 0 for t in terms})
    pair = res["pairs"][0]
    assert pair["intermediate_extracted"] is True and pair["intermediate_kept"] is False and pair["n_kept"] == 6
    assert res["mean_surviving_non_intermediate"] == 6 and res["control_fire_rate"] == 1.0


def test_heldout_metrics_note_states_df_zero_or_the_value():
    rec = [heldout_record("p1", "falls_to", "At the Brennock location, coordination falls to the Quillmere group.",
                          "Quillmere")]
    zero = ab.heldout_metrics(rec, None, "u", max_df=40, max_terms=6, df=lambda c, u, t, **kw: {x: 0 for x in t})
    assert zero["note"] == ("Held-out intermediates have df 0 (max 0) among the all-staff asker's chunks on build 1, "
                            "so the max_df filter removes none of them; the kept-after-filter rate measures only "
                            "loss to the max_terms cap")
    two = ab.heldout_metrics(rec, None, "u", max_df=40, max_terms=6, df=lambda c, u, t, **kw: {x: 2 for x in t})
    assert "df 2" in two["note"] and "<= max_df 40" in two["note"]
    big = ab.heldout_metrics(rec, None, "u", max_df=40, max_terms=6, df=lambda c, u, t, **kw: {x: 41 for x in t})
    assert "df 41" in big["note"] and "> max_df 40" in big["note"] and big["intermediate_kept_rate"] == 0


def test_heldout_metrics_bridge_intermediates_match_the_eval_bridge_questions():
    from eval.common import load_questions

    mapping = ab.bridge_intermediates()
    bridge_ids = [q["id"] for q in load_questions(None) if q.get("hard_kind") == "bridge"]
    assert sorted(mapping) == sorted(bridge_ids) and len(mapping) == 10
    assert mapping["q-hard-021"] == "Harrowgate" and mapping["q-hard-024"] == "Southern Arc"
    assert mapping["q-hard-030"] == "Northshore"


def test_heldout_metrics_eval_set_extraction_uses_the_top_docs_chunks():
    from app.retrieval import Hit

    questions = [{"id": "q-hard-024", "hard_kind": "bridge", "asker": "u011",
                  "question": "What is the expense approval limit for managers based in Perth?"},
                 {"id": "q-hard-021", "hard_kind": "bridge", "asker": "u032",
                  "question": "How much can someone posted at the Halifax cross-dock claim for lunch each day?"},
                 {"id": "q-single-001", "hard_kind": None, "asker": "u001", "question": "x"}]
    hits = {
        "q-hard-024": [Hit("LDR-00003#0", "LDR-00003", "T", "Corvane's Perth office reports into the Southern Arc region.",
                           1.0, None)],
        "q-hard-021": [Hit("OPS-00019#0", "OPS-00019", "T", "Nothing relevant at Halifax here.", 1.0, None),
                       Hit("HR-00020#0", "HR-00020", "T", "The Halifax cross-dock is with the Harrowgate unit.", 1.0, None)],
    }
    by_question = {q["question"]: q["id"] for q in questions}
    res = ab.eval_set_extraction(questions, object(), "src", max_df=40, max_terms=6,
                                 search=lambda asker, question, **kw: (hits[by_question[question]], []),
                                 df=lambda c, u, terms, **kw: {t: 1 for t in terms})
    assert res["n"] == 2 and res["extracted_rate"] == 0.5 and res["kept_rate"] == 0.5
    rows = {r["question_id"]: r for r in res["questions"]}
    assert rows["q-hard-024"]["extracted"] and rows["q-hard-024"]["top_doc"] == "LDR-00003"
    assert not rows["q-hard-021"]["extracted"]                     # Harrowgate is only in the second doc


# --- paid, leak, latency (T13) --------------------------------------------------------------------------------
def ab_data(**kw) -> dict:
    data = {"preregistration": BLOCK, "precheck": {"passed": True}, "builds": [{"n": 1}], "runs": []}
    data.update(kw)
    return data


def run(arm, build, counted=True, run_id=None):
    return {"arm": arm, "build": build, "counted": counted, "run_id": run_id or f"q2ab-{arm}-b{build}"}


def test_paid_order_follows_the_preregistered_arm_order():
    assert ab.next_run_id(ab_data(), "control", 1) == "q2ab-control-b1"
    with pytest.raises(ab.Refused, match="next is control"):
        ab.next_run_id(ab_data(), "treatment", 1)
    assert ab.next_run_id(ab_data(runs=[run("control", 1)]), "treatment", 1) == "q2ab-treatment-b1"
    with pytest.raises(ab.Refused, match="both counted"):
        ab.next_run_id(ab_data(runs=[run("control", 1), run("treatment", 1)]), "control", 1)
    b2 = ab_data(builds=[{"n": 1}, {"n": 2}], runs=[run("control", 1), run("treatment", 1)])
    assert ab.next_run_id(b2, "treatment", 2) == "q2ab-treatment-b2"
    with pytest.raises(ab.Refused, match="next is treatment"):
        ab.next_run_id(b2, "control", 2)
    with pytest.raises(ab.Refused, match="not the latest"):
        ab.next_run_id(b2, "control", 1)
    with pytest.raises(ab.Refused, match="precheck"):
        ab.next_run_id(ab_data(precheck={"passed": False}), "control", 1)
    with pytest.raises(ab.Refused):
        ab.next_run_id(ab_data(result="fail", failed_at="precheck"), "control", 1)


def test_paid_repeat_rule_allows_one_r2_then_refuses():
    first_bad = ab_data(runs=[run("control", 1, counted=False)])
    assert ab.next_run_id(first_bad, "control", 1) == "q2ab-control-b1-r2"
    unfinished = ab_data(runs=[{"arm": "control", "build": 1, "run_id": "q2ab-control-b1"}])
    assert ab.next_run_id(unfinished, "control", 1) == "q2ab-control-b1-r2"
    both_bad = ab_data(runs=[run("control", 1, False), run("control", 1, False, "q2ab-control-b1-r2")])
    with pytest.raises(ab.Refused, match="repeat"):
        ab.next_run_id(both_bad, "control", 1)
    with pytest.raises(ab.Refused, match="bar has failed"):
        ab.next_run_id(ab_data(bar_failed={"reason": "x"}), "treatment", 2)


@pytest.fixture
def arms(tmp_path, stage, monkeypatch) -> dict:
    """Worktrees for both arms whose HEADs are the block's commits A and B."""
    shas = {}
    for arm in ("control", "treatment"):
        wt = tmp_path / f"wt-{arm}"
        wt.mkdir()
        git(wt, "init", "-q")
        git(wt, "commit", "-q", "--allow-empty", "-m", arm)
        shas[arm] = git(wt, "rev-parse", "HEAD")
        monkeypatch.setitem(ab.WORKTREES, arm, wt)
    block = {**BLOCK, "commit_a": shas["control"], "commit_b": shas["treatment"]}
    stage["evidence"].write_text(json.dumps(ab_data(preregistration=block)))
    return shas


class EvalRun:
    """Stands in for `uv run python -m eval.run` in an arm worktree: writes summary.json and results.jsonl."""

    def __init__(self, complete=True, judge_errors=0):
        self.complete, self.judge_errors, self.calls = complete, judge_errors, []

    def __call__(self, cmd, env, cwd):
        self.calls.append((cmd, env, cwd))
        run_id = cmd[cmd.index("--run-id") + 1]
        run_dir = Path(cwd) / "runs" / f"eval-{run_id}"
        run_dir.mkdir(parents=True)
        rows = [{"question_id": "q1", "judge": {"correct": True, "faithful": False},
                 "second_hop": {"enabled": True, "fired": True, "n_terms": 5, "n_terms_kept": 2, "added": ["A#0"]}},
                {"question_id": "q2", "judge": None,
                 "second_hop": {"enabled": True, "fired": False, "n_terms": 1, "n_terms_kept": 0, "added": []}},
                {"question_id": "q3", "judge": {"correct": False, "faithful": True}, "second_hop": None}]
        (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary = {"usd": 1.23, "complete": self.complete, "judge_errors": self.judge_errors,
                   "permission_denied": {"n": 8, "refused": 8, "unrefused": []},
                   **{m: 0.5 for m in ab.RUN_METRICS}}
        (run_dir / "summary.json").write_text(json.dumps(summary))
        return 0


def test_paid_writes_the_start_record_then_the_run_fields(stage, arms):
    runner = EvalRun()
    assert ab.paid("control", 1, runner=runner) == 0
    [(cmd, env, cwd)] = runner.calls
    assert cmd == ["uv", "run", "python", "-m", "eval.run", "--model", "real", "--judge", "real", "--max-usd", "1.5",
                   "--run-id", "q2ab-control-b1", "--database", "raas_q2ab"]
    assert Path(cwd) == ab.WORKTREES["control"] and env["DATABASE_URL"] == Q2AB_URL
    [r] = evidence_of(stage)["runs"]
    start = {"arm", "build", "run_id", "prereg_sha", "prereg_block_sha256", "started_at", "worktree", "git_sha"}
    assert start <= set(r)
    assert (r["arm"], r["build"], r["run_id"], r["git_sha"]) == ("control", 1, "q2ab-control-b1", arms["control"])
    assert (r["prereg_sha"], r["prereg_block_sha256"]) == ("a" * 40, "b" * 64)
    assert r["usd"] == 1.23 and r["counted"] is True and r["unfaithful_rows"] == 1
    assert r["second_hop_fired"] == 1 and r["second_hop_terms_dropped_by_df"] == 4
    assert r["permission_denied"]["refused"] == 8 and r["judge_correct"] == 0.5


def test_paid_start_record_survives_a_crashed_run(stage, arms):
    def crash(cmd, env, cwd):
        assert [r["run_id"] for r in evidence_of(stage)["runs"]] == ["q2ab-control-b1"]
        return 1
    assert ab.paid("control", 1, runner=crash) == 1
    [r] = evidence_of(stage)["runs"]
    assert r["counted"] is False and r["complete"] is False and r["exit_code"] == 1


def test_paid_second_bad_run_fails_the_bar(stage, arms):
    assert ab.paid("control", 1, runner=EvalRun(judge_errors=1)) == 1
    assert ab.paid("control", 1, runner=EvalRun(complete=False)) == 1
    data = evidence_of(stage)
    assert [r["run_id"] for r in data["runs"]] == ["q2ab-control-b1", "q2ab-control-b1-r2"]
    assert data["bar_failed"]["run_id"] == "q2ab-control-b1-r2"
    with pytest.raises(ab.Refused, match="bar has failed"):
        ab.paid("control", 1, runner=EvalRun())


def test_paid_refuses_a_worktree_at_the_wrong_commit(stage, arms):
    git(ab.WORKTREES["control"], "commit", "-q", "--allow-empty", "-m", "drift")
    runner = EvalRun()
    with pytest.raises(ab.Refused, match="commit_a"):
        ab.paid("control", 1, runner=runner)
    assert runner.calls == [] and evidence_of(stage)["runs"] == []


def test_paid_refuses_outside_coord_and_before_the_tag(stage, arms, monkeypatch):
    monkeypatch.delenv(ab.COORD_ENV)
    with pytest.raises(ab.Refused, match="coord"):
        ab.paid("control", 1, runner=EvalRun())
    monkeypatch.setenv(ab.COORD_ENV, "paid")
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState(None, None, "no tag"))
    assert ab.main(["paid", "--arm", "control", "--build", "1"]) == 2


def sweep_runner(summary: dict, code: int = 0):
    calls = []

    def runner(cmd, env, cwd):
        calls.append((cmd, env, cwd))
        return subprocess.CompletedProcess(cmd, code, stdout="noise\n" + json.dumps(summary) + "\n", stderr="")
    return runner, calls


def test_leak_runs_the_full_sweep_from_worktree_b_after_both_build1_runs(stage, arms):
    runner, calls = sweep_runner({"leaks": 0, "filter_mismatches": 0, "recheck_failures": 0, "seconds": 812.4,
                                  "path": "/x/leak.json"})
    with pytest.raises(ab.Refused, match="counted control and treatment"):
        ab.leak(runner=runner)
    set_evidence(stage, runs=[run("control", 1), run("treatment", 1)])
    assert ab.leak(runner=runner) == 0
    [(cmd, env, cwd)] = calls
    assert cmd[:6] == ["uv", "run", "python", "-m", "eval.leak_sweep", "--full"]
    assert Path(cwd) == ab.WORKTREES["treatment"] and env["DATABASE_URL"] == Q2AB_URL
    lf = evidence_of(stage)["leak_full"]
    assert {k: lf[k] for k in ("leaks", "filter_mismatches", "recheck_failures", "seconds", "path")} == {
        "leaks": 0, "filter_mismatches": 0, "recheck_failures": 0, "seconds": 812.4, "path": "/x/leak.json"}


def test_leak_refuses_after_build2_or_on_another_database(stage, arms, monkeypatch):
    runner, calls = sweep_runner({})
    set_evidence(stage, builds=[{"n": 1}, {"n": 2}], runs=[run("control", 1), run("treatment", 1)])
    with pytest.raises(ab.Refused, match="build 1"):
        ab.leak(runner=runner)
    set_evidence(stage, builds=[{"n": 1}])
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5435/raas")
    with pytest.raises(ab.Refused, match="raas_q2ab"):
        ab.leak(runner=runner)
    assert calls == []


def test_latency_validity_at_the_allowance_boundary():
    assert ab.window_valid([1.0, 4.5], 100.0, 100.0) is True
    assert ab.window_valid([1.0, 4.51], 100.0, 100.0) is False
    assert ab.window_valid([], 1.0, 1.0) is False
    assert ab.gate_open((3.0, 4.0, 9.0)) and not ab.gate_open((3.01, 1.0, 1.0)) and not ab.gate_open((1.0, 4.01, 1.0))


QS = [{"id": f"q{i}", "asker": "u001", "question": f"question {i}"} for i in range(4)]


class Clock:
    def __init__(self, jump_at_end: float = 0.0):
        self.t, self.jump, self.calls = 1000.0, jump_at_end, 0

    def mono(self):
        self.t += 0.001
        return self.t

    def wall(self):
        self.calls += 1
        return self.t + (self.jump if self.calls > 1 else 0.0)


def hop_search(seen=None, check=None):
    from app.second_hop import SecondHop

    def search(asker, question, *, conn, source_dir, enabled):
        if check:
            check()
        if seen is not None:
            seen.append(enabled)
        return SecondHop([], [], fired=enabled and question.endswith("1"))
    return search


def test_latency_window_samples_decide_validity(locks):
    loads = iter([(2.0, 2.0, 2.0)] + [(4.5, 2.0, 2.0)] * 10_000)
    clock = Clock()
    seen = []
    res = ab.latency_run(QS, None, "src", root=locks, search=hop_search(seen), load=lambda: next(loads),
                         sleep=lambda s: None, wall=clock.wall, mono=clock.mono, poll=1, sample_every=0.001,
                         recheck=Path("/nonexistent"))
    w = res["windows"][0]
    assert res["valid"] is True and w["load_max_1m"] == 4.5 and res["attempts_used"] == 1
    assert res["allowance"] == 1.5 and res["allowance_source"].startswith("_followup-brief.md")
    assert {"df_ms", "note_10x", "windows"} <= set(res)
    assert res["n_timings"] == {"off": 20, "on": 20} and len(seen) == 2 * 4 * 6
    assert seen[:4] == [False, True, True, False] and res["fired_rate"] == 0.25
    loads2 = iter([(2.0, 2.0, 2.0)] + [(4.51, 2.0, 2.0)] * 10_000)
    res2 = ab.latency_run(QS, None, "src", root=locks, search=hop_search(), load=lambda: next(loads2),
                          sleep=lambda s: None, wall=Clock().wall, mono=Clock().mono, poll=1, sample_every=0.001,
                          attempts=1, wait_max=0, recheck=Path("/nonexistent"))
    assert res2["valid"] is False and res2["windows"][0]["load_max_1m"] == 4.51


def test_latency_a_60s_wall_clock_jump_invalidates_the_window(locks):
    clock = Clock(jump_at_end=60.0)
    res = ab.latency_run(QS, None, "src", root=locks, search=hop_search(), load=lambda: (1.0, 1.0, 1.0),
                         sleep=lambda s: None, wall=clock.wall, mono=clock.mono, poll=1, sample_every=0.001,
                         attempts=1, recheck=Path("/nonexistent"))
    assert res["valid"] is False and res["windows"][0]["wall_s"] - res["windows"][0]["mono_s"] > 30


def test_latency_holds_q2_heavy_only_while_the_window_runs(locks):
    loads = iter([(9.0, 9.0, 9.0)] * 4 + [(1.0, 1.0, 1.0)] * 10_000)
    polls = []

    def sleep(s):
        polls.append((locks / ab.Q2_LOCK).exists())

    in_window = []
    res = ab.latency_run(QS, None, "src", root=locks, load=lambda: next(loads), sleep=sleep,
                         search=hop_search(check=lambda: in_window.append((locks / ab.Q2_LOCK).is_dir())),
                         wall=Clock().wall, mono=Clock().mono, poll=30, sample_every=0.001,
                         recheck=Path("/nonexistent"))
    assert polls == [False] * 4 and in_window and all(in_window)
    assert not (locks / ab.Q2_LOCK).exists() and res["valid"] is True and res["attempts_used"] == 1


def test_latency_q1_window_after_the_gate_opens_sends_it_back_to_waiting(locks):
    appeared = []

    def q1_starts():
        if not appeared:
            appeared.append(1)
            put_lock(locks, ab.Q1_LOCK, os.getpid())

    def sleep(s):
        assert not (locks / ab.Q2_LOCK).exists()
        if (locks / ab.Q1_LOCK).exists():
            import shutil
            shutil.rmtree(locks / ab.Q1_LOCK)

    res = ab.latency_run(QS, None, "src", root=locks, search=hop_search(), load=lambda: (1.0, 1.0, 1.0), sleep=sleep,
                         after_acquire=q1_starts, wall=Clock().wall, mono=Clock().mono, poll=30, sample_every=0.001,
                         recheck=Path("/nonexistent"))
    assert res["lock_waits"] == 1 and res["attempts_used"] == 1 and res["valid"] is True
    assert len(res["windows"]) == 1 and not (locks / ab.Q2_LOCK).exists()


def test_latency_times_count_df_separately(locks, monkeypatch):
    from app.second_hop import SecondHop

    def search(asker, question, *, conn, source_dir, enabled):
        if enabled:
            ab.hop.count_df(conn, asker, ["X"], max_df=40, exclude_superseded=True)
        return SecondHop([], [], fired=enabled)
    original = ab.hop.count_df
    monkeypatch.setattr(ab.hop, "count_df", lambda *a, **kw: {"X": 1})
    res = ab.latency_run(QS, None, "src", root=locks, search=search, load=lambda: (1.0, 1.0, 1.0),
                         sleep=lambda s: None, wall=Clock().wall, mono=Clock().mono, sample_every=0.001,
                         recheck=Path("/nonexistent"))
    assert res["df_ms"]["n"] == 20 and res["df_ms"]["p95"] is not None and res["fired_rate"] == 1.0
    assert ab.hop.count_df is not original                          # restored to the monkeypatched stub


def test_latency_note_10x_reads_the_recheck_file_or_says_unconfirmed(tmp_path):
    assert ab.note_10x(tmp_path / "absent.json").endswith("(or 514 ms, unconfirmed, if that file is absent)")
    f = tmp_path / "latency-recheck.json"
    f.write_text(json.dumps({"windows": [{"scale": "1x", "valid": True, "p95_ms": 10.0},
                                         {"scale": "10x", "valid": False, "p95_ms": 900.0},
                                         {"scale": "10x", "valid": True, "p95_ms": 120.5}]}))
    assert "(120.5 ms at 10x, so up to about 241.0 ms)" in ab.note_10x(f)


def test_latency_refuses_before_the_tag(stage, monkeypatch):
    set_evidence(stage, builds=[{"n": 1}])
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState(None, None, "no tag"))
    monkeypatch.delenv(ab.COORD_ENV)
    assert ab.main(["latency"]) == 2


# --- report and the decision (T14) ----------------------------------------------------------------------------
def qrow(i, *, correct, refusal_ok, faithful=True, shown=None):
    from eval import metrics

    qid = f"q{i}"
    return {"question_id": qid, "category": "hard" if i % 2 else "single", "expect_refusal": False,
            "answer": "an answer" if refusal_ok else metrics.no_answer_text(),
            "retrieved": [{"chunk_id": c} for c in (shown or [f"{qid}a", f"{qid}b"])],
            "judge": {"correct": correct, "faithful": faithful}}


def arm_rows(correct, refusal_ok, *, total=20, unfaithful=(), shown=None):
    shown = shown or {}
    return [qrow(i, correct=i < correct, refusal_ok=i < refusal_ok, faithful=f"q{i}" not in unfaithful,
                 shown=shown.get(f"q{i}")) for i in range(total)]


def base_rows(jc=(3, 3, 3), rc=(4, 4, 4)) -> dict:
    """Per build: control 10 correct, 12 refusal-correct; treatment ahead by jc[n-1] and rc[n-1]."""
    return {n: {"control": arm_rows(10, 12), "treatment": arm_rows(10 + jc[n - 1], 12 + rc[n - 1])}
            for n in (1, 2, 3)}


def decision_data() -> dict:
    runs = [{"run_id": f"q2ab-{arm}-b{n}", "arm": arm, "build": n, "counted": True, "complete": True,
             "judge_errors": 0, "permission_denied": {"n": 8, "refused": 8}, "judge_faithful": 0.9, "usd": 0.7}
            for n in (1, 2, 3) for arm in ab.ARM_ORDER[n]]
    return {"preregistration": BLOCK, "precheck": {"passed": True},
            "builds": [{"n": n, "retrieval": {"off": {"leak_rate": 0.0}, "on": {"leak_rate": 0.0}}} for n in (1, 2, 3)],
            "runs": runs, "leak_full": {"leaks": 0, "filter_mismatches": 0, "recheck_failures": 0}}


def no_loss(n, flag):
    return retrieval_json([rq("n0", "normal", True), rq("n1", "normal", False)], flag=flag)


def test_decision_passes_on_the_base_case():
    d = ab.decide(decision_data(), base_rows(), no_loss)
    assert d["result"] == "pass" and d["failed_at"] is None
    assert d["changed_input_rows"] == {1: [], 2: [], 3: []}
    assert d["checks"]["improvement"]["judge_correct"]["delta"] == 9
    assert d["checks"]["improvement"]["refusal_correct"]["delta"] == 12


def test_decision_one_more_unfaithful_t_row_on_a_changed_input_row_fails():
    rows = base_rows()
    rows[2]["treatment"] = arm_rows(13, 16, unfaithful={"q1"}, shown={"q1": ["q1a", "zz#0"]})
    d = ab.decide(decision_data(), rows, no_loss)
    assert d["changed_input_rows"][2] == ["q1"]
    assert d["unfaithful"]["changed_input"] == {"C": 0, "T": 1}
    assert d["checks"]["must_not_drop"]["changed_input_unfaithful"]["pass"] is False
    assert d["result"] == "fail" and "must_not_drop.changed_input_unfaithful" in d["failed_at"]


def test_decision_an_unfaithful_t_row_on_an_unchanged_input_passes_and_is_reported():
    rows = base_rows()
    rows[3]["treatment"] = arm_rows(13, 16, unfaithful={"q4", "q5"})
    rows[3]["control"] = arm_rows(10, 12, unfaithful={"q6"})
    d = ab.decide(decision_data(), rows, no_loss)
    assert d["changed_input_rows"][3] == []
    assert d["unfaithful"] == {"changed_input": {"C": 0, "T": 0}, "all_rows": {"C": 1, "T": 2}}
    assert d["checks"]["must_not_drop"]["reported_not_gated"]["all_rows_unfaithful"] == {"C": 1, "T": 2}
    assert d["result"] == "pass"


def test_decision_a_first_hop_only_order_difference_counts_as_changed():
    rows = base_rows()
    rows[1]["treatment"] = arm_rows(13, 16, shown={"q2": ["q2b", "q2a"]})
    assert ab.changed_input_rows(rows[1]["control"], rows[1]["treatment"]) == ["q2"]
    assert ab.decide(decision_data(), rows, no_loss)["changed_input_rows"][1] == ["q2"]


def test_decision_one_normal_tier_recall_loss_on_one_build_fails():
    def retrieval(n, flag):
        lost = n == 2 and flag == "on"
        return retrieval_json([rq("n0", "normal", not lost), rq("n1", "normal", False)], flag=flag)
    d = ab.decide(decision_data(), base_rows(jc=(10, 10, 10)), retrieval)
    nr = d["checks"]["must_not_drop"]["normal_recall"]
    assert nr["lost_by_build"] == {"1": [], "2": ["n0"], "3": []} and nr["pass"] is False
    assert d["result"] == "fail"


@pytest.mark.parametrize("jc, passes", [((2, 2, 2), False), ((3, 2, 2), True)])
def test_decision_judge_correct_improvement_boundary_6_7(jc, passes):
    d = ab.decide(decision_data(), base_rows(jc=jc), no_loss)
    assert d["checks"]["improvement"]["judge_correct"]["delta"] == sum(jc)
    assert d["checks"]["improvement"]["judge_correct"]["pass"] is passes
    assert (d["result"] == "pass") is passes


@pytest.mark.parametrize("rc, passes", [((3, 3, 3), False), ((4, 3, 3), True)])
def test_decision_refusal_improvement_boundary_9_10(rc, passes):
    d = ab.decide(decision_data(), base_rows(rc=rc), no_loss)
    assert d["checks"]["improvement"]["refusal_correct"]["delta"] == sum(rc)
    assert d["checks"]["improvement"]["refusal_correct"]["pass"] is passes
    assert (d["result"] == "pass") is passes


@pytest.mark.parametrize("breach", ["leak_full", "leak_rate", "refused", "judge_errors"])
def test_decision_each_must_hold_breach_fails(breach):
    data = decision_data()
    if breach == "leak_full":
        data["leak_full"]["filter_mismatches"] = 1
    elif breach == "leak_rate":
        data["builds"][2]["retrieval"]["on"]["leak_rate"] = 0.01
    elif breach == "refused":
        data["runs"][3]["permission_denied"]["refused"] = 7
    else:
        data["runs"][0]["judge_errors"] = 1
    d = ab.decide(data, base_rows(), no_loss)
    assert d["result"] == "fail" and any(f.startswith("must_hold.") for f in d["failed_at"])


def test_decision_is_pending_until_every_pair_and_the_sweep_exist():
    rows = base_rows()
    del rows[3]
    assert ab.decide(decision_data(), rows, no_loss)["result"] is None
    data = decision_data()
    data["leak_full"] = None
    assert ab.decide(data, base_rows(), no_loss)["result"] is None
    assert ab.decide({**decision_data(), "bar_failed": {"reason": "x"}}, base_rows(), no_loss)["failed_at"] == "repeat_rule"


def write_run(root: Path, run_id: str, rows: list[dict]) -> str:
    d = root / "runs" / f"eval-{run_id}"
    d.mkdir(parents=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(d)


TAG_SHA = "a" * 40                                                  # the stage fixture's q2-prereg commit


def stage_full_ab(stage, rows=None) -> dict:
    rows = rows or base_rows()
    data = decision_data()
    block = {**BLOCK, "tuning_note": ab.TUNING_NOTE, "spend": ab.SPEND}
    data["preregistration"] = block
    data["preregistration_sha256"] = ab.block_sha256(block)
    for r in data["runs"]:
        r["run_dir"] = write_run(stage["root"], r["run_id"], rows[r["build"]][r["arm"]])
        r["second_hop_fired"] = 5 if r["arm"] == "treatment" else 0
        r["second_hop_terms_dropped_by_df"] = 11
    data["runs"].append({"run_id": "q2ab-control-b1-r2", "arm": "control", "build": 1, "counted": False,
                         "usd": 0.2})
    for rec in [*data["builds"], data["precheck"], *data["runs"]]:
        rec["prereg_sha"] = TAG_SHA
    for n in (1, 2, 3):
        for flag in ("off", "on"):
            p = stage["root"] / ab.retrieval_rel(n, flag)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(no_loss(n, flag)))
    ab.write_evidence(data, stage["evidence"])
    return data


def block_bytes(stage) -> str:
    """The block as it sits in the file: key order and values as written."""
    return json.dumps(json.loads(stage["evidence"].read_text(), object_pairs_hook=lambda kv: dict(kv))["preregistration"])


QUESTIONS = [{"id": f"q{i}", "category": "hard" if i % 2 else "single", "hard_kind": "bridge" if i % 2 else None}
             for i in range(20)]


def test_report_writes_every_field_and_keeps_the_block_byte_identical(stage):
    stage_full_ab(stage)
    before = block_bytes(stage)
    calls = []

    def fake_breakdown(runs, questions_path=None):
        calls.append(runs)
        return {"per_run": {}, "runs": [str(d) for d, _ in runs]}
    assert ab.report(questions=QUESTIONS, breakdown_fn=fake_breakdown) == 0
    data = evidence_of(stage)
    assert block_bytes(stage) == before
    assert data["preregistration_sha256"] == ab.block_sha256(data["preregistration"])
    assert data["result"] == "pass"
    assert {"checks", "unfaithful", "asymmetry_note", "per_category", "flips", "breakdown", "spend", "corpus_note",
            "tuning_note", "second_hop", "judge_faithful", "reported_metrics"} <= set(data)
    assert set(data["checks"]) == {"must_hold", "must_not_drop", "improvement"}
    assert [b["changed_input_rows"] for b in data["builds"]] == [[], [], []]
    assert set(data["per_category"]) == {"single", "hard", "hard:bridge"}
    assert data["per_category"]["hard:bridge"]["C"]["judge_correct"] == 3 * 5      # q1,q3,..,q9 correct in C
    assert data["per_category"]["single"]["T"]["false_refusals"] == 3 * 2          # q16, q18 refused in T
    assert data["flips"]["gained"] == [{"question_id": q, "builds": [1, 2, 3]} for q in ("q10", "q11", "q12")]
    assert data["flips"]["lost"] == []
    assert [[Path(r).name for r in (rk for _, rk in runs)] for runs in calls] == [["ranks-b1.json", "ranks-b2.json",
                                                                                   "ranks-b3.json"]] * 2
    assert data["breakdown"]["treatment"]["runs"][0].endswith("eval-q2ab-treatment-b1")
    assert data["spend"]["per_run"]["q2ab-control-b1-r2"] == 0.2 and data["spend"]["total_usd"] == 4.4
    assert data["spend"]["planned_usd"] == {"ab": 4.14, "pr_gate": 0.69, "total": 4.83}
    assert data["spend"]["worst_case_usd"]["total"] == 9.66
    assert data["second_hop"]["q2ab-treatment-b2"] == {"fired": 5, "fire_rate": 0.25, "terms_dropped_by_df": 11}
    assert data["tuning_note"] == ab.TUNING_NOTE and "corpus/text.py:5" in data["corpus_note"]
    assert "rare filler person names" in data["corpus_note"]


def test_report_twice_leaves_the_block_alone(stage):
    stage_full_ab(stage)
    before = block_bytes(stage)
    for _ in range(2):
        assert ab.report(questions=QUESTIONS, breakdown_fn=lambda runs, questions_path=None: {}) == 0
    assert block_bytes(stage) == before


def test_report_after_a_precheck_fail_writes_every_key_in_one_shape(stage):
    set_evidence(stage, builds=[{"n": 1, "retrieval": {"off": {"leak_rate": 0}, "on": {"leak_rate": 0}},
                                 "prereg_sha": TAG_SHA}],
                 precheck={"passed": False, "failed_checks": ["fully_recalled_gain"], "prereg_sha": TAG_SHA},
                 result="fail",
                 failed_at="precheck", runs=[])
    called = []
    assert ab.report(questions=QUESTIONS, breakdown_fn=lambda *a, **k: called.append(1)) == 0
    data = evidence_of(stage)
    assert data["result"] == "fail" and data["failed_at"] == "precheck" and called == []
    assert data["breakdown"] == {"control": None, "treatment": None}
    assert data["flips"] == {"gained": [], "lost": []} and data["second_hop"] == {}
    assert data["unfaithful"] == {"changed_input": {"C": 0, "T": 0}, "all_rows": {"C": 0, "T": 0}}
    assert data["spend"]["total_usd"] == 0 and data["leak_full"] is None and data["latency"] is None
    assert data["per_category"]["hard:bridge"] == {"C": {"judge_correct": 0, "false_refusals": 0},
                                                   "T": {"judge_correct": 0, "false_refusals": 0}}
    assert data["builds"][0]["changed_input_rows"] == []


def test_report_records_a_breakdown_error_without_failing(stage):
    stage_full_ab(stage)

    def boom(runs, questions_path=None):
        raise RuntimeError("no calls")
    assert ab.report(questions=QUESTIONS, breakdown_fn=boom) == 0
    assert evidence_of(stage)["breakdown"]["control"] == {"error": "RuntimeError: no calls"}


def test_report_refuses_before_the_tag(stage, monkeypatch):
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState(None, None, "no tag"))
    assert ab.main(["report"]) == 2


def test_report_writes_the_prereg_tag_and_the_sha_it_points_to(stage):
    stage_full_ab(stage)
    assert ab.report(questions=QUESTIONS, breakdown_fn=lambda runs, questions_path=None: {}) == 0
    data = evidence_of(stage)
    assert data["prereg_tag"] == "q2-prereg" and data["prereg_sha"] == TAG_SHA
    assert {r["prereg_sha"] for r in [*data["builds"], data["precheck"], *data["runs"]]} == {TAG_SHA}


@pytest.mark.parametrize("where", ["build", "precheck", "run", "missing"])
def test_report_refuses_a_record_whose_prereg_sha_differs(stage, where):
    data = stage_full_ab(stage)
    if where == "build":
        data["builds"][1]["prereg_sha"] = "c" * 40
    elif where == "precheck":
        data["precheck"]["prereg_sha"] = "c" * 40
    elif where == "run":
        data["runs"][-1]["prereg_sha"] = "c" * 40
    else:
        del data["runs"][2]["prereg_sha"]
    ab.write_evidence(data, stage["evidence"])
    before = stage["evidence"].read_text()
    with pytest.raises(ab.Refused, match="prereg_sha"):
        ab.report(questions=QUESTIONS, breakdown_fn=lambda runs, questions_path=None: {})
    assert stage["evidence"].read_text() == before
    assert ab.main(["report"]) == 2


def test_report_refuses_when_the_local_tag_has_moved(stage, monkeypatch):
    stage_full_ab(stage)
    monkeypatch.setattr(ab, "prereg_state", lambda repo=None, evidence=None: ab.PreregState(
        TAG_SHA, None, "local q2-prereg (d...) differs from origin's"))
    with pytest.raises(ab.Refused, match="differs from origin"):
        ab.report(questions=QUESTIONS, breakdown_fn=lambda runs, questions_path=None: {})


def test_report_output_carries_no_absolute_home_path(stage, monkeypatch):
    root = stage["root"]
    monkeypatch.setattr(ab, "WT_PARENT", root)
    data = stage_full_ab(stage)
    data["leak_full"].update(path=str(root / "q2" / "runs" / "q2ab" / "leak-x.json"), worktree=str(root / "q2-ab-on"))
    ab.write_evidence(data, stage["evidence"])

    def breakdown(runs, questions_path=None):
        return {"inputs": {"runs": [{"dir": str(d)} for d, _ in runs]}}
    for _ in range(2):                                      # the second report reads the relative run dirs back
        assert ab.report(questions=QUESTIONS, breakdown_fn=breakdown) == 0
        text = stage["evidence"].read_text()
        assert str(root) not in text and str(Path.home()) not in text
        out = evidence_of(stage)
        assert out["result"] == "pass" and out["runs"][0]["run_dir"] == "runs/eval-q2ab-control-b1"
        assert out["leak_full"]["path"] == "q2/runs/q2ab/leak-x.json" and out["leak_full"]["worktree"] == "q2-ab-on"
        assert out["breakdown"]["control"]["inputs"]["runs"][0]["dir"] == "runs/eval-q2ab-control-b1"


def test_paid_and_leak_record_paths_relative_to_the_worktrees_parent(stage, arms, monkeypatch):
    monkeypatch.setattr(ab, "WT_PARENT", stage["root"])
    assert ab.paid("control", 1, runner=EvalRun()) == 0
    [r] = evidence_of(stage)["runs"]
    assert r["worktree"] == "wt-control" and r["run_dir"] == "wt-control/runs/eval-q2ab-control-b1"
    set_evidence(stage, runs=[run("control", 1), run("treatment", 1)])
    runner, _ = sweep_runner({"leaks": 0, "filter_mismatches": 0, "recheck_failures": 0, "seconds": 1.0,
                              "path": str(stage["root"] / "q2" / "runs" / "q2ab" / "leak.json")})
    assert ab.leak(runner=runner) == 0
    lf = evidence_of(stage)["leak_full"]
    assert lf["worktree"] == "wt-treatment" and lf["path"] == "q2/runs/q2ab/leak.json"


@pytest.mark.parametrize("how", ["results_missing", "run_dir_missing", "relative_elsewhere"])
def test_report_refuses_a_counted_run_without_its_results_and_writes_nothing(stage, monkeypatch, how):
    data = stage_full_ab(stage)
    run = data["runs"][3]
    if how == "results_missing":
        (Path(run["run_dir"]) / "results.jsonl").unlink()
    elif how == "run_dir_missing":
        del run["run_dir"]
    else:                                                   # a relative dir read from another checkout's parent
        run["run_dir"] = "q2-ab-off/runs/eval-q2ab-control-b2"
        monkeypatch.setattr(ab, "WT_PARENT", stage["root"] / "elsewhere")
    ab.write_evidence(data, stage["evidence"])
    before = stage["evidence"].read_text()
    with pytest.raises(ab.Refused, match=run["run_id"]):
        ab.report(questions=QUESTIONS, breakdown_fn=lambda runs, questions_path=None: {})
    assert stage["evidence"].read_text() == before
    assert ab.main(["report"]) == 2
    assert stage["evidence"].read_text() == before
