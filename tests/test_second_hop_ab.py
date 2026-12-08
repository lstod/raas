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
DEPLOYMENT = (Path(ab.config.ROOT) / "config" / "deployment.yaml").read_text()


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
