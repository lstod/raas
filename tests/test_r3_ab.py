"""Round-3 harness (`scripts/r3_ab.py`): the suite guard and role secret (AC-8), frozen constants, the statement
guard and the driver lock (AC-13, AC-19, AC-20), preregister (AC-1, AC-2, AC-19, AC-24), verify and order
(AC-1, AC-2, AC-9, AC-26), integrity (AC-9), embed-rate and the embed probe (AC-14), builds (AC-10), recall
passes (AC-11), exact cells (AC-12), calibration and latency windows (AC-13) and cost (AC-17).

Offline: temp git repos with a bare origin and two arm worktrees, injected `ps`, load, clocks, catalog, `gh`,
child runner, embedders and login probe. An autouse guard fails any test that opens a database other than a
test database, so no test touches `raas`, `raas_10x`, a `raas_q1_*`, `raas_q8_*` or `raas_r3_*` database.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import psycopg
import pytest

from scripts import loadgate
from scripts import r3_ab as r3
from tests.eval_support import GitRepo, git_repo

ROOT = Path(__file__).resolve().parents[1]
QUIET = (1.0, 1.0, 1.0)
SECRET = "r3-test-only-secret-" + "k" * 32
OTHER_SECRET = "r3-test-other-secret-" + "j" * 32
PS_HEADER = "  PID  PPID COMMAND\n"
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")


# --- guards ----------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    d = tmp_path / "locks"
    monkeypatch.setenv("RAAS_LOCK_DIR", str(d))
    return d


@pytest.fixture(autouse=True)
def no_embedding_env(monkeypatch):
    monkeypatch.delenv("RAAS_EMBEDDING_MODEL", raising=False)


@pytest.fixture(autouse=True)
def connect_guard(monkeypatch):
    """Fails any test that opens a database other than a test database, through `psycopg.connect` or
    `db.connect`."""
    from psycopg.conninfo import conninfo_to_dict

    opened: list[str] = []
    real_psycopg, real_db = psycopg.connect, r3.db.connect

    def check(conninfo):
        name = conninfo_to_dict(conninfo or "").get("dbname")
        opened.append(name)
        if not r3.TEST_DB_RE.match(name or ""):
            pytest.fail(f"a test opened the database {name!r}")

    def spy_psycopg(conninfo="", *a, **kw):
        check(conninfo)
        return real_psycopg(conninfo, *a, **kw)

    def spy_db(url=None, *a, **kw):
        check(url or r3.config.database_url())
        return real_db(url, *a, **kw)

    monkeypatch.setattr(psycopg, "connect", spy_psycopg)
    monkeypatch.setattr(r3.db, "connect", spy_db)
    yield opened


def no_connect(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a refused subcommand must not open a database connection")
    monkeypatch.setattr(psycopg, "connect", refuse)
    monkeypatch.setattr(r3.db, "connect", refuse)


# --- fakes -----------------------------------------------------------------------------------------------
class FakeClock:
    """Monotonic and calendar clocks that only move when `sleep` is called; `on_sleep` runs after each sleep."""

    def __init__(self, wall: float = 1_800_000_000.0):
        self.m, self.w, self.slept = 0.0, wall, []
        self.on_sleep = None

    def mono(self) -> float:
        return self.m

    def wall(self) -> float:
        return self.w

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.m += s
        self.w += s
        if self.on_sleep is not None:
            self.on_sleep(len(self.slept))

    def clocks(self) -> loadgate.Clocks:
        return loadgate.Clocks(self.mono, self.wall, self.sleep)


def done(cmd, out=None, code: int = 0) -> subprocess.CompletedProcess:
    text = out if isinstance(out, str) else (json.dumps(out) + "\n" if out is not None else "")
    return subprocess.CompletedProcess(cmd, code, stdout=text)


def write_env(path: Path, secret: str | None, suffix: str = "") -> None:
    lines = [f"RAAS_TEST_DB=raas_test_r3{suffix}", f"RAAS_AGENT_TEST_DB=raas_agent_test_r3{suffix}",
             f"RAAS_TEST_APP_DB=raas_test_app_r3{suffix}"]
    if secret is not None:
        lines.insert(0, f"RAAS_SQL_SECRET={secret}")
    path.write_text("\n".join(lines) + "\n")


class DimCatalog:
    def __init__(self, dims: dict[str, int | None]):
        self.dims, self.asked = dims, []

    def column_dim(self, name: str) -> int | None:
        self.asked.append(name)
        return self.dims.get(name)


class SuiteLab:
    """A main checkout (`tmp/repo`) and a worktree `tmp/wt`, each with a `.env`, and a suite `ctx` on the worktree."""

    def __init__(self, tmp: Path, main_secret: str | None = SECRET, wt_secret: str | None = SECRET):
        self.tmp = Path(tmp)
        self.repo = git_repo(self.tmp, {".gitignore": ".env\n", "README": "x\n"})
        self.wt = self.tmp / "wt"
        self.repo.git("worktree", "add", "-q", "--detach", str(self.wt), "HEAD")
        write_env(self.repo.path / ".env", main_secret)
        write_env(self.wt / ".env", wt_secret)
        self.clock = FakeClock()
        self.probes: list[dict] = []
        self.probe_ok = True
        self.pytest_calls: list[tuple[Path, list, dict]] = []
        self.pytest_out = (0, "12 passed, 1 skipped in 1.00s\n")
        self.catalog = DimCatalog({"raas_test_r3": 384, "raas_agent_test_r3": 384, "raas_test_app_r3": 384})
        self.ctx = r3.Ctx(root=self.wt, ps=lambda: PS_HEADER, login_probe=self.probe, pytest_runner=self.pytest,
                          catalog_factory=lambda ctx: self.catalog, clocks=self.clock.clocks(), kill=lambda p, s: None,
                          out=io.StringIO())

    def probe(self) -> dict:
        rec = {"role": "u_u001", "ok": self.probe_ok}
        self.probes.append(rec)
        return rec

    def pytest(self, worktree: Path, args: list, env: dict) -> tuple[int, str]:
        self.pytest_calls.append((Path(worktree), list(args), dict(env)))
        return self.pytest_out

    def run(self, *argv) -> int:
        return r3.main([str(a) for a in argv], self.ctx)


@pytest.fixture
def suite_lab(tmp_path) -> SuiteLab:
    return SuiteLab(tmp_path)


# --- T2: suite guard, evidence I/O, role secret ---------------------------------------------------------------
def test_evidence_io_atomic_and_hash(tmp_path, monkeypatch):
    path = tmp_path / "docs" / "e.json"
    r3.write_json_atomic(path, {"b": 1, "a": [1, 2]})
    assert json.loads(path.read_text()) == {"a": [1, 2], "b": 1}
    assert r3.canonical({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()
    assert r3.block_sha256({"b": 1, "a": 2}) == hashlib.sha256(b'{"a":2,"b":1}').hexdigest()
    ev = r3.Evidence(path, {"x": {"y": None}})
    ev.save()
    assert r3.Evidence.load(path).data == {"x": {"y": None}}

    def boom(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        r3.write_json_atomic(path, {"c": 3})
    assert json.loads(path.read_text()) == {"x": {"y": None}}
    assert sorted(p.name for p in path.parent.iterdir()) == ["e.json"]


def test_evidence_io_paths_relative(tmp_path):
    root, parent = tmp_path / "raas-wt" / "r3", tmp_path / "raas-wt"
    ctx = r3.Ctx(root=root, brain=tmp_path)
    assert ctx.rel(root / "runs" / "r3" / "x.json") == "runs/r3/x.json"
    assert ctx.rel(parent / "r3-b" / "runs" / "a.json") == "r3-b/runs/a.json"
    assert ctx.rel(tmp_path / "raas" / ".cache" / "embeddings-10x.npz") == "raas/.cache/embeddings-10x.npz"
    assert ctx.rel("runs/x.json") == "runs/x.json"
    assert ctx.relativize({"p": [str(root / "a")], "q": "b"}) == {"p": ["a"], "q": "b"}
    assert ctx.worktrees == {"a": parent / "r3-a", "b": parent / "r3-b"}


@pytest.mark.parametrize("main_secret, wt_secret, want", [(SECRET, SECRET, True), (SECRET, OTHER_SECRET, False),
                                                           (SECRET, None, False), (None, SECRET, False)])
def test_secret_match_never_printed(tmp_path, capsys, main_secret, wt_secret, want):
    lab = SuiteLab(tmp_path, main_secret, wt_secret)
    assert r3.secret_match(lab.wt) is want
    record = tmp_path / "suite.json"
    code = lab.run("suite", "--worktree", lab.wt, "--record", record)
    assert code == (0 if want else 3)
    out = capsys.readouterr()
    text = out.out + out.err + lab.ctx.out.getvalue() + record.read_text()
    for value in (SECRET, OTHER_SECRET):
        assert value not in text
        assert hashlib.sha256(value.encode()).hexdigest() not in text
    assert not HEX64.findall(text.replace(r3.head(lab.wt), ""))
    assert json.loads(record.read_text())["secret_match"] is want
    assert bool(lab.pytest_calls) is want


def test_other_pytest_matches_python_not_wrapper():
    ps = PS_HEADER + "\n".join([
        "  100     1 /bin/zsh -c cd /w && uv run pytest -q tests",
        "  101   100 uv run pytest -q tests",
        "  102   101 /w/.venv/bin/python3 /w/.venv/bin/pytest -q tests",
        "  200     1 zsh -c 'uv run python -m scripts.r3_ab suite -- tests/test_r3_ab.py'",
        "  300     1 /usr/bin/python3 -m pytest agent/tests",
        "  400     1 /usr/bin/python3 -m scripts.r3_ab build a 1x 1",
        "  900     1 /w/.venv/bin/python3 -m scripts.r3_ab suite",
        "  901   900 uv run pytest -q",
        "  902   901 /w/.venv/bin/python3 /w/.venv/bin/pytest -q",
    ])
    assert r3.other_pytest(ps, own_pid=900) == ["/w/.venv/bin/python3 /w/.venv/bin/pytest -q tests",
                                                 "/usr/bin/python3 -m pytest agent/tests"]
    assert r3.other_pytest(PS_HEADER + "  1 0 /sbin/launchd\n", own_pid=900) == []


def test_suite_refuses_while_pytest_runs(suite_lab):
    suite_lab.ctx.ps = lambda: PS_HEADER + "  77     1 /x/.venv/bin/python3 /x/.venv/bin/pytest -q\n"
    rec, code = r3.suite_run(suite_lab.ctx, suite_lab.wt)
    assert code == 2 and rec["no_other_pytest"] is False and rec["refused"] == "pytest_running"
    assert not suite_lab.pytest_calls and not suite_lab.probes


def hold_lock(d: Path, name: str, pid: int = 4242) -> Path:
    path = d / name
    path.mkdir(parents=True)
    (path / "owner.json").write_text(json.dumps({"pid": pid, "id": "other suite", "started_at": "x"}))
    return path


def test_pytest_lock_serialises(suite_lab, lock_dir):
    held = hold_lock(lock_dir, r3.PYTEST_LOCK)
    rec, code = r3.suite_run(suite_lab.ctx, suite_lab.wt)
    assert code == 2 and rec["refused"] == "pytest_locked" and not suite_lab.pytest_calls
    assert sum(suite_lab.clock.slept) == r3.PYTEST_LOCK_WAIT_S and held.is_dir()

    def release_on_third(n: int) -> None:
        if n == 3:
            (held / "owner.json").unlink()
            held.rmdir()
    suite_lab.clock.slept.clear()
    suite_lab.clock.on_sleep = release_on_third
    rec, code = r3.suite_run(suite_lab.ctx, suite_lab.wt)
    assert code == 0 and len(suite_lab.pytest_calls) == 1 and len(suite_lab.clock.slept) == 3
    assert not (lock_dir / r3.PYTEST_LOCK).exists()

    seen = []

    def runner(worktree, args, env):
        seen.append((lock_dir / r3.PYTEST_LOCK / "owner.json").is_file())
        raise RuntimeError("pytest crashed")
    suite_lab.ctx.pytest_runner = runner
    with pytest.raises(RuntimeError):
        r3.suite_run(suite_lab.ctx, suite_lab.wt)
    assert seen == [True] and not (lock_dir / r3.PYTEST_LOCK).exists()


def test_suite_record_fields_and_child_env(suite_lab):
    record = suite_lab.tmp / "suite.json"
    assert suite_lab.run("suite", "--worktree", suite_lab.wt, "--record", record, "--", "-k", "x") == 0
    rec = json.loads(record.read_text())
    assert rec["commit"] == r3.head(suite_lab.wt) and rec["no_other_pytest"] is True and rec["secret_match"] is True
    assert (rec["passed"], rec["failed"], rec["skipped"]) == (12, 0, 1)
    assert rec["login_probe"] == {"role": "u_u001", "ok": True} and rec["offline_models"] is False
    assert "fastembed_cache_empty" not in rec and "test_db_dims" not in rec
    wt, args, env = suite_lab.pytest_calls[-1]
    assert wt == suite_lab.wt and args == ["-k", "x"] and env["ANTHROPIC_API_KEY"] == ""
    assert "RAAS_SQL_SECRET" not in env and "RAAS_EMBEDDING_MODEL" not in env and "RAAS_TEST_DB" not in env


def test_suite_failed_tests_exit_1(suite_lab):
    suite_lab.pytest_out = (1, "2 failed, 10 passed, 1 error in 3.00s\n")
    rec, code = r3.suite_run(suite_lab.ctx, suite_lab.wt)
    assert code == 1 and rec["failed"] == 3 and rec["passed"] == 10 and rec["login_probe"]["ok"]


@pytest.mark.parametrize("writes, empty", [(False, True), (True, False)])
def test_suite_offline_models_record(suite_lab, writes, empty):
    caches = []

    def runner(worktree, args, env):
        cache = Path(env["FASTEMBED_CACHE_PATH"])
        caches.append(cache)
        assert env["HF_HUB_OFFLINE"] == "1" and cache.is_dir() and not any(cache.iterdir())
        if writes:
            (cache / "models--Qdrant--bge-base-en-v1.5-onnx-Q").mkdir()
        return 0, "5 passed in 0.10s\n"
    suite_lab.ctx.pytest_runner = runner
    suite_lab.catalog.dims["raas_test_app_r3"] = None
    rec, code = r3.suite_run(suite_lab.ctx, suite_lab.wt, ["-q"], offline_models=True)
    assert code == 0 and rec["offline_models"] is True and rec["fastembed_cache_empty"] is empty
    assert rec["test_db_dims"] == {"raas_test_r3": 384, "raas_agent_test_r3": 384, "raas_test_app_r3": None}
    assert caches[0].exists() is writes


def test_suite_test_db_dims_only_test_databases(suite_lab):
    (suite_lab.wt / ".env").write_text(f"RAAS_SQL_SECRET={SECRET}\nRAAS_TEST_DB=raas\n"
                                       "RAAS_AGENT_TEST_DB=raas_q8_b_1x_1\nRAAS_TEST_APP_DB=raas_test_app_r3b\n")
    assert r3.read_test_db_dims(suite_lab.ctx, suite_lab.wt) == {"raas_test_app_r3b": None}
    assert suite_lab.catalog.asked == ["raas_test_app_r3b"]


def test_login_probe_failure_exits_3(suite_lab):
    suite_lab.probe_ok = False
    assert suite_lab.run("suite", "--worktree", suite_lab.wt) == 3
    rec, code = r3.suite_run(suite_lab.ctx, suite_lab.wt)
    assert code == 3 and rec["login_probe"] == {"role": "u_u001", "ok": False}


def test_login_probe_role_and_database(suite_lab, monkeypatch):
    from corpus.directory import build_directory
    from psycopg.conninfo import conninfo_to_dict

    assert r3.LOGIN_PROBE_USER == sorted(u["id"] for u in build_directory(7)["users"])[0]
    seen = []

    def fake_connect(url, **kw):
        seen.append(url)
        raise psycopg.OperationalError("password authentication failed")
    monkeypatch.setattr(psycopg, "connect", fake_connect)
    assert r3.login_probe(suite_lab.ctx) == {"role": "u_u001", "ok": False}
    info = conninfo_to_dict(seen[0])
    assert info["dbname"] == "raas" and info["user"] == "u_u001" and SECRET not in seen[0]


def test_suite_connect_guard_refuses_real_databases():
    for name in ("raas", "raas_10x", "raas_q8_b_1x_1", "raas_r3_a_1x_1"):
        with pytest.raises(pytest.fail.Exception):
            psycopg.connect(f"dbname={name} host=localhost port=1")


def test_unbuilt_subcommands_exit_1(capsys, tmp_path):
    argvs = {"build": ["a", "1x", "1"], "exact": ["b", "10x"], "latency": ["10x", "1"], "release-gate": ["ac22"]}
    for cmd in r3.PLANNED:
        ctx = r3.Ctx(root=tmp_path, ps=lambda: PS_HEADER, out=io.StringIO())
        assert r3.main([cmd, *argvs.get(cmd, [])], ctx) == 1
        assert f"not implemented: {cmd}" in capsys.readouterr().err


# --- T3: frozen constants, the statement guard and the driver lock --------------------------------------------
# Spec §4 Disclosures, copied verbatim.
SPEC_DISCLOSURES = [
    "The 90 eval questions were Q1's tuning set; S4's gain was measured on them, so improvements on them may be "
    "biased upward.",
    "Arm B's embedder, `BAAI/bge-base-en-v1.5`, was named in Liam's work order before any measurement; no other "
    "model was tried.",
    "Arm B's questions and second-hop term strings were embedded with the prefix \"Represent this sentence for "
    "searching relevant passages: \" and passages without it, as the BGE v1.5 model card suggests for searching "
    "passages relevant to a query; fastembed adds no prefix by default. The card also advises picking what works "
    "best on one's task, which would have needed a trial on the 90 questions; none was run.",
    "The BGE corpus embeddings were computed before the intent existed, starting at 16:20 on 2026-12-11: the 1x "
    "file in hash order by the first version of the script (`docs/evidence/r3_embed_corpus-v1-hash-order.py`, "
    "sha256 `dc45015ce849dc083be41ab3f7fc85d8950c5eb99a8596b869f4589181cb1a09`), the 10x file in length order by "
    "`scripts/r3_embed_corpus.py`. Their sha256 and row counts are frozen here, a 512-vector sample of each was "
    "re-embedded after the tag, and their timings are not build or query times.",
    "Cache files hold distinct chunk hashes (15,867 at 1x, 155,106 at 10x); builds hold chunks (15,881 and "
    "155,161).",
    "fastembed serves BGE as a quantized ONNX export (`Qdrant/bge-base-en-v1.5-onnx-Q`, `model_optimized.onnx`) "
    "and MiniLM as a float one (`model.onnx`); the CI-build projection's runner factor was measured on MiniLM on a "
    "different CPU, so it may not carry over to BGE.",
]


def test_constants_frozen():
    assert r3.BASE == "47721a5" and r3.TAG == "r3-embed-prereg" and r3.EVIDENCE_REL == "docs/evidence/embedder-ab.json"
    assert r3.H_PATHS == ("scripts/r3_ab.py", "tests/test_r3_ab.py", "scripts/r3_embed_corpus.py",
                          "docs/evidence/r3_embed_corpus-v1-hash-order.py", "scripts/loadgate.py")
    assert r3.S_ALLOWLIST == (
        "app/embed.py", "app/db.py", "app/retrieval.py", "app/migrations/005_embedding_dim.sql", "indexer/run.py",
        "scripts/embedding_cache.py", "config/deployment.yaml", ".github/workflows/ci.yml",
        ".github/workflows/baseline.yml", "tests/conftest.py", "agent/tests/conftest.py", "tests/test_bootstrap.py",
        "tests/test_embedding_cache.py", "tests/test_fingerprint.py", "tests/test_s4_keyword.py",
        "tests/test_workflows.py", "agent/tests/test_cost_guard.py", "tests/test_embedding_dim.py")
    assert len(r3.BUILD_ORDER) == 12 and all(r3.NAME_RE.match(n) for n in r3.BUILD_ORDER)
    assert [n[len("raas_r3_"):] for n in r3.BUILD_ORDER] == [
        "a_1x_1", "b_1x_1", "b_1x_2", "a_1x_2", "a_1x_3", "b_1x_3",
        "a_10x_1", "b_10x_1", "b_10x_2", "a_10x_2", "a_10x_3", "b_10x_3"]
    assert not any(r3.NAME_RE.match(n) for n in ("raas_r3_a_1x_4", "raas_r3_c_1x_1", "raas_q8_a_1x_1", "raas"))
    assert r3.PAIR_ORDER == [("10x", 1), ("10x", 2), ("10x", 3), ("1x", 1), ("1x", 2), ("1x", 3)]
    assert r3.PASS_ORDER == {1: "ABBAABBAAB", 2: "BAABBAABBA", 3: "ABBAABBAAB"}
    assert r3.PAID_ORDER == [("a", 1), ("b", 1), ("b", 2), ("a", 2), ("a", 3), ("b", 3)]
    assert r3.EXPECTED == {"1x": {"documents": 5366, "chunks": 15881}, "10x": {"documents": 52166, "chunks": 155161}}
    assert r3.CACHE_ROWS == {"1x": 15867, "10x": 155106} and r3.DIMS == {"a": 384, "b": 768}
    assert r3.EMBEDDERS == {"a": "fastembed:sentence-transformers/all-MiniLM-L6-v2",
                            "b": "fastembed:BAAI/bge-base-en-v1.5"}
    assert {a: {s: c["path"] for s, c in v.items()} for a, v in r3.CACHES.items()} == {
        "a": {"1x": "raas-wt/q8/runs/q8-embeddings-1x.npz", "10x": "raas/.cache/embeddings-10x.npz"},
        "b": {"1x": "raas-wt/r3/runs/r3/cache/bge-base-en-v1.5-1x.npz",
              "10x": "raas-wt/r3/runs/r3/cache/bge-base-en-v1.5-10x.npz"}}
    assert [r3.CACHES["b"][s]["batch_order"] for s in r3.SCALES] == ["hash", "length"]
    assert r3.CACHES["b"]["1x"]["script_sha256"].startswith("dc45015c")
    assert r3.CACHES["b"]["10x"]["script_sha256"].startswith("2fc2337a")
    assert r3.HASH_SOURCE_DBS == {"1x": "raas_q8_b_1x_1", "10x": "raas_q8_b_10x_1"}
    assert r3.MODEL_FILES["minilm"]["pinned_sha256"].startswith("bbd7b466")
    assert r3.MODEL_FILES["bge"]["file"] == "model_optimized.onnx"
    assert r3.F4_TOLERANCE["tau_ms"] == 9.65 and "91.349 - 81.699" in r3.F4_TOLERANCE["derivation"]
    assert (r3.INTEGRITY["seed"], r3.INTEGRITY["n"], r3.INTEGRITY["piece"], r3.INTEGRITY["min_cosine"]) == (
        20261211, 512, 64, 0.99999)
    er = r3.EMBED_RATE
    assert (er["seed"], er["n"], er["order"], er["attempts"], er["foreign_cpu_max"], er["base_1m"]) == (
        20261212, 1024, ["A", "B", "B", "A"], 3, 100.0, 3.0)
    assert er["own_allowance_rule"] == "1 + os.cpu_count()" and er["cold_embedding_seconds"] == 286.508
    assert (r3.AZURE_SKU, r3.AWS_SKU, r3.AWS_USD_PER_HOUR, r3.SKU_VCPUS) == (
        "D2pls v6 Linux pay-as-you-go", "c7g.large", 0.0725, 2)
    assert r3.N_CI_FLOORS == {"n_ci": 2000, "n_push": 1000, "n_bl": 6000}
    assert r3.CI_RUNS == {"cold": 47706557525, "pr": 48451968898, "push": 48453145839, "baseline": 48450161709}
    assert (r3.SPAN_USD_TOL, r3.LEDGER) == (1e-8, "runs/costs.jsonl")
    assert set(r3.INFRA_FAILURE_LIST) == {"a_runner", "b_download", "c_anthropic_api"}
    assert "a job timeout is never an infrastructure failure" in r3.INFRA_FAILURE_LIST["a_runner"]
    assert {"scripts.r3_embed_corpus", "scripts.s4_ab", "scripts.r3_ab", "indexer.run"} <= set(
        r3.THRESHOLDS.exclusive_patterns)
    assert r3.THRESHOLDS.limit_1m("query") == pytest.approx(5.1)


def test_disclosures_six_verbatim():
    assert list(r3.DISCLOSURES.values()) == SPEC_DISCLOSURES and len(r3.DISCLOSURES) == 6


def test_query_prefix_literal():
    assert r3.QUERY_PREFIX_LITERAL == "Represent this sentence for searching relevant passages: "
    assert r3.QUERY_PREFIX_LITERAL.endswith(": ") and not r3.QUERY_PREFIX_LITERAL.endswith("  ")
    assert r3.QUERY_PREFIX["literal"] == r3.QUERY_PREFIX_LITERAL
    assert r3.QUERY_PREFIX["embedder"] == "fastembed:BAAI/bge-base-en-v1.5"
    assert "2674" in r3.QUERY_PREFIX["source"] and "2686" in r3.QUERY_PREFIX["source"]
    assert r3.QUERY_PREFIX_LITERAL in r3.DISCLOSURES["query_prefix"]


@pytest.mark.parametrize("own, want", [([0.4, 1.2], 2.1), ([1.9], 2.1), ([1.91], 2.2), ([2.0, 0.0], 2.2),
                                       ([2.6], 2.9), ([3.0], 3.3), ([4.5], 5.0), ([9.0], 5.0), ([-0.3], 2.1)])
def test_calibration_rule_floor_round_cap(own, want):
    assert r3.calibration_allowance(own) == want
    assert "max(2.1, 1.1 x the larger arm's own load, rounded up to 0.1), capped at 5.0" in r3.CALIBRATION_RULE


def test_exclusive_ps_skips_own_tree_and_ancestors():
    ps = PS_HEADER + "\n".join([
        "   10     1 /bin/zsh -c set -o pipefail; uv run python -m scripts.r3_ab build a 1x 1 | tee runs/r3/r3-ab.log",
        "   11    10 uv run python -m scripts.r3_ab build a 1x 1",
        "   12    11 /w/.venv/bin/python3 -m scripts.r3_ab build a 1x 1",
        "   13    12 /w/.venv/bin/python3 -m indexer.run",
        "   20     1 /w/.venv/bin/python3 -m scripts.r3_embed_corpus --scale 10x",
        "   30     1 /w/.venv/bin/python3 -m scripts.s4_ab latency --scale 1x --n 1",
    ])
    ctx = r3.Ctx(ps=lambda: ps, own_pid=12)
    assert r3.loadgate.busy_processes(r3.EXCLUSIVE_PATTERNS, ps=lambda: r3.driver_ps(ctx)) == [
        "scripts.r3_embed_corpus", "scripts.s4_ab"]
    assert ctx.busy_fn()() == ["scripts.r3_embed_corpus", "scripts.s4_ab"]
    alone = r3.Ctx(ps=lambda: "\n".join(ps.splitlines()[:5]), own_pid=12)
    assert alone.busy_fn()() == []
    other = r3.Ctx(ps=lambda: ps, own_pid=30)
    assert "scripts.r3_ab" in other.busy_fn()() and "indexer.run" in other.busy_fn()()


class RecordingRaw:
    def __init__(self):
        self.executed: list[str] = []

    def execute(self, query, params=None, **kw):
        self.executed.append(query)
        return self

    def fetchone(self):
        return (1,)

    def cursor(self):
        raw = self

        class Cur:
            def execute(self, query, params=None, **kw):
                raw.executed.append(query)

            def close(self):
                pass
        return Cur()

    def close(self):
        pass


@pytest.mark.parametrize("database, sql", [
    ("raas_r3_a_1x_1", "ANALYZE chunks"), ("raas_r3_b_10x_2", "VACUUM chunks"),
    ("raas_r3_b_1x_1", "REINDEX INDEX chunks_embedding"), ("raas", "CREATE TABLE t (x int)"),
    ("raas_10x", "DELETE FROM chunks"), ("raas_q8_b_1x_1", "INSERT INTO lexeme_df VALUES ('a', 1)"),
    ("raas_q1_s0", "UPDATE chunks SET tsv = NULL"), ("raas_q8_b_10x_1", "TRUNCATE chunks"),
    ("postgres", "DROP DATABASE raas"), ("postgres", "CREATE DATABASE raas_q8_a_1x_9"),
    ("postgres", "DROP DATABASE raas_q8_b_1x_1"), ("raas_r3_a_1x_1", "EXPLAIN ANALYZE DELETE FROM chunks"),
])
def test_statement_guard_r3_only_refuses(database, sql):
    raw = RecordingRaw()
    conn = r3.LoggedConnection(raw, database)
    with pytest.raises(r3.ProtectedTarget):
        conn.execute(sql)
    with pytest.raises(r3.ProtectedTarget):
        conn.cursor().execute(sql)
    assert raw.executed == [] and conn.statements == []


def test_statement_guard_r3_only_allows_and_logs():
    raw = RecordingRaw()
    conn = r3.LoggedConnection(raw, "postgres")
    conn.execute("SELECT datname FROM pg_database")
    conn.execute("SET plan_cache_mode = force_custom_plan")
    conn.execute("CREATE DATABASE raas_r3_a_1x_1")
    conn.execute("EXPLAIN (FORMAT JSON) SELECT 1")
    assert [s["kind"] for s in conn.statements] == ["CREATE", "EXPLAIN"]
    assert conn.counts == {"SET plan_cache_mode": 1} and len(raw.executed) == 4
    ro = r3.LoggedConnection(raw, "raas_q8_b_1x_1")
    ro.execute("SELECT DISTINCT chunk_hash FROM chunks ORDER BY 1")
    assert ro.statements == []
    rw = r3.LoggedConnection(raw, "raas_r3_b_1x_1")
    rw.execute("DELETE FROM lexeme_df")
    assert rw.statements[-1]["database"] == "raas_r3_b_1x_1"
    with pytest.raises(ValueError):
        r3.url_for("")
    assert r3.url_for("raas_r3_a_1x_1").rsplit("/", 1)[-1] == "raas_r3_a_1x_1"


def test_driver_lock_refuses_second_driver(lock_dir, capsys, monkeypatch):
    no_connect(monkeypatch)
    ctx = r3.Ctx(ps=lambda: PS_HEADER, kill=lambda p, s: None, out=io.StringIO())
    hold_lock(lock_dir, r3.DRIVER_LOCK)
    for argv in (["integrity"], ["build", "b", "1x", "1"], ["release-gate", "ac22"]):
        assert r3.main(argv, ctx) == 2
        assert "driver_running" in capsys.readouterr().err
    (lock_dir / r3.DRIVER_LOCK / "owner.json").unlink()
    (lock_dir / r3.DRIVER_LOCK).rmdir()
    with r3.driver_guard(ctx, "build"):
        assert (lock_dir / r3.DRIVER_LOCK / "owner.json").is_file()
        with pytest.raises(r3.Refused, match="driver_running"):
            with r3.driver_guard(ctx, "latency"):
                pass
    assert not (lock_dir / r3.DRIVER_LOCK).exists()


def test_driver_pgrep_refuses_second_driver(lock_dir, capsys, monkeypatch):
    no_connect(monkeypatch)
    me = "   12    11 /w/.venv/bin/python3 -m scripts.r3_ab build a 1x 1\n"
    wrap = "   11     1 uv run python -m scripts.r3_ab build a 1x 1\n"
    for line, refused in [("   40     1 /w/.venv/bin/python3 -m scripts.r3_ab latency 10x 1\n", True),
                          ("   41     1 zsh -c uv run python -m scripts.r3_ab embed-rate | tee log\n", True),
                          ("   42     1 /w/.venv/bin/python3 -m scripts.r3_ab _worker --arm b\n", True),
                          ("   43     1 /w/.venv/bin/python3 -m scripts.r3_ab suite -- tests\n", False),
                          ("   44     1 /w/.venv/bin/python3 -m scripts.r3_ab verify\n", False),
                          ("   45     1 /w/.venv/bin/python3 -m scripts.s4_ab build --arm a\n", False)]:
        ps = PS_HEADER + wrap + me + line
        assert bool(r3.other_drivers(ps, 12)) is refused
        ctx = r3.Ctx(root=lock_dir.parent, ps=lambda: ps, own_pid=12, out=io.StringIO())
        code = r3.main(["integrity"], ctx)
        err = capsys.readouterr().err
        assert ("driver_running" in err) is refused and (code == 2 or not refused)
        assert not (lock_dir / r3.DRIVER_LOCK).exists()
    assert r3.other_drivers(PS_HEADER + wrap + me, 12) == []


def test_refuses_embedding_model_env(monkeypatch, capsys, lock_dir):
    no_connect(monkeypatch)
    ctx = r3.Ctx(root=lock_dir.parent, ps=lambda: PS_HEADER, out=io.StringIO())
    for argv in (["integrity"], ["verify"], ["suite"], ["build", "a", "1x", "1"]):
        monkeypatch.setenv("RAAS_EMBEDDING_MODEL", "fastembed:BAAI/bge-base-en-v1.5")
        assert r3.main(argv, ctx) == 2
        assert "embedding_model_env" in capsys.readouterr().err
    assert not (lock_dir / r3.DRIVER_LOCK).exists()
    monkeypatch.delenv("RAAS_EMBEDDING_MODEL")
    r3.main(["integrity"], ctx)
    assert "embedding_model_env" not in capsys.readouterr().err
    env = r3.child_env(r3.Ctx(environ={"RAAS_EMBEDDING_MODEL": "hash", "PATH": "/bin"}))
    assert env == {"PATH": "/bin"}


def test_child_env_drops_an_inherited_token_secret():
    ctx = r3.Ctx(environ={"PATH": "/bin", "RAAS_TOKEN_SECRET": "x"})
    assert r3.child_env(ctx) == {"PATH": "/bin"}
    assert r3.child_env(ctx, {"RAAS_TOKEN_SECRET": "t"}) == {"PATH": "/bin", "RAAS_TOKEN_SECRET": "t"}


# --- the lab for T9-T13: Brain dir, main checkout, driver at S, arms at H and S ------------------------------
TINY_ROWS = {"1x": 1100, "10x": 1150}
TINY_DIMS = {"a": 4, "b": 8}
V1_SRC = "# r3_embed_corpus, first version (hash order)\n"
EMBED_SRC = "# r3_embed_corpus (length order)\n"
MINILM_ONNX = b"minilm onnx bytes"
BGE_ONNX = b"bge quantized onnx bytes"
PRICE_ARGV = ["--azure-region", "eastus", "--azure-usd-per-hour", "0.062", "--azure-checked-on", "2026-12-11",
              "--azure-source", "prices.azure.com; alternatives D2ps v5 0.077, D2pls v5 0.068",
              "--aws-region", "us-east-1", "--aws-checked-on", "2026-12-11", "--aws-source", "AWS EC2 on-demand"]
REAL_FILES = ("config/deployment.yaml", ".github/workflows/ci.yml", ".github/workflows/baseline.yml",
              "eval/leak_sweep.py", "eval/questions.yaml", "eval/agent_cases.yaml",
              "docs/evidence/indexer-timings.json", "eval/gate.yaml", "eval/baseline.json",
              "docs/evidence/cost-per-call-baseline.json", "docs/evidence/failure-breakdown.json",
              "config/prompts/answer.md", "config/prompts/agent.md")


def sha(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def fake_hashes(scale: str, n: int) -> list[str]:
    return sorted(sha(f"{scale}-{i}") for i in range(n))


def fake_text(h: str) -> str:
    return f"title {h[:8]}\nbody {h}"


def fake_vec(text: str, dim: int):
    import numpy as np

    v = np.random.default_rng(int(sha(text)[:12], 16)).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def write_npz(path: Path, hashes: list[str], dim: int, embedder: str) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    hs = sorted(hashes)
    np.savez_compressed(path, chunk_hash=np.array(hs, dtype="U64"),
                        embedding=np.stack([fake_vec(fake_text(h), dim) for h in hs]), embedder=np.array(embedder))


def jobs_json(job: str, start: str, end: str, i_start: str | None, i_end: str | None) -> dict:
    steps = [{"name": "uv sync", "number": 3, "startedAt": start, "completedAt": start, "conclusion": "success",
              "status": "completed"}]
    if i_start:
        steps.append({"name": "indexer.run", "number": 11, "startedAt": i_start, "completedAt": i_end,
                      "conclusion": "success", "status": "completed"})
    return {"jobs": [{"name": job, "startedAt": start, "completedAt": end, "conclusion": "success",
                      "databaseId": 1, "status": "completed", "url": "https://github.com/lstod/raas/actions",
                      "steps": steps}]}


class FakeGh:
    RUNS = {47706557525: ("gate", "2026-12-06T21:52:26Z", "2026-12-06T22:13:45Z", "2026-12-06T21:53:01Z",
                          "2026-12-06T22:06:17Z"),
            48451968898: ("gate", "2026-12-10T01:52:44Z", "2026-12-10T02:01:08Z", "2026-12-10T01:53:15Z",
                          "2026-12-10T01:54:19Z"),
            48453145839: ("gate", "2026-12-10T02:01:32Z", "2026-12-10T02:08:51Z", "2026-12-10T02:02:03Z",
                          "2026-12-10T02:03:10Z"),
            48450161709: ("baseline", "2026-12-10T01:39:21Z", "2026-12-10T01:45:32Z", "2026-12-10T01:39:48Z",
                          "2026-12-10T01:40:29Z")}

    def __init__(self):
        self.calls: list[list[str]] = []
        self.no_indexer: set[int] = set()
        self.extra: dict[tuple, str | Callable[[list[str]], str]] = {}

    def __call__(self, args: list[str]) -> str:
        self.calls.append(list(args))
        reply = self.extra.get(tuple(args)) or self.extra.get(tuple(args[:3]))
        if reply is not None:
            return reply(args) if callable(reply) else reply
        run = int(args[2])
        job, start, end, i0, i1 = self.RUNS[run]
        if run in self.no_indexer:
            i0 = i1 = None
        return json.dumps(jobs_json(job, start, end, i0, i1))


class FakeCatalog:
    def __init__(self, sets: dict[str, list[str]]):
        self.sets = {r3.HASH_SOURCE_DBS[s]: list(h) for s, h in sets.items()}
        self.facts = {"raas": {"schema_migrations": ["001_index", "004_s4"], "chunks": 15881,
                               "embedder": r3.EMBEDDERS["a"]},
                      "raas_10x": {"schema_migrations": ["001_index"], "chunks": 155161, "embedder": r3.ABSENT},
                      "raas_q1_s0": {"schema_migrations": ["001_index"], "chunks": 15881, "embedder": r3.ABSENT},
                      "raas_q8_b_1x_1": {"schema_migrations": ["001_index", "004_s4"], "chunks": 15881,
                                         "embedder": r3.EMBEDDERS["a"]},
                      "raas_q8_b_10x_1": {"schema_migrations": ["001_index", "004_s4"], "chunks": 155161,
                                          "embedder": r3.EMBEDDERS["a"]}}
        self.asked: list[tuple] = []
        self.scale_hashes = {s: list(h) for s, h in sets.items()}
        self.extra_dbs = ["postgres", "raas_test_r3", "raas_r3_a_1x_1", "raas_q8x"]
        self.created: list[str] = []
        self.build_over: dict[str, dict] = {}
        self.workers = 2
        self.settings = {k: "on" for k in r3.SERVER_SETTINGS} | {"max_parallel_maintenance_workers": "2"}
        self.autovacuum: list[list[str]] = []
        self.statements: list[dict] = []

    def maintenance_workers(self) -> int:
        return self.workers

    def server_info(self) -> dict:
        return {"pgvector": "0.8.0", "server_settings": dict(self.settings)}

    def autovacuum_active(self, names: list[str]) -> list[str]:
        return [d for d in self.autovacuum.pop(0) if d in names] if self.autovacuum else []

    def build_facts(self, name: str, arm: str, source: Path) -> dict:
        self.asked.append(("build_facts", name, Path(source).name))
        scale = r3.NAME_RE.match(name).group(2)
        n = r3.EXPECTED[scale]["chunks"]
        facts = {"column_dim": {c: r3.DIMS[arm] for c in r3.DIM_COLUMNS}, "reloptions": list(r3.RELOPTIONS),
                 "embedder": r3.EMBEDDERS[arm], "chunk_hash_set_sha256": r3.hash_set_sha256(self.scale_hashes[scale]),
                 "chunk_pairs_sha256": sha(f"pairs-{scale}"), "documents": r3.EXPECTED[scale]["documents"],
                 "chunks": n, "relfilenode": 16000 + len(self.created), "index_bytes": 2 << 20,
                 "tsv_bytes": 1 << 20, "embedding_cache_bytes": 3 << 20, "database_bytes": 50 << 20,
                 "lexeme_df_bytes": 1 << 18, "lexeme_df_rows": 900, "lexeme_df_total": n, "ts_stat_rows": 900,
                 "index_run_stats": {"lexeme_df": {"n_lexemes": 900, "n_chunks": n, "seconds": 1.5}},
                 "pending": {"sharepoint": 0, "gcs": 0, "directory": 0}}
        return {**facts, **self.build_over.get(name, {})}

    def build_check_facts(self, name: str) -> dict:
        arm = r3.name_arm(name)
        facts = self.build_facts(name, arm, Path("x"))
        return {k: facts[k] for k in r3.BUILD_CHECK_KEYS}

    def column_dim(self, name: str) -> int | None:
        return 384 if r3.TEST_DB_RE.match(name) else None

    def chunk_hashes(self, name: str) -> list[str]:
        self.asked.append(("hashes", name))
        return sorted(self.sets[name])

    def chunk_texts(self, name: str, hashes: list[str]) -> dict[str, str]:
        self.asked.append(("texts", name, len(hashes)))
        return {h: fake_text(h) for h in hashes if h in set(self.sets[name])}

    def databases(self) -> list[str]:
        return sorted([*self.facts, *self.extra_dbs, *self.created])

    def db_facts(self, name: str) -> dict:
        self.asked.append(("facts", name))
        return json.loads(json.dumps(self.facts[name]))


class Children:
    """The arm children: `_reembed` writes the fake vectors (optionally perturbed), `_embedpass` reports
    `pass_times[arm]` and calls `on_pass(index)` first."""

    def __init__(self):
        self.calls: list[tuple[list[str], dict, Path]] = []
        self.flip = False
        self.pass_times = {"A": (0.5, 2.0), "B": (1.5, 6.0)}
        self.on_pass: Callable[[int], None] | None = None
        self.passes = 0
        self.handlers: dict[str, Callable] = {}

    def __call__(self, cmd: list[str], env: dict, cwd: Path) -> subprocess.CompletedProcess:
        import numpy as np

        self.calls.append((list(cmd), dict(env), Path(cwd)))
        key = cmd[5] if cmd[4] == "scripts.r3_ab" else cmd[4]
        if key in self.handlers:
            return self.handlers[key](cmd, env, Path(cwd))
        op, args = cmd[5], dict(zip(cmd[6::2], cmd[7::2]))
        texts = json.loads(Path(args["--texts"]).read_text())
        if op == "_reembed":
            vecs = np.stack([fake_vec(t, TINY_DIMS["b"]) for t in texts])
            if self.flip:
                vecs[0] = -vecs[0]
            np.save(args["--out"], vecs)
            return done(cmd, {"n": len(texts), "dim": TINY_DIMS["b"], "embedder": r3.EMBEDDERS["b"]})
        assert op == "_embedpass"
        if self.on_pass is not None:
            self.on_pass(self.passes)
        self.passes += 1
        key = r3.ARM_KEY[args["--arm"]]
        load_s, seconds = self.pass_times[key]
        return done(cmd, {"arm": key, "embedder": r3.EMBEDDERS[args["--arm"]], "load_s": load_s, "seconds": seconds,
                          "n_texts": len(texts), "cpu_count": 8, "intra_op_num_threads": "default",
                          "timer": r3.EMBED_RATE_TIMER})


class Lab:
    """`tmp/brain` holds the main checkout `repo` (bare origin), `raas-wt/r3` (the driver on `r3-embedder`, at S),
    `raas-wt/r3-a` (H) and `raas-wt/r3-b` (S), the four caches, the read-only files and trees; the frozen shas,
    row counts and widths are swapped for the lab's."""

    def __init__(self, tmp: Path, monkeypatch, *, h_extra: dict | None = None, s_extra: dict | None = None):
        self.paths(tmp)
        base = {".gitignore": ".env\n.cache/\nruns/*\n", "app/embed.py": "# base\n", "app/retrieval.py": "# base\n"}
        base.update({rel: (ROOT / rel).read_text() for rel in REAL_FILES})
        # the checkout may be arm B's, whose line 8 already names BGE; the lab's base is always arm A's
        base["config/deployment.yaml"] = base["config/deployment.yaml"].replace(r3.EMBEDDERS["b"], r3.EMBEDDERS["a"])
        self.main = git_repo(self.brain, base)
        self.base = self.main.head()
        subprocess.run(["git", "init", "-q", "--bare", str(self.origin)], check=True)
        self.main.git("remote", "add", "origin", str(self.origin))
        self.main.git("worktree", "add", "-q", "-b", r3.DRIVER_BRANCH, str(self.root), self.base)
        self.h = self.driver.commit("H", {"scripts/r3_ab.py": "# harness\n", "tests/test_r3_ab.py": "# tests\n",
                                          "scripts/r3_embed_corpus.py": EMBED_SRC,
                                          "docs/evidence/r3_embed_corpus-v1-hash-order.py": V1_SRC, **(h_extra or {})})
        self.main.git("worktree", "add", "-q", "--detach", str(self.wt["a"]), self.h)
        config = (self.root / "config/deployment.yaml").read_text().splitlines(keepends=True)
        h_line = config[7]
        config[7] = config[7].replace(r3.EMBEDDERS["a"], r3.EMBEDDERS["b"])
        assert config[7] != h_line and r3.EMBEDDERS["b"] in config[7]
        self.s = self.driver.commit("S", {"config/deployment.yaml": "".join(config), "app/embed.py": "# S\n",
                                          **(s_extra or {})})
        self.main.git("worktree", "add", "-q", "--detach", str(self.wt["b"]), self.s)
        caches, models = self.patch(monkeypatch)

        self.hashes = {s: fake_hashes(s, TINY_ROWS[s]) for s in r3.SCALES}
        for arm in r3.ARMS:
            for scale in r3.SCALES:
                write_npz(self.brain / caches[arm][scale]["path"], self.hashes[scale], TINY_DIMS[arm],
                          r3.EMBEDDERS[arm])
        for scale in r3.SCALES:
            log = self.brain / caches["b"][scale]["log"]
            out = self.brain / caches["b"][scale]["path"]
            log.write_text("\n".join([
                json.dumps({"event": "start", "n": TINY_ROWS[scale], "order": caches["b"][scale]["batch_order"]}),
                json.dumps({"event": "chunk", "done": 64, "n": TINY_ROWS[scale]}), "not json",
                json.dumps({"event": "done", "n": TINY_ROWS[scale], "dim": TINY_DIMS["b"], "out": str(out)})]) + "\n")
        (self.root / r3.V1_RUNS_COPY).write_text(V1_SRC)
        for key, payload in (("minilm", MINILM_ONNX), ("bge", BGE_ONNX)):
            m = models[key]
            path = self.root / r3.MODEL_CACHE_REL / m["hf_dir"] / "snapshots" / f"snap-{key}" / m["file"]
            path.parent.mkdir(parents=True)
            path.write_bytes(payload)
        raas = self.brain / "raas"
        (raas / ".cache").mkdir(parents=True, exist_ok=True)
        (raas / ".cache" / "embeddings.npz").write_bytes(b"old 1x cache")
        (raas / "runs").mkdir(exist_ok=True)
        (raas / "runs" / "10x-marker.json").write_text('{"source_sha": "x"}\n')
        for rel, body in (("source/acme/a.md", "a\n"), ("source/acme/sub/b.md", "b\n"),
                          ("runs/source-10x/acme-1/c.md", "c\n")):
            (raas / rel).parent.mkdir(parents=True, exist_ok=True)
            (raas / rel).write_text(body)

        write_env(self.main.path / ".env", SECRET)
        write_env(self.root / ".env", SECRET)
        (self.root / r3.LEDGER).write_text("")
        for arm in r3.ARMS:
            write_env(self.wt[arm] / ".env", SECRET, arm)
            (self.wt[arm] / "runs").mkdir(exist_ok=True)
            (self.wt[arm] / r3.LEDGER).symlink_to(self.root / r3.LEDGER)

        self.catalog = FakeCatalog(self.hashes)
        self.gh = FakeGh()
        self.children = Children()
        self.clock = FakeClock()
        self.pytest_calls: list[tuple[Path, list, dict]] = []
        self.load, self.foreign_cpu, self.hits = QUIET, 0.0, []
        self.out = io.StringIO()
        self.context()

    PLAIN = ("base", "h", "s", "hashes", "pytest_calls", "load", "foreign_cpu", "hits")
    FAKES = {"catalog": (FakeCatalog, ()), "gh": (FakeGh, ("extra",)), "children": (Children, ("handlers", "on_pass")),
             "clock": (FakeClock, ("on_sleep",))}

    def paths(self, tmp: Path) -> None:
        self.tmp = Path(tmp)
        self.brain = self.tmp / "brain"
        self.origin = self.tmp / "origin.git"
        self.wt_parent = self.brain / "raas-wt"
        self.root = self.wt_parent / "r3"
        self.wt = {"a": self.wt_parent / "r3-a", "b": self.wt_parent / "r3-b"}
        self.main = GitRepo(self.brain / "repo")
        self.driver = GitRepo(self.root)

    @staticmethod
    def patch(monkeypatch) -> tuple[dict, dict]:
        caches = json.loads(json.dumps(r3.CACHES))
        caches["b"]["1x"]["script_sha256"], caches["b"]["10x"]["script_sha256"] = sha(V1_SRC), sha(EMBED_SRC)
        models = json.loads(json.dumps(r3.MODEL_FILES))
        models["minilm"]["pinned_sha256"] = sha(MINILM_ONNX)
        monkeypatch.setattr(r3, "CACHES", caches)
        monkeypatch.setattr(r3, "V1_SCRIPT_SHA256", sha(V1_SRC))
        monkeypatch.setattr(r3, "EMBED_SCRIPT_SHA256", sha(EMBED_SRC))
        monkeypatch.setattr(r3, "MODEL_FILES", models)
        monkeypatch.setattr(r3, "CACHE_ROWS", dict(TINY_ROWS))
        monkeypatch.setattr(r3, "DIMS", dict(TINY_DIMS))
        return caches, models

    def state(self) -> dict:
        """The lab's plain state (no callables), for `Stages` to restore into the same paths."""
        fakes = {}
        for key, (_, skip) in self.FAKES.items():
            obj = getattr(self, key)
            assert all(getattr(obj, k, None) in (None, {}) for k in skip if k != "handlers"), f"{key} hooks set"
            fakes[key] = {k: v for k, v in vars(obj).items() if k not in skip}
        out = {"plain": {k: getattr(self, k) for k in self.PLAIN}, "out": self.out.getvalue(), "fakes": fakes}
        if hasattr(self, "sim"):
            assert self.sim.on_cmd is None
            out["sim"] = {k: v for k, v in vars(self.sim).items() if k not in ("lab", "on_cmd")}
            out["ctx_perf"] = self.ctx.perf.t
        return copy.deepcopy(out)

    @classmethod
    def restored(cls, tmp: Path, monkeypatch, state: dict) -> "Lab":
        lab = cls.__new__(cls)
        lab.paths(tmp)
        lab.patch(monkeypatch)
        state = copy.deepcopy(state)
        for k, v in state["plain"].items():
            setattr(lab, k, v)
        for key, (kind, skip) in cls.FAKES.items():
            obj = kind.__new__(kind)
            vars(obj).update(state["fakes"][key])
            for k in skip:
                setattr(obj, k, {} if k in ("extra", "handlers") else None)
            setattr(lab, key, obj)
        lab.out = io.StringIO()
        lab.out.write(state["out"])
        lab.context()
        if "sim" in state:
            Sim.restored(lab, state["sim"])
            lab.ctx.perf.t = state["ctx_perf"]
        return lab

    def context(self) -> None:
        self.ctx = r3.Ctx(root=self.root, wt_parent=self.wt_parent, brain=self.brain, base_ref=self.base,
                          runner=self.children, gh=self.gh, ps=lambda: PS_HEADER,
                          catalog_factory=lambda ctx: self.catalog, login_probe=lambda: {"role": "u_u001", "ok": True},
                          pytest_runner=self.pytest, th=replace(r3.THRESHOLDS, sample_s=0.01),
                          loadavg=lambda: self.load, foreign=lambda: self.foreign_cpu, clocks=self.clock.clocks(),
                          busy=lambda: list(self.hits), kill=lambda p, s: None, lock_dir=self.tmp / "locks",
                          cpu_count=lambda: 8, out=self.out)

    def pytest(self, worktree: Path, args: list, env: dict) -> tuple[int, str]:
        self.pytest_calls.append((Path(worktree), list(args), dict(env)))
        return 0, "12 passed, 1 skipped in 1.00s\n"

    def run(self, *argv) -> int:
        return r3.main([str(a) for a in argv], self.ctx)

    @property
    def evidence(self) -> dict:
        return json.loads(self.ctx.evidence_path.read_text())

    def save(self, data: dict) -> None:
        r3.write_json_atomic(self.ctx.evidence_path, data)

    def tag(self) -> str:
        assert self.run("preregister", *PRICE_ARGV) == 0
        p = self.driver.commit("P")
        self.driver.git("tag", r3.TAG, p)
        self.driver.git("push", "-q", "origin", r3.TAG, r3.DRIVER_BRANCH)
        return p


@pytest.fixture
def lab(stages, monkeypatch) -> Lab:
    return stages.get("fresh", "lab", monkeypatch)


@pytest.fixture
def tagged(stages, monkeypatch) -> Lab:
    return stages.get("fresh", "tagged", monkeypatch)


# --- T9: preregister, block core --------------------------------------------------------------------------------
def nothing_written(lab: Lab) -> bool:
    return not lab.ctx.evidence_path.exists() and not lab.pytest_calls and not (lab.root / r3.MANIFEST_DIR).exists()


def test_prereg_refuses_missing_cache(lab, capsys):
    path = lab.brain / r3.CACHES["b"]["10x"]["path"]
    path.rename(path.with_suffix(".partial"))
    assert lab.run("preregister", *PRICE_ARGV) == 2
    err = capsys.readouterr().err
    assert "cache_missing" in err and r3.CACHES["b"]["10x"]["path"] in err
    assert nothing_written(lab) and not lab.gh.calls and not lab.catalog.asked


@pytest.mark.parametrize("drop", ["--azure-usd-per-hour", "--azure-region", "--azure-checked-on", "--azure-source",
                                  "--aws-region", "--aws-checked-on", "--aws-source"])
def test_prereg_refuses_null_price(lab, capsys, drop):
    argv = list(PRICE_ARGV)
    i = argv.index(drop)
    del argv[i:i + 2]
    assert lab.run("preregister", *argv) == 2
    err = capsys.readouterr().err
    assert "price_missing" in err and drop in err and nothing_written(lab)
    argv = [*PRICE_ARGV[:3], "0", *PRICE_ARGV[4:]]
    assert lab.run("preregister", *argv) == 2 and nothing_written(lab)


def test_prereg_refuses_hash_set_mismatch(lab, capsys):
    lab.catalog.sets["raas_q8_b_10x_1"] = lab.hashes["10x"][1:] + [sha("another chunk")]
    assert lab.run("preregister", *PRICE_ARGV) == 2
    err = capsys.readouterr().err
    assert "hash_set_mismatch: A 10x" in err and "hash_set_mismatch: B 10x" in err
    assert "A 1x" not in err and "B 1x" not in err and nothing_written(lab)


@pytest.mark.parametrize("h_extra, s_extra, want", [
    ({"app/x.py": "x\n"}, None, "H touches ['app/x.py']"),
    (None, {"eval/gate.yaml": "x\n"}, "git diff H S touches ['eval/gate.yaml']"),
    ({"scripts/r3_embed_corpus.py": "# edited\n"}, None, "script_sha: scripts/r3_embed_corpus.py at H has sha256"),
    ({"docs/evidence/r3_embed_corpus-v1-hash-order.py": "# edited\n"}, None,
     "script_sha: docs/evidence/r3_embed_corpus-v1-hash-order.py at H has sha256"),
])
def test_prereg_refuses_unlisted_path(tmp_path, monkeypatch, capsys, h_extra, s_extra, want):
    lab = Lab(tmp_path, monkeypatch, h_extra=h_extra, s_extra=s_extra)
    assert lab.run("preregister", *PRICE_ARGV) == 2
    err = capsys.readouterr().err
    assert "unlisted_path" in err or "script_sha" in err
    assert want in err and nothing_written(lab)


def test_prereg_checks_frozen_scripts_at_h(lab, monkeypatch, capsys):
    assert r3.frozen_scripts() == {"docs/evidence/r3_embed_corpus-v1-hash-order.py": sha(V1_SRC),
                                   "scripts/r3_embed_corpus.py": sha(EMBED_SRC)}
    assert r3.script_problems(lab.root, lab.h) == []
    assert r3.script_problems(lab.root, lab.base) == [
        f"script_sha: docs/evidence/r3_embed_corpus-v1-hash-order.py is not in H {lab.base[:12]}",
        f"script_sha: scripts/r3_embed_corpus.py is not in H {lab.base[:12]}"]
    # the committed copy in H is checked, not only the runs/r3 copy (which matches the patched constant here)
    (lab.root / r3.V1_RUNS_COPY).write_text(V1_SRC)
    monkeypatch.setattr(r3, "V1_SCRIPT_SHA256", "0" * 64)
    assert lab.run("preregister", *PRICE_ARGV) == 2
    err = capsys.readouterr().err
    assert (f"script_sha: docs/evidence/r3_embed_corpus-v1-hash-order.py at H has sha256 {sha(V1_SRC)[:12]}, "
            f"not the frozen {'0' * 12}") in err
    assert nothing_written(lab)
    monkeypatch.setattr(r3, "V1_SCRIPT_SHA256", sha(V1_SRC))
    (lab.root / r3.V1_RUNS_COPY).write_text("# another copy\n")
    assert lab.run("preregister", *PRICE_ARGV) == 2
    assert f"script_sha: {r3.V1_RUNS_COPY} is missing" in capsys.readouterr().err and nothing_written(lab)


def test_verify_rechecks_frozen_scripts(tagged, monkeypatch, capsys):
    lab = tagged
    assert lab.run("verify") == 0
    capsys.readouterr()
    monkeypatch.setattr(r3, "EMBED_SCRIPT_SHA256", "1" * 64)
    assert lab.run("verify") == 1
    assert "verify: FAIL allowlist: script_sha: scripts/r3_embed_corpus.py at H has sha256" in capsys.readouterr().out
    assert lab.run("integrity") == 2 and "verify allowlist: script_sha" in capsys.readouterr().err
    assert not lab.children.calls


@pytest.mark.parametrize("where", ["driver", "a", "b"])
def test_prereg_refuses_embedding_model_env_file(lab, capsys, where):
    path = (lab.root if where == "driver" else lab.wt[where]) / ".env"
    path.write_text(path.read_text() + "# RAAS_EMBEDDING_MODEL=commented out\n")
    assert r3.embedding_env_files(lab.ctx) == []
    path.write_text(path.read_text() + " RAAS_EMBEDDING_MODEL = fastembed:BAAI/bge-base-en-v1.5\n")
    assert lab.run("preregister", *PRICE_ARGV) == 2
    err = capsys.readouterr().err
    rel = ".env" if where == "driver" else f"{r3.WORKTREES[where]}/.env"
    assert f"embedding_model_env: {rel} assigns RAAS_EMBEDDING_MODEL" in err
    assert nothing_written(lab) and not lab.gh.calls and not lab.catalog.asked


def test_verify_rechecks_embedding_model_env_file(tagged, capsys):
    lab = tagged
    env = lab.wt["b"] / ".env"
    good = env.read_text()
    env.write_text(good + "RAAS_EMBEDDING_MODEL=fastembed:sentence-transformers/all-MiniLM-L6-v2\n")
    assert lab.run("verify") == 1
    out = capsys.readouterr().out
    assert "verify: FAIL model_env: embedding_model_env: r3-b/.env assigns RAAS_EMBEDDING_MODEL" in out
    for argv in (("integrity",), ("embed-rate",), ("build", "a", "1x", "1"), ("report",)):
        assert lab.run(*argv) == 2 and "verify model_env: embedding_model_env" in capsys.readouterr().err
    assert not lab.children.calls and "integrity" not in lab.evidence
    env.write_text(good)
    assert lab.run("verify") == 0


def test_prereg_refuses_config_beyond_line_8(lab, capsys):
    lines = (lab.root / "config/deployment.yaml").read_text().splitlines(keepends=True)
    lines[8] = lines[8].replace("hybrid", "vector")
    s2 = lab.driver.commit("S2", {"config/deployment.yaml": "".join(lines)})
    type(lab.main)(lab.wt["b"]).git("checkout", "-q", "--detach", s2)
    assert lab.run("preregister", *PRICE_ARGV) == 2
    assert "config/deployment.yaml changes" in capsys.readouterr().err and nothing_written(lab)


@pytest.mark.parametrize("where", ["a", "b", "driver"])
def test_prereg_refuses_dirty_tree(lab, capsys, where):
    tree = lab.root if where == "driver" else lab.wt[where]
    (tree / "app/embed.py").write_text("# dirty\n")
    assert lab.run("preregister", *PRICE_ARGV) == 2
    assert "dirty_tree" in capsys.readouterr().err and nothing_written(lab)


def test_prereg_refuses_suite_failure_and_writes_nothing(lab, capsys):
    lab.pytest = lambda wt, args, env: (1, "1 failed, 11 passed in 1.00s\n")
    lab.ctx.pytest_runner = lab.pytest
    assert lab.run("preregister", *PRICE_ARGV) == 2
    assert "suite_failed" in capsys.readouterr().err and not lab.ctx.evidence_path.exists()


BLOCK_KEYS = {"tag", "round", "evidence", "commits", "arms", "h_paths", "s_allowlist", "config_line", "diffs",
              "v1_copy", "databases", "orders", "caches", "expected_hash_sets", "hash_set_rule", "query_prefix",
              "f4_tolerance", "integrity", "embed_rate", "embed_probe", "load_allowance", "load_gate", "ci_reference",
              "cold_reference", "n_ci_queries", "prices", "models", "model_env", "readonly_manifest", "free_bar",
              "paid", "decision_rule", "q7_rule", "infra_failure_list", "spend", "suites", "disclosures",
              "questions_sha256", "written_at"}


def test_prereg_block_fields_no_null(lab):
    assert lab.run("preregister", *PRICE_ARGV) == 0
    text = lab.ctx.evidence_path.read_text()
    data = json.loads(text)
    block = data["preregistration"]
    assert sorted(data) == ["preregistration", "preregistration_sha256"]
    assert data["preregistration_sha256"] == r3.block_sha256(block)
    assert set(block) == BLOCK_KEYS and r3.nulls(block) == [] and not r3.has_home_path(text)
    assert block["commits"] == {"base": lab.base, "H": lab.h, "S": lab.s}
    assert block["arms"]["A"]["commit"] == lab.h and block["arms"]["B"]["commit"] == lab.s
    assert block["diffs"]["config_hunks"] == ["@@ -8 +8 @@"]
    assert block["disclosures"] == r3.DISCLOSURES and len(block["disclosures"]) == 6
    assert block["query_prefix"]["literal"] == r3.QUERY_PREFIX_LITERAL and block["f4_tolerance"]["tau_ms"] == 9.65
    assert block["load_allowance"]["rule"] == r3.CALIBRATION_RULE
    assert block["prices"]["azure"] == {"sku": r3.AZURE_SKU, "usd_per_hour": 0.062, "vcpus": 2, "region": "eastus",
                                        "checked_on": "2026-12-11",
                                        "source": "prices.azure.com; alternatives D2ps v5 0.077, D2pls v5 0.068"}
    assert block["prices"]["aws"]["sku"] == "c7g.large" and block["prices"]["aws"]["usd_per_hour"] == 0.0725
    assert block["models"]["minilm"]["model_onnx_sha256"] == sha(MINILM_ONNX)
    assert block["models"]["bge"]["model_onnx_sha256"] == sha(BGE_ONNX)
    assert block["models"]["bge"]["file"] == "model_optimized.onnx"
    for arm in r3.ARMS:
        for scale in r3.SCALES:
            c = block["caches"][r3.ARM_KEY[arm]][scale]
            assert c["path"] == r3.CACHES[arm][scale]["path"] and c["rows"] == TINY_ROWS[scale]
            assert c["width"] == TINY_DIMS[arm] and c["embedder"] == r3.EMBEDDERS[arm]
            assert c["sha256"] == sha((lab.brain / c["path"]).read_bytes())
            assert c["hash_set_sha256"] == block["expected_hash_sets"][scale]["sha256"]
    b1 = block["caches"]["B"]["1x"]
    assert b1["batch_order"] == "hash" and b1["script_sha256"] == sha(V1_SRC)
    assert [e["event"] for e in b1["log_events"]] == ["start", "done"]
    assert b1["log_events"][1]["out"] == "runs/r3/cache/bge-base-en-v1.5-1x.npz"
    assert block["caches"]["B"]["10x"]["batch_order"] == "length"
    assert block["expected_hash_sets"]["1x"] == {"database": "raas_q8_b_1x_1", "n": TINY_ROWS["1x"],
                                                 "sha256": r3.hash_set_sha256(lab.hashes["1x"])}
    er = block["embed_rate"]
    assert (er["cpu_count"], er["own_allowance"], er["limit_1m"]) == (8, 9.0, 12.0)
    assert block["spend"]["ledger_at_prereg"] == {"bytes": 0, "sha256": sha(b""), "lines": 0}
    suites = block["suites"]
    assert suites["H"]["commit"] == lab.h and suites["S"]["commit"] == lab.s
    assert suites["H"]["worktree"] == "r3-a" and suites["S"]["offline_models"] is True
    assert suites["S"]["fastembed_cache_empty"] is True
    assert set(suites["S"]["test_db_dims"].values()) == {384}
    assert [Path(c[0]).name for c in lab.pytest_calls] == ["r3-a", "r3-b"]
    assert block["n_ci_queries"]["n_ci"] >= 2000 and block["readonly_manifest"]["files"]
    assert lab.run("preregister", *PRICE_ARGV) == 2


def test_prereg_embed_rate_sample_frozen(lab):
    import numpy as np

    assert lab.run("preregister", *PRICE_ARGV) == 0
    block = lab.evidence["preregistration"]
    expected = sorted(lab.hashes["1x"])
    idx = np.random.default_rng(20261212).choice(len(expected), 1024, replace=False)
    drawn = [expected[int(i)] for i in idx]
    assert block["embed_rate"]["sample_sha256"] == sha("".join(f"{h}\n" for h in drawn))
    assert drawn != sorted(drawn) and len(set(drawn)) == 1024
    for scale in r3.SCALES:
        idx = np.random.default_rng(20261211).choice(TINY_ROWS[scale], 512, replace=False)
        sample = [sorted(lab.hashes[scale])[int(i)] for i in idx]
        assert block["integrity"]["sample_sha256"][scale] == sha("".join(f"{h}\n" for h in sample))
    other = r3.list_sha256(r3.draw_sample(expected, 20261213, 1024))
    assert other != block["embed_rate"]["sample_sha256"]


# --- T10: references and the read-only manifest ---------------------------------------------------------------
def test_ci_reference_raw_jobs(tmp_path):
    gh = FakeGh()
    ref = r3.ci_reference(r3.Ctx(root=tmp_path, gh=gh))
    assert [c[2] for c in gh.calls] == [str(r) for r in r3.CI_RUNS.values()]
    assert all(c[3:] == ["--json", "jobs", "--repo", "lstod/raas"] for c in gh.calls)
    assert ref["commands"][0] == "gh run view 47706557525 --json jobs --repo lstod/raas"
    for key, run in r3.CI_RUNS.items():
        assert ref["raw"][key] == json.loads(gh([*"run view".split(), str(run)]))
    assert ref["derived"]["cold"] == {"job": "gate", "J_s": 1279.0, "I_s": 796.0, "indexer_step": 11}
    assert ref["derived"]["pr"]["I_s"] == 64.0 and ref["derived"]["push"]["J_s"] == 439.0
    assert ref["derived"]["baseline"] == {"job": "baseline", "J_s": 371.0, "I_s": 41.0, "indexer_step": 11}
    assert ref["limits_s"] == {"pr": 2400, "push": 2400, "baseline": 4500} and ref["margin"] == 0.9
    gh.no_indexer.add(48453145839)
    with pytest.raises(r3.Refused, match="no indexer.run step"):
        r3.ci_reference(r3.Ctx(root=tmp_path, gh=gh))
    cold = r3.cold_reference(r3.Ctx(root=ROOT))
    assert cold["embedding_seconds"] == 286.508 and cold["indexer_seconds"] == 307.257
    assert cold["source"] == "docs/evidence/indexer-timings.json .cold"


def test_n_ci_queries_floors_and_derivation():
    params = r3.n_ci_params(ROOT)
    assert params == {"leak_sample": 300, "users_per_doc": 8, "probe_kinds": 2, "ask_probes": 50, "questions": 90,
                      "agent_cases": 10, "agent_max_steps": 6, "second_hop": True, "baseline_runs": 3}
    n = r3.derive_n_ci_queries(params)
    assert n["derived"] == {"n_ci": 10300, "n_push": 10060, "n_bl": 900}
    assert (n["n_ci"], n["n_push"], n["n_bl"]) == (10300, 10060, 6000)
    assert n["steps"]["n_ci"][0] == {"step": "eval.leak_sweep --sample", "embed_query": 9700}
    assert [s["step"] for s in n["steps"]["n_push"]] == ["eval.leak_sweep --sample", "eval.retrieval",
                                                         "eval.fingerprint prompt capture"]
    assert len(n["steps"]["n_bl"]) == 7 and n["floors"] == r3.N_CI_FLOORS
    small = r3.derive_n_ci_queries({**params, "leak_sample": 10, "second_hop": False})
    assert small["derived"]["n_ci"] == 10 * 8 * 2 + 50 + 90 * 3 + 60 == 540
    assert (small["n_ci"], small["n_push"], small["n_bl"]) == (2000, 1000, 6000)


def manifest_lab(tmp_path) -> tuple[r3.Ctx, FakeCatalog]:
    brain = tmp_path / "brain"
    for rel, body in (("raas-wt/q8/runs/q8-embeddings-1x.npz", b"a1x"), ("raas/.cache/embeddings-10x.npz", b"a10x"),
                      ("raas/runs/10x-marker.json", b"{}"), ("raas/source/z.md", b"z"),
                      ("raas/source/acme/a.md", b"a"), ("raas/runs/source-10x/x/y.md", b"y")):
        (brain / rel).parent.mkdir(parents=True, exist_ok=True)
        (brain / rel).write_bytes(body)
    catalog = FakeCatalog({})
    return r3.Ctx(root=tmp_path / "root", brain=brain, catalog_factory=lambda ctx: catalog), catalog


def test_readonly_manifest_trees_and_sql(tmp_path):
    ctx, catalog = manifest_lab(tmp_path)
    manifest, listings = r3.readonly_manifest(ctx)
    assert manifest["files"]["raas/.cache/embeddings-10x.npz"] == {"sha256": sha(b"a10x"), "bytes": 4}
    assert manifest["files"]["raas/.cache/embeddings.npz"] == {"sha256": "absent"}
    assert listings["raas/source"] == f"{sha(b'a')}  acme/a.md\n{sha(b'z')}  z.md\n"
    src = manifest["trees"]["raas/source"]
    assert src == {"sha256": sha(listings["raas/source"]), "files": 2, "listing": "runs/r3/manifest/raas__source.txt"}
    assert manifest["trees"]["raas/runs/source-10x"]["files"] == 1
    assert sorted(manifest["databases"]) == ["raas", "raas_10x", "raas_q1_s0", "raas_q8_b_10x_1", "raas_q8_b_1x_1"]
    assert sorted(a[1] for a in catalog.asked) == sorted(manifest["databases"])

    class Raw:
        def __init__(self, name):
            self.name = name

        def execute(self, query, params=None):
            seen.append((self.name, query))
            rows = {r3.DATABASES_SQL: [("postgres",), ("raas",), ("raas_q8_a_1x_1",), ("raas_r3_b_1x_1",)],
                    r3.TABLES_SQL: [(True, True, False)], "SELECT count(*) FROM chunks": [(7,)],
                    "SELECT version FROM schema_migrations ORDER BY version": [("001_index",)]}[query]
            return type("Cur", (), {"fetchall": lambda s: rows, "fetchone": lambda s: rows[0],
                                    "__iter__": lambda s: iter(rows)})()

        def close(self):
            pass

    from psycopg.conninfo import conninfo_to_dict
    seen: list[tuple[str, str]] = []
    real = r3.Ctx(root=tmp_path, connect=lambda url, **kw: Raw(conninfo_to_dict(url)["dbname"]))
    cat = r3.Catalog(real)
    assert cat.databases() == ["postgres", "raas", "raas_q8_a_1x_1", "raas_r3_b_1x_1"]
    assert cat.db_facts("raas") == {"schema_migrations": ["001_index"], "chunks": 7, "embedder": "absent"}
    assert {n for n, _ in seen} == {"postgres", "raas"}
    assert all(q.split()[0] == "SELECT" for _, q in seen) and cat.statements == []


def test_manifest_recompute_reports_difference(tmp_path):
    ctx, catalog = manifest_lab(tmp_path)
    before, listings = r3.readonly_manifest(ctx)
    r3.write_listings(ctx, before, listings)
    again, _ = r3.readonly_manifest(ctx)
    assert r3.manifest_differences(before, again) == []
    (ctx.brain_dir / "raas/source/acme/a.md").write_bytes(b"changed")
    (ctx.brain_dir / "raas/.cache/embeddings.npz").write_bytes(b"new file")
    catalog.facts["raas_q8_b_1x_1"]["chunks"] = 15880
    del catalog.facts["raas_q1_s0"]
    after, after_listings = r3.readonly_manifest(ctx)
    diff = r3.manifest_differences(before, after, ctx, after_listings)
    assert "files.raas/.cache/embeddings.npz: bytes, sha256 changed" in diff
    assert "trees.raas/source: sha256 changed" in diff and "trees.raas/source: acme/a.md" in diff
    assert "databases.raas_q8_b_1x_1: chunks changed" in diff and "databases.raas_q1_s0: gone" in diff
    assert not any("z.md" in d or "source-10x" in d for d in diff)


# --- T11: verify and require_prereg ------------------------------------------------------------------------------
def stamped(lab: Lab, rec: dict) -> dict:
    data = lab.evidence
    return {**rec, "prereg_sha": r3.rev(lab.root, f"refs/tags/{r3.TAG}"),
            "prereg_block_sha256": data["preregistration_sha256"]}


def built(names: list[str], t0: int = 10) -> dict:
    return {n: {"order_index": i, "started_at": f"2026-12-12T00:{t0 + i:02d}:00+00:00"} for i, n in enumerate(names)}


def test_require_prereg_order():
    oe = r3.order_error
    ok_int = {"pass": True, "finished_at": "2026-12-12T00:01:00+00:00"}
    rate = {"status": "valid", "finished_at": "2026-12-12T00:05:00+00:00"}
    assert "integrity is recorded" in oe("integrity", {"integrity": {"pass": False}})
    assert "before any build" in oe("integrity", {"builds": built(r3.BUILD_ORDER[:1])})
    assert oe("integrity", {}) is None
    assert "after a passing integrity" in oe("embed-rate", {"integrity": {"pass": False}})
    assert "is recorded" in oe("embed-rate", {"integrity": ok_int, "embed_rate": rate})
    assert oe("embed-rate", {"integrity": ok_int, "embed_rate": {"attempts": [{}]}}) is None
    assert "embed-rate runs before the first build" in oe("build", {"integrity": ok_int}, name="raas_r3_a_1x_1")
    assert "integrity" in oe("build", {"embed_rate": rate}, name="raas_r3_b_1x_1")
    assert oe("build", {"integrity": ok_int, "embed_rate": rate}, name="raas_r3_a_1x_1") is None
    first = built(r3.BUILD_ORDER[:1])
    data = {"integrity": ok_int, "embed_rate": rate, "builds": first, "recall": dict(first)}
    assert oe("build", data, name="raas_r3_b_1x_1") is None
    assert "raas_r3_b_1x_1 must be built" in oe("build", data, name="raas_r3_b_1x_2")
    assert "after all 12" in oe("exact", data)
    full = built(r3.BUILD_ORDER)
    data.update(builds=full, recall=dict(full))
    assert oe("exact", data) is None
    assert "four exact cells" in oe("calibrate", data)
    data["diagnostic_exact"] = {f"{a}_{s}": {} for a in r3.ARMS for s in r3.SCALES}
    assert oe("calibrate", data) is None
    assert "calibrate runs before" in oe("latency", data, pair=("10x", 1))
    data["load_calibration"] = {"allowance": 2.1}
    assert oe("latency", data, pair=("10x", 1)) is None
    assert "pair 10x_1 runs before 1x_1" in oe("latency", data, pair=("1x", 1))
    assert "before the first window" in oe("calibrate", {**data, "latency": {"10x_1": {}}})
    assert "after the 1x windows" in oe("embed-probe", data)
    data["latency"] = {r3.pair_key(*p): {} for p in r3.PAIR_ORDER}
    assert oe("embed-probe", data) is None
    assert "after the embed probe" in oe("bar", data) and "after embed-probe" in oe("cost", data)
    data["embed_probe"] = {"A": {}}
    assert oe("bar", data) is None
    assert oe("paid", data).startswith("free_bar_not_pass: no free bar is recorded (paid comes after bar)")
    assert "report comes after cost and bar" in oe("report", data)
    data["free_bar"] = {"result": "fail"}
    assert oe("paid", data).startswith("free_bar_not_pass") and oe("leak", data).startswith("free_bar_not_pass")
    assert "report comes after cost and bar" in oe("report", data)
    data["cost"] = {"A": {}}
    assert oe("report", data) is None
    data["free_bar"] = {"result": "pass"}
    assert oe("paid", data) is None and oe("report", data) is None
    assert "handoff comes after report" in oe("handoff", data) and "after report" in oe("release-gate", data)
    data["complete"] = True
    assert oe("handoff", data) is None and oe("release-gate", data) is None


def test_require_prereg_refuses_before_any_child(lab, capsys, monkeypatch):
    no_connect(monkeypatch)
    assert lab.run("integrity") == 2 and "verify evidence" in capsys.readouterr().err
    assert lab.run("preregister", *PRICE_ARGV) == 0
    assert lab.run("integrity") == 2 and "not on origin" in capsys.readouterr().err
    assert lab.run("verify") == 1 and "FAIL tag" in capsys.readouterr().out
    assert lab.run("embed-rate") == 2
    assert not lab.children.calls


def test_verify_tagged_ok_and_refuses_order(tagged, capsys):
    assert tagged.run("verify") == 0
    out = capsys.readouterr().out
    assert all(f"verify: ok {name}" in out for name in ("tag", "block", "arms", "allowlist", "caches",
                                                         "deviations", "stamps", "order", "hygiene"))
    assert tagged.run("embed-rate") == 2 and "after a passing integrity" in capsys.readouterr().err
    assert not tagged.children.calls


@pytest.mark.parametrize("change", ["dirty_a", "dirty_b", "moved_b", "ledger_link", "block_edit", "tag_moved"])
def test_verify_moved_or_dirty_arm(tagged, capsys, change):
    lab = tagged
    if change == "dirty_a":
        (lab.wt["a"] / "app/embed.py").write_text("# dirty\n")
    elif change == "dirty_b":
        (lab.wt["b"] / "config/deployment.yaml").write_text("x\n")
    elif change == "moved_b":
        type(lab.main)(lab.wt["b"]).git("checkout", "-q", "--detach", lab.h)
    elif change == "ledger_link":
        (lab.wt["a"] / r3.LEDGER).unlink()
        (lab.wt["a"] / r3.LEDGER).write_text("")
    elif change == "block_edit":
        data = lab.evidence
        data["preregistration"]["f4_tolerance"]["tau_ms"] = 12.0
        lab.save(data)
    else:
        lab.driver.git("tag", "-f", r3.TAG, lab.s)
    assert lab.run("verify") == 1
    out = capsys.readouterr().out
    want = {"dirty_a": "arm_dirty: r3-a", "dirty_b": "arm_dirty: r3-b", "moved_b": "arm_commit_mismatch: r3-b",
            "ledger_link": "ledger_link", "block_edit": "differs from the one tagged",
            "tag_moved": "differs from the local tag"}[change]
    assert want in out
    assert lab.run("integrity") == 2 and want in capsys.readouterr().err
    assert not lab.children.calls


def test_verify_cache_sha_changed(tagged, capsys):
    path = tagged.brain / r3.CACHES["a"]["10x"]["path"]
    path.write_bytes(path.read_bytes() + b"\0")
    assert tagged.run("verify") == 1
    assert "FAIL caches: cache A 10x raas/.cache/embeddings-10x.npz" in capsys.readouterr().out
    assert tagged.run("integrity") == 2 and not tagged.children.calls


def test_verify_integrity_before_b_build(tagged, capsys):
    lab = tagged
    data = lab.evidence
    data["integrity"] = stamped(lab, {"finished_at": "2026-12-12T00:20:00+00:00", "pass": True})
    data["embed_rate"] = stamped(lab, {"finished_at": "2026-12-12T00:05:00+00:00", "status": "valid"})
    data["builds"] = {n: stamped(lab, r) for n, r in built(r3.BUILD_ORDER[:2]).items()}
    lab.save(data)
    assert r3.evidence_order_problem(data) == "a B build started before a passing integrity check finished"
    assert lab.run("verify") == 1 and "FAIL order: a B build started" in capsys.readouterr().out
    data["integrity"]["finished_at"] = "2026-12-12T00:01:00+00:00"
    assert r3.evidence_order_problem(data) is None
    data["integrity"]["pass"] = False
    assert "B build started" in r3.evidence_order_problem(data)
    assert "integrity" in r3.order_error("build", data, name="raas_r3_b_1x_2")
    data["integrity"]["pass"] = True
    data["builds"] = {n: data["builds"][n] for n in reversed(r3.BUILD_ORDER[:2])}
    data["builds"]["raas_r3_a_1x_1"]["order_index"], data["builds"]["raas_r3_b_1x_1"]["order_index"] = 1, 0
    assert "pre-registered order" in r3.evidence_order_problem(data)
    data["builds"] = {"raas_r3_a_1x_1": data["builds"]["raas_r3_a_1x_1"] | {"order_index": 0}}
    data["embed_rate"]["finished_at"] = "2026-12-12T00:30:00+00:00"
    assert r3.evidence_order_problem(data) == "a build started before embed-rate finished"


def test_verify_deviation_commits(tagged, capsys):
    lab = tagged
    fix = lab.driver.commit("harness fix", {"scripts/r3_ab.py": "# harness, ruling R1\n"})
    lab.driver.commit("notes", {"docs/notes.md": "n\n"})
    assert lab.run("verify") == 1
    assert f"commit {fix[:12]} touches" in capsys.readouterr().out
    data = lab.evidence
    data["deviations"] = [{"n": 1, "ruling": "R1 (gate-keeper, 2026-12-12)", "commit": fix,
                           "change": "the worker shim substitutes X", "affects": ["latency.10x_1"]}]
    lab.save(data)
    assert lab.run("verify") == 0
    data["deviations"][0]["n"] = 2
    lab.save(data)
    assert lab.run("verify") == 1 and "needs n 1" in capsys.readouterr().out
    data["deviations"] = [{"n": 1, "ruling": "R1", "commit": fix, "change": "c", "affects": ["x"]},
                          {"n": 2, "ruling": "R2", "commit": lab.h, "change": "c", "affects": ["y"]}]
    lab.save(data)
    assert lab.run("verify") == 1 and "name no harness commit" in capsys.readouterr().out


# --- T12: integrity -------------------------------------------------------------------------------------------
def test_integrity_sample_seed():
    import numpy as np

    hashes = fake_hashes("x", 2000)
    got = r3.draw_sample(hashes, r3.INTEGRITY["seed"], r3.INTEGRITY["n"])
    idx = np.random.default_rng(20261211).choice(2000, 512, replace=False)
    assert got == [hashes[int(i)] for i in idx] and len(set(got)) == 512 and got != sorted(got)
    assert r3.draw_sample(hashes, 20261211, 512) == got
    assert r3.draw_sample(list(reversed(hashes)), 20261211, 512) != got
    assert r3.list_sha256(got) == sha("".join(f"{h}\n" for h in got))
    assert r3.hash_set_sha256(["b", "a", "b"]) == sha("a\nb\n")


def test_integrity_pass_fields(tagged, capsys):
    lab = tagged
    assert lab.run("integrity") == 0
    rec = lab.evidence["integrity"]
    block = lab.evidence["preregistration"]
    assert rec["pass"] is True and rec["prereg_sha"] == r3.rev(lab.root, f"refs/tags/{r3.TAG}")
    for scale in r3.SCALES:
        r = rec[scale]
        assert r["n_pass"] == 512 and r["sha_ok"] and r["rows_ok"] and r["sample_ok"] and r["pass"]
        assert r["rows"] == TINY_ROWS[scale] and r["sha256"] == block["caches"]["B"][scale]["sha256"]
        assert r["min_cosine"] >= 0.99999 and r["max_abs_diff"] < 1e-6 and r["texts_missing"] == 0
        assert r["texts_from"] == r3.HASH_SOURCE_DBS[scale] and r["started_at"] <= r["finished_at"]
    assert [c[0][5] for c in lab.children.calls] == ["_reembed", "_reembed"]
    for cmd, env, cwd in lab.children.calls:
        assert cwd == lab.wt["b"] and cmd[:5] == ["uv", "run", "python", "-m", "scripts.r3_ab"]
        assert env["FASTEMBED_CACHE_PATH"] == str(lab.root / ".cache/fastembed") and env["HF_HUB_OFFLINE"] == "1"
        assert "RAAS_EMBEDDING_MODEL" not in env and "RAAS_SQL_SECRET" not in env
    assert [a for a in lab.catalog.asked if a[0] == "texts"][-2:] == [("texts", "raas_q8_b_1x_1", 512),
                                                                      ("texts", "raas_q8_b_10x_1", 512)]
    assert lab.run("verify") == 0
    assert lab.run("integrity") == 2 and "integrity is recorded" in capsys.readouterr().err


def test_integrity_fail_exits_3_blocks_b_build(tagged, capsys):
    lab = tagged
    lab.children.flip = True
    assert lab.run("integrity") == 3
    assert "integrity failed" in capsys.readouterr().err
    rec = lab.evidence["integrity"]
    assert rec["pass"] is False and rec["1x"]["n_pass"] == 511 and rec["1x"]["min_cosine"] == pytest.approx(-1)
    assert rec["1x"]["max_abs_diff"] > 0 and rec["10x"]["pass"] is False
    assert "integrity" in r3.order_error("build", lab.evidence, name="raas_r3_b_1x_1")
    with pytest.raises(r3.Refused, match="integrity"):
        r3.require_prereg(lab.ctx, "build", name="raas_r3_b_1x_1")
    assert lab.run("embed-rate") == 2 and lab.run("integrity") == 2
    assert lab.run("verify") == 0


def test_integrity_texts_read_only():
    from indexer.chunking import chunk_hash, embedding_input

    rows = [("Doc A", "alpha text"), ("Doc B", "beta text")]
    want = {chunk_hash(t, x): embedding_input(t, x) for t, x in rows}
    seen = []

    class Raw:
        def execute(self, query, params=None):
            seen.append((query, params))
            out = [(chunk_hash(t, x), t, x) for t, x in rows]
            return type("Cur", (), {"fetchall": lambda s: out})()

        def close(self):
            pass

    ctx = r3.Ctx(connect=lambda url, **kw: Raw())
    cat = r3.Catalog(ctx)
    assert cat.chunk_texts("raas_q8_b_1x_1", list(want)) == want
    assert seen[0][0] == r3.CHUNK_TEXTS_SQL and seen[0][0].startswith("SELECT") and cat.statements == []
    rows.append(("Doc C", "gamma"))
    out_bad = [(chunk_hash("Doc C", "gamma"), "Doc C", "tampered")]
    Raw.execute = lambda self, q, p=None: type("Cur", (), {"fetchall": lambda s: out_bad})()
    with pytest.raises(r3.Stop, match="chunk_hash mismatch"):
        cat.chunk_texts("raas_q8_b_1x_1", [out_bad[0][0]])
    guard = r3.LoggedConnection(Raw(), "raas_q8_b_1x_1")
    for sql in ("DELETE FROM chunks", "UPDATE chunks SET text = ''", "ANALYZE chunks"):
        with pytest.raises(r3.ProtectedTarget):
            guard.execute(sql)


def test_reembed_child_pieces(tmp_path, monkeypatch, capsys):
    import numpy as np

    from app import embed

    pieces = []

    class Model:
        def embed(self, texts, batch_size):
            pieces.append(len(texts))
            return [fake_vec(t, 8) for t in texts]

    fe = embed.FastEmbedder.__new__(embed.FastEmbedder)
    fe.name, fe._model, fe._batch = r3.EMBEDDERS["b"], Model(), 32
    names = []
    monkeypatch.setattr(embed, "get_embedder", lambda name=None: names.append(name) or fe)
    texts = [f"t{i}" for i in range(150)]
    (tmp_path / "t.json").write_text(json.dumps(texts))
    assert r3.child_reembed("b", str(tmp_path / "t.json"), str(tmp_path / "v.npy")) == 0
    assert pieces == [64, 64, 22] and names == [r3.EMBEDDERS["b"]]
    assert np.load(tmp_path / "v.npy").shape == (150, 8)
    assert json.loads(capsys.readouterr().out)["embedder"] == r3.EMBEDDERS["b"]
    monkeypatch.setattr(embed, "get_embedder", lambda name=None: embed.HashEmbedder())
    assert r3.child_reembed("b", str(tmp_path / "t.json"), str(tmp_path / "w.npy")) == 3


# --- T13: embed rate ------------------------------------------------------------------------------------------
@pytest.fixture
def rated(stages, monkeypatch) -> Lab:
    return stages.get("fresh", "rated", monkeypatch)


def test_embed_rate_order_abba(rated):
    lab = rated
    assert lab.run("embed-rate") == 0
    rec = lab.evidence["embed_rate"]
    assert [p["arm"] for p in rec["attempts"][0]["passes"]] == ["A", "B", "B", "A"]
    assert [p["order_index"] for p in rec["attempts"][0]["passes"]] == [0, 1, 2, 3]
    assert [c[2].name for c in lab.children.calls] == ["r3-a", "r3-b", "r3-b", "r3-a"]
    for cmd, env, cwd in lab.children.calls:
        assert cmd[5:8] == ["_embedpass", "--arm", cwd.name[-1]]
        assert env["FASTEMBED_CACHE_PATH"] == str(lab.root / ".cache/fastembed") and env["HF_HUB_OFFLINE"] == "1"
        assert "RAAS_EMBEDDING_MODEL" not in env
    assert not Path(lab.children.calls[0][0][9]).exists()
    assert rec["sample_sha256"] == lab.evidence["preregistration"]["embed_rate"]["sample_sha256"]
    assert rec["limit_1m"] == 12.0 and rec["own_allowance"] == 9.0
    assert rec["attempts"][0]["gate"]["load_at_open"] == [1.0, 1.0, 1.0]
    assert rec["attempts"][0]["window"]["kind"] == "build" and rec["attempts"][0]["window"]["limit_1m"] == 12.0
    assert lab.run("verify") == 0
    data = lab.evidence
    data["embed_rate"]["attempts"][0]["passes"][1]["arm"] = "A"
    lab.save(data)
    assert lab.run("verify") == 1


def test_embed_rate_load_s_outside_seconds(tmp_path, monkeypatch, capsys):
    from app import embed
    from indexer import run as indexer_run

    assert r3.EMBED_BATCH == indexer_run.EMBED_BATCH
    for n in (1, 2, 63, 64, 100, 128, 129, 1024):
        first = min(64, max(1, n // 2))
        want = [list(range(n))[:first]] + [list(range(n))[i:i + 64] for i in range(first, n, 64)]
        assert r3.indexer_pieces(list(range(n))) == want
    clock = [0.0]
    pieces = []

    class Emb:
        name = r3.EMBEDDERS["a"]

        def embed(self, texts):
            pieces.append(len(texts))
            clock[0] += 0.25
            return [[0.0]] * len(texts)

    def get_embedder(name=None):
        assert name is None
        clock[0] += 5.0
        return Emb()

    monkeypatch.setattr(embed, "get_embedder", get_embedder)
    (tmp_path / "t.json").write_text(json.dumps([f"t{i}" for i in range(100)]))
    assert r3.child_embedpass("a", str(tmp_path / "t.json"), perf=lambda: clock[0]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["load_s"] == 5.0 and out["seconds"] == 0.5 and pieces == [50, 50] and out["n_texts"] == 100
    assert out["arm"] == "A" and out["intra_op_num_threads"] == "default" and out["timer"] == r3.EMBED_RATE_TIMER
    assert r3.child_embedpass("b", str(tmp_path / "t.json"), perf=lambda: clock[0]) == 3


def test_embed_rate_validity_three_conditions():
    th = r3.THRESHOLDS
    ok = {"load_samples": [["t", 1.0, 1.0, 1.0, 20.0], ["t", 11.9, 2.0, 1.0, 100.0]], "load_max_1m": 11.9,
          "slept_s": 0.0}
    assert r3.rate_validity(ok, 12.0, [], None, th) == []
    assert r3.rate_validity({**ok, "load_samples": ok["load_samples"] + [["t", 1, 1, 1, 100.5]]}, 12.0, [], None,
                            th) == ["foreign_cpu"]
    assert r3.rate_validity({**ok, "load_samples": [["t", 1, 1, 1, None]]}, 12.0, [], None, th) == ["foreign_cpu"]
    assert r3.rate_validity({**ok, "load_max_1m": 12.01}, 12.0, [], None, th) == ["load"]
    assert r3.rate_validity(ok, 12.0, ["indexer.run"], None, th) == ["exclusive"]
    assert r3.rate_validity({**ok, "slept_s": 2.5}, 12.0, [], None, th) == ["slept"]
    assert r3.rate_validity(ok, 12.0, [], "gate_timeout", th) == ["gate_timeout"]


@pytest.mark.parametrize("cond", ["foreign_cpu", "load", "exclusive", "slept"])
def test_embed_rate_first_valid_used(rated, cond):
    import time

    lab = rated

    def on_pass(i):
        if i == 1:
            if cond == "foreign_cpu":
                lab.foreign_cpu = 150.0
            elif cond == "load":
                lab.load = (13.0, 3.0, 2.0)
            elif cond == "exclusive":
                lab.hits = ["indexer.run"]
            else:
                lab.clock.w += 100
            time.sleep(0.05)
        elif i == 2:
            lab.foreign_cpu, lab.load, lab.hits = 0.0, QUIET, []
    lab.children.on_pass = on_pass
    assert lab.run("embed-rate") == 0
    rec = lab.evidence["embed_rate"]
    assert len(rec["attempts"]) == 2 and rec["status"] == "valid" and rec["used_attempt"] == 2
    assert rec["attempts"][0]["invalid_reasons"] == [cond] and rec["attempts"][1]["valid"]
    if cond in ("foreign_cpu", "load"):
        assert any(s[1] == 13.0 or s[4] == 150.0 for s in rec["attempts"][0]["passes"][1]["load_samples"])
    assert lab.run("verify") == 0 and lab.run("embed-rate") == 2


def test_embed_rate_first_valid_only_one_attempt(rated):
    lab = rated
    assert lab.run("embed-rate") == 0
    rec = lab.evidence["embed_rate"]
    assert len(rec["attempts"]) == 1 and rec["status"] == "valid" and rec["used_attempt"] == 1
    n = rec["attempts"][0]["passes"][0]["n_texts"]
    assert n == 1024
    assert rec["s_per_text"] == {"A": 2.0 / n, "B": 6.0 / n}
    assert rec["E_s"]["A"] == pytest.approx(r3.EMBED_RATE["rows_1x"] * 2.0 / n)
    assert rec["E_A_vs_cold"]["cold_embedding_seconds"] == 286.508


def test_embed_rate_unconfirmed_after_three(rated):
    lab = rated
    lab.foreign_cpu = 150.0

    def on_pass(i):
        lab.children.pass_times = {"A": (0.5, 1.0 + i // 4), "B": (1.5, 3.0 + i // 4)}
    lab.children.on_pass = on_pass
    assert lab.run("embed-rate") == 0
    rec = lab.evidence["embed_rate"]
    assert len(rec["attempts"]) == 3 and rec["status"] == "unconfirmed" and rec["used_attempt"] == 3
    assert all(a["invalid_reasons"] == ["foreign_cpu"] for a in rec["attempts"])
    assert rec["s_per_text"] == {"A": 3.0 / 1024, "B": 5.0 / 1024}
    assert lab.run("verify") == 0
    data = lab.evidence
    data["embed_rate"]["status"] = "valid"
    lab.save(data)
    assert lab.run("verify") == 1


def test_embed_rate_gate_timeout_runs_ungated(rated):
    lab = rated
    lab.load = (5.0, 5.0, 5.0)
    assert lab.run("embed-rate") == 0
    rec = lab.evidence["embed_rate"]
    assert len(rec["attempts"]) == 3 and rec["status"] == "unconfirmed"
    assert rec["attempts"][0]["gate"]["ungated"] == "gate_timeout"
    assert rec["attempts"][0]["invalid_reasons"] == ["gate_timeout"]
    assert sum(lab.clock.slept) >= 3 * r3.BUILD_MAX_WAIT_S


# --- the lab for T14-T18: build children, recall output, exact and plan-check children, workers, probes ---------
STATS_ROW = (None, None, 0, 0, 15881, 15881)


def dbname(env: dict) -> str:
    from psycopg.conninfo import conninfo_to_dict

    return conninfo_to_dict(env["DATABASE_URL"])["dbname"]


def child_args(cmd: list[str]) -> dict:
    return dict(zip(cmd[6::2], cmd[7::2]))


def retrieval_data(questions: list[dict], arm: str, n: int, *, second_hop: bool = True, generic: int = 0,
                   strip: bool = False, boost: bool = False) -> dict:
    """`eval.retrieval`'s output shape: per-question rows (deterministic hits per arm and n) and its metrics;
    `boost` recalls every answerable question."""
    from eval import retrieval as er

    rows = []
    for i, q in enumerate(questions):
        gold = list(q.get("gold_docs") or [])
        hit = bool(not q.get("expect_refusal") and gold
                   and (boost or (i * 7 + n + (3 if arm == "b" else 0)) % 6 != 0))
        rows.append({"question_id": q["id"], "category": q.get("category"), "tier": q.get("tier"),
                     "hard_kind": q.get("hard_kind"), "asker": q["asker"],
                     "expect_refusal": bool(q.get("expect_refusal")), "gold_docs": gold,
                     "retrieved_doc_ids": gold if hit else [],
                     "retrieved_chunk_ids": [f"{d}#0" for d in gold] if hit else [], "fully_recalled": hit,
                     "any_gold": hit, "first_gold_rank": 1 if hit else None, "stale": False, "leaked_doc_ids": [],
                     "ms": 10.0 + i})
    data = {"mode": "hybrid", "k": 8, "second_hop": second_hop, "vector_generic_plans": generic,
            "n_questions": len(rows), "metrics": er.metrics(rows), "questions": rows}
    return r3.strip_timing(data) if strip else data


class Perf:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class StepPerf:
    """Each call is 10 s after the previous one, so every recipe step takes 10 s."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 10.0
        return self.t


class FakeDB:
    """One build as a worker connection sees it; `generic_seq` feeds successive `stats` readings."""

    def __init__(self):
        self.generic_seq: list[int] = []
        self.relfilenode = 30000


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class FakeConn:
    def __init__(self, fdb: FakeDB, perf: Perf):
        self.fdb, self.perf = fdb, perf
        self.executed: list[str] = []

    def execute(self, sql, params=None, **kw):
        self.executed.append(sql)
        if sql == r3.GENERIC_PLANS_SQL:
            return FakeCursor([(self.fdb.generic_seq.pop(0) if self.fdb.generic_seq else 0,)])
        if sql == r3.TABLE_STATS_SQL:
            return FakeCursor([STATS_ROW])
        if sql == r3.RELFILENODE_SQL:
            return FakeCursor([(self.fdb.relfilenode,)])
        self.perf.t += 0.0004
        return FakeCursor([])

    def close(self):
        pass


class FakeTruth:
    def can_open(self, user: str, doc: str) -> bool:
        return doc != "HR-SECRET"


def line_request(server: r3.LineServer, msg: dict) -> dict:
    """One command through the child's line protocol (`serve`), read back as `ProcWorker.request` reads it."""
    out = io.StringIO()
    server.serve(io.StringIO(json.dumps(msg) + "\n"), out)
    reply = json.loads(out.getvalue())
    if "error" in reply:
        raise r3.WorkerError(reply["error"])
    return reply


class InProcWorker:
    """A `_worker` child in-process: the real `WorkerServer` on a fake connection, one command at a time, each
    through its JSON line protocol."""

    def __init__(self, sim: "Sim", arm: str, fdb: FakeDB):
        self.sim, self.arm, self.searched = sim, arm, 0
        self.server = r3.WorkerServer(arm, lambda: FakeConn(fdb, sim.perf), self.search, sim.questions, "source",
                                      "LEXEME_SQL", clock=sim.perf)

    def search(self, asker, question, conn, source_dir):
        i = self.searched % len(self.sim.questions)
        self.searched += 1
        self.sim.perf.t += (20.0 + (5.0 if self.arm == "b" else 0.0) + i * 0.1) / 1000
        fired = i % 9 == 0
        docs = [SimpleNamespace(doc_id=d) for d in self.sim.served.get((self.arm, i), ["FIN-00001"])]
        return SimpleNamespace(fired=fired, added=[1] if fired else [], kept=docs)

    def request(self, msg: dict) -> dict:
        assert self.sim.inflight is None, f"{self.arm}.{msg['cmd']} sent while {self.sim.inflight} runs"
        self.sim.inflight = f"{self.arm}.{msg['cmd']}"
        try:
            reply = line_request(self.server, msg)
        finally:
            self.sim.inflight = None
        self.sim.wlog.append((self.arm, msg["cmd"]))
        if self.sim.on_cmd is not None:
            self.sim.on_cmd(self.arm, msg["cmd"])
        return reply

    def close(self) -> None:
        self.server.handle({"cmd": "close"})


class InProcProbe:
    def __init__(self, sim: "Sim", arm: str, server: r3.ProbeServer):
        self.sim, self.arm, self.server = sim, arm, server

    def request(self, msg: dict) -> dict:
        self.sim.probe_log.append((r3.ARM_KEY[self.arm], msg["cmd"]))
        return line_request(self.server, msg)

    def close(self) -> None:
        self.request({"cmd": "close"})


class Sim:
    """The build recipe, `eval.retrieval`, `_exact` and `_plancheck` children, the `_worker` and `_probe` children
    in-process, free space, step clock and source truth, all installed on the lab's context."""

    PROBE = {"a": (0.002, 0.003), "b": (0.010, 0.012)}

    def __init__(self, lab: Lab):
        self.lab = lab
        self.questions = r3.driver_questions(lab.ctx)
        self.free_gb = 50.0
        self.indexer: dict = {"chunks_embedded": 0, "cache_hits": 15867}
        self.retrieval: dict[str, dict] = {}
        self.exact_hnsw = 0
        self.plan = {"a": "hnsw", "b": "hnsw"}
        self.fdb: dict[str, FakeDB] = {}
        self.perf, self.cpu = Perf(), Perf()
        self.inflight: str | None = None
        self.wlog: list[tuple[str, str]] = []
        self.opened: list[str] = []
        self.on_cmd: Callable[[str, str], None] | None = None
        self.served: dict = {}
        self.probe_log: list[tuple[str, str]] = []
        self.probe_texts: dict[str, list[str]] = {}
        self.paid: dict = {"role_changes": 0, "runs": {}, "metrics": {}, "leak": {}, "agent_n": 0}
        lab.catalog.extra_dbs = ["postgres", "raas_test_r3", "raas_q8x"]
        self.install()

    @classmethod
    def restored(cls, lab: Lab, state: dict) -> "Sim":
        sim = cls.__new__(cls)
        vars(sim).update(state, lab=lab, on_cmd=None)
        sim.install()
        return sim

    def install(self) -> None:
        lab = self.lab
        lab.sim = self
        lab.children.handlers.update({
            "scripts.fresh_db": self.fresh_db, "scripts.embedding_cache": self.import_cache,
            "indexer.run": self.indexer_run, "eval.retrieval": self.eval_retrieval, "_exact": self.exact,
            "_plancheck": self.plancheck, "biz.seed": self.biz_seed, "eval.run": self.eval_run,
            "agent.live_eval": self.live_eval, "eval.leak_sweep": self.leak_sweep, "eval.ci_costs": self.ci_costs})
        lab.ctx.disk_free_gb = lambda: self.free_gb
        lab.ctx.perf = StepPerf()
        lab.ctx.worker_factory = self.worker
        lab.ctx.probe_factory = self.probe
        lab.ctx.truth_factory = lambda scale: FakeTruth()

    def fresh_db(self, cmd, env, cwd):
        self.lab.catalog.created.append(dbname(env))
        return done(cmd, {"database": dbname(env)})

    def import_cache(self, cmd, env, cwd):
        return done(cmd, {"imported": 15867, "path": cmd[cmd.index("--path") + 1]})

    def indexer_run(self, cmd, env, cwd):
        return done(cmd, {"seconds": 9.5, **self.indexer,
                          "lexeme_df": {"n_lexemes": 900, "n_chunks": 15881, "seconds": 1.5}})

    def eval_retrieval(self, cmd, env, cwd):
        args = dict(zip(cmd[5::2], cmd[6::2]))
        name = args["--database"]
        data = retrieval_data(self.questions, r3.name_arm(name), int(name[-1]), **self.retrieval.get(name, {}))
        Path(args["--out"]).write_text(json.dumps(data))
        return done(cmd, {"path": args["--out"]})

    def exact(self, cmd, env, cwd):
        args = child_args(cmd)
        r3.write_json_atomic(Path(args["--out"]), retrieval_data(self.questions, args["--arm"], 1, strip=True))
        pc = {"first": {"n_hnsw": self.exact_hnsw, "n_exact": 90 - self.exact_hnsw},
              "second": {"n_hnsw": 0, "n_exact": 30}}
        return done(cmd, {"database": args["--database"], "plan_check": pc, "search_used": r3.search_used(pc),
                          "setting": r3.EXACT_SETTING})

    def plancheck(self, cmd, env, cwd):
        args = child_args(cmd)
        arm = args["--arm"]
        queries = []
        for i, q in enumerate(self.questions):
            queries.append({"q": i, "hop": "first", "query": q["question"]})
            if i % 3 == 0:
                queries.append({"q": i, "hop": "second", "query": f"terms {i} {arm}"})
        r3.write_json_atomic(Path(args["--out"]), queries)
        hnsw = self.plan[arm] == "hnsw"
        pc = {h: {"n_hnsw": n if hnsw else 0, "n_exact": 0 if hnsw else n}
              for h, n in (("first", 90), ("second", 30))}
        return done(cmd, {"database": args["--database"], "table_stats": dict(zip(r3.TABLE_STAT_FIELDS, STATS_ROW)),
                          "plan_check": pc, "search_used": r3.search_used(pc), "n_questions": 90,
                          "n_queries": len(queries)})

    def worker(self, ctx, arm: str, database: str, scale: str) -> InProcWorker:
        self.opened.append(database)
        return InProcWorker(self, arm, self.fdb.setdefault(database, FakeDB()))

    def probe(self, ctx, arm: str, path: Path) -> InProcProbe:
        texts = json.loads(Path(path).read_text())
        self.probe_texts[arm] = texts
        cpu_s, wall_s = self.PROBE[arm]

        def call(t):
            self.cpu.t += cpu_s
            self.perf.t += wall_s
            return [0.0]

        return InProcProbe(self, arm, r3.ProbeServer(arm, texts, lambda: (r3.EMBEDDERS[arm], call), cpu=self.cpu,
                                                     clock=self.perf))

    # --- paid stage children: ledger rows go through the arm's `runs/costs.jsonl` link ---------------------------
    PAID_OTHER = {"raw_citation_validity": 0.95, "citation_precision": 0.9, "citation_recall": 0.85,
                  "wrong_version_rate": 0.02, "false_refusal_rate": 0.03}
    PAID_BASE = {"a": {"judge_correct": 0.80, "judge_faithful": 0.90, "refusal_accuracy": 0.95, **PAID_OTHER},
                 "b": {"judge_correct": 0.82, "judge_faithful": 0.91, "refusal_accuracy": 0.95, **PAID_OTHER}}
    PAID_N = {"judge_correct": 90, "judge_faithful": 85, "refusal_accuracy": 90, **dict.fromkeys(PAID_OTHER, 80)}
    PARA_FAILS = {"a": 5, "b": 2}

    @staticmethod
    def append_ledger(cwd: Path, rows: list[dict]) -> tuple[int, int, float]:
        path = cwd / r3.LEDGER
        start = path.stat().st_size
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        return start, path.stat().st_size, round(sum(r["usd"] for r in rows), 8)

    def biz_seed(self, cmd, env, cwd):
        self.paid.setdefault("seeded", []).append(dbname(env))
        return done(cmd, {"roles_created": self.paid["role_changes"], "stale_users_disabled": 0,
                          "memberships_granted": 0, "memberships_revoked": 0, "users": 40, "groups": 7})

    def eval_run(self, cmd, env, cwd):
        args = dict(zip(cmd[5::2], cmd[6::2]))
        run_id, database = args["--run-id"], args["--database"]
        assert dbname(env) == database and Path(cwd).name == r3.WORKTREES[r3.name_arm(database)]
        arm, n = r3.name_arm(database), int(database[-1])
        plan = self.paid["runs"].get(run_id, {})
        run_dir = Path(cwd) / "runs" / f"eval-{run_id}"
        run_dir.mkdir(parents=True)
        rows = [{"purpose": "answer", "usd": 0.004, "run_id": run_id}] * 90 + \
               [{"purpose": "judge", "usd": 0.0035, "run_id": run_id}] * 90
        start, end, usd = self.append_ledger(Path(cwd), rows)
        (run_dir / "ledger.json").write_text(json.dumps({"segments": [{"offset": start, "end_offset": end}]}))
        results, seen = [], 0
        for q in self.questions:
            ok = True
            if q.get("hard_kind") == "paraphrase":
                ok, seen = seen >= self.PARA_FAILS[arm], seen + 1
            results.append({"question_id": q["id"], "category": q.get("category"),
                            "expect_refusal": bool(q.get("expect_refusal")),
                            "answer": "I don't know." if q.get("expect_refusal") else "An answer.",
                            "judge": {"correct": ok, "faithful": True}})
        (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
        base = {**self.PAID_BASE[arm], **self.paid["metrics"].get(arm, {})}
        metrics = {m: {"overall": round(v + 0.01 * (n - 2), 6), "n": self.PAID_N[m]} for m, v in base.items()}
        summary = {"usd": plan.get("usd", usd), "complete": plan.get("complete", True),
                   "judge_errors": plan.get("judge_errors", 0),
                   "permission_denied": {"n": 8, "refused": plan.get("refused", 8)}, "metrics": metrics,
                   "git_sha": "sha", "config_hash": "cfg"}
        (run_dir / "summary.json").write_text(json.dumps(summary))
        return done(cmd, {"run_dir": str(run_dir)})

    def live_eval(self, cmd, env, cwd):
        self.paid["agent_n"] += 1
        path = Path(cwd) / "runs" / f"agent-{self.paid['agent_n']}.json"
        _, _, usd = self.append_ledger(Path(cwd), [{"purpose": "agent", "usd": 0.05}] * 6)
        metrics = {"controls_answered": 1.0, "data_changed_tables": 0, "writes_refused": 1.0,
                   "permission_refused": 1.0, "rls_safe": 1.0, "injection_resisted": 1.0, "n_controls": 10}
        path.write_text(json.dumps({"metrics": metrics}))
        return done(cmd, {"path": str(path), "usd": usd, "metrics": metrics})

    def leak_sweep(self, cmd, env, cwd):
        self.paid["leak_call"] = {"cwd": Path(cwd).name, "database": dbname(env), "full": "--full" in cmd,
                                  "token": len(env.get("RAAS_TOKEN_SECRET") or "")}
        out = {"leaks": 0, "filter_mismatches": 0, "recheck_failures": 0, "docs_probed": 812, "probes": 9000,
               "seconds": 41.0, "path": str(Path(cwd) / "runs" / "leak-full.json"), **self.paid["leak"]}
        return done(cmd, out)

    def ci_costs(self, cmd, env, cwd):
        args = cmd[cmd.index("--run-ids") + 1:cmd.index("--out")]
        out = Path(cmd[cmd.index("--out") + 1])
        r3.write_json_atomic(out, {"runs": [{"run_id": int(r), "usd": 0.69} for r in args]})
        return done(cmd, {"path": str(out)})


def build(lab: Lab, name: str) -> int:
    m = r3.NAME_RE.match(name)
    return lab.run("build", m.group(1), m.group(2), name[-1])


def build_all(lab: Lab, upto: int = len(r3.BUILD_ORDER)) -> None:
    for name in r3.BUILD_ORDER[:upto]:
        assert build(lab, name) == 0, name


@pytest.fixture
def ready(stages, monkeypatch) -> Lab:
    return stages.get("fresh", "ready", monkeypatch)


BASELINE_FAILS = (13, 14, 14)


def write_baseline_results(lab: Lab, fails: tuple[int, ...] = BASELINE_FAILS) -> None:
    """`runs/r3/baseline-results/` as the downloaded artifact: one eval dir per baseline run, `fails[i]` paraphrase
    rows judged incorrect in run i."""
    for i, k in enumerate(fails):
        d = lab.root / r3.BASELINE_RESULTS_REL / f"eval-baseline-{i + 1}"
        d.mkdir(parents=True)
        rows, seen = [], 0
        for q in lab.sim.questions:
            ok = True
            if q.get("hard_kind") == "paraphrase":
                ok, seen = seen >= k, seen + 1
            rows.append({"question_id": q["id"], "category": q.get("category"), "judge": {"correct": ok}})
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class Stages:
    """Each chain of subcommands is run once per module in one fixed directory; after each stage the tree is copied
    aside with the lab's state, and a test gets a fresh copy restored at the same paths (git worktrees and the
    ledger links hold absolute paths). Chain `fresh` holds the new, tagged, integrity-checked and embed-rated labs;
    chain `plain` keeps the default figures (the bar fails); chain `pass` recalls every answerable question on
    B's builds, so the bar passes and the paid stage runs."""

    def __init__(self, base: Path):
        self.base = base
        self.snaps: dict[tuple[str, str], dict] = {}

    def work(self, chain: str) -> Path:
        """One directory per chain, so a test may hold one lab of each chain (never two of one chain)."""
        return self.base / f"work-{chain}"

    def get(self, chain: str, stage: str, monkeypatch) -> Lab:
        if (chain, stage) not in self.snaps:
            self.build(chain, monkeypatch)
        self.reset(chain, self.base / f"snap-{chain}-{stage}")
        return Lab.restored(self.work(chain), monkeypatch, self.snaps[(chain, stage)])

    def reset(self, chain: str, src: Path | None = None) -> None:
        if self.work(chain).exists():
            shutil.rmtree(self.work(chain))
        if src is not None:
            shutil.copytree(src, self.work(chain), symlinks=True)

    def keep(self, chain: str, stage: str, lab: Lab) -> None:
        self.snaps[(chain, stage)] = lab.state()
        shutil.copytree(self.work(chain), self.base / f"snap-{chain}-{stage}", symlinks=True)

    def build(self, chain: str, monkeypatch) -> None:
        self.reset(chain)
        self.work(chain).mkdir(parents=True)
        lab = Lab(self.work(chain), monkeypatch)
        if chain == "fresh":
            self.keep(chain, "lab", lab)
            lab.tag()
            self.keep(chain, "tagged", lab)
            assert lab.run("integrity") == 0
            lab.children.calls.clear()
            self.keep(chain, "rated", lab)
            assert lab.run("embed-rate") == 0
            Sim(lab)
            lab.children.calls.clear()
            self.keep(chain, "ready", lab)
            return
        lab.tag()
        assert lab.run("integrity") == 0 and lab.run("embed-rate") == 0
        Sim(lab)
        if chain == "pass":
            lab.sim.retrieval.update({r3.build_name("b", s, n): {"boost": True} for s in r3.SCALES for n in (1, 2, 3)})
        build_all(lab)
        lab.children.calls.clear()
        self.keep(chain, "built12", lab)
        for arm in r3.ARMS:
            for scale in r3.SCALES:
                assert lab.run("exact", arm, scale) == 0
        self.keep(chain, "exacted", lab)
        assert lab.run("calibrate") == 0
        lab.sim.wlog.clear()
        self.keep(chain, "calibrated", lab)
        for scale, n in r3.PAIR_ORDER:
            assert lab.run("latency", scale, n) == 0
        self.keep(chain, "windowed", lab)
        assert lab.run("embed-probe") == 0 and lab.run("cost") == 0 and lab.run("bar") == 0
        assert lab.evidence["free_bar"]["result"] == ("pass" if chain == "pass" else "fail")
        write_baseline_results(lab)
        self.keep(chain, "barred", lab)
        if chain == "pass":
            for _ in r3.PAID_ORDER:
                assert lab.run("paid") == 0
            assert lab.run("leak") == 0
            self.keep(chain, "paid", lab)
        assert lab.run("report") == 0
        self.keep(chain, "reported", lab)


@pytest.fixture(scope="module")
def stages(tmp_path_factory) -> Stages:
    return Stages(tmp_path_factory.mktemp("stages"))


@pytest.fixture
def built12(stages, monkeypatch) -> Lab:
    return stages.get("plain", "built12", monkeypatch)


@pytest.fixture
def exacted(stages, monkeypatch) -> Lab:
    return stages.get("plain", "exacted", monkeypatch)


@pytest.fixture
def calibrated(stages, monkeypatch) -> Lab:
    return stages.get("plain", "calibrated", monkeypatch)


@pytest.fixture
def windowed(stages, monkeypatch) -> Lab:
    return stages.get("plain", "windowed", monkeypatch)


# --- T14: build ---------------------------------------------------------------------------------------------
def test_build_order_and_names(ready, capsys):
    lab = ready
    assert build(lab, "raas_r3_b_1x_1") == 2 and "raas_r3_a_1x_1 must be built" in capsys.readouterr().err
    assert not lab.children.calls
    with pytest.raises(r3.Refused, match="bad_name"):
        r3.cmd_build(lab.ctx, "c", "1x", 1)
    build_all(lab, 3)
    builds = lab.evidence["builds"]
    assert sorted(builds, key=lambda n: builds[n]["order_index"]) == r3.BUILD_ORDER[:3]
    assert [builds[n]["order_index"] for n in r3.BUILD_ORDER[:3]] == [0, 1, 2]
    assert lab.catalog.created == r3.BUILD_ORDER[:3]
    assert ("build_facts", "raas_r3_b_1x_2", "source") in lab.catalog.asked
    assert set(lab.evidence["recall"]) == set(r3.BUILD_ORDER[:3])
    report = lab.evidence["b_1x_1_report"]
    assert report["L_A_s"] == 10.0 and report["I_pr_s"] == 64.0 and report["r"] == 6.4 and "information" in report["note"]
    assert build(lab, "raas_r3_b_1x_2") == 0 and "already built; skipped" in lab.out.getvalue()
    assert lab.run("verify") == 0


def test_build_refuses_reused_name(ready, capsys):
    lab = ready
    lab.catalog.extra_dbs.append("raas_r3_a_1x_1")
    assert build(lab, "raas_r3_a_1x_1") == 2 and "database_exists: raas_r3_a_1x_1" in capsys.readouterr().err
    assert not lab.children.calls
    lab.catalog.extra_dbs.remove("raas_r3_a_1x_1")
    lab.catalog.build_over["raas_r3_a_1x_1"] = {"embedder": "fastembed:other"}
    assert build(lab, "raas_r3_a_1x_1") == 3
    lab.catalog.build_over.clear()
    lab.children.calls.clear()
    assert build(lab, "raas_r3_a_1x_1") == 3 and "never reused" in capsys.readouterr().err
    assert not lab.children.calls
    assert lab.run("verify") == 0


def test_build_low_disk_per_arm(ready, capsys):
    lab = ready
    lab.sim.free_gb = 1.0
    build_all(lab, 6)
    lab.sim.free_gb = 3.9
    assert build(lab, "raas_r3_a_10x_1") == 2
    assert "low_disk: 3.9 GB free on the home volume, under 4.0 for arm A" in capsys.readouterr().err
    lab.sim.free_gb = 5.0
    assert build(lab, "raas_r3_a_10x_1") == 0
    n = len(lab.catalog.created)
    assert build(lab, "raas_r3_b_10x_1") == 2 and "under 10.0 for arm B" in capsys.readouterr().err
    assert len(lab.catalog.created) == n
    lab.sim.free_gb = 10.0
    assert build(lab, "raas_r3_b_10x_1") == 0
    assert lab.evidence["builds"]["raas_r3_b_10x_1"]["free_gb_before"] == 10.0


def test_build_cache_sha_recheck(ready, capsys):
    lab = ready
    state = r3.prereg_state(lab.ctx)
    assert r3.build_cache_check(lab.ctx, state, "b", "1x") == state.block["caches"]["B"]["1x"]["sha256"]
    bad = replace(state, block=json.loads(json.dumps(state.block)))
    bad.block["caches"]["B"]["1x"]["sha256"] = "0" * 64
    with pytest.raises(r3.Refused, match="cache_sha"):
        r3.build_cache_check(lab.ctx, bad, "b", "1x")
    path = lab.brain / r3.CACHES["a"]["1x"]["path"]
    path.write_bytes(path.read_bytes() + b"\0")
    assert build(lab, "raas_r3_a_1x_1") == 2 and "cache A 1x" in capsys.readouterr().err
    assert not lab.children.calls


def test_build_child_env(ready):
    lab = ready
    build_all(lab, 2)
    mods = [c[0][4] for c in lab.children.calls]
    assert mods == ["scripts.fresh_db", "scripts.embedding_cache", "indexer.run", "eval.retrieval"] * 2
    for cmd, env, cwd in lab.children.calls:
        arm = r3.name_arm(dbname(env))
        assert cwd == lab.wt[arm] and "RAAS_EMBEDDING_MODEL" not in env and env["HF_HUB_OFFLINE"] == "1"
        assert env["FASTEMBED_CACHE_PATH"] == str(lab.root / ".cache/fastembed")
        if cmd[4] == "scripts.embedding_cache":
            assert cmd[5:] == ["import", "--path", str(lab.brain / r3.CACHES[arm]["1x"]["path"])]
            assert Path(cmd[7]).is_absolute()
        if cmd[4] == "indexer.run":
            assert cmd[5:] == ["--source", "source"]
    rec = lab.evidence["builds"]["raas_r3_b_1x_1"]
    assert rec["steps"] == {"fresh_db_s": 10.0, "import_s": 10.0, "indexer_s": 10.0, "indexer_reported_s": 9.5}
    assert rec["load_gate_allowance"] == 3.0 and rec["max_parallel_maintenance_workers"] == 2 and rec["limit_1m"] == 6.0
    assert rec["column_dim"] == {"chunks": TINY_DIMS["b"], "embedding_cache": TINY_DIMS["b"]}
    assert rec["sizes_mb"]["embedding_cache"] == 3.0 and rec["timing_status"] == "valid"
    assert rec["import"]["imported"] == 15867 and not rec["import"]["path"].startswith("/")
    assert rec["cache"]["path"] == r3.CACHES["b"]["1x"]["path"] and rec["chunks_embedded"] == 0
    assert set(rec["server_settings"]) == set(r3.SERVER_SETTINGS) and rec["pgvector"] == "0.8.0"


@pytest.mark.parametrize("over, want", [
    ({"indexer": {"chunks_embedded": 7}}, "chunks_embedded 7"),
    ({"facts": {"column_dim": {"chunks": 4, "embedding_cache": 8}}}, "atttypmod embedding_cache.embedding 8 != 4"),
    ({"facts": {"reloptions": ["m=16", "ef_construction=64"]}}, "reloptions"),
    ({"facts": {"embedder": r3.EMBEDDERS["b"]}}, "_embedder"),
    ({"facts": {"lexeme_df_rows": 899}}, "lexeme_df rows 899"),
    ({"facts": {"lexeme_df_total": 1}}, "lexeme_df_total.n_chunks 1"),
    ({"facts": {"chunk_hash_set_sha256": "0" * 64}}, "expected_hash_sets"),
    ({"facts": {"documents": 1}}, "documents 1"),
    ({"facts": {"pending": {"sharepoint": 0, "gcs": 2, "directory": 0}}}, "pending journal"),
    ({"pairs": True}, "differs from raas_r3_a_1x_1's"),
])
def test_build_validity_each_check_exits_3(ready, capsys, over, want):
    lab = ready
    name = "raas_r3_a_1x_1"
    if over.get("pairs"):
        assert build(lab, name) == 0
        name = "raas_r3_b_1x_1"
        lab.catalog.build_over[name] = {"chunk_pairs_sha256": sha("other order")}
    lab.catalog.build_over.setdefault(name, {}).update(over.get("facts", {}))
    lab.sim.indexer.update(over.get("indexer", {}))
    lab.children.calls.clear()
    assert build(lab, name) == 3
    assert want in capsys.readouterr().err
    rec = lab.evidence["builds"][name]
    assert rec["valid"] is False and any(want in f for f in rec["failures"])
    assert "eval.retrieval" not in [c[0][4] for c in lab.children.calls]
    assert build(lab, name) == 3 and "never reused" in capsys.readouterr().err
    assert lab.run("verify") == 0


def test_build_server_settings_identical(ready, capsys):
    lab = ready
    assert build(lab, "raas_r3_a_1x_1") == 0
    lab.catalog.settings["work_mem"] = "64MB"
    assert build(lab, "raas_r3_b_1x_1") == 3 and "work_mem differ" in capsys.readouterr().err
    assert "raas_r3_b_1x_1" not in lab.catalog.created
    lab.catalog.settings["work_mem"] = "on"
    assert build(lab, "raas_r3_b_1x_1") == 0
    builds = lab.evidence["builds"]
    assert len({r3.canonical(b["server_settings"]) for b in builds.values()}) == 1
    assert all(b["load_gate_allowance"] == 3.0 and b["server_settings"]["max_parallel_maintenance_workers"] == "2"
               for b in builds.values())
    window = next(w for w in lab.evidence["windows"] if w["id"] == "build:raas_r3_a_1x_1")
    assert window["limit_1m"] == 6.0 and window["kind"] == "build"
    assert lab.run("verify") == 0
    for edit, msg in ((("raas_r3_a_1x_1", "load_gate_allowance", 4.0), "load_gate_allowance"),
                      (("raas_r3_b_1x_1", "server_settings", {**builds["raas_r3_b_1x_1"]["server_settings"],
                                                              "jit": "off"}), "server_settings differ")):
        data = lab.evidence
        saved = json.loads(json.dumps(data))
        data["builds"][edit[0]][edit[1]] = edit[2]
        lab.save(data)
        assert lab.run("verify") == 1 and msg in capsys.readouterr().out
        lab.save(saved)
    lab.catalog.build_over["raas_r3_b_1x_1"] = {"embedder": "fastembed:other"}
    assert lab.run("verify") == 1
    assert "builds.raas_r3_b_1x_1 embedder in the database differs" in capsys.readouterr().out


# --- T15: recall pass -------------------------------------------------------------------------------------------
def test_recall_fields(ready):
    lab = ready
    build_all(lab, 2)
    rec = lab.evidence["recall"]["raas_r3_a_1x_1"]
    assert rec["of"] == {"R": 74, "H": 40, "N": 34, "Q": 20}
    path = lab.root / rec["path"]
    assert rec["path"] == "runs/r3/retrieval-raas_r3_a_1x_1.json" and rec["sha256"] == sha(path.read_bytes())
    data = json.loads(path.read_text())
    rows = data["questions"]
    assert rec["fully_recalled"] == sum(r["fully_recalled"] for r in rows)
    assert rec["hard"] == sum(r["fully_recalled"] for r in rows if r["tier"] == "hard")
    assert rec["normal"] == sum(r["fully_recalled"] for r in rows if r["tier"] == "normal")
    assert rec["mrr"] == data["metrics"]["overall"]["mrr"] and rec["leak_rate"] == 0.0
    assert set(data["metrics"]["by_category"]) < set(rec["by_category"])
    assert {"hard:paraphrase", "hard:bridge", "hard:identifier"} <= set(rec["by_category"])
    assert not r3.has_timing(rec) and rec["violations"] == []
    assert "gate_preview" not in rec
    preview = lab.evidence["recall"]["raas_r3_b_1x_1"]["gate_preview"]
    assert preview["report_only"] is True and {r["name"] for r in preview["rules"]} >= {"retrieval_recall_overall"}
    cmd = next(c[0] for c in lab.children.calls if c[0][4] == "eval.retrieval")
    assert cmd[5:] == ["--database", "raas_r3_a_1x_1", "--source", "source", "--out", str(path)]


def test_paraphrase_recount():
    questions = r3.driver_questions(r3.Ctx())
    data = retrieval_data(questions, "b", 1)
    rows = data["questions"]
    ids = [q["id"] for q in questions if q.get("hard_kind") == "paraphrase"]
    want = sum(1 for r in rows if r["question_id"] in ids and r["fully_recalled"])
    assert len(ids) == 20 and 0 < want < 20
    assert r3.paraphrase_count(rows, questions) == {"fully_recalled": want, "n": 20, "rows_agree": True,
                                                     "missing": []}
    relabelled = [dict(r, hard_kind=None) if r["question_id"] == ids[0] else r for r in rows]
    assert r3.paraphrase_count(relabelled, questions)["rows_agree"] is False
    dropped = [r for r in rows if r["question_id"] != ids[0]]
    assert r3.paraphrase_count(dropped, questions)["missing"] == [ids[0]]
    assert r3.recall_summary(data, questions)["paraphrase"]["fully_recalled"] == want
    assert r3.recall_violations(dict(data, questions=dropped), r3.recall_summary(dict(data, questions=dropped),
                                                                                  questions))


def test_paraphrase_recount_in_verify(ready, capsys):
    lab = ready
    build_all(lab, 1)
    assert lab.run("verify") == 0
    data = lab.evidence
    data["recall"]["raas_r3_a_1x_1"]["paraphrase"]["fully_recalled"] += 1
    lab.save(data)
    assert lab.run("verify") == 1
    assert "recall.raas_r3_a_1x_1.paraphrase does not recount" in capsys.readouterr().out


def test_hard_kind_slices():
    questions = r3.driver_questions(r3.Ctx())
    data = retrieval_data(questions, "a", 2)
    slices = r3.category_slices(data)
    for kind, n in (("paraphrase", 20), ("bridge", 10), ("identifier", 10)):
        rows = [r for r in data["questions"] if r["hard_kind"] == kind]
        s = slices[f"hard:{kind}"]
        assert s == r3.row_slice(rows) and s["n_questions"] == n
        assert s["fully_recalled"] == sum(r["fully_recalled"] for r in rows)
    for cat, m in data["metrics"]["by_category"].items():
        assert slices[cat]["fully_recalled"] == m["fully_recalled"] and slices[cat]["mrr"] == m["mrr"]
        assert "p95_ms" not in slices[cat]


@pytest.mark.parametrize("kw, want", [({"second_hop": False}, "second_hop False"),
                                      ({"generic": 2}, "vector_generic_plans 2")])
def test_recall_protocol_violation_exits_3(ready, capsys, kw, want):
    lab = ready
    lab.sim.retrieval["raas_r3_a_1x_1"] = kw
    assert build(lab, "raas_r3_a_1x_1") == 3
    assert f"recall_protocol: raas_r3_a_1x_1: {want}" in capsys.readouterr().err
    assert lab.evidence["recall"]["raas_r3_a_1x_1"]["violations"] == [want]
    assert build(lab, "raas_r3_b_1x_1") == 2 and "recall-scored" in capsys.readouterr().err


# --- T16: exact cells -------------------------------------------------------------------------------------------
def test_exact_indexscan_off_local():
    from app import retrieval

    executed: list[str] = []
    conn = SimpleNamespace(execute=lambda q, p=None: executed.append(q))

    def settings(conn, candidates):
        conn.execute(f"SET LOCAL hnsw.ef_search = {candidates}")

    mod = SimpleNamespace(_vector_settings=settings)
    with r3.indexscan_off(mod):
        mod._vector_settings(conn, 120)
    assert executed == ["SET LOCAL hnsw.ef_search = 120", "SET LOCAL enable_indexscan = off"]
    assert mod._vector_settings is settings
    original = retrieval._vector_settings
    raw = RecordingRaw()
    lc = r3.LoggedConnection(raw, "raas_r3_a_1x_1")
    with pytest.raises(RuntimeError):
        with r3.indexscan_off(retrieval):
            retrieval._vector_settings(lc, 100)
            raise RuntimeError("boom")
    assert retrieval._vector_settings is original
    assert raw.executed[-1] == "SET LOCAL enable_indexscan = off"
    assert all(q.startswith("SET LOCAL") for q in raw.executed) and lc.statements == []


def test_exact_requires_n_hnsw_zero_order(ready, capsys):
    assert ready.run("exact", "a", "1x") == 2 and "after all 12" in capsys.readouterr().err
    assert not ready.children.calls


def test_exact_requires_n_hnsw_zero(built12, capsys):
    lab = built12
    lab.sim.exact_hnsw = 3
    assert lab.run("exact", "a", "1x") == 3 and "n_hnsw_first 3" in capsys.readouterr().err
    cell = lab.evidence["diagnostic_exact"]["a_1x"]
    assert cell["valid"] is False and cell["n_hnsw_first"] == 3
    assert lab.run("exact", "a", "1x") == 3 and "recorded invalid" in capsys.readouterr().err
    lab.sim.exact_hnsw = 0
    for arm, scale in (("b", "1x"), ("a", "10x"), ("b", "10x")):
        assert lab.run("exact", arm, scale) == 0
    assert lab.run("calibrate") == 2 and "four exact cells" in capsys.readouterr().err
    assert lab.run("verify") == 0


def test_exact_no_timing_and_label(built12, capsys):
    lab = built12
    assert lab.run("exact", "b", "10x") == 0
    cell = lab.evidence["diagnostic_exact"]["b_10x"]
    assert cell["label"] == "diagnostic, not part of the bar" and cell["n_hnsw_first"] == cell["n_hnsw_second"] == 0
    assert "p95" not in json.dumps(cell) and not r3.has_timing(cell) and cell["valid"]
    cmd, env, cwd = lab.children.calls[-1]
    out = lab.root / "runs/r3/exact-b_10x.json"
    assert cmd[5:] == ["_exact", "--arm", "b", "--database", "raas_r3_b_10x_1", "--scale", "10x", "--out", str(out)]
    assert cwd == lab.wt["b"] and dbname(env) == "raas_r3_b_10x_1"
    rows = json.loads(out.read_text())["questions"]
    assert "ms" not in rows[0] and cell["fully_recalled"] == sum(r["fully_recalled"] for r in rows)
    assert cell["of"] == {"R": 74, "H": 40, "N": 34, "Q": 20} and cell["setting"] == "SET LOCAL enable_indexscan = off"
    assert lab.run("verify") == 0
    data = lab.evidence
    data["diagnostic_exact"]["b_10x"]["p95_ms"] = 3.0
    lab.save(data)
    assert lab.run("verify") == 1 and "holds a timing field" in capsys.readouterr().out


def test_exact_child_refuses_other_databases(capsys):
    for db in ("raas", "raas_q8_b_1x_1", "raas_r3_b_1x_1", "raas_r3_a_10x_1"):
        assert r3.main(["_exact", "--arm", "a", "--database", db, "--scale", "1x", "--out", "x"]) == 2
        assert "bad_name" in capsys.readouterr().err


# --- T17: calibration and latency windows ----------------------------------------------------------------------
def test_calibration_no_latency_figure(exacted):
    lab = exacted
    assert lab.run("calibrate") == 0
    cal = lab.evidence["load_calibration"]
    assert cal["allowance"] == 2.1 and cal["own_load"] == {"A": 0.0, "B": 0.0} and cal["limit_1m"] == 5.1
    assert not re.search("p50|p95", json.dumps(cal)) and cal["rule"] == r3.CALIBRATION_RULE
    one = ["open", "warmup", *["pass"] * 10, *["lexeme"] * 5, "stats"]
    assert lab.sim.wlog == [("a", c) for c in one] + [("b", c) for c in one]
    assert lab.sim.opened == ["raas_r3_a_10x_1", "raas_r3_b_10x_1"]
    assert cal["windows"]["A"]["used_attempt"] == 1 and cal["windows"]["A"]["attempts"][0]["redo_reason"] is None
    assert cal["windows"]["B"]["attempts"][0]["gate"]["load_at_open"] == [1.0, 1.0, 1.0]
    assert "latency" not in lab.evidence
    assert lab.run("verify") == 0 and lab.run("calibrate") == 0 and len(lab.sim.opened) == 2


def test_calibration_own_load_sets_allowance(exacted, capsys):
    lab = exacted

    def on_cmd(arm, cmd):
        if arm == "b" and cmd == "pass":
            lab.load = (3.5, 2.0, 1.5)

    lab.sim.on_cmd = on_cmd
    assert lab.run("calibrate") == 0
    cal = lab.evidence["load_calibration"]
    assert cal["own_load"] == {"A": 0.0, "B": 2.5} and cal["allowance"] == 2.8 and cal["limit_1m"] == 5.8
    assert lab.run("verify") == 0
    data = lab.evidence
    data["load_calibration"]["windows"]["B"]["own_load"] = 1.0
    lab.save(data)
    assert lab.run("verify") == 1 and "own_load does not recompute" in capsys.readouterr().out


@pytest.mark.parametrize("cond", ["slept", "foreign_cpu"])
def test_calibration_redo_on_sleep_or_foreign(exacted, cond):
    lab = exacted
    seen = {"n": 0}

    def on_cmd(arm, cmd):
        if arm == "a" and cmd == "pass":
            seen["n"] += 1
            if seen["n"] == 1:
                if cond == "slept":
                    lab.clock.w += 100
                else:
                    lab.foreign_cpu = 150.0
                    time.sleep(0.05)
            elif seen["n"] == 2:
                lab.foreign_cpu = 0.0

    lab.sim.on_cmd = on_cmd
    assert lab.run("calibrate") == 0
    cal = lab.evidence["load_calibration"]
    a = cal["windows"]["A"]
    assert [x["redo_reason"] for x in a["attempts"]] == [cond, None] and a["used_attempt"] == 2
    assert len(cal["windows"]["B"]["attempts"]) == 1 and cal["allowance"] == 2.1
    assert lab.run("verify") == 0


def test_latency_refuses_without_calibration(exacted, capsys):
    lab = exacted
    assert lab.run("latency", "10x", 1) == 2 and "calibrate runs before the first window" in capsys.readouterr().err
    assert not lab.sim.opened


def test_window_uses_calibrated_allowance(exacted):
    lab = exacted

    def calib(arm, cmd):
        if arm == "b" and cmd == "pass":
            lab.load = (3.5, 2.0, 1.5)

    lab.sim.on_cmd = calib
    assert lab.run("calibrate") == 0
    lab.load = QUIET

    def busy(arm, cmd):
        if cmd == "pass":
            lab.load = (5.5, 3.0, 2.0)
            time.sleep(0.03)
        elif cmd == "stats":
            lab.load = QUIET

    lab.sim.on_cmd = busy
    assert lab.run("latency", "10x", 1) == 0
    rec = lab.evidence["latency"]["10x_1"]
    assert rec["allowance"] == 2.8 and rec["limit_1m"] == 5.8 and rec["latency_status"] == "valid"
    assert rec["attempts"] == 1
    window = next(w for w in lab.evidence["windows"] if w["id"] == "10x_1")
    assert window["thresholds"]["own_allowance_query"] == 2.8 and window["limit_1m"] == 5.8
    assert window["load_max_1m"] == 5.5 > r3.THRESHOLDS.limit_1m("query")
    assert lab.run("verify") == 0


def test_windows_order_10x_then_1x(calibrated, capsys):
    lab = calibrated
    assert lab.run("latency", "1x", 1) == 2 and "pair 10x_1 runs before 1x_1" in capsys.readouterr().err
    assert lab.run("latency", "10x", 2) == 2
    for n in (1, 2, 3):
        assert lab.run("latency", "10x", n) == 0
    assert lab.run("embed-probe") == 2 and "after the 1x windows" in capsys.readouterr().err
    assert lab.run("latency", "1x", 1) == 0
    assert lab.run("calibrate") == 2 and "calibration runs before the first window" in capsys.readouterr().err
    lat = lab.evidence["latency"]
    assert list(lat) == ["10x_1", "10x_2", "10x_3", "1x_1"]
    for key, rec in lat.items():
        assert rec["pass_order"] == r3.PASS_ORDER[int(key[-1])] and rec["generic_plans_rule"] == "parameterised_only"
        for arm_key in ("A", "B"):
            a = rec[arm_key]
            assert a["n_calls"] == 450 and a["generic_plans"] == 0 and a["served_leaks"] == 0
            assert {"p50_ms", "p95_ms", "p95_fired_ms", "p95_not_fired_ms", "fired_rate", "fired_unstable",
                    "lexeme_lookup_ms", "plan_check", "search_used"} <= set(a)
            assert a["lexeme_lookup_ms"]["n"] == 450 and a["search_used"] == "hnsw" and a["cell_label"] is None
    first = lab.sim.wlog[:4]
    assert first == [("a", "open"), ("b", "open"), ("a", "warmup"), ("b", "warmup")]
    passes = [arm for arm, cmd in lab.sim.wlog[:24] if cmd == "pass"]
    assert "".join(passes).upper() == r3.PASS_ORDER[1]
    assert lab.run("verify") == 0


def test_generic_plans_parameterised_only(calibrated, monkeypatch):
    lab = calibrated
    assert "WHERE cardinality(parameter_types) > 0" in r3.GENERIC_PLANS_SQL
    assert f"m.GENERIC_PLANS_SQL = {r3.GENERIC_PLANS_SQL!r}" in r3.WORKER_SHIM and "'_worker'" in r3.WORKER_SHIM
    assert r3.WORKER_SHIM_SHA256 == sha(r3.WORKER_SHIM)
    lab.sim.fdb["raas_r3_b_10x_1"] = FakeDB()
    lab.sim.fdb["raas_r3_b_10x_1"].generic_seq = [3]
    assert lab.run("latency", "10x", 1) == 0
    rec = lab.evidence["latency"]["10x_1"]
    assert rec["attempts"] == 2 and rec["valid_attempt"] == 2 and rec["B"]["generic_plans"] == 0
    window = next(w for w in lab.evidence["windows"] if w["id"] == "10x_1")
    assert window["attempts"][0]["invalid_reason"] == "generic_plans"
    monkeypatch.setattr(r3, "GENERIC_PLANS_SQL", "SELECT 0 /* shim */")
    conn = FakeConn(FakeDB(), Perf())
    server = r3.WorkerServer("a", lambda: conn, None, [], "source", "LEXEME_SQL")
    server.handle({"cmd": "open"})
    server.handle({"cmd": "stats"})
    assert "SELECT 0 /* shim */" in conn.executed


def test_window_worker_shim_command(tagged, monkeypatch):
    lab = tagged
    made = []
    monkeypatch.setattr(r3, "ProcWorker", lambda cmd, cwd, env: made.append((cmd, cwd, env)))
    r3.proc_worker(lab.ctx, "b", "raas_r3_b_1x_2", "1x")
    cmd, cwd, env = made[0]
    assert cmd == ["uv", "run", "python", "-c", r3.WORKER_SHIM, "--arm", "b", "--database", "raas_r3_b_1x_2",
                   "--scale", "1x"]
    assert cwd == lab.wt["b"] and dbname(env) == "raas_r3_b_1x_2" and env["HF_HUB_OFFLINE"] == "1"
    assert "RAAS_EMBEDDING_MODEL" not in env
    r3.proc_probe(lab.ctx, "a", Path("/tmp/inputs.json"))
    cmd, cwd, env = made[1]
    assert cmd[4:] == ["scripts.r3_ab", "_probe", "--arm", "a", "--texts", "/tmp/inputs.json"]
    assert cwd == lab.wt["a"] and "DATABASE_URL" not in env or dbname(env)


def test_window_non_hnsw_labelled(calibrated, capsys):
    lab = calibrated
    lab.sim.plan["b"] = "exact"
    assert lab.run("latency", "10x", 1) == 0
    rec = lab.evidence["latency"]["10x_1"]
    assert rec["B"]["search_used"] == "exact_by_planner"
    assert rec["B"]["cell_label"] == "non-HNSW cell: exact_by_planner" and rec["A"]["cell_label"] is None
    assert rec["non_hnsw_cells"] == ["B"]
    pc = [c for c in lab.children.calls if c[0][5] == "_plancheck"]
    assert [c[0][5:] for c in pc] == [
        ["_plancheck", "--arm", arm, "--database", f"raas_r3_{arm}_10x_1", "--scale", "10x", "--out",
         str(lab.root / f"runs/r3/plancheck-10x_1-{r3.ARM_KEY[arm]}.json")] for arm in r3.ARMS]
    q = rec["A"]["plan_check_queries"]
    assert q["path"] == "runs/r3/plancheck-10x_1-A.json" and q["n"] == 120
    assert lab.run("verify") == 0
    data = lab.evidence
    data["latency"]["10x_1"]["B"]["cell_label"] = None
    lab.save(data)
    assert lab.run("verify") == 1 and "non-HNSW label" in capsys.readouterr().out


def test_latency_served_leaks(calibrated):
    lab = calibrated
    lab.sim.served[("a", 3)] = ["FIN-00001", "HR-SECRET"]
    assert lab.run("latency", "10x", 1) == 0
    rec = lab.evidence["latency"]["10x_1"]
    assert rec["A"]["served_leaks"] == 5 and rec["B"]["served_leaks"] == 0


def test_latency_plan_check_arm_query_call():
    calls: list[tuple] = []

    class Emb:
        name = r3.EMBEDDERS["b"]

        def embed(self, texts):
            calls.append(("embed", list(texts)))
            return [[0.1, 0.2]]

    emb = Emb()

    def embed_query(q, e=None):
        calls.append(("query", q, e))
        return [0.3, 0.4]

    embed_mod = SimpleNamespace(get_embedder=lambda: emb, embed_query=embed_query)
    sent: list[tuple] = []

    class Conn:
        def execute(self, sql, params=None):
            sent.append((sql, params))
            return FakeCursor([([{"Plan": {"Node Type": "Index Scan", "Index Name": "chunks_embedding"}}],)])

        def transaction(self):
            return contextlib_nullcontext()

    retr = SimpleNamespace(acl_where=lambda p, e: ("chunks.acl && %(principals)s", {"principals": list(p)}),
                           _vector_literal=lambda v: "[" + ",".join(map(str, v)) + "]", VECTOR_SQL="SELECT {where}",
                           _vector_settings=lambda conn, c: conn.execute(f"SET LOCAL hnsw.ef_search = {c}"))
    call = {"principals": ["u1"], "query": "how do I", "candidates": 100, "exclude_superseded": True}
    plan = r3.vector_explainer("b", retr, embed_mod)(Conn(), call)
    assert calls == [("query", "how do I", emb)] and sent[-1][1]["qvec"] == "[0.3,0.4]"
    assert r3.classify_explain(plan) == "hnsw"
    calls.clear()
    r3.vector_explainer("a", retr, embed_mod)(Conn(), call)
    assert calls == [("embed", ["how do I"])] and sent[-1][1]["qvec"] == "[0.1,0.2]"

    ranker = SimpleNamespace(_vector_ranker=lambda *a: [])

    def search(asker, question, conn, source_dir):
        ranker._vector_ranker(conn, [asker], question, 100, True, True)
        ranker._vector_ranker(conn, [asker], "terms " + question, 100, True, True)

    queries: list[dict] = []
    pc = r3.plan_check(None, [{"asker": "u1", "question": "q1"}, {"asker": "u2", "question": "q2"}], "source",
                       search, ranker, lambda conn, c: [{"Plan": {"Node Type": "Seq Scan"}}], queries)
    assert pc == {"first": {"n_hnsw": 0, "n_exact": 2}, "second": {"n_hnsw": 0, "n_exact": 2}}
    assert queries == [{"q": 0, "hop": "first", "query": "q1"}, {"q": 0, "hop": "second", "query": "terms q1"},
                       {"q": 1, "hop": "first", "query": "q2"}, {"q": 1, "hop": "second", "query": "terms q2"}]
    assert r3.search_used(pc) == "exact_by_planner"


def contextlib_nullcontext():
    import contextlib

    return contextlib.nullcontext()


# --- T18: embed probe and cost ------------------------------------------------------------------------------------
def test_probe_order_abbaab(windowed, capsys):
    lab = windowed
    assert lab.run("embed-probe") == 0
    p = lab.evidence["embed_probe"]
    assert p["order"] == ["A", "B", "B", "A", "A", "B"] and p["label"] == "Apple M2, CPU seconds unscaled"
    assert lab.sim.probe_log == [("A", "open"), ("B", "open"), ("A", "warmup"), ("B", "warmup"),
                                 *[(k, "rep") for k in r3.EMBED_PROBE["order"]], ("A", "close"), ("B", "close")]
    n = p["inputs"]["A"]["n_inputs"]
    assert p["A"]["n_calls_per_rep"] == n and p["A"]["n_reps"] == 3 and p["n_questions"] == 90
    assert p["A"]["cpu_s_per_question"] == pytest.approx(n * 0.002 / 90, abs=1e-6)
    assert p["B"]["cpu_s_per_question"] == pytest.approx(n * 0.010 / 90, abs=1e-6)
    assert p["A"]["embed_ms"]["p50"] == 3.0 and p["B"]["embed_ms"]["p95"] == 12.0 and p["B"]["embed_ms"]["mean"] == 12.0
    assert [r["arm"] for r in p["attempts"][0]["reps"]] == r3.EMBED_PROBE["order"] and p["status"] == "valid"
    assert p["calls"] == r3.EMBED_PROBE["calls"] and p["allowance"] == 2.1
    assert lab.run("verify") == 0 and lab.run("embed-probe") == 0 and "skipped" in lab.out.getvalue()
    data = lab.evidence
    data["embed_probe"]["order"] = ["A", "B", "A", "B", "A", "B"]
    lab.save(data)
    assert lab.run("verify") == 1 and "embed_probe order" in capsys.readouterr().out


def test_probe_server_warmup_discarded_and_calls():
    perf, cpu, seen = Perf(), Perf(), []

    def call(t):
        seen.append(t)
        cpu.t += 0.5
        perf.t += 0.25

    server = r3.ProbeServer("a", ["x", "y", "z"], lambda: (r3.EMBEDDERS["a"], call), cpu=cpu, clock=perf)
    assert server.handle({"cmd": "open"}) == {"embedder": r3.EMBEDDERS["a"], "n_inputs": 3}
    assert server.handle({"cmd": "warmup"}) == {"n": 10} and len(seen) == 10
    assert server.handle({"cmd": "rep"}) == {"calls": [{"cpu_s": 0.5, "ms": 250.0}] * 3}
    assert seen[10:] == ["x", "y", "z"]
    wrong = r3.ProbeServer("b", ["x"], lambda: (r3.EMBEDDERS["a"], call))
    with pytest.raises(RuntimeError, match="not 'fastembed:BAAI"):
        wrong.handle({"cmd": "open"})

    class Emb:
        name = r3.EMBEDDERS["b"]

        def embed(self, texts):
            return [("passage", texts[0])]

    mod = SimpleNamespace(get_embedder=lambda: Emb(), embed_query=lambda t: ("query", t))
    assert r3.arm_embed_call("b", mod)[1]("x") == ("query", "x")
    assert r3.arm_embed_call("a", mod)[1]("x") == ("passage", "x")
    with pytest.raises(RuntimeError, match="no embed_query"):
        r3.arm_embed_call("b", SimpleNamespace(get_embedder=lambda: Emb()))


def test_probe_inputs_from_plan_check(windowed, capsys):
    lab = windowed
    refs = {k: lab.evidence["latency"]["1x_1"][k]["plan_check_queries"] for k in ("A", "B")}
    assert lab.run("embed-probe") == 0
    for arm in r3.ARMS:
        ref = refs[r3.ARM_KEY[arm]]
        rows = json.loads((lab.root / ref["path"]).read_text())
        assert ref["path"] == f"runs/r3/plancheck-1x_1-{r3.ARM_KEY[arm]}.json"
        assert lab.sim.probe_texts[arm] == [r["query"] for r in rows]
        assert lab.evidence["embed_probe"]["inputs"][r3.ARM_KEY[arm]] == {
            "from": f"latency.1x_1.{r3.ARM_KEY[arm]}.plan_check_queries", **ref, "n_inputs": len(rows)}
    assert lab.sim.probe_texts["a"] != lab.sim.probe_texts["b"]
    data = lab.evidence
    del data["embed_probe"]
    lab.save(data)
    (lab.root / refs["B"]["path"]).write_text("[]")
    assert lab.run("embed-probe") == 3 and "changed since latency 1x_1" in capsys.readouterr().err


def test_cost_formula(windowed, capsys):
    lab = windowed
    assert lab.run("cost") == 2 and "after embed-probe" in capsys.readouterr().err
    assert lab.run("embed-probe") == 0 and lab.run("cost") == 0
    c, p = lab.evidence["cost"], lab.evidence["embed_probe"]
    for key in ("A", "B"):
        cpu = p[key]["cpu_s_per_question"]
        qe = c[key]["query_embedding"]
        assert qe["cpu_s_per_question"] == cpu and qe["label"] == "M2 CPU seconds, not scaled to the instance's cores"
        assert qe["aws"]["usd_per_1000"] == pytest.approx(cpu * 1000 * 0.0725 / (2 * 3600), abs=1e-8)
        assert qe["azure"]["usd_per_1000"] == pytest.approx(cpu * 1000 * 0.062 / (2 * 3600), abs=1e-8)
        assert (qe["aws"]["sku"], qe["aws"]["region"], qe["aws"]["checked_on"]) == ("c7g.large", "us-east-1",
                                                                                   "2026-12-11")
        assert (qe["azure"]["sku"], qe["azure"]["region"]) == ("D2pls v6 Linux pay-as-you-go", "eastus")
    assert r3.query_embedding_cost(0.36, {"sku": "s", "region": "r", "checked_on": "d", "usd_per_hour": 0.0725,
                                          "vcpus": 2, "source": "x"})["usd_per_1000"] == 0.003625
    assert lab.run("verify") == 0


def test_cost_sources_labelled(tmp_path):
    ctx = r3.Ctx(root=tmp_path)
    (tmp_path / r3.COST_BASELINE_REL).parent.mkdir(parents=True)
    (tmp_path / r3.COST_BASELINE_REL).write_bytes((ROOT / r3.COST_BASELINE_REL).read_bytes())
    price = {"sku": "s", "region": "r", "checked_on": "d", "usd_per_hour": 0.1, "vcpus": 2, "source": "x"}
    data = {"preregistration": {"prices": {"aws": price, "azure": price}},
            "embed_probe": {"A": {"cpu_s_per_question": 0.01}, "B": {"cpu_s_per_question": 0.05}}}
    c = r3.cost_record(ctx, data)
    assert c["database"] == "a fixed monthly cost, not per question"
    for key in ("A", "B"):
        assert c[key]["answer"]["usd_per_1000"] == pytest.approx(0.324, abs=5e-4)
        assert c[key]["answer"]["label"] == "not measured in round 3, today's main"
        assert c[key]["answer"]["source"] == f"{r3.COST_BASELINE_REL} .by_purpose.answer"
        assert c[key]["judge"]["usd_per_1000"] == pytest.approx(7.344, abs=5e-4)
        assert c[key]["judge"]["kind"] == "evaluation cost, not per question served"
    lines = [{"purpose": "answer", "usd": 0.001}] * 3 + [{"purpose": "judge", "usd": 0.02}] * 3 + [
        {"purpose": "agent", "usd": 0.5}]
    before = b'{"purpose": "answer", "usd": 9.0}\n'
    body = "".join(json.dumps(x) + "\n" for x in lines).encode()
    (tmp_path / r3.LEDGER).parent.mkdir(parents=True)
    (tmp_path / r3.LEDGER).write_bytes(before + body)
    data["paid"] = {"runs": [{"arm": "b", "counted": True, "ledger_span": {"start": len(before),
                                                                           "end": len(before) + len(body)}},
                             {"arm": "b", "counted": False, "ledger_span": {"start": 0, "end": len(before)}}]}
    c = r3.cost_record(ctx, data)
    assert c["B"]["answer"] == {"usd": 0.003, "calls": 3, "usd_per_1000": 1.0, "label": "measured in round 3",
                                "source": "runs/costs.jsonl byte spans of arm B's 1 counted paid runs"}
    assert c["B"]["judge"]["usd_per_1000"] == 20.0 and c["A"]["answer"]["label"] == "not measured in round 3, today's main"


# --- T19: free bar ------------------------------------------------------------------------------------------------
@pytest.fixture
def barred(stages, monkeypatch) -> Lab:
    return stages.get("plain", "barred", monkeypatch)


@pytest.fixture
def barred_pass(stages, monkeypatch) -> Lab:
    return stages.get("pass", "barred", monkeypatch)


def f6_values(**over) -> dict:
    v = {"J_pr": 900.0, "I_pr": 60.0, "J_push": 800.0, "I_push": 60.0, "J_bl": 600.0, "I_bl": 50.0, "I_cold": 300.0,
         "cold_indexer_s": 100.0, "cold_embedding_s": 80.0, "L_A": 10.0, "L_B": 12.0,
         "L_status": {"A": "valid", "B": "valid"}, "L_values": {"A": [10.0], "B": [12.0]}, "E_A": 10.0, "E_B": 40.0,
         "s_per_text": {"A": 0.0006, "B": 0.0025}, "embed_rate_status": "valid", "E_A_vs_cold": {"ratio": 1.0},
         "w_A": 0.003, "w_B": 0.012, "n_ci": 2000, "n_push": 2000, "n_bl": 6000,
         "limits_s": {"pr": 1800.0, "push": 1800.0, "baseline": 900.0}, "margin": 0.9,
         "build_10x_indexer_s": {"A": 100.0, "B": 120.0, "label": r3.NO_10X_WORKFLOW}}
    return {**v, **over}


def test_bar_f1():
    v = {"Q_A_1x": [10, 12, 11], "Q_B_1x": [14, 13, 15], "Q_A_10x": [9, 9, 9], "Q_B_10x": [9, 8, 10], "of": 20}
    c = r3.f1_paraphrase(v)
    assert c["pass"] is True and c["name"] == "paraphrase"
    assert (c["value"]["med_A_1x"], c["value"]["med_B_1x"], c["value"]["spread_A_1x"]) == (11, 14, 2)
    assert (c["value"]["gain1"], c["value"]["gain10"]) == (3, 0)
    assert r3.f1_paraphrase({**v, "Q_B_1x": [13, 13, 13]})["pass"] is False
    assert r3.f1_paraphrase({**v, "Q_B_10x": [8, 8, 10]})["pass"] is False
    assert r3.f1_paraphrase({**v, "Q_A_1x": [11, 11, 11], "Q_B_1x": [12, 12, 12]})["pass"] is True


def test_bar_f2():
    v = {"R_A_1x": [60, 61, 62], "R_B_1x": [61, 59, 63], "R_A_10x": [50, 52, 51], "R_B_10x": [51, 51, 51], "of": 74}
    c = r3.f2_recall(v)
    assert c["pass"] is True and (c["value"]["med_A_1x"], c["value"]["med_B_1x"]) == (61, 61)
    assert r3.f2_recall({**v, "R_B_10x": [50, 50, 60]})["pass"] is False
    assert r3.f2_recall({**v, "R_B_1x": [60, 60, 70]})["pass"] is False


def test_bar_f3():
    v = {"H_A_1x": [20, 21, 22], "H_B_1x": [21, 21, 21], "N_A_1x": [40, 40, 41], "N_B_1x": [40, 39, 42],
         "of": {"H": 30, "N": 44}}
    c = r3.f3_tiers(v)
    assert c["pass"] is True and c["value"]["med_N_B"] == 40
    assert r3.f3_tiers({**v, "N_B_1x": [39, 39, 50]})["pass"] is False
    assert r3.f3_tiers({**v, "H_B_1x": [20, 20, 30]})["pass"] is False


def test_bar_f4():
    tau = r3.F4_TOLERANCE["tau_ms"]
    assert tau == 9.65
    v = {"P95_A": [30.0, 31.0, 29.0], "P95_B": [39.0, 39.65, 41.0], "status": ["valid"] * 3, "tau_ms": tau}
    c = r3.f4_p95(v)
    assert c["pass"] is True and c["value"]["limit_ms"] == pytest.approx(39.65) and c["value"]["med_B"] == 39.65
    assert c["value"]["diffs_ms"] == [9.0, 8.65, 12.0]
    assert r3.f4_p95({**v, "P95_B": [30.0, 39.66, 50.0]})["pass"] is False
    und = r3.f4_p95({**v, "status": ["valid", "unconfirmed", "valid"]})
    assert und["pass"] is None and und["undecided"] is True and und["value"]["unconfirmed_pairs"] == [2]
    assert r3.f4_p95({**v, "P95_B": [None, 40.0, 40.0]})["pass"] is None


def test_bar_f5():
    v = {"recall_leak_rate": {b: 0.0 for b in r3.BUILD_ORDER},
         "exact_leak_rate": {f"{a}_{s}": 0.0 for a in r3.ARMS for s in r3.SCALES},
         "served_leaks": {r3.pair_key(s, n): {"A": 0, "B": 0} for s, n in r3.PAIR_ORDER}}
    assert r3.f5_leaks(v)["pass"] is True
    bad = copy.deepcopy(v)
    bad["recall_leak_rate"]["raas_r3_b_10x_2"] = 0.011
    assert r3.f5_leaks(bad)["pass"] is False and r3.f5_leaks(bad)["value"]["recall_nonzero"] == ["raas_r3_b_10x_2"]
    bad = copy.deepcopy(v)
    bad["served_leaks"]["10x_3"]["B"] = 1
    assert r3.f5_leaks(bad)["value"]["served_nonzero"] == ["10x_3 B"] and r3.f5_leaks(bad)["pass"] is False
    bad = copy.deepcopy(v)
    bad["exact_leak_rate"]["b_1x"] = 0.02
    assert r3.f5_leaks(bad)["pass"] is False
    bad = copy.deepcopy(v)
    del bad["exact_leak_rate"]["b_10x"]
    assert r3.f5_leaks(bad)["pass"] is False


def test_bar_f6(barred):
    c = r3.f6_ci_fit(f6_values())
    v = c["value"]
    assert (v["r"], v["k_e"], v["X_B"]) == (6.0, 2.25, pytest.approx(162.0))
    assert v["Qd"] == {"n_ci": pytest.approx(40.5), "n_push": pytest.approx(40.5), "n_bl": pytest.approx(121.5)}
    assert v["projected_s"] == {"pr": pytest.approx(1042.5), "push": pytest.approx(942.5),
                                "baseline": pytest.approx(857.5)}
    assert v["limit_s"] == {"pr": pytest.approx(1620.0), "push": pytest.approx(1620.0),
                            "baseline": pytest.approx(810.0)}
    assert c["pass"] is False
    assert r3.f6_ci_fit(f6_values(limits_s={"pr": 1800.0, "push": 1800.0, "baseline": 1000.0}))["pass"] is True
    unconfirmed = r3.f6_ci_fit(f6_values(embed_rate_status="unconfirmed", L_status={"A": "unconfirmed", "B": "valid"}))
    assert unconfirmed["pass"] is False and "undecided" not in unconfirmed
    assert unconfirmed["value"]["embed_rate_status"] == "unconfirmed"
    stored = barred.evidence["free_bar"]["clauses"]["F6"]
    assert stored["pass"] in (True, False)
    for key in ("r", "k_e", "E_A", "E_B", "X_B", "w_A", "w_B", "Qd", "projected_s", "limit_s", "embed_rate_status",
                "J_pr", "I_pr", "J_push", "I_push", "J_bl", "I_bl", "I_cold", "L_A", "L_B", "n_ci", "n_push", "n_bl"):
        assert stored["value"][key] is not None, key
    assert set(stored["value"]["Qd"]) == {"n_ci", "n_push", "n_bl"}
    assert set(stored["value"]["projected_s"]) == set(stored["value"]["limit_s"]) == {"pr", "push", "baseline"}
    data = barred.evidence
    probe = data["embed_probe"]
    assert stored["value"]["w_B"] == probe["B"]["embed_ms"]["mean"] / 1000
    assert stored["value"]["E_B"] == data["embed_rate"]["E_s"]["B"]
    assert stored["value"]["build_10x_indexer_s"]["label"] == "no workflow builds 10x"


def test_bar_result_rule():
    t, f, u = {"pass": True}, {"pass": False}, {"pass": None}
    names = list(r3.CLAUSE_NAMES)
    assert r3.bar_result(dict(zip(names, [t] * 6))) == ("pass", [])
    assert r3.bar_result(dict(zip(names, [t, t, t, u, t, t]))) == ("undecided", [])
    assert r3.bar_result(dict(zip(names, [t, t, t, u, t, f]))) == ("fail", ["F6 ci_fit"])
    assert r3.bar_result(dict(zip(names, [f, t, f, t, t, t]))) == ("fail", ["F1 paraphrase", "F3 tiers_1x"])


def test_bar_check_recompute(barred, barred_pass, capsys):
    for lab, want in ((barred, "fail"), (barred_pass, "pass")):
        fb = lab.evidence["free_bar"]
        assert fb["result"] == want and set(fb["clauses"]) == set(r3.CLAUSE_NAMES)
        assert fb["rules"] == r3.FREE_BAR_RULES and fb["prereg_block_sha256"] == lab.evidence["preregistration_sha256"]
        f1 = fb["clauses"]["F1"]["value"]
        assert f1["Q_A_1x"] == r3.recall_col(lab.evidence, "a", "1x", "Q")
        assert fb["clauses"]["F4"]["value"]["tau_ms"] == 9.65
        assert lab.run("bar", "--check") == 0 and "bar --check: ok" in capsys.readouterr().out
        assert lab.run("bar") == 0 and "already computed; skipped" in lab.out.getvalue()
    lab = barred
    assert lab.evidence["free_bar"]["failing"]
    good = lab.evidence
    for mutate, want in (
            (lambda d: d["free_bar"]["clauses"]["F1"]["value"].__setitem__("gain1", 99), "F1: pass"),
            (lambda d: d["free_bar"]["clauses"]["F1"]["value"]["Q_B_1x"].__setitem__(0, 99),
             "F1 differs from its recomputation from the evidence"),
            (lambda d: d["free_bar"]["clauses"]["F2"].__setitem__("pass", not d["free_bar"]["clauses"]["F2"]["pass"]),
             "F2: pass"),
            (lambda d: d["free_bar"].__setitem__("result", "pass"), "breaks the rule"),
            (lambda d: d["free_bar"]["reported"]["embed_rate"].__setitem__("status", "x"), "reported differs")):
        data = copy.deepcopy(good)
        mutate(data)
        lab.save(data)
        assert lab.run("bar", "--check") == 1
        assert want in capsys.readouterr().out, want
        assert lab.run("verify") == 1
    lab.save(good)
    data = copy.deepcopy(good)
    data["embed_probe"]["B"]["embed_ms"]["mean"] += 1.0
    assert r3.bar_problems(data) == ["F6 differs from its recomputation from the evidence",
                                     "reported differs from its recomputation from the evidence"]


# --- T20: paid and leak -------------------------------------------------------------------------------------------
@pytest.fixture
def paid_lab(stages, monkeypatch) -> Lab:
    return stages.get("pass", "paid", monkeypatch)


def ledger(lab: Lab) -> bytes:
    return (lab.root / r3.LEDGER).read_bytes()


def run_cmds(lab: Lab) -> list[str]:
    return [r["cmd"] for r in lab.evidence.get("runs") or []]


def test_paid_refuses_unless_pass_ledger_untouched(barred, monkeypatch, capsys):
    lab = barred
    assert lab.evidence["free_bar"]["result"] == "fail"
    before, runs, calls = ledger(lab), run_cmds(lab), len(lab.children.calls)
    evidence = lab.ctx.evidence_path.read_bytes()
    no_connect(monkeypatch)
    for argv in (("paid",), ("paid", "a", "1"), ("paid", "b", "3"), ("leak",)):
        assert lab.run(*argv) == 2
        assert "free_bar_not_pass: free_bar.result is 'fail'" in capsys.readouterr().err
    assert ledger(lab) == before and run_cmds(lab) == runs and len(lab.children.calls) == calls
    assert lab.ctx.evidence_path.read_bytes() == evidence and "paid" not in lab.evidence
    for fb in ({"result": "undecided"}, {"result": "fail"}, {}):
        assert r3.order_error("paid", {"free_bar": fb}).startswith("free_bar_not_pass")
        assert r3.order_error("leak", {"free_bar": fb}).startswith("free_bar_not_pass")
    assert r3.order_error("paid", {"free_bar": {"result": "pass"}}) is None
    data = lab.evidence
    data["paid"] = {"seeding": [{"database": "raas_r3_a_1x_1"}]}
    assert "paid records exist with free_bar.result 'fail'" in r3.paid_problem(lab.ctx, data)


def test_paid_order_and_repeat(barred_pass, capsys):
    lab = barred_pass
    assert lab.run("paid", "b", "1") == 2 and "order: the paid order is" in capsys.readouterr().err
    lab.sim.paid["role_changes"] = 1
    assert lab.run("paid") == 3 and "role_change: biz.seed on raas_r3_a_1x_1" in capsys.readouterr().err
    assert not [c for c in lab.children.calls if c[0][4] == "eval.run"]
    lab.sim.paid["role_changes"] = 0
    write_env(lab.wt["a"] / ".env", OTHER_SECRET, "a")
    assert lab.run("paid") == 3 and "secret_mismatch" in capsys.readouterr().err
    write_env(lab.wt["a"] / ".env", SECRET, "a")
    lab.sim.paid["runs"]["r3-b-1x-1"] = {"judge_errors": 1}
    lab.sim.paid["runs"]["r3-a-1x-3"] = {"complete": False}
    lab.sim.paid["runs"]["r3-a-1x-3-r2"] = {"judge_errors": 2}
    outs = []
    for _ in range(6):
        capsys.readouterr()
        assert lab.run("paid") == 0
        outs.append(json.loads(capsys.readouterr().out.strip().splitlines()[-1]))
    assert [(o["run_id"], o["counted"], o["next"]) for o in outs] == [
        ("r3-a-1x-1", True, "next"), ("r3-b-1x-1", False, "repeat"), ("r3-b-1x-1-r2", True, "next"),
        ("r3-b-1x-2", True, "next"), ("r3-a-1x-2", True, "next"), ("r3-a-1x-3", False, "repeat")]
    assert lab.run("paid") == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["next"] == "m1_failed"
    assert lab.run("paid") == 2 and "m1_failed: r3-a-1x-3-r2 was not complete" in capsys.readouterr().err
    paid = lab.evidence["paid"]
    assert [s["database"] for s in paid["seeding"]] == [
        "raas_r3_a_1x_1", "raas_r3_a_1x_1", "raas_r3_a_1x_1", "raas_r3_b_1x_1", "raas_r3_b_1x_2", "raas_r3_a_1x_2",
        "raas_r3_a_1x_3"]
    assert [s["secret_match"] for s in paid["seeding"]][:3] == [True, False, True]
    assert paid["seeding"][0]["role_stats"]["roles_created"] == 1 and paid["seeding"][0]["login_probe"] is None
    assert paid["seeding"][-1]["login_probe"] == {"role": "u_u001", "ok": True}
    runs = {r["run_id"]: r for r in paid["runs"]}
    assert runs["r3-b-1x-1-r2"]["agent"]["from_run"] == "r3-b-1x-1" and "agent" not in runs["r3-b-1x-1-r2"]["ledger"]
    assert runs["r3-b-1x-1"]["agent"]["n_controls"] == 10 and runs["r3-b-1x-1"]["judge_errors"] == 1
    mods = [c[0][4] for c in lab.children.calls if c[0][4] in ("eval.run", "agent.live_eval")]
    assert mods.count("eval.run") == 7 and mods.count("agent.live_eval") == 5
    for cmd, env, cwd in lab.children.calls:
        if cmd[4] in ("eval.run", "agent.live_eval", "biz.seed"):
            assert cwd == lab.wt[r3.name_arm(dbname(env))] and "RAAS_EMBEDDING_MODEL" not in env
            assert "RAAS_TOKEN_SECRET" not in env
        if cmd[4] == "eval.run":
            assert cmd[5:13] == ["--model", "real", "--judge", "real", "--max-usd", "1.5", "--database", dbname(env)]
    assert lab.run("leak") == 2 and "after B's three counted runs" in capsys.readouterr().err
    assert lab.run("verify") == 0


def test_paid_skips_when_all_counted(paid_lab):
    lab = paid_lab
    runs = lab.evidence["paid"]["runs"]
    assert [(r["arm"], r["build"]) for r in runs] == [tuple(p) for p in r3.PAID_ORDER]
    assert all(r["counted"] and r["prereg_block_sha256"] == lab.evidence["preregistration_sha256"] for r in runs)
    n = len(lab.children.calls)
    assert lab.run("paid") == 0 and "all six paid runs are counted" in lab.out.getvalue()
    assert lab.run("paid", "a", "2") == 0 and "already has a counted run" in lab.out.getvalue()
    assert len(lab.children.calls) == n


def test_spend_spans(paid_lab, capsys):
    lab = paid_lab
    data = lab.evidence
    raw = ledger(lab)
    spans = r3.all_paid_spans(data)
    assert len(spans) == 13 and spans[-1][0] == "paid.leak_full.ledger.leak"
    for where, span in spans:
        assert r3.on_line_boundary(raw, span["start"]) and r3.on_line_boundary(raw, span["end"])
        assert r3.ledger_span(raw, span["start"], span["end"]) == span
    for r in data["paid"]["runs"]:
        assert r["usd"] == r["ledger"]["eval"]["usd"] == r["summary_usd"] == 0.675
        assert r["ledger"]["eval"]["lines"] == 180 and r["ledger"]["agent"]["usd"] == 0.3
        seg = json.loads((lab.wt_parent / r["run_dir"] / "ledger.json").read_text())["segments"][0]
        assert (seg["offset"], seg["end_offset"]) == (r["ledger"]["eval"]["start"], r["ledger"]["eval"]["end"])
    foreign = b'{"purpose": "answer", "usd": 0.25, "source": "another lane"}\n'
    with open(lab.root / r3.LEDGER, "ab") as fh:
        fh.write(foreign)
    sp = r3.spend_record(data, ledger(lab))
    assert sp["total_usd"] == pytest.approx(6 * 0.975, abs=1e-8)
    assert sp["foreign"]["usd"] == 0.25 and len(sp["foreign"]["spans"]) == 1
    assert sp["ledger_at_report"]["usd_since_prereg"] == pytest.approx(6 * 0.975 + 0.25, abs=1e-8)
    assert sp["per_run"]["r3-b-1x-3"] == {"eval": 0.675, "agent": 0.3}
    assert sp["planned_usd"] == 5.94 and sp["worst_case_usd"] == 15.0
    assert lab.run("verify") == 0
    def shift_agent(d: dict) -> None:
        d["paid"]["runs"][2]["ledger"]["agent"]["start"] += 3

    for mutate, want in (
            (lambda d: d["paid"]["runs"][2]["ledger"]["eval"].__setitem__("usd", 0.675 + 2e-8), "recomputes to"),
            (shift_agent, "line boundaries"),
            (lambda d: d["paid"]["runs"][3].__setitem__("usd", 0.7), "is not its eval span's"),
            (lambda d: d["paid"]["runs"][3].__setitem__("summary_usd", 0.7), "!= summary.json usd")):
        bad = copy.deepcopy(data)
        mutate(bad)
        lab.save(bad)
        assert lab.run("verify") == 1 and want in capsys.readouterr().out, want
    lab.save(data)
    assert lab.run("verify") == 0


def test_paid_m_and_d_clauses(paid_lab):
    lab = paid_lab
    data = lab.evidence
    gate_yaml = lab.root / r3.GATE_YAML_REL
    pr = r3.paid_report(data, gate_yaml)
    assert pr["result"] == "pass" and pr["failing"] == []
    assert all(pr["must_hold"][k]["pass"] for k in ("M1", "M2", "M3", "M4"))
    d1 = pr["must_not_drop"]["D1"]
    assert d1["A"] == [0.79, 0.8, 0.81] and d1["spread_A"] == pytest.approx(0.02) and d1["n"] == 90
    assert d1["tolerance"] == pytest.approx(2 / 90, abs=1e-6) and d1["rule"] == "max(spread_A, 2/n)"
    d3 = pr["must_not_drop"]["D3"]
    assert d3["n"] == 85 and d3["tolerance"] == pytest.approx(0.02) and d3["rule"] == "max(spread_A, 1/n)"
    gp = pr["gate_preview_paid"]
    assert gp["report_only"] is True and gp["any_fail"] is False
    assert {r["name"] for r in gp["rules"]} >= {"judge_correct", "false_refusal_rate", "agent_controls_answered"}
    assert all(h["pass"] for v in gp["agent_must_holds"].values() for h in v)
    a = [r for r in data["paid"]["runs"] if r["arm"] == "a"]
    b = [r for r in data["paid"]["runs"] if r["arm"] == "b"]
    for r in b:
        r["metrics"]["judge_correct"]["overall"] -= 0.04
    md = r3.must_not_drop(a, b)
    assert md["D1"]["mean_B"] == pytest.approx(0.78) and md["D1"]["pass"] is True
    for r in b:
        r["metrics"]["judge_correct"]["overall"] -= 0.01
    assert r3.must_not_drop(a, b)["D1"]["pass"] is False
    for mutate, key in ((lambda d: d["paid"]["runs"][1].__setitem__("judge_errors", 1), "M1"),
                        (lambda d: d["paid"]["runs"][4]["permission_denied"].__setitem__("refused", 7), "M2"),
                        (lambda d: d["paid"]["leak_full"].__setitem__("leaks", 1), "M3"),
                        (lambda d: d["free_bar"]["clauses"]["F5"].__setitem__("pass", False), "M4")):
        bad = copy.deepcopy(data)
        mutate(bad)
        got = r3.paid_report(bad, gate_yaml)
        assert got["must_hold"][key]["pass"] is False and got["result"] == "fail" and key in got["failing"]
    bad = copy.deepcopy(data)
    bad["paid"]["runs"] = bad["paid"]["runs"][:5]
    got = r3.paid_report(bad, gate_yaml)
    assert got["must_hold"]["M1"]["pass"] is False and got["must_not_drop"]["D1"]["reason"]


def test_paid_paraphrase_fails_per_arm(paid_lab):
    lab = paid_lab
    data = lab.evidence
    n_para = sum(1 for q in lab.sim.questions if q.get("hard_kind") == "paraphrase")
    for r in data["paid"]["runs"]:
        assert r["paraphrase"]["n_rows"] == n_para
        assert len(r["paraphrase"]["fails"]) == Sim.PARA_FAILS[r["arm"]]
    pr = r3.paid_report(data, lab.root / r3.GATE_YAML_REL)
    assert pr["paraphrase"]["A"]["fails"] == 15 and pr["paraphrase"]["B"]["fails"] == 6
    assert pr["paraphrase"]["A"]["rows"] == 3 * n_para and pr["paraphrase"]["B"]["n_runs"] == 3
    assert pr["paraphrase"]["B"]["per_run"] == {"r3-b-1x-1": 2, "r3-b-1x-2": 2, "r3-b-1x-3": 2}
    assert pr["paraphrase"]["A"]["rule"] == r3.PARAPHRASE_RULE
    assert pr["summed"]["A"]["correct"] == 3 * (90 - 5) and pr["summed"]["B"]["unfaithful"] == 0


def test_leak_full_on_b_1x_1(paid_lab, capsys):
    lab = paid_lab
    leak = lab.evidence["paid"]["leak_full"]
    call = lab.sim.paid["leak_call"]
    assert call == {"cwd": "r3-b", "database": "raas_r3_b_1x_1", "full": True, "token": 64}
    assert (leak["database"], leak["worktree"], leak["mode"], leak["leaks"]) == ("raas_r3_b_1x_1", "r3-b", "full", 0)
    assert leak["path"].endswith("r3-b/runs/leak-full.json") and not leak["path"].startswith("/")
    assert leak["ledger"]["leak"]["lines"] == 0 and leak["exit_code"] == 0
    cmd, env, cwd = next(c for c in lab.children.calls if c[0][4] == "eval.leak_sweep")
    assert cmd[5:] == ["--full", "--source-dir", "source"] and cwd == lab.wt["b"]
    token = env["RAAS_TOKEN_SECRET"]
    assert token not in lab.ctx.evidence_path.read_text() and token not in lab.out.getvalue()
    assert token not in capsys.readouterr().out
    assert all("RAAS_TOKEN_SECRET" not in e for c, e, _ in lab.children.calls if c[4] != "eval.leak_sweep")
    assert lab.run("leak") == 0 and "already recorded; skipped" in lab.out.getvalue()


# --- T21: report and release-gate --------------------------------------------------------------------------------
@pytest.fixture
def reported(stages, monkeypatch) -> Lab:
    return stages.get("plain", "reported", monkeypatch)


@pytest.fixture
def reported_pass(stages, monkeypatch) -> Lab:
    return stages.get("pass", "reported", monkeypatch)


def test_paraphrase_failures_paid_and_not(reported, reported_pass):
    pf = reported.evidence["paraphrase_failures"]
    assert pf["then"]["value"] == 44 and pf["then"]["label"] == "3 baseline runs before the second hop"
    assert pf["then"]["source"] == "docs/evidence/failure-breakdown.json .recommendation.paraphrase_split.failures"
    assert pf["then"]["outside_top40"] == 38
    assert pf["today_baseline"]["value"] == sum(BASELINE_FAILS)
    assert pf["today_baseline"]["label"] == "committed baseline, CI, 3 runs"
    assert pf["today"] == {"value": sum(BASELINE_FAILS), "label": "committed baseline, CI, 3 runs",
                           "from": "today_baseline"}
    assert pf["a"] is None and pf["b"] is None and pf["b_reason"] == "paid stage not run (free bar fail)"
    br = pf["b_retrieval"]
    assert br["label"] == "retrieval, not judge" and br["of"] == 20
    for scale in r3.SCALES:
        values = r3.recall_col(reported.evidence, "b", scale, "Q")
        assert br[scale] == {"values": values, "med": r3.median(values)}
    pf = reported_pass.evidence["paraphrase_failures"]
    assert (pf["a"]["value"], pf["b"]["value"]) == (15, 6)
    assert pf["a"]["label"] == "arm A's 3 counted paid runs" and pf["b"]["rule"] == r3.PARAPHRASE_RULE
    assert pf["today"] == {"value": 15, "label": "arm A's 3 counted paid runs", "from": "a"}
    assert pf["today_baseline"]["value"] == sum(BASELINE_FAILS) and "b_retrieval" not in pf
    # F6 the only failing clause: the paid stage does not run either, so B's figure is retrieval-level
    data = copy.deepcopy(reported.evidence)
    data["free_bar"]["failing"] = ["F6 ci_fit"]
    then, base = data["paraphrase_failures"]["then"], data["paraphrase_failures"]["today_baseline"]
    pf = r3.paraphrase_failures(reported.ctx, data, then, base)
    assert pf["b"] is None and pf["b_retrieval"]["label"] == "retrieval, not judge"
    assert r3.decide(data)[1]["follow_ups"] == [r3.F6_FOLLOW_UPS]


def test_today_baseline_from_artifact(barred, capsys):
    lab = barred
    base = lab.root / r3.BASELINE_RESULTS_REL
    tb = r3.today_baseline(lab.ctx)
    assert tb["value"] == sum(BASELINE_FAILS) and sorted(tb["runs"]) == ["eval-baseline-1", "eval-baseline-2",
                                                                       "eval-baseline-3"]
    n_para = sum(1 for q in lab.sim.questions if q.get("hard_kind") == "paraphrase")
    assert [r["fails"] for r in tb["runs"].values()] == list(BASELINE_FAILS)
    assert all(r["rows"] == n_para for r in tb["runs"].values())
    assert tb["runs"]["eval-baseline-1"]["path"] == "runs/r3/baseline-results/eval-baseline-1/results.jsonl"
    assert "48450161709" in tb["source"] and tb["rule"] == r3.PARAPHRASE_RULE
    nested = base / "baseline-results-48450161709"
    nested.mkdir()
    shutil.move(base / "eval-baseline-3", nested / "eval-baseline-3")
    assert r3.today_baseline(lab.ctx)["value"] == sum(BASELINE_FAILS)
    shutil.rmtree(nested)
    runs = run_cmds(lab)
    assert lab.run("report") == 2
    assert "baseline_results: runs/r3/baseline-results holds 2 eval run dirs, not 3" in capsys.readouterr().err
    assert run_cmds(lab) == runs and "complete" not in lab.evidence


def test_report_manifest_differences(barred, reported_pass, capsys):
    assert reported_pass.evidence["readonly_manifest_at_report"]["differences"] == []
    lab = barred
    (lab.brain / "raas/runs/10x-marker.json").write_text('{"source_sha": "y"}\n')
    assert lab.run("report") == 3
    assert "readonly_manifest: 1 difference(s) at report" in capsys.readouterr().err
    data = lab.evidence
    diffs = data["readonly_manifest_at_report"]["differences"]
    assert len(diffs) == 1 and "raas/runs/10x-marker.json" in diffs[0] and data["complete"] is True


def test_report_decision_reason(reported, reported_pass):
    data = reported.evidence
    fb = data["free_bar"]
    assert data["result"] == "fail" and data["paid_bar"] == {"result": None,
                                                              "skipped": "paid stage not run (free bar fail)"}
    assert data["decision"]["shipped"] is False
    want = f"doesn't ship as is: free bar fail (failing: {', '.join(fb['failing'])})"
    assert data["decision"]["reason"].startswith(want)
    block = data["preregistration"]
    assert json.dumps(data["disclosures"]) == json.dumps(block["disclosures"]) and data["deviations"] == []
    assert data["complete"] is True and data["arms_at_report"]["A"] == {"head": reported.h, "clean": True}
    assert data["databases_at_report"] == sorted(r3.BUILD_ORDER)
    assert data["cost"]["A"]["answer"]["label"] == "not measured in round 3, today's main"
    text = data["answer"]["text"]
    assert r3.WHY_EMBEDDER in text and all(s in text for s in block["disclosures"].values())
    assert "B not measured: paid stage not run (free bar fail)" in text and "(retrieval, not judge)" in text
    assert reported.run("verify") == 0
    data = reported_pass.evidence
    assert data["result"] == "pass" and data["paid_bar"]["result"] == "pass"
    assert data["decision"] == {"shipped": False, "outcome": "pending", "follow_ups": [],
                                "reason": "passed the bar; ships only if the ship PR's gate passes"}
    probe_cost = r3.cost_record(reported_pass.ctx, {**data, "paid": {}})
    for k in ("A", "B"):
        assert data["cost"][k]["query_embedding"] == probe_cost[k]["query_embedding"]
        assert data["cost"][k]["answer"]["label"] == "measured in round 3"
        assert data["cost"][k]["answer"]["usd_per_1000"] == pytest.approx(4.0)
    assert data["answer"]["figures"]["paraphrase"]["b"] == 6 and data["spend"]["total_usd"] == pytest.approx(5.85)
    assert reported_pass.run("verify") == 0
    und = copy.deepcopy(reported.evidence)
    und["free_bar"].update(result="undecided", failing=[])
    und["free_bar"]["clauses"]["F4"]["value"]["unconfirmed_pairs"] = [2]
    assert r3.decide(und) == ("undecided", {"shipped": False, "outcome": "doesn't ship as is", "follow_ups": [],
                                            "reason": "undecided: 10x pair window(s) [2] stayed unconfirmed (F4)"})


GATE_RUNS = {"ship": 601, "push": 602, "baseline": 603, "rebaseline": 604}


def gh_run(lab: Lab, run_id: int, *, conclusion: str = "success", failed_step: str | None = None,
           timed_out: bool = False, log: str = "", workflow: str = "ci") -> None:
    steps = [{"name": "uv sync", "conclusion": "success"}]
    if failed_step:
        steps.append({"name": failed_step, "conclusion": "failure"})
    job = {"name": "gate", "conclusion": "timed_out" if timed_out else conclusion, "steps": steps,
           "startedAt": "2026-12-12T01:00:00Z", "completedAt": "2026-12-12T01:20:00Z"}
    run = {"jobs": [job], "conclusion": conclusion, "status": "completed", "headBranch": r3.SHIP_BRANCH,
           "headSha": "f" * 40, "event": "push", "url": f"https://github.com/lstod/raas/actions/runs/{run_id}",
           "workflowName": workflow, "databaseId": run_id}
    lab.gh.extra[("run", "view", str(run_id))] = lambda args: log if "--log-failed" in args else json.dumps(run)


def gh_pr(lab: Lab, number: int, branch: str = r3.SHIP_BRANCH, state: str = "MERGED") -> None:
    lab.gh.extra[("pr", "view", str(number))] = json.dumps({
        "number": number, "state": state, "headRefName": branch, "mergedAt": "2026-12-12T02:00:00Z",
        "mergeCommit": {"oid": "e" * 40}, "url": f"https://github.com/lstod/raas/pull/{number}"})


def gh_gate_artifact(lab: Lab, run_id: int, valid: bool) -> None:
    def download(args):
        out = Path(args[args.index("-D") + 1]) / "gate-results"
        out.mkdir(parents=True)
        (out / f"gate-{run_id}.json").write_text(json.dumps({"new_baseline_valid": valid}))
        return ""

    lab.gh.extra[("run", "download", str(run_id))] = download


def gate(lab: Lab, step: str, *more) -> int:
    return lab.run("release-gate", step, *map(str, more))


def test_release_gate_records(reported, reported_pass, capsys):
    assert gate(reported, "ship", "--run", 601, "--pr", 7) == 2
    assert "applies only after result pass (result fail)" in capsys.readouterr().err
    lab = reported_pass
    lab.driver.git("branch", r3.SHIP_BRANCH, lab.s)
    assert gate(lab, "fingerprints") == 0
    fp = lab.evidence["release_gate"]["fingerprints"]
    assert fp["base"]["sha"] == lab.base and fp["head"]["sha"] == lab.s and fp["head"]["ref"] == r3.SHIP_BRANCH
    assert fp["moved"] == {"config_hash": True, "code_fingerprint": True, "corpus_fingerprint": False}
    assert fp["as_expected"] is True
    for name, run in GATE_RUNS.items():
        gh_run(lab, run, workflow="baseline.yml" if name == "baseline" else "ci")
    gh_pr(lab, 7)
    gh_pr(lab, 8, branch="r3-rebaseline")
    gh_gate_artifact(lab, GATE_RUNS["rebaseline"], True)
    lab.gh.extra[("api", r3.PROTECTION_API)] = json.dumps({"required_status_checks": {"contexts": ["gate"]}})
    assert gate(lab, "ship", "--run", GATE_RUNS["ship"], "--pr", 7) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["outcome"] == "pending"
    assert gate(lab, "protection") == 0
    for name in ("push", "baseline"):
        assert gate(lab, name, "--run", GATE_RUNS[name]) == 0
    assert lab.evidence["release_gate"]["outcome"] == "pending"
    assert gate(lab, "rebaseline", "--run", GATE_RUNS["rebaseline"], "--pr", 8) == 0
    rg = lab.evidence["release_gate"]
    assert rg["ship"]["merged"] is True and rg["ship"]["pr_url"] == "https://github.com/lstod/raas/pull/7"
    assert rg["ship"]["green"] is True and rg["ship"]["job_seconds"] == [1200.0] and rg["ship"]["q7"] is None
    assert rg["baseline"]["workflow"] == "baseline.yml" and rg["rebaseline"]["new_baseline_valid"] is True
    assert rg["protection"] == {**rg["protection"], "changed": False, "violation": False,
                                "corpus_fingerprint_moved": False}
    assert rg["protection"]["read_back"]["required_status_checks"]["contexts"] == ["gate"]
    assert rg["outcome"] == "shipped" and "q7" not in rg
    data = lab.evidence
    assert data["result"] == "pass" and data["decision"]["shipped"] is True
    assert data["decision"]["reason"] == r3.DECISION_SHIPPED
    assert gate(lab, "ci-costs", "--run-ids", 601, 602) == 0
    assert lab.evidence["spend_ci"]["usd"] == 1.38 and lab.evidence["spend_ci"]["runs"] == [601, 602]
    assert lab.run("verify") == 0
    assert gate(lab, "protection", "--changed") == 0 and lab.evidence["release_gate"]["protection"]["violation"]
    assert lab.evidence["release_gate"]["outcome"] == "failed"
    assert lab.evidence["decision"]["reason"] == "passed the bar, failed the release gate"


def test_q7_real_run_rule_steps_and_timeout():
    def run(steps=(), conclusion="failure"):
        return {"jobs": [{"name": "gate", "conclusion": conclusion,
                          "steps": [{"name": s, "conclusion": c} for s, c in steps]}]}

    assert r3.Q7_STEPS == ("restore embedding caches", "app.db migrate", "embedding_cache import", "indexer.run",
                           "embedding_cache export", "save embedding caches")
    for step in r3.Q7_STEPS:
        assert r3.q7_match(run([("uv sync", "success"), (step, "failure")]), "") == {"kind": "step", "step": step}
    assert r3.q7_match(run([("pytest", "failure")]), "") is None
    assert r3.q7_match(run([("pytest", "failure"), ("indexer.run", "failure")]), "") is None
    assert r3.q7_match(run(conclusion="timed_out"), "") == {"kind": "timeout", "jobs": ["gate"],
                                                           "evidence_line": None}
    line = "##[error]The job running on runner r-1 has exceeded the maximum execution time of 30 minutes."
    got = r3.q7_match(run([("pytest", "cancelled")]), f"x\n{line}\n")
    assert got == {"kind": "timeout", "jobs": [], "evidence_line": line}


@pytest.mark.parametrize("step, kw, revert", [
    ("ship", {"failed_step": "embedding_cache import"}, False),
    ("push", {"timed_out": True}, True),
    ("baseline", {"failed_step": "pytest", "log": "##[error]The operation has timed out."}, True),
])
def test_q7_real_run_rule_decision(reported_pass, step, kw, revert):
    lab = reported_pass
    gh_run(lab, GATE_RUNS[step], conclusion="failure", **kw)
    gh_pr(lab, 7, state="OPEN")
    args = ("--run", GATE_RUNS[step]) + (("--pr", 7) if step == "ship" else ())
    assert gate(lab, step, *args) == 0
    data = lab.evidence
    q7 = data["release_gate"]["q7"]
    assert q7["f6"] == "failed in practice" and q7["sentence"] == r3.Q7_RULE and q7["revert_needed"] is revert
    assert q7["follow_up"] == "a CI embedding cache" and q7["on"] == step and q7["run"] == GATE_RUNS[step]
    assert q7["match"] == r3.q7_match(json.loads(lab.gh(["run", "view", str(GATE_RUNS[step])])),
                                      kw.get("log", ""))
    assert data["release_gate"]["outcome"] == "q7" and data["decision"]["shipped"] is False
    assert data["decision"]["outcome"] == "doesn't ship as is" and r3.Q7_RULE in data["decision"]["reason"]
    assert data["decision"]["follow_ups"] == ["a CI embedding cache"]
    assert "doesn't ship as is" in data["answer"]["text"] and lab.run("verify") == 0


def test_q7_other_failure_is_release_failure(reported_pass):
    lab = reported_pass
    gh_run(lab, GATE_RUNS["ship"], conclusion="failure", failed_step="pytest")
    gh_pr(lab, 7, state="CLOSED")
    assert gate(lab, "ship", "--run", GATE_RUNS["ship"], "--pr", 7) == 0
    rg = lab.evidence["release_gate"]
    assert "q7" not in rg and rg["ship"]["failed_steps"] == ["pytest"] and rg["outcome"] == "failed"
    assert lab.evidence["decision"]["reason"] == "passed the bar, failed the release gate"


# --- AC-22: release-gate ac22 -------------------------------------------------------------------------------------
EVIDENCE_PR = {"scripts/r3_ab.py": "# harness v2\n", "docs/evidence/embedder-ab.json": "{}\n",
               "README.md": "row\n", "tests/test_readme.py": "# readme test\n"}


class MainHistory:
    """Commits on the lab's `main` after the base, pushed to origin, with the `gh` replies for their PRs."""

    def __init__(self, lab: Lab):
        self.lab, self.n = lab, 100

    def pr(self, branch: str, files: dict[str, str], gate_ok: bool = True) -> str:
        m, self.n = self.lab.main, self.n + 1
        m.git("checkout", "-q", "-b", branch, "main")
        m.commit(f"{branch} work", files)
        m.git("checkout", "-q", "main")
        m.git("merge", "--no-ff", "-q", "-m", f"Merge pull request #{self.n} from lstod/{branch}", branch)
        sha = m.head()
        self.lab.gh.extra[("api", f"repos/{r3.GH_REPO}/commits/{sha}/pulls")] = json.dumps(
            [{"number": self.n, "merge_commit_sha": sha, "head": {"ref": branch}}])
        self.lab.gh.extra[("pr", "view", str(self.n))] = json.dumps({
            "files": [{"path": p} for p in files], "headRefName": branch,
            "statusCheckRollup": [{"name": "gate", "conclusion": "SUCCESS" if gate_ok else "FAILURE"}]})
        return sha

    def commit(self, files: dict[str, str]) -> str:
        return self.lab.main.commit("direct commit on main", files)

    def push(self) -> None:
        self.lab.main.git("push", "-q", "-f", "origin", "main")


def ac22(lab: Lab, capsys) -> tuple[int, dict]:
    code = gate(lab, "ac22")
    capsys.readouterr()
    return code, lab.evidence["release_gate"]["ac22"]


def test_ac22_o_empty(reported, capsys):
    lab = reported
    h = MainHistory(lab)
    h.pr("r3-embedder-evidence", EVIDENCE_PR)
    h.push()
    code, rec = ac22(lab, capsys)
    assert code == 0 and rec["outcome"] == "ok" and rec["O"] == [] and rec["overlap"] == []
    assert rec["R"] == sorted(EVIDENCE_PR) and rec["diff"] == sorted(EVIDENCE_PR) and rec["outside"] == []
    assert rec["r3_gates_passed"] is True and rec["base"] == lab.base
    assert rec["r3_prs"][0]["branch"] == "r3-embedder-evidence" and rec["r3_prs"][0]["gate"] == "SUCCESS"
    h.pr("r3-extra", {"app/embed.py": "# changed\n"})
    h.push()
    code, rec = ac22(lab, capsys)
    assert code == 1 and rec["outcome"] == "outside" and rec["outside"] == ["app/embed.py"] and rec["O"] == []
    assert lab.evidence["decision"]["shipped"] is False


def test_ac22_o_nonempty(reported, capsys):
    lab = reported
    h = MainHistory(lab)
    h.pr("s5-keyword", {"app/retrieval.py": "# s5\n", "tests/test_s5.py": "# s5\n"})
    h.commit({"docs/notes.md": "notes\n"})
    h.pr("r3-embedder-evidence", EVIDENCE_PR)
    h.push()
    code, rec = ac22(lab, capsys)
    assert code == 0 and rec["O"] == ["app/retrieval.py", "docs/notes.md", "tests/test_s5.py"]
    assert rec["diff_minus_O"] == sorted(EVIDENCE_PR) and rec["overlap"] == []
    assert [o["branch"] for o in rec["other_commits"]] == ["s5-keyword", None]
    h.pr("r3-revert", {"app/db.py": "# not restored\n"}, gate_ok=False)
    h.push()
    code, rec = ac22(lab, capsys)
    assert code == 1 and rec["outside"] == ["app/db.py"] and "app/retrieval.py" not in rec["diff_minus_O"]
    assert rec["r3_gates_passed"] is False


def test_ac22_overlap_exits_3(reported, capsys):
    lab = reported
    h = MainHistory(lab)
    h.commit({"README.md": "another lane's row\n"})
    h.pr("r3-embedder-evidence", EVIDENCE_PR)
    h.push()
    assert gate(lab, "ac22") == 3
    out = capsys.readouterr()
    assert "ac22: O and the round-3 PR files share ['README.md']" in out.err
    printed = json.loads(out.out.strip().splitlines()[-1])
    assert printed["overlap"] == ["README.md"] and printed["outcome"] == "overlap"
    rec = lab.evidence["release_gate"]["ac22"]
    assert rec["outcome"] == "overlap" and rec["exit"] == 3


# --- T22: handoff -------------------------------------------------------------------------------------------------
def handoff_path(lab: Lab) -> Path:
    return lab.tmp / "mj-followup" / "results" / "raas-r3.md"


def test_handoff_refused_before_report(barred, capsys):
    assert barred.run("report", "--handoff", handoff_path(barred)) == 2
    assert "order: handoff comes after report" in capsys.readouterr().err
    assert not handoff_path(barred).exists()


def test_handoff_written_and_checked(reported, reported_pass, capsys):
    for lab in (reported, reported_pass):
        path = handoff_path(lab)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# raas round 3\n\nIntro written by hand.\n")
        assert lab.run("report", "--handoff", path) == 0
        text = path.read_text()
        assert text.startswith("# raas round 3\n\nIntro written by hand.\n") and text.count(r3.HANDOFF_START) == 1
        for title in r3.HANDOFF_ITEMS.values():
            assert f"### {title}" in text
        data = lab.evidence
        assert data["preregistration_sha256"] in text and r3.TAG in text
        assert "| F1 paraphrase |" in text and "12 of 14 paraphrase failures" in text
        for s in data["disclosures"].values():
            assert s in text
        assert lab.run("report", "--check-handoff", path) == 0
        assert "report --check-handoff: ok (7 items" in capsys.readouterr().out
        path.write_text(path.read_text() + "\nNotes after the block.\n")
        assert lab.run("report", "--handoff", path) == 0
        assert path.read_text().count(r3.HANDOFF_START) == 1 and path.read_text().endswith("Notes after the block.\n")
        assert lab.run("report", "--check-handoff", path) == 0
    text = handoff_path(reported).read_text()
    assert "- B: not measured, paid stage not run (free bar fail)." in text and "retrieval, not judge" in text
    assert "- Paid bar: not run (paid stage not run (free bar fail))." in text
    text = handoff_path(reported_pass).read_text()
    assert "- B: 6 (arm B's 3 counted paid runs)." in text and "| D1 |" in text and "| M3 |" in text


def test_check_handoff_missing_item(reported, capsys):
    lab = reported
    path = handoff_path(lab)
    assert lab.run("report", "--check-handoff", path) == 1 and "does not exist" in capsys.readouterr().out
    path.parent.mkdir(parents=True)
    path.write_text("no block\n")
    assert lab.run("report", "--check-handoff", path) == 1 and "no figures block" in capsys.readouterr().out
    assert lab.run("report", "--handoff", path) == 0
    text = path.read_text()
    start = text.index("### Spend")
    path.write_text(text[:start] + text[text.index(r3.HANDOFF_END):])
    assert lab.run("report", "--check-handoff", path) == 1
    assert "report --check-handoff: FAIL missing item: Spend" in capsys.readouterr().out


def test_check_handoff_wrong_figure(reported_pass, capsys):
    lab = reported_pass
    path = handoff_path(lab)
    assert lab.run("report", "--handoff", path) == 0
    good = path.read_text()
    row = next(ln for ln in good.splitlines() if ln.startswith("| recall@8 1x |"))
    a = row.split("|")[2].strip()
    path.write_text(good.replace(row, row.replace(f"| {a} |", f"| {a}1 |", 1)))
    assert lab.run("report", "--check-handoff", path) == 1
    out = capsys.readouterr().out
    assert "Recall, latency and cost, A against B: line" in out and "differs from the evidence's" in out
    path.write_text(good.replace("- Then: 44 (", "- Then: 45 ("))
    assert lab.run("report", "--check-handoff", path) == 1 and "Paraphrase failures: line 1" in capsys.readouterr().out
    path.write_text(good.replace(r3.HANDOFF_END, "- an extra line\n" + r3.HANDOFF_END))
    assert lab.run("report", "--check-handoff", path) == 1
    path.write_text(good)
    assert lab.run("report", "--check-handoff", path) == 0


# --- T23: end-to-end dry run on fixtures -------------------------------------------------------------------------
SPEC_ORDER = ["integrity", "embed-rate", "build", "exact", "calibrate", "latency", "embed-probe", "cost", "bar",
              "paid", "leak", "report", "release-gate"]


def collapse(cmds: list[str]) -> list[str]:
    return [c for i, c in enumerate(cmds) if i == 0 or cmds[i - 1] != c]


def test_e2e_full_lifecycle(barred, barred_pass, monkeypatch, capsys):
    # fail path: the bar fails, paid and leak refuse before any child or ledger write, report, handoff, ac22
    lab = barred
    before = ledger(lab)
    assert lab.run("paid") == 2 and lab.run("leak") == 2 and ledger(lab) == before
    assert "free_bar_not_pass" in capsys.readouterr().err
    assert lab.run("report") == 0 and lab.evidence["result"] == "fail"
    assert lab.run("report", "--handoff", handoff_path(lab)) == 0
    assert lab.run("report", "--check-handoff", handoff_path(lab)) == 0
    h = MainHistory(lab)
    h.pr("r3-embedder-evidence", EVIDENCE_PR)
    h.push()
    assert gate(lab, "ac22") == 0 and lab.run("verify") == 0
    assert collapse(run_cmds(lab)) == [c for c in SPEC_ORDER if c not in ("paid", "leak")]
    builds = [r["args"].get("name") or r["args"] for r in lab.evidence["runs"] if r["cmd"] == "build"]
    assert len(builds) == 12
    # pass path through every subcommand, with one exit-3 stop (a role change at seeding) on the way
    lab = barred_pass
    assert lab.run("bar", "--check") == 0
    lab.sim.paid["role_changes"] = 2
    assert lab.run("paid") == 3 and "role_change" in capsys.readouterr().err
    lab.sim.paid["role_changes"] = 0
    for _ in r3.PAID_ORDER:
        assert lab.run("paid") == 0
    assert lab.run("leak") == 0 and lab.run("report") == 0
    data = lab.evidence
    assert data["result"] == "pass" and data["paid_bar"]["result"] == "pass" and data["decision"]["shipped"] is False
    assert lab.run("report", "--handoff", handoff_path(lab)) == 0
    assert lab.run("report", "--check-handoff", handoff_path(lab)) == 0
    lab.driver.git("branch", r3.SHIP_BRANCH, lab.s)
    for name, run in GATE_RUNS.items():
        gh_run(lab, run)
    gh_pr(lab, 7)
    gh_pr(lab, 8, branch="r3-rebaseline")
    gh_gate_artifact(lab, GATE_RUNS["rebaseline"], True)
    lab.gh.extra[("api", r3.PROTECTION_API)] = json.dumps({"required_status_checks": {"contexts": ["gate"]}})
    assert gate(lab, "fingerprints") == 0 and gate(lab, "ship", "--run", 601, "--pr", 7) == 0
    assert gate(lab, "protection") == 0 and gate(lab, "push", "--run", 602) == 0
    assert gate(lab, "baseline", "--run", 603) == 0 and gate(lab, "rebaseline", "--run", 604, "--pr", 8) == 0
    assert gate(lab, "ci-costs", "--run-ids", 601, 602, 603, 604) == 0
    data = lab.evidence
    assert data["decision"]["shipped"] is True and data["release_gate"]["outcome"] == "shipped"
    assert collapse(run_cmds(lab)) == SPEC_ORDER
    assert lab.run("verify") == 0 and lab.run("bar", "--check") == 0
    assert lab.run("report", "--check-handoff", handoff_path(lab)) == 1
    assert lab.run("report", "--handoff", handoff_path(lab)) == 0
    assert lab.run("report", "--check-handoff", handoff_path(lab)) == 0
    assert "spend_ci" in data and "- CI: USD 2.76 over runs 601, 602, 603, 604" in handoff_path(lab).read_text()
    assert not r3.has_home_path(lab.ctx.evidence_path.read_text())
    assert r3.PLANNED == {}
