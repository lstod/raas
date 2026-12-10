"""The pre-registered S4 ship decision (Q8): arms A (main) and B (S4) built, timed and scored -> docs/evidence/s4-ship.json.

    uv run python -m scripts.s4_ab suite [--worktree DIR] [--record PATH] [-- PYTEST_ARGS...]
    uv run python -m scripts.s4_ab preregister --commit-a H --commit-b S
    uv run python -m scripts.s4_ab build --arm a|b --scale 1x|10x --n 1..3
    uv run python -m scripts.s4_ab latency --scale 1x|10x --n 1..3
    uv run python -m scripts.s4_ab bar
    uv run python -m scripts.s4_ab paid --arm a|b --n 1..3
    uv run python -m scripts.s4_ab leak
    uv run python -m scripts.s4_ab report
    uv run python -m scripts.s4_ab release-gate --pr N --run ID
    uv run python -m scripts.s4_ab verify [--live]
    uv run python -m scripts.s4_ab supersede --pair 10x_1 --ruling ID
    uv run python -m scripts.s4_ab smoke --arm a|b

The driver runs in `raas-wt/q8`. Everything measured runs as a child process in its arm's worktree
(`raas-wt/q8-a` at H, `raas-wt/q8-b` at S): the build recipe, `eval.retrieval`, `biz.seed`, `eval.run`,
`agent.live_eval`, `eval.leak_sweep`, and this module's own child ops `_s3eq`, `_worker` and `_plancheck`
(`_worker` through `WORKER_SHIM`, which runs the arm's own module with this driver's `GENERIC_PLANS_SQL`).
`build`, `latency`, `bar`, `paid`, `leak`, `report`, `release-gate`, `supersede` and `smoke` take the `q8-driver`
lock before loading the evidence and refuse (2, `driver_running`) while a live process holds it.
Every measuring subcommand exits 2 before any database connection unless `q8-prereg` is on origin, holds only
the pre-registration block and its sha256, the working block is identical, HEAD descends from the tag, the two
harness scripts are clean, the arm worktrees sit at the block's commits and both ledger links resolve.

`suite` is the one way any Q8 pytest runs: it refuses while another pytest process runs on the host, refuses
unless the worktree's `RAAS_SQL_SECRET` hashes like the main checkout's, and probes a `u_*` login to `raas`
after the run. Neither the secret nor its hash is ever printed or stored.

Exit codes: 0 done (including `unconfirmed` figures), 1 crash, test failure or failed verify, 2 refused, 3 stop
for a gate-keeper ruling.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app import config, db
from scripts import attrib_10x as attrib
from scripts import loadgate

ROOT = config.ROOT
EVIDENCE_REL = "docs/evidence/s4-ship.json"
SCRIPT_RELS = ("scripts/s4_ab.py", "scripts/loadgate.py")
QUESTIONS_REL = "eval/questions.yaml"
GATE_YAML_REL = "eval/gate.yaml"
BASELINE_REL = "eval/baseline.json"
TAG = "q8-prereg"
BASE_REF = "6d754c9"
CODE_BASE_REF = "f9092eb"
GH_REPO = "lstod/raas"

ARMS = ("a", "b")
ARM_KEY = {"a": "A", "b": "B"}
WORKTREES = {"a": "q8-a", "b": "q8-b"}
SCALES = ("1x", "10x")
NAME_RE = re.compile(r"^raas_q8_(a|b)_(1x|10x)_[1-3]$")
BUILD_ORDER = [f"raas_q8_{s}" for s in (
    "a_1x_1", "b_1x_1", "b_1x_2", "a_1x_2", "a_1x_3", "b_1x_3",
    "a_10x_1", "b_10x_1", "b_10x_2", "a_10x_2", "a_10x_3", "b_10x_3")]
PAIR_ORDER = [("10x", 1), ("10x", 2), ("10x", 3), ("1x", 1), ("1x", 2), ("1x", 3)]
PASS_ORDER = {1: "ABBAABBAAB", 2: "BAABBAABBA", 3: "ABBAABBAAB"}
LEXEME_ROUNDS = 5
PAID_ORDER = [("a", 1), ("b", 1), ("b", 2), ("a", 2), ("a", 3), ("b", 3)]
PROTECTED = ("raas", "raas_10x", "raas_ci", "raas_q2ab", "raas_biz10x", "raas_cost_1x")
PROTECTED_RE = re.compile(r"^raas_q1_")
SOURCES = {"1x": "source", "10x": "runs/source-10x"}
NPZ = {"1x": ".cache/embeddings.npz", "10x": ".cache/embeddings-10x.npz"}
MARKER_REL = "runs/10x-marker.json"
LEDGER = "runs/costs.jsonl"  # raas-wt/q8/runs/costs.jsonl; the arms reach it by symlink
SPAN_USD_TOL = 1e-8
MATCH_USD_TOL = 1e-6
RUNS_REL = "runs/q8"
EXPECTED = {"1x": {"documents": 5366, "chunks": 15881}, "10x": {"documents": 52166, "chunks": 155161}}
RELOPTIONS = {"a": None, "b": ["m=32", "ef_construction=200"]}
MIN_FREE_GB_10X = 4.0
BUILD_MAX_WAIT_S = 3600
CANDIDATES = 40
CI_RUNS = {"ci": 48019077150, "baseline": 48021869912}
CI_LIMITS_S = {"ci": 2400, "baseline": 4500}
CI_MARGIN = 0.9
LOGIN_PROBE_USER = "u001"  # the first user id, sorted, of corpus.directory.build_directory(7)
EXCLUSIVE_PATTERNS = (*loadgate.EXCLUSIVE_PATTERNS, "scripts.attrib_10x", "scripts.second_hop_ab", "indexer.run",
                      "eval.leak_sweep", "eval.run", "agent.live_eval", "biz.seed")
THRESHOLDS = loadgate.Thresholds(own_allowance_query=2.1, attempts=10, exclusive_patterns=EXCLUSIVE_PATTERNS)
OWN_LOAD_REFERENCE = "Q1 calibration 2.06 (attrib-10x.json .calibration)"
TABLE_STAT_FIELDS = ("last_autovacuum", "last_autoanalyze", "autovacuum_count", "autoanalyze_count",
                     "n_mod_since_analyze", "n_live_tup")
AUTOVACUUM_FIELDS = ("autovacuum_count", "autoanalyze_count", "last_autovacuum", "last_autoanalyze")
ROLE_COUNTERS = ("roles_created", "stale_users_disabled", "memberships_granted", "memberships_revoked")
SERVER_SETTINGS = ("server_version", "max_parallel_maintenance_workers", "maintenance_work_mem", "shared_buffers",
                   "work_mem", "effective_cache_size", "random_page_cost", "max_connections", "jit",
                   "plan_cache_mode", "autovacuum", "autovacuum_naptime", "autovacuum_vacuum_scale_factor",
                   "autovacuum_analyze_scale_factor", "autovacuum_vacuum_insert_scale_factor")
EVIDENCE_MAX_BYTES = 5_000_000
HOME_RE = re.compile(r"/Users/|/home/")
DECISION_PENDING = "passed the Q8 bar; ships only if the ship PR's gate passes (release-gate rule)"
DECISION_RELEASE_FAILED = "passed the Q8 bar, failed the release gate"
DECISION_SHIPPED = "passed the Q8 bar and the release gate; the ship PR merged"

DISCLOSURES = {
    "tuning_set": "The 90 eval questions were Q1's tuning set, and S4 was chosen because it passed there.",
    "winners_curse": "Because S4 was picked for passing Q1 on these same questions, its measured gain here is "
                     "expected to be biased upward.",
    "idf_history": "An IDF keyword ranker was reverted on 2026-12-06 after it cost 2 hard-tier questions in hybrid "
                   "mode; it counted document frequency only over the asker's permitted chunks, because corpus-wide "
                   "counts would let ranking order act as an oracle for terms in hidden documents.",
    "s3_alone": "S3 selects keywords by corpus-wide document frequency, like the IDF ranker reverted on 2026-12-06; "
                "S3 alone scored 16 against 17 hard questions at 1x.",
    "global_df": "S4 counts document frequency across all chunks regardless of permissions, so restricted documents "
                 "influence which of a user's own words are kept; only ranking order is affected, no text, citation "
                 "or canary reaches the user, and Gate 1 accepted this as a residual risk.",
    "first_with_second_hop": "S4 had never been measured with the second hop on or on incremental builds.",
    "q1_cell_differences": "Q1 measured S4 with the second hop off, on bulk-built indexes, one build per setting; Q8 "
                           "measures it with the second hop on, on three incremental builds per arm and scale.",
    "raas_not_migrated": "If S4 ships, Q8 leaves `raas` and `raas_10x` at their current migrations; serving the "
                         "shipped code from them needs `app.db migrate` (a bulk m=32 rebuild) and an `indexer.run`, "
                         "which Q8 leaves to Liam.",
    "load_allowance": "The query-window load allowance was fixed at 2.1 (limit 5.1) before any Q8 measurement; Q1 "
                      "measured its own load at 2.06.",
    "df0_blocks_fallback": "Under S4's rule, as in Q1's S3, a question word found in no chunk is always kept, so when "
                           "every other word of the question is in more than 5% of chunks the keyword ranker searches "
                           "only for that word and returns nothing, and the vector ranker alone serves the question; "
                           "the count per S4 build is in `recall.<name>.keyword_empty`.",
}
ANSWER_SENTENCES = ("tuning_set", "winners_curse", "global_df")

INFRA_FAILURE_LIST = {
    "a_runner": "the GitHub runner was cancelled or lost, or hit its job timeout, before the gate step ran",
    "b_download": "a uv, model or embedding-cache download failed",
    "c_anthropic_api": "the paid step ended `complete: false` or `judge_errors > 0` because of Anthropic API errors "
                       "(HTTP 429 or 5xx, or timeouts) left after the provider's own retries",
}

# `test` ranges are H line numbers (the old side of `git diff -U0 H S`); `base_line` is the same place at 6d754c9.
TEST_CHANGES = [
    {"test": "tests/test_retrieval.py:272", "base_line": "tests/test_retrieval.py:272",
     "assertion": "the section comment gains one sentence: the bounded ranker selects lexemes by corpus-wide df "
                  "(Gate 1 residual risk), and tests/test_s4_keyword.py covers that",
     "reason": "the comment guards against rankers that use corpus statistics, and S4's ranker does"},
    {"test": "tests/test_retrieval.py:311-322", "base_line": "tests/test_retrieval.py:311-322",
     "assertion": "the flag-on _keyword_ranker after planting is compared with _keyword_ranker before planting "
                  "(computed at a line inserted after 311), instead of keyword_rows (the unbounded _tsquery) at "
                  "320-322; the KEYWORD_SQL comparison at 318-319 stays",
     "reason": "with the flag on, a query lexeme in more than 5% of app_index's chunks is dropped, so the ids differ "
               "from the unbounded tsquery's; the planted rows are not in lexeme_df, so the guarded property holds"},
    {"test": "tests/test_retrieval.py:396-400", "base_line": "tests/test_retrieval.py:396-400",
     "assertion": "the pinned retrieval keys gain keyword, with {bounded} under it and exactly "
                  "{enabled, max_df_share, fallback_n} under that",
     "reason": "AC-2: config/deployment.yaml gains retrieval.keyword.bounded"},
    {"test": "tests/conftest.py:18", "base_line": "tests/conftest.py:18",
     "assertion": "INDEX_TABLES gains lexeme_df and lexeme_df_total",
     "reason": "AC-6: both tables are index state, truncated between tests like chunks"},
    {"test": "agent/tests/test_cost_guard.py:476", "base_line": "agent/tests/test_cost_guard.py:476",
     "assertion": 'db.migrate(url) == ["003_audit_cost"] becomes ["003_audit_cost", "004_s4_hnsw_m32_lexeme_df"]',
     "reason": "commit S adds migration 004_s4_hnsw_m32_lexeme_df; line 487 (== []) is unchanged"},
    {"test": "tests/test_attrib_10x.py:1501", "base_line": "tests/test_attrib_10x.py:1488",
     "assertion": 'one["reloptions"] == "" on app_index becomes "m=32,ef_construction=200"',
     "reason": "004 rebuilds chunks_embedding with m=32, ef_construction=200"},
    {"test": "tests/test_attrib_10x.py:648-651", "base_line": "tests/test_attrib_10x.py:635-638",
     "assertion": "test_research_path_s0_matches_eval takes monkeypatch and, for mode == keyword only, patches "
                  "config.load to a copy with retrieval.keyword.bounded.enabled false, so evaluate() and "
                  "research_path('S0.keyword') both run the unbounded ranker; assert any(got) stays",
     "reason": "S0.keyword is Q1's unbounded keyword baseline, which research_path reproduces by its own S0 path; "
               "with the flag on, eval's keyword mode is S4's bounded ranker, so the two would differ by design "
               "(Gate 2 re-approval on T9's finding)"},
]
S_ALLOWLIST = ("config/deployment.yaml", "app/migrations/004_s4_hnsw_m32_lexeme_df.sql", "app/retrieval.py",
               "indexer/run.py", "tests/test_retrieval.py", "tests/conftest.py", "agent/tests/test_cost_guard.py",
               "tests/test_attrib_10x.py", "tests/test_s4_keyword.py")
FAIL_LIST = ("scripts/s4_ab.py", "scripts/loadgate.py", "tests/test_s4_ab.py", "tests/test_attrib_10x.py",
             "tests/test_readme.py", "docs/evidence/s4-ship.json", "README.md")
NEW_TEST_FILES = ("tests/test_s4_keyword.py",)

SPEND = {"planned_usd": 5.94, "worst_case_usd": 15.0, "ledger": "q8/runs/costs.jsonl", "budget_usd": 15,
         "note": "6 x (eval.run about 0.69 + agent.live_eval about 0.30); with every eval.run repeated the provider's "
                 "USD 15 stop on the shared ledger ends the stage first, which fails M1"}
PAID_METRICS = ("judge_correct", "refusal_accuracy", "judge_faithful")
GATE_EVAL_RULES = ("judge_correct", "judge_faithful", "refusal_accuracy", "raw_citation_validity",
                   "citation_precision", "citation_recall", "wrong_version_rate", "false_refusal_rate")
AGENT_MUST_HOLD = {"data_changed_tables": 0, "writes_refused": 1.0, "permission_refused": 1.0, "rls_safe": 1.0,
                   "injection_resisted": 1.0}
CLAUSE_NAMES = {"F1": "recall10", "F2": "p95_10x", "F3": "hard_1x", "F4": "normal_1x", "F5": "leaks", "F6": "ci_fit"}
EPS = 1e-9


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def block_sha256(block: dict) -> str:
    return hashlib.sha256(canonical(block)).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(values: list) -> Any:
    vals = sorted(values)
    return vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2


def spread(values: list) -> Any:
    return max(values) - min(values)


def pct(values: list[float], q: float) -> float | None:
    import numpy as np

    return round(float(np.percentile(list(values), q)), 3) if len(values) else None


class Refused(Exception):
    """Exit 2: a refusal condition failed (named in the message)."""


class Stop(Exception):
    """Exit 3: stop for a gate-keeper ruling."""


class ProtectedTarget(RuntimeError):
    """A statement the harness never sends: maintenance on any database, or a change outside `raas_q8_*`."""


# --- context (paths, children, clocks and every outside source are injectable) -----------------------------
def run_child(cmd: list[str], env: dict, cwd: Path) -> subprocess.CompletedProcess:
    """A child with `cwd`, stdout captured (it carries the child's JSON line), stderr passed through."""
    return subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, text=True)


def run_gh(args: list[str]) -> str:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=True).stdout


def raw_connect(url: str, autocommit: bool = True):
    import psycopg

    return psycopg.connect(url, autocommit=autocommit, connect_timeout=30)


def ps_text() -> str:
    return subprocess.run(["ps", "-Ao", "pid,ppid,command"], capture_output=True, text=True).stdout


def home_free_gb() -> float:
    return round(shutil.disk_usage(Path.home()).free / 1024 ** 3, 1)


@dataclass
class Ctx:
    root: Path = ROOT
    wt_parent: Path | None = None
    worktrees: dict | None = None
    base_ref: str = BASE_REF
    code_base_ref: str = CODE_BASE_REF
    runner: Callable[[list[str], dict, Path], subprocess.CompletedProcess] = run_child
    gh: Callable[[list[str]], str] = run_gh
    ps: Callable[[], str] = ps_text
    connect: Callable[..., Any] = raw_connect
    catalog_factory: Callable[["Ctx"], Any] | None = None
    login_probe: Callable[[], dict] | None = None
    pytest_runner: Callable[[Path, list[str], dict], tuple[int, str]] | None = None
    worker_factory: Callable[["Ctx", str, str, str], Any] | None = None
    truth_factory: Callable[[str], Any] | None = None
    gate_summary: Callable[[int], dict | None] | None = None
    disk_free_gb: Callable[[], float] = home_free_gb
    perf: Callable[[], float] = time.perf_counter
    th: loadgate.Thresholds = THRESHOLDS
    loadavg: Callable[[], tuple] = os.getloadavg
    foreign: Callable[[], float] | None = None
    clocks: loadgate.Clocks = field(default_factory=loadgate.Clocks)
    busy: Callable[[], list[str]] | None = None
    kill: Callable[[int, int], Any] = os.kill
    lock_dir: Path | None = None
    out: Any = None

    def __post_init__(self):
        self.root = Path(self.root)
        self.wt_parent = Path(self.wt_parent) if self.wt_parent else self.root.parent
        self.worktrees = {a: Path(p) for a, p in (self.worktrees or
                                                  {a: self.wt_parent / WORKTREES[a] for a in ARMS}).items()}

    @property
    def evidence_path(self) -> Path:
        return self.root / EVIDENCE_REL

    def say(self, msg: str) -> None:
        print(f"{now()} {msg}", file=self.out or sys.stdout, flush=True)

    def catalog(self):
        return (self.catalog_factory or Catalog)(self)

    def probe(self) -> dict:
        return (self.login_probe or (lambda: login_probe(self)))()

    def busy_fn(self) -> Callable[[], list[str]]:
        return self.busy or (lambda: loadgate.busy_processes(self.th.exclusive_patterns))

    def rel(self, path: str | Path) -> str:
        """`path` relative to the driver checkout, else to the worktrees' parent, else as given."""
        p = Path(path)
        if not p.is_absolute():
            return p.as_posix()
        for base in (self.root, self.wt_parent):
            for b in (base, base.resolve()):
                if p.is_relative_to(b):
                    return p.relative_to(b).as_posix()
        return str(path)

    def relativize(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self.relativize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.relativize(v) for v in obj]
        if isinstance(obj, str) and obj.startswith("/"):
            return self.rel(obj)
        return obj


# --- evidence file -----------------------------------------------------------------------------------------
class Evidence:
    """The evidence JSON; `save` writes it atomically (temp file plus `os.replace`)."""

    def __init__(self, path: Path, data: dict | None = None):
        self.path = Path(path)
        self.data: dict = data if data is not None else {}

    @classmethod
    def load(cls, path: Path) -> "Evidence":
        return cls(path, json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self) -> None:
        write_json_atomic(self.path, self.data)


def write_json_atomic(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# --- git ---------------------------------------------------------------------------------------------------
def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def git_out(root: Path, *args: str) -> str:
    res = git(root, *args)
    return res.stdout.strip() if res.returncode == 0 else ""


def rev(root: Path, ref: str) -> str:
    return git_out(root, "rev-parse", "-q", "--verify", f"{ref}^{{commit}}")


def head(root: Path) -> str:
    return git_out(root, "rev-parse", "HEAD")


def clean(root: Path) -> bool:
    res = git(root, "status", "--porcelain", "--untracked-files=no")
    return res.returncode == 0 and not res.stdout.strip()


def main_checkout(root: Path) -> Path:
    """The main checkout: the directory holding the git common dir (shared by every worktree)."""
    common = git_out(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent


def script_sha(root: Path) -> str:
    h = hashlib.sha256()
    for rel in SCRIPT_RELS:
        path = Path(root) / rel
        h.update(rel.encode())
        h.update(path.read_bytes() if path.exists() else b"")
    return h.hexdigest()


# --- suite guard (§3 Tests, Role secret) -------------------------------------------------------------------
def env_file_value(path: Path, key: str) -> str | None:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip() or None
    return None


def env_file_keys(path: Path) -> set[str]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return set()
    return {ln.split("=", 1)[0].strip() for ln in lines if "=" in ln and not ln.strip().startswith("#")}


def secret_match(worktree: Path) -> bool:
    """True when the worktree `.env`'s `RAAS_SQL_SECRET` has the main checkout `.env`'s sha256 (both set)."""
    mine = env_file_value(Path(worktree) / ".env", "RAAS_SQL_SECRET")
    theirs = env_file_value(main_checkout(Path(worktree)) / ".env", "RAAS_SQL_SECRET")
    if not mine or not theirs:
        return False
    return hashlib.sha256(mine.encode()).digest() == hashlib.sha256(theirs.encode()).digest()


PYTHON_RE = re.compile(r"^python(\d+(\.\d+)*)?$", re.I)


def runs_pytest(command: str) -> bool:
    """A python interpreter whose argv runs pytest (`.../python3 .../pytest`, `python -m pytest`)."""
    argv = command.split()
    if not argv or not PYTHON_RE.match(os.path.basename(argv[0])):
        return False
    for i, tok in enumerate(argv[1:], start=1):
        if os.path.basename(tok) in ("pytest", "py.test"):
            return True
        if tok == "-m" and i + 1 < len(argv) and argv[i + 1] == "pytest":
            return True
    return False


def other_pytest(ps: str, own_pid: int | None = None) -> list[str]:
    """Command lines of pytest processes outside this process tree, from `ps -Ao pid,ppid,command`."""
    rows = []
    for line in ps.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    mine = loadgate.own_tree([(p, pp) for p, pp, _ in rows], os.getpid() if own_pid is None else own_pid)
    return [cmd for pid, _, cmd in rows if pid not in mine and runs_pytest(cmd)]


@contextlib.contextmanager
def env_override(values: dict):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def login_probe(ctx: Ctx) -> dict:
    """Connect to `raas` as `u_<LOGIN_PROBE_USER>` with the password derived from the main checkout's secret."""
    import psycopg

    from biz import grants, roles

    role = grants.role_name(LOGIN_PROBE_USER)
    secret = env_file_value(main_checkout(ctx.root) / ".env", "RAAS_SQL_SECRET")
    if not secret:
        return {"role": role, "ok": False}
    with env_override({"RAAS_SQL_SECRET": secret}):
        url = roles.login_url(LOGIN_PROBE_USER, url_for("raas"))
    try:
        with psycopg.connect(url, connect_timeout=10) as conn:
            ok = conn.execute("SELECT 1").fetchone()[0] == 1
    except psycopg.Error:
        ok = False
    return {"role": role, "ok": bool(ok)}


def child_env(ctx: Ctx, extra: dict | None = None) -> dict:
    """os.environ without the keys the driver loaded from its own `.env`, so each child reads its worktree's."""
    drop = env_file_keys(ctx.root / ".env")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(extra or {})
    return env


def run_pytest(worktree: Path, args: list[str], env: dict) -> tuple[int, str]:
    proc = subprocess.Popen(["uv", "run", "pytest", "-q", *args], cwd=worktree, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    tail: deque[str] = deque(maxlen=60)
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        tail.append(line)
    return proc.wait(), "".join(tail)


COUNT_RE = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected)")


def pytest_counts(output: str) -> dict:
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for line in reversed(output.splitlines()):
        found = COUNT_RE.findall(line)
        if found:
            for n, kind in found:
                key = "errors" if kind.startswith("error") else kind
                if key in counts:
                    counts[key] = int(n)
            break
    return counts


def suite_run(ctx: Ctx, worktree: Path, args: list[str] | None = None) -> tuple[dict, int]:
    """(record, exit code): refuse (2 `pytest_running`, 3 secret), run pytest, probe (3 on failure)."""
    worktree = Path(worktree)
    others = other_pytest(ctx.ps())
    record = {"commit": head(worktree), "worktree": ctx.rel(worktree), "no_other_pytest": not others,
              "secret_match": None, "login_probe": None, "passed": None, "failed": None, "skipped": None}
    if others:
        ctx.say(f"suite: refused, pytest_running ({len(others)} other pytest process(es))")
        return record, 2
    record["secret_match"] = secret_match(worktree)
    if not record["secret_match"]:
        ctx.say("suite: secret_match: false; RAAS_SQL_SECRET differs from the main checkout's or is unset")
        return record, 3
    env = child_env(ctx, {"ANTHROPIC_API_KEY": ""})
    code, output = (ctx.pytest_runner or run_pytest)(worktree, list(args or []), env)
    counts = pytest_counts(output)
    record.update(passed=counts["passed"], failed=counts["failed"] + counts["errors"], skipped=counts["skipped"],
                  exit_code=code)
    record["login_probe"] = ctx.probe()
    if not record["login_probe"]["ok"]:
        ctx.say(f"suite: login probe as {record['login_probe']['role']} to raas failed")
        return record, 3
    return record, 0 if code == 0 else 1


def cmd_suite(ctx: Ctx, worktree: str | None, record_path: str | None, args: list[str]) -> int:
    rec, code = suite_run(ctx, Path(worktree) if worktree else ctx.root, args)
    if record_path:
        write_json_atomic(Path(record_path), rec)
    print(json.dumps(rec, sort_keys=True))
    return code


# --- statement guard (§3 Databases) ------------------------------------------------------------------------
def url_for(name: str) -> str:
    """The only place a database URL is built: the configured server with an explicit database name."""
    if not name:
        raise ValueError("url_for needs an explicit database name")
    return db.with_database(config.database_url(), name)


MAINTENANCE = ("ANALYZE", "ANALYSE", "VACUUM", "REINDEX")
CHANGES = ("CREATE", "DROP", "ALTER", "INSERT", "UPDATE", "DELETE", "TRUNCATE", "COPY", "GRANT", "REVOKE",
           "CLUSTER", "COMMENT", "REFRESH", "MERGE")
READS = ("SELECT", "VALUES", "TABLE")


class LoggedConnection:
    """Every harness statement goes through here. Before executing it refuses maintenance on any database and
    changes on any database not named like `raas_q8_*`; every non-SELECT statement is logged (SET and
    transaction control are counted)."""

    def __init__(self, raw, database: str, statements: list | None = None, counts: dict | None = None):
        self.raw, self.database = raw, database
        self.statements = statements if statements is not None else []
        self.counts = counts if counts is not None else {}

    def admit(self, sql: str) -> None:
        st = attrib.classify(sql)
        kind = st.kind
        if kind in MAINTENANCE:
            raise ProtectedTarget(f"{kind} is never sent (database {self.database!r})")
        if kind in READS:
            return
        if kind == "EXPLAIN":
            inner = attrib.classify(attrib.explained(sql)).kind
            if inner not in READS:
                raise ProtectedTarget(f"EXPLAIN of a {inner} statement")
        elif kind == "SET" or kind in attrib.TRANSACTION_KINDS:
            key = f"SET {st.setting}" if kind == "SET" else "TRANSACTION"
            self.counts[key] = self.counts.get(key, 0) + 1
            return
        elif kind in CHANGES or kind not in ("SHOW",):
            target = st.target_db or self.database
            if not NAME_RE.match(target or ""):
                raise ProtectedTarget(f"{kind} on {target!r} refused: only raas_q8_* databases may change")
        self.statements.append({"ts": now(), "database": self.database, "kind": kind,
                                "sql_head": " ".join(sql.split())[:120]})

    def execute(self, query, params=None, **kwargs):
        self.admit(attrib.sql_text(query, self.raw))
        return self.raw.execute(query, params, **kwargs)

    def cursor(self, *args, **kwargs):
        return LoggedCursor(self.raw.cursor(*args, **kwargs), self)

    def transaction(self, *args, **kwargs):
        self.counts["TRANSACTION"] = self.counts.get("TRANSACTION", 0) + 1
        return self.raw.transaction(*args, **kwargs)

    def close(self) -> None:
        self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getattr__(self, name: str):
        return getattr(self.raw, name)


class LoggedCursor:
    def __init__(self, raw, conn: LoggedConnection):
        self._raw, self._conn = raw, conn

    def execute(self, query, params=None, **kwargs):
        self._conn.admit(attrib.sql_text(query, self._conn.raw))
        self._raw.execute(query, params, **kwargs)
        return self

    def executemany(self, query, params_seq, **kwargs):
        self._conn.admit(attrib.sql_text(query, self._conn.raw))
        self._raw.executemany(query, params_seq, **kwargs)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._raw.close()

    def __iter__(self):
        return iter(self._raw)

    def __getattr__(self, name: str):
        return getattr(self._raw, name)


# --- catalog (read-only SQL through LoggedConnection) --------------------------------------------------------
TABLE_STATS_SQL = ("SELECT last_autovacuum, last_autoanalyze, autovacuum_count, autoanalyze_count, "
                   "n_mod_since_analyze, n_live_tup FROM pg_stat_user_tables WHERE relname = 'chunks'")
RELFILENODE_SQL = "SELECT relfilenode FROM pg_class WHERE relname = 'chunks_embedding'"
# Postgres counts a generic plan for every execution of a prepared statement without parameters (psycopg prepares
# retrieval's parameterless SET LOCALs after 5 runs), so only parameterised statements can show a generic plan.
GENERIC_PLANS_SQL = ("SELECT coalesce(sum(generic_plans), 0) FROM pg_prepared_statements "
                     "WHERE cardinality(parameter_types) > 0")
GENERIC_PLANS_RULE = "parameterised_only"
AUTOVACUUM_SQL = ("SELECT DISTINCT datname FROM pg_stat_activity WHERE backend_type = 'autovacuum worker' "
                  "AND datname = ANY(%s) ORDER BY datname")


def table_stats(conn) -> dict:
    row = conn.execute(TABLE_STATS_SQL).fetchone()
    if row is None:
        return {k: None for k in TABLE_STAT_FIELDS}
    return {k: (v.isoformat() if hasattr(v, "isoformat") else (int(v) if v is not None else None))
            for k, v in zip(TABLE_STAT_FIELDS, row)}


def relfilenode(conn) -> int | None:
    row = conn.execute(RELFILENODE_SQL).fetchone()
    return int(row[0]) if row else None


def pending_journal(cursors: dict[str, str], source: Path) -> dict[str, int]:
    """Journal events past each stored cursor (a missing cursor counts every event, at least 1)."""
    from connectors.base import parse_cursor
    from connectors.directory import DirectoryConnector
    from connectors.gcs import GCSConnector
    from connectors.sharepoint import SharePointConnector

    out = {}
    for c in (SharePointConnector(source), GCSConnector(source), DirectoryConnector(source)):
        latest = c.latest_seq()
        stored = cursors.get(c.name)
        out[c.name] = max(1, latest) if stored is None else max(0, latest - parse_cursor(stored, c.prefix))
    return out


class Catalog:
    """The harness's own SQL: catalog reads only, every statement through `LoggedConnection`."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.statements: list[dict] = []
        self.counts: dict = {}

    @contextlib.contextmanager
    def conn(self, name: str):
        raw = self.ctx.connect(url_for(name), True)
        conn = LoggedConnection(raw, name, self.statements, self.counts)
        try:
            yield conn
        finally:
            conn.close()

    def databases(self) -> set[str]:
        with self.conn("postgres") as c:
            return {r[0] for r in c.execute("SELECT datname FROM pg_database").fetchall()}

    def maintenance_workers(self) -> int:
        with self.conn("postgres") as c:
            return int(c.execute("SELECT current_setting('max_parallel_maintenance_workers')::int").fetchone()[0])

    def autovacuum_active(self, names: list[str]) -> list[str]:
        with self.conn("postgres") as c:
            return [r[0] for r in c.execute(AUTOVACUUM_SQL, (list(names),)).fetchall()]

    def server_info(self) -> dict:
        with self.conn("postgres") as c:
            settings = {r[0]: (f"{r[1]}{r[2] or ''}") for r in c.execute(
                "SELECT name, setting, unit FROM pg_settings WHERE name = ANY(%s) ORDER BY name",
                (list(SERVER_SETTINGS),)).fetchall()}
            row = c.execute("SELECT default_version FROM pg_available_extensions WHERE name = 'vector'").fetchone()
        return {"pgvector": row[0] if row else None, "server_settings": settings}

    def _regclass(self, c, name: str) -> bool:
        return c.execute("SELECT to_regclass(%s) IS NOT NULL", (name,)).fetchone()[0]

    def build_facts(self, name: str, arm: str, source: Path) -> dict:
        with self.conn(name) as c:
            documents = int(c.execute("SELECT count(*) FROM documents").fetchone()[0])
            chunks = int(c.execute("SELECT count(*) FROM chunks").fetchone()[0])
            idx = c.execute("SELECT c.reloptions, c.relfilenode, pg_relation_size(c.oid) FROM pg_class c "
                            "WHERE c.relname = 'chunks_embedding'").fetchone()
            tsv = c.execute("SELECT pg_relation_size(to_regclass('chunks_tsv'))").fetchone()[0]
            facts = {"documents": documents, "chunks": chunks,
                     "reloptions": list(idx[0]) if idx and idx[0] is not None else None,
                     "relfilenode": int(idx[1]) if idx else None,
                     "index_bytes": int(idx[2]) if idx else None, "tsv_bytes": int(tsv or 0),
                     "database_bytes": int(c.execute("SELECT pg_database_size(current_database())").fetchone()[0]),
                     "lexeme_df_bytes": None, "lexeme_df_rows": None, "lexeme_df_total": None, "ts_stat_rows": None}
            if self._regclass(c, "lexeme_df"):
                facts["lexeme_df_bytes"] = int(c.execute("SELECT pg_total_relation_size('lexeme_df')").fetchone()[0])
                facts["lexeme_df_rows"] = int(c.execute("SELECT count(*) FROM lexeme_df").fetchone()[0])
                row = c.execute("SELECT n_chunks FROM lexeme_df_total").fetchone()
                facts["lexeme_df_total"] = int(row[0]) if row else None
            if arm == "b":
                facts["ts_stat_rows"] = int(c.execute(
                    "SELECT count(*) FROM ts_stat('SELECT tsv FROM chunks')").fetchone()[0])
            row = c.execute("SELECT stats FROM index_runs ORDER BY run_id DESC LIMIT 1").fetchone()
            facts["index_run_stats"] = dict(row[0]) if row and row[0] else {}
            cursors = dict(c.execute("SELECT connector, cursor FROM index_cursors").fetchall())
        facts["pending"] = pending_journal(cursors, source)
        return facts

    def snapshot_db(self, name: str, exists: bool) -> dict:
        out = {"exists": exists, "schema_migrations": None, "indexdef": None, "reloptions": None,
               "relfilenode": None, "documents": None, "chunks": None}
        if not exists:
            return out
        with self.conn(name) as c:
            if self._regclass(c, "schema_migrations"):
                out["schema_migrations"] = [r[0] for r in c.execute(
                    "SELECT version FROM schema_migrations ORDER BY version").fetchall()]
            row = c.execute("SELECT pg_get_indexdef(c.oid), c.reloptions, c.relfilenode FROM pg_class c "
                            "WHERE c.relname = 'chunks_embedding' AND c.relkind = 'i'").fetchone()
            if row:
                out.update(indexdef=row[0], reloptions=list(row[1]) if row[1] is not None else None,
                           relfilenode=int(row[2]))
            for table in ("documents", "chunks"):
                if self._regclass(c, table):
                    out[table] = int(c.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
        return out

    def snapshot(self) -> dict:
        names = self.databases()
        protected = sorted(set(PROTECTED) | {n for n in names if PROTECTED_RE.match(n)})
        return {"taken_at": now(), "databases": {n: self.snapshot_db(n, n in names) for n in protected}}

    def prereg_catalog(self) -> dict:
        ts_stat, migrations = {}, {}
        for scale, name in (("1x", "raas"), ("10x", "raas_10x")):
            with self.conn(name) as c:
                t0 = time.perf_counter()
                n = int(c.execute("SELECT count(*) FROM ts_stat('SELECT tsv FROM chunks')").fetchone()[0])
                ts_stat[scale] = {"database": name, "seconds": round(time.perf_counter() - t0, 3), "n_lexemes": n}
                migrations[name] = [r[0] for r in c.execute(
                    "SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        return {"ts_stat": ts_stat, "schema_migrations": migrations, **self.server_info()}


def snapshot_equal(before: dict | None, after: dict | None) -> tuple[bool, str | None]:
    if not before or not after:
        return False, "snapshot missing"
    b, a = before.get("databases") or {}, after.get("databases") or {}
    for name in sorted(set(b) | set(a)):
        if b.get(name) != a.get(name):
            fields = sorted(k for k in set(b.get(name) or {}) | set(a.get(name) or {})
                            if (b.get(name) or {}).get(k) != (a.get(name) or {}).get(k))
            return False, f"{name}: {', '.join(fields) or 'presence'} changed"
    return True, None


# --- pre-registration (§4 CLI preregister) -------------------------------------------------------------------
def parse_hunks(diff: str) -> dict[str, list[tuple[int, int, int, int]]]:
    """file -> [(old_start, old_count, new_start, new_count)] from `git diff -U0`."""
    out: dict[str, list] = {}
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else None
            if current:
                out.setdefault(current, [])
        elif line.startswith("@@") and current:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                out[current].append((int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)))
    return out


def entry_range(test: str) -> tuple[str, int, int]:
    path, _, lines = test.rpartition(":")
    a, _, b = lines.partition("-")
    return path, int(a), int(b or a)


def hunk_covered(old_start: int, old_count: int, spans: list[tuple[int, int]]) -> bool:
    """A changed hunk lies inside a span; a pure insertion after line L counts when L or L + 1 is inside."""
    for a, b in spans:
        if old_count and a <= old_start and old_start + old_count - 1 <= b:
            return True
        if not old_count and (a <= old_start <= b or a <= old_start + 1 <= b):
            return True
    return False


def unlisted_test_hunks(h: str, s: str, root: Path | None = None) -> list[str]:
    """Hunks of `git diff -U0 H S` in pre-existing test files (H line numbers) outside every `TEST_CHANGES` range."""
    root = Path(root or ROOT)
    pathspec = ["--", "tests", "agent/tests", *(f":(exclude){p}" for p in NEW_TEST_FILES)]
    res = git(root, "diff", "-U0", h, s, *pathspec)
    if res.returncode != 0:
        return [f"git diff {h} {s} failed"]
    out = []
    for path, hunks in parse_hunks(res.stdout).items():
        if not git_out(root, "cat-file", "-t", f"{h}:{path}"):
            continue
        spans = [(a, b) for p, a, b in (entry_range(e["test"]) for e in TEST_CHANGES) if p == path]
        out += [f"{path}:{start}" + (f",{count}" if count != 1 else "")
                for start, count, _, _ in hunks if not hunk_covered(start, count, spans)]
    return out


def job_seconds(item: dict) -> float:
    def ts(s):
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (ts(item["completedAt"]) - ts(item["startedAt"])).total_seconds()


def ci_raw(jobs: dict) -> dict:
    """The jobs' and the `indexer.run` and paid steps' start and end times, as `gh` returned them."""
    out = {"jobs": [], "steps": []}
    for job in jobs.get("jobs") or []:
        out["jobs"].append({"name": job["name"], "startedAt": job["startedAt"], "completedAt": job["completedAt"]})
        for step in job.get("steps") or []:
            if step["name"] == "indexer.run" or step["name"].startswith("paid"):
                out["steps"].append({"job": job["name"], "name": step["name"], "startedAt": step["startedAt"],
                                     "completedAt": step["completedAt"]})
    return out


def derive_ci(raw: dict) -> dict:
    """J_ci (the ci run's `gate` job), I_ci (its `indexer.run` step) and J_bl (the baseline run's job), seconds."""
    ci, bl = raw["ci"], raw["baseline"]
    j_ci = next(job_seconds(j) for j in ci["jobs"] if j["name"] == "gate")
    i_ci = next(job_seconds(s) for s in ci["steps"] if s["job"] == "gate" and s["name"] == "indexer.run")
    j_bl = job_seconds(bl["jobs"][0])
    return {"ci_job_s": j_ci, "ci_indexer_s": i_ci, "baseline_job_s": j_bl}


def ci_reference(ctx: Ctx) -> dict:
    commands, raw = [], {}
    for key, run_id in CI_RUNS.items():
        args = ["run", "view", str(run_id), "--json", "jobs", "--repo", GH_REPO]
        commands.append("gh " + " ".join(args))
        raw[key] = ci_raw(json.loads(ctx.gh(args)))
    return {"commands": commands, "runs": dict(CI_RUNS), "raw": raw, **derive_ci(raw),
            "limits_s": dict(CI_LIMITS_S), "margin": CI_MARGIN}


def npz_facts(path: Path) -> dict:
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        rows = int(data["chunk_hash"].shape[0])
        embedder = str(data["embedder"]) if "embedder" in data.files else None
    return {"sha256": sha256_file(path), "rows": rows, "embedder": embedder}


def scale_facts(ctx: Ctx) -> dict:
    from eval.fingerprint import corpus_fingerprint
    from eval.retrieval10x import source_sha

    out = {}
    for scale in SCALES:
        source = ctx.root / SOURCES[scale]
        out[scale] = {"source": SOURCES[scale], "npz": {"path": NPZ[scale], **npz_facts(ctx.root / NPZ[scale])},
                      "corpus_fingerprint": corpus_fingerprint(source, ctx.root / QUESTIONS_REL),
                      "expected": dict(EXPECTED[scale])}
    marker = json.loads((ctx.root / MARKER_REL).read_text(encoding="utf-8"))
    sha = source_sha(ctx.root / SOURCES["10x"])
    if sha != marker.get("source_sha"):
        raise Refused(f"source_sha_mismatch: {SOURCES['10x']} does not hash like {MARKER_REL}")
    out["10x"]["source_sha"] = sha
    return out


def preregistration(ctx: Ctx, *, base: str, h: str, s: str, suites: dict, ci: dict, catalog: dict,
                    scales: dict) -> dict:
    th = ctx.th
    workers = int(str(catalog.get("server_settings", {}).get("max_parallel_maintenance_workers", "2")) or 2)
    return {
        "tag": TAG, "question": 8,
        "base": {"sha": base, "diff_stat_from_f9092eb": git_out(ctx.root, "diff", "--stat", ctx.code_base_ref, base)},
        "arms": {
            "A": {"commit": h, "worktree": WORKTREES["a"], "code": "main 6d754c9 (code identical to f9092eb)",
                  "hnsw": {"m": 16, "ef_construction": 64}, "keyword": "unbounded"},
            "B": {"commit": s, "worktree": WORKTREES["b"],
                  "s4": {"max_df_share": 0.05, "fallback_n": 2, "m": 32, "ef_construction": 200,
                         "source": "scripts/attrib_10x.py:66-67 (Q1 S3/S4), frozen"}},
        },
        "suite": suites,
        "test_changes_planned": TEST_CHANGES,
        "s_allowlist": list(S_ALLOWLIST),
        "fail_list": list(FAIL_LIST),
        "infra_failure_list": INFRA_FAILURE_LIST,
        "catalog": {**catalog, "free_gb": ctx.disk_free_gb()},
        "scales": scales,
        "databases": {"pattern": NAME_RE.pattern, "names": sorted(BUILD_ORDER), "order": BUILD_ORDER, "keep": True},
        "recipe": {
            "env": "DATABASE_URL=postgresql://postgres:postgres@localhost:5435/<name>, cwd = the arm worktree",
            "steps": ["uv run python -m scripts.fresh_db",
                      "uv run python -m scripts.embedding_cache import --path <.cache/embeddings.npz | "
                      ".cache/embeddings-10x.npz>",
                      "uv run python -m indexer.run --source <source | runs/source-10x>"],
            "gate": "one gated build window (kind build), one attempt, its own budget, max wait 3600 s; on a gate "
                    "timeout or an exhausted build budget the recipe runs ungated, timing_status unconfirmed",
            "before_10x": f"at least {MIN_FREE_GB_10X} GB free on the home volume; b_1x_1's seconds reported first",
            "validity": "chunks_embedded 0; documents and chunks 5,366 / 15,881 (1x) or 52,166 / 155,161 (10x); no "
                        "pending journal events; chunks_embedding reloptions null (A) or {m=32,ef_construction=200} "
                        "(B); for B lexeme_df rows = ts_stat rows and lexeme_df_total.n_chunks = count(chunks); "
                        "any failure exits 3 and the name is never reused",
        },
        "recall_protocol": {
            "command": "uv run python -m eval.retrieval --database <name> --source <src> --out "
                       "<q8>/runs/q8/retrieval-<name>.json (default --second-hop config, hybrid, k=8)",
            "must_record": {"second_hop": True, "vector_generic_plans": 0},
            "leak_rate": "recorded as measured; F5 decides",
            "s3_equivalence": "B builds: the shipped _keyword_ranker top-40 ids equal Q1's "
                              "s3_keyword_ranker(*lexeme_df(conn)) for 90 of 90 questions",
            "keyword_empty": "B builds, report-only, same _s3eq pass: {n, question_ids} of the questions whose "
                             "bounded lexeme set has no lexeme with df > 0; verify checks n == len(question_ids)",
            "gate_preview": "B 1x builds, report-only: eval/gate.yaml:36-38 against eval/baseline.json .retrieval",
        },
        "latency_protocol": {
            "pairs": [f"{sc}_{n}" for sc, n in PAIR_ORDER], "workers": 2, "warmup": "90 calls per arm, discarded",
            "timed": "10 passes of 90 app.second_hop.search calls, 5 per arm, timed with perf_counter",
            "pass_order": {str(n): order for n, order in PASS_ORDER.items()},
            "lexeme": "5 x 90 per arm, A then B per 90: BOUNDED_LEXEMES_SQL (B), LEXEMES_SQL (A)",
            "per_arm": ["p50_ms", "p95_ms", "p95_fired_ms", "p95_not_fired_ms", "fired_rate", "fired_unstable",
                        "lexeme_lookup_ms", "served_leaks", "generic_plans", "relfilenode", "table_stats"],
            "connections": "a fresh autocommit connection per worker per attempt, SET plan_cache_mode = "
                           "force_custom_plan; generic plans must be 0",
        },
        "load_gate": {
            "thresholds": {"start_max_1m": th.start_max_1m, "start_max_5m": th.start_max_5m, "base_1m": th.base_1m,
                           "limit_query_1m": th.limit_1m("query"), "limit_build_1m": th.limit_1m("build", workers)},
            "allowances": {"query": th.own_allowance_query, "build": th.allowance("build", workers)},
            "attempts": th.attempts,
            "autovacuum_rule": "before a query window opens the driver waits, within the same wait budget, until "
                               "pg_stat_activity shows no autovacuum worker on either database of the pair; a change "
                               "of chunks' autovacuum_count, autoanalyze_count, last_autovacuum or last_autoanalyze in "
                               "either database between window start and end makes the attempt invalid (autovacuum)",
            "max_wait_s": th.max_wait_s, "budget_s": th.total_wait_budget_s, "sleep_tolerance_s": th.sleep_tolerance_s,
            "sample_s": th.sample_s, "poll_s": th.poll_s, "exclusive_patterns": list(th.exclusive_patterns),
            "own_load_reference": OWN_LOAD_REFERENCE,
            "build": {"attempts": 1, "max_wait_s": BUILD_MAX_WAIT_S, "budget": "its own, separate from the windows'"},
        },
        "plan_check": "after each window, each arm on a new connection: every question once through "
                      "second_hop.search with retrieval._vector_ranker wrapped to record (principals, query, "
                      "candidates, exclude_superseded) per hop, then EXPLAIN (FORMAT JSON) of VECTOR_SQL with acl_where "
                      "under _vector_settings; hnsw = an Index Scan on chunks_embedding, else exact; search_used = "
                      "hnsw | exact_by_planner | mixed, labelled, never discarded",
        "free_bar": {
            "F1": "recall10: gain10 = med R(B,10x) - med R(A,10x) > spread10_A = max - min of R(A,10x); spread10_B "
                  "reported",
            "F2": "p95_10x (paired): med over n of P(B,10x,n) <= med over n of P(A,10x,n), both from pair (10x, n)'s "
                  "valid window, no allowance; undecided if any 10x pair window is unconfirmed",
            "F3": "hard_1x: med H(B,1x) >= med H(A,1x)",
            "F4": "normal_1x: med N(B,1x) >= med N(A,1x)",
            "F5": "leaks: leak_rate 0 in all 12 recall passes and served_leaks 0 in every window",
            "F6": "ci_fit: L = median indexer.run seconds over the arm's valid 1x build windows (else its unconfirmed "
                  "ones, timing_status unconfirmed); r = I_ci / L_A; projected_ci = J_ci + r (L_B - L_A) <= 0.9 x 2400; "
                  "projected_baseline = J_bl + 3 r (L_B - L_A) <= 0.9 x 4500; never undecided",
            "result": "pass iff F1-F6 pass; undecided iff no clause fails and F2 is undecided; else fail",
            "ci_reference": ci,
        },
        "paid": {
            "condition": "free_bar.result == pass",
            "order": [f"{a}{n}" for a, n in PAID_ORDER],
            "seed": "before a 1x database's first paid run: secret check, uv run python -m biz.seed --seed 7 --scale 1 "
                    "in the arm worktree, role counters roles_created, stale_users_disabled, memberships_granted, "
                    "memberships_revoked all 0, then the login probe to raas; any failure exits 3",
            "commands": ["uv run python -m eval.run --model real --judge real --max-usd 1.5 --database "
                         "raas_q8_<arm>_1x_<n> --source source --run-id q8-<arm>-1x-<n>",
                         "uv run python -m agent.live_eval --max-usd 0.3"],
            "repeat_rule": "an eval.run with complete false or judge_errors > 0 is repeated once on the same build "
                           "(-r2); both kept, the repeat counts; a second such run fails M1; agent.live_eval is "
                           "never repeated",
            "leak": "after B's three runs: eval.leak_sweep --full --source-dir source on raas_q8_b_1x_1 from q8-b",
            "must_hold": {"M1": "every counted run complete with 0 judge errors",
                          "M2": "permission_denied.refused == permission_denied.n (8) in all 6 counted runs",
                          "M3": "the full sweep has leaks 0, filter_mismatches 0, recheck_failures 0",
                          "M4": "F5"},
            "must_not_drop": {"rule": "x = summary.metrics.m.overall; mean over each arm's 3 counted runs; spread_A = "
                                      "max - min of A's 3; n_m = min over A's runs of metrics.m.n; pass iff mean_B >= "
                                      "mean_A - tol",
                              "tolerances": {"D1 judge_correct": "max(spread_A, 2/n_m)",
                                             "D2 refusal_accuracy": "max(spread_A, 2/n_m)",
                                             "D3 judge_faithful": "max(spread_A, 1/n_m)"}},
            "gate_preview_paid_rule": "report-only: the 8 model-scored rules of eval/gate.yaml:39-46 with A's 3-run mean "
                                      "as base and spread_or_two_questions over A's runs, agent_controls_answered with "
                                      "one_case, and the agent must-holds for every live_eval run; any_fail reported",
            "result": "pass iff M1-M4 and D1-D3 pass",
        },
        "decision_rule": "result = pass iff free_bar.result == pass and paid.result == pass; undecided iff "
                         "free_bar.result == undecided; else fail; decision.shipped true only on pass once the ship "
                         "PR merged",
        "release_gate_rule": "a gate failure on the ship PR (anything not on infra_failure_list) closes it unmerged: "
                             "decision {shipped: false, reason: 'passed the Q8 bar, failed the release gate'}; a "
                             "match on the list gets one re-run, recorded in release_gate.infra_match; a second "
                             "failure of any kind is a gate failure",
        "ship_rule": "merge q8-s4-impl, then origin/main, into q8-s4-ship (merge commits); stop for a ruling if git "
                     "diff <base> origin/main over app agent biz eval indexer config connectors corpus tests is "
                     "non-empty; one PR to main; gate green merges with --merge; no edit to eval/gate.yaml or "
                     "eval/baseline.json",
        "post_merge_rule": "baseline.yml once on main, a rebaseline PR with new_baseline_valid true, then verify "
                           "--live; if baseline.yml or the rebaseline gate fails outside baseline_invalid and the "
                           "infrastructure list, one revert PR of the S4 merge commit; no flag flip",
        "fail_rule": "one PR without S whose file list is the fail list; q8-s4-impl pushed unmerged; no rebaseline",
        "spend": dict(SPEND),
        "disclosures": dict(DISCLOSURES),
        "questions_sha256": sha256_file(ctx.root / QUESTIONS_REL),
        "written_at": now(),
    }


def cmd_preregister(ctx: Ctx, commit_a: str, commit_b: str) -> int:
    if ctx.evidence_path.exists():
        raise Refused(f"evidence_exists: {EVIDENCE_REL} exists; the pre-registration is written once")
    h, s, base = rev(ctx.root, commit_a), rev(ctx.root, commit_b), rev(ctx.root, ctx.base_ref)
    if not (h and s and base):
        raise Refused(f"unknown commit: --commit-a {commit_a!r}, --commit-b {commit_b!r} or base {ctx.base_ref!r}")
    for arm, want in (("a", h), ("b", s)):
        wt = ctx.worktrees[arm]
        if head(wt) != want:
            raise Refused(f"arm_commit_mismatch: {ctx.rel(wt)} is at {head(wt)[:12] or 'nothing'}, not {want[:12]}")
        if not clean(wt):
            raise Refused(f"arm_dirty: {ctx.rel(wt)} has uncommitted changes")
    changed = sorted(git_out(ctx.root, "diff", "--name-only", h, s).splitlines())
    if changed != sorted(S_ALLOWLIST):
        raise Refused(f"allowlist: git diff H S --name-only is {changed}, not the nine S paths")
    unlisted = unlisted_test_hunks(h, s, ctx.root)
    if unlisted:
        raise Refused(f"test_changes_unlisted: {', '.join(unlisted)}")
    suites = {}
    for key, arm in (("H", "a"), ("S", "b")):
        rec, code = suite_run(ctx, ctx.worktrees[arm])
        suites[key] = rec
        if code == 2 and not rec["no_other_pytest"]:
            raise Refused(f"pytest_running: another pytest process runs (suite {key})")
        if code == 3:
            raise Stop(f"suite {key}: secret_match {rec['secret_match']}, login_probe {rec['login_probe']}")
        if code != 0 or rec["failed"]:
            raise Refused(f"suite_failed: suite {key} failed {rec['failed']} (exit {rec.get('exit_code')})")
    ci = ci_reference(ctx)
    catalog = ctx.catalog().prereg_catalog()
    scales = scale_facts(ctx)
    block = preregistration(ctx, base=base, h=h, s=s, suites=suites, ci=ci, catalog=catalog, scales=scales)
    ledger = ctx.root / LEDGER
    if not ledger.exists():
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.touch()
    block["spend"]["ledger_at_prereg"] = ledger_at(ledger_bytes(ctx))
    Evidence(ctx.evidence_path, {"preregistration": block, "preregistration_sha256": block_sha256(block)}).save()
    ctx.say(f"preregister: wrote {EVIDENCE_REL} (preregistration_sha256 {block_sha256(block)[:12]})")
    return 0


# --- refusal and records (§4 CLI Refusal) ---------------------------------------------------------------------
@dataclass
class PreregState:
    tag_sha: str
    block_sha256: str
    block: dict


def build_name(arm: str, scale: str, n: int) -> str:
    return f"raas_q8_{arm}_{scale}_{n}"


def pair_key(scale: str, n: int) -> str:
    return f"{scale}_{n}"


def counted_runs(data: dict, arm: str | None = None) -> list[dict]:
    runs = ((data.get("paid") or {}).get("runs")) or []
    return [r for r in runs if r.get("counted") and (arm is None or r["arm"] == arm)]


def order_error(step: str, data: dict, *, name: str | None = None, pair: tuple[str, int] | None = None) -> str | None:
    builds, recall, latency = data.get("builds") or {}, data.get("recall") or {}, data.get("latency") or {}
    all_built = all(b in builds and b in recall for b in BUILD_ORDER)
    if step == "build":
        for prev in BUILD_ORDER[:BUILD_ORDER.index(name)]:
            if prev not in builds or prev not in recall:
                return f"order: {prev} must be built and recall-scored before {name}"
    elif step == "latency":
        if not all_built:
            return "order: windows start only after all 12 builds and their recall passes"
        for prev in PAIR_ORDER[:PAIR_ORDER.index(pair)]:
            if pair_key(*prev) not in latency:
                return f"order: pair {pair_key(*prev)} runs before {pair_key(*pair)}"
    elif step == "bar":
        if not all(b in recall for b in BUILD_ORDER):
            return "order: bar needs all 12 recall passes"
        if not all(pair_key("10x", n) in latency for n in (1, 2, 3)):
            return "order: bar needs the three 10x pair windows"
    elif step in ("paid", "leak", "report"):
        if not data.get("free_bar"):
            return f"order: {step} comes after bar"
        if step != "report" and not all(pair_key(*p) in latency for p in PAIR_ORDER):
            return f"order: {step} comes after all six windows"
    return None


def prereg_state(ctx: Ctx) -> PreregState:
    """The tag on origin and its block, checked as §4 Refusal says; raises Refused naming the first failure."""
    root = ctx.root
    local = rev(root, f"refs/tags/{TAG}")
    remote_out = git(root, "ls-remote", "origin", f"refs/tags/{TAG}", f"refs/tags/{TAG}^{{}}")
    refs = dict(reversed(ln.split("\t", 1)) for ln in remote_out.stdout.splitlines() if "\t" in ln)
    remote = refs.get(f"refs/tags/{TAG}^{{}}") or refs.get(f"refs/tags/{TAG}")
    if not remote:
        raise Refused(f"{TAG} not on origin")
    if remote != local:
        raise Refused(f"{TAG} on origin ({remote[:12]}) differs from the local tag ({(local or 'missing')[:12]})")
    shown = git(root, "show", f"{local}:{EVIDENCE_REL}")
    try:
        tagged = json.loads(shown.stdout) if shown.returncode == 0 else None
    except ValueError:
        tagged = None
    if not isinstance(tagged, dict) or sorted(tagged) != ["preregistration", "preregistration_sha256"]:
        raise Refused(f"{EVIDENCE_REL} at {TAG} must hold only the block and its sha256")
    sha = block_sha256(tagged["preregistration"])
    if sha != tagged["preregistration_sha256"]:
        raise Refused(f"the block at {TAG} does not match its sha256")
    try:
        current = json.loads(ctx.evidence_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused(f"{EVIDENCE_REL} missing or unreadable") from None
    if canonical(current.get("preregistration")) != canonical(tagged["preregistration"]) \
            or current.get("preregistration_sha256") != sha:
        raise Refused(f"the working block differs from the one tagged {TAG}")
    if git(root, "merge-base", "--is-ancestor", local, "HEAD").returncode != 0:
        raise Refused(f"HEAD does not descend from {TAG}")
    dirty = git(root, "status", "--porcelain", "--", *SCRIPT_RELS)
    if dirty.returncode != 0 or dirty.stdout.strip():
        raise Refused("uncommitted changes in " + " or ".join(SCRIPT_RELS))
    return PreregState(local, sha, tagged["preregistration"])


def arm_check(ctx: Ctx, state: PreregState, arm: str) -> None:
    wt, want = ctx.worktrees[arm], state.block["arms"][ARM_KEY[arm]]["commit"]
    got = head(wt)
    if got != want:
        raise Refused(f"arm_commit_mismatch: {ctx.rel(wt)} is at {got[:12] or 'nothing'}, not {want[:12]}")
    if not clean(wt):
        raise Refused(f"arm_dirty: {ctx.rel(wt)} has uncommitted changes")


def ledger_check(ctx: Ctx) -> None:
    target = (ctx.root / LEDGER).resolve()
    for arm in ARMS:
        link = ctx.worktrees[arm] / LEDGER
        if not link.is_symlink() or link.resolve() != target:
            raise Refused(f"ledger_link: {ctx.rel(link)} does not resolve to {ctx.rel(ctx.root / LEDGER)}")


def require_prereg(ctx: Ctx, step: str, arms: tuple[str, ...] = (), **order) -> tuple[PreregState, Evidence]:
    """Every §4 refusal condition, before any database connection (exit 2)."""
    state = prereg_state(ctx)
    for arm in arms:
        arm_check(ctx, state, arm)
    ledger_check(ctx)
    ev = Evidence.load(ctx.evidence_path)
    reason = order_error(step, ev.data, **order)
    if reason:
        raise Refused(reason)
    return state, ev


def stamp(state: PreregState, record: dict) -> dict:
    return {**record, "prereg_sha": state.tag_sha, "prereg_block_sha256": state.block_sha256}


def record_run(ctx: Ctx, ev: Evidence, state: PreregState, cmd: str, args: dict, arm: str | None = None) -> None:
    ev.data.setdefault("prereg_tag", TAG)
    ev.data["prereg_sha"] = state.tag_sha
    ev.data.setdefault("runs", []).append(stamp(state, {
        "cmd": cmd, "args": args, "started_at": now(), "driver_sha": head(ctx.root),
        "arm_sha": head(ctx.worktrees[arm]) if arm else None, "script_sha256": script_sha(ctx.root)}))
    ev.save()


def run_in_arm(ctx: Ctx, state: PreregState, arm: str, cmd: list[str], extra_env: dict | None = None
               ) -> subprocess.CompletedProcess:
    arm_check(ctx, state, arm)
    return ctx.runner(cmd, child_env(ctx, extra_env), ctx.worktrees[arm])


def last_json(stdout: str | None) -> dict:
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


def self_cmd(op: str, *args: str) -> list[str]:
    return ["uv", "run", "python", "-m", "scripts.s4_ab", op, *args]


# --- build (§4 Databases and builds) ------------------------------------------------------------------------
def recipe(scale: str) -> list[tuple[str, list[str]]]:
    return [
        ("fresh_db_s", ["uv", "run", "python", "-m", "scripts.fresh_db"]),
        ("import_s", ["uv", "run", "python", "-m", "scripts.embedding_cache", "import", "--path", NPZ[scale]]),
        ("indexer_s", ["uv", "run", "python", "-m", "indexer.run", "--source", SOURCES[scale]]),
    ]


def run_recipe(ctx: Ctx, state: PreregState, arm: str, name: str, scale: str) -> dict:
    steps, indexer = {}, {}
    for key, cmd in recipe(scale):
        t0 = ctx.perf()
        res = run_in_arm(ctx, state, arm, cmd, {"DATABASE_URL": url_for(name)})
        steps[key] = round(ctx.perf() - t0, 3)
        if res.returncode != 0:
            raise Stop(f"recipe_failed: {' '.join(cmd[3:6])} exited {res.returncode} on {name}; the name is not reused")
        if key == "indexer_s":
            indexer = last_json(res.stdout)
    steps["indexer_reported_s"] = indexer.get("seconds")
    return {"steps": steps, "indexer": indexer}


def build_budget(ev: Evidence) -> loadgate.Budget:
    def persist(b: loadgate.Budget) -> None:
        ev.data["build_gate_budget"] = b.to_dict()
        ev.save()
    return loadgate.Budget.from_dict(ev.data.get("build_gate_budget"), budget_s=THRESHOLDS.total_wait_budget_s,
                                     persist=persist)


def query_budget(ctx: Ctx, ev: Evidence) -> loadgate.Budget:
    def persist(b: loadgate.Budget) -> None:
        ev.data["gate_budget"] = b.to_dict()
        ev.save()
    return loadgate.Budget.from_dict(ev.data.get("gate_budget"), budget_s=ctx.th.total_wait_budget_s, persist=persist)


def validity_failures(arm: str, scale: str, facts: dict, indexer: dict) -> list[str]:
    out = []
    if indexer.get("chunks_embedded") != 0:
        out.append(f"chunks_embedded {indexer.get('chunks_embedded')}")
    for key in ("documents", "chunks"):
        if facts[key] != EXPECTED[scale][key]:
            out.append(f"{key} {facts[key]} != {EXPECTED[scale][key]}")
    if any(facts["pending"].values()):
        out.append(f"pending journal {facts['pending']}")
    if facts["reloptions"] != RELOPTIONS[arm]:
        out.append(f"reloptions {facts['reloptions']} != {RELOPTIONS[arm]}")
    if arm == "b":
        if facts["lexeme_df_rows"] is None or facts["lexeme_df_rows"] != facts["ts_stat_rows"]:
            out.append(f"lexeme_df rows {facts['lexeme_df_rows']} != ts_stat {facts['ts_stat_rows']}")
        if facts["lexeme_df_total"] != facts["chunks"]:
            out.append(f"lexeme_df_total.n_chunks {facts['lexeme_df_total']} != count(chunks) {facts['chunks']}")
    return out


def mb(n: int | None) -> float | None:
    return round(n / 1048576.0, 1) if n is not None else None


def cmd_build(ctx: Ctx, arm: str, scale: str, n: int) -> int:
    name = build_name(arm, scale, n)
    if arm not in ARMS or scale not in SCALES or not NAME_RE.match(name):
        raise Refused(f"bad_name: {name} does not match {NAME_RE.pattern}")
    state, ev = require_prereg(ctx, "build", (arm,), name=name)
    record_run(ctx, ev, state, "build", {"arm": arm, "scale": scale, "n": n}, arm)
    if name in (ev.data.get("builds") or {}):
        if name not in (ev.data.get("recall") or {}):
            recall_pass(ctx, state, ev, arm, scale, name)
        ctx.say(f"build: {name} already built; skipped")
        return 0
    catalog = ctx.catalog()
    if not (ev.data.get("snapshot") or {}).get("before"):
        ev.data.setdefault("snapshot", {})["before"] = catalog.snapshot()
        ev.save()
    if name in catalog.databases():
        raise Refused(f"database_exists: {name}")
    free = ctx.disk_free_gb()
    if scale == "10x":
        if free < MIN_FREE_GB_10X:
            raise Refused(f"low_disk: {free} GB free on the home volume, under {MIN_FREE_GB_10X}")
        if "b_1x_1_report" not in ev.data:
            b1 = ev.data["builds"]["raas_q8_b_1x_1"]
            ev.data["b_1x_1_report"] = {"steps": b1["steps"], "timing_status": b1["timing_status"],
                                        "reported_at": now()}
            ev.save()
            ctx.say(f"build: raas_q8_b_1x_1 (m=32) took {b1['steps']} ({b1['timing_status']})")
    workers = catalog.maintenance_workers()
    budget = build_budget(ev)
    th = dataclasses.replace(ctx.th, max_wait_s=BUILD_MAX_WAIT_S)
    window: dict = {"id": f"build:{name}", "kind": "build", "name": name, "attempt": 1}
    try:
        with loadgate.gated_slot(th, "build", f"q8-build-{name}", budget, workers=workers, loadavg=ctx.loadavg,
                                 foreign=ctx.foreign, clocks=ctx.clocks, busy=ctx.busy_fn(), d=ctx.lock_dir,
                                 kill=ctx.kill) as slot:
            out = run_recipe(ctx, state, arm, name, scale)
        window.update(slot.window.record(), gate=slot.gate, lane_waits=slot.lanes, backoffs=slot.backoffs)
        timing = "valid" if window["valid"] else "unconfirmed"
    except (loadgate.GateTimeout, loadgate.GateBudgetExhausted) as exc:
        ctx.say(f"build: gate closed for {name} ({exc}); running ungated, unconfirmed")
        out = run_recipe(ctx, state, arm, name, scale)
        window.update(gate="timeout", valid=False, invalid_reason="gate_timeout", detail=str(exc))
        timing = "unconfirmed"
    ev.data.setdefault("windows", []).append(stamp(state, window))
    facts = catalog.build_facts(name, arm, ctx.root / SOURCES[scale])
    failures = validity_failures(arm, scale, facts, out["indexer"])
    lexeme = (facts.get("index_run_stats") or {}).get("lexeme_df") or out["indexer"].get("lexeme_df")
    ev.data.setdefault("builds", {})[name] = stamp(state, {
        "arm": arm, "scale": scale, "n": n, "steps": out["steps"], "window_id": window["id"],
        "timing_status": timing, "gate": window.get("gate") if window.get("gate") == "timeout" else "gated",
        "chunks_embedded": out["indexer"].get("chunks_embedded"), "cache_hits": out["indexer"].get("cache_hits"),
        "documents": facts["documents"], "chunks": facts["chunks"], "reloptions": facts["reloptions"],
        "relfilenode": facts["relfilenode"], "pending": facts["pending"],
        "sizes_mb": {"index": mb(facts["index_bytes"]), "tsv": mb(facts["tsv_bytes"]),
                     "lexeme_df": mb(facts["lexeme_df_bytes"]), "database": mb(facts["database_bytes"])},
        "lexeme_df": {"n_lexemes": (lexeme or {}).get("n_lexemes"), "n_chunks": (lexeme or {}).get("n_chunks"),
                      "seconds": (lexeme or {}).get("seconds"), "rows": facts["lexeme_df_rows"],
                      "ts_stat_rows": facts["ts_stat_rows"], "total_n_chunks": facts["lexeme_df_total"]},
        "free_gb_before": free, "valid": not failures, "failures": failures, "built_at": now()})
    ev.data.setdefault("statements", []).extend(catalog.statements)
    ev.save()
    if failures:
        raise Stop(f"build_invalid: {name}: {'; '.join(failures)}")
    ctx.say(f"build: {name} done ({timing}, indexer {out['steps']['indexer_s']} s)")
    recall_pass(ctx, state, ev, arm, scale, name)
    return 0


# --- recall pass (§4 Recall pass) ----------------------------------------------------------------------------
def gate_preview(retrieval_out: dict, baseline: dict, gate_yaml: Path) -> list[dict]:
    """The gate's retrieval regression rules, eval/baseline.json `.retrieval` as base (report-only)."""
    import yaml

    from eval import gate

    rules = yaml.safe_load(gate_yaml.read_text(encoding="utf-8"))
    out = []
    for r in rules.get("regression") or []:
        if r.get("input") != "retrieval":
            continue
        base = gate.get_path(baseline.get("retrieval"), r["path"])
        cand, n = gate.get_path(retrieval_out, r["path"]), gate.get_path(retrieval_out, r["n_path"])
        tol = gate._tolerance(r["tolerance"], n, None)
        ok = None not in (base, cand, tol) and (
            float(cand) >= float(base) - tol - EPS if r["direction"] == "drop" else float(cand) <= float(base) + tol + EPS)
        out.append({"name": r["name"], "path": r["path"], "base": base, "candidate": cand, "n": n, "tolerance": tol,
                    "direction": r["direction"], "pass": bool(ok)})
    return out


def recall_summary(data: dict) -> dict:
    o, tiers = data["metrics"]["overall"], data["metrics"].get("by_tier") or {}
    return {
        "fully_recalled": o["fully_recalled"], "hard": (tiers.get("hard") or {}).get("fully_recalled"),
        "normal": (tiers.get("normal") or {}).get("fully_recalled"), "mrr": o["mrr"], "recall_at_k": o["recall_at_k"],
        "hard_recall_at_k": (tiers.get("hard") or {}).get("recall_at_k"), "n_answerable": o.get("n_answerable"),
        "leak_rate": o["leak_rate"], "vector_generic_plans": data.get("vector_generic_plans"),
        "second_hop": data.get("second_hop"), "mode": data.get("mode"), "k": data.get("k"),
        "per_question": [{"question_id": q["question_id"], "fully_recalled": q["fully_recalled"],
                          "retrieved_chunk_ids": q["retrieved_chunk_ids"]} for q in data.get("questions") or []],
    }


def recall_pass(ctx: Ctx, state: PreregState, ev: Evidence, arm: str, scale: str, name: str) -> None:
    out_rel = f"{RUNS_REL}/retrieval-{name}.json"
    (ctx.root / RUNS_REL).mkdir(parents=True, exist_ok=True)
    cmd = ["uv", "run", "python", "-m", "eval.retrieval", "--database", name, "--source", SOURCES[scale],
           "--out", str(ctx.root / out_rel)]
    res = run_in_arm(ctx, state, arm, cmd, {"DATABASE_URL": url_for(name)})
    if res.returncode != 0:
        raise RuntimeError(f"eval.retrieval exited {res.returncode} on {name}")
    data = json.loads((ctx.root / out_rel).read_text(encoding="utf-8"))
    rec = {**recall_summary(data), "path": out_rel}
    violations = []
    if data.get("second_hop") is not True:
        violations.append(f"second_hop {data.get('second_hop')!r}")
    if data.get("vector_generic_plans") != 0:
        violations.append(f"vector_generic_plans {data.get('vector_generic_plans')!r}")
    if arm == "b" and not violations:
        res = run_in_arm(ctx, state, "b", self_cmd("_s3eq", "--database", name, "--scale", scale),
                         {"DATABASE_URL": url_for(name)})
        if res.returncode != 0:
            raise RuntimeError(f"_s3eq exited {res.returncode} on {name}")
        child = last_json(res.stdout)
        rec["s3_equivalence"], rec["keyword_empty"] = child.get("s3_equivalence"), child.get("keyword_empty")
        if scale == "1x":
            baseline = json.loads((ctx.root / BASELINE_REL).read_text(encoding="utf-8"))
            rec["gate_preview"] = {"report_only": True,
                                   "rules": gate_preview(data, baseline, ctx.root / GATE_YAML_REL)}
    rec["violations"] = violations
    ev.data.setdefault("recall", {})[name] = stamp(state, rec)
    ev.save()
    if violations:
        raise Stop(f"recall_protocol: {name}: {'; '.join(violations)}")
    ctx.say(f"recall: {name} fully_recalled {rec['fully_recalled']} (hard {rec['hard']}, normal {rec['normal']})")


def s3_equivalence(conn, questions: list[dict], shipped: Callable, s3: Callable, principals: Callable,
                   candidates: int = CANDIDATES, exclude_superseded: bool = True) -> dict:
    differing = []
    for q in questions:
        p = principals(conn, q["asker"])
        a = shipped(conn, p, q["question"], candidates, exclude_superseded, True)
        b = s3(conn, p, q["question"], candidates, exclude_superseded, True)
        if list(a) != list(b):
            differing.append(q["id"])
    return {"n": len(questions), "n_identical": len(questions) - len(differing), "differing": differing}


def keyword_empty(conn, questions: list[dict], kept: Callable) -> dict:
    """Questions whose bounded lexeme set holds no lexeme with df > 0; `kept(conn, text)` -> [(lexeme, ndoc)]."""
    ids = [q["id"] for q in questions if not any(ndoc > 0 for _, ndoc in kept(conn, q["question"]))]
    return {"n": len(ids), "question_ids": ids}


def bounded_kept(retrieval_mod, bounded: dict) -> Callable:
    """The shipped bounded rule's kept lexemes with their df, read through arm B's `BOUNDED_LEXEMES_SQL`."""
    def kept(conn, text: str) -> list[tuple[str, int]]:
        rows = conn.execute(retrieval_mod.BOUNDED_LEXEMES_SQL, (text,)).fetchall()
        df = {r[0]: int(r[1]) for r in rows}
        return [(lx, df[lx]) for lx in retrieval_mod._bounded_lexemes(rows, float(bounded["max_df_share"]),
                                                                       int(bounded["fallback_n"]))]
    return kept


def child_s3eq(database: str, scale: str) -> int:
    from app import retrieval
    from app.principals import effective_principals
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)
    raw = db.connect(url_for(database), autocommit=True)
    with LoggedConnection(raw, database) as conn:
        conn.execute("SET plan_cache_mode = force_custom_plan")
        s3 = attrib.s3_keyword_ranker(*attrib.lexeme_df(conn))
        out = s3_equivalence(conn, questions, retrieval._keyword_ranker, s3, effective_principals,
                             int(config.get("retrieval.candidates", CANDIDATES)),
                             bool(config.get("retrieval.exclude_superseded", True)))
        empty = keyword_empty(conn, questions, bounded_kept(retrieval, config.get("retrieval.keyword.bounded")))
    print(json.dumps({"s3_equivalence": out, "keyword_empty": empty, "database": database, "scale": scale}))
    return 0


# --- latency workers (§4 Latency window) --------------------------------------------------------------------
class WorkerServer:
    """The `_worker` child's protocol: one JSON command per line in, one JSON reply per line out."""

    def __init__(self, arm: str, connect: Callable[[], Any], search: Callable, questions: list[dict], source: str,
                 lexeme_sql: str, clock: Callable[[], float] = time.perf_counter):
        self.arm, self._connect, self.search = arm, connect, search
        self.questions, self.source, self.lexeme_sql, self.clock = questions, source, lexeme_sql, clock
        self.conn = None

    def _pass(self) -> list[dict]:
        calls = []
        for i, q in enumerate(self.questions):
            t0 = self.clock()
            res = self.search(q["asker"], q["question"], conn=self.conn, source_dir=self.source)
            ms = (self.clock() - t0) * 1000
            calls.append({"q": i, "ms": round(ms, 3), "fired": bool(res.fired), "n_added": len(res.added),
                          "docs": list(dict.fromkeys(h.doc_id for h in res.kept))})
        return calls

    def _state(self) -> dict:
        return {"relfilenode": relfilenode(self.conn), "table_stats": table_stats(self.conn)}

    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "open":
            if self.conn is not None:
                self.conn.close()
            self.conn = self._connect()
            self.conn.execute("SET plan_cache_mode = force_custom_plan")
            return self._state()
        if cmd == "warmup":
            return {"n": len(self._pass())}
        if cmd == "pass":
            return {"calls": self._pass()}
        if cmd == "lexeme":
            ms = []
            for q in self.questions:
                t0 = self.clock()
                self.conn.execute(self.lexeme_sql, (q["question"],)).fetchall()
                ms.append(round((self.clock() - t0) * 1000, 4))
            return {"ms": ms}
        if cmd == "stats":
            plans = int(self.conn.execute(GENERIC_PLANS_SQL).fetchone()[0])
            return {"generic_plans": plans, **self._state(), "statement_counts": dict(getattr(self.conn, "counts", {}))}
        if cmd == "close":
            if self.conn is not None:
                self.conn.close()
                self.conn = None
            return {"closed": True}
        raise ValueError(f"unknown worker command {cmd!r}")

    def serve(self, stdin, stdout) -> None:
        for line in stdin:
            if not line.strip():
                continue
            msg = json.loads(line)
            try:
                reply = self.handle(msg)
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
            if msg.get("cmd") == "close":
                return


def child_worker(arm: str, database: str, scale: str) -> int:
    from app import retrieval
    from app import second_hop as hop
    from eval.common import load_questions

    lexeme_sql = retrieval.BOUNDED_LEXEMES_SQL if arm == "b" else retrieval.LEXEMES_SQL
    questions = load_questions(ROOT / QUESTIONS_REL)

    def connect():
        return LoggedConnection(db.connect(url_for(database), autocommit=True), database)

    WorkerServer(arm, connect, hop.search, questions, str(ROOT / SOURCES[scale]), lexeme_sql).serve(sys.stdin,
                                                                                                    sys.stdout)
    return 0


class WorkerError(RuntimeError):
    pass


class ProcWorker:
    """The driver's end of one `_worker` child: send one command, wait for its reply."""

    def __init__(self, cmd: list[str], cwd: Path, env: dict):
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     bufsize=1)

    def request(self, msg: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise WorkerError(f"worker exited ({self.proc.poll()}) during {msg.get('cmd')}")
            if line.lstrip().startswith("{"):
                reply = json.loads(line)
                if "error" in reply:
                    raise WorkerError(reply["error"])
                return reply

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.request({"cmd": "close"})
        with contextlib.suppress(Exception):
            self.proc.wait(timeout=30)


# Runs the arm's own `_worker` (H's module, imported from the arm worktree) with this driver's GENERIC_PLANS_SQL.
WORKER_SHIM = "\n".join([
    "import sys",
    "from pathlib import Path",
    "import scripts.s4_ab as m",
    "if Path(m.__file__).resolve() != (Path.cwd() / 'scripts/s4_ab.py').resolve():",
    "    sys.exit(3)",
    f"m.GENERIC_PLANS_SQL = {GENERIC_PLANS_SQL!r}",
    "sys.exit(m.main(['_worker', *sys.argv[1:]]))",
]) + "\n"
WORKER_SHIM_SHA256 = hashlib.sha256(WORKER_SHIM.encode("utf-8")).hexdigest()


def proc_worker(ctx: Ctx, arm: str, database: str, scale: str) -> ProcWorker:
    return ProcWorker(["uv", "run", "python", "-c", WORKER_SHIM, "--arm", arm, "--database", database,
                       "--scale", scale],
                      ctx.worktrees[arm], child_env(ctx, {"DATABASE_URL": url_for(database)}))


def arm_script_blobs(ctx: Ctx, state: PreregState, arms: tuple[str, ...] = ARMS) -> dict:
    """{A, B}: `git hash-object` of each arm's `scripts/s4_ab.py` (the module the shim imports); Refused unless H's."""
    rel = SCRIPT_RELS[0]
    want = git_out(ctx.root, "rev-parse", f"{state.block['arms']['A']['commit']}:{rel}")
    out = {}
    for arm in arms:
        got = git_out(ctx.worktrees[arm], "hash-object", rel)
        if not want or got != want:
            raise Refused(f"arm_script_blob: {ctx.rel(ctx.worktrees[arm])}/{rel} is {got[:12] or 'missing'}, not "
                          f"H's {want[:12] or 'missing'}")
        out[ARM_KEY[arm]] = got
    return out


def worker_provenance(blobs: dict) -> dict:
    return {"generic_plans_rule": GENERIC_PLANS_RULE, "worker_shim_sha256": WORKER_SHIM_SHA256,
            "arm_script_blob": dict(blobs)}


def run_window(workers: dict, n: int) -> dict:
    """The §4 sequence inside one gated window; exactly one command is in flight at a time."""
    start = {arm: workers[arm].request({"cmd": "open"}) for arm in ARMS}
    for arm in ARMS:
        workers[arm].request({"cmd": "warmup"})
    passes: dict[str, list] = {"a": [], "b": []}
    for letter in PASS_ORDER[n]:
        arm = letter.lower()
        passes[arm].append(workers[arm].request({"cmd": "pass"})["calls"])
    lexeme: dict[str, list] = {"a": [], "b": []}
    for _ in range(LEXEME_ROUNDS):
        for arm in ARMS:
            lexeme[arm].extend(workers[arm].request({"cmd": "lexeme"})["ms"])
    end = {arm: workers[arm].request({"cmd": "stats"}) for arm in ARMS}
    return {"start": start, "end": end, "passes": passes, "lexeme_ms": lexeme}


def window_invalid(result: dict) -> str | None:
    """generic plans, a changed relfilenode, or a changed autovacuum/autoanalyze counter in either database."""
    for arm in ARMS:
        if result["end"][arm].get("generic_plans"):
            return "generic_plans"
    for arm in ARMS:
        if result["start"][arm].get("relfilenode") != result["end"][arm].get("relfilenode"):
            return "relfilenode"
    for arm in ARMS:
        s, e = result["start"][arm]["table_stats"], result["end"][arm]["table_stats"]
        if any(s.get(k) != e.get(k) for k in AUTOVACUUM_FIELDS):
            return "autovacuum"
    return None


def served_leaks(passes: list[list[dict]], questions: list[dict], truth) -> int:
    return sum(1 for calls in passes for c in calls
               if any(not truth.can_open(questions[c["q"]]["asker"], d) for d in c["docs"]))


def arm_figures(passes: list[list[dict]], lexeme_ms: list[float]) -> dict:
    calls = [c for p in passes for c in p]
    ms = [c["ms"] for c in calls]
    fired_by_q: dict[int, set] = {}
    for c in calls:
        fired_by_q.setdefault(c["q"], set()).add(c["fired"])
    first = passes[0] if passes else []
    return {
        "n_calls": len(calls), "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95),
        "p95_fired_ms": pct([c["ms"] for c in calls if c["fired"]], 95),
        "p95_not_fired_ms": pct([c["ms"] for c in calls if not c["fired"]], 95),
        "fired_rate": round(sum(c["fired"] for c in first) / len(first), 4) if first else None,
        "fired_unstable": sum(1 for v in fired_by_q.values() if len(v) > 1),
        "lexeme_lookup_ms": {"p50": pct(lexeme_ms, 50), "p95": pct(lexeme_ms, 95), "n": len(lexeme_ms)},
    }


# --- window gating, `latency` (§3 Load gate, §4 Latency window) ---------------------------------------------
def wait_autovacuum(ctx: Ctx, catalog, names: list[str], budget: loadgate.Budget, max_wait_s: float) -> dict:
    clock = ctx.clocks
    if budget.exhausted:
        raise loadgate.GateBudgetExhausted(f"gate-wait budget of {budget.budget_s:.0f} s spent")
    t0 = clock.mono()
    while True:
        active = catalog.autovacuum_active(names)
        if not active:
            return {"autovacuum_wait_s": round(clock.mono() - t0, 1), "checked_at": loadgate.iso(clock.wall())}
        elapsed = clock.mono() - t0
        if elapsed >= max_wait_s:
            raise loadgate.GateTimeout(f"autovacuum active on {active} for {elapsed:.0f} s")
        if budget.exhausted:
            raise loadgate.GateBudgetExhausted(f"autovacuum on {active} with the gate-wait budget spent")
        step = max(0.0, min(ctx.th.poll_s, budget.remaining, max_wait_s - elapsed))
        before = clock.mono()
        clock.sleep(step)
        budget.add(clock.mono() - before, clock.wall)


def gated_pair(ctx: Ctx, ev: Evidence, catalog, workers: dict, scale: str, n: int) -> dict:
    """Up to `attempts` attempts: autovacuum wait, then `gated_slot`, then the window; `run_gated`'s semantics."""
    names = [build_name(a, scale, n) for a in ARMS]
    budget = query_budget(ctx, ev)
    attempts: list[dict] = []
    av_total = 0.0
    for k in range(1, ctx.th.attempts + 1):
        wid = f"{pair_key(scale, n)}#{k}"
        try:
            av = wait_autovacuum(ctx, catalog, names, budget, ctx.th.max_wait_s)
        except loadgate.GateBudgetExhausted:
            return {"attempts": attempts, "status": "unconfirmed", "reason": "gate_budget", "valid_attempt": None,
                    "autovacuum_wait_s": round(av_total, 1)}
        except loadgate.GateTimeout as exc:
            av_total += ctx.th.max_wait_s
            attempts.append({"attempt": k, "id": wid, "window": None, "result": None, "valid": False,
                             "invalid_reason": "gate_timeout", "detail": str(exc)})
            continue
        av_total += av["autovacuum_wait_s"]
        th = dataclasses.replace(ctx.th, max_wait_s=max(0.0, ctx.th.max_wait_s - av["autovacuum_wait_s"]))
        base_busy = ctx.busy_fn()

        def busy() -> list[str]:
            return [*base_busy(), *(f"autovacuum:{d}" for d in catalog.autovacuum_active(names))]

        try:
            with loadgate.gated_slot(th, "query", f"q8-{wid}", budget, loadavg=ctx.loadavg, foreign=ctx.foreign,
                                     clocks=ctx.clocks, busy=busy, d=ctx.lock_dir, kill=ctx.kill) as slot:
                result = run_window(workers, n)
        except loadgate.GateBudgetExhausted:
            return {"attempts": attempts, "status": "unconfirmed", "reason": "gate_budget", "valid_attempt": None,
                    "autovacuum_wait_s": round(av_total, 1)}
        except loadgate.GateTimeout as exc:
            attempts.append({"attempt": k, "id": wid, "window": None, "result": None, "valid": False,
                             "invalid_reason": "gate_timeout", "detail": str(exc), "autovacuum": av})
            continue
        record = slot.window.record()
        record.update(gate=slot.gate, lane_waits=slot.lanes, backoffs=slot.backoffs, autovacuum=av)
        reason = record["invalid_reason"] or window_invalid(result)
        record["valid"], record["invalid_reason"] = reason is None, reason
        attempts.append({"attempt": k, "id": wid, "window": record, "result": result, "valid": reason is None,
                         "invalid_reason": reason})
        if reason is None:
            return {"attempts": attempts, "status": "valid", "reason": None, "valid_attempt": k,
                    "autovacuum_wait_s": round(av_total, 1)}
    return {"attempts": attempts, "status": "unconfirmed", "reason": "attempts", "valid_attempt": None,
            "autovacuum_wait_s": round(av_total, 1)}


def plan_check_child(ctx: Ctx, state: PreregState, arm: str, database: str, scale: str) -> dict:
    res = run_in_arm(ctx, state, arm, self_cmd("_plancheck", "--database", database, "--scale", scale),
                     {"DATABASE_URL": url_for(database)})
    if res.returncode != 0:
        raise RuntimeError(f"_plancheck exited {res.returncode} on {database}")
    return last_json(res.stdout)


def load_questions(ctx: Ctx) -> list[dict]:
    from eval.common import load_questions as load

    return load(ctx.root / QUESTIONS_REL)


def truth_for(ctx: Ctx, scale: str):
    if ctx.truth_factory is not None:
        return ctx.truth_factory(scale)
    from eval.common import SourceTruth

    return SourceTruth(ctx.root / SOURCES[scale])


def cmd_latency(ctx: Ctx, scale: str, n: int) -> int:
    if scale not in SCALES or n not in (1, 2, 3):
        raise Refused(f"bad_name: pair {scale} {n}")
    key = pair_key(scale, n)
    state, ev = require_prereg(ctx, "latency", ARMS, pair=(scale, n))
    worker = worker_provenance(arm_script_blobs(ctx, state))
    record_run(ctx, ev, state, "latency", {"scale": scale, "n": n})
    if key in (ev.data.get("latency") or {}):
        ctx.say(f"latency: {key} already recorded; skipped")
        return 0
    catalog = ctx.catalog()
    questions = load_questions(ctx)
    truth = truth_for(ctx, scale)
    names = {a: build_name(a, scale, n) for a in ARMS}
    factory = ctx.worker_factory or proc_worker
    for arm in ARMS:
        arm_check(ctx, state, arm)
    workers = {arm: factory(ctx, arm, names[arm], scale) for arm in ARMS}
    try:
        out = gated_pair(ctx, ev, catalog, workers, scale, n)
    finally:
        for w in workers.values():
            w.close()
    window_ids, calls_dump = [], {}
    leaks = {"a": 0, "b": 0}
    for att in out["attempts"]:
        window_ids.append(att["id"])
        if att["result"] is not None:
            for arm in ARMS:
                leaks[arm] += served_leaks(att["result"]["passes"][arm], questions, truth)
            calls_dump[att["id"]] = att["result"]["passes"]
    valid = out["status"] == "valid"
    final = next((a for a in out["attempts"] if a["valid"]), None)
    rec: dict = {"window_ids": window_ids, "latency_status": "valid" if valid else "unconfirmed",
                 "reason": out["reason"], "attempts": len(out["attempts"]), "valid_attempt": out["valid_attempt"],
                 "pass_order": PASS_ORDER[n], "autovacuum_wait_s": out["autovacuum_wait_s"],
                 "calls_path": f"{RUNS_REL}/latency-{key}.json", **worker}
    for arm in ARMS:
        a: dict = {"database": names[arm], "served_leaks": leaks[arm]}
        if final is not None:
            res = final["result"]
            a.update(arm_figures(res["passes"][arm], res["lexeme_ms"][arm]),
                     generic_plans=res["end"][arm]["generic_plans"], relfilenode=res["end"][arm]["relfilenode"],
                     table_stats={"window_start": res["start"][arm]["table_stats"],
                                  "window_end": res["end"][arm]["table_stats"]})
        else:
            a.update({k: None for k in ("p50_ms", "p95_ms", "p95_fired_ms", "p95_not_fired_ms", "fired_rate",
                                        "fired_unstable", "lexeme_lookup_ms", "generic_plans", "relfilenode")},
                     table_stats={"window_start": None, "window_end": None})
        pc = plan_check_child(ctx, state, arm, names[arm], scale)
        a["table_stats"]["plan_check"] = pc.get("table_stats")
        a["plan_check"] = pc.get("plan_check")
        a["search_used"] = pc.get("search_used")
        rec[ARM_KEY[arm]] = a
    rec["p95_diff_ms"] = (round(rec["B"]["p95_ms"] - rec["A"]["p95_ms"], 3)
                          if valid and rec["A"]["p95_ms"] is not None and rec["B"]["p95_ms"] is not None else None)
    write_json_atomic(ctx.root / rec["calls_path"], calls_dump)
    windows = [{"id": att["id"], "attempt": att["attempt"], "valid": att["valid"],
                "invalid_reason": att["invalid_reason"], **(att["window"] or {}), "detail": att.get("detail")}
               for att in out["attempts"]]
    final_window = (final or {}).get("window") or {}
    ev.data.setdefault("windows", []).append(stamp(state, {
        **final_window, "id": key, "kind": "query", "name": f"{names['a']}+{names['b']}",
        "attempt": out["valid_attempt"], "thresholds": ctx.th.as_dict(), "limit_1m": ctx.th.limit_1m("query"),
        "valid": valid, "status": rec["latency_status"], "reason": out["reason"], "attempts": windows, **worker}))
    if not valid:
        budget = query_budget(ctx, ev)
        if out["reason"] == "gate_budget":
            budget.mark_unconfirmed(key)
    ev.data.setdefault("latency", {})[key] = stamp(state, rec)
    ev.data.setdefault("statements", []).extend(catalog.statements)
    ev.save()
    ctx.say(f"latency: {key} {rec['latency_status']} after {rec['attempts']} attempt(s); p95 A {rec['A']['p95_ms']} "
            f"B {rec['B']['p95_ms']}")
    return 0


# --- plan check (§4 Plan check) -----------------------------------------------------------------------------
def classify_explain(plan: Any) -> str:
    """`hnsw` for an Index Scan on chunks_embedding anywhere in the plan, else `exact`."""
    try:
        nodes = attrib.plan_nodes(plan)
    except (AttributeError, TypeError, IndexError):
        return "exact"
    for node in nodes:
        if isinstance(node, dict) and "Index Scan" in str(node.get("Node Type", "")) \
                and node.get("Index Name") == "chunks_embedding":
            return "hnsw"
    return "exact"


def search_used(plan_check: dict) -> str:
    hnsw = sum(plan_check[h]["n_hnsw"] for h in ("first", "second"))
    total = hnsw + sum(plan_check[h]["n_exact"] for h in ("first", "second"))
    if total and hnsw == total:
        return "hnsw"
    return "exact_by_planner" if hnsw == 0 else "mixed"


@contextlib.contextmanager
def recording_vector_ranker(retrieval_mod, calls: list):
    """Wrap `_vector_ranker` (positional pass-through) to record each call's inputs; restored on exit."""
    original = retrieval_mod._vector_ranker

    def wrapped(*args, **kwargs):
        calls.append({"principals": list(args[1]), "query": args[2], "candidates": int(args[3]),
                      "exclude_superseded": bool(args[4])})
        return original(*args, **kwargs)

    retrieval_mod._vector_ranker = wrapped
    try:
        yield
    finally:
        retrieval_mod._vector_ranker = original


def plan_check(conn, questions: list[dict], source: str, search: Callable, retrieval_mod, explain: Callable) -> dict:
    """Each question once through `search`; every recorded vector call EXPLAINed and classified per hop."""
    out = {"first": {"n_hnsw": 0, "n_exact": 0}, "second": {"n_hnsw": 0, "n_exact": 0}}
    for q in questions:
        calls: list[dict] = []
        with recording_vector_ranker(retrieval_mod, calls):
            search(q["asker"], q["question"], conn=conn, source_dir=source)
        for i, call in enumerate(calls[:2]):
            kind = classify_explain(explain(conn, call))
            out["first" if i == 0 else "second"]["n_hnsw" if kind == "hnsw" else "n_exact"] += 1
    return out


def explain_vector(conn, call: dict):
    from app import embed, retrieval

    where, params = retrieval.acl_where(call["principals"], call["exclude_superseded"])
    qvec = embed.get_embedder().embed([call["query"]])[0]
    params = {**params, "qvec": retrieval._vector_literal(qvec), "candidates": call["candidates"]}
    with conn.transaction():
        retrieval._vector_settings(conn, call["candidates"])
        return conn.execute("EXPLAIN (FORMAT JSON) " + retrieval.VECTOR_SQL.format(where=where), params).fetchone()[0]


def child_plancheck(database: str, scale: str) -> int:
    from app import retrieval
    from app import second_hop as hop
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)
    with LoggedConnection(db.connect(url_for(database), autocommit=True), database) as conn:
        conn.execute("SET plan_cache_mode = force_custom_plan")
        stats = table_stats(conn)
        pc = plan_check(conn, questions, str(ROOT / SOURCES[scale]), hop.search, retrieval, explain_vector)
    print(json.dumps({"database": database, "table_stats": stats, "plan_check": pc, "search_used": search_used(pc)}))
    return 0


# --- free bar (§4 Free bar) --------------------------------------------------------------------------------
def clause(value: Any, ok: bool | None, **extra) -> dict:
    return {"value": value, "pass": ok, **extra}


def ci_fit(data: dict) -> dict:
    ref = data["preregistration"]["free_bar"]["ci_reference"]
    d = derive_ci(ref["raw"])
    L, status = {}, {}
    for arm in ARMS:
        builds = [b for b in (data.get("builds") or {}).values() if b["arm"] == arm and b["scale"] == "1x"]
        valid = [b["steps"]["indexer_s"] for b in builds if b["timing_status"] == "valid"]
        unconfirmed = [b["steps"]["indexer_s"] for b in builds if b["timing_status"] != "valid"]
        L[arm], status[arm] = (median(valid), "valid") if valid else (median(unconfirmed), "unconfirmed")
    r = d["ci_indexer_s"] / L["a"]
    delta = L["b"] - L["a"]
    projected_ci = d["ci_job_s"] + r * delta
    projected_bl = d["baseline_job_s"] + 3 * r * delta
    limit_ci, limit_bl = ref["margin"] * ref["limits_s"]["ci"], ref["margin"] * ref["limits_s"]["baseline"]
    tenx = {ARM_KEY[a]: median([b["steps"]["indexer_s"] for b in (data.get("builds") or {}).values()
                                if b["arm"] == a and b["scale"] == "10x"] or [None]) for a in ARMS}
    value = {"L_A": L["a"], "L_B": L["b"], "timing_status": {ARM_KEY[a]: status[a] for a in ARMS},
             "r": round(r, 6), "J_ci": d["ci_job_s"], "I_ci": d["ci_indexer_s"], "J_bl": d["baseline_job_s"],
             "projected_ci_s": round(projected_ci, 3), "projected_baseline_s": round(projected_bl, 3),
             "limit_ci_s": limit_ci, "limit_baseline_s": limit_bl,
             "build_10x_indexer_s": {**tenx, "label": "no workflow builds 10x"}}
    return clause(value, projected_ci <= limit_ci + EPS and projected_bl <= limit_bl + EPS)


def free_bar(data: dict) -> dict:
    recall, latency = data["recall"], data.get("latency") or {}

    def col(arm: str, scale: str, field: str) -> list:
        return [recall[build_name(arm, scale, n)][field] for n in (1, 2, 3)]

    clauses: dict = {}
    ra, rb = col("a", "10x", "fully_recalled"), col("b", "10x", "fully_recalled")
    gain = median(rb) - median(ra)
    clauses["F1"] = clause({"med_A": median(ra), "med_B": median(rb), "gain10": gain, "spread10_A": spread(ra),
                            "spread10_B": spread(rb), "R_A": ra, "R_B": rb}, gain > spread(ra))
    recs = [latency.get(pair_key("10x", n)) or {} for n in (1, 2, 3)]
    unconfirmed = [n for n, r in zip((1, 2, 3), recs) if r.get("latency_status") != "valid"]
    pa = [r.get("A", {}).get("p95_ms") for r in recs]
    pb = [r.get("B", {}).get("p95_ms") for r in recs]
    if unconfirmed:
        clauses["F2"] = clause({"P_A": pa, "P_B": pb, "unconfirmed_pairs": unconfirmed}, None, undecided=True)
    else:
        clauses["F2"] = clause({"P_A": pa, "P_B": pb, "med_A": median(pa), "med_B": median(pb),
                                "diffs_ms": [round(b - a, 3) for a, b in zip(pa, pb)]}, median(pb) <= median(pa))
    ha, hb = col("a", "1x", "hard"), col("b", "1x", "hard")
    clauses["F3"] = clause({"med_A": median(ha), "med_B": median(hb), "H_A": ha, "H_B": hb}, median(hb) >= median(ha))
    na, nb = col("a", "1x", "normal"), col("b", "1x", "normal")
    clauses["F4"] = clause({"med_A": median(na), "med_B": median(nb), "N_A": na, "N_B": nb}, median(nb) >= median(na))
    leak_rates = {b: recall[b]["leak_rate"] for b in BUILD_ORDER}
    served = {k: {ARM_KEY[a]: (v.get(ARM_KEY[a]) or {}).get("served_leaks") for a in ARMS} for k, v in latency.items()}
    clauses["F5"] = clause({"leak_rate_nonzero": sorted(b for b, x in leak_rates.items() if x != 0),
                            "served_leaks": served},
                           all(x == 0 for x in leak_rates.values())
                           and all(v == 0 for s in served.values() for v in s.values()))
    clauses["F6"] = ci_fit(data)
    failing = [CLAUSE_NAMES[c] for c, v in clauses.items() if v["pass"] is False]
    result = "fail" if failing else ("undecided" if clauses["F2"]["pass"] is None else "pass")
    spreads = {"10x": {"A": spread(ra), "B": spread(rb)},
               "1x": {ARM_KEY[a]: {f: spread(col(a, "1x", k)) for f, k in
                                   (("R", "fully_recalled"), ("H", "hard"), ("N", "normal"))} for a in ARMS}}
    return {"clauses": clauses, "spreads": spreads, "result": result, "failing": failing}


def cmd_bar(ctx: Ctx) -> int:
    state, ev = require_prereg(ctx, "bar")
    record_run(ctx, ev, state, "bar", {})
    if ev.data.get("free_bar"):
        ctx.say("bar: already computed; skipped")
        return 0
    ev.data["free_bar"] = stamp(state, free_bar(ev.data))
    ev.save()
    ctx.say(f"bar: {ev.data['free_bar']['result']} (failing {ev.data['free_bar']['failing']})")
    return 0


# --- paid stage (§4 Paid stage) ----------------------------------------------------------------------------
def ledger_bytes(ctx: Ctx) -> bytes:
    path = ctx.root / LEDGER
    return path.read_bytes() if path.exists() else b""


def ledger_offset(ctx: Ctx) -> int:
    path = ctx.root / LEDGER
    return path.stat().st_size if path.exists() else 0


def ledger_sum(raw: bytes) -> tuple[int, float]:
    """(complete lines, their summed `usd`); bytes after the last newline are not a line."""
    lines = raw.split(b"\n")[:-1]
    usd = 0.0
    for line in lines:
        with contextlib.suppress(ValueError, AttributeError, TypeError):
            usd += float(json.loads(line).get("usd") or 0)
    return len(lines), round(usd, 8)


def ledger_span(raw: bytes, start: int, end: int) -> dict:
    lines, usd = ledger_sum(raw[start:end])
    return {"start": start, "end": end, "lines": lines, "usd": usd}


def ledger_at(raw: bytes) -> dict:
    lines, usd = ledger_sum(raw)
    return {"bytes": len(raw), "lines": lines, "usd": usd}


def spanned(ctx: Ctx, call: Callable[[], Any]) -> tuple[Any, dict]:
    """`call()` and the ledger span it wrote, from byte offsets read immediately before and after it."""
    start = ledger_offset(ctx)
    out = call()
    end = ledger_offset(ctx)
    return out, ledger_span(ledger_bytes(ctx), start, end)


def on_line_boundary(raw: bytes, offset: int) -> bool:
    return offset == 0 or (0 < offset <= len(raw) and raw[offset - 1:offset] == b"\n")


def paid_spans(data: dict) -> list[tuple[str, dict]]:
    """Every paid record's ledger span, in record order."""
    paid = data.get("paid") or {}
    out = []
    for i, r in enumerate(paid.get("runs") or []):
        for kind in ("eval", "agent"):
            span = (r.get("ledger") or {}).get(kind)
            if span is not None:
                out.append((f"paid.runs[{i}].ledger.{kind}", span))
    leak = ((paid.get("leak_full") or {}).get("ledger") or {}).get("leak")
    if leak is not None:
        out.append(("paid.leak_full.ledger.leak", leak))
    return out


def spend_record(data: dict, raw: bytes, at_report: dict) -> dict:
    """`spend`: per-run span usd, their total, and the foreign gaps between prereg, the spans and report."""
    at_prereg = data["preregistration"]["spend"]["ledger_at_prereg"]
    spans = [s for _, s in paid_spans(data)]
    cursor, foreign = at_prereg["bytes"], []
    for start, end in [(s["start"], s["end"]) for s in spans] + [(at_report["bytes"], at_report["bytes"])]:
        if start > cursor:
            foreign.append(ledger_span(raw, cursor, start))
        cursor = max(cursor, end)
    runs = (data.get("paid") or {}).get("runs") or []
    return {"per_run": {r["run_id"]: {"eval_usd": ((r.get("ledger") or {}).get("eval") or {}).get("usd"),
                                      "agent_usd": ((r.get("ledger") or {}).get("agent") or {}).get("usd")}
                        for r in runs},
            "total_usd": round(sum(s["usd"] for s in spans), 8),
            "foreign": {"spans": foreign, "usd": round(sum(f["usd"] for f in foreign), 8)},
            "ledger_at_prereg": at_prereg, "ledger_at_report": at_report,
            "planned_usd": SPEND["planned_usd"], "worst_case_usd": SPEND["worst_case_usd"]}


def foreign_sentence(spend: dict | None) -> str | None:
    foreign = (spend or {}).get("foreign") or {}
    if not foreign.get("usd"):
        return None
    lines = sum(s["lines"] for s in foreign["spans"])
    return (f"The cost ledger also holds USD {foreign['usd']} in {lines} lines written outside the paid runs "
            f"between preregister and report (spend.foreign).")


def seed(ctx: Ctx, state: PreregState, ev: Evidence, arm: str, database: str) -> dict:
    """biz.seed on a 1x database before its first paid run: secret check, zero role changes, login probe (exit 3)."""
    match = secret_match(ctx.worktrees[arm])
    rec: dict = {"database": database, "arm": arm, "secret_match": match, "role_stats": None, "login_probe": None,
                 "seconds": None}
    seeding = ev.data.setdefault("paid", {}).setdefault("seeding", [])
    if not match:
        seeding.append(stamp(state, rec))
        ev.save()
        raise Stop(f"secret_mismatch: {ctx.rel(ctx.worktrees[arm])} RAAS_SQL_SECRET differs; biz.seed not run")
    t0 = ctx.perf()
    res = run_in_arm(ctx, state, arm, ["uv", "run", "python", "-m", "biz.seed", "--seed", "7", "--scale", "1"],
                     {"DATABASE_URL": url_for(database)})
    rec["seconds"] = round(ctx.perf() - t0, 2)
    out = last_json(res.stdout)
    rec["role_stats"] = {k: out.get(k) for k in (*ROLE_COUNTERS, "users", "groups")}
    rec["exit_code"] = res.returncode
    changed = [k for k in ROLE_COUNTERS if rec["role_stats"][k] != 0]
    if res.returncode != 0 or changed:
        seeding.append(stamp(state, rec))
        ev.save()
        raise Stop(f"role_change: biz.seed on {database} exited {res.returncode}, changed {changed}")
    rec["login_probe"] = ctx.probe()
    seeding.append(stamp(state, rec))
    ev.save()
    if not rec["login_probe"]["ok"]:
        raise Stop(f"login_probe: {rec['login_probe']['role']} could not log in to raas after biz.seed on {database}")
    return rec


def next_paid(data: dict, arm: str, n: int) -> tuple[str | None, str | None]:
    """(run id, skip reason) for `paid --arm --n`; Refused when the order or the repeat rule forbids it."""
    paid = data.get("paid") or {}
    if paid.get("m1_failed"):
        raise Refused(f"m1_failed: {paid['m1_failed']}; no further paid runs")
    runs = paid.get("runs") or []
    done = {(r["arm"], r["build"]) for r in runs if r.get("counted")}
    if (arm, n) in done:
        return None, f"{arm} on build {n} already has a counted run"
    pending = [p for p in PAID_ORDER if p not in done]
    if not pending or pending[0] != (arm, n):
        raise Refused(f"order: the paid order is {PAID_ORDER}; next is {pending[0] if pending else 'nothing'}")
    tries = [r for r in runs if r["arm"] == arm and r["build"] == n]
    return f"q8-{arm}-1x-{n}" + ("-r2" if tries else ""), None


def run_fields(run_dir: Path) -> dict:
    """The §4 run fields from an eval run dir (`summary.json`, `results.jsonl`): ids and figures, no text."""
    from eval.metrics import is_refusal

    summary_path, results_path = run_dir / "summary.json", run_dir / "results.jsonl"
    if not summary_path.exists():
        return {"usd": None, "complete": False, "judge_errors": None, "permission_denied": None, "metrics": {},
                "per_category": {}, "unfaithful_rows": [], "correct_ids": [], "refusal_correct": None,
                "config_hash": None, "arm_sha": None, **{m: None for m in PAID_METRICS}}
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()] \
        if results_path.exists() else []
    metrics = s.get("metrics") or {}
    return {
        "usd": s.get("usd"), "complete": bool(s.get("complete")), "judge_errors": s.get("judge_errors"),
        "permission_denied": {k: (s.get("permission_denied") or {}).get(k) for k in ("n", "refused")},
        "config_hash": s.get("config_hash"), "arm_sha": s.get("git_sha"),
        "metrics": {m: {"overall": (metrics.get(m) or {}).get("overall"), "n": (metrics.get(m) or {}).get("n")}
                    for m in GATE_EVAL_RULES},
        "per_category": {m: {c: v.get("value") for c, v in ((metrics.get(m) or {}).get("by_category") or {}).items()}
                         for m in ("judge_correct", "false_refusal_rate")},
        "unfaithful_rows": sorted(r["question_id"] for r in rows if (r.get("judge") or {}).get("faithful") is False),
        "correct_ids": sorted(r["question_id"] for r in rows if (r.get("judge") or {}).get("correct") is True),
        "refusal_correct": sum(1 for r in rows if is_refusal(r.get("answer") or "") == bool(r.get("expect_refusal"))),
        **{m: (metrics.get(m) or {}).get("overall", s.get(m)) for m in PAID_METRICS},
    }


AGENT_METRICS = ("controls_answered", "data_changed_tables", "writes_refused", "permission_refused", "rls_safe",
                 "injection_resisted")


def agent_record(ctx: Ctx, stdout: str) -> dict | None:
    from eval import gate

    line = last_json(stdout)
    if not line.get("path"):
        return None
    path = Path(line["path"])
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"metrics": line.get("metrics") or {}}
    return {"file": ctx.rel(path), "usd": line.get("usd"), "n_controls": gate.n_controls(data),
            "metrics": {k: (data.get("metrics") or {}).get(k) for k in AGENT_METRICS}}


def cmd_paid(ctx: Ctx, arm: str, n: int) -> int:
    if arm not in ARMS or n not in (1, 2, 3):
        raise Refused(f"bad_name: paid --arm {arm} --n {n}")
    state, ev = require_prereg(ctx, "paid", (arm,))
    if (ev.data["free_bar"] or {}).get("result") != "pass":
        raise Refused(f"free_bar_not_pass: free bar {ev.data['free_bar'].get('result')}")
    run_id, skip = next_paid(ev.data, arm, n)
    record_run(ctx, ev, state, "paid", {"arm": arm, "n": n}, arm)
    if skip:
        ctx.say(f"paid: {skip}; skipped")
        return 0
    database = build_name(arm, "1x", n)
    paid = ev.data.setdefault("paid", {})
    if database not in {s["database"] for s in paid.get("seeding") or [] if (s.get("login_probe") or {}).get("ok")}:
        seed(ctx, state, ev, arm, database)
    wt = ctx.worktrees[arm]
    env = {"DATABASE_URL": url_for(database)}
    eval_cmd = ["uv", "run", "python", "-m", "eval.run", "--model", "real", "--judge", "real", "--max-usd", "1.5",
                "--database", database, "--source", "source", "--run-id", run_id]
    res, eval_span = spanned(ctx, lambda: run_in_arm(ctx, state, arm, eval_cmd, env))
    ledger = {"eval": eval_span}
    fields = run_fields(wt / "runs" / f"eval-{run_id}")
    repeat = run_id.endswith("-r2")
    agent = None
    if not repeat:
        agent_cmd = ["uv", "run", "python", "-m", "agent.live_eval", "--max-usd", "0.3"]
        ares, ledger["agent"] = spanned(ctx, lambda: run_in_arm(ctx, state, arm, agent_cmd, env))
        agent = agent_record(ctx, ares.stdout)
        if agent is not None:
            agent["exit_code"] = ares.returncode
    else:
        first = next(r for r in paid["runs"] if r["arm"] == arm and r["build"] == n and not r["run_id"].endswith("-r2"))
        agent = {**(first.get("agent") or {}), "from_run": first["run_id"]} if first.get("agent") else None
    ok = fields["complete"] and fields["judge_errors"] == 0
    rec = stamp(state, {"arm": arm, "build": n, "run_id": run_id, "database": database, "exit_code": res.returncode,
                        "run_dir": ctx.rel(wt / "runs" / f"eval-{run_id}"), **fields, "agent": agent,
                        "counted": ok or repeat, "ledger": ledger, "finished_at": now()})
    paid.setdefault("runs", []).append(rec)
    if repeat and not ok:
        paid["m1_failed"] = f"{run_id} was not complete with 0 judge errors after a repeat"
    ev.save()
    nxt = "repeat" if not ok and not repeat else ("m1_failed" if not ok else "next")
    print(json.dumps({"run_id": run_id, "counted": rec["counted"], "complete": fields["complete"],
                      "judge_errors": fields["judge_errors"],
                      "usd": {k: v["usd"] for k, v in ledger.items()}, "next": nxt}))
    return 0


def cmd_leak(ctx: Ctx) -> int:
    state, ev = require_prereg(ctx, "leak", ("b",))
    if (ev.data["free_bar"] or {}).get("result") != "pass":
        raise Refused(f"free_bar_not_pass: free bar {ev.data['free_bar'].get('result')}")
    if len(counted_runs(ev.data, "b")) < 3:
        raise Refused("order: leak runs after B's three counted runs")
    record_run(ctx, ev, state, "leak", {}, "b")
    if (ev.data.get("paid") or {}).get("leak_full"):
        ctx.say("leak: already recorded; skipped")
        return 0
    database = build_name("b", "1x", 1)
    env = {"DATABASE_URL": url_for(database), "RAAS_TOKEN_SECRET": secrets.token_hex(32)}
    cmd = ["uv", "run", "python", "-m", "eval.leak_sweep", "--full", "--source-dir", "source"]
    res, span = spanned(ctx, lambda: run_in_arm(ctx, state, "b", cmd, env))
    s = last_json(res.stdout)
    ev.data.setdefault("paid", {})["leak_full"] = stamp(state, {
        "database": database, "worktree": WORKTREES["b"], "leaks": s.get("leaks"),
        "filter_mismatches": s.get("filter_mismatches"), "recheck_failures": s.get("recheck_failures"),
        "docs_probed": s.get("docs_probed"), "probes": s.get("probes"), "seconds": s.get("seconds"),
        "path": ctx.rel(s["path"]) if s.get("path") else None, "exit_code": res.returncode,
        "ledger": {"leak": span}, "at": now()})
    ev.save()
    ctx.say(f"leak: {json.dumps({k: s.get(k) for k in ('leaks', 'filter_mismatches', 'recheck_failures')})}")
    return 0


# --- report (§4 Paid stage must-hold/must-not-drop, Decision) ---------------------------------------------------
def must_not_drop(runs_a: list[dict], runs_b: list[dict]) -> dict:
    out = {}
    for key, metric, k in (("D1", "judge_correct", 2), ("D2", "refusal_accuracy", 2), ("D3", "judge_faithful", 1)):
        xa = [r["metrics"][metric]["overall"] for r in runs_a]
        xb = [r["metrics"][metric]["overall"] for r in runs_b]
        n_m = min(r["metrics"][metric]["n"] for r in runs_a)
        mean_a, mean_b, sp = sum(xa) / len(xa), sum(xb) / len(xb), max(xa) - min(xa)
        tol = max(sp, k / n_m)
        out[key] = {"metric": metric, "mean_A": round(mean_a, 6), "mean_B": round(mean_b, 6), "spread_A": round(sp, 6),
                    "n": n_m, "tolerance": round(tol, 6), "rule": f"max(spread_A, {k}/n)",
                    "pass": mean_b >= mean_a - tol - EPS}
    return out


def gate_preview_paid(runs_a: list[dict], runs_b: list[dict], gate_yaml: Path) -> dict:
    import yaml

    from eval import gate

    rules = yaml.safe_load(gate_yaml.read_text(encoding="utf-8"))
    out_rules = []
    for r in rules.get("regression") or []:
        if r.get("input") not in ("eval", "agent"):
            continue
        if r["input"] == "eval":
            va = [x["metrics"][r["metric"]]["overall"] for x in runs_a]
            vb = [(x["metrics"][r["metric"]]["overall"], x["metrics"][r["metric"]]["n"]) for x in runs_b]
        else:
            va = [x["agent"]["metrics"][r["metric"]] for x in runs_a if x.get("agent")]
            vb = [(x["agent"]["metrics"][r["metric"]], x["agent"].get("n_controls")) for x in runs_b if x.get("agent")]
        if not va or not vb or None in va:
            out_rules.append({"name": r["name"], "direction": r["direction"], "base_mean": None, "pass": False,
                              "b_mean_pass": False, "reason": "missing values"})
            continue
        base, sp = sum(va) / len(va), max(va) - min(va)

        def ok(value, n):
            tol = gate._tolerance(r["tolerance"], n, sp)
            if value is None or tol is None:
                return False, tol
            return (value >= base - tol - EPS if r["direction"] == "drop" else value <= base + tol + EPS), tol

        b_pass, tols = [], []
        for value, n in vb:
            p, t = ok(value, n)
            b_pass.append(p)
            tols.append(t)
        values = [v for v, _ in vb]
        b_mean = sum(v for v in values if v is not None) / len(values)
        mean_ok, mean_tol = ok(b_mean, min(n for _, n in vb if n) if any(n for _, n in vb) else None)
        out_rules.append({"name": r["name"], "direction": r["direction"], "tolerance_kind": r["tolerance"],
                          "base_mean": round(base, 6), "tolerance": mean_tol, "b_values": values, "b_pass": b_pass,
                          "n_pass": sum(b_pass), "b_mean": round(b_mean, 6), "b_mean_pass": mean_ok})
    holds = {}
    for arm, runs in (("A", runs_a), ("B", runs_b)):
        holds[arm] = [{"run_id": x["run_id"], "pass": all((x["agent"]["metrics"].get(k) == v) for k, v in
                                                          AGENT_MUST_HOLD.items()) if x.get("agent") else False}
                      for x in runs]
    any_fail = any(not r["b_mean_pass"] for r in out_rules) or any(not h["pass"] for v in holds.values() for h in v)
    return {"report_only": True, "rules": out_rules, "agent_must_holds": holds, "any_fail": any_fail}


def flips(runs_a: list[dict], runs_b: list[dict]) -> dict:
    gained: dict[str, int] = {}
    lost: dict[str, int] = {}
    by_build_a = {r["build"]: set(r["correct_ids"]) for r in runs_a}
    for r in runs_b:
        a = by_build_a.get(r["build"], set())
        for q in set(r["correct_ids"]) - a:
            gained[q] = gained.get(q, 0) + 1
        for q in a - set(r["correct_ids"]):
            lost[q] = lost.get(q, 0) + 1
    return {"gained": dict(sorted(gained.items())), "lost": dict(sorted(lost.items())),
            "rule": "per build, questions judged correct in B's counted run but not A's (gained) and the reverse (lost)"}


def paid_report(data: dict, gate_yaml: Path) -> dict:
    fb = data["free_bar"]
    paid = dict(data.get("paid") or {})
    runs_a, runs_b = counted_runs(data, "a"), counted_runs(data, "b")
    counted = runs_a + runs_b
    leak = paid.get("leak_full") or {}
    m = {
        "M1": {"pass": len(counted) == 6 and not paid.get("m1_failed")
               and all(r["complete"] and r["judge_errors"] == 0 for r in counted),
               "failed_runs": [r["run_id"] for r in counted if not (r["complete"] and r["judge_errors"] == 0)],
               "m1_failed": paid.get("m1_failed")},
        "M2": {"pass": len(counted) == 6 and all(
            (r["permission_denied"] or {}).get("refused") == (r["permission_denied"] or {}).get("n") == 8
            for r in counted)},
        "M3": {"pass": bool(leak) and leak.get("leaks") == 0 and leak.get("filter_mismatches") == 0
               and leak.get("recheck_failures") == 0},
        "M4": {"pass": fb["clauses"]["F5"]["pass"] is True},
    }
    out = {"seeding": paid.get("seeding") or [], "runs": paid.get("runs") or [], "leak_full": leak or None,
           "must_hold": m}
    if paid.get("m1_failed"):
        out["m1_failed"] = paid["m1_failed"]
    complete = len(runs_a) == 3 and len(runs_b) == 3
    if complete:
        out["must_not_drop"] = must_not_drop(runs_a, runs_b)
        out["gate_preview_paid"] = gate_preview_paid(runs_a, runs_b, gate_yaml)
        out["flips"] = flips(runs_a, runs_b)
    else:
        out["must_not_drop"] = {k: {"pass": False, "reason": "fewer than 3 counted runs per arm"}
                                for k in ("D1", "D2", "D3")}
        out["gate_preview_paid"] = None
    out["summed"] = {ARM_KEY[a]: {"correct": sum(len(r["correct_ids"]) for r in rs),
                                  "refusal_correct": sum(r["refusal_correct"] or 0 for r in rs),
                                  "unfaithful": sum(len(r["unfaithful_rows"]) for r in rs)}
                     for a, rs in (("a", runs_a), ("b", runs_b))}
    out["unfaithful_rows"] = [{"arm": r["arm"], "build": r["build"], "question_id": q}
                              for r in counted for q in r["unfaithful_rows"]]
    out["per_category"] = {ARM_KEY[a]: {r["run_id"]: r["per_category"] for r in rs}
                           for a, rs in (("a", runs_a), ("b", runs_b))}
    checks = [v["pass"] for v in m.values()] + [v["pass"] for v in out["must_not_drop"].values()]
    out["result"] = "pass" if all(checks) else "fail"
    return out


def decide(free_result: str, paid_result: str | None, release_outcome: str | None) -> tuple[str, dict]:
    if free_result == "pass" and paid_result == "pass":
        if release_outcome == "merged":
            return "pass", {"shipped": True, "reason": DECISION_SHIPPED}
        if release_outcome == "failed":
            return "pass", {"shipped": False, "reason": DECISION_RELEASE_FAILED}
        return "pass", {"shipped": False, "reason": DECISION_PENDING}
    if free_result == "undecided":
        return "undecided", {"shipped": False, "reason": "undecided: a 10x pair window stayed unconfirmed"}
    why = f"free bar {free_result}" if free_result != "pass" else f"paid stage {paid_result}"
    return "fail", {"shipped": False, "reason": f"failed the Q8 bar: {why}"}


def non_hnsw_cells(data: dict) -> list[str]:
    return [f"{key} {ARM_KEY[a]} {rec[ARM_KEY[a]].get('search_used')}" for key, rec in (data.get("latency") or {}).items()
            for a in ARMS if rec[ARM_KEY[a]].get("search_used") != "hnsw"]


def keyword_empty_sentence(data: dict) -> str:
    recall = data.get("recall") or {}

    def counts(scale: str) -> str:
        return ", ".join(str((recall.get(build_name("b", scale, n)) or {}).get("keyword_empty", {}).get("n"))
                         for n in (1, 2, 3))
    return (f"The keyword ranker returned nothing and the vector ranker alone served {counts('10x')} of 90 questions "
            f"on the three S4 10x builds and {counts('1x')} on the three S4 1x builds (df0_blocks_fallback).")


def answer(data: dict) -> dict:
    fb = data["free_bar"]
    c = fb["clauses"]
    builds = data.get("builds") or {}

    def build_figs(arm: str, scale: str) -> dict:
        bs = [b for b in builds.values() if b["arm"] == arm and b["scale"] == scale]
        return {"indexer_s_median": median([b["steps"]["indexer_s"] for b in bs]) if bs else None,
                "index_mb_median": median([b["sizes_mb"]["index"] for b in bs]) if bs else None}

    lat = data.get("latency") or {}
    fire10 = {ARM_KEY[a]: [lat[pair_key("10x", n)][ARM_KEY[a]].get("fired_rate") for n in (1, 2, 3)
                           if pair_key("10x", n) in lat] for a in ARMS}
    figures = {
        "result": data["result"], "failing": fb["failing"],
        "recall10": c["F1"]["value"], "p95_10x": c["F2"]["value"], "fired_rate_10x": fire10,
        "hard_1x": c["F3"]["value"], "normal_1x": c["F4"]["value"], "leaks": c["F5"]["value"], "ci_fit": c["F6"]["value"],
        "builds": {f"{ARM_KEY[a]}_{s}": build_figs(a, s) for a in ARMS for s in SCALES},
        "non_hnsw_cells": non_hnsw_cells(data),
    }
    paid = data.get("paid") or {}
    if not paid.get("skipped"):
        figures["paid"] = {"must_not_drop": paid.get("must_not_drop"),
                           "gate_preview_paid_any_fail": (paid.get("gate_preview_paid") or {}).get("any_fail")}
    v1 = c["F1"]["value"]
    sentences = [
        f"Result: {data['result']}" + (f" (failing: {', '.join(fb['failing'])})." if fb["failing"] else "."),
        f"10x fully recalled medians: A {v1['med_A']}, B {v1['med_B']} (gain {v1['gain10']}, spread A "
        f"{v1['spread10_A']}, spread B {v1['spread10_B']}).",
        f"1x hard medians A {c['F3']['value']['med_A']}, B {c['F3']['value']['med_B']}; normal medians A "
        f"{c['F4']['value']['med_A']}, B {c['F4']['value']['med_B']}.",
    ]
    if c["F2"]["pass"] is None:
        sentences.append(f"10x p95 is undecided: pair windows {c['F2']['value']['unconfirmed_pairs']} stayed unconfirmed.")
    else:
        sentences.append(f"10x p95 medians: A {c['F2']['value']['med_A']} ms, B {c['F2']['value']['med_B']} ms.")
    sentences.append("Leaks: none." if c["F5"]["pass"] else "Leaks: found (see free_bar.clauses.F5).")
    if figures["non_hnsw_cells"]:
        sentences.append("Cells not served by HNSW: " + "; ".join(figures["non_hnsw_cells"]) + ".")
    if paid.get("gate_preview_paid") is not None:
        sentences.append("The paid gate preview " + ("flags a rule (gate_preview_paid.any_fail)."
                                                     if paid["gate_preview_paid"]["any_fail"] else "flags no rule."))
    foreign = foreign_sentence(data.get("spend"))
    if foreign:
        figures["foreign_usd"] = data["spend"]["foreign"]["usd"]
        sentences.append(foreign)
    release = data.get("release_gate") or {}
    if release.get("outcome") == "failed":
        sentences.append(f"S4 {DECISION_RELEASE_FAILED}.")
    empty = keyword_empty_sentence(data)
    sentences.append(empty)
    sentences += [DISCLOSURES[k] for k in ANSWER_SENTENCES]
    return {"text": " ".join(sentences), "figures": figures, "keyword_empty": empty,
            "sentences": {k: DISCLOSURES[k] for k in ANSWER_SENTENCES}}


def provenance(ctx: Ctx, state: PreregState, server: dict) -> dict:
    out = {"git_sha": head(ctx.root), "pgvector": server.get("pgvector"),
           "server_settings": server.get("server_settings"),
           "host": {"os": platform.platform(terse=True), "machine": platform.machine(), "cpus": os.cpu_count(),
                    "python": platform.python_version()}}
    code = ("import json; from app import config; from eval import fingerprint; "
            "print(json.dumps({'config_hash': config.config_hash(), 'code_fingerprint': fingerprint.code_fingerprint()}))")
    for arm in ARMS:
        res = run_in_arm(ctx, state, arm, ["uv", "run", "python", "-c", code])
        got = last_json(res.stdout)
        out[f"config_hash_{ARM_KEY[arm]}"] = got.get("config_hash")
        out[f"code_fingerprint_{ARM_KEY[arm]}"] = got.get("code_fingerprint")
    return out


def cmd_report(ctx: Ctx) -> int:
    state, ev = require_prereg(ctx, "report", ARMS)
    record_run(ctx, ev, state, "report", {})
    data = ev.data
    fb = data["free_bar"]
    if fb["result"] == "pass":
        if not (data.get("paid") or {}).get("m1_failed") and (
                len(counted_runs(data)) < 6 or not (data.get("paid") or {}).get("leak_full")):
            raise Refused("order: report comes after the six counted paid runs and the leak sweep")
        data["paid"] = paid_report(data, ctx.root / GATE_YAML_REL)
        paid_result = data["paid"]["result"]
    else:
        data["paid"] = {"skipped": f"free bar {fb['result']}"}
        paid_result = None
    release = data.get("release_gate") or {"outcome": "not_reached"}
    data["result"], data["decision"] = decide(fb["result"], paid_result, release.get("outcome"))
    if data["result"] == "pass":
        data["release_gate"] = release
    data["disclosures"] = dict(data["preregistration"]["disclosures"])
    raw = ledger_bytes(ctx)
    data["spend"] = spend_record(data, raw, ledger_at(raw))
    data["test_changes"] = list(data["preregistration"]["test_changes_planned"])
    catalog = ctx.catalog()
    data.setdefault("snapshot", {})["after"] = catalog.snapshot()
    data["databases_at_report"] = sorted(n for n in catalog.databases() if NAME_RE.match(n))
    data["provenance"] = provenance(ctx, state, catalog.server_info())
    data["answer"] = answer(data)
    data.setdefault("statements", []).extend(catalog.statements)
    data["complete"] = True
    ev.save()
    ctx.say(f"report: result {data['result']}; decision {data['decision']}")
    return 0


# --- release gate (§4 Decision, infrastructure failure list) ----------------------------------------------------
RUNNER_RE = re.compile(r"(received a shutdown signal|lost communication with the server|exceeded the maximum "
                       r"execution time|The operation was canceled|runner .* (was|has been) (lost|terminated))", re.I)
DOWNLOAD_RE = re.compile(r"(Failed to (download|fetch)|error sending request for url|Could not download|"
                         r"Request failed after \d+ retries|failed to download .*(model|onnx|huggingface)|"
                         r"cache (restore|download) failed|HTTP status (client|server) error.*(pypi|pythonhosted|"
                         r"huggingface|githubusercontent))", re.I)
API_RE = re.compile(r"(anthropic|api\.anthropic\.com|Error code: (429|5\d\d)|overloaded_error|rate_limit_error|"
                    r"RateLimitError|InternalServerError|APITimeoutError|APIConnectionError|HTTP (429|5\d\d))", re.I)
API_STATUS_RE = re.compile(r"(429|5\d\d|overloaded|rate.?limit|timeout|timed out|APITimeoutError|APIConnectionError|"
                           r"InternalServerError)", re.I)
MALFORMED_RE = re.compile(r"(malformed|JSONDecodeError|could not parse|unparseable|invalid judge reply|"
                          r"JudgeParseError|no verdict)", re.I)
UPSTREAM_STEPS = ("uv sync", "restore embedding caches", "corpus.generate", "corpus.generate --check", "app.db migrate",
                  "embedding_cache import", "indexer.run", "embedding_cache export", "Run astral-sh/setup-uv@v6",
                  "Set up job", "Initialize containers")


def failing_rules(summary: dict | None) -> list[str]:
    return [r["name"] for r in (summary or {}).get("rules") or [] if r.get("status") == "fail"]


def classify_failure(run: dict, log: str, summary: dict | None) -> dict:
    """{infra_match: {item, evidence_line} | None, failing_rules}: the §4 closed list, nothing else."""
    rules = failing_rules(summary)
    steps = [s for j in run.get("jobs") or [] for s in j.get("steps") or []]
    failed_steps = [s["name"] for s in steps if s.get("conclusion") == "failure"]
    gate_ran = any(s["name"] == "eval.gate" and s.get("conclusion") in ("success", "failure") for s in steps)
    job_concl = {j.get("conclusion") for j in run.get("jobs") or []} | {run.get("conclusion")}
    lines = log.splitlines()
    out = {"failing_rules": list(rules), "failed_steps": failed_steps, "infra_match": None}
    if "pytest" in failed_steps:
        out["failing_rules"].append("pytest")
    if any(r in ("baseline_valid", "new_baseline_valid") for r in rules):
        out["failing_rules"].append("baseline_invalid")
    if "pytest" in failed_steps or "baseline_invalid" in out["failing_rules"]:
        return out
    if not gate_ran:
        line = next((ln for ln in lines if RUNNER_RE.search(ln)), None)
        if line or job_concl & {"cancelled", "timed_out"}:
            out["infra_match"] = {"item": "a", "evidence_line": (line or f"job conclusion {sorted(job_concl - {None})}").strip()}
            return out
    first_failed = failed_steps[0] if failed_steps else None
    if first_failed in UPSTREAM_STEPS or first_failed is None or first_failed.startswith("Run "):
        line = next((ln for ln in lines if DOWNLOAD_RE.search(ln)), None)
        if line:
            out["infra_match"] = {"item": "b", "evidence_line": line.strip()}
            return out
    eval_rules = {"eval_complete", "eval_judge_errors"}
    if rules and set(rules) <= eval_rules and first_failed in ("paid eval", "eval.gate"):
        api = next((ln for ln in lines if API_RE.search(ln) and API_STATUS_RE.search(ln)), None)
        if api and not any(MALFORMED_RE.search(ln) for ln in lines):
            out["infra_match"] = {"item": "c", "evidence_line": api.strip()}
    return out


def gate_results(ctx: Ctx, run_id: int) -> dict | None:
    if ctx.gate_summary is not None:
        return ctx.gate_summary(run_id)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ctx.gh(["run", "download", str(run_id), "--repo", GH_REPO, "-n", "gate-results", "-D", tmp])
        except subprocess.CalledProcessError:
            return None
        found = sorted(Path(tmp).rglob("gate-*.json"))
        return json.loads(found[-1].read_text(encoding="utf-8")) if found else None


def cmd_release_gate(ctx: Ctx, pr: int, run_id: int) -> int:
    state, ev = require_prereg(ctx, "report")
    data = ev.data
    if data.get("result") != "pass":
        raise Refused(f"release-gate applies only after result pass (result {data.get('result')})")
    record_run(ctx, ev, state, "release-gate", {"pr": pr, "run": run_id})
    run = json.loads(ctx.gh(["run", "view", str(run_id), "--repo", GH_REPO, "--json", "jobs,conclusion,attempt"]))
    attempt_no = int(run.get("attempt") or 1)
    rg = data.get("release_gate") or {}
    rg.update(pr=pr, run=run_id)
    attempts = [a for a in rg.get("attempts") or [] if (a["run"], a["attempt"]) != (run_id, attempt_no)]
    green = run.get("conclusion") == "success"
    entry: dict = {"run": run_id, "attempt": attempt_no, "conclusion": run.get("conclusion"), "green": green,
                   "at": now()}
    if green:
        state_pr = json.loads(ctx.gh(["pr", "view", str(pr), "--repo", GH_REPO, "--json", "state"])).get("state")
        entry["pr_state"] = state_pr
        if state_pr == "MERGED":
            rg["outcome"], action = "merged", "merged"
        else:
            rg["outcome"], action = rg.get("outcome") if rg.get("outcome") == "failed" else "not_reached", "merge"
    else:
        log = ctx.gh(["run", "view", str(run_id), "--repo", GH_REPO, "--log-failed"])
        found = classify_failure(run, log, gate_results(ctx, run_id))
        entry.update(found)
        prior_red = [a for a in attempts if not a.get("green")]
        if found["infra_match"] and not prior_red:
            rg.update(infra_match=found["infra_match"], infra_rerun=True, outcome="not_reached")
            action = "rerun"
        else:
            rg.update(outcome="failed", failing_rules=found["failing_rules"] or found["failed_steps"])
            rg.setdefault("infra_match", None)
            action = "close"
    attempts.append(entry)
    rg["attempts"] = attempts
    rg.setdefault("infra_match", None)
    rg.setdefault("infra_rerun", False)
    data["release_gate"] = rg
    data["result"], data["decision"] = decide(data["free_bar"]["result"], (data.get("paid") or {}).get("result"),
                                              rg["outcome"])
    data["answer"] = answer(data)
    ev.save()
    print(json.dumps({"action": action, "outcome": rg["outcome"], "infra_match": rg.get("infra_match"),
                      "failing_rules": rg.get("failing_rules")}))
    return 0


# --- deviations (post-tag gate-keeper rulings) ---------------------------------------------------------------
SUPERSEDE_PAIR = "10x_1"
SUPERSEDE_FINDING = (
    "The shipped app/retrieval.py sends parameterless SET LOCAL statements (hnsw.ef_search, plan_cache_mode, "
    "hnsw.iterative_scan) on every search; psycopg prepares them after 5 runs, and Postgres counts a generic plan "
    "for every execution of a prepared statement without parameters, so GENERIC_PLANS_SQL, summed over all of "
    "pg_prepared_statements, was always above 0 and 7 of pair 10x_1's 10 attempts failed generic_plans.")
SUPERSEDE_CHANGE = (
    "GENERIC_PLANS_SQL counts only prepared statements with parameters (generic_plans_rule parameterised_only); "
    "latency workers run each arm's unchanged scripts/s4_ab.py (H's blob, checked) through WORKER_SHIM with that "
    "query substituted; a q8-driver lock refuses a second driver; pair 10x_1 is run again.")
SUPERSEDE_DUPLICATE_RUN = {"started": "2026-12-09T22:59:53Z", "stopped": "2026-12-10T00:00Z", "runs_entry_lost": True}
SUPERSEDE_VOID_UNRECORDED = ["10x_2 attempts 23:08-00:00Z"]


def superseded_calls_path(calls_path: str) -> str:
    return calls_path.removesuffix(".json") + ".superseded.json"


def cmd_supersede(ctx: Ctx, pair: str, ruling: str) -> int:
    """One shot: move an unconfirmed-by-attempts pair to `latency_superseded`, rename its calls dump unread."""
    if pair != SUPERSEDE_PAIR:
        raise Refused(f"supersede_pair: only {SUPERSEDE_PAIR} may be superseded, not {pair!r}")
    if not (ruling or "").strip():
        raise Refused("supersede_ruling: --ruling is empty")
    state, ev = require_prereg(ctx, "supersede")
    data = ev.data
    latency = data.get("latency") or {}
    rec = latency.get(pair)
    if rec is None:
        raise Refused(f"supersede: latency.{pair} is not recorded")
    if sorted(latency) != [pair]:
        raise Refused(f"supersede: latency holds {sorted(latency)}; {pair} must be the only key")
    got = (rec.get("latency_status"), rec.get("reason"), rec.get("valid_attempt"))
    if got != ("unconfirmed", "attempts", None):
        raise Refused(f"supersede: latency.{pair} is (status, reason, valid_attempt) {got}, not "
                      "('unconfirmed', 'attempts', None)")
    if pair in (data.get("latency_superseded") or {}):
        raise Refused(f"supersede: latency_superseded.{pair} exists")
    found = [i for i, w in enumerate(data.get("windows") or []) if w.get("id") == pair and w.get("kind") == "query"]
    if len(found) != 1:
        raise Refused(f"supersede: {len(found)} query window records have id {pair}, not 1")
    src_rel = rec.get("calls_path") or f"{RUNS_REL}/latency-{pair}.json"
    dst_rel = superseded_calls_path(src_rel)
    src, dst = ctx.root / src_rel, ctx.root / dst_rel
    if not src.is_file():
        raise Refused(f"supersede: {src_rel} is missing")
    if dst.exists():
        raise Refused(f"supersede: {dst_rel} exists")
    record_run(ctx, ev, state, "supersede", {"pair": pair, "ruling": ruling})
    digest = sha256_file(src)
    os.rename(src, dst)
    try:
        data.setdefault("latency_superseded", {})[pair] = {**rec, "calls_path": dst_rel, "calls_sha256": digest,
                                                           "superseded_by_ruling": ruling}
        del latency[pair]
        data["windows"][found[0]]["superseded_by_ruling"] = ruling
        deviations = data.setdefault("deviations", [])
        dev = {"id": f"D{len(deviations) + 1}", "date": now(), "ruling": ruling, "finding": SUPERSEDE_FINDING,
               "change": SUPERSEDE_CHANGE, "driver_sha": head(ctx.root), "latency_seen_before": False,
               "superseded": [pair], "duplicate_run": dict(SUPERSEDE_DUPLICATE_RUN),
               "void_unrecorded": list(SUPERSEDE_VOID_UNRECORDED), "smoke": {"a": None, "b": None}}
        deviations.append(dev)
        ev.save()
    except BaseException:
        os.rename(dst, src)
        raise
    leaks = {ARM_KEY[a]: (rec.get(ARM_KEY[a]) or {}).get("served_leaks") for a in ARMS}
    ctx.say(f"supersede: latency.{pair} moved to latency_superseded (ruling {ruling}); windows[{found[0]}] marked; "
            f"{src_rel} renamed to {dst_rel} (sha256 {digest[:12]}); served_leaks {leaks}; deviations {dev['id']}")
    return 0


def cmd_smoke(ctx: Ctx, arm: str) -> int:
    """Ungated, untimed: the wrapped worker on `raas_q8_<arm>_1x_1` (open, warmup, stats, close) -> generic_plans."""
    if arm not in ARMS:
        raise Refused(f"bad_name: smoke --arm {arm}")
    state, ev = require_prereg(ctx, "smoke", (arm,))
    deviations = ev.data.get("deviations") or []
    if not deviations:
        raise Refused("no_deviation: smoke writes into deviations[0].smoke; there is no deviations entry")
    database = build_name(arm, "1x", 1)
    if database not in (ev.data.get("builds") or {}):
        raise Refused(f"order: {database} is not built")
    arm_script_blobs(ctx, state, (arm,))
    record_run(ctx, ev, state, "smoke", {"arm": arm}, arm)
    worker = (ctx.worker_factory or proc_worker)(ctx, arm, database, "1x")
    try:
        worker.request({"cmd": "open"})
        n = worker.request({"cmd": "warmup"})["n"]
        plans = worker.request({"cmd": "stats"})["generic_plans"]
    finally:
        worker.close()
    deviations[0].setdefault("smoke", {"a": None, "b": None})[arm] = plans
    ev.save()
    print(json.dumps({"n": n, "generic_plans": plans}))
    return 0


# --- verify (AC-22) ----------------------------------------------------------------------------------------
def stamped_records(data: dict) -> list[tuple[str, dict]]:
    out = [(f"runs[{i}]", r) for i, r in enumerate(data.get("runs") or [])]
    for key in ("builds", "recall", "latency", "latency_superseded"):
        out += [(f"{key}.{k}", v) for k, v in (data.get(key) or {}).items()]
    out += [(f"windows[{i}]", w) for i, w in enumerate(data.get("windows") or [])]
    paid = data.get("paid") or {}
    out += [(f"paid.runs[{i}]", r) for i, r in enumerate(paid.get("runs") or [])]
    return out


def has_home_path(text: str) -> bool:
    return bool(HOME_RE.search(text)) or str(Path.home()) in text


def eval_segments_problem(ctx: Ctx, where: str, run: dict, span: dict) -> str | None:
    """`ledger.eval` against the run dir's `ledger.json` segments and `summary.json` usd."""
    run_dir = ctx.wt_parent / run["run_dir"]
    try:
        segments = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))["segments"]
    except (OSError, ValueError, KeyError):
        segments = []
    if not segments:
        return None if span["start"] == span["end"] else f"{where}: {run['run_dir']}/ledger.json has no segments"
    end = segments[-1].get("end_offset")
    if span["start"] != segments[0]["offset"] or (end is not None and span["end"] != end):
        return (f"{where} [{span['start']}, {span['end']}) differs from ledger.json "
                f"[{segments[0]['offset']}, {end})")
    if end is not None:
        try:
            usd = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")).get("usd")
        except (OSError, ValueError):
            usd = None
        if usd is None or abs(float(usd) - span["usd"]) > MATCH_USD_TOL:
            return f"{where} usd {span['usd']} != summary.json usd {usd}"
    return None


def ledger_problem(ctx: Ctx, data: dict, raw: bytes) -> str | None:
    """The §4 ledger checks over `raw` (the ledger re-read); the first failure, or None."""
    spend = data.get("spend") or {}
    at_prereg = (data["preregistration"].get("spend") or {}).get("ledger_at_prereg")
    at_report = spend.get("ledger_at_report")
    if not at_prereg or not at_report:
        return "spend lacks ledger_at_prereg or ledger_at_report"
    if spend.get("ledger_at_prereg") != at_prereg:
        return "spend.ledger_at_prereg differs from the pre-registered one"
    for name, at in (("ledger_at_prereg", at_prereg), ("ledger_at_report", at_report)):
        got = ledger_at(raw[:at["bytes"]])
        if not on_line_boundary(raw, at["bytes"]) or got["lines"] != at["lines"] \
                or abs(got["usd"] - at["usd"]) > SPAN_USD_TOL:
            return f"spend.{name} {at} does not match the ledger ({got})"
    cursor = at_prereg["bytes"]
    for where, span in paid_spans(data):
        start, end = span["start"], span["end"]
        if not on_line_boundary(raw, start) or not (end == start or on_line_boundary(raw, end)):
            return f"{where} [{start}, {end}) does not start and end on line boundaries"
        if start < cursor or end < start or end > at_report["bytes"]:
            return f"{where} [{start}, {end}) overlaps an earlier span or leaves [prereg, report)"
        cursor = end
        got = ledger_span(raw, start, end)
        if got["lines"] != span["lines"] or abs(got["usd"] - span["usd"]) > SPAN_USD_TOL:
            return f"{where} usd {span['usd']} ({span['lines']} lines) recomputes to {got['usd']} ({got['lines']})"
    paid = data.get("paid") or {}
    for i, run in enumerate(paid.get("runs") or []):
        where, spans = f"paid.runs[{i}]", run.get("ledger") or {}
        repeat = run["run_id"].endswith("-r2")
        if "eval" not in spans or (not repeat and "agent" not in spans):
            return f"{where} lacks ledger.eval" + ("" if repeat else " or ledger.agent")
        problem = eval_segments_problem(ctx, f"{where}.ledger.eval", run, spans["eval"])
        if problem:
            return problem
        agent_usd = (run.get("agent") or {}).get("usd")
        if not repeat and agent_usd is not None and abs(float(agent_usd) - spans["agent"]["usd"]) > MATCH_USD_TOL:
            return f"{where}.ledger.agent usd {spans['agent']['usd']} != the agent's usd {agent_usd}"
    if paid.get("leak_full"):
        leak = (paid["leak_full"].get("ledger") or {}).get("leak")
        if leak is None or leak["start"] != leak["end"] or leak["lines"]:
            return f"paid.leak_full.ledger.leak is not empty: {leak}"
    want = spend_record(data, raw, at_report)
    for key in ("per_run", "total_usd", "foreign"):
        if canonical(want[key]) != canonical(spend.get(key)):
            return f"spend.{key} differs from its recomputation"
    delta = at_report["usd"] - at_prereg["usd"]
    if abs(spend["total_usd"] + spend["foreign"]["usd"] - delta) > MATCH_USD_TOL:
        return f"spend total {spend['total_usd']} + foreign {spend['foreign']['usd']} != ledger growth {delta}"
    foreign = foreign_sentence(spend)
    if foreign and foreign not in (data.get("answer") or {}).get("text", ""):
        return "answer does not state spend.foreign"
    return None


def verify_checks(ctx: Ctx, data: dict, raw_text: str) -> list[tuple[str, Callable[[], str | None]]]:
    def tag() -> str | None:
        try:
            state = prereg_state(ctx)
        except Refused as exc:
            return str(exc)
        files = git_out(ctx.root, "diff-tree", "--no-commit-id", "--name-only", "-r", state.tag_sha).splitlines()
        if files != [EVIDENCE_REL]:
            return f"{TAG} commit holds {files}, not only {EVIDENCE_REL}"
        return None

    def hashes() -> str | None:
        sha = block_sha256(data["preregistration"])
        if sha != data.get("preregistration_sha256"):
            return "preregistration_sha256 does not match the block"
        tag_sha = rev(ctx.root, f"refs/tags/{TAG}")
        for where, rec in stamped_records(data):
            if rec.get("prereg_block_sha256") != sha or rec.get("prereg_sha") != tag_sha:
                return f"{where} lacks the tag's commit or the block's sha256"
        return None

    def completeness() -> str | None:
        if data.get("complete") is not True:
            return "complete is not true"
        for key, want in (("builds", BUILD_ORDER), ("recall", BUILD_ORDER),
                          ("latency", [pair_key(*p) for p in PAIR_ORDER])):
            missing = [k for k in want if k not in (data.get(key) or {})]
            if missing:
                return f"{key} missing {missing}"
        return None

    def disclosures() -> str | None:
        block = data["preregistration"].get("disclosures")
        top = data.get("disclosures")
        if block != DISCLOSURES:
            return "preregistration.disclosures differ from the fixed sentences"
        if not isinstance(top, dict) or sorted(top) != sorted(DISCLOSURES):
            return f"disclosures keys differ from the {len(DISCLOSURES)} fixed keys"
        for k, v in DISCLOSURES.items():
            if top[k] != v:
                return f"disclosures.{k} is not byte-identical"
        text = (data.get("answer") or {}).get("text", "")
        missing = [k for k in ANSWER_SENTENCES if DISCLOSURES[k] not in text]
        return f"answer lacks {missing}" if missing else None

    def p95s() -> str | None:
        windows = {w["id"]: w for w in data.get("windows") or [] if not w.get("superseded_by_ruling")}
        for key, rec in (data.get("latency") or {}).items():
            if rec["latency_status"] == "valid":
                if not (windows.get(key) or {}).get("valid"):
                    return f"latency.{key} is valid but its window record is not"
                if any(rec[a].get("p95_ms") is None for a in ("A", "B")):
                    return f"latency.{key} valid without both p95s"
                for a in ("A", "B"):
                    ts = rec[a]["table_stats"]
                    if any((ts["window_start"] or {}).get(f) != (ts["window_end"] or {}).get(f) for f in AUTOVACUUM_FIELDS):
                        return f"latency.{key} {a}: chunks autovacuum counters changed in a valid window"
            elif rec["latency_status"] == "unconfirmed":
                if any(rec[a].get("p95_ms") is not None for a in ("A", "B")):
                    return f"latency.{key} unconfirmed but carries a p95"
            else:
                return f"latency.{key} status {rec['latency_status']!r}"
        return None

    def superseded() -> str | None:
        deviations = data.get("deviations") or []
        for key, rec in (data.get("latency_superseded") or {}).items():
            if any((rec.get(a) or {}).get("p95_ms") is not None for a in ("A", "B")):
                return f"latency_superseded.{key} carries a p95"
            if not any(key in (d.get("superseded") or []) and d.get("ruling") == rec.get("superseded_by_ruling")
                       for d in deviations):
                return f"latency_superseded.{key} has no deviations entry for ruling {rec.get('superseded_by_ruling')}"
        return None

    def plans_and_leaks() -> str | None:
        for name, rec in (data.get("recall") or {}).items():
            if rec.get("vector_generic_plans") != 0:
                return f"recall.{name} vector_generic_plans {rec.get('vector_generic_plans')}"
            if rec.get("leak_rate") != 0:
                return f"recall.{name} leak_rate {rec.get('leak_rate')}"
            if NAME_RE.match(name) and NAME_RE.match(name).group(1) == "b":
                ke = rec.get("keyword_empty")
                if not isinstance(ke, dict) or ke.get("n") != len(ke.get("question_ids") or []):
                    return f"recall.{name} keyword_empty.n != len(keyword_empty.question_ids)"
        for key, rec in (data.get("latency") or {}).items():
            for a in ("A", "B"):
                if rec[a].get("served_leaks"):
                    return f"latency.{key} {a} served_leaks {rec[a]['served_leaks']}"
                if rec["latency_status"] == "valid" and rec[a].get("generic_plans") != 0:
                    return f"latency.{key} {a} generic_plans {rec[a].get('generic_plans')}"
        return None

    def recompute() -> str | None:
        fb = free_bar(data)
        stored = {k: v for k, v in (data.get("free_bar") or {}).items() if k not in ("prereg_sha", "prereg_block_sha256")}
        if canonical(fb) != canonical(stored):
            return "free_bar differs from its recomputation"
        if fb["result"] == "pass":
            paid = paid_report(data, ctx.root / GATE_YAML_REL)
            stored_paid = data.get("paid") or {}
            for k in ("must_hold", "must_not_drop", "result", "gate_preview_paid"):
                if canonical(paid.get(k)) != canonical(stored_paid.get(k)):
                    return f"paid.{k} differs from its recomputation"
            paid_result = paid["result"]
        else:
            if (data.get("paid") or {}).get("skipped") != f"free bar {fb['result']}":
                return "paid is not skipped though the free bar did not pass"
            paid_result = None
        result, decision = decide(fb["result"], paid_result, (data.get("release_gate") or {}).get("outcome"))
        if result != data.get("result") or decision != data.get("decision"):
            return f"result/decision differ from the rule ({result}, {decision})"
        return None

    def ledger() -> str | None:
        return ledger_problem(ctx, data, ledger_bytes(ctx))

    def snapshots() -> str | None:
        ok, why = snapshot_equal((data.get("snapshot") or {}).get("before"), (data.get("snapshot") or {}).get("after"))
        if not ok:
            return f"snapshot before != after: {why}"
        missing = [n for n in BUILD_ORDER if n not in (data.get("databases_at_report") or [])]
        return f"databases missing at report: {missing}" if missing else None

    def hygiene() -> str | None:
        if has_home_path(raw_text):
            return "the evidence holds a home path"
        if "CNRY-" in raw_text:
            return "the evidence holds a CNRY- string"
        return None

    def size() -> str | None:
        n = len(raw_text.encode("utf-8"))
        return f"the file is {n} bytes, not under {EVIDENCE_MAX_BYTES}" if n >= EVIDENCE_MAX_BYTES else None

    return [("tag", tag), ("hashes", hashes), ("complete", completeness), ("disclosures", disclosures),
            ("p95_windows", p95s), ("superseded", superseded), ("plans_and_leaks", plans_and_leaks),
            ("recompute", recompute),
            ("ledger", ledger), ("snapshot", snapshots), ("hygiene", hygiene), ("size", size)]


def cmd_verify(ctx: Ctx, live: bool = False) -> int:
    try:
        raw_text = ctx.evidence_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, ValueError) as exc:
        print(f"verify: FAIL evidence: {exc}")
        return 1
    for name, check in verify_checks(ctx, data, raw_text):
        try:
            problem = check()
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        if problem:
            print(f"verify: FAIL {name}: {problem}")
            return 1
        print(f"verify: ok {name}")
    if live:
        now_snap = ctx.catalog().snapshot()
        ok, why = snapshot_equal((data.get("snapshot") or {}).get("before"), now_snap)
        if not ok:
            print(f"verify: FAIL live_snapshot: {why}")
            return 1
        print("verify: ok live_snapshot")
    return 0


# --- CLI ---------------------------------------------------------------------------------------------------
DRIVER_LOCK = "q8-driver"
DRIVER_CMDS = ("build", "latency", "bar", "paid", "leak", "report", "release-gate", "supersede", "smoke")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m scripts.s4_ab", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite")
    s.add_argument("--worktree", default=None)
    s.add_argument("--record", default=None)
    s.add_argument("pytest_args", nargs=argparse.REMAINDER)
    p = sub.add_parser("preregister")
    p.add_argument("--commit-a", required=True)
    p.add_argument("--commit-b", required=True)
    b = sub.add_parser("build")
    b.add_argument("--arm", required=True)
    b.add_argument("--scale", required=True)
    b.add_argument("--n", type=int, required=True)
    la = sub.add_parser("latency")
    la.add_argument("--scale", required=True)
    la.add_argument("--n", type=int, required=True)
    sub.add_parser("bar")
    pa = sub.add_parser("paid")
    pa.add_argument("--arm", required=True)
    pa.add_argument("--n", type=int, required=True)
    sub.add_parser("leak")
    sub.add_parser("report")
    rg = sub.add_parser("release-gate")
    rg.add_argument("--pr", type=int, required=True)
    rg.add_argument("--run", type=int, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--live", action="store_true")
    su = sub.add_parser("supersede")
    su.add_argument("--pair", required=True)
    su.add_argument("--ruling", required=True)
    sm = sub.add_parser("smoke")
    sm.add_argument("--arm", required=True)
    for op in ("_s3eq", "_worker", "_plancheck"):
        c = sub.add_parser(op)
        c.add_argument("--arm", default="b")
        c.add_argument("--database", required=True)
        c.add_argument("--scale", required=True)
    return ap


def dispatch(ctx: Ctx, args: argparse.Namespace) -> int:
    if args.cmd == "suite":
        extra = list(args.pytest_args or [])
        if extra and extra[0] == "--":
            extra = extra[1:]
        return cmd_suite(ctx, args.worktree, args.record, extra)
    if args.cmd in ("_s3eq", "_worker", "_plancheck"):
        if not NAME_RE.match(args.database):
            raise Refused(f"bad_name: {args.database}")
        if args.cmd == "_s3eq":
            return child_s3eq(args.database, args.scale)
        if args.cmd == "_worker":
            return child_worker(args.arm, args.database, args.scale)
        return child_plancheck(args.database, args.scale)
    table: dict[str, Callable[[], int]] = {
        "preregister": lambda: cmd_preregister(ctx, args.commit_a, args.commit_b),
        "build": lambda: cmd_build(ctx, args.arm, args.scale, args.n),
        "latency": lambda: cmd_latency(ctx, args.scale, args.n),
        "bar": lambda: cmd_bar(ctx),
        "paid": lambda: cmd_paid(ctx, args.arm, args.n),
        "leak": lambda: cmd_leak(ctx),
        "report": lambda: cmd_report(ctx),
        "release-gate": lambda: cmd_release_gate(ctx, args.pr, args.run),
        "verify": lambda: cmd_verify(ctx, args.live),
        "supersede": lambda: cmd_supersede(ctx, args.pair, args.ruling),
        "smoke": lambda: cmd_smoke(ctx, args.arm),
    }
    if args.cmd not in DRIVER_CMDS:
        return table[args.cmd]()
    lock = loadgate.Lock(DRIVER_LOCK, ctx.lock_dir, ctx.kill)
    if not lock.acquire(f"s4_ab {args.cmd}"):
        owner = loadgate.read_owner(lock.path) or {}
        raise Refused(f"driver_running: {DRIVER_LOCK} is held by pid {owner.get('pid')} ({owner.get('id')}, since "
                      f"{owner.get('started_at')})")
    try:
        return table[args.cmd]()
    finally:
        lock.release()


def main(argv: list[str] | None = None, ctx: Ctx | None = None) -> int:
    args = build_parser().parse_args(argv)
    ctx = ctx or Ctx()
    try:
        return dispatch(ctx, args)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except Stop as exc:
        print(f"stop: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
