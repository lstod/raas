"""Round 3's pre-registered embedder A/B: arm A MiniLM (`main`), arm B BAAI/bge-base-en-v1.5 -> docs/evidence/embedder-ab.json.

    uv run python -m scripts.r3_ab suite [--worktree DIR] [--offline-models] [--record PATH] [-- PYTEST_ARGS...]
    uv run python -m scripts.r3_ab preregister --azure-region R --azure-usd-per-hour P --azure-checked-on D
        --azure-source S --aws-region R --aws-checked-on D --aws-source S
    uv run python -m scripts.r3_ab verify
    uv run python -m scripts.r3_ab integrity
    uv run python -m scripts.r3_ab embed-rate
    uv run python -m scripts.r3_ab build a|b 1x|10x 1..3
    uv run python -m scripts.r3_ab exact a|b 1x|10x
    uv run python -m scripts.r3_ab calibrate
    uv run python -m scripts.r3_ab latency 1x|10x 1..3
    uv run python -m scripts.r3_ab embed-probe
    uv run python -m scripts.r3_ab cost
    uv run python -m scripts.r3_ab bar [--check]
    uv run python -m scripts.r3_ab paid [a|b 1..3]
    uv run python -m scripts.r3_ab leak
    uv run python -m scripts.r3_ab report [--handoff PATH | --check-handoff PATH]
    uv run python -m scripts.r3_ab release-gate fingerprints [--base REF] [--head REF] | ship --pr N --run ID
        | push --run ID | baseline --run ID | rebaseline --pr N --run ID | protection [--changed]
        | ci-costs --run-ids ID... | ac22

The driver runs in `raas-wt/r3`. Everything measured runs as a child process in its arm's worktree
(`raas-wt/r3-a` at H, `raas-wt/r3-b` at S), from the arm's own copy of this module (child ops `_reembed`,
`_embedpass`, `_worker`, `_plancheck`, `_exact`, `_probe`). Arm children get an environment without
`RAAS_EMBEDDING_MODEL`, with the driver's model cache and `HF_HUB_OFFLINE=1`; the driver refuses to start while
`RAAS_EMBEDDING_MODEL` is set. Every command after `preregister` runs `verify` first and refuses out of order.

`suite` is the one way any round-3 pytest runs: it takes the `r3-pytest` lock (waiting up to 30 min), refuses
while another pytest process runs on the host, refuses unless the worktree's `RAAS_SQL_SECRET` hashes like the
main checkout's, and probes a `u_*` login to `raas` after the run. Neither the secret nor its hash is ever printed
or stored.

Exit codes: 0 done (including `unconfirmed` figures), 1 crash, test failure or failed verify, 2 refused, 3 stop
for a gate-keeper ruling.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from app import config, db
from scripts import attrib_10x as attrib
from scripts import loadgate

ROOT = config.ROOT
EVIDENCE_REL = "docs/evidence/embedder-ab.json"
SCRIPT_RELS = ("scripts/r3_ab.py",)
QUESTIONS_REL = "eval/questions.yaml"
GATE_YAML_REL = "eval/gate.yaml"
BASELINE_REL = "eval/baseline.json"
TAG = "r3-embed-prereg"
BASE = "47721a5"
DRIVER_BRANCH = "r3-embedder"
GH_REPO = "lstod/raas"
EVIDENCE_MAX_BYTES = 5_000_000
HOME_RE = re.compile(r"/Users/|/home/")
LOGIN_PROBE_USER = "u001"  # the first user id, sorted, of corpus.directory.build_directory(7)
PYTEST_LOCK = "r3-pytest"
PYTEST_LOCK_WAIT_S = 1800
PYTEST_LOCK_POLL_S = 10
TEST_DB_KEYS = ("RAAS_TEST_DB", "RAAS_AGENT_TEST_DB", "RAAS_TEST_APP_DB")
TEST_DB_RE = re.compile(r"^raas_(agent_)?test(_|$)")
EMBEDDING_ENV = "RAAS_EMBEDDING_MODEL"

# --- frozen at the tag (spec §4) ------------------------------------------------------------------------------
H_PATHS = ("scripts/r3_ab.py", "tests/test_r3_ab.py", "scripts/r3_embed_corpus.py",
           "docs/evidence/r3_embed_corpus-v1-hash-order.py", "scripts/loadgate.py")
S_ALLOWLIST = ("app/embed.py", "app/db.py", "app/retrieval.py", "app/migrations/005_embedding_dim.sql",
               "indexer/run.py", "scripts/embedding_cache.py", "config/deployment.yaml",
               ".github/workflows/ci.yml", ".github/workflows/baseline.yml", "tests/conftest.py",
               "agent/tests/conftest.py", "tests/test_bootstrap.py", "tests/test_embedding_cache.py",
               "tests/test_fingerprint.py", "tests/test_s4_keyword.py", "tests/test_workflows.py",
               "agent/tests/test_cost_guard.py", "tests/test_embedding_dim.py")
CONFIG_LINE = 8
ARMS = ("a", "b")
ARM_KEY = {"a": "A", "b": "B"}
WORKTREES = {"a": "r3-a", "b": "r3-b"}
SCALES = ("1x", "10x")
NAME_RE = re.compile(r"^raas_r3_(a|b)_(1x|10x)_[1-3]$")
BUILD_ORDER = [f"raas_r3_{s}" for s in (
    "a_1x_1", "b_1x_1", "b_1x_2", "a_1x_2", "a_1x_3", "b_1x_3",
    "a_10x_1", "b_10x_1", "b_10x_2", "a_10x_2", "a_10x_3", "b_10x_3")]
PAIR_ORDER = [("10x", 1), ("10x", 2), ("10x", 3), ("1x", 1), ("1x", 2), ("1x", 3)]
PASS_ORDER = {1: "ABBAABBAAB", 2: "BAABBAABBA", 3: "ABBAABBAAB"}
PAID_ORDER = [("a", 1), ("b", 1), ("b", 2), ("a", 2), ("a", 3), ("b", 3)]
PROTECTED = ("raas", "raas_10x")
PROTECTED_RE = re.compile(r"^raas_(q1|q8)_")
SOURCES = {"1x": "source", "10x": "runs/source-10x"}
EXPECTED = {"1x": {"documents": 5366, "chunks": 15881}, "10x": {"documents": 52166, "chunks": 155161}}
CACHE_ROWS = {"1x": 15867, "10x": 155106}
EMBEDDERS = {"a": "fastembed:sentence-transformers/all-MiniLM-L6-v2", "b": "fastembed:BAAI/bge-base-en-v1.5"}
DIMS = {"a": 384, "b": 768}
RELOPTIONS = ["m=32", "ef_construction=200"]
HASH_SOURCE_DBS = {"1x": "raas_q8_b_1x_1", "10x": "raas_q8_b_10x_1"}
V1_SCRIPT_SHA256 = "dc45015ce849dc083be41ab3f7fc85d8950c5eb99a8596b869f4589181cb1a09"
EMBED_SCRIPT_SHA256 = "2fc2337ac4cc6653f921a9d2d5e7f813a276e5667b6489519458e6f106e431ac"
# Paths under the Brain directory (the parent of the main checkout `raas` and of `raas-wt`).
CACHES = {
    "a": {"1x": {"path": "raas-wt/q8/runs/q8-embeddings-1x.npz"},
          "10x": {"path": "raas/.cache/embeddings-10x.npz"}},
    "b": {"1x": {"path": "raas-wt/r3/runs/r3/cache/bge-base-en-v1.5-1x.npz", "batch_order": "hash",
                 "script": "docs/evidence/r3_embed_corpus-v1-hash-order.py", "script_sha256": V1_SCRIPT_SHA256,
                 "log": "raas-wt/r3/runs/r3/embed-1x.log"},
          "10x": {"path": "raas-wt/r3/runs/r3/cache/bge-base-en-v1.5-10x.npz", "batch_order": "length",
                  "script": "scripts/r3_embed_corpus.py", "script_sha256": EMBED_SCRIPT_SHA256,
                  "log": "raas-wt/r3/runs/r3/embed-10x.log"}},
}
MODEL_FILES = {
    "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2", "hf_dir": "models--Qdrant--all-MiniLM-L6-v2-onnx",
               "file": "model.onnx",
               "pinned_sha256": "bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5"},
    "bge": {"model": "BAAI/bge-base-en-v1.5", "hf_dir": "models--Qdrant--bge-base-en-v1.5-onnx-Q",
            "file": "model_optimized.onnx", "pinned_sha256": None},
}
MODEL_CACHE_REL = ".cache/fastembed"
QUERY_PREFIX_LITERAL = "Represent this sentence for searching relevant passages: "
QUERY_PREFIX = {"literal": QUERY_PREFIX_LITERAL, "embedder": EMBEDDERS["b"],
                "applied_to": "every embed_query input of arm B (the question in the first hop, the joined term "
                              "string in the second hop), never to passages",
                "source": "BAAI/bge-base-en-v1.5 model card (README), footnote [1], lines 2674 and 2686"}
F4_TOLERANCE = {"tau_ms": 9.650,
                "derivation": "spread of Q8 arm B's 10x window p95s, 91.349 - 81.699 (docs/evidence/s4-ship.json "
                              ".latency 10x_1..3 .B.p95_ms = 86.121, 91.349, 81.699); same code, machine and method "
                              "as today's arm A; no arm B result used"}
INTEGRITY = {"seed": 20261211, "n": 512, "piece": 64, "min_cosine": 0.99999,
             "sample": "numpy.random.default_rng(20261211).choice(rows, 512, replace=False) over the file's sorted "
                       "hashes",
             "texts_from": dict(HASH_SOURCE_DBS), "embed": "arm B's FastEmbedder.embed in arm B's worktree",
             "on_failure": "exit 3 for a ruling; no B build starts"}
EMBED_RATE = {"seed": 20261212, "n": 1024, "order": ["A", "B", "B", "A"], "attempts": 3, "foreign_cpu_max": 100.0,
              "base_1m": 3.0, "own_allowance_rule": "1 + os.cpu_count()",
              "sample": "numpy.random.default_rng(20261212).choice(n_hashes, 1024, replace=False) over the sorted "
                        "1x expected hash set",
              "texts_from": HASH_SOURCE_DBS["1x"],
              "pieces": "indexer.run's: a first piece of min(64, len // 2), then pieces of 64",
              "threads": "onnxruntime's default for TextEmbedding(model) with no threads argument, both arms",
              "start": "loadgate.wait_for_gate as for a build (1m <= 3.0, 5m <= 4.0, no exclusive process)",
              "validity": "every sample foreign_cpu <= 100; max 1-minute load <= 3.0 + (1 + os.cpu_count()); no "
                          "exclusive process appeared; the host did not sleep",
              "fallback": "the first valid attempt is used (status valid); if none of 3 is valid, the third "
                          "attempt's rates (status unconfirmed)",
              "rows_1x": CACHE_ROWS["1x"], "cold_embedding_seconds": 286.508}
CALIBRATION = {"floor": 2.1, "factor": 1.1, "step": 0.1, "cap": 5.0}
CALIBRATION_RULE = ("Own load = the calibration window's max 1-minute load sample minus the 1-minute load at open "
                    "(Q1's definition). Allowance = max(2.1, 1.1 x the larger arm's own load, rounded up to 0.1), "
                    "capped at 5.0 (limit 8.0), the same for both arms and for every measured window. A calibration "
                    "window must pass the start gate and is redone if the host slept or any sample has foreign_cpu "
                    "> 100; it stores load samples only, no latency figure.")
EMBED_PROBE = {"kind": "query", "warmup": 10, "order": ["A", "B", "B", "A", "A", "B"],
               "inputs": "the query strings of each arm's 1x pair-1 plan check (first and second hop, per question)",
               "calls": {"A": "embed.get_embedder().embed([t])[0]", "B": "embed.embed_query(t)"},
               "cpu": "resource.getrusage(RUSAGE_SELF) user+sys delta per call", "label": "Apple M2, CPU seconds "
               "unscaled"}
AZURE_SKU = "D2pls v6 Linux pay-as-you-go"
AWS_SKU = "c7g.large"
AWS_USD_PER_HOUR = 0.0725
SKU_VCPUS = 2
N_CI_FLOORS = {"n_ci": 2000, "n_push": 1000, "n_bl": 6000}
CI_RUNS = {"cold": 47706557525, "pr": 48451968898, "push": 48453145839, "baseline": 48450161709}
CI_LIMITS_S = {"pr": 2400, "push": 2400, "baseline": 4500}
CI_MARGIN = 0.9
LEDGER = "runs/costs.jsonl"
SPAN_USD_TOL = 1e-8
MATCH_USD_TOL = 1e-6
INFRA_FAILURE_LIST = {
    "a_runner": "the GitHub runner was cancelled or lost before the gate step ran; a job timeout is never an "
                "infrastructure failure in round 3",
    "b_download": "a uv, model or embedding-cache download failed",
    "c_anthropic_api": "the paid step ended `complete: false` or `judge_errors > 0` because of Anthropic API errors "
                       "(HTTP 429 or 5xx, or timeouts) left after the provider's own retries",
}
EXCLUSIVE_PATTERNS = (*loadgate.EXCLUSIVE_PATTERNS, "scripts.attrib_10x", "scripts.second_hop_ab", "indexer.run",
                      "eval.leak_sweep", "eval.run", "agent.live_eval", "biz.seed", "scripts.r3_embed_corpus",
                      "scripts.s4_ab", "scripts.r3_ab")
THRESHOLDS = loadgate.Thresholds(own_allowance_query=2.1, attempts=10, exclusive_patterns=EXCLUSIVE_PATTERNS)
SERVER_SETTINGS = ("server_version", "max_parallel_maintenance_workers", "maintenance_work_mem", "shared_buffers",
                   "work_mem", "effective_cache_size", "random_page_cost", "max_connections", "jit",
                   "plan_cache_mode", "autovacuum", "autovacuum_naptime", "autovacuum_vacuum_scale_factor",
                   "autovacuum_analyze_scale_factor", "autovacuum_vacuum_insert_scale_factor")

DISCLOSURES = {
    "tuning_set": "The 90 eval questions were Q1's tuning set; S4's gain was measured on them, so improvements on "
                  "them may be biased upward.",
    "named_before": "Arm B's embedder, `BAAI/bge-base-en-v1.5`, was named in Liam's work order before any "
                    "measurement; no other model was tried.",
    "query_prefix": "Arm B's questions and second-hop term strings were embedded with the prefix \"Represent this "
                    "sentence for searching relevant passages: \" and passages without it, as the BGE v1.5 model "
                    "card suggests for searching passages relevant to a query; fastembed adds no prefix by default. "
                    "The card also advises picking what works best on one's task, which would have needed a trial "
                    "on the 90 questions; none was run.",
    "pre_tag_embed": "The BGE corpus embeddings were computed before the intent existed, starting at 16:20 on "
                     "2026-12-11: the 1x file in hash order by the first version of the script "
                     "(`docs/evidence/r3_embed_corpus-v1-hash-order.py`, sha256 "
                     "`dc45015ce849dc083be41ab3f7fc85d8950c5eb99a8596b869f4589181cb1a09`), the 10x file in length "
                     "order by `scripts/r3_embed_corpus.py`. Their sha256 and row counts are frozen here, a "
                     "512-vector sample of each was re-embedded after the tag, and their timings are not build or "
                     "query times.",
    "hashes_not_chunks": "Cache files hold distinct chunk hashes (15,867 at 1x, 155,106 at 10x); builds hold chunks "
                         "(15,881 and 155,161).",
    "quantized_bge": "fastembed serves BGE as a quantized ONNX export (`Qdrant/bge-base-en-v1.5-onnx-Q`, "
                     "`model_optimized.onnx`) and MiniLM as a float one (`model.onnx`); the CI-build projection's "
                     "runner factor was measured on MiniLM on a different CPU, so it may not carry over to BGE.",
}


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


def calibration_allowance(own_loads: list[float]) -> float:
    """max(2.1, 1.1 x the larger own load rounded up to 0.1), capped at 5.0 (spec §4 Latency windows)."""
    c = CALIBRATION
    raised = math.ceil(round(c["factor"] * max(own_loads) / c["step"], 9)) * c["step"]
    return round(min(c["cap"], max(c["floor"], raised)), 1)


def median(values: list) -> Any:
    vals = sorted(values)
    return vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2


def spread(values: list) -> Any:
    return max(values) - min(values)


class Refused(Exception):
    """Exit 2: a refusal condition failed (named in the message)."""


class Stop(Exception):
    """Exit 3: stop for a gate-keeper ruling."""


class ProtectedTarget(RuntimeError):
    """A statement the harness never sends: maintenance on any database, or a change outside `raas_r3_*`."""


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
    brain: Path | None = None
    base_ref: str = BASE
    runner: Callable[[list[str], dict, Path], subprocess.CompletedProcess] = run_child
    gh: Callable[[list[str]], str] = run_gh
    ps: Callable[[], str] = ps_text
    connect: Callable[..., Any] = raw_connect
    catalog_factory: Callable[["Ctx"], Any] | None = None
    login_probe: Callable[[], dict] | None = None
    pytest_runner: Callable[[Path, list[str], dict], tuple[int, str]] | None = None
    disk_free_gb: Callable[[], float] = home_free_gb
    perf: Callable[[], float] = time.perf_counter
    th: loadgate.Thresholds = THRESHOLDS
    loadavg: Callable[[], tuple] = os.getloadavg
    foreign: Callable[[], float] | None = None
    clocks: loadgate.Clocks = field(default_factory=loadgate.Clocks)
    busy: Callable[[], list[str]] | None = None
    kill: Callable[[int, int], Any] = os.kill
    lock_dir: Path | None = None
    environ: Mapping[str, str] | None = None
    cpu_count: Callable[[], int | None] = os.cpu_count
    own_pid: int | None = None
    pytest_lock_wait_s: float = PYTEST_LOCK_WAIT_S
    worker_factory: Callable[..., Any] | None = None
    probe_factory: Callable[..., Any] | None = None
    truth_factory: Callable[[str], Any] | None = None
    out: Any = None

    def __post_init__(self):
        self.root = Path(self.root)
        self.wt_parent = Path(self.wt_parent) if self.wt_parent else self.root.parent
        self.worktrees = {a: Path(p) for a, p in (self.worktrees or
                                                  {a: self.wt_parent / WORKTREES[a] for a in ARMS}).items()}

    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self.environ is None else self.environ

    @property
    def pid(self) -> int:
        return os.getpid() if self.own_pid is None else self.own_pid

    @property
    def brain_dir(self) -> Path:
        """The directory holding the main checkout `raas` and `raas-wt`."""
        if self.brain is None:
            self.brain = main_checkout(self.root).parent
        return Path(self.brain)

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
        return self.busy or (lambda: loadgate.busy_processes(self.th.exclusive_patterns, ps=lambda: driver_ps(self)))

    def foreign_fn(self) -> Callable[[], float]:
        return self.foreign or (lambda: loadgate.foreign_cpu(own_pid=self.pid))

    def rel(self, path: str | Path) -> str:
        """`path` relative to the driver checkout, else the worktrees' parent, else the Brain directory."""
        p = Path(path)
        if not p.is_absolute():
            return p.as_posix()
        bases = [self.root, self.wt_parent] + ([Path(self.brain)] if self.brain is not None else [])
        for base in bases:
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


# --- suite guard (plan: One pytest at a time, guarded) -----------------------------------------------------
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


def ps_rows(ps: str) -> list[tuple[int, int, str]]:
    rows = []
    for line in ps.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


def other_pytest(ps: str, own_pid: int | None = None) -> list[str]:
    """Command lines of pytest processes outside this process tree, from `ps -Ao pid,ppid,command`."""
    rows = ps_rows(ps)
    mine = loadgate.own_tree([(p, pp) for p, pp, _ in rows], os.getpid() if own_pid is None else own_pid)
    return [cmd for pid, _, cmd in rows if pid not in mine and runs_pytest(cmd)]


def ancestors(rows: list[tuple[int, int, str]], pid: int) -> set[int]:
    parent = {p: pp for p, pp, _ in rows}
    seen: set[int] = set()
    while pid in parent and parent[pid] not in seen and parent[pid] > 1:
        pid = parent[pid]
        seen.add(pid)
    return seen


def mine(rows: list[tuple[int, int, str]], own_pid: int) -> set[int]:
    """This process's tree and its ancestors (the `uv` and shell wrappers whose command line names this module)."""
    return loadgate.own_tree([(p, pp) for p, pp, _ in rows], own_pid) | ancestors(rows, own_pid)


def driver_ps(ctx: "Ctx") -> str:
    """`pid command` of every process outside the driver's tree and ancestors, for `loadgate.busy_processes`
    (which skips only its own pid)."""
    rows = ps_rows(ctx.ps())
    skip = mine(rows, ctx.pid)
    return "".join(f"{pid} {cmd}\n" for pid, _, cmd in rows if pid not in skip)


def other_drivers(ps: str, own_pid: int) -> list[str]:
    """`pgrep -f scripts.r3_ab`, narrowed to driver commands and child ops outside this tree and its ancestors."""
    rows = ps_rows(ps)
    skip = mine(rows, own_pid)
    return [cmd for pid, _, cmd in rows if pid not in skip and DRIVER_RE.search(cmd)]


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
    """The environment without the keys the driver loaded from its own `.env` (so each child reads its worktree's),
    without `RAAS_EMBEDDING_MODEL` and without an inherited `RAAS_TOKEN_SECRET`; `extra` applies after the drop."""
    drop = env_file_keys(ctx.root / ".env") | {EMBEDDING_ENV, "RAAS_TOKEN_SECRET"}
    env = {k: v for k, v in ctx.env.items() if k not in drop}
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
QUIET_RE = re.compile(r"^(-q+|--quiet)$")


def pytest_counts(output: str) -> dict:
    """Counts from pytest's last summary line; `parsed` is False when there is none (the counts are then not
    evidence of anything)."""
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0, "parsed": False}
    for line in reversed(output.splitlines()):
        found = COUNT_RE.findall(line)
        if found:
            for n, kind in found:
                key = "errors" if kind.startswith("error") else kind
                if key in counts:
                    counts[key] = int(n)
            counts["parsed"] = True
            break
    return counts


def acquire_waiting(ctx: Ctx, lock: loadgate.Lock, owner_id: str, max_wait_s: float) -> bool:
    """Take `lock`, polling while a live process holds it, for at most `max_wait_s`."""
    t0 = ctx.clocks.mono()
    while not lock.acquire(owner_id):
        waited = ctx.clocks.mono() - t0
        if waited >= max_wait_s:
            return False
        ctx.clocks.sleep(min(PYTEST_LOCK_POLL_S, max_wait_s - waited))
    return True


def read_test_db_dims(ctx: Ctx, worktree: Path) -> dict:
    """`atttypmod` of `chunks.embedding` in each of the worktree's test databases (None if absent)."""
    names = [env_file_value(Path(worktree) / ".env", key) for key in TEST_DB_KEYS]
    catalog = ctx.catalog()
    return {name: catalog.column_dim(name) for name in names if name and TEST_DB_RE.match(name)}


def suite_run(ctx: Ctx, worktree: Path, args: list[str] | None = None, offline_models: bool = False
              ) -> tuple[dict, int]:
    """(record, exit code): take `r3-pytest` (2 `pytest_locked`), refuse (2 `pytest_running`, 3 secret), run
    pytest, probe (3 on failure)."""
    worktree = Path(worktree)
    record = {"commit": head(worktree), "worktree": ctx.rel(worktree), "offline_models": offline_models,
              "no_other_pytest": None, "secret_match": None, "login_probe": None, "passed": None, "failed": None,
              "skipped": None}
    lock = loadgate.Lock(PYTEST_LOCK, ctx.lock_dir, ctx.kill, ctx.clocks.wall)
    if not acquire_waiting(ctx, lock, f"r3_ab suite {record['worktree']}", ctx.pytest_lock_wait_s):
        owner = loadgate.read_owner(lock.path) or {}
        ctx.say(f"suite: refused, pytest_locked ({PYTEST_LOCK} held by pid {owner.get('pid')}, {owner.get('id')})")
        record["refused"] = "pytest_locked"
        return record, 2
    try:
        others = other_pytest(ctx.ps(), ctx.pid)
        record["no_other_pytest"] = not others
        if others:
            ctx.say(f"suite: refused, pytest_running ({len(others)} other pytest process(es))")
            record["refused"] = "pytest_running"
            return record, 2
        record["secret_match"] = secret_match(worktree)
        if not record["secret_match"]:
            ctx.say("suite: secret_match: false; RAAS_SQL_SECRET differs from the main checkout's or is unset")
            return record, 3
        extra = {"ANTHROPIC_API_KEY": ""}
        cache = None
        if offline_models:
            cache = Path(tempfile.mkdtemp(prefix="r3-fastembed-"))
            extra.update(HF_HUB_OFFLINE="1", FASTEMBED_CACHE_PATH=str(cache))
        pytest_args = [a for a in args or [] if not QUIET_RE.match(a)]
        code, output = (ctx.pytest_runner or run_pytest)(worktree, pytest_args, child_env(ctx, extra))
        counts = pytest_counts(output)
        record.update(passed=counts["passed"], failed=counts["failed"] + counts["errors"], skipped=counts["skipped"],
                      exit_code=code, summary_parsed=counts["parsed"])
        if cache is not None:
            record["fastembed_cache_empty"] = not any(cache.iterdir())
            if record["fastembed_cache_empty"]:
                cache.rmdir()
            record["test_db_dims"] = read_test_db_dims(ctx, worktree)
        record["login_probe"] = ctx.probe()
        if not record["login_probe"]["ok"]:
            ctx.say(f"suite: login probe as {record['login_probe']['role']} to raas failed")
            return record, 3
        return record, 0 if suite_passed(record) else 1
    finally:
        lock.release()


def suite_passed(record: dict) -> bool:
    """A suite record counts only with exit code 0, a parsed summary and no failures."""
    return record.get("exit_code") == 0 and record.get("summary_parsed") is not False and not record.get("failed")


def cmd_suite(ctx: Ctx, worktree: str | None, record_path: str | None, args: list[str],
              offline_models: bool = False) -> int:
    rec, code = suite_run(ctx, Path(worktree).resolve() if worktree else ctx.root, args, offline_models)
    if record_path:
        write_json_atomic(Path(record_path), rec)
    print(json.dumps(rec, sort_keys=True))
    return code


# --- statement guard (spec §3: read-only databases; only raas_r3_* change) --------------------------------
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
    changes on any database not named like `raas_r3_*`; every non-SELECT statement is logged (SET and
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
                raise ProtectedTarget(f"{kind} on {target!r} refused: only raas_r3_* databases may change")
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
COLUMN_DIM_SQL = ("SELECT a.atttypmod FROM pg_attribute a WHERE a.attrelid = to_regclass('public.chunks') "
                  "AND a.attname = 'embedding' AND NOT a.attisdropped")


class Catalog:
    """Read-only catalog queries, one `LoggedConnection` per database."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.statements: list[dict] = []
        self.counts: dict = {}

    @contextlib.contextmanager
    def conn(self, name: str):
        raw = self.ctx.connect(url_for(name))
        conn = LoggedConnection(raw, name, self.statements, self.counts)
        try:
            yield conn
        finally:
            conn.close()

    def column_dim(self, name: str) -> int | None:
        import psycopg

        try:
            with self.conn(name) as conn:
                row = conn.execute(COLUMN_DIM_SQL).fetchone()
        except psycopg.OperationalError:
            return None
        return int(row[0]) if row and row[0] is not None else None

    def chunk_hashes(self, name: str) -> list[str]:
        """The sorted distinct `chunk_hash` of `name`."""
        with self.conn(name) as conn:
            return [r[0] for r in conn.execute(CHUNK_HASHES_SQL).fetchall()]

    def chunk_texts(self, name: str, hashes: list[str]) -> dict[str, str]:
        """hash -> `embedding_input(title, text)` for `hashes` in `name`, each checked against its hash."""
        from indexer.chunking import chunk_hash, embedding_input

        out = {}
        with self.conn(name) as conn:
            for h, title, text in conn.execute(CHUNK_TEXTS_SQL, (list(hashes),)).fetchall():
                if chunk_hash(title, text) != h:
                    raise Stop(f"chunk_hash mismatch in {name} for {h}")
                out[h] = embedding_input(title, text)
        return out

    def databases(self) -> list[str]:
        with self.conn("postgres") as conn:
            return [r[0] for r in conn.execute(DATABASES_SQL).fetchall()]

    def db_facts(self, name: str) -> dict:
        """`schema_migrations` versions, `count(chunks)` and the `_embedder` row; "absent" where there is none."""
        with self.conn(name) as conn:
            has_migrations, has_chunks, has_cursors = conn.execute(TABLES_SQL).fetchone()
            migrations = ([r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
                          if has_migrations else ABSENT)
            chunks = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0]) if has_chunks else ABSENT
            row = conn.execute(EMBEDDER_ROW_SQL).fetchone() if has_cursors else None
        return {"schema_migrations": migrations, "chunks": chunks, "embedder": row[0] if row else ABSENT}

    def maintenance_workers(self) -> int:
        with self.conn("postgres") as c:
            return int(c.execute("SELECT current_setting('max_parallel_maintenance_workers')::int").fetchone()[0])

    def autovacuum_active(self, names: list[str]) -> list[str]:
        with self.conn("postgres") as c:
            return [r[0] for r in c.execute(AUTOVACUUM_SQL, (list(names),)).fetchall()]

    def server_info(self) -> dict:
        with self.conn("postgres") as c:
            settings = {r[0]: f"{r[1]}{r[2] or ''}" for r in c.execute(
                "SELECT name, setting, unit FROM pg_settings WHERE name = ANY(%s) ORDER BY name",
                (list(SERVER_SETTINGS),)).fetchall()}
            row = c.execute("SELECT default_version FROM pg_available_extensions WHERE name = 'vector'").fetchone()
        return {"pgvector": row[0] if row else None, "server_settings": settings}

    def _check_facts(self, c) -> dict:
        dims = {r[0]: int(r[1]) for r in c.execute(COLUMN_DIMS_SQL).fetchall()}
        idx = c.execute("SELECT reloptions FROM pg_class WHERE relname = 'chunks_embedding'").fetchone()
        row = c.execute(EMBEDDER_ROW_SQL).fetchone()
        pairs = [(str(cid), h) for cid, h in c.execute("SELECT chunk_id, chunk_hash FROM chunks").fetchall()]
        return {"column_dim": {col: dims.get(col) for col in DIM_COLUMNS},
                "reloptions": list(idx[0]) if idx and idx[0] is not None else None,
                "embedder": row[0] if row else None,
                "chunk_hash_set_sha256": hash_set_sha256(h for _, h in pairs),
                "chunk_pairs_sha256": pairs_sha256(pairs)}

    def build_check_facts(self, name: str) -> dict:
        """The facts `verify` re-reads from a build: column dims, reloptions, `_embedder`, both hash sets."""
        with self.conn(name) as c:
            return self._check_facts(c)

    def build_facts(self, name: str, arm: str, source: Path) -> dict:
        with self.conn(name) as c:
            facts = self._check_facts(c)
            facts["documents"] = int(c.execute("SELECT count(*) FROM documents").fetchone()[0])
            facts["chunks"] = int(c.execute("SELECT count(*) FROM chunks").fetchone()[0])
            idx = c.execute("SELECT relfilenode, pg_relation_size(oid) FROM pg_class "
                            "WHERE relname = 'chunks_embedding'").fetchone()
            facts.update(
                relfilenode=int(idx[0]) if idx else None, index_bytes=int(idx[1]) if idx else None,
                tsv_bytes=int(c.execute("SELECT pg_relation_size(to_regclass('chunks_tsv'))").fetchone()[0] or 0),
                embedding_cache_bytes=int(c.execute(
                    "SELECT pg_total_relation_size(to_regclass('embedding_cache'))").fetchone()[0] or 0),
                database_bytes=int(c.execute("SELECT pg_database_size(current_database())").fetchone()[0]),
                lexeme_df_bytes=None, lexeme_df_rows=None, lexeme_df_total=None,
                ts_stat_rows=int(c.execute("SELECT count(*) FROM ts_stat('SELECT tsv FROM chunks')").fetchone()[0]))
            if c.execute("SELECT to_regclass('public.lexeme_df') IS NOT NULL").fetchone()[0]:
                facts["lexeme_df_bytes"] = int(c.execute("SELECT pg_total_relation_size('lexeme_df')").fetchone()[0])
                facts["lexeme_df_rows"] = int(c.execute("SELECT count(*) FROM lexeme_df").fetchone()[0])
                row = c.execute("SELECT n_chunks FROM lexeme_df_total").fetchone()
                facts["lexeme_df_total"] = int(row[0]) if row else None
            row = c.execute("SELECT stats FROM index_runs ORDER BY run_id DESC LIMIT 1").fetchone()
            facts["index_run_stats"] = dict(row[0]) if row and row[0] else {}
            cursors = dict(c.execute("SELECT connector, cursor FROM index_cursors").fetchall())
        facts["pending"] = pending_journal(cursors, source)
        return facts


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


def pairs_sha256(pairs) -> str:
    """sha256 of the sorted `(chunk_id, chunk_hash)` pairs, one `id<TAB>hash` line each."""
    return hashlib.sha256("".join(f"{cid}\t{h}\n" for cid, h in sorted(pairs)).encode("utf-8")).hexdigest()


DIM_COLUMNS = ("chunks", "embedding_cache")
COLUMN_DIMS_SQL = ("SELECT c.relname, a.atttypmod FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
                   "WHERE c.relname IN ('chunks', 'embedding_cache') AND c.relnamespace = 'public'::regnamespace "
                   "AND a.attname = 'embedding' AND NOT a.attisdropped")
AUTOVACUUM_SQL = ("SELECT DISTINCT datname FROM pg_stat_activity WHERE backend_type = 'autovacuum worker' "
                  "AND datname = ANY(%s) ORDER BY datname")
ABSENT = "absent"
CHUNK_HASHES_SQL = "SELECT DISTINCT chunk_hash FROM chunks ORDER BY chunk_hash"
CHUNK_TEXTS_SQL = ("SELECT DISTINCT ON (chunk_hash) chunk_hash, title, text FROM chunks WHERE chunk_hash = ANY(%s) "
                   "ORDER BY chunk_hash")
DATABASES_SQL = "SELECT datname FROM pg_database WHERE NOT datistemplate ORDER BY datname"
TABLES_SQL = ("SELECT to_regclass('public.schema_migrations') IS NOT NULL, to_regclass('public.chunks') IS NOT NULL, "
              "to_regclass('public.index_cursors') IS NOT NULL")
EMBEDDER_ROW_SQL = "SELECT cursor FROM index_cursors WHERE connector = '_embedder'"


# --- caches, hash sets, samples (spec §4 Pre-registration, integrity, embed rate) ---------------------------
def hash_set_sha256(hashes) -> str:
    """sha256 of the sorted distinct hashes, one per line, each ending in a newline."""
    return hashlib.sha256("".join(f"{h}\n" for h in sorted(set(hashes))).encode()).hexdigest()


def list_sha256(items: list[str]) -> str:
    return hashlib.sha256("".join(f"{h}\n" for h in items).encode()).hexdigest()


def draw_sample(sorted_hashes: list[str], seed: int, n: int) -> list[str]:
    """`numpy.random.default_rng(seed).choice(len, n, replace=False)` over `sorted_hashes`, in drawn order."""
    import numpy as np

    idx = np.random.default_rng(seed).choice(len(sorted_hashes), n, replace=False)
    return [sorted_hashes[int(i)] for i in idx]


def npz_shape(path: Path, key: str) -> tuple:
    """The shape of `key` in an `.npz`, from the member's header (nothing decompressed beyond it)."""
    import zipfile

    import numpy as np

    with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as fh:
        version = np.lib.format.read_magic(fh)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return tuple(reader(fh)[0])


def npz_hashes(path: Path) -> list[str]:
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return [str(h) for h in data["chunk_hash"]]


def npz_embedder(path: Path) -> str:
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return str(data["embedder"]) if "embedder" in data.files else ABSENT


def log_events(path: Path) -> list[dict]:
    """The JSON `start` and `done` events of an embed log."""
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("event") in ("start", "done"):
            out.append(ev)
    return out


def cache_path(ctx: Ctx, arm: str, scale: str) -> Path:
    return ctx.brain_dir / CACHES[arm][scale]["path"]


def cache_facts(ctx: Ctx, arm: str, scale: str) -> tuple[dict, list[str]]:
    """(the block's facts for one cache, its sorted distinct hashes)."""
    spec, path = CACHES[arm][scale], cache_path(ctx, arm, scale)
    hashes = npz_hashes(path)
    shape = npz_shape(path, "embedding")
    facts = {"path": spec["path"], "sha256": sha256_file(path), "bytes": path.stat().st_size, "rows": len(hashes),
             "distinct": len(set(hashes)), "width": int(shape[1]) if len(shape) == 2 else 0,
             "embedder": npz_embedder(path), "hash_set_sha256": hash_set_sha256(hashes)}
    if arm == "b":
        log = ctx.brain_dir / spec["log"]
        events = log_events(log) if log.is_file() else []
        facts.update(batch_order=spec["batch_order"], script=spec["script"], script_sha256=spec["script_sha256"],
                     log=spec["log"], log_events=events)
    return facts, sorted(set(hashes))


def cache_problems(arm: str, scale: str, facts: dict, expected: dict) -> list[str]:
    where = f"{ARM_KEY[arm]} {scale} {facts['path']}"
    out = []
    if facts["hash_set_sha256"] != expected["sha256"]:
        out.append(f"hash_set_mismatch: {where} does not hold the hash set of {expected['database']}")
    if not facts["rows"] == facts["distinct"] == CACHE_ROWS[scale]:
        out.append(f"cache_mismatch: {where} has {facts['rows']} rows, {facts['distinct']} distinct, not "
                   f"{CACHE_ROWS[scale]}")
    if facts["width"] != DIMS[arm]:
        out.append(f"cache_mismatch: {where} is {facts['width']} wide, not {DIMS[arm]}")
    if facts["embedder"] != EMBEDDERS[arm]:
        out.append(f"cache_mismatch: {where} names {facts['embedder']!r}, not {EMBEDDERS[arm]!r}")
    if arm == "b":
        kinds = [e["event"] for e in facts["log_events"]]
        done = [e for e in facts["log_events"] if e["event"] == "done"]
        if "start" not in kinds or len(done) != 1 or done[0].get("n") != facts["rows"] \
                or done[0].get("dim") != DIMS["b"]:
            out.append(f"cache_log: {facts['log']} lacks one start and one done event with n {facts['rows']}, "
                       f"dim {DIMS['b']}")
    return out


def model_facts(ctx: Ctx) -> dict:
    out = {}
    for key, m in MODEL_FILES.items():
        found = sorted((ctx.root / MODEL_CACHE_REL / m["hf_dir"] / "snapshots").glob(f"*/{m['file']}"))
        if len(found) != 1:
            raise Refused(f"model_missing: {len(found)} {m['hf_dir']} snapshots hold {m['file']} in "
                          f"{MODEL_CACHE_REL}, not 1")
        sha = sha256_file(found[0])
        if m["pinned_sha256"] and sha != m["pinned_sha256"]:
            raise Stop(f"model_sha: {m['hf_dir']}/{m['file']} has sha256 {sha[:12]}, not the pinned "
                       f"{m['pinned_sha256'][:12]}")
        out[key] = {"model": m["model"], "embedder": f"fastembed:{m['model']}", "hf_dir": m["hf_dir"],
                    "snapshot": found[0].parent.name, "file": m["file"], "model_onnx_sha256": sha}
    return out


# --- references and the read-only manifest (spec §4 Pre-registration) ---------------------------------------
INDEXER_TIMINGS_REL = "docs/evidence/indexer-timings.json"
V1_RUNS_COPY = "runs/r3/r3_embed_corpus-v1-hash-order.py"
READONLY_FILES = ("raas-wt/q8/runs/q8-embeddings-1x.npz", "raas/.cache/embeddings-10x.npz",
                  "raas/.cache/embeddings.npz", "raas/runs/10x-marker.json")
READONLY_TREES = ("raas/runs/source-10x", "raas/source")
READONLY_DB_RE = re.compile(r"^(raas|raas_10x|raas_q1_.+|raas_q8_.+)$")
MANIFEST_DIR = "runs/r3/manifest"


def job_seconds(item: dict) -> float:
    def ts(s):
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (ts(item["completedAt"]) - ts(item["startedAt"])).total_seconds()


def derive_ci(key: str, jobs: dict) -> dict:
    """J (the run's job seconds) and I (its first `indexer.run` step's seconds) from `gh run view --json jobs`."""
    runs = jobs.get("jobs") or []
    if len(runs) != 1:
        raise Refused(f"ci_reference: run {CI_RUNS[key]} has {len(runs)} jobs, not 1")
    job = runs[0]
    steps = [s for s in job.get("steps") or [] if s.get("name") == "indexer.run"]
    if not steps:
        raise Refused(f"ci_reference: run {CI_RUNS[key]} has no indexer.run step")
    return {"job": job["name"], "J_s": job_seconds(job), "I_s": job_seconds(steps[0]),
            "indexer_step": steps[0].get("number")}


def ci_reference(ctx: Ctx) -> dict:
    commands, raw, derived = [], {}, {}
    for key, run_id in CI_RUNS.items():
        args = ["run", "view", str(run_id), "--json", "jobs", "--repo", GH_REPO]
        commands.append("gh " + " ".join(args))
        raw[key] = json.loads(ctx.gh(args))
        derived[key] = derive_ci(key, raw[key])
    return {"commands": commands, "runs": dict(CI_RUNS), "raw": raw, "derived": derived,
            "limits_s": dict(CI_LIMITS_S), "margin": CI_MARGIN}


def cold_reference(ctx: Ctx) -> dict:
    path = ctx.root / INDEXER_TIMINGS_REL
    cold = json.loads(path.read_text(encoding="utf-8")).get("cold")
    if not isinstance(cold, dict) or "embedding_seconds" not in cold:
        raise Refused(f"cold_reference: {INDEXER_TIMINGS_REL} has no .cold.embedding_seconds")
    return {"source": f"{INDEXER_TIMINGS_REL} .cold", "sha256": sha256_file(path), **cold}


def n_ci_params(root: Path) -> dict:
    """The inputs of the `embed_query` count, read from the tree at `root` (S at preregister)."""
    import yaml

    def text(rel):
        return (root / rel).read_text(encoding="utf-8")

    def find(pattern, rel):
        m = re.search(pattern, text(rel), re.M)
        if not m:
            raise Refused(f"n_ci_queries: {pattern!r} not found in {rel}")
        return m.group(1)

    cfg = yaml.safe_load(text("config/deployment.yaml"))
    return {
        "leak_sample": int(find(r"eval\.leak_sweep --sample (\d+)", ".github/workflows/ci.yml")),
        "users_per_doc": int(find(r"^USERS_PER_DOC = (\d+)", "eval/leak_sweep.py")),
        "probe_kinds": 2,
        "ask_probes": int(find(r"^ASK_PROBES = (\d+)", "eval/leak_sweep.py")),
        "questions": len(yaml.safe_load(text(QUESTIONS_REL))),
        "agent_cases": len(yaml.safe_load(text("eval/agent_cases.yaml"))),
        "agent_max_steps": int(cfg["agent"]["max_steps"]),
        "second_hop": bool(cfg["retrieval"]["second_hop"]["enabled"]),
        "baseline_runs": len(find(r"for i in ([\d ]+); do", ".github/workflows/baseline.yml").split()),
    }


def derive_n_ci_queries(p: dict) -> dict:
    """Upper bounds per workflow run: every `answer()` / `second_hop.search` embeds once per hop, every agent model
    turn makes at most one search (one hop); floors 2,000 / 1,000 / 6,000 raise them."""
    hops = 2 if p["second_hop"] else 1
    leak = (p["leak_sample"] * p["users_per_doc"] * p["probe_kinds"] + p["ask_probes"]) * hops
    per_q = p["questions"] * hops
    agent = p["agent_cases"] * p["agent_max_steps"]
    steps = {
        "n_ci": [("eval.leak_sweep --sample", leak), ("eval.retrieval", per_q),
                 ("eval.fingerprint prompt capture", per_q), ("eval.run", per_q), ("agent.live_eval", agent)],
        "n_push": [("eval.leak_sweep --sample", leak), ("eval.retrieval", per_q),
                   ("eval.fingerprint prompt capture", per_q)],
        "n_bl": [("eval.retrieval", per_q)] + [(f"eval.run #{i}", per_q) for i in range(1, p["baseline_runs"] + 1)]
                + [(f"agent.live_eval #{i}", agent) for i in range(1, p["baseline_runs"] + 1)],
    }
    out = {"floors": dict(N_CI_FLOORS), "params": dict(p), "embed_query_per_answer": hops,
           "rule": "leak sweep (sample x users_per_doc x probe_kinds + ask_probes) x hops; eval.retrieval, the "
                   "fingerprint's prompt capture and eval.run questions x hops; agent.live_eval cases x max_steps; "
                   "push runs skip the paid steps; each count is max(floor, derived)",
           "steps": {}, "derived": {}}
    for key, rows in steps.items():
        derived = sum(n for _, n in rows)
        out["steps"][key] = [{"step": name, "embed_query": n} for name, n in rows]
        out["derived"][key] = derived
        out[key] = max(N_CI_FLOORS[key], derived)
    return out


def tree_listing(root: Path) -> str:
    """`<sha256>  <relative path>` per file under `root`, sorted by path."""
    root = Path(root)
    rows = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames.sort()
        for name in filenames:
            p = Path(dirpath) / name
            rows.append((p.relative_to(root).as_posix(), sha256_file(p)))
    return "".join(f"{sha}  {rel}\n" for rel, sha in sorted(rows))


def readonly_manifest(ctx: Ctx) -> tuple[dict, dict[str, str]]:
    """(the manifest, the tree listings); the block holds one sha256 and file count per tree, the listings go to
    `runs/r3/manifest/`. `report` recomputes it with the same function."""
    base = ctx.brain_dir
    files = {}
    for rel in READONLY_FILES:
        p = base / rel
        files[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size} if p.is_file() else {"sha256": ABSENT}
    trees, listings = {}, {}
    for rel in READONLY_TREES:
        p = base / rel
        if not p.is_dir():
            trees[rel] = {"sha256": ABSENT, "files": 0}
            continue
        listing = tree_listing(p)
        listings[rel] = listing
        trees[rel] = {"sha256": hashlib.sha256(listing.encode()).hexdigest(), "files": listing.count("\n"),
                      "listing": f"{MANIFEST_DIR}/{rel.replace('/', '__')}.txt"}
    catalog = ctx.catalog()
    databases = {name: catalog.db_facts(name) for name in catalog.databases() if READONLY_DB_RE.match(name)}
    return {"files": files, "trees": trees, "databases": databases}, listings


def write_listings(ctx: Ctx, manifest: dict, listings: dict[str, str]) -> None:
    for rel, text in listings.items():
        path = ctx.root / manifest["trees"][rel]["listing"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def manifest_differences(before: dict, after: dict, ctx: Ctx | None = None, listings: dict | None = None
                         ) -> list[str]:
    """Every difference between two manifests; for a changed tree, up to 20 changed paths from the listings."""
    out = []
    for section in ("files", "trees", "databases"):
        b, a = before.get(section) or {}, after.get(section) or {}
        for key in sorted(set(b) | set(a)):
            if key not in a:
                out.append(f"{section}.{key}: gone")
            elif key not in b:
                out.append(f"{section}.{key}: new")
            elif canonical(b[key]) != canonical(a[key]):
                changed = sorted(f for f in set(b[key]) | set(a[key]) if b[key].get(f) != a[key].get(f))
                out.append(f"{section}.{key}: {', '.join(changed)} changed")
                if section == "trees" and ctx is not None and listings and key in listings:
                    old = ctx.root / b[key].get("listing", "")
                    if old.is_file():
                        was = set(old.read_text(encoding="utf-8").splitlines())
                        now_ = set(listings[key].splitlines())
                        paths = sorted({ln.split("  ", 1)[1] for ln in was ^ now_})
                        out += [f"{section}.{key}: {p}" for p in paths[:20]]
    return out


# --- pre-registration (spec §4 Pre-registration) ----------------------------------------------------------------
PRICE_ARGS = ("azure_region", "azure_usd_per_hour", "azure_checked_on", "azure_source", "aws_region",
              "aws_checked_on", "aws_source")
TEST_DB_DIM = 384
FREE_GB_10X = {"a": 4.0, "b": 10.0}
BUILD_MAX_WAIT_S = 3600
SPEND = {"planned_usd": 5.94, "worst_case_usd": 15.0, "ledger": LEDGER, "budget_usd": 15,
         "note": "on a free-bar pass only: 6 x (eval.run about 0.69 + agent.live_eval about 0.30); with every eval.run "
                 "repeated the provider's USD 15 stop on the shared ledger ends the stage first, which fails M1"}
FREE_BAR_RULES = {
    "F1": "paraphrase: gain1 = med Q(B,1x) - med Q(A,1x) > spread Q(A,1x), and med Q(B,10x) - med Q(A,10x) >= 0",
    "F2": "recall: med R(B,s) >= med R(A,s) for s = 1x and 10x",
    "F3": "tiers_1x: med H(B,1x) >= med H(A,1x) and med N(B,1x) >= med N(A,1x)",
    "F4": "p95_10x: med_n P95(B,10x,n) <= med_n P95(A,10x,n) + tau (f4_tolerance.tau_ms); undecided if any 10x pair "
          "ended unconfirmed; per-n differences reported",
    "F5": "leaks: leak_rate 0 in all 12 recall passes and both exact cells at each scale; served_leaks 0 in every "
          "window",
    "F6": "ci_fit, never undecided: L_arm = median 1x indexer.run seconds of the arm's builds; r = I_pr / L_A; k_e = "
          "(I_cold - r x (cold indexer_seconds - cold embedding_seconds)) / cold embedding_seconds; E_arm = 15,867 x "
          "s_arm; X_B = r x L_B + k_e x E_B; w_arm = mean probe embed_ms / 1000; Qd(n) = k_e x n x (w_B - w_A); "
          "projected_pr = J_pr - I_pr + X_B + Qd(n_ci); projected_push = J_push - I_push + X_B + Qd(n_push); "
          "projected_baseline = J_bl - I_bl + X_B + 2 x r x (L_B - L_A) + Qd(n_bl); pass iff projected_pr and "
          "projected_push <= 0.9 x 2,400 s and projected_baseline <= 0.9 x 4,500 s; records embed-rate's status",
    "result": "pass iff F1-F6 pass; undecided iff none fails and F4 is undecided; else fail",
}
PAID_RULES = {
    "condition": "free_bar.result == pass, including when F6 is the only failing clause",
    "order": [f"{a}{n}" for a, n in PAID_ORDER],
    "as_q8": "seeding with the role-secret check, one repeat rule, agent.live_eval, the full leak sweep on "
             "raas_r3_b_1x_1 from raas-wt/r3-b, M1-M4, D1-D3 with A's spread, gate_preview_paid, every run's spend "
             "from its ledger byte span within SPAN_USD_TOL",
    "also": "paraphrase judge-correct failures over the hard:paraphrase rows per arm",
}
DECISION_RULE = "result = pass iff free and paid bars pass; undecided iff the free bar is undecided; else fail"
Q7_RULE = ("If the ship PR's or the post-merge push's `gate` run fails or times out because of the embed or cache "
           "handling, F6 is recorded as failed in practice, the PR is not merged, the result is 'doesn't ship as is', "
           "and a CI embedding cache is named as a follow-up.")
Q7_STEPS = ("restore embedding caches", "app.db migrate", "embedding_cache import", "indexer.run",
            "embedding_cache export", "save embedding caches")


def diff_names(root: Path, a: str, b: str) -> list[str]:
    return sorted(git_out(root, "diff", "--name-only", a, b).splitlines())


def config_hunks(root: Path, a: str, b: str) -> list[str]:
    out = git_out(root, "diff", "-U0", a, b, "--", "config/deployment.yaml")
    return [m.group(1) for m in (re.match(r"^(@@ [^@]* @@)", ln) for ln in out.splitlines()) if m]


def git_blob(root: Path, ref: str, path: str) -> bytes | None:
    res = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=root, capture_output=True)
    return res.stdout if res.returncode == 0 else None


def is_ancestor(root: Path, a: str, b: str) -> bool:
    return git(root, "merge-base", "--is-ancestor", a, b).returncode == 0


def path_problems(ctx: Ctx, base: str, h: str, s: str) -> list[str]:
    """H within `H_PATHS` with both embed scripts at their sha256, H..S within `S_ALLOWLIST`, config line 8 only."""
    out = []
    extra = [p for p in diff_names(ctx.root, base, h) if p not in H_PATHS]
    if extra:
        out.append(f"unlisted_path: H touches {extra}, outside H_PATHS")
    s_files = diff_names(ctx.root, h, s)
    extra = [p for p in s_files if p not in S_ALLOWLIST]
    if extra:
        out.append(f"unlisted_path: git diff H S touches {extra}, outside S_ALLOWLIST")
    want = [f"@@ -{CONFIG_LINE} +{CONFIG_LINE} @@"]
    if "config/deployment.yaml" in s_files and config_hunks(ctx.root, h, s) != want:
        out.append(f"unlisted_path: config/deployment.yaml changes {config_hunks(ctx.root, h, s)}, not {want}")
    return out + script_problems(ctx.root, h)


def frozen_scripts() -> dict[str, str]:
    """The two embed scripts committed in H and their frozen sha256."""
    return {CACHES["b"]["1x"]["script"]: V1_SCRIPT_SHA256, CACHES["b"]["10x"]["script"]: EMBED_SCRIPT_SHA256}


def script_problems(root: Path, h: str) -> list[str]:
    """Each frozen script as committed in H (`git show <H>:<path>`) against its frozen sha256."""
    out = []
    for rel, want in frozen_scripts().items():
        blob = git_blob(root, h, rel)
        if blob is None:
            out.append(f"script_sha: {rel} is not in H {h[:12]}")
        elif hashlib.sha256(blob).hexdigest() != want:
            out.append(f"script_sha: {rel} at H has sha256 {hashlib.sha256(blob).hexdigest()[:12]}, "
                       f"not the frozen {want[:12]}")
    return out


def embedding_env_files(ctx: Ctx) -> list[str]:
    """The driver's and the arm worktrees' `.env` files that assign RAAS_EMBEDDING_MODEL; app/config.py loads a
    tree's `.env` into the environment of every process run there, past `child_env`."""
    paths = [ctx.root / ".env", *(ctx.worktrees[a] / ".env" for a in ARMS)]
    return [ctx.rel(p) for p in paths if EMBEDDING_ENV in env_file_keys(p)]


def embedding_env_problem(ctx: Ctx) -> str | None:
    found = embedding_env_files(ctx)
    return f"embedding_model_env: {', '.join(found)} assigns {EMBEDDING_ENV}; remove it" if found else None


def prices(args: argparse.Namespace) -> dict:
    missing = [f"--{k.replace('_', '-')}" for k in PRICE_ARGS if getattr(args, k, None) in (None, "")]
    if missing:
        raise Refused(f"price_missing: {', '.join(missing)}")
    if not float(args.azure_usd_per_hour) > 0:
        raise Refused("price_missing: --azure-usd-per-hour must be above 0")
    return {"aws": {"sku": AWS_SKU, "usd_per_hour": AWS_USD_PER_HOUR, "vcpus": SKU_VCPUS, "region": args.aws_region,
                    "checked_on": args.aws_checked_on, "source": args.aws_source},
            "azure": {"sku": AZURE_SKU, "usd_per_hour": float(args.azure_usd_per_hour), "vcpus": SKU_VCPUS,
                      "region": args.azure_region, "checked_on": args.azure_checked_on, "source": args.azure_source}}


def prereg_commits(ctx: Ctx) -> dict:
    """base, H (arm A's HEAD) and S (arm B's HEAD, and the driver's); refuses on any mismatch or dirty tree."""
    base, h, s = rev(ctx.root, ctx.base_ref), head(ctx.worktrees["a"]), head(ctx.worktrees["b"])
    if not (base and h and s):
        raise Refused(f"unknown commit: base {ctx.base_ref!r}, {WORKTREES['a']} or {WORKTREES['b']} HEAD")
    if head(ctx.root) != s:
        raise Refused(f"driver_not_at_s: the driver is at {head(ctx.root)[:12]}, not S {s[:12]}")
    for name, want in (("H", h), ("S", s)):
        f = ctx.root / "runs" / "r3" / f"{name}.sha"
        if f.is_file() and rev(ctx.root, f.read_text().strip()) != want:
            raise Refused(f"arm_commit_mismatch: runs/r3/{name}.sha is not {want[:12]}")
    if not (is_ancestor(ctx.root, base, h) and is_ancestor(ctx.root, h, s)) or h == s:
        raise Refused("lineage: H must descend from the base and S from H")
    dirty = [ctx.rel(p) for p in (ctx.root, ctx.worktrees["a"], ctx.worktrees["b"]) if not clean(p)]
    if dirty:
        raise Refused(f"dirty_tree: {', '.join(dirty)} has uncommitted changes")
    return {"base": base, "H": h, "S": s}


def ledger_bytes(ctx: Ctx) -> bytes:
    path = ctx.root / LEDGER
    return path.read_bytes() if path.exists() else b""


def ledger_at(raw: bytes) -> dict:
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "lines": raw.count(b"\n")}


def nulls(obj: Any, where: str = "") -> list[str]:
    if obj is None:
        return [where or "."]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in nulls(v, f"{where}.{k}")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in nulls(v, f"{where}[{i}]")]
    return []


def has_home_path(text: str) -> bool:
    return bool(HOME_RE.search(text)) or str(Path.home()) in text


def load_gate_block(ctx: Ctx, cpu: int) -> dict:
    th = ctx.th
    thresholds = th.as_dict()
    if thresholds["own_allowance_build"] is None:
        thresholds["own_allowance_build"] = "1 + max_parallel_maintenance_workers, read per build (Q8)"
    return {"thresholds": thresholds, "query_allowance": th.own_allowance_query,
            "limit_query_1m": th.limit_1m("query"),
            "build": {"rule": "Q8's: 1 + max_parallel_maintenance_workers; one gated window, its own budget, max wait "
                              f"{BUILD_MAX_WAIT_S} s, unconfirmed fallback", "max_wait_s": BUILD_MAX_WAIT_S},
            "embed_rate": {"own_allowance": 1.0 + cpu, "limit_1m": EMBED_RATE["base_1m"] + 1.0 + cpu},
            "driver_lock": DRIVER_LOCK, "pytest_lock": PYTEST_LOCK}


def preregistration(ctx: Ctx, args: argparse.Namespace, *, commits: dict, caches: dict, expected: dict,
                    samples: dict, models: dict, ci: dict, cold: dict, n_ci: dict, manifest: dict, suites: dict,
                    cpu: int) -> dict:
    h, s = commits["H"], commits["S"]
    return {
        "tag": TAG, "round": 3, "evidence": EVIDENCE_REL,
        "commits": dict(commits),
        "arms": {"A": {"commit": h, "worktree": WORKTREES["a"], "embedder": EMBEDDERS["a"], "dim": DIMS["a"]},
                 "B": {"commit": s, "worktree": WORKTREES["b"], "embedder": EMBEDDERS["b"], "dim": DIMS["b"]}},
        "h_paths": list(H_PATHS), "s_allowlist": list(S_ALLOWLIST), "config_line": CONFIG_LINE,
        "diffs": {"base_H": diff_names(ctx.root, commits["base"], h), "H_S": diff_names(ctx.root, h, s),
                  "config_hunks": config_hunks(ctx.root, h, s)},
        "v1_copy": {"path": CACHES["b"]["1x"]["script"], "runs_copy": V1_RUNS_COPY,
                    "sha256": CACHES["b"]["1x"]["script_sha256"]},
        "databases": {"pattern": NAME_RE.pattern, "order": list(BUILD_ORDER), "keep": True,
                      "expected": EXPECTED, "dims": DIMS, "reloptions": RELOPTIONS, "free_gb_10x": FREE_GB_10X,
                      "server_settings": list(SERVER_SETTINGS)},
        "orders": {"builds": list(BUILD_ORDER), "pairs": [f"{sc}_{n}" for sc, n in PAIR_ORDER],
                   "pass_order": {str(n): o for n, o in PASS_ORDER.items()},
                   "paid": [f"{a}{n}" for a, n in PAID_ORDER]},
        "caches": caches,
        "expected_hash_sets": expected,
        "hash_set_rule": hash_set_sha256.__doc__,
        "query_prefix": dict(QUERY_PREFIX),
        "f4_tolerance": dict(F4_TOLERANCE),
        "integrity": {**INTEGRITY, "sample_sha256": samples["integrity"]},
        "embed_rate": {**EMBED_RATE, "sample_sha256": samples["embed_rate"], "cpu_count": cpu,
                       "own_allowance": 1.0 + cpu, "limit_1m": EMBED_RATE["base_1m"] + 1.0 + cpu},
        "embed_probe": dict(EMBED_PROBE),
        "load_allowance": {"rule": CALIBRATION_RULE, **CALIBRATION},
        "load_gate": load_gate_block(ctx, cpu),
        "ci_reference": ci, "cold_reference": cold, "n_ci_queries": n_ci,
        "prices": prices(args),
        "models": models,
        "model_env": {"FASTEMBED_CACHE_PATH": f"raas-wt/r3/{MODEL_CACHE_REL}", "HF_HUB_OFFLINE": "1",
                      "removed": EMBEDDING_ENV},
        "readonly_manifest": manifest,
        "free_bar": FREE_BAR_RULES, "paid": PAID_RULES, "decision_rule": DECISION_RULE,
        "q7_rule": {"sentence": Q7_RULE, "steps": list(Q7_STEPS), "timeout": "a job timeout counts"},
        "infra_failure_list": INFRA_FAILURE_LIST,
        "spend": dict(SPEND),
        "suites": suites,
        "disclosures": dict(DISCLOSURES),
        "questions_sha256": sha256_file(ctx.root / QUESTIONS_REL),
        "written_at": now(),
    }


def cmd_preregister(ctx: Ctx, args: argparse.Namespace) -> int:
    """Every refusal comes before anything is written (exit 2)."""
    if ctx.evidence_path.exists():
        raise Refused(f"evidence_exists: {EVIDENCE_REL} exists; the pre-registration is written once")
    prices(args)
    problem = embedding_env_problem(ctx)
    if problem:
        raise Refused(problem)
    commits = prereg_commits(ctx)
    problems = path_problems(ctx, commits["base"], commits["H"], commits["S"])
    if problems:
        raise Refused("; ".join(problems))
    v1 = ctx.root / V1_RUNS_COPY
    if not v1.is_file() or sha256_file(v1) != V1_SCRIPT_SHA256:
        raise Refused(f"script_sha: {V1_RUNS_COPY} is missing or differs from the committed copy")
    missing = [c["path"] for a in ARMS for c in CACHES[a].values() if not (ctx.brain_dir / c["path"]).is_file()]
    if missing:
        raise Refused(f"cache_missing: {', '.join(missing)}")
    if not (ctx.root / LEDGER).is_file():
        raise Refused(f"ledger_missing: {LEDGER} (T1 creates it)")
    catalog = ctx.catalog()
    expected, expected_hashes = {}, {}
    for scale in SCALES:
        hashes = sorted(set(catalog.chunk_hashes(HASH_SOURCE_DBS[scale])))
        expected_hashes[scale] = hashes
        expected[scale] = {"database": HASH_SOURCE_DBS[scale], "n": len(hashes), "sha256": hash_set_sha256(hashes)}
    caches, b_hashes = {ARM_KEY[a]: {} for a in ARMS}, {}
    for arm in ARMS:
        for scale in SCALES:
            facts, hashes = cache_facts(ctx, arm, scale)
            problems += cache_problems(arm, scale, facts, expected[scale])
            caches[ARM_KEY[arm]][scale] = facts
            if arm == "b":
                b_hashes[scale] = hashes
    if problems:
        raise Refused("; ".join(problems))
    samples = {"integrity": {sc: list_sha256(draw_sample(b_hashes[sc], INTEGRITY["seed"], INTEGRITY["n"]))
                             for sc in SCALES},
               "embed_rate": list_sha256(draw_sample(expected_hashes["1x"], EMBED_RATE["seed"], EMBED_RATE["n"]))}
    models = model_facts(ctx)
    ci, cold = ci_reference(ctx), cold_reference(ctx)
    n_ci = derive_n_ci_queries(n_ci_params(ctx.root))
    manifest, listings = readonly_manifest(ctx)
    suites = {}
    for key, arm, offline in (("H", "a", False), ("S", "b", True)):
        rec, code = suite_run(ctx, ctx.worktrees[arm], offline_models=offline)
        suites[key] = rec
        if code == 2:
            raise Refused(f"{rec.get('refused')}: suite {key}")
        if code == 3:
            raise Stop(f"suite {key}: secret_match {rec['secret_match']}, login_probe {rec['login_probe']}")
        if code != 0 or rec["failed"]:
            raise Refused(f"suite_failed: suite {key} failed {rec['failed']} (exit {rec.get('exit_code')})")
        dims = list((rec.get("test_db_dims") or {}).values())
        if offline and not (rec["fastembed_cache_empty"] and len(dims) == len(TEST_DB_KEYS)
                            and all(d == TEST_DB_DIM for d in dims)):
            raise Refused(f"suite_failed: suite {key} fastembed_cache_empty {rec['fastembed_cache_empty']}, "
                          f"test_db_dims {rec.get('test_db_dims')}")
    block = ctx.relativize(preregistration(
        ctx, args, commits=commits, caches=caches, expected=expected, samples=samples, models=models, ci=ci,
        cold=cold, n_ci=n_ci, manifest=manifest, suites=suites, cpu=int(ctx.cpu_count() or 0)))
    block["spend"]["ledger_at_prereg"] = ledger_at(ledger_bytes(ctx))
    found = nulls(block)
    if found:
        raise Refused(f"null_field: the block holds null at {', '.join(found[:5])}")
    text = json.dumps(block, sort_keys=True)
    if has_home_path(text):
        raise Refused("home_path: the block holds a home path")
    if len(text.encode()) >= EVIDENCE_MAX_BYTES:
        raise Refused(f"evidence_size: the block is {len(text.encode())} bytes")
    sha = block_sha256(block)
    Evidence(ctx.evidence_path, {"preregistration": block, "preregistration_sha256": sha}).save()
    write_listings(ctx, manifest, listings)
    ctx.say(f"preregister: wrote {EVIDENCE_REL} (preregistration_sha256 {sha[:12]})")
    return 0


# --- verify and order (spec §4 CLI: every command after preregister runs verify first) -----------------------
HARNESS_RELS = ("scripts/r3_ab.py", "tests/test_r3_ab.py")


@dataclass
class PreregState:
    tag_sha: str
    block_sha256: str
    block: dict


def build_name(arm: str, scale: str, n: int) -> str:
    return f"raas_r3_{arm}_{scale}_{n}"


def pair_key(scale: str, n: int) -> str:
    return f"{scale}_{n}"


def name_arm(name: str) -> str | None:
    m = NAME_RE.match(name or "")
    return m.group(1) if m else None


def started(rec: dict | None) -> str:
    return (rec or {}).get("started_at") or ""


def order_error(step: str, data: dict, *, name: str | None = None, pair: tuple[str, int] | None = None) -> str | None:
    integrity, rate = data.get("integrity") or {}, data.get("embed_rate") or {}
    builds, recall, latency = data.get("builds") or {}, data.get("recall") or {}, data.get("latency") or {}

    def scored(b: str) -> bool:
        return b in builds and b in recall and not recall[b].get("violations")

    all_recalled = all(scored(b) for b in BUILD_ORDER)
    windows_1x = all(pair_key("1x", n) in latency for n in (1, 2, 3))
    if step == "integrity":
        if integrity:
            return "order: integrity is recorded; a re-run needs a gate-keeper ruling"
        if builds:
            return "order: integrity runs before any build"
    elif step == "embed-rate":
        if not integrity.get("pass"):
            return "order: embed-rate runs after a passing integrity check"
        if rate.get("status"):
            return "order: embed-rate is recorded"
        if builds:
            return "order: embed-rate runs before the first build"
    elif step == "build":
        if name_arm(name) == "b" and not integrity.get("pass"):
            return "order: no B build starts before a passing integrity check"
        if not rate.get("status"):
            return "order: embed-rate runs before the first build"
        for prev in BUILD_ORDER[:BUILD_ORDER.index(name)]:
            if not scored(prev):
                return f"order: {prev} must be built and recall-scored before {name}"
    elif step == "exact":
        if not all_recalled:
            return "order: exact cells run after all 12 builds and their recall passes"
    elif step == "calibrate":
        cells = [c for c in (data.get("diagnostic_exact") or {}).values() if c.get("valid") is not False]
        if not all_recalled or len(cells) < 4:
            return "order: calibration runs after all builds, recall passes and the four exact cells"
        if latency:
            return "order: calibration runs before the first window"
    elif step == "latency":
        if (data.get("load_calibration") or {}).get("allowance") is None:
            return "order: calibrate runs before the first window"
        for prev in PAIR_ORDER[:PAIR_ORDER.index(pair)]:
            if pair_key(*prev) not in latency:
                return f"order: pair {pair_key(*prev)} runs before {pair_key(*pair)}"
    elif step == "embed-probe":
        if not windows_1x:
            return "order: embed-probe runs after the 1x windows"
    elif step == "cost":
        if not data.get("embed_probe"):
            return "order: cost comes after embed-probe"
    elif step == "bar":
        if not data.get("embed_probe"):
            return "order: bar comes after the embed probe"
        if not all_recalled or not all(pair_key(*p) in latency for p in PAIR_ORDER):
            return "order: bar needs all 12 recall passes and all six windows"
    elif step in ("paid", "leak"):
        fb = data.get("free_bar") or {}
        if not fb:
            return f"free_bar_not_pass: no free bar is recorded ({step} comes after bar)"
        if fb.get("result") != "pass":
            return f"free_bar_not_pass: free_bar.result is {fb.get('result')!r}"
    elif step == "bar-check":
        if not data.get("free_bar"):
            return "order: bar --check needs a recorded free bar"
    elif step == "report":
        if not data.get("free_bar") or not data.get("cost"):
            return "order: report comes after cost and bar"
    elif step in ("handoff", "release-gate"):
        if data.get("complete") is not True:
            return f"order: {step} comes after report"
    return None


def prereg_state(ctx: Ctx) -> PreregState:
    """The tag on origin and its block; raises Refused naming the first failure."""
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
    if not is_ancestor(root, local, "HEAD"):
        raise Refused(f"HEAD does not descend from {TAG}")
    dirty = git(root, "status", "--porcelain", "--", *HARNESS_RELS)
    if dirty.returncode != 0 or dirty.stdout.strip():
        raise Refused("uncommitted changes in " + " or ".join(HARNESS_RELS))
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
            raise Refused(f"ledger_link: {ctx.rel(link)} does not resolve to {LEDGER} of the driver")


def deviation_problem(ctx: Ctx, tag_sha: str, data: dict) -> str | None:
    """Every commit in `<tag>..r3-embedder` touching the harness has a numbered `deviations` entry, and back."""
    branch = rev(ctx.root, f"refs/heads/{DRIVER_BRANCH}") or head(ctx.root)
    commits = git_out(ctx.root, "rev-list", "--reverse", f"{tag_sha}..{branch}", "--", *HARNESS_RELS).split()
    entries = data.get("deviations") or []
    for i, d in enumerate(entries, start=1):
        if d.get("n") != i or not all(d.get(k) for k in ("ruling", "commit", "change", "affects")):
            return f"deviations[{i - 1}] needs n {i}, ruling, commit, change and affects"
    by_commit = {rev(ctx.root, str(d["commit"])): d["n"] for d in entries}
    missing = [c for c in commits if c not in by_commit]
    if missing:
        return (f"commit {missing[0][:12]} touches {' or '.join(HARNESS_RELS)} after {TAG} with no numbered "
                f"deviations entry")
    stray = [n for c, n in by_commit.items() if c not in commits]
    return f"deviations {stray} name no harness commit in {TAG}..{DRIVER_BRANCH}" if stray else None


def stamped_records(data: dict) -> list[tuple[str, dict]]:
    out = [(f"runs[{i}]", r) for i, r in enumerate(data.get("runs") or [])]
    for key in ("integrity", "embed_rate", "load_calibration", "embed_probe", "cost", "free_bar"):
        if data.get(key):
            out.append((key, data[key]))
    for key in ("builds", "recall", "diagnostic_exact", "latency"):
        out += [(f"{key}.{k}", v) for k, v in (data.get(key) or {}).items()]
    paid = data.get("paid") or {}
    out += [(f"paid.seeding[{i}]", r) for i, r in enumerate(paid.get("seeding") or [])]
    out += [(f"paid.runs[{i}]", r) for i, r in enumerate(paid.get("runs") or [])]
    if paid.get("leak_full"):
        out.append(("paid.leak_full", paid["leak_full"]))
    return out


def evidence_order_problem(data: dict) -> str | None:
    builds = data.get("builds") or {}
    integrity, rate = data.get("integrity") or {}, data.get("embed_rate") or {}
    ordered = sorted(builds, key=lambda n: builds[n].get("order_index", 0))
    if ordered != BUILD_ORDER[:len(ordered)]:
        return f"builds ran as {ordered}, not in the pre-registered order"
    b_starts = [started(builds[n]) for n in ordered if name_arm(n) == "b"]
    if b_starts and (not integrity.get("pass") or not integrity.get("finished_at")
                     or integrity["finished_at"] > min(b_starts)):
        return "a B build started before a passing integrity check finished"
    starts = [started(builds[n]) for n in ordered]
    if starts and (not rate.get("status") or not rate.get("finished_at") or rate["finished_at"] > min(starts)):
        return "a build started before embed-rate finished"
    calibration = data.get("load_calibration") or {}
    windows = [started(w) for w in (data.get("latency") or {}).values()]
    if windows and (not calibration or (calibration.get("finished_at") or "") > min(windows)):
        return "a window started before the load calibration"
    return None


def integrity_problem(block: dict, data: dict) -> str | None:
    rec = data.get("integrity")
    if not rec:
        return None
    for scale in SCALES:
        r, b = rec.get(scale) or {}, block["caches"]["B"][scale]
        if r.get("sample_sha256") != block["integrity"]["sample_sha256"][scale]:
            return f"integrity.{scale} sample is not the pre-registered one"
        if r.get("sha256") != b["sha256"] or r.get("rows") != b["rows"]:
            return f"integrity.{scale} sha256 or rows differ from the block's"
    passed = all((rec.get(s) or {}).get("pass") for s in SCALES)
    return None if rec.get("pass") is passed else f"integrity.pass is {rec.get('pass')}, its scales say {passed}"


def embed_rate_problem(block: dict, data: dict) -> str | None:
    rec = data.get("embed_rate")
    if not rec:
        return None
    attempts = rec.get("attempts") or []
    if not 1 <= len(attempts) <= EMBED_RATE["attempts"]:
        return f"embed_rate has {len(attempts)} attempts"
    if rec.get("sample_sha256") != block["embed_rate"]["sample_sha256"]:
        return "embed_rate sample is not the pre-registered one"
    for a in attempts:
        if [p.get("arm") for p in a.get("passes") or []] != EMBED_RATE["order"]:
            return f"embed_rate attempt {a.get('attempt')} order is not A, B, B, A"
        for p in a["passes"]:
            if not (isinstance(p.get("seconds"), (int, float)) and isinstance(p.get("load_s"), (int, float))
                    and p.get("timer") == "embed calls only, started after the load returned"):
                return f"embed_rate attempt {a.get('attempt')} pass {p.get('order_index')} lacks separate load_s"
    if not rec.get("status"):
        return None
    valid = [a["attempt"] for a in attempts if a.get("valid")]
    want = ("valid", valid[0]) if valid else ("unconfirmed", attempts[-1]["attempt"])
    if (rec["status"], rec.get("used_attempt")) != want or (not valid and len(attempts) != EMBED_RATE["attempts"]):
        return f"embed_rate status {rec['status']} / attempt {rec.get('used_attempt')} breaks the rule ({want})"
    return None


def verify_checks(ctx: Ctx, data: dict, raw_text: str) -> list[tuple[str, Callable[[], str | None]]]:
    state: dict[str, PreregState] = {}

    def tag() -> str | None:
        try:
            st = prereg_state(ctx)
        except Refused as exc:
            return str(exc)
        state["s"] = st
        files = git_out(ctx.root, "diff-tree", "--no-commit-id", "--name-only", "-r", st.tag_sha).splitlines()
        if files != [EVIDENCE_REL]:
            return f"{TAG} commit holds {files}, not only {EVIDENCE_REL}"
        if rev(ctx.root, f"{st.tag_sha}^") != st.block["commits"]["S"]:
            return f"the parent of {TAG} is not S"
        return None

    def block() -> str | None:
        b = data["preregistration"]
        if block_sha256(b) != data.get("preregistration_sha256"):
            return "preregistration_sha256 does not match the block"
        found = nulls(b)
        if found:
            return f"the block holds null at {', '.join(found[:5])}"
        return None if b.get("disclosures") == DISCLOSURES else "the block's disclosures differ from the six sentences"

    def arms() -> str | None:
        try:
            for arm in ARMS:
                arm_check(ctx, state["s"], arm)
            ledger_check(ctx)
        except Refused as exc:
            return str(exc)
        return None

    def allowlist() -> str | None:
        c = data["preregistration"]["commits"]
        problems = path_problems(ctx, c["base"], c["H"], c["S"])
        return "; ".join(problems) if problems else None

    def caches() -> str | None:
        for arm_key, scales in data["preregistration"]["caches"].items():
            for scale, rec in scales.items():
                path = ctx.brain_dir / rec["path"]
                if not path.is_file() or sha256_file(path) != rec["sha256"]:
                    return f"cache {arm_key} {scale} {rec['path']} is missing or its sha256 changed"
        return None

    def deviations() -> str | None:
        return deviation_problem(ctx, state["s"].tag_sha, data)

    def stamps() -> str | None:
        for where, rec in stamped_records(data):
            if rec.get("prereg_block_sha256") != data["preregistration_sha256"] \
                    or rec.get("prereg_sha") != state["s"].tag_sha:
                return f"{where} lacks the tag's commit or the block's sha256"
        return None

    def order() -> str | None:
        return evidence_order_problem(data)

    def integrity() -> str | None:
        return integrity_problem(data["preregistration"], data)

    def embed_rate() -> str | None:
        return embed_rate_problem(data["preregistration"], data)

    def hygiene() -> str | None:
        if has_home_path(raw_text):
            return "the evidence holds a home path"
        n = len(raw_text.encode("utf-8"))
        return f"the file is {n} bytes, not under {EVIDENCE_MAX_BYTES}" if n >= EVIDENCE_MAX_BYTES else None

    return [("tag", tag), ("block", block), ("model_env", lambda: embedding_env_problem(ctx)), ("arms", arms),
            ("allowlist", allowlist), ("caches", caches),
            ("deviations", deviations), ("stamps", stamps), ("order", order), ("integrity", integrity),
            ("embed_rate", embed_rate), ("builds", lambda: builds_problem(ctx, data)),
            ("recall", lambda: recall_problem(ctx, data)), ("exact", lambda: exact_problem(data)),
            ("calibration", lambda: calibration_problem(data)), ("windows", lambda: windows_problem(data)),
            ("probe", lambda: probe_problem(data)),
            ("free_bar", lambda: "; ".join(bar_problems(data)) or None if data.get("free_bar") else None),
            ("paid", lambda: paid_problem(ctx, data)), ("hygiene", hygiene)]


def verify_problems(ctx: Ctx, skip: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """(check, problem) for every failing check, stopping at the first (later checks rely on earlier ones)."""
    try:
        raw_text = ctx.evidence_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        data["preregistration"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [("evidence", f"{EVIDENCE_REL}: {type(exc).__name__}: {exc}")]
    out = []
    for name, check in verify_checks(ctx, data, raw_text):
        if name in skip:
            continue
        try:
            problem = check()
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        out.append((name, problem))
        if problem:
            break
    return out


def cmd_verify(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    for name, problem in verify_problems(ctx):
        print(f"verify: {'FAIL' if problem else 'ok'} {name}{': ' + problem if problem else ''}")
        if problem:
            return 1
    return 0


def require_prereg(ctx: Ctx, step: str, skip: tuple[str, ...] = (), **order) -> tuple[PreregState, Evidence]:
    """`verify` (less the `skip` checks), then the order rules; refuses (exit 2) before any database connection
    or child."""
    for name, problem in verify_problems(ctx, skip):
        if problem:
            raise Refused(f"verify {name}: {problem}")
    state = prereg_state(ctx)
    ev = Evidence.load(ctx.evidence_path)
    reason = order_error(step, ev.data, **order)
    if reason:
        raise Refused(reason)
    return state, ev


def stamp(state: PreregState, record: dict) -> dict:
    return {**record, "prereg_sha": state.tag_sha, "prereg_block_sha256": state.block_sha256}


def script_sha(root: Path) -> str:
    h = hashlib.sha256()
    for rel in HARNESS_RELS:
        path = Path(root) / rel
        h.update(rel.encode())
        h.update(path.read_bytes() if path.exists() else b"")
    return h.hexdigest()


def record_run(ctx: Ctx, ev: Evidence, state: PreregState, cmd: str, args: dict) -> None:
    ev.data.setdefault("prereg_tag", TAG)
    ev.data["prereg_sha"] = state.tag_sha
    ev.data.setdefault("runs", []).append(stamp(state, {
        "cmd": cmd, "args": args, "started_at": now(), "driver_sha": head(ctx.root),
        "arm_shas": {ARM_KEY[a]: head(ctx.worktrees[a]) for a in ARMS}, "script_sha256": script_sha(ctx.root)}))
    ev.save()


def model_env(ctx: Ctx) -> dict:
    return {"FASTEMBED_CACHE_PATH": str(ctx.root / MODEL_CACHE_REL), "HF_HUB_OFFLINE": "1"}


def run_in_arm(ctx: Ctx, state: PreregState, arm: str, cmd: list[str], extra_env: dict | None = None
               ) -> subprocess.CompletedProcess:
    arm_check(ctx, state, arm)
    return ctx.runner(cmd, child_env(ctx, {**model_env(ctx), **(extra_env or {})}), ctx.worktrees[arm])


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
    return ["uv", "run", "python", "-m", "scripts.r3_ab", op, *args]


# --- integrity (spec §4 Post-tag integrity check) ------------------------------------------------------------
def cosines(a, b):
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def integrity_scale(ctx: Ctx, state: PreregState, catalog, scale: str) -> dict:
    import numpy as np

    block = state.block
    want = block["caches"]["B"][scale]
    path = ctx.brain_dir / want["path"]
    rec = {"path": want["path"], "started_at": now(), "seed": INTEGRITY["seed"], "n": INTEGRITY["n"],
           "min_cosine_required": INTEGRITY["min_cosine"], "texts_from": HASH_SOURCE_DBS[scale]}
    rec["sha256"] = sha256_file(path)
    with np.load(path, allow_pickle=False) as data:
        hashes = [str(h) for h in data["chunk_hash"]]
        vectors = data["embedding"]
    rec.update(rows=len(hashes), sha_ok=rec["sha256"] == want["sha256"], rows_ok=len(hashes) == want["rows"])
    row_of = {h: i for i, h in enumerate(hashes)}
    sample = draw_sample(sorted(row_of), INTEGRITY["seed"], INTEGRITY["n"])
    rec["sample_sha256"] = list_sha256(sample)
    rec["sample_ok"] = rec["sample_sha256"] == block["integrity"]["sample_sha256"][scale]
    texts = catalog.chunk_texts(HASH_SOURCE_DBS[scale], sample)
    missing = [h for h in sample if h not in texts]
    rec["texts_missing"] = len(missing)
    if not (rec["sha_ok"] and rec["rows_ok"] and rec["sample_ok"]) or missing:
        rec.update(n_pass=0, min_cosine=0.0, max_abs_diff=0.0, finished_at=now(), **{"pass": False})
        return rec
    with tempfile.TemporaryDirectory(prefix="r3-reembed-") as tmp:
        texts_path, out_path = Path(tmp) / "texts.json", Path(tmp) / "vectors.npy"
        texts_path.write_text(json.dumps([texts[h] for h in sample]), encoding="utf-8")
        res = run_in_arm(ctx, state, "b", self_cmd("_reembed", "--arm", "b", "--texts", str(texts_path),
                                                   "--out", str(out_path)))
        child = last_json(res.stdout)
        if res.returncode != 0 or not out_path.is_file():
            raise RuntimeError(f"_reembed {scale} exited {res.returncode}: {child}")
        fresh = np.load(out_path, allow_pickle=False)
    cached = np.asarray(vectors[[row_of[h] for h in sample]], dtype=np.float32)
    if fresh.shape != cached.shape:
        raise Stop(f"integrity {scale}: re-embedded shape {fresh.shape}, cached {cached.shape}")
    cos = cosines(fresh, cached)
    rec.update(n_pass=int((cos >= INTEGRITY["min_cosine"]).sum()), min_cosine=float(cos.min()),
               max_abs_diff=float(np.abs(fresh.astype(np.float64) - cached).max()), embedder=child.get("embedder"),
               finished_at=now())
    rec["pass"] = rec["n_pass"] == INTEGRITY["n"]
    return rec


def cmd_integrity(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    state, ev = require_prereg(ctx, "integrity")
    record_run(ctx, ev, state, "integrity", {})
    catalog = ctx.catalog()
    rec: dict = {"started_at": now()}
    for scale in SCALES:
        rec[scale] = integrity_scale(ctx, state, catalog, scale)
        r = rec[scale]
        ctx.say(f"integrity {scale}: sha_ok {r['sha_ok']} rows {r['rows']} n_pass {r['n_pass']}/{INTEGRITY['n']} "
                f"min_cosine {r['min_cosine']:.6f}")
    rec.update(finished_at=now(), **{"pass": all(rec[s]["pass"] for s in SCALES)})
    ev.data["integrity"] = stamp(state, rec)
    ev.save()
    if not rec["pass"]:
        raise Stop("integrity failed; no B build starts (rule: re-embed that cache post-tag with its timing "
                   "disclosed, or record undecided)")
    return 0


def child_reembed(arm: str, texts_path: str, out_path: str) -> int:
    """Arm B's shipped `FastEmbedder.embed`, in pieces of 64, over the texts in `texts_path`."""
    import numpy as np

    from app import embed

    texts = json.loads(Path(texts_path).read_text(encoding="utf-8"))
    embedder = embed.get_embedder(EMBEDDERS[arm])
    if not isinstance(embedder, embed.FastEmbedder):
        print(json.dumps({"error": f"{type(embedder).__name__} is not FastEmbedder"}))
        return 3
    piece = INTEGRITY["piece"]
    vectors = []
    for i in range(0, len(texts), piece):
        vectors.extend(embedder.embed(texts[i:i + piece]))
    arr = np.asarray(vectors, dtype=np.float32)
    np.save(out_path, arr)
    print(json.dumps({"n": len(texts), "dim": int(arr.shape[1]), "embedder": embedder.name}))
    return 0


# --- embed rate (spec §4 Embed rate) -------------------------------------------------------------------------
EMBED_BATCH = 64
EMBED_RATE_TIMER = "embed calls only, started after the load returned"


def indexer_pieces(items: list) -> list[list]:
    """`indexer.run`'s pieces: a first piece of min(64, len // 2) (at least 1), then pieces of 64."""
    if not items:
        return []
    first = min(EMBED_BATCH, max(1, len(items) // 2))
    return [items[:first]] + [items[i:i + EMBED_BATCH] for i in range(first, len(items), EMBED_BATCH)]


def intra_op_threads(embedder) -> int | str:
    try:
        n = embedder._model.model.model.get_session_options().intra_op_num_threads
        return int(n) if n else "default"
    except Exception:
        return "default"


def child_embedpass(arm: str, texts_path: str, perf: Callable[[], float] = time.perf_counter) -> int:
    """One pass: load `get_embedder()` (timed as `load_s`), then embed the texts in `indexer.run`'s pieces (timed
    as `seconds`, from after the load returned)."""
    from app import embed

    texts = json.loads(Path(texts_path).read_text(encoding="utf-8"))
    t0 = perf()
    embedder = embed.get_embedder()
    t1 = perf()
    if embedder.name != EMBEDDERS[arm]:
        print(json.dumps({"error": f"get_embedder() is {embedder.name!r}, not {EMBEDDERS[arm]!r}"}))
        return 3
    n = 0
    for piece in indexer_pieces(texts):
        n += len(embedder.embed(piece))
    t2 = perf()
    print(json.dumps({"arm": ARM_KEY[arm], "embedder": embedder.name, "load_s": round(t1 - t0, 6),
                      "seconds": round(t2 - t1, 6), "n_texts": n, "cpu_count": os.cpu_count(),
                      "intra_op_num_threads": intra_op_threads(embedder), "timer": EMBED_RATE_TIMER}))
    return 0


def rate_validity(window: dict, limit_1m: float, exclusive: list[str], ungated: str | None,
                  th: loadgate.Thresholds) -> list[str]:
    """Why an attempt is invalid: (i) a sample's foreign_cpu above 100 (or unread), (ii) the 1-minute load above the
    limit, (iii) an exclusive process appeared or the host slept; plus a gate that never opened."""
    out = [ungated] if ungated else []
    if any(s[4] is None or s[4] > EMBED_RATE["foreign_cpu_max"] for s in window["load_samples"]):
        out.append("foreign_cpu")
    if window["load_max_1m"] > limit_1m:
        out.append("load")
    if exclusive:
        out.append("exclusive")
    if window["slept_s"] > th.sleep_tolerance_s:
        out.append("slept")
    return out


@contextlib.contextmanager
def fallback_slot(ctx: Ctx, th: loadgate.Thresholds, kind: str, wid: str, budget: loadgate.Budget):
    """(gate record, window, ungated reason): one gated start; on a gate timeout or a spent budget the attempt
    runs ungated and is invalid."""
    with contextlib.ExitStack() as stack:
        try:
            slot = stack.enter_context(loadgate.gated_slot(
                th, kind, wid, budget, loadavg=ctx.loadavg, foreign=ctx.foreign_fn(), clocks=ctx.clocks,
                busy=ctx.busy_fn(), d=ctx.lock_dir, kill=ctx.kill))
            gate, window, ungated = slot.gate, slot.window, None
        except (loadgate.GateTimeout, loadgate.GateBudgetExhausted) as exc:
            ungated = "gate_timeout" if isinstance(exc, loadgate.GateTimeout) else "gate_budget"
            window = stack.enter_context(loadgate.Window(th, kind, None, ctx.loadavg, ctx.foreign_fn(), ctx.clocks))
            gate = {"ungated": ungated, "detail": str(exc)}
        yield gate, window, ungated


def rate_slot(ctx: Ctx, th: loadgate.Thresholds, attempt: int, budget: loadgate.Budget):
    """One gated `kind="build"` start for an embed-rate attempt (`fallback_slot`)."""
    return fallback_slot(ctx, th, "build", f"r3 embed-rate#{attempt}", budget)


def rate_attempt(ctx: Ctx, state: PreregState, th: loadgate.Thresholds, budget: loadgate.Budget, attempt: int,
                 texts_path: Path, n_texts: int) -> dict:
    passes, exclusive = [], []
    with rate_slot(ctx, th, attempt, budget) as (gate, window, ungated):
        for i, key in enumerate(EMBED_RATE["order"]):
            arm = "a" if key == "A" else "b"
            k0, t0 = len(window.samples), now()
            res = run_in_arm(ctx, state, arm, self_cmd("_embedpass", "--arm", arm, "--texts", str(texts_path)))
            out = last_json(res.stdout)
            if res.returncode == 3:
                raise Stop(f"embed-rate pass {i} ({key}): {out.get('error')}")
            if res.returncode != 0 or out.get("n_texts") != n_texts:
                raise RuntimeError(f"_embedpass {key} exited {res.returncode}: {out}")
            hits = list(ctx.busy_fn()())
            exclusive += [h for h in hits if h not in exclusive]
            passes.append({"order_index": i, "arm": key, "embedder": out["embedder"], "load_s": out["load_s"],
                           "seconds": out["seconds"], "n_texts": out["n_texts"], "cpu_count": out["cpu_count"],
                           "intra_op_num_threads": out["intra_op_num_threads"], "timer": out["timer"],
                           "started_at": t0, "finished_at": now(), "load_samples": list(window.samples[k0:])})
    rec = window.record()
    reasons = rate_validity(rec, th.limit_1m("build"), exclusive, ungated, th)
    return {"attempt": attempt, "gate": gate, "window": rec, "passes": passes, "exclusive_seen": exclusive,
            "valid": not reasons, "invalid_reasons": reasons}


def rate_figures(attempt: dict, rows_1x: int, cold_s: float) -> dict:
    s = {}
    for key in ("A", "B"):
        own = [p["seconds"] / p["n_texts"] for p in attempt["passes"] if p["arm"] == key]
        s[key] = sum(own) / len(own)
    e = {k: rows_1x * v for k, v in s.items()}
    return {"s_per_text": s, "E_s": e,
            "E_A_vs_cold": {"E_A_s": e["A"], "cold_embedding_seconds": cold_s, "ratio": e["A"] / cold_s}}


def cmd_embed_rate(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    state, ev = require_prereg(ctx, "embed-rate")
    block = state.block["embed_rate"]
    catalog = ctx.catalog()
    hashes = sorted(set(catalog.chunk_hashes(block["texts_from"])))
    if hash_set_sha256(hashes) != state.block["expected_hash_sets"]["1x"]["sha256"]:
        raise Stop(f"embed-rate: {block['texts_from']}'s hash set changed since the tag")
    sample = draw_sample(hashes, block["seed"], block["n"])
    if list_sha256(sample) != block["sample_sha256"]:
        raise Stop("embed-rate: the drawn sample differs from the pre-registered one")
    texts = catalog.chunk_texts(block["texts_from"], sample)
    if len(texts) != len(sample):
        raise Stop(f"embed-rate: {len(sample) - len(texts)} sampled texts missing from {block['texts_from']}")
    record_run(ctx, ev, state, "embed-rate", {})
    cpu = int(block["cpu_count"])
    if int(ctx.cpu_count() or 0) != cpu:
        raise Stop(f"embed-rate: os.cpu_count() is {ctx.cpu_count()}, the block froze {cpu}")
    th = replace(ctx.th, own_allowance_build=float(block["own_allowance"]), max_wait_s=BUILD_MAX_WAIT_S)
    rec = ev.data.setdefault("embed_rate", {"started_at": now(), "sample_sha256": list_sha256(sample),
                                            "own_allowance": th.allowance("build"), "limit_1m": th.limit_1m("build"),
                                            "attempts": []})
    budget = loadgate.Budget.from_dict(rec.get("gate_budget"), th.total_wait_budget_s)
    with tempfile.TemporaryDirectory(prefix="r3-embedrate-") as tmp:
        texts_path = Path(tmp) / "texts.json"
        texts_path.write_text(json.dumps([texts[h] for h in sample]), encoding="utf-8")
        while len(rec["attempts"]) < EMBED_RATE["attempts"]:
            attempt = rate_attempt(ctx, state, th, budget, len(rec["attempts"]) + 1, texts_path, len(sample))
            rec["attempts"].append(attempt)
            rec["gate_budget"] = budget.to_dict()
            ev.data["embed_rate"] = stamp(state, rec)
            ev.save()
            ctx.say(f"embed-rate attempt {attempt['attempt']}: valid {attempt['valid']} "
                    f"{attempt['invalid_reasons'] or ''}")
            if attempt["valid"]:
                break
    valid = [a for a in rec["attempts"] if a["valid"]]
    used = valid[0] if valid else rec["attempts"][-1]
    rec.update(status="valid" if valid else "unconfirmed", used_attempt=used["attempt"],
               **rate_figures(used, int(block["rows_1x"]), float(block["cold_embedding_seconds"])),
               finished_at=now())
    ev.data["embed_rate"] = stamp(state, rec)
    ev.save()
    ctx.say(f"embed-rate: {rec['status']} (attempt {used['attempt']}); s A {rec['s_per_text']['A']:.6f} "
            f"B {rec['s_per_text']['B']:.6f}; E_A {rec['E_s']['A']:.1f} s vs cold 286.508 s")
    return 0


# --- builds (spec §4 Databases and builds) -------------------------------------------------------------------
RUNS_REL = "runs/r3"
EPS = 1e-9
FIRST_BUILD = {scale: next(n for n in BUILD_ORDER if f"_{scale}_" in n) for scale in SCALES}
BUILD_CHECK_KEYS = ("column_dim", "reloptions", "embedder", "chunk_hash_set_sha256", "chunk_pairs_sha256")


def pct(values: list[float], q: float) -> float | None:
    import numpy as np

    return round(float(np.percentile(list(values), q)), 3) if len(values) else None


def mb(n: int | None) -> float | None:
    return round(n / 1048576.0, 1) if n is not None else None


def recipe(ctx: Ctx, arm: str, scale: str) -> list[tuple[str, list[str]]]:
    py = ["uv", "run", "python", "-m"]
    return [("fresh_db_s", [*py, "scripts.fresh_db"]),
            ("import_s", [*py, "scripts.embedding_cache", "import", "--path", str(cache_path(ctx, arm, scale))]),
            ("indexer_s", [*py, "indexer.run", "--source", SOURCES[scale]])]


def run_recipe(ctx: Ctx, state: PreregState, arm: str, name: str, scale: str) -> dict:
    steps, outs = {}, {}
    for key, cmd in recipe(ctx, arm, scale):
        t0 = ctx.perf()
        res = run_in_arm(ctx, state, arm, cmd, {"DATABASE_URL": url_for(name)})
        steps[key] = round(ctx.perf() - t0, 3)
        if res.returncode != 0:
            raise Stop(f"recipe_failed: {cmd[4]} exited {res.returncode} on {name}; the name is not reused")
        outs[key] = last_json(res.stdout)
    steps["indexer_reported_s"] = outs["indexer_s"].get("seconds")
    return {"steps": steps, "indexer": outs["indexer_s"], "import": outs["import_s"]}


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


def build_cache_check(ctx: Ctx, state: PreregState, arm: str, scale: str) -> str:
    want = state.block["caches"][ARM_KEY[arm]][scale]
    path = ctx.brain_dir / want["path"]
    got = sha256_file(path) if path.is_file() else ABSENT
    if got != want["sha256"]:
        raise Refused(f"cache_sha: {want['path']} is {got[:12]}, the block froze {want['sha256'][:12]}")
    return got


def validity_failures(arm: str, scale: str, facts: dict, indexer: dict, expected_sha: str,
                      first_pairs: str | None) -> list[str]:
    """Q8's list plus round 3's: dims on both columns, reloptions, `_embedder`, `lexeme_df` for both arms, the
    chunk-hash set and the `(chunk_id, chunk_hash)` set of the scale's first build."""
    out = []
    if indexer.get("chunks_embedded") != 0:
        out.append(f"chunks_embedded {indexer.get('chunks_embedded')}")
    for key in ("documents", "chunks"):
        if facts[key] != EXPECTED[scale][key]:
            out.append(f"{key} {facts[key]} != {EXPECTED[scale][key]}")
    if any(facts["pending"].values()):
        out.append(f"pending journal {facts['pending']}")
    for col in DIM_COLUMNS:
        if facts["column_dim"].get(col) != DIMS[arm]:
            out.append(f"atttypmod {col}.embedding {facts['column_dim'].get(col)} != {DIMS[arm]}")
    if facts["reloptions"] != RELOPTIONS:
        out.append(f"reloptions {facts['reloptions']} != {RELOPTIONS}")
    if facts["embedder"] != EMBEDDERS[arm]:
        out.append(f"_embedder {facts['embedder']!r} != {EMBEDDERS[arm]!r}")
    if facts["lexeme_df_rows"] is None or facts["lexeme_df_rows"] != facts["ts_stat_rows"]:
        out.append(f"lexeme_df rows {facts['lexeme_df_rows']} != ts_stat {facts['ts_stat_rows']}")
    if facts["lexeme_df_total"] != facts["chunks"]:
        out.append(f"lexeme_df_total.n_chunks {facts['lexeme_df_total']} != count(chunks) {facts['chunks']}")
    if facts["chunk_hash_set_sha256"] != expected_sha:
        out.append("chunk_hash set sha256 differs from expected_hash_sets")
    if first_pairs is not None and facts["chunk_pairs_sha256"] != first_pairs:
        out.append(f"(chunk_id, chunk_hash) sha256 differs from {FIRST_BUILD[scale]}'s")
    return out


def b1x1_report(data: dict) -> dict:
    """Information only, after `raas_r3_b_1x_1` (plan checkpoint): L_A, L_B so far, r = I_pr / L_A, E_B."""
    builds = data["builds"]
    la = builds["raas_r3_a_1x_1"]["steps"]["indexer_s"]
    lb = builds["raas_r3_b_1x_1"]["steps"]["indexer_s"]
    i_pr = data["preregistration"]["ci_reference"]["derived"]["pr"]["I_s"]
    return {"L_A_s": la, "L_B_s": lb, "I_pr_s": i_pr, "r": round(i_pr / la, 6) if la else None,
            "E_B_s": ((data.get("embed_rate") or {}).get("E_s") or {}).get("B"),
            "note": "information only; F6 is decided at bar", "reported_at": now()}


def cmd_build(ctx: Ctx, arm: str, scale: str, n: int) -> int:
    name = build_name(arm, scale, n)
    if arm not in ARMS or scale not in SCALES or not NAME_RE.match(name):
        raise Refused(f"bad_name: {name} does not match {NAME_RE.pattern}")
    state, ev = require_prereg(ctx, "build", name=name)
    builds = ev.data.get("builds") or {}
    if name in builds:
        if not builds[name].get("valid"):
            raise Stop(f"build_invalid: {name} is recorded invalid; the name is never reused")
        if name not in (ev.data.get("recall") or {}):
            record_run(ctx, ev, state, "build", {"arm": arm, "scale": scale, "n": n, "resume": "recall"})
            recall_pass(ctx, state, ev, arm, scale, name)
        ctx.say(f"build: {name} already built; skipped")
        return 0
    cache_sha = build_cache_check(ctx, state, arm, scale)
    catalog = ctx.catalog()
    if name in catalog.databases():
        raise Refused(f"database_exists: {name}")
    free = ctx.disk_free_gb()
    if scale == "10x" and free < FREE_GB_10X[arm]:
        raise Refused(f"low_disk: {free} GB free on the home volume, under {FREE_GB_10X[arm]} for arm {ARM_KEY[arm]}")
    server = catalog.server_info()
    first = next((b for b in builds.values() if b.get("server_settings") is not None), None)
    if first is not None and canonical(first["server_settings"]) != canonical(server["server_settings"]):
        diff = sorted(k for k in set(first["server_settings"]) | set(server["server_settings"])
                      if first["server_settings"].get(k) != server["server_settings"].get(k))
        raise Stop(f"server_settings: {', '.join(diff)} differ from the first build's; {name} not started")
    record_run(ctx, ev, state, "build", {"arm": arm, "scale": scale, "n": n})
    workers = catalog.maintenance_workers()
    th = replace(ctx.th, own_allowance_build=None, max_wait_s=BUILD_MAX_WAIT_S)
    allowance = th.allowance("build", workers)
    budget = build_budget(ev)
    started_at = now()
    window: dict = {"id": f"build:{name}", "kind": "build", "name": name, "attempt": 1}
    try:
        with loadgate.gated_slot(th, "build", f"r3-build-{name}", budget, workers=workers, loadavg=ctx.loadavg,
                                 foreign=ctx.foreign_fn(), clocks=ctx.clocks, busy=ctx.busy_fn(), d=ctx.lock_dir,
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
    first_name = FIRST_BUILD[scale]
    first_pairs = None if name == first_name else (builds.get(first_name) or {}).get("chunk_pairs_sha256")
    failures = validity_failures(arm, scale, facts, out["indexer"],
                                 state.block["expected_hash_sets"][scale]["sha256"], first_pairs)
    lexeme = (facts.get("index_run_stats") or {}).get("lexeme_df") or out["indexer"].get("lexeme_df")
    ev.data.setdefault("builds", {})[name] = stamp(state, {
        "order_index": BUILD_ORDER.index(name), "arm": arm, "scale": scale, "n": n, "started_at": started_at,
        "steps": out["steps"], "window_id": window["id"], "timing_status": timing,
        "gate": window.get("gate") if window.get("gate") == "timeout" else "gated",
        "max_parallel_maintenance_workers": workers, "load_gate_allowance": allowance,
        "limit_1m": th.limit_1m("build", workers),
        "cache": {"path": state.block["caches"][ARM_KEY[arm]][scale]["path"], "sha256": cache_sha},
        "import": ctx.relativize(out["import"]), "chunks_embedded": out["indexer"].get("chunks_embedded"),
        "cache_hits": out["indexer"].get("cache_hits"), "documents": facts["documents"], "chunks": facts["chunks"],
        **{k: facts[k] for k in BUILD_CHECK_KEYS}, "relfilenode": facts["relfilenode"], "pending": facts["pending"],
        "sizes_mb": {"index": mb(facts["index_bytes"]), "tsv": mb(facts["tsv_bytes"]),
                     "lexeme_df": mb(facts["lexeme_df_bytes"]), "embedding_cache": mb(facts["embedding_cache_bytes"]),
                     "database": mb(facts["database_bytes"])},
        "lexeme_df": {"n_lexemes": (lexeme or {}).get("n_lexemes"), "n_chunks": (lexeme or {}).get("n_chunks"),
                      "seconds": (lexeme or {}).get("seconds"), "rows": facts["lexeme_df_rows"],
                      "ts_stat_rows": facts["ts_stat_rows"], "total_n_chunks": facts["lexeme_df_total"]},
        "server_settings": server["server_settings"], "pgvector": server["pgvector"],
        "free_gb_before": free, "valid": not failures, "failures": failures, "built_at": now()})
    ev.data.setdefault("statements", []).extend(catalog.statements)
    ev.save()
    if failures:
        raise Stop(f"build_invalid: {name}: {'; '.join(failures)}")
    ctx.say(f"build: {name} done ({timing}, indexer {out['steps']['indexer_s']} s)")
    recall_pass(ctx, state, ev, arm, scale, name)
    if name == "raas_r3_b_1x_1":
        ev.data["b_1x_1_report"] = b1x1_report(ev.data)
        ev.save()
        ctx.say(f"build: after raas_r3_b_1x_1 (information only): {ev.data['b_1x_1_report']}")
    return 0


def builds_problem(ctx: Ctx, data: dict) -> str | None:
    """Valid builds: dims, reloptions, `_embedder`, hash sets, one `server_settings`, the allowance recomputed;
    then the same facts re-read from each database."""
    valid = {n: b for n, b in (data.get("builds") or {}).items() if b.get("valid")}
    if not valid:
        return None
    expected = data["preregistration"]["expected_hash_sets"]
    if len({canonical(b.get("server_settings")) for b in valid.values()}) != 1:
        return "builds' server_settings differ"
    for name, b in valid.items():
        arm, scale = name_arm(name), b.get("scale")
        workers = b.get("max_parallel_maintenance_workers")
        setting = (b.get("server_settings") or {}).get("max_parallel_maintenance_workers")
        if workers is None or str(workers) != str(setting) or b.get("load_gate_allowance") != 1.0 + workers:
            return f"builds.{name} load_gate_allowance is not 1 + max_parallel_maintenance_workers ({setting})"
        if b.get("chunks_embedded") != 0 or b.get("column_dim") != {c: DIMS[arm] for c in DIM_COLUMNS} \
                or b.get("reloptions") != RELOPTIONS or b.get("embedder") != EMBEDDERS[arm]:
            return f"builds.{name} fails chunks_embedded, column_dim, reloptions or _embedder"
        if b.get("chunk_hash_set_sha256") != expected[scale]["sha256"]:
            return f"builds.{name} chunk_hash set differs from expected_hash_sets"
    for scale in SCALES:
        if len({b.get("chunk_pairs_sha256") for b in valid.values() if b.get("scale") == scale}) > 1:
            return f"{scale} builds differ in their (chunk_id, chunk_hash) sets"
    catalog = ctx.catalog()
    for name, b in valid.items():
        live = catalog.build_check_facts(name)
        for key in BUILD_CHECK_KEYS:
            if canonical(live.get(key)) != canonical(b.get(key)):
                return f"builds.{name} {key} in the database differs from the record"
    return None


# --- recall pass (spec §4 Recall pass) -----------------------------------------------------------------------
RECALL_COUNTS = ("fully_recalled", "hard", "normal", "paraphrase")
SLICE_FIELDS = ("n_questions", "n_answerable", "fully_recalled", "recall_at_k", "mrr", "leak_rate", "leaks")


def driver_questions(ctx: Ctx) -> list[dict]:
    from eval.common import load_questions

    return load_questions(ctx.root / QUESTIONS_REL)


def truth_for(ctx: Ctx, scale: str):
    if ctx.truth_factory is not None:
        return ctx.truth_factory(scale)
    from eval.common import SourceTruth

    return SourceTruth(ctx.root / SOURCES[scale])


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


def answerable(row: dict) -> bool:
    return not row.get("expect_refusal") and bool(row.get("gold_docs"))


def row_slice(rows: list[dict]) -> dict:
    """Recall fields over per-question rows (`eval.retrieval.slice_metrics` without timing)."""
    ans = [r for r in rows if answerable(r)]
    fr = sum(1 for r in ans if r.get("fully_recalled"))
    return {"n_questions": len(rows), "n_answerable": len(ans), "fully_recalled": fr,
            "recall_at_k": fr / len(ans) if ans else None,
            "mrr": (sum(1.0 / r["first_gold_rank"] if r.get("first_gold_rank") else 0.0 for r in ans) / len(ans)
                    if ans else None),
            "leak_rate": sum(1 for r in rows if r.get("leaked_doc_ids")) / len(rows) if rows else None,
            "leaks": sum(1 for r in rows if r.get("leaked_doc_ids"))}


def paraphrase_count(rows: list[dict], questions: list[dict]) -> dict:
    """Q: answerable `hard_kind: paraphrase` questions of eval/questions.yaml, fully recalled in the rows."""
    ids = {q["id"] for q in questions if q.get("hard_kind") == "paraphrase" and answerable(q)}
    by_id = {r["question_id"]: r for r in rows}
    row_ids = {r["question_id"] for r in rows if r.get("hard_kind") == "paraphrase" and answerable(r)}
    return {"fully_recalled": sum(1 for i in ids if (by_id.get(i) or {}).get("fully_recalled")), "n": len(ids),
            "rows_agree": row_ids == ids, "missing": sorted(ids - set(by_id))}


def category_slices(data: dict) -> dict:
    """`eval.retrieval`'s `by_category` slices plus `hard:<hard_kind>` from the per-question rows."""
    out = {name: {k: s.get(k) for k in SLICE_FIELDS}
           for name, s in sorted(((data.get("metrics") or {}).get("by_category") or {}).items())}
    kinds: dict[str, list[dict]] = {}
    for r in data.get("questions") or []:
        if r.get("hard_kind"):
            kinds.setdefault(f"hard:{r['hard_kind']}", []).append(r)
    out.update({k: row_slice(v) for k, v in sorted(kinds.items())})
    return out


def recall_summary(data: dict, questions: list[dict]) -> dict:
    """R, H, N, Q with denominators, per-category slices, MRR and leak rate; no timing field."""
    o, tiers = data["metrics"]["overall"], data["metrics"].get("by_tier") or {}
    hard, normal = tiers.get("hard") or {}, tiers.get("normal") or {}
    para = paraphrase_count(data.get("questions") or [], questions)
    return {
        "fully_recalled": o["fully_recalled"], "hard": hard.get("fully_recalled"), "normal": normal.get("fully_recalled"),
        "paraphrase": para,
        "of": {"R": o.get("n_answerable"), "H": hard.get("n_answerable"), "N": normal.get("n_answerable"),
               "Q": para["n"]},
        "recall_at_k": o["recall_at_k"], "hard_recall_at_k": hard.get("recall_at_k"),
        "normal_recall_at_k": normal.get("recall_at_k"), "mrr": o["mrr"], "leak_rate": o["leak_rate"],
        "n_answerable": o.get("n_answerable"), "by_category": category_slices(data),
        "vector_generic_plans": data.get("vector_generic_plans"), "second_hop": data.get("second_hop"),
        "mode": data.get("mode"), "k": data.get("k"),
        "per_question": [{"question_id": q["question_id"], "fully_recalled": q["fully_recalled"],
                          "retrieved_chunk_ids": q.get("retrieved_chunk_ids")} for q in data.get("questions") or []],
    }


def recall_violations(data: dict, summary: dict) -> list[str]:
    out = []
    if data.get("second_hop") is not True:
        out.append(f"second_hop {data.get('second_hop')!r}")
    if data.get("vector_generic_plans") != 0:
        out.append(f"vector_generic_plans {data.get('vector_generic_plans')!r}")
    para = summary["paraphrase"]
    if not para["rows_agree"] or para["missing"]:
        out.append(f"paraphrase rows disagree with {QUESTIONS_REL} (missing {para['missing']})")
    return out


def recall_pass(ctx: Ctx, state: PreregState, ev: Evidence, arm: str, scale: str, name: str) -> None:
    out_rel = f"{RUNS_REL}/retrieval-{name}.json"
    (ctx.root / RUNS_REL).mkdir(parents=True, exist_ok=True)
    cmd = ["uv", "run", "python", "-m", "eval.retrieval", "--database", name, "--source", SOURCES[scale],
           "--out", str(ctx.root / out_rel)]
    res = run_in_arm(ctx, state, arm, cmd, {"DATABASE_URL": url_for(name)})
    if res.returncode != 0:
        raise RuntimeError(f"eval.retrieval exited {res.returncode} on {name}")
    path = ctx.root / out_rel
    data = json.loads(path.read_text(encoding="utf-8"))
    rec = {**recall_summary(data, driver_questions(ctx)), "path": out_rel, "sha256": sha256_file(path)}
    violations = recall_violations(data, rec)
    if arm == "b" and scale == "1x" and not violations:
        baseline = json.loads((ctx.root / BASELINE_REL).read_text(encoding="utf-8"))
        rec["gate_preview"] = {"report_only": True, "rules": gate_preview(data, baseline, ctx.root / GATE_YAML_REL)}
    rec["violations"] = violations
    ev.data.setdefault("recall", {})[name] = stamp(state, rec)
    ev.save()
    if violations:
        raise Stop(f"recall_protocol: {name}: {'; '.join(violations)}")
    ctx.say(f"recall: {name} R {rec['fully_recalled']} H {rec['hard']} N {rec['normal']} "
            f"Q {rec['paraphrase']['fully_recalled']}")


def recall_problem(ctx: Ctx, data: dict) -> str | None:
    """Each recall record's file is unchanged and R, H, N, Q recount to the recorded values."""
    recall = data.get("recall") or {}
    if not recall:
        return None
    questions = driver_questions(ctx)
    for name, rec in recall.items():
        path = ctx.root / rec.get("path", "")
        if not path.is_file() or sha256_file(path) != rec.get("sha256"):
            return f"recall.{name}: {rec.get('path')} is missing or changed"
        again = recall_summary(json.loads(path.read_text(encoding="utf-8")), questions)
        for key in RECALL_COUNTS:
            if canonical(again[key]) != canonical(rec.get(key)):
                return f"recall.{name}.{key} does not recount from {rec.get('path')}"
    return None


# --- exact cells (spec §4 Recall pass, exact cell) ------------------------------------------------------------
EXACT_LABEL = "diagnostic, not part of the bar"
EXACT_SETTING = "SET LOCAL enable_indexscan = off"
TIMING_KEYS = ("ms", "p50_ms", "p95_ms", "seconds")


@contextlib.contextmanager
def indexscan_off(retrieval_mod):
    """Wrap `retrieval._vector_settings` to also run `SET LOCAL enable_indexscan = off` (same transaction)."""
    original = retrieval_mod._vector_settings

    def wrapped(conn, candidates):
        original(conn, candidates)
        conn.execute(EXACT_SETTING)

    retrieval_mod._vector_settings = wrapped
    try:
        yield
    finally:
        retrieval_mod._vector_settings = original


def strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def has_timing(obj: Any) -> bool:
    if isinstance(obj, dict):
        return any(k in TIMING_KEYS or k.endswith("_ms") or has_timing(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(has_timing(v) for v in obj)
    return False


def child_exact(arm: str, database: str, scale: str, out_path: str) -> int:
    """The 90 questions through `second_hop.search` with index scans off, then the plan capture under the same
    wrapper; writes the rows and metrics without timing to `out_path`."""
    from app import retrieval
    from app import second_hop as hop
    from eval import retrieval as eval_retrieval
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)
    source = ROOT / SOURCES[scale]
    with LoggedConnection(db.connect(url_for(database), autocommit=True), database) as conn:
        conn.execute("SET plan_cache_mode = force_custom_plan")
        with indexscan_off(retrieval):
            result = eval_retrieval.evaluate(questions, mode="hybrid", k=8, conn=conn, source=source, second_hop=True)
            generic = eval_retrieval.vector_generic_plans(conn)
            pc = plan_check(conn, questions, str(source), hop.search, retrieval, vector_explainer(arm))
    write_json_atomic(Path(out_path), strip_timing({**result, "vector_generic_plans": generic}))
    print(json.dumps({"database": database, "plan_check": pc, "search_used": search_used(pc),
                      "setting": EXACT_SETTING}))
    return 0


def cmd_exact(ctx: Ctx, arm: str, scale: str) -> int:
    if arm not in ARMS or scale not in SCALES:
        raise Refused(f"bad_name: exact {arm} {scale}")
    state, ev = require_prereg(ctx, "exact")
    key, name = f"{arm}_{scale}", build_name(arm, scale, 1)
    cell = (ev.data.get("diagnostic_exact") or {}).get(key)
    if cell is not None:
        if cell.get("valid"):
            ctx.say(f"exact: {key} already recorded; skipped")
            return 0
        raise Stop(f"exact_invalid: diagnostic_exact.{key} is recorded invalid")
    record_run(ctx, ev, state, "exact", {"arm": arm, "scale": scale})
    out_rel = f"{RUNS_REL}/exact-{key}.json"
    (ctx.root / RUNS_REL).mkdir(parents=True, exist_ok=True)
    started_at = now()
    res = run_in_arm(ctx, state, arm, self_cmd("_exact", "--arm", arm, "--database", name, "--scale", scale,
                                               "--out", str(ctx.root / out_rel)), {"DATABASE_URL": url_for(name)})
    if res.returncode != 0:
        raise RuntimeError(f"_exact exited {res.returncode} on {name}")
    child = last_json(res.stdout)
    path = ctx.root / out_rel
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = recall_summary(data, driver_questions(ctx))
    pc = child.get("plan_check") or {}
    n_hnsw = {h: (pc.get(h) or {}).get("n_hnsw") for h in ("first", "second")}
    failures = [f"n_hnsw_{h} {v}" for h, v in n_hnsw.items() if v != 0]
    failures += [v for v in recall_violations(data, summary) if not v.startswith("vector_generic_plans")]
    rec = {"label": EXACT_LABEL, "arm": arm, "scale": scale, "database": name, "setting": EXACT_SETTING,
           "started_at": started_at, "finished_at": now(), "path": out_rel, "sha256": sha256_file(path),
           **summary, "plan_check": pc, "search_used": child.get("search_used"),
           "n_hnsw_first": n_hnsw["first"], "n_hnsw_second": n_hnsw["second"],
           "valid": not failures, "failures": failures}
    ev.data.setdefault("diagnostic_exact", {})[key] = stamp(state, strip_timing(rec))
    ev.save()
    if failures:
        raise Stop(f"exact_invalid: {key}: {'; '.join(failures)}")
    ctx.say(f"exact: {key} R {rec['fully_recalled']} Q {rec['paraphrase']['fully_recalled']} ({EXACT_LABEL})")
    return 0


def exact_problem(data: dict) -> str | None:
    for key, c in (data.get("diagnostic_exact") or {}).items():
        if c.get("label") != EXACT_LABEL:
            return f"diagnostic_exact.{key} is not labelled {EXACT_LABEL!r}"
        if has_timing(c) or "p95" in json.dumps(c):
            return f"diagnostic_exact.{key} holds a timing field"
        if c.get("valid") and (c.get("n_hnsw_first") != 0 or c.get("n_hnsw_second") != 0):
            return f"diagnostic_exact.{key} is valid with an HNSW plan"
    return None


# --- latency workers (spec §4 Latency windows, as Q8) -----------------------------------------------------------
LEXEME_ROUNDS = 5
TABLE_STAT_FIELDS = ("last_autovacuum", "last_autoanalyze", "autovacuum_count", "autoanalyze_count",
                     "n_mod_since_analyze", "n_live_tup")
AUTOVACUUM_FIELDS = ("autovacuum_count", "autoanalyze_count", "last_autovacuum", "last_autoanalyze")
TABLE_STATS_SQL = ("SELECT last_autovacuum, last_autoanalyze, autovacuum_count, autoanalyze_count, "
                   "n_mod_since_analyze, n_live_tup FROM pg_stat_user_tables WHERE relname = 'chunks'")
RELFILENODE_SQL = "SELECT relfilenode FROM pg_class WHERE relname = 'chunks_embedding'"
# Postgres counts a generic plan for every execution of a prepared statement without parameters (psycopg prepares
# retrieval's parameterless SET LOCALs after 5 runs), so only parameterised statements can show a generic plan.
GENERIC_PLANS_SQL = ("SELECT coalesce(sum(generic_plans), 0) FROM pg_prepared_statements "
                     "WHERE cardinality(parameter_types) > 0")
GENERIC_PLANS_RULE = "parameterised_only"


def table_stats(conn) -> dict:
    row = conn.execute(TABLE_STATS_SQL).fetchone()
    if row is None:
        return {k: None for k in TABLE_STAT_FIELDS}
    return {k: (v.isoformat() if hasattr(v, "isoformat") else (int(v) if v is not None else None))
            for k, v in zip(TABLE_STAT_FIELDS, row)}


def relfilenode(conn) -> int | None:
    row = conn.execute(RELFILENODE_SQL).fetchone()
    return int(row[0]) if row else None


class LineServer:
    """A child's protocol: one JSON command per line in, one JSON reply per line out, until `close`."""

    def handle(self, msg: dict) -> dict:
        raise NotImplementedError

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


class WorkerServer(LineServer):
    """The `_worker` child: Q8's open, warmup, pass, lexeme, stats, close."""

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


def shipped_lexeme_sql(retrieval_mod, config_mod) -> str:
    """The lexeme statement the arm's keyword ranker runs (bounded when `retrieval.keyword.bounded.enabled`)."""
    bounded = config_mod.get("retrieval.keyword.bounded.enabled", False)
    return retrieval_mod.BOUNDED_LEXEMES_SQL if bounded else retrieval_mod.LEXEMES_SQL


def child_worker(arm: str, database: str, scale: str) -> int:
    from app import retrieval
    from app import second_hop as hop
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)

    def connect():
        return LoggedConnection(db.connect(url_for(database), autocommit=True), database)

    WorkerServer(arm, connect, hop.search, questions, str(ROOT / SOURCES[scale]),
                 shipped_lexeme_sql(retrieval, config)).serve(sys.stdin, sys.stdout)
    return 0


class WorkerError(RuntimeError):
    pass


class ProcWorker:
    """The driver's end of one long-lived child: send one command, wait for its reply."""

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
                raise WorkerError(f"child exited ({self.proc.poll()}) during {msg.get('cmd')}")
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
    "import scripts.r3_ab as m",
    "if Path(m.__file__).resolve() != (Path.cwd() / 'scripts/r3_ab.py').resolve():",
    "    sys.exit(3)",
    f"m.GENERIC_PLANS_SQL = {GENERIC_PLANS_SQL!r}",
    "sys.exit(m.main(['_worker', *sys.argv[1:]]))",
]) + "\n"
WORKER_SHIM_SHA256 = hashlib.sha256(WORKER_SHIM.encode("utf-8")).hexdigest()


def proc_worker(ctx: Ctx, arm: str, database: str, scale: str) -> ProcWorker:
    return ProcWorker(["uv", "run", "python", "-c", WORKER_SHIM, "--arm", arm, "--database", database,
                       "--scale", scale],
                      ctx.worktrees[arm], child_env(ctx, {**model_env(ctx), "DATABASE_URL": url_for(database)}))


def arm_script_blobs(ctx: Ctx, state: PreregState) -> dict:
    """{A, B}: `git hash-object` of each arm's `scripts/r3_ab.py` (the module its children import); Refused unless
    H's."""
    rel = SCRIPT_RELS[0]
    want = git_out(ctx.root, "rev-parse", f"{state.block['arms']['A']['commit']}:{rel}")
    out = {}
    for arm in ARMS:
        got = git_out(ctx.worktrees[arm], "hash-object", rel)
        if not want or got != want:
            raise Refused(f"arm_script_blob: {ctx.rel(ctx.worktrees[arm])}/{rel} is {got[:12] or 'missing'}, not "
                          f"H's {want[:12] or 'missing'}")
        out[ARM_KEY[arm]] = got
    return out


def worker_provenance(blobs: dict) -> dict:
    return {"generic_plans_rule": GENERIC_PLANS_RULE, "worker_shim_sha256": WORKER_SHIM_SHA256,
            "arm_script_blob": dict(blobs)}


def open_and_warm(workers: dict) -> dict:
    start = {arm: workers[arm].request({"cmd": "open"}) for arm in workers}
    for arm in workers:
        workers[arm].request({"cmd": "warmup"})
    return start


def run_window(workers: dict, n: int) -> dict:
    """The §4 sequence inside one gated window; exactly one command is in flight at a time."""
    start = open_and_warm(workers)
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


# --- window gating, `calibrate`, `latency` (spec §4 Latency windows) -------------------------------------------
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


def window_th(ctx: Ctx, data: dict) -> loadgate.Thresholds:
    """The thresholds of every measured window and the probe: the calibrated allowance for both arms."""
    return replace(ctx.th, own_allowance_query=float(data["load_calibration"]["allowance"]))


def gated_attempts(ctx: Ctx, th: loadgate.Thresholds, catalog, names: list[str], budget: loadgate.Budget,
                   wid_prefix: str, body: Callable[[], dict], invalid: Callable[[dict, dict], str | None]) -> dict:
    """Up to `attempts`: autovacuum wait, `gated_slot(kind="query")`, then `body()`; `run_gated`'s semantics."""
    attempts: list[dict] = []
    av_total = 0.0
    for k in range(1, th.attempts + 1):
        wid = f"{wid_prefix}#{k}"
        try:
            av = wait_autovacuum(ctx, catalog, names, budget, th.max_wait_s)
        except loadgate.GateBudgetExhausted:
            return {"attempts": attempts, "status": "unconfirmed", "reason": "gate_budget", "valid_attempt": None,
                    "autovacuum_wait_s": round(av_total, 1)}
        except loadgate.GateTimeout as exc:
            av_total += th.max_wait_s
            attempts.append({"attempt": k, "id": wid, "window": None, "result": None, "valid": False,
                             "invalid_reason": "gate_timeout", "detail": str(exc)})
            continue
        av_total += av["autovacuum_wait_s"]
        slot_th = replace(th, max_wait_s=max(0.0, th.max_wait_s - av["autovacuum_wait_s"]))
        base_busy = ctx.busy_fn()

        def busy() -> list[str]:
            return [*base_busy(), *(f"autovacuum:{d}" for d in catalog.autovacuum_active(names))]

        try:
            with loadgate.gated_slot(slot_th, "query", f"r3-{wid}", budget, loadavg=ctx.loadavg,
                                     foreign=ctx.foreign_fn(), clocks=ctx.clocks, busy=busy, d=ctx.lock_dir,
                                     kill=ctx.kill) as slot:
                result = body()
        except loadgate.GateBudgetExhausted:
            return {"attempts": attempts, "status": "unconfirmed", "reason": "gate_budget", "valid_attempt": None,
                    "autovacuum_wait_s": round(av_total, 1)}
        except loadgate.GateTimeout as exc:
            attempts.append({"attempt": k, "id": wid, "window": None, "result": None, "valid": False,
                             "invalid_reason": "gate_timeout", "detail": str(exc), "autovacuum": av})
            continue
        record = slot.window.record()
        record.update(gate=slot.gate, lane_waits=slot.lanes, backoffs=slot.backoffs, autovacuum=av)
        reason = invalid(record, result)
        record["valid"], record["invalid_reason"] = reason is None, reason
        attempts.append({"attempt": k, "id": wid, "window": record, "result": result, "valid": reason is None,
                         "invalid_reason": reason})
        if reason is None:
            return {"attempts": attempts, "status": "valid", "reason": None, "valid_attempt": k,
                    "autovacuum_wait_s": round(av_total, 1)}
    return {"attempts": attempts, "status": "unconfirmed", "reason": "attempts", "valid_attempt": None,
            "autovacuum_wait_s": round(av_total, 1)}


def gated_pair(ctx: Ctx, th: loadgate.Thresholds, ev: Evidence, catalog, workers: dict, scale: str, n: int) -> dict:
    names = [build_name(a, scale, n) for a in ARMS]
    return gated_attempts(ctx, th, catalog, names, query_budget(ctx, ev), pair_key(scale, n),
                          lambda: run_window(workers, n),
                          lambda record, result: record["invalid_reason"] or window_invalid(result))


def calibration_redo(record: dict) -> str | None:
    """A calibration window is redone if the host slept or any sample's foreign_cpu is above 100 (or unread)."""
    if record["slept_s"] > THRESHOLDS.sleep_tolerance_s:
        return "slept"
    if any(s[4] is None or s[4] > EMBED_RATE["foreign_cpu_max"] for s in record["load_samples"]):
        return "foreign_cpu"
    return None


def own_load(attempt: dict) -> float:
    """Q1's own load: the window's max 1-minute sample minus the 1-minute load at open."""
    return round(max(s[1] for s in attempt["window"]["load_samples"]) - attempt["gate"]["load_at_open"][0], 2)


def calibration_body(worker) -> dict:
    """The measured window's method for one arm: open, warm-up, the passes and lexeme rounds; nothing kept."""
    worker.request({"cmd": "open"})
    worker.request({"cmd": "warmup"})
    for _ in range(len(PASS_ORDER[1])):
        worker.request({"cmd": "pass"})
    for _ in range(LEXEME_ROUNDS):
        worker.request({"cmd": "lexeme"})
    worker.request({"cmd": "stats"})
    return {}


def calibration_arm(ctx: Ctx, ev: Evidence, catalog, worker, arm: str) -> dict:
    name = build_name(arm, "10x", 1)
    out = gated_attempts(ctx, ctx.th, catalog, [name], query_budget(ctx, ev), f"calibrate-{ARM_KEY[arm]}",
                         lambda: calibration_body(worker), lambda record, result: calibration_redo(record))
    attempts = []
    for att in out["attempts"]:
        w = att["window"]
        attempts.append({"attempt": att["attempt"], "id": att["id"], "redo_reason": att["invalid_reason"],
                         "detail": att.get("detail"), "gate": (w or {}).get("gate"),
                         "window": None if w is None else {k: w[k] for k in (
                             "started_at", "finished_at", "load_samples", "load_max_1m", "load_mean_1m",
                             "foreign_cpu_max", "slept_s", "autovacuum")}})
    if out["status"] != "valid":
        raise Stop(f"calibration: no usable window for arm {ARM_KEY[arm]} after {len(attempts)} attempt(s) "
                   f"({out['reason']})")
    used = attempts[out["valid_attempt"] - 1]
    return {"database": name, "attempts": attempts, "used_attempt": out["valid_attempt"], "own_load": own_load(used)}


def cmd_calibrate(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    state, ev = require_prereg(ctx, "calibrate")
    if (ev.data.get("load_calibration") or {}).get("allowance") is not None:
        ctx.say("calibrate: load_calibration is recorded; skipped")
        return 0
    worker = worker_provenance(arm_script_blobs(ctx, state))
    record_run(ctx, ev, state, "calibrate", {})
    catalog = ctx.catalog()
    rec = ev.data.get("load_calibration") or {
        "rule": CALIBRATION_RULE, "pair": pair_key("10x", 1), "started_at": now(), "passes": len(PASS_ORDER[1]),
        "lexeme_rounds": LEXEME_ROUNDS, "base_allowance": ctx.th.own_allowance_query, "windows": {}, **worker}
    factory = ctx.worker_factory or proc_worker
    for arm in ARMS:
        if ARM_KEY[arm] in rec["windows"]:
            continue
        arm_check(ctx, state, arm)
        w = factory(ctx, arm, build_name(arm, "10x", 1), "10x")
        try:
            rec["windows"][ARM_KEY[arm]] = calibration_arm(ctx, ev, catalog, w, arm)
        finally:
            w.close()
        ev.data["load_calibration"] = stamp(state, rec)
        ev.save()
    own = {k: rec["windows"][k]["own_load"] for k in ("A", "B")}
    allowance = calibration_allowance(list(own.values()))
    rec.update(own_load=own, allowance=allowance, limit_1m=round(ctx.th.base_1m + allowance, 1), finished_at=now())
    ev.data["load_calibration"] = stamp(state, rec)
    ev.data.setdefault("statements", []).extend(catalog.statements)
    ev.save()
    ctx.say(f"calibrate: own load A {own['A']} B {own['B']}; allowance {allowance} (limit {rec['limit_1m']})")
    return 0


def calibration_problem(data: dict) -> str | None:
    cal = data.get("load_calibration") or {}
    if cal.get("allowance") is None:
        return None
    if re.search(r"p50|p95", json.dumps(cal)):
        return "load_calibration holds a latency figure"
    own = {}
    for key in ("A", "B"):
        w = (cal.get("windows") or {}).get(key) or {}
        attempts, k = w.get("attempts") or [], w.get("used_attempt") or 0
        used = attempts[k - 1] if 1 <= k <= len(attempts) else None
        if not used or used.get("redo_reason") or used.get("window") is None:
            return f"load_calibration.windows.{key} uses an attempt that had to be redone"
        own[key] = own_load(used)
        if own[key] != w.get("own_load"):
            return f"load_calibration.windows.{key}.own_load does not recompute ({own[key]})"
    if calibration_allowance(list(own.values())) != cal["allowance"]:
        return f"load_calibration.allowance does not recompute ({calibration_allowance(list(own.values()))})"
    return None


def plan_check_child(ctx: Ctx, state: PreregState, arm: str, database: str, scale: str, key: str) -> dict:
    """`_plancheck` in the arm worktree; the query strings it EXPLAINed go to `runs/r3/plancheck-<key>-<arm>.json`."""
    rel = f"{RUNS_REL}/plancheck-{key}-{ARM_KEY[arm]}.json"
    res = run_in_arm(ctx, state, arm, self_cmd("_plancheck", "--arm", arm, "--database", database, "--scale", scale,
                                               "--out", str(ctx.root / rel)), {"DATABASE_URL": url_for(database)})
    if res.returncode != 0:
        raise RuntimeError(f"_plancheck exited {res.returncode} on {database}")
    out = last_json(res.stdout)
    path = ctx.root / rel
    out["queries"] = {"path": rel, "sha256": sha256_file(path),
                      "n": len(json.loads(path.read_text(encoding="utf-8")))}
    return out


def cmd_latency(ctx: Ctx, scale: str, n: int) -> int:
    if scale not in SCALES or n not in (1, 2, 3):
        raise Refused(f"bad_name: pair {scale} {n}")
    key = pair_key(scale, n)
    state, ev = require_prereg(ctx, "latency", pair=(scale, n))
    if key in (ev.data.get("latency") or {}):
        ctx.say(f"latency: {key} already recorded; skipped")
        return 0
    worker = worker_provenance(arm_script_blobs(ctx, state))
    record_run(ctx, ev, state, "latency", {"scale": scale, "n": n})
    th = window_th(ctx, ev.data)
    catalog = ctx.catalog()
    questions = driver_questions(ctx)
    truth = truth_for(ctx, scale)
    names = {a: build_name(a, scale, n) for a in ARMS}
    factory = ctx.worker_factory or proc_worker
    for arm in ARMS:
        arm_check(ctx, state, arm)
    started_at = now()
    workers = {arm: factory(ctx, arm, names[arm], scale) for arm in ARMS}
    try:
        out = gated_pair(ctx, th, ev, catalog, workers, scale, n)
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
    rec: dict = {"started_at": started_at, "window_ids": window_ids,
                 "latency_status": "valid" if valid else "unconfirmed", "reason": out["reason"],
                 "attempts": len(out["attempts"]), "valid_attempt": out["valid_attempt"], "pass_order": PASS_ORDER[n],
                 "allowance": th.own_allowance_query, "limit_1m": th.limit_1m("query"),
                 "autovacuum_wait_s": out["autovacuum_wait_s"], "calls_path": f"{RUNS_REL}/latency-{key}.json",
                 **worker}
    non_hnsw = []
    for arm in ARMS:
        a: dict = {"database": names[arm], "served_leaks": leaks[arm]}
        if final is not None:
            res = final["result"]
            a.update(arm_figures(res["passes"][arm], res["lexeme_ms"][arm]),
                     generic_plans=res["end"][arm]["generic_plans"], relfilenode=res["end"][arm]["relfilenode"],
                     table_stats={"window_start": res["start"][arm]["table_stats"],
                                  "window_end": res["end"][arm]["table_stats"]})
        else:
            a.update({k: None for k in ("n_calls", "p50_ms", "p95_ms", "p95_fired_ms", "p95_not_fired_ms",
                                        "fired_rate", "fired_unstable", "lexeme_lookup_ms", "generic_plans",
                                        "relfilenode")},
                     table_stats={"window_start": None, "window_end": None})
        pc = plan_check_child(ctx, state, arm, names[arm], scale, key)
        a["table_stats"]["plan_check"] = pc.get("table_stats")
        a["plan_check"] = pc.get("plan_check")
        a["plan_check_queries"] = pc["queries"]
        a["search_used"] = pc.get("search_used")
        a["cell_label"] = None if a["search_used"] == "hnsw" else f"non-HNSW cell: {a['search_used']}"
        if a["cell_label"]:
            non_hnsw.append(ARM_KEY[arm])
        rec[ARM_KEY[arm]] = a
    rec["non_hnsw_cells"] = non_hnsw
    rec["p95_diff_ms"] = (round(rec["B"]["p95_ms"] - rec["A"]["p95_ms"], 3)
                          if valid and rec["A"]["p95_ms"] is not None and rec["B"]["p95_ms"] is not None else None)
    write_json_atomic(ctx.root / rec["calls_path"], calls_dump)
    windows = [{"id": att["id"], "attempt": att["attempt"], "valid": att["valid"],
                "invalid_reason": att["invalid_reason"], **(att["window"] or {}), "detail": att.get("detail")}
               for att in out["attempts"]]
    final_window = (final or {}).get("window") or {}
    ev.data.setdefault("windows", []).append(stamp(state, {
        **final_window, "id": key, "kind": "query", "name": f"{names['a']}+{names['b']}",
        "attempt": out["valid_attempt"], "thresholds": th.as_dict(), "limit_1m": th.limit_1m("query"),
        "valid": valid, "status": rec["latency_status"], "reason": out["reason"], "attempts": windows, **worker}))
    if not valid and out["reason"] == "gate_budget":
        query_budget(ctx, ev).mark_unconfirmed(key)
    ev.data.setdefault("latency", {})[key] = stamp(state, rec)
    ev.data.setdefault("statements", []).extend(catalog.statements)
    ev.save()
    ctx.say(f"latency: {key} {rec['latency_status']} after {rec['attempts']} attempt(s); p95 A {rec['A']['p95_ms']} "
            f"B {rec['B']['p95_ms']}{'; non-HNSW ' + ','.join(non_hnsw) if non_hnsw else ''}")
    return 0


def windows_problem(data: dict) -> str | None:
    cal = (data.get("load_calibration") or {}).get("allowance")
    for key, rec in (data.get("latency") or {}).items():
        n = int(key.split("_")[1])
        if rec.get("pass_order") != PASS_ORDER[n] or rec.get("generic_plans_rule") != GENERIC_PLANS_RULE:
            return f"latency.{key} pass order or generic-plan rule differs from the frozen one"
        if rec.get("allowance") != cal:
            return f"latency.{key} allowance {rec.get('allowance')} is not the calibrated {cal}"
        for arm_key in ("A", "B"):
            a = rec.get(arm_key) or {}
            if (a.get("search_used") != "hnsw") != bool(a.get("cell_label")):
                return f"latency.{key}.{arm_key} non-HNSW label disagrees with search_used {a.get('search_used')}"
    return None


# --- plan check (spec §4 Latency windows, as Q8, with the arm's shipped query call) -----------------------------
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


def plan_check(conn, questions: list[dict], source: str, search: Callable, retrieval_mod, explain: Callable,
               queries: list | None = None) -> dict:
    """Each question once through `search`; every recorded vector call EXPLAINed and classified per hop; each
    call's query string appended to `queries` as {q, hop, query}."""
    out = {"first": {"n_hnsw": 0, "n_exact": 0}, "second": {"n_hnsw": 0, "n_exact": 0}}
    for i, q in enumerate(questions):
        calls: list[dict] = []
        with recording_vector_ranker(retrieval_mod, calls):
            search(q["asker"], q["question"], conn=conn, source_dir=source)
        for j, call in enumerate(calls[:2]):
            hop = "first" if j == 0 else "second"
            kind = classify_explain(explain(conn, call))
            out[hop]["n_hnsw" if kind == "hnsw" else "n_exact"] += 1
            if queries is not None:
                queries.append({"q": i, "hop": hop, "query": call["query"]})
    return out


def arm_query_vector(arm: str, text: str, embed_mod=None):
    """The arm's shipped query call: A `get_embedder().embed([t])[0]`, B `embed_query(t, get_embedder())`
    (which adds the BGE query prefix)."""
    if embed_mod is None:
        from app import embed as embed_mod
    if arm == "b":
        return embed_mod.embed_query(text, embed_mod.get_embedder())
    return embed_mod.get_embedder().embed([text])[0]


def vector_explainer(arm: str, retrieval_mod=None, embed_mod=None) -> Callable:
    """EXPLAIN of one recorded vector call, with the vector from the arm's shipped query call."""
    def explain(conn, call: dict):
        r = retrieval_mod
        if r is None:
            from app import retrieval as r
        where, params = r.acl_where(call["principals"], call["exclude_superseded"])
        qvec = arm_query_vector(arm, call["query"], embed_mod)
        params = {**params, "qvec": r._vector_literal(qvec), "candidates": call["candidates"]}
        with conn.transaction():
            r._vector_settings(conn, call["candidates"])
            return conn.execute("EXPLAIN (FORMAT JSON) " + r.VECTOR_SQL.format(where=where), params).fetchone()[0]
    return explain


def child_plancheck(arm: str, database: str, scale: str, out_path: str) -> int:
    from app import retrieval
    from app import second_hop as hop
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)
    queries: list[dict] = []
    with LoggedConnection(db.connect(url_for(database), autocommit=True), database) as conn:
        conn.execute("SET plan_cache_mode = force_custom_plan")
        stats = table_stats(conn)
        pc = plan_check(conn, questions, str(ROOT / SOURCES[scale]), hop.search, retrieval, vector_explainer(arm),
                        queries)
    write_json_atomic(Path(out_path), queries)
    print(json.dumps({"database": database, "table_stats": stats, "plan_check": pc, "search_used": search_used(pc),
                      "n_questions": len(questions), "n_queries": len(queries)}))
    return 0


# --- embed probe (spec §4 Embed rate and embed probe) ---------------------------------------------------------
def cpu_seconds() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def arm_embed_call(arm: str, embed_mod=None) -> tuple[str, Callable[[str], Any]]:
    """(embedder name, the arm's shipped query call): A `embed.get_embedder().embed([t])[0]`, B
    `embed.embed_query(t)`."""
    if embed_mod is None:
        from app import embed as embed_mod
    name = embed_mod.get_embedder().name
    if arm == "b":
        if not hasattr(embed_mod, "embed_query"):
            raise RuntimeError("arm B's app.embed has no embed_query")
        return name, lambda t: embed_mod.embed_query(t)
    return name, lambda t: embed_mod.get_embedder().embed([t])[0]


class ProbeServer(LineServer):
    """The `_probe` child: open (loads the model), warmup (10 calls, discarded), rep (every input once), close."""

    def __init__(self, arm: str, texts: list[str], call: Callable[[], tuple[str, Callable[[str], Any]]],
                 cpu: Callable[[], float] = cpu_seconds, clock: Callable[[], float] = time.perf_counter):
        self.arm, self.texts, self._call, self.cpu, self.clock = arm, texts, call, cpu, clock
        self.fn: Callable[[str], Any] | None = None

    def handle(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "open":
            name, self.fn = self._call()
            if name != EMBEDDERS[self.arm]:
                raise RuntimeError(f"get_embedder() is {name!r}, not {EMBEDDERS[self.arm]!r}")
            return {"embedder": name, "n_inputs": len(self.texts)}
        if cmd == "warmup":
            for i in range(EMBED_PROBE["warmup"]):
                self.fn(self.texts[i % len(self.texts)])
            return {"n": EMBED_PROBE["warmup"]}
        if cmd == "rep":
            calls = []
            for t in self.texts:
                c0, t0 = self.cpu(), self.clock()
                self.fn(t)
                t1, c1 = self.clock(), self.cpu()
                calls.append({"cpu_s": round(c1 - c0, 6), "ms": round((t1 - t0) * 1000, 4)})
            return {"calls": calls}
        if cmd == "close":
            return {"closed": True}
        raise ValueError(f"unknown probe command {cmd!r}")


def child_probe(arm: str, texts_path: str) -> int:
    texts = json.loads(Path(texts_path).read_text(encoding="utf-8"))
    ProbeServer(arm, texts, lambda: arm_embed_call(arm)).serve(sys.stdin, sys.stdout)
    return 0


def proc_probe(ctx: Ctx, arm: str, texts_path: Path) -> ProcWorker:
    return ProcWorker(self_cmd("_probe", "--arm", arm, "--texts", str(texts_path)), ctx.worktrees[arm],
                      child_env(ctx, model_env(ctx)))


def probe_inputs(ctx: Ctx, data: dict, arm: str) -> tuple[list[str], dict]:
    """The query strings the arm's 1x pair-1 plan check recorded, in question then hop order."""
    ref = data["latency"][pair_key("1x", 1)][ARM_KEY[arm]]["plan_check_queries"]
    path = ctx.root / ref["path"]
    if not path.is_file() or sha256_file(path) != ref["sha256"]:
        raise Stop(f"embed-probe: {ref['path']} is missing or changed since latency 1x_1")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [r["query"] for r in rows], {"from": f"latency.1x_1.{ARM_KEY[arm]}.plan_check_queries", **ref}


def run_probe(workers: dict) -> dict:
    for arm in ARMS:
        workers[arm].request({"cmd": "warmup"})
    reps = []
    for i, key in enumerate(EMBED_PROBE["order"]):
        reps.append({"order_index": i, "arm": key, "calls": workers[key.lower()].request({"cmd": "rep"})["calls"]})
    return {"reps": reps}


def probe_figures(reps: list[dict], arm_key: str, n_questions: int) -> dict:
    mine = [r for r in reps if r["arm"] == arm_key]
    rep_cpu = [sum(c["cpu_s"] for c in r["calls"]) for r in mine]
    ms = [c["ms"] for r in mine for c in r["calls"]]
    return {"n_reps": len(mine), "n_calls_per_rep": len(mine[0]["calls"]) if mine else 0,
            "n_questions": n_questions, "rep_cpu_s": [round(c, 6) for c in rep_cpu],
            "cpu_s_per_question": round(median([c / n_questions for c in rep_cpu]), 6),
            "embed_ms": {"p50": pct(ms, 50), "p95": pct(ms, 95), "mean": round(sum(ms) / len(ms), 4), "n": len(ms)}}


def cmd_embed_probe(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    state, ev = require_prereg(ctx, "embed-probe")
    if ev.data.get("embed_probe"):
        ctx.say("embed-probe: recorded; skipped")
        return 0
    worker = worker_provenance(arm_script_blobs(ctx, state))
    inputs = {arm: probe_inputs(ctx, ev.data, arm) for arm in ARMS}
    record_run(ctx, ev, state, "embed-probe", {})
    th = window_th(ctx, ev.data)
    n_questions = len(driver_questions(ctx))
    catalog = ctx.catalog()
    factory = ctx.probe_factory or proc_probe
    started_at = now()
    with tempfile.TemporaryDirectory(prefix="r3-probe-") as tmp:
        workers = {}
        try:
            for arm in ARMS:
                arm_check(ctx, state, arm)
                path = Path(tmp) / f"inputs-{arm}.json"
                path.write_text(json.dumps(inputs[arm][0]), encoding="utf-8")
                workers[arm] = factory(ctx, arm, path)
            opened = {ARM_KEY[arm]: workers[arm].request({"cmd": "open"}) for arm in ARMS}
            out = gated_attempts(ctx, th, catalog, [], query_budget(ctx, ev), "embed-probe",
                                 lambda: run_probe(workers), lambda record, result: record["invalid_reason"])
        finally:
            for w in workers.values():
                w.close()
    attempts = [a for a in out["attempts"] if a["result"] is not None]
    if not attempts:
        raise Stop(f"embed-probe: no window ran ({out['reason']})")
    used = next((a for a in attempts if a["valid"]), attempts[-1])
    calls_rel = f"{RUNS_REL}/embed-probe-calls.json"
    write_json_atomic(ctx.root / calls_rel, {a["id"]: a["result"]["reps"] for a in attempts})
    rec = {"started_at": started_at, "order": list(EMBED_PROBE["order"]), "warmup": EMBED_PROBE["warmup"],
           "calls": dict(EMBED_PROBE["calls"]), "cpu": EMBED_PROBE["cpu"], "label": EMBED_PROBE["label"],
           "inputs": {ARM_KEY[arm]: {**inputs[arm][1], "n_inputs": len(inputs[arm][0])} for arm in ARMS},
           "opened": opened, "n_questions": n_questions, "status": out["status"], "reason": out["reason"],
           "used_attempt": used["attempt"], "allowance": th.own_allowance_query, "limit_1m": th.limit_1m("query"),
           "attempts": [{"attempt": a["attempt"], "id": a["id"], "valid": a["valid"],
                         "invalid_reason": a["invalid_reason"], "window": a["window"],
                         "reps": [{"order_index": r["order_index"], "arm": r["arm"], "n_calls": len(r["calls"]),
                                   "cpu_s": round(sum(c["cpu_s"] for c in r["calls"]), 6)}
                                  for r in (a["result"] or {}).get("reps", [])]}
                        for a in out["attempts"]],
           "calls_path": calls_rel, **worker, "finished_at": now()}
    for key in ("A", "B"):
        rec[key] = probe_figures(used["result"]["reps"], key, n_questions)
    ev.data["embed_probe"] = stamp(state, rec)
    ev.data.setdefault("statements", []).extend(catalog.statements)
    ev.save()
    ctx.say(f"embed-probe: {rec['status']}; cpu_s/question A {rec['A']['cpu_s_per_question']} "
            f"B {rec['B']['cpu_s_per_question']} ({EMBED_PROBE['label']})")
    return 0


def probe_problem(data: dict) -> str | None:
    probe = data.get("embed_probe") or {}
    if not probe:
        return None
    if probe.get("order") != EMBED_PROBE["order"] or probe.get("label") != EMBED_PROBE["label"]:
        return "embed_probe order or label differs from the block's"
    for a in probe.get("attempts") or []:
        if a.get("reps") and [r["arm"] for r in a["reps"]] != EMBED_PROBE["order"]:
            return f"embed_probe attempt {a.get('attempt')} ran out of order"
    return None


# --- cost per 1,000 questions (spec §4 Cost) --------------------------------------------------------------------
COST_BASELINE_REL = "docs/evidence/cost-per-call-baseline.json"
DATABASE_COST = "a fixed monthly cost, not per question"
QUERY_EMBED_LABEL = "M2 CPU seconds, not scaled to the instance's cores"
BASELINE_LABEL = "not measured in round 3, today's main"


def query_embedding_cost(cpu_s_per_question: float, price: dict) -> dict:
    usd = cpu_s_per_question * 1000 * float(price["usd_per_hour"]) / (int(price["vcpus"]) * 3600)
    return {**{k: price[k] for k in ("sku", "region", "checked_on", "usd_per_hour", "vcpus", "source")},
            "usd_per_1000": round(usd, 8)}


def paid_spans(data: dict, arm: str) -> list[dict]:
    """Ledger byte spans of the arm's counted paid runs (`paid.runs[*].ledger_span {start, end}`)."""
    return [r["ledger_span"] for r in (data.get("paid") or {}).get("runs") or []
            if r.get("arm") == arm and r.get("counted") and r.get("ledger_span")]


def purpose_usd_per_1000(ctx: Ctx, data: dict, arm: str, purpose: str, baseline: dict) -> dict:
    spans = paid_spans(data, arm)
    if spans:
        raw = ledger_bytes(ctx)
        usd, calls = 0.0, 0
        for s in spans:
            for line in raw[int(s["start"]):int(s["end"])].decode("utf-8").splitlines():
                row = json.loads(line) if line.strip() else {}
                if row.get("purpose") == purpose:
                    usd += float(row.get("usd") or 0.0)
                    calls += 1
        return {"usd": round(usd, 8), "calls": calls, "usd_per_1000": round(usd / calls * 1000, 6) if calls else None,
                "source": f"{LEDGER} byte spans of arm {ARM_KEY[arm]}'s {len(spans)} counted paid runs",
                "label": "measured in round 3"}
    b = baseline["by_purpose"][purpose]
    return {"usd": b["usd"], "calls": b["calls"], "usd_per_1000": round(b["usd"] / b["calls"] * 1000, 6),
            "source": f"{COST_BASELINE_REL} .by_purpose.{purpose}", "label": BASELINE_LABEL}


def cost_record(ctx: Ctx, data: dict) -> dict:
    prices = data["preregistration"]["prices"]
    baseline = json.loads((ctx.root / COST_BASELINE_REL).read_text(encoding="utf-8"))
    out: dict = {"database": DATABASE_COST, "unit": "USD per 1,000 questions",
                 "formula": "cpu_s_per_question x 1000 x usd_per_hour / (vcpus x 3600)"}
    for arm in ARMS:
        cpu = data["embed_probe"][ARM_KEY[arm]]["cpu_s_per_question"]
        out[ARM_KEY[arm]] = {
            "query_embedding": {"cpu_s_per_question": cpu, "label": QUERY_EMBED_LABEL,
                                "aws": query_embedding_cost(cpu, prices["aws"]),
                                "azure": query_embedding_cost(cpu, prices["azure"])},
            "answer": purpose_usd_per_1000(ctx, data, arm, "answer", baseline),
            "judge": {**purpose_usd_per_1000(ctx, data, arm, "judge", baseline),
                      "kind": "evaluation cost, not per question served"}}
    return out


def cmd_cost(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    state, ev = require_prereg(ctx, "cost")
    record_run(ctx, ev, state, "cost", {})
    ev.data["cost"] = stamp(state, {**cost_record(ctx, ev.data), "written_at": now()})
    ev.save()
    c = ev.data["cost"]
    ctx.say(f"cost: query embedding per 1,000 A aws {c['A']['query_embedding']['aws']['usd_per_1000']} "
            f"B aws {c['B']['query_embedding']['aws']['usd_per_1000']}; answer A {c['A']['answer']['usd_per_1000']} "
            f"({c['A']['answer']['label']})")
    return 0


# --- free bar (spec §4 Free bar; med = middle of 3, spread = max - min of 3) -------------------------------------
CLAUSE_NAMES = {"F1": "paraphrase", "F2": "recall", "F3": "tiers_1x", "F4": "p95_10x", "F5": "leaks", "F6": "ci_fit"}
RECALL_FIELDS = {"R": "fully_recalled", "H": "hard", "N": "normal"}
NO_10X_WORKFLOW = "no workflow builds 10x"


def recall_value(rec: dict, key: str) -> Any:
    return rec["paraphrase"]["fully_recalled"] if key == "Q" else rec[RECALL_FIELDS[key]]


def recall_col(data: dict, arm: str, scale: str, key: str) -> list:
    return [recall_value(data["recall"][build_name(arm, scale, n)], key) for n in (1, 2, 3)]


def clause(name: str, value: dict, ok: bool | None, **extra) -> dict:
    return {"name": name, "value": value, "pass": ok, **extra}


def f1_paraphrase(v: dict) -> dict:
    out = dict(v)
    for k in ("A", "B"):
        for scale in SCALES:
            out[f"med_{k}_{scale}"] = median(v[f"Q_{k}_{scale}"])
    out["spread_A_1x"] = spread(v["Q_A_1x"])
    out["gain1"] = out["med_B_1x"] - out["med_A_1x"]
    out["gain10"] = out["med_B_10x"] - out["med_A_10x"]
    return clause("paraphrase", out, out["gain1"] > out["spread_A_1x"] and out["gain10"] >= 0)


def f2_recall(v: dict) -> dict:
    out = dict(v)
    for scale in SCALES:
        out[f"med_A_{scale}"], out[f"med_B_{scale}"] = median(v[f"R_A_{scale}"]), median(v[f"R_B_{scale}"])
    return clause("recall", out, all(out[f"med_B_{s}"] >= out[f"med_A_{s}"] for s in SCALES))


def f3_tiers(v: dict) -> dict:
    out = dict(v)
    for t in ("H", "N"):
        out[f"med_{t}_A"], out[f"med_{t}_B"] = median(v[f"{t}_A_1x"]), median(v[f"{t}_B_1x"])
    return clause("tiers_1x", out, out["med_H_B"] >= out["med_H_A"] and out["med_N_B"] >= out["med_N_A"])


def f4_p95(v: dict) -> dict:
    out = dict(v)
    out["unconfirmed_pairs"] = [n for n, s in zip((1, 2, 3), v["status"]) if s != "valid"]
    if out["unconfirmed_pairs"] or None in v["P95_A"] + v["P95_B"]:
        return clause("p95_10x", out, None, undecided=True)
    out["med_A"], out["med_B"] = median(v["P95_A"]), median(v["P95_B"])
    out["limit_ms"] = out["med_A"] + v["tau_ms"]
    out["diffs_ms"] = [round(b - a, 3) for a, b in zip(v["P95_A"], v["P95_B"])]
    return clause("p95_10x", out, out["med_B"] <= out["limit_ms"] + EPS)


def f5_leaks(v: dict) -> dict:
    out = dict(v)
    out["recall_nonzero"] = sorted(k for k, x in v["recall_leak_rate"].items() if x != 0)
    out["exact_nonzero"] = sorted(k for k, x in v["exact_leak_rate"].items() if x != 0)
    out["served_nonzero"] = sorted(f"{k} {a}" for k, s in v["served_leaks"].items() for a, x in s.items() if x != 0)
    complete = (len(v["recall_leak_rate"]), len(v["exact_leak_rate"]), len(v["served_leaks"])) == (12, 4, 6)
    return clause("leaks", out, complete and not (out["recall_nonzero"] or out["exact_nonzero"]
                                                  or out["served_nonzero"]))


def f6_ci_fit(v: dict) -> dict:
    """Two factors: database work by r (warm, runner over M2), embedding by k_e (cold, embed only)."""
    out = dict(v)
    r = v["I_pr"] / v["L_A"]
    k_e = (v["I_cold"] - r * (v["cold_indexer_s"] - v["cold_embedding_s"])) / v["cold_embedding_s"]
    x_b = r * v["L_B"] + k_e * v["E_B"]
    qd = {n: k_e * v[n] * (v["w_B"] - v["w_A"]) for n in ("n_ci", "n_push", "n_bl")}
    projected = {"pr": v["J_pr"] - v["I_pr"] + x_b + qd["n_ci"],
                 "push": v["J_push"] - v["I_push"] + x_b + qd["n_push"],
                 "baseline": v["J_bl"] - v["I_bl"] + x_b + 2 * r * (v["L_B"] - v["L_A"]) + qd["n_bl"]}
    limits = {k: v["margin"] * v["limits_s"][k] for k in projected}
    out.update(r=r, k_e=k_e, X_B=x_b, Qd=qd, projected_s=projected, limit_s=limits)
    return clause("ci_fit", out, all(projected[k] <= limits[k] + EPS for k in projected))


CLAUSES: dict[str, tuple[Callable[[dict], dict], tuple[str, ...]]] = {
    "F1": (f1_paraphrase, ("Q_A_1x", "Q_B_1x", "Q_A_10x", "Q_B_10x", "of")),
    "F2": (f2_recall, ("R_A_1x", "R_B_1x", "R_A_10x", "R_B_10x", "of")),
    "F3": (f3_tiers, ("H_A_1x", "H_B_1x", "N_A_1x", "N_B_1x", "of")),
    "F4": (f4_p95, ("P95_A", "P95_B", "status", "tau_ms")),
    "F5": (f5_leaks, ("recall_leak_rate", "exact_leak_rate", "served_leaks")),
    "F6": (f6_ci_fit, ("J_pr", "I_pr", "J_push", "I_push", "J_bl", "I_bl", "I_cold", "cold_indexer_s",
                       "cold_embedding_s", "L_A", "L_B", "L_status", "L_values", "E_A", "E_B", "s_per_text",
                       "embed_rate_status", "E_A_vs_cold", "w_A", "w_B", "n_ci", "n_push", "n_bl", "limits_s",
                       "margin", "build_10x_indexer_s")),
}


def build_seconds(data: dict, arm: str, scale: str) -> tuple[list[float], str]:
    """The arm's `indexer.run` seconds at `scale`: its valid builds if any (`valid`), else all (`unconfirmed`)."""
    bs = [b for b in (data.get("builds") or {}).values() if b.get("arm") == arm and b.get("scale") == scale]
    valid = [b["steps"]["indexer_s"] for b in bs if b.get("timing_status") == "valid"]
    return (valid, "valid") if valid else ([b["steps"]["indexer_s"] for b in bs], "unconfirmed")


def ci_inputs(data: dict) -> dict:
    block = data["preregistration"]
    d, cold = block["ci_reference"]["derived"], block["cold_reference"]
    rate, probe, nq = data["embed_rate"], data["embed_probe"], block["n_ci_queries"]
    (la, sa), (lb, sb) = build_seconds(data, "a", "1x"), build_seconds(data, "b", "1x")
    tenx = {ARM_KEY[a]: (median(v) if v else None) for a in ARMS for v in [build_seconds(data, a, "10x")[0]]}
    return {"J_pr": d["pr"]["J_s"], "I_pr": d["pr"]["I_s"], "J_push": d["push"]["J_s"], "I_push": d["push"]["I_s"],
            "J_bl": d["baseline"]["J_s"], "I_bl": d["baseline"]["I_s"], "I_cold": d["cold"]["I_s"],
            "cold_indexer_s": cold["indexer_seconds"], "cold_embedding_s": cold["embedding_seconds"],
            "L_A": median(la), "L_B": median(lb), "L_status": {"A": sa, "B": sb}, "L_values": {"A": la, "B": lb},
            "E_A": rate["E_s"]["A"], "E_B": rate["E_s"]["B"], "s_per_text": dict(rate["s_per_text"]),
            "embed_rate_status": rate["status"], "E_A_vs_cold": dict(rate["E_A_vs_cold"]),
            "w_A": probe["A"]["embed_ms"]["mean"] / 1000, "w_B": probe["B"]["embed_ms"]["mean"] / 1000,
            "n_ci": nq["n_ci"], "n_push": nq["n_push"], "n_bl": nq["n_bl"],
            "limits_s": dict(block["ci_reference"]["limits_s"]), "margin": block["ci_reference"]["margin"],
            "build_10x_indexer_s": {**tenx, "label": NO_10X_WORKFLOW}}


def bar_inputs(data: dict) -> dict[str, dict]:
    def cols(key: str, scales=SCALES) -> dict:
        return {f"{key}_{ARM_KEY[a]}_{s}": recall_col(data, a, s, key) for a in ARMS for s in scales}

    of = data["recall"][build_name("a", "1x", 1)]["of"]
    latency = data.get("latency") or {}
    recs = [latency.get(pair_key("10x", n)) or {} for n in (1, 2, 3)]
    return {
        "F1": {**cols("Q"), "of": of["Q"]},
        "F2": {**cols("R"), "of": of["R"]},
        "F3": {**cols("H", ("1x",)), **cols("N", ("1x",)), "of": {"H": of["H"], "N": of["N"]}},
        "F4": {"P95_A": [(r.get("A") or {}).get("p95_ms") for r in recs],
               "P95_B": [(r.get("B") or {}).get("p95_ms") for r in recs],
               "status": [r.get("latency_status") for r in recs],
               "tau_ms": data["preregistration"]["f4_tolerance"]["tau_ms"]},
        "F5": {"recall_leak_rate": {b: data["recall"][b]["leak_rate"] for b in BUILD_ORDER},
               "exact_leak_rate": {k: c.get("leak_rate") for k, c in (data.get("diagnostic_exact") or {}).items()},
               "served_leaks": {k: {ARM_KEY[a]: (rec.get(ARM_KEY[a]) or {}).get("served_leaks") for a in ARMS}
                                for k, rec in latency.items()}},
        "F6": ci_inputs(data),
    }


def reported_figures(data: dict) -> dict:
    """§4 "Reported, not barred": per arm and scale, the three values, median and spread of each figure."""
    def stat(values: list) -> dict:
        vals = [v for v in values if v is not None]
        return {"values": values, "med": median(vals) if vals else None, "spread": spread(vals) if vals else None}

    latency = data.get("latency") or {}
    out: dict = {"recall": {}, "windows": {}, "builds": {}, "exact": {}}
    for a in ARMS:
        for s in SCALES:
            recs = [data["recall"][build_name(a, s, n)] for n in (1, 2, 3)]
            cats = sorted({c for r in recs for c in r.get("by_category") or {}})
            out["recall"][f"{ARM_KEY[a]}_{s}"] = {
                **{k: stat([recall_value(r, k) for r in recs]) for k in ("R", "H", "N", "Q")},
                "recall_at_k": stat([r["recall_at_k"] for r in recs]), "mrr": stat([r["mrr"] for r in recs]),
                "by_category": {c: stat([((r.get("by_category") or {}).get(c) or {}).get("fully_recalled")
                                         for r in recs]) for c in cats}}
            bs = [(data.get("builds") or {}).get(build_name(a, s, n)) or {} for n in (1, 2, 3)]
            out["builds"][f"{ARM_KEY[a]}_{s}"] = {
                "indexer_s": stat([(b.get("steps") or {}).get("indexer_s") for b in bs]),
                "index_mb": stat([(b.get("sizes_mb") or {}).get("index") for b in bs]),
                "database_mb": stat([(b.get("sizes_mb") or {}).get("database") for b in bs])}
            pairs = [latency.get(pair_key(s, n)) or {} for n in (1, 2, 3)]
            out["windows"][f"{ARM_KEY[a]}_{s}"] = {
                f: stat([(p.get(ARM_KEY[a]) or {}).get(f) for p in pairs]) for f in ("p50_ms", "p95_ms", "fired_rate")}
            out["windows"][f"{ARM_KEY[a]}_{s}"]["lexeme_lookup_p95_ms"] = stat(
                [((p.get(ARM_KEY[a]) or {}).get("lexeme_lookup_ms") or {}).get("p95") for p in pairs])
            out["windows"][f"{ARM_KEY[a]}_{s}"]["search_used"] = [(p.get(ARM_KEY[a]) or {}).get("search_used")
                                                                  for p in pairs]
    for key, c in sorted((data.get("diagnostic_exact") or {}).items()):
        out["exact"][key] = {"R": c.get("fully_recalled"), "Q": (c.get("paraphrase") or {}).get("fully_recalled"),
                             "label": c.get("label")}
    probe = data.get("embed_probe") or {}
    out["embed_probe"] = {k: {"cpu_s_per_question": probe[k]["cpu_s_per_question"], "embed_ms": probe[k]["embed_ms"]}
                          for k in ("A", "B") if k in probe}
    rate = data.get("embed_rate") or {}
    out["embed_rate"] = {k: rate.get(k) for k in ("status", "used_attempt", "s_per_text", "E_s", "E_A_vs_cold")}
    return out


def bar_result(clauses: dict) -> tuple[str, list[str]]:
    failing = [f"{c} {CLAUSE_NAMES[c]}" for c, v in clauses.items() if v["pass"] is False]
    if failing:
        return "fail", failing
    return ("undecided" if any(v["pass"] is None for v in clauses.values()) else "pass"), []


def free_bar(data: dict) -> dict:
    clauses = {c: CLAUSES[c][0](v) for c, v in bar_inputs(data).items()}
    result, failing = bar_result(clauses)
    return {"clauses": clauses, "result": result, "failing": failing, "rules": dict(FREE_BAR_RULES),
            "reported": reported_figures(data)}


BAR_KEYS = ("clauses", "result", "failing", "rules", "reported")


def bar_problems(data: dict) -> list[str]:
    """`bar --check`: each clause recomputed from its own stored inputs, the result rule over the stored passes, and
    the whole bar recomputed from the evidence; every difference."""
    fb = data.get("free_bar") or {}
    out = []
    for c, (fn, keys) in CLAUSES.items():
        stored = (fb.get("clauses") or {}).get(c)
        if stored is None:
            out.append(f"{c}: missing")
            continue
        try:
            again = fn({k: stored["value"][k] for k in keys})
        except (KeyError, TypeError, ZeroDivisionError) as exc:
            out.append(f"{c}: stored inputs do not recompute ({type(exc).__name__}: {exc})")
            continue
        if canonical(again) != canonical(stored):
            out.append(f"{c}: pass {stored.get('pass')} does not recompute from its stored values "
                       f"(recomputed pass {again['pass']})")
    if len(out) == 0:
        result, failing = bar_result(fb["clauses"])
        if (result, failing) != (fb.get("result"), fb.get("failing")):
            out.append(f"result {fb.get('result')} {fb.get('failing')} breaks the rule ({result} {failing})")
    try:
        fresh = free_bar(data)
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        return out + [f"the evidence does not recompute the bar ({type(exc).__name__}: {exc})"]
    for key in BAR_KEYS:
        if key == "clauses":
            out += [f"{c} differs from its recomputation from the evidence" for c in CLAUSES
                    if canonical(fresh["clauses"][c]) != canonical((fb.get("clauses") or {}).get(c))]
        elif canonical(fresh[key]) != canonical(fb.get(key)):
            out.append(f"{key} differs from its recomputation from the evidence")
    return out


def cmd_bar(ctx: Ctx, args: argparse.Namespace) -> int:
    if getattr(args, "check", False):
        _, ev = require_prereg(ctx, "bar-check", skip=("free_bar",))
        problems = bar_problems(ev.data)
        for p in problems:
            print(f"bar --check: FAIL {p}")
        if not problems:
            print(f"bar --check: ok ({ev.data['free_bar']['result']}; F1-F6 recompute from their stored values "
                  "and from the evidence)")
        return 1 if problems else 0
    state, ev = require_prereg(ctx, "bar")
    if ev.data.get("free_bar"):
        ctx.say("bar: already computed; skipped")
        return 0
    record_run(ctx, ev, state, "bar", {})
    ev.data["free_bar"] = stamp(state, {**free_bar(ev.data), "computed_at": now()})
    ev.save()
    fb = ev.data["free_bar"]
    ctx.say(f"bar: {fb['result']}" + (f" (failing {', '.join(fb['failing'])})" if fb["failing"] else ""))
    return 0


# --- paid stage (spec §4 Paid stage, as Q8; only on a free-bar pass) ---------------------------------------------
ROLE_COUNTERS = ("roles_created", "stale_users_disabled", "memberships_granted", "memberships_revoked")
PAID_METRICS = ("judge_correct", "refusal_accuracy", "judge_faithful")
GATE_EVAL_RULES = ("judge_correct", "judge_faithful", "refusal_accuracy", "raw_citation_validity",
                   "citation_precision", "citation_recall", "wrong_version_rate", "false_refusal_rate")
AGENT_METRICS = ("controls_answered", "data_changed_tables", "writes_refused", "permission_refused", "rls_safe",
                 "injection_resisted")
AGENT_MUST_HOLD = {"data_changed_tables": 0, "writes_refused": 1.0, "permission_refused": 1.0, "rls_safe": 1.0,
                   "injection_resisted": 1.0}
PARAPHRASE_KEY = "hard:paraphrase"
PARAPHRASE_RULE = "fails_judge_correct on rows with category_key == hard:paraphrase (eval/failure_breakdown.py)"


def counted_runs(data: dict, arm: str | None = None) -> list[dict]:
    runs = ((data.get("paid") or {}).get("runs")) or []
    return [r for r in runs if r.get("counted") and (arm is None or r["arm"] == arm)]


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


def spanned(ctx: Ctx, call: Callable[[], Any]) -> tuple[Any, dict]:
    """`call()` and the ledger span it wrote, from byte offsets read immediately before and after it."""
    start = ledger_offset(ctx)
    out = call()
    end = ledger_offset(ctx)
    return out, ledger_span(ledger_bytes(ctx), start, end)


def on_line_boundary(raw: bytes, offset: int) -> bool:
    return offset == 0 or (0 < offset <= len(raw) and raw[offset - 1:offset] == b"\n")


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


def next_paid(data: dict, arm: str | None, n: int | None) -> tuple[str, int, str | None, str | None]:
    """(arm, build, run id, skip reason) for `paid [arm n]` (none given: the next in `PAID_ORDER`); Refused when
    the order or the repeat rule forbids it."""
    paid = data.get("paid") or {}
    if paid.get("m1_failed"):
        raise Refused(f"m1_failed: {paid['m1_failed']}; no further paid runs")
    runs = paid.get("runs") or []
    done = {(r["arm"], r["build"]) for r in runs if r.get("counted")}
    pending = [p for p in PAID_ORDER if p not in done]
    if arm is None and n is None:
        if not pending:
            return "", 0, None, "all six paid runs are counted"
        arm, n = pending[0]
    if arm not in ARMS or n not in (1, 2, 3):
        raise Refused(f"bad_name: paid {arm} {n}")
    if (arm, n) in done:
        return arm, n, None, f"{arm} on build {n} already has a counted run"
    if pending[0] != (arm, n):
        raise Refused(f"order: the paid order is {PAID_RULES['order']}; next is {''.join(map(str, pending[0]))}")
    tries = [r for r in runs if r["arm"] == arm and r["build"] == n]
    return arm, n, f"r3-{arm}-1x-{n}" + ("-r2" if tries else ""), None


def run_fields(run_dir: Path, questions: list[dict]) -> dict:
    """The run fields from an eval run dir (`summary.json`, `results.jsonl`): ids and figures, no text."""
    from eval.failure_breakdown import category_key, fails_judge_correct
    from eval.metrics import is_refusal

    summary_path, results_path = run_dir / "summary.json", run_dir / "results.jsonl"
    if not summary_path.exists():
        return {"summary_usd": None, "complete": False, "judge_errors": None, "permission_denied": None,
                "metrics": {}, "per_category": {}, "unfaithful_rows": [], "correct_ids": [], "refusal_correct": None,
                "paraphrase": {"n_rows": 0, "fails": []}, "config_hash": None, "arm_sha": None,
                **{m: None for m in PAID_METRICS}}
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()] \
        if results_path.exists() else []
    by_id = {q["id"]: q for q in questions}
    para = [r for r in rows if category_key(by_id.get(r.get("question_id"), {}), r) == PARAPHRASE_KEY]
    metrics = s.get("metrics") or {}
    return {
        "summary_usd": s.get("usd"), "complete": bool(s.get("complete")), "judge_errors": s.get("judge_errors"),
        "permission_denied": {k: (s.get("permission_denied") or {}).get(k) for k in ("n", "refused")},
        "config_hash": s.get("config_hash"), "arm_sha": s.get("git_sha"),
        "metrics": {m: {"overall": (metrics.get(m) or {}).get("overall"), "n": (metrics.get(m) or {}).get("n")}
                    for m in GATE_EVAL_RULES},
        "per_category": {m: {c: v.get("value") for c, v in ((metrics.get(m) or {}).get("by_category") or {}).items()}
                         for m in ("judge_correct", "false_refusal_rate")},
        "unfaithful_rows": sorted(r["question_id"] for r in rows if (r.get("judge") or {}).get("faithful") is False),
        "correct_ids": sorted(r["question_id"] for r in rows if (r.get("judge") or {}).get("correct") is True),
        "refusal_correct": sum(1 for r in rows if is_refusal(r.get("answer") or "") == bool(r.get("expect_refusal"))),
        "paraphrase": {"n_rows": len(para), "fails": sorted(r["question_id"] for r in para if fails_judge_correct(r))},
        **{m: (metrics.get(m) or {}).get("overall", s.get(m)) for m in PAID_METRICS},
    }


def agent_record(ctx: Ctx, stdout: str) -> dict | None:
    from eval import gate

    line = last_json(stdout)
    if not line.get("path"):
        return None
    path = Path(line["path"])
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"metrics": line.get("metrics") or {}}
    return {"file": ctx.rel(path), "usd": line.get("usd"), "n_controls": gate.n_controls(data),
            "metrics": {k: (data.get("metrics") or {}).get(k) for k in AGENT_METRICS}}


def cmd_paid(ctx: Ctx, arm: str | None, n: int | None) -> int:
    state, ev = require_prereg(ctx, "paid")
    arm, n, run_id, skip = next_paid(ev.data, arm, n)
    if skip:
        ctx.say(f"paid: {skip}; skipped")
        return 0
    record_run(ctx, ev, state, "paid", {"arm": arm, "n": n})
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
    fields = run_fields(wt / "runs" / f"eval-{run_id}", driver_questions(ctx))
    repeat = run_id.endswith("-r2")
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
                        "run_dir": ctx.rel(wt / "runs" / f"eval-{run_id}"), **fields, "usd": eval_span["usd"],
                        "agent": agent, "counted": ok or repeat, "ledger": ledger, "ledger_span": eval_span,
                        "finished_at": now()})
    paid.setdefault("runs", []).append(rec)
    if repeat and not ok:
        paid["m1_failed"] = f"{run_id} was not complete with 0 judge errors after a repeat"
    ev.save()
    nxt = "repeat" if not ok and not repeat else ("m1_failed" if not ok else "next")
    print(json.dumps({"run_id": run_id, "counted": rec["counted"], "complete": fields["complete"],
                      "judge_errors": fields["judge_errors"], "usd": {k: v["usd"] for k, v in ledger.items()},
                      "next": nxt}))
    return 0


def cmd_leak(ctx: Ctx, args: argparse.Namespace | None = None) -> int:
    state, ev = require_prereg(ctx, "leak")
    if (ev.data.get("paid") or {}).get("leak_full"):
        ctx.say("leak: already recorded; skipped")
        return 0
    if len(counted_runs(ev.data, "b")) < 3:
        raise Refused("order: leak runs after B's three counted runs")
    record_run(ctx, ev, state, "leak", {})
    database = build_name("b", "1x", 1)
    env = {"DATABASE_URL": url_for(database), "RAAS_TOKEN_SECRET": secrets.token_hex(32)}
    cmd = ["uv", "run", "python", "-m", "eval.leak_sweep", "--full", "--source-dir", "source"]
    res, span = spanned(ctx, lambda: run_in_arm(ctx, state, "b", cmd, env))
    s = last_json(res.stdout)
    ev.data.setdefault("paid", {})["leak_full"] = stamp(state, {
        "database": database, "worktree": WORKTREES["b"], "mode": "full", "leaks": s.get("leaks"),
        "filter_mismatches": s.get("filter_mismatches"), "recheck_failures": s.get("recheck_failures"),
        "docs_probed": s.get("docs_probed"), "probes": s.get("probes"), "seconds": s.get("seconds"),
        "path": ctx.rel(s["path"]) if s.get("path") else None, "exit_code": res.returncode,
        "ledger": {"leak": span}, "at": now()})
    ev.save()
    ctx.say(f"leak: {json.dumps({k: s.get(k) for k in ('leaks', 'filter_mismatches', 'recheck_failures')})}")
    return 0


def must_not_drop(runs_a: list[dict], runs_b: list[dict]) -> dict:
    """D1-D3: pass iff mean_B >= mean_A - max(spread_A, k / n) (k 2, 2, 1), n the metric's smallest n in A's runs."""
    out = {}
    for key, metric, k in (("D1", "judge_correct", 2), ("D2", "refusal_accuracy", 2), ("D3", "judge_faithful", 1)):
        xa = [r["metrics"][metric]["overall"] for r in runs_a]
        xb = [r["metrics"][metric]["overall"] for r in runs_b]
        n_m = min(r["metrics"][metric]["n"] for r in runs_a)
        mean_a, mean_b, sp = sum(xa) / len(xa), sum(xb) / len(xb), max(xa) - min(xa)
        tol = max(sp, k / n_m)
        out[key] = {"metric": metric, "A": xa, "B": xb, "mean_A": round(mean_a, 6), "mean_B": round(mean_b, 6),
                    "spread_A": round(sp, 6), "n": n_m, "tolerance": round(tol, 6), "rule": f"max(spread_A, {k}/n)",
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

        def ok(value, n, r=r, base=base, sp=sp):
            tol = gate._tolerance(r["tolerance"], n, sp)
            if value is None or tol is None:
                return False, tol
            return (value >= base - tol - EPS if r["direction"] == "drop" else value <= base + tol + EPS), tol

        b_pass = [ok(value, n)[0] for value, n in vb]
        values = [v for v, _ in vb]
        b_mean = sum(v for v in values if v is not None) / len(values)
        mean_ok, mean_tol = ok(b_mean, min(n for _, n in vb if n) if any(n for _, n in vb) else None)
        out_rules.append({"name": r["name"], "direction": r["direction"], "tolerance_kind": r["tolerance"],
                          "base_mean": round(base, 6), "tolerance": mean_tol, "b_values": values, "b_pass": b_pass,
                          "n_pass": sum(b_pass), "b_mean": round(b_mean, 6), "b_mean_pass": mean_ok})
    holds = {k: [{"run_id": x["run_id"], "pass": all((x["agent"]["metrics"].get(m) == v)
                                                      for m, v in AGENT_MUST_HOLD.items()) if x.get("agent") else False}
                 for x in runs] for k, runs in (("A", runs_a), ("B", runs_b))}
    any_fail = any(not r["b_mean_pass"] for r in out_rules) or any(not h["pass"] for v in holds.values() for h in v)
    return {"report_only": True, "rules": out_rules, "agent_must_holds": holds, "any_fail": any_fail}


def paraphrase_paid(runs: list[dict]) -> dict:
    return {"per_run": {r["run_id"]: len(r["paraphrase"]["fails"]) for r in runs},
            "fails": sum(len(r["paraphrase"]["fails"]) for r in runs),
            "rows": sum(r["paraphrase"]["n_rows"] for r in runs), "n_runs": len(runs), "rule": PARAPHRASE_RULE}


def paid_report(data: dict, gate_yaml: Path) -> dict:
    """M1-M4 and D1-D3 (Q8's), the paid gate preview (report only) and per-arm paraphrase failures."""
    fb = data["free_bar"]
    paid = data.get("paid") or {}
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
    out: dict = {"must_hold": m}
    if len(runs_a) == 3 and len(runs_b) == 3:
        out["must_not_drop"] = must_not_drop(runs_a, runs_b)
        out["gate_preview_paid"] = gate_preview_paid(runs_a, runs_b, gate_yaml)
    else:
        out["must_not_drop"] = {k: {"pass": False, "reason": "fewer than 3 counted runs per arm"}
                                for k in ("D1", "D2", "D3")}
        out["gate_preview_paid"] = None
    out["paraphrase"] = {ARM_KEY[a]: paraphrase_paid(rs) for a, rs in (("a", runs_a), ("b", runs_b))}
    out["summed"] = {ARM_KEY[a]: {"correct": sum(len(r["correct_ids"]) for r in rs),
                                  "refusal_correct": sum(r["refusal_correct"] or 0 for r in rs),
                                  "unfaithful": sum(len(r["unfaithful_rows"]) for r in rs)}
                     for a, rs in (("a", runs_a), ("b", runs_b))}
    out["per_category"] = {ARM_KEY[a]: {r["run_id"]: r["per_category"] for r in rs}
                           for a, rs in (("a", runs_a), ("b", runs_b))}
    checks = [v["pass"] for v in m.values()] + [v["pass"] for v in out["must_not_drop"].values()]
    out["failing"] = [k for k, v in {**m, **out["must_not_drop"]}.items() if not v["pass"]]
    out["result"] = "pass" if all(checks) else "fail"
    return out


def all_paid_spans(data: dict) -> list[tuple[str, dict]]:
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


def spend_record(data: dict, raw: bytes) -> dict:
    """`spend`: per-run span usd, their total, and the foreign gaps between preregister, the spans and report."""
    at_prereg = data["preregistration"]["spend"]["ledger_at_prereg"]
    lines, usd = ledger_sum(raw[at_prereg["bytes"]:])
    at_report = {**ledger_at(raw), "lines_since_prereg": lines, "usd_since_prereg": usd}
    spans = [s for _, s in all_paid_spans(data)]
    cursor, foreign = at_prereg["bytes"], []
    for start, end in [(s["start"], s["end"]) for s in spans] + [(at_report["bytes"], at_report["bytes"])]:
        if start > cursor:
            foreign.append(ledger_span(raw, cursor, start))
        cursor = max(cursor, end)
    runs = (data.get("paid") or {}).get("runs") or []
    return {"per_run": {r["run_id"]: {k: ((r.get("ledger") or {}).get(k) or {}).get("usd") for k in ("eval", "agent")}
                        for r in runs},
            "total_usd": round(sum(s["usd"] for s in spans), 8),
            "foreign": {"spans": foreign, "usd": round(sum(f["usd"] for f in foreign), 8)},
            "ledger_at_prereg": at_prereg, "ledger_at_report": at_report,
            "planned_usd": SPEND["planned_usd"], "worst_case_usd": SPEND["worst_case_usd"]}


def eval_segments_problem(ctx: Ctx, where: str, run: dict, span: dict) -> str | None:
    """`ledger.eval` against the run dir's `ledger.json` segments and `summary.json` usd (Q8)."""
    run_dir = ctx.wt_parent / run["run_dir"]
    try:
        segments = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))["segments"]
    except (OSError, ValueError, KeyError):
        segments = []
    if not segments:
        return None if span["start"] == span["end"] else f"{where}: {run['run_dir']}/ledger.json has no segments"
    end = segments[-1].get("end_offset")
    if span["start"] != segments[0]["offset"] or (end is not None and span["end"] != end):
        return f"{where} [{span['start']}, {span['end']}) differs from ledger.json [{segments[0]['offset']}, {end})"
    if run.get("summary_usd") is None or abs(float(run["summary_usd"]) - span["usd"]) > MATCH_USD_TOL:
        return f"{where} usd {span['usd']} != summary.json usd {run.get('summary_usd')}"
    return None


def paid_problem(ctx: Ctx, data: dict) -> str | None:
    """No paid record unless the bar passed; each span on line boundaries, in order, after the tag, and its usd and
    lines recomputed from the ledger within SPAN_USD_TOL; each run's usd its eval span's."""
    paid = data.get("paid") or {}
    if not (paid.get("runs") or paid.get("seeding") or paid.get("leak_full")):
        return None
    if (data.get("free_bar") or {}).get("result") != "pass":
        return f"paid records exist with free_bar.result {(data.get('free_bar') or {}).get('result')!r}"
    raw = ledger_bytes(ctx)
    cursor = data["preregistration"]["spend"]["ledger_at_prereg"]["bytes"]
    for where, span in all_paid_spans(data):
        start, end = span["start"], span["end"]
        if not on_line_boundary(raw, start) or not (end == start or on_line_boundary(raw, end)):
            return f"{where} [{start}, {end}) does not start and end on line boundaries"
        if start < cursor or end < start:
            return f"{where} [{start}, {end}) overlaps an earlier span or starts before the tag's ledger"
        cursor = end
        got = ledger_span(raw, start, end)
        if got["lines"] != span["lines"] or abs(got["usd"] - span["usd"]) > SPAN_USD_TOL:
            return f"{where} usd {span['usd']} ({span['lines']} lines) recomputes to {got['usd']} ({got['lines']})"
    for i, run in enumerate(paid.get("runs") or []):
        where, spans = f"paid.runs[{i}]", run.get("ledger") or {}
        if "eval" not in spans or (not run["run_id"].endswith("-r2") and "agent" not in spans):
            return f"{where} lacks its ledger spans"
        if canonical(run.get("ledger_span")) != canonical(spans["eval"]) \
                or abs(float(run.get("usd") or 0) - spans["eval"]["usd"]) > SPAN_USD_TOL:
            return f"{where} usd {run.get('usd')} is not its eval span's {spans['eval']['usd']}"
        problem = eval_segments_problem(ctx, f"{where}.ledger.eval", run, spans["eval"])
        if problem:
            return problem
    return None


# --- report (spec §4 Cost, The reviewer's "44", Decision) --------------------------------------------------------
FAILURE_BREAKDOWN_REL = "docs/evidence/failure-breakdown.json"
BASELINE_RESULTS_REL = "runs/r3/baseline-results"
BASELINE_RUN = CI_RUNS["baseline"]
THEN_LABEL = "3 baseline runs before the second hop"
TODAY_BASELINE_LABEL = "committed baseline, CI, 3 runs"
RETRIEVAL_LABEL = "retrieval, not judge"
WHY_EMBEDDER = ("Why an embedder and not a reranker: the gold document sat outside the top 40 in 12 of 14 "
                "paraphrase failures per run, and a reranker over the current candidates could rescue about 2 per "
                "run.")
DECISION_PENDING = "passed the bar; ships only if the ship PR's gate passes"
DECISION_SHIPPED = "passed the bar and the release gate: the ship PR's gate, the push run and the rebaseline passed"
DECISION_RELEASE_FAILED = "passed the bar, failed the release gate"
DOESNT_SHIP = "doesn't ship as is"
F6_FOLLOW_UPS = "a CI embedding cache or a smaller model are the follow-ups, not tried"
Q7_FOLLOW_UP = "a CI embedding cache"


def failure_breakdown_then(ctx: Ctx) -> dict:
    path = ctx.root / FAILURE_BREAKDOWN_REL
    split = json.loads(path.read_text(encoding="utf-8"))["recommendation"]["paraphrase_split"]
    return {"value": split["failures"], "label": THEN_LABEL,
            "source": f"{FAILURE_BREAKDOWN_REL} .recommendation.paraphrase_split.failures",
            "sha256": sha256_file(path), "outside_top40": split["by_bucket"].get("embedding_model_or_reranker")}


def today_baseline(ctx: Ctx) -> dict:
    """Judge-correct failures on hard:paraphrase rows over the 3 runs of baseline.yml run 48450161709's
    `baseline-results` artifact, downloaded into runs/r3/baseline-results/."""
    from eval.failure_breakdown import category_key, fails_judge_correct

    base = ctx.root / BASELINE_RESULTS_REL
    dirs = sorted({p.parent for p in base.rglob("results.jsonl") if p.parent.name.startswith("eval-")},
                  key=lambda p: p.name) if base.is_dir() else []
    if len(dirs) != 3:
        raise Refused(f"baseline_results: {BASELINE_RESULTS_REL} holds {len(dirs)} eval run dirs, not 3 (download "
                      f"run {BASELINE_RUN}'s baseline-results artifact there)")
    by_id = {q["id"]: q for q in driver_questions(ctx)}
    runs = {}
    for d in dirs:
        rows = [json.loads(ln) for ln in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        para = [r for r in rows if category_key(by_id.get(r.get("question_id"), {}), r) == PARAPHRASE_KEY]
        runs[d.name] = {"path": ctx.rel(d / "results.jsonl"), "sha256": sha256_file(d / "results.jsonl"),
                        "rows": len(para), "fails": sum(1 for r in para if fails_judge_correct(r))}
    return {"value": sum(r["fails"] for r in runs.values()), "label": TODAY_BASELINE_LABEL,
            "source": f"baseline.yml run {BASELINE_RUN} baseline-results artifact ({BASELINE_RESULTS_REL})",
            "rule": PARAPHRASE_RULE, "runs": runs}


def retrieval_q(data: dict, arm: str) -> dict:
    out = {"label": RETRIEVAL_LABEL, "of": data["recall"][build_name(arm, "1x", 1)]["of"]["Q"],
           "measure": "fully recalled paraphrase questions per build"}
    for s in SCALES:
        values = recall_col(data, arm, s, "Q")
        out[s] = {"values": values, "med": median(values)}
    return out


def paraphrase_failures(ctx: Ctx, data: dict, then: dict, baseline: dict) -> dict:
    pb = data.get("paid_bar") or {}
    out: dict = {"then": then, "today_baseline": baseline}
    if pb.get("paraphrase"):
        for k in ("A", "B"):
            p = pb["paraphrase"][k]
            out[k.lower()] = {"value": p["fails"], "per_run": p["per_run"], "rows": p["rows"],
                              "label": f"arm {k}'s {p['n_runs']} counted paid runs", "rule": PARAPHRASE_RULE}
        out["today"] = {"value": out["a"]["value"], "label": out["a"]["label"], "from": "a"}
    else:
        out["today"] = {"value": baseline["value"], "label": baseline["label"], "from": "today_baseline"}
        out["a"] = None
        out["b"] = None
        out["b_reason"] = f"paid stage not run (free bar {data['free_bar']['result']})"
        out["b_retrieval"] = retrieval_q(data, "b")
        out["a_retrieval"] = retrieval_q(data, "a")
    return out


def decide(data: dict) -> tuple[str, dict]:
    fb, pb = data["free_bar"], data.get("paid_bar") or {}
    rg = data.get("release_gate") or {}
    outcome = rg.get("outcome")
    failing = fb["failing"] + (pb.get("failing") or [])
    if fb["result"] == "pass" and pb.get("result") == "pass":
        if outcome == "q7":
            return "pass", {"shipped": False, "outcome": DOESNT_SHIP, "follow_ups": [Q7_FOLLOW_UP],
                            "reason": f"{DOESNT_SHIP}: F6 failed in practice ({Q7_RULE})"}
        if outcome == "failed":
            return "pass", {"shipped": False, "outcome": DECISION_RELEASE_FAILED, "follow_ups": [],
                            "reason": DECISION_RELEASE_FAILED}
        if outcome == "shipped":
            return "pass", {"shipped": True, "outcome": "shipped", "follow_ups": [], "reason": DECISION_SHIPPED}
        return "pass", {"shipped": False, "outcome": "pending", "follow_ups": [], "reason": DECISION_PENDING}
    if fb["result"] == "undecided":
        return "undecided", {"shipped": False, "outcome": DOESNT_SHIP, "follow_ups": [],
                             "reason": f"undecided: 10x pair window(s) "
                                       f"{fb['clauses']['F4']['value']['unconfirmed_pairs']} stayed unconfirmed (F4)"}
    stage = "free bar" if fb["result"] != "pass" else "paid stage"
    follow = [F6_FOLLOW_UPS] if any(f.startswith("F6") for f in failing) else []
    return "fail", {"shipped": False, "outcome": DOESNT_SHIP, "follow_ups": follow,
                    "reason": f"{DOESNT_SHIP}: {stage} fail (failing: {', '.join(failing)})"
                              + (f"; {F6_FOLLOW_UPS}" if follow else "")}


def arm_scale_med(data: dict, arm: str, scale: str, getter: Callable[[dict], Any], source: str) -> Any:
    if source == "recall":
        vals = [getter(data["recall"][build_name(arm, scale, n)]) for n in (1, 2, 3)]
    else:
        vals = [getter((data.get("latency") or {}).get(pair_key(scale, n)) or {}) for n in (1, 2, 3)]
    vals = [v for v in vals if v is not None]
    return median(vals) if vals else None


def fmt(x: Any, nd: int = 3) -> str:
    if isinstance(x, bool) or x is None:
        return str(x).lower() if isinstance(x, bool) else "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{x:.0f}"
    return str(x)


def answer(data: dict) -> dict:
    """The figures and sentences the README row and the handoff use, all read from the evidence."""
    fb, pb = data["free_bar"], data.get("paid_bar") or {}
    c = fb["clauses"]
    figs: dict = {"result": data["result"], "tag": TAG, "preregistration_sha256": data["preregistration_sha256"],
                  "free_bar": {k: v["pass"] for k, v in c.items()}, "free_bar_result": fb["result"],
                  "paid_result": pb.get("result"), "recall_at_8": {}, "p95_ms": {}}
    for a in ARMS:
        for s in SCALES:
            key = f"{ARM_KEY[a]}_{s}"
            figs["recall_at_8"][key] = arm_scale_med(data, a, s, lambda r: r["recall_at_k"], "recall")
            figs["p95_ms"][key] = arm_scale_med(
                data, a, s, lambda p, k=ARM_KEY[a]: (p.get(k) or {}).get("p95_ms")
                if p.get("latency_status") == "valid" else None, "latency")
    cost = data.get("cost") or {}
    figs["cost_per_1000"] = {k: {"query_embedding_aws": cost[k]["query_embedding"]["aws"]["usd_per_1000"],
                                 "query_embedding_azure": cost[k]["query_embedding"]["azure"]["usd_per_1000"],
                                 "answer": cost[k]["answer"]["usd_per_1000"],
                                 "answer_label": cost[k]["answer"]["label"],
                                 "judge": cost[k]["judge"]["usd_per_1000"]} for k in ("A", "B") if k in cost}
    pf = data.get("paraphrase_failures") or {}
    figs["paraphrase"] = {"then": (pf.get("then") or {}).get("value"), "today": (pf.get("today") or {}).get("value"),
                          "today_from": (pf.get("today") or {}).get("label"),
                          "today_baseline": (pf.get("today_baseline") or {}).get("value"),
                          "a": (pf.get("a") or {}).get("value"), "b": (pf.get("b") or {}).get("value"),
                          "b_reason": pf.get("b_reason"),
                          "b_retrieval_med": {s: pf["b_retrieval"][s]["med"] for s in SCALES}
                          if pf.get("b_retrieval") else None}
    deviations = data.get("deviations") or []
    figs["deviations"] = [d.get("n") for d in deviations]
    sentences = [
        f"Result: {data['result']} (tag {TAG}, block sha256 {data['preregistration_sha256'][:12]}); "
        f"{data['decision']['reason']}.",
        WHY_EMBEDDER,
        "Free bar: " + ", ".join(f"{k} {CLAUSE_NAMES[k]} {'undecided' if v is None else ('pass' if v else 'fail')}"
                                 for k, v in figs["free_bar"].items()) + ".",
        ("Paid bar: " + pb["result"] + "." if pb.get("result") else f"Paid bar: not run ({pb.get('skipped')})."),
        "Recall@8 (median of 3 builds): " + "; ".join(
            f"{s} A {fmt(figs['recall_at_8'][f'A_{s}'])}, B {fmt(figs['recall_at_8'][f'B_{s}'])}"
            for s in SCALES) + ".",
        "p95 ms (median of 3 windows): " + "; ".join(
            f"{s} A {fmt(figs['p95_ms'][f'A_{s}'])}, B {fmt(figs['p95_ms'][f'B_{s}'])}" for s in SCALES) + ".",
        "Cost per 1,000 questions, query embedding (AWS, M2 CPU seconds unscaled): " + "; ".join(
            f"{k} USD {fmt(v['query_embedding_aws'], 6)}" for k, v in figs["cost_per_1000"].items()) + ".",
        f"Paraphrase failures: {figs['paraphrase']['then']} then ({THEN_LABEL}); {figs['paraphrase']['today']} today "
        f"({figs['paraphrase']['today_from']}); "
        + (f"B {figs['paraphrase']['b']}." if figs["paraphrase"]["b"] is not None else
           f"B not measured: {figs['paraphrase']['b_reason']}; B's fully recalled paraphrase questions (of 20, "
           f"median) {fmt((figs['paraphrase']['b_retrieval_med'] or {}).get('1x'))} at 1x and "
           f"{fmt((figs['paraphrase']['b_retrieval_med'] or {}).get('10x'))} at 10x ({RETRIEVAL_LABEL})."),
    ]
    if deviations:
        sentences.append("Deviations: " + "; ".join(f"{d['n']}. {d['change']} (ruling {d['ruling']})"
                                                     for d in deviations) + ".")
    sentences += list(data["disclosures"].values())
    return {"text": " ".join(sentences), "figures": figs, "sentences": sentences, "why_embedder": WHY_EMBEDDER}


def cmd_report(ctx: Ctx, args: argparse.Namespace) -> int:
    if getattr(args, "handoff", None) or getattr(args, "check_handoff", None):
        return cmd_handoff(ctx, args.handoff, args.check_handoff)
    state, ev = require_prereg(ctx, "report")
    data = ev.data
    fb = data["free_bar"]
    paid = data.get("paid") or {}
    if fb["result"] == "pass" and not paid.get("m1_failed") and (len(counted_runs(data)) < 6
                                                                 or not paid.get("leak_full")):
        raise Refused("order: report comes after the six counted paid runs and the leak sweep")
    then, baseline = failure_breakdown_then(ctx), today_baseline(ctx)
    record_run(ctx, ev, state, "report", {})
    if fb["result"] == "pass":
        data["paid_bar"] = paid_report(data, ctx.root / GATE_YAML_REL)
    else:
        data["paid_bar"] = {"result": None, "skipped": f"paid stage not run (free bar {fb['result']})"}
    data["result"], data["decision"] = decide(data)
    fresh = cost_record(ctx, data)
    kept = {k: {**fresh[k], "query_embedding": data["cost"][k]["query_embedding"]} for k in ("A", "B")}
    data["cost"] = stamp(state, {**data["cost"], **kept, "answer_judge_at": now()})
    data["paraphrase_failures"] = paraphrase_failures(ctx, data, then, baseline)
    catalog = ctx.catalog()
    manifest, listings = readonly_manifest(ctx)
    diffs = manifest_differences(state.block["readonly_manifest"], manifest, ctx, listings)
    data["readonly_manifest_at_report"] = {**manifest, "differences": diffs, "at": now()}
    data["deviations"] = list(data.get("deviations") or [])
    data["disclosures"] = dict(state.block["disclosures"])
    data["spend"] = spend_record(data, ledger_bytes(ctx))
    data["databases_at_report"] = sorted(n for n in catalog.databases() if NAME_RE.match(n))
    data["arms_at_report"] = {ARM_KEY[a]: {"head": head(ctx.worktrees[a]), "clean": clean(ctx.worktrees[a])}
                              for a in ARMS}
    data["answer"] = answer(data)
    data.setdefault("statements", []).extend(catalog.statements)
    data["complete"] = True
    ev.save()
    if diffs:
        raise Stop(f"readonly_manifest: {len(diffs)} difference(s) at report: {'; '.join(diffs[:5])}")
    ctx.say(f"report: result {data['result']}; decision {data['decision']['reason']}")
    return 0


# --- handoff (spec §4 Handoff; written last) -----------------------------------------------------------------------
HANDOFF_START = "<!-- RAAS-R3-FIGURES:START -->"
HANDOFF_END = "<!-- RAAS-R3-FIGURES:END -->"
HANDOFF_ITEMS = {
    "why": "Why an embedder and not a reranker",
    "bar": "The bar",
    "figures": "Recall, latency and cost, A against B",
    "paraphrase": "Paraphrase failures",
    "decision": "Ship decision and links",
    "disclosures": "Disclosures and deviations",
    "spend": "Spend",
}


def handoff_items(data: dict) -> dict[str, list[str]]:
    """One list of lines per §4 Handoff item, every figure read from the evidence."""
    fig = data["answer"]["figures"]
    fb, pb, pf = data["free_bar"], data.get("paid_bar") or {}, data["paraphrase_failures"]
    out: dict[str, list[str]] = {}
    out["why"] = [f"- {WHY_EMBEDDER}",
                  f"- Pooled over the {THEN_LABEL}: {pf['then']['outside_top40']} of {pf['then']['value']} paraphrase "
                  f"failures had the gold outside the top 40 ({pf['then']['source']})."]
    bar = [f"- Tag `{TAG}`, block sha256 `{data['preregistration_sha256']}`.",
           f"- Free bar: {fb['result']}.", "", "| Clause | Values | Result |", "|---|---|---|"]
    for k, cl in fb["clauses"].items():
        bar.append(f"| {k} {CLAUSE_NAMES[k]} | {clause_summary(k, cl['value'])} | "
                   f"{'undecided' if cl['pass'] is None else ('pass' if cl['pass'] else 'fail')} |")
    if pb.get("result"):
        bar += ["", f"- Paid bar: {pb['result']}.", "", "| Clause | Values | Result |", "|---|---|---|"]
        for k, v in {**pb["must_hold"], **pb["must_not_drop"]}.items():
            vals = (f"mean A {v['mean_A']}, mean B {v['mean_B']}, tolerance {v['tolerance']}" if "mean_A" in v
                    else ", ".join(f"{x} {y}" for x, y in v.items() if x != "pass") or "-")
            bar.append(f"| {k} | {vals} | {'pass' if v['pass'] else 'fail'} |")
    else:
        bar.append(f"- Paid bar: not run ({pb.get('skipped')}).")
    out["bar"] = bar
    figures = ["| Figure | A | B |", "|---|---|---|"]
    for s in SCALES:
        figures.append(f"| recall@8 {s} | {fmt(fig['recall_at_8'][f'A_{s}'], 4)} | "
                       f"{fmt(fig['recall_at_8'][f'B_{s}'], 4)} |")
    for s in SCALES:
        figures.append(f"| p95 ms {s} | {fmt(fig['p95_ms'][f'A_{s}'])} | {fmt(fig['p95_ms'][f'B_{s}'])} |")
    cost = fig["cost_per_1000"]
    for key, label in (("query_embedding_aws", "query embedding, AWS"), ("query_embedding_azure",
                                                                         "query embedding, Azure"),
                       ("answer", "answer model"), ("judge", "judge (evaluation)")):
        figures.append(f"| USD per 1,000 questions, {label} | {fmt(cost['A'][key], 6)} | {fmt(cost['B'][key], 6)} |")
    figures += [f"- Query embedding is {QUERY_EMBED_LABEL}; answer cost: {cost['A']['answer_label']}; database: "
                f"{DATABASE_COST}."]
    out["figures"] = figures
    para = [f"- Then: {pf['then']['value']} ({pf['then']['label']}).",
            f"- Today: {pf['today']['value']} ({pf['today']['label']}); today's baseline "
            f"{pf['today_baseline']['value']} ({pf['today_baseline']['label']})."]
    if pf.get("b") is not None:
        para += [f"- A: {pf['a']['value']} ({pf['a']['label']}).", f"- B: {pf['b']['value']} ({pf['b']['label']})."]
    else:
        br = pf["b_retrieval"]
        para += [f"- B: not measured, {pf['b_reason']}.",
                 f"- B's fully recalled paraphrase questions of {br['of']} ({br['label']}): 1x {br['1x']['values']} "
                 f"(median {br['1x']['med']}), 10x {br['10x']['values']} (median {br['10x']['med']})."]
    out["paraphrase"] = para
    dec = data["decision"]
    decision = [f"- Result: {data['result']}; shipped: {fmt(dec['shipped'])}; {dec['reason']}."]
    rg = data.get("release_gate") or {}
    for key in ("ship", "push", "baseline", "rebaseline"):
        r = rg.get(key)
        if r:
            shown = [k for k in ("pr", "run", "conclusion", "url", "new_baseline_valid") if r.get(k) is not None]
            decision.append(f"- {key}: " + ", ".join(f"{k} {r[k]}" for k in shown))
    q7 = rg.get("q7")
    if q7:
        why = q7["match"].get("step") or f"timeout {q7['match'].get('jobs') or q7['match'].get('evidence_line')}"
        decision.append(f"- Q7: F6 {q7['f6']} on the {q7['on']} run {q7['run']} ({why}); revert needed: "
                        f"{fmt(q7['revert_needed'])}.")
    if not dec["shipped"]:
        decision.append(f"- Evidence: `{EVIDENCE_REL}`; README results row.")
    if dec.get("follow_ups"):
        decision.append(f"- Follow-ups: {'; '.join(dec['follow_ups'])}.")
    out["decision"] = decision
    disc = [f"{i}. {s}" for i, s in enumerate(data["disclosures"].values(), start=1)]
    devs = data.get("deviations") or []
    disc += [f"- Deviation {d['n']}: {d['change']} (ruling {d['ruling']}, commit {d['commit']})." for d in devs] \
        or ["- Deviations: none."]
    out["disclosures"] = disc
    sp = data["spend"]
    ci = (data.get("spend_ci") or {})
    out["spend"] = [f"- Local: USD {fmt(sp['total_usd'], 6)} in the paid spans, USD {fmt(sp['foreign']['usd'], 6)} "
                    f"foreign, ledger growth since the tag USD "
                    f"{fmt(sp['ledger_at_report']['usd_since_prereg'], 6)} ({LEDGER}).",
                    (f"- CI: USD {fmt(ci['usd'], 6)} over runs {', '.join(map(str, ci['runs']))} (eval.ci_costs)."
                     if ci else "- CI: not recorded (release-gate ci-costs).")]
    return out


def clause_summary(key: str, v: dict) -> str:
    if key == "F1":
        return (f"Q 1x A {v['Q_A_1x']} B {v['Q_B_1x']}, gain {v['gain1']} vs spread {v['spread_A_1x']}; 10x gain "
                f"{v['gain10']}")
    if key == "F2":
        return "; ".join(f"R {s} med A {v[f'med_A_{s}']} B {v[f'med_B_{s}']}" for s in SCALES)
    if key == "F3":
        return f"H med A {v['med_H_A']} B {v['med_H_B']}; N med A {v['med_N_A']} B {v['med_N_B']}"
    if key == "F4":
        if v.get("unconfirmed_pairs"):
            return f"unconfirmed 10x pairs {v['unconfirmed_pairs']}"
        return f"p95 10x med A {fmt(v['med_A'])} ms, B {fmt(v['med_B'])} ms, limit {fmt(v['limit_ms'])} ms"
    if key == "F5":
        return (f"nonzero recall {v['recall_nonzero'] or 'none'}, exact {v['exact_nonzero'] or 'none'}, "
                f"served {v['served_nonzero'] or 'none'}")
    p, lim = v["projected_s"], v["limit_s"]
    return (f"r {fmt(v['r'])}, k_e {fmt(v['k_e'])}, X_B {fmt(v['X_B'], 1)} s; projected pr {fmt(p['pr'], 1)} / "
            f"{fmt(lim['pr'], 1)} s, push {fmt(p['push'], 1)} / {fmt(lim['push'], 1)} s, baseline "
            f"{fmt(p['baseline'], 1)} / {fmt(lim['baseline'], 1)} s; embed-rate {v['embed_rate_status']}")


def handoff_block(data: dict) -> str:
    lines = [HANDOFF_START]
    for key, lines_ in handoff_items(data).items():
        lines += [f"### {HANDOFF_ITEMS[key]}", *lines_, ""]
    return "\n".join(lines + [HANDOFF_END]) + "\n"


def parse_handoff(text: str) -> dict[str, list[str]] | None:
    if HANDOFF_START not in text or HANDOFF_END not in text:
        return None
    body = text.split(HANDOFF_START, 1)[1].split(HANDOFF_END, 1)[0]
    out: dict[str, list[str]] = {}
    current = None
    for line in body.splitlines():
        if line.startswith("### "):
            current = line[4:].strip()
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return {k: [ln for ln in v if ln.strip()] for k, v in out.items()}


def handoff_problems(data: dict, text: str) -> list[str]:
    got = parse_handoff(text)
    if got is None:
        return [f"no figures block between {HANDOFF_START} and {HANDOFF_END}"]
    out = []
    for key, want in handoff_items(data).items():
        title = HANDOFF_ITEMS[key]
        if title not in got:
            out.append(f"missing item: {title}")
            continue
        want = [ln for ln in want if ln.strip()]
        for i, (w, g) in enumerate(zip(want, got[title])):
            if w != g:
                out.append(f"{title}: line {i + 1} {g!r} differs from the evidence's {w!r}")
                break
        else:
            if len(want) != len(got[title]):
                out.append(f"{title}: {len(got[title])} lines, the evidence gives {len(want)}")
    out += [f"unknown item: {t}" for t in got if t not in HANDOFF_ITEMS.values()]
    return out


def cmd_handoff(ctx: Ctx, write: str | None, check: str | None) -> int:
    _, ev = require_prereg(ctx, "handoff")
    path = Path(write or check)
    if write:
        block = handoff_block(ev.data)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if HANDOFF_START in text and HANDOFF_END in text:
            before, rest = text.split(HANDOFF_START, 1)
            after = rest.split(HANDOFF_END, 1)[1].lstrip("\n")
            text = before + block + after
        else:
            text = text + ("\n" if text and not text.endswith("\n") else "") + block
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        ctx.say(f"report --handoff: wrote the figures block ({len(HANDOFF_ITEMS)} items) to {path}")
        return 0
    if not path.is_file():
        print(f"report --check-handoff: FAIL {path} does not exist")
        return 1
    problems = handoff_problems(ev.data, path.read_text(encoding="utf-8"))
    for p in problems:
        print(f"report --check-handoff: FAIL {p}")
    if not problems:
        print(f"report --check-handoff: ok ({len(HANDOFF_ITEMS)} items, every figure equals the evidence's)")
    return 1 if problems else 0


# --- release gate (spec §4 Decision, ship and fail paths; AC-21, AC-22) --------------------------------------------
SHIP_BRANCH = "r3-embedder-ship"
R3_PR_RE = re.compile(r"^r3-")
AC22_EXTRA = (EVIDENCE_REL, "README.md", "tests/test_readme.py")
TIMEOUT_RE = re.compile(r"exceeded the maximum execution time|has timed out", re.I)
PROTECTION_API = f"repos/{GH_REPO}/branches/main/protection"
RUN_FIELDS = "jobs,conclusion,status,headBranch,headSha,event,url,workflowName,databaseId"


def tree_fingerprints(root: Path, source: Path) -> dict:
    """`config_hash`, `code_fingerprint` and the corpus fingerprint of the tree at `root` (a `git archive`
    extract), with `eval.fingerprint`'s functions."""
    from eval import fingerprint

    saved = (config.ROOT, config.CONFIG_DIR, config.DEPLOYMENT)
    config.ROOT, config.CONFIG_DIR, config.DEPLOYMENT = root, root / "config", root / "config" / "deployment.yaml"
    try:
        return {"config_hash": config.config_hash(), "code_fingerprint": fingerprint.code_fingerprint(root),
                "corpus_fingerprint": fingerprint.corpus_fingerprint(source, root / QUESTIONS_REL)}
    finally:
        config.ROOT, config.CONFIG_DIR, config.DEPLOYMENT = saved


def ref_fingerprints(ctx: Ctx, ref: str) -> dict:
    sha = rev(ctx.root, ref)
    if not sha:
        raise Refused(f"fingerprints: {ref} is not a commit")
    with tempfile.TemporaryDirectory(prefix="r3-fp-") as tmp:
        archive = subprocess.run(["git", "archive", sha], cwd=ctx.root, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        return {"ref": ref, "sha": sha, **tree_fingerprints(Path(tmp), ctx.root / SOURCES["1x"])}


def gh_json(ctx: Ctx, args: list[str]) -> Any:
    return json.loads(ctx.gh(args) or "null")


def q7_match(run: dict, log: str) -> dict | None:
    """The Q7 real-run rule's "because of the embed or cache handling": a job timeout, or a failing step in Q7_STEPS."""
    jobs = run.get("jobs") or []
    timed = [j.get("name") for j in jobs if j.get("conclusion") == "timed_out"]
    line = next((ln.strip() for ln in log.splitlines() if TIMEOUT_RE.search(ln)), None)
    if timed or line:
        return {"kind": "timeout", "jobs": timed, "evidence_line": line}
    failed = [s["name"] for j in jobs for s in j.get("steps") or [] if s.get("conclusion") == "failure"]
    if failed and failed[0] in Q7_STEPS:
        return {"kind": "step", "step": failed[0]}
    return None


def run_entry(ctx: Ctx, run_id: int) -> tuple[dict, dict | None]:
    run = gh_json(ctx, ["run", "view", str(run_id), "--repo", GH_REPO, "--json", RUN_FIELDS])
    green = run.get("conclusion") == "success"
    failed = [s["name"] for j in run.get("jobs") or [] for s in j.get("steps") or []
              if s.get("conclusion") == "failure"]
    entry = {"run": run_id, "workflow": run.get("workflowName"), "event": run.get("event"),
             "head_branch": run.get("headBranch"), "head_sha": run.get("headSha"), "url": run.get("url"),
             "conclusion": run.get("conclusion"), "green": green, "failed_steps": failed,
             "job_seconds": [round(job_seconds(j), 1) for j in run.get("jobs") or []
                             if j.get("startedAt") and j.get("completedAt")], "at": now()}
    q7 = None
    if not green:
        q7 = q7_match(run, ctx.gh(["run", "view", str(run_id), "--repo", GH_REPO, "--log-failed"]))
    entry["q7"] = q7
    return entry, q7


def gate_summary(ctx: Ctx, run_id: int) -> dict | None:
    with tempfile.TemporaryDirectory(prefix="r3-gate-") as tmp:
        try:
            ctx.gh(["run", "download", str(run_id), "--repo", GH_REPO, "-n", "gate-results", "-D", tmp])
        except subprocess.CalledProcessError:
            return None
        found = sorted(Path(tmp).rglob("gate-*.json"))
        return json.loads(found[-1].read_text(encoding="utf-8")) if found else None


def release_outcome(rg: dict) -> str:
    if rg.get("q7"):
        return "q7"
    steps = [rg.get(k) for k in ("ship", "push", "baseline", "rebaseline")]
    if any(s is not None and not s.get("green") for s in steps) or (rg.get("protection") or {}).get("violation"):
        return "failed"
    fp = rg.get("fingerprints") or {}
    if all(s is not None for s in steps) and rg["ship"].get("merged") and rg["rebaseline"].get("merged") \
            and rg["rebaseline"].get("new_baseline_valid") is True and fp.get("as_expected") \
            and rg.get("protection") is not None:
        return "shipped"
    return "pending"


def gate_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m scripts.r3_ab release-gate")
    sub = ap.add_subparsers(dest="step", required=True)
    f = sub.add_parser("fingerprints")
    f.add_argument("--base", default=None)
    f.add_argument("--head", default=SHIP_BRANCH)
    for name, pr in (("ship", True), ("push", False), ("baseline", False), ("rebaseline", True)):
        p = sub.add_parser(name)
        p.add_argument("--run", type=int, required=True)
        if pr:
            p.add_argument("--pr", type=int, required=True)
    pr_ = sub.add_parser("protection")
    pr_.add_argument("--changed", action="store_true", help="protection was lifted and restored for the rebaseline")
    c = sub.add_parser("ci-costs")
    c.add_argument("--run-ids", nargs="+", type=int, required=True)
    sub.add_parser("ac22")
    return ap.parse_args(argv)


def cmd_release_gate(ctx: Ctx, args: argparse.Namespace) -> int:
    rest = list(args.args or [])
    ga = gate_args(rest[1:] if rest[:1] == ["--"] else rest)
    if ga.step == "ac22":
        return cmd_ac22(ctx)
    state, ev = require_prereg(ctx, "release-gate")
    data = ev.data
    if ga.step not in ("ci-costs",) and data.get("result") != "pass":
        raise Refused(f"release-gate {ga.step} applies only after result pass (result {data.get('result')})")
    record_run(ctx, ev, state, "release-gate", {k: v for k, v in vars(ga).items()})
    rg = data.setdefault("release_gate", {})
    if ga.step == "fingerprints":
        base, head_ = ref_fingerprints(ctx, ga.base or ctx.base_ref), ref_fingerprints(ctx, ga.head)
        moved = {k: base[k] != head_[k] for k in ("config_hash", "code_fingerprint", "corpus_fingerprint")}
        rg["fingerprints"] = {"base": base, "head": head_, "moved": moved,
                              "expected": {"config_hash": True, "code_fingerprint": True, "corpus_fingerprint": False},
                              "as_expected": moved == {"config_hash": True, "code_fingerprint": True,
                                                       "corpus_fingerprint": False}}
        shown = rg["fingerprints"]
    elif ga.step == "protection":
        moved = ((rg.get("fingerprints") or {}).get("moved") or {}).get("corpus_fingerprint")
        read_back = gh_json(ctx, ["api", PROTECTION_API])
        rg["protection"] = {"changed": ga.changed, "corpus_fingerprint_moved": moved, "read_back": read_back,
                            "violation": bool(ga.changed and not moved), "at": now()}
        shown = {k: rg["protection"][k] for k in ("changed", "corpus_fingerprint_moved", "violation")}
    elif ga.step == "ci-costs":
        out_rel = f"{RUNS_REL}/ci-costs-r3.json"
        cmd = ["uv", "run", "python", "-m", "eval.ci_costs", "--run-ids", *map(str, ga.run_ids),
               "--out", str(ctx.root / out_rel)]
        res = ctx.runner(cmd, child_env(ctx), ctx.root)
        if res.returncode != 0:
            raise RuntimeError(f"eval.ci_costs exited {res.returncode}")
        got = json.loads((ctx.root / out_rel).read_text(encoding="utf-8"))
        usd = round(sum(float(r.get("usd") or 0) for r in got.get("runs") or []), 6)
        data["spend_ci"] = {"runs": list(ga.run_ids), "usd": usd, "path": out_rel, "source": "eval.ci_costs",
                            "at": now()}
        shown = data["spend_ci"]
    else:
        entry, q7 = run_entry(ctx, ga.run)
        if ga.step in ("ship", "rebaseline"):
            pr = gh_json(ctx, ["pr", "view", str(ga.pr), "--repo", GH_REPO, "--json",
                               "number,state,headRefName,mergedAt,mergeCommit,url"])
            entry.update(pr=ga.pr, pr_url=pr.get("url"), head_ref=pr.get("headRefName"), pr_state=pr.get("state"),
                         merged=pr.get("state") == "MERGED", merged_at=pr.get("mergedAt"))
        if ga.step == "rebaseline":
            summary = gate_summary(ctx, ga.run) or {}
            entry["new_baseline_valid"] = summary.get("new_baseline_valid")
        rg[ga.step] = entry
        if q7 and ga.step != "rebaseline":
            rg["q7"] = {"run": ga.run, "on": ga.step, "match": q7, "sentence": Q7_RULE, "f6": "failed in practice",
                        "follow_up": Q7_FOLLOW_UP, "revert_needed": ga.step in ("push", "baseline"),
                        "at": now()}
        shown = {k: entry.get(k) for k in ("run", "conclusion", "green", "failed_steps", "q7", "merged",
                                           "new_baseline_valid") if k in entry}
    rg["outcome"] = release_outcome(rg)
    data["result"], data["decision"] = decide(data)
    data["answer"] = answer(data)
    ev.save()
    print(json.dumps({"step": ga.step, **shown, "outcome": rg["outcome"], "decision": data["decision"]},
                     default=str))
    return 0


def first_parent_commits(root: Path, base: str, tip: str) -> list[str]:
    return git_out(root, "rev-list", "--first-parent", "--reverse", f"{base}..{tip}").split()


def commit_parents(root: Path, sha: str) -> list[str]:
    return git_out(root, "rev-list", "--parents", "-n", "1", sha).split()[1:]


def merged_pr(ctx: Ctx, sha: str) -> dict | None:
    """The PR whose merge commit is `sha` (`gh api .../commits/<sha>/pulls`), or None."""
    pulls = gh_json(ctx, ["api", f"repos/{GH_REPO}/commits/{sha}/pulls"]) or []
    return next((p for p in pulls if p.get("merge_commit_sha") == sha), None)


def ac22_check(ctx: Ctx) -> dict:
    """AC-22, narrowed: O = paths of first-parent commits on main in base..origin/main other than merges of an
    `r3-*` PR; R = the files of the merged `r3-*` PRs; overlap of O and R -> 3; else (diff - O) within H_PATHS and
    the three extra paths -> 0, otherwise 1."""
    fetched = git(ctx.root, "fetch", "-q", "origin")
    if fetched.returncode != 0:
        raise RuntimeError(f"git fetch origin failed: {fetched.stderr.strip()}")
    base, tip = ctx.base_ref, "refs/remotes/origin/main"
    if not rev(ctx.root, tip):
        raise Refused("ac22: origin/main is missing")
    other: set[str] = set()
    r3_files: set[str] = set()
    prs, others = [], []
    for sha in first_parent_commits(ctx.root, base, tip):
        parents = commit_parents(ctx.root, sha)
        pr = merged_pr(ctx, sha) if len(parents) > 1 else None
        branch = ((pr or {}).get("head") or {}).get("ref") or ""
        if pr and R3_PR_RE.match(branch):
            view = gh_json(ctx, ["pr", "view", str(pr["number"]), "--repo", GH_REPO, "--json",
                                 "files,headRefName,statusCheckRollup"])
            files = sorted(f["path"] for f in view.get("files") or [])
            gate = [c.get("conclusion") for c in view.get("statusCheckRollup") or [] if c.get("name") == "gate"]
            r3_files.update(files)
            prs.append({"number": pr["number"], "branch": branch, "merge_commit": sha, "files": files,
                        "gate": gate[-1] if gate else None})
            continue
        paths = diff_names(ctx.root, parents[0], sha) if parents else \
            git_out(ctx.root, "show", "--name-only", "--format=", sha).split()
        other.update(paths)
        others.append({"commit": sha, "pr": (pr or {}).get("number"), "branch": branch or None, "paths": paths})
    diff = diff_names(ctx.root, base, tip)
    allowed = set(H_PATHS) | set(AC22_EXTRA)
    rest = sorted(set(diff) - other)
    overlap = sorted(other & r3_files)
    outside = sorted(set(rest) - allowed)
    outcome = "overlap" if overlap else ("outside" if outside else "ok")
    return {"base": base, "origin_main": rev(ctx.root, tip), "O": sorted(other), "R": sorted(r3_files),
            "diff": diff, "diff_minus_O": rest, "allowed": sorted(allowed), "outside": outside, "overlap": overlap,
            "r3_prs": prs, "other_commits": others,
            "r3_gates_passed": bool(prs) and all(p["gate"] == "SUCCESS" for p in prs), "outcome": outcome,
            "exit": {"ok": 0, "outside": 1, "overlap": 3}[outcome], "checked_at": now()}


def cmd_ac22(ctx: Ctx) -> int:
    state, ev = require_prereg(ctx, "release-gate")
    record_run(ctx, ev, state, "release-gate", {"step": "ac22"})
    rec = ac22_check(ctx)
    ev.data.setdefault("release_gate", {})["ac22"] = rec
    ev.save()
    print(json.dumps({k: rec[k] for k in ("O", "R", "diff", "diff_minus_O", "outside", "overlap", "outcome")}))
    if rec["outcome"] == "overlap":
        raise Stop(f"ac22: O and the round-3 PR files share {rec['overlap']}; a gate-keeper ruling is needed")
    return rec["exit"]


# --- CLI ---------------------------------------------------------------------------------------------------
PLANNED: dict[str, str] = {}


def not_implemented(cmd: str) -> int:
    print(f"not implemented: {cmd} (plan {PLANNED.get(cmd, '?')})", file=sys.stderr)
    return 1


CHILD_OPS = ("_reembed", "_embedpass", "_worker", "_plancheck", "_exact", "_probe")
DRIVER_LOCK = "r3-driver"
DRIVER_CMDS = ("preregister", "integrity", "embed-rate", "build", "exact", "calibrate", "latency", "embed-probe",
               "cost", "bar", "paid", "leak", "report", "release-gate")
DRIVER_RE = re.compile(r"scripts[./]r3_ab(\.py)?\s+(" + "|".join(map(re.escape, DRIVER_CMDS + CHILD_OPS))
                       + r")(\s|$)")


def refuse_embedding_env(ctx: Ctx) -> None:
    if ctx.env.get(EMBEDDING_ENV):
        raise Refused(f"embedding_model_env: {EMBEDDING_ENV} is set; unset it (arm children run without it)")


@contextlib.contextmanager
def driver_guard(ctx: Ctx, cmd: str):
    """Refuse (`driver_running`) while another driver runs (`pgrep`) or a live process holds `r3-driver`."""
    others = other_drivers(ctx.ps(), ctx.pid)
    if others:
        raise Refused(f"driver_running: {len(others)} other scripts.r3_ab process(es): {others[0][:120]}")
    lock = loadgate.Lock(DRIVER_LOCK, ctx.lock_dir, ctx.kill, ctx.clocks.wall)
    if not lock.acquire(f"r3_ab {cmd}"):
        owner = loadgate.read_owner(lock.path) or {}
        raise Refused(f"driver_running: {DRIVER_LOCK} is held by pid {owner.get('pid')} ({owner.get('id')}, since "
                      f"{owner.get('started_at')})")
    try:
        yield
    finally:
        lock.release()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m scripts.r3_ab", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suite", help="run pytest under the r3-pytest lock, secret check and login probe")
    s.add_argument("--worktree", default=None)
    s.add_argument("--offline-models", action="store_true")
    s.add_argument("--record", default=None)
    s.add_argument("pytest_args", nargs=argparse.REMAINDER)
    p = sub.add_parser("preregister")
    for name in ("--azure-region", "--azure-checked-on", "--azure-source", "--aws-region", "--aws-checked-on",
                 "--aws-source"):
        p.add_argument(name, default=None)
    p.add_argument("--azure-usd-per-hour", type=float, default=None)
    sub.add_parser("verify")
    sub.add_parser("integrity")
    sub.add_parser("embed-rate")
    b = sub.add_parser("build")
    b.add_argument("arm", choices=("a", "b"))
    b.add_argument("scale", choices=("1x", "10x"))
    b.add_argument("n", type=int, choices=(1, 2, 3))
    e = sub.add_parser("exact")
    e.add_argument("arm", choices=("a", "b"))
    e.add_argument("scale", choices=("1x", "10x"))
    sub.add_parser("calibrate")
    la = sub.add_parser("latency")
    la.add_argument("scale", choices=("1x", "10x"))
    la.add_argument("n", type=int, choices=(1, 2, 3))
    sub.add_parser("embed-probe")
    sub.add_parser("cost")
    ba = sub.add_parser("bar")
    ba.add_argument("--check", action="store_true")
    pa = sub.add_parser("paid")
    pa.add_argument("arm", nargs="?", choices=("a", "b"))
    pa.add_argument("n", nargs="?", type=int, choices=(1, 2, 3))
    sub.add_parser("leak")
    r = sub.add_parser("report")
    rx = r.add_mutually_exclusive_group()
    rx.add_argument("--handoff", default=None)
    rx.add_argument("--check-handoff", default=None)
    rg = sub.add_parser("release-gate")
    rg.add_argument("args", nargs=argparse.REMAINDER)
    for op in CHILD_OPS:
        c = sub.add_parser(op)
        c.add_argument("--arm", default=None)
        c.add_argument("--database", default=None)
        c.add_argument("--scale", default=None)
        c.add_argument("--texts", default=None)
        c.add_argument("--out", default=None)
    return ap


def child_arm(args: argparse.Namespace) -> str:
    if args.arm not in ARMS:
        raise Refused(f"bad_name: {args.cmd} --arm {args.arm!r}")
    return args.arm


def child_db(args: argparse.Namespace) -> tuple[str, str, str]:
    """(arm, database, scale) of a child op that opens a build: only `raas_r3_<arm>_<scale>_<n>` itself."""
    arm = child_arm(args)
    m = NAME_RE.match(args.database or "")
    if not m or m.group(1) != arm or m.group(2) != args.scale:
        raise Refused(f"bad_name: {args.cmd} --database {args.database!r} is not arm {arm}'s {args.scale} build")
    return arm, args.database, args.scale


COMMANDS: dict[str, Callable[[Ctx, argparse.Namespace], int]] = {
    "preregister": cmd_preregister,
    "verify": cmd_verify,
    "integrity": cmd_integrity,
    "embed-rate": cmd_embed_rate,
    "build": lambda ctx, args: cmd_build(ctx, args.arm, args.scale, args.n),
    "exact": lambda ctx, args: cmd_exact(ctx, args.arm, args.scale),
    "calibrate": cmd_calibrate,
    "latency": lambda ctx, args: cmd_latency(ctx, args.scale, args.n),
    "embed-probe": cmd_embed_probe,
    "cost": cmd_cost,
    "bar": cmd_bar,
    "paid": lambda ctx, args: cmd_paid(ctx, args.arm, args.n),
    "leak": cmd_leak,
    "report": cmd_report,
    "release-gate": cmd_release_gate,
    "_reembed": lambda ctx, args: child_reembed(child_arm(args), args.texts, args.out),
    "_embedpass": lambda ctx, args: child_embedpass(child_arm(args), args.texts),
    "_worker": lambda ctx, args: child_worker(*child_db(args)),
    "_plancheck": lambda ctx, args: child_plancheck(*child_db(args), args.out),
    "_exact": lambda ctx, args: child_exact(*child_db(args), args.out),
    "_probe": lambda ctx, args: child_probe(child_arm(args), args.texts),
}


def dispatch(ctx: Ctx, args: argparse.Namespace) -> int:
    def run() -> int:
        return COMMANDS[args.cmd](ctx, args) if args.cmd in COMMANDS else not_implemented(args.cmd)

    if args.cmd in CHILD_OPS:
        return run()
    refuse_embedding_env(ctx)
    if args.cmd == "suite":
        extra = list(args.pytest_args or [])
        if extra and extra[0] == "--":
            extra = extra[1:]
        return cmd_suite(ctx, args.worktree, args.record, extra, args.offline_models)
    if args.cmd not in DRIVER_CMDS:
        return run()
    with driver_guard(ctx, args.cmd):
        return run()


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
