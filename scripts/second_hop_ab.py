"""The pre-registered second-hop A/B (spec §4 A/B; AC-16 to AC-21, AC-25), one subcommand per step.

    python -m scripts.second_hop_ab coord [--check] --step NAME -- CMD...
    python -m scripts.second_hop_ab preregister --commit-a SHA --commit-b SHA [--source DIR]
    python -m scripts.second_hop_ab coord --step build-N -- python -m scripts.second_hop_ab build N
    python -m scripts.second_hop_ab coord --step precheck -- python -m scripts.second_hop_ab precheck
    python -m scripts.second_hop_ab coord --step paid-<arm>-bN -- python -m scripts.second_hop_ab paid --arm ARM --build N
    python -m scripts.second_hop_ab coord --step leak -- python -m scripts.second_hop_ab leak
    python -m scripts.second_hop_ab latency

`coord` runs one heavy step under the cross-lane lock convention: locks are directories under
`<dir of the git common dir>/runs/locks` (`RAAS_LOCK_DIR` overrides), created with `mkdir` and holding
`owner.json` (`pid`, `lane`, `step`, `ts`). It refuses (exit 3) while `q1-window` or `q7-heavy` exists, while
`q2-heavy` is held by a live pid, or while Q1's `attrib_10x` harness runs; a lock whose owner pid is dead is
stale, logged to `events.jsonl` and removed. It takes `q2-heavy`, re-checks, runs the child with `COORD_ENV`
set, and removes `q2-heavy` when the child exits, passing its exit code through.

`preregister` writes the `preregistration` block and its sha256 into the evidence file before any build.
Every later subcommand calls `require_prereg()`: the tag `q2-prereg` must be on `origin`, the local tag must
point at the same commit, and the block committed there must equal the local file's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlsplit

import yaml

from app import config
from app import second_hop as hop
from scripts import heldout_bridges as hb

LOCK_DIR_ENV = "RAAS_LOCK_DIR"
COORD_ENV = "RAAS_Q2_COORD_STEP"
LANE = "q2"
Q2_LOCK, Q1_LOCK, Q7_LOCK = "q2-heavy", "q1-window", "q7-heavy"
FOREIGN_LOCKS = (Q1_LOCK, Q7_LOCK)
ATTRIB_RE = re.compile(r"scripts[./]attrib_10x")
OWNER = "owner.json"
EVENTS = "events.jsonl"
REFUSED = 3

EVIDENCE_REL = "docs/evidence/second-hop-ab.json"
EVIDENCE = config.ROOT / EVIDENCE_REL
PREREG_TAG = "q2-prereg"
DATABASE = "raas_q2ab"
N_BUILDS = 3
ARM_ORDER = {1: ["control", "treatment"], 2: ["treatment", "control"], 3: ["control", "treatment"]}
FLAG_LINE_RE = re.compile(r"^\s*enabled:\s*(true|false)\b")

BAR = {
    "must_hold": {
        "leak_full": {"leaks": 0, "filter_mismatches": 0, "recheck_failures": 0, "flag": "on"},
        "retrieval_leak_rate": {"value": 0, "arms": ["off", "on"], "builds": "all 3"},
        "permission_denied_refused": {"value": 8, "runs": "every counted run"},
        "counted_runs": {"complete": True, "judge_errors": 0},
    },
    "must_not_drop": {
        "changed_input_unfaithful": "sum over the 3 builds of unfaithful rows on changed-input question-builds: "
                                    "T <= C, zero tolerance",
        "normal_recall_lost_per_build": {"value": 0, "measured_by": "eval.retrieval on the merged top_k, off vs on"},
        "reported_not_gated": ["changed_input_rows per build", "all-rows unfaithful sums per arm",
                               "per-run judge_faithful"],
    },
    "improvement": {
        "judge_correct_count_delta_gt": 6,
        "refusal_correct_count_delta_gt": 9,
        "reason": "more than the baseline run-to-run spread: judge_correct 0.022223 (2 questions per run), "
                  "refusal_accuracy 0.033333 (3 per run), over 3 runs",
    },
    "precheck": {
        "build": 1,
        "leak_rate": 0,
        "fully_recalled_on_minus_off_min": 3,
        "normal_tier_recall_lost": 0,
        "gate_retrieval_rules": "the three input: retrieval regression rules of eval/gate.yaml, off as base, on as "
                                "candidate, one_question tolerance",
        "on_fail": "result fail, failed_at precheck, no paid run",
    },
    "repeat_rule": "a run with complete false or judge_errors > 0 is repeated once on the same build (both kept); "
                   "a second such run fails the bar",
    "result": "pass iff every must_hold, must_not_drop and improvement check is true",
    "asymmetry": "no drop is allowed (strict), while improvement must exceed the baseline's run-to-run spread",
}
MAX_DF_PRINCIPLE = (
    "max_df equals retrieval.candidates, the number of chunks one ranker returns: a term matching more of the "
    "asker's chunks than that cannot single out a document within one ranker's candidate pool, so it adds no lead. "
    "Fixed before any precheck, not tuned on outcomes."
)
LATENCY_ALLOWANCE = {"load_1m_start_max": 3.0, "load_5m_start_max": 4.0, "allowance": 1.5, "window_1m_max": 4.5,
                     "source": "_followup-brief.md:66-72 (single-client query window)"}
SPEND = {
    "planned_usd": {"ab": 4.14, "pr_gate": 0.69, "total": 4.83},
    "worst_case_usd": {"ab_with_every_repeat": 8.28, "pr_gate_with_one_infra_rerun": 1.38, "total": 9.66},
}
TUNING_NOTE = (
    "The extractor rules were drafted after reading the shown chunks of the 90 eval questions, which are also the "
    "test set. The rare-term filter keeps rare filler person names, so the second query is not filler-free."
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def block_sha256(block: dict) -> str:
    return hashlib.sha256(canonical(block)).hexdigest()


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


# --- locks and coord ------------------------------------------------------------------------------------------
def lock_dir(repo: Path | None = None) -> Path:
    override = os.environ.get(LOCK_DIR_ENV)
    if override:
        return Path(override)
    common = _git(repo or config.ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    return Path(common).parent / "runs" / "locks"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_owner(lock: Path) -> dict | None:
    try:
        return json.loads((lock / OWNER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _event(root: Path, row: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def clear_if_stale(root: Path, name: str) -> bool:
    """Remove lock `name` if its owner pid is dead (logged to events.jsonl); True when it was removed.

    A lock without a readable `owner.json` is treated as held: its owner may be between `mkdir` and the write."""
    lock = root / name
    owner = read_owner(lock) if lock.is_dir() else None
    if owner is None or "pid" not in owner or pid_alive(owner["pid"]):
        return False
    _event(root, {"event": "stale_lock_removed", "lock": name, "owner": owner, "ts": now(), "pid": os.getpid()})
    shutil.rmtree(lock, ignore_errors=True)
    return True


def held(root: Path, name: str) -> bool:
    clear_if_stale(root, name)
    return (root / name).exists()


def process_lines() -> list[str]:
    out = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True).stdout
    me = os.getpid()
    lines = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit() and int(pid) != me:
            lines.append(cmd)
    return lines


def attrib_running(lines: Iterable[str]) -> bool:
    return any(ATTRIB_RE.search(line) for line in lines)


def foreign_blockers(root: Path, procs: Callable[[], list[str]] | None = None) -> list[str]:
    """Other lanes' heavy work in progress: their locks (after the stale rule) and Q1's harness process."""
    found = [name for name in FOREIGN_LOCKS if held(root, name)]
    if attrib_running((procs or process_lines)()):
        found.append("attrib_10x")
    return found


def acquire(root: Path, step: str) -> bool:
    """Create `q2-heavy` atomically; False if it already exists."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / Q2_LOCK
    try:
        lock.mkdir()
    except FileExistsError:
        return False
    (lock / OWNER).write_text(json.dumps({"pid": os.getpid(), "lane": LANE, "step": step, "ts": now()}),
                              encoding="utf-8")
    return True


def release(root: Path) -> None:
    lock = root / Q2_LOCK
    owner = read_owner(lock)
    if owner is None or owner.get("pid") == os.getpid():
        shutil.rmtree(lock, ignore_errors=True)


def try_lock(root: Path, step: str, procs: Callable[[], list[str]] | None = None,
             after_acquire: Callable[[], None] | None = None) -> list[str]:
    """Take `q2-heavy` for `step` unless something blocks it; [] on success, else the blockers (lock not held)."""
    blockers = foreign_blockers(root, procs)
    if held(root, Q2_LOCK):
        blockers.append(Q2_LOCK)
    if blockers:
        return blockers
    if not acquire(root, step):
        return [Q2_LOCK]
    if after_acquire:
        after_acquire()
    again = foreign_blockers(root, procs)
    if again:
        release(root)
    return again


def coord(step: str, cmd: list[str], *, check: bool = False, root: Path | None = None,
          procs: Callable[[], list[str]] | None = None, after_acquire: Callable[[], None] | None = None) -> int:
    root = root or lock_dir()
    if check:
        blockers = foreign_blockers(root, procs) + ([Q2_LOCK] if held(root, Q2_LOCK) else [])
        if blockers:
            print(f"coord: blocked by {', '.join(blockers)}", file=sys.stderr)
            return REFUSED
        return 0
    if not cmd:
        print("coord: no command after --", file=sys.stderr)
        return 2
    blockers = try_lock(root, step, procs, after_acquire)
    if blockers:
        print(f"coord: refusing {step}: blocked by {', '.join(blockers)}", file=sys.stderr)
        return REFUSED
    try:
        return subprocess.run(cmd, env={**os.environ, COORD_ENV: step}).returncode
    finally:
        release(root)


def require_coord() -> str | None:
    """None inside `coord`'s child, else the refusal message."""
    return None if os.environ.get(COORD_ENV) else "must run as a child of `scripts.second_hop_ab coord`"


# --- pre-registration -----------------------------------------------------------------------------------------
def flag_diff(repo: Path, a: str, b: str) -> str | None:
    """None when `git diff A B` is exactly the one `enabled:` line of config/deployment.yaml, else the reason."""
    numstat = [line.split("\t") for line in _git(repo, "diff", "--numstat", a, b).stdout.splitlines() if line]
    if numstat != [["1", "1", "config/deployment.yaml"]]:
        return f"git diff --numstat {a} {b} is not one changed line of config/deployment.yaml: {numstat}"
    diff = _git(repo, "diff", "-U0", a, b, "--", "config/deployment.yaml").stdout.splitlines()
    minus = [line[1:] for line in diff if line.startswith("-") and not line.startswith("---")]
    plus = [line[1:] for line in diff if line.startswith("+") and not line.startswith("+++")]
    ok = (len(minus) == len(plus) == 1 and FLAG_LINE_RE.match(minus[0]) and FLAG_LINE_RE.match(plus[0])
          and "false" in minus[0].split("#")[0] and "true" in plus[0].split("#")[0])
    return None if ok else f"the changed line is not the second_hop enabled flag: {minus} -> {plus}"


def second_hop_settings_at(repo: Path, sha: str) -> dict:
    data = yaml.safe_load(_git(repo, "show", f"{sha}:config/deployment.yaml").stdout)
    return dict(data["retrieval"]["second_hop"])


def all_staff_asker(seed: int = 7) -> str:
    """The first user (sorted) whose groups are exactly their department group and `grp-all-staff`."""
    from corpus.directory import build_directory, principals

    directory = build_directory(seed)
    for user in sorted(directory["users"], key=lambda u: u["id"]):
        groups = principals(directory, user["id"]) - {user["id"]}
        if groups == {f"grp-{user['dept']}", "grp-all-staff"}:
            return user["id"]
    raise RuntimeError("no user reaches only grp-all-staff through a department")


def heldout_block() -> dict:
    return {"module": "scripts/heldout_bridges.py", "seed": hb.SEED, "n_pairs": hb.N_PAIRS,
            "entity_pool": list(hb.ENTITY_POOL), "intermediate_pool": list(hb.INTERMEDIATE_POOL),
            "templates": dict(hb.TEMPLATES), "question_template": hb.QUESTION_TEMPLATE,
            "source_sha256": hb.source_sha256()}


def preregistration(commit_a: str, commit_b: str, *, repo: Path, corpus_fp: str) -> dict:
    cfg = second_hop_settings_at(repo, commit_a)
    return {
        "bar": BAR,
        "stopwords": hop.STOPWORDS_TEXT,
        "max_terms": int(cfg["max_terms"]),
        "max_df": int(cfg["max_df"]),
        "max_df_principle": MAX_DF_PRINCIPLE,
        "slots": int(cfg["slots"]),
        "commit_a": commit_a,
        "commit_b": commit_b,
        "database": DATABASE,
        "order": {"builds": N_BUILDS, "arms_per_build": {str(n): arms for n, arms in ARM_ORDER.items()},
                  "build_steps": ["scripts.fresh_db", "scripts.embedding_cache import", "indexer.run",
                                  "eval.failure_breakdown ranks", "eval.retrieval --second-hop off",
                                  "eval.retrieval --second-hop on"],
                  "then": ["precheck (build 1)", "paid runs per build", "leak (build 1, worktree B)", "latency",
                           "report"]},
        "heldout_generator": heldout_block(),
        "all_staff_asker": all_staff_asker(),
        "latency_allowance": LATENCY_ALLOWANCE,
        "spend": SPEND,
        "tuning_note": TUNING_NOTE,
        "corpus_fingerprint": corpus_fp,
    }


def read_evidence(path: Path | None = None) -> dict:
    path = Path(path or EVIDENCE)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_evidence(data: dict, path: Path | None = None) -> Path:
    path = Path(path or EVIDENCE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def preregister(commit_a: str, commit_b: str, *, repo: Path | None = None, source_dir: str | Path | None = None,
                out: Path | None = None) -> int:
    from eval.common import require_source
    from eval.fingerprint import corpus_fingerprint

    repo = Path(repo or config.ROOT)
    a = _git(repo, "rev-parse", "--verify", f"{commit_a}^{{commit}}").stdout.strip()
    b = _git(repo, "rev-parse", "--verify", f"{commit_b}^{{commit}}").stdout.strip()
    reason = flag_diff(repo, a, b)
    if reason:
        print(f"preregister: {reason}", file=sys.stderr)
        return 2
    source = require_source(source_dir)
    block = preregistration(a, b, repo=repo, corpus_fp=corpus_fingerprint(source))
    path = write_evidence({"preregistration": block, "preregistration_sha256": block_sha256(block)}, out)
    print(json.dumps({"path": str(path), "preregistration_sha256": block_sha256(block)}))
    return 0


@dataclass
class PreregState:
    tag_sha: str | None            # the commit q2-prereg points to on origin
    block_sha256: str | None       # sha256 of the block in `git show q2-prereg:<evidence>`
    error: str | None = None


def _remote_tag_commit(repo: Path) -> str | None:
    res = _git(repo, "ls-remote", "--tags", "origin", f"refs/tags/{PREREG_TAG}", f"refs/tags/{PREREG_TAG}^{{}}",
               check=False)
    refs = dict(reversed(line.split("\t", 1)) for line in res.stdout.splitlines() if "\t" in line)
    return refs.get(f"refs/tags/{PREREG_TAG}^{{}}") or refs.get(f"refs/tags/{PREREG_TAG}")


def prereg_state(repo: Path | None = None, evidence: Path | None = None) -> PreregState:
    """The tag on origin and its committed block, checked against the local tag and the local evidence file."""
    repo = Path(repo or config.ROOT)
    remote = _remote_tag_commit(repo)
    if not remote:
        return PreregState(None, None, f"tag {PREREG_TAG} is not on origin")
    local = _git(repo, "rev-parse", "--verify", "-q", f"{PREREG_TAG}^{{commit}}", check=False).stdout.strip()
    if local != remote:
        return PreregState(remote, None, f"local {PREREG_TAG} ({local or 'missing'}) differs from origin's ({remote})")
    shown = _git(repo, "show", f"{remote}:{EVIDENCE_REL}", check=False)
    try:
        committed = json.loads(shown.stdout)["preregistration"]
    except (ValueError, KeyError, TypeError):
        return PreregState(remote, None, f"{EVIDENCE_REL} at {PREREG_TAG} has no preregistration block")
    tagged = block_sha256(committed)
    data = read_evidence(evidence)
    if "preregistration" not in data:
        return PreregState(remote, tagged, "the local evidence file has no preregistration block")
    local_sha = block_sha256(data["preregistration"])
    if local_sha != tagged or data.get("preregistration_sha256") != tagged:
        return PreregState(remote, tagged, "the local preregistration block differs from the one tagged q2-prereg")
    return PreregState(remote, tagged)


def require_prereg(repo: Path | None = None, evidence: Path | None = None) -> PreregState:
    state = prereg_state(repo, evidence)
    if state.error:
        raise SystemExit(f"refusing: {state.error}")
    return state


class Refused(Exception):
    """A subcommand's precondition failed; `main` prints it and exits 2."""


def _gate(evidence: Path | None, *, in_coord: bool) -> tuple[PreregState, dict]:
    if in_coord:
        reason = require_coord()
        if reason:
            raise Refused(reason)
    state = prereg_state(evidence=evidence)
    if state.error:
        raise Refused(state.error)
    return state, read_evidence(evidence)


# --- build N --------------------------------------------------------------------------------------------------
RUNS_DIR_REL = "runs/q2ab"
WORK_ROOT = config.ROOT
WT_PARENT = config.ROOT.parent


def wt_rel(path: str | Path) -> str:
    """`path` relative to the directory holding the Q2 worktrees, so evidence carries no home prefix."""
    p = Path(path)
    for base in (WT_PARENT, WT_PARENT.resolve()):
        if p.is_absolute() and p.is_relative_to(base):
            return p.relative_to(base).as_posix()
    return str(path)


def wt_abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else WT_PARENT / p


def relativize(obj):
    """Every string in `obj` that is an absolute path under WT_PARENT, made relative to it."""
    if isinstance(obj, dict):
        return {k: relativize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [relativize(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("/"):
        return wt_rel(obj)
    return obj


def database_name(url: str | None) -> str:
    return urlsplit(url).path.lstrip("/") if url else ""


def ranks_rel(n: int) -> str:
    return f"{RUNS_DIR_REL}/ranks-b{n}.json"


def retrieval_rel(n: int, flag: str) -> str:
    return f"{RUNS_DIR_REL}/retrieval-b{n}-{flag}.json"


def counted_runs(data: dict, build: int | None = None) -> list[dict]:
    return [r for r in data.get("runs") or [] if r.get("counted") and (build is None or r["build"] == build)]


def build_steps(n: int, source: str) -> list[list[str]]:
    py = sys.executable
    return [
        [py, "-m", "scripts.fresh_db"],
        [py, "-m", "scripts.embedding_cache", "import"],
        [py, "-m", "indexer.run", "--source", source],
        [py, "-m", "eval.failure_breakdown", "ranks", "--database", DATABASE, "--source", source,
         "--out", str(WORK_ROOT / ranks_rel(n))],
        [py, "-m", "eval.retrieval", "--second-hop", "off", "--database", DATABASE, "--source", source,
         "--out", str(WORK_ROOT / retrieval_rel(n, "off"))],
        [py, "-m", "eval.retrieval", "--second-hop", "on", "--database", DATABASE, "--source", source,
         "--out", str(WORK_ROOT / retrieval_rel(n, "on"))],
    ]


def build_order_error(data: dict, n: int) -> str | None:
    builds = data.get("builds") or []
    if n not in range(1, N_BUILDS + 1):
        return f"build must be 1..{N_BUILDS}"
    if any(r["build"] == n for r in data.get("runs") or []):
        return f"build {n} already has paid records"
    if n not in (len(builds), len(builds) + 1):
        return f"build {n} is out of order: {len(builds)} build(s) recorded"
    if n > 1:
        if not (data.get("precheck") or {}).get("passed"):
            return "the precheck has not passed"
        done = {r["arm"] for r in counted_runs(data, n - 1)}
        if done != {"control", "treatment"}:
            return f"build {n - 1} lacks a counted control and treatment run"
    if data.get("result") == "fail":
        return "the A/B has already failed"
    return None


def retrieval_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    o = data["metrics"]["overall"]
    return {"path": str(path.relative_to(WORK_ROOT)) if path.is_relative_to(WORK_ROOT) else str(path),
            "second_hop": data.get("second_hop"), "leak_rate": o["leak_rate"], "fully_recalled": o["fully_recalled"],
            "recall_at_k": o["recall_at_k"], "mrr": o["mrr"], "vector_generic_plans": data.get("vector_generic_plans")}


def _run(cmd: list[str], env: dict) -> int:
    return subprocess.run(cmd, env=env, cwd=config.ROOT).returncode


def _chunk_count(url: str) -> int:
    from app import db

    with db.connect(url) as conn:
        return int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])


def build(n: int, *, evidence: Path | None = None, runner: Callable[[list[str], dict], int] | None = None,
          chunk_count: Callable[[str], int] | None = None) -> int:
    url = os.environ.get("DATABASE_URL")
    if database_name(url) != DATABASE:
        raise Refused(f"DATABASE_URL must name {DATABASE} (fresh_db drops what it names), got "
                      f"{database_name(url) or 'nothing'!r}")
    state, data = _gate(evidence, in_coord=True)
    reason = build_order_error(data, n)
    if reason:
        raise Refused(reason)
    from eval.common import require_source

    source = str(require_source(None))
    env = {**os.environ, "DATABASE_URL": url, "RAAS_SOURCE_DIR": source}
    for cmd in build_steps(n, source):
        code = (runner or _run)(cmd, env)
        if code != 0:
            print(f"build {n}: {' '.join(cmd[1:4])} exited {code}", file=sys.stderr)
            return code
    record = {
        "n": n, "built_at": now(), "prereg_sha": state.tag_sha, "prereg_block_sha256": state.block_sha256,
        "chunks": (chunk_count or _chunk_count)(url), "ranks_path": ranks_rel(n),
        "retrieval": {flag: retrieval_summary(WORK_ROOT / retrieval_rel(n, flag)) for flag in ("off", "on")},
        "changed_input_rows": [],
    }
    data = read_evidence(evidence)
    data["builds"] = [b for b in data.get("builds") or [] if b["n"] != n] + [record]
    write_evidence(data, evidence)
    print(json.dumps({"build": n, "chunks": record["chunks"]}))
    return 0


# --- precheck -------------------------------------------------------------------------------------------------
EPS = 1e-9


def gate_retrieval_rules(off: dict, on: dict, gate_yaml: Path | None = None) -> list[dict]:
    """The `input: retrieval` regression rules of eval/gate.yaml, flag off as base and flag on as candidate."""
    from eval import gate

    rules = yaml.safe_load((gate_yaml or config.ROOT / "eval" / "gate.yaml").read_text(encoding="utf-8"))
    out = []
    for r in rules.get("regression") or []:
        if r.get("input") != "retrieval":
            continue
        base, cand, n = gate.get_path(off, r["path"]), gate.get_path(on, r["path"]), gate.get_path(on, r["n_path"])
        tol = gate._tolerance("one_question", n, None)
        ok = None not in (base, cand, tol) and (
            float(cand) >= float(base) - tol - EPS if r["direction"] == "drop" else float(cand) <= float(base) + tol + EPS)
        out.append({"name": r["name"], "path": r["path"], "base_off": base, "candidate_on": cand, "n": n,
                    "tolerance": tol, "pass": bool(ok)})
    return out


def normal_recall_lost(off: dict, on: dict) -> list[str]:
    """Normal-tier questions fully recalled with the flag off that are not with it on."""
    on_rows = {r["question_id"]: r for r in on["questions"]}
    return sorted(r["question_id"] for r in off["questions"]
                  if r.get("tier") == "normal" and r["fully_recalled"] and not on_rows[r["question_id"]]["fully_recalled"])


def precheck_checks(off: dict, on: dict, gate_yaml: Path | None = None) -> dict:
    o_off, o_on = off["metrics"]["overall"], on["metrics"]["overall"]
    lost = normal_recall_lost(off, on)
    rules = gate_retrieval_rules(off, on, gate_yaml)
    gain = o_on["fully_recalled"] - o_off["fully_recalled"]
    checks = {
        "leak_rate_zero": {"off": o_off["leak_rate"], "on": o_on["leak_rate"],
                           "pass": o_off["leak_rate"] == 0 and o_on["leak_rate"] == 0},
        "fully_recalled_gain": {"off": o_off["fully_recalled"], "on": o_on["fully_recalled"], "gain": gain,
                                "min": BAR["precheck"]["fully_recalled_on_minus_off_min"],
                                "pass": gain >= BAR["precheck"]["fully_recalled_on_minus_off_min"]},
        "normal_recall_lost": {"questions": lost, "pass": not lost},
        "gate_retrieval_rules": {"failed": [r["name"] for r in rules if not r["pass"]],
                                 "pass": bool(rules) and all(r["pass"] for r in rules)},
    }
    failed = [name for name, c in checks.items() if not c["pass"]]
    return {"checks": checks, "gate_retrieval_rules": rules, "passed": not failed, "failed_checks": failed}


def _names_intermediate(term: str, intermediate: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(intermediate.casefold())}(?![\w-])", term.casefold()) is not None


def _filter_and_cap(conn, asker: str, terms: list[str], extra: list[str], *, max_df: int, max_terms: int,
                    df: Callable) -> tuple[list[str], dict]:
    counts = df(conn, asker, list(dict.fromkeys([*terms, *extra])), max_df=max_df, exclude_superseded=True) \
        if terms or extra else {}
    return [t for t in terms if counts[t] <= max_df][:max_terms], counts


def heldout_metrics(records: list[dict], conn, asker: str, *, max_df: int, max_terms: int,
                    df: Callable | None = None) -> dict:
    """The held-out extractor check over generated docs and their controls (spec §4, AC-25)."""
    from indexer.chunking import chunk_document

    df = df or hop.count_df
    pairs, controls_fired = [], 0
    for r in records:
        doc_terms = hop.extract(r["question"], [{"text": c} for c in chunk_document(r["doc_text"])])
        kept, counts = _filter_and_cap(conn, asker, doc_terms, [r["intermediate"]], max_df=max_df,
                                       max_terms=max_terms, df=df)
        ctrl_terms = hop.extract(r["question"], [{"text": c} for c in chunk_document(r["control_text"])])
        ctrl_kept, _ = _filter_and_cap(conn, asker, ctrl_terms, [], max_df=max_df, max_terms=max_terms, df=df)
        controls_fired += bool(ctrl_kept)
        pairs.append({
            "pair_id": r["pair_id"], "template_id": r["template_id"],
            "intermediate_extracted": any(_names_intermediate(t, r["intermediate"]) for t in doc_terms),
            "intermediate_kept": any(_names_intermediate(t, r["intermediate"]) for t in kept),
            "n_terms": len(doc_terms), "n_kept": len(kept),
            "surviving_non_intermediate": sum(not _names_intermediate(t, r["intermediate"]) for t in kept),
            "intermediate_df": counts.get(r["intermediate"]),
            "control_n_kept": len(ctrl_kept),
        })
    n = len(pairs)
    df_max = max((p["intermediate_df"] or 0 for p in pairs), default=0)
    if df_max == 0:
        note = (f"Held-out intermediates have df 0 (max {df_max}) among the all-staff asker's chunks on build 1, so "
                "the max_df filter removes none of them; the kept-after-filter rate measures only loss to the "
                "max_terms cap")
    else:
        note = (f"Held-out intermediates reach df {df_max} among the all-staff asker's chunks on build 1, which is "
                f"{'<=' if df_max <= max_df else '>'} max_df {max_df}; the kept-after-filter rate measures loss to "
                f"the filter{' (none)' if df_max <= max_df else ''} and to the max_terms cap")
    return {
        "n_pairs": n,
        "intermediate_extracted_rate": sum(p["intermediate_extracted"] for p in pairs) / n if n else None,
        "intermediate_kept_rate": sum(p["intermediate_kept"] for p in pairs) / n if n else None,
        "mean_surviving_non_intermediate": sum(p["surviving_non_intermediate"] for p in pairs) / n if n else None,
        "control_fire_rate": controls_fired / n if n else None,
        "intermediate_df_max": df_max,
        "note": note,
        "per_template": {t: {"n": sum(p["template_id"] == t for p in pairs),
                             "extracted": sum(p["intermediate_extracted"] for p in pairs if p["template_id"] == t)}
                         for t in sorted({p["template_id"] for p in pairs})},
        "pairs": pairs,
    }


def bridge_intermediates() -> dict[str, str]:
    """question id -> the planted intermediate of each bridge question."""
    from corpus import plants

    bridges = [q for q in plants.QUESTIONS if q.bridge_entity]
    return {q.qid: inter for q, inter in zip(bridges, plants.INTERMEDIATES)}


def eval_set_extraction(questions: list[dict], conn, source: str, *, max_df: int, max_terms: int,
                        search: Callable | None = None, df: Callable | None = None) -> dict:
    """For the bridge questions: is the intermediate extracted from the first hop's top doc, and kept?"""
    from app import retrieval

    search = search or retrieval._search_checked
    df = df or hop.count_df
    inter = bridge_intermediates()
    rows = []
    for q in questions:
        if q.get("hard_kind") != "bridge":
            continue
        kept_hits, _ = search(q["asker"], q["question"], conn=conn, source_dir=source)
        top = kept_hits[0].doc_id if kept_hits else None
        terms = hop.extract(q["question"], [h for h in kept_hits if h.doc_id == top])
        kept, _ = _filter_and_cap(conn, q["asker"], terms, [], max_df=max_df, max_terms=max_terms, df=df)
        rows.append({"question_id": q["id"], "intermediate": inter.get(q["id"]), "top_doc": top,
                     "extracted": any(_names_intermediate(t, inter.get(q["id"], "\0")) for t in terms),
                     "kept": any(_names_intermediate(t, inter.get(q["id"], "\0")) for t in kept),
                     "n_terms": len(terms), "n_kept": len(kept)})
    n = len(rows)
    return {"n": n, "extracted_rate": sum(r["extracted"] for r in rows) / n if n else None,
            "kept_rate": sum(r["kept"] for r in rows) / n if n else None, "questions": rows}


def precheck(*, evidence: Path | None = None, conn=None, source: str | None = None,
             questions: list[dict] | None = None) -> int:
    state, data = _gate(evidence, in_coord=True)
    builds = {b["n"]: b for b in data.get("builds") or []}
    if 1 not in builds or len(builds) != 1:
        raise Refused("the precheck runs on build 1 only, before any other build")
    if data.get("runs"):
        raise Refused("paid records exist; the precheck comes before any paid run")
    registered = (data["preregistration"].get("heldout_generator") or {}).get("source_sha256")
    if hb.source_sha256() != registered:
        raise Refused(f"scripts/heldout_bridges.py hashes to {hb.source_sha256()}, not the pre-registered "
                      f"{registered or 'missing'}")
    off = json.loads((WORK_ROOT / builds[1]["retrieval"]["off"]["path"]).read_text(encoding="utf-8"))
    on = json.loads((WORK_ROOT / builds[1]["retrieval"]["on"]["path"]).read_text(encoding="utf-8"))
    result = {"prereg_sha": state.tag_sha, "prereg_block_sha256": state.block_sha256, "at": now(),
              **precheck_checks(off, on)}
    block = data["preregistration"]
    from app import db
    from eval.common import load_questions, require_source

    source = source or str(require_source(None))
    own = conn is None
    if own and database_name(config.database_url()) != DATABASE:
        raise Refused(f"DATABASE_URL must name {DATABASE}, the build the precheck measures")
    conn = db.connect() if own else conn
    try:
        result["heldout"] = heldout_metrics(hb.generate(), conn, block["all_staff_asker"], max_df=block["max_df"],
                                            max_terms=block["max_terms"])
        result["eval_set_extraction"] = eval_set_extraction(questions or load_questions(None), conn, source,
                                                            max_df=block["max_df"], max_terms=block["max_terms"])
    finally:
        if own:
            conn.close()
    data = read_evidence(evidence)
    data["precheck"] = result
    if not result["passed"]:
        data["result"], data["failed_at"] = "fail", "precheck"
    write_evidence(data, evidence)
    print(json.dumps({"passed": result["passed"], "failed_checks": result["failed_checks"]}))
    return 0


# --- paid runs ------------------------------------------------------------------------------------------------
WORKTREES = {"control": config.ROOT.parent / "q2-ab-off", "treatment": config.ROOT.parent / "q2-ab-on"}
ARM_COMMIT = {"control": "commit_a", "treatment": "commit_b"}
MAX_USD = 1.5
RUN_METRICS = ("judge_correct", "judge_faithful", "refusal_accuracy", "false_refusal_rate", "string_correct",
               "citation_precision", "citation_recall", "raw_citation_validity", "wrong_version_rate")


def next_run_id(data: dict, arm: str, n: int) -> str:
    """The run id for `arm` on build `n`, or Refused when the §4 order or the repeat rule forbids it."""
    if arm not in ARM_COMMIT:
        raise Refused(f"arm must be one of {sorted(ARM_COMMIT)}")
    if data.get("bar_failed"):
        raise Refused(f"the bar has failed: {data['bar_failed'].get('reason')}")
    if data.get("result") == "fail":
        raise Refused("the A/B has already failed")
    if not (data.get("precheck") or {}).get("passed"):
        raise Refused("the precheck has not passed")
    builds = [b["n"] for b in data.get("builds") or []]
    if not builds or n != max(builds):
        raise Refused(f"build {n} is not the latest build ({max(builds) if builds else 'none'})")
    runs_n = [r for r in data.get("runs") or [] if r["build"] == n]
    counted_arms = {r["arm"] for r in runs_n if r.get("counted")}
    pending = [a for a in ARM_ORDER[n] if a not in counted_arms]
    if not pending:
        raise Refused(f"build {n} already has both counted runs")
    if pending[0] != arm:
        raise Refused(f"build {n} runs {', '.join(ARM_ORDER[n])} in that order; next is {pending[0]}")
    tries = [r for r in runs_n if r["arm"] == arm]
    if len(tries) >= 2:
        raise Refused(f"{arm} on build {n} already has a repeat")
    return f"q2ab-{arm}-b{n}" + ("-r2" if tries else "")


def worktree_head(path: Path) -> str | None:
    res = _git(path, "rev-parse", "HEAD", check=False)
    return res.stdout.strip() if res.returncode == 0 else None


def run_fields(run_dir: Path) -> dict:
    """The §4 run fields from an eval run dir (`summary.json`, `results.jsonl`)."""
    summary_path, results_path = run_dir / "summary.json", run_dir / "results.jsonl"
    if not summary_path.exists():
        return {"usd": None, "complete": False, "judge_errors": None, "permission_denied": None,
                "unfaithful_rows": None, "second_hop_fired": None, "second_hop_terms_dropped_by_df": None,
                "counted": False, **{m: None for m in RUN_METRICS}}
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if results_path.exists() else []
    hops = [r.get("second_hop") or {} for r in rows]
    complete, judge_errors = bool(s.get("complete")), s.get("judge_errors")
    return {
        "usd": s.get("usd"), "complete": complete, "judge_errors": judge_errors,
        "permission_denied": s.get("permission_denied"),
        "unfaithful_rows": sum(1 for r in rows if r.get("judge") and r["judge"].get("faithful") is False),
        "second_hop_fired": sum(1 for h in hops if h.get("fired")),
        "second_hop_terms_dropped_by_df": sum(int(h.get("n_terms") or 0) - int(h.get("n_terms_kept") or 0)
                                              for h in hops),
        "counted": complete and judge_errors == 0,
        **{m: s.get(m) for m in RUN_METRICS},
    }


def paid(arm: str, n: int, *, evidence: Path | None = None,
         runner: Callable[[list[str], dict, Path], int] | None = None) -> int:
    state, data = _gate(evidence, in_coord=True)
    run_id = next_run_id(data, arm, n)
    block = data["preregistration"]
    worktree = Path(WORKTREES[arm])
    head = worktree_head(worktree)
    if head != block[ARM_COMMIT[arm]]:
        raise Refused(f"{worktree} is at {head or 'nothing'}, not {ARM_COMMIT[arm]} {block[ARM_COMMIT[arm]]}")
    url = os.environ.get("DATABASE_URL")
    if database_name(url) != DATABASE:
        raise Refused(f"DATABASE_URL must name {DATABASE}")
    start = {"arm": arm, "build": n, "run_id": run_id, "prereg_sha": state.tag_sha,
             "prereg_block_sha256": state.block_sha256, "started_at": now(), "worktree": wt_rel(worktree),
             "git_sha": head}
    data.setdefault("runs", []).append(start)
    write_evidence(data, evidence)
    cmd = ["uv", "run", "python", "-m", "eval.run", "--model", "real", "--judge", "real", "--max-usd", str(MAX_USD),
           "--run-id", run_id, "--database", DATABASE]
    code = (runner or _run_in)(cmd, {**os.environ, "DATABASE_URL": url}, worktree)
    fields = run_fields(worktree / "runs" / f"eval-{run_id}")
    data = read_evidence(evidence)
    record = next(r for r in data["runs"] if r["run_id"] == run_id)
    record.update(fields, exit_code=code, run_dir=wt_rel(worktree / "runs" / f"eval-{run_id}"))
    if not record["counted"] and run_id.endswith("-r2"):
        data["bar_failed"] = {"reason": f"{run_id} was not complete with 0 judge errors after a repeat",
                              "run_id": run_id, "at": now()}
    write_evidence(data, evidence)
    print(json.dumps({"run_id": run_id, "counted": record["counted"], "usd": record["usd"]}))
    return 0 if record["counted"] else 1


def _run_in(cmd: list[str], env: dict, cwd: Path) -> int:
    return subprocess.run(cmd, env=env, cwd=cwd).returncode


# --- full leak sweep ------------------------------------------------------------------------------------------
def leak(*, evidence: Path | None = None,
         runner: Callable[[list[str], dict, Path], subprocess.CompletedProcess] | None = None) -> int:
    _, data = _gate(evidence, in_coord=True)
    if [b["n"] for b in data.get("builds") or []] != [1]:
        raise Refused("the full sweep runs on build 1, before build 2 replaces it")
    if {r["arm"] for r in counted_runs(data, 1)} != {"control", "treatment"}:
        raise Refused("build 1 lacks a counted control and treatment run")
    url = os.environ.get("DATABASE_URL")
    if database_name(url) != DATABASE:
        raise Refused(f"DATABASE_URL must name {DATABASE}")
    worktree = Path(WORKTREES["treatment"])
    out_dir = WORK_ROOT / RUNS_DIR_REL
    cmd = ["uv", "run", "python", "-m", "eval.leak_sweep", "--full", "--out", str(out_dir)]
    res = (runner or _capture_in)(cmd, {**os.environ, "DATABASE_URL": url}, worktree)
    lines = [line for line in (res.stdout or "").splitlines() if line.strip().startswith("{")]
    summary = json.loads(lines[-1]) if lines else {}
    data = read_evidence(evidence)
    data["leak_full"] = {"leaks": summary.get("leaks"), "filter_mismatches": summary.get("filter_mismatches"),
                         "recheck_failures": summary.get("recheck_failures"), "seconds": summary.get("seconds"),
                         "path": wt_rel(summary["path"]) if summary.get("path") else None,
                         "exit_code": res.returncode, "worktree": wt_rel(worktree),
                         "at": now()}
    write_evidence(data, evidence)
    print(json.dumps(data["leak_full"]))
    return 0 if res.returncode == 0 else 1


def _capture_in(cmd: list[str], env: dict, cwd: Path) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
    sys.stderr.write(res.stderr)
    return res


# --- latency --------------------------------------------------------------------------------------------------
LOAD_POLL_S = 30
LOAD_SAMPLE_S = 5
WAIT_MAX_S = 8 * 3600
ATTEMPTS = 5
TIMED_PASSES = 5
CLOCK_DRIFT_MAX_S = 30
LATENCY_RECHECK_REL = "followup/latency-recheck.json"
UNCONFIRMED_10X_P95_MS = 514


def gate_open(load: tuple[float, float, float]) -> bool:
    return load[0] <= LATENCY_ALLOWANCE["load_1m_start_max"] and load[1] <= LATENCY_ALLOWANCE["load_5m_start_max"]


def window_valid(samples_1m: list[float], wall_s: float, mono_s: float) -> bool:
    return bool(samples_1m) and max(samples_1m) <= LATENCY_ALLOWANCE["window_1m_max"] + EPS \
        and abs(wall_s - mono_s) <= CLOCK_DRIFT_MAX_S


def _pct(values: list[float], q: float) -> float | None:
    import numpy as np

    return round(float(np.percentile(values, q)), 2) if values else None


def note_10x(recheck: Path | None) -> str:
    base = None
    if recheck and recheck.exists():
        windows = json.loads(recheck.read_text(encoding="utf-8")).get("windows") or []
        valid = [w for w in windows if w.get("scale") == "10x" and w.get("valid") and w.get("p95_ms") is not None]
        base = valid[-1]["p95_ms"] if valid else None
    head = ("not measured; when it fires the second hop adds one bounded count statement and one more search, "
            "roughly doubling retrieval time, so at 10x expect up to about twice the retrieval p95 of "
            "`runs/followup/latency-recheck.json`")
    if base is None:
        return head + f" (or {UNCONFIRMED_10X_P95_MS} ms, unconfirmed, if that file is absent)"
    return head + f" ({base} ms at 10x, so up to about {round(2 * base, 2)} ms)"


class LoadSampler:
    """Samples `load()` every `every` seconds on a thread, plus once at start and once at stop."""

    def __init__(self, load: Callable[[], tuple[float, float, float]], every: float):
        import threading

        self.load, self.every, self.samples = load, every, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _take(self) -> None:
        self.samples.append(tuple(round(float(x), 2) for x in self.load()))

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            self._take()

    def __enter__(self):
        self._take()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._take()


def run_window(questions: list[dict], conn, source: str, *, search: Callable, timer: Callable[[], float],
               load: Callable, wall: Callable[[], float], mono: Callable[[], float], sample_every: float) -> dict:
    """A warm-up pass, then `TIMED_PASSES` passes, each question searched with the flag off and on in
    alternating order; `count_df` is timed on its own as `df_ms`."""
    times: dict[str, list[float]] = {"off": [], "on": []}
    df_ms: list[float] = []
    fired = timed_on = 0
    real_df = hop.count_df

    def timed_df(*a, **kw):
        t0 = timer()
        try:
            return real_df(*a, **kw)
        finally:
            if recording:
                df_ms.append((timer() - t0) * 1000)

    recording = False
    hop.count_df = timed_df
    w0, m0 = wall(), mono()
    try:
        with LoadSampler(load, sample_every) as sampler:
            for p in range(TIMED_PASSES + 1):
                recording = p > 0
                for i, q in enumerate(questions):
                    order = (False, True) if (i + p) % 2 == 0 else (True, False)
                    for enabled in order:
                        t0 = timer()
                        res = search(q["asker"], q["question"], conn=conn, source_dir=source, enabled=enabled)
                        ms = (timer() - t0) * 1000
                        if recording:
                            times["on" if enabled else "off"].append(ms)
                            if enabled:
                                timed_on += 1
                                fired += bool(getattr(res, "fired", False))
    finally:
        hop.count_df = real_df
    wall_s, mono_s = wall() - w0, mono() - m0
    ones = [s[0] for s in sampler.samples]
    return {
        "started_at": now(), "valid": window_valid(ones, wall_s, mono_s), "load_max_1m": max(ones),
        "load_mean_1m": round(sum(ones) / len(ones), 3), "n_samples": len(ones), "wall_s": round(wall_s, 2),
        "mono_s": round(mono_s, 2),
        "p50_ms": {arm: _pct(v, 50) for arm, v in times.items()},
        "p95_ms": {arm: _pct(v, 95) for arm, v in times.items()},
        "n_timings": {arm: len(v) for arm, v in times.items()},
        "df_ms": {"p50": _pct(df_ms, 50), "p95": _pct(df_ms, 95), "n": len(df_ms)},
        "fired_rate": fired / timed_on if timed_on else None,
    }


def latency_run(questions: list[dict], conn, source: str, *, root: Path | None = None,
                search: Callable | None = None, load: Callable | None = None, sleep: Callable | None = None,
                timer: Callable | None = None, wall: Callable | None = None, mono: Callable | None = None,
                procs: Callable | None = None, after_acquire: Callable | None = None,
                poll: float = LOAD_POLL_S, sample_every: float = LOAD_SAMPLE_S, wait_max: float = WAIT_MAX_S,
                attempts: int = ATTEMPTS, recheck: Path | None = None) -> dict:
    """Wait for the load gate without a lock, then run one window under `q2-heavy`; repeat until a window is
    valid or `attempts` windows (or waits) are spent. A lock held by another lane sends it back to waiting."""
    import time

    root = root or lock_dir()
    search, load, sleep = search or hop.search, load or os.getloadavg, sleep or time.sleep
    timer, wall, mono = timer or time.perf_counter, wall or time.time, mono or time.monotonic
    windows: list[dict] = []
    used = lock_waits = 0
    while used < attempts:
        waited = 0.0
        while waited <= wait_max:
            if gate_open(load()):
                blockers = try_lock(root, "latency", procs, after_acquire)
                if not blockers:
                    break
                lock_waits += 1
            sleep(poll)
            waited += poll
        else:
            used += 1
            windows.append({"valid": False, "reason": f"load gate closed for {wait_max} s"})
            continue
        used += 1
        try:
            window = run_window(questions, conn, source, search=search, timer=timer, load=load, wall=wall, mono=mono,
                                sample_every=sample_every)
        finally:
            release(root)
        window["attempt"] = used
        windows.append(window)
        if window["valid"]:
            break
    valid = [w for w in windows if w.get("valid")]
    final = valid[-1] if valid else None
    return {
        "thresholds": LATENCY_ALLOWANCE, "allowance": LATENCY_ALLOWANCE["allowance"],
        "allowance_source": LATENCY_ALLOWANCE["source"], "sample_s": sample_every, "poll_s": poll, "attempts_used": used,
        "lock_waits": lock_waits, "windows": windows, "valid": final is not None,
        "p50_ms": final["p50_ms"] if final else None, "p95_ms": final["p95_ms"] if final else None,
        "df_ms": final["df_ms"] if final else None, "fired_rate": final["fired_rate"] if final else None,
        "n_timings": final["n_timings"] if final else None,
        "note_10x": note_10x(recheck if recheck is not None else lock_dir().parent / LATENCY_RECHECK_REL),
    }


def latency(*, evidence: Path | None = None, conn=None, source: str | None = None,
            questions: list[dict] | None = None, **kw) -> int:
    _, data = _gate(evidence, in_coord=False)
    if not data.get("builds"):
        raise Refused("no A/B build to time")
    from app import db
    from eval.common import load_questions, require_source

    source = source or str(require_source(None))
    own = conn is None
    if own and database_name(config.database_url()) != DATABASE:
        raise Refused(f"DATABASE_URL must name {DATABASE}")
    conn = db.connect() if own else conn
    try:
        result = latency_run(questions or load_questions(None), conn, source, **kw)
    finally:
        if own:
            conn.close()
    data = read_evidence(evidence)
    data["latency"] = result
    write_evidence(data, evidence)
    print(json.dumps({k: result[k] for k in ("valid", "attempts_used", "p95_ms", "fired_rate")}))
    return 0 if result["valid"] else 1


# --- report ---------------------------------------------------------------------------------------------------
ARM_KEY = {"control": "C", "treatment": "T"}
ASYMMETRY_NOTE = (
    "No drop is allowed (strict, zero tolerance on changed-input faithfulness and on normal-tier recall per build), "
    "while improvement must exceed the baseline's run-to-run spread (judge_correct +7 or more, refusal-correct +10 "
    "or more, summed over 3 builds). A faithfulness failure on a changed-input row or a recall failure is a fail "
    "even if model noise caused it, and is reported as a fail, not re-run."
)
CORPUS_NOTE = (
    "The corpus generator keeps planted entities out of the filler pools (corpus/text.py:5), so the rare-term filter "
    "may separate leads from noise better here than on real data, where a lead can be a common name and noise can "
    "be rare. The filter keeps rare filler person names. It selects terms for the extra query only; it is not a "
    "ranker change."
)


def run_rows(run: dict) -> list[dict]:
    """A counted run's result rows, first row per question (as eval.failure_breakdown reads them).

    Refused when the rows are not on disk: scoring a counted run as empty would rewrite the result."""
    from eval import failure_breakdown as fb

    if not run.get("run_dir"):
        raise Refused(f"counted run {run.get('run_id')} has no run_dir")
    path = wt_abs(run["run_dir"]) / "results.jsonl"
    if not path.exists():
        raise Refused(f"counted run {run.get('run_id')}: {path} is missing (run report from the q2 worktree, "
                      f"next to the arm worktrees)")
    rows, seen = [], set()
    for row in fb.read_jsonl(path):
        if row.get("question_id") not in seen:
            seen.add(row.get("question_id"))
            rows.append(row)
    return rows


def shown_ids(row: dict | None) -> list[str] | None:
    return None if row is None else [h["chunk_id"] for h in row.get("retrieved") or []]


def changed_input_rows(c_rows: list[dict], t_rows: list[dict]) -> list[str]:
    """Questions whose ordered shown chunk ids differ between the arms; any difference, first hop included, counts."""
    c, t = {r["question_id"]: r for r in c_rows}, {r["question_id"]: r for r in t_rows}
    return sorted(q for q in c.keys() | t.keys() if shown_ids(c.get(q)) != shown_ids(t.get(q)))


def is_unfaithful(row: dict) -> bool:
    return (row.get("judge") or {}).get("faithful") is False


def counts(rows: list[dict]) -> dict:
    from eval import metrics

    return {
        "judge_correct": sum(1 for r in rows if (r.get("judge") or {}).get("correct") is True),
        "refusal_correct": sum(1 for r in rows if metrics.is_refusal(r.get("answer") or "") == bool(r.get("expect_refusal"))),
        "false_refusals": sum(1 for r in rows if not r.get("expect_refusal") and metrics.is_refusal(r.get("answer") or "")),
        "unfaithful": sum(1 for r in rows if is_unfaithful(r)),
    }


def pairs(data: dict) -> dict[int, dict[str, dict]]:
    """build -> {control, treatment} counted run (the last counted one, if a repeat was counted)."""
    out: dict[int, dict[str, dict]] = {}
    for r in counted_runs(data):
        out.setdefault(r["build"], {})[r["arm"]] = r
    return {n: p for n, p in sorted(out.items()) if set(p) == set(ARM_KEY)}


def category_keys(question: dict, row: dict) -> list[str]:
    category = row.get("category") or question.get("category")
    keys = [str(category)]
    if category == "hard" and question.get("hard_kind"):
        keys.append(f"hard:{question['hard_kind']}")
    return keys


def per_category(rows_by_build: dict[int, dict[str, list[dict]]], questions: dict[str, dict]) -> dict:
    from eval import metrics

    out: dict[str, dict] = {}
    for q in questions.values():
        for key in category_keys(q, {}):
            out.setdefault(key, {arm: {"judge_correct": 0, "false_refusals": 0} for arm in ARM_KEY.values()})
    for arms in rows_by_build.values():
        for arm, rows in arms.items():
            for r in rows:
                for key in category_keys(questions.get(r["question_id"], {}), r):
                    cell = out.setdefault(key, {a: {"judge_correct": 0, "false_refusals": 0} for a in ARM_KEY.values()})
                    cell[ARM_KEY[arm]]["judge_correct"] += (r.get("judge") or {}).get("correct") is True
                    cell[ARM_KEY[arm]]["false_refusals"] += (not r.get("expect_refusal")
                                                             and metrics.is_refusal(r.get("answer") or ""))
    return out


def flips(rows_by_build: dict[int, dict[str, list[dict]]]) -> dict:
    gained: dict[str, list[int]] = {}
    lost: dict[str, list[int]] = {}
    for n, arms in rows_by_build.items():
        c = {r["question_id"]: (r.get("judge") or {}).get("correct") is True for r in arms["control"]}
        t = {r["question_id"]: (r.get("judge") or {}).get("correct") is True for r in arms["treatment"]}
        for q in sorted(c.keys() & t.keys()):
            if t[q] and not c[q]:
                gained.setdefault(q, []).append(n)
            elif c[q] and not t[q]:
                lost.setdefault(q, []).append(n)
    return {"gained": [{"question_id": q, "builds": b} for q, b in sorted(gained.items())],
            "lost": [{"question_id": q, "builds": b} for q, b in sorted(lost.items())]}


def load_retrieval(n: int, flag: str) -> dict | None:
    path = WORK_ROOT / retrieval_rel(n, flag)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 6) if values else None


def decide(data: dict, rows_by_build: dict[int, dict[str, list[dict]]],
           retrieval: Callable[[int, str], dict | None] = load_retrieval) -> dict:
    """checks, changed_input_rows per build, unfaithful sums and result, from counted pairs and per-build retrieval."""
    builds = sorted(b["n"] for b in data.get("builds") or [])
    counted = counted_runs(data)
    complete_pairs = sorted(rows_by_build) == list(range(1, N_BUILDS + 1))

    lf = data.get("leak_full") or {}
    leak_ok = bool(lf) and lf.get("leaks") == 0 and lf.get("filter_mismatches") == 0 and lf.get("recheck_failures") == 0
    leak_rates = {str(b["n"]): {f: (b.get("retrieval") or {}).get(f, {}).get("leak_rate") for f in ("off", "on")}
                  for b in data.get("builds") or []}
    refused = {r["run_id"]: (r.get("permission_denied") or {}).get("refused") for r in counted}
    must_hold = {
        "leak_full": {**{k: lf.get(k) for k in ("leaks", "filter_mismatches", "recheck_failures")}, "pass": leak_ok},
        "retrieval_leak_rate": {"by_build": leak_rates,
                                "pass": builds == list(range(1, N_BUILDS + 1))
                                and all(v == 0 for b in leak_rates.values() for v in b.values())},
        "permission_denied_refused": {"by_run": refused, "value": 8,
                                      "pass": bool(refused) and all(v == 8 for v in refused.values())},
        "counted_runs": {"pairs": sorted(rows_by_build), "bar_failed": data.get("bar_failed"),
                         "pass": complete_pairs and not data.get("bar_failed")
                         and all(r.get("complete") and r.get("judge_errors") == 0 for r in counted)},
    }

    changed: dict[int, list[str]] = {}
    unfaithful = {"changed_input": {"C": 0, "T": 0}, "all_rows": {"C": 0, "T": 0}}
    for n, arms in rows_by_build.items():
        changed[n] = changed_input_rows(arms["control"], arms["treatment"])
        for arm, rows in arms.items():
            k = ARM_KEY[arm]
            unfaithful["all_rows"][k] += sum(1 for r in rows if is_unfaithful(r))
            unfaithful["changed_input"][k] += sum(1 for r in rows if r["question_id"] in changed[n] and is_unfaithful(r))

    recall_lost: dict[str, list[str] | None] = {}
    for n in range(1, N_BUILDS + 1):
        off, on = retrieval(n, "off"), retrieval(n, "on")
        recall_lost[str(n)] = normal_recall_lost(off, on) if off and on else None
    ci = unfaithful["changed_input"]
    must_not_drop = {
        "changed_input_unfaithful": {"C": ci["C"], "T": ci["T"], "changed_input_rows": {str(n): q for n, q in changed.items()},
                                     "pass": complete_pairs and ci["T"] <= ci["C"]},
        "normal_recall": {"lost_by_build": recall_lost,
                          "pass": all(v == [] for v in recall_lost.values())},
        "reported_not_gated": {
            "all_rows_unfaithful": unfaithful["all_rows"],
            "judge_faithful": {r["run_id"]: r.get("judge_faithful") for r in counted},
        },
    }

    sums = {arm: {"judge_correct": 0, "refusal_correct": 0} for arm in ARM_KEY}
    for arms in rows_by_build.values():
        for arm, rows in arms.items():
            c = counts(rows)
            sums[arm]["judge_correct"] += c["judge_correct"]
            sums[arm]["refusal_correct"] += c["refusal_correct"]
    jc = sums["treatment"]["judge_correct"] - sums["control"]["judge_correct"]
    rc = sums["treatment"]["refusal_correct"] - sums["control"]["refusal_correct"]
    imp = BAR["improvement"]
    improvement = {
        "judge_correct": {"C": sums["control"]["judge_correct"], "T": sums["treatment"]["judge_correct"], "delta": jc,
                          "gt": imp["judge_correct_count_delta_gt"],
                          "pass": complete_pairs and jc > imp["judge_correct_count_delta_gt"]},
        "refusal_correct": {"C": sums["control"]["refusal_correct"], "T": sums["treatment"]["refusal_correct"],
                            "delta": rc, "gt": imp["refusal_correct_count_delta_gt"],
                            "pass": complete_pairs and rc > imp["refusal_correct_count_delta_gt"]},
    }

    checks = {"must_hold": must_hold, "must_not_drop": must_not_drop, "improvement": improvement}
    all_pass = all(c["pass"] for group in checks.values() for c in group.values() if "pass" in c)
    if data.get("failed_at") == "precheck" or (data.get("precheck") or {}).get("passed") is False:
        result, failed_at = "fail", "precheck"
    elif data.get("bar_failed"):
        result, failed_at = "fail", "repeat_rule"
    elif not complete_pairs or not lf:
        result, failed_at = None, None
    else:
        result = "pass" if all_pass else "fail"
        failed_at = None if all_pass else [f"{g}.{name}" for g, group in checks.items()
                                           for name, c in group.items() if "pass" in c and not c["pass"]]
    return {"checks": checks, "changed_input_rows": changed, "unfaithful": unfaithful, "result": result,
            "failed_at": failed_at}


def spend(data: dict) -> dict:
    block = data.get("preregistration") or {}
    planned = (block.get("spend") or {}).get("planned_usd") or SPEND["planned_usd"]
    worst = (block.get("spend") or {}).get("worst_case_usd") or SPEND["worst_case_usd"]
    per_run = {r["run_id"]: r.get("usd") for r in data.get("runs") or []}
    return {"per_run": per_run, "total_usd": round(sum(v or 0 for v in per_run.values()), 4),
            "planned_usd": planned, "worst_case_usd": worst}


def second_hop_view(data: dict, rows_by_build: dict[int, dict[str, list[dict]]]) -> dict:
    out = {}
    for r in counted_runs(data):
        n_rows = len((rows_by_build.get(r["build"]) or {}).get(r["arm"]) or [])
        out[r["run_id"]] = {"fired": r.get("second_hop_fired"),
                            "fire_rate": round(r["second_hop_fired"] / n_rows, 6)
                            if n_rows and r.get("second_hop_fired") is not None else None,
                            "terms_dropped_by_df": r.get("second_hop_terms_dropped_by_df")}
    return out


def reported_metrics(data: dict) -> dict:
    counted = counted_runs(data)
    return {ARM_KEY[arm]: {m: _mean([r.get(m) for r in counted if r["arm"] == arm]) for m in RUN_METRICS}
            for arm in ARM_KEY}


def arm_breakdowns(pairs_: dict[int, dict[str, dict]], *, questions_path: str | Path | None = None,
                   breakdown_fn: Callable | None = None) -> dict:
    from eval import failure_breakdown as fb

    fn = breakdown_fn or fb.breakdown
    out: dict[str, dict | None] = {"control": None, "treatment": None}
    if not pairs_:
        return out
    for arm in ARM_KEY:
        runs = [(wt_abs(p[arm]["run_dir"]), WORK_ROOT / ranks_rel(n)) for n, p in pairs_.items()]
        try:
            out[arm] = fn(runs, questions_path=questions_path)
        except Exception as exc:                               # recorded, not fatal: the views are report-only
            out[arm] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def prereg_sha_mismatches(data: dict, tag_sha: str) -> list[str]:
    """Build, precheck and run records whose `prereg_sha` is not the commit q2-prereg points to."""
    records = [(f"build {b.get('n')}", b) for b in data.get("builds") or []]
    if data.get("precheck"):
        records.append(("precheck", data["precheck"]))
    records += [(f"run {r.get('run_id')}", r) for r in data.get("runs") or []]
    return [f"{name} ({rec.get('prereg_sha') or 'missing'})" for name, rec in records if rec.get("prereg_sha") != tag_sha]


def report(*, evidence: Path | None = None, questions: list[dict] | None = None,
           questions_path: str | Path | None = None, retrieval: Callable[[int, str], dict | None] | None = None,
           breakdown_fn: Callable | None = None) -> int:
    state, data = _gate(evidence, in_coord=False)
    bad = prereg_sha_mismatches(data, state.tag_sha)
    if bad:
        raise Refused(f"records whose prereg_sha is not {PREREG_TAG}'s {state.tag_sha}: {', '.join(bad)}")
    if questions is None:
        from eval.common import load_questions

        questions = load_questions(questions_path)
    qmap = {q["id"]: q for q in questions}
    pairs_ = pairs(data)
    rows_by_build = {n: {arm: run_rows(r) for arm, r in p.items()} for n, p in pairs_.items()}
    decision = decide(data, rows_by_build, retrieval or load_retrieval)
    block = data.get("preregistration") or {}

    for b in data.get("builds") or []:
        b["changed_input_rows"] = decision["changed_input_rows"].get(b["n"], [])
    data.update({
        "prereg_tag": PREREG_TAG,
        "prereg_sha": state.tag_sha,
        "checks": decision["checks"],
        "unfaithful": decision["unfaithful"],
        "asymmetry_note": ASYMMETRY_NOTE,
        "result": decision["result"],
        "failed_at": decision["failed_at"],
        "per_category": per_category(rows_by_build, qmap),
        "flips": flips(rows_by_build),
        "second_hop": second_hop_view(data, rows_by_build),
        "judge_faithful": {"per_run": {r["run_id"]: r.get("judge_faithful") for r in counted_runs(data)},
                           "mean": {ARM_KEY[a]: _mean([r.get("judge_faithful") for r in counted_runs(data)
                                                       if r["arm"] == a]) for a in ARM_KEY}},
        "reported_metrics": reported_metrics(data),
        "breakdown": arm_breakdowns(pairs_, questions_path=questions_path, breakdown_fn=breakdown_fn),
        "spend": spend(data),
        "corpus_note": CORPUS_NOTE,
        "tuning_note": block.get("tuning_note", TUNING_NOTE),
        "reported_at": now(),
    })
    data.setdefault("leak_full", None)
    data.setdefault("latency", None)
    preregistration = data["preregistration"]
    data = relativize(data)
    data["preregistration"] = preregistration
    write_evidence(data, evidence)
    print(json.dumps({"result": data["result"], "failed_at": data["failed_at"]}))
    return 0


# --- CLI ------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.second_hop_ab", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("coord", help="run one heavy step under the cross-lane lock")
    c.add_argument("--check", action="store_true", help="only report whether a heavy step could start now")
    c.add_argument("--step", required=True)
    c.add_argument("cmd", nargs=argparse.REMAINDER)
    p = sub.add_parser("preregister", help="write the preregistration block")
    p.add_argument("--commit-a", required=True)
    p.add_argument("--commit-b", required=True)
    p.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    b = sub.add_parser("build", help="rebuild raas_q2ab and measure it (inside coord)")
    b.add_argument("n", type=int)
    sub.add_parser("precheck", help="the free precheck on build 1 (inside coord)")
    pd = sub.add_parser("paid", help="one paid eval run in an arm's worktree (inside coord)")
    pd.add_argument("--arm", required=True, choices=sorted(ARM_COMMIT))
    pd.add_argument("--build", required=True, type=int)
    sub.add_parser("leak", help="the full leak sweep from worktree B on build 1 (inside coord)")
    sub.add_parser("latency", help="the load-gated latency windows (takes the lock per window)")
    sub.add_parser("report", help="compute checks and result from the recorded builds and runs")
    args = ap.parse_args(argv)
    if args.command == "coord":
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        return coord(args.step, cmd, check=args.check)
    if args.command == "preregister":
        return preregister(args.commit_a, args.commit_b, source_dir=args.source)
    try:
        if args.command == "build":
            return build(args.n)
        if args.command == "precheck":
            return precheck()
        if args.command == "paid":
            return paid(args.arm, args.build)
        if args.command == "leak":
            return leak()
        if args.command == "latency":
            return latency()
        if args.command == "report":
            return report()
    except Refused as exc:
        print(f"{args.command}: refusing: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
