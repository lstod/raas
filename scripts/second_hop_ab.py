"""The pre-registered second-hop A/B (spec §4 A/B; AC-16 to AC-21, AC-25), one subcommand per step.

    python -m scripts.second_hop_ab coord [--check] --step NAME -- CMD...
    python -m scripts.second_hop_ab preregister --commit-a SHA --commit-b SHA [--source DIR]
    python -m scripts.second_hop_ab coord --step build-N -- python -m scripts.second_hop_ab build N
    python -m scripts.second_hop_ab coord --step precheck -- python -m scripts.second_hop_ab precheck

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
    except Refused as exc:
        print(f"{args.command}: refusing: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
