"""The pre-registered second-hop A/B (spec §4 A/B; AC-16 to AC-21, AC-25), one subcommand per step.

    python -m scripts.second_hop_ab coord [--check] --step NAME -- CMD...
    python -m scripts.second_hop_ab preregister --commit-a SHA --commit-b SHA [--source DIR]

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
    args = ap.parse_args(argv)
    if args.command == "coord":
        cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        return coord(args.step, cmd, check=args.check)
    if args.command == "preregister":
        return preregister(args.commit_a, args.commit_b, source_dir=args.source)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
