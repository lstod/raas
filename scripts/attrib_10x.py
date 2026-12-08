"""Attribute the 10x recall and latency change, and tune retrieval at 52,166 documents (Q1) -> docs/evidence/attrib-10x.json.

    uv run python -m scripts.attrib_10x prereg|calibrate|step1|build|grid|step2|report|verify|cleanup --yes

`prereg` writes the pre-registration block (grid, cells, ablations, bar, load gate, locks, protocol, metrics,
tuning-set statement) and refuses if the evidence file exists. It is committed, pushed and tagged `q1-prereg`
before anything is measured. Every measuring subcommand (`calibrate`, `step1`, `build`, `grid`, `step2`)
exits 2 without opening a database connection unless the tag exists locally and on origin with the same sha,
is an ancestor of HEAD, holds exactly the pre-registration in the evidence file at the tag, the working copy's
block is identical, and both harness scripts are clean. Only one Q1 process runs at a time.

The harness measures the shipped `search_permitted` path through research-only patches of `app.retrieval`
that are restored on exit, so no file under `app/` or `config/` changes. Every statement goes through a
guard that refuses DDL, DML or maintenance on any database not matching `^raas_q1_`.

Exit codes: 0 done (including `unconfirmed` figures), 1 crash, 2 refused or already running, 3 stop for a
gate-keeper ruling.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import config, db
from eval.common import SourceTruth
from scripts import loadgate

ROOT = config.ROOT
EVIDENCE_REL = "docs/evidence/attrib-10x.json"
SCRIPT_RELS = ("scripts/attrib_10x.py", "scripts/loadgate.py")
QUESTIONS_REL = "eval/questions.yaml"
TAG = "q1-prereg"
SCRATCH_PATTERN = r"^raas_q1_"
SCRATCH_PREFIX = "raas_q1_"
SCALES = ("1x", "10x")
MODES = ("hybrid", "vector", "keyword")
PROTECTED = {"1x": "raas", "10x": "raas_10x"}
SOURCES = {"1x": "source", "10x": "runs/source-10x"}
NPZ = {"1x": ".cache/embeddings.npz", "10x": ".cache/embeddings-10x.npz"}
MARKER_REL = "runs/10x-marker.json"
LATENCY_RECHECK_REL = "runs/followup/latency-recheck.json"
RUN_LOCK_REL = "runs/attrib-10x.lock"
LISTS_REL = "runs/attrib-10x-lists"
REPRODUCE = {"1x": 46, "10x": 38}

K = 8
CANDIDATES = 40
WARMUP_PASSES = 1
TIMED_PASSES = 5
PF_DEPTH = 400
PF_EF_SEARCH = 100
S3_MAX_DF_SHARE = 0.05
S3_FALLBACK_N = 2
NEAR_DUP_COSINE = 0.95
CONTROL_SEED = 7
NPZ_CHECK_N = 100
NPZ_CHECK_TOL = 1e-6
COSINE_BLOCK = 512
OTHER_BOUND_MS = 5.0
OTHER_BOUND_SHARE_OF_TOTAL = 0.05
OTHER_BOUND_MIN_CALLS = 0.99
TEMPLATE_POLL_S = 30
TEMPLATE_MAX_WAIT_S = 7200
RECALL_PASS_TRIES = 5
STAGES = ("embed", "principals", "vector_sql", "keyword_sql", "postfilter", "hydrate", "recheck", "other")
ALLOWED_SETTINGS = {
    "plan_cache_mode": ("force_custom_plan",),
    "enable_indexscan": ("off",),
    "hnsw.ef_search": None,  # any integer
}
SHIPPED_SETTINGS = {"hnsw.iterative_scan": ("relaxed_order",)}  # the shipped SET LOCAL, unchanged

# --- pre-registered settings and cells (spec §4 Settings and cells) ----------------------------------
SETTINGS: dict[str, dict] = {
    "S0": {"search": "hnsw", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "as_built"},
    "X": {"search": "exact", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "as_built"},
    "S1-200": {"search": "hnsw", "ef_search": 200, "keyword": "shipped", "acl": "in_query", "database": "as_built"},
    "S1-400": {"search": "hnsw", "ef_search": 400, "keyword": "shipped", "acl": "in_query", "database": "as_built"},
    "PF": {"search": "hnsw", "ef_search": PF_EF_SEARCH, "keyword": "shipped", "acl": "post_filter",
           "database": "as_built"},
    "D": {"search": "hnsw", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "dedup"},
    "D.X": {"search": "exact", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "dedup"},
    "C": {"search": "hnsw", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "ctrl"},
    "C.X": {"search": "exact", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "ctrl"},
    "S0R": {"search": "hnsw", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "s0r"},
    "S2": {"search": "hnsw", "ef_search": None, "keyword": "shipped", "acl": "in_query", "database": "s2"},
    "S3": {"search": "hnsw", "ef_search": None, "keyword": "bounded", "acl": "in_query", "database": "as_built"},
    "S4": {"search": "hnsw", "ef_search": None, "keyword": "bounded", "acl": "in_query", "database": "s2"},
    "X3": {"search": "exact", "ef_search": None, "keyword": "bounded", "acl": "in_query", "database": "as_built"},
}
EXACT_REFERENCE = {"S0": "X", "S0R": "X", "S1-200": "X", "S1-400": "X", "S2": "X", "PF": "X", "S3": "X3",
                   "S4": "X3", "D": "D.X", "C": "C.X"}
COPIES = {  # scratch copy -> (template scale db, m, ef_construction, gated build, chunks deleted)
    "s0r": {"m": 16, "ef_construction": 64, "gated": True, "setting": "S0R"},
    "s2": {"m": 32, "ef_construction": 200, "gated": True, "setting": "S2"},
    "dedup": {"m": 16, "ef_construction": 64, "gated": False, "setting": "D"},
    "ctrl": {"m": 16, "ef_construction": 64, "gated": False, "setting": "C"},
}
STEP1_TIMED = ["S0.hybrid", "S0.vector", "X.hybrid", "S1-200.hybrid", "S1-400.hybrid"]
STEP1_RECALL = ["S0.keyword", "X.vector"]
GRID_TIMED = ["S0R.hybrid", "S2.hybrid", "S3.hybrid", "S4.hybrid"]
GRID_RECALL = ["X3.hybrid"]
STEP2_ACLOFF = ["S0.hybrid.acloff", "S0.vector.acloff", "S0.keyword.acloff", "X.hybrid.acloff", "X.vector.acloff"]
STEP2_TIMED = ["PF.hybrid", "D.hybrid", "C.hybrid"]
STEP2_RECALL = ["PF.vector", "D.X.hybrid", "C.X.hybrid"]
TIMED_CELLS = STEP1_TIMED + GRID_TIMED + STEP2_TIMED
RECALL_ONLY_CELLS = STEP1_RECALL + GRID_RECALL + STEP2_ACLOFF + STEP2_RECALL
ALL_CELLS = TIMED_CELLS + RECALL_ONLY_CELLS
QUALIFYING_10X = ["S0", "S1-200", "S1-400", "S2"]
SHIP_CANDIDATES = ["S1-200", "S1-400", "S2"]
REPORT_CANDIDATES = ["S3", "S4"]
SPREAD1_SOURCE = ".tollpoint/eval-gate/spec.md:347"
MEASURING = ("calibrate", "step1", "build", "grid", "step2")


@dataclass(frozen=True)
class Cell:
    id: str
    setting: str
    mode: str
    acloff: bool

    @property
    def spec(self) -> dict:
        return SETTINGS[self.setting]

    @property
    def search(self) -> str:
        return self.spec["search"]

    @property
    def exact(self) -> bool:
        return self.spec["search"] == "exact"

    @property
    def acl(self) -> str:
        return "none" if self.acloff else self.spec["acl"]

    @property
    def database(self) -> str:
        return self.spec["database"]

    @property
    def timed(self) -> bool:
        return self.id in TIMED_CELLS

    @property
    def uses_vector(self) -> bool:
        return self.mode in ("hybrid", "vector")


def parse_cell(cell_id: str) -> Cell:
    base, acloff = (cell_id[: -len(".acloff")], True) if cell_id.endswith(".acloff") else (cell_id, False)
    setting, mode = base.rsplit(".", 1)
    if setting not in SETTINGS or mode not in MODES:
        raise ValueError(f"unknown cell {cell_id!r}")
    return Cell(cell_id, setting, mode, acloff)


def cell_step(cell_id: str) -> str:
    if cell_id in STEP1_TIMED + STEP1_RECALL:
        return "step1"
    if cell_id in GRID_TIMED + GRID_RECALL:
        return "grid"
    return "step2"


# --- small helpers ------------------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def display_path(path: str | Path) -> str:
    """`path` relative to the checkout when it lies inside it (symlinks not followed), so the committed evidence
    never carries an absolute home path; any other path as given."""
    p = Path(path).absolute()
    try:
        return p.relative_to(Path(ROOT).absolute()).as_posix()
    except ValueError:
        return str(path)


class Refused(SystemExit):
    """Exit 2: a refusal check failed (named in the message) or another Q1 process is running."""

    def __init__(self, message: str):
        super().__init__(2)
        self.message = message

    def __str__(self) -> str:
        return self.message


class Stop(RuntimeError):
    """Exit 3: stop for a gate-keeper ruling (`reproduce_mismatch`, `npz_mismatch`, `template_busy`,
    `lane_lock_after_budget`, `recall_pass_generic_plans`, `post_ship_identity`)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


# --- context (every path, database, source and clock is injectable for tests) ------------------------
@dataclass
class Ctx:
    root: Path = ROOT
    evidence_rel: str = EVIDENCE_REL
    databases: dict = field(default_factory=lambda: dict(PROTECTED))
    sources: dict = field(default_factory=lambda: {s: ROOT / p for s, p in SOURCES.items()})
    npz: dict = field(default_factory=lambda: {s: ROOT / p for s, p in NPZ.items()})
    questions_path: Path = ROOT / QUESTIONS_REL
    marker_path: Path = ROOT / MARKER_REL
    latency_recheck_path: Path = ROOT / LATENCY_RECHECK_REL
    run_lock_path: Path = ROOT / RUN_LOCK_REL
    lists_dir: Path = ROOT / LISTS_REL
    scratch_prefix: str = SCRATCH_PREFIX
    reproduce: dict = field(default_factory=lambda: dict(REPRODUCE))
    th: loadgate.Thresholds = field(default_factory=loadgate.Thresholds)
    loadavg: Any = os.getloadavg
    foreign: Any = None
    clocks: loadgate.Clocks = field(default_factory=loadgate.Clocks)
    busy: Any = None
    kill: Any = os.kill
    lock_dir: Path | None = None
    template_poll_s: float = TEMPLATE_POLL_S
    template_max_wait_s: float = TEMPLATE_MAX_WAIT_S
    raw_connect: Any = None  # (url, autocommit, vector) -> connection; tests inject spies
    out: Any = None

    @property
    def evidence_path(self) -> Path:
        return Path(self.root) / self.evidence_rel

    def say(self, msg: str) -> None:
        print(f"{now_iso()} {msg}", file=self.out or sys.stdout, flush=True)

    def busy_fn(self):
        if self.busy is not None:
            return self.busy
        return lambda: loadgate.busy_processes(self.th.exclusive_patterns)


# --- evidence file ------------------------------------------------------------------------------------
class Evidence:
    """The evidence JSON; `save` writes it atomically (temp file plus `os.replace`)."""

    def __init__(self, path: Path, data: dict | None = None):
        self.path = Path(path)
        self.data: dict = data if data is not None else {}

    @classmethod
    def load(cls, path: Path) -> "Evidence":
        return cls(path, json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".attrib-10x-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.data, indent=1, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise


# --- pre-registration (spec §4, AC-1) -----------------------------------------------------------------
def preregistration(ctx: Ctx) -> dict:
    th = ctx.th
    cells = {}
    for cid in ALL_CELLS:
        c = parse_cell(cid)
        cells[cid] = {"setting": c.setting, "mode": c.mode, "acl": c.acl, "search": c.search,
                      "kind": "timed" if c.timed else "recall_only", "step": cell_step(cid)}
    settings = {}
    for name, spec in SETTINGS.items():
        entry = dict(spec)
        entry["copy"] = None
        if spec["database"] != "as_built":
            c = COPIES[spec["database"]]
            entry["copy"] = {"name": f"{SCRATCH_PREFIX}{spec['database']}_<scale>", "m": c["m"],
                             "ef_construction": c["ef_construction"], "build": "gated, timed" if c["gated"]
                             else "ungated, informational seconds"}
        entry["exact_reference"] = EXACT_REFERENCE.get(name)
        settings[name] = entry
    settings["S0"]["build"] = {"seconds": None, "reason": "built incrementally by the indexer"}
    return {
        "cells": cells,
        "settings": settings,
        "ablations": {
            "A1": "modes: vector-only, keyword-only and hybrid (S0, X)",
            "A2": "HNSW vs exact search (X with SET LOCAL enable_indexscan = off in the vector ranker's transaction)",
            "A3": "ACL: {HNSW, exact} x {in query, none} in vector and hybrid, keyword with the filter on and off, and "
                  "the post-filter variant PF",
            "A4": "stage timings: embed, principals, vector_sql, keyword_sql, postfilter, hydrate, recheck, other",
            "A5": "EXPLAIN (ANALYZE, BUFFERS) on the 10 slowest questions per ranker, S0.hybrid, one gated window per "
                  "scale",
            "A6": "displacement: for each question lost (and gained) 1x->10x on S0.hybrid, the displacing chunks",
            "A7": "near-duplicates: D vs C (size-matched control) and D vs S0",
            "outside_list": "unexplained",
        },
        "qualifying_10x_settings": list(QUALIFYING_10X),
        "bar": {
            "ship_candidates": list(SHIP_CANDIDATES),
            "report_only_candidates": list(REPORT_CANDIDATES),
            "R": "fully recalled answerable questions (of 74), hybrid, top 8",
            "clauses": {
                "gain10": "R(C,10x) - R(S0,10x) > spread10 and >= 2",
                "no_drop1": "R(S0,1x) - R(C,1x) <= spread1",
                "hard": "hard-tier fully recalled(C) >= hard(S0), at both scales",
                "p95": "P95(C,s) <= 1.10 x P95(S0,s), at both scales, from valid windows",
                "leaks": "served leak rate is 0 at both scales",
            },
            "result": "pass if every clause holds; fail (listing the failing clauses) if any decidable clause fails; "
                      "undecided if the others hold and a needed latency is unconfirmed",
            "decision": "only pass can ship; prefer S1 over S2; among S1 values the larger 10x gain ships, a tie goes "
                        "to 200; S3 and S4 are reported only, as a next step",
        },
        "spreads": {"spread1": 1, "source": SPREAD1_SOURCE,
                    "spread10": "|R(S0,10x) - R(S0R,10x)| (net); gross flips and the 1x S0-vs-S0R spread reported"},
        "load_gate": {
            "thresholds": th.as_dict(),
            "allowances": {"query": th.own_allowance_query, "build": "1 + max_parallel_maintenance_workers",
                           "never_raised": True},
            "limits_1m": {"query": th.limit_1m("query"), "build_at_2_workers": th.limit_1m("build", 2)},
            "attempts": th.attempts,
            "max_wait_s_per_window": th.max_wait_s,
            "total_wait_budget_s": th.total_wait_budget_s,
            "sample_s": th.sample_s,
            "sleep_tolerance_s": th.sleep_tolerance_s,
            "exclusive_patterns": list(th.exclusive_patterns),
            "foreign_cpu": "summed %CPU of the 5 busiest processes outside the harness's tree and the Docker VM; "
                           "recorded, never gated",
            "calibration": "one S0.hybrid query window at 10x on a quiet machine; own_load_1m = max 1m - 1m at open; "
                           "exceeds_allowance is recorded and the allowance is never raised",
            "locks": {
                "dir": "dirname(git rev-parse --path-format=absolute --git-common-dir)/runs/locks; RAAS_LOCK_DIR "
                       "overrides in tests",
                "names": {"own": loadgate.WINDOW_LOCK, "waits_on": list(loadgate.OTHER_LANE_LOCKS)},
                "create": "atomic mkdir, then owner.json {pid, id, started_at} by temp file plus os.replace",
                "gated_sequence": [
                    "1 wait for the load gate, holding no lock",
                    "2 wait (never refuse, budget-counted) while q2-heavy or q7-heavy is held by a live pid; if it "
                    "waited, back to 1",
                    "3 acquire q1-window with mkdir and write owner.json",
                    "4 re-check q2-heavy and q7-heavy; on a hit release q1-window, append a backoff event naming the "
                    "lock and its owner, and back to 1 (no attempt spent)",
                    "5 run the window or build",
                    "6 release q1-window in a finally; end relfilenode, plan counts, validity, plan check and any "
                    "further waiting happen after the release",
                ],
                "ungated": "ungated heavy work waits (budget-counted) while q2-heavy or q7-heavy is held, without "
                           "taking q1-window",
                "liveness": "live unless owner.json parses, pid is an integer and os.kill(pid, 0) raises "
                            "ProcessLookupError; a missing, unreadable or pid-less owner.json is live; PermissionError "
                            "is live",
                "stale": "a stale lock gets a stale_lock_removed event, is removed and (q1-window) taken; a live "
                         "lock from any lane is never removed",
                "event": {"file": "events.jsonl", "shape": ["ts", "lane", "event", "lock", "owner"], "lane": "q1",
                          "events": ["stale_lock_removed", "backoff"]},
                "single_process": "an exclusive flock on runs/attrib-10x.lock; a second Q1 process exits 2 "
                                  "already_running",
            },
            "template_wait": {"poll_s": TEMPLATE_POLL_S, "max_s": TEMPLATE_MAX_WAIT_S, "budget_counted": True,
                              "on_timeout": "exit 3 template_busy; never pg_terminate_backend or pg_cancel_backend"},
        },
        "timed_cells": list(TIMED_CELLS),
        "recall_only_cells": list(RECALL_ONLY_CELLS),
        "work_order": {
            "subcommands": ["prereg", "calibrate", "step1", "build", "grid", "step2", "report", "verify"],
            "step1": ["snapshot.before", "npz_check at both scales", "provenance and reference",
                      "per scale (1x then 10x): timed " + ", ".join(STEP1_TIMED) + "; reproduce check right after "
                      "S0.hybrid; then recall-only " + ", ".join(STEP1_RECALL),
                      "EXPLAIN window at 1x then 10x"],
            "build": ["per scale (1x then 10x): copies s0r and s2, gated timed builds"],
            "grid": ["ts_stat per database (ungated)", "per scale (1x then 10x): timed " + ", ".join(GRID_TIMED)
                     + "; then recall-only " + ", ".join(GRID_RECALL)],
            "step2": ["recall-only " + ", ".join(STEP2_ACLOFF) + " (1x then 10x)",
                      "near-duplicate and control sets (1x then 10x)",
                      "dedup and control copies with ungated builds (1x then 10x)",
                      "timed " + ", ".join(STEP2_TIMED) + " (1x then 10x)",
                      "recall-only " + ", ".join(STEP2_RECALL) + " (1x then 10x)", "displacement"],
            "timed_order": "step 1, then build and grid, then step 2's timed cells",
        },
        "protocol": {
            "call": "search_permitted(asker, question, 8, conn=fresh, source_dir=...) for all questions of the "
                    "questions file in file order; source/ at 1x, runs/source-10x/ at 10x",
            "connection": "every window and every recall-only pass opens a fresh autocommit connection and sets "
                          "plan_cache_mode = force_custom_plan for the session",
            "set_local_unprepared": "the research path sends the shipped SET LOCALs with prepare=False (the statements "
                                    "are unchanged): Postgres counts a generic plan for every execution of a prepared "
                                    "parameterless statement, so prepared SETs would put generic_plans above 0 in "
                                    "every window although no query plan depends on the connection's history",
            "timed": "wait for the gate; a warm-up pass of 90 calls discarded (stage timings and embed counts too); "
                     "5 timed passes of 90 calls (450); relfilenode and generic plans recorded after q1-window is "
                     "released; invalid if generic_plans or vector_generic_plans > 0, the relfilenode changed, the "
                     "load exceeded its limit or the host slept; per-question plan check untimed after the window",
            "recall_only": "one untimed, ungated pass of 90 calls on a fresh connection with plan_check and generic "
                           "plans 0 (a pass with plans > 0 is redone, up to 5, then exit 3); latency_status not_timed",
            "fallback": "a timed cell the 24 h budget leaves unconfirmed before any attempt completed gets one "
                        "ungated pass run like a recall-only cell: recall_from fallback_pass, latency unconfirmed "
                        "(gate_budget)",
            "scoring": "gold recall, MRR, hard-tier recall, overlap@40 and plan_check of a timed cell come from pass 1 "
                       "of the earliest completed attempt (recall_from first_pass), valid or not; only p50, p95 and "
                       "stages need a valid window",
            "R1": "a valid timed cell records per-call totals and stages of its valid window, stages{} for all 8 "
                  "stages and other_bound_ok; an unconfirmed timed cell and every recall-only cell record stages "
                  "null, other_bound_ok null and null p50/p95/p95_question_median; invalid windows keep load "
                  "samples, counts and validity but no stage data",
            "R2": "metrics.n_calls is 450 for first_pass (the completed attempt the recall comes from), 90 for "
                  "fallback_pass and recall_only_pass; nondeterministic_questions is an integer for first_pass and "
                  "null otherwise",
            "R3": "embedded_texts is stored per completed unit: 450 on every cell or calibration window (warm-up not "
                  "counted), 90 per vector or hybrid pass and 0 per keyword pass; the cell-level value copies the unit "
                  "its recall comes from; plan checks and EXPLAIN reuse captured query vectors",
            "plan_check": "EXPLAIN (FORMAT JSON) of the cell's vector SQL and parameters under its SET LOCALs per "
                          "question, custom plan: n_hnsw, n_no_vector_index, n_other",
            "resume": "a timed cell is finished at a valid window, 5 attempts, or unconfirmed by gate_budget; a "
                      "recall-only cell when its pass completed; the file is written atomically after every cell and "
                      "an interrupted cell is redone from its start",
            "exit_codes": {"0": "done", "1": "crash", "2": "refused or already_running",
                           "3": "stop for a ruling: reproduce_mismatch, npz_mismatch, template_busy, "
                                "lane_lock_after_budget, recall_pass_generic_plans, post_ship_identity"},
            "reproduce": {"S0.hybrid fully_recalled": dict(REPRODUCE), "on_mismatch": "exit 3 reproduce_mismatch"},
            "statement_log": "every non-SELECT statement {ts, database, target, kind, sql_head}; SET and transaction "
                             "control counted per database; DDL, DML or maintenance on a target not matching "
                             f"{SCRATCH_PATTERN} raises before executing",
            "protected": "never drop, rebuild, re-index, migrate, ANALYZE, VACUUM or write raas or raas_10x; never "
                         "re-embed a chunk or regenerate a source tree; no ALTER SYSTEM",
        },
        "metrics": {
            "gold_recall_at_8": "share of the answerable questions with every gold document in the top 8",
            "fully_recalled": "count of those questions (R)",
            "mrr": "mean reciprocal 1-based position of the first gold document's chunk in the top 8 (0 if none)",
            "hard_recall_at_8": "gold_recall_at_8 over the hard tier", "hard_fully_recalled": "its count",
            "leak_rate": "share of questions with a served hit the asker can't open per the source",
            "acloff_scoring": "pre-recheck top 8 against gold documents the asker may open; unpermitted_in_top8 and "
                              "gold_not_openable recorded",
            "ann_overlap_at_40": "share of the exact reference's vector top 40 that the HNSW vector ranker returned "
                                 "(mean, min), plus underfilled_questions",
            "p50_ms/p95_ms": "over the 450 timed calls; p95_question_median_ms over per-question medians",
            "stages": "embed; vector_sql = vector ranker minus embed; keyword_sql incl. the lexeme query; postfilter "
                      "(PF only); principals; hydrate; recheck; other = total - sum",
            "tail": "calls at or above the cell's p95; tail_mean[stage]; tail_share = stage tail sum / tail total sum",
            "other_bound": "other <= max(5 ms, 5% of total) in at least 99% of a timed cell's calls",
            "nondeterministic_questions": "questions whose top 8 differs between timed passes",
            "recall_meanings": "gold recall@8 and HNSW-vs-exact overlap@40 are different measures; no field is named "
                               "bare recall",
        },
        "attribution": {
            "recall": "one-factor ablations: e(s) = R(ablation,s) - R(reference,s), contribution = e(10x) - e(1x); "
                      "rows hnsw_settings (X.hybrid vs S0.hybrid), keyword_ranker (S0.vector vs S0.hybrid), "
                      "acl_filter (PF.hybrid vs S0.hybrid, with hnsw_acl_interaction and no_filter_counterfactual), "
                      "near_duplicates (D.X.hybrid vs C.X.hybrid), unexplained = dR - sum",
            "p95": "stage decomposition only: tail_mean(10x) - tail_mean(1x) on S0.hybrid per stage, unexplained = dP - "
                   "sum; p95_counterfactuals reported, never summed",
        },
        "pf": {"depth": PF_DEPTH, "ef_search": PF_EF_SEARCH, "cut": CANDIDATES},
        "s3_rule": {
            "df": "lexeme document frequency per database, once, outside windows: ts_stat('SELECT tsv FROM chunks')",
            "keep": f"the question's lexemes in at most {S3_MAX_DF_SHARE:.0%} of that database's chunks; if none, the "
                    f"{S3_FALLBACK_N} rarest",
            "rest": "KEYWORD_SQL unchanged",
            "disclosure": "S3 selects words by document frequency, like the IDF keyword ranker reverted on 2026-12-06 "
                          "(assistant AC-16), which weighted them; disclosed in the evidence and wherever S3 or S4 is "
                          "named",
        },
        "near_duplicates": {"threshold": NEAR_DUP_COSINE, "rule": "same chunk_hash or cosine > 0.95 to a chunk of a "
                            "different document; exact, numpy, blocks", "excluded": "near-duplicate chunks of "
                            "non-planted documents", "npz_check": f"every hash present, embedder equal, {NPZ_CHECK_N} "
                            f"seeded chunks within {NPZ_CHECK_TOL}"},
        "control": {"seed": CONTROL_SEED, "pool": "non-planted chunks that are not near-duplicates",
                    "size": "n_excluded"},
        "shipping_rule": {
            "none": "scripts/attrib_10x.py, scripts/loadgate.py, tests/test_attrib_10x.py, tests/test_retrieval.py "
                    "(allowlist only), tests/test_readme.py, docs/evidence/attrib-10x.json, README.md, docs/design.md",
            "S1-N": "no-ship files plus config/deployment.yaml (retrieval.ef_search: N) and app/retrieval.py "
                    "(_vector_settings uses max(int(config.get('retrieval.ef_search', 100)), candidates)); "
                    "post_ship_check: unpatched search_permitted returns the S1-N cell's top 8 for every question at "
                    "both scales",
            "S2": "no-ship files plus app/migrations/003_hnsw_m32.sql and app/retrieval.py (HNSW_OPTIONS); "
                  "post_ship_check (a) identity on raas_q1_s2_<scale> at both scales, a failure stops for a ruling; "
                  "(b) raas_q1_s2mig_1x migrated with an explicit URL: reloptions m=32,ef_construction=200, indisvalid, "
                  "|R(mig,1x) - R(S2,1x)| <= max(spread10, 1), hard-tier recall and gross flips reported; a (b) recall "
                  "failure records passed false and S2 ships only by a gate-keeper ruling; raas migrated only after "
                  "every Q1 and Q2 measurement, raas_10x never",
        },
        "allowed_settings": {
            "plan_cache_mode": "force_custom_plan (session, every window and pass)",
            "enable_indexscan": "off, SET LOCAL in the vector ranker's transaction, exact search only",
            "hnsw.ef_search": "S1 (200, 400) and PF (pinned 100); otherwise the shipped max(100, candidates)",
            "shipped_unchanged": "SET LOCAL hnsw.iterative_scan = relaxed_order (app/retrieval.py _vector_settings)",
            "never": "ALTER SYSTEM, maintenance_work_mem, parallel worker settings, jit, hnsw.max_scan_tuples, any "
                     "other planner setting",
        },
        "tuning_set": {
            "statement": "The 90 eval questions were also the tuning set.",
            "questions_path": QUESTIONS_REL,
            "questions_sha256": sha256_file(ctx.questions_path),
        },
        "scratch_db_pattern": SCRATCH_PATTERN,
        "written_at": now_iso(),
    }


def prereg_sha(block: dict) -> str:
    return sha256_bytes(canonical(block))


def cmd_prereg(ctx: Ctx) -> int:
    path = ctx.evidence_path
    if path.exists():
        raise Refused(f"refused: {path} exists; the pre-registration is written once and never edited")
    block = preregistration(ctx)
    Evidence(path, {"preregistration": block, "prereg_sha256": prereg_sha(block)}).save()
    ctx.say(f"prereg: wrote {path} (prereg_sha256 {prereg_sha(block)[:12]})")
    return 0


# --- git and the refusal (spec §4 CLI Refusal, AC-2) ---------------------------------------------------
def git(root: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=check)


def tag_sha(root: Path) -> str | None:
    out = git(root, "rev-parse", "-q", "--verify", f"refs/tags/{TAG}")
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def remote_tag_sha(root: Path) -> str | None:
    out = git(root, "ls-remote", "origin", f"refs/tags/{TAG}")
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return out.stdout.split()[0]


def file_at(root: Path, rev: str, rel: str) -> str | None:
    out = git(root, "show", f"{rev}:{rel}")
    return out.stdout if out.returncode == 0 else None


def refusal(ctx: Ctx) -> str | None:
    """The first failed refusal check, or None when a measuring subcommand may run. Opens no database."""
    root = Path(ctx.root)
    local = tag_sha(root)
    if local is None:
        return f"{TAG} tag missing locally"
    remote = remote_tag_sha(root)
    if remote is None:
        return f"{TAG} not on origin"
    if remote != local:
        return f"{TAG} on origin ({remote[:12]}) differs from the local tag ({local[:12]})"
    if git(root, "merge-base", "--is-ancestor", local, "HEAD").returncode != 0:
        return f"{TAG} is not an ancestor of HEAD"
    text = file_at(root, local, ctx.evidence_rel)
    if text is None:
        return f"{ctx.evidence_rel} missing at {TAG}"
    try:
        tagged = json.loads(text)
    except ValueError:
        return f"{ctx.evidence_rel} at {TAG} is not JSON"
    if not isinstance(tagged, dict) or sorted(tagged) != ["prereg_sha256", "preregistration"]:
        return f"{ctx.evidence_rel} at {TAG} must hold exactly preregistration and prereg_sha256"
    if prereg_sha(tagged["preregistration"]) != tagged["prereg_sha256"]:
        return f"prereg_sha256 at {TAG} does not match its block"
    try:
        current = json.loads(ctx.evidence_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{ctx.evidence_rel} missing or unreadable in the working copy"
    if canonical(current.get("preregistration")) != canonical(tagged["preregistration"]) \
            or current.get("prereg_sha256") != tagged["prereg_sha256"]:
        return "the working copy's preregistration differs from the tag's"
    dirty = git(root, "status", "--porcelain", "--", *SCRIPT_RELS)
    if dirty.returncode != 0 or dirty.stdout.strip():
        return "uncommitted changes in " + " or ".join(SCRIPT_RELS)
    return None


def script_sha(root: Path) -> str:
    h = hashlib.sha256()
    for rel in SCRIPT_RELS:
        path = Path(root) / rel
        h.update(rel.encode())
        h.update(path.read_bytes() if path.exists() else b"")
    return h.hexdigest()


def head_sha(root: Path) -> str:
    out = git(root, "rev-parse", "HEAD")
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def record_run(ctx: Ctx, ev: Evidence, cmd: str) -> dict:
    run = {"cmd": cmd, "started_at": now_iso(), "git_sha": head_sha(ctx.root), "script_sha256": script_sha(ctx.root),
           "prereg_sha256": ev.data.get("prereg_sha256")}
    ev.data.setdefault("runs", []).append(run)
    ev.save()
    return run


@contextlib.contextmanager
def single_process(ctx: Ctx):
    """E1: an exclusive, non-blocking flock on runs/attrib-10x.lock for the whole subcommand."""
    path = Path(ctx.run_lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("already_running: another Q1 attrib_10x process holds " + str(path)) from None
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)


# --- research patches (spec §4 Patch context, AC-3, AC-4) ---------------------------------------------
PATCHED = ("_vector_settings", "_vector_ranker", "_keyword_ranker", "_rank", "_hydrate", "_recheck",
           "effective_principals", "embed")


def vector_settings_for(cell: Cell):
    """The vector ranker's SET LOCALs for `cell`: the shipped three, with `ef_search` replaced (S1, PF) or
    `enable_indexscan = off` added (exact search)."""
    ef_override = cell.spec["ef_search"]
    exact = cell.exact

    def _vector_settings(conn, candidates: int) -> None:
        # Never prepared: a parameterless statement always counts a generic plan in pg_prepared_statements,
        # which would make every window's generic-plan check fail without any plan depending on history.
        conn.execute("SET LOCAL plan_cache_mode = force_custom_plan", prepare=False)
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order", prepare=False)
        ef = max(100, int(candidates)) if ef_override is None else int(ef_override)
        conn.execute(f"SET LOCAL hnsw.ef_search = {ef:d}", prepare=False)
        if exact:
            conn.execute("SET LOCAL enable_indexscan = off", prepare=False)
    return _vector_settings


class EmbedderProxy:
    """Times and counts every text the vector ranker embeds, and keeps question -> vector for plan checks."""

    def __init__(self, inner, rec: "Recorder"):
        self.inner, self.rec = inner, rec
        self.name = inner.name
        self.count = 0
        self.cache: dict[str, Any] = {}

    def embed(self, texts):
        t0 = self.rec.clock()
        out = self.inner.embed(texts)
        self.rec.add("embed", self.rec.clock() - t0)
        self.count += len(texts)
        for text, vec in zip(texts, out):
            self.cache[text] = vec
        return out

    def reset(self) -> None:
        self.count = 0


class EmbedShim:
    """Stands in for the `embed` module inside `app.retrieval`; only `get_embedder` differs."""

    def __init__(self, module, proxy: EmbedderProxy):
        self._module, self._proxy = module, proxy

    def get_embedder(self, name: str | None = None):
        return self._proxy

    def __getattr__(self, name: str):
        return getattr(self._module, name)


class Recorder:
    """Per-call stage timings (ms) and captured lists of one research cell."""

    def __init__(self, cell: Cell, clock):
        self.cell, self.clock = cell, clock
        self.proxy: EmbedderProxy | None = None
        self._cur: dict | None = None

    def add(self, stage: str, seconds: float) -> None:
        if self._cur is not None:
            self._cur["stages"][stage] += seconds * 1000.0

    def stage_ms(self, stage: str) -> float:
        return self._cur["stages"][stage] if self._cur is not None else 0.0

    def capture(self, key: str, value: Any) -> None:
        if self._cur is not None:
            self._cur["lists"][key] = value

    def call(self, conn, asker: str, question: str, source_dir, k: int = K) -> tuple[list, dict]:
        """One `search_permitted` call, timed end to end; returns (hits, record)."""
        from app import retrieval

        self._cur = {"stages": {s: 0.0 for s in STAGES}, "lists": {}}
        try:
            t0 = self.clock()
            hits = retrieval.search_permitted(asker, question, k, mode=self.cell.mode, conn=conn,
                                              source_dir=str(source_dir))
            total = (self.clock() - t0) * 1000.0
            stages = self._cur["stages"]
            stages["other"] = total - sum(v for s, v in stages.items() if s != "other")
            record = {"total": total, "stages": dict(stages), "lists": self._cur["lists"],
                      "top8": [h.chunk_id for h in hits], "docs": [h.doc_id for h in hits]}
        finally:
            self._cur = None
        return list(hits), record


def _timed(rec: Recorder, stage: str, fn):
    def wrapper(*args, **kwargs):
        t0 = rec.clock()
        try:
            return fn(*args, **kwargs)
        finally:
            rec.add(stage, rec.clock() - t0)
    return wrapper


def _vector_wrapper(rec: Recorder, inner):
    def _vector_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter):
        embed_before, pf_before = rec.stage_ms("embed"), rec.stage_ms("postfilter")
        t0 = rec.clock()
        ids = inner(conn, principals, query, candidates, exclude_superseded, acl_filter)
        span = (rec.clock() - t0) * 1000.0
        inside = (rec.stage_ms("embed") - embed_before) + (rec.stage_ms("postfilter") - pf_before)
        rec.add("vector_sql", (span - inside) / 1000.0)
        rec.capture("vector", list(ids))
        call = rec._cur["lists"].pop("pf_vector_call", None) if rec._cur is not None else None
        rec.capture("vector_call", call or {"principals": list(principals), "candidates": int(candidates),
                                            "exclude_superseded": bool(exclude_superseded),
                                            "acl_filter": bool(acl_filter)})
        return ids
    return _vector_ranker


def _keyword_wrapper(rec: Recorder, inner):
    def _keyword_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter):
        pf_before = rec.stage_ms("postfilter")
        t0 = rec.clock()
        ids = inner(conn, principals, query, candidates, exclude_superseded, acl_filter)
        span = (rec.clock() - t0) * 1000.0
        rec.add("keyword_sql", (span - (rec.stage_ms("postfilter") - pf_before)) / 1000.0)
        rec.capture("keyword", list(ids))
        return ids
    return _keyword_ranker


def _rank_wrapper(rec: Recorder, inner, acloff: bool):
    def _rank(conn, user_principals, query, mode, candidates, **kwargs):
        if acloff:
            # research only: the pre-recheck top 8 is scored, never served or written as text
            ranked = inner(conn, user_principals, query, mode, candidates,
                           exclude_superseded=kwargs.get("exclude_superseded", True), acl_filter=False)
        else:
            ranked = inner(conn, user_principals, query, mode, candidates, **kwargs)
        rec.capture("fused", [c for c, _ in ranked])
        return ranked
    return _rank


POSTFILTER_SQL = "SELECT chunks.chunk_id FROM chunks WHERE chunks.chunk_id = ANY(%(ids)s) AND {where}"


def postfilter(conn, ids: list[str], principals, exclude_superseded: bool) -> list[str]:
    """`ids` the user may open, in rank order, by one `acl_where` query."""
    from app import retrieval

    if not ids:
        return []
    where, params = retrieval.acl_where(principals, exclude_superseded)
    rows = conn.execute(POSTFILTER_SQL.format(where=where), {**params, "ids": list(ids)}).fetchall()
    permitted = {r[0] for r in rows}
    return [c for c in ids if c in permitted]


def _pf_ranker(rec: Recorder, inner, kind: str):
    """PF: the ranker without the ACL predicate at LIMIT 400 (`ef_search` pinned at 100 by the cell's settings),
    then one `acl_where` query, kept in rank order and cut to the shipped candidates."""
    def ranker(conn, principals, query, candidates, exclude_superseded, acl_filter):
        raw = inner(conn, principals, query, PF_DEPTH, exclude_superseded, acl_filter=False)
        t0 = rec.clock()
        kept = postfilter(conn, raw, principals, exclude_superseded)[: int(candidates)]
        rec.add("postfilter", rec.clock() - t0)
        rec.capture(f"pf_{kind}", {"raw": len(raw), "kept": len(kept),
                                   "underfilled": len(raw) >= PF_DEPTH and len(kept) < int(candidates)})
        if kind == "vector":
            rec.capture("pf_vector_call", {"principals": list(principals), "candidates": PF_DEPTH,
                                           "exclude_superseded": bool(exclude_superseded), "acl_filter": False})
        return kept
    return ranker


def quote_lexeme(lx: str) -> str:
    return "'" + lx.replace("\\", "\\\\").replace("'", "''") + "'"


def lexeme_df(conn) -> tuple[dict[str, int], int]:
    """S3's lexeme document frequency for the connected database, once, outside windows."""
    n_chunks = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
    rows = conn.execute("SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')").fetchall()
    return {w: int(n) for w, n in rows}, n_chunks


def s3_lexemes(lexemes: list[str], df: dict[str, int], n_chunks: int) -> list[str]:
    keep = [lx for lx in lexemes if df.get(lx, 0) <= S3_MAX_DF_SHARE * n_chunks]
    if not keep:
        keep = sorted(lexemes, key=lambda lx: (df.get(lx, 0), lx))[:S3_FALLBACK_N]
    return keep


def s3_keyword_ranker(df: dict[str, int], n_chunks: int, rec: Recorder | None = None):
    """S3, the bounded keyword ranker: only the question's lexemes in at most 5% of the chunks (else the 2
    rarest); the rest of the shipped KEYWORD_SQL is unchanged."""
    def _keyword_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter):
        from app import retrieval

        lexemes = conn.execute(retrieval.LEXEMES_SQL, (query,)).fetchone()[0]
        if not lexemes:
            return []
        keep = s3_lexemes(list(lexemes), df, n_chunks)
        if rec is not None:
            rec.capture("s3_lexemes", {"n_question": len(lexemes), "n_kept": len(keep)})
        tsq = " | ".join(quote_lexeme(lx) for lx in keep)
        where, params = retrieval._where(principals, exclude_superseded, acl_filter)
        params = {**params, "tsq": tsq, "candidates": int(candidates)}
        return [r[0] for r in conn.execute(retrieval.KEYWORD_SQL.format(where=where), params).fetchall()]
    return _keyword_ranker


def _recheck_wrapper(rec: Recorder, inner):
    def _recheck(user_id, hits, source_dir=None, **kwargs):
        t0 = rec.clock()
        kept, dropped = inner(user_id, hits, source_dir, **kwargs)
        rec.add("recheck", rec.clock() - t0)
        rec.capture("recheck_in", [h.chunk_id for h in hits])
        rec.capture("recheck_out", [h.chunk_id for h in kept])
        return kept, dropped
    return _recheck


@contextlib.contextmanager
def research_path(cell: Cell | str, *, clock=None, s3_df: tuple[dict, int] | None = None):
    """Patch `app.retrieval` for `cell` and restore every attribute (`is`-identical) on exit or exception.

    Yields a `Recorder`; `rec.call(conn, asker, question, source_dir)` runs one timed `search_permitted`.
    Bounded-keyword cells (S3, S4, X3) need `s3_df`, the database's (lexeme df, chunk count).
    """
    import time

    from app import retrieval

    cell = parse_cell(cell) if isinstance(cell, str) else cell
    rec = Recorder(cell, clock or time.perf_counter)
    originals = {name: getattr(retrieval, name) for name in PATCHED}
    try:
        vector, keyword = originals["_vector_ranker"], originals["_keyword_ranker"]
        if cell.spec["keyword"] == "bounded":
            if s3_df is None:
                raise ValueError(f"{cell.id} needs the database's lexeme document frequencies")
            keyword = s3_keyword_ranker(*s3_df, rec=rec)
        if cell.acl == "post_filter":
            vector, keyword = _pf_ranker(rec, vector, "vector"), _pf_ranker(rec, keyword, "keyword")
        rec.proxy = EmbedderProxy(originals["embed"].get_embedder(), rec)
        retrieval.embed = EmbedShim(originals["embed"], rec.proxy)
        retrieval._vector_settings = vector_settings_for(cell)
        retrieval.effective_principals = _timed(rec, "principals", originals["effective_principals"])
        retrieval._vector_ranker = _vector_wrapper(rec, vector)
        retrieval._keyword_ranker = _keyword_wrapper(rec, keyword)
        retrieval._rank = _rank_wrapper(rec, originals["_rank"], cell.acloff)
        retrieval._hydrate = _timed(rec, "hydrate", originals["_hydrate"])
        retrieval._recheck = _recheck_wrapper(rec, originals["_recheck"])
        yield rec
    finally:
        for name, obj in originals.items():
            setattr(retrieval, name, obj)


# --- scoring and statistics (spec §4 Scoring, Latency; AC-4, AC-6, AC-8, AC-9) -----------------------
def doc_of(chunk_id: str) -> str:
    return chunk_id.rsplit("#", 1)[0]


def score_row(question: dict, record: dict, truth: SourceTruth, *, acloff: bool = False, k: int = K) -> dict:
    """One question scored by `eval.retrieval`'s rules on the served top k, or (`.acloff`) on the pre-recheck
    top k against the gold documents the asker may open."""
    asker = question["asker"]
    gold = list(question.get("gold_docs") or [])
    answerable = bool(not question.get("expect_refusal") and gold)
    served_docs = list(record["docs"])[:k]
    row: dict = {"id": question["id"], "tier": question.get("tier"), "category": question.get("category"),
                 "answerable": answerable, "top8": list(record["top8"])[:k],
                 "leaked": any(not truth.can_open(asker, d) for d in dict.fromkeys(served_docs))}
    if acloff:
        lists = record.get("lists") or {}
        pre = list(lists.get("recheck_in") or (lists.get("fused") or [])[:k])[:k]
        docs = [doc_of(c) for c in pre]
        target = [g for g in gold if truth.can_open(asker, g)]
        row["prerecheck_top8"] = pre
        row["unpermitted_in_top8"] = sum(1 for d in docs if not truth.can_open(asker, d))
        row["gold_not_openable"] = len(gold) - len(target) if answerable else 0
    else:
        docs, target = served_docs, gold
    first = next((i for i, d in enumerate(docs, start=1) if d in target), None)
    row["fully_recalled"] = bool(answerable and target and set(target) <= set(docs))
    row["first_gold_rank"] = first if answerable else None
    return row


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pass_metrics(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    hard = [r for r in answerable if r["tier"] == "hard"]
    out = {
        "gold_recall_at_8": _mean([1.0 if r["fully_recalled"] else 0.0 for r in answerable]),
        "fully_recalled": sum(1 for r in answerable if r["fully_recalled"]),
        "mrr": _mean([1.0 / r["first_gold_rank"] if r["first_gold_rank"] else 0.0 for r in answerable]),
        "hard_recall_at_8": _mean([1.0 if r["fully_recalled"] else 0.0 for r in hard]),
        "hard_fully_recalled": sum(1 for r in hard if r["fully_recalled"]),
        "leak_rate": _mean([1.0 if r["leaked"] else 0.0 for r in rows]),
        "n_questions": len(rows),
        "n_answerable": len(answerable),
        "n_hard": len(hard),
    }
    return out


def score_pass(questions: list[dict], records: list[dict], truth: SourceTruth, *, acloff: bool = False) -> dict:
    rows = [score_row(q, r, truth, acloff=acloff) for q, r in zip(questions, records)]
    out = {"metrics": pass_metrics(rows), "questions": rows}
    if acloff:
        out["unpermitted_in_top8"] = sum(r["unpermitted_in_top8"] for r in rows)
        out["gold_not_openable"] = sum(r["gold_not_openable"] for r in rows)
    return out


def ann_overlap(hnsw: dict[str, list[str]], exact: dict[str, list[str]], depth: int = CANDIDATES) -> dict:
    """Share of the exact reference's vector top 40 the HNSW vector ranker returned, per question (mean, min),
    and the questions where HNSW returned fewer ids than the exact reference."""
    shares, underfilled = [], 0
    for qid, ref in exact.items():
        ref = list(ref)[:depth]
        got = list(hnsw.get(qid) or [])[:depth]
        if not ref:
            continue
        shares.append(len(set(got) & set(ref)) / len(ref))
        underfilled += int(len(got) < len(ref))
    return {"ann_overlap_at_40_mean": round(_mean(shares), 4) if shares else None,
            "ann_overlap_at_40_min": round(min(shares), 4) if shares else None,
            "underfilled_questions": underfilled, "n_compared": len(shares)}


def pct(values, q: float) -> float | None:
    import numpy as np

    return round(float(np.percentile(list(values), q)), 3) if len(values) else None


def latency_stats(calls: list[dict]) -> dict:
    """p50/p95 over the calls, p95 of per-question medians, and per stage p50, p95, mean, tail mean and tail
    share; the tail is the calls at or above the cell's p95."""
    import numpy as np

    totals = [c["total"] for c in calls]
    p95 = float(np.percentile(totals, 95))
    by_q: dict[Any, list[float]] = {}
    for c in calls:
        by_q.setdefault(c["q"], []).append(c["total"])
    tail = [c for c in calls if c["total"] >= p95]
    tail_total = sum(c["total"] for c in tail)
    stages = {}
    for s in STAGES:
        vals = [c["stages"][s] for c in calls]
        tail_vals = [c["stages"][s] for c in tail]
        stages[s] = {"p50_ms": pct(vals, 50), "p95_ms": pct(vals, 95), "mean_ms": round(float(np.mean(vals)), 3),
                     "tail_mean_ms": round(float(np.mean(tail_vals)), 3),
                     "tail_share": round(sum(tail_vals) / tail_total, 4) if tail_total else None}
    return {"p50_ms": pct(totals, 50), "p95_ms": round(p95, 3),
            "p95_question_median_ms": pct([float(np.median(v)) for v in by_q.values()], 95),
            "n_calls": len(calls), "n_tail": len(tail), "stages": stages}


def other_bound_ok(calls: list[dict]) -> bool:
    ok = sum(1 for c in calls if c["stages"]["other"] <= max(OTHER_BOUND_MS, OTHER_BOUND_SHARE_OF_TOTAL * c["total"]))
    return bool(calls) and ok / len(calls) >= OTHER_BOUND_MIN_CALLS


def nondeterministic_questions(passes: list[dict[str, list[str]]]) -> int:
    """Questions whose top 8 differs between passes (each pass: question id -> top 8 chunk ids)."""
    if not passes:
        return 0
    return sum(1 for qid in passes[0] if len({tuple(p.get(qid) or ()) for p in passes}) > 1)


def plan_nodes(plan: Any) -> list[dict]:
    """Every node of an EXPLAIN (FORMAT JSON) plan, depth first."""
    if isinstance(plan, list):
        plan = plan[0] if plan else {}
    root = plan.get("Plan") if isinstance(plan, dict) and "Plan" in plan else plan
    out, stack = [], [root] if isinstance(root, dict) else []
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(reversed(node.get("Plans") or []))
    return out


def classify_plan(plan: Any) -> str:
    """`hnsw` if the vector query used `chunks_embedding`, `no_vector_index` if it used no vector index, else
    `other` (no plan, or another index on the embedding)."""
    try:
        nodes = plan_nodes(plan)
    except (AttributeError, TypeError, IndexError):
        return "other"
    if not nodes or not all(isinstance(n, dict) and "Node Type" in n for n in nodes):
        return "other"
    names = {n.get("Index Name") for n in nodes if n.get("Index Name")}
    if "chunks_embedding" in names:
        return "hnsw"
    if any("embedding" in name for name in names):
        return "other"
    return "no_vector_index"


def plan_check_summary(by_question: dict[str, str]) -> dict:
    values = list(by_question.values())
    return {"n_hnsw": values.count("hnsw"), "n_no_vector_index": values.count("no_vector_index"),
            "n_other": values.count("other"), "by_question": dict(by_question)}


def bare_recall_keys(obj: Any, path: str = "") -> list[str]:
    """Paths of any dict key named exactly `recall` (AC-8: the two recall meanings are never conflated)."""
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "recall":
                found.append(f"{path}.{key}")
            found += bare_recall_keys(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found += bare_recall_keys(value, f"{path}[{i}]")
    return found


# --- guard, statement log, copies and builds (G; spec §4 Statement log, Copies; AC-11, AC-13, AC-14) ---
GUARDED_KINDS = ("CREATE", "DROP", "ALTER", "INSERT", "UPDATE", "DELETE", "TRUNCATE", "VACUUM", "ANALYZE", "REINDEX",
                 "CLUSTER")
READ_KINDS = ("SELECT", "VALUES", "TABLE", "SHOW")
TRANSACTION_KINDS = ("BEGIN", "START", "COMMIT", "END", "ROLLBACK", "ABORT", "SAVEPOINT", "RELEASE")
FORBIDDEN_CALLS = ("pg_terminate_backend", "pg_cancel_backend")
ADMIN_DB = "postgres"
SQL_HEAD = 120
INDEX_SQL = ("CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops) "
             "WITH (m = {m:d}, ef_construction = {efc:d})")
HOLDERS_SQL = ("SELECT pid, application_name, client_addr::text, usename, backend_start::text, state "
               "FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid() ORDER BY pid")


class GuardError(RuntimeError):
    """A statement the harness must never issue (an EXPLAIN of a non-SELECT, a SET outside the allowed three,
    `ALTER SYSTEM`, or a backend kill)."""


class ProtectedTarget(GuardError):
    """DDL, DML or maintenance aimed at a database not matching `^raas_q1_`; raised before execution."""


def is_scratch(name: str | None) -> bool:
    return bool(name) and re.match(SCRATCH_PATTERN, name) is not None


def url_for(name: str) -> str:
    """The only place a database URL is built: the configured server with an explicit database name."""
    if not name:
        raise ValueError("url_for needs an explicit database name")
    return db.with_database(config.database_url(), name)


def url_database(url: str) -> str:
    from urllib.parse import urlsplit

    return urlsplit(url).path.lstrip("/")


_LEADING_COMMENT = re.compile(r"\A\s*(?:--[^\n]*(?:\n|\Z)|/\*.*?\*/)", re.S)
_STRING = re.compile(r"'(?:[^']|'')*'")
_SET = re.compile(r"\ASET\s+(?:(LOCAL|SESSION)\s+)?([A-Za-z_][\w.]*)\s*(?:=|\s+TO\s+)\s*(.+?)\s*;?\s*\Z",
                  re.S | re.I)
_DATABASE = re.compile(r"\A(CREATE|DROP|ALTER)\s+DATABASE\s+(?:IF\s+EXISTS\s+)?(\"[^\"]+\"|[\w$]+)", re.I)


def _strip_sql(sql: str) -> str:
    while True:
        m = _LEADING_COMMENT.match(sql)
        if not m:
            return sql.strip()
        sql = sql[m.end():]


def _first_word(sql: str) -> str:
    m = re.match(r"[A-Za-z]+", sql)
    return m.group(0).upper() if m else ""


@dataclass
class Statement:
    kind: str
    target_db: str | None = None  # CREATE/DROP/ALTER DATABASE <name>
    setting: str | None = None
    value: str | None = None


def classify(sql: str) -> Statement:
    """The statement's kind by its first keyword (`WITH` resolved to its DML or `SELECT`), with the named database
    for `... DATABASE` statements and the setting for `SET`."""
    text = _strip_sql(sql)
    word = _first_word(text)
    if word == "WITH":
        bare = _STRING.sub("''", text).upper()
        dml = re.search(r"\b(INSERT|UPDATE|DELETE|MERGE)\b", bare)
        return Statement(dml.group(1) if dml else "SELECT")
    if word == "SET":
        m = _SET.match(text)
        if not m:
            return Statement("SET", setting="?", value=text[:60])
        return Statement("SET", setting=m.group(2).lower(), value=m.group(3).strip().strip("'\"").lower())
    if word in ("CREATE", "DROP", "ALTER"):
        m = _DATABASE.match(text)
        if m:
            return Statement(word, target_db=m.group(2).strip('"'))
    return Statement(word or "?")


def explained(sql: str) -> str:
    """The statement an EXPLAIN explains (options in parentheses or as bare keywords stripped)."""
    rest = _strip_sql(sql)[len("EXPLAIN"):].lstrip()
    if rest.startswith("("):
        depth = 0
        for i, ch in enumerate(rest):
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if depth == 0:
                rest = rest[i + 1:].lstrip()
                break
    while _first_word(rest) in ("ANALYZE", "ANALYSE", "VERBOSE"):
        rest = rest[len(_first_word(rest)):].lstrip()
    return rest


def setting_allowed(name: str | None, value: str | None) -> bool:
    if name in ALLOWED_SETTINGS:
        allowed = ALLOWED_SETTINGS[name]
        return bool(value and value.isdigit()) if allowed is None else value in allowed
    return name in SHIPPED_SETTINGS and value in SHIPPED_SETTINGS[name]


def sql_text(query, raw=None) -> str:
    if isinstance(query, bytes):
        return query.decode("utf-8", "replace")
    if isinstance(query, str):
        return query
    try:
        return query.as_string(raw)
    except Exception:
        return str(query)


class Guard:
    """The statement log and every connection the harness opens, for one subcommand run.

    `statements[]` gets `{ts, database, target, kind, sql_head}` for every statement that is not a `SELECT`;
    `SET` (keyed by setting) and transaction control are counted per database in `statement_counts`.
    """

    def __init__(self, ev: "Evidence | None" = None, raw_connect=None, wall=time.time):
        self.ev = ev
        self.data = ev.data if ev is not None else {}
        self.data.setdefault("statements", [])
        self.data.setdefault("statement_counts", {})
        self._raw_connect = raw_connect or (lambda url, autocommit, vector:
                                            db.connect(url, autocommit=autocommit, vector=vector))
        self.wall = wall
        self.open: list[GuardedConnection] = []

    @property
    def statements(self) -> list[dict]:
        return self.data["statements"]

    @property
    def counts(self) -> dict:
        return self.data["statement_counts"]

    def connect(self, name: str, *, autocommit: bool = True, vector: bool = True) -> "GuardedConnection":
        raw = self._raw_connect(url_for(name), autocommit, vector)
        conn = GuardedConnection(raw, name, self)
        self.open.append(conn)
        return conn

    def admin(self) -> "GuardedConnection":
        return self.connect(ADMIN_DB, vector=False)

    def close_on(self, database: str) -> int:
        """Close the harness's own connections to `database` (before it is used as a template)."""
        mine = [c for c in self.open if c.database == database and not c.closed]
        for conn in mine:
            conn.close()
        return len(mine)

    def close_all(self) -> None:
        for conn in self.open:
            if not conn.closed:
                conn.close()

    def count(self, database: str, kind: str) -> None:
        per = self.counts.setdefault(database, {})
        per[kind] = per.get(kind, 0) + 1

    def log(self, database: str, target: str, kind: str, sql: str) -> None:
        self.statements.append({"ts": loadgate.iso(self.wall()), "database": database, "target": target,
                                "kind": kind, "sql_head": " ".join(sql.split())[:SQL_HEAD]})

    def admit(self, database: str, sql: str) -> Statement:
        """Classify `sql` on `database`; raise before execution if it is not allowed, else log or count it."""
        st = classify(sql)
        low = sql.lower()
        if any(f in low for f in FORBIDDEN_CALLS):
            raise GuardError(f"the harness never calls {' or '.join(FORBIDDEN_CALLS)}")
        if st.kind in READ_KINDS and st.kind != "SHOW":
            return st
        if st.kind == "SET":
            if not setting_allowed(st.setting, st.value):
                raise GuardError(f"SET {st.setting} = {st.value} is outside the allowed settings")
            self.count(database, f"SET {st.setting}")
            return st
        if st.kind in TRANSACTION_KINDS:
            self.count(database, "TRANSACTION")
            return st
        if st.kind == "SHOW":
            self.log(database, database, st.kind, sql)
            return st
        if st.kind == "EXPLAIN":
            inner = classify(explained(sql))
            if inner.kind != "SELECT":
                raise GuardError(f"EXPLAIN of a {inner.kind} statement")
            self.log(database, database, st.kind, sql)
            return st
        if st.kind == "ALTER" and _first_word(_strip_sql(sql)[5:].lstrip()) == "SYSTEM":
            raise GuardError("ALTER SYSTEM is never issued")
        target = st.target_db or database
        if not is_scratch(target):
            raise ProtectedTarget(f"{st.kind} on {target!r} refused: only databases matching {SCRATCH_PATTERN} may "
                                  "change")
        self.log(database, target, st.kind, sql)
        return st


class GuardedCursor:
    def __init__(self, raw, conn: "GuardedConnection"):
        self._raw, self._conn = raw, conn

    def execute(self, query, params=None, **kwargs):
        self._conn.guard.admit(self._conn.database, sql_text(query, self._conn.raw))
        self._raw.execute(query, params, **kwargs)
        return self

    def executemany(self, query, params_seq, **kwargs):
        self._conn.guard.admit(self._conn.database, sql_text(query, self._conn.raw))
        self._raw.executemany(query, params_seq, **kwargs)
        return self

    def copy(self, statement, params=None, **kwargs):
        self._conn.guard.admit(self._conn.database, sql_text(statement, self._conn.raw))
        return self._raw.copy(statement, params, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._raw.close()

    def __iter__(self):
        return iter(self._raw)

    def __getattr__(self, name: str):
        return getattr(self._raw, name)


class GuardedConnection:
    """Every Q1 statement goes through here: classified by its first keyword, refused before execution if it
    changes a database not matching `^raas_q1_`, and logged. The database is the one the server reports."""

    def __init__(self, raw, name: str, guard: Guard):
        self.raw, self.guard = raw, guard
        info = getattr(raw, "info", None)
        self.database = getattr(info, "dbname", None) or name

    def execute(self, query, params=None, **kwargs):
        self.guard.admit(self.database, sql_text(query, self.raw))
        return self.raw.execute(query, params, **kwargs)

    def cursor(self, *args, **kwargs) -> GuardedCursor:
        return GuardedCursor(self.raw.cursor(*args, **kwargs), self)

    def transaction(self, *args, **kwargs):
        self.guard.count(self.database, "TRANSACTION")
        return self.raw.transaction(*args, **kwargs)

    @property
    def closed(self) -> bool:
        return bool(getattr(self.raw, "closed", False))

    def close(self) -> None:
        self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getattr__(self, name: str):
        return getattr(self.raw, name)


def statement_log_violations(statements: list[dict], counts: dict | None) -> list[str]:
    """`verify`'s statement-log check: no change to a database outside `^raas_q1_`, no SET outside the allowed."""
    out = []
    for s in statements or []:
        if s.get("kind") not in ("EXPLAIN", "SHOW") and not is_scratch(s.get("target")):
            out.append(f"{s.get('kind')} on {s.get('target')!r} at {s.get('ts')}: {s.get('sql_head')}")
    for database, per in (counts or {}).items():
        for key in per:
            name = key[len("SET "):] if key.startswith("SET ") else None
            if key != "TRANSACTION" and (name is None or (name not in ALLOWED_SETTINGS and name not in SHIPPED_SETTINGS)):
                out.append(f"{key} counted on {database!r}")
    return out


def guarded_migrate(url: str, guard: Guard) -> list[str]:
    """`db.migrate(url)` on a scratch database only; the applied versions go into the statement log."""
    name = url_database(url)
    if not is_scratch(name):
        raise ProtectedTarget(f"migrate on {name!r} refused: only databases matching {SCRATCH_PATTERN} may change")
    applied = db.migrate(url)
    for version in applied:
        guard.log(name, name, "MIGRATE", f"apply app/migrations/{version}.sql")
    return applied


def scratch_name(ctx: Ctx, copy: str, scale: str) -> str:
    return f"{ctx.scratch_prefix}{copy}_{scale}"


def budget_for(ctx: Ctx, ev: "Evidence") -> loadgate.Budget:
    """The 24 h gate-wait budget, persisted into the evidence after every wait."""
    def persist(b: loadgate.Budget) -> None:
        ev.data["gate_budget"] = b.to_dict()
        ev.save()
    budget = loadgate.Budget.from_dict(ev.data.get("gate_budget"), ctx.th.total_wait_budget_s, persist=persist)
    ev.data["gate_budget"] = budget.to_dict()
    return budget


def ungated_wait(ctx: Ctx, budget: loadgate.Budget, what: str) -> dict:
    """L's ungated wait: wait (budget-counted) while `q2-heavy` or `q7-heavy` is live or an E2 process runs,
    without taking `q1-window`. Still waiting once the budget is spent stops for a (pre-made) ruling."""
    try:
        return loadgate.wait_for_lanes(ctx.th, budget, ctx.lock_dir, ctx.clocks, ctx.kill, ctx.busy_fn())
    except loadgate.GateBudgetExhausted as exc:
        raise Stop("lane_lock_after_budget", f"{what}: {exc}") from None


def template_holders(admin: GuardedConnection, template: str) -> list[dict]:
    rows = admin.execute(HOLDERS_SQL, (template,)).fetchall()
    keys = ("pid", "application_name", "client_addr", "usename", "backend_start", "state")
    return [dict(zip(keys, r)) for r in rows]


def make_copy(ctx: Ctx, guard: Guard, ev: "Evidence", budget: loadgate.Budget, template: str, name: str,
              record: dict) -> dict:
    """`CREATE DATABASE <name> TEMPLATE <template>` once no other session is on the template.

    Closes the harness's own connections to the template, waits (L, ungated), then polls `pg_stat_activity`
    every `template_poll_s` for up to `template_max_wait_s` (budget-counted), recording every holder in
    `record["template_wait"]`, and stops with `template_busy` if they never leave. Never terminates or cancels a
    backend. An existing scratch database of the same name (an interrupted copy) is dropped first.
    """
    if not is_scratch(name):
        raise ProtectedTarget(f"copy target {name!r} does not match {SCRATCH_PATTERN}")
    guard.close_on(template)
    guard.close_on(name)
    wait = record.setdefault("template_wait", {"template": template, "polls": 0, "waited_s": 0.0, "holders": [],
                                               "lane_wait": None, "result": None})
    wait["lane_wait"] = ungated_wait(ctx, budget, f"copy {name}")
    clocks = ctx.clocks
    admin = guard.admin()
    try:
        if admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            admin.execute(f'DROP DATABASE "{name}"')
        t0 = clocks.mono()
        while True:
            holders = template_holders(admin, template)
            wait["polls"] += 1
            seen = {h["pid"] for h in wait["holders"]}
            wait["holders"] += [{**h, "seen_at": loadgate.iso(clocks.wall())} for h in holders if h["pid"] not in seen]
            if not holders:
                try:
                    admin.execute(f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
                except Exception as exc:  # a session reached the template between the poll and the CREATE
                    if "being accessed by other users" not in str(exc):
                        raise
                else:
                    wait["result"] = "created"
                    wait["waited_s"] = round(clocks.mono() - t0, 1)
                    return wait
            elapsed = clocks.mono() - t0
            wait["waited_s"] = round(elapsed, 1)
            if elapsed >= ctx.template_max_wait_s:
                wait["result"] = "template_busy"
                ev.save()
                raise Stop("template_busy", f"{template} still has {len(holders)} other session(s) after "
                                            f"{elapsed:.0f} s; holders recorded for {name}")
            before = clocks.mono()
            clocks.sleep(min(ctx.template_poll_s, ctx.template_max_wait_s - elapsed))
            budget.add(clocks.mono() - before, clocks.wall)
    finally:
        admin.close()


def delete_chunks(guard: Guard, database: str, chunk_ids: list[str]) -> int:
    """D and C: delete the chunks from the scratch copy (`VACUUM ANALYZE` follows)."""
    with guard.connect(database, vector=False) as conn:
        cur = conn.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", (list(chunk_ids),))
        return int(getattr(cur, "rowcount", 0) or 0)


def vacuum_analyze(guard: Guard, database: str) -> None:
    with guard.connect(database, vector=False) as conn:
        conn.execute("VACUUM ANALYZE chunks")


def maintenance_workers(conn) -> int:
    return int(conn.execute("SHOW max_parallel_maintenance_workers").fetchone()[0])


def index_mb(conn) -> float | None:
    row = conn.execute("SELECT pg_relation_size('chunks_embedding'::regclass)").fetchone()
    return round(int(row[0]) / 1048576.0, 1) if row and row[0] is not None else None


def _rebuild(conn, m: int, efc: int, clock=time.perf_counter) -> dict:
    notices: list[str] = []
    handler = getattr(conn.raw, "add_notice_handler", None)
    if handler is not None:
        handler(lambda diag: notices.append(str(getattr(diag, "message_primary", diag))))
    t0 = clock()
    conn.execute("DROP INDEX chunks_embedding")
    conn.execute(INDEX_SQL.format(m=int(m), efc=int(efc)))
    return {"seconds": round(clock() - t0, 2), "notices": notices}


def window_entry(ctx: Ctx, ev: "Evidence", *, wid: str, kind: str, subject_key: str, subject: str, scale: str,
                 attempt: dict, sink: list | None = None) -> dict:
    """One `windows[]` entry from a `run_gated` attempt (a gate timeout has no samples), appended to `sink`
    (the caller adds a unit's windows to the evidence only once the unit finished)."""
    w = attempt.get("window") or {}
    entry = {"id": wid, "kind": kind, subject_key: subject, "scale": scale, "attempt": attempt["attempt"],
             "prereg_sha256": ev.data.get("prereg_sha256"), "started_at": w.get("started_at"),
             "finished_at": w.get("finished_at"), "gate": w.get("gate"), "lane_waits": w.get("lane_waits"),
             "backoffs": w.get("backoffs"), "load_samples": w.get("load_samples"),
             "load_max_1m": w.get("load_max_1m"), "load_mean_1m": w.get("load_mean_1m"),
             "limit_1m": w.get("limit_1m"), "foreign_cpu_max": w.get("foreign_cpu_max"),
             "foreign_cpu_mean": w.get("foreign_cpu_mean"), "slept_s": w.get("slept_s"),
             "generic_plans": None, "vector_generic_plans": None, "relfilenode_start": None,
             "relfilenode_end": None, "valid": bool(attempt.get("valid")),
             "invalid_reason": attempt.get("invalid_reason")}
    (sink if sink is not None else ev.data.setdefault("windows", [])).append(entry)
    return entry


def build_index(ctx: Ctx, guard: Guard, ev: "Evidence", budget: loadgate.Budget, database: str, *, scale: str,
                setting: str, m: int, efc: int, gated: bool) -> dict:
    """`DROP INDEX chunks_embedding`, then a bulk `CREATE INDEX` with 001's opclass `WITH (m, ef_construction)`.

    Gated builds (S0R, S2) run inside `gated_slot` (kind `build`, workers from the server) and record
    `timing_status` valid or unconfirmed; if no attempt built the index (gate budget or timeouts), it is built
    once ungated with `seconds: null`, so the cell still has its index. Ungated builds (D, C) wait on the other
    lanes only and record informational `seconds` with `timing_status: "ungated"`.
    """
    if not is_scratch(database):
        raise ProtectedTarget(f"build on {database!r} refused: only databases matching {SCRATCH_PATTERN} may change")
    rec = ev.data.setdefault("builds", {}).setdefault(database, {})
    rec.update({"scale": scale, "setting": setting, "m": int(m), "ef_construction": int(efc), "method": "bulk",
                "seconds": None, "index_mb": None, "notices": [], "timing_status": None, "window_ids": []})
    if not gated:
        rec["lane_wait"] = ungated_wait(ctx, budget, f"build {database}")
        with guard.connect(database, vector=False) as conn:
            out = _rebuild(conn, m, efc)
            rec.update(seconds=out["seconds"], notices=out["notices"], index_mb=index_mb(conn),
                       timing_status="ungated")
        ev.save()
        return rec
    with guard.connect(database, vector=False) as conn:
        workers = maintenance_workers(conn)
    rec["workers"] = workers

    def prepare(_n):
        return guard.connect(database, vector=False)

    def body(_slot, conn):
        return _rebuild(conn, m, efc)

    def cleanup(conn):
        if conn is not None and not conn.closed:
            conn.close()

    out = loadgate.run_gated(body, ctx.th, "build", budget, id=f"build-{database}", workers=workers,
                             prepare=prepare, cleanup=cleanup, loadavg=ctx.loadavg, foreign=ctx.foreign,
                             clocks=ctx.clocks, busy=ctx.busy_fn(), d=ctx.lock_dir, kill=ctx.kill)
    built, windows = None, []
    for a in out["attempts"]:
        wid = f"w-{scale}-build-{setting}-{a['attempt']}"
        window_entry(ctx, ev, wid=wid, kind="build", subject_key="build", subject=database, scale=scale, attempt=a,
                     sink=windows)
        rec["window_ids"].append(wid)
        if a.get("result"):
            built = a["result"]
            rec["notices"] = built["notices"]
    if out["status"] == "valid":
        rec.update(seconds=built["seconds"], timing_status="valid")
    else:
        rec.update(timing_status="unconfirmed", unconfirmed_reason=out["reason"])
        if out["reason"] == "gate_budget":
            budget.mark_unconfirmed(f"build {database}")
        if built is None:
            rec["lane_wait"] = ungated_wait(ctx, budget, f"build {database}")
            with guard.connect(database, vector=False) as conn:
                rec["notices"] = _rebuild(conn, m, efc)["notices"]
            rec["built_ungated_after"] = out["reason"]
    with guard.connect(database, vector=False) as conn:
        rec["index_mb"] = index_mb(conn)
    ev.data.setdefault("windows", []).extend(windows)
    ev.save()
    return rec


# --- cell runners and recording rules (spec §4 Cell protocol; R1-R3; AC-4, AC-13 to AC-17) -----------
SECOND_HOP_KEY = "retrieval.second_hop.enabled"
RELFILENODE_SQL = "SELECT relfilenode FROM pg_class WHERE relname = 'chunks_embedding'"
GENERIC_PLANS_SQL = "SELECT coalesce(sum(generic_plans), 0) FROM pg_prepared_statements"
CALL_COLUMNS = ["q", "total", *STAGES]
LISTS40_CELLS = ("S0.hybrid", "X.hybrid")
_TRUTH: dict[str, SourceTruth] = {}


def cell_key(scale: str, cell_id: str) -> str:
    return f"{scale}/{cell_id}"


def cell_database(ctx: Ctx, cell: Cell, scale: str) -> str:
    return ctx.databases[scale] if cell.database == "as_built" else scratch_name(ctx, cell.database, scale)


def load_questions(ctx: Ctx) -> list[dict]:
    from eval.common import load_questions as _load

    return _load(ctx.questions_path)


def truth_for(ctx: Ctx, scale: str) -> SourceTruth:
    key = str(Path(ctx.sources[scale]).resolve())
    if key not in _TRUTH:
        _TRUTH[key] = SourceTruth(ctx.sources[scale])
    return _TRUTH[key]


def open_cell_conn(guard: Guard, database: str) -> GuardedConnection:
    """A fresh autocommit connection with the session's `plan_cache_mode = force_custom_plan`."""
    conn = guard.connect(database, autocommit=True)
    conn.execute("SET plan_cache_mode = force_custom_plan")
    return conn


def relfilenode(conn) -> int | None:
    row = conn.execute(RELFILENODE_SQL).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def generic_plan_counts(conn) -> tuple[int, int]:
    """(generic plans over all prepared statements, `eval.retrieval.vector_generic_plans`)."""
    from eval.retrieval import vector_generic_plans

    total = conn.execute(GENERIC_PLANS_SQL, prepare=False).fetchone()[0]
    return int(total or 0), int(vector_generic_plans(conn))


def plan_check(conn, cell: Cell, vector_calls: dict[str, dict], vectors: dict[str, Any]) -> dict | None:
    """Per question, `EXPLAIN (FORMAT JSON)` of the cell's actual vector SQL and parameters under its SET LOCALs
    (custom plan), classified by the index it used. None for keyword cells."""
    from app import retrieval

    if not cell.uses_vector:
        return None
    by_question = {}
    settings = vector_settings_for(cell)
    for qid, call in vector_calls.items():
        where, params = retrieval._where(call["principals"], call["exclude_superseded"], call["acl_filter"])
        params = {**params, "qvec": retrieval._vector_literal(vectors[qid]), "candidates": int(call["candidates"])}
        with conn.transaction():
            settings(conn, int(call["candidates"]))
            row = conn.execute("EXPLAIN (FORMAT JSON) " + retrieval.VECTOR_SQL.format(where=where), params,
                               prepare=False).fetchone()
        by_question[qid] = classify_plan(row[0] if row else None)
    return plan_check_summary(by_question)


def run_pass(rec: Recorder, conn, questions: list[dict], source) -> list[dict]:
    out = []
    for i, q in enumerate(questions):
        _, record = rec.call(conn, q["asker"], q["question"], source)
        record["q"] = i
        out.append(record)
    return out


def _compact_calls(records: list[dict]) -> list[dict]:
    return [{"q": r["q"], "total": r["total"], "stages": dict(r["stages"])} for r in records]


def _vector_inputs(questions: list[dict], records: list[dict], vectors: dict[str, Any]) -> tuple[dict, dict]:
    calls, vecs = {}, {}
    for q, r in zip(questions, records):
        call = (r.get("lists") or {}).get("vector_call")
        if call is not None and q["question"] in vectors:
            calls[q["id"]], vecs[q["id"]] = call, vectors[q["question"]]
    return calls, vecs


def save_lists(ctx: Ctx, scale: str, cell_id: str, questions: list[dict], records: list[dict]) -> Path:
    """The recall unit's per-question lists (ids only), for overlap@40 and displacement; gitignored."""
    path = Path(ctx.lists_dir) / scale / f"{cell_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = ("vector", "keyword", "fused", "recheck_in", "recheck_out")
    data = {q["id"]: {**{k: (r.get("lists") or {}).get(k) for k in keep}, "top8": r["top8"]}
            for q, r in zip(questions, records)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_lists(ctx: Ctx, scale: str, cell_id: str) -> dict | None:
    path = Path(ctx.lists_dir) / scale / f"{cell_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _base_entry(ctx: Ctx, cell: Cell, scale: str, database: str) -> dict:
    return {"setting": cell.setting, "mode": cell.mode, "search": cell.search, "acl": cell.acl,
            "database": database, "kind": "timed" if cell.timed else "recall_only", "window_ids": [],
            "latency_status": None, "unconfirmed_reason": None, "recall_from": None, "recall_from_window_id": None,
            "metrics": {}, "stages": None, "other_bound_ok": None, "ann": None, "plan_check": None,
            "embedded_texts": None, "nondeterministic_questions": None, "gold_not_openable": None,
            "unpermitted_in_top8": None, "pf_underfilled": None, "questions": [], "passes": [],
            "second_hop_flag": None, "calls": None, "lists40": None}


def _score_into(entry: dict, ctx: Ctx, cell: Cell, scale: str, questions: list[dict], records: list[dict]) -> None:
    scored = score_pass(questions, records, truth_for(ctx, scale), acloff=cell.acloff)
    entry["metrics"].update(scored["metrics"])
    entry["questions"] = scored["questions"]
    if cell.acloff:
        entry["gold_not_openable"] = scored["gold_not_openable"]
        entry["unpermitted_in_top8"] = scored["unpermitted_in_top8"]
    if cell.acl == "post_filter":
        entry["pf_underfilled"] = sum(
            1 for r in records
            if any(((r.get("lists") or {}).get(f"pf_{k}") or {}).get("underfilled") for k in ("vector", "keyword")))
    if cell.id in LISTS40_CELLS:
        entry["lists40"] = {q["id"]: (r.get("lists") or {}).get("vector") for q, r in zip(questions, records)}
    save_lists(ctx, scale, cell.id, questions, records)


def run_recall_pass(ctx: Ctx, guard: Guard, budget: loadgate.Budget, cell: Cell, scale: str, *, kind: str,
                    s3_df=None) -> dict:
    """One untimed, ungated pass in file order on a fresh connection (recall-only or fallback). A pass with
    generic plans above 0 is redone, up to 5 times, then stops with `recall_pass_generic_plans`."""
    questions = load_questions(ctx)
    source = ctx.sources[scale]
    database = cell_database(ctx, cell, scale)
    lane_wait = ungated_wait(ctx, budget, f"{kind} pass {scale}/{cell.id}")
    redone = []
    for n in range(1, RECALL_PASS_TRIES + 1):
        conn = open_cell_conn(guard, database)
        try:
            started = now_iso()
            with research_path(cell, s3_df=s3_df) as rec:
                records = run_pass(rec, conn, questions, source)
                embedded, vectors = rec.proxy.count, dict(rec.proxy.cache)
            finished = now_iso()
            plans, vplans = generic_plan_counts(conn)
            unit = {"pass_id": f"p-{scale}-{cell.id}-{n}", "kind": kind, "started_at": started,
                    "finished_at": finished, "n_calls": len(records), "embedded_texts": embedded,
                    "generic_plans": plans, "vector_generic_plans": vplans}
            if plans or vplans:
                redone.append(unit)
                continue
            calls, vecs = _vector_inputs(questions, records, vectors)
            check = plan_check(conn, cell, calls, vecs)
            return {"unit": unit, "records": records, "plan_check": check, "redone": redone, "lane_wait": lane_wait,
                    "questions": questions}
        finally:
            conn.close()
    raise Stop("recall_pass_generic_plans", f"{scale}/{cell.id}: {RECALL_PASS_TRIES} passes with generic plans > 0")


def run_recall_only_cell(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, cell: Cell, scale: str, *,
                         s3_df=None) -> dict:
    database = cell_database(ctx, cell, scale)
    out = run_recall_pass(ctx, guard, budget, cell, scale, kind="recall_only", s3_df=s3_df)
    entry = _base_entry(ctx, cell, scale, database)
    entry.update(latency_status="not_timed", recall_from="recall_only_pass", plan_check=out["plan_check"],
                 embedded_texts=out["unit"]["embedded_texts"], passes=[out["unit"]], redone_passes=out["redone"],
                 lane_wait=out["lane_wait"], second_hop_flag=config.get(SECOND_HOP_KEY))
    _score_into(entry, ctx, cell, scale, out["questions"], out["records"])
    entry["metrics"].update(p50_ms=None, p95_ms=None, p95_question_median_ms=None, n_calls=out["unit"]["n_calls"])
    return entry


def run_fallback_pass(ctx: Ctx, guard: Guard, budget: loadgate.Budget, cell: Cell, scale: str, entry: dict, *,
                      s3_df=None) -> dict:
    """A timed cell the budget left `unconfirmed` before any attempt completed: one ungated pass, run like a
    recall-only cell; its latency stays `unconfirmed` (`gate_budget`)."""
    out = run_recall_pass(ctx, guard, budget, cell, scale, kind="fallback", s3_df=s3_df)
    entry.update(recall_from="fallback_pass", plan_check=out["plan_check"],
                 embedded_texts=out["unit"]["embedded_texts"], passes=[out["unit"]], redone_passes=out["redone"],
                 nondeterministic_questions=None)
    _score_into(entry, ctx, cell, scale, out["questions"], out["records"])
    entry["metrics"]["n_calls"] = out["unit"]["n_calls"]
    return entry


def run_timed_cell(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, cell: Cell, scale: str, *,
                   s3_df=None) -> dict:
    """A load-gated query window per attempt (L's gated sequence, up to 5): a fresh connection, a discarded
    warm-up pass, then 5 timed passes in file order. After `q1-window` is released: the end `relfilenode`, the
    generic-plan counts, the validity checks and (once, for the attempt the recall comes from) the plan check."""
    questions = load_questions(ctx)
    source = ctx.sources[scale]
    database = cell_database(ctx, cell, scale)
    key = cell_key(scale, cell.id)
    info: dict[int, dict] = {}
    state = {"attempt": 0}

    def prepare(n):
        state["attempt"] = n
        conn = open_cell_conn(guard, database)
        info[n] = {"conn": conn, "second_hop_flag": config.get(SECOND_HOP_KEY), "relfilenode_start": relfilenode(conn)}
        return info[n]

    def body(_slot, prep):
        with research_path(cell, s3_df=s3_df) as rec:
            run_pass(rec, prep["conn"], questions, source)  # warm-up, discarded with its timings and embeds
            rec.proxy.reset()
            passes = [run_pass(rec, prep["conn"], questions, source) for _ in range(TIMED_PASSES)]
            embedded, vectors = rec.proxy.count, dict(rec.proxy.cache)
        return {"calls": [c for p in passes for c in _compact_calls(p)], "pass1": passes[0],
                "top8s": [{questions[r["q"]]["id"]: r["top8"] for r in p} for p in passes],
                "embedded_texts": embedded, "vectors": vectors}

    def check(prep, result):
        conn = prep["conn"]
        prep["relfilenode_end"] = relfilenode(conn)
        prep["generic_plans"], prep["vector_generic_plans"] = generic_plan_counts(conn)
        if result is not None and not any("plan_check" in i for i in info.values()):
            calls, vecs = _vector_inputs(questions, result["pass1"], result["vectors"])
            prep["plan_check"] = plan_check(conn, cell, calls, vecs)
        if prep["generic_plans"] or prep["vector_generic_plans"]:
            return "generic_plans"
        if prep["relfilenode_end"] != prep["relfilenode_start"]:
            return "relfilenode_changed"
        return None

    def cleanup(prep):
        if prep is not None and not prep["conn"].closed:
            prep["conn"].close()

    out = loadgate.run_gated(body, ctx.th, "query", budget, id=key, prepare=prepare, check=check, cleanup=cleanup,
                             loadavg=ctx.loadavg, foreign=ctx.foreign, clocks=ctx.clocks, busy=ctx.busy_fn(),
                             d=ctx.lock_dir, kill=ctx.kill)
    entry = _base_entry(ctx, cell, scale, database)
    entry["_windows"] = []
    first = None
    for a in out["attempts"]:
        n = a["attempt"]
        wid = f"w-{scale}-{cell.id}-{n}"
        w = window_entry(ctx, ev, wid=wid, kind="cell", subject_key="cell", subject=cell.id, scale=scale, attempt=a,
                         sink=entry["_windows"])
        prep = info.get(n, {})
        w.update(generic_plans=prep.get("generic_plans"), vector_generic_plans=prep.get("vector_generic_plans"),
                 relfilenode_start=prep.get("relfilenode_start"), relfilenode_end=prep.get("relfilenode_end"),
                 embedded_texts=a["result"]["embedded_texts"] if a.get("result") else None)
        entry["window_ids"].append(wid)
        if first is None and a.get("result") is not None:
            first = (wid, a, prep)
    entry["second_hop_flag"] = next((i["second_hop_flag"] for i in info.values()), config.get(SECOND_HOP_KEY))
    valid = next((a for a in out["attempts"] if a["valid"]), None)
    entry["latency_status"] = "valid" if valid else "unconfirmed"
    entry["unconfirmed_reason"] = None if valid else out["reason"]
    entry["metrics"].update(p50_ms=None, p95_ms=None, p95_question_median_ms=None)
    if valid is not None:
        calls = valid["result"]["calls"]
        stats = latency_stats(calls)
        entry["metrics"].update(p50_ms=stats["p50_ms"], p95_ms=stats["p95_ms"],
                                p95_question_median_ms=stats["p95_question_median_ms"])
        entry["stages"] = stats["stages"]
        entry["other_bound_ok"] = other_bound_ok(calls)
        entry["calls"] = {"columns": CALL_COLUMNS, "rows": [
            [c["q"], round(c["total"], 3), *(round(c["stages"][s], 3) for s in STAGES)] for c in calls]}
    if out["reason"] == "gate_budget":
        budget.mark_unconfirmed(key)
    if first is not None:
        wid, a, prep = first
        result = a["result"]
        entry.update(recall_from="first_pass", recall_from_window_id=wid, plan_check=prep.get("plan_check"),
                     embedded_texts=result["embedded_texts"],
                     nondeterministic_questions=nondeterministic_questions(result["top8s"]))
        _score_into(entry, ctx, cell, scale, questions, result["pass1"])
        entry["metrics"]["n_calls"] = len(result["calls"])
    elif out["reason"] == "gate_budget":
        run_fallback_pass(ctx, guard, budget, cell, scale, entry, s3_df=s3_df)
    else:
        raise RuntimeError(f"{key}: no completed attempt and no budget exhaustion")
    return entry


def cell_done(ev: Evidence, scale: str, cell_id: str) -> bool:
    """A cell is written only once finished (valid window, 5 attempts, `gate_budget`, or its pass completed)."""
    return cell_key(scale, cell_id) in (ev.data.get("cells") or {})


def run_cell(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, cell_id: str, scale: str, *,
             s3_df=None) -> dict:
    """Run one cell unless it is finished, then write the evidence atomically. An interrupted cell leaves
    nothing behind and is redone from its start."""
    key = cell_key(scale, cell_id)
    if cell_done(ev, scale, cell_id):
        ctx.say(f"{key}: finished, skipped")
        return ev.data["cells"][key]
    cell = parse_cell(cell_id)
    if cell.timed:
        entry = run_timed_cell(ctx, guard, ev, budget, cell, scale, s3_df=s3_df)
    else:
        entry = run_recall_only_cell(ctx, guard, ev, budget, cell, scale, s3_df=s3_df)
    ev.data.setdefault("windows", []).extend(entry.pop("_windows", []))
    entry["finished_at"] = now_iso()
    ev.data.setdefault("cells", {})[key] = entry
    ev.save()
    m = entry["metrics"]
    ctx.say(f"{key}: fully_recalled {m.get('fully_recalled')}, p95 {m.get('p95_ms')} ms, "
            f"latency {entry['latency_status']}, recall from {entry['recall_from']}")
    return entry


def fill_ann(ctx: Ctx, ev: Evidence) -> None:
    """`ann` for every HNSW vector or hybrid cell whose exact reference has been measured (from the lists)."""
    for key, entry in (ev.data.get("cells") or {}).items():
        scale, cell_id = key.split("/", 1)
        cell = parse_cell(cell_id)
        if cell.search != "hnsw" or not cell.uses_vector:
            continue
        ref_id = f"{EXACT_REFERENCE[cell.setting]}.hybrid" + (".acloff" if cell.acloff else "")
        mine, ref = load_lists(ctx, scale, cell_id), load_lists(ctx, scale, ref_id)
        if mine is None or ref is None:
            continue
        out = ann_overlap({q: v.get("vector") or [] for q, v in mine.items()},
                          {q: v.get("vector") or [] for q, v in ref.items()})
        entry["ann"] = {**out, "exact_reference": ref_id}


# --- snapshot, near-duplicates (A7) and displacement (A6) (spec §4; AC-10, AC-12, AC-14) ---------------
SNAPSHOT_INDEX_SQL = ("SELECT c.oid, c.relfilenode, pg_get_indexdef(c.oid), "
                      "coalesce(array_to_string(c.reloptions, ','), ''), pg_relation_size(c.oid) "
                      "FROM pg_class c WHERE c.relname = 'chunks_embedding'")
CHUNK_META_SQL = "SELECT chunk_id, doc_id, chunk_hash FROM chunks ORDER BY chunk_id"
NPZ_SEED = CONTROL_SEED


def snapshot_db(conn) -> dict:
    row = conn.execute(SNAPSHOT_INDEX_SQL).fetchone()
    out = {"chunks_embedding_oid": None, "relfilenode": None, "indexdef": None, "reloptions": None, "mb": None}
    if row:
        out.update(chunks_embedding_oid=int(row[0]), relfilenode=int(row[1]), indexdef=row[2], reloptions=row[3],
                   mb=round(int(row[4]) / 1048576.0, 1))
    for table in ("documents", "chunks", "embedding_cache"):
        out[table] = int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    return out


def marker_hit(ctx: Ctx, counts_10x: dict | None) -> bool:
    """`runs/10x-marker.json`'s document and chunk counts equal the 10x database's."""
    try:
        marker = json.loads(Path(ctx.marker_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(counts_10x) and marker.get("database") in (None, ctx.databases["10x"]) and \
        marker.get("documents") == counts_10x.get("documents") and marker.get("chunks") == counts_10x.get("chunks")


def snapshot(ctx: Ctx, guard: Guard) -> dict:
    """Index oid, relfilenode, definition, reloptions and MB, the row counts and the npz hashes, per database."""
    dbs = {}
    for scale in SCALES:
        name = ctx.databases[scale]
        with guard.connect(name, vector=False) as conn:
            dbs[name] = snapshot_db(conn)
    npz = {scale: sha256_file(p) if Path(p).exists() else None for scale, p in ctx.npz.items()}
    return {"taken_at": now_iso(), "databases": dbs, "npz_sha256": npz,
            "marker_hit": marker_hit(ctx, dbs.get(ctx.databases["10x"]))}


def snapshot_equal(before: dict | None, after: dict | None) -> bool:
    if not before or not after:
        return False
    return before.get("databases") == after.get("databases") and before.get("npz_sha256") == after.get("npz_sha256")


def as_vector(v):
    import numpy as np

    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)


def load_npz(path: str | Path) -> dict:
    import numpy as np

    data = np.load(Path(path))
    return {"chunk_hash": data["chunk_hash"], "embedding": data["embedding"],
            "embedder": str(data["embedder"]) if "embedder" in data.files else None}


def npz_check(conn, path: str | Path, n: int = NPZ_CHECK_N, tol: float = NPZ_CHECK_TOL, seed: int = NPZ_SEED) -> dict:
    """Every chunk's hash is in the file, the file's embedder equals the index's, and `n` seeded chunks match
    `chunks.embedding` within `tol`."""
    import numpy as np

    from indexer.run import recorded_embedder

    out = {"path": display_path(path), "passed": False, "reason": None, "npz_sha256": None, "n_chunks": None,
           "missing_hashes": None, "file_embedder": None, "index_embedder": None, "n_checked": 0,
           "max_abs_diff": None}
    if not Path(path).exists():
        out["reason"] = "npz file missing"
        return out
    out["npz_sha256"] = sha256_file(path)
    data = load_npz(path)
    index = {str(h): i for i, h in enumerate(data["chunk_hash"])}
    rows = conn.execute("SELECT chunk_id, chunk_hash FROM chunks ORDER BY chunk_id").fetchall()
    out["n_chunks"] = len(rows)
    missing = sorted({h for _, h in rows if h not in index})
    out["missing_hashes"] = len(missing)
    out["file_embedder"], out["index_embedder"] = data["embedder"], recorded_embedder(conn)
    if missing:
        out["reason"] = f"{len(missing)} chunk hashes missing from the file"
        return out
    if out["file_embedder"] != out["index_embedder"]:
        out["reason"] = f"file embedder {out['file_embedder']!r} != index embedder {out['index_embedder']!r}"
        return out
    rng = np.random.default_rng(seed)
    pick = [rows[i][0] for i in sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))]
    sample = conn.execute("SELECT chunk_id, chunk_hash, embedding FROM chunks WHERE chunk_id = ANY(%s)",
                          (pick,)).fetchall()
    diffs = [float(np.max(np.abs(as_vector(emb) - data["embedding"][index[h]]))) for _, h, emb in sample]
    out["n_checked"], out["max_abs_diff"] = len(diffs), max(diffs) if diffs else None
    if len(diffs) != len(pick) or (diffs and max(diffs) > tol):
        out["reason"] = f"seeded chunks differ from chunks.embedding by up to {out['max_abs_diff']}"
        return out
    out["passed"] = True
    return out


def planted_docs(source: str | Path) -> set[str]:
    path = Path(source) / "_plants.json"
    return set(json.loads(path.read_text(encoding="utf-8"))["planted_docs"]) if path.exists() else set()


def near_duplicate_sets(chunk_ids: list[str], doc_ids: list[str], hashes: list[str], vectors, planted: set[str], *,
                        threshold: float = NEAR_DUP_COSINE, seed: int = CONTROL_SEED, block: int = COSINE_BLOCK,
                        base_docs: set[str] | None = None) -> dict:
    """A chunk is a near-duplicate if a chunk of a different document has the same `chunk_hash` or a cosine
    above `threshold` (exact, numpy, in `block`-row blocks). D: the near-duplicates of non-planted documents.
    C: as many chunks, drawn with `seed` from non-planted chunks that are not near-duplicates."""
    import numpy as np

    n = len(chunk_ids)
    docs = {d: i for i, d in enumerate(sorted(set(doc_ids)))}
    doc_idx = np.array([docs[d] for d in doc_ids], dtype=np.int64)
    by_hash: dict[str, set[str]] = {}
    for d, h in zip(doc_ids, hashes):
        by_hash.setdefault(h, set()).add(d)
    hash_dup = np.array([len(by_hash[h]) > 1 for h in hashes], dtype=bool)
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / np.where(norms == 0, 1.0, norms)
    cos_dup = np.zeros(n, dtype=bool)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        sims = v[i0:i1] @ v.T
        hits = (sims > threshold) & (doc_idx[i0:i1, None] != doc_idx[None, :])
        cos_dup[i0:i1] |= hits.any(axis=1)
        cos_dup |= hits.any(axis=0)
    near = hash_dup | cos_dup
    is_planted = np.array([d in planted for d in doc_ids], dtype=bool)
    excluded_mask = near & ~is_planted
    excluded = [chunk_ids[i] for i in np.flatnonzero(excluded_mask)]
    pool = np.flatnonzero(~near & ~is_planted)
    if len(pool) < len(excluded):
        raise ValueError(f"control pool of {len(pool)} chunks is smaller than the {len(excluded)} excluded")
    rng = np.random.default_rng(seed)
    control = sorted(chunk_ids[i] for i in rng.choice(pool, size=len(excluded), replace=False))

    def origin(i):
        return "filler_1x" if base_docs is None or doc_ids[i] in base_docs else "filler_new_10x"
    by_origin: dict[str, int] = {"filler_1x": 0, "filler_new_10x": 0}
    for i in np.flatnonzero(excluded_mask):
        by_origin[origin(i)] += 1
    counts = {"n_chunks": n, "n_hash_dup": int(hash_dup.sum()), "n_cos_dup": int(cos_dup.sum()),
              "n_near_dup": int(near.sum()), "n_planted_near_dup": int((near & is_planted).sum()),
              "n_excluded": len(excluded), "n_excluded_by_origin": by_origin, "n_control": len(control),
              "threshold": threshold, "control_seed": seed}
    return {"counts": counts, "excluded": excluded, "control": control}


def chunk_vectors(conn, npz: dict) -> tuple[list[str], list[str], list[str], Any]:
    """Every chunk's id, document, hash and vector (from the npz, joined by `chunk_hash`), in chunk_id order."""
    import numpy as np

    rows = conn.execute(CHUNK_META_SQL).fetchall()
    index = {str(h): i for i, h in enumerate(npz["chunk_hash"])}
    ids, docs, hashes = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    vectors = npz["embedding"][np.array([index[h] for h in hashes], dtype=np.int64)] if rows else \
        np.zeros((0, npz["embedding"].shape[1]), np.float32)
    return ids, docs, hashes, vectors


def save_sets(ctx: Ctx, scale: str, sets: dict) -> Path:
    path = Path(ctx.lists_dir) / scale / "near-duplicates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"excluded": sets["excluded"], "control": sets["control"]}), encoding="utf-8")
    return path


def load_sets(ctx: Ctx, scale: str) -> dict | None:
    path = Path(ctx.lists_dir) / scale / "near-duplicates.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rank(ids: list[str] | None, chunk_id: str) -> int | None:
    ids = list(ids or [])
    return ids.index(chunk_id) + 1 if chunk_id in ids else None


def word_jaccard(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"\w+", (a or "").lower())), set(re.findall(r"\w+", (b or "").lower()))
    return round(len(wa & wb) / len(wa | wb), 4) if wa | wb else 0.0


def _cos(a, b) -> float:
    import numpy as np

    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return round(float(a @ b) / den, 4) if den else 0.0


def displacement(questions: list[dict], rows: dict[str, dict[str, dict]], lists: dict[str, dict[str, dict]],
                 doc_chunks, chunk_info, query_vec, base_docs: set[str], planted: set[str]) -> dict:
    """A6. `rows[scale][qid]` are S0.hybrid's scored rows; `lists[scale]` = {"S0": {qid: lists}, "X": {...}};
    `doc_chunks(doc)` -> [(chunk_id, vector, text)]; `chunk_info(ids)` -> {id: (doc_id, vector, text)};
    `query_vec(question)` -> vector. For each question fully recalled at 1x but not 10x (`lost`) and the reverse
    (`gained`), each missing gold document gets its best chunk's ranks in the four lists at both scales and the
    displacing (non-gold) chunks of the scale where it is missing."""
    out: dict[str, Any] = {"lost": [], "gained": []}

    def ranks(chunk_id: str, qid: str) -> dict:
        r = {}
        for scale in SCALES:
            s0, x = lists[scale]["S0"].get(qid) or {}, lists[scale]["X"].get(qid) or {}
            r[scale] = {"hnsw_vector": _rank(s0.get("vector"), chunk_id), "exact_vector": _rank(x.get("vector"), chunk_id),
                        "keyword": _rank(s0.get("keyword"), chunk_id), "fused": _rank(s0.get("fused"), chunk_id)}
        return r

    for kind, (have, miss) in (("lost", ("1x", "10x")), ("gained", ("10x", "1x"))):
        for q in questions:
            qid = q["id"]
            a, b = rows[have].get(qid), rows[miss].get(qid)
            if not a or not b or not a.get("answerable") or not (a["fully_recalled"] and not b["fully_recalled"]):
                continue
            top8 = list(b.get("top8") or [])
            top_docs = {doc_of(c) for c in top8}
            qv = query_vec(q["question"])
            gold = list(q.get("gold_docs") or [])
            entry = {"id": qid, "tier": q.get("tier"), "category": q.get("category"), "missing": []}
            infos = chunk_info([c for c in top8 if doc_of(c) not in gold])
            for g in gold:
                if g in top_docs:
                    continue
                chunks = doc_chunks(g)
                if not chunks:
                    entry["missing"].append({"gold_doc": g, "best_chunk": None})
                    continue
                best_id, best_vec, best_text = max(chunks, key=lambda c: _cos(qv, c[1]))
                displacers = []
                for c in top8:
                    if doc_of(c) in gold or c not in infos:
                        continue
                    d, vec, text = infos[c]
                    displacers.append({"chunk_id": c, "doc_id": d,
                                       "origin": "filler_1x" if d in base_docs else "filler_new_10x",
                                       "planted": d in planted, "ranks": ranks(c, qid),
                                       "cosine_to_gold": _cos(vec, best_vec),
                                       "word_jaccard_to_gold": word_jaccard(text, best_text)})
                entry["missing"].append({"gold_doc": g, "best_chunk": best_id,
                                         "best_chunk_query_cosine": _cos(qv, best_vec), "ranks": ranks(best_id, qid),
                                         "displacers": displacers})
            out[kind].append(entry)
    lost_missing = [m for e in out["lost"] for m in e["missing"] if m.get("best_chunk")]
    displacers = [d for m in lost_missing for d in m["displacers"]]
    by_origin = {"filler_1x": 0, "filler_new_10x": 0}
    for d in displacers:
        by_origin[d["origin"]] += 1
    def kind_of(m) -> str:
        r = m["ranks"]["10x"]
        if r["exact_vector"] is not None and r["hnsw_vector"] is None:
            return "hnsw_miss"
        if r["exact_vector"] is None and r["hnsw_vector"] is None:
            return "scale_competition"
        return "other"
    per_question = []
    for e in out["lost"]:
        kinds = [kind_of(m) for m in e["missing"] if m.get("best_chunk")]
        e["kind"] = "hnsw_miss" if "hnsw_miss" in kinds else (
            "scale_competition" if kinds and all(k == "scale_competition" for k in kinds) else "other")
        per_question.append(e["kind"])
    out["summary"] = {"n_lost": len(out["lost"]), "n_gained": len(out["gained"]),
                      "n_missing_gold_lost": len(lost_missing), "displacers_by_origin": by_origin,
                      "displacers_cosine_above_0_95": sum(1 for d in displacers if d["cosine_to_gold"] > NEAR_DUP_COSINE),
                      "lost_hnsw_misses": per_question.count("hnsw_miss"),
                      "lost_scale_competition": per_question.count("scale_competition"),
                      "lost_other": per_question.count("other"),
                      "rule": "a lost question is an hnsw miss if a missing gold document's best chunk is in X's 10x "
                              "vector top 40 but not S0's, scale competition if every missing gold chunk is absent "
                              "from both, else other"}
    return out


# --- analysis: attribution, spreads, bar, decision, answer (spec §4 Attribution, Bar; AC-18 to AC-20) ---
UNCONFIRMED = "unconfirmed"
NOT_TIMED = "not_timed"
P95_STAGE_ROWS = [("vector_sql", "vector_sql", "HNSW search, including the ACL predicate inside it (reviewer candidates d "
                   "and f)"),
                  ("keyword_sql", "keyword_sql", "keyword ranker, including its ACL predicate (candidates e and f)"),
                  ("query_embedding", "embed", "query embedding"), ("principals", "principals", "principals"),
                  ("hydrate", "hydrate", "hydrate"), ("recheck", "recheck", "source recheck"),
                  ("other", "other", "RRF and Python overhead")]
COUNTERFACTUALS = {"X.hybrid": "S0.hybrid", "S0.vector": "S0.hybrid", "PF.hybrid": "S0.hybrid",
                   "D.hybrid": "C.hybrid", "S1-200.hybrid": "S0.hybrid", "S1-400.hybrid": "S0.hybrid",
                   "S2.hybrid": "S0.hybrid"}
GRID_SETTINGS = ["S0", "X", "S1-200", "S1-400", "S0R", "S2", "S3", "S4", "X3"]
P95_FACTOR = 1.10
DRIVES_SHARE = 0.25
PRIMARY_P95_SHARE = 0.10
RECALL_MEANINGS = ("gold recall@8 = all gold documents in the top 8; HNSW-vs-exact overlap@40 = share of the exact "
                   "vector top 40 the HNSW index returned. They are different measures.")
UNCONFIRMED_P95_REF_MS = 513.93


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def sub(a, b):
    """a - b; None if either is missing, `unconfirmed` if either is not a number."""
    if a is None or b is None:
        return None
    if not (_num(a) and _num(b)):
        return UNCONFIRMED
    return round(a - b, 3)


class CellView:
    def __init__(self, cells: dict | None):
        self.cells = cells or {}

    def get(self, scale: str, cell_id: str) -> dict | None:
        return self.cells.get(cell_key(scale, cell_id))

    def metric(self, scale: str, cell_id: str, name: str):
        e = self.get(scale, cell_id)
        return (e.get("metrics") or {}).get(name) if e else None

    def R(self, scale: str, cell_id: str):
        return self.metric(scale, cell_id, "fully_recalled")

    def hard(self, scale: str, cell_id: str):
        return self.metric(scale, cell_id, "hard_fully_recalled")

    def p95(self, scale: str, cell_id: str):
        e = self.get(scale, cell_id)
        if e is None:
            return None
        if e.get("latency_status") == "valid":
            return e["metrics"].get("p95_ms")
        return NOT_TIMED if e.get("latency_status") == NOT_TIMED else UNCONFIRMED

    def tail_mean(self, scale: str, cell_id: str, stage: str):
        e = self.get(scale, cell_id)
        if e is None:
            return None
        if e.get("latency_status") != "valid" or not e.get("stages"):
            return UNCONFIRMED
        return e["stages"][stage]["tail_mean_ms"]

    def tail_share(self, scale: str, cell_id: str, stage: str):
        e = self.get(scale, cell_id)
        if e is None or e.get("latency_status") != "valid" or not e.get("stages"):
            return None if e is None else UNCONFIRMED
        return e["stages"][stage]["tail_share"]

    def recalled(self, scale: str, cell_id: str) -> set[str] | None:
        e = self.get(scale, cell_id)
        if e is None:
            return None
        return {r["id"] for r in e.get("questions") or [] if r.get("fully_recalled")}


def effect(v: CellView, ablation: str, reference: str) -> dict:
    e1, e10 = sub(v.R("1x", ablation), v.R("1x", reference)), sub(v.R("10x", ablation), v.R("10x", reference))
    return {"1x": e1, "10x": e10, "contribution": sub(e10, e1)}


def attribution_recall(v: CellView) -> tuple[dict, list[dict]]:
    dR = sub(v.R("1x", "S0.hybrid"), v.R("10x", "S0.hybrid"))
    i1 = sub(sub(v.R("1x", "S0.hybrid.acloff"), v.R("1x", "S0.hybrid")),
             sub(v.R("1x", "X.hybrid.acloff"), v.R("1x", "X.hybrid")))
    i10 = sub(sub(v.R("10x", "S0.hybrid.acloff"), v.R("10x", "S0.hybrid")),
              sub(v.R("10x", "X.hybrid.acloff"), v.R("10x", "X.hybrid")))
    rows = [
        {"candidate": "hnsw_settings", "ablation": "X.hybrid", "reference": "S0.hybrid",
         "recall_effect": effect(v, "X.hybrid", "S0.hybrid"),
         "also": {s: effect(v, f"{s}.hybrid", "S0.hybrid") for s in ("S1-200", "S1-400", "S2")}},
        {"candidate": "keyword_ranker", "ablation": "S0.vector", "reference": "S0.hybrid",
         "recall_effect": effect(v, "S0.vector", "S0.hybrid"),
         "also": {"X.vector vs X.hybrid": effect(v, "X.vector", "X.hybrid")}},
        {"candidate": "acl_filter", "ablation": "PF.hybrid", "reference": "S0.hybrid",
         "recall_effect": effect(v, "PF.hybrid", "S0.hybrid"),
         "also": {"hnsw_acl_interaction": {"1x": i1, "10x": i10, "contribution": sub(i10, i1)},
                  "no_filter_counterfactual": effect(v, "S0.hybrid.acloff", "S0.hybrid")}},
        {"candidate": "near_duplicates", "ablation": "D.X.hybrid", "reference": "C.X.hybrid",
         "recall_effect": effect(v, "D.X.hybrid", "C.X.hybrid"),
         "also": {"D.X vs X": effect(v, "D.X.hybrid", "X.hybrid"), "D vs S0": effect(v, "D.hybrid", "S0.hybrid"),
                  "D vs C": effect(v, "D.hybrid", "C.hybrid")}},
    ]
    contribs = [r["recall_effect"]["contribution"] for r in rows]
    unexplained = None
    if _num(dR) and all(_num(c) for c in contribs):
        unexplained = round(dR - sum(contribs), 3)
    rows.append({"candidate": "unexplained", "recall_effect": {"1x": None, "10x": None, "contribution": unexplained},
                 "formula": "dR - sum of the contributions above"})
    return {"dR": dR}, rows


def attribution_p95(v: CellView) -> tuple[dict, list[dict]]:
    dP = sub(v.p95("10x", "S0.hybrid"), v.p95("1x", "S0.hybrid"))
    rows = []
    for row, stage, covers in P95_STAGE_ROWS:
        t1, t10 = v.tail_mean("1x", "S0.hybrid", stage), v.tail_mean("10x", "S0.hybrid", stage)
        c = sub(t10, t1)
        status = "unconfirmed" if c == UNCONFIRMED else ("missing" if c is None else "valid")
        rows.append({"stage": row, "source_stage": stage, "covers": covers, "tail_mean_1x": t1, "tail_mean_10x": t10,
                     "contribution": c, "status": status})
    contribs = [r["contribution"] for r in rows]
    unexplained = round(dP - sum(contribs), 3) if _num(dP) and all(_num(c) for c in contribs) else (
        UNCONFIRMED if dP == UNCONFIRMED or UNCONFIRMED in contribs else None)
    rows.append({"stage": "unexplained", "contribution": unexplained,
                 "formula": "dP - sum of the stage contributions (the gap between the p95 rise and the tail-mean rise)"})
    return {"dP": dP}, rows


def p95_counterfactuals(v: CellView) -> dict:
    """P95(ablation, s) - P95(reference, s) per timed pair; reported, never summed."""
    return {cell: {s: sub(v.p95(s, cell), v.p95(s, ref)) for s in SCALES} | {"reference": ref}
            for cell, ref in COUNTERFACTUALS.items()}


def attribution(v: CellView) -> dict:
    obs_r, recall_rows = attribution_recall(v)
    obs_p, p95_rows = attribution_p95(v)
    return {"observed": {**obs_r, **obs_p}, "recall": recall_rows, "p95": p95_rows,
            "p95_counterfactuals": p95_counterfactuals(v),
            "notes": ["One-factor recall contributions overlap and interact (the ACL predicate's effect on HNSW depends "
                      "on ef_search and max_scan_tuples), so unexplained can be negative.",
                      "p95 is attributed by stage decomposition only; p95_counterfactuals are whole-call percentiles of "
                      "other configurations and are never summed into any row or into unexplained.",
                      "The .acloff cells are not timed; PF gives the latency effect of where the filter runs."]}


def spreads(v: CellView, spread1: int = 1) -> dict:
    def gross(scale):
        a, b = v.recalled(scale, "S0.hybrid"), v.recalled(scale, "S0R.hybrid")
        return None if a is None or b is None else len(a ^ b)
    s10 = sub(v.R("10x", "S0.hybrid"), v.R("10x", "S0R.hybrid"))
    s1 = sub(v.R("1x", "S0.hybrid"), v.R("1x", "S0R.hybrid"))
    return {"spread1": spread1, "spread1_source": SPREAD1_SOURCE, "spread10": abs(s10) if _num(s10) else None,
            "gross_flips_10x": gross("10x"), "s0_vs_s0r_1x": abs(s1) if _num(s1) else None,
            "gross_flips_1x": gross("1x")}


def _clause(value, ok) -> dict:
    return {"value": value, "pass": ok}


def bar_for(v: CellView, cand: str, sp: dict) -> dict:
    c, s0 = f"{cand}.hybrid", "S0.hybrid"
    clauses = {}
    gain = sub(v.R("10x", c), v.R("10x", s0))
    s10 = sp.get("spread10")
    clauses["gain10"] = _clause({"gain": gain, "spread10": s10},
                                (gain > s10 and gain >= 2) if _num(gain) and _num(s10) else None)
    drop = sub(v.R("1x", s0), v.R("1x", c))
    clauses["no_drop1"] = _clause({"drop": drop, "spread1": sp["spread1"]}, drop <= sp["spread1"] if _num(drop) else None)
    hard = {s: {"candidate": v.hard(s, c), "S0": v.hard(s, s0)} for s in SCALES}
    hard_ok = [h["candidate"] >= h["S0"] if _num(h["candidate"]) and _num(h["S0"]) else None for h in hard.values()]
    clauses["hard"] = _clause(hard, False if False in hard_ok else (None if None in hard_ok else True))
    p95 = {s: {"candidate": v.p95(s, c), "S0": v.p95(s, s0)} for s in SCALES}
    p95_ok = [p["candidate"] <= P95_FACTOR * p["S0"] if _num(p["candidate"]) and _num(p["S0"]) else None
              for p in p95.values()]
    clauses["p95"] = _clause(p95, False if False in p95_ok else (None if None in p95_ok else True))
    leaks = {s: v.metric(s, c, "leak_rate") for s in SCALES}
    leak_ok = [x == 0 if _num(x) else None for x in leaks.values()]
    clauses["leaks"] = _clause(leaks, False if False in leak_ok else (None if None in leak_ok else True))
    failing = [k for k, cl in clauses.items() if cl["pass"] is False]
    pending = [k for k, cl in clauses.items() if cl["pass"] is None]
    result = "fail" if failing else ("undecided" if pending else "pass")
    return {"result": result, "failing": failing, "undecided": pending, "clauses": clauses,
            "recall_from": {s: (v.get(s, c) or {}).get("recall_from") for s in SCALES},
            "ships": cand in SHIP_CANDIDATES}


def bar(v: CellView, spread1: int = 1) -> dict:
    sp = spreads(v, spread1)
    out = {cand: bar_for(v, cand, sp) for cand in SHIP_CANDIDATES + REPORT_CANDIDATES}
    out["spreads"] = sp
    return out


def decide(bar_out: dict) -> dict:
    """Only `pass` ships, only S1 or S2; prefer S1, then the larger 10x gain; a tie goes to 200."""
    passing = [c for c in SHIP_CANDIDATES if (bar_out.get(c) or {}).get("result") == "pass"]
    s1 = [c for c in passing if c.startswith("S1-")]
    if s1:
        gain = {c: bar_out[c]["clauses"]["gain10"]["value"]["gain"] for c in s1}
        best = max(s1, key=lambda c: (gain[c], c == "S1-200"))
        reason = (f"{best} passes the bar" + (f"; preferred over {', '.join(x for x in passing if x != best)} "
                  "(S1 before S2, larger 10x gain, tie to 200)" if len(passing) > 1 else ""))
        return {"shipped": best, "reason": reason, "passing": passing, "post_ship_check": None}
    if "S2" in passing:
        return {"shipped": "S2", "reason": "S2 passes the bar and no S1 value does", "passing": passing,
                "post_ship_check": None}
    report_pass = [c for c in REPORT_CANDIDATES if (bar_out.get(c) or {}).get("result") == "pass"]
    reason = "no ship candidate passes the bar" + (
        f"; report-only settings that pass ({', '.join(report_pass)}) are reported as a next step"
        if report_pass else "")
    return {"shipped": "none", "reason": reason, "passing": passing, "post_ship_check": None}


def drives_p95(tail_share_10x, contribution, dP) -> bool | None:
    """A stage drives p95 if its 10x tail share is >= 0.25, or its contribution is >= 25% of dP."""
    share_ok = _num(tail_share_10x) and tail_share_10x >= DRIVES_SHARE
    contrib_ok = _num(contribution) and _num(dP) and dP > 0 and contribution >= DRIVES_SHARE * dP
    if share_ok or contrib_ok:
        return True
    if not _num(tail_share_10x):
        return None
    return False


def answer(ev_data: dict, v: CellView, att: dict, bar_out: dict, dec: dict) -> dict:
    prereg = ev_data.get("preregistration") or {}
    sp = bar_out["spreads"]
    recall_rows = {r["candidate"]: r for r in att["recall"]}
    p95_rows = {r["stage"]: r for r in att["p95"]}
    dP = att["observed"]["dP"]
    one, ten = v.recalled("1x", "S0.hybrid"), v.recalled("10x", "S0.hybrid")
    rc = [r for r in att["recall"] if r["candidate"] != "unexplained" and _num(r["recall_effect"]["contribution"])]
    best = max(rc, key=lambda r: r["recall_effect"]["contribution"], default=None)
    s10 = sp.get("spread10")
    recall_primary = (best["candidate"] if best and _num(s10) and best["recall_effect"]["contribution"] > 0
                      and best["recall_effect"]["contribution"] > s10 else "no single candidate")
    pr = [r for r in att["p95"] if r["stage"] != "unexplained" and _num(r["contribution"])]
    top = max(pr, key=lambda r: r["contribution"], default=None)
    p95_primary = (f"{top['stage']} ({top['covers']})" if top and _num(dP) and top["contribution"] > PRIMARY_P95_SHARE * dP
                   else "no single stage")
    cf = att["p95_counterfactuals"]

    def p95_of(stage_row):
        r = p95_rows.get(stage_row)
        return None if r is None else {k: r.get(k) for k in ("stage", "tail_mean_1x", "tail_mean_10x", "contribution")}
    table = [
        {"row": "hnsw_settings", "recall_effect": recall_rows["hnsw_settings"]["recall_effect"], "p95": None,
         "p95_note": "no own stage: HNSW search time is inside vector_sql, which it shares with acl_filter",
         "p95_counterfactuals": {k: cf[k] for k in ("X.hybrid", "S1-200.hybrid", "S1-400.hybrid", "S2.hybrid")}},
        {"row": "keyword_ranker", "recall_effect": recall_rows["keyword_ranker"]["recall_effect"],
         "p95": p95_of("keyword_sql"), "p95_note": "keyword_sql also holds the keyword ACL predicate (acl_filter)",
         "p95_counterfactuals": {"S0.vector": cf["S0.vector"]}},
        {"row": "acl_filter", "recall_effect": recall_rows["acl_filter"]["recall_effect"], "p95": None,
         "p95_note": "no own stage: the ACL predicate runs inside vector_sql and keyword_sql",
         "p95_counterfactuals": {"PF.hybrid": cf["PF.hybrid"]}},
        {"row": "near_duplicates", "recall_effect": recall_rows["near_duplicates"]["recall_effect"], "p95": None,
         "p95_note": "no stage", "p95_counterfactuals": {"D.hybrid": cf["D.hybrid"]}},
        {"row": "query_embedding", "recall_effect": None, "p95": p95_of("query_embedding"), "p95_counterfactuals": {}},
        {"row": "recheck", "recall_effect": None, "p95": p95_of("recheck"), "p95_counterfactuals": {}},
        {"row": "unexplained", "recall_effect": recall_rows["unexplained"]["recall_effect"], "p95": p95_of("unexplained"),
         "p95_counterfactuals": {}},
    ]

    def settings_at(scale):
        out = []
        for s in GRID_SETTINGS:
            cid = f"{s}.hybrid"
            e = v.get(scale, cid)
            if e is None:
                continue
            p = v.p95(scale, cid)
            out.append({"setting": s, "gold_recall_at_8": e["metrics"].get("gold_recall_at_8"),
                        "fully_recalled": e["metrics"].get("fully_recalled"), "p95_ms": p,
                        "ann_overlap_at_40": (e.get("ann") or {}).get("ann_overlap_at_40_mean"),
                        "exact_reference": EXACT_REFERENCE.get(s), "qualifying": s in QUALIFYING_10X,
                        "keyword_setting": s in ("S3", "S4")})
        return out
    valid_q = [s for s in QUALIFYING_10X if _num(v.p95("10x", f"{s}.hybrid"))]
    shortfall = None
    if len(valid_q) < 3:
        shortfall = {s: {"latency_status": (v.get("10x", f"{s}.hybrid") or {}).get("latency_status"),
                         "unconfirmed_reason": (v.get("10x", f"{s}.hybrid") or {}).get("unconfirmed_reason"),
                         "window_ids": (v.get("10x", f"{s}.hybrid") or {}).get("window_ids")}
                     for s in QUALIFYING_10X if s not in valid_q}
    emb = {s: v.tail_share(s, "S0.hybrid", "embed") for s in SCALES}
    rch = {s: v.tail_share(s, "S0.hybrid", "recheck") for s in SCALES}
    ref = ev_data.get("reference") or {}
    return {
        "recall_change": {"from": v.R("1x", "S0.hybrid"), "to": v.R("10x", "S0.hybrid"),
                          "questions_lost": len(one - ten) if one is not None and ten is not None else None,
                          "questions_gained": len(ten - one) if one is not None and ten is not None else None},
        "p95_change": {"1x_ms": v.p95("1x", "S0.hybrid"), "10x_ms": v.p95("10x", "S0.hybrid"), "load_gated": True},
        "recall_primary": recall_primary,
        "p95_primary": p95_primary,
        "attribution_table": table,
        "settings_at_10x": settings_at("10x"),
        "settings_at_1x": settings_at("1x"),
        "valid_qualifying_10x": {"count": len(valid_q), "settings": valid_q,
                                 "note": None if shortfall is None else "below 3: the gate never opened within the "
                                 "attempts or the 24 h budget for these settings", "shortfall": shortfall},
        "recall_meanings": RECALL_MEANINGS,
        "embedding_tail_share": emb, "recheck_tail_share": rch,
        "embedding_drives_p95": drives_p95(emb["10x"], p95_rows["query_embedding"]["contribution"], dP),
        "recheck_drives_p95": drives_p95(rch["10x"], p95_rows["recheck"]["contribution"], dP),
        "bar_results": {c: bar_out[c]["result"] for c in SHIP_CANDIDATES + REPORT_CANDIDATES},
        "shipped": dec["shipped"],
        "tuning_set_disclosure": (prereg.get("tuning_set") or {}).get("statement",
                                                                     "The 90 eval questions were also the tuning set."),
        "s3_history": (prereg.get("s3_rule") or {}).get("disclosure"),
        "latency_reference_note": {"gated_s0_p95_10x_ms": v.p95("10x", "S0.hybrid"),
                                   "unconfirmed_reference_ms": UNCONFIRMED_P95_REF_MS,
                                   "latency_recheck": ref.get("latency_recheck"),
                                   "note": "references only (unconfirmed 513.93 ms, and latency_recheck.py: one pass, "
                                           "4.0 limit); they never enter the bar"},
    }


def analyse(ev_data: dict) -> dict:
    """attribution, bar, decision and answer from the cells (pure; `report` writes them)."""
    v = CellView(ev_data.get("cells"))
    spread1 = ((ev_data.get("preregistration") or {}).get("spreads") or {}).get("spread1", 1)
    att = attribution(v)
    bar_out = bar(v, spread1)
    dec = decide(bar_out)
    return {"attribution": att, "bar": bar_out, "decision": dec, "answer": answer(ev_data, v, att, bar_out, dec)}


# --- measuring subcommands (spec §4 CLI; AC-5, AC-7, AC-10 to AC-13, AC-16) ---------------------------
SERVER_SETTINGS = ("hnsw.max_scan_tuples", "hnsw.scan_mem_multiplier", "hnsw.ef_search", "hnsw.iterative_scan",
                   "maintenance_work_mem", "max_parallel_maintenance_workers", "max_parallel_workers_per_gather",
                   "jit", "plan_cache_mode", "shared_buffers", "work_mem", "random_page_cost")
COMMITTED_REL = "docs/evidence/retrieval-10x.json"
DOCUMENTED_SPREAD = {
    "spread1": 1, "source": SPREAD1_SOURCE,
    "fully_recalled_three_builds": [46, 46, 45], "hard_fully_recalled_three_builds": [17, 17, 16],
    "builds": ["raas", "raas_fp_a", "raas_fp_b"],
    "vector_topk_differs": "10 of 90 questions between two fresh builds (keyword-only 0); .tollpoint/assistant/spec.md:236",
}
EXPLAIN_N = 10
EXPLAIN_RANKERS = {"vector": "vector_sql", "keyword": "keyword_sql"}
EXPLAIN_PREFIX = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
TSQUERY_ROWS_SQL = "SELECT count(*) FROM chunks WHERE chunks.tsv @@ %(tsq)s::tsquery"


def provenance(ctx: Ctx, guard: Guard) -> dict:
    """git, config and code fingerprints, host, and per database the embedder, pgvector and server settings."""
    from eval.fingerprint import code_fingerprint
    from indexer.run import recorded_embedder
    from scripts._evidence import host_info

    dirty = git(ctx.root, "status", "--porcelain", "--untracked-files=no", "--", ".", f":!{ctx.evidence_rel}")
    out = {"git_sha": head_sha(ctx.root), "git_dirty": bool(dirty.stdout.strip()), "config_hash": config.config_hash(),
           "code_fingerprint": code_fingerprint(), "host": host_info(), "second_hop_flag": config.get(SECOND_HOP_KEY),
           "embedder": {}, "pgvector": {}, "server_settings": {}}
    for scale in SCALES:
        name = ctx.databases[scale]
        with guard.connect(name) as conn:
            out["embedder"][name] = recorded_embedder(conn)
            row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
            out["pgvector"][name] = row[0] if row else None
            conn.execute("SELECT NULL::vector")  # loads pgvector, so its hnsw.* settings are defined
            out["server_settings"][name] = {s: conn.execute("SELECT current_setting(%s, true)", (s,)).fetchone()[0]
                                            for s in SERVER_SETTINGS}
    return out


def _committed_figures(block: dict | None) -> dict | None:
    if not block:
        return None
    metrics = block.get("metrics") or {}
    overall, hard = metrics.get("overall") or {}, (metrics.get("by_tier") or {}).get("hard") or {}
    return {"database": block.get("database"), "documents": block.get("documents"), "chunks": block.get("chunks"),
            "fully_recalled": overall.get("fully_recalled"), "gold_recall_at_8": overall.get("recall_at_k"),
            "mrr": overall.get("mrr"), "hard_fully_recalled": hard.get("fully_recalled"),
            "p50_ms": overall.get("p50_ms"), "p95_ms": overall.get("p95_ms")}


def reference(ctx: Ctx) -> dict:
    """The committed 10x figures, the documented build-to-build spread, and the valid windows of
    `runs/followup/latency-recheck.json` (or null and a reason). References only; never in the bar."""
    out: dict[str, Any] = {"committed": None, "documented_spread": dict(DOCUMENTED_SPREAD), "latency_recheck": None,
                           "latency_recheck_reason": None}
    try:
        data = json.loads((Path(ctx.root) / COMMITTED_REL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out["committed_reason"] = f"{COMMITTED_REL} missing or unreadable"
    else:
        out["committed"] = {"path": COMMITTED_REL, "git_sha": data.get("git_sha"),
                            "note": "latency measured without a load gate (unconfirmed)",
                            **{s: _committed_figures(data.get(s)) for s in SCALES}}
    path = Path(ctx.latency_recheck_path)
    try:
        lr = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        out["latency_recheck_reason"] = f"{LATENCY_RECHECK_REL} does not exist"
        return out
    except (OSError, ValueError):
        out["latency_recheck_reason"] = f"{LATENCY_RECHECK_REL} is unreadable"
        return out
    valid = [{k: v for k, v in w.items() if k not in ("samples", "load_samples")}
             for w in lr.get("windows") or [] if w.get("valid")]
    if not valid:
        out["latency_recheck_reason"] = f"{LATENCY_RECHECK_REL} has no valid window"
        return out
    out["latency_recheck"] = {"path": LATENCY_RECHECK_REL, "sha256": sha256_file(path), "valid_windows": valid,
                              "confirmed": lr.get("confirmed"),
                              "note": "one pass per window under a 4.0 load limit; a reference only"}
    return out


def _gated_kw(ctx: Ctx) -> dict:
    return {"loadavg": ctx.loadavg, "foreign": ctx.foreign, "clocks": ctx.clocks, "busy": ctx.busy_fn(),
            "d": ctx.lock_dir, "kill": ctx.kill}


def calibrate(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, scale: str = "10x") -> dict:
    """One S0.hybrid query window (warm-up, then 5 passes), recording the harness's own 1m load (max 1m minus the
    1m load at open) and the foreign CPU. The figures are not used and the allowance is never raised."""
    cell = parse_cell("S0.hybrid")
    questions, source = load_questions(ctx), ctx.sources[scale]
    wid = f"w-{scale}-calibration-1"
    base = {"window_id": None, "scale": scale, "cell": cell.id, "own_load_1m": None, "foreign_cpu_mean": None,
            "exceeds_allowance": None, "allowance_query": ctx.th.allowance("query"),
            "note": "recorded, never used; the pre-registered allowance is never raised"}
    conn = open_cell_conn(guard, cell_database(ctx, cell, scale))
    embedded = None
    try:
        try:
            with loadgate.gated_slot(ctx.th, "query", f"calibration-{scale}", budget, **_gated_kw(ctx)) as slot:
                with research_path(cell) as rec:
                    run_pass(rec, conn, questions, source)
                    rec.proxy.reset()
                    for _ in range(TIMED_PASSES):
                        run_pass(rec, conn, questions, source)
                    embedded = rec.proxy.count
        except loadgate.GateBudgetExhausted as exc:
            budget.mark_unconfirmed(f"calibration {scale}")
            return {**base, "status": "unconfirmed", "reason": "gate_budget", "detail": str(exc)}
        except loadgate.GateTimeout as exc:
            return {**base, "status": "unconfirmed", "reason": "gate_timeout", "detail": str(exc)}
        plans, vplans = generic_plan_counts(conn)
    finally:
        conn.close()
    record = slot.window.record()
    record.update(gate=slot.gate, lane_waits=slot.lanes, backoffs=slot.backoffs)
    reason = record["invalid_reason"] or ("generic_plans" if plans or vplans else None)
    w = window_entry(ctx, ev, wid=wid, kind="calibration", subject_key="calibration", subject=cell.id, scale=scale,
                     attempt={"attempt": 1, "window": record, "valid": reason is None, "invalid_reason": reason})
    w.update(generic_plans=plans, vector_generic_plans=vplans, embedded_texts=embedded)
    open_1m = slot.gate["load_at_open"][0]
    own = round(record["load_max_1m"] - open_1m, 2)
    return {**base, "window_id": wid, "status": "measured", "load_at_open_1m": open_1m,
            "load_max_1m": record["load_max_1m"], "own_load_1m": own, "foreign_cpu_mean": record["foreign_cpu_mean"],
            "foreign_cpu_max": record["foreign_cpu_max"], "exceeds_allowance": own > base["allowance_query"],
            "window_valid": reason is None}


def reproduce_check(ctx: Ctx, ev: Evidence, scale: str, entry: dict) -> None:
    expected, observed = ctx.reproduce[scale], entry["metrics"].get("fully_recalled")
    ev.data.setdefault("reproduce", {})[scale] = {"expected": expected, "observed": observed,
                                                  "passed": observed == expected}
    ev.save()
    if observed != expected:
        raise Stop("reproduce_mismatch", f"S0.hybrid at {scale} fully recalled {observed}, expected {expected}")


def npz_step(ctx: Ctx, guard: Guard, ev: Evidence) -> None:
    """`npz_check` at both scales, before any window; a failure stops with `npz_mismatch`."""
    checks = ev.data.setdefault("npz_check", {})
    for scale in SCALES:
        with guard.connect(ctx.databases[scale]) as conn:
            checks[scale] = npz_check(conn, ctx.npz[scale])
        ev.save()
        if not checks[scale]["passed"]:
            raise Stop("npz_mismatch", f"{scale}: {checks[scale]['reason']}")


def slowest_questions(entry: dict, stage: str, n: int = EXPLAIN_N) -> list[tuple[int, float]]:
    """(question index, median ms) of the `n` questions with the largest median `stage` in the valid window."""
    import numpy as np

    col = entry["calls"]["columns"].index(stage)
    by_q: dict[int, list[float]] = {}
    for row in entry["calls"]["rows"]:
        by_q.setdefault(int(row[0]), []).append(float(row[col]))
    medians = [(q, round(float(np.median(v)), 3)) for q, v in by_q.items()]
    return sorted(medians, key=lambda t: (-t[1], t[0]))[:n]


def explain_summary(plan: Any) -> dict:
    """The §4 EXPLAIN fields of one `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` result."""
    if isinstance(plan, str):
        plan = json.loads(plan)
    top = plan[0] if isinstance(plan, list) else plan
    nodes = plan_nodes(top)
    root = top.get("Plan") or {}
    jit = top.get("JIT") or {}
    return {"planning_ms": top.get("Planning Time"), "execution_ms": top.get("Execution Time"),
            "node_types": [n.get("Node Type") for n in nodes],
            "index_names": sorted({n["Index Name"] for n in nodes if n.get("Index Name")}),
            "rows_removed_by_filter": sum(int(n.get("Rows Removed by Filter") or 0) for n in nodes),
            "shared_hit_blocks": root.get("Shared Hit Blocks"), "shared_read_blocks": root.get("Shared Read Blocks"),
            "jit_ms": (jit.get("Timing") or {}).get("Total"), "jit_functions": jit.get("Functions"),
            "actual_rows": [{"node": n.get("Node Type"), "index": n.get("Index Name"),
                             "actual_rows": n.get("Actual Rows"), "loops": n.get("Actual Loops")} for n in nodes]}


def explain_inputs(guard: Guard, database: str, questions: list[dict], picks: dict) -> dict:
    """The rankers' exact parameters per picked question, computed untimed and before the window (the query
    vector is embedded here, outside any window)."""
    from app import embed, retrieval
    from app.principals import effective_principals

    candidates = max(K, int(config.get("retrieval.candidates", 40)))
    excl = bool(config.get("retrieval.exclude_superseded", True))
    embedder = embed.get_embedder()
    out: dict[str, list[dict]] = {}
    with guard.connect(database) as conn:
        for ranker, chosen in picks.items():
            out[ranker] = []
            for qi, median in chosen:
                q = questions[qi]
                principals = effective_principals(conn, q["asker"])
                where, params = retrieval._where(principals, excl, True)
                item = {"q": qi, "id": q["id"], f"median_{EXPLAIN_RANKERS[ranker]}_ms": median, "where": where}
                if ranker == "vector":
                    item["params"] = {**params, "qvec": retrieval._vector_literal(embedder.embed([q["question"]])[0]),
                                      "candidates": candidates}
                else:
                    lexemes = conn.execute(retrieval.LEXEMES_SQL, (q["question"],)).fetchone()[0] or []
                    tsq = retrieval._tsquery(conn, q["question"])
                    item["lexeme_count"] = len(lexemes)
                    item["params"] = None if tsq is None else {**params, "tsq": tsq, "candidates": candidates}
                out[ranker].append(item)
    return out


def explain_step(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, scale: str) -> dict:
    """A5: one gated window on S0.hybrid at `scale`, `EXPLAIN (ANALYZE, BUFFERS)` of the 10 slowest questions per
    ranker (by the valid window's medians) under the ranker's own SET LOCALs."""
    from app import retrieval

    done = ev.data.setdefault("explain", {})
    if scale in done:
        ctx.say(f"explain {scale}: finished, skipped")
        return done[scale]
    entry = (ev.data.get("cells") or {}).get(cell_key(scale, "S0.hybrid"))
    if entry is None or entry.get("latency_status") != "valid" or not entry.get("calls"):
        done[scale] = {"status": "unconfirmed", "reason": "S0.hybrid has no valid window at this scale",
                       "window_ids": [], "vector": [], "keyword": []}
        ev.save()
        return done[scale]
    cell = parse_cell("S0.hybrid")
    database = cell_database(ctx, cell, scale)
    questions = load_questions(ctx)
    picks = {r: slowest_questions(entry, stage) for r, stage in EXPLAIN_RANKERS.items()}
    inputs = explain_inputs(guard, database, questions, picks)
    settings = vector_settings_for(cell)

    def prepare(_n):
        return {"conn": open_cell_conn(guard, database)}

    def body(_slot, prep):
        conn, out = prep["conn"], {"vector": [], "keyword": []}
        for item in inputs["vector"]:
            with conn.transaction():
                settings(conn, int(item["params"]["candidates"]))
                row = conn.execute(EXPLAIN_PREFIX + retrieval.VECTOR_SQL.format(where=item["where"]), item["params"],
                                   prepare=False).fetchone()
            out["vector"].append(row[0])
        for item in inputs["keyword"]:
            if item["params"] is None:
                out["keyword"].append(None)
                continue
            row = conn.execute(EXPLAIN_PREFIX + retrieval.KEYWORD_SQL.format(where=item["where"]), item["params"],
                               prepare=False).fetchone()
            out["keyword"].append(row[0])
        return out

    def check(prep, _result):
        plans, vplans = generic_plan_counts(prep["conn"])
        prep["generic_plans"], prep["vector_generic_plans"] = plans, vplans
        return "generic_plans" if plans or vplans else None

    def cleanup(prep):
        if prep is not None and not prep["conn"].closed:
            prep["conn"].close()

    info: dict[int, dict] = {}

    def prepare_tracked(n):
        info[n] = prepare(n)
        return info[n]

    out = loadgate.run_gated(body, ctx.th, "query", budget, id=f"explain-{scale}", prepare=prepare_tracked,
                             check=check, cleanup=cleanup, **_gated_kw(ctx))
    windows, wids = [], []
    for a in out["attempts"]:
        wid = f"w-{scale}-explain-{a['attempt']}"
        w = window_entry(ctx, ev, wid=wid, kind="explain", subject_key="explain", subject=cell.id, scale=scale,
                         attempt=a, sink=windows)
        prep = info.get(a["attempt"], {})
        w.update(generic_plans=prep.get("generic_plans"), vector_generic_plans=prep.get("vector_generic_plans"))
        wids.append(wid)
    if out["reason"] == "gate_budget":
        budget.mark_unconfirmed(f"explain {scale}")
    use = next((a for a in out["attempts"] if a["valid"]), None) or next(
        (a for a in out["attempts"] if a.get("result") is not None), None)
    rec: dict[str, Any] = {"status": "valid" if out["status"] == "valid" else "unconfirmed",
                           "reason": out["reason"], "window_ids": wids,
                           "window_id": f"w-{scale}-explain-{use['attempt']}" if use else None,
                           "vector": [], "keyword": []}
    if use is not None:
        with guard.connect(database) as conn:  # untimed, after the window
            for ranker in ("vector", "keyword"):
                for item, plan in zip(inputs[ranker], use["result"][ranker]):
                    row = {k: v for k, v in item.items() if k not in ("params", "where")}
                    if plan is None:
                        row["skipped"] = "no lexemes"
                    else:
                        row.update(explain_summary(plan))
                    if ranker == "keyword" and item["params"] is not None:
                        row["tsquery_rows_before_acl"] = int(
                            conn.execute(TSQUERY_ROWS_SQL, {"tsq": item["params"]["tsq"]}).fetchone()[0])
                    rec[ranker].append(row)
    ev.data.setdefault("windows", []).extend(windows)
    done[scale] = rec
    ev.save()
    ctx.say(f"explain {scale}: {rec['status']}, {len(rec['vector'])} vector and {len(rec['keyword'])} keyword plans")
    return rec


def copy_and_build(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, copy: str, scale: str, *,
                   delete: list[str] | None = None) -> dict:
    """A scratch copy of the scale's database (template-wait rule), the D/C chunk delete plus `VACUUM ANALYZE`,
    then the index build (gated and timed for S0R and S2, ungated for D and C). Skipped once built."""
    name = scratch_name(ctx, copy, scale)
    builds = ev.data.setdefault("builds", {})
    if (builds.get(name) or {}).get("timing_status"):
        ctx.say(f"build {name}: finished, skipped")
        return builds[name]
    spec = COPIES[copy]
    record = builds[name] = {"copy": copy, "template": ctx.databases[scale]}
    make_copy(ctx, guard, ev, budget, ctx.databases[scale], name, record)
    ev.save()
    if delete is not None:
        record["lane_wait_delete"] = ungated_wait(ctx, budget, f"delete {name}")
        record["n_to_delete"] = len(delete)
        record["n_deleted"] = delete_chunks(guard, name, delete)
        vacuum_analyze(guard, name)
        with guard.connect(name, vector=False) as conn:
            record["chunks_after"] = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
        ev.save()
    rec = build_index(ctx, guard, ev, budget, name, scale=scale, setting=spec["setting"], m=spec["m"],
                      efc=spec["ef_construction"], gated=spec["gated"])
    ctx.say(f"build {name}: {rec['timing_status']}, {rec['seconds']} s, {rec['index_mb']} MB")
    return rec


def s3_frequencies(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, database: str) -> tuple[dict, int]:
    """S3's lexeme document frequencies for `database`, once (ungated, after L's ungated wait); the table is kept
    under the lists dir for resuming and only its summary goes into the evidence."""
    path = Path(ctx.lists_dir) / "s3-df" / f"{database}.json"
    done = ev.data.setdefault("s3_df", {})
    if database in done and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["df"], int(data["n_chunks"])
    lane = ungated_wait(ctx, budget, f"ts_stat {database}")
    t0 = time.perf_counter()
    with guard.connect(database, vector=False) as conn:
        df, n_chunks = lexeme_df(conn)
    seconds = round(time.perf_counter() - t0, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"df": df, "n_chunks": n_chunks}), encoding="utf-8")
    os.replace(tmp, path)
    done[database] = {"n_chunks": n_chunks, "n_lexemes": len(df), "seconds": seconds, "computed_at": now_iso(),
                      "lane_wait": lane, "n_lexemes_above_share": sum(
                          1 for v in df.values() if v > S3_MAX_DF_SHARE * n_chunks)}
    ev.save()
    return df, n_chunks


def base_doc_ids(ctx: Ctx, guard: Guard) -> set[str]:
    with guard.connect(ctx.databases["1x"], vector=False) as conn:
        return {r[0] for r in conn.execute("SELECT doc_id FROM documents").fetchall()}


def near_duplicate_step(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, scale: str) -> dict:
    """A7's excluded and control sets for `scale` (the exact cosine pass, ungated, after L's ungated wait)."""
    done = ev.data.setdefault("near_duplicates", {})
    if scale in done and load_sets(ctx, scale) is not None:
        ctx.say(f"near-duplicates {scale}: finished, skipped")
        return done[scale]
    lane = ungated_wait(ctx, budget, f"cosine pass {scale}")
    with guard.connect(ctx.databases[scale]) as conn:
        check = npz_check(conn, ctx.npz[scale])
        if not check["passed"]:
            done[scale] = {"npz_check": check}
            ev.save()
            raise Stop("npz_mismatch", f"{scale}: {check['reason']}")
        ids, docs, hashes, vectors = chunk_vectors(conn, load_npz(ctx.npz[scale]))
    planted = planted_docs(ctx.sources[scale])
    sets = near_duplicate_sets(ids, docs, hashes, vectors, planted, base_docs=base_doc_ids(ctx, guard))
    save_sets(ctx, scale, sets)
    done[scale] = {**sets["counts"], "npz_check": check, "n_planted_docs": len(planted), "lane_wait": lane}
    ev.save()
    ctx.say(f"near-duplicates {scale}: {sets['counts']['n_excluded']} excluded, {sets['counts']['n_control']} control")
    return done[scale]


def displacement_step(ctx: Ctx, guard: Guard, ev: Evidence) -> dict:
    """A6 from S0.hybrid's scored rows and the S0/X lists at both scales; chunk vectors and texts from 10x."""
    from app import embed

    if (ev.data.get("displacement") or {}).get("summary") is not None:
        ctx.say("displacement: finished, skipped")
        return ev.data["displacement"]
    questions = load_questions(ctx)
    cells = ev.data.get("cells") or {}
    rows = {s: {r["id"]: r for r in cells[cell_key(s, "S0.hybrid")]["questions"]} for s in SCALES}
    lists = {s: {"S0": load_lists(ctx, s, "S0.hybrid") or {}, "X": load_lists(ctx, s, "X.hybrid") or {}}
             for s in SCALES}
    base = base_doc_ids(ctx, guard)
    planted = planted_docs(ctx.sources["1x"]) | planted_docs(ctx.sources["10x"])
    embedder = embed.get_embedder()
    with guard.connect(ctx.databases["10x"]) as conn:
        def doc_chunks(doc):
            found = conn.execute("SELECT chunk_id, embedding, text FROM chunks WHERE doc_id = %s ORDER BY chunk_id",
                                 (doc,)).fetchall()
            return [(c, as_vector(e), t) for c, e, t in found]

        def chunk_info(ids):
            found = conn.execute("SELECT chunk_id, doc_id, embedding, text FROM chunks WHERE chunk_id = ANY(%s)",
                                 (list(ids),)).fetchall()
            return {c: (d, as_vector(e), t) for c, d, e, t in found}

        def query_vec(text):
            return embedder.embed([text])[0]

        out = displacement(questions, rows, lists, doc_chunks, chunk_info, query_vec, base, planted)
    ev.data["displacement"] = out
    ev.save()
    ctx.say(f"displacement: {out['summary']['n_lost']} lost, {out['summary']['n_gained']} gained")
    return out


def run_cells(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, cell_ids: list[str], scale: str,
              s3: dict | None = None) -> None:
    for cid in cell_ids:
        cell = parse_cell(cid)
        s3_df = (s3 or {}).get(cell_database(ctx, cell, scale)) if cell.spec["keyword"] == "bounded" else None
        run_cell(ctx, guard, ev, budget, cid, scale, s3_df=s3_df)


def step_calibrate(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget) -> None:
    if (ev.data.get("calibration") or {}).get("window_id"):
        ctx.say("calibrate: finished, skipped")
        return
    ev.data["calibration"] = calibrate(ctx, guard, ev, budget)
    ev.save()
    c = ev.data["calibration"]
    ctx.say(f"calibrate: own load {c['own_load_1m']} (allowance {c['allowance_query']}), exceeds "
            f"{c['exceeds_allowance']}, foreign CPU mean {c['foreign_cpu_mean']}")


def step_step1(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget) -> None:
    snap = ev.data.setdefault("snapshot", {})
    if not snap.get("before"):
        snap["before"] = snapshot(ctx, guard)
        ev.save()
    npz_step(ctx, guard, ev)
    if "provenance" not in ev.data:
        ev.data["provenance"] = provenance(ctx, guard)
    if "reference" not in ev.data:
        ev.data["reference"] = reference(ctx)
    ev.save()
    for scale in SCALES:
        for cid in STEP1_TIMED:
            entry = run_cell(ctx, guard, ev, budget, cid, scale)
            if cid == "S0.hybrid":
                reproduce_check(ctx, ev, scale, entry)
        run_cells(ctx, guard, ev, budget, STEP1_RECALL, scale)
    for scale in SCALES:
        explain_step(ctx, guard, ev, budget, scale)
    fill_ann(ctx, ev)


def step_build(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget) -> None:
    for scale in SCALES:
        for copy in ("s0r", "s2"):
            copy_and_build(ctx, guard, ev, budget, copy, scale)


def require_builds(ctx: Ctx, ev: Evidence, copies: tuple[str, ...]) -> None:
    builds = ev.data.get("builds") or {}
    missing = [scratch_name(ctx, c, s) for s in SCALES for c in copies
               if not (builds.get(scratch_name(ctx, c, s)) or {}).get("timing_status")]
    if missing:
        raise RuntimeError(f"run `build` first: no finished build for {', '.join(missing)}")


def step_grid(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget) -> None:
    require_builds(ctx, ev, ("s0r", "s2"))
    bounded = [c for c in GRID_TIMED + GRID_RECALL if parse_cell(c).spec["keyword"] == "bounded"]
    s3 = {}
    for scale in SCALES:
        for cid in bounded:
            name = cell_database(ctx, parse_cell(cid), scale)
            if name not in s3:
                s3[name] = s3_frequencies(ctx, guard, ev, budget, name)
    for scale in SCALES:
        run_cells(ctx, guard, ev, budget, GRID_TIMED, scale, s3)
        run_cells(ctx, guard, ev, budget, GRID_RECALL, scale, s3)
    fill_ann(ctx, ev)


def step_step2(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget) -> None:
    for scale in SCALES:
        run_cells(ctx, guard, ev, budget, STEP2_ACLOFF, scale)
    for scale in SCALES:
        near_duplicate_step(ctx, guard, ev, budget, scale)
    for scale in SCALES:
        sets = load_sets(ctx, scale)
        copy_and_build(ctx, guard, ev, budget, "dedup", scale, delete=sets["excluded"])
        copy_and_build(ctx, guard, ev, budget, "ctrl", scale, delete=sets["control"])
    for scale in SCALES:
        run_cells(ctx, guard, ev, budget, STEP2_TIMED, scale)
    for scale in SCALES:
        run_cells(ctx, guard, ev, budget, STEP2_RECALL, scale)
    displacement_step(ctx, guard, ev)
    fill_ann(ctx, ev)


def measuring(step):
    """A measuring subcommand: one guard and the persisted gate budget for the run; the evidence is saved on
    every exit, and every connection the harness opened is closed."""
    def run(ctx: Ctx, ev: Evidence) -> int:
        guard = Guard(ev, raw_connect=ctx.raw_connect)
        budget = budget_for(ctx, ev)
        try:
            step(ctx, guard, ev, budget)
        finally:
            guard.close_all()
            ev.save()
        return 0
    return run


# --- report, post-ship check and verify (spec §4 Shipping; AC-2, AC-6 to AC-8, AC-14, AC-21, AC-24) -----
ALLOWED_FILES = {
    "none": ("scripts/attrib_10x.py", "scripts/loadgate.py", "tests/test_attrib_10x.py", "tests/test_retrieval.py",
             "tests/test_readme.py", "docs/evidence/attrib-10x.json", "README.md", "docs/design.md"),
    "S1": ("config/deployment.yaml", "app/retrieval.py"),
    "S2": ("app/migrations/003_hnsw_m32.sql", "app/retrieval.py"),
}
MIG_RELOPTIONS = "m=32,ef_construction=200"
INDEX_CATALOG_SQL = ("SELECT coalesce(array_to_string(c.reloptions, ','), ''), i.indisvalid FROM pg_class c "
                     "JOIN pg_index i ON i.indexrelid = c.oid WHERE c.relname = 'chunks_embedding'")
ANSWER_FIELDS = ("recall_change", "p95_change", "recall_primary", "p95_primary", "attribution_table",
                 "settings_at_10x", "settings_at_1x", "valid_qualifying_10x", "recall_meanings",
                 "embedding_tail_share", "recheck_tail_share", "embedding_drives_p95", "recheck_drives_p95",
                 "bar_results", "shipped", "tuning_set_disclosure", "s3_history", "latency_reference_note")
EXPLAIN_FIELDS = ("q", "id", "planning_ms", "execution_ms", "node_types", "index_names", "rows_removed_by_filter",
                  "shared_hit_blocks", "shared_read_blocks", "jit_ms", "actual_rows")


def allowed_files(shipped: str | None) -> set[str]:
    out = set(ALLOWED_FILES["none"])
    if shipped and shipped.startswith("S1-"):
        out |= set(ALLOWED_FILES["S1"])
    elif shipped == "S2":
        out |= set(ALLOWED_FILES["S2"])
    return out


def finalize_decision(dec: dict, post: dict | None) -> dict:
    """The decision with its post-ship check; a recorded `no_ship` ruling turns a shipped S2 into `none`."""
    dec["post_ship_check"] = post
    ruling = (post or {}).get("ruling")
    if ruling and ruling.get("decision") == "no_ship":
        dec.update(shipped="none", reason=f"{post['setting']} passed the bar but failed its post-ship check; "
                                          f"gate-keeper ruling no_ship ({ruling.get('ref')})")
    return dec


EXACT_BY_PLANNER = "exact_by_planner"
CELL_LESS_RULINGS = ("calibration", "npz_check")


def search_used(data: dict, key: str) -> dict:
    """Per scale, what served the vector ranker for a ruled cell's id: `exact_by_planner` where a plan_check
    ruling covers that scale, `hnsw` where every question's plan used the index."""
    cell_id = key.split("/", 1)[1]
    ruled = {r.get("cell") for r in data.get("rulings") or [] if r.get("check") == "plan_check"}
    out = {}
    for s in SCALES:
        pc = (((data.get("cells") or {}).get(f"{s}/{cell_id}")) or {}).get("plan_check") or {}
        if f"{s}/{cell_id}" in ruled:
            out[s] = EXACT_BY_PLANNER
        elif pc.get("n_hnsw") and pc["n_hnsw"] == sum(pc.get(k) or 0 for k in ("n_hnsw", "n_no_vector_index",
                                                                            "n_other")):
            out[s] = "hnsw"
    return out


def _bar_ruling_note(b: dict, scale: str, other: str, setting: str, used: dict) -> str:
    own = {"1x": "no_drop1, hard 1x, p95 1x", "10x": "gain10, hard 10x, p95 10x"}[scale]
    other_only = {"1x": "gain10", "10x": "no_drop1"}[scale]
    failing = b.get("failing") or []
    note = f"{scale} clause values ({own}) are exact-search figures"
    if b.get("result") == "fail" and other_only in failing and used.get(other) == "hnsw":
        note += f"; the result rests on {other_only} at {other}, where {setting} used HNSW."
    else:
        note += "."
    p = ((b.get("clauses") or {}).get("p95") or {}).get("value") or {}
    o = p.get(other) or {}
    if "p95" in failing and _num(o.get("candidate")) and _num(o.get("S0")) \
            and o["candidate"] <= P95_FACTOR * o["S0"]:
        note += (f" Its p95 failure is from {scale} only ({other} {o['candidate']:.1f} <= "
                 f"{P95_FACTOR * o['S0']:.1f}).")
    return note


def annotate_plan_ruling(data: dict, key: str) -> None:
    """Label everywhere a ruled hybrid cell's figures appear as exact search at the ruled scale: its
    `settings_at_<scale>` row, the `hnsw_settings` recall effect and p95 counterfactuals, and its bar entry."""
    scale, cell_id = key.split("/", 1)
    cell = parse_cell(cell_id)
    if cell.mode != "hybrid" or cell.acloff:
        return
    other = next(s for s in SCALES if s != scale)
    used = search_used(data, key)
    ans = data.get("answer") or {}
    for row in ans.get(f"settings_at_{scale}") or []:
        if row.get("setting") == cell.setting:
            row["search_used"] = EXACT_BY_PLANNER
    for row in ans.get("attribution_table") or []:
        cf = (row.get("p95_counterfactuals") or {}).get(cell_id) if row.get("row") == "hnsw_settings" else None
        if cf is not None:
            cf["search_used"] = dict(used)
    att = data.get("attribution") or {}
    for rec in att.get("recall") or []:
        also = (rec.get("also") or {}).get(cell.setting) if rec.get("candidate") == "hnsw_settings" else None
        if also is not None:
            also["search_used"] = dict(used)
            if used.get(other) == "hnsw":
                also["note"] = (f"{scale} figure is exact search, so this contribution ({also.get('contribution')}) "
                                f"mixes exact ({scale}) with HNSW ({other}) and is not an HNSW-settings effect.")
    cf = (att.get("p95_counterfactuals") or {}).get(cell_id)
    if cf is not None:
        cf["search_used"] = dict(used)
    b = (data.get("bar") or {}).get(cell.setting)
    if b is not None:
        b["search_used"] = dict(used)
        b["note"] = _bar_ruling_note(b, scale, other, cell.setting, used)


def apply_rulings(data: dict) -> None:
    """Write every recorded ruling's labels and notes into the evidence; idempotent."""
    for r in data.get("rulings") or []:
        if r.get("check") == "plan_check":
            annotate_plan_ruling(data, r["cell"])
        elif r.get("check") == "calibration":
            data["calibration"]["note"] = r["note"]
        elif r.get("check") == "npz_check":
            for s in SCALES:
                data["npz_check"][s]["note"] = r["note"]


def annotate(ctx: Ctx, ev: Evidence, cmd: str) -> None:
    """An annotation run, with no database: `decision.reason` regenerated from the recorded bar (the decision
    itself must not move) and every ruling applied. Appends to `runs[]`."""
    dec = ev.data.get("decision") or {}
    fresh = finalize_decision(decide(ev.data.get("bar") or {}), dec.get("post_ship_check"))
    if (fresh["shipped"], fresh["passing"]) != (dec.get("shipped"), dec.get("passing")):
        raise Refused(f"refused: the recorded bar gives shipped {fresh['shipped']!r}, the evidence has "
                      f"{dec.get('shipped')!r}; an annotation run never changes the decision")
    record_run(ctx, ev, cmd)
    dec["reason"] = fresh["reason"]
    apply_rulings(ev.data)
    ev.save()


def _ruling_entry(ctx: Ctx, ref: str, cell: str | None, check: str, **fields) -> dict:
    return {"ref": ref, "cell": cell, "check": check, **fields, "recorded_at": now_iso(),
            "git_sha": head_sha(ctx.root), "script_sha256": script_sha(ctx.root)}


def cell_less_ruling(ctx: Ctx, ev: Evidence, check: str, ref: str, note: str) -> dict:
    """`report --ruling-check calibration|npz_check`: record a gate-keeper ruling whose `note` is written to
    `calibration.note` or to each scale's `npz_check.note`."""
    if check not in CELL_LESS_RULINGS:
        raise Refused(f"refused: --ruling-check is one of {', '.join(CELL_LESS_RULINGS)}")
    if not (ref and note):
        raise Refused("refused: --ruling-check needs --ruling-ref and --note")
    if check == "calibration" and not (ev.data.get("calibration") or {}).get("window_id"):
        raise Refused("refused: no calibration recorded")
    if check == "npz_check" and not all((ev.data.get("npz_check") or {}).get(s) for s in SCALES):
        raise Refused("refused: npz_check is not recorded at both scales")
    if any(r.get("check") == check for r in ev.data.get("rulings") or []):
        raise Refused(f"refused: a {check} ruling is already recorded")
    ev.data.setdefault("rulings", []).append(_ruling_entry(ctx, ref, None, check, note=note))
    annotate(ctx, ev, f"report --ruling-check {check}")
    ctx.say(f"{check} ruling recorded ({ref})")
    return ev.data["rulings"][-1]


def plan_ruling(ctx: Ctx, ev: Evidence, key: str, ref: str, finding: str, effect: str) -> dict:
    """`report --plan-ruling`: record a gate-keeper ruling that the planner served an HNSW-setting cell by exact
    search. Appends to `rulings[]` and `runs[]` and labels that cell and the rows its figures appear in."""
    cells = ev.data.get("cells") or {}
    if key not in cells:
        raise Refused(f"refused: no cell {key}")
    cell = parse_cell(key.split("/", 1)[1])
    pc = cells[key].get("plan_check") or {}
    n = len(load_questions(ctx))
    if cell.search != "hnsw" or not cell.uses_vector:
        raise Refused(f"refused: {key} is not an HNSW-setting vector cell")
    if (pc.get("n_hnsw"), pc.get("n_no_vector_index"), pc.get("n_other")) != (0, n, 0):
        raise Refused(f"refused: {key}'s plan_check is not uniformly exact (0/{n}/0)")
    if cell.setting == (ev.data.get("decision") or {}).get("shipped"):
        raise Refused(f"refused: {cell.setting} is shipped; a shipped setting's plan is never ruled")
    if any(r.get("cell") == key and r.get("check") == "plan_check" for r in ev.data.get("rulings") or []):
        raise Refused(f"refused: a plan_check ruling for {key} is already recorded")
    if not (ref and finding and effect):
        raise Refused("refused: --plan-ruling needs --ruling-ref, --finding and --effect")
    scale = key.split("/", 1)[0]
    chunks = ((((ev.data.get("snapshot") or {}).get("before") or {}).get("databases") or {})
              .get(ctx.databases[scale]) or {}).get("chunks")
    overlap = (cells[key].get("ann") or {}).get("ann_overlap_at_40_mean")
    entry = _ruling_entry(ctx, ref, key, "plan_check", finding=finding, effect=effect)
    ev.data.setdefault("rulings", []).append(entry)
    cells[key]["search_used"] = EXACT_BY_PLANNER
    cells[key]["plan_note"] = (f"planner chose exact search at ef_search {cell.spec['ef_search']} on {chunks:,} "
                               f"chunks; overlap@40 = {overlap} is exact vs exact")
    annotate(ctx, ev, "report --plan-ruling")
    ctx.say(f"plan ruling recorded for {key} ({ref})")
    return entry


def report(ctx: Ctx, guard: Guard, ev: Evidence) -> dict:
    """`snapshot.after`, then attribution, bar, decision and answer from the recorded cells; no timing."""
    ev.data.setdefault("snapshot", {})["after"] = snapshot(ctx, guard)
    fill_ann(ctx, ev)
    out = analyse(ev.data)
    post = (ev.data.get("decision") or {}).get("post_ship_check")
    if post and post.get("setting") != out["decision"]["shipped"]:
        post = None
    dec = finalize_decision(out["decision"], post)
    out["answer"]["shipped"] = dec["shipped"]
    ev.data.update(attribution=out["attribution"], bar=out["bar"], decision=dec, answer=out["answer"], complete=True)
    apply_rulings(ev.data)
    ev.save()
    ctx.say(f"report: shipped {dec['shipped']} ({dec['reason']}); bar "
            + ", ".join(f"{c} {r}" for c, r in out["answer"]["bar_results"].items()))
    return dec


def unpatched_pass(ctx: Ctx, guard: Guard, database: str, scale: str) -> list[dict]:
    """One pass of the shipped, unpatched `search_permitted` (hybrid, top 8) over every question, untimed."""
    from app import retrieval

    source = ctx.sources[scale]
    conn = open_cell_conn(guard, database)
    try:
        out = []
        for q in load_questions(ctx):
            hits = retrieval.search_permitted(q["asker"], q["question"], K, mode="hybrid", conn=conn,
                                              source_dir=str(source))
            out.append({"top8": [h.chunk_id for h in hits], "docs": [h.doc_id for h in hits]})
        return out
    finally:
        conn.close()


def identity_check(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, cell_id: str,
                   databases: dict[str, str]) -> dict:
    """Unpatched `search_permitted` on `databases[scale]` returns the cell's top 8 for every question."""
    questions = load_questions(ctx)
    out: dict[str, Any] = {"cell": cell_id, "passed": True}
    for scale in SCALES:
        cell = ev.data["cells"][cell_key(scale, cell_id)]
        expected = {r["id"]: r["top8"] for r in cell["questions"]}
        lane = ungated_wait(ctx, budget, f"post-ship identity {scale}")
        records = unpatched_pass(ctx, guard, databases[scale], scale)
        differing = [q["id"] for q, r in zip(questions, records) if r["top8"] != expected.get(q["id"])]
        out[scale] = {"database": databases[scale], "n_questions": len(records),
                      "n_identical": len(records) - len(differing), "differing": differing, "lane_wait": lane}
        out["passed"] = out["passed"] and not differing and len(records) == len(expected)
    return out


def index_catalog(guard: Guard, database: str) -> dict:
    with guard.connect(database, vector=False) as conn:
        row = conn.execute(INDEX_CATALOG_SQL).fetchone()
    return {"reloptions": row[0] if row else None, "indisvalid": bool(row[1]) if row else False}


def migrated_check(ctx: Ctx, guard: Guard, ev: Evidence, budget: loadgate.Budget, spread10) -> dict:
    """S2 part (b): a fresh `raas_q1_s2mig_1x` copy, migrated through `guarded_migrate` with its explicit URL, has
    the m=32 index, valid, and fully recalls within max(spread10, 1) of the S2 cell at 1x."""
    name = scratch_name(ctx, "s2mig", "1x")
    rec: dict[str, Any] = {"database": name, "template": ctx.databases["1x"]}
    make_copy(ctx, guard, ev, budget, ctx.databases["1x"], name, rec)
    rec["migrated"] = guarded_migrate(url_for(name), guard)
    rec.update(index_catalog(guard, name))
    rec["lane_wait"] = ungated_wait(ctx, budget, f"post-ship recall pass {name}")
    scored = score_pass(load_questions(ctx), unpatched_pass(ctx, guard, name, "1x"), truth_for(ctx, "1x"))
    s2 = ev.data["cells"][cell_key("1x", "S2.hybrid")]
    mine = {r["id"] for r in scored["questions"] if r["fully_recalled"]}
    theirs = {r["id"] for r in s2["questions"] if r["fully_recalled"]}
    r_mig, r_s2 = scored["metrics"]["fully_recalled"], s2["metrics"]["fully_recalled"]
    tolerance = max(spread10 if _num(spread10) else 0, 1)
    rec.update(fully_recalled=r_mig, s2_fully_recalled=r_s2, difference=abs(r_mig - r_s2), tolerance=tolerance,
               within_tolerance=abs(r_mig - r_s2) <= tolerance,
               hard_fully_recalled=scored["metrics"]["hard_fully_recalled"],
               s2_hard_fully_recalled=s2["metrics"].get("hard_fully_recalled"), gross_flips=len(mine ^ theirs),
               reloptions_ok=rec["reloptions"] == MIG_RELOPTIONS)
    rec["passed"] = bool(rec["reloptions_ok"] and rec["indisvalid"] is True and rec["within_tolerance"])
    return rec


def post_ship(ctx: Ctx, guard: Guard, ev: Evidence, args) -> None:
    """`report --post-ship`: S1 identity on `raas`/`raas_10x`; S2 (a) identity on `raas_q1_s2_<scale>` and
    (b) the migrated 1x copy. An identity failure stops for a ruling; `--ruling` records an S2 ruling."""
    dec = ev.data.get("decision") or {}
    shipped = dec.get("shipped")
    if args.ruling:
        post = dec.get("post_ship_check")
        if not args.ruling_ref:
            raise Refused('refused: --ruling needs --ruling-ref "<gate-keeper id, date>"')
        if shipped != "S2" or not post or post.get("passed") is not False:
            raise Refused("refused: a ruling is recorded only for a shipped S2 whose post-ship check failed")
        post["ruling"] = {"decision": args.ruling, "ref": args.ruling_ref, "recorded_at": now_iso()}
        ev.data["decision"] = finalize_decision(dec, post)
        ev.data.setdefault("answer", {})["shipped"] = ev.data["decision"]["shipped"]
        ev.save()
        ctx.say(f"post-ship: ruling {args.ruling} recorded; shipped {ev.data['decision']['shipped']}")
        return
    if shipped in (None, "none"):
        ctx.say("post-ship: nothing shipped, nothing to check")
        return
    budget = budget_for(ctx, ev)
    if shipped.startswith("S1-"):
        ident = identity_check(ctx, guard, ev, budget, f"{shipped}.hybrid", dict(ctx.databases))
        post = {"setting": shipped, "identity": ident, "passed": ident["passed"], "checked_at": now_iso()}
    else:
        ident = identity_check(ctx, guard, ev, budget, "S2.hybrid", {s: scratch_name(ctx, "s2", s) for s in SCALES})
        post = {"setting": "S2", "identity": ident, "migrated_1x": None, "passed": False, "ruling": None,
                "checked_at": now_iso()}
        if ident["passed"]:
            spread10 = ((ev.data.get("bar") or {}).get("spreads") or {}).get("spread10")
            post["migrated_1x"] = migrated_check(ctx, guard, ev, budget, spread10)
            post["passed"] = post["migrated_1x"]["passed"]
    dec["post_ship_check"] = post
    ev.data["decision"] = dec
    ev.save()
    if not ident["passed"]:
        raise Stop("post_ship_identity", f"{shipped}: unpatched search_permitted differs from the cell's top 8 ("
                   + "; ".join(f"{s}: {len(ident[s]['differing'])} questions" for s in SCALES) + ")")
    ctx.say(f"post-ship: {shipped} passed {post['passed']}")


def cmd_report(ctx: Ctx, args) -> int:
    if args.ruling and not args.post_ship:
        raise Refused("refused: --ruling goes with --post-ship")
    modes = [m for m in ("plan_ruling", "ruling_check", "annotate") if getattr(args, m)]
    if modes:
        if len(modes) > 1 or args.post_ship or args.ruling:
            raise Refused("refused: --plan-ruling, --ruling-check and --annotate each go alone")
        with single_process(ctx):
            ev = Evidence.load(ctx.evidence_path)
            if args.plan_ruling:
                plan_ruling(ctx, ev, args.plan_ruling, args.ruling_ref, args.finding, args.effect)
            elif args.ruling_check:
                cell_less_ruling(ctx, ev, args.ruling_check, args.ruling_ref, args.note)
            else:
                annotate(ctx, ev, "report --annotate")
        return 0
    with single_process(ctx):
        ev = Evidence.load(ctx.evidence_path)
        record_run(ctx, ev, "report --post-ship" if args.post_ship else "report")
        guard = Guard(ev, raw_connect=ctx.raw_connect)
        try:
            if args.post_ship:
                post_ship(ctx, guard, ev, args)
            else:
                report(ctx, guard, ev)
        finally:
            guard.close_all()
            ev.save()
    return 0


def _parse_ts(ts: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(ts) if ts else None
    except ValueError:
        return None


class VerifyView:
    """The evidence as `verify` reads it: cells, windows by id, and the number of questions per pass."""

    def __init__(self, ctx: Ctx, data: dict):
        self.ctx, self.data = ctx, data
        self.prereg = data.get("preregistration") or {}
        self.cells = data.get("cells") or {}
        self.windows = data.get("windows") or []
        self.by_id = {w.get("id"): w for w in self.windows}
        self.n = len(load_questions(ctx))
        self.notes: dict[str, str] = {}

    def each(self):
        for key, entry in self.cells.items():
            yield key, parse_cell(key.split("/", 1)[1]), entry


def _v_complete(v: VerifyView) -> str | None:
    return None if v.data.get("complete") is True else "complete is not true (run report)"


def _v_cells(v: VerifyView) -> str | None:
    ids = list(v.prereg.get("cells") or ALL_CELLS)
    missing = [cell_key(s, c) for s in SCALES for c in ids if cell_key(s, c) not in v.cells]
    return f"missing cells: {', '.join(missing)}" if missing else None


def _v_latency(v: VerifyView) -> str | None:
    for key, cell, e in v.each():
        m, st = e.get("metrics") or {}, e.get("latency_status")
        figures = [m.get(k) for k in ("p50_ms", "p95_ms", "p95_question_median_ms")]
        if not cell.timed:
            if st != "not_timed" or any(f is not None for f in figures):
                return f"{key}: a recall-only cell must be not_timed with no latency figures"
            continue
        windows = [v.by_id.get(w) for w in e.get("window_ids") or []]
        if None in windows:
            return f"{key}: a window id has no windows[] entry"
        if st == "valid":
            if not any(w.get("valid") and w.get("kind") == "cell" for w in windows):
                return f"{key}: latency valid without a valid window"
            if not all(_num(f) for f in figures):
                return f"{key}: valid latency without p50, p95 and p95_question_median"
        elif st == "unconfirmed":
            if e.get("unconfirmed_reason") not in ("attempts", "gate_budget"):
                return f"{key}: unconfirmed without reason attempts or gate_budget"
            if any(f is not None for f in figures) or any(w.get("valid") for w in windows):
                return f"{key}: unconfirmed but has latency figures or a valid window"
        else:
            return f"{key}: timed cell with latency_status {st!r}"
    return None


def _v_generic_plans(v: VerifyView) -> str | None:
    for w in v.windows:
        if w.get("kind") not in ("cell", "calibration", "explain") or not w.get("started_at"):
            continue
        plans = (w.get("generic_plans"), w.get("vector_generic_plans"))
        if None in plans:
            return f"window {w.get('id')}: generic plan counts not recorded"
        if any(plans) and w.get("valid"):
            return f"window {w.get('id')}: valid with generic plans {plans}"
    for key, _, e in v.each():
        for p in e.get("passes") or []:
            if (p.get("generic_plans"), p.get("vector_generic_plans")) != (0, 0):
                return f"{key}: pass {p.get('pass_id')} has generic plans"
    return None


def _v_snapshot(v: VerifyView) -> str | None:
    snap = v.data.get("snapshot") or {}
    before, after = snap.get("before"), snap.get("after")
    if not snapshot_equal(before, after):
        return "snapshot.before and snapshot.after differ (or one is missing)"
    if not (before.get("marker_hit") and after.get("marker_hit")):
        return "marker_hit is not true"
    return None


def _v_statement_log(v: VerifyView) -> str | None:
    bad = statement_log_violations(v.data.get("statements") or [], v.data.get("statement_counts"))
    return bad[0] if bad else None


def _plan_ruled(v: VerifyView, key: str, cell: Cell, e: dict, pc: dict) -> bool:
    """The ruled exception: a recorded plan_check ruling for this cell, a uniformly exact plan, the cell labelled
    `exact_by_planner`, and its setting not shipped."""
    return (any(r.get("cell") == key and r.get("check") == "plan_check" for r in v.data.get("rulings") or [])
            and (pc.get("n_hnsw"), pc.get("n_no_vector_index"), pc.get("n_other")) == (0, v.n, 0)
            and e.get("search_used") == EXACT_BY_PLANNER
            and cell.setting != (v.data.get("decision") or {}).get("shipped"))


def _v_plan_check(v: VerifyView) -> str | None:
    ruled = []
    for key, cell, e in v.each():
        pc = e.get("plan_check")
        if not cell.uses_vector:
            if pc is not None:
                return f"{key}: keyword cell with a plan_check"
            continue
        if not pc:
            return f"{key}: no plan_check"
        want = (0, v.n) if cell.exact else (v.n, None)
        got = (pc.get("n_hnsw"), pc.get("n_no_vector_index") if cell.exact else None)
        if got != want:
            if not cell.exact and _plan_ruled(v, key, cell, e, pc):
                ruled.append(key)
                continue
            return f"{key}: plan_check n_hnsw/n_no_vector_index {got}, expected {want}"
    if ruled:
        v.notes["plan_check"] = "ruled: " + ", ".join(ruled)
    return None


def _v_other_bound(v: VerifyView) -> str | None:
    for key, cell, e in v.each():
        if cell.timed and e.get("latency_status") == "valid":
            if e.get("other_bound_ok") is not True:
                return f"{key}: other_bound_ok is not true"
            if set(e.get("stages") or {}) != set(STAGES):
                return f"{key}: stages missing for a valid timed cell"
        elif e.get("stages") is not None or e.get("other_bound_ok") is not None:
            return f"{key}: stages or other_bound_ok recorded without valid latency (R1)"
    return None


def _v_recall_from(v: VerifyView) -> str | None:
    for key, cell, e in v.each():
        rf = e.get("recall_from")
        if not cell.timed:
            if rf != "recall_only_pass":
                return f"{key}: recall-only cell with recall_from {rf!r}"
        elif rf == "first_pass":
            if e.get("recall_from_window_id") not in (e.get("window_ids") or []):
                return f"{key}: first_pass without its window"
        elif rf == "fallback_pass":
            if (e.get("latency_status"), e.get("unconfirmed_reason")) != ("unconfirmed", "gate_budget"):
                return f"{key}: fallback_pass on a cell not unconfirmed by gate_budget"
        else:
            return f"{key}: timed cell with recall_from {rf!r}"
    return None


def _v_n_calls(v: VerifyView) -> str | None:
    for key, _, e in v.each():
        first = e.get("recall_from") == "first_pass"
        want = TIMED_PASSES * v.n if first else v.n
        if (e.get("metrics") or {}).get("n_calls") != want:
            return f"{key}: n_calls {(e.get('metrics') or {}).get('n_calls')}, expected {want} (R2)"
        nd = e.get("nondeterministic_questions")
        if first != (isinstance(nd, int) and not isinstance(nd, bool)) or (not first and nd is not None):
            return f"{key}: nondeterministic_questions must be an integer for first_pass only (R2)"
    return None


def _v_embedded_texts(v: VerifyView) -> str | None:
    window_units = TIMED_PASSES * v.n
    for w in v.windows:
        if w.get("kind") in ("cell", "calibration") and w.get("started_at") and w.get("embedded_texts") != window_units:
            return f"window {w.get('id')}: embedded_texts {w.get('embedded_texts')}, expected {window_units} (R3)"
    for key, cell, e in v.each():
        per_pass = v.n if cell.uses_vector else 0
        for p in e.get("passes") or []:
            if p.get("embedded_texts") != per_pass:
                return f"{key}: pass {p.get('pass_id')} embedded_texts {p.get('embedded_texts')}, expected {per_pass}"
        want = window_units if e.get("recall_from") == "first_pass" else per_pass
        if e.get("embedded_texts") != want:
            return f"{key}: embedded_texts {e.get('embedded_texts')}, expected {want} (R3)"
    return None


def _v_leaks(v: VerifyView) -> str | None:
    for key, _, e in v.each():
        if (e.get("metrics") or {}).get("leak_rate") != 0:
            return f"{key}: served leak_rate {(e.get('metrics') or {}).get('leak_rate')}"
    if "CNRY-" in json.dumps(v.data, ensure_ascii=False):
        return "the evidence contains CNRY-"
    return None


def _v_bare_recall(v: VerifyView) -> str | None:
    found = bare_recall_keys({k: x for k, x in v.data.items() if k not in ("preregistration", "attribution")})
    return f"metric keys named bare recall: {', '.join(found[:5])}" if found else None


def _v_explain(v: VerifyView) -> str | None:
    want = min(EXPLAIN_N, v.n)
    for scale in SCALES:
        r = (v.data.get("explain") or {}).get(scale)
        if not r or r.get("status") != "valid":
            return f"explain {scale}: missing or not from a valid window"
        w = v.by_id.get(r.get("window_id"))
        if not w or w.get("kind") != "explain" or not w.get("valid"):
            return f"explain {scale}: window {r.get('window_id')} is not a valid explain window"
        for ranker in ("vector", "keyword"):
            rows = r.get(ranker) or []
            if len(rows) != want:
                return f"explain {scale}: {len(rows)} {ranker} entries, expected {want}"
            for row in rows:
                if not (ranker == "keyword" and "skipped" in row) and not set(EXPLAIN_FIELDS) <= set(row):
                    return f"explain {scale}: a {ranker} entry lacks {sorted(set(EXPLAIN_FIELDS) - set(row))}"
    return None


def _v_load_gate(v: VerifyView) -> str | None:
    lg = v.prereg.get("load_gate") or {}
    th = lg.get("thresholds") or {}
    if th != v.ctx.th.as_dict():
        return "the harness thresholds differ from the pre-registered ones"
    if lg.get("exclusive_patterns") != list(v.ctx.th.exclusive_patterns):
        return "E2 exclusive_patterns differ from the pre-registered ones"
    if lg.get("locks") != preregistration(v.ctx)["load_gate"]["locks"]:
        return "the lock rules differ from the pre-registered ones"
    if (v.data.get("gate_budget") or {}).get("budget_s") != lg.get("total_wait_budget_s"):
        return "gate_budget.budget_s differs from the pre-registered budget"
    builds = v.data.get("builds") or {}
    for w in v.windows:
        if not w.get("started_at"):
            continue
        if w.get("kind") == "build":
            workers = (builds.get(w.get("build")) or {}).get("workers")
            limit = th.get("base_1m", 0) + 1 + (workers if workers is not None else 2)
        else:
            limit = th.get("base_1m", 0) + th.get("own_allowance_query", 0)
        if w.get("limit_1m") != limit:
            return f"window {w.get('id')}: limit_1m {w.get('limit_1m')}, pre-registered {limit}"
    cal = v.data.get("calibration") or {}
    if not cal or (cal.get("status") == "measured" and not isinstance(cal.get("exceeds_allowance"), bool)):
        return "calibration missing or without exceeds_allowance"
    return None


def _v_prereg(v: VerifyView) -> str | None:
    sha = v.data.get("prereg_sha256")
    if prereg_sha(v.prereg) != sha:
        return "preregistration does not hash to prereg_sha256"
    for r in v.data.get("runs") or []:
        if r.get("prereg_sha256") != sha:
            return f"runs[] entry {r.get('cmd')} at {r.get('started_at')} has another prereg_sha256"
    for w in v.windows:
        if w.get("prereg_sha256") != sha:
            return f"window {w.get('id')} has another prereg_sha256"
    root = Path(v.ctx.root)
    tag = tag_sha(root)
    if tag is None:
        return f"{TAG} tag missing"
    if git(root, "merge-base", "--is-ancestor", tag, "HEAD").returncode != 0:
        return f"{TAG} is not an ancestor of HEAD"
    try:
        tagged = json.loads(file_at(root, tag, v.ctx.evidence_rel) or "")
    except ValueError:
        return f"{v.ctx.evidence_rel} at {TAG} is not JSON"
    if sorted(tagged) != ["prereg_sha256", "preregistration"] or tagged["prereg_sha256"] != sha \
            or canonical(tagged["preregistration"]) != canonical(v.prereg):
        return f"the file at {TAG} is not exactly this pre-registration"
    tag_time = _parse_ts(git(root, "show", "-s", "--format=%cI", tag).stdout.strip())
    for w in v.windows:
        started = _parse_ts(w.get("started_at"))
        if started is not None and (tag_time is None or started < tag_time):
            return f"window {w.get('id')} started before the {TAG} commit"
    return None


def _v_shipped(v: VerifyView) -> str | None:
    dec, bar_out = v.data.get("decision") or {}, v.data.get("bar") or {}
    expected = decide(bar_out)["shipped"]
    post = dec.get("post_ship_check")
    ruling = (post or {}).get("ruling")
    if ruling and ruling.get("decision") == "no_ship":
        if dec.get("shipped") != "none":
            return "a no_ship ruling is recorded but shipped is not none"
    elif dec.get("shipped") != expected:
        return f"shipped {dec.get('shipped')!r} is not what the bar gives ({expected!r})"
    if post is not None:
        if post.get("setting") != expected:
            return f"post_ship_check is for {post.get('setting')}, the bar ships {expected}"
        if not (post.get("passed") is True or (post.get("setting") == "S2" and ruling)):
            return "post_ship_check did not pass and no ruling is recorded"
    answer_ = v.data.get("answer") or {}
    missing = [f for f in ANSWER_FIELDS if f not in answer_]
    if missing:
        return f"answer lacks {', '.join(missing)}"
    if answer_.get("shipped") != dec.get("shipped"):
        return "answer.shipped differs from decision.shipped"
    valid_q = [s for s in QUALIFYING_10X if (v.cells.get(cell_key("10x", f"{s}.hybrid")) or {}).get(
        "latency_status") == "valid"]
    vq = answer_.get("valid_qualifying_10x") or {}
    if vq.get("count") != len(valid_q):
        return f"valid_qualifying_10x.count {vq.get('count')} but {len(valid_q)} qualifying cells are valid"
    if len(valid_q) < 3 and not vq.get("shortfall"):
        return "fewer than 3 valid qualifying 10x settings and no shortfall recorded"
    return None


def _v_builds(v: VerifyView) -> str | None:
    builds, nd = v.data.get("builds") or {}, v.data.get("near_duplicates") or {}
    before = ((v.data.get("snapshot") or {}).get("before") or {}).get("databases") or {}
    for scale in SCALES:
        for copy, spec in COPIES.items():
            name = scratch_name(v.ctx, copy, scale)
            b = builds.get(name)
            if not b:
                return f"build {name} missing"
            if (b.get("m"), b.get("ef_construction")) != (spec["m"], spec["ef_construction"]):
                return f"build {name}: m/ef_construction {(b.get('m'), b.get('ef_construction'))}"
            if spec["gated"]:
                if b.get("timing_status") not in ("valid", "unconfirmed"):
                    return f"build {name}: gated build with timing_status {b.get('timing_status')!r}"
                if b["timing_status"] == "valid" and not any(
                        (v.by_id.get(w) or {}).get("valid") for w in b.get("window_ids") or []):
                    return f"build {name}: valid timing without a valid window"
            elif b.get("timing_status") != "ungated" or b.get("window_ids"):
                return f"build {name}: D and C builds are ungated and have no window"
            if copy in ("dedup", "ctrl"):
                n_ex = (nd.get(scale) or {}).get("n_excluded")
                chunks = (before.get(b.get("template")) or {}).get("chunks")
                if b.get("n_deleted") != n_ex or b.get("chunks_after") != (None if chunks is None or n_ex is None
                                                                            else chunks - n_ex):
                    return f"build {name}: {b.get('n_deleted')} deleted, {b.get('chunks_after')} chunks left"
    return None


def _v_near_duplicates(v: VerifyView) -> str | None:
    for scale in SCALES:
        r = (v.data.get("near_duplicates") or {}).get(scale) or {}
        if not (r.get("npz_check") or {}).get("passed"):
            return f"near_duplicates {scale}: npz_check missing or failed"
        if r.get("n_control") != r.get("n_excluded") or r.get("n_excluded") is None:
            return f"near_duplicates {scale}: n_control {r.get('n_control')} != n_excluded {r.get('n_excluded')}"
    if ((v.data.get("displacement") or {}).get("summary")) is None:
        return "displacement summary missing"
    return None


def _v_cell_fields(v: VerifyView) -> str | None:
    for key, cell, e in v.each():
        if cell.search == "hnsw" and cell.uses_vector:
            ann = e.get("ann") or {}
            if ann.get("ann_overlap_at_40_mean") is None or ann.get("ann_overlap_at_40_min") is None \
                    or ann.get("underfilled_questions") is None:
                return f"{key}: ann_overlap_at_40 (mean, min) and underfilled_questions missing"
        if cell.acloff and (e.get("unpermitted_in_top8") is None or e.get("gold_not_openable") is None):
            return f"{key}: .acloff cell without unpermitted_in_top8 and gold_not_openable"
        if cell.acl == "post_filter" and e.get("pf_underfilled") is None:
            return f"{key}: PF cell without pf_underfilled"
    return None


EVIDENCE_MAX_BYTES = 5_000_000


def _v_evidence_size(v: VerifyView) -> str | None:
    size = os.path.getsize(v.ctx.evidence_path)
    if size >= EVIDENCE_MAX_BYTES:
        return f"{size:,} bytes, not under {EVIDENCE_MAX_BYTES:,}"
    v.notes["evidence_size"] = f"{size:,} bytes"
    return None


VERIFY_CHECKS = [
    ("complete", _v_complete), ("cells", _v_cells), ("latency", _v_latency), ("generic_plans", _v_generic_plans),
    ("snapshot", _v_snapshot), ("statement_log", _v_statement_log), ("plan_check", _v_plan_check),
    ("other_bound", _v_other_bound), ("recall_from", _v_recall_from), ("n_calls", _v_n_calls),
    ("embedded_texts", _v_embedded_texts), ("leaks", _v_leaks), ("bare_recall", _v_bare_recall),
    ("explain", _v_explain), ("load_gate", _v_load_gate), ("prereg", _v_prereg), ("shipped", _v_shipped),
    ("builds", _v_builds), ("near_duplicates", _v_near_duplicates), ("cell_fields", _v_cell_fields),
    ("evidence_size", _v_evidence_size),
]


def verify_evidence(ctx: Ctx) -> int:
    """AC-24, read-only: exits 1 naming the first failed check."""
    out = ctx.out or sys.stdout
    try:
        data = json.loads(ctx.evidence_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"FAIL evidence: {ctx.evidence_path} unreadable ({exc})", file=out)
        return 1
    view = VerifyView(ctx, data)
    for name, check in VERIFY_CHECKS:
        problem = check(view)
        if problem:
            print(f"FAIL {name}: {problem}", file=out)
            return 1
        print(f"ok {name}" + (f" ({view.notes[name]})" if name in view.notes else ""), file=out)
    post = (data.get("decision") or {}).get("post_ship_check")
    note = "" if post or (data.get("decision") or {}).get("shipped") == "none" else " (post_ship_check pending)"
    print(f"verify: all {len(VERIFY_CHECKS)} checks passed; shipped {data['decision']['shipped']}{note}", file=out)
    return 0


def verify_files(ctx: Ctx, base: str) -> int:
    """AC-21: `git diff --name-only BASE...HEAD` lists only the files allowed for `decision.shipped`."""
    out = ctx.out or sys.stdout
    diff = git(ctx.root, "diff", "--name-only", f"{base}...HEAD")
    if diff.returncode != 0:
        print(f"FAIL files: git diff {base}...HEAD failed: {diff.stderr.strip()}", file=out)
        return 1
    try:
        shipped = (json.loads(ctx.evidence_path.read_text(encoding="utf-8")).get("decision") or {}).get("shipped")
    except (OSError, ValueError):
        shipped = None
    shipped = shipped or "none"
    stray = [f for f in diff.stdout.splitlines() if f.strip() and f not in allowed_files(shipped)]
    if stray:
        print(f"FAIL files: not allowed for shipped {shipped}: {', '.join(stray)}", file=out)
        return 1
    print(f"ok files: {len(diff.stdout.splitlines())} changed, all allowed for shipped {shipped}", file=out)
    return 0


def cmd_verify(ctx: Ctx, args) -> int:
    return verify_files(ctx, args.files) if args.files else verify_evidence(ctx)


def cmd_cleanup(ctx: Ctx, args) -> int:
    """Drop the scratch databases (`^raas_q1_`), only when asked with `--yes`."""
    if not getattr(args, "yes", False):
        raise Refused("refused: cleanup drops every database matching "
                      f"^{ctx.scratch_prefix}; rerun with --yes to confirm")
    with single_process(ctx):
        guard = Guard(raw_connect=ctx.raw_connect)
        with guard.admin() as admin:
            names = [r[0] for r in admin.execute("SELECT datname FROM pg_database WHERE starts_with(datname, %s) "
                                                 "ORDER BY datname", (ctx.scratch_prefix,)).fetchall()]
            for name in names:
                admin.execute(f'DROP DATABASE "{name}"')
                ctx.say(f"cleanup: dropped {name}")
        if not names:
            ctx.say("cleanup: nothing to drop")
    return 0


# --- CLI ----------------------------------------------------------------------------------------------
def run_measuring(ctx: Ctx, cmd: str, fn) -> int:
    reason = refusal(ctx)
    if reason is not None:
        raise Refused(f"refused: {reason}")
    with single_process(ctx):
        ev = Evidence.load(ctx.evidence_path)
        record_run(ctx, ev, cmd)
        return fn(ctx, ev)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m scripts.attrib_10x", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prereg", *MEASURING):
        sub.add_parser(name)
    rep = sub.add_parser("report")
    rep.add_argument("--post-ship", action="store_true")
    rep.add_argument("--ruling", choices=("ship", "no_ship"))
    rep.add_argument("--ruling-ref")
    rep.add_argument("--plan-ruling", metavar="SCALE/CELL")
    rep.add_argument("--finding")
    rep.add_argument("--effect")
    rep.add_argument("--ruling-check", choices=CELL_LESS_RULINGS)
    rep.add_argument("--note")
    rep.add_argument("--annotate", action="store_true")
    ver = sub.add_parser("verify")
    ver.add_argument("--files", metavar="BASE")
    clean = sub.add_parser("cleanup")
    clean.add_argument("--yes", action="store_true")
    return ap


COMMANDS: dict[str, Any] = {
    "calibrate": measuring(lambda *a: step_calibrate(*a)),
    "step1": measuring(lambda *a: step_step1(*a)),
    "build": measuring(lambda *a: step_build(*a)),
    "grid": measuring(lambda *a: step_grid(*a)),
    "step2": measuring(lambda *a: step_step2(*a)),
    "report": lambda *a: cmd_report(*a),
    "verify": lambda *a: cmd_verify(*a),
    "cleanup": cmd_cleanup,
}


def command(name: str):
    def missing(*_a):
        raise NotImplementedError(f"subcommand {name} is not implemented")
    return COMMANDS.get(name, missing)


def main(argv: list[str] | None = None, ctx: Ctx | None = None) -> int:
    args = build_parser().parse_args(argv)
    ctx = ctx or Ctx()
    try:
        if args.cmd == "prereg":
            return cmd_prereg(ctx)
        if args.cmd in MEASURING:
            return run_measuring(ctx, args.cmd, lambda c, e: command(args.cmd)(c, e))
        return command(args.cmd)(ctx, args)
    except Refused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Stop as exc:
        print(f"stop for a ruling: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
