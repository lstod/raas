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
        conn.execute("SET LOCAL plan_cache_mode = force_custom_plan")
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        ef = max(100, int(candidates)) if ef_override is None else int(ef_override)
        conn.execute(f"SET LOCAL hnsw.ef_search = {ef:d}")
        if exact:
            conn.execute("SET LOCAL enable_indexscan = off")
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
    return loadgate.Budget.from_dict(ev.data.get("gate_budget"), ctx.th.total_wait_budget_s, persist=persist)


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
                 attempt: dict) -> dict:
    """One `windows[]` entry from a `run_gated` attempt (a gate timeout has no samples)."""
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
    ev.data.setdefault("windows", []).append(entry)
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
    built = None
    for a in out["attempts"]:
        wid = f"w-{scale}-build-{setting}-{a['attempt']}"
        window_entry(ctx, ev, wid=wid, kind="build", subject_key="build", subject=database, scale=scale, attempt=a)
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
    ev.save()
    return rec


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
    ver = sub.add_parser("verify")
    ver.add_argument("--files", metavar="BASE")
    clean = sub.add_parser("cleanup")
    clean.add_argument("--yes", action="store_true")
    return ap


COMMANDS: dict[str, Any] = {"cleanup": cmd_cleanup}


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
