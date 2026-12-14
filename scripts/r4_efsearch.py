"""Round 4's pre-registered `ef_search` test: 100, 200, 400, 800 and exact search on MiniLM, into
docs/evidence/efsearch.json.

    uv run python -m scripts.r4_efsearch preregister
    uv run python -m scripts.r4_efsearch verify
    uv run python -m scripts.r4_efsearch recall 1x|10x 1..3
    uv run python -m scripts.r4_efsearch manifest after_recall|after_windows
    uv run python -m scripts.r4_efsearch calibrate [--design B]
    uv run python -m scripts.r4_efsearch latency 1x|10x 1..3 [--exact] [--rerun]
    uv run python -m scripts.r4_efsearch bar [--check]
    uv run python -m scripts.r4_efsearch paid
    uv run python -m scripts.r4_efsearch report [--check-handoff PATH]
    uv run python -m scripts.r4_efsearch deviation --text T [--ruling ID]
    uv run python -m scripts.r4_efsearch ship --pr N --gate-run ID [--baseline-run ID] [--rebaseline-pr N]
        [--rebaseline-gate-run ID]

Every cell runs the same code from this worktree on round 3's arm A builds `raas_r3_a_{1x,10x}_{1,2,3}`, read
only: a cell sets `retrieval.vector.ef_search` in its child's loaded config; the exact cell keeps 100 and adds
round 3's `SET LOCAL enable_indexscan = off` for the child's life. Every statement the driver and its `_recall` and
`_worker` children send goes through `ReadOnlyConnection`; the paid children (`eval.run`, `eval.leak_sweep`) open
their own connections and are covered by `manifest` before and after them. Every command after `preregister`
runs `verify` first and refuses out of order.

Exit codes: 0 done (including `unconfirmed` windows below 10x), 1 crash or failed verify, 2 refused, 3 stop for a
gate-keeper ruling.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from app import config, db
from scripts import attrib_10x as attrib
from scripts import loadgate
from scripts import r3_ab as r3

ROOT = config.ROOT
EVIDENCE_REL = "docs/evidence/efsearch.json"
RUNS_REL = "runs/r4"
TAG = "r4-efsearch-prereg"
BASE = "4df676e"
BRANCH = "r4-efsearch"
SHIP_BRANCH = "r4-efsearch-ship"
QUESTIONS_REL = r3.QUESTIONS_REL
CONFIG_REL = "config/deployment.yaml"
LEDGER = r3.LEDGER
EF_LINE_RE = re.compile(r"^(\s+ef_search:\s*)(\d+)(\s+#.*)?$")

CELLS = {"100": 100, "200": 200, "400": 400, "800": 800, "exact": "SET LOCAL enable_indexscan = off at ef_search 100"}
LETTERS = {"A": "100", "B": "200", "C": "400", "D": "800", "X": "exact"}
LETTER_OF = {cell: letter for letter, cell in LETTERS.items()}
SHIPPED = "100"
CANDIDATES = ("200", "400", "800")
EXACT = "exact"
EXACT_SETTING = r3.EXACT_SETTING
RECALL_ORDER = {1: "ABCDX", 2: "XDCBA", 3: "ABCDX"}
WINDOW_ORDER = {1: "ABCDX BCDXA CDXAB DXABC XABCD", 2: "XDCBA AXDCB BAXDC CBAXD DCBAX",
                3: "CDXAB DXABC XABCD ABCDX BCDXA"}
WINDOW_ORDER_B = {1: "ABCD BCDA CDAB DABC", 2: "DCBA ADCB BADC CBAD", 3: "CDAB DABC ABCD BCDA"}
EXACT_ORDER = {n: order.replace("B", "X") for n, order in r3.PASS_ORDER.items()}
PAIR_ORDER = list(r3.PAIR_ORDER)
SCALES = ("1x", "10x")
BUILDS = (1, 2, 3)
SOURCES = dict(r3.SOURCES)
SOURCE_TREES = {"1x": "raas/source", "10x": "raas/runs/source-10x"}
EXPECTED = dict(r3.EXPECTED)
EMBEDDER = r3.EMBEDDERS["a"]
COLUMN_DIM = 384
RELOPTIONS = list(r3.RELOPTIONS)
MIGRATION = "004_s4_hnsw_m32_lexeme_df"
CANDIDATES_N = 40
QUESTIONS_N = 90
SERVER_SETTINGS = (*r3.SERVER_SETTINGS, "max_parallel_workers_per_gather", "max_parallel_workers",
                   "max_worker_processes", "enable_seqscan", "enable_indexscan", "enable_bitmapscan", "enable_sort")
HNSW_SETTINGS = ("hnsw.ef_search", "hnsw.iterative_scan", "hnsw.max_scan_tuples", "hnsw.scan_mem_multiplier")
EXCLUSIVE_PATTERNS = (*r3.EXCLUSIVE_PATTERNS, "scripts.r4_efsearch")
THRESHOLDS = loadgate.Thresholds(own_allowance_query=2.1, attempts=10, exclusive_patterns=EXCLUSIVE_PATTERNS)
T1_MIN_Q = 6
T4_MAX_P95_MS = 165.0
CALIBRATION_CAP = r3.CALIBRATION["cap"]
FOREIGN_CPU_MAX = 100.0
FROZEN_PATHS = ("app/retrieval.py", "config/deployment.yaml", "app/second_hop.py", "eval/retrieval.py",
                "scripts/r4_efsearch.py", "scripts/r3_ab.py", "scripts/loadgate.py", "scripts/attrib_10x.py",
                "eval/questions.yaml")
PAID_ORDER = ("A1", "W1", "W2", "A2", "A3", "W3")
EVAL_ARGS = ("--model", "real", "--judge", "real", "--max-usd", "1.5", "--source", "source")
LEAK_ARGS = ("--full", "--source-dir", "source")
TOLERANCES = {"judge_correct": 2, "refusal_accuracy": 2, "judge_faithful": 1}
EPS = 1e-9
HANDOFF_START = "<!-- RAAS-R4-FIGURES:START -->"
HANDOFF_END = "<!-- RAAS-R4-FIGURES:END -->"
REPLY_HEADING = "## Reply to the reviewer"

BAR = {
    "candidates": [200, 400, 800],
    "notation": "For cell c, scale s, build n: R = fully recalled of 74 answerable; H, N = hard and normal tier "
                "fully recalled; Q = paraphrase (hard_kind: paraphrase, answerable) fully recalled of 20; P = the "
                "window's p95 ms. med is the median over n = 1, 2, 3.",
    "T1": {"rule": "med Q(c,10x) >= 6", "min_q": T1_MIN_Q},
    "T2": {"rule": "med R(c,s) >= med R(100,s) for s = 1x and 10x"},
    "T3": {"rule": "med H(c,1x) >= med H(100,1x) and med N(c,1x) >= med N(100,1x)"},
    "T4": {"rule": "med P(c,10x) <= 165.0 ms over the three 10x windows; undecided if any 10x window ended "
                   "unconfirmed; P(c,10x,n) - P(100,10x,n) reported per window", "max_p95_ms": T4_MAX_P95_MS},
    "T5": {"rule": "0 leaked rows in every recall pass of every cell (exact included) and 0 served leaks in every "
                   "window for every cell; a single leak anywhere fails T5 for every candidate"},
    "T6": {"rule": "every plan check of c on all six builds has n_exact = 0 in both hops (all 90 questions); "
                   "otherwise c's cells are labelled `non-HNSW cell: <search_used>` and c fails T6"},
    "winner": "the smallest candidate passing T1 to T6",
    "free_result": "pass (winner W); undecided if no candidate passes and some candidate fails only T4-undecided; "
                   "else fail",
    "overall": "pass iff the free result is pass and the paid bar passes; undecided stays undecided; else fail",
    "unconfirmed_10x": "an unconfirmed 10x window stops the command (exit 3) for a gate-keeper ruling, which may "
                       "only re-run that window",
}
PAID = {
    "only_if": "free result pass, for the winner W only",
    "order": list(PAID_ORDER),
    "eval_run": "eval.run --model real --judge real --max-usd 1.5 --database raas_r3_a_1x_<n> --source source "
                "--run-id r4-<cell>-<n>, in a child that sets the cell's ef_search in its loaded config",
    "leak_sweep": "eval.leak_sweep --full --source-dir source at W on raas_r3_a_1x_1, DATABASE_URL for that build, "
                  f"RAAS_EMBEDDING_MODEL={EMBEDDER}, a fresh RAAS_TOKEN_SECRET",
    "tolerances": "mean judge-correct and refusal accuracy of W may not fall below A's by more than "
                  "max(spread_A, 2/n); faithfulness by more than max(spread_A, 1/n); n = 90",
    "must_hold": {"M1": "every run complete with 0 judge errors",
                  "M2": "8 of 8 permission-denied refused in every run",
                  "M3": "the full leak sweep at W: 0 leaks, 0 filter mismatches, 0 recheck failures (exit 0)",
                  "M4": "W's retrieval leak rate is 0 on every 1x build (W's 1x recall passes)",
                  "M5": "manifest unchanged after the paid stage"},
    "agent": "agent.live_eval is not run locally; the ship PR's gate runs it with W on CI's fresh build",
    "spend": "runs/costs.jsonl byte spans per run",
}
CALIBRATION_RULE = (
    "One gated window on raas_r3_a_10x_1 running the measured window's workload (five workers, warm-up and "
    "WINDOW_ORDER[1]); load samples only. Own load = the window's max 1-minute load sample minus the 1-minute load at "
    "open. Allowance = max(2.1, 1.1 x own, rounded up to 0.1), capped at 5.0. Redone (up to 10 attempts) if the host "
    "slept or any sample's foreign CPU is above 100 or unread. Design B (pre-registered): if 1.1 x own exceeds 5.0, "
    "`calibrate --design B` re-calibrates on the four-setting workload (WINDOW_ORDER_B[1]); the six windows run A to D "
    "only, and six more gated windows per build and scale time exact against 100 (EXACT_ORDER), reported, not barred, "
    "at the same allowance. The design follows from the calibration's own load only.")
DISCLOSURES = {
    "tuning_set": "The 90 eval questions were Q1's tuning set, and round 3's single-build exact-search control "
                  "pointed at this setting; gains on them may be biased upward (winner's curse).",
    "battery": "The workstation may run on battery; absolute p95s may not be comparable with round 3's AC-powered "
               "windows. The power source is recorded per window; paired differences against 100 are reported.",
    "planner_exact_1x": "At 1x the planner may choose an exact scan for larger ef_search; such cells are labelled "
                        "and their 1x figures are exact-search figures.",
    "agent_eval": "The local paid stage runs no agent eval; agent safety at W is first checked by the ship PR's gate.",
    "builds": "Round 3's arm A builds were measured with main at 47721a5; app/, config/, eval/retrieval.py and "
              "indexer/ are unchanged from it at 4df676e.",
    "outputs": "Per-question recall outputs and window calls live in runs/r4/, which git ignores; the evidence keeps "
               "each file's sha256, so `verify` recounts them only in a checkout that has those files.",
}
ROUND3_REFERENCE = {
    "label": "round 3, arm A (ef_search 100); exact search on build 1 only",
    "recall_100": {"1x": {"R": [55, 56, 56], "H": [27, 28, 27], "N": [28, 28, 29], "Q": [8, 9, 8]},
                   "10x": {"R": [48, 47, 48], "H": [19, 18, 18], "N": [29, 29, 30], "Q": [3, 3, 3]}},
    "exact_build_1": {"1x": {"R": 59, "Q": 12}, "10x": {"R": 58, "Q": 9}},
    "p95_100_ms": {"1x": [22.003, 21.824, 21.73], "10x": [71.005, 97.648, 82.497]},
}

WRITES_SQL = ("SELECT coalesce(sum(n_tup_ins + n_tup_upd + n_tup_del), 0), coalesce(sum(n_tup_hot_upd), 0) "
              "FROM pg_stat_user_tables")
MIGRATION_SQL = "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1"
RELOPTIONS_SQL = "SELECT reloptions FROM pg_class WHERE relname = 'chunks_embedding'"
EFFECTIVE_SQL = ("SELECT current_setting('hnsw.ef_search'), current_setting('hnsw.iterative_scan'), "
                 "current_setting('enable_indexscan')")
FORBIDDEN_CALLS = (*attrib.FORBIDDEN_CALLS, "set_config", "nextval", "setval", "pg_advisory", "lo_import",
                   "lo_unlink", "lo_create", "pg_reload_conf", "pg_rotate_logfile", "dblink", "pg_stat_reset",
                   "pg_switch_wal", "pg_create_restore_point", "txid_current")
INTO_RE = re.compile(r"\bINTO\b", re.I)
LOCKING_RE = re.compile(r"\bFOR\s+(NO\s+KEY\s+UPDATE|UPDATE|KEY\s+SHARE|SHARE)\b", re.I)


class Refused(Exception):
    """Exit 2: a refusal condition failed (named in the message)."""


class Stop(Exception):
    """Exit 3: stop for a gate-keeper ruling."""


class VerifyFailed(Exception):
    """Exit 1: `verify` found a problem."""


ProtectedTarget = r3.ProtectedTarget
now = r3.now
canonical = r3.canonical
block_sha256 = r3.block_sha256
sha256_file = r3.sha256_file
median = r3.median
pct = r3.pct
write_json_atomic = r3.write_json_atomic
git = r3.git
git_out = r3.git_out
rev = r3.rev
last_json = r3.last_json


def build_name(scale: str, n: int) -> str:
    return f"raas_r3_a_{scale}_{n}"


def key_of(scale: str, n: int) -> str:
    return f"{scale}_{n}"


def all_builds() -> list[tuple[str, int]]:
    return [(s, n) for s in SCALES for n in BUILDS]


def ef_value(cell: str) -> int:
    return 100 if cell == EXACT else int(cell)


def letters_of(order: str) -> list[str]:
    return list(dict.fromkeys(order.replace(" ", "")))


# --- statement guard (spec §3: every database is read only) -------------------------------------------------
def bare_sql(sql: str) -> str:
    return attrib._STRING.sub("''", attrib._strip_sql(sql)).upper()


class ReadOnlyConnection(r3.LoggedConnection):
    """Round 3's `LoggedConnection` with a stricter `admit`: on every database, `raas_r3_*` included, only
    SELECT/VALUES/TABLE, SHOW, SET (incl. SET LOCAL), transaction control and EXPLAIN of a read pass; a read that
    writes (`SELECT ... INTO`) or calls a state-changing function is refused too."""

    def admit(self, sql: str) -> None:
        st = attrib.classify(sql)
        kind = st.kind
        if kind == "SET" or kind in attrib.TRANSACTION_KINDS:
            key = f"SET {st.setting}" if kind == "SET" else "TRANSACTION"
            self.counts[key] = self.counts.get(key, 0) + 1
            return
        if kind == "SHOW":
            self.statements.append({"ts": now(), "database": self.database, "kind": kind,
                                    "sql_head": " ".join(sql.split())[:120]})
            return
        body = sql
        if kind == "EXPLAIN":
            body = attrib.explained(sql)
            inner = attrib.classify(body).kind
            if inner not in r3.READS:
                raise ProtectedTarget(f"EXPLAIN of a {inner} statement refused on {self.database!r}: read only")
        elif kind not in r3.READS:
            raise ProtectedTarget(f"{kind} refused on {self.database!r}: every database is read only")
        text = bare_sql(body)
        if ";" in text.strip().rstrip(";"):
            raise ProtectedTarget(f"more than one statement refused on {self.database!r}: read only")
        if INTO_RE.search(text):
            raise ProtectedTarget(f"SELECT ... INTO refused on {self.database!r}: read only")
        if LOCKING_RE.search(text):
            raise ProtectedTarget(f"row-locking read refused on {self.database!r}: read only")
        lowered = text.lower()
        for name in FORBIDDEN_CALLS:
            if name in lowered:
                raise ProtectedTarget(f"{name} refused on {self.database!r}: read only")


class Catalog:
    """Read-only catalog queries, one `ReadOnlyConnection` per database."""

    def __init__(self, ctx: "Ctx"):
        self.ctx = ctx
        self.statements: list[dict] = []
        self.counts: dict = {}

    @contextlib.contextmanager
    def conn(self, name: str):
        conn = ReadOnlyConnection(self.ctx.connect(r3.url_for(name)), name, self.statements, self.counts)
        try:
            yield conn
        finally:
            conn.close()

    def databases(self) -> list[str]:
        with self.conn("postgres") as c:
            return [r[0] for r in c.execute(r3.DATABASES_SQL).fetchall()]

    def autovacuum_active(self, names: list[str]) -> list[str]:
        with self.conn("postgres") as c:
            return [r[0] for r in c.execute(r3.AUTOVACUUM_SQL, (list(names),)).fetchall()]

    def watch_facts(self, name: str) -> dict:
        """What `manifest` re-reads: write counters, the index relfilenode and the chunk pairs' sha256."""
        with self.conn(name) as c:
            return self._watch(c)

    @staticmethod
    def _watch(c) -> dict:
        ins_upd_del, hot = c.execute(WRITES_SQL).fetchone()
        node = c.execute(r3.RELFILENODE_SQL).fetchone()
        pairs = [(str(cid), h) for cid, h in c.execute("SELECT chunk_id, chunk_hash FROM chunks").fetchall()]
        return {"writes": {"ins_upd_del": int(ins_upd_del), "hot_upd": int(hot)},
                "relfilenode": int(node[0]) if node else None, "chunk_pairs_sha256": r3.pairs_sha256(pairs)}

    def build_facts(self, name: str) -> dict:
        with self.conn(name) as c:
            facts = self._watch(c)
            dim = c.execute(r3.COLUMN_DIM_SQL).fetchone()
            emb = c.execute(r3.EMBEDDER_ROW_SQL).fetchone()
            rel = c.execute(RELOPTIONS_SQL).fetchone()
            mig = c.execute(MIGRATION_SQL).fetchone()
            facts.update(
                documents=int(c.execute("SELECT count(*) FROM documents").fetchone()[0]),
                chunks=int(c.execute("SELECT count(*) FROM chunks").fetchone()[0]),
                migration=mig[0] if mig else None,
                column_dim=int(dim[0]) if dim and dim[0] is not None else None,
                embedder=emb[0] if emb else None,
                reloptions=list(rel[0]) if rel and rel[0] is not None else None)
        return facts

    def server(self, probe_db: str) -> dict:
        """Server settings, pgvector's versions and the session defaults of `HNSW_SETTINGS` (after `SELECT
        NULL::vector` loads the library)."""
        with self.conn("postgres") as c:
            settings = {r[0]: f"{r[1]}{r[2] or ''}" for r in c.execute(
                "SELECT name, setting, unit FROM pg_settings WHERE name = ANY(%s) ORDER BY name",
                (list(SERVER_SETTINGS),)).fetchall()}
            row = c.execute("SELECT default_version FROM pg_available_extensions WHERE name = 'vector'").fetchone()
        with self.conn(probe_db) as c:
            c.execute("SELECT NULL::vector")
            hnsw = {s: c.execute("SELECT current_setting(%s, true)", (s,)).fetchone()[0] for s in HNSW_SETTINGS}
            ext = c.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        return {"settings": settings, "pgvector_default_version": row[0] if row else None,
                "pgvector_installed": ext[0] if ext else None, "hnsw_session_defaults": hnsw}


# --- context ------------------------------------------------------------------------------------------------
def power_source() -> dict:
    """`pmset -g batt`: the power source and battery percent."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {"source": None, "percent": None, "at": now()}
    src = re.search(r"'([^']+)'", out)
    percent = re.search(r"(\d+)%", out)
    return {"source": src.group(1) if src else None, "percent": int(percent.group(1)) if percent else None,
            "at": now()}


def remote_tag_commit(root: Path) -> str:
    res = git(root, "ls-remote", "--tags", "origin", f"refs/tags/{TAG}")
    return res.stdout.split()[0] if res.returncode == 0 and res.stdout.strip() else ""


@dataclass
class Ctx(r3.Ctx):
    th: loadgate.Thresholds = THRESHOLDS
    power: Callable[[], dict] = power_source
    remote_tag: Callable[[Path], str] = remote_tag_commit
    paid_runner: Callable[[list[str], dict, Path], subprocess.CompletedProcess] | None = None

    @property
    def evidence_path(self) -> Path:
        return self.root / EVIDENCE_REL

    def catalog(self):
        return (self.catalog_factory or Catalog)(self)


class Evidence(r3.Evidence):
    pass


def load_evidence(ctx: Ctx) -> Evidence:
    if not ctx.evidence_path.exists():
        return Evidence(ctx.evidence_path, {})
    return Evidence.load(ctx.evidence_path)


def self_cmd(op: str, *args: str) -> list[str]:
    return ["uv", "run", "python", "-m", "scripts.r4_efsearch", op, *args]


def child_env(ctx: Ctx, extra: dict | None = None) -> dict:
    return r3.child_env(ctx, {**r3.model_env(ctx), **(extra or {})})


def questions_of(ctx: Ctx) -> list[dict]:
    from eval.common import load_questions

    return load_questions(ctx.root / QUESTIONS_REL)


def truth_for(ctx: Ctx, scale: str):
    if ctx.truth_factory is not None:
        return ctx.truth_factory(scale)
    from eval.common import SourceTruth

    return SourceTruth(ctx.root / SOURCES[scale])


# --- ledger ----------------------------------------------------------------------------------------------------
def ledger_bytes(ctx: Ctx) -> bytes:
    path = ctx.root / LEDGER
    return path.read_bytes() if path.exists() else b""


def ledger_at(ctx: Ctx) -> dict:
    raw = ledger_bytes(ctx)
    lines, usd = r3.ledger_sum(raw)
    return {"bytes": len(raw), "lines": lines, "usd": usd}


def spanned(ctx: Ctx, call: Callable[[], Any]) -> tuple[Any, dict]:
    start = len(ledger_bytes(ctx))
    out = call()
    raw = ledger_bytes(ctx)
    return out, r3.ledger_span(raw, start, len(raw))


# --- pre-registration --------------------------------------------------------------------------------------
def current_branch(root: Path) -> str:
    return git_out(root, "rev-parse", "--abbrev-ref", "HEAD")


def blob_at(root: Path, ref: str, path: str) -> str:
    return git_out(root, "rev-parse", f"{ref}:{path}")


def worktree_blob(root: Path, path: str) -> str:
    return git_out(root, "hash-object", path) if (Path(root) / path).exists() else ""


def tree_facts(ctx: Ctx) -> dict:
    out = {}
    for scale, rel in SOURCE_TREES.items():
        p = ctx.brain_dir / rel
        if not p.is_dir():
            out[rel] = {"files": 0, "sha256": r3.ABSENT}
            continue
        listing = r3.tree_listing(p)
        out[rel] = {"files": listing.count("\n"), "sha256": hashlib.sha256(listing.encode()).hexdigest()}
    return out


def build_problems(facts: dict, scale: str) -> list[str]:
    want = {**EXPECTED[scale], "column_dim": COLUMN_DIM, "embedder": EMBEDDER, "reloptions": RELOPTIONS,
            "migration": MIGRATION}
    return [f"{k} {facts.get(k)!r} != {v!r}" for k, v in want.items() if facts.get(k) != v]


def prereg_block(ctx: Ctx, catalog) -> dict:
    databases = {}
    for scale, n in all_builds():
        name = build_name(scale, n)
        facts = catalog.build_facts(name)
        problems = build_problems(facts, scale)
        if problems:
            raise Refused(f"build_mismatch: {name}: {'; '.join(problems)}")
        databases[name] = facts
    return {
        "tag": TAG, "branch": BRANCH, "base": BASE, "origin_main": rev(ctx.root, "origin/main"),
        "commit": git_out(ctx.root, "rev-parse", "HEAD"), "created_at": now(),
        "cells": CELLS, "letters": LETTERS, "settings_fixed": {
            "embedder": EMBEDDER, "candidates": CANDIDATES_N, "top_k": 8, "iterative_scan": "relaxed_order",
            "plan_cache_mode": "force_custom_plan", "second_hop": True, "reloptions": RELOPTIONS,
            "exact": EXACT_SETTING},
        "databases": databases, "source_trees": tree_facts(ctx),
        "server": catalog.server(build_name("1x", 1)),
        "bar": BAR, "paid": PAID,
        "orders": {"recall": RECALL_ORDER, "window": WINDOW_ORDER, "window_b": WINDOW_ORDER_B, "exact_b": EXACT_ORDER,
                   "pairs": [list(p) for p in PAIR_ORDER], "paid": list(PAID_ORDER)},
        "calibration": {"rule": CALIBRATION_RULE, **r3.CALIBRATION, "foreign_cpu_max": FOREIGN_CPU_MAX},
        "thresholds": ctx.th.as_dict(),
        "frozen_paths": {p: blob_at(ctx.root, "HEAD", p) for p in FROZEN_PATHS},
        "disclosures": DISCLOSURES, "round3_reference": ROUND3_REFERENCE,
        "ledger_usd_at_prereg": ledger_at(ctx),
    }


def cmd_preregister(ctx: Ctx) -> int:
    if current_branch(ctx.root) != BRANCH:
        raise Refused(f"branch: preregister runs on {BRANCH}, not {current_branch(ctx.root)!r}")
    if not r3.clean(ctx.root):
        raise Refused("dirty_tree: commit or stash tracked changes first")
    if not r3.is_ancestor(ctx.root, "origin/main", "HEAD"):
        raise Refused("base: origin/main is not an ancestor of HEAD")
    if rev(ctx.root, TAG):
        raise Refused(f"tag_exists: {TAG}")
    ev = load_evidence(ctx)
    if ev.data.get("preregistration"):
        raise Refused(f"already_preregistered: {EVIDENCE_REL} holds a block")
    block = prereg_block(ctx, ctx.catalog())
    ev.data = {"preregistration": block, "prereg_sha256": block_sha256(block)}
    ev.save()
    ctx.say(f"preregister: block sha256 {ev.data['prereg_sha256']}; now commit only {EVIDENCE_REL}, tag {TAG}, "
            f"`git push origin {BRANCH} {TAG}`")
    return 0


# --- verify ------------------------------------------------------------------------------------------------
def config_exception(ctx: Ctx, data: dict, frozen_blob: str) -> bool:
    """On the ship branch only: the working tree's config differs from the frozen one by exactly the `ef_search:`
    value line, set to the winner, and the overall result is `pass`."""
    winner = (data.get("bar") or {}).get("winner")
    if (data.get("overall") or {}).get("result") != "pass" or winner is None:
        return False
    if current_branch(ctx.root) != SHIP_BRANCH:
        return False
    frozen = git_out(ctx.root, "cat-file", "-p", frozen_blob).splitlines()
    path = ctx.root / CONFIG_REL
    current = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if len(frozen) != len(current):
        return False
    diffs = [(a, b) for a, b in zip(frozen, current) if a != b]
    if len(diffs) != 1:
        return False
    a, b = (EF_LINE_RE.match(x) for x in diffs[0])
    return bool(a and b and a.group(1) == b.group(1) and (a.group(3) or "") == (b.group(3) or "")
                and b.group(2) == str(winner))


def recall_recount(ctx: Ctx, data: dict) -> list[str]:
    out = []
    questions = None
    for key, cells in (data.get("recall") or {}).items():
        for cell, rec in cells.items():
            path = ctx.root / rec.get("path", "")
            if not path.is_file() or sha256_file(path) != rec.get("sha256"):
                out.append(f"recall.{key}.{cell}: {rec.get('path')} is missing or changed")
                continue
            questions = questions if questions is not None else questions_of(ctx)
            again = recall_record_figures(json.loads(path.read_text(encoding="utf-8")), questions)
            for f in ("fully_recalled", "hard", "normal", "paraphrase", "mean_recall_at_8", "leaks"):
                if canonical(again[f]) != canonical(rec.get(f)):
                    out.append(f"recall.{key}.{cell}.{f} does not recount from {rec.get('path')}")
    return out


def latency_recount(ctx: Ctx, data: dict) -> list[str]:
    out = []
    for key, rec in (data.get("latency") or {}).items():
        path = ctx.root / rec.get("calls_path", "")
        if not path.is_file() or sha256_file(path) != rec.get("calls_sha256"):
            out.append(f"latency.{key}: {rec.get('calls_path')} is missing or changed")
            continue
        if rec.get("status") != "valid":
            continue
        calls = json.loads(path.read_text(encoding="utf-8"))[rec["valid_window_id"]]
        for cell, c in rec["cells"].items():
            if pct([x["ms"] for p in calls[LETTER_OF[cell]] for x in p], 95) != c.get("p95_ms"):
                out.append(f"latency.{key}.{cell}.p95_ms does not recount from {rec['calls_path']}")
    return out


def verify_problems(ctx: Ctx, data: dict, remote: bool) -> list[str]:
    block = data.get("preregistration")
    if not block:
        return [f"no preregistration block in {EVIDENCE_REL}"]
    out = []
    if block_sha256(block) != data.get("prereg_sha256"):
        out.append("block sha256 differs from prereg_sha256")
    tag = rev(ctx.root, TAG)
    if not tag:
        return out + [f"tag {TAG} does not exist"]
    try:
        tagged = json.loads(git_out(ctx.root, "show", f"{TAG}:{EVIDENCE_REL}") or "{}")
    except ValueError:
        tagged = {}
    if canonical(tagged.get("preregistration")) != canonical(block) or \
            tagged.get("prereg_sha256") != data.get("prereg_sha256"):
        out.append(f"the block differs from the one at {TAG}")
    if remote and ctx.remote_tag(ctx.root) != tag:
        out.append(f"origin's {TAG} is not {tag[:12]} (push the tag before measuring)")
    for path, blob in block["frozen_paths"].items():
        at_head, in_tree = blob_at(ctx.root, "HEAD", path), worktree_blob(ctx.root, path)
        if at_head == blob and in_tree == blob:
            continue
        if path == CONFIG_REL and in_tree == at_head and config_exception(ctx, data, blob):
            continue
        out.append(f"frozen path {path} differs from its frozen blob {blob[:12]}")
    return out + recall_recount(ctx, data) + latency_recount(ctx, data) + record_problems(data)


def record_problems(data: dict) -> list[str]:
    """Every recall record's effective settings and recall order, the calibration, every window's pass order, and
    the stored bar and paid decision recompute."""
    out = []
    stopped = {s.get("key") for s in data.get("recall_stopped") or []}
    for key, cells in (data.get("recall") or {}).items():
        for cell, rec in cells.items():
            if rec.get("violations"):
                out.append(f"recall.{key}.{cell} holds violations")
            out += [f"recall.{key}.{cell}: {p}" for p in
                    effective_problems(cell, rec.get("effective_settings") or [], rec.get("plan_check") or {})]
        ran = "".join(r.get("letter", "?") for r in sorted(cells.values(), key=lambda r: r.get("started_ns") or 0))
        if key not in stopped and not RECALL_ORDER[int(key.rsplit("_", 1)[1])].startswith(ran):
            out.append(f"recall.{key} ran in order {ran}, not RECALL_ORDER")
    problem = calibration_problem(data)
    if problem:
        out.append(problem)
    for key, rec in (data.get("latency") or {}).items():
        want = window_order(data, rec.get("build"), bool(rec.get("exact_window")))
        if rec.get("order") != want:
            out.append(f"latency.{key} order {rec.get('order')!r} != {want!r}")
    bar = data.get("bar")
    if bar and (not recall_complete(data) or any(k not in (data.get("latency") or {}) for k in window_keys(data))):
        out.append("a bar is stored without every recall and window record")
    elif bar:
        again = {**decide_bar(data), "reported": reported(data)}
        if any(canonical(bar.get(k)) != canonical(v) for k, v in again.items()):
            out.append("the stored bar does not recompute from the records")
    paid = data.get("paid") or {}
    if paid.get("result"):
        again = decide_paid(data)
        if any(canonical(paid.get(k)) != canonical(v) for k, v in again.items()):
            out.append("the stored paid decision does not recompute from the records")
    return out


MEASURING = ("recall", "calibrate", "latency", "paid")


def require(ctx: Ctx, step: str, **kw) -> Evidence:
    ev = load_evidence(ctx)
    problems = verify_problems(ctx, ev.data, remote=step in MEASURING)
    if problems:
        raise VerifyFailed("; ".join(problems))
    reason = order_error(step, ev.data, **kw)
    if reason:
        raise Refused(reason)
    return ev


def record_run(ctx: Ctx, ev: Evidence, cmd: str, args: dict) -> dict:
    run = {"cmd": cmd, "args": args, "started_at": now(), "head": git_out(ctx.root, "rev-parse", "HEAD"),
           "script_sha256": sha256_file(ctx.root / "scripts/r4_efsearch.py")
           if (ctx.root / "scripts/r4_efsearch.py").exists() else None}
    if cmd in MEASURING:
        run["remote_tag_checked_at"] = now()
    ev.data.setdefault("runs", []).append(run)
    ev.save()
    return run


def finish_run(ev: Evidence, run: dict) -> None:
    run["finished_at"] = now()
    ev.save()


def cmd_verify(ctx: Ctx) -> int:
    ev = load_evidence(ctx)
    problems = verify_problems(ctx, ev.data, remote=True)
    for p in problems:
        ctx.say(f"verify: {p}")
    if problems:
        return 1
    ctx.say(f"verify: ok ({TAG} {rev(ctx.root, TAG)[:12]}, block {ev.data['prereg_sha256'][:12]})")
    return 0


# --- order -------------------------------------------------------------------------------------------------
def recall_complete(data: dict) -> bool:
    recall = data.get("recall") or {}
    return all(set(CELLS) <= set(recall.get(key_of(s, n)) or {}) for s, n in all_builds())


def manifest_ok(data: dict, label: str) -> bool:
    return any(m.get("label") == label and m.get("ok") for m in data.get("manifest") or [])


def design_of(data: dict) -> str | None:
    return (data.get("calibration") or {}).get("design")


def window_allowance(data: dict) -> float | None:
    cal = data.get("calibration") or {}
    if cal.get("design") == "B":
        return (cal.get("B") or {}).get("allowance")
    return (cal.get("A") or {}).get("allowance") if cal.get("design") == "A" else None


def window_keys(data: dict) -> list[str]:
    keys = [key_of(s, n) for s, n in PAIR_ORDER]
    if design_of(data) == "B":
        keys += [f"exact-{k}" for k in keys]
    return keys


def order_error(step: str, data: dict, *, scale: str | None = None, n: int | None = None, exact: bool = False,
                design: str | None = None) -> str | None:
    if step in ("recall", "manifest", "verify"):
        return None
    if step == "calibrate":
        if not recall_complete(data) or not manifest_ok(data, "after_recall"):
            return "out_of_order: recall passes on all six builds and `manifest after_recall` first"
        if design == "B" and (data.get("calibration") or {}).get("design") != "B":
            return "out_of_order: design B only when the five-cell calibration chose it"
        return None
    if step == "latency":
        if window_allowance(data) is None:
            return "out_of_order: calibrate first"
        latency = data.get("latency") or {}
        if exact:
            if design_of(data) != "B":
                return "design: exact windows exist only under design B"
            if any(key_of(s, b) not in latency for s, b in PAIR_ORDER):
                return "out_of_order: the six A-to-D windows first"
            prefix = "exact-"
        else:
            prefix = ""
        for s, b in PAIR_ORDER:
            if (s, b) == (scale, n):
                return None
            if f"{prefix}{key_of(s, b)}" not in latency:
                return f"out_of_order: windows run in PAIR_ORDER; {prefix}{key_of(s, b)} first"
        return None
    if step == "bar":
        latency = data.get("latency") or {}
        missing = [k for k in window_keys(data) if k not in latency]
        if not recall_complete(data) or missing:
            return f"out_of_order: recall and windows first (missing {missing})"
        if not manifest_ok(data, "after_windows"):
            return "out_of_order: `manifest after_windows` first"
        return None
    if step == "paid":
        bar = data.get("bar")
        if not bar:
            return "out_of_order: bar first"
        if bar.get("result") != "pass":
            return "free_bar_not_pass"
        return None
    if step in ("report", "ship"):
        return None if data.get("bar") else "out_of_order: bar first"
    return None


# --- children: cells ---------------------------------------------------------------------------------------
def set_cell(cell: str, retrieval_mod) -> contextlib.ExitStack:
    """Sets the cell in this process's loaded config; for exact, keeps 100 and applies `indexscan_off` until the
    returned stack closes."""
    if cell not in CELLS:
        raise ValueError(f"unknown cell {cell!r}")
    cfg = config.load()
    cfg["retrieval"].setdefault("vector", {})["ef_search"] = ef_value(cell)
    stack = contextlib.ExitStack()
    if cell == EXACT:
        stack.enter_context(r3.indexscan_off(retrieval_mod))
    return stack


@contextlib.contextmanager
def recording_calls(hop_mod, retrieval_mod, out: list):
    """Per `second_hop.search` call: whether the second hop fired and the rows each vector call returned."""
    orig_search, orig_ranker = hop_mod.search, retrieval_mod._vector_ranker

    def ranker(*args, **kwargs):
        rows = orig_ranker(*args, **kwargs)
        if out:
            out[-1]["vector_rows"].append(len(rows))
        return rows

    def search(*args, **kwargs):
        out.append({"vector_rows": [], "fired": None})
        res = orig_search(*args, **kwargs)
        out[-1]["fired"] = bool(res.fired)
        return res

    hop_mod.search, retrieval_mod._vector_ranker = search, ranker
    try:
        yield
    finally:
        hop_mod.search, retrieval_mod._vector_ranker = orig_search, orig_ranker


def settings_explainer(seen: list) -> Callable:
    """r3's `vector_explainer` for MiniLM, reading the effective settings inside the EXPLAIN's transaction."""
    def explain(conn, call: dict):
        from app import embed
        from app import retrieval as r

        where, params = r.acl_where(call["principals"], call["exclude_superseded"])
        qvec = embed.get_embedder().embed([call["query"]])[0]
        params = {**params, "qvec": r._vector_literal(qvec), "candidates": call["candidates"]}
        with conn.transaction():
            r._vector_settings(conn, call["candidates"])
            ef, iterative, indexscan = conn.execute(EFFECTIVE_SQL).fetchone()
            seen.append({"hnsw.ef_search": str(ef), "hnsw.iterative_scan": str(iterative),
                         "enable_indexscan": str(indexscan)})
            return conn.execute("EXPLAIN (FORMAT JSON) " + r.VECTOR_SQL.format(where=where), params).fetchone()[0]
    return explain


def readonly_connect(database: str):
    return ReadOnlyConnection(db.connect(r3.url_for(database), autocommit=True), database)


def child_recall(cell: str, database: str, scale: str, out_path: str) -> int:
    from app import retrieval
    from app import second_hop as hop
    from eval import retrieval as eval_retrieval
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)
    source = ROOT / SOURCES[scale]
    calls: list[dict] = []
    seen: list[dict] = []
    with set_cell(cell, retrieval), readonly_connect(database) as conn:
        conn.execute("SET plan_cache_mode = force_custom_plan")
        with recording_calls(hop, retrieval, calls):
            result = eval_retrieval.evaluate(questions, mode="hybrid", k=8, conn=conn, source=source, second_hop=True)
        generic = eval_retrieval.vector_generic_plans(conn)
        pc = r3.plan_check(conn, questions, str(source), hop.search, retrieval, settings_explainer(seen))
    effective = [dict(t) for t in sorted({tuple(sorted(s.items())) for s in seen})]
    data = {**r3.strip_timing(result), "vector_generic_plans": generic, "cell": cell, "ef_search": ef_value(cell),
            "database": database, "calls": calls, "plan_check": pc, "search_used": r3.search_used(pc),
            "effective_settings": effective, "n_explained": len(seen)}
    write_json_atomic(Path(out_path), data)
    print(json.dumps({"cell": cell, "database": database, "search_used": data["search_used"],
                      "effective_settings": effective}))
    return 0


def child_worker(cell: str, database: str, scale: str) -> int:
    from app import retrieval
    from app import second_hop as hop
    from eval.common import load_questions

    questions = load_questions(ROOT / QUESTIONS_REL)
    with set_cell(cell, retrieval):
        r3.WorkerServer(cell, lambda: readonly_connect(database), hop.search, questions, str(ROOT / SOURCES[scale]),
                        r3.shipped_lexeme_sql(retrieval, config)).serve(sys.stdin, sys.stdout)
    return 0


def child_paid(cell: str, database: str, run_id: str) -> int:
    from app import retrieval
    from eval import run as eval_run

    if cell == EXACT:
        raise ValueError("the paid stage never runs exact search")
    with set_cell(cell, retrieval):
        return eval_run.main([*EVAL_ARGS, "--database", database, "--run-id", run_id])


def child_leak(cell: str) -> int:
    from app import retrieval
    from eval import leak_sweep

    if cell == EXACT:
        raise ValueError("the leak sweep never runs exact search")
    with set_cell(cell, retrieval):
        return leak_sweep.main(list(LEAK_ARGS))


# --- server settings -------------------------------------------------------------------------------------------
def server_check(ctx: Ctx, ev: Evidence, catalog, where: str) -> dict:
    """Re-reads the frozen server settings; any difference stops the command (exit 3)."""
    frozen = ev.data["preregistration"]["server"]
    live = catalog.server(build_name("1x", 1))
    if canonical(live) != canonical(frozen):
        diff = sorted(k for k in set(frozen["settings"]) | set(live["settings"])
                      if frozen["settings"].get(k) != live["settings"].get(k))
        diff += [k for k in ("pgvector_default_version", "pgvector_installed", "hnsw_session_defaults")
                 if canonical(frozen.get(k)) != canonical(live.get(k))]
        ev.data.setdefault("server_changes", []).append({"at": now(), "where": where, "differs": diff, "live": live})
        ev.save()
        raise Stop(f"server_settings: {where}: {', '.join(diff)} differ from the block")
    return {"checked_at": now(), "where": where, "same": True}


# --- recall ------------------------------------------------------------------------------------------------
def mean_recall_at_8(rows: list[dict]) -> float | None:
    ans = [r for r in rows if r3.answerable(r)]
    if not ans:
        return None
    return round(sum(len(set(r["gold_docs"]) & set(r["retrieved_doc_ids"])) / len(set(r["gold_docs"]))
                     for r in ans) / len(ans), 6)


def short_calls(calls: list[dict]) -> dict:
    out = {"first": 0, "second": 0}
    for c in calls:
        for i, rows in enumerate(c["vector_rows"][:2]):
            if rows < CANDIDATES_N:
                out["first" if i == 0 else "second"] += 1
    return out


def recall_record_figures(data: dict, questions: list[dict]) -> dict:
    summary = r3.recall_summary(data, questions)
    rows = data.get("questions") or []
    calls = data.get("calls") or []
    return {**summary, "mean_recall_at_8": mean_recall_at_8(rows),
            "leaks": int(((data.get("metrics") or {}).get("overall") or {}).get("leaks") or 0),
            "short_vector_calls": short_calls(calls),
            "second_hop_fired": sum(1 for c in calls if c.get("fired")),
            "n_search_calls": len(calls)}


def effective_problems(cell: str, effective: list[dict], pc: dict) -> list[str]:
    want_ef, want_scan = str(ef_value(cell)), ("off" if cell == EXACT else "on")
    out = []
    if not effective:
        out.append("no effective settings read")
    for s in effective:
        if s.get("hnsw.ef_search") != want_ef:
            out.append(f"effective hnsw.ef_search {s.get('hnsw.ef_search')} != {want_ef}")
        if s.get("enable_indexscan") != want_scan:
            out.append(f"effective enable_indexscan {s.get('enable_indexscan')} != {want_scan}")
        if s.get("hnsw.iterative_scan") != "relaxed_order":
            out.append(f"effective hnsw.iterative_scan {s.get('hnsw.iterative_scan')} != relaxed_order")
    if cell == EXACT:
        out += [f"exact cell n_hnsw_{h} {pc[h]['n_hnsw']}" for h in ("first", "second") if pc[h]["n_hnsw"] != 0]
    return out


def recall_violations(data: dict, rec: dict) -> list[str]:
    out = r3.recall_violations(data, rec)
    if rec["n_search_calls"] != QUESTIONS_N:
        out.append(f"{rec['n_search_calls']} search calls recorded, not {QUESTIONS_N}")
    return out + effective_problems(data["cell"], data.get("effective_settings") or [], data["plan_check"])


def cell_label(cell: str, used: str) -> str | None:
    if cell == EXACT:
        return None
    return None if used == "hnsw" else f"non-HNSW cell: {used}"


def run_recall_child(ctx: Ctx, cell: str, scale: str, n: int, out_rel: str) -> subprocess.CompletedProcess:
    database = build_name(scale, n)
    return ctx.runner(self_cmd("_recall", "--cell", cell, "--database", database, "--scale", scale,
                               "--out", str(ctx.root / out_rel)),
                      child_env(ctx, {"DATABASE_URL": r3.url_for(database)}), ctx.root)


def cmd_recall(ctx: Ctx, scale: str, n: int) -> int:
    if scale not in SCALES or n not in BUILDS:
        raise Refused(f"bad_name: recall {scale} {n}")
    ev = require(ctx, "recall", scale=scale, n=n)
    key = key_of(scale, n)
    done = ev.data.get("recall", {}).get(key) or {}
    if set(CELLS) <= set(done):
        ctx.say(f"recall: {key} already recorded; skipped")
        return 0
    run = record_run(ctx, ev, "recall", {"scale": scale, "n": n})
    catalog = ctx.catalog()
    questions = questions_of(ctx)
    (ctx.root / RUNS_REL).mkdir(parents=True, exist_ok=True)
    for letter in RECALL_ORDER[n]:
        cell = LETTERS[letter]
        if cell in done:
            continue
        check = server_check(ctx, ev, catalog, f"recall {key} {cell}")
        out_rel = f"{RUNS_REL}/recall-{key}-{cell}.json"
        started_at, started_ns = now(), time.time_ns()
        res = run_recall_child(ctx, cell, scale, n, out_rel)
        if res.returncode != 0:
            raise RuntimeError(f"_recall exited {res.returncode} on {build_name(scale, n)} cell {cell}")
        path = ctx.root / out_rel
        data = json.loads(path.read_text(encoding="utf-8"))
        rec = recall_record_figures(data, questions)
        rec.update(cell=cell, letter=letter, ef_search=ef_value(cell), database=build_name(scale, n), path=out_rel,
                   sha256=sha256_file(path), plan_check=data["plan_check"], search_used=data["search_used"],
                   effective_settings=data["effective_settings"], n_explained=data["n_explained"],
                   cell_label=cell_label(cell, data["search_used"]), server_check=check, started_at=started_at,
                   started_ns=started_ns, finished_at=now())
        violations = recall_violations(data, rec)
        rec["violations"] = violations
        if violations:
            ev.data.setdefault("recall_stopped", []).append({"key": key, **rec})
            ev.save()
            raise Stop(f"recall_protocol: {key} {cell}: {'; '.join(violations)}")
        ev.data.setdefault("recall", {}).setdefault(key, {})[cell] = rec
        ev.save()
        sh = rec["short_vector_calls"]
        ctx.say(f"recall: {key} {letter}({cell}) R {rec['fully_recalled']} H {rec['hard']} N {rec['normal']} "
                f"Q {rec['paraphrase']['fully_recalled']} mean {rec['mean_recall_at_8']:.2f} plan "
                f"{rec['search_used']} short {sh['first']}/{sh['second']} fired {rec['second_hop_fired']}")
    ev.data.setdefault("statements", []).extend(catalog.statements)
    finish_run(ev, run)
    return 0


# --- manifest ----------------------------------------------------------------------------------------------
MANIFEST_LABELS = ("after_recall", "after_windows", "before_paid", "after_paid")


def manifest_check(ctx: Ctx, ev: Evidence, label: str) -> dict:
    block = ev.data["preregistration"]
    catalog = ctx.catalog()
    diffs = []
    live = {}
    for scale, n in all_builds():
        name = build_name(scale, n)
        facts = catalog.watch_facts(name)
        live[name] = facts
        for k, v in facts.items():
            if canonical(v) != canonical(block["databases"][name].get(k)):
                diffs.append(f"{name}.{k}")
    trees = tree_facts(ctx)
    diffs += [f"source_trees.{rel}" for rel, v in trees.items()
              if canonical(v) != canonical(block["source_trees"].get(rel))]
    rec = {"label": label, "at": now(), "ok": not diffs, "differences": diffs, "databases": live, "source_trees": trees}
    ev.data.setdefault("manifest", []).append(rec)
    ev.save()
    if diffs:
        raise Stop(f"manifest {label}: {', '.join(diffs)} differ from the block")
    ctx.say(f"manifest {label}: six builds and both source trees match the block")
    return rec


def cmd_manifest(ctx: Ctx, label: str) -> int:
    if label not in MANIFEST_LABELS[:2]:
        raise Refused(f"bad_label: manifest {label}")
    ev = require(ctx, "manifest")
    if label == "after_recall" and not recall_complete(ev.data):
        raise Refused("out_of_order: after_recall needs all 30 recall records")
    if label == "after_windows" and any(k not in (ev.data.get("latency") or {}) for k in window_keys(ev.data)):
        raise Refused("out_of_order: after_windows needs every window record")
    manifest_check(ctx, ev, label)
    return 0


# --- latency windows ------------------------------------------------------------------------------------------
def proc_worker(ctx: Ctx, cell: str, database: str, scale: str) -> r3.ProcWorker:
    return r3.ProcWorker(self_cmd("_worker", "--cell", cell, "--database", database, "--scale", scale), ctx.root,
                         child_env(ctx, {"DATABASE_URL": r3.url_for(database)}))


def run_window(ctx: Ctx, workers: dict, order: str) -> dict:
    """Inside one gated window: open and warm up every cell in the first round's order, the passes in `order`,
    then `stats` per cell; one command in flight at a time."""
    letters = letters_of(order)
    power_open = ctx.power()
    start = {L: workers[L].request({"cmd": "open"}) for L in letters}
    for L in letters:
        workers[L].request({"cmd": "warmup"})
    passes: dict[str, list] = {L: [] for L in letters}
    for L in order.replace(" ", ""):
        passes[L].append(workers[L].request({"cmd": "pass"})["calls"])
    end = {L: workers[L].request({"cmd": "stats"}) for L in letters}
    return {"start": start, "end": end, "passes": passes, "power": {"open": power_open, "close": ctx.power()}}


def window_invalid(result: dict) -> str | None:
    """A generic plan, a changed relfilenode, or a changed autovacuum/autoanalyze counter on any cell."""
    cells = sorted(result["end"])
    if any(result["end"][L].get("generic_plans") for L in cells):
        return "generic_plans"
    if any(result["start"][L].get("relfilenode") != result["end"][L].get("relfilenode") for L in cells):
        return "relfilenode"
    for L in cells:
        s, e = result["start"][L]["table_stats"], result["end"][L]["table_stats"]
        if any(s.get(k) != e.get(k) for k in r3.AUTOVACUUM_FIELDS):
            return "autovacuum"
    return None


def query_budget(ctx: Ctx, ev: Evidence) -> loadgate.Budget:
    def persist(b: loadgate.Budget) -> None:
        ev.data["gate_budget"] = b.to_dict()
        ev.save()
    return loadgate.Budget.from_dict(ev.data.get("gate_budget"), budget_s=ctx.th.total_wait_budget_s, persist=persist)


def start_workers(ctx: Ctx, letters: list[str], database: str, scale: str) -> dict:
    factory = ctx.worker_factory or proc_worker
    return {L: factory(ctx, LETTERS[L], database, scale) for L in letters}


def close_workers(workers: dict) -> None:
    for w in workers.values():
        w.close()


def cell_figures(passes: list[list[dict]]) -> dict:
    fig = r3.arm_figures(passes, [])
    fig.pop("lexeme_lookup_ms", None)
    return fig


def own_load(window: dict) -> float:
    return round(max(s[1] for s in window["load_samples"]) - window["gate"]["load_at_open"][0], 2)


def calibration_redo(record: dict) -> str | None:
    """A calibration window is redone if the host slept or any sample's foreign CPU is above 100 (or unread)."""
    if record["slept_s"] > THRESHOLDS.sleep_tolerance_s:
        return "slept"
    if any(s[4] is None or s[4] > FOREIGN_CPU_MAX for s in record["load_samples"]):
        return "foreign_cpu"
    return None


def design_for(own: float) -> str:
    return "B" if r3.CALIBRATION["factor"] * own > CALIBRATION_CAP + EPS else "A"


def cmd_calibrate(ctx: Ctx, design: str = "A") -> int:
    if design not in ("A", "B"):
        raise Refused(f"bad_design: {design}")
    ev = require(ctx, "calibrate", design=design)
    cal = ev.data.get("calibration") or {}
    if (cal.get(design) or {}).get("allowance") is not None:
        ctx.say(f"calibrate: design {design} calibration recorded; skipped")
        return 0
    run = record_run(ctx, ev, "calibrate", {"design": design})
    catalog = ctx.catalog()
    check = server_check(ctx, ev, catalog, f"calibrate {design}")
    database = build_name("10x", 1)
    order = WINDOW_ORDER[1] if design == "A" else WINDOW_ORDER_B[1]
    workers = start_workers(ctx, letters_of(order), database, "10x")
    try:
        out = r3.gated_attempts(ctx, ctx.th, catalog, [database], query_budget(ctx, ev), f"r4-calibrate-{design}",
                                lambda: {"power": run_window(ctx, workers, order)["power"]},
                                lambda record, result: calibration_redo(record))
    finally:
        close_workers(workers)
    attempts = [{"attempt": a["attempt"], "id": a["id"], "redo_reason": a["invalid_reason"], "detail": a.get("detail"),
                 "power": (a["result"] or {}).get("power"),
                 "window": None if a["window"] is None else {k: a["window"].get(k) for k in (
                     "started_at", "finished_at", "load_samples", "load_max_1m", "load_mean_1m", "foreign_cpu_max",
                     "slept_s", "gate", "autovacuum")}} for a in out["attempts"]]
    rec: dict = {"database": database, "order": order, "attempts": attempts, "used_attempt": out["valid_attempt"],
                 "status": out["status"], "reason": out["reason"], "server_check": check, "finished_at": now()}
    if out["status"] == "valid":
        own = own_load(attempts[out["valid_attempt"] - 1]["window"])
        rec.update(own_load=own, allowance=r3.calibration_allowance([own]), over_cap=design_for(own) == "B")
    cal[design] = rec
    if design == "A" and out["status"] == "valid":
        cal["design"] = design_for(rec["own_load"])
    cal["rule"] = CALIBRATION_RULE
    ev.data["calibration"] = cal
    ev.data.setdefault("statements", []).extend(catalog.statements)
    finish_run(ev, run)
    if out["status"] != "valid":
        raise Stop(f"calibration {design}: no usable window after {len(attempts)} attempt(s) ({out['reason']})")
    ctx.say(f"calibrate {design}: own load {rec['own_load']}; allowance {rec['allowance']}; design "
            f"{cal.get('design')}")
    return 0


def calibration_problem(data: dict) -> str | None:
    cal = data.get("calibration") or {}
    if re.search(r"p50|p95|\"ms\"", json.dumps(cal)):
        return "calibration holds a latency figure"
    for d in ("A", "B"):
        rec = cal.get(d)
        if not rec or rec.get("status") != "valid":
            continue
        used = rec["attempts"][rec["used_attempt"] - 1]
        if used["redo_reason"] is not None:
            return f"calibration.{d} uses an attempt that had to be redone"
        own = own_load(used["window"])
        if own != rec["own_load"] or r3.calibration_allowance([own]) != rec["allowance"]:
            return f"calibration.{d} own load or allowance does not recompute"
    if cal.get("A", {}).get("status") == "valid" and cal.get("design") != design_for(cal["A"]["own_load"]):
        return "calibration.design does not follow from the own load"
    return None


def window_order(data: dict, n: int, exact: bool) -> str:
    if exact:
        return EXACT_ORDER[n]
    return WINDOW_ORDER_B[n] if design_of(data) == "B" else WINDOW_ORDER[n]


def cmd_latency(ctx: Ctx, scale: str, n: int, exact: bool = False, rerun: bool = False) -> int:
    if scale not in SCALES or n not in BUILDS:
        raise Refused(f"bad_name: latency {scale} {n}")
    ev = require(ctx, "latency", scale=scale, n=n, exact=exact)
    key = ("exact-" if exact else "") + key_of(scale, n)
    prior = (ev.data.get("latency") or {}).get(key)
    if prior is not None:
        if prior.get("status") == "valid" or not rerun:
            ctx.say(f"latency: {key} already recorded ({prior.get('status')}); skipped")
            return 0
        ev.data.setdefault("superseded_windows", []).append(prior)
    run = record_run(ctx, ev, "latency", {"scale": scale, "n": n, "exact": exact, "rerun": rerun})
    catalog = ctx.catalog()
    check = server_check(ctx, ev, catalog, f"latency {key}")
    allowance = float(window_allowance(ev.data))
    th = replace(ctx.th, own_allowance_query=allowance)
    database = build_name(scale, n)
    order = window_order(ev.data, n, exact)
    letters = letters_of(order)
    questions = questions_of(ctx)
    truth = truth_for(ctx, scale)
    started_at = now()
    workers = start_workers(ctx, letters, database, scale)
    try:
        out = r3.gated_attempts(ctx, th, catalog, [database], query_budget(ctx, ev), f"r4-{key}",
                                lambda: run_window(ctx, workers, order),
                                lambda record, result: record["invalid_reason"] or window_invalid(result))
    finally:
        close_workers(workers)
    valid = out["status"] == "valid"
    final = next((a for a in out["attempts"] if a["valid"]), None)
    leaks = {L: 0 for L in letters}
    calls_dump: dict = {}
    for att in out["attempts"]:
        if att["result"] is not None:
            calls_dump[att["id"]] = att["result"]["passes"]
            for L in letters:
                leaks[L] += r3.served_leaks(att["result"]["passes"][L], questions, truth)
    calls_rel = f"{RUNS_REL}/latency-{key}.json"
    write_json_atomic(ctx.root / calls_rel, calls_dump)
    cells: dict = {}
    for L in letters:
        cell = LETTERS[L]
        c: dict = {"letter": L, "served_leaks": leaks[L]}
        if final is not None:
            res = final["result"]
            c.update(cell_figures(res["passes"][L]), generic_plans=res["end"][L]["generic_plans"],
                     relfilenode=res["end"][L]["relfilenode"],
                     statement_counts=res["end"][L].get("statement_counts"),
                     table_stats={"window_start": res["start"][L]["table_stats"],
                                  "window_end": res["end"][L]["table_stats"]})
        cells[cell] = c
    diffs = {}
    if valid:
        base = cells[SHIPPED]["p95_ms"]
        diffs = {cell: round(c["p95_ms"] - base, 3) for cell, c in cells.items() if cell != SHIPPED}
    windows = [{"id": a["id"], "attempt": a["attempt"], "valid": a["valid"], "invalid_reason": a["invalid_reason"],
                "detail": a.get("detail"), **({k: v for k, v in (a["window"] or {}).items()}),
                "power": (a["result"] or {}).get("power")} for a in out["attempts"]]
    rec = {"key": key, "database": database, "scale": scale, "build": n, "exact_window": exact, "order": order,
           "status": "valid" if valid else "unconfirmed", "reason": out["reason"], "attempts": len(out["attempts"]),
           "valid_attempt": out["valid_attempt"], "valid_window_id": final["id"] if final else None,
           "allowance": allowance, "limit_1m": th.limit_1m("query"), "thresholds": th.as_dict(),
           "autovacuum_wait_s": out["autovacuum_wait_s"], "power": (final or {}).get("result", {}).get("power")
           if final else None, "cells": cells, "p95_diff_ms": diffs, "calls_path": calls_rel,
           "calls_sha256": sha256_file(ctx.root / calls_rel), "windows": windows, "server_check": check,
           "started_at": started_at, "finished_at": now()}
    if not valid and out["reason"] == "gate_budget":
        query_budget(ctx, ev).mark_unconfirmed(key)
    ev.data.setdefault("latency", {})[key] = rec
    ev.data.setdefault("statements", []).extend(catalog.statements)
    finish_run(ev, run)
    p95s = " ".join(f"{LETTER_OF[c]}({c}) {v.get('p95_ms')}" for c, v in cells.items())
    ctx.say(f"latency: {key} {rec['status']} after {rec['attempts']} attempt(s); p95 {p95s}")
    if not valid and scale == "10x" and not exact:
        raise Stop(f"unconfirmed_10x: {key} ended unconfirmed ({out['reason']}); a ruling may only re-run it")
    return 0


# --- the bar -----------------------------------------------------------------------------------------------
def rec_value(rec: dict, f: str) -> Any:
    return rec["paraphrase"]["fully_recalled"] if f == "Q" else rec[{"R": "fully_recalled", "H": "hard",
                                                                       "N": "normal"}[f]]


def col(data: dict, cell: str, scale: str, f: str) -> list:
    return [rec_value(data["recall"][key_of(scale, n)][cell], f) for n in BUILDS]


def p95_col(data: dict, cell: str, scale: str, exact_windows: bool = False) -> list:
    prefix = "exact-" if exact_windows else ""
    return [((data["latency"].get(f"{prefix}{key_of(scale, n)}") or {}).get("cells", {}).get(cell) or {})
            .get("p95_ms") for n in BUILDS]


def p95_cell(data: dict, cell: str, scale: str) -> list:
    """The cell's p95 per build: from the measured windows, or for exact under design B its own windows."""
    return p95_col(data, cell, scale, exact_windows=(cell == EXACT and design_of(data) == "B"))


def total_leaks(data: dict) -> dict:
    recall = sum(rec["leaks"] for cells in data["recall"].values() for rec in cells.values())
    served = sum(c["served_leaks"] for w in data["latency"].values() for c in w["cells"].values())
    return {"recall_rows": recall, "served": served}


def decide_bar(data: dict) -> dict:
    t4_undecided = any((data["latency"].get(key_of("10x", n)) or {}).get("status") != "valid" for n in BUILDS)
    leaks = total_leaks(data)
    t5 = leaks["recall_rows"] == 0 and leaks["served"] == 0
    base = {(s, f): median(col(data, SHIPPED, s, f)) for s in SCALES for f in "RHNQ"}
    clauses = {}
    for c in CANDIDATES:
        q10 = col(data, c, "10x", "Q")
        med = {(s, f): median(col(data, c, s, f)) for s in SCALES for f in "RHN"}
        p10 = p95_col(data, c, "10x")
        p_med = None if t4_undecided or None in p10 else median(p10)
        plans = {key_of(s, n): data["recall"][key_of(s, n)][c]["plan_check"] for s, n in all_builds()}
        labels = sorted({data["recall"][k][c]["cell_label"] for k in plans} - {None})
        cl = {
            "T1": {"Q_10x": q10, "med": median(q10), "pass": median(q10) >= T1_MIN_Q},
            "T2": {"med_R": {s: med[(s, "R")] for s in SCALES}, "med_R_100": {s: base[(s, "R")] for s in SCALES},
                   "pass": all(med[(s, "R")] >= base[(s, "R")] for s in SCALES)},
            "T3": {"med_H_1x": med[("1x", "H")], "med_N_1x": med[("1x", "N")], "med_H_1x_100": base[("1x", "H")],
                   "med_N_1x_100": base[("1x", "N")],
                   "pass": med[("1x", "H")] >= base[("1x", "H")] and med[("1x", "N")] >= base[("1x", "N")]},
            "T4": {"P_10x": p10, "med": p_med, "max_ms": T4_MAX_P95_MS,
                   "diff_vs_100": [(data["latency"].get(key_of("10x", n)) or {}).get("p95_diff_ms", {}).get(c)
                                   for n in BUILDS],
                   "pass": None if p_med is None else p_med <= T4_MAX_P95_MS},
            "T5": {**leaks, "pass": t5},
            "T6": {"n_exact": {k: [v["first"]["n_exact"], v["second"]["n_exact"]] for k, v in plans.items()},
                   "labels": labels,
                   "n_hnsw_first": {k: v["first"]["n_hnsw"] for k, v in plans.items()},
                   "pass": all(v["first"]["n_hnsw"] == QUESTIONS_N and v["first"]["n_exact"] == 0
                               and v["second"]["n_exact"] == 0 for v in plans.values())},
        }
        cl["passes"] = all(cl[t]["pass"] is True for t in ("T1", "T2", "T3", "T4", "T5", "T6"))
        cl["only_t4_undecided"] = cl["T4"]["pass"] is None and all(
            cl[t]["pass"] is True for t in ("T1", "T2", "T3", "T5", "T6"))
        clauses[c] = cl
    winner = next((int(c) for c in CANDIDATES if clauses[c]["passes"]), None)
    if winner is not None:
        result = "pass"
    elif any(clauses[c]["only_t4_undecided"] for c in CANDIDATES):
        result = "undecided"
    else:
        result = "fail"
    return {"clauses": clauses, "winner": winner, "result": result, "t4_undecided": t4_undecided}


def reported(data: dict) -> dict:
    """Per cell and scale: medians (and per-build values) of R, recall@8, mean recall@8, Q, H, N, MRR, p50, p95,
    fired rate and short vector calls."""
    out: dict = {}
    for cell in CELLS:
        out[cell] = {}
        for s in SCALES:
            recs = [data["recall"][key_of(s, n)][cell] for n in BUILDS]
            p95 = p95_cell(data, cell, s)
            p50 = [((data["latency"].get(("exact-" if cell == EXACT and design_of(data) == "B" else "")
                                         + key_of(s, n)) or {}).get("cells", {}).get(cell) or {}).get("p50_ms")
                   for n in BUILDS]
            out[cell][s] = {
                "R": [rec_value(r, "R") for r in recs], "H": [rec_value(r, "H") for r in recs],
                "N": [rec_value(r, "N") for r in recs], "Q": [rec_value(r, "Q") for r in recs],
                "of": recs[0]["of"],
                "med_R": median([rec_value(r, "R") for r in recs]), "med_Q": median([rec_value(r, "Q") for r in recs]),
                "med_H": median([rec_value(r, "H") for r in recs]), "med_N": median([rec_value(r, "N") for r in recs]),
                "recall_at_8": median([r["recall_at_k"] for r in recs]),
                "mean_recall_at_8": median([r["mean_recall_at_8"] for r in recs]),
                "mrr": median([r["mrr"] for r in recs]),
                "by_category": {k: median([(r["by_category"].get(k) or {}).get("fully_recalled") or 0 for r in recs])
                                for k in sorted({k for r in recs for k in r["by_category"]})},
                "second_hop_fired": [r["second_hop_fired"] for r in recs],
                "short_vector_calls": [r["short_vector_calls"] for r in recs],
                "search_used": [r["search_used"] for r in recs], "cell_label": [r["cell_label"] for r in recs],
                "p95_ms": p95, "med_p95_ms": None if None in p95 else median(p95),
                "p50_ms": p50, "med_p50_ms": None if None in p50 else median(p50),
            }
    return out


def cmd_bar(ctx: Ctx, check: bool = False) -> int:
    ev = require(ctx, "bar")
    problem = calibration_problem(ev.data)
    if problem:
        raise VerifyFailed(problem)
    again = {**decide_bar(ev.data), "reported": reported(ev.data)}
    if check:
        stored = ev.data.get("bar") or {}
        same = all(canonical(stored.get(k)) == canonical(again[k]) for k in again)
        ctx.say(f"bar --check: {'recomputes' if same else 'DIFFERS from the stored bar'}")
        return 0 if same else 1
    if ev.data.get("bar"):
        ctx.say("bar: already recorded; use --check")
        return 0
    run = record_run(ctx, ev, "bar", {})
    ev.data["bar"] = {**again, "decided_at": now()}
    if again["result"] != "pass":
        ev.data["overall"] = {"result": again["result"], "rule": BAR["overall"], "decided_at": now()}
    finish_run(ev, run)
    for c, cl in again["clauses"].items():
        ctx.say(f"bar: {c} " + " ".join(f"{t} {cl[t]['pass']}" for t in ("T1", "T2", "T3", "T4", "T5", "T6")))
    ctx.say(f"bar: result {again['result']}; winner {again['winner']}")
    return 0


# --- paid --------------------------------------------------------------------------------------------------
def paid_slots(winner: int) -> list[tuple[str, str, int]]:
    """(slot, cell, build) in PAID_ORDER, A = 100, W = the winner."""
    return [(s, SHIPPED if s[0] == "A" else str(winner), int(s[1])) for s in PAID_ORDER]


def run_paid_child(ctx: Ctx, cmd: list[str], env: dict) -> subprocess.CompletedProcess:
    return (ctx.paid_runner or ctx.runner)(cmd, child_env(ctx, env), ctx.root)


def must_not_drop(runs_a: list[dict], runs_w: list[dict]) -> dict:
    out = {}
    for metric, k in TOLERANCES.items():
        xa = [((r.get("metrics") or {}).get(metric) or {}).get("overall") for r in runs_a]
        xw = [((r.get("metrics") or {}).get(metric) or {}).get("overall") for r in runs_w]
        if None in xa or None in xw or not xa or not xw:
            out[metric] = {"A": xa, "W": xw, "pass": False, "reason": "missing values"}
            continue
        mean_a, mean_w, sp = sum(xa) / len(xa), sum(xw) / len(xw), max(xa) - min(xa)
        tol = max(sp, k / QUESTIONS_N)
        out[metric] = {"A": xa, "W": xw, "mean_A": round(mean_a, 6), "mean_W": round(mean_w, 6),
                       "spread_A": round(sp, 6), "tolerance": round(tol, 6),
                       "rule": f"max(spread_A, {k}/{QUESTIONS_N})",
                       "pass": mean_w >= mean_a - tol - EPS}
    return out


def decide_paid(data: dict) -> dict:
    paid = data.get("paid") or {}
    winner = str(data["bar"]["winner"])
    runs = paid.get("runs") or []
    runs_a = [r for r in runs if r["cell"] == SHIPPED]
    runs_w = [r for r in runs if r["cell"] == winner]
    leak = paid.get("leak_sweep") or {}
    m = {
        "M1": {"pass": len(runs) == 6 and all(r["complete"] and r["judge_errors"] == 0 for r in runs),
               "failed": [r["run_id"] for r in runs if not (r["complete"] and r["judge_errors"] == 0)]},
        "M2": {"pass": len(runs) == 6 and all((r["permission_denied"] or {}).get("refused") ==
                                              (r["permission_denied"] or {}).get("n") == 8 for r in runs)},
        "M3": {"pass": bool(leak) and leak.get("exit_code") == 0 and leak.get("leaks") == 0
               and leak.get("filter_mismatches") == 0 and leak.get("recheck_failures") == 0},
        "M4": {"leaks_1x": [data["recall"][key_of("1x", n)][winner]["leaks"] for n in BUILDS],
               "pass": all(data["recall"][key_of("1x", n)][winner]["leaks"] == 0 for n in BUILDS)},
        "M5": {"pass": manifest_ok(data, "after_paid")},
    }
    tol = must_not_drop(runs_a, runs_w) if len(runs_a) == 3 and len(runs_w) == 3 else {
        k: {"pass": False, "reason": "fewer than 3 runs per cell"} for k in TOLERANCES}
    failing = [k for k, v in {**m, **tol}.items() if not v["pass"]]
    return {"must_hold": m, "tolerances": tol, "failing": failing, "result": "fail" if failing else "pass"}


def cmd_paid(ctx: Ctx) -> int:
    ev = require(ctx, "paid")
    winner = ev.data["bar"]["winner"]
    paid = ev.data.setdefault("paid", {})
    paid.setdefault("winner", winner)
    paid.setdefault("runs", [])
    if paid.get("result"):
        ctx.say("paid: already decided; skipped")
        return 0
    run = record_run(ctx, ev, "paid", {"winner": winner})
    if not manifest_ok(ev.data, "before_paid"):
        manifest_check(ctx, ev, "before_paid")
    questions = questions_of(ctx)
    done = {r["slot"] for r in paid["runs"]}
    for slot, cell, n in paid_slots(winner):
        if slot in done:
            continue
        database, run_id = build_name("1x", n), f"r4-{cell}-{n}"
        cmd = self_cmd("_paid", "--cell", cell, "--database", database, "--run-id", run_id)
        res, span = spanned(ctx, lambda: run_paid_child(ctx, cmd, {"DATABASE_URL": r3.url_for(database)}))
        run_dir = ctx.root / "runs" / f"eval-{run_id}"
        rec = {"slot": slot, "cell": cell, "ef_search": int(cell), "build": n, "database": database, "run_id": run_id,
               "exit_code": res.returncode, "run_dir": f"runs/eval-{run_id}", **r3.run_fields(run_dir, questions),
               "ledger_span": span, "usd": span["usd"], "finished_at": now()}
        paid["runs"].append(rec)
        ev.save()
        ctx.say(f"paid: {slot} {run_id} complete {rec['complete']} judge errors {rec['judge_errors']} "
                f"usd {span['usd']}")
    if not paid.get("leak_sweep"):
        env = {"DATABASE_URL": r3.url_for(build_name("1x", 1)), "RAAS_EMBEDDING_MODEL": EMBEDDER,
               "RAAS_TOKEN_SECRET": secrets.token_hex(32)}
        res, span = spanned(ctx, lambda: run_paid_child(ctx, self_cmd("_leak", "--cell", str(winner)), env))
        s = last_json(res.stdout)
        paid["leak_sweep"] = {"cell": str(winner), "database": build_name("1x", 1), "mode": "full",
                              "exit_code": res.returncode, "ledger_span": span, "at": now(),
                              **{k: s.get(k) for k in ("leaks", "filter_mismatches", "recheck_failures", "docs_probed",
                                                       "probes", "seconds")}}
        ev.save()
    try:
        manifest_check(ctx, ev, "after_paid")
    finally:
        paid.update(decide_paid(ev.data), decided_at=now())
        ev.data["overall"] = {"result": "pass" if paid["result"] == "pass" else "fail", "rule": BAR["overall"],
                              "decided_at": now()}
        finish_run(ev, run)
    ctx.say(f"paid: result {paid['result']}; failing {paid['failing']}; overall {ev.data['overall']['result']}")
    return 0


# --- report ------------------------------------------------------------------------------------------------
def fmt(x: Any, nd: int = 1) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def cell_name(cell: str) -> str:
    return "exact search" if cell == EXACT else f"ef_search {cell}"


def reviewer_table(data: dict) -> str:
    rep = data["bar"]["reported"]
    head = ("| Setting | recall@8 1x (of 74) | recall@8 10x (of 74) | paraphrase fully recalled 1x (of 20) | "
            "paraphrase fully recalled 10x (of 20) | p95 1x (ms) | p95 10x (ms) |")
    lines = [head, "|---|---|---|---|---|---|---|"]
    for cell in CELLS:
        r = rep[cell]
        lines.append(f"| {cell_name(cell)} | {r['1x']['med_R']} ({fmt(r['1x']['recall_at_8'], 3)}) | "
                     f"{r['10x']['med_R']} ({fmt(r['10x']['recall_at_8'], 3)}) | {r['1x']['med_Q']} | "
                     f"{r['10x']['med_Q']} | {fmt(r['1x']['med_p95_ms'])} | {fmt(r['10x']['med_p95_ms'])} |")
    return "\n".join(lines)


def clause_detail(t: str, cl: dict) -> str:
    if t == "T1":
        return f"med Q 10x {cl['med']}"
    if t == "T2":
        return f"med R {cl['med_R']['1x']}/{cl['med_R']['10x']} vs {cl['med_R_100']['1x']}/{cl['med_R_100']['10x']}"
    if t == "T3":
        return f"H {cl['med_H_1x']} vs {cl['med_H_1x_100']}, N {cl['med_N_1x']} vs {cl['med_N_1x_100']}"
    if t == "T4":
        return f"med p95 10x {fmt(cl['med'])} ms"
    if t == "T5":
        return f"{cl['recall_rows']} + {cl['served']} leaks"
    return ", ".join(cl["labels"]) or "HNSW on all six builds"


def bar_table(data: dict) -> str:
    bar = data["bar"]
    lines = ["| Clause | " + " | ".join(f"ef_search {c}" for c in CANDIDATES) + " |",
             "|---|" + "---|" * len(CANDIDATES)]
    for t in ("T1", "T2", "T3", "T4", "T5", "T6"):
        cells = []
        for c in CANDIDATES:
            cl = bar["clauses"][c][t]
            word = {True: "pass", False: "fail", None: "undecided"}[cl["pass"]]
            cells.append(f"{word} ({clause_detail(t, cl)})")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def detail_table(data: dict) -> str:
    rep = data["bar"]["reported"]
    lines = ["| Setting | Scale | R per build | H per build | N per build | Q per build | mean recall@8 | MRR | "
             "p50 ms per build | p95 ms per build | second hop fired per build | plan |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in CELLS:
        for s in SCALES:
            r = rep[cell][s]
            plan = sorted(set(r["search_used"]))
            lines.append(f"| {cell_name(cell)} | {s} | {r['R']} | {r['H']} | {r['N']} | {r['Q']} | "
                         f"{fmt(r['mean_recall_at_8'], 3)} | {fmt(r['mrr'], 3)} | {r['p50_ms']} | {r['p95_ms']} | "
                         f"{r['second_hop_fired']} | {', '.join(plan)} |")
    return "\n".join(lines)


def paid_table(data: dict) -> str:
    paid = data.get("paid") or {}
    if not paid.get("runs"):
        return "Not run: the free bar did not pass."
    lines = ["| Run | Cell | Build | judge-correct | refusal accuracy | faithfulness | complete | judge errors | usd |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in paid["runs"]:
        lines.append(f"| {r['run_id']} | {r['cell']} | {r['build']} | {fmt(r.get('judge_correct'), 3)} | "
                     f"{fmt(r.get('refusal_accuracy'), 3)} | {fmt(r.get('judge_faithful'), 3)} | {r['complete']} | "
                     f"{r['judge_errors']} | {fmt(r['usd'], 4)} |")
    if paid.get("result"):
        lines.append("")
        lines.append(f"Paid bar: {paid['result']}" + (f" (failing: {', '.join(paid['failing'])})"
                                                      if paid["failing"] else ""))
    return "\n".join(lines)


def spend(data: dict, raw: bytes) -> dict:
    spans = [r["ledger_span"] for r in (data.get("paid") or {}).get("runs") or []]
    leak = ((data.get("paid") or {}).get("leak_sweep") or {}).get("ledger_span")
    spans += [leak] if leak else []
    at_prereg = data["preregistration"]["ledger_usd_at_prereg"]
    lines, usd = r3.ledger_sum(raw[at_prereg["bytes"]:])
    return {"total_usd": round(sum(s["usd"] for s in spans), 8), "spans": len(spans),
            "ledger_since_prereg": {"lines": lines, "usd": usd}, "ledger_usd_at_prereg": at_prereg}


def headline(data: dict) -> str:
    bar, overall = data["bar"], (data.get("overall") or {}).get("result")
    winner = bar["winner"]
    if winner is None:
        return f"Free bar {bar['result']}: no setting passed; ef_search stays 100."
    return (f"Free bar pass with ef_search {winner}; paid bar {(data.get('paid') or {}).get('result')}; "
            f"overall {overall}.")


def figures_block(data: dict) -> str:
    sp = data.get("spend") or {}
    parts = [HANDOFF_START, headline(data), "", reviewer_table(data), "", bar_table(data), "", detail_table(data), "",
             paid_table(data), "",
             f"Tag `{TAG}`, block sha256 `{data['prereg_sha256']}`. Spend ${fmt(sp.get('total_usd'), 2)}.",
             HANDOFF_END]
    return "\n".join(parts)


def readme_row(data: dict) -> str:
    rep, bar = data["bar"]["reported"], data["bar"]
    per = "; ".join(f"{cell_name(c)}: recall@8 {rep[c]['1x']['med_R']}/{rep[c]['10x']['med_R']}, Q 10x "
                    f"{rep[c]['10x']['med_Q']}, p95 {fmt(rep[c]['1x']['med_p95_ms'])}/"
                    f"{fmt(rep[c]['10x']['med_p95_ms'])} ms" for c in CELLS)
    clauses = "; ".join(f"{c}: " + " ".join(
        f"{t} {({True: 'pass', False: 'fail', None: 'undecided'})[bar['clauses'][c][t]['pass']]}"
        for t in ("T1", "T2", "T3", "T4", "T5", "T6")) for c in CANDIDATES)
    return (f"| `ef_search` tuning (pre-registered) | {(data.get('overall') or {}).get('result') or bar['result']}, "
            f"winner {bar['winner'] or 'none'}; tag `{TAG}`, block `{data['prereg_sha256'][:12]}`; bar {clauses}; "
            f"medians of 3 builds, 1x/10x: {per}; disclosures: tuning set, battery, exact-at-1x labels, no local "
            f"agent eval | `{EVIDENCE_REL}` |")


def handoff_problems(data: dict, text: str) -> list[str]:
    out = []
    headings = [ln for ln in text.splitlines() if ln.startswith("## ")]
    if not headings or headings[0].strip() != REPLY_HEADING:
        out.append(f"the first `## ` section is not {REPLY_HEADING!r}")
    else:
        section = text.split(REPLY_HEADING, 1)[1]
        section = section.split("\n## ", 1)[0]
        tables = re.findall(r"(?:^\|.*\|[ \t]*$\n?)+", section, re.M)
        if not tables or tables[0].strip() != reviewer_table(data).strip():
            out.append("the first table of the reply is not the reviewer table from the evidence")
    m = re.search(re.escape(HANDOFF_START) + r".*?" + re.escape(HANDOFF_END), text, re.S)
    if not m:
        out.append("the generated figures block is missing")
    elif m.group(0).strip() != figures_block(data).strip():
        out.append("the generated figures block differs from the evidence")
    return out


def cmd_report(ctx: Ctx, check_handoff: str | None = None) -> int:
    ev = require(ctx, "report")
    if check_handoff:
        problems = handoff_problems(ev.data, Path(check_handoff).read_text(encoding="utf-8"))
        for p in problems:
            ctx.say(f"report --check-handoff: {p}")
        if not problems:
            ctx.say("report --check-handoff: ok")
        return 1 if problems else 0
    ev.data["spend"] = spend(ev.data, ledger_bytes(ctx))
    ev.save()
    print("## Reply to the reviewer\n")
    print(reviewer_table(ev.data))
    print()
    print(figures_block(ev.data))
    print()
    print(readme_row(ev.data))
    return 0


# --- ship and deviations -----------------------------------------------------------------------------------------
def gh_json(ctx: Ctx, args: list[str]) -> Any:
    return json.loads(ctx.gh(args))


def cmd_ship(ctx: Ctx, args: argparse.Namespace) -> int:
    ev = require(ctx, "ship")
    ship: dict = {"recorded_at": now()}
    pr_fields = "number,url,state,mergedAt,mergeCommit,headRefName,baseRefName"
    run_fields = "databaseId,url,conclusion,status,workflowName,headSha,event"
    if args.pr:
        ship["pr"] = gh_json(ctx, ["pr", "view", str(args.pr), "--repo", r3.GH_REPO, "--json", pr_fields])
    if args.gate_run:
        ship["gate_run"] = gh_json(ctx, ["run", "view", str(args.gate_run), "--repo", r3.GH_REPO, "--json", run_fields])
    if args.baseline_run:
        ship["baseline_run"] = gh_json(ctx, ["run", "view", str(args.baseline_run), "--repo", r3.GH_REPO, "--json",
                                             run_fields])
    if args.rebaseline_pr:
        ship["rebaseline_pr"] = gh_json(ctx, ["pr", "view", str(args.rebaseline_pr), "--repo", r3.GH_REPO, "--json",
                                              pr_fields])
    if args.rebaseline_gate_run:
        ship["rebaseline_gate_run"] = gh_json(ctx, ["run", "view", str(args.rebaseline_gate_run), "--repo", r3.GH_REPO,
                                                    "--json", run_fields])
    ev.data["ship"] = {**(ev.data.get("ship") or {}), **ship}
    ev.save()
    ctx.say(f"ship: recorded {sorted(k for k in ship if k != 'recorded_at')}")
    return 0


def cmd_deviation(ctx: Ctx, text: str, ruling: str | None) -> int:
    ev = require(ctx, "verify")
    ev.data.setdefault("deviations", []).append({"at": now(), "text": text, "ruling": ruling})
    ev.save()
    ctx.say(f"deviation {len(ev.data['deviations'])} recorded")
    return 0


# --- CLI ---------------------------------------------------------------------------------------------------
CHILD_OPS = ("_recall", "_worker", "_paid", "_leak")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m scripts.r4_efsearch", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preregister")
    sub.add_parser("verify")
    p = sub.add_parser("recall")
    p.add_argument("scale", choices=SCALES)
    p.add_argument("n", type=int, choices=BUILDS)
    p = sub.add_parser("manifest")
    p.add_argument("label", choices=MANIFEST_LABELS[:2])
    p = sub.add_parser("calibrate")
    p.add_argument("--design", choices=("A", "B"), default="A")
    p = sub.add_parser("latency")
    p.add_argument("scale", choices=SCALES)
    p.add_argument("n", type=int, choices=BUILDS)
    p.add_argument("--exact", action="store_true")
    p.add_argument("--rerun", action="store_true")
    p = sub.add_parser("bar")
    p.add_argument("--check", action="store_true")
    sub.add_parser("paid")
    p = sub.add_parser("report")
    p.add_argument("--check-handoff", default=None)
    p = sub.add_parser("deviation")
    p.add_argument("--text", required=True)
    p.add_argument("--ruling", default=None)
    p = sub.add_parser("ship")
    for flag in ("--pr", "--gate-run", "--baseline-run", "--rebaseline-pr", "--rebaseline-gate-run"):
        p.add_argument(flag, type=int, default=None)
    for op in CHILD_OPS:
        p = sub.add_parser(op)
        p.add_argument("--cell", required=True, choices=list(CELLS))
        p.add_argument("--database", default=None)
        p.add_argument("--scale", choices=SCALES, default=None)
        p.add_argument("--out", default=None)
        p.add_argument("--run-id", default=None)
    return ap


def dispatch(ctx: Ctx, args: argparse.Namespace) -> int:
    cmd = args.cmd
    if cmd == "_recall":
        return child_recall(args.cell, args.database, args.scale, args.out)
    if cmd == "_worker":
        return child_worker(args.cell, args.database, args.scale)
    if cmd == "_paid":
        return child_paid(args.cell, args.database, args.run_id)
    if cmd == "_leak":
        return child_leak(args.cell)
    if os.environ.get(r3.EMBEDDING_ENV):
        raise Refused(f"embedding_env: unset {r3.EMBEDDING_ENV}; children use the config's MiniLM")
    return {
        "preregister": lambda: cmd_preregister(ctx),
        "verify": lambda: cmd_verify(ctx),
        "recall": lambda: cmd_recall(ctx, args.scale, args.n),
        "manifest": lambda: cmd_manifest(ctx, args.label),
        "calibrate": lambda: cmd_calibrate(ctx, args.design),
        "latency": lambda: cmd_latency(ctx, args.scale, args.n, args.exact, args.rerun),
        "bar": lambda: cmd_bar(ctx, args.check),
        "paid": lambda: cmd_paid(ctx),
        "report": lambda: cmd_report(ctx, args.check_handoff),
        "deviation": lambda: cmd_deviation(ctx, args.text, args.ruling),
        "ship": lambda: cmd_ship(ctx, args),
    }[cmd]()


def main(argv: list[str] | None = None, ctx: Ctx | None = None) -> int:
    args = build_parser().parse_args(argv)
    ctx = ctx or Ctx()
    try:
        return dispatch(ctx, args)
    except Refused as exc:
        ctx.say(f"refused: {exc}")
        return 2
    except Stop as exc:
        ctx.say(f"stop: {exc}")
        return 3
    except VerifyFailed as exc:
        ctx.say(f"verify failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
