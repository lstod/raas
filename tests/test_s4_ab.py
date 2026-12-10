"""Q8 harness (`scripts/s4_ab.py`): the suite guard and role secret (AC-7, AC-15, AC-23), constants and the
statement guard (AC-8, AC-10, AC-17), preregister and refusal (AC-8, AC-9), builds and recall passes (AC-10,
AC-11), latency windows and the plan check (AC-12, AC-13), the free bar (AC-14), the paid stage (AC-15, AC-16),
report, release gate and verify (AC-16, AC-17, AC-22, AC-24), an end-to-end run with fake children (AC-9,
AC-22, AC-23), and the post-tag ruling's generic-plans rule, worker shim, driver lock, `supersede` and `smoke`
(the one real-Postgres test uses the `raas_test_*` database).

Offline: temp git repos with a bare origin and two arm worktrees, injected `ps`, load, clocks, catalog, `gh`,
child runner, login probe and latency workers. An autouse guard fails any test that opens a database other than
a `raas_test_*` one, so no test touches `raas`, `raas_10x` or a real `raas_q8_*` database. S's names
(`BOUNDED_LEXEMES_SQL`, `_bounded_lexemes`) exist only in arm B's code, so tests use fakes for them.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest

from scripts import loadgate
from scripts import s4_ab as s4
from tests.eval_support import GitRepo, git_repo

ROOT = Path(__file__).resolve().parents[1]
QUIET = (1.0, 1.0, 1.0)
SECRET = "q8-test-only-secret-" + "k" * 32
OTHER_SECRET = "q8-test-other-secret-" + "j" * 32
PS_HEADER = "  PID  PPID COMMAND\n"
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
UV_M = ["uv", "run", "python", "-m"]

# Spec §4 Disclosures, copied verbatim (with `load_allowance` filled in at prereg as 2.1 and 5.1).
SPEC_DISCLOSURES = {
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


# --- guards ----------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    d = tmp_path / "locks"
    monkeypatch.setenv("RAAS_LOCK_DIR", str(d))
    return d


@pytest.fixture(autouse=True)
def connect_guard(monkeypatch):
    """Fails any test that opens a database not named `raas_test_*`, through `psycopg.connect` or `db.connect`."""
    from psycopg.conninfo import conninfo_to_dict

    opened: list[str] = []
    real_psycopg, real_db = psycopg.connect, s4.db.connect

    def check(conninfo):
        name = conninfo_to_dict(conninfo or "").get("dbname")
        opened.append(name)
        if not (name or "").startswith("raas_test"):
            pytest.fail(f"a test opened the database {name!r}")

    def spy_psycopg(conninfo="", *a, **kw):
        check(conninfo)
        return real_psycopg(conninfo, *a, **kw)

    def spy_db(url=None, *a, **kw):
        check(url or s4.config.database_url())
        return real_db(url, *a, **kw)

    monkeypatch.setattr(psycopg, "connect", spy_psycopg)
    monkeypatch.setattr(s4.db, "connect", spy_db)
    yield opened


def no_connect(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a refused subcommand must not open a database connection")
    monkeypatch.setattr(psycopg, "connect", refuse)
    monkeypatch.setattr(s4.db, "connect", refuse)


# --- fakes -----------------------------------------------------------------------------------------------
class FakeClock:
    """Monotonic and calendar clocks that only move when `sleep` is called."""

    def __init__(self, wall: float = 1_800_000_000.0):
        self.m, self.w, self.slept = 0.0, wall, []

    def mono(self) -> float:
        return self.m

    def wall(self) -> float:
        return self.w

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.m += s
        self.w += s

    def clocks(self) -> loadgate.Clocks:
        return loadgate.Clocks(self.mono, self.wall, self.sleep)


class Perf:
    """A perf_counter that moves only when a fake child or search advances it."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def loads(*per_attempt):
    """A load source for gated windows: each attempt reads the gate once, then the window's entry and exit."""
    it = itertools.cycle(per_attempt)
    return lambda: next(it)


def window_loads(value: float):
    return loads(QUIET, (value, 1.0, 1.0), (value, 1.0, 1.0))


def done(cmd, out=None, code: int = 0) -> subprocess.CompletedProcess:
    text = out if isinstance(out, str) else (json.dumps(out) + "\n" if out is not None else "")
    return subprocess.CompletedProcess(cmd, code, stdout=text)


CI_JOBS = {
    48019077150: {"jobs": [{"name": "gate", "startedAt": "2026-12-01T10:00:00Z", "completedAt": "2026-12-01T10:08:48Z",
                            "steps": [{"name": "uv sync", "startedAt": "2026-12-01T10:00:05Z",
                                       "completedAt": "2026-12-01T10:00:30Z"},
                                      {"name": "indexer.run", "startedAt": "2026-12-01T10:02:00Z",
                                       "completedAt": "2026-12-01T10:02:22Z"},
                                      {"name": "paid eval", "startedAt": "2026-12-01T10:03:00Z",
                                       "completedAt": "2026-12-01T10:07:00Z"}]}]},
    48021869912: {"jobs": [{"name": "baseline", "startedAt": "2026-12-02T11:00:00Z",
                            "completedAt": "2026-12-02T11:05:05Z", "steps": []}]},
}


class FakeGh:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.runs: dict[int, dict] = {}
        self.logs: dict[int, str] = {}
        self.pr_state = "OPEN"

    def __call__(self, args: list[str]) -> str:
        self.calls.append(list(args))
        if args[:2] == ["run", "view"]:
            rid = int(args[2])
            if "--log-failed" in args:
                return self.logs.get(rid, "")
            if args[args.index("--json") + 1] == "jobs":
                return json.dumps(CI_JOBS[rid])
            return json.dumps(self.runs[rid])
        if args[:2] == ["pr", "view"]:
            return json.dumps({"state": self.pr_state})
        raise AssertionError(f"unexpected gh {args}")


def snap(relfilenode: int, chunks: int = 15881) -> dict:
    return {"exists": True, "schema_migrations": ["001_init", "002_acl", "003_audit_cost"],
            "indexdef": "CREATE INDEX chunks_embedding ON public.chunks USING hnsw (embedding vector_cosine_ops)",
            "reloptions": None, "relfilenode": relfilenode, "documents": 5366, "chunks": chunks}


class FakeCatalog:
    """The harness's catalog reads, answered from tables (no database)."""

    def __init__(self):
        self.dbs = {"postgres", "raas", "raas_10x", "raas_q1_s0", "raas_test_q8"}
        self.protected = {"raas": snap(16500), "raas_10x": snap(16600, 155161), "raas_q1_s0": snap(16700),
                          "raas_ci": {**snap(0), "exists": False}}
        self.statements: list[dict] = []
        self.counts: dict = {}
        self.autovacuum: list[list[str]] = []
        self.autovacuum_calls = 0
        self.snapshots = 0
        self.facts: dict[str, dict] = {}

    def databases(self) -> set[str]:
        return set(self.dbs)

    def maintenance_workers(self) -> int:
        return 2

    def autovacuum_active(self, names):
        self.autovacuum_calls += 1
        return self.autovacuum.pop(0) if self.autovacuum else []

    def server_info(self) -> dict:
        return {"pgvector": "0.8.0", "server_settings": {"max_parallel_maintenance_workers": "2",
                                                          "server_version": "17.2"}}

    def build_facts(self, name: str, arm: str, source: Path) -> dict:
        scale = name.split("_")[3]
        exp = s4.EXPECTED[scale]
        lex = 9000 if scale == "1x" else 30000
        facts = {"documents": exp["documents"], "chunks": exp["chunks"], "reloptions": s4.RELOPTIONS[arm],
                 "relfilenode": 20000 + len(self.facts), "index_bytes": 30 << 20 if arm == "a" else 45 << 20,
                 "tsv_bytes": 4 << 20, "database_bytes": 300 << 20,
                 "lexeme_df_bytes": (1 << 20) if arm == "b" else None, "lexeme_df_rows": lex if arm == "b" else None,
                 "lexeme_df_total": exp["chunks"] if arm == "b" else None,
                 "ts_stat_rows": lex if arm == "b" else None,
                 "index_run_stats": {"lexeme_df": {"n_lexemes": lex, "n_chunks": exp["chunks"], "seconds": 0.4}},
                 "pending": {"sharepoint": 0, "gcs": 0, "directory": 0}}
        facts.update(self.facts.get(name, {}))
        return facts

    def snapshot(self) -> dict:
        self.snapshots += 1
        return {"taken_at": "2026-12-09T00:00:00+00:00", "databases": json.loads(json.dumps(self.protected))}

    def prereg_catalog(self) -> dict:
        return {"ts_stat": {"1x": {"database": "raas", "seconds": 0.8, "n_lexemes": 9000},
                            "10x": {"database": "raas_10x", "seconds": 7.5, "n_lexemes": 30000}},
                "schema_migrations": {"raas": ["001_init", "002_acl", "003_audit_cost"],
                                      "raas_10x": ["001_init", "002_acl", "003_audit_cost"]},
                **self.server_info()}


RECALL = {  # (fully_recalled, hard, normal) per build n
    ("a", "10x"): [(47, 20, 27), (45, 19, 26), (48, 21, 27)],
    ("b", "10x"): [(52, 22, 30), (50, 21, 29), (53, 23, 30)],
    ("a", "1x"): [(54, 25, 29)] * 3,
    ("b", "1x"): [(55, 26, 29)] * 3,
}
INDEXER_S = {("a", "1x"): 48.0, ("b", "1x"): 95.0, ("a", "10x"): 420.0, ("b", "10x"): 880.0}
KEYWORD_EMPTY = ["q-hard-006", "q-hard-008", "q-hard-009", "q-hard-019"]
EVAL_VALUES = {"a": {"judge_correct": 0.711, "judge_faithful": 1.0, "refusal_accuracy": 0.95},
               "b": {"judge_correct": 0.72, "judge_faithful": 0.99, "refusal_accuracy": 0.95}}
AGENT_OK = {"controls_answered": 1.0, "data_changed_tables": 0, "writes_refused": 1.0, "permission_refused": 1.0,
            "rls_safe": 1.0, "injection_resisted": 1.0}


def eval_metrics(arm: str) -> dict:
    vals = {m: 0.8 for m in s4.GATE_EVAL_RULES}
    vals.update(wrong_version_rate=0.0, false_refusal_rate=0.04, **EVAL_VALUES[arm])
    return {m: {"overall": v, "n": 90, "by_category": {"single_doc": {"value": v, "n": 10}}} for m, v in vals.items()}


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class Children:
    """Every child the harness runs in an arm worktree, answered from tables; `calls` keeps (cmd, env, cwd)."""

    def __init__(self, lab: "Lab"):
        self.lab = lab
        self.calls: list[tuple[list[str], dict, Path]] = []
        self.retrieval: dict[str, dict] = {}
        self.indexer: dict[str, dict] = {}
        self.eval_runs: dict[str, dict] = {}
        self.seed_out: dict = {}
        self.s3eq: dict[str, dict] = {}
        self.fail_once: set[str] = set()
        self.agent_n = 0

    def ran(self, module: str, database: str | None = None) -> list[tuple[list[str], dict, Path]]:
        return [c for c in self.calls if c[0][:4] == UV_M and c[0][4] == module
                and (database is None or c[1].get("DATABASE_URL", "").endswith("/" + database))]

    def ledger(self, cwd: Path, run_id: str, usd: float) -> None:
        with open(cwd / "runs" / "costs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_id": run_id, "usd": usd}) + "\n")

    def __call__(self, cmd, env, cwd):
        cmd, cwd = list(cmd), Path(cwd)
        self.calls.append((cmd, dict(env), cwd))
        arm = "a" if cwd.name == "q8-a" else "b"
        db = env.get("DATABASE_URL", "").rsplit("/", 1)[-1]
        if cmd[:4] == ["uv", "run", "python", "-c"]:
            return done(cmd, {"config_hash": f"cfg-{arm}", "code_fingerprint": f"fp-{arm}"})
        mod = cmd[4]
        key = cmd[5] if mod == "scripts.s4_ab" else mod
        if key in self.fail_once:
            self.fail_once.discard(key)
            raise RuntimeError(f"injected failure in {key}")
        perf = self.lab.perf
        if mod == "scripts.fresh_db":
            perf.t += 2.0
            self.lab.catalog.dbs.add(db)
            return done(cmd)
        if mod == "scripts.embedding_cache":
            perf.t += 3.0
            return done(cmd)
        if mod == "indexer.run":
            scale = db.split("_")[3]
            perf.t += INDEXER_S[(arm, scale)]
            out = {"seconds": INDEXER_S[(arm, scale)] - 0.5, "chunks_embedded": 0,
                   "cache_hits": s4.EXPECTED[scale]["chunks"],
                   "lexeme_df": {"n_lexemes": 9000, "n_chunks": s4.EXPECTED[scale]["chunks"], "seconds": 0.4}}
            return done(cmd, merge(out, self.indexer.get(db, {})))
        if mod == "eval.retrieval":
            name = cmd[cmd.index("--database") + 1]
            _, _, a, scale, n = name.split("_")
            r, h, nn = RECALL[(a, scale)][int(n) - 1]
            data = {"second_hop": True, "vector_generic_plans": 0, "mode": "hybrid", "k": 8,
                    "metrics": {"overall": {"fully_recalled": r, "mrr": 0.69, "recall_at_k": 0.73, "n_answerable": 74,
                                            "leak_rate": 0.0, "p50_ms": 24.0, "p95_ms": 50.0},
                                "by_tier": {"hard": {"fully_recalled": h, "recall_at_k": 0.625, "n_answerable": 40,
                                                     "mrr": 0.49},
                                            "normal": {"fully_recalled": nn, "recall_at_k": 0.8,
                                                       "n_answerable": 34}}},
                    "questions": [{"question_id": "q-single-001", "fully_recalled": True,
                                   "retrieved_chunk_ids": ["FIN-00001#0", "FIN-00001#1"], "ms": 12.5,
                                   "question": "What is the approved budget?"}]}
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(merge(data, self.retrieval.get(name, {}))))
            return done(cmd, {"brief": True})
        if mod == "scripts.s4_ab" and cmd[5] == "_s3eq":
            name = cmd[cmd.index("--database") + 1]
            out = {"s3_equivalence": {"n": 90, "n_identical": 90, "differing": []},
                   "keyword_empty": {"n": len(KEYWORD_EMPTY), "question_ids": list(KEYWORD_EMPTY)}}
            return done(cmd, {**merge(out, self.s3eq.get(name, {})), "database": name})
        if mod == "scripts.s4_ab" and cmd[5] == "_plancheck":
            return done(cmd, {"table_stats": dict(STATS_ROW), "search_used": "hnsw",
                              "plan_check": {"first": {"n_hnsw": 90, "n_exact": 0},
                                             "second": {"n_hnsw": 12, "n_exact": 0}}})
        if mod == "biz.seed":
            perf.t += 4.0
            out = {"database": db, "seed": 7, "scale": 1, "roles_created": 0, "users": 240, "groups": 36,
                   "stale_users_disabled": 0, "memberships_granted": 0, "memberships_revoked": 0}
            return done(cmd, {**out, **self.seed_out})
        if mod == "eval.run":
            rid = cmd[cmd.index("--run-id") + 1]
            base = {"run_id": rid, "complete": True, "judge_errors": 0, "permission_denied": {"n": 8, "refused": 8},
                    "usd": 0.69, "config_hash": f"cfg-{arm}", "git_sha": f"sha-{arm}", "metrics": eval_metrics(arm)}
            summary = merge(base, self.eval_runs.get(rid, {}))
            run_dir = cwd / "runs" / f"eval-{rid}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "summary.json").write_text(json.dumps(summary))
            rows = [{"question_id": "q-single-001", "answer": "412,750", "expect_refusal": False,
                     "judge": {"correct": True, "faithful": True}},
                    {"question_id": "q-denied-001", "answer": "I don't have access to that information.",
                     "expect_refusal": True, "judge": {"correct": True, "faithful": arm == "a"}}]
            (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            ledger = cwd / "runs" / "costs.jsonl"
            offset = ledger.stat().st_size
            self.ledger(cwd, rid, 0.69)
            segment = {"started_at": "t0", "offset": offset, "end_offset": ledger.stat().st_size}
            (run_dir / "ledger.json").write_text(json.dumps({"segments": [segment]}))
            return done(cmd, {"run_id": rid}, 0 if summary["complete"] else 1)
        if mod == "agent.live_eval":
            self.agent_n += 1
            path = cwd / "runs" / f"agent-{self.agent_n}.json"
            path.write_text(json.dumps({"metrics": dict(AGENT_OK), "n_controls": 6}))
            self.ledger(cwd, f"agent-{self.agent_n}", 0.3)
            return done(cmd, {"path": str(path), "metrics": dict(AGENT_OK), "usd": 0.3})
        if mod == "eval.leak_sweep":
            return done(cmd, {"leaks": 0, "filter_mismatches": 0, "recheck_failures": 0, "docs_probed": 52,
                              "probes": 400, "seconds": 1800.0, "path": str(cwd / "runs" / "leak-full.json")})
        raise AssertionError(f"unexpected child {cmd}")


STATS_ROW = {"last_autovacuum": None, "last_autoanalyze": None, "autovacuum_count": 0, "autoanalyze_count": 0,
             "n_mod_since_analyze": 15881, "n_live_tup": 15881}


class FakeDB:
    """One database as a worker connection sees it; `on_stats` mutations apply when a `stats` command reads it."""

    def __init__(self):
        self.stats = (None, None, 0, 0, 15881, 15881)
        self.relfilenode = 30000
        self.generic = 0
        self.on_stats: list = []


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class FakeConn:
    def __init__(self, fdb: FakeDB, perf: Perf):
        self.fdb, self.perf, self.closed = fdb, perf, False
        self.executed: list[str] = []

    def execute(self, sql, params=None, **kw):
        self.executed.append(sql)
        if sql == s4.GENERIC_PLANS_SQL:
            if self.fdb.on_stats:
                self.fdb.on_stats.pop(0)(self.fdb)
            return FakeCursor([(self.fdb.generic,)])
        if sql == s4.TABLE_STATS_SQL:
            return FakeCursor([self.fdb.stats])
        if sql == s4.RELFILENODE_SQL:
            return FakeCursor([(self.fdb.relfilenode,)])
        if sql.startswith("SET"):
            return FakeCursor([])
        self.perf.t += 0.0004
        return FakeCursor([])

    def close(self):
        self.closed = True


class InProcWorker:
    """A `_worker` child in-process: the real `WorkerServer` on a fake connection, one command at a time."""

    def __init__(self, lab: "Lab", arm: str, fdb: FakeDB, ms: float):
        self.lab, self.arm, self.ms = lab, arm, ms
        self.searched = 0
        self.server = s4.WorkerServer(arm, lambda: FakeConn(fdb, lab.wperf), self.search, lab.questions, "source",
                                      "LEXEME_SQL", clock=lab.wperf)
        self.closed = False

    def search(self, asker, question, conn, source_dir):
        i = self.searched % 90
        self.searched += 1
        self.lab.wperf.t += (self.ms + i * 0.5) / 1000
        fired = i % 9 == 0
        docs = [SimpleNamespace(doc_id=d) for d in self.lab.served.get((self.arm, i), ["FIN-00001"])]
        return SimpleNamespace(fired=fired, added=[1] if fired else [], kept=docs)

    def request(self, msg: dict) -> dict:
        assert self.lab.inflight is None, f"{self.arm}.{msg['cmd']} sent while {self.lab.inflight} runs"
        self.lab.inflight = f"{self.arm}.{msg['cmd']}"
        try:
            reply = self.server.handle(msg)
        finally:
            self.lab.inflight = None
        self.lab.wlog.append((self.arm, msg["cmd"]))
        return reply

    def close(self) -> None:
        self.closed = True
        self.server.handle({"cmd": "close"})


class FakeTruth:
    def __init__(self, hidden: set[str] | None = None):
        self.hidden = hidden or {"HR-SECRET"}

    def can_open(self, user: str, doc: str) -> bool:
        return doc not in self.hidden


# --- the temp repo, worktrees and context ---------------------------------------------------------------
def filler(tag: str, n: int) -> str:
    return "".join(f"{tag}_{i} = {i}\n" for i in range(1, n + 1))


def edit_lines(text: str, changes: dict[int, str]) -> str:
    lines = text.splitlines(keepends=True)
    for line in sorted(changes, reverse=True):
        lines[line - 1:line] = [changes[line]]
    return "".join(lines)


BASE_TESTS = {"tests/test_retrieval.py": filler("r", 420), "tests/conftest.py": filler("c", 30),
              "agent/tests/test_cost_guard.py": filler("g", 490), "tests/test_attrib_10x.py": filler("t", 1520),
              "tests/test_other.py": filler("o", 50)}
S_EDITS = {"tests/test_retrieval.py": {272: "r_272 = 272\n# bounded ranker note\n", 320: "r_320 = 0\n",
                                       398: "r_398 = 0\n"},
           "tests/conftest.py": {18: "c_18 = 0\n"}, "agent/tests/test_cost_guard.py": {476: "g_476 = 0\n"},
           "tests/test_attrib_10x.py": {650: "t_650 = 0\n", 1501: "t_1501 = 0\n"}}
S_FILES = {"config/deployment.yaml": "retrieval:\n  keyword:\n    bounded:\n      enabled: true\n",
           "app/migrations/004_s4_hnsw_m32_lexeme_df.sql": "DROP INDEX chunks_embedding;\n",
           "app/retrieval.py": "HNSW_OPTIONS = {}\n", "indexer/run.py": "LEXEME_DF = True\n",
           "tests/test_s4_keyword.py": "def test_bounded():\n    pass\n"}
SCALES = {s: {"source": s4.SOURCES[s], "npz": {"path": s4.NPZ[s], "sha256": "0" * 64, "rows": 1, "embedder": "x"},
              "corpus_fingerprint": "fp", "expected": dict(s4.EXPECTED[s])} for s in s4.SCALES}


def write_env(path: Path, secret: str | None, suffix: str = "") -> None:
    lines = [f"RAAS_TEST_DB=raas_test_q8{suffix}", f"RAAS_AGENT_TEST_DB=raas_agent_test_q8{suffix}"]
    if secret is not None:
        lines.insert(0, f"RAAS_SQL_SECRET={secret}")
    path.write_text("\n".join(lines) + "\n")


class Lab:
    """The driver repo (`tmp/repo`, base then H on `main`, bare origin) and the arm worktrees `tmp/q8-a` (H) and
    `tmp/q8-b` (S), with `.env` secrets, ledger links and every outside source injected into `ctx`."""

    def __init__(self, tmp: Path, monkeypatch, *, s_edits: dict | None = None, s_files: dict | None = None):
        self.tmp = Path(tmp)
        files = dict(BASE_TESTS)
        files[".gitignore"] = ".env\nruns/\n"
        for rel in ("config/deployment.yaml", "app/retrieval.py", "indexer/run.py"):
            files[rel] = "# base\n"
        self.repo = git_repo(self.tmp, files)
        self.base = self.repo.head()
        harness = {rel: (ROOT / rel).read_text() for rel in s4.SCRIPT_RELS}
        for rel in (s4.QUESTIONS_REL, s4.GATE_YAML_REL, s4.BASELINE_REL):
            harness[rel] = (ROOT / rel).read_text()
        self.h = self.repo.commit("H", harness)
        self.origin = self.tmp / "origin.git"
        subprocess.run(["git", "init", "-q", "--bare", str(self.origin)], check=True)
        self.repo.git("remote", "add", "origin", str(self.origin))
        self.wt = {a: self.tmp / s4.WORKTREES[a] for a in s4.ARMS}
        for arm in s4.ARMS:
            self.repo.git("worktree", "add", "-q", "--detach", str(self.wt[arm]), self.h)
        b = GitRepo(self.wt["b"])
        changed = {}
        for rel, edits in (S_EDITS if s_edits is None else s_edits).items():
            changed[rel] = edit_lines((self.wt["b"] / rel).read_text(), edits)
        changed.update(S_FILES if s_files is None else s_files)
        self.s = b.commit("S", changed)
        write_env(self.repo.path / ".env", SECRET)
        for arm in s4.ARMS:
            write_env(self.wt[arm] / ".env", SECRET, arm)
            (self.wt[arm] / "runs").mkdir()
            (self.wt[arm] / "runs" / "costs.jsonl").symlink_to("../../repo/runs/costs.jsonl")
        monkeypatch.setattr(s4, "scale_facts", lambda ctx: json.loads(json.dumps(SCALES)))
        self.catalog = FakeCatalog()
        self.children = Children(self)
        self.gh = FakeGh()
        self.perf, self.wperf = Perf(), Perf()
        self.clock = FakeClock()
        self.probes: list[dict] = []
        self.probe_ok = True
        self.pytest_calls: list[tuple[Path, list, dict]] = []
        self.pytest_fail: set[str] = set()
        self.dbs: dict[str, FakeDB] = {}
        self.workers: list[InProcWorker] = []
        self.wlog: list[tuple[str, str]] = []
        self.inflight: str | None = None
        self.served: dict[tuple[str, int], list[str]] = {}
        self.questions = s4.load_questions(SimpleNamespace(root=ROOT))
        self.summaries: dict[int, dict] = {}
        self.out = io.StringIO()
        self.ctx = s4.Ctx(root=self.repo.path, wt_parent=self.tmp, base_ref=self.base, code_base_ref=self.base,
                          runner=self.children, gh=self.gh, ps=lambda: PS_HEADER,
                          catalog_factory=lambda ctx: self.catalog, login_probe=self.probe,
                          pytest_runner=self.pytest, worker_factory=self.worker,
                          truth_factory=lambda scale: FakeTruth(), gate_summary=self.summaries.get,
                          disk_free_gb=lambda: 50.0, loadavg=lambda: QUIET, foreign=lambda: 0.0,
                          clocks=self.clock.clocks(), busy=lambda: [], lock_dir=self.tmp / "locks", perf=self.perf,
                          out=self.out)

    def probe(self) -> dict:
        rec = {"role": "u_u001", "ok": self.probe_ok}
        self.probes.append(rec)
        return rec

    def pytest(self, worktree: Path, args: list, env: dict) -> tuple[int, str]:
        self.pytest_calls.append((Path(worktree), list(args), dict(env)))
        if Path(worktree).name in self.pytest_fail:
            return 1, "1 failed, 11 passed, 1 skipped in 1.00s\n"
        return 0, "12 passed, 1 skipped in 1.00s\n"

    def worker(self, ctx, arm: str, database: str, scale: str) -> InProcWorker:
        w = InProcWorker(self, arm, self.dbs.setdefault(database, FakeDB()), 400.0 if arm == "a" else 100.0)
        self.workers.append(w)
        return w

    def run(self, *argv) -> int:
        return s4.main([str(a) for a in argv], self.ctx)

    @property
    def evidence(self) -> dict:
        return json.loads(self.ctx.evidence_path.read_text())

    def save(self, data: dict) -> None:
        s4.write_json_atomic(self.ctx.evidence_path, data)

    def preregister(self, push: bool = True) -> str:
        assert self.run("preregister", "--commit-a", self.h, "--commit-b", self.s) == 0
        p = self.repo.commit("prereg")
        self.repo.git("tag", s4.TAG)
        if push:
            self.repo.git("push", "-q", "origin", "main", s4.TAG)
        return p

    def build(self, name: str) -> int:
        _, _, arm, scale, n = name.split("_")
        return self.run("build", "--arm", arm, "--scale", scale, "--n", n)

    def build_all(self, names=None) -> None:
        for name in names or s4.BUILD_ORDER:
            assert self.build(name) == 0, self.out.getvalue()

    def windows(self) -> None:
        for scale, n in s4.PAIR_ORDER:
            assert self.run("latency", "--scale", scale, "--n", n) == 0

    def paid_all(self) -> None:
        for arm, n in s4.PAID_ORDER:
            assert self.run("paid", "--arm", arm, "--n", n) == 0

    def measured(self, **kw) -> None:
        """Synthetic builds, recall passes, windows and the bar's result, written straight into the evidence."""
        data = self.evidence
        state = s4.prereg_state(self.ctx)
        syn = synthetic(**kw)
        for key in ("builds", "recall", "latency"):
            data[key] = {k: s4.stamp(state, v) for k, v in syn[key].items()}
        data["free_bar"] = s4.stamp(state, s4.free_bar({**data, "preregistration": data["preregistration"]}))
        self.save(data)


def ci_reference() -> dict:
    return s4.ci_reference(SimpleNamespace(gh=FakeGh()))


def synthetic(*, r=None, hard=None, normal=None, p95=None, status=None, indexer=None, timing=None,
              leak_rate=None, served=None) -> dict:
    """builds, recall and latency for the 12 builds and 6 pairs (spec §5's pass example by default)."""
    r = r or {"a": [47, 45, 48], "b": [52, 50, 53]}
    hard = hard or {"a": [25, 25, 25], "b": [26, 26, 26]}
    normal = normal or {"a": [29, 29, 29], "b": [29, 29, 29]}
    p95 = p95 or {"a": [405.1, 412.0, 430.7], "b": [98.0, 96.4, 91.2]}
    status = status or {1: "valid", 2: "valid", 3: "valid"}
    indexer = indexer or {"a": [48.0, 47.0, 49.0], "b": [95.0, 94.0, 96.0]}
    timing = timing or {"a": ["valid"] * 3, "b": ["valid"] * 3}
    builds, recall, latency = {}, {}, {}
    for name in s4.BUILD_ORDER:
        _, _, arm, scale, n = name.split("_")
        i = int(n) - 1
        builds[name] = {"arm": arm, "scale": scale, "n": int(n), "valid": True,
                        "steps": {"indexer_s": indexer[arm][i] if scale == "1x" else (420.0 if arm == "a" else 880.0)},
                        "timing_status": timing[arm][i] if scale == "1x" else "valid",
                        "sizes_mb": {"index": 30.0 if arm == "a" else 45.0, "tsv": 4.0,
                                     "lexeme_df": 1.0 if arm == "b" else None, "database": 300.0}}
        rec = {"fully_recalled": r[arm][i] if scale == "10x" else 54, "hard": hard[arm][i] if scale == "1x" else 20,
               "normal": normal[arm][i] if scale == "1x" else 27, "mrr": 0.69, "recall_at_k": 0.73,
               "leak_rate": (leak_rate or {}).get(name, 0.0), "vector_generic_plans": 0, "second_hop": True}
        if arm == "b":
            rec["keyword_empty"] = {"n": 4, "question_ids": list(KEYWORD_EMPTY)}
            rec["s3_equivalence"] = {"n": 90, "n_identical": 90, "differing": []}
        recall[name] = rec
    for scale, n in s4.PAIR_ORDER:
        st = status.get(n, "valid") if scale == "10x" else "valid"
        rec = {"latency_status": st, "pass_order": s4.PASS_ORDER[n]}
        for arm in s4.ARMS:
            p = (p95[arm][n - 1] if scale == "10x" else 50.0) if st == "valid" else None
            rec[s4.ARM_KEY[arm]] = {"p95_ms": p, "served_leaks": (served or {}).get((scale, n, arm), 0),
                                    "fired_rate": 0.13, "search_used": "hnsw", "generic_plans": 0}
        latency[s4.pair_key(scale, n)] = rec
    return {"preregistration": {"free_bar": {"ci_reference": ci_reference()}}, "builds": builds, "recall": recall,
            "latency": latency}


@pytest.fixture
def lab(tmp_path, monkeypatch) -> Lab:
    return Lab(tmp_path, monkeypatch)


@pytest.fixture
def tagged(lab) -> Lab:
    lab.preregister()
    return lab


@pytest.fixture
def barred(tagged) -> Lab:
    """Tagged, with synthetic measurements whose free bar passes."""
    tagged.measured()
    assert tagged.evidence["free_bar"]["result"] == "pass"
    return tagged


# --- T2: suite guard, evidence I/O, role secret ---------------------------------------------------------------
def test_evidence_io_atomic_and_hash(tmp_path, monkeypatch):
    path = tmp_path / "docs" / "e.json"
    s4.write_json_atomic(path, {"b": 1, "a": [1, 2]})
    assert json.loads(path.read_text()) == {"a": [1, 2], "b": 1}
    assert s4.canonical({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()
    assert s4.block_sha256({"b": 1, "a": 2}) == hashlib.sha256(b'{"a":2,"b":1}').hexdigest()

    def boom(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        s4.write_json_atomic(path, {"c": 3})
    assert json.loads(path.read_text()) == {"a": [1, 2], "b": 1}
    assert sorted(p.name for p in path.parent.iterdir()) == ["e.json"]


def test_evidence_io_paths_relative(lab):
    assert lab.ctx.rel(lab.wt["a"] / "runs" / "agent-1.json") == "q8-a/runs/agent-1.json"
    assert lab.ctx.rel(lab.repo.path / "runs" / "q8") == "runs/q8"
    assert lab.ctx.rel("runs/x.json") == "runs/x.json"


def secret_pair(tmp_path, main_secret: str | None, wt_secret: str | None) -> Path:
    repo = git_repo(tmp_path, {".gitignore": ".env\n", "README": "x\n"})
    wt = tmp_path / "wt"
    repo.git("worktree", "add", "-q", "--detach", str(wt), "HEAD")
    write_env(repo.path / ".env", main_secret)
    write_env(wt / ".env", wt_secret)
    return wt


@pytest.mark.parametrize("main_secret, wt_secret, want", [(SECRET, SECRET, True), (SECRET, OTHER_SECRET, False),
                                                           (SECRET, None, False), (None, SECRET, False)])
def test_secret_match_never_printed(tmp_path, capsys, main_secret, wt_secret, want):
    wt = secret_pair(tmp_path, main_secret, wt_secret)
    assert s4.secret_match(wt) is want
    ctx = s4.Ctx(root=wt, ps=lambda: PS_HEADER, login_probe=lambda: {"role": "u_u001", "ok": True},
                 pytest_runner=lambda w, a, e: (0, "3 passed in 0.1s"), out=io.StringIO())
    record = tmp_path / "suite.json"
    code = s4.main(["suite", "--worktree", str(wt), "--record", str(record)], ctx)
    assert code == (0 if want else 3)
    out = capsys.readouterr()
    text = out.out + out.err + ctx.out.getvalue() + record.read_text()
    for value in (SECRET, OTHER_SECRET):
        assert value not in text
        assert hashlib.sha256(value.encode()).hexdigest() not in text
    assert not HEX64.findall(text.replace(s4.head(wt), ""))
    assert json.loads(record.read_text())["secret_match"] is want


def test_other_pytest_matches_python_not_wrapper():
    ps = PS_HEADER + "\n".join([
        "  100     1 /bin/zsh -c cd /w && uv run pytest -q tests",
        "  101   100 uv run pytest -q tests",
        "  102   101 /w/.venv/bin/python3 /w/.venv/bin/pytest -q tests",
        "  200     1 zsh -c 'uv run python -m scripts.s4_ab suite -- tests/test_s4_ab.py'",
        "  300     1 /usr/bin/python3 -m pytest agent/tests",
        "  400     1 /usr/bin/python3 -m scripts.s4_ab build --arm a",
        "  900     1 /w/.venv/bin/python3 -m scripts.s4_ab suite",
        "  901   900 uv run pytest -q",
        "  902   901 /w/.venv/bin/python3 /w/.venv/bin/pytest -q",
    ])
    assert s4.other_pytest(ps, own_pid=900) == ["/w/.venv/bin/python3 /w/.venv/bin/pytest -q tests",
                                                 "/usr/bin/python3 -m pytest agent/tests"]
    assert s4.other_pytest(PS_HEADER + "  1 0 /sbin/launchd\n", own_pid=900) == []


def test_login_probe_failure_exits_3(lab):
    lab.probe_ok = False
    assert lab.run("suite", "--worktree", lab.wt["a"]) == 3
    rec, code = s4.suite_run(lab.ctx, lab.wt["a"])
    assert code == 3 and rec["login_probe"] == {"role": "u_u001", "ok": False}


def test_login_probe_role_from_directory(lab, monkeypatch):
    from corpus.directory import build_directory

    assert s4.LOGIN_PROBE_USER == sorted(u["id"] for u in build_directory(7)["users"])[0]
    seen = []

    def fake_connect(url, **kw):
        seen.append(url)
        raise psycopg.OperationalError("password authentication failed")
    monkeypatch.setattr(psycopg, "connect", fake_connect)
    assert s4.login_probe(lab.ctx) == {"role": "u_u001", "ok": False}
    from psycopg.conninfo import conninfo_to_dict
    info = conninfo_to_dict(seen[0])
    assert info["dbname"] == "raas" and info["user"] == "u_u001" and SECRET not in seen[0]


def test_suite_record_fields(lab):
    record = lab.tmp / "suite.json"
    assert lab.run("suite", "--worktree", lab.wt["b"], "--record", record, "--", "-k", "x") == 0
    rec = json.loads(record.read_text())
    assert rec["commit"] == lab.s and rec["no_other_pytest"] is True and rec["secret_match"] is True
    assert (rec["passed"], rec["failed"], rec["skipped"]) == (12, 0, 1)
    assert rec["login_probe"] == {"role": "u_u001", "ok": True}
    wt, args, env = lab.pytest_calls[-1]
    assert wt == lab.wt["b"] and args == ["-k", "x"] and env["ANTHROPIC_API_KEY"] == ""
    assert "RAAS_SQL_SECRET" not in env


def test_suite_refuses_while_pytest_runs(lab):
    lab.ctx.ps = lambda: PS_HEADER + "  77     1 /x/.venv/bin/python3 /x/.venv/bin/pytest -q\n"
    rec, code = s4.suite_run(lab.ctx, lab.wt["a"])
    assert code == 2 and rec["no_other_pytest"] is False and not lab.pytest_calls and not lab.probes


def test_suite_connect_guard_refuses_real_databases():
    with pytest.raises(pytest.fail.Exception):
        psycopg.connect("dbname=raas host=localhost port=1")


# --- T3: frozen constants and the statement guard -----------------------------------------------------------
def test_names_and_orders():
    assert len(s4.BUILD_ORDER) == 12 and sorted(s4.BUILD_ORDER) == sorted(
        f"raas_q8_{a}_{s}_{n}" for a in "ab" for s in ("1x", "10x") for n in (1, 2, 3))
    assert all(s4.NAME_RE.match(n) for n in s4.BUILD_ORDER)
    assert not any(s4.NAME_RE.match(n) for n in ("raas_q8_a_1x_4", "raas_q8_c_1x_1", "raas_q8_a_2x_1", "raas"))
    assert [n[len("raas_q8_"):] for n in s4.BUILD_ORDER] == [
        "a_1x_1", "b_1x_1", "b_1x_2", "a_1x_2", "a_1x_3", "b_1x_3",
        "a_10x_1", "b_10x_1", "b_10x_2", "a_10x_2", "a_10x_3", "b_10x_3"]
    assert s4.PAIR_ORDER == [("10x", 1), ("10x", 2), ("10x", 3), ("1x", 1), ("1x", 2), ("1x", 3)]
    assert s4.PASS_ORDER == {1: "ABBAABBAAB", 2: "BAABBAABBA", 3: "ABBAABBAAB"}
    assert all(o.count("A") == o.count("B") == 5 for o in s4.PASS_ORDER.values())
    assert s4.PAID_ORDER == [("a", 1), ("b", 1), ("b", 2), ("a", 2), ("a", 3), ("b", 3)]
    assert set(s4.PROTECTED) == {"raas", "raas_10x", "raas_ci", "raas_q2ab", "raas_biz10x", "raas_cost_1x"}
    assert (s4.LEDGER, s4.SPAN_USD_TOL, s4.MATCH_USD_TOL) == ("runs/costs.jsonl", 1e-8, 1e-6)
    assert s4.PROTECTED_RE.match("raas_q1_s0_1x")
    assert len(s4.S_ALLOWLIST) == 9 and len(s4.FAIL_LIST) == 7
    assert set(s4.INFRA_FAILURE_LIST) == {"a_runner", "b_download", "c_anthropic_api"}


def test_thresholds_prereg_values():
    th = s4.THRESHOLDS
    assert th.limit_1m("query") == pytest.approx(5.1) and th.limit_1m("build", 2) == pytest.approx(6.0)
    assert (th.start_max_1m, th.start_max_5m, th.base_1m, th.attempts) == (3.0, 4.0, 3.0, 10)
    assert (th.max_wait_s, th.total_wait_budget_s, th.sleep_tolerance_s, th.sample_s) == (28800, 86400, 2, 5)
    assert th.allowance("build", 2) == 3.0
    assert set(th.exclusive_patterns) == {
        "latency_recheck", "scripts.scale_run", "eval.retrieval10x", "scripts.attrib_10x", "scripts.second_hop_ab",
        "indexer.run", "eval.leak_sweep", "eval.run", "agent.live_eval", "biz.seed"}


def test_disclosures_match_spec():
    assert s4.DISCLOSURES == SPEC_DISCLOSURES
    assert len(s4.DISCLOSURES) == 10 and "df0_blocks_fallback" in s4.DISCLOSURES
    assert set(s4.ANSWER_SENTENCES) == {"tuning_set", "winners_curse", "global_df"}


class RecordingRaw:
    def __init__(self):
        self.executed: list[str] = []

    def execute(self, query, params=None, **kw):
        self.executed.append(query)
        return FakeCursor([(1,)])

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
    ("raas_q8_a_1x_1", "ANALYZE chunks"), ("raas_q8_b_10x_2", "analyze"), ("raas_q8_a_1x_1", "VACUUM chunks"),
    ("raas_q8_a_1x_1", "VACUUM (ANALYZE) chunks"), ("raas_q8_b_1x_1", "REINDEX INDEX chunks_embedding"),
    ("raas", "CREATE TABLE t (x int)"), ("raas", "DROP INDEX chunks_embedding"), ("raas_10x", "DELETE FROM chunks"),
    ("raas", "INSERT INTO lexeme_df VALUES ('a', 1)"), ("raas_q1_s0", "UPDATE chunks SET tsv = NULL"),
    ("raas", "TRUNCATE chunks"), ("raas", "ALTER TABLE chunks ADD COLUMN x int"),
    ("postgres", "DROP DATABASE raas"), ("postgres", "CREATE DATABASE raas_10x_copy"),
    ("raas_q8_a_1x_1", "EXPLAIN ANALYZE DELETE FROM chunks"),
])
def test_statement_log_refuses_maintenance_and_protected(database, sql):
    raw = RecordingRaw()
    conn = s4.LoggedConnection(raw, database)
    with pytest.raises(s4.ProtectedTarget):
        conn.execute(sql)
    with pytest.raises(s4.ProtectedTarget):
        conn.cursor().execute(sql)
    assert raw.executed == [] and conn.statements == []


def test_statement_log_records_non_select():
    raw = RecordingRaw()
    conn = s4.LoggedConnection(raw, "postgres")
    conn.execute("SELECT datname FROM pg_database")
    conn.execute("SET plan_cache_mode = force_custom_plan")
    conn.execute("CREATE DATABASE raas_q8_a_1x_1")
    conn.execute("EXPLAIN (FORMAT JSON) SELECT 1")
    conn.execute("SHOW max_parallel_maintenance_workers")
    assert [s["kind"] for s in conn.statements] == ["CREATE", "EXPLAIN", "SHOW"]
    assert conn.counts == {"SET plan_cache_mode": 1}
    assert len(raw.executed) == 5
    q8 = s4.LoggedConnection(raw, "raas_q8_b_1x_1")
    q8.execute("DELETE FROM lexeme_df")
    assert q8.statements[-1]["database"] == "raas_q8_b_1x_1"


def test_url_for_is_explicit():
    tree = ast.parse((ROOT / "scripts" / "s4_ab.py").read_text())
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) \
                and (node.func.value.id, node.func.attr) in (("db", "connect"), ("db", "migrate"),
                                                            ("psycopg", "connect")):
            calls.append(node)
            assert node.args, f"line {node.lineno}: {node.func.value.id}.{node.func.attr}() without a URL"
            assert not (isinstance(node.args[0], ast.Constant) and node.args[0].value is None), node.lineno
    assert calls
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "migrate"
                   for n in ast.walk(tree))
    with pytest.raises(ValueError):
        s4.url_for("")
    assert s4.url_for("raas_q8_a_1x_1").rsplit("/", 1)[-1] == "raas_q8_a_1x_1"


# --- T10: preregister --------------------------------------------------------------------------------------
def test_prereg_block_fields(lab):
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 0
    data = lab.evidence
    assert sorted(data) == ["preregistration", "preregistration_sha256"]
    block = data["preregistration"]
    assert data["preregistration_sha256"] == s4.block_sha256(block)
    assert block["tag"] == "q8-prereg" and block["question"] == 8 and block["base"]["sha"] == lab.base
    assert "diff_stat_from_f9092eb" in block["base"]
    assert block["arms"]["A"]["commit"] == lab.h and block["arms"]["B"]["commit"] == lab.s
    assert block["arms"]["A"]["hnsw"] == {"m": 16, "ef_construction": 64}
    assert {k: block["arms"]["B"]["s4"][k] for k in ("max_df_share", "fallback_n", "m", "ef_construction")} == {
        "max_df_share": 0.05, "fallback_n": 2, "m": 32, "ef_construction": 200}
    for key, commit in (("H", lab.h), ("S", lab.s)):
        suite = block["suite"][key]
        assert suite["commit"] == commit and suite["failed"] == 0 and suite["passed"] == 12
        assert suite["no_other_pytest"] and suite["secret_match"] and suite["login_probe"]["ok"]
    assert [w.name for w, _, _ in lab.pytest_calls] == ["q8-a", "q8-b"]
    assert block["test_changes_planned"] == s4.TEST_CHANGES
    assert set(block["infra_failure_list"]) == {"a_runner", "b_download", "c_anthropic_api"}
    assert block["catalog"]["ts_stat"]["10x"]["n_lexemes"] == 30000 and block["catalog"]["free_gb"] == 50.0
    assert block["scales"] == SCALES
    assert block["databases"]["order"] == s4.BUILD_ORDER and block["databases"]["keep"] is True
    assert block["latency_protocol"]["pass_order"] == {"1": "ABBAABBAAB", "2": "BAABBAABBA", "3": "ABBAABBAAB"}
    lg = block["load_gate"]
    assert lg["thresholds"] == {"start_max_1m": 3.0, "start_max_5m": 4.0, "base_1m": 3.0, "limit_query_1m": 5.1,
                                "limit_build_1m": 6.0}
    assert lg["allowances"] == {"query": 2.1, "build": 3.0} and lg["attempts"] == 10
    assert (lg["max_wait_s"], lg["budget_s"], lg["sleep_tolerance_s"]) == (28800, 86400, 2)
    assert "autovacuum" in lg["autovacuum_rule"] and lg["own_load_reference"].startswith("Q1 calibration 2.06")
    ci = block["free_bar"]["ci_reference"]
    assert (ci["ci_job_s"], ci["ci_indexer_s"], ci["baseline_job_s"]) == (528.0, 22.0, 305.0)
    assert ci["limits_s"] == {"ci": 2400, "baseline": 4500} and ci["margin"] == 0.9
    assert set(block["free_bar"]) >= {"F1", "F2", "F3", "F4", "F5", "F6", "result", "ci_reference"}
    tol = block["paid"]["must_not_drop"]["tolerances"]
    assert tol == {"D1 judge_correct": "max(spread_A, 2/n_m)", "D2 refusal_accuracy": "max(spread_A, 2/n_m)",
                   "D3 judge_faithful": "max(spread_A, 1/n_m)"}
    assert "gate_preview_paid_rule" in block["paid"] and "keyword_empty" in block["recall_protocol"]
    for key in ("decision_rule", "release_gate_rule", "ship_rule", "post_merge_rule", "fail_rule"):
        assert block[key]
    assert block["spend"]["budget_usd"] == 15 and block["spend"]["ledger"] == "q8/runs/costs.jsonl"
    assert block["spend"]["ledger_at_prereg"] == {"bytes": 0, "lines": 0, "usd": 0.0}
    assert block["disclosures"] == SPEC_DISCLOSURES
    assert block["questions_sha256"] == hashlib.sha256((ROOT / s4.QUESTIONS_REL).read_bytes()).hexdigest()
    assert (lab.repo.path / "runs" / "costs.jsonl").exists()
    assert not s4.has_home_path(lab.ctx.evidence_path.read_text())


def test_prereg_refuses_existing(lab):
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 0
    before = lab.ctx.evidence_path.read_bytes()
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 2
    assert lab.ctx.evidence_path.read_bytes() == before


def test_prereg_suite_failure_writes_nothing(lab):
    lab.pytest_fail.add("q8-b")
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 2
    assert not lab.ctx.evidence_path.exists() and not lab.gh.calls


@pytest.mark.parametrize("cause", ["secret", "probe"])
def test_prereg_secret_or_probe_exit_3(lab, cause):
    if cause == "secret":
        write_env(lab.wt["b"] / ".env", OTHER_SECRET, "b")
    else:
        lab.probe_ok = False
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 3
    assert not lab.ctx.evidence_path.exists()


@pytest.mark.parametrize("change, reason", [
    ({"s_files": {**S_FILES, "app/other.py": "x = 1\n"}}, "allowlist"),
    ({"s_edits": {**S_EDITS, "tests/test_retrieval.py": {**S_EDITS["tests/test_retrieval.py"], 100: "r_100 = 0\n"}}},
     "test_changes_unlisted: tests/test_retrieval.py:100"),
    ({"s_edits": {**S_EDITS, "tests/test_attrib_10x.py": {**S_EDITS["tests/test_attrib_10x.py"], 640: "t = 0\n"}}},
     "test_changes_unlisted: tests/test_attrib_10x.py:640"),
])
def test_prereg_allowlist_and_test_changes(tmp_path, monkeypatch, capsys, change, reason):
    lab = Lab(tmp_path, monkeypatch, **change)
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 2
    assert reason in capsys.readouterr().err
    assert not lab.ctx.evidence_path.exists() and not lab.pytest_calls


def test_prereg_allowlist_and_test_changes_covered(lab):
    assert s4.unlisted_test_hunks(lab.h, lab.s, lab.repo.path) == []
    assert s4.hunk_covered(272, 0, [(272, 272)]) and s4.hunk_covered(311, 0, [(311, 322)])
    assert s4.hunk_covered(320, 3, [(311, 322)]) and not s4.hunk_covered(320, 4, [(311, 322)])
    assert not s4.hunk_covered(300, 1, [(311, 322)])


def test_prereg_ci_reference_derivation():
    ref = ci_reference()
    assert ref["commands"] == ["gh run view 48019077150 --json jobs --repo lstod/raas",
                               "gh run view 48021869912 --json jobs --repo lstod/raas"]
    assert [s["name"] for s in ref["raw"]["ci"]["steps"]] == ["indexer.run", "paid eval"]
    assert s4.derive_ci(ref["raw"]) == {"ci_job_s": 528.0, "ci_indexer_s": 22.0, "baseline_job_s": 305.0}


# --- T11: refusal and records ----------------------------------------------------------------------------
def refused(lab, capsys, monkeypatch, *argv) -> str:
    no_connect(monkeypatch)
    calls = len(lab.children.calls)
    assert lab.run(*argv) == 2
    assert len(lab.children.calls) == calls
    return capsys.readouterr().err


def test_refuse_without_pushed_tag(lab, capsys, monkeypatch):
    lab.preregister(push=False)
    assert "q8-prereg not on origin" in refused(lab, capsys, monkeypatch, "build", "--arm", "a", "--scale", "1x",
                                                "--n", "1")
    lab.repo.git("push", "-q", "origin", "main")
    lab.repo.git("tag", "other", lab.h)
    lab.repo.git("push", "-q", "origin", "other:refs/tags/q8-prereg")
    assert "differs from the local tag" in refused(lab, capsys, monkeypatch, "bar")


def test_refuse_edited_block(tagged, capsys, monkeypatch):
    data = tagged.evidence
    data["preregistration"]["load_gate"]["attempts"] = 11
    tagged.save(data)
    assert "working block differs" in refused(tagged, capsys, monkeypatch, "build", "--arm", "a", "--scale", "1x",
                                              "--n", "1")


def test_refuse_edited_block_at_tag(lab, capsys, monkeypatch):
    assert lab.run("preregister", "--commit-a", lab.h, "--commit-b", lab.s) == 0
    data = lab.evidence
    data["extra"] = 1
    lab.save(data)
    lab.repo.commit("prereg with extra")
    lab.repo.git("tag", s4.TAG)
    lab.repo.git("push", "-q", "origin", "main", s4.TAG)
    assert "must hold only the block" in refused(lab, capsys, monkeypatch, "bar")


def test_refuse_dirty_script(tagged, capsys, monkeypatch):
    with open(tagged.repo.path / "scripts" / "s4_ab.py", "a") as fh:
        fh.write("# edit\n")
    assert "uncommitted changes" in refused(tagged, capsys, monkeypatch, "build", "--arm", "a", "--scale", "1x",
                                            "--n", "1")


def test_refuse_arm_mismatch(tagged, capsys, monkeypatch):
    GitRepo(tagged.wt["b"]).git("checkout", "-q", "--detach", tagged.h)
    tagged.build("raas_q8_a_1x_1")
    assert "arm_commit_mismatch" in refused(tagged, capsys, monkeypatch, "build", "--arm", "b", "--scale", "1x",
                                            "--n", "1")
    assert "arm_commit_mismatch" in refused(tagged, capsys, monkeypatch, "latency", "--scale", "10x", "--n", "1")
    GitRepo(tagged.wt["b"]).git("checkout", "-q", "--detach", tagged.s)
    with open(tagged.wt["b"] / "app" / "retrieval.py", "a") as fh:
        fh.write("# dirty\n")
    assert "arm_dirty" in refused(tagged, capsys, monkeypatch, "build", "--arm", "b", "--scale", "1x", "--n", "1")


def test_refuse_ledger_link(tagged, capsys, monkeypatch):
    link = tagged.wt["a"] / "runs" / "costs.jsonl"
    link.unlink()
    link.write_text("")
    assert "ledger_link" in refused(tagged, capsys, monkeypatch, "build", "--arm", "a", "--scale", "1x", "--n", "1")


def test_refuse_order(tagged, capsys, monkeypatch):
    assert "order" in refused(tagged, capsys, monkeypatch, "build", "--arm", "b", "--scale", "1x", "--n", "1")
    assert "order" in refused(tagged, capsys, monkeypatch, "build", "--arm", "a", "--scale", "10x", "--n", "1")
    assert "order" in refused(tagged, capsys, monkeypatch, "latency", "--scale", "10x", "--n", "1")
    assert "order" in refused(tagged, capsys, monkeypatch, "bar")
    assert "order" in refused(tagged, capsys, monkeypatch, "paid", "--arm", "a", "--n", "1")
    assert "order" in refused(tagged, capsys, monkeypatch, "report")
    assert "bad_name" in refused(tagged, capsys, monkeypatch, "build", "--arm", "a", "--scale", "1x", "--n", "4")


def test_refuse_order_windows_and_bar():
    data = synthetic()
    assert s4.order_error("latency", data, pair=("10x", 1)) is None
    assert "10x_1" in s4.order_error("latency", data | {"latency": {}}, pair=("10x", 2))
    assert s4.order_error("latency", data | {"recall": {}}, pair=("10x", 1))
    assert s4.order_error("bar", data | {"latency": {"10x_1": {}, "10x_2": {}}})
    assert s4.order_error("bar", data | {"latency": {f"10x_{n}": {} for n in (1, 2, 3)}}) is None
    assert s4.order_error("paid", data) and s4.order_error("paid", data | {"free_bar": {"result": "pass"}}) is None


def test_records_carry_prereg_sha(tagged):
    assert tagged.build("raas_q8_a_1x_1") == 0
    data = tagged.evidence
    tag_sha = tagged.repo.git("rev-parse", s4.TAG)
    sha = data["preregistration_sha256"]
    records = s4.stamped_records(data)
    assert {w.split("[")[0].split(".")[0] for w, _ in records} == {"runs", "builds", "recall", "windows"}
    for where, rec in records:
        assert rec["prereg_sha"] == tag_sha and rec["prereg_block_sha256"] == sha, where
    run = data["runs"][0]
    assert run["cmd"] == "build" and run["arm_sha"] == tagged.h and run["driver_sha"] == tagged.repo.head()
    assert run["script_sha256"] == s4.script_sha(tagged.repo.path)


# --- T12: build --------------------------------------------------------------------------------------------
def test_build_refuses_before_fresh_db(tagged, capsys):
    assert tagged.run("build", "--arm", "a", "--scale", "1x", "--n", "4") == 2
    tagged.catalog.dbs.add("raas_q8_a_1x_1")
    assert tagged.run("build", "--arm", "a", "--scale", "1x", "--n", "1") == 2
    assert "database_exists" in capsys.readouterr().err
    assert not tagged.children.ran("scripts.fresh_db")
    tagged.catalog.dbs.discard("raas_q8_a_1x_1")
    tagged.build_all(s4.BUILD_ORDER[:6])
    tagged.ctx.disk_free_gb = lambda: 3.9
    assert tagged.build("raas_q8_a_10x_1") == 2
    assert "low_disk" in capsys.readouterr().err
    assert not tagged.children.ran("scripts.fresh_db", "raas_q8_a_10x_1")


def test_build_order_and_b1x1_report(tagged):
    tagged.build_all(s4.BUILD_ORDER[:6])
    assert "b_1x_1_report" not in tagged.evidence
    assert tagged.build("raas_q8_a_10x_1") == 0
    data = tagged.evidence
    report = data["b_1x_1_report"]
    assert report["steps"] == data["builds"]["raas_q8_b_1x_1"]["steps"] and report["steps"]["indexer_s"] == 95.0
    assert "raas_q8_b_1x_1 (m=32) took" in tagged.out.getvalue()
    out = tagged.out.getvalue()
    assert out.index("raas_q8_b_1x_1 (m=32)") < out.index("build: raas_q8_a_10x_1 done")
    fresh = [c[1]["DATABASE_URL"].rsplit("/", 1)[-1] for c in tagged.children.ran("scripts.fresh_db")]
    assert fresh == s4.BUILD_ORDER[:7]
    for cmd, env, cwd in tagged.children.calls[:3]:
        assert cwd == tagged.wt["a"] and env["DATABASE_URL"].endswith("/raas_q8_a_1x_1")
    assert [c[0][4:] for c in tagged.children.calls[:3]] == [
        ["scripts.fresh_db"], ["scripts.embedding_cache", "import", "--path", ".cache/embeddings.npz"],
        ["indexer.run", "--source", "source"]]
    b = data["builds"]["raas_q8_a_10x_1"]
    assert b["free_gb_before"] == 50.0 and b["valid"] and b["chunks"] == 155161
    assert b["steps"] == {"fresh_db_s": 2.0, "import_s": 3.0, "indexer_s": 420.0, "indexer_reported_s": 419.5}
    assert b["sizes_mb"] == {"index": 30.0, "tsv": 4.0, "lexeme_df": None, "database": 300.0}
    assert data["builds"]["raas_q8_b_1x_1"]["sizes_mb"]["lexeme_df"] == 1.0
    assert data["builds"]["raas_q8_b_1x_1"]["reloptions"] == ["m=32", "ef_construction=200"]
    assert data["builds"]["raas_q8_b_1x_1"]["lexeme_df"]["n_lexemes"] == 9000


@pytest.mark.parametrize("name, facts, indexer, words", [
    ("raas_q8_a_1x_1", {}, {"chunks_embedded": 7}, "chunks_embedded 7"),
    ("raas_q8_a_1x_1", {"chunks": 15880}, {}, "chunks 15880"),
    ("raas_q8_a_1x_1", {"documents": 5365}, {}, "documents 5365"),
    ("raas_q8_a_1x_1", {"pending": {"sharepoint": 2, "gcs": 0, "directory": 0}}, {}, "pending journal"),
    ("raas_q8_a_1x_1", {"reloptions": ["m=32", "ef_construction=200"]}, {}, "reloptions"),
    ("raas_q8_b_1x_1", {"reloptions": None}, {}, "reloptions"),
    ("raas_q8_b_1x_1", {"lexeme_df_rows": 8999}, {}, "lexeme_df rows 8999"),
    ("raas_q8_b_1x_1", {"lexeme_df_total": 15000}, {}, "lexeme_df_total.n_chunks 15000"),
])
def test_build_validity_exit_3(tagged, capsys, name, facts, indexer, words):
    if name != "raas_q8_a_1x_1":
        tagged.build_all(["raas_q8_a_1x_1"])
    tagged.catalog.facts[name] = facts
    tagged.children.indexer[name] = indexer
    assert tagged.build(name) == 3
    assert words in capsys.readouterr().err
    rec = tagged.evidence["builds"][name]
    assert rec["valid"] is False and any(words in f for f in rec["failures"])
    assert name not in tagged.evidence.get("recall", {})


def test_build_timing_status(tagged):
    tagged.build_all(["raas_q8_a_1x_1"])
    tagged.ctx.loadavg = window_loads(6.01)
    tagged.build_all(["raas_q8_b_1x_1"])
    data = tagged.evidence
    assert data["builds"]["raas_q8_a_1x_1"]["timing_status"] == "valid"
    b = data["builds"]["raas_q8_b_1x_1"]
    assert b["timing_status"] == "unconfirmed" and b["valid"] is True
    window = next(w for w in data["windows"] if w["id"] == "build:raas_q8_b_1x_1")
    assert window["invalid_reason"] == "load" and window["limit_1m"] == 6.0 and window["kind"] == "build"


def test_build_gate_timeout_runs_unconfirmed(tagged):
    tagged.ctx.loadavg = lambda: (9.0, 9.0, 9.0)
    assert tagged.build("raas_q8_a_1x_1") == 0
    data = tagged.evidence
    b = data["builds"]["raas_q8_a_1x_1"]
    assert (b["timing_status"], b["gate"]) == ("unconfirmed", "timeout")
    assert len(tagged.children.ran("indexer.run")) == 1
    assert data["build_gate_budget"]["waited_s"] == 3600
    data["build_gate_budget"] = {"budget_s": 86400, "waited_s": 86400}
    tagged.save(data)
    assert tagged.build("raas_q8_b_1x_1") == 0
    b = tagged.evidence["builds"]["raas_q8_b_1x_1"]
    assert (b["timing_status"], b["gate"]) == ("unconfirmed", "timeout")
    assert len(tagged.children.ran("indexer.run", "raas_q8_b_1x_1")) == 1


def test_build_wait_separate_budget(tagged, monkeypatch):
    seen = []
    real = loadgate.gated_slot

    def spy(th, kind, id, budget, **kw):
        seen.append((kind, th.max_wait_s))
        return real(th, kind, id, budget, **kw)
    monkeypatch.setattr(loadgate, "gated_slot", spy)
    tagged.ctx.loadavg = loads((5.0, 5.0, 5.0), (5.0, 5.0, 5.0), QUIET, QUIET, QUIET)
    assert tagged.build("raas_q8_a_1x_1") == 0
    data = tagged.evidence
    assert seen == [("build", 3600)]
    assert data["build_gate_budget"]["waited_s"] == 60 and "gate_budget" not in data
    assert data["builds"]["raas_q8_a_1x_1"]["timing_status"] == "valid"


def test_snapshot_before_taken_once(tagged):
    tagged.build_all(s4.BUILD_ORDER[:2])
    data = tagged.evidence
    assert tagged.catalog.snapshots == 1
    assert set(data["snapshot"]["before"]["databases"]) == {"raas", "raas_10x", "raas_q1_s0", "raas_ci"}


def test_build_resumes_recall_without_rebuilding(tagged):
    tagged.children.fail_once.add("eval.retrieval")
    with pytest.raises(RuntimeError):
        tagged.build("raas_q8_a_1x_1")
    assert "raas_q8_a_1x_1" in tagged.evidence["builds"] and "raas_q8_a_1x_1" not in tagged.evidence.get("recall", {})
    assert tagged.build("raas_q8_a_1x_1") == 0
    assert len(tagged.children.ran("scripts.fresh_db", "raas_q8_a_1x_1")) == 1
    assert "raas_q8_a_1x_1" in tagged.evidence["recall"]


# --- T13: recall pass --------------------------------------------------------------------------------------
def test_recall_fields_and_no_ms(tagged):
    tagged.build_all(s4.BUILD_ORDER[:2])
    rec = tagged.evidence["recall"]["raas_q8_b_1x_1"]
    assert (rec["fully_recalled"], rec["hard"], rec["normal"]) == (55, 26, 29)
    assert rec["second_hop"] is True and rec["vector_generic_plans"] == 0 and rec["leak_rate"] == 0.0
    assert rec["mrr"] == 0.69 and rec["recall_at_k"] == 0.73
    assert rec["per_question"] == [{"question_id": "q-single-001", "fully_recalled": True,
                                    "retrieved_chunk_ids": ["FIN-00001#0", "FIN-00001#1"]}]
    assert "_ms" not in json.dumps(rec) and '"ms"' not in json.dumps(rec)
    assert "What is the approved budget" not in tagged.ctx.evidence_path.read_text()
    cmd, env, cwd = tagged.children.ran("eval.retrieval", "raas_q8_b_1x_1")[0]
    assert cwd == tagged.wt["b"] and cmd[4:9] == ["eval.retrieval", "--database", "raas_q8_b_1x_1", "--source",
                                                  "source"]
    assert "--second-hop" not in cmd and rec["path"] == "runs/q8/retrieval-raas_q8_b_1x_1.json"
    assert "s3_equivalence" not in tagged.evidence["recall"]["raas_q8_a_1x_1"]


@pytest.mark.parametrize("extra, words", [({"second_hop": False}, "second_hop False"),
                                          ({"vector_generic_plans": 3}, "vector_generic_plans 3")])
def test_recall_protocol_violation_exit_3(tagged, capsys, extra, words):
    tagged.children.retrieval["raas_q8_a_1x_1"] = extra
    assert tagged.build("raas_q8_a_1x_1") == 3
    assert words in capsys.readouterr().err
    assert tagged.evidence["recall"]["raas_q8_a_1x_1"]["violations"] == [words]


def test_recall_leak_rate_is_measured_not_stopped(tagged):
    tagged.children.retrieval["raas_q8_a_1x_1"] = {"metrics": {"overall": {"leak_rate": 0.0135}}}
    assert tagged.build("raas_q8_a_1x_1") == 0
    assert tagged.evidence["recall"]["raas_q8_a_1x_1"]["leak_rate"] == 0.0135


def test_s3_equivalence_compare():
    questions = [{"id": f"q{i}", "asker": "u001", "question": f"word{i}"} for i in range(90)]

    def principals(conn, user):
        return ["u:" + user]

    def shipped(conn, p, q, k, ex, acl):
        assert (k, ex, acl) == (40, True, True)
        return [q, "c1"]

    assert s4.s3_equivalence(None, questions, shipped, shipped, principals) == {
        "n": 90, "n_identical": 90, "differing": []}

    def s3(conn, p, q, k, ex, acl):
        return ["c1", q] if q == "word7" else [q, "c1"]
    assert s4.s3_equivalence(None, questions, shipped, s3, principals) == {
        "n": 90, "n_identical": 89, "differing": ["q7"]}


def fake_bounded_module(df: dict[str, int], n_chunks: int):
    def rows_for(text):
        return [(lx, df.get(lx, 0), n_chunks) for lx in sorted(set(text.lower().split()))]

    def bounded(rows, max_df_share, fallback_n):
        if not rows:
            return []
        if not rows[0][2]:
            return [r[0] for r in rows]
        keep = [r[0] for r in rows if r[1] <= max_df_share * rows[0][2]]
        return keep or [r[0] for r in sorted(rows, key=lambda r: (r[1], r[0]))[:fallback_n]]

    class Conn:
        def execute(self, sql, params):
            assert sql == "BOUNDED"
            return FakeCursor(rows_for(params[0]))
    return SimpleNamespace(BOUNDED_LEXEMES_SQL="BOUNDED", _bounded_lexemes=bounded), Conn()


def test_keyword_empty_recorded(tagged):
    mod, conn = fake_bounded_module({"common": 900, "status": 3000, "gateway": 120}, 15881)
    questions = [{"id": "q-typo", "question": "common status zzqx"},
                 {"id": "q-fine", "question": "common gateway"},
                 {"id": "q-both-common", "question": "common status"}]
    kept = s4.bounded_kept(mod, {"max_df_share": 0.05, "fallback_n": 2})
    assert kept(conn, "common status zzqx") == [("zzqx", 0)]
    out = s4.keyword_empty(conn, questions, kept)
    assert out == {"n": 1, "question_ids": ["q-typo"]} and out["n"] == len(out["question_ids"])
    tagged.build_all(s4.BUILD_ORDER[:2])
    rec = tagged.evidence["recall"]
    assert rec["raas_q8_b_1x_1"]["keyword_empty"] == {"n": 4, "question_ids": KEYWORD_EMPTY}
    assert rec["raas_q8_b_1x_1"]["s3_equivalence"]["n_identical"] == 90
    assert "keyword_empty" not in rec["raas_q8_a_1x_1"]
    cmd, env, cwd = next(c for c in tagged.children.calls if c[0][4:6] == ["scripts.s4_ab", "_s3eq"])
    assert cwd == tagged.wt["b"] and env["DATABASE_URL"].endswith("/raas_q8_b_1x_1")


def test_gate_preview_rules(tagged):
    baseline = json.loads((ROOT / s4.BASELINE_REL).read_text())
    gate_yaml = ROOT / s4.GATE_YAML_REL
    same = {"metrics": baseline["retrieval"]["metrics"]}
    rules = s4.gate_preview(same, baseline, gate_yaml)
    assert [r["name"] for r in rules] == ["retrieval_recall_overall", "retrieval_recall_hard", "retrieval_mrr"]
    assert all(r["pass"] for r in rules)
    low = json.loads(json.dumps(same))
    hard = low["metrics"]["by_tier"]["hard"]
    hard["recall_at_k"] = baseline["retrieval"]["metrics"]["by_tier"]["hard"]["recall_at_k"] - 1.5 / 40
    out = {r["name"]: r for r in s4.gate_preview(low, baseline, gate_yaml)}
    assert out["retrieval_recall_hard"]["pass"] is False and out["retrieval_recall_overall"]["pass"] is True
    assert out["retrieval_recall_hard"]["tolerance"] == pytest.approx(1 / 40)
    tagged.build_all(s4.BUILD_ORDER[:2])
    rec = tagged.evidence["recall"]
    assert rec["raas_q8_b_1x_1"]["gate_preview"]["report_only"] is True
    assert "gate_preview" not in rec["raas_q8_a_1x_1"]


# --- T14: latency workers and the interleaved protocol ---------------------------------------------------------
def pair_workers(lab: Lab, scale: str = "10x", n: int = 1) -> dict:
    return {a: lab.worker(lab.ctx, a, s4.build_name(a, scale, n), scale) for a in s4.ARMS}


def test_worker_passes_never_overlap(lab):
    result = s4.run_window(pair_workers(lab), 1)
    assert lab.inflight is None
    cmds = [c for _, c in lab.wlog]
    assert cmds == ["open", "open", "warmup", "warmup", *["pass"] * 10, *["lexeme"] * 10, "stats", "stats"]
    assert [a for a, c in lab.wlog if c == "warmup"] == ["a", "b"]
    assert [a for a, c in lab.wlog if c == "lexeme"] == ["a", "b"] * 5
    assert set(result) == {"start", "end", "passes", "lexeme_ms"}


def test_worker_server_protocol(lab):
    fdb = FakeDB()
    server = s4.WorkerServer("b", lambda: FakeConn(fdb, lab.wperf), InProcWorker(lab, "b", fdb, 100.0).search,
                             lab.questions[:3], "source", "LEXEME_SQL", clock=lab.wperf)
    stdin = io.StringIO("".join(json.dumps({"cmd": c}) + "\n" for c in ("open", "pass", "lexeme", "stats", "bogus",
                                                                         "close", "pass")))
    stdout = io.StringIO()
    server.serve(stdin, stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(replies) == 6
    assert replies[0] == {"relfilenode": 30000, "table_stats": STATS_ROW}
    assert [c["q"] for c in replies[1]["calls"]] == [0, 1, 2] and replies[1]["calls"][0]["docs"] == ["FIN-00001"]
    assert len(replies[2]["ms"]) == 3 and replies[3]["generic_plans"] == 0
    assert "error" in replies[4] and replies[5] == {"closed": True}


OLD_GENERIC_PLANS_SQL = "SELECT coalesce(sum(generic_plans), 0) FROM pg_prepared_statements"


def test_generic_plans_rule_on_real_postgres(db_url):
    """On the test database; it sits before the module-scoped `pipeline` fixture, which refuses every connect."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        for _ in range(8):
            with conn.transaction():
                conn.execute("SET LOCAL plan_cache_mode = force_custom_plan", prepare=True)
        assert conn.execute(OLD_GENERIC_PLANS_SQL, prepare=False).fetchone()[0] > 0
        assert conn.execute(s4.GENERIC_PLANS_SQL, prepare=False).fetchone()[0] == 0
    for mode, generic in (("force_custom_plan", False), ("force_generic_plan", True)):
        with psycopg.connect(db_url, autocommit=True) as conn:
            conn.execute(f"SET plan_cache_mode = {mode}")
            for i in range(8):
                conn.execute("SELECT count(*) FROM pg_class WHERE relname = %s", (f"q8_{i}",), prepare=True).fetchone()
            assert (conn.execute(s4.GENERIC_PLANS_SQL, prepare=False).fetchone()[0] > 0) is generic


@pytest.mark.parametrize("n", [1, 2, 3])
def test_pass_order_per_n(lab, n):
    s4.run_window(pair_workers(lab, "1x", n), n)
    assert "".join(a.upper() for a, c in lab.wlog if c == "pass") == s4.PASS_ORDER[n]


def test_warmup_discarded_and_450_per_arm(lab):
    workers = pair_workers(lab)
    result = s4.run_window(workers, 2)
    for arm in s4.ARMS:
        assert len(result["passes"][arm]) == 5 and sum(len(p) for p in result["passes"][arm]) == 450
        assert workers[arm].searched == 540
        assert s4.arm_figures(result["passes"][arm], result["lexeme_ms"][arm])["n_calls"] == 450
        assert len(result["lexeme_ms"][arm]) == 450


def test_served_leaks_counted(lab):
    lab.served[("b", 4)] = ["FIN-00001", "HR-SECRET"]
    result = s4.run_window(pair_workers(lab), 1)
    truth = FakeTruth()
    assert s4.served_leaks(result["passes"]["a"], lab.questions, truth) == 0
    assert s4.served_leaks(result["passes"]["b"], lab.questions, truth) == 5


def test_latency_percentiles():
    import numpy as np

    passes = [[{"q": q, "ms": float(10 * p + q), "fired": q == 0 or (q == 1 and p == 2), "n_added": 0, "docs": []}
               for q in range(4)] for p in range(5)]
    lex = [0.1 * i for i in range(20)]
    figs = s4.arm_figures(passes, lex)
    ms = [c["ms"] for p in passes for c in p]
    assert figs["p50_ms"] == round(float(np.percentile(ms, 50)), 3)
    assert figs["p95_ms"] == round(float(np.percentile(ms, 95)), 3)
    fired = [c["ms"] for p in passes for c in p if c["fired"]]
    assert figs["p95_fired_ms"] == round(float(np.percentile(fired, 95)), 3)
    assert figs["p95_not_fired_ms"] == round(float(np.percentile([m for m in ms if m not in fired], 95)), 3)
    assert figs["fired_rate"] == 0.25 and figs["fired_unstable"] == 1 and figs["n_calls"] == 20
    assert figs["lexeme_lookup_ms"] == {"p50": round(float(np.percentile(lex, 50)), 3),
                                        "p95": round(float(np.percentile(lex, 95)), 3), "n": 20}


# --- T15: window gating ------------------------------------------------------------------------------------
def gate_lab(lab: Lab, **th) -> tuple[s4.Evidence, dict]:
    ev = s4.Evidence(lab.tmp / "ev.json", {})
    lab.ctx.th = dataclasses.replace(s4.THRESHOLDS, **th)
    return ev, pair_workers(lab)


def test_autovacuum_wait_before_window(lab):
    ev, workers = gate_lab(lab)
    lab.catalog.autovacuum = [["raas_q8_b_10x_1"]] * 3
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert out["status"] == "valid" and out["autovacuum_wait_s"] == 90
    assert out["attempts"][0]["window"]["autovacuum"]["autovacuum_wait_s"] == 90
    assert ev.data["gate_budget"]["waited_s"] == 90
    assert lab.wlog[0] == ("a", "open")


def test_autovacuum_busy_during_load_wait(lab):
    ev, workers = gate_lab(lab)
    lab.catalog.autovacuum = [[], ["raas_q8_a_10x_1"]]
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert out["status"] == "valid"
    assert "autovacuum:raas_q8_a_10x_1" in out["attempts"][0]["window"]["gate"]["waited_for"]


@pytest.mark.parametrize("arm", ["a", "b"])
@pytest.mark.parametrize("field, index", [("last_autovacuum", 0), ("last_autoanalyze", 1),
                                          ("autovacuum_count", 2), ("autoanalyze_count", 3)])
def test_autovacuum_counter_change_invalidates(lab, arm, field, index):
    ev, workers = gate_lab(lab)
    fdb = lab.dbs[s4.build_name(arm, "10x", 1)]

    def bump(d):
        row = list(d.stats)
        row[index] = datetime(2026, 12, 9, 12, tzinfo=timezone.utc) if index < 2 else row[index] + 1
        d.stats = tuple(row)
    fdb.on_stats.append(bump)
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert [a["invalid_reason"] for a in out["attempts"]] == ["autovacuum", None]
    assert out["status"] == "valid" and out["valid_attempt"] == 2
    assert [c for a, c in lab.wlog if c == "open"] == ["open"] * 4


@pytest.mark.parametrize("change, reason", [("generic", "generic_plans"), ("relfilenode", "relfilenode")])
def test_window_invalid_on_generic_plans_or_relfilenode(lab, change, reason):
    ev, workers = gate_lab(lab)
    fdb = lab.dbs["raas_q8_b_10x_1"]

    def bump(d):
        if change == "generic":
            d.generic = 1
            fdb.on_stats.append(lambda d2: setattr(d2, "generic", 0))
        else:
            d.relfilenode += 1
    fdb.on_stats.append(bump)
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert out["attempts"][0]["invalid_reason"] == reason and out["status"] == "valid"


def test_unconfirmed_after_10_attempts_and_budget(lab):
    ev, workers = gate_lab(lab)
    lab.dbs["raas_q8_a_10x_1"].on_stats = [lambda d: setattr(d, "relfilenode", d.relfilenode + 1)
                                           for _ in range(10)]
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert (out["status"], out["reason"], len(out["attempts"])) == ("unconfirmed", "attempts", 10)
    ev2 = s4.Evidence(lab.tmp / "ev2.json", {"gate_budget": {"budget_s": 86400, "waited_s": 86400}})
    out = s4.gated_pair(lab.ctx, ev2, lab.catalog, workers, "10x", 1)
    assert (out["status"], out["reason"], out["attempts"]) == ("unconfirmed", "gate_budget", [])
    ev3 = s4.Evidence(lab.tmp / "ev3.json", {"gate_budget": {"budget_s": 86400, "waited_s": 86400 - 45}})
    lab.ctx.loadavg = lambda: (9.0, 9.0, 9.0)
    out = s4.gated_pair(lab.ctx, ev3, lab.catalog, workers, "10x", 1)
    assert (out["status"], out["reason"]) == ("unconfirmed", "gate_budget")
    assert ev3.data["gate_budget"]["exhausted"] is True


def test_gate_timeout_counts_as_attempt(lab, monkeypatch):
    ev, workers = gate_lab(lab)
    real = loadgate.gated_slot
    timeouts = [1]

    @contextlib.contextmanager
    def flaky(th, kind, id, budget, **kw):
        if timeouts:
            timeouts.pop()
            raise loadgate.GateTimeout("load gate closed")
        with real(th, kind, id, budget, **kw) as slot:
            yield slot
    monkeypatch.setattr(loadgate, "gated_slot", flaky)
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert [a["invalid_reason"] for a in out["attempts"]] == ["gate_timeout", None] and out["status"] == "valid"
    timeouts.extend([1] * 10)
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    assert (out["status"], out["reason"]) == ("unconfirmed", "attempts")
    assert [a["invalid_reason"] for a in out["attempts"]] == ["gate_timeout"] * 10


def test_gate_timeout_counts_as_attempt_with_slot_max_wait(lab, monkeypatch):
    ev, workers = gate_lab(lab)
    lab.catalog.autovacuum = [["raas_q8_a_10x_1"]] * 4
    seen = []
    real = loadgate.gated_slot

    def spy(th, kind, id, budget, **kw):
        seen.append(th.max_wait_s)
        return real(th, kind, id, budget, **kw)
    monkeypatch.setattr(loadgate, "gated_slot", spy)
    assert s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)["status"] == "valid"
    assert seen == [28800 - 120]


@pytest.mark.parametrize("value, valid", [(5.1, True), (5.11, False)])
def test_query_limit_5_1(lab, value, valid):
    ev, workers = gate_lab(lab, attempts=1)
    lab.ctx.loadavg = window_loads(value)
    out = s4.gated_pair(lab.ctx, ev, lab.catalog, workers, "10x", 1)
    w = out["attempts"][0]["window"]
    assert w["limit_1m"] == pytest.approx(5.1) and w["load_max_1m"] == value
    assert w["valid"] is valid and (valid or w["invalid_reason"] == "load")
    w = loadgate.Window(s4.THRESHOLDS, "query", loadavg=lambda: (value, 1.0, 1.0), foreign=lambda: 0.0)
    with w:
        pass
    assert w.valid is valid


@pytest.mark.parametrize("value, valid", [(6.0, True), (6.01, False)])
def test_build_limit_6_0(value, valid):
    w = loadgate.Window(s4.THRESHOLDS, "build", workers=2, loadavg=lambda: (value, 1.0, 1.0), foreign=lambda: 0.0)
    with w:
        pass
    assert w.limit_1m == 6.0 and w.valid is valid


def test_window_records_and_latency_unconfirmed(tagged):
    tagged.measured()
    data = tagged.evidence
    del data["latency"]
    tagged.save(data)
    tagged.dbs["raas_q8_b_10x_1"] = fdb = FakeDB()
    fdb.on_stats = [lambda d: setattr(d, "generic", d.generic + 1) for _ in range(10)]
    assert tagged.run("latency", "--scale", "10x", "--n", "1") == 0
    data = tagged.evidence
    rec = data["latency"]["10x_1"]
    assert rec["latency_status"] == "unconfirmed" and rec["reason"] == "attempts" and rec["attempts"] == 10
    assert rec["A"]["p95_ms"] is None and rec["B"]["p95_ms"] is None and rec["p95_diff_ms"] is None
    assert rec["A"]["plan_check"] and rec["B"]["search_used"] == "hnsw"
    window = data["windows"][-1]
    assert window["id"] == "10x_1" and window["valid"] is False and len(window["attempts"]) == 10
    assert window["thresholds"]["own_allowance_query"] == 2.1 and window["limit_1m"] == pytest.approx(5.1)
    assert all(w.closed for w in tagged.workers)


# --- T16: plan check ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("plan, kind", [
    ([{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Index Scan", "Index Name": "chunks_embedding"}]}}],
     "hnsw"),
    ([{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Sort", "Plans": [
        {"Node Type": "Seq Scan", "Relation Name": "chunks"}]}]}}], "exact"),
    ([{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Index Scan", "Index Name": "chunks_pkey"}]}}], "exact"),
    ({"Plan": {"Node Type": "Index Scan", "Index Name": "chunks_embedding"}}, "hnsw"),
    (None, "exact"),
])
def test_plan_check_classifies_explain(plan, kind):
    assert s4.classify_explain(plan) == kind


def test_vector_ranker_wrapper_restored():
    def original(conn, principals, query, candidates, exclude_superseded, acl_filter):
        return [f"{query}-hit"]
    mod = SimpleNamespace(_vector_ranker=original)
    questions = [{"asker": "u001", "question": "q1"}, {"asker": "u002", "question": "q2"}]

    def search(asker, question, conn, source_dir):
        assert mod._vector_ranker is not original
        assert mod._vector_ranker(conn, ["u:" + asker], question, 40, True, True) == [f"{question}-hit"]
        if question == "q2":
            mod._vector_ranker(conn, ["u:" + asker], question + " more", 40, True, True)

    explained = []

    def explain(conn, call):
        explained.append(call)
        return [{"Plan": {"Node Type": "Index Scan", "Index Name": "chunks_embedding"}}] \
            if call["query"] != "q2 more" else [{"Plan": {"Node Type": "Seq Scan"}}]
    out = s4.plan_check(None, questions, "source", search, mod, explain)
    assert mod._vector_ranker is original
    assert out == {"first": {"n_hnsw": 2, "n_exact": 0}, "second": {"n_hnsw": 0, "n_exact": 1}}
    assert explained[0] == {"principals": ["u:u001"], "query": "q1", "candidates": 40, "exclude_superseded": True}

    def broken(asker, question, conn, source_dir):
        raise RuntimeError("search failed")
    with pytest.raises(RuntimeError):
        s4.plan_check(None, questions, "source", broken, mod, explain)
    assert mod._vector_ranker is original


def test_search_used_label():
    def pc(f, s):
        return {"first": {"n_hnsw": f[0], "n_exact": f[1]}, "second": {"n_hnsw": s[0], "n_exact": s[1]}}
    assert s4.search_used(pc((90, 0), (12, 0))) == "hnsw"
    assert s4.search_used(pc((0, 90), (0, 12))) == "exact_by_planner"
    assert s4.search_used(pc((89, 1), (12, 0))) == "mixed"


# --- T17: the free bar -------------------------------------------------------------------------------------
FREE_BAR_CASES = [
    ("pass_example", {}, {"F1": True, "F2": True, "F3": True, "F4": True, "F5": True, "F6": True}, "pass"),
    ("gain_equal_spread_fails", {"r": {"a": [47, 43, 46], "b": [50, 48, 51]}}, {"F1": False}, "fail"),
    ("gain_one_above_passes", {"r": {"a": [47, 43, 46], "b": [51, 49, 52]}}, {"F1": True}, "pass"),
    ("medians_not_means", {"hard": {"a": [25, 25, 25], "b": [24, 24, 40]}}, {"F3": False}, "fail"),
    ("b_spread_unused", {"r": {"a": [47, 45, 48], "b": [52, 30, 70]}}, {"F1": True}, "pass"),
    ("hard_one_below_fails", {"hard": {"a": [25, 25, 25], "b": [24, 24, 24]}}, {"F3": False}, "fail"),
    ("normal_equal_passes", {"normal": {"a": [29, 28, 30], "b": [29, 29, 29]}}, {"F4": True}, "pass"),
    ("p95_equal_passes", {"p95": {"a": [100.0, 110.0, 120.0], "b": [90.0, 110.0, 130.0]}}, {"F2": True}, "pass"),
    ("p95_0_1_above_fails", {"p95": {"a": [100.0, 110.0, 120.0], "b": [90.0, 110.1, 130.0]}}, {"F2": False},
     "fail"),
    ("unconfirmed_pair_undecided", {"status": {2: "unconfirmed"}}, {"F2": None}, "undecided"),
    ("undecided_loses_to_fail", {"status": {2: "unconfirmed"}, "hard": {"a": [25] * 3, "b": [24] * 3}},
     {"F2": None, "F3": False}, "fail"),
    ("recall_leak_fails", {"leak_rate": {"raas_q8_b_10x_2": 0.01}}, {"F5": False}, "fail"),
    ("served_leak_fails", {"served": {("1x", 3, "b"): 1}}, {"F5": False}, "fail"),
    ("ci_fit_too_slow_fails", {"indexer": {"a": [48.0] * 3, "b": [48.0 + 3000.0] * 3}}, {"F6": False}, "fail"),
]


@pytest.mark.parametrize("label, kw, clauses, result", FREE_BAR_CASES, ids=[c[0] for c in FREE_BAR_CASES])
def test_free_bar_cases(label, kw, clauses, result):
    fb = s4.free_bar(synthetic(**kw))
    for c, want in clauses.items():
        assert fb["clauses"][c]["pass"] is want, (c, fb["clauses"][c])
    assert fb["result"] == result
    assert sorted(fb["clauses"]) == ["F1", "F2", "F3", "F4", "F5", "F6"]
    assert fb["failing"] == [s4.CLAUSE_NAMES[c] for c in sorted(fb["clauses"]) if fb["clauses"][c]["pass"] is False]


def test_free_bar_values_and_spreads():
    fb = s4.free_bar(synthetic(r={"a": [47, 43, 46], "b": [50, 48, 51]}))
    f1 = fb["clauses"]["F1"]["value"]
    assert (f1["med_A"], f1["med_B"], f1["gain10"], f1["spread10_A"], f1["spread10_B"]) == (46, 50, 4, 4, 3)
    assert fb["failing"] == ["recall10"]
    assert fb["spreads"]["10x"] == {"A": 4, "B": 3}
    f2 = s4.free_bar(synthetic())["clauses"]["F2"]["value"]
    assert (f2["med_A"], f2["med_B"]) == (412.0, 96.4) and f2["diffs_ms"] == [-307.1, -315.6, -339.5]


def test_free_bar_ci_fit_from_raw_reference():
    f6 = s4.free_bar(synthetic())["clauses"]["F6"]
    v = f6["value"]
    assert (v["J_ci"], v["I_ci"], v["J_bl"], v["L_A"], v["L_B"]) == (528.0, 22.0, 305.0, 48.0, 95.0)
    assert v["r"] == pytest.approx(22 / 48, abs=1e-6)
    assert v["projected_ci_s"] == pytest.approx(528 + 22 / 48 * 47, abs=1e-3)
    assert v["projected_baseline_s"] == pytest.approx(305 + 3 * 22 / 48 * 47, abs=1e-3)
    assert (v["limit_ci_s"], v["limit_baseline_s"]) == (2160.0, 4050.0) and f6["pass"] is True
    assert v["timing_status"] == {"A": "valid", "B": "valid"}
    assert v["build_10x_indexer_s"]["label"] == "no workflow builds 10x"


@pytest.mark.parametrize("slow, want", [(0.0, True), (5000.0, False)])
def test_free_bar_ci_fit_unconfirmed_fallback(slow, want):
    fb = s4.free_bar(synthetic(indexer={"a": [48.0, 50.0, 46.0], "b": [95.0 + slow, 94.0 + slow, 99.0 + slow]},
                               timing={"a": ["unconfirmed"] * 3, "b": ["valid", "unconfirmed", "valid"]}))
    f6 = fb["clauses"]["F6"]
    assert f6["value"]["timing_status"] == {"A": "unconfirmed", "B": "valid"}
    assert f6["value"]["L_A"] == 48.0 and f6["value"]["L_B"] == 97.0 + slow
    assert f6["pass"] is want and fb["result"] in ("pass", "fail")


# --- T18: paid seeding -------------------------------------------------------------------------------------
def seed_call(lab: Lab, arm: str = "a", database: str = "raas_q8_a_1x_1"):
    state = s4.prereg_state(lab.ctx)
    ev = s4.Evidence.load(lab.ctx.evidence_path)
    return s4.seed(lab.ctx, state, ev, arm, database), ev


def test_seed_secret_mismatch_exit_3_before_seed(barred):
    write_env(barred.wt["a"] / ".env", OTHER_SECRET, "a")
    probes = len(barred.probes)
    with pytest.raises(s4.Stop, match="secret_mismatch"):
        seed_call(barred)
    assert not barred.children.ran("biz.seed") and len(barred.probes) == probes
    assert barred.run("paid", "--arm", "a", "--n", "1") == 3
    assert not barred.children.ran("eval.run")
    assert barred.evidence["paid"]["seeding"][0]["secret_match"] is False


@pytest.mark.parametrize("counter", s4.ROLE_COUNTERS)
def test_seed_role_change_exit_3(barred, counter):
    barred.children.seed_out = {counter: 3}
    probes = len(barred.probes)
    assert barred.run("paid", "--arm", "a", "--n", "1") == 3
    assert not barred.children.ran("eval.run") and len(barred.probes) == probes
    rec = barred.evidence["paid"]["seeding"][0]
    assert rec["role_stats"][counter] == 3 and rec["login_probe"] is None


def test_seed_probe_failure_exit_3(barred):
    barred.probe_ok = False
    assert barred.run("paid", "--arm", "a", "--n", "1") == 3
    assert len(barred.children.ran("biz.seed")) == 1 and not barred.children.ran("eval.run")
    assert barred.evidence["paid"]["seeding"][0]["login_probe"] == {"role": "u_u001", "ok": False}


def test_seed_record_has_no_secret(barred, capsys):
    rec, ev = seed_call(barred)
    assert rec["secret_match"] is True and rec["login_probe"] == {"role": "u_u001", "ok": True}
    assert rec["role_stats"] == {"roles_created": 0, "stale_users_disabled": 0, "memberships_granted": 0,
                                 "memberships_revoked": 0, "users": 240, "groups": 36}
    assert rec["seconds"] == 4.0 and rec["database"] == "raas_q8_a_1x_1"
    cmd, env, cwd = barred.children.ran("biz.seed")[0]
    assert cmd[4:] == ["biz.seed", "--seed", "7", "--scale", "1"] and cwd == barred.wt["a"]
    assert env["DATABASE_URL"].endswith("/raas_q8_a_1x_1") and "RAAS_SQL_SECRET" not in env
    text = barred.ctx.evidence_path.read_text() + capsys.readouterr().out + barred.out.getvalue()
    assert SECRET not in text and hashlib.sha256(SECRET.encode()).hexdigest() not in text


# --- T19: paid runs and the leak sweep ------------------------------------------------------------------------
def test_paid_refuses_unless_bar_pass(tagged, capsys):
    tagged.measured(r={"a": [47, 43, 46], "b": [50, 48, 51]})
    assert tagged.evidence["free_bar"]["result"] == "fail"
    assert tagged.run("paid", "--arm", "a", "--n", "1") == 2
    assert tagged.run("leak") == 2
    assert "free_bar_not_pass" in capsys.readouterr().err
    assert not tagged.children.ran("eval.run") and not tagged.children.ran("biz.seed")
    assert tagged.run("report") == 0
    data = tagged.evidence
    assert data["paid"] == {"skipped": "free bar fail"} and data["result"] == "fail"
    assert data["decision"]["shipped"] is False


def test_paid_order(barred, capsys):
    assert barred.run("paid", "--arm", "b", "--n", "1") == 2
    assert "order" in capsys.readouterr().err
    barred.paid_all()
    runs = barred.evidence["paid"]["runs"]
    assert [(r["arm"], r["build"]) for r in runs] == s4.PAID_ORDER and all(r["counted"] for r in runs)
    assert [c[2].name for c in barred.children.ran("eval.run")] == ["q8-a", "q8-b", "q8-b", "q8-a", "q8-a", "q8-b"]
    assert [s["database"] for s in barred.evidence["paid"]["seeding"]] == [
        s4.build_name(a, "1x", n) for a, n in s4.PAID_ORDER]
    assert barred.run("paid", "--arm", "a", "--n", "1") == 0
    assert len(barred.children.ran("eval.run")) == 6


def test_paid_repeat_rule(barred):
    barred.children.eval_runs["q8-a-1x-1"] = {"complete": False}
    assert barred.run("paid", "--arm", "a", "--n", "1") == 0
    first = barred.evidence["paid"]["runs"][0]
    assert first["counted"] is False and first["complete"] is False
    assert barred.run("paid", "--arm", "b", "--n", "1") == 2
    assert barred.run("paid", "--arm", "a", "--n", "1") == 0
    runs = barred.evidence["paid"]["runs"]
    assert [r["run_id"] for r in runs] == ["q8-a-1x-1", "q8-a-1x-1-r2"] and runs[1]["counted"] is True
    assert runs[1]["agent"]["from_run"] == "q8-a-1x-1" and runs[1]["agent"]["metrics"] == AGENT_OK
    assert len(barred.children.ran("agent.live_eval")) == 1 and len(barred.children.ran("biz.seed")) == 1
    assert barred.run("paid", "--arm", "b", "--n", "1") == 0


def test_paid_record_fields_and_agent_copy(barred):
    assert barred.run("paid", "--arm", "a", "--n", "1") == 0
    rec = barred.evidence["paid"]["runs"][0]
    for key in ("arm", "build", "run_id", "arm_sha", "config_hash", "usd", "complete", "judge_errors",
                "permission_denied", "judge_correct", "refusal_accuracy", "judge_faithful", "unfaithful_rows",
                "counted", "agent", "ledger", "prereg_sha", "prereg_block_sha256"):
        assert key in rec, key
    assert (rec["arm"], rec["build"], rec["run_id"], rec["usd"]) == ("a", 1, "q8-a-1x-1", 0.69)
    assert rec["permission_denied"] == {"n": 8, "refused": 8} and rec["judge_correct"] == 0.711
    assert rec["config_hash"] == "cfg-a" and rec["run_dir"] == "q8-a/runs/eval-q8-a-1x-1"
    assert rec["agent"]["file"] == "q8-a/runs/agent-1.json" and rec["agent"]["metrics"] == AGENT_OK
    assert rec["agent"]["n_controls"] == 6 and rec["agent"]["usd"] == 0.3
    cmd, env, cwd = barred.children.ran("eval.run")[0]
    assert cmd[4:] == ["eval.run", "--model", "real", "--judge", "real", "--max-usd", "1.5", "--database",
                       "raas_q8_a_1x_1", "--source", "source", "--run-id", "q8-a-1x-1"]
    assert env["DATABASE_URL"].endswith("/raas_q8_a_1x_1") and cwd == barred.wt["a"]
    cmd, env, cwd = barred.children.ran("agent.live_eval")[0]
    assert cmd[4:] == ["agent.live_eval", "--max-usd", "0.3"] and env["DATABASE_URL"].endswith("/raas_q8_a_1x_1")


def test_leak_env_and_record(barred, capsys):
    for arm, n in s4.PAID_ORDER[:5]:
        assert barred.run("paid", "--arm", arm, "--n", n) == 0
    assert barred.run("leak") == 2
    assert "three counted runs" in capsys.readouterr().err
    assert barred.run("paid", "--arm", "b", "--n", 3) == 0
    assert barred.run("leak") == 0
    cmd, env, cwd = barred.children.ran("eval.leak_sweep")[0]
    assert cmd[4:] == ["eval.leak_sweep", "--full", "--source-dir", "source"] and cwd == barred.wt["b"]
    assert env["DATABASE_URL"].endswith("/raas_q8_b_1x_1") and re.fullmatch(r"[0-9a-f]{64}", env["RAAS_TOKEN_SECRET"])
    assert "RAAS_SQL_SECRET" not in env
    leak = barred.evidence["paid"]["leak_full"]
    assert leak["database"] == "raas_q8_b_1x_1" and leak["worktree"] == "q8-b" and leak["path"] == "q8-b/runs/leak-full.json"
    assert (leak["leaks"], leak["filter_mismatches"], leak["recheck_failures"], leak["seconds"]) == (0, 0, 0, 1800.0)
    text = barred.ctx.evidence_path.read_text()
    assert env["RAAS_TOKEN_SECRET"] not in text and "RAAS_TOKEN_SECRET" not in text


def test_spend_from_ledger_spans(barred):
    ledger = barred.repo.path / "runs" / "costs.jsonl"
    barred.run("paid", "--arm", "a", "--n", 1)
    with open(ledger, "a") as fh:
        fh.write(json.dumps({"purpose": "another lane", "usd": 0.07}) + "\n")
    for arm, n in s4.PAID_ORDER[1:]:
        assert barred.run("paid", "--arm", arm, "--n", n) == 0
    assert barred.run("leak") == 0
    assert barred.run("report") == 0
    data = barred.evidence
    first = data["paid"]["runs"][0]["ledger"]
    assert first["eval"] == {"start": 0, "end": first["agent"]["start"], "lines": 1, "usd": 0.69}
    assert first["agent"]["lines"] == 1 and first["agent"]["usd"] == 0.3
    assert data["paid"]["leak_full"]["ledger"]["leak"]["lines"] == 0
    spend = data["spend"]
    assert spend["per_run"]["q8-b-1x-2"] == {"eval_usd": 0.69, "agent_usd": 0.3}
    assert spend["total_usd"] == pytest.approx(5.94) and spend["ledger_at_report"]["usd"] == pytest.approx(6.01)
    assert spend["foreign"] == {"spans": [{"start": first["agent"]["end"],
                                           "end": data["paid"]["runs"][1]["ledger"]["eval"]["start"],
                                           "lines": 1, "usd": 0.07}], "usd": 0.07}
    assert s4.foreign_sentence(spend) in data["answer"]["text"] and data["answer"]["figures"]["foreign_usd"] == 0.07
    assert s4.ledger_problem(barred.ctx, data, ledger.read_bytes()) is None


def span_lab(tmp_path: Path, leak_line: bool = False) -> tuple[SimpleNamespace, dict, bytes, list[int]]:
    """A synthetic ledger: one line before prereg, two runs with a foreign line between them, the leak sweep."""
    usds = [0.5, 0.69, 0.3, 0.07, 0.7, 0.31] + ([0.01] if leak_line else [])
    lines = [json.dumps({"usd": u}).encode() + b"\n" for u in usds]
    raw, offs = b"".join(lines), [0]
    for line in lines:
        offs.append(offs[-1] + len(line))
    runs = []
    for i, (arm, eval_at) in enumerate((("a", 1), ("b", 4))):
        run_id = f"q8-{arm}-1x-1"
        run_dir = tmp_path / f"q8-{arm}" / "runs" / f"eval-{run_id}"
        run_dir.mkdir(parents=True)
        segment = {"started_at": "t", "offset": offs[eval_at], "end_offset": offs[eval_at + 1]}
        (run_dir / "ledger.json").write_text(json.dumps({"segments": [segment]}))
        (run_dir / "summary.json").write_text(json.dumps({"usd": usds[eval_at]}))
        runs.append({"run_id": run_id, "run_dir": f"q8-{arm}/runs/eval-{run_id}", "agent": {"usd": usds[eval_at + 1]},
                     "ledger": {"eval": s4.ledger_span(raw, offs[eval_at], offs[eval_at + 1]),
                                "agent": s4.ledger_span(raw, offs[eval_at + 1], offs[eval_at + 2])}})
    leak_end = offs[7] if leak_line else offs[6]
    data = {"preregistration": {"spend": {"ledger_at_prereg": s4.ledger_at(raw[:offs[1]])}},
            "paid": {"runs": runs, "leak_full": {"ledger": {"leak": s4.ledger_span(raw, offs[6], leak_end)}}}}
    data["spend"] = s4.spend_record(data, raw, s4.ledger_at(raw))
    data["answer"] = {"text": s4.foreign_sentence(data["spend"]) or ""}
    return SimpleNamespace(wt_parent=tmp_path), data, raw, offs


def test_spend_ledger_spans_foreign_line_between_runs(tmp_path):
    ctx, data, raw, offs = span_lab(tmp_path)
    assert s4.ledger_problem(ctx, data, raw) is None
    spend = data["spend"]
    assert spend["foreign"] == {"spans": [{"start": offs[3], "end": offs[4], "lines": 1, "usd": 0.07}], "usd": 0.07}
    assert spend["total_usd"] == pytest.approx(2.0) and spend["ledger_at_report"]["lines"] == 6
    assert spend["per_run"] == {"q8-a-1x-1": {"eval_usd": 0.69, "agent_usd": 0.3},
                                "q8-b-1x-1": {"eval_usd": 0.7, "agent_usd": 0.31}}
    data["answer"]["text"] = ""
    assert s4.ledger_problem(ctx, data, raw) == "answer does not state spend.foreign"


def test_spend_ledger_span_ending_mid_line_fails(tmp_path):
    ctx, data, raw, offs = span_lab(tmp_path)
    data["paid"]["runs"][1]["ledger"]["eval"] = s4.ledger_span(raw, offs[4], offs[5] - 3)
    assert "line boundaries" in s4.ledger_problem(ctx, data, raw)


def test_spend_ledger_eval_span_differs_from_run_ledger_json(tmp_path):
    ctx, data, raw, offs = span_lab(tmp_path)
    segment = {"started_at": "t", "offset": offs[3], "end_offset": offs[5]}
    (tmp_path / "q8-b/runs/eval-q8-b-1x-1/ledger.json").write_text(json.dumps({"segments": [segment]}))
    assert "differs from ledger.json" in s4.ledger_problem(ctx, data, raw)


def test_spend_ledger_summary_and_agent_usd_checked(tmp_path):
    ctx, data, raw, _ = span_lab(tmp_path)
    (tmp_path / "q8-a/runs/eval-q8-a-1x-1/summary.json").write_text(json.dumps({"usd": 0.68}))
    assert "summary.json usd 0.68" in s4.ledger_problem(ctx, data, raw)
    ctx, data, raw, _ = span_lab(tmp_path / "x")
    data["paid"]["runs"][1]["agent"]["usd"] = 0.4
    assert "the agent's usd 0.4" in s4.ledger_problem(ctx, data, raw)


def test_spend_ledger_non_empty_leak_span_fails(tmp_path):
    ctx, data, raw, _ = span_lab(tmp_path, leak_line=True)
    assert "leak is not empty" in s4.ledger_problem(ctx, data, raw)


def test_spend_ledger_total_must_match_growth(tmp_path):
    ctx, data, raw, _ = span_lab(tmp_path)
    data["spend"]["total_usd"] += 0.01
    assert s4.ledger_problem(ctx, data, raw) == "spend.total_usd differs from its recomputation"
    ctx, data, raw, offs = span_lab(tmp_path / "x")
    data["paid"]["runs"][1]["ledger"]["agent"]["usd"] = 0.3
    assert "recomputes to 0.31" in s4.ledger_problem(ctx, data, raw)


# --- T20: report -------------------------------------------------------------------------------------------
def paid_run(arm: str, n: int, **metrics) -> dict:
    vals = {m: 0.8 for m in s4.GATE_EVAL_RULES}
    vals.update(wrong_version_rate=0.0, false_refusal_rate=0.04, judge_correct=0.711, judge_faithful=1.0,
                refusal_accuracy=0.95)
    vals.update(metrics)
    return {"arm": arm, "build": n, "run_id": f"q8-{arm}-1x-{n}", "counted": True, "complete": True,
            "judge_errors": 0, "permission_denied": {"n": 8, "refused": 8}, "correct_ids": ["q1"],
            "unfaithful_rows": [], "refusal_correct": 80, "per_category": {},
            "metrics": {m: {"overall": v, "n": 90} for m, v in vals.items()},
            "agent": {"metrics": dict(AGENT_OK), "n_controls": 6}}


def runs_with(b_metric: str, b_value: float, a_values=(0.70, 0.72, 0.71)) -> tuple[list, list]:
    runs_a = [paid_run("a", n, **{b_metric: v}) for n, v in zip((1, 2, 3), a_values)]
    runs_b = [paid_run("b", n, **{b_metric: b_value}) for n in (1, 2, 3)]
    return runs_a, runs_b


@pytest.mark.parametrize("key, metric, k", [("D1", "judge_correct", 2), ("D2", "refusal_accuracy", 2),
                                            ("D3", "judge_faithful", 1)])
@pytest.mark.parametrize("spread_a", [0.0, 0.05])
def test_must_not_drop_tolerance_boundaries(key, metric, k, spread_a):
    a_values = (0.70, 0.70 + spread_a, 0.70 + spread_a / 2)
    mean_a = sum(a_values) / 3
    tol = max(spread_a, k / 90)
    inside = s4.must_not_drop(*runs_with(metric, mean_a - tol + 1e-6, a_values))[key]
    outside = s4.must_not_drop(*runs_with(metric, mean_a - tol - 1e-4, a_values))[key]
    assert inside["pass"] is True and outside["pass"] is False
    assert inside["tolerance"] == pytest.approx(tol, abs=1e-6) and inside["n"] == 90
    assert inside["rule"] == f"max(spread_A, {k}/n)" and inside["spread_A"] == pytest.approx(spread_a, abs=1e-6)
    assert inside["mean_A"] == pytest.approx(mean_a, abs=1e-6)


def test_second_incomplete_run_fails_m1(barred, capsys):
    barred.children.eval_runs["q8-a-1x-1"] = {"complete": False}
    barred.children.eval_runs["q8-a-1x-1-r2"] = {"judge_errors": 2}
    assert barred.run("paid", "--arm", "a", "--n", "1") == 0
    assert barred.run("paid", "--arm", "a", "--n", "1") == 0
    assert barred.run("paid", "--arm", "b", "--n", "1") == 2
    assert "m1_failed" in capsys.readouterr().err
    assert barred.run("report") == 0
    data = barred.evidence
    assert data["paid"]["must_hold"]["M1"]["pass"] is False and data["paid"]["result"] == "fail"
    assert data["result"] == "fail" and data["decision"] == {"shipped": False,
                                                             "reason": "failed the Q8 bar: paid stage fail"}


def test_gate_preview_failure_leaves_paid_result():
    runs_a, runs_b = runs_with("citation_recall", 0.70, (0.80, 0.80, 0.80))
    data = {"free_bar": {"clauses": {"F5": {"pass": True}}},
            "paid": {"runs": runs_a + runs_b, "seeding": [], "leak_full": {"leaks": 0, "filter_mismatches": 0,
                                                                            "recheck_failures": 0}}}
    out = s4.paid_report(data, ROOT / s4.GATE_YAML_REL)
    gp = out["gate_preview_paid"]
    rules = {r["name"]: r for r in gp["rules"]}
    assert len(rules) == 9 and set(rules) == {*s4.GATE_EVAL_RULES, "agent_controls_answered"}
    assert rules["citation_recall"]["b_mean_pass"] is False and rules["citation_recall"]["n_pass"] == 0
    assert rules["citation_recall"]["tolerance"] == pytest.approx(2 / 90)
    assert rules["judge_correct"]["b_mean_pass"] is True and rules["agent_controls_answered"]["n_pass"] == 3
    assert gp["any_fail"] is True and out["result"] == "pass"
    assert gp["agent_must_holds"]["B"][0]["pass"] is True
    runs_b[0]["agent"]["metrics"]["rls_safe"] = 0.9
    assert s4.paid_report(data, ROOT / s4.GATE_YAML_REL)["gate_preview_paid"]["agent_must_holds"]["B"][0]["pass"] \
        is False


@pytest.mark.parametrize("free, paid, release, result, shipped, reason", [
    ("pass", "pass", None, "pass", False, s4.DECISION_PENDING),
    ("pass", "pass", "not_reached", "pass", False, s4.DECISION_PENDING),
    ("pass", "pass", "merged", "pass", True, s4.DECISION_SHIPPED),
    ("pass", "pass", "failed", "pass", False, "passed the Q8 bar, failed the release gate"),
    ("pass", "fail", None, "fail", False, "failed the Q8 bar: paid stage fail"),
    ("fail", None, None, "fail", False, "failed the Q8 bar: free bar fail"),
    ("undecided", None, None, "undecided", False, "undecided: a 10x pair window stayed unconfirmed"),
])
def test_decision_rule(free, paid, release, result, shipped, reason):
    assert s4.decide(free, paid, release) == (result, {"shipped": shipped, "reason": reason})


def reported(lab: Lab) -> dict:
    lab.paid_all()
    assert lab.run("leak") == 0
    assert lab.run("report") == 0
    return lab.evidence


def test_disclosures_copied_byte_identical(barred):
    data = reported(barred)
    assert data["disclosures"] == data["preregistration"]["disclosures"] == SPEC_DISCLOSURES
    raw = barred.ctx.evidence_path.read_text()
    for sentence in SPEC_DISCLOSURES.values():
        assert raw.count(json.dumps(sentence, ensure_ascii=False)) >= 2
    assert data["complete"] is True and data["test_changes"] == s4.TEST_CHANGES
    assert data["release_gate"] == {"outcome": "not_reached"} and data["result"] == "pass"
    assert data["decision"] == {"shipped": False, "reason": s4.DECISION_PENDING}
    assert data["paid"]["must_hold"] == {"M1": {"pass": True, "failed_runs": [], "m1_failed": None},
                                         "M2": {"pass": True}, "M3": {"pass": True}, "M4": {"pass": True}}
    assert set(data["paid"]["must_not_drop"]) == {"D1", "D2", "D3"}
    assert data["paid"]["unfaithful_rows"] == [{"arm": "b", "build": n, "question_id": "q-denied-001"}
                                               for n in (1, 2, 3)]
    assert data["provenance"]["config_hash_A"] == "cfg-a" and data["provenance"]["code_fingerprint_B"] == "fp-b"
    assert data["snapshot"]["after"]["databases"] == FakeCatalog().protected


def test_answer_has_required_sentences(barred):
    data = barred.evidence
    data["latency"]["1x_2"]["B"]["search_used"] = "exact_by_planner"
    barred.save(data)
    data = reported(barred)
    text = data["answer"]["text"]
    for key in ("tuning_set", "winners_curse", "global_df"):
        assert SPEC_DISCLOSURES[key] in text
    assert "1x_2 B exact_by_planner" in text and data["answer"]["figures"]["non_hnsw_cells"] == [
        "1x_2 B exact_by_planner"]
    sentence = data["answer"]["keyword_empty"]
    assert sentence in text and "4, 4, 4 of 90 questions on the three S4 10x builds" in sentence
    assert "4, 4, 4 on the three S4 1x builds" in sentence
    assert "Result: pass." in text and "paid gate preview flags no rule" in text


# --- T21: release gate -------------------------------------------------------------------------------------
def gate_run(conclusion: str, steps: dict[str, str], attempt: int = 1, job: str | None = None) -> dict:
    return {"conclusion": conclusion, "attempt": attempt,
            "jobs": [{"name": "gate", "conclusion": job or conclusion,
                      "steps": [{"name": n, "conclusion": c} for n, c in steps.items()]}]}


GREEN = gate_run("success", {"pytest": "success", "paid eval": "success", "eval.gate": "success"})
RELEASE_CASES = {
    "a_runner": (gate_run("failure", {"uv sync": "success", "indexer.run": "cancelled"}, job="cancelled"),
                 "##[error]The job running on runner GitHub Actions 7 has exceeded the maximum execution time of "
                 "40 minutes.", None, "a"),
    "b_download": (gate_run("failure", {"uv sync": "failure"}),
                   "uv sync\terror: Failed to download `numpy==2.1.3`\n  Caused by: connection reset", None, "b"),
    "c_anthropic_api": (gate_run("failure", {"pytest": "success", "paid eval": "success", "eval.gate": "failure"}),
                        "paid eval\tanthropic.InternalServerError: Error code: 529 - {'type': 'error', 'error': "
                        "{'type': 'overloaded_error', 'message': 'Overloaded'}}",
                        {"rules": [{"name": "eval_judge_errors", "status": "fail"}]}, "c"),
}
OFF_LIST = {
    "metric": (gate_run("failure", {"pytest": "success", "eval.gate": "failure"}), "eval.gate\tFAIL judge_correct",
               {"rules": [{"name": "judge_correct", "status": "fail"}]}, ["judge_correct"]),
    "pytest": (gate_run("failure", {"pytest": "failure"}), "pytest\tFAILED tests/test_x.py::test_y",
               None, ["pytest"]),
    "malformed_judge": (gate_run("failure", {"pytest": "success", "eval.gate": "failure"}),
                        "paid eval\tjudge reply: JSONDecodeError: malformed judge reply\neval.gate\tanthropic "
                        "Error code: 529 earlier", {"rules": [{"name": "eval_judge_errors", "status": "fail"}]},
                        ["eval_judge_errors"]),
    "baseline_invalid": (gate_run("failure", {"pytest": "success", "eval.gate": "failure"}),
                         "eval.gate\tbaseline_valid fail", {"rules": [{"name": "baseline_valid", "status": "fail"}]},
                         ["baseline_valid", "baseline_invalid"]),
}


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """A full fake-children pipeline through `report` (result pass), shared; `fresh` restores its evidence."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RAAS_LOCK_DIR", str(tmp_path_factory.mktemp("locks")))
        no_connect(mp)
        lab = Lab(tmp_path_factory.mktemp("pipeline"), mp)
        run_pipeline(lab)
        yield lab


@pytest.fixture
def fresh(pipeline, monkeypatch):
    no_connect(monkeypatch)
    saved = pipeline.ctx.evidence_path.read_bytes()
    pipeline.gh.runs.clear()
    pipeline.gh.logs.clear()
    pipeline.gh.pr_state = "OPEN"
    pipeline.summaries.clear()
    yield pipeline
    pipeline.ctx.evidence_path.write_bytes(saved)


def release(lab: Lab, run_id: int, run: dict, log: str = "", summary: dict | None = None, capsys=None) -> dict:
    lab.gh.runs[run_id], lab.gh.logs[run_id] = run, log
    if summary is not None:
        lab.summaries[run_id] = summary
    assert lab.run("release-gate", "--pr", 41, "--run", run_id) == 0
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


@pytest.mark.parametrize("item", sorted(RELEASE_CASES))
def test_release_gate_infra_list_then_green(fresh, capsys, item):
    run, log, summary, letter = RELEASE_CASES[item]
    out = release(fresh, 900, run, log, summary, capsys)
    assert out["action"] == "rerun" and out["infra_match"]["item"] == letter
    rg = fresh.evidence["release_gate"]
    assert rg["infra_rerun"] is True and rg["outcome"] == "not_reached" and rg["infra_match"]["evidence_line"]
    assert rg["infra_match"]["evidence_line"] in log
    out = release(fresh, 900, {**GREEN, "attempt": 2}, capsys=capsys)
    assert out["action"] == "merge" and out["outcome"] == "not_reached"
    fresh.gh.pr_state = "MERGED"
    out = release(fresh, 900, {**GREEN, "attempt": 2}, capsys=capsys)
    data = fresh.evidence
    assert out["outcome"] == "merged" and data["decision"] == {"shipped": True, "reason": s4.DECISION_SHIPPED}
    assert data["release_gate"]["infra_match"]["item"] == letter and data["result"] == "pass"
    assert [a["attempt"] for a in data["release_gate"]["attempts"]] == [1, 2]


@pytest.mark.parametrize("case", sorted(OFF_LIST))
def test_release_gate_off_list_closes(fresh, capsys, case):
    run, log, summary, rules = OFF_LIST[case]
    out = release(fresh, 901, run, log, summary, capsys)
    data = fresh.evidence
    assert out["action"] == "close" and out["outcome"] == "failed" and out["infra_match"] is None
    assert data["release_gate"]["failing_rules"] == rules and data["result"] == "pass"
    assert data["decision"] == {"shipped": False, "reason": "passed the Q8 bar, failed the release gate"}
    assert "S4 passed the Q8 bar, failed the release gate." in data["answer"]["text"]


def test_release_gate_two_list_matches(fresh, capsys):
    run, log, summary, _ = RELEASE_CASES["c_anthropic_api"]
    assert release(fresh, 902, run, log, summary, capsys)["action"] == "rerun"
    out = release(fresh, 902, {**run, "attempt": 2}, log, summary, capsys)
    assert out["action"] == "close" and out["outcome"] == "failed"
    assert fresh.evidence["decision"]["reason"] == "passed the Q8 bar, failed the release gate"


def test_release_gate_first_green_merges(fresh, capsys):
    assert release(fresh, 903, GREEN, capsys=capsys)["action"] == "merge"
    assert fresh.evidence["release_gate"]["outcome"] == "not_reached"
    assert fresh.run("verify") == 0


# --- T22: verify -------------------------------------------------------------------------------------------
def test_verify_passes_synthetic(fresh, capsys):
    assert fresh.run("verify") == 0
    out = capsys.readouterr().out
    assert "verify: ok tag" in out and "verify: ok size" in out and "FAIL" not in out


def mutate(path: str, value):
    def apply(data):
        node = data
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[int(k)] if isinstance(node, list) else node[k]
        last = keys[-1]
        if value is DELETE:
            del node[last]
        else:
            node[last] = value(node[last]) if callable(value) else value
    return apply


DELETE = object()
VERIFY_CASES = [
    ("hashes", mutate("runs.0.prereg_block_sha256", "0" * 64)),
    ("hashes", mutate("builds.raas_q8_a_1x_1.prereg_sha", DELETE)),
    ("hashes", mutate("paid.runs.0.prereg_sha", "f" * 40)),
    ("complete", mutate("complete", False)),
    ("complete", mutate("builds.raas_q8_b_10x_3", DELETE)),
    ("complete", mutate("latency.1x_3", DELETE)),
    ("disclosures", mutate("disclosures.global_df", lambda s: s + " ")),
    ("disclosures", mutate("disclosures.df0_blocks_fallback", DELETE)),
    ("disclosures", mutate("disclosures.extra", "x")),
    ("disclosures", mutate("answer.text", lambda s: s.replace(SPEC_DISCLOSURES["winners_curse"], ""))),
    ("p95_windows", mutate("latency.10x_2.A.p95_ms", None)),
    ("p95_windows", mutate("latency.10x_1.B.table_stats.window_end.autovacuum_count", 1)),
    ("plans_and_leaks", mutate("recall.raas_q8_a_10x_2.vector_generic_plans", 1)),
    ("plans_and_leaks", mutate("latency.1x_1.B.served_leaks", 1)),
    ("plans_and_leaks", mutate("latency.1x_1.A.generic_plans", 2)),
    ("plans_and_leaks", mutate("recall.raas_q8_b_1x_2.keyword_empty.n", 5)),
    ("recompute", mutate("free_bar.result", "fail")),
    ("recompute", mutate("paid.result", "fail")),
    ("recompute", mutate("paid.must_not_drop.D1.tolerance", 0.5)),
    ("recompute", mutate("result", "undecided")),
    ("recompute", mutate("decision.shipped", True)),
    ("ledger", mutate("paid.runs.1.ledger.eval.usd", 0.5)),
    ("ledger", mutate("spend.foreign.usd", 0.01)),
    ("ledger", mutate("spend.ledger_at_report.usd", 9.0)),
    ("snapshot", mutate("snapshot.after.databases.raas.relfilenode", 1)),
    ("snapshot", mutate("databases_at_report", [])),
    ("hygiene", mutate("answer.note", "see /Users/someone/raas")),
    ("hygiene", mutate("answer.note", "a CNRY-0001 canary")),
    ("size", mutate("answer.padding", "x" * 5_000_000)),
]


@pytest.mark.parametrize("check, change", VERIFY_CASES, ids=[f"{i}-{c}" for i, (c, _) in enumerate(VERIFY_CASES)])
def test_verify_flags_each_violation(fresh, capsys, check, change):
    data = fresh.evidence
    change(data)
    fresh.save(data)
    assert fresh.run("verify") == 1
    out = capsys.readouterr().out
    assert f"verify: FAIL {check}:" in out, out


def test_verify_flags_tag(fresh, capsys):
    tag_sha = fresh.repo.git("rev-parse", s4.TAG)
    fresh.repo.git("tag", "-d", s4.TAG)
    try:
        assert fresh.run("verify") == 1
        assert "verify: FAIL tag:" in capsys.readouterr().out
    finally:
        fresh.repo.git("tag", s4.TAG, tag_sha)
    assert fresh.run("verify") == 0


def test_verify_live_snapshot(fresh, capsys):
    assert fresh.run("verify", "--live") == 0
    assert "verify: ok live_snapshot" in capsys.readouterr().out
    saved = json.loads(json.dumps(fresh.catalog.protected))
    fresh.catalog.protected["raas"]["relfilenode"] += 1
    try:
        assert fresh.run("verify", "--live") == 1
        out = capsys.readouterr().out
        assert "verify: FAIL live_snapshot: raas: relfilenode changed" in out
    finally:
        fresh.catalog.protected = saved


# --- T23: end to end with fake children ------------------------------------------------------------------------
def run_pipeline(lab: Lab) -> None:
    lab.preregister()
    lab.build_all()
    lab.windows()
    assert lab.run("bar") == 0
    lab.paid_all()
    assert lab.run("leak") == 0
    assert lab.run("report") == 0


def test_pipeline_with_fake_children(tmp_path, monkeypatch, capsys, connect_guard):
    lab = Lab(tmp_path, monkeypatch)
    lab.preregister()
    assert lab.repo.git("diff-tree", "--no-commit-id", "--name-only", "-r", s4.TAG) == s4.EVIDENCE_REL
    assert lab.repo.git("ls-remote", "origin", f"refs/tags/{s4.TAG}").split()[0] == lab.repo.git("rev-parse",
                                                                                                 s4.TAG)
    lab.build_all(s4.BUILD_ORDER[:3])
    lab.children.fail_once.add("_s3eq")
    lab.build_all(s4.BUILD_ORDER[3:5])
    with pytest.raises(RuntimeError, match="injected"):
        lab.build(s4.BUILD_ORDER[5])
    assert s4.BUILD_ORDER[5] in lab.evidence["builds"] and s4.BUILD_ORDER[5] not in lab.evidence["recall"]
    lab.build_all(s4.BUILD_ORDER[5:])
    assert len(lab.children.ran("scripts.fresh_db", s4.BUILD_ORDER[5])) == 1
    for name in s4.BUILD_ORDER:
        assert len(lab.children.ran("indexer.run", name)) == 1
    for scale, n in s4.PAIR_ORDER[:3]:
        assert lab.run("latency", "--scale", scale, "--n", n) == 0
    lab.children.fail_once.add("_plancheck")
    with pytest.raises(RuntimeError, match="injected"):
        lab.run("latency", "--scale", "1x", "--n", 1)
    assert "1x_1" not in lab.evidence.get("latency", {})
    for scale, n in s4.PAIR_ORDER[3:]:
        assert lab.run("latency", "--scale", scale, "--n", n) == 0
    for scale, n in s4.PAIR_ORDER:
        assert lab.run("latency", "--scale", scale, "--n", n) == 0
    assert lab.run("bar") == 0
    lab.paid_all()
    assert lab.run("leak") == 0
    assert lab.run("report") == 0
    assert lab.run("verify") == 0
    data = lab.evidence
    assert data["free_bar"]["result"] == "pass" and data["result"] == "pass" and data["complete"] is True
    assert len(data["builds"]) == 12 and len(data["recall"]) == 12 and len(data["latency"]) == 6
    assert [lat["pass_order"] for lat in data["latency"].values()] == [s4.PASS_ORDER[n] for _, n in s4.PAIR_ORDER]
    lat = data["latency"]["10x_1"]
    assert lat["latency_status"] == "valid" and lat["A"]["p95_ms"] > lat["B"]["p95_ms"]
    assert lat["A"]["generic_plans"] == 0 and lat["B"]["table_stats"]["plan_check"] == STATS_ROW
    assert lat["autovacuum_wait_s"] == 0 and lat["B"]["lexeme_lookup_ms"]["n"] == 450
    assert data["free_bar"]["clauses"]["F2"]["pass"] is True
    assert all(s["kind"] in ("CREATE", "EXPLAIN", "SHOW") for s in data.get("statements", []))
    assert not any(name for name in connect_guard)
    assert sum(1 for c in lab.children.calls if c[0][4:6] == ["scripts.s4_ab", "_plancheck"]) == 13
    assert not s4.has_home_path(lab.ctx.evidence_path.read_text())


# --- post-tag ruling (F): worker shim, driver lock, supersede, smoke (the generic-plans rule is under T14) -----
SHIM_STUB = ('GENERIC_PLANS_SQL = "old"\n\n\ndef main(argv):\n    import json\n'
             '    print(json.dumps({"argv": argv, "sql": GENERIC_PLANS_SQL}))\n    return 0\n')
SHIM_ARGS = ["--arm", "b", "--database", "raas_q8_b_1x_1", "--scale", "1x"]


def run_shim(cwd: Path, pythonpath: Path | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    return subprocess.run([sys.executable, "-c", s4.WORKER_SHIM, *SHIM_ARGS], cwd=cwd, env=env, capture_output=True,
                          text=True)


def test_worker_shim_overrides_sql_and_refuses_module_outside_cwd(tmp_path):
    inside = tmp_path / "arm"
    (inside / "scripts").mkdir(parents=True)
    (inside / "scripts" / "__init__.py").write_text("")
    (inside / "scripts" / "s4_ab.py").write_text(SHIM_STUB)
    res = run_shim(inside)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == {"argv": ["_worker", *SHIM_ARGS], "sql": s4.GENERIC_PLANS_SQL}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    res = run_shim(elsewhere, pythonpath=inside)
    assert res.returncode == 3 and res.stdout == ""


def test_proc_worker_runs_shim_in_arm_worktree(lab, monkeypatch):
    seen = {}
    monkeypatch.setattr(s4, "ProcWorker", lambda cmd, cwd, env: seen.update(cmd=cmd, cwd=cwd, env=env) or "worker")
    assert s4.proc_worker(lab.ctx, "b", "raas_q8_b_10x_1", "10x") == "worker"
    assert seen["cmd"] == ["uv", "run", "python", "-c", s4.WORKER_SHIM, "--arm", "b", "--database", "raas_q8_b_10x_1",
                           "--scale", "10x"]
    assert seen["cwd"] == lab.wt["b"] and seen["env"]["DATABASE_URL"].endswith("/raas_q8_b_10x_1")
    assert f"m.GENERIC_PLANS_SQL = {s4.GENERIC_PLANS_SQL!r}" in s4.WORKER_SHIM
    assert s4.WORKER_SHIM_SHA256 == hashlib.sha256(s4.WORKER_SHIM.encode()).hexdigest()


def unconfirmed_10x_1(lab: Lab) -> dict:
    """Synthetic builds, then pair 10x_1 run with every attempt failing generic_plans (unconfirmed, attempts)."""
    lab.measured()
    data = lab.evidence
    del data["latency"]
    lab.save(data)
    lab.dbs["raas_q8_b_10x_1"] = fdb = FakeDB()
    fdb.on_stats = [lambda d: setattr(d, "generic", d.generic + 1) for _ in range(10)]
    assert lab.run("latency", "--scale", "10x", "--n", "1") == 0
    return lab.evidence


def test_latency_records_worker_provenance(tagged):
    data = unconfirmed_10x_1(tagged)
    blob = tagged.repo.git("rev-parse", f"{tagged.h}:scripts/s4_ab.py")
    want = {"generic_plans_rule": "parameterised_only", "worker_shim_sha256": s4.WORKER_SHIM_SHA256,
            "arm_script_blob": {"A": blob, "B": blob}}
    rec, window = data["latency"]["10x_1"], data["windows"][-1]
    assert window["id"] == "10x_1"
    assert {k: rec[k] for k in want} == want == {k: window[k] for k in want}


def test_latency_refuses_arm_script_blob_mismatch(tagged, capsys):
    tagged.measured()
    data = tagged.evidence
    del data["latency"]
    tagged.save(data)
    wt = tagged.wt["b"]
    subprocess.run(["git", "update-index", "--assume-unchanged", "scripts/s4_ab.py"], cwd=wt, check=True)
    with open(wt / "scripts" / "s4_ab.py", "a", encoding="utf-8") as fh:
        fh.write("# edited\n")
    runs = len(tagged.evidence.get("runs") or [])
    assert tagged.run("latency", "--scale", "10x", "--n", "1") == 2
    assert "arm_script_blob: q8-b/scripts/s4_ab.py" in capsys.readouterr().err
    assert not tagged.workers and len(tagged.evidence.get("runs") or []) == runs


DRIVER_ARGV = [["build", "--arm", "a", "--scale", "1x", "--n", "1"], ["latency", "--scale", "10x", "--n", "1"], ["bar"],
               ["paid", "--arm", "a", "--n", "1"], ["leak"], ["report"], ["release-gate", "--pr", "41", "--run", "900"],
               ["supersede", "--pair", "10x_1", "--ruling", "R1"], ["smoke", "--arm", "a"]]


def test_driver_cmds_cover_the_ruling():
    assert [a[0] for a in DRIVER_ARGV] == list(s4.DRIVER_CMDS)
    assert {"build", "latency", "bar", "paid", "leak", "report", "release-gate", "supersede"} <= set(s4.DRIVER_CMDS)


@pytest.mark.parametrize("argv", DRIVER_ARGV, ids=[a[0] for a in DRIVER_ARGV])
def test_driver_lock_refuses_second_driver(lab, capsys, monkeypatch, argv):
    no_connect(monkeypatch)
    other = loadgate.Lock(s4.DRIVER_LOCK, lab.ctx.lock_dir)
    assert other.acquire("s4_ab latency")
    try:
        assert lab.run(*argv) == 2
        assert "refused: driver_running: q8-driver is held by pid" in capsys.readouterr().err
        assert loadgate.read_owner(other.path)["id"] == "s4_ab latency"
    finally:
        other.release()
    assert not lab.ctx.evidence_path.exists()


def test_driver_lock_held_while_running_and_stale_lock_taken(barred, monkeypatch):
    lock = barred.ctx.lock_dir / s4.DRIVER_LOCK
    lock.mkdir(parents=True)
    dead = 4_000_001
    (lock / "owner.json").write_text(json.dumps({"pid": dead, "id": "s4_ab latency", "started_at": "t0"}))

    def kill(pid, sig):
        if pid == dead:
            raise ProcessLookupError(pid)
        return os.kill(pid, sig)
    barred.ctx.kill = kill
    seen = []
    real = s4.cmd_bar
    monkeypatch.setattr(s4, "cmd_bar", lambda ctx: seen.append(loadgate.read_owner(lock)) or real(ctx))
    assert barred.run("bar") == 0
    assert seen[0]["pid"] == os.getpid() and seen[0]["id"] == "s4_ab bar"
    assert not lock.exists() and "bar: already computed; skipped" in barred.out.getvalue()
    events = [json.loads(ln) for ln in (barred.ctx.lock_dir / loadgate.EVENTS_FILE).read_text().splitlines()]
    assert [(e["event"], e["lock"], e["owner"]["pid"]) for e in events] == [("stale_lock_removed", "q8-driver", dead)]


DEVIATION_FIXED = {"latency_seen_before": False, "superseded": ["10x_1"],
                   "duplicate_run": {"started": "2026-12-09T22:59:53Z", "stopped": "2026-12-10T00:00Z",
                                     "runs_entry_lost": True},
                   "void_unrecorded": ["10x_2 attempts 23:08-00:00Z"], "smoke": {"a": None, "b": None}}


def test_supersede_moves_pair_and_renames_dump_unread(tagged, capsys):
    unconfirmed_10x_1(tagged)
    dump = tagged.repo.path / "runs" / "q8" / "latency-10x_1.json"
    dump.write_bytes(b"not json {")
    before = tagged.evidence
    tagged.out.seek(0)
    tagged.out.truncate()
    capsys.readouterr()
    assert tagged.run("supersede", "--pair", "10x_1", "--ruling", "7738a7b9") == 0
    data = tagged.evidence
    renamed = tagged.repo.path / "runs" / "q8" / "latency-10x_1.superseded.json"
    assert not dump.exists() and renamed.read_bytes() == b"not json {"
    assert data["latency"] == {}
    assert data["latency_superseded"] == {"10x_1": {
        **before["latency"]["10x_1"], "calls_path": "runs/q8/latency-10x_1.superseded.json",
        "calls_sha256": hashlib.sha256(b"not json {").hexdigest(), "superseded_by_ruling": "7738a7b9"}}
    i = next(i for i, w in enumerate(data["windows"]) if w["id"] == "10x_1")
    assert data["windows"][i] == {**before["windows"][i], "superseded_by_ruling": "7738a7b9"}
    assert data["windows"][:i] == before["windows"][:i]
    (dev,) = data["deviations"]
    assert datetime.fromisoformat(dev.pop("date"))
    assert dev == {"id": "D1", "ruling": "7738a7b9", "finding": s4.SUPERSEDE_FINDING, "change": s4.SUPERSEDE_CHANGE,
                   "driver_sha": tagged.repo.head(), **DEVIATION_FIXED}
    assert data["runs"][-1]["cmd"] == "supersede" and data["runs"][-1]["args"] == {"pair": "10x_1",
                                                                                   "ruling": "7738a7b9"}
    printed = tagged.out.getvalue() + capsys.readouterr().out
    assert "supersede: latency.10x_1 moved" in printed
    assert not any(w in printed for w in ("p50", "p95", "_ms", "lexeme", '"calls"'))
    assert tagged.run("supersede", "--pair", "10x_1", "--ruling", "7738a7b9") == 2
    assert "latency.10x_1 is not recorded" in capsys.readouterr().err
    assert len(tagged.evidence["deviations"]) == 1


def _set(**kw):
    return lambda lab, d: d["latency"]["10x_1"].update(kw)


SUPERSEDE_REFUSALS = {
    "pair": (["--pair", "10x_2"], None, "supersede_pair: only 10x_1"),
    "other_key": ([], lambda lab, d: d["latency"].__setitem__("10x_2", dict(d["latency"]["10x_1"])),
                  "must be the only key"),
    "valid": ([], _set(latency_status="valid", reason=None, valid_attempt=3), "not ('unconfirmed', 'attempts', None)"),
    "gate_budget": ([], _set(reason="gate_budget"), "not ('unconfirmed', 'attempts', None)"),
    "valid_attempt": ([], _set(valid_attempt=2), "not ('unconfirmed', 'attempts', None)"),
    "no_dump": ([], lambda lab, d: (lab.repo.path / "runs/q8/latency-10x_1.json").unlink(), "is missing"),
}


@pytest.mark.parametrize("case", sorted(SUPERSEDE_REFUSALS))
def test_supersede_refusals(tagged, capsys, case):
    argv, change, words = SUPERSEDE_REFUSALS[case]
    unconfirmed_10x_1(tagged)
    data = tagged.evidence
    if change is not None:
        change(tagged, data)
        tagged.save(data)
    saved = tagged.ctx.evidence_path.read_bytes()
    assert tagged.run("supersede", *(argv or ["--pair", "10x_1"]), "--ruling", "R1") == 2
    assert words in capsys.readouterr().err
    assert tagged.ctx.evidence_path.read_bytes() == saved
    assert not (tagged.repo.path / "runs/q8/latency-10x_1.superseded.json").exists()


def with_deviation(lab: Lab) -> None:
    data = lab.evidence
    data["deviations"] = [{"id": "D1", "ruling": "R1", "superseded": ["10x_1"], "smoke": {"a": None, "b": None}}]
    lab.save(data)


def test_smoke_records_generic_plans_and_prints_only_n(tagged, capsys):
    tagged.measured()
    with_deviation(tagged)
    tagged.dbs["raas_q8_b_1x_1"] = FakeDB()
    tagged.dbs["raas_q8_b_1x_1"].generic = 2
    capsys.readouterr()
    assert tagged.run("smoke", "--arm", "a") == 0
    assert tagged.run("smoke", "--arm", "b") == 0
    assert [json.loads(ln) for ln in capsys.readouterr().out.splitlines()] == [{"n": 90, "generic_plans": 0},
                                                                               {"n": 90, "generic_plans": 2}]
    assert tagged.evidence["deviations"][0]["smoke"] == {"a": 0, "b": 2}
    assert tagged.wlog == [(a, c) for a in ("a", "b") for c in ("open", "warmup", "stats")]
    assert [(w.arm, w.searched, w.closed) for w in tagged.workers] == [("a", 90, True), ("b", 90, True)]
    assert set(tagged.dbs) == {"raas_q8_a_1x_1", "raas_q8_b_1x_1"}
    assert [r["cmd"] for r in tagged.evidence["runs"][-2:]] == ["smoke", "smoke"]


def test_smoke_refuses_without_deviation(tagged, capsys):
    tagged.measured()
    assert tagged.run("smoke", "--arm", "a") == 2
    assert "no_deviation" in capsys.readouterr().err and not tagged.workers


def superseded_evidence(data: dict, ruling: str = "R1") -> dict:
    """A superseded 10x_1 (null p95s) plus its window, appended after the valid one, and a deviations entry."""
    sup = json.loads(json.dumps(data["latency"]["10x_1"]))
    sup.update(latency_status="unconfirmed", reason="attempts", valid_attempt=None, superseded_by_ruling=ruling)
    for a in ("A", "B"):
        sup[a]["p95_ms"] = None
    window = json.loads(json.dumps(next(w for w in data["windows"] if w["id"] == "10x_1")))
    window.update(valid=False, status="unconfirmed", superseded_by_ruling=ruling)
    data["windows"].append(window)
    data["latency_superseded"] = {"10x_1": sup}
    data["deviations"] = [{"id": "D1", "ruling": ruling, "superseded": ["10x_1"], "smoke": {"a": 0, "b": 0}}]
    return data


@pytest.mark.parametrize("change, check", [
    (None, None),
    (mutate("latency_superseded.10x_1.B.p95_ms", 101.0), "superseded"),
    (mutate("deviations", []), "superseded"),
    (mutate("deviations.0.ruling", "R2"), "superseded"),
    (lambda d: d["windows"][-1].pop("superseded_by_ruling"), "p95_windows"),
], ids=["ok", "p95", "no_deviation", "other_ruling", "window_unmarked"])
def test_verify_with_superseded_entry(fresh, capsys, change, check):
    data = superseded_evidence(fresh.evidence)
    if change is not None:
        change(data)
    fresh.save(data)
    code = fresh.run("verify")
    out = capsys.readouterr().out
    if check is None:
        assert code == 0 and "verify: ok superseded" in out, out
    else:
        assert code == 1 and f"verify: FAIL {check}:" in out, out
