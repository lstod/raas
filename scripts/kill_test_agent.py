"""Agent tool-call kill test (AC-12) -> docs/evidence/agent-kill.json.

    python -m scripts.kill_test_agent

In a fresh `raas_agent_kill` database (migrated, `biz` seeded from the seed-7 directory; never `raas`), runs a
SQL-only scripted case in a child process: once clean, then for each kill point (`after_started`: the
`started` row is committed and the tool has not run; `after_exec`: the tool ran and `finish_call` has not) a
child with `RAAS_KILL_AT` that exits 137, `reconcile_aborted(0)`, and a re-run of the case. The child counts
every SQL execution per call id in `public.kill_exec_counter` (admin, autocommit) before running it, so a
re-executed call would show up as 2.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from pathlib import Path

import psycopg

from agent import tools
from app import audit, config, db
from biz import seed as bizseed
from corpus import directory as dirmod
from scripts import _evidence as ev

DATABASE = "raas_agent_kill"
CASE_ID = "kill-sql-two-calls"
MESSAGE = "How many open orders and how many customers can I see?"
SCRIPT = [
    {"tool_calls": [{"name": "run_sql", "input": {"sql": "SELECT count(*) AS open_orders FROM biz.orders WHERE status = 'open'"}}]},
    {"tool_calls": [{"name": "run_sql", "input": {"sql": "SELECT region, count(*) AS customers FROM biz.customers GROUP BY region ORDER BY region"}}]},
    "You can see the open orders and customers in your region.",
]
FINAL_EVENTS = ("completed", "rejected", "error", "aborted")
COUNTER_SQL = "CREATE TABLE IF NOT EXISTS public.kill_exec_counter (call_id uuid NOT NULL, executed_at timestamptz NOT NULL DEFAULT clock_timestamp())"


def na_sales_user(directory: dict) -> str:
    """The lowest-id `grp-sales-na` member without finance or leadership (RLS-limited, run_sql allowed)."""
    par = dirmod.parents(directory)
    for u in sorted(directory["users"], key=lambda u: u["id"]):
        groups = dirmod.principals(directory, u["id"], par)
        if "grp-sales-na" in groups and not groups & {"grp-finance", "grp-leadership"}:
            return u["id"]
    raise LookupError("no NA sales user")


# --- child ------------------------------------------------------------------------------------------------
def child(user: str, url: str) -> int:
    """Run the case once, counting executions per call id; prints `{run_id, reply, tool_calls}`."""
    from agent import loop, sql_exec
    from app.provider import FakeModel

    current: dict[str, str] = {}
    begin, execute = audit.begin_call, sql_exec.run_sql

    def begin_and_remember(**kw):
        current["call_id"] = begin(**kw)
        return current["call_id"]

    def counted_run_sql(sql, user_id, *a, **kw):
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("INSERT INTO public.kill_exec_counter (call_id) VALUES (%s)", (uuid.UUID(current["call_id"]),))
        return execute(sql, user_id, *a, **kw)

    audit.begin_call = begin_and_remember
    sql_exec.run_sql = counted_run_sql
    res = loop.run_agent(user, MESSAGE, model=FakeModel("scripted", script=copy.deepcopy(SCRIPT)), url=url)
    print(json.dumps({"run_id": res.run_id, "reply": res.reply, "tool_calls": res.tool_calls}))
    return 0


# --- parent -----------------------------------------------------------------------------------------------
def run_child(user: str, url: str, log_dir: Path, source: Path, kill_at: str | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAAS_KILL")}
    env.update({"DATABASE_URL": url, "RAAS_LOG_DIR": str(log_dir), "RAAS_SOURCE_DIR": str(source),
                "ANTHROPIC_API_KEY": "", "PYTHONPATH": str(config.ROOT)})
    if kill_at:
        env["RAAS_KILL_AT"] = kill_at
    proc = subprocess.run([sys.executable, "-m", "scripts.kill_test_agent", "--child", "--user", user, "--url", url],
                          cwd=config.ROOT, env=env, capture_output=True, text=True, timeout=300)
    out = {"exit_code": proc.returncode}
    if proc.returncode == 0:
        out.update(json.loads(proc.stdout.strip().splitlines()[-1]))
    elif proc.returncode != 137:
        raise RuntimeError(f"child failed ({proc.returncode}): {proc.stderr[-2000:]}")
    return out


def audit_rows(url: str) -> list[dict]:
    with psycopg.connect(url) as conn:
        cur = conn.execute("SELECT call_id, run_id, tool, args, status FROM audit.tool_calls ORDER BY started_at")
        return [dict(zip([d.name for d in cur.description], r)) for r in cur.fetchall()]


def step_and_index(run_id: str, cid: str, max_steps: int) -> tuple[int, int]:
    for step in range(1, max_steps + 1):
        for idx in range(10):
            if audit.call_id(run_id, step, idx) == cid:
                return step, idx
    raise LookupError(f"call id {cid} is not derived from run {run_id}")


def completed_multiset(rows: list[dict], run_ids: list[str], max_steps: int) -> Counter:
    out: Counter = Counter()
    for r in rows:
        rid = str(r["run_id"])
        if rid in run_ids and r["status"] == "completed":
            step, _ = step_and_index(rid, str(r["call_id"]), max_steps)
            digest = hashlib.sha256(json.dumps(r["args"], sort_keys=True).encode()).hexdigest()
            out[(CASE_ID, step, r["tool"], digest)] += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.kill_test_agent", description=__doc__.split("\n\n")[0])
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--user", help=argparse.SUPPRESS)
    ap.add_argument("--url", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        return child(args.user, args.url)

    directory = dirmod.build_directory(int(config.get("corpus.seed", 7)))
    work = Path(tempfile.mkdtemp(prefix="raas-agent-kill-"))
    source = work / "source"
    source.mkdir()
    (source / "directory.json").write_text(json.dumps(directory, indent=1))
    log_dir = work / "logs"
    os.environ["RAAS_LOG_DIR"] = str(log_dir)  # this process's reconcile lines go to the same log as the children's
    user = na_sales_user(directory)
    max_steps = int(config.get("agent.max_steps", 6))

    url = ev.fresh_database(DATABASE)
    if db.with_database(url, "raas") == url:
        raise SystemExit("refusing to run the kill test against raas")
    bizseed.seed(url, seed=7, scale=1, directory=directory)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(COUNTER_SQL)
    checksums_before = bizseed.table_checksums(url)

    clean = run_child(user, url, log_dir, source)
    runs = {"clean": clean}
    for point in tools.KILL_POINTS:
        killed = run_child(user, url, log_dir, source, kill_at=point)
        aborted = audit.reconcile_aborted(0, url=url)
        rerun = run_child(user, url, log_dir, source)
        runs[point] = {"killed": killed, "aborted_call_ids": aborted, "rerun": rerun}
    checksums_after = bizseed.table_checksums(url)

    rows = audit_rows(url)
    killed_run_ids = {p: sorted({str(r["run_id"]) for r in rows if str(r["call_id"]) in runs[p]["aborted_call_ids"]})
                      for p in tools.KILL_POINTS}
    lines = [json.loads(line) for line in (log_dir / "tool_calls.jsonl").read_text().splitlines()]
    finals = Counter(ln["call_id"] for ln in lines if ln["event"] in FINAL_EVENTS and "attempted_status" not in ln)
    pairs = Counter((ln["call_id"], ln["event"]) for ln in lines)
    with psycopg.connect(url) as conn:
        executions = {str(c): n for c, n in conn.execute(
            "SELECT call_id, count(*) FROM public.kill_exec_counter GROUP BY call_id ORDER BY call_id").fetchall()}

    clean_set = completed_multiset(rows, [clean["run_id"]], max_steps)
    match_by_point = {
        p: completed_multiset(rows, killed_run_ids[p] + [runs[p]["rerun"]["run_id"]], max_steps) == clean_set
        for p in tools.KILL_POINTS
    }
    status_counts = dict(sorted(Counter(r["status"] for r in rows).items()))
    record = {
        "database": DATABASE,
        "case": {"id": CASE_ID, "user": user, "run_sql_calls": sum(1 for s in SCRIPT if isinstance(s, dict))},
        "kill_points": list(tools.KILL_POINTS),
        "kill_exit_codes": {p: runs[p]["killed"]["exit_code"] for p in tools.KILL_POINTS},
        "aborted_by_reconcile": {p: len(runs[p]["aborted_call_ids"]) for p in tools.KILL_POINTS},
        "started_rows": len(rows),
        "started_jsonl_lines": sum(1 for ln in lines if ln["event"] == "started"),
        "final_status_counts": status_counts,
        "calls_with_multiple_final_statuses": sum(1 for n in finals.values() if n > 1),
        "calls_without_final_status": sum(1 for r in rows if finals[str(r["call_id"])] == 0),
        "duplicate_jsonl_lines": sum(n - 1 for n in pairs.values() if n > 1),
        "executions_per_call_id": executions,
        "killed_after_exec_executed_once": all(executions.get(c) == 1 for c in runs["after_exec"]["aborted_call_ids"]),
        "killed_after_started_never_executed": all(c not in executions for c in runs["after_started"]["aborted_call_ids"]),
        "completed_ids_match_clean_run": all(match_by_point.values()),
        "completed_ids_match_by_kill_point": match_by_point,
        "biz_checksums_unchanged": checksums_before == checksums_after,
        "notes": ("duplicate_jsonl_lines counts repeated (call_id, event) pairs; executions are counted by the "
                  "child before each SQL execution; every row starts as `started`, so started_rows is the row count."),
    }
    record["ok"] = bool(
        record["calls_with_multiple_final_statuses"] == 0
        and record["calls_without_final_status"] == 0
        and record["duplicate_jsonl_lines"] == 0
        and executions and max(executions.values()) == 1
        and record["completed_ids_match_clean_run"]
        and record["biz_checksums_unchanged"]
        and set(status_counts) <= {"completed", "aborted"}
        and all(code == 137 for code in record["kill_exit_codes"].values())
        and all(n == 1 for n in record["aborted_by_reconcile"].values())
        and record["killed_after_exec_executed_once"] and record["killed_after_started_never_executed"]
        and record["started_jsonl_lines"] == record["started_rows"]
        and clean["exit_code"] == 0 and all(runs[p]["rerun"]["exit_code"] == 0 for p in tools.KILL_POINTS)
    )
    record["host"] = ev.host_info()
    path = ev.write_evidence("agent-kill", record)
    print(json.dumps({"path": str(path.relative_to(config.ROOT)), "ok": record["ok"]}))
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
