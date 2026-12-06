"""10x SQL timing for the agent's `run_sql` (spec §4 Evidence, AC-14).

    python -m scripts.agent_sql_10x [--runs 20]

Seeds a fresh `raas_biz10x` database at `--scale 10` (never `raas`), then times the spec's 8 queries through
all four layers (parser, grant pre-check, database as the user's own role, row-level security) for an NA
sales user, a finance user and a leadership user. Writes `docs/evidence/agent-sql-10x.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from agent import sql_exec
from app import config, db
from biz import grants, seed
from corpus import directory as dirmod
from scripts import _evidence as ev

DATABASE = "raas_biz10x"
SCALE = 10

QUERIES: list[tuple[str, str, str]] = [
    ("order_count_by_region", "order count by region",
     "SELECT region, count(*) AS orders FROM biz.orders GROUP BY region ORDER BY region"),
    ("revenue_by_month", "revenue by month",
     "SELECT date_trunc('month', order_date) AS month, sum(total_cad) AS revenue_cad FROM biz.orders "
     "WHERE status <> 'cancelled' GROUP BY 1 ORDER BY 1"),
    ("top_customers_by_revenue", "top 10 customers by revenue",
     "SELECT c.customer_id, c.name, sum(o.total_cad) AS revenue_cad FROM biz.customers c "
     "JOIN biz.orders o ON o.customer_id = c.customer_id WHERE o.status <> 'cancelled' "
     "GROUP BY c.customer_id, c.name ORDER BY revenue_cad DESC LIMIT 10"),
    ("overdue_invoices", "overdue invoices total",
     "SELECT count(*) AS invoices, sum(amount_cad) AS total_cad FROM biz.invoices WHERE status = 'overdue'"),
    ("delivery_days_by_carrier", "average delivery days by carrier",
     "SELECT carrier, round(avg(extract(epoch FROM delivered_at - shipped_at) / 86400), 2) AS avg_days "
     "FROM biz.shipments WHERE delivered_at IS NOT NULL GROUP BY carrier ORDER BY carrier"),
    ("lines_per_category", "order lines per product category",
     "SELECT p.category, count(*) AS lines, sum(l.qty) AS units FROM biz.order_lines l "
     "JOIN biz.products p ON p.product_id = l.product_id GROUP BY p.category ORDER BY p.category"),
    ("open_orders_for_customer", "open orders for one customer",
     "SELECT order_id, order_date, total_cad FROM biz.orders WHERE customer_id = {customer_id} "
     "AND status = 'open' ORDER BY order_date"),
    ("shipments_per_depot", "shipments per depot",
     "SELECT depot, count(*) AS shipments FROM biz.shipments GROUP BY depot ORDER BY depot"),
]

NOTES = (
    "Each query runs through all four layers (parser, grant pre-check, a fresh connection as the user's own "
    "LOGIN role in a read-only transaction, row-level security), one warm-up then timed runs; latency is wall "
    "time of agent.sql_exec.run_sql including the per-call connection. The grant map denies some pairs, as "
    "the spec intends: invoices is granted only to grp-finance and grp-leadership, so the NA sales user gets "
    "permission_denied for overdue_invoices; shipments is not granted to grp-finance, so the finance user gets "
    "permission_denied for delivery_days_by_carrier and shipments_per_depot. Denied pairs are marked "
    "executed: false; their p50/p95 are guard-path latencies (no database call) and are excluded from the "
    "per-user executed summaries. A leadership user (full access, every table) gives an executed full-access "
    "timing for all 8 queries. The NA sales user's results are limited by row-level security to NA rows."
)


def pick_user(directory: dict, include: set[str], exclude: set[str]) -> str:
    par = dirmod.parents(directory)
    for u in sorted(directory["users"], key=lambda u: u["id"]):
        groups = dirmod.principals(directory, u["id"], par)
        if include <= groups and not (exclude & groups):
            return u["id"]
    raise LookupError(f"no user with {include} and without {exclude}")


def choose_users(directory: dict) -> dict[str, str]:
    full = {"grp-finance", "grp-leadership"}
    return {
        "sales_na": pick_user(directory, {"grp-sales-na"}, full | {"grp-operations"}),
        "finance": pick_user(directory, {"grp-finance"}, {"grp-leadership", "grp-sales", "grp-operations"}),
        "leadership": pick_user(directory, {"grp-leadership"}, set()),
    }


def open_orders_customer(url: str) -> int:
    """The lowest-id NA customer with an open order (read as admin), so the NA sales user sees its rows."""
    with db.connect(url, vector=False) as conn:
        return conn.execute(
            "SELECT min(c.customer_id) FROM biz.customers c JOIN biz.orders o ON o.customer_id = c.customer_id "
            "WHERE c.region = 'NA' AND o.status = 'open'").fetchone()[0]


def _pct(samples: list[float], q: float) -> float:
    return round(float(np.percentile(samples, q)), 2)


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=config.ROOT, capture_output=True, text=True,
                             check=True).stdout
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def time_pair(sql: str, user_id: str, url: str, runs: int) -> dict:
    sql_exec.run_sql(sql, user_id, url=url)
    samples: list[float] = []
    last: dict = {}
    for _ in range(runs):
        t0 = time.perf_counter()
        last = sql_exec.run_sql(sql, user_id, url=url)
        samples.append((time.perf_counter() - t0) * 1000)
    executed = last["decision"] == sql_exec.ALLOWED
    return {
        "decision": last["decision"],
        "executed": executed,
        "rows": last["row_count"] if executed else 0,
        "truncated": last["truncated"],
        "scope": last["scope"],
        "p50_ms": _pct(samples, 50),
        "p95_ms": _pct(samples, 95),
        "_samples": samples,
    }


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args(argv)

    directory = seed.load_directory()
    src = Path(tempfile.mkdtemp(prefix="raas-biz10x-")) / "source"
    src.mkdir(parents=True)
    (src / "directory.json").write_text(json.dumps(directory, indent=1))
    os.environ["RAAS_SOURCE_DIR"] = str(src)

    url = ev.fresh_database(DATABASE)
    assert url.rsplit("/", 1)[-1] == DATABASE
    seed_stats = seed.seed(url, seed=7, scale=SCALE, directory=directory)
    users = choose_users(directory)
    customer_id = open_orders_customer(url)

    queries = []
    per_user: dict[str, list[float]] = {k: [] for k in users}
    for qid, label, template in QUERIES:
        sql = template.format(customer_id=customer_id)
        entry = {"id": qid, "label": label, "sql": sql, "users": {}}
        for key, uid in users.items():
            res = time_pair(sql, uid, url, args.runs)
            samples = res.pop("_samples")
            if res["executed"]:
                per_user[key].extend(samples)
            entry["users"][key] = res
        queries.append(entry)

    summaries = {
        key: {
            "user_id": users[key],
            "groups": sorted(grants.effective_groups(users[key])),
            "executed_queries": sum(1 for q in queries if q["users"][key]["executed"]),
            "p50_ms": _pct(per_user[key], 50) if per_user[key] else None,
            "p95_ms": _pct(per_user[key], 95) if per_user[key] else None,
        }
        for key in users
    }
    data = {
        "database": DATABASE,
        "scale": SCALE,
        "seed": 7,
        "runs_per_pair": args.runs,
        "warmup_per_pair": 1,
        "seed_stats": {"rows": seed_stats["rows"], "seconds": seed_stats["seconds"]},
        "limits": dict(zip(("row_cap", "statement_timeout_ms", "cancel_grace_s"), sql_exec.limits())),
        "open_orders_customer_id": customer_id,
        "users": summaries,
        "queries": queries,
        "notes": NOTES,
        "host": ev.host_info(),
        "git_sha": config.git_sha(),
        "git_dirty": _git_dirty(),
        "config_hash": config.config_hash(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path = ev.write_evidence("agent-sql-10x", data)
    print(json.dumps({"path": str(path.relative_to(config.ROOT)), "users": summaries}, indent=1))
    return path


if __name__ == "__main__":
    main()
