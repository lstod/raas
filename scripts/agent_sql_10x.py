"""10x SQL timing for the agent's `run_sql` (spec §4 Evidence, AC-14; q7 spec §4 Overhead, AC-20).

    python -m scripts.agent_sql_10x [--runs 20]

Seeds a fresh `raas_biz10x` database at `--scale 10` (never `raas`), then times the spec's 8 queries through
all five layers (parser, grant pre-check, cost estimate, database as the user's own role, row-level security)
and, as the `four` arm, without the cost estimate, for an NA sales user, a finance user and a leadership user.
The arms alternate per iteration so `overhead_ms` is a paired difference. Seeding holds `runs/locks/q7-heavy`;
the timing loop runs in a load-gated window under the same lock. Writes `docs/evidence/agent-sql-10x.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
ARMS = {"four": sql_exec.ALL_LAYERS - {"cost"}, "five": sql_exec.ALL_LAYERS}
CALIBRATION = config.ROOT / "docs" / "evidence" / "sql-cost-calibration.json"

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
    "Each query runs through all five layers (parser, grant pre-check, the cost estimate, a fresh connection as "
    "the user's own LOGIN role in a read-only transaction, row-level security) as the `five` arm, and without "
    "the cost estimate as the `four` arm: one warm-up per arm, then timed runs alternating the arms with the "
    "order flipped each iteration. Latency is wall time of agent.sql_exec.run_sql including the per-call "
    "connection. overhead_ms is five minus four over executed pairs only: median_paired_diff is the median of "
    "the per-iteration differences, p50_diff the difference of the two arms' p50s. The cost estimate is planner "
    "units, not ms, and runs only on SQL the parser approved. The grant map denies some pairs, as "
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


def _arm_summary(samples: list[float]) -> dict:
    return {"p50_ms": _pct(samples, 50) if samples else None, "p95_ms": _pct(samples, 95) if samples else None}


def _overhead(samples: dict[str, list[float]], diffs: list[float]) -> dict:
    if not diffs:
        return {"median_paired_diff": None, "p50_diff": None}
    return {"median_paired_diff": _pct(diffs, 50),
            "p50_diff": round(float(np.percentile(samples["five"], 50) - np.percentile(samples["four"], 50)), 2)}


def time_pair(sql: str, user_id: str, url: str, runs: int) -> dict:
    """One warm-up per arm, then `runs` iterations running both arms, the order flipped each iteration."""
    for layers in ARMS.values():
        sql_exec.run_sql(sql, user_id, layers=layers, url=url)
    samples: dict[str, list[float]] = {arm: [] for arm in ARMS}
    diffs: list[float] = []
    last: dict = {}
    for i in range(runs):
        took = {}
        for arm in (("four", "five") if i % 2 == 0 else ("five", "four")):
            t0 = time.perf_counter()
            res = sql_exec.run_sql(sql, user_id, layers=ARMS[arm], url=url)
            took[arm] = (time.perf_counter() - t0) * 1000
            samples[arm].append(took[arm])
            if arm == "five":
                last = res
        diffs.append(took["five"] - took["four"])
    executed = last["decision"] == sql_exec.ALLOWED
    return {
        "decision": last["decision"],
        "executed": executed,
        "rows": last["row_count"] if executed else 0,
        "truncated": last["truncated"],
        "scope": last["scope"],
        **{arm: _arm_summary(samples[arm]) for arm in ARMS},
        "_samples": samples,
        "_diffs": diffs,
    }


def seed_database() -> tuple[str, dict[str, str], int, dict]:
    """A fresh `raas_biz10x` at scale 10, seed 7; returns (url, users, open-orders customer, seed stats)."""
    directory = seed.load_directory()
    src = Path(tempfile.mkdtemp(prefix="raas-biz10x-")) / "source"
    src.mkdir(parents=True)
    (src / "directory.json").write_text(json.dumps(directory, indent=1))
    os.environ["RAAS_SOURCE_DIR"] = str(src)

    url = ev.fresh_database(DATABASE)
    assert url.rsplit("/", 1)[-1] == DATABASE
    seed_stats = seed.seed(url, seed=7, scale=SCALE, directory=directory)
    return url, choose_users(directory), open_orders_customer(url), seed_stats


def time_all(url: str, users: dict[str, str], customer_id: int, runs: int) -> tuple[list[dict], dict, dict]:
    """Every query and user in both arms; returns (queries, executed samples per user and arm, paired diffs)."""
    queries = []
    per_user = {k: {arm: [] for arm in ARMS} for k in users}
    diffs: dict[str, list[float]] = {k: [] for k in users}
    for qid, label, template in QUERIES:
        sql = template.format(customer_id=customer_id)
        entry = {"id": qid, "label": label, "sql": sql, "users": {}}
        for key, uid in users.items():
            res = time_pair(sql, uid, url, runs)
            samples, pair_diffs = res.pop("_samples"), res.pop("_diffs")
            if res["executed"]:
                for arm in ARMS:
                    per_user[key][arm].extend(samples[arm])
                diffs[key].extend(pair_diffs)
            entry["users"][key] = res
        queries.append(entry)
    return queries, per_user, diffs


def own_allowance_measured() -> dict:
    """The own-allowance measurement, taken once in the calibration's runtime window and copied from its file."""
    own = json.loads(CALIBRATION.read_text())["load_gate"]["own_allowance"]
    return {"measured_1m": own["measured_1m"], "measured_at": own["measured_at"],
            "measured_in": own.get("measured_in"), "copied_from": str(CALIBRATION.relative_to(config.ROOT))}


def main(argv: list[str] | None = None) -> Path | None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args(argv)
    own_allowance = own_allowance_measured()

    seed_lock = ev.heavy_lock(step="overhead-seed")
    with seed_lock:
        url, users, customer_id, seed_stats = seed_database()

    window_lock = ev.heavy_lock(step="overhead-window")
    try:
        (queries, per_user, diffs), windows = ev.run_gated(
            lambda: time_all(url, users, customer_id, args.runs), lock=window_lock)
    except ev.LoadGateExhausted as e:
        print(f"agent_sql_10x: {e}; no figures written, rerun once the load gate reopens", file=sys.stderr)
        return None

    summaries = {
        key: {
            "user_id": users[key],
            "groups": sorted(grants.effective_groups(users[key])),
            "executed_queries": sum(1 for q in queries if q["users"][key]["executed"]),
            **{arm: _arm_summary(per_user[key][arm]) for arm in ARMS},
        }
        for key in users
    }
    all_samples = {arm: [s for key in users for s in per_user[key][arm]] for arm in ARMS}
    overhead = {
        "overall": _overhead(all_samples, [d for key in users for d in diffs[key]]),
        "per_user": {key: _overhead(per_user[key], diffs[key]) for key in users},
    }
    data = {
        "database": DATABASE,
        "scale": SCALE,
        "seed": 7,
        "runs_per_pair": args.runs,
        "warmup_per_pair": 1,
        "arms": {arm: sorted(layers) for arm, layers in ARMS.items()},
        "seed_stats": {"rows": seed_stats["rows"], "seconds": seed_stats["seconds"]},
        "limits": dict(zip(("row_cap", "statement_timeout_ms", "cancel_grace_s"), sql_exec.limits())),
        "max_plan_cost": sql_exec.max_plan_cost(),
        "open_orders_customer_id": customer_id,
        "users": summaries,
        "overhead_ms": overhead,
        "queries": queries,
        "load_gate": ev.load_gate_block(windows, own_allowance),
        "locks": ev.locks_block(seed_lock, window_lock),
        "notes": NOTES,
        "host": ev.host_info(),
        "git_sha": config.git_sha(),
        "git_dirty": config.git_dirty(),
        "config_hash": config.config_hash(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path = ev.write_evidence("agent-sql-10x", data)
    print(json.dumps({"path": str(path.relative_to(config.ROOT)), "users": summaries, "overhead_ms": overhead},
                     indent=1))
    return path


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 3)
