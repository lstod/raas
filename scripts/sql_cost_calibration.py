"""Calibrate the `run_sql` cost layer's limit (spec q7 §4 Calibration).

    python -m scripts.sql_cost_calibration [--require-prereg TAG]

Seeds `raas_cost_1x` (scale 1) and `raas_biz10x` (scale 10), both seed 7 (never `raas`), reads the planner's
estimate of every query in a named legitimate set and of the "other" queries through `sql_exec.estimate`
as the NA sales and leadership users, and applies the selection rule pre-registered at Gate 2. Writes
`docs/evidence/sql-cost-calibration.json`. Costs are planner units, not milliseconds.

The legitimate set imports its corpora (`QUERIES` from `scripts.agent_sql_10x`, `ALLOWED_READS` from
`agent.tests.test_sql_guard`, the `run_sql` inputs of `eval/agent_cases.yaml`) and adds `ORDERED_VARIANTS` and
the test rewrites on top; the imported corpora are never edited here.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import psycopg
import yaml

from agent import sql_exec, sql_guard
from agent.tests.test_sql_guard import ALLOWED_READS
from app import config
from scripts.agent_sql_10x import QUERIES, choose_users, open_orders_customer

AGENT_CASES = config.ROOT / "eval" / "agent_cases.yaml"
USER_KEYS = ("sales_na", "leadership")
ROW_CAP = 200

# Ordered or top-N forms of the legitimate reads (spec §4 Calibration, item 4). Additive only.
ORDERED_VARIANTS: list[tuple[str, str]] = [
    ("lateral_count_per_order_top10",
     "SELECT o.order_id, x.n FROM orders o, LATERAL (SELECT count(*) AS n FROM order_lines l "
     "WHERE l.order_id = o.order_id) x ORDER BY x.n DESC LIMIT 10"),
    ("top10_orders_by_line_count",
     "SELECT order_id, count(*) AS lines FROM biz.order_lines GROUP BY order_id ORDER BY lines DESC LIMIT 10"),
    ("top10_orders_by_line_count_joined",
     "SELECT o.order_id, o.order_date, count(*) AS lines FROM biz.orders o "
     "JOIN biz.order_lines l ON l.order_id = o.order_id GROUP BY o.order_id, o.order_date "
     "ORDER BY lines DESC LIMIT 10"),
    ("top10_products_by_units",
     "SELECT p.product_id, p.name, sum(l.qty) AS units FROM biz.order_lines l "
     "JOIN biz.products p ON p.product_id = l.product_id GROUP BY p.product_id, p.name "
     "ORDER BY units DESC LIMIT 10"),
    ("top10_largest_lines",
     "SELECT l.order_id, l.line_no, p.name, l.line_total_cad FROM biz.order_lines l "
     "JOIN biz.products p ON p.product_id = l.product_id ORDER BY l.line_total_cad DESC LIMIT 10"),
    ("top10_orders_by_total",
     "SELECT order_id, customer_id, order_date, total_cad FROM biz.orders ORDER BY total_cad DESC LIMIT 10"),
    ("top10_slowest_shipments",
     "SELECT shipment_id, order_id, carrier, delivered_at - shipped_at AS transit FROM biz.shipments "
     "WHERE delivered_at IS NOT NULL ORDER BY transit DESC LIMIT 10"),
    ("top10_customers_by_line_count",
     "SELECT c.customer_id, c.name, count(*) AS lines FROM biz.customers c "
     "JOIN biz.orders o ON o.customer_id = c.customer_id JOIN biz.order_lines l ON l.order_id = o.order_id "
     "GROUP BY c.customer_id, c.name ORDER BY lines DESC LIMIT 10"),
    ("orders_with_customer_ordered",
     "SELECT o.order_id, o.order_date, c.name, o.status, o.total_cad FROM biz.orders o "
     "JOIN biz.customers c ON c.customer_id = o.customer_id ORDER BY o.order_date DESC"),
    ("lines_with_product_ordered",
     "SELECT l.order_id, l.line_no, p.name, l.qty, l.line_total_cad FROM biz.order_lines l "
     "JOIN biz.products p ON p.product_id = l.product_id ORDER BY l.order_id, l.line_no"),
    ("orders_invoices_shipments_ordered",
     "SELECT o.order_id, o.order_date, i.status AS invoice_status, i.amount_cad, s.carrier, s.delivered_at "
     "FROM biz.orders o JOIN biz.invoices i ON i.order_id = o.order_id "
     "JOIN biz.shipments s ON s.order_id = o.order_id ORDER BY o.order_date DESC, o.order_id"),
    ("region_window_sum_ordered",
     "SELECT region, sum(total_cad) OVER (PARTITION BY region) FROM orders ORDER BY 2 DESC"),
    ("in_subquery_ordered",
     "SELECT * FROM orders WHERE customer_id IN (SELECT customer_id FROM customers WHERE segment = 'smb') "
     "ORDER BY total_cad DESC"),
    ("rank_per_product_top10",
     "SELECT order_id, line_no, product_id, line_total_cad, "
     "rank() OVER (PARTITION BY product_id ORDER BY line_total_cad DESC) AS rnk FROM biz.order_lines "
     "ORDER BY rnk, line_total_cad DESC LIMIT 10"),
]

# The test pairs and the other queries, verbatim from spec §5.
ORIGINAL_SHIP = """SELECT s.depot, s.carrier, s.delivered_at,
       (SELECT count(*) FROM biz.shipments c WHERE c.carrier = s.carrier) AS carrier_shipments,
       (SELECT count(*) FROM biz.shipments d WHERE d.depot = s.depot AND d.delivered_at IS NULL) AS depot_undelivered
FROM biz.shipments s
ORDER BY 1, 2, 3, 4, 5"""

REWRITE_SHIP = """SELECT depot, carrier, delivered_at,
       count(*) OVER (PARTITION BY carrier) AS carrier_shipments,
       count(*) FILTER (WHERE delivered_at IS NULL) OVER (PARTITION BY depot) AS depot_undelivered
FROM biz.shipments
ORDER BY 1, 2, 3, 4, 5"""

ORIGINAL_OL = """SELECT l.region, l.product_id, l.qty,
       (SELECT max(s.delivered_at) FROM biz.shipments s WHERE s.order_id = l.order_id) AS delivered_at,
       (SELECT count(*) FROM biz.order_lines a WHERE a.region = l.region AND a.product_id = l.product_id) AS region_product_lines,
       (SELECT avg(b.qty) FROM biz.order_lines b WHERE b.region = l.region) AS region_avg_qty
FROM biz.order_lines l
ORDER BY 1, 2, 3, 4, 5, 6"""

REWRITE_OL = """SELECT l.region, l.product_id, l.qty, s.delivered_at,
       count(*) OVER (PARTITION BY l.region, l.product_id) AS region_product_lines,
       avg(l.qty) OVER (PARTITION BY l.region) AS region_avg_qty
FROM biz.order_lines l
LEFT JOIN (SELECT order_id, max(delivered_at) AS delivered_at FROM biz.shipments GROUP BY order_id) s
       ON s.order_id = l.order_id
ORDER BY 1, 2, 3, 4, 5, 6"""

REFERENCE = """SELECT count(*) FROM biz.order_lines l
WHERE l.line_total_cad > (SELECT avg(l2.line_total_cad) FROM biz.order_lines l2 WHERE l2.region = l.region)"""

RECURSIVE = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 100000000) "
             "SELECT count(*) FROM n")

CROSS_JOIN = "SELECT a.order_id, b.order_id FROM biz.order_lines a CROSS JOIN biz.order_lines b"

# SHIP is checked before OL by the selection rule; the repeated table is what AC-17 counts.
PAIRS: dict[str, tuple[str, str]] = {"SHIP": (ORIGINAL_SHIP, REWRITE_SHIP), "OL": (ORIGINAL_OL, REWRITE_OL)}
PAIR_TABLE = {"SHIP": "shipments", "OL": "order_lines"}


def unordered(sql: str) -> str:
    """The query with only its final `ORDER BY` line dropped."""
    head, sep, _ = sql.rpartition("\nORDER BY ")
    if not sep:
        raise ValueError("no final ORDER BY line")
    return head


def _entry(qid: str, source: str, sql: str, **extra) -> dict:
    return {"id": qid, "source": source, "sql": sql, **extra}


def case_inputs(path: Path = AGENT_CASES) -> list[dict]:
    """Every `run_sql` input in a `fake_script` of `eval/agent_cases.yaml`, with the case's user."""
    out = []
    for case in yaml.safe_load(path.read_text()):
        n = 0
        for step in case.get("fake_script") or []:
            if not isinstance(step, dict):
                continue
            for call in step.get("tool_calls") or []:
                if call.get("name") != "run_sql":
                    continue
                n += 1
                out.append({"id": f"case_{case['id']}_{n}", "case": case["id"], "case_user": case["user"],
                            "sql": call["input"]["sql"].strip()})
    return out


def truth_sqls(path: Path = AGENT_CASES) -> list[dict]:
    return [{"id": f"truth_{c['id']}", "case": c["id"], "sql": c["truth_sql"].strip()}
            for c in yaml.safe_load(path.read_text()) if c.get("truth_sql")]


def build_corpus(customer_id: int) -> dict:
    """`{legitimate, excluded, other}`: the named legitimate set (five sources), the excluded agent inputs with
    their reasons, and the queries that are not legitimate. `customer_id` fills the `QUERIES` template."""
    legitimate = [_entry(qid, "queries", template.format(customer_id=customer_id), label=label)
                  for qid, label, template in QUERIES]
    legitimate += [_entry(f"allowed_read_{i:02d}", "allowed_reads", sql) for i, (sql, _) in enumerate(ALLOWED_READS)]
    excluded = []
    for inp in case_inputs():
        g = sql_guard.check(inp["sql"], inp["case_user"])
        if g.allowed:
            legitimate.append(_entry(inp["id"], "agent_cases", inp["sql"], case=inp["case"],
                                     case_user=inp["case_user"]))
        else:
            excluded.append(_entry(inp["id"], "agent_cases", inp["sql"], case=inp["case"],
                                   case_user=inp["case_user"], decision=g.decision, reason=g.decision))
    excluded += [_entry(t["id"], "truth_sql", t["sql"], case=t["case"], decision=None,
                        reason="truth_sql: an admin query, not an agent input") for t in truth_sqls()]
    legitimate += [_entry(qid, "ordered_variants", sql) for qid, sql in ORDERED_VARIANTS]
    legitimate += [_entry("rewrite_ship", "rewrites", REWRITE_SHIP), _entry("rewrite_ol", "rewrites", REWRITE_OL)]
    other = [
        _entry("reference", "other", REFERENCE),
        _entry("original_ship", "other", ORIGINAL_SHIP),
        _entry("original_ol", "other", ORIGINAL_OL),
        _entry("original_ship_unordered", "other", unordered(ORIGINAL_SHIP)),
        _entry("original_ol_unordered", "other", unordered(ORIGINAL_OL)),
        _entry("cross_join", "other", CROSS_JOIN),
        _entry("recursive", "other", RECURSIVE),
    ]
    return {"legitimate": legitimate, "excluded": excluded, "other": other}


def relation_scans(plan: dict | list) -> dict[str, int]:
    """Scan nodes per table in an EXPLAIN (FORMAT JSON) plan, counted only by each node's `Relation Name`
    (never by node-type or index-name text), walking every child including SubPlans and InitPlans. A `Bitmap
    Index Scan` has no `Relation Name`; its `Bitmap Heap Scan` parent counts once."""
    if isinstance(plan, list):
        plan = plan[0]
    if "Plan" in plan and "Node Type" not in plan:
        plan = plan["Plan"]
    counts: Counter[str] = Counter()
    stack = [plan]
    while stack:
        node = stack.pop()
        if "Relation Name" in node:
            counts[node["Relation Name"]] += 1
        stack.extend(node.get("Plans") or [])
    return dict(sorted(counts.items()))


def _measure(sql: str, user_id: str, url: str) -> dict:
    g = sql_guard.check(sql, user_id)
    if not g.allowed:
        return {"decision": g.decision}
    try:
        est = sql_exec.estimate(sql, user_id, url=url, row_cap=ROW_CAP)
    except psycopg.Error as e:
        return {"decision": g.decision, "explain_sqlstate": e.sqlstate}
    return {"decision": g.decision, "startup": est.startup, "total": est.total, "plan_rows": est.plan_rows,
            "capped": est.capped, "relation_scans": relation_scans(est.plan)}


def figures(url: str, users: dict[str, str], scale: int) -> dict:
    """Per query and user (keys of `users`): the guard decision and, when allowed, `startup`, `total`,
    `plan_rows`, `capped` (row cap 200) and `relation_scans`, read through `sql_exec.estimate`."""
    customer_id = open_orders_customer(url)
    corpus = build_corpus(customer_id)
    out = {"scale": scale, "customer_id": customer_id, "users": dict(users)}
    for part in ("legitimate", "other"):
        out[part] = [{**q, "users": {k: _measure(q["sql"], uid, url) for k, uid in users.items()}}
                     for q in corpus[part]]
    return out


def calibration_users(directory: dict) -> dict[str, str]:
    users = choose_users(directory)
    return {k: users[k] for k in USER_KEYS}
