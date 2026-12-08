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

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import psycopg
import yaml

from agent import sql_exec, sql_guard
from agent.tests.test_sql_guard import ALLOWED_READS
from app import config, db
from biz import seed
from scripts import _evidence as ev
from scripts.agent_sql_10x import QUERIES, choose_users, open_orders_customer

AGENT_CASES = config.ROOT / "eval" / "agent_cases.yaml"
DEPLOYMENT = config.ROOT / "config" / "deployment.yaml"
EVIDENCE_NAME = "sql-cost-calibration"
DATABASES = {1: "raas_cost_1x", 10: "raas_biz10x"}
SEED = 7
USER_KEYS = ("sales_na", "leadership")
ROW_CAP = 200
RUNTIME_ROW_CAP = 10_000
RUNTIME_TIMEOUT_MS = 60_000
PLANNER_SETTINGS = ("seq_page_cost", "random_page_cost", "cpu_tuple_cost", "cpu_index_tuple_cost",
                    "cpu_operator_cost", "effective_cache_size", "work_mem", "default_statistics_target", "jit")
PREREG_FILES = ("scripts/sql_cost_calibration.py", "agent/tests/test_cost_calibration.py", "agent/sql_exec.py",
                "agent/sql_guard.py", "biz/seed.py", "scripts/_evidence.py", "scripts/agent_sql_10x.py",
                "agent/tests/test_sql_guard.py", "eval/agent_cases.yaml")
CORPUS_FILES = ("scripts/agent_sql_10x.py", "agent/tests/test_sql_guard.py", "eval/agent_cases.yaml")
LIMIT_COMMENT = "# planner cost units, not ms; docs/evidence/sql-cost-calibration.json"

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
PAIR_IDS = {"SHIP": ("original_ship", "rewrite_ship"), "OL": ("original_ol", "rewrite_ol")}
PAIR_TABLE = {"SHIP": "shipments", "OL": "order_lines"}
TIER_MULTIPLIER = {1: 10, 2: 3}
LEGIT_MARGIN = 3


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


# --- The selection rule, pre-registered at Gate 2 (spec §4 Calibration) ---------------------------------
ROUND_VALUES = tuple(sorted(b * 10**k for k in range(0, 16) for b in (1, 2, 5)))
CHECK_KEYS = ("legit_margin_3x", "test_original_margin", "test_rewrite_margin", "reference_refused",
              "cross_join_allowed", "cross_join_total_above_limit", "config_limit_matches")
RULE = (
    "Only 1x figures, both users. max_legitimate = largest 1x capped in the legitimate set; reference_1x = "
    "REFERENCE's 1x capped (the lower of the two users); midpoint = sqrt(max_legitimate x reference_1x). A round L "
    "in {1, 2, 5} x 10^k is feasible at tier t when L >= 3 x max_legitimate, reference_1x > L, and some test pair "
    "has, for both users, ORIGINAL capped >= m x L and REWRITE capped <= L / m (m = 10 at tier 1, 3 at tier 2). "
    "Tier 2 is used only if tier 1 is empty. limit = the feasible L of the first non-empty tier nearest midpoint "
    "in log10, an exact tie going to the smaller L; test_pair = the first pair (SHIP, then OL) satisfying that tier "
    "at limit. limit_10x = the tier-1 rule on the 10x figures, reported and never shipped. Both tiers empty: "
    "limit, tier and test_pair null, checks.ok false, config unchanged."
)


def _entry_users(fig: dict, qid: str) -> dict:
    for part in ("legitimate", "other"):
        for q in fig.get(part, []):
            if q["id"] == qid:
                return q["users"]
    raise KeyError(qid)


def _per_user(fig: dict, qid: str, key: str = "capped") -> list[float] | None:
    """The value for every calibration user, or None if any user has none (refused, or EXPLAIN failed)."""
    users = _entry_users(fig, qid)
    vals = [(users.get(u) or {}).get(key) for u in USER_KEYS]
    return None if any(v is None for v in vals) else [float(v) for v in vals]


def _max_legitimate(fig: dict) -> dict | None:
    best = None
    for q in fig["legitimate"]:
        for u in USER_KEYS:
            c = (q["users"].get(u) or {}).get("capped")
            if c is not None and (best is None or float(c) > best["capped"]):
                best = {"id": q["id"], "user": u, "capped": float(c)}
    return best


def _reference(fig: dict) -> float | None:
    vals = _per_user(fig, "reference")
    return None if vals is None else min(vals)


def _midpoint(max_legit: dict | None, reference: float | None) -> float | None:
    if max_legit is None or reference is None or max_legit["capped"] <= 0 or reference <= 0:
        return None
    return math.sqrt(max_legit["capped"] * reference)


def _pair_ok(fig: dict, pair: str, limit: float, m: int) -> bool:
    original, rewrite = (_per_user(fig, qid) for qid in PAIR_IDS[pair])
    return (original is not None and rewrite is not None and all(c >= m * limit for c in original)
            and all(c <= limit / m for c in rewrite))


def _feasible(fig: dict, m: int) -> list[int]:
    max_legit, reference = _max_legitimate(fig), _reference(fig)
    if max_legit is None or reference is None:
        return []
    return [L for L in ROUND_VALUES if L >= LEGIT_MARGIN * max_legit["capped"] and reference > L
            and any(_pair_ok(fig, p, L, m) for p in PAIRS)]


def _nearest(candidates: list[int], midpoint: float | None) -> int | None:
    """The candidate nearest `midpoint` in log10; an exact tie (within float noise) goes to the smaller."""
    if not candidates:
        return None
    if midpoint is None:
        return min(candidates)
    best, best_d = None, math.inf
    for L in sorted(candidates):
        d = abs(math.log10(L) - math.log10(midpoint))
        if d < best_d - 1e-9:
            best, best_d = L, d
    return best


def select(fig1x: dict, fig10x: dict) -> dict:
    """`{summary, checks}` from the per-query figures at 1x and 10x, exactly as the pre-registered rule says.
    `checks.config_limit_matches` is None and `checks.ok` False until `finalize`."""
    max_legit, max_legit_10x = _max_legitimate(fig1x), _max_legitimate(fig10x)
    reference_1x, reference_10x = _reference(fig1x), _reference(fig10x)
    midpoint, midpoint_10x = _midpoint(max_legit, reference_1x), _midpoint(max_legit_10x, reference_10x)
    feasible = {f"tier{t}": _feasible(fig1x, m) for t, m in TIER_MULTIPLIER.items()}
    tier = next((t for t in TIER_MULTIPLIER if feasible[f"tier{t}"]), None)
    m = TIER_MULTIPLIER.get(tier)
    limit = _nearest(feasible[f"tier{tier}"], midpoint) if tier else None
    test_pair = next((p for p in PAIRS if _pair_ok(fig1x, p, limit, m)), None) if tier else None
    feasible_10x = _feasible(fig10x, TIER_MULTIPLIER[1])
    limit_10x = _nearest(feasible_10x, midpoint_10x)
    refused_at_10x = [] if limit is None else [
        {"id": q["id"], "user": u, "capped_10x": float(c)}
        for q in fig10x["legitimate"] for u in USER_KEYS
        if (c := (q["users"].get(u) or {}).get("capped")) is not None and float(c) > limit
    ]

    pair_1x = None
    if test_pair:
        original, rewrite = (_per_user(fig1x, qid) for qid in PAIR_IDS[test_pair])
        pair_1x = {"original": dict(zip(USER_KEYS, original)), "rewrite": dict(zip(USER_KEYS, rewrite))}
    summary = {
        "max_legitimate": max_legit,
        "max_legitimate_10x": max_legit_10x,
        "reference_1x": reference_1x,
        "reference_10x": reference_10x,
        "midpoint": midpoint,
        "midpoint_10x": midpoint_10x,
        "feasible_limits": feasible,
        "feasible_limits_10x": feasible_10x,
        "tier": tier,
        "m": m,
        "limit": limit,
        "test_pair": test_pair,
        "test_pair_1x": pair_1x,
        "limit_10x": limit_10x,
        "refused_at_10x": refused_at_10x,
        "margin_below": limit / max_legit["capped"] if limit else None,
        "margin_above": min(pair_1x["original"].values()) / limit if pair_1x else None,
        "rewrite_margin": limit / max(pair_1x["rewrite"].values()) if pair_1x else None,
    }

    if limit is None:
        checks = {k: False for k in CHECK_KEYS}
        checks["config_limit_matches"] = None
    else:
        reference = _per_user(fig1x, "reference")
        cross_capped, cross_total = _per_user(fig1x, "cross_join"), _per_user(fig1x, "cross_join", "total")
        checks = {
            "legit_margin_3x": limit >= LEGIT_MARGIN * max_legit["capped"],
            "test_original_margin": all(c >= m * limit for c in pair_1x["original"].values()),
            "test_rewrite_margin": all(c <= limit / m for c in pair_1x["rewrite"].values()),
            "reference_refused": reference is not None and all(c > limit for c in reference),
            "cross_join_allowed": cross_capped is not None and all(c < limit for c in cross_capped),
            "cross_join_total_above_limit": cross_total is not None and all(t > limit for t in cross_total),
            "config_limit_matches": None,
        }
    checks["ok"] = False
    return {"summary": summary, "checks": checks}


def pre_ok(checks: dict) -> bool:
    """Every check except `config_limit_matches` holds, so the limit may be written."""
    return all(checks[k] is True for k in CHECK_KEYS if k != "config_limit_matches")


def finalize(checks: dict, config_limit_matches: bool | None) -> dict:
    checks["config_limit_matches"] = config_limit_matches
    checks["ok"] = all(checks[k] is True for k in CHECK_KEYS)
    return checks


def _fmt_limit(limit: float) -> str:
    return str(int(limit)) if float(limit).is_integer() else repr(float(limit))


def write_limit(path: Path, limit: float) -> bool:
    """Insert or replace the one `max_plan_cost` line after `cancel_grace_s` in the `sql:` block, keeping every
    other byte (comments survive); returns whether `yaml.safe_load` reads the value back."""
    lines = path.read_text().splitlines(keepends=True)
    new = f"  max_plan_cost: {_fmt_limit(limit)}   {LIMIT_COMMENT}\n"
    start = next(i for i, line in enumerate(lines) if line.rstrip("\r\n") == "sql:")
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() and not lines[i].startswith((" ", "\t", "#"))), len(lines))
    existing = next((i for i in range(start + 1, end) if re.match(r"\s+max_plan_cost:", lines[i])), None)
    if existing is not None:
        lines[existing] = new
    else:
        grace = next(i for i in range(start + 1, end) if re.match(r"\s+cancel_grace_s:", lines[i]))
        if not lines[grace].endswith("\n"):
            lines[grace] += "\n"
        lines.insert(grace + 1, new)
    path.write_text("".join(lines))
    return (yaml.safe_load(path.read_text()) or {}).get("sql", {}).get("max_plan_cost") == limit


# --- Pre-registration guard (opt-in: only the pre-registered run passes --require-prereg) ---------------
class PreregError(RuntimeError):
    pass


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True)


def _sha256(paths: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for rel in paths:
        h.update(rel.encode())
        h.update((config.ROOT / rel).read_bytes())
    return h.hexdigest()


def check_prereg(tag: str) -> dict:
    """The lightweight `tag` exists locally, equals `origin`'s, is an ancestor of HEAD, and no pre-registered file
    differs from it; returns the `preregistration` record. Runs before any database connection."""
    local = _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}")
    commit = _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")
    if local.returncode != 0 or commit.returncode != 0 or not local.stdout.strip():
        raise PreregError(f"tag {tag} does not exist locally")
    if local.stdout.strip() != commit.stdout.strip():
        raise PreregError(f"tag {tag} is not a lightweight tag")
    sha = commit.stdout.strip()
    remote = _git("ls-remote", "origin", f"refs/tags/{tag}")
    remote_sha = remote.stdout.split()[0] if remote.returncode == 0 and remote.stdout.strip() else None
    if remote_sha != sha:
        raise PreregError(f"tag {tag} on origin ({remote_sha}) differs from local ({sha})")
    if _git("merge-base", "--is-ancestor", sha, "HEAD").returncode != 0:
        raise PreregError(f"tag {tag} is not an ancestor of HEAD")
    if _git("diff", "--quiet", tag, "--", *PREREG_FILES).returncode != 0:
        raise PreregError(f"a pre-registered file differs from {tag}")
    return {"tag": tag, "commit": sha, "script_sha256": _sha256(("scripts/sql_cost_calibration.py",)),
            "corpus_sha256": _sha256(CORPUS_FILES)}


# --- The run --------------------------------------------------------------------------------------------
def prepare_databases() -> tuple[dict[int, str], dict[str, str], dict]:
    """Seed `raas_cost_1x` and `raas_biz10x` (seed 7) through `ev.fresh_database` and `biz.seed`, which analyses
    every `biz` table; returns (urls by scale, calibration users, seed stats)."""
    directory = seed.load_directory()
    src = Path(tempfile.mkdtemp(prefix="raas-cost-")) / "source"
    src.mkdir(parents=True)
    (src / "directory.json").write_text(json.dumps(directory, indent=1))
    os.environ["RAAS_SOURCE_DIR"] = str(src)
    urls, stats = {}, {}
    for scale, name in DATABASES.items():
        url = ev.fresh_database(name)
        assert url.rsplit("/", 1)[-1] == name
        s = seed.seed(url, seed=SEED, scale=scale, directory=directory)
        urls[scale] = url
        stats[f"{scale}x"] = {"database": name, "rows": s["rows"], "seconds": s["seconds"]}
    return urls, calibration_users(directory), stats


def measure_runtimes(url: str, users: dict[str, str]) -> dict:
    """ORIGINAL and REWRITE of each test pair, once per user, with no cost limit, row cap 10,000 and 60 s."""
    out: dict = {}
    for pair, (original, rewrite) in PAIRS.items():
        out[pair] = {}
        for role, sql in (("original", original), ("rewrite", rewrite)):
            out[pair][role] = {}
            for key, uid in users.items():
                t0 = time.perf_counter()
                res = sql_exec.execute(sql, uid, url=url, row_cap=RUNTIME_ROW_CAP, timeout_ms=RUNTIME_TIMEOUT_MS,
                                       server_timeout_ms=RUNTIME_TIMEOUT_MS)
                out[pair][role][key] = {"runtime_s": round(time.perf_counter() - t0, 3), "decision": res.decision,
                                        "rows": len(res.rows), "truncated": res.truncated, "sqlstate": res.sqlstate}
    return out


def server_info(url: str) -> dict:
    with db.connect(url, vector=False) as conn:
        return {"server_version": conn.execute("SHOW server_version").fetchone()[0],
                "planner_settings": {s: conn.execute(f"SHOW {s}").fetchone()[0] for s in PLANNER_SETTINGS}}


def last_analyze(url: str) -> dict[str, str | None]:
    with db.connect(url, vector=False) as conn:
        rows = dict(conn.execute(
            "SELECT relname, last_analyze FROM pg_stat_user_tables WHERE schemaname = 'biz'").fetchall())
    return {t: rows[t].isoformat() if rows.get(t) else None for t in seed.TABLE_ORDER}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--require-prereg", metavar="TAG", default=None,
                    help="refuse to run unless TAG is the pushed pre-registration of this script and its inputs")
    args = ap.parse_args(argv)

    prereg = None
    if args.require_prereg:
        try:
            prereg = check_prereg(args.require_prereg)
        except PreregError as e:
            print(f"sql_cost_calibration: pre-registration check failed: {e}", file=sys.stderr)
            return 2

    seed_lock = ev.heavy_lock(step="calibration-seed")
    with seed_lock:
        urls, users, seed_stats = prepare_databases()
    figs = {scale: figures(urls[scale], users, scale) for scale in DATABASES}

    runtime_lock = ev.heavy_lock(step="calibration-runtimes")
    try:
        runtimes, windows = ev.run_gated(lambda: measure_runtimes(urls[1], users), lock=runtime_lock)
    except ev.LoadGateExhausted as e:
        print(f"sql_cost_calibration: {e}; no figures written, rerun once the load gate reopens", file=sys.stderr)
        return 3
    first_valid = next(w for w in windows if w["valid"])
    own_allowance = {"measured_1m": first_valid["own_load_1m"], "measured_at": first_valid["started_at"],
                     "measured_in": "the 1x runtime window of this calibration run"}

    result = select(figs[1], figs[10])
    summary, checks = result["summary"], result["checks"]
    finalize(checks, write_limit(DEPLOYMENT, summary["limit"]) if pre_ok(checks) else None)

    data = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": SEED,
        "databases": {f"{s}x": name for s, name in DATABASES.items()},
        "users": users,
        "row_cap": ROW_CAP,
        "preregistration": prereg,
        "selection_rule": RULE,
        "summary": summary,
        "checks": checks,
        "figures": {f"{s}x": figs[s] for s in DATABASES},
        "excluded": build_corpus(figs[1]["customer_id"])["excluded"],
        "runtimes": {"row_cap": RUNTIME_ROW_CAP, "timeout_ms": RUNTIME_TIMEOUT_MS, "results": runtimes},
        "load_gate": ev.load_gate_block(windows, own_allowance),
        "locks": ev.locks_block(seed_lock, runtime_lock),
        **server_info(urls[1]),
        "last_analyze": {f"{s}x": last_analyze(urls[s]) for s in DATABASES},
        "seed_stats": seed_stats,
        "host": ev.host_info(),
        "notes": "Costs are planner units, not milliseconds.",
    }
    path = ev.write_evidence(EVIDENCE_NAME, data)
    print(json.dumps({"path": str(path.relative_to(config.ROOT)),
                      **{k: summary[k] for k in ("tier", "limit", "test_pair", "limit_10x", "margin_below",
                                                 "margin_above", "rewrite_margin")},
                      "ok": checks["ok"]}, indent=1))
    return 0 if checks["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
