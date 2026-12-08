"""The database layers of `run_sql` (spec §4 SQL guard): run the SQL as the requesting user's own LOGIN role,
inside a read-only transaction, through the extended query protocol, with bounded reads and two timeouts.
Row-level security is enforced by Postgres on that connection. Before the query runs, the cost layer reads the
planner's estimate with `EXPLAIN (FORMAT JSON)` on the same connection and refuses a query whose row-capped
estimate is above `sql.max_plan_cost` (planner cost units, not milliseconds).

`run_sql(sql, user_id, layers=...)` chains the parser, the grant pre-check, the cost estimate and the database;
tests switch layers off to show each later one holds on its own.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

import psycopg
import sqlglot
from psycopg import pq
from psycopg import sql as pgsql
from sqlglot import exp

from agent import sql_guard
from app import config
from biz import grants, roles

ALLOWED = sql_guard.ALLOWED
WRITE_REJECTED = sql_guard.WRITE_REJECTED
PERMISSION_DENIED = sql_guard.PERMISSION_DENIED
INVALID = sql_guard.INVALID
TOO_EXPENSIVE = sql_guard.TOO_EXPENSIVE

ALL_LAYERS = frozenset({"parser", "precheck", "cost", "db"})
COST_LAYERS = frozenset({"parser", "cost", "db"})
SQLSTATE_DECISIONS = {
    "42601": INVALID,            # syntax error, including "cannot insert multiple commands"
    "25006": WRITE_REJECTED,     # read_only_sql_transaction
    "42501": PERMISSION_DENIED,  # insufficient_privilege
}
GENERIC_ERROR = "query could not be run"
EXPLAIN_TIMEOUT_MS = 1000


@dataclass
class ExecResult:
    decision: str
    reason: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    truncated: bool = False
    rows_read: int = 0
    sqlstate: str | None = None
    regions: list[str] | None = None
    full_access: bool | None = None
    operations: bool | None = None
    plan_cost: float | None = None
    plan_cost_capped: float | None = None
    plan_rows: float | None = None
    cost_sqlstate: str | None = None


def limits() -> tuple[int, int, float]:
    """(row_cap, statement_timeout_ms, cancel_grace_s) from `sql:` in deployment.yaml."""
    return (int(config.get("sql.row_cap", 200)), int(config.get("sql.statement_timeout_ms", 3000)),
            float(config.get("sql.cancel_grace_s", 1)))


def max_plan_cost() -> float:
    """`sql.max_plan_cost` (planner cost units), set only by `scripts.sql_cost_calibration`. Raises `ValueError`
    when it is missing, non-numeric or <= 0."""
    value = config.get("sql.max_plan_cost")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("sql.max_plan_cost must be a positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("sql.max_plan_cost must be a positive number")
    return value


class SqlLoginUnavailable(RuntimeError):
    """The user's database session couldn't be opened (failed login, SQLSTATE class 28, or no server): an
    operational fault, not a decision on the query."""


def _decision_for(sqlstate: str | None) -> str:
    return SQLSTATE_DECISIONS.get(sqlstate, INVALID)


@dataclass
class CostEstimate:
    """The planner's estimate for one query; costs are planner units, not milliseconds."""
    total: float
    startup: float
    plan_rows: float
    capped: float
    plan: dict


def explain_timeout_ms(server_timeout_ms: int) -> int:
    """The guard's EXPLAIN timeout: min(1,000 ms, the call's server timeout), or 1,000 ms when that is 0."""
    return EXPLAIN_TIMEOUT_MS if server_timeout_ms <= 0 else min(EXPLAIN_TIMEOUT_MS, int(server_timeout_ms))


def capped_cost(startup: float, total: float, plan_rows: float, row_cap: int) -> float:
    """The cost of reading at most `row_cap + 1` rows, as `execute` does: startup plus that share of the rest."""
    rows = plan_rows if plan_rows > 0 else 1
    return startup + min(1.0, (row_cap + 1) / rows) * (total - startup)


def _explain(conn: psycopg.Connection, sql: str, row_cap: int, explain_timeout_ms: int) -> CostEstimate:
    """`EXPLAIN (FORMAT JSON)` of `sql` inside the open transaction, under a savepoint that is always rolled
    back (which also restores the configured statement timeout). Never with ANALYZE; streamed, so the
    extended query protocol rejects a stacked string."""
    conn.execute("SAVEPOINT raas_cost")
    try:
        conn.execute(pgsql.SQL("SET LOCAL statement_timeout = {}").format(pgsql.Literal(int(explain_timeout_ms))))
        cur = conn.cursor()
        rows = list(cur.stream("EXPLAIN (FORMAT JSON) " + sql))
    except psycopg.Error:
        try:
            conn.execute("ROLLBACK TO SAVEPOINT raas_cost")
            conn.execute("RELEASE SAVEPOINT raas_cost")
        except psycopg.Error:
            pass
        raise
    conn.execute("ROLLBACK TO SAVEPOINT raas_cost")
    conn.execute("RELEASE SAVEPOINT raas_cost")
    doc = rows[0][0]
    if isinstance(doc, str):
        doc = json.loads(doc)
    plan = doc[0]["Plan"]
    startup, total, plan_rows = float(plan["Startup Cost"]), float(plan["Total Cost"]), float(plan["Plan Rows"])
    return CostEstimate(total=total, startup=startup, plan_rows=plan_rows,
                        capped=capped_cost(startup, total, plan_rows, row_cap), plan=plan)


def _connect_as(user_id: str, url: str | None) -> psycopg.Connection:
    login = roles.login_url(user_id, url or config.database_url())
    try:
        return psycopg.connect(login, autocommit=True, connect_timeout=5)
    except psycopg.Error:
        # psycopg reports connection failures without a SQLSTATE, so a failed login (class 28) can't be told
        # apart from an unreachable server here; neither is a decision on the query.
        raise SqlLoginUnavailable("database login failed for the requesting user") from None


def _begin_session(conn: psycopg.Connection, server_timeout_ms: int, want_scope: bool) -> tuple | None:
    """Read-only transaction, server timeout, `search_path`; returns (regions, full_access, operations) when
    `want_scope`."""
    conn.execute("BEGIN READ ONLY")
    conn.execute(pgsql.SQL("SET LOCAL statement_timeout = {}").format(pgsql.Literal(int(server_timeout_ms))))
    conn.execute(pgsql.SQL("SET LOCAL search_path = {}").format(pgsql.Identifier(grants.SCHEMA)))
    if want_scope:
        return conn.execute(
            "SELECT biz.my_regions(), biz.full_access(), biz.has_group_role('g_grp_operations')"
        ).fetchone()
    return None


def _rollback_and_close(conn: psycopg.Connection) -> None:
    try:
        if not conn.closed and conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            conn.execute("ROLLBACK")
    except psycopg.Error:
        pass
    conn.close()


def execute(sql: str, user_id: str, *, url: str | None = None, want_scope: bool = False,
            row_cap: int | None = None, timeout_ms: int | None = None, cancel_grace_s: float | None = None,
            server_timeout_ms: int | None = None, cost_limit: float | None = None) -> ExecResult:
    """Run one query as `u_<user_id>`. Never raises for query errors; raises `roles.SecretMissing` without the
    secret and `SqlLoginUnavailable` when the login itself fails.

    With `cost_limit`, the cost layer runs first on the same connection: a row-capped estimate above the limit,
    or an EXPLAIN that hits its own timeout (57014), returns `too_expensive` without sending the query; any
    other EXPLAIN error is recorded in `cost_sqlstate` and real execution decides, unless the savepoint can't be
    rolled back: then the EXPLAIN error decides, mapped like a database error, and the query is not sent."""
    cap, default_timeout, default_grace = limits()
    cap = cap if row_cap is None else row_cap
    timeout_ms = default_timeout if timeout_ms is None else timeout_ms
    grace = default_grace if cancel_grace_s is None else cancel_grace_s
    server_timeout_ms = timeout_ms if server_timeout_ms is None else server_timeout_ms
    conn = _connect_as(user_id, url)

    result = ExecResult(ALLOWED, "database: allowed")
    timer: threading.Timer | None = None
    try:
        scope = _begin_session(conn, server_timeout_ms, want_scope)
        if scope is not None:
            result.regions, result.full_access, result.operations = scope
        if cost_limit is not None:
            try:
                est = _explain(conn, sql, cap, explain_timeout_ms(server_timeout_ms))
            except psycopg.Error as e:
                result.cost_sqlstate = e.sqlstate
                if e.sqlstate == "57014":
                    result.decision, result.reason = TOO_EXPENSIVE, "cost: EXPLAIN timed out"
                    return result
                if conn.info.transaction_status != pq.TransactionStatus.INTRANS:
                    raise  # the savepoint wasn't rolled back, so the query can't run: decide on EXPLAIN's error
            else:
                result.plan_cost, result.plan_cost_capped, result.plan_rows = est.total, est.capped, est.plan_rows
                if est.capped > cost_limit:
                    result.decision = TOO_EXPENSIVE
                    result.reason = f"cost: estimate {est.capped:.2f} > limit {cost_limit:g}"
                    return result
        timer = threading.Timer(timeout_ms / 1000 + grace, conn.cancel_safe)
        timer.daemon = True
        timer.start()
        cur = conn.cursor()
        stream = cur.stream(sql)
        try:
            for row in stream:
                if result.rows_read == 0 and cur.description:
                    result.columns = [d.name for d in cur.description]
                result.rows_read += 1
                if result.rows_read > cap:
                    result.truncated = True
                    break
                result.rows.append(list(row))
        finally:
            stream.close()  # cancels a still-running query and drains what was already received
        if not result.columns and cur.description:
            result.columns = [d.name for d in cur.description]
    except psycopg.Error as e:
        result = ExecResult(_decision_for(e.sqlstate), GENERIC_ERROR, sqlstate=e.sqlstate,
                            rows_read=result.rows_read, regions=result.regions,
                            full_access=result.full_access, operations=result.operations,
                            plan_cost=result.plan_cost, plan_cost_capped=result.plan_cost_capped,
                            plan_rows=result.plan_rows, cost_sqlstate=result.cost_sqlstate)
    finally:
        if timer is not None:
            timer.cancel()
        _rollback_and_close(conn)
    return result


def estimate(sql: str, user_id: str, *, url: str | None = None, row_cap: int | None = None) -> CostEstimate:
    """The plan the cost layer reads, on the user's own connection with the same session setup as `execute`
    (read-only, server timeout, `search_path`, scope query, RLS). Raises `psycopg.Error` if EXPLAIN fails."""
    cap, server_timeout_ms, _ = limits()
    cap = cap if row_cap is None else row_cap
    g = sql_guard.parse_check(sql)
    tables = set(g.tables) if g.allowed else _tables_in(sql)
    conn = _connect_as(user_id, url)
    try:
        _begin_session(conn, server_timeout_ms, _touches_rls(tables))
        return _explain(conn, sql, cap, explain_timeout_ms(server_timeout_ms))
    finally:
        _rollback_and_close(conn)


def _tables_in(sql: str) -> set[str] | None:
    """Best-effort `biz` table names when no guard layer ran; None when the SQL can't be read."""
    try:
        stmts = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except Exception:  # noqa: BLE001
        return None
    found: set[str] = set()
    for stmt in stmts:
        for table in stmt.find_all(exp.Table):
            schema = (table.db or grants.SCHEMA).lower()
            if schema == grants.SCHEMA:
                found.add(table.name.lower())
    return found


def _touches_rls(tables: set[str] | None) -> bool:
    return tables is None or any(t in grants.RLS_TABLES for t in tables)


def scope_text(regions: list[str] | None, full_access: bool | None, operations: bool | None,
               tables: Iterable[str] | None) -> str | None:
    """`"rows limited to regions: NA"` when a touched RLS table is filtered for this user, else None."""
    rls = grants.RLS_TABLES if tables is None else [t for t in tables if t in grants.RLS_TABLES]
    limited = [t for t in rls if not (full_access or (t == "shipments" and operations))]
    if not limited:
        return None
    if not regions:
        return "no regional rows visible"
    return "rows limited to regions: " + ", ".join(regions)


def _result(decision: str, reason: str, tables: Iterable[str] | None = (), **extra: Any) -> dict:
    out = {"decision": decision, "reason": reason, "columns": [], "rows": [], "truncated": False, "scope": None,
           "tables": sorted(tables or ()), "row_count": 0, "rows_read": 0, "sqlstate": None, "cost": None}
    out.update(extra)
    return out


def run_sql(sql: str, user_id: str, layers: Iterable[str] = ALL_LAYERS, *, url: str | None = None) -> dict:
    """The layered SQL tool: parser, grant pre-check, cost estimate, then the database as the user (with RLS).

    Returns `{decision, reason, columns, rows, truncated, scope, tables, row_count, rows_read, sqlstate, cost}`.
    `cost` is None unless the cost layer ran (it runs only on SQL the parser approved, with `"cost"` and `"db"`
    in `layers`), else `{total, capped, plan_rows, limit, sqlstate}`. `reason` and `cost` are internal (they may
    name tables or reflect planner statistics) and must never reach the model or a refusal.
    """
    layers = frozenset(layers)
    if not layers <= ALL_LAYERS:
        raise ValueError(f"unknown layers: {sorted(layers - ALL_LAYERS)}")
    tables: set[str] | None = None
    if "parser" in layers:
        g = sql_guard.parse_check(sql)
        if not g.allowed:
            return _result(g.decision, g.reason, g.tables)
        tables = set(g.tables)
    if "precheck" in layers:
        g = sql_guard.precheck(tables, user_id) if tables is not None else sql_guard.precheck_sql(sql, user_id)
        if not g.allowed:
            return _result(g.decision, g.reason, g.tables)
        tables = set(g.tables)
    if "db" not in layers:
        return _result(ALLOWED, "database layer off", tables)
    if tables is None:
        tables = _tables_in(sql)
    touches_rls = _touches_rls(tables)
    cost_limit = max_plan_cost() if COST_LAYERS <= layers else None
    res = execute(sql, user_id, url=url, want_scope=touches_rls, cost_limit=cost_limit)
    scope = None
    if res.decision == ALLOWED and touches_rls:
        scope = scope_text(res.regions, res.full_access, res.operations, tables)
    cost = None if cost_limit is None else {"total": res.plan_cost, "capped": res.plan_cost_capped,
                                            "plan_rows": res.plan_rows, "limit": cost_limit,
                                            "sqlstate": res.cost_sqlstate}
    return _result(res.decision, res.reason, tables, columns=res.columns, rows=res.rows, truncated=res.truncated,
                   scope=scope, row_count=len(res.rows), rows_read=res.rows_read, sqlstate=res.sqlstate, cost=cost)
