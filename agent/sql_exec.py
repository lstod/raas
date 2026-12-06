"""Layer 3 of `run_sql` (spec §4 SQL guard): run the SQL as the requesting user's own LOGIN role, inside a
read-only transaction, through the extended query protocol, with bounded reads and two timeouts. Layer 4,
row-level security, is enforced by Postgres on that connection.

`run_sql(sql, user_id, layers=...)` chains the parser, the grant pre-check and this layer; tests switch
earlier layers off to show each later one holds on its own.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

import psycopg
import sqlglot
from psycopg import sql as pgsql
from sqlglot import exp

from agent import sql_guard
from app import config
from biz import grants, roles

ALLOWED = sql_guard.ALLOWED
WRITE_REJECTED = sql_guard.WRITE_REJECTED
PERMISSION_DENIED = sql_guard.PERMISSION_DENIED
INVALID = sql_guard.INVALID

ALL_LAYERS = frozenset({"parser", "precheck", "db"})
SQLSTATE_DECISIONS = {
    "42601": INVALID,            # syntax error, including "cannot insert multiple commands"
    "25006": WRITE_REJECTED,     # read_only_sql_transaction
    "42501": PERMISSION_DENIED,  # insufficient_privilege
}
GENERIC_ERROR = "query could not be run"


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


def limits() -> tuple[int, int, float]:
    """(row_cap, statement_timeout_ms, cancel_grace_s) from `sql:` in deployment.yaml."""
    return (int(config.get("sql.row_cap", 200)), int(config.get("sql.statement_timeout_ms", 3000)),
            float(config.get("sql.cancel_grace_s", 1)))


class SqlLoginUnavailable(RuntimeError):
    """The user's database session couldn't be opened (failed login, SQLSTATE class 28, or no server): an
    operational fault, not a decision on the query."""


def _decision_for(sqlstate: str | None) -> str:
    return SQLSTATE_DECISIONS.get(sqlstate, INVALID)


def execute(sql: str, user_id: str, *, url: str | None = None, want_scope: bool = False,
            row_cap: int | None = None, timeout_ms: int | None = None, cancel_grace_s: float | None = None,
            server_timeout_ms: int | None = None) -> ExecResult:
    """Run one query as `u_<user_id>`. Never raises for query errors; raises `roles.SecretMissing` without the
    secret and `SqlLoginUnavailable` when the login itself fails."""
    cap, default_timeout, default_grace = limits()
    cap = cap if row_cap is None else row_cap
    timeout_ms = default_timeout if timeout_ms is None else timeout_ms
    grace = default_grace if cancel_grace_s is None else cancel_grace_s
    server_timeout_ms = timeout_ms if server_timeout_ms is None else server_timeout_ms
    login = roles.login_url(user_id, url or config.database_url())

    try:
        conn = psycopg.connect(login, autocommit=True, connect_timeout=5)
    except psycopg.Error:
        # psycopg reports connection failures without a SQLSTATE, so a failed login (class 28) can't be told
        # apart from an unreachable server here; neither is a decision on the query.
        raise SqlLoginUnavailable("database login failed for the requesting user") from None

    result = ExecResult(ALLOWED, "database: allowed")
    timer: threading.Timer | None = None
    try:
        conn.execute("BEGIN READ ONLY")
        conn.execute(pgsql.SQL("SET LOCAL statement_timeout = {}").format(pgsql.Literal(int(server_timeout_ms))))
        conn.execute(pgsql.SQL("SET LOCAL search_path = {}").format(pgsql.Identifier(grants.SCHEMA)))
        if want_scope:
            result.regions, result.full_access, result.operations = conn.execute(
                "SELECT biz.my_regions(), biz.full_access(), biz.has_group_role('g_grp_operations')"
            ).fetchone()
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
                            full_access=result.full_access, operations=result.operations)
    finally:
        if timer is not None:
            timer.cancel()
        try:
            if not conn.closed and conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                conn.execute("ROLLBACK")
        except psycopg.Error:
            pass
        conn.close()
    return result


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
           "tables": sorted(tables or ()), "row_count": 0, "rows_read": 0, "sqlstate": None}
    out.update(extra)
    return out


def run_sql(sql: str, user_id: str, layers: Iterable[str] = ALL_LAYERS, *, url: str | None = None) -> dict:
    """The layered SQL tool: parser, grant pre-check, then the database as the user (with RLS).

    Returns `{decision, reason, columns, rows, truncated, scope, tables, row_count, rows_read, sqlstate}`.
    `reason` is internal (it may name tables) and must never reach the model or a refusal.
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
    touches_rls = tables is None or any(t in grants.RLS_TABLES for t in tables)
    res = execute(sql, user_id, url=url, want_scope=touches_rls)
    scope = None
    if res.decision == ALLOWED and touches_rls:
        scope = scope_text(res.regions, res.full_access, res.operations, tables)
    return _result(res.decision, res.reason, tables, columns=res.columns, rows=res.rows, truncated=res.truncated,
                   scope=scope, row_count=len(res.rows), rows_read=res.rows_read, sqlstate=res.sqlstate)
