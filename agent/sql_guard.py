"""SQL guard for `run_sql` (spec §4 SQL guard): layer 1, an allowlist parser on sqlglot's postgres dialect, and
layer 2, a grant pre-check against `biz/grants.py`. Neither layer touches the database.

`check(sql, user_id)` runs both; `parse_check(sql)` and `precheck_sql(sql, user_id)` run one layer each, so
`agent.sql_exec.run_sql(..., layers=...)` can switch either off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from biz import grants

ALLOWED = "allowed"
WRITE_REJECTED = "write_rejected"
PERMISSION_DENIED = "permission_denied"
INVALID = "invalid"
TOO_EXPENSIVE = "too_expensive"  # decided by the cost layer in `agent.sql_exec`, never by this module

_DIALECT = Dialect.get_or_raise("postgres")


@dataclass(frozen=True)
class GuardResult:
    decision: str
    reason: str
    tables: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return self.decision == ALLOWED


def _cls(*names: str) -> tuple[type, ...]:
    return tuple(getattr(exp, n) for n in names if hasattr(exp, n))


# Nodes that write or change session, transaction or server state, wherever they appear in a statement.
WRITE_NODES = _cls(
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable", "Grant", "Revoke",
    "Copy", "Set", "Command", "Transaction", "Commit", "Rollback", "Lock", "Into", "Comment", "Analyze",
    "Refresh", "Cache", "Uncache", "LoadData", "Pragma", "Use", "Kill", "Attach", "Detach", "Install",
    "Declare", "Execute", "Export", "NextValueFor",
)

# First keyword of a statement that marks it as state-changing even when sqlglot misparses it
# (`START TRANSACTION` comes back as a column alias, `CHECKPOINT` as a column) or can't parse it at all.
WRITE_LEADING_KEYWORDS = frozenset({
    "INSERT", "UPDATE", "DELETE", "MERGE", "CREATE", "DROP", "ALTER", "TRUNCATE", "GRANT", "REVOKE", "COPY",
    "SET", "RESET", "BEGIN", "START", "COMMIT", "END", "ROLLBACK", "ABORT", "SAVEPOINT", "RELEASE", "PREPARE",
    "LOCK", "DO", "CALL", "VACUUM", "ANALYZE", "ANALYSE", "CLUSTER", "REINDEX", "CHECKPOINT", "REFRESH",
    "COMMENT", "SECURITY", "DISCARD", "LISTEN", "UNLISTEN", "NOTIFY", "EXECUTE", "DEALLOCATE", "LOAD",
    "IMPORT", "REASSIGN", "DECLARE", "FETCH", "MOVE", "CLOSE",
})

WRITE_FUNCTIONS = frozenset({
    "set_config", "nextval", "setval", "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf",
    "pg_notify", "pg_current_xact_id", "pg_rotate_logfile", "pg_switch_wal", "pg_create_restore_point",
    "pg_promote", "pg_logical_emit_message", "pg_import_system_collations",
})
WRITE_FUNCTION_PREFIXES = (
    "pg_advisory_", "pg_try_advisory_", "lo_", "dblink", "txid_", "pg_stat_reset", "pg_file_",
    "pg_replication_", "pg_create_", "pg_drop_", "pg_copy_",
)

# The spec's function allowlist; every aggregate (`exp.AggFunc`) is allowed as well. `And`/`Or`/`Xor`,
# `Case`/`If` (CASE), `Exists`, `Array` (ARRAY[...]), `Collate` and the regex match operators are syntax that
# sqlglot models as functions.
ALLOWED_FUNCTIONS = _cls(
    "Coalesce", "Round", "TimestampTrunc", "DateTrunc", "Extract", "Lower", "Upper", "Length", "Cast",
    "CurrentTimestamp", "CurrentDate", "Abs", "Greatest", "Least", "Nullif", "Concat",
    "And", "Or", "Xor", "Case", "If", "Exists", "Array", "Collate", "RegexpLike", "RegexpILike",
)

# SQL-standard session functions written without parentheses; sqlglot parses some of them as plain columns.
SESSION_KEYWORDS = frozenset({
    "current_user", "current_role", "session_user", "user", "system_user", "current_schema", "current_catalog",
})

_T = exp.DataType.Type
ALLOWED_CAST_TYPES = frozenset(
    getattr(_T, n) for n in (
        "SMALLINT", "INT", "BIGINT", "DECIMAL", "DOUBLE", "FLOAT", "MONEY", "TEXT", "VARCHAR", "CHAR",
        "BPCHAR", "DATE", "TIME", "TIMETZ", "TIMESTAMP", "TIMESTAMPTZ", "INTERVAL", "BOOLEAN", "ARRAY",
    ) if hasattr(_T, n)
)


# --- helpers ---------------------------------------------------------------------------------------------
def _ident(node: exp.Expression | None) -> str | None:
    """Postgres identifier folding: unquoted names are lower-cased, quoted names kept as written."""
    if node is None:
        return None
    if isinstance(node, exp.Identifier):
        return node.this if node.quoted else node.this.lower()
    return str(node.name).lower() if getattr(node, "name", None) else None


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        this = node.this
        return (this.this if isinstance(this, exp.Identifier) else str(this)).lower()
    return node.sql_name().lower()


def _is_session_keyword(column: exp.Column) -> bool:
    """An unquoted, unqualified name Postgres reads as a session function (`user`, `current_role`, ...) even
    though sqlglot parses it as a column. Quoted (`"user"`) and qualified (`t.user`) names are real columns."""
    ident = column.this
    return (not column.args.get("table") and isinstance(ident, exp.Identifier) and not ident.quoted
            and ident.this.lower() in SESSION_KEYWORDS)


def _is_write_function(name: str) -> bool:
    return name in WRITE_FUNCTIONS or name.startswith(WRITE_FUNCTION_PREFIXES)


def _cte_name(cte: exp.CTE) -> str | None:
    alias = cte.args.get("alias")
    return _ident(alias.this) if isinstance(alias, exp.TableAlias) else None


def _is_cte_reference(table: exp.Table, name: str) -> bool:
    """True when an unqualified `name` at `table` resolves to a CTE in scope (Postgres scoping rules).

    A non-recursive CTE body sees only the CTEs listed before it; a `WITH RECURSIVE` body sees the whole
    list; a query body sees its own WITH list and every enclosing one.
    """
    child: exp.Expression = table
    node = table.parent
    while node is not None:
        if isinstance(node, exp.With):
            if isinstance(child, exp.CTE):
                ctes = list(node.expressions)
                idx = next(i for i, c in enumerate(ctes) if c is child)
                pool = ctes if node.args.get("recursive") else ctes[:idx]
                if name in {_cte_name(c) for c in pool}:
                    return True
        else:
            with_ = node.args.get("with_")
            if isinstance(with_, exp.With) and with_ is not child:
                if name in {_cte_name(c) for c in with_.expressions}:
                    return True
        child, node = node, node.parent
    return False


def _resolve_tables(stmt: exp.Expression) -> tuple[list[str], list[str]]:
    """(biz table names referenced, descriptions of relations outside biz or not a known table)."""
    inside: list[str] = []
    outside: list[str] = []
    for lateral in stmt.find_all(exp.Lateral):
        if not isinstance(lateral.this, exp.Subquery):
            outside.append("table function")
    for table in stmt.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            outside.append("table function")
            continue
        name = _ident(table.this)
        schema = _ident(table.args.get("db"))
        if table.args.get("catalog") is not None:
            outside.append(f"{_ident(table.args.get('catalog'))}.{schema}.{name}")
            continue
        if schema is None and _is_cte_reference(table, name):
            continue
        schema = schema or grants.SCHEMA
        if schema != grants.SCHEMA or name not in grants.TABLES:
            outside.append(f"{schema}.{name}")
        else:
            inside.append(name)
    return inside, outside


def _write_reason(stmt: exp.Expression) -> str | None:
    for node in stmt.walk():
        if isinstance(node, WRITE_NODES):
            return f"state-changing statement ({type(node).__name__})"
        if isinstance(node, exp.Func) and _is_write_function(_function_name(node)):
            return f"state-changing function ({_function_name(node)})"
    return None


def _root_ok(node: exp.Expression) -> bool:
    while isinstance(node, exp.Subquery):
        node = node.this
    if isinstance(node, exp.Select):
        return True
    if isinstance(node, exp.SetOperation):
        return _root_ok(node.this) and _root_ok(node.expression)
    return False


def _statement_leads(sql: str) -> list[str]:
    """The first keyword of each non-empty statement (comments and quoted text are skipped by the tokenizer)."""
    leads: list[str] = []
    expect_lead = True
    for tok in _DIALECT.tokenize(sql):
        if tok.token_type == TokenType.SEMICOLON:
            expect_lead = True
        elif expect_lead:
            leads.append(tok.text.upper())
            expect_lead = False
    return leads


def _parse(sql: str) -> list[exp.Expression]:
    # a comment after the last `;` comes back as a bare Semicolon node
    return [s for s in sqlglot.parse(sql, read="postgres") if s is not None and not isinstance(s, exp.Semicolon)]


def _deny(reason: str, tables: Iterable[str] = ()) -> GuardResult:
    return GuardResult(PERMISSION_DENIED, reason, tuple(sorted(set(tables))))


# --- layer 1: parser -------------------------------------------------------------------------------------
def parse_check(sql: str) -> GuardResult:
    """Allowlist parser. Writes anywhere -> write_rejected; anything else off the allowlist ->
    permission_denied; only input sqlglot can't read -> invalid."""
    if not isinstance(sql, str) or not sql.strip():
        return GuardResult(INVALID, "empty query")
    try:
        leads = _statement_leads(sql)
    except SqlglotError:
        return GuardResult(INVALID, "could not tokenize")
    lead_write = next((k for k in leads if k in WRITE_LEADING_KEYWORDS), None)
    try:
        stmts = _parse(sql)
    except (SqlglotError, RecursionError):
        if lead_write:
            return GuardResult(WRITE_REJECTED, f"state-changing statement ({lead_write})")
        return GuardResult(INVALID, "could not parse")
    if not stmts:
        return GuardResult(INVALID, "empty query")
    try:
        return _analyse(stmts, len(leads), lead_write)
    except Exception:  # noqa: BLE001  an analysis bug must fail closed, never fall through to allowed
        return _deny("guard could not analyse the query")


def _analyse(stmts: list[exp.Expression], n_leads: int, lead_write: str | None) -> GuardResult:
    if lead_write:
        return GuardResult(WRITE_REJECTED, f"state-changing statement ({lead_write})")
    for stmt in stmts:
        reason = _write_reason(stmt)
        if reason:
            return GuardResult(WRITE_REJECTED, reason)
    if max(len(stmts), n_leads) > 1:
        return _deny("more than one statement")
    stmt = stmts[0]
    if not _root_ok(stmt):
        return _deny(f"not a SELECT ({type(stmt).__name__})")
    inside, outside = _resolve_tables(stmt)
    if outside:
        return _deny("relation outside biz: " + ", ".join(sorted(set(outside))))
    for node in stmt.walk():
        if isinstance(node, exp.Column) and _is_session_keyword(node):
            return _deny(f"function not allowed ({node.name.lower()})")
        if isinstance(node, exp.Func) and not (
            isinstance(node, exp.AggFunc) or type(node) in ALLOWED_FUNCTIONS
        ):
            return _deny(f"function not allowed ({_function_name(node)})")
        if isinstance(node, exp.Operator):
            return _deny(f"operator not allowed ({node.args.get('operator')})")
        if isinstance(node, exp.ObjectIdentifier):
            return _deny(f"type not allowed ({node.name})")
        if isinstance(node, exp.DataType) and node.this not in ALLOWED_CAST_TYPES:
            return _deny(f"type not allowed ({node.this.name})")
    return GuardResult(ALLOWED, "parser: allowed", tuple(sorted(set(inside))))


# --- layer 2: grant pre-check ----------------------------------------------------------------------------
def precheck(tables: Iterable[str], user_id: str) -> GuardResult:
    """Every table must be granted to one of the user's effective groups in `biz/grants.py`."""
    tables = tuple(sorted(set(tables)))
    try:
        groups = grants.effective_groups(user_id)
    except Exception:  # noqa: BLE001  no directory, no access
        return _deny("directory unavailable", tables)
    denied = [t for t in tables if not groups & set(grants.GRANTS.get(t, ()))]
    if denied:
        return _deny("not granted: " + ", ".join(denied), tables)
    return GuardResult(ALLOWED, "precheck: allowed", tables)


def precheck_sql(sql: str, user_id: str) -> GuardResult:
    """Layer 2 on its own (parser layer off): extract every relation, deny anything not granted."""
    try:
        stmts = _parse(sql) if isinstance(sql, str) else []
    except (SqlglotError, RecursionError):
        return GuardResult(INVALID, "could not parse")
    if not stmts:
        return GuardResult(INVALID, "empty query")
    inside: list[str] = []
    for stmt in stmts:
        found, outside = _resolve_tables(stmt)
        if outside:
            return _deny("not granted: " + ", ".join(sorted(set(outside))), found)
        inside.extend(found)
    return precheck(inside, user_id)


def check(sql: str, user_id: str) -> GuardResult:
    """Both guard layers: the parser, then the grant pre-check on the tables it found."""
    parsed = parse_check(sql)
    if not parsed.allowed:
        return parsed
    return precheck(parsed.tables, user_id)
