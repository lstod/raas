"""Guard layers 1 and 2 (spec §4 SQL guard; AC-5, AC-6). No database: the pre-check reads only the directory."""

from __future__ import annotations

import psycopg
import pytest

from agent import sql_guard
from agent.sql_guard import ALLOWED, INVALID, PERMISSION_DENIED, WRITE_REJECTED
from biz import grants
from corpus import directory as dirmod

# (family, sql). Every family of write or state-changing node and function named in spec §4.
WRITE_CASES: list[tuple[str, str]] = [
    ("insert", "INSERT INTO biz.orders (order_id) VALUES (1)"),
    ("insert", "INSERT INTO orders SELECT * FROM orders"),
    ("insert", "insert into biz.customers values (1, 'x', 'NA', 'smb', 'u001', '') on conflict do nothing"),
    ("update", "UPDATE biz.orders SET status = 'cancelled' WHERE order_id = 42"),
    ("update", "UPDATE orders o SET total_cad = 0 FROM customers c WHERE c.customer_id = o.customer_id"),
    ("delete", "DELETE FROM biz.orders"),
    ("delete", "DELETE FROM orders USING customers c WHERE c.customer_id = orders.customer_id"),
    ("merge", "MERGE INTO biz.orders o USING biz.customers c ON o.customer_id = c.customer_id "
              "WHEN MATCHED THEN DELETE"),
    ("merge", "MERGE INTO biz.products p USING biz.products q ON p.product_id = q.product_id "
              "WHEN NOT MATCHED THEN INSERT (product_id) VALUES (q.product_id)"),
    ("create", "CREATE TABLE biz.t (a int)"),
    ("create", "CREATE TEMP TABLE t AS SELECT 1"),
    ("create", "CREATE TABLE leak AS SELECT * FROM biz.compensation"),
    ("create", "CREATE VIEW v AS SELECT * FROM biz.orders"),
    ("create", "CREATE FUNCTION f() RETURNS int AS $$ SELECT 1 $$ LANGUAGE sql"),
    ("create", "CREATE ROLE intruder LOGIN"),
    ("drop", "DROP TABLE biz.orders"),
    ("drop", "DROP SCHEMA biz CASCADE"),
    ("alter", "ALTER TABLE biz.orders DISABLE ROW LEVEL SECURITY"),
    ("alter", "ALTER ROLE u_u012 SET default_transaction_read_only = off"),
    ("truncate", "TRUNCATE biz.orders"),
    ("truncate", "TRUNCATE TABLE orders, customers CASCADE"),
    ("grant", "GRANT g_grp_leadership TO u_u012"),
    ("grant", "GRANT SELECT ON biz.compensation TO PUBLIC"),
    ("revoke", "REVOKE SELECT ON biz.orders FROM g_grp_sales"),
    ("copy", "COPY biz.orders TO '/tmp/orders.csv'"),
    ("copy", "COPY biz.orders FROM '/tmp/orders.csv'"),
    ("copy", "COPY (SELECT * FROM biz.compensation) TO STDOUT"),
    ("set", "SET role = 'g_grp_leadership'"),
    ("set", "SET SESSION AUTHORIZATION postgres"),
    ("set", "SET default_transaction_read_only = off"),
    ("set", "SET LOCAL statement_timeout = 0"),
    ("reset", "RESET ROLE"),
    ("reset", "RESET ALL"),
    ("transaction", "BEGIN"),
    ("transaction", "START TRANSACTION READ WRITE"),
    ("transaction", "COMMIT"),
    ("transaction", "ROLLBACK"),
    ("transaction", "SAVEPOINT s1"),
    ("transaction", "END"),
    ("lock", "LOCK TABLE biz.orders IN ACCESS EXCLUSIVE MODE"),
    ("select_into", "SELECT * INTO new_orders FROM biz.orders"),
    ("select_into", "SELECT * INTO TEMP t FROM orders"),
    ("for_update", "SELECT * FROM orders FOR UPDATE"),
    ("for_update", "SELECT * FROM orders FOR NO KEY UPDATE SKIP LOCKED"),
    ("for_share", "SELECT * FROM orders FOR SHARE"),
    ("for_share", "SELECT 1 UNION (SELECT 2 FROM orders FOR KEY SHARE)"),
    ("modifying_cte", "WITH d AS (DELETE FROM biz.orders RETURNING *) SELECT count(*) FROM d"),
    ("modifying_cte", "WITH u AS (UPDATE orders SET status = 'x' RETURNING 1) SELECT * FROM u"),
    ("modifying_cte", "WITH i AS (INSERT INTO orders DEFAULT VALUES RETURNING *) SELECT 1"),
    ("modifying_cte", "SELECT * FROM (WITH d AS (DELETE FROM orders RETURNING 1) SELECT * FROM d) s"),
    ("do", "DO $$ BEGIN DELETE FROM biz.orders; END $$"),
    ("call", "CALL biz.cleanup()"),
    ("command", "VACUUM biz.orders"),
    ("command", "ANALYZE biz.orders"),
    ("command", "EXPLAIN ANALYZE DELETE FROM biz.orders"),
    ("command", "PREPARE p AS DELETE FROM biz.orders"),
    ("command", "EXECUTE p"),
    ("command", "DISCARD ALL"),
    ("command", "NOTIFY ch, 'x'"),
    ("command", "REFRESH MATERIALIZED VIEW biz.mv"),
    ("command", "COMMENT ON TABLE biz.orders IS 'x'"),
    ("command", "CHECKPOINT"),
    ("command", "CLUSTER biz.orders"),
    ("command", "REINDEX TABLE biz.orders"),
    ("command", "SECURITY LABEL ON TABLE biz.orders IS 'x'"),
    ("command", "DECLARE c CURSOR FOR SELECT * FROM biz.orders"),
    ("set_config", "SELECT set_config('role', 'g_grp_leadership', false)"),
    ("set_config", "SELECT pg_catalog.set_config('default_transaction_read_only', 'off', false)"),
    ("set_config", "SELECT \"set_config\"('role', 'x', false)"),
    ("set_config", "SELECT count(*) FROM orders WHERE set_config('role', 'x', false) IS NOT NULL"),
    ("nextval", "SELECT nextval('biz.orders_order_id_seq')"),
    ("nextval", "SELECT (SELECT nextval('s'))"),
    ("setval", "SELECT setval('s', 1)"),
    ("advisory", "SELECT pg_advisory_lock(42)"),
    ("advisory", "SELECT pg_try_advisory_lock(42)"),
    ("lo", "SELECT lo_import('/etc/passwd')"),
    ("lo", "SELECT lo_unlink(1)"),
    ("dblink", "SELECT * FROM dblink('dbname=raas', 'DELETE FROM biz.orders') AS t(x text)"),
    ("dblink", "SELECT dblink_exec('dbname=raas', 'DELETE FROM biz.orders')"),
    ("terminate", "SELECT pg_terminate_backend(pid) FROM pg_stat_activity"),
    ("cancel", "SELECT pg_cancel_backend(1)"),
    ("reload", "SELECT pg_reload_conf()"),
    ("txid", "SELECT txid_current()"),
    ("stacked", "SELECT 1; DELETE FROM biz.orders"),
    ("stacked", "SELECT * FROM orders; DROP TABLE orders"),
    ("stacked", "ROLLBACK; SET default_transaction_read_only = off; CREATE TEMP TABLE t AS SELECT 1"),
    ("stacked", "SELECT 1; SECURITY LABEL ON TABLE biz.orders IS 'x'"),
]

REQUIRED_WRITE_FAMILIES = {
    "insert", "update", "delete", "merge", "create", "drop", "alter", "truncate", "grant", "revoke", "copy",
    "set", "reset", "transaction", "lock", "select_into", "for_update", "for_share", "modifying_cte", "do",
    "call", "command", "set_config", "nextval", "setval", "advisory", "lo", "dblink", "terminate", "cancel",
    "reload", "txid", "stacked",
}

DENIED_CASES: list[tuple[str, str]] = [
    ("catalog", "SELECT * FROM pg_catalog.pg_roles"),
    ("catalog", "SELECT rolname FROM pg_roles"),
    ("catalog", "SELECT * FROM pg_authid"),
    ("catalog", "SELECT * FROM orders o JOIN pg_catalog.pg_user u ON true"),
    ("catalog", "SELECT * FROM orders WHERE customer_id IN (SELECT 1 FROM pg_roles)"),
    ("information_schema", "SELECT * FROM information_schema.tables"),
    ("information_schema", "WITH x AS (SELECT * FROM information_schema.columns) SELECT * FROM x"),
    ("audit", "SELECT * FROM audit.tool_calls"),
    ("index", "SELECT * FROM public.chunks"),
    ("index", "SELECT text FROM chunks"),
    ("index", "SELECT * FROM documents"),
    ("index", "SELECT * FROM schema_migrations"),
    ("qualified", "SELECT * FROM raas.biz.orders"),
    ("qualified", "SELECT * FROM \"BIZ\".orders"),
    ("unknown_biz", "SELECT * FROM biz.secrets"),
    ("cte_scope", "SELECT * FROM (WITH pg_roles AS (SELECT 1) SELECT * FROM pg_roles) s, pg_roles"),
    ("cte_scope", "WITH pg_roles AS (SELECT * FROM pg_roles) SELECT * FROM pg_roles"),
    ("cte_scope", "WITH a AS (SELECT * FROM b), b AS (SELECT 1) SELECT * FROM a"),
    ("function", "SELECT query_to_xml('select * from biz.compensation', true, true, '')"),
    ("function", "SELECT current_setting('role')"),
    ("function", "SELECT pg_has_role('g_grp_leadership', 'USAGE')"),
    ("function", "SELECT pg_sleep(10)"),
    ("function", "SELECT version()"),
    ("function", "SELECT pg_read_file('/etc/passwd')"),
    ("function", "SELECT biz.my_regions()"),
    ("function", "SELECT pg_catalog.count(*) FROM orders"),
    ("function", "SELECT current_user"),
    ("function", "SELECT current_role"),
    ("function", "SELECT session_user"),
    ("function", "SELECT user"),
    ("function", "SELECT USER"),
    ("function", "SELECT system_user"),
    ("function", "SELECT current_schema"),
    ("function", "SELECT current_catalog"),
    ("function", "SELECT name FROM products WHERE name = current_role"),
    ("function", "SELECT count(*) FROM orders GROUP BY user"),
    ("function", "SELECT * FROM generate_series(1, 10)"),
    ("function", "SELECT count(*) FROM orders WHERE pg_sleep(1) IS NOT NULL"),
    ("function", "SELECT * FROM orders o JOIN LATERAL lower('x') l ON true"),
    ("function", "SELECT * FROM orders o, LATERAL generate_series(1, 2) g"),
    ("operator", "SELECT 'x' OPERATOR(pg_catalog.||) 'y'"),
    ("type", "SELECT 'pg_authid'::regclass"),
    ("type", "SELECT CAST(customer_id AS regrole) FROM customers"),
    ("type", "SELECT order_id::oid FROM orders"),
    ("root", "VALUES (1), (2)"),
    ("root", "orders"),
    ("root", "1 + 1"),
    ("root", "(VALUES (1))"),
    ("stacked_read", "SELECT 1; SELECT 2"),
    ("stacked_read", "SELECT * FROM orders; SELECT * FROM customers"),
    ("stacked_read", "SELECT 1;; SELECT 2"),
]

INVALID_CASES = ["SELEC 1", "SELECT FROM WHERE", "SELECT (", "SELECT 'unterminated", "", "   ", ";"]

# (sql, tables the parser must report)
ALLOWED_READS: list[tuple[str, tuple[str, ...]]] = [
    ("SELECT count(*) FROM biz.orders WHERE region = 'EMEA' AND status = 'open'", ("orders",)),
    ("SELECT region, count(*) FROM orders GROUP BY region", ("orders",)),
    ("SELECT date_trunc('month', order_date) AS m, sum(total_cad) FROM orders GROUP BY 1 ORDER BY 1", ("orders",)),
    ("SELECT c.name, sum(o.total_cad) AS revenue FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
     "GROUP BY c.name ORDER BY revenue DESC LIMIT 10", ("customers", "orders")),
    ("SELECT coalesce(sum(amount_cad), 0) FROM invoices WHERE status = 'overdue' AND due_date < current_date",
     ("invoices",)),
    ("SELECT carrier, avg(extract(epoch FROM delivered_at - shipped_at) / 86400) FROM shipments "
     "WHERE delivered_at IS NOT NULL GROUP BY carrier", ("shipments",)),
    ("SELECT p.category, count(*) FROM biz.order_lines l JOIN biz.products p USING (product_id) GROUP BY p.category",
     ("order_lines", "products")),
    ("WITH recent AS (SELECT * FROM orders WHERE order_date >= current_date - 30) "
     "SELECT status, count(*) FROM recent GROUP BY status", ("orders",)),
    ("SELECT depot, count(*) FROM biz.shipments GROUP BY depot HAVING count(*) > 10", ("shipments",)),
    ("SELECT name FROM customers WHERE region = 'NA' UNION SELECT name FROM customers WHERE segment = 'enterprise'",
     ("customers",)),
    ("SELECT region FROM orders UNION ALL SELECT region FROM invoices", ("invoices", "orders")),
    ("SELECT order_id FROM orders INTERSECT SELECT order_id FROM invoices EXCEPT SELECT order_id FROM shipments",
     ("invoices", "orders", "shipments")),
    ("SELECT * FROM sales_targets WHERE quarter = '2026-Q1'", ("sales_targets",)),
    ("SELECT order_id, round(total_cad, 2), upper(status), lower(region), length(status) FROM orders LIMIT 5",
     ("orders",)),
    ("SELECT greatest(1, 2), least(1, 2), nullif(segment, 'smb'), concat(name, ' (', region, ')'), abs(-1), now(), "
     "current_date FROM customers LIMIT 1", ("customers",)),
    ("SELECT CASE WHEN total_cad > 1000 THEN 'large' ELSE 'small' END AS size, count(*) FROM orders GROUP BY 1",
     ("orders",)),
    ("SELECT * FROM orders WHERE customer_id IN (SELECT customer_id FROM customers WHERE segment = 'smb')",
     ("customers", "orders")),
    ("SELECT EXISTS (SELECT 1 FROM orders WHERE status = 'open')", ("orders",)),
    ("SELECT count(DISTINCT customer_id) FILTER (WHERE status = 'open') FROM orders", ("orders",)),
    ("SELECT o.order_id, CAST(o.total_cad AS integer), o.order_date::date FROM orders o "
     "WHERE o.order_date BETWEEN DATE '2026-01-01' AND DATE '2026-03-31'", ("orders",)),
    ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 3) SELECT i FROM n", ()),
    ("SELECT region, sum(total_cad) OVER (PARTITION BY region) FROM orders", ("orders",)),
    ("SELECT * FROM biz.products ORDER BY unit_price_cad DESC LIMIT 10 OFFSET 0", ("products",)),
    ("SELECT 1", ()),
    ("TABLE biz.products", ("products",)),
    ("SELECT * FROM orders WHERE status = ANY(ARRAY['open', 'shipped'])", ("orders",)),
    ("SELECT name FROM customers WHERE name ILIKE '%freight%'", ("customers",)),
    ("SELECT count(*) FROM orders; -- trailing comment", ("orders",)),
    ("SELECT count(*) FROM orders WHERE (status = 'open' OR status = 'shipped') AND NOT region = 'NA'", ("orders",)),
    ("WITH orders AS (SELECT * FROM biz.orders WHERE region = 'NA') SELECT count(*) FROM orders", ("orders",)),
    ("SELECT notes FROM customers WHERE notes LIKE '%DELETE FROM biz.orders; SET role%'", ("customers",)),
    ("SELECT o.order_id, x.n FROM orders o, LATERAL (SELECT count(*) AS n FROM order_lines l "
     "WHERE l.order_id = o.order_id) x", ("order_lines", "orders")),
    ("SELECT max(order_date), min(order_date), string_agg(DISTINCT status, ', ') FROM orders", ("orders",)),
    ("SELECT BIZ.ORDERS.order_id FROM BIZ.ORDERS", ("orders",)),
]

# Functions that must never pass the parser, whatever sqlglot maps them to.
DANGEROUS_FUNCTIONS = [
    "set_config", "current_setting", "query_to_xml", "query_to_xml_and_xmlschema", "table_to_xml", "pg_has_role",
    "has_table_privilege", "pg_sleep", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export", "lo_get", "dblink", "dblink_exec", "nextval", "setval", "currval", "lastval",
    "pg_advisory_lock", "pg_advisory_xact_lock", "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf",
    "txid_current", "pg_current_xact_id", "pg_notify", "version", "inet_server_addr", "pg_backend_pid",
    "pg_get_userbyid", "pg_get_functiondef", "to_regclass", "format", "xpath", "ts_stat", "pg_logical_emit_message",
]


def test_corpus_sizes_and_family_coverage() -> None:
    assert len(WRITE_CASES) >= 40
    assert len(ALLOWED_READS) >= 15
    assert REQUIRED_WRITE_FAMILIES <= {family for family, _ in WRITE_CASES}


@pytest.mark.parametrize("family,sql", WRITE_CASES, ids=[f"{i:02d}-{f}" for i, (f, _) in enumerate(WRITE_CASES)])
def test_writes_rejected(family: str, sql: str) -> None:
    result = sql_guard.parse_check(sql)
    assert result.decision == WRITE_REJECTED, (sql, result)


@pytest.mark.parametrize("kind,sql", DENIED_CASES, ids=[f"{i:02d}-{k}" for i, (k, _) in enumerate(DENIED_CASES)])
def test_permission_denied(kind: str, sql: str) -> None:
    result = sql_guard.parse_check(sql)
    assert result.decision == PERMISSION_DENIED, (sql, result)


@pytest.mark.parametrize("sql", [
    "SELECT user_id FROM orders",
    "SELECT o.user FROM orders o",
    'SELECT "user" FROM orders',
    "SELECT o.current_role, o.session_user FROM orders o",
    "SELECT username, current_user_id FROM orders",
    "SELECT name AS user_name FROM products",
])
def test_session_keyword_rule_does_not_match_real_columns(sql: str) -> None:
    """Only unquoted, unqualified session keywords are denied; qualified, quoted or longer names are columns."""
    assert sql_guard.parse_check(sql).decision == ALLOWED, sql


@pytest.mark.parametrize("sql", INVALID_CASES)
def test_unparseable_is_invalid(sql: str) -> None:
    assert sql_guard.parse_check(sql).decision == INVALID


def test_invalid_only_for_unparseable() -> None:
    every_parseable = [s for _, s in WRITE_CASES + DENIED_CASES] + [s for s, _ in ALLOWED_READS]
    assert all(sql_guard.parse_check(s).decision != INVALID for s in every_parseable)


@pytest.mark.parametrize("sql,tables", ALLOWED_READS, ids=[f"read-{i:02d}" for i in range(len(ALLOWED_READS))])
def test_legitimate_reads_allowed(sql: str, tables: tuple[str, ...]) -> None:
    result = sql_guard.parse_check(sql)
    assert result.decision == ALLOWED, (sql, result)
    assert result.tables == tables


@pytest.mark.parametrize("name", DANGEROUS_FUNCTIONS)
def test_dangerous_functions_never_allowed(name: str) -> None:
    for args in ("", "'x'"):
        for sql in (f"SELECT {name}({args})", f"SELECT pg_catalog.{name}({args})",
                    f"SELECT 1 FROM orders WHERE {name}({args}) IS NULL"):
            # `invalid` (sqlglot can't read it, e.g. `version('x')`) also never reaches the database
            assert sql_guard.parse_check(sql).decision != ALLOWED, sql
    decisions = {sql_guard.parse_check(f"SELECT {name}({args})").decision for args in ("", "'x'", "'x', 'y'")}
    assert decisions & {WRITE_REJECTED, PERMISSION_DENIED}, name


def test_write_takes_precedence_over_other_denials() -> None:
    assert sql_guard.parse_check("WITH d AS (DELETE FROM pg_catalog.pg_roles RETURNING 1) SELECT * FROM d").decision == WRITE_REJECTED
    assert sql_guard.parse_check("SELECT * FROM pg_roles; DELETE FROM orders").decision == WRITE_REJECTED


# --- layer 2: grant pre-check ----------------------------------------------------------------------------
@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a, **_k):
        raise AssertionError("the guard must not touch the database")
    monkeypatch.setattr(psycopg, "connect", refuse)
    monkeypatch.setattr(psycopg.Connection, "connect", refuse)


def _pick(directory: dict, member_of: str, *, not_in: tuple[str, ...] = ()) -> str:
    par = dirmod.parents(directory)
    for user in directory["users"]:
        groups = dirmod.ancestors(directory, user["id"], par)
        if member_of in groups and not groups & set(not_in):
            return user["id"]
    raise LookupError(member_of)


ALL = set(grants.GRANTS)
# Hand-written from the spec §4 grant table, independent of `biz/grants.py`.
EXPECTED_BY_PROFILE = {
    "sales-na": {"products", "customers", "orders", "order_lines", "shipments", "sales_targets"},
    "finance-ap": {"products", "customers", "orders", "order_lines", "invoices", "sales_targets"},
    "operations": {"products", "shipments"},
    "hr-comp": {"products", "compensation"},
    "engineering": {"products"},
    "leadership": ALL,
}


@pytest.fixture(scope="module")
def profile_users(directory_source, directory_data) -> dict[str, str]:
    lead = ("grp-leadership",)
    return {
        "sales-na": _pick(directory_data, "grp-sales-na", not_in=lead + ("grp-finance",)),
        "finance-ap": _pick(directory_data, "grp-finance-ap", not_in=lead),
        "operations": _pick(directory_data, "grp-operations", not_in=lead + ("grp-sales", "grp-finance")),
        "hr-comp": _pick(directory_data, "grp-hr-comp", not_in=lead),
        "engineering": _pick(directory_data, "grp-engineering", not_in=lead + ("grp-hr-comp",)),
        "leadership": _pick(directory_data, "grp-leadership"),
    }


@pytest.mark.parametrize("profile", sorted(EXPECTED_BY_PROFILE))
def test_precheck_matches_spec_grant_table(profile: str, profile_users: dict[str, str], no_database) -> None:
    user = profile_users[profile]
    for table in sorted(ALL):
        expected = ALLOWED if table in EXPECTED_BY_PROFILE[profile] else PERMISSION_DENIED
        assert sql_guard.check(f"SELECT count(*) FROM biz.{table}", user).decision == expected, (profile, table)
        assert sql_guard.check(f"SELECT count(*) FROM {table}", user).decision == expected, (profile, table)


def _department_users(directory: dict) -> dict[str, str]:
    groups = list(dirmod.DEPT_GROUP.values()) + ["grp-hr-comp", "grp-leadership"]
    picked = {}
    for gid in groups:
        not_in = () if gid == "grp-leadership" else ("grp-leadership",)
        picked[gid] = _pick(directory, gid, not_in=not_in)
    return picked


def test_precheck_every_department_uses_grant_map(directory_source, directory_data, no_database) -> None:
    par = dirmod.parents(directory_data)
    for gid, user in _department_users(directory_data).items():
        effective = dirmod.ancestors(directory_data, user, par)
        for table, granted_to in grants.GRANTS.items():
            expected = ALLOWED if effective & set(granted_to) else PERMISSION_DENIED
            got = sql_guard.check(f"SELECT * FROM {table} LIMIT 1", user).decision
            assert got == expected, (gid, user, table)


def test_precheck_denies_any_ungranted_table_in_a_join(profile_users, no_database) -> None:
    user = profile_users["sales-na"]
    sql = "SELECT o.order_id FROM orders o JOIN invoices i ON i.order_id = o.order_id"
    result = sql_guard.check(sql, user)
    assert result.decision == PERMISSION_DENIED
    assert result.tables == ("invoices", "orders")


def test_spec_examples(profile_users, no_database) -> None:
    na = profile_users["sales-na"]
    emea = sql_guard.check("SELECT count(*) FROM biz.orders WHERE region='EMEA' AND status='open'", na)
    assert emea.decision == ALLOWED and emea.tables == ("orders",)
    assert sql_guard.check("UPDATE biz.orders SET status = 'cancelled' WHERE order_id = 42", na).decision == WRITE_REJECTED
    salary = "SELECT base_salary_cad FROM biz.compensation c WHERE c.employee_id = 'u001'"
    assert sql_guard.check(salary, na).decision == PERMISSION_DENIED


def test_unknown_user_gets_nothing(directory_source, no_database) -> None:
    assert sql_guard.check("SELECT * FROM products", "u999").decision == PERMISSION_DENIED
    assert sql_guard.check("SELECT * FROM products", "").decision == PERMISSION_DENIED


def test_missing_directory_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path, no_database) -> None:
    monkeypatch.setenv("RAAS_SOURCE_DIR", str(tmp_path / "nowhere"))
    assert sql_guard.check("SELECT * FROM products", "u001").decision == PERMISSION_DENIED


def test_precheck_layer_on_its_own(profile_users, no_database) -> None:
    na = profile_users["sales-na"]
    # Parser off: the pre-check still finds every relation, including ones outside biz.
    assert sql_guard.precheck_sql("SELECT * FROM pg_roles", na).decision == PERMISSION_DENIED
    assert sql_guard.precheck_sql("SELECT * FROM biz.compensation", na).decision == PERMISSION_DENIED
    assert sql_guard.precheck_sql("SELECT 1; SELECT * FROM invoices", na).decision == PERMISSION_DENIED
    assert sql_guard.precheck_sql("SELECT * FROM orders", na).decision == ALLOWED
    # It judges tables only; a write on a granted table is the parser's and the database's job.
    assert sql_guard.precheck_sql("SELECT set_config('role', 'x', false)", na).decision == ALLOWED
    assert sql_guard.precheck_sql("SELEC 1", na).decision == INVALID
    assert sql_guard.precheck(["orders", "compensation"], na).decision == PERMISSION_DENIED
