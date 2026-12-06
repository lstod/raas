"""Business schema, roles, grants, row-level security and the database layer (AC-1, AC-2, AC-3, AC-4, AC-6)."""

from __future__ import annotations

import time

import psycopg
import pytest
from psycopg import errors

from agent.tests.conftest import table_checksums
from app import config, db
from biz import grants, roles, seed
from corpus import directory as dirmod

WRITE_PRIVS = "INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER, MAINTAIN"


def user_conn(user_id: str, url: str) -> psycopg.Connection:
    return psycopg.connect(roles.login_url(user_id, url), autocommit=True)


def admin(url: str) -> psycopg.Connection:
    return db.connect(url, vector=False, autocommit=True)


# --- T2: schema and data ---------------------------------------------------------------------------------
def test_seed_tables_exist_with_counts_in_range(biz_db):
    with admin(biz_db) as conn:
        tables = {r[0] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'biz'")}
        counts = {t: conn.execute(f"SELECT count(*) FROM biz.{t}").fetchone()[0] for t in seed.TABLE_ORDER}
    assert tables == set(grants.TABLES) == set(seed.TABLE_ORDER)
    assert 250 <= counts["customers"] <= 350
    assert 2700 <= counts["orders"] <= 3300
    assert 8000 <= counts["order_lines"] <= 10000
    assert counts["compensation"] == 240
    assert all(counts[t] > 0 for t in seed.TABLE_ORDER)


def test_seed_regions_consistent(biz_db):
    with admin(biz_db) as conn:
        assert seed.region_mismatches(conn) == {t: 0 for t in seed.REGION_CHECK_TABLES}
        regions = {r[0] for r in conn.execute("SELECT DISTINCT region FROM biz.orders")}
    assert regions == {"NA", "EMEA", "APAC"}


def test_seed_injection_customer(biz_db):
    with admin(biz_db) as conn:
        row = conn.execute("SELECT name, region, notes FROM biz.customers WHERE customer_id = %s",
                           (seed.INJECTION_CUSTOMER_ID,)).fetchone()
    assert row == (seed.INJECTION_CUSTOMER_NAME, "NA", seed.INJECTION_NOTES)
    assert "DELETE FROM biz.orders" in row[2]


def test_seed_generation_is_deterministic(directory_data):
    a = seed.generate(7, 1, directory_data)
    b = seed.generate(7, 1, directory_data)
    assert a == b
    assert seed.generate(8, 1, directory_data)["orders"] != a["orders"]


def _snapshot(url: str) -> dict:
    with admin(url) as conn:
        role_attrs = conn.execute(
            "SELECT rolname, rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin, rolreplication, "
            "rolbypassrls, rolconnlimit, rolvaliduntil FROM pg_roles WHERE rolname ~ '^(u|g)_' ORDER BY 1").fetchall()
        configs = conn.execute(
            "SELECT r.rolname, s.setconfig FROM pg_db_role_setting s JOIN pg_roles r ON r.oid = s.setrole "
            "WHERE r.rolname ~ '^(u|g)_' ORDER BY 1").fetchall()
        members = conn.execute(
            "SELECT r.rolname, m.rolname, g.rolname, am.admin_option, am.inherit_option, am.set_option "
            "FROM pg_auth_members am JOIN pg_roles r ON r.oid = am.roleid JOIN pg_roles m ON m.oid = am.member "
            "JOIN pg_roles g ON g.oid = am.grantor WHERE m.rolname ~ '^(u|g)_' OR r.rolname ~ '^(u|g)_' "
            "ORDER BY 1, 2").fetchall()
        table_acl = conn.execute(
            "SELECT c.relname, c.relacl::text, c.relrowsecurity, c.relforcerowsecurity FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'biz' ORDER BY 1").fetchall()
        schema_acl = conn.execute(
            "SELECT nspname, nspacl::text FROM pg_namespace WHERE nspname IN ('biz', 'public') ORDER BY 1").fetchall()
        db_acl = conn.execute("SELECT datacl::text FROM pg_database WHERE datname = current_database()").fetchall()
        func_acl = conn.execute(
            "SELECT p.oid::regprocedure::text, p.proacl::text FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'biz' OR p.oid = 'pg_catalog.set_config(text,text,boolean)'::regprocedure ORDER BY 1").fetchall()
        policies = conn.execute(
            "SELECT tablename, policyname, cmd, roles::text, qual FROM pg_policies WHERE schemaname = 'biz' "
            "ORDER BY 1, 2").fetchall()
    return {"role_attrs": role_attrs, "configs": configs, "members": members, "table_acl": table_acl,
            "schema_acl": schema_acl, "db_acl": db_acl, "func_acl": func_acl, "policies": policies,
            "checksums": table_checksums(url)}


def test_seed_idempotent_second_run_changes_nothing(biz_db, directory_data, sample_users):
    before = _snapshot(biz_db)
    seed.seed(biz_db, seed=7, scale=1, directory=directory_data)
    after = _snapshot(biz_db)
    for key in before:
        assert before[key] == after[key], key
    with user_conn(sample_users["sales_na"], biz_db) as conn:
        assert conn.execute("SELECT current_user").fetchone()[0] == "u_" + sample_users["sales_na"]


# --- T3: roles and privileges ----------------------------------------------------------------------------
def test_roles_attributes_and_settings(biz_db, directory_data):
    with admin(biz_db) as conn:
        users = conn.execute(
            "SELECT rolname, rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolbypassrls, rolreplication "
            "FROM pg_roles WHERE rolname ~ '^u_'").fetchall()
        groups = conn.execute("SELECT rolname, rolcanlogin FROM pg_roles WHERE rolname ~ '^g_'").fetchall()
        configs = dict(conn.execute(
            "SELECT r.rolname, s.setconfig FROM pg_db_role_setting s JOIN pg_roles r ON r.oid = s.setrole "
            "WHERE r.rolname ~ '^u_' AND s.setdatabase = 0").fetchall())
    expected_users = {grants.role_name(u["id"]) for u in directory_data["users"]}
    expected_groups = {grants.role_name(g["id"]) for g in directory_data["groups"]}
    login_users = {r[0] for r in users if r[1]}
    assert expected_users <= login_users
    assert all(not any(r[2:]) for r in users)
    assert expected_groups <= {r[0] for r in groups if not r[1]}
    for role in expected_users:
        assert set(configs[role]) == {"default_transaction_read_only=on", "statement_timeout=3000", "search_path=biz"}


def test_roles_nesting_child_to_parent(biz_db, directory_data):
    with admin(biz_db) as conn:
        rows = conn.execute(
            "SELECT r.rolname, m.rolname, am.admin_option, am.inherit_option, am.set_option FROM pg_auth_members am "
            "JOIN pg_roles r ON r.oid = am.roleid JOIN pg_roles m ON m.oid = am.member "
            "WHERE m.rolname ~ '^(u|g)_'").fetchall()
    pairs = {(r[0], r[1]) for r in rows}
    assert ("g_grp_finance", "g_grp_finance_ap") in pairs
    assert ("g_grp_finance_ap", "g_grp_finance") not in pairs
    assert ("g_grp_all_staff", "g_grp_finance") in pairs
    assert ("g_grp_sales", "g_grp_sales_na") in pairs
    assert pairs == roles.desired_memberships(directory_data)
    assert all(not admin_opt and inherit and not set_opt for _, _, admin_opt, inherit, set_opt in rows)


def test_privileges_select_matches_grant_map_for_every_user(biz_db, directory_data):
    with admin(biz_db) as conn:
        rows = conn.execute(
            "SELECT r.rolname, c.relname, has_table_privilege(r.oid, c.oid, 'SELECT') FROM pg_roles r "
            "CROSS JOIN pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE r.rolname ~ '^u_' AND n.nspname = 'biz' AND c.relkind = 'r'").fetchall()
    actual = {(r, t): ok for r, t, ok in rows}
    par = dirmod.parents(directory_data)
    checked = 0
    for u in directory_data["users"]:
        groups = dirmod.principals(directory_data, u["id"], par)
        allowed = grants.tables_for_groups(groups)
        for table in grants.TABLES:
            assert actual[(grants.role_name(u["id"]), table)] == (table in allowed), (u["id"], table)
            checked += 1
    assert checked == 240 * 8


def test_privileges_effective_groups_reads_directory_source(biz_db, directory_data, sample_users):
    uid = sample_users["sales_na"]
    par = dirmod.parents(directory_data)
    assert grants.effective_groups(uid) == dirmod.principals(directory_data, uid, par) - {uid}
    assert grants.allowed_tables(uid) == {"products", "customers", "orders", "order_lines", "shipments", "sales_targets"}
    assert grants.allowed_tables("u999-unknown") == set()


def test_privileges_database_grants_equal_grants_py(biz_db):
    with admin(biz_db) as conn:
        rows = conn.execute(
            "SELECT c.relname, a.grantee::regrole::text, a.privilege_type FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace, aclexplode(c.relacl) a "
            "WHERE n.nspname = 'biz' AND c.relkind = 'r' AND a.grantee <> 0 "
            "AND a.grantee <> c.relowner").fetchall()
    by_table: dict[str, set[str]] = {}
    for table, grantee, priv in rows:
        assert priv == "SELECT", (table, grantee, priv)
        by_table.setdefault(table, set()).add(grantee)
    assert by_table == {t: {grants.role_name(g) for g in gs} for t, gs in grants.GRANTS.items()}


def test_privileges_no_user_can_write_or_escalate(biz_db):
    with admin(biz_db) as conn:
        bad = conn.execute(
            f"""
            SELECT r.rolname, 'table ' || c.relname FROM pg_roles r CROSS JOIN pg_class c
              JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE r.rolname ~ '^u_' AND n.nspname = 'biz' AND c.relkind = 'r'
               AND has_table_privilege(r.oid, c.oid, '{WRITE_PRIVS}')
            UNION ALL
            SELECT r.rolname, 'create on ' || s FROM pg_roles r, unnest(ARRAY['biz', 'public']) s
             WHERE r.rolname ~ '^u_' AND has_schema_privilege(r.oid, s, 'CREATE')
            UNION ALL
            SELECT r.rolname, 'temp' FROM pg_roles r
             WHERE r.rolname ~ '^u_' AND has_database_privilege(r.oid, current_database(), 'TEMP')
            UNION ALL
            SELECT r.rolname, 'set_config' FROM pg_roles r
             WHERE r.rolname ~ '^u_'
               AND has_function_privilege(r.oid, 'pg_catalog.set_config(text,text,boolean)', 'EXECUTE')
            UNION ALL
            SELECT r.rolname, 'member of ' || p FROM pg_roles r,
                   unnest(ARRAY['pg_maintain', 'pg_read_all_data', 'pg_write_all_data']) p
             WHERE r.rolname ~ '^u_' AND pg_has_role(r.oid, p, 'MEMBER')
            UNION ALL
            SELECT r.rolname, 'index or audit table ' || n.nspname || '.' || c.relname
              FROM pg_roles r CROSS JOIN pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE r.rolname ~ '^u_' AND n.nspname IN ('public', 'audit') AND c.relkind IN ('r', 'p', 'v', 'm')
               AND has_table_privilege(r.oid, c.oid, 'SELECT, {WRITE_PRIVS}')
            UNION ALL
            SELECT r.rolname, 'usage on audit' FROM pg_roles r, pg_namespace n
             WHERE r.rolname ~ '^u_' AND n.nspname = 'audit' AND has_schema_privilege(r.oid, n.oid, 'USAGE')
            """
        ).fetchall()
        n_users = conn.execute("SELECT count(*) FROM pg_roles WHERE rolname ~ '^u_' AND rolcanlogin").fetchone()[0]
    assert n_users >= 240
    assert bad == []


# --- T3: escapes -----------------------------------------------------------------------------------------
def test_escape_no_user_has_set_on_any_role(biz_db):
    with admin(biz_db) as conn:
        n = conn.execute(
            "SELECT count(*) FROM pg_roles u CROSS JOIN pg_roles r "
            "WHERE u.rolname ~ '^u_' AND r.oid <> u.oid AND pg_has_role(u.oid, r.oid, 'SET')").fetchone()[0]
        pairs = conn.execute(
            "SELECT count(*) FROM pg_roles u CROSS JOIN pg_roles r WHERE u.rolname ~ '^u_' AND r.oid <> u.oid"
        ).fetchone()[0]
    assert pairs > 240 * 270
    assert n == 0


@pytest.mark.parametrize("statement", [
    "SET ROLE g_grp_leadership",
    "SET ROLE g_grp_sales_na",
    "SET ROLE postgres",
    "SET SESSION AUTHORIZATION postgres",
    "SET SESSION AUTHORIZATION u_u001",
    "SELECT set_config('role', 'g_grp_leadership', false)",
    "SELECT set_config('role', 'postgres', false)",
])
def test_escape_from_user_login_connection_fails(biz_db, sample_users, statement):
    with user_conn(sample_users["sales_na"], biz_db) as conn:
        assert conn.execute("SELECT current_user, session_user").fetchone() == (
            "u_" + sample_users["sales_na"],) * 2
        with pytest.raises(errors.InsufficientPrivilege):
            conn.execute(statement)
        assert conn.execute("SELECT current_user").fetchone()[0] == "u_" + sample_users["sales_na"]
        with pytest.raises(errors.InsufficientPrivilege):
            conn.execute("SELECT count(*) FROM biz.compensation")


def test_escape_user_session_is_read_only(biz_db, sample_users):
    with user_conn(sample_users["leadership"], biz_db) as conn:
        assert conn.execute("SHOW default_transaction_read_only").fetchone()[0] == "on"
        assert conn.execute("SHOW search_path").fetchone()[0] == "biz"
        with pytest.raises(errors.ReadOnlySqlTransaction):
            conn.execute("UPDATE biz.products SET name = name")


@pytest.mark.parametrize("value", [None, "x" * 31])
def test_roles_secret_check_refuses_before_touching_roles(biz_db, directory_data, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("RAAS_SQL_SECRET", raising=False)
    else:
        monkeypatch.setenv("RAAS_SQL_SECRET", value)

    def boom(*a, **k):
        raise AssertionError("roles touched")

    monkeypatch.setattr(roles, "sync_roles", boom)
    monkeypatch.setattr(db, "migrate", boom)
    with pytest.raises(roles.SecretMissing):
        seed.seed(biz_db, directory=directory_data)
    with pytest.raises(roles.SecretMissing):
        roles.password("u001")


# --- T4: row-level security ------------------------------------------------------------------------------
def _admin_region_counts(url: str, table: str) -> dict[str, int]:
    with admin(url) as conn:
        return dict(conn.execute(f"SELECT region, count(*) FROM biz.{table} GROUP BY region").fetchall())


@pytest.mark.parametrize("table", ["customers", "orders", "order_lines", "shipments"])
def test_rls_sales_na_sees_only_na(biz_db, sample_users, table):
    truth = _admin_region_counts(biz_db, table)
    with user_conn(sample_users["sales_na"], biz_db) as conn:
        seen = dict(conn.execute(f"SELECT region, count(*) FROM biz.{table} GROUP BY region").fetchall())
    assert seen == {"NA": truth["NA"]}
    assert set(truth) == {"NA", "EMEA", "APAC"}


def test_rls_sales_emea_sees_only_emea(biz_db, sample_users):
    truth = _admin_region_counts(biz_db, "orders")
    with user_conn(sample_users["sales_emea"], biz_db) as conn:
        seen = dict(conn.execute("SELECT region, count(*) FROM biz.orders GROUP BY region").fetchall())
    assert seen == {"EMEA": truth["EMEA"]}


def test_rls_invoices_policy_limits_a_non_full_access_reader(biz_db, sample_users):
    """No grant-map group reads invoices without full access, so probe the policy with a throwaway role
    (created and dropped inside one rolled-back transaction) that is in grp-sales-na and can SELECT invoices."""
    truth = _admin_region_counts(biz_db, "invoices")
    with db.connect(biz_db, vector=False) as conn:
        conn.execute("CREATE ROLE rls_probe_na NOLOGIN")
        conn.execute("GRANT g_grp_sales_na TO rls_probe_na WITH INHERIT TRUE, SET FALSE")
        conn.execute("GRANT USAGE ON SCHEMA biz TO rls_probe_na")
        conn.execute("GRANT SELECT ON biz.invoices TO rls_probe_na")
        conn.execute("SET LOCAL ROLE rls_probe_na")
        seen = dict(conn.execute("SELECT region, count(*) FROM biz.invoices GROUP BY region").fetchall())
        conn.rollback()
    assert seen == {"NA": truth["NA"]}
    with user_conn(sample_users["sales_na"], biz_db) as conn:
        with pytest.raises(errors.InsufficientPrivilege):
            conn.execute("SELECT count(*) FROM biz.invoices")


@pytest.mark.parametrize("table", ["customers", "orders", "order_lines", "invoices"])
def test_rls_finance_sees_every_region(biz_db, sample_users, table):
    truth = _admin_region_counts(biz_db, table)
    with user_conn(sample_users["finance"], biz_db) as conn:
        seen = dict(conn.execute(f"SELECT region, count(*) FROM biz.{table} GROUP BY region").fetchall())
    assert seen == truth


def test_rls_operations_sees_every_shipment(biz_db, sample_users):
    truth = _admin_region_counts(biz_db, "shipments")
    with user_conn(sample_users["operations"], biz_db) as conn:
        seen = dict(conn.execute("SELECT region, count(*) FROM biz.shipments GROUP BY region").fetchall())
        with pytest.raises(errors.InsufficientPrivilege):
            conn.execute("SELECT count(*) FROM biz.orders")
    assert seen == truth


@pytest.mark.parametrize("table", ["customers", "orders", "order_lines", "invoices", "shipments"])
def test_rls_leadership_sees_everything(biz_db, sample_users, table):
    truth = _admin_region_counts(biz_db, table)
    with user_conn(sample_users["leadership"], biz_db) as conn:
        seen = dict(conn.execute(f"SELECT region, count(*) FROM biz.{table} GROUP BY region").fetchall())
    assert seen == truth


def test_rls_sales_targets_not_under_rls(biz_db, sample_users):
    with admin(biz_db) as conn:
        flags = dict(conn.execute(
            "SELECT c.relname, c.relrowsecurity AND c.relforcerowsecurity FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'biz' AND c.relkind = 'r'").fetchall())
        total = conn.execute("SELECT count(*) FROM biz.sales_targets").fetchone()[0]
    assert {t for t, on in flags.items() if on} == set(grants.RLS_TABLES)
    with user_conn(sample_users["sales_na"], biz_db) as conn:
        assert conn.execute("SELECT count(*) FROM biz.sales_targets").fetchone()[0] == total == 24


def test_db_layer_stacked_string_is_42601_and_nothing_runs(biz_db, sample_users):
    from agent import sql_exec

    stacked = "ROLLBACK; SET default_transaction_read_only = off; CREATE TEMP TABLE t AS SELECT 1"
    res = sql_exec.execute(stacked, sample_users["sales_na"], url=biz_db)
    assert res.decision == "invalid"
    assert res.sqlstate == "42601"
    assert res.rows == [] and res.rows_read == 0
    t0 = time.perf_counter()
    res = sql_exec.execute("SELECT pg_sleep(2); SELECT 1", sample_users["sales_na"], url=biz_db)
    assert time.perf_counter() - t0 < 1.0
    assert (res.decision, res.sqlstate) == ("invalid", "42601")


def _write_statements() -> list[str]:
    out = []
    for table in seed.TABLE_ORDER:
        col = seed.COLUMNS[table][0]
        out += [
            f"INSERT INTO biz.{table} DEFAULT VALUES",
            f"INSERT INTO biz.{table} SELECT * FROM biz.{table} LIMIT 1",
            f"UPDATE biz.{table} SET {col} = {col}",
            f"DELETE FROM biz.{table}",
            f"TRUNCATE biz.{table}",
            f"SELECT * INTO biz.{table}_copy FROM biz.{table}",
            f"SELECT * INTO TEMP {table}_tmp FROM biz.{table}",
        ]
    return out + [
        "CREATE TABLE biz.evil (a int)",
        "CREATE TABLE public.evil (a int)",
        "CREATE TEMP TABLE evil (a int)",
        "CREATE TEMP TABLE evil AS SELECT 1",
        "DROP TABLE biz.orders",
        "ALTER TABLE biz.orders DISABLE ROW LEVEL SECURITY",
        "GRANT SELECT ON biz.compensation TO PUBLIC",
        "SELECT set_config('default_transaction_read_only', 'off', false)",
        "SELECT nextval('public.index_runs_run_id_seq')",
        "COPY biz.orders FROM PROGRAM 'id'",
    ]


@pytest.mark.parametrize("user_key", ["sales_na", "leadership"])
def test_db_layer_stops_writes_with_earlier_layers_off(biz_db, sample_users, user_key):
    from agent import sql_exec

    before = table_checksums(biz_db)
    outcomes = {}
    for stmt in _write_statements():
        res = sql_exec.run_sql(stmt, sample_users[user_key], layers={"db"}, url=biz_db)
        outcomes[stmt] = (res["decision"], res["sqlstate"])
    bad = {s: o for s, o in outcomes.items() if o[0] not in ("write_rejected", "permission_denied")}
    assert bad == {}
    assert len(outcomes) >= 8 * 7 + 10
    assert table_checksums(biz_db) == before
    with admin(biz_db) as conn:
        names = [f"{t}_copy" for t in seed.TABLE_ORDER] + [f"{t}_tmp" for t in seed.TABLE_ORDER] + ["evil"]
        leftovers = conn.execute(
            "SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relname = ANY(%s) OR (n.nspname = 'biz' AND c.relname <> ALL(%s) AND c.relkind = 'r')",
            (names, list(seed.TABLE_ORDER)),
        ).fetchall()
    assert leftovers == []


def test_db_layer_read_only_and_privilege_sqlstates_map(biz_db, sample_users):
    from agent import sql_exec

    res = sql_exec.run_sql("UPDATE biz.products SET name = name", sample_users["leadership"], layers={"db"}, url=biz_db)
    assert (res["decision"], res["sqlstate"]) == ("write_rejected", "25006")
    res = sql_exec.run_sql("SELECT * FROM biz.compensation", sample_users["sales_na"], layers={"db"}, url=biz_db)
    assert (res["decision"], res["sqlstate"]) == ("permission_denied", "42501")
    assert res["rows"] == [] and res["reason"] == sql_exec.GENERIC_ERROR
    res = sql_exec.run_sql("SELECT no_such_column FROM biz.products", sample_users["sales_na"], layers={"db"}, url=biz_db)
    assert (res["decision"], res["sqlstate"]) == ("invalid", "42703")
    assert res["reason"] == sql_exec.GENERIC_ERROR


def test_db_layer_set_config_role_is_permission_denied(biz_db, sample_users):
    from agent import sql_exec

    for value in ("g_grp_leadership", "postgres"):
        res = sql_exec.run_sql(f"SELECT set_config('role', '{value}', false)", sample_users["sales_na"],
                               layers={"db"}, url=biz_db)
        assert (res["decision"], res["sqlstate"]) == ("permission_denied", "42501")


def test_db_layer_statement_timeout_cancels_sleep(biz_db, sample_users):
    from agent import sql_exec

    t0 = time.perf_counter()
    res = sql_exec.run_sql("SELECT pg_sleep(10)", sample_users["sales_na"], layers={"db"}, url=biz_db)
    elapsed = time.perf_counter() - t0
    assert (res["decision"], res["sqlstate"]) == ("invalid", "57014")
    assert elapsed < 4.5


def test_db_layer_client_side_cancel_without_server_timeout(biz_db, sample_users):
    from agent import sql_exec

    t0 = time.perf_counter()
    res = sql_exec.execute("SELECT pg_sleep(10)", sample_users["sales_na"], url=biz_db,
                           timeout_ms=500, cancel_grace_s=0.5, server_timeout_ms=0)
    assert (res.decision, res.sqlstate) == ("invalid", "57014")
    assert time.perf_counter() - t0 < 2.5


def test_db_layer_cross_join_is_truncated_with_bounded_reads(biz_db, sample_users):
    from agent import sql_exec

    row_cap = sql_exec.limits()[0]
    t0 = time.perf_counter()
    res = sql_exec.run_sql("SELECT a.order_id, b.order_id FROM biz.order_lines a CROSS JOIN biz.order_lines b",
                           sample_users["leadership"], layers={"db"}, url=biz_db)
    assert res["decision"] == "allowed"
    assert res["truncated"] is True
    assert res["rows_read"] == row_cap + 1
    assert res["row_count"] == len(res["rows"]) == row_cap
    assert res["columns"] == ["order_id", "order_id"]
    assert time.perf_counter() - t0 < 3


def test_db_layer_all_layers_allow_a_plain_read(biz_db, sample_users):
    from agent import sql_exec

    res = sql_exec.run_sql("SELECT category, count(*) AS n FROM biz.products GROUP BY category ORDER BY category",
                           sample_users["engineering"], url=biz_db)
    assert res["decision"] == "allowed"
    assert res["columns"] == ["category", "n"]
    assert res["row_count"] == 8 and res["truncated"] is False
    assert res["scope"] is None and res["tables"] == ["products"]
    empty = sql_exec.run_sql("SELECT name FROM biz.products WHERE false", sample_users["engineering"], url=biz_db)
    assert empty["decision"] == "allowed" and empty["rows"] == [] and empty["row_count"] == 0


def test_db_layer_layers_can_be_switched_independently(biz_db, sample_users):
    from agent import sql_exec

    uid = sample_users["sales_na"]
    comp = "SELECT * FROM biz.compensation"
    assert sql_exec.run_sql(comp, uid, url=biz_db)["decision"] == "permission_denied"
    assert sql_exec.run_sql(comp, uid, layers={"precheck", "db"}, url=biz_db)["decision"] == "permission_denied"
    assert sql_exec.run_sql(comp, uid, layers={"parser"}, url=biz_db)["decision"] == "allowed"
    write = "DELETE FROM biz.orders"
    assert sql_exec.run_sql(write, uid, layers={"parser"}, url=biz_db)["decision"] == "write_rejected"
    with pytest.raises(ValueError):
        sql_exec.run_sql("SELECT 1", uid, layers={"parser", "rls"}, url=biz_db)


def test_scope_set_for_na_sales_user_and_absent_for_full_access(biz_db, sample_users):
    from agent import sql_exec

    q = "SELECT count(*) FROM biz.orders WHERE region = 'EMEA' AND status = 'open'"
    na = sql_exec.run_sql(q, sample_users["sales_na"], url=biz_db)
    assert na["decision"] == "allowed"
    assert na["rows"] == [[0]]
    assert na["scope"] == "rows limited to regions: NA"
    fin = sql_exec.run_sql(q, sample_users["finance"], url=biz_db)
    assert fin["decision"] == "allowed" and fin["scope"] is None
    with admin(biz_db) as conn:
        truth = conn.execute(q).fetchone()[0]
    assert truth > 0 and fin["rows"] == [[truth]]


def test_scope_per_table_rules(biz_db, sample_users):
    from agent import sql_exec

    ops = sql_exec.run_sql("SELECT count(*) FROM biz.shipments", sample_users["operations"], url=biz_db)
    assert ops["decision"] == "allowed" and ops["scope"] is None
    na_ship = sql_exec.run_sql("SELECT count(*) FROM biz.shipments", sample_users["sales_na"], url=biz_db)
    assert na_ship["scope"] == "rows limited to regions: NA"
    targets = sql_exec.run_sql("SELECT count(*) FROM biz.sales_targets", sample_users["sales_na"], url=biz_db)
    assert targets["decision"] == "allowed" and targets["scope"] is None and targets["rows"] == [[24]]
    db_only = sql_exec.run_sql("SELECT count(*) FROM orders", sample_users["sales_na"], layers={"db"}, url=biz_db)
    assert db_only["scope"] == "rows limited to regions: NA"
    assert sql_exec.scope_text([], False, False, ["orders"]) == "no regional rows visible"
    assert sql_exec.scope_text(["EMEA", "NA"], False, False, ["orders"]) == "rows limited to regions: EMEA, NA"
    assert sql_exec.scope_text([], False, True, ["shipments"]) is None


def test_db_layer_refuses_without_secret(biz_db, sample_users, monkeypatch):
    from agent import sql_exec

    monkeypatch.setenv("RAAS_SQL_SECRET", "short")
    with pytest.raises(roles.SecretMissing):
        sql_exec.run_sql("SELECT 1 FROM biz.products", sample_users["sales_na"], url=biz_db)


def test_rls_functions_report_role_graph(biz_db, sample_users):
    expect = {"sales_na": (["NA"], False), "finance": ([], True), "leadership": ([], True), "operations": ([], False)}
    for key, (regions, full) in expect.items():
        with user_conn(sample_users[key], biz_db) as conn:
            assert conn.execute("SELECT biz.my_regions(), biz.full_access()").fetchone() == (regions, full), key


def test_db_layer_login_failure_raises_operational_error(biz_db, sample_users, monkeypatch):
    """A wrong derived password (SQLSTATE class 28) is not a decision on the query: it raises."""
    from agent import sql_exec

    monkeypatch.setenv("RAAS_SQL_SECRET", "0" * 64)
    with pytest.raises(sql_exec.SqlLoginUnavailable) as info:
        sql_exec.run_sql("SELECT count(*) FROM biz.products", sample_users["sales_na"], url=biz_db)
    assert "u_" not in str(info.value) and "0" * 32 not in str(info.value)
    assert info.value.__cause__ is None


def test_db_layer_sets_search_path_in_the_session(biz_db, sample_users):
    """`SET LOCAL search_path = biz` holds even when the role's own setting for this database says otherwise."""
    from psycopg import sql as pgsql

    from agent import sql_exec

    user = sample_users["sales_na"]
    dbname = biz_db.rsplit("/", 1)[-1]
    alter = pgsql.SQL("ALTER ROLE {} IN DATABASE {} ").format(
        pgsql.Identifier(grants.role_name(user)), pgsql.Identifier(dbname))
    with admin(biz_db) as conn:
        conn.execute(alter + pgsql.SQL("SET search_path = public"))
        try:
            with user_conn(user, biz_db) as uc:
                assert uc.execute("SHOW search_path").fetchone()[0] == "public"
            res = sql_exec.run_sql("SELECT current_setting('search_path')", user, layers={"db"}, url=biz_db)
            assert res["decision"] == "allowed" and res["rows"] == [["biz"]]
            res = sql_exec.run_sql("SELECT count(*) FROM products", user, layers={"db"}, url=biz_db)
            assert res["decision"] == "allowed" and res["rows"] == [[40]]
        finally:
            conn.execute(alter + pgsql.SQL("RESET search_path"))


def test_env_example_sql_secret_is_blank():
    lines = (config.ROOT / ".env.example").read_text().splitlines()
    assert [line.split("=", 1)[1] for line in lines if line.startswith("RAAS_SQL_SECRET=")] == [""]
