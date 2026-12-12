"""The `run_sql` cost layer (q7 spec AC-2 to AC-19): mechanics, what the model and the audit see, and the proof
that a nested query reading one large table three times and its single-read rewrite return the same rows."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

import psycopg
import pytest
import yaml
from psycopg import errors
from psycopg import sql as pgsql

from agent import loop, sql_exec, sql_guard, tools
from app import audit, config, db, retrieval
from app.provider import FakeModel
from app.retrieval import Hit
from scripts import sql_cost_calibration as cal

CALIBRATION = json.loads((config.ROOT / "docs" / "evidence" / "sql-cost-calibration.json").read_text())
SUMMARY = CALIBRATION["summary"]
LIMIT = SUMMARY["limit"]
M = 10 if SUMMARY["tier"] == 1 else 3

# The calibration's test pair (OL), verbatim from spec §5.
ORIGINAL = """SELECT l.region, l.product_id, l.qty,
       (SELECT max(s.delivered_at) FROM biz.shipments s WHERE s.order_id = l.order_id) AS delivered_at,
       (SELECT count(*) FROM biz.order_lines a WHERE a.region = l.region AND a.product_id = l.product_id) AS region_product_lines,
       (SELECT avg(b.qty) FROM biz.order_lines b WHERE b.region = l.region) AS region_avg_qty
FROM biz.order_lines l
ORDER BY 1, 2, 3, 4, 5, 6"""

REWRITE = """SELECT l.region, l.product_id, l.qty, s.delivered_at,
       count(*) OVER (PARTITION BY l.region, l.product_id) AS region_product_lines,
       avg(l.qty) OVER (PARTITION BY l.region) AS region_avg_qty
FROM biz.order_lines l
LEFT JOIN (SELECT order_id, max(delivered_at) AS delivered_at FROM biz.shipments GROUP BY order_id) s
       ON s.order_id = l.order_id
ORDER BY 1, 2, 3, 4, 5, 6"""

# The other pair's original (SHIP), used to show two different estimates get the same message.
OTHER_ORIGINAL = """SELECT s.depot, s.carrier, s.delivered_at,
       (SELECT count(*) FROM biz.shipments c WHERE c.carrier = s.carrier) AS carrier_shipments,
       (SELECT count(*) FROM biz.shipments d WHERE d.depot = s.depot AND d.delivered_at IS NULL) AS depot_undelivered
FROM biz.shipments s
ORDER BY 1, 2, 3, 4, 5"""

REFERENCE = """SELECT count(*) FROM biz.order_lines l
WHERE l.line_total_cad > (SELECT avg(l2.line_total_cad) FROM biz.order_lines l2 WHERE l2.region = l.region)"""

RECURSIVE = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 100000000) "
             "SELECT count(*) FROM n")

CROSS_JOIN = "SELECT a.order_id, b.order_id FROM biz.order_lines a CROSS JOIN biz.order_lines b"

# Both EXCEPT ALL directions in one statement (spec §4 Tests); ORIGINAL runs once inside it.
PROOF = (f"WITH o AS MATERIALIZED ({ORIGINAL}), r AS MATERIALIZED ({REWRITE})\n"
         "SELECT 'o_minus_r' AS side, d1.* FROM (SELECT * FROM o EXCEPT ALL SELECT * FROM r) d1\n"
         "UNION ALL\n"
         "SELECT 'r_minus_o' AS side, d2.* FROM (SELECT * FROM r EXCEPT ALL SELECT * FROM o) d2")
REPEATED_TABLE = {"SHIP": "shipments", "OL": "order_lines"}[SUMMARY["test_pair"]]
PROOF_CAP, PROOF_TIMEOUT_MS = 10_000, 60_000
SCOPE_QUERY = "SELECT biz.my_regions(), biz.full_access(), biz.has_group_role('g_grp_operations')"
TIMER = "<timer started>"


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every statement text sent through `Connection.execute` or `Cursor.stream`, in order, plus a marker when a
    `threading.Timer` starts."""
    sent: list[str] = []
    real_execute, real_stream, real_start = psycopg.Connection.execute, psycopg.Cursor.stream, threading.Timer.start

    def text(query, ctx) -> str:
        if isinstance(query, pgsql.Composable):
            return query.as_string(ctx)
        return query.decode() if isinstance(query, bytes) else str(query)

    def execute(self, query, *a, **kw):
        sent.append(text(query, self))
        return real_execute(self, query, *a, **kw)

    def stream(self, query, *a, **kw):
        sent.append(text(query, self.connection))
        return real_stream(self, query, *a, **kw)

    def start(self):
        sent.append(TIMER)
        return real_start(self)

    monkeypatch.setattr(psycopg.Connection, "execute", execute)
    monkeypatch.setattr(psycopg.Cursor, "stream", stream)
    monkeypatch.setattr(threading.Timer, "start", start)
    return sent


@pytest.fixture
def agent_env(biz_db: str, tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", biz_db)
    monkeypatch.setenv("RAAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("RAAS_KILL_AT", raising=False)
    return biz_db


def audit_row(url: str, cid: str) -> dict:
    with psycopg.connect(url) as conn:
        cur = conn.execute("SELECT * FROM audit.tool_calls WHERE call_id = %s", (uuid.UUID(cid),))
        return dict(zip([d.name for d in cur.description], cur.fetchone()))


def sql_call(sql: str) -> dict:
    return {"tool_calls": [{"name": "run_sql", "input": {"sql": sql}}]}


def after_release(sent: list[str]) -> list[str]:
    return sent[len(sent) - sent[::-1].index("RELEASE SAVEPOINT raas_cost"):]


# --- the constants are the calibration's ----------------------------------------------------------------
def test_constants_are_the_calibrated_test_pair():
    pair = SUMMARY["test_pair"]
    other = next(p for p in cal.PAIRS if p != pair)
    assert (ORIGINAL, REWRITE) == cal.PAIRS[pair]
    assert OTHER_ORIGINAL == cal.PAIRS[other][0]
    assert (REFERENCE, RECURSIVE, CROSS_JOIN) == (cal.REFERENCE, cal.RECURSIVE, cal.CROSS_JOIN)


# --- AC-2: the committed calibration follows the rule ---------------------------------------------------
def _scaled(fig: dict, factor: float) -> dict:
    out = copy.deepcopy(fig)
    for part in ("legitimate", "other"):
        for q in out[part]:
            for r in q["users"].values():
                for key in ("startup", "total", "capped"):
                    if r.get(key) is not None:
                        r[key] *= factor
    return out


def test_calibration_file_recomputes_and_config_matches():
    figs = CALIBRATION["figures"]
    out = cal.select(figs["1x"], figs["10x"])
    for key in ("tier", "limit", "test_pair", "limit_10x", "refused_at_10x", "max_legitimate", "midpoint",
                "feasible_limits", "margin_below", "margin_above", "rewrite_margin"):
        assert out["summary"][key] == SUMMARY[key], key
    text = (config.ROOT / "config" / "deployment.yaml").read_text()
    configured = yaml.safe_load(text)["sql"]["max_plan_cost"]
    assert configured == LIMIT == sql_exec.max_plan_cost()
    assert cal.finalize(out["checks"], configured == out["summary"]["limit"]) == CALIBRATION["checks"]
    assert CALIBRATION["checks"]["ok"] is True
    assert "limit_10x" not in text and str(SUMMARY["limit_10x"]) not in text


def test_calibration_rule_uses_only_1x_figures():
    figs = CALIBRATION["figures"]
    base = cal.select(figs["1x"], figs["10x"])
    scaled = cal.select(figs["1x"], _scaled(figs["10x"], 100))
    for key in ("tier", "limit", "test_pair", "max_legitimate", "midpoint", "margin_below", "margin_above",
                "rewrite_margin"):
        assert scaled["summary"][key] == base["summary"][key], key
    assert scaled["checks"] == base["checks"]
    assert scaled["summary"]["limit_10x"] != base["summary"]["limit_10x"]


# --- AC-5: no EXPLAIN without the parser, or without the database ----------------------------------------
@pytest.mark.parametrize("layers", [{"db"}, {"precheck", "db"}, {"precheck", "cost", "db"}, {"parser", "precheck", "cost"}])
def test_layers_without_parser_or_db_send_no_explain(biz_db, sample_users, spy, layers):
    assert sql_exec.ALL_LAYERS == {"parser", "precheck", "cost", "db"}
    res = sql_exec.run_sql("SELECT count(*) FROM biz.orders", sample_users["sales_na"], layers=layers, url=biz_db)
    assert res["decision"] == "allowed" and res["cost"] is None
    assert not any("EXPLAIN" in s or "SAVEPOINT" in s for s in spy)


def test_parser_refusal_runs_no_explain(biz_db, sample_users, spy):
    res = sql_exec.run_sql("EXPLAIN SELECT 1", sample_users["sales_na"], url=biz_db)
    assert res["decision"] == "write_rejected" and res["cost"] is None and spy == []


# --- AC-6: statement order, the restored timeout, a stacked string ---------------------------------------
def test_statement_order_with_all_layers(biz_db, sample_users, spy):
    timeout = sql_exec.limits()[1]
    res = sql_exec.run_sql(REWRITE, sample_users["sales_na"], url=biz_db)
    assert res["decision"] == "allowed"
    statements = [s for s in spy if s != TIMER]
    assert statements == [
        "BEGIN READ ONLY",
        f"SET LOCAL statement_timeout = {timeout}",
        'SET LOCAL search_path = "biz"',
        SCOPE_QUERY,
        "SAVEPOINT raas_cost",
        "SET LOCAL statement_timeout = 1000",
        "EXPLAIN (FORMAT JSON) " + REWRITE,
        "ROLLBACK TO SAVEPOINT raas_cost",
        "RELEASE SAVEPOINT raas_cost",
        REWRITE,
        "ROLLBACK",
    ]


def test_refused_query_sends_nothing_after_the_release(biz_db, sample_users, spy):
    res = sql_exec.run_sql(ORIGINAL, sample_users["sales_na"], url=biz_db)
    assert res["decision"] == "too_expensive"
    assert after_release(spy) == ["ROLLBACK"]
    assert TIMER not in spy


def test_timeout_restored_after_release_and_stacked_string_is_42601(biz_db, sample_users):
    timeout = sql_exec.limits()[1]
    conn = sql_exec._connect_as(sample_users["sales_na"], biz_db)
    try:
        sql_exec._begin_session(conn, timeout, False)
        est = sql_exec._explain(conn, "SELECT count(*) FROM biz.products", 200, sql_exec.explain_timeout_ms(timeout))
        assert est.capped > 0
        setting = conn.execute("SELECT setting FROM pg_settings WHERE name = 'statement_timeout'").fetchone()[0]
        assert setting == str(timeout)
        with pytest.raises(psycopg.Error) as info:
            sql_exec._explain(conn, "SELECT 1; SET LOCAL statement_timeout = 0", 200, 1000)
        assert info.value.sqlstate == "42601"
        assert conn.execute("SELECT setting FROM pg_settings WHERE name = 'statement_timeout'").fetchone()[0] == str(timeout)
    finally:
        sql_exec._rollback_and_close(conn)


# --- AC-7: an EXPLAIN timeout refuses; the EXPLAIN timeout; the timer starts after EXPLAIN ----------------
def test_explain_timeout_refuses_without_sending_the_query(biz_db, sample_users, spy, monkeypatch):
    def cancelled(*a, **kw):
        raise errors.QueryCanceled("canceling statement due to statement timeout")

    monkeypatch.setattr(sql_exec, "_explain", cancelled)
    res = sql_exec.run_sql(REWRITE, sample_users["sales_na"], url=biz_db)
    assert res["decision"] == "too_expensive" and res["rows"] == [] and res["rows_read"] == 0
    assert res["cost"]["total"] is None and res["cost"]["capped"] is None and res["cost"]["sqlstate"] == "57014"
    assert REWRITE not in spy and TIMER not in spy


def test_explain_timeout_values():
    assert sql_exec.EXPLAIN_TIMEOUT_MS == 1000
    assert (sql_exec.explain_timeout_ms(3000), sql_exec.explain_timeout_ms(500), sql_exec.explain_timeout_ms(0)) == (1000, 500, 1000)


def test_client_timer_starts_after_the_explain(biz_db, sample_users, spy):
    res = sql_exec.run_sql(REWRITE, sample_users["sales_na"], url=biz_db)
    assert res["decision"] == "allowed"
    assert spy.index(TIMER) > spy.index("RELEASE SAVEPOINT raas_cost") > spy.index("EXPLAIN (FORMAT JSON) " + REWRITE)
    assert spy.index(TIMER) < spy.index(REWRITE)


# --- AC-8: the capped cost; the cross join is judged on the rows it reads -------------------------------
def test_capped_cost_formula():
    assert sql_exec.capped_cost(509_707.85, 509_714.52, 2_668, 200) == pytest.approx(509_708.35, abs=0.01)
    assert sql_exec.capped_cost(10, 50, 1, 200) == 50
    assert sql_exec.capped_cost(10, 50, 0, 200) == 50
    assert sql_exec.capped_cost(0, 1000, 1000, 99) == pytest.approx(100)
    assert sql_exec.capped_cost(0, 1000, 1000, 199) == pytest.approx(200)


def test_cross_join_is_allowed_and_truncated_though_its_total_is_above_the_limit(biz_db, sample_users):
    res = sql_exec.run_sql(CROSS_JOIN, sample_users["leadership"], url=biz_db)
    assert res["decision"] == "allowed" and res["truncated"] is True
    assert res["cost"]["total"] > res["cost"]["limit"] == LIMIT > res["cost"]["capped"]
    assert CALIBRATION["checks"]["cross_join_total_above_limit"] is True


# --- AC-9: above the limit, nothing runs ----------------------------------------------------------------
def test_query_above_the_limit_is_refused_before_it_runs(biz_db, sample_users, spy):
    res = sql_exec.run_sql(ORIGINAL, sample_users["sales_na"], url=biz_db)
    assert res["decision"] == "too_expensive"
    assert res["rows"] == [] and res["rows_read"] == 0 and res["sqlstate"] is None
    assert res["cost"]["capped"] > res["cost"]["limit"] == LIMIT
    assert ORIGINAL not in after_release(spy)
    assert [s for s in spy if s == ORIGINAL] == []


# --- AC-10: any other EXPLAIN error lets real execution decide ------------------------------------------
@pytest.mark.parametrize("sql, decision, sqlstate", [
    ("SELECT * FROM biz.invoices", "permission_denied", "42501"),
    ("SELECT no_such_column FROM biz.products", "invalid", "42703"),
])
def test_other_explain_errors_leave_the_decision_to_execution(biz_db, sample_users, spy, sql, decision, sqlstate):
    res = sql_exec.run_sql(sql, sample_users["sales_na"], layers={"parser", "cost", "db"}, url=biz_db)
    assert res["decision"] == decision and res["sqlstate"] == sqlstate
    assert res["cost"]["total"] is None and res["cost"]["sqlstate"] == sqlstate
    assert sql in after_release(spy)


def test_explain_error_is_audited_with_its_sqlstate(agent_env, sample_users):
    run_id = audit.new_run_id()
    call = tools.call("run_sql", {"sql": "SELECT no_such_column FROM biz.products"}, user_id=sample_users["sales_na"],
                      run_id=run_id, step=1, index=0)
    assert call.decision == "invalid"
    row = audit_row(agent_env, call.call_id)
    assert (row["status"], row["decision"]) == ("error", "invalid")
    assert row["plan_cost"] is None and row["plan_cost_capped"] is None and row["cost_sqlstate"] == "42703"


@pytest.mark.parametrize("sql, decision, sqlstate", [
    ("SELECT * FROM biz.invoices", "permission_denied", "42501"),
    ("SELECT no_such_column FROM biz.products", "invalid", "42703"),
])
def test_failed_savepoint_rollback_decides_on_the_explain_error(biz_db, sample_users, spy, monkeypatch,
                                                                 sql, decision, sqlstate):
    """If `ROLLBACK TO SAVEPOINT raas_cost` fails after an EXPLAIN error, the transaction is aborted: the query
    is not sent (which would give 25P02) and the EXPLAIN error decides, as the database layer would map it."""
    real = psycopg.Connection.execute

    def failing_rollback(self, query, *a, **kw):
        if query == "ROLLBACK TO SAVEPOINT raas_cost":
            raise errors.InFailedSqlTransaction("simulated: savepoint rollback failed")
        return real(self, query, *a, **kw)

    monkeypatch.setattr(psycopg.Connection, "execute", failing_rollback)
    res = sql_exec.run_sql(sql, sample_users["sales_na"], layers={"parser", "cost", "db"}, url=biz_db)
    assert (res["decision"], res["sqlstate"]) == (decision, sqlstate)
    assert res["cost"]["total"] is None and res["cost"]["sqlstate"] == sqlstate
    assert res["rows"] == [] and res["rows_read"] == 0
    assert sql not in spy and TIMER not in spy


# --- spec §4 Config: a bad sql.max_plan_cost fails the call as invalid, before any connection -------------
@pytest.mark.parametrize("value", [None, "200000", "abc", 0, -5, True, math.inf, math.nan])
def test_bad_max_plan_cost_fails_the_call_as_invalid(agent_env, sample_users, monkeypatch, value):
    real_get = config.get

    def get(key, *a, **kw):
        return value if key == "sql.max_plan_cost" else real_get(key, *a, **kw)

    monkeypatch.setattr(config, "get", get)
    with pytest.raises(ValueError):
        sql_exec.max_plan_cost()
    connected: list[str] = []
    real_connect = sql_exec._connect_as
    monkeypatch.setattr(sql_exec, "_connect_as", lambda uid, url: connected.append(uid) or real_connect(uid, url))
    call = tools.call("run_sql", {"sql": "SELECT count(*) FROM biz.products"}, user_id=sample_users["sales_na"],
                      run_id=audit.new_run_id(), step=1, index=0)
    assert (call.decision, call.content) == ("invalid", tools.TOOL_ERROR)
    assert connected == []
    row = audit_row(agent_env, call.call_id)
    assert (row["status"], row["decision"]) == ("error", "invalid")
    assert (row["plan_cost"], row["plan_cost_capped"], row["cost_sqlstate"]) == (None, None, None)


# --- AC-11: EXPLAIN from the model is a write refusal -------------------------------------------------
@pytest.mark.parametrize("sql", [
    "EXPLAIN SELECT 1",
    "EXPLAIN ANALYZE SELECT 1",
    "EXPLAIN (ANALYZE) SELECT 1",
    "EXPLAIN (FORMAT JSON) SELECT * FROM biz.orders",
    "explain select 1",
])
def test_parser_rejects_explain_as_a_write(sql):
    assert sql_guard.parse_check(sql).decision == sql_guard.WRITE_REJECTED


def test_model_explain_gets_the_write_refusal_and_reaches_no_database(agent_env, sample_users, spy):
    fake = FakeModel("scripted", script=[sql_call("EXPLAIN (FORMAT JSON) SELECT * FROM biz.orders"), "never sent"])
    res = loop.run_agent(sample_users["sales_na"], "Explain the orders query.", model=fake)
    assert res.reply == config.get("agent.refusal_write") and res.stop == "refusal_write"
    assert len(fake.requests) == 1
    assert not any(s.lstrip().upper().startswith("EXPLAIN") or "SAVEPOINT" in s for s in spy)


# --- AC-12: one fixed message, no numbers; allowed content unchanged ------------------------------------
def test_refusal_message_is_fixed_and_digit_free(agent_env, sample_users):
    run_id = audit.new_run_id()
    user = sample_users["sales_na"]
    a = tools.call("run_sql", {"sql": ORIGINAL}, user_id=user, run_id=run_id, step=1, index=0)
    b = tools.call("run_sql", {"sql": OTHER_ORIGINAL}, user_id=user, run_id=run_id, step=1, index=1)
    assert a.decision == b.decision == "too_expensive"
    assert a.content == b.content == tools.TOO_EXPENSIVE_ERROR
    assert not re.search(r"\d", tools.TOO_EXPENSIVE_ERROR)
    ra, rb = audit_row(agent_env, a.call_id), audit_row(agent_env, b.call_id)
    assert ra["plan_cost_capped"] > LIMIT and rb["plan_cost_capped"] > LIMIT
    assert ra["plan_cost_capped"] != rb["plan_cost_capped"]


def test_allowed_content_keys_are_unchanged_and_cost_is_audited(agent_env, sample_users):
    call = tools.call("run_sql", {"sql": REWRITE}, user_id=sample_users["sales_na"], run_id=audit.new_run_id(),
                      step=1, index=0)
    assert call.decision == "allowed"
    assert set(json.loads(call.content)) == {"columns", "rows", "truncated", "scope"}
    row = audit_row(agent_env, call.call_id)
    assert row["plan_cost"] is not None and 0 < row["plan_cost_capped"] <= LIMIT and row["cost_sqlstate"] is None


# --- AC-13: the loop continues after a cost refusal and the rewrite runs ---------------------------------
def test_loop_continues_after_too_expensive_and_rewrite_runs(agent_env, sample_users):
    fake = FakeModel("scripted", script=[sql_call(ORIGINAL), sql_call(REWRITE), "Done."])
    res = loop.run_agent(sample_users["sales_na"], "Lines with delivery and regional stats.", model=fake)
    assert res.reply == "Done." and res.stop == "answer"
    first = fake.requests[1]["messages"][-1]["content"]
    assert len(first) == 1 and first[0]["type"] == "tool_result"
    assert first[0]["is_error"] is True and first[0]["content"] == tools.TOO_EXPENSIVE_ERROR
    second = fake.requests[2]["messages"][-1]["content"][0]
    assert "is_error" not in second and set(json.loads(second["content"])) == {"columns", "rows", "truncated", "scope"}
    with psycopg.connect(agent_env) as conn:
        cur = conn.execute("SELECT * FROM audit.tool_calls WHERE run_id = %s ORDER BY started_at",
                           (uuid.UUID(res.run_id),))
        rows = [dict(zip([d.name for d in cur.description], r)) for r in cur.fetchall()]
    assert [(r["status"], r["decision"]) for r in rows] == [("rejected", "too_expensive"), ("completed", "allowed")]
    assert rows[0]["plan_cost_capped"] > LIMIT >= rows[1]["plan_cost_capped"]
    finals = [line for line in map(json.loads, audit.log_path().read_text().splitlines())
              if line.get("run_id") == res.run_id and line["event"] != audit.STARTED]
    assert [line["event"] for line in finals] == ["rejected", "completed"]
    for line, row in zip(finals, rows):
        assert {"plan_cost", "plan_cost_capped", "cost_sqlstate"} <= set(line)
        assert (line["plan_cost"], line["plan_cost_capped"]) == (row["plan_cost"], row["plan_cost_capped"])


# --- AC-14: validated cost fields; NULL when the layer didn't run ----------------------------------------
@pytest.mark.parametrize("field, value", [
    ("plan_cost", -1.0), ("plan_cost", math.inf), ("plan_cost", math.nan), ("plan_cost_capped", -0.5),
    ("plan_cost_capped", math.inf), ("plan_cost", "12"), ("cost_sqlstate", "4250"), ("cost_sqlstate", "42501x"),
    ("cost_sqlstate", 42501),
])
def test_finish_call_rejects_bad_cost_fields_before_connecting(monkeypatch, field, value):
    def no_connect(*a, **kw):
        raise AssertionError("finish_call connected")

    monkeypatch.setattr(audit, "_connect", no_connect)
    with pytest.raises(ValueError):
        audit.finish_call(str(uuid.uuid4()), status="completed", **{field: value})


def _search_hits(*a, **kw):
    return [Hit("POL-00042#1", "POL-00042", "Fuel surcharge policy", "text", 0.9, None)]


def test_cost_fields_null_when_the_layer_did_not_run(agent_env, sample_users, monkeypatch):
    monkeypatch.setattr(retrieval, "search_permitted", _search_hits)
    run_id, user = audit.new_run_id(), sample_users["sales_na"]
    search = tools.call("search_documents", {"query": "fuel surcharge"}, user_id=user, run_id=run_id, step=1, index=0)
    write = tools.call("run_sql", {"sql": "DELETE FROM biz.orders"}, user_id=user, run_id=run_id, step=1, index=1)
    assert (search.decision, write.decision) == ("allowed", "write_rejected")
    for cid in (search.call_id, write.call_id):
        row = audit_row(agent_env, cid)
        assert (row["plan_cost"], row["plan_cost_capped"], row["cost_sqlstate"]) == (None, None, None)
    lines = [json.loads(x) for x in audit.log_path().read_text().splitlines()]
    assert lines and all(set(line) <= audit.LOG_KEYS for line in lines)


# --- AC-15: the migration adds three NULL columns and keeps existing rows --------------------------------
def _drop_database(url: str, dbname: str) -> None:
    with psycopg.connect(db.with_database(url, "postgres"), autocommit=True) as conn:
        conn.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                     (dbname,))
        conn.execute(pgsql.SQL("DROP DATABASE IF EXISTS {}").format(pgsql.Identifier(dbname)))


def test_migration_003_adds_cost_columns_and_keeps_rows(agent_db_url, tmp_path, monkeypatch):
    monkeypatch.setenv("RAAS_LOG_DIR", str(tmp_path / "logs"))
    name = os.environ.get("RAAS_AGENT_TEST_DB", "raas_agent_test") + "_mig"
    old = tmp_path / "migrations"
    old.mkdir()
    for stem in ("001_index", "002_audit"):
        shutil.copy(db.MIGRATIONS / f"{stem}.sql", old / f"{stem}.sql")
    url = db.create_database(name, drop=True, url=agent_db_url)
    try:
        real = db.MIGRATIONS
        monkeypatch.setattr(db, "MIGRATIONS", old)
        assert db.migrate(url) == ["001_index", "002_audit"]
        cid = audit.begin_call(run_id=audit.new_run_id(), step=1, tool_call_index=0, user_id="u005", tool="run_sql",
                               args={"sql": "SELECT 1"}, url=url)
        with pytest.raises(audit.AuditUnavailable):
            audit.finish_call(cid, status="completed", decision="allowed", row_count=1, url=url)
        monkeypatch.setattr(db, "MIGRATIONS", real)
        assert db.migrate(url) == ["003_audit_cost", "004_s4_hnsw_m32_lexeme_df", "005_embedding_dim"]
        with psycopg.connect(url) as conn:
            cols = dict(conn.execute(
                "SELECT column_name, data_type FROM information_schema.columns"
                " WHERE table_schema = 'audit' AND table_name = 'tool_calls'"
                " AND column_name IN ('plan_cost', 'plan_cost_capped', 'cost_sqlstate')").fetchall())
            row = conn.execute("SELECT status, plan_cost, plan_cost_capped, cost_sqlstate FROM audit.tool_calls"
                               " WHERE call_id = %s", (uuid.UUID(cid),)).fetchone()
        assert cols == {"plan_cost": "double precision", "plan_cost_capped": "double precision", "cost_sqlstate": "text"}
        assert row == ("started", None, None, None)
        assert audit.finish_call(cid, status="completed", decision="allowed", row_count=1, url=url) is True
        assert db.migrate(url) == []
    finally:
        _drop_database(agent_db_url, name)


# --- AC-16: the margins hold through all five layers ----------------------------------------------------
@pytest.mark.parametrize("who", ["leadership", "sales_na"])
def test_original_refused_and_rewrite_allowed_with_margin(biz_db, sample_users, who):
    original = sql_exec.run_sql(ORIGINAL, sample_users[who], url=biz_db)
    rewrite = sql_exec.run_sql(REWRITE, sample_users[who], url=biz_db)
    assert original["decision"] == "too_expensive" and original["cost"]["capped"] >= M * LIMIT
    assert rewrite["decision"] == "allowed" and rewrite["cost"]["capped"] <= LIMIT / M


# --- AC-17: the original reads the repeated table three times, the rewrite once ---------------------------
def _nodes(plan: dict | list):
    if isinstance(plan, list):
        plan = plan[0]
    stack = [plan["Plan"] if "Plan" in plan and "Node Type" not in plan else plan]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.get("Plans") or [])


@pytest.mark.parametrize("who", ["leadership", "sales_na"])
def test_repeated_table_scans(biz_db, sample_users, who):
    original = sql_exec.estimate(ORIGINAL, sample_users[who], url=biz_db)
    rewrite = sql_exec.estimate(REWRITE, sample_users[who], url=biz_db)
    assert cal.relation_scans(original.plan)[REPEATED_TABLE] >= 3
    assert cal.relation_scans(rewrite.plan)[REPEATED_TABLE] == 1
    if SUMMARY["test_pair"] == "OL":
        assert any(n["Node Type"] == "Bitmap Index Scan" and "Relation Name" not in n for n in _nodes(original.plan))


# --- AC-18: the rewrite returns exactly the original's rows ---------------------------------------------
def _proof_run(sql: str, user: str, url: str) -> sql_exec.ExecResult:
    return sql_exec.execute(sql, user, url=url, row_cap=PROOF_CAP, timeout_ms=PROOF_TIMEOUT_MS,
                            server_timeout_ms=PROOF_TIMEOUT_MS)


@pytest.mark.slow
@pytest.mark.parametrize("who", ["leadership", "sales_na"])
def test_rewrite_returns_the_same_rows_as_original(biz_db, sample_users, spy, who):
    user = sample_users[who]
    assert sql_guard.parse_check(PROOF).allowed
    visible = _proof_run(f"SELECT count(*) FROM biz.{REPEATED_TABLE}", user, biz_db).rows[0][0]
    original, rewrite = _proof_run(ORIGINAL, user, biz_db), _proof_run(REWRITE, user, biz_db)
    for res in (original, rewrite):
        assert (res.decision, res.truncated, len(res.rows)) == ("allowed", False, visible)
    counts = Counter(map(tuple, original.rows))
    assert counts == Counter(map(tuple, rewrite.rows))
    diff = _proof_run(PROOF, user, biz_db)
    assert (diff.decision, diff.rows) == ("allowed", [])
    assert sum(ORIGINAL in s for s in spy) == 2
    col = original.columns.index("delivered_at")
    assert any(row[col] is None for row in original.rows)
    assert any(n >= 2 and None in t for t, n in counts.items())
    assert any(n >= 2 and None not in t for t, n in counts.items())
    assert ("NOT" + " IN") not in Path(__file__).read_text()


# --- AC-19: the statement timeout stays the backstop ----------------------------------------------------
def test_sleep_is_cheap_and_still_cancelled_by_the_timeout(biz_db, sample_users):
    t0 = time.perf_counter()
    res = sql_exec.execute("SELECT pg_sleep(10)", sample_users["sales_na"], url=biz_db, cost_limit=LIMIT)
    elapsed = time.perf_counter() - t0
    assert (res.decision, res.sqlstate) == ("invalid", "57014") and elapsed < 4.5
    assert res.plan_cost_capped is not None and res.plan_cost_capped < LIMIT


def test_recursive_is_cheap_and_still_cancelled_by_the_timeout(biz_db, sample_users):
    t0 = time.perf_counter()
    res = sql_exec.run_sql(RECURSIVE, sample_users["sales_na"], url=biz_db)
    elapsed = time.perf_counter() - t0
    assert (res["decision"], res["sqlstate"]) == ("invalid", "57014") and elapsed < 4.5
    assert res["cost"]["capped"] < res["cost"]["limit"] == LIMIT
