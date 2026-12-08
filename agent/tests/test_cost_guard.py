"""The `run_sql` cost layer (q7 spec AC-2 to AC-19): mechanics, what the model and the audit see, and the proof
that a nested query reading one large table three times and its single-read rewrite return the same rows."""

from __future__ import annotations

import copy
import json
import threading
import uuid

import psycopg
import pytest
import yaml
from psycopg import errors
from psycopg import sql as pgsql

from agent import sql_exec, tools
from app import audit, config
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
