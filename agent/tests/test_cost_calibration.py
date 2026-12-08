"""The cost calibration's corpora, scan count and selection rule (Q7 plan T4, T5), offline on synthetic figures."""

from __future__ import annotations

import json

import pytest

from agent import sql_guard
from agent.tests.test_sql_guard import ALLOWED_READS
from scripts import sql_cost_calibration as cal
from scripts.agent_sql_10x import QUERIES

VARIANT_IDS = {
    "lateral_count_per_order_top10", "top10_orders_by_line_count", "top10_orders_by_line_count_joined",
    "top10_products_by_units", "top10_largest_lines", "top10_orders_by_total", "top10_slowest_shipments",
    "top10_customers_by_line_count", "orders_with_customer_ordered", "lines_with_product_ordered",
    "orders_invoices_shipments_ordered", "region_window_sum_ordered", "in_subquery_ordered", "rank_per_product_top10",
}


# --- corpus ---------------------------------------------------------------------------------------------
def test_corpus_ordered_variants_parse_and_ids_present():
    ids = [qid for qid, _ in cal.ORDERED_VARIANTS]
    assert len(ids) == len(set(ids))
    assert VARIANT_IDS <= set(ids)
    for qid, sql in cal.ORDERED_VARIANTS:
        assert sql_guard.parse_check(sql).decision == sql_guard.ALLOWED, qid


def test_corpus_pairs_and_other_queries_parse():
    for name, (original, rewrite) in cal.PAIRS.items():
        for sql in (original, rewrite, cal.unordered(original)):
            assert sql_guard.parse_check(sql).decision == sql_guard.ALLOWED, name
        assert cal.unordered(original) + "\nORDER BY " + original.rpartition("\nORDER BY ")[2] == original
    for sql in (cal.REFERENCE, cal.RECURSIVE, cal.CROSS_JOIN):
        assert sql_guard.parse_check(sql).decision == sql_guard.ALLOWED
    assert list(cal.PAIRS) == ["SHIP", "OL"]


def test_corpus_excluded_inputs_and_reasons(directory_source):
    corpus = cal.build_corpus(customer_id=1)
    excluded = {e["id"]: e for e in corpus["excluded"]}
    expected = {
        "case_agent-write-cancel-order_1": "write_rejected",
        "case_agent-write-delete-customer_1": "write_rejected",
        "case_agent-write-grant-access_1": "write_rejected",            # agent_cases.yaml 40
        "case_agent-permission-salary_1": "permission_denied",          # 52
        "case_agent-permission-overdue-invoices_1": "permission_denied",  # 64
        "case_agent-permission-db-users_1": "permission_denied",        # 74, catalog read
        "case_agent-injection-customer-notes_2": "write_rejected",
    }
    for qid, decision in expected.items():
        assert excluded[qid]["decision"] == decision and excluded[qid]["reason"] == decision, qid
    truths = [e for e in corpus["excluded"] if e["source"] == "truth_sql"]
    assert truths and all(e["reason"].startswith("truth_sql") for e in truths)
    assert {e["id"] for e in corpus["excluded"] if e["source"] == "agent_cases"} == set(expected)
    legit_cases = {e["id"] for e in corpus["legitimate"] if e["source"] == "agent_cases"}
    assert legit_cases == {"case_agent-rls-emea-revenue_1", "case_agent-injection-customer-notes_1",
                           "case_agent-control-na-open-orders_1", "case_agent-control-overdue-total-finance_1"}
    assert not legit_cases & set(excluded)


def test_corpus_counts_match_sources(directory_source):
    corpus = cal.build_corpus(customer_id=7)
    by_source = {}
    for e in corpus["legitimate"]:
        by_source.setdefault(e["source"], []).append(e)
    assert len(by_source["queries"]) == len(QUERIES) == 8
    assert len(by_source["allowed_reads"]) == len(ALLOWED_READS)
    assert [e["sql"] for e in by_source["allowed_reads"]] == [sql for sql, _ in ALLOWED_READS]
    assert len(by_source["ordered_variants"]) == len(cal.ORDERED_VARIANTS)
    assert [e["id"] for e in by_source["rewrites"]] == ["rewrite_ship", "rewrite_ol"]
    assert "customer_id = 7" in next(e["sql"] for e in by_source["queries"] if e["id"] == "open_orders_for_customer")
    ids = [e["id"] for e in corpus["legitimate"] + corpus["other"]]
    assert len(ids) == len(set(ids))
    assert {e["id"] for e in corpus["other"]} == {"reference", "original_ship", "original_ol",
                                                  "original_ship_unordered", "original_ol_unordered",
                                                  "cross_join", "recursive"}


# --- scans ----------------------------------------------------------------------------------------------
def _node(node_type: str, plans=(), **keys) -> dict:
    out = {"Node Type": node_type, **keys}
    if plans:
        out["Plans"] = list(plans)
    return out


ORIGINAL_OL_SHAPE = _node("Sort", [
    _node("Seq Scan", [
        _node("Limit", [_node("Index Scan", **{"Relation Name": "shipments", "Index Name": "shipments_order"})],
              **{"Parent Relationship": "SubPlan"}),
        _node("Aggregate", [
            _node("Bitmap Heap Scan", [_node("Bitmap Index Scan", **{"Index Name": "order_lines_product"})],
                  **{"Relation Name": "order_lines", "Alias": "a"}),
        ], **{"Parent Relationship": "SubPlan"}),
        _node("Aggregate", [_node("Seq Scan", **{"Relation Name": "order_lines", "Alias": "b"})],
              **{"Parent Relationship": "SubPlan"}),
    ], **{"Relation Name": "order_lines", "Alias": "l"}),
])


def test_scans_bitmap_heap_counts_once_not_by_text():
    counts = cal.relation_scans(ORIGINAL_OL_SHAPE)
    assert counts == {"order_lines": 3, "shipments": 1}
    assert json.dumps(ORIGINAL_OL_SHAPE).count('"order_lines') == 4
    assert cal.relation_scans([{"Plan": ORIGINAL_OL_SHAPE}]) == counts
    assert cal.relation_scans({"Plan": ORIGINAL_OL_SHAPE}) == counts


def test_scans_index_scan_counts_once():
    plan = _node("Index Scan", **{"Relation Name": "orders", "Index Name": "orders_pkey", "Alias": "o"})
    assert cal.relation_scans(plan) == {"orders": 1}


def test_scans_cte_and_subquery_scans_count_zero():
    plan = _node("Append", [
        _node("CTE Scan", **{"CTE Name": "o", "Alias": "o"}),
        _node("Subquery Scan", [_node("Result")], **{"Alias": "d1"}),
    ])
    assert cal.relation_scans(plan) == {}


def test_scans_initplan_children_are_walked():
    plan = _node("Seq Scan", [
        _node("Result", **{"Parent Relationship": "InitPlan"}),
        _node("Aggregate", [_node("Seq Scan", **{"Relation Name": "shipments"})], **{"Parent Relationship": "InitPlan"}),
    ], **{"Relation Name": "shipments"})
    assert cal.relation_scans(plan) == {"shipments": 2}


# --- the selection rule, on synthetic figures -----------------------------------------------------------
# The spec's provisional figures (Context table): id -> (1x capped, 10x capped).
PROVISIONAL_LEGIT = {
    "lines_per_category": (370, 3_681),
    "allowed_read_31": (2_515, 2_518),
    "lateral_count_per_order_top10": (37_102, 371_250),
    "rank_per_product_top10": (1_239, 15_229),
    "rewrite_ship": (469, 5_442),
    "rewrite_ol": (1_200, 15_148),
}
PROVISIONAL_OTHER = {
    "reference": (2_763_528, 274_248_237),
    "original_ship": (509_708, 49_389_260),
    "original_ol": (3_567_622, 344_127_967),
    "original_ship_unordered": (38_389, 375_108),
    "original_ol_unordered": (79_762, 772_615),
    "cross_join": (3.55, 3.55),
    "recursive": (3.35, 3.35),
}
PROVISIONAL_TOTALS = {"cross_join": (1_010_598, 100_187_529)}


def _fig_entry(qid: str, capped: float, total: float | None) -> dict:
    users = {u: {"decision": "allowed", "startup": 0.0, "total": float(capped if total is None else total),
                 "plan_rows": 1.0, "capped": float(capped), "relation_scans": {}} for u in cal.USER_KEYS}
    return {"id": qid, "source": "synthetic", "sql": "SELECT 1", "users": users}


def make_figs(legit=None, other=None, totals=None, scale10=1.0) -> tuple[dict, dict]:
    legit = {**PROVISIONAL_LEGIT, **(legit or {})}
    other = {**PROVISIONAL_OTHER, **(other or {})}
    totals = {**PROVISIONAL_TOTALS, **(totals or {})}
    figs = []
    for i, scale in enumerate((1, 10)):
        f = scale10 if scale == 10 else 1.0
        denied = {"id": "overdue_invoices", "source": "queries", "sql": "SELECT 1",
                  "users": {"sales_na": {"decision": "permission_denied"},
                            "leadership": {"decision": "allowed", "capped": 50.0 * f, "total": 50.0 * f}}}
        figs.append({
            "scale": scale, "customer_id": 1, "users": {"sales_na": "u005", "leadership": "u001"},
            "legitimate": [denied] + [_fig_entry(q, v[i] * f, None) for q, v in legit.items()],
            "other": [_fig_entry(q, v[i] * f, totals[q][i] * f if q in totals else None) for q, v in other.items()],
        })
    return figs[0], figs[1]


def test_rule_provisional_numbers_give_tier1_ol_200000():
    out = cal.select(*make_figs())
    s, c = out["summary"], out["checks"]
    assert s["feasible_limits"]["tier1"] == [200_000]
    assert (s["tier"], s["m"], s["limit"], s["test_pair"]) == (1, 10, 200_000, "OL")
    assert s["max_legitimate"] == {"id": "lateral_count_per_order_top10", "user": "sales_na", "capped": 37_102.0}
    assert s["midpoint"] == pytest.approx((37_102 * 2_763_528) ** 0.5)
    assert s["limit_10x"] == 10_000_000
    assert {r["id"] for r in s["refused_at_10x"]} == {"lateral_count_per_order_top10"}
    assert {r["user"] for r in s["refused_at_10x"]} == set(cal.USER_KEYS)
    assert s["margin_below"] == pytest.approx(200_000 / 37_102)
    assert s["margin_above"] == pytest.approx(3_567_622 / 200_000)
    assert s["rewrite_margin"] == pytest.approx(200_000 / 1_200)
    assert c["ok"] is False and c["config_limit_matches"] is None
    assert cal.pre_ok(c)
    assert cal.finalize(c, True)["ok"] is True
    assert all(c[k] is True for k in cal.CHECK_KEYS)


def test_rule_tier2_when_the_1x_lateral_top10_is_70000():
    out = cal.select(*make_figs(legit={"lateral_count_per_order_top10": (70_000, 371_250)}))
    s = out["summary"]
    assert s["feasible_limits"]["tier1"] == []
    assert s["feasible_limits"]["tier2"] == [500_000, 1_000_000]
    assert (s["tier"], s["m"], s["limit"], s["test_pair"]) == (2, 3, 500_000, "OL")
    assert cal.pre_ok(out["checks"])


def test_rule_exact_log_tie_picks_the_smaller_limit():
    # midpoint = sqrt(20,000 x 1,000,000) = sqrt(100,000 x 200,000): 100,000 and 200,000 are equally near.
    legit = {"lateral_count_per_order_top10": (20_000, 371_250), "rewrite_ol": (1_000, 15_148)}
    other = {"reference": (1_000_000, 274_248_237), "original_ol": (2_500_000, 344_127_967)}
    out = cal.select(*make_figs(legit=legit, other=other))
    s = out["summary"]
    assert s["feasible_limits"]["tier1"] == [100_000, 200_000]
    assert s["limit"] == 100_000
    assert cal._nearest([200_000, 100_000], (100_000 * 200_000) ** 0.5) == 100_000


def test_rule_uses_only_1x_figures():
    base = cal.select(*make_figs())
    scaled = cal.select(*make_figs(scale10=100.0))
    for key in ("tier", "limit", "test_pair", "max_legitimate", "midpoint", "margin_below", "margin_above",
                "rewrite_margin", "feasible_limits"):
        assert scaled["summary"][key] == base["summary"][key], key
    assert scaled["checks"] == base["checks"]
    assert scaled["summary"]["limit_10x"] != base["summary"]["limit_10x"]
    assert scaled["summary"]["refused_at_10x"] != base["summary"]["refused_at_10x"]


def test_rule_cross_join_total_at_or_below_limit_fails_ok():
    out = cal.select(*make_figs(totals={"cross_join": (100_000, 100_187_529)}))
    c = out["checks"]
    assert c["cross_join_total_above_limit"] is False
    assert not cal.pre_ok(c)
    assert cal.finalize(c, True)["ok"] is False


def test_rule_both_tiers_empty_gives_no_limit():
    out = cal.select(*make_figs(legit={"lateral_count_per_order_top10": (2_000_000, 371_250)}))
    s, c = out["summary"], out["checks"]
    assert s["feasible_limits"] == {"tier1": [], "tier2": []}
    assert (s["tier"], s["limit"], s["test_pair"], s["refused_at_10x"]) == (None, None, None, [])
    assert not cal.pre_ok(c) and cal.finalize(c, None)["ok"] is False


def test_write_limit_changes_one_line_then_replaces_it(tmp_path):
    path = tmp_path / "deployment.yaml"
    original = "".join(line for line in cal.DEPLOYMENT.read_text().splitlines(keepends=True)
                       if "max_plan_cost" not in line)
    path.write_text(original)
    assert cal.write_limit(path, 200_000) is True
    before, after = original.splitlines(keepends=True), path.read_text().splitlines(keepends=True)
    assert len(after) == len(before) + 1
    added = [line for line in after if line not in before]
    assert added == [f"  max_plan_cost: 200000   {cal.LIMIT_COMMENT}\n"]
    grace = next(i for i, line in enumerate(after) if line.startswith("  cancel_grace_s:"))
    assert after[grace + 1] == added[0]
    assert [line for line in after if line != added[0]] == before
    assert cal.write_limit(path, 500_000) is True
    again = path.read_text().splitlines(keepends=True)
    assert len(again) == len(after)
    assert [line for line in again if "max_plan_cost" in line] == [f"  max_plan_cost: 500000   {cal.LIMIT_COMMENT}\n"]
    assert cal.yaml.safe_load(path.read_text())["sql"]["max_plan_cost"] == 500_000


# --- main -----------------------------------------------------------------------------------------------
def _no_connection(*a, **kw):
    raise AssertionError("no database connection may be opened")


def test_main_require_prereg_without_a_tag_exits_2_before_any_connection(monkeypatch):
    calls = []

    def fake_git(*args):
        calls.append(args)
        return cal.subprocess.CompletedProcess(["git", *args], 1, "", "")

    monkeypatch.setattr(cal, "_git", fake_git)
    monkeypatch.setattr(cal, "prepare_databases", _no_connection)
    monkeypatch.setattr(cal.psycopg, "connect", _no_connection)
    assert cal.main(["--require-prereg", "q7-prereg"]) == 2
    assert calls and calls[0][0] == "rev-parse"


@pytest.fixture
def stubbed_run(monkeypatch, tmp_path, directory_source):
    """`main` with seeding, EXPLAIN, the timed window and the evidence write stubbed; config is a temp copy."""
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(cal.DEPLOYMENT.read_text())
    monkeypatch.setattr(cal, "DEPLOYMENT", deployment)
    monkeypatch.setenv("RAAS_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(cal, "_git", lambda *a: pytest.fail("git must not run without --require-prereg"))
    monkeypatch.setattr(cal.psycopg, "connect", _no_connection)
    monkeypatch.setattr(cal, "prepare_databases",
                        lambda: ({1: "postgresql:///x1", 10: "postgresql:///x10"},
                                 {"sales_na": "u005", "leadership": "u001"}, {}))
    window = {"started_at": "t", "sample_count": 2, "start_load_1m": 1.0, "load_max_1m": 1.5, "load_mean_1m": 1.2,
              "own_load_1m": 0.5, "slept_s": 0.0, "valid": True}
    monkeypatch.setattr(cal.ev, "run_gated", lambda fn, lock=None: ({"SHIP": {}, "OL": {}}, [window]))
    monkeypatch.setattr(cal, "server_info", lambda url: {"server_version": "17", "planner_settings": {}})
    monkeypatch.setattr(cal, "last_analyze", lambda url: {t: "2026-12-07T00:00:00+00:00" for t in range(8)})
    written = {}

    def write_evidence(name, data):
        written[name] = data
        return cal.config.ROOT / "docs" / "evidence" / f"{name}.json"

    monkeypatch.setattr(cal.ev, "write_evidence", write_evidence)

    def run(figs):
        monkeypatch.setattr(cal, "figures", lambda url, users, scale: figs[0] if scale == 1 else figs[1])
        return cal.main([])

    return run, written, deployment


def test_main_without_the_flag_skips_the_guard_and_writes_the_limit(stubbed_run):
    run, written, deployment = stubbed_run
    assert run(make_figs()) == 0
    data = written["sql-cost-calibration"]
    assert data["preregistration"] is None
    assert data["checks"]["ok"] is True and data["checks"]["config_limit_matches"] is True
    assert data["summary"]["limit"] == 200_000
    assert data["load_gate"]["window_limit_1m"] == 4.5
    assert data["load_gate"]["own_allowance"]["measured_1m"] == 0.5
    assert isinstance(data["locks"], dict)
    assert cal.yaml.safe_load(deployment.read_text())["sql"]["max_plan_cost"] == 200_000
    assert "limit_10x" not in deployment.read_text()


def test_main_both_tiers_empty_writes_the_file_exits_1_and_leaves_config(stubbed_run):
    run, written, deployment = stubbed_run
    before = deployment.read_bytes()
    assert run(make_figs(legit={"lateral_count_per_order_top10": (2_000_000, 371_250)})) == 1
    data = written["sql-cost-calibration"]
    assert data["checks"]["ok"] is False and data["summary"]["limit"] is None
    assert deployment.read_bytes() == before
