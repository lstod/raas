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
