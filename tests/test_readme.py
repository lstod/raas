"""The README's answer-quality figures are the committed baseline's means; the Q2 rows match their evidence, and
the 10x attribution row is formatted from `docs/evidence/attrib-10x.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_answer_quality_row_matches_the_baseline():
    baseline = json.loads((ROOT / "eval" / "baseline.json").read_text())
    row = next(line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith("| Answer quality"))
    for metric in ("judge_correct", "judge_faithful", "refusal_accuracy", "raw_citation_validity",
                   "citation_precision"):
        assert f"{baseline['metrics'][metric]['mean']:.3f}" in row, metric
    jc = baseline["metrics"]["judge_correct"]
    assert f"({jc['min']:.3f} to {jc['max']:.3f})" in row


def _plan_ruling_sentence(ev: dict, ruling: dict) -> str:
    scale, cell_id = ruling["cell"].split("/", 1)
    setting = cell_id.split(".")[0]
    ef = setting.split("-")[1]
    other = "10x" if scale == "1x" else "1x"
    assert ev["cells"][f"{other}/{cell_id}"]["plan_check"]["n_hnsw"] == 90
    db = "raas" if scale == "1x" else "raas_10x"
    chunks = ev["snapshot"]["before"]["databases"][db]["chunks"]
    return (f"At {scale}, `ef_search` {ef} makes Postgres choose an exact scan over the HNSW index ({chunks:,} "
            f"chunks), so {setting}'s {scale} figures are exact-search figures; at {other} it uses the index. "
            f"Shipping `ef_search` {ef} would switch an index this size to exact search.")


def test_attrib_row_matches_evidence():
    ev = json.loads((ROOT / "docs" / "evidence" / "attrib-10x.json").read_text())
    a, bar = ev["answer"], ev["bar"]
    lines = (ROOT / "README.md").read_text().splitlines()
    row = next(line for line in lines if line.startswith("| 10x attribution and tuning"))
    assert lines.index(row) == next(i for i, line in enumerate(lines) if line.startswith("| 10x data")) + 1
    assert row.endswith("| [attrib-10x.json](docs/evidence/attrib-10x.json) |")

    cells = ev["cells"]
    n = cells["1x/S0.hybrid"]["metrics"]["n_answerable"]
    rc = a["recall_change"]
    r1, r10 = (cells[f"{s}/S0.hybrid"]["metrics"]["gold_recall_at_8"] for s in ("1x", "10x"))
    assert f"from {r1:.3f} ({rc['from']} of {n} questions) at 1x to {r10:.3f} ({rc['to']} of {n}) at 10x" in row
    spread10 = bar["spreads"]["spread10"]
    assert a["recall_primary"] == "no single candidate"
    hnsw = next(r for r in a["attribution_table"] if r["row"] == "hnsw_settings")
    top = max((r for r in a["attribution_table"] if r["recall_effect"] and r["row"] != "unexplained"),
              key=lambda r: r["recall_effect"]["contribution"])
    assert top is hnsw
    assert (f"No single candidate explains the drop: the largest, the HNSW settings, accounts for "
            f"{hnsw['recall_effect']['contribution']} questions, not above the 10x spread of {spread10}.") in row
    s10 = {r["setting"]: r for r in a["settings_at_10x"]}
    assert f"HNSW-vs-exact overlap@40 at 10x is {s10['S0']['ann_overlap_at_40']:.3f}." in row

    p = a["p95_change"]
    assert p["load_gated"]
    assert f"Load-gated S0 p95 (5 warm repeats) rose from {p['1x_ms']:.1f} to {p['10x_ms']:.1f} ms" in row
    assert a["p95_primary"].startswith("keyword_sql ")
    kw = next(r for r in a["attribution_table"] if r["row"] == "keyword_ranker")["p95"]
    assert f"keyword ranker's SQL, including its ACL predicate ({kw['contribution']:.1f} ms)" in row
    assert (f"Query embedding and recheck take {a['embedding_tail_share']['10x'] * 100:.1f}% and "
            f"{a['recheck_tail_share']['10x'] * 100:.1f}% of slow-call time at 10x.") in row

    def fig(s):
        return f"{s10[s]['gold_recall_at_8']:.3f} and {s10[s]['p95_ms']:.1f} ms"
    assert (f"S0 {fig('S0')}, S1-200 {fig('S1-200')}, S1-400 {fig('S1-400')}, S2 {fig('S2')}, exact search "
            f"{s10['X']['gold_recall_at_8']:.3f} with p95 {s10['X']['p95_ms']}; keyword settings S3 {fig('S3')}, "
            f"S4 {fig('S4')}.") in row
    assert cells["10x/X.hybrid"]["latency_status"] == "unconfirmed"
    assert ("The exact-search latency at 10x (X.hybrid) could not be confirmed under the load gate, so exact "
            "search as the reference holds for recall but not for 10x latency.") in row

    cal = ev["calibration"]
    assert [r["cell"] for r in ev["rulings"] if r["check"] == "calibration"] == [None]
    assert cal["note"] == next(r["note"] for r in ev["rulings"] if r["check"] == "calibration")
    allowance = ev["preregistration"]["load_gate"]["thresholds"]["own_allowance_query"]
    assert cal["exceeds_allowance"] and cal["own_load_1m"] > allowance == cal["allowance_query"]
    x_windows = set(cells["10x/X.hybrid"]["window_ids"])
    assert x_windows and all(not w["valid"] for w in ev["windows"] if w["id"] in x_windows)
    assert (f"The load gate's own-load allowance ({allowance}) proved too small: calibration measured "
            f"{cal['own_load_1m']:.2f}, so some timing windows were discarded and the 10x exact-search p95 stayed "
            "unconfirmed. The allowance was not raised after seeing results.") in row

    assert a["shipped"] == ev["decision"]["shipped"] == "none"
    gains = [bar[s]["clauses"]["gain10"]["value"]["gain"] for s in ("S1-200", "S1-400", "S2")]
    assert all(bar[s]["result"] == "fail" and "gain10" in bar[s]["failing"] for s in ("S1-200", "S1-400", "S2"))
    assert (f"Nothing shipped: S1-200, S1-400 and S2 gained {gains[0]}, {gains[1]} and {gains[2]} questions at "
            f"10x, none above the spread of {spread10}.") in row
    assert a["bar_results"]["S4"] == bar["S4"]["result"] == "pass"
    assert (f"passed the bar with a 10x gain of {bar['S4']['clauses']['gain10']['value']['gain']}, but S3 and S4 "
            "are report-only by the pre-registered rule; S4 is the recommended next step.") in row
    assert "IDF keyword ranker reverted on 2026-12-06" in a["s3_history"]
    assert "like the IDF keyword ranker reverted on 2026-12-06." in row

    rulings = [r for r in ev.get("rulings") or [] if r["check"] == "plan_check"]
    assert [r["cell"] for r in rulings] == ["1x/S1-400.hybrid"]
    for r in rulings:
        assert ev["cells"][r["cell"]]["search_used"] == "exact_by_planner"
        assert _plan_ruling_sentence(ev, r) in row
    assert a["tuning_set_disclosure"] in row


def readme_row(prefix: str) -> str:
    return next(line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith(f"| {prefix}"))


def test_failure_breakdown_row_matches_its_evidence():
    data = json.loads((ROOT / "docs" / "evidence" / "failure-breakdown.json").read_text())
    row = readme_row("Failure breakdown (3 baseline runs)")
    assert "(docs/evidence/failure-breakdown.json)" in row
    jc = data["pooled"]["judge_correct"]
    assert f"{jc['failures']} judge-correct failures" in row
    assert f"{jc['by_cause']['retrieval_miss_outside_top40']} had no chunk" in row
    assert f"({data['recommendation']['buckets']['second_hop_retrieval']['count']} bridge failures" in row


def test_ab_row_states_the_result_and_links_both_evidence_files():
    data = json.loads((ROOT / "docs" / "evidence" / "second-hop-ab.json").read_text())
    row = readme_row("Second-hop retrieval A/B (pre-registered)")
    assert data["result"] in ("pass", "fail") and f"Result `{data['result']}`" in row
    assert "(docs/evidence/second-hop-ab.json)" in row and "(docs/evidence/failure-breakdown.json)" in row
    ci, allr = data["unfaithful"]["changed_input"], data["unfaithful"]["all_rows"]
    assert f"C {ci['C']}, T {ci['T']} (gated" in row and f"C {allr['C']}, T {allr['T']} (reported" in row
    held, ev = data["precheck"]["heldout"], data["precheck"]["eval_set_extraction"]
    assert f"extracted {held['intermediate_extracted_rate']:.3f}, kept after filter and cap {held['intermediate_kept_rate']:.3f}" in row
    assert f"extracted {ev['extracted_rate']:.3f}, kept {ev['kept_rate']:.3f}" in row
    assert held["note"] in row and data["tuning_note"] in row
    assert "CI's retrieval eval scores the merged list" in row
