"""The README's answer-quality figures are the committed baseline's means; the Q2 rows match their evidence, the
10x attribution row is formatted from `docs/evidence/attrib-10x.json`, and the S4 ship row (with, while S4 ships,
the `docs/design.md` paragraph) from `docs/evidence/s4-ship.json`; the embedder A/B row matches
`docs/evidence/embedder-ab.json` and the `ef_search` row `docs/evidence/efsearch.json`."""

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


S4_DEVIATION = ("After the pre-registration tag, and before any latency figure was computed, a gate-keeper ruling "
                "corrected the latency windows' generic-plan check to count only statements with parameters; the "
                "first 10x window's {n} attempts were superseded, every window reported here ran under the corrected "
                "rule, and a duplicate launch of the windows, stopped without adding a record, is recorded in the "
                "evidence.")
S4_RELEASE_FAILED = "passed the Q8 bar, failed the release gate"
S4_ROW_DISCLOSURES = ("tuning_set", "winners_curse", "s3_alone", "global_df", "first_with_second_hop")


def _and(values) -> str:
    values = [str(v) for v in values]
    return f"{', '.join(values[:-1])} and {values[-1]}"


def test_s4_row_matches_evidence():
    ev = json.loads((ROOT / "docs" / "evidence" / "s4-ship.json").read_text())
    lines = (ROOT / "README.md").read_text().splitlines()
    row = readme_row("S4 ship decision (pre-registered)")
    assert lines.index(row) == lines.index(readme_row("Second-hop retrieval A/B (pre-registered)")) + 1
    assert row.endswith("| [s4-ship.json](docs/evidence/s4-ship.json) |")
    fig, fb, recall = ev["answer"]["figures"], ev["free_bar"], ev["recall"]

    assert ev["result"] == fig["result"] and f"Result `{ev['result']}` on the bar tagged `{ev['prereg_tag']}`" in row
    if fb["failing"]:
        assert all(name in row for name in fb["failing"])
    else:
        assert fb["result"] == "pass" and "passed all six free-bar clauses" in row
        assert ("and the paid bar." in row) == (ev["paid"].get("result") == "pass")

    r = fig["recall10"]
    assert (f"A {r['med_A']}, B {r['med_B']}, a gain of {r['gain10']} against a main-build spread of "
            f"{r['spread10_A']} (B's spread {r['spread10_B']})") in row
    p = fig["p95_10x"]
    assert f"10x p95 latency (median of 3 paired load-gated windows): A {p['med_A']} ms, B {p['med_B']} ms" in row
    n_q = len(recall["raas_q8_a_10x_1"]["per_question"])
    fired = {arm: _and(round(x * n_q) for x in rates) for arm, rates in fig["fired_rate_10x"].items()}
    assert f"the second hop fired on {fired['A']} of {n_q} questions for A and {fired['B']} for B" in row
    h, nm = fig["hard_1x"], fig["normal_1x"]
    assert (f"hard questions fully recalled: A {h['med_A']}, B {h['med_B']} (medians); normal: A {nm['med_A']}, "
            f"B {nm['med_B']}") in row

    leaks = fig["leaks"]
    assert not leaks["leak_rate_nonzero"] and not any(v for s in leaks["served_leaks"].values() for v in s.values())
    assert f"Leaks: 0 in all {len(recall)} recall passes and every latency window" in row
    lk = ev["paid"]["leak_full"]
    assert (f"the full leak sweep on an S4 1x build found {lk['leaks']} leaks, {lk['filter_mismatches']} filter "
            f"mismatches and {lk['recheck_failures']} recheck failures") in row

    md = fig["paid"]["must_not_drop"]

    def paid(key: str) -> str:
        return f"{md[key]['mean_A']:.3f} and {md[key]['mean_B']:.3f} ({md[key]['tolerance']:.3f})"
    assert (f"judge-correct {paid('D1')}, refusal accuracy {paid('D2')}, faithfulness {paid('D3')}") in row
    counted = [x for x in ev["paid"]["runs"] if x["counted"]]
    assert len(counted) == 6 and all(x["permission_denied"] == {"n": 8, "refused": 8} for x in counted)
    assert "permission-denied questions refused 8 of 8 in every run" in row
    flags = "flags a rule" if fig["paid"]["gate_preview_paid_any_fail"] else "flags no rule"
    assert f"the report-only gate preview {flags}" in row
    spend = ev["spend"]
    assert f"Spend USD {spend['total_usd']:.2f} (planned {spend['planned_usd']:.2f})." in row
    if spend["foreign"]["usd"]:
        assert f"USD {spend['foreign']['usd']:.2f}" in row and "foreign" in row

    b = fig["builds"]

    def build(key: str) -> str:
        return f"{b[key]['indexer_s_median']:.1f} s and {b[key]['index_mb_median']:.1f} MB"
    assert (f"1x A {build('A_1x')}, B {build('B_1x')}; 10x A {build('A_10x')}, B {build('B_10x')}.") in row
    c = fig["ci_fit"]
    assert (f"Projected CI gate job {c['projected_ci_s']:.1f} s (limit {c['limit_ci_s']:,.0f} s) and baseline job "
            f"{c['projected_baseline_s']:.1f} s (limit {c['limit_baseline_s']:,.0f} s).") in row
    if fig["non_hnsw_cells"]:
        assert all(cell in row for cell in fig["non_hnsw_cells"])
    else:
        assert all(rec[a]["search_used"] == "hnsw" for rec in ev["latency"].values() for a in ("A", "B"))
        assert "Every latency window's vector search used the HNSW index." in row

    def counts(scale: str) -> str:
        return ", ".join(str(recall[f"raas_q8_b_{scale}_{n}"]["keyword_empty"]["n"]) for n in (1, 2, 3))
    keyword_empty = (f"The keyword ranker returned nothing and the vector ranker alone served {counts('10x')} of 90 "
                     f"questions on the three S4 10x builds and {counts('1x')} on the three S4 1x builds "
                     "(df0_blocks_fallback).")
    assert keyword_empty == ev["answer"]["keyword_empty"] and keyword_empty in ev["answer"]["text"]
    assert keyword_empty in row

    dev = ev["deviations"][0]
    superseded = ev["latency_superseded"][dev["superseded"][0]]
    assert superseded["superseded_by_ruling"] == dev["ruling"] and dev["duplicate_run"]["runs_entry_lost"] is True
    assert all(rec["generic_plans_rule"] == "parameterised_only" for rec in ev["latency"].values())
    assert S4_DEVIATION.format(n=superseded["attempts"]) in row

    for key in S4_ROW_DISCLOSURES:
        assert ev["disclosures"][key] in row, key
    outcome = (ev.get("release_gate") or {}).get("outcome")
    ships = ev["result"] == "pass" and outcome != "failed"
    assert (ev["disclosures"]["raas_not_migrated"] in row) == ships
    assert (S4_RELEASE_FAILED in row) == (outcome == "failed")
    if outcome == "failed":
        assert "ships only if the ship PR passes the release gate" not in row
    design = " ".join((ROOT / "docs" / "design.md").read_text().split())
    assert (keyword_empty in design and "[s4-ship.json](evidence/s4-ship.json)" in design) == ships


EMBEDDER_DISCLOSURES = ("tuning_set", "named_before", "query_prefix", "pre_tag_embed", "hashes_not_chunks",
                        "quantized_bge")


def test_embedder_row_matches_evidence():
    ev = json.loads((ROOT / "docs" / "evidence" / "embedder-ab.json").read_text())
    lines = (ROOT / "README.md").read_text().splitlines()
    row = readme_row("Embedder A/B (pre-registered)")
    assert lines.index(row) == lines.index(readme_row("S4 ship decision (pre-registered)")) + 1
    assert row.endswith("| [embedder-ab.json](docs/evidence/embedder-ab.json) |")
    fig, fb = ev["answer"]["figures"], ev["free_bar"]

    assert ev["result"] == fig["result"] == fb["result"]
    assert (f"Result `{ev['result']}` on the bar tagged `{fig['tag']}` (block sha256 "
            f"{fig['preregistration_sha256'][:12]})") in row
    assert ev["answer"]["why_embedder"] in row
    clauses = ", ".join(f"{k} {c['name']} {'pass' if c['pass'] else 'fail'}" for k, c in fb["clauses"].items())
    assert f"Free bar: {clauses}." in row
    if fb["failing"]:
        assert f"the free bar failed on {_and(fb['failing'])}, so no paid run happened" in row
        assert ev["decision"]["shipped"] is False and "It doesn't ship as is" in row

    r = fig["recall_at_8"]
    assert (f"Recall@8 (median of 3 builds): 1x A {r['A_1x']:.3f}, B {r['B_1x']:.3f}; 10x A {r['A_10x']:.3f}, "
            f"B {r['B_10x']:.3f}.") in row
    q = fb["clauses"]["F1"]["value"]
    assert (f"Paraphrase questions fully recalled (of {q['of']}, median of 3 builds): 1x A {q['med_A_1x']}, "
            f"B {q['med_B_1x']}; 10x A {q['med_A_10x']}, B {q['med_B_10x']}.") in row
    p, f4 = fig["p95_ms"], fb["clauses"]["F4"]["value"]
    assert (f"p95 latency (median of 3 load-gated windows): 1x A {p['A_1x']:.3f} ms, B {p['B_1x']:.3f} ms; 10x A "
            f"{p['A_10x']:.3f} ms, B {p['B_10x']:.3f} ms (limit for B {f4['limit_ms']:.3f} ms).") in row
    assert all(ev["latency"][f"1x_{n}"]["B"]["search_used"] == "exact_by_planner" for n in (1, 2, 3))
    assert "In every 1x latency window Postgres chose an exact scan over B's HNSW index" in row
    dx = {k: v["recall_at_k"] for k, v in ev["diagnostic_exact"].items()}
    assert (f"Under exact search, recall@8 is 1x A {dx['a_1x']:.3f}, B {dx['b_1x']:.3f} and 10x A {dx['a_10x']:.3f}, "
            f"B {dx['b_10x']:.3f}") in row
    ex = fb["reported"]["exact"]
    assert (f"fully recall {ex['a_1x']['Q']} paraphrase questions for both A and B at 1x, and {ex['a_10x']['Q']} for "
            f"A and {ex['b_10x']['Q']} for B at 10x") in row and ex["a_1x"]["Q"] == ex["b_1x"]["Q"]
    f6 = fb["clauses"]["F6"]["value"]
    proj, lim = f6["projected_s"], f6["limit_s"]
    assert (f"Projected cold CI gate job {proj['pr']:,.1f} s (limit {lim['pr']:,.0f} s), push job "
            f"{proj['push']:,.1f} s (limit {lim['push']:,.0f} s) and baseline job {proj['baseline']:,.1f} s "
            f"(limit {lim['baseline']:,.0f} s).") in row

    c = fig["cost_per_1000"]
    assert (f"A USD {c['A']['query_embedding_aws']:.6f} and B USD {c['B']['query_embedding_aws']:.6f} on AWS "
            f"c7g.large, A USD {c['A']['query_embedding_azure']:.6f} and B USD "
            f"{c['B']['query_embedding_azure']:.6f} on Azure D2pls v6") in row
    assert (f"the answer model is USD {c['A']['answer']:.3f} per 1,000 on today's main and the judge USD "
            f"{c['A']['judge']:.3f}, shown separately") in row

    para = fig["paraphrase"]
    assert f"Paraphrase failures: {para['then']} then (3 baseline runs before the second hop)" in row
    assert f"{para['today']} today ({para['today_from']})" in row
    assert (para["b"] is None) == ("B's judged figure was not measured because the paid stage did not run" in row)
    assert f"Spend USD {ev['spend']['total_usd']:.2f}." in row

    for key in EMBEDDER_DISCLOSURES:
        assert ev["disclosures"][key] in row, key
    assert set(EMBEDDER_DISCLOSURES) == set(ev["disclosures"])
    assert ("No numbered deviations." in row) == (not ev["deviations"])
    deviations = [s for s in ev["answer"]["sentences"] if s.startswith("Deviations: ")]
    assert len(deviations) == bool(ev["deviations"]) and all(s in row for s in deviations)


EFSEARCH_CELLS = ("100", "200", "400", "800", "exact")
EFSEARCH_DISCLOSURES = ("tuning_set", "planner_exact_1x", "battery", "agent_eval", "builds", "outputs")


def test_efsearch_row_matches_evidence():
    ev = json.loads((ROOT / "docs" / "evidence" / "efsearch.json").read_text())
    lines = (ROOT / "README.md").read_text().splitlines()
    row = readme_row("`ef_search` tuning (pre-registered)")
    assert lines.index(row) == lines.index(readme_row("Embedder A/B (pre-registered)")) + 1
    assert row.endswith("| [efsearch.json](docs/evidence/efsearch.json) |")
    bar, rep = ev["bar"], ev["bar"]["reported"]
    name = {c: "exact search" if c == "exact" else c for c in EFSEARCH_CELLS}

    assert (f"Result `{ev['overall']['result']}` on the bar tagged `r4-efsearch-prereg` (block sha256 "
            f"{ev['prereg_sha256'][:12]})") in row
    if bar["winner"] is None:
        assert ev["overall"]["result"] == bar["result"] and "paid" not in ev
        assert "No setting passed, so `ef_search` stays 100" in row and "no paid run happened" in row
    word = {True: "pass", False: "fail", None: "undecided"}
    clauses = "; ".join(f"{c}: " + ", ".join(f"{t} {word[bar['clauses'][c][t]['pass']]}"
                                             for t in ("T1", "T2", "T3", "T4", "T5", "T6")) for c in ("200", "400", "800"))
    assert f"Bar: {clauses}." in row
    q = ", ".join(f"{name[c]} {rep[c]['10x']['med_Q']}" for c in EFSEARCH_CELLS)
    assert (f"Paraphrase questions fully recalled at 10x (of 20, median of 3 builds): {q}; T1 needs "
            f"{ev['preregistration']['bar']['T1']['min_q']}.") in row
    r = ", ".join(f"{name[c]} {rep[c]['1x']['recall_at_8']:.3f}/{rep[c]['10x']['recall_at_8']:.3f}"
                  for c in EFSEARCH_CELLS)
    assert f"Recall@8 (median of 3 builds), 1x/10x: {r}." in row
    p = ", ".join(f"{name[c]} {rep[c]['1x']['med_p95_ms']:.3f}/{rep[c]['10x']['med_p95_ms']:.3f} ms"
                  for c in EFSEARCH_CELLS)
    assert (f"p95 latency (median of 3 load-gated windows), 1x/10x: {p}; T4's limit is "
            f"{bar['clauses']['200']['T4']['max_ms']:.1f} ms at 10x.") in row

    ex = bar["clauses"]["200"]["T6"]["n_exact"]
    assert f"(first hop {ex['1x_1'][0]}, {ex['1x_2'][0]} and {ex['1x_3'][0]} of 90 on the three builds)" in row
    assert all(rep[c]["1x"]["search_used"] == ["exact_by_planner"] * 3 for c in ("400", "800"))
    assert "and for every question at 400 and 800, which fails T6" in row
    power = {w["power"][k]["source"] for w in ev["latency"].values() for k in ("open", "close")}
    assert ("Every window ran on AC power." in row) == (power == {"AC Power"})
    leaks = bar["clauses"]["200"]["T5"]
    assert f"{leaks['recall_rows']} leaked rows and {leaks['served']} served leaks" in row
    assert f"Spend USD {ev['spend']['total_usd']:.2f}." in row
    disclosures = ev["preregistration"]["disclosures"]
    assert f"Pre-registered disclosures: {disclosures[EFSEARCH_DISCLOSURES[0]]}" in row
    for key in EFSEARCH_DISCLOSURES:
        assert disclosures[key] in row, key
    assert set(EFSEARCH_DISCLOSURES) == set(disclosures)
    power |= {a["power"][k]["source"] for a in ev["calibration"]["A"]["attempts"] for k in ("open", "close")}
    not_applied = "The battery and agent-eval disclosures did not apply: every window and calibration attempt ran on AC power"
    assert (not_applied in row) == (power == {"AC Power"} and bar["winner"] is None)

    deviations = ev.get("deviations") or []
    assert ("No numbered deviations." in row) == (not deviations)
    if deviations:
        assert "Deviations: 1. " in row
        assert all(f"{i}. " in row.split("Deviations: ", 1)[1] for i in range(1, len(deviations) + 1))
        assert all(f"(ruling {d['ruling']})" in row for d in deviations)
