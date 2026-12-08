"""Failure breakdown (spec §4 Ranks, Failure definitions, Causes, Breakdown, Recommendation; AC-1 to AC-7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app import db
from app.retrieval import Hit
from eval import failure_breakdown as fb
from tests import eval_support


def h(chunk_id: str, text: str = "filler text") -> Hit:
    return Hit(chunk_id, chunk_id.split("#")[0], "T", text, 1.0, None)


# --- ranks (T3) -----------------------------------------------------------------------------------------------
def test_ranks_question_row_matches_a_hand_computed_fixture():
    question = {"id": "q-x", "gold_docs": ["OPS-00019", "HR-00020", "FIN-09999"],
                "answer_facts": [["85.40", "85,40"], ["Southern  ARC"], ["never shown"]]}
    hits = [
        h("OPS-00019#1", "Corvane's Perth office reports into the southern arc region."),
        h("SAL-00001#0"),
        h("OPS-00019#0", "Rate is 85.40 per pallet."),
        h("HR-00020#2", "Again 85.40 here."),
    ]
    row = fb.question_ranks(question, hits)
    assert row == {
        "question_id": "q-x",
        "top40": ["OPS-00019#1", "SAL-00001#0", "OPS-00019#0", "HR-00020#2"],
        "gold_doc_ranks": {"OPS-00019": 1, "HR-00020": 4, "FIN-09999": None},   # first chunk of each doc
        "fact_ranks": [3, 1, None],                     # case- and whitespace-insensitive containment
    }


def test_ranks_cut_at_40():
    hits = [h(f"OPS-{i:05d}#0") for i in range(1, 46)]
    row = fb.question_ranks({"id": "q", "gold_docs": ["OPS-00041"], "answer_facts": []}, hits)
    assert len(row["top40"]) == 40 and row["gold_doc_ranks"] == {"OPS-00041": None} and row["fact_ranks"] == []


@pytest.fixture(scope="module")
def ranks_index(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fbranks")
    built = eval_support.build_index("fbranks", tmp)
    yield built, tmp
    eval_support.drop_index("fbranks")


def _ranks_questions(built) -> list[dict]:
    with db.connect(built.url) as conn:
        texts = dict(conn.execute("SELECT chunk_id, text FROM chunks WHERE doc_id = 'FIN-00004' ORDER BY chunk_id").fetchall())
    fact = " ".join(texts["FIN-00004#1"].split()[2:7]) if "FIN-00004#1" in texts else " ".join(texts["FIN-00004#0"].split()[2:7])
    qs = eval_support.mini_questions()
    single = next(q for q in qs if q["id"] == "q-single-001")
    single["gold_docs"] = ["FIN-00004", "ZZZ-99999"]
    single["answer_facts"] = [[fact.upper()], ["no chunk holds this phrase"]]
    return qs


def test_ranks_on_the_sourcegen_index(ranks_index, hash_query_embedder, tmp_path):
    built, _ = ranks_index
    qs = _ranks_questions(built)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(qs, sort_keys=False))
    out = tmp_path / "ranks.json"
    assert fb.main(["ranks", "--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                    "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["label"] == fb.RANKS_LABEL and "different HNSW build" in data["label"]
    assert {"git_sha", "config_hash", "corpus_fingerprint", "database", "embedder", "host", "vector_generic_plans",
            "created_at", "questions"} <= set(data)
    assert data["database"] == built.database and data["embedder"] == "hash" and data["vector_generic_plans"] == 0
    assert len(data["corpus_fingerprint"]) == 64
    answerable = [q for q in qs if not q["expect_refusal"]]
    assert [r["question_id"] for r in data["questions"]] == [q["id"] for q in answerable]

    row = next(r for r in data["questions"] if r["question_id"] == "q-single-001")
    with db.connect(built.url) as conn:
        texts = dict(conn.execute("SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)", (row["top40"],)).fetchall())
    # hand computation from the returned order and the chunk texts
    fin_rank = next(i for i, c in enumerate(row["top40"], start=1) if c.startswith("FIN-00004#"))
    fact = qs[0]["answer_facts"][0][0]
    fact_rank = next(i for i, c in enumerate(row["top40"], start=1) if fact.casefold() in " ".join(texts[c].split()).casefold())
    assert row["gold_doc_ranks"] == {"FIN-00004": fin_rank, "ZZZ-99999": None}
    assert row["fact_ranks"] == [fact_rank, None]
    assert len(row["top40"]) <= 40 and len(set(row["top40"])) == len(row["top40"])


def test_ranks_exit_1_on_a_generic_plan_and_write_nothing(ranks_index, hash_query_embedder, tmp_path, monkeypatch):
    built, _ = ranks_index
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(eval_support.mini_questions(), sort_keys=False))
    monkeypatch.setattr(fb.rmod, "vector_generic_plans", lambda conn: 2)
    out = tmp_path / "ranks.json"
    assert fb.main(["ranks", "--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                    "--out", str(out)]) == 1
    assert not out.exists()


def test_ranks_missing_source_exits_2(tmp_path):
    from eval.common import SourceMissing

    with pytest.raises(SourceMissing):
        fb.main(["ranks", "--source", str(tmp_path / "nowhere"), "--out", str(tmp_path / "r.json")])
    assert not Path(tmp_path / "r.json").exists()


# --- report (T4) ----------------------------------------------------------------------------------------------
from eval import metrics as metrics_mod  # noqa: E402

NO_ANSWER = metrics_mod.no_answer_text()
FP = "f" * 64


def fq(qid, category, *, hard_kind=None, facts=(("85.40",),), gold=("OPS-00001",), refusal=False):
    return {"id": qid, "category": category, "tier": "hard" if category == "hard" else "normal", "hard_kind": hard_kind,
            "asker": "u001", "question": f"question {qid}", "expect_refusal": refusal,
            "answer_facts": [list(f) for f in facts], "forbidden": [], "gold_docs": list(gold)}


def shown(*texts):
    return [{"chunk_id": f"OPS-{i:05d}#0", "doc_id": f"OPS-{i:05d}", "title": "T", "effective_date": None, "text": t}
            for i, t in enumerate(texts, start=1)]


def frow(q, *, answer=NO_ANSWER, retrieved=(), correct=False, faithful=True, judge_error=None, reason="r"):
    judge = None if judge_error else {"correct": correct, "faithful": faithful, "reason": reason}
    return {"question_id": q["id"], "category": q["category"], "tier": q["tier"], "asker": q["asker"],
            "expect_refusal": q["expect_refusal"], "answer": answer, "citations": [], "retrieved": list(retrieved),
            "dropped": [], "string_correct": False, "judge": judge, "judge_error": judge_error, "latency_ms": 1.0,
            "config_hash": "c" * 16}


def cause(row, q, rank=None, call=None):
    return fb.assign_cause(row, q, rank, call)


# rules, in order, and each precedence boundary
def test_rule_1_judge_error_is_undetermined_first():
    q = fq("q1", "single_doc")
    assert cause(frow(q, judge_error="malformed: x"), q, {"fact_ranks": [None]}) == \
        {"cause": "undetermined", "reason": "judge_error"}


def test_rule_2_expect_refusal_rows_are_undetermined():
    q = fq("q2", "unanswerable", facts=(), gold=(), refusal=True)
    assert cause(frow(q, answer="It is 5 [OPS-00001#0]."), q)["reason"] == "answered_expected_refusal"
    assert cause(frow(q, answer=NO_ANSWER), q) == {"cause": "undetermined", "reason": "judge_marked_refusal_incorrect"}


def test_rule_3_unfaithful_before_retrieval():
    q = fq("q3", "single_doc")
    row = frow(q, answer="It is 99 [OPS-00001#0].", retrieved=shown("nothing here"), faithful=False)
    assert cause(row, q, {"fact_ranks": [None]})["cause"] == "unfaithful"


def test_rule_3_does_not_apply_to_a_refusal():
    q = fq("q3b", "single_doc")
    row = frow(q, answer=NO_ANSWER, retrieved=shown("nothing here"), faithful=False)
    assert cause(row, q, {"fact_ranks": [None]})["cause"] == "retrieval_miss_outside_top40"


def test_rule_4_null_rank_before_9_40():
    q = fq("q4", "multi_doc", facts=(("85.40",), ("Southern Arc",)))
    row = frow(q, retrieved=shown("nothing"))
    assert cause(row, q, {"fact_ranks": [12, None]})["cause"] == "retrieval_miss_outside_top40"
    assert cause(row, q, {"fact_ranks": [12, 30]})["cause"] == "gold_ranked_9_40"


def test_rule_4_rank_9_is_9_40_and_rank_8_is_build_variance():
    q = fq("q4b", "single_doc")
    row = frow(q, retrieved=shown("nothing"))
    assert cause(row, q, {"fact_ranks": [9]})["cause"] == "gold_ranked_9_40"
    assert cause(row, q, {"fact_ranks": [8]}) == {"cause": "undetermined", "reason": "build_variance"}


def test_rule_4_only_missing_sets_count():
    q = fq("q4c", "multi_doc", facts=(("85.40",), ("Southern Arc",)))
    row = frow(q, retrieved=shown("rate 85.40"))                       # set 0 shown; its rerun rank is irrelevant
    assert cause(row, q, {"fact_ranks": [None, 3]}) == {"cause": "undetermined", "reason": "build_variance"}


def test_rule_4_multi_doc_second_fact_unshown_is_retrieval_not_partial():
    q = fq("q-multi-003", "multi_doc", facts=(("85.40",), ("Southern Arc",)))
    row = frow(q, answer="It is 85.40 [OPS-00001#0].", retrieved=shown("rate 85.40"))
    assert cause(row, q, {"fact_ranks": [1, None]})["cause"] == "retrieval_miss_outside_top40"


def test_rule_5_refused_with_every_fact_shown():
    q = fq("q-hard-010", "hard", hard_kind="paraphrase", facts=(("24.85",),))
    row = frow(q, answer=NO_ANSWER, retrieved=shown("Co-op students earn CAD 24.85 an hour."))
    rank = {"fact_ranks": [1]}
    assert cause(row, q, rank) == {"cause": "undetermined", "reason": "no_raw_reply"}
    raw_cited = {"raw_text": "Co-op students earn CAD 24.85 an hour.", "stop_reason": "end_turn"}
    assert cause(row, q, rank, raw_cited)["cause"] == "citation_stripped_or_truncated"
    truncated = {"raw_text": NO_ANSWER, "stop_reason": "max_tokens"}
    assert cause(row, q, rank, truncated)["cause"] == "citation_stripped_or_truncated"
    said_no = {"raw_text": f"  {NO_ANSWER}\n", "stop_reason": "end_turn"}
    assert cause(row, q, rank, said_no)["cause"] == "fact_shown_but_refused"
    assert cause(row, q, rank, {"raw_text": None, "stop_reason": None})["reason"] == "no_raw_reply"


def test_rule_6_answered_with_every_fact_shown():
    q = fq("q6", "multi_doc", facts=(("85.40",), ("Southern Arc",)))
    seen = shown("rate 85.40", "Southern Arc region")
    partial = frow(q, answer="It is 85.40 [OPS-00001#0].", retrieved=seen)
    wrong = frow(q, answer="It is 12 [OPS-00001#0].", retrieved=seen, reason="wrong value")
    both = frow(q, answer="85.40 in Southern Arc [OPS-00001#0].", retrieved=seen)
    assert cause(partial, q, {"fact_ranks": [1, 2]})["cause"] == "partial_answer"
    assert cause(wrong, q, {"fact_ranks": [1, 2]}) == {"cause": "undetermined", "reason": "wrong_or_unsupported_value",
                                                       "judge_reason": "wrong value"}
    assert cause(both, q, {"fact_ranks": [1, 2]})["reason"] == "wrong_or_unsupported_value"
    cut = {"raw_text": "It is 85.40 [OPS-00001#0] and 1,2", "stop_reason": "max_tokens"}
    assert cause(partial, q, {"fact_ranks": [1, 2]}, cut)["cause"] == "citation_stripped_or_truncated"
    assert cause({**partial, "stop_reason": "max_tokens"}, q, {"fact_ranks": [1, 2]})["cause"] == \
        "citation_stripped_or_truncated"


# synthetic runs on disk
QS = [
    fq("q-single-001", "single_doc"),
    fq("q-multi-001", "multi_doc", facts=(("85.40",), ("Southern Arc",))),
    fq("q-hard-001", "hard", hard_kind="bridge"),
    fq("q-hard-002", "hard", hard_kind="paraphrase", facts=(("24.85",),)),
    fq("q-hard-003", "hard", hard_kind="identifier"),
    fq("q-unans-001", "unanswerable", facts=(), gold=(), refusal=True),
]
QBY = {q["id"]: q for q in QS}


def run_rows(variant: int) -> list[dict]:
    q = QBY
    rows = [
        frow(q["q-single-001"], answer="It is 85.40 [OPS-00001#0].", retrieved=shown("85.40"), correct=True),
        frow(q["q-multi-001"], answer="It is 85.40 [OPS-00001#0].", retrieved=shown("85.40")),          # rerun: None
        frow(q["q-hard-001"], retrieved=shown("bridge only")),                                           # rerun: 15
        frow(q["q-hard-002"], retrieved=shown("CAD 24.85 an hour")),                                     # no calls
        frow(q["q-hard-003"], judge_error="malformed: x"),
        frow(q["q-unans-001"], answer=NO_ANSWER, correct=True),
    ]
    if variant == 2:   # a different shown list for q-single-001, still correct
        rows[0] = frow(q["q-single-001"], answer="It is 85.40 [OPS-00009#0].",
                       retrieved=shown("x", "85.40"), correct=True)
    return rows


def write_run(base: Path, name: str, rows: list[dict], *, fp: str = FP, tamper: dict | None = None,
              calls: list[dict] | None = None) -> Path:
    d = base / name
    d.mkdir(parents=True)
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = metrics_mod.summarize(rows, QBY, calls or [])
    summary = {"run_id": name, "git_sha": "a" * 40, "config_hash": "c" * 16, "database": "raas", "platform": "linux",
               "corpus_fingerprint": fp, "metrics": s["metrics"],
               **{m: v["overall"] for m, v in s["metrics"].items()}}
    summary.update(tamper or {})
    (d / "summary.json").write_text(json.dumps(summary))
    if calls is not None:
        (d / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    return d


def write_ranks(base: Path, *, fp: str = FP, name: str = "ranks.json") -> Path:
    rank_rows = {"q-single-001": [1], "q-multi-001": [1, None], "q-hard-001": [15], "q-hard-002": [1], "q-hard-003": [None]}
    data = {"label": fb.RANKS_LABEL, "git_sha": "b" * 40, "database": "raas", "corpus_fingerprint": fp,
            "questions": [{"question_id": qid, "top40": [f"OPS-0000{i}#0" for i in range(1, 9)] if qid != "q-hard-001"
                           else ["OPS-00001#0"], "gold_doc_ranks": {"OPS-00001": 1}, "fact_ranks": fr}
                          for qid, fr in rank_rows.items()]}
    path = base / name
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def synth(tmp_path):
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QS, sort_keys=False))
    runs = [write_run(tmp_path, "run-1", run_rows(1)),
            write_run(tmp_path, "run-2", run_rows(2),
                      calls=[{"question_id": "q-hard-002", "purpose": "answer", "raw_text": NO_ANSWER,
                              "stop_reason": "end_turn"}])]
    return tmp_path, qfile, runs, write_ranks(tmp_path)


def test_reconcile_counts_with_a_judge_error_row(synth):
    tmp, qfile, runs, ranks_path = synth
    out = tmp / "fb.json"
    assert fb.main(["report", "--runs", *map(str, runs), "--ranks", str(ranks_path), "--questions", str(qfile),
                    "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    v = data["per_run"]["run-1"]
    # judged 6 (one judge_error), correct 2 -> 4 failures; refusals: multi answered, three refused answerable
    assert v["judge_correct"]["failures"] == 4 and v["judge_correct"]["reconciles"] is True
    assert v["judge_correct"]["n"] == 6
    assert v["refusal_accuracy"]["failures"] == 3 and v["refusal_accuracy"]["reconciles"] is True
    assert data["pooled"]["judge_correct"]["failures"] == 8 and data["pooled"]["judge_correct"]["n"] == 12


def test_reconcile_mismatch_exits_1_and_writes_nothing(synth):
    tmp, qfile, runs, ranks_path = synth
    bad = write_run(tmp, "run-bad", run_rows(1), tamper={"judge_correct": 0.5})
    out = tmp / "fb.json"
    assert fb.main(["report", "--runs", str(runs[0]), str(bad), "--ranks", str(ranks_path), "--questions", str(qfile),
                    "--out", str(out)]) == 1
    assert not out.exists()


def test_fingerprint_mismatch_exits_2(synth):
    tmp, qfile, runs, _ = synth
    other_ranks = write_ranks(tmp, fp="0" * 64, name="other.json")
    out = tmp / "fb.json"
    assert fb.main(["report", "--runs", *map(str, runs), "--ranks", str(other_ranks), "--questions", str(qfile),
                    "--out", str(out)]) == 2
    odd_run = write_run(tmp, "run-odd", run_rows(1), fp="1" * 64)
    assert fb.main(["report", "--runs", str(runs[0]), str(odd_run), "--ranks", str(write_ranks(tmp, name="r2.json")),
                    "--questions", str(qfile), "--out", str(out)]) == 2
    assert not out.exists()


def test_view_by_cause_category_and_question_rows(synth):
    tmp, qfile, runs, ranks_path = synth
    _, data = fb.report(runs, ranks_path, out=tmp / "fb.json", questions_path=qfile)
    jc = data["per_run"]["run-1"]["judge_correct"]
    assert set(jc["by_cause"]) == set(fb.CAUSES) and sum(jc["by_cause"].values()) == jc["failures"]
    assert jc["by_cause"]["retrieval_miss_outside_top40"] == 1         # q-multi-001
    assert jc["by_cause"]["gold_ranked_9_40"] == 1                     # q-hard-001
    assert jc["by_cause"]["undetermined"] == 2                         # q-hard-002 no raw reply, q-hard-003 judge error
    assert jc["undetermined_by_reason"] == {"no_raw_reply": 1, "judge_error": 1}
    assert set(jc["by_category"]) == {"single_doc", "multi_doc", "hard:bridge", "hard:paraphrase", "hard:identifier",
                                      "unanswerable"}
    assert jc["by_category"]["hard:bridge"] == {"failures": 1, "by_cause": {**{c: 0 for c in fb.CAUSES},
                                                                           "gold_ranked_9_40": 1}}
    assert jc["rank_derived"]["counts"] == {"retrieval_miss_outside_top40": 1, "gold_ranked_9_40": 1,
                                            "undetermined:build_variance": 0}
    assert "rerun build" in jc["rank_derived"]["note"]
    # run 2 has a raw reply equal to the no-answer text for q-hard-002
    assert data["per_run"]["run-2"]["judge_correct"]["by_cause"]["fact_shown_but_refused"] == 1
    pooled = data["pooled"]["judge_correct"]
    assert pooled["by_cause"]["fact_shown_but_refused"] == 1 and pooled["by_cause"]["undetermined"] == 3
    assert pooled["by_category"]["hard:paraphrase"]["by_cause"]["undetermined"] == 1
    rows = {r["question_id"]: r for r in data["questions"]}
    assert len(rows) == len(QS)
    hp = rows["q-hard-002"]
    assert hp["failed_in"] == ["run-1", "run-2"] and hp["category"] == "hard:paraphrase"
    assert hp["cause_by_run"]["run-1"]["reason"] == "no_raw_reply"
    assert hp["cause_by_run"]["run-2"]["cause"] == "fact_shown_but_refused"
    assert hp["facts_shown_by_run"] == {"run-1": [True], "run-2": [True]}
    assert hp["shown_chunks_by_run"]["run-1"] == ["OPS-00001#0"]
    assert rows["q-multi-001"]["fact_ranks"] == [1, None] and rows["q-multi-001"]["gold_doc_ranks"] == {"OPS-00001": 1}
    assert rows["q-single-001"]["failed_in"] == []
    assert [r["run_id"] for r in data["inputs"]["runs"]] == ["run-1", "run-2"]
    assert data["inputs"]["runs"][1]["has_calls"] is True and data["inputs"]["runs"][0]["has_calls"] is False
    assert data["inputs"]["ranks"]["label"] == fb.RANKS_LABEL and len(data["inputs"]["ranks"]["sha256"]) == 64
    assert data["definitions"]["causes"] == list(fb.CAUSES) and len(data["definitions"]["rules"]) == 6


def test_view_one_cause_per_row_in_both_metrics(synth):
    tmp, qfile, runs, ranks_path = synth
    _, data = fb.report(runs, ranks_path, out=tmp / "fb.json", questions_path=qfile)
    ra = data["per_run"]["run-1"]["refusal_accuracy"]
    # refused answerable rows: q-hard-001 (9-40), q-hard-002 (no raw reply), q-hard-003 (judge error)
    assert ra["by_cause"]["gold_ranked_9_40"] == 1 and ra["by_cause"]["undetermined"] == 2


def test_variance_pairwise_and_rerun_counts(synth):
    tmp, qfile, runs, ranks_path = synth
    _, data = fb.report(runs, ranks_path, out=tmp / "fb.json", questions_path=qfile)
    bv = data["build_variance"]
    assert bv["artifact_pairwise_top8_differs"] == {"1-2": 1}           # q-single-001 shown list changed
    # rerun top40[:8] is OPS-00001..8 except q-hard-001 (OPS-00001 only); shown lists hold 0-2 chunks
    assert bv["rerun_vs_artifact_top8_differs"]["run-1"] == 4
    assert bv["reference_fp_a_fp_b"] == 10 and bv["n_questions"] == len(QS)
    assert "rerun build" in bv["note"]


def test_determinism_two_invocations_differ_only_in_created_at(synth):
    tmp, qfile, runs, ranks_path = synth
    a, b = tmp / "a.json", tmp / "b.json"
    for out in (a, b):
        assert fb.main(["report", "--runs", *map(str, runs), "--ranks", str(ranks_path), "--questions", str(qfile),
                        "--out", str(out)]) == 0
    da, db_ = json.loads(a.read_text()), json.loads(b.read_text())
    assert da.pop("created_at") and db_.pop("created_at")
    assert da == db_
    text = a.read_text()
    assert json.dumps(json.loads(text), indent=2, sort_keys=True, ensure_ascii=False) + "\n" == text   # keys sorted
    assert {"created_at", "git_sha", "inputs", "definitions", "per_run", "pooled", "questions",
            "build_variance"} <= set(json.loads(text))


# --- recommendation (T5) --------------------------------------------------------------------------------------
def test_recommendation_buckets_sum_to_the_pooled_total(synth):
    tmp, qfile, runs, ranks_path = synth
    _, data = fb.report(runs, ranks_path, out=tmp / "fb.json", questions_path=qfile)
    rec = data["recommendation"]
    assert set(rec["buckets"]) == set(fb.BUCKETS)
    assert sum(b["count"] for b in rec["buckets"].values()) == rec["bucket_total"] == rec["pooled_failures"] \
        == data["pooled"]["judge_correct"]["failures"]
    for rid, counts in rec["by_run"].items():
        assert sum(counts.values()) == data["per_run"][rid]["judge_correct"]["failures"]
    assert rec["in_scope"] == ["second_hop_retrieval"]
    assert "raise_top_k_to_40" in rec["comparators"] and rec["buckets"]["raise_top_k_to_40"]["can_be_chosen"] is False
    assert all(b["reason"] for b in rec["buckets"].values())
    assert "rerun build" in rec["buckets"]["raise_top_k_to_40"]["reason"]
    assert rec["paraphrase_split"]["failures"] == data["pooled"]["judge_correct"]["by_category"]["hard:paraphrase"]["failures"]
    assert "top 40 of both rankers" in rec["paraphrase_split"]["reason"]
    assert rec["first_change"] == "second_hop_retrieval" and rec["confirmed"] is True


def test_recommendation_bridge_with_shown_bridge_doc_and_null_rank_counts_once(tmp_path):
    q = fq("q-hard-021", "hard", hard_kind="bridge", gold=("OPS-00001", "FIN-00009"))
    row = frow(q, retrieved=shown("names the Southern Arc unit"))      # OPS-00001 is the bridge doc, shown
    c = fb.assign_cause(row, q, {"fact_ranks": [None]}, None)
    assert c["cause"] == "retrieval_miss_outside_top40"
    rec = fb.recommendation({q["id"]: q}, {"r1": {q["id"]: row}}, {"r1": {q["id"]: c}})
    counts = {b: v["count"] for b, v in rec["buckets"].items()}
    assert counts == {**{b: 0 for b in fb.BUCKETS}, "second_hop_retrieval": 1}
    assert rec["second_hop_eligible"] == {"q-hard-021": ["r1"]}


def test_recommendation_bridge_without_shown_bridge_doc_falls_to_its_cause():
    q = fq("q-hard-022", "hard", hard_kind="bridge", gold=("OPS-00007", "FIN-00009"))
    row = frow(q, retrieved=shown("unrelated"))                          # OPS-00001 shown, bridge OPS-00007 not
    c = fb.assign_cause(row, q, {"fact_ranks": [None]}, None)
    rec = fb.recommendation({q["id"]: q}, {"r1": {q["id"]: row}}, {"r1": {q["id"]: c}})
    assert rec["buckets"]["embedding_model_or_reranker"]["count"] == 1
    assert rec["buckets"]["second_hop_retrieval"]["count"] == 0


def test_recommendation_never_chooses_raise_top_k_even_when_largest():
    qs, rows, causes = {}, {}, {}
    for i in range(5):
        q = fq(f"q-p{i}", "hard", hard_kind="paraphrase")
        qs[q["id"]] = q
        rows[q["id"]] = frow(q, retrieved=shown("nothing"))
        causes[q["id"]] = fb.assign_cause(rows[q["id"]], q, {"fact_ranks": [20]}, None)
    b = fq("q-b", "hard", hard_kind="bridge", gold=("OPS-00001", "FIN-00009"))
    qs[b["id"]], rows[b["id"]] = b, frow(b, retrieved=shown("bridge"))
    causes[b["id"]] = fb.assign_cause(rows[b["id"]], b, {"fact_ranks": [None]}, None)
    rec = fb.recommendation(qs, {"r1": rows}, {"r1": causes})
    assert rec["buckets"]["raise_top_k_to_40"]["count"] == 5 > rec["buckets"]["second_hop_retrieval"]["count"] == 1
    assert rec["first_change"] == "second_hop_retrieval" and rec["confirmed"] is True
    assert rec["paraphrase_split"]["by_bucket"]["raise_top_k_to_40"] == 5


def test_recommendation_not_confirmed_at_count_zero():
    q = fq("q-p", "hard", hard_kind="paraphrase")
    row = frow(q, retrieved=shown("nothing"))
    c = fb.assign_cause(row, q, {"fact_ranks": [12]}, None)
    rec = fb.recommendation({q["id"]: q}, {"r1": {q["id"]: row}}, {"r1": {q["id"]: c}})
    assert rec["buckets"]["second_hop_retrieval"]["count"] == 0
    assert rec["first_change"] is None and rec["confirmed"] is False


def test_recommendation_correct_rows_and_refusal_only_failures_are_not_bucketed():
    q = fq("q-s", "single_doc")
    ok = frow(q, answer="85.40 [OPS-00001#0]", retrieved=shown("85.40"), correct=True)
    rec = fb.recommendation({q["id"]: q}, {"r1": {q["id"]: ok}}, {"r1": {}})
    assert rec["pooled_failures"] == 0 and rec["confirmed"] is False
