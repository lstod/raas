"""Eval runner pieces: call log (AC-3), judge and metrics (AC-3, AC-4), runner, resume and kill (AC-3, AC-12)."""

from __future__ import annotations

import contextvars
import json
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from app import answer as answer_mod
from app import db, provider
from app.provider import FakeModel
from eval import calllog


def call_rows(run_dir) -> list[dict]:
    path = run_dir / calllog.CALLS_FILE
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def ask(text="hi"):
    return provider.complete("answer", "sys", [{"role": "user", "content": text}])


@pytest.fixture
def answer_env(app_index, hash_query_embedder, monkeypatch, tmp_path):
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    monkeypatch.setenv("DATABASE_URL", app_index.url)
    monkeypatch.delenv("RAAS_SOURCE_DIR", raising=False)
    return app_index


SELF_CHECK_QUESTIONS = [
    {"id": "q-refuse", "asker": "u001", "question": "Anything at all?", "expect_refusal": True},
    {"id": "q-ok", "asker": "u001", "question": "What does the finance policy note say?", "expect_refusal": False},
]


# --- call log (T4) ----------------------------------------------------------------------------------------
def test_calllog_sees_module_attribute_calls(tmp_path):
    with provider.using(FakeModel("scripted", ["one"])), calllog.bind(tmp_path) as log:
        with calllog.question("q-1"):
            assert ask().text == "one"
    assert log.seen == 1
    [row] = call_rows(tmp_path)
    assert row["question_id"] == "q-1" and row["purpose"] == "answer" and row["attempt"] == 1
    assert row["raw_text"] == "one" and row["ts"]


def test_calllog_line_carries_stop_reason(tmp_path):
    script = ["whole", {"text": "cut off at 1,2", "stop_reason": "max_tokens"}, RuntimeError("api down")]
    with provider.using(FakeModel("scripted", script)), calllog.bind(tmp_path), calllog.question("q-1"):
        ask()
        ask()
        with pytest.raises(RuntimeError):
            ask()
    rows = call_rows(tmp_path)
    assert [r["stop_reason"] for r in rows] == ["end_turn", "max_tokens", None]
    assert rows[1]["raw_text"] == "cut off at 1,2"


def test_calllog_rebinds_from_imported_alias(tmp_path, monkeypatch):
    mod = types.ModuleType("app._calllog_probe")
    mod.complete = provider.complete                       # as `from app.provider import complete` would
    monkeypatch.setitem(sys.modules, "app._calllog_probe", mod)
    orig = provider.complete
    with provider.using(FakeModel("scripted", ["alias"])), calllog.bind(tmp_path) as log:
        assert mod.complete is not orig and provider.complete is not orig
        mod.complete("answer", "sys", [{"role": "user", "content": "x"}])
    assert mod.complete is orig and provider.complete is orig
    assert log.seen == 1 and call_rows(tmp_path)[0]["raw_text"] == "alias"


def test_calllog_restores_attributes_after_exception(tmp_path):
    orig = provider.complete
    with pytest.raises(RuntimeError, match="boom"):
        with calllog.bind(tmp_path):
            assert provider.complete is not orig
            raise RuntimeError("boom")
    assert provider.complete is orig
    assert answer_mod.provider.complete is orig


def test_calllog_records_failed_calls_and_reraises(tmp_path):
    with provider.using(FakeModel("scripted", [RuntimeError("api down")])), calllog.bind(tmp_path) as log:
        with pytest.raises(RuntimeError, match="api down"):
            ask()
    [row] = call_rows(tmp_path)
    assert log.seen == 1 and row["raw_text"] is None and "api down" in row["error"]


def test_calllog_suppress_counts_without_writing(tmp_path):
    with provider.using(FakeModel("echo")), calllog.bind(tmp_path) as log:
        with calllog.suppress():
            ask()
        ask("written")
    assert log.seen == 2
    assert len(call_rows(tmp_path)) == 1


def test_calllog_threads_in_copied_contexts_tag_their_own_question(tmp_path):
    barrier = threading.Barrier(4)

    def work(qid: str) -> None:
        calllog.CURRENT_QUESTION.set(qid)
        barrier.wait()
        for i in range(25):
            calllog.ATTEMPT.set(1 + i % 2)
            ask(f"{qid}-{i}")

    with provider.using(FakeModel("echo")), calllog.bind(tmp_path) as log:
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(contextvars.copy_context().run, work, f"q-{n}") for n in range(4)]
            for f in futures:
                f.result()
    rows = call_rows(tmp_path)                             # every line parses after concurrent writes
    assert log.seen == 100 and len(rows) == 100
    for row in rows:
        assert row["raw_text"].split("\n\n")[-1].startswith(row["question_id"] + "-")
    assert {r["attempt"] for r in rows} == {1, 2}
    assert calllog.CURRENT_QUESTION.get() is None


def test_calllog_keep_kwargs_records_every_argument(tmp_path):
    with provider.using(FakeModel("echo")), calllog.bind(None, keep_kwargs=True) as log:
        provider.complete("answer", "sys", [{"role": "user", "content": "x"}], max_tokens=7)
    [rec] = log.records
    assert rec["kwargs"] == {"purpose": "answer", "system": "sys", "messages": [{"role": "user", "content": "x"}],
                             "tools": None, "model": None, "max_tokens": 7}
    assert not (tmp_path / calllog.CALLS_FILE).exists()


def test_calllog_nested_bind_sees_real_signature(tmp_path):
    with provider.using(FakeModel("echo")), calllog.bind(tmp_path) as outer:
        with calllog.suppress(), calllog.bind(None, keep_kwargs=True) as inner:
            ask()
    assert inner.records[0]["kwargs"]["purpose"] == "answer"
    assert outer.seen == 1 and call_rows(tmp_path) == []


def test_calllog_self_check_passes_through_answer(answer_env, tmp_path):
    with db.connect(answer_env.url) as conn, calllog.bind(tmp_path) as log:
        used = calllog.self_check(log, conn, answer_env.source, SELF_CHECK_QUESTIONS)
    assert used == "q-ok"
    assert log.seen >= 1
    assert call_rows(tmp_path) == []                       # self-check calls are not written


def test_calllog_self_check_detects_bypass(answer_env, tmp_path, monkeypatch):
    captured = provider.complete                           # a reference taken before bind()

    def bypassing_call_model(model, system, messages):
        with provider.using(model):
            return captured(purpose="answer", system=system, messages=messages)

    monkeypatch.setattr(answer_mod, "_call_model", bypassing_call_model)
    with db.connect(answer_env.url) as conn, calllog.bind(tmp_path) as log:
        with pytest.raises(calllog.CallLogUnbound, match="calllog_unbound"):
            calllog.self_check(log, conn, answer_env.source, SELF_CHECK_QUESTIONS)


def test_calllog_self_check_without_permitted_hits_fails(answer_env, tmp_path):
    with db.connect(answer_env.url) as conn, calllog.bind(tmp_path) as log:
        with pytest.raises(calllog.CallLogUnbound):
            calllog.self_check(log, conn, answer_env.source, [{"id": "q", "asker": "nobody", "question": "x",
                                                                "expect_refusal": False}])


# --- judge (T5) -------------------------------------------------------------------------------------------
from eval import judge as judge_mod  # noqa: E402
from eval import metrics as metrics_mod  # noqa: E402

NO_ANSWER = metrics_mod.no_answer_text()
VALID = '{"correct": true, "faithful": false, "reason": "missing source"}'


def judge_item(**over) -> dict:
    item = {
        "question": "What is the current per diem?", "expect_refusal": False,
        "expected_facts": [["73.25"]], "forbidden": ["64.75"],
        "sources": [{"chunk_id": "FIN-00004#0", "title": "Travel", "effective_date": "2026-03-01",
                     "text": "The per diem is CAD 73.25."}],
        "answer": "It is CAD 73.25 [FIN-00004#0].",
    }
    return {**item, **over}


def test_judge_valid_json_accepted():
    fake = FakeModel("scripted", [VALID])
    with provider.using(fake):
        v = judge_mod.judge_one(judge_item())
    assert v == {"correct": True, "faithful": False, "reason": "missing source", "judge_error": None, "attempts": 1}
    req = fake.requests[0]
    assert req["purpose"] == "judge" and req["model"] == "claude-sonnet-5-5"
    assert req["system"] == judge_mod.judge_prompt()
    text = "\n".join(b["text"] for b in req["messages"][0]["content"])
    for needle in ("<question>", "73.25", "64.75", "[FIN-00004#0] Travel", "<answer>", NO_ANSWER):
        assert needle in text


def test_judge_malformed_then_valid_retries_once(tmp_path):
    fake = FakeModel("scripted", ["Sure! Here is my verdict.", VALID])
    with provider.using(fake), calllog.bind(tmp_path), calllog.question("q-1"):
        v = judge_mod.judge_one(judge_item())
    assert v["correct"] is True and v["judge_error"] is None and v["attempts"] == 2
    assert [r["attempt"] for r in call_rows(tmp_path)] == [1, 2]
    assert len(fake.requests) == 2


PROSE_THEN_JSON = ('The answer is the no-answer text and the sources lack the expected fact, so it is not correct '
                   'but makes no claim.\n\n{"correct": false, "faithful": true, "reason": "no-answer text"}')


def test_judge_prose_then_json_is_quoted_back_on_the_retry(tmp_path):
    fake = FakeModel("scripted", [PROSE_THEN_JSON, VALID])
    item = judge_item(answer=NO_ANSWER)
    with provider.using(fake), calllog.bind(tmp_path), calllog.question("q-1"):
        v = judge_mod.judge_one(item)
    assert v == {"correct": True, "faithful": False, "reason": "missing source", "judge_error": None, "attempts": 2}
    rows = call_rows(tmp_path)
    assert [(r["purpose"], r["attempt"]) for r in rows] == [("judge", 1), ("judge", 2)]
    assert rows[0]["raw_text"] == PROSE_THEN_JSON
    first, retry = fake.requests
    assert first["messages"] == judge_mod.build_messages(item)
    assert retry["purpose"] == "judge" and retry["system"] == first["system"]
    assert retry["messages"][:1] == first["messages"]
    assert retry["messages"][1:] == [
        {"role": "assistant", "content": [{"type": "text", "text": PROSE_THEN_JSON}]},
        {"role": "user", "content": [{"type": "text", "text": judge_mod.RETRY_INSTRUCTION}]},
    ]
    for needle in ("exactly one JSON object", "correct", "faithful", "reason", "nothing else"):
        assert needle in judge_mod.RETRY_INSTRUCTION


def test_judge_prose_then_json_twice_is_a_judge_error():
    fake = FakeModel("scripted", [PROSE_THEN_JSON, PROSE_THEN_JSON])
    with provider.using(fake):
        v = judge_mod.judge_one(judge_item(answer=NO_ANSWER))
    assert v == {"correct": None, "faithful": None, "reason": "",
                 "judge_error": "malformed: reply is not a bare JSON object", "attempts": 2}
    assert len(fake.requests) == 2


@pytest.mark.parametrize("reply", [
    '```json\n{"correct": true, "faithful": true, "reason": "x"}\n```',
    '{"correct": "true", "faithful": true, "reason": "x"}',
    '{"correct": true, "faithful": 1, "reason": "x"}',
    '{"correct": true, "faithful": true, "reason": "x", "score": 5}',
    '{"correct": true, "faithful": true}',
    '{"correct": true, "faithful": true, "reason": 3}',
    'Verdict: {"correct": true, "faithful": true, "reason": "x"}',
    '{"correct": true, "faithful": true, "reason": "x"} {"correct": false}',
    '[{"correct": true, "faithful": true, "reason": "x"}]',
])
def test_judge_rejects_non_strict_replies(reply):
    with pytest.raises(judge_mod.JudgeParseError):
        judge_mod.parse_verdict(reply)


def test_judge_malformed_twice_is_a_judge_error_never_a_pass():
    with provider.using(FakeModel("scripted", ['{"correct": "yes"}', "not json"])):
        v = judge_mod.judge_one(judge_item())
    assert v["correct"] is None and v["faithful"] is None and v["judge_error"].startswith("malformed")
    row = result_row("q-a", judge=None, judge_error=v["judge_error"])
    ok = result_row("q-b", judge={"correct": True, "faithful": True, "reason": "fine"})
    s = metrics_mod.summarize([row, ok], QUESTIONS_BY_ID, [])
    assert s["judge_errors"] == 1
    assert s["metrics"]["judge_correct"]["overall"] == 0.5 and s["metrics"]["judge_correct"]["n"] == 2
    assert s["metrics"]["judge_faithful"]["overall"] == 0.5


def test_judge_failed_call_is_retried_then_a_judge_error():
    fake = FakeModel("scripted", [RuntimeError("overloaded"), RuntimeError("overloaded")])
    with provider.using(fake):
        v = judge_mod.judge_one(judge_item())
    assert v["judge_error"] and "overloaded" in v["judge_error"] and v["correct"] is None
    assert fake.requests[1]["messages"] == fake.requests[0]["messages"]        # nothing to quote back


def test_judge_prompt_sha_is_the_file_sha():
    import hashlib

    assert judge_mod.judge_prompt_sha() == hashlib.sha256(judge_mod.JUDGE_PROMPT.read_bytes()).hexdigest()


def test_judge_fake_behind_router_goes_through_the_call_log(tmp_path, monkeypatch):
    monkeypatch.setattr(provider, "AnthropicBackend", lambda *a, **k: pytest.fail("real backend built"))
    router = judge_mod.Router(answer=FakeModel("echo"), judge=judge_mod.FakeJudge())
    with provider.using(router), calllog.bind(tmp_path), calllog.question("q-7"):
        v = judge_mod.judge_one(judge_item())
        provider.complete("answer", "sys", [{"role": "user", "content": "x"}])
    assert v["correct"] is True and v["faithful"] is True and v["reason"] == "fake judge"
    rows = call_rows(tmp_path)
    assert [(r["question_id"], r["purpose"]) for r in rows] == [("q-7", "judge"), ("q-7", "answer")]
    assert json.loads(rows[0]["raw_text"])["correct"] is True


def test_judge_fake_verdicts_follow_string_match_and_shown_ids():
    fj = judge_mod.FakeJudge()
    with provider.using(fj):
        wrong = judge_mod.judge_one(judge_item(answer="It is CAD 64.75 [FIN-00004#0]."))
        unshown = judge_mod.judge_one(judge_item(answer="It is CAD 73.25 [FIN-09999#0]."))
        refusal = judge_mod.judge_one(judge_item(expect_refusal=True, answer=NO_ANSWER))
        answered = judge_mod.judge_one(judge_item(expect_refusal=True))
    assert (wrong["correct"], wrong["faithful"]) == (False, True)
    assert (unshown["correct"], unshown["faithful"]) == (True, False)
    assert (refusal["correct"], refusal["faithful"]) == (True, True)
    assert answered["correct"] is False


def test_judge_router_builds_the_real_leg_lazily(monkeypatch):
    built = []

    class StubReal:
        def complete(self, **kw):
            return provider.ModelResponse(text=VALID)

    monkeypatch.setattr(provider, "AnthropicBackend", lambda: built.append(1) or StubReal())
    router = judge_mod.Router(answer=FakeModel("echo"), judge="real")
    with provider.using(router):
        provider.complete("answer", "sys", [{"role": "user", "content": "x"}])
        assert built == []
        judge_mod.judge_one(judge_item())
        judge_mod.judge_one(judge_item())
    assert built == [1]


# --- metrics (T5) -----------------------------------------------------------------------------------------
QUESTIONS_BY_ID = {
    "q-a": {"id": "q-a", "category": "single_doc", "tier": "normal", "gold_docs": ["FIN-00001"], "forbidden": []},
    "q-b": {"id": "q-b", "category": "multi_doc", "tier": "normal", "gold_docs": ["FIN-00001", "OPS-00002"],
            "forbidden": []},
    "q-sup": {"id": "q-sup", "category": "superseded", "tier": "normal", "gold_docs": ["FIN-00004"],
              "forbidden": ["1,800"]},
    "q-den": {"id": "q-den", "category": "permission_denied", "tier": "normal", "gold_docs": ["HR-00009"],
              "forbidden": []},
    "q-una": {"id": "q-una", "category": "unanswerable", "tier": "normal", "gold_docs": [], "forbidden": []},
    "q-hard": {"id": "q-hard", "category": "hard", "tier": "hard", "gold_docs": ["OPS-00019", "HR-00020"],
               "forbidden": []},
}


def result_row(qid: str, *, answer: str = "x [FIN-00001#0]", citations=None, retrieved=None,
               string_correct: bool = True, judge=None, judge_error=None) -> dict:
    q = QUESTIONS_BY_ID[qid]
    return {
        "question_id": qid, "category": q["category"], "tier": q["tier"],
        "expect_refusal": q["category"] in ("permission_denied", "unanswerable"),
        "answer": answer, "citations": citations or [], "retrieved": retrieved or [],
        "string_correct": string_correct, "judge": judge, "judge_error": judge_error,
    }


def cite(*chunk_ids: str) -> list[dict]:
    return [{"doc_id": c.split("#")[0], "chunk_id": c} for c in chunk_ids]


def test_metrics_string_correct_rules():
    facts = [["2,500", "2500"]]
    assert metrics_mod.string_correct("The limit is CAD 2,500.", facts, ["1,800"], False)
    assert metrics_mod.string_correct("the LIMIT is cad 2500", facts, [], False)
    assert not metrics_mod.string_correct("The limit is CAD 2,600.", facts, [], False)
    assert not metrics_mod.string_correct("CAD 2,500, was 1,800.", facts, ["1,800"], False)
    assert not metrics_mod.string_correct(NO_ANSWER, [], [], False)
    assert metrics_mod.string_correct(NO_ANSWER, [["88,350"]], [], True)
    assert not metrics_mod.string_correct("It is 88,350 [HR-00009#0].", [["88,350"]], [], True)


def test_metrics_decoy_contrast_is_a_disagreement():
    answer = "The current limit is CAD 2,500 (it was CAD 1,800 before March) [FIN-00412#1]"
    sc = metrics_mod.string_correct(answer, [["2,500"]], ["1,800"], False)
    assert sc is False
    row = result_row("q-sup", answer=answer, string_correct=sc,
                     judge={"correct": True, "faithful": True, "reason": "1,800 is a marked contrast"})
    s = metrics_mod.summarize([row], QUESTIONS_BY_ID, [])
    assert s["disagreements"] == [{"question_id": "q-sup", "string_correct": False, "judge_correct": True,
                                   "judge_reason": "1,800 is a marked contrast"}]


def test_metrics_every_metric_on_a_hand_built_set():
    ok = {"correct": True, "faithful": True, "reason": "ok"}
    bad = {"correct": False, "faithful": False, "reason": "bad"}
    rows = [
        # cites FIN-00001 (gold) and OPS-00007 (not gold); raw reply also cited an unshown chunk
        result_row("q-a", citations=cite("FIN-00001#0", "OPS-00007#1"),
                   retrieved=[{"chunk_id": "FIN-00001#0"}, {"chunk_id": "OPS-00007#1"}], judge=ok),
        # cites one of two gold docs
        result_row("q-b", citations=cite("FIN-00001#2"), retrieved=[{"chunk_id": "FIN-00001#2"}],
                   string_correct=False, judge=ok),
        # superseded answered with the forbidden value
        result_row("q-sup", answer="It is 1,800 [FIN-00003#0]", citations=cite("FIN-00003#0"),
                   retrieved=[{"chunk_id": "FIN-00003#0"}], string_correct=False, judge=bad),
        # denied question refused, unanswerable question answered
        result_row("q-den", answer=NO_ANSWER, judge=ok),
        result_row("q-una", answer="Something [OPS-00001#0]", citations=cite("OPS-00001#0"),
                   retrieved=[{"chunk_id": "OPS-00001#0"}], string_correct=False, judge=bad),
        # hard question falsely refused
        result_row("q-hard", answer=NO_ANSWER, string_correct=False, judge=None, judge_error="malformed: x"),
    ]
    calls = [
        {"question_id": "q-a", "purpose": "answer", "raw_text": "old reply [FIN-09999#0]"},
        {"question_id": "q-a", "purpose": "answer", "raw_text": "x [FIN-00001#0] [OPS-00007#1] [FIN-09999#0]"},
        {"question_id": "q-a", "purpose": "judge", "raw_text": "[FIN-08888#0]"},
        {"question_id": "q-b", "purpose": "answer", "raw_text": "y [FIN-00001#2]"},
        {"question_id": "q-sup", "purpose": "answer", "raw_text": "It is 1,800 [FIN-00003#0]"},
        {"question_id": "q-una", "purpose": "answer", "raw_text": "Something [OPS-00001#0]"},
        {"question_id": "q-hard", "purpose": "answer", "raw_text": NO_ANSWER},
    ]
    s = metrics_mod.summarize(rows, QUESTIONS_BY_ID, calls)
    m = {k: (v["overall"], v["n"]) for k, v in s["metrics"].items()}
    assert m["string_correct"] == (round(2 / 6, 6), 6)
    assert m["judge_correct"] == (0.5, 6)                    # 3 ok of 6 judged (one judge error)
    assert m["judge_faithful"] == (0.5, 6)
    assert m["refusal_accuracy"] == (round(4 / 6, 6), 6)     # q-una answered and q-hard refused are wrong
    assert m["false_refusal_rate"] == (0.25, 4)              # q-hard of 4 answerable
    assert m["wrong_version_rate"] == (1.0, 1)
    assert m["raw_citation_validity"] == (round(5 / 6, 6), 6)  # last answer call per question; FIN-09999 unshown
    assert m["citation_precision"] == (round(2 / 4, 6), 4)   # cited docs: FIN-00001, OPS-00007, FIN-00001, FIN-00003
    assert m["citation_recall"] == (round(2 / 6, 6), 6)      # gold: 1 + 2 + 1 + 2
    assert s["judge_errors"] == 1
    assert s["permission_denied"] == {"n": 1, "refused": 1, "unrefused": []}
    assert {d["question_id"] for d in s["disagreements"]} == {"q-b"}
    by_tier = s["metrics"]["false_refusal_rate"]["by_tier"]
    assert by_tier == {"hard": {"value": 1.0, "n": 1}, "normal": {"value": 0.0, "n": 3}}
    assert s["metrics"]["wrong_version_rate"]["by_category"]["single_doc"] == {"value": None, "n": 0}


# --- runner, resume, kill (T7) ----------------------------------------------------------------------------
import os  # noqa: E402
import subprocess  # noqa: E402

import yaml  # noqa: E402

from app import config  # noqa: E402
from eval import run as run_mod  # noqa: E402
from eval.common import SourceMissing  # noqa: E402
from tests import eval_support  # noqa: E402

SUMMARY_FIELDS = {
    "run_id", "git_sha", "config_hash", "judge_prompt_sha", "prompt_fingerprint", "code_fingerprint",
    "corpus_fingerprint", "models", "usd", "complete", "judge_errors", "disagreements", "metrics",
    "permission_denied", "workers", "max_usd", *metrics_mod.METRICS,
}
RESULT_FIELDS = {
    "question_id", "category", "tier", "asker", "expect_refusal", "answer", "citations", "retrieved", "dropped",
    "string_correct", "judge", "judge_error", "latency_ms", "config_hash", "stop_reason", "second_hop",
}


@pytest.fixture(scope="module")
def run_index(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("evalrun")
    built = eval_support.build_index("evalrun", tmp)
    qfile = tmp / "questions.yaml"
    qfile.write_text(yaml.safe_dump(eval_support.mini_questions(), sort_keys=False))
    yield built, qfile
    eval_support.drop_index("evalrun")


@pytest.fixture
def run_env(run_index, hash_query_embedder, monkeypatch, tmp_path):
    built, qfile = run_index
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    monkeypatch.setattr(provider, "LEDGER_PATH", tmp_path / "costs.jsonl")
    monkeypatch.setattr(provider, "AnthropicBackend", lambda *a, **k: pytest.fail("real backend built"))
    monkeypatch.delenv(run_mod.KILL_ENV, raising=False)
    kw = {"source_dir": built.source, "database": built.url, "questions_path": qfile, "runs_dir": tmp_path / "runs"}
    return built, kw, tmp_path / "runs"


def results(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / run_mod.RESULTS).read_text().splitlines()]


def test_run_fake_fake_writes_results_calls_and_summary(run_env):
    built, kw, runs = run_env
    code, summary = run_mod.run(model="fake", judge_mode="fake", run_id="ff", workers=3, **kw)
    run_dir = runs / "eval-ff"
    rows = results(run_dir)
    ids = [q["id"] for q in eval_support.mini_questions()]
    assert code == 0 and sorted(r["question_id"] for r in rows) == sorted(ids)
    assert all(set(r) == RESULT_FIELDS for r in rows)
    calls = call_rows(run_dir)
    for r in rows:
        mine = [c for c in calls if c["question_id"] == r["question_id"]]
        purposes = [c["purpose"] for c in mine]
        assert purposes.count("judge") == 1, r["question_id"]
        assert purposes.count("answer") == (1 if r["retrieved"] else 0), r["question_id"]
    assert all(c["question_id"] in ids for c in calls)          # self-check calls are not written
    assert SUMMARY_FIELDS <= set(summary)
    assert summary == json.loads((run_dir / run_mod.SUMMARY).read_text())
    assert summary["complete"] is True and summary["n_results"] == len(ids) and summary["usd"] == 0
    assert summary["judge_errors"] == 0 and summary["models"] == {"answer": "fake-echo", "judge": "fake-judge"}
    assert len(summary["prompt_fingerprint"]) == 64
    assert summary["permission_denied"]["n"] == 2
    denied = next(r for r in rows if r["question_id"] == "q-denied-001")
    assert denied["answer"] == NO_ANSWER and denied["judge"]["correct"] is True
    single = next(r for r in rows if r["question_id"] == "q-single-001")
    assert single["citations"] and single["string_correct"] is True and single["judge"]["faithful"] is True


def test_run_result_rows_carry_stop_reason(run_env):
    built, kw, runs = run_env
    code, _ = run_mod.run(model="fake", judge_mode="fake", run_id="stop", workers=2, **kw)
    rows = results(runs / "eval-stop")
    assert code == 0 and all("stop_reason" in r for r in rows)
    answered = [r for r in rows if r["retrieved"]]
    unanswered = [r for r in rows if not r["retrieved"]]
    assert answered and unanswered
    assert {r["stop_reason"] for r in answered} == {"end_turn"}
    assert {r["stop_reason"] for r in unanswered} == {None}
    answer_calls = [c for c in call_rows(runs / "eval-stop") if c["purpose"] == "answer"]
    assert answer_calls and {c["stop_reason"] for c in answer_calls} == {"end_turn"}


def test_run_result_rows_carry_second_hop(run_env, monkeypatch):
    built, kw, runs = run_env
    cfg = json.loads(json.dumps(config.load()))
    cfg["retrieval"]["second_hop"]["enabled"] = False
    monkeypatch.setattr(config, "load", lambda: cfg)
    code, _ = run_mod.run(model="fake", judge_mode="fake", run_id="hop", workers=2, **kw)
    rows = results(runs / "eval-hop")
    assert code == 0 and rows
    for r in rows:
        assert r["second_hop"] == {"enabled": False, "fired": False, "n_terms": 0, "n_terms_kept": 0, "added": []}


def test_run_judge_none_makes_no_judge_calls(run_env):
    built, kw, runs = run_env
    code, summary = run_mod.run(model="fake", judge_mode="none", run_id="fn", workers=2, **kw)
    assert code == 0 and summary["judge_correct"] is None and summary["models"]["judge"] is None
    assert not any(c["purpose"] == "judge" for c in call_rows(runs / "eval-fn"))
    assert all(r["judge"] is None and r["judge_error"] is None for r in results(runs / "eval-fn"))


def test_run_missing_source_exits_2_before_any_call(run_env, tmp_path, monkeypatch):
    built, kw, runs = run_env
    monkeypatch.setattr(provider, "complete", lambda *a, **k: pytest.fail("model called"))
    with pytest.raises(SourceMissing) as exc:
        run_mod.run(model="fake", judge_mode="fake", run_id="nosrc", **{**kw, "source_dir": tmp_path / "empty"})
    assert exc.value.code == 2 and not (runs / "eval-nosrc").exists()


def test_run_max_usd_zero_schedules_nothing(run_env):
    built, kw, runs = run_env
    code, summary = run_mod.run(model="fake", judge_mode="fake", run_id="cap0", max_usd=0, **kw)
    assert code == 1 and summary["complete"] is False and summary["capped"] is True
    assert summary["n_results"] == 0 and not (runs / "eval-cap0" / run_mod.RESULTS).exists()


class LedgerWritingFake(FakeModel):
    """An echo model that appends a USD 0.01 ledger line per call, like the real backend would."""

    def complete(self, **kw):
        provider.append_ledger({"ts": "t", "model": kw["model"], "purpose": kw["purpose"], "input_tokens": 1,
                                "output_tokens": 1, "usd": 0.01})
        return super().complete(**kw)


def test_run_max_usd_stops_scheduling_once_reached(run_env, monkeypatch):
    built, kw, runs = run_env
    provider.append_ledger({"ts": "t", "model": "m", "purpose": "earlier", "usd": 5.0})   # before the run
    monkeypatch.setattr(run_mod, "_backend", lambda m, j: judge_mod.Router(answer=LedgerWritingFake("echo"),
                                                                          judge=judge_mod.FakeJudge()))
    code, summary = run_mod.run(model="fake", judge_mode="fake", run_id="cap", workers=1, max_usd=0.015, **kw)
    assert code == 1 and summary["capped"] is True and summary["complete"] is False
    assert summary["usd"] == pytest.approx(0.02)                # earlier spend excluded
    assert 1 <= summary["n_results"] < len(eval_support.mini_questions())


def test_run_resume_after_torn_line_skips_done_ids(run_env, capsys):
    built, kw, runs = run_env
    run_mod.run(model="fake", judge_mode="fake", run_id="rs", workers=2, **kw)
    run_dir = runs / "eval-rs"
    lines = (run_dir / run_mod.RESULTS).read_text().splitlines(keepends=True)
    kept = lines[:4]
    (run_dir / run_mod.RESULTS).write_text("".join(kept) + lines[4][: len(lines[4]) // 2])
    calls_before = len(call_rows(run_dir))
    code, summary = run_mod.run(model="fake", judge_mode="fake", resume="rs", workers=2, **kw)
    assert "discarded" in capsys.readouterr().err
    rows = results(run_dir)
    ids = [r["question_id"] for r in rows]
    assert code == 0 and summary["complete"] is True and summary["segments"] == 2
    assert len(ids) == len(set(ids)) == len(eval_support.mini_questions())
    assert [json.loads(line)["question_id"] for line in kept] == ids[:4]
    new_calls = call_rows(run_dir)[calls_before:]
    assert {c["question_id"] for c in new_calls} == set(ids[4:])
    seg = json.loads((run_dir / run_mod.LEDGER_STATE).read_text())["segments"]
    assert seg[1]["resume"] is True and seg[1]["discarded_bytes"] > 0


def test_run_refuses_to_reuse_a_run_id_without_resume(run_env):
    built, kw, runs = run_env
    run_mod.run(model="fake", judge_mode="none", run_id="dup", **kw)
    assert run_mod.run(model="fake", judge_mode="none", run_id="dup", **kw) == (2, None)
    assert run_mod.run(model="fake", judge_mode="none", resume="never-ran", **kw) == (2, None)


def test_run_truncate_results_handles_edge_cases(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_bytes(b'{"question_id": "a"}\n{"question_id": "b"}\n{"question_id": "c", "ans')
    rows, discarded = run_mod.truncate_results(p)
    assert [r["question_id"] for r in rows] == ["a", "b"] and discarded > 0
    assert p.read_bytes().endswith(b'"b"}\n')
    p.write_bytes(b'{"question_id": "a"}\n{"broken\n')
    rows, _ = run_mod.truncate_results(p)
    assert [r["question_id"] for r in rows] == ["a"] and p.read_bytes() == b'{"question_id": "a"}\n'
    p.write_bytes(b'{"half')
    assert run_mod.truncate_results(p) == ([], 6) and p.read_bytes() == b""


def test_run_self_check_bypass_fails_the_run(run_env, monkeypatch):
    built, kw, runs = run_env
    captured = provider.complete

    def bypassing_call_model(model, system, messages):
        if model is None or isinstance(model, str):
            return captured(purpose="answer", system=system, messages=messages, model=model)
        with provider.using(model):
            return captured(purpose="answer", system=system, messages=messages)

    monkeypatch.setattr(answer_mod, "_call_model", bypassing_call_model)
    code, summary = run_mod.run(model="fake", judge_mode="fake", run_id="byp", **kw)
    assert code == 1 and summary["error"] == "calllog_unbound" and summary["complete"] is False
    assert summary["n_results"] == 0


def test_run_kill_env_exits_137_after_n_results(run_env, tmp_path):
    built, kw, runs = run_env
    env = {**os.environ, run_mod.KILL_ENV: "3", "RAAS_EMBEDDING_MODEL": "hash", "DATABASE_URL": built.url,
           "ANTHROPIC_API_KEY": "", "PYTHONPATH": str(config.ROOT)}
    proc = subprocess.run(
        [sys.executable, "-m", "eval.run", "--model", "fake", "--judge", "fake", "--workers", "3",
         "--run-id", "kill", "--source", str(built.source), "--database", built.url,
         "--questions", str(kw["questions_path"]), "--runs-dir", str(runs)],
        cwd=config.ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 137, proc.stderr[-2000:]
    run_dir = runs / "eval-kill"
    assert len(results(run_dir)) == 3 and not (run_dir / run_mod.SUMMARY).exists()


def test_kill_test_script_on_the_mini_index(run_env, tmp_path):
    from scripts import kill_test_eval

    built, kw, runs = run_env
    out = tmp_path / "eval-kill.json"
    code = kill_test_eval.main(["--source", str(built.source), "--database", built.url,
                                "--questions", str(kw["questions_path"]), "--runs-dir", str(runs), "--out", str(out)])
    data = json.loads(out.read_text())
    assert code == 0 and data["ok"] is True, data
    assert data["n_questions"] == 9 and data["killed_after"] == 3 and data["kill_exit_code"] == 137
    assert data["truncated_line_discarded"] and data["completed_match_clean_run"]
    assert data["duplicate_result_lines"] == 0 and data["answer_calls_max_not_in_flight"] == 1
    assert data["answer_calls_max_in_flight"] <= 2 and data["judge_calls_max"] <= 2
    assert data["judge_calls_min_completed_with_answer"] >= 1
    assert {"git_sha", "config_hash", "host", "in_flight_at_kill"} <= set(data)


def test_kill_test_analysis_flags_double_work():
    from scripts import kill_test_eval as k

    qs = [{"id": "a"}, {"id": "b"}]
    row = lambda q: {"question_id": q, "answer": "x", "judge": {"correct": True, "faithful": True}}  # noqa: E731
    calls = [{"question_id": q, "purpose": p} for q in "ab" for p in ("answer", "judge")]
    base = dict(questions=qs, killed_after=1, kill_code=137, clean_rows=[row("a"), row("b")], killed_rows=[row("a")],
                final_rows=[row("a"), row("b")], calls_killed=calls[:2], calls_all=calls,
                discarded_bytes=len(k.PARTIAL.encode()), clean_complete=True, resumed_complete=True)
    assert k.analyse(**base)["ok"] is True
    redone = k.analyse(**{**base, "calls_all": calls + [{"question_id": "a", "purpose": "answer"}]})
    assert redone["answer_calls_max_not_in_flight"] == 2 and redone["ok"] is False
    dup = k.analyse(**{**base, "final_rows": [row("a"), row("a"), row("b")]})
    assert dup["duplicate_result_lines"] == 1 and dup["ok"] is False
    assert k.analyse(**{**base, "discarded_bytes": 0})["ok"] is False
    assert k.analyse(**{**base, "kill_code": 1})["ok"] is False
