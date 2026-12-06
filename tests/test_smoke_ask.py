"""scripts.smoke_ask: question selection, the call counter, and the --fake end-to-end run (AC-13)."""

from __future__ import annotations

import re
import sys
import types

import pytest
import yaml

from app import answer as answer_mod
from app import config, provider
from scripts import smoke_ask

TOKEN_LIKE = re.compile(r"[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{30,}")


def q(qid: str, category: str, asker: str = "u012", question: str = "depot safety policy", gold=None) -> dict:
    return {"id": qid, "category": category, "asker": asker, "question": question, "gold_docs": list(gold or [])}


# --- selection --------------------------------------------------------------------------------------------
def test_select_first_four_single_doc_and_first_denied_in_file_order():
    qs = [
        q("d1", "permission_denied"), q("m1", "multi_doc"), q("s1", "single_doc"), q("s2", "single_doc"),
        q("u1", "unanswerable"), q("s3", "single_doc"), q("d2", "permission_denied"), q("s4", "single_doc"),
        q("s5", "single_doc"), q("h1", "hard"),
    ]
    assert [x["id"] for x in smoke_ask.select(qs)] == ["d1", "s1", "s2", "s3", "s4"]


@pytest.mark.parametrize("qs", [
    [q("s1", "single_doc"), q("s2", "single_doc"), q("s3", "single_doc"), q("d1", "permission_denied")],
    [q(f"s{i}", "single_doc") for i in range(6)],
    [],
])
def test_select_refuses_when_the_file_lacks_the_pinned_questions(qs):
    with pytest.raises(ValueError):
        smoke_ask.select(qs)


def test_select_on_the_committed_questions_file():
    picked = smoke_ask.select(smoke_ask.load_questions(smoke_ask.QUESTIONS_PATH))
    assert [x["id"] for x in picked] == ["q-single-001", "q-single-002", "q-single-003", "q-single-004",
                                         "q-denied-001"]


# --- the call counter -------------------------------------------------------------------------------------
def test_counting_complete_rebinds_aliases_and_restores_them(monkeypatch):
    original = provider.complete
    alias = types.ModuleType("smoke_alias_mod")
    alias.complete = original
    alias.other = len
    monkeypatch.setitem(sys.modules, "smoke_alias_mod", alias)
    with provider.using(provider.FakeModel()):
        with smoke_ask.counting_complete() as calls:
            assert provider.complete is not original and alias.complete is provider.complete
            provider.complete("answer", "s", [{"role": "user", "content": "q"}])
            alias.complete("answer", "s", [{"role": "user", "content": "q"}])
    assert calls == ["answer", "answer"]
    assert provider.complete is original and alias.complete is original and alias.other is len


def test_counting_complete_restores_after_an_error():
    original = provider.complete
    with pytest.raises(RuntimeError):
        with smoke_ask.counting_complete():
            raise RuntimeError("boom")
    assert provider.complete is original


# --- --fake end to end ------------------------------------------------------------------------------------
@pytest.fixture
def smoke_env(app_index, hash_query_embedder, token_secret, monkeypatch, tmp_path):
    ledger = tmp_path / "costs.jsonl"
    ledger.write_text('{"model":"claude-haiku-5-5","purpose":"answer","input_tokens":1,"output_tokens":1,"usd":0.5}\n')
    monkeypatch.setattr(provider, "LEDGER_PATH", ledger)
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    monkeypatch.setenv("DATABASE_URL", app_index.url)
    monkeypatch.delenv("RAAS_SOURCE_DIR", raising=False)
    return app_index, ledger, tmp_path


def write_questions(path, singles: list[dict], denied: dict) -> None:
    qs = [q("m1", "multi_doc", asker="u999"), *singles[:2], q("d0x", "unanswerable", asker="u999"),
          *singles[2:], q("s-extra", "single_doc", asker="u999"), denied,
          q("d-extra", "permission_denied", asker="u999")]
    path.write_text(yaml.safe_dump(qs, sort_keys=False))


def permitted(gold: list[str]) -> list[dict]:
    texts = ["depot safety policy", "finance policy note", "engineering runbook", "hr policy memo"]
    return [q(f"s{i}", "single_doc", asker="u012", question=t, gold=gold) for i, t in enumerate(texts, 1)]


def test_smoke_fake_runs_end_to_end(smoke_env, capsys):
    idx, ledger, tmp = smoke_env
    path = tmp / "questions.yaml"
    write_questions(path, permitted(idx.info["doc_ids"]), q("d1", "permission_denied", asker="u010"))
    original = provider.complete

    rc = smoke_ask.main(["--fake", "--questions", str(path), "--source", str(idx.source)])
    out = capsys.readouterr().out

    assert rc == 0, out
    assert provider.complete is original
    for qid in ("s1", "s2", "s3", "s4", "d1"):
        assert f"[{qid}] " in out
    for qid in ("m1", "d0x", "s-extra", "d-extra"):
        assert f"[{qid}] " not in out
    assert out.count(" PASS\n") == 5
    assert config.get("answer.no_answer") in out
    assert "model calls: 4 " in out and "(+0, expected +0)" in out and "USD added: 0.000000" in out
    assert ledger.read_text().count("\n") == 1
    assert "Bearer" not in out and not TOKEN_LIKE.search(out)
    assert "smoke_ask: PASS" in out


@pytest.mark.parametrize("case", ["denied_asker_can_open", "no_gold_cited", "unknown_asker"])
def test_smoke_fake_fails_closed(smoke_env, capsys, case):
    idx, _, tmp = smoke_env
    gold, denied = idx.info["doc_ids"], q("d1", "permission_denied", asker="u010")
    singles = permitted(gold)
    if case == "denied_asker_can_open":
        denied = q("d1", "permission_denied", asker="u012")
    elif case == "no_gold_cited":
        singles = permitted(["ZZZ-99999"])
    else:
        singles[0] = q("s1", "single_doc", asker="u999", gold=gold)
    path = tmp / "questions.yaml"
    write_questions(path, singles, denied)

    rc = smoke_ask.main(["--fake", "--questions", str(path), "--source", str(idx.source)])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "smoke_ask: FAIL" in out


def test_smoke_refuses_without_token_secret(smoke_env, monkeypatch, capsys):
    idx, _, tmp = smoke_env
    monkeypatch.setenv("RAAS_TOKEN_SECRET", "short")
    path = tmp / "questions.yaml"
    write_questions(path, permitted(idx.info["doc_ids"]), q("d1", "permission_denied", asker="u010"))
    assert smoke_ask.main(["--fake", "--questions", str(path), "--source", str(idx.source)]) != 0
