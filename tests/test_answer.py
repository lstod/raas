"""answer(): citations, no-answer text, the answer log, revocation end to end (AC-6..AC-9, AC-14)."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import pytest

from app import answer as answer_mod
from app import config, db, provider, retrieval
from app import second_hop as sh
from app.answer import CITATION_RE, answer, finalize, strip_invalid_citations
from app.provider import FakeModel, ModelResponse
from app.retrieval import Hit
from corpus import directory as dirmod
from scripts.mutate_corpus import doc_event, inventory, load_directory, membership_change, write_sidecar

NO_ANSWER = config.get("answer.no_answer")
HEADER = re.compile(r"^\[([A-Z]{2,5}-\d{5}#\d+)\] ", re.M)


class Responder:
    """A backend whose reply is computed from the request (e.g. to cite a chunk it was actually shown)."""

    def __init__(self, fn, stop_reason: str | None = None):
        self.fn = fn
        self.stop_reason = stop_reason
        self.requests: list[dict] = []

    def complete(self, **kw) -> ModelResponse:
        self.requests.append(kw)
        return ModelResponse(text=self.fn(shown_ids(kw)), input_tokens=11, output_tokens=7,
                             stop_reason=self.stop_reason)


def shown_ids(request: dict) -> list[str]:
    return HEADER.findall(request["messages"][0]["content"][0]["text"])


@pytest.fixture
def env(app_index, hash_query_embedder, monkeypatch, tmp_path):
    log = tmp_path / "answers.jsonl"
    monkeypatch.setattr(answer_mod, "LOG_PATH", log)
    monkeypatch.setenv("DATABASE_URL", app_index.url)
    monkeypatch.delenv("RAAS_SOURCE_DIR", raising=False)
    return app_index, log


def log_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def docs(source: Path) -> list[dict]:
    return [d for d in inventory(source)]


def can_open(source: Path, user: str, meta: dict) -> bool:
    return dirmod.can_open(meta["acl"], dirmod.principals(load_directory(source), user))


def pick_doc(source: Path, acl: list[str]) -> dict:
    superseded = {d["meta"]["supersedes"] for d in docs(source) if d["meta"].get("supersedes")}
    return next(d for d in docs(source)
                if d["meta"]["acl"] == acl and d["meta"]["doc_id"] not in superseded and not d["meta"].get("supersedes"))


def hit(chunk_id: str, text: str = "Some text about depots.", title: str = "T") -> Hit:
    return Hit(chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], title=title, text=text, score=1.0, effective_date="2026-01-01")


# --- post-processing (no database) ------------------------------------------------------------------------
def test_invalid_citation_stripped_and_valid_kept():
    shown = [hit("FIN-00001#0", text="x" * 500), hit("OPS-00002#1")]
    text, cites = finalize("Limit is CAD 75 [FIN-00001#0] [FIN-99999#3]. Depots close at 6 [OPS-00002#1].", shown)
    assert text == "Limit is CAD 75 [FIN-00001#0]. Depots close at 6 [OPS-00002#1]."
    assert [c["chunk_id"] for c in cites] == ["FIN-00001#0", "OPS-00002#1"]
    assert cites[0] == {"doc_id": "FIN-00001", "chunk_id": "FIN-00001#0", "title": "T", "quote": "x" * config.get("answer.quote_chars")}


def test_citations_deduplicated_in_first_cited_order():
    shown = [hit("FIN-00001#0"), hit("OPS-00002#1")]
    _, cites = finalize("A [OPS-00002#1]. B [FIN-00001#0]. C [OPS-00002#1].", shown)
    assert [c["chunk_id"] for c in cites] == ["OPS-00002#1", "FIN-00001#0"]


@pytest.mark.parametrize("raw", ["The budget is CAD 412,000.", "The budget is CAD 412,000 [FIN-00001#3].",
                                 "Two ids in one bracket [OPS-00002#1, OPS-00002#1].", ""])
def test_reply_without_valid_citation_becomes_no_answer(raw):
    assert finalize(raw, [hit("OPS-00002#1")]) == (NO_ANSWER, [])


def test_no_answer_reply_passes_through():
    assert finalize(f"  {NO_ANSWER}\n", [hit("OPS-00002#1")]) == (NO_ANSWER, [])


def test_strip_reports_only_shown_ids():
    text, cited = strip_invalid_citations("x [AB-00001#0] y [ZZZ-00002#4].", {"ZZZ-00002#4"})
    assert cited == ["ZZZ-00002#4"] and "[AB-00001#0]" not in text


def test_system_prompt_names_the_configured_no_answer_text():
    prompt = answer_mod.system_prompt()
    assert NO_ANSWER in prompt and answer_mod.NO_ANSWER_SLOT not in prompt


# --- answer() on the sourcegen index ----------------------------------------------------------------------
def test_request_has_one_user_message_with_sources_and_question_blocks(env):
    idx, _ = env
    fake = FakeModel()
    doc = pick_doc(idx.source, ["grp-all-staff"])
    res = answer("u012", doc["meta"]["title"], model=fake, source_dir=idx.source)
    assert len(fake.requests) == 1
    req = fake.requests[0]
    assert req["system"] == answer_mod.system_prompt() and req["tools"] is None
    assert len(req["messages"]) == 1 and req["messages"][0]["role"] == "user"
    blocks = req["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["text", "text"]
    assert blocks[0]["text"].startswith("<sources>\n") and blocks[0]["text"].endswith("\n</sources>")
    assert blocks[1]["text"] == f"<question>\n{doc['meta']['title']}\n</question>"
    assert "<question>" not in blocks[0]["text"] and "<sources>" not in blocks[1]["text"]
    assert shown_ids(req) == [h.chunk_id for h in res.retrieved]
    first = res.retrieved[0]
    assert f"[{first.chunk_id}] {first.title} (effective {first.effective_date})\n{first.text}" in blocks[0]["text"]
    assert doc["meta"]["doc_id"] in {h.doc_id for h in res.retrieved}
    assert 0 < len(res.retrieved) <= config.get("retrieval.top_k")
    assert res.config_hash == config.config_hash()


def test_echo_answer_cites_shown_chunks(env):
    idx, _ = env
    doc = pick_doc(idx.source, ["grp-all-staff"])
    res = answer("u012", doc["meta"]["title"], model=FakeModel(), source_dir=idx.source)
    assert res.answer != NO_ANSWER
    shown = {h.chunk_id for h in res.retrieved}
    assert res.citations and {c["chunk_id"] for c in res.citations} <= shown
    assert all(set(c) == {"doc_id", "chunk_id", "title", "quote"} for c in res.citations)


def test_unshown_citation_stripped_end_to_end(env):
    idx, _ = env
    responder = Responder(lambda ids: f"The answer is here [{ids[0]}] and also [FIN-99999#3].")
    res = answer("u012", "depot safety policy", model=responder, source_dir=idx.source)
    assert len(responder.requests) == 1
    assert "FIN-99999#3" not in res.answer
    assert [c["chunk_id"] for c in res.citations] == [res.retrieved[0].chunk_id]


def test_uncited_reply_replaced_end_to_end(env):
    idx, _ = env
    res = answer("u012", "depot safety policy", model=Responder(lambda ids: "Depots close at 6pm."), source_dir=idx.source)
    assert (res.answer, res.citations) == (NO_ANSWER, [])
    assert res.retrieved


@pytest.mark.parametrize("user", ["u010", "u999"])
def test_nothing_permitted_makes_no_model_call(env, user):
    idx, log = env
    fake = FakeModel()
    res = answer(user, "What is the approved budget?", model=fake, source_dir=idx.source)
    assert fake.requests == []
    assert (res.answer, res.citations, res.retrieved) == (NO_ANSWER, [], [])
    assert log_rows(log)[-1]["input_tokens"] == 0


def test_no_answer_identical_for_nothing_permitted_and_unanswered(env):
    idx, _ = env
    nothing = answer("u010", "depot safety policy", model=FakeModel(), source_dir=idx.source)
    said_no = answer("u012", "depot safety policy", model=Responder(lambda ids: NO_ANSWER), source_dir=idx.source)
    uncited = answer("u012", "depot safety policy", model=Responder(lambda ids: "No idea."), source_dir=idx.source)
    assert said_no.retrieved and uncited.retrieved
    wire = [json.dumps({"answer": r.answer, "citations": r.citations}).encode() for r in (nothing, said_no, uncited)]
    assert wire[0] == wire[1] == wire[2]


def test_missing_source_dir_drops_every_hit_without_a_model_call(env, tmp_path):
    fake = FakeModel()
    res = answer("u012", "depot safety policy", model=fake, source_dir=tmp_path / "missing")
    assert fake.requests == [] and res.answer == NO_ANSWER
    assert res.retrieved == [] and res.dropped


def test_log_line_has_ids_and_counts_but_no_text(env):
    idx, log = env
    canaries = json.loads((idx.source / "_canaries.json").read_text())
    doc = pick_doc(idx.source, ["grp-finance-ap"])
    canary = next(c for c, d in canaries.items() if d == doc["meta"]["doc_id"])
    question = doc["meta"]["title"]
    res = answer("u003", question, model=FakeModel(), source_dir=idx.source)
    assert canary in res.answer                       # the echo model really saw the restricted text
    rows = log_rows(log)
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {"run_id", "user_id", "question", "retrieved", "cited", "dropped", "input_tokens",
                        "output_tokens", "stop_reason", "second_hop", "latency_ms", "config_hash"}
    assert row["run_id"] == res.run_id and row["user_id"] == "u003" and row["question"] == question
    assert row["retrieved"] == [h.chunk_id for h in res.retrieved]
    assert row["cited"] == [c["chunk_id"] for c in res.citations]
    assert row["config_hash"] == res.config_hash and row["input_tokens"] > 0
    line = log.read_text()
    for c in canaries:
        assert c not in line
    sentences = {s.strip() for h in res.retrieved for s in re.split(r"(?<=[.!?])\s+", h.text)
                 if len(s.split()) >= 5 and question not in s}
    assert sentences
    for s in sentences:
        assert s not in line
    assert res.answer not in line


@pytest.mark.parametrize("make_reply", [
    lambda ids: f"Depots close at 6pm [{ids[0]}] [FIN-99999#3].",
    lambda ids: "Depots close at 6pm.",
    lambda ids: NO_ANSWER,
], ids=["cited", "uncited", "no_answer"])
def test_stop_reason_changes_no_delivered_answer_or_citation(env, make_reply):
    idx, log = env
    results = {}
    for stop in ("end_turn", "max_tokens", None):
        res = answer("u012", "depot safety policy", model=Responder(make_reply, stop_reason=stop), source_dir=idx.source)
        assert res.stop_reason == stop
        results[stop] = res
    delivered = {json.dumps({"answer": r.answer, "citations": r.citations}) for r in results.values()}
    assert len(delivered) == 1
    assert [r["stop_reason"] for r in log_rows(log)] == ["end_turn", "max_tokens", None]


def test_stop_reason_none_without_a_model_call(env):
    idx, log = env
    res = answer("u010", "What is the approved budget?", model=FakeModel(), source_dir=idx.source)
    assert res.stop_reason is None and log_rows(log)[-1]["stop_reason"] is None
    echoed = answer("u012", "depot safety policy", model=FakeModel(), source_dir=idx.source)
    assert echoed.stop_reason == "end_turn" and log_rows(log)[-1]["stop_reason"] == "end_turn"


SECOND_HOP_KEYS = {"enabled", "fired", "n_terms", "n_terms_kept", "added"}
FIRING_QUESTION = "Who audited fuel surcharge reconciliation?"


def pin_second_hop(monkeypatch, **settings) -> None:
    data = json.loads(json.dumps(config.load()))
    data["retrieval"]["second_hop"].update(settings)
    monkeypatch.setattr(config, "load", lambda: data)


def second_hop_on(monkeypatch) -> None:
    """Flag on, with `max_df` above the sourcegen index's size: its few names each match more than 40 chunks."""
    pin_second_hop(monkeypatch, enabled=True, max_df=100_000)


def test_second_hop_flag_off_retrieves_exactly_the_first_hop(env, monkeypatch):
    idx, log = env
    pin_second_hop(monkeypatch, enabled=False)
    with db.connect(idx.url) as conn:
        kept, dropped = retrieval._search_checked("u012", FIRING_QUESTION, conn=conn, source_dir=str(idx.source))
    res = answer("u012", FIRING_QUESTION, model=FakeModel(), source_dir=idx.source)
    assert [h.chunk_id for h in res.retrieved] == [h.chunk_id for h in kept] and res.dropped == dropped
    assert res.second_hop == {"enabled": False, "fired": False, "n_terms": 0, "n_terms_kept": 0, "added": []}
    assert log_rows(log)[-1]["second_hop"] == res.second_hop


def test_second_hop_log_row_has_the_five_keys_and_no_term_text(env, monkeypatch):
    idx, log = env
    second_hop_on(monkeypatch)
    terms = sh.extract(FIRING_QUESTION, [h for h in retrieval.search_permitted("u012", FIRING_QUESTION,
                                                                                source_dir=str(idx.source))])
    res = answer("u012", FIRING_QUESTION, model=FakeModel(), source_dir=idx.source)
    row = log_rows(log)[-1]
    assert set(row["second_hop"]) == SECOND_HOP_KEYS and row["second_hop"] == res.second_hop
    assert res.second_hop["enabled"] is True and res.second_hop["fired"] is True and terms
    blob = json.dumps(row["second_hop"])
    assert all(isinstance(c, str) and re.fullmatch(r"[A-Z]{2,5}-\d{5}#\d+", c) for c in row["second_hop"]["added"])
    for term in terms:
        assert term not in blob


def test_second_hop_flag_on_adds_only_retrieved_chunks(env, monkeypatch):
    idx, log = env
    second_hop_on(monkeypatch)
    res = answer("u012", FIRING_QUESTION, model=FakeModel(), source_dir=idx.source)
    shown = [h.chunk_id for h in res.retrieved]
    assert res.second_hop["added"] and set(res.second_hop["added"]) <= set(shown)
    assert len(shown) == len(set(shown)) <= config.get("retrieval.top_k")
    assert res.second_hop["n_terms_kept"] <= config.get("retrieval.second_hop.max_terms")
    assert len(res.second_hop["added"]) <= config.get("retrieval.second_hop.slots")


def test_retrieved_and_dropped_types(env, source_copy):
    doc = pick_doc(source_copy, ["grp-finance-ap"])
    write_sidecar(source_copy, doc["connector"], doc["path"], {**doc["meta"], "acl": ["grp-hr"]})
    res = answer("u003", doc["meta"]["title"], model=FakeModel(), source_dir=source_copy)
    assert all(isinstance(h, Hit) and h.text for h in res.retrieved)
    assert res.dropped and all(isinstance(c, str) and c.startswith(doc["meta"]["doc_id"] + "#") for c in res.dropped)


def _remove_member(source: Path, doc: dict) -> None:
    membership_change(source, "remove_member", "grp-finance-ap", "u003")


def _remove_group_from_acl(source: Path, doc: dict) -> None:
    write_sidecar(source, doc["connector"], doc["path"], {**doc["meta"], "acl": ["grp-hr"]})
    doc_event(source, doc["connector"], doc["path"], "acl", doc["meta"].get("generation"))


@pytest.mark.parametrize("user, acl, revoke", [
    ("u003", ["grp-finance-ap"], _remove_member),
    ("u006", ["grp-engineering"], _remove_group_from_acl),
], ids=["membership", "doc_acl"])
def test_revocation_applies_on_next_answer_without_reindex(env, source_copy, user, acl, revoke):
    doc = pick_doc(source_copy, acl)
    doc_id, title = doc["meta"]["doc_id"], doc["meta"]["title"]
    assert can_open(source_copy, user, doc["meta"])
    before = answer(user, title, model=FakeModel(), source_dir=source_copy)
    assert doc_id in {c["doc_id"] for c in before.citations}

    revoke(source_copy, doc)
    meta_now = json.loads((source_copy / doc["connector"] / (doc["path"] + ".meta.json")).read_text())
    assert not can_open(source_copy, user, meta_now)
    after = answer(user, title, model=FakeModel(), source_dir=source_copy)
    assert doc_id not in {h.doc_id for h in after.retrieved}
    assert doc_id not in {c["doc_id"] for c in after.citations}
    assert any(c.startswith(doc_id + "#") for c in after.dropped)


def test_recorder_rebinding_provider_complete_sees_the_call(env, monkeypatch):
    idx, _ = env
    original = provider.complete
    seen: list[tuple[tuple, dict]] = []

    def recorder(*args, **kwargs):
        seen.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(provider, "complete", recorder)
    fake = FakeModel()
    answer("u012", "depot safety policy", model=fake, source_dir=idx.source)
    assert len(seen) == 1 and len(fake.requests) == 1
    args, kwargs = seen[0]
    assert args == () and kwargs["purpose"] == "answer" and kwargs["model"] is None
    json.dumps(kwargs)                                # plain data only: no backend object in the kwargs


def test_model_id_string_is_passed_through(env, monkeypatch):
    idx, _ = env
    seen: list[dict] = []

    def recorder(**kwargs):
        seen.append(kwargs)
        return ModelResponse(text=NO_ANSWER)

    monkeypatch.setattr(provider, "complete", recorder)
    answer("u012", "depot safety policy", model="claude-sonnet-5-5", source_dir=idx.source)
    assert seen[0]["model"] == "claude-sonnet-5-5"


def test_shared_conn_is_used_and_left_open(env):
    idx, _ = env
    with db.connect(idx.url) as conn:
        first = answer("u012", "depot safety policy", model=FakeModel(), conn=conn, source_dir=idx.source)
        second = answer("u012", "depot safety policy", model=FakeModel(), conn=conn, source_dir=idx.source)
        assert not conn.closed
    assert [h.chunk_id for h in first.retrieved] == [h.chunk_id for h in second.retrieved]


def test_four_threads_leave_every_log_line_parseable(env):
    idx, log = env
    errors: list[BaseException] = []

    def work(user: str) -> None:
        try:
            for _ in range(5):
                answer(user, "depot safety policy note", model=FakeModel(), source_dir=idx.source)
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(u,)) for u in ("u001", "u003", "u006", "u012")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    rows = log_rows(log)
    assert len(rows) == 20
    assert sorted({r["user_id"] for r in rows}) == ["u001", "u003", "u006", "u012"]


def test_every_generated_doc_id_matches_the_citation_regex(tmp_path):
    from corpus import text as textmod
    from corpus.generate import generate

    out = tmp_path / "source"
    generate(out, seed=7, n_docs=400)
    ids = [d["meta"]["doc_id"] for d in inventory(out)]
    assert len(ids) >= 100
    prefixes = {i.split("-")[0] for i in ids}
    assert prefixes == {c["prefix"] for c in textmod.CONTAINERS.values()}
    connectors = {d["connector"] for d in inventory(out)}
    assert connectors == {"sharepoint", "gcs"}
    for doc_id in ids:
        assert CITATION_RE.fullmatch(f"[{doc_id}#0]"), doc_id
