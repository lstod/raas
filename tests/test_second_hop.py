"""Second-hop retrieval (spec §4 Second hop; AC-10 to AC-14)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

from app import answer as answer_mod
from app import config, db, provider, retrieval
from app import second_hop as sh
from app.principals import effective_principals
from app.provider import FakeModel
from app.retrieval import Hit
from corpus import plants
from corpus import text as textmod
from corpus.lexical import chunk_text
from tests.bridge_phrases import BRIDGE_PHRASES

SPEC_STOPWORDS = (
    "a an the and or of to in on at for by with from is are was were be been do does did "
    "what which who whom whose when where why how can could should would will may might must i we you they he she "
    "it our your their my me us this that these those there here as into about over under per each every all any "
    "some no not than then so if"
)


def hits(*texts: str) -> list[dict]:
    return [{"text": t} for t in texts]


def filler_hits(seed: int, container: str) -> tuple[dict, list[dict]]:
    doc = textmod.filler_doc(random.Random(seed), container)
    body = f"# {doc['title']}\n\n" + "\n\n".join(doc["paragraphs"])
    return doc, hits(*chunk_text(body, target_tokens=150, max_tokens=200))


def anchored_question(doc: dict) -> str:
    """A question sharing two content words with the doc's first paragraph."""
    words = [w for w in re.findall(r"[a-z]{5,}", doc["paragraphs"][0]) if w not in sh.STOPWORDS]
    return f"Who looks after {words[0]} and {words[-1]}?"


# --- extractor (T6) -------------------------------------------------------------------------------------------
def test_stopwords_equal_the_spec_list():
    assert sh.STOPWORDS == frozenset(SPEC_STOPWORDS.split())
    assert sh.STOPWORDS_TEXT.split() == SPEC_STOPWORDS.split()


def test_extract_question_words_drop_stopwords_and_short_tokens():
    assert sh.question_words("What is the CAD limit for an EV at Gate 7?") == {"cad", "limit", "gate"}
    assert sh.question_words("Who runs Corvane's yard?") == {"runs", "corvane", "yard"}


CONTAINERS = sorted(textmod.CONTAINERS)


@pytest.mark.parametrize("seed", range(12))
def test_extract_on_seeded_filler_is_deterministic_verbatim_and_not_question_words(seed):
    container = CONTAINERS[seed % len(CONTAINERS)]
    doc, doc_hits = filler_hits(seed, container)
    question = anchored_question(doc)
    first = sh.extract(question, doc_hits)
    assert first == sh.extract(question, filler_hits(seed, container)[1])
    q = sh.question_words(question)
    body_sentences = [s for h in doc_hits for s in sh.sentences(h["text"])]
    assert len({t.casefold() for t in first}) == len(first)
    for term in first:
        holders = [s for s in body_sentences if term in s]
        assert holders, term                                          # verbatim within one sentence
        assert any(not s.startswith(term) or len(term) >= 4 and term in s[1:] for s in holders), term
        words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]*", term) if len(w) >= 3]
        assert not words or not all(w.lower() in q for w in words), term


def test_extract_fires_on_some_filler_and_returns_nothing_without_a_shared_word():
    fired = 0
    for seed in range(20):
        doc, doc_hits = filler_hits(seed, CONTAINERS[seed % len(CONTAINERS)])
        fired += bool(sh.extract(anchored_question(doc), doc_hits))
        assert sh.extract("Zebra xylophone quokka?", doc_hits) == []
    assert fired >= 5


def test_extract_ignores_headings_and_sentence_initial_tokens():
    assert sh.extract("Who runs Halcrow?", hits("# Halcrow Yard Model Quintor Partners\n")) == []
    assert sh.extract("Who runs Halcrow?", hits("  # Halcrow note by Quintor Partners")) == []
    assert sh.extract("Who runs Halcrow?", hits("Quintor runs Halcrow nights.")) == []
    assert sh.extract("Who runs Halcrow?", hits("Quintor Partners runs Halcrow nights.")) == ["Partners"]
    assert sh.extract("Who runs Halcrow?", hits("Nights at Halcrow go to Quintor Partners. Velmont runs Halcrow.")) \
        == ["Quintor Partners"]


def test_extract_the_spec_filler_and_invented_examples():
    q = "Who confirms Halifax departures?"
    filler = "Linehaul departures from Halifax to Penang are planned the afternoon before and confirmed with Redwood Haulage."
    assert sh.extract(q, hits(filler)) == ["Penang", "Redwood Haulage"]
    assert sh.extract(q, hits("Halifax relies on Quintor Partners for night cover.")) == ["Quintor Partners"]
    assert sh.extract(q, hits("A chunk that shares nothing with it. Quintor Partners exist.")) == []


def test_extract_invented_relation_phrasing_with_invented_names():
    q = "What is the meal allowance for staff at the Brackwater depot?"
    text = ("Day shifts at the Brackwater depot fall to the Ostrander crew. "
            "Ostrander leads the night rota for Brackwater as well. "
            "Unrelated sentence about Velmont Partners.")
    assert sh.extract(q, hits(text)) == ["Ostrander"]
    split = ("Staff at Brackwater rely on Quillon Systems. Quillon Systems is reviewed yearly by Marrow Hale.")
    assert sh.extract(q, hits(split)) == ["Quillon Systems"]      # the second sentence shares no question word


def test_extract_identifiers_runs_and_order():
    q = "Where is the dock for the Halcrow yard?"
    text = "# Halcrow\nThe Halcrow yard uses dock BX-1042, then Gate Seven, Halcrow, Quintor and Q3 and AB1 and A12b."
    assert sh.extract(q, hits(text)) == ["BX-1042", "Gate Seven", "Quintor", "A12b"]
    assert sh.extract("Is dock BX-1042 at the yard?", hits("The yard uses dock BX-1042 and CR-2210.")) == ["CR-2210"]


def test_extract_names_break_at_punctuation_and_possessives():
    q = "Who covers the Halcrow depot?"
    text = "At the Halcrow depot, cover is shared by Quintor, Velmont Group and Marrow's Ostrander Team today."
    assert sh.extract(q, hits(text)) == ["Quintor", "Velmont Group", "Marrow", "Ostrander Team"]


def test_extract_dedupes_case_insensitively_in_hit_then_text_order():
    q = "Who covers the Halcrow depot?"
    first = "The Halcrow depot uses Quintor Partners and Velmont."
    second = "Also, the Halcrow depot has QuintOr Partners, VELMONT, velmont, Velmont and Ostrander."
    assert sh.extract(q, hits(first, second)) == ["Quintor Partners", "Velmont", "Ostrander"]


def test_extract_has_no_max_terms_cut():
    q = "Who supplies the Halcrow depot?"
    names = [f"Vendor{chr(65 + i)}x" for i in range(12)]
    text = "The Halcrow depot buys from " + ", ".join(names) + "."
    assert sh.extract(q, hits(text)) == names


def test_extract_accepts_hit_objects():
    from app.retrieval import Hit

    hit = Hit("OPS-00001#0", "OPS-00001", "T", "The Halcrow depot uses Quintor Partners.", 1.0, None)
    assert sh.extract("Who runs the Halcrow depot?", [hit]) == ["Quintor Partners"]


def test_generic_source_names_no_bridge_phrase_entity_or_intermediate():
    source = Path(sh.__file__).read_text(encoding="utf-8").casefold()
    for needle in [*BRIDGE_PHRASES, *plants.BRIDGE_ENTITIES, *plants.INTERMEDIATES]:
        assert needle.casefold() not in source, needle


def test_generic_bridge_phrase_copy_matches_the_generator():
    text = Path(plants.__file__).read_text(encoding="utf-8")
    for phrase in BRIDGE_PHRASES:
        assert phrase in text, phrase
    assert len(plants.BRIDGE_ENTITIES) == 10 and len(plants.INTERMEDIATES) == 10


# --- filter and search (T7) -----------------------------------------------------------------------------------
def hit(chunk_id: str, text: str = "Filler text.") -> Hit:
    return Hit(chunk_id, chunk_id.split("#")[0], "T", text, 1.0, None)


class Spy:
    """Stands in for `retrieval._search_checked`, replaying one (kept, dropped) pair per call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple] = []

    def __call__(self, user_id, query, k=None, **kw):
        self.calls.append((user_id, query, k, kw))
        return self.responses[len(self.calls) - 1]


FIRST = [hit("OPS-00001#0", "The Halcrow depot works with Quintor Partners on nights."),
         hit("OPS-00001#1", "Day cover at the Halcrow depot is by Velmont."),
         *[hit(f"FIN-0000{i}#0") for i in range(2, 8)]]
SECOND = [hit("OPS-00001#0"), hit("LEG-00009#0"), hit("LEG-00009#1"), hit("ENG-00003#0"), hit("ENG-00004#0")]
QUESTION = "Who staffs the Halcrow depot?"


@pytest.fixture
def no_model(monkeypatch):
    def _refuse(*a, **kw):
        raise AssertionError("second_hop must not call a model")
    monkeypatch.setattr(provider, "complete", _refuse)


def stub_df(monkeypatch, fn):
    calls = []

    def fake(conn, user_id, terms, *, max_df, exclude_superseded):
        calls.append(list(terms))
        return {t: fn(t) for t in terms}
    monkeypatch.setattr(sh, "count_df", fake)
    return calls


def test_search_flag_off_is_one_unchanged_first_hop_call(monkeypatch, no_model):
    spy = Spy((FIRST, ["X-00001#0"]))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    df_calls = stub_df(monkeypatch, lambda t: 1)
    conn = object()
    res = sh.search("u001", QUESTION, 5, mode="keyword", exclude_superseded=False, conn=conn, source_dir="s",
                    enabled=False)
    assert spy.calls == [("u001", QUESTION, 5, {"mode": "keyword", "exclude_superseded": False, "conn": conn,
                                                "source_dir": "s"})]
    assert res.kept is FIRST and res.dropped == ["X-00001#0"] and df_calls == []
    assert (res.fired, res.n_terms, res.n_terms_kept, res.added) == (False, 0, 0, [])


def test_search_settings_are_the_deployment_config():
    assert {k: v for k, v in sh.settings().items() if k != "enabled"} == {"max_terms": 6, "max_df": 40, "slots": 3}
    assert isinstance(sh.settings()["enabled"], bool)


@pytest.mark.parametrize("enabled, n_calls", [(False, 1), (True, 2)])
def test_search_flag_off_follows_the_config_default(monkeypatch, no_model, enabled, n_calls):
    cfg = json.loads(json.dumps(config.load()))
    cfg["retrieval"]["second_hop"]["enabled"] = enabled
    monkeypatch.setattr(config, "load", lambda: cfg)
    assert sh.settings() == {"enabled": enabled, "max_terms": 6, "max_df": 40, "slots": 3}
    spy = Spy((FIRST, []), (SECOND, []))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    stub_df(monkeypatch, lambda t: 1)
    res = sh.search("u001", QUESTION, conn=object())
    assert len(spy.calls) == n_calls and res.fired is enabled
    if not enabled:
        assert res.kept is FIRST


def test_search_flag_on_merges_at_most_slots_new_hits_in_k(monkeypatch, no_model):
    spy = Spy((FIRST, ["X-00001#0", "Y-00002#0"]), (SECOND, ["Y-00002#0", "Z-00003#1"]))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    stub_df(monkeypatch, lambda t: 1)
    conn = object()
    res = sh.search("u001", QUESTION, conn=conn, source_dir="s", enabled=True)
    assert len(spy.calls) == 2
    assert spy.calls[1] == ("u001", "Quintor Partners Velmont", None,
                            {"mode": None, "exclude_superseded": None, "conn": conn, "source_dir": "s"})
    ids = [h.chunk_id for h in res.kept]
    assert ids == [h.chunk_id for h in FIRST[:5]] + ["LEG-00009#0", "LEG-00009#1", "ENG-00003#0"]
    assert len(ids) == len(set(ids)) <= 8
    assert res.added == ["LEG-00009#0", "LEG-00009#1", "ENG-00003#0"]
    assert res.dropped == ["X-00001#0", "Y-00002#0", "Z-00003#1"]
    assert (res.fired, res.n_terms, res.n_terms_kept) == (True, 2, 2)


@pytest.mark.parametrize("k", [3, 4, 6, 8])
def test_search_flag_on_keeps_the_first_k_minus_slots_in_order(monkeypatch, k, no_model):
    first, second = FIRST[:k], [hit(f"LEG-0000{i}#0") for i in range(1, 9)]
    monkeypatch.setattr(retrieval, "_search_checked", Spy((first, []), (second, [])))
    stub_df(monkeypatch, lambda t: 1)
    res = sh.search("u001", QUESTION, k, conn=object(), enabled=True)
    assert len(res.kept) <= k and len(res.added) <= 3
    assert res.kept[: k - 3] == first[: k - 3]
    assert len({h.chunk_id for h in res.kept}) == len(res.kept)


def test_search_short_first_hop_keeps_every_first_hit(monkeypatch, no_model):
    first = FIRST[:2]
    monkeypatch.setattr(retrieval, "_search_checked", Spy((first, []), (SECOND, [])))
    stub_df(monkeypatch, lambda t: 1)
    res = sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert res.kept[:2] == first and len(res.kept) == 5


def test_search_every_candidate_over_max_df_makes_no_second_call(monkeypatch, no_model):
    spy = Spy((FIRST, ["X-00001#0"]))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    stub_df(monkeypatch, lambda t: 41)
    res = sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert len(spy.calls) == 1 and res.kept is FIRST and res.dropped == ["X-00001#0"]
    assert (res.fired, res.n_terms, res.n_terms_kept, res.added) == (False, 2, 0, [])


def test_search_a_term_at_max_df_stays_and_one_over_is_dropped(monkeypatch, no_model):
    spy = Spy((FIRST, []), (SECOND, []))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    stub_df(monkeypatch, lambda t: 40 if t == "Velmont" else 41)
    res = sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert spy.calls[1][1] == "Velmont" and (res.n_terms, res.n_terms_kept) == (2, 1)


def test_search_no_candidate_makes_no_df_query_and_no_second_call(monkeypatch, no_model):
    spy = Spy((FIRST, []))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    df_calls = stub_df(monkeypatch, lambda t: 1)
    res = sh.search("u001", "Zebra xylophone quokka?", conn=object(), enabled=True)
    assert len(spy.calls) == 1 and df_calls == [] and not res.fired and res.n_terms == 0


def test_search_empty_first_hop_returns_it(monkeypatch, no_model):
    spy = Spy(([], ["X-00001#0"]))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    res = sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert len(spy.calls) == 1 and res.kept == [] and res.dropped == ["X-00001#0"] and not res.fired


def test_search_extracts_only_from_the_top_documents_chunks(monkeypatch, no_model):
    first = [hit("OPS-00001#0", "The Halcrow depot works with Quintor Partners."),
             hit("FIN-00002#0", "The Halcrow depot also uses Velmont."),
             hit("OPS-00001#3", "Halcrow depot nights go to Ostrander.")]
    spy = Spy((first, []), (SECOND, []))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    df_calls = stub_df(monkeypatch, lambda t: 1)
    sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert df_calls == [["Quintor Partners", "Ostrander"]]


def test_search_keeps_a_rare_name_after_max_terms_common_ones(monkeypatch, no_model):
    common = [f"Comm{c}on" for c in "ABCDEFG"]
    text = "The Halcrow depot works with " + ", ".join(common) + " and Zenrare Holdings."
    spy = Spy(([hit("OPS-00001#0", text)], []), (SECOND, []))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    df_calls = stub_df(monkeypatch, lambda t: 2 if t == "Zenrare Holdings" else 400)
    res = sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert df_calls == [[*common, "Zenrare Holdings"]]                # every candidate is counted, no cut first
    assert spy.calls[1][1] == "Zenrare Holdings" and (res.n_terms, res.n_terms_kept) == (8, 1)


def test_search_caps_survivors_at_max_terms_in_extraction_order(monkeypatch, no_model):
    names = [f"Rare{c}name" for c in "ABCDEFGH"]
    spy = Spy(([hit("OPS-00001#0", "The Halcrow depot works with " + ", ".join(names) + ".")], []), (SECOND, []))
    monkeypatch.setattr(retrieval, "_search_checked", spy)
    stub_df(monkeypatch, lambda t: 0)
    res = sh.search("u001", QUESTION, conn=object(), enabled=True)
    assert spy.calls[1][1] == " ".join(names[:6]) and (res.n_terms, res.n_terms_kept) == (8, 6)


# --- on the sourcegen index -----------------------------------------------------------------------------------
@pytest.fixture
def conn(app_index, hash_query_embedder):
    with db.connect(app_index.url) as c:
        yield c
        c.rollback()


def permitted_chunks(conn, user_id: str) -> set[str]:
    where, params = retrieval.acl_where(effective_principals(conn, user_id), True)
    return {r[0] for r in conn.execute(f"SELECT chunk_id FROM chunks WHERE {where}", params).fetchall()}


def plant_term(conn, chunk_ids, term: str) -> None:
    conn.execute("UPDATE chunks SET tsv = tsv || to_tsvector('english', %s) WHERE chunk_id = ANY(%s)", (term, list(chunk_ids)))


def test_count_df_counts_only_permitted_chunks(conn):
    mine = permitted_chunks(conn, "u003")
    others = sorted({r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE NOT superseded").fetchall()} - mine)
    assert len(others) >= 3 and mine
    plant_term(conn, [*others[:3], sorted(mine)[0]], "Zorblaxian Quarrymen")
    plant_term(conn, others[:3], "Vexholt Ferrier")
    plant_term(conn, sorted(mine)[:45], "Plenitude Marker")
    df = sh.count_df(conn, "u003", ["Zorblaxian Quarrymen", "Vexholt Ferrier", "Plenitude Marker", "Quarrymen Zorblaxian"],
                     max_df=40, exclude_superseded=True)
    assert df == {"Zorblaxian Quarrymen": 1, "Vexholt Ferrier": 0, "Plenitude Marker": 41, "Quarrymen Zorblaxian": 0}
    assert sh.count_df(conn, "u003", [], max_df=40, exclude_superseded=True) == {}


def test_count_df_is_one_unprepared_statement(conn, monkeypatch):
    executed = []
    real = type(conn).execute

    def spy(self, query, params=None, **kw):
        executed.append((query, kw))
        return real(self, query, params, **kw)
    monkeypatch.setattr(type(conn), "execute", spy)
    sh.count_df(conn, "u003", ["Alpha", "Beta's", "o'Brien \\ 'x"], max_df=40, exclude_superseded=True)
    df_sql = [(q, kw) for q, kw in executed if "phraseto_tsquery" in str(q)]
    assert len(df_sql) == 1 and df_sql[0][1] == {"prepare": False}
    assert str(df_sql[0][0]).count("LIMIT %(lim)s") == 3 and "Alpha" not in str(df_sql[0][0])


def restricted_doc(conn, opener: str, outsider: str, source) -> tuple[str, str]:
    """(doc_id, canary) of a doc `opener` may open and `outsider` may not, by the index's ACLs."""
    import json

    canaries = json.loads((source / "_canaries.json").read_text())
    theirs, mine = permitted_chunks(conn, opener), permitted_chunks(conn, outsider)
    for canary, doc_id in sorted(canaries.items()):
        chunks = {c for c in theirs if c.startswith(doc_id + "#")}
        if chunks and not chunks & mine and sum(ch.isdigit() for ch in canary) >= 2:
            return doc_id, canary
    raise AssertionError("no restricted doc with a usable canary")


def first_hop_then_real(monkeypatch, first: list[Hit]):
    real = retrieval._search_checked
    calls = []

    def fake(user_id, query, k=None, **kw):
        calls.append(query)
        return (first, []) if len(calls) == 1 else real(user_id, query, k, **kw)
    monkeypatch.setattr(retrieval, "_search_checked", fake)
    return calls


def test_a_forbidden_document_named_by_a_term_never_enters_kept(app_index, conn, monkeypatch, no_model):
    forbidden, canary = restricted_doc(conn, "u004", "u003", app_index.source)
    question = "Who signs the finance note reference?"
    named = hit("FIN-00001#0", f"The finance note reference is {canary} held by Velmont Group.")
    calls = first_hop_then_real(monkeypatch, [named])
    res = sh.search("u003", question, conn=conn, source_dir=str(app_index.source), enabled=True)
    assert calls == [question, f"{canary} Velmont Group"] and res.fired
    assert all(not h.chunk_id.startswith(forbidden + "#") for h in res.kept)
    assert all(not c.startswith(forbidden + "#") for c in res.dropped)
    reply = FakeModel().complete(purpose="answer", system="s", messages=answer_mod.build_messages(res.kept[1:], question),
                                 tools=None, model="fake", max_tokens=10)
    assert reply.text and canary not in reply.text


def test_a_stale_acl_document_reached_by_the_second_query_is_dropped(app_index, conn, source_copy, monkeypatch, no_model):
    from scripts.mutate_corpus import doc_files, write_sidecar
    import json

    stale, canary = restricted_doc(conn, "u003", "u012", app_index.source)
    connector, path = conn.execute("SELECT connector, path FROM documents WHERE doc_id = %s", (stale,)).fetchone()
    meta = json.loads(doc_files(source_copy, connector, path)[1].read_text())
    write_sidecar(source_copy, connector, path, {**meta, "acl": ["grp-hr"]})
    named = hit("FIN-00001#0", f"The finance note reference is {canary} today.")
    first_hop_then_real(monkeypatch, [named])
    res = sh.search("u003", "Who signs the finance note reference?", conn=conn, source_dir=str(source_copy), enabled=True)
    assert res.fired and res.n_terms_kept == 1
    assert any(c.startswith(stale + "#") for c in res.dropped)
    assert all(not h.chunk_id.startswith(stale + "#") for h in res.kept)
