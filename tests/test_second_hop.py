"""Second-hop retrieval (spec §4 Second hop; AC-10 to AC-14)."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest

from app import second_hop as sh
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
