"""Chunking (spec §4): paragraph-aware, ~150 target, hard max 200 estimated tokens, pure and deterministic."""

import math
import os

import pytest

from indexer.chunking import chunk_hash, chunk_text, embedding_input, estimate_tokens


def para(words: int, word: str = "freight") -> str:
    return " ".join([word] * (words - 1)) + " end."


def test_estimate_is_words_times_1_35():
    assert estimate_tokens("a b c") == math.ceil(3 * 1.35)
    assert estimate_tokens(100) == 135
    assert estimate_tokens("") == 0


def test_small_paragraphs_pack_toward_target():
    text = "\n\n".join(para(40) for _ in range(6))
    chunks = chunk_text(text)
    assert [len(c.split()) for c in chunks] == [120, 120]
    assert all(c.count("\n\n") == 2 for c in chunks)


def test_never_exceeds_hard_max():
    text = "\n\n".join(para(n) for n in [10, 90, 140, 33, 250, 7, 61, 148, 149, 400])
    for c in chunk_text(text):
        assert estimate_tokens(c) <= 200


def test_long_paragraph_splits_at_sentences_then_words():
    sentences = " ".join(f"Sentence {i} has exactly six words." for i in range(60))
    chunks = chunk_text(sentences)
    assert len(chunks) > 1
    assert all(c.endswith(".") for c in chunks)
    run_on = " ".join(["word"] * 500)
    pieces = chunk_text(run_on)
    assert sum(len(c.split()) for c in pieces) == 500
    assert all(estimate_tokens(c) <= 200 for c in pieces)


def test_words_preserved_and_deterministic():
    text = "# Title\n\n" + "\n\n".join(para(n, f"w{n}") for n in [12, 80, 170, 45])
    a, b = chunk_text(text), chunk_text(text)
    assert a == b
    assert " ".join(" ".join(a).split()) == " ".join(text.split())


def test_empty_and_whitespace():
    assert chunk_text("") == []
    assert chunk_text("\n\n  \n\n") == []


def test_chunk_hash_covers_title_and_text():
    assert embedding_input("T", "body") == "T\nbody"
    assert chunk_hash("T", "body") != chunk_hash("U", "body")
    assert chunk_hash("T", "body") == chunk_hash("T", "body")


@pytest.mark.skipif(os.environ.get("RAAS_REAL_TOKENIZER") != "1", reason="set RAAS_REAL_TOKENIZER=1 (needs the fastembed model)")
def test_tokenizer_bound(tmp_path):
    """Every embedding input (title + newline + chunk) of the full corpus fits the model's 256 word pieces."""
    import json

    from app.embed import FastEmbedder
    from corpus.generate import generate
    from scripts.mutate_corpus import inventory

    source = tmp_path / "source"
    generate(source, seed=7, questions_path=tmp_path / "questions.yaml")
    tok = FastEmbedder("sentence-transformers/all-MiniLM-L6-v2").tokenizer()
    tok.no_truncation()
    tok.no_padding()
    worst, checked = 0, 0
    for d in inventory(source):
        text = (source / d["connector"] / d["path"]).read_text()
        for chunk in chunk_text(text):
            n = len(tok.encode(embedding_input(d["meta"]["title"], chunk)).ids)
            worst = max(worst, n)
            checked += 1
            assert n <= 256, json.dumps({"doc_id": d["meta"]["doc_id"], "word_pieces": n})
    assert checked > 5000
    print(f"checked {checked} chunks, max word pieces {worst}")
