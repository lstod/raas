"""The lexical hard rule (spec AC-4) and the shared chunking rule (spec §4 Chunking).

Content stems: lowercase alphanumeric tokens (numbers included), minus a fixed stopword list (the Snowball
English list, which is also Postgres's `english` stopword list), stemmed with the Snowball English stemmer.

`chunk_text` is a pure function and must stay identical to `indexer/chunking.py`: paragraph-aware packing
to ~target estimated tokens, never over the hard max, estimate = ceil(words * 1.35).
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import snowballstemmer

STOPWORDS = frozenset("""
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself
it its itself they them their theirs themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or because as until while of at by for
with about against between into through during before after above below to from up down in out on off over
under again further then once here there when where why how all any both each few more most other some such no
nor not only own same so than too very s t can will just don should now
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")
_STEMMER = snowballstemmer.stemmer("english")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    return _STEMMER.stemWord(word)


def content_stems(text: str) -> set[str]:
    return {stem(t) for t in tokens(text) if t not in STOPWORDS}


def shared_stems(a: str, b: str) -> set[str]:
    return content_stems(a) & content_stems(b)


def contains_value(text: str, value: str) -> bool:
    """Case-insensitive substring test used for answer values and bridge entities."""
    return value.lower() in text.lower()


# --- chunking (must match indexer/chunking.py) ----------------------------------------------------------
_PARA = re.compile(r"\n\s*\n")
_SENT = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text_or_words: str | int) -> int:
    words = text_or_words if isinstance(text_or_words, int) else len(text_or_words.split())
    return math.ceil(words * 1.35)


def _max_words(max_tokens: int) -> int:
    n = max_tokens * 100 // 135
    while estimate_tokens(n + 1) <= max_tokens:
        n += 1
    while n > 1 and estimate_tokens(n) > max_tokens:
        n -= 1
    return n


def _units(paragraph: str, max_tokens: int) -> list[str]:
    words = paragraph.split()
    if estimate_tokens(len(words)) <= max_tokens:
        return [paragraph.strip()]
    limit = _max_words(max_tokens)
    pieces: list[list[str]] = []
    current: list[str] = []
    for sentence in _SENT.split(paragraph):
        sw = sentence.split()
        if not sw:
            continue
        if len(sw) > limit:
            if current:
                pieces.append(current)
                current = []
            pieces.extend(sw[i : i + limit] for i in range(0, len(sw), limit))
            continue
        if len(current) + len(sw) > limit:
            pieces.append(current)
            current = []
        current = current + sw
    if current:
        pieces.append(current)
    return [" ".join(p) for p in pieces]


def chunk_text(text: str, target_tokens: int = 150, max_tokens: int = 200) -> list[str]:
    chunks: list[str] = []
    parts: list[str] = []
    words = 0
    for paragraph in _PARA.split(text):
        if not paragraph.strip():
            continue
        for unit in _units(paragraph, max_tokens):
            n = len(unit.split())
            if parts and (estimate_tokens(words) >= target_tokens or estimate_tokens(words + n) > max_tokens):
                chunks.append("\n\n".join(parts))
                parts, words = [], 0
            parts.append(unit)
            words += n
    if parts:
        chunks.append("\n\n".join(parts))
    return chunks


def embedding_inputs(title: str, body: str) -> list[str]:
    return [f"{title}\n{c}" for c in chunk_text(body)]


def answer_chunks(title: str, body: str, alternates: list[str]) -> list[str]:
    """Embedding inputs (title + chunk) of the chunks that contain any of the alternates."""
    return [e for e in embedding_inputs(title, body) if any(contains_value(e.split("\n", 1)[1], a) for a in alternates)]
