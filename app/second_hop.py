"""Second-hop retrieval: names and identifiers from the top document's shown chunks, for one more search.

`extract(question, hits)` is pure Python and generic: it knows no relation phrase, entity or question category.
Question words `Q` are the question's lowercased tokens of length >= 3 outside `STOPWORDS`. Each hit's text is
split into lines (heading lines starting with `#` skipped), each line into sentences after `.`, `!` or `?`
followed by whitespace; a sentence is anchored when one of its tokens is a question word. In anchored
sentences a name is a maximal run of titlecase tokens (uppercase first character, at least one lowercase
letter), never counting the sentence's first token, dropped when every token of length >= 3 in it is a
question word; an identifier is a token of length >= 4 with an uppercase letter and at least two digits that
is not a question word. Tokens in a run are separated by whitespace only, and a possessive `'s` (removed from
the token) ends its run, so every name is a verbatim substring of its sentence. Candidates come in hit order,
then text order, deduplicated case-insensitively, with no cap.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

STOPWORDS_TEXT = (
    "a an the and or of to in on at for by with from is are was were be been do does did what which who whom "
    "whose when where why how can could should would will may might must i we you they he she it our your their "
    "my me us this that these those there here as into about over under per each every all any some no not than "
    "then so if"
)
STOPWORDS = frozenset(STOPWORDS_TEXT.split())

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*(?:'s)?")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _hit_text(hit: Any) -> str:
    return hit["text"] if isinstance(hit, dict) else hit.text


def _tokens(text: str) -> list[tuple[int, int, str, bool]]:
    """(start, end, token, possessive) per token, the trailing `'s` removed from token and end."""
    out = []
    for m in TOKEN_RE.finditer(text):
        tok, possessive = m.group(0), m.group(0).endswith("'s")
        if possessive:
            tok = tok[:-2]
        out.append((m.start(), m.start() + len(tok), tok, possessive))
    return out


def question_words(question: str) -> frozenset[str]:
    return frozenset(t.lower() for _, _, t, _ in _tokens(question) if len(t) >= 3 and t.lower() not in STOPWORDS)


def sentences(text: str) -> Iterable[str]:
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for s in SENTENCE_SPLIT_RE.split(line):
            if s.strip():
                yield s


def _titlecase(tok: str) -> bool:
    return tok[:1].isupper() and any(c.islower() for c in tok)


def _identifier(tok: str) -> bool:
    return len(tok) >= 4 and any(c.isupper() for c in tok) and sum(c.isdigit() for c in tok) >= 2


def _sentence_candidates(sentence: str, q: frozenset[str]) -> list[str]:
    toks = _tokens(sentence)
    if not any(t.lower() in q for _, _, t, _ in toks):
        return []
    out: list[str] = []
    run: list[tuple[int, int, str, bool]] = []

    def close() -> None:
        if run and not all(t.lower() in q for _, _, t, _ in run if len(t) >= 3):
            out.append(sentence[run[0][0]:run[-1][1]])
        run.clear()

    for i, tok in enumerate(toks):
        start, _, text, _ = tok
        in_name = i > 0 and _titlecase(text)
        if not in_name or (run and (run[-1][3] or sentence[run[-1][1]:start].strip())):
            close()
        if _identifier(text) and text.lower() not in q:
            out.append(text)
        if in_name:
            run.append(tok)
    close()
    return out


def extract(question: str, hits: list) -> list[str]:
    """Every name and identifier candidate in `hits` (in order), deduplicated case-insensitively."""
    q = question_words(question)
    seen: set[str] = set()
    out: list[str] = []
    for hit in hits:
        for sentence in sentences(_hit_text(hit)):
            for cand in _sentence_candidates(sentence, q):
                key = cand.casefold()
                if key not in seen:
                    seen.add(key)
                    out.append(cand)
    return out
