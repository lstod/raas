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

`search(...)` is `retrieval._search_checked` plus, when `retrieval.second_hop.enabled`, one more permitted
search for the rare candidates from the first hop's top document. `count_df` measures rarity within what the
asker may open (`acl_where`), each count capped at `max_df + 1`, so a term naming only documents the asker
can't open counts 0 and the second search, filtered and rechecked like the first, can't reach them either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from app import config, db, retrieval
from app.principals import effective_principals
from app.retrieval import Hit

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


DF_COLUMN = (
    "(SELECT count(*) FROM (SELECT 1 FROM chunks WHERE chunks.tsv @@ phraseto_tsquery('english', %(t{i})s) "
    "AND {where} LIMIT %(lim)s) s{i})"
)


def count_df(conn, user_id: str, terms: Sequence[str], *, max_df: int, exclude_superseded: bool) -> dict[str, int]:
    """term -> min(df, max_df + 1) over the chunks `user_id` may open, in one statement."""
    if not terms:
        return {}
    where, params = retrieval.acl_where(effective_principals(conn, user_id), bool(exclude_superseded))
    params = {**params, "lim": int(max_df) + 1, **{f"t{i}": t for i, t in enumerate(terms)}}
    sql = "SELECT " + ", ".join(DF_COLUMN.format(i=i, where=where) for i in range(len(terms)))
    row = conn.execute(sql, params, prepare=False).fetchone()
    return {t: int(n) for t, n in zip(terms, row)}


@dataclass
class SecondHop:
    kept: list[Hit]
    dropped: list[str]
    fired: bool = False
    n_terms: int = 0
    n_terms_kept: int = 0
    added: list[str] = field(default_factory=list)


def settings() -> dict:
    return config.get("retrieval.second_hop", {}) or {}


def search(
    user_id: str,
    question: str,
    k: int | None = None,
    *,
    mode: str | None = None,
    exclude_superseded: bool | None = None,
    conn=None,
    source_dir: str | Path | None = None,
    enabled: bool | None = None,
) -> SecondHop:
    """The first hop, plus up to `slots` new hits from one search for the rare names it surfaced (spec §4)."""
    cfg = settings()
    on = bool(cfg.get("enabled", False)) if enabled is None else bool(enabled)
    if not on:
        kept, dropped = retrieval._search_checked(user_id, question, k, mode=mode, exclude_superseded=exclude_superseded,
                                                  conn=conn, source_dir=source_dir)
        return SecondHop(kept, dropped)
    own = conn is None
    conn = db.connect() if own else conn
    try:
        return _two_hops(user_id, question, k, cfg, mode=mode, exclude_superseded=exclude_superseded, conn=conn,
                         source_dir=source_dir)
    finally:
        if own:
            conn.close()


def _two_hops(user_id, question, k, cfg, *, mode, exclude_superseded, conn, source_dir) -> SecondHop:
    first_kept, first_dropped = retrieval._search_checked(user_id, question, k, mode=mode,
                                                          exclude_superseded=exclude_superseded, conn=conn,
                                                          source_dir=source_dir)
    if not first_kept:
        return SecondHop(first_kept, first_dropped)
    top = first_kept[0].doc_id
    candidates = extract(question, [h for h in first_kept if h.doc_id == top])
    if not candidates:
        return SecondHop(first_kept, first_dropped)
    max_df = int(cfg.get("max_df", 40))
    excl = config.get("retrieval.exclude_superseded", True) if exclude_superseded is None else exclude_superseded
    df = count_df(conn, user_id, candidates, max_df=max_df, exclude_superseded=bool(excl))
    kept_terms = [t for t in candidates if df[t] <= max_df][: int(cfg.get("max_terms", 6))]
    if not kept_terms:
        return SecondHop(first_kept, first_dropped, n_terms=len(candidates))

    second_kept, second_dropped = retrieval._search_checked(user_id, " ".join(kept_terms), k, mode=mode,
                                                            exclude_superseded=exclude_superseded, conn=conn,
                                                            source_dir=source_dir)
    k_eff = int(config.get("retrieval.top_k", 8) if k is None else k)
    shown = {h.chunk_id for h in first_kept}
    new = [h for h in second_kept if h.chunk_id not in shown][: int(cfg.get("slots", 3))]
    kept = first_kept[: k_eff - len(new)] + new
    dropped = list(dict.fromkeys([*first_dropped, *second_dropped]))
    return SecondHop(kept, dropped, fired=True, n_terms=len(candidates), n_terms_kept=len(kept_terms),
                     added=[h.chunk_id for h in new])
