"""Permission-filtered hybrid retrieval (pgvector + Postgres full text, fused by RRF), then the source recheck.

Both rankers take their WHERE clause from `acl_where`, inside the candidate subquery before LIMIT, so only
chunks the user can open are ever ranked. Every public entry point rechecks the hits against `source/`;
the SQL filter and the recheck can be switched off only through the private `_rank` (`acl_filter`) and
`_search` (`recheck`) keywords, never through a public parameter, config key or environment variable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app import config, db, embed
from app.principals import effective_principals
from app.recheck import recheck as _recheck

MODES = ("hybrid", "vector", "keyword")


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    effective_date: str | None


def acl_where(principals: Sequence[str], exclude_superseded: bool) -> tuple[str, dict]:
    """The one permission predicate both rankers use, with its parameters."""
    return (
        "chunks.acl && %(principals)s::text[] AND (NOT %(excl)s OR NOT chunks.superseded)",
        {"principals": list(principals), "excl": bool(exclude_superseded)},
    )


def _where(principals: Sequence[str], exclude_superseded: bool, acl_filter: bool) -> tuple[str, dict]:
    if acl_filter:
        return acl_where(principals, exclude_superseded)
    return "(NOT %(excl)s OR NOT chunks.superseded)", {"excl": bool(exclude_superseded)}


VECTOR_SQL = """
SELECT chunk_id, dist FROM (
    SELECT chunks.chunk_id, chunks.embedding <=> %(qvec)s::vector AS dist
    FROM chunks
    WHERE {where}
    ORDER BY chunks.embedding <=> %(qvec)s::vector
    LIMIT %(candidates)s
) cand
ORDER BY dist, chunk_id
"""

KEYWORD_SQL = """
SELECT chunk_id, score, rank FROM (
    SELECT chunks.chunk_id, {score} AS score, ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) AS rank
    FROM chunks
    WHERE chunks.tsv @@ %(tsq)s::tsquery AND {where}
    ORDER BY {score} DESC, ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) DESC, chunks.chunk_id
    LIMIT %(candidates)s
) cand
ORDER BY score DESC, rank DESC, chunk_id
"""

# N = the asker's permitted chunks; df_i = those containing lexeme i. Same predicate as the ranking query.
KEYWORD_STATS_SQL = """
SELECT (SELECT count(*) FROM chunks WHERE {where}), {dfs}
FROM chunks
WHERE chunks.tsv @@ %(tsq)s::tsquery AND {where}
"""

LEXEMES_SQL = "SELECT array(SELECT lexeme FROM unnest(to_tsvector('english', %s)) ORDER BY lexeme)"

HYDRATE_SQL = """
SELECT chunks.chunk_id, chunks.doc_id, chunks.title, chunks.text, documents.effective_date
FROM chunks JOIN documents ON documents.doc_id = chunks.doc_id
WHERE chunks.chunk_id = ANY(%s)
"""


def _vector_literal(vec) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _lexemes(conn, query: str) -> list[str]:
    """The question's distinct english lexemes, sorted."""
    return list(conn.execute(LEXEMES_SQL, (query,)).fetchone()[0] or [])


def _quote_lexeme(lexeme: str) -> str:
    """A single-lexeme tsquery string; quoting keeps tsquery syntax in user text inert."""
    return "'" + lexeme.replace("\\", "\\\\").replace("'", "''") + "'"


def _or_query(lexemes: Sequence[str]) -> str:
    return " | ".join(_quote_lexeme(lx) for lx in lexemes)


def _tsquery(conn, query: str) -> str | None:
    """An OR of the question's english lexemes, each quoted, so no tsquery syntax comes from user text."""
    lexemes = _lexemes(conn, query)
    return _or_query(lexemes) if lexemes else None


def _idf(n: int, df: int) -> float:
    return round(math.log(1 + (n - df + 0.5) / (df + 0.5)), 6)


def _keyword_sql(where: str, n_lexemes: int) -> tuple[str, str]:
    """(stats SQL, ranking SQL) for n_lexemes; only integer indices are interpolated, never user text."""
    dfs = ", ".join(f"count(*) FILTER (WHERE chunks.tsv @@ %(lx{i:d})s::tsquery)" for i in range(n_lexemes))
    score = " + ".join(
        f"CASE WHEN chunks.tsv @@ %(lx{i:d})s::tsquery THEN %(w{i:d})s::float8 ELSE 0 END" for i in range(n_lexemes)
    )
    return KEYWORD_STATS_SQL.format(where=where, dfs=dfs), KEYWORD_SQL.format(where=where, score=score)


def _keyword_rows(conn, principals, query, candidates, exclude_superseded, acl_filter) -> list[tuple[str, float, float]]:
    """(chunk_id, IDF score, ts_rank_cd) best first; N and df count only chunks the same predicate admits."""
    lexemes = _lexemes(conn, query)
    if not lexemes:
        return []
    where, params = _where(principals, exclude_superseded, acl_filter)
    params = {**params, "tsq": _or_query(lexemes), "candidates": int(candidates)}
    params |= {f"lx{i:d}": _quote_lexeme(lx) for i, lx in enumerate(lexemes)}
    stats_sql, rank_sql = _keyword_sql(where, len(lexemes))
    n, *dfs = conn.execute(stats_sql, params).fetchone()
    if not n:
        return []
    params |= {f"w{i:d}": _idf(n, df) for i, df in enumerate(dfs)}
    return [(c, float(s), float(r)) for c, s, r in conn.execute(rank_sql, params).fetchall()]


def _vector_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter) -> list[str]:
    where, params = _where(principals, exclude_superseded, acl_filter)
    qvec = embed.get_embedder().embed([query])[0]
    params = {**params, "qvec": _vector_literal(qvec), "candidates": int(candidates)}
    with conn.transaction():
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        conn.execute(f"SET LOCAL hnsw.ef_search = {max(100, int(candidates)):d}")
        rows = conn.execute(VECTOR_SQL.format(where=where), params).fetchall()
    return [r[0] for r in rows]


def _keyword_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter) -> list[str]:
    return [r[0] for r in _keyword_rows(conn, principals, query, candidates, exclude_superseded, acl_filter)]


def _rrf(rankings: list[list[str]], rrf_k: int) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + position)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _rank(
    conn,
    user_principals: Sequence[str],
    query: str,
    mode: str,
    candidates: int,
    *,
    exclude_superseded: bool = True,
    acl_filter: bool = True,
) -> list[tuple[str, float]]:
    """(chunk_id, RRF score) best first, ties broken by chunk_id."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    rankings = []
    if mode in ("hybrid", "vector"):
        rankings.append(_vector_ranker(conn, user_principals, query, candidates, exclude_superseded, acl_filter))
    if mode in ("hybrid", "keyword"):
        rankings.append(_keyword_ranker(conn, user_principals, query, candidates, exclude_superseded, acl_filter))
    return _rrf(rankings, int(config.get("retrieval.rrf_k", 60)))


def _hydrate(conn, ranked: list[tuple[str, float]]) -> list[Hit]:
    if not ranked:
        return []
    rows = {r[0]: r for r in conn.execute(HYDRATE_SQL, ([c for c, _ in ranked],)).fetchall()}
    hits = []
    for chunk_id, score in ranked:
        row = rows.get(chunk_id)
        if row is None:
            continue
        _, doc_id, title, text, eff = row
        hits.append(Hit(chunk_id, doc_id, title, text, score, eff.isoformat() if eff is not None else None))
    return hits


def _search(
    user_id: str,
    query: str,
    k: int | None,
    *,
    mode: str | None,
    exclude_superseded: bool | None,
    conn,
    source_dir: str | Path | None,
    recheck: bool = True,
) -> tuple[list[Hit], list[Hit]]:
    """(kept, dropped): the top-k permitted hits, split by the source recheck."""
    k = int(config.get("retrieval.top_k", 8) if k is None else k)
    mode = mode or config.get("retrieval.search", "hybrid")
    excl = config.get("retrieval.exclude_superseded", True) if exclude_superseded is None else exclude_superseded
    candidates = max(k, int(config.get("retrieval.candidates", 40)))
    own = conn is None
    conn = db.connect() if own else conn
    try:
        principals = effective_principals(conn, user_id)
        ranked = _rank(conn, principals, query, mode, candidates, exclude_superseded=bool(excl))[:k]
        hits = _hydrate(conn, ranked)
        if not recheck:
            return hits, []
        return _recheck(user_id, hits, source_dir, conn=conn)
    finally:
        if own:
            conn.close()


def search_permitted(
    user_id: str,
    query: str,
    k: int | None = None,
    *,
    mode: str | None = None,
    exclude_superseded: bool | None = None,
    conn=None,
    source_dir: str | None = None,
) -> list[Hit]:
    """The user's top-k hits that pass both the SQL permission filter and the source recheck."""
    kept, _ = _search(user_id, query, k, mode=mode, exclude_superseded=exclude_superseded, conn=conn, source_dir=source_dir)
    return kept


def search_checked(
    user_id: str,
    query: str,
    k: int | None = None,
    *,
    mode: str | None = None,
    exclude_superseded: bool | None = None,
    conn=None,
    source_dir: str | None = None,
) -> tuple[list[Hit], list[Hit]]:
    """Like `search_permitted`, also returning the hits the recheck dropped (for `answer()`'s log)."""
    return _search(user_id, query, k, mode=mode, exclude_superseded=exclude_superseded, conn=conn, source_dir=source_dir)
