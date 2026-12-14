"""Permission-filtered hybrid retrieval (pgvector + Postgres full text, fused by RRF), then the source recheck.

Both rankers take their WHERE clause from `acl_where`, inside the candidate subquery before LIMIT, so only
chunks the user can open are ever ranked. Every public entry point rechecks the hits against `source/`;
the SQL filter and the recheck can be switched off only through the private `_rank` (`acl_filter`) and
`_search` (`recheck`) keywords, never through a public parameter, config key or environment variable.
"""

from __future__ import annotations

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


# The options app/migrations/004_s4_hnsw_m32_lexeme_df.sql builds chunks_embedding with.
HNSW_OPTIONS = {"m": 32, "ef_construction": 200}

# The inner ORDER BY must be the bare distance expression for HNSW to serve it (a chunk_id tie-break would turn
# it into a sort); the outer query tie-breaks on chunk_id.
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
SELECT chunk_id, rank FROM (
    SELECT chunks.chunk_id, ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) AS rank
    FROM chunks
    WHERE chunks.tsv @@ %(tsq)s::tsquery AND {where}
    ORDER BY ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) DESC, chunks.chunk_id
    LIMIT %(candidates)s
) cand
ORDER BY rank DESC, chunk_id
"""

LEXEMES_SQL = "SELECT array(SELECT lexeme FROM unnest(to_tsvector('english', %s)) ORDER BY lexeme)"

BOUNDED_LEXEMES_SQL = """
SELECT q.lexeme, coalesce(d.ndoc, 0), (SELECT n_chunks FROM lexeme_df_total)
FROM unnest(to_tsvector('english', %s)) AS q(lexeme, positions, weights)
LEFT JOIN lexeme_df d ON d.lexeme = q.lexeme ORDER BY q.lexeme
"""

HYDRATE_SQL = """
SELECT chunks.chunk_id, chunks.doc_id, chunks.title, chunks.text, documents.effective_date
FROM chunks JOIN documents ON documents.doc_id = chunks.doc_id
WHERE chunks.chunk_id = ANY(%s)
"""


def _vector_literal(vec) -> str:
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _tsquery(conn, query: str) -> str | None:
    """An OR of the question's english lexemes, each quoted, so no tsquery syntax comes from user text."""
    lexemes = conn.execute(LEXEMES_SQL, (query,)).fetchone()[0]
    if not lexemes:
        return None
    return " | ".join("'" + lx.replace("\\", "\\\\").replace("'", "''") + "'" for lx in lexemes)


def _bounded_lexemes(rows: Sequence[tuple[str, int, int | None]], max_df_share: float, fallback_n: int) -> list[str]:
    """From (lexeme, ndoc, n_chunks) rows in lexeme order: the lexemes in at most `max_df_share` of all chunks,
    else the `fallback_n` smallest by (ndoc, lexeme); every lexeme while the chunk total is unknown or 0.

    ndoc counts chunks corpus-wide, not only the asker's (accepted at q8 Gate 1 as a weak ranking side channel).
    """
    if not rows:
        return []
    n_chunks = rows[0][2]
    if not n_chunks:
        return [lx for lx, _, _ in rows]
    keep = [lx for lx, ndoc, _ in rows if ndoc <= max_df_share * n_chunks]
    if not keep:
        keep = [lx for _, lx in sorted((ndoc, lx) for lx, ndoc, _ in rows)[:fallback_n]]
    return keep


def _bounded_tsquery(conn, query: str) -> str | None:
    """`_tsquery` over the lexemes `_bounded_lexemes` keeps, quoted the same way."""
    bounded = config.get("retrieval.keyword.bounded")
    rows = conn.execute(BOUNDED_LEXEMES_SQL, (query,)).fetchall()
    lexemes = _bounded_lexemes(rows, float(bounded["max_df_share"]), int(bounded["fallback_n"]))
    if not lexemes:
        return None
    return " | ".join("'" + lx.replace("\\", "\\\\").replace("'", "''") + "'" for lx in lexemes)


def _vector_settings(conn, candidates: int) -> None:
    """The SET LOCALs the vector ranker's query runs under (call inside its transaction).

    psycopg prepares a query once a connection has run it 5 times, and Postgres may then reuse a generic plan,
    which (query vector, principals and LIMIT unknown) sorts the permitted chunks by exact distance instead of
    scanning HNSW, so hits would depend on the connection's history. On a non-autocommit connection all three
    SET LOCALs last until the caller's outer transaction ends, which only forces re-planning of later statements
    in it. `hnsw.ef_search` is `retrieval.vector.ef_search`, raised to `candidates` when that is larger.
    """
    ef_search = max(int(config.get("retrieval.vector.ef_search", 100)), int(candidates))
    conn.execute("SET LOCAL plan_cache_mode = force_custom_plan")
    conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
    conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search:d}")


def _vector_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter) -> list[str]:
    where, params = _where(principals, exclude_superseded, acl_filter)
    qvec = embed.get_embedder().embed([query])[0]
    params = {**params, "qvec": _vector_literal(qvec), "candidates": int(candidates)}
    with conn.transaction():
        _vector_settings(conn, candidates)
        rows = conn.execute(VECTOR_SQL.format(where=where), params).fetchall()
    return [r[0] for r in rows]


def _keyword_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter) -> list[str]:
    bounded = config.get("retrieval.keyword.bounded.enabled", False)
    tsq = _bounded_tsquery(conn, query) if bounded else _tsquery(conn, query)
    if tsq is None:
        return []
    where, params = _where(principals, exclude_superseded, acl_filter)
    params = {**params, "tsq": tsq, "candidates": int(candidates)}
    return [r[0] for r in conn.execute(KEYWORD_SQL.format(where=where), params).fetchall()]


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


def _search_checked(
    user_id: str,
    query: str,
    k: int | None = None,
    *,
    mode: str | None = None,
    exclude_superseded: bool | None = None,
    conn=None,
    source_dir: str | None = None,
) -> tuple[list[Hit], list[str]]:
    """Like `search_permitted`, also returning the chunk ids (never the text) the recheck dropped, for
    `answer()`'s log."""
    kept, dropped = _search(user_id, query, k, mode=mode, exclude_superseded=exclude_superseded, conn=conn, source_dir=source_dir)
    return kept, [h.chunk_id for h in dropped]
