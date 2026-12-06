"""Index fingerprint (spec §4): one sha256 over the index's logical state, used by AC-11 and AC-12.

Covers documents (doc_id, connector, path, content_hash, acl_hash, meta_hash, sorted acl, superseded), chunks
(chunk_id, chunk_hash, sorted acl, superseded), group_members and, optionally, the connector cursors, each in
sorted order. Timestamps, stats, index_runs and the reserved `_embedder` row of index_cursors (run metadata,
like index_runs) are excluded. Embeddings are compared separately: every chunk's vector must equal the
embedding_cache vector for its chunk_hash, and the count of mismatches is part of the hash.
"""

from __future__ import annotations

import hashlib
import json

import psycopg

from indexer.run import CONNECTOR_CURSORS

QUERIES = {
    "documents": "SELECT doc_id, connector, path, content_hash, acl_hash, meta_hash, acl, superseded FROM documents ORDER BY doc_id",
    "chunks": "SELECT chunk_id, chunk_hash, acl, superseded FROM chunks ORDER BY chunk_id",
    "group_members": "SELECT group_id, member_id FROM group_members ORDER BY group_id, member_id",
    "index_cursors": CONNECTOR_CURSORS,
}

EMBEDDING_MISMATCHES = """
SELECT count(*) FROM chunks c LEFT JOIN embedding_cache e ON e.chunk_hash = c.chunk_hash
WHERE e.embedding IS NULL OR e.embedding <> c.embedding
"""


def _row(row: tuple) -> list:
    return [sorted(v) if isinstance(v, list) else v for v in row]


def _table_hash(conn: psycopg.Connection, sql: str) -> dict:
    h = hashlib.sha256()
    rows = 0
    with conn.cursor() as cur:
        cur.execute(sql)
        for row in cur:
            h.update(json.dumps(_row(row), separators=(",", ":")).encode())
            h.update(b"\n")
            rows += 1
    return {"rows": rows, "sha256": h.hexdigest()}


def index_fingerprint(conn: psycopg.Connection, include_cursors: bool = True) -> dict:
    parts = {name: _table_hash(conn, sql) for name, sql in QUERIES.items() if include_cursors or name != "index_cursors"}
    parts["embedding_mismatches"] = conn.execute(EMBEDDING_MISMATCHES).fetchone()[0]
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "parts": parts}
