"""Database connections and migrations.

`python -m app.db migrate` applies app/migrations/*.sql in order; each file runs once. A file holding
`{{EMBEDDING_DIM}}` gets the embedding dimension in its place: `migrate`'s `embedding_dim`, else the
configured embedder's.
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
from pgvector.psycopg import register_vector

from app import config, embed

MIGRATIONS = Path(__file__).resolve().parent / "migrations"
DIM_TOKEN = "{{EMBEDDING_DIM}}"
MAX_HNSW_DIM = 2000


def connect(url: str | None = None, *, autocommit: bool = False, vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(url or config.database_url(), autocommit=autocommit)
    if vector:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            # the vector extension doesn't exist yet (before the first migration)
            conn.rollback()
    return conn


def with_database(url: str, dbname: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "/" + dbname, parts.query, parts.fragment))


def create_database(dbname: str, *, drop: bool = False, url: str | None = None) -> str:
    """Create (optionally recreate) a database next to the configured one; returns its URL."""
    base = url or config.database_url()
    admin = with_database(base, "postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        if drop:
            conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                (dbname,),
            )
            conn.execute(f'DROP DATABASE IF EXISTS "{dbname}"')
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{dbname}"')
    return with_database(base, dbname)


def checked_dim(dim: object) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= MAX_HNSW_DIM:
        raise ValueError(f"embedding dimension must be an int in 1..{MAX_HNSW_DIM} (pgvector's HNSW limit), not {dim!r}")
    return dim


def migrate(url: str | None = None, embedding_dim: int | None = None) -> list[str]:
    applied: list[str] = []
    with connect(url, vector=False) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version text PRIMARY KEY, applied_at timestamptz DEFAULT now())")
        done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if path.stem in done:
                continue
            sql = path.read_text()
            if DIM_TOKEN in sql:
                dim = embed.embedding_dim() if embedding_dim is None else embedding_dim
                sql = sql.replace(DIM_TOKEN, str(checked_dim(dim)))
            conn.execute(sql)
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
            applied.append(path.stem)
        conn.commit()
    return applied


def embedding_column_dim(conn: psycopg.Connection) -> int:
    """The declared dimension of `chunks.embedding` (pgvector keeps it in the column's atttypmod)."""
    return conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()[0]


if __name__ == "__main__":
    if sys.argv[1:] == ["migrate"]:
        print("applied:", migrate() or "nothing")
    else:
        sys.exit("usage: python -m app.db migrate")
