"""Run the indexer with timers around the embedder and the database, for evidence scripts.

    python -m scripts.timed_indexer [--mode auto|delta|reconcile] [--source source] [--batch 100] [--full-hash] [--embedder NAME]
                                    [--rebuild-embeddings]

Same arguments and behaviour as `python -m indexer.run`; the printed summary gains a `timing` object:
`model_load_seconds` (building the embedder), `embedding_seconds` (inside `Embedder.embed`), `db_seconds`
(statement execution and commits), and `other_seconds` (file reads, hashing, chunking, Python) so that the
four add up to the summary's `seconds`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import psycopg
from pgvector.psycopg import register_vector

from app import config, db
import indexer.run as indexer_run

TIMES = {"model_load": 0.0, "embedding": 0.0, "db": 0.0}
COUNTS = {"embed_calls": 0, "texts_embedded": 0, "statements": 0, "commits": 0}


class TimedCursor(psycopg.Cursor):
    def execute(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return super().execute(*args, **kwargs)
        finally:
            TIMES["db"] += time.perf_counter() - t0
            COUNTS["statements"] += 1

    def executemany(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return super().executemany(*args, **kwargs)
        finally:
            TIMES["db"] += time.perf_counter() - t0
            COUNTS["statements"] += 1


class TimedConnection(psycopg.Connection):
    def commit(self) -> None:
        t0 = time.perf_counter()
        try:
            super().commit()
        finally:
            TIMES["db"] += time.perf_counter() - t0
            COUNTS["commits"] += 1


def timed_connect(url: str | None = None, *, autocommit: bool = False, vector: bool = True) -> psycopg.Connection:
    conn = TimedConnection.connect(url or config.database_url(), autocommit=autocommit, cursor_factory=TimedCursor)
    if vector:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            conn.rollback()
    return conn


class TimedEmbedder:
    def __init__(self, inner):
        self._inner = inner
        self.name = inner.name

    def embed(self, texts):
        t0 = time.perf_counter()
        try:
            return self._inner.embed(texts)
        finally:
            TIMES["embedding"] += time.perf_counter() - t0
            COUNTS["embed_calls"] += 1
            COUNTS["texts_embedded"] += len(texts)


def timed_get_embedder(name: str | None = None):
    t0 = time.perf_counter()
    inner = _get_embedder(name)
    TIMES["model_load"] += time.perf_counter() - t0
    return TimedEmbedder(inner)


_get_embedder = indexer_run.get_embedder


def timing(total: float) -> dict:
    accounted = TIMES["model_load"] + TIMES["embedding"] + TIMES["db"]
    return {
        "model_load_seconds": round(TIMES["model_load"], 3),
        "embedding_seconds": round(TIMES["embedding"], 3),
        "db_seconds": round(TIMES["db"], 3),
        "other_seconds": round(max(total - accounted, 0.0), 3),
        **COUNTS,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.timed_indexer", description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["auto", "delta", "reconcile"], default="auto")
    ap.add_argument("--source", default=str(config.ROOT / "source"))
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--full-hash", action="store_true")
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--rebuild-embeddings", action="store_true")
    args = ap.parse_args(argv)
    indexer_run.get_embedder = timed_get_embedder
    db.connect = timed_connect
    summary = indexer_run.run(
        args.source, mode=args.mode, batch=args.batch, full_hash=args.full_hash, embedder=args.embedder,
        rebuild_embeddings=args.rebuild_embeddings,
    )
    summary["timing"] = timing(summary["seconds"])
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
