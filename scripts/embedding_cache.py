"""Export or import the embedding cache (chunk_hash -> vector) as an .npz file, e.g. to restore it in CI.

    python -m scripts.embedding_cache export|import [--path .cache/embeddings.npz]

The key is the hash of the embedding input, so an imported entry can never be stale: unchanged chunk text is
looked up instead of re-embedded, and changed text simply misses.

The file also carries the name of the embedder that produced the vectors (the database's recorded embedder,
see indexer/run.py). Import refuses a database that records a different embedder, and otherwise records the
file's, in the same transaction as the rows, so a later build with another `--embedder` refuses. A file
written before the name was stored imports with a warning and records nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pgvector import Vector

from app import config, db
from app.embed import DIM
from indexer.run import record_embedder, recorded_embedder

DEFAULT_PATH = config.ROOT / ".cache" / "embeddings.npz"


def as_array(v) -> np.ndarray:
    return np.asarray(v.to_numpy() if isinstance(v, Vector) else v, dtype=np.float32)


def export_cache(path: str | Path = DEFAULT_PATH, url: str | None = None) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with db.connect(url) as conn:
        rows = conn.execute("SELECT chunk_hash, embedding FROM embedding_cache ORDER BY chunk_hash").fetchall()
        embedder = recorded_embedder(conn)
    hashes = np.array([h for h, _ in rows], dtype="U64")
    vectors = np.stack([as_array(v) for _, v in rows]) if rows else np.zeros((0, DIM), np.float32)
    named = {"embedder": np.array(embedder)} if embedder is not None else {}
    with path.open("wb") as fh:
        np.savez_compressed(fh, chunk_hash=hashes, embedding=vectors, **named)
    return len(rows)


def file_embedder(data) -> str | None:
    return str(data["embedder"]) if "embedder" in data.files else None


def import_cache(path: str | Path = DEFAULT_PATH, url: str | None = None) -> int:
    """Insert every entry not already cached; returns the number of rows added."""
    data = np.load(Path(path))
    hashes, vectors = data["chunk_hash"], data["embedding"]
    embedder = file_embedder(data)
    if embedder is None:
        print(
            f"warning: {path} does not name its embedder (exported before that was stored); importing without "
            "recording one, so the indexer cannot check these vectors against its --embedder",
            file=sys.stderr,
        )
    with db.connect(url) as conn:
        current = recorded_embedder(conn)
        if embedder is not None and current is not None and current != embedder:
            raise SystemExit(
                f"embedding_cache: {path} holds {embedder!r} vectors but the database records embedder {current!r}; "
                "import into a fresh database or one rebuilt with --rebuild-embeddings for that embedder"
            )
        before = conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0]
        conn.execute("CREATE TEMP TABLE cache_import (chunk_hash text, embedding vector(%s)) ON COMMIT DROP" % DIM)
        with conn.cursor() as cur:
            with cur.copy("COPY cache_import (chunk_hash, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["text", "vector"])
                for h, v in zip(hashes, vectors):
                    copy.write_row([str(h), Vector(v)])
        conn.execute(
            "INSERT INTO embedding_cache (chunk_hash, embedding) SELECT DISTINCT ON (chunk_hash) chunk_hash, embedding "
            "FROM cache_import ON CONFLICT (chunk_hash) DO NOTHING"
        )
        after = conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0]
        if embedder is not None:
            record_embedder(conn, embedder)
        conn.commit()
    return after - before


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.embedding_cache", description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    args = ap.parse_args(argv)
    if args.action == "export":
        print(json.dumps({"exported": export_cache(args.path), "path": args.path}))
    else:
        print(json.dumps({"imported": import_cache(args.path), "path": args.path}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
