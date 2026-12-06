"""Export or import the embedding cache (chunk_hash -> vector) as an .npz file, e.g. to restore it in CI.

    python -m scripts.embedding_cache export|import [--path .cache/embeddings.npz] [--embedder NAME]

The key is the hash of the embedding input, so an imported entry can never be stale: unchanged chunk text is
looked up instead of re-embedded, and changed text simply misses.

The file also carries the name of the embedder that produced the vectors, so vectors of one embedder never
reach an index built with another (see the `_embedder` record in indexer/run.py):
- export writes the database's recorded embedder; a database that records none (e.g. one that only holds an
  unnamed import) needs `--embedder NAME`, and `--embedder` must match a recorded name;
- import takes the name from the file, or from `--embedder` for a file written before names were stored (an
  unnamed file without `--embedder` is refused); `--embedder` must match a named file. It refuses a database
  that records a different embedder, and otherwise records the name in the same transaction as the rows, so
  a later build with another `--embedder` refuses.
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


def export_cache(path: str | Path = DEFAULT_PATH, url: str | None = None, embedder: str | None = None) -> int:
    path = Path(path)
    with db.connect(url) as conn:
        recorded = recorded_embedder(conn)
        if recorded is not None and embedder is not None and recorded != embedder:
            raise SystemExit(f"embedding_cache: the database records embedder {recorded!r}, not --embedder {embedder!r}")
        name = recorded or embedder
        if name is None:
            raise SystemExit(
                "embedding_cache: the database records no embedder, so the export could not say which model made "
                "its vectors; pass --embedder NAME"
            )
        rows = conn.execute("SELECT chunk_hash, embedding FROM embedding_cache ORDER BY chunk_hash").fetchall()
    hashes = np.array([h for h, _ in rows], dtype="U64")
    vectors = np.stack([as_array(v) for _, v in rows]) if rows else np.zeros((0, DIM), np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        np.savez_compressed(fh, chunk_hash=hashes, embedding=vectors, embedder=np.array(name))
    return len(rows)


def file_embedder(data) -> str | None:
    return str(data["embedder"]) if "embedder" in data.files else None


def import_cache(path: str | Path = DEFAULT_PATH, url: str | None = None, embedder: str | None = None) -> int:
    """Insert every entry not already cached and record the embedder; returns the number of rows added."""
    data = np.load(Path(path))
    hashes, vectors = data["chunk_hash"], data["embedding"]
    named = file_embedder(data)
    if named is not None and embedder is not None and named != embedder:
        raise SystemExit(f"embedding_cache: {path} holds {named!r} vectors, not --embedder {embedder!r}")
    name = named or embedder
    if name is None:
        raise SystemExit(
            f"embedding_cache: {path} does not name its embedder (exported before that was stored); pass "
            "--embedder NAME for the embedder that produced it"
        )
    with db.connect(url) as conn:
        current = recorded_embedder(conn)
        if current is not None and current != name:
            raise SystemExit(
                f"embedding_cache: {path} holds {name!r} vectors but the database records embedder {current!r}; "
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
        record_embedder(conn, name)
        conn.commit()
    return after - before


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.embedding_cache", description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    ap.add_argument("--embedder", default=None, help="name the embedder when the database (export) or file (import) does not")
    args = ap.parse_args(argv)
    if args.action == "export":
        print(json.dumps({"exported": export_cache(args.path, embedder=args.embedder), "path": args.path}))
    else:
        print(json.dumps({"imported": import_cache(args.path, embedder=args.embedder), "path": args.path}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
