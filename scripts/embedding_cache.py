"""Export or import the embedding cache (chunk_hash -> vector) as an .npz file, e.g. to restore it in CI.

    python -m scripts.embedding_cache export|import [--path .cache/embeddings.npz]

The key is the hash of the embedding input, so an imported entry can never be stale: unchanged chunk text is
looked up instead of re-embedded, and changed text simply misses.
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

DEFAULT_PATH = config.ROOT / ".cache" / "embeddings.npz"


def as_array(v) -> np.ndarray:
    return np.asarray(v.to_numpy() if isinstance(v, Vector) else v, dtype=np.float32)


def export_cache(path: str | Path = DEFAULT_PATH, url: str | None = None) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with db.connect(url) as conn:
        rows = conn.execute("SELECT chunk_hash, embedding FROM embedding_cache ORDER BY chunk_hash").fetchall()
    hashes = np.array([h for h, _ in rows], dtype="U64")
    vectors = np.stack([as_array(v) for _, v in rows]) if rows else np.zeros((0, DIM), np.float32)
    with path.open("wb") as fh:
        np.savez_compressed(fh, chunk_hash=hashes, embedding=vectors)
    return len(rows)


def import_cache(path: str | Path = DEFAULT_PATH, url: str | None = None) -> int:
    """Insert every entry not already cached; returns the number of rows added."""
    data = np.load(Path(path))
    hashes, vectors = data["chunk_hash"], data["embedding"]
    with db.connect(url) as conn:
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
