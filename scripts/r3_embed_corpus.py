"""Embed a built index's chunk texts with another embedder into a named embedding-cache file (round 3).

    python -m scripts.r3_embed_corpus --source-db raas_q8_b_1x_1 --model BAAI/bge-base-en-v1.5 --out PATH

Reads `chunk_hash, title, text` from the source database (read-only), checks every hash against
`indexer.chunking.chunk_hash`, and embeds `embedding_input(title, text)` with the call `app.embed.FastEmbedder.embed`
makes (one `TextEmbedding(model)`, `embed(texts, batch_size=32)`, float32). Only the batching differs: `--order length`
(the default) groups texts of similar token length; `--order hash` keeps hash order. Writes the
`scripts.embedding_cache` file format: `chunk_hash`, `embedding` and `embedder` ("fastembed:<model>"), sorted by hash.

Progress is checkpointed to `<out>.partial/` every `--checkpoint` texts, so a killed run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

from indexer.chunking import chunk_hash, embedding_input

BATCH = 32


def load_chunks(source_db: str, host_url: str) -> list[tuple[str, str]]:
    with psycopg.connect(f"{host_url}/{source_db}") as conn:
        conn.execute("SET default_transaction_read_only = on")
        rows = conn.execute(
            "SELECT DISTINCT ON (chunk_hash) chunk_hash, title, text FROM chunks ORDER BY chunk_hash"
        ).fetchall()
    out = []
    for h, title, text in rows:
        if chunk_hash(title, text) != h:
            raise SystemExit(f"r3_embed_corpus: chunk_hash mismatch for {h}")
        out.append((h, embedding_input(title, text)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.r3_embed_corpus")
    ap.add_argument("--source-db", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host-url", default="postgresql://postgres:postgres@localhost:5435")
    ap.add_argument("--checkpoint", type=int, default=4096)
    ap.add_argument("--order", choices=["hash", "length"], default="length")
    args = ap.parse_args(argv)

    out = Path(args.out)
    part = out.with_name(out.name + ".partial")
    part.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chunks = load_chunks(args.source_db, args.host_url)
    hashes = [h for h, _ in chunks]
    (part / "hashes.json").write_text(json.dumps({"source_db": args.source_db, "n": len(hashes)}))

    from fastembed import TextEmbedding

    model = TextEmbedding(args.model)
    # Batches of similar token length pad less (1.38x faster on a 384-text sample, min cosine to hash order
    # 0.9999995). The order is deterministic, so a resumed run continues the same sequence.
    order = list(range(len(chunks)))
    if args.order == "length":
        tok = model.model.tokenizer
        lengths = [len(tok.encode(c).ids) for _, c in chunks]
        order = sorted(order, key=lambda k: (lengths[k], hashes[k]))
    done = sorted(part.glob("vec-*.npy"))
    start = sum(np.load(p, mmap_mode="r").shape[0] for p in done)
    print(json.dumps({"event": "start", "n": len(chunks), "order": args.order, "resume_at": start,
                      "load_s": round(time.time() - t0, 1)}), flush=True)
    i = start
    embed_s = 0.0
    while i < len(chunks):
        j = min(i + args.checkpoint, len(chunks))
        t = time.time()
        texts = [chunks[k][1] for k in order[i:j]]
        vecs = np.stack([np.asarray(v, dtype=np.float32) for v in model.embed(texts, batch_size=BATCH)])
        embed_s += time.time() - t
        np.save(part / f"vec-{i:09d}.npy", vecs)
        print(json.dumps({"event": "chunk", "done": j, "n": len(chunks), "s": round(time.time() - t, 1),
                          "elapsed_s": round(time.time() - t0, 1)}), flush=True)
        i = j

    in_order = np.concatenate([np.load(p) for p in sorted(part.glob("vec-*.npy"))])
    if in_order.shape[0] != len(hashes):
        raise SystemExit(f"r3_embed_corpus: {in_order.shape[0]} vectors for {len(hashes)} hashes")
    vectors = np.empty_like(in_order)
    vectors[np.asarray(order)] = in_order
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        np.savez_compressed(fh, chunk_hash=np.array(hashes, dtype="U64"), embedding=vectors,
                            embedder=np.array(f"fastembed:{args.model}"))
    print(json.dumps({"event": "done", "n": len(hashes), "dim": int(vectors.shape[1]), "out": str(out),
                      "embed_s_this_process": round(embed_s, 1), "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
