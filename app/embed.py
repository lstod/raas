"""Embedders: the real fastembed model, and a deterministic hashing embedder for tests."""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

from app import config

HASH_DIM = 384

# Prepended to search queries (`embed_query`) only, never to passages.
QUERY_PREFIX = {"fastembed:BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]: ...


class FastEmbedder:
    def __init__(self, model: str, batch_size: int = 32):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model)
        self._batch = batch_size
        self.dim = embedding_dim(self.name)

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        return [np.asarray(v, dtype=np.float32) for v in self._model.embed(list(texts), batch_size=self._batch)]

    def tokenizer(self):
        return self._model.model.tokenizer


class HashEmbedder:
    """Bag of hashed word features, L2-normalised. Similar texts get similar vectors; no model, no network."""

    name = "hash"
    dim = HASH_DIM
    _word = re.compile(r"[a-z0-9]+")

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        out = []
        for text in texts:
            v = np.zeros(HASH_DIM, dtype=np.float32)
            for w in self._word.findall(text.lower()):
                h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")
                v[h % HASH_DIM] += 1.0 if (h >> 32) & 1 else -1.0
            n = float(np.linalg.norm(v))
            out.append(v / n if n else v)
        return out


def embedder_name(name: str | None = None) -> str:
    """`name`, else env RAAS_EMBEDDING_MODEL, else `retrieval.embedding_model`: the `.name` of the embedder
    `get_embedder(name)` gives, without loading it."""
    name = name or os.environ.get("RAAS_EMBEDDING_MODEL") or config.get("retrieval.embedding_model")
    if name != "hash" and not name.startswith("fastembed:"):
        raise ValueError(f"unknown embedding model {name!r}")
    return name


def embedding_dim(name: str | None = None) -> int:
    """The vector width of the embedder `name` resolves to, from fastembed's model list (nothing is downloaded)."""
    name = embedder_name(name)
    if name == "hash":
        return HASH_DIM
    from fastembed import TextEmbedding

    return TextEmbedding.get_embedding_size(name.split(":", 1)[1])


@lru_cache(maxsize=4)
def get_embedder(name: str | None = None) -> Embedder:
    """`name`, else env RAAS_EMBEDDING_MODEL, else `retrieval.embedding_model`. Cached per name, so the env
    var is read once per process; tests that change it call `get_embedder.cache_clear()`."""
    name = embedder_name(name)
    if name == "hash":
        return HashEmbedder()
    return FastEmbedder(name.split(":", 1)[1])


def embed_query(text: str, embedder: Embedder | None = None) -> np.ndarray:
    """A search query's vector from `embedder` (default: the configured one), with its model's `QUERY_PREFIX`
    (if any) prepended."""
    emb = get_embedder() if embedder is None else embedder
    return emb.embed([QUERY_PREFIX.get(emb.name, "") + text])[0]
