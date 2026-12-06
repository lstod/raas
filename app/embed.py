"""Embedders: the real fastembed model, and a deterministic hashing embedder for tests."""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

from app import config

DIM = 384


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]: ...


class FastEmbedder:
    def __init__(self, model: str, batch_size: int = 32):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model)
        self._batch = batch_size

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        return [np.asarray(v, dtype=np.float32) for v in self._model.embed(list(texts), batch_size=self._batch)]

    def tokenizer(self):
        return self._model.model.tokenizer


class HashEmbedder:
    """Bag of hashed word features, L2-normalised. Similar texts get similar vectors; no model, no network."""

    name = "hash"
    _word = re.compile(r"[a-z0-9]+")

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        out = []
        for text in texts:
            v = np.zeros(DIM, dtype=np.float32)
            for w in self._word.findall(text.lower()):
                h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")
                v[h % DIM] += 1.0 if (h >> 32) & 1 else -1.0
            n = float(np.linalg.norm(v))
            out.append(v / n if n else v)
        return out


@lru_cache(maxsize=4)
def get_embedder(name: str | None = None) -> Embedder:
    """`name`, else env RAAS_EMBEDDING_MODEL, else `retrieval.embedding_model`. Cached per name, so the env
    var is read once per process; tests that change it call `get_embedder.cache_clear()`."""
    name = name or os.environ.get("RAAS_EMBEDDING_MODEL") or config.get("retrieval.embedding_model")
    if name == "hash":
        return HashEmbedder()
    if name.startswith("fastembed:"):
        return FastEmbedder(name.split(":", 1)[1])
    raise ValueError(f"unknown embedding model {name!r}")
