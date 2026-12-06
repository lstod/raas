"""Chunking for the index (spec §4 Chunking).

The chunker itself lives in `corpus.lexical.chunk_text` so the generator's hard-question check and the index
chunk identically: paragraph-aware, ~150 target, hard max 200 tokens estimated as ceil(words * 1.35).
"""

from __future__ import annotations

import hashlib
import math

from app import config
from corpus.lexical import chunk_text

__all__ = ["chunk_text", "chunk_document", "chunk_hash", "embedding_input", "estimate_tokens"]


def estimate_tokens(text_or_words: str | int) -> int:
    words = text_or_words if isinstance(text_or_words, int) else len(text_or_words.split())
    return math.ceil(words * 1.35)


def embedding_input(title: str, chunk: str) -> str:
    return f"{title}\n{chunk}"


def chunk_document(text: str) -> list[str]:
    """Chunk with the deployment config's chunking settings."""
    return chunk_text(
        text,
        target_tokens=int(config.get("chunking.target_tokens", 150)),
        max_tokens=int(config.get("chunking.max_tokens", 200)),
    )


def chunk_hash(title: str, chunk: str) -> str:
    return hashlib.sha256(embedding_input(title, chunk).encode("utf-8")).hexdigest()
