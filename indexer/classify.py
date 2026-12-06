"""Item hashes and the new / changed / acl_only / unchanged decision (spec §4 Classification).

`deleted` is decided by the caller: an item whose read raises ItemMissing while the index holds its path.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


def _sha(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def content_hash(title: str, body: str) -> str:
    return _sha(title + "\n" + body)


def meta_hash(meta: dict) -> str:
    return _sha(json.dumps([meta.get("effective_date"), meta.get("supersedes"), meta.get("doc_type"), meta.get("version")]))


def acl_hash(acl: list[str]) -> str:
    return _sha(json.dumps(sorted(acl)))


@dataclass
class Item:
    connector: str
    path: str
    doc_id: str
    title: str
    body: str
    acl: list[str]
    effective_date: str | None
    supersedes: str | None
    version: int | None
    doc_type: str | None
    content_hash: str
    acl_hash: str
    meta_hash: str
    stat_size: int | None
    stat_mtime_ns: int | None


def make_item(connector: str, path: str, text: str, meta: dict, stat_size: int | None, stat_mtime_ns: int | None) -> Item:
    title = str(meta.get("title") or "")
    acl = sorted({str(p) for p in meta.get("acl") or []})
    return Item(
        connector=connector,
        path=path,
        doc_id=str(meta["doc_id"]),
        title=title,
        body=text,
        acl=acl,
        effective_date=meta.get("effective_date"),
        supersedes=meta.get("supersedes") or None,
        version=meta.get("version"),
        doc_type=meta.get("doc_type"),
        content_hash=content_hash(title, text),
        acl_hash=acl_hash(acl),
        meta_hash=meta_hash(meta),
        stat_size=stat_size,
        stat_mtime_ns=stat_mtime_ns,
    )


def classify(item: Item, existing: dict | None) -> str:
    """`existing` is the stored documents row for item.doc_id (or None)."""
    if existing is None:
        return "new"
    if existing["content_hash"] != item.content_hash:
        return "changed"
    if (
        existing["acl_hash"] != item.acl_hash
        or existing["meta_hash"] != item.meta_hash
        or existing["path"] != item.path
        or existing["connector"] != item.connector
    ):
        return "acl_only"
    return "unchanged"
