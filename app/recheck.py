"""Fail-closed recheck of retrieved hits against the source systems, before any text reaches the model.

The index is trusted only for where a document's files live (`documents.connector`, `documents.path`). The
sidecar ACL and the directory membership are re-read from `source/`, and a hit is kept only if the sidecar
names the same doc_id and its ACL intersects the user's principals computed from the source directory.
Anything else (missing or unreadable file, bad JSON, doc_id mismatch, unknown user or document, missing
source dir, any exception) drops the hit. Revocations therefore apply on the next call; grants apply only
once the index has synced them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence, TypeVar

from app import config, db

SIDECAR = ".meta.json"
CONNECTORS = frozenset({"sharepoint", "gcs"})

H = TypeVar("H")


class SourceView:
    """Lazy, cached, read-only view of one source tree: directory principals and document sidecars.

    `recheck` builds one per call. The leak sweep may share one across users through recheck's private
    `_view` keyword; principals are cached per user id, so one user's principals are never applied to another.
    """

    def __init__(self, source_dir: str | Path):
        self.root = Path(source_dir)
        self._parents: dict[str, set[str]] | None = None
        self._users: set[str] | None = None
        self._principals: dict[str, frozenset[str]] = {}
        self._sidecars: dict[tuple[str, str], Any] = {}

    def _load_directory(self) -> None:
        if self._parents is not None:
            return
        directory = json.loads((self.root / "directory.json").read_text(encoding="utf-8"))
        users = {u["id"] for u in directory["users"]}
        parents: dict[str, set[str]] = {}
        for group in directory["groups"]:
            for member in group["members"]:
                parents.setdefault(member, set()).add(group["id"])
        self._users, self._parents = users, parents

    def principals(self, user_id: str) -> frozenset[str]:
        """The user id plus every group containing it directly or through nesting; raises for an unknown user."""
        if user_id in self._principals:
            return self._principals[user_id]
        self._load_directory()
        if user_id not in self._users:
            raise LookupError("unknown user")
        seen: set[str] = set()
        stack = list(self._parents.get(user_id, ()))
        while stack:
            group = stack.pop()
            if group in seen:
                continue
            seen.add(group)
            stack.extend(self._parents.get(group, ()))
        result = frozenset({user_id} | seen)
        self._principals[user_id] = result
        return result

    def sidecar(self, connector: str, path: str) -> dict:
        """The parsed sidecar of a live document; raises if the location is invalid or a file is missing."""
        key = (connector, path)
        if key not in self._sidecars:
            try:
                self._sidecars[key] = self._read_sidecar(connector, path)
            except Exception as exc:  # cached so a shared view reads each file once
                self._sidecars[key] = exc
        value = self._sidecars[key]
        if isinstance(value, Exception):
            raise value
        return value

    def _read_sidecar(self, connector: str, path: str) -> dict:
        if connector not in CONNECTORS or not isinstance(path, str) or not path:
            raise LookupError("invalid location")
        base = (self.root / connector).resolve()
        doc = (base / path).resolve()
        if not doc.is_relative_to(base):
            raise LookupError("location outside the source")
        if not doc.is_file():
            raise FileNotFoundError("document file missing")
        meta = json.loads(doc.with_name(doc.name + SIDECAR).read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("sidecar is not an object")
        return meta


def _locations(conn, doc_ids: list[str]) -> dict[str, tuple[str, str]]:
    rows = conn.execute("SELECT doc_id, connector, path FROM documents WHERE doc_id = ANY(%s)", (doc_ids,)).fetchall()
    return {doc_id: (connector, path) for doc_id, connector, path in rows}


def _allowed(hit, user_principals: frozenset[str], location: tuple[str, str] | None, view: SourceView) -> bool:
    if location is None:
        return False
    meta = view.sidecar(*location)
    if meta.get("doc_id") != hit.doc_id:
        return False
    acl = meta.get("acl")
    if not isinstance(acl, list) or not all(isinstance(p, str) for p in acl):
        return False
    return not user_principals.isdisjoint(acl)


def recheck(
    user_id: str,
    hits: Sequence[H],
    source_dir: str | Path | None = None,
    *,
    conn=None,
    _view: SourceView | None = None,
) -> tuple[list[H], list[H]]:
    """Split `hits` into (kept, dropped), preserving order. Never raises; every failure drops."""
    hits = list(hits)
    if not hits:
        return [], []
    try:
        view = _view if _view is not None else SourceView(config.source_dir(source_dir))
        if not view.root.is_dir():
            return [], hits
        user_principals = view.principals(user_id)
        doc_ids = sorted({h.doc_id for h in hits})
        if conn is None:
            with db.connect(vector=False) as own:
                locations = _locations(own, doc_ids)
        else:
            locations = _locations(conn, doc_ids)
    except Exception:
        return [], hits
    kept: list[H] = []
    dropped: list[H] = []
    for hit in hits:
        try:
            ok = _allowed(hit, user_principals, locations.get(hit.doc_id), view)
        except Exception:
            ok = False
        (kept if ok else dropped).append(hit)
    return kept, dropped
