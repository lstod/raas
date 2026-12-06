"""The Connector interface and a shared file-backed implementation of the simulated sources.

Each source is a directory of `<path>.md` documents with `<path>.md.meta.json` sidecars, plus an
append-only journal (`_delta.jsonl`, `_notifications.jsonl`) at its root. Journal events whose path is
absolute or climbs out of the root (`..`) are skipped like malformed events.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator, Protocol, runtime_checkable

SIDECAR = ".meta.json"


class ItemMissing(Exception):
    """The document or its sidecar does not exist in the source: the item is deleted."""


class ItemUnreadable(Exception):
    """The item exists but cannot be read or parsed (e.g. a half-written sidecar): never treated as a delete."""


@dataclass(frozen=True)
class ItemRef:
    path: str
    size: int  # document + sidecar bytes
    mtime_ns: int  # max of document and sidecar mtimes


@dataclass(frozen=True)
class Change:
    path: str
    kind: str  # "upsert" | "delete" | "acl"
    seq: int


@runtime_checkable
class Connector(Protocol):
    name: str

    def list_items(self) -> Iterator[ItemRef]: ...

    def read(self, path: str) -> tuple[str, dict]: ...

    def changes_since(self, cursor: str | None) -> tuple[list[Change], str]: ...

    def latest_cursor(self) -> str: ...


def read_journal(path: Path) -> Iterator[dict]:
    """Yield journal events in file order; a torn trailing line (writer mid-append) is skipped."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and isinstance(event.get("seq"), int):
                yield event


def parse_cursor(cursor: str, prefix: str) -> int:
    head, sep, tail = cursor.partition(":")
    if head != prefix or not sep or not tail.isdigit():
        raise ValueError(f"cursor {cursor!r} is not a {prefix}:<seq> cursor")
    return int(tail)


class FileConnector:
    """A source rooted at a directory with a JSONL journal; subclasses map journal events to changes."""

    name: str
    prefix: str
    journal_name: str

    def __init__(self, root: Path):
        self.root = Path(root)
        self.journal = self.root / self.journal_name

    # --- items -------------------------------------------------------------------------------------
    @staticmethod
    def confined(path: str) -> bool:
        """True when `path` is a relative path that stays inside the source root."""
        p = PurePosixPath(path)
        return bool(path) and "\\" not in path and not p.is_absolute() and ".." not in p.parts

    def _files(self, path: str) -> tuple[Path, Path]:
        if not self.confined(path):
            raise ValueError(f"{self.name}: path {path!r} escapes the source root")
        doc = self.root / path
        return doc, doc.with_name(doc.name + SIDECAR)

    def stat(self, path: str) -> ItemRef | None:
        doc, side = self._files(path)
        try:
            a, b = doc.stat(), side.stat()
        except OSError:
            return None
        return ItemRef(path, a.st_size + b.st_size, max(a.st_mtime_ns, b.st_mtime_ns))

    def list_items(self) -> Iterator[ItemRef]:
        if not self.root.exists():
            return
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames.sort()
            rel_dir = os.path.relpath(dirpath, self.root)
            for fname in sorted(filenames):
                if not fname.endswith(".md") or (rel_dir == "." and fname.startswith("_")):
                    continue
                rel = fname if rel_dir == "." else f"{rel_dir}/{fname}".replace(os.sep, "/")
                ref = self.stat(rel)
                if ref is not None:
                    yield ref

    def read(self, path: str) -> tuple[str, dict]:
        """Text and sidecar meta; raises ItemMissing only when a file is absent, ItemUnreadable otherwise."""
        doc, side = self._files(path)
        try:
            text = doc.read_text(encoding="utf-8")
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise ItemMissing(path) from exc
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ItemUnreadable(f"{self.name}:{path}: {exc}") from exc
        if not isinstance(meta, dict) or not meta.get("doc_id"):
            raise ItemUnreadable(f"{self.name}:{path}: sidecar is not an object with a doc_id")
        return text, meta

    # --- journal -----------------------------------------------------------------------------------
    def _event_change(self, event: dict) -> Change | None:
        raise NotImplementedError

    def latest_seq(self) -> int:
        return max((e["seq"] for e in read_journal(self.journal)), default=0)

    def latest_cursor(self) -> str:
        return f"{self.prefix}:{self.latest_seq()}"

    def changes_since(self, cursor: str | None) -> tuple[list[Change], str]:
        if cursor is None:
            seq = self.latest_seq()
            return [Change(ref.path, "upsert", seq) for ref in self.list_items()], f"{self.prefix}:{seq}"
        after = parse_cursor(cursor, self.prefix)
        events = [e for e in read_journal(self.journal) if e["seq"] > after]
        changes = sorted(
            (c for e in events if (c := self._event_change(e)) and self.confined(c.path)), key=lambda c: c.seq
        )
        last = max((e["seq"] for e in events), default=after)
        return changes, f"{self.prefix}:{last}"
