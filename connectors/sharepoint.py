"""SharePoint-shaped source: `source/sharepoint/<site>/...md` and a delta journal read after a token."""

from __future__ import annotations

from pathlib import Path

from connectors.base import Change, FileConnector

OPS = {"upsert": "upsert", "delete": "delete", "acl": "acl"}


class SharePointConnector(FileConnector):
    name = "sharepoint"
    prefix = "sp"
    journal_name = "_delta.jsonl"

    def __init__(self, source: Path):
        super().__init__(Path(source) / "sharepoint")

    def _event_change(self, event: dict) -> Change | None:
        kind = OPS.get(event.get("op"))
        path = event.get("path")
        return Change(path, kind, event["seq"]) if kind and path else None
