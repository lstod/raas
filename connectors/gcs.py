"""Cloud Storage-shaped source: `source/gcs/<bucket>/...md` with generations and a notification journal."""

from __future__ import annotations

from pathlib import Path

from connectors.base import Change, FileConnector

EVENTS = {"OBJECT_FINALIZE": "upsert", "OBJECT_DELETE": "delete", "OBJECT_METADATA_UPDATE": "acl"}


class GCSConnector(FileConnector):
    name = "gcs"
    prefix = "gcs"
    journal_name = "_notifications.jsonl"

    def __init__(self, source: Path):
        super().__init__(Path(source) / "gcs")

    def _event_change(self, event: dict) -> Change | None:
        kind = EVENTS.get(event.get("event"))
        path = event.get("object")
        return Change(path, kind, event["seq"]) if kind and path else None
