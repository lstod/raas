"""The directory (users, groups, nested membership): `source/directory.json` plus a membership journal."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from connectors.base import parse_cursor, read_journal


@dataclass(frozen=True)
class MembershipChange:
    op: str  # "add_member" | "remove_member"
    group: str
    member: str
    seq: int


class DirectoryConnector:
    name = "directory"
    prefix = "dir"

    def __init__(self, source: Path):
        self.source = Path(source)
        self.path = self.source / "directory.json"
        self.journal = self.source / "_directory_journal.jsonl"

    def load(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def members(self) -> set[tuple[str, str]]:
        """Every direct (group_id, member_id) pair in directory.json."""
        return {(g["id"], m) for g in self.load().get("groups", []) for m in g.get("members", [])}

    def latest_seq(self) -> int:
        return max((e["seq"] for e in read_journal(self.journal)), default=0)

    def latest_cursor(self) -> str:
        return f"{self.prefix}:{self.latest_seq()}"

    def changes_since(self, cursor: str | None) -> tuple[list[MembershipChange], str]:
        after = 0 if cursor is None else parse_cursor(cursor, self.prefix)
        events = [e for e in read_journal(self.journal) if e["seq"] > after]
        changes = sorted(
            (
                MembershipChange(e["op"], e["group"], e["member"], e["seq"])
                for e in events
                if e.get("op") in ("add_member", "remove_member") and e.get("group") and e.get("member")
            ),
            key=lambda c: c.seq,
        )
        last = max((e["seq"] for e in events), default=after)
        return changes, f"{self.prefix}:{last}"
