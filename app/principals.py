"""Effective principals of a user, resolved through nested groups in the index's `group_members` at query time."""

from __future__ import annotations

import psycopg

# UNION (not UNION ALL) drops rows already produced, so a membership cycle stops the recursion.
EFFECTIVE_PRINCIPALS = """
WITH RECURSIVE reach(principal) AS (
    SELECT %(user_id)s::text
    UNION
    SELECT gm.group_id FROM group_members gm JOIN reach r ON gm.member_id = r.principal
)
SELECT principal FROM reach ORDER BY principal
"""


def effective_principals(conn: psycopg.Connection, user_id: str) -> list[str]:
    """The user id plus every group reachable through `group_members`, sorted."""
    rows = conn.execute(EFFECTIVE_PRINCIPALS, {"user_id": user_id}).fetchall()
    return sorted({user_id} | {r[0] for r in rows})
