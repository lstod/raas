"""Agent tool-call audit log (spec §4 Audit).

Every tool call gets a row in `audit.tool_calls`, committed as `started` on its own admin connection before the
tool runs, plus one JSON line per state change in `$RAAS_LOG_DIR/tool_calls.jsonl` (default `logs/`). If
either write fails, `begin_call` raises `AuditUnavailable` and the caller must not run the tool (the API answers
503). `finish_call` moves a row out of `started` exactly once; `reconcile_aborted` marks calls whose process
died as `aborted`. Records hold SQL text, decisions, row counts, doc ids, latency and the config hash, never
document text or result rows: `finish_call` accepts only those typed fields.
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg.types.json import Jsonb

from app import config

STARTED = "started"
FINAL_STATUSES = ("completed", "rejected", "error")
ABORTED = "aborted"

# Every key a JSON line may carry; nothing else is ever written.
LOG_KEYS = frozenset({
    "ts", "event", "call_id", "run_id", "user_id", "tool", "args", "status", "decision", "row_count",
    "doc_ids", "latency_ms", "config_hash", "attempted_status", "reason", "plan_cost", "plan_cost_capped",
    "cost_sqlstate",
})

_DOC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:#-]{0,63}$")
_SQLSTATE = re.compile(r"^[0-9A-Z]{5}$")
_CONNECT_TIMEOUT_S = 5


class AuditUnavailable(RuntimeError):
    """The audit row or log line could not be written; the tool call must not run."""


def new_run_id() -> str:
    return str(uuid.uuid4())


def call_id(run_id: str, step: int, tool_call_index: int) -> str:
    """Deterministic within a run: the same step and tool-call index always give the same id."""
    return str(uuid.uuid5(uuid.UUID(str(run_id)), f"{step}:{tool_call_index}"))


def log_path() -> Path:
    return Path(os.environ.get("RAAS_LOG_DIR") or config.ROOT / "logs") / "tool_calls.jsonl"


def _connect(url: str | None) -> psycopg.Connection:
    return psycopg.connect(url or config.database_url(), connect_timeout=_CONNECT_TIMEOUT_S)


def _append(record: dict[str, Any]) -> None:
    line = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    extra = set(line) - LOG_KEYS
    if extra:
        raise ValueError(f"audit log line has keys outside LOG_KEYS: {sorted(extra)}")
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _doc_ids(doc_ids: Iterable[str] | None) -> list[str] | None:
    if doc_ids is None:
        return None
    out = list(doc_ids)
    bad = [d for d in out if not isinstance(d, str) or not _DOC_ID.match(d)]
    if bad:
        raise ValueError("doc_ids must be document or chunk ids")
    return out


def begin_call(
    *, run_id: str, step: int, tool_call_index: int, user_id: str, tool: str, args: dict[str, Any],
    url: str | None = None,
) -> str:
    """Commit a `started` row and its JSON line; return the call id. Raises AuditUnavailable on any failure."""
    cid = call_id(run_id, step, tool_call_index)
    chash = config.config_hash()
    try:
        with _connect(url) as conn:
            conn.execute(
                "INSERT INTO audit.tool_calls (call_id, run_id, user_id, tool, args, status, config_hash)"
                " VALUES (%s, %s, %s, %s, %s, 'started', %s)",
                (uuid.UUID(cid), uuid.UUID(str(run_id)), user_id, tool, Jsonb(args), chash),
            )
            conn.commit()
    except Exception as exc:  # noqa: BLE001  fail closed: no committed row, no tool call
        raise AuditUnavailable("audit row could not be written") from exc
    try:
        _append({"event": STARTED, "call_id": cid, "run_id": str(run_id), "user_id": user_id, "tool": tool,
                 "args": args, "status": STARTED, "config_hash": chash})
    except (OSError, TypeError, ValueError) as exc:
        _close_unlogged(cid, url)
        raise AuditUnavailable("audit log line could not be written") from exc
    return cid


def _close_unlogged(cid: str, url: str | None) -> None:
    """The row committed but its log line didn't: the tool won't run, so close the row as `error`."""
    try:
        with _connect(url) as conn:
            conn.execute(
                "UPDATE audit.tool_calls SET status = 'error', decision = 'audit_unavailable',"
                " finished_at = clock_timestamp() WHERE call_id = %s AND status = 'started'",
                (uuid.UUID(cid),),
            )
            conn.commit()
    except psycopg.Error:
        pass  # left `started`; reconcile_aborted closes it


def _cost(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)


def finish_call(
    cid: str, *, status: str, decision: str | None = None, row_count: int | None = None,
    doc_ids: Iterable[str] | None = None, latency_ms: float | None = None, url: str | None = None,
    plan_cost: float | None = None, plan_cost_capped: float | None = None, cost_sqlstate: str | None = None,
) -> bool:
    """Set the final status of a `started` call. Returns False, writing an `error` JSON line and leaving the
    row alone, when the call is no longer `started` (already aborted or finished)."""
    if status not in FINAL_STATUSES:
        raise ValueError(f"final status must be one of {FINAL_STATUSES}")
    if row_count is not None and (isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0):
        raise ValueError("row_count must be a non-negative int")
    plan_cost, plan_cost_capped = _cost(plan_cost, "plan_cost"), _cost(plan_cost_capped, "plan_cost_capped")
    if cost_sqlstate is not None and (not isinstance(cost_sqlstate, str) or not _SQLSTATE.match(cost_sqlstate)):
        raise ValueError("cost_sqlstate must be a five-character SQLSTATE")
    ids = _doc_ids(doc_ids)
    try:
        with _connect(url) as conn:
            row = conn.execute(
                "UPDATE audit.tool_calls SET status = %s, decision = %s, row_count = %s, doc_ids = %s,"
                " latency_ms = coalesce(%s, extract(epoch FROM clock_timestamp() - started_at) * 1000),"
                " plan_cost = %s, plan_cost_capped = %s, cost_sqlstate = %s,"
                " finished_at = clock_timestamp()"
                " WHERE call_id = %s AND status = 'started'"
                " RETURNING run_id, user_id, tool, latency_ms, config_hash",
                (status, decision, row_count, ids, latency_ms, plan_cost, plan_cost_capped, cost_sqlstate,
                 uuid.UUID(cid)),
            ).fetchone()
            current = None
            if row is None:
                found = conn.execute("SELECT status FROM audit.tool_calls WHERE call_id = %s", (uuid.UUID(cid),)).fetchone()
                current = found[0] if found else None
            conn.commit()
    except psycopg.Error as exc:
        raise AuditUnavailable("audit row could not be finished") from exc
    try:
        if row is None:
            _append({"event": "error", "call_id": cid, "status": current, "attempted_status": status,
                     "reason": "call is not started" if current else "no such call",
                     "config_hash": config.config_hash()})
            return False
        run_id, user_id, tool, latency, chash = row
        _append({"event": status, "call_id": cid, "run_id": str(run_id), "user_id": user_id, "tool": tool,
                 "status": status, "decision": decision, "row_count": row_count, "doc_ids": ids,
                 "latency_ms": latency, "config_hash": chash, "plan_cost": plan_cost,
                 "plan_cost_capped": plan_cost_capped, "cost_sqlstate": cost_sqlstate})
    except OSError as exc:
        raise AuditUnavailable("audit log line could not be written") from exc
    return True


def reconcile_aborted(older_than_s: float, url: str | None = None) -> list[str]:
    """Mark `started` calls older than `older_than_s` seconds as `aborted`; returns their call ids."""
    try:
        with _connect(url) as conn:
            rows = conn.execute(
                "UPDATE audit.tool_calls SET status = 'aborted', finished_at = clock_timestamp()"
                " WHERE status = 'started' AND started_at <= clock_timestamp() - make_interval(secs => %s)"
                " RETURNING call_id, run_id, user_id, tool, config_hash",
                (float(older_than_s),),
            ).fetchall()
            conn.commit()
    except psycopg.Error as exc:
        raise AuditUnavailable("audit rows could not be reconciled") from exc
    try:
        for cid, run_id, user_id, tool, chash in rows:
            _append({"event": ABORTED, "call_id": str(cid), "run_id": str(run_id), "user_id": user_id,
                     "tool": tool, "status": ABORTED, "config_hash": chash})
    except OSError as exc:
        raise AuditUnavailable("audit log line could not be written") from exc
    return [str(r[0]) for r in rows]
