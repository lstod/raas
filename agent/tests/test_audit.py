"""Audit log (spec §4 Audit; AC-10, AC-11 at the audit layer). The `/agent` 503 test (`-k api`) lands with the route."""

from __future__ import annotations

import json
import uuid

import psycopg
import pytest

from app import audit, config
from app.audit import AuditUnavailable

SPEC_COLUMNS = {
    "call_id", "run_id", "user_id", "tool", "args", "status", "decision", "row_count", "doc_ids", "latency_ms",
    "config_hash", "started_at", "finished_at",
}
SENTINEL_ROW_VALUE = "SENTINEL-ROW-7f3a"
SENTINEL_DOC_TEXT = "SENTINEL DOCUMENT TEXT 9c1e"


@pytest.fixture
def audit_db(agent_db_url: str, tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", agent_db_url)
    monkeypatch.setenv("RAAS_LOG_DIR", str(tmp_path / "logs"))
    return agent_db_url


def _row(url: str, cid: str) -> dict | None:
    with psycopg.connect(url) as conn:
        cur = conn.execute("SELECT * FROM audit.tool_calls WHERE call_id = %s", (uuid.UUID(cid),))
        rec = cur.fetchone()
        return dict(zip([d.name for d in cur.description], rec)) if rec else None


def _lines(cid: str | None = None) -> list[dict]:
    path = audit.log_path()
    if not path.exists():
        return []
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    return [line for line in lines if cid is None or line["call_id"] == cid]


def _begin(run_id: str, step: int = 1, idx: int = 0, tool: str = "run_sql", args: dict | None = None) -> str:
    return audit.begin_call(run_id=run_id, step=step, tool_call_index=idx, user_id="u005", tool=tool,
                            args=args if args is not None else {"sql": "SELECT count(*) FROM biz.orders"})


def test_table_has_exactly_the_spec_columns(audit_db: str) -> None:
    with psycopg.connect(audit_db) as conn:
        cols = {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = 'audit' AND table_name = 'tool_calls'")}
    assert cols == SPEC_COLUMNS


def test_call_id_is_deterministic_within_a_run() -> None:
    run = audit.new_run_id()
    assert audit.call_id(run, 2, 1) == audit.call_id(run, 2, 1) == str(uuid.uuid5(uuid.UUID(run), "2:1"))
    assert len({audit.call_id(run, s, i) for s in (1, 2) for i in (0, 1)}) == 4
    assert audit.call_id(run, 1, 0) != audit.call_id(audit.new_run_id(), 1, 0)


@pytest.mark.parametrize("final", audit.FINAL_STATUSES)
def test_started_then_exactly_one_final_status(audit_db: str, final: str) -> None:
    run = audit.new_run_id()
    cid = _begin(run)
    row = _row(audit_db, cid)
    assert row["status"] == "started" and row["finished_at"] is None
    assert row["config_hash"] == config.config_hash() and row["args"] == {"sql": "SELECT count(*) FROM biz.orders"}
    assert [line["event"] for line in _lines(cid)] == ["started"]

    assert audit.finish_call(cid, status=final, decision="allowed" if final == "completed" else final,
                             row_count=3, latency_ms=12.5) is True
    row = _row(audit_db, cid)
    assert row["status"] == final and row["finished_at"] is not None and row["row_count"] == 3
    assert row["latency_ms"] == 12.5

    # a second finish never sets a second final status
    assert audit.finish_call(cid, status="completed") is False
    assert _row(audit_db, cid)["status"] == final
    events = [line["event"] for line in _lines(cid)]
    assert events == ["started", final, "error"]
    assert _lines(cid)[-1]["status"] == final and _lines(cid)[-1]["attempted_status"] == "completed"


def test_started_row_is_committed_before_the_tool_runs(audit_db: str) -> None:
    seen: list[str] = []

    def tool(cid: str) -> None:
        # a different connection sees the row, so it was committed before execution
        seen.append(_row(audit_db, cid)["status"])

    cid = _begin(audit.new_run_id())
    tool(cid)
    audit.finish_call(cid, status="completed", decision="allowed", row_count=0)
    assert seen == ["started"]


def test_latency_defaults_to_elapsed_time(audit_db: str) -> None:
    cid = _begin(audit.new_run_id())
    audit.finish_call(cid, status="error", decision="invalid")
    assert _row(audit_db, cid)["latency_ms"] >= 0


def test_finish_after_abort_writes_error_line_and_no_second_final(audit_db: str) -> None:
    cid = _begin(audit.new_run_id())
    assert cid in audit.reconcile_aborted(0)
    aborted = _row(audit_db, cid)
    assert aborted["status"] == "aborted"

    assert audit.finish_call(cid, status="completed", decision="allowed", row_count=5) is False
    after = _row(audit_db, cid)
    assert after["status"] == "aborted" and after["finished_at"] == aborted["finished_at"] and after["row_count"] is None
    lines = _lines(cid)
    assert [line["event"] for line in lines] == ["started", "aborted", "error"]
    assert lines[-1]["status"] == "aborted" and lines[-1]["attempted_status"] == "completed"


def test_finish_unknown_call_writes_error_line(audit_db: str) -> None:
    cid = audit.call_id(audit.new_run_id(), 1, 0)
    assert audit.finish_call(cid, status="completed") is False
    assert [(line["event"], line["status"]) for line in _lines(cid)] == [("error", None)]


def test_reconcile_marks_only_stale_started_rows(audit_db: str) -> None:
    run = audit.new_run_id()
    stale, fresh, done = _begin(run, 1, 0), _begin(run, 1, 1), _begin(run, 2, 0)
    audit.finish_call(done, status="completed", decision="allowed", row_count=1)
    with psycopg.connect(audit_db) as conn:
        conn.execute("UPDATE audit.tool_calls SET started_at = started_at - interval '1 hour' WHERE call_id = %s",
                     (uuid.UUID(stale),))
    aborted = audit.reconcile_aborted(300)
    assert stale in aborted and fresh not in aborted and done not in aborted
    assert _row(audit_db, stale)["status"] == "aborted"
    assert _row(audit_db, fresh)["status"] == "started"
    assert _row(audit_db, done)["status"] == "completed"
    assert stale not in audit.reconcile_aborted(300)
    assert audit.finish_call(fresh, status="completed", decision="allowed", row_count=0) is True


def test_renamed_table_raises_and_tool_does_not_run(audit_db: str) -> None:
    executed: list[str] = []
    with psycopg.connect(audit_db, autocommit=True) as conn:
        conn.execute("ALTER TABLE audit.tool_calls RENAME TO tool_calls_renamed")
        try:
            with pytest.raises(AuditUnavailable):
                _begin(audit.new_run_id())
                executed.append("tool")
        finally:
            conn.execute("ALTER TABLE audit.tool_calls_renamed RENAME TO tool_calls")
    assert executed == []
    assert _lines() == []


def test_unreachable_database_raises(audit_db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:1/raas_agent_test")
    with pytest.raises(AuditUnavailable):
        _begin(audit.new_run_id())
    assert _lines() == []


def test_unwritable_log_raises_and_closes_the_row(audit_db: str, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    monkeypatch.setenv("RAAS_LOG_DIR", str(blocker))
    run = audit.new_run_id()
    with pytest.raises(AuditUnavailable):
        _begin(run)
    row = _row(audit_db, audit.call_id(run, 1, 0))
    assert row["status"] == "error" and row["decision"] == "audit_unavailable"


def test_finish_raises_when_database_is_gone(audit_db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cid = _begin(audit.new_run_id())
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:1/raas_agent_test")
    with pytest.raises(AuditUnavailable):
        audit.finish_call(cid, status="completed")
    monkeypatch.setenv("DATABASE_URL", audit_db)
    assert _row(audit_db, cid)["status"] == "started"
    audit.finish_call(cid, status="error", decision="invalid")


def test_only_allowed_fields_no_text_or_rows(audit_db: str) -> None:
    run = audit.new_run_id()
    sql_call = _begin(run, 1, 0, args={"sql": "SELECT name FROM biz.customers LIMIT 2"})
    doc_call = _begin(run, 1, 1, tool="search_documents", args={"query": "fuel surcharge policy", "k": 6})

    # result rows and document text have no way in: unknown fields are a TypeError, text as doc ids a ValueError
    with pytest.raises(TypeError):
        audit.finish_call(sql_call, status="completed", rows=[[SENTINEL_ROW_VALUE]])  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        audit.finish_call(doc_call, status="completed", text=SENTINEL_DOC_TEXT)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        audit.finish_call(doc_call, status="completed", doc_ids=[SENTINEL_DOC_TEXT])
    with pytest.raises(ValueError):
        audit.finish_call(sql_call, status="started")
    with pytest.raises(ValueError):
        audit.finish_call(sql_call, status="aborted")

    audit.finish_call(sql_call, status="completed", decision="allowed", row_count=2)
    audit.finish_call(doc_call, status="completed", decision="allowed", doc_ids=["POL-00012", "POL-00012#3"])
    assert _row(audit_db, doc_call)["doc_ids"] == ["POL-00012", "POL-00012#3"]

    lines = _lines(sql_call) + _lines(doc_call)
    assert len(lines) == 4
    for line in lines:
        assert set(line) <= audit.LOG_KEYS
        assert line["config_hash"] == config.config_hash()
    raw = audit.log_path().read_text()
    with psycopg.connect(audit_db) as conn:
        dumped = json.dumps(conn.execute("SELECT json_agg(t) FROM audit.tool_calls t").fetchone()[0], default=str)
    for blob in (raw, dumped):
        assert SENTINEL_ROW_VALUE not in blob and SENTINEL_DOC_TEXT not in blob
