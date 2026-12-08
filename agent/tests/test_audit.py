"""Audit log (spec §4 Audit; AC-10, AC-11), and `POST /agent` (`-k api`): 401, 503 and startup reconcile."""

from __future__ import annotations

import json
import uuid

import psycopg
import pytest

from app import audit, config
from app.audit import AuditUnavailable
from app.main import AGENT_UNAVAILABLE

SPEC_COLUMNS = {
    "call_id", "run_id", "user_id", "tool", "args", "status", "decision", "row_count", "doc_ids", "latency_ms",
    "config_hash", "started_at", "finished_at", "plan_cost", "plan_cost_capped", "cost_sqlstate",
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


# --- POST /agent (T10) -----------------------------------------------------------------------------------
API_TOKEN_SECRET = "a7" * 32


@pytest.fixture
def api_env(biz_db: str, directory_source, tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", biz_db)
    monkeypatch.setenv("RAAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RAAS_TOKEN_SECRET", API_TOKEN_SECRET)
    monkeypatch.delenv("RAAS_KILL_AT", raising=False)
    return biz_db


def _client(source, script: list):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.provider import FakeModel

    fake = FakeModel("scripted", script=script)
    return TestClient(create_app(agent_model=fake, source_dir=source)), fake


def _bearer(user: str) -> dict:
    from app import auth

    return {"Authorization": f"Bearer {auth.issue(user)}"}


COUNT_SQL = {"tool_calls": [{"name": "run_sql", "input": {"sql": "SELECT count(*) AS n FROM biz.products"}}]}


def test_api_agent_200_has_the_exact_shape(api_env, directory_source, sample_users) -> None:
    client, _ = _client(directory_source, [COUNT_SQL, "There are 40 products."])
    with client:
        r = client.post("/agent", json={"message": "How many products?"}, headers=_bearer(sample_users["sales_na"]))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"run_id", "reply", "tool_calls", "config_hash"}
    assert body["reply"] == "There are 40 products." and body["config_hash"] == config.config_hash()
    assert len(body["tool_calls"]) == 1 and set(body["tool_calls"][0]) == {"call_id", "tool", "decision"}
    assert body["tool_calls"][0]["tool"] == "run_sql" and body["tool_calls"][0]["decision"] == "allowed"
    row = _row(api_env, body["tool_calls"][0]["call_id"])
    assert row["status"] == "completed" and str(row["run_id"]) == body["run_id"]
    assert row["user_id"] == sample_users["sales_na"]


def test_api_agent_refusal_reply_is_exact(api_env, directory_source, sample_users) -> None:
    script = [{"tool_calls": [{"name": "run_sql", "input": {"sql": "DELETE FROM biz.orders"}}]}]
    client, _ = _client(directory_source, script)
    with client:
        r = client.post("/agent", json={"message": "Delete every order."}, headers=_bearer(sample_users["sales_na"]))
    assert r.status_code == 200 and r.json()["reply"] == config.get("agent.refusal_write")
    assert [c["decision"] for c in r.json()["tool_calls"]] == ["write_rejected"]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic dTpw"}])
def test_api_agent_without_a_valid_token_is_401(api_env, directory_source, headers) -> None:
    client, fake = _client(directory_source, [COUNT_SQL, "x"])
    with client:
        r = client.post("/agent", json={"message": "How many products?"}, headers=headers)
    assert r.status_code == 401 and fake.requests == []


def test_api_agent_body_user_field_is_ignored(api_env, directory_source, sample_users) -> None:
    script = [{"tool_calls": [{"name": "run_sql", "input": {"sql": "SELECT * FROM biz.compensation"}}]}]
    client, _ = _client(directory_source, script)
    with client:
        r = client.post("/agent", json={"message": "Salaries", "user": sample_users["leadership"],
                                        "user_id": sample_users["leadership"]},
                        headers=_bearer(sample_users["sales_na"]))
    assert r.status_code == 200 and r.json()["reply"] == config.get("agent.refusal_permission")
    assert _row(api_env, r.json()["tool_calls"][0]["call_id"])["user_id"] == sample_users["sales_na"]


def test_api_agent_503_when_audit_unavailable_and_tool_not_run(api_env, directory_source, sample_users,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import sql_exec
    from app import retrieval

    executed: list[str] = []
    monkeypatch.setattr(sql_exec, "run_sql", lambda *a, **kw: executed.append("run_sql") or {})
    monkeypatch.setattr(retrieval, "search_permitted", lambda *a, **kw: executed.append("search") or [])
    client, fake = _client(directory_source, [COUNT_SQL, "x"])
    with client:
        with psycopg.connect(api_env, autocommit=True) as conn:
            conn.execute("ALTER TABLE audit.tool_calls RENAME TO tool_calls_renamed")
            try:
                r = client.post("/agent", json={"message": "How many products?"},
                                headers=_bearer(sample_users["sales_na"]))
            finally:
                conn.execute("ALTER TABLE audit.tool_calls_renamed RENAME TO tool_calls")
    assert r.status_code == 503 and r.json() == {"detail": AGENT_UNAVAILABLE}
    assert executed == []
    assert len(fake.requests) == 1


def test_api_startup_reconciles_stale_started_calls(api_env, directory_source) -> None:
    stale, fresh = _begin(audit.new_run_id()), _begin(audit.new_run_id())
    with psycopg.connect(api_env) as conn:
        conn.execute("UPDATE audit.tool_calls SET started_at = started_at - make_interval(secs => %s)"
                     " WHERE call_id = %s", (float(config.get("agent.abort_after_s")) + 60, uuid.UUID(stale)))
    client, _ = _client(directory_source, [])
    with client:
        pass
    assert _row(api_env, stale)["status"] == "aborted"
    assert _row(api_env, fresh)["status"] == "started"
    audit.finish_call(fresh, status="error", decision="invalid")


def test_api_starts_when_the_audit_table_is_missing(api_env, directory_source) -> None:
    client, _ = _client(directory_source, [])
    with psycopg.connect(api_env, autocommit=True) as conn:
        conn.execute("ALTER TABLE audit.tool_calls RENAME TO tool_calls_renamed")
        try:
            with client:
                assert client.get("/healthz").status_code == 200
        finally:
            conn.execute("ALTER TABLE audit.tool_calls_renamed RENAME TO tool_calls")


def _db_now(url: str):
    with psycopg.connect(url) as conn:
        return conn.execute("SELECT clock_timestamp()").fetchone()[0]


def test_api_agent_login_failure_is_503_and_audited_error(api_env, directory_source, sample_users,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    user = sample_users["sales_na"]
    since = _db_now(api_env)
    monkeypatch.setenv("RAAS_SQL_SECRET", "2" * 64)   # a valid secret, but not the one the roles were seeded with
    client, fake = _client(directory_source, [COUNT_SQL, "never sent"])
    with client:
        r = client.post("/agent", json={"message": "How many products?"}, headers=_bearer(user))
    assert r.status_code == 503 and r.json() == {"detail": AGENT_UNAVAILABLE}
    assert f"u_{user}" not in r.text and "2" * 32 not in r.text
    assert len(fake.requests) == 1
    with psycopg.connect(api_env) as conn:
        rows = conn.execute("SELECT status, decision FROM audit.tool_calls WHERE user_id = %s AND started_at >= %s",
                            (user, since)).fetchall()
    assert rows == [("error", "sql_unavailable")]


@pytest.mark.parametrize("secret", [None, "x" * 31])
def test_api_agent_without_sql_secret_is_503_before_any_tool(api_env, directory_source, sample_users,
                                                             monkeypatch: pytest.MonkeyPatch, secret) -> None:
    from agent import sql_exec

    executed: list[str] = []
    monkeypatch.setattr(sql_exec, "run_sql", lambda *a, **kw: executed.append("run_sql") or {})
    since = _db_now(api_env)
    if secret is None:
        monkeypatch.delenv("RAAS_SQL_SECRET")
    else:
        monkeypatch.setenv("RAAS_SQL_SECRET", secret)
    client, fake = _client(directory_source, [COUNT_SQL, "never sent"])
    with client:   # the app still starts
        assert client.get("/healthz").status_code == 200
        r = client.post("/agent", json={"message": "How many products?"}, headers=_bearer(sample_users["sales_na"]))
    assert r.status_code == 503 and r.json() == {"detail": AGENT_UNAVAILABLE}
    assert executed == [] and fake.requests == []
    with psycopg.connect(api_env) as conn:
        assert conn.execute("SELECT count(*) FROM audit.tool_calls WHERE started_at >= %s", (since,)).fetchone()[0] == 0


def test_api_503_detail_is_neutral() -> None:
    assert "no tool" not in AGENT_UNAVAILABLE and "audit" not in AGENT_UNAVAILABLE


def test_log_line_with_unknown_key_raises_and_writes_nothing(audit_db: str) -> None:
    with pytest.raises(ValueError):
        audit._append({"event": "started", "call_id": "x", "rows": [[1]]})
    assert _lines() == []
