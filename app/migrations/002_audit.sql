CREATE SCHEMA IF NOT EXISTS audit;

-- One row per agent tool call: inserted as 'started' (and committed) before the tool runs, then moved to
-- exactly one final status. Holds SQL text, decisions, counts and doc ids; never document text or rows.
CREATE TABLE audit.tool_calls (
    call_id     uuid PRIMARY KEY,
    run_id      uuid NOT NULL,
    user_id     text NOT NULL,
    tool        text NOT NULL,
    args        jsonb NOT NULL,
    status      text NOT NULL CHECK (status IN ('started', 'completed', 'rejected', 'error', 'aborted')),
    decision    text,
    row_count   integer,
    doc_ids     text[],
    latency_ms  double precision,
    config_hash text NOT NULL,
    started_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    CHECK ((status = 'started') = (finished_at IS NULL))
);
CREATE INDEX tool_calls_status_started ON audit.tool_calls (status, started_at);
CREATE INDEX tool_calls_run ON audit.tool_calls (run_id);
