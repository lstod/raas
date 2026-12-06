"""HTTP API: `POST /ask` and `POST /agent` (Bearer token) and `GET /healthz`.

    uvicorn app.main:app --port 8020

The user id comes only from the verified token; the request body carries the question (or message) and
nothing else that is read. The app refuses to start without a RAAS_TOKEN_SECRET of at least 32 bytes. There is
no endpoint that issues tokens (`python -m app.auth issue <user>` mints them). At start the app marks agent
tool calls left `started` for longer than `agent.abort_after_s` as `aborted`. `/agent` answers 503 with a
generic detail when RAAS_SQL_SECRET is unavailable (checked before the run, so no tool runs; the app still
starts and `/ask` stays up), when a tool call can't be audited, or when the user's database login fails.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from agent.loop import run_agent
from agent.sql_exec import SqlLoginUnavailable
from app import audit, auth, config
from app.answer import answer
from biz import roles

AGENT_UNAVAILABLE = "the agent is temporarily unavailable; try again later"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: str = Field(min_length=1, max_length=4000)


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    title: str
    quote: str


class AskResponse(BaseModel):
    run_id: str
    answer: str
    citations: list[Citation]
    config_hash: str


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str = Field(min_length=1, max_length=4000)


class AgentToolCall(BaseModel):
    call_id: str
    tool: str
    decision: str


class AgentResponse(BaseModel):
    run_id: str
    reply: str
    tool_calls: list[AgentToolCall]
    config_hash: str


def _unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="invalid or missing token", headers={"WWW-Authenticate": "Bearer"})


def _reconcile_aborted() -> None:
    try:
        aborted = audit.reconcile_aborted(float(config.get("agent.abort_after_s", 300)))
    except audit.AuditUnavailable:
        # /ask doesn't need the audit log; /agent still fails closed (503) on its first tool call
        print("raas: audit log unavailable at start; stale agent tool calls not reconciled", file=sys.stderr)
        return
    if aborted:
        print(f"raas: marked {len(aborted)} stale agent tool call(s) aborted", file=sys.stderr)


def create_app(*, model=None, source_dir: str | Path | None = None, agent_model=None) -> FastAPI:
    """`model` is passed to `answer()` (None = `models.answer.id`; tests pass a FakeModel); `agent_model`
    likewise to `run_agent()` (None = `models.agent.id`)."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        auth.require_secret()
        _reconcile_aborted()
        yield

    api = FastAPI(title="raas", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def current_user(authorization: str | None = Header(default=None)) -> str:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise _unauthorized()
        try:
            return auth.verify(token.strip(), source_dir=source_dir)
        except (auth.AuthError, auth.SecretMissing):
            raise _unauthorized() from None

    @api.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, user_id: str = Depends(current_user)) -> AskResponse:
        res = answer(user_id, body.question, model=model, source_dir=source_dir)
        return AskResponse(run_id=res.run_id, answer=res.answer, citations=res.citations, config_hash=res.config_hash)

    @api.post("/agent", response_model=AgentResponse)
    def agent_route(body: AgentRequest, user_id: str = Depends(current_user)) -> AgentResponse:
        try:
            roles.sql_secret()
            res = run_agent(user_id, body.message, model=agent_model, source_dir=source_dir)
        except (audit.AuditUnavailable, SqlLoginUnavailable, roles.SecretMissing):
            raise HTTPException(status_code=503, detail=AGENT_UNAVAILABLE) from None
        return AgentResponse(run_id=res.run_id, reply=res.reply, tool_calls=res.tool_calls,
                             config_hash=res.config_hash)

    @api.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    return api


app = create_app()
