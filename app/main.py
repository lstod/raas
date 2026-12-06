"""HTTP API: `POST /ask` (Bearer token) and `GET /healthz`.

    uvicorn app.main:app --port 8020

The user id comes only from the verified token; the request body carries the question and nothing else that
is read. The app refuses to start without a RAAS_TOKEN_SECRET of at least 32 bytes. There is no endpoint that
issues tokens (`python -m app.auth issue <user>` mints them).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app import auth
from app.answer import answer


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


def _unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="invalid or missing token", headers={"WWW-Authenticate": "Bearer"})


def create_app(*, model=None, source_dir: str | Path | None = None) -> FastAPI:
    """`model` is passed to `answer()` (None = `models.answer.id`; tests pass a FakeModel)."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        auth.require_secret()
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

    @api.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    return api


app = create_app()
