"""Auth tokens and the HTTP API: AC-1."""

import json
import os
import subprocess
import sys
import time

import pytest

from app import auth, config
from scripts.mutate_corpus import save_directory
from tests.sourcegen import DIRECTORY


@pytest.fixture
def directory_dir(tmp_path):
    save_directory(tmp_path, json.loads(json.dumps(DIRECTORY)))
    return tmp_path


# --- tokens (T2) -------------------------------------------------------------------------------------
def test_auth_token_round_trip(token_secret, directory_dir):
    token = auth.issue("u003")
    assert auth.verify(token, source_dir=directory_dir) == "u003"


def test_auth_token_reads_source_dir_from_env(token_secret, directory_dir, monkeypatch):
    monkeypatch.setenv("RAAS_SOURCE_DIR", str(directory_dir))
    assert auth.verify(auth.issue("u001")) == "u001"


def test_auth_token_tampered_body_rejected(token_secret, directory_dir):
    body, sig = auth.issue("u003").split(".")
    forged = auth._b64(json.dumps({"sub": "u001", "exp": int(time.time()) + 3600}).encode())
    with pytest.raises(auth.AuthError, match="signature"):
        auth.verify(f"{forged}.{sig}", source_dir=directory_dir)


def test_auth_token_tampered_signature_rejected(token_secret, directory_dir):
    body, sig = auth.issue("u003").split(".")
    flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
    with pytest.raises(auth.AuthError, match="signature"):
        auth.verify(f"{body}.{flipped}", source_dir=directory_dir)


def test_auth_token_other_secret_rejected(token_secret, directory_dir, monkeypatch):
    token = auth.issue("u003")
    monkeypatch.setenv("RAAS_TOKEN_SECRET", "a" * 64)
    with pytest.raises(auth.AuthError, match="signature"):
        auth.verify(token, source_dir=directory_dir)


def test_auth_token_expired_rejected(token_secret, directory_dir):
    token = auth.issue("u003", ttl_s=-1)
    with pytest.raises(auth.AuthError, match="expired"):
        auth.verify(token, source_dir=directory_dir)


@pytest.mark.parametrize("token", ["", "abc", "a.b.c", ".", "a.", None, 12])
def test_auth_token_malformed_rejected(token_secret, directory_dir, token):
    with pytest.raises(auth.AuthError):
        auth.verify(token, source_dir=directory_dir)


@pytest.mark.parametrize(
    "claims",
    [b"not json", b"[]", b'{"sub": "u003"}', b'{"exp": 9999999999}', b'{"sub": 3, "exp": 9999999999}',
     b'{"sub": "u003", "exp": "9999999999"}', b'{"sub": "u003", "exp": true}', b'{"sub": "", "exp": 9999999999}'],
)
def test_auth_token_signed_but_malformed_claims_rejected(token_secret, directory_dir, claims):
    body = auth._b64(claims)
    token = f"{body}.{auth._sign(token_secret.encode(), body)}"
    with pytest.raises(auth.AuthError, match="malformed"):
        auth.verify(token, source_dir=directory_dir)


def test_auth_token_unknown_user_rejected(token_secret, directory_dir):
    with pytest.raises(auth.AuthError, match="unknown user"):
        auth.verify(auth.issue("u999"), source_dir=directory_dir)


def test_auth_token_missing_directory_fails_closed(token_secret, tmp_path):
    with pytest.raises(auth.AuthError):
        auth.verify(auth.issue("u003"), source_dir=tmp_path / "nowhere")


@pytest.mark.parametrize("secret", [None, "", "x" * 31])
def test_auth_token_requires_32_byte_secret(monkeypatch, directory_dir, secret):
    if secret is None:
        monkeypatch.delenv("RAAS_TOKEN_SECRET", raising=False)
    else:
        monkeypatch.setenv("RAAS_TOKEN_SECRET", secret)
    with pytest.raises(auth.SecretMissing):
        auth.require_secret()
    with pytest.raises(auth.SecretMissing):
        auth.issue("u003")
    with pytest.raises(auth.SecretMissing):
        auth.verify("e30.e30", source_dir=directory_dir)


def test_auth_token_32_byte_secret_accepted(monkeypatch, directory_dir):
    monkeypatch.setenv("RAAS_TOKEN_SECRET", "x" * 32)
    assert auth.verify(auth.issue("u005"), source_dir=directory_dir) == "u005"


def test_auth_token_cli_prints_only_a_verifiable_token(token_secret, directory_dir):
    env = {**os.environ, "RAAS_TOKEN_SECRET": token_secret, "PYTHONPATH": str(config.ROOT)}
    out = subprocess.run(
        [sys.executable, "-m", "app.auth", "issue", "u004", "--ttl", "120"],
        cwd=config.ROOT, env=env, capture_output=True, text=True, check=True,
    ).stdout
    assert out.count("\n") == 1 and " " not in out.strip()
    assert auth.verify(out.strip(), source_dir=directory_dir) == "u004"


def test_auth_token_cli_refuses_without_secret(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "RAAS_TOKEN_SECRET"}
    env.update({"RAAS_TOKEN_SECRET": "short", "PYTHONPATH": str(config.ROOT)})
    proc = subprocess.run(
        [sys.executable, "-m", "app.auth", "issue", "u004"], cwd=config.ROOT, env=env, capture_output=True, text=True,
    )
    assert proc.returncode != 0 and proc.stdout == ""


def test_auth_token_env_example_secret_is_blank():
    lines = (config.ROOT / ".env.example").read_text().splitlines()
    values = [line.split("=", 1)[1] for line in lines if line.startswith("RAAS_TOKEN_SECRET=")]
    assert values == [""]


# --- HTTP API (T7) -------------------------------------------------------------------------------------
@pytest.fixture
def api(app_index, hash_query_embedder, token_secret, monkeypatch, tmp_path):
    """An in-process app over the sourcegen index with an echo FakeModel; yields (client, fake, log path)."""
    from fastapi.testclient import TestClient

    from app import answer as answer_mod
    from app.main import create_app
    from app.provider import FakeModel

    log = tmp_path / "answers.jsonl"
    monkeypatch.setattr(answer_mod, "LOG_PATH", log)
    monkeypatch.setenv("DATABASE_URL", app_index.url)
    fake = FakeModel()
    with TestClient(create_app(model=fake, source_dir=app_index.source)) as client:
        yield client, fake, log


def _bearer(user: str, **kw) -> dict:
    return {"Authorization": f"Bearer {auth.issue(user, **kw)}"}


def _log_rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_auth_valid_token_returns_answer_shape(api):
    client, fake, _ = api
    r = client.post("/ask", json={"question": "depot safety policy"}, headers=_bearer("u012"))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"run_id", "answer", "citations", "config_hash"}
    assert body["config_hash"] == config.config_hash()
    assert body["citations"] and all(set(c) == {"doc_id", "chunk_id", "title", "quote"} for c in body["citations"])
    assert len(fake.requests) == 1


@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": ""},
    {"Authorization": "Bearer"},
    {"Authorization": "Bearer "},
    {"Authorization": "Basic dTAwMTpwYXNz"},
    {"Authorization": "Bearer not-a-token"},
    {"Authorization": "Bearer a.b.c"},
])
def test_auth_missing_or_malformed_token_is_401(api, headers):
    client, fake, log = api
    r = client.post("/ask", json={"question": "depot safety policy"}, headers=headers)
    assert r.status_code == 401
    assert r.headers.get("www-authenticate") == "Bearer"
    assert fake.requests == [] and _log_rows(log) == []


def test_auth_bad_signature_expired_and_unknown_user_are_401(api, monkeypatch):
    client, fake, _ = api
    body, sig = auth.issue("u012").split(".")
    forged = ("A" if sig[0] != "A" else "B") + sig[1:]
    cases = [
        {"Authorization": f"Bearer {body}.{forged}"},
        _bearer("u012", ttl_s=-5),
        _bearer("u999"),
    ]
    monkeypatch.setenv("RAAS_TOKEN_SECRET", "b" * 64)
    cases.append(_bearer("u012"))                       # signed with another secret
    monkeypatch.setenv("RAAS_TOKEN_SECRET", "5f" * 32)
    for headers in cases:
        assert client.post("/ask", json={"question": "depot safety policy"}, headers=headers).status_code == 401
    assert fake.requests == []


def test_auth_checked_before_the_body(api):
    client, _, _ = api
    assert client.post("/ask", json={"nope": 1}).status_code == 401
    assert client.post("/ask", json={"nope": 1}, headers=_bearer("u012")).status_code == 422
    assert client.post("/ask", json={"question": ""}, headers=_bearer("u012")).status_code == 422


def test_auth_body_user_field_is_ignored(api):
    client, fake, log = api
    no_answer = config.get("answer.no_answer")
    denied = client.post("/ask", json={"question": "depot safety policy", "user": "u012", "user_id": "u012"},
                         headers=_bearer("u010"))
    assert denied.status_code == 200
    assert (denied.json()["answer"], denied.json()["citations"]) == (no_answer, [])
    assert fake.requests == []
    allowed = client.post("/ask", json={"question": "depot safety policy", "user": "u010"}, headers=_bearer("u012"))
    assert allowed.status_code == 200 and allowed.json()["citations"]
    assert [r["user_id"] for r in _log_rows(log)] == ["u010", "u012"]


def test_auth_cli_minted_token_accepted_by_the_api(api, token_secret):
    client, _, log = api
    env = {**os.environ, "RAAS_TOKEN_SECRET": token_secret, "PYTHONPATH": str(config.ROOT)}
    token = subprocess.run(
        [sys.executable, "-m", "app.auth", "issue", "u001"],
        cwd=config.ROOT, env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    r = client.post("/ask", json={"question": "depot safety policy"}, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert _log_rows(log)[-1]["user_id"] == "u001"


def test_auth_healthz_needs_no_token(api):
    client, _, _ = api
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


@pytest.mark.parametrize("secret", [None, "", "x" * 31])
def test_auth_app_refuses_to_start_without_a_32_byte_secret(monkeypatch, secret):
    from fastapi.testclient import TestClient

    from app.main import create_app

    if secret is None:
        monkeypatch.delenv("RAAS_TOKEN_SECRET", raising=False)
    else:
        monkeypatch.setenv("RAAS_TOKEN_SECRET", secret)
    with pytest.raises(auth.SecretMissing):
        with TestClient(create_app()):
            pass


def test_auth_routes_are_exactly_ask_agent_and_healthz():
    from app.main import app, create_app

    for api_app in (app, create_app()):
        routes = {(r.path, tuple(sorted(r.methods))) for r in api_app.routes}
        assert routes == {("/ask", ("POST",)), ("/agent", ("POST",)), ("/healthz", ("GET",))}
        assert api_app.openapi_url is None and api_app.docs_url is None and api_app.redoc_url is None
