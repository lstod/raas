"""HMAC-signed bearer tokens. A request's user id comes only from a token verified here.

    python -m app.auth issue <user> [--ttl S]

Tokens are `<base64url(JSON {sub, exp})>.<base64url(HMAC-SHA256(secret, first part))>`, keyed by env
`RAAS_TOKEN_SECRET` (at least 32 bytes; generate with `openssl rand -hex 32`). There is no HTTP endpoint that
issues tokens.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import hmac
import json
import os
import sys
import time
from pathlib import Path

from app import config

MIN_SECRET_BYTES = 32


class AuthError(Exception):
    """The token is missing, malformed, badly signed, expired or names an unknown user."""


class SecretMissing(RuntimeError):
    """RAAS_TOKEN_SECRET is unset or shorter than 32 bytes."""


def require_secret() -> bytes:
    secret = os.environ.get("RAAS_TOKEN_SECRET", "").encode()
    if len(secret) < MIN_SECRET_BYTES:
        raise SecretMissing(f"RAAS_TOKEN_SECRET must be set to at least {MIN_SECRET_BYTES} bytes (openssl rand -hex 32)")
    return secret


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: bytes, body: str) -> str:
    return _b64(hmac.new(secret, body.encode(), hashlib.sha256).digest())


def issue(user_id: str, ttl_s: int = 3600) -> str:
    secret = require_secret()
    body = _b64(json.dumps({"sub": user_id, "exp": int(time.time()) + int(ttl_s)}, separators=(",", ":")).encode())
    return f"{body}.{_sign(secret, body)}"


def _known_users(source_dir: str | Path | None) -> set[str]:
    path = config.source_dir(source_dir) / "directory.json"
    try:
        return {u["id"] for u in json.loads(path.read_text(encoding="utf-8"))["users"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AuthError("user directory unavailable") from exc


def verify(token: str, *, source_dir: str | Path | None = None) -> str:
    """The token's user id; raises AuthError on a bad signature, expiry, malformed token or unknown user."""
    secret = require_secret()
    if not isinstance(token, str) or token.count(".") != 1:
        raise AuthError("malformed token")
    body, sig = token.split(".")
    if not hmac.compare_digest(_sign(secret, body).encode(), sig.encode()):
        raise AuthError("bad signature")
    try:
        claims = json.loads(_unb64(body))
        user_id, exp = claims["sub"], claims["exp"]
    except (binascii.Error, ValueError, KeyError, TypeError) as exc:
        raise AuthError("malformed token") from exc
    if not isinstance(user_id, str) or not user_id or not isinstance(exp, int) or isinstance(exp, bool):
        raise AuthError("malformed token")
    if exp <= time.time():
        raise AuthError("token expired")
    if user_id not in _known_users(source_dir):
        raise AuthError("unknown user")
    return user_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.auth", description="Mint a bearer token for a user.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("issue")
    p.add_argument("user")
    p.add_argument("--ttl", type=int, default=3600, help="lifetime in seconds")
    args = ap.parse_args(argv)
    try:
        print(issue(args.user, args.ttl))
    except SecretMissing as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
