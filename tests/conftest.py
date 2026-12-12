"""Shared fixtures: a disposable test database next to the dev one, reset between tests, plus a separate
assistant database indexed once per session from a sourcegen tree."""

from __future__ import annotations

import importlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from app import db

TEST_DB = os.environ.get("RAAS_TEST_DB", "raas_test")
APP_TEST_DB = os.environ.get("RAAS_TEST_APP_DB", "raas_test_app")
INDEX_TABLES = ["chunks", "documents", "group_members", "index_cursors", "index_runs", "embedding_cache", "lexeme_df",
                "lexeme_df_total"]
TOKEN_SECRET = "5f" * 32
# The function in app.provider that builds the anthropic.Anthropic client; tests must never reach it.
ANTHROPIC_FACTORY = "_anthropic_client"
APP_SOURCE = {"n_sharepoint": 40, "n_gcs": 20, "seed": 3}


def pytest_configure():
    """Before any session fixture migrates a test database, so every test database is at the hash embedder's
    dimension and no test loads a model; tests that need the configured model clear this locally."""
    os.environ.setdefault("RAAS_EMBEDDING_MODEL", "hash")


@pytest.fixture(scope="session")
def db_url() -> str:
    url = db.create_database(TEST_DB, drop=True)
    db.migrate(url)
    return url


@pytest.fixture
def clean_db(db_url: str) -> str:
    with db.connect(db_url) as conn:
        conn.execute("TRUNCATE " + ", ".join(INDEX_TABLES) + " RESTART IDENTITY CASCADE")
        conn.commit()
    return db_url


@dataclass(frozen=True)
class AppIndex:
    url: str
    source: Path
    info: dict


@pytest.fixture(scope="session")
def app_index(tmp_path_factory) -> AppIndex:
    """Database `raas_test_app` indexed once (hash embedder) from a sourcegen tree; treat both as read-only.

    It is a different database from `clean_db`'s, so indexer tests truncating theirs can't empty it. Tests
    that change data roll back their transaction; tests that change the source use `source_copy`.
    """
    from indexer.run import run
    from tests.sourcegen import make_source

    base = tmp_path_factory.mktemp("app_index")
    source = base / "source"
    info = make_source(source, **APP_SOURCE)
    url = db.create_database(APP_TEST_DB, drop=True)
    db.migrate(url)
    run(source, url, embedder="hash", runs_dir=base / "runs")
    return AppIndex(url=url, source=source, info=info)


@pytest.fixture
def source_copy(app_index: AppIndex, tmp_path: Path) -> Path:
    """A private copy of the `app_index` source tree (same paths, so the index still locates its files)."""
    dst = tmp_path / "source"
    shutil.copytree(app_index.source, dst, copy_function=shutil.copy2)
    return dst


@pytest.fixture
def token_secret(monkeypatch) -> str:
    monkeypatch.setenv("RAAS_TOKEN_SECRET", TOKEN_SECRET)
    return TOKEN_SECRET


@pytest.fixture
def hash_query_embedder(monkeypatch):
    """Query embeddings from the hash embedder, matching `app_index`."""
    from app import embed

    monkeypatch.setenv("RAAS_EMBEDDING_MODEL", "hash")
    embed.get_embedder.cache_clear()
    yield embed.get_embedder("hash")
    embed.get_embedder.cache_clear()


@pytest.fixture(autouse=True)
def _no_anthropic_network(monkeypatch):
    """Make app.provider's Anthropic client factory raise, so no test can reach the API."""
    try:
        provider = importlib.import_module("app.provider")
    except ModuleNotFoundError as exc:
        if exc.name != "app.provider":
            raise
        yield
        return

    def _refuse(*args, **kwargs):
        raise RuntimeError("tests must not construct a real Anthropic client")

    if not callable(getattr(provider, ANTHROPIC_FACTORY, None)):
        pytest.fail(f"app.provider.{ANTHROPIC_FACTORY} is gone; update the no-network fixture in tests/conftest.py")
    monkeypatch.setattr(provider, ANTHROPIC_FACTORY, _refuse)
    yield
