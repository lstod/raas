"""Shared fixtures: a disposable test database next to the dev one, reset between tests."""

from __future__ import annotations

import os

import pytest

from app import db

TEST_DB = os.environ.get("RAAS_TEST_DB", "raas_test")
INDEX_TABLES = ["chunks", "documents", "group_members", "index_cursors", "index_runs", "embedding_cache"]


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
