"""Agent fixtures: the `raas_agent_test` database, a seed-7 directory in a temp source dir, the SQL secret."""

from __future__ import annotations

import json
import os
import secrets

import pytest

from app import config, db  # noqa: F401  (config loads .env first, so a local secret always wins)
from corpus import directory as dirmod

AGENT_TEST_DB = os.environ.get("RAAS_AGENT_TEST_DB", "raas_agent_test")

if not os.environ.get("RAAS_SQL_SECRET"):
    # CI has no .env; a per-session secret keeps the role tests self-contained. Never printed.
    os.environ["RAAS_SQL_SECRET"] = secrets.token_hex(32)


def pytest_configure():
    """As in tests/conftest.py: the agent test database migrates at the hash embedder's dimension."""
    os.environ.setdefault("RAAS_EMBEDDING_MODEL", "hash")


@pytest.fixture(scope="session")
def directory_data() -> dict:
    return dirmod.build_directory(7)


@pytest.fixture(scope="session")
def directory_source(tmp_path_factory: pytest.TempPathFactory, directory_data: dict):
    """A temp source dir holding the seed-7 `directory.json`, exported as RAAS_SOURCE_DIR."""
    src = tmp_path_factory.mktemp("agent-src") / "source"
    src.mkdir()
    (src / "directory.json").write_text(json.dumps(directory_data, indent=1))
    mp = pytest.MonkeyPatch()
    mp.setenv("RAAS_SOURCE_DIR", str(src))
    yield src
    mp.undo()


@pytest.fixture(scope="session")
def agent_db_url() -> str:
    url = db.create_database(AGENT_TEST_DB, drop=True)
    db.migrate(url)
    return url


@pytest.fixture(scope="session")
def biz_db(agent_db_url: str, directory_source, directory_data: dict) -> str:
    """`raas_agent_test` with the seed-7 `biz` schema, roles, grants and RLS, seeded once per session."""
    from biz import seed

    seed.seed(agent_db_url, seed=7, scale=1, directory=directory_data)
    with db.connect(agent_db_url, vector=False, autocommit=True) as conn:
        for table in seed.TABLE_ORDER:
            conn.execute(f"ANALYZE biz.{table}")
        unanalysed = conn.execute(
            "SELECT relname FROM pg_stat_user_tables WHERE schemaname = 'biz' AND last_analyze IS NULL").fetchall()
    assert unanalysed == [], unanalysed
    return agent_db_url


def table_checksums(url: str) -> dict[str, str]:
    from biz import seed

    return seed.table_checksums(url)


def pick_user(directory: dict, include: set[str], exclude: set[str] = frozenset()) -> str:
    """The lowest user id whose effective groups contain every `include` group and none of `exclude`."""
    par = dirmod.parents(directory)
    for u in sorted(directory["users"], key=lambda u: u["id"]):
        groups = dirmod.principals(directory, u["id"], par)
        if include <= groups and not (exclude & groups):
            return u["id"]
    raise LookupError(f"no user with {include} and without {exclude}")


@pytest.fixture(scope="session")
def sample_users(directory_data: dict) -> dict[str, str]:
    full = {"grp-finance", "grp-leadership"}
    return {
        "sales_na": pick_user(directory_data, {"grp-sales-na"}, full | {"grp-operations", "grp-hr-comp"}),
        "sales_emea": pick_user(directory_data, {"grp-sales-emea"}, full | {"grp-operations", "grp-hr-comp"}),
        "finance": pick_user(directory_data, {"grp-finance"}, {"grp-leadership", "grp-sales", "grp-operations", "grp-hr-comp"}),
        "operations": pick_user(directory_data, {"grp-operations"}, full | {"grp-sales"}),
        "hr_comp": pick_user(directory_data, {"grp-hr-comp"}, full | {"grp-sales"}),
        "leadership": pick_user(directory_data, {"grp-leadership"}),
        "engineering": pick_user(directory_data, {"grp-engineering"}, full | {"grp-sales", "grp-operations"}),
    }
