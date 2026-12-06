"""Effective principals through nested groups: AC-2."""

import pytest

from app import db
from app.principals import effective_principals


@pytest.fixture
def conn(app_index):
    with db.connect(app_index.url) as c:
        yield c
        c.rollback()


def test_three_level_nesting(conn):
    assert effective_principals(conn, "u003") == ["grp-all-staff", "grp-finance", "grp-finance-ap", "u003"]


def test_direct_members_and_multiple_paths(conn):
    assert effective_principals(conn, "u001") == ["grp-all-staff", "grp-finance", "grp-proj-atlas", "u001"]
    assert effective_principals(conn, "u012") == ["grp-all-staff", "u012"]


def test_user_without_groups_returns_only_itself(conn):
    assert effective_principals(conn, "u010") == ["u010"]


def test_unknown_user_returns_only_itself(conn):
    assert effective_principals(conn, "u999") == ["u999"]


def test_four_level_chain(conn):
    conn.cursor().executemany(
        "INSERT INTO group_members (group_id, member_id) VALUES (%s, %s)",
        [("grp-l2", "grp-l1"), ("grp-l3", "grp-l2"), ("grp-l4", "grp-l3"), ("grp-l1", "u777")],
    )
    assert effective_principals(conn, "u777") == ["grp-l1", "grp-l2", "grp-l3", "grp-l4", "u777"]


def test_membership_cycle_terminates(conn):
    conn.cursor().executemany(
        "INSERT INTO group_members (group_id, member_id) VALUES (%s, %s)",
        [("grp-cyc-a", "grp-cyc-b"), ("grp-cyc-b", "grp-cyc-a"), ("grp-cyc-a", "u778"), ("grp-all-staff", "grp-cyc-b")],
    )
    conn.execute("SET LOCAL statement_timeout = '5s'")
    assert effective_principals(conn, "u778") == ["grp-all-staff", "grp-cyc-a", "grp-cyc-b", "u778"]


def test_cycle_through_the_user_terminates(conn):
    conn.cursor().executemany(
        "INSERT INTO group_members (group_id, member_id) VALUES (%s, %s)",
        [("grp-self", "u779"), ("u779", "grp-self")],
    )
    conn.execute("SET LOCAL statement_timeout = '5s'")
    assert effective_principals(conn, "u779") == ["grp-self", "u779"]
