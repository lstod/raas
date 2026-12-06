"""Per-user LOGIN roles and per-group NOLOGIN roles for the `biz` schema (spec §4 Roles).

Roles are cluster-wide: `sync_roles` creates or alters every `u_*`/`g_*` role idempotently and syncs
memberships to the directory. `apply_database` runs the per-database steps (PUBLIC revokes, schema and table
grants from `biz/grants.py`) on `current_database()`. Row-level security lives in `biz/schema.sql`.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from urllib.parse import quote, urlsplit, urlunsplit

import psycopg
from psycopg import sql

from biz import grants

MIN_SECRET_BYTES = 32
STATEMENT_TIMEOUT_MS = 3000
ROLE_PATTERN = r"^(u|g)_"
NON_SELECT_PRIVILEGES = "INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER, MAINTAIN"


class SecretMissing(RuntimeError):
    pass


def sql_secret() -> bytes:
    """`RAAS_SQL_SECRET`, refusing when it is unset or shorter than 32 bytes."""
    value = os.environ.get("RAAS_SQL_SECRET", "")
    raw = value.encode()
    if len(raw) < MIN_SECRET_BYTES:
        raise SecretMissing("RAAS_SQL_SECRET is unset or shorter than 32 bytes")
    return raw


def password(user_id: str) -> str:
    return hmac.new(sql_secret(), user_id.encode(), hashlib.sha256).hexdigest()[:32]


def login_url(user_id: str, base_url: str) -> str:
    """`base_url` with the credentials replaced by `u_<user_id>` and its derived password."""
    parts = urlsplit(base_url)
    host = parts.hostname or "localhost"
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{quote(grants.role_name(user_id), safe='')}:{quote(password(user_id), safe='')}@{host}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def desired_memberships(directory: dict) -> set[tuple[str, str]]:
    """(granted role, member role): `GRANT g_P TO g_C` when group C is in P; users to their direct groups."""
    out: set[tuple[str, str]] = set()
    group_ids = {g["id"] for g in directory["groups"]}
    user_ids = {u["id"] for u in directory["users"]}
    for g in directory["groups"]:
        for member in g["members"]:
            if member in group_ids or member in user_ids:
                out.add((grants.role_name(g["id"]), grants.role_name(member)))
    return out


def _existing_roles(conn: psycopg.Connection) -> dict[str, bool]:
    rows = conn.execute("SELECT rolname, rolcanlogin FROM pg_roles WHERE rolname ~ %s", (ROLE_PATTERN,)).fetchall()
    return dict(rows)


def sync_roles(conn: psycopg.Connection, directory: dict) -> dict:
    """Create or alter every role and sync memberships (cluster-wide). Caller commits."""
    sql_secret()
    existing = _existing_roles(conn)
    group_roles = sorted(grants.role_name(g["id"]) for g in directory["groups"])
    user_ids = sorted(u["id"] for u in directory["users"])
    created = 0

    for role in group_roles:
        if role not in existing:
            conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(sql.Identifier(role)))
            created += 1
        conn.execute(sql.SQL(
            "ALTER ROLE {} NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS INHERIT"
        ).format(sql.Identifier(role)))

    for uid in user_ids:
        role = grants.role_name(uid)
        ident = sql.Identifier(role)
        if role not in existing:
            conn.execute(sql.SQL("CREATE ROLE {} LOGIN").format(ident))
            created += 1
        conn.execute(sql.SQL(
            "ALTER ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS INHERIT "
            "CONNECTION LIMIT -1 PASSWORD {}"
        ).format(ident, sql.Literal(password(uid))))
        conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(ident))
        conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = {}").format(ident, sql.Literal(STATEMENT_TIMEOUT_MS)))
        conn.execute(sql.SQL("ALTER ROLE {} SET search_path = biz").format(ident))

    wanted_users = {grants.role_name(u) for u in user_ids}
    stale = sorted(r for r, can_login in existing.items() if r.startswith("u_") and r not in wanted_users and can_login)
    for role in stale:
        conn.execute(sql.SQL("ALTER ROLE {} NOLOGIN").format(sql.Identifier(role)))

    desired = desired_memberships(directory)
    current = conn.execute(
        """
        SELECT r.rolname, m.rolname, am.admin_option, am.inherit_option, am.set_option
        FROM pg_auth_members am
        JOIN pg_roles r ON r.oid = am.roleid
        JOIN pg_roles m ON m.oid = am.member
        WHERE m.rolname ~ %s
        """,
        (ROLE_PATTERN,),
    ).fetchall()
    revoked = granted = 0
    have: set[tuple[str, str]] = set()
    for role, member, admin_opt, inherit_opt, set_opt in current:
        pair = (role, member)
        if pair in desired and not admin_opt and inherit_opt and not set_opt:
            have.add(pair)
            continue
        conn.execute(sql.SQL("REVOKE {} FROM {} CASCADE").format(sql.Identifier(role), sql.Identifier(member)))
        revoked += 1
    for role, member in sorted(desired - have):
        conn.execute(sql.SQL("GRANT {} TO {} WITH INHERIT TRUE, SET FALSE").format(
            sql.Identifier(role), sql.Identifier(member)))
        granted += 1
    return {"roles_created": created, "users": len(user_ids), "groups": len(group_roles),
            "stale_users_disabled": len(stale), "memberships_granted": granted, "memberships_revoked": revoked}


def apply_database(conn: psycopg.Connection, directory: dict) -> None:
    """Per-database steps on current_database(): PUBLIC revokes, schema usage, table grants. Caller commits."""
    dbname = conn.execute("SELECT current_database()").fetchone()[0]
    conn.execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")
    conn.execute(sql.SQL("REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC").format(sql.Identifier(dbname)))
    conn.execute("REVOKE EXECUTE ON FUNCTION pg_catalog.set_config(text, text, boolean) FROM PUBLIC")
    conn.execute("REVOKE ALL ON SCHEMA biz FROM PUBLIC")
    conn.execute("REVOKE ALL ON ALL TABLES IN SCHEMA biz FROM PUBLIC")

    users = sorted(grants.role_name(u["id"]) for u in directory["users"])
    schema_grantees = {
        r for (r,) in conn.execute(
            "SELECT DISTINCT a.grantee::regrole::text FROM pg_namespace n, aclexplode(n.nspacl) a "
            "WHERE n.nspname = 'biz' AND a.grantee <> 0 AND a.grantee::regrole::text ~ %s",
            (ROLE_PATTERN,),
        )
    }
    for role in sorted(schema_grantees - set(users)):
        conn.execute(sql.SQL("REVOKE ALL ON SCHEMA biz FROM {}").format(sql.Identifier(role)))
    for role in users:
        conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA biz FROM {}").format(sql.Identifier(role)))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA biz TO {}").format(sql.Identifier(role)))

    group_ids = {g["id"] for g in directory["groups"]}
    for table, groups in grants.GRANTS.items():
        target = sql.Identifier("biz", table)
        wanted = [grants.role_name(g) for g in groups if g in group_ids]
        grantees = {
            r for (r,) in conn.execute(
                "SELECT DISTINCT a.grantee::regrole::text FROM pg_class c, aclexplode(c.relacl) a "
                "WHERE c.oid = %s::regclass AND a.grantee <> 0 AND a.grantee::regrole::text ~ %s",
                (f"biz.{table}", ROLE_PATTERN),
            )
        }
        for role in sorted(grantees - set(wanted)):
            conn.execute(sql.SQL("REVOKE ALL ON {} FROM {}").format(target, sql.Identifier(role)))
        for role in wanted:
            conn.execute(sql.SQL("REVOKE " + NON_SELECT_PRIVILEGES + " ON {} FROM {}").format(
                target, sql.Identifier(role)))
            conn.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(target, sql.Identifier(role)))
