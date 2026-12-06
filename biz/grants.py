"""The `biz` grant map (spec §4): the single source for the database grants and the guard's pre-check."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app import config
from corpus import directory as dirmod

SCHEMA = "biz"

GRANTS: dict[str, tuple[str, ...]] = {
    "products": ("grp-all-staff",),
    "customers": ("grp-sales", "grp-finance", "grp-leadership"),
    "orders": ("grp-sales", "grp-finance", "grp-leadership"),
    "order_lines": ("grp-sales", "grp-finance", "grp-leadership"),
    "invoices": ("grp-finance", "grp-leadership"),
    "shipments": ("grp-operations", "grp-sales", "grp-leadership"),
    "sales_targets": ("grp-sales", "grp-finance", "grp-leadership"),
    "compensation": ("grp-hr-comp", "grp-leadership"),
}
TABLES: tuple[str, ...] = tuple(GRANTS)

RLS_TABLES: tuple[str, ...] = ("customers", "orders", "order_lines", "invoices", "shipments")
FULL_ACCESS_GROUPS: tuple[str, ...] = ("grp-finance", "grp-leadership")
TABLE_FULL_ACCESS_GROUPS: dict[str, tuple[str, ...]] = {"shipments": ("grp-operations",)}
SALES_REGION_GROUPS: dict[str, str] = {"NA": "grp-sales-na", "EMEA": "grp-sales-emea", "APAC": "grp-sales-apac"}


def source_dir() -> Path:
    env = os.environ.get("RAAS_SOURCE_DIR")
    if env:
        return Path(env)
    configured = config.get("source.dir")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else config.ROOT / path
    return config.ROOT / "source"


def directory_path() -> Path:
    return source_dir() / "directory.json"


_cache: dict[str, tuple[int, dict, dict[str, set[str]]]] = {}


def load_directory(path: Path | None = None) -> tuple[dict, dict[str, set[str]]]:
    """The directory and its parent index, cached by path and mtime."""
    path = Path(path or directory_path())
    key = str(path.resolve())
    mtime = path.stat().st_mtime_ns
    hit = _cache.get(key)
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    data = json.loads(path.read_text())
    par = dirmod.parents(data)
    _cache[key] = (mtime, data, par)
    return data, par


def effective_groups(user_id: str, path: Path | None = None) -> set[str]:
    """Every group the user belongs to, directly or through nesting (empty for an unknown user)."""
    data, par = load_directory(path)
    return {p for p in dirmod.principals(data, user_id, par) if p != user_id}


def tables_for_groups(groups: set[str]) -> set[str]:
    return {t for t, granted in GRANTS.items() if groups & set(granted)}


def allowed_tables(user_id: str, path: Path | None = None) -> set[str]:
    return tables_for_groups(effective_groups(user_id, path))


def role_name(principal: str) -> str:
    """`grp-finance-ap` -> `g_grp_finance_ap`; `u012` -> `u_u012`."""
    prefix = "g_" if principal.startswith("grp-") else "u_"
    return prefix + principal.replace("-", "_")
