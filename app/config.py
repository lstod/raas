"""Deployment config, the config hash, and small run-provenance helpers."""

from __future__ import annotations

import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DEPLOYMENT = CONFIG_DIR / "deployment.yaml"


def _load_env_file() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file()


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    return yaml.safe_load(DEPLOYMENT.read_text())


def get(path: str, default: Any = None) -> Any:
    node: Any = load()
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _prompt_files(node: Any) -> list[Path]:
    found: list[Path] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "prompt" and isinstance(value, str):
                found.append(CONFIG_DIR / value)
            else:
                found.extend(_prompt_files(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_prompt_files(value))
    return found


def config_hash() -> str:
    h = hashlib.sha256(DEPLOYMENT.read_bytes())
    for path in sorted(set(_prompt_files(load()))):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_dirty(ignore: tuple[str, ...] = ("docs/evidence",)) -> bool | None:
    """True when the work tree differs from HEAD (tracked changes or untracked files), None if git is unavailable.

    `ignore` excludes paths from the check; by default evidence output, so one evidence script's freshly
    written JSON does not mark the next script's run as dirty.
    """
    pathspec = ["--", ".", *(f":(exclude){p}" for p in ignore)]
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", *pathspec], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out.strip())


def database_url() -> str:
    return os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5435/raas")


def source_dir(explicit: str | Path | None = None) -> Path:
    """The simulated source systems: the argument, else env RAAS_SOURCE_DIR, else `source.dir` under the repo."""
    chosen = explicit or os.environ.get("RAAS_SOURCE_DIR")
    if chosen:
        return Path(chosen)
    path = Path(get("source.dir", "source"))
    return path if path.is_absolute() else ROOT / path
