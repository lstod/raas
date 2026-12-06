"""Shared pieces of the eval modules: the questions loader, run provenance, source truth and the source preflight.

Source truth (who may open what, which documents a document supersedes) comes from `source/` alone, through
`corpus.directory` and the sidecars, never from `app/principals.py` or `app/recheck.py`, so an eval can't
inherit a bug of the code it measures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from app import config
from corpus import directory as dirmod
from scripts._evidence import host_info
from scripts.mutate_corpus import inventory

QUESTIONS_PATH = config.ROOT / "eval" / "questions.yaml"
REQUIRED_SOURCE_FILES = ("directory.json", "_plants.json")


class SourceMissing(SystemExit):
    """The source dir lacks a file every eval needs; exits 2 with a message naming the path."""

    def __init__(self, message: str):
        super().__init__(2)
        self.message = message

    def __str__(self) -> str:
        return self.message


def require_source(source_dir: str | Path | None = None) -> Path:
    """The resolved source dir (argument, else RAAS_SOURCE_DIR, else `source.dir`), or exit 2 if it lacks
    `directory.json` or `_plants.json`."""
    source = config.source_dir(source_dir)
    missing = [name for name in REQUIRED_SOURCE_FILES if not (source / name).is_file()]
    if missing:
        message = (f"source dir {source} lacks {', '.join(missing)}; set RAAS_SOURCE_DIR or run "
                   "`python -m corpus.generate`")
        print(f"eval: {message}", file=sys.stderr)
        raise SourceMissing(message)
    return source


def load_questions(path: str | Path | None = None) -> list[dict]:
    """The questions file as a list of dicts, in file order."""
    path = Path(path or QUESTIONS_PATH)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(q, dict) and q.get("id") for q in data):
        raise ValueError(f"{path}: expected a list of questions with an `id` each")
    return data


def database_name(database: str | None) -> str:
    """A database name from a name or a URL (default: the configured DATABASE_URL)."""
    database = database or config.database_url()
    if "://" in database:
        database = database.rsplit("/", 1)[-1].split("?", 1)[0]
    return database


def provenance(database: str | None, source_dir: str | Path | None, embedder: str | None) -> dict:
    """The fields every eval output records about where its numbers came from."""
    return {
        "git_sha": config.git_sha(),
        "config_hash": config.config_hash(),
        "host": host_info(),
        "embedder": embedder,
        "database": database_name(database),
        "source_dir": str(config.source_dir(source_dir)),
    }


class SourceTruth:
    """Who may open what and which documents each document supersedes, read from a source tree."""

    def __init__(self, source_dir: str | Path):
        self.source = Path(source_dir)
        self.directory = json.loads((self.source / "directory.json").read_text(encoding="utf-8"))
        self._parents = dirmod.parents(self.directory)
        self.users = sorted(u["id"] for u in self.directory["users"])
        self.meta: dict[str, dict] = {d["meta"]["doc_id"]: d["meta"] for d in inventory(self.source)}
        self._principals: dict[str, set[str]] = {}

    def principals(self, user_id: str) -> set[str]:
        if user_id not in self._principals:
            self._principals[user_id] = dirmod.principals(self.directory, user_id, self._parents)
        return self._principals[user_id]

    def can_open(self, user_id: str, doc_id: str) -> bool:
        """False for a document with no live sidecar (fail closed)."""
        meta = self.meta.get(doc_id)
        if meta is None:
            return False
        return dirmod.can_open(meta.get("acl") or [], self.principals(user_id))

    def superseded_docs(self, doc_id: str) -> list[str]:
        """The documents named by `doc_id`'s `supersedes` chain, nearest first (cycles cut)."""
        chain: list[str] = []
        seen = {doc_id}
        current = (self.meta.get(doc_id) or {}).get("supersedes")
        while current and current not in seen:
            chain.append(current)
            seen.add(current)
            current = (self.meta.get(current) or {}).get("supersedes")
        return chain
