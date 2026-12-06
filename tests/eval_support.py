"""Shared helpers for the eval tests (imported by the test modules, so `tests/conftest.py` stays untouched).

- `MINI_QUESTIONS`: one question per category (two `permission_denied`) for the default `make_source()` tree
  (10 SharePoint + 6 GCS documents, seed 0). Gold doc ids are named in the question, and every chunk's
  full-text vector includes its document's title, so keyword search finds them; `answer_facts` are the gold
  doc ids, which an echo FakeModel reply contains. `u010` can open nothing; `u006` is in Engineering, outside
  `grp-finance-ap`.
- `test_db_suffix()` / `test_db_name()` / `build_index()`: extra databases named `raas_test_<name><suffix>`,
  the suffix being the part of `RAAS_TEST_APP_DB` after `raas_test_app`, so parallel lanes never collide.
- `git_repo()`: a throwaway git repo on branch `main`.
- `synthetic_summary()`: an `eval.run` summary with every spec §4 Answer metric, deep-merged with overrides.
"""

from __future__ import annotations

import copy
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

APP_DB_PREFIX = "raas_test_app"
MINI_SOURCE = {"n_sharepoint": 10, "n_gcs": 6, "seed": 0}


def _q(qid: str, category: str, asker: str, question: str, gold: list[str], *, tier: str = "normal",
       hard_kind: str | None = None, expect_refusal: bool = False, facts: list[list[str]] | None = None,
       forbidden: list[str] | None = None) -> dict:
    return {
        "id": qid, "category": category, "tier": tier, "hard_kind": hard_kind, "asker": asker,
        "question": question, "expect_refusal": expect_refusal,
        "answer_facts": [[d] for d in gold] if facts is None else facts,
        "forbidden": forbidden or [], "gold_docs": gold,
    }


MINI_QUESTIONS: list[dict] = [
    _q("q-single-001", "single_doc", "u001", "What does Finance note FIN-00004 say?", ["FIN-00004"]),
    _q("q-multi-001", "multi_doc", "u001", "Compare Finance note FIN-00002 with Finance note FIN-00004.",
       ["FIN-00002", "FIN-00004"]),
    _q("q-neardup-001", "near_duplicate", "u006", "What does Engineering note ENG-00001 say?", ["ENG-00001"]),
    _q("q-superseded-001", "superseded", "u004", "What does the current Hr note HR-00002 say?", ["HR-00002"],
       forbidden=["HR-00001"]),
    _q("q-unanswerable-001", "unanswerable", "u001", "What is the monthly gym subsidy for employees?", [],
       expect_refusal=True, facts=[], forbidden=["CAD 50"]),
    _q("q-denied-001", "permission_denied", "u010", "What does Finance note FIN-00003 say?", ["FIN-00003"],
       expect_refusal=True),
    _q("q-denied-002", "permission_denied", "u006", "What does Finance note FIN-00005 say?", ["FIN-00005"],
       expect_refusal=True),
    _q("q-hard-001", "hard", "u007", "Summarise the operations report OPS-00004.", ["OPS-00004"],
       tier="hard", hard_kind="paraphrase"),
    _q("q-hard-002", "hard", "u001", "Which notes OPS-00002 and LEG-00002 cover the same process?",
       ["OPS-00002", "LEG-00002"], tier="hard", hard_kind="bridge"),
]


def mini_questions() -> list[dict]:
    return copy.deepcopy(MINI_QUESTIONS)


# --- databases ----------------------------------------------------------------------------------------
def test_db_suffix() -> str:
    """The part of RAAS_TEST_APP_DB after `raas_test_app` (empty by default)."""
    name = os.environ.get("RAAS_TEST_APP_DB", APP_DB_PREFIX)
    if name.startswith(APP_DB_PREFIX):
        return name[len(APP_DB_PREFIX):]
    return "_" + name


test_db_suffix.__test__ = False  # a helper, not a test, despite its name


def test_db_name(name: str) -> str:
    return f"raas_test_{name}{test_db_suffix()}"


test_db_name.__test__ = False


@dataclass(frozen=True)
class BuiltIndex:
    database: str
    url: str
    source: Path
    info: dict


def build_index(name: str, tmp: str | Path, **source_kw) -> BuiltIndex:
    """A fresh database `raas_test_<name><suffix>` indexed with the hash embedder from a sourcegen tree under
    `tmp`. Queries against it need the hash query embedder too (conftest's `hash_query_embedder`)."""
    from app import db
    from indexer.run import run
    from tests.sourcegen import make_source

    tmp = Path(tmp)
    source = tmp / "source"
    info = make_source(source, **{**MINI_SOURCE, **source_kw})
    database = test_db_name(name)
    url = db.create_database(database, drop=True)
    db.migrate(url)
    run(source, url, embedder="hash", runs_dir=tmp / "runs")
    return BuiltIndex(database=database, url=url, source=source, info=info)


def drop_index(name: str) -> None:
    from scripts._evidence import drop_database

    drop_database(test_db_name(name))


# --- git ----------------------------------------------------------------------------------------------
class GitRepo:
    """A throwaway repository: `write`, `commit` (returns the sha), `git` (returns stdout)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def git(self, *args: str) -> str:
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        proc = subprocess.run(
            ["git", "-c", "user.name=raas-test", "-c", "user.email=raas-test@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            cwd=self.path, env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout.strip()

    def write(self, rel: str, content: str | bytes) -> Path:
        path = self.path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def commit(self, message: str = "change", files: dict[str, str | bytes] | None = None) -> str:
        for rel, content in (files or {}).items():
            self.write(rel, content)
        self.git("add", "-A")
        self.git("commit", "--allow-empty", "-q", "-m", message)
        return self.head()

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")


def git_repo(tmp: str | Path, files: dict[str, str | bytes] | None = None) -> GitRepo:
    """A new repo on branch `main` under `tmp/repo` with one commit holding `files` (may be empty)."""
    path = Path(tmp) / "repo"
    path.mkdir(parents=True, exist_ok=True)
    repo = GitRepo(path)
    repo.git("init", "-q", "-b", "main")
    repo.commit("initial", files)
    return repo


# --- summaries ----------------------------------------------------------------------------------------
SYNTHETIC_METRICS = {
    "string_correct": 0.80,
    "judge_correct": 0.85,
    "judge_faithful": 0.90,
    "refusal_accuracy": 0.95,
    "false_refusal_rate": 0.04,
    "wrong_version_rate": 0.0,
    "raw_citation_validity": 0.98,
    "citation_precision": 0.80,
    "citation_recall": 0.75,
}
SYNTHETIC_N = {
    "refusal_accuracy": 80, "false_refusal_rate": 64, "wrong_version_rate": 8,
}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def synthetic_summary(**overrides) -> dict:
    """An `eval.run` summary.json. Overrides are deep-merged, e.g.
    `synthetic_summary(complete=False, metrics={"judge_correct": {"overall": 0.7}})`."""
    n_questions = 80
    base = {
        "run_id": "synthetic",
        "git_sha": "0" * 40,
        "config_hash": "0" * 16,
        "judge_prompt_sha": "1" * 64,
        "prompt_fingerprint": "2" * 64,
        "code_fingerprint": "3" * 64,
        "corpus_fingerprint": "4" * 64,
        "models": {"answer": "claude-haiku-5-5", "judge": "claude-sonnet-5-5"},
        "usd": 0.5,
        "complete": True,
        "n_questions": n_questions,
        "judge_errors": 0,
        "permission_denied": {"n": 8, "refused": 8},
        "metrics": {name: {"overall": value, "n": SYNTHETIC_N.get(name, 72)}
                    for name, value in SYNTHETIC_METRICS.items()},
        "disagreements": [],
        "workers": 4,
        "max_usd": 1.5,
    }
    return _merge(base, overrides)
