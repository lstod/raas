"""Retrieval eval at 1x and 10x on the same host (spec §4 10x eval, AC-13) -> docs/evidence/retrieval-10x.json.

    python -m eval.retrieval10x [--database DB] [--source DIR] [--out PATH]

1. Regenerates the scale-10 source into `runs/source-10x/` with corpus-indexer's generator (seed 7) and checks
   its planted documents against `docs/evidence/scale-10x.json` (`planted_identical`).
2. Reuses database `raas_10x` only when `runs/10x-marker.json` holds the regenerated source's `source_sha`
   (sha256 over its sidecars and journals) and the database still has the marker's document and chunk
   counts. Otherwise rebuilds it with `python -m scripts.scale_run --scale 10 --workdir <tmp> --keep`, which
   rewrites corpus-indexer's `scale-10x.json`: that file is snapshotted first and restored byte for byte in a
   `finally`. `scale_run` exits 1 whenever peak RSS reaches 2 GB even on a good build, so its exit code is not
   the success test: the rebuild counts as good when `<tmp>/source` has the same `source_sha` and `raas_10x`
   has one `documents` row per regenerated sidecar, a non-zero chunk count and no pending journal entries.
3. Runs the retrieval eval (hybrid, k=8) on the 1x index + `source/` and on `raas_10x` + `runs/source-10x/`
   in one process. `ok` = both runs complete and the 10x `leak_rate` is 0. Exits 1 unless `ok` and
   `planted_identical`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import psycopg

from app import config, db, embed
from connectors.base import parse_cursor
from connectors.directory import DirectoryConnector
from connectors.gcs import GCSConnector
from connectors.sharepoint import SharePointConnector
from eval import retrieval as rmod
from eval.common import load_questions, provenance, require_source

SEED = 7
SCALE = 10
DB_10X = "raas_10x"
SOURCE_10X = config.ROOT / "runs" / "source-10x"
MARKER = config.ROOT / "runs" / "10x-marker.json"
SCALE_EVIDENCE = config.ROOT / "docs" / "evidence" / "scale-10x.json"
OUT = config.ROOT / "docs" / "evidence" / "retrieval-10x.json"
SIDECAR_GLOB = "*.md.meta.json"
JOURNALS = ("sharepoint/_delta.jsonl", "gcs/_notifications.jsonl", "_directory_journal.jsonl")
MODE, K = "hybrid", 8


class Rebuild10xError(RuntimeError):
    """The 10x rebuild did not produce a verified `raas_10x`; the message names the failed check."""


# --- source -------------------------------------------------------------------------------------------
def generate_source(dest: Path) -> dict:
    from corpus.generate import generate

    return generate(dest, seed=SEED, scale=SCALE)


def planted_hash(source: Path) -> dict:
    from scripts.scale_run import planted_hash as scale_planted_hash

    return scale_planted_hash(source)


def sidecars(source: Path) -> list[str]:
    """Repo-relative POSIX paths of every sidecar under the two connectors, sorted."""
    source = Path(source)
    out = []
    for connector in ("sharepoint", "gcs"):
        root = source / connector
        if root.is_dir():
            out += [p.relative_to(source).as_posix() for p in root.rglob(SIDECAR_GLOB) if p.is_file()]
    return sorted(out)


def source_sha(source: Path) -> str:
    """sha256 over (relative path, bytes) of every sidecar and journal, length-prefixed."""
    source = Path(source)
    h = hashlib.sha256()
    for rel in [*sidecars(source), *JOURNALS]:
        path = source / rel
        data = path.read_bytes() if path.is_file() else b""
        for part in (rel.encode("utf-8"), data):
            h.update(len(part).to_bytes(8, "big"))
            h.update(part)
    return h.hexdigest()


def planted_identical(source: Path) -> tuple[bool, str | None]:
    try:
        expected = json.loads(SCALE_EVIDENCE.read_text(encoding="utf-8"))["hashes"]["planted_docs"]["scaled"]
    except (OSError, ValueError, KeyError, TypeError):
        return False, f"no planted hash in {SCALE_EVIDENCE}"
    got = planted_hash(source)
    return got == expected, None if got == expected else "planted documents differ from scale-10x.json"


# --- database -----------------------------------------------------------------------------------------
def db_url(database: str) -> str:
    return db.with_database(config.database_url(), database)


def db_counts(database: str) -> dict:
    """{exists, documents, chunks} for `database` (counts None when it doesn't exist)."""
    admin = db.with_database(config.database_url(), "postgres")
    with psycopg.connect(admin, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,)).fetchone() is not None
    if not exists:
        return {"exists": False, "documents": None, "chunks": None}
    with db.connect(db_url(database), autocommit=True) as conn:
        docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"exists": True, "documents": int(docs), "chunks": int(chunks)}


def pending_journal(database: str, source: Path) -> dict[str, int]:
    """Journal events past each stored cursor (a missing cursor counts every event, at least 1)."""
    with db.connect(db_url(database), autocommit=True) as conn:
        cursors = dict(conn.execute("SELECT connector, cursor FROM index_cursors").fetchall())
    out = {}
    for c in (SharePointConnector(source), GCSConnector(source), DirectoryConnector(source)):
        latest = c.latest_seq()
        stored = cursors.get(c.name)
        out[c.name] = max(1, latest) if stored is None else max(0, latest - parse_cursor(stored, c.prefix))
    return out


# --- rebuild ------------------------------------------------------------------------------------------
def run_scale(workdir: Path) -> int:
    """`scripts.scale_run --scale 10 --workdir <workdir> --keep`; returns its exit code (not a success test)."""
    cmd = [sys.executable, "-m", "scripts.scale_run", "--scale", str(SCALE), "--workdir", str(workdir), "--keep"]
    return subprocess.run(cmd, cwd=config.ROOT, timeout=4 * 3600).returncode


def read_marker() -> dict | None:
    try:
        data = json.loads(MARKER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def marker_hit(sha: str) -> tuple[bool, dict]:
    marker = read_marker()
    counts = db_counts(DB_10X)
    hit = bool(marker and marker.get("source_sha") == sha and counts["exists"]
               and counts["documents"] == marker.get("documents") and counts["chunks"] == marker.get("chunks"))
    return hit, counts


def _restore(snapshot: bytes | None) -> None:
    if snapshot is None:
        SCALE_EVIDENCE.unlink(missing_ok=True)
    else:
        SCALE_EVIDENCE.write_bytes(snapshot)


def rebuild(sha: str, n_sidecars: int) -> dict:
    """Rebuild `raas_10x` through `scale_run`, verify it, write the marker; returns its counts."""
    snapshot = SCALE_EVIDENCE.read_bytes() if SCALE_EVIDENCE.exists() else None
    work = Path(tempfile.mkdtemp(prefix="raas-10x-"))
    try:
        try:
            exit_code = run_scale(work)
        finally:
            _restore(snapshot)
        built = work / "source"
        if not built.is_dir() or source_sha(built) != sha:
            raise Rebuild10xError(f"source_mismatch: {built} does not hash like {SOURCE_10X}")
        counts = db_counts(DB_10X)
        if not counts["exists"]:
            raise Rebuild10xError(f"database_missing: {DB_10X} does not exist after scale_run")
        if counts["documents"] != n_sidecars:
            raise Rebuild10xError(f"document_count: {DB_10X} has {counts['documents']} documents, "
                                  f"the source has {n_sidecars} sidecars")
        if not counts["chunks"]:
            raise Rebuild10xError(f"no_chunks: {DB_10X} has no chunks")
        pending = pending_journal(DB_10X, SOURCE_10X)
        if any(pending.values()):
            raise Rebuild10xError(f"pending_journal: {pending}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({
        "source_sha": sha, "database": DB_10X, "documents": counts["documents"], "chunks": counts["chunks"],
        "scale_run_exit": exit_code, "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2) + "\n", encoding="utf-8")
    return counts


def ensure_10x(sha: str, n_sidecars: int) -> tuple[bool, dict]:
    """(rebuilt, counts): reuse `raas_10x` on a marker hit, else rebuild it."""
    hit, counts = marker_hit(sha)
    if hit:
        return False, counts
    return True, rebuild(sha, n_sidecars)


# --- eval ---------------------------------------------------------------------------------------------
def evaluate_scale(url: str, source: Path, questions: list[dict]) -> dict:
    with db.connect(url, autocommit=True) as conn:
        res = rmod.evaluate(questions, mode=MODE, k=K, conn=conn, source=source)
        documents = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    overall = res["metrics"]["overall"]
    return {
        "database": url.rsplit("/", 1)[-1].split("?", 1)[0],
        "source_dir": str(source),
        "second_hop": res["second_hop"],
        "documents": int(documents),
        "chunks": int(chunks),
        "n_questions": res["n_questions"],
        "complete": res["n_questions"] == len(questions),
        "metrics": res["metrics"],
        "p50_ms": overall["p50_ms"],
        "p95_ms": overall["p95_ms"],
    }


def run(*, database: str | None = None, source_dir: str | Path | None = None, out: str | Path | None = None) -> dict:
    source_1x = require_source(source_dir)
    url_1x = rmod.database_url(database)
    generate_source(SOURCE_10X)
    require_source(SOURCE_10X)
    planted_ok, planted_reason = planted_identical(SOURCE_10X)
    sha = source_sha(SOURCE_10X)
    rebuilt, _ = ensure_10x(sha, len(sidecars(SOURCE_10X)))

    questions = load_questions()
    one = evaluate_scale(url_1x, source_1x, questions)
    ten = evaluate_scale(db_url(DB_10X), SOURCE_10X, questions)
    prov = provenance(url_1x, source_1x, embed.get_embedder().name)
    r1, r10 = one["metrics"]["overall"]["recall_at_k"], ten["metrics"]["overall"]["recall_at_k"]
    data = {
        "host": prov["host"],
        "git_sha": prov["git_sha"],
        "config_hash": prov["config_hash"],
        "embedder": prov["embedder"],
        "mode": MODE,
        "k": K,
        "1x": one,
        "10x": ten,
        "recall_drop_overall": (r1 - r10) if r1 is not None and r10 is not None else None,
        "planted_identical": planted_ok,
        "planted_reason": planted_reason,
        "source_sha": sha,
        "rebuilt_10x": rebuilt,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": bool(one["complete"] and ten["complete"] and ten["metrics"]["overall"]["leak_rate"] == 0),
    }
    data["path"] = str(rmod.write_json(Path(out) if out else OUT, data))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.retrieval10x", description=__doc__.split("\n\n")[0])
    ap.add_argument("--database", default=None, help="1x database name or URL (default DATABASE_URL)")
    ap.add_argument("--source", default=None, help="1x source dir (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--out", default=None, help="output file (default docs/evidence/retrieval-10x.json)")
    args = ap.parse_args(argv)
    try:
        data = run(database=args.database, source_dir=args.source, out=args.out)
    except Rebuild10xError as exc:
        print(f"10x rebuild failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: data[k] for k in ("ok", "planted_identical", "rebuilt_10x", "recall_drop_overall", "path")}))
    if not data["planted_identical"]:
        print(f"planted_identical is false: {data['planted_reason']}", file=sys.stderr)
    return 0 if data["ok"] and data["planted_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
