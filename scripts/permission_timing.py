"""Timed permission revocation demo (spec §4 Timing demo) -> docs/evidence/permission-timing.json.

    python -m scripts.permission_timing [--source DIR] [--db raas_timing] [--cache .cache/embeddings.npz]
                                        [--embedder NAME] [--out PATH] [--timeout 60] [--keep-db]

The cache file is exported (if missing) and imported under the run's embedder name, so a file exported before
cache files named their embedder still imports, and a file naming another embedder is refused.

Works on a copy of the source tree and a separate database (built warm from the embedding cache), never on
the canonical source or `raas`. Picks two non-planted SharePoint documents outside any `supersedes` pair:
A, which user U opens only through group G (U a direct member of G), and B, whose ACL grants user V only
through group H. After confirming `answer()` (echo FakeModel, no API calls) cites each, it revokes at T0:
U leaves G (directory + journal) and H leaves B's ACL (sidecar + journal). It records how long until the
first `answer()` excludes each document (the source recheck, before any re-index) and how long until an
incremental indexer run has synced the change so the SQL filter alone (`_search` with the recheck off)
stops returning it. Exits 1 unless both first answers exclude their document and both index lags are under
an hour.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from app import config, db, embed
from app.answer import answer
from app.provider import FakeModel
from app.retrieval import _search
from corpus.directory import parents as directory_parents
from corpus.directory import principals as directory_principals
from scripts import _evidence as ev
from scripts.embedding_cache import DEFAULT_PATH as CACHE_PATH
from scripts.embedding_cache import export_cache, import_cache
from scripts.mutate_corpus import doc_event, inventory, load_directory, load_plants, membership_change, write_sidecar

PROTECTED_DATABASES = {"raas", "raas_test", "raas_evidence", "raas_10x", "raas_replay", "postgres"}
ALL_STAFF = "grp-all-staff"
MAX_TRIES = 300
SEED = 7


def guard(source: Path, copy_dir: Path, dbname: str) -> None:
    canonical = {(config.ROOT / "source").resolve(), config.source_dir().resolve(), source.resolve()}
    resolved = copy_dir.resolve()
    if any(resolved == c or resolved.is_relative_to(c) for c in canonical):
        raise SystemExit(f"refusing to run on the canonical source ({resolved})")
    if dbname in PROTECTED_DATABASES:
        raise SystemExit(f"refusing to use database {dbname!r}")


def candidate_docs(source: Path) -> list[dict]:
    """Non-planted SharePoint documents that are not in any supersedes pair, in a seeded order."""
    docs = inventory(source)
    planted = load_plants(source)["planted_docs"]
    paired = {d["meta"]["supersedes"] for d in docs if d["meta"].get("supersedes")}
    paired |= {d["meta"]["doc_id"] for d in docs if d["meta"].get("supersedes")}
    pool = [d for d in docs if d["connector"] == "sharepoint" and d["meta"]["doc_id"] not in planted | paired]
    pool.sort(key=lambda d: d["meta"]["doc_id"])
    random.Random(SEED).shuffle(pool)
    return pool


def user_principals(directory: dict) -> dict[str, set[str]]:
    par = directory_parents(directory)
    return {u: directory_principals(directory, u, par) for u in sorted(u["id"] for u in directory["users"])}


def membership_candidates(source: Path, docs: list[dict]):
    """(doc, user, group): the user opens the restricted doc only through `group`, of which it is a direct member,
    and has no other path once removed from it."""
    directory = load_directory(source)
    reach = user_principals(directory)
    groups = {g["id"]: g for g in directory["groups"]}
    for doc in docs:
        acl = set(doc["meta"]["acl"])
        if ALL_STAFF in acl:
            continue
        for user, mine in reach.items():
            through = acl & mine
            if len(through) != 1:
                continue
            (group,) = through
            if group not in groups or user not in groups[group]["members"]:
                continue
            after = copy.deepcopy(directory)
            next(g for g in after["groups"] if g["id"] == group)["members"].remove(user)
            if acl & directory_principals(after, user):
                continue
            yield doc, user, group


def acl_candidates(source: Path, docs: list[dict]):
    """(doc, user, group): the doc's ACL grants the user only through `group` (and keeps another entry)."""
    directory = load_directory(source)
    reach = user_principals(directory)
    group_ids = {g["id"] for g in directory["groups"]}
    for doc in docs:
        acl = list(doc["meta"]["acl"])
        if len(acl) < 2 or ALL_STAFF in acl:
            continue
        for user, mine in reach.items():
            through = set(acl) & mine
            if len(through) == 1 and next(iter(through)) in group_ids:
                yield doc, user, next(iter(through))


def cites(result, doc_id: str) -> bool:
    return any(c["doc_id"] == doc_id for c in result.citations)


def excludes(result, doc_id: str) -> bool:
    return not cites(result, doc_id) and all(h.doc_id != doc_id for h in result.retrieved)


def filter_returns(conn, user: str, title: str, doc_id: str, source: Path) -> bool:
    kept, _ = _search(user, title, None, mode=None, exclude_superseded=None, conn=conn, source_dir=source, recheck=False)
    conn.rollback()
    return any(h.doc_id == doc_id for h in kept)


def pick(conn, source: Path, candidates, used: set[str], tries: int = MAX_TRIES) -> tuple[dict, str, str]:
    """The first candidate whose title query is answered with a citation to it and returned by the filter."""
    seen = 0
    for doc, user, group in candidates:
        doc_id, title = doc["meta"]["doc_id"], doc["meta"]["title"]
        if doc_id in used:
            continue
        seen += 1
        if seen > tries:
            break
        result = answer(user, title, model=FakeModel(mode="echo"), conn=conn, source_dir=source)
        conn.rollback()
        if cites(result, doc_id) and filter_returns(conn, user, title, doc_id, source):
            return doc, user, group
    raise SystemExit("no suitable document found (see the selection rules in the module docstring)")


def run(args) -> int:
    source = Path(args.source)
    if not (source / "directory.json").exists():
        raise SystemExit(f"no source tree at {source} (run python -m corpus.generate)")
    if args.embedder:
        os.environ["RAAS_EMBEDDING_MODEL"] = args.embedder
        embed.get_embedder.cache_clear()
    embedder_name = embed.get_embedder().name

    work = Path(tempfile.mkdtemp(prefix="raas-timing-")) / "source"
    try:
        guard(source, work, args.db)
    except SystemExit:
        shutil.rmtree(work.parent, ignore_errors=True)
        raise
    ev.copy_source(source, work)
    url = ev.fresh_database(args.db)
    try:
        cache_rows = 0
        if embedder_name != "hash":
            cache = Path(args.cache)
            if not cache.exists():
                export_cache(cache, embedder=embedder_name)
            cache_rows = import_cache(cache, url, embedder=embedder_name)
        build = ev.run_indexer(work, url, embedder=args.embedder)

        with db.connect(url) as conn:
            docs = candidate_docs(work)
            a_doc, u, g = pick(conn, work, membership_candidates(work, docs), set())
            b_doc, v, h = pick(conn, work, acl_candidates(work, docs), {a_doc["meta"]["doc_id"]})
            a_id, a_title = a_doc["meta"]["doc_id"], a_doc["meta"]["title"]
            b_id, b_title = b_doc["meta"]["doc_id"], b_doc["meta"]["title"]

            t0_group = time.perf_counter()
            membership_change(work, "remove_member", g, u)
            t0_acl = time.perf_counter()
            meta = dict(b_doc["meta"], acl=[p for p in b_doc["meta"]["acl"] if p != h])
            write_sidecar(work, "sharepoint", b_doc["path"], meta)
            doc_event(work, "sharepoint", b_doc["path"], "acl")

            first_a = answer(u, a_title, model=FakeModel(mode="echo"), conn=conn, source_dir=work)
            lag_a = time.perf_counter() - t0_group
            conn.rollback()
            first_b = answer(v, b_title, model=FakeModel(mode="echo"), conn=conn, source_dir=work)
            lag_b = time.perf_counter() - t0_acl
            conn.rollback()
            still_indexed_a = filter_returns(conn, u, a_title, a_id, work)
            still_indexed_b = filter_returns(conn, v, b_title, b_id, work)

            delta = ev.run_indexer(work, url, mode="delta", embedder=args.embedder)
            index_lag = {"a": None, "b": None}
            deadline = time.perf_counter() + args.timeout
            while time.perf_counter() < deadline and None in index_lag.values():
                if index_lag["a"] is None and not filter_returns(conn, u, a_title, a_id, work):
                    index_lag["a"] = time.perf_counter() - t0_group
                if index_lag["b"] is None and not filter_returns(conn, v, b_title, b_id, work):
                    index_lag["b"] = time.perf_counter() - t0_acl
                if None in index_lag.values():
                    time.sleep(0.5)

        def report(doc_id, user, group, first, lag, still, ilag):
            return {
                "doc_id": doc_id, "user_id": user, "group": group,
                "recheck_lag_s": round(lag, 3),
                "first_answer_excluded": excludes(first, doc_id),
                "dropped_by_recheck": any(c.startswith(doc_id + "#") for c in first.dropped),
                "sql_filter_still_returned_before_reindex": still,
                "index_lag_s": None if ilag is None else round(ilag, 3),
                "indexer_seconds": delta["seconds"],
            }

        out = {
            "group_membership": report(a_id, u, g, first_a, lag_a, still_indexed_a, index_lag["a"]),
            "document_acl": report(b_id, v, h, first_b, lag_b, still_indexed_b, index_lag["b"]),
            "model": "FakeModel(echo)",
            "embedder": embedder_name,
            "embedding_cache_rows_imported": cache_rows,
            "index_build": {k: build.get(k) for k in ("seconds", "new", "chunks_embedded", "cache_hits")},
            "delta_run": {k: delta.get(k) for k in ("seconds", "acl_only", "changed", "new", "deleted")},
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": ev.host_info(),
            **ev.provenance(),
        }
    finally:
        shutil.rmtree(work.parent, ignore_errors=True)
        if not args.keep_db:
            ev.drop_database(args.db)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    ok = all(
        out[k]["first_answer_excluded"] and out[k]["index_lag_s"] is not None and out[k]["index_lag_s"] < 3600
        for k in ("group_membership", "document_acl")
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.permission_timing", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=str(config.source_dir()), help="source tree (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--db", default="raas_timing")
    ap.add_argument("--cache", default=str(CACHE_PATH), help="embedding cache .npz (exported from the main db if missing)")
    ap.add_argument("--embedder", default=None, help="hash | fastembed:<model> (default: retrieval.embedding_model)")
    ap.add_argument("--out", default=str(ev.EVIDENCE_DIR / "permission-timing.json"))
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to poll for the index sync after the delta run")
    ap.add_argument("--keep-db", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
