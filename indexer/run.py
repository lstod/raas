"""Incremental, resumable indexer.

    python -m indexer.run [--mode auto|delta|reconcile] [--source source] [--batch 100] [--full-hash] [--embedder NAME]
                          [--rebuild-embeddings]

`auto` is `reconcile` when no connector cursor is stored (the reserved `_embedder` row below does not count),
else `delta`. Each batch (documents, chunks, embedding
cache rows, superseded recompute and the cursor) commits in one transaction, so a kill leaves either the
whole batch or none of it; re-running is idempotent because classification compares hashes against the index.
Only an item whose document or sidecar file is absent is a delete; an item that exists but cannot be read or
parsed fails the run before its batch commits, so its cursor does not advance and the live document stays.
The embedding cache is keyed by chunk text only, so every batch also records its embedder's name in the
reserved `index_cursors` row `_embedder` (not a connector cursor: cursor readers and the fingerprint skip it),
in the same transaction as its vectors. The write is a compare-and-set: a batch whose embedder differs from
the stored name (a concurrent run with another embedder) aborts without committing. The run refuses to start
when that record (or, on an index built before the record existed, the last completed run) names a different
embedder, even if the run that wrote it was killed; `--rebuild-embeddings` empties the index and the cache
and replaces the record with this run's embedder, for a full rebuild instead. Before that, the run refuses an
embedder whose vector width is not `chunks.embedding`'s dimension (set by migration 005); no flag changes the column.
Every run ends by rebuilding `lexeme_df` in the transaction that inserts its `index_runs` row, so a killed run
leaves the previous document frequencies.
Env `RAAS_KILL_AT=after_classify|mid_embed|after_upsert_before_cursor` exits with 137 at that point of the
`RAAS_KILL_BATCH`-th (default first) batch where it applies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app import config, db
from app.embed import Embedder, embedding_dim, get_embedder
from connectors.base import FileConnector, ItemMissing, ItemUnreadable
from connectors.directory import DirectoryConnector
from connectors.gcs import GCSConnector
from connectors.sharepoint import SharePointConnector
from indexer.chunking import chunk_document, chunk_hash, embedding_input
from indexer.classify import Item, classify, make_item

MODES = ("auto", "delta", "reconcile")
KILL_POINTS = ("after_classify", "mid_embed", "after_upsert_before_cursor")
KINDS = ("new", "changed", "acl_only", "deleted", "unchanged")
EMBED_BATCH = 64

DOC_COLUMNS = "doc_id, connector, path, content_hash, acl_hash, meta_hash, supersedes, superseded, stat_size, stat_mtime_ns"

UPSERT_DOC = """
INSERT INTO documents (doc_id, connector, path, title, content_hash, acl_hash, meta_hash, acl, effective_date,
                       supersedes, version, doc_type, stat_size, stat_mtime_ns, updated_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::date, %s, %s, %s, %s, %s, now())
ON CONFLICT (doc_id) DO UPDATE SET
    connector = EXCLUDED.connector, path = EXCLUDED.path, title = EXCLUDED.title,
    content_hash = EXCLUDED.content_hash, acl_hash = EXCLUDED.acl_hash, meta_hash = EXCLUDED.meta_hash,
    acl = EXCLUDED.acl, effective_date = EXCLUDED.effective_date, supersedes = EXCLUDED.supersedes,
    version = EXCLUDED.version, doc_type = EXCLUDED.doc_type, stat_size = EXCLUDED.stat_size,
    stat_mtime_ns = EXCLUDED.stat_mtime_ns, updated_at = now()
"""

INSERT_CHUNK = """
INSERT INTO chunks (chunk_id, doc_id, n, title, text, tsv, embedding, chunk_hash, acl, superseded)
VALUES (%s, %s, %s, %s, %s,
        setweight(to_tsvector('english', %s), 'A') || setweight(to_tsvector('english', %s), 'B'),
        %s, %s, %s, false)
"""

RECOMPUTE_SUPERSEDED = """
WITH s AS (
    SELECT x.doc_id,
           EXISTS (SELECT 1 FROM documents o WHERE o.supersedes = x.doc_id AND o.doc_id <> x.doc_id) AS flag
    FROM documents x WHERE x.doc_id = ANY(%s)
)
UPDATE documents d SET superseded = s.flag FROM s
WHERE d.doc_id = s.doc_id AND d.superseded <> s.flag
RETURNING d.doc_id
"""

SYNC_CHUNK_SUPERSEDED = """
UPDATE chunks c SET superseded = d.superseded FROM documents d
WHERE c.doc_id = d.doc_id AND d.doc_id = ANY(%s) AND c.superseded <> d.superseded
"""

SET_CURSOR = """
INSERT INTO index_cursors (connector, cursor, updated_at) VALUES (%s, %s, now())
ON CONFLICT (connector) DO UPDATE SET cursor = EXCLUDED.cursor, updated_at = now()
"""


EMBEDDER_KEY = "_embedder"
CONNECTOR_CURSORS = f"SELECT connector, cursor FROM index_cursors WHERE connector <> '{EMBEDDER_KEY}' ORDER BY connector"

SET_EMBEDDER = """
INSERT INTO index_cursors (connector, cursor, updated_at) VALUES (%s, %s, now())
ON CONFLICT (connector) DO UPDATE SET updated_at = now() WHERE index_cursors.cursor = EXCLUDED.cursor
RETURNING cursor
"""

LAST_RUN_EMBEDDER = """
SELECT stats->>'embedder' FROM index_runs WHERE finished_at IS NOT NULL ORDER BY finished_at DESC, run_id DESC LIMIT 1
"""

FILL_LEXEME_DF = "INSERT INTO lexeme_df (lexeme, ndoc) SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')"

SET_LEXEME_DF_TOTAL = """
INSERT INTO lexeme_df_total (n_chunks, refreshed_at) SELECT count(*), now() FROM chunks
ON CONFLICT (singleton) DO UPDATE SET n_chunks = EXCLUDED.n_chunks, refreshed_at = EXCLUDED.refreshed_at
RETURNING n_chunks
"""


def connector_cursors(conn: psycopg.Connection) -> dict[str, str]:
    return dict(conn.execute(CONNECTOR_CURSORS).fetchall())


def recorded_embedder(conn: psycopg.Connection) -> str | None:
    """The embedder whose vectors the index and cache hold, or None on a fresh index: the `_embedder` row,
    else (an index built before that row existed) the most recent completed run."""
    row = conn.execute("SELECT cursor FROM index_cursors WHERE connector = %s", (EMBEDDER_KEY,)).fetchone()
    if row is None:
        row = conn.execute(LAST_RUN_EMBEDDER).fetchone()
    return row[0] if row else None


def record_embedder(conn: psycopg.Connection, name: str) -> None:
    """Insert the `_embedder` row, or touch it if it already names `name`; the caller commits it together
    with the vectors it describes. Raises SystemExit (the caller's transaction must roll back) when the row
    names another embedder, e.g. one a concurrent run committed after this run's start-up check."""
    if conn.execute(SET_EMBEDDER, (EMBEDDER_KEY, name)).fetchone() is None:
        stored = conn.execute("SELECT cursor FROM index_cursors WHERE connector = %s", (EMBEDDER_KEY,)).fetchone()
        raise SystemExit(
            f"indexer: the index now records embedder {stored[0] if stored else None!r}, not {name!r} (another run "
            "wrote it concurrently); this batch was not committed"
        )


def refresh_lexeme_df(conn: psycopg.Connection) -> dict:
    """Rebuild `lexeme_df` and the chunk total from every chunk's tsv (the bounded keyword ranker's df), without
    committing. DELETE rather than TRUNCATE, so readers keep the old df until the caller commits."""
    t0 = time.perf_counter()
    conn.execute("DELETE FROM lexeme_df")
    n_lexemes = conn.execute(FILL_LEXEME_DF).rowcount
    n_chunks = conn.execute(SET_LEXEME_DF_TOTAL).fetchone()[0]
    return {"n_lexemes": n_lexemes, "n_chunks": int(n_chunks), "seconds": round(time.perf_counter() - t0, 3)}


def check_dimension(conn: psycopg.Connection, emb: Embedder) -> None:
    """Refuse an embedder whose vectors don't fit `chunks.embedding`; `--rebuild-embeddings` keeps the column."""
    # Wrappers such as scripts/timed_indexer.py's carry only `name`.
    dim = getattr(emb, "dim", None) or embedding_dim(emb.name)
    column = db.embedding_column_dim(conn)
    conn.commit()
    if column != dim:
        raise SystemExit(
            f"indexer: chunks.embedding is vector({column}) but embedder {emb.name!r} makes {dim}-dimension vectors, "
            "and --rebuild-embeddings does not change the column. Index into a fresh database migrated for this "
            "embedder instead: python -m scripts.fresh_db with it configured (env RAAS_EMBEDDING_MODEL or "
            "retrieval.embedding_model), then python -m indexer.run."
        )


def check_embedder(conn: psycopg.Connection, current: str, rebuild: bool) -> None:
    """Refuse to mix embedders; with `rebuild`, empty the index and the embedding cache so every chunk re-embeds."""
    if rebuild:
        conn.execute("TRUNCATE chunks, documents, index_cursors, embedding_cache")
        record_embedder(conn, current)
        conn.commit()
        return
    previous = recorded_embedder(conn)
    conn.commit()
    if previous is not None and previous != current:
        raise SystemExit(
            f"indexer: the index and embedding cache were built with embedder {previous!r}, but this run uses "
            f"{current!r}; cached vectors are keyed by chunk text only, so the two would mix. Re-run with "
            f"--rebuild-embeddings to drop the index and the cache and rebuild with {current!r}, or pass "
            f"--embedder {previous}."
        )


class Killer:
    """Test hook: `os._exit(137)` at a named point, simulating a crash with no cleanup."""

    def __init__(self) -> None:
        self.point = os.environ.get("RAAS_KILL_AT") or None
        if self.point and self.point not in KILL_POINTS:
            raise SystemExit(f"RAAS_KILL_AT must be one of {KILL_POINTS}")
        self.at = int(os.environ.get("RAAS_KILL_BATCH", "1"))
        self.seen = 0

    def check(self, point: str) -> None:
        if point != self.point:
            return
        self.seen += 1
        if self.seen >= self.at:
            sys.stdout.flush()
            sys.stderr.write(f"RAAS_KILL_AT={point}: exiting at batch {self.seen}\n")
            sys.stderr.flush()
            os._exit(137)


class Indexer:
    def __init__(self, conn: psycopg.Connection, source: Path, embedder: Embedder, batch: int = 100, full_hash: bool = False):
        self.conn = conn
        self.connectors: list[FileConnector] = [SharePointConnector(source), GCSConnector(source)]
        self.directory = DirectoryConnector(source)
        self.embedder = embedder
        self.batch = max(1, batch)
        self.full_hash = full_hash
        self.killer = Killer()
        self.stats = {k: 0 for k in KINDS} | {"files_hashed": 0, "chunks_embedded": 0, "cache_hits": 0}

    # --- helpers -----------------------------------------------------------------------------------
    def stored_cursors(self) -> dict[str, str]:
        return connector_cursors(self.conn)

    def _rows(self, where: str, params: tuple) -> list[dict]:
        with self.conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(f"SELECT {DOC_COLUMNS} FROM documents WHERE {where}", params).fetchall()

    def _set_cursors(self, cursors: dict[str, str]) -> None:
        for name, cursor in sorted(cursors.items()):
            self.conn.execute(SET_CURSOR, (name, cursor))

    def _embed(self, need: dict[str, str]) -> dict[str, object]:
        """Vectors for every chunk hash in `need` (hash -> embedding input): cache first, then the embedder."""
        vectors: dict[str, object] = {}
        if not need:
            return vectors
        rows = self.conn.execute("SELECT chunk_hash, embedding FROM embedding_cache WHERE chunk_hash = ANY(%s)", (list(need),))
        vectors.update(dict(rows.fetchall()))
        self.stats["cache_hits"] += len(vectors)
        missing = [h for h in need if h not in vectors]
        if not missing:
            return vectors
        first = min(EMBED_BATCH, max(1, len(missing) // 2))
        pieces = [missing[:first]] + [missing[i : i + EMBED_BATCH] for i in range(first, len(missing), EMBED_BATCH)]
        fresh = []
        for i, piece in enumerate(pieces):
            for h, vec in zip(piece, self.embedder.embed([need[h] for h in piece])):
                vectors[h] = vec
                fresh.append((h, vec))
            if i == 0 and len(pieces) > 1:
                self.killer.check("mid_embed")
        with self.conn.cursor() as cur:
            cur.executemany("INSERT INTO embedding_cache (chunk_hash, embedding) VALUES (%s, %s) ON CONFLICT DO NOTHING", fresh)
        self.stats["chunks_embedded"] += len(fresh)
        return vectors

    # --- one batch of items from one connector -----------------------------------------------------
    def process_batch(self, connector: FileConnector, paths: list[str], cursors: dict[str, str] | None) -> None:
        rows_by_path = {r["path"]: r for r in self._rows("path = ANY(%s)", (paths,))}
        items: dict[str, Item] = {}
        delete_paths: list[str] = []
        for path in paths:
            ref = connector.stat(path)
            try:
                text, meta = connector.read(path)
            except ItemMissing:
                if path in rows_by_path:
                    delete_paths.append(path)
                continue
            self.stats["files_hashed"] += 1
            item = make_item(connector.name, path, text, meta, ref.size if ref else None, ref.mtime_ns if ref else None)
            if item.doc_id in items:
                continue
            items[item.doc_id] = item
            holder = rows_by_path.get(path)
            if holder and holder["doc_id"] != item.doc_id:
                delete_paths.append(path)

        existing = {r["doc_id"]: r for r in self._rows("doc_id = ANY(%s)", (list(items),))}
        removed = {rows_by_path[p]["doc_id"] for p in delete_paths}
        kinds = {d: classify(item, None if d in removed else existing.get(d)) for d, item in items.items()}
        self.killer.check("after_classify")

        need: dict[str, str] = {}
        doc_chunks: dict[str, list[tuple[str, str]]] = {}
        for d, kind in kinds.items():
            if kind in ("new", "changed"):
                item = items[d]
                pairs = [(c, chunk_hash(item.title, c)) for c in chunk_document(item.body)]
                doc_chunks[d] = pairs
                for c, h in pairs:
                    need.setdefault(h, embedding_input(item.title, c))
        vectors = self._embed(need)

        targets: set[str] = set()
        cur = self.conn.cursor()
        if delete_paths:
            for _doc_id, supersedes in cur.execute(
                "DELETE FROM documents WHERE path = ANY(%s) RETURNING doc_id, supersedes", (delete_paths,)
            ).fetchall():
                self.stats["deleted"] += 1
                if supersedes:
                    targets.add(supersedes)

        doc_rows, chunk_rows, acl_rows, stat_rows = [], [], [], []
        for d, kind in kinds.items():
            item = items[d]
            old = existing.get(d)
            if old and old["supersedes"]:
                targets.add(old["supersedes"])
            if item.supersedes:
                targets.add(item.supersedes)
            self.stats[kind] += 1
            if kind == "unchanged":
                if (old["stat_size"], old["stat_mtime_ns"]) != (item.stat_size, item.stat_mtime_ns):
                    stat_rows.append((item.stat_size, item.stat_mtime_ns, d))
                continue
            doc_rows.append((
                d, item.connector, item.path, item.title, item.content_hash, item.acl_hash, item.meta_hash, item.acl,
                item.effective_date, item.supersedes, item.version, item.doc_type, item.stat_size, item.stat_mtime_ns,
            ))
            if kind == "acl_only":
                acl_rows.append((item.acl, d))
            else:
                for n, (text, h) in enumerate(doc_chunks[d]):
                    chunk_rows.append((f"{d}#{n}", d, n, item.title, text, item.title, text, vectors[h], h, item.acl))

        cur.executemany(UPSERT_DOC, doc_rows)
        rechunk = [(d,) for d, k in kinds.items() if k == "changed" or (k == "new" and d in existing)]
        cur.executemany("DELETE FROM chunks WHERE doc_id = %s", rechunk)
        cur.executemany(INSERT_CHUNK, chunk_rows)
        cur.executemany("UPDATE chunks SET acl = %s WHERE doc_id = %s", acl_rows)
        cur.executemany("UPDATE documents SET stat_size = %s, stat_mtime_ns = %s WHERE doc_id = %s", stat_rows)

        ids = sorted(targets | set(items))
        flipped = [r[0] for r in cur.execute(RECOMPUTE_SUPERSEDED, (ids,)).fetchall()]
        for d in flipped:
            kind = kinds.get(d)
            if kind in (None, "unchanged"):
                self.stats["acl_only"] += 1
                if kind == "unchanged":
                    self.stats["unchanged"] -= 1
        cur.execute(SYNC_CHUNK_SUPERSEDED, (ids,))
        record_embedder(self.conn, self.embedder.name)
        self.killer.check("after_upsert_before_cursor")
        if cursors:
            self._set_cursors(cursors)
        self.conn.commit()

    # --- directory ---------------------------------------------------------------------------------
    def _rebuild_members(self) -> None:
        pairs = sorted(self.directory.members())
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM group_members")
            cur.executemany("INSERT INTO group_members (group_id, member_id) VALUES (%s, %s)", pairs)

    def _apply_membership(self, cursor: str | None) -> None:
        if cursor is None:
            position = self.directory.latest_cursor()
            self._rebuild_members()
            self.killer.check("after_upsert_before_cursor")
            self._set_cursors({"directory": position})
            self.conn.commit()
            return
        changes, new_cursor = self.directory.changes_since(cursor)
        if not changes and new_cursor != cursor:
            self._set_cursors({"directory": new_cursor})
            self.conn.commit()
        for i in range(0, len(changes), self.batch):
            part = changes[i : i + self.batch]
            with self.conn.cursor() as cur:
                for ch in part:
                    if ch.op == "add_member":
                        cur.execute(
                            "INSERT INTO group_members (group_id, member_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                            (ch.group, ch.member),
                        )
                    else:
                        cur.execute("DELETE FROM group_members WHERE group_id = %s AND member_id = %s", (ch.group, ch.member))
            self.killer.check("after_upsert_before_cursor")
            done = i + self.batch >= len(changes)
            self._set_cursors({"directory": new_cursor if done else f"{self.directory.prefix}:{part[-1].seq}"})
            self.conn.commit()

    # --- modes -------------------------------------------------------------------------------------
    def run_delta(self) -> None:
        stored = self.stored_cursors()
        self.conn.commit()
        for connector in self.connectors:
            changes, new_cursor = connector.changes_since(stored.get(connector.name))
            last_seq: dict[str, int] = {}
            for ch in changes:
                last_seq[ch.path] = max(ch.seq, last_seq.get(ch.path, ch.seq))
            ordered = sorted(last_seq.items(), key=lambda kv: (kv[1], kv[0]))
            if not ordered and stored.get(connector.name) != new_cursor:
                self._set_cursors({connector.name: new_cursor})
                self.conn.commit()
            for i in range(0, len(ordered), self.batch):
                part = ordered[i : i + self.batch]
                done = i + self.batch >= len(ordered)
                cursor = new_cursor if done else f"{connector.prefix}:{part[-1][1]}"
                self.process_batch(connector, [p for p, _ in part], {connector.name: cursor})
        self._apply_membership(stored.get("directory"))

    def run_reconcile(self) -> None:
        positions = {c.name: c.latest_cursor() for c in self.connectors}
        positions["directory"] = self.directory.latest_cursor()
        for connector in self.connectors:
            stored = {
                path: (size, mtime)
                for path, size, mtime in self.conn.execute(
                    "SELECT path, stat_size, stat_mtime_ns FROM documents WHERE connector = %s", (connector.name,)
                ).fetchall()
            }
            self.conn.commit()
            candidates: list[str] = []
            listed: set[str] = set()
            for ref in connector.list_items():
                listed.add(ref.path)
                if self.full_hash or stored.get(ref.path) != (ref.size, ref.mtime_ns):
                    candidates.append(ref.path)
                else:
                    self.stats["unchanged"] += 1
            candidates.extend(sorted(p for p in stored if p not in listed))
            for i in range(0, len(candidates), self.batch):
                self.process_batch(connector, candidates[i : i + self.batch], None)
        self._rebuild_members()
        self.killer.check("after_upsert_before_cursor")
        self._set_cursors(positions)
        self.conn.commit()


def run(
    source: str | Path | None = None,
    url: str | None = None,
    mode: str = "auto",
    batch: int = 100,
    full_hash: bool = False,
    embedder: str | None = None,
    runs_dir: str | Path | None = None,
    rebuild_embeddings: bool = False,
) -> dict:
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r}")
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc)
    source = Path(source or config.ROOT / "source")
    if not (source / "directory.json").exists():
        raise SystemExit(f"no source tree at {source} (run python -m corpus.generate)")
    emb = get_embedder(embedder)
    with db.connect(url) as conn:
        check_dimension(conn, emb)
        check_embedder(conn, emb.name, rebuild_embeddings)
        ix = Indexer(conn, source, emb, batch=batch, full_hash=full_hash)
        if mode == "auto":
            mode = "delta" if ix.stored_cursors() else "reconcile"
        conn.commit()
        if mode == "reconcile":
            ix.run_reconcile()
        else:
            ix.run_delta()
        lexeme_df = refresh_lexeme_df(conn)
        summary = {
            "mode": mode,
            **ix.stats,
            "seconds": round(time.perf_counter() - t0, 3),
            "cursors": ix.stored_cursors(),
            "git_sha": config.git_sha(),
            "git_dirty": config.git_dirty(),
            "config_hash": config.config_hash(),
            "embedder": emb.name,
            "lexeme_df": lexeme_df,
        }
        conn.execute(
            "INSERT INTO index_runs (started_at, finished_at, mode, stats) VALUES (%s, now(), %s, %s)",
            (started, mode, Jsonb(summary)),
        )
        record_embedder(conn, emb.name)
        conn.commit()
    out_dir = Path(runs_dir or os.environ.get("RAAS_RUNS_DIR") or config.ROOT / "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"index-{started.strftime('%Y%m%dT%H%M%S%fZ')}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m indexer.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=MODES, default="auto")
    ap.add_argument("--source", default=str(config.ROOT / "source"))
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--full-hash", action="store_true", help="reconcile: read and hash every item, ignoring the stat prefilter")
    ap.add_argument("--embedder", default=None, help="hash | fastembed:<model> (default: retrieval.embedding_model)")
    ap.add_argument(
        "--rebuild-embeddings", action="store_true",
        help="drop documents, chunks, cursors and the embedding cache first (required to switch embedders)",
    )
    args = ap.parse_args(argv)
    try:
        summary = run(
            args.source, mode=args.mode, batch=args.batch, full_hash=args.full_hash, embedder=args.embedder,
            rebuild_embeddings=args.rebuild_embeddings,
        )
    except ItemUnreadable as exc:
        raise SystemExit(f"indexer: unreadable source item, batch not committed: {exc}") from exc
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
