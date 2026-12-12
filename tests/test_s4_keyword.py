"""S4, the bounded keyword ranker on an m=32 HNSW index (q8 spec): migration 004 (AC-3), the ranker (AC-4,
AC-5) and the `lexeme_df` refresh (AC-6)."""

from __future__ import annotations

import json
import random
import shutil
from typing import Sequence

import psycopg
import pytest
from psycopg import sql as pgsql

from app import config, db, retrieval
from app.embed import HashEmbedder
from app.principals import effective_principals
from indexer import run as indexer_run
from scripts import attrib_10x as attrib
from scripts.mutate_corpus import delete_doc, inventory
from tests.conftest import INDEX_TABLES, TEST_DB
from tests.sourcegen import make_source
from tests.test_retrieval import QUERIES, RARE_QUERY

M004 = "004_s4_hnsw_m32_lexeme_df"
SCRATCH_DB = TEST_DB + "_m004"


@pytest.fixture
def conn(app_index):
    with db.connect(app_index.url) as c:
        yield c
        c.rollback()


class Recording:
    """A connection that records each (sql, params) it executes."""

    def __init__(self, conn):
        self.conn = conn
        self.statements: list[tuple[str, object]] = []

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        return self.conn.execute(sql, params)


def set_bounded(monkeypatch, enabled: bool) -> None:
    cfg = json.loads(json.dumps(config.load()))
    cfg["retrieval"]["keyword"]["bounded"]["enabled"] = enabled
    monkeypatch.setattr(config, "load", lambda: cfg)


# --- AC-3: migration 004 ------------------------------------------------------------------------------
@pytest.fixture
def scratch_url(db_url):
    url = db.create_database(SCRATCH_DB, drop=True, url=db_url)
    yield url
    with psycopg.connect(db.with_database(db_url, "postgres"), autocommit=True) as conn:
        conn.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                     (SCRATCH_DB,))
        conn.execute(pgsql.SQL("DROP DATABASE IF EXISTS {}").format(pgsql.Identifier(SCRATCH_DB)))


def hnsw_state(url) -> tuple[dict, str, set[str]]:
    """(chunks_embedding's reloptions as a dict, its indexdef, which of the two df tables exist)."""
    with db.connect(url) as conn:
        opts, indexdef = conn.execute(
            "SELECT c.reloptions, pg_get_indexdef(c.oid) FROM pg_class c WHERE c.relname = 'chunks_embedding'"
        ).fetchone()
        tables = {r[0] for r in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename IN ('lexeme_df', 'lexeme_df_total')"
        ).fetchall()}
    return {k: int(v) for k, v in (o.split("=") for o in opts or [])}, indexdef, tables


def assert_migrated(url):
    opts, indexdef, tables = hnsw_state(url)
    assert opts == retrieval.HNSW_OPTIONS
    assert "USING hnsw" in indexdef and "vector_cosine_ops" in indexdef
    assert tables == {"lexeme_df", "lexeme_df_total"}


def test_migration_004_on_empty_db(scratch_url):
    applied = db.migrate(scratch_url)
    assert applied[0] == "001_index" and M004 in applied and applied[-1] == "005_embedding_dim"
    assert_migrated(scratch_url)
    with db.connect(scratch_url) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


def test_migration_004_after_rows(scratch_url, tmp_path, monkeypatch):
    old = tmp_path / "migrations"
    old.mkdir()
    for path in sorted(db.MIGRATIONS.glob("*.sql")):
        if path.stem != M004:
            shutil.copy(path, old / path.name)
    real = db.MIGRATIONS
    monkeypatch.setattr(db, "MIGRATIONS", old)
    assert M004 not in db.migrate(scratch_url)
    assert hnsw_state(scratch_url)[0] == {}
    texts = [f"plover marsh survey {i}" for i in range(30)]
    with db.connect(scratch_url) as conn:
        conn.execute(
            "INSERT INTO documents (doc_id, connector, path, title, content_hash, acl_hash, meta_hash, acl) "
            "VALUES ('TST-1', 'sharepoint', 'test/tst-1.md', 'Field notes', 'x', 'x', 'x', ARRAY['u001'])"
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id, doc_id, n, title, text, tsv, embedding, chunk_hash, acl) "
                "VALUES (%s, 'TST-1', %s, 'Field notes', %s, to_tsvector('english', %s), %s::vector, 'x', ARRAY['u001'])",
                [(f"TST-1#{n}", n, t, t, retrieval._vector_literal(v)) for n, (t, v) in enumerate(zip(texts, HashEmbedder().embed(texts)))],
            )
        conn.commit()
    monkeypatch.setattr(db, "MIGRATIONS", real)
    assert db.migrate(scratch_url) == [M004]
    assert_migrated(scratch_url)
    with db.connect(scratch_url) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(texts)
        assert conn.execute(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = 'chunks_embedding'"
        ).fetchone()[0] is True


# --- AC-4: the bounded lexeme rule ----------------------------------------------------------------------
SHARE, FALLBACK = 0.05, 2


def test_bounded_config_is_q1_frozen():
    assert config.get("retrieval.keyword.bounded") == {
        "enabled": True, "max_df_share": attrib.S3_MAX_DF_SHARE, "fallback_n": attrib.S3_FALLBACK_N,
    }
    assert (SHARE, FALLBACK) == (attrib.S3_MAX_DF_SHARE, attrib.S3_FALLBACK_N)


def rows_of(ndoc: dict[str, int], n_chunks: int | None) -> list[tuple[str, int, int | None]]:
    return [(lx, ndoc[lx], n_chunks) for lx in sorted(ndoc)]


def test_bounded_keeps_lexemes_at_or_below_the_share():
    assert retrieval._bounded_lexemes(rows_of({"a": 5, "b": 6, "c": 50, "d": 0}, 100), SHARE, FALLBACK) == ["a", "d"]


def test_bounded_fallback_is_the_rarest_by_ndoc_then_lexeme():
    ndoc = {"alpha": 10, "beta": 7, "delta": 7, "gamma": 9}
    assert retrieval._bounded_lexemes(rows_of(ndoc, 100), SHARE, FALLBACK) == ["beta", "delta"]
    assert retrieval._bounded_lexemes(rows_of({"b": 9, "a": 9, "c": 9}, 100), SHARE, FALLBACK) == ["a", "b"]
    assert retrieval._bounded_lexemes(rows_of({"only": 90}, 100), SHARE, FALLBACK) == ["only"]


def test_bounded_keeps_a_lexeme_absent_from_lexeme_df():
    assert retrieval._bounded_lexemes(rows_of({"common": 90, "unseen": 0}, 100), SHARE, FALLBACK) == ["unseen"]


@pytest.mark.parametrize("n_chunks", [None, 0])
def test_bounded_unknown_or_zero_total_keeps_every_lexeme(n_chunks):
    ndoc = {"common": 90, "mid": 40, "unseen": 0}
    assert retrieval._bounded_lexemes(rows_of(ndoc, n_chunks), SHARE, FALLBACK) == ["common", "mid", "unseen"]


def test_bounded_empty_table_keeps_every_lexeme():
    """An empty `lexeme_df` gives ndoc 0 for every lexeme, so all are kept; no lexemes gives no query."""
    assert retrieval._bounded_lexemes(rows_of({"common": 0, "mid": 0}, 100), SHARE, FALLBACK) == ["common", "mid"]
    assert retrieval._bounded_lexemes([], SHARE, FALLBACK) == []


def test_bounded_s3_property_matches_q1_s3_lexemes():
    rng = random.Random(8)
    vocab = [f"w{i:02d}" for i in range(40)]
    fallbacks = ties = 0
    for i in range(1000):
        n_chunks = rng.randint(1, 2000)
        lexemes = sorted(rng.sample(vocab, rng.randint(0, 8)))
        at_share = n_chunks // 20
        df = {lx: rng.randint(0, n_chunks) for lx in rng.sample(vocab, rng.randint(0, len(vocab)))}
        for lx in lexemes:
            if i % 3 == 0:
                df[lx] = at_share + 1 + rng.randint(0, 3)
            elif rng.random() < 0.3:
                df[lx] = rng.choice([at_share, rng.randint(0, 3)])
        rows = [(lx, df.get(lx, 0), n_chunks) for lx in lexemes]
        got = retrieval._bounded_lexemes(rows, SHARE, FALLBACK)
        assert got == attrib.s3_lexemes(lexemes, df, n_chunks), (lexemes, df, n_chunks)
        if lexemes and not any(df.get(lx, 0) <= SHARE * n_chunks for lx in lexemes):
            fallbacks += 1
            ties += len({df.get(lx, 0) for lx in lexemes}) < len(lexemes)
    assert fallbacks >= 50 and ties >= 10, (fallbacks, ties)


EXAMPLE_QUESTION = "EDI gateway status 214"


def set_df(conn, ndoc: dict[str, int], n_chunks: int | None) -> None:
    conn.execute("DELETE FROM lexeme_df")
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO lexeme_df (lexeme, ndoc) VALUES (%s, %s)", list(ndoc.items()))
    conn.execute("DELETE FROM lexeme_df_total")
    if n_chunks is not None:
        conn.execute("INSERT INTO lexeme_df_total (n_chunks) VALUES (%s)", (n_chunks,))


def ranker_tsquery(conn, query: str) -> str | None:
    rec = Recording(conn)
    retrieval._keyword_ranker(rec, ["u001"], query, 40, True, True)
    return rec.statements[1][1]["tsq"] if len(rec.statements) == 2 else None


def test_bounded_ranker_example_from_the_spec(conn):
    """Spec §5 "Ranker unit case", through BOUNDED_LEXEMES_SQL on a table holding the example's df."""
    with conn.transaction(force_rollback=True):
        set_df(conn, {"edi": 900, "gateway": 120, "status": 3000, "214": 4}, 15881)
        rows = conn.execute(retrieval.BOUNDED_LEXEMES_SQL, (EXAMPLE_QUESTION,)).fetchall()
        assert rows == [("214", 4, 15881), ("edi", 900, 15881), ("gateway", 120, 15881), ("status", 3000, 15881)]
        assert retrieval._bounded_lexemes(rows, SHARE, FALLBACK) == ["214", "gateway"]
        assert ranker_tsquery(conn, EXAMPLE_QUESTION) == "'214' | 'gateway'"
        set_df(conn, {"edi": 900, "gateway": 1200, "status": 3000, "214": 800}, 15881)
        assert ranker_tsquery(conn, EXAMPLE_QUESTION) == "'214' | 'edi'"
        set_df(conn, {"edi": 900, "gateway": 1200, "status": 3000, "214": 800}, None)
        assert ranker_tsquery(conn, EXAMPLE_QUESTION) == "'214' | 'edi' | 'gateway' | 'status'"


# --- AC-5: the ranker switch ----------------------------------------------------------------------------
# f9092eb's keyword path, copied verbatim from app/retrieval.py (the flag-off reference).
F9092EB_KEYWORD_SQL = """
SELECT chunk_id, rank FROM (
    SELECT chunks.chunk_id, ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) AS rank
    FROM chunks
    WHERE chunks.tsv @@ %(tsq)s::tsquery AND {where}
    ORDER BY ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) DESC, chunks.chunk_id
    LIMIT %(candidates)s
) cand
ORDER BY rank DESC, chunk_id
"""

F9092EB_LEXEMES_SQL = "SELECT array(SELECT lexeme FROM unnest(to_tsvector('english', %s)) ORDER BY lexeme)"


def f9092eb_acl_where(principals: Sequence[str], exclude_superseded: bool) -> tuple[str, dict]:
    """The one permission predicate both rankers use, with its parameters."""
    return (
        "chunks.acl && %(principals)s::text[] AND (NOT %(excl)s OR NOT chunks.superseded)",
        {"principals": list(principals), "excl": bool(exclude_superseded)},
    )


def f9092eb_where(principals: Sequence[str], exclude_superseded: bool, acl_filter: bool) -> tuple[str, dict]:
    if acl_filter:
        return f9092eb_acl_where(principals, exclude_superseded)
    return "(NOT %(excl)s OR NOT chunks.superseded)", {"excl": bool(exclude_superseded)}


def f9092eb_tsquery(conn, query: str) -> str | None:
    """An OR of the question's english lexemes, each quoted, so no tsquery syntax comes from user text."""
    lexemes = conn.execute(F9092EB_LEXEMES_SQL, (query,)).fetchone()[0]
    if not lexemes:
        return None
    return " | ".join("'" + lx.replace("\\", "\\\\").replace("'", "''") + "'" for lx in lexemes)


def f9092eb_keyword_ranker(conn, principals, query, candidates, exclude_superseded, acl_filter) -> list[str]:
    tsq = f9092eb_tsquery(conn, query)
    if tsq is None:
        return []
    where, params = f9092eb_where(principals, exclude_superseded, acl_filter)
    params = {**params, "tsq": tsq, "candidates": int(candidates)}
    return [r[0] for r in conn.execute(F9092EB_KEYWORD_SQL.format(where=where), params).fetchall()]


def principal_sets(conn) -> list[list[str]]:
    sets = [effective_principals(conn, "u001"), effective_principals(conn, "u005")]
    assert sets[0] != sets[1]
    return sets


def test_keyword_ranker_flag_on_issues_two_statements_with_the_acl(conn):
    assert config.get("retrieval.keyword.bounded.enabled") is True
    for principals in principal_sets(conn):
        for query in QUERIES + [RARE_QUERY]:
            rec = Recording(conn)
            retrieval._keyword_ranker(rec, principals, query, 40, True, True)
            where, acl = retrieval._where(principals, True, True)
            assert [sql for sql, _ in rec.statements] == [
                retrieval.BOUNDED_LEXEMES_SQL, retrieval.KEYWORD_SQL.format(where=where),
            ], query
            assert rec.statements[0][1] == (query,)
            assert where in rec.statements[1][0] and "chunks.acl &&" in rec.statements[1][0]
            assert {k: rec.statements[1][1][k] for k in acl} == acl


def test_keyword_ranker_flag_off_equals_f9092eb(conn, monkeypatch):
    set_bounded(monkeypatch, False)
    found = 0
    for principals in principal_sets(conn):
        for query in QUERIES + [RARE_QUERY]:
            ours, ref = Recording(conn), Recording(conn)
            ids = retrieval._keyword_ranker(ours, principals, query, 40, True, True)
            assert ids == f9092eb_keyword_ranker(ref, principals, query, 40, True, True), query
            assert ours.statements == ref.statements, query
            found += len(ids)
    assert found > 0


def test_keyword_ranker_missing_lexeme_df_raises(conn):
    with pytest.raises(psycopg.errors.UndefinedTable):
        with conn.transaction(force_rollback=True):
            conn.execute("DROP TABLE lexeme_df")
            retrieval._keyword_ranker(conn, ["u001"], QUERIES[0], 40, True, True)


# --- AC-6: the lexeme_df refresh ------------------------------------------------------------------------
def index_run(src, url, tmp_path, **kw) -> dict:
    return indexer_run.run(src, url, embedder="hash", runs_dir=tmp_path / "runs", **kw)


def df_state(url) -> dict:
    with db.connect(url) as c:
        return {
            "table": sorted(c.execute("SELECT lexeme, ndoc FROM lexeme_df").fetchall()),
            "ts_stat": sorted(c.execute("SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')").fetchall()),
            "total": c.execute("SELECT n_chunks FROM lexeme_df_total").fetchall(),
            "n_chunks": c.execute("SELECT count(*) FROM chunks").fetchone()[0],
            "n_runs": c.execute("SELECT count(*) FROM index_runs").fetchone()[0],
        }


def delete_first_doc(src) -> None:
    d = inventory(src)[0]
    delete_doc(src, d["connector"], d["path"])


def test_lexeme_df_equals_ts_stat_after_a_run_and_a_delta_delete(clean_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    first = index_run(src, clean_db, tmp_path)
    one = df_state(clean_db)
    assert one["table"] and one["table"] == one["ts_stat"] and one["total"] == [(one["n_chunks"],)]
    assert {k: first["lexeme_df"][k] for k in ("n_lexemes", "n_chunks")} == {
        "n_lexemes": len(one["table"]), "n_chunks": one["n_chunks"]}
    assert first["lexeme_df"]["seconds"] >= 0

    delete_first_doc(src)
    second = index_run(src, clean_db, tmp_path)
    assert second["mode"] == "delta" and second["deleted"] == 1
    two = df_state(clean_db)
    assert two["table"] == two["ts_stat"] != one["table"]
    assert two["total"] == [(two["n_chunks"],)] and two["n_chunks"] < one["n_chunks"]
    with db.connect(clean_db) as c:
        stats = [r[0] for r in c.execute("SELECT stats->'lexeme_df' FROM index_runs ORDER BY run_id").fetchall()]
        run_xmin = c.execute("SELECT xmin::text FROM index_runs ORDER BY run_id DESC LIMIT 1").fetchone()[0]
        df_xmins = {r[0] for r in c.execute(
            "SELECT xmin::text FROM lexeme_df UNION SELECT xmin::text FROM lexeme_df_total").fetchall()}
    assert stats == [first["lexeme_df"], second["lexeme_df"]]
    assert df_xmins == {run_xmin}, "the refresh commits in the index_runs row's transaction"


def test_lexeme_df_refresh_failure_before_commit_keeps_the_old_df(clean_db, tmp_path, monkeypatch):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    index_run(src, clean_db, tmp_path)
    old = df_state(clean_db)
    real = indexer_run.refresh_lexeme_df

    def refresh_then_fail(conn):
        real(conn)
        raise RuntimeError("injected before the commit")

    monkeypatch.setattr(indexer_run, "refresh_lexeme_df", refresh_then_fail)
    delete_first_doc(src)
    with pytest.raises(RuntimeError, match="injected"):
        index_run(src, clean_db, tmp_path)
    now = df_state(clean_db)
    assert now["n_chunks"] < old["n_chunks"], "the run's batches committed"
    assert (now["table"], now["total"], now["n_runs"]) == (old["table"], old["total"], old["n_runs"])
    assert now["table"] != now["ts_stat"]


def test_refresh_lexeme_df_deletes_and_never_truncates(clean_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    index_run(src, clean_db, tmp_path)
    with db.connect(clean_db) as c:
        rec = Recording(c)
        out = indexer_run.refresh_lexeme_df(rec)
        c.rollback()
    sqls = [" ".join(sql.split()) for sql, _ in rec.statements]
    assert sqls[0] == "DELETE FROM lexeme_df"
    assert not any("TRUNCATE" in s.upper() for s in sqls)
    assert set(out) == {"n_lexemes", "n_chunks", "seconds"} and out["n_lexemes"] > 0


def test_lexeme_df_tables_are_index_tables():
    assert {"lexeme_df", "lexeme_df_total"} <= set(INDEX_TABLES)
