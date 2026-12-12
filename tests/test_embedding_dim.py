"""The embedding dimension from the model, migration 005, the dimension guards, the cache key and the query
prefix (r3 spec §4 "The embedder change"; AC-3 to AC-7)."""

from __future__ import annotations

import json
import shutil

import fastembed
import numpy as np
import psycopg
import pytest
from fastembed.common.model_management import ModelManagement
from psycopg import sql as pgsql

from app import db, embed, retrieval
from app import second_hop as sh
from indexer import run as indexer_run
from indexer.run import recorded_embedder, run
from scripts import embedding_cache
from scripts.embedding_cache import export_cache, import_cache
from tests.conftest import TEST_DB
from tests.sourcegen import make_source
from tests.test_s4_keyword import hnsw_state

BGE = "fastembed:BAAI/bge-base-en-v1.5"
MINILM = "fastembed:sentence-transformers/all-MiniLM-L6-v2"
PREFIX = "Represent this sentence for searching relevant passages: "
M005 = "005_embedding_dim"
SCRATCH_DB = TEST_DB + "_dim"
DB_768 = TEST_DB + "_dim768"


def drop_database(admin_url: str, name: str) -> None:
    with psycopg.connect(db.with_database(admin_url, "postgres"), autocommit=True) as conn:
        conn.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                     (name,))
        conn.execute(pgsql.SQL("DROP DATABASE IF EXISTS {}").format(pgsql.Identifier(name)))


@pytest.fixture
def no_download(monkeypatch):
    def _refuse(*a, **kw):
        raise AssertionError("no test may download a model")
    monkeypatch.setattr(ModelManagement, "download_model", classmethod(_refuse))


# --- AC-3: the dimension comes from the model, with no download ------------------------------------------------
def test_embedding_dim_from_the_model_list_without_download(no_download, monkeypatch):
    assert embed.embedding_dim("hash") == embed.HASH_DIM == 384
    assert embed.embedding_dim(MINILM) == 384
    assert embed.embedding_dim(BGE) == 768
    assert embed.embedding_dim() == 384                              # the test session's RAAS_EMBEDDING_MODEL=hash
    monkeypatch.delenv("RAAS_EMBEDDING_MODEL")
    assert embed.embedder_name() == BGE and embed.embedding_dim() == 768
    with pytest.raises(ValueError, match="unknown embedding model"):
        embed.embedding_dim("other-test")


def test_hash_embedder_dim():
    emb = embed.HashEmbedder()
    assert emb.dim == embed.HASH_DIM and emb.embed(["freight invoice"])[0].shape == (embed.HASH_DIM,)


# --- AC-4: migration 005 ---------------------------------------------------------------------------------------
@pytest.fixture
def scratch_url(db_url):
    url = db.create_database(SCRATCH_DB, drop=True, url=db_url)
    yield url
    drop_database(db_url, SCRATCH_DB)


def column_dims(url) -> dict[str, int]:
    with db.connect(url) as conn:
        return dict(conn.execute(
            "SELECT attrelid::regclass::text, atttypmod FROM pg_attribute WHERE attname = 'embedding' "
            "AND attrelid IN ('chunks'::regclass, 'embedding_cache'::regclass)"
        ).fetchall())


def versions(url) -> list[str]:
    with db.connect(url) as conn:
        return [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]


def migrate_before_005(url, tmp_path, monkeypatch) -> None:
    old = tmp_path / "migrations"
    old.mkdir()
    for path in sorted(db.MIGRATIONS.glob("*.sql")):
        if path.stem != M005:
            shutil.copy(path, old / path.name)
    real = db.MIGRATIONS
    monkeypatch.setattr(db, "MIGRATIONS", old)
    assert M005 not in db.migrate(url)
    monkeypatch.setattr(db, "MIGRATIONS", real)


def add_row(url, table: str, dim: int = 384) -> None:
    vec = retrieval._vector_literal(np.ones(dim, dtype=np.float32) / np.sqrt(dim))
    with db.connect(url) as conn:
        if table == "embedding_cache":
            conn.execute("INSERT INTO embedding_cache (chunk_hash, embedding) VALUES ('x', %s::vector)", (vec,))
        else:
            conn.execute(
                "INSERT INTO documents (doc_id, connector, path, title, content_hash, acl_hash, meta_hash, acl) "
                "VALUES ('TST-1', 'sharepoint', 'test/tst-1.md', 'Field notes', 'x', 'x', 'x', ARRAY['u001'])"
            )
            conn.execute(
                "INSERT INTO chunks (chunk_id, doc_id, n, title, text, tsv, embedding, chunk_hash, acl) VALUES "
                "('TST-1#0', 'TST-1', 0, 'Field notes', 'plover', to_tsvector('english', 'plover'), %s::vector, 'x', "
                "ARRAY['u001'])", (vec,),
            )
        conn.commit()


def test_migrate_fresh_database_at_768(scratch_url):
    applied = db.migrate(scratch_url, embedding_dim=768)
    assert applied[0] == "001_index" and applied[-1] == M005
    assert column_dims(scratch_url) == {"chunks": 768, "embedding_cache": 768}
    opts, indexdef, _ = hnsw_state(scratch_url)
    assert opts == retrieval.HNSW_OPTIONS == {"m": 32, "ef_construction": 200}
    assert "USING hnsw" in indexdef and "vector_cosine_ops" in indexdef
    with db.connect(scratch_url) as conn:
        assert db.embedding_column_dim(conn) == 768


def test_migrate_with_the_configured_embedder(scratch_url, monkeypatch):
    monkeypatch.setenv("RAAS_EMBEDDING_MODEL", "hash")
    assert db.migrate(scratch_url)[-1] == M005
    assert column_dims(scratch_url) == {"chunks": 384, "embedding_cache": 384}
    assert db.migrate(scratch_url, embedding_dim=768) == []             # 005 runs once


def test_migrate_configured_bge_gives_768(scratch_url, monkeypatch, no_download):
    monkeypatch.delenv("RAAS_EMBEDDING_MODEL")
    db.migrate(scratch_url)
    assert column_dims(scratch_url) == {"chunks": 768, "embedding_cache": 768}


def test_migrate_same_dimension_is_a_no_op(scratch_url, tmp_path, monkeypatch):
    migrate_before_005(scratch_url, tmp_path, monkeypatch)
    add_row(scratch_url, "embedding_cache")
    before = hnsw_state(scratch_url)
    assert db.migrate(scratch_url, embedding_dim=384) == [M005]
    assert hnsw_state(scratch_url) == before and column_dims(scratch_url) == {"chunks": 384, "embedding_cache": 384}
    with db.connect(scratch_url) as conn:
        assert conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0] == 1


@pytest.mark.parametrize("table", ["embedding_cache", "chunks"])
def test_migrate_populated_database_of_another_dimension_raises(scratch_url, tmp_path, monkeypatch, table):
    migrate_before_005(scratch_url, tmp_path, monkeypatch)
    add_row(scratch_url, table)
    with pytest.raises(psycopg.errors.RaiseException, match=r"vector\(384\).*vector\(768\).*scripts\.fresh_db"):
        db.migrate(scratch_url, embedding_dim=768)
    assert M005 not in versions(scratch_url)
    assert column_dims(scratch_url) == {"chunks": 384, "embedding_cache": 384}


@pytest.mark.parametrize("dim", [0, 2001, "768", 768.0, True])
def test_migrate_refuses_a_dimension_outside_hnsw_limits(scratch_url, dim):
    with pytest.raises(ValueError, match=r"1\.\.2000"):
        db.migrate(scratch_url, embedding_dim=dim)
    assert db.migrate(scratch_url, embedding_dim=384)[0] == "001_index"  # the refused run recorded nothing


# --- AC-5: the dimension guards --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def url_768(db_url):
    url = db.create_database(DB_768, drop=True, url=db_url)
    db.migrate(url, embedding_dim=768)
    yield url
    drop_database(db_url, DB_768)


def cache_file(path, embedder: str | None, width: int, n: int = 3):
    named = {"embedder": np.array(embedder)} if embedder else {}
    vectors = np.ones((n, width), np.float32) / np.sqrt(width)
    np.savez_compressed(path, chunk_hash=np.array([f"{i:064x}" for i in range(n)], dtype="U64"), embedding=vectors,
                        **named)
    return path


def state(url) -> tuple[int, str | None]:
    with db.connect(url) as conn:
        return conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0], recorded_embedder(conn)


def test_indexer_guard_refuses_a_column_of_another_dimension(url_768, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=2, n_gcs=1)
    with pytest.raises(SystemExit, match=r"vector\(768\).*'hash' makes 384-dimension.*scripts\.fresh_db"):
        run(src, url_768, embedder="hash", runs_dir=tmp_path / "runs")
    with pytest.raises(SystemExit, match=r"vector\(768\).*384"):
        run(src, url_768, embedder="hash", runs_dir=tmp_path / "runs", rebuild_embeddings=True)
    with db.connect(url_768) as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        assert recorded_embedder(conn) is None


def test_import_guard_refuses_a_file_of_another_width_than_the_column(url_768, tmp_path):
    path = cache_file(tmp_path / "hash.npz", "hash", 384)
    with pytest.raises(SystemExit, match=r"384-dimension.*vector\(768\)"):
        import_cache(path, url_768)
    assert state(url_768) == (0, None)


def test_export_guard_refuses_an_embedder_of_another_width_than_the_column(url_768, tmp_path):
    with pytest.raises(SystemExit, match=r"vector\(768\).*'hash' makes 384-dimension"):
        export_cache(tmp_path / "x.npz", url_768, embedder="hash")
    assert not (tmp_path / "x.npz").exists()


def test_export_of_an_empty_cache_has_the_column_width(clean_db, tmp_path):
    assert export_cache(tmp_path / "e.npz", clean_db, embedder="hash") == 0
    assert np.load(tmp_path / "e.npz")["embedding"].shape == (0, 384)


# --- AC-6: the cache is keyed by the configured embedder and width ---------------------------------------------
@pytest.fixture
def cli_db(clean_db, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", clean_db)
    return clean_db


def test_import_mismatch_embedder_refused_without_the_flag(cli_db, tmp_path):
    path = cache_file(tmp_path / "minilm.npz", MINILM, 384)
    with pytest.raises(SystemExit, match=f"'{MINILM}' vectors but the configured embedder is 'hash'") as exc:
        embedding_cache.main(["import", "--path", str(path)])
    assert exc.value.code not in (0, None)
    assert state(cli_db) == (0, None)


def test_import_mismatch_width_refused_without_the_flag(cli_db, tmp_path):
    path = cache_file(tmp_path / "wide.npz", "hash", 768)
    with pytest.raises(SystemExit, match="768-dimension vectors but the configured embedder 'hash' makes 384") as exc:
        embedding_cache.main(["import", "--path", str(path)])
    assert exc.value.code not in (0, None)
    assert state(cli_db) == (0, None)


@pytest.mark.parametrize(("embedder", "width", "skipped"), [(MINILM, 384, "embedder_mismatch"),
                                                             (BGE, 768, "embedder_mismatch"),
                                                             ("hash", 768, "dim_mismatch")])
def test_import_mismatch_skipped_with_the_flag(cli_db, tmp_path, capsys, embedder, width, skipped):
    path = cache_file(tmp_path / "c.npz", embedder, width)
    assert embedding_cache.main(["import", "--path", str(path), "--skip-mismatched"]) == 0
    assert json.loads(capsys.readouterr().out) == {"imported": 0, "skipped": skipped, "file_embedder": embedder,
                                                   "configured": "hash", "path": str(path)}
    assert state(cli_db) == (0, None)


def test_import_mismatch_flag_keeps_other_refusals(cli_db, tmp_path):
    legacy = cache_file(tmp_path / "legacy.npz", None, 384)
    with pytest.raises(SystemExit, match="does not name its embedder"):
        embedding_cache.main(["import", "--path", str(legacy), "--skip-mismatched"])
    path = cache_file(tmp_path / "hash.npz", "hash", 384)
    assert embedding_cache.main(["import", "--path", str(path), "--skip-mismatched"]) == 0
    assert state(cli_db) == (3, "hash")


# --- AC-7: the query prefix ------------------------------------------------------------------------------------
class FakeTextEmbedding:
    """Stands in for fastembed's model: records every input, returns unit vectors of the model's width."""

    inputs: list[str] = []
    get_embedding_size = staticmethod(fastembed.TextEmbedding.get_embedding_size)

    def __init__(self, model: str):
        self.width = self.get_embedding_size(model)

    def embed(self, texts, batch_size=32):
        FakeTextEmbedding.inputs.extend(texts)
        return [np.ones(self.width, np.float32) / np.sqrt(self.width) for _ in texts]


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(FakeTextEmbedding, "inputs", [])
    embed.get_embedder.cache_clear()
    yield FakeTextEmbedding
    embed.get_embedder.cache_clear()


def test_query_prefix_is_the_literal():
    assert embed.QUERY_PREFIX == {BGE: PREFIX} and PREFIX.endswith("passages: ")


def test_embed_query_prepends_the_prefix_for_bge(fake_model, monkeypatch, no_download):
    monkeypatch.setenv("RAAS_EMBEDDING_MODEL", BGE)
    vec = embed.embed_query("who approves freight invoices?")
    assert fake_model.inputs == [PREFIX + "who approves freight invoices?"]
    assert vec.shape == (768,) and embed.get_embedder().dim == 768
    embed.get_embedder().embed(["a passage"])
    assert fake_model.inputs[-1] == "a passage"


def test_embed_query_adds_nothing_for_minilm_and_hash(fake_model, monkeypatch, no_download):
    monkeypatch.setenv("RAAS_EMBEDDING_MODEL", MINILM)
    assert embed.embed_query("who approves freight invoices?").shape == (384,)
    assert fake_model.inputs == ["who approves freight invoices?"]
    monkeypatch.setenv("RAAS_EMBEDDING_MODEL", "hash")
    embed.get_embedder.cache_clear()
    q = "who approves freight invoices?"
    assert np.array_equal(embed.embed_query(q), embed.HashEmbedder().embed([q])[0])


def test_embed_query_uses_an_explicit_embedder(monkeypatch):
    class Recording(embed.HashEmbedder):
        def __init__(self, name):
            self.name, self.inputs = name, []

        def embed(self, texts):
            self.inputs.extend(texts)
            return super().embed(texts)

    def _refuse(name=None):
        raise AssertionError("an explicit embedder must not be resolved again")
    monkeypatch.setattr(embed, "get_embedder", _refuse)
    bge, hashed = Recording(BGE), Recording("hash")
    assert embed.embed_query("who approves freight invoices?", bge).shape == (embed.HASH_DIM,)
    assert bge.inputs == [PREFIX + "who approves freight invoices?"]
    embed.embed_query("who approves freight invoices?", hashed)
    assert hashed.inputs == ["who approves freight invoices?"]


def test_query_both_hops_of_second_hop_search_reach_embed_query(app_index, hash_query_embedder, monkeypatch):
    queries = []
    real = embed.embed_query

    def spy(text, embedder=None):
        queries.append(text)
        return real(text, embedder)
    monkeypatch.setattr(embed, "embed_query", spy)
    monkeypatch.setattr(sh, "extract", lambda question, hits: ["Velmont Group"])
    question = "Who approves the quarterly freight budget?"
    with db.connect(app_index.url) as conn:
        res = sh.search("u003", question, mode="hybrid", conn=conn, source_dir=str(app_index.source), enabled=True)
        conn.rollback()
    assert res.fired and queries == [question, "Velmont Group"]


def test_query_prefix_never_reaches_passages(clean_db, tmp_path, monkeypatch):
    texts: list[str] = []

    class BgeNamedHash(embed.HashEmbedder):
        name = BGE

        def embed(self, batch):
            texts.extend(batch)
            return super().embed(batch)
    monkeypatch.setattr(indexer_run, "get_embedder", lambda name=None: BgeNamedHash())
    src = tmp_path / "source"
    make_source(src, n_sharepoint=3, n_gcs=2)
    summary = run(src, clean_db, runs_dir=tmp_path / "runs")
    assert summary["chunks_embedded"] == len(texts) > 0
    assert not any(PREFIX in t for t in texts)
