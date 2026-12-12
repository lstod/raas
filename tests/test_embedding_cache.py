"""AC-15: export the embedding cache, import it into an empty database, and a full build embeds nothing."""

import numpy as np
import pytest

from app import db, embed
from indexer.fingerprint import index_fingerprint
from indexer.run import record_embedder, recorded_embedder, run
from scripts.embedding_cache import as_array, export_cache, import_cache
from tests.conftest import INDEX_TABLES
from tests.sourcegen import make_source


@pytest.fixture(scope="module")
def empty_db_url(db_url):
    url = db.create_database("raas_test_cache", drop=True)
    db.migrate(url)
    return url


@pytest.fixture
def empty_db(empty_db_url):
    with db.connect(empty_db_url) as conn:
        conn.execute("TRUNCATE " + ", ".join(INDEX_TABLES) + " RESTART IDENTITY CASCADE")
        conn.commit()
    return empty_db_url


def test_export_import_then_full_build_embeds_zero(clean_db, empty_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=10, n_gcs=5)
    first = run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    path = tmp_path / "embeddings.npz"
    assert export_cache(path, clean_db) == first["chunks_embedded"] > 0
    data = np.load(path)
    assert data["embedding"].shape == (first["chunks_embedded"], embed.embedding_dim("hash"))
    assert str(data["embedder"]) == "hash"

    assert import_cache(path, empty_db) == first["chunks_embedded"]
    assert import_cache(path, empty_db) == 0  # idempotent
    with db.connect(empty_db) as conn:
        assert recorded_embedder(conn) == "hash"
    with db.connect(clean_db) as a, db.connect(empty_db) as b:
        q = "SELECT chunk_hash, embedding FROM embedding_cache ORDER BY chunk_hash"
        rows_a, rows_b = a.execute(q).fetchall(), b.execute(q).fetchall()
    assert [h for h, _ in rows_a] == [h for h, _ in rows_b]
    assert all(np.array_equal(as_array(va), as_array(vb)) for (_, va), (_, vb) in zip(rows_a, rows_b))

    second = run(src, empty_db, embedder="hash", runs_dir=tmp_path / "runs")
    assert second["mode"] == "reconcile"
    assert second["new"] == first["new"]
    assert second["chunks_embedded"] == 0
    assert second["cache_hits"] == first["chunks_embedded"]
    with db.connect(clean_db) as a, db.connect(empty_db) as b:
        assert index_fingerprint(a) == index_fingerprint(b)


def relabel(path, out, embedder=None):
    """Copy an exported file with another embedder name, or with none (a file from before names were stored)."""
    data = np.load(path)
    named = {"embedder": np.array(embedder)} if embedder else {}
    np.savez_compressed(out, chunk_hash=data["chunk_hash"], embedding=data["embedding"], **named)
    return out


def count(url, sql="SELECT count(*) FROM embedding_cache"):
    with db.connect(url) as conn:
        return conn.execute(sql).fetchone()[0]


def test_import_records_the_embedder_and_refuses_a_different_one(clean_db, empty_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=6, n_gcs=3)
    run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    export_cache(tmp_path / "e.npz", clean_db)
    other = relabel(tmp_path / "e.npz", tmp_path / "other.npz", "other-test")

    rows = count(clean_db)
    for url in (clean_db, empty_db):  # 'hash' recorded, or nothing: the configured embedder refuses it first
        with pytest.raises(SystemExit, match="'other-test'.*configured embedder is 'hash'"):
            import_cache(other, url)
    assert count(clean_db) == rows and count(empty_db) == 0
    with db.connect(clean_db) as conn:
        assert recorded_embedder(conn) == "hash"
    with db.connect(empty_db) as conn:
        assert recorded_embedder(conn) is None
        record_embedder(conn, "other-test")
        conn.commit()

    with pytest.raises(SystemExit, match="'hash'.*records embedder 'other-test'"):
        import_cache(tmp_path / "e.npz", empty_db)
    assert count(empty_db) == 0
    with pytest.raises(SystemExit, match="'other-test'.*--rebuild-embeddings"):
        run(src, empty_db, embedder="hash", runs_dir=tmp_path / "runs")
    assert count(empty_db, "SELECT count(*) FROM documents") == 0


def test_unnamed_file_needs_an_explicit_embedder(clean_db, empty_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=6, n_gcs=3)
    first = run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    export_cache(tmp_path / "e.npz", clean_db)
    legacy = relabel(tmp_path / "e.npz", tmp_path / "legacy.npz")
    assert "embedder" not in np.load(legacy).files

    for url in (empty_db, clean_db):  # nothing recorded, or 'hash' recorded
        with pytest.raises(SystemExit, match="does not name its embedder.*--embedder"):
            import_cache(legacy, url)
    with pytest.raises(SystemExit, match="'other-test'.*configured embedder is 'hash'"):
        import_cache(legacy, clean_db, embedder="other-test")
    with pytest.raises(SystemExit, match="'hash' vectors, not --embedder 'other-test'"):
        import_cache(tmp_path / "e.npz", empty_db, embedder="other-test")
    assert count(empty_db) == 0
    with db.connect(empty_db) as conn:
        assert recorded_embedder(conn) is None

    assert import_cache(legacy, empty_db, embedder="hash") == first["chunks_embedded"]
    with db.connect(empty_db) as conn:
        assert recorded_embedder(conn) == "hash"
    second = run(src, empty_db, embedder="hash", runs_dir=tmp_path / "runs")
    assert second["mode"] == "reconcile" and second["chunks_embedded"] == 0


def test_export_needs_a_recorded_or_explicit_embedder(clean_db, empty_db, tmp_path):
    with pytest.raises(SystemExit, match="records no embedder.*--embedder"):
        export_cache(tmp_path / "none.npz", empty_db)
    assert not (tmp_path / "none.npz").exists()
    assert export_cache(tmp_path / "named.npz", empty_db, embedder="hash") == 0
    assert str(np.load(tmp_path / "named.npz")["embedder"]) == "hash"

    src = tmp_path / "source"
    make_source(src, n_sharepoint=4, n_gcs=2)
    run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    with pytest.raises(SystemExit, match="records embedder 'hash', not --embedder 'other-test'"):
        export_cache(tmp_path / "x.npz", clean_db, embedder="other-test")


def test_cli_round_trip(clean_db, tmp_path, monkeypatch):
    from scripts import embedding_cache

    src = tmp_path / "source"
    make_source(src, n_sharepoint=4, n_gcs=2)
    run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    monkeypatch.setenv("DATABASE_URL", clean_db)
    path = tmp_path / "c.npz"
    assert embedding_cache.main(["export", "--path", str(path)]) == 0
    assert embedding_cache.main(["import", "--path", str(path)]) == 0
    assert path.exists()
    legacy = relabel(path, tmp_path / "legacy.npz")
    with pytest.raises(SystemExit, match="--embedder"):
        embedding_cache.main(["import", "--path", str(legacy)])
    assert embedding_cache.main(["import", "--path", str(legacy), "--embedder", "hash"]) == 0
