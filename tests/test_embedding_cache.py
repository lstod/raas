"""AC-15: export the embedding cache, import it into an empty database, and a full build embeds nothing."""

import numpy as np
import pytest

from app import db
from indexer.fingerprint import index_fingerprint
from indexer.run import run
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
    assert data["embedding"].shape == (first["chunks_embedded"], 384)

    assert import_cache(path, empty_db) == first["chunks_embedded"]
    assert import_cache(path, empty_db) == 0  # idempotent
    with db.connect(clean_db) as a, db.connect(empty_db) as b:
        q = "SELECT chunk_hash, embedding FROM embedding_cache ORDER BY chunk_hash"
        rows_a, rows_b = a.execute(q).fetchall(), b.execute(q).fetchall()
    assert [h for h, _ in rows_a] == [h for h, _ in rows_b]
    assert all(np.array_equal(as_array(va), as_array(vb)) for (_, va), (_, vb) in zip(rows_a, rows_b))

    second = run(src, empty_db, embedder="hash", runs_dir=tmp_path / "runs")
    assert second["new"] == first["new"]
    assert second["chunks_embedded"] == 0
    assert second["cache_hits"] == first["chunks_embedded"]
    with db.connect(clean_db) as a, db.connect(empty_db) as b:
        assert index_fingerprint(a) == index_fingerprint(b)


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
