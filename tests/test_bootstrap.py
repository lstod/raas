import numpy as np

from app import config, db
from app.embed import DIM, HashEmbedder


def test_migrations_create_index_tables(clean_db):
    with db.connect(clean_db) as conn:
        tables = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert {"documents", "chunks", "group_members", "index_cursors", "index_runs", "embedding_cache"} <= tables


def test_migrate_is_idempotent(db_url):
    assert db.migrate(db_url) == []


def test_config_hash_is_stable_and_short():
    assert config.config_hash() == config.config_hash()
    assert len(config.config_hash()) == 16


def test_hash_embedder_is_deterministic_and_normalised():
    a, b = HashEmbedder().embed(["freight invoice approved", "freight invoice approved"])
    assert a.shape == (DIM,)
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
