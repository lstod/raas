import json
import subprocess

import numpy as np

from app import config, db
from app.embed import HASH_DIM, HashEmbedder


def test_migrations_create_index_tables(clean_db):
    with db.connect(clean_db) as conn:
        tables = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert {"documents", "chunks", "group_members", "index_cursors", "index_runs", "embedding_cache"} <= tables


def test_migrate_is_idempotent(db_url):
    assert db.migrate(db_url) == []


def test_config_hash_is_stable_and_short():
    assert config.config_hash() == config.config_hash()
    assert len(config.config_hash()) == 16


def test_git_dirty_ignores_evidence_output(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "init")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    assert config.git_dirty() is False
    (tmp_path / "docs" / "evidence").mkdir(parents=True)
    (tmp_path / "docs" / "evidence" / "x.json").write_text("{}\n")
    assert config.git_dirty() is False
    (tmp_path / "new.py").write_text("y = 2\n")
    assert config.git_dirty() is True
    (tmp_path / "new.py").unlink()
    (tmp_path / "code.py").write_text("x = 2\n")
    assert config.git_dirty() is True
    monkeypatch.setattr(config, "ROOT", tmp_path / "not-a-repo-dir")
    assert config.git_dirty() is None


def test_every_evidence_file_records_provenance(tmp_path, monkeypatch):
    from scripts import _evidence as ev

    monkeypatch.setattr(ev, "EVIDENCE_DIR", tmp_path)
    data = json.loads(ev.write_evidence("probe", {"seconds": 1}).read_text())
    assert set(data) == {"seconds", "git_sha", "git_dirty", "config_hash"}
    assert isinstance(data["git_dirty"], bool)
    assert set(ev.provenance()) == {"git_sha", "git_dirty", "config_hash"}


def test_hash_embedder_is_deterministic_and_normalised():
    a, b = HashEmbedder().embed(["freight invoice approved", "freight invoice approved"])
    assert a.shape == (HASH_DIM,)
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
