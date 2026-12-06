"""AC-12: kill the indexer at each kill point, re-run, and reach the same fingerprint as a clean build."""

import subprocess
import sys

import numpy as np
import pytest

from app import config, db
from indexer.fingerprint import index_fingerprint
from indexer.run import KILL_POINTS, connector_cursors, recorded_embedder, run
from scripts import _evidence as ev
from scripts.embedding_cache import as_array
from scripts.mutate_corpus import mutate
from tests.conftest import INDEX_TABLES
from tests.sourcegen import make_source


@pytest.fixture(scope="module")
def ref_db_url(db_url):
    url = db.create_database("raas_test_ref", drop=True)
    db.migrate(url)
    return url


@pytest.fixture
def ref_db(ref_db_url):
    with db.connect(ref_db_url) as conn:
        conn.execute("TRUNCATE " + ", ".join(INDEX_TABLES) + " RESTART IDENTITY CASCADE")
        conn.commit()
    return ref_db_url


def fingerprint(url):
    with db.connect(url) as conn:
        return index_fingerprint(conn)


def killed_run(src, url, point, tmp_path, batch):
    env = ev.indexer_env(url, RAAS_KILL_AT=point, RAAS_KILL_BATCH="2", RAAS_RUNS_DIR=str(tmp_path / "runs"))
    return subprocess.run(ev.indexer_cmd(src, embedder="hash", batch=batch), cwd=config.ROOT, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("point", KILL_POINTS)
def test_full_build_resumes_after_kill(clean_db, ref_db, tmp_path, point):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=30, n_gcs=15)
    run(src, ref_db, embedder="hash", batch=10, runs_dir=tmp_path / "runs")
    proc = killed_run(src, clean_db, point, tmp_path, batch=10)
    assert proc.returncode == 137, proc.stderr
    with db.connect(clean_db) as conn:
        assert connector_cursors(conn) == {}
        assert recorded_embedder(conn) == "hash"  # written with batch 1
        committed = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
    assert committed == 10  # batch 1 committed, batch 2 rolled back
    s = run(src, clean_db, embedder="hash", batch=10, runs_dir=tmp_path / "runs")
    assert s["mode"] == "reconcile"
    assert s["new"] == 45 - committed
    assert fingerprint(clean_db) == fingerprint(ref_db)


@pytest.mark.parametrize("point", KILL_POINTS)
def test_delta_run_resumes_after_kill(clean_db, ref_db, tmp_path, point):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=30, n_gcs=15)
    run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    out = mutate(src, adds=4, edits=6, deletes=2, acl=4, touch=2, membership=2, seed=9)
    assert {m["connector"] for k in ("adds", "edits", "deletes", "acl") for m in out[k]} == {"sharepoint", "gcs"}
    run(src, ref_db, embedder="hash", runs_dir=tmp_path / "runs")
    with db.connect(clean_db) as conn:
        cursors_before = connector_cursors(conn)
    proc = killed_run(src, clean_db, point, tmp_path, batch=4)
    assert proc.returncode == 137, proc.stderr
    s = run(src, clean_db, embedder="hash", batch=4, runs_dir=tmp_path / "runs")
    assert s["mode"] == "delta"
    assert s["cursors"] != cursors_before
    assert fingerprint(clean_db) == fingerprint(ref_db)


# A second embedder for the mismatch test: the hash features with the opposite sign, so its vectors differ.
OTHER_EMBEDDER = """
import sys

import indexer.run as r
from app.embed import HashEmbedder


class Other(HashEmbedder):
    name = "other-test"

    def embed(self, texts):
        return [-v for v in super().embed(texts)]


r.get_embedder = lambda name=None: Other()
sys.exit(r.main(sys.argv[1:]))
"""


def killed_other_run(src, url, tmp_path, kill_batch):
    env = ev.indexer_env(url, RAAS_KILL_AT="after_upsert_before_cursor", RAAS_KILL_BATCH=str(kill_batch),
                         RAAS_RUNS_DIR=str(tmp_path / "runs"))
    cmd = [sys.executable, "-c", OTHER_EMBEDDER, *ev.indexer_cmd(src, batch=10)[3:]]
    return subprocess.run(cmd, cwd=config.ROOT, env=env, capture_output=True, text=True)


def cache_rows(url):
    with db.connect(url) as conn:
        return conn.execute("SELECT chunk_hash, embedding FROM embedding_cache ORDER BY chunk_hash").fetchall()


def test_killed_run_with_another_embedder_blocks_builds_until_rebuilt(clean_db, ref_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=30, n_gcs=15)
    run(src, ref_db, embedder="hash", batch=10, runs_dir=tmp_path / "runs")

    proc = killed_other_run(src, clean_db, tmp_path, kill_batch=1)  # nothing commits, so nothing is recorded
    assert proc.returncode == 137, proc.stderr
    with db.connect(clean_db) as conn:
        assert recorded_embedder(conn) is None
        assert conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0] == 0

    proc = killed_other_run(src, clean_db, tmp_path, kill_batch=2)  # batch 1 commits its vectors and its name
    assert proc.returncode == 137, proc.stderr
    with db.connect(clean_db) as conn:
        assert recorded_embedder(conn) == "other-test"
        assert conn.execute("SELECT count(*) FROM index_runs").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0] > 0
    before = fingerprint(clean_db)
    with pytest.raises(SystemExit, match="'other-test'.*--rebuild-embeddings"):
        run(src, clean_db, embedder="hash", batch=10, runs_dir=tmp_path / "runs")
    assert fingerprint(clean_db) == before

    s = run(src, clean_db, embedder="hash", batch=10, rebuild_embeddings=True, runs_dir=tmp_path / "runs")
    assert s["mode"] == "reconcile" and s["new"] == 45 and s["cache_hits"] == 0
    with db.connect(clean_db) as conn:
        assert recorded_embedder(conn) == "hash"
    assert fingerprint(clean_db) == fingerprint(ref_db)
    rebuilt, ref = cache_rows(clean_db), cache_rows(ref_db)
    assert [h for h, _ in rebuilt] == [h for h, _ in ref]
    assert all(np.array_equal(as_array(a), as_array(b)) for (_, a), (_, b) in zip(rebuilt, ref))
