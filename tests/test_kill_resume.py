"""AC-12: kill the indexer at each kill point, re-run, and reach the same fingerprint as a clean build."""

import subprocess

import pytest

from app import config, db
from indexer.fingerprint import index_fingerprint
from indexer.run import KILL_POINTS, run
from scripts import _evidence as ev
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
        assert conn.execute("SELECT count(*) FROM index_cursors").fetchone()[0] == 0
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
        cursors_before = dict(conn.execute("SELECT connector, cursor FROM index_cursors").fetchall())
    proc = killed_run(src, clean_db, point, tmp_path, batch=4)
    assert proc.returncode == 137, proc.stderr
    s = run(src, clean_db, embedder="hash", batch=4, runs_dir=tmp_path / "runs")
    assert s["mode"] == "delta"
    assert s["cursors"] != cursors_before
    assert fingerprint(clean_db) == fingerprint(ref_db)
