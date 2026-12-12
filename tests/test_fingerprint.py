"""Index fingerprint (spec §4): covered fields, excluded fields, sorted ACLs, cursors optional, embeddings checked."""

import numpy as np
import pytest

from app import db
from app.embed import HASH_DIM
from indexer.fingerprint import index_fingerprint
from indexer.run import run
from tests.sourcegen import make_source


@pytest.fixture
def built(clean_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=6, n_gcs=3)
    run(src, clean_db, embedder="hash", runs_dir=tmp_path / "runs")
    return clean_db


def fp(url, **kw):
    with db.connect(url) as conn:
        return index_fingerprint(conn, **kw)


def mutate_sql(url, sql, params=()):
    with db.connect(url) as conn:
        conn.execute(sql, params)
        conn.commit()


def test_stable_and_covers_tables(built):
    a = fp(built)
    assert a == fp(built)
    assert set(a["parts"]) == {"documents", "chunks", "group_members", "index_cursors", "embedding_mismatches"}
    assert a["parts"]["documents"]["rows"] == 9
    assert a["parts"]["embedding_mismatches"] == 0


def test_timestamps_stats_and_runs_are_excluded(built):
    before = fp(built)
    mutate_sql(built, "UPDATE documents SET updated_at = now() - interval '3 days', stat_size = 1, stat_mtime_ns = 2")
    mutate_sql(built, "UPDATE index_cursors SET updated_at = now() - interval '1 day'")
    mutate_sql(built, "DELETE FROM index_runs")
    mutate_sql(built, "UPDATE index_cursors SET cursor = 'other' WHERE connector = '_embedder'")
    assert fp(built) == before
    assert before["parts"]["index_cursors"]["rows"] == 3


def test_acl_order_does_not_matter(built):
    before = fp(built)
    mutate_sql(built, "UPDATE documents SET acl = ARRAY(SELECT unnest(acl) ORDER BY 1 DESC)")
    mutate_sql(built, "UPDATE chunks SET acl = ARRAY(SELECT unnest(acl) ORDER BY 1 DESC)")
    assert fp(built) == before


@pytest.mark.parametrize("sql", [
    "UPDATE documents SET superseded = NOT superseded WHERE doc_id = 'FIN-00003'",
    "UPDATE documents SET acl_hash = 'x' WHERE doc_id = 'FIN-00003'",
    "UPDATE chunks SET acl = acl || 'grp-x'::text WHERE chunk_id = 'FIN-00003#0'",
    "DELETE FROM group_members WHERE member_id = 'u003'",
    "UPDATE index_cursors SET cursor = 'sp:0' WHERE connector = 'sharepoint'",
])
def test_logical_changes_alter_the_hash(built, sql):
    before = fp(built)
    mutate_sql(built, sql)
    assert fp(built)["sha256"] != before["sha256"]


def test_cursors_can_be_excluded(built):
    before = fp(built, include_cursors=False)
    mutate_sql(built, "UPDATE index_cursors SET cursor = 'sp:0' WHERE connector = 'sharepoint'")
    assert fp(built, include_cursors=False) == before
    assert "index_cursors" not in before["parts"]


def test_embedding_mismatch_with_cache_is_detected(built):
    before = fp(built)
    with db.connect(built) as conn:
        conn.execute("UPDATE chunks SET embedding = %s WHERE chunk_id = 'FIN-00001#0'", (np.ones(HASH_DIM, dtype=np.float32),))
        conn.commit()
    after = fp(built)
    assert after["parts"]["embedding_mismatches"] == 1
    assert after["sha256"] != before["sha256"]
