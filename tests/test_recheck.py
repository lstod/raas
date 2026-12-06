"""Fail-closed source recheck: AC-4 (recheck alone), AC-5 (fail closed), AC-6 (revocation before re-index)."""

import json
import os

import pytest

from app import db, recheck as recheck_mod
from app.recheck import SourceView, recheck
from app.retrieval import Hit
from corpus.directory import can_open, principals
from scripts.mutate_corpus import doc_files, membership_change, write_sidecar

USERS = [f"u{i:03d}" for i in range(1, 13)]


@pytest.fixture
def conn(app_index):
    with db.connect(app_index.url) as c:
        yield c
        c.rollback()


def all_hits(conn) -> list[Hit]:
    rows = conn.execute("SELECT chunk_id, doc_id, title, text FROM chunks ORDER BY chunk_id").fetchall()
    return [Hit(c, d, t, x, 0.0, None) for c, d, t, x in rows]


def hits_of(conn, doc_id) -> list[Hit]:
    return [h for h in all_hits(conn) if h.doc_id == doc_id]


def location(conn, doc_id) -> tuple[str, str]:
    return tuple(conn.execute("SELECT connector, path FROM documents WHERE doc_id = %s", (doc_id,)).fetchone())


def sidecar(source, conn, doc_id):
    connector, path = location(conn, doc_id)
    return json.loads(doc_files(source, connector, path)[1].read_text())


def truth(source, conn) -> dict[str, set[str]]:
    """user -> doc ids the user can open, computed from the source alone with corpus.directory."""
    directory = json.loads((source / "directory.json").read_text())
    docs = {d: sidecar(source, conn, d) for (d,) in conn.execute("SELECT doc_id FROM documents").fetchall()}
    return {u: {d for d, m in docs.items() if can_open(m["acl"], principals(directory, u))} for u in USERS}


def ids(hits) -> list[str]:
    return [h.chunk_id for h in hits]


def restricted_doc(conn, opener: str, outsider: str, source) -> str:
    """A doc that `opener` can open and `outsider` can't, per the source."""
    t = truth(source, conn)
    return sorted(t[opener] - t[outsider])[0]


# --- correctness and the shared view ------------------------------------------------------------------
def test_recheck_matches_source_truth_for_every_pair(app_index, conn):
    hits = all_hits(conn)
    t = truth(app_index.source, conn)
    for user in USERS:
        kept, dropped = recheck(user, hits, app_index.source, conn=conn)
        assert {h.doc_id for h in kept} <= t[user]
        assert {h.doc_id for h in kept} == {h.doc_id for h in hits} & t[user]
        assert all(h.doc_id not in t[user] for h in dropped)
        assert len(kept) + len(dropped) == len(hits)
    assert any(t[u] != t[USERS[0]] for u in USERS), "the tree must hold restricted documents"


def test_shared_view_gives_identical_results_for_every_pair(app_index, conn):
    hits = all_hits(conn)
    shared = SourceView(app_index.source)
    for user in USERS + ["u999"]:
        own = recheck(user, hits, app_index.source, conn=conn)
        via_view = recheck(user, hits, conn=conn, _view=shared)
        assert (ids(own[0]), ids(own[1])) == (ids(via_view[0]), ids(via_view[1]))
        for hit in hits:
            single = recheck(user, [hit], app_index.source, conn=conn)
            assert ids(single[0]) == ([hit.chunk_id] if hit.chunk_id in ids(own[0]) else [])


def test_view_caches_principals_per_user(app_index, conn):
    view = SourceView(app_index.source)
    assert "grp-finance-ap" in view.principals("u003")
    assert view.principals("u010") == frozenset({"u010"})
    assert view.principals("u003") is view.principals("u003")
    doc = restricted_doc(conn, "u003", "u010", app_index.source)
    hits = hits_of(conn, doc)
    assert ids(recheck("u003", hits, conn=conn, _view=view)[0]) == ids(hits)
    assert recheck("u010", hits, conn=conn, _view=view)[0] == []
    assert ids(recheck("u003", hits, conn=conn, _view=view)[0]) == ids(hits)


def test_order_is_preserved(app_index, conn):
    hits = list(reversed(all_hits(conn)))
    kept, dropped = recheck("u001", hits, app_index.source, conn=conn)
    order = {h.chunk_id: i for i, h in enumerate(hits)}
    assert [order[c] for c in ids(kept)] == sorted(order[c] for c in ids(kept))
    assert [order[c] for c in ids(dropped)] == sorted(order[c] for c in ids(dropped))


def test_empty_hits(app_index, conn):
    assert recheck("u001", [], app_index.source, conn=conn) == ([], [])


def test_source_dir_from_env(app_index, conn, monkeypatch):
    monkeypatch.setenv("RAAS_SOURCE_DIR", str(app_index.source))
    doc = restricted_doc(conn, "u003", "u010", app_index.source)
    assert ids(recheck("u003", hits_of(conn, doc), conn=conn)[0]) == ids(hits_of(conn, doc))


def test_opens_its_own_connection(app_index, conn, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", app_index.url)
    doc = restricted_doc(conn, "u003", "u010", app_index.source)
    assert ids(recheck("u003", hits_of(conn, doc), app_index.source)[0]) == ids(hits_of(conn, doc))


# --- fail closed (AC-5) -------------------------------------------------------------------------------
@pytest.fixture
def opened(conn, source_copy):
    """(doc_id, hits, source) for a document u001 can open, on a private source copy."""
    doc = sorted(truth(source_copy, conn)["u001"])[0]
    hits = hits_of(conn, doc)
    assert ids(recheck("u001", hits, source_copy, conn=conn)[0]) == ids(hits)
    return doc, hits, source_copy


def assert_all_dropped(result, hits):
    kept, dropped = result
    assert kept == [] and ids(dropped) == ids(hits)


def test_missing_sidecar_drops(conn, opened):
    doc, hits, source = opened
    doc_files(source, *location(conn, doc))[1].unlink()
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_missing_document_file_drops(conn, opened):
    doc, hits, source = opened
    doc_files(source, *location(conn, doc))[0].unlink()
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_bad_json_sidecar_drops(conn, opened):
    doc, hits, source = opened
    doc_files(source, *location(conn, doc))[1].write_text("{not json")
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read mode-000 files")
def test_unreadable_sidecar_drops(conn, opened):
    doc, hits, source = opened
    side = doc_files(source, *location(conn, doc))[1]
    side.chmod(0)
    try:
        assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)
    finally:
        side.chmod(0o644)


@pytest.mark.parametrize("acl", ["grp-all-staff", None, [1, 2], {"grp-all-staff": True}])
def test_malformed_acl_drops(conn, opened, acl):
    doc, hits, source = opened
    connector, path = location(conn, doc)
    meta = sidecar(source, conn, doc) | {"acl": acl}
    write_sidecar(source, connector, path, meta)
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_doc_id_mismatch_drops(conn, opened):
    doc, hits, source = opened
    connector, path = location(conn, doc)
    write_sidecar(source, connector, path, sidecar(source, conn, doc) | {"doc_id": "FIN-99999"})
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_wrong_path_in_index_drops(conn, opened):
    """A stale path pointing at another document's sidecar must not lend that document's ACL."""
    doc, hits, source = opened
    other = next(d for d in sorted(truth(source, conn)["u001"]) if d != doc)
    connector, other_path = location(conn, other)
    conn.execute("UPDATE documents SET path = 'moved-aside' WHERE doc_id = %s", (other,))
    conn.execute("UPDATE documents SET connector = %s, path = %s WHERE doc_id = %s", (connector, other_path, doc))
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


@pytest.mark.parametrize("path", ["../directory.json", "../../../../etc/hosts", "/etc/hosts", ""])
def test_location_outside_source_drops(conn, opened, path):
    doc, hits, source = opened
    conn.execute("UPDATE documents SET path = %s WHERE doc_id = %s", (path, doc))
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_unknown_connector_drops(conn, opened):
    doc, hits, source = opened
    conn.execute("UPDATE documents SET connector = 'dropbox' WHERE doc_id = %s", (doc,))
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_unknown_user_drops(conn, opened):
    doc, hits, source = opened
    assert_all_dropped(recheck("u999", hits, source, conn=conn), hits)


def test_unknown_doc_drops(conn, opened):
    doc, hits, source = opened
    ghost = [Hit("FIN-99999#0", "FIN-99999", "Ghost", "text", 0.0, None)]
    kept, dropped = recheck("u001", ghost + hits, source, conn=conn)
    assert ids(kept) == ids(hits) and ids(dropped) == ["FIN-99999#0"]


def test_missing_source_dir_drops_all(conn, opened, tmp_path):
    doc, hits, source = opened
    assert_all_dropped(recheck("u001", hits, tmp_path / "missing", conn=conn), hits)


def test_missing_directory_json_drops_all(conn, opened):
    doc, hits, source = opened
    (source / "directory.json").unlink()
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_exception_reading_sidecar_drops(conn, opened, monkeypatch):
    doc, hits, source = opened

    def boom(self, connector, path):
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(SourceView, "_read_sidecar", boom)
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_exception_in_location_lookup_drops_all(conn, opened, monkeypatch):
    doc, hits, source = opened

    def boom(conn, doc_ids):
        raise RuntimeError("database gone")

    monkeypatch.setattr(recheck_mod, "_locations", boom)
    assert_all_dropped(recheck("u001", hits, source, conn=conn), hits)


def test_broken_hit_object_drops_only_itself(conn, opened):
    doc, hits, source = opened

    class Weird:
        chunk_id = "X#0"

        @property
        def doc_id(self):
            raise RuntimeError("no doc id")

    kept, dropped = recheck("u001", hits + [Weird()], source, conn=conn)
    assert kept == [] and len(dropped) == len(hits) + 1


# --- revocation before re-index (AC-6) ----------------------------------------------------------------
def test_membership_revocation_drops_without_reindex(conn, source_copy):
    doc = restricted_doc(conn, "u003", "u012", source_copy)
    acl = sidecar(source_copy, conn, doc)["acl"]
    assert acl == ["grp-finance-ap"], acl
    hits = hits_of(conn, doc)
    assert ids(recheck("u003", hits, source_copy, conn=conn)[0]) == ids(hits)
    membership_change(source_copy, "remove_member", "grp-finance-ap", "u003")
    assert_all_dropped(recheck("u003", hits, source_copy, conn=conn), hits)
    assert ("grp-finance-ap", "u003") in conn.execute("SELECT group_id, member_id FROM group_members").fetchall()


def test_document_acl_revocation_drops_without_reindex(conn, source_copy):
    doc = restricted_doc(conn, "u008", "u012", source_copy)
    connector, path = location(conn, doc)
    meta = sidecar(source_copy, conn, doc)
    assert "grp-proj-atlas" in meta["acl"]
    hits = hits_of(conn, doc)
    assert ids(recheck("u008", hits, source_copy, conn=conn)[0]) == ids(hits)
    write_sidecar(source_copy, connector, path, meta | {"acl": [p for p in meta["acl"] if p != "grp-proj-atlas"]})
    assert_all_dropped(recheck("u008", hits, source_copy, conn=conn), hits)
    index_acl = conn.execute("SELECT acl FROM chunks WHERE doc_id = %s LIMIT 1", (doc,)).fetchone()[0]
    assert "grp-proj-atlas" in index_acl


def test_grant_in_source_passes_recheck(conn, source_copy):
    """The recheck follows the source both ways; grants still need the index (the SQL filter) to sync."""
    doc = restricted_doc(conn, "u003", "u012", source_copy)
    membership_change(source_copy, "add_member", "grp-finance-ap", "u010")
    hits = hits_of(conn, doc)
    assert ids(recheck("u010", hits, source_copy, conn=conn)[0]) == ids(hits)
