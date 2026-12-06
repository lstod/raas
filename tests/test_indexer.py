"""Incremental indexer: AC-8, AC-9, AC-10, AC-11 (reconcile), AC-13 (superseded), AC-14 (membership)."""

import json
import random
import re
import subprocess

import pytest

from app import config, db
from connectors.base import ItemUnreadable
from connectors.directory import DirectoryConnector
from connectors.gcs import GCSConnector
from connectors.sharepoint import SharePointConnector
from indexer.fingerprint import index_fingerprint
from indexer.run import run
from scripts import _evidence as ev
from scripts.mutate_corpus import (
    changed_acl,
    delete_doc,
    doc_event,
    doc_files,
    drop_journal_lines,
    inventory,
    membership_change,
    mutate,
    write_doc,
)
from tests.conftest import INDEX_TABLES
from tests.sourcegen import make_source


@pytest.fixture(scope="module")
def second_db_url(db_url):
    url = db.create_database("raas_test_b", drop=True)
    db.migrate(url)
    return url


@pytest.fixture
def db_b(second_db_url):
    with db.connect(second_db_url) as conn:
        conn.execute("TRUNCATE " + ", ".join(INDEX_TABLES) + " RESTART IDENTITY CASCADE")
        conn.commit()
    return second_db_url


@pytest.fixture
def index(tmp_path):
    def _index(src, url, **kw):
        return run(src, url, embedder="hash", runs_dir=tmp_path / "runs", **kw)

    return _index


def q(url, sql, params=()):
    with db.connect(url) as conn:
        return conn.execute(sql, params).fetchall()


def fingerprint(url, **kw):
    with db.connect(url) as conn:
        return index_fingerprint(conn, **kw)


COUNTS = ("new", "changed", "acl_only", "deleted")


# --- AC-8 --------------------------------------------------------------------------------------------
def test_first_run_indexes_every_document(clean_db, tmp_path, index):
    src = tmp_path / "source"
    info = make_source(src, n_sharepoint=10, n_gcs=6)
    s = index(src, clean_db)
    assert s["mode"] == "reconcile"
    assert s["new"] == len(info["doc_ids"]) == 16
    assert (s["changed"], s["acl_only"], s["deleted"]) == (0, 0, 0)
    assert s["chunks_embedded"] > 16 and s["cache_hits"] == 0
    assert q(clean_db, "SELECT count(*) FROM documents")[0][0] == 16
    n_chunks = q(clean_db, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL")[0][0]
    assert n_chunks == q(clean_db, "SELECT count(*) FROM chunks")[0][0] >= s["chunks_embedded"]
    assert ("grp-finance-ap", "u003") in q(clean_db, "SELECT group_id, member_id FROM group_members")
    assert dict(q(clean_db, "SELECT connector, cursor FROM index_cursors")) == {
        "sharepoint": "sp:10", "gcs": "gcs:6", "directory": "dir:0", "_embedder": "hash",
    }
    assert s["cursors"] == {"sharepoint": "sp:10", "gcs": "gcs:6", "directory": "dir:0"}
    assert set(s) >= {"mode", *COUNTS, "unchanged", "files_hashed", "chunks_embedded", "cache_hits", "seconds", "cursors", "git_sha", "config_hash"}
    assert s["config_hash"] == config.config_hash()
    stats = q(clean_db, "SELECT mode, stats FROM index_runs")
    assert stats[0][0] == "reconcile" and stats[0][1]["new"] == 16
    assert len(list((tmp_path / "runs").glob("index-*.json"))) == 1
    # chunk ids, acl copy, tsv with the title at weight A
    ids = [r[0] for r in q(clean_db, "SELECT chunk_id FROM chunks WHERE doc_id = 'FIN-00001' ORDER BY n")]
    assert ids == [f"FIN-00001#{n}" for n in range(len(ids))]
    assert q(clean_db, "SELECT count(*) FROM chunks c JOIN documents d USING (doc_id) WHERE c.acl <> d.acl")[0][0] == 0
    assert q(clean_db, "SELECT count(*) FROM chunks WHERE NOT tsv @@ to_tsquery('english', 'note:A')")[0][0] == 0


# --- AC-9 --------------------------------------------------------------------------------------------
def test_mutate_picks_disjoint_fenced_targets(tmp_path):
    src = tmp_path / "source"
    info = make_source(src, n_sharepoint=120, n_gcs=60)
    out = mutate(src, adds=20, edits=30, deletes=10, acl=40, touch=50, membership=6, seed=4)
    groups = {k: {m["doc_id"] for m in out[k]} for k in ("edits", "acl", "deletes", "touch")}
    assert [len(groups[k]) for k in ("edits", "acl", "deletes", "touch")] == [30, 40, 10, 50]
    all_targets = [d for k in groups for d in groups[k]]
    assert len(all_targets) == len(set(all_targets)) == 130
    fenced = set(info["planted"]) | set(info["superseded"]) | set(info["superseded"].values())
    assert not fenced & set(all_targets)
    adds = [m["doc_id"] for m in out["adds"]]
    assert len(set(adds)) == 20 and not set(adds) & set(info["doc_ids"])
    assert all(re.fullmatch(r"[A-Z]{2,5}-\d{5}", d) for d in adds)
    for m in out["membership"]:
        assert m["member"] != "u001" and m["group"] != "grp-hr-comp"
    live = {d["meta"]["doc_id"] for d in inventory(src)}
    assert groups["deletes"].isdisjoint(live) and set(adds) <= live
    sp = [json.loads(line) for line in (src / "sharepoint" / "_delta.jsonl").read_text().splitlines()]
    gcs = [json.loads(line) for line in (src / "gcs" / "_notifications.jsonl").read_text().splitlines()]
    assert {e["op"] for e in sp} == {"upsert", "delete", "acl"}
    assert {e["event"] for e in gcs} == {"OBJECT_FINALIZE", "OBJECT_DELETE", "OBJECT_METADATA_UPDATE"}


def test_changed_acl_adds_or_removes_exactly_one_principal():
    groups = [f"grp-{i}" for i in range(12)] + ["grp-all-staff"]
    principals = groups[:-1] + [f"u{i:03d}" for i in range(8)]
    removes = 0
    for seed in range(400):
        rng = random.Random(seed)
        current = rng.sample(principals, rng.randint(1, 5)) + (["grp-all-staff"] if seed % 4 == 0 else [])
        new = changed_acl(rng, list(current), groups)
        assert new and set(new) != set(current) and len(new) == len(set(new))
        added, removed = set(new) - set(current), set(current) - set(new)
        assert (len(added), len(removed)) in {(1, 0), (0, 1)}, (current, new)
        assert "grp-all-staff" not in added | removed
        if removed:
            removes += 1
            assert len(current) >= 2 and "grp-all-staff" not in current
    assert removes > 50


def test_mutate_acl_changes_always_change_the_acl(tmp_path):
    removes = 0
    for seed in range(12):
        src = tmp_path / f"s{seed}" / "source"
        make_source(src, n_sharepoint=60, n_gcs=30, seed=seed)
        before = {d["meta"]["doc_id"]: d["meta"]["acl"] for d in inventory(src)}
        out = mutate(src, acl=30, seed=seed)
        after = {d["meta"]["doc_id"]: d["meta"]["acl"] for d in inventory(src)}
        assert len(out["acl"]) == 30
        for m in out["acl"]:
            old, new = set(before[m["doc_id"]]), set(after[m["doc_id"]])
            assert new and new != old and sorted(new) == m["acl"]
            added, removed = new - old, old - new
            assert (len(added), len(removed)) in {(1, 0), (0, 1)}, (old, new)
            removes += bool(removed)
    assert removes > 0


def test_mutate_refuses_canonical_source():
    with pytest.raises(SystemExit, match="canonical"):
        mutate(config.ROOT / "source", edits=1)


def test_touch_changes_only_the_document_mtime(tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=10, n_gcs=4)
    before = {d["path"]: d for d in inventory(src)}
    out = mutate(src, touch=3, seed=2)
    for m in out["touch"]:
        doc, side = doc_files(src, m["connector"], m["path"])
        assert doc.read_text() and json.loads(side.read_text()) == before[m["path"]]["meta"]


@pytest.mark.parametrize("seed", [4, 11])
def test_delta_after_mutation_counts_exactly(clean_db, tmp_path, index, seed):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=120, n_gcs=60)
    index(src, clean_db)
    out = mutate(src, adds=20, edits=30, deletes=10, acl=40, touch=50, seed=seed)
    cached_before = {r[0] for r in q(clean_db, "SELECT chunk_hash FROM embedding_cache")}
    s = index(src, clean_db)
    assert s["mode"] == "delta"
    assert {k: s[k] for k in COUNTS} == {"new": 20, "changed": 30, "acl_only": 40, "deleted": 10}
    assert s["unchanged"] == 50
    live_hashes = {r[0] for r in q(clean_db, "SELECT chunk_hash FROM chunks")}
    assert s["chunks_embedded"] == len(live_hashes - cached_before) > 0
    for m in out["acl"]:
        rows = q(clean_db, "SELECT acl, chunk_hash FROM chunks WHERE doc_id = %s", (m["doc_id"],))
        assert rows and all(sorted(acl) == m["acl"] for acl, _ in rows)
        assert all(h in cached_before for _, h in rows)
    deleted = [m["doc_id"] for m in out["deletes"]]
    assert q(clean_db, "SELECT count(*) FROM chunks WHERE doc_id = ANY(%s)", (deleted,))[0][0] == 0


# --- AC-10 -------------------------------------------------------------------------------------------
def test_second_run_without_changes_does_nothing(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    index(src, clean_db)
    before = fingerprint(clean_db)
    s = index(src, clean_db)
    assert s["mode"] == "delta"
    assert [s[k] for k in COUNTS] == [0, 0, 0, 0] and s["chunks_embedded"] == 0 and s["files_hashed"] == 0
    r = index(src, clean_db, mode="reconcile")
    assert [r[k] for k in COUNTS] == [0, 0, 0, 0] and r["chunks_embedded"] == 0
    assert r["files_hashed"] == 0 and r["unchanged"] == 12
    assert fingerprint(clean_db) == before


# --- unreadable vs missing items ---------------------------------------------------------------------
def cursors(url):
    return dict(q(url, "SELECT connector, cursor FROM index_cursors"))


def test_unreadable_sidecar_fails_the_batch_without_deleting_or_advancing(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    index(src, clean_db)
    docs = {d["meta"]["doc_id"]: d for d in inventory(src) if d["connector"] == "sharepoint"}
    good, bad = docs["LEG-00001"], docs["ENG-00001"]
    ev_good = write_doc(src, "sharepoint", good["path"], {**good["meta"], "acl": ["grp-engineering"]},
                        doc_files(src, "sharepoint", good["path"])[0].read_text(), event="acl")
    _, side = doc_files(src, "sharepoint", bad["path"])
    intact = side.read_text()
    side.write_text(intact[: len(intact) // 2])  # half-written
    ev_bad = mutate_event(src, bad)
    assert ev_bad["seq"] > ev_good["seq"]
    before = cursors(clean_db)

    for mode in ("delta", "reconcile"):
        with pytest.raises(ItemUnreadable, match="ENG-00001|eng-00001"):
            index(src, clean_db, mode=mode, batch=1)
        assert q(clean_db, "SELECT count(*) FROM documents WHERE doc_id = 'ENG-00001'")[0][0] == 1
        assert q(clean_db, "SELECT count(*) FROM chunks WHERE doc_id = 'ENG-00001'")[0][0] > 0
    # delta committed the earlier one-item batch and stopped short of the unreadable item's event
    assert cursors(clean_db)["sharepoint"] == f"sp:{ev_good['seq']}" != before["sharepoint"]
    assert q(clean_db, "SELECT acl FROM documents WHERE doc_id = 'LEG-00001'")[0][0] == ["grp-engineering"]

    env = ev.indexer_env(clean_db, RAAS_RUNS_DIR=str(tmp_path / "runs"))
    proc = subprocess.run(ev.indexer_cmd(src, embedder="hash", mode="delta"), cwd=config.ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 1 and "unreadable source item" in proc.stderr
    assert cursors(clean_db)["sharepoint"] == f"sp:{ev_good['seq']}"

    side.write_text(intact)  # the writer finishes
    s = index(src, clean_db, mode="delta")
    assert s["deleted"] == 0 and cursors(clean_db)["sharepoint"] == f"sp:{ev_bad['seq']}"


def mutate_event(src, d):
    return doc_event(src, d["connector"], d["path"], "acl", d["meta"].get("generation"))


def test_absent_sidecar_or_document_is_a_delete(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    index(src, clean_db)
    docs = {d["meta"]["doc_id"]: d for d in inventory(src)}
    for doc_id, which in (("LEG-00001", 1), ("OPS-00003", 0)):
        d = docs[doc_id]
        doc_files(src, d["connector"], d["path"])[which].unlink()
        mutate_event(src, d)
    s = index(src, clean_db)
    assert s["deleted"] == 2
    assert q(clean_db, "SELECT count(*) FROM documents WHERE doc_id IN ('LEG-00001', 'OPS-00003')")[0][0] == 0


# --- embedder consistency ----------------------------------------------------------------------------
def test_refuses_a_different_embedder_unless_rebuilding(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    first = index(src, clean_db)
    assert first["embedder"] == "hash"
    assert q(clean_db, "SELECT cursor FROM index_cursors WHERE connector = '_embedder'") == [("hash",)]
    with db.connect(clean_db) as conn:  # as if the index had been built by another model
        conn.execute("UPDATE index_cursors SET cursor = 'fastembed:other-model' WHERE connector = '_embedder'")
        conn.commit()
    before = fingerprint(clean_db)
    with pytest.raises(SystemExit, match="fastembed:other-model.*--rebuild-embeddings"):
        index(src, clean_db)
    assert fingerprint(clean_db) == before

    env = ev.indexer_env(clean_db, RAAS_RUNS_DIR=str(tmp_path / "runs"))
    cmd = ev.indexer_cmd(src, embedder="hash")
    proc = subprocess.run(cmd, cwd=config.ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 1 and "--rebuild-embeddings" in proc.stderr
    proc = subprocess.run(cmd + ["--rebuild-embeddings"], cwd=config.ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    rebuilt = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rebuilt["mode"] == "reconcile" and rebuilt["new"] == 12
    assert rebuilt["cache_hits"] == 0 and rebuilt["chunks_embedded"] == first["chunks_embedded"]
    assert q(clean_db, "SELECT count(*) FROM embedding_cache")[0][0] == first["chunks_embedded"]
    assert fingerprint(clean_db) == before
    assert q(clean_db, "SELECT cursor FROM index_cursors WHERE connector = '_embedder'") == [("hash",)]
    again = index(src, clean_db)
    assert again["mode"] == "delta" and [again[k] for k in COUNTS] == [0, 0, 0, 0]


def test_concurrent_run_with_another_embedder_aborts_the_batch(clean_db, tmp_path, index, monkeypatch):
    import indexer.run as runmod

    src = tmp_path / "source"
    make_source(src, n_sharepoint=8, n_gcs=4)
    check = runmod.check_embedder

    def check_then_other_run_commits(conn, current, rebuild):
        check(conn, current, rebuild)
        with db.connect(clean_db) as other:  # another run, with another embedder, commits its first batch now
            runmod.record_embedder(other, "other-test")
            other.commit()

    monkeypatch.setattr(runmod, "check_embedder", check_then_other_run_commits)
    with pytest.raises(SystemExit, match="records embedder 'other-test', not 'hash'.*not committed"):
        index(src, clean_db)
    assert q(clean_db, "SELECT count(*) FROM documents")[0][0] == 0
    assert q(clean_db, "SELECT count(*) FROM embedding_cache")[0][0] == 0
    assert q(clean_db, "SELECT connector, cursor FROM index_cursors") == [("_embedder", "other-test")]


def test_unknown_mode_fails_before_touching_the_index(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=4, n_gcs=2)
    index(src, clean_db)
    before = fingerprint(clean_db)
    cached = q(clean_db, "SELECT count(*) FROM embedding_cache")[0][0]
    with pytest.raises(SystemExit, match="unknown mode 'bogus'"):
        index(src, clean_db, mode="bogus", rebuild_embeddings=True)
    assert fingerprint(clean_db) == before
    assert q(clean_db, "SELECT count(*) FROM embedding_cache")[0][0] == cached > 0


def test_index_without_an_embedder_record_falls_back_to_the_last_run(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=4, n_gcs=2)
    index(src, clean_db)
    with db.connect(clean_db) as conn:  # an index built before the `_embedder` row existed
        conn.execute("DELETE FROM index_cursors WHERE connector = '_embedder'")
        conn.execute("UPDATE index_runs SET stats = jsonb_set(stats, '{embedder}', '\"fastembed:other-model\"')")
        conn.commit()
    with pytest.raises(SystemExit, match="fastembed:other-model"):
        index(src, clean_db)
    with db.connect(clean_db) as conn:
        conn.execute("UPDATE index_runs SET stats = jsonb_set(stats, '{embedder}', '\"hash\"')")
        conn.commit()
    assert index(src, clean_db)["mode"] == "delta"
    assert q(clean_db, "SELECT cursor FROM index_cursors WHERE connector = '_embedder'") == [("hash",)]


def test_fresh_database_cli_build_records_the_embedder(clean_db, tmp_path):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=4, n_gcs=2)
    env = ev.indexer_env(clean_db, RAAS_RUNS_DIR=str(tmp_path / "runs"))
    proc = subprocess.run(ev.indexer_cmd(src, embedder="hash"), cwd=config.ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["mode"] == "reconcile" and summary["new"] == 6
    assert "_embedder" not in summary["cursors"]
    assert q(clean_db, "SELECT cursor FROM index_cursors WHERE connector = '_embedder'") == [("hash",)]


# --- AC-11 -------------------------------------------------------------------------------------------
def test_reconcile_matches_delta_despite_dropped_events(clean_db, db_b, tmp_path, index):
    src = tmp_path / "s1" / "source"
    make_source(src, n_sharepoint=30, n_gcs=15)
    index(src, clean_db)
    index(src, db_b)
    out = mutate(src, adds=2, edits=3, deletes=3, acl=4, membership=2, seed=5)
    dropped_src = ev.copy_source(src, tmp_path / "s2" / "source")
    deletion, acl_change, member = out["deletes"][0], out["acl"][0], out["membership"][0]
    assert drop_journal_lines(dropped_src, deletion["connector"], [deletion["seq"]]) == 1
    assert drop_journal_lines(dropped_src, acl_change["connector"], [acl_change["seq"]]) == 1
    assert drop_journal_lines(dropped_src, "directory", [member["seq"]]) == 1

    index(src, clean_db, mode="delta")
    want = fingerprint(clean_db, include_cursors=False)

    index(dropped_src, db_b, mode="delta")
    assert fingerprint(db_b, include_cursors=False) != want  # the dropped events are invisible to delta
    assert q(db_b, "SELECT count(*) FROM documents WHERE doc_id = %s", (deletion["doc_id"],))[0][0] == 1

    r = index(dropped_src, db_b, mode="reconcile")
    assert r["deleted"] == 1 and r["acl_only"] >= 1
    assert r["files_hashed"] < 45  # stat prefilter: only changed items are read
    assert fingerprint(db_b, include_cursors=False) == want
    assert sorted(q(db_b, "SELECT acl FROM documents WHERE doc_id = %s", (acl_change["doc_id"],))[0][0]) == acl_change["acl"]

    full = index(dropped_src, db_b, mode="reconcile", full_hash=True)
    assert full["files_hashed"] == q(db_b, "SELECT count(*) FROM documents")[0][0]
    assert [full[k] for k in COUNTS] == [0, 0, 0, 0]
    assert fingerprint(db_b, include_cursors=False) == want


def test_reconcile_cursors_are_positions_read_before_listing(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=6, n_gcs=3)
    index(src, clean_db)
    mutate(src, edits=1, membership=1, seed=1)
    expected = {c.name: c.latest_cursor() for c in (SharePointConnector(src), GCSConnector(src), DirectoryConnector(src))}
    r = index(src, clean_db, mode="reconcile")
    assert r["cursors"] == expected and expected["directory"] == "dir:1"
    assert sum(int(c.split(":")[1]) for c in expected.values()) == 6 + 3 + 1 + 1
    after = index(src, clean_db)  # replaying events after those positions changes nothing
    assert [after[k] for k in COUNTS] == [0, 0, 0, 0]


# --- AC-13 -------------------------------------------------------------------------------------------
def flag(url, doc_id):
    doc = q(url, "SELECT superseded FROM documents WHERE doc_id = %s", (doc_id,))[0][0]
    chunk_flags = {r[0] for r in q(url, "SELECT superseded FROM chunks WHERE doc_id = %s", (doc_id,))}
    assert chunk_flags == {doc}
    return doc


def test_superseded_flag_follows_the_newer_document(clean_db, tmp_path, index):
    src = tmp_path / "source"
    info = make_source(src, n_sharepoint=10, n_gcs=6)
    assert info["superseded"]["FIN-00001"] == "FIN-00002"
    index(src, clean_db)
    assert flag(clean_db, "FIN-00001") is True and flag(clean_db, "FIN-00002") is False
    assert flag(clean_db, "OPS-00001") is True

    delete_doc(src, "sharepoint", "finance/policies/fin-00002.md")
    s = index(src, clean_db)
    assert s["deleted"] == 1 and s["acl_only"] == 1  # FIN-00001 flips without an event of its own
    assert flag(clean_db, "FIN-00001") is False

    meta = {"doc_id": "FIN-09000", "title": "Finance note FIN-09000", "acl": ["grp-finance"], "effective_date": "2026-10-01",
            "supersedes": "FIN-00001", "version": 1, "doc_type": "policy"}
    write_doc(src, "sharepoint", "finance/policies/fin-09000.md", meta, "# New policy\n\nReplaces the old one.\n")
    s = index(src, clean_db)
    assert s["new"] == 1 and flag(clean_db, "FIN-00001") is True

    write_doc(src, "sharepoint", "finance/policies/fin-09000.md", {**meta, "supersedes": None}, "# New policy\n\nReplaces the old one.\n", event="acl")
    s = index(src, clean_db)
    assert s["acl_only"] == 2 and flag(clean_db, "FIN-00001") is False

    gmeta = {**meta, "doc_id": "OPS-09000", "supersedes": "ENG-00001", "generation": 1}
    write_doc(src, "gcs", "corvane-ops-reports/2026/ops-09000.md", gmeta, "# Runbook\n\nCross-source replacement.\n")
    index(src, clean_db)
    assert flag(clean_db, "ENG-00001") is True


# --- AC-14 -------------------------------------------------------------------------------------------
def members(url, group):
    return {r[0] for r in q(url, "SELECT member_id FROM group_members WHERE group_id = %s", (group,))}


def test_membership_journal_is_mirrored_without_embedding(clean_db, tmp_path, index):
    src = tmp_path / "source"
    make_source(src, n_sharepoint=6, n_gcs=3)
    index(src, clean_db)
    membership_change(src, "add_member", "grp-engineering", "u010")
    membership_change(src, "remove_member", "grp-engineering", "u007")
    s = index(src, clean_db)
    assert s["chunks_embedded"] == 0 and [s[k] for k in COUNTS] == [0, 0, 0, 0]
    assert members(clean_db, "grp-engineering") == {"u006", "u010"}
    assert s["cursors"]["directory"] == "dir:2"

    membership_change(src, "add_member", "grp-proj-atlas", "u011")
    membership_change(src, "remove_member", "grp-proj-atlas", "u011")
    membership_change(src, "add_member", "grp-hr", "u010")
    env = ev.indexer_env(clean_db, RAAS_KILL_AT="after_upsert_before_cursor", RAAS_RUNS_DIR=str(tmp_path / "runs"))
    proc = subprocess.run(ev.indexer_cmd(src, embedder="hash"), cwd=config.ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 137, proc.stderr
    assert dict(q(clean_db, "SELECT connector, cursor FROM index_cursors"))["directory"] == "dir:2"
    assert "u010" not in members(clean_db, "grp-hr")
    s = index(src, clean_db)
    assert s["cursors"]["directory"] == "dir:5"
    assert "u011" not in members(clean_db, "grp-proj-atlas") and "u010" in members(clean_db, "grp-hr")
    assert index(src, clean_db)["cursors"]["directory"] == "dir:5"
