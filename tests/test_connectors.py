"""AC-7: both connectors implement the interface, with sp:/gcs:/dir: cursors and doc+sidecar stats."""

import json
import os

import pytest

from connectors.base import Connector, ItemMissing, ItemUnreadable
from connectors.directory import DirectoryConnector
from connectors.gcs import GCSConnector
from connectors.sharepoint import SharePointConnector
from scripts.mutate_corpus import append_event, delete_doc, doc_files, membership_change, write_sidecar
from tests.sourcegen import make_source


@pytest.fixture
def source(tmp_path):
    make_source(tmp_path / "source", n_sharepoint=6, n_gcs=4)
    return tmp_path / "source"


@pytest.mark.parametrize("cls,prefix,count", [(SharePointConnector, "sp", 6), (GCSConnector, "gcs", 4)])
def test_changes_since_none_returns_every_live_item(source, cls, prefix, count):
    conn = cls(source)
    assert isinstance(conn, Connector)
    listed = sorted(ref.path for ref in conn.list_items())
    changes, cursor = conn.changes_since(None)
    assert len(listed) == count
    assert sorted(c.path for c in changes) == listed
    assert cursor == f"{prefix}:{count}" == conn.latest_cursor()
    assert not any(p.startswith("_") for p in listed)


@pytest.mark.parametrize("cls,prefix", [(SharePointConnector, "sp"), (GCSConnector, "gcs")])
def test_changes_since_cursor_returns_only_later_events(source, cls, prefix):
    conn = cls(source)
    _, cursor = conn.changes_since(None)
    assert conn.changes_since(cursor) == ([], cursor)
    path = sorted(r.path for r in conn.list_items())[0]
    _, meta = conn.read(path)
    write_sidecar(source, conn.name, path, {**meta, "acl": ["grp-legal"]})
    from scripts.mutate_corpus import doc_event

    ev = doc_event(source, conn.name, path, "acl", meta.get("generation"))
    deleted = sorted(r.path for r in conn.list_items())[1]
    ev2 = delete_doc(source, conn.name, deleted)
    changes, new_cursor = conn.changes_since(cursor)
    assert [(c.path, c.kind, c.seq) for c in changes] == [(path, "acl", ev["seq"]), (deleted, "delete", ev2["seq"])]
    assert new_cursor == f"{prefix}:{ev2['seq']}"
    with pytest.raises(ValueError):
        conn.changes_since("bogus:3")
    with pytest.raises(ItemMissing):
        conn.read(deleted)


def test_gcs_journal_uses_notification_names(source):
    lines = [json.loads(line) for line in (source / "gcs" / "_notifications.jsonl").read_text().splitlines()]
    assert {e["event"] for e in lines} == {"OBJECT_FINALIZE"}
    assert all("object" in e and "generation" in e for e in lines)


def test_stat_covers_sidecar(source):
    conn = SharePointConnector(source)
    ref = next(iter(conn.list_items()))
    doc, side = doc_files(source, "sharepoint", ref.path)
    assert ref.size == doc.stat().st_size + side.stat().st_size
    st = side.stat()
    os.utime(side, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    after = conn.stat(ref.path)
    assert after.mtime_ns != ref.mtime_ns
    side.unlink()
    assert conn.stat(ref.path) is None
    assert ref.path not in {r.path for r in conn.list_items()}
    with pytest.raises(ItemMissing):
        conn.read(ref.path)


def test_only_an_absent_file_is_missing(source):
    conn = SharePointConnector(source)
    a, b, c, d = sorted(r.path for r in conn.list_items())[:4]
    doc, side = doc_files(source, "sharepoint", a)
    side.write_text(side.read_text()[:20])  # half-written sidecar
    with pytest.raises(ItemUnreadable):
        conn.read(a)
    doc, side = doc_files(source, "sharepoint", b)
    side.write_text('["not", "an", "object"]')
    with pytest.raises(ItemUnreadable):
        conn.read(b)
    doc, _ = doc_files(source, "sharepoint", c)
    doc.write_bytes(b"\xff\xfe broken utf-8")
    with pytest.raises(ItemUnreadable):
        conn.read(c)
    doc, _ = doc_files(source, "sharepoint", d)
    doc.unlink()
    with pytest.raises(ItemMissing):
        conn.read(d)
    with pytest.raises(ItemMissing):
        conn.read("finance/policies/never-existed.md")
    with pytest.raises(ItemMissing):
        conn.read("finance/nowhere/never-existed.md")


@pytest.mark.parametrize("cls,journal", [(SharePointConnector, "sharepoint"), (GCSConnector, "gcs")])
def test_journal_paths_must_stay_inside_the_root(source, cls, journal):
    conn = cls(source)
    _, cursor = conn.changes_since(None)
    key = "path" if journal == "sharepoint" else "object"
    extra = {"op": "upsert"} if journal == "sharepoint" else {"event": "OBJECT_FINALIZE", "generation": 1}
    inside = sorted(r.path for r in conn.list_items())[0]
    for bad in ("../outside.md", "/etc/passwd.md", "a/../../outside.md", "..\\outside.md"):
        append_event(source, journal, {**extra, key: bad})
    ok = append_event(source, journal, {**extra, key: inside})
    changes, new_cursor = conn.changes_since(cursor)
    assert [(c.path, c.seq) for c in changes] == [(inside, ok["seq"])]
    assert new_cursor == f"{conn.prefix}:{ok['seq']}"
    with pytest.raises(ValueError, match="escapes"):
        conn.read("../outside.md")
    with pytest.raises(ValueError, match="escapes"):
        conn.stat("/etc/passwd.md")


def test_torn_journal_line_is_ignored(source):
    conn = SharePointConnector(source)
    with (source / "sharepoint" / "_delta.jsonl").open("a") as fh:
        fh.write('{"seq": 99, "op": "ups')
    assert conn.latest_cursor() == "sp:6"


def test_directory_connector(source):
    d = DirectoryConnector(source)
    assert ("grp-finance-ap", "u003") in d.members()
    assert d.changes_since(None) == ([], "dir:0")
    membership_change(source, "add_member", "grp-engineering", "u010")
    membership_change(source, "remove_member", "grp-engineering", "u010")
    append_event(source, "directory", {"op": "rename_group", "group": "x"})
    changes, cursor = d.changes_since("dir:0")
    assert [(c.op, c.member, c.seq) for c in changes] == [("add_member", "u010", 1), ("remove_member", "u010", 2)]
    assert cursor == "dir:3"
    assert d.changes_since("dir:1")[0][0].op == "remove_member"
    assert ("grp-engineering", "u010") not in d.members()
