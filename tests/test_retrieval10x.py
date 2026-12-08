"""10x retrieval eval (spec §4 10x eval, AC-13) with `scale_run`, the databases and the evaluator stubbed."""

import json
import shutil
from pathlib import Path

import pytest

from eval import retrieval10x as rx
from eval.common import SourceMissing
from tests import eval_support
from tests.sourcegen import make_source

EVIDENCE_BYTES = b'{"hashes": {"planted_docs": {"scaled": {"sha256": "abc", "documents": 1}}}}\n\n  '
PLANTED = {"sha256": "abc", "documents": 1}


_TEMPLATES: dict[int, Path] = {}


def _tree(dest: Path, seed: int = 0) -> None:
    """A copy of one fixed tree per seed: `make_source` stamps journal events with the clock, while the real
    generator is deterministic, so regenerations must be byte-identical copies."""
    if seed not in _TEMPLATES or not _TEMPLATES[seed].exists():
        import tempfile

        template = Path(tempfile.mkdtemp(prefix="raas-10x-template-")) / "source"
        make_source(template, **{**eval_support.MINI_SOURCE, "seed": seed})
        if seed:                          # the seed changes only bodies; source_sha hashes sidecars and journals
            side = sorted(template.rglob("*.md.meta.json"))[0]
            side.write_text(side.read_text().replace('"version": 1,', f'"version": {1 + seed},'))
        _TEMPLATES[seed] = template
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(_TEMPLATES[seed], dest)


class Env:
    def __init__(self, tmp: Path, monkeypatch):
        self.tmp = tmp
        self.state = {"exists": False, "documents": None, "chunks": None}
        self.scale_calls: list[Path] = []
        self.scale_exit = 1                     # RSS bar reached on a good build
        self.scale_seed = 0
        self.scale_docs = 16
        self.scale_raises = False
        self.pending = {"sharepoint": 0, "gcs": 0, "directory": 0}
        self.leak_10x = 0.0
        self.planted = dict(PLANTED)
        self.source_1x = tmp / "source"
        _tree(self.source_1x)
        rx_paths = {
            "SOURCE_10X": tmp / "runs" / "source-10x",
            "MARKER": tmp / "runs" / "10x-marker.json",
            "SCALE_EVIDENCE": tmp / "docs" / "evidence" / "scale-10x.json",
            "OUT": tmp / "docs" / "evidence" / "retrieval-10x.json",
        }
        for name, value in rx_paths.items():
            monkeypatch.setattr(rx, name, value)
        rx.SCALE_EVIDENCE.parent.mkdir(parents=True)
        rx.SCALE_EVIDENCE.write_bytes(EVIDENCE_BYTES)
        monkeypatch.setattr(rx, "generate_source", lambda dest: _tree(dest))
        monkeypatch.setattr(rx, "planted_hash", lambda source: dict(self.planted))
        monkeypatch.setattr(rx, "db_counts", lambda database: dict(self.state))
        monkeypatch.setattr(rx, "pending_journal", lambda database, source: dict(self.pending))
        monkeypatch.setattr(rx, "run_scale", self.run_scale)
        monkeypatch.setattr(rx, "evaluate_scale", self.evaluate_scale)

        def no_db(*a, **kw):
            raise AssertionError("the 10x tests must not open a database connection")

        monkeypatch.setattr(rx.db, "connect", no_db)
        monkeypatch.setattr(rx.psycopg, "connect", no_db)

    def run_scale(self, workdir: Path) -> int:
        self.scale_calls.append(Path(workdir))
        _tree(Path(workdir) / "source", seed=self.scale_seed)
        rx.SCALE_EVIDENCE.write_bytes(b"rewritten by scale_run")
        if self.scale_raises:
            raise RuntimeError("scale_run blew up")
        self.state = {"exists": True, "documents": self.scale_docs, "chunks": 40}
        return self.scale_exit

    def evaluate_scale(self, url, source, questions):
        ten = Path(source) == rx.SOURCE_10X
        overall = {"recall_at_k": 0.5 if ten else 0.6, "leak_rate": self.leak_10x if ten else 0.0,
                   "p50_ms": 3.0, "p95_ms": 9.0}
        return {"database": url.rsplit("/", 1)[-1], "source_dir": str(source), "second_hop": False,
                "documents": 16 if not ten else 160,
                "chunks": 40, "n_questions": len(questions), "complete": True,
                "metrics": {"overall": overall, "by_category": {}, "by_tier": {}}, "p50_ms": 3.0, "p95_ms": 9.0}

    def main(self) -> int:
        return rx.main(["--source", str(self.source_1x)])

    def out(self) -> dict:
        return json.loads(rx.OUT.read_text())


@pytest.fixture
def env(tmp_path, monkeypatch, hash_query_embedder) -> Env:
    return Env(tmp_path, monkeypatch)


def test_first_run_rebuilds_accepts_rss_exit_1_and_restores_scale_evidence(env):
    assert env.main() == 0
    assert len(env.scale_calls) == 1 and not env.scale_calls[0].exists()     # <tmp> removed
    assert rx.SCALE_EVIDENCE.read_bytes() == EVIDENCE_BYTES
    marker = json.loads(rx.MARKER.read_text())
    assert marker["source_sha"] == rx.source_sha(rx.SOURCE_10X)
    assert (marker["documents"], marker["chunks"], marker["scale_run_exit"]) == (16, 40, 1)
    assert env.out()["rebuilt_10x"] is True


def test_marker_hit_skips_the_rebuild(env):
    assert env.main() == 0
    assert env.main() == 0
    assert len(env.scale_calls) == 1
    assert env.out()["rebuilt_10x"] is False


def test_marker_mismatch_rebuilds_and_restores(env):
    env.state = {"exists": True, "documents": 16, "chunks": 40}
    rx.MARKER.parent.mkdir(parents=True, exist_ok=True)
    rx.MARKER.write_text(json.dumps({"source_sha": "stale", "documents": 16, "chunks": 40}))
    assert env.main() == 0
    assert len(env.scale_calls) == 1
    assert rx.SCALE_EVIDENCE.read_bytes() == EVIDENCE_BYTES


def test_marker_with_different_counts_rebuilds(env):
    assert env.main() == 0
    env.state = {"exists": True, "documents": 16, "chunks": 39}
    assert env.main() == 0
    assert len(env.scale_calls) == 2


def test_missing_database_rebuilds_even_with_a_matching_marker(env):
    assert env.main() == 0
    env.state = {"exists": False, "documents": None, "chunks": None}
    assert env.main() == 0
    assert len(env.scale_calls) == 2


def test_scale_run_that_raises_still_restores_the_evidence_file(env):
    env.scale_raises = True
    with pytest.raises(RuntimeError, match="blew up"):
        env.main()
    assert rx.SCALE_EVIDENCE.read_bytes() == EVIDENCE_BYTES
    assert not env.scale_calls[0].exists() and not rx.MARKER.exists()


def test_absent_evidence_file_stays_absent(env):
    rx.SCALE_EVIDENCE.unlink()
    assert env.main() == 1                          # planted_identical can't be checked
    assert not rx.SCALE_EVIDENCE.exists()
    data = env.out()
    assert data["ok"] is True and data["planted_identical"] is False


def test_source_mismatch_fails(env, capsys):
    env.scale_seed = 1
    assert env.main() == 1
    assert "source_mismatch" in capsys.readouterr().err
    assert not rx.MARKER.exists() and rx.SCALE_EVIDENCE.read_bytes() == EVIDENCE_BYTES


def test_short_document_count_fails(env, capsys):
    env.scale_docs = 15
    assert env.main() == 1
    assert "document_count" in capsys.readouterr().err
    assert not rx.MARKER.exists()


def test_pending_journal_fails(env, capsys):
    env.pending = {"sharepoint": 0, "gcs": 2, "directory": 0}
    assert env.main() == 1
    assert "pending_journal" in capsys.readouterr().err


def test_ok_is_false_when_the_10x_run_leaks(env):
    env.leak_10x = 0.0125
    assert env.main() == 1
    assert env.out()["ok"] is False


def test_planted_mismatch_exits_1(env):
    env.planted = {"sha256": "other", "documents": 1}
    assert env.main() == 1
    data = env.out()
    assert data["planted_identical"] is False and data["ok"] is True


def test_output_records_every_field(env):
    assert env.main() == 0
    data = env.out()
    assert {"host", "git_sha", "config_hash", "embedder", "1x", "10x", "recall_drop_overall", "ok"} <= set(data)
    for scale in ("1x", "10x"):
        assert {"database", "source_dir", "documents", "chunks", "metrics", "p50_ms", "p95_ms"} <= set(data[scale])
    assert data["10x"]["source_dir"] == str(rx.SOURCE_10X) and data["1x"]["source_dir"] == str(env.source_1x)
    assert data["10x"]["database"] == "raas_10x"
    assert data["recall_drop_overall"] == pytest.approx(0.1)
    assert data["embedder"] == "hash" and data["planted_identical"] is True and data["ok"] is True


def test_missing_1x_source_exits_2_before_generating(env, tmp_path):
    (env.source_1x / "_plants.json").unlink()
    with pytest.raises(SourceMissing):
        env.main()
    assert not rx.SOURCE_10X.exists() and not env.scale_calls


def test_source_sha_covers_sidecars_and_journals_not_bodies(tmp_path):
    src = tmp_path / "s"
    _tree(src)
    before = rx.source_sha(src)
    body = src / "sharepoint" / "finance" / "policies" / "fin-00004.md"
    body.write_text(body.read_text() + "x")
    assert rx.source_sha(src) == before
    side = body.with_name(body.name + ".meta.json")
    side.write_text(side.read_text() + " ")
    assert rx.source_sha(src) != before
    after_side = rx.source_sha(src)
    with open(src / "gcs" / "_notifications.jsonl", "a") as f:
        f.write("{}\n")
    assert rx.source_sha(src) != after_side
    assert len(rx.sidecars(src)) == 16


def test_db_counts_and_pending_journal_on_a_real_test_index(tmp_path):
    built = eval_support.build_index("eval", tmp_path)
    try:
        counts = rx.db_counts(built.database)
        assert counts["exists"] and counts["documents"] == 16 and counts["chunks"] > 0
        assert rx.pending_journal(built.database, built.source) == {"sharepoint": 0, "gcs": 0, "directory": 0}
        with open(built.source / "sharepoint" / "_delta.jsonl", "a") as f:
            f.write(json.dumps({"seq": 10_000, "op": "upsert", "path": "x.md"}) + "\n")
        assert rx.pending_journal(built.database, built.source)["sharepoint"] > 0
        assert rx.db_counts(eval_support.test_db_name("absent_10x"))["exists"] is False
    finally:
        eval_support.drop_index("eval")


def test_second_hop_each_scale_records_false_with_the_flag_on(tmp_path, monkeypatch, hash_query_embedder):
    from contextlib import contextmanager

    from app import config
    from app.retrieval import Hit
    from eval import retrieval as rmod

    data = json.loads(json.dumps(config.load()))
    data["retrieval"]["second_hop"]["enabled"] = True
    monkeypatch.setattr(config, "load", lambda: data)
    monkeypatch.setattr(rmod.hop, "search", lambda *a, **kw: pytest.fail("retrieval10x used the second hop"))
    searched = []

    def search_permitted(user_id, query, k=None, **kw):
        searched.append(query)
        return [Hit("FIN-00004#0", "FIN-00004", "F", "t", 1.0, None)]

    monkeypatch.setattr(rmod.retrieval, "search_permitted", search_permitted)

    class Counts:
        def execute(self, sql, *a, **kw):
            return self

        def fetchone(self):
            return (16,)

    @contextmanager
    def connect(*a, **kw):
        yield Counts()

    monkeypatch.setattr(rx.db, "connect", connect)
    src = tmp_path / "source"
    _tree(src)
    questions = eval_support.mini_questions()
    scale = rx.evaluate_scale("postgresql://h/raas_10x", src, questions)
    assert scale["second_hop"] is False and len(searched) == len(questions)


def test_second_hop_recorded_in_both_scales_of_the_output(env):
    assert env.main() == 0
    data = env.out()
    assert data["1x"]["second_hop"] is False and data["10x"]["second_hop"] is False
