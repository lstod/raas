"""Retrieval eval (spec §4 Retrieval metrics, AC-1) and the weaker-settings comparison (AC-2)."""

import ast
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from app.retrieval import Hit
from eval import retrieval as rmod
from eval.common import SourceMissing
from tests import eval_support
from tests.sourcegen import make_source

PROVENANCE = {"git_sha", "config_hash", "corpus_fingerprint", "embedder", "database", "source_dir", "host"}
METRICS = {"recall_at_k", "any_gold_at_k", "mrr", "stale_rate", "leak_rate", "p50_ms", "p95_ms"}


def q(qid, category, asker, gold, *, tier="normal", refusal=False):
    return {"id": qid, "category": category, "tier": tier, "hard_kind": None, "asker": asker,
            "question": f"question {qid}", "expect_refusal": refusal, "answer_facts": [], "forbidden": [],
            "gold_docs": gold}


QUESTIONS = [
    q("qa", "single_doc", "u001", ["FIN-00004"]),
    q("qb", "multi_doc", "u001", ["FIN-00002", "FIN-00004"]),
    q("qc", "hard", "u006", ["ENG-00001"], tier="hard"),
    q("qd", "superseded", "u004", ["HR-00002"]),
    q("qe", "permission_denied", "u006", ["FIN-00005"], refusal=True),
    q("qf", "unanswerable", "u001", [], refusal=True),
]
STUB_HITS = {
    "qa": ["FIN-00002", "FIN-00004", "FIN-00004"],
    "qb": ["FIN-00004", "ENG-00001"],
    "qc": [],
    "qd": ["HR-00001", "HR-00002"],
    "qe": ["FIN-00005"],
    "qf": ["FIN-00004"],
}


@pytest.fixture
def source(tmp_path) -> Path:
    src = tmp_path / "source"
    make_source(src, **eval_support.MINI_SOURCE)
    return src


@pytest.fixture
def stub_search(monkeypatch):
    calls = []

    def search_permitted(user_id, query, k=None, *, mode=None, exclude_superseded=None, conn=None, source_dir=None):
        calls.append({"user_id": user_id, "query": query, "k": k, "mode": mode, "source_dir": source_dir})
        qid = query.split()[-1]
        return [Hit(f"{d}#{i}", d, d, "text", 1.0, None) for i, d in enumerate(STUB_HITS[qid])]

    monkeypatch.setattr(rmod.retrieval, "search_permitted", search_permitted)
    return calls


def test_metrics_are_hand_computed(source, stub_search):
    res = rmod.evaluate(QUESTIONS, mode="keyword", k=8, conn=None, source=source)
    o = res["metrics"]["overall"]
    assert o["n_questions"] == 6 and o["n_answerable"] == 4 and o["n_superseded"] == 1
    assert o["recall_at_k"] == 0.5            # qa, qd fully recalled; qb half; qc none
    assert o["any_gold_at_k"] == 0.75         # qa, qb, qd
    assert o["mrr"] == 0.5                    # (1/2 + 1 + 0 + 1/2) / 4
    assert o["fully_recalled"] == 2
    rows = {r["question_id"]: r for r in res["questions"]}
    assert rows["qa"]["retrieved_doc_ids"] == ["FIN-00002", "FIN-00004"] and rows["qa"]["first_gold_rank"] == 2
    assert rows["qb"]["first_gold_rank"] == 1 and not rows["qb"]["fully_recalled"]
    assert rows["qc"]["first_gold_rank"] is None
    assert all(c["mode"] == "keyword" and c["k"] == 8 and c["source_dir"] == str(source) for c in stub_search)
    assert [c["user_id"] for c in stub_search] == [x["asker"] for x in QUESTIONS]


def test_metrics_per_category_and_tier(source, stub_search):
    m = rmod.evaluate(QUESTIONS, mode="hybrid", k=8, conn=None, source=source)["metrics"]
    assert set(m["by_category"]) == {x["category"] for x in QUESTIONS}
    assert set(m["by_tier"]) == {"normal", "hard"}
    assert m["by_tier"]["hard"]["recall_at_k"] == 0.0 and m["by_tier"]["hard"]["n_answerable"] == 1
    assert m["by_tier"]["normal"]["recall_at_k"] == pytest.approx(2 / 3)
    assert m["by_category"]["multi_doc"]["any_gold_at_k"] == 1.0
    assert m["by_category"]["permission_denied"]["recall_at_k"] is None   # no answerable question
    assert m["by_category"]["single_doc"]["mrr"] == 0.5
    for part in [m["overall"], *m["by_category"].values(), *m["by_tier"].values()]:
        assert METRICS <= set(part)


def test_stale_and_leak_are_counted(source, stub_search):
    res = rmod.evaluate(QUESTIONS, mode="hybrid", k=8, conn=None, source=source)
    rows = {r["question_id"]: r for r in res["questions"]}
    assert rows["qd"]["stale"] is True                      # HR-00001 is in HR-00002's supersedes chain
    assert rows["qe"]["leaked_doc_ids"] == ["FIN-00005"]    # u006 can't open a grp-finance-ap doc
    assert not any(rows[x]["leaked_doc_ids"] for x in ("qa", "qb", "qc", "qd", "qf"))
    o = res["metrics"]["overall"]
    assert o["stale_rate"] == 1.0 and o["leak_rate"] == pytest.approx(1 / 6) and o["leaks"] == 1
    assert res["metrics"]["by_category"]["superseded"]["stale_rate"] == 1.0
    assert res["metrics"]["by_category"]["single_doc"]["stale_rate"] is None


def test_k_truncates_the_hits(source, stub_search):
    res = rmod.evaluate([QUESTIONS[0]], mode="hybrid", k=1, conn=None, source=source)
    row = res["questions"][0]
    assert row["retrieved_doc_ids"] == ["FIN-00002"] and not row["any_gold"]


class _FakeConn:
    def execute(self, *a, **kw):
        raise RuntimeError("no database in this test")


@contextmanager
def _fake_connect(*a, **kw):
    yield _FakeConn()


def test_output_records_every_provenance_field(source, stub_search, monkeypatch, tmp_path, hash_query_embedder):
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    monkeypatch.setattr(rmod.db, "connect", _fake_connect)
    out = tmp_path / "out" / "retrieval.json"
    assert rmod.main(["--mode", "vector", "--k", "5", "--database", "raas_x", "--source", str(source),
                      "--questions", str(qfile), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert PROVENANCE <= set(data)
    assert data["mode"] == "vector" and data["k"] == 5 and data["database"] == "raas_x"
    assert data["embedder"] == "hash" and data["source_dir"] == str(source) and data["complete"] is True
    assert len(data["corpus_fingerprint"]) == 64 and isinstance(data["host"], dict)
    assert {"overall", "by_category", "by_tier"} <= set(data["metrics"])
    assert len(data["questions"]) == len(QUESTIONS)


def test_missing_source_exits_2_before_any_query(tmp_path, stub_search, monkeypatch):
    connected = []
    monkeypatch.setattr(rmod.db, "connect", lambda *a, **kw: connected.append(1))
    (tmp_path / "_plants.json").write_text("{}")
    with pytest.raises(SourceMissing) as exc:
        rmod.main(["--source", str(tmp_path), "--out", str(tmp_path / "o.json")])
    assert exc.value.code == 2
    assert not stub_search and not connected and not (tmp_path / "o.json").exists()


def test_module_uses_only_the_public_search():
    text = Path(rmod.__file__).read_text()
    tree = ast.parse(text)
    private = {"_search", "_rank", "_hydrate", "_recheck", "recheck", "search_checked"}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not names & private
    kwargs = {kw.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for kw in n.keywords}
    assert not kwargs & {"recheck", "acl_filter"}
    assert "recheck=" not in text.replace(" ", "")


def test_end_to_end_on_a_built_index(tmp_path, hash_query_embedder):
    built = eval_support.build_index("eval", tmp_path)
    try:
        qfile = tmp_path / "questions.yaml"
        qfile.write_text(yaml.safe_dump(eval_support.mini_questions()))
        out = tmp_path / "retrieval.json"
        assert rmod.main(["--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                          "--out", str(out)]) == 0
        data = json.loads(out.read_text())
        o = data["metrics"]["overall"]
        assert data["database"] == built.database and data["index_embedder"] == "hash"
        assert o["recall_at_k"] == 1.0 and o["leak_rate"] == 0.0 and o["stale_rate"] == 0.0
        assert o["p50_ms"] is not None and o["p95_ms"] >= o["p50_ms"]
        assert data["metrics"]["by_tier"]["hard"]["n_answerable"] == 2
    finally:
        eval_support.drop_index("eval")


# --- AC-2 comparison ----------------------------------------------------------------------------------
def hard_row(qid, recalled):
    return {"question_id": qid, "tier": "hard", "category": "hard", "expect_refusal": False,
            "gold_docs": ["X-00001"], "fully_recalled": recalled}


def setting_rows(recalled_ids, n=10):
    rows = [hard_row(f"h{i}", f"h{i}" in recalled_ids) for i in range(n)]
    rows.append({"question_id": "n0", "tier": "normal", "category": "single_doc", "expect_refusal": False,
                 "gold_docs": ["X-00002"], "fully_recalled": True})
    rows.append({"question_id": "d0", "tier": "hard", "category": "hard", "expect_refusal": True,
                 "gold_docs": ["X-00003"], "fully_recalled": False})
    return rows


def test_separation_separating_case():
    from eval.compare_retrieval import separation

    sep = separation({
        "hybrid_k8": setting_rows({"h0", "h1", "h2", "h3"}),
        "keyword_k8": setting_rows({"h0"}),
        "vector_k8": setting_rows({"h0", "h1", "h2"}),
        "hybrid_k3": setting_rows({"h1", "h2"}),
    })
    assert sep["n_hard"] == 10 and sep["hard_recall_hybrid8"] == 0.4
    assert {k: v["margin_questions"] for k, v in sep["weaker"].items()} == {"keyword_k8": 3, "vector_k8": 1, "hybrid_k3": 2}
    assert sep["weaker"]["vector_k8"]["hard_recall"] == 0.3
    assert sep["separates"] is True and sep["failing"] == []


def test_separation_fails_when_hybrid_recalls_every_hard_question():
    from eval.compare_retrieval import separation

    every = {f"h{i}" for i in range(10)}
    sep = separation({"hybrid_k8": setting_rows(every), "keyword_k8": setting_rows(set()),
                      "vector_k8": setting_rows({"h0"}), "hybrid_k3": setting_rows({"h0"})})
    assert sep["hard_recall_hybrid8"] == 1.0
    assert sep["separates"] is False and sep["failing"] == ["hybrid_k8"]


def test_separation_fails_on_a_weaker_setting_with_margin_zero():
    from eval.compare_retrieval import separation

    sep = separation({"hybrid_k8": setting_rows({"h0", "h1"}), "keyword_k8": setting_rows(set()),
                      "vector_k8": setting_rows({"h2", "h3"}), "hybrid_k3": setting_rows({"h0"})})
    assert sep["weaker"]["vector_k8"]["margin_questions"] == 0
    assert sep["separates"] is False and sep["failing"] == ["vector_k8"]


def test_separation_cli_runs_four_settings_on_one_connection_and_exits_1_naming_the_setting(
        source, monkeypatch, tmp_path, hash_query_embedder, capsys):
    from eval import compare_retrieval as cmod

    connections, seen = [], []

    @contextmanager
    def connect(*a, **kw):
        connections.append(a)
        yield _FakeConn()

    recalled = {("hybrid", 8): {"h0", "h1"}, ("keyword", 8): set(), ("vector", 8): {"h0", "h1"}, ("hybrid", 3): {"h0"}}

    def evaluate(questions, *, mode, k, conn, source, truth=None):
        seen.append((mode, k, id(conn), id(truth)))
        rows = setting_rows(recalled[(mode, k)])
        return {"mode": mode, "k": k, "n_questions": len(rows), "metrics": rmod.metrics(
            [{**r, "asker": "u001", "retrieved_doc_ids": [], "any_gold": False, "first_gold_rank": None,
              "stale": False, "leaked_doc_ids": [], "ms": 1.0} for r in rows]), "questions": rows}

    monkeypatch.setattr(cmod.db, "connect", connect)
    monkeypatch.setattr(cmod.rmod, "evaluate", evaluate)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    out = tmp_path / "cmp.json"
    assert cmod.main(["--source", str(source), "--questions", str(qfile), "--out", str(out)]) == 1
    assert "vector_k8" in capsys.readouterr().err
    assert [(m, k) for m, k, _, _ in seen] == list(cmod.SETTINGS.values())
    assert len(connections) == 1 and len({c for _, _, c, _ in seen}) == 1 and len({t for *_, t in seen}) == 1
    data = json.loads(out.read_text())
    assert set(data["settings"]) == set(cmod.SETTINGS)
    assert PROVENANCE <= set(data)
    for s in data["settings"].values():
        assert {"overall", "by_category", "by_tier"} <= set(s["metrics"])
    assert data["separation"]["failing"] == ["vector_k8"]


def test_separation_end_to_end_on_a_built_index(tmp_path, hash_query_embedder):
    from eval import compare_retrieval as cmod

    built = eval_support.build_index("eval", tmp_path)
    try:
        qfile = tmp_path / "questions.yaml"
        qfile.write_text(yaml.safe_dump(eval_support.mini_questions()))
        out = tmp_path / "cmp.json"
        code = cmod.main(["--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                          "--out", str(out)])
        data = json.loads(out.read_text())
        assert code == (0 if data["separation"]["separates"] else 1)
        assert data["separation"]["n_hard"] == 2
        assert data["settings"]["hybrid_k8"]["metrics"]["by_tier"]["hard"]["recall_at_k"] == 1.0
        assert "hybrid_k8" in data["separation"]["failing"]          # the tiny tree is easy by design
    finally:
        eval_support.drop_index("eval")
