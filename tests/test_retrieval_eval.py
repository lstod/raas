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


@pytest.fixture
def force_generic_plans(monkeypatch):
    """The plan-cache defect put back: the vector ranker's query runs under plan_cache_mode = force_generic_plan."""
    original = rmod.retrieval._vector_settings

    def settings(conn, candidates):
        original(conn, candidates)
        conn.execute("SET LOCAL plan_cache_mode = force_generic_plan")

    monkeypatch.setattr(rmod.retrieval, "_vector_settings", settings)


def spy_vector_plans(monkeypatch) -> list[tuple[int, int]]:
    """(generic, custom) plans of the prepared vector statements, read where the run reads `vector_generic_plans`,
    so a 0 can be told apart from a statement that was never prepared."""
    seen = []
    original = rmod.vector_generic_plans

    def spy(conn):
        rows = conn.execute("SELECT statement, custom_plans FROM pg_prepared_statements", prepare=False).fetchall()
        generic = original(conn)
        seen.append((generic, sum(c for s, c in rows if "<=>" in s)))
        return generic

    monkeypatch.setattr(rmod, "vector_generic_plans", spy)
    return seen


def test_output_records_every_provenance_field(source, stub_search, monkeypatch, tmp_path, hash_query_embedder):
    monkeypatch.setattr(rmod.hop, "settings", lambda: {"enabled": False, "max_terms": 6, "max_df": 40, "slots": 3})
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    monkeypatch.setattr(rmod.db, "connect", _fake_connect)
    monkeypatch.setattr(rmod, "vector_generic_plans", lambda conn: 0)
    out = tmp_path / "out" / "retrieval.json"
    assert rmod.main(["--mode", "vector", "--k", "5", "--database", "raas_x", "--source", str(source),
                      "--questions", str(qfile), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert PROVENANCE <= set(data)
    assert data["mode"] == "vector" and data["k"] == 5 and data["database"] == "raas_x"
    assert data["embedder"] == "hash" and data["source_dir"] == str(source) and data["complete"] is True
    assert data["vector_generic_plans"] == 0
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


def test_end_to_end_on_a_built_index(tmp_path, hash_query_embedder, monkeypatch):
    plans = spy_vector_plans(monkeypatch)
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
        assert data["vector_generic_plans"] == 0
        [(generic, custom)] = plans
        assert generic == 0 and custom >= 1, plans             # the vector statement was prepared and re-planned
    finally:
        eval_support.drop_index("eval")


def test_vector_generic_plans_counts_a_forced_generic_plan(tmp_path, hash_query_embedder, force_generic_plans):
    built = eval_support.build_index("eval", tmp_path)
    try:
        qfile = tmp_path / "questions.yaml"
        qfile.write_text(yaml.safe_dump(eval_support.mini_questions()))
        out = tmp_path / "retrieval.json"
        assert rmod.main(["--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                          "--out", str(out)]) == 0
        assert json.loads(out.read_text())["vector_generic_plans"] > 0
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
              "stale": False, "leaked_doc_ids": [], "ms": 1.0} for r in rows]), "questions": rows,
                "second_hop": False}

    monkeypatch.setattr(cmod.db, "connect", connect)
    monkeypatch.setattr(cmod.rmod, "evaluate", evaluate)
    generic_conns = []
    monkeypatch.setattr(cmod.rmod, "vector_generic_plans", lambda conn: generic_conns.append(id(conn)) or 0)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    out = tmp_path / "cmp.json"
    assert cmod.main(["--source", str(source), "--questions", str(qfile), "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert "vector_k8" in err and "vector_generic_plans" not in err
    assert [(m, k) for m, k, _, _ in seen] == list(cmod.SETTINGS.values())
    assert len(connections) == 1 and len({c for _, _, c, _ in seen}) == 1 and len({t for *_, t in seen}) == 1
    assert generic_conns == [seen[0][2]]
    data = json.loads(out.read_text())
    assert set(data["settings"]) == set(cmod.SETTINGS)
    assert PROVENANCE <= set(data)
    assert data["vector_generic_plans"] == 0
    for s in data["settings"].values():
        assert {"overall", "by_category", "by_tier"} <= set(s["metrics"])
    assert data["separation"]["failing"] == ["vector_k8"]


def test_separation_cli_exits_1_when_the_vector_ranker_used_a_generic_plan(
        source, monkeypatch, tmp_path, hash_query_embedder, capsys):
    from eval import compare_retrieval as cmod

    @contextmanager
    def connect(*a, **kw):
        yield _FakeConn()

    recalled = {("hybrid", 8): {"h0", "h1"}, ("keyword", 8): set(), ("vector", 8): {"h0"}, ("hybrid", 3): {"h0"}}

    def evaluate(questions, *, mode, k, conn, source, truth=None):
        rows = setting_rows(recalled[(mode, k)])
        return {"mode": mode, "k": k, "n_questions": len(rows), "metrics": rmod.metrics(
            [{**r, "asker": "u001", "retrieved_doc_ids": [], "any_gold": False, "first_gold_rank": None,
              "stale": False, "leaked_doc_ids": [], "ms": 1.0} for r in rows]), "questions": rows,
                "second_hop": False}

    monkeypatch.setattr(cmod.db, "connect", connect)
    monkeypatch.setattr(cmod.rmod, "evaluate", evaluate)
    monkeypatch.setattr(cmod.rmod, "vector_generic_plans", lambda conn: 3)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    out = tmp_path / "cmp.json"
    assert cmod.main(["--source", str(source), "--questions", str(qfile), "--out", str(out)]) == 1
    assert "vector_generic_plans is 3" in capsys.readouterr().err
    data = json.loads(out.read_text())
    assert data["separation"]["separates"] is True and data["vector_generic_plans"] == 3


def test_separation_end_to_end_on_a_built_index(tmp_path, hash_query_embedder, monkeypatch, capsys):
    from eval import compare_retrieval as cmod

    plans = spy_vector_plans(monkeypatch)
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
        assert data["vector_generic_plans"] == 0 and "vector_generic_plans" not in capsys.readouterr().err
        [(generic, custom)] = plans
        assert generic == 0 and custom >= 1, plans
    finally:
        eval_support.drop_index("eval")


def test_separation_end_to_end_records_a_forced_generic_plan(tmp_path, hash_query_embedder, force_generic_plans,
                                                              capsys):
    from eval import compare_retrieval as cmod

    built = eval_support.build_index("eval", tmp_path)
    try:
        qfile = tmp_path / "questions.yaml"
        qfile.write_text(yaml.safe_dump(eval_support.mini_questions()))
        out = tmp_path / "cmp.json"
        assert cmod.main(["--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                          "--out", str(out)]) == 1
        generic = json.loads(out.read_text())["vector_generic_plans"]
        assert generic > 0 and f"vector_generic_plans is {generic}" in capsys.readouterr().err
    finally:
        eval_support.drop_index("eval")


# --- second hop stays opt-in (AC-15) --------------------------------------------------------------------------
def second_hop_config(monkeypatch, enabled: bool) -> None:
    from app import config

    data = json.loads(json.dumps(config.load()))
    data["retrieval"]["second_hop"]["enabled"] = enabled
    monkeypatch.setattr(config, "load", lambda: data)


@pytest.fixture
def stub_hop(monkeypatch):
    from app.second_hop import SecondHop

    calls = []

    def search(user_id, question, k=None, *, mode=None, conn=None, source_dir=None, enabled=None, **kw):
        calls.append({"user_id": user_id, "k": k, "mode": mode, "enabled": enabled})
        return SecondHop([Hit("ENG-00001#0", "ENG-00001", "E", "t", 1.0, None),
                          Hit("FIN-00004#2", "FIN-00004", "F", "t", 1.0, None)], [], fired=True, added=["FIN-00004#2"])

    monkeypatch.setattr(rmod.hop, "search", search)
    return calls


def test_second_hop_true_scores_the_merged_list(source, stub_search, stub_hop):
    res = rmod.evaluate([QUESTIONS[0]], mode="keyword", k=8, conn=None, source=source, second_hop=True)
    row = res["questions"][0]
    assert res["second_hop"] is True and not stub_search
    assert stub_hop == [{"user_id": "u001", "k": 8, "mode": "keyword", "enabled": True}]
    assert row["retrieved_chunk_ids"] == ["ENG-00001#0", "FIN-00004#2"] and row["first_gold_rank"] == 2
    assert row["fully_recalled"] is True and row["ms"] >= 0


def test_second_hop_false_scores_search_permitted(source, stub_search, stub_hop, monkeypatch):
    second_hop_config(monkeypatch, True)
    res = rmod.evaluate([QUESTIONS[0]], mode="keyword", k=8, conn=None, source=source)
    assert res["second_hop"] is False and stub_hop == [] and len(stub_search) == 1
    assert res["questions"][0]["retrieved_chunk_ids"] == ["FIN-00002#0", "FIN-00004#1", "FIN-00004#2"]


@pytest.mark.parametrize("enabled", [False, True])
def test_second_hop_cli_config_follows_the_flag_and_on_off_override_it(monkeypatch, enabled, tmp_path):
    second_hop_config(monkeypatch, enabled)
    assert rmod.second_hop_flag("config") is enabled
    assert rmod.second_hop_flag("on") is True and rmod.second_hop_flag("off") is False
    with pytest.raises(ValueError):
        rmod.second_hop_flag("yes")
    seen = []
    monkeypatch.setattr(rmod, "run", lambda **kw: seen.append(kw["second_hop"]) or {
        "mode": "hybrid", "k": 8, "second_hop": kw["second_hop"], "vector_generic_plans": 0,
        "metrics": {"overall": {"recall_at_k": 1, "mrr": 1, "stale_rate": 0, "leak_rate": 0, "p95_ms": 1},
                    "by_tier": {}}})
    for argv in ([], ["--second-hop", "config"], ["--second-hop", "on"], ["--second-hop", "off"]):
        assert rmod.main(argv) == 0
    assert seen == [enabled, enabled, True, False]


def test_second_hop_output_records_the_setting(source, stub_search, stub_hop, monkeypatch, tmp_path,
                                               hash_query_embedder):
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    monkeypatch.setattr(rmod.db, "connect", _fake_connect)
    monkeypatch.setattr(rmod, "vector_generic_plans", lambda conn: 0)
    for flag, expected in (("on", True), ("off", False)):
        out = tmp_path / f"r-{flag}.json"
        assert rmod.main(["--database", "raas_x", "--source", str(source), "--questions", str(qfile), "--out", str(out),
                          "--second-hop", flag]) == 0
        assert json.loads(out.read_text())["second_hop"] is expected


def test_second_hop_compare_retrieval_stays_first_hop_with_the_flag_on(source, stub_search, monkeypatch, tmp_path,
                                                                       hash_query_embedder):
    from eval import compare_retrieval as cmod

    second_hop_config(monkeypatch, True)
    monkeypatch.setattr(rmod.hop, "search", lambda *a, **kw: pytest.fail("compare_retrieval used the second hop"))
    monkeypatch.setattr(cmod.db, "connect", _fake_connect)
    monkeypatch.setattr(cmod.rmod, "vector_generic_plans", lambda conn: 0)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS))
    out = tmp_path / "cmp.json"
    cmod.main(["--database", "raas_x", "--source", str(source), "--questions", str(qfile), "--out", str(out)])
    settings = json.loads(out.read_text())["settings"]
    assert set(settings) == set(cmod.SETTINGS) and stub_search
    assert all(s["second_hop"] is False for s in settings.values())
