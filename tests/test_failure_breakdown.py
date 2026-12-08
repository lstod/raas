"""Failure breakdown (spec §4 Ranks, Failure definitions, Causes, Breakdown, Recommendation; AC-1 to AC-7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app import db
from app.retrieval import Hit
from eval import failure_breakdown as fb
from tests import eval_support


def h(chunk_id: str, text: str = "filler text") -> Hit:
    return Hit(chunk_id, chunk_id.split("#")[0], "T", text, 1.0, None)


# --- ranks (T3) -----------------------------------------------------------------------------------------------
def test_ranks_question_row_matches_a_hand_computed_fixture():
    question = {"id": "q-x", "gold_docs": ["OPS-00019", "HR-00020", "FIN-09999"],
                "answer_facts": [["85.40", "85,40"], ["Southern  ARC"], ["never shown"]]}
    hits = [
        h("OPS-00019#1", "Corvane's Perth office reports into the southern arc region."),
        h("SAL-00001#0"),
        h("OPS-00019#0", "Rate is 85.40 per pallet."),
        h("HR-00020#2", "Again 85.40 here."),
    ]
    row = fb.question_ranks(question, hits)
    assert row == {
        "question_id": "q-x",
        "top40": ["OPS-00019#1", "SAL-00001#0", "OPS-00019#0", "HR-00020#2"],
        "gold_doc_ranks": {"OPS-00019": 1, "HR-00020": 4, "FIN-09999": None},   # first chunk of each doc
        "fact_ranks": [3, 1, None],                     # case- and whitespace-insensitive containment
    }


def test_ranks_cut_at_40():
    hits = [h(f"OPS-{i:05d}#0") for i in range(1, 46)]
    row = fb.question_ranks({"id": "q", "gold_docs": ["OPS-00041"], "answer_facts": []}, hits)
    assert len(row["top40"]) == 40 and row["gold_doc_ranks"] == {"OPS-00041": None} and row["fact_ranks"] == []


@pytest.fixture(scope="module")
def ranks_index(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fbranks")
    built = eval_support.build_index("fbranks", tmp)
    yield built, tmp
    eval_support.drop_index("fbranks")


def _ranks_questions(built) -> list[dict]:
    with db.connect(built.url) as conn:
        texts = dict(conn.execute("SELECT chunk_id, text FROM chunks WHERE doc_id = 'FIN-00004' ORDER BY chunk_id").fetchall())
    fact = " ".join(texts["FIN-00004#1"].split()[2:7]) if "FIN-00004#1" in texts else " ".join(texts["FIN-00004#0"].split()[2:7])
    qs = eval_support.mini_questions()
    single = next(q for q in qs if q["id"] == "q-single-001")
    single["gold_docs"] = ["FIN-00004", "ZZZ-99999"]
    single["answer_facts"] = [[fact.upper()], ["no chunk holds this phrase"]]
    return qs


def test_ranks_on_the_sourcegen_index(ranks_index, hash_query_embedder, tmp_path):
    built, _ = ranks_index
    qs = _ranks_questions(built)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(qs, sort_keys=False))
    out = tmp_path / "ranks.json"
    assert fb.main(["ranks", "--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                    "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["label"] == fb.RANKS_LABEL and "different HNSW build" in data["label"]
    assert {"git_sha", "config_hash", "corpus_fingerprint", "database", "embedder", "host", "vector_generic_plans",
            "created_at", "questions"} <= set(data)
    assert data["database"] == built.database and data["embedder"] == "hash" and data["vector_generic_plans"] == 0
    assert len(data["corpus_fingerprint"]) == 64
    answerable = [q for q in qs if not q["expect_refusal"]]
    assert [r["question_id"] for r in data["questions"]] == [q["id"] for q in answerable]

    row = next(r for r in data["questions"] if r["question_id"] == "q-single-001")
    with db.connect(built.url) as conn:
        texts = dict(conn.execute("SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)", (row["top40"],)).fetchall())
    # hand computation from the returned order and the chunk texts
    fin_rank = next(i for i, c in enumerate(row["top40"], start=1) if c.startswith("FIN-00004#"))
    fact = qs[0]["answer_facts"][0][0]
    fact_rank = next(i for i, c in enumerate(row["top40"], start=1) if fact.casefold() in " ".join(texts[c].split()).casefold())
    assert row["gold_doc_ranks"] == {"FIN-00004": fin_rank, "ZZZ-99999": None}
    assert row["fact_ranks"] == [fact_rank, None]
    assert len(row["top40"]) <= 40 and len(set(row["top40"])) == len(row["top40"])


def test_ranks_exit_1_on_a_generic_plan_and_write_nothing(ranks_index, hash_query_embedder, tmp_path, monkeypatch):
    built, _ = ranks_index
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(eval_support.mini_questions(), sort_keys=False))
    monkeypatch.setattr(fb.rmod, "vector_generic_plans", lambda conn: 2)
    out = tmp_path / "ranks.json"
    assert fb.main(["ranks", "--database", built.database, "--source", str(built.source), "--questions", str(qfile),
                    "--out", str(out)]) == 1
    assert not out.exists()


def test_ranks_missing_source_exits_2(tmp_path):
    from eval.common import SourceMissing

    with pytest.raises(SourceMissing):
        fb.main(["ranks", "--source", str(tmp_path / "nowhere"), "--out", str(tmp_path / "r.json")])
    assert not Path(tmp_path / "r.json").exists()
