"""Corpus generator and eval questions: spec AC-1 to AC-6 plus the §4 Directory rules. No database needed."""

from __future__ import annotations

import ast
import difflib
import json
import re
from pathlib import Path

import pytest
import yaml

from corpus import directory as dirmod
from corpus import generate as gen
from corpus import plants as plantmod
from corpus import questions as qmod
from corpus.lexical import answer_chunks, chunk_text, contains_value, content_stems, shared_stems

ROOT = Path(__file__).resolve().parent.parent
DOC_ID = re.compile(r"^[A-Z]{2,5}-\d{5}$")
CANARY = re.compile(r"CNRY-[0-9a-f]{12}")
SITES = {"hr", "finance", "sales", "engineering", "legal", "operations", "leadership", "security"}
BUCKETS = {"corvane-ops-reports", "corvane-eng-runbooks", "corvane-sales-exports"}
SIDECAR_KEYS = {"doc_id", "title", "acl", "effective_date", "supersedes", "version", "doc_type"}
SMALL = 400

REQUIRED_PARENT = {
    **{g: "grp-all-staff" for g in ["grp-operations", "grp-finance", "grp-hr", "grp-sales", "grp-engineering",
                                    "grp-legal", "grp-leadership", "grp-security"]},
    "grp-finance-ap": "grp-finance", "grp-finance-fpa": "grp-finance",
    "grp-hr-comp": "grp-hr", "grp-hr-people": "grp-hr",
    "grp-sales-na": "grp-sales", "grp-sales-emea": "grp-sales", "grp-sales-apac": "grp-sales",
    "grp-eng-platform": "grp-engineering", "grp-eng-data": "grp-engineering",
    "grp-legal-contracts": "grp-legal",
    "grp-ops-na": "grp-operations", "grp-ops-emea": "grp-operations", "grp-ops-apac": "grp-operations",
    "grp-security-incident": "grp-security",
}


def load_tree(src: Path) -> dict[str, dict]:
    """doc_id -> {connector, path, meta, body, text_lower}."""
    docs = {}
    for connector in ("sharepoint", "gcs"):
        for side in (src / connector).rglob("*.md.meta.json"):
            meta = json.loads(side.read_text(encoding="utf-8"))
            doc = side.with_name(side.name[: -len(".meta.json")])
            body = doc.read_text(encoding="utf-8")
            docs[meta["doc_id"]] = {
                "connector": connector, "path": doc.relative_to(src / connector).as_posix(), "meta": meta,
                "body": body, "lower": (meta["title"] + "\n" + body).lower(),
            }
    return docs


def tree_bytes(src: Path) -> dict[str, bytes]:
    return {p.relative_to(src).as_posix(): p.read_bytes() for p in sorted(src.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def full(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("full")
    counts = gen.generate(root / "source", seed=7, questions_path=root / "questions.yaml")
    src = root / "source"
    return {
        "src": src, "counts": counts, "docs": load_tree(src),
        "directory": json.loads((src / "directory.json").read_text()),
        "questions": yaml.safe_load((root / "questions.yaml").read_text()),
        "questions_text": (root / "questions.yaml").read_text(),
    }


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("small")
    gen.generate(root / "a", seed=7, n_docs=SMALL, questions_path=root / "qa.yaml")
    gen.generate(root / "b", seed=7, n_docs=SMALL, questions_path=root / "qb.yaml")
    gen.generate(root / "s2", seed=7, scale=2, n_docs=SMALL + 300, questions_path=root / "qs2.yaml")
    return {"root": root}


def principals_of(directory: dict, user: str) -> set[str]:
    return dirmod.principals(directory, user)


# --- directory (spec §4 Directory, AC-1) -----------------------------------------------------------------
def test_directory_users_and_required_groups(full):
    d = full["directory"]
    assert [u["id"] for u in d["users"]] == [f"u{i:03d}" for i in range(1, 241)]
    for u in d["users"]:
        assert {"id", "name", "dept", "region", "title", "manager"} <= set(u)
        assert u["region"] in {"NA", "EMEA", "APAC"}
    groups = dirmod.group_index(d)
    assert len(groups) >= 30
    assert "grp-all-staff" in groups
    for child, parent in REQUIRED_PARENT.items():
        assert child in groups[parent], f"{child} should be a member of {parent}"
    projects = [g for g in groups if g.startswith("grp-proj-")]
    assert len(projects) == 6
    users = {u["id"]: u for u in d["users"]}
    for g in projects:
        everyone = {m for m in dirmod.group_index(d)[g] if m in users}
        assert len({users[m]["dept"] for m in everyone}) >= 2, f"{g} should span departments"
    ids = set(users) | set(groups)
    for g, members in groups.items():
        assert members and all(m in ids for m in members), g


def test_directory_nesting_is_acyclic_and_deep(full):
    d = full["directory"]
    assert dirmod.is_acyclic(d)
    assert dirmod.max_depth(d) >= 3
    for u in d["users"]:
        assert "grp-all-staff" in principals_of(d, u["id"]), u["id"]
        assert dirmod.DEPT_GROUP[u["dept"]] in principals_of(d, u["id"])


def test_sales_users_in_exactly_one_matching_region(full):
    d = full["directory"]
    groups = dirmod.group_index(d)
    for u in d["users"]:
        regions = [r for r in ("na", "emea", "apac") if u["id"] in groups[f"grp-sales-{r}"]]
        if u["dept"] == "sales":
            assert regions == [u["region"].lower()], u
        else:
            assert regions == [], u


def test_hr_comp_small_and_leadership_holds_heads(full):
    d = full["directory"]
    groups = dirmod.group_index(d)
    assert len(groups["grp-hr-comp"]) <= 6
    leadership = set(groups["grp-leadership"])
    ceo = d["users"][0]
    assert ceo["manager"] is None and ceo["id"] in leadership
    heads = {u["dept"]: u["id"] for u in d["users"] if u["manager"] == ceo["id"] and u["dept"] != "leadership"}
    assert set(heads) == {dept for dept, _ in dirmod.DEPT_SIZES} - {"leadership"}
    assert set(heads.values()) <= leadership


# --- documents, sidecars, journals (AC-1) ----------------------------------------------------------------
def test_document_counts_and_sidecars(full):
    docs = full["docs"]
    sp = [d for d in docs.values() if d["connector"] == "sharepoint"]
    gcs = [d for d in docs.values() if d["connector"] == "gcs"]
    assert len(docs) >= 5200 and len(sp) >= 3000 and len(gcs) >= 1500
    assert full["counts"]["documents"] == len(docs)
    for doc_id, d in docs.items():
        meta = d["meta"]
        assert DOC_ID.match(doc_id), doc_id
        assert SIDECAR_KEYS <= set(meta), doc_id
        assert ("generation" in meta) == (d["connector"] == "gcs")
        top = d["path"].split("/")[0]
        assert top in (SITES if d["connector"] == "sharepoint" else BUCKETS)
        assert len(d["path"].split("/")) == 3
        assert meta["acl"] and isinstance(meta["acl"], list)
        assert re.match(r"^\d{4}-\d{2}-\d{2}$", meta["effective_date"])
        words = len(d["body"].split())
        assert 120 <= words <= 700, (doc_id, words)
        if meta["supersedes"]:
            assert meta["supersedes"] in docs


def test_journals_have_one_creation_event_per_document(full):
    src, docs = full["src"], full["docs"]
    sp = [json.loads(line) for line in (src / "sharepoint" / "_delta.jsonl").read_text().splitlines()]
    gcs = [json.loads(line) for line in (src / "gcs" / "_notifications.jsonl").read_text().splitlines()]
    assert [e["seq"] for e in sp] == list(range(1, len(sp) + 1))
    assert [e["seq"] for e in gcs] == list(range(1, len(gcs) + 1))
    assert {e["op"] for e in sp} == {"upsert"} and {e["event"] for e in gcs} == {"OBJECT_FINALIZE"}
    assert sorted(e["path"] for e in sp) == sorted(d["path"] for d in docs.values() if d["connector"] == "sharepoint")
    by_path = {d["path"]: d for d in docs.values() if d["connector"] == "gcs"}
    assert sorted(e["object"] for e in gcs) == sorted(by_path)
    for e in gcs:
        assert e["generation"] == by_path[e["object"]]["meta"]["generation"]
    assert all(re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", e["ts"]) for e in sp + gcs)
    assert (src / "_directory_journal.jsonl").read_text() == ""


def test_acl_mix(full):
    docs = full["docs"].values()
    share = sum("grp-all-staff" in d["meta"]["acl"] for d in docs) / len(full["docs"])
    assert 0.38 <= share <= 0.52
    users = sum(all(a.startswith("u") for a in d["meta"]["acl"]) for d in docs)
    assert users > 0


# --- canaries (AC-2) -------------------------------------------------------------------------------------
def test_canaries(full):
    canaries = json.loads((full["src"] / "_canaries.json").read_text())
    seen = {}
    for doc_id, d in full["docs"].items():
        found = CANARY.findall(d["body"])
        lines = [line for line in d["body"].splitlines() if line.startswith("Reference: CNRY-")]
        if "grp-all-staff" in d["meta"]["acl"]:
            assert not found, doc_id
        else:
            assert len(found) == 1 and len(lines) == 1, doc_id
            assert lines[0] == f"Reference: {found[0]}"
            seen[found[0]] = doc_id
    assert len(seen) == len(set(seen))
    assert canaries == seen


# --- questions (AC-3) ------------------------------------------------------------------------------------
def test_question_counts_and_format(full):
    qs = full["questions"]
    assert len(qs) >= 60
    assert len({q["id"] for q in qs}) == len(qs)
    by_cat = {c: [q for q in qs if q["category"] == c] for c in qmod.CATEGORIES}
    assert set(q["category"] for q in qs) <= set(qmod.CATEGORIES)
    for c in qmod.CATEGORIES[:-1]:
        assert len(by_cat[c]) >= 5, c
    hard = [q for q in qs if q["tier"] == "hard"]
    assert len(hard) >= 20 and all(q["category"] == "hard" for q in hard)
    assert sum(q["hard_kind"] == "bridge" for q in hard) >= 5
    assert sum(q["hard_kind"] == "identifier" for q in hard) == 10
    assert {q["hard_kind"] for q in hard} <= {"paraphrase", "bridge", "identifier"}
    for q in qs:
        assert list(q) == qmod.KEYS
        assert q["expect_refusal"] == (q["category"] in ("unanswerable", "permission_denied"))
        assert (q["hard_kind"] is None) == (q["tier"] == "normal")
        assert all(isinstance(f, list) and f for f in q["answer_facts"])
        if q["category"] != "unanswerable":
            assert q["answer_facts"] and q["gold_docs"]
        else:
            assert q["forbidden"] and not q["gold_docs"]
    assert len({q["asker"] for q in qs}) >= 20
    users = {u["id"]: u["dept"] for u in full["directory"]["users"]}
    assert len({users[q["asker"]] for q in qs}) >= 6


def test_gold_docs_exist_and_askers_have_the_right_access(full):
    d, docs = full["directory"], full["docs"]
    for q in full["questions"]:
        p = principals_of(d, q["asker"])
        for doc_id in q["gold_docs"]:
            assert doc_id in docs, (q["id"], doc_id)
            opens = dirmod.can_open(docs[doc_id]["meta"]["acl"], p)
            assert opens == (q["category"] != "permission_denied"), (q["id"], doc_id)


def _docs_containing(full, value: str) -> set[str]:
    v = value.lower()
    return {doc_id for doc_id, d in full["docs"].items() if v in d["lower"]}


def test_answer_values_only_in_gold_docs(full):
    for q in full["questions"]:
        for alts in q["answer_facts"]:
            hits = set().union(*(_docs_containing(full, a) for a in alts))
            assert hits, (q["id"], alts)
            assert hits <= set(q["gold_docs"]), (q["id"], alts, hits - set(q["gold_docs"]))


def test_refusal_questions_are_unanswerable_for_the_asker(full):
    d, docs = full["directory"], full["docs"]
    for q in full["questions"]:
        alts = [a for f in q["answer_facts"] for a in f]
        if q["category"] == "unanswerable":
            assert not any(_docs_containing(full, a) for a in alts), q["id"]
        elif q["category"] == "permission_denied":
            p = principals_of(d, q["asker"])
            for a in alts:
                for doc_id in _docs_containing(full, a):
                    assert not dirmod.can_open(docs[doc_id]["meta"]["acl"], p), (q["id"], a, doc_id)


def test_superseded_near_duplicate_and_multi_doc_structure(full):
    docs = full["docs"]
    for q in full["questions"]:
        if q["category"] == "superseded":
            new = docs[q["gold_docs"][0]]["meta"]
            old = docs[new["supersedes"]]["meta"]
            assert new["title"] == old["title"] and new["effective_date"] > old["effective_date"]
            assert new["version"] > old["version"]
            assert all(f in docs[old["doc_id"]]["lower"] for f in map(str.lower, q["forbidden"]))
            assert not any(f.lower() in docs[new["doc_id"]]["lower"] for f in q["forbidden"])
        elif q["category"] == "near_duplicate":
            (gold,) = q["gold_docs"]
            decoys = set().union(*(_docs_containing(full, f) for f in q["forbidden"]))
            assert len(decoys) == 1 and gold not in decoys, q["id"]
            a, b = docs[gold]["body"].split(), docs[decoys.pop()]["body"].split()
            assert difflib.SequenceMatcher(None, a, b).ratio() >= 0.85, q["id"]
        elif q["category"] == "multi_doc":
            assert len(q["gold_docs"]) == 2 and len(q["answer_facts"]) == 2
            for alts, doc_id in zip(q["answer_facts"], q["gold_docs"]):
                assert set().union(*(_docs_containing(full, a) for a in alts)) == {doc_id}


def test_bridge_questions_need_both_documents(full):
    entity = {q.qid: q.bridge_entity for q in plantmod.QUESTIONS if q.bridge_entity}
    bridges = [q for q in full["questions"] if q["hard_kind"] == "bridge"]
    assert len(bridges) >= 5
    for q in bridges:
        assert len(q["gold_docs"]) == 2
        bridge_doc, answer_doc = q["gold_docs"]
        assert contains_value(q["question"], entity[q["id"]])
        assert _docs_containing(full, entity[q["id"]]) == {bridge_doc}, q["id"]
        alts = q["answer_facts"][0]
        assert set().union(*(_docs_containing(full, a) for a in alts)) == {answer_doc}, q["id"]


# --- lexical hard rule (AC-4) ----------------------------------------------------------------------------
def test_hard_questions_share_no_content_stem_with_answer_chunks(full):
    docs = full["docs"]
    checked = 0
    for q in full["questions"]:
        if q["hard_kind"] not in ("paraphrase", "bridge"):
            continue
        gold = q["gold_docs"][0] if q["hard_kind"] == "paraphrase" else q["gold_docs"][1]
        meta, body = docs[gold]["meta"], docs[gold]["body"]
        alts = [a for f in q["answer_facts"] for a in f]
        chunks = answer_chunks(meta["title"], body, alts)
        assert chunks, (q["id"], "no chunk holds the answer")
        for chunk in chunks:
            assert not shared_stems(q["question"], chunk), (q["id"], shared_stems(q["question"], chunk))
        checked += 1
    assert checked >= 20


def test_chunk_text_respects_the_hard_max_and_matches_the_indexer(full):
    sample = list(full["docs"].values())[::50]
    for d in sample:
        for chunk in chunk_text(d["body"]):
            assert -(-len(chunk.split()) * 135 // 100) <= 200
    chunking = pytest.importorskip("indexer.chunking")
    for d in sample:
        assert chunk_text(d["body"]) == chunking.chunk_document(d["body"])


# --- determinism, --check, scale (AC-1, AC-5, AC-6) ------------------------------------------------------
def test_generation_is_deterministic(small):
    root = small["root"]
    a, b = tree_bytes(root / "a"), tree_bytes(root / "b")
    assert a == b
    assert (root / "qa.yaml").read_bytes() == (root / "qb.yaml").read_bytes()


def test_docs_cap_keeps_every_planted_document(small):
    src = small["root"] / "a"
    docs = load_tree(src)
    plants = json.loads((src / "_plants.json").read_text())
    assert len(docs) == SMALL
    assert set(plants["planted_docs"]) <= set(docs)
    questions = yaml.safe_load((small["root"] / "qa.yaml").read_text())
    assert set(plants["askers"]) == {q["asker"] for q in questions}
    groups = {g["id"] for g in json.loads((src / "directory.json").read_text())["groups"]}
    assert plants["protected_groups"] and set(plants["protected_groups"]) <= groups


def test_question_file_does_not_depend_on_docs_cap(full, small):
    assert (small["root"] / "qa.yaml").read_text() == full["questions_text"]


def test_check_exit_codes(tmp_path, capsys):
    path = tmp_path / "questions.yaml"
    questions, _, _ = gen.questions_for(7)
    path.write_text(qmod.render_yaml(questions))
    assert gen.main(["--check", "--questions", str(path)]) == 0
    path.write_text(path.read_text().replace("q-single-001", "q-single-999", 1))
    assert gen.main(["--check", "--questions", str(path)]) == 1
    assert gen.main(["--check", "--questions", str(tmp_path / "missing.yaml")]) == 1


def test_committed_questions_file_is_current():
    assert gen.check(7, ROOT / "eval" / "questions.yaml"), "run: uv run python -m corpus.generate"


def test_scale_keeps_planted_documents_and_questions_identical(small):
    root = small["root"]
    base, scaled = load_tree(root / "a"), load_tree(root / "s2")
    planted = json.loads((root / "a" / "_plants.json").read_text())["planted_docs"]
    for doc_id in planted:
        for side in ("", ".meta.json"):
            rel = f"{base[doc_id]['connector']}/{base[doc_id]['path']}{side}"
            assert (root / "a" / rel).read_bytes() == (root / "s2" / rel).read_bytes(), rel
    assert len(scaled) == SMALL + 300
    shared = set(base) & set(scaled)
    assert all(base[i]["body"] == scaled[i]["body"] for i in shared)
    assert (root / "qa.yaml").read_bytes() == (root / "qs2.yaml").read_bytes()


def test_scale_ten_layout_without_writing_files():
    directory = dirmod.build_directory(7)
    filler = gen.FillerContext(7, directory)
    n = gen.FILLER_PER_SCALE * 10
    ids, sources = set(), {"sharepoint": 0, "gcs": 0}
    for i in range(n):
        container, doc_id = filler.doc_id(i)
        ids.add(doc_id)
        sources[gen.textmod.CONTAINERS[container]["source"]] += 1
    planted = gen.build_planted(7, directory)
    assert len(ids) == n and not ids & {r["doc_id"] for r in planted.values()}
    assert n + len(planted) >= 52000
    assert sources["sharepoint"] >= 30000 and sources["gcs"] >= 15000


# --- hard kind identifier (AC-3, AC-4; spec Design decisions "Hard kind `identifier`") --------------------
IDENT = re.compile(r"^[A-Z]{3}-\d{4}$")


@pytest.fixture(scope="module")
def ident(full) -> dict:
    """qid -> {q, draw, target, members (doc ids in family order)}, plus the draws and family doc ids."""
    planted = gen.build_planted(7, full["directory"])
    draws = plantmod.identifier_draws(7)
    qs = {q["id"]: q for q in full["questions"]}
    by_q = {}
    for pq in plantmod.all_questions(7):
        if pq.hard_kind == "identifier":
            draw = next(d for d in draws if pq.gold[0] in d.keys)
            by_q[pq.qid] = {"q": qs[pq.qid], "draw": draw, "target": draw.keys.index(pq.gold[0]),
                            "members": [planted[k]["doc_id"] for k in draw.keys]}
    families = [[planted[k]["doc_id"] for k in d.keys] for d in draws]
    return {"by_q": by_q, "draws": draws, "families": families}


def _ident_member(full, doc_id: str) -> tuple[str, str]:
    d = full["docs"][doc_id]
    return d["meta"]["title"], d["body"]


def _identifier_stem_sets(question: str, ident: str, members: list[tuple[str, str, str]]) -> list[set[str]]:
    """Per member (title, body, value): shared_stems(question, answer_chunk) minus the identifier's stems."""
    out = []
    for title, body, value in members:
        chunks = answer_chunks(title, body, [value])
        assert len(chunks) == 1, (title, value, len(chunks))
        out.append(shared_stems(question, chunks[0]) - content_stems(ident))
    return out


def test_identifier_questions_are_appended_after_the_bridge_block(full):
    ids = [q["id"] for q in full["questions"]]
    kinds = [q["hard_kind"] for q in full["questions"]]
    expected = [f"q-hard-{n:03d}" for n in range(31, 41)]
    assert [i for i, k in zip(ids, kinds) if k == "identifier"] == expected
    assert ids[-10:] == expected
    assert max(n for n, k in enumerate(kinds) if k == "bridge") < ids.index("q-hard-031")


def test_identifier_families_are_identical_but_for_identifier_and_value(full, ident):
    docs = full["docs"]
    draws = ident["draws"]
    assert len(draws) == 5 and len({dr.family.prefix for dr in draws}) == 5
    restricted = 0
    for dr, members in zip(draws, ident["families"]):
        assert len(members) == len(dr.identifiers) == len(set(dr.identifiers)) == 12
        assert len(set(dr.values)) == 12 and len(set(dr.targets)) == 2
        assert all(IDENT.match(i) and i.startswith(dr.family.prefix + "-") for i in dr.identifiers)
        metas = [docs[m]["meta"] for m in members]
        for key in ("acl", "doc_type", "effective_date", "version", "supersedes"):
            assert len({json.dumps(meta[key]) for meta in metas}) == 1, (dr.family.key, key)
        assert len({tuple(docs[m]["path"].split("/")[:2]) for m in members}) == 1, dr.family.key
        templated = {
            (docs[m]["meta"]["title"].replace(i, "{ident}"),
             CANARY.sub("CNRY", docs[m]["body"]).replace(i, "{ident}").replace(v, "{value}"))
            for m, i, v in zip(members, dr.identifiers, dr.values)
        }
        assert len(templated) == 1, dr.family.key
        if "grp-all-staff" not in metas[0]["acl"]:
            restricted += 1
            assert all(len(CANARY.findall(docs[m]["body"])) == 1 for m in members), dr.family.key
    assert restricted >= 2


def test_identifier_questions_gold_forbidden_and_asker(full, ident):
    docs, d = full["docs"], full["directory"]
    assert len(ident["by_q"]) == 10
    per_family = {}
    for qid, info in ident["by_q"].items():
        q, dr, t, members = info["q"], info["draw"], info["target"], info["members"]
        per_family[dr.family.key] = per_family.get(dr.family.key, 0) + 1
        assert q["tier"] == "hard" and q["category"] == "hard" and not q["expect_refusal"]
        assert dr.identifiers[t] in q["question"], qid
        assert q["question"] == dr.family.question.format(ident=dr.identifiers[t])
        assert q["gold_docs"] == [members[t]]
        assert q["answer_facts"][0][0] == dr.values[t] and len(q["answer_facts"]) == 1
        assert q["forbidden"] == [v for m, v in enumerate(dr.values) if m != t]
        p = principals_of(d, q["asker"])
        assert all(dirmod.can_open(docs[m]["meta"]["acl"], p) for m in members), qid
    assert per_family == {dr.family.key: 2 for dr in ident["draws"]}


def test_each_identifier_and_value_appears_in_exactly_one_document(full, ident):
    for dr, members in zip(ident["draws"], ident["families"]):
        for doc_id, i, v in zip(members, dr.identifiers, dr.values):
            assert _docs_containing(full, i) == {doc_id}, i
            assert _docs_containing(full, v) == {doc_id}, v


def test_identifiers_unique_at_reduced_scale_and_beyond_scale_one(small, ident):
    scaled = load_tree(small["root"] / "s2")
    lowered = {doc_id: d["lower"] for doc_id, d in scaled.items()}
    for dr, members in zip(ident["draws"], ident["families"]):
        for doc_id, i in zip(members, dr.identifiers):
            assert {k for k, t in lowered.items() if i.lower() in t} == {doc_id}, i
    directory = dirmod.build_directory(7)
    filler = gen.FillerContext(7, directory)
    prefixes = [dr.family.prefix.lower() + "-" for dr in ident["draws"]]
    for i in range(gen.FILLER_PER_SCALE, gen.FILLER_PER_SCALE * 10, 97):
        rec = filler.build(i)
        text = (rec["meta"]["title"] + "\n" + rec["body"]).lower()
        assert not any(p in text for p in prefixes), (i, rec["doc_id"])


def test_filler_rejection_pattern_matches_every_identifier(ident):
    _, names = gen.planted_strings(7)
    pattern = gen.FillerContext(7, dirmod.build_directory(7)).forbidden
    identifiers = [i for dr in ident["draws"] for i in dr.identifiers]
    assert len(identifiers) == 60
    for i in identifiers:
        assert i in names
        assert pattern.search(f"Filler text citing {i} mid-sentence."), i
        assert pattern.search(i.lower()), i


def _pool_strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in _pool_strings(k) + _pool_strings(v)]
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [s for v in obj for s in _pool_strings(v)]
    return []


def test_family_prefixes_absent_from_filler_pools(ident):
    pools = [s.lower() for mod in (gen.textmod, dirmod) for name, v in vars(mod).items()
             if not name.startswith("_") and isinstance(v, (list, tuple, dict)) for s in _pool_strings(v)]
    assert len(pools) > 300
    for dr in ident["draws"]:
        prefix = dr.family.prefix.lower()
        assert not [s for s in pools if prefix in s], dr.family.prefix


def test_identifier_siblings_share_the_same_question_stems(full, ident):
    for qid, info in ident["by_q"].items():
        q, dr, t = info["q"], info["draw"], info["target"]
        members = [(*_ident_member(full, m), v) for m, v in zip(info["members"], dr.values)]
        sets = _identifier_stem_sets(q["question"], dr.identifiers[t], members)
        gold_chunk = answer_chunks(members[t][0], members[t][1], [members[t][2]])[0]
        assert content_stems(dr.identifiers[t]) <= shared_stems(q["question"], gold_chunk), qid
        assert all(s == sets[t] for s in sets), (qid, [sorted(s ^ sets[t]) for s in sets])


def test_identifier_rule_fails_when_one_sibling_template_is_mutated(full, ident):
    seen = set()
    for qid, info in ident["by_q"].items():
        q, dr, t = info["q"], info["draw"], info["target"]
        if dr.family.key in seen:
            continue
        seen.add(dr.family.key)
        fam = dr.family
        members = [(*_ident_member(full, m), v) for m, v in zip(info["members"], dr.values)]
        title, body, value = members[t]
        fact = fam.fact.format(ident=dr.identifiers[t], value=value)
        (gold_chunk,) = answer_chunks(title, body, [value])
        only_in_fact = (shared_stems(q["question"], gold_chunk) - content_stems(dr.identifiers[t])
                        - content_stems(gold_chunk.replace(fact, "")))
        word = next(w for w in re.findall(r"[A-Za-z]+", fam.fact.replace("{ident}", "").replace("{value}", ""))
                    if content_stems(w) & only_in_fact)
        mutated = re.sub(rf"(?<![{{\w]){word}(?![}}\w])", "zqxv", fam.fact, count=1)
        m = next(i for i in range(len(members)) if i != t)
        m_title, m_body, m_value = members[m]
        original = fam.fact.format(ident=dr.identifiers[m], value=m_value)
        assert original in m_body
        members[m] = (m_title, m_body.replace(original, mutated.format(ident=dr.identifiers[m], value=m_value)), m_value)
        sets = _identifier_stem_sets(q["question"], dr.identifiers[t], members)
        assert sets[m] != sets[t], (fam.key, word)
    assert len(seen) == 5


def test_identifier_documents_carry_no_refusal_or_bridge_strings(full, ident):
    bad = set(plantmod.BRIDGE_ENTITIES + plantmod.INTERMEDIATES + plantmod.PLANTED_NAMES)
    for q in plantmod.QUESTIONS:
        if q.category == "unanswerable":
            bad.update(q.forbidden)
            bad.update(a for alts in q.answers for a in alts)
        elif q.category == "permission_denied":
            bad.update(a for alts in q.answers for a in alts)
    new_docs = [doc_id for members in ident["families"] for doc_id in members]
    assert len(new_docs) == 60
    for doc_id in new_docs:
        text = full["docs"][doc_id]["lower"]
        assert not [s for s in bad if s.lower() in text], doc_id


def test_document_count_includes_the_identifier_families(full):
    assert len(plantmod.all_docs(7)) == len(plantmod.DOCS) + 60
    assert full["counts"]["planted"] == len(plantmod.all_docs(7))
    assert full["counts"]["documents"] == gen.FILLER_PER_SCALE + full["counts"]["planted"] == 5366


def test_corpus_imports_nothing_from_retrieval_or_embedding():
    banned = ("app.retrieval", "app.embed")
    for path in sorted((ROOT / "corpus").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert not any(b in source for b in banned), path.name
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                continue
            assert not [n for n in names if n.startswith(banned)], (path.name, names)
