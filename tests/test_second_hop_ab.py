"""The pre-registered second-hop A/B harness (spec §4 A/B; AC-16 to AC-21, AC-25)."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

from corpus import plants
from corpus import text as textmod
from scripts import heldout_bridges as hb
from tests.bridge_phrases import BRIDGE_PHRASES


# --- held-out generator (T10) ---------------------------------------------------------------------------------
def text_constants() -> set[str]:
    """Every string constant in `corpus/text.py`, casefolded."""
    tree = ast.parse(Path(textmod.__file__).read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value.casefold())
    return out


def test_heldout_generator_has_30_deterministic_pairs_with_a_seed_other_than_7():
    first, second = hb.generate(), hb.generate()
    assert first == second and len(first) >= 30 == hb.N_PAIRS
    assert hb.SEED != 7 and hb.SEED != plants_seed()
    assert len({r["pair_id"] for r in first}) == len(first)
    assert len({r["entity"] for r in first}) == len(first) and len({r["intermediate"] for r in first}) == len(first)
    for r in first:
        assert set(r) >= {"pair_id", "entity", "intermediate", "template_id", "question", "doc_text", "control_text"}
        assert r["question"] == hb.QUESTION_TEMPLATE.format(entity=r["entity"]) and r["entity"] in r["question"]
        assert r["doc_text"].count(r["intermediate"]) == 1 and r["doc_text"].startswith("# ")


def plants_seed() -> int:
    from app import config

    return int(config.get("corpus.seed"))


def test_heldout_generator_pools_are_disjoint_from_the_corpus_names():
    constants = text_constants()
    planted = {n.casefold() for n in [*plants.INTERMEDIATES, *plants.BRIDGE_ENTITIES, *plants.PLANTED_NAMES]}
    pools = [*hb.ENTITY_POOL, *hb.INTERMEDIATE_POOL]
    assert len({n.casefold() for n in pools}) == len(pools)                       # the two pools share nothing
    for name in pools:
        assert name.casefold() not in constants and name.casefold() not in planted, name
        assert not any(name.casefold() in p or p in name.casefold() for p in planted), name


def test_heldout_generator_pool_names_never_occur_in_the_corpus_generators():
    blob = (Path(textmod.__file__).read_text(encoding="utf-8") + Path(plants.__file__).read_text(encoding="utf-8")).casefold()
    for name in [*hb.ENTITY_POOL, *hb.INTERMEDIATE_POOL]:
        assert name.casefold() not in blob, name
        assert all(w[:1].isupper() and w[1:].islower() for w in name.split()), name


def test_heldout_generator_templates_use_no_bridge_relation_phrase():
    assert len(hb.TEMPLATES) >= 5
    for template_id, template in hb.TEMPLATES.items():
        for phrase in BRIDGE_PHRASES:
            assert phrase.casefold() not in template.casefold(), (template_id, phrase)
        assert template.count("{entity}") == 1 and template.count("{intermediate}") == 1


def test_heldout_generator_has_both_special_templates():
    split = re.compile(r"(?<=[.!?])\s+")
    first = hb.TEMPLATES[hb.INTERMEDIATE_FIRST]
    assert first.startswith("{intermediate}")
    sentences = split.split(hb.TEMPLATES[hb.TWO_SENTENCES])
    assert len(sentences) == 2
    assert ("{entity}" in sentences[0]) != ("{entity}" in sentences[1])
    assert ("{entity}" in sentences[0]) == ("{intermediate}" in sentences[1])
    used = {r["template_id"] for r in hb.generate()}
    assert used == set(hb.TEMPLATES)


def test_heldout_generator_control_is_the_doc_minus_the_bridge_sentence():
    for r in hb.generate():
        bridge = r["bridge_sentence"]
        assert r["doc_text"].count(bridge) == 1 and bridge not in r["control_text"]
        removed = {r["doc_text"].replace(bridge + " ", "", 1), r["doc_text"].replace(" " + bridge, "", 1),
                   r["doc_text"].replace(bridge, "", 1)}
        assert r["control_text"] in removed, r["pair_id"]
        assert r["entity"] not in r["control_text"] and r["intermediate"] not in r["control_text"]


def test_heldout_generator_source_hash_is_the_files_sha256():
    assert hb.source_sha256() == hashlib.sha256(Path(hb.__file__).read_bytes()).hexdigest()
