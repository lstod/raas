"""Held-out bridge pairs for the second-hop extractor check (spec §4 A/B, AC-25), pre-registered by code hash.

    python -m scripts.heldout_bridges        # prints the pairs as JSON lines

Each pair is an invented entity and an invented intermediate, joined by one sentence from `TEMPLATES` (none
uses a relation phrase of `corpus/plants.py`) and inserted at a seeded sentence of a seeded paragraph of a
seeded `corpus.text.filler_doc`. The same doc without that sentence is the pair's control. Both pools are
disjoint from every `corpus/text.py` pool, `INTERMEDIATES`, `BRIDGE_ENTITIES` and `PLANTED_NAMES`, and no pool
name occurs in `corpus/text.py` or `corpus/plants.py`, so its df on an eval build is 0 by construction.
`source_sha256()` is the code hash the pre-registration records; any edit to this file changes it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

from corpus import text as textmod

SEED = 20261207
N_PAIRS = 30

ENTITY_POOL = [
    "Avonbrisk", "Brennock", "Caldwyre", "Dunmerrow", "Elverstow", "Farrowdeep", "Glenbracken", "Hollinsby",
    "Isselmark", "Jorvanta", "Kettleby Rise", "Lunsford Quay", "Marrowick", "Nethercombe", "Oskarvale",
    "Pellingtor", "Quarnby", "Rosmarket", "Skelwith Bay", "Tarnhollow", "Ulverdene", "Vassingham", "Wendlemoor",
    "Yarrowfield", "Zellingham", "Brinvale", "Drumvasse", "Eskmarrow", "Gravelinck", "Inverkell", "Jessamont",
    "Kilnhurst",
]
INTERMEDIATE_POOL = [
    "Quillmere", "Vorstrand", "Tamberlyn", "Osgrove", "Wrenfallow", "Cindervale", "Dovrecourt", "Embersly",
    "Faulkhaven", "Gorsemont", "Hythemoor", "Juddersley", "Kelmscote", "Mossenbeck", "Nettlecombe", "Orrinshaw",
    "Quorndale", "Rookhallow", "Stellmark", "Thistlecroft", "Umberwell", "Vexley Moss", "Wychmere", "Xandercroft",
    "Zennor Reach", "Alderwyck", "Bramblecote", "Dunstaffel", "Merrowlyn", "Saxtonbury", "Pellucid Row",
    "Tollbreck",
]

TEMPLATES = {
    "falls_to": "At the {entity} location, day-to-day coordination falls to the {intermediate} group.",
    "intermediate_first": "{intermediate} looks after everything that leaves the {entity} location.",
    "two_sentences": "The {entity} location changed hands last spring. Since then the {intermediate} group runs it.",
    "direction_from": "Staff at the {entity} location take their direction from {intermediate} supervisors.",
    "questions_go_to": "For the {entity} location, every scheduling question goes to the {intermediate} group first.",
    "relies_on": "Our {entity} location relies on {intermediate} for night cover.",
}
INTERMEDIATE_FIRST = "intermediate_first"
TWO_SENTENCES = "two_sentences"
QUESTION_TEMPLATE = "Who is responsible for the {entity} location?"

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _insert(paragraph: str, sentence: str, at: int) -> str:
    parts = SENTENCE_SPLIT_RE.split(paragraph)
    parts.insert(at, sentence)
    return " ".join(parts)


def _doc_text(title: str, paragraphs: list[str]) -> str:
    return f"# {title}\n\n" + "\n\n".join(paragraphs) + "\n"


def generate() -> list[dict]:
    """`N_PAIRS` records: pair_id, entity, intermediate, template_id, question, doc_text, control_text, plus the
    bridge sentence and the filler container."""
    rng = random.Random(SEED)
    entities = rng.sample(ENTITY_POOL, N_PAIRS)
    intermediates = rng.sample(INTERMEDIATE_POOL, N_PAIRS)
    template_ids = list(TEMPLATES)
    containers = sorted(textmod.CONTAINERS)
    out = []
    for i, (entity, intermediate) in enumerate(zip(entities, intermediates)):
        template_id = template_ids[i % len(template_ids)]
        bridge = TEMPLATES[template_id].format(entity=entity, intermediate=intermediate)
        container = rng.choice(containers)
        doc = textmod.filler_doc(random.Random(rng.randrange(2**32)), container)
        paragraphs = list(doc["paragraphs"])
        p = rng.randrange(len(paragraphs))
        at = rng.randrange(len(SENTENCE_SPLIT_RE.split(paragraphs[p])) + 1)
        with_bridge = paragraphs[:p] + [_insert(paragraphs[p], bridge, at)] + paragraphs[p + 1:]
        out.append({
            "pair_id": f"hb-{i + 1:02d}",
            "entity": entity,
            "intermediate": intermediate,
            "template_id": template_id,
            "question": QUESTION_TEMPLATE.format(entity=entity),
            "bridge_sentence": bridge,
            "container": container,
            "doc_text": _doc_text(doc["title"], with_bridge),
            "control_text": _doc_text(doc["title"], paragraphs),
        })
    return out


def main(argv: list[str] | None = None) -> int:
    for record in generate():
        print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
