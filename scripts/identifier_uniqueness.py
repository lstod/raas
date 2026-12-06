"""Identifier uniqueness at scale -> docs/evidence/identifier-uniqueness.json.

    python -m scripts.identifier_uniqueness [--scale 10] [--seed 7]

Generates the scale-N corpus into a temp dir (never the canonical `source/`), counts every identifier of
every identifier family across all documents (body and sidecar, case-insensitive substring, the same test as
`corpus.lexical.contains_value`), and records whether each identifier occurs in exactly one document: the
family member planted with it. The temp dir is deleted afterwards.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from corpus import plants as plantmod
from corpus.generate import SIDECAR, generate, questions_for
from scripts import _evidence as ev


def scan(source: Path, identifiers: list[str]) -> tuple[int, dict[str, dict]]:
    """(documents scanned, identifier -> {matches, doc_ids})."""
    pattern = re.compile("|".join(re.escape(i) for i in sorted(identifiers, key=len, reverse=True)), re.IGNORECASE)
    canonical = {i.lower(): i for i in identifiers}
    found = {i: {"matches": 0, "doc_ids": set()} for i in identifiers}
    docs = 0
    for doc in sorted(source.rglob("*.md")):
        meta = doc.with_name(doc.name + SIDECAR).read_text(encoding="utf-8")
        text = doc.read_text(encoding="utf-8") + "\n" + meta
        doc_id = json.loads(meta)["doc_id"]
        docs += 1
        for m in pattern.finditer(text):
            hit = found[canonical[m.group(0).lower()]]
            hit["matches"] += 1
            hit["doc_ids"].add(doc_id)
    return docs, found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.identifier_uniqueness", description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    _, planted, _ = questions_for(args.seed)
    expected: dict[str, str] = {}
    families: dict[str, list[str]] = {}
    for d in plantmod.identifier_draws(args.seed):
        families[d.family.key] = list(d.identifiers)
        for key, ident in zip(d.keys, d.identifiers):
            expected[ident] = planted[key]["doc_id"]

    work = Path(tempfile.mkdtemp(prefix=f"raas-ident{args.scale}-"))
    try:
        t0 = time.perf_counter()
        gen = generate(work / "source", seed=args.seed, scale=args.scale)
        generate_seconds = round(time.perf_counter() - t0, 1)
        print(f"generated scale {args.scale}: {gen['documents']} documents in {generate_seconds}s", flush=True)
        docs, found = scan(work / "source", list(expected))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    occurrences = {
        ident: {
            "expected_doc_id": expected[ident],
            "documents": len(found[ident]["doc_ids"]),
            "doc_ids": sorted(found[ident]["doc_ids"]),
            "matches": found[ident]["matches"],
        }
        for ident in sorted(expected)
    }
    all_unique = all(o["doc_ids"] == [o["expected_doc_id"]] for o in occurrences.values())
    path = ev.write_evidence("identifier-uniqueness", {
        "seed": args.seed,
        "scale": args.scale,
        "generated_documents": gen["documents"],
        "documents_scanned": docs,
        "generate_seconds": generate_seconds,
        "match_rule": "case-insensitive substring over the document body and its sidecar",
        "families": families,
        "identifiers": len(expected),
        "occurrences": occurrences,
        "all_unique": all_unique,
        "temp_dir_removed": not work.exists(),
    })
    print(f"{len(expected)} identifiers over {docs} documents: all_unique={all_unique} -> {path}")
    return 0 if all_unique else 1


if __name__ == "__main__":
    sys.exit(main())
