"""Append-only proof for a corpus amendment -> docs/evidence/identifier-append-only.json.

    python -m scripts.append_only_proof [--base 0630374] [--seed 7]

Generates the scale-1 corpus and questions at `--base` (in a temp git worktree, removed afterwards) and at
the working tree, into temp dirs (never the canonical `source/`). Then checks that, journals, `_plants.json`
and `_canaries.json` aside, the new tree only adds files: every base file is byte-identical, every added
document comes with its sidecar, no base doc id moves, the base canaries and planted docs are kept, and the
base questions file is a byte prefix of the new one.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from app import config
from scripts import _evidence as ev

JOURNALS = ("sharepoint/_delta.jsonl", "gcs/_notifications.jsonl", "_directory_journal.jsonl")
EXCLUDED = {*JOURNALS, "_plants.json", "_canaries.json"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def generate_at(tree: Path, out: Path, seed: int) -> dict:
    """Run corpus.generate from `tree` (checking it imports that tree's corpus package) into `out`."""
    module = subprocess.run(
        [sys.executable, "-c", "import corpus.generate as g; print(g.__file__)"], cwd=tree, capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    if not module.startswith(str(tree.resolve())):
        raise RuntimeError(f"imported corpus from {module}, expected {tree}")
    res = subprocess.run(
        [sys.executable, "-m", "corpus.generate", "--seed", str(seed), "--out", str(out / "source"),
         "--questions", str(out / "questions.yaml")],
        cwd=tree, capture_output=True, text=True, check=True,
    )
    return json.loads(res.stdout)


def files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def doc_id(raw: bytes) -> str:
    return json.loads(raw)["doc_id"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.append_only_proof", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="0630374")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    base_sha = git("rev-parse", args.base)

    tmp = Path(tempfile.mkdtemp(prefix="raas-append-"))
    worktree = tmp / "base-tree"
    git("worktree", "add", "--detach", str(worktree), base_sha)
    try:
        old_gen = generate_at(worktree, tmp / "old", args.seed)
        new_gen = generate_at(config.ROOT, tmp / "new", args.seed)
        base_questions = (worktree / "eval" / "questions.yaml").read_bytes()
        old, new = files(tmp / "old" / "source"), files(tmp / "new" / "source")
        old_q, new_q = (tmp / "old" / "questions.yaml").read_bytes(), (tmp / "new" / "questions.yaml").read_bytes()
    finally:
        git("worktree", "remove", "--force", str(worktree))
        git("worktree", "prune")
        shutil.rmtree(tmp, ignore_errors=True)

    old_k = {k for k in old if k not in EXCLUDED}
    new_k = {k for k in new if k not in EXCLUDED}
    removed = sorted(old_k - new_k)
    changed = sorted(k for k in old_k & new_k if old[k] != new[k])
    added = sorted(new_k - old_k)
    added_docs = [k for k in added if k.endswith(".md")]
    added_sidecars = [k for k in added if k.endswith(".md.meta.json")]
    other_added = [k for k in added if k not in added_docs and k not in added_sidecars]
    sidecars_old = [k for k in old_k if k.endswith(".meta.json")]
    old_ids = {doc_id(old[k]) for k in sidecars_old}
    added_ids = sorted(doc_id(new[k]) for k in added_sidecars)
    old_canaries, new_canaries = json.loads(old["_canaries.json"]), json.loads(new["_canaries.json"])
    old_plants, new_plants = json.loads(old["_plants.json"]), json.loads(new["_plants.json"])
    tree_q = (config.ROOT / "eval" / "questions.yaml").read_bytes()

    checks = {
        "no_files_removed": not removed,
        "no_files_changed": not changed,
        "only_documents_and_sidecars_added": not other_added and len(added_docs) == len(added_sidecars),
        "base_paths_keep_doc_id": all(doc_id(old[k]) == doc_id(new[k]) for k in sidecars_old),
        "added_doc_ids_new": not (set(added_ids) & old_ids),
        "base_canaries_kept": all(new_canaries.get(c) == d for c, d in old_canaries.items()),
        "base_planted_docs_kept": set(old_plants["planted_docs"]) <= set(new_plants["planted_docs"]),
        "base_askers_kept": set(old_plants["askers"]) <= set(new_plants["askers"]),
        "base_generation_equals_base_questions_file": old_q == base_questions,
        "new_generation_equals_working_tree_questions_file": new_q == tree_q,
        "is_prefix": new_q.startswith(old_q) and len(new_q) > len(old_q),
    }
    result = "PASS" if all(checks.values()) else "FAIL"
    path = ev.write_evidence("identifier-append-only", {
        "base": args.base,
        "base_sha": base_sha,
        "seed": args.seed,
        "scale": 1,
        "excluded": sorted(EXCLUDED),
        "documents": {"old": old_gen["documents"], "new": new_gen["documents"]},
        "questions": {"old": old_gen["questions"]["total"], "new": new_gen["questions"]["total"]},
        "files_compared": len(old_k),
        "unchanged": len(old_k & new_k) - len(changed),
        "added": len(added),
        "added_documents_by_folder": dict(sorted(Counter(k.rsplit("/", 1)[0] for k in added_docs).items())),
        "added_doc_ids_by_prefix": dict(sorted(Counter(i.split("-")[0] for i in added_ids).items())),
        "removed": removed,
        "changed": changed,
        "other_added": other_added,
        "canaries_added": len(new_canaries) - len(old_canaries),
        "old_questions_bytes": len(old_q),
        "new_questions_bytes": len(new_q),
        "is_prefix": checks["is_prefix"],
        "checks": checks,
        "result": result,
        "worktree_removed": not worktree.exists(),
    })
    print(f"{len(old_k)} base files compared, {len(added)} added, {len(removed)} removed, {len(changed)} changed: "
          f"{result} -> {path}")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
