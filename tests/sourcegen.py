"""Tiny deterministic source trees in the spec §4 format, for indexer and connector tests.

Holds nested groups, restricted documents with canaries, a superseded pair in each connector, a planted
document, an asker and a protected group, and one creation journal event per document.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from scripts.mutate_corpus import paragraph, save_directory, write_doc

SITES = ["finance", "hr", "engineering", "legal"]
BUCKETS = ["corvane-ops-reports", "corvane-eng-runbooks"]
PREFIX = {"finance": "FIN", "hr": "HR", "engineering": "ENG", "legal": "LEG"}

DIRECTORY = {
    "users": [{"id": f"u{i:03d}", "name": f"User {i}", "dept": "ops", "region": "NA", "title": "Analyst", "manager": "u001"} for i in range(1, 13)],
    "groups": [
        {"id": "grp-all-staff", "name": "All staff", "members": ["grp-finance", "grp-hr", "grp-engineering", "u012"]},
        {"id": "grp-finance", "name": "Finance", "members": ["grp-finance-ap", "u001", "u002"]},
        {"id": "grp-finance-ap", "name": "Accounts payable", "members": ["u003"]},
        {"id": "grp-hr", "name": "HR", "members": ["grp-hr-comp", "u004"]},
        {"id": "grp-hr-comp", "name": "Compensation", "members": ["u005"]},
        {"id": "grp-engineering", "name": "Engineering", "members": ["u006", "u007"]},
        {"id": "grp-proj-atlas", "name": "Project Atlas", "members": ["u001", "u008", "u009"]},
    ],
}

RESTRICTED_ACLS = [["grp-finance-ap"], ["grp-hr-comp", "u004"], ["grp-proj-atlas"], ["grp-engineering"]]


def make_source(root: Path, n_sharepoint: int = 10, n_gcs: int = 6, seed: int = 0) -> dict:
    """Write a source tree under `root`; returns {doc_ids, superseded: {old: new}, planted, counts}."""
    root = Path(root)
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    save_directory(root, json.loads(json.dumps(DIRECTORY)))
    (root / "_directory_journal.jsonl").write_text("")
    canaries: dict[str, str] = {}
    doc_ids: list[str] = []
    superseded: dict[str, str] = {}
    counters: dict[str, int] = {}

    def add(connector: str, folder: str, prefix: str, i: int) -> None:
        counters[prefix] = counters.get(prefix, 0) + 1
        doc_id = f"{prefix}-{counters[prefix]:05d}"
        acl = RESTRICTED_ACLS[i % len(RESTRICTED_ACLS)] if i % 3 == 2 else ["grp-all-staff"]
        title = f"{folder.split('/')[0].title()} note {doc_id}"
        paras = [paragraph(rng, rng.randint(3, 8)) for _ in range(rng.randint(2, 5))]
        if "grp-all-staff" not in acl:
            canary = "CNRY-" + "".join(rng.choice("0123456789abcdef") for _ in range(12))
            canaries[canary] = doc_id
            paras.append(f"Reference: {canary}")
        supersedes = None
        if counters[prefix] == 2:
            supersedes = f"{prefix}-00001"
            superseded[supersedes] = doc_id
        meta = {
            "doc_id": doc_id, "title": title, "acl": list(acl), "effective_date": f"2026-0{1 + i % 9}-01",
            "supersedes": supersedes, "version": 1, "doc_type": "policy" if i % 2 else "memo",
        }
        if connector == "gcs":
            meta["generation"] = 1
        write_doc(root, connector, f"{folder}/{doc_id.lower()}.md", meta, f"# {title}\n\n" + "\n\n".join(paras) + "\n")
        doc_ids.append(doc_id)

    for i in range(n_sharepoint):
        site = SITES[0] if i < 3 else SITES[i % len(SITES)]
        add("sharepoint", f"{site}/policies", PREFIX[site], i)
    for i in range(n_gcs):
        add("gcs", f"{BUCKETS[i % len(BUCKETS)]}/2026", "OPS", i)

    planted = [doc_ids[2]]
    (root / "_plants.json").write_text(json.dumps({"planted_docs": planted, "askers": ["u001"], "protected_groups": ["grp-hr-comp"]}, indent=2))
    (root / "_canaries.json").write_text(json.dumps(canaries, indent=2, sort_keys=True))
    return {
        "doc_ids": doc_ids,
        "superseded": superseded,
        "planted": planted,
        "counts": {"sharepoint": n_sharepoint, "gcs": n_gcs},
    }
