"""Apply a seeded batch of source changes (adds, edits, deletes, ACL changes, touches, membership changes).

    python -m scripts.mutate_corpus --source DIR [--adds N] [--edits N] [--deletes N] [--acl N] [--touch N]
                                    [--membership N] [--seed S] [--include-planted] [--allow-canonical]
    python -m scripts.mutate_corpus --source DIR --drop-journal sharepoint|gcs|directory --seqs 12,40

Edits, ACL changes, deletes and touches get disjoint targets and never touch planted documents (from
`_plants.json`) or any document that names or is named by `supersedes`. Membership changes only move users
who are not question askers, in groups that are not protected. Every change appends the matching journal
event, so a delta run sees it; `drop_journal_lines` removes events afterwards to simulate lost notifications.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app import config
from connectors.base import SIDECAR, read_journal

CONNECTORS = ("sharepoint", "gcs")
JOURNALS = {
    "sharepoint": Path("sharepoint") / "_delta.jsonl",
    "gcs": Path("gcs") / "_notifications.jsonl",
    "directory": Path("_directory_journal.jsonl"),
}
DOC_ID = re.compile(r"^([A-Z]{2,5})-(\d{5})$")
ALL_STAFF = "grp-all-staff"
FENCED_GROUP_PREFIXES = ("grp-sales-", "grp-hr-comp")

_SUBJECTS = [
    "The overnight dock crew", "The Rotterdam cross-dock team", "Linehaul dispatch", "The returns desk",
    "Yard management", "The customs brokerage group", "Fleet maintenance", "The Memphis hub",
    "Carrier onboarding", "The cold-chain unit", "Inbound receiving", "The pallet audit team",
]
_VERBS = [
    "reviewed", "updated", "tightened", "documented", "re-baselined", "escalated", "simplified", "audited",
]
_OBJECTS = [
    "the trailer turnaround checklist", "detention charge approvals", "the dock appointment window",
    "seal verification at gate-out", "the weekly carrier scorecard", "cycle count tolerances",
    "hazmat placard inspections", "the proof-of-delivery exception queue", "lumper fee reimbursements",
    "temperature log retention", "the cross-dock staging map", "fuel surcharge reconciliation",
]
_TAILS = [
    "after the last quarterly review", "ahead of peak season", "following two missed cut-offs",
    "to match the revised service levels", "with sign-off from the regional lead", "for all three regions",
    "pending a pilot at one site", "so exceptions are logged the same day",
]


def now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sentence(rng: random.Random) -> str:
    return f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)} {rng.choice(_TAILS)}."


def paragraph(rng: random.Random, sentences: int = 5) -> str:
    return " ".join(sentence(rng) for _ in range(sentences))


# --- low-level writers (the on-disk source format; tests/sourcegen.py builds on these) ----------------
def doc_files(source: Path, connector: str, rel: str) -> tuple[Path, Path]:
    doc = Path(source) / connector / rel
    return doc, doc.with_name(doc.name + SIDECAR)


def next_seq(source: Path, journal: str) -> int:
    return max((e["seq"] for e in read_journal(Path(source) / JOURNALS[journal])), default=0) + 1


def append_event(source: Path, journal: str, event: dict) -> dict:
    """Append one journal event with the next seq; returns the event as written."""
    path = Path(source) / JOURNALS[journal]
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"seq": next_seq(source, journal), **event}
    event.setdefault("ts", now_ts())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    return event


def doc_event(source: Path, connector: str, rel: str, kind: str, generation: int | None = None) -> dict:
    """Journal a document change; kind is upsert | delete | acl, mapped to GCS notification names for gcs."""
    if connector == "sharepoint":
        return append_event(source, "sharepoint", {"op": kind, "path": rel})
    gcs_kind = {"upsert": "OBJECT_FINALIZE", "delete": "OBJECT_DELETE", "acl": "OBJECT_METADATA_UPDATE"}[kind]
    return append_event(source, "gcs", {"event": gcs_kind, "object": rel, "generation": generation or 1})


def write_sidecar(source: Path, connector: str, rel: str, meta: dict) -> None:
    _, side = doc_files(source, connector, rel)
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def write_doc(source: Path, connector: str, rel: str, meta: dict, body: str, event: str | None = "upsert") -> dict | None:
    doc, _ = doc_files(source, connector, rel)
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(body, encoding="utf-8")
    write_sidecar(source, connector, rel, meta)
    return doc_event(source, connector, rel, event, meta.get("generation")) if event else None


def delete_doc(source: Path, connector: str, rel: str, event: bool = True) -> dict | None:
    doc, side = doc_files(source, connector, rel)
    meta = json.loads(side.read_text()) if side.exists() else {}
    doc.unlink(missing_ok=True)
    side.unlink(missing_ok=True)
    return doc_event(source, connector, rel, "delete", meta.get("generation")) if event else None


def drop_journal_lines(source: Path, journal: str, seqs) -> int:
    """Remove the events with these seqs from a journal (a lost notification); returns how many were removed."""
    path = Path(source) / JOURNALS[journal]
    seqs = set(seqs)
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            seq = json.loads(line).get("seq")
        except json.JSONDecodeError:
            seq = None
        if seq in seqs:
            dropped += 1
        else:
            kept.append(line)
    path.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
    return dropped


def load_directory(source: Path) -> dict:
    return json.loads((Path(source) / "directory.json").read_text(encoding="utf-8"))


def save_directory(source: Path, directory: dict) -> None:
    (Path(source) / "directory.json").write_text(json.dumps(directory, indent=2) + "\n", encoding="utf-8")


def membership_change(source: Path, op: str, group: str, member: str, directory: dict | None = None) -> dict:
    """Apply add_member/remove_member to directory.json and journal it."""
    own = directory is None
    directory = load_directory(source) if own else directory
    grp = next(g for g in directory["groups"] if g["id"] == group)
    members = grp.setdefault("members", [])
    if op == "add_member" and member not in members:
        members.append(member)
    elif op == "remove_member" and member in members:
        members.remove(member)
    save_directory(source, directory)
    return append_event(source, "directory", {"op": op, "group": group, "member": member})


# --- inventory ----------------------------------------------------------------------------------------
def inventory(source: Path) -> list[dict]:
    """Every live document: {connector, path, meta}."""
    docs = []
    for connector in CONNECTORS:
        root = Path(source) / connector
        if not root.exists():
            continue
        for side in sorted(root.rglob("*.md" + SIDECAR)):
            doc = side.with_name(side.name[: -len(SIDECAR)])
            if doc.exists():
                docs.append({"connector": connector, "path": doc.relative_to(root).as_posix(), "meta": json.loads(side.read_text())})
    return docs


def load_plants(source: Path) -> dict:
    path = Path(source) / "_plants.json"
    plants = json.loads(path.read_text()) if path.exists() else {}
    planted = {d["doc_id"] if isinstance(d, dict) else d for d in plants.get("planted_docs", [])}
    return {
        "planted_docs": planted,
        "askers": set(plants.get("askers", [])),
        "protected_groups": set(plants.get("protected_groups", [])),
    }


def _canary(rng: random.Random) -> str:
    return "CNRY-" + "".join(rng.choice("0123456789abcdef") for _ in range(12))


def changed_acl(rng: random.Random, current: list[str], group_ids: list[str]) -> list[str]:
    """A different, non-empty ACL: add one group, or remove exactly one principal when at least two remain.

    `grp-all-staff` is never added or removed, so an all-staff document stays all-staff (its canary rule holds).
    """
    current = list(dict.fromkeys(current))
    addable = [g for g in group_ids if g not in current and g != ALL_STAFF]
    removable = [p for p in current if p != ALL_STAFF]
    can_remove = ALL_STAFF not in current and len(removable) >= 2
    if addable and (not can_remove or rng.random() < 0.5):
        return current + [rng.choice(addable)]
    if can_remove:
        drop = rng.choice(removable)
        return [p for p in current if p != drop]
    raise SystemExit(f"cannot change ACL {current}: no group to add and fewer than two principals to remove")


# --- mutate -------------------------------------------------------------------------------------------
def mutate(
    source: str | Path,
    *,
    adds: int = 0,
    edits: int = 0,
    deletes: int = 0,
    acl: int = 0,
    touch: int = 0,
    membership: int = 0,
    seed: int = 1,
    include_planted: bool = False,
    allow_canonical: bool = False,
) -> dict:
    source = Path(source)
    if source.resolve() == (config.ROOT / "source").resolve() and not allow_canonical:
        raise SystemExit(f"refusing to mutate the canonical source {source} (pass --allow-canonical)")
    rng = random.Random(seed)
    plants = load_plants(source)
    docs = inventory(source)
    known_ids = {d["meta"]["doc_id"] for d in docs}
    supersedes_ids = {d["meta"]["supersedes"] for d in docs if d["meta"].get("supersedes")}
    supersedes_ids |= {d["meta"]["doc_id"] for d in docs if d["meta"].get("supersedes")}
    excluded = supersedes_ids | (set() if include_planted else plants["planted_docs"])
    pool = [d for d in docs if d["meta"]["doc_id"] not in excluded]
    wanted = edits + acl + deletes + touch
    if wanted > len(pool):
        raise SystemExit(f"need {wanted} disjoint targets but only {len(pool)} documents are eligible")
    picked = rng.sample(pool, wanted)
    edit_t, acl_t = picked[:edits], picked[edits : edits + acl]
    del_t, touch_t = picked[edits + acl : edits + acl + deletes], picked[edits + acl + deletes :]
    directory = load_directory(source)
    group_ids = sorted(g["id"] for g in directory["groups"])
    out: dict[str, list] = {k: [] for k in ("adds", "edits", "acl", "deletes", "touch", "membership")}

    for d in edit_t:
        doc, _ = doc_files(source, d["connector"], d["path"])
        meta = dict(d["meta"])
        meta["version"] = int(meta.get("version") or 1) + 1
        if d["connector"] == "gcs":
            meta["generation"] = int(meta.get("generation") or 1) + 1
        body = doc.read_text(encoding="utf-8").rstrip("\n") + "\n\n" + paragraph(rng, rng.randint(3, 6)) + "\n"
        ev = write_doc(source, d["connector"], d["path"], meta, body)
        out["edits"].append({"doc_id": meta["doc_id"], "connector": d["connector"], "path": d["path"], "seq": ev["seq"]})

    for d in acl_t:
        meta = dict(d["meta"])
        new = changed_acl(rng, list(meta.get("acl") or []), group_ids)
        meta["acl"] = new
        write_sidecar(source, d["connector"], d["path"], meta)
        ev = doc_event(source, d["connector"], d["path"], "acl", meta.get("generation"))
        out["acl"].append({"doc_id": meta["doc_id"], "connector": d["connector"], "path": d["path"], "acl": sorted(new), "seq": ev["seq"]})

    for d in del_t:
        ev = delete_doc(source, d["connector"], d["path"])
        out["deletes"].append({"doc_id": d["meta"]["doc_id"], "connector": d["connector"], "path": d["path"], "seq": ev["seq"]})

    for d in touch_t:
        doc, _ = doc_files(source, d["connector"], d["path"])
        st = doc.stat()
        mtime = max(time.time_ns(), st.st_mtime_ns + 1_000_000_000)
        os.utime(doc, ns=(mtime, mtime))
        ev = doc_event(source, d["connector"], d["path"], "upsert", d["meta"].get("generation"))
        out["touch"].append({"doc_id": d["meta"]["doc_id"], "connector": d["connector"], "path": d["path"], "seq": ev["seq"]})

    canaries_path = source / "_canaries.json"
    canaries = json.loads(canaries_path.read_text()) if canaries_path.exists() else None
    templates = [d for d in docs if d["meta"]["doc_id"] not in plants["planted_docs"]] or docs
    for _ in range(adds):
        tpl = rng.choice(templates)
        prefix = DOC_ID.match(tpl["meta"]["doc_id"]).group(1) if DOC_ID.match(tpl["meta"]["doc_id"]) else "DOC"
        while True:
            doc_id = f"{prefix}-{rng.randint(90000, 99999):05d}"
            if doc_id not in known_ids:
                break
        known_ids.add(doc_id)
        acl_list = list(tpl["meta"].get("acl") or [ALL_STAFF])
        title = f"{rng.choice(_OBJECTS).capitalize()} update {doc_id}"
        paras = [paragraph(rng, rng.randint(3, 6)) for _ in range(rng.randint(2, 4))]
        if ALL_STAFF not in acl_list:
            canary = _canary(rng)
            paras.append(f"Reference: {canary}")
            if isinstance(canaries, dict):
                canaries[canary] = doc_id
        body = f"# {title}\n\n" + "\n\n".join(paras) + "\n"
        meta = {
            "doc_id": doc_id,
            "title": title,
            "acl": acl_list,
            "effective_date": "2026-11-15",
            "supersedes": None,
            "version": 1,
            "doc_type": tpl["meta"].get("doc_type", "memo"),
        }
        if tpl["connector"] == "gcs":
            meta["generation"] = 1
        rel = str(Path(tpl["path"]).parent / f"{doc_id.lower()}-update.md")
        ev = write_doc(source, tpl["connector"], rel, meta, body)
        out["adds"].append({"doc_id": doc_id, "connector": tpl["connector"], "path": rel, "seq": ev["seq"]})
    if isinstance(canaries, dict) and adds:
        canaries_path.write_text(json.dumps(canaries, indent=2, sort_keys=True) + "\n")

    users = sorted(u["id"] for u in directory.get("users", []) if u["id"] not in plants["askers"])
    groups = [
        g for g in sorted(directory["groups"], key=lambda g: g["id"])
        if g["id"] not in plants["protected_groups"] and not g["id"].startswith(FENCED_GROUP_PREFIXES)
    ]
    used: set[tuple[str, str]] = set()
    for i in range(membership):
        for _attempt in range(200):
            grp = rng.choice(groups)
            members = set(grp.get("members", []))
            if i % 2 == 0:
                candidates = [u for u in users if u not in members]
                op = "add_member"
            else:
                candidates = [m for m in sorted(members) if m in users]
                op = "remove_member"
            candidates = [c for c in candidates if (grp["id"], c) not in used]
            if candidates:
                member = rng.choice(candidates)
                break
        else:
            raise SystemExit("could not find an eligible membership change")
        used.add((grp["id"], member))
        ev = membership_change(source, op, grp["id"], member, directory)
        out["membership"].append({"op": op, "group": grp["id"], "member": member, "seq": ev["seq"]})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.mutate_corpus", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default="source")
    for name in ("adds", "edits", "deletes", "acl", "touch", "membership"):
        ap.add_argument(f"--{name}", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--include-planted", action="store_true")
    ap.add_argument("--allow-canonical", action="store_true")
    ap.add_argument("--drop-journal", choices=sorted(JOURNALS), help="remove events from this journal instead of mutating")
    ap.add_argument("--seqs", default="", help="comma-separated seqs for --drop-journal")
    args = ap.parse_args(argv)
    source = Path(args.source)
    if args.drop_journal:
        if source.resolve() == (config.ROOT / "source").resolve() and not args.allow_canonical:
            raise SystemExit("refusing to edit the canonical source journals (pass --allow-canonical)")
        seqs = [int(s) for s in args.seqs.split(",") if s.strip()]
        print(json.dumps({"dropped": drop_journal_lines(source, args.drop_journal, seqs)}))
        return 0
    result = mutate(
        source, adds=args.adds, edits=args.edits, deletes=args.deletes, acl=args.acl, touch=args.touch,
        membership=args.membership, seed=args.seed, include_planted=args.include_planted,
        allow_canonical=args.allow_canonical,
    )
    print(json.dumps({k: len(v) for k, v in result.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
