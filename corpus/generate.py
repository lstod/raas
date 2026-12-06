"""Generate the synthetic Corvane Logistics source tree and eval/questions.yaml (spec §4).

    uv run python -m corpus.generate [--seed 7] [--scale 1] [--out source] [--questions eval/questions.yaml]
                                     [--check] [--docs N]

Planted documents come from corpus/plants.py with their own RNG streams and reserved id numbers (00001-00999
per prefix), so they and the questions are byte-identical at every scale and every --docs cap. Filler
document i always gets the same container, id, text and ACL, so a larger scale only appends documents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from corpus import directory as dirmod
from corpus import plants as plantmod
from corpus import questions as qmod
from corpus import text as textmod
from corpus.lexical import content_stems, contains_value

ROOT = Path(__file__).resolve().parent.parent
FILLER_PER_SCALE = 5200
FILLER_ID_START = 1000
ALL_STAFF = "grp-all-staff"
SIDECAR = ".meta.json"


# --- shared helpers --------------------------------------------------------------------------------------
def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].strip("-")


def rel_path(container: str, folder: str, title: str, doc_id: str) -> tuple[str, str]:
    """(connector, path relative to the connector root)."""
    connector = textmod.CONTAINERS[container]["source"]
    return connector, f"{container}/{folder}/{slugify(title)}-{doc_id.lower()}.md"


def canary_for(seed: int, doc_id: str, attempt: int) -> str:
    return "CNRY-" + hashlib.sha256(f"{seed}:canary:{doc_id}:{attempt}".encode()).hexdigest()[:12]


def render_body(title: str, paragraphs: list[str], canary: str | None) -> str:
    parts = [f"# {title}"] + paragraphs + ([f"Reference: {canary}"] if canary else [])
    return "\n\n".join(parts) + "\n"


def kind_families(container: str, folder: str) -> list[str]:
    kinds = textmod.CONTAINERS[container]["kinds"]
    for k in kinds:
        if k[0] == folder:
            return list(k[3])
    return list(kinds[0][3])


def planted_strings(seed: int) -> tuple[list[str], list[str]]:
    """(values: answer alternates and stale/decoy values; names: bridge entities, units, planted customers and
    the identifiers of every identifier family)."""
    values: set[str] = set()
    for q in plantmod.all_questions(seed):
        for alts in q.answers:
            values.update(alts)
        if q.category != "unanswerable":
            values.update(q.forbidden)
    identifiers = [i for d in plantmod.identifier_draws(seed) for i in d.identifiers]
    names = plantmod.BRIDGE_ENTITIES + plantmod.INTERMEDIATES + plantmod.PLANTED_NAMES + identifiers
    return sorted(values), sorted(names)


def forbidden_regex(seed: int) -> re.Pattern:
    values, names = planted_strings(seed)
    return re.compile("|".join(re.escape(s) for s in sorted(values + names, key=len, reverse=True)), re.IGNORECASE)


# --- planted documents -----------------------------------------------------------------------------------
def _resolve_acl(acl: list[str], directory: dict) -> list[str]:
    heads = {}
    for u in directory["users"]:
        heads.setdefault(u["dept"], u["id"])
    return [heads[a.split(":", 1)[1]] if a.startswith("@head:") else a for a in acl]


def build_planted(seed: int, directory: dict) -> dict[str, dict]:
    """plant key -> record {key, doc_id, connector, path, meta, body}; independent of scale and --docs."""
    banned_by_key: dict[str, set[str]] = {}
    for q in plantmod.all_questions(seed):
        if q.hard_kind == "paraphrase":
            banned_by_key[q.gold[0]] = content_stems(q.question)
        elif q.hard_kind == "bridge":
            banned_by_key[q.gold[1]] = content_stems(q.question)

    counters: dict[str, int] = {}
    records: dict[str, dict] = {}
    for doc in plantmod.all_docs(seed):
        spec = textmod.CONTAINERS[doc.container]
        prefix = spec["prefix"]
        counters[prefix] = counters.get(prefix, 0) + 1
        assert counters[prefix] < FILLER_ID_START
        doc_id = f"{prefix}-{counters[prefix]:05d}"
        acl = _resolve_acl(doc.acl, directory)
        banned = banned_by_key.get(doc.key)
        families = doc.families or kind_families(doc.container, doc.folder)

        rng = random.Random(f"{seed}:planted:{doc.ctx_key or doc.key}")
        ctx = textmod.new_ctx(rng, region=doc.region)
        if doc.city:
            ctx["city"] = doc.city
        context = textmod.paragraphs(rng, families + ["generic"], ctx, rng.randint(140, 320), banned)
        fact_paras = [(f + " " + textmod.paragraph(rng, families, ctx, banned, n_sentences=2)).strip()
                      for f in doc.facts]
        pos = rng.randint(1, max(1, len(context)))
        paras = context[:pos] + fact_paras + context[pos:]

        canary = None
        if ALL_STAFF not in acl:
            attempt = 0
            while True:
                canary = canary_for(seed, doc_id, attempt)
                if not forbidden_regex_cached(seed).search(canary):
                    break
                attempt += 1
        connector, path = rel_path(doc.container, doc.folder, doc.title, doc_id)
        meta = {
            "doc_id": doc_id,
            "title": doc.title,
            "acl": acl,
            "effective_date": doc.effective_date or "2026-09-01",
            "supersedes": records[doc.supersedes]["doc_id"] if doc.supersedes else None,
            "version": doc.version,
            "doc_type": doc.doc_type,
        }
        if connector == "gcs":
            meta["generation"] = 1
        records[doc.key] = {
            "key": doc.key, "doc_id": doc_id, "connector": connector, "path": path, "meta": meta,
            "body": render_body(doc.title, paras, canary), "canary": canary, "planted": True,
        }
    _verify_planted(records, seed)
    return records


_FORBIDDEN: dict[int, re.Pattern] = {}


def forbidden_regex_cached(seed: int) -> re.Pattern:
    if seed not in _FORBIDDEN:
        _FORBIDDEN[seed] = forbidden_regex(seed)
    return _FORBIDDEN[seed]


def _verify_planted(records: dict[str, dict], seed: int) -> None:
    """Answer values live only in their gold docs; bridge entities only in their bridge doc; each identifier
    only in its own family member."""
    texts = {k: r["meta"]["title"] + "\n" + r["body"] for k, r in records.items()}
    errors = []
    for d in plantmod.identifier_draws(seed):
        for key, ident in zip(d.keys, d.identifiers):
            hits = [k for k, t in texts.items() if contains_value(t, ident)]
            if hits != [key]:
                errors.append(f"identifier {ident} in planted docs {hits}, expected [{key}]")
    for q in plantmod.all_questions(seed):
        gold = set(q.gold)
        for alts in q.answers:
            if not any(contains_value(texts[k], a) for k in q.gold for a in alts):
                errors.append(f"{q.qid}: no gold doc contains any of {alts}")
            for k, t in texts.items():
                if k not in gold and any(contains_value(t, a) for a in alts):
                    errors.append(f"{q.qid}: answer {alts} also in planted doc {k}")
        if q.bridge_entity:
            for k, t in texts.items():
                if contains_value(t, q.bridge_entity) != (k == q.gold[0]):
                    errors.append(f"{q.qid}: bridge entity {q.bridge_entity!r} placement wrong in {k}")
    if errors:
        raise ValueError("planted corpus invalid:\n" + "\n".join(errors))


# --- filler documents ------------------------------------------------------------------------------------
class FillerContext:
    def __init__(self, seed: int, directory: dict):
        self.seed = seed
        self.schedule = textmod.schedule()
        self.per_cycle = {c: self.schedule.count(c) for c in set(self.schedule)}
        self.index_in_cycle = []
        seen: dict[str, int] = {}
        for c in self.schedule:
            self.index_in_cycle.append(seen.get(c, 0))
            seen[c] = seen.get(c, 0) + 1
        self.users_by_dept: dict[str, list[str]] = {}
        for u in directory["users"]:
            self.users_by_dept.setdefault(u["dept"], []).append(u["id"])
        self.projects = [g["id"] for g in directory["groups"] if g["id"].startswith("grp-proj-")]
        self.forbidden = forbidden_regex_cached(seed)

    def doc_id(self, i: int) -> tuple[str, str]:
        container = self.schedule[i % len(self.schedule)]
        n = (i // len(self.schedule)) * self.per_cycle[container] + self.index_in_cycle[i % len(self.schedule)]
        return container, f"{textmod.CONTAINERS[container]['prefix']}-{FILLER_ID_START + n:05d}"

    def acl(self, rng: random.Random, container: str) -> list[str]:
        spec = textmod.CONTAINERS[container]
        dept_group = dirmod.DEPT_GROUP[spec["dept"]]
        r = rng.random()
        if r < 0.45:
            return [ALL_STAFF]
        if r < 0.75:
            return [dept_group, "grp-leadership"] if rng.random() < 0.25 and dept_group != "grp-leadership" else [dept_group]
        if r < 0.95:
            if spec["subgroups"] and rng.random() < 0.7:
                return [rng.choice(spec["subgroups"])]
            return [rng.choice(self.projects)]
        pool = self.users_by_dept[spec["dept"]]
        return sorted(rng.sample(pool, rng.randint(2, 3)))

    def build(self, i: int) -> dict:
        container, doc_id = self.doc_id(i)
        attempt = 0
        while True:
            rng = random.Random(f"{self.seed}:filler:{i}:{attempt}")
            d = textmod.filler_doc(rng, container)
            if not any(self.forbidden.search(t) for t in [d["title"]] + d["paragraphs"]):
                break
            attempt += 1
        acl = self.acl(rng, container)
        day = rng.randint(0, 1033)
        effective = (datetime(2024, 1, 1) + timedelta(days=day)).strftime("%Y-%m-%d")
        canary = None
        if ALL_STAFF not in acl:
            c_attempt = 0
            while True:
                canary = canary_for(self.seed, doc_id, c_attempt)
                if not self.forbidden.search(canary):
                    break
                c_attempt += 1
        connector, path = rel_path(container, d["folder"], d["title"], doc_id)
        meta = {
            "doc_id": doc_id, "title": d["title"], "acl": acl, "effective_date": effective, "supersedes": None,
            "version": 1, "doc_type": d["doc_type"],
        }
        if connector == "gcs":
            meta["generation"] = 1
        return {"key": None, "doc_id": doc_id, "connector": connector, "path": path, "meta": meta,
                "body": render_body(d["title"], d["paragraphs"], canary), "canary": canary, "planted": False}


# --- questions and plants manifest -----------------------------------------------------------------------
def questions_for(seed: int) -> tuple[list[dict], dict[str, dict], dict]:
    directory = dirmod.build_directory(seed)
    planted = build_planted(seed, directory)
    return qmod.build_questions(seed, directory, planted), planted, directory


def plants_manifest(directory: dict, questions: list[dict], planted: dict[str, dict]) -> dict:
    acl_by_doc = {r["doc_id"]: r["meta"]["acl"] for r in planted.values()}
    return {
        "planted_docs": sorted(acl_by_doc),
        "askers": sorted({q["asker"] for q in questions}),
        "protected_groups": qmod.protected_groups(directory, questions, acl_by_doc),
    }


# --- writing ---------------------------------------------------------------------------------------------
def _ts(seed: int, seq: int) -> str:
    base = datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(minutes=seed % 1440)
    return (base + timedelta(seconds=seq * 7)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_wipe(out: Path) -> None:
    if not out.exists():
        return
    entries = {p.name for p in out.iterdir()}
    if entries and not entries & {"directory.json", "sharepoint", "gcs", "_canaries.json"}:
        raise SystemExit(f"refusing to wipe {out}: it does not look like a generated source tree")
    shutil.rmtree(out)


def _write(out: Path, record: dict) -> None:
    doc = out / record["connector"] / record["path"]
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(record["body"], encoding="utf-8")
    doc.with_name(doc.name + SIDECAR).write_text(json.dumps(record["meta"], indent=2) + "\n", encoding="utf-8")


def generate(out_dir: Path, seed: int = 7, scale: int = 1, n_docs: int | None = None,
             questions_path: Path | None = None) -> dict:
    """Wipe and rewrite `out_dir`; write the questions file when `questions_path` is given. Returns counts."""
    started = time.monotonic()
    out = Path(out_dir)
    questions, planted, directory = questions_for(seed)
    n_filler = FILLER_PER_SCALE * scale
    if n_docs is not None:
        n_filler = max(0, min(n_filler, n_docs - len(planted)))

    _safe_wipe(out)
    out.mkdir(parents=True)
    (out / "sharepoint").mkdir()
    (out / "gcs").mkdir()
    (out / "directory.json").write_text(json.dumps(directory, indent=2) + "\n", encoding="utf-8")
    (out / "_directory_journal.jsonl").write_text("", encoding="utf-8")

    filler = FillerContext(seed, directory)
    canaries: dict[str, str] = {}
    counts = {"sharepoint": 0, "gcs": 0, "restricted": 0}
    sp_seq = gcs_seq = 0
    with open(out / "sharepoint" / "_delta.jsonl", "w", encoding="utf-8") as sp_journal, \
            open(out / "gcs" / "_notifications.jsonl", "w", encoding="utf-8") as gcs_journal:

        def emit(record: dict) -> None:
            nonlocal sp_seq, gcs_seq
            if record["canary"] in canaries:
                raise ValueError(f"duplicate canary {record['canary']}")
            _write(out, record)
            counts[record["connector"]] += 1
            if record["canary"]:
                canaries[record["canary"]] = record["doc_id"]
                counts["restricted"] += 1
            if record["connector"] == "sharepoint":
                sp_seq += 1
                sp_journal.write(json.dumps({"seq": sp_seq, "op": "upsert", "path": record["path"],
                                             "ts": _ts(seed, sp_seq)}) + "\n")
            else:
                gcs_seq += 1
                gcs_journal.write(json.dumps({"seq": gcs_seq, "event": "OBJECT_FINALIZE", "object": record["path"],
                                              "generation": record["meta"]["generation"],
                                              "ts": _ts(seed, gcs_seq)}) + "\n")

        for record in planted.values():
            emit(record)
        for i in range(n_filler):
            emit(filler.build(i))

    (out / "_canaries.json").write_text(json.dumps(canaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "_plants.json").write_text(json.dumps(plants_manifest(directory, questions, planted), indent=2) + "\n",
                                      encoding="utf-8")
    if questions_path is not None:
        qp = Path(questions_path)
        qp.parent.mkdir(parents=True, exist_ok=True)
        qp.write_text(qmod.render_yaml(questions), encoding="utf-8")

    return {
        "documents": counts["sharepoint"] + counts["gcs"],
        "sharepoint": counts["sharepoint"],
        "gcs": counts["gcs"],
        "planted": len(planted),
        "restricted": counts["restricted"],
        "users": len(directory["users"]),
        "groups": len(directory["groups"]),
        "questions": qmod.counts(questions),
        "seconds": round(time.monotonic() - started, 2),
    }


def check(seed: int, questions_path: Path) -> bool:
    """True when the questions file equals a fresh in-memory generation."""
    questions, _, _ = questions_for(seed)
    path = Path(questions_path)
    return path.exists() and path.read_text(encoding="utf-8") == qmod.render_yaml(questions)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m corpus.generate", description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "source")
    ap.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.yaml")
    ap.add_argument("--check", action="store_true", help="exit 1 if the questions file differs; write nothing")
    ap.add_argument("--docs", type=int, default=None, help="cap the document count (planted docs always kept)")
    args = ap.parse_args(argv)
    if args.check:
        if check(args.seed, args.questions):
            print(f"{args.questions}: up to date")
            return 0
        print(f"{args.questions}: differs from a fresh generation (run python -m corpus.generate)", file=sys.stderr)
        return 1
    print(json.dumps(generate(args.out, args.seed, args.scale, args.docs, args.questions), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
