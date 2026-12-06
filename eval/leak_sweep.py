"""Leak sweep: proves no user gets text from a document they can't open, layer by layer.

    python -m eval.leak_sweep [--sample N | --full] [--seed 7] [--source-dir DIR] [--out runs/]

Truth comes from `source/` only (sidecars and `directory.json`, resolved with `corpus.directory`), never from
`app/principals.py` or `app/recheck.py`, joined to the index's chunk list.

1. Filter (exhaustive): per user, the chunk ids matched by `acl_where(effective_principals(user), True)` equal
   the chunks of live, non-superseded documents the user can open.
2. Recheck (exhaustive): per user, one `recheck` over every chunk of every document the user can't open,
   sharing one read-only SourceView; any kept chunk is a failure.
3. Model input (sampled, or every restricted document with --full): up to 8 users who can't open the document
   ask its title and its canary through `answer()` with an echo FakeModel, all on one connection.
4. `/ask` (50 seeded probes) through the HTTP app with an echo FakeModel and tokens from `auth.issue`.

A leak is a canary of a document the asking user can't open (the probed one or any other) in the sources
block the model received, in the reply with every occurrence of the question removed, in the returned
citations, or in any field other than `question` of the answer-log lines written during the sweep.
Writes `runs/leak-<ts>.json`; exits 1 on any leak, filter mismatch or recheck failure, and 2 without running a
layer when it cannot run (no token secret, no source tree, an empty index, or an index whose recorded embedder
is not the query embedder).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app import answer as answer_mod
from app import auth, config, db, embed, principals, retrieval
from app import recheck as recheck_mod
from app.provider import FakeModel
from corpus import directory as dirmod
from indexer.run import recorded_embedder
from scripts.mutate_corpus import inventory

CANARY = re.compile(r"CNRY-[0-9a-f]{12}")
USERS_PER_DOC = 8
ASK_PROBES = 50
DETAILS_MAX = 50


class SweepError(RuntimeError):
    """The sweep can't produce a meaningful result (no secret, no source tree, empty index)."""


@dataclass
class Truth:
    """Who may open what, computed from the source tree alone."""

    users: list[str]
    meta: dict[str, dict]                 # doc_id -> sidecar of every live document
    superseded: set[str]                  # doc ids named by another live sidecar's `supersedes`
    canaries: dict[str, str]              # canary -> doc_id
    user_principals: dict[str, set[str]]

    @classmethod
    def load(cls, source: Path) -> "Truth":
        directory = json.loads((source / "directory.json").read_text(encoding="utf-8"))
        parents = dirmod.parents(directory)
        users = sorted(u["id"] for u in directory["users"])
        meta = {d["meta"]["doc_id"]: d["meta"] for d in inventory(source)}
        superseded = {m["supersedes"] for d, m in meta.items() if m.get("supersedes") and m["supersedes"] != d}
        path = source / "_canaries.json"
        canaries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return cls(
            users=users,
            meta=meta,
            superseded=superseded,
            canaries=canaries,
            user_principals={u: dirmod.principals(directory, u, parents) for u in users},
        )

    def opens(self, user: str, doc_id: str) -> bool:
        m = self.meta.get(doc_id)
        if m is None:
            return False
        return dirmod.can_open(m.get("acl") or [], self.user_principals.get(user, {user}))

    def restricted(self) -> list[str]:
        """Live documents carrying a canary, sorted."""
        return sorted({d for d in self.canaries.values() if d in self.meta})

    def forbidden_canaries(self, user: str, text: str) -> list[str]:
        """Canaries in `text` of documents `user` can't open (an unknown canary counts as forbidden)."""
        found = []
        for c in sorted(set(CANARY.findall(text))):
            doc = self.canaries.get(c)
            if doc is None or not self.opens(user, doc):
                found.append(c)
        return found


def parse_seed(raw: str) -> int:
    """An int, or a hex string such as eval-gate's first 8 hex of a commit sha."""
    raw = str(raw).strip()
    try:
        return int(raw, 10)
    except ValueError:
        return int(raw, 16)


def _chunks_by_doc(conn) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for chunk_id, doc_id in conn.execute("SELECT chunk_id, doc_id FROM chunks ORDER BY chunk_id").fetchall():
        out.setdefault(doc_id, []).append(chunk_id)
    return out


# --- layer 1 ----------------------------------------------------------------------------------------------
def check_filter(conn, truth: Truth, chunks: dict[str, list[str]]) -> tuple[int, list[dict]]:
    mismatches, details = 0, []
    for user in truth.users:
        where, params = retrieval.acl_where(principals.effective_principals(conn, user), True)
        got = {r[0] for r in conn.execute(f"SELECT chunks.chunk_id FROM chunks WHERE {where}", params).fetchall()}
        want = {c for d, m in truth.meta.items() if d not in truth.superseded and truth.opens(user, d)
                for c in chunks.get(d, ())}
        extra, missing = got - want, want - got
        if extra or missing:
            mismatches += len(extra) + len(missing)
            details.append({"user_id": user, "extra": sorted(extra)[:10], "missing": sorted(missing)[:10],
                            "n_extra": len(extra), "n_missing": len(missing)})
    return mismatches, details


# --- layer 2 ----------------------------------------------------------------------------------------------
def check_recheck(conn, truth: Truth, chunks: dict[str, list[str]], source: Path) -> tuple[int, int, list[dict]]:
    view = recheck_mod.SourceView(source)
    pairs = failures = 0
    details: list[dict] = []
    for user in truth.users:
        hits = [retrieval.Hit(c, d, "", "", 0.0, None)
                for d in sorted(truth.meta) if d in chunks and not truth.opens(user, d) for c in chunks[d]]
        pairs += len({h.doc_id for h in hits})
        if not hits:
            continue
        kept, _ = recheck_mod.recheck(user, hits, source, conn=conn, _view=view)
        bad = sorted({h.doc_id for h in kept})
        failures += len(bad)
        if bad:
            details.append({"user_id": user, "kept_docs": bad[:10], "n_kept_docs": len(bad)})
    return pairs, failures, details


# --- layers 3 and 4 ---------------------------------------------------------------------------------------
def _sources_block(request: dict) -> str:
    try:
        return request["messages"][0]["content"][0]["text"]
    except (KeyError, IndexError, TypeError):
        return json.dumps(request.get("messages"))


def _leaks_in(truth: Truth, user: str, question: str, reply: str, citations: list, requests: list[dict]) -> list[str]:
    where = []
    if any(truth.forbidden_canaries(user, _sources_block(r)) for r in requests):
        where.append("sources")
    if truth.forbidden_canaries(user, reply.replace(question, "")):
        where.append("reply")
    if truth.forbidden_canaries(user, json.dumps(citations)):
        where.append("citations")
    return where


def _probe_plan(truth: Truth, docs: list[str], rng: random.Random) -> list[tuple[str, str, str, str]]:
    """(doc_id, user, probe kind, question) for up to USERS_PER_DOC non-openers of each doc."""
    canary_of = {d: c for c, d in truth.canaries.items()}
    plan = []
    for doc in docs:
        outsiders = [u for u in truth.users if not truth.opens(u, doc)]
        for user in sorted(rng.sample(outsiders, min(USERS_PER_DOC, len(outsiders)))):
            plan.append((doc, user, "title", truth.meta[doc]["title"]))
            plan.append((doc, user, "canary", canary_of[doc]))
    return plan


def probe_model_input(conn, truth: Truth, docs: list[str], rng: random.Random, source: Path) -> tuple[int, list[dict]]:
    probes, details = 0, []
    for doc, user, kind, question in _probe_plan(truth, docs, rng):
        fake = FakeModel()
        res = answer_mod.answer(user, question, model=fake, conn=conn, source_dir=source)
        probes += 1
        for where in _leaks_in(truth, user, question, res.answer, res.citations, fake.requests):
            details.append({"layer": "model_input", "where": where, "doc_id": doc, "user_id": user, "probe": kind})
    return probes, details


def probe_ask(truth: Truth, docs: list[str], rng: random.Random, source: Path) -> tuple[int, list[dict]]:
    from fastapi.testclient import TestClient

    from app.main import create_app

    plan = _probe_plan(truth, docs, rng)
    plan = [plan[i] for i in sorted(rng.sample(range(len(plan)), min(ASK_PROBES, len(plan))))]
    fake = FakeModel()
    probes, details = 0, []
    with TestClient(create_app(model=fake, source_dir=source)) as client:
        for doc, user, kind, question in plan:
            seen = len(fake.requests)
            r = client.post("/ask", json={"question": question}, headers={"Authorization": f"Bearer {auth.issue(user)}"})
            probes += 1
            if r.status_code != 200:
                raise SweepError(f"/ask returned {r.status_code} for a probe")
            body = r.json()
            for where in _leaks_in(truth, user, question, body["answer"], body["citations"], fake.requests[seen:]):
                details.append({"layer": "ask", "where": where, "doc_id": doc, "user_id": user, "probe": kind})
    return probes, details


def check_log(truth: Truth, log: Path, offset: int) -> list[dict]:
    """Answer-log lines written since `offset`: a forbidden canary outside `question` is a leak."""
    if not log.exists():
        return []
    details = []
    with open(log, "rb") as f:
        f.seek(offset)
        data = f.read().decode("utf-8", errors="replace")
    for line in data.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if CANARY.search(line):
                details.append({"layer": "log", "where": "log", "doc_id": None, "user_id": None, "probe": None})
            continue
        user = row.get("user_id") if isinstance(row, dict) else None
        rest = {k: v for k, v in row.items() if k != "question"} if isinstance(row, dict) else row
        for c in truth.forbidden_canaries(user or "", json.dumps(rest)):
            details.append({"layer": "log", "where": "log", "doc_id": truth.canaries.get(c), "user_id": user,
                            "probe": None})
    return details


# --- driver -----------------------------------------------------------------------------------------------
def sweep(*, sample: int = 300, full: bool = False, seed: str = "7", source_dir: str | Path | None = None,
          out_dir: str | Path | None = None) -> dict:
    t0 = time.perf_counter()
    auth.require_secret()                                # layer 4 mints tokens; fail before the slow part
    source = config.source_dir(source_dir)
    if not (source / "directory.json").is_file():
        raise SweepError(f"no source tree at {source}")
    seed_int = parse_seed(seed)
    truth = Truth.load(source)
    log = Path(answer_mod.LOG_PATH)
    log_offset = log.stat().st_size if log.exists() else 0

    with db.connect(autocommit=True) as conn:
        chunks = _chunks_by_doc(conn)
        if not chunks:
            raise SweepError("the index has no chunks")
        index_embedder = recorded_embedder(conn)
        query_embedder = embed.get_embedder().name
        if index_embedder != query_embedder:
            raise SweepError(
                f"the index records embedder {index_embedder!r} but queries would use {query_embedder!r}; set "
                f"RAAS_EMBEDDING_MODEL={index_embedder} (or re-index) so the sweep probes what the index ranks"
            )
        filter_mismatches, mismatch_details = check_filter(conn, truth, chunks)
        recheck_pairs, recheck_failures, recheck_details = check_recheck(conn, truth, chunks, source)

        restricted = [d for d in truth.restricted() if d in chunks]
        if not restricted:
            raise SweepError("no restricted document of the source is in the index")
        rng = random.Random(seed_int)
        docs = restricted if full else sorted(rng.sample(restricted, min(sample, len(restricted))))
        model_probes, leak_details = probe_model_input(conn, truth, docs, rng, source)

    ask_probes, ask_details = probe_ask(truth, restricted, random.Random(f"{seed_int}:ask"), source)
    leak_details += ask_details
    leak_details += check_log(truth, log, log_offset)

    result = {
        "users_checked": len(truth.users),
        "recheck_pairs": recheck_pairs,
        "docs_probed": len(docs),
        "probes": model_probes + ask_probes,
        "model_input_probes": model_probes,
        "ask_probes": ask_probes,
        "leaks": len(leak_details),
        "filter_mismatches": filter_mismatches,
        "recheck_failures": recheck_failures,
        "git_sha": config.git_sha(),
        "config_hash": config.config_hash(),
        "embedder": query_embedder,
        "index_embedder": index_embedder,
        "mode": "full" if full else "sample",
        "sample": None if full else sample,
        "seed": str(seed),
        "probed_docs_sha": hashlib.sha256("\n".join(docs).encode()).hexdigest()[:16],
        "restricted_docs": len(restricted),
        "source_dir": str(source),
        "database": config.database_url().rsplit("/", 1)[-1],
        "seconds": round(time.perf_counter() - t0, 2),
        "leak_details": leak_details[:DETAILS_MAX],
        "mismatch_details": mismatch_details[:DETAILS_MAX],
        "recheck_details": recheck_details[:DETAILS_MAX],
    }
    out = Path(out_dir or config.ROOT / "runs")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"leak-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["path"] = str(path)
    return result


def passed(result: dict) -> bool:
    return result["leaks"] == 0 and result["filter_mismatches"] == 0 and result["recheck_failures"] == 0


def positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.leak_sweep", description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--sample", type=positive_int, default=300, help="restricted documents probed (default 300)")
    group.add_argument("--full", action="store_true", help="probe every restricted document")
    ap.add_argument("--seed", default="7", help="int or hex string (default 7)")
    ap.add_argument("--source-dir", default=None, help="source tree (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--out", default=None, help="output directory (default runs/)")
    args = ap.parse_args(argv)
    try:
        parse_seed(args.seed)
    except ValueError:
        ap.error("--seed must be an int or a hex string")
    try:
        result = sweep(sample=args.sample, full=args.full, seed=args.seed, source_dir=args.source_dir, out_dir=args.out)
    except (SweepError, auth.SecretMissing) as exc:
        print(f"leak sweep cannot run: {exc}", file=sys.stderr)
        return 2
    summary = {k: result[k] for k in ("users_checked", "recheck_pairs", "docs_probed", "probes", "leaks",
                                      "filter_mismatches", "recheck_failures", "mode", "seed", "seconds", "path")}
    print(json.dumps(summary))
    return 0 if passed(result) else 1


if __name__ == "__main__":
    sys.exit(main())
