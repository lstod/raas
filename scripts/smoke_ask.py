"""Live smoke of `/ask` (AC-13): 5 pinned questions through an in-process app with the configured answer model.

    python -m scripts.smoke_ask [--fake] [--questions eval/questions.yaml] [--source DIR]

Picks the first 4 `single_doc` and the first `permission_denied` questions in file order, mints a token for
each asker with `auth.issue`, and posts each to `/ask` on a `create_app()` TestClient. Every
`provider.complete` call in the run is counted, and the cost ledger (runs/costs.jsonl) is read before and
after. Exits 0 only if every permitted answer cites at least one gold doc, the denied answer is the
no-answer text byte for byte, and the ledger gained one line per model call. `--fake` runs the same flow on
the echo FakeModel: no API calls, no ledger lines, so the ledger must gain 0. Tokens are never printed.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import yaml

from app import auth, config, provider
from app.answer import no_answer_text
from scripts import costs

QUESTIONS_PATH = config.ROOT / "eval" / "questions.yaml"
N_SINGLE = 4
TOKEN_TTL_S = 600


def select(questions: list[dict]) -> list[dict]:
    """The first 4 `single_doc` and the first `permission_denied` questions, in file order."""
    singles = [q for q in questions if q.get("category") == "single_doc"][:N_SINGLE]
    denied = [q for q in questions if q.get("category") == "permission_denied"][:1]
    if len(singles) < N_SINGLE or not denied:
        raise ValueError(f"need {N_SINGLE} single_doc and 1 permission_denied questions, "
                         f"found {len(singles)} and {len(denied)}")
    chosen = {id(q) for q in singles + denied}
    return [q for q in questions if id(q) in chosen]


def load_questions(path: Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []


@contextmanager
def counting_complete() -> Iterator[list[str]]:
    """Rebinds `app.provider.complete`, and every loaded module's reference to the same function, to a
    wrapper that records each call's purpose; restores them all on exit."""
    original = provider.complete
    calls: list[str] = []

    def counted(*args, **kwargs):
        calls.append(kwargs.get("purpose", args[0] if args else "?"))
        return original(*args, **kwargs)

    holders: list[tuple[object, str]] = []
    for mod in list(sys.modules.values()):
        try:
            names = [name for name, value in list(vars(mod).items()) if value is original]
        except TypeError:
            continue
        holders.extend((mod, name) for name in names)
    try:
        for mod, name in holders:
            setattr(mod, name, counted)
        yield calls
    finally:
        for mod, name in holders:
            setattr(mod, name, original)


@dataclass
class Outcome:
    qid: str
    category: str
    asker: str
    question: str
    gold_docs: list[str]
    status: int | None = None
    answer: str = ""
    citations: list[dict] = field(default_factory=list)
    error: str = ""
    ok: bool = False


def judge(q: dict, status: int | None, body: dict | None, no_answer: str) -> Outcome:
    out = Outcome(qid=q["id"], category=q["category"], asker=q["asker"], question=q["question"],
                  gold_docs=list(q.get("gold_docs") or []), status=status)
    if status != 200 or body is None:
        return out
    out.answer = body.get("answer", "")
    out.citations = list(body.get("citations") or [])
    if q["category"] == "permission_denied":
        out.ok = out.answer == no_answer and not out.citations
    else:
        out.ok = any(c.get("doc_id") in out.gold_docs for c in out.citations)
    return out


def _print_outcome(o: Outcome) -> None:
    print(f"\n[{o.qid}] {o.category} asker={o.asker} status={o.status} {'PASS' if o.ok else 'FAIL'}")
    print(f"  Q: {o.question}")
    if o.error:
        print(f"  error: {o.error}")
    else:
        print(f"  A: {o.answer}")
    print(f"  gold: {', '.join(o.gold_docs) or '-'}")
    for c in o.citations:
        mark = "*" if c.get("doc_id") in o.gold_docs else " "
        print(f"  {mark} cite {c.get('chunk_id')}  {c.get('title')}")


def run(questions_path: Path, *, fake: bool, source_dir: Path | None) -> int:
    from fastapi.testclient import TestClient

    from app.main import create_app

    picked = select(load_questions(questions_path))
    no_answer = no_answer_text()
    model_id = config.get("models.answer.id")
    fake_model = provider.FakeModel() if fake else None
    dbname = config.database_url().rsplit("/", 1)[-1].split("?", 1)[0]
    print(f"smoke_ask: {len(picked)} questions from {questions_path}, database {dbname}, "
          f"model {'FakeModel (echo)' if fake else model_id}")

    before = costs.summary()
    outcomes: list[Outcome] = []
    backend = provider.using(fake_model) if fake else nullcontext()
    with backend, counting_complete() as calls:
        with TestClient(create_app(model=fake_model, source_dir=source_dir)) as client:
            for q in picked:
                try:
                    headers = {"Authorization": f"Bearer {auth.issue(q['asker'], ttl_s=TOKEN_TTL_S)}"}
                    r = client.post("/ask", json={"question": q["question"]}, headers=headers)
                    o = judge(q, r.status_code, r.json() if r.status_code == 200 else None, no_answer)
                    if r.status_code != 200:
                        o.error = f"HTTP {r.status_code}"
                except Exception as exc:
                    o = judge(q, None, None, no_answer)
                    o.error = f"{type(exc).__name__}: {exc}"
                outcomes.append(o)
                _print_outcome(o)
    after = costs.summary()

    model_calls = len(calls)
    gained = after["calls"] - before["calls"]
    expected = 0 if fake else model_calls
    usd_added = after["total_usd"] - before["total_usd"]
    ledger_ok = gained == expected
    fake_ok = not fake or len(fake_model.requests) == model_calls
    print(f"\nmodel calls: {model_calls}   ledger lines: {before['calls']} -> {after['calls']} (+{gained}, "
          f"expected +{expected})   USD added: {usd_added:.6f}   ledger total USD {after['total_usd']:.6f} "
          f"of budget {after['budget_usd']:.2f}")
    if fake and not fake_ok:
        print(f"FakeModel saw {len(fake_model.requests)} requests but {model_calls} calls were counted")
    passed = all(o.ok for o in outcomes) and ledger_ok and fake_ok
    print(f"smoke_ask: {'PASS' if passed else 'FAIL'} "
          f"({sum(o.ok for o in outcomes)}/{len(outcomes)} questions, ledger {'ok' if ledger_ok else 'MISMATCH'})")
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.smoke_ask", description=__doc__.splitlines()[0])
    ap.add_argument("--fake", action="store_true", help="use the echo FakeModel (offline, no cost)")
    ap.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="questions file (default eval/questions.yaml)")
    ap.add_argument("--source", type=Path, default=None, help="source tree (default: RAAS_SOURCE_DIR or source.dir)")
    args = ap.parse_args(argv)
    try:
        return run(args.questions, fake=args.fake, source_dir=args.source)
    except (ValueError, auth.SecretMissing) as exc:
        print(f"smoke_ask: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
