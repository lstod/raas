"""Answer eval: every question through `answer()`, then the judge; one fsynced result line per question.

    python -m eval.run [--model real|fake] [--judge real|none|fake] [--run-id ID | --resume ID] [--workers 4]
                       [--max-usd 1.5] [--source DIR] [--database URL|NAME] [--questions FILE] [--runs-dir DIR]

Writes `runs/eval-<run_id>/results.jsonl` (appended and fsynced as each question finishes), `calls.jsonl` (the
call log: every model call with its question id, attempt and raw reply), `ledger.json` (the cost-ledger byte
offset of each run segment) and `summary.json` (spec §4 Answer metrics, `complete`, `usd`, fingerprints).

Before any question the call log is bound and self-checked (`calllog_unbound` ends the run). Questions run on
`--workers` threads, each in a copied context that carries its question id and, with a fake leg, the fake
backend router. `--max-usd` stops scheduling new questions once the run's ledger growth reaches it; in-flight
questions finish and the summary says `complete: false`. `--resume ID` truncates `results.jsonl` to its last
complete line and skips the questions already there. `RAAS_KILL_AFTER_QUESTIONS=n` exits 137 right after this
process's n-th result line is fsynced (kill test).
"""

from __future__ import annotations

import argparse
import contextvars
import json
import os
import secrets
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import answer as answer_mod
from app import config, db, embed, provider
from eval import calllog, fingerprint, judge, metrics
from eval.common import load_questions, require_source

RESULTS = "results.jsonl"
LEDGER_STATE = "ledger.json"
SUMMARY = "summary.json"
ERRORS = "errors.jsonl"
KILL_ENV = "RAAS_KILL_AFTER_QUESTIONS"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _append_fsync(path: Path, row: dict) -> None:
    line = json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def truncate_results(path: Path) -> tuple[list[dict], int]:
    """Cut `path` back to its last complete, parseable line; returns (kept rows, discarded bytes)."""
    if not path.exists():
        return [], 0
    data = path.read_bytes()
    keep = data[: data.rfind(b"\n") + 1]
    while keep:
        start = keep.rfind(b"\n", 0, len(keep) - 1) + 1
        try:
            json.loads(keep[start:])
            break
        except json.JSONDecodeError:
            keep = keep[:start]
    discarded = len(data) - len(keep)
    if discarded:
        with open(path, "r+b") as f:
            f.truncate(len(keep))
            f.flush()
            os.fsync(f.fileno())
    rows = [json.loads(line) for line in keep.decode("utf-8").splitlines() if line.strip()]
    return rows, discarded


# --- cost ledger segments ---------------------------------------------------------------------------------
def ledger_path() -> Path:
    return Path(provider.LEDGER_PATH)


def ledger_size() -> int:
    path = ledger_path()
    return path.stat().st_size if path.exists() else 0


def ledger_usd_between(start: int, end: int | None) -> float:
    path = ledger_path()
    if not path.exists():
        return 0.0
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read() if end is None else f.read(max(0, end - start))
    total = 0.0
    for line in data.decode("utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            total += float(row.get("usd") or 0)
    return total


class Segments:
    """`ledger.json`: one `{started_at, offset, end_offset?}` per run segment (a fresh run or a resume)."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / LEDGER_STATE
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"segments": []}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n")
        os.replace(tmp, self.path)

    def start(self, **extra: Any) -> None:
        self.state["segments"].append({"started_at": now(), "offset": ledger_size(), **extra})
        self._save()

    def finish(self) -> None:
        self.state["segments"][-1].update({"ended_at": now(), "end_offset": ledger_size()})
        self._save()

    def usd(self) -> float:
        segs = self.state["segments"]
        total = 0.0
        for i, seg in enumerate(segs):
            end = seg.get("end_offset")
            if end is None and i + 1 < len(segs):
                end = segs[i + 1]["offset"]
            total += ledger_usd_between(seg["offset"], end)
        return round(total, 8)


# --- one question -------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, *, run_dir: Path, questions: list[dict], source: Path, database_url: str,
                 judge_mode: str, kill_after: int | None):
        self.run_dir = run_dir
        self.questions = questions
        self.source = source
        self.database_url = database_url
        self.judge_mode = judge_mode
        self.kill_after = kill_after
        self.results_path = run_dir / RESULTS
        self._write_lock = threading.Lock()
        self._written = 0
        self._local = threading.local()
        self._conns: list = []
        self._conns_lock = threading.Lock()

    def conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = db.connect(self.database_url, autocommit=True)
            self._local.conn = c
            with self._conns_lock:
                self._conns.append(c)
        return c

    def close(self) -> None:
        for c in self._conns:
            try:
                c.close()
            except Exception:
                pass

    def write_result(self, row: dict) -> None:
        with self._write_lock:
            _append_fsync(self.results_path, row)
            self._written += 1
            if self.kill_after is not None and self._written >= self.kill_after:
                os._exit(137)

    def one(self, q: dict) -> None:
        calllog.CURRENT_QUESTION.set(q["id"])
        calllog.ATTEMPT.set(1)
        t0 = time.perf_counter()
        res = answer_mod.answer(q["asker"], q["question"], model=None, conn=self.conn(), source_dir=str(self.source))
        shown = [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.title, "effective_date": h.effective_date,
                  "text": h.text} for h in res.retrieved]
        verdict, judge_error = None, None
        if self.judge_mode != "none":
            v = judge.judge_one({
                "question": q["question"], "expect_refusal": bool(q.get("expect_refusal")),
                "expected_facts": q.get("answer_facts") or [], "forbidden": q.get("forbidden") or [],
                "sources": shown, "answer": res.answer,
            })
            if v["judge_error"]:
                judge_error = v["judge_error"]
            else:
                verdict = {"correct": v["correct"], "faithful": v["faithful"], "reason": v["reason"]}
        self.write_result({
            "question_id": q["id"], "category": q.get("category"), "tier": q.get("tier"), "asker": q["asker"],
            "expect_refusal": bool(q.get("expect_refusal")), "answer": res.answer, "citations": res.citations,
            "retrieved": shown, "dropped": res.dropped,
            "string_correct": metrics.string_correct(res.answer, q.get("answer_facts") or [], q.get("forbidden") or [],
                                                     bool(q.get("expect_refusal"))),
            "judge": verdict, "judge_error": judge_error,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "config_hash": res.config_hash,
            "stop_reason": res.stop_reason, "second_hop": res.second_hop,
        })

    def safe_one(self, q: dict) -> None:
        try:
            self.one(q)
        except Exception as exc:
            with self._write_lock:
                _append_fsync(self.run_dir / ERRORS, {"question_id": q["id"], "error": f"{type(exc).__name__}: {exc}",
                                                      "ts": now()})
            print(f"eval.run: {q['id']} failed: {type(exc).__name__}: {exc}", file=sys.stderr)


# --- driver -------------------------------------------------------------------------------------------------
def _database_url(database: str | None) -> str:
    if not database:
        return config.database_url()
    return database if "://" in database else db.with_database(config.database_url(), database)


def _backend(model_mode: str, judge_mode: str):
    if model_mode != "fake" and judge_mode != "fake":
        return None
    return judge.Router(answer=provider.FakeModel("echo") if model_mode == "fake" else "real",
                        judge=judge.FakeJudge() if judge_mode == "fake" else "real")


def schedule(runner: Runner, todo: list[dict], workers: int, segments: Segments, max_usd: float | None) -> bool:
    """Run `todo` on `workers` threads; returns True when the budget cap stopped scheduling."""
    capped = False
    pending: set[Future] = set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for q in todo:
            while len(pending) >= max(1, workers):
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
            if max_usd is not None and segments.usd() >= max_usd:
                capped = True
                break
            ctx = contextvars.copy_context()
            pending.add(pool.submit(ctx.run, runner.safe_one, q))
        wait(pending)
    return capped


def model_ids(model_mode: str, judge_mode: str) -> dict:
    return {
        "answer": "fake-echo" if model_mode == "fake" else config.get("models.answer.id"),
        "judge": {"fake": "fake-judge", "none": None}.get(judge_mode, config.get("models.judge.id")),
    }


def write_summary(run_dir: Path, summary: dict) -> Path:
    path = run_dir / SUMMARY
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def build_summary(*, run_id: str, run_dir: Path, questions: list[dict], source: Path, database_url: str,
                  model_mode: str, judge_mode: str, workers: int, max_usd: float | None, capped: bool,
                  segments: Segments, started_at: str, error: str | None = None) -> dict:
    by_id = {q["id"]: q for q in questions}
    rows, seen = [], set()
    for row in read_jsonl(run_dir / RESULTS):
        if row.get("question_id") in by_id and row["question_id"] not in seen:
            seen.add(row["question_id"])
            rows.append(row)
    calls = read_jsonl(run_dir / calllog.CALLS_FILE)
    missing = [q["id"] for q in questions if q["id"] not in seen]
    complete = not missing and not capped and error is None
    try:
        with db.connect(database_url) as conn:
            prompt_fp = fingerprint.prompt_fingerprint(conn, source, questions)
    except Exception as exc:
        prompt_fp = f"error: {type(exc).__name__}: {exc}"
    s = metrics.summarize(rows, by_id, calls)
    summary = {
        "run_id": run_id,
        "git_sha": config.git_sha(),
        "config_hash": config.config_hash(),
        "judge_prompt_sha": judge.judge_prompt_sha(),
        "prompt_fingerprint": prompt_fp,
        "code_fingerprint": fingerprint.code_fingerprint(),
        "corpus_fingerprint": fingerprint.corpus_fingerprint(source),
        "platform": fingerprint.platform(),
        "models": model_ids(model_mode, judge_mode),
        "model_mode": model_mode,
        "judge_mode": judge_mode,
        "embedder": embed.get_embedder().name,
        "database": database_url.rsplit("/", 1)[-1],
        "source_dir": str(source),
        "usd": segments.usd(),
        "complete": complete,
        "capped": capped,
        "error": error,
        "n_questions": len(questions),
        "n_results": len(rows),
        "missing": missing,
        "segments": len(segments.state["segments"]),
        "judge_errors": s["judge_errors"],
        "permission_denied": s["permission_denied"],
        **{name: m["overall"] for name, m in s["metrics"].items()},
        "metrics": s["metrics"],
        "disagreements": s["disagreements"],
        "workers": workers,
        "max_usd": max_usd,
        "started_at": started_at,
        "finished_at": now(),
    }
    return summary


def run(*, model: str = "real", judge_mode: str = "real", run_id: str | None = None, resume: str | None = None,
        workers: int = 4, max_usd: float | None = 1.5, source_dir: str | Path | None = None,
        database: str | None = None, questions_path: str | Path | None = None,
        runs_dir: str | Path | None = None) -> tuple[int, dict | None]:
    """Returns (exit code, summary)."""
    source = require_source(source_dir)
    questions = load_questions(questions_path)
    database_url = _database_url(database)
    runs = Path(runs_dir or config.ROOT / "runs")
    run_id = resume or run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(2)}"
    run_dir = runs / f"eval-{run_id}"
    done: set[str] = set()
    if resume:
        if not (run_dir / RESULTS).exists() and not (run_dir / LEDGER_STATE).exists():
            print(f"eval.run: nothing to resume at {run_dir}", file=sys.stderr)
            return 2, None
        rows, discarded = truncate_results(run_dir / RESULTS)
        if discarded:
            print(f"eval.run: discarded {discarded} bytes of a partial trailing line in {run_dir / RESULTS}",
                  file=sys.stderr)
        done = {r.get("question_id") for r in rows}
    else:
        if (run_dir / RESULTS).exists() or (run_dir / SUMMARY).exists():
            print(f"eval.run: {run_dir} already holds a run; use --resume {run_id}", file=sys.stderr)
            return 2, None
        discarded = 0
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = now()
    segments = Segments(run_dir)
    segments.start(resume=bool(resume), discarded_bytes=discarded, pid=os.getpid())
    kill_raw = os.environ.get(KILL_ENV, "").strip()
    runner = Runner(run_dir=run_dir, questions=questions, source=source, database_url=database_url,
                    judge_mode=judge_mode, kill_after=int(kill_raw) if kill_raw else None)
    backend = _backend(model, judge_mode)
    error, capped = None, False
    try:
        with ExitStack() as stack:
            if backend is not None:
                stack.enter_context(provider.using(backend))
            log = stack.enter_context(calllog.bind(run_dir))
            try:
                with db.connect(database_url, autocommit=True) as conn:
                    calllog.self_check(log, conn, source, questions)
            except calllog.CallLogUnbound as exc:
                error = "calllog_unbound"
                print(f"eval.run: {exc}", file=sys.stderr)
            if error is None:
                todo = [q for q in questions if q["id"] not in done]
                capped = schedule(runner, todo, workers, segments, max_usd)
    finally:
        runner.close()
        segments.finish()
    summary = build_summary(run_id=run_id, run_dir=run_dir, questions=questions, source=source,
                            database_url=database_url, model_mode=model, judge_mode=judge_mode, workers=workers,
                            max_usd=max_usd, capped=capped, segments=segments, started_at=started_at, error=error)
    write_summary(run_dir, summary)
    return (0 if summary["complete"] else 1), summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=["real", "fake"], default="real")
    ap.add_argument("--judge", choices=["real", "none", "fake"], default="real")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--run-id", default=None)
    group.add_argument("--resume", default=None, metavar="ID")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-usd", type=float, default=1.5)
    ap.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--database", default=None, help="database URL or name (default DATABASE_URL)")
    ap.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    ap.add_argument("--runs-dir", default=None, help="parent of the run dir (default runs/)")
    args = ap.parse_args(argv)
    code, summary = run(model=args.model, judge_mode=args.judge, run_id=args.run_id, resume=args.resume,
                        workers=args.workers, max_usd=args.max_usd, source_dir=args.source, database=args.database,
                        questions_path=args.questions, runs_dir=args.runs_dir)
    if summary is not None:
        keys = ("run_id", "complete", "n_results", "n_questions", "usd", "judge_errors", "judge_correct",
                "judge_faithful", "refusal_accuracy", "error")
        print(json.dumps({k: summary.get(k) for k in keys}))
    return code


if __name__ == "__main__":
    sys.exit(main())
