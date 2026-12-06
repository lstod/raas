"""Eval-run kill test: a killed and resumed `eval.run` gives the clean run's results without double work.

    python -m scripts.kill_test_eval [--source DIR] [--database URL|NAME] [--questions FILE] [--runs-dir DIR]
                                     [--out docs/evidence/eval-kill.json]

FakeModel answers and the fake judge only (no API call; the children get an empty ANTHROPIC_API_KEY). Reads
the index read-only (default: DATABASE_URL, normally `raas` with a current real-embedder index).

1. A clean run: `eval.run --model fake --judge fake --workers 4`.
2. The same in a subprocess with `RAAS_KILL_AFTER_QUESTIONS` = a third of the questions; it exits 137 right
   after that many result lines. The script then appends a half-written line to `results.jsonl` (the torn
   write a kill mid-write leaves) and runs `--resume`.
3. Counts come from the killed run's `calls.jsonl` (lines before the resume = the killed segment) and its
   results. `in_flight_at_kill` = questions with an answer call but no result line at the kill.

Writes the evidence file and exits 1 unless `ok`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app import config
from eval import calllog
from eval import run as run_mod
from eval.common import load_questions, require_source
from scripts._evidence import EVIDENCE_DIR, host_info

WORKERS = 4
PARTIAL = '{"question_id": "q-torn", "answer": "half writ'


def _cmd(run_args: list[str], args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "-m", "eval.run", "--model", "fake", "--judge", "fake", "--workers", str(WORKERS),
           *run_args]
    for flag, value in (("--source", args.source), ("--database", args.database), ("--questions", args.questions),
                        ("--runs-dir", args.runs_dir)):
        if value:
            cmd += [flag, str(value)]
    return cmd


def _env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k != run_mod.KILL_ENV}
    env.update({"ANTHROPIC_API_KEY": "", "PYTHONPATH": str(config.ROOT), **extra})
    return env


def _run(cmd: list[str], env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=config.ROOT, env=env, capture_output=True, text=True, timeout=3600)


def _lines(path: Path) -> list[dict]:
    return run_mod.read_jsonl(path)


def _verdict(row: dict):
    j = row.get("judge")
    return None if j is None else (j.get("correct"), j.get("faithful"))


def _per_question(calls: list[dict], purpose: str) -> Counter:
    return Counter(c["question_id"] for c in calls if c.get("purpose") == purpose and c.get("question_id"))


def analyse(*, questions: list[dict], killed_after: int, kill_code: int, clean_rows: list[dict],
            killed_rows: list[dict], final_rows: list[dict], calls_killed: list[dict], calls_all: list[dict],
            discarded_bytes: int, clean_complete: bool, resumed_complete: bool) -> dict:
    done_at_kill = {r["question_id"] for r in killed_rows}
    in_flight = sorted({c["question_id"] for c in calls_killed
                        if c.get("purpose") == "answer" and c.get("question_id")} - done_at_kill)
    answers, judges = _per_question(calls_all, "answer"), _per_question(calls_all, "judge")
    final_ids = [r["question_id"] for r in final_rows]
    completed = set(final_ids)
    not_in_flight = [q["id"] for q in questions if q["id"] not in in_flight]
    with_answer = [qid for qid in completed if answers[qid] > 0]

    def mx(counter: Counter, ids) -> int:
        return max((counter[i] for i in ids), default=0)

    out = {
        "n_questions": len(questions),
        "killed_after": killed_after,
        "kill_exit_code": kill_code,
        "in_flight_at_kill": in_flight,
        "truncated_line_discarded": discarded_bytes == len(PARTIAL.encode()),
        "completed_match_clean_run": Counter((r["question_id"], r["answer"], _verdict(r)) for r in final_rows)
                                     == Counter((r["question_id"], r["answer"], _verdict(r)) for r in clean_rows),
        "duplicate_result_lines": len(final_ids) - len(completed),
        "answer_calls_max_not_in_flight": mx(answers, not_in_flight),
        "answer_calls_max_in_flight": mx(answers, in_flight),
        "judge_calls_max": mx(judges, not_in_flight),
        "judge_calls_max_in_flight": mx(judges, in_flight),
        "judge_calls_min_completed_with_answer": min((judges[q] for q in with_answer), default=0),
        "clean_run_complete": clean_complete,
        "resumed_run_complete": resumed_complete,
    }
    out["ok"] = bool(
        kill_code == 137 and clean_complete and resumed_complete
        and out["truncated_line_discarded"] and out["completed_match_clean_run"]
        and out["duplicate_result_lines"] == 0 and out["answer_calls_max_not_in_flight"] == 1
        and out["answer_calls_max_in_flight"] <= 2 and out["judge_calls_max"] <= 2
        and out["judge_calls_max_in_flight"] <= 4 and out["judge_calls_min_completed_with_answer"] >= 1
        and len(completed) == len(questions)
    )
    return out


def kill_test(args: argparse.Namespace) -> dict:
    require_source(args.source)
    questions = load_questions(args.questions)
    killed_after = max(1, len(questions) // 3)
    runs = Path(args.runs_dir or config.ROOT / "runs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    clean_id, kill_id = f"kill-clean-{stamp}", f"kill-run-{stamp}"

    clean = _run(_cmd(["--run-id", clean_id], args), _env())
    if clean.returncode != 0:
        raise RuntimeError(f"clean run failed ({clean.returncode}): {clean.stderr[-2000:]}")
    killed = _run(_cmd(["--run-id", kill_id], args), _env(**{run_mod.KILL_ENV: str(killed_after)}))
    kill_dir = runs / f"eval-{kill_id}"
    killed_rows = _lines(kill_dir / run_mod.RESULTS)
    calls_killed = _lines(kill_dir / calllog.CALLS_FILE)
    with open(kill_dir / run_mod.RESULTS, "a", encoding="utf-8") as f:
        f.write(PARTIAL)
    resumed = _run(_cmd(["--resume", kill_id], args), _env())
    segments = json.loads((kill_dir / run_mod.LEDGER_STATE).read_text())["segments"]

    def complete(run_id: str) -> bool:
        path = runs / f"eval-{run_id}" / run_mod.SUMMARY
        return path.exists() and bool(json.loads(path.read_text()).get("complete"))

    result = analyse(
        questions=questions, killed_after=killed_after, kill_code=killed.returncode,
        clean_rows=_lines(runs / f"eval-{clean_id}" / run_mod.RESULTS), killed_rows=killed_rows,
        final_rows=_lines(kill_dir / run_mod.RESULTS), calls_killed=calls_killed,
        calls_all=_lines(kill_dir / calllog.CALLS_FILE),
        discarded_bytes=int(segments[-1].get("discarded_bytes") or 0) if len(segments) > 1 else 0,
        clean_complete=complete(clean_id), resumed_complete=resumed.returncode == 0 and complete(kill_id),
    )
    summary = json.loads((kill_dir / run_mod.SUMMARY).read_text()) if (kill_dir / run_mod.SUMMARY).exists() else {}
    result.update({
        "runs": {"clean": clean_id, "killed": kill_id},
        "workers": WORKERS,
        "database": summary.get("database"),
        "source_dir": summary.get("source_dir"),
        "embedder": summary.get("embedder"),
        "git_sha": config.git_sha(),
        "config_hash": config.config_hash(),
        "host": host_info(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.kill_test_eval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default=None)
    ap.add_argument("--database", default=None)
    ap.add_argument("--questions", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--out", type=Path, default=EVIDENCE_DIR / "eval-kill.json")
    args = ap.parse_args(argv)
    result = kill_test(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("ok", "n_questions", "killed_after", "in_flight_at_kill",
                                             "duplicate_result_lines", "completed_match_clean_run")}))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
