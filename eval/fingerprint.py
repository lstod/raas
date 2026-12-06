"""Fingerprints that decide when the paid eval must run (spec §4 Fingerprints).

- `corpus_fingerprint`: sha256 over `eval/questions.yaml`, `<source>/_plants.json`, `<source>/_canaries.json`.
- `code_fingerprint`: sha256 over (repo-relative POSIX path, bytes) of every non-test `.py` under `app/`,
  `agent/`, `biz/` and `eval/`, except the gate's own modules and `eval/labels/**`. No import analysis.
- `prompt_fingerprint`: sha256 of canonical JSON of the answer, judge and agent model ids and max_tokens, the
  judge prompt, and per question (file order) the full arguments of the answer-model `complete()` call that
  `answer()` makes, captured by the call log over a recording FakeModel with real retrieval (no API call),
  plus `first_turn_inputs(case)` of every live agent case when `agent.live_eval` exists.

    python -m eval.fingerprint [--source DIR] [--database DB]   prints the four values and `platform` as JSON
    python -m eval.fingerprint --ci --base-ref REF               also decides whether the paid eval runs

`--ci` (spec §4 Fingerprints, the only definition of `paid`): `paid=false skip_reason=push` on a push
(`GITHUB_EVENT_NAME=push`); `paid=false skip_reason=baseline_pr` when `eval.gate.is_baseline_pr` holds;
`paid=true` when the base's `eval/baseline.json` is missing or invalid, was built on another platform, or
either fingerprint differs from it; otherwise `paid=false skip_reason=unchanged`. Any error is printed and
gives `paid=true` with exit 0. `paid` and `skip_reason` go to `$GITHUB_OUTPUT`; a table of both fingerprints
for the PR tree, the base's baseline and (when the PR changes it) the PR's baseline goes to the log and
`$GITHUB_STEP_SUMMARY`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import yaml

from app import config

CODE_DIRS = ("app", "agent", "biz", "eval")
CODE_EXCLUDED_FILES = frozenset({"eval/gate.py", "eval/fingerprint.py", "eval/ci_costs.py"})
CODE_EXCLUDED_PREFIXES = ("eval/labels/",)
CORPUS_SOURCE_FILES = ("_plants.json", "_canaries.json")
_MISSING = b"\xff" * 8


def _update(h, data: bytes | None) -> None:
    """Length-prefixed bytes, so no two input sequences hash alike; None (absent file) has its own marker."""
    if data is None:
        h.update(_MISSING)
        return
    h.update(len(data).to_bytes(8, "big"))
    h.update(data)


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.is_file() else None


def corpus_fingerprint(source_dir: str | Path | None = None, questions_path: str | Path | None = None) -> str:
    source = config.source_dir(source_dir)
    questions = Path(questions_path) if questions_path else config.ROOT / "eval" / "questions.yaml"
    h = hashlib.sha256()
    for path in (questions, *(source / name for name in CORPUS_SOURCE_FILES)):
        _update(h, _read(path))
    return h.hexdigest()


def is_test_file(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return "tests" in parts[:-1] or name.startswith("test_") or name == "conftest.py"


def code_files(root: str | Path | None = None) -> list[str]:
    """Repo-relative POSIX paths of the files `code_fingerprint` covers, sorted."""
    root = Path(root or config.ROOT)
    out = []
    for top in CODE_DIRS:
        base = root / top
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if is_test_file(rel) or rel in CODE_EXCLUDED_FILES or rel.startswith(CODE_EXCLUDED_PREFIXES):
                continue
            out.append(rel)
    return sorted(out)


def code_fingerprint(root: str | Path | None = None) -> str:
    root = Path(root or config.ROOT)
    h = hashlib.sha256()
    for rel in code_files(root):
        _update(h, rel.encode("utf-8"))
        _update(h, (root / rel).read_bytes())
    return h.hexdigest()


# --- prompt fingerprint -----------------------------------------------------------------------------------
MODEL_PURPOSES = ("answer", "judge", "agent")
AGENT_CASES = config.ROOT / "eval" / "agent_cases.yaml"
NO_CALL = "no_call"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def platform() -> str:
    return {"linux": "linux", "darwin": "darwin"}.get(sys.platform, sys.platform)


def models_section() -> dict:
    return {p: {"id": config.get(f"models.{p}.id"), "max_tokens": config.get(f"models.{p}.max_tokens")}
            for p in MODEL_PURPOSES}


def answer_calls(conn, source_dir: str | Path | None, questions: list[dict]) -> list:
    """Per question, `[question_id, kwargs]` of the answer-model call `answer()` makes, or `"no_call"`."""
    from app import answer as answer_mod
    from app import provider
    from eval import calllog

    out = []
    recorder = provider.FakeModel("echo")
    with calllog.suppress(), provider.using(recorder), calllog.bind(None, keep_kwargs=True) as log:
        for q in questions:
            start = len(log.records)
            answer_mod.answer(q["asker"], q["question"], model=None, conn=conn,
                              source_dir=str(source_dir) if source_dir is not None else None)
            calls = [r["kwargs"] for r in log.records[start:] if r["purpose"] == "answer"]
            out.append([q["id"], calls if calls else NO_CALL])
    return out


def _live_eval():
    try:
        if importlib.util.find_spec("agent.live_eval") is None:
            return None
    except (ModuleNotFoundError, ValueError):
        return None
    return importlib.import_module("agent.live_eval")


def agent_first_turns(cases_path: str | Path | None = None) -> list | None:
    """`[case_id, first_turn_inputs(case)]` per live agent case, or None when `agent.live_eval` is absent."""
    live = _live_eval()
    if live is None:
        return None
    path = Path(cases_path or AGENT_CASES)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else []
    cases = data.get("cases", []) if isinstance(data, dict) else (data or [])
    return [[c.get("id"), live.first_turn_inputs(c)] for c in cases]


def prompt_fingerprint(conn, source_dir: str | Path | None, questions: list[dict], *,
                       agent_cases: str | Path | None = None) -> str:
    from eval import judge

    payload = {
        "models": models_section(),
        "judge_prompt": hashlib.sha256(judge.JUDGE_PROMPT.read_bytes()).hexdigest(),
        "answer_calls": answer_calls(conn, source_dir, questions),
        "agent_first_turns": agent_first_turns(agent_cases),
    }
    return hashlib.sha256(canonical(payload)).hexdigest()


def fingerprints(conn, source_dir: str | Path | None, questions: list[dict]) -> dict:
    return {
        "prompt_fingerprint": prompt_fingerprint(conn, source_dir, questions),
        "code_fingerprint": code_fingerprint(),
        "corpus_fingerprint": corpus_fingerprint(source_dir),
        "platform": platform(),
    }


# --- paid decision (CI) ------------------------------------------------------------------------------------
FP_KEYS = ("prompt_fingerprint", "code_fingerprint")


def _fp_row(label: str, data: dict | None, pr: dict | None) -> dict:
    row = {"source": label}
    for key in FP_KEYS:
        value = data.get(key) if isinstance(data, dict) else None
        row[key] = value
        if pr is None:
            row[f"{key}_equal"] = "-"
        elif value is None or pr.get(key) is None:
            row[f"{key}_equal"] = "n/a"
        else:
            row[f"{key}_equal"] = "yes" if value == pr.get(key) else "no"
    return row


def fingerprint_table(pr: dict | None, base_baseline: dict | None, pr_baseline: dict | None,
                      pr_changes_baseline: bool) -> list[dict]:
    rows = [_fp_row("PR tree (this run)", pr, None), _fp_row("base eval/baseline.json", base_baseline, pr or {})]
    if pr_changes_baseline:
        rows.append(_fp_row("PR eval/baseline.json", pr_baseline, pr or {}))
    return rows


def paid_decision(base_ref: str, pr: dict, *, corpus_fp: str, repo: str | Path | None = None) -> dict:
    """`{paid, skip_reason, reason, table}` for a pull request whose tree has fingerprints `pr`."""
    from eval import gate

    base_sha = gate.resolve(base_ref, repo)
    if base_sha is None:
        raise RuntimeError(f"base ref {base_ref} does not resolve")
    base_baseline = gate._parse(gate.read_at(base_sha, gate.BASELINE, repo), "json")
    changed = gate.changed_files(base_sha, repo)
    pr_baseline = gate._parse(gate.read_worktree(gate.BASELINE, repo), "json") if gate.BASELINE in changed else None
    table = fingerprint_table(pr, base_baseline, pr_baseline, gate.BASELINE in changed)
    out = {"table": table, "base_sha": base_sha}
    is_bpr, bpr_reasons = gate.baseline_pr_check(base_sha, corpus_fp=corpus_fp, prompt_fp=pr.get("prompt_fingerprint"),
                                                 code_fp=pr.get("code_fingerprint"), platform=pr.get("platform"),
                                                 repo=repo)
    if is_bpr:
        return {**out, "paid": False, "skip_reason": "baseline_pr", "reason": "the PR only adds a valid baseline"}
    if base_baseline is None:
        return {**out, "paid": True, "skip_reason": None, "reason": "the base has no valid eval/baseline.json"}
    valid, reasons = gate.validate_baseline(base_baseline, base_sha, corpus_fp, repo)
    if not valid:
        return {**out, "paid": True, "skip_reason": None, "reason": "baseline_invalid: " + "; ".join(reasons)}
    if base_baseline.get("platform") != pr.get("platform"):
        return {**out, "paid": True, "skip_reason": None,
                "reason": f"baseline platform {base_baseline.get('platform')} != {pr.get('platform')}"}
    differ = [k for k in FP_KEYS if base_baseline.get(k) != pr.get(k)]
    if differ:
        return {**out, "paid": True, "skip_reason": None, "reason": f"{', '.join(differ)} changed"}
    return {**out, "paid": False, "skip_reason": "unchanged", "reason": "both fingerprints equal the baseline's"}


def render_table(rows: list[dict]) -> str:
    head = "| source | prompt_fingerprint | code_fingerprint | prompt equal | code equal |"
    lines = [head, "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['source']} | {r['prompt_fingerprint'] or 'absent'} | {r['code_fingerprint'] or 'absent'} "
                     f"| {r['prompt_fingerprint_equal']} | {r['code_fingerprint_equal']} |")
    return "\n".join(lines)


def _append_env_file(var: str, text: str) -> None:
    path = os.environ.get(var)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def ci_main(args: argparse.Namespace) -> int:
    """Never fails: any error gives paid=true."""
    from app import db
    from eval.common import load_questions, require_source

    decision: dict = {"paid": True, "skip_reason": None, "reason": "", "table": []}
    pr: dict | None = None
    push = os.environ.get("GITHUB_EVENT_NAME", "") == "push"
    try:
        source = require_source(args.source)
        questions = load_questions(args.questions)
        with db.connect(args.database) as conn:
            pr = {"prompt_fingerprint": prompt_fingerprint(conn, source, questions),
                  "code_fingerprint": code_fingerprint(args.repo), "platform": platform()}
        corpus = corpus_fingerprint(source)
        if push:
            from eval import gate

            base_sha = gate.resolve(args.base_ref, args.repo)
            base_baseline = gate._parse(gate.read_at(base_sha, gate.BASELINE, args.repo), "json") if base_sha else None
            decision["table"] = fingerprint_table(pr, base_baseline, None, False)
        else:
            decision = paid_decision(args.base_ref, pr, corpus_fp=corpus, repo=args.repo)
    except (Exception, SystemExit) as exc:
        traceback.print_exc()
        decision = {**decision, "paid": True, "skip_reason": None,
                    "reason": f"fingerprint step error ({type(exc).__name__}: {exc}); paying to be safe"}
        if pr is not None and not decision["table"]:
            decision["table"] = fingerprint_table(pr, None, None, False)
    if push:
        decision.update({"paid": False, "skip_reason": "push", "reason": "push to main: the PR already paid"})
    paid = "true" if decision["paid"] else "false"
    skip = decision["skip_reason"] or ""
    _append_env_file("GITHUB_OUTPUT", f"paid={paid}\nskip_reason={skip}\n")
    table = render_table(decision["table"]) if decision["table"] else "(fingerprints unavailable)"
    text = f"paid={paid} skip_reason={skip or '-'}: {decision['reason']}\n\n{table}\n"
    print(text)
    _append_env_file("GITHUB_STEP_SUMMARY", f"### Eval fingerprints\n\n{text}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    from app import db
    from eval.common import load_questions, require_source

    ap = argparse.ArgumentParser(prog="python -m eval.fingerprint", description="Eval fingerprints as JSON")
    ap.add_argument("--source", default=None, help="source dir (default RAAS_SOURCE_DIR, else source.dir)")
    ap.add_argument("--database", default=None, help="database URL (default DATABASE_URL)")
    ap.add_argument("--questions", default=None, help="questions file (default eval/questions.yaml)")
    ap.add_argument("--ci", action="store_true", help="decide paid=true|false against the base ref's baseline")
    ap.add_argument("--base-ref", default=None, help="with --ci: the PR's base (HEAD^1) or the push's `before`")
    ap.add_argument("--repo", default=None, help="git checkout to read (default the repo root)")
    args = ap.parse_args(argv)
    if args.ci:
        if not args.base_ref:
            args.base_ref = "HEAD^1"
        return ci_main(args)
    source = require_source(args.source)
    questions = load_questions(args.questions)
    with db.connect(args.database) as conn:
        print(json.dumps(fingerprints(conn, source, questions)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
