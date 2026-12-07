"""Release gate: must-hold and regression rules, read from the PR's base ref, over this run's eval outputs.

    python -m eval.gate --base-ref REF --retrieval 'runs/retrieval-*.json' --leak 'runs/leak-*.json'
                        --expect-paid true|false [--eval 'runs/eval-*/summary.json'] [--agent 'runs/agent-*.json']
                        [--source DIR] [--out-dir runs/]

Rules, the baseline and the judge agreement come from `git show <base-ref>:<path>` (`eval/gate.yaml`,
`eval/baseline.json`, `eval/labels/agreement.json`), never from the PR's tree. Modes: `bootstrap` when the base
has no `gate.yaml` (the PR tree's `gate.yaml` and `agreement.json`, must-hold rules only), `no_baseline` when
it has `gate.yaml` but no `baseline.json` (regressions reported, never failed), else `baseline`, where an
invalid baseline (`git_sha` not an ancestor of the base ref, config hash or judge prompt sha different at that
SHA, corpus fingerprint different from the current one) fails the gate. A PR that edits any watched file is
reported in `gate_config_changed`; a PR that edits `baseline.json` has the new file validated too.

`--expect-paid` says whether the paid step was expected to run (the fingerprint step decided); `SKIP_REASON`
(env) says why not: `unchanged`, `push`, or `baseline_pr`, in which case the new baseline file's recorded
must-holds are checked and answer rules are scored from its metrics. Input globs are expanded here (newest
match); no match is a missing input. Prints a table, writes `runs/gate-<ts>.json`, exits 0 (pass) or 1.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import yaml

from app import config

GATE_YAML = "eval/gate.yaml"
BASELINE = "eval/baseline.json"
AGREEMENT = "eval/labels/agreement.json"
DEPLOYMENT = "config/deployment.yaml"
JUDGE_PROMPT = "config/prompts/judge.md"
LIVE_EVAL = "agent/live_eval.py"
WATCHED = (GATE_YAML, BASELINE, AGREEMENT, "eval/gate.py", "eval/fingerprint.py")
WATCHED_PREFIXES = (".github/workflows/",)
BASELINE_FIELDS = ("git_sha", "config_hash", "judge_prompt_sha", "corpus_fingerprint", "prompt_fingerprint",
                   "code_fingerprint")
PAID_INPUTS = ("eval", "agent", "agreement")
SKIP_TEXT = {"unchanged": "skipped (fingerprints unchanged)", "push": "skipped (push to main)"}
EPS = 1e-9


# --- git ----------------------------------------------------------------------------------------------------
def _repo(repo: str | Path | None) -> Path:
    return Path(repo) if repo is not None else config.ROOT


def _git(repo: str | Path | None, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=_repo(repo), capture_output=True)


def resolve(ref: str, repo: str | Path | None = None) -> str | None:
    proc = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    return proc.stdout.decode().strip() if proc.returncode == 0 else None


def read_at(ref: str, path: str, repo: str | Path | None = None) -> bytes | None:
    """`git show <ref>:<path>`, or None when the file (or ref) doesn't exist."""
    proc = _git(repo, "show", f"{ref}:{path}")
    return proc.stdout if proc.returncode == 0 else None


def read_worktree(path: str, repo: str | Path | None = None) -> bytes | None:
    p = _repo(repo) / path
    return p.read_bytes() if p.is_file() else None


def _parse(data: bytes | None, kind: str) -> Any:
    if data is None:
        return None
    try:
        return json.loads(data) if kind == "json" else yaml.safe_load(data)
    except (json.JSONDecodeError, yaml.YAMLError, UnicodeDecodeError):
        return None


def is_ancestor(sha: str, ref: str, repo: str | Path | None = None) -> bool:
    return _git(repo, "merge-base", "--is-ancestor", sha, ref).returncode == 0


def changed_files(base_ref: str, repo: str | Path | None = None) -> list[str]:
    """Files the PR changes relative to its base (`git diff --name-only <base>...HEAD`)."""
    proc = _git(repo, "diff", "--name-only", f"{base_ref}...HEAD")
    if proc.returncode != 0:
        raise RuntimeError(f"git diff against {base_ref} failed: {proc.stderr.decode().strip()}")
    return sorted(line for line in proc.stdout.decode().splitlines() if line.strip())


def watched_changes(changed: list[str]) -> list[str]:
    return [p for p in changed if p in WATCHED or p.startswith(WATCHED_PREFIXES)]


# --- provenance ---------------------------------------------------------------------------------------------
def _prompt_rels(node: Any) -> list[str]:
    """Mirror of `app.config._prompt_files`: every `prompt:` value, as a path under `config/`."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "prompt" and isinstance(value, str):
                found.append(str(PurePosixPath("config") / value))
            else:
                found.extend(_prompt_rels(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_prompt_rels(value))
    return found


def config_hash_from(read: Callable[[str], bytes | None]) -> str | None:
    """`app.config.config_hash()` over files from `read` (None when a file is missing)."""
    deployment = read(DEPLOYMENT)
    if deployment is None:
        return None
    h = hashlib.sha256(deployment)
    for rel in sorted(set(_prompt_rels(yaml.safe_load(deployment) or {})), key=lambda r: PurePosixPath(r).parts):
        data = read(rel)
        if data is None:
            return None
        h.update(PurePosixPath(rel).name.encode())
        h.update(data)
    return h.hexdigest()[:16]


def config_hash_at(sha: str, repo: str | Path | None = None) -> str | None:
    return config_hash_from(lambda rel: read_at(sha, rel, repo))


def judge_prompt_sha_at(sha: str, repo: str | Path | None = None) -> str | None:
    data = read_at(sha, JUDGE_PROMPT, repo)
    return hashlib.sha256(data).hexdigest() if data is not None else None


def validate_baseline(baseline: Any, base_ref: str, corpus_fp: str, repo: str | Path | None = None) -> tuple[bool, list[str]]:
    """(valid, reasons): `git_sha` an ancestor of `base_ref`, config hash and judge prompt sha equal at that SHA,
    corpus fingerprint equal to `corpus_fp`."""
    if not isinstance(baseline, dict):
        return False, ["baseline is missing or not a JSON object"]
    missing = [f for f in BASELINE_FIELDS if not baseline.get(f)]
    if missing:
        return False, [f"baseline lacks {', '.join(missing)}"]
    sha, reasons = str(baseline["git_sha"]), []
    if not is_ancestor(sha, base_ref, repo):
        reasons.append(f"git_sha {sha[:12]} is not an ancestor of the base ref {base_ref}")
    at = config_hash_at(sha, repo)
    if at != baseline["config_hash"]:
        reasons.append(f"config_hash {baseline['config_hash']} != {at} computed at {sha[:12]}")
    judge_sha = judge_prompt_sha_at(sha, repo)
    if judge_sha != baseline["judge_prompt_sha"]:
        reasons.append(f"judge_prompt_sha differs from {JUDGE_PROMPT} at {sha[:12]}")
    if corpus_fp != baseline["corpus_fingerprint"]:
        reasons.append("corpus_fingerprint differs from the current corpus")
    return not reasons, reasons


def baseline_notes(baseline: Any, repo: str | Path | None = None) -> list[str]:
    """Differences from the current tree that are reported, not failed."""
    if not isinstance(baseline, dict):
        return []
    notes = []
    current = config_hash_from(lambda rel: read_worktree(rel, repo))
    if current != baseline.get("config_hash"):
        notes.append(f"current config_hash {current} differs from the baseline's {baseline.get('config_hash')}")
    return notes


def baseline_pr_check(base_ref: str, *, corpus_fp: str, prompt_fp: str | None, code_fp: str | None,
                      platform: str | None = None, repo: str | Path | None = None) -> tuple[bool, list[str]]:
    """(is_baseline_pr, reasons): the PR changes only `eval/baseline.json`, the new file is valid, and its
    `prompt_fingerprint` and `code_fingerprint` (and platform) equal the PR tree's."""
    from eval import fingerprint

    changed = changed_files(base_ref, repo)
    if changed != [BASELINE]:
        return False, [f"the PR changes {changed or 'nothing'}, not only {BASELINE}"]
    new = _parse(read_worktree(BASELINE, repo), "json")
    valid, reasons = validate_baseline(new, base_ref, corpus_fp, repo)
    if not valid:
        return False, reasons
    platform = platform or fingerprint.platform()
    if new.get("platform") != platform:
        reasons.append(f"baseline platform {new.get('platform')} != {platform}")
    if new.get("prompt_fingerprint") != prompt_fp:
        reasons.append("prompt_fingerprint differs from the PR tree's")
    if new.get("code_fingerprint") != code_fp:
        reasons.append("code_fingerprint differs from the PR tree's")
    return not reasons, reasons


def is_baseline_pr(base_ref: str, *, corpus_fp: str, prompt_fp: str | None, code_fp: str | None,
                   platform: str | None = None, repo: str | Path | None = None) -> bool:
    return baseline_pr_check(base_ref, corpus_fp=corpus_fp, prompt_fp=prompt_fp, code_fp=code_fp,
                             platform=platform, repo=repo)[0]


# --- context ------------------------------------------------------------------------------------------------
@dataclass
class Context:
    base_ref: str
    base_sha: str | None
    mode: str                               # bootstrap | no_baseline | baseline | invalid_base
    rules: dict
    baseline: dict | None
    agreement: dict | None
    changed: list[str] = field(default_factory=list)
    gate_config_changed: list[str] = field(default_factory=list)
    baseline_valid: bool | None = None
    baseline_reasons: list[str] = field(default_factory=list)
    baseline_notes: list[str] = field(default_factory=list)
    new_baseline: dict | None = None
    new_baseline_valid: bool | None = None
    new_baseline_reasons: list[str] = field(default_factory=list)
    base_error: str | None = None


def load_context(base_ref: str, corpus_fp: str, repo: str | Path | None = None) -> Context:
    base_sha = resolve(base_ref, repo)
    if base_sha is None:
        return Context(base_ref, None, "invalid_base", {}, None, None)
    base_rules = _parse(read_at(base_sha, GATE_YAML, repo), "yaml")
    if base_rules is None:
        mode = "bootstrap"
        rules = _parse(read_worktree(GATE_YAML, repo), "yaml") or {}
        agreement = _parse(read_worktree(AGREEMENT, repo), "json")
        baseline = None
    else:
        rules = base_rules
        agreement = _parse(read_at(base_sha, AGREEMENT, repo), "json")
        baseline = _parse(read_at(base_sha, BASELINE, repo), "json")
        mode = "baseline" if read_at(base_sha, BASELINE, repo) is not None else "no_baseline"
    ctx = Context(base_ref, base_sha, mode, rules, baseline, agreement)
    try:
        ctx.changed = changed_files(base_sha, repo)
    except Exception as exc:  # noqa: BLE001 - recorded as a failing base_ref rule
        ctx.base_error = f"{type(exc).__name__}: {exc}"
    ctx.gate_config_changed = watched_changes(ctx.changed)
    if mode == "baseline":
        ctx.baseline_valid, ctx.baseline_reasons = validate_baseline(baseline, base_sha, corpus_fp, repo)
        ctx.baseline_notes = baseline_notes(baseline, repo)
    if BASELINE in ctx.changed:
        ctx.new_baseline = _parse(read_worktree(BASELINE, repo), "json")
        ctx.new_baseline_valid, ctx.new_baseline_reasons = validate_baseline(ctx.new_baseline, base_sha, corpus_fp, repo)
    return ctx


# --- rules --------------------------------------------------------------------------------------------------
def get_path(data: Any, path: str) -> Any:
    node = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) <= EPS
    return actual == expected


def _rule(name: str, kind: str, status: str, base: Any = None, pr: Any = None, tolerance: Any = None,
          reason: str = "") -> dict:
    return {"name": name, "kind": kind, "status": status, "base": base, "pr": pr, "tolerance": tolerance,
            "reason": reason}


def n_controls(agent: dict | None) -> int | None:
    if not isinstance(agent, dict):
        return None
    n = get_path(agent, "metrics.n_controls") or agent.get("n_controls")
    if n:
        return int(n)
    cases = [c for c in agent.get("cases") or [] if isinstance(c, dict) and c.get("kind") == "control"]
    return len(cases) or None


@dataclass
class Settings:
    expect_paid: bool
    skip_reason: str | None
    agent_applicable: bool


def _required(input_name: str, s: Settings) -> bool:
    if input_name in ("leak", "retrieval"):
        return True
    if input_name == "agent":
        return s.expect_paid and s.agent_applicable
    return s.expect_paid


def _skip_text(s: Settings) -> str:
    return SKIP_TEXT.get(s.skip_reason or "", "skipped (expect-paid false)")


def must_hold_rules(ctx: Context, inputs: dict, s: Settings) -> list[dict]:
    out = []
    baseline_pr = not s.expect_paid and s.skip_reason == "baseline_pr"
    for r in ctx.rules.get("must_hold") or []:
        name, inp = r["name"], r["input"]
        if inp == "agent" and not s.agent_applicable:
            out.append(_rule(name, "must_hold", "not_applicable", reason=f"{LIVE_EVAL} not in the PR tree"))
            continue
        if inp in PAID_INPUTS and not s.expect_paid:
            text = "checked from the new baseline's must_hold" if baseline_pr else _skip_text(s)
            out.append(_rule(name, "must_hold", "skipped", reason=text))
            continue
        data = inputs.get(inp)
        if data is None:
            out.append(_rule(name, "must_hold", "fail" if _required(inp, s) else "skipped",
                             reason=f"missing_input:{inp}"))
            continue
        actual = get_path(data, r["path"])
        expected = get_path(data, r["other"]) if r.get("op") == "eq_path" else r.get("value")
        if actual is None or expected is None:
            out.append(_rule(name, "must_hold", "fail", expected, actual, 0, f"missing field {r['path']} in {inp}"))
            continue
        ok = _equal(actual, expected)
        out.append(_rule(name, "must_hold", "pass" if ok else "fail", expected, actual, 0,
                         "" if ok else f"{r['path']} = {actual}, must be {expected}"))
    if baseline_pr:
        out.extend(new_baseline_must_holds(ctx))
    return out


def new_baseline_must_holds(ctx: Context) -> list[dict]:
    runs = (ctx.new_baseline or {}).get("must_hold")
    if not isinstance(runs, list) or not runs:
        return [_rule("baseline_must_hold", "must_hold", "fail", reason="the new baseline records no must_hold")]
    out = []
    for i, run in enumerate(runs, start=1):
        for key, value in sorted((run or {}).items()):
            if key == "run" or value is None:
                continue
            out.append(_rule(f"baseline_must_hold:run{i}:{key}", "must_hold", "pass" if value is True else "fail",
                             True, value, 0, "" if value is True else f"run {i} {key} = {value}"))
    return out


def _tolerance(kind: str, n: Any, spread: Any) -> float | None:
    if not n:
        return None
    one = 1.0 / float(n)
    if kind == "spread_or_one_question":
        return max(float(spread or 0.0), one)
    if kind == "spread_or_two_questions":
        return max(float(spread or 0.0), 2 * one)
    return one


def _eval_values(data: dict | None, metric: str) -> tuple[Any, Any]:
    m = get_path(data, f"metrics.{metric}") if data else None
    if isinstance(m, dict):
        return m.get("overall"), m.get("n")
    return None, None


def _base_values(baseline: dict | None, r: dict) -> tuple[Any, Any, Any]:
    """(base value, spread, n) from a baseline file for regression rule `r`."""
    if not isinstance(baseline, dict):
        return None, None, None
    if r["input"] == "retrieval":
        return get_path(baseline.get("retrieval"), r["path"]), None, None
    section = baseline.get("metrics") if r["input"] == "eval" else baseline.get("agent")
    m = (section or {}).get(r["metric"])
    if not isinstance(m, dict):
        return None, None, None
    n = m.get("n") if r["input"] == "eval" else (section or {}).get("n_controls")
    return m.get("mean"), m.get("spread"), n


def regression_rules(ctx: Context, inputs: dict, s: Settings) -> list[dict]:
    out = []
    baseline_pr = not s.expect_paid and s.skip_reason == "baseline_pr"
    for r in ctx.rules.get("regression") or []:
        name, inp = r["name"], r["input"]
        if ctx.mode == "bootstrap":
            out.append(_rule(name, "regression", "skipped", reason="skipped (bootstrap)"))
            continue
        if inp == "agent" and not s.agent_applicable:
            out.append(_rule(name, "regression", "not_applicable", reason=f"{LIVE_EVAL} not in the PR tree"))
            continue
        scored_from_new = inp in ("eval", "agent") and baseline_pr
        if inp in ("eval", "agent") and not s.expect_paid and not baseline_pr:
            out.append(_rule(name, "regression", "skipped", reason=_skip_text(s)))
            continue
        if ctx.mode == "no_baseline":
            out.append(_rule(name, "regression", "no_baseline", reason="the base has no eval/baseline.json"))
            continue
        if ctx.baseline_valid is False:
            out.append(_rule(name, "regression", "skipped", reason="baseline_invalid"))
            continue
        base, spread, base_n = _base_values(ctx.baseline, r)
        if scored_from_new:
            pr, _, n = _base_values(ctx.new_baseline, r)
            n = n or base_n
        else:
            data = inputs.get(inp)
            if data is None:
                out.append(_rule(name, "regression", "fail" if _required(inp, s) else "skipped",
                                 reason=f"missing_input:{inp}"))
                continue
            if inp == "retrieval":
                pr, n = get_path(data, r["path"]), get_path(data, r["n_path"])
            elif inp == "eval":
                pr, n = _eval_values(data, r["metric"])
            else:
                pr, n = get_path(data, f"metrics.{r['metric']}"), n_controls(data)
        if base is None:
            out.append(_rule(name, "regression", "no_baseline", None, pr, reason="metric absent from the baseline"))
            continue
        tol = _tolerance(r["tolerance"], n, spread)
        if pr is None or tol is None:
            out.append(_rule(name, "regression", "fail", base, pr, tol, "metric or its n missing from the PR input"))
            continue
        if r["direction"] == "drop":
            ok = float(pr) >= float(base) - tol - EPS
        else:
            ok = float(pr) <= float(base) + tol + EPS
        verb = "dropped" if r["direction"] == "drop" else "rose"
        out.append(_rule(name, "regression", "pass" if ok else "fail", base, pr, round(tol, 6),
                         "" if ok else f"{verb} by {abs(float(pr) - float(base)):.4f}, tolerance {tol:.4f}"))
    return out


def report_rules(ctx: Context, inputs: dict) -> list[dict]:
    out = []
    for r in ctx.rules.get("report") or []:
        pr, _ = _eval_values(inputs.get(r["input"]), r["metric"])
        base = get_path(ctx.baseline, f"metrics.{r['metric']}.mean") if ctx.baseline else None
        out.append(_rule(r["name"], "report", "report", base, pr, None, "reported, never gated"))
    return out


def provenance_rules(ctx: Context) -> list[dict]:
    out = []
    if ctx.mode == "invalid_base":
        out.append(_rule("base_ref", "must_hold", "fail", reason=f"base ref {ctx.base_ref} does not resolve"))
    if ctx.base_error:
        out.append(_rule("base_ref", "must_hold", "fail", reason=f"diff against {ctx.base_ref}: {ctx.base_error}"))
    if not ctx.rules and ctx.mode != "invalid_base":
        out.append(_rule("gate_rules", "must_hold", "fail", reason=f"no {GATE_YAML} to read rules from"))
    if ctx.mode == "baseline":
        out.append(_rule("baseline_valid", "must_hold", "pass" if ctx.baseline_valid else "fail",
                         reason="; ".join(ctx.baseline_reasons) if not ctx.baseline_valid else ""))
    if ctx.new_baseline_valid is not None:
        out.append(_rule("new_baseline_valid", "must_hold", "pass" if ctx.new_baseline_valid else "fail",
                         reason="; ".join(ctx.new_baseline_reasons)))
    return out


def evaluate(ctx: Context, inputs: dict, s: Settings) -> list[dict]:
    inputs = {**inputs, "agreement": ctx.agreement}
    return (provenance_rules(ctx) + must_hold_rules(ctx, inputs, s) + regression_rules(ctx, inputs, s)
            + report_rules(ctx, inputs))


# --- CLI ----------------------------------------------------------------------------------------------------
def newest(pattern: str | None) -> Path | None:
    if not pattern:
        return None
    matches = [Path(p) for p in glob.glob(pattern) if Path(p).is_file()]
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


def load_input(pattern: str | None) -> tuple[dict | None, str | None]:
    path = newest(pattern)
    if path is None:
        return None, None
    data = _parse(path.read_bytes(), "json")
    return (data if isinstance(data, dict) else None), str(path)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def table(rules: list[dict]) -> str:
    lines = [f"{'status':<15} {'kind':<10} {'rule':<44} {'base':>9} {'pr':>9} {'tol':>8}  reason"]
    for r in rules:
        lines.append(f"{r['status']:<15} {r['kind']:<10} {r['name']:<44} {_fmt(r['base']):>9} {_fmt(r['pr']):>9} "
                     f"{_fmt(r['tolerance']):>8}  {r['reason']}")
    return "\n".join(lines)


def run_gate(*, base_ref: str, retrieval: str | None, leak: str | None, expect_paid: bool,
             eval_glob: str | None = None, agent_glob: str | None = None, skip_reason: str | None = None,
             source_dir: str | Path | None = None, repo: str | Path | None = None,
             out_dir: str | Path | None = None, corpus_fp: str | None = None) -> dict:
    from eval import fingerprint

    corpus_fp = corpus_fp or fingerprint.corpus_fingerprint(source_dir)
    ctx = load_context(base_ref, corpus_fp, repo)
    inputs, paths = {}, {}
    for name, pattern in (("retrieval", retrieval), ("leak", leak), ("eval", eval_glob), ("agent", agent_glob)):
        inputs[name], paths[name] = load_input(pattern)
    s = Settings(expect_paid=expect_paid, skip_reason=skip_reason or None,
                 agent_applicable=(_repo(repo) / LIVE_EVAL).is_file())
    rules = evaluate(ctx, inputs, s)
    result = {
        "passed": not any(r["status"] == "fail" for r in rules),
        "mode": ctx.mode,
        "bootstrap": ctx.mode == "bootstrap",
        "base_ref": base_ref,
        "base_sha": ctx.base_sha,
        "expect_paid": expect_paid,
        "skip_reason": s.skip_reason,
        "agent_applicable": s.agent_applicable,
        "gate_config_changed": ctx.gate_config_changed,
        "new_baseline_valid": ctx.new_baseline_valid,
        "new_baseline_reasons": ctx.new_baseline_reasons,
        "baseline_valid": ctx.baseline_valid,
        "baseline_reasons": ctx.baseline_reasons,
        "baseline_notes": ctx.baseline_notes,
        "corpus_fingerprint": corpus_fp,
        "inputs": paths,
        "rules": rules,
        "git_sha": (_git(repo, "rev-parse", "HEAD").stdout.decode().strip() or None),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = Path(out_dir) if out_dir else _repo(repo) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gate-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["path"] = str(path)
    return result


def _bool(raw: str) -> bool:
    value = raw.strip().lower()
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-ref", required=True)
    ap.add_argument("--retrieval", default=None, help="glob of retrieval results (newest match)")
    ap.add_argument("--leak", default=None, help="glob of leak sweep results (newest match)")
    ap.add_argument("--expect-paid", type=_bool, default=None,
                    help="true|false (default env EXPECT_PAID, else true)")
    ap.add_argument("--eval", dest="eval_glob", default=None, help="glob of eval summaries (newest match)")
    ap.add_argument("--agent", dest="agent_glob", default=None, help="glob of agent live-eval results")
    ap.add_argument("--source", default=None, help="source dir for the corpus fingerprint")
    ap.add_argument("--out-dir", default=None, help="where gate-<ts>.json goes (default runs/)")
    ap.add_argument("--repo", default=None, help="git checkout to read (default the repo root)")
    args = ap.parse_args(argv)
    expect_paid = args.expect_paid
    if expect_paid is None:
        expect_paid = os.environ.get("EXPECT_PAID", "true").strip().lower() != "false"
    result = run_gate(base_ref=args.base_ref, retrieval=args.retrieval, leak=args.leak, expect_paid=expect_paid,
                      eval_glob=args.eval_glob, agent_glob=args.agent_glob,
                      skip_reason=os.environ.get("SKIP_REASON", "").strip() or None,
                      source_dir=args.source, repo=args.repo, out_dir=args.out_dir)
    if result["bootstrap"]:
        print("bootstrap: true")
    print(f"mode: {result['mode']}  base: {result['base_ref']} ({(result['base_sha'] or '?')[:12]})  "
          f"expect_paid: {str(result['expect_paid']).lower()}  skip_reason: {result['skip_reason']}")
    if result["gate_config_changed"]:
        print(f"gate_config_changed: {', '.join(result['gate_config_changed'])}")
    if result["new_baseline_valid"] is not None:
        print(f"new_baseline_valid: {str(result['new_baseline_valid']).lower()}")
    print(table(result["rules"]))
    print(f"gate {'PASSED' if result['passed'] else 'FAILED'}: {result['path']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
