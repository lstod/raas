"""Model spend of CI runs, from each run's `costs` artifact (its `runs/costs.jsonl`).

    python -m eval.ci_costs --all | --run-ids ID [ID ...] [--repo lstod/raas] [--out docs/evidence/ci-costs.json]

`--all` lists every `ci.yml` and `baseline.yml` run with `gh run list`; `--run-ids` takes the given runs (their
workflow name from `gh run view`). Each run's `costs` artifact is downloaded with `gh run download` into a
temp dir and its ledger summed; a run without the artifact counts `usd: 0` with `artifact: missing`. `gh` is
always called with an argument list, never through a shell.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from app import config

REPO = "lstod/raas"
WORKFLOWS = ("ci.yml", "baseline.yml")
ARTIFACT = "costs"
OUT = config.ROOT / "docs" / "evidence" / "ci-costs.json"


class GhError(RuntimeError):
    """`gh` failed for a reason other than a missing artifact."""


def _gh(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True)


def list_runs(repo: str = REPO) -> list[dict]:
    runs: list[dict] = []
    for workflow in WORKFLOWS:
        proc = _gh(["run", "list", "--repo", repo, "--workflow", workflow,
                    "--json", "databaseId,workflowName", "--limit", "200"])
        if proc.returncode != 0:
            raise GhError(f"gh run list --workflow {workflow} failed: {proc.stderr.strip()}")
        for row in json.loads(proc.stdout or "[]"):
            runs.append({"run_id": str(row["databaseId"]), "workflow": row.get("workflowName") or workflow})
    return runs


def describe_runs(run_ids: list[str], repo: str = REPO) -> list[dict]:
    runs = []
    for run_id in run_ids:
        proc = _gh(["run", "view", str(run_id), "--repo", repo, "--json", "databaseId,workflowName"])
        if proc.returncode != 0:
            raise GhError(f"gh run view {run_id} failed: {proc.stderr.strip()}")
        row = json.loads(proc.stdout)
        runs.append({"run_id": str(row.get("databaseId", run_id)), "workflow": row.get("workflowName")})
    return runs


def ledger_usd(path: Path) -> float:
    total = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            total += float(row.get("usd") or 0)
    return total


def run_cost(run: dict, repo: str = REPO) -> dict:
    with tempfile.TemporaryDirectory(prefix="raas-ci-costs-") as tmp:
        proc = _gh(["run", "download", run["run_id"], "--repo", repo, "-n", ARTIFACT, "-D", tmp])
        ledgers = sorted(Path(tmp).rglob("*.jsonl"))
        if proc.returncode != 0 or not ledgers:
            return {**run, "usd": 0.0, "artifact": "missing"}
        return {**run, "usd": round(sum(ledger_usd(p) for p in ledgers), 8)}


def collect(runs: list[dict], repo: str = REPO) -> dict:
    rows = [run_cost(r, repo) for r in runs]
    return {"runs": rows, "total_usd": round(sum(r["usd"] for r in rows), 8)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.ci_costs", description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="every ci.yml and baseline.yml run")
    group.add_argument("--run-ids", nargs="+", metavar="ID", help="only these runs")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    try:
        runs = list_runs(args.repo) if args.all else describe_runs(args.run_ids, args.repo)
        result = collect(runs, args.repo)
    except (GhError, OSError) as exc:
        print(f"ci_costs: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(result["runs"]), "total_usd": result["total_usd"], "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
