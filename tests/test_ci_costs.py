"""eval.ci_costs against a fake `gh` on PATH (AC-15)."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from eval import ci_costs

FAKE_GH = """#!{python}
import json, os, sys
from pathlib import Path

spec = json.loads(Path(os.environ["FAKE_GH_SPEC"]).read_text())
with open(os.environ["FAKE_GH_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
if args[:2] == ["run", "list"]:
    wf = args[args.index("--workflow") + 1]
    if wf in spec.get("fail_list", []):
        sys.stderr.write("HTTP 404\\n"); sys.exit(1)
    print(json.dumps(spec["runs"].get(wf, [])))
elif args[:2] == ["run", "view"]:
    rid = args[2]
    print(json.dumps({{"databaseId": int(rid), "workflowName": spec["names"][rid]}}))
elif args[:2] == ["run", "download"]:
    rid = args[2]
    dest = Path(args[args.index("-D") + 1])
    ledger = spec["ledgers"].get(rid)
    if ledger is None:
        sys.stderr.write("no valid artifacts found to download\\n"); sys.exit(1)
    (dest / "costs.jsonl").write_text(ledger)
else:
    sys.exit(3)
"""


@pytest.fixture
def fake_gh(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH.format(python=sys.executable))
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    spec_path, log_path = tmp_path / "spec.json", tmp_path / "gh.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_SPEC", str(spec_path))
    monkeypatch.setenv("FAKE_GH_LOG", str(log_path))

    def configure(spec: dict) -> Path:
        spec_path.write_text(json.dumps(spec))
        return log_path

    return configure


def ledger(*usd: float) -> str:
    rows = [{"ts": "t", "model": "m", "purpose": "judge", "input_tokens": 1, "output_tokens": 1, "usd": u} for u in usd]
    return "\n".join(json.dumps(r) for r in rows) + "\nnot json\n"


SPEC = {
    "runs": {
        "ci.yml": [{"databaseId": 101, "workflowName": "ci"}, {"databaseId": 102, "workflowName": "ci"}],
        "baseline.yml": [{"databaseId": 201, "workflowName": "baseline"}],
    },
    "names": {"101": "ci", "102": "ci", "201": "baseline"},
    "ledgers": {"101": ledger(0.25, 0.125), "201": ledger(1.5)},
}


def test_all_sums_every_run_and_marks_missing_artifacts(fake_gh, tmp_path):
    log = fake_gh(SPEC)
    out = tmp_path / "ci-costs.json"
    assert ci_costs.main(["--all", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["runs"] == [
        {"run_id": "101", "workflow": "ci", "usd": 0.375},
        {"run_id": "102", "workflow": "ci", "usd": 0.0, "artifact": "missing"},
        {"run_id": "201", "workflow": "baseline", "usd": 1.5},
    ]
    assert data["total_usd"] == 1.875
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert ["run", "list", "--repo", "lstod/raas", "--workflow", "ci.yml", "--json", "databaseId,workflowName",
            "--limit", "200"] in calls
    assert any(c[:3] == ["run", "list", "--repo"] and "baseline.yml" in c for c in calls)
    downloads = [c for c in calls if c[:2] == ["run", "download"]]
    assert [c[2] for c in downloads] == ["101", "102", "201"]
    assert all(c[c.index("-n") + 1] == "costs" for c in downloads)


def test_run_ids_only_downloads_those(fake_gh, tmp_path):
    log = fake_gh(SPEC)
    out = tmp_path / "ci-costs.json"
    assert ci_costs.main(["--run-ids", "201", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data == {"runs": [{"run_id": "201", "workflow": "baseline", "usd": 1.5}], "total_usd": 1.5}
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert not any(c[:2] == ["run", "list"] for c in calls)


def test_list_failure_exits_2_without_writing(fake_gh, tmp_path):
    fake_gh({**SPEC, "fail_list": ["baseline.yml"]})
    out = tmp_path / "ci-costs.json"
    assert ci_costs.main(["--all", "--out", str(out)]) == 2
    assert not out.exists()


def test_no_runs_gives_zero_total(fake_gh, tmp_path):
    fake_gh({"runs": {}, "names": {}, "ledgers": {}})
    out = tmp_path / "ci-costs.json"
    assert ci_costs.main(["--all", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == {"runs": [], "total_usd": 0}


def test_gh_is_never_called_through_a_shell():
    src = Path(ci_costs.__file__).read_text()
    assert "shell=True" not in src and "os.system" not in src
