"""scripts.ci_scope: which pull requests skip the CI steps as docs-only, in temp git repos."""

from __future__ import annotations

import pytest

from scripts import ci_scope
from tests import eval_support

BASE = {"README.md": "# r\n", "app/answer.py": "x = 1\n", "config/prompts/answer.md": "Answer.\n"}


@pytest.mark.parametrize("path, expected", [
    ("README.md", False),
    ("docs/design.md", False),
    ("docs/evidence/ci-costs.json", False),
    ("agent/notes.md", False),
    (".tollpoint/eval-gate/spec.md", False),
    ("config/prompts/answer.md", True),
    ("config/deployment.yaml", True),
    ("eval/labels/notes.md", True),
    ("eval/baseline.json", True),
    ("app/answer.py", True),
    (".github/workflows/ci.yml", True),
    ("pyproject.toml", True),
])
def test_triggers_ci(path, expected):
    assert ci_scope.triggers_ci(path) is expected


def test_docs_only_needs_every_file_outside_the_filter():
    assert ci_scope.docs_only(["README.md", "docs/design.md"])
    assert not ci_scope.docs_only(["README.md", "app/answer.py"])
    assert not ci_scope.docs_only([])


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = eval_support.git_repo(tmp_path, BASE)
    monkeypatch.chdir(r.path)
    return r


@pytest.mark.parametrize("files, expected", [
    ({"README.md": "# new\n", "docs/design.md": "d\n"}, True),
    ({"config/prompts/answer.md": "Answer boldly.\n"}, False),
    ({"README.md": "# new\n", "app/answer.py": "x = 2\n"}, False),
    ({"eval/labels/judge.yaml": "v: 1\n"}, False),
])
def test_decide_on_a_pull_request(repo, files, expected):
    repo.commit("pr", files)
    only, reason = ci_scope.decide("HEAD^1", "pull_request")
    assert only is expected, reason


def test_push_and_git_errors_mean_full_run(repo):
    repo.commit("docs", {"README.md": "# new\n"})
    assert ci_scope.decide("HEAD^1", "push")[0] is False
    only, reason = ci_scope.decide("no-such-ref", "pull_request")
    assert only is False and "git diff failed" in reason


def test_main_appends_to_github_output(repo, tmp_path, monkeypatch, capsys):
    repo.commit("docs", {"docs/design.md": "d\n"})
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    assert ci_scope.main(["--base-ref", "HEAD^1", "--event", "pull_request"]) == 0
    assert out.read_text() == "docs_only=true\n"
    assert capsys.readouterr().out.startswith("docs_only=true: ")
