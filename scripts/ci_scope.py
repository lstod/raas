"""Whether a pull request changes only files outside the CI path filter (docs, Markdown, `.tollpoint/`).

    python3 -m scripts.ci_scope --base-ref REF [--event pull_request]

Prints `docs_only=true|false` with the reason, and appends it to `$GITHUB_OUTPUT` when set. `ci.yml` runs on every pull request so
the required `gate` check always reports; a docs-only PR skips every later step and passes. Pushes to `main`
keep the workflow-level filter, so they are never docs-only here. Standard library only: it runs before
`uv sync`. Any doubt (a git error, an empty diff, an unknown event) means `false`, i.e. the full run.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

# Same order and meaning as `on.push.paths` in .github/workflows/ci.yml: the last matching pattern wins.
PATTERNS = ("**", "!**/*.md", "!docs/**", "!.tollpoint/**", "config/**", "eval/**")


def _regex(glob: str) -> re.Pattern:
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


_RULES = [(not p.startswith("!"), _regex(p.lstrip("!"))) for p in PATTERNS]


def triggers_ci(path: str) -> bool:
    """Whether a change to `path` alone would trigger the filtered workflow."""
    included = False
    for positive, rx in _RULES:
        if rx.match(path):
            included = positive
    return included


def docs_only(changed: list[str]) -> bool:
    return bool(changed) and not any(triggers_ci(p) for p in changed)


def changed_files(base_ref: str) -> list[str]:
    proc = subprocess.run(["git", "diff", "--name-only", base_ref, "HEAD"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git diff {base_ref} HEAD failed")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def decide(base_ref: str, event: str) -> tuple[bool, str]:
    if event != "pull_request":
        return False, f"event {event or '-'}: full run"
    try:
        changed = changed_files(base_ref)
    except (OSError, RuntimeError) as exc:
        return False, f"git diff failed ({exc}): full run"
    if docs_only(changed):
        return True, f"{len(changed)} file(s), none outside docs: CI steps skipped"
    hits = [p for p in changed if triggers_ci(p)]
    return False, f"{len(hits)} of {len(changed)} file(s) need CI, e.g. {hits[0] if hits else '-'}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m scripts.ci_scope", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-ref", required=True)
    ap.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    args = ap.parse_args(argv)
    only, reason = decide(args.base_ref, args.event)
    line = f"docs_only={'true' if only else 'false'}"
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    print(f"{line}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
