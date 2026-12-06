"""Audit a labeller subagent's transcript for isolation (spec §4 Labelled cases, AC-6).

    python -m eval.labels.audit --transcript PATH --allowed-dir DIR --out FILE [--prompt eval/labels/labeller_prompt.md]

Takes the transcript path explicitly (it never searches for one) and parses the Cursor subagent format: one
JSON record per line, `message.content[]` blocks with `tool_use` `name`/`input`, and a final
`{"type": "turn_ended"}`. It refuses (exit 2, no output) a transcript that hasn't ended or a directory without
`labels.yaml`. It records:

- `tool_calls`: every tool call with the paths it touched (`path`, `target_directory`, `working_directory`,
  glob roots, and every absolute, `~` or `..` token of a Shell command), compared after `realpath` with
  `/private/var` and `/var` treated alike. A relative path is outside unless the call's working directory is
  inside the allowed dir.
- `disallowed_tools`: tools other than Read, Write, StrReplace and UpdateCurrentStep.
- `prompt_matches`: the first user message's `<user_query>` text, stripped, equals `labeller_prompt.md`
  with `{DIR}` replaced by the allowed dir and nothing else changed.
- `labels_sha256` of `<allowed-dir>/labels.yaml`, `transcript_sha256`, `started_at` (the first user
  message's `<timestamp>`, minute resolution, converted to UTC) and `finished_at` (when this audit read the
  finished transcript, an upper bound on the labeller's finish).
- `ok` = no outside path, no disallowed tool and `prompt_matches`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from eval.labels import LABELS_DIR

ALLOWED_TOOLS = frozenset({"Read", "Write", "StrReplace", "UpdateCurrentStep"})
PATH_KEYS = ("path", "target_directory", "working_directory", "file_path", "notebook_path", "directory")
BASE_KEYS = ("working_directory", "target_directory")
GLOB_CHARS = set("*?[{")
TIMESTAMP = re.compile(r"<timestamp>(.*?)</timestamp>", re.S)
USER_QUERY = re.compile(r"<user_query>(.*?)</user_query>", re.S)
TS_BODY = re.compile(r"^\s*(?P<when>.+?)\s*\(UTC(?:(?P<sign>[+-])(?P<h>\d{1,2})(?::?(?P<m>\d{2}))?)?\)\s*$")
TS_FORMATS = ("%A, %b %d, %Y, %I:%M %p", "%A, %B %d, %Y, %I:%M %p")
DOTDOT = re.compile(r"(^|/)\.\.(/|$)")


class AuditError(RuntimeError):
    """The transcript can't be audited (unfinished, unreadable, or no labels file); nothing is written."""


# --- paths --------------------------------------------------------------------------------------------
def canonical(path: str) -> str:
    """realpath with `~` expanded and macOS `/private/{var,tmp,etc}` folded onto `/{var,tmp,etc}`."""
    real = os.path.realpath(os.path.expanduser(path))
    parts = real.split("/", 3)
    if len(parts) > 2 and parts[1] == "private" and parts[2] in ("var", "tmp", "etc"):
        real = "/" + real.split("/", 2)[2]
    return real


def inside(path: str, allowed: str) -> bool:
    return path == allowed or path.startswith(allowed.rstrip("/") + "/")


def resolve(path: str, base: str | None) -> str | None:
    """Canonical absolute path, or None for a relative path with no usable base."""
    if path.startswith("~") or os.path.isabs(path):
        return canonical(path)
    if base is None:
        return None
    return canonical(os.path.join(base, path))


def glob_root(pattern: str) -> str:
    parts = pattern.split("/")
    literal = []
    for part in parts:
        if GLOB_CHARS & set(part):
            break
        literal.append(part)
    root = "/".join(literal)
    if pattern.startswith("/") and not root:
        return "/"
    return root or "."


def shell_tokens(command: str) -> list[str]:
    """Every absolute, `~` or `..` token of a shell command (also inside `a=b` and `a:b` pieces)."""
    try:
        words = shlex.split(command, comments=False, posix=True)
    except ValueError:
        words = command.split()
    found = []
    for word in words:
        for piece in re.split(r"[=:,;|&<>()`]", word):
            piece = piece.strip("'\"")
            if piece.startswith(("/", "~")) or DOTDOT.search(piece):
                found.append(piece)
    return found


def call_paths(name: str, inp: dict) -> list[tuple[str, str]]:
    """(kind, raw path) pairs a tool call touches."""
    out = [(key, inp[key]) for key in PATH_KEYS if isinstance(inp.get(key), str) and inp[key]]
    if isinstance(inp.get("glob_pattern"), str):
        out.append(("glob_root", glob_root(inp["glob_pattern"])))
    if name == "Shell" and isinstance(inp.get("command"), str):
        out += [("shell_token", t) for t in shell_tokens(inp["command"])]
    return out


# --- transcript ---------------------------------------------------------------------------------------
def read_records(path: Path) -> list[dict]:
    records = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise AuditError(f"{path}:{n} is not JSON") from exc
    return records


def _text(record: dict) -> str:
    content = (record.get("message") or {}).get("content")
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def first_user_text(records: list[dict]) -> str:
    return next((_text(r) for r in records if r.get("role") == "user"), "")


def parse_timestamp(text: str) -> str | None:
    """The first `<timestamp>` tag as UTC ISO-8601 (`...Z`), or None."""
    m = TIMESTAMP.search(text)
    if not m:
        return None
    body = TS_BODY.match(m.group(1))
    if not body:
        return None
    for fmt in TS_FORMATS:
        try:
            naive = datetime.strptime(body.group("when"), fmt)
            break
        except ValueError:
            continue
    else:
        return None
    sign = -1 if body.group("sign") == "-" else 1
    offset = timedelta(hours=int(body.group("h") or 0), minutes=int(body.group("m") or 0)) * sign
    return naive.replace(tzinfo=timezone(offset)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def user_query(text: str) -> str | None:
    m = USER_QUERY.search(text)
    return m.group(1).strip() if m else None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(transcript: str | Path, allowed_dir: str | Path, prompt_path: str | Path | None = None) -> dict:
    transcript = Path(transcript)
    allowed_raw = str(allowed_dir)
    allowed = canonical(allowed_raw)
    try:
        records = read_records(transcript)
    except OSError as exc:
        raise AuditError(f"cannot read {transcript}: {exc}") from exc
    if not records or records[-1].get("type") != "turn_ended":
        raise AuditError(f"{transcript} has not ended (no final turn_ended record); audit it after the labeller finishes")
    finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    labels = Path(allowed) / "labels.yaml"
    if not labels.is_file():
        raise AuditError(f"no labels.yaml in {allowed_raw}")

    tool_calls, outside_all, disallowed = [], [], []
    for record in records:
        content = (record.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            name = str(block.get("name"))
            inp = block.get("input") if isinstance(block.get("input"), dict) else {}
            base = next((resolve(inp[k], None) for k in BASE_KEYS if isinstance(inp.get(k), str) and inp[k]), None)
            base = base if base and inside(base, allowed) else None
            paths, outside = [], []
            for kind, raw in call_paths(name, inp):
                resolved = resolve(raw, None if kind in BASE_KEYS else base)
                paths.append({"kind": kind, "path": raw, "resolved": resolved})
                if resolved is None or not inside(resolved, allowed):
                    outside.append(raw)
            if name not in ALLOWED_TOOLS:
                disallowed.append(name)
            tool_calls.append({"index": len(tool_calls), "name": name, "paths": paths, "outside": outside})
            outside_all += outside

    first = first_user_text(records)
    prompt_text = Path(prompt_path or LABELS_DIR / "labeller_prompt.md").read_text(encoding="utf-8")
    query = user_query(first)
    expected = {prompt_text.replace("{DIR}", d).strip() for d in {allowed_raw, allowed}}
    prompt_matches = query is not None and query in expected
    paths_outside = sorted(set(outside_all))
    disallowed_tools = sorted(set(disallowed))
    return {
        "subagent_id": transcript.stem,
        "transcript": str(transcript),
        "transcript_sha256": sha256_file(transcript),
        "allowed_dir": allowed_raw,
        "started_at": parse_timestamp(first),
        "finished_at": finished_at,
        "tool_calls": tool_calls,
        "paths_outside_allowed": paths_outside,
        "disallowed_tools": disallowed_tools,
        "prompt_matches": prompt_matches,
        "labels_sha256": sha256_file(labels),
        "ok": not paths_outside and not disallowed_tools and prompt_matches,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.labels.audit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--transcript", required=True, help="the labeller subagent's transcript (.jsonl)")
    ap.add_argument("--allowed-dir", required=True, help="the temp dir the labeller was confined to")
    ap.add_argument("--out", required=True, help="e.g. eval/labels/labeller_a_audit.json")
    ap.add_argument("--prompt", default=None, help="default eval/labels/labeller_prompt.md")
    args = ap.parse_args(argv)
    try:
        result = audit(args.transcript, args.allowed_dir, args.prompt)
    except AuditError as exc:
        print(f"audit refused: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("subagent_id", "ok", "prompt_matches", "paths_outside_allowed",
                                             "disallowed_tools", "labels_sha256")}))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
