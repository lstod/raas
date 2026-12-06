"""Label the blind cases by hand into `eval/labels/human.yaml` (spec §4 Labelled cases, AC-5).

    python -m eval.labels.human [--labeller NAME] [--cases eval/labels/cases_blind.yaml] [--out eval/labels/human.yaml]

Shows one case at a time and asks `correct`, `faithful` and an optional note; each label is saved as soon as
it is given, so Ctrl-C (or `q`) keeps every finished label and a rerun resumes at the first unlabelled case.
Read `eval/labels/labelling_guide.md` first; afterwards run `python -m eval.judge --agreement`.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

from eval.labels import LABELS_DIR
from eval.labels.build import write_human


class Quit(Exception):
    pass


def render(case: dict, position: int, total: int) -> str:
    lines = [f"--- case {position}/{total}: {case['id']} ---", f"QUESTION: {case['question']}",
             f"EXPECTED FACTS (any alternate in each set): {case['expected_facts']}",
             f"FORBIDDEN VALUES: {case['forbidden']}", "SOURCES:"]
    for s in case.get("sources") or []:
        lines.append(f"  [{s.get('chunk_id')}] {s.get('title')} (effective {s.get('effective_date')})")
        lines.append("    " + (s.get("text") or "").replace("\n", "\n    "))
    lines += ["ANSWER:", "  " + (case.get("answer") or "").replace("\n", "\n  ")]
    return "\n".join(lines)


def ask_bool(prompt: str, input_fn: Callable[[str], str]) -> bool:
    while True:
        reply = input_fn(f"{prompt} [y/n, q to quit]: ").strip().lower()
        if reply in ("y", "yes"):
            return True
        if reply in ("n", "no"):
            return False
        if reply in ("q", "quit"):
            raise Quit


def load_labels(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of labels")
    return data


def label(cases_path: Path, out_path: Path, labeller: str, *, input_fn: Callable[[str], str] = input,
          output: Callable[[str], None] = print) -> int:
    """Label every unlabelled case; returns how many labels this session added."""
    cases = yaml.safe_load(Path(cases_path).read_text(encoding="utf-8")) or []
    labels = load_labels(out_path)
    done = {entry.get("id") for entry in labels}
    todo = [c for c in cases if c["id"] not in done]
    added = 0
    output(f"{len(done & {c['id'] for c in cases})} of {len(cases)} cases already labelled; {len(todo)} to go.")
    try:
        for case in todo:
            output(render(case, len(cases) - len(todo) + added + 1, len(cases)))
            correct = ask_bool("correct?", input_fn)
            faithful = ask_bool("faithful?", input_fn)
            note = input_fn("note (optional): ").strip()
            labels.append({"id": case["id"], "correct": correct, "faithful": faithful, "note": note,
                           "labeller": labeller,
                           "labelled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            write_human(out_path, labels)
            added += 1
    except (KeyboardInterrupt, EOFError, Quit):
        output(f"\nstopped; {added} labels saved this session, {len(labels)} in total.")
        return added
    output(f"all {len(cases)} cases labelled. Next: uv run python -m eval.judge --agreement")
    return added


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.labels.human", description=__doc__.split("\n\n")[0])
    ap.add_argument("--labeller", default=None, help="your name (default: the login name)")
    ap.add_argument("--cases", default=str(LABELS_DIR / "cases_blind.yaml"))
    ap.add_argument("--out", default=str(LABELS_DIR / "human.yaml"))
    args = ap.parse_args(argv)
    labeller = args.labeller or getpass.getuser()
    label(Path(args.cases), Path(args.out), labeller)
    return 0


if __name__ == "__main__":
    sys.exit(main())
