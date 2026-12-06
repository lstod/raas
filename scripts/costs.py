"""Totals of the model cost ledger (runs/costs.jsonl).

    python -m scripts.costs [--ledger PATH] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app import config, provider


def summary(path: Path | None = None) -> dict:
    rows = provider.read_ledger(path)
    by_model: dict[str, dict] = {}
    by_purpose: dict[str, dict] = {}
    for row in rows:
        for table, key in ((by_model, row.get("model", "?")), (by_purpose, row.get("purpose", "?"))):
            t = table.setdefault(key, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
            t["calls"] += 1
            t["input_tokens"] += int(row.get("input_tokens") or 0)
            t["output_tokens"] += int(row.get("output_tokens") or 0)
            t["usd"] += float(row.get("usd") or 0)
    total = sum(t["usd"] for t in by_model.values())
    budget = float(config.get("provider.budget_usd", 15))
    return {
        "ledger": str(Path(path or provider.LEDGER_PATH)),
        "calls": len(rows),
        "by_model": by_model,
        "by_purpose": by_purpose,
        "total_usd": total,
        "budget_usd": budget,
        "remaining_usd": budget - total,
    }


def _table(title: str, rows: dict[str, dict]) -> list[str]:
    lines = [f"{title:<22} {'calls':>6} {'input':>11} {'output':>10} {'usd':>11}"]
    for key in sorted(rows):
        r = rows[key]
        lines.append(f"{key:<22} {r['calls']:>6} {r['input_tokens']:>11,} {r['output_tokens']:>10,} {r['usd']:>11.6f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.costs", description="Totals of runs/costs.jsonl")
    ap.add_argument("--ledger", default=None, help="ledger file (default runs/costs.jsonl)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = ap.parse_args(argv)
    s = summary(Path(args.ledger) if args.ledger else None)
    if args.json:
        print(json.dumps(s, indent=2))
        return 0
    print(f"ledger: {s['ledger']} ({s['calls']} calls)")
    print("\n".join(_table("model", s["by_model"])))
    print()
    print("\n".join(_table("purpose", s["by_purpose"])))
    print()
    print(f"total USD {s['total_usd']:.6f} of budget USD {s['budget_usd']:.2f} (remaining {s['remaining_usd']:.6f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
