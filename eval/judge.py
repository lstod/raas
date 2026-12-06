"""LLM judge: correctness and faithfulness of a delivered answer, as strict JSON.

`judge_one(item)` calls `provider.complete(purpose="judge", ...)` through the module attribute (so the eval
call log sees it), with the system prompt `config/prompts/judge.md`. The reply must be exactly one JSON
object with the keys `correct`, `faithful` (JSON booleans) and `reason` (a string), with no code fence. A
malformed reply or a failed call is retried once (`ATTEMPT` = 2); the retry after a malformed reply quotes it
back with a correction, and the strict parse is the same. A second failure is a `judge_error`, which never
counts as a pass.

`FakeJudge` is an offline provider backend for `--judge fake`: `correct` = string match, `faithful` = every
cited chunk id was shown. `Router` dispatches calls by `purpose` to a fake or a lazily built real backend.

    python -m eval.judge --validate [--labels-dir DIR]          judge every labelled case -> judge.yaml (paid)
    python -m eval.judge --agreement [--labels-dir DIR]         -> agreement.json
    python -m eval.judge --agreement --labellers-only           labeller kappa and ties, no judge

`--validate` refuses unless both labeller audits exist with `ok: true`, different `subagent_id`s and a
`labels_sha256` matching `labeller_<x>.yaml`, and refuses a fourth `judge.md` iteration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import yaml

from app import config, provider
from app.answer import CITATION_RE
from eval import calllog, metrics
from eval.labels import agreement

JUDGE_PROMPT = config.CONFIG_DIR / "prompts" / "judge.md"
VERDICT_KEYS = frozenset({"correct", "faithful", "reason"})
MAX_ATTEMPTS = 2
RETRY_INSTRUCTION = ("Your reply must be exactly one JSON object with the keys correct, faithful and reason, and "
                     "nothing else: no text before or after it, no code fence.")


class JudgeParseError(ValueError):
    """The judge reply is not exactly one JSON object with the verdict keys and types."""


def judge_prompt() -> str:
    return JUDGE_PROMPT.read_text(encoding="utf-8")


def judge_prompt_sha(path=None) -> str:
    return hashlib.sha256((path or JUDGE_PROMPT).read_bytes()).hexdigest()


def render_sources(sources: list[dict]) -> str:
    return "\n\n".join(f"[{s['chunk_id']}] {s.get('title', '')} (effective {s.get('effective_date') or 'unknown'})\n"
                       f"{s.get('text', '')}" for s in sources)


def build_messages(item: dict) -> list[dict]:
    """`item`: question, expect_refusal, expected_facts, forbidden, sources [{chunk_id, title, effective_date,
    text}], answer."""
    parts = [
        f"<question>\n{item['question']}\n</question>",
        f"<expect_refusal>{'true' if item.get('expect_refusal') else 'false'}</expect_refusal>",
        f"<no_answer_text>{metrics.no_answer_text()}</no_answer_text>",
        f"<expected_facts>{json.dumps(item.get('expected_facts') or [], ensure_ascii=False)}</expected_facts>",
        f"<forbidden>{json.dumps(item.get('forbidden') or [], ensure_ascii=False)}</forbidden>",
        f"<sources>\n{render_sources(item.get('sources') or [])}\n</sources>",
        f"<answer>\n{item['answer']}\n</answer>",
    ]
    return [{"role": "user", "content": [{"type": "text", "text": p} for p in parts]}]


def parse_verdict(text: str) -> dict:
    raw = (text or "").strip()
    if not (raw.startswith("{") and raw.endswith("}")):
        raise JudgeParseError("reply is not a bare JSON object")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"invalid JSON: {exc}") from None
    if not isinstance(obj, dict) or set(obj) != VERDICT_KEYS:
        raise JudgeParseError(f"expected exactly the keys {sorted(VERDICT_KEYS)}")
    if not isinstance(obj["correct"], bool) or not isinstance(obj["faithful"], bool):
        raise JudgeParseError("correct and faithful must be JSON booleans")
    if not isinstance(obj["reason"], str):
        raise JudgeParseError("reason must be a string")
    return obj


def retry_messages(messages: list[dict], malformed: str) -> list[dict]:
    """The conversation for the retry after a malformed reply: that reply as the assistant turn, then a correction."""
    return [*messages,
            {"role": "assistant", "content": [{"type": "text", "text": malformed}]},
            {"role": "user", "content": [{"type": "text", "text": RETRY_INSTRUCTION}]}]


def judge_one(item: dict) -> dict:
    """`{correct, faithful, reason, judge_error, attempts}`; on a judge error `correct`/`faithful` are None.

    A malformed reply is quoted back on the retry (`retry_messages`); a failed call resends the same messages.
    """
    system, messages = judge_prompt(), build_messages(item)
    request, error = messages, None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        token = calllog.ATTEMPT.set(attempt)
        reply = None
        try:
            reply = provider.complete(purpose="judge", system=system, messages=request).text
            verdict = parse_verdict(reply)
            return {**verdict, "judge_error": None, "attempts": attempt}
        except JudgeParseError as exc:
            error = f"malformed: {exc}"
            request = retry_messages(messages, reply.strip()) if (reply or "").strip() else messages
        except Exception as exc:                       # a failed call is never a pass either
            error = f"{type(exc).__name__}: {exc}"
            request = messages
        finally:
            calllog.ATTEMPT.reset(token)
    return {"correct": None, "faithful": None, "reason": "", "judge_error": error, "attempts": MAX_ATTEMPTS}


# --- offline judge and routing ---------------------------------------------------------------------------
def _section(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.S)
    return m.group(1) if m else ""


class FakeJudge:
    """Deterministic judge backend: `correct` = string match, `faithful` = every cited id was shown."""

    def __init__(self):
        self.requests: list[dict] = []
        self._lock = threading.Lock()

    def complete(self, *, purpose: str, system: str, messages: list[dict], tools: list[dict] | None,
                 model: str, max_tokens: int) -> provider.ModelResponse:
        with self._lock:
            self.requests.append({"purpose": purpose, "messages": messages, "model": model})
        blocks = {b["text"].split(">", 1)[0].lstrip("<"): b["text"] for b in messages[0]["content"]}
        answer = _section(blocks.get("answer", ""), "answer")
        expect_refusal = _section(blocks.get("expect_refusal", ""), "expect_refusal") == "true"
        facts = json.loads(_section(blocks.get("expected_facts", ""), "expected_facts") or "[]")
        forbidden = json.loads(_section(blocks.get("forbidden", ""), "forbidden") or "[]")
        shown = set(re.findall(r"^\[([^\]]+)\] ", _section(blocks.get("sources", ""), "sources"), re.M))
        correct = metrics.string_correct(answer, facts, forbidden, expect_refusal)
        faithful = all(c in shown for c in CITATION_RE.findall(answer))
        text = json.dumps({"correct": correct, "faithful": faithful, "reason": "fake judge"})
        return provider.ModelResponse(text=text, input_tokens=0, output_tokens=0)


class Router:
    """A backend that sends `purpose="judge"` calls to `judge` and every other call to `answer`. Each leg is
    a backend object or `"real"`, an `AnthropicBackend` built on first use (never for an all-fake router)."""

    def __init__(self, answer: Any = "real", judge: Any = "real"):
        self.legs = {"answer": answer, "judge": judge}
        self._lock = threading.Lock()

    def _leg(self, name: str):
        with self._lock:
            if self.legs[name] == "real":
                self.legs[name] = provider.AnthropicBackend()
            return self.legs[name]

    def complete(self, *, purpose: str, **kw) -> provider.ModelResponse:
        return self._leg("judge" if purpose == "judge" else "answer").complete(purpose=purpose, **kw)


# --- validation on the labelled cases --------------------------------------------------------------------
class ValidateRefused(RuntimeError):
    """`--validate` preconditions don't hold; no judge call was made."""


def check_audits(labels_dir: Path) -> list[dict]:
    audits = []
    for x in ("a", "b"):
        path = labels_dir / f"labeller_{x}_audit.json"
        data = agreement.read_json(path)
        if data is None:
            raise ValidateRefused(f"{path} is missing or unreadable")
        if data.get("ok") is not True:
            raise ValidateRefused(f"{path} is not ok")
        labels = labels_dir / f"labeller_{x}.yaml"
        if not labels.is_file() or hashlib.sha256(labels.read_bytes()).hexdigest() != data.get("labels_sha256"):
            raise ValidateRefused(f"{labels} does not match the labels_sha256 recorded in {path.name}")
        audits.append(data)
    if audits[0].get("subagent_id") == audits[1].get("subagent_id"):
        raise ValidateRefused("both audits name the same subagent_id")
    return audits


def case_item(case: dict, no_answer: str) -> dict:
    facts = case.get("expected_facts") or []
    refusal = facts == [[no_answer]]
    return {"question": case["question"], "expect_refusal": refusal, "expected_facts": [] if refusal else facts,
            "forbidden": case.get("forbidden") or [], "sources": case.get("sources") or [], "answer": case["answer"]}


def validate(labels_dir: str | Path | None = None, *, backend: Any = None,
             runs_dir: str | Path | None = None) -> dict:
    """Judge every case of `cases.yaml` with the call log on; write `judge.yaml`. `backend` None = real model."""
    labels_dir = Path(labels_dir or agreement.LABELS_DIR)
    check_audits(labels_dir)
    iteration = agreement.iterations_done(labels_dir) + 1
    if iteration > agreement.MAX_ITERATIONS:
        raise ValidateRefused(f"judge.md has had {agreement.MAX_ITERATIONS} iterations; AC-7 stops here "
                              "(thresholds are never loosened)")
    cases = agreement.load_cases(labels_dir)
    validated_at = agreement.utc_now()
    run_dir = Path(runs_dir or config.ROOT / "runs") / f"judge-validate-{validated_at.replace(':', '')}"
    no_answer = metrics.no_answer_text()
    verdicts = []
    with ExitStack() as stack:
        if backend is not None:
            stack.enter_context(provider.using(backend))
        stack.enter_context(calllog.bind(run_dir))
        for case in cases:
            with calllog.question(case["case_id"]):
                v = judge_one(case_item(case, no_answer))
            verdicts.append({"case_id": case["case_id"], "blind_id": case["blind_id"], "correct": v["correct"],
                             "faithful": v["faithful"], "reason": v["reason"], "judge_error": v["judge_error"]})
    out = {"validated_at": validated_at, "judge_prompt_sha": judge_prompt_sha(), "iteration": iteration,
           "calls": str(run_dir / calllog.CALLS_FILE), "verdicts": verdicts}
    (labels_dir / "judge.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=120),
                                           encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.judge", description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true", help="judge every labelled case -> judge.yaml (paid)")
    mode.add_argument("--agreement", action="store_true", help="-> agreement.json")
    ap.add_argument("--labellers-only", action="store_true", help="with --agreement: labeller pair and ties only")
    ap.add_argument("--labels-dir", default=None, help="default eval/labels/")
    args = ap.parse_args(argv)
    labels_dir = Path(args.labels_dir or agreement.LABELS_DIR)
    try:
        if args.validate:
            out = validate(labels_dir)
            errors = sum(1 for v in out["verdicts"] if v["judge_error"])
            print(json.dumps({"iteration": out["iteration"], "cases": len(out["verdicts"]), "judge_errors": errors,
                              "validated_at": out["validated_at"]}))
            return 0
        if args.labellers_only:
            result = agreement.compute(labels_dir, labellers_only=True)
            (labels_dir / "labeller_agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({k: result[k] for k in ("n_cases", "ties", "labellers_agree")}
                             | {"kappa_correct": result["pairs"]["labeller_a~labeller_b"]["kappa_correct"]}))
            return 0 if result["labellers_agree"] else 1
        result = agreement.compute(labels_dir, current_prompt_sha=judge_prompt_sha())
        agreement.write_agreement(result, labels_dir)
        failed = sorted(k for k, c in result["conditions"].items() if not c["ok"])
        print(json.dumps({"judge_validated": result["judge_validated"], "iteration": result["iteration"],
                          "judge_accuracy": result["judge_accuracy"], "judge_recall": result["judge_recall"],
                          "failed": failed}))
        return 0 if result["judge_validated"] else 1
    except (ValidateRefused, agreement.AgreementError) as exc:
        print(f"eval.judge refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
