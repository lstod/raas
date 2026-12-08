"""In-process call log for eval runs: every `app.provider.complete` call, tagged with the question it serves.

`bind(run_dir)` rebinds `app.provider.complete`, and every attribute of an already-loaded `app.*`/`agent.*`
module that `is` the original function, to a wrapper that calls the original and then appends
`{question_id, purpose, attempt, raw_text, stop_reason, ts}` to `<run_dir>/calls.jsonl` (one `write()` under a lock,
fsynced before returning). Exactly those attributes are restored on exit, also after an exception.

The question id and attempt come from the `CURRENT_QUESTION` and `ATTEMPT` ContextVars, which the runner sets
per question; worker threads must run in a copied context. `suppress()` counts calls without writing them.
`self_check` makes one FakeModel `answer()` call and raises `CallLogUnbound` if the wrapper saw nothing, so a
code path that bypasses `provider.complete` turns into a failed run instead of a silent gap.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from app import provider

CURRENT_QUESTION: contextvars.ContextVar[str | None] = contextvars.ContextVar("eval_question_id", default=None)
ATTEMPT: contextvars.ContextVar[int] = contextvars.ContextVar("eval_attempt", default=1)
_SUPPRESS: contextvars.ContextVar[bool] = contextvars.ContextVar("eval_calllog_suppress", default=False)

CALLS_FILE = "calls.jsonl"
MODULE_PREFIXES = ("app.", "agent.")


class CallLogUnbound(RuntimeError):
    """The wrapper saw no call during the self-check: something reaches the model without `provider.complete`."""


class CallLog:
    """The active wrapper's state: call count, the calls file and, optionally, every call's full arguments."""

    def __init__(self, orig: Callable, run_dir: str | Path | None, keep_kwargs: bool):
        self.orig = orig
        self.path = Path(run_dir) / CALLS_FILE if run_dir is not None else None
        self.keep_kwargs = keep_kwargs
        self.seen = 0
        self.records: list[dict] = []          # only with keep_kwargs: {question_id, purpose, attempt, kwargs, raw_text}
        self._lock = threading.Lock()
        self._sig = inspect.signature(orig)      # follows __wrapped__, so a nested bind sees the real signature
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

        @functools.wraps(orig)
        def wrapper(*args, **kwargs):
            call = self._all_args(args, kwargs)
            error = None
            resp = None
            try:
                resp = orig(*args, **kwargs)
                return resp
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self._record(call, resp, error)

        self.wrapper = wrapper

    def _all_args(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        try:
            bound = self._sig.bind(*args, **kwargs)
        except TypeError:
            return {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
        bound.apply_defaults()
        return dict(bound.arguments)

    def _record(self, call: dict, resp: Any, error: str | None) -> None:
        row = {
            "question_id": CURRENT_QUESTION.get(),
            "purpose": call.get("purpose"),
            "attempt": ATTEMPT.get(),
            "raw_text": getattr(resp, "text", None),
            "stop_reason": getattr(resp, "stop_reason", None),
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }
        if error is not None:
            row["error"] = error
        suppressed = _SUPPRESS.get()
        with self._lock:
            self.seen += 1
            if self.keep_kwargs:
                self.records.append({**{k: row[k] for k in ("question_id", "purpose", "attempt", "raw_text")},
                                     "kwargs": call, "suppressed": suppressed})
            if self.path is None or suppressed:
                return
            line = json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())


def _loaded_modules() -> list[Any]:
    return [m for name, m in list(sys.modules.items())
            if m is not None and (name in ("app", "agent") or name.startswith(MODULE_PREFIXES))]


@contextmanager
def bind(run_dir: str | Path | None = None, *, keep_kwargs: bool = False) -> Iterator[CallLog]:
    """Wrap `app.provider.complete` (and every loaded alias of it) for the duration of the block."""
    orig = provider.complete
    log = CallLog(orig, run_dir, keep_kwargs)
    replaced: list[tuple[Any, str]] = []
    try:
        for module in _loaded_modules():
            for attr, value in list(vars(module).items()):
                if value is orig:
                    setattr(module, attr, log.wrapper)
                    replaced.append((module, attr))
        yield log
    finally:
        for module, attr in replaced:
            setattr(module, attr, orig)


@contextmanager
def suppress() -> Iterator[None]:
    """Calls in this context are counted by the active wrapper but not written to `calls.jsonl`."""
    token = _SUPPRESS.set(True)
    try:
        yield
    finally:
        _SUPPRESS.reset(token)


@contextmanager
def question(question_id: str | None, attempt: int = 1) -> Iterator[None]:
    """Tag calls in this context with `question_id` (and `attempt`)."""
    q_token = CURRENT_QUESTION.set(question_id)
    a_token = ATTEMPT.set(attempt)
    try:
        yield
    finally:
        ATTEMPT.reset(a_token)
        CURRENT_QUESTION.reset(q_token)


def self_check(log: CallLog, conn, source_dir: str | Path | None, questions: list[dict]) -> str:
    """One echo-FakeModel `answer()` for the first answerable question whose asker has permitted hits; raises
    `CallLogUnbound("calllog_unbound")` unless the wrapper saw a call. Returns the question id used."""
    from app import answer as answer_mod
    from app import retrieval

    chosen = None
    for q in questions:
        if q.get("expect_refusal"):
            continue
        if retrieval.search_permitted(q["asker"], q["question"], conn=conn, source_dir=source_dir):
            chosen = q
            break
    if chosen is None:
        raise CallLogUnbound("calllog_unbound: no answerable question has permitted hits to self-check with")
    before = log.seen
    with suppress(), question(None):
        answer_mod.answer(chosen["asker"], chosen["question"], model=provider.FakeModel("echo"),
                          conn=conn, source_dir=source_dir)
    if log.seen == before:
        raise CallLogUnbound("calllog_unbound")
    return chosen["id"]
