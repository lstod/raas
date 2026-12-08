"""Model provider: one `complete()` for every model call, a real Anthropic backend and a FakeModel.

The backend is chosen per context: `with provider.using(FakeModel()):` routes every `complete()` in that
context (thread or task) to the fake, so no backend object ever travels in `complete()`'s arguments. Outside
`using`, calls go to the real Anthropic backend, which refuses to exist without `ANTHROPIC_API_KEY`, retries
transient errors itself (the SDK's own retries are off), refuses to call once `runs/costs.jsonl` totals more
than `provider.budget_usd`, and appends one ledger line per successful response. Fake calls never touch the
ledger.

Transient errors: connection errors and timeouts, HTTP 408 (the server timed the request out, which the
SDK's own retry policy also treats as transient), 429, and 5xx including 529 (overloaded).

The budget check is not held under the ledger lock across the API call (that would serialize every model
call), so concurrent calls that all pass the check before any of them appends can overshoot the budget by at
most (number of concurrent calls) x (one call's cost), e.g. 4 eval threads x one answer.
"""

from __future__ import annotations

import contextvars
import copy
import json
import os
import random
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import yaml

from app import config

LEDGER_PATH = config.ROOT / "runs" / "costs.jsonl"
PRICING_PATH = config.CONFIG_DIR / "pricing.yaml"

_ledger_lock = threading.Lock()


class RaasBudgetExceeded(RuntimeError):
    """The cost ledger total is over `provider.budget_usd`; no API call was made."""


class RaasUnpricedModel(RuntimeError):
    """The model id has no entry in config/pricing.yaml; no API call was made."""


class RaasMissingApiKey(RuntimeError):
    """ANTHROPIC_API_KEY is unset or empty, so the real backend can't be built."""


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[dict] = field(default_factory=list)   # [{"id", "name", "input"}], like tool_use blocks
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None                          # the SDK's stop_reason, e.g. end_turn, max_tokens


class Backend(Protocol):
    def complete(self, *, purpose: str, system: str, messages: list[dict], tools: list[dict] | None,
                 model: str, max_tokens: int) -> ModelResponse: ...


# --- pricing and ledger ------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_pricing() -> dict[str, dict]:
    return (yaml.safe_load(PRICING_PATH.read_text()) or {}).get("models", {})


def require_price(model: str) -> dict:
    entry = load_pricing().get(model)
    if not entry:
        raise RaasUnpricedModel(f"no price for model {model!r} in {PRICING_PATH.name}; refusing to call it")
    return entry


def price_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    entry = require_price(model)
    rates = entry
    long_ctx = entry.get("long_context")
    if long_ctx and input_tokens > long_ctx["above_input_tokens"]:
        rates = long_ctx
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


def read_ledger(path: Path | None = None) -> list[dict]:
    path = Path(path or LEDGER_PATH)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def ledger_total(path: Path | None = None) -> float:
    return sum(float(r.get("usd") or 0) for r in read_ledger(path))


def append_ledger(row: dict, path: Path | None = None) -> None:
    path = Path(path or LEDGER_PATH)
    line = json.dumps(row, separators=(",", ":")) + "\n"
    with _ledger_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


# --- real backend -----------------------------------------------------------------------------------------
def require_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise RaasMissingApiKey("ANTHROPIC_API_KEY is unset or empty; the real model backend is unavailable")
    return key


def _anthropic_client(timeout_s: float):
    """Builds the SDK client. Tests patch this to raise so nothing can reach the network."""
    import anthropic

    return anthropic.Anthropic(api_key=require_api_key(), max_retries=0, timeout=timeout_s)


def is_transient(exc: BaseException) -> bool:
    import anthropic

    if isinstance(exc, (anthropic.APIConnectionError, anthropic.RetryableError)):   # includes timeouts
        return True
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", None) or 0
        return status in (408, 429) or status >= 500    # 408 = server-side request timeout; 529 = overloaded
    return False


def backoff_s(attempt: int, base: float = 1.0, cap: float = 20.0) -> float:
    """Exponential backoff with full jitter on top: attempt 1 -> ~1-1.5 s, 2 -> ~2-3 s, 3 -> ~4-6 s."""
    delay = min(cap, base * 2 ** (attempt - 1))
    return delay + random.uniform(0, delay / 2)


def _usage(resp: Any) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    return int(getattr(usage, "input_tokens", 0) or 0), int(getattr(usage, "output_tokens", 0) or 0)


def _stop_reason(resp: Any) -> str | None:
    value = getattr(resp, "stop_reason", None)
    return str(value) if value is not None else None


def _parse(resp: Any, input_tokens: int, output_tokens: int) -> ModelResponse:
    text_parts, tool_calls = [], []
    for block in getattr(resp, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            text_parts.append(block.text)
        elif kind == "tool_use":
            tool_calls.append({"id": block.id, "name": block.name, "input": block.input})
    return ModelResponse(text="".join(text_parts), tool_calls=tool_calls,
                         input_tokens=input_tokens, output_tokens=output_tokens, stop_reason=_stop_reason(resp))


class AnthropicBackend:
    def __init__(self, client: Any = None, *, sleep: Callable[[float], None] = time.sleep,
                 ledger_path: Path | None = None, max_attempts: int | None = None,
                 timeout_s: float | None = None, budget_usd: float | None = None):
        self.timeout_s = float(timeout_s if timeout_s is not None else config.get("provider.timeout_s", 60))
        self.max_attempts = max(1, int(max_attempts if max_attempts is not None else config.get("provider.max_attempts", 4)))
        self.budget_usd = float(budget_usd if budget_usd is not None else config.get("provider.budget_usd", 15))
        self.client = client if client is not None else _anthropic_client(self.timeout_s)
        self.sleep = sleep
        self.ledger_path = ledger_path

    def complete(self, *, purpose: str, system: str, messages: list[dict], tools: list[dict] | None,
                 model: str, max_tokens: int) -> ModelResponse:
        require_price(model)
        spent = ledger_total(self.ledger_path)
        if spent > self.budget_usd:
            raise RaasBudgetExceeded(f"cost ledger total USD {spent:.4f} exceeds budget USD {self.budget_usd:.2f}")
        kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "system": system, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self.client.messages.create(**kwargs)
                break
            except Exception as exc:
                if attempt >= self.max_attempts or not is_transient(exc):
                    raise
                self.sleep(backoff_s(attempt))
        input_tokens, output_tokens = _usage(resp)
        append_ledger({                                 # billed even if parsing the content fails below
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model": model,
            "purpose": purpose,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usd": round(price_usd(model, input_tokens, output_tokens), 8),
            "stop_reason": _stop_reason(resp),
        }, self.ledger_path)
        return _parse(resp, input_tokens, output_tokens)


# --- fake backend -----------------------------------------------------------------------------------------
def _text_blocks(content: Any) -> Iterator[str]:
    """Every text in a message's content, including text nested in tool_result blocks."""
    if isinstance(content, str):
        yield content
        return
    for block in content or []:
        if isinstance(block, str):
            yield block
        elif isinstance(block, dict):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                yield block["text"]
            elif block.get("type") == "tool_result":
                yield from _text_blocks(block.get("content"))


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


FAKE_STOP_REASON = "end_turn"


class FakeModel:
    """Offline model. `echo`: replies with the system prompt and every text block of the request, so anything
    in the prompt reaches the reply. `scripted`: replies with queued responses (str, dict or ModelResponse,
    tool calls included) and raises once the queue is empty. Every request is recorded in `.requests`.
    Replies stop with `end_turn` unless a scripted dict sets `stop_reason` (a ModelResponse keeps its own)."""

    def __init__(self, mode: str = "echo", script: list | None = None):
        if mode not in ("echo", "scripted"):
            raise ValueError(f"FakeModel mode must be echo or scripted, not {mode!r}")
        self.mode = mode
        self.script = list(script or [])
        self.requests: list[dict] = []
        self._lock = threading.Lock()

    def complete(self, *, purpose: str, system: str, messages: list[dict], tools: list[dict] | None,
                 model: str, max_tokens: int) -> ModelResponse:
        request = {
            "system": system,
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
            "purpose": purpose,
            "model": model,
            "max_tokens": max_tokens,
        }
        with self._lock:
            self.requests.append(request)
            if self.mode == "scripted":
                if not self.script:
                    raise RuntimeError("FakeModel script is empty: the code made more model calls than scripted")
                item = self.script.pop(0)
        prompt = "\n\n".join([system, *(t for m in messages for t in _text_blocks(m.get("content")))])
        if self.mode == "echo":
            return ModelResponse(text=prompt, tool_calls=[], input_tokens=_rough_tokens(prompt),
                                 output_tokens=_rough_tokens(prompt), stop_reason=FAKE_STOP_REASON)
        return self._scripted(item, prompt)

    @staticmethod
    def _scripted(item: Any, prompt: str) -> ModelResponse:
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, ModelResponse):
            return copy.deepcopy(item)
        if isinstance(item, str):
            item = {"text": item}
        calls = []
        for i, call in enumerate(item.get("tool_calls") or []):
            calls.append({"id": call.get("id") or f"toolu_fake_{i}", "name": call["name"], "input": call.get("input", {})})
        text = item.get("text", "")
        return ModelResponse(text=text, tool_calls=calls,
                             input_tokens=int(item.get("input_tokens", _rough_tokens(prompt))),
                             output_tokens=int(item.get("output_tokens", _rough_tokens(text))),
                             stop_reason=item.get("stop_reason", FAKE_STOP_REASON))


# --- selection --------------------------------------------------------------------------------------------
_backend: contextvars.ContextVar[Backend | None] = contextvars.ContextVar("raas_provider_backend", default=None)
_real: AnthropicBackend | None = None
_real_lock = threading.Lock()


@contextmanager
def using(backend: Backend) -> Iterator[Backend]:
    """Route every `complete()` in this context to `backend` (a FakeModel, or an AnthropicBackend with a stub)."""
    token = _backend.set(backend)
    try:
        yield backend
    finally:
        _backend.reset(token)


def _real_backend() -> AnthropicBackend:
    global _real
    with _real_lock:
        if _real is None:
            _real = AnthropicBackend()
        return _real


def complete(purpose: str, system: str, messages: list[dict], tools: list[dict] | None = None,
             model: str | None = None, max_tokens: int | None = None) -> ModelResponse:
    model = model or config.get(f"models.{purpose}.id")
    max_tokens = max_tokens or config.get(f"models.{purpose}.max_tokens")
    if not model or not max_tokens:
        raise ValueError(f"no models.{purpose} entry in deployment.yaml and no model/max_tokens given")
    backend = _backend.get() or _real_backend()
    return backend.complete(purpose=purpose, system=system, messages=messages, tools=tools,
                            model=model, max_tokens=int(max_tokens))
