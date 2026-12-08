"""Provider wrapper: retries, cost ledger, budget and pricing refusals, FakeModel (AC-10, AC-14)."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import anthropic
import pytest

from app import config, provider
from app.provider import AnthropicBackend, FakeModel, ModelResponse
from scripts import costs

# The SDK's errors only read these attributes, so no HTTP library (an SDK-internal dependency) is imported.
REQ = SimpleNamespace(method="POST", url="https://api.anthropic.com/v1/messages")


def status_error(cls, code: int):
    return cls(f"status {code}", response=SimpleNamespace(status_code=code, request=REQ, headers={}), body=None)


def reply(text="ok", tool_uses=(), input_tokens=1000, output_tokens=200, stop_reason=None):
    blocks = [SimpleNamespace(type="text", text=text)] if text else []
    blocks += [SimpleNamespace(type="tool_use", id=i, name=n, input=a) for i, n, a in tool_uses]
    return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
                           stop_reason=stop_reason)


class StubClient:
    """Stands in for anthropic.Anthropic: `messages.create` raises or returns the queued outcomes in order."""

    def __init__(self, outcomes=None, default=None):
        self.outcomes = list(outcomes or [])
        self.default = default
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            item = self.outcomes.pop(0) if self.outcomes else self.default
        if item is None:
            raise AssertionError("stub client called more times than expected")
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "costs.jsonl"
    monkeypatch.setattr(provider, "LEDGER_PATH", path)
    return path


def backend(client, ledger, **kw) -> tuple[AnthropicBackend, list[float]]:
    sleeps: list[float] = []
    return AnthropicBackend(client, sleep=sleeps.append, ledger_path=ledger, **kw), sleeps


def ask(**kw):
    return provider.complete("answer", "system prompt", [{"role": "user", "content": "hello"}], **kw)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# --- real backend with a stub client ------------------------------------------------------------------------
def test_transient_errors_retried_then_success_writes_one_ledger_line(ledger):
    client = StubClient([
        status_error(anthropic.OverloadedError, 529),
        status_error(anthropic.RateLimitError, 429),
        anthropic.APITimeoutError(request=REQ),
        reply("The answer [FIN-00001#0]."),
    ])
    be, sleeps = backend(client, ledger)
    with provider.using(be):
        out = ask()
    assert out.text == "The answer [FIN-00001#0]."
    assert len(client.calls) == 4
    assert len(sleeps) == 3 and sleeps[0] < sleeps[2] and all(s > 0 for s in sleeps)
    rows = lines(ledger)
    assert len(rows) == 1
    assert set(rows[0]) == {"ts", "model", "purpose", "input_tokens", "output_tokens", "usd", "stop_reason"}
    assert rows[0]["model"] == "claude-haiku-5-5" and rows[0]["purpose"] == "answer"
    assert (rows[0]["input_tokens"], rows[0]["output_tokens"]) == (1000, 200)
    assert rows[0]["usd"] == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)


def test_connection_and_5xx_errors_are_transient():
    assert provider.is_transient(anthropic.APIConnectionError(request=REQ))
    assert provider.is_transient(status_error(anthropic.InternalServerError, 500))
    assert provider.is_transient(status_error(anthropic.ServiceUnavailableError, 503))
    assert provider.is_transient(status_error(anthropic.RequestTimeoutError, 408))
    assert not provider.is_transient(status_error(anthropic.BadRequestError, 400))
    assert not provider.is_transient(status_error(anthropic.AuthenticationError, 401))
    assert not provider.is_transient(ValueError("not an API error"))


def test_bad_request_not_retried_and_no_ledger_line(ledger):
    client = StubClient([status_error(anthropic.BadRequestError, 400), reply()])
    be, sleeps = backend(client, ledger)
    with provider.using(be), pytest.raises(anthropic.BadRequestError):
        ask()
    assert len(client.calls) == 1 and sleeps == []
    assert lines(ledger) == []


def test_response_that_fails_to_parse_is_still_billed(ledger):
    broken = SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="lookup", input={})],   # no id
                             usage=SimpleNamespace(input_tokens=1000, output_tokens=200))
    be, _ = backend(StubClient([broken]), ledger)
    with provider.using(be), pytest.raises(AttributeError):
        ask()
    rows = lines(ledger)
    assert len(rows) == 1 and (rows[0]["input_tokens"], rows[0]["output_tokens"]) == (1000, 200)
    assert rows[0]["usd"] == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)


def test_stop_reason_reaches_the_response_and_the_ledger_row(ledger):
    client = StubClient([reply("cut off mid-num", stop_reason="max_tokens"), reply("done", stop_reason="end_turn")])
    be, _ = backend(client, ledger)
    with provider.using(be):
        first, second = ask(), ask()
    assert (first.text, first.stop_reason) == ("cut off mid-num", "max_tokens")
    assert second.stop_reason == "end_turn"
    assert [r["stop_reason"] for r in lines(ledger)] == ["max_tokens", "end_turn"]


def test_stop_reason_is_billed_even_when_parsing_fails(ledger):
    broken = SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="lookup", input={})],   # no id
                             usage=SimpleNamespace(input_tokens=10, output_tokens=2), stop_reason="tool_use")
    be, _ = backend(StubClient([broken]), ledger)
    with provider.using(be), pytest.raises(AttributeError):
        ask()
    assert [r["stop_reason"] for r in lines(ledger)] == ["tool_use"]


def test_stop_reason_missing_from_the_sdk_response_is_none(ledger):
    be, _ = backend(StubClient([SimpleNamespace(content=[], usage=None)]), ledger)
    with provider.using(be):
        out = ask()
    assert out.stop_reason is None and lines(ledger)[0]["stop_reason"] is None


def test_gives_up_after_max_attempts(ledger):
    client = StubClient(default=status_error(anthropic.OverloadedError, 529))
    be, sleeps = backend(client, ledger, max_attempts=4)
    with provider.using(be), pytest.raises(anthropic.OverloadedError):
        ask()
    assert len(client.calls) == 4 and len(sleeps) == 3
    assert lines(ledger) == []


def test_budget_exceeded_refuses_without_touching_client(ledger):
    provider.append_ledger({"model": "claude-sonnet-5-5", "purpose": "judge", "usd": 10.0}, ledger)
    provider.append_ledger({"model": "claude-sonnet-5-5", "purpose": "judge", "usd": 5.01}, ledger)
    client = StubClient(default=reply())
    be, _ = backend(client, ledger)
    with provider.using(be), pytest.raises(provider.RaasBudgetExceeded):
        ask()
    assert client.calls == []
    assert len(lines(ledger)) == 2


def test_budget_at_exactly_the_cap_still_allows_a_call(ledger):
    provider.append_ledger({"model": "claude-sonnet-5-5", "purpose": "judge", "usd": 15.0}, ledger)
    client = StubClient(default=reply())
    be, _ = backend(client, ledger, budget_usd=15)
    with provider.using(be):
        ask()
    assert len(client.calls) == 1


def test_budget_comes_from_config():
    assert config.get("provider.budget_usd") == 15
    assert AnthropicBackend(StubClient()).budget_usd == 15.0


def test_unpriced_model_refused_before_the_call(ledger):
    client = StubClient(default=reply())
    be, _ = backend(client, ledger)
    with provider.using(be), pytest.raises(provider.RaasUnpricedModel):
        ask(model="claude-unknown-9")
    assert client.calls == [] and lines(ledger) == []


def test_pricing_has_both_models_and_long_context_rate():
    assert provider.price_usd("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert provider.price_usd("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.50)       # long prompt
    assert provider.price_usd("claude-haiku-5-5", 100_000, 10_000) == pytest.approx(0.015)   # at threshold


def test_model_and_max_tokens_default_from_config_per_purpose(ledger):
    client = StubClient(default=reply())
    be, _ = backend(client, ledger)
    with provider.using(be):
        provider.complete("answer", "s", [{"role": "user", "content": "q"}])
        provider.complete("judge", "s", [{"role": "user", "content": "q"}])
        provider.complete("agent", "s", [{"role": "user", "content": "q"}], max_tokens=50)
        provider.complete("answer", "s", [{"role": "user", "content": "q"}], model="claude-sonnet-5-5")
    got = [(c["model"], c["max_tokens"]) for c in client.calls]
    assert got == [("claude-haiku-5-5", 600), ("claude-sonnet-5-5", 400), ("claude-haiku-5-5", 50), ("claude-sonnet-5-5", 600)]
    assert "tools" not in client.calls[0]
    assert [r["purpose"] for r in lines(ledger)] == ["answer", "judge", "agent", "answer"]


def test_tool_calls_parsed_like_tool_use_blocks(ledger):
    tools = [{"name": "search_documents", "description": "d", "input_schema": {"type": "object"}}]
    client = StubClient([reply("", tool_uses=[("toolu_1", "search_documents", {"query": "budget"})]), reply("plain")])
    be, _ = backend(client, ledger)
    with provider.using(be):
        first = provider.complete("agent", "s", [{"role": "user", "content": "q"}], tools=tools)
        second = provider.complete("agent", "s", [{"role": "user", "content": "q"}], tools=tools)
    assert client.calls[0]["tools"] == tools
    assert first.tool_calls == [{"id": "toolu_1", "name": "search_documents", "input": {"query": "budget"}}]
    assert first.text == ""
    assert second.tool_calls == [] and second.text == "plain"


def test_complete_signature_is_fixed():
    import inspect

    params = list(inspect.signature(provider.complete).parameters)
    assert params == ["purpose", "system", "messages", "tools", "model", "max_tokens"]


def test_four_threads_appending_leave_every_line_parseable(ledger):
    client = StubClient(default=reply(input_tokens=10, output_tokens=5))
    be, _ = backend(client, ledger)
    pad = "x" * 4000

    def work(n: int) -> None:
        with provider.using(be):
            for _ in range(50):
                ask()
        for i in range(50):
            provider.append_ledger({"model": "claude-haiku-5-5", "purpose": f"t{n}-{i}", "usd": 0.0, "pad": pad}, ledger)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    raw = ledger.read_text().splitlines()
    assert len(raw) == 400
    rows = [json.loads(line) for line in raw]
    assert sum(1 for r in rows if r["purpose"] == "answer") == 200


# --- no key, no network -------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", [None, "", "   "])
def test_real_backend_refuses_an_empty_or_unset_key(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    with pytest.raises(provider.RaasMissingApiKey):
        provider.require_api_key()


def test_complete_outside_using_goes_to_the_real_factory(monkeypatch, ledger):
    def refuse(timeout_s):
        raise provider.RaasMissingApiKey("test: no network")

    monkeypatch.setattr(provider, "_anthropic_client", refuse)
    monkeypatch.setattr(provider, "_real", None)
    with pytest.raises(provider.RaasMissingApiKey):
        ask()
    assert provider._real is None
    assert lines(ledger) == []


# --- FakeModel ----------------------------------------------------------------------------------------------
def test_echo_returns_system_and_every_text_block_and_records_requests(ledger):
    fake = FakeModel()
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "<sources>CNRY-0123456789ab</sources>"},
                                     {"type": "text", "text": "<question>what?</question>"}]},
        {"role": "assistant", "content": "earlier reply"},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": [{"type": "text", "text": "row data"}]}]},
    ]
    with provider.using(fake):
        out = provider.complete("answer", "SYSTEM", messages)
    for piece in ("SYSTEM", "CNRY-0123456789ab", "<question>what?</question>", "earlier reply", "row data"):
        assert piece in out.text
    assert out.tool_calls == []
    assert len(fake.requests) == 1
    req = fake.requests[0]
    assert req["system"] == "SYSTEM" and req["messages"] == messages and req["tools"] is None
    messages[0]["content"][0]["text"] = "mutated later"
    assert fake.requests[0]["messages"][0]["content"][0]["text"] == "<sources>CNRY-0123456789ab</sources>"
    assert lines(ledger) == []


def test_scripted_returns_queued_responses_then_raises(ledger):
    fake = FakeModel("scripted", script=[
        {"tool_calls": [{"id": "toolu_9", "name": "run_sql", "input": {"sql": "SELECT 1"}}]},
        "final text",
        ModelResponse(text="model response", input_tokens=3, output_tokens=4),
    ])
    tools = [{"name": "run_sql", "input_schema": {"type": "object"}}]
    with provider.using(fake):
        first = provider.complete("agent", "s", [{"role": "user", "content": "q"}], tools=tools)
        second = provider.complete("agent", "s", [{"role": "user", "content": "q"}])
        third = provider.complete("agent", "s", [{"role": "user", "content": "q"}])
        with pytest.raises(RuntimeError, match="script is empty"):
            provider.complete("agent", "s", [{"role": "user", "content": "q"}])
    assert first.tool_calls == [{"id": "toolu_9", "name": "run_sql", "input": {"sql": "SELECT 1"}}]
    assert first.text == ""
    assert (second.text, second.tool_calls) == ("final text", [])
    assert (third.text, third.input_tokens, third.output_tokens) == ("model response", 3, 4)
    assert len(fake.requests) == 4 and fake.requests[0]["tools"] == tools
    assert lines(ledger) == []


def test_fake_model_stop_reason_defaults_to_end_turn_and_scripted_value_passes_through():
    scripted = FakeModel("scripted", script=[
        "plain",
        {"text": "cut", "stop_reason": "max_tokens"},
        ModelResponse(text="own", stop_reason="stop_sequence"),
    ])
    with provider.using(FakeModel("echo")):
        echoed = ask()
    with provider.using(scripted):
        plain, cut, own = ask(), ask(), ask()
    assert echoed.stop_reason == "end_turn" and plain.stop_reason == "end_turn"
    assert (cut.text, cut.stop_reason) == ("cut", "max_tokens")
    assert own.stop_reason == "stop_sequence"


def test_using_is_scoped_to_its_context_and_thread():
    fake = FakeModel()
    seen: list[object] = []
    with provider.using(fake):
        t = threading.Thread(target=lambda: seen.append(provider._backend.get()))
        t.start()
        t.join()
        assert provider._backend.get() is fake
    assert provider._backend.get() is None
    assert seen == [None]


def test_fake_model_rejects_unknown_mode():
    with pytest.raises(ValueError):
        FakeModel("chatty")


# --- scripts/costs.py ---------------------------------------------------------------------------------------
def test_costs_summary_totals_by_model_and_purpose(ledger, capsys):
    provider.append_ledger({"model": "claude-haiku-5-5", "purpose": "answer", "input_tokens": 100, "output_tokens": 10, "usd": 0.25}, ledger)
    provider.append_ledger({"model": "claude-haiku-5-5", "purpose": "agent", "input_tokens": 50, "output_tokens": 5, "usd": 0.25}, ledger)
    provider.append_ledger({"model": "claude-sonnet-5-5", "purpose": "judge", "input_tokens": 10, "output_tokens": 1, "usd": 1.0}, ledger)
    s = costs.summary()
    assert s["calls"] == 3
    assert s["total_usd"] == pytest.approx(1.5)
    assert s["remaining_usd"] == pytest.approx(13.5)
    assert s["by_model"]["claude-haiku-5-5"]["calls"] == 2
    assert s["by_model"]["claude-haiku-5-5"]["input_tokens"] == 150
    assert s["by_purpose"]["judge"]["usd"] == pytest.approx(1.0)
    assert costs.main([]) == 0
    out = capsys.readouterr().out
    assert "total USD 1.500000" in out and "claude-sonnet-5-5" in out
    assert costs.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["calls"] == 3
