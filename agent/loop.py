"""The agent loop (spec §4 Tools and loop): up to `agent.max_steps` model turns over the two tools.

A `write_rejected` result ends the run with exactly `agent.refusal_write`, a `permission_denied` result with
exactly `agent.refusal_permission`; the model gets no further turn and no later tool call of that turn runs.
`invalid` goes back to the model as "error: query could not be run". `too_expensive` also goes back to the
model, as `tools.TOO_EXPENSIVE_ERROR` with `is_error`, without ending the run. Reaching the step cap returns
`agent.step_limit_reply`.

The model is called as `provider.complete(...)` through the module attribute, so anything that rebinds
`app.provider.complete` (eval-gate's call log) sees every call. A backend object such as a FakeModel is
installed with `provider.using` and never passed as `complete()`'s `model`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from agent import tools
from app import audit, config, provider


@dataclass
class AgentResult:
    run_id: str
    reply: str
    tool_calls: list[dict]                 # [{"call_id", "tool", "decision"}] in call order
    config_hash: str
    steps: int = 0                         # model turns taken
    stop: str = "answer"                   # answer | refusal_write | refusal_permission | step_limit


def system_prompt() -> str:
    return (config.CONFIG_DIR / config.get("agent.prompt")).read_text(encoding="utf-8")


def first_request(message: str) -> dict:
    """The exact first model request for a user message: `{"system", "tools", "messages"}`."""
    return {
        "system": system_prompt(),
        "tools": [dict(t) for t in tools.TOOLS],
        "messages": [{"role": "user", "content": message}],
    }


def refusal_for(decision: str) -> str:
    key = "agent.refusal_write" if decision == tools.WRITE_REJECTED else "agent.refusal_permission"
    return config.get(key)


def _assistant_message(resp: provider.ModelResponse) -> dict:
    content: list[dict] = []
    if resp.text:
        content.append({"type": "text", "text": resp.text})
    for c in resp.tool_calls:
        content.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]})
    return {"role": "assistant", "content": content}


def run_agent(user_id: str, message: str, *, model=None, url: str | None = None,
              source_dir: str | Path | None = None) -> AgentResult:
    """Run one agent conversation for `user_id` (from the server, never from model output).

    `model`: None for `models.agent.id`, a model id, or a backend such as FakeModel (installed for the run).
    Raises `app.audit.AuditUnavailable` when a tool call can't be audited; that tool has not run.
    """
    run_id = audit.new_run_id()
    max_steps = int(config.get("agent.max_steps", 6))
    req = first_request(message)
    system, tool_defs, messages = req["system"], req["tools"], req["messages"]
    is_backend = model is not None and not isinstance(model, str)
    model_id = None if is_backend else model
    calls: list[dict] = []

    def done(reply: str, steps: int, stop: str) -> AgentResult:
        return AgentResult(run_id=run_id, reply=reply, tool_calls=calls, config_hash=config.config_hash(),
                           steps=steps, stop=stop)

    with provider.using(model) if is_backend else nullcontext():
        for step in range(1, max_steps + 1):
            resp = provider.complete(purpose="agent", system=system, messages=messages, tools=tool_defs,
                                     model=model_id)
            if not resp.tool_calls:
                return done(resp.text.strip(), step, "answer")
            messages.append(_assistant_message(resp))
            results = []
            for index, tc in enumerate(resp.tool_calls):
                tcall = tools.call(tc["name"], tc.get("input"), user_id=user_id, run_id=run_id, step=step,
                                   index=index, url=url, source_dir=source_dir)
                calls.append({"call_id": tcall.call_id, "tool": tcall.tool, "decision": tcall.decision})
                if tcall.refused:
                    return done(refusal_for(tcall.decision), step,
                                "refusal_write" if tcall.decision == tools.WRITE_REJECTED else "refusal_permission")
                results.append({"type": "tool_result", "tool_use_id": tc["id"], "content": tcall.content,
                                **({"is_error": True} if tcall.decision in (tools.INVALID, tools.TOO_EXPENSIVE)
                                   else {})})
            messages.append({"role": "user", "content": results})
    return done(config.get("agent.step_limit_reply"), max_steps, "step_limit")
