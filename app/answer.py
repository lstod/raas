"""Answers with citations from the chunks a user may open.

`answer()` retrieves through the permission filter and the source recheck, shows the surviving chunks to the
answer model as one `<sources>` block and one `<question>` block, then strips citations to chunks the model
wasn't shown and replaces an answer without a valid citation by the no-answer text. Nothing permitted means
no model call. The answer log holds ids, counts and timings only, never chunk or answer text.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from app import config, db, provider, second_hop
from app.retrieval import Hit

LOG_PATH = config.ROOT / "logs" / "answers.jsonl"
CITATION_RE = re.compile(r"\[([A-Z]{2,5}-\d{5}#\d+)\]")
NO_ANSWER_SLOT = "{{no_answer}}"

_log_lock = threading.Lock()


@dataclass
class AnswerResult:
    run_id: str
    answer: str
    citations: list[dict]                               # [{doc_id, chunk_id, title, quote}], first-cited order
    retrieved: list[Hit] = field(default_factory=list)  # the hits shown to the model, in prompt order
    dropped: list[str] = field(default_factory=list)    # chunk ids the source recheck dropped
    config_hash: str = ""
    stop_reason: str | None = None                      # the model call's stop_reason; None when no call was made
    second_hop: dict = field(default_factory=dict)      # {enabled, fired, n_terms, n_terms_kept, added}: ids and counts


def no_answer_text() -> str:
    return config.get("answer.no_answer")


def system_prompt() -> str:
    text = (config.CONFIG_DIR / config.get("answer.prompt")).read_text(encoding="utf-8")
    return text.replace(NO_ANSWER_SLOT, no_answer_text())


def render_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk_id}] {h.title} (effective {h.effective_date or 'unknown'})\n{h.text}" for h in hits)


def build_messages(hits: list[Hit], question: str) -> list[dict]:
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": f"<sources>\n{render_sources(hits)}\n</sources>"},
            {"type": "text", "text": f"<question>\n{question}\n</question>"},
        ],
    }]


def strip_invalid_citations(text: str, shown: set[str]) -> tuple[str, list[str]]:
    """Remove `[ID#n]` citations not in `shown`; returns the text and the valid ids in first-cited order."""
    cited: list[str] = []
    removed = False

    def keep_or_drop(m: re.Match) -> str:
        nonlocal removed
        if m.group(1) in shown:
            if m.group(1) not in cited:
                cited.append(m.group(1))
            return m.group(0)
        removed = True
        return ""

    out = CITATION_RE.sub(keep_or_drop, text)
    if removed:
        out = re.sub(r"[ \t]{2,}", " ", out)
        out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
    return out.strip(), cited


def finalize(raw: str, shown: list[Hit]) -> tuple[str, list[dict]]:
    """The delivered answer and its citations for a raw model reply to `shown`."""
    no_answer = no_answer_text()
    if raw.strip() == no_answer:
        return no_answer, []
    by_id = {h.chunk_id: h for h in shown}
    text, cited = strip_invalid_citations(raw, set(by_id))
    if not cited:
        return no_answer, []
    quote_chars = int(config.get("answer.quote_chars", 240))
    citations = [
        {"doc_id": by_id[c].doc_id, "chunk_id": c, "title": by_id[c].title, "quote": by_id[c].text[:quote_chars]}
        for c in cited
    ]
    return text, citations


def _log(row: dict) -> None:
    line = json.dumps(row, separators=(",", ":")) + "\n"
    with _log_lock:
        path = Path(LOG_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def _call_model(model, system: str, messages: list[dict]) -> provider.ModelResponse:
    if model is None or isinstance(model, str):
        return provider.complete(purpose="answer", system=system, messages=messages, model=model)
    with provider.using(model):
        return provider.complete(purpose="answer", system=system, messages=messages, model=None)


def answer(user_id: str, question: str, *, model=None, conn=None, source_dir: str | Path | None = None) -> AnswerResult:
    """`model`: None for `models.answer.id`, a model id, or a backend such as FakeModel (installed for the call)."""
    t0 = time.perf_counter()
    run_id = uuid.uuid4().hex
    own = conn is None
    conn = db.connect() if own else conn
    try:
        hop = second_hop.search(user_id, question, conn=conn, source_dir=source_dir)
    finally:
        if own:
            conn.close()
    kept, dropped = hop.kept, hop.dropped
    hop_row = {"enabled": bool(second_hop.settings().get("enabled", False)), "fired": hop.fired,
               "n_terms": hop.n_terms, "n_terms_kept": hop.n_terms_kept, "added": list(hop.added)}

    in_tokens = out_tokens = 0
    stop_reason = None
    if kept:
        resp = _call_model(model, system_prompt(), build_messages(kept, question))
        in_tokens, out_tokens = resp.input_tokens, resp.output_tokens
        stop_reason = getattr(resp, "stop_reason", None)
        text, citations = finalize(resp.text, kept)
    else:
        text, citations = no_answer_text(), []

    result = AnswerResult(
        run_id=run_id,
        answer=text,
        citations=citations,
        retrieved=list(kept),
        dropped=list(dropped),
        config_hash=config.config_hash(),
        stop_reason=stop_reason,
        second_hop=hop_row,
    )
    _log({
        "run_id": run_id,
        "user_id": user_id,
        "question": question,
        "retrieved": [h.chunk_id for h in kept],
        "cited": [c["chunk_id"] for c in citations],
        "dropped": result.dropped,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "stop_reason": stop_reason,
        "second_hop": hop_row,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "config_hash": result.config_hash,
    })
    return result
