"""OpenAI chat-completions shapes consumed by Hermes' streaming loop.

Hermes reads provider chunks through attribute access (``choices[0].delta.content``,
``delta.tool_calls``, ``choices[0].finish_reason`` and
``usage.prompt_tokens_details.cached_tokens``), so the bridge builds
``types.SimpleNamespace`` values instead of importing the OpenAI SDK.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

_JSON_SEPARATORS = (",", ":")


def text_delta(model: str, text: str) -> SimpleNamespace:
    """A content chunk with the assistant role and no tool calls."""
    delta = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    return _data_chunk(model, delta, None)


def tool_call_chunks(model: str, calls: list[dict]) -> list[SimpleNamespace]:
    """One chunk per tool call; the first carries the ``tool_calls`` finish reason."""
    chunks: list[SimpleNamespace] = []
    for index, call in enumerate(calls):
        delta = SimpleNamespace(
            role="assistant",
            content=None,
            tool_calls=[_tool_call(call, index=index)],
        )
        chunks.append(_data_chunk(model, delta, "tool_calls" if index == 0 else None))
    return chunks


def finish_chunk(model: str, reason: str) -> SimpleNamespace:
    """A data chunk with an empty delta that carries the finish reason."""
    delta = SimpleNamespace(role="assistant", content=None, tool_calls=None)
    return _data_chunk(model, delta, reason)


def usage_chunk(model: str, usage: dict) -> SimpleNamespace:
    """The terminal chunk (``choices=[]``) carrying token usage."""
    return SimpleNamespace(model=model, choices=[], usage=_usage_namespace(usage))


def completion_response(
    model: str,
    text: str,
    tool_calls: list[dict] | None,
    usage: dict,
    finish_reason: str,
) -> SimpleNamespace:
    """A non-streaming chat-completions response with one assistant choice."""
    calls = [_tool_call(call) for call in tool_calls or []]
    message = SimpleNamespace(
        role="assistant",
        content=text,
        tool_calls=calls or None,
        reasoning_content=None,
    )
    choice = SimpleNamespace(index=0, message=message, finish_reason=finish_reason)
    return SimpleNamespace(model=model, choices=[choice], usage=_usage_namespace(usage))


def _data_chunk(model: str, delta: SimpleNamespace, finish_reason: str | None) -> SimpleNamespace:
    choice = SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(model=model, choices=[choice], usage=None)


def _tool_call(call: dict, *, index: int | None = None) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "id": call.get("id") or "",
        "type": "function",
        "function": SimpleNamespace(
            name=call.get("name") or "",
            arguments=_arguments_json(call.get("arguments")),
        ),
    }
    if index is not None:
        fields["index"] = index
    return SimpleNamespace(**fields)


def _arguments_json(arguments: Any) -> str:
    """Serialize dict arguments to compact JSON; pass argument strings through."""
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        return "{}"
    return json.dumps(arguments, ensure_ascii=False, separators=_JSON_SEPARATORS)


def _usage_namespace(usage: dict | None) -> SimpleNamespace:
    data: dict[str, Any] = dict(usage or {})
    data.setdefault("prompt_tokens", 0)
    data.setdefault("completion_tokens", 0)
    data.setdefault("total_tokens", 0)
    details = data.get("prompt_tokens_details")
    details = dict(details) if isinstance(details, dict) else {}
    details.setdefault("cached_tokens", 0)
    data["prompt_tokens_details"] = details
    return _namespace(data)


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{str(key): _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value
