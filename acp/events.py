"""Typed events for raw ACP ``session/update`` frames.

The ACP agent streams one shape for many different things. This module folds
each ``update`` dict of a ``session/update`` notification into an
:class:`AcpEvent` so the provider layer never sniffs at wire keys again.

Two constraints matter more than convenience here:

* Classification is total. A malformed, unknown or future frame must come back
  as ``kind="unknown"`` carrying the raw dict; it must never raise, because the
  caller is the transport reader thread.
* This module is pure data. It imports neither the transport nor the session,
  so a native tool event is only activity to report. It cannot retire, cancel
  or recreate an ACP session by itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Json = dict[str, Any]

#: The kinds a provider layer may expect. ``unknown`` is the catch-all.
EVENT_KINDS: tuple[str, ...] = (
    "text",
    "thought",
    "native_tool",
    "usage",
    "config",
    "mode",
    "plan",
    "commands",
    "unknown",
)

#: ``sessionUpdate`` discriminator -> event kind (verified against agy 1.5.27).
#:
#: ``user_message_chunk`` and ``session_info_update`` are deliberately absent:
#: the first echoes Hermes' own prompt back and the second is a title change,
#: neither of which is model-visible output. Both arrive as ``unknown`` with the
#: raw frame kept for telemetry.
_UPDATE_KINDS: dict[str, str] = {
    "agent_message_chunk": "text",
    "agent_thought_chunk": "thought",
    "tool_call": "native_tool",
    "tool_call_update": "native_tool",
    "usage_update": "usage",
    "config_option_update": "config",
    "current_mode_update": "mode",
    "plan": "plan",
    "available_commands_update": "commands",
}

#: Native tool statuses agy reports; an unlisted status is kept verbatim.
TOOL_STATUSES: tuple[str, ...] = ("pending", "in_progress", "completed", "failed")


@dataclass(frozen=True)
class NativeTool:
    """One native ``agy`` step: a tool call, or an update to a known one."""

    tool_call_id: str
    name: str
    status: str = "pending"
    title: str = ""
    arguments: dict = field(default_factory=dict)
    output: str = ""


@dataclass(frozen=True)
class AcpEvent:
    """One classified ``session/update`` frame."""

    kind: str
    text: str = ""
    native: NativeTool | None = None
    usage: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


# ── extraction helpers ─────────────────────────────────────────


def _text_of(value: Any) -> str:
    """Plain text from an ACP content block, a list of blocks, or a scalar.

    Unknown block types (``diff``, ``terminal``, anything new) contribute no
    text; their frames stay intact in :attr:`AcpEvent.raw`.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if value.get("type") == "text":
            text = value.get("text")
            return text if isinstance(text, str) else ("" if text is None else str(text))
        for key in ("content", "text"):
            if key in value:
                nested = _text_of(value[key])
                if nested:
                    return nested
        return ""
    if isinstance(value, (list, tuple)):
        parts = [_text_of(item) for item in value]
        return "\n".join(part for part in parts if part)
    if value is None:
        return ""
    return str(value)


def _str_field(update: Json, *keys: str) -> str:
    for key in keys:
        value = update.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return ""


def _dict_field(update: Json, *keys: str) -> dict:
    """First non-empty dict under ``keys``; empty payloads do not shadow.

    agy sends ``args`` and ``rawInput`` for the same step, and an empty ``{}``
    on one key is "not filled in", not "the arguments are empty": keep looking
    so a populated ``rawInput`` survives alongside ``"args": {}``.
    """
    for key in keys:
        value = update.get(key)
        if isinstance(value, dict) and value:
            return dict(value)
    return {}


def _status(update: Json) -> str:
    """Fold agy's status spellings onto :data:`TOOL_STATUSES`; keep the rest."""
    raw = _str_field(update, "status").lower().replace("-", "_")
    return raw if raw in TOOL_STATUSES else (raw or "pending")


def _native_tool(update: Json) -> NativeTool:
    """Extract a native tool step from ``tool_call``/``tool_call_update``."""
    status = _status(update)
    output = _text_of(update.get("output"))
    if not output:
        output = _text_of(update.get("content"))
    return NativeTool(
        tool_call_id=_str_field(update, "toolCallId", "tool_call_id"),
        # No fallback to ``title``: an unnamed step must stay unnamed so the
        # native policy can fail closed on it.
        name=_str_field(update, "name", "toolName"),
        status=status,
        title=_str_field(update, "title", "label"),
        arguments=_dict_field(update, "args", "rawInput", "input"),
        output=output,
    )


def _usage(update: Json) -> dict:
    return {key: value for key, value in update.items() if key != "sessionUpdate"}


def classify_update(update: dict) -> AcpEvent:
    """Turn one raw ``update`` dict into an :class:`AcpEvent`.

    Total function: never raises, whatever the frame contains.
    """
    try:
        return _classify(update)
    except Exception:  # noqa: BLE001 - a bad frame is telemetry, not a crash
        raw = dict(update) if isinstance(update, dict) else {}
        return AcpEvent(kind="unknown", raw=raw)


def _classify(update: dict) -> AcpEvent:
    if not isinstance(update, dict):
        return AcpEvent(kind="unknown")

    discriminator = update.get("sessionUpdate")
    if not isinstance(discriminator, str):
        discriminator = ""
    kind = _UPDATE_KINDS.get(discriminator.strip().lower(), "unknown")

    if kind in ("text", "thought"):
        text = _text_of(update.get("content"))
        if not text:
            text = _text_of(update.get("text"))
        return AcpEvent(kind=kind, text=text, raw=update)

    if kind == "native_tool":
        return AcpEvent(kind=kind, native=_native_tool(update), raw=update)

    if kind == "usage":
        return AcpEvent(kind=kind, usage=_usage(update), raw=update)

    return AcpEvent(kind=kind, raw=update)
