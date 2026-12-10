"""Delta-only projection of a Hermes chat request.

Hermes sends the whole OpenAI-style transcript on every request, but the
native ``agy`` session already holds that context. This module reduces the
request to a single routing decision: the newest user text, the tool result
that answers a parked bridge call, or a signal that the native session is gone
and a bounded snapshot (:mod:`history.snapshots`) is the only context to send.

Nothing here is a transcript: images and hidden reasoning are dropped, and
tool arguments are normalized to a compact JSON string so the same call always
projects to the same bytes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

Json = dict[str, Any]

#: Roles Hermes emits. Anything else (``developer``, ``function``, junk) is skipped.
KNOWN_ROLES: tuple[str, ...] = ("system", "user", "assistant", "tool")

#: The only content types whose text is model-visible. The declared type is
#: checked before any text key is read, so a typed block that is not listed
#: here (``reasoning_text``, ``input_image``, ``image_url``, ``thinking``, …)
#: can never smuggle content out through a ``text``/``content`` key. Untyped
#: blocks keep their ``text``/``content`` value, which is what Hermes emits for
#: ordinary text parts.
_TEXT_PART_TYPES: frozenset[str] = frozenset({"text", "input_text", "output_text"})

#: Keys probed, in order, when a content block carries no declared type.
_TEXT_KEYS: tuple[str, ...] = ("text", "content", "output_text")

#: ``content`` blocks nest this deep at most; deeper input is junk (cycles included).
MAX_CONTENT_DEPTH = 8

#: Field separator inside the :func:`stable_call_id` hash payload.
ID_DELIMITER = "|"


@dataclass(frozen=True)
class CanonicalMessage:
    """One projected message: text only, with normalized tool calls."""

    role: str
    text: str = ""
    tool_calls: tuple[Json, ...] = ()  # {"id", "name", "arguments"}
    tool_call_id: str = ""
    name: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.text.strip() and not self.tool_calls

    @property
    def has_user_text(self) -> bool:
        return self.role == "user" and bool(self.text.strip())


@dataclass(frozen=True)
class TurnAction:
    """What to do with this request: ``prompt_user`` | ``resolve_tool`` | ``recover``."""

    kind: str
    text: str = ""
    call_id: str = ""
    result: str = ""


# ── content extraction ─────────────────────────────────────────


def _utf8_safe(text: str) -> str:
    """Text that survives a plain ``encode("utf-8")``; lone surrogates are replaced."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")
    return text


def _safe_repr(value: Any) -> str:
    """``str(value)`` that cannot raise: huge ints, hostile ``__str__``, cycles."""
    try:
        return _utf8_safe(str(value))
    except (RecursionError, ValueError, TypeError):
        return ""


def _clean_str(value: Any) -> str:
    """Stripped text for a string field; every other type is junk, never coerced."""
    return value.strip() if isinstance(value, str) else ""


def _scalar_text(value: Any) -> str:
    """Visible text for a scalar content value; booleans and huge ints are junk."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return _safe_repr(value)
    return ""


def _part_type(block: Json) -> str:
    part_type = block.get("type")
    return part_type.strip().lower() if isinstance(part_type, str) else ""


def _block_text(block: Json, depth: int) -> str:
    """Text of one content block; the declared type is filtered before text is read."""
    part_type = _part_type(block)
    if part_type and part_type not in _TEXT_PART_TYPES:
        return ""
    for key in _TEXT_KEYS:
        if key not in block:
            continue
        value = block[key]
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return _text_of(value, depth + 1)
    return ""


def _text_of(content: Any, depth: int) -> str:
    """Recursive core of :func:`_content_text`, bounded by :data:`MAX_CONTENT_DEPTH`."""
    if depth > MAX_CONTENT_DEPTH:
        return ""
    if content is None:
        return ""
    if isinstance(content, (str, bool, int, float)):
        return _scalar_text(content)
    if isinstance(content, dict):
        return _block_text(content, depth)
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    chunks.append(part)
            elif isinstance(part, dict):
                text = _block_text(part, depth + 1)
                if text:
                    chunks.append(text)
        return "\n".join(chunks)
    return ""


def _content_text(content: Any) -> str:
    """Model-visible text of an OpenAI ``content`` value; images/reasoning drop out."""
    try:
        return _utf8_safe(_text_of(content, 0))
    except RecursionError:
        return ""


def _compact_json(value: Any) -> str:
    """Deterministic compact JSON, or the stripped original when it is not JSON."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        try:
            value = json.loads(text)
        except (ValueError, TypeError, RecursionError):
            return text
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    except (ValueError, TypeError, RecursionError):
        return _safe_repr(value)


def _normalize_arguments(value: Any) -> str:
    """Tool arguments as a compact JSON string, from a JSON string, a dict, or junk."""
    if value is None:
        return ""
    try:
        if isinstance(value, (str, dict, list)):
            return _compact_json(value)
        return _compact_json(_safe_repr(value))
    except RecursionError:
        return ""


# ── ids ────────────────────────────────────────────────────────


def _id_field(value: Any) -> str:
    """A hash payload field: strings verbatim, anything else as safe text."""
    return value if isinstance(value, str) else _safe_repr(value)


def stable_call_id(index: int, name: str, arguments: str) -> str:
    """``call_<16 hex>`` over ``index|name|arguments``; same inputs, same id.

    Inputs that cannot be encoded as UTF-8 (a lone surrogate) get ``""``: the
    replacement byte is lossy, so a surrogate and a literal ``?`` would hash to
    the same bytes and route two different calls to one id.
    """
    try:
        position = int(index)
    except (TypeError, ValueError):
        position = -1
    payload = f"{position}|{_id_field(name)}|{_id_field(arguments)}"
    try:
        raw = payload.encode("utf-8")
    except UnicodeEncodeError:
        return ""
    digest = hashlib.sha256(raw).hexdigest()
    return f"call_{digest[:16]}"


def generated_call_id(index: int, name: str, arguments: str) -> str:
    """Routing id for a call that arrived without one; ``""`` when unsafe.

    The hash format is fixed as ``index|name|arguments``, so a name containing
    :data:`ID_DELIMITER` could hash to the same bytes as a different
    ``(name, arguments)`` pair. Unencodable text has the same defect: the
    replacement byte makes distinct raw arguments collide. Both are rejected: no
    id is generated, and the call can never be routed by a guessed match.
    """
    if ID_DELIMITER in name:
        return ""
    return stable_call_id(index, name, arguments)


# ── canonicalization ──────────────────────────────────────────


def _canonical_calls(raw: Json, start: int) -> tuple[tuple[Json, ...], int]:
    raw_calls = raw.get("tool_calls")
    if not isinstance(raw_calls, list):
        return (), start
    calls: list[Json] = []
    index = start
    for entry in raw_calls:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function")
        function = function if isinstance(function, dict) else {}
        name = _clean_str(function.get("name")) or _clean_str(entry.get("name"))
        arguments = _normalize_arguments(
            function["arguments"] if "arguments" in function else entry.get("arguments")
        )
        call_id = _clean_str(entry.get("id"))
        if not call_id:
            call_id = generated_call_id(index, name, arguments)
        calls.append({"id": call_id, "name": name, "arguments": arguments})
        index += 1
    return tuple(calls), index


def canonicalize_messages(messages: list[dict]) -> list[CanonicalMessage]:
    """Project a Hermes transcript to text-only messages. Never raises."""
    if not isinstance(messages, (list, tuple)):
        return []
    projected: list[CanonicalMessage] = []
    call_index = 0
    for raw in messages:
        if not isinstance(raw, dict):
            continue
        role = _clean_str(raw.get("role")).lower()
        if role not in KNOWN_ROLES:
            continue
        try:
            text = _content_text(raw.get("content"))
            calls, call_index = _canonical_calls(raw, call_index)
        except (RecursionError, ValueError, TypeError):
            # ``tool_calls`` stays a tuple: a canonical message must be renderable.
            text, calls = "", ()
        projected.append(
            CanonicalMessage(
                role=role,
                text=text,
                tool_calls=calls,
                tool_call_id=_clean_str(raw.get("tool_call_id")),
                name=_clean_str(raw.get("name")),
            )
        )
    return projected


# ── routing ───────────────────────────────────────────────────


def latest_user_text(messages: list[dict]) -> str:
    """Text of the newest user message; ``""`` when there is none or it is not text.

    The newest user entry is the boundary used by :func:`classify_turn`, so an
    image-only user turn projects to ``""`` rather than to an older prompt.
    """
    for item in reversed(canonicalize_messages(messages)):
        if item.role == "user":
            return item.text if item.text.strip() else ""
    return ""


def _parked_ids(parked_ids: Iterable[str] | None) -> frozenset[str]:
    """Parked ids exactly as supplied: nonempty strings only, never coerced."""
    if parked_ids is None:
        return frozenset()
    if isinstance(parked_ids, str):
        return frozenset({parked_ids}) if parked_ids else frozenset()
    if isinstance(parked_ids, (bytes, bytearray)):
        return frozenset()
    try:
        return frozenset(call_id for call_id in parked_ids if isinstance(call_id, str) and call_id)
    except TypeError:
        return frozenset()


def pending_tool_result(messages: list[dict], parked_ids: Iterable[str]) -> TurnAction | None:
    """A ``resolve_tool`` action when the *final* message answers a parked call.

    The id is taken verbatim from the message and compared byte-for-byte against
    the parked ids: a result that does not name a parked call is not routed.
    """
    if not isinstance(messages, (list, tuple)) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict):
        return None
    if str(last.get("role") or "").strip().lower() != "tool":
        return None
    call_id = last.get("tool_call_id")
    if not isinstance(call_id, str) or not call_id:
        return None
    if call_id not in _parked_ids(parked_ids):
        return None
    projected = canonicalize_messages([last])
    return TurnAction(kind="resolve_tool", call_id=call_id, result=projected[0].text if projected else "")


def classify_turn(messages: list[dict], parked_ids: Iterable[str]) -> TurnAction:
    """One request, one delta-only action."""
    pending = pending_tool_result(messages, parked_ids)
    if pending is not None:
        return pending
    projected = canonicalize_messages(messages)
    newest_user = next((item for item in reversed(projected) if item.role == "user"), None)
    if newest_user is not None and not newest_user.text.strip():
        # The newest user turn carries no visible text (image-only, blank). It is
        # a boundary: an older prompt is stale, so recover rather than replay it.
        return TurnAction(kind="recover")
    for item in reversed(projected):
        if item.is_empty:
            continue
        # Only this message's own text may be sent; an earlier prompt is stale.
        if item.has_user_text:
            return TurnAction(kind="prompt_user", text=item.text)
        break
    return TurnAction(kind="recover")
