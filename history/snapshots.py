"""Bounded recovery snapshots.

When the native ``agy`` session is gone, the bridge may rebuild context from the
Hermes transcript. That must stay a *summary*: the snapshot is newest-first,
byte-bounded, and free of images and hidden reasoning. It is routing context,
never a full transcript replay.

The frame (opening tag + closing tag) is budgeted first, so a complete
``<HISTORY>…</HISTORY>`` is returned whenever it fits. The ``reason`` attribute
and the ``[truncated]`` marker are optional metadata: each is added only when it
displaces nothing, and the marker always sits on its own budgeted line.
Directive lines (``::preview{…}``, ``::openui{…}``, ``MEDIA:…``) are kept
verbatim or omitted whole, never clipped in half.
"""

from __future__ import annotations

from typing import Any

from .projection import CanonicalMessage, canonicalize_messages

Json = dict[str, Any]

DEFAULT_MAX_BYTES = 65536

#: Opening tag kept short so even a tiny budget can carry the marker.
OPEN_TAG = "<HISTORY>"
CLOSE_TAG = "</HISTORY>"
TRUNCATION_MARKER = "[truncated]"

#: Richer opening tag, used only when it displaces nothing.
RICH_HEADER = '<HISTORY reason="recover">'

#: Tool arguments are routing hints, not payloads: cap the raw JSON blob.
MAX_ARGUMENT_BYTES = 512
#: A single tool result never crowds out the rest of the context.
MAX_RESULT_BYTES = 2048

#: Lines that the bridge must reproduce exactly; a partial one is worse than none.
_DIRECTIVE_PREFIXES: tuple[str, ...] = ("::preview{", "::openui{", "MEDIA:")


def _utf8_safe(text: str) -> str:
    """Text that survives a plain ``encode("utf-8")``; lone surrogates are replaced."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "replace").decode("utf-8")
    return text


def _bytes(text: str) -> int:
    """Exact UTF-8 size of the text this module would return."""
    return len(_utf8_safe(text).encode("utf-8"))


def _decode(data: bytes) -> str:
    return data.decode("utf-8", "ignore")


def _escape_attr(value: str) -> str:
    return (
        _utf8_safe(str(value))
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _is_directive(line: str) -> bool:
    return line.lstrip().startswith(_DIRECTIVE_PREFIXES)


def _clip(text: str, limit: int) -> str:
    """Head-preserving byte clip with an explicit marker; never exceeds ``limit``."""
    if limit <= 0:
        return ""
    data = _utf8_safe(text)
    if not data:
        return ""
    if _bytes(data) <= limit:
        return data
    marker = "…" + TRUNCATION_MARKER
    marker_bytes = _bytes(marker)
    if marker_bytes >= limit:
        return _decode(data.encode("utf-8")[:limit])
    keep = limit - marker_bytes
    return _decode(data.encode("utf-8")[:keep]) + marker


def _clip_text(text: str, limit: int) -> str:
    """Byte clip that keeps the marker on a budgeted line of its own.

    The marker is never appended to a retained line, so a directive such as
    ``MEDIA:/x`` keeps its payload exactly. A non-directive line may be clipped
    mid-line to fill the budget; a directive line is kept whole or omitted.
    """
    if limit <= 0:
        return ""
    data = _utf8_safe(text)
    if not data:
        return ""
    if _bytes(data) <= limit:
        return data
    room = limit - _bytes(TRUNCATION_MARKER) - 1  # marker + its own newline
    if room <= 0:
        return _decode(data.encode("utf-8")[:limit])
    kept: list[str] = []
    used = 0
    for line in data.split("\n"):
        cost = _bytes(line) + (1 if kept else 0)
        if used + cost <= room:
            kept.append(line)
            used += cost
            continue
        if _is_directive(line):
            # A directive that does not fit is dropped whole; later lines may fit.
            continue
        tail = room - used - (1 if kept else 0)
        if tail > 0:
            partial = _decode(line.encode("utf-8")[:tail])
            if partial:
                kept.append(partial)
        break
    if not kept:
        # Nothing survives above the marker: omit rather than emit a partial line.
        return ""
    return "\n".join(kept) + "\n" + TRUNCATION_MARKER


def _block(message: CanonicalMessage) -> str:
    """One canonical message as ``<msg …>…</msg>``; empty for contentless messages."""
    attributes = [f'role="{_escape_attr(message.role)}"']
    if message.name:
        attributes.append(f'name="{_escape_attr(message.name)}"')
    if message.tool_call_id:
        attributes.append(f'id="{_escape_attr(message.tool_call_id)}"')
    lines = [f"<msg {' '.join(attributes)}>"]
    text = _utf8_safe(message.text)
    if text.strip():
        # Verbatim: trailing spaces inside a directive line are part of the payload.
        lines.append(_clip_text(text, MAX_RESULT_BYTES) if message.role == "tool" else text)
    for call in message.tool_calls:
        name = _escape_attr(str(call.get("name") or ""))
        arguments = _clip(str(call.get("arguments") or ""), MAX_ARGUMENT_BYTES)
        lines.append(f'<call name="{name}">{arguments}</call>')
    if len(lines) == 1:
        return ""
    lines.append("</msg>")
    return "\n".join(lines)


def _pack(blocks: list[str], budget: int) -> tuple[list[str], bool]:
    """Keep the newest blocks whole; clip the newest one when nothing fits."""
    if not blocks:
        return [], False
    if budget <= 0:
        return [], True
    kept: list[str] = []
    used = 0
    for index in range(len(blocks) - 1, -1, -1):
        block = blocks[index]
        cost = _bytes(block) + (1 if kept else 0)
        if used + cost <= budget:
            kept.insert(0, block)
            used += cost
            continue
        if not kept:
            trimmed = _clip_text(block, budget)
            if trimmed:
                kept.append(trimmed)
        break
    return kept, len(kept) < len(blocks)


def _body_bytes(blocks: list[str]) -> int:
    """Exact size of the joined body for ``blocks``."""
    return sum(_bytes(block) for block in blocks) + max(0, len(blocks) - 1)


def _choose_header(budget: int, body_bytes: int) -> str:
    """Rich header when it displaces nothing, otherwise the short one.

    The ``reason`` attribute is optional metadata: it is only paid for when the
    whole body already fits, so a larger budget can never lose newest content
    to a longer header.
    """
    for header in (RICH_HEADER, OPEN_TAG):
        overhead = _bytes(header) + _bytes(CLOSE_TAG) + 2  # newlines around the body
        if budget >= overhead and budget - overhead >= body_bytes:
            return header
    return OPEN_TAG


def _hard_trim(text: str, budget: int) -> str:
    """Last resort so the contract holds for every budget."""
    data = _utf8_safe(text).encode("utf-8")
    if len(data) <= budget:
        return _utf8_safe(text)
    close = CLOSE_TAG.encode("utf-8")
    if budget >= len(close) + 16:
        return _decode(data[: budget - len(close)]) + CLOSE_TAG
    return _decode(data[:budget])


def render_snapshot(messages: list[dict], *, max_bytes: int = DEFAULT_MAX_BYTES) -> str:
    """Chronological, byte-bounded snapshot; newest content always wins.

    The result starts with ``<HISTORY``, never exceeds ``max_bytes`` on disk,
    marks dropped history with ``[truncated]`` on a line of its own, and carries
    no images, hidden reasoning, or oversized JSON blobs. A budget too small for
    a frame degrades to the longest possible ``<HISTORY`` prefix; a non-positive
    budget is ``""``.
    """
    try:
        budget = int(max_bytes)
    except (TypeError, ValueError):
        budget = DEFAULT_MAX_BYTES
    if budget <= 0:
        return ""

    blocks = [block for block in (_block(message) for message in canonicalize_messages(messages)) if block]
    header, footer = _choose_header(budget, _body_bytes(blocks)), CLOSE_TAG
    frame = _bytes(header) + _bytes(footer)
    if budget < frame:
        # Not even an empty frame fits: return the longest possible tag prefix.
        return OPEN_TAG[:budget]
    body_budget = budget - frame - 2  # the newlines around the body
    if body_budget <= 0:
        return header + footer

    kept, dropped = _pack(blocks, body_budget)
    if dropped:
        kept = _with_marker(blocks, kept, body_budget)
    body = "\n".join(kept)
    snapshot = f"{header}\n{body}\n{footer}" if body else header + footer
    if _bytes(snapshot) > budget:
        snapshot = _hard_trim(snapshot, budget)
    return _utf8_safe(snapshot)


def _with_marker(blocks: list[str], kept: list[str], body_budget: int) -> list[str]:
    """Add the marker line when it fits without displacing kept content.

    The first pass always wins: the marker is optional metadata, so it is only
    added when the already-kept blocks survive alongside it. Repacking is
    accepted only while it keeps every block the first pass retained.
    """
    reserve = _bytes(TRUNCATION_MARKER) + 1  # marker + separating newline
    if not kept or body_budget < reserve:
        return kept
    candidate, _ = _pack(blocks, body_budget - reserve)
    if candidate[-len(kept):] == kept:
        return [TRUNCATION_MARKER, *candidate]
    return kept
