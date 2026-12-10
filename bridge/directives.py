"""Preserve Hermes widget/media directives through bridge results.

Hermes renders a widget or attachment only from an exact line in assistant or tool
text: ``::preview{...}``, ``::openui{...}`` or ``MEDIA:/path``.  Tool results reach
the bridge as structured dicts, lists or JSON strings, so these helpers flatten
them into text without dropping, truncating or rewriting any directive line.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

#: One whole directive line: a ``::name{...}`` widget line, a ``MEDIA:`` tag or
#: Hermes' ``[[audio_as_voice]]`` modifier.  Media paths may contain spaces
#: (Hermes accepts ``MEDIA:/tmp/my report.pdf``).
DIRECTIVE_RE = re.compile(
    r"^[ \t]*(?P<directive>::[A-Za-z0-9_.-]+\{[^\n]*\}|MEDIA:[^\n]+?|\[\[audio_as_voice\]\])[ \t\r]*$",
    re.MULTILINE,
)

# A fence opener (``` or ~~~) and a valid closing fence for the same character.
# Hermes masks closed fenced code before extracting media, so a fenced example
# is not a rendered directive.
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[ \t]*$")

# Kept in this order so a result that carries both a widget directive and a media
# tag renders both without either displacing the other.
_PRESERVED_KEYS = ("ok", "errors", "path", "artifact_path", "directive", "media_tag", "url")
_DIRECTIVE_KEYS = ("directive", "media_tag")
_JSON_SCALARS = (str, int, float, bool)
_JSON_MISSING = object()


def find_directives(text: str) -> list[str]:
    """Return each directive/media line in order, trimmed and without duplicates.

    A JSON tool result (Hermes stores tool output as text) contributes its exact
    ``directive`` and ``media_tag`` values, so a directive nested in a payload is
    recovered even though no directive appears on a line of its own.  A
    multi-line ``media_tag`` (Hermes TTS prefixes the tag with
    ``[[audio_as_voice]]``) yields one entry per line, voice marker included.
    """
    found: dict[str, None] = {}
    payload = _decode_json(text)
    if payload is not _JSON_MISSING:
        for value in _payload_directives(payload):
            found.setdefault(value, None)
        return list(found)
    for line in text.splitlines():
        match = DIRECTIVE_RE.match(line)
        if match is not None:
            found.setdefault(match.group("directive").strip(), None)
            continue
        payload = _decode_json(line)
        if payload is not _JSON_MISSING:
            for value in _payload_directives(payload):
                found.setdefault(value, None)
    return list(found)


def preserve_directives(result: Any) -> str:
    """Flatten a Hermes tool result to text while keeping every directive intact.

    Strings pass through unchanged.  Dicts become a compact JSON object holding
    the directive/media fields plus any scalar keys, followed by each directive
    and media tag verbatim on its own line; other non-scalar keys are metadata
    and are omitted.  Lists join their preserved parts with newlines.
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return _compact_object(result)
    if isinstance(result, list):
        return "\n".join(preserve_directives(part) for part in result)
    return str(result)


def final_text_guard(text: str, pending: Iterable[str] | None = None) -> str:
    """Append pending directives that ``text`` lacks, once each, on their own lines.

    Existing text is returned byte-for-byte at the front: nothing is removed,
    reordered or rewritten.  The guard is idempotent because a second call sees
    every appended directive already present.
    """
    if not pending:
        return text
    if isinstance(pending, str):
        pending = [pending]
    # Presence is line-only: a directive embedded in a JSON blob must not stop
    # the guard from appending the standalone line Hermes renders from.  Lines
    # inside a closed code fence are ignored, matching Hermes' own masking, so
    # a fenced example cannot suppress the real attachment.
    present = {line.strip() for line in _unfenced_lines(text)}
    missing: list[str] = []
    for item in pending:
        for directive in _split_lines(str(item)):
            if directive in present:
                continue
            present.add(directive)
            missing.append(directive)
    if not missing:
        return text
    separator = "" if not text or text.endswith("\n") else "\n"
    return text + separator + "\n".join(missing)


def _compact_object(result: dict[Any, Any]) -> str:
    rendered: dict[str, Any] = {}
    for key in _PRESERVED_KEYS:
        if key in result:
            rendered[key] = result[key]
    for key, value in result.items():
        name = str(key)
        if name in rendered:
            continue
        if value is None or isinstance(value, _JSON_SCALARS):
            rendered[name] = value
    data = json.dumps(rendered, ensure_ascii=False, separators=(",", ":"), default=str)
    return "\n".join([data, *_directive_lines(result)])


def _directive_lines(result: dict[Any, Any]) -> list[str]:
    """Each ``directive``/``media_tag`` line verbatim, once, on its own line."""
    lines: list[str] = []
    for key in _DIRECTIVE_KEYS:
        value = result.get(key)
        if value is None:
            continue
        for line in _split_lines(value if isinstance(value, str) else str(value)):
            if line not in lines:
                lines.append(line)
    return lines


def _decode_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return _JSON_MISSING


def _payload_directives(payload: Any) -> list[str]:
    if isinstance(payload, dict):
        values: list[str] = []
        for key in _DIRECTIVE_KEYS:
            value = payload.get(key)
            if isinstance(value, str):
                values.extend(_split_lines(value))
        return values
    if isinstance(payload, list):
        values = []
        for item in payload:
            values.extend(_payload_directives(item))
        return values
    return []


def _split_lines(value: str) -> list[str]:
    """Trimmed non-empty lines of a possibly multi-line directive value."""
    return [line.strip() for line in value.splitlines() if line.strip()]


def _unfenced_lines(text: str) -> list[str]:
    """Lines of ``text`` that Hermes would scan outside a closed code fence.

    Hermes masks fenced code before extracting ``MEDIA:`` tags.  An unclosed
    fence masks nothing, matching Hermes' masking of only a matched closing
    fence.
    """
    visible: list[str] = []
    fenced: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        if fence is None:
            opening = _FENCE_OPEN_RE.match(line)
            if opening is not None:
                fence = opening.group("fence")
                continue
            visible.append(line)
            continue
        closing = _FENCE_CLOSE_RE.match(line)
        if (
            closing is not None
            and closing.group("fence")[0] == fence[0]
            and len(closing.group("fence")) >= len(fence)
        ):
            fence = None
            fenced.clear()
            continue
        fenced.append(line)
    if fence is not None:
        visible.extend(fenced)
    return visible
