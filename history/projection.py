"""Delta-only projection of a Hermes chat request.

Hermes sends the whole OpenAI-style transcript on every request, but the
native ``agy`` session already holds that context. This module reduces the
request to a single routing decision: the newest user turn (its text plus any
image blocks it carries, see :func:`latest_user_turn`), the tool result (or the
whole host ``tool_call`` batch of results) that answers a parked bridge call, or
a signal that the native session is gone and a bounded snapshot
(:mod:`history.snapshots`) is the only context to send.

Nothing here is a transcript: image bytes are never projected as text (a
canonical message only counts the image parts, and the newest user message is
the sole place they are read), hidden reasoning is dropped, and tool arguments
are normalized to a compact JSON string so the same call always projects to the
same bytes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import unquote, urlsplit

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

#: Largest image accepted in one prompt, decoded. Matches Hermes' own data-URL cap.
MAX_IMAGE_BYTES = 20 * 1024 * 1024

#: Bracketed head Hermes puts on every shipped compaction handoff. The marker
#: alone is not enough: a user may quote it while discussing compaction.
COMPACTION_MARKER = "[CONTEXT COMPACTION — REFERENCE ONLY]"

#: The fixed sentence every shipped handoff carries after the marker. A real
#: user prompt only counts as a summary when its text *opens* with this whole
#: opening, not merely with the marker or a mention of it.
COMPACTION_SUMMARY_OPENING = (
    COMPACTION_MARKER + " Earlier turns were compacted into the summary below."
)

#: Header Hermes puts in front of the kept tail when it merges the handoff into
#: that first kept row instead of shipping a separate summary row.
MERGED_PRIOR_CONTEXT_HEADER = "[PRIOR CONTEXT — for reference only; not a new message]"

#: The delimiter that separates the kept tail from the merged summary below it.
MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"

#: Header that opens the single result a parked host ``tool_call`` batch is
#: answered with. Hermes runs one host ``tool_call`` as several inner calls and
#: records one ``tool`` row per result, so the parked outer call receives more
#: than one text in one request.
BATCH_RESULT_HEADER = "[hermes tool_call batch: {count} results]"

#: Content part types that declare an image.
IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})

#: Characters allowed in a MIME subtype after its first alphanumeric
#: (RFC 6838), so a declared type that is not a type is rejected outright.
_SUBTYPE_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyz0123456789!#$&^_.+-")

#: Leading bytes that identify a readable image. The file suffix is never
#: trusted, and the leading bytes alone are not enough either: a file that is
#: nothing but a signature is a header with no picture. :data:`IMAGE_FORMATS`
#: pairs each signature with the structural check that proves the picture is
#: there.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: GIF: a 6-byte signature, a 7-byte logical screen descriptor, image blocks,
#: a 0x3B trailer. The block labels are byte values, read one at a time.
_GIF_SIGNATURES: tuple[bytes, ...] = (b"GIF87a", b"GIF89a")
_GIF_EXTENSION = 0x21
_GIF_IMAGE_SEPARATOR = 0x2C
_GIF_TRAILER = 0x3B

#: JPEG: markers that carry no length field, plus the Start-Of-Frame family.
_JPEG_SOF: frozenset[int] = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
_JPEG_STANDALONE: frozenset[int] = frozenset({0x01, 0xD8, 0xD9}) | frozenset(range(0xD0, 0xDA))

#: WebP: the chunks that carry picture data. ``VP8X`` is only the extended-format
#: canvas header, ``ALPH`` only an alpha plane, ``ANIM`` only a loop count.
_WEBP_PICTURE_CHUNKS: tuple[bytes, ...] = (b"VP8 ", b"VP8L")

#: An animated WebP frame: its own picture chunk sits past these header bytes.
_WEBP_FRAME_CHUNK = b"ANMF"
_WEBP_FRAME_HEADER_BYTES = 8

#: BMP: the known DIB header sizes and the bit depths a bitmap can carry.
_BMP_HEADERS: frozenset[int] = frozenset({12, 40, 56, 64, 108, 124})
_BMP_DEPTHS: frozenset[int] = frozenset({1, 4, 8, 16, 24, 32})


@dataclass(frozen=True)
class CanonicalMessage:
    """One projected message: text only, with normalized tool calls.

    ``images`` counts the image parts so a picture-only turn is not mistaken for
    an empty one; the bytes themselves never enter the projection.
    """

    role: str
    text: str = ""
    tool_calls: tuple[Json, ...] = ()  # {"id", "name", "arguments"}
    tool_call_id: str = ""
    name: str = ""
    images: int = 0

    @property
    def is_empty(self) -> bool:
        """Nothing to route on: no text, no calls, and no user picture.

        The image count is a routing signal for a user message only. A picture in
        a tool result is not supported by this bridge
        (``supports_vision_tool_messages`` is False) and is never forwarded, so it
        must not turn an empty tool tail into a message that ends the scan.
        """
        return not self.text.strip() and not self.tool_calls and not (self.images and self.role == "user")

    @property
    def has_user_text(self) -> bool:
        return self.role == "user" and bool(self.text.strip())


@dataclass(frozen=True)
class UserTurn:
    """The newest user message as ACP prompt content.

    ``images`` are ready-to-send ACP image blocks: base64 data plus MIME type.
    Remote URLs are skipped; local files and data URLs are read.
    """

    text: str = ""
    images: tuple[Json, ...] = ()

    @property
    def has_content(self) -> bool:
        return bool(self.text.strip()) or bool(self.images)


@dataclass(frozen=True)
class TurnAction:
    """What to do with this request: ``prompt_user`` | ``resolve_tool`` | ``recover``."""

    kind: str
    text: str = ""
    call_id: str = ""
    result: str = ""


@dataclass(frozen=True)
class CompactionSummary:
    """A Hermes compaction handoff: its position and content identity.

    The fingerprint lets one conversation rotate for a handoff once and then
    stay in the fresh native session while the same summary remains in the
    transcript.
    """

    index: int
    fingerprint: str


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
                images=_count_image_parts(raw.get("content")),
            )
        )
    return projected


# ── images ────────────────────────────────────────────────────


def _image_block(raw: bytes, mime: str) -> Json:
    """The one ACP shape every accepted image form collapses to."""
    return {"type": "image", "data": base64.b64encode(raw).decode("ascii"), "mimeType": mime}


def _image_mime(value: Any) -> str:
    """A declared ``image/<subtype>`` MIME type, lowercased; ``""`` when it is not one.

    A bare ``image/`` names no format, so it is not an image type: agy would
    have to guess one from bytes that may be nothing. The subtype grammar is
    RFC 6838: alphanumerics plus ``!#$&^_.+-``, starting with an alphanumeric.

    The type is validated before any case folding, and it is never trimmed: a
    declared type with whitespace around it is not the type it reads like, the
    same way a base64 payload with whitespace in it is not the payload its
    sender committed to. ``data: image/png;base64,`` declares a leading space.
    """
    if not isinstance(value, str):
        return ""
    normalized = value.lower()
    if not normalized.startswith("image/"):
        return ""
    subtype = normalized[len("image/"):]
    if not subtype or not (subtype[0].isascii() and subtype[0].isalnum()):
        return ""
    if not _SUBTYPE_CHARS.issuperset(subtype):
        return ""
    return normalized


def _inline_image(data: Any, mime: Any) -> Json | None:
    """An ACP image block from a base64 payload and a declared MIME type.

    The 20 MiB cap is measured on the decoded bytes, so a valid image is never
    dropped for the ~4/3 inflation of its own encoding. Malformed, empty and
    over-limit payloads are skipped, never raised.

    The payload is decoded verbatim: whitespace is not part of the base64
    alphabet Hermes sends, and a payload that needs stripping is a payload whose
    exact bytes the sender did not commit to.
    """
    if not isinstance(data, str) or not data:
        return None
    normalized = _image_mime(mime)
    if not normalized:
        return None
    try:
        # ``binascii.Error`` subclasses ValueError; strict mode rejects padding
        # tricks and embedded text, so a non-image string never reaches agy.
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        return None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        return None
    return _image_block(raw, normalized)


def _data_url_image(value: Any) -> Json | None:
    """An ACP image block from a data URL, or None when it is not a usable image.

    The URL is taken verbatim, comma to the end, for the same reason an inline
    payload is: whitespace inside the base64 alphabet is not data Hermes sent, so
    a payload that only decodes after trimming is a payload whose bytes the
    sender did not commit to.
    """
    if not isinstance(value, str) or not value.lower().startswith("data:"):
        return None
    header, separator, data = value.partition(",")
    if not separator:
        return None
    # The encoding marker is the exact terminal ``;base64`` parameter, matched
    # case-insensitively and untrimmed: ``; base64`` is an unknown parameter that
    # happens to read like the marker, and ``;base64foo`` is an unknown parameter
    # outright. Neither declares base64 data.
    if header.lower().rpartition(";")[2] != "base64":
        return None
    return _inline_image(data, header[5:].partition(";")[0])


def _file_reference(ref: str) -> str:
    """The local path a file reference names; ``""`` when it names no local file.

    ``Path.as_uri()`` escapes a space to ``%20``, so a ``file://`` URL has to be
    URL-decoded before it is opened. ``Path.from_uri`` is the natural tool for
    this, but it needs Python 3.14 and the bridge runs on the 3.11 hermes venv.

    ``urlsplit`` raises ``ValueError`` on a malformed bracketed authority, and a
    reference Hermes sent is not trusted to parse: ``""`` is the answer to that.
    """
    if not ref.lower().startswith("file:"):
        return ref
    try:
        parts = urlsplit(ref)
    except ValueError:
        return ""
    if parts.scheme.lower() != "file":
        return ""
    # ``file://server/share.png`` names another machine's disk, not this one.
    if parts.netloc not in ("", "localhost"):
        return ""
    if parts.query or parts.fragment:
        return ""
    return unquote(parts.path)


def _png_mime(raw: bytes) -> str:
    """``image/png`` when the chunk chain is intact: IHDR, a nonempty IDAT, IEND last."""
    if not raw.startswith(_PNG_SIGNATURE) or len(raw) < len(_PNG_SIGNATURE) + 25:
        return ""
    index = len(_PNG_SIGNATURE)
    pixels = False
    while index + 8 <= len(raw):
        length = int.from_bytes(raw[index:index + 4], "big")
        kind = raw[index + 4:index + 8]
        end = index + 12 + length
        if end > len(raw) or not kind.isalpha():
            return ""
        if index == len(_PNG_SIGNATURE):
            if kind != b"IHDR" or length != 13:
                return ""
            width = int.from_bytes(raw[index + 8:index + 12], "big")
            height = int.from_bytes(raw[index + 12:index + 16], "big")
            if width == 0 or height == 0:
                return ""
        if kind == b"IDAT" and length > 0:
            # A zero-length IDAT is a chunk header and a CRC: it carries no
            # scanline, so it cannot be the pixels the container is short of.
            pixels = True
        index = end
        if kind == b"IEND":
            # IHDR straight to IEND is a header and a trailer: the pixels of a
            # PNG live in its IDAT chunks, and a file with none is not a picture.
            return "image/png" if pixels else ""
    return ""


def _jpeg_mime(raw: bytes) -> str:
    """``image/jpeg`` when a frame, a scan and an end-of-image marker are present."""
    if not raw.startswith(b"\xff\xd8\xff") or not raw.endswith(b"\xff\xd9"):
        return ""
    frame = False
    scan = False
    index = 2
    while index + 1 < len(raw):
        if raw[index] != 0xFF:
            break
        marker = raw[index + 1]
        index += 2
        if marker == 0xFF:  # a fill byte before a marker
            index -= 1
            continue
        if marker in _JPEG_STANDALONE:
            continue
        if marker in _JPEG_SOF:
            frame = True
        elif marker == 0xDA:
            scan = True
            break  # entropy-coded data follows: the marker walk ends here
        if index + 2 > len(raw):
            return ""
        size = int.from_bytes(raw[index:index + 2], "big")
        if size < 2:
            return ""
        index += size
    return "image/jpeg" if frame and scan else ""


def _gif_block_end(raw: bytes, index: int) -> int:
    """End of a GIF sub-block list: one past its zero-length terminator, else ``-1``.

    A list that runs off the end of the file never reached its terminator, so the
    block it describes is truncated, not a picture.
    """
    while index < len(raw):
        size = raw[index]
        if size == 0:
            return index + 1
        index += 1 + size
    return -1


def _gif_mime(raw: bytes) -> str:
    """``image/gif`` when a screen descriptor, a painted image block and a trailer fit.

    A GIF with only its logical screen descriptor and its trailer declares a
    canvas and no picture: the image separator (``0x2C``) is where the pixel data
    starts, so the block walk has to find one whose sub-block list carries at
    least one byte of data and stays inside the file.
    """
    if raw[:6] not in _GIF_SIGNATURES or len(raw) < 13:
        return ""
    width = int.from_bytes(raw[6:8], "little")
    height = int.from_bytes(raw[8:10], "little")
    flags = raw[10]
    table = 3 * (1 << ((flags & 0x07) + 1)) if flags & 0x80 else 0
    if width == 0 or height == 0 or len(raw) < 13 + table:
        return ""
    index = 13 + table
    picture = False
    while index < len(raw):
        block = raw[index]
        index += 1
        if block == _GIF_TRAILER:
            return "image/gif" if picture else ""
        if block == _GIF_EXTENSION:
            end = _gif_block_end(raw, index + 1)  # +1: the block label, then its sub-blocks
        elif block == _GIF_IMAGE_SEPARATOR:
            if index + 9 > len(raw):
                return ""
            descriptor = raw[index + 8]
            index += 9
            if descriptor & 0x80:  # local color table, same size formula as the global one
                index += 3 * (1 << ((descriptor & 0x07) + 1))
            # One code-size byte, then the pixel data as sub-blocks. The list has
            # to open with a nonempty sub-block: data that is only the 0
            # terminator is a frame with nothing painted on it. A block whose data
            # runs off the end is rejected below, so this flag only ever marks an
            # image block that is whole.
            if index + 1 >= len(raw) or raw[index + 1] == 0:
                return ""
            end = _gif_block_end(raw, index + 1)
            picture = True
        else:
            return ""
        if end < 0:
            return ""
        index = end
    return ""


def _webp_frame_has_pixels(raw: bytes, body: int, end: int) -> bool:
    """Does an ``ANMF`` payload open with a picture chunk that has a body?

    An animated frame carries eight bytes of flags and duration, then its own
    chunk list, whose first entry is the frame's picture. A frame with nothing
    behind its header is a placeholder, not a picture.
    """
    inner = body + _WEBP_FRAME_HEADER_BYTES
    if raw[inner:inner + 4] not in _WEBP_PICTURE_CHUNKS:
        return False
    length = int.from_bytes(raw[inner + 4:inner + 8], "little")
    return length > 0 and inner + 8 + length <= end


def _webp_mime(raw: bytes) -> str:
    """``image/webp`` when the RIFF length adds up and a picture chunk carries bytes.

    Every chunk has to fit inside the declared file. The walk then needs a
    ``VP8 `` or ``VP8L`` body, at the top level or inside an animated frame:
    ``VP8X`` declares a canvas, ``ALPH`` an alpha plane and ``ANIM`` a loop count,
    and none of the three is a picture.
    """
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP" or len(raw) < 20:
        return ""
    if int.from_bytes(raw[4:8], "little") + 8 != len(raw):
        return ""
    index = 12
    picture = False
    while index + 8 <= len(raw):
        kind = raw[index:index + 4]
        length = int.from_bytes(raw[index + 4:index + 8], "little")
        # The chunk body starts past its fourcc and its size field, and chunks
        # are word-aligned: an odd size carries one pad byte the field omits.
        body = index + 8
        end = body + length + (length % 2)
        if end > len(raw):
            return ""
        if not picture:
            picture = (kind in _WEBP_PICTURE_CHUNKS and length > 0) or (
                kind == _WEBP_FRAME_CHUNK and _webp_frame_has_pixels(raw, body, end)
            )
        index = end
    return "image/webp" if picture else ""


def _bmp_mime(raw: bytes) -> str:
    """``image/bmp`` when the declared size, header and pixel offset leave pixel data."""
    if not raw.startswith(b"BM") or len(raw) < 26:
        return ""
    declared = int.from_bytes(raw[2:6], "little")
    offset = int.from_bytes(raw[10:14], "little")
    header = int.from_bytes(raw[14:18], "little")
    if declared != len(raw) or header not in _BMP_HEADERS:
        return ""
    if header == 12:  # BITMAPCOREHEADER: 16-bit fields, planes then bits per pixel
        width = int.from_bytes(raw[18:20], "little")
        height = int.from_bytes(raw[20:22], "little")
        planes = int.from_bytes(raw[22:24], "little")
        depth = int.from_bytes(raw[24:26], "little")
    else:
        width = int.from_bytes(raw[18:22], "little", signed=True)
        height = int.from_bytes(raw[22:26], "little", signed=True)
        planes = int.from_bytes(raw[26:28], "little")
        depth = int.from_bytes(raw[28:30], "little")
    if width == 0 or height == 0 or planes != 1 or depth not in _BMP_DEPTHS:
        return ""
    # The pixel offset has to land inside the file and leave bytes behind: an
    # offset at the declared end is a header with no pixel data after it.
    return "image/bmp" if 14 + header <= offset < declared else ""


#: Every readable image format: its leading bytes and the structural check that
#: proves the picture is there and not only its signature. Order matters: the
#: first signature a file starts with decides the format.
IMAGE_FORMATS: tuple[tuple[bytes, Callable[[bytes], str]], ...] = (
    (_PNG_SIGNATURE, _png_mime),
    (b"\xff\xd8\xff", _jpeg_mime),
    (_GIF_SIGNATURES[0], _gif_mime),
    (_GIF_SIGNATURES[1], _gif_mime),
    (b"RIFF", _webp_mime),
    (b"BM", _bmp_mime),
)


def _sniff_mime(raw: bytes) -> str:
    """MIME type of a readable image, from its bytes; ``""`` when it is not one."""
    for signature, mime_of in IMAGE_FORMATS:
        if raw.startswith(signature):
            return mime_of(raw)
    return ""


def _read_regular(path: Path) -> bytes | None:
    """The first ``MAX_IMAGE_BYTES + 1`` bytes of ``path``, or None when unreadable.

    ``O_NONBLOCK`` is what keeps a named pipe from hanging the turn: opening a
    FIFO for reading normally waits for a writer, and projection runs before the
    prompt timeout starts, so nothing would interrupt it. The descriptor is
    checked after opening, so the file that is read is the file that was checked.

    ``ValueError`` is an expected answer, not a bug: a path with a decoded NUL
    cannot be opened at all.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError):
        return None
    try:
        is_file = stat.S_ISREG(os.fstat(fd).st_mode)
    except OSError:
        is_file = False
    if not is_file:
        os.close(fd)
        return None
    try:
        handle = os.fdopen(fd, "rb")
    except (OSError, ValueError):
        os.close(fd)
        return None
    try:
        return handle.read(MAX_IMAGE_BYTES + 1)
    except (OSError, ValueError):
        return None
    finally:
        handle.close()


def _local_image(value: Any) -> Json | None:
    """An ACP image block from an absolute local path or ``file://`` URL.

    The format comes from the bytes, not the suffix, and the read is bounded, so
    a file that grows after ``stat()`` cannot slip past the cap. A reference that
    names no local file is skipped, never raised: projection has no error channel
    to report through, and a plain reply beats a stack trace.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    ref = value.strip()
    if ref.lower().startswith(("http://", "https://")):
        return None
    try:
        target = _file_reference(ref)
        path = Path(target) if target else None
        if path is None or not path.is_absolute():
            return None
        raw = _read_regular(path)
    except (OSError, ValueError):
        return None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        return None
    mime = _sniff_mime(raw)
    if not mime:
        return None
    return _image_block(raw, mime)


def _block_image(block: Json) -> Json | None:
    """One ACP image block from an OpenAI, Anthropic or ACP image part."""
    part_type = _part_type(block)
    if part_type == "image":
        image = _inline_image(block.get("data"), block.get("mimeType") or block.get("mime_type"))
        if image is not None:
            return image
        source = block.get("source")
        if isinstance(source, dict):
            source_type = _clean_str(source.get("type")).lower()
            if source_type == "base64":
                return _inline_image(source.get("data"), source.get("media_type") or source.get("mimeType"))
            if source_type == "url":
                return _data_url_image(source.get("url")) or _local_image(source.get("url"))
        return _data_url_image(block.get("url")) or _local_image(block.get("url"))
    if part_type in IMAGE_PART_TYPES:
        value = block.get("image_url") or block.get("url") or block.get("path")
        if isinstance(value, dict):
            value = value.get("url") or value.get("path")
        return _data_url_image(value) or _local_image(value)
    return None


def _content_parts(content: Any) -> list[Any]:
    """The parts of a message's content: one bare block is a one-part list."""
    if isinstance(content, dict):
        return [content]
    return list(content) if isinstance(content, list) else []


def _content_images(content: Any) -> tuple[Json, ...]:
    """ACP image blocks in a message's content, in order; remote URLs are skipped."""
    images: list[Json] = []
    for part in _content_parts(content):
        if isinstance(part, dict):
            image = _block_image(part)
            if image is not None:
                images.append(image)
    return tuple(images)


def _count_image_parts(content: Any) -> int:
    """Image parts in a message without reading any payload."""
    return sum(
        1
        for part in _content_parts(content)
        if isinstance(part, dict) and _part_type(part) in IMAGE_PART_TYPES
    )


def _part_image_reference(block: Json) -> str:
    """The text an image part names its picture by: an inline payload, a path, a URL.

    Mirrors the value selection in :func:`_block_image` without decoding, opening
    or fetching anything, so it is safe on a part that will be skipped.
    """
    if _part_type(block) == "image":
        data = block.get("data")
        if isinstance(data, str) and data:
            return data
        source = block.get("source")
        if isinstance(source, dict):
            if _clean_str(source.get("type")).lower() == "base64":
                payload = source.get("data")
                return payload if isinstance(payload, str) else ""
            return _clean_str(source.get("url"))
        return _clean_str(block.get("url"))
    value = block.get("image_url") or block.get("url") or block.get("path")
    if isinstance(value, dict):
        value = value.get("url") or value.get("path")
    return value if isinstance(value, str) else ""


def image_fingerprint(content: Any) -> str:
    """A digest of a message's image parts, in order; ``""`` when it has none.

    A conversation that opens with a picture has to be told apart from an
    identical text-only conversation, and two image-only requests in one directory
    must not land in the same native session, so the key hashes this digest. Only
    the reference is hashed: a file is never opened, a remote URL is never
    fetched, and no picture byte enters the key.
    """
    digests: list[str] = []
    for part in _content_parts(content):
        if not isinstance(part, dict) or _part_type(part) not in IMAGE_PART_TYPES:
            continue
        reference = _utf8_safe(_part_image_reference(part))
        digests.append(hashlib.sha256(reference.encode("utf-8")).hexdigest()[:16])
    if not digests:
        return ""
    return hashlib.sha256("".join(digests).encode("ascii")).hexdigest()[:32]


def latest_user_turn(messages: list[dict]) -> UserTurn | None:
    """Text and ACP image blocks of the newest user message."""
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if _clean_str(message.get("role")).lower() != "user":
            continue
        content = message.get("content")
        return UserTurn(text=_content_text(content), images=_content_images(content))
    return None


# ── routing ───────────────────────────────────────────────────


def latest_compaction_summary(messages: list[dict]) -> CompactionSummary | None:
    """The newest Hermes compaction handoff in *messages*, or None.

    A handoff is a user or assistant row whose visible text *opens* with
    :data:`COMPACTION_SUMMARY_OPENING` (the bracketed marker plus Hermes' fixed
    next sentence); tool rows and assistant rows that issued tool calls are live
    output, not a handoff. Hermes may also merge the handoff into the first kept
    tail row behind :data:`MERGED_PRIOR_CONTEXT_HEADER` and
    :data:`MERGED_SUMMARY_DELIMITER`; that form counts only when the text after
    the delimiter opens with the summary opening. Leading whitespace is ignored.
    Scanning newest-first returns the handoff that produced the current
    transcript even after the newest user prompt follows it. A prompt that
    merely mentions or quotes the marker or delimiter is an ordinary turn.

    The fingerprint is the summary text alone: the kept tail in front of a merged
    handoff is ordinary context and must not change the identity of the handoff.
    """
    if not isinstance(messages, (list, tuple)):
        return None
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict):
            continue
        role = _clean_str(message.get("role")).lower()
        if role not in {"user", "assistant"} or message.get("tool_calls"):
            continue
        text = _content_text(message.get("content")).lstrip()
        if text.startswith(COMPACTION_SUMMARY_OPENING):
            summary_text = text
        elif text.startswith(MERGED_PRIOR_CONTEXT_HEADER) and MERGED_SUMMARY_DELIMITER in text:
            after = text.split(MERGED_SUMMARY_DELIMITER, 1)[1].lstrip()
            if not after.startswith(COMPACTION_SUMMARY_OPENING):
                continue
            summary_text = after
        else:
            continue
        digest = hashlib.sha256(summary_text.encode("utf-8", "replace")).hexdigest()[:32]
        return CompactionSummary(index=index, fingerprint=digest)
    return None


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


def _tool_row(message: Any) -> bool:
    """True when *message* is a ``tool`` row: the only role a result may carry."""
    return isinstance(message, dict) and _clean_str(message.get("role")).lower() == "tool"


def _parked_call_id(message: Any, parked: frozenset[str]) -> str:
    """The one id in an assistant row's ``tool_calls`` that names a parked call.

    Compared byte-for-byte, the rule :func:`pending_tool_result` applies to a
    result row: an id that is not exactly a parked id never routes. Two distinct
    parked ids mean two answers in one row, so neither is a batch to resolve.
    """
    if not isinstance(message, dict):
        return ""
    if _clean_str(message.get("role")).lower() != "assistant":
        return ""
    calls = message.get("tool_calls")
    if not isinstance(calls, (list, tuple)):
        return ""
    matched: set[str] = set()
    for call in calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id in parked:
            matched.add(call_id)
    return matched.pop() if len(matched) == 1 else ""


def _inner_call_names(entry: Json) -> str:
    """The inner tool names one assistant call entry carries, in order.

    A host ``tool_call`` keeps its own name on every child it is expanded into
    and moves each inner call into its arguments, so ``{"calls": [{"name": …}]}``
    is the only place a result's own tool name survives.
    """
    function = entry.get("function")
    function = function if isinstance(function, dict) else {}
    arguments = function["arguments"] if "arguments" in function else entry.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError, RecursionError):
            return ""
    if not isinstance(arguments, dict):
        return ""
    calls = arguments.get("calls")
    if not isinstance(calls, list):
        return ""
    names: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        name = _clean_str(call.get("name"))
        if name:
            names.append(name)
    return ", ".join(names)


def _inner_names_by_call(message: Any) -> dict[str, str]:
    """Inner tool names per child call id, from the assistant row that issued them."""
    names: dict[str, str] = {}
    if not isinstance(message, dict):
        return names
    calls = message.get("tool_calls")
    if not isinstance(calls, (list, tuple)):
        return names
    for entry in calls:
        if not isinstance(entry, dict):
            continue
        call_id = entry.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in names:
            continue
        inner = _inner_call_names(entry)
        if inner:
            names[call_id] = inner
    return names


def _batch_result_label(index: int, count: int, row: Any, inner_names: dict[str, str]) -> str:
    """One inner result's label: its position, and the call that produced it."""
    call_id = _clean_str(row.get("tool_call_id"))
    details: list[str] = []
    if call_id:
        details.append(f"id: {call_id}")
    name = inner_names.get(call_id) or _clean_str(row.get("name"))
    if name:
        details.append(f"tool: {name}")
    suffix = ", ".join(details)
    return f"--- result {index}/{count}" + (f" ({suffix})" if suffix else "") + " ---"


def _batch_result(rows: list[Any], assistant: Any) -> str:
    """The one result a parked host batch is answered with.

    A batch of one is its own text: that is the shape a plain, unexpanded result
    has always had. A longer batch is a header plus one labeled block per row, in
    order. No text is dropped, rewritten or truncated, so every inner result
    stays whole and attributable to the call that produced it.
    """
    if len(rows) == 1:
        return _content_text(rows[0].get("content"))
    inner_names = _inner_names_by_call(assistant)
    count = len(rows)
    blocks = [BATCH_RESULT_HEADER.format(count=count)]
    for index, row in enumerate(rows, start=1):
        label = _batch_result_label(index, count, row, inner_names)
        blocks.append(f"{label}\n{_content_text(row.get('content'))}")
    return "\n\n".join(blocks)


def batched_tool_result(messages: list[dict], parked_ids: Iterable[str]) -> TurnAction | None:
    """A ``resolve_tool`` action when the request carries a whole host batch.

    Hermes runs one host ``tool_call`` as several inner calls and records one
    ``tool`` row per result, so the transcript ends with the assistant row that
    issued the parked outer call followed by its consecutive result rows; only
    the outer row keeps the parked id, and the inner rows are named by the ids
    Hermes generated for the children. Without this rule the final row decides
    the turn, the parked id looks unanswered, and the conversation is rebuilt.

    The batch is the trailing run of ``tool`` rows and the assistant message it
    answers: an assistant row whose ``tool_calls`` names a parked id directly.
    A run followed by anything else (a newer user prompt, another assistant
    reply) is not this call's answer and does not route.
    """
    parked = _parked_ids(parked_ids)
    if not parked or not isinstance(messages, (list, tuple)) or not messages:
        return None
    start = len(messages) - 1
    if not _tool_row(messages[start]):
        return None
    while start > 0 and _tool_row(messages[start - 1]):
        start -= 1
    head = start - 1
    if head < 0:
        return None
    outer = _parked_call_id(messages[head], parked)
    if not outer:
        return None
    rows = list(messages[start:])
    for row in rows:
        row_id = row.get("tool_call_id")
        if isinstance(row_id, str) and row_id != outer and row_id in parked:
            # Two parked calls in one run are two answers; never merge them.
            return None
    return TurnAction(kind="resolve_tool", call_id=outer, result=_batch_result(rows, messages[head]))


def pending_tool_result(messages: list[dict], parked_ids: Iterable[str]) -> TurnAction | None:
    """A ``resolve_tool`` action when the *final* message answers a parked call.

    The id is taken verbatim from the message and compared byte-for-byte against
    the parked ids: a result that does not name a parked call is not routed. Only
    the final row is read; a host ``tool_call`` batch, whose earlier rows carry a
    parked id the final row does not repeat, is :func:`batched_tool_result`'s job.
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
    # The whole batch is read before the final row, which may be the one that
    # carries the parked id; the single-row rule must not shadow the batch.
    batch = batched_tool_result(messages, parked_ids)
    if batch is not None:
        return batch
    pending = pending_tool_result(messages, parked_ids)
    if pending is not None:
        return pending
    projected = canonicalize_messages(messages)
    newest_user = next((item for item in reversed(projected) if item.role == "user"), None)
    if newest_user is not None and not newest_user.text.strip() and not newest_user.images:
        # The newest user turn is genuinely empty. It is still a boundary:
        # an older prompt is stale, so recover rather than replay it.
        return TurnAction(kind="recover")
    for item in reversed(projected):
        if item.is_empty:
            continue
        # Only this message's own text may be sent; an earlier prompt is stale.
        if item.has_user_text:
            return TurnAction(kind="prompt_user", text=item.text)
        if item.role == "user" and item.images:
            return TurnAction(kind="prompt_user", text="")
        break
    return TurnAction(kind="recover")
