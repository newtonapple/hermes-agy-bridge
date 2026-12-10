"""User images become ACP image blocks, not paths and not history."""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import unittest

from . import PLUGIN  # noqa: F401 - loads the plugin package

from agy_bridge_plugin.history.projection import (
    MAX_IMAGE_BYTES,
    TurnAction,
    canonicalize_messages,
    classify_turn,
    image_fingerprint,
    latest_user_turn,
)

TINY_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ"
    "/pLvAAAAAElFTkSuQmCC"
)
DATA_URL = f"data:image/png;base64,{TINY_PNG}"

#: The ACP v1 image block, matching the reference bridge's ``session/prompt``
#: builder (pi-antigravity-bridge/src/acp/connection.ts:399-401).
BLOCK = {"type": "image", "data": TINY_PNG, "mimeType": "image/png"}

#: One real image per sniffed format: a 1x1 picture an image decoder reads, not
#: a header with a placeholder body. The structural checks accept these.
REAL_IMAGES: dict[str, bytes] = {
    "image/png": base64.b64decode(TINY_PNG),
    "image/jpeg": base64.b64decode(
        "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8U"
        "HRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA"
        "/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEA"
        "AD8AVN//2Q=="
    ),
    "image/gif": base64.b64decode(
        "R0lGODdhAQABAJEAAAAAAP8AAP///wAAACH5BAQAAAAALAAAAAABAAEAAAICTAEAOw=="
    ),
    "image/webp": base64.b64decode(
        "UklGRiQAAABXRUJQVlA4IBgAAAAwAQCdASoBAAEAAwA0JaQAA3AA/vuUAAA="
    ),
    "image/bmp": base64.b64decode(
        "Qk06AAAAAAAAADYAAAAoAAAAAQAAAP////8BABgAAAAAAAMAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAD/AA=="
    ),
}

#: The leading bytes of each format, and nothing after them.
SIGNATURES: dict[str, bytes] = {
    "image/png": b"\x89PNG\r\n\x1a\n",
    "image/jpeg": b"\xff\xd8\xff",
    "image/gif": b"GIF89a",
    "image/webp": b"RIFF\x00\x00\x00\x00WEBP",
    "image/bmp": b"BM",
}


def _inline_forms(payload: str) -> list[dict]:
    """The three inline image forms, each carrying the same base64 payload."""
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}},
        {"type": "image", "data": payload, "mimeType": "image/png"},
    ]


#: Leading bytes that identify a readable image, shared by the negative fixtures.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(kind: bytes, body: bytes = b"") -> bytes:
    """One PNG chunk with a placeholder CRC: the check walks lengths and types."""
    return len(body).to_bytes(4, "big") + kind + body + b"\x00\x00\x00\x00"


def _png(*chunks: tuple[bytes, bytes]) -> bytes:
    """A PNG opening with a 1x1 IHDR, followed by ``chunks``."""
    ihdr = (1).to_bytes(4, "big") + (1).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return _PNG_SIGNATURE + _png_chunk(b"IHDR", ihdr) + b"".join(_png_chunk(kind, data) for kind, data in chunks)


def _gif_screen(*blocks: bytes) -> bytes:
    """A 1x1 GIF with no global color table, followed by ``blocks``."""
    return b"GIF89a" + (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + b"\x00\x00\x00" + b"".join(blocks)


def _webp_chunk(kind: bytes, body: bytes = b"") -> bytes:
    """One WebP chunk: fourcc, byte count, body, and the pad byte an odd body needs.

    Built from bytes rather than a tuple so a frame payload can nest one.
    """
    return kind + len(body).to_bytes(4, "little") + body + (b"\x00" if len(body) % 2 else b"")


def _webp(*chunks: bytes) -> bytes:
    """A WebP container of ``chunks``, with a RIFF length that adds up."""
    body = b"".join(chunks)
    return b"RIFF" + (len(body) + 4).to_bytes(4, "little") + b"WEBP" + body


#: A ``VP8X`` payload for a 1x1 canvas: four flag bytes, then width-1 and height-1.
_WEBP_CANVAS = b"\x00\x00\x00\x00" + (0).to_bytes(3, "little") + (0).to_bytes(3, "little")

#: A painted ``VP8 `` bitstream, so a WebP fixture that should be read is a whole one.
_WEBP_PIXELS = b"\x30\x00\x00\x00"


def _images_of(part: dict) -> list:
    turn = latest_user_turn([{"role": "user", "content": [part]}])
    return list(turn.images)


class LatestUserTurnTest(unittest.TestCase):
    def test_text_and_data_url_image(self) -> None:
        from agy_bridge_plugin.history.projection import latest_user_turn

        turn = latest_user_turn(
            [
                {"role": "user", "content": [{"type": "text", "text": "what colour"}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what colour"},
                        {"type": "image_url", "image_url": {"url": DATA_URL}},
                    ],
                },
            ]
        )
        self.assertIsNotNone(turn)
        self.assertEqual(turn.text, "what colour")
        self.assertEqual(len(turn.images), 1)
        self.assertEqual(turn.images[0], {"type": "image", "data": TINY_PNG, "mimeType": "image/png"})

    def test_image_only_turn_is_a_prompt(self) -> None:
        from agy_bridge_plugin.history.projection import classify_turn

        action = classify_turn(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": DATA_URL}}]}],
            [],
        )
        self.assertEqual(action.kind, "prompt_user")
        self.assertEqual(action.text, "")

    def test_local_file_path_is_read(self) -> None:
        from agy_bridge_plugin.history.projection import latest_user_turn

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "red.png"
            path.write_bytes(base64.b64decode(TINY_PNG))
            turn = latest_user_turn(
                [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": str(path)}}]}]
            )
        self.assertIsNotNone(turn)
        self.assertEqual(turn.images[0]["data"], TINY_PNG)

    def test_anthropic_source_block(self) -> None:
        from agy_bridge_plugin.history.projection import latest_user_turn

        turn = latest_user_turn(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG},
                        }
                    ],
                }
            ]
        )
        self.assertIsNotNone(turn)
        self.assertEqual(turn.images[0]["mimeType"], "image/png")

    def test_remote_url_is_skipped(self) -> None:
        from agy_bridge_plugin.history.projection import latest_user_turn

        turn = latest_user_turn(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "remote"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
                    ],
                }
            ]
        )
        self.assertIsNotNone(turn)
        self.assertEqual(turn.images, ())

    def test_only_the_newest_user_message_is_read(self) -> None:
        """An image from an earlier turn is history, never part of this prompt."""
        from agy_bridge_plugin.history.projection import latest_user_turn

        turn = latest_user_turn(
            [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": DATA_URL}}]},
                {"role": "assistant", "content": "a red pixel"},
                {"role": "user", "content": [{"type": "text", "text": "and the other one"}]},
            ]
        )
        self.assertIsNotNone(turn)
        self.assertEqual(turn.text, "and the other one")
        self.assertEqual(turn.images, ())

    def test_profile_advertises_vision(self) -> None:
        self.assertTrue(PLUGIN.agy.supports_vision)
        self.assertFalse(PLUGIN.agy.supports_vision_tool_messages)
        self.assertTrue(PLUGIN.agy.model_capabilities["gemini-4-neon"]["supports_vision"])


class ImageShapesTest(unittest.TestCase):
    def _images(self, part: dict) -> list:
        return _images_of(part)

    def test_every_accepted_shape_produces_the_acp_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shot.png"
            path.write_bytes(base64.b64decode(TINY_PNG))
            shapes = [
                {"type": "image_url", "image_url": {"url": DATA_URL}},  # OpenAI chat
                {"type": "input_image", "image_url": DATA_URL},  # OpenAI Responses
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG}},
                {"type": "image", "data": TINY_PNG, "mimeType": "image/png"},  # ACP / pi
                {"type": "image_url", "image_url": {"url": str(path)}},
                {"type": "image_url", "image_url": {"url": path.as_uri()}},
            ]
            for shape in shapes:
                self.assertEqual(self._images(shape), [BLOCK], msg=str(shape))

    def test_several_images_keep_their_order(self) -> None:
        turn = latest_user_turn(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "data": "AAAA", "mimeType": "image/png"},
                        {"type": "image", "data": "BBBB", "mimeType": "image/jpeg"},
                        {"type": "text", "text": "side by side"},
                    ],
                }
            ]
        )
        self.assertEqual(
            [(image["data"], image["mimeType"]) for image in turn.images],
            [("AAAA", "image/png"), ("BBBB", "image/jpeg")],
        )


class InlinePayloadTest(unittest.TestCase):
    """One cap and one strict decode for data URL, Anthropic source and ACP blocks."""

    @staticmethod
    def _payload(count: int) -> str:
        return base64.b64encode(b"\x00" * count).decode("ascii")

    def test_exactly_the_decoded_cap_is_accepted_in_every_form(self) -> None:
        forms = _inline_forms(self._payload(MAX_IMAGE_BYTES))
        for form in forms:
            images = _images_of(form)
            self.assertEqual(len(images), 1, msg=str(form)[:60])
            self.assertEqual(images[0]["mimeType"], "image/png")

    def test_one_byte_over_the_decoded_cap_is_skipped_in_every_form(self) -> None:
        for form in _inline_forms(self._payload(MAX_IMAGE_BYTES + 1)):
            self.assertEqual(_images_of(form), [], msg=str(form)[:60])

    def test_malformed_and_empty_base64_is_skipped_in_every_form(self) -> None:
        payloads = ["", "   ", "not base64 at all!!", "QUJ", "QUJD\n\x00QUJD", "===="]
        for payload in payloads:
            for form in _inline_forms(payload):
                self.assertEqual(_images_of(form), [], msg=repr(payload))

    def test_a_non_image_mime_never_produces_a_block(self) -> None:
        forms = [
            {"type": "image_url", "image_url": {"url": "data:application/pdf;base64,QUJD"}},
            {"type": "image", "source": {"type": "base64", "media_type": "text/plain", "data": "QUJD"}},
            {"type": "image", "data": "QUJD", "mimeType": "application/octet-stream"},
            {"type": "image", "data": "QUJD"},
        ]
        for form in forms:
            self.assertEqual(_images_of(form), [], msg=str(form)[:60])

    def test_an_image_type_with_no_subtype_never_produces_a_block(self) -> None:
        """``image/`` names no format, so it names no image to send."""
        forms = [
            {"type": "image_url", "image_url": {"url": "data:image/;base64,QUJD"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/", "data": "QUJD"}},
            {"type": "image", "data": "QUJD", "mimeType": "image/"},
            {"type": "image", "data": "QUJD", "mimeType": "image/;"},
            {"type": "image", "data": "QUJD", "mimeType": "image/png;base64"},
        ]
        for form in forms:
            self.assertEqual(_images_of(form), [], msg=str(form)[:60])

    def test_the_base64_marker_must_be_the_exact_tail_of_a_data_url(self) -> None:
        """``;base64foo`` declares an unknown parameter, not base64 data."""
        urls = [
            "data:image/png;base64foo,QUJD",
            "data:image/png,QUJD",
            "data:image/png;base64",
            "data:base64,QUJD",
        ]
        for url in urls:
            self.assertEqual(self._images_of_url(url), [], msg=url)

    @staticmethod
    def _images_of_url(url: str) -> list:
        return _images_of({"type": "image_url", "image_url": {"url": url}})

    def test_the_payload_is_decoded_verbatim(self) -> None:
        """Whitespace inside an inline payload is not stripped away before decoding."""
        payloads = [" QUJD", "QUJD ", "\nQUJD", "QU JD", "QU\nJD", "QUJD\n"]
        for payload in payloads:
            inline = {"type": "image", "data": payload, "mimeType": "image/png"}
            source = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}}
            self.assertEqual(_images_of(inline), [], msg=repr(payload))
            self.assertEqual(_images_of(source), [], msg=repr(payload))

    def test_a_data_url_is_used_verbatim(self) -> None:
        """Nothing is trimmed off a data URL: the payload after the comma is exact."""
        urls = [
            f"  {DATA_URL}",
            f"{DATA_URL}  ",
            f"data:image/png;base64, {TINY_PNG}",
            f"data:image/png;base64,{TINY_PNG} ",
            f"data:image/png;base64,{TINY_PNG}\n",
            f"data:image/png;base64,\t{TINY_PNG}",
        ]
        for url in urls:
            self.assertEqual(self._images_of_url(url), [], msg=repr(url))

    def test_the_base64_marker_is_matched_case_insensitively_and_untrimmed(self) -> None:
        """``;BASE64`` is the marker in another case; ``; base64`` is a different parameter."""
        self.assertEqual(self._images_of_url(f"data:image/png;BASE64,{TINY_PNG}"), [BLOCK])
        for url in (
            f"data:image/png; base64,{TINY_PNG}",
            f"data:image/png;base64 ,{TINY_PNG}",
            f"data:image/png;base64\t,{TINY_PNG}",
        ):
            self.assertEqual(self._images_of_url(url), [], msg=repr(url))

    def test_the_media_type_is_validated_before_any_normalization(self) -> None:
        """A declared type is matched verbatim, the way a payload is: never trimmed.

        ``data: image/png;base64,`` names a type that starts with a space. It is
        not ``image/png``, and a media type the bridge had to clean up before it
        matched is a media type the sender did not send.
        """
        for url in (
            f"data: image/png;base64,{TINY_PNG}",
            f"data:  image/png;base64,{TINY_PNG}",
            f"data:\timage/png;base64,{TINY_PNG}",
            f"data:\nimage/png;base64,{TINY_PNG}",
            f"data:image/png ;base64,{TINY_PNG}",
            f"data:image/png\t;base64,{TINY_PNG}",
        ):
            self.assertEqual(self._images_of_url(url), [], msg=repr(url))
        for mime in (" image/png", "image/png ", "\timage/png", "image/png\n"):
            self.assertEqual(_images_of({"type": "image", "data": "QUJD", "mimeType": mime}), [], msg=repr(mime))


class LocalFileTest(unittest.TestCase):
    @staticmethod
    def _images(url: str) -> list:
        return _images_of({"type": "image_url", "image_url": {"url": url}})

    def test_broken_local_files_are_skipped(self) -> None:
        """Missing, empty, non-image and relative references never reach the prompt."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty = root / "empty.png"
            empty.write_bytes(b"")
            text_file = root / "notes.txt"
            text_file.write_bytes(b"not a picture")
            references = [str(root / "missing.png"), str(empty), str(text_file), "images/relative.png"]
            for reference in references:
                self.assertEqual(self._images(reference), [], msg=reference)

    def test_text_renamed_to_png_is_skipped(self) -> None:
        """The bytes decide, not the suffix."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-really.png"
            path.write_text("plain text wearing a .png suffix\n", encoding="utf-8")
            self.assertEqual(self._images(str(path)), [])
            self.assertEqual(self._images(path.as_uri()), [])

    def test_oversized_local_file_is_skipped(self) -> None:
        """One byte past the cap is rejected, and the read itself is bounded."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "huge.png"
            with path.open("wb") as handle:
                handle.write(b"\x89PNG\r\n\x1a\n")
                handle.write(b"\x00" * MAX_IMAGE_BYTES)
            self.assertGreater(path.stat().st_size, MAX_IMAGE_BYTES)
            self.assertEqual(self._images(str(path)), [])

    def test_the_format_comes_from_the_bytes(self) -> None:
        """Every sniffed format is read from a real picture under a neutral name."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attachment.bin"
            for mime, body in REAL_IMAGES.items():
                path.write_bytes(body)
                self.assertEqual(
                    self._images(str(path)),
                    [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": mime}],
                    msg=mime,
                )

    def test_a_core_header_bitmap_is_read(self) -> None:
        """The 12-byte OS/2 DIB header is 16-bit fields all the way down."""
        body = base64.b64decode("Qk0eAAAAAAAAABoAAAAMAAAAAQABAAEAGAD/AAAA")
        self.assertEqual(len(body), 30)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "core.bmp"
            path.write_bytes(body)
            self.assertEqual(
                self._images(str(path)),
                [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": "image/bmp"}],
            )

    def test_signature_only_files_are_skipped(self) -> None:
        """A file that is nothing but magic bytes is a header, not a picture."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signature.bin"
            for mime, signature in SIGNATURES.items():
                path.write_bytes(signature)
                self.assertEqual(self._images(str(path)), [], msg=mime)

    def test_truncated_images_are_skipped(self) -> None:
        """A picture that stops early never reaches the prompt as a partial file."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truncated.bin"
            for mime, body in REAL_IMAGES.items():
                for count in (len(body) // 4, len(body) // 2, (3 * len(body)) // 4, len(body) - 1):
                    path.write_bytes(body[:count])
                    self.assertEqual(self._images(str(path)), [], msg=f"{mime} at {count} of {len(body)}")

    def test_a_container_with_no_pixels_is_skipped(self) -> None:
        """A header and a trailer is a container, not a picture.

        Each file below is structurally complete for its format and carries no
        image data: a PNG with IHDR straight to IEND, a GIF whose block walk finds
        no image descriptor, a BMP whose pixel offset names the byte past the end,
        and a WebP whose first chunk claims four bytes more than the file has.
        """
        bmp = REAL_IMAGES["image/bmp"]
        webp = REAL_IMAGES["image/webp"]
        containers: list[tuple[str, bytes]] = [
            ("image/png", _png((b"IEND", b""))),
            ("image/gif", _gif_screen(b"\x3b")),
            ("image/bmp", bmp[:10] + len(bmp).to_bytes(4, "little") + bmp[14:]),
            ("image/webp", webp[:16] + (len(webp) - 16).to_bytes(4, "little") + webp[20:]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "container.bin"
            for mime, body in containers:
                path.write_bytes(body)
                self.assertEqual(self._images(str(path)), [], msg=mime)

    def test_a_gif_image_descriptor_with_no_pixel_data_is_skipped(self) -> None:
        """An image separator with no LZW data behind it names a picture that is not there."""
        bodies = [
            # Separator, 9-byte descriptor, trailer: the pixel data never starts.
            _gif_screen(b"\x2c" + b"\x00" * 9 + b"\x3b"),
            # Separator and a partial descriptor: the block runs off the end.
            _gif_screen(b"\x2c" + b"\x00" * 4),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.bin"
            for index, body in enumerate(bodies):
                path.write_bytes(body)
                self.assertEqual(self._images(str(path)), [], msg=f"gif body {index}")

    def test_a_png_with_pixel_data_is_read(self) -> None:
        """The control for the PNG container negative: an IDAT chunk is what makes it a picture."""
        body = _png((b"IDAT", b"\x00\x01\x02\x03"), (b"IEND", b""))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pixels.png"
            path.write_bytes(body)
            self.assertEqual(
                self._images(str(path)),
                [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": "image/png"}],
            )

    def test_a_png_whose_chunks_do_not_add_up_is_skipped(self) -> None:
        """A declared chunk length past the end of the file is a broken PNG."""
        header = b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR"
        header += (1).to_bytes(4, "big") + (1).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lies.png"
            path.write_bytes(header + b"\x00\x00\x00\x00")
            self.assertEqual(self._images(str(path)), [])

    def test_a_zero_sized_image_is_skipped(self) -> None:
        """A structurally complete container that decodes to no pixels is not a picture."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zero.png"
            body = REAL_IMAGES["image/png"]
            path.write_bytes(body[:16] + (0).to_bytes(4, "big") + body[24:])
            self.assertEqual(self._images(str(path)), [])

    def test_empty_image_data_blocks_are_skipped(self) -> None:
        """An image-data block that carries no bytes is a header, not a picture.

        Each file below is structurally complete for its format with its pixel
        data emptied out: a PNG whose only IDAT has length zero, and a GIF whose
        LZW data is the lone 0 terminator.
        """
        bodies: list[tuple[str, bytes]] = [
            ("image/png", _png((b"IDAT", b""), (b"IEND", b""))),
            ("image/gif", _gif_screen(b"\x2c" + b"\x00" * 9 + b"\x02" + b"\x00" + b"\x3b")),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty-data.bin"
            for mime, body in bodies:
                path.write_bytes(body)
                self.assertEqual(self._images(str(path)), [], msg=mime)

    def test_a_png_with_a_mixed_set_of_idat_chunks_is_read(self) -> None:
        """The control for the empty IDAT: one chunk with bytes makes it a picture."""
        body = _png((b"IDAT", b""), (b"IDAT", b"\x00\x01\x02\x03"), (b"IEND", b""))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "padded.png"
            path.write_bytes(body)
            self.assertEqual(
                self._images(str(path)),
                [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": "image/png"}],
            )

    def test_a_gif_with_pixel_data_is_read(self) -> None:
        """The control for the empty LZW data: one sub-block of data makes it a frame."""
        body = _gif_screen(b"\x2c" + b"\x00" * 9 + b"\x02" + b"\x01\x44" + b"\x00" + b"\x3b")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.gif"
            path.write_bytes(body)
            self.assertEqual(
                self._images(str(path)),
                [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": "image/gif"}],
            )

    def test_a_webp_with_only_a_canvas_header_is_skipped(self) -> None:
        """``VP8X``, ``ANIM`` and ``ALPH`` declare a canvas, a loop and an alpha plane.

        None of them is a picture: the pixels of a WebP live in a ``VP8 `` or
        ``VP8L`` chunk, at the top level or nested in an ``ANMF`` frame, and a
        container built only out of the metadata chunks carries none.
        """
        bodies = [
            _webp(_webp_chunk(b"VP8X", _WEBP_CANVAS)),
            _webp(_webp_chunk(b"VP8X", _WEBP_CANVAS), _webp_chunk(b"ANIM", b"\x00\x00\x00")),
            _webp(_webp_chunk(b"VP8X", _WEBP_CANVAS), _webp_chunk(b"ALPH", b"\x04")),
            _webp(_webp_chunk(b"VP8X", _WEBP_CANVAS), _webp_chunk(b"ANMF", b"\x00" * 8)),
            _webp(
                _webp_chunk(b"VP8X", _WEBP_CANVAS),
                _webp_chunk(b"ANMF", b"\x00" * 8 + _webp_chunk(b"VP8 ")),
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "canvas.webp"
            for index, body in enumerate(bodies):
                path.write_bytes(body)
                self.assertEqual(self._images(str(path)), [], msg=f"webp body {index}")

    def test_a_webp_whose_pixels_are_nested_in_a_frame_is_read(self) -> None:
        """The control for the canvas-only WebP: an animated frame's picture counts."""
        body = _webp(
            _webp_chunk(b"VP8X", _WEBP_CANVAS),
            _webp_chunk(b"ANMF", b"\x00" * 8 + _webp_chunk(b"VP8 ", _WEBP_PIXELS)),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "animated.webp"
            path.write_bytes(body)
            self.assertEqual(
                self._images(str(path)),
                [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": "image/webp"}],
            )

    def test_escaped_file_url_is_decoded(self) -> None:
        """``Path.as_uri()`` escapes a space; the file it names still opens."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "my photo.png"
            path.write_bytes(base64.b64decode(TINY_PNG))
            self.assertIn("%20", path.as_uri())
            self.assertEqual(self._images(path.as_uri()), [BLOCK])

    def test_a_file_url_that_is_not_local_is_skipped(self) -> None:
        """A foreign authority, a query or a fragment names no file on this host."""
        references = [
            "file://nas-server/share.png",
            "file:///tmp/share.png?token=secret",
            "file:///tmp/share.png#fragment",
            "file:",
            "file://",
        ]
        for reference in references:
            self.assertEqual(self._images(reference), [], msg=reference)

    def test_malformed_references_are_skipped_rather_than_raised(self) -> None:
        """A reference that cannot be parsed, or a path the OS refuses, is skipped.

        ``urlsplit`` raises ``ValueError`` on a bracketed authority that is not an
        IPv6 address, and opening a path with a decoded NUL raises ``ValueError``.
        Neither is allowed to escape the projection.
        """
        references = [
            "file://[bad/x.png",
            "file://]",
            "file://[::1]/x.png",
            "file:///tmp/pixel%00.png",
            "file:///tmp/%00.png",
            "file://localhost/tmp/pixel%00.png",
            "file://%00",
        ]
        for reference in references:
            self.assertEqual(self._images(reference), [], msg=reference)

    def test_a_non_image_data_url_is_skipped(self) -> None:
        self.assertEqual(self._images("data:application/pdf;base64,QUJD"), [])


class NonRegularFileTest(unittest.TestCase):
    """The local read only reads files, and it never waits for one."""

    @staticmethod
    def _images(url: str) -> list:
        return _images_of({"type": "image_url", "image_url": {"url": url}})

    def _images_within(self, url: str, seconds: float) -> list:
        """The images for ``url``, bounded by ``seconds``: a blocking read fails the test."""
        collected: list = []
        worker = threading.Thread(target=lambda: collected.extend(self._images(url)), daemon=True)
        worker.start()
        worker.join(timeout=seconds)
        self.assertFalse(worker.is_alive(), "the local read blocked")
        return collected

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX named pipes are not available here")
    def test_a_fifo_is_skipped_instead_of_hanging_the_turn(self) -> None:
        """Opening a pipe for reading waits for a writer; the prompt has no timeout yet."""
        with tempfile.TemporaryDirectory() as directory:
            pipe = Path(directory) / "pixel.png"
            os.mkfifo(pipe)
            self.assertTrue(pipe.exists())
            self.assertEqual(self._images_within(str(pipe), 5.0), [])
            self.assertEqual(self._images_within(pipe.as_uri(), 5.0), [])

    def test_a_directory_and_a_device_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "pixel.png"
            folder.mkdir()
            self.assertEqual(self._images(str(folder)), [])
            self.assertEqual(self._images("/dev/null"), [])
            self.assertEqual(self._images("/dev/stdin"), [])

    def test_a_symlink_to_a_fifo_is_skipped(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("POSIX named pipes are not available here")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipe = root / "pipe"
            os.mkfifo(pipe)
            link = root / "pixel.png"
            os.symlink(pipe, link)
            self.assertEqual(self._images_within(str(link), 5.0), [])


class SingleBlockContentTest(unittest.TestCase):
    """A bare content block is a one-part list in classification and extraction."""

    MESSAGE = {"role": "user", "content": {"type": "image_url", "image_url": {"url": DATA_URL}}}

    def test_dict_content_is_extracted_as_an_image(self) -> None:
        turn = latest_user_turn([self.MESSAGE])
        self.assertEqual(turn.text, "")
        self.assertEqual(list(turn.images), [BLOCK])

    def test_dict_content_is_counted_as_an_image_part(self) -> None:
        projected = canonicalize_messages([self.MESSAGE])
        self.assertEqual(projected[0].images, 1)
        self.assertEqual(projected[0].text, "")

    def test_dict_content_is_an_image_only_prompt(self) -> None:
        """It prompts on its own; an older text prompt is never replayed."""
        self.assertEqual(classify_turn([self.MESSAGE], []), TurnAction(kind="prompt_user", text=""))
        action = classify_turn([{"role": "user", "content": "an older prompt"}, self.MESSAGE], [])
        self.assertEqual(action, TurnAction(kind="prompt_user", text=""))
        self.assertNotIn("older prompt", action.text)


class ImageFingerprintTest(unittest.TestCase):
    """An ordered digest of the image parts, taken without opening anything."""

    @staticmethod
    def _part(url: str) -> dict:
        return {"type": "image_url", "image_url": {"url": url}}

    def test_no_image_parts_fingerprint_nothing(self) -> None:
        self.assertEqual(image_fingerprint("plain text"), "")
        self.assertEqual(image_fingerprint([{"type": "text", "text": "hi"}]), "")
        self.assertEqual(image_fingerprint(None), "")
        self.assertEqual(image_fingerprint({"type": "text", "text": "hi"}), "")

    def test_the_reference_names_the_picture(self) -> None:
        self.assertNotEqual(
            image_fingerprint([self._part("/tmp/a.png")]),
            image_fingerprint([self._part("/tmp/b.png")]),
        )
        self.assertEqual(
            image_fingerprint([self._part("/tmp/a.png")]),
            image_fingerprint([self._part("/tmp/a.png")]),
        )

    def test_order_is_part_of_the_fingerprint(self) -> None:
        first = [self._part("/tmp/a.png"), self._part("/tmp/b.png")]
        second = [self._part("/tmp/b.png"), self._part("/tmp/a.png")]
        self.assertNotEqual(image_fingerprint(first), image_fingerprint(second))

    def test_an_inline_payload_is_fingerprinted_as_sent(self) -> None:
        self.assertNotEqual(
            image_fingerprint([{"type": "image", "data": "QUJD", "mimeType": "image/png"}]),
            image_fingerprint([{"type": "image", "data": "RUZH", "mimeType": "image/png"}]),
        )

    def test_a_declared_image_with_no_reference_still_counts(self) -> None:
        self.assertNotEqual(image_fingerprint([]), image_fingerprint([{"type": "image_url"}]))

    def test_the_fingerprint_carries_no_payload(self) -> None:
        key = image_fingerprint([self._part(DATA_URL), {"type": "image", "data": TINY_PNG, "mimeType": "image/png"}])
        self.assertNotIn(TINY_PNG, key)
        self.assertLessEqual(len(key), 32)

    def test_the_fingerprint_never_opens_a_file(self) -> None:
        """A named pipe with no writer would block an open; a digest must not."""
        if not hasattr(os, "mkfifo"):
            self.skipTest("POSIX named pipes are not available here")
        with tempfile.TemporaryDirectory() as directory:
            pipe = Path(directory) / "pixel.png"
            os.mkfifo(pipe)
            collected: list = []
            worker = threading.Thread(
                target=lambda: collected.append(image_fingerprint([self._part(str(pipe))])), daemon=True
            )
            worker.start()
            worker.join(timeout=5.0)
            self.assertFalse(worker.is_alive(), "fingerprinting opened the referenced file")
            self.assertEqual(len(collected), 1)
            self.assertTrue(collected[0])


class ConversationKeyTest(unittest.TestCase):
    """With no Hermes session identity, the request itself names the conversation."""

    CWD = "/work/pictures"

    def setUp(self) -> None:
        from unittest import mock

        from agy_bridge_plugin import client

        self.conversation_key = client.conversation_key
        env = mock.patch.dict(os.environ)
        env.start()
        for name in ("HERMES_SESSION_ID", "HERMES_SESSION_KEY", "HERMES_PROFILE", "HERMES_HOME"):
            os.environ.pop(name, None)
        # No session identity and no delegation: force the fallback key path.
        identity = mock.patch.object(client, "_session_env", lambda name: "")
        delegated = mock.patch.object(client, "_delegated_child", lambda: False)
        identity.start()
        delegated.start()
        self.addCleanup(env.stop)
        self.addCleanup(identity.stop)
        self.addCleanup(delegated.stop)

    def _image_message(self, url: str, text: str = "") -> dict:
        content: list = []
        if text:
            content.append({"type": "text", "text": text})
        content.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": "user", "content": content}

    def test_two_opening_images_do_not_share_a_key(self) -> None:
        """The bug: two picture-only requests in one directory were one conversation."""
        first = self.conversation_key([self._image_message("/tmp/red.png")], self.CWD)
        second = self.conversation_key([self._image_message("/tmp/blue.png")], self.CWD)
        self.assertTrue(first.startswith("sha256:"), first)
        self.assertTrue(second.startswith("sha256:"), second)
        self.assertNotEqual(first, second)

    def test_two_opening_inline_images_do_not_share_a_key(self) -> None:
        first = self.conversation_key([self._image_message(DATA_URL)], self.CWD)
        second = self.conversation_key([self._image_message("data:image/png;base64,QUJD")], self.CWD)
        self.assertNotEqual(first, second)

    def test_the_same_opening_image_is_the_same_key(self) -> None:
        messages = [self._image_message("/tmp/red.png", "what colour")]
        self.assertEqual(self.conversation_key(messages, self.CWD), self.conversation_key(messages, self.CWD))

    def test_an_empty_text_image_only_key_is_not_shared_with_text(self) -> None:
        image = self.conversation_key([self._image_message("/tmp/red.png")], self.CWD)
        empty = self.conversation_key([self._image_message("")], self.CWD)
        self.assertNotEqual(image, empty)

    def test_a_delegated_child_key_sees_the_image_too(self) -> None:
        """The delegated branch hashes the opening message as well."""
        from unittest import mock

        from agy_bridge_plugin import client

        with mock.patch.object(client, "_delegated_child", lambda: True):
            first = self.conversation_key([self._image_message("/tmp/red.png")], self.CWD)
            second = self.conversation_key([self._image_message("/tmp/blue.png")], self.CWD)
        self.assertTrue(first.startswith("anon:"), first)
        self.assertNotEqual(first, second)

    def test_a_delegated_child_key_sees_an_image_behind_a_system_prefix(self) -> None:
        """The bug: every sibling shares the leading system message, so keying on it alone merged them.

        A delegated child with no id of its own is keyed on the request, and
        ``messages[0]`` is the prompt the parent handed every child. The first
        user message has to reach the key from wherever it sits, or two children
        that differ only in their picture share a native session, and the second
        one inherits the first one's image context.
        """
        from unittest import mock

        from agy_bridge_plugin import client

        prefix = [
            {"role": "system", "content": "you are a delegated child"},
            {"role": "context", "content": "parent session 42"},
        ]

        def transcript(url: str) -> list[dict]:
            return [*prefix, self._image_message(url)]

        with mock.patch.object(client, "_delegated_child", lambda: True):
            red = self.conversation_key(transcript("/tmp/red.png"), self.CWD)
            blue = self.conversation_key(transcript("/tmp/blue.png"), self.CWD)
            again = self.conversation_key(transcript("/tmp/red.png"), self.CWD)
            asked = self.conversation_key([*prefix, {"role": "user", "content": "what colour"}], self.CWD)
            empty = self.conversation_key([*prefix, {"role": "user", "content": ""}], self.CWD)
        self.assertTrue(red.startswith("anon:"), red)
        self.assertNotEqual(red, blue)
        self.assertEqual(red, again)
        self.assertNotEqual(red, asked)
        self.assertNotEqual(asked, empty)
        self.assertNotIn("delegated child", red)
        self.assertNotIn(TINY_PNG, red)

    def test_a_text_only_key_is_unchanged(self) -> None:
        """Text-only conversations keep the key they had before images existed."""
        expected = "sha256:" + hashlib.sha256(f"{self.CWD}\0user\0hello".encode()).hexdigest()
        self.assertEqual(self.conversation_key([{"role": "user", "content": "hello"}], self.CWD), expected)

    def test_the_key_never_carries_the_picture(self) -> None:
        key = self.conversation_key([self._image_message(DATA_URL, "what colour")], self.CWD)
        self.assertNotIn(TINY_PNG, key)
        self.assertNotIn("what colour", key)


class ToolResultImageTest(unittest.TestCase):
    """A picture in a tool result is counted, and it routes nothing.

    ``supports_vision_tool_messages`` is False and the bytes are never forwarded,
    so an image part on a message that is not a user turn must not make it look
    like a routing signal: an empty tool tail has to route the same with a picture
    attached as without one.
    """

    IMAGE = {"type": "image_url", "image_url": {"url": DATA_URL}}
    PREFIX = [{"role": "user", "content": "the prompt"}]
    ANSWER = {"role": "assistant", "content": "an answer"}

    @staticmethod
    def _tail(content: list, call_id: str = "call_unparked") -> dict:
        return {"role": "tool", "tool_call_id": call_id, "content": content}

    def test_an_unparked_tool_tail_routes_the_same_with_or_without_an_image(self) -> None:
        """The bug: an image on the tail ended the scan, so the prompt looked stale and the session was rebuilt."""
        bare = classify_turn([*self.PREFIX, self._tail([])], [])
        imaged = classify_turn([*self.PREFIX, self._tail([self.IMAGE])], [])
        self.assertEqual(imaged, bare)
        self.assertEqual(bare, TurnAction(kind="prompt_user", text="the prompt"))

    def test_a_tool_tail_after_an_answer_routes_the_same_with_or_without_an_image(self) -> None:
        prefix = [*self.PREFIX, self.ANSWER]
        bare = classify_turn([*prefix, self._tail([])], [])
        imaged = classify_turn([*prefix, self._tail([self.IMAGE])], [])
        self.assertEqual(imaged, bare)
        self.assertEqual(bare, classify_turn(prefix, []))

    def test_an_assistant_tail_routes_the_same_with_or_without_an_image(self) -> None:
        prefix = [*self.PREFIX, self.ANSWER]
        bare = classify_turn([*prefix, {"role": "assistant", "content": ""}], [])
        imaged = classify_turn([*prefix, {"role": "assistant", "content": [self.IMAGE]}], [])
        self.assertEqual(imaged, bare)
        self.assertEqual(bare, classify_turn(prefix, []))

    def test_a_parked_tool_result_that_carries_an_image_still_resolves(self) -> None:
        tail = self._tail([{"type": "text", "text": "ok"}, self.IMAGE], call_id="call_1")
        self.assertEqual(
            classify_turn([*self.PREFIX, tail], ["call_1"]),
            TurnAction(kind="resolve_tool", call_id="call_1", result="ok"),
        )

    def test_the_count_is_kept_and_the_message_stays_empty(self) -> None:
        """The count is a fact about the message; only a user turn routes on it."""
        projected = canonicalize_messages([self._tail([self.IMAGE]), {"role": "user", "content": [self.IMAGE]}])
        self.assertEqual([item.images for item in projected], [1, 1])
        self.assertTrue(projected[0].is_empty)
        self.assertFalse(projected[1].is_empty)


class CanonicalCountTest(unittest.TestCase):
    def test_image_count_never_becomes_text(self) -> None:
        from agy_bridge_plugin.history.projection import canonicalize_messages

        projected = canonicalize_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": DATA_URL}},
                    ],
                },
                {"role": "assistant", "content": "plain answer"},
            ]
        )
        self.assertEqual(projected[0].images, 1)
        self.assertEqual(projected[1].images, 0)
        self.assertEqual(projected[0].text, "hi")
        self.assertNotIn("base64", projected[0].text)
