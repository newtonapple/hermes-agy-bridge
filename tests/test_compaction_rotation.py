"""Compaction rotation, its usage anchor, and bg-review isolation.

Hermes sends a compaction handoff in the transcript after it compresses a
session. The old native agy conversation still holds the pre-compaction
history, so continuing it keeps the full context alive. The provider rotates
once per handoff and seeds the fresh session through the bounded snapshot path.
Hermes' automatic review runs on a ``bg-review`` thread under the main session
key and must never share the main conversation.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import unittest
from typing import Any
from unittest import mock

from . import ROOT  # noqa: F401 - test bootstrap (imports the plugin package)
from .test_context_usage import _FakeConversationTest
from .test_images import DATA_URL, REAL_IMAGES, TINY_PNG

from agy_bridge_plugin.history.projection import (
    COMPACTION_MARKER,
    COMPACTION_SUMMARY_OPENING,
    MERGED_PRIOR_CONTEXT_HEADER,
    MERGED_SUMMARY_DELIMITER,
    latest_compaction_summary,
)

#: An older turn's picture: a real image in another format, so only the newest
#: turn's image block can match the expected ACP block below.
OLDER_IMAGE_URL = "data:image/bmp;base64," + base64.b64encode(REAL_IMAGES["image/bmp"]).decode("ascii")


def _handoff(body: str = "old work") -> str:
    return (
        COMPACTION_SUMMARY_OPENING
        + "\n\n## Historical Task Snapshot\n"
        + body
        + "\n\n--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"
    )


def _long_history(turns: int = 150) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "system prompt"}]
    for index in range(turns):
        marker = "OLDEST-UNIQUE-MARKER " if index == 0 else ""
        messages.append(
            {"role": "user", "content": f"{marker}question {index} " + "old context " * 80}
        )
        messages.append({"role": "assistant", "content": f"answer {index} " + "old answer " * 80})
    return messages


class _RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, event: str, **fields) -> None:
        self.events.append((event, fields))


class CompactionDetectionTest(unittest.TestCase):
    """Only a row that opens with Hermes' full handoff opening is a summary."""

    def test_a_handoff_is_detected_and_fingerprinted(self) -> None:
        messages = [
            {"role": "user", "content": "before"},
            {"role": "user", "content": _handoff("first summary")},
            {"role": "assistant", "content": "after"},
            {"role": "user", "content": "the newest prompt"},
        ]
        summary = latest_compaction_summary(messages)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary.index, 1)
        self.assertEqual(summary.fingerprint, latest_compaction_summary(list(messages)).fingerprint)
        changed = [dict(message) for message in messages]
        changed[1] = {"role": "user", "content": _handoff("a different summary")}
        self.assertNotEqual(summary.fingerprint, latest_compaction_summary(changed).fingerprint)

    def test_the_newest_handoff_wins(self) -> None:
        messages = [
            {"role": "user", "content": _handoff("first")},
            {"role": "assistant", "content": "between"},
            {"role": "user", "content": _handoff("second")},
            {"role": "user", "content": "newest prompt"},
        ]
        summary = latest_compaction_summary(messages)
        assert summary is not None
        self.assertEqual(summary.index, 2)

    def test_a_handoff_merged_into_the_first_kept_tail_row_is_detected(self) -> None:
        merged = (
            MERGED_PRIOR_CONTEXT_HEADER
            + "\nOLD-KEPT-TAIL\n\n"
            + MERGED_SUMMARY_DELIMITER
            + "\n\n"
            + _handoff("merged summary")
        )
        messages = [
            {"role": "user", "content": "before"},
            {"role": "user", "content": "\n\t  " + merged},
            {"role": "user", "content": "the newest prompt"},
        ]
        summary = latest_compaction_summary(messages)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary.index, 1)
        # The fingerprint identifies the summary, not the kept tail in front of it.
        plain = latest_compaction_summary([{"role": "user", "content": _handoff("merged summary")}])
        assert plain is not None
        self.assertEqual(summary.fingerprint, plain.fingerprint)

    def test_the_merged_delimiter_alone_does_not_make_a_summary(self) -> None:
        for content in (
            f"what follows {MERGED_SUMMARY_DELIMITER}?",
            f"{MERGED_SUMMARY_DELIMITER}\n\n{_handoff()}",
            f"quoted: {MERGED_PRIOR_CONTEXT_HEADER} and {MERGED_SUMMARY_DELIMITER}",
            f"{MERGED_PRIOR_CONTEXT_HEADER}\n\n{MERGED_SUMMARY_DELIMITER}\n\nnot a handoff",
        ):
            with self.subTest(content=content):
                self.assertIsNone(latest_compaction_summary([{"role": "user", "content": content}]))

    def test_leading_whitespace_before_a_handoff_is_ignored(self) -> None:
        summary = latest_compaction_summary(
            [{"role": "user", "content": "\n\t  " + _handoff()}]
        )
        self.assertIsNotNone(summary)

    def test_a_real_prompt_that_mentions_the_marker_is_not_a_summary(self) -> None:
        for content in (
            f"{COMPACTION_MARKER} what does this label mean?",
            f"Please explain this text: {COMPACTION_SUMMARY_OPENING}",
            f"the summary said {COMPACTION_MARKER} earlier",
        ):
            with self.subTest(content=content):
                self.assertIsNone(latest_compaction_summary([{"role": "user", "content": content}]))

    def test_tool_output_and_live_assistant_calls_are_not_handoffs(self) -> None:
        opening = COMPACTION_SUMMARY_OPENING
        self.assertIsNone(
            latest_compaction_summary([{"role": "tool", "tool_call_id": "c1", "content": opening}])
        )
        self.assertIsNone(
            latest_compaction_summary(
                [
                    {
                        "role": "assistant",
                        "content": opening,
                        "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}],
                    }
                ]
            )
        )
        # The carrier can be an assistant row when that is the role that keeps
        # alternation; a plain assistant reply may be the handoff.
        self.assertIsNotNone(
            latest_compaction_summary([{"role": "assistant", "content": _handoff()}])
        )


class CompactionRotationTest(_FakeConversationTest):
    """A new handoff rotates once, seeds a bounded snapshot, and keeps the anchor."""

    def test_the_first_turn_after_a_summary_rotates_to_a_bounded_snapshot(self) -> None:
        self.set_env(FAKE_AGY_ECHO_JSON="1")
        conversation = self.conversation(key="compaction-rotate")
        first = conversation.run(
            messages=[{"role": "user", "content": "warm-up question"}],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "stop")
        warm_session = conversation.session
        self.assertEqual(conversation.turn_count, 1)

        messages = _long_history()
        messages.append({"role": "user", "content": _handoff("compacted session work")})
        messages.append({"role": "user", "content": "NEWEST-QUESTION-MARKER"})
        outcome = conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        # The stale native conversation is gone; the fresh one was seeded.
        self.assertIsNot(conversation.session, warm_session)
        self.assertEqual(conversation.turn_count, 1)
        blocks = json.loads(outcome["text"])
        self.assertEqual([block["type"] for block in blocks], ["text", "text", "text"])
        self.assertEqual(blocks[1]["text"], "NEWEST-QUESTION-MARKER")
        snapshot = blocks[2]["text"]
        self.assertTrue(snapshot.startswith("<HISTORY"))
        self.assertIn("NEWEST-QUESTION-MARKER", snapshot)
        self.assertIn("[CONTEXT COMPACTION — REFERENCE ONLY]", snapshot)
        # The snapshot is bounded: the oldest transcript never ships in full.
        self.assertNotIn("OLDEST-UNIQUE-MARKER", snapshot)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 65536)
        self.assertEqual(
            conversation.compaction_fingerprint,
            latest_compaction_summary(messages).fingerprint,
        )

    def test_the_same_summary_does_not_rotate_again(self) -> None:
        self.set_env(FAKE_AGY_ECHO_JSON="1")
        conversation = self.conversation(key="compaction-once")
        messages = [
            {"role": "user", "content": "warm-up"},
            {"role": "user", "content": _handoff("first")},
            {"role": "user", "content": "NEWEST-QUESTION-MARKER"},
        ]
        conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        rotated_session = conversation.session

        messages.append({"role": "assistant", "content": "an answer"})
        messages.append({"role": "user", "content": "follow-up after the rotation"})
        outcome = conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        # The same summary keeps the warm rotated session and sends only the delta.
        self.assertIs(conversation.session, rotated_session)
        blocks = json.loads(outcome["text"])
        self.assertEqual(blocks, [{"type": "text", "text": "follow-up after the rotation"}])

    def test_a_new_summary_rotates_again(self) -> None:
        self.set_env(FAKE_AGY_ECHO_JSON="1")
        conversation = self.conversation(key="compaction-twice")
        messages = [
            {"role": "user", "content": "warm-up"},
            {"role": "user", "content": _handoff("first")},
            {"role": "user", "content": "first prompt after compaction"},
        ]
        conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        first_rotated = conversation.session

        messages.append({"role": "assistant", "content": "an answer"})
        messages.append({"role": "user", "content": _handoff("second")})
        messages.append({"role": "user", "content": "second prompt after compaction"})
        outcome = conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        self.assertIsNot(conversation.session, first_rotated)
        blocks = json.loads(outcome["text"])
        self.assertEqual(blocks[1]["text"], "second prompt after compaction")
        self.assertIn("second prompt after compaction", blocks[2]["text"])

    def test_a_cold_persistent_session_seeds_one_session_and_claims_the_summary(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession

        self.set_env(FAKE_AGY_ECHO_JSON="1")
        conversation = self.conversation(key="compaction-cold")
        telemetry = _RecordingTelemetry()
        conversation.telemetry = telemetry
        messages = [
            {"role": "user", "content": _handoff("cold summary")},
            {"role": "user", "content": "NEWEST-QUESTION-MARKER"},
        ]

        with mock.patch.object(AcpSession, "new", wraps=AcpSession.new) as new_sessions:
            outcome = conversation.run(
                messages=messages,
                tools=[],
                model="gemini-4-neon",
                effort="medium",
                timeout=30.0,
            )

        summary = latest_compaction_summary(messages)
        assert summary is not None
        self.assertEqual(new_sessions.call_count, 1)
        self.assertFalse([e for e in (event for event, _fields in telemetry.events) if e == "compaction_rotate"])
        self.assertEqual(conversation.compaction_fingerprint, summary.fingerprint)
        blocks = json.loads(outcome["text"])
        self.assertTrue(blocks[-1]["text"].startswith("<HISTORY"))

    def test_a_resumed_session_keeps_the_compaction_fingerprint(self) -> None:
        self.set_env(FAKE_AGY_ECHO_JSON="1")
        first = self.conversation(key="compaction-resume")
        first.run(
            messages=[{"role": "user", "content": "warm-up"}],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        messages = [
            {"role": "user", "content": "warm-up"},
            {"role": "user", "content": _handoff("resumed summary")},
            {"role": "user", "content": "first prompt after compaction"},
        ]
        first.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        fingerprint = first.compaction_fingerprint
        self.assertTrue(fingerprint)
        first.close()

        resumed = self.conversation(key="compaction-resume")
        telemetry = _RecordingTelemetry()
        resumed.telemetry = telemetry
        messages.append({"role": "assistant", "content": "an answer"})
        messages.append({"role": "user", "content": "follow-up after resume"})
        outcome = resumed.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        # The durable record carried the fingerprint through ``session/load``:
        # the same summary stays in the resumed native session and sends only
        # the newest turn.
        self.assertFalse(resumed.session_fresh)
        self.assertEqual(resumed.compaction_fingerprint, fingerprint)
        events = [event for event, _fields in telemetry.events]
        self.assertIn("session_resumed", events)
        self.assertNotIn("compaction_rotate", events)
        self.assertEqual(
            json.loads(outcome["text"]),
            [{"type": "text", "text": "follow-up after resume"}],
        )

        # A newer handoff still rotates away from the resumed session.
        resumed_session = resumed.session
        messages.append({"role": "assistant", "content": "another answer"})
        messages.append({"role": "user", "content": _handoff("newer summary")})
        messages.append({"role": "user", "content": "prompt after the newer summary"})
        outcome = resumed.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        newer = latest_compaction_summary(messages)
        assert newer is not None
        self.assertIsNot(resumed.session, resumed_session)
        self.assertEqual(resumed.compaction_fingerprint, newer.fingerprint)
        self.assertIn(
            "prompt after the newer summary",
            [str(block.get("text") or "") for block in json.loads(outcome["text"])],
        )

    def test_a_compaction_rotation_sends_only_the_newest_image(self) -> None:
        self.set_env(FAKE_AGY_ECHO_JSON="1")
        conversation = self.conversation(key="compaction-image")
        conversation.run(
            messages=[{"role": "user", "content": "warm-up"}],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        messages = _long_history()
        messages[1] = {
            "role": "user",
            "content": [
                {"type": "text", "text": messages[1]["content"]},
                {"type": "image_url", "image_url": {"url": OLDER_IMAGE_URL}},
            ],
        }
        messages.append({"role": "user", "content": _handoff("compacted session work")})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "NEWEST-QUESTION-MARKER"},
                    {"type": "image_url", "image_url": {"url": DATA_URL}},
                ],
            }
        )

        outcome = conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        blocks = json.loads(outcome["text"])
        # The newest turn's picture rides beside its prompt; the older one is
        # history and never replayed.
        self.assertEqual([block["type"] for block in blocks], ["text", "image", "text", "text"])
        self.assertEqual(blocks[1], {"type": "image", "data": TINY_PNG, "mimeType": "image/png"})
        self.assertEqual(blocks[2]["text"], "NEWEST-QUESTION-MARKER")
        snapshot = blocks[3]["text"]
        self.assertTrue(snapshot.startswith("<HISTORY"))
        self.assertNotIn(TINY_PNG, snapshot)
        self.assertNotIn(OLDER_IMAGE_URL.partition(",")[2], snapshot)
        self.assertNotIn('"type": "image"', snapshot)

    def test_a_compaction_rotation_keeps_the_occupancy_anchor(self) -> None:
        self.set_env(FAKE_AGY_NO_USAGE_UPDATE="1", FAKE_AGY_NO_RESULT_USAGE="1")
        conversation = self.conversation(key="compaction-anchor")
        conversation.ensure_session()
        stale_session = conversation.session
        conversation._on_update(
            {"sessionUpdate": "usage_update", "used": 1234, "size": 1_048_576}
        )
        telemetry = _RecordingTelemetry()
        conversation.telemetry = telemetry

        outcome = conversation.run(
            messages=[
                {"role": "user", "content": "warm-up"},
                {"role": "user", "content": _handoff("compacted history")},
                {"role": "user", "content": "NEWEST-QUESTION-MARKER"},
            ],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        self.assertIsNot(conversation.session, stale_session)
        self.assertEqual(conversation.context_used, 0)
        self.assertEqual(conversation.last_context_used, 1234)
        self.assertEqual(outcome["usage"]["prompt_tokens"], 0)
        self.assertEqual(outcome["usage"]["total_tokens"], 0)
        self.assertEqual(outcome["usage"]["initial_prompt_tokens"], 1234)
        rotates = [fields for event, fields in telemetry.events if event == "compaction_rotate"]
        self.assertEqual(len(rotates), 1)
        self.assertEqual(rotates[0]["previous_occupancy"], 1234)
        self.assertGreater(rotates[0]["snapshot_bytes"], 0)

    def test_a_recovery_response_keeps_the_occupancy_anchor(self) -> None:
        self.set_env(FAKE_AGY_NO_USAGE_UPDATE="1", FAKE_AGY_NO_RESULT_USAGE="1")
        conversation = self.conversation(key="recovery-anchor")
        conversation.ensure_session()
        conversation._on_update(
            {"sessionUpdate": "usage_update", "used": 1234, "size": 1_048_576}
        )

        outcome = conversation.run(
            messages=[
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "an answer Hermes already delivered"},
            ],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        self.assertEqual(conversation.last_context_used, 1234)
        self.assertEqual(outcome["usage"]["prompt_tokens"], 0)
        self.assertEqual(outcome["usage"]["initial_prompt_tokens"], 1234)

    def test_a_failed_resume_keeps_the_occupancy_anchor(self) -> None:
        self.set_env(FAKE_AGY_NO_USAGE_UPDATE="1", FAKE_AGY_NO_RESULT_USAGE="1")
        conversation = self.conversation(key="resume-failed-anchor")
        messages = [{"role": "user", "content": "hello"}]
        conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        conversation._on_update(
            {"sessionUpdate": "usage_update", "used": 1234, "size": 1_048_576}
        )
        # The child died under the live session; the durable record now fails
        # to load, so the next turn rebuilds from the bounded snapshot.
        conversation.session = None
        conversation._initialized = False
        self.set_env(FAKE_AGY_NO_SESSION="1")
        messages.append({"role": "assistant", "content": "an answer"})
        messages.append({"role": "user", "content": "the next question"})

        outcome = conversation.run(
            messages=messages,
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        self.assertEqual(conversation.last_context_used, 1234)
        self.assertEqual(outcome["usage"]["prompt_tokens"], 0)
        self.assertEqual(outcome["usage"]["initial_prompt_tokens"], 1234)


class BackgroundReviewIsolationTest(_FakeConversationTest):
    """The automatic review is one-shot and never resolves to the main conversation."""

    def test_a_bg_review_call_gets_an_ephemeral_conversation(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        self.set_env(HERMES_SESSION_KEY="main-session", FAKE_AGY_ECHO_JSON="1")
        client = self.client()
        messages = [
            {"role": "user", "content": "SESSION-CONTEXT-MARKER: the main session run"},
            {"role": "assistant", "content": "an answer"},
            {"role": "user", "content": "review this session"},
        ]
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]

        recorded: list = []
        original_get = _REGISTRY.get

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            recorded.append(conversation)
            return conversation

        result: dict = {}

        def review_call() -> None:
            result["response"] = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, stream=False
            )

        with mock.patch.object(_REGISTRY, "get", side_effect=record_get):
            thread = threading.Thread(target=review_call, name="bg-review", daemon=True)
            thread.start()
            thread.join(timeout=30.0)

        self.assertFalse(thread.is_alive())
        blocks = json.loads(result["response"].choices[0].message.content)
        snapshots = [block["text"] for block in blocks if block["text"].startswith("<HISTORY")]
        self.assertEqual(len(snapshots), 1)
        self.assertIn("SESSION-CONTEXT-MARKER", snapshots[0])
        self.assertEqual(len(recorded), 1)
        review_conversation = recorded[0]
        self.assertNotEqual(review_conversation.key, main_conversation.key)
        self.assertTrue(review_conversation.key.startswith("review:main-session:"))
        self.assertFalse(review_conversation.persist)
        self.assertIsNone(_REGISTRY.get_by_key(review_conversation.key))
        self.assertIsNone(
            review_conversation.store.load(
                review_conversation.profile, review_conversation.record_key
            )
        )
        self.assertIs(_REGISTRY.get_by_key(main_conversation.key), main_conversation)
        self.assertEqual(main_conversation.turn_count, 1)
        self.assertFalse([key for key in client._keys if key.startswith("review:")])

    def test_a_bg_review_idle_queue_call_is_ephemeral(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        self.set_env(HERMES_SESSION_KEY="main-session", FAKE_AGY_ECHO_JSON="1")
        client = self.client()
        messages = [{"role": "user", "content": "review this session"}]
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]

        recorded: list = []
        original_get = _REGISTRY.get

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            recorded.append(conversation)
            return conversation

        result: dict = {}

        def review_call() -> None:
            result["response"] = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, stream=False
            )

        with mock.patch.object(_REGISTRY, "get", side_effect=record_get):
            thread = threading.Thread(
                target=review_call, name="bg-review-idle-queue", daemon=True
            )
            thread.start()
            thread.join(timeout=30.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(result["response"].choices[0].message.content)
        self.assertEqual(len(recorded), 1)
        review_conversation = recorded[0]
        self.assertNotEqual(review_conversation.key, main_conversation.key)
        self.assertTrue(review_conversation.key.startswith("review:main-session:"))
        self.assertFalse(review_conversation.persist)
        self.assertIsNone(_REGISTRY.get_by_key(review_conversation.key))
        self.assertIs(_REGISTRY.get_by_key(main_conversation.key), main_conversation)
        self.assertEqual(main_conversation.turn_count, 1)

    def test_a_bg_review_on_a_compacted_transcript_does_not_rotate(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession
        from agy_bridge_plugin.client import _REGISTRY
        from agy_bridge_plugin.runtime.telemetry import Telemetry

        self.set_env(HERMES_SESSION_KEY="main-session", FAKE_AGY_ECHO_JSON="1")
        client = self.client()
        messages = [
            {"role": "user", "content": _handoff("compacted session work")},
            {"role": "user", "content": "review this session"},
        ]
        events: list[str] = []
        recorded: list = []
        original_get = _REGISTRY.get
        original_emit = Telemetry.emit

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            recorded.append(conversation)
            return conversation

        def record_emit(telemetry, event, **fields):
            events.append(event)
            return original_emit(telemetry, event, **fields)

        result: dict = {}

        def review_call() -> None:
            result["response"] = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, stream=False
            )

        with mock.patch.object(_REGISTRY, "get", side_effect=record_get), mock.patch.object(
            Telemetry, "emit", record_emit
        ), mock.patch.object(AcpSession, "new", wraps=AcpSession.new) as new_sessions:
            thread = threading.Thread(target=review_call, name="bg-review", daemon=True)
            thread.start()
            thread.join(timeout=30.0)

        self.assertFalse(thread.is_alive())
        # Exactly one native session: the fresh one the review seeds, never a
        # second one opened by a rotation.
        self.assertEqual(new_sessions.call_count, 1)
        self.assertNotIn("compaction_rotate", events)
        self.assertEqual(len(recorded), 1)
        review_conversation = recorded[0]
        self.assertFalse(review_conversation.persist)
        summary = latest_compaction_summary(messages)
        assert summary is not None
        self.assertEqual(review_conversation.compaction_fingerprint, summary.fingerprint)
        blocks = json.loads(result["response"].choices[0].message.content)
        snapshots = [block["text"] for block in blocks if block["text"].startswith("<HISTORY")]
        self.assertEqual(len(snapshots), 1)
        self.assertIn(COMPACTION_MARKER, snapshots[0])
        self.assertIn("review this session", snapshots[0])

    def test_an_awaited_bg_review_call_keeps_the_caller_thread(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        self.set_env(HERMES_SESSION_KEY="main-session", FAKE_AGY_ECHO_JSON="1")
        client = self.client()
        messages = [{"role": "user", "content": "review this session"}]
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]

        recorded: list = []
        original_get = _REGISTRY.get

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            recorded.append(conversation)
            return conversation

        result: dict = {}

        def review_call() -> None:
            async def go() -> Any:
                return await client.chat.completions.create(
                    model="gemini-4-neon", messages=messages, stream=False
                )

            result["response"] = asyncio.run(go())

        with mock.patch.object(_REGISTRY, "get", side_effect=record_get):
            thread = threading.Thread(target=review_call, name="bg-review", daemon=True)
            thread.start()
            thread.join(timeout=30.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(result["response"].choices[0].message.content)
        # ``asyncio.to_thread`` ran the completion on a worker thread; the name
        # captured before that hop still routes the review to its own session.
        self.assertEqual(len(recorded), 1)
        review_conversation = recorded[0]
        self.assertTrue(review_conversation.key.startswith("review:main-session:"))
        self.assertNotEqual(review_conversation.key, main_conversation.key)
        self.assertIs(_REGISTRY.get_by_key(main_conversation.key), main_conversation)
        self.assertEqual(main_conversation.turn_count, 1)
        self.assertIsNone(_REGISTRY.get_by_key(review_conversation.key))

    def test_a_bg_review_error_still_evicts_the_conversation(self) -> None:
        from agy_bridge_plugin.client import Conversation, _REGISTRY
        from agy_bridge_plugin.config import cache_dir

        self.set_env(HERMES_SESSION_KEY="main-session")
        client = self.client()
        errors: list[BaseException] = []

        def review_call() -> None:
            try:
                with mock.patch.object(Conversation, "run", side_effect=RuntimeError("review boom")):
                    client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "review this session"}],
                        stream=False,
                    )
            except BaseException as exc:  # noqa: BLE001 - reported by the test body
                errors.append(exc)

        thread = threading.Thread(target=review_call, name="bg-review", daemon=True)
        thread.start()
        thread.join(timeout=30.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        self.assertEqual(_REGISTRY.snapshot(), [])
        self.assertFalse((cache_dir() / "sessions.json").exists())
        self.assertFalse([key for key in client._keys if key.startswith("review:")])

    def test_a_normal_subagent_thread_keeps_the_main_conversation(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        self.set_env(HERMES_SESSION_KEY="main-session")
        client = self.client()
        messages = [{"role": "user", "content": "same opening"}]
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]

        result: dict = {}

        def subagent_call() -> None:
            result["response"] = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, stream=False
            )

        thread = threading.Thread(target=subagent_call, name="delegate-1", daemon=True)
        thread.start()
        thread.join(timeout=30.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(result["response"].choices[0].message.content)
        self.assertEqual(len(_REGISTRY.snapshot()), 1)
        self.assertIs(_REGISTRY.snapshot()[0], main_conversation)
        self.assertEqual(main_conversation.turn_count, 2)
        self.assertTrue(main_conversation.persist)


if __name__ == "__main__":
    unittest.main()
