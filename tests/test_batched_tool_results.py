"""Batched host ``tool_call`` results resolve as one parked bridge call.

Hermes runs one host ``tool_call`` as several inner calls and records one ``tool``
row per result. Only the first row keeps the parked outer id, so reading the
final row alone made the parked call look unanswered: ``classify_turn`` said
``recover``, and every batch rebuilt a bounded snapshot in a brand-new native
session and threw away the native occupancy. The batch is recognized from the
assistant row plus its consecutive result rows, answered once for the outer
parked id, and the session stays exactly where it was.
"""

from __future__ import annotations

import json
import unittest
from unittest import mock

from .test_context_usage import _FakeConversationTest

from agy_bridge_plugin.history.projection import (
    BATCH_RESULT_HEADER,
    COMPACTION_SUMMARY_OPENING,
    MERGED_PRIOR_CONTEXT_HEADER,
    MERGED_SUMMARY_DELIMITER,
    TurnAction,
    batched_tool_result,
    classify_turn,
    latest_compaction_summary,
    pending_tool_result,
)

#: The id the bridge parks for the host ``tool_call``, and the ids Hermes
#: generates for the inner calls it expands that one host call into.
OUTER_ID = "call_outer_0001"
INNER_ID = "call_inner_0002"
THIRD_ID = "call_inner_0003"

PROMPT = {"role": "user", "content": "fetch the page and the issue"}


def _handoff(body: str = "compacted work") -> str:
    """A Hermes compaction handoff, in the exact shape it ships."""
    return (
        COMPACTION_SUMMARY_OPENING
        + "\n\n## Historical Task Snapshot\n"
        + body
        + "\n\n--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"
    )


def _host_call(call_id: str, *inner_names: str) -> dict:
    """One assistant entry: a host ``tool_call`` wrapper around *inner_names*."""
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "tool_call",
            "arguments": json.dumps(
                {"calls": [{"name": name, "arguments": {}} for name in inner_names]}
            ),
        },
    }


def _assistant(*calls: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def _result(call_id: str, content: object, name: str = "tool_call") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def _batch_messages(*texts: str) -> list[dict]:
    """A prompt, the host ``tool_call`` batch, and one result row per inner call.

    The first row carries the parked outer id and every later row carries the id
    Hermes minted for that child, which is exactly the transcript the bridge saw
    after each batched ``tool_call`` in the observed loop.
    """
    inner_ids = (INNER_ID, THIRD_ID)[: max(0, len(texts) - 1)]
    calls = [_host_call(OUTER_ID, *[f"inner_{index}" for index in range(len(texts))])]
    calls.extend(_host_call(inner_id, f"inner_{index}") for index, inner_id in enumerate(inner_ids, 1))
    rows = [_result(OUTER_ID, texts[0])]
    rows.extend(_result(inner_id, text) for inner_id, text in zip(inner_ids, texts[1:]))
    return [PROMPT, _assistant(*calls), *rows]


class BatchedToolResultTest(unittest.TestCase):
    """The batch is the assistant row that issued the parked call plus its rows."""

    def test_a_two_result_batch_resolves_the_outer_call_once(self) -> None:
        messages = _batch_messages("NOTION-PAGE-BODY", "JIRA-ISSUE-BODY")

        # The final row carries an inner id, so the single-result path sees nothing.
        self.assertIsNone(pending_tool_result(messages, [OUTER_ID]))
        action = classify_turn(messages, [OUTER_ID])
        self.assertEqual(action, batched_tool_result(messages, [OUTER_ID]))
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, OUTER_ID)
        self.assertEqual(action.text, "")
        # Each text is in the one result, exactly once.
        self.assertEqual(action.result.count("NOTION-PAGE-BODY"), 1)
        self.assertEqual(action.result.count("JIRA-ISSUE-BODY"), 1)
        # The batch is labeled, and each block names the call that produced it.
        self.assertIn(BATCH_RESULT_HEADER.format(count=2), action.result)
        self.assertIn(f"id: {OUTER_ID}", action.result)
        self.assertIn(f"id: {INNER_ID}", action.result)
        self.assertIn("tool: inner_0", action.result)
        self.assertIn("tool: inner_1", action.result)

    def test_a_batch_of_three_inner_results_with_arbitrary_ids_is_recognized(self) -> None:
        inner_ids = ("call_aaa", "toolu_01H8Z", "not-a-bridge-id")
        messages = [
            PROMPT,
            _assistant(
                _host_call(OUTER_ID, "notion_fetch", "getJiraIssue", "search_pages"),
                *[_host_call(call_id, f"inner_{index}") for index, call_id in enumerate(inner_ids, 1)],
            ),
            _result(OUTER_ID, "FIRST-RESULT"),
            *[_result(call_id, f"RESULT-{index}") for index, call_id in enumerate(inner_ids, 2)],
        ]

        action = classify_turn(messages, [OUTER_ID])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, OUTER_ID)
        for text in ("FIRST-RESULT", "RESULT-2", "RESULT-3", "RESULT-4"):
            self.assertEqual(action.result.count(text), 1, text)
        self.assertIn(BATCH_RESULT_HEADER.format(count=4), action.result)

    def test_a_single_direct_result_is_unchanged(self) -> None:
        messages = [PROMPT, _assistant(_host_call(OUTER_ID, "notion_fetch")), _result(OUTER_ID, "the only text")]

        expected = TurnAction(kind="resolve_tool", call_id=OUTER_ID, result="the only text")
        self.assertEqual(pending_tool_result(messages, [OUTER_ID]), expected)
        self.assertEqual(classify_turn(messages, [OUTER_ID]), expected)
        self.assertEqual(batched_tool_result(messages, [OUTER_ID]), expected)

    def test_a_single_inner_result_keeps_its_own_text(self) -> None:
        messages = [PROMPT, _assistant(_host_call(OUTER_ID, "notion_fetch")), _result(INNER_ID, "the only text")]

        # One result is its own text: no header, no relabeling.
        self.assertEqual(
            classify_turn(messages, [OUTER_ID]),
            TurnAction(kind="resolve_tool", call_id=OUTER_ID, result="the only text"),
        )

    def test_a_batch_after_a_standalone_summary_resolves(self) -> None:
        messages = [{"role": "user", "content": _handoff()}, *_batch_messages("FIRST-HALF", "SECOND-HALF")]

        self.assertIsNotNone(latest_compaction_summary(messages))
        action = classify_turn(messages, [OUTER_ID])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, OUTER_ID)
        self.assertEqual(action.result.count("FIRST-HALF"), 1)
        self.assertEqual(action.result.count("SECOND-HALF"), 1)

    def test_a_batch_after_a_merged_summary_resolves(self) -> None:
        merged = (
            MERGED_PRIOR_CONTEXT_HEADER
            + "\nKEPT-TAIL-TEXT\n\n"
            + MERGED_SUMMARY_DELIMITER
            + "\n\n"
            + _handoff("merged work")
        )
        messages = [{"role": "user", "content": merged}, *_batch_messages("FIRST-HALF", "SECOND-HALF")]

        self.assertIsNotNone(latest_compaction_summary(messages))
        action = classify_turn(messages, [OUTER_ID])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, OUTER_ID)
        self.assertNotIn("KEPT-TAIL-TEXT", action.result)
        self.assertEqual(action.result.count("FIRST-HALF"), 1)
        self.assertEqual(action.result.count("SECOND-HALF"), 1)

    def test_a_batch_with_the_outer_id_on_the_final_row_keeps_every_result(self) -> None:
        # Hermes can append an error row for an invalid inner call before the
        # valid call's own row, so the parked id lands on the final row of the run.
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch"), _host_call(INNER_ID, "getJiraIssue")),
            _result(INNER_ID, "FIRST-HALF"),
            _result(OUTER_ID, "SECOND-HALF"),
        ]

        # The final-row rule alone answers with the last text and drops the first.
        self.assertEqual(pending_tool_result(messages, [OUTER_ID]).result, "SECOND-HALF")
        action = classify_turn(messages, [OUTER_ID])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, OUTER_ID)
        self.assertEqual(action.result.count("FIRST-HALF"), 1)
        self.assertEqual(action.result.count("SECOND-HALF"), 1)
        self.assertIn(BATCH_RESULT_HEADER.format(count=2), action.result)

    def test_two_parked_calls_in_one_row_are_never_merged(self) -> None:
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch"), _host_call(INNER_ID, "getJiraIssue")),
            _result(OUTER_ID, "FIRST-HALF"),
            _result(INNER_ID, "SECOND-HALF"),
        ]

        self.assertIsNone(batched_tool_result(messages, [OUTER_ID, INNER_ID]))
        # The final parked row answers for itself; the other call is not merged in.
        action = classify_turn(messages, [OUTER_ID, INNER_ID])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, INNER_ID)
        self.assertEqual(action.result, "SECOND-HALF")
        self.assertNotIn("FIRST-HALF", action.result)

    def test_a_result_row_for_another_parked_call_ends_the_batch(self) -> None:
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch")),
            _result(OUTER_ID, "FIRST-HALF"),
            _result(INNER_ID, "SECOND-HALF"),
        ]

        # The trailing run answers two parked calls; it is not one batch.
        self.assertIsNone(batched_tool_result(messages, [OUTER_ID, INNER_ID]))
        self.assertEqual(classify_turn(messages, [OUTER_ID, INNER_ID]).call_id, INNER_ID)

    def test_a_row_naming_two_parked_calls_is_a_batch_for_neither(self) -> None:
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch"), _host_call(INNER_ID, "getJiraIssue")),
            _result(THIRD_ID, "FIRST-HALF"),
            _result("call_child_0004", "SECOND-HALF"),
        ]

        # The run cannot be attributed to one parked call, so it is not merged
        # for either, whatever ids the rows themselves carry.
        self.assertIsNone(batched_tool_result(messages, [OUTER_ID, INNER_ID]))

    def test_a_batch_is_not_routed_once_a_newer_user_prompt_follows_it(self) -> None:
        messages = [*_batch_messages("FIRST-HALF", "SECOND-HALF"), {"role": "user", "content": "and now?"}]

        self.assertIsNone(batched_tool_result(messages, [OUTER_ID]))
        self.assertEqual(classify_turn(messages, [OUTER_ID]), TurnAction(kind="prompt_user", text="and now?"))

    def test_a_batch_for_an_unparked_call_is_not_routed(self) -> None:
        messages = _batch_messages("FIRST-HALF", "SECOND-HALF")

        self.assertIsNone(batched_tool_result(messages, []))
        self.assertIsNone(batched_tool_result(messages, ["call_someone_else"]))
        self.assertEqual(classify_turn(messages, ["call_someone_else"]).kind, "recover")

    def test_each_result_keeps_its_visible_text_and_hides_reasoning(self) -> None:
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch"), _host_call(INNER_ID, "getJiraIssue")),
            _result(OUTER_ID, [{"type": "text", "text": "VISIBLE-FIRST"}, {"type": "thinking", "text": "SECRET-REASONING"}]),
            _result(INNER_ID, {"text": "VISIBLE-SECOND"}),
        ]

        action = classify_turn(messages, [OUTER_ID])
        self.assertIn("VISIBLE-FIRST", action.result)
        self.assertIn("VISIBLE-SECOND", action.result)
        self.assertNotIn("SECRET-REASONING", action.result)

    def test_a_batch_with_hidden_only_text_resolves_empty(self) -> None:
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch"), _host_call(INNER_ID, "getJiraIssue")),
            _result(OUTER_ID, {"type": "thinking", "text": "SECRET-REASONING"}),
            _result(INNER_ID, {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}),
        ]

        # The batch is answered, not rebuilt, and no hidden content leaks into it.
        action = classify_turn(messages, [OUTER_ID])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, OUTER_ID)
        self.assertIn(BATCH_RESULT_HEADER.format(count=2), action.result)
        self.assertNotIn("SECRET-REASONING", action.result)
        self.assertNotIn("example.com", action.result)

    def test_junk_rows_never_raise(self) -> None:
        for messages, parked in (
            ([], [OUTER_ID]),
            ([None, "junk"], [OUTER_ID]),
            ([_assistant({"id": 7, "tool_calls": "not-a-list"}), _result(7, "x")], [OUTER_ID]),
            ([_assistant(_host_call(OUTER_ID, "notion_fetch"))], [OUTER_ID]),
            ([_result("call_unparked", "orphan row with no assistant above it")], [OUTER_ID]),
        ):
            with self.subTest(messages=messages):
                self.assertIsNone(batched_tool_result(messages, parked))
                self.assertEqual(classify_turn(messages, parked).kind, "recover")

    def test_a_batch_row_that_is_not_a_tool_row_ends_the_run(self) -> None:
        messages = [
            PROMPT,
            _assistant(_host_call(OUTER_ID, "notion_fetch"), _host_call(INNER_ID, "getJiraIssue")),
            _result(OUTER_ID, "FIRST-HALF"),
            {"role": "assistant", "content": "an interim line"},
            _result(INNER_ID, "SECOND-HALF"),
        ]

        # The trailing row answers the interim assistant message, not the parked call.
        self.assertIsNone(batched_tool_result(messages, [OUTER_ID]))
        self.assertEqual(classify_turn(messages, [OUTER_ID]).kind, "recover")


class _RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, event: str, **fields) -> None:
        self.events.append((event, fields))


def _expanded_assistant_row(call: dict, inner_ids: tuple[str, ...]) -> dict:
    """The assistant row Hermes persists for one expanded host ``tool_call``.

    Hermes keeps the parked outer id and its arguments on the first child and
    gives every later child a generated id with a single-entry argument list.
    """
    entries = list(call["arguments"]["calls"])
    calls = [
        {
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps({"calls": entries[:1]})},
        }
    ]
    for call_id, entry in zip(inner_ids, entries[1:]):
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps({"calls": [entry]})},
            }
        )
    return {"role": "assistant", "content": None, "tool_calls": calls}


class BatchedToolResultTurnTest(_FakeConversationTest):
    """A recognized batch resolves the parked call instead of rebuilding a session."""

    def _host_call_env(self) -> None:
        self.set_env(
            FAKE_AGY_MCP_TOOL="tool_call",
            FAKE_AGY_MCP_ARGS_JSON=json.dumps(
                {
                    "calls": [
                        {"name": "notion_fetch", "arguments": {"page_id": "p1"}},
                        {"name": "getJiraIssue", "arguments": {"key": "ABC-1"}},
                    ]
                }
            ),
        )

    def _run(self, conversation, messages: list[dict], tools: list[dict]) -> dict:
        return conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

    def test_a_batch_keeps_the_session_and_the_occupancy_anchor(self) -> None:
        from agy_bridge_plugin.client import Conversation

        from .test_context_usage import _tool

        # One usage frame on the parked turn; nothing after it, so the resolved
        # batch turn has no fresh reading of its own.
        self.set_env(FAKE_AGY_USAGE_USED="1234", FAKE_AGY_NO_USAGE_UPDATE="1")
        self._host_call_env()
        conversation = self.conversation(key="batch-turn")
        tools = [_tool("tool_call")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]

        first = self._run(conversation, messages, tools)
        self.assertEqual(first["finish_reason"], "tool_calls")
        self.assertEqual(first["usage"]["initial_prompt_tokens"], 1234)
        call = first["tool_calls"][0]
        self.assertEqual(call["name"], "tool_call")
        parked_session = conversation.session

        messages.append(_expanded_assistant_row(call, (INNER_ID,)))
        messages.append(_result(call["id"], "FIRST-RESULT-TEXT"))
        messages.append(_result(INNER_ID, "SECOND-RESULT-TEXT"))
        with mock.patch.object(
            Conversation,
            "_recover",
            side_effect=AssertionError("a recognized batch must not rebuild the session"),
        ) as recover:
            outcome = self._run(conversation, messages, tools)

        self.assertFalse(recover.called)
        self.assertIs(conversation.session, parked_session)
        self.assertEqual(conversation.turn_count, 1)
        self.assertEqual(outcome["finish_reason"], "stop")
        # The whole batch reached agy through the one parked call, once each.
        self.assertEqual(outcome["text"].count("FIRST-RESULT-TEXT"), 1)
        self.assertEqual(outcome["text"].count("SECOND-RESULT-TEXT"), 1)
        # The retained occupancy still anchors Hermes' usage: nothing was rebuilt.
        self.assertEqual(
            outcome["usage"]["initial_prompt_tokens"]
            + outcome["usage"]["completion_tokens"],
            1234,
        )
        self.assertEqual(conversation.last_context_used, 1234)

    def test_a_batch_after_a_compaction_summary_keeps_the_rotated_occupancy(self) -> None:
        from agy_bridge_plugin.client import Conversation

        from .test_context_usage import _tool

        self.set_env(FAKE_AGY_NO_USAGE_UPDATE="1", FAKE_AGY_NO_RESULT_USAGE="1")
        self._host_call_env()
        conversation = self.conversation(key="batch-compaction")
        conversation.ensure_session()
        cold_session = conversation.session
        conversation._on_update({"sessionUpdate": "usage_update", "used": 1234, "size": 1_048_576})
        telemetry = _RecordingTelemetry()
        conversation.telemetry = telemetry
        tools = [_tool("tool_call")]
        messages = [
            {"role": "user", "content": _handoff("compacted session work")},
            {"role": "user", "content": "CALL_TOOL now"},
        ]

        first = self._run(conversation, messages, tools)
        self.assertIsNot(conversation.session, cold_session)
        self.assertEqual(first["finish_reason"], "tool_calls")
        self.assertEqual(first["usage"]["initial_prompt_tokens"], 1234)
        rotated_session = conversation.session
        fingerprint = conversation.compaction_fingerprint
        self.assertTrue(fingerprint)
        call = first["tool_calls"][0]
        telemetry.events.clear()  # only the batch turn's events matter below

        messages.append(_expanded_assistant_row(call, (INNER_ID,)))
        messages.append(_result(call["id"], "FIRST-RESULT-TEXT"))
        messages.append(_result(INNER_ID, "SECOND-RESULT-TEXT"))
        with mock.patch.object(
            Conversation,
            "_recover",
            side_effect=AssertionError("a batch after a summary must not rebuild the session"),
        ) as recover:
            outcome = self._run(conversation, messages, tools)

        self.assertFalse(recover.called)
        self.assertIs(conversation.session, rotated_session)
        self.assertEqual(conversation.compaction_fingerprint, fingerprint)
        self.assertEqual(outcome["text"].count("FIRST-RESULT-TEXT"), 1)
        self.assertEqual(outcome["text"].count("SECOND-RESULT-TEXT"), 1)
        # The continuation's own ACP billing stands; the retained occupancy rides
        # the anchor, exactly as it does for an unbatched tool result.
        self.assertEqual(outcome["usage"]["prompt_tokens"], 100)
        self.assertEqual(
            outcome["usage"]["initial_prompt_tokens"]
            + outcome["usage"]["completion_tokens"],
            1234,
        )
        # No rebuild, no second rotation, no new native session for the batch.
        events = [event for event, _fields in telemetry.events]
        self.assertNotIn("recovery", events)
        self.assertNotIn("compaction_rotate", events)
        self.assertNotIn("session_new", events)

        # The next turn keeps the existing native occupancy anchor.
        messages.append({"role": "assistant", "content": outcome["text"]})
        messages.append({"role": "user", "content": "and the next question"})
        third = self._run(conversation, messages, tools)
        self.assertIs(conversation.session, rotated_session)
        self.assertEqual(third["usage"]["prompt_tokens"], 0)
        self.assertEqual(third["usage"]["total_tokens"], 0)
        self.assertEqual(third["usage"]["initial_prompt_tokens"], 1234)
        self.assertEqual(conversation.last_context_used, 1234)

    def test_a_second_identical_batch_after_a_resolution_never_recovers(self) -> None:
        from agy_bridge_plugin.client import Conversation
        from agy_bridge_plugin.history import projection

        from .test_context_usage import _tool

        self.set_env(FAKE_AGY_NO_USAGE_UPDATE="1")
        self._host_call_env()
        conversation = self.conversation(key="batch-repeat")
        tools = [_tool("tool_call")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]

        first = self._run(conversation, messages, tools)
        self.assertEqual(first["finish_reason"], "tool_calls")
        session = conversation.session
        telemetry = _RecordingTelemetry()
        conversation.telemetry = telemetry
        actions: list[TurnAction] = []

        def record(transcript: list[dict], parked_ids) -> TurnAction:
            action = projection.classify_turn(transcript, parked_ids)
            actions.append(action)
            return action

        def resolve(call: dict) -> dict:
            messages.append(_expanded_assistant_row(call, (INNER_ID,)))
            messages.append(_result(call["id"], "FIRST-RESULT-TEXT"))
            messages.append(_result(INNER_ID, "SECOND-RESULT-TEXT"))
            return self._run(conversation, messages, tools)

        with (
            mock.patch.object(
                Conversation,
                "_recover",
                side_effect=AssertionError("a repeated batch must not rebuild the session"),
            ) as recover,
            mock.patch("agy_bridge_plugin.client.classify_turn", side_effect=record),
        ):
            # The first batch resolves; the turn ends with the whole result.
            resolved = resolve(first["tool_calls"][0])
            self.assertEqual(resolved["finish_reason"], "stop")

            # The model repeats the identical tool call: a fresh parked id and
            # the same batch. It must resolve too, never recover or rotate.
            messages.append({"role": "assistant", "content": resolved["text"]})
            messages.append({"role": "user", "content": "CALL_TOOL now"})
            repeated_call = self._run(conversation, messages, tools)
            self.assertEqual(repeated_call["finish_reason"], "tool_calls")
            repeated = resolve(repeated_call["tool_calls"][0])
            self.assertEqual(repeated["finish_reason"], "stop")

        self.assertFalse(recover.called)
        self.assertEqual([action.kind for action in actions], ["resolve_tool", "prompt_user", "resolve_tool"])
        self.assertEqual(actions[0].call_id, first["tool_calls"][0]["id"])
        self.assertEqual(actions[2].call_id, repeated_call["tool_calls"][0]["id"])
        self.assertNotEqual(actions[0].call_id, actions[2].call_id)
        self.assertIs(conversation.session, session)
        self.assertEqual(repeated["text"].count("FIRST-RESULT-TEXT"), 1)
        self.assertEqual(repeated["text"].count("SECOND-RESULT-TEXT"), 1)
        events = [event for event, _fields in telemetry.events]
        self.assertNotIn("recovery", events)
        self.assertNotIn("compaction_rotate", events)
        self.assertNotIn("session_new", events)


if __name__ == "__main__":
    unittest.main()
