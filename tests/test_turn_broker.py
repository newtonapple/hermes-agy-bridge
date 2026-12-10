"""Turn broker: one Hermes request in, one delta-only action out."""

from __future__ import annotations

import unittest

from . import ROOT  # noqa: F401 - test bootstrap (imports the plugin package)

from agy_bridge_plugin.history.projection import (
    CanonicalMessage,
    TurnAction,
    canonicalize_messages,
    classify_turn,
    latest_user_text,
    pending_tool_result,
    stable_call_id,
)
from agy_bridge_plugin.history.snapshots import render_snapshot

IMAGE_URL = "data:image/png;base64," + "QUJD" * 40
REASONING = "hidden-chain-of-thought-must-not-leak"


def transcript() -> list[dict]:
    return [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "earlier question about the moon"},
        {"role": "assistant", "content": "an earlier answer about the moon"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "latest question about mars"},
                {"type": "image_url", "image_url": {"url": IMAGE_URL}},
            ],
        },
    ]


def tool_tail(parked_id: str = "call_7") -> list[dict]:
    return transcript() + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": parked_id,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "/x", "a": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": parked_id, "name": "read_file", "content": "file body text"},
    ]


class CanonicalizeTest(unittest.TestCase):
    def test_one_message_per_role_text_only(self) -> None:
        projected = canonicalize_messages(transcript())
        self.assertEqual([item.role for item in projected], ["system", "user", "assistant", "user"])
        self.assertTrue(all(isinstance(item, CanonicalMessage) for item in projected))
        self.assertEqual(projected[-1].text, "latest question about mars")

    def test_images_and_reasoning_are_dropped(self) -> None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "visible"},
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                ],
                "reasoning_content": REASONING,
            }
        ]
        projected = canonicalize_messages(messages)
        self.assertEqual([item.text for item in projected], ["visible"])
        self.assertNotIn(REASONING, projected[0].text)
        self.assertNotIn("base64", projected[0].text)

    def test_tool_calls_keep_id_name_and_compact_arguments(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "thinking out loud",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read_file", "arguments": '{"b": 2, "a": 1}'}},
                    {"id": "call_2", "function": {"name": "run_command", "arguments": {"cmd": "ls"}}},
                ],
            }
        ]
        (projected,) = canonicalize_messages(messages)
        self.assertEqual(projected.text, "thinking out loud")
        self.assertEqual(
            projected.tool_calls,
            (
                {"id": "call_1", "name": "read_file", "arguments": '{"a":1,"b":2}'},
                {"id": "call_2", "name": "run_command", "arguments": '{"cmd":"ls"}'},
            ),
        )

    def test_string_and_dict_arguments_agree(self) -> None:
        as_string = canonicalize_messages(
            [{"role": "assistant", "content": None, "tool_calls": [{"id": "c", "function": {"name": "t", "arguments": '{"a": 1, "b": [2, 3]}'}}]}]
        )[0]
        as_dict = canonicalize_messages(
            [{"role": "assistant", "content": None, "tool_calls": [{"id": "c", "function": {"name": "t", "arguments": {"b": [2, 3], "a": 1}}}]}]
        )[0]
        self.assertEqual(as_string.tool_calls[0]["arguments"], as_dict.tool_calls[0]["arguments"])
        self.assertEqual(as_string.tool_calls[0]["arguments"], '{"a":1,"b":[2,3]}')

    def test_missing_call_id_is_stable(self) -> None:
        def build() -> list[CanonicalMessage]:
            return canonicalize_messages(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "/x"}'}}],
                    }
                ]
            )

        first, second = build(), build()
        self.assertEqual(first[0].tool_calls[0]["id"], second[0].tool_calls[0]["id"])
        self.assertEqual(first[0].tool_calls[0]["id"], stable_call_id(0, "read_file", '{"path":"/x"}'))

    def test_unknown_roles_and_malformed_entries_are_skipped(self) -> None:
        messages = [
            None,
            "not a message",
            42,
            {},
            {"role": "developer", "content": "policy"},
            {"role": "function", "content": "legacy"},
            {"role": "user"},
            {"role": "user", "content": {"text": "dict content"}},
            {"role": "tool", "content": ["a", {"type": "text", "text": "b"}, {"type": "image_url"}]},
            {"role": "assistant", "content": "ok", "tool_calls": ["junk", {"function": None}]},
        ]
        projected = canonicalize_messages(messages)
        self.assertEqual([item.role for item in projected], ["user", "user", "tool", "assistant"])
        self.assertEqual(projected[1].text, "dict content")
        self.assertEqual(projected[2].text, "a\nb")
        self.assertEqual(projected[3].tool_calls, ({"id": stable_call_id(0, "", ""), "name": "", "arguments": ""},))

    def test_non_list_input_is_empty(self) -> None:
        self.assertEqual(canonicalize_messages(None), [])  # type: ignore[arg-type]
        self.assertEqual(canonicalize_messages([]), [])

    def test_typed_dicts_are_filtered_by_type_before_text_is_read(self) -> None:
        messages = [
            {"role": "user", "content": {"type": "thinking", "text": REASONING}},
            {"role": "user", "content": {"type": "reasoning", "text": REASONING}},
            {"role": "user", "content": {"type": "image_url", "content": "image-bytes"}},
            {"role": "user", "content": {"type": "redacted_thinking", "content": REASONING}},
            {"role": "user", "content": [{"type": "thinking", "text": REASONING}]},
            {"role": "user", "content": [{"type": "image_url", "content": "image-bytes"}]},
            {"role": "user", "content": {"type": "text", "text": "visible text"}},
        ]
        projected = canonicalize_messages(messages)
        self.assertEqual([item.text for item in projected], ["", "", "", "", "", "", "visible text"])

    def test_typed_non_text_blocks_are_dropped_by_the_allowlist(self) -> None:
        """Only declared text types carry visible text; every other type drops out."""
        messages = [
            {"role": "user", "content": [{"type": "reasoning_text", "text": REASONING}]},
            {"role": "user", "content": [{"type": "input_image", "content": "data:image/png;base64,QUJD"}]},
            {"role": "user", "content": [{"type": "input_image", "image_url": {"url": IMAGE_URL}}]},
            {"role": "user", "content": [{"type": "image", "text": REASONING}]},
            {"role": "user", "content": [{"type": "input_text", "text": "responses-style text"}]},
            {"role": "user", "content": [{"type": "output_text", "text": "output-style text"}]},
        ]
        projected = canonicalize_messages(messages)
        self.assertEqual(
            [item.text for item in projected],
            ["", "", "", "", "responses-style text", "output-style text"],
        )

    def test_typed_blocks_cannot_leak_into_a_prompt_or_a_snapshot(self) -> None:
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "visible ask"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "follow-up"},
                    {"type": "reasoning_text", "text": REASONING},
                    {"type": "input_image", "content": "data:image/png;base64,QUJD"},
                ],
            },
        ]
        action = classify_turn(messages, [])
        self.assertEqual(action.kind, "prompt_user")
        self.assertEqual(action.text, "follow-up")
        self.assertNotIn(REASONING, action.text)
        self.assertNotIn("base64", action.text)
        snapshot = render_snapshot(messages, max_bytes=2048)
        self.assertNotIn(REASONING, snapshot)
        self.assertNotIn("base64", snapshot)
        self.assertIn("follow-up", snapshot)

    def test_image_only_turns_leak_nothing(self) -> None:
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "ask"}]},
            {"role": "user", "content": [{"type": "input_image", "content": "data:image/png;base64,QUJD"}]},
        ]
        # A declared image part is a turn of its own: it prompts with empty text
        # and never falls back to the older "ask" prompt.
        self.assertEqual(classify_turn(messages, []), TurnAction(kind="prompt_user", text=""))
        self.assertEqual(latest_user_text(messages), "")
        snapshot = render_snapshot(messages, max_bytes=2048)
        self.assertNotIn("base64", snapshot)
        self.assertIn("ask", snapshot)

    def test_hidden_content_never_leaks_into_a_resolved_result(self) -> None:
        for content in ({"type": "thinking", "text": REASONING}, {"type": "image_url", "content": REASONING}):
            action = pending_tool_result([{"role": "tool", "tool_call_id": "call_1", "content": content}], ["call_1"])
            assert action is not None
            self.assertEqual(action.result, "")

    def test_self_referential_content_does_not_raise(self) -> None:
        cyclic: dict = {"role": "user"}
        cyclic["content"] = cyclic
        projected = canonicalize_messages([cyclic])
        self.assertEqual(projected[0].text, "")
        self.assertEqual(classify_turn([cyclic], []).kind, "recover")

    def test_scalar_and_nested_junk_never_raise(self) -> None:
        """Uncoercible scalars and nested containers stay canonical, never fatal."""
        deep: list = []
        for _ in range(5000):
            deep = [deep]
        for content in (10**5000, 3.5, True, deep, {"text": deep}):
            (projected,) = canonicalize_messages([{"role": "user", "content": content}])
            self.assertIsInstance(projected.text, str)
            self.assertIsInstance(projected.tool_calls, tuple)
        self.assertEqual(canonicalize_messages([{"role": "user", "content": 10**5000}])[0].text, "")

        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "function": {"name": deep, "arguments": deep}}],
            }
        ]
        (projected,) = canonicalize_messages(messages)
        self.assertIsInstance(projected.tool_calls, tuple)
        self.assertEqual(projected.tool_calls[0]["name"], "")
        self.assertIsInstance(projected.tool_calls[0]["arguments"], str)
        self.assertEqual(projected.tool_call_id, "")

    def test_deeply_nested_arguments_do_not_raise(self) -> None:
        deep = "[" * 5000 + "]" * 5000
        loop: list = []
        loop.append(loop)
        for arguments in (deep, loop, {"self": loop}, 3.5, object()):
            projected = canonicalize_messages(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "c", "function": {"name": "t", "arguments": arguments}}],
                    }
                ]
            )
            self.assertIsInstance(projected[0].tool_calls[0]["arguments"], str)
        self.assertEqual(classify_turn([], []).kind, "recover")


class StableCallIdTest(unittest.TestCase):
    def test_format_and_determinism(self) -> None:
        first = stable_call_id(3, "read_file", '{"path":"/x"}')
        second = stable_call_id(3, "read_file", '{"path":"/x"}')
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("call_"))
        self.assertEqual(len(first), len("call_") + 16)
        self.assertTrue(all(char in "0123456789abcdef" for char in first[len("call_") :]))

    def test_inputs_separate_ids(self) -> None:
        base = stable_call_id(0, "read_file", "{}")
        self.assertNotEqual(base, stable_call_id(1, "read_file", "{}"))
        self.assertNotEqual(base, stable_call_id(0, "write_file", "{}"))
        self.assertNotEqual(base, stable_call_id(0, "read_file", '{"a":1}'))

    def test_names_with_the_id_delimiter_get_no_routing_id(self) -> None:
        def generated(name: str, arguments: str) -> str:
            (projected,) = canonicalize_messages(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
                    }
                ]
            )
            return projected.tool_calls[0]["id"]

        # ``a|b`` + ``c`` and ``a`` + ``b|c`` hash the same bytes, so a name
        # carrying the delimiter gets no routing id; valid names keep the
        # specified format and the pair can no longer collide.
        self.assertEqual(generated("a|b", "c"), "")
        self.assertEqual(generated("a", "b|c"), stable_call_id(0, "a", "b|c"))
        self.assertNotEqual(generated("a", "b|c"), generated("a|b", "c"))
        self.assertEqual(generated("read_file", "{}"), stable_call_id(0, "read_file", "{}"))

    def test_non_utf8_input_gets_no_routing_id(self) -> None:
        """A lone surrogate is not the same call as a literal ``?``."""
        self.assertEqual(stable_call_id(0, "t", "\ud800"), "")
        self.assertEqual(stable_call_id(0, "\ud800", "{}"), "")
        self.assertTrue(stable_call_id(0, "t", "?").startswith("call_"))
        self.assertNotEqual(stable_call_id(0, "t", "\ud800"), stable_call_id(0, "t", "?"))
        self.assertEqual(stable_call_id(0, "t", "\ud800"), stable_call_id(0, "t", "\ud800"))

        def generated(arguments: str) -> str:
            (projected,) = canonicalize_messages(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"function": {"name": "t", "arguments": arguments}}],
                    }
                ]
            )
            return projected.tool_calls[0]["id"]

        self.assertEqual(generated("\ud800"), "")
        self.assertEqual(generated("?"), stable_call_id(0, "t", "?"))

    def test_weird_input_never_raises(self) -> None:
        self.assertTrue(stable_call_id(0, "t", "ünïcode") .startswith("call_"))
        self.assertTrue(stable_call_id("2", "t", "").startswith("call_"))  # type: ignore[arg-type]
        self.assertTrue(stable_call_id(None, "t", "").startswith("call_"))  # type: ignore[arg-type]


class ClassifyTurnTest(unittest.TestCase):
    def test_image_only_user_turn_is_a_boundary(self) -> None:
        """The newest user entry wins: an image-only turn never replays an old prompt."""
        messages = [
            {"role": "user", "content": "old prompt"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE_URL}}]},
        ]
        action = classify_turn(messages, [])
        self.assertEqual(action, TurnAction(kind="prompt_user", text=""))
        self.assertNotIn("old prompt", action.text)
        self.assertEqual(latest_user_text(messages), "")

        # The same shape with text is a normal prompt_user turn.
        messages[-1]["content"].append({"type": "text", "text": "what is in the picture"})
        self.assertEqual(
            classify_turn(messages, []),
            TurnAction(kind="prompt_user", text="what is in the picture"),
        )
        self.assertEqual(latest_user_text(messages), "what is in the picture")

    def test_new_user_turn_sends_only_the_latest_text(self) -> None:
        action = classify_turn(transcript(), [])
        self.assertEqual(action, TurnAction(kind="prompt_user", text="latest question about mars"))
        self.assertNotIn("earlier question about the moon", action.text)
        self.assertNotIn("an earlier answer", action.text)
        self.assertNotIn("You are Hermes.", action.text)
        self.assertNotIn("base64", action.text)

    def test_parked_tool_result_resolves_with_exact_result(self) -> None:
        action = classify_turn(tool_tail("call_7"), ["call_7"])
        self.assertEqual(action.kind, "resolve_tool")
        self.assertEqual(action.call_id, "call_7")
        self.assertEqual(action.result, "file body text")
        self.assertEqual(action.text, "")

    def test_tool_call_id_must_match_a_parked_id_exactly(self) -> None:
        for call_id in (" call_7 ", "call_7 ", "call_7\n", 7, 7.0, None, b"call_7", ""):
            message = {"role": "tool", "tool_call_id": call_id, "content": "file body text"}
            self.assertIsNone(pending_tool_result([message], ["call_7"]), f"tool_call_id={call_id!r}")
            self.assertEqual(classify_turn([message], ["call_7"]).kind, "recover", f"{call_id!r}")
        # Parked ids are never coerced either.
        self.assertIsNone(pending_tool_result([{"role": "tool", "tool_call_id": "7", "content": "x"}], [7]))

    def test_blank_user_with_stray_tool_calls_recovers(self) -> None:
        messages = transcript() + [
            {
                "role": "user",
                "content": "   ",
                "tool_calls": [{"id": "call_x", "function": {"name": "t", "arguments": "{}"}}],
            }
        ]
        action = classify_turn(messages, [])
        self.assertEqual(action.kind, "recover")
        self.assertEqual(action.text, "")
        self.assertNotIn("latest question about mars", action.text)

    def test_prompt_user_sends_the_tail_message_text_not_an_earlier_prompt(self) -> None:
        messages = transcript() + [{"role": "user", "content": "the newest ask"}, {"role": "tool", "content": "x"}]
        action = classify_turn(messages, [])
        self.assertEqual(action.kind, "recover")

    def test_unparked_tool_result_recovers(self) -> None:
        self.assertEqual(classify_turn(tool_tail("call_7"), ["call_other"]).kind, "recover")
        self.assertEqual(classify_turn(tool_tail("call_7"), []).kind, "recover")

    def test_tool_result_only_routes_when_it_is_the_last_message(self) -> None:
        messages = tool_tail("call_7") + [{"role": "user", "content": "and now?"}]
        action = classify_turn(messages, ["call_7"])
        self.assertEqual(action.kind, "prompt_user")
        self.assertEqual(action.text, "and now?")
        self.assertIsNone(pending_tool_result(messages, ["call_7"]))

    def test_assistant_tool_call_tail_recovers(self) -> None:
        messages = transcript() + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "function": {"name": "read_file", "arguments": "{}"}}],
            }
        ]
        self.assertEqual(classify_turn(messages, []).kind, "recover")

    def test_assistant_text_tail_recovers(self) -> None:
        self.assertEqual(classify_turn(transcript() + [{"role": "assistant", "content": "done"}], []).kind, "recover")

    def test_empty_and_system_only_recover(self) -> None:
        self.assertEqual(classify_turn([], []).kind, "recover")
        self.assertEqual(classify_turn([{"role": "system", "content": "sys"}], []).kind, "recover")
        self.assertEqual(classify_turn([{"role": "user", "content": "   "}], []).kind, "recover")
        self.assertEqual(latest_user_text([]), "")

    def test_malformed_messages_never_raise(self) -> None:
        self.assertEqual(classify_turn([None, {"role": "user"}], []) .kind, "recover")
        self.assertEqual(classify_turn([], None) .kind, "recover")  # type: ignore[arg-type]

    def test_pending_tool_result_content_shapes(self) -> None:
        parked = ["call_1"]
        shapes = [
            "plain text",
            [{"type": "text", "text": "part one"}, {"type": "image_url", "image_url": {"url": IMAGE_URL}}],
            {"text": "dict body"},
        ]
        for content in shapes:
            action = pending_tool_result([{"role": "tool", "tool_call_id": "call_1", "content": content}], parked)
            self.assertIsNotNone(action)
            assert action is not None
            self.assertEqual(action.kind, "resolve_tool")
            self.assertNotIn("base64", action.result)
        self.assertEqual(pending_tool_result([{"role": "tool", "tool_call_id": "call_1", "content": "plain text"}], parked).result, "plain text")


if __name__ == "__main__":
    unittest.main()
