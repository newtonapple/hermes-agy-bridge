"""Bounded recovery snapshots for a missing native session."""

from __future__ import annotations

import unittest

from . import ROOT  # noqa: F401 - test bootstrap (imports the plugin package)

from agy_bridge_plugin.history.snapshots import (
    DEFAULT_MAX_BYTES,
    TRUNCATION_MARKER,
    render_snapshot,
)

IMAGE_URL = "data:image/png;base64," + "QUJD" * 200
REASONING = "hidden-chain-of-thought-must-not-leak"
SECRET_IMAGE_TOKEN = "QUJD" * 200


def long_transcript(turns: int = 120) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "You are Hermes. " + "policy " * 60}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"question {index}: " + "old context " * 40})
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{index}",
                        "function": {"name": "read_file", "arguments": f'{{"path": "/repo/file_{index}.py"}}'},
                    }
                ],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": f"call_{index}", "name": "read_file", "content": "body " * 60}
        )
        messages.append({"role": "assistant", "content": f"answer {index}: " + "summary " * 40})
    return messages


class RecoverySnapshotTest(unittest.TestCase):
    def test_many_messages_stay_under_the_default_budget(self) -> None:
        snapshot = render_snapshot(long_transcript())
        self.assertTrue(snapshot.startswith("<HISTORY"))
        self.assertLessEqual(len(snapshot.encode("utf-8")), DEFAULT_MAX_BYTES)
        self.assertTrue(snapshot.endswith("</HISTORY>"))

    def test_chronological_and_names_the_tools(self) -> None:
        messages = [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "first ask"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path": "/x"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "the file body"},
            {"role": "assistant", "content": "final answer"},
        ]
        snapshot = render_snapshot(messages, max_bytes=8192)
        self.assertIn('role="system"', snapshot)
        self.assertIn("first ask", snapshot)
        self.assertIn('name="read_file"', snapshot)
        self.assertIn("the file body", snapshot)
        self.assertIn("final answer", snapshot)
        self.assertLess(snapshot.index("first ask"), snapshot.index("final answer"))
        self.assertLess(snapshot.index("the file body"), snapshot.index("final answer"))

    def test_newest_content_survives_a_tight_budget(self) -> None:
        messages = long_transcript(40) + [{"role": "user", "content": "NEWEST-QUESTION-MARKER"}]
        snapshot = render_snapshot(messages, max_bytes=600)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 600)
        self.assertTrue(snapshot.startswith("<HISTORY"))
        self.assertIn("NEWEST-QUESTION-MARKER", snapshot)
        self.assertIn("[truncated]", snapshot)
        self.assertNotIn("question 0:", snapshot)

    def test_oversized_newest_entry_is_truncated_not_dropped(self) -> None:
        messages = [{"role": "user", "content": "HEAD-MARKER " + "tail " * 5000}]
        snapshot = render_snapshot(messages, max_bytes=400)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 400)
        self.assertIn("HEAD-MARKER", snapshot)
        self.assertIn("[truncated]", snapshot)

    def test_tiny_budgets_stay_valid_and_bounded(self) -> None:
        messages = long_transcript(5)
        for budget in (1, 4, 8, 9, 12, 19, 20, 21, 32, 64, 128, 256):
            snapshot = render_snapshot(messages, max_bytes=budget)
            self.assertLessEqual(len(snapshot.encode("utf-8")), budget, f"budget={budget}")
            self.assertTrue(snapshot, f"budget={budget}")
            if budget >= len("<HISTORY"):
                self.assertTrue(snapshot.startswith("<HISTORY"), f"budget={budget}: {snapshot!r}")
        self.assertEqual(render_snapshot(messages, max_bytes=0), "")
        self.assertEqual(render_snapshot(messages, max_bytes=-5), "")

    def test_no_image_reasoning_or_oversized_json_leakage(self) -> None:
        messages = long_transcript(3) + [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look at this picture"},
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                ],
                "reasoning_content": REASONING,
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c9", "function": {"name": "search", "arguments": '{"blob": "' + "z" * 40000 + '"}'}}
                ],
            },
        ]
        snapshot = render_snapshot(messages, max_bytes=4096)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 4096)
        self.assertNotIn(SECRET_IMAGE_TOKEN, snapshot)
        self.assertNotIn("image_url", snapshot)
        self.assertNotIn("base64", snapshot)
        self.assertNotIn(REASONING, snapshot)
        self.assertNotIn("z" * 40000, snapshot)
        self.assertIn("look at this picture", snapshot)

    def test_typed_non_text_blocks_never_reach_the_snapshot(self) -> None:
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "visible ask"}]},
            {"role": "assistant", "content": [{"type": "reasoning_text", "text": REASONING}]},
            {"role": "user", "content": [{"type": "input_image", "content": "data:image/png;base64,QUJD"}]},
            {"role": "assistant", "content": [{"type": "thinking", "text": REASONING}]},
        ]
        snapshot = render_snapshot(messages, max_bytes=2048)
        self.assertNotIn(SECRET_IMAGE_TOKEN, snapshot)
        self.assertNotIn("base64", snapshot)
        self.assertNotIn(REASONING, snapshot)
        self.assertIn("visible ask", snapshot)

    def test_malformed_tool_calls_render_as_bounded_text(self) -> None:
        deep: list = []
        for _ in range(5000):
            deep = [deep]
        messages = [
            {"role": "user", "content": 10**5000},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "function": {"name": deep, "arguments": deep}}],
            },
        ]
        for budget in (32, 64, 512, DEFAULT_MAX_BYTES):
            snapshot = render_snapshot(messages, max_bytes=budget)
            self.assertLessEqual(len(snapshot.encode("utf-8")), budget, f"budget={budget}")
            self.assertTrue(snapshot.startswith("<HISTORY"), f"budget={budget}")

    def test_empty_input_is_still_a_bounded_history_tag(self) -> None:
        snapshot = render_snapshot([])
        self.assertTrue(snapshot.startswith("<HISTORY"))
        self.assertTrue(snapshot.endswith("</HISTORY>"))
        self.assertLessEqual(len(snapshot.encode("utf-8")), DEFAULT_MAX_BYTES)

    def test_deterministic(self) -> None:
        messages = long_transcript(10)
        self.assertEqual(render_snapshot(messages, max_bytes=1000), render_snapshot(messages, max_bytes=1000))
        self.assertEqual(render_snapshot(messages), render_snapshot(list(messages)))

    def test_malformed_input_never_raises(self) -> None:
        for messages in (None, [], [None], [{"role": "user"}], [{"role": "tool", "content": {"image": "x"}}]):
            snapshot = render_snapshot(messages, max_bytes=512)  # type: ignore[arg-type]
            self.assertLessEqual(len(snapshot.encode("utf-8")), 512)
            self.assertTrue(snapshot.startswith("<HISTORY"))

    def test_directive_lines_survive_verbatim(self) -> None:
        messages = [{"role": "tool", "tool_call_id": "c1", "name": "preview", "content": "::preview{path:/x.html}\nMEDIA:/x.html"}]
        snapshot = render_snapshot(messages, max_bytes=2048)
        self.assertIn("::preview{path:/x.html}", snapshot)
        self.assertIn("MEDIA:/x.html", snapshot)

    def test_frame_is_budgeted_before_anything_is_truncated(self) -> None:
        messages = [{"role": "user", "content": "hello"}]
        snapshot = render_snapshot(messages, max_bytes=58)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 58)
        self.assertTrue(snapshot.startswith("<HISTORY"))
        self.assertTrue(snapshot.endswith("</HISTORY>"))
        self.assertIn("hello", snapshot)
        self.assertNotIn(TRUNCATION_MARKER, snapshot)

    def test_a_complete_frame_beats_a_truncated_tag(self) -> None:
        for budget in (19, 20, 21):
            snapshot = render_snapshot([{"role": "user", "content": "hello"}], max_bytes=budget)
            self.assertLessEqual(len(snapshot.encode("utf-8")), budget, f"budget={budget}")
            self.assertTrue(snapshot.endswith("</HISTORY>"), f"budget={budget}: {snapshot!r}")
            self.assertTrue(snapshot.startswith("<HISTORY"), f"budget={budget}")

    def test_metadata_never_displaces_the_newest_text(self) -> None:
        """Marker and rich header are optional: they never cost the newest message."""
        messages = [{"role": "user", "content": "older question"}, {"role": "user", "content": "hello"}]
        for budget in (58, 63, 64, 65, 96, 128, DEFAULT_MAX_BYTES):
            snapshot = render_snapshot(messages, max_bytes=budget)
            self.assertLessEqual(len(snapshot.encode("utf-8")), budget, f"budget={budget}")
            self.assertIn("hello", snapshot, f"budget={budget}: {snapshot!r}")
        # The marker only appears alongside content that already fitted.
        snapshot = render_snapshot(messages, max_bytes=64)
        self.assertIn(TRUNCATION_MARKER, snapshot)
        self.assertIn("hello", snapshot)

    def test_the_marker_sits_on_its_own_line(self) -> None:
        messages = [{"role": "user", "content": "MEDIA:/x\n" + "B" * 100}]
        snapshot = render_snapshot(messages, max_bytes=61)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 61)
        self.assertIn("MEDIA:/x", snapshot.splitlines())
        self.assertIn(TRUNCATION_MARKER, snapshot.splitlines())
        self.assertNotIn("MEDIA:/x\u2026", snapshot)
        self.assertNotIn("MEDIA:/x" + TRUNCATION_MARKER, snapshot)

    def test_no_marker_when_everything_fits(self) -> None:
        messages = long_transcript(2)
        snapshot = render_snapshot(messages, max_bytes=DEFAULT_MAX_BYTES)
        self.assertNotIn(TRUNCATION_MARKER, snapshot)

    def test_lone_surrogates_stay_encodable(self) -> None:
        messages = [{"role": "user", "content": "prefix \ud800 suffix"}]
        for budget in (24, 64, 128, DEFAULT_MAX_BYTES):
            snapshot = render_snapshot(messages, max_bytes=budget)
            self.assertLessEqual(len(snapshot.encode("utf-8")), budget, f"budget={budget}")
        long_message = [{"role": "tool", "tool_call_id": "c", "name": "n", "content": "\ud800" * 4000}]
        snapshot = render_snapshot(long_message, max_bytes=300)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 300)

    def test_directive_trailing_whitespace_is_preserved(self) -> None:
        messages = [{"role": "user", "content": "heading\nMEDIA:/tmp/file \n"}]
        snapshot = render_snapshot(messages, max_bytes=2048)
        self.assertIn("MEDIA:/tmp/file \n", snapshot)

    def test_directive_lines_are_omitted_whole_when_they_cannot_fit(self) -> None:
        content = "A" * 40 + "\n" + "MEDIA:" + "z" * 200
        messages = [{"role": "tool", "tool_call_id": "c1", "name": "export", "content": content}]
        snapshot = render_snapshot(messages, max_bytes=81)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 81)
        self.assertNotIn("MEDIA:", snapshot)

    def test_directive_is_kept_whole_when_it_fits(self) -> None:
        content = "MEDIA:/x.html\n" + "B" * 400
        messages = [{"role": "tool", "tool_call_id": "c", "name": "n", "content": content}]
        snapshot = render_snapshot(messages, max_bytes=120)
        self.assertLessEqual(len(snapshot.encode("utf-8")), 120)
        self.assertIn("MEDIA:/x.html", snapshot)


if __name__ == "__main__":
    unittest.main()
