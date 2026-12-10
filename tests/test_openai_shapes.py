from __future__ import annotations

import json
import unittest

from . import PLUGIN  # noqa: F401 - loads the package as ``agy_bridge_plugin``

MODEL = "gemini-4-neon-high"
USAGE = {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}


class TextDeltaTest(unittest.TestCase):
    def test_exposes_paths_hermes_reads(self) -> None:
        from agy_bridge_plugin.openai_shapes import text_delta

        chunk = text_delta(MODEL, "hello")
        self.assertEqual(chunk.model, MODEL)
        self.assertIsNone(chunk.usage)
        choice = chunk.choices[0]
        self.assertEqual(choice.index, 0)
        self.assertIsNone(choice.finish_reason)
        self.assertEqual(choice.delta.role, "assistant")
        self.assertEqual(choice.delta.content, "hello")
        self.assertIsNone(choice.delta.tool_calls)

    def test_empty_text_is_still_a_content_delta(self) -> None:
        from agy_bridge_plugin.openai_shapes import text_delta

        self.assertEqual(text_delta(MODEL, "").choices[0].delta.content, "")


class ToolCallChunksTest(unittest.TestCase):
    def test_one_chunk_per_call(self) -> None:
        from agy_bridge_plugin.openai_shapes import tool_call_chunks

        chunks = tool_call_chunks(
            MODEL,
            [
                {"id": "call_1", "name": "read_file", "arguments": {"path": "/tmp/a b.txt"}},
                {"id": "call_2", "name": "shell", "arguments": '{"cmd":"ls"}'},
            ],
        )
        self.assertIsInstance(chunks, list)
        self.assertEqual(len(chunks), 2)

        first = chunks[0]
        self.assertEqual(first.model, MODEL)
        self.assertIsNone(first.usage)
        self.assertEqual(first.choices[0].finish_reason, "tool_calls")
        self.assertIsNone(first.choices[0].delta.content)
        call = first.choices[0].delta.tool_calls[0]
        self.assertEqual(call.index, 0)
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.type, "function")
        self.assertEqual(call.function.name, "read_file")
        self.assertEqual(json.loads(call.function.arguments), {"path": "/tmp/a b.txt"})

        second = chunks[1]
        self.assertIsNone(second.choices[0].finish_reason)
        self.assertIsNone(second.choices[0].delta.content)
        call = second.choices[0].delta.tool_calls[0]
        self.assertEqual(call.index, 1)
        self.assertEqual(call.id, "call_2")
        self.assertEqual(call.function.arguments, '{"cmd":"ls"}')

    def test_dict_arguments_are_compact_json_without_ascii_escapes(self) -> None:
        from agy_bridge_plugin.openai_shapes import tool_call_chunks

        call = tool_call_chunks(
            MODEL, [{"id": "call_1", "name": "write", "arguments": {"text": "héllo", "n": 2}}]
        )[0].choices[0].delta.tool_calls[0]
        self.assertEqual(call.function.arguments, '{"text":"héllo","n":2}')
        self.assertIn("héllo", call.function.arguments)

    def test_empty_calls_return_no_chunks(self) -> None:
        from agy_bridge_plugin.openai_shapes import tool_call_chunks

        self.assertEqual(tool_call_chunks(MODEL, []), [])


class FinishChunkTest(unittest.TestCase):
    def test_empty_delta_carries_the_finish_reason(self) -> None:
        from agy_bridge_plugin.openai_shapes import finish_chunk

        chunk = finish_chunk(MODEL, "length")
        self.assertEqual(chunk.model, MODEL)
        self.assertIsNone(chunk.usage)
        choice = chunk.choices[0]
        self.assertEqual(choice.index, 0)
        self.assertIsNone(choice.delta.content)
        self.assertIsNone(choice.delta.tool_calls)
        self.assertEqual(choice.finish_reason, "length")


class UsageChunkTest(unittest.TestCase):
    def test_choiceless_chunk_carries_usage_paths(self) -> None:
        from agy_bridge_plugin.openai_shapes import usage_chunk

        chunk = usage_chunk(
            MODEL,
            {
                **USAGE,
                "prompt_tokens_details": {"cached_tokens": 6, "cache_write_tokens": 2},
            },
        )
        self.assertEqual(chunk.model, MODEL)
        self.assertEqual(chunk.choices, [])
        self.assertEqual(chunk.usage.prompt_tokens, 10)
        self.assertEqual(chunk.usage.completion_tokens, 4)
        self.assertEqual(chunk.usage.total_tokens, 14)
        self.assertEqual(chunk.usage.prompt_tokens_details.cached_tokens, 6)
        self.assertEqual(chunk.usage.prompt_tokens_details.cache_write_tokens, 2)

    def test_missing_usage_fields_default_to_zero(self) -> None:
        from agy_bridge_plugin.openai_shapes import usage_chunk

        chunk = usage_chunk(MODEL, {})
        self.assertEqual(chunk.usage.prompt_tokens, 0)
        self.assertEqual(chunk.usage.completion_tokens, 0)
        self.assertEqual(chunk.usage.total_tokens, 0)
        self.assertEqual(chunk.usage.prompt_tokens_details.cached_tokens, 0)


class CompletionResponseTest(unittest.TestCase):
    def test_message_choice_usage_and_model(self) -> None:
        from agy_bridge_plugin.openai_shapes import completion_response

        response = completion_response(
            MODEL,
            "done",
            [{"id": "call_1", "name": "read_file", "arguments": {"path": "/tmp/a.txt"}}],
            USAGE,
            "tool_calls",
        )
        self.assertEqual(response.model, MODEL)
        self.assertEqual(response.usage.prompt_tokens, 10)
        self.assertEqual(response.usage.completion_tokens, 4)
        self.assertEqual(response.usage.total_tokens, 14)
        self.assertEqual(response.usage.prompt_tokens_details.cached_tokens, 0)
        choice = response.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        message = choice.message
        self.assertEqual(message.role, "assistant")
        self.assertEqual(message.content, "done")
        self.assertIsNone(message.reasoning_content)
        call = message.tool_calls[0]
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.type, "function")
        self.assertEqual(call.function.name, "read_file")
        self.assertEqual(json.loads(call.function.arguments), {"path": "/tmp/a.txt"})

    def test_no_tool_calls_is_none(self) -> None:
        from agy_bridge_plugin.openai_shapes import completion_response

        response = completion_response(MODEL, "done", None, USAGE, "stop")
        self.assertIsNone(response.choices[0].message.tool_calls)
        self.assertEqual(response.choices[0].finish_reason, "stop")

    def test_string_arguments_pass_through(self) -> None:
        from agy_bridge_plugin.openai_shapes import completion_response

        response = completion_response(
            MODEL,
            "",
            [{"id": "call_1", "name": "shell", "arguments": '{"cmd": "ls"}'}],
            USAGE,
            "tool_calls",
        )
        self.assertEqual(
            response.choices[0].message.tool_calls[0].function.arguments, '{"cmd": "ls"}'
        )


class HermesStreamSurfaceTest(unittest.TestCase):
    def test_every_chunk_exposes_the_fields_the_stream_loop_reads(self) -> None:
        from agy_bridge_plugin.openai_shapes import (
            finish_chunk,
            text_delta,
            tool_call_chunks,
            usage_chunk,
        )

        chunks = [
            text_delta(MODEL, "working"),
            *tool_call_chunks(MODEL, [{"id": "call_1", "name": "f", "arguments": {}}]),
            finish_chunk(MODEL, "tool_calls"),
            usage_chunk(MODEL, USAGE),
        ]
        for chunk in chunks:
            self.assertTrue(hasattr(chunk, "choices"))
            self.assertTrue(hasattr(chunk, "usage"))
            self.assertTrue(hasattr(chunk, "model"))
            if not chunk.choices:
                self.assertIsNotNone(chunk.usage)
                continue
            choice = chunk.choices[0]
            self.assertTrue(hasattr(choice, "index"))
            self.assertTrue(hasattr(choice, "delta"))
            self.assertTrue(hasattr(choice, "finish_reason"))
            self.assertTrue(hasattr(choice.delta, "content"))
            self.assertTrue(hasattr(choice.delta, "tool_calls"))
            for tool_call in choice.delta.tool_calls or ():
                self.assertTrue(hasattr(tool_call, "index"))
                self.assertTrue(hasattr(tool_call, "id"))
                self.assertTrue(hasattr(tool_call, "type"))
                self.assertTrue(hasattr(tool_call, "function"))
                self.assertTrue(hasattr(tool_call.function, "name"))
                self.assertTrue(hasattr(tool_call.function, "arguments"))
                self.assertIsInstance(tool_call.function.arguments, str)


if __name__ == "__main__":
    unittest.main()
