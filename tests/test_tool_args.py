"""Argument hygiene for Hermes tools exposed over the MCP bridge."""

from __future__ import annotations

import unittest

from . import ROOT  # noqa: F401  # test bootstrap: registers agy_bridge_plugin

from agy_bridge_plugin.bridge.catalog import Catalog, MetaCall
from agy_bridge_plugin.bridge.tool_args import (
    missing_arguments_error,
    missing_tool_arguments,
    normalize_tool_arguments,
    render_tool_signature,
)


class NormalizeArgumentsTest(unittest.TestCase):
    def test_unambiguous_path_alias_is_renamed(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "offset": {"type": "integer"},
            },
        }
        args, renamed = normalize_tool_arguments(
            schema, {"path": "/tmp/x", "offset": 2}
        )
        self.assertEqual(args, {"file_path": "/tmp/x", "offset": 2})
        self.assertEqual(renamed, [("path", "file_path")])

    def test_target_already_present_keeps_both(self) -> None:
        schema = {"type": "object", "properties": {"file_path": {"type": "string"}}}
        args, renamed = normalize_tool_arguments(
            schema, {"file_path": "/a", "path": "/b"}
        )
        self.assertEqual(args, {"file_path": "/a", "path": "/b"})
        self.assertEqual(renamed, [])

    def test_ambiguous_alias_sources_are_not_guessed(self) -> None:
        schema = {"type": "object", "properties": {"file_path": {"type": "string"}}}
        args, renamed = normalize_tool_arguments(
            schema, {"path": "/a", "target_file": "/b"}
        )
        self.assertEqual(args, {"path": "/a", "target_file": "/b"})
        self.assertEqual(renamed, [])

    def test_schema_with_two_group_members_is_ambiguous(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "path": {"type": "string"},
            },
        }
        args, renamed = normalize_tool_arguments(schema, {"path": "/a"})
        self.assertEqual(args, {"path": "/a"})
        self.assertEqual(renamed, [])

    def test_required_key_is_never_renamed_away(self) -> None:
        schema = {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["path"],
        }
        args, renamed = normalize_tool_arguments(schema, {"path": "/tmp/x"})
        self.assertEqual(args, {"path": "/tmp/x"})
        self.assertEqual(renamed, [])
        self.assertEqual(missing_tool_arguments(schema, args), [])

    def test_non_string_value_is_not_renamed(self) -> None:
        schema = {"type": "object", "properties": {"file_path": {"type": "string"}}}
        args, renamed = normalize_tool_arguments(schema, {"path": 5})
        self.assertEqual(args, {"path": 5})
        self.assertEqual(renamed, [])

    def test_non_string_schema_property_is_not_renamed(self) -> None:
        schema = {"type": "object", "properties": {"file_path": {"type": "array"}}}
        args, renamed = normalize_tool_arguments(schema, {"path": "/a"})
        self.assertEqual(args, {"path": "/a"})
        self.assertEqual(renamed, [])

    def test_command_alias_is_renamed(self) -> None:
        schema = {"type": "object", "properties": {"command": {"type": "string"}}}
        args, renamed = normalize_tool_arguments(schema, {"CommandLine": "echo hi"})
        self.assertEqual(args, {"command": "echo hi"})
        self.assertEqual(renamed, [("CommandLine", "command")])

    def test_non_dict_args_become_empty(self) -> None:
        self.assertEqual(normalize_tool_arguments({}, "bad"), ({}, []))


class MissingArgumentsTest(unittest.TestCase):
    def test_missing_required_keys_are_reported_in_order(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["file_path", "limit"],
        }
        self.assertEqual(missing_tool_arguments(schema, {"limit": 2}), ["file_path"])
        self.assertEqual(missing_tool_arguments(schema, {}), ["file_path", "limit"])
        self.assertEqual(
            missing_tool_arguments(schema, {"file_path": "/a", "limit": None}),
            [],
            "a present null is Hermes' type-validation problem, not a missing key",
        )

    def test_duplicate_required_names_collapse(self) -> None:
        schema = {"required": ["x", "x"]}
        self.assertEqual(missing_tool_arguments(schema, {}), ["x"])

    def test_signature_renders_required_optional_enum_union_and_array(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["fast", "slow", "other", "a", "b", "c", "d"]},
                "target": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "files": {"type": "array", "items": {"type": "string"}},
                "flag": {"type": "boolean"},
            },
            "required": ["mode", "files"],
        }
        self.assertEqual(
            render_tool_signature("work", schema),
            "work(mode: fast|slow|other|a|b|c|..., files: string[], target?: string|integer, flag?: boolean)",
        )

    def test_signature_truncates_long_parameter_lists(self) -> None:
        properties = {f"p{index}": {"type": "string"} for index in range(20)}
        signature = render_tool_signature("many", {"properties": properties})
        self.assertTrue(signature.startswith("many(p0?: string"))
        self.assertTrue(signature.endswith(", ...)"))
        self.assertEqual(signature.count("p"), 12)

    def test_signature_handles_list_valued_types(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "note": {"type": ["string", "null"]},
                "malformed": {"type": {"not": "a string"}},
                "long_union": {"type": ["string", "integer", "boolean", "null", "number"]},
            },
            "required": ["note"],
        }
        self.assertEqual(
            render_tool_signature("write", schema),
            "write(note: string|null, malformed?: any, long_union?: string|integer|boolean|null|...)",
        )

    def test_missing_error_singular_and_plural(self) -> None:
        schema = {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
        }
        self.assertEqual(
            missing_arguments_error("read_file", schema, ["file_path"]),
            "missing required argument file_path for read_file(file_path: string)",
        )
        self.assertEqual(
            missing_arguments_error("read_file", schema, ["a", "b"]),
            "missing required arguments a, b for read_file(file_path: string)",
        )


class CatalogArgumentValidationTest(unittest.TestCase):
    def _catalog(self) -> Catalog:
        tool = {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                },
            },
        }
        return Catalog([tool], direct_names=("read_file",))

    def test_meta_call_normalizes_aliases(self) -> None:
        catalog = self._catalog()
        meta = catalog.parse_meta_call(
            "hermes_tool_call",
            {"name": "read_file", "arguments_json": '{"path": "/tmp/x"}'},
        )
        self.assertEqual(meta, MetaCall("read_file", {"file_path": "/tmp/x"}))

    def test_meta_call_missing_required_names_signature(self) -> None:
        catalog = self._catalog()
        with self.assertRaises(ValueError) as caught:
            catalog.parse_meta_call(
                "hermes_tool_call", {"name": "read_file", "arguments_json": "{}"}
            )
        self.assertIn("missing required argument file_path", str(caught.exception))
        self.assertIn("read_file(file_path: string)", str(caught.exception))

    def test_direct_call_prepare_normalizes_and_rejects_missing(self) -> None:
        catalog = self._catalog()
        self.assertEqual(
            catalog.prepare_call_arguments("read_file", {"path": "/tmp/x"}),
            {"file_path": "/tmp/x"},
        )
        with self.assertRaises(ValueError) as caught:
            catalog.prepare_call_arguments("read_file", {})
        self.assertIn("missing required argument file_path", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
