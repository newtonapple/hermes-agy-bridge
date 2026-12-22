"""Unit tests for the progressive tool catalog (Lane 1, `bridge/catalog.py`)."""

from __future__ import annotations

import dataclasses
import json
import unittest

from . import ROOT  # noqa: F401  # test bootstrap: registers agy_bridge_plugin

from agy_bridge_plugin.bridge.catalog import (
    INFO_MAX_ROWS,
    META_CALL,
    META_INFO,
    META_SEARCH,
    META_TOOL_NAMES,
    POLL_TOOL,
    SEARCH_LIMIT_DEFAULT,
    SEARCH_LIMIT_MAX,
    SEARCH_LIMIT_MIN,
    Catalog,
    MetaCall,
    ToolSpec,
)
from agy_bridge_plugin.config import DEFAULT_DIRECT_TOOLS

SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}}


def _tool(name: str, description: str | None = None, parameters: dict | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool" if description is None else description,
            "parameters": SCHEMA if parameters is None else parameters,
        },
    }


def _broken(name: str, description: str = "not a tool") -> dict:
    """An entry shaped like a tool but with the wrong ``type`` discriminator."""
    return {"type": "chat", "function": {"name": name, "description": description}}


TOOLS = [
    _tool("zulu_tool"),
    _tool("render_widget", "Render a widget for the user"),
    _tool("web_search", "Search the web"),
    _tool("read_file", "Read a file from disk"),
    _tool("alpha_tool"),
]

#: Hermes' own deferred-tool bridge, as it arrives in the OpenAI tools array.
HOST_DISCOVERY = [
    _tool("tool_search", "Search additional tools that are loaded on demand"),
    _tool("tool_describe", "Load the full JSON schemas for tools returned by tool_search"),
    _tool("tool_call", "Invoke deferred tools: calls is an array of {name, arguments}"),
]
#: A tool Hermes only knows behind the deferral bridge: never in the catalog.
DEFERRED_MCP = "connectors__notion__search_pages"


class ParseTest(unittest.TestCase):
    def test_malformed_entries_are_skipped(self) -> None:
        catalog = Catalog(
            [
                None,
                "render_widget",
                {},
                {"type": "function"},
                {"function": {"name": "no_type"}},
                {"type": None, "function": {"name": "null_type"}},
                {"type": "chat", "function": {"name": "chat_type"}},
                {"type": ["function"], "function": {"name": "list_type"}},
                {"type": "function"},
                {"function": {"name": 5}},
                {"function": {"name": "   "}},
                {"function": "no"},
                _tool("good_tool"),
            ]
        )
        self.assertEqual(catalog.all_names, ("good_tool",))
        self.assertEqual(catalog.direct_names, ())
        # A non-function entry is not a tool at all: it must not be callable.
        for name in ("no_type", "null_type", "chat_type", "list_type"):
            self.assertIsNone(catalog.resolve(name))
            with self.assertRaises(ValueError):
                catalog.parse_meta_call(META_CALL, {"name": name})

    def test_malformed_duplicate_cannot_shadow_a_valid_tool(self) -> None:
        # Deduplication keeps the first entry, so a malformed first spelling of
        # a name must not hide the real definition that follows it.
        catalog = Catalog([_broken("web_search"), _tool("web_search", "Search the web")],
                          direct_names=("web_search",))
        self.assertEqual(catalog.all_names, ("web_search",))
        self.assertEqual(catalog.resolve("web_search").description, "Search the web")
        self.assertEqual(catalog.search("web")[0]["description"], "Search the web")
        self.assertEqual(catalog.info(["web_search"])[0]["inputSchema"], SCHEMA)
        self.assertEqual(catalog.direct_names, ("web_search",))
        exposed = {entry["name"]: entry for entry in catalog.mcp_tools()}
        self.assertEqual(exposed["web_search"]["description"], "Search the web")
        meta = catalog.parse_meta_call(META_CALL, {"name": "web_search", "arguments_json": '{"q": 1}'})
        self.assertEqual(meta, MetaCall("web_search", {"q": 1}))

    def test_duplicates_keep_the_first_definition(self) -> None:
        catalog = Catalog([_tool("web_search", "first"), _tool("web_search", "second")])
        self.assertEqual(catalog.all_names, ("web_search",))
        self.assertEqual(catalog.resolve("web_search").description, "first")

    def test_missing_description_and_schema_get_defaults(self) -> None:
        catalog = Catalog([{"type": "function", "function": {"name": "bare"}}])
        spec = catalog.resolve("bare")
        self.assertEqual(spec.description, "")
        self.assertEqual(spec.input_schema, {"type": "object", "properties": {}})

    def test_a_json_schema_is_taken_verbatim(self) -> None:
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
        catalog = Catalog([_tool("with_schema", parameters=schema)])
        self.assertEqual(catalog.resolve("with_schema").input_schema, schema)

    def test_specs_are_frozen(self) -> None:
        spec = Catalog(TOOLS).resolve("web_search")
        self.assertIsInstance(spec, ToolSpec)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.name = "other"

    def test_empty_catalog_is_valid(self) -> None:
        catalog = Catalog([])
        self.assertEqual((catalog.all_names, catalog.direct_names), ((), ()))
        self.assertEqual(len(catalog.mcp_tools()), len(META_TOOL_NAMES) + 1)
        self.assertIn(POLL_TOOL, [entry["name"] for entry in catalog.mcp_tools()])


class DeferredProxyTest(unittest.TestCase):
    """Hermes' discovery tools ride the meta pair; MCP tools stay behind it."""

    def test_host_discovery_tools_are_deferred_but_searchable_and_callable(self) -> None:
        catalog = Catalog(TOOLS + HOST_DISCOVERY, direct_names=DEFAULT_DIRECT_TOOLS)
        self.assertEqual(catalog.direct_names, ("render_widget", "web_search"))
        listed = {entry["name"] for entry in catalog.mcp_tools()}
        for name in ("tool_search", "tool_describe", "tool_call"):
            self.assertNotIn(name, listed, "the host tools must not be eager")
            self.assertIn(name, catalog.all_names)
            self.assertIn(name, [row["name"] for row in catalog.search(name)])
            self.assertEqual(catalog.info([name])[0]["name"], name)
            meta = catalog.parse_meta_call(META_CALL, {"name": name, "arguments_json": "{}"})
            self.assertEqual(meta, MetaCall(name, {}))

    def test_a_deferred_mcp_tool_is_not_in_the_catalog(self) -> None:
        catalog = Catalog(TOOLS + HOST_DISCOVERY, direct_names=DEFAULT_DIRECT_TOOLS)
        self.assertNotIn(DEFERRED_MCP, catalog.all_names)
        self.assertIsNone(catalog.resolve(DEFERRED_MCP))
        self.assertEqual(catalog.search("notion pages"), [])


class DirectSetTest(unittest.TestCase):
    def test_documented_order_wins_over_tool_order(self) -> None:
        catalog = Catalog(TOOLS, direct_names=DEFAULT_DIRECT_TOOLS)
        self.assertEqual(catalog.direct_names, ("render_widget", "web_search"))

    def test_direct_names_are_kept_only_when_live(self) -> None:
        catalog = Catalog(TOOLS, direct_names=("nope", "read_file", "web_search"))
        self.assertEqual(catalog.direct_names, ("read_file", "web_search"))

    def test_default_direct_set_is_used_when_none_is_given(self) -> None:
        catalog = Catalog(list(TOOLS))
        self.assertEqual(
            catalog.direct_names,
            tuple(name for name in DEFAULT_DIRECT_TOOLS if name in catalog.all_names),
        )

    def test_repeated_direct_names_collapse(self) -> None:
        catalog = Catalog(TOOLS, direct_names=("web_search", "web_search"))
        self.assertEqual(catalog.direct_names, ("web_search",))


class VisibilityTest(unittest.TestCase):
    def test_all_names_are_sorted_and_reachable(self) -> None:
        catalog = Catalog(TOOLS, direct_names=("web_search",))
        self.assertEqual(catalog.all_names, tuple(sorted(spec["function"]["name"] for spec in TOOLS)))
        for name in catalog.all_names:
            self.assertEqual(catalog.resolve(name).name, name)

    def test_hidden_tools_are_invisible_everywhere(self) -> None:
        catalog = Catalog(
            TOOLS + [_tool("agy_doctor")],
            direct_names=("web_search", "render_widget"),
            hidden=("web_search", "agy_doctor"),
        )
        self.assertNotIn("web_search", catalog.all_names)
        self.assertNotIn("agy_doctor", catalog.all_names)
        self.assertEqual(catalog.resolve("web_search"), None)
        self.assertEqual(catalog.info(["web_search", "agy_doctor"]), [])
        self.assertEqual([row["name"] for row in catalog.search("web")], [])
        exposed = [entry["name"] for entry in catalog.mcp_tools()]
        self.assertNotIn("web_search", exposed)
        self.assertNotIn("agy_doctor", exposed)
        self.assertEqual(catalog.direct_names, ("render_widget",))
        with self.assertRaises(ValueError):
            catalog.parse_meta_call(META_CALL, {"name": "agy_doctor"})

    def test_meta_names_are_bridge_owned_never_live_tools(self) -> None:
        catalog = Catalog(TOOLS + [_tool("hermes_tool_search", "a Hermes tool")])
        self.assertNotIn("hermes_tool_search", catalog.all_names)
        rows = [entry for entry in catalog.mcp_tools() if entry["name"] == META_SEARCH]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["inputSchema"]["properties"]["query"]["type"], "string")
        with self.assertRaises(ValueError):
            catalog.parse_meta_call(META_CALL, {"name": "hermes_tool_search"})

    def test_meta_names_are_the_documented_three(self) -> None:
        catalog = Catalog(TOOLS)
        self.assertEqual(catalog.meta_names, (META_SEARCH, META_INFO, META_CALL))
        self.assertEqual(META_TOOL_NAMES, ("hermes_tool_search", "hermes_tool_info", "hermes_tool_call"))


class McpToolsTest(unittest.TestCase):
    def test_payload_is_direct_plus_bridge_tools(self) -> None:
        catalog = Catalog(TOOLS, direct_names=("web_search", "read_file"))
        self.assertEqual(
            [entry["name"] for entry in catalog.mcp_tools()],
            ["web_search", "read_file", META_SEARCH, META_INFO, META_CALL, POLL_TOOL],
        )

    def test_entries_have_the_mcp_shape(self) -> None:
        rows = Catalog(TOOLS, direct_names=("web_search",)).mcp_tools()
        for entry in rows:
            expected = {"name", "description", "inputSchema"}
            if entry["name"] == "web_search":
                expected.add("_meta")
            self.assertEqual(set(entry), expected)
            self.assertTrue(entry["description"])
            self.assertEqual(entry["inputSchema"]["type"], "object")

    def test_direct_tools_are_always_loaded_and_meta_tools_stay_lazy(self) -> None:
        rows = {entry["name"]: entry for entry in Catalog(TOOLS, direct_names=("web_search", "read_file")).mcp_tools()}
        for name in ("web_search", "read_file"):
            self.assertEqual(rows[name]["_meta"], {"antigravity/alwaysLoad": True})
        for name in (*META_TOOL_NAMES, POLL_TOOL):
            self.assertNotIn("_meta", rows[name])

    def test_meta_schemas_are_explicit_and_strict(self) -> None:
        entries = {entry["name"]: entry["inputSchema"] for entry in Catalog(TOOLS).mcp_tools()}
        self.assertEqual(entries[META_SEARCH]["required"], ["query"])
        self.assertEqual(entries[META_SEARCH]["properties"]["limit"]["maximum"], SEARCH_LIMIT_MAX)
        self.assertEqual(entries[META_INFO]["required"], ["names"])
        self.assertEqual(entries[META_INFO]["properties"]["names"]["items"], {"type": "string"})
        self.assertEqual(entries[META_CALL]["required"], ["name"])
        self.assertEqual(entries[META_CALL]["properties"]["arguments_json"]["type"], "string")
        self.assertEqual(entries[POLL_TOOL]["required"], ["callId"])
        self.assertEqual(entries[POLL_TOOL]["properties"]["callId"]["type"], "string")
        for name in (*META_TOOL_NAMES, POLL_TOOL):
            self.assertIs(entries[name]["additionalProperties"], False)

    def test_poll_tool_is_bridge_owned_never_a_live_tool(self) -> None:
        catalog = Catalog(TOOLS + [_tool(POLL_TOOL, "a Hermes tool with the same name")])
        self.assertNotIn(POLL_TOOL, catalog.all_names)
        self.assertIsNone(catalog.resolve(POLL_TOOL))
        rows = [entry for entry in catalog.mcp_tools() if entry["name"] == POLL_TOOL]
        self.assertEqual(len(rows), 1)
        self.assertIn("STILL RUNNING", rows[0]["description"])
        with self.assertRaises(ValueError) as caught:
            catalog.parse_meta_call(META_CALL, {"name": POLL_TOOL})
        message = str(caught.exception)
        self.assertIn(f"{POLL_TOOL} is a bridge tool", message)
        self.assertIn("call_mcp_tool", message)
        self.assertNotIn("hermes_tool_search", message, "the poll tool is not searchable")

    def test_payload_is_a_fresh_copy(self) -> None:
        catalog = Catalog(TOOLS, direct_names=("web_search",))
        first = catalog.mcp_tools()
        first[0]["inputSchema"]["properties"]["injected"] = {"type": "string"}
        first[0]["description"] = "clobbered"
        second = catalog.mcp_tools()
        self.assertEqual(second[0]["description"], "Search the web")
        self.assertEqual(second[0]["inputSchema"], SCHEMA)


class SearchTest(unittest.TestCase):
    def test_rows_carry_only_name_and_description(self) -> None:
        rows = Catalog(TOOLS).search("web")
        self.assertEqual([row["name"] for row in rows], ["web_search"])
        self.assertEqual(set(rows[0]), {"name", "description"})
        self.assertEqual(rows[0]["description"], "Search the web")

    def test_description_matches_and_multiword_queries(self) -> None:
        catalog = Catalog(TOOLS)
        self.assertEqual([row["name"] for row in catalog.search("file from disk")], ["read_file"])
        self.assertEqual([row["name"] for row in catalog.search("WEB")], ["web_search"])
        self.assertEqual(catalog.search("nothing matches this"), [])

    def test_empty_query_lists_every_tool(self) -> None:
        catalog = Catalog(TOOLS)
        self.assertEqual([row["name"] for row in catalog.search("")], list(catalog.all_names))

    def test_limit_is_clamped(self) -> None:
        many = [_tool(f"tool_{index:03d}") for index in range(SEARCH_LIMIT_MAX + 10)]
        catalog = Catalog(many)
        self.assertEqual(len(catalog.search("")), SEARCH_LIMIT_DEFAULT)
        self.assertEqual(len(catalog.search("", limit=0)), SEARCH_LIMIT_MIN)
        self.assertEqual(len(catalog.search("", limit=-5)), SEARCH_LIMIT_MIN)
        self.assertEqual(len(catalog.search("", limit=SEARCH_LIMIT_MAX + 400)), SEARCH_LIMIT_MAX)
        self.assertEqual(len(catalog.search("", limit=7)), 7)

    def test_non_numeric_limit_falls_back_to_default(self) -> None:
        many = [_tool(f"tool_{index:03d}") for index in range(SEARCH_LIMIT_MAX + 10)]
        self.assertEqual(len(Catalog(many).search("", limit="nope")), SEARCH_LIMIT_DEFAULT)

    def test_meta_tools_are_not_searchable(self) -> None:
        self.assertEqual(Catalog(TOOLS).search("hermes_tool"), [])

    def test_no_match_text_keeps_the_rows_and_adds_the_proxy_hint(self) -> None:
        catalog = Catalog(TOOLS + HOST_DISCOVERY)
        text = catalog.search_result_text("notion pages")
        first, separator, hint = text.partition("\n\n")
        self.assertEqual(separator, "\n\n")
        self.assertEqual(json.loads(first), [])
        self.assertIn('"name": "tool_search"', hint)
        self.assertIn('"arguments_json": "{\\"queries\\": [\\"notion pages\\"]}"', hint)
        self.assertIn("hermes_tool_call", hint)
        self.assertIn("tool_describe", hint)
        self.assertIn("tool_call", hint)
        self.assertIn("not conclude", hint)
        # The hinted call is one the same catalog accepts.
        meta = catalog.parse_meta_call(
            META_CALL,
            {"name": "tool_search", "arguments_json": json.dumps({"queries": ["notion pages"]})},
        )
        self.assertEqual(meta.target, "tool_search")
        self.assertEqual(meta.arguments, {"queries": ["notion pages"]})

    def test_no_match_text_without_the_proxy_is_plain_json(self) -> None:
        # No tool_search in the catalog means the hinted call would be rejected
        # as an unknown Hermes tool, so the answer stays a plain empty list.
        self.assertEqual(Catalog(TOOLS).search_result_text("notion pages"), "[]")
        self.assertEqual(Catalog([]).search_result_text(""), "[]")

    def test_matching_search_text_is_plain_json_rows(self) -> None:
        catalog = Catalog(TOOLS)
        self.assertEqual(json.loads(catalog.search_result_text("web")), catalog.search("web"))


class InfoTest(unittest.TestCase):
    def test_rows_carry_the_full_schema(self) -> None:
        rows = Catalog(TOOLS).info(["web_search", "read_file"])
        self.assertEqual([row["name"] for row in rows], ["web_search", "read_file"])
        self.assertEqual(set(rows[0]), {"name", "description", "inputSchema"})
        self.assertEqual(rows[0]["inputSchema"], SCHEMA)

    def test_unknown_names_are_skipped(self) -> None:
        self.assertEqual(Catalog(TOOLS).info(["web_search", "ghost"]), [
            {
                "name": "web_search",
                "description": "Search the web",
                "inputSchema": SCHEMA,
            }
        ])
        self.assertEqual(Catalog(TOOLS).info([]), [])
        self.assertEqual(Catalog(TOOLS).info(None), [])

    def test_row_cap_is_enforced(self) -> None:
        many = [_tool(f"tool_{index:03d}") for index in range(INFO_MAX_ROWS + 10)]
        catalog = Catalog(many)
        names = list(catalog.all_names)
        self.assertEqual(len(catalog.info(names)), INFO_MAX_ROWS)
        self.assertEqual([row["name"] for row in catalog.info(names)], names[:INFO_MAX_ROWS])

    def test_duplicate_names_are_collapsed(self) -> None:
        rows = Catalog(TOOLS).info(["web_search", "web_search", "web_search"])
        self.assertEqual(len(rows), 1)


class ParseMetaCallTest(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = Catalog(TOOLS, direct_names=("web_search",))

    def test_call_with_json_string_arguments(self) -> None:
        meta = self.catalog.parse_meta_call(META_CALL, {"name": "web_search", "arguments_json": '{"query": "agi"}'})
        self.assertEqual(meta, MetaCall("web_search", {"query": "agi"}))

    def test_call_with_object_arguments(self) -> None:
        meta = self.catalog.parse_meta_call(META_CALL, {"name": "read_file", "arguments_json": {"path": "/tmp/x"}})
        self.assertEqual(meta.target, "read_file")
        self.assertEqual(meta.arguments, {"path": "/tmp/x"})

    def test_call_without_arguments_is_empty(self) -> None:
        # Only an omitted or empty arguments object means "no arguments": the
        # tool's own schema decides whether that is runnable.
        for value in (None, {}, "{}"):
            meta = self.catalog.parse_meta_call(META_CALL, {"name": "alpha_tool", "arguments_json": value})
            self.assertEqual(meta, MetaCall("alpha_tool", {}))

    def test_blank_arguments_json_is_rejected(self) -> None:
        # A supplied blank value is the model failing to encode arguments, not a
        # request to run the tool with none: parking it would surprise Hermes.
        for value in ("", "   ", "\n\t"):
            with self.assertRaises(ValueError) as caught:
                self.catalog.parse_meta_call(META_CALL, {"name": "web_search", "arguments_json": value})
            self.assertIn("arguments_json", str(caught.exception))

    def test_deeply_nested_arguments_json_is_a_value_error(self) -> None:
        # The decoder raises RecursionError on nesting this deep; the caller
        # must see the ValueError that turns into an isError result.
        nested = "[" * 200000 + "]" * 200000
        with self.assertRaises(ValueError) as caught:
            self.catalog.parse_meta_call(META_CALL, {"name": "web_search", "arguments_json": nested})
        self.assertIn("nested too deeply", str(caught.exception))

    def test_deeply_nested_arguments_json_does_not_recurse(self) -> None:
        nested = "[" * 200000 + "]" * 200000
        try:
            self.catalog.parse_meta_call(META_CALL, {"name": "web_search", "arguments_json": nested})
        except RecursionError:  # pragma: no cover - the guard is the contract
            self.fail("a nested arguments_json must not escape as RecursionError")
        except ValueError:
            pass

    def test_hidden_tools_cannot_be_called(self) -> None:
        catalog = Catalog(TOOLS, hidden=("read_file",))
        with self.assertRaises(ValueError):
            catalog.parse_meta_call(META_CALL, {"name": "read_file"})

    def test_meta_tools_cannot_be_called(self) -> None:
        with self.assertRaises(ValueError) as caught:
            self.catalog.parse_meta_call(META_CALL, {"name": "hermes_tool_call"})
        self.assertIn("meta tool", str(caught.exception))

    def test_unknown_target_is_an_error(self) -> None:
        with self.assertRaises(ValueError) as caught:
            self.catalog.parse_meta_call(META_CALL, {"name": "ghost_tool"})
        self.assertIn("ghost_tool", str(caught.exception))

    def test_missing_target_is_an_error(self) -> None:
        for arguments in ({}, {"name": ""}, {"name": 7}, {"name": None}):
            with self.assertRaises(ValueError):
                self.catalog.parse_meta_call(META_CALL, arguments)

    def test_malformed_arguments_are_errors(self) -> None:
        for value in ('{"query": ', "not json", "[1,2]", '"text"', "5"):
            with self.assertRaises(ValueError):
                self.catalog.parse_meta_call(META_CALL, {"name": "web_search", "arguments_json": value})

    def test_arguments_json_is_json_decoded(self) -> None:
        meta = self.catalog.parse_meta_call(
            META_CALL,
            {"name": "render_widget", "arguments_json": json.dumps({"source": 'root = Text("x")', "n": 3})},
        )
        self.assertEqual(meta.arguments, {"source": 'root = Text("x")', "n": 3})

    def test_search_and_info_target_the_meta_tool(self) -> None:
        search = self.catalog.parse_meta_call(META_SEARCH, {"query": "file", "limit": 5})
        self.assertEqual(search, MetaCall(META_SEARCH, {"query": "file", "limit": 5}))
        info = self.catalog.parse_meta_call(META_INFO, {"names": ["web_search"]})
        self.assertEqual(info, MetaCall(META_INFO, {"names": ["web_search"]}))

    def test_info_accepts_a_single_name(self) -> None:
        self.assertEqual(
            self.catalog.parse_meta_call(META_INFO, {"names": "web_search"}).arguments,
            {"names": ["web_search"]},
        )

    def test_info_rejects_non_list_names(self) -> None:
        for arguments in ({}, {"names": 5}, {"names": {"a": 1}}):
            with self.assertRaises(ValueError):
                self.catalog.parse_meta_call(META_INFO, arguments)

    def test_non_meta_tool_names_are_rejected(self) -> None:
        for name in ("render_widget", "tools/call", ""):
            with self.assertRaises(ValueError):
                self.catalog.parse_meta_call(name, {"query": "x"})

    def test_non_dict_arguments_are_rejected(self) -> None:
        for arguments in (None, "web_search", 5):
            with self.assertRaises(ValueError):
                self.catalog.parse_meta_call(META_CALL, arguments)


if __name__ == "__main__":
    unittest.main()


class ReservedPrefixAndInfoLimitTest(unittest.TestCase):
    def test_reserved_bridge_prefix_is_never_callable(self) -> None:
        catalog = Catalog([_tool("hermes_tool_evil"), _tool("read_file")])
        self.assertNotIn("hermes_tool_evil", catalog.all_names)
        self.assertIsNone(catalog.resolve("hermes_tool_evil"))
        with self.assertRaises(ValueError):
            catalog.parse_meta_call(
                META_CALL,
                {"name": "hermes_tool_evil", "arguments_json": "{}"},
            )

    def test_info_limits_requested_names_not_returned_rows(self) -> None:
        catalog = Catalog([_tool(f"tool_{index}") for index in range(25)])
        missing = [f"missing_{index}" for index in range(INFO_MAX_ROWS)]
        self.assertEqual(catalog.info(missing + ["tool_24"]), [])
        self.assertEqual(len(catalog.info([f"tool_{index}" for index in range(25)])), INFO_MAX_ROWS)
