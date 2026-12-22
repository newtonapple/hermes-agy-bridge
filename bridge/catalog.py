"""Progressive tool catalog: the MCP view of the live Hermes tool list.

Agy only ever sees a small fixed *direct* set plus three meta tools; every
other Hermes tool is reachable through ``hermes_tool_search`` →
``hermes_tool_info`` → ``hermes_tool_call``. That keeps the advertised tool
list stable for the whole session while the Hermes tool set changes under it.

The catalog is rebuilt from the OpenAI ``tools`` array on every Hermes request,
so it only parses and indexes: it never executes anything and never raises.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..config import DEFAULT_DIRECT_TOOLS
from .tool_args import missing_arguments_error, missing_tool_arguments, normalize_tool_arguments

#: The bridge's own meta tools. These names are bridge-owned: a Hermes tool
#: that happens to use one of them is hidden so the meta implementation wins.
META_SEARCH = "hermes_tool_search"
META_INFO = "hermes_tool_info"
META_CALL = "hermes_tool_call"
META_TOOL_NAMES: tuple[str, ...] = (META_SEARCH, META_INFO, META_CALL)

#: The bridge-owned poll tool. It is advertised by the MCP server itself and the
#: server answers it; it is never parked as a Hermes tool.
POLL_TOOL = "bridge_poll_result"

#: ``hermes_tool_search`` row cap; the request limit is clamped into this.
SEARCH_LIMIT_DEFAULT = 20
SEARCH_LIMIT_MIN = 1
SEARCH_LIMIT_MAX = 50
#: ``hermes_tool_info`` names per call.
INFO_MAX_ROWS = 20

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


@dataclass(frozen=True)
class ToolSpec:
    """One live Hermes tool in MCP shape."""

    name: str
    description: str
    input_schema: dict

    def mcp_entry(self) -> dict:
        """The ``tools/list`` entry for this tool (a fresh copy per call)."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": _copy(self.input_schema),
        }


@dataclass(frozen=True)
class MetaCall:
    """A validated meta-tool request: what to run, with what arguments."""

    target: str
    arguments: dict = field(default_factory=dict)


def _copy(value: dict) -> dict:
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError):
        # Non-JSON-safe schema fragments (rare) still must not break a reply.
        return dict(_EMPTY_SCHEMA)


def _schema(value: Any) -> dict:
    if isinstance(value, dict) and value:
        return value
    return dict(_EMPTY_SCHEMA)


def _spec(entry: Any) -> ToolSpec | None:
    """One OpenAI tool dict → ToolSpec, or ``None`` when malformed."""
    if not isinstance(entry, dict):
        return None
    # The ``type`` discriminator is part of the contract: an entry that is not
    # a function must not become a callable tool, and must not shadow the real
    # definition of a tool that arrives later with the same name.
    if entry.get("type") != "function":
        return None
    function = entry.get("function")
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    if not isinstance(name, str):
        return None
    name = name.strip()
    if not name:
        return None
    description = function.get("description")
    return ToolSpec(
        name=name,
        description=description if isinstance(description, str) else "",
        input_schema=_schema(function.get("parameters")),
    )


def _clamp_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return SEARCH_LIMIT_DEFAULT
    return max(SEARCH_LIMIT_MIN, min(SEARCH_LIMIT_MAX, limit))


_META_TOOLS: dict[str, tuple[str, dict]] = {
    META_SEARCH: (
        "Search every Hermes tool that is not already in your tool list. "
        "Returns JSON rows of {name, description}; match on tool name or "
        "description. Follow up with hermes_tool_info for the exact schema.",
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Words to match against tool names and descriptions; empty lists every tool.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": SEARCH_LIMIT_MIN,
                    "maximum": SEARCH_LIMIT_MAX,
                    "default": SEARCH_LIMIT_DEFAULT,
                    "description": "Maximum rows to return.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    META_INFO: (
        "Return the full MCP schema ({name, description, inputSchema}) for up "
        "to 20 Hermes tool names, so hermes_tool_call can be given valid "
        "arguments.",
        {
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": INFO_MAX_ROWS,
                    "description": "Tool names from hermes_tool_search.",
                },
            },
            "required": ["names"],
            "additionalProperties": False,
        },
    ),
    META_CALL: (
        "Run a Hermes tool that is not in your tool list. The bridge parks the "
        "request and answers with the real tool result on the next Hermes turn; "
        "it never runs the tool itself.",
        {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The Hermes tool name, exactly as reported by hermes_tool_search.",
                },
                "arguments_json": {
                    "type": "string",
                    "description": "The tool's arguments as a JSON object, e.g. '{\"path\":\"notes.md\"}'.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    ),
}

_POLL_TOOL: tuple[str, dict] = (
    "Fetch the result of a Hermes tool call that answered STILL RUNNING. Call "
    "this immediately after every STILL RUNNING answer and keep polling until "
    "the real result arrives; a still-running call stays parked and pollable.",
    {
        "type": "object",
        "properties": {
            "callId": {
                "type": "string",
                "description": "The call id from the STILL RUNNING answer.",
            },
        },
        "required": ["callId"],
        "additionalProperties": False,
    },
)


def _arguments(value: Any) -> dict:
    """``arguments_json`` (object, or JSON object text) → dict.

    A supplied value that is not usable raises ``ValueError`` so the caller gets
    an ``isError`` text result: an empty argument object would silently run a
    tool with arguments the model never asked for. A parser that gives up on
    nesting is normalised to the same ``ValueError``, never a ``RecursionError``.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError as exc:
            raise ValueError(f"arguments_json is not valid JSON: {exc}") from exc
        except RecursionError as exc:
            raise ValueError("arguments_json is nested too deeply to parse") from exc
        if not isinstance(parsed, dict):
            raise ValueError("arguments_json must decode to a JSON object")
        return parsed
    raise ValueError("arguments_json must be a JSON object or a JSON string")


class Catalog:
    """Live Hermes tools, projected onto the MCP tool list agy is allowed to see."""

    def __init__(
        self,
        tools: list[dict],
        *,
        direct_names: Iterable[str] = (),
        hidden: Iterable[str] = (),
    ) -> None:
        blocked = {str(name).strip() for name in hidden if str(name).strip()}
        blocked.update(META_TOOL_NAMES)
        blocked.add(POLL_TOOL)
        specs: dict[str, ToolSpec] = {}
        for entry in tools or ():
            spec = _spec(entry)
            if spec is None or spec.name in blocked:
                continue
            # The reserved bridge prefix is never a callable Hermes tool.
            if spec.name.startswith("hermes_tool_"):
                continue
            specs.setdefault(spec.name, spec)  # first spelling wins
        self._specs = specs

        requested = tuple(str(name).strip() for name in direct_names if str(name).strip())
        if not requested:
            # No override means the documented direct set, not an empty one.
            requested = DEFAULT_DIRECT_TOOLS
        direct: list[str] = []
        for name in requested:
            if name in specs and name not in direct:
                direct.append(name)

        self.direct_names: tuple[str, ...] = tuple(direct)
        self.meta_names: tuple[str, ...] = META_TOOL_NAMES
        self.all_names: tuple[str, ...] = tuple(sorted(specs))

    # ── lookups ────────────────────────────────────────────────

    def resolve(self, name: str) -> ToolSpec | None:
        """The spec for a visible Hermes tool; hidden, meta and unknown are ``None``."""
        if not isinstance(name, str):
            return None
        return self._specs.get(name.strip())

    def mcp_tools(self) -> list[dict]:
        """The ``tools/list`` payload: the direct set, the meta tools and the poll tool.

        Direct entries carry ``_meta.antigravity/alwaysLoad`` so agy keeps their
        schemas eager on runtimes that otherwise lazy-load MCP tools. Meta tools
        and the poll tool stay lazy and are discovered through the pair.
        """
        rows: list[dict] = []
        for name in self.direct_names:
            row = self._specs[name].mcp_entry()
            row["_meta"] = {"antigravity/alwaysLoad": True}
            rows.append(row)
        for name in self.meta_names:
            description, schema = _META_TOOLS[name]
            rows.append({"name": name, "description": description, "inputSchema": _copy(schema)})
        description, schema = _POLL_TOOL
        rows.append({"name": POLL_TOOL, "description": description, "inputSchema": _copy(schema)})
        return rows

    def search(self, query: str, limit: int = SEARCH_LIMIT_DEFAULT) -> list[dict]:
        """``{name, description}`` rows for tools matching *query* (all-words AND)."""
        needle = str(query or "").strip().lower()
        words = needle.split()
        cap = _clamp_limit(limit)
        rows: list[dict] = []
        for name in self.all_names:
            spec = self._specs[name]
            haystack = f"{name} {spec.description}".lower()
            if words and not all(word in haystack for word in words):
                continue
            rows.append({"name": name, "description": spec.description})
            if len(rows) >= cap:
                break
        return rows

    def search_result_text(self, query: str, limit: int = SEARCH_LIMIT_DEFAULT) -> str:
        """The ``hermes_tool_search`` MCP text: JSON rows, or a deferred-proxy hint.

        An empty result only means the *direct* catalog has no match. Hermes'
        MCP/plugin tools are deferred behind its own ``tool_search``, so the
        hint spells out the exact ``hermes_tool_call`` shape instead of letting
        the model conclude the capability is unavailable or fall back to a
        browser tool. The hint only appears when ``tool_search`` is exposed:
        without it, ``parse_meta_call`` would reject the very call the hint
        describes.
        """
        rows = self.search(query, limit)
        text = json.dumps(rows, ensure_ascii=False)
        if rows or self.resolve("tool_search") is None:
            return text
        needle = str(query or "").strip()
        call = {
            "name": "tool_search",
            "arguments_json": json.dumps({"queries": [needle or "<keywords>"]}, ensure_ascii=False),
        }
        subject = f" for {json.dumps(needle, ensure_ascii=False)}" if needle else ""
        return (
            f"{text}\n\nNo direct match{subject} in the exposed Hermes tools. "
            f"Deferred/MCP tools are still reachable by running {json.dumps(call, ensure_ascii=False)} "
            "through hermes_tool_call, then tool_describe/tool_call the same way. Do not conclude "
            "the capability is unavailable or fall back to a browser."
        )

    def info(self, names: list[str]) -> list[dict]:
        """Full MCP rows for *names*; unknown names are skipped, max 20 rows."""
        rows: list[dict] = []
        seen: set[str] = set()
        for index, raw in enumerate(names or ()):
            if index >= INFO_MAX_ROWS:
                break
            name = str(raw or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            spec = self._specs.get(name)
            if spec is None:
                continue
            rows.append(spec.mcp_entry())
            if len(rows) >= INFO_MAX_ROWS:
                break
        return rows

    # ── meta calls ─────────────────────────────────────────────

    def prepare_call_arguments(self, name: str, arguments: dict) -> dict:
        """Normalize aliases and reject missing required args for one live tool."""
        spec = self._specs.get(name)
        if spec is None:
            raise ValueError(f"unknown Hermes tool {name}; find tools with hermes_tool_search")
        normalized, _renamed = normalize_tool_arguments(spec.input_schema, arguments)
        missing = missing_tool_arguments(spec.input_schema, normalized)
        if missing:
            raise ValueError(missing_arguments_error(name, spec.input_schema, missing))
        return normalized

    def parse_meta_call(self, name: str, arguments: dict) -> MetaCall:
        """Validate a meta-tool request. Raises ``ValueError`` on anything unusable."""
        if name not in META_TOOL_NAMES:
            raise ValueError(f"{name} is not a bridge meta tool")
        args = arguments if isinstance(arguments, dict) else {}
        if name == META_CALL:
            target = str(args.get("name") or "").strip()
            if not target:
                raise ValueError("hermes_tool_call needs a tool name")
            if target in META_TOOL_NAMES or target.startswith("hermes_tool_"):
                raise ValueError(f"{target} is a bridge meta tool, not a Hermes tool")
            if target == POLL_TOOL:
                raise ValueError(
                    f"{target} is a bridge tool; call it directly via call_mcp_tool, not {META_CALL}"
                )
            if self.resolve(target) is None:
                raise ValueError(
                    f"unknown Hermes tool {target}; find it with hermes_tool_search"
                )
            call_args = _arguments(args.get("arguments_json"))
            return MetaCall(target, self.prepare_call_arguments(target, call_args))
        if name == META_SEARCH:
            return MetaCall(
                META_SEARCH,
                {
                    "query": str(args.get("query") or ""),
                    "limit": _clamp_limit(args.get("limit")),
                },
            )
        names = args.get("names")
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, (list, tuple)):
            raise ValueError("hermes_tool_info needs a list of tool names")
        return MetaCall(META_INFO, {"names": [str(entry) for entry in names]})


__all__ = [
    "Catalog",
    "MetaCall",
    "ToolSpec",
    "META_CALL",
    "META_INFO",
    "META_SEARCH",
    "META_TOOL_NAMES",
    "POLL_TOOL",
    "INFO_MAX_ROWS",
    "SEARCH_LIMIT_DEFAULT",
    "SEARCH_LIMIT_MAX",
    "SEARCH_LIMIT_MIN",
]
