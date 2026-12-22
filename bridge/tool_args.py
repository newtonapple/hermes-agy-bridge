"""Argument hygiene for Hermes tools exposed to agy over MCP.

Models occasionally send habitual alias keys (``path`` for ``file_path``,
``CommandLine`` for ``command``). Rename only when the schema has exactly one
matching canonical property and exactly one alias supplied, then report missing
required keys with a rendered signature instead of a generic failure. Ported
from the Pi bridge's ``tool-args.ts``.
"""

from __future__ import annotations

from typing import Any

_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("file_path", "path", "absolute_path", "AbsolutePath", "target_file", "TargetFile"),
    ("command", "command_line", "CommandLine"),
    ("cwd", "working_directory", "working_dir", "Cwd"),
    ("description", "Description"),
)

_MAX_ENUM_VALUES = 6
_MAX_UNION_PARTS = 4
_MAX_PARAMS = 12


def _record(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _schema_properties(schema: Any) -> dict[str, Any]:
    node = _record(schema)
    if node is None:
        return {}
    return _record(node.get("properties")) or {}


def _required_keys(schema: Any) -> list[str]:
    node = _record(schema) or {}
    required = node.get("required")
    if not isinstance(required, list):
        return []
    return [key for key in required if isinstance(key, str)]


def normalize_tool_arguments(
    schema: Any, args: Any
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Return ``(normalized_args, renamed)`` for one schema/argument pair."""
    properties = _schema_properties(schema)
    if not isinstance(args, dict):
        return {}, []
    output = dict(args)
    required = set(_required_keys(schema))
    renamed: list[tuple[str, str]] = []
    for group in _ALIAS_GROUPS:
        targets = [key for key in group if key in properties]
        if len(targets) != 1:
            continue
        target = targets[0]
        if target in output:
            continue
        sources = [
            key
            for key in group
            if key != target and key in output and key not in required
        ]
        if len(sources) != 1:
            continue
        source = sources[0]
        target_schema = _record(properties.get(target)) or {}
        if target_schema.get("type") != "string" or not isinstance(output[source], str):
            continue
        output[target] = output[source]
        del output[source]
        renamed.append((source, target))
    return output, renamed


def missing_tool_arguments(schema: Any, args: Any) -> list[str]:
    """Required schema keys absent from *args*, in declaration order."""
    input_args = args if isinstance(args, dict) else {}
    missing: list[str] = []
    for key in dict.fromkeys(_required_keys(schema)):
        if key not in input_args:
            missing.append(key)
    return missing

def _render_enum_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, (int, float, bool)):
        return str(value)
    return str(value)


def _render_type(schema: Any, depth: int) -> str:
    node = _record(schema)
    if node is None:
        return "any"
    enum = node.get("enum")
    if isinstance(enum, list) and enum:
        values = [_render_enum_value(value) for value in enum[:_MAX_ENUM_VALUES]]
        return "|".join(values) + ("|..." if len(enum) > _MAX_ENUM_VALUES else "")
    union = node.get("anyOf")
    if not isinstance(union, list):
        union = node.get("oneOf")
    if isinstance(union, list) and union and depth < 2:
        return "|".join(_render_type(part, depth + 1) for part in union[:_MAX_UNION_PARTS])
    json_type = node.get("type")
    if isinstance(json_type, list):
        parts = [
            _render_type({"type": part}, depth + 1)
            for part in json_type[:_MAX_UNION_PARTS]
        ]
        rendered = "|".join(parts) if parts else "any"
        return rendered + "|..." if len(json_type) > _MAX_UNION_PARTS else rendered
    if json_type == "array":
        return f"{_render_type(node.get('items'), depth + 1)}[]" if depth < 2 else "array"
    if isinstance(json_type, str) and json_type in {
        "string",
        "number",
        "integer",
        "boolean",
        "null",
    }:
        return json_type
    return "any"


def render_tool_signature(name: str, schema: Any) -> str:
    """A compact human-readable signature for an error message."""
    properties = _schema_properties(schema)
    required = list(dict.fromkeys(_required_keys(schema)))
    required_set = set(required)
    ordered = required + [key for key in properties if key not in required_set]
    parts = []
    for key in ordered[:_MAX_PARAMS]:
        suffix = "" if key in required_set else "?"
        parts.append(f"{key}{suffix}: {_render_type(properties.get(key), 0)}")
    if len(ordered) > _MAX_PARAMS:
        parts.append("...")
    return f"{name}({', '.join(parts)})"


def missing_arguments_error(name: str, schema: Any, missing: list[str]) -> str:
    label = "argument" if len(missing) == 1 else "arguments"
    return f"missing required {label} {', '.join(missing)} for {render_tool_signature(name, schema)}"
