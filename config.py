"""Plugin configuration for the agy provider.

Everything is optional. The file lives next to the plugin
(``config.json``) and can be overridden per key by ``AGY_*`` env vars.
No credentials are read or stored here: the official ``agy`` binary owns
authentication.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

_ENV_PREFIX = "AGY_"
_CONFIG_PATH = Path(__file__).with_name("config.json")

#: Tools the bridge exposes directly (the model sees these first).
DEFAULT_DIRECT_TOOLS: tuple[str, ...] = (
    "render_widget",
    "export_widgets",
    "skill_view",
    "delegate_task",
    "web_search",
    "web_extract",
)

#: Native ``agy`` steps that only read; safe to allow in every policy.
READ_ONLY_NATIVE = frozenset(
    {
        "read_file",
        "read_file_part",
        "view_file",
        "view_file_outline",
        "view_content_chunk",
        "list_dir",
        "list_directory",
        "find_by_name",
        "find_file",
        "grep_search",
        "search_in_file",
        "code_search",
        "codebase_search",
        "list_resources",
        "read_resource",
    }
)

#: Native ``agy`` steps that can change the machine.
MUTATING_NATIVE = frozenset(
    {
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_edit",
        "delete_file",
        "delete_directory",
        "run_command",
        "read_terminal",
        "ask_question",
    }
)

#: The bridge's own MCP entry point, always allowed.
BRIDGE_NATIVE = frozenset({"call_mcp_tool"})

VALID_POLICIES = ("routed", "yolo", "auto_edit", "readonly")


@dataclass(frozen=True)
class AgyConfig:
    native_policy: str = "routed"
    # ACP session mode: default | accept-edits | auto | plan
    mode: str = "default"
    # Force a thought level (low|medium|high|xhigh); "" keeps the model's own.
    thought_level: str = ""
    # Seconds an idle warm child is kept before teardown.
    idle_ttl: float = 1800.0
    # Upper bound for one recovery snapshot, in bytes.
    max_snapshot_bytes: int = 65536
    # JSONL telemetry under $HERMES_HOME/cache/agy-bridge/.
    telemetry: bool = True
    # Prompt budget for one ACP turn.
    turn_timeout: float = 900.0
    # Seconds without an ACP update before the bridge cancels a silent turn
    # (0 disables the watchdog). A turn with a native tool still running is
    # not treated as stalled.
    stall_timeout: float = 420.0
    # Maximum initial wait for a tools/call, retained for config compatibility.
    # The early-ack window is bridge_escalate_after; this caps it so no HTTP
    # request is held longer than the configured park budget.
    bridge_park_timeout: float = 150.0
    # Seconds a normal MCP tool call waits synchronously before answering
    # STILL RUNNING and parking the call for bridge_poll_result. Most tool calls
    # finish inside this window, so they keep the direct path with no extra
    # model turn and poll. It stays under bridge_park_timeout and agy's ~180 s
    # MCP client wall for the calls that do escalate.
    bridge_escalate_after: float = 120.0
    # Seconds one bridge_poll_result request waits for a parked call to settle.
    # The call stays parked when this window elapses.
    bridge_poll_timeout: float = 110.0
    direct_tools: tuple[str, ...] = DEFAULT_DIRECT_TOOLS
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def policy(self) -> str:
        return self.native_policy if self.native_policy in VALID_POLICIES else "routed"


def _coerce(value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() not in {"0", "false", "no", "off", ""}
        return bool(value)
    if isinstance(default, (int, float)):
        try:
            return type(default)(value)
        except (TypeError, ValueError):
            return default
    if isinstance(default, tuple):
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(",") if part.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(part) for part in value)
        return default
    return value


def load_config() -> AgyConfig:
    base = AgyConfig()
    raw: dict[str, Any] = {}
    try:
        loaded = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    except (OSError, ValueError):
        raw = {}
    updates: dict[str, Any] = {}
    for name, default in base.__dict__.items():
        if name == "extra" or name.startswith("_"):
            continue
        value = raw.get(name)
        if value is not None:
            updates[name] = _coerce(value, default)
    env_names = {
        "native_policy": "AGY_NATIVE_POLICY",
        "mode": "AGY_MODE",
        "thought_level": "AGY_THOUGHT_LEVEL",
        "idle_ttl": "AGY_IDLE_TTL",
        "max_snapshot_bytes": "AGY_MAX_SNAPSHOT_BYTES",
        "turn_timeout": "AGY_TURN_TIMEOUT",
        "stall_timeout": "AGY_STALL_TIMEOUT",
        "bridge_park_timeout": "AGY_BRIDGE_PARK_TIMEOUT",
        "bridge_escalate_after": "AGY_BRIDGE_ESCALATE_AFTER",
        "bridge_poll_timeout": "AGY_BRIDGE_POLL_TIMEOUT",
    }
    for name, env in env_names.items():
        if env in os.environ:
            updates[name] = _coerce(os.environ[env], base.__dict__[name])
    if "AGY_TELEMETRY" in os.environ:
        updates["telemetry"] = _coerce(os.environ["AGY_TELEMETRY"], True)
    if "AGY_DIRECT_TOOLS" in os.environ:
        updates["direct_tools"] = _coerce(os.environ["AGY_DIRECT_TOOLS"], DEFAULT_DIRECT_TOOLS)
    config = replace(base, **updates) if updates else base
    if config.native_policy not in VALID_POLICIES:
        config = replace(config, native_policy="routed")
    return config


def cache_dir() -> Path:
    home = os.environ.get("HERMES_HOME", "").strip() or str(Path.home() / ".hermes")
    path = Path(home) / "cache" / "agy-bridge"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path
