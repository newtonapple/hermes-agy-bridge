"""Policy for native ``agy`` tool steps, answered over ACP permissions.

``agy`` runs its own tool loop. Every native step that can touch the machine
arrives as a ``session/request_permission`` request, and this module decides it.
The rule of thumb: native steps that only read are fine, the bridge entry point
is fine, and anything that mutates goes through a Hermes tool instead.

Like :mod:`acp.events`, this is pure decision data. It holds no transport, no
session and no cancel path: a native tool event is activity to allow or deny,
never a reason to retire the ACP session.
"""

from __future__ import annotations

from typing import Any

from ..config import BRIDGE_NATIVE, MUTATING_NATIVE, READ_ONLY_NATIVE, VALID_POLICIES

Json = dict[str, Any]

ALLOW = "allow"
DENY = "deny"

#: Native steps that only change files; allowed on top of ``routed`` in
#: ``auto_edit``. All members of :data:`config.MUTATING_NATIVE`.
FILE_EDIT_NATIVE = frozenset(
    {"write_file", "write_to_file", "edit_file", "replace_file_content", "multi_edit"}
)

#: Shell/terminal steps. Denied outside ``yolo``: Hermes owns command execution.
SHELL_NATIVE = frozenset({"run_command", "read_terminal"})

#: Option ``kind`` prefixes in a permission request (``allow_once``,
#: ``allow_always``, ``reject_once``, ``reject_always``, …).
ALLOW_PREFIX = "allow"
REJECT_PREFIX = "reject"


def _cancelled() -> Json:
    return {"outcome": {"outcome": "cancelled"}}


def _name_field(tool_call: Json) -> str:
    """Tool name from a ``toolCall`` payload, mirroring :mod:`acp.events`.

    ``toolName`` is the fallback spelling agy uses on some frames; an unnamed
    step must stay unnamed so :meth:`NativePolicy.decide` fails closed on it.
    """
    for key in ("name", "toolName"):
        value = tool_call.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _input_field(tool_call: Json) -> dict | None:
    """Arguments dict from a ``toolCall`` payload, same key order as the events.

    An empty ``{}`` under ``args`` does not shadow a populated ``rawInput``.
    """
    for key in ("args", "rawInput", "input"):
        value = tool_call.get(key)
        if isinstance(value, dict) and value:
            return value
    return None


class NativePolicy:
    """Decides native tool steps for one of the ``VALID_POLICIES`` modes.

    ``yolo`` allows every native step. ``routed`` and ``readonly`` allow the
    read-only native steps, ``auto_edit`` additionally allows file edits, and all
    three deny shell/terminal, other mutations and every unrecognised name. The
    bridge entry point ``call_mcp_tool`` is allowed in every mode, so ``readonly``
    and ``routed`` gate the same set of native names today. An unknown mode folds
    to ``routed``, matching :attr:`config.AgyConfig.policy`.
    """

    __slots__ = ("mode",)

    def __init__(self, mode: str = "routed") -> None:
        name = str(mode or "").strip().lower()
        self.mode: str = name if name in VALID_POLICIES else "routed"

    # ── decisions ───────────────────────────────────────────────

    def allowed_names(self) -> frozenset[str]:
        # Bridge calls are Hermes-mediated, not native mutations, so
        # ``call_mcp_tool`` is allowed in every non-yolo mode.
        allowed = READ_ONLY_NATIVE | BRIDGE_NATIVE
        if self.mode == "auto_edit":
            allowed = allowed | FILE_EDIT_NATIVE
        return allowed

    def decide(self, tool_name: str, status: str = "pending", raw_input: dict | None = None) -> str:
        """``"allow"`` or ``"deny"`` for one native step.

        Pure, and case-insensitive on the tool name. ``status`` and
        ``raw_input`` are part of the frozen signature (permission requests
        carry both) and do not affect a name-keyed policy.
        """
        del status, raw_input
        if self.mode == "yolo":
            return ALLOW
        name = str(tool_name or "").strip().lower()
        if not name:
            return DENY
        return ALLOW if name in self.allowed_names() else DENY

    def deny_reason(self, tool_name: str) -> str:
        """Why a step was denied, phrased for the model that asked for it."""
        label = str(tool_name or "").strip()
        folded = label.lower()
        subject = f"Native `{label}`" if label else "That native tool"
        kind = (
            "shell/terminal"
            if folded in SHELL_NATIVE
            else "mutating"
            if folded in MUTATING_NATIVE
            else "unrecognised"
        )
        return (
            f"{subject} is a {kind} native step and the `{self.mode}` policy "
            f"denies it. Use the equivalent Hermes tool through the `hermes` MCP "
            f"bridge instead (hermes_tool_search to find it, hermes_tool_call to run it)."
        )

    # ── ACP permission frames ──────────────────────────────────

    def permission_response(self, params: dict) -> dict:
        """Answer a ``session/request_permission`` params payload.

        Returns ``{"outcome": {"outcome": "selected", "optionId": ...}}`` for
        the first matching ``allow*``/``reject*`` option, else
        ``{"outcome": {"outcome": "cancelled"}}``. Never raises: a frame this
        module cannot read is a frame that gets nothing approved.
        """
        try:
            return self._permission_response(params)
        except Exception:  # noqa: BLE001 - the reader thread must not die here
            return _cancelled()

    def _permission_response(self, params: Json) -> Json:
        if not isinstance(params, dict):
            return _cancelled()
        tool_call = params.get("toolCall")
        if not isinstance(tool_call, dict):
            # Unreadable frame: not even ``yolo`` approves it.
            return _cancelled()
        name = _name_field(tool_call)
        status = tool_call.get("status")
        status = status.strip() if isinstance(status, str) else "pending"
        decision = self.decide(name, status, _input_field(tool_call))
        option_id = _pick_option_id(params.get("options"), decision)
        if option_id is None:
            return _cancelled()
        return {"outcome": {"outcome": "selected", "optionId": option_id}}


def _pick_option_id(options: Any, decision: str) -> str | None:
    """First option whose ``kind`` matches the decision, or ``None``."""
    prefix = ALLOW_PREFIX if decision == ALLOW else REJECT_PREFIX
    if not isinstance(options, (list, tuple)):
        return None
    for entry in options:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        option_id = entry.get("optionId")
        if not isinstance(kind, str) or not isinstance(option_id, str):
            continue
        if not option_id.strip():
            continue
        if kind.strip().lower().startswith(prefix):
            return option_id.strip()
    return None
