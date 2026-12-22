"""OpenAI-client facade over one warm `agy acp` conversation.

Each Hermes conversation owns one ACP child, one ACP session and one
loopback MCP server. A turn sends only the delta (latest user message, or a
tool result that settles a parked bridge call); the native transcript lives
inside `agy` and is resumed with ``session/load``.
"""

from __future__ import annotations

import asyncio
import atexit
from contextlib import contextmanager
import hashlib
import json
import os
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Any

from .acp.session import AcpSession, INITIALIZE_PARAMS, PromptResult, Turn
from .acp.transport import AcpClosed, AcpError, AcpTimeout, AcpTransport
from .bridge.directives import final_text_guard, find_directives, preserve_directives
from .bridge.native_policy import NativePolicy
from .bridge.server import BridgeServer
from .bridge.calls import BridgeCallStore
from .bridge.catalog import POLL_TOOL, Catalog
from .config import AgyConfig, cache_dir, load_config
from .history.projection import (
    classify_turn,
    image_fingerprint,
    latest_compaction_summary,
    latest_user_text,
    latest_user_turn,
)
from .history.snapshots import render_snapshot
from .models import (
    DEFAULT_THOUGHT_LEVEL,
    cached_available_models,
    effort_to_level,
    normalize_model_id,
    probe_models,
    record_available_models,
    resolve_model,
    split_level,
)
from .openai_shapes import (
    completion_response,
    finish_chunk,
    text_delta,
    tool_call_chunks,
    usage_chunk,
)
from .runtime.process_pool import ProcessPool
from .runtime.session_store import SessionRecord, SessionStore
from .runtime.telemetry import Telemetry

PROFILE = "agy"
PLACEHOLDER_MODEL = "gemini-4-neon-medium"
# agy truncates a single ACP prompt at ~190 KB (observed live; it reports the
# omission). Anything larger is handed to agy as a native-read file instead.
MAX_PROMPT_BYTES = 180_000
MCP_SERVER_NAME = "hermes"
_META_TOOLS = ("hermes_tool_search", "hermes_tool_info", "hermes_tool_call")
# Hermes' own `tool_search`/`tool_describe`/`tool_call` are deliberately not
# hidden: they are deferred host tools that agy reaches through the meta pair,
# the same proxy rule as the Pi bridge's bridge_tool_info/bridge_call_tool.
_INTERNAL_HIDDEN = frozenset(_META_TOOLS) | {
    POLL_TOOL,
    "agy_doctor",
}

_BRIDGE_INSTRUCTIONS = """\
You are the active model behind Hermes. Hermes tools are exposed through the MCP server "hermes":
- Direct MCP tools on server "hermes" (call them with `call_mcp_tool`: ServerName "hermes",
  ToolName the exact name below): {direct}
- Any other visible Hermes tool: `hermes_tool_search` to find it, `hermes_tool_info` for its schema,
  then `hermes_tool_call` with {{"name": ..., "arguments_json": "{{...}}"}}.
- Deferred/MCP tools never appear in your tool list. Run Hermes' own discovery tools through the same
  pair: `hermes_tool_call` with {{"name": "tool_search", "arguments_json": "{{\\"queries\\": [\\"...\\"]}}"}},
  then `tool_describe` ({{"names": ["..."]}}) only when you need the schema, then `tool_call` with
  {{"calls": [{{"name": "<exact tool>", "arguments": {{...}}}}]}}. Hermes executes those calls. Never
  conclude a capability is unavailable because `hermes_tool_search` returned no match, and never request
  every MCP schema up front.
- If any tool answers `STILL RUNNING`, immediately call `call_mcp_tool` with ServerName "hermes",
  ToolName "bridge_poll_result", and arguments {{"callId": "<the callId>"}}. Keep polling after each
  STILL RUNNING answer until the real result arrives. Do not end the turn while a call is still
  running: the bridge has no way to deliver a result after the turn ends.
Use Hermes tools for anything that must appear to the user (widgets, files, delegation, web).
Read-only native tools are fine. Mutating native tools may be denied; use the equivalent Hermes
tool instead and do not retry a denied native action.
If a tool result contains `directive` or `media_tag`, put that exact line alone on its own line in
your final answer. Never paste raw JSON from a widget tool.
Never replay the Hermes transcript; answer from the current turn and your native history."""

_PREAMBLE = """\
System instructions from the host application (follow them):
{system}

Tool bridge:
{bridge}"""

#: Reply for a turn whose only content was an image the bridge cannot send.
UNUSABLE_IMAGE_REPLY = (
    "Your message contained an image, but none of it could be sent to agy: remote "
    "http(s) image URLs are never fetched, and broken, empty, non-image, malformed "
    "or oversized (over 20 MiB decoded) attachments are skipped. Nothing was sent "
    "and the conversation is unchanged. Re-attach the picture as a local file path "
    "or an inline data URL, or send a text request."
)


def _effective_timeout(value: Any, default: float) -> float:
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    candidates = [getattr(value, attr, None) for attr in ("read", "write", "connect", "pool")]
    for candidate in candidates:
        if isinstance(candidate, (int, float)) and candidate > 0:
            return float(candidate)
    return float(default)


def _resolve_cwd() -> str:
    try:
        from agent.runtime_cwd import resolve_agent_cwd

        return str(resolve_agent_cwd())
    except Exception:
        return os.getcwd()


def _session_env(name: str) -> str:
    try:
        from gateway.session_context import bound_session_env, get_session_env

        try:
            bound = str(bound_session_env(name) or "").strip()
        except Exception:
            bound = ""
        return bound or str(get_session_env(name, "") or "").strip()
    except Exception:
        return str(os.environ.get(name, "") or "").strip()


def _hermes_approval_bypass(session_key: str = "") -> bool:
    """True when Hermes itself is in approval-bypass mode for this session.

    ``--yolo``, ``/yolo``, and ``approvals.mode: off`` all map to native
    ``yolo``. The session key is captured on the Hermes turn thread because the
    ACP permission handler runs on a different thread, where ContextVars from
    the gateway turn are not available.
    """
    try:
        from approval.gate import is_approval_bypass_active_for_session

        return bool(is_approval_bypass_active_for_session(session_key))
    except Exception:
        try:
            from approval.gate import is_approval_bypass_active

            return bool(is_approval_bypass_active())
        except Exception:
            return False


def _effective_policy(configured: NativePolicy, session_key: str = "") -> NativePolicy:
    """Native policy for one permission request.

    Hermes' approval bypass wins. Otherwise the configured policy applies.
    Called per request so a mid-session ``/yolo on|off`` takes effect on the
    next native tool request.
    """
    return NativePolicy("yolo") if _hermes_approval_bypass(session_key) else configured


def _delegated_child() -> bool:
    try:
        from agent.delegation_context import is_delegated_child_context

        return bool(is_delegated_child_context())
    except Exception:
        return False


def _render_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return str(content)


def _key_material(message: Any) -> str:
    """One message's contribution to a conversation key: its text, then its images.

    The fingerprint of the declared image parts rides along, so a conversation
    that opens with a picture is not the same conversation as an identical empty
    one. Files are named, never opened, and an inline payload is hashed, so no
    picture byte ends up in the key. Text-only messages contribute exactly what
    they contributed before images existed.
    """
    content = (message or {}).get("content") if isinstance(message, dict) else None
    text = _render_text(content)
    fingerprint = image_fingerprint(content)
    return f"{text}\0img:{fingerprint}" if fingerprint else text


def _opening_material(messages: list[dict]) -> str:
    """Key material of a request's opening: the leading system/context run, through the first user message.

    Hermes resends the whole transcript every turn, so a conversation is named by
    how it opens. The scan stops at the first user message, and at an assistant or
    tool message, where a new conversation begins. Each part carries that
    message's text and its image fingerprint: a delegated child with no id of its
    own shares a system prompt with its siblings, so the picture on its first user
    message is what keeps two children out of one native session.
    """
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role in {"assistant", "tool"}:
            break
        if role not in {"system", "context", "user"}:
            continue
        parts.append(f"{role}\0{_key_material(message)}")
        if role == "user":
            break
    return "\0".join(parts)


def conversation_key(messages: list[dict], cwd: str) -> str:
    """Stable identity for one Hermes conversation; "" means stateless."""
    if _delegated_child():
        child_id = _session_env("HERMES_SESSION_ID")
        if child_id:
            return "delegated:" + child_id
        # No own id: any key could be shared with the parent or a sibling, so the
        # whole opening is the material, first user image included.
        material = f"{cwd}\0{_opening_material(messages)}"
        return "" if not material else "anon:" + hashlib.sha256(material.encode()).hexdigest()[:32]
    identity = _session_env("HERMES_SESSION_KEY") or _session_env("HERMES_SESSION_ID")
    if identity:
        profile = os.environ.get("HERMES_PROFILE", "").strip() or os.environ.get("HERMES_HOME", "").strip()
        return f"hermes:{profile}:{identity}" if profile else "hermes:" + identity
    opening = _opening_material(messages)
    if not opening:
        return ""
    return "sha256:" + hashlib.sha256(f"{cwd}\0{opening}".encode()).hexdigest()


#: Prefix of the one-shot conversation an automatic background review uses.
_BACKGROUND_REVIEW_KEY_PREFIX = "review:"


def _auxiliary_conversation_key() -> str:
    """Ephemeral key for a Hermes auxiliary call, or "" outside one.

    Hermes wraps compression, title generation and other side calls in
    ``_relay_aux_call_scope``, which binds ``_RELAY_AUX_CALL_CONTEXT`` for the
    call. An auxiliary client must not resolve to the main conversation, its
    native session, lock or bridge, so it gets a key of its own. The import is
    optional and the context is read defensively: a standalone client, or a
    Hermes without the auxiliary module, stays on the normal path.
    """
    try:
        from agent.auxiliary_client import _RELAY_AUX_CALL_CONTEXT

        context = _RELAY_AUX_CALL_CONTEXT.get()
    except Exception:  # noqa: BLE001 - auxiliary detection is best effort
        return ""
    if not isinstance(context, dict):
        return ""
    task = str(context.get("task") or "").strip()
    request_id = str(context.get("request_id") or "").strip()
    if not task and not request_id:
        return ""
    # Hermes reuses ``request_id`` across physical retries, so it cannot be
    # the whole identity: every dispatch gets its own nonce.
    nonce = uuid.uuid4().hex[:8]
    if request_id:
        return f"aux:{task or 'unknown'}:{request_id}:{nonce}"
    return f"aux:{task or 'unknown'}:{nonce}"


def _background_review_conversation_key(*, thread_name: str = "") -> str:
    """Ephemeral key for Hermes' automatic background memory/skill review.

    Hermes runs that review on a thread named ``bg-review`` (and its idle queue
    as ``bg-review-idle-queue``) using the main session key, so the normal
    resolution would hand it the live main conversation. The review may close
    or recover that transport while the main turn is using it; it gets its own
    one-shot conversation instead. Only the ``bg-review`` prefix is isolated:
    the main turn, delegated subagents and every other thread keep their normal
    conversation. The name is captured at dispatch because Hermes caches clients
    and an awaited call runs on a worker thread, where the caller's own thread
    name is gone.
    """
    name = str(thread_name or "")
    if not name.startswith("bg-review"):
        return ""
    identity = _session_env("HERMES_SESSION_KEY") or _session_env("HERMES_SESSION_ID")
    return f"{_BACKGROUND_REVIEW_KEY_PREFIX}{identity or 'unknown'}:{uuid.uuid4().hex[:8]}"


def _system_text(messages: list[dict], limit: int = 12000) -> str:
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if str(message.get("role") or "").strip().lower() != "system":
            continue
        text = _render_text(message.get("content")).strip()
        if text:
            parts.append(text)
        if sum(len(p) for p in parts) >= limit:
            break
    return "\n\n".join(parts)[:limit]


#: ACP ``PromptResponse.usage`` fields that count as billing.
_BILLING_FIELDS = ("inputTokens", "outputTokens", "totalTokens", "cachedReadTokens", "thoughtTokens")


def _usage_payload(usage: dict[str, Any], occupancy: int = 0) -> dict[str, Any]:
    """OpenAI-shaped usage with raw ACP billing and agy's occupancy anchor.

    ACP ``PromptResponse.usage`` sums input/cache/output over every inference
    of a multi-step turn, so its total is billing, not context length. Keep
    that billing in the standard fields and report the native occupancy in
    ``initial_prompt_tokens``/``initial_cached_tokens``, the same first-hop
    split Hermes uses for Gemini long decodes. Hermes reads those initial
    fields for compaction and its usage anchor without rewriting session
    billing. The initial cache split is capped at the occupancy so the context
    buckets Hermes reads never have more cache than prompt.
    """
    prompt = int(usage.get("inputTokens") or 0)
    completion = int(usage.get("outputTokens") or 0)
    cached = int(usage.get("cachedReadTokens") or 0)
    occupancy_int = max(0, int(occupancy or 0))
    context_prompt = 0
    if occupancy_int > 0:
        # Hermes' usage anchor and preflight pressure add completion_tokens to
        # initial_prompt_tokens. Acp completion is cumulative over every
        # inference in a multi-step turn, so subtract it from occupancy; the
        # anchor total then equals native occupancy, not occupancy plus output.
        # Keep a positive initial prompt so Hermes stays on the context path
        # even when cumulative billed output exceeds occupancy.
        context_prompt = max(1, occupancy_int - completion)
    total = int(usage.get("totalTokens") or (prompt + completion))
    payload: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cached},
        "thought_tokens": int(usage.get("thoughtTokens") or 0),
    }
    if context_prompt > 0:
        payload["initial_prompt_tokens"] = context_prompt
        payload["initial_cached_tokens"] = min(cached, context_prompt)
    return payload


def _fallback_usage(occupancy: int) -> dict[str, Any]:
    """Usage for a response with no ACP billing that still anchors the context.

    The occupancy was already billed on the turn that produced it. Repeating
    it as ``prompt_tokens`` would add it to Hermes' session totals again on
    every tool boundary, so the billed fields stay zero and the retained
    context rides ``initial_prompt_tokens``, which Hermes reads for compaction
    and its usage anchor without charging it.
    """
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "initial_prompt_tokens": int(occupancy or 0),
        "initial_cached_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0},
        "thought_tokens": 0,
    }


def _turn_usage(
    result_usage: dict[str, Any], context_used: int, last_context_used: int
) -> dict[str, Any]:
    """OpenAI-shaped usage for one completed ACP turn.

    ``result.usage`` is per-turn billing and stays raw in the standard fields.
    The last positive native occupancy, fresh or retained, rides
    ``initial_prompt_tokens`` so Hermes' compaction threshold and usage anchor
    read context space rather than the cumulative multi-step billing sum. A
    result with no billing at all is an anchor-only fallback, never billed
    again.
    """
    billed = bool(result_usage) and any(
        int(result_usage.get(field) or 0) != 0 for field in _BILLING_FIELDS
    )
    occupancy = context_used or last_context_used
    if not billed:
        return _fallback_usage(occupancy)
    return _usage_payload(result_usage, occupancy)


def _mcp_result(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


class Conversation:
    """One warm native conversation: transport, ACP session, loopback bridge."""

    def __init__(
        self,
        *,
        key: str,
        profile: str,
        cwd: str,
        config: AgyConfig,
        pool: ProcessPool,
        store: SessionStore,
        telemetry: Telemetry,
        command: str,
        args: list[str],
        persist: bool = True,
    ) -> None:
        self.key = key
        self.profile = profile
        self.cwd = cwd
        self.config = config
        self.pool = pool
        self.store = store
        self.telemetry = telemetry
        self.command = command
        self.args = args
        self.lock = threading.RLock()
        self.calls = BridgeCallStore(
            config.bridge_park_timeout,
            escalate_after=config.bridge_escalate_after,
            poll_timeout=config.bridge_poll_timeout,
        )
        self.catalog = Catalog([], direct_names=config.direct_tools, hidden=_INTERNAL_HIDDEN)
        self.server = BridgeServer(self.catalog, self.calls)
        self.server.start()
        try:
            self.transport = pool.get(self.pool_key, cwd)
        except BaseException:
            # The listener is already bound; a failed child launch must not leak it.
            try:
                self.server.close()
            except Exception:  # noqa: BLE001 - keep the launch failure
                pass
            raise
        self.session: AcpSession | None = None
        self.prompt: Turn | None = None
        self.prompt_started_at = 0.0
        self.last_activity_at = 0.0
        self.cancel_requested = False
        self.retired = False
        self.closed = False
        self._native_tools_active: dict[str, str] = {}
        self.text_parts: list[str] = []
        self.text_cursor = 0
        self.emitted_calls: set[str] = set()
        self.pending_directives: list[str] = []
        self.last_native = None
        #: Live occupancy seen in this turn, and the last positive one agy
        #: reported. The latter survives turn boundaries and zero frames: a
        #: tool-call segment may end before any ``usage_update`` arrives, and
        #: a zero reading would make Hermes drop its usage anchor and fall
        #: back to the full transcript.
        self.context_used = 0
        self.last_context_used = 0
        self.spill_files: list[Any] = []
        self.turn_count = 0
        self.current_model = ""
        self.current_level = ""
        #: Base id of the applied selection, and the option-snapshot version it
        #: was applied against (see apply_model's reuse guard).
        self.current_base = ""
        self.selection_generation = 0
        self.record_key = hashlib.sha256(f"{profile}\0{key}".encode()).hexdigest()
        #: Auxiliary conversations are one-shot and must leave no durable record.
        self.persist = persist
        self.session_fresh = False
        self.policy = NativePolicy(config.policy)
        # Captured on the Hermes turn thread; the ACP request handler runs on
        # another thread without the gateway ContextVars.
        self.hermes_session_key = _session_env("HERMES_SESSION_KEY") or _session_env("HERMES_SESSION_ID")
        self._mode_lock = threading.Lock()
        self.agy_mode = ""
        self._initialized = False
        self.needs_snapshot = False
        #: Fingerprint of the compaction handoff this conversation already
        #: rotated for. A second turn carrying the same summary must stay in
        #: the fresh native session rather than rotate again.
        self.compaction_fingerprint = ""

    @property
    def pool_key(self) -> str:
        return f"{self.profile}:{hashlib.sha256(self.key.encode()).hexdigest()[:24]}"

    def is_active(self) -> bool:
        """True while a turn, parked continuation or unresolved bridge call is live."""
        prompt = self.prompt
        if prompt is not None and not prompt.done:
            return True
        try:
            return bool(self.calls.pending())
        except Exception:  # noqa: BLE001 - activity check must fail safe
            return True

    def _touch_pool(self) -> None:
        """Refresh the child's idle clock without touching a missing entry."""
        try:
            self.pool.touch(self.pool_key)
        except Exception:  # noqa: BLE001 - touching must never break a turn
            pass

    def _begin_pool_turn(self) -> None:
        """Pin the current child for a turn; replace a transport the reaper took."""
        transport = self.pool.acquire(self.pool_key, self.cwd)
        if transport is not self.transport:
            self.transport = transport
            self.session = None
            self._initialized = False
            self.prompt = None

    def _end_pool_turn(self) -> None:
        try:
            self.pool.release_pin(self.pool_key)
        except Exception:  # noqa: BLE001 - unpinning must never mask a turn result
            pass

    # ── session ────────────────────────────────────────────────

    def _on_update(self, update: dict[str, Any]) -> None:
        from .acp.events import classify_update

        self.last_activity_at = time.monotonic()
        event = classify_update(update)
        if event.kind == "text" and event.text:
            self.text_parts.append(event.text)
        elif event.kind == "native_tool" and event.native is not None:
            tool_id = event.native.tool_call_id or event.native.name
            if event.native.status in {"pending", "in_progress"}:
                if tool_id:
                    self._native_tools_active[tool_id] = event.native.status
            else:
                self._native_tools_active.pop(tool_id, None)
            self.telemetry.emit(
                "native_tool", tool=event.native.name, status=event.native.status
            )
            if event.native.name and event.native.name != "call_mcp_tool":
                self.last_native = event.native
        elif event.kind == "usage":
            from .models import record_context_size

            record_context_size(event.usage.get("size"), self.current_model)
            used = int(event.usage.get("used") or 0)
            self.context_used = used
            if used > 0:
                self.last_context_used = used
            self.telemetry.emit(
                "usage", used=used, size=int(event.usage.get("size") or 0)
            )

    def _on_request(self, message: dict[str, Any]) -> Any:
        self.last_activity_at = time.monotonic()
        if message.get("method") == "session/request_permission":
            params = message.get("params") if isinstance(message.get("params"), dict) else {}
            # Do not send a config request from inside the permission handler:
            # the ACP server is waiting for this response, so a nested request
            # can deadlock. The mode is synced at the start of each turn; the
            # answer below still follows a mid-turn /yolo toggle.
            bypass = _hermes_approval_bypass(self.hermes_session_key)
            policy = NativePolicy("yolo") if bypass else self.policy
            return policy.permission_response(params)
        return {}

    def _bind_transport(self) -> None:
        self.transport.set_request_handler(self._on_request)
        self.transport.set_notification_handler(None)

    def _mcp_servers(self) -> list[dict[str, Any]]:
        entry = self.server.info if isinstance(getattr(self.server, "info", None), dict) else self.server.start()
        return [dict(entry)]

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self.transport.request("initialize", INITIALIZE_PARAMS, timeout=60.0)
        self._initialized = True

    def ensure_session(self, *, preserve_occupancy: bool = False) -> AcpSession:
        """The live native session, resumed from the durable record when possible.

        ``preserve_occupancy`` is opt-in: a recovery or compaction rebuild keeps
        the last positive native occupancy so Hermes' usage anchor still prices
        the bounded snapshot. It survives here whenever a snapshot is about to
        seed the new session (``needs_snapshot``), because that snapshot is the
        context the anchor describes. A genuinely cold session drops it.
        """
        if self.session is not None and getattr(self.transport, "alive", True):
            return self.session
        if self.session is not None:
            # The child died under a live session; the durable record still lets
            # the next turn resume it on a fresh child.
            self.session = None
            self._initialized = False
        if not getattr(self.transport, "alive", True):
            self.transport = self.pool.get(self.pool_key, self.cwd)
            self._initialized = False
        self._bind_transport()
        self._ensure_initialized()
        record = (
            self.store.load(self.profile, self.record_key)
            if self.persist and self.record_key
            else None
        )
        session: AcpSession | None = None
        if record is not None and record.native_session_id:
            try:
                session = AcpSession.load(
                    self.transport,
                    record.native_session_id,
                    cwd=self.cwd,
                    mcp_servers=self._mcp_servers(),
                )
                self.session_fresh = False
                self.compaction_fingerprint = record.compaction_fingerprint
                self._seed_available_models(session)
                self._restore_resume_selection(session, record)
                self.telemetry.emit("session_resumed")
            except (AcpClosed, AcpTimeout):
                # Transport failure/timeout is not proof the native session is
                # gone: keep the durable record so the next retry can load it.
                raise
            except AcpError as exc:
                self.telemetry.emit("session_resume_failed", code=getattr(exc, "code", 0))
                if self.persist:
                    self.store.delete(self.profile, self.record_key)
                self.needs_snapshot = True
                session = None
        if session is None:
            session = AcpSession.new(self.transport, cwd=self.cwd, mcp_servers=self._mcp_servers())
            # A fresh native session has reported no occupancy yet. The last
            # positive reading survives only for a recovery or compaction that
            # seeded this session from a snapshot, or is about to (recovery and
            # the failed-resume path set ``needs_snapshot``). ``_new_session``
            # opts in explicitly; every cold session starts at zero.
            self.context_used = 0
            if not (preserve_occupancy or self.needs_snapshot):
                self.last_context_used = 0
            self.compaction_fingerprint = ""
            self.session_fresh = True
            self.current_model = ""
            self.current_level = ""
            self.current_base = ""
            self.selection_generation = session.config_generation
            # The composite siblings this server offers are its own answer, so
            # the thinking-level axis can resolve them later, including after a
            # resume, where ``session/load`` reports no catalog at all.
            record_available_models(session.models, command=self.command, args=self.args)
            self.telemetry.emit("session_new")
        session.set_listener(self._on_update)
        self.session = session
        self.agy_mode = session.config_value("mode") or ""
        # Hermes approval bypass selects agy's own permissive ACP mode. A
        # non-bypassed session keeps the configured mode.
        self._sync_agy_mode(session, _hermes_approval_bypass(self.hermes_session_key))
        return session

    def _restore_resume_selection(self, session: AcpSession, record: SessionRecord) -> None:
        """What this session runs, from the server first and the record second.

        ``session/load`` reports the base id and the thinking level the runtime
        names; that is the live truth and wins. An axis the report leaves blank
        falls back to the saved composite suffix, then to the persisted applied
        level, the suffix is the sole witness of a level the option list lacks,
        such as ``-xhigh``. ``current_model`` is the composite the catalog
        actually lists, because naming a sibling the runtime never offered would
        make the reuse guard compare against an id the server cannot have.

        The guard is armed only on a snapshot that agrees with the restored
        state; a report that contradicts the record leaves it disarmed so the
        next explicit request is sent.
        """
        reported_model, reported_level, generation = session.selection_snapshot()
        saved_base, saved_level = split_level(record.model)
        self.current_base = reported_model or saved_base or record.model
        self.current_level = reported_level or saved_level or record.thinking
        named = (
            f"{self.current_base}-{self.current_level}"
            if self.current_base and self.current_level
            else ""
        )
        self.current_model = (
            named if named and named in set(self._offered(session)) else self.current_base
        )
        self.selection_generation = (
            generation
            if self._snapshot_agrees(
                (reported_model, reported_level, generation),
                base=self.current_base,
                level=self.current_level,
            )
            else -1
        )

    def _seed_available_models(self, session: AcpSession) -> None:
        """Fill a resumed session's omitted ``availableModels`` with verified rows.

        ``session/load`` reports no catalog. The persisted sibling set is the one
        the server itself listed; with nothing persisted, one live probe asks
        again, so an explicit ``-xhigh`` (base id, or a thinking level the server
        does not offer) still resolves against what the runtime publishes
        instead of collapsing onto a config option.
        """
        if session.models:
            return
        rows = cached_available_models(self.command, self.args)
        if not rows:
            try:
                rows = probe_models(self.command, self.args, cwd=self.cwd).available_rows
            except Exception:  # noqa: BLE001 - a cold CLI must not fail the turn
                rows = []
        session.models = [{"modelId": row["id"], "name": row["label"]} for row in rows]

    def _desired_agy_mode(self, bypass: bool) -> str:
        """agy's ACP mode for this state.

        ``auto`` is a real agy mode: it approves edits and safe commands, and
        the client's permission answer covers the rest. agy has no ``yolo``
        mode. ``yolo`` is only this plugin's allow-all native policy.
        """
        return "auto" if bypass else (self.config.mode or "default")

    def _sync_agy_mode(self, session: AcpSession, bypass: bool) -> None:
        """Apply the ACP mode that matches Hermes' current approval state.

        Called at session start and at the start of each turn. It is not called
        from the permission handler because the ACP server is waiting for that
        response and a nested request can deadlock.
        """
        desired = self._desired_agy_mode(bypass)
        if not desired or desired == self.agy_mode:
            return
        with self._mode_lock:
            if desired == self.agy_mode:
                return
            if session.set_mode(desired):
                self.agy_mode = desired
                self.telemetry.emit("agy_mode", mode=desired)
            else:
                self.telemetry.emit("agy_mode_failed", mode=desired)

    def _offered(self, session: AcpSession) -> list[str]:
        ids = [
            str(entry.get("modelId") or entry.get("value") or "").strip()
            for entry in session.models
        ]
        return [model_id for model_id in ids if model_id]

    @staticmethod
    def _snapshot_agrees(
        snapshot: tuple[str, str, int], *, base: str, level: str
    ) -> bool:
        """True when a snapshot's reported model and level agree with a selection.

        A value the runtime never reports (no ``thought_level`` option) cannot
        disagree, so it is not evidence of a change.
        """
        reported_model, reported_level, _generation = snapshot
        if reported_model and reported_model != base:
            return False
        if reported_level and reported_level != level:
            return False
        return True

    def _selection_still_mine(self, session: AcpSession) -> bool:
        """True while the session still reports what this conversation applied.

        A ``config_option_update`` can move the selection on its own (the user
        changed it in ``agy``, a mode switch echoed a new option list). The
        snapshot is the only witness, so a version that never confirmed the
        selection leaves the guard disarmed and the next explicit request goes
        out again.
        """
        snapshot = session.selection_snapshot()
        if snapshot[2] == self.selection_generation:
            return True
        return self._snapshot_agrees(
            snapshot, base=self.current_base, level=self.current_level
        )

    def apply_model(self, session: AcpSession, requested: str, effort: str) -> None:
        """Select the server's exact id for a base model + Hermes thinking level.

        An explicit ``reasoning_effort`` wins for a base id; with none, the
        configured ``thought_level`` stands, then the session's reported level,
        then the level this conversation last applied, then
        ``DEFAULT_THOUGHT_LEVEL``, the level a fresh ``agy`` session opens at.
        Never a forced ``high``. A composite request keeps its own level exactly,
        including when the catalog lists only its base row.
        """
        offered = self._offered(session)
        level = (
            effort_to_level(effort)
            or self.config.thought_level
            or session.config_value("thought_level")
            # A runtime with no ``thought_level`` option reports nothing here, so
            # the selection it accepted is the only record of the current level.
            or self.current_level
            or DEFAULT_THOUGHT_LEVEL
        )
        resolved = resolve_model(requested, offered, effort=level) if offered else ""
        if not resolved:
            resolved = requested if requested and not offered else ""
        if not resolved:
            return
        _folded_base, sibling_level = split_level(resolved)
        # Keep the server's exact spelling (dots, not the folded alias).
        base = resolved[: -(len(sibling_level) + 1)] if sibling_level else resolved
        requested_base, requested_level = split_level(normalize_model_id(requested))
        # A composite id carries its own level. When the catalog lists only the
        # base row, that suffix is still the request: it outranks a Hermes effort
        # that disagrees with it, and the config options are the fallback path.
        # The server's own spelling (dots and all) is what goes on the wire, so
        # the comparison folds both sides.
        own_level = requested_level if requested_base == normalize_model_id(base) else ""
        target_level = sibling_level or own_level or (level if resolved == base else "")
        if resolved == self.current_model and target_level == self.current_level:
            if self._selection_still_mine(session):
                return
        applied = False
        accepted_level = target_level
        if sibling_level:
            # A composite selection is the xhigh path: the id carries the level
            # the ``thought_level`` option refuses.
            # The pre-request snapshot version: sync_model_selection folds the
            # choice in only while the snapshot has not moved since.
            generation = session.selection_snapshot()[2]
            applied = session.set_model(resolved)
            if applied:
                # ``set_model`` answers with an empty result; fold the choice
                # into the option snapshot so an effort-less follow-up keeps this
                # level instead of reverting to the one the server last reported.
                session.sync_model_selection(
                    base=base, level=sibling_level, generation=generation
                )
        if not applied:
            applied = session.set_config("model", base or resolved)
            if applied and target_level:
                accepted_level = self._apply_thought_level(session, target_level)
        if applied:
            self.current_model = resolved
            # The level the server took, not the one that was asked for: an
            # xhigh that fell back to high must not be remembered as xhigh.
            self.current_level = accepted_level
            self.current_base = base
            # Arm the reuse guard only on a snapshot that confirms this selection.
            # An update delivered while the request was in flight reports
            # something else, so no snapshot version matches, the guard stays
            # disarmed, and the next explicit request is sent again.
            snapshot = session.selection_snapshot()
            self.selection_generation = (
                snapshot[2]
                if self._snapshot_agrees(snapshot, base=base, level=accepted_level)
                else -1
            )
            self.telemetry.emit("model_selected", model=resolved)
            if self.persist and self.record_key:
                self.store.save(
                    self.profile,
                    self.record_key,
                    SessionRecord(
                        native_session_id=session.session_id,
                        model=resolved,
                        thinking=accepted_level,
                        mode=self.config.mode,
                        compaction_fingerprint=self.compaction_fingerprint,
                        created_at=time.time(),
                        last_turn_at=time.time(),
                    ),
                )

    def _apply_thought_level(self, session: AcpSession, level: str) -> str:
        """Write the thinking level and return the one the server accepted.

        ``xhigh`` is not an offered level on a runtime whose list stops at
        ``high``: it rides as a composite id, and the offered ceiling is the next
        best thing. Nothing confirmed returns the server's own report, which may
        well be ``""``: a level nobody accepted is not remembered as one.
        """
        if session.set_config("thought_level", level):
            return level
        if level == "xhigh" and session.set_config("thought_level", "high"):
            return "high"
        return session.selection_snapshot()[1]

    # ── prompt building ────────────────────────────────────────

    @staticmethod
    def _is_continue_nudge(messages: list[dict]) -> bool:
        """Hermes nudging an empty turn: the last real message is our assistant text."""
        last: dict | None = None
        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            if str(message.get("role") or "").strip().lower() not in {"user", "assistant", "tool"}:
                continue
            last = message
            break
        if last is None or str(last.get("role") or "").strip().lower() != "assistant":
            return False
        if last.get("tool_calls"):
            return False
        return bool(_render_text(last.get("content")).strip())

    @staticmethod
    def _history_before_latest_user(messages: list[dict]) -> list[dict]:
        """Transcript strictly before the newest user turn (or all messages)."""
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if isinstance(message, dict) and str(message.get("role") or "").strip().lower() == "user":
                return messages[:index]
        return list(messages)

    @staticmethod
    def _has_prior_dialogue(messages: list[dict]) -> bool:
        """True when the transcript before its newest user turn holds any dialogue."""
        newest_user_seen = False
        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "").strip().lower()
            if role not in {"user", "assistant", "tool"}:
                continue
            if not newest_user_seen and role == "user":
                newest_user_seen = True
                continue
            return True
        return False

    def _continue_turn(self, session: AcpSession, timeout: float) -> dict[str, Any]:
        self._native_tools_active.clear()
        self.prompt = self._submit_prompt(
            session,
            [{"type": "text", "text": "Continue from where you left off and give the final answer."}],
        )
        self.prompt_started_at = time.monotonic()
        self.turn_count += 1
        self.telemetry.emit("turn_start", prompt_bytes=64, fresh=False, nudge=True)
        return self._await_turn(self.prompt, timeout)

    def _bridge_block(self) -> str:
        rows: list[str] = []
        for name in self.catalog.direct_names:
            spec = self.catalog.resolve(name)
            description = (spec.description if spec is not None else "").strip().splitlines()
            first = description[0][:140] if description else ""
            rows.append(f"{name}: {first}" if first else name)
        direct = "; ".join(rows) or "none"
        return _BRIDGE_INSTRUCTIONS.format(direct=direct)

    def _seed_blocks(
        self, messages: list[dict], text: str, images: list[dict[str, Any]] | tuple[dict[str, Any], ...] = ()
    ) -> list[dict[str, Any]]:
        system = _system_text(messages)
        preamble = _PREAMBLE.format(system=system or "(none)", bridge=self._bridge_block())
        blocks = [{"type": "text", "text": preamble}, *images]
        if text:
            blocks.append({"type": "text", "text": text})
        return blocks

    def _new_session(self, *, preserve_occupancy: bool = False) -> AcpSession:
        """Replace the native session; the durable record is dropped.

        ``preserve_occupancy`` is opt-in: a recovery or compaction rotation
        keeps the last positive native occupancy so Hermes' usage anchor still
        prices the bounded snapshot. A genuinely new conversation starts from
        zero.
        """
        if not preserve_occupancy:
            self.context_used = 0
            self.last_context_used = 0
        if self.session is not None:
            try:
                self.session.close()
            except AcpError:
                pass
        self.session = None
        self.session_fresh = False
        self.turn_count = 0
        self.current_model = ""
        self.current_level = ""
        self.current_base = ""
        if self.persist and self.record_key:
            self.store.delete(self.profile, self.record_key)
        return self.ensure_session(preserve_occupancy=preserve_occupancy)

    def _recover(
        self, messages: list[dict], text: str, *, model: str = "", effort: str = ""
    ) -> Turn:
        """Rebuild the native session and seed it with a bounded snapshot.

        No image rides a recovery: a snapshot is text-only history, and an image
        from an earlier turn is a picture agy already answered. The last native
        occupancy survives the rotation: the next fallback usage still anchors
        Hermes' estimate on it until agy reports a fresh reading. The requested
        model and effort are reapplied to the replacement session before the
        snapshot prompt is sent.
        """
        snapshot = render_snapshot(messages, max_bytes=self.config.max_snapshot_bytes)
        session = self._new_session(preserve_occupancy=True)
        bypass = _hermes_approval_bypass(self.hermes_session_key)
        self._sync_agy_mode(session, bypass)
        if model:
            self.apply_model(session, model, effort)
        self.telemetry.emit("recovery", snapshot_bytes=len(snapshot.encode()))
        blocks = self._seed_blocks(messages, text)
        if snapshot:
            blocks.append({"type": "text", "text": snapshot})
        self._native_tools_active.clear()
        self.prompt = self._submit_prompt(session, blocks, protect_history=True)
        self._claim_compaction_seed(messages)
        self.prompt_started_at = time.monotonic()
        return self.prompt

    def _claim_compaction_seed(self, messages: list[dict]) -> None:
        """Record the handoff a fresh snapshot already covers.

        Recovery and the failed-resume snapshot path rebuild the native session
        from the compacted transcript; the next user prompt must not rotate
        again for that same summary.
        """
        summary = latest_compaction_summary(messages)
        if summary is not None:
            self.compaction_fingerprint = summary.fingerprint

    def _seed_compaction_turn(
        self,
        session: AcpSession,
        messages: list[dict],
        text: str,
        images: list[dict[str, Any]],
        previous_occupancy: int,
    ) -> Turn:
        """Seed a rotated session with the bounded snapshot and this turn's prompt.

        The summary row is already in *messages*, so the snapshot is the history
        Hermes kept after compaction, never the pre-compaction transcript. The
        newest user prompt travels beside it once, with its own images; the
        snapshot itself stays text-only and inside the configured byte bound.
        """
        snapshot = render_snapshot(messages, max_bytes=self.config.max_snapshot_bytes)
        blocks = self._seed_blocks(messages, text, images)
        if snapshot:
            blocks.append({"type": "text", "text": snapshot})
        self._native_tools_active.clear()
        self.prompt = self._submit_prompt(session, blocks, protect_history=True)
        self._claim_compaction_seed(messages)
        self.prompt_started_at = time.monotonic()
        self.session_fresh = False
        self.needs_snapshot = False
        self.turn_count += 1
        self.telemetry.emit(
            "compaction_rotate",
            snapshot_bytes=len(snapshot.encode()),
            previous_occupancy=previous_occupancy,
        )
        self.telemetry.emit(
            "turn_start",
            prompt_bytes=sum(len(str(block.get("text") or "")) for block in blocks),
            fresh=True,
            images=len(images),
        )
        return self.prompt

    # ── turn ───────────────────────────────────────────────────

    def run(
        self,
        *,
        messages: list[dict],
        tools: list[dict],
        model: str,
        effort: str,
        timeout: float,
    ) -> dict[str, Any]:
        with self.lock:
            if self.cancel_requested:
                self._abort_turn_state("turn cancelled")
                raise AcpTimeout("agy turn cancelled before completion")
            if self.retired:
                raise _ConversationRetired("agy conversation retired")
            self._begin_pool_turn()
            try:
                if self.retired or self.cancel_requested:
                    self._abort_turn_state("turn cancelled")
                    raise AcpTimeout("agy turn cancelled before completion")
                return self._run_locked(
                    messages=messages,
                    tools=tools,
                    model=model,
                    effort=effort,
                    timeout=timeout,
                )
            finally:
                self._end_pool_turn()

    def _run_locked(
        self,
        *,
        messages: list[dict],
        tools: list[dict],
        model: str,
        effort: str,
        timeout: float,
    ) -> dict[str, Any]:
        if self.retired or self.cancel_requested:
            self._abort_turn_state("turn cancelled")
            raise AcpTimeout("agy turn cancelled before completion")
        self.last_native = None
        self.context_used = 0
        # A follow-up request may omit ``tools``; keep the live catalog so
        # meta-tool validation never falls back to an empty set.
        if tools:
            self.catalog = Catalog(tools, direct_names=self.config.direct_tools, hidden=_INTERNAL_HIDDEN)
            _set_catalog(self.server, self.catalog)
        had_session = self.session is not None and getattr(self.transport, "alive", True)
        session = self.ensure_session()
        bypass = _hermes_approval_bypass(self.hermes_session_key)
        self._sync_agy_mode(session, bypass)
        self.apply_model(session, model, effort)
        if self.retired or self.cancel_requested:
            if self.session_fresh:
                self._discard_unseeded_record()
            self._abort_turn_state("turn cancelled")
            raise AcpTimeout("agy turn cancelled before completion")

        action = classify_turn(messages, {call.call_id for call in self.calls.pending()})
        if (
            action.kind == "recover"
            and self.turn_count > 0
            and self.session is not None
            and self._is_continue_nudge(messages)
        ):
            return self._continue_turn(session, timeout)

        summary = latest_compaction_summary(messages)
        new_summary = (
            action.kind == "prompt_user"
            and summary is not None
            and summary.fingerprint != self.compaction_fingerprint
        )
        # A handoff rotates the native session exactly once, and only away
        # from a warm or resumed native session. A tool-result turn keeps the
        # in-flight turn it answers; the next user prompt rotates then. The
        # same summary fingerprint never rotates twice. Ephemeral
        # (``persist=False``) conversations never rotate: their one session
        # is still cold, so there is nothing stale to rotate away from.
        rotate_fingerprint = (
            summary.fingerprint
            if new_summary and self.persist and (had_session or not self.session_fresh)
            else ""
        )

        if action.kind == "resolve_tool":
            text = preserve_directives(action.result)
            self.pending_directives.extend(find_directives(text))
            self.calls.resolve(action.call_id, _mcp_result(text))
            self.emitted_calls.discard(action.call_id)
            turn = self.prompt
            if turn is None or turn.done:
                # A late tool result still has to reach the model, even when
                # the parked call already timed out and the turn completed.
                late_text = (
                    action.result
                    if action.kind == "resolve_tool"
                    else latest_user_text(messages)
                )
                turn = self._recover(messages, late_text, model=model, effort=effort)
        elif action.kind == "recover":
            turn = self._recover(messages, self._spill_text(action.text), model=model, effort=effort)
        else:
            # The newest user message is the only image source: a transcript
            # replay would make agy re-read a picture it already answered.
            latest = latest_user_turn(messages)
            images = list(latest.images) if latest is not None else []
            prompt_text = self._spill_text(action.text)
            if not prompt_text and not images:
                # The turn declared an image and extraction skipped it (a
                # remote URL, a broken file). Answer plainly instead of
                # raising, and leave the pending prompt, the fresh-session
                # flag and the snapshot request untouched: nothing was sent,
                # so the session state must not move.
                return {
                    "text": UNUSABLE_IMAGE_REPLY,
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "usage": _fallback_usage(self._native_occupancy()),
                }
            if self.prompt is not None and not self.prompt.done:
                self._abandon_calls("superseded by a new user turn")
                session.cancel()
                try:
                    self.prompt.wait(timeout=2.0)
                except AcpError:
                    pass
                self.prompt = None
            history_before_latest: list[dict] | None = None
            if self.persist and not had_session and self.session_fresh:
                if new_summary:
                    # A cold persistent session seeded from a compacted summary:
                    # this one fresh native session is the seed.
                    self.needs_snapshot = True
                elif self._has_prior_dialogue(messages):
                    # Ordinary history restored without a native record: seed a
                    # bounded snapshot of the prior dialogue, excluding the
                    # current user message sent separately so a large prompt
                    # cannot displace the history it belongs to.
                    self.needs_snapshot = True
                    history_before_latest = self._history_before_latest_user(messages)
            if rotate_fingerprint:
                # Hermes compacted its transcript. The old native session
                # still holds the pre-compaction history, so continuing it
                # keeps the full context alive; start fresh and seed the
                # summary plus the newest prompt through the bounded path.
                previous_occupancy = self._native_occupancy()
                session = self._new_session(preserve_occupancy=True)
                # Before ``apply_model`` saves the new record, so a resume of
                # this rotated session reads the handoff back and stays put.
                self.compaction_fingerprint = rotate_fingerprint
                self._sync_agy_mode(session, bypass)
                self.apply_model(session, model, effort)
                turn = self._seed_compaction_turn(
                    session, messages, prompt_text, images, previous_occupancy
                )
            else:
                fresh = self.session_fresh
                self.session_fresh = False
                text_block = [{"type": "text", "text": prompt_text}] if prompt_text else []
                blocks = (
                    self._seed_blocks(messages, prompt_text, images)
                    if fresh
                    else [*images, *text_block]
                )
                protect_history = bool(self.needs_snapshot)
                if self.needs_snapshot:
                    # The native session was unrecoverable: seed this fresh
                    # session with a bounded snapshot, never the full transcript.
                    snapshot_source = (
                        history_before_latest
                        if history_before_latest is not None
                        else messages
                    )
                    snapshot = render_snapshot(
                        snapshot_source, max_bytes=self.config.max_snapshot_bytes
                    )
                    self.needs_snapshot = False
                    self.telemetry.emit("recovery", snapshot_bytes=len(snapshot.encode()))
                    if snapshot:
                        blocks.append({"type": "text", "text": snapshot})
                self._native_tools_active.clear()
                self.prompt = self._submit_prompt(
                    session, blocks, protect_history=protect_history
                )
                self._claim_compaction_seed(messages)
                self.prompt_started_at = time.monotonic()
                self.turn_count += 1
                turn = self.prompt
                self.telemetry.emit(
                    "turn_start",
                    prompt_bytes=sum(len(str(block.get("text") or "")) for block in blocks),
                    fresh=fresh,
                    images=len(images),
                )

        return self._await_turn(turn, timeout)

    def _native_occupancy(self) -> int:
        """agy's last known native context, for a turn that has not reported one."""
        return self.context_used or self.last_context_used

    def _await_turn(self, turn: Turn, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + max(1.0, timeout)
        self.last_activity_at = time.monotonic()
        while True:
            if self.cancel_requested:
                self._abort_turn_state("turn cancelled")
                raise AcpTimeout("agy turn cancelled before completion")
            if turn.done:
                try:
                    result: PromptResult = turn.wait(timeout=5.0)
                except BaseException:
                    self._abort_turn_state("turn failed")
                    raise
                stop = str(result.stop_reason or "").strip().lower()
                if self.cancel_requested or stop in {"cancelled", "canceled"}:
                    usage = _turn_usage(
                        result.usage if isinstance(result.usage, dict) else {},
                        self.context_used,
                        self.last_context_used,
                    )
                    self.telemetry.emit(
                        "turn_end",
                        stop=result.stop_reason or "cancelled",
                        output=usage["completion_tokens"],
                    )
                    self._abort_turn_state("turn cancelled")
                    raise AcpTimeout("agy turn cancelled before completion")
                pending_directives = list(self.pending_directives)
                text = self._take_text(finish=True)
                if not text.strip():
                    text = self._native_fallback()
                self.prompt = None
                self.session_fresh = False
                self._drop_spills()
                self._native_tools_active.clear()
                if self.persist and self.session is not None and self.record_key:
                    self.store.save(
                        self.profile,
                        self.record_key,
                        SessionRecord(
                            native_session_id=self.session.session_id,
                            model=self.current_model,
                            # Keep the level: a resume with no ``thought_level``
                            # option reads it back as the session's current one.
                            thinking=self.current_level,
                            mode=self.config.mode,
                            compaction_fingerprint=self.compaction_fingerprint,
                            created_at=time.time(),
                            last_turn_at=time.time(),
                        ),
                    )
                usage = _turn_usage(result.usage, self.context_used, self.last_context_used)
                self.telemetry.emit("turn_end", stop=result.stop_reason, output=usage["completion_tokens"])
                guarded = final_text_guard(text, pending_directives) if pending_directives else text
                self.pending_directives = []
                return {
                    "text": guarded,
                    "tool_calls": [],
                    "finish_reason": _finish_reason(result.stop_reason),
                    "usage": usage,
                }
            pending = [call for call in self.calls.pending() if call.call_id not in self.emitted_calls]
            if pending:
                call = pending[0]
                self.emitted_calls.add(call.call_id)
                text = self._take_text()
                self.telemetry.emit("bridge_tool", tool=call.tool_name)
                return {
                    "text": text,
                    "tool_calls": [
                        {"id": call.call_id, "name": call.tool_name, "arguments": call.arguments}
                    ],
                    "finish_reason": "tool_calls",
                    "usage": _fallback_usage(self._native_occupancy()),
                }
            now = time.monotonic()
            stall_timeout = float(getattr(self.config, "stall_timeout", 0.0) or 0.0)
            if (
                stall_timeout > 0
                and not self._native_tools_active
                and now - self.last_activity_at > stall_timeout
            ):
                self.telemetry.emit(
                    "stall_timeout",
                    timeout=stall_timeout,
                    silent_s=round(now - self.last_activity_at, 1),
                )
                self._abort_turn_state("turn stalled")
                raise AcpTimeout(
                    f"agy turn stalled for {stall_timeout:g}s without an update"
                )
            if now > deadline:
                self._abort_turn_state("turn timed out")
                raise AcpTimeout(f"agy turn exceeded {timeout:g}s")
            time.sleep(0.05)

    def _spill_text(self, text: str) -> str:
        """Replace an oversized prompt with a small native-read instruction.

        agy drops bytes past its single-prompt cap; a file handoff preserves the
        whole message and lets agy page through it with its own read tool.
        """
        if len(text.encode("utf-8")) <= MAX_PROMPT_BYTES:
            return text
        directory = cache_dir() / "inbound"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            name = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
            path = directory / f"{name}.txt"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
            self.spill_files.append(path)
        except OSError:
            return text
        return (
            f"The user's full message is in the file {path}. Read it with your native "
            "read_file tool (use offset/limit to page through it), then carry out the "
            "request at the end of the file. Do not ask the user to resend it."
        )

    def _drop_spills(self) -> None:
        for path in self.spill_files:
            try:
                path.unlink()
            except OSError:
                pass
        self.spill_files.clear()

    def _native_fallback(self) -> str:
        """Text for a turn that ended after a native step with no assistant message.

        agy can end silently after a denied/failed native tool (its output is a
        tool update, not a text chunk). Hermes would otherwise report "no reply".
        """
        native = self.last_native
        self.last_native = None
        if native is None:
            return ""
        policy = _effective_policy(self.policy, self.hermes_session_key)
        if native.status in {"failed", "denied", "rejected"} and policy.decide(native.name) == "deny":
            return policy.deny_reason(native.name)
        if native.output.strip():
            return native.output.strip()
        if native.status in {"failed", "denied", "rejected"}:
            return f"Native `{native.name}` {native.status}."
        return ""

    def _abandon_calls(self, reason: str) -> None:
        for call in list(self.calls.pending()):
            try:
                self.calls.abandon(call.call_id, reason)
            except Exception:  # noqa: BLE001
                pass
        self.emitted_calls.clear()

    def _take_text(self, *, finish: bool = False) -> str:
        text = "".join(self.text_parts[self.text_cursor :])
        self.text_cursor = len(self.text_parts)
        if finish:
            self.text_parts = []
            self.text_cursor = 0
        return text

    def cancel(self, reason: str = "turn cancelled") -> None:
        """External cancel (interrupt, timeout, model switch): make the turn fail."""
        self.cancel_requested = True
        self.retired = True
        self._abandon_calls(reason)
        prompt = self.prompt
        if prompt is not None:
            try:
                prompt.cancel()
            except Exception:  # noqa: BLE001 - cancel must not raise
                pass

    def _raise_if_cancelled_before_prompt(self) -> None:
        if self.cancel_requested or self.retired:
            self._abort_turn_state("turn cancelled")
            raise AcpTimeout("agy turn cancelled before completion")

    def _discard_unseeded_record(self) -> None:
        if self.persist and self.record_key:
            self.store.delete(self.profile, self.record_key)
        self.compaction_fingerprint = ""

    def _submit_prompt(
        self, session: AcpSession, blocks: list[dict], *, protect_history: bool = False
    ) -> Turn:
        try:
            self._raise_if_cancelled_before_prompt()
            return session.prompt(blocks)
        except BaseException:
            if protect_history:
                self._discard_unseeded_record()
            raise

    def _abort_turn_state(self, reason: str) -> None:
        """Clear everything a failed/cancelled/stalled turn may have left."""
        prompt = self.prompt
        self.prompt = None
        self.cancel_requested = False
        self.session_fresh = False
        self.retired = True
        self._drop_spills()
        self._take_text(finish=True)
        self.pending_directives = []
        self._native_tools_active.clear()
        self._abandon_calls(reason)
        if prompt is not None and not prompt.done:
            try:
                if self.session is not None:
                    self.session.cancel()
            except Exception:  # noqa: BLE001 - best effort
                pass
        self._touch_pool()

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.retired = True
            self._drop_spills()
            self._abandon_calls("conversation closed")
            try:
                try:
                    self.server.close()
                except Exception:  # noqa: BLE001
                    pass
                if self.session is not None:
                    try:
                        self.session.close(timeout=3.0)
                    except AcpError:
                        pass
            finally:
                # An interrupt during bridge or native close must not strand
                # the child process.
                try:
                    self.pool.release(self.pool_key)
                except Exception:  # noqa: BLE001
                    pass
                self.session = None


class _ConversationRetired(AcpClosed):
    """Raised when a queued request reaches a conversation being replaced."""


def _finish_reason(stop_reason: str) -> str:
    value = str(stop_reason or "").lower()
    if value in {"max_tokens", "max_messages"}:
        return "length"
    return "stop"


def _set_catalog(server: Any, catalog: Catalog) -> None:
    setter = getattr(server, "set_catalog", None)
    if callable(setter):
        try:
            setter(catalog)
            return
        except Exception:  # noqa: BLE001
            pass
    for attr in ("catalog", "_catalog", "tool_catalog"):
        if hasattr(server, attr):
            try:
                setattr(server, attr, catalog)
                return
            except Exception:  # noqa: BLE001
                pass


class _ConversationRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, Conversation] = {}
        self._pool: ProcessPool | None = None
        self._key_locks: dict[str, list] = {}

    @contextmanager
    def _key_lock(self, key: str):
        with self._lock:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[key] = entry
            entry[1] += 1
            lock = entry[0]
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._lock:
                current = self._key_locks.get(key)
                if current is entry:
                    entry[1] -= 1
                    if entry[1] <= 0:
                        self._key_locks.pop(key, None)

    def get(
        self,
        *,
        key: str,
        cwd: str,
        config: AgyConfig,
        command: str,
        args: list[str],
        persist: bool = True,
    ) -> Conversation:
        with self._key_lock(key):
            retired: Conversation | None = None
            with self._lock:
                if self._pool is None:
                    self._pool = ProcessPool(command, args, idle_ttl=config.idle_ttl)
                existing = self._items.get(key)
                if existing is not None and not existing.retired:
                    return existing
                if existing is not None:
                    self._items.pop(key, None)
                    retired = existing
            if retired is not None:
                retired.close()
            with self._lock:
                pool = self._pool
                if pool is None:
                    raise AcpError("agy bridge registry is closed")
                conversation = Conversation(
                    key=key,
                    profile=PROFILE,
                    cwd=cwd,
                    config=config,
                    pool=pool,
                    store=SessionStore(),
                    telemetry=Telemetry(enabled=config.telemetry),
                    command=command,
                    args=args,
                    persist=persist,
                )
                self._items[key] = conversation
                return conversation

    def get_by_key(self, key: str) -> Conversation | None:
        with self._lock:
            return self._items.get(key)

    def evict(self, key: str, conversation: Conversation | None = None) -> bool:
        """Drop a conversation by identity; keep its durable native-session record."""
        with self._key_lock(key):
            with self._lock:
                existing = self._items.get(key)
                if existing is None:
                    return False
                if conversation is not None and existing is not conversation:
                    return False
                del self._items[key]
            existing.close()
            return True

    def close(self) -> None:
        with self._lock:
            items = list(self._items.values())
            self._items.clear()
            pool = self._pool
            self._pool = None
            self._key_locks.clear()
        for item in items:
            item.close()
        if pool is not None:
            pool.close_all()

    def snapshot(self) -> list[Conversation]:
        with self._lock:
            return list(self._items.values())

    def reap(self) -> int:
        # Capture the cutoff before inspecting activity. A turn that starts or
        # parks after this point refreshes its pool clock past the cutoff, so
        # the later expiration scan cannot treat it as idle.
        cutoff = time.monotonic()
        with self._lock:
            pool = self._pool
            conversations = list(self._items.values())
        if pool is None:
            return 0
        protected = {conversation.pool_key for conversation in conversations if conversation.is_active()}
        return pool.reap_idle(protected=protected, now=cutoff)


_REGISTRY = _ConversationRegistry()


def _reaper() -> None:
    while True:
        time.sleep(60.0)
        try:
            _REGISTRY.reap()
        except Exception:  # noqa: BLE001
            pass


threading.Thread(target=_reaper, name="agy-bridge-reaper", daemon=True).start()


def _close_registry() -> None:
    try:
        _REGISTRY.close()
    except Exception:  # noqa: BLE001
        pass


atexit.register(_close_registry)


class _DualModeCompletionCreate:
    """Keep sync calls immediate and return an awaitable surface on an event loop."""

    def __init__(self, client: "AgyClient") -> None:
        self._client = client

    def __call__(self, **kwargs: Any) -> Any:
        # An awaited call is deferred to ``asyncio.to_thread``, where the worker
        # thread no longer carries the caller's name. Capture it here so
        # ``bg-review`` isolation survives that hop on an event loop.
        caller_thread = str(threading.current_thread().name or "")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._client._create_chat_completion(caller_thread=caller_thread, **kwargs)
        return _AsyncCompletion(
            lambda: self._client._create_chat_completion(caller_thread=caller_thread, **kwargs),
            stream=bool(kwargs.get("stream", False)),
        )


class _AsyncCompletion:
    def __init__(self, call: Any, *, stream: bool) -> None:
        self._call = call
        self._stream = stream

    async def _resolve(self) -> Any:
        result = await asyncio.to_thread(self._call)
        if self._stream and isinstance(result, list):
            async def iterate():
                for chunk in result:
                    yield chunk

            return iterate()
        return result

    def __await__(self):
        return self._resolve().__await__()




class AgyClient:
    """The client Hermes constructs from ``ProviderProfile.create_client``."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        command: str = "agy",
        args: list[str] | tuple[str, ...] = ("acp", "--stdio"),
        default_headers: dict[str, str] | None = None,
        acp_cwd: str | None = None,
        **kwargs: Any,
    ) -> None:
        del default_headers, kwargs
        self.api_key = api_key or "agy"
        self.base_url = base_url or "acp://agy"
        self.command = command or "agy"
        self.args = list(args or ("acp", "--stdio"))
        self.cwd = str(acp_cwd or _resolve_cwd())
        self.config = load_config()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_DualModeCompletionCreate(self)))
        self.is_closed = False
        self._keys: set[str] = set()
        self._inflight: dict[Conversation, int] = {}
        self._inflight_lock = threading.Lock()
        self._cancel_generation = 0

    def _conversation(self, messages: list[dict], *, ephemeral_key: str = "") -> Conversation | None:
        key = ephemeral_key or conversation_key(messages, self.cwd)
        if not key:
            key = "anon:" + hashlib.sha256(
                (self.cwd + "\0" + _key_material(messages[-1] if messages else {})).encode()
            ).hexdigest()[:32]
        self._keys.add(key)
        return _REGISTRY.get(
            key=key,
            cwd=self.cwd,
            config=self.config,
            command=self.command,
            args=self.args,
            persist=not ephemeral_key,
        )

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict] | None = None,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        timeout: float | None = None,
        reasoning_effort: str | None = None,
        caller_thread: str = "",
        **_: Any,
    ) -> Any:
        del tool_choice, _
        # Normalize everything before allocation so the ephemeral cleanup guard
        # covers acquisition and dispatch alike.
        request_messages = list(messages or [])
        request_tools = list(tools or [])
        request_model = str(model or PLACEHOLDER_MODEL)
        effort = str(reasoning_effort or "")
        request_timeout = _effective_timeout(timeout, self.config.turn_timeout)
        # Hermes caches auxiliary clients, so the auxiliary scope must be read
        # at dispatch, not when the client was constructed. The automatic
        # background review reuses the main session key on a ``bg-review``
        # thread; it gets the same one-shot isolation so it cannot share or
        # close the main conversation. ``caller_thread`` is the name captured
        # before any ``asyncio.to_thread`` hop.
        ephemeral_key = _auxiliary_conversation_key() or _background_review_conversation_key(
            thread_name=caller_thread
        )
        try:
            outcome = None
            with self._inflight_lock:
                cancel_generation = self._cancel_generation
            for attempt in range(2):
                conversation = self._conversation(request_messages, ephemeral_key=ephemeral_key)
                if conversation is None:
                    raise AcpError("agy bridge: could not derive a conversation identity")
                if ephemeral_key.startswith(_BACKGROUND_REVIEW_KEY_PREFIX):
                    # The review prompt says "the conversation above" but a fresh
                    # native session has none of it: seed the bounded snapshot once
                    # so the review can read the session it was spawned for.
                    conversation.needs_snapshot = True
                with self._inflight_lock:
                    cancelled = self._cancel_generation != cancel_generation
                    if not cancelled:
                        self._inflight[conversation] = self._inflight.get(conversation, 0) + 1
                if cancelled:
                    raise AcpTimeout("agy turn cancelled before completion")
                try:
                    try:
                        outcome = conversation.run(
                            messages=request_messages,
                            tools=request_tools,
                            model=request_model,
                            effort=effort,
                            timeout=request_timeout,
                        )
                        break
                    except _ConversationRetired:
                        _REGISTRY.evict(conversation.key, conversation)
                        with self._inflight_lock:
                            cancelled = self._cancel_generation != cancel_generation
                        if attempt == 0 and not cancelled:
                            continue
                        if cancelled:
                            raise AcpTimeout("agy turn cancelled before completion")
                        raise
                    except (AcpClosed, AcpTimeout):
                        _REGISTRY.evict(conversation.key, conversation)
                        raise
                finally:
                    with self._inflight_lock:
                        count = self._inflight.get(conversation, 0) - 1
                        if count > 0:
                            self._inflight[conversation] = count
                        else:
                            self._inflight.pop(conversation, None)
            if outcome is None:
                raise AcpError("agy bridge: no conversation outcome")
            usage = outcome.get("usage") or {}
            text = str(outcome.get("text") or "")
            calls = [
                {
                    "id": str(call.get("id") or ""),
                    "name": str(call.get("name") or ""),
                    "arguments": call.get("arguments")
                    if isinstance(call.get("arguments"), str)
                    else json.dumps(call.get("arguments") or {}, ensure_ascii=False, separators=(",", ":")),
                }
                for call in (outcome.get("tool_calls") or [])
            ]
            reason = str(outcome.get("finish_reason") or "stop")
            if stream:
                chunks: list[Any] = []
                if text:
                    chunks.append(text_delta(request_model, text))
                if calls:
                    chunks.extend(tool_call_chunks(request_model, calls))
                else:
                    chunks.append(finish_chunk(request_model, reason))
                chunks.append(usage_chunk(request_model, usage))
                return chunks
            return completion_response(
                request_model,
                text,
                calls,
                usage,
                reason,
            )
        finally:
            if ephemeral_key:
                # One-shot: release the bridge, native session and child now
                # instead of leaving one of each per auxiliary or review call
                # behind. Acquisition may have failed before the registry had an
                # entry, so eviction is safe and still drops the key. The
                # discard is a finally: a failed eviction must not leave the
                # key in the client's cancellation set.
                try:
                    _REGISTRY.evict(ephemeral_key)
                finally:
                    self._keys.discard(ephemeral_key)

    def close(self) -> None:
        self.is_closed = True

    def cancel(self) -> None:
        targets: list[Conversation] = []
        with self._inflight_lock:
            self._cancel_generation += 1
            seen: set[int] = set()
            for conversation in self._inflight:
                if id(conversation) not in seen:
                    seen.add(id(conversation))
                    targets.append(conversation)
            for key in list(self._keys):
                conversation = _REGISTRY.get_by_key(key)
                if conversation is None or id(conversation) in seen:
                    continue
                seen.add(id(conversation))
                prompt = conversation.prompt
                if (prompt is not None and not prompt.done) or conversation.calls.pending():
                    targets.append(conversation)
        for conversation in targets:
            conversation.cancel()
