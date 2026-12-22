# Architecture

## Components

| Path | Role |
| --- | --- |
| `provider.py` | Registers the Hermes provider profile `agy`. Resolves the launch command and model catalog. |
| `client.py` | The OpenAI-client facade Hermes calls. Owns the conversation state machine and turn loop. |
| `acp/transport.py` | JSON-RPC 2.0 over the official `agy acp --stdio` child. Framing, requests, permissions and process teardown. |
| `acp/session.py` | `session/new`, `session/load`, `session/prompt`, cancellation and config options. |
| `acp/events.py` | Maps ACP `session/update` frames to text, native tool and usage events. |
| `models.py` | Live model discovery, base model selection and thinking-level resolution. |
| `bridge/catalog.py` | The progressive tool catalog exposed over MCP. |
| `bridge/calls.py` | Parked MCP calls and their results. |
| `bridge/server.py` | Loopback Streamable HTTP MCP server. |
| `bridge/native_policy.py` | Permission decisions for `agy`'s native tools. |
| `bridge/directives.py` | Preserves OpenUI and `MEDIA:` lines. |
| `history/projection.py` | Canonical message projection and turn classification. |
| `history/snapshots.py` | Bounded recovery snapshot. |
| `runtime/session_store.py` | Maps a Hermes conversation to a native session id. |
| `runtime/process_pool.py` | One warm `agy` child per conversation. |
| `runtime/telemetry.py` | JSONL counters with no prompt text. |
| `openai_shapes.py` | OpenAI completion and stream chunk objects. |

## Turn lifecycle

1. Hermes calls `client.chat.completions.create` with the message list and the
   active tools.
2. The client derives a conversation key from the gateway session, or from the
   workspace and opening messages when no gateway session exists.
3. `history.classify_turn` decides one action:
   - `prompt_user`: send only the latest user text.
   - `resolve_tool`: resolve the parked MCP call with the tool result.
   - `recover`: start a fresh native session and seed it with a bounded
     `<HISTORY>` snapshot.
4. On a fresh native session the prompt starts with the Hermes system prompt
   and the bridge instructions. A warm session gets only the new text.
   Images attached to the newest user message ride as ACP
   `{"type":"image","data":...,"mimeType":...}` blocks before the text. History
   and recovery snapshots never replay images, and tool-result images are not
   forwarded.
5. The client waits for one of two outcomes:
   - a new parked bridge call, which becomes a real Hermes tool call and ends
     the assistant message with `finish_reason="tool_calls"`;
   - the ACP turn completes, which returns text, usage and a stop reason.
6. A new user message while a prompt is in flight abandons the parked calls,
   cancels the old turn and starts a new one on the same session. An external
   cancel (interrupt, timeout or model switch) makes the in-flight call fail
   instead of returning a fallback tool result as a successful reply.
7. A silent turn with no ACP update for `stall_timeout` (420 seconds by default)
   is cancelled with a timeout; a native tool still in progress is not counted
   as a stall. This keeps an upstream stream stall from hanging the turn for
   Hermes' full 1800-second non-streaming limit.

Native tool events never retire the session. They update telemetry and, when a
turn ends without assistant text, may supply a short fallback message.

## Compaction

Hermes can rewrite its transcript around a compaction summary. Continuing the
old native `agy` session would keep the pre-compaction context alive, so the
client detects the handoff, starts one fresh native session per summary and
seeds it through the same bounded snapshot path. The summary fingerprint is
stored with the session record, so a resumed process does not rotate again for
the same handoff. The last positive native occupancy survives the rotation and
is reported through `initial_prompt_tokens`, keeping Hermes' estimate anchored
while the fresh session has no usage reading yet.

## Model selection

`agy` exposes two axes. `configOptions.model` holds the base ids and
`configOptions.thought_level` holds the thinking levels. `models.availableModels`
lists the combinations.

The Hermes picker shows the base ids. Hermes' thinking level arrives as
`reasoning_effort`. The client resolves `base + level` to the exact composite
id and calls `session/set_model`. If a level is not offered, it uses the
nearest offered sibling. A composite id supplied by an existing config is
used exactly as written.

The provider profile implements `build_api_kwargs_extras` so Hermes puts
`reasoning_effort` on the request. `setup_reasoning_efforts` returns the levels
for each family.

## Context and usage

`agy` reports the session window in `usage_update.size`. The plugin records it
per model in `cache/agy-bridge/context.json` and returns it from
`get_model_context_length`. It returns `None` before `agy` reports a value, so
Hermes keeps its own fallback for the first turn. The plugin never invents a
window.

`usage_update.used` is the live context occupancy. The ACP prompt response
carries billing totals across several model inferences, so the plugin keeps
those raw response fields for billing and reports occupancy through
`initial_prompt_tokens`, with `initial_cached_tokens` capped at the context
prompt. Hermes' usage anchor adds completion to the initial prompt, so the
plugin sets the initial prompt to occupancy minus the reported completion;
prompt plus completion then equals native occupancy. That is the split Hermes
uses for Gemini long decodes: compaction and the usage anchor read the initial
fields, while Hermes normalizes the raw response fields into session totals.

Two Hermes limitations remain. Hermes uses the same `completion_tokens` for
billing and for the anchor, so when cumulative billed output is at least the
native occupancy the initial prompt is clamped to 1 and the anchor is slightly
above occupancy; a fully exact split needs an upstream context-completion
override. Hermes also passes only the initial prompt to its post-compaction
verdict and budget rearm, though preflight pressure and compaction decisions
use the anchored prompt-plus-completion total. A rotated session keeps the last
occupancy anchor until a fresh positive reading arrives.

`agy` truncates a single ACP prompt at roughly 190 KB. The client writes a
larger user message to `cache/agy-bridge/inbound/<hash>.txt` with mode `0600`
and tells `agy` to read it with its native `read_file` tool. The file is
removed when the turn settles.

## Tool bridge

Each conversation keeps one warm `agy` child. The idle reaper refreshes a
child's clock on turn activity and skips conversations with an active or
parked turn, so a long turn cannot lose its child mid-flight. Only genuinely
idle children close after `idle_ttl`; the next turn resumes the native session
on a fresh child.

The bridge exposes a small direct set plus three meta tools and the
bridge-owned poll tool:

- `hermes_tool_search` returns matching tool names and descriptions.
- `hermes_tool_info` returns full schemas, up to 20 at a time.
- `hermes_tool_call` runs any other Hermes tool by name.
- `bridge_poll_result` fetches the result of a call that answered STILL
  RUNNING. It is answered by the bridge itself and is hidden from Hermes tools.

Hermes' own `tool_search`, `tool_describe` and `tool_call` are deferred catalog
entries, never direct tools: their schemas do not appear in `tools/list` and
`hermes_tool_info` is the only way to inspect them. For MCP and plugin tools
that the direct catalog never sees, agy runs Hermes' discovery tools through
the meta pair: `hermes_tool_call` with `{"name": "tool_search",
"arguments_json": "{\"queries\": [...]}"}`, then `tool_describe` for a schema,
then `tool_call` with `{"calls": [{"name": ..., "arguments": {...}}]}`.
Hermes executes all three; the bridge only parks and returns them. An empty
`hermes_tool_search` result carries the same call shape so a no-match answer
does not read as "capability unavailable". This mirrors the Pi bridge's
`bridge_tool_info` / `bridge_call_tool` proxy for Pi's builtin MCP and
`tool_search` tools (`PI_BUILTIN_MCP_PATHS`).

An MCP `tools/call` parks a call with a random id and waits
`bridge_escalate_after` (120 seconds by default, under the 150-second park
budget and below agy's ~180-second MCP wall). If Hermes settles it inside that
window, the real result returns directly. Otherwise the request answers a
non-error `STILL RUNNING` text with the call id and the call stays parked. The
provider returns an OpenAI tool call for the real Hermes tool. Hermes executes
it and sends the result on the next request. The client resolves the parked
call with that result; a `bridge_poll_result` request blocked on the same call
wakes and returns the result on the agy turn that is still open. A settled
result is retained until a poll takes it. A still-running call is never removed
by a poll timeout; abandon and bridge close settle or drop it. The server never
executes a Hermes tool itself.

Direct entries in `tools/list` carry `_meta.antigravity/alwaysLoad` so agy
keeps their schemas eager on runtimes that otherwise lazy-load MCP tools; the
meta tools and `bridge_poll_result` stay lazy. Tool arguments are normalized
through unambiguous schema aliases (`path` to `file_path`, `CommandLine` to
`command`, and similar), and a call missing a required key returns an `isError`
naming the rendered tool signature instead of parking an unrunnable call.

The MCP listener binds to `127.0.0.1` on a random port with a per-session
token. `agy` reaches it through the `mcpServers` entry in `session/new` and
`session/load`. Every child environment merges `localhost`, `127.0.0.1` and
`::1` into both `NO_PROXY` and `no_proxy`, so an inherited proxy setting cannot
route loopback bridge traffic off-box.

## Native policy

`bridge/native_policy.py` answers `session/request_permission` frames. Native
read tools are allowed. Mutating tools depend on the mode. Bridge calls are
allowed in every mode because Hermes decides what those tools may do.

Hermes' approval state is a second input. Off, `/yolo` and `--yolo` select
agy's real `auto` ACP mode and answer native permission requests with allow.
Outside bypass, the configured `mode` and `native_policy` apply. The check runs
at the start of each turn and on each permission request, so a mid-session
toggle affects the next turn and later requests. The plugin never sends a
config request from inside the permission handler because the ACP server is
waiting for that response.

The full state matrix, Smart's difference from agy `auto`, and the limits that
survive bypass are in [PERMISSIONS.md](PERMISSIONS.md).

## Recovery

The session store keeps only a native session id, the model, the thinking
level, the compaction fingerprint and timestamps. It never stores prompt text.
When `session/load` fails, the client deletes the record and starts a new
session with a snapshot capped at `max_snapshot_bytes`, 64 KiB by default. The
snapshot keeps the newest messages and drops or clips older ones.

Hermes' automatic background memory/skill review runs on a `bg-review` thread
under the main session key. It is isolated into a one-shot ephemeral
conversation, seeded once with the bounded snapshot, so it cannot share or
close the main turn's native session.

## Security and ToS

The plugin starts only the installed `agy` binary. It does not read, copy or
upload `agy` credentials, cookies or tokens. It does not call a Google
endpoint. Authentication and quota remain inside `agy`.

The loopback MCP server requires a bearer token and binds to `127.0.0.1`.
Telemetry stores counters and ids, not prompts or tool arguments.

## Tests

The suite uses a fake ACP server and a fake MCP client. It spends no quota.

```bash
./scripts/test.sh
```
