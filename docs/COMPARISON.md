# Comparison with pi-antigravity-bridge

Reference: [estebanforge/pi-antigravity-bridge](https://github.com/estebanforge/pi-antigravity-bridge),
version 1.22.0. That project is a Pi extension. This project applies the same
architecture to Hermes.

## Shared design

| Area | Both projects |
| --- | --- |
| Runtime | Start only the official `agy acp` child. No credential files, no direct Google HTTP. |
| Turns | Keep one persistent native session per conversation and send only the delta. |
| Resume | Call `session/load` on a fresh child. Never replay the full transcript. |
| Tools | Expose host tools over a loopback MCP server. Park the MCP call and return a real host tool call. |
| History | Keep a bounded projection for recovery. Leave the transcript inside `agy`. |
| Native tools | Treat them as normal events. A policy decides read, edit and shell. |
| Model catalog | Read it live from `agy`. |

## Deferred and MCP tools

Both bridges keep the direct tool list small. The Pi bridge never declares an
extension tool's schema eagerly: `bridge_tool_info` lists and describes the
proxied set, and `bridge_call_tool` invokes one. Pi 1.x builtin MCP and
`tool-search` tools are not core builtins, so `PI_BUILTIN_MCP_PATHS` routes
them through that same pair (`src/bridge-catalog.ts`, `extensions/index.ts`).

Hermes adds one more deferral layer: its MCP and plugin tools live behind
Hermes' `tool_search` / `tool_describe` / `tool_call`. This plugin applies the
same proxy rule rather than exposing them directly. The three host tools are
ordinary deferred catalog entries, not direct tools: their schemas stay out of
`tools/list`, and `hermes_tool_info` is the only way to inspect them. agy runs
`tool_search`, `tool_describe` and `tool_call` through
`hermes_tool_search` / `hermes_tool_info` / `hermes_tool_call`; Hermes executes
them, and the bridge only parks and returns each call. A no-match
`hermes_tool_search` answer carries the exact `hermes_tool_call` shape, so an
empty direct catalog does not read as an unavailable capability and does not
push the model to a browser.

The engines differ underneath: Pi's `tool_search` call runs pi-side and
activates the deferred MCP tools before the next tool call, while Hermes keeps
deferred tools behind `tool_call` and dispatches them inside its own tool loop.
Neither bridge declares MCP schemas up front.

## Context window

The Pi bridge sets `contextWindow: 1_000_000` on every model in `models.ts`.
Its comment says `agy` does not expose the real per-model window in
`agy models`, so it uses the documented Gemini ceiling.

This plugin reads `usage_update.size` from the ACP stream, 1,048,576 on `agy`
1.5.27, and stores it per model in `cache/agy-bridge/context.json`. It returns
`None` before `agy` reports a value, so Hermes keeps its own fallback for the
first turn. The value follows `agy`, not a constant.

## Usage and context occupancy

The Pi bridge replaces `total_tokens` with `turn.contextUsed`, which comes from
`usage_update.used`. It also clamps `input + cacheRead` so Pi's overflow
detector does not trigger on billing totals that span several model inferences.

This plugin does the same with the occupancy frame while keeping ACP's raw
per-turn response counts in `prompt_tokens`, `prompt_tokens_details.cached_tokens`
and `total_tokens`. When a fresh or retained occupancy reading is positive it
maps `usage_update.used` to `initial_prompt_tokens` (occupancy minus reported
completion, because Hermes adds completion when anchoring) and caps
`initial_cached_tokens` at the context prompt. Hermes reads the initial fields
for compaction and the usage anchor, so cumulative cache reads across internal
inferences cannot trigger early compaction. With no occupancy reading the raw
billing fields stand. Hermes lacks a separate context-completion field, so when
cumulative billed output reaches occupancy the anchor cannot also match
occupancy exactly; preflight pressure still prefers the anchored total, while
Hermes' compressor verdict reads the prompt-only part.

## Single prompt size

The Pi bridge does not spill oversized prompts. Pi turns are delta only and
usually small, so the `agy` cap does not come up often.

This plugin handles it. `agy` truncates a single ACP prompt at roughly 190 KB,
and reports the omitted bytes. The client writes a larger user message to
`cache/agy-bridge/inbound/<hash>.txt` with mode `0600` and tells `agy` to read
it with its native `read_file` tool. A 349 KB live prompt returned the correct
answer.

## Long-running bridge tools

The Pi bridge has a longer path for slow tools. `agy` abandons an MCP request
at about 180 seconds. After about 20 seconds the bridge answers `STILL RUNNING`
with a `callId`. The `bridge_poll_result` tool waits up to 110 seconds and
polls. After three still-running answers the result is handed off as the next
message. Escalated calls get 30 minutes.

This plugin now uses the same handshake for its normal path, with a longer
early-ack window. A `tools/call` waits `bridge_escalate_after` (120 seconds by
default): the live session's terminal calls often run 50-110 seconds, so a
20-second window would add a model turn and a poll to each one. A call that has
not settled answers `STILL RUNNING` with its call id and stays parked. The model
calls `bridge_poll_result`, which waits up to `bridge_poll_timeout` (110
seconds) and returns the real Hermes tool result as soon as the Hermes tool
settles it. The poll tool is bridge-owned, listed in `tools/list`, never
routed to Hermes, and hidden from a Hermes tool of the same name. A settled
result stays available until a poll takes it, and a still-running call is
never removed by a poll timeout.

This plugin does not implement the Pi bridge's three-poll turn-end handoff or
its 30-minute escalated TTL. The provider prompt tells the model to keep
polling until the result arrives, and bridge close abandons an outstanding
call.

## Model selection

The Pi bridge collapses Gemini and Claude models to a base slug with a thinking
toggle, passes `--effort`, and sets `maxTokens: 65_536`.

This plugin also uses a base model plus a thinking level, but resolves the pair
to an exact composite id and calls `session/set_model`. That path also reaches
`xhigh`, which the `thought_level` option does not offer. It does not declare
an output cap.

## History sync

The Pi bridge keeps content-addressed history entries, checkpoints and prefix
hashes. It plans `continue`, `rebuild` or `resume`. It handles images and has a
digest fallback.

This plugin uses a smaller projection: roles, text, tool names and tool
results. It assigns stable call ids and renders a 64 KiB `<HISTORY>` snapshot
when the native session is gone. Both designs avoid a full transcript replay.
The Pi version detects divergence and rebuilds only when needed.

## MCP server and directives

The Pi bridge uses the Node MCP SDK with a per-request stateless transport,
protocol-version clamping and approval routes. Pi has no OpenUI or `MEDIA:`
directive, so the bridge does not carry one.

This plugin uses a standard-library `ThreadingHTTPServer` with the subset of
MCP that `agy` uses. It keeps the `::preview`, `::openui` and `MEDIA:` lines
that Hermes renders.

## Credit

The Pi bridge is MIT licensed. Copyright (c) 2026 EstebanForge. The full
notice is in `THIRD_PARTY_NOTICES.md`.
