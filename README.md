# hermes-agy-bridge

A Hermes model-provider plugin for Google Antigravity. It registers the
provider `agy` and drives the official `agy acp` runtime.

The plugin runs one persistent `agy acp --stdio` child per Hermes
conversation. Hermes keeps the chat transcript, `agy` keeps the native
session, and turns send only the delta. Hermes tools reach `agy` through a
loopback MCP server, so `agy` can call them as real tool calls. Native read
tools and the native tool loop continue to work.

## Requirements

- Hermes 0.21.6 or newer.
- The official `agy` CLI, signed in with your Google account.
- Python 3.14, standard library only. No extra Python packages.

## Install

```bash
git clone https://github.com/newtonapple/hermes-agy-bridge.git
cd hermes-agy-bridge
./scripts/install.sh
hermes plugins enable agy-provider
hermes gateway restart
```

The installer copies the plugin to
`${HERMES_HOME:-~/.hermes}/plugins/model-providers/zz-agy/`. The directory name
matters. `zz-agy` sorts after the older `antigravity-acp` plugin, which also
claims the `agy` alias.

If `antigravity-acp` is installed, disable it while this provider is active:

```bash
hermes plugins disable antigravity-acp-provider
```

Validate the install:

```bash
hermes plugins validate ~/.hermes/plugins/model-providers/zz-agy
hermes plugins doctor ~/.hermes/plugins/model-providers/zz-agy
```

Expected: the doctor reports `provider(s): agy`.

## Select the provider

In the CLI:

```bash
hermes model
```

Pick `Antigravity (agy)` and a base model. Hermes' thinking level is a
separate setting. The plugin maps it to `agy`'s matching sibling:
`low`, `medium`, `high` or `xhigh`.

Non-interactive:

```bash
hermes --provider agy -m gemini-3.8-flash-low -z "Reply with exactly: AGY_OK"
```

The model list comes from `agy`'s own `session/new` response. On `agy`
1.5.27 it contains nine base models. A full composite id such as
`gemini-3.8-flash-high` still works if an existing config uses one.

## Update

Reinstall with the same command. The installer replaces the plugin files and
leaves each profile's `config.json` alone.

```bash
cd hermes-agy-bridge
git pull
./scripts/install.sh
hermes gateway restart
```

## Several Hermes profiles

```bash
./scripts/install.sh --all-profiles
```

That installs into `~/.hermes` and every directory under
`~/.hermes/profiles/`. For one profile:

```bash
./scripts/install.sh --profile work
```

Enable the provider and disable `antigravity-acp` in each profile:

```bash
for home in ~/.hermes ~/.hermes/profiles/*/; do
  home="${home%/}"
  HERMES_HOME="$home" hermes plugins enable agy-provider
  HERMES_HOME="$home" hermes plugins disable antigravity-acp-provider
done
hermes gateway restart
```

The default gateway is a multiplexer. One restart reloads every profile.

## Configuration

Create `config.json` next to the plugin. Every field is optional.

```json
{
  "native_policy": "routed",
  "mode": "default",
  "thought_level": "",
  "idle_ttl": 1800,
  "max_snapshot_bytes": 65536,
  "telemetry": true,
  "turn_timeout": 900,
  "stall_timeout": 420,
  "bridge_park_timeout": 150,
  "bridge_escalate_after": 120,
  "bridge_poll_timeout": 110
}
```

Environment overrides:

| Variable | Field |
| --- | --- |
| `AGY_NATIVE_POLICY` | `native_policy` |
| `AGY_MODE` | `mode` |
| `AGY_THOUGHT_LEVEL` | `thought_level` |
| `AGY_IDLE_TTL` | `idle_ttl` |
| `AGY_MAX_SNAPSHOT_BYTES` | `max_snapshot_bytes` |
| `AGY_TELEMETRY` | `telemetry` |
| `AGY_TURN_TIMEOUT` | `turn_timeout` |
| `AGY_STALL_TIMEOUT` | `stall_timeout` |
| `AGY_BRIDGE_PARK_TIMEOUT` | `bridge_park_timeout` |
| `AGY_BRIDGE_ESCALATE_AFTER` | `bridge_escalate_after` |
| `AGY_BRIDGE_POLL_TIMEOUT` | `bridge_poll_timeout` |
| `AGY_DIRECT_TOOLS` | `direct_tools` |
| `AGY_BIN` | path to the `agy` binary |

Native tool policy:

| Mode | Native read | Native edit | Native shell | Bridge tools |
| --- | --- | --- | --- | --- |
| `routed` | allow | deny | deny | allow |
| `auto_edit` | allow | allow | deny | allow |
| `yolo` | allow | allow | allow | allow |
| `readonly` | allow | deny | deny | allow |

`routed` is the default. `call_mcp_tool` is allowed in every mode because
those calls run through Hermes' own tool loop.

`mode` accepts agy's real ACP modes: `default`, `accept-edits`, `auto` and
`plan`.

### Approval mapping

agy has four real ACP modes: `default`, `accept-edits`, `auto` and `plan`.
There is no yolo mode in agy.

| Hermes state | agy ACP mode | Native permission answer |
| --- | --- | --- |
| Off, `/yolo`, or `--yolo` | `auto` | allow |
| Manual or Smart | `mode`, default `default` | `native_policy` |

`native_policy: "yolo"` is this plugin's allow-all policy name, not an agy
mode. Smart does not map to agy `auto` because native `agy` tools never pass
through Hermes' smart assessment.

The full mapping, the mid-session behavior and what can still block are in
[docs/PERMISSIONS.md](docs/PERMISSIONS.md).

## How it works

`agy` owns the transcript. Hermes sends only the new user message, or the
result of a parked tool call. The child and native session stay warm. After a
restart the plugin calls `session/load` with the saved session id. It never
replays the Hermes transcript.

Hermes tools are exposed over a loopback MCP server. The plugin advertises a
small direct set plus `hermes_tool_search`, `hermes_tool_info`,
`hermes_tool_call`, and the bridge-owned `bridge_poll_result`. An MCP call
parks and becomes a real Hermes tool call. The next Hermes request resolves the
parked call with the tool result.

MCP and plugin tools stay deferred behind Hermes' own `tool_search`,
`tool_describe` and `tool_call`. Those three are not direct tools and their
schemas never enter `tools/list`; they are ordinary catalog entries, so the
same pair reaches them. For a Notion or Atlassian tool that the direct search
cannot see, call `hermes_tool_call` with
`{"name": "tool_search", "arguments_json": "{\"queries\": [\"notion pages\"]}"}`,
then `tool_describe` only if a schema is needed, then `tool_call` with
`{"calls": [{"name": "...", "arguments": {...}}]}`. Hermes executes those
tools; the bridge only parks and returns them. An empty `hermes_tool_search`
result includes that exact shape, so a missing direct match does not mean the
capability is unavailable. This is the same proxy rule as the Pi bridge's
`bridge_tool_info` / `bridge_call_tool` pair, which keeps Pi's builtin MCP and
`tool_search` tools (`PI_BUILTIN_MCP_PATHS`) behind the pair instead of
declaring them eagerly.

Direct tools are advertised with `_meta.antigravity/alwaysLoad` so their
schemas stay eager; argument aliases such as `path` for `file_path` are
normalized when unambiguous, and missing required arguments return an error
with the tool signature instead of parking a doomed call.

A turn that stops producing any ACP update for `stall_timeout` seconds (420
by default, 0 disables) is cancelled and fails with a timeout so Hermes can
retry or switch models instead of hanging on an upstream stream stall. A turn
with a native tool still running is not treated as stalled. A cancelled turn
never masquerades as a normal reply.

A tool that is still running after `bridge_escalate_after` seconds (120 by
default) answers `STILL RUNNING` with a call id instead of failing. Most tool
calls finish inside that window, so they keep the direct path with no extra
model turn and poll; a 20-second window would add both to the 50-110 second
terminal calls the live session runs. The call stays parked; the model polls
`bridge_poll_result` until the Hermes tool result settles it.
`bridge_park_timeout` remains a cap on the initial synchronous wait for config
compatibility. A settled result is kept until its poll takes it, so a slow tool
does not lose its result to a timed-out request.

Context length comes from `agy`'s `usage_update.size` and is cached per model.
The plugin does not invent a window. A single ACP prompt is capped by `agy` at
roughly 190 KB. Larger messages are written to a private file and read by
`agy`'s own `read_file` tool.

OpenUI lines such as `::preview{...}` and `::openui{...}`, and `MEDIA:` lines,
pass through unchanged.

## Limitations

- Long tools use the poll handshake instead of a synchronous wait. The bridge
  does not implement the reference bridge's three-poll turn-end handoff: the
  model is told to keep polling until the result lands, and a call that stays
  running past the bridge's lifetime is abandoned on close.
- Images attached to the newest user message are forwarded to `agy` as native
  ACP image blocks (data URLs, local paths and `file://` URLs, Anthropic and ACP
  block shapes). The format of a local file comes from its bytes, never its
  suffix, and the bytes have to add up: a file that is only a signature, one that
  declares its canvas and carries no pixel data, one that stops part-way through
  the picture, and anything that is not a regular file are skipped. Remote
  `http(s)` image URLs are skipped, never fetched, and a single image is capped at
  20 MiB decoded. A data URL is decoded verbatim, comma to the end, so a payload
  that needs trimming is skipped like any other malformed one. A turn whose only
  image is skipped answers with a note that nothing was sent, instead of an error.
  Tool-result images are not forwarded.
- A full 1M context has to be built over several turns or read from files.
  `agy` rejects a single prompt larger than its cap.

## Tests

```bash
./scripts/test.sh
```

The tests use a fake ACP server and a fake MCP client. They spend no quota.
They cover the transport, model selection, tool bridge, directives, history,
recovery and the provider facade.

## Credits

The architecture follows
[estebanforge/pi-antigravity-bridge](https://github.com/estebanforge/pi-antigravity-bridge),
an MIT-licensed Pi extension. See `docs/COMPARISON.md` for the differences and
`THIRD_PARTY_NOTICES.md` for its license.

## License

MIT. See `LICENSE`.
