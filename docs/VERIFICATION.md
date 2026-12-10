# Verification

These results come from one machine running `agy` 1.5.27, Hermes 1.0.0 and
macOS on arm64. Rerun the checks on your own install.

## Automated suite

```bash
./scripts/test.sh
```

Expected: 331 tests pass.

## Plugin registration

```bash
hermes plugins validate "$HERMES_HOME/plugins/model-providers/zz-agy"
hermes plugins doctor "$HERMES_HOME/plugins/model-providers/zz-agy"
```

Expected: the doctor reports `provider(s): agy`.

## Text turn

```bash
hermes --provider agy -m gemini-3.8-flash-low -z "Reply with exactly: AGY_OK"
```

Expected output: `AGY_OK`.

## Base model and thinking level

```bash
hermes --provider agy -m gemini-4-neon --reasoning xhigh -z "Reply with exactly: BASE_XHIGH_OK"
hermes --provider agy -m gemini-4-neon --reasoning medium -z "Reply with exactly: BASE_MEDIUM_OK"
```

Expected outputs: `BASE_XHIGH_OK` and `BASE_MEDIUM_OK`. Telemetry under
`$HERMES_HOME/cache/agy-bridge/telemetry.jsonl` records `model_selected` as
`gemini-4-neon-xhigh` and `gemini-4-neon-medium`.

## Hermes tool bridge

```bash
hermes --provider agy -m gemini-3.8-flash-low \
  -z "Use the Hermes tool search_files to find README.md, then reply with its first heading line."
```

Expected: the heading from `README.md`. Telemetry records a `bridge_tool`
event. The full path is `agy` to the loopback MCP server, the parked call,
Hermes' `search_files`, the result and the final text.

## Resume

The direct client smoke script kills the child between turns:

```bash
python scripts/smoke_live.py \
  --model gemini-3.8-flash-low \
  --prompt "Reply with exactly: AGY_OK" \
  --second "What exact word did I ask you to reply with in my first message? Reply with that word only." \
  --restart
```

Expected: turn 1 returns `AGY_OK`, then the registry closes, then turn 2
returns `AGY_OK` from the loaded native session.

## Context

`agy` reports `usage_update.size` as 1,048,576. The plugin stores that value in
`$HERMES_HOME/cache/agy-bridge/context.json`. The first turn may use Hermes'
fallback until the value is known.

A single prompt is capped by `agy` at roughly 190 KB. A 349 KB message is
written to a file and read with `read_file`. The live test returned the expected
needle from a 349 KB document.

## Desktop widget check

The `render_widget` tool is registered on the Desktop platform only. In the
Desktop, select a base model under `Antigravity (agy)`, ask for a small
InfraMap, and confirm that the reply contains one `::preview{...}` or
`::openui{...}` line. Ask for an export and confirm a `MEDIA:` file card.

## Approval mapping

agy has no yolo mode. Its ACP session supports `default`, `accept-edits`,
`auto` and `plan`, and per-request allow or deny. The plugin maps Hermes'
approval bypass to agy's real `auto` mode plus an allow answer.

The default test profile has `approvals.mode: off`. With that setting:

```bash
hermes --provider agy -m gemini-3.8-flash-low \
  -z "Use ONLY your native run_command tool to run 'echo HERMES_YOLO_OK'. Do not use any MCP or Hermes tool. Reply with only the command output."
```

Expected output: `HERMES_YOLO_OK`. Telemetry records `session_new`, then
`agy_mode` with `mode: auto`, then a completed `run_command`.

The non-bypass path is covered by unit tests: `default` mode and the configured
`native_policy` apply, so `routed` denies native shell and edit tools.

## User images

`agy` receives images as native ACP image blocks, not as file paths. A live
check with a one-pixel PNG:

```bash
hermes chat --oneshot \
  -q "What colour is the single pixel in this image? Reply with one of: red, green, blue, magenta, yellow." \
  --image /tmp/px7a2e.png \
  --provider agy -m gemini-3.8-flash-low
```

The assistant answered `magenta`, which matches the file. Telemetry recorded
`turn_start` with `images: 1`, proving the image block reached the ACP prompt.
The file name did not contain a colour hint.

`provider.model_capabilities` marks the base models as vision capable so
Hermes' `image_input_mode: auto` chooses native image parts. The provider-wide
`supports_vision` flag alone does not control user attachments.
