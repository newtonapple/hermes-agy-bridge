# Permissions

There are two approval layers plus the host tool path. They do not replace each
other.

1. Hermes approval mode. Manual, Smart or Off, with the built-in `/yolo` and
   `--yolo` session and process bypasses.
2. The plugin's native policy. `routed`, `auto_edit`, `yolo` or `readonly`,
   applied to tools that `agy` runs itself.
3. The host tool bridge. `agy` calls `call_mcp_tool`, the plugin parks the call
   and returns a real Hermes tool call, and Hermes decides whether to run it.

The plugin registers no commands and no hooks. `/yolo` is a Hermes command, not
a plugin command.

## Hermes approval states

| Desktop mode or flag | Hermes value | Bypass active |
| --- | --- | --- |
| Manual | `approvals.mode: manual` | no |
| Smart | `approvals.mode: smart` | no |
| Off | `approvals.mode: off` | yes |
| `/yolo on` | session toggle | yes for that session |
| `/yolo off` | clears the session toggle | depends on the stored mode and `--yolo` |
| `--yolo` | process start | yes for the process |
| unset | Hermes default | no |

Off and `/yolo on` both reach the same check:
`approval.gate.is_approval_bypass_active_for_session`. `/yolo` is useful when
the stored mode is Manual or Smart. It is not needed when Off is already
selected.

## Mapping to agy

| Hermes state | agy ACP mode | Native permission answer |
| --- | --- | --- |
| Bypass active | `auto` | allow |
| Bypass inactive | `config.mode`, default `default` | `native_policy`, default `routed` |

agy has four real ACP modes: `default`, `accept-edits`, `auto` and `plan`.
There is no `yolo` mode in agy. `auto` approves edits and safe commands and
asks before irreversible actions. The plugin answers those asks with allow when
Hermes is in bypass.

`native_policy: "yolo"` is this plugin's allow-all policy name. It is not an
agy mode. It answers allow even when Hermes is not in bypass.

Smart does not map to agy `auto`. Smart assesses Hermes tool actions. Native
`agy` tools never pass through that gate, so Smart uses `default` and
`native_policy: routed`.

## What bypass does not remove

| Layer | Still active under Off or `/yolo` |
| --- | --- |
| Plugin `native_policy` | No, bypass wins |
| agy ACP mode | Set to `auto` |
| agy hard rules, sandbox or command policy | Yes |
| A permission frame with no allow option | Yes, the plugin fails closed |
| Hermes hardline self-protection | Yes |
| A tool's own checks or errors | Yes |

The plugin does not launch `agy` with `--dangerously-skip-permissions`. Off
maps to agy `auto` plus an allow answer, not to a full binary-level bypass.
agy can still refuse an action through its own limits.

Because bypass wins, `native_policy: "readonly"` is not enforced while Off or
`/yolo` is active. That is a current limitation.

## Mid-session changes

The plugin checks Hermes at the start of each turn for the ACP mode and on each
native permission request for the answer.

- `/yolo on` selects agy `auto` on the next turn and allows later native
  permission requests immediately.
- `/yolo off` restores `config.mode` on the next turn and applies
  `native_policy` to later requests. A tool already running is not interrupted.
- With `approvals.mode: off`, `/yolo off` does not end bypass. Change the stored
  mode to Manual or Smart if you want the native policy to apply.
- Changes to `config.json` or `AGY_NATIVE_POLICY` apply to new conversations.
- The permission handler never sends an ACP config request. The server is
  waiting for the permission response, so a nested request can deadlock. The
  ACP mode is synced at the start of the turn instead.

## Common setups

| Goal | Setting |
| --- | --- |
| No plugin gate on native tools | Desktop Off, or `/yolo on` with Manual or Smart |
| Native read allowed, native edit and shell denied | Manual or Smart, `native_policy: routed` |
| Native edits allowed, native shell denied | Manual or Smart, `native_policy: auto_edit` |
| Native read only even under Hermes bypass | Not supported today, bypass wins |
| Allow every native tool regardless of Hermes | `native_policy: yolo` |
| Gate everything through Hermes tools | Manual or Smart, `native_policy: readonly`, use bridge tools |

The bridge tools are always allowed through `call_mcp_tool` because they become
real Hermes calls. Hermes then applies its own approval mode and hardline
checks.
