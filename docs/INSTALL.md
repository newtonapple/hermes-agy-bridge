# Install and verify

## Requirements

- Hermes 0.21.6 or newer.
- The official `agy` CLI, signed in with your Google account. Run `agy` once
  interactively if you have not signed in.
- Python 3.14. The plugin uses the standard library only.

## Install the plugin

```bash
git clone https://github.com/newtonapple/hermes-agy-bridge.git
cd hermes-agy-bridge
./scripts/install.sh
```

The installer writes to
`${HERMES_HOME:-~/.hermes}/plugins/model-providers/zz-agy/`. It does not copy
the tests or a local `config.json`.

The directory name is `zz-agy`, not `agy`. The `agy` alias has to register
after the older `antigravity-acp` plugin, and the plugin loader reads
directories in sorted order.

## Enable the provider

```bash
hermes plugins enable agy-provider
```

If `antigravity-acp` is installed, disable it while this provider is active:

```bash
hermes plugins disable antigravity-acp-provider
```

Both plugins claim the `agy` alias and the same model ids. Keep
`antigravity-acp` installed if you want a fallback, but do not enable both at
the same time.

## Restart the gateway

```bash
hermes gateway restart
hermes gateway list
```

The default gateway is a multiplexer. One restart reloads every profile it
serves.

## Select the provider

```bash
hermes model
```

Pick `Antigravity (agy)` and a base model such as `gemini-4-neon`. Set
Hermes' thinking level separately. The plugin maps it to the matching `agy`
sibling: `low`, `medium`, `high` or `xhigh`.

Non-interactive:

```bash
hermes --provider agy -m gemini-3.8-flash-low -z "Reply with exactly: AGY_OK"
```

A full composite id such as `gemini-3.8-flash-high` still works if an existing
config uses one.

## Install for several profiles

```bash
./scripts/install.sh --all-profiles
```

That covers `~/.hermes` and every directory under `~/.hermes/profiles/`. For
one profile:

```bash
./scripts/install.sh --profile work
```

Enable the provider and disable the conflicting provider in each profile:

```bash
for home in ~/.hermes ~/.hermes/profiles/*/; do
  home="${home%/}"
  HERMES_HOME="$home" hermes plugins enable agy-provider
  HERMES_HOME="$home" hermes plugins disable antigravity-acp-provider
done
hermes gateway restart
```

## Validate

```bash
hermes plugins validate ~/.hermes/plugins/model-providers/zz-agy
hermes plugins doctor ~/.hermes/plugins/model-providers/zz-agy
```

Expected: the doctor reports `provider(s): agy`.

## Reinstall

Run the installer again. It replaces the plugin files and leaves each
profile's `config.json` alone.

```bash
cd hermes-agy-bridge
git pull
./scripts/install.sh
hermes gateway restart
```

## Troubleshooting

**The provider is missing from the model picker.** Run
`hermes plugins enable agy-provider` for the profile the client uses, then
restart the gateway. In the Desktop, click `Refresh models`.

**`agy` is not found.** Put the official binary on `PATH` or set `AGY_BIN`.
Run `agy` once to finish sign-in.

**Selecting `agy` uses the old provider.** `antigravity-acp` still claims the
`agy` alias. Disable it and restart the gateway.

**The Desktop says `permission_denied` with `field=subscription`.** That
refusal comes from Hermes' Desktop session authority, not from this plugin.
Open a new chat or restart the Desktop after the gateway reconnects.

## Rollback

```bash
hermes plugins disable agy-provider
hermes plugins enable antigravity-acp-provider
hermes gateway restart
```

To remove the files as well:

```bash
rm -rf ~/.hermes/plugins/model-providers/zz-agy
```
