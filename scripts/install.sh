#!/usr/bin/env bash
# Install or reinstall the agy provider in one Hermes home.
set -euo pipefail

src="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/install.sh                  install into $HERMES_HOME, default ~/.hermes
  ./scripts/install.sh --all-profiles   install into ~/.hermes and ~/.hermes/profiles/*
  ./scripts/install.sh --profile NAME   install into ~/.hermes/profiles/NAME
  ./scripts/install.sh --dir PATH       install into PATH

After installing, enable the provider and restart the gateway:
  hermes plugins enable agy-provider
  hermes gateway restart
USAGE
}

targets=()
case "${1:-}" in
  --all-profiles)
    targets=("$HOME/.hermes")
    for dir in "$HOME"/.hermes/profiles/*/; do
      [ -d "$dir" ] && targets+=("${dir%/}")
    done
    ;;
  --profile)
    if [ -z "${2:-}" ]; then usage >&2; exit 2; fi
    targets=("$HOME/.hermes/profiles/$2")
    ;;
  --dir)
    if [ -z "${2:-}" ]; then usage >&2; exit 2; fi
    targets=("$2")
    ;;
  --help|-h)
    usage; exit 0
    ;;
  "")
    targets=("${HERMES_HOME:-$HOME/.hermes}")
    ;;
  *)
    echo "Unknown argument: $1" >&2
    usage >&2
    exit 2
    ;;
esac

for home in "${targets[@]}"; do
  if [ ! -f "$home/config.yaml" ]; then
    echo "Skip, no config.yaml: $home" >&2
    continue
  fi
  dst="$home/plugins/model-providers/zz-agy"
  mkdir -p "$dst"
  rsync -a --delete \
    --exclude '.git/' \
    --exclude '.gitignore' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude 'config.json' \
    --exclude 'tests/' \
    --exclude '.venv/' \
    "$src/" "$dst/"
  echo "Installed: $dst"
done

cat <<'NEXT'

Next:
  hermes plugins enable agy-provider
  hermes plugins disable antigravity-acp-provider   # it claims the agy alias
  hermes gateway restart
NEXT
