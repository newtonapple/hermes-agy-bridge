#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
AGENT_DIR="${HERMES_AGENT_DIR:-$HOME/.hermes/hermes-agent}"
if [ -x "$AGENT_DIR/venv/bin/python" ]; then
  PY="$AGENT_DIR/venv/bin/python"
fi
exec "$PY" -m unittest discover -s tests -t . -v "$@"
