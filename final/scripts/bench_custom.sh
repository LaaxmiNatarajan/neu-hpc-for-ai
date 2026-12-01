#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/env.sh"
cd "$ROOT"
if [[ ! -f "$MODAL_CUSTOM_FILE" ]]; then
  echo "Missing $MODAL_CUSTOM_FILE. Set MODAL_CUSTOM_FILE to your custom AIPerf Modal entry point." >&2
  exit 2
fi
exec modal run "$MODAL_CUSTOM_FILE"
