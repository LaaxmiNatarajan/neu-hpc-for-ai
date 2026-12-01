#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/env.sh"
TARGET="$ROOT/dense/run.py"
if [[ ! -f "$TARGET" ]]; then
  echo "Missing $TARGET. Add your dense Qwen3 entry point before running." >&2
  exit 2
fi
exec python "$TARGET" --model "$MODEL_ID" --host "$HOST" --port "$PORT"
