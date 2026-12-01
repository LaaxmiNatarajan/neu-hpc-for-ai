#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/env.sh"
TARGET="$ROOT/distributed/run_ep.py"
if [[ ! -f "$TARGET" ]]; then
  echo "Missing $TARGET. Implement the expert-parallel entry point first." >&2
  exit 2
fi
if [[ "$GPU_COUNT" -lt 1 ]]; then
  echo "GPU_COUNT must be at least 1." >&2
  exit 2
fi
exec torchrun --standalone --nnodes=1 --nproc_per_node="$GPU_COUNT" "$TARGET" \
  --model "$MOE_MODEL_ID" --world-size "$GPU_COUNT"
