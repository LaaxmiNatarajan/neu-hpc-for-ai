#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/env.sh"
TARGET="$ROOT/distributed/mock_all_to_all.py"
if [[ ! -f "$TARGET" ]]; then
  echo "Missing $TARGET. Implement the two-GPU dispatch/combine test first." >&2
  exit 2
fi
if [[ "$GPU_COUNT" -lt 2 ]]; then
  echo "Set GPU_COUNT=2 or greater." >&2
  exit 2
fi
exec torchrun --standalone --nnodes=1 --nproc_per_node=2 "$TARGET"
