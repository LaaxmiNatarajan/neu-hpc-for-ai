#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/env.sh"
cd "$ROOT"
if [[ ! -f "$MODAL_VLLM_FILE" ]]; then
  echo "Missing $MODAL_VLLM_FILE. Set MODAL_VLLM_FILE to your vLLM AIPerf Modal entry point." >&2
  exit 2
fi
exec modal run "$MODAL_VLLM_FILE"
