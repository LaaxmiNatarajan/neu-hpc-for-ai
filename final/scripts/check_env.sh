#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

echo "Python: $(python --version 2>&1)"
python - <<'PY'
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}:", torch.cuda.get_device_name(i))
except Exception as exc:
    print("PyTorch check failed:", exc)
PY

if command -v modal >/dev/null 2>&1; then
  modal --version
else
  echo "Modal CLI not found (okay for local-only development)."
fi
