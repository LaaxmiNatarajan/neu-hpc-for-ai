#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FINAL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

source "$SCRIPT_DIR/env.sh"
cd "$FINAL_DIR"

PIDS=()

cleanup() {
    echo
    echo "[LAUNCHER] Stopping load balancer and API workers..."
    for pid in "${PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${PIDS[@]:-}"; do
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Run on a CUDA host." >&2
    exit 1
fi

AVAILABLE_GPUS="$(nvidia-smi --list-gpus | wc -l)"
if (( GPU_COUNT > AVAILABLE_GPUS )); then
    echo "ERROR: GPU_COUNT=$GPU_COUNT but only $AVAILABLE_GPUS GPUs are visible." >&2
    exit 1
fi

if ! command -v uvicorn >/dev/null 2>&1; then
    echo "ERROR: uvicorn is not installed." >&2
    exit 1
fi

python -c "import httpx" || {
    echo "ERROR: httpx is missing. Install it with: pip install httpx" >&2
    exit 1
}

echo "============================================================"
echo "Launching $GPU_COUNT API workers and one load balancer"
echo "Model: $MODEL_ID"
echo "Dtype: $DTYPE"
echo "Max batch size per worker: $MAX_BATCH_SIZE"
echo "Public load balancer: $HOST:$PORT"
echo "Worker ports: $WORKER_PORT_BASE .. $((WORKER_PORT_BASE + GPU_COUNT - 1))"
echo "============================================================"

for ((i=0; i<GPU_COUNT; i++)); do
    worker_port=$((WORKER_PORT_BASE + i))

    echo "[LAUNCHER] Starting worker $i on GPU $i, port $worker_port"

    CUDA_VISIBLE_DEVICES="$i" \
    MODEL_ID="$MODEL_ID" \
    DTYPE="$DTYPE" \
    MAX_BATCH_SIZE="$MAX_BATCH_SIZE" \
    MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    BLOCK_SIZE="$BLOCK_SIZE" \
    EOS_ENABLED="$EOS_ENABLED" \
    USE_CUTILE_MOE="$USE_CUTILE_MOE" \
    ATTENTION_IMPLEMENTATION="$ATTENTION_IMPLEMENTATION" \
    uvicorn inference_server.serve:app \
        --host "$WORKER_HOST" \
        --port "$worker_port" \
        --log-level info &

    PIDS+=("$!")
done

echo "[LAUNCHER] Starting load balancer on port $PORT"

GPU_COUNT="$GPU_COUNT" \
WORKER_HOST="$WORKER_HOST" \
WORKER_PORT_BASE="$WORKER_PORT_BASE" \
uvicorn load_balancer:app \
    --host "$HOST" \
    --port "$PORT" \
    --log-level info &

PIDS+=("$!")

echo
echo "[LAUNCHER] Processes:"
for pid in "${PIDS[@]}"; do
    echo "  PID $pid"
done
echo
echo "[LAUNCHER] Public API: http://$HOST:$PORT"
echo "[LAUNCHER] Press Ctrl+C to stop all processes."

wait -n "${PIDS[@]}"
echo "[LAUNCHER] A process exited; shutting down the stack."
