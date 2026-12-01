#!/usr/bin/env bash
# Shared configuration for local and multi-GPU inference workers.

export MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B}"
export MOE_MODEL_ID="${MOE_MODEL_ID:-Qwen/Qwen3-30B-A3B}"

export GPU_COUNT="${GPU_COUNT:-2}"
export PORT="${PORT:-8000}"
export HOST="${HOST:-0.0.0.0}"

# KV cache capacity is reserved during engine initialization.
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-2}"
export BLOCK_SIZE="${BLOCK_SIZE:-16}"

export DTYPE="${DTYPE:-bfloat16}"
export EOS_ENABLED="${EOS_ENABLED:-false}"
export USE_CUTILE_MOE="${USE_CUTILE_MOE:-false}"
export ATTENTION_IMPLEMENTATION="${ATTENTION_IMPLEMENTATION:-sdpa}"

export MODAL_CUSTOM_FILE="${MODAL_CUSTOM_FILE:-run_load_balancer_modal.py}"
export MODAL_VLLM_FILE="${MODAL_VLLM_FILE:-benchmarks/modal_vllm_aipref.py}"

# Internal API worker ports. The public load balancer listens on PORT.
export WORKER_PORT_BASE="${WORKER_PORT_BASE:-$((PORT + 1))}"
export WORKER_HOST="${WORKER_HOST:-127.0.0.1}"
