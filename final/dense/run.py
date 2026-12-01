"""CLI entry point for single-GPU dense Qwen3 inference."""

import argparse
import os
import sys
from pathlib import Path


# Make final/ importable regardless of the caller's working directory.
FINAL_DIR = Path(__file__).resolve().parents[1]
if str(FINAL_DIR) not in sys.path:
    sys.path.insert(0, str(FINAL_DIR))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch a single-GPU Qwen3 continuous-batching API server."
    )

    parser.add_argument(
        "--model",
        default=os.getenv("MODEL_ID", "Qwen/Qwen3-4B"),
        help="Hugging Face model ID or local model path.",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "0.0.0.0"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
    )
    parser.add_argument(
        "--dtype",
        default=os.getenv("DTYPE", "bfloat16"),
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=int(os.getenv("MAX_BATCH_SIZE", "2")),
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=int(os.getenv("MAX_MODEL_LEN", "2048")),
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=int(os.getenv("BLOCK_SIZE", "16")),
    )
    parser.add_argument(
        "--attention-implementation",
        default=os.getenv("ATTENTION_IMPLEMENTATION", "sdpa"),
        choices=["eager", "sdpa", "flash_attention_2"],
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.port < 1 or args.port > 65535:
        raise SystemExit("--port must be between 1 and 65535")

    if args.max_batch_size < 1:
        raise SystemExit("--max-batch-size must be at least 1")

    if args.max_model_len < 1:
        raise SystemExit("--max-model-len must be at least 1")

    if args.block_size < 1:
        raise SystemExit("--block-size must be at least 1")

    # The existing serve module reads configuration from environment
    # variables when Uvicorn imports it.
    os.environ["MODEL_ID"] = args.model
    os.environ["DTYPE"] = args.dtype
    os.environ["MAX_BATCH_SIZE"] = str(args.max_batch_size)
    os.environ["MAX_MODEL_LEN"] = str(args.max_model_len)
    os.environ["BLOCK_SIZE"] = str(args.block_size)
    os.environ["ATTENTION_IMPLEMENTATION"] = (
        args.attention_implementation
    )

    import uvicorn

    print("=" * 72)
    print("DENSE QWEN3 INFERENCE SERVER")
    print("=" * 72)
    print("Model:", args.model)
    print("Address:", f"http://{args.host}:{args.port}")
    print("Batch size:", args.max_batch_size)
    print("Maximum sequence length:", args.max_model_len)
    print("KV block size:", args.block_size)
    print("Dtype:", args.dtype)
    print("Attention:", args.attention_implementation)
    print("GPU workers: 1")

    uvicorn.run(
        "inference_server.serve:app",
        host=args.host,
        port=args.port,
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()
