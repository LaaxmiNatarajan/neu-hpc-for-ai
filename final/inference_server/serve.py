"""Production entrypoint for one GPU-backed inference API worker."""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inference_server.continuous_batch_engine import (
    VectorizedContinuousBatchEngine,
)
from inference_server.openai_server import create_app


def env_int(name, default, minimum=1):
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def env_bool(name, default=False):
    value = os.getenv(name, str(default)).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-4B")
DTYPE_NAME = os.getenv("DTYPE", "bfloat16").lower()
MAX_BATCH_SIZE = env_int("MAX_BATCH_SIZE", 2)
MAX_MODEL_LEN = env_int("MAX_MODEL_LEN", 2048)
BLOCK_SIZE = env_int("BLOCK_SIZE", 16)
EOS_ENABLED = env_bool("EOS_ENABLED", False)
USE_CUTILE_MOE = env_bool("USE_CUTILE_MOE", False)
ATTENTION_IMPLEMENTATION = os.getenv("ATTENTION_IMPLEMENTATION", "sdpa")

DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

if DTYPE_NAME not in DTYPE_MAP:
    raise ValueError(
        f"Unsupported DTYPE={DTYPE_NAME!r}. "
        f"Choose one of: {', '.join(DTYPE_MAP)}"
    )

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU is visible. Run this entrypoint on a CUDA-enabled host."
    )

torch.cuda.set_device(0)
DEVICE_NAME = torch.cuda.get_device_name(0)
MODEL_DTYPE = DTYPE_MAP[DTYPE_NAME]

print("=" * 72)
print("QWEN3 INFERENCE WORKER STARTUP")
print("=" * 72)
print("Model:", MODEL_ID)
print("GPU:", DEVICE_NAME)
print("PyTorch:", torch.__version__)
print("Dtype:", MODEL_DTYPE)
print("Max batch size:", MAX_BATCH_SIZE)
print("Max sequence length:", MAX_MODEL_LEN)
print("KV block size:", BLOCK_SIZE)
print("Attention:", ATTENTION_IMPLEMENTATION)
print("CUDA Tile MoE:", USE_CUTILE_MOE)

print("\n[1/4] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("\n[2/4] Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=MODEL_DTYPE,
    device_map="cuda",
    attn_implementation=ATTENTION_IMPLEMENTATION,
)
model.eval()

if USE_CUTILE_MOE:
    if getattr(model.config, "model_type", "") != "qwen3_moe":
        raise ValueError(
            "USE_CUTILE_MOE=true requires a Qwen3 MoE model; "
            f"found model_type={getattr(model.config, 'model_type', None)!r}"
        )

    print("\n[3/4] Installing CUDA Tile MoE expert implementation...")
    from moe.hf_integration import install_cutile_moe

    replaced = install_cutile_moe(model)
    if replaced <= 0:
        raise RuntimeError(
            "CUDA Tile installation found no compatible MoE expert modules."
        )
    print("CUDA Tile expert modules installed:", replaced)
else:
    print("\n[3/4] CUDA Tile MoE installation skipped.")

print("\n[4/4] Creating continuous-batching engine...")
engine = VectorizedContinuousBatchEngine(
    model=model,
    tokenizer=tokenizer,
    max_batch_size=MAX_BATCH_SIZE,
    max_seq_len=MAX_MODEL_LEN,
    block_size=BLOCK_SIZE,
    eos_enabled=EOS_ENABLED,
)

app = create_app(
    engine=engine,
    tokenizer=tokenizer,
    model_name=MODEL_ID,
)

print("\n[READY] Inference application initialized.")
print("Allocated KV cache MiB:", round(engine.cache.memory_mib(), 2))
