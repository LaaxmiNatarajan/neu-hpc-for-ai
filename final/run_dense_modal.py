"""Serve the dense Qwen3 inference API on one Modal H200 GPU."""

import os
import modal

app = modal.App("qwen3-dense-inference")

MODEL_ID = "Qwen/Qwen3-4B"
GPU_TYPE = "H200"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.10.0",
        "transformers==5.20.2",
        "accelerate",
        "sentencepiece",
        "fastapi",
        "uvicorn",
        "httpx",
    )
    .add_local_dir("final", remote_path="/root/final")
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=3600,
)
@modal.asgi_app()
def dense_api():
    import sys

    sys.path.insert(0, "/root/final")

    os.environ.update({
        "MODEL_ID": MODEL_ID,
        "DTYPE": "bfloat16",
        "MAX_BATCH_SIZE": "2",
        "MAX_MODEL_LEN": "2048",
        "BLOCK_SIZE": "16",
        "EOS_ENABLED": "false",
        "USE_CUTILE_MOE": "false",
        "ATTENTION_IMPLEMENTATION": "sdpa",
    })

    import torch

    print("=" * 72)
    print("MODAL DENSE QWEN3 API")
    print("=" * 72)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", MODEL_ID)

    from inference_server.serve import app as api_app

    print("[READY] Dense Qwen3 API initialized.")
    return api_app
