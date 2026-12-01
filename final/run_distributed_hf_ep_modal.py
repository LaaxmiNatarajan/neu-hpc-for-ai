import os
import subprocess
import sys

import modal


app = modal.App("qwen3-moe-two-gpu-distributed-ep-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.10.0",
        "numpy",
        "cuda-tile[tileiras]",
        "transformers==5.20.2",
        "accelerate",
        "huggingface_hub",
        "safetensors",
    )
    .add_local_file(
        "final/moe/cutile_expert.py",
        "/root/final/moe/cutile_expert.py",
    )
    .add_local_file(
        "final/moe/__init__.py",
        "/root/final/moe/__init__.py",
    )
    .add_local_file(
        "final/distributed/distributed_hf_integration.py",
        "/root/final/distributed/distributed_hf_integration.py",
    )
    .add_local_file(
        "final/distributed/run_distributed_hf_worker.py",
        "/root/final/distributed/run_distributed_hf_worker.py",
    )
)


@app.function(image=image, gpu="H200:2", timeout=3600)
def run_distributed():
    import torch

    print("=" * 72, flush=True)
    print("MODAL TWO-H200 DISTRIBUTED QWEN3 TEST", flush=True)
    print("=" * 72, flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA:", torch.version.cuda, flush=True)
    print("Visible GPUs:", torch.cuda.device_count(), flush=True)

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            f"Expected 2 visible GPUs, got {torch.cuda.device_count()}."
        )

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=2",
        "/root/final/distributed/run_distributed_hf_worker.py",
    ]

    print("\nLaunching:", " ".join(command), flush=True)

    subprocess.run(
        command,
        check=True,
        env=os.environ.copy(),
    )


@app.local_entrypoint()
def main():
    run_distributed.remote()
