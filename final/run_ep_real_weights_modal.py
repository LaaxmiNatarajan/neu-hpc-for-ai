import modal

app = modal.App("qwen3-moe-real-weight-expert-parallel")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.10.0",
        "numpy",
        "cuda-tile[tileiras]",
        "transformers==5.20.2",
        "huggingface_hub",
        "safetensors",
    )
    .add_local_file(
        "final/distributed/run_ep_real_weights.py",
        "/root/run_ep_real_weights.py",
    )
    .add_local_file(
        "final/moe/cutile_expert.py",
        "/root/cutile_expert.py",
    )
)


def launch(gpu_count: int):
    import subprocess
    import torch

    print("=" * 68)
    print("QWEN3 REAL-WEIGHT EXPERT-PARALLEL TEST")
    print("=" * 68)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("CUDA Tile:", __import__("importlib").metadata.version("cuda-tile"))
    print("Visible GPUs:", torch.cuda.device_count())
    print("Requested GPUs:", gpu_count)

    assert torch.cuda.device_count() == gpu_count, (
        f"Expected {gpu_count} GPUs, got {torch.cuda.device_count()}"
    )

    subprocess.run(
        [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={gpu_count}",
            "/root/run_ep_real_weights.py",
            "--model",
            "Qwen/Qwen3-30B-A3B",
            "--world-size",
            str(gpu_count),
            "--num-tokens",
            "128",
            "--layer",
            "0",
        ],
        check=True,
    )


@app.function(image=image, gpu="H200:2", timeout=3600)
def run_two_gpu():
    launch(2)


@app.function(image=image, gpu="H200:4", timeout=3600)
def run_four_gpu():
    launch(4)


@app.function(image=image, gpu="H200:8", timeout=3600)
def run_eight_gpu():
    launch(8)


@app.local_entrypoint()
def main(gpu_count: int = 2):
    runners = {
        2: run_two_gpu,
        4: run_four_gpu,
        8: run_eight_gpu,
    }

    if gpu_count not in runners:
        raise ValueError("gpu_count must be 2, 4, or 8")

    print(f"Launching real-weight test with {gpu_count} H200 GPUs")
    runners[gpu_count].remote()
