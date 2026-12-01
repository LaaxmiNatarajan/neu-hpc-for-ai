import modal

app = modal.App("qwen3-moe-expert-parallel")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.10.0", "numpy")
    .add_local_file(
        "final/distributed/run_ep.py",
        "/root/run_ep.py",
    )
)


def launch_expert_parallel(gpu_count: int):
    import subprocess
    import torch

    print("=" * 64)
    print("QWEN3 EXPERT-PARALLEL NCCL TEST")
    print("=" * 64)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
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
            "/root/run_ep.py",
            "--model",
            "Qwen/Qwen3-30B-A3B",
            "--world-size",
            str(gpu_count),
        ],
        check=True,
    )


@app.function(image=image, gpu="H200:2", timeout=1800)
def run_two_gpu():
    launch_expert_parallel(2)


@app.function(image=image, gpu="H200:4", timeout=1800)
def run_four_gpu():
    launch_expert_parallel(4)


@app.function(image=image, gpu="H200:8", timeout=1800)
def run_eight_gpu():
    launch_expert_parallel(8)


@app.local_entrypoint()
def main(gpu_count: int = 2):
    runners = {
        2: run_two_gpu,
        4: run_four_gpu,
        8: run_eight_gpu,
    }

    if gpu_count not in runners:
        raise ValueError("gpu_count must be 2, 4, or 8")

    print(f"Launching expert-parallel test with {gpu_count} H200 GPUs")
    runners[gpu_count].remote()
