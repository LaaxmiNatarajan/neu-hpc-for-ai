import modal

app = modal.App("qwen3-moe-two-gpu-nccl")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.10.0", "cuda-tile[tileiras]")
    .add_local_file(
        "final/distributed/mock_all_to_all_cutile.py",
        "/root/mock_all_to_all_cutile.py",
    )
    .add_local_file(
        "final/distributed/cutile_gather_scatter.py",
        "/root/cutile_gather_scatter.py",
    )
)


@app.function(image=image, gpu="H200:2", timeout=1800)
def run_test():
    import subprocess
    import torch

    print("=" * 60)
    print("TWO-GPU NCCL ENVIRONMENT")
    print("=" * 60)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Visible GPUs:", torch.cuda.device_count())

    assert torch.cuda.device_count() == 2, (
        f"Expected 2 GPUs, got {torch.cuda.device_count()}"
    )

    subprocess.run(
        [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=2",
            "/root/mock_all_to_all_cutile.py",
        ],
        check=True,
    )


@app.local_entrypoint()
def main():
    run_test.remote()
