
import modal

app = modal.App("final-paged-qwen3-cache-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "sentencepiece",
    )
    .add_local_dir(
        "final",
        remote_path="/root/final",
    )
)

@app.function(image=image, gpu="L40S", timeout=1800)
def run_test():
    import sys
    import torch

    sys.path.insert(0, "/root/final")

    print("GPU:", torch.cuda.get_device_name(0))

    from tests.dense.test_paged_qwen3_cache import main

    main()

    print("[PASS] Dense paged Qwen3 cache test completed.")


@app.local_entrypoint()
def main():
    run_test.remote()
