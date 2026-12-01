import modal

app = modal.App("final-dense-engine-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "numpy",
        "transformers",
        "accelerate",
        "sentencepiece",
    )
    .add_local_dir(
        "final/dense",
        remote_path="/root/final/dense",
    )
    .add_local_dir(
        "final/inference_server",
        remote_path="/root/final/inference_server",
    )
    .add_local_file(
        "final/tests/inference_server/test_dense_engine.py",
        remote_path="/root/test_dense_engine.py",
    )
)


@app.function(
    image=image,
    gpu="L40S",
    timeout=1800,
)
def run_test():
    import sys
    import torch
    import transformers

    sys.path.insert(0, "/root/final")

    print("=" * 70)
    print("FINAL DENSE ENGINE - REMOTE GPU TEST")
    print("=" * 70)
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    from test_dense_engine import main

    main()

    print("\nREMOTE DENSE ENGINE TEST FINISHED")


@app.local_entrypoint()
def main():
    run_test.remote()
