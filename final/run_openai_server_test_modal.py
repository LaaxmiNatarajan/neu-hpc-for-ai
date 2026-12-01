import modal

app = modal.App("final-openai-api-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "numpy",
        "transformers",
        "accelerate",
        "sentencepiece",
        "fastapi",
        "httpx",
    )
    .add_local_dir("final/dense", remote_path="/root/final/dense")
    .add_local_dir(
        "final/inference_server",
        remote_path="/root/final/inference_server",
    )
    .add_local_file(
        "final/tests/inference_server/test_openai_server.py",
        remote_path="/root/test_openai_server.py",
    )
)


@app.function(image=image, gpu="L40S", timeout=1800)
def run_test():
    import sys
    import torch
    import transformers
    import fastapi
    import httpx

    sys.path.insert(0, "/root/final")

    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("FastAPI:", fastapi.__version__)
    print("HTTPX:", httpx.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    from test_openai_server import main
    main()


@app.local_entrypoint()
def main():
    run_test.remote()
