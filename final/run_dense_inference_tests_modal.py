import modal

app = modal.App("final-dense-inference-tests")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.10.0",
        "numpy",
        "transformers==5.20.2",
        "accelerate",
        "sentencepiece",
    )
    .add_local_dir(
        ".",
        remote_path="/root/final",
    )
)

@app.function(
    image=image,
    gpu="H200",
    timeout=2400,
)
def run_tests():
    import sys
    import torch
    import transformers

    sys.path.insert(0, "/root/final")
    sys.path.insert(0, "/root/final/tests/inference_server")

    print("=" * 72)
    print("FINAL DENSE INFERENCE TESTS")
    print("=" * 72)
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_id = "Qwen/Qwen3-0.6B"
    dtype = torch.bfloat16

    print("\n[1] Loading tokenizer and model once:", model_id)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()

    print("[PASS] Model loaded.")
    print("\n[2] Vectorized paged KV cache correctness")

    from test_vectorized_paged_qwen3 import main as test_vectorized_cache
    test_vectorized_cache(model=model, tokenizer=tokenizer)

    print("\n[3] Continuous batching engine")

    from test_dense_engine import main as test_dense_engine
    test_dense_engine(model=model, tokenizer=tokenizer)

    print("\n" + "=" * 72)
    print("[PASS] BOTH DENSE INFERENCE TESTS COMPLETED")
    print("=" * 72)


@app.local_entrypoint()
def main():
    run_tests.remote()
