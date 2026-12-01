import modal

app = modal.App("qwen3-moe-full-model-cutile-test")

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
        "final/moe/hf_integration.py",
        "/root/final/moe/hf_integration.py",
    )
    .add_local_file(
        "final/moe/__init__.py",
        "/root/final/moe/__init__.py",
    )
)


@app.function(image=image, gpu="H200", timeout=3600)
def test_full_model():
    import sys
    import time
    import torch
    import importlib.metadata

    from transformers import AutoTokenizer, AutoModelForCausalLM

    sys.path.insert(0, "/root")

    from final.moe.hf_integration import install_cutile_moe

    model_id = "Qwen/Qwen3-30B-A3B"

    print("=" * 70)
    print("QWEN3-30B-A3B FULL MODEL CUDA TILE INTEGRATION")
    print("=" * 70)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("CUDA Tile:", importlib.metadata.version("cuda-tile"))
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GiB")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    print("\nLoading complete Hugging Face model in FP16...")
    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.eval()

    torch.cuda.synchronize()
    print("Model load seconds:", round(time.perf_counter() - start, 2))
    print("Model parameter dtype:", next(model.parameters()).dtype)
    print("Model device:", next(model.parameters()).device)

    # One-token input keeps the first integration test small while
    # exercising every decoder layer and its real router.
    encoded = tokenizer("Hello", return_tensors="pt")
    input_ids = encoded["input_ids"][:, :1].to("cuda")
    attention_mask = encoded["attention_mask"][:, :1].to("cuda")

    print("\nInput shape:", tuple(input_ids.shape))
    print("Input token ID:", input_ids.tolist())

    print("\nRunning original Hugging Face forward...")
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        reference = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=1,
        ).logits.float()

    torch.cuda.synchronize()
    reference_time = time.perf_counter() - start

    print("Reference logits shape:", tuple(reference.shape))
    print("Reference forward seconds:", round(reference_time, 3))

    print("\nInstalling CUDA Tile expert implementation...")
    replaced = install_cutile_moe(model)
    print("MoE expert modules replaced:", replaced)

    expected_layers = model.config.num_hidden_layers
    if replaced != expected_layers:
        raise RuntimeError(
            f"Expected {expected_layers} MoE modules, found {replaced}"
        )

    print("\nRunning CUDA Tile full-model forward...")
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        actual = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=1,
        ).logits.float()

    torch.cuda.synchronize()
    custom_time = time.perf_counter() - start

    max_error = (reference - actual).abs().max().item()
    mean_error = (reference - actual).abs().mean().item()
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    print("\n" + "=" * 70)
    print("FULL MODEL CORRECTNESS RESULTS")
    print("=" * 70)
    print("Reference shape:", tuple(reference.shape))
    print("CUDA Tile shape:", tuple(actual.shape))
    print("Maximum absolute error:", max_error)
    print("Mean absolute error:", mean_error)
    print("Reference forward seconds:", round(reference_time, 3))
    print("CUDA Tile forward seconds:", round(custom_time, 3))
    print("CUDA Tile / reference time:", round(
        custom_time / max(reference_time, 1e-9), 3
    ))
    print("Peak allocated GPU memory GiB:", round(peak_memory, 2))

    torch.testing.assert_close(
        actual,
        reference,
        rtol=5e-2,
        atol=5e-2,
    )

    print("\n[PASS] Full Qwen3-30B-A3B CUDA Tile forward matches Hugging Face.")


@app.local_entrypoint()
def main():
    test_full_model.remote()
