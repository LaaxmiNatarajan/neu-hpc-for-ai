import modal

app = modal.App("qwen3-moe-real-weight-correctness")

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
        "final/moe/cutile_expert.py",
        remote_path="/root/cutile_expert.py",
    )
)


@app.function(image=image, gpu="H200", timeout=1800)
def test_real_weights():
    import json
    import sys

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (
        Qwen3MoeExperts,
    )

    sys.path.insert(0, "/root")
    from cutile_expert import cutile_moe_experts

    torch.manual_seed(42)

    repo_id = "Qwen/Qwen3-30B-A3B"
    layer_prefix = "model.layers.0.mlp.experts"

    print("=" * 65)
    print("QWEN3 MOE CUDA TILE - REAL CHECKPOINT WEIGHT TEST")
    print("=" * 65)
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    # Load the real Qwen3-MoE configuration.
    config = AutoConfig.from_pretrained(repo_id)

    num_experts = config.num_experts
    hidden_dim = config.hidden_size
    intermediate_dim = config.moe_intermediate_size
    top_k = config.num_experts_per_tok

    print("Experts:", num_experts)
    print("Hidden dimension:", hidden_dim)
    print("Intermediate dimension:", intermediate_dim)
    print("Top-k:", top_k)

    # Download the checkpoint index and identify layer 0's shard.
    index_path = hf_hub_download(
        repo_id=repo_id,
        filename="model.safetensors.index.json",
    )

    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    first_key = f"{layer_prefix}.0.gate_proj.weight"
    shard_name = weight_map[first_key]

    print("\nCheckpoint shard:", shard_name)

    shard_path = hf_hub_download(
        repo_id=repo_id,
        filename=shard_name,
    )

    # Initialize the actual Hugging Face expert module.
    hf_experts = Qwen3MoeExperts(config).to(
        device="cuda",
        dtype=torch.float16,
    )
    hf_experts.eval()

    # Load the pretrained weights into the Hugging Face module.
    print("\nLoading pretrained expert weights...")

    with safe_open(shard_path, framework="pt", device="cpu") as checkpoint:
        for expert_id in range(num_experts):
            prefix = f"{layer_prefix}.{expert_id}"

            gate = checkpoint.get_tensor(
                f"{prefix}.gate_proj.weight"
            ).to(device="cuda", dtype=torch.float16)

            up = checkpoint.get_tensor(
                f"{prefix}.up_proj.weight"
            ).to(device="cuda", dtype=torch.float16)

            down = checkpoint.get_tensor(
                f"{prefix}.down_proj.weight"
            ).to(device="cuda", dtype=torch.float16)

            with torch.no_grad():
                hf_experts.gate_up_proj[expert_id].copy_(
                    torch.cat([gate, up], dim=0)
                )
                hf_experts.down_proj[expert_id].copy_(down)

            if expert_id % 16 == 0:
                print(f"Loaded expert {expert_id}/{num_experts}")

    # Verify the loaded parameter dimensions.
    print("\nLoaded parameter shapes:")
    print("gate_up_proj:", tuple(hf_experts.gate_up_proj.shape))
    print("down_proj:", tuple(hf_experts.down_proj.shape))

    # Create inputs and routing that exercise all 128 experts.
    num_tokens = 16

    hidden_states = torch.randn(
        num_tokens,
        hidden_dim,
        device="cuda",
        dtype=torch.float16,
    )

    top_k_index = torch.arange(
        num_tokens * top_k,
        device="cuda",
    ).reshape(num_tokens, top_k)

    top_k_weights = torch.rand(
        num_tokens,
        top_k,
        device="cuda",
        dtype=torch.float16,
    )
    top_k_weights = top_k_weights / top_k_weights.sum(
        dim=-1,
        keepdim=True,
    )

    print("\nRunning Hugging Face reference...")
    with torch.no_grad():
        expected = hf_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
        )

    import cuda.tile
    import importlib.metadata

    print("CUDA:", torch.version.cuda)
    print("CUDA Tile version:", importlib.metadata.version("cuda-tile"))
    print("Running CUDA Tile implementation...")
    with torch.no_grad():
        actual = cutile_moe_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            hf_experts.gate_up_proj,
            hf_experts.down_proj,
        )

    torch.cuda.synchronize()

    max_error = (expected - actual).abs().max().item()
    mean_error = (expected - actual).abs().mean().item()

    print("\n" + "=" * 65)
    print("REAL-WEIGHT CORRECTNESS RESULTS")
    print("=" * 65)
    print("Expected output:", tuple(expected.shape))
    print("Actual output:", tuple(actual.shape))
    print("Maximum absolute error:", max_error)
    print("Mean absolute error:", mean_error)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=5e-2,
        atol=5e-2,
    )

    print("\n[PASS] CUDA Tile matches Hugging Face with real checkpoint weights")


@app.local_entrypoint()
def main():
    test_real_weights.remote()
