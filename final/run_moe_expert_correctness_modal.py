import modal

app = modal.App("qwen3-moe-expert-correctness")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "numpy",
        "cuda-tile[tileiras]",
    )
    .add_local_file(
        "final/moe/cutile_expert.py",
        "/root/cutile_expert.py",
    )
    .add_local_file(
        "final/moe/expert.py",
        "/root/expert_reference.py",
    )
)


@app.function(image=image, gpu="H200", timeout=1800)
def test_expert():
    import sys
    sys.path.insert(0, "/root")

    import torch
    from types import SimpleNamespace
    from expert_reference import Qwen3MoEExpertsReference
    from cutile_expert import cutile_moe_experts

    torch.manual_seed(42)

    print("=" * 65)
    print("QWEN3 MOE CUDA TILE EXPERT CORRECTNESS TEST")
    print("=" * 65)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    num_tokens = 16
    hidden_dim = 2048
    intermediate_dim = 768
    num_experts = 128
    top_k = 8

    config = SimpleNamespace(
        num_experts=num_experts,
        hidden_size=hidden_dim,
        moe_intermediate_size=intermediate_dim,
    )

    reference = Qwen3MoEExpertsReference(config).cuda().half()

    torch.nn.init.normal_(reference.gate_up_proj, mean=0.0, std=0.02)
    torch.nn.init.normal_(reference.down_proj, mean=0.0, std=0.02)

    hidden_states = torch.randn(
        num_tokens, hidden_dim, device="cuda", dtype=torch.float16
    )

    # Assign all 128 experts exactly once across 16 tokens.
    top_k_index = torch.arange(
        num_tokens * top_k, device="cuda"
    ).reshape(num_tokens, top_k)

    top_k_weights = torch.rand(
        num_tokens, top_k, device="cuda", dtype=torch.float16
    )
    top_k_weights = top_k_weights / top_k_weights.sum(
        dim=-1, keepdim=True
    )

    print("Tokens:", num_tokens)
    print("Hidden dimension:", hidden_dim)
    print("Intermediate dimension:", intermediate_dim)
    print("Experts:", num_experts)
    print("Top-k:", top_k)

    expected = reference(hidden_states, top_k_index, top_k_weights)

    actual = cutile_moe_experts(
        hidden_states,
        top_k_index,
        top_k_weights,
        reference.gate_up_proj,
        reference.down_proj,
    )

    torch.cuda.synchronize()

    max_error = (actual - expected).abs().max().item()
    mean_error = (actual - expected).abs().mean().item()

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

    print("[PASS] CUDA Tile MoE expert correctness test")


@app.local_entrypoint()
def main():
    test_expert.remote()
