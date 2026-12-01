import torch

from moe.config import Qwen3MoEConfig
from moe.routing import route_tokens, build_expert_assignments


def test_routing_reference():
    print("=" * 65)
    print("QWEN3 MOE ROUTING CORRECTNESS TEST")
    print("=" * 65)

    torch.manual_seed(42)

    config = Qwen3MoEConfig(
        hidden_size=2048,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        num_hidden_layers=48,
        norm_topk_prob=True,
    )
    config.validate()

    num_tokens = 32

    router_logits = torch.randn(
        num_tokens,
        config.num_experts,
        dtype=torch.float32,
    )

    routing = route_tokens(
        router_logits,
        top_k=config.num_experts_per_tok,
        norm_topk_prob=config.norm_topk_prob,
    )

    print("Router logits:", tuple(router_logits.shape))
    print("Expert indices:", tuple(routing.expert_indices.shape))
    print("Routing weights:", tuple(routing.routing_weights.shape))

    # Every token must select exactly eight distinct experts.
    assert routing.expert_indices.shape == (num_tokens, 8)

    for token in range(num_tokens):
        assert torch.unique(routing.expert_indices[token]).numel() == 8

    # Selected weights must sum to one.
    weight_sums = routing.routing_weights.sum(dim=-1)

    assert torch.allclose(
        weight_sums,
        torch.ones_like(weight_sums),
        atol=1e-6,
    )

    print("Top-8 selection: PASS")
    print("Selected weight normalization: PASS")

    assignments = build_expert_assignments(
        routing,
        num_experts=config.num_experts,
    )

    total_assignments = num_tokens * config.num_experts_per_tok

    assert assignments.token_indices.numel() == total_assignments
    assert assignments.expert_indices.numel() == total_assignments
    assert assignments.routing_weights.numel() == total_assignments

    # Assignments must be sorted by expert ID.
    assert torch.all(
        assignments.expert_indices[:-1]
        <= assignments.expert_indices[1:]
    )

    # Prefix offsets must cover all assignments.
    assert assignments.expert_offsets[0].item() == 0
    assert assignments.expert_offsets[-1].item() == total_assignments

    print("Token-to-expert dispatch layout: PASS")
    print("Expert offsets:", assignments.expert_offsets.shape)
    print("Total assignments:", total_assignments)

    print("\nExample token 0:")
    print("Selected experts:", routing.expert_indices[0].tolist())
    print(
        "Normalized weights:",
        routing.routing_weights[0].tolist(),
    )

    print("\n[PASS] MoE routing reference test completed.")


if __name__ == "__main__":
    test_routing_reference()
