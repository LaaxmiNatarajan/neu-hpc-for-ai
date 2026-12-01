
import torch
import torch.nn.functional as F

from moe.config import Qwen3MoEConfig
from moe.expert import Qwen3MoEExpertsReference
from moe.routing import route_tokens


def test_expert_forward_matches_manual_reference():
    torch.manual_seed(42)

    config = Qwen3MoEConfig(
        hidden_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        norm_topk_prob=True,
    )

    model = Qwen3MoEExpertsReference(config)

    # Initialize expert weights.
    torch.nn.init.normal_(model.gate_up_proj, std=0.02)
    torch.nn.init.normal_(model.down_proj, std=0.02)

    num_tokens = 5
    hidden_states = torch.randn(num_tokens, config.hidden_size)

    router_logits = torch.randn(num_tokens, config.num_experts)
    routing = route_tokens(
        router_logits,
        top_k=config.num_experts_per_tok,
        norm_topk_prob=config.norm_topk_prob,
    )

    actual = model(
        hidden_states,
        routing.expert_indices,
        routing.routing_weights,
    )

    # Independently calculate the expected weighted expert outputs.
    expected = torch.zeros_like(hidden_states)

    for token_idx in range(num_tokens):
        for slot in range(config.num_experts_per_tok):
            expert_idx = routing.expert_indices[token_idx, slot].item()
            weight = routing.routing_weights[token_idx, slot]

            gate, up = F.linear(
                hidden_states[token_idx:token_idx + 1],
                model.gate_up_proj[expert_idx],
            ).chunk(2, dim=-1)

            expert_output = F.linear(
                F.silu(gate) * up,
                model.down_proj[expert_idx],
            )

            expected[token_idx] += weight * expert_output.squeeze(0)

    assert actual.shape == hidden_states.shape
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)

    print("MoE expert forward: PASS")
