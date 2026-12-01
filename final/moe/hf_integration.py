"""
Hugging Face Qwen3-MoE integration for CUDA Tile experts.

Preserves the Hugging Face router and expert parameters while replacing
the expert computation with the CUDA Tile implementation.
"""

import torch

from .cutile_expert import cutile_moe_experts


def cutile_hf_experts_forward(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Drop-in replacement for Qwen3MoeExperts.forward.

    Args:
        self: Hugging Face Qwen3MoeExperts module.
        hidden_states: [tokens, hidden_size].
        top_k_index: [tokens, top_k].
        top_k_weights: [tokens, top_k].

    Returns:
        [tokens, hidden_size]
    """
    if not hidden_states.is_cuda:
        raise RuntimeError("CUDA Tile experts require CUDA tensors.")

    return cutile_moe_experts(
        hidden_states,
        top_k_index,
        top_k_weights,
        self.gate_up_proj,
        self.down_proj,
    )


def install_cutile_moe(model):
    """
    Replace every Qwen3-MoE expert forward method in a loaded model.

    The original router, expert parameters, attention, normalization,
    residual connections, and model forward remain unchanged.
    """
    replaced = 0

    for module in model.modules():
        if (
            hasattr(module, "gate")
            and hasattr(module, "experts")
            and hasattr(module.experts, "gate_up_proj")
            and hasattr(module.experts, "down_proj")
        ):
            module.experts.forward = (
                lambda hidden_states, top_k_index, top_k_weights,
                experts=module.experts:
                cutile_hf_experts_forward(
                    experts,
                    hidden_states,
                    top_k_index,
                    top_k_weights,
                )
            )
            replaced += 1

    if replaced == 0:
        raise RuntimeError("No compatible Qwen3-MoE expert modules found.")

    return replaced
