import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen3MoEExpertsReference(nn.Module):
    """
    PyTorch reference implementation of Hugging Face Qwen3MoeExperts.

    Weight layout:
        gate_up_proj: [num_experts, 2 * intermediate_dim, hidden_dim]
        down_proj:    [num_experts, hidden_dim, intermediate_dim]

    Expert computation:
        down_proj(SiLU(gate_proj(x)) * up_proj(x))
    """

    def __init__(self, config):
        super().__init__()

        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size

        self.gate_up_proj = nn.Parameter(
            torch.empty(
                self.num_experts,
                2 * self.intermediate_dim,
                self.hidden_dim,
            )
        )

        self.down_proj = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_dim,
                self.intermediate_dim,
            )
        )

    @torch.no_grad()
    def load_huggingface_weights(self, hf_experts):
        """Copy weights from a Hugging Face Qwen3MoeExperts module."""

        if hf_experts.gate_up_proj.shape != self.gate_up_proj.shape:
            raise ValueError("gate_up_proj shape mismatch")

        if hf_experts.down_proj.shape != self.down_proj.shape:
            raise ValueError("down_proj shape mismatch")

        self.gate_up_proj.copy_(hf_experts.gate_up_proj)
        self.down_proj.copy_(hf_experts.down_proj)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        """
        Args:
            hidden_states: [num_tokens, hidden_dim]
            top_k_index:   [num_tokens, top_k]
            top_k_weights: [num_tokens, top_k]

        Returns:
            [num_tokens, hidden_dim]
        """

        if hidden_states.ndim != 2:
            raise ValueError("hidden_states must be a 2D tensor")

        if top_k_index.shape != top_k_weights.shape:
            raise ValueError("top_k_index and top_k_weights must match")

        if top_k_index.shape[0] != hidden_states.shape[0]:
            raise ValueError("Token count mismatch")

        final_hidden_states = torch.zeros_like(hidden_states)

        expert_mask = F.one_hot(
            top_k_index,
            num_classes=self.num_experts + 1,
        )
        expert_mask = expert_mask.permute(2, 1, 0)

        expert_hit = (
            (expert_mask.sum(dim=(-1, -2)) > 0)
            .nonzero()
            .flatten()
        )

        for expert_idx in expert_hit:
            expert_idx = int(expert_idx.item())

            # Ignore the extra one-hot sentinel class.
            if expert_idx == self.num_experts:
                continue

            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])

            current_state = hidden_states[token_idx]

            gate, up = F.linear(
                current_state,
                self.gate_up_proj[expert_idx],
            ).chunk(2, dim=-1)

            current_hidden_states = F.silu(gate) * up

            current_hidden_states = F.linear(
                current_hidden_states,
                self.down_proj[expert_idx],
            )

            current_hidden_states = (
                current_hidden_states
                * top_k_weights[token_idx, top_k_pos, None]
            )

            final_hidden_states.index_add_(
                0,
                token_idx,
                current_hidden_states.to(final_hidden_states.dtype),
            )

        return final_hidden_states
