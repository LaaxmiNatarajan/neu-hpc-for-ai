
import torch
import torch.nn as nn

from moe.routing import route_tokens
from moe.expert import Qwen3MoEExpertsReference


class Qwen3MoEBlockReference(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.gate = nn.Linear(
            config.hidden_size,
            config.num_experts,
            bias=False,
        )

        self.experts = Qwen3MoEExpertsReference(config)

    @torch.no_grad()
    def load_huggingface_weights(self, hf_block):
        self.gate.weight.copy_(hf_block.gate.weight)
        self.experts.load_huggingface_weights(hf_block.experts)

    def forward(self, hidden_states):
        if hidden_states.ndim != 3:
            raise ValueError(
                "Expected hidden_states with shape [batch, sequence, hidden]"
            )

        batch_size, sequence_length, hidden_dim = hidden_states.shape

        hidden_states_2d = hidden_states.reshape(-1, hidden_dim)

        router_logits = self.gate(hidden_states_2d)

        routing = route_tokens(
            router_logits,
            top_k=self.config.num_experts_per_tok,
            norm_topk_prob=self.config.norm_topk_prob,
        )

        output = self.experts(
            hidden_states_2d,
            routing.expert_indices,
            routing.routing_weights,
        )

        return output.reshape(batch_size, sequence_length, hidden_dim)
