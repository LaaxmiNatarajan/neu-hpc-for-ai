
from dataclasses import dataclass


@dataclass
class Qwen3MoEConfig:
    # Required fields first
    hidden_size: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    num_hidden_layers: int

    # Optional fields afterward
    norm_topk_prob: bool = True
    hidden_act: str = "silu"

    @classmethod
    def from_huggingface(cls, config):
        return cls(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            moe_intermediate_size=config.moe_intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            norm_topk_prob=config.norm_topk_prob,
            hidden_act=config.hidden_act,
        )

    def validate(self):
        assert self.hidden_size > 0
        assert self.num_experts > 0
        assert 0 < self.num_experts_per_tok <= self.num_experts
        assert self.moe_intermediate_size > 0
        assert self.num_hidden_layers > 0
        assert self.hidden_act == "silu", (
            f"Unsupported activation for this implementation: {self.hidden_act}"
        )
