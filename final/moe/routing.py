from dataclasses import dataclass

import torch


@dataclass
class RoutingResult:
    expert_indices: torch.Tensor
    routing_weights: torch.Tensor
    probabilities: torch.Tensor


@dataclass
class ExpertAssignments:
    token_indices: torch.Tensor
    expert_indices: torch.Tensor
    routing_weights: torch.Tensor
    expert_offsets: torch.Tensor


def route_tokens(
    router_logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = True,
) -> RoutingResult:
    """
    Reference top-k routing for Qwen3 MoE.

    Args:
        router_logits: [num_tokens, num_experts]
        top_k: Number of experts selected per token.
        norm_topk_prob: Normalize selected probabilities to sum to one.

    Returns:
        Expert indices: [num_tokens, top_k]
        Routing weights: [num_tokens, top_k]
        Probabilities: [num_tokens, num_experts]
    """
    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape [tokens, experts]")

    num_experts = router_logits.shape[-1]

    if not 0 < top_k <= num_experts:
        raise ValueError("top_k must be between 1 and num_experts")

    # Compute router probabilities in FP32 for numerical stability.
    probabilities = torch.softmax(router_logits, dtype=torch.float32, dim=-1)

    # Select the top-k experts for each token.
    routing_weights, expert_indices = torch.topk(
        probabilities,
        k=top_k,
        dim=-1,
    )

    # Qwen3 MoE normalizes the selected expert weights.
    if norm_topk_prob:
        routing_weights = routing_weights / routing_weights.sum(
            dim=-1,
            keepdim=True,
        )

    return RoutingResult(
        expert_indices=expert_indices,
        routing_weights=routing_weights,
        probabilities=probabilities,
    )


def build_expert_assignments(
    routing: RoutingResult,
    num_experts: int,
) -> ExpertAssignments:
    """
    Convert token-wise top-k routing into expert-wise dispatch order.

    All assignments are sorted by expert ID.

    Returns:
        token_indices: Original token for each assignment.
        expert_indices: Expert receiving each assignment.
        routing_weights: Weight for each assignment.
        expert_offsets: Prefix offsets for each expert.
    """
    token_count, top_k = routing.expert_indices.shape

    token_indices = (
        torch.arange(
            token_count,
            device=routing.expert_indices.device,
        )
        .unsqueeze(1)
        .expand(token_count, top_k)
        .reshape(-1)
    )

    expert_indices = routing.expert_indices.reshape(-1)
    routing_weights = routing.routing_weights.reshape(-1)

    # Sort assignments by expert ID.
    order = torch.argsort(expert_indices)

    token_indices = token_indices[order]
    expert_indices = expert_indices[order]
    routing_weights = routing_weights[order]

    counts = torch.bincount(
        expert_indices,
        minlength=num_experts,
    )

    expert_offsets = torch.zeros(
        num_experts + 1,
        dtype=torch.long,
        device=expert_indices.device,
    )

    expert_offsets[1:] = torch.cumsum(counts, dim=0)

    return ExpertAssignments(
        token_indices=token_indices,
        expert_indices=expert_indices,
        routing_weights=routing_weights,
        expert_offsets=expert_offsets,
    )
