"""
Two-or-more-rank expert parallelism for Hugging Face Qwen3-MoE.

Dense model components and routers remain replicated. Expert weights are
partitioned across ranks. Token-to-expert assignments are dispatched with
NCCL all-to-all, computed with CUDA Tile, and returned to their source rank.
"""

import torch
import torch.distributed as dist
import torch.nn as nn

from final.moe.cutile_expert import cutile_single_expert


def _exchange_counts(send_counts):
    """Exchange the number of assignments each rank will send."""
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)

    return send_counts.cpu().tolist(), recv_counts.cpu().tolist()


def _all_to_all_rows(send_tensor, send_splits, recv_splits, trailing_shape):
    """Exchange variable-sized tensors whose first dimension is assignments."""
    recv_tensor = torch.empty(
        (sum(recv_splits), *trailing_shape),
        dtype=send_tensor.dtype,
        device=send_tensor.device,
    )

    dist.all_to_all_single(
        recv_tensor,
        send_tensor.contiguous(),
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    return recv_tensor


def _distributed_experts_forward(
    experts,
    hidden_states,
    top_k_index,
    top_k_weights,
):
    """
    Distributed replacement for Qwen3MoeExperts.forward.

    Every rank processes its local token batch. Each token's expert
    assignments are sent to the ranks that own those experts.
    """
    if not hidden_states.is_cuda:
        raise RuntimeError("Distributed CUDA Tile experts require CUDA tensors.")

    if hidden_states.ndim != 2:
        raise ValueError(
            f"Expected hidden_states [tokens, hidden], got {hidden_states.shape}"
        )

    if top_k_index.shape != top_k_weights.shape:
        raise ValueError("Expert indices and routing weights must have matching shapes.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    num_tokens, hidden_dim = hidden_states.shape
    experts_per_rank = experts.global_num_experts // world_size
    first_expert = experts.global_expert_start
    last_expert = experts.global_expert_end

    if top_k_index.numel() > 0:
        if top_k_index.min().item() < 0:
            raise ValueError("Negative global expert ID received.")
        if top_k_index.max().item() >= experts.global_num_experts:
            raise ValueError("Global expert ID exceeds configured expert count.")

    # Flatten token/expert assignments.
    flat_experts = top_k_index.reshape(-1).to(torch.int64)
    flat_weights = top_k_weights.reshape(-1)

    token_ids = torch.arange(
        num_tokens,
        device=hidden_states.device,
        dtype=torch.int64,
    ).repeat_interleave(top_k_index.shape[1])

    # The owner of expert e is e // experts_per_rank.
    destinations = torch.div(
        flat_experts,
        experts_per_rank,
        rounding_mode="floor",
    )

    # Group assignments by destination rank.
    order = torch.argsort(destinations)

    send_hidden = hidden_states.index_select(
        0, token_ids[order]
    ).contiguous()
    send_experts = flat_experts[order].contiguous()
    send_weights = flat_weights[order].contiguous()
    send_token_ids = token_ids[order].contiguous()

    send_counts = torch.bincount(
        destinations,
        minlength=world_size,
    ).to(device=hidden_states.device, dtype=torch.int64)

    send_splits, recv_splits = _exchange_counts(send_counts)

    # Dispatch hidden states, global expert IDs, routing weights and
    # source token IDs to the expert-owning ranks.
    recv_hidden = _all_to_all_rows(
        send_hidden, send_splits, recv_splits, (hidden_dim,)
    )
    recv_experts = _all_to_all_rows(
        send_experts, send_splits, recv_splits, ()
    )
    recv_weights = _all_to_all_rows(
        send_weights, send_splits, recv_splits, ()
    )
    recv_token_ids = _all_to_all_rows(
        send_token_ids, send_splits, recv_splits, ()
    )

    if recv_experts.numel() > 0:
        received_owners = torch.div(
            recv_experts,
            experts_per_rank,
            rounding_mode="floor",
        )
        if not torch.all(received_owners == rank).item():
            raise RuntimeError(
                f"Rank {rank} received assignments for another rank's experts."
            )

    # Execute only the experts owned by this rank.
    local_outputs = torch.empty_like(recv_hidden)

    for global_expert_id in range(first_expert, last_expert):
        positions = torch.where(recv_experts == global_expert_id)[0]

        if positions.numel() == 0:
            continue

        local_expert_id = global_expert_id - first_expert

        expert_input = recv_hidden.index_select(0, positions)
        expert_weight = recv_weights.index_select(0, positions)

        expert_output = cutile_single_expert(
            expert_input,
            experts.gate_up_proj[local_expert_id],
            experts.down_proj[local_expert_id],
        )

        # Apply the original router's weight to this expert contribution.
        expert_output = expert_output * expert_weight.to(
            expert_output.dtype
        ).unsqueeze(-1)

        local_outputs.index_copy_(0, positions, expert_output)

    # Reverse the dispatch: each contribution returns to its source rank.
    returned_outputs = _all_to_all_rows(
        local_outputs,
        recv_splits,
        send_splits,
        (hidden_dim,),
    )
    returned_token_ids = _all_to_all_rows(
        recv_token_ids,
        recv_splits,
        send_splits,
        (),
    )

    # Sum the top-k expert contributions for each original token.
    combined = torch.zeros_like(hidden_states)
    if returned_outputs.shape[0] > 0:
        combined.index_add_(
            0,
            returned_token_ids,
            returned_outputs,
        )

    return combined


def install_distributed_ep(model):
    """
    Shard every Qwen3-MoE layer's expert weights across the NCCL ranks.

    This function must be called by every rank after loading the full model.
    """
    if not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before installing EP.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    config = model.config
    num_experts = int(config.num_experts)

    if num_experts % world_size != 0:
        raise RuntimeError(
            f"{num_experts} experts cannot be evenly divided across "
            f"{world_size} ranks."
        )

    experts_per_rank = num_experts // world_size
    first_expert = rank * experts_per_rank
    last_expert = first_expert + experts_per_rank

    replaced = 0

    for module in model.modules():
        if not (
            hasattr(module, "gate")
            and hasattr(module, "experts")
            and hasattr(module.experts, "gate_up_proj")
            and hasattr(module.experts, "down_proj")
        ):
            continue

        experts = module.experts

        full_gate_up = experts.gate_up_proj
        full_down = experts.down_proj

        if full_gate_up.shape[0] != num_experts:
            raise RuntimeError(
                f"Unexpected gate_up_proj expert dimension: "
                f"{full_gate_up.shape[0]} != {num_experts}"
            )

        if full_down.shape[0] != num_experts:
            raise RuntimeError(
                f"Unexpected down_proj expert dimension: "
                f"{full_down.shape[0]} != {num_experts}"
            )

        # Clone the local partition so it no longer retains the full
        # parameter's underlying storage.
        local_gate_up = (
            full_gate_up[first_expert:last_expert].detach().clone()
        )
        local_down = (
            full_down[first_expert:last_expert].detach().clone()
        )

        experts.gate_up_proj = nn.Parameter(
            local_gate_up,
            requires_grad=False,
        )
        experts.down_proj = nn.Parameter(
            local_down,
            requires_grad=False,
        )

        experts.global_num_experts = num_experts
        experts.global_expert_start = first_expert
        experts.global_expert_end = last_expert

        # Capture this layer's expert module in the closure.
        def make_forward(expert_module):
            def forward(hidden_states, top_k_index, top_k_weights):
                return _distributed_experts_forward(
                    expert_module,
                    hidden_states,
                    top_k_index,
                    top_k_weights,
                )
            return forward

        experts.forward = make_forward(experts)
        replaced += 1

        # Do not retain references to the original full-sized parameters.
        del full_gate_up
        del full_down

    if replaced == 0:
        raise RuntimeError("No compatible Qwen3-MoE layers were found.")

    if replaced != int(config.num_hidden_layers):
        raise RuntimeError(
            f"Expected {config.num_hidden_layers} MoE layers, found {replaced}."
        )

    # Release cached blocks made unnecessary by the original expert weights.
    torch.cuda.empty_cache()

    return replaced, first_expert, last_expert
