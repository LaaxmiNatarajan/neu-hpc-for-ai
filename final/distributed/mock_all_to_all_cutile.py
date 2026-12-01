"""Two-GPU mock MoE all-to-all using CUDA Tile and NCCL."""

import os

import torch
import torch.distributed as dist

from cutile_gather_scatter import (
    cutile_gather_token_rows,
    cutile_scatter_expert_outputs,
)


def mock_expert(hidden_states, expert_ids):
    """Deterministic mock expert."""
    scale = 1.0 + expert_ids.to(torch.float32).unsqueeze(1) * 0.01
    return hidden_states * scale


def main():
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    assert world_size == 2, f"Expected 2 GPUs, got {world_size}"

    num_tokens = 16
    hidden_dim = 64
    num_experts = 128
    top_k = 8

    experts_per_rank = num_experts // world_size
    tokens_per_rank = num_tokens // world_size

    assert num_experts % world_size == 0
    assert num_tokens % world_size == 0

    # Generate identical deterministic input data on each rank.
    torch.manual_seed(1234)

    all_hidden = torch.randn(
        num_tokens,
        hidden_dim,
        dtype=torch.float32,
    )

    # Random permutation ensures cross-GPU expert dispatch.
    all_experts = torch.randperm(num_experts).reshape(
        num_tokens, top_k
    )

    all_weights = torch.rand(num_tokens, top_k)
    all_weights /= all_weights.sum(dim=1, keepdim=True)

    # Each GPU owns a distinct set of input tokens.
    start = rank * tokens_per_rank
    end = start + tokens_per_rank

    hidden = all_hidden[start:end].to(device)
    expert_indices = all_experts[start:end].to(device)
    routing_weights = all_weights[start:end].to(device)

    # Assignment metadata.
    local_token_ids = torch.arange(
        tokens_per_rank,
        device=device,
        dtype=torch.int64,
    ).repeat_interleave(top_k)

    local_slot_ids = torch.arange(
        top_k,
        device=device,
        dtype=torch.int64,
    ).repeat(tokens_per_rank)

    flat_experts = expert_indices.reshape(-1)
    flat_weights = routing_weights.reshape(-1)

    destinations = flat_experts // experts_per_rank

    # Group assignment metadata by destination.
    order = torch.argsort(destinations)

    sorted_token_ids = local_token_ids[order].contiguous()
    sorted_slot_ids = local_slot_ids[order].contiguous()

    send_experts = flat_experts[order].contiguous()
    send_weights = flat_weights[order].contiguous()

    send_counts = torch.bincount(
        destinations,
        minlength=world_size,
    ).to(torch.int64)

    # Confirm that this rank has both local and cross-GPU work.
    local_assignments = send_counts[rank].item()
    remote_assignments = send_counts[1 - rank].item()

    print(
        f"Rank {rank}: "
        f"assignments to GPU 0 = {send_counts[0].item()}, "
        f"assignments to GPU 1 = {send_counts[1].item()}",
        flush=True,
    )

    assert local_assignments > 0, (
        f"Rank {rank} has no assignments for its own experts"
    )
    assert remote_assignments > 0, (
        f"Rank {rank} has no cross-GPU assignments"
    )
    assert send_counts.sum().item() == tokens_per_rank * top_k

    # Exchange assignment counts.
    recv_counts = torch.empty_like(send_counts)

    dist.all_to_all_single(
        recv_counts,
        send_counts,
    )

    send_splits = send_counts.tolist()
    recv_splits = recv_counts.tolist()

    recv_total = sum(recv_splits)
    send_total = sum(send_splits)

    # CUDA Tile gathers token rows into destination-sorted order.
    send_hidden = cutile_gather_token_rows(
        hidden,
        sorted_token_ids,
    )

    # Dispatch hidden states.
    recv_hidden = torch.empty(
        recv_total,
        hidden_dim,
        device=device,
        dtype=torch.float32,
    )

    dist.all_to_all_single(
        recv_hidden,
        send_hidden,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    # Dispatch expert IDs.
    recv_experts = torch.empty(
        recv_total,
        device=device,
        dtype=torch.int64,
    )

    dist.all_to_all_single(
        recv_experts,
        send_experts,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    # Dispatch routing weights.
    recv_weights = torch.empty(
        recv_total,
        device=device,
        dtype=torch.float32,
    )

    dist.all_to_all_single(
        recv_weights,
        send_weights,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    # Dispatch token IDs.
    recv_token_ids = torch.empty(
        recv_total,
        device=device,
        dtype=torch.int64,
    )

    dist.all_to_all_single(
        recv_token_ids,
        sorted_token_ids,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    # Dispatch top-k slot IDs.
    recv_slot_ids = torch.empty(
        recv_total,
        device=device,
        dtype=torch.int64,
    )

    dist.all_to_all_single(
        recv_slot_ids,
        sorted_slot_ids,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    # Validate expert ownership.
    if recv_total:
        assert torch.all(
            recv_experts // experts_per_rank == rank
        ), f"Rank {rank} received an expert owned by another rank."

    # Execute mock experts.
    expert_outputs = mock_expert(
        recv_hidden,
        recv_experts,
    )

    weighted_outputs = (
        expert_outputs * recv_weights.unsqueeze(1)
    ).contiguous()

    # Return expert outputs.
    returned_outputs = torch.empty(
        send_total,
        hidden_dim,
        device=device,
        dtype=torch.float32,
    )

    dist.all_to_all_single(
        returned_outputs,
        weighted_outputs,
        output_split_sizes=send_splits,
        input_split_sizes=recv_splits,
    )

    # Return token IDs.
    returned_token_ids = torch.empty_like(sorted_token_ids)

    dist.all_to_all_single(
        returned_token_ids,
        recv_token_ids,
        output_split_sizes=send_splits,
        input_split_sizes=recv_splits,
    )

    # Return top-k slot IDs.
    returned_slot_ids = torch.empty_like(sorted_slot_ids)

    dist.all_to_all_single(
        returned_slot_ids,
        recv_slot_ids,
        output_split_sizes=send_splits,
        input_split_sizes=recv_splits,
    )

    # CUDA Tile scatter into unique token/top-k positions.
    returned_slots = cutile_scatter_expert_outputs(
        returned_outputs,
        returned_token_ids,
        returned_slot_ids,
        tokens_per_rank,
        top_k,
    )

    # Combine top-k expert outputs.
    actual = returned_slots.sum(dim=1)

    # Build PyTorch reference.
    expected = torch.zeros_like(actual)

    for token_id in range(tokens_per_rank):
        for slot in range(top_k):
            expert_id = expert_indices[token_id, slot].item()
            weight = routing_weights[token_id, slot].item()

            expert_output = mock_expert(
                hidden[token_id:token_id + 1],
                torch.tensor([expert_id], device=device),
            )

            expected[token_id] += expert_output[0] * weight

    torch.cuda.synchronize()

    max_error = (actual - expected).abs().max()

    dist.all_reduce(
        max_error,
        op=dist.ReduceOp.MAX,
    )

    assert max_error.item() < 1e-5, (
        f"Numerical mismatch: max error {max_error.item()}"
    )

    print(
        f"Rank {rank}: "
        f"received {recv_total} assignments, "
        f"returned {returned_outputs.shape[0]} outputs, "
        f"correctness PASS",
        flush=True,
    )

    dist.barrier()

    if rank == 0:
        print("\n" + "=" * 64)
        print("TWO-GPU CUDA TILE + NCCL ALL-TO-ALL")
        print("=" * 64)
        print("GPU count:", world_size)
        print("Tokens:", num_tokens)
        print("Hidden dimension:", hidden_dim)
        print("Experts:", num_experts)
        print("Experts per GPU:", experts_per_rank)
        print("Top-k:", top_k)
        print("Maximum absolute error:", max_error.item())
        print("[PASS] CUDA Tile gather/scatter + NCCL dispatch/combine")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
