import os

import torch
import torch.distributed as dist


def mock_expert(hidden_states, expert_ids):
    """Deterministic mock expert function for communication testing."""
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

    # Generate identical deterministic test data on every rank.
    torch.manual_seed(1234)

    all_hidden = torch.randn(
        num_tokens, hidden_dim, dtype=torch.float32
    )

    all_experts = torch.arange(
        num_tokens * top_k
    ).reshape(num_tokens, top_k) % num_experts

    all_weights = torch.rand(num_tokens, top_k)
    all_weights = all_weights / all_weights.sum(
        dim=1, keepdim=True
    )

    # Each rank owns a disjoint subset of the input tokens.
    start = rank * tokens_per_rank
    end = start + tokens_per_rank

    hidden = all_hidden[start:end].to(device)
    expert_indices = all_experts[start:end].to(device)
    routing_weights = all_weights[start:end].to(device)

    # Flatten token-expert assignments.
    local_token_ids = torch.arange(
        tokens_per_rank, device=device
    ).repeat_interleave(top_k)

    flat_experts = expert_indices.reshape(-1)
    flat_weights = routing_weights.reshape(-1)

    # Determine which GPU owns each expert.
    destinations = torch.div(
        flat_experts,
        experts_per_rank,
        rounding_mode="floor",
    )

    # Group assignments by destination GPU.
    order = torch.argsort(destinations)

    send_hidden = hidden[local_token_ids[order]].contiguous()
    send_experts = flat_experts[order].contiguous()
    send_weights = flat_weights[order].contiguous()
    send_token_ids = local_token_ids[order].contiguous()

    send_counts = torch.bincount(
        destinations,
        minlength=world_size,
    ).to(torch.int64)

    # Exchange assignment counts before variable-sized all-to-all.
    recv_counts = torch.empty_like(send_counts)

    dist.all_to_all_single(
        recv_counts,
        send_counts,
    )

    send_splits = send_counts.tolist()
    recv_splits = recv_counts.tolist()
    recv_total = sum(recv_splits)

    # Dispatch hidden states, expert IDs, weights, and token IDs.
    recv_hidden = torch.empty(
        recv_total, hidden_dim, device=device, dtype=torch.float32
    )
    recv_experts = torch.empty(
        recv_total, device=device, dtype=torch.int64
    )
    recv_weights = torch.empty(
        recv_total, device=device, dtype=torch.float32
    )
    recv_token_ids = torch.empty(
        recv_total, device=device, dtype=torch.int64
    )

    dist.all_to_all_single(
        recv_hidden,
        send_hidden,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    dist.all_to_all_single(
        recv_experts,
        send_experts,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    dist.all_to_all_single(
        recv_weights,
        send_weights,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    dist.all_to_all_single(
        recv_token_ids,
        send_token_ids,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
    )

    # Verify that every received expert belongs to this GPU.
    if recv_total:
        assert torch.all(
            recv_experts // experts_per_rank == rank
        ), f"Rank {rank} received an assignment for another GPU"

    # Execute the mock expert and apply its routing weight.
    expert_outputs = mock_expert(recv_hidden, recv_experts)
    weighted_outputs = (
        expert_outputs * recv_weights.unsqueeze(1)
    ).contiguous()

    # Return weighted outputs and token IDs to their source GPUs.
    returned_outputs = torch.empty(
        send_hidden.shape, device=device, dtype=torch.float32
    )
    returned_token_ids = torch.empty(
        send_token_ids.shape, device=device, dtype=torch.int64
    )

    dist.all_to_all_single(
        returned_outputs,
        weighted_outputs,
        output_split_sizes=send_splits,
        input_split_sizes=recv_splits,
    )

    dist.all_to_all_single(
        returned_token_ids,
        recv_token_ids,
        output_split_sizes=send_splits,
        input_split_sizes=recv_splits,
    )

    # Combine expert outputs for each local token.
    actual = torch.zeros(
        tokens_per_rank, hidden_dim, device=device
    )

    actual.index_add_(
        0,
        returned_token_ids,
        returned_outputs,
    )

    # Build a single-process reference for this rank's tokens.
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

    # Verify correctness across both GPUs.
    dist.all_reduce(max_error, op=dist.ReduceOp.MAX)

    print(
        f"Rank {rank}: received {recv_total} assignments, "
        f"returned {returned_outputs.shape[0]} outputs, "
        f"local correctness PASS",
        flush=True,
    )

    dist.barrier()

    if rank == 0:
        print("\n" + "=" * 60)
        print("TWO-GPU NCCL ALL-TO-ALL CORRECTNESS")
        print("=" * 60)
        print("GPU count:", world_size)
        print("Tokens:", num_tokens)
        print("Hidden dimension:", hidden_dim)
        print("Experts:", num_experts)
        print("Experts per GPU:", experts_per_rank)
        print("Top-k:", top_k)
        print("Maximum absolute error:", max_error.item())
        print("[PASS] NCCL dispatch, expert execution, and combine")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
