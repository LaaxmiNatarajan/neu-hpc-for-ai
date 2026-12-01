import argparse
import os

import torch
import torch.distributed as dist


def mock_expert(hidden_states, expert_ids):
    """Deterministic mock expert used to validate expert-parallel communication."""
    scale = 1.0 + expert_ids.to(torch.float32).unsqueeze(1) * 0.01
    return hidden_states * scale


def parse_args():
    parser = argparse.ArgumentParser(
        description="NCCL expert-parallel dispatch, execution, and combine test"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--world-size", type=int, default=None)
    parser.add_argument("--num-tokens", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        if args.world_size is not None:
            assert args.world_size == world_size, (
                f"Requested world size {args.world_size}, "
                f"but torchrun launched {world_size} processes"
            )

        assert args.num_experts % world_size == 0, (
            "Number of experts must be divisible by GPU count"
        )
        assert args.num_tokens % world_size == 0, (
            "Number of tokens must be divisible by GPU count"
        )
        assert 1 <= args.top_k <= args.num_experts

        experts_per_rank = args.num_experts // world_size
        tokens_per_rank = args.num_tokens // world_size

        # Every process creates the same deterministic test inputs and routing.
        torch.manual_seed(1234)

        all_hidden = torch.randn(
            args.num_tokens,
            args.hidden_dim,
            dtype=torch.float32,
        )

        all_experts = (
            torch.arange(args.num_tokens * args.top_k)
            .reshape(args.num_tokens, args.top_k)
            % args.num_experts
        )

        all_weights = torch.rand(args.num_tokens, args.top_k)
        all_weights /= all_weights.sum(dim=1, keepdim=True)

        # This rank owns a disjoint range of source tokens.
        token_start = rank * tokens_per_rank
        token_end = token_start + tokens_per_rank

        hidden = all_hidden[token_start:token_end].to(device)
        expert_indices = all_experts[token_start:token_end].to(device)
        routing_weights = all_weights[token_start:token_end].to(device)

        # Flatten this rank's token-to-expert assignments.
        local_token_ids = torch.arange(
            tokens_per_rank, device=device
        ).repeat_interleave(args.top_k)

        flat_experts = expert_indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)

        # Experts are partitioned into contiguous ranges across GPUs.
        destinations = torch.div(
            flat_experts,
            experts_per_rank,
            rounding_mode="floor",
        )

        # Sort assignments so each destination's data is contiguous.
        order = torch.argsort(destinations)

        send_hidden = hidden[local_token_ids[order]].contiguous()
        send_experts = flat_experts[order].contiguous()
        send_weights = flat_weights[order].contiguous()
        send_token_ids = local_token_ids[order].contiguous()

        send_counts = torch.bincount(
            destinations,
            minlength=world_size,
        ).to(torch.int64)

        # Exchange per-destination assignment counts.
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)

        send_splits = send_counts.cpu().tolist()
        recv_splits = recv_counts.cpu().tolist()
        recv_total = sum(recv_splits)

        # Receive assignments from all source GPUs.
        recv_hidden = torch.empty(
            recv_total,
            args.hidden_dim,
            device=device,
            dtype=torch.float32,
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

        # Check that every assignment arrived at its owning GPU.
        if recv_total:
            received_owner = recv_experts // experts_per_rank
            assert torch.all(received_owner == rank), (
                f"Rank {rank} received an assignment for another GPU"
            )

        # Execute the experts owned by this rank.
        expert_outputs = mock_expert(recv_hidden, recv_experts)
        weighted_outputs = (
            expert_outputs * recv_weights.unsqueeze(1)
        ).contiguous()

        # Send the weighted outputs and source token IDs back.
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

        # Combine the returned expert outputs for each local source token.
        actual = torch.zeros(
            tokens_per_rank,
            args.hidden_dim,
            device=device,
            dtype=torch.float32,
        )
        actual.index_add_(
            0,
            returned_token_ids,
            returned_outputs,
        )

        # Independent local reference: no distributed communication.
        expected = torch.zeros_like(actual)

        reference_token_ids = torch.arange(
            tokens_per_rank, device=device
        ).repeat_interleave(args.top_k)

        reference_outputs = mock_expert(
            hidden[reference_token_ids],
            expert_indices.reshape(-1),
        )
        reference_outputs *= routing_weights.reshape(-1, 1)

        expected.index_add_(
            0,
            reference_token_ids,
            reference_outputs,
        )

        torch.cuda.synchronize()

        local_error = (actual - expected).abs().max()
        global_error = local_error.clone()
        dist.all_reduce(global_error, op=dist.ReduceOp.MAX)

        # Confirm all ranks completed their local correctness checks.
        local_pass = (local_error <= 1e-5).to(torch.int32)
        dist.all_reduce(local_pass, op=dist.ReduceOp.MIN)

        print(
            f"Rank {rank}: owns experts "
            f"[{rank * experts_per_rank}, "
            f"{(rank + 1) * experts_per_rank - 1}], "
            f"received {recv_total} assignments, "
            f"returned {returned_outputs.shape[0]} outputs, "
            f"max error {local_error.item():.3e}",
            flush=True,
        )

        dist.barrier()

        if rank == 0:
            print("\n" + "=" * 64)
            print("EXPERT-PARALLEL NCCL CORRECTNESS")
            print("=" * 64)
            print("Model argument:", args.model)
            print("Execution:", "mock expert communication test")
            print("GPU count:", world_size)
            print("Tokens:", args.num_tokens)
            print("Hidden dimension:", args.hidden_dim)
            print("Experts:", args.num_experts)
            print("Experts per GPU:", experts_per_rank)
            print("Top-k:", args.top_k)
            print("Maximum absolute error:", global_error.item())
            if local_pass.item() == 1:
                print("[PASS] Expert-parallel dispatch, execution, and combine")
            else:
                print("[FAIL] At least one rank failed correctness")

        assert local_pass.item() == 1, "Expert-parallel correctness failed"

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
