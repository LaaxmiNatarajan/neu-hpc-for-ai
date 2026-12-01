import argparse
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig

from cutile_expert import cutile_single_expert


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-weight Qwen3 MoE expert-parallel correctness test"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--num-tokens", type=int, default=128)
    parser.add_argument("--layer", type=int, default=0)
    return parser.parse_args()


def load_local_experts(repo_id, layer, rank, world_size, device):
    """Load only this rank's contiguous expert partition from the checkpoint."""
    config = AutoConfig.from_pretrained(repo_id)

    num_experts = config.num_experts
    hidden_dim = config.hidden_size
    intermediate_dim = config.moe_intermediate_size
    top_k = config.num_experts_per_tok

    assert num_experts % world_size == 0, (
        f"{num_experts} experts cannot be evenly divided across {world_size} GPUs"
    )

    experts_per_rank = num_experts // world_size
    first_expert = rank * experts_per_rank
    last_expert = first_expert + experts_per_rank

    prefix = f"model.layers.{layer}.mlp.experts"

    index_path = hf_hub_download(
        repo_id=repo_id,
        filename="model.safetensors.index.json",
    )

    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    first_key = f"{prefix}.{first_expert}.gate_proj.weight"
    shard_name = weight_map[first_key]

    # This checkpoint layout places layer-0 expert tensors in one shard.
    # Verify the assumption instead of silently loading incomplete weights.
    for expert_id in range(first_expert, last_expert):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            key = f"{prefix}.{expert_id}.{projection}.weight"
            if weight_map[key] != shard_name:
                raise RuntimeError(
                    f"Expert tensor {key} is in a different checkpoint shard"
                )

    shard_path = hf_hub_download(
        repo_id=repo_id,
        filename=shard_name,
    )

    gate_up_proj = torch.empty(
        experts_per_rank,
        2 * intermediate_dim,
        hidden_dim,
        device=device,
        dtype=torch.float16,
    )
    down_proj = torch.empty(
        experts_per_rank,
        hidden_dim,
        intermediate_dim,
        device=device,
        dtype=torch.float16,
    )

    print(
        f"Rank {rank}: loading experts [{first_expert}, "
        f"{last_expert - 1}] from {shard_name}",
        flush=True,
    )

    with safe_open(shard_path, framework="pt", device="cpu") as checkpoint:
        for expert_id in range(first_expert, last_expert):
            expert_local_id = expert_id - first_expert
            expert_prefix = f"{prefix}.{expert_id}"

            gate = checkpoint.get_tensor(
                f"{expert_prefix}.gate_proj.weight"
            )
            up = checkpoint.get_tensor(
                f"{expert_prefix}.up_proj.weight"
            )
            down = checkpoint.get_tensor(
                f"{expert_prefix}.down_proj.weight"
            )

            with torch.no_grad():
                gate_up_proj[expert_local_id].copy_(
                    torch.cat([gate, up], dim=0).to(
                        device=device,
                        dtype=torch.float16,
                    )
                )
                down_proj[expert_local_id].copy_(
                    down.to(device=device, dtype=torch.float16)
                )

    return config, first_expert, gate_up_proj, down_proj


def exchange_counts(send_counts):
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    return send_counts.cpu().tolist(), recv_counts.cpu().tolist()


def all_to_all_rows(send_tensor, send_splits, recv_splits, trailing_shape):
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


def main():
    args = parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        assert world_size == args.world_size, (
            f"torchrun world size {world_size} != requested {args.world_size}"
        )

        config, first_expert, gate_up_proj, down_proj = load_local_experts(
            args.model,
            args.layer,
            rank,
            world_size,
            device,
        )

        num_experts = config.num_experts
        hidden_dim = config.hidden_size
        top_k = config.num_experts_per_tok
        experts_per_rank = num_experts // world_size

        assert args.num_tokens % world_size == 0, (
            "num_tokens must be divisible by the GPU count"
        )
        tokens_per_rank = args.num_tokens // world_size

        # Identical synthetic inputs/routing on each rank, with real weights.
        torch.manual_seed(1234)
        all_hidden = torch.randn(
            args.num_tokens,
            hidden_dim,
            dtype=torch.float16,
        )
        all_experts = (
            torch.arange(args.num_tokens * top_k)
            .reshape(args.num_tokens, top_k)
            % num_experts
        )
        all_weights = torch.rand(
            args.num_tokens,
            top_k,
            dtype=torch.float32,
        )
        all_weights /= all_weights.sum(dim=1, keepdim=True)
        all_weights = all_weights.to(torch.float16)

        token_start = rank * tokens_per_rank
        token_end = token_start + tokens_per_rank

        hidden = all_hidden[token_start:token_end].to(device)
        expert_indices = all_experts[token_start:token_end].to(device)
        routing_weights = all_weights[token_start:token_end].to(device)

        # Flatten token-to-expert assignments and identify owner GPUs.
        local_token_ids = torch.arange(
            tokens_per_rank, device=device
        ).repeat_interleave(top_k)

        flat_experts = expert_indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)

        destinations = torch.div(
            flat_experts,
            experts_per_rank,
            rounding_mode="floor",
        )
        order = torch.argsort(destinations)

        send_hidden = hidden[local_token_ids[order]].contiguous()
        send_experts = flat_experts[order].contiguous()
        send_weights = flat_weights[order].contiguous()
        send_token_ids = local_token_ids[order].contiguous()

        send_counts = torch.bincount(
            destinations,
            minlength=world_size,
        ).to(torch.int64)

        send_splits, recv_splits = exchange_counts(send_counts)
        recv_total = sum(recv_splits)

        # Dispatch hidden states, expert IDs, routing weights, and token IDs.
        recv_hidden = all_to_all_rows(
            send_hidden,
            send_splits,
            recv_splits,
            (hidden_dim,),
        )
        recv_experts = all_to_all_rows(
            send_experts,
            send_splits,
            recv_splits,
            (),
        )
        recv_weights = all_to_all_rows(
            send_weights,
            send_splits,
            recv_splits,
            (),
        )
        recv_token_ids = all_to_all_rows(
            send_token_ids,
            send_splits,
            recv_splits,
            (),
        )

        if recv_total:
            received_owner = recv_experts // experts_per_rank
            assert torch.all(received_owner == rank), (
                f"Rank {rank} received an expert it does not own"
            )

        # Execute local experts using CUDA Tile and independently calculate
        # the PyTorch reference using the exact same pretrained parameters.
        tile_weighted_outputs = torch.empty_like(recv_hidden)
        reference_weighted_outputs = torch.empty_like(recv_hidden)

        for expert_id in range(
            first_expert,
            first_expert + experts_per_rank,
        ):
            positions = torch.where(recv_experts == expert_id)[0]
            if positions.numel() == 0:
                continue

            local_id = expert_id - first_expert
            expert_input = recv_hidden.index_select(0, positions)
            expert_weights = recv_weights.index_select(0, positions)

            # CUDA Tile implementation.
            tile_output = cutile_single_expert(
                expert_input,
                gate_up_proj[local_id],
                down_proj[local_id],
            )
            tile_weighted = (
                tile_output * expert_weights.unsqueeze(-1)
            )

            # Hugging Face-equivalent PyTorch expert calculation.
            gate_up = F.linear(
                expert_input,
                gate_up_proj[local_id],
            )
            gate, up = gate_up.chunk(2, dim=-1)
            intermediate = F.silu(gate) * up
            reference_output = F.linear(
                intermediate,
                down_proj[local_id],
            )
            reference_weighted = (
                reference_output * expert_weights.unsqueeze(-1)
            )

            tile_weighted_outputs.index_copy_(
                0, positions, tile_weighted
            )
            reference_weighted_outputs.index_copy_(
                0, positions, reference_weighted
            )

        # Return CUDA Tile outputs and PyTorch reference outputs separately.
        returned_tile_outputs = all_to_all_rows(
            tile_weighted_outputs,
            recv_splits,
            send_splits,
            (hidden_dim,),
        )
        returned_reference_outputs = all_to_all_rows(
            reference_weighted_outputs,
            recv_splits,
            send_splits,
            (hidden_dim,),
        )
        returned_token_ids = all_to_all_rows(
            recv_token_ids,
            recv_splits,
            send_splits,
            (),
        )

        # Combine each returned expert contribution at its source token.
        actual = torch.zeros(
            tokens_per_rank,
            hidden_dim,
            device=device,
            dtype=torch.float16,
        )
        expected = torch.zeros_like(actual)

        actual.index_add_(
            0,
            returned_token_ids,
            returned_tile_outputs,
        )
        expected.index_add_(
            0,
            returned_token_ids,
            returned_reference_outputs,
        )

        torch.cuda.synchronize()

        local_error = (actual - expected).abs().max().float()
        global_error = local_error.clone()
        dist.all_reduce(global_error, op=dist.ReduceOp.MAX)

        local_pass = (local_error <= 5e-2).to(torch.int32)
        dist.all_reduce(local_pass, op=dist.ReduceOp.MIN)

        print(
            f"Rank {rank}: experts "
            f"[{first_expert}, {first_expert + experts_per_rank - 1}], "
            f"received {recv_total} assignments, "
            f"returned {returned_tile_outputs.shape[0]} outputs, "
            f"max error {local_error.item():.6f}",
            flush=True,
        )

        dist.barrier()

        if rank == 0:
            print("\n" + "=" * 68)
            print("REAL-WEIGHT QWEN3 EXPERT-PARALLEL CORRECTNESS")
            print("=" * 68)
            print("Model:", args.model)
            print("MoE layer:", args.layer)
            print("Execution: CUDA Tile experts + NCCL dispatch/combine")
            print("GPU count:", world_size)
            print("Tokens:", args.num_tokens)
            print("Hidden dimension:", hidden_dim)
            print("Experts:", num_experts)
            print("Experts per GPU:", experts_per_rank)
            print("Top-k:", top_k)
            print("Maximum absolute error:", global_error.item())
            if local_pass.item() == 1:
                print("[PASS] Real-weight distributed expert execution")
            else:
                print("[FAIL] Real-weight distributed correctness")

        assert local_pass.item() == 1, (
            f"Real-weight expert-parallel correctness failed: {global_error.item()}"
        )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
