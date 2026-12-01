"""CUDA Tile implementation of Qwen3 MoE expert computation.

The two matrix multiplications use CUDA Tile. Token dispatch and
SiLU/gating use PyTorch in this first correctness-oriented version.
"""

import torch
import cuda.tile as ct


@ct.kernel
def _tiled_gemm(
    A,
    B,
    C,
    M: ct.Constant[int],
    N: ct.Constant[int],
    K: ct.Constant[int],
    TM: ct.Constant[int],
    TN: ct.Constant[int],
    TK: ct.Constant[int],
):
    pid_m = ct.bid(0)
    pid_n = ct.bid(1)

    acc = ct.full((TM, TN), 0.0, dtype=ct.float32)

    for k in range(ct.cdiv(K, TK)):
        a = ct.load(
            A,
            index=(pid_m, k),
            shape=(TM, TK),
            padding_mode=ct.PaddingMode.ZERO,
        )
        b = ct.load(
            B,
            index=(k, pid_n),
            shape=(TK, TN),
            padding_mode=ct.PaddingMode.ZERO,
        )
        acc = ct.mma(a, b, acc)

    ct.store(C, index=(pid_m, pid_n), tile=acc)


def cutile_gemm(a, b, tile_m=32, tile_n=32, tile_k=32):
    """Compute C = A @ B using CUDA Tile; return FP32 accumulation."""
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("CUDA Tile GEMM requires CUDA tensors")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Inputs must be 2D")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible GEMM shapes: {a.shape}, {b.shape}")
    if a.dtype != b.dtype:
        raise ValueError("GEMM inputs must have matching dtypes")
    if a.dtype != torch.float16:
        raise ValueError("This initial implementation supports float16 only")

    a = a.contiguous()
    b = b.contiguous()

    m, k = a.shape
    _, n = b.shape
    output = torch.empty((m, n), device=a.device, dtype=torch.float32)

    grid = (
        (m + tile_m - 1) // tile_m,
        (n + tile_n - 1) // tile_n,
    )

    ct.launch(
        torch.cuda.current_stream(),
        grid,
        _tiled_gemm,
        (a, b, output, m, n, k, tile_m, tile_n, tile_k),
    )
    return output


def cutile_single_expert(hidden_states, gate_up_proj, down_proj):
    """Run one expert for a batch of tokens.

    Args:
        hidden_states: [tokens, hidden_dim], float16 CUDA tensor
        gate_up_proj:  [2 * intermediate_dim, hidden_dim]
        down_proj:     [hidden_dim, intermediate_dim]

    Returns:
        [tokens, hidden_dim] expert outputs
    """
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must have shape [tokens, hidden_dim]")
    if gate_up_proj.ndim != 2 or down_proj.ndim != 2:
        raise ValueError("Expert weights must be 2D")
    if hidden_states.dtype != torch.float16:
        raise ValueError("Initial CUDA Tile expert supports float16 only")
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be on CUDA")

    tokens, hidden_dim = hidden_states.shape
    if gate_up_proj.shape[1] != hidden_dim:
        raise ValueError("gate_up_proj hidden dimension mismatch")

    intermediate_dim = down_proj.shape[1]
    if gate_up_proj.shape[0] != 2 * intermediate_dim:
        raise ValueError("gate_up_proj must have 2 * intermediate_dim rows")
    if down_proj.shape[0] != hidden_dim:
        raise ValueError("down_proj hidden dimension mismatch")

    # [tokens, hidden_dim] @ [hidden_dim, 2 * intermediate_dim]
    gate_up_weight_t = gate_up_proj.transpose(0, 1).contiguous()
    gate_up = cutile_gemm(hidden_states, gate_up_weight_t)
    gate_up = gate_up.to(hidden_states.dtype)

    gate, up = gate_up.chunk(2, dim=-1)
    intermediate = torch.nn.functional.silu(gate) * up

    # [tokens, intermediate_dim] @ [intermediate_dim, hidden_dim]
    down_weight_t = down_proj.transpose(0, 1).contiguous()
    output = cutile_gemm(intermediate, down_weight_t)

    return output.to(hidden_states.dtype)


def cutile_moe_experts(
    hidden_states,
    top_k_index,
    top_k_weights,
    gate_up_proj,
    down_proj,
):
    """Run selected experts and combine their weighted token outputs.

    Args:
        hidden_states: [tokens, hidden_dim]
        top_k_index:   [tokens, top_k]
        top_k_weights: [tokens, top_k]
        gate_up_proj:  [experts, 2 * intermediate_dim, hidden_dim]
        down_proj:     [experts, hidden_dim, intermediate_dim]

    Returns:
        [tokens, hidden_dim]
    """
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2D")
    if top_k_index.shape != top_k_weights.shape:
        raise ValueError("top_k_index and top_k_weights shapes must match")
    if top_k_index.shape[0] != hidden_states.shape[0]:
        raise ValueError("Token count mismatch")
    if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
        raise ValueError("Expert weights must be 3D")
    if gate_up_proj.shape[0] != down_proj.shape[0]:
        raise ValueError("Expert count mismatch")
    if top_k_index.numel() and (
        top_k_index.min().item() < 0
        or top_k_index.max().item() >= gate_up_proj.shape[0]
    ):
        raise ValueError("Expert index out of range")

    num_experts = gate_up_proj.shape[0]
    output = torch.zeros_like(hidden_states)

    for expert_id in range(num_experts):
        token_idx, top_k_pos = torch.where(top_k_index == expert_id)

        if token_idx.numel() == 0:
            continue

        expert_input = hidden_states.index_select(0, token_idx)
        expert_output = cutile_single_expert(
            expert_input,
            gate_up_proj[expert_id],
            down_proj[expert_id],
        )

        weights = top_k_weights[token_idx, top_k_pos].to(expert_output.dtype)
        expert_output = expert_output * weights.unsqueeze(-1)

        output.index_add_(0, token_idx, expert_output)

    return output
