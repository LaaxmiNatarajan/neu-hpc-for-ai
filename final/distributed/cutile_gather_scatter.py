"""CUDA Tile gather/scatter kernels for MoE token dispatch and combine."""

import torch
import cuda.tile as ct


TILE_SIZE = 128


@ct.kernel
def _gather_token_rows(
    hidden_flat,
    token_ids,
    output_flat,
    NUM_ASSIGNMENTS: ct.Constant[int],
    HIDDEN_DIM: ct.Constant[int],
    TILE: ct.Constant[int],
):
    """Gather token rows into assignment order."""
    pid = ct.bid(0)

    offsets = pid * TILE + ct.arange(TILE, dtype=ct.int32)
    valid = offsets < NUM_ASSIGNMENTS * HIDDEN_DIM

    assignment_ids = offsets // HIDDEN_DIM
    columns = offsets % HIDDEN_DIM

    source_tokens = ct.gather(
        token_ids,
        assignment_ids,
        mask=valid,
    )

    source_offsets = source_tokens * HIDDEN_DIM + columns

    values = ct.gather(
        hidden_flat,
        source_offsets,
        mask=valid,
    )

    ct.scatter(
        output_flat,
        offsets,
        values,
        mask=valid,
    )


@ct.kernel
def _scatter_expert_outputs(
    returned_flat,
    returned_token_ids,
    returned_slot_ids,
    output_flat,
    NUM_ASSIGNMENTS: ct.Constant[int],
    HIDDEN_DIM: ct.Constant[int],
    TOP_K: ct.Constant[int],
    TILE: ct.Constant[int],
):
    """Scatter each returned output into its unique token/top-k slot."""
    pid = ct.bid(0)

    offsets = pid * TILE + ct.arange(TILE, dtype=ct.int32)
    valid = offsets < NUM_ASSIGNMENTS * HIDDEN_DIM

    assignment_ids = offsets // HIDDEN_DIM
    columns = offsets % HIDDEN_DIM

    token_ids = ct.gather(
        returned_token_ids,
        assignment_ids,
        mask=valid,
    )

    slot_ids = ct.gather(
        returned_slot_ids,
        assignment_ids,
        mask=valid,
    )

    values = ct.gather(
        returned_flat,
        offsets,
        mask=valid,
    )

    destination_offsets = (
        (token_ids * TOP_K + slot_ids) * HIDDEN_DIM
        + columns
    )

    ct.scatter(
        output_flat,
        destination_offsets,
        values,
        mask=valid,
    )


def cutile_gather_token_rows(hidden, token_ids):
    """Gather hidden[token_ids] using CUDA Tile."""
    if not hidden.is_cuda or not token_ids.is_cuda:
        raise ValueError("CUDA Tile gather requires CUDA tensors")

    if hidden.ndim != 2 or token_ids.ndim != 1:
        raise ValueError("Expected hidden [tokens, hidden_dim] and token_ids [assignments]")

    hidden = hidden.contiguous()
    token_ids = token_ids.to(torch.int32).contiguous()

    num_assignments = token_ids.numel()
    hidden_dim = hidden.shape[1]

    output = torch.empty(
        (num_assignments, hidden_dim),
        device=hidden.device,
        dtype=hidden.dtype,
    )

    if num_assignments == 0:
        return output

    total_elements = num_assignments * hidden_dim

    ct.launch(
        torch.cuda.current_stream(),
        (ct.cdiv(total_elements, TILE_SIZE),),
        _gather_token_rows,
        (
            hidden.view(-1),
            token_ids,
            output.view(-1),
            num_assignments,
            hidden_dim,
            TILE_SIZE,
        ),
    )

    return output


def cutile_scatter_expert_outputs(
    returned_outputs,
    returned_token_ids,
    returned_slot_ids,
    num_tokens,
    top_k,
):
    """Scatter returned expert outputs into unique token/top-k slots."""
    if not returned_outputs.is_cuda:
        raise ValueError("CUDA Tile scatter requires CUDA tensors")

    if returned_outputs.ndim != 2:
        raise ValueError("returned_outputs must be 2D")

    if returned_token_ids.ndim != 1 or returned_slot_ids.ndim != 1:
        raise ValueError("Token IDs and slot IDs must be 1D")

    num_assignments, hidden_dim = returned_outputs.shape

    if returned_token_ids.numel() != num_assignments:
        raise ValueError("Returned token ID count mismatch")

    if returned_slot_ids.numel() != num_assignments:
        raise ValueError("Returned slot ID count mismatch")

    returned_outputs = returned_outputs.contiguous()
    returned_token_ids = returned_token_ids.to(torch.int32).contiguous()
    returned_slot_ids = returned_slot_ids.to(torch.int32).contiguous()

    output_slots = torch.zeros(
        (num_tokens, top_k, hidden_dim),
        device=returned_outputs.device,
        dtype=returned_outputs.dtype,
    )

    if num_assignments == 0:
        raise ValueError("No expert outputs returned")

    total_elements = num_assignments * hidden_dim

    ct.launch(
        torch.cuda.current_stream(),
        (ct.cdiv(total_elements, TILE_SIZE),),
        _scatter_expert_outputs,
        (
            returned_outputs.view(-1),
            returned_token_ids,
            returned_slot_ids,
            output_slots.view(-1),
            num_assignments,
            hidden_dim,
            top_k,
            TILE_SIZE,
        ),
    )

    return output_slots
