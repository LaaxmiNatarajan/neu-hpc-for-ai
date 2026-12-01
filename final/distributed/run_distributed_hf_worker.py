import os
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM

from final.distributed.distributed_hf_integration import install_distributed_ep


MODEL_ID = "Qwen/Qwen3-30B-A3B"


def main():
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        if world_size != 2:
            raise RuntimeError(
                f"This initial test expects exactly 2 ranks, got {world_size}."
            )

        if rank == 0:
            print("=" * 72, flush=True)
            print("QWEN3-30B-A3B FULL-MODEL DISTRIBUTED EXPERT PARALLELISM", flush=True)
            print("=" * 72, flush=True)

        print(
            f"Rank {rank}: GPU {local_rank}: "
            f"{torch.cuda.get_device_name(local_rank)}",
            flush=True,
        )

        # Load tokenizer and full model independently on each GPU.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        print(f"Rank {rank}: loading full Hugging Face model...", flush=True)
        load_start = time.perf_counter()

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            device_map={"": local_rank},
        )
        model.eval()

        torch.cuda.synchronize(device)
        print(
            f"Rank {rank}: model load seconds "
            f"{time.perf_counter() - load_start:.2f}",
            flush=True,
        )

        # Both ranks intentionally use the same one-token input for this
        # first correctness test. This keeps attention/model semantics
        # simple while every rank participates in every MoE collective.
        encoded = tokenizer("Hello", return_tensors="pt")
        input_ids = encoded["input_ids"][:, :1].to(device)
        attention_mask = encoded["attention_mask"][:, :1].to(device)

        # Reference output from the unmodified Hugging Face model.
        print(f"Rank {rank}: running original HF reference...", flush=True)

        with torch.inference_mode():
            reference = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=1,
            ).logits.float()

        torch.cuda.synchronize(device)

        # Replace full expert parameters with this rank's local partition
        # and install NCCL dispatch/return in all 48 MoE layers.
        print(f"Rank {rank}: installing distributed expert parallelism...", flush=True)

        replaced, first_expert, last_expert = install_distributed_ep(model)

        print(
            f"Rank {rank}: sharded experts "
            f"[{first_expert}, {last_expert - 1}] "
            f"across {replaced} MoE layers",
            flush=True,
        )

        torch.cuda.synchronize(device)
        dist.barrier()

        print(f"Rank {rank}: running distributed CUDA Tile forward...", flush=True)
        forward_start = time.perf_counter()

        with torch.inference_mode():
            actual = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=1,
            ).logits.float()

        torch.cuda.synchronize(device)
        forward_seconds = time.perf_counter() - forward_start

        if actual.shape != reference.shape:
            raise RuntimeError(
                f"Output shape mismatch: {actual.shape} vs {reference.shape}"
            )

        local_max_error = (actual - reference).abs().max()
        local_mean_error = (actual - reference).abs().mean()

        global_max_error = local_max_error.clone()
        global_mean_error = local_mean_error.clone()

        dist.all_reduce(global_max_error, op=dist.ReduceOp.MAX)
        dist.all_reduce(global_mean_error, op=dist.ReduceOp.MAX)

        # Every rank must pass the same numerical comparison.
        local_pass = torch.tensor(
            int(torch.allclose(actual, reference, rtol=5e-2, atol=5e-2)),
            device=device,
            dtype=torch.int32,
        )
        dist.all_reduce(local_pass, op=dist.ReduceOp.MIN)

        if rank == 0:
            print("\n" + "=" * 72, flush=True)
            print("DISTRIBUTED FULL-MODEL CORRECTNESS RESULTS", flush=True)
            print("=" * 72, flush=True)
            print("World size:", world_size, flush=True)
            print("MoE layers replaced:", replaced, flush=True)
            print("Experts per GPU:", last_expert - first_expert, flush=True)
            print("Reference logits shape:", tuple(reference.shape), flush=True)
            print("Distributed logits shape:", tuple(actual.shape), flush=True)
            print("Maximum absolute error:", global_max_error.item(), flush=True)
            print("Mean absolute error:", global_mean_error.item(), flush=True)
            print("Distributed forward seconds:", round(forward_seconds, 3), flush=True)
            print(
                "GPU allocated memory GiB:",
                round(torch.cuda.memory_allocated(device) / 1024**3, 2),
                flush=True,
            )

        if local_pass.item() != 1:
            raise AssertionError(
                "Distributed CUDA Tile logits do not match Hugging Face reference."
            )

        if rank == 0:
            print(
                "\n[PASS] Two-GPU full-model distributed expert-parallel "
                "forward matches Hugging Face.",
                flush=True,
            )

        dist.barrier()

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
