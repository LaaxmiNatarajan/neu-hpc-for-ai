import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from inference_server.continuous_batch_engine import (
    VectorizedContinuousBatchEngine,
)


MODEL_ID = "Qwen/Qwen3-0.6B"

TEST_REQUESTS = [
    {
        "id": "dense_request_1",
        "prompt": "Explain how a GPU works.",
        "max_new_tokens": 5,
    },
    {
        "id": "dense_request_2",
        "prompt": "Explain how paged KV caching improves transformer inference.",
        "max_new_tokens": 5,
    },
]


def main(model=None, tokenizer=None):
    if not torch.cuda.is_available():
        raise RuntimeError("This test requires a CUDA GPU.")

    print("=" * 70)
    print("FINAL DENSE CONTINUOUS BATCH ENGINE TEST")
    print("=" * 70)

    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        model.eval()

    print("Model loaded:", MODEL_ID)

    engine = VectorizedContinuousBatchEngine(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=2,
        max_seq_len=128,
        block_size=16,
        eos_enabled=False,
    )

    print("Engine initialized.")
    print("Initial cache memory:", round(engine.cache.memory_mib(), 2), "MiB")

    # Submit both requests before starting the engine.
    for item in TEST_REQUESTS:
        request = engine.submit(
            request_id=item["id"],
            prompt=item["prompt"],
            max_new_tokens=item["max_new_tokens"],
        )
        print(
            f"Submitted {request.request_id}: "
            f"prompt_tokens={request.prompt_length}"
        )

    # Run until every request completes.
    completed = engine.run_until_complete(max_iterations=100)

    print("\n========== COMPLETED REQUESTS ==========")

    for request in completed:
        generated_text = tokenizer.decode(
            request.generated_tokens,
            skip_special_tokens=True,
        )

        print("\nRequest:", request.request_id)
        print("Generated tokens:", len(request.generated_tokens))
        print("Generated text:", repr(generated_text))
        print("Finish reason:", request.finish_reason)
        print("TTFT (ms):", round(request.ttft_seconds * 1000, 2))
        print("Latency (ms):", round(request.latency_seconds * 1000, 2))

        if request.average_itl_seconds is not None:
            print(
                "Average ITL (ms):",
                round(request.average_itl_seconds * 1000, 2),
            )

        assert len(request.generated_tokens) == request.max_new_tokens

    # Validate that all requests completed and released their cache.
    assert len(completed) == len(TEST_REQUESTS)
    assert len(engine.active) == 0
    assert len(engine.waiting) == 0

    for item in TEST_REQUESTS:
        assert not engine.cache.has_request(item["id"])

    metrics = engine.get_metrics()

    print("\n========== ENGINE METRICS ==========")
    print(metrics)

    print("\n[PASS] Dense continuous batching engine test completed.")


if __name__ == "__main__":
    main()
