Add correctness tests here before performance tuning.

Recommended order:
1. Dense logits / next-token parity against the Hugging Face reference.
2. KV-cache append, position, and release tests.
3. MoE router top-k and expert output tests.
4. Dispatch/combine correctness on two GPUs.
5. Expert-parallel output parity against a single-GPU reference.
6. API streaming and non-streaming smoke tests.
