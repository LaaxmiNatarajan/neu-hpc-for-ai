# Final Assignment Starter

This is a clean starter layout for the final CUDA Tile / Qwen3 assignment.
It deliberately does not overwrite or modify `week07`.

## Milestones

1. **Dense baseline**: bring forward the working Qwen3 dense server and optimize it.
2. **MoE**: implement Qwen3-30B-A3B expert routing and expert computation.
3. **Two-GPU communication**: implement a small dispatch/combine test using CUDA Tile and NCCL.
4. **Expert parallelism**: scale dispatch and expert execution across K=1..8 GPUs.
5. **Final serving**: run K API workers with a load balancer and benchmark against vLLM.

## Suggested layout

- `dense/`: dense Qwen3 model and CUDA Tile kernels
- `moe/`: router, expert implementation, MoE model
- `distributed/`: dispatch/combine and expert-parallel orchestration
- `inference_server/`: API worker and load balancer
- `benchmarks/`: custom and vLLM AIPerf entry points
- `tests/`: correctness and smoke tests
- `scripts/`: repeatable setup, test, launch, and benchmark commands

## First-time setup

```bash
cd final
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the CUDA Tile, PyTorch, NCCL, Modal, and AIPerf dependencies using the
versions required by your course environment. Those versions are intentionally
not guessed here.

Copy only the source files you need from `week07`; keep `week07` as your
known-good checkpoint. Do not copy benchmark output directories or stale
virtual environments.

## Commands

```bash
# Run Python tests (once tests have been added)
./scripts/test.sh

# Run the dense implementation (requires dense/run.py)
./scripts/run_dense.sh

# Run the two-GPU communication test (requires distributed/mock_all_to_all.py)
./scripts/run_two_gpu.sh

# Run expert parallelism (requires distributed/run_ep.py)
./scripts/run_ep.sh

# Run custom and vLLM AIPerf benchmarks (requires the matching Modal files)
./scripts/bench_custom.sh
./scripts/bench_vllm.sh
```

Each command checks that its target file exists and fails with a clear message
rather than silently running the wrong program.

## Environment variables

See `scripts/env.sh`. Set `MODEL_ID`, `GPU_COUNT`, `PORT`, and Modal app/file
names to match your actual deployment. Do not put API keys or credentials in
this repository.

## Final Serving and AIPerf Benchmark

### Custom serving architecture

The custom serving implementation runs two independent Qwen3-0.6B API workers on two NVIDIA H200 GPUs.

- Worker 0 runs on GPU 0 and listens on port 8000.
- Worker 1 runs on GPU 1 and listens on port 8001.
- A round-robin load balancer listens on port 9000 and forwards requests to the workers.
- Both workers expose OpenAI-compatible chat completion and health endpoints.
- Streaming and non-streaming completion paths are supported.

The Modal deployment validates both worker health endpoints, the load balancer health endpoint, non-streaming completion, and streaming completion.

### Benchmark configuration

Both custom serving and vLLM were benchmarked using AIPerf 0.13.0 with:

| Parameter | Configuration |
|---|---|
| Model | Qwen/Qwen3-0.6B |
| Hardware | 2 NVIDIA H200 GPUs |
| Endpoint | OpenAI-compatible chat |
| Streaming | Enabled |
| Concurrency | 1 |
| Profiling requests | 10 |
| Requested input length | 128 tokens |
| Requested output length | 32 tokens |
| Warmup requests | 2 |
| Token counting | Server-reported token counts |

The custom serving configuration uses two independent API workers, one GPU per worker. The vLLM baseline uses one vLLM server with tensor parallelism across both GPUs.

### Benchmark results

Both benchmarks completed all 10 profiling requests with a 0% request error rate.

| Metric | Custom workers + load balancer | vLLM (2-GPU tensor parallel) |
|---|---:|---:|
| Average TTFT (ms) | 40.29 | 13.11 |
| Average time to second token (ms) | 78.41 | 2.65 |
| Average ITL (ms) | 79.37 | 2.48 |
| Average request latency (ms) | 2500.63 | 89.97 |
| Average decode duration (ms) | 2460.33 | 76.87 |
| Output token throughput (tokens/s) | 12.78 | 349.82 |
| Input token throughput (tokens/s) | 55.92 | 1486.75 |
| Request throughput (requests/s) | 0.399 | 10.932 |
| Actual input tokens/request | 140 | 136 |
| Output tokens/request | 32 | 32 |
| Completed requests | 10 | 10 |
| Request error rate | 0% | 0% |

### Results interpretation

In these benchmark runs, vLLM reported approximately:

- 3.07x lower average time to first token.
- 32.01x lower average inter-token latency.
- 27.79x lower average request latency.
- 27.37x higher output-token throughput.

These measurements compare two different serving architectures, not just two inference implementations. The custom configuration uses independent workers with request-level load balancing, whereas vLLM uses tensor parallelism across both GPUs.

Although both runs used the same requested input and output token settings, the actual reported input lengths differed slightly (140 tokens for custom serving and 136 for vLLM). The results should therefore be treated as an end-to-end configuration comparison rather than a strictly controlled performance comparison.

Concurrency was set to one, so these tests validate the serving and benchmarking pipeline but do not establish multi-request load-balancing scalability.

### Result artifacts

Benchmark artifacts are stored in:

- `results/aiperf_custom_verified/custom_aiperf/` — verified latest custom serving results.
- `results/aiperf_vllm/vllm_aiperf/` — vLLM benchmark results.


