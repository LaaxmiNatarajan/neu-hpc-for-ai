
"""Run a two-H200 vLLM server and benchmark it with AIPerf."""

import os
import subprocess
import time

import modal


app = modal.App("qwen3-vllm-two-gpu-aiperf")

results_volume = modal.Volume.from_name(
    "qwen3-aiperf-results",
    create_if_missing=True,
)

# CUDA development image provides nvcc and CUDA development libraries.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .uv_pip_install(
        "vllm",
        "aiperf==0.13.0",
        "httpx",
    )
    .run_commands(
        "nvcc --version",
        "test -d /usr/local/cuda",
    )
)


@app.function(
    image=image,
    gpu="H200:2",
    timeout=2400,
    volumes={"/results": results_volume},
)
def run_vllm_benchmark():
    import httpx
    import torch

    model_id = "Qwen/Qwen3-0.6B"
    host = "127.0.0.1"
    port = 8000
    base_url = f"http://{host}:{port}"

    server_process = None

    print("=" * 72, flush=True)
    print("TWO-H200 vLLM AIPERF BENCHMARK", flush=True)
    print("=" * 72, flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA:", torch.version.cuda, flush=True)
    print("Visible GPUs:", torch.cuda.device_count(), flush=True)

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            f"Expected 2 GPUs, got {torch.cuda.device_count()}."
        )

    for index in range(2):
        print(
            f"GPU {index}: {torch.cuda.get_device_name(index)}",
            flush=True,
        )

    try:
        # --------------------------------------------------
        # Verify CUDA compiler.
        # --------------------------------------------------
        print("\n[CHECK] CUDA compiler", flush=True)

        subprocess.run(
            ["nvcc", "--version"],
            check=True,
        )

        print("[PASS] nvcc is available", flush=True)

        # --------------------------------------------------
        # Start vLLM using tensor parallelism across 2 GPUs.
        # --------------------------------------------------
        command = [
            "vllm",
            "serve",
            model_id,
            "--host", host,
            "--port", str(port),
            "--served-model-name", model_id,
            "--tensor-parallel-size", "2",
            "--dtype", "bfloat16",
            "--max-model-len", "512",
            "--gpu-memory-utilization", "0.85",
        ]

        print("\n[START] Launching vLLM:", flush=True)
        print(" ".join(command), flush=True)

        server_process = subprocess.Popen(
            command,
            env=os.environ.copy(),
        )

        # --------------------------------------------------
        # Wait for vLLM server health.
        # --------------------------------------------------
        print("\n[WAIT] Waiting for vLLM API server...", flush=True)

        deadline = time.time() + 900
        server_ready = False

        with httpx.Client(timeout=5.0) as client:
            while time.time() < deadline:
                if server_process.poll() is not None:
                    raise RuntimeError(
                        "vLLM exited during startup with code "
                        f"{server_process.returncode}."
                    )

                try:
                    response = client.get(f"{base_url}/health")

                    if response.status_code == 200:
                        server_ready = True
                        break

                except httpx.HTTPError:
                    pass

                time.sleep(5)

        if not server_ready:
            raise RuntimeError(
                "vLLM did not become healthy within 900 seconds."
            )

        print("[PASS] vLLM API server is healthy", flush=True)

        # --------------------------------------------------
        # Verify the served model.
        # --------------------------------------------------
        with httpx.Client(timeout=15.0) as client:
            response = client.get(f"{base_url}/v1/models")
            response.raise_for_status()

            print(
                "Served models:",
                response.json(),
                flush=True,
            )

        # --------------------------------------------------
        # Run AIPerf with the same workload as custom server.
        # --------------------------------------------------
        print("\n" + "=" * 72, flush=True)
        print("AIPERF vLLM TWO-GPU BENCHMARK", flush=True)
        print("=" * 72, flush=True)

        benchmark_dir = "/results/vllm_aiperf"
        os.makedirs(benchmark_dir, exist_ok=True)

        aiperf_command = [
            "aiperf",
            "profile",
            "--model-names", model_id,
            "--tokenizer", model_id,
            "--endpoint-type", "chat",
            "--url", base_url,
            "--streaming",
            "--use-server-token-count",
            "--concurrency", "1",
            "--request-count", "10",
            "--prompt-input-tokens-mean", "128",
            "--prompt-input-tokens-stddev", "0",
            "--prompt-output-tokens-mean", "32",
            "--prompt-output-tokens-stddev", "0",
            "--warmup-request-count", "2",
            "--wait-for-model-timeout", "120",
            "--output-artifact-dir", benchmark_dir,
            "--profile-export-prefix", "qwen3_0_6b_vllm_2gpu",
        ]

        print("AIPerf output directory:", benchmark_dir, flush=True)
        print("AIPerf workload: 10 requests, concurrency 1", flush=True)
        print("Input tokens: 128; output tokens: 32", flush=True)

        benchmark_result = subprocess.run(
            aiperf_command,
            cwd="/root",
            text=True,
        )

        # Persist artifacts, including partial results on failure.
        results_volume.commit()

        if benchmark_result.returncode != 0:
            raise RuntimeError(
                "AIPerf failed with exit code "
                f"{benchmark_result.returncode}. "
                f"Check {benchmark_dir} in the Modal Volume."
            )

        print("\n[PASS] vLLM AIPerf benchmark completed", flush=True)
        print("[PASS] Results committed to Modal Volume", flush=True)

        print("\n" + "=" * 72, flush=True)
        print("[PASS] TWO-H200 vLLM BENCHMARK COMPLETED", flush=True)
        print("=" * 72, flush=True)

    finally:
        if server_process is not None:
            print("\n[CLEANUP] Stopping vLLM...", flush=True)

            if server_process.poll() is None:
                server_process.terminate()

            try:
                server_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server_process.kill()
                server_process.wait(timeout=10)

            print("[CLEANUP] vLLM stopped.", flush=True)


@app.local_entrypoint()
def main():
    run_vllm_benchmark.remote()
