
"""Run two GPU-backed API workers, load balancer, and AIPerf on Modal."""

import os
import subprocess
import time
import json
import modal


app = modal.App("qwen3-two-gpu-load-balancer")

results_volume = modal.Volume.from_name(
    "qwen3-aiperf-results",
    create_if_missing=True,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.10.0",
        "transformers",
        "accelerate",
        "sentencepiece",
        "fastapi",
        "uvicorn",
        "httpx",
        "aiperf==0.13.0",
    )
    .add_local_dir("final", remote_path="/root/final")
)


@app.function(
    image=image,
    gpu="H200:2",
    timeout=2400,
    volumes={"/results": results_volume},
)
def run_test():
    import httpx
    import torch

    root = "/root/final"
    worker_ports = [8000, 8001]
    worker_processes = []
    balancer_process = None

    print("=" * 72)
    print("TWO-GPU OPENAI API LOAD BALANCER TEST")
    print("=" * 72)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Visible GPUs:", torch.cuda.device_count())

    assert torch.cuda.device_count() == 2, (
        f"Expected 2 GPUs, got {torch.cuda.device_count()}"
    )

    for index in range(2):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")

    try:
        # --------------------------------------------------
        # Start one independent API worker per GPU.
        # --------------------------------------------------
        for gpu_id, port in enumerate(worker_ports):
            env = os.environ.copy()
            env.update({
                "PYTHONPATH": root,
                "CUDA_VISIBLE_DEVICES": str(gpu_id),
                "MODEL_ID": "Qwen/Qwen3-0.6B",
                "DTYPE": "bfloat16",
                "MAX_BATCH_SIZE": "2",
                "MAX_MODEL_LEN": "512",
                "BLOCK_SIZE": "16",
                "EOS_ENABLED": "false",
                "USE_CUTILE_MOE": "false",
                "ATTENTION_IMPLEMENTATION": "sdpa",
            })

            command = [
                "uvicorn",
                "inference_server.serve:app",
                "--app-dir", root,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--log-level", "info",
            ]

            print(
                f"\n[START] API worker {gpu_id}: "
                f"GPU {gpu_id}, port {port}"
            )

            process = subprocess.Popen(command, env=env)
            worker_processes.append(process)

        # --------------------------------------------------
        # Wait for both GPU workers to become healthy.
        # --------------------------------------------------
        print("\n[WAIT] Waiting for both API workers...")

        deadline = time.time() + 900
        ready_workers = set()

        with httpx.Client(timeout=5.0) as client:
            while time.time() < deadline:
                for port in worker_ports:
                    if port in ready_workers:
                        continue

                    process_index = worker_ports.index(port)
                    process = worker_processes[process_index]

                    if process.poll() is not None:
                        raise RuntimeError(
                            f"API worker on port {port} exited "
                            f"with code {process.returncode}"
                        )

                    try:
                        response = client.get(
                            f"http://127.0.0.1:{port}/health"
                        )
                        if response.status_code == 200:
                            ready_workers.add(port)
                            print(f"[READY] Worker on port {port}")
                    except httpx.HTTPError:
                        pass

                if len(ready_workers) == len(worker_ports):
                    break

                time.sleep(2)

        assert len(ready_workers) == 2, (
            f"Only {len(ready_workers)} of 2 workers became healthy"
        )

        # --------------------------------------------------
        # Start the load balancer.
        # --------------------------------------------------
        balancer_env = os.environ.copy()
        balancer_env.update({
            "PYTHONPATH": root,
            "GPU_COUNT": "2",
            "WORKER_HOST": "127.0.0.1",
            "WORKER_PORT_BASE": "8000",
        })

        print("\n[START] Load balancer on port 9000")

        balancer_process = subprocess.Popen(
            [
                "uvicorn",
                "load_balancer:app",
                "--app-dir", root,
                "--host", "127.0.0.1",
                "--port", "9000",
                "--log-level", "info",
            ],
            env=balancer_env,
        )

        base_url = "http://127.0.0.1:9000"

        # --------------------------------------------------
        # Test load balancer and both workers.
        # --------------------------------------------------
        with httpx.Client(timeout=10.0) as client:
            deadline = time.time() + 60

            while time.time() < deadline:
                if balancer_process.poll() is not None:
                    raise RuntimeError(
                        "Load balancer exited unexpectedly."
                    )

                try:
                    response = client.get(f"{base_url}/health")
                    if response.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass

                time.sleep(1)
            else:
                raise RuntimeError(
                    "Load balancer did not become healthy."
                )

            print("\n[PASS] Load balancer health endpoint")

            health = response.json()
            print("Health response:", health)

            assert health["status"] == "ok"
            assert len(health["workers"]) == 2
            assert all(worker["healthy"] for worker in health["workers"])

            print("[PASS] Both workers are healthy")

            # --------------------------------------------------
            # Test non-streaming completion.
            # --------------------------------------------------
            payload = {
                "model": "Qwen/Qwen3-0.6B",
                "messages": [
                    {
                        "role": "user",
                        "content": "Reply with exactly: hello",
                    }
                ],
                "max_tokens": 8,
                "stream": False,
            }

            print("\n[TEST] Non-streaming completion")

            response = client.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=300.0,
            )

            print("HTTP status:", response.status_code)
            assert response.status_code == 200, response.text

            completion = response.json()
            print("Completion:", completion)

            assert completion["choices"]
            assert completion["choices"][0]["message"]["content"]
            assert completion["usage"]["completion_tokens"] > 0

            print("[PASS] Non-streaming completion")

            # --------------------------------------------------
            # Test streaming completion.
            # --------------------------------------------------
            stream_payload = {
                **payload,
                "stream": True,
                "stream_options": {
                    "include_usage": True,
                },
            }

            print("\n[TEST] Streaming completion")

            stream_chunks = []
            stream_done = False
            stream_usage = None

            with client.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json=stream_payload,
                timeout=300.0,
            ) as response:
                print("HTTP status:", response.status_code)
                assert response.status_code == 200

                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue

                    data = line[len("data:"):].strip()

                    if data == "[DONE]":
                        stream_done = True
                        break

                    if data:
                        stream_chunks.append(data)
                        chunk = json.loads(data)

                        if (
                            chunk.get("choices") == []
                            and chunk.get("usage") is not None
                        ):
                            stream_usage = chunk["usage"]

            print("Streaming chunks received:", len(stream_chunks))
            print("Received [DONE]:", stream_done)
            print("Streaming usage:", stream_usage)

            assert stream_chunks, "No streaming chunks received."
            assert stream_done, (
                "Streaming response did not finish with [DONE]."
            )
            assert stream_usage is not None, (
                "Streaming response did not include a usage chunk."
            )
            assert stream_usage["prompt_tokens"] > 0
            assert stream_usage["completion_tokens"] > 0
            assert stream_usage["total_tokens"] == (
                stream_usage["prompt_tokens"]
                + stream_usage["completion_tokens"]
            )

            print("[PASS] Streaming completion and token usage")

            # --------------------------------------------------
            # Verify round-robin distribution.
            # --------------------------------------------------
            print("\n[TEST] Round-robin distribution")

            metrics = {}

            for port in worker_ports:
                response = client.get(
                    f"http://127.0.0.1:{port}/metrics"
                )
                response.raise_for_status()

                metrics[port] = response.json()
                print(f"Worker {port} metrics:", metrics[port])

            completed_counts = [
                metrics[port].get("completed", 0)
                for port in worker_ports
            ]

            assert all(count >= 1 for count in completed_counts), (
                "Expected both workers to complete at least one request. "
                f"Observed counts: {completed_counts}"
            )

            print("[PASS] Requests reached both GPU workers")

        # --------------------------------------------------
        # Run AIPerf while the workers and load balancer are alive.
        # --------------------------------------------------
        print("\n" + "=" * 72)
        print("AIPERF CUSTOM TWO-GPU BENCHMARK")
        print("=" * 72)

        benchmark_dir = "/results/custom_aiperf"
        os.makedirs(benchmark_dir, exist_ok=True)

        aiperf_command = [
            "aiperf",
            "profile",
            "--model-names", "Qwen/Qwen3-0.6B",
            "--tokenizer", "Qwen/Qwen3-0.6B",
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
            "--profile-export-prefix", "qwen3_0_6b_lb_2gpu",
        ]

        print("AIPerf output directory:", benchmark_dir)
        print("AIPerf workload: 10 requests, concurrency 1")
        print("Input tokens: 128; output tokens: 32")

        benchmark_result = subprocess.run(
            aiperf_command,
            cwd=root,
            text=True,
        )

        # Persist artifacts even if AIPerf reports an error.
        results_volume.commit()

        if benchmark_result.returncode != 0:
            raise RuntimeError(
                "AIPerf benchmark failed with exit code "
                f"{benchmark_result.returncode}. "
                f"Check artifacts in {benchmark_dir}."
            )

        print("\n[PASS] AIPerf benchmark completed")
        print("[PASS] Results committed to Modal Volume")

        # --------------------------------------------------
        # Final status.
        # --------------------------------------------------
        print("\n" + "=" * 72)
        print("[PASS] TWO-GPU LOAD BALANCER AND AIPERF TEST COMPLETED")
        print("=" * 72)

    finally:
        print("\n[CLEANUP] Stopping processes...")

        processes = []

        if balancer_process is not None:
            processes.append(balancer_process)

        processes.extend(worker_processes)

        for process in processes:
            if process.poll() is None:
                process.terminate()

        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

        print("[CLEANUP] All processes stopped.")


@app.local_entrypoint()
def main():
    run_test.remote()
