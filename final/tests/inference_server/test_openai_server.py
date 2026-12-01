import asyncio
import json

import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inference_server.continuous_batch_engine import (
    VectorizedContinuousBatchEngine,
)
from inference_server.openai_server import create_app


MODEL_ID = "Qwen/Qwen3-0.6B"


async def run_api_tests(app):
    transport = httpx.ASGITransport(app=app)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            timeout=180,
        ) as client:

            print("\n========== HEALTH TEST ==========")
            response = await client.get("/health")
            print("Status:", response.status_code)
            print("Response:", response.json())
            assert response.status_code == 200
            assert response.json()["status"] == "ok"

            print("\n========== METRICS TEST ==========")
            response = await client.get("/metrics")
            print("Status:", response.status_code)
            print("Response:", response.json())
            assert response.status_code == 200

            print("\n========== INVALID REQUEST TEST ==========")
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": []},
            )
            print("Status:", response.status_code)
            print("Response:", response.json())
            assert response.status_code == 400

            print("\n========== NON-STREAMING TEST ==========")
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL_ID,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Explain BGP in one sentence.",
                        }
                    ],
                    "max_tokens": 8,
                    "stream": False,
                },
            )
            print("Status:", response.status_code)
            result = response.json()
            print(json.dumps(result, indent=2))

            assert response.status_code == 200
            assert result["object"] == "chat.completion"
            assert len(result["choices"]) == 1
            assert result["usage"]["completion_tokens"] == 8

            print("\n========== STREAMING TEST ==========")
            chunks = []

            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": MODEL_ID,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is a router?",
                        }
                    ],
                    "max_tokens": 8,
                    "stream": True,
                },
            ) as stream:
                print("Status:", stream.status_code)
                assert stream.status_code == 200

                async for line in stream.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            print("[DONE]")
                            break

                        chunk = json.loads(data)
                        chunks.append(chunk)
                        print("Chunk:", chunk)

            assert chunks
            assert any(
                chunk["choices"][0].get("delta", {}).get("role")
                == "assistant"
                for chunk in chunks
            )
            assert any(
                chunk["choices"][0].get("finish_reason") is not None
                for chunk in chunks
            )

            print("\n========== FINAL METRICS ==========")
            response = await client.get("/metrics")
            print(json.dumps(response.json(), indent=2))

            print("\n[PASS] OpenAI-compatible API integration tests passed.")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This test requires a CUDA GPU.")

    print("=" * 70)
    print("FINAL OPENAI API SERVER TEST")
    print("=" * 70)
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()

    engine = VectorizedContinuousBatchEngine(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=2,
        max_seq_len=128,
        block_size=16,
        eos_enabled=False,
    )

    app = create_app(
        engine,
        tokenizer,
        model_name=MODEL_ID,
    )

    asyncio.run(run_api_tests(app))


if __name__ == "__main__":
    main()
