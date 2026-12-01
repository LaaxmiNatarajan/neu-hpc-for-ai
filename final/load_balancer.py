import asyncio
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


GPU_COUNT = int(os.getenv("GPU_COUNT", "2"))
WORKER_HOST = os.getenv("WORKER_HOST", "127.0.0.1")
WORKER_PORT_BASE = int(os.getenv("WORKER_PORT_BASE", "8001"))

if GPU_COUNT < 1:
    raise ValueError("GPU_COUNT must be at least 1")

WORKERS = [
    f"http://{WORKER_HOST}:{WORKER_PORT_BASE + i}"
    for i in range(GPU_COUNT)
]

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}


def filtered_headers(headers):
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=5.0,
            read=None,
            write=60.0,
            pool=5.0,
        ),
        limits=httpx.Limits(
            max_connections=200,
            max_keepalive_connections=50,
        ),
    )
    app.state.next_worker = 0
    app.state.worker_lock = asyncio.Lock()

    print("[BALANCER] Workers:", WORKERS)
    yield
    await app.state.client.aclose()


app = FastAPI(
    title="Qwen3 Inference Load Balancer",
    lifespan=lifespan,
)


async def select_worker(request: Request):
    async with request.app.state.worker_lock:
        index = request.app.state.next_worker
        request.app.state.next_worker = (index + 1) % len(WORKERS)
    return index, WORKERS[index]


@app.get("/health")
async def health(request: Request):
    client = request.app.state.client

    async def check(index, url):
        try:
            response = await client.get(
                f"{url}/health",
                timeout=5.0,
            )
            return {
                "worker": index,
                "url": url,
                "status_code": response.status_code,
                "healthy": response.status_code == 200,
                "detail": response.json(),
            }
        except Exception as exc:
            return {
                "worker": index,
                "url": url,
                "healthy": False,
                "error": str(exc),
            }

    results = await asyncio.gather(
        *(check(i, url) for i, url in enumerate(WORKERS))
    )
    all_healthy = all(item["healthy"] for item in results)

    payload = {
        "status": "ok" if all_healthy else "degraded",
        "workers": results,
    }
    return JSONResponse(
        payload,
        status_code=200 if all_healthy else 503,
    )


@app.get("/metrics")
async def metrics(request: Request):
    client = request.app.state.client

    async def get_metrics(index, url):
        try:
            response = await client.get(
                f"{url}/metrics",
                timeout=10.0,
            )
            response.raise_for_status()
            data = response.json()
            data["worker"] = index
            return data
        except Exception as exc:
            return {
                "worker": index,
                "error": str(exc),
            }

    results = await asyncio.gather(
        *(get_metrics(i, url) for i, url in enumerate(WORKERS))
    )

    successful = [item for item in results if "error" not in item]

    totals = {
        "waiting": sum(item.get("waiting", 0) for item in successful),
        "active": sum(item.get("active", 0) for item in successful),
        "completed": sum(item.get("completed", 0) for item in successful),
        "max_active_batch_size": max(
            (item.get("max_active_batch_size", 0) for item in successful),
            default=0,
        ),
        "paged_cache_memory_mib": sum(
            item.get("paged_cache_memory_mib", 0) for item in successful
        ),
        "workers_responding": len(successful),
        "workers_expected": len(WORKERS),
        "requests": [
            {**item, "worker": worker["worker"]}
            for worker in successful
            for item in worker.get("requests", [])
        ],
        "worker_errors": [
            item for item in results if "error" in item
        ],
    }

    return JSONResponse(
        totals,
        status_code=200 if len(successful) == len(WORKERS) else 503,
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    index, worker_url = await select_worker(request)
    client = request.app.state.client
    body = await request.body()

    headers = filtered_headers(request.headers)

    upstream_request = client.build_request(
        "POST",
        f"{worker_url}/v1/chat/completions",
        content=body,
        headers=headers,
    )

    try:
        upstream_response = await client.send(
            upstream_request,
            stream=True,
        )
    except httpx.RequestError as exc:
        return JSONResponse(
            {
                "error": "Unable to connect to inference worker.",
                "worker": index,
                "detail": str(exc),
            },
            status_code=502,
        )

    response_headers = filtered_headers(upstream_response.headers)

    try:
        payload = await request.json()
        streaming = bool(payload.get("stream", False))
    except Exception:
        streaming = False

    if streaming:
        async def forward_stream():
            try:
                async for chunk in upstream_response.aiter_raw():
                    yield chunk
            finally:
                await upstream_response.aclose()

        response_headers["X-Inference-Worker"] = str(index)

        return StreamingResponse(
            forward_stream(),
            status_code=upstream_response.status_code,
            headers=response_headers,
        )

    content = await upstream_response.aread()
    status_code = upstream_response.status_code
    await upstream_response.aclose()

    response_headers["X-Inference-Worker"] = str(index)

    return Response(
        content=content,
        status_code=status_code,
        headers=response_headers,
    )
