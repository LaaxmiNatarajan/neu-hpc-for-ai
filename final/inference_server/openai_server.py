
import asyncio
import json
import threading
import queue
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse



class EngineWorker:
    """Run the continuous-batching engine in a background thread."""

    def __init__(self, engine):
        self.engine = engine
        self.commands = queue.Queue()
        self.event_queues = {}
        self.loop = None
        self.thread = None
        self.running = False
        self.worker_error = None
        self.lock = threading.Lock()
        self.engine.event_callback = self.on_engine_event

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return
        self.loop = asyncio.get_running_loop()
        self.running = True
        self.worker_error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self._fail_pending_commands("Inference worker is shutting down.")
        if self.thread is not None:
            self.thread.join(timeout=5)

    def is_healthy(self):
        return (
            self.worker_error is None
            and self.thread is not None
            and self.thread.is_alive()
        )

    def register_request(self, request_id):
        event_queue = asyncio.Queue()
        with self.lock:
            self.event_queues[request_id] = event_queue
        return event_queue

    def unregister_request(self, request_id):
        with self.lock:
            self.event_queues.pop(request_id, None)

    def on_engine_event(self, event):
        request_id = event.get("request_id")
        with self.lock:
            event_queue = self.event_queues.get(request_id)
        if event_queue is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(event_queue.put_nowait, event)
            except RuntimeError:
                pass

    def submit(self, request_id, prompt, max_new_tokens):
        if not self.is_healthy():
            raise RuntimeError(
                self.worker_error or "Inference worker is not running."
            )
        done = threading.Event()
        result = {}
        self.commands.put({
            "request_id": request_id,
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "done": done,
            "result": result,
        })
        if not done.wait(timeout=120):
            raise TimeoutError("Timed out waiting for engine request acceptance.")
        if "error" in result:
            raise RuntimeError(result["error"])

    def _submit_command(self, command):
        try:
            self.engine.submit(
                request_id=command["request_id"],
                prompt=command["prompt"],
                max_new_tokens=command["max_new_tokens"],
            )
        except Exception as exc:
            command["result"]["error"] = str(exc)
        finally:
            command["done"].set()

    def _notify_all_errors(self, message):
        with self.lock:
            queues = list(self.event_queues.values())
        for event_queue in queues:
            if self.loop is not None:
                try:
                    self.loop.call_soon_threadsafe(
                        event_queue.put_nowait,
                        {"event": "error", "message": message},
                    )
                except RuntimeError:
                    pass

    def _fail_pending_commands(self, message):
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            command["result"]["error"] = message
            command["done"].set()

    def run(self):
        try:
            while self.running:
                try:
                    command = self.commands.get(timeout=0.05)
                except queue.Empty:
                    command = None

                if not self.running:
                    if command is not None:
                        command["result"]["error"] = "Worker is shutting down."
                        command["done"].set()
                    break

                if command is not None:
                    self._submit_command(command)

                if self.engine.waiting or self.engine.active:
                    self.engine.step()

        except Exception as exc:
            self.worker_error = str(exc)
            print("[ENGINE ERROR]", repr(exc))
            self._notify_all_errors(self.worker_error)
        finally:
            self.running = False
            self._fail_pending_commands(
                self.worker_error or "Inference worker stopped."
            )


def create_app(engine, tokenizer, model_name="Qwen/Qwen3-0.6B"):
    app = FastAPI(title="Qwen3 Inference Server")
    worker = EngineWorker(engine)

    @app.on_event("startup")
    async def startup():
        worker.start()

    @app.on_event("shutdown")
    async def shutdown():
        worker.stop()

    @app.get("/health")
    async def health():
        if not worker.is_healthy():
            raise HTTPException(
                status_code=503,
                detail=worker.worker_error or "Inference worker is not running.",
            )

        return {
            "status": "ok",
            "model": model_name,
            "engine": type(engine).__name__,
            "worker": "healthy",
        }

    @app.get("/metrics")
    async def metrics():
        if worker.worker_error is not None:
            raise HTTPException(
                status_code=503,
                detail=worker.worker_error,
            )

        return engine.get_metrics()

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: dict):
        # --------------------------------------------------
        # 1. Validate messages
        # --------------------------------------------------
        messages = payload.get("messages")

        if not isinstance(messages, list) or not messages:
            raise HTTPException(
                status_code=400,
                detail="messages must be a non-empty list.",
            )

        for message in messages:
            if not isinstance(message, dict):
                raise HTTPException(
                    status_code=400,
                    detail="Each message must be an object.",
                )

            if (
                not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Each message must contain a non-empty string content field.",
                )

            if message.get("role") not in ("system", "user", "assistant"):
                raise HTTPException(
                    status_code=400,
                    detail="Message role must be system, user, or assistant.",
                )

        # --------------------------------------------------
        # 2. Format chat prompt
        # --------------------------------------------------
        try:
            if hasattr(tokenizer, "apply_chat_template"):
                enable_thinking = payload.get("enable_thinking", False)

                if not isinstance(enable_thinking, bool):
                    raise HTTPException(
                        status_code=400,
                        detail="enable_thinking must be a boolean.",
                    )

                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            else:
                prompt = "\n".join(
                    f"{message.get('role', 'user')}: {message['content']}"
                    for message in messages
                )

        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not format chat messages: {exc}",
            )

        # TEMPORARY DEBUG: inspect the rendered Qwen3 chat prompt.
        print("DEBUG enable_thinking:", payload.get("enable_thinking", False))
        print("DEBUG rendered prompt:", repr(prompt), flush=True)

        # --------------------------------------------------
        # 3. Validate generation length
        # --------------------------------------------------
        try:
            max_new_tokens = int(
                payload.get(
                    "max_completion_tokens",
                    payload.get("max_tokens", 128),
                )
            )

        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="max_tokens must be an integer.",
            )

        if max_new_tokens < 1:
            raise HTTPException(
                status_code=400,
                detail="max_tokens must be positive.",
            )

        max_seq_len = getattr(engine, "max_seq_len", None)

        if max_seq_len is not None:
            prompt_length = len(
                tokenizer(
                    prompt,
                    add_special_tokens=False,
                )["input_ids"]
            )

            available_tokens = max_seq_len - prompt_length

            if available_tokens < 1:
                raise HTTPException(
                    status_code=400,
                    detail="Prompt exceeds the maximum sequence length.",
                )

            max_new_tokens = min(max_new_tokens, available_tokens)

        # --------------------------------------------------
        # 4. Register and submit request
        # --------------------------------------------------
        request_id = "chatcmpl-" + str(uuid.uuid4())

        try:
            event_queue = worker.register_request(request_id)

            await asyncio.to_thread(
                worker.submit,
                request_id,
                prompt,
                max_new_tokens,
            )

        except TimeoutError as exc:
            worker.unregister_request(request_id)
            raise HTTPException(
                status_code=504,
                detail=str(exc),
            )

        except Exception as exc:
            worker.unregister_request(request_id)
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            )

        created = int(time.time())
        response_model = payload.get("model", model_name)

        # --------------------------------------------------
        # 5. Streaming response
        # --------------------------------------------------
        if payload.get("stream", False):

            async def stream_events():
                previous_text = ""

                try:
                    initial_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": response_model,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": None,
                        }],
                    }

                    yield "data: " + json.dumps(initial_chunk) + "\n\n"

                    while True:
                        event = await asyncio.wait_for(
                            event_queue.get(),
                            timeout=600,
                        )

                        if event.get("event") == "error":
                            yield "data: " + json.dumps({
                                "error": event.get(
                                    "message",
                                    "Inference engine error",
                                )
                            }) + "\n\n"
                            break

                        if event.get("event") == "token":
                            cumulative_text = tokenizer.decode(
                                event.get("generated_tokens", []),
                                skip_special_tokens=True,
                            )

                            if cumulative_text.startswith(previous_text):
                                delta = cumulative_text[len(previous_text):]
                            else:
                                delta = cumulative_text

                            previous_text = cumulative_text

                            if delta:
                                chunk = {
                                    "id": request_id,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": response_model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"content": delta},
                                        "finish_reason": None,
                                    }],
                                }

                                yield "data: " + json.dumps(chunk) + "\n\n"

                        elif event.get("event") == "finished":
                            finish_reason = (
                                "stop"
                                if event.get("finish_reason") == "eos"
                                else "length"
                            )

                            chunk = {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": response_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason,
                                }],
                            }

                            yield "data: " + json.dumps(chunk) + "\n\n"

                            # OpenAI-compatible final usage chunk.
                            stream_options = payload.get("stream_options") or {}
                            include_usage = (
                                isinstance(stream_options, dict)
                                and stream_options.get("include_usage") is True
                            )

                            if include_usage:
                                generated_tokens = event.get(
                                    "generated_tokens", []
                                )
                                prompt_tokens = len(
                                    tokenizer(
                                        prompt,
                                        add_special_tokens=False,
                                    )["input_ids"]
                                )
                                completion_tokens = len(generated_tokens)

                                usage_chunk = {
                                    "id": request_id,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": response_model,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": (
                                            prompt_tokens + completion_tokens
                                        ),
                                    },
                                }

                                yield (
                                    "data: "
                                    + json.dumps(usage_chunk)
                                    + "\n\n"
                                )

                            break

                except asyncio.TimeoutError:
                    yield "data: " + json.dumps({
                        "error": "Generation timed out."
                    }) + "\n\n"

                except Exception as exc:
                    yield "data: " + json.dumps({
                        "error": str(exc)
                    }) + "\n\n"

                finally:
                    yield "data: [DONE]\n\n"
                    worker.unregister_request(request_id)

            return StreamingResponse(
                stream_events(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        # --------------------------------------------------
        # 6. Non-streaming response
        # --------------------------------------------------
        try:
            final_event = None

            while True:
                event = await asyncio.wait_for(
                    event_queue.get(),
                    timeout=600,
                )

                if event.get("event") == "error":
                    raise RuntimeError(
                        event.get("message", "Inference engine error")
                    )

                if event.get("event") == "finished":
                    final_event = event
                    break

            generated_tokens = final_event.get("generated_tokens", [])

            generated_text = tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            )

            prompt_tokens = len(
                tokenizer(
                    prompt,
                    add_special_tokens=False,
                )["input_ids"]
            )

            completion_tokens = len(generated_tokens)

            finish_reason = (
                "stop"
                if final_event.get("finish_reason") == "eos"
                else "length"
            )

            print(
                f"[API] Request completed: {request_id}, "
                f"prompt_tokens={prompt_tokens}, "
                f"completion_tokens={completion_tokens}"
            )

            return {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": response_model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": generated_text,
                    },
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail="Generation timed out.",
            )

        except Exception as exc:
            print("[API RESPONSE ERROR]", repr(exc))
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            )

        finally:
            worker.unregister_request(request_id)

    return app
