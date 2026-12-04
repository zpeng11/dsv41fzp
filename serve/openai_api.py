"""OpenAI-compatible /v1/chat/completions validation and execution over RunnerClient."""

from contextlib import contextmanager
import json
import math
import threading
import time
import uuid

from tools import text_codec as codec

from .metrics import MetricsStore
from .runner_client import RunnerError
from .stream_parser import StreamParser

ALLOWED_FIELDS = frozenset({
    "model", "messages", "tools", "tool_choice",
    "max_tokens", "max_completion_tokens",
    "temperature", "top_p", "top_k", "seed", "stop",
    "stream", "stream_options", "thinking_mode", "reasoning_effort", "n",
})


class ApiError(Exception):
    """Caller-boundary HTTP error mapped to OpenAI error JSON."""

    def __init__(self, status: int, error_type: str, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.error_type = error_type
        self.code = code
        self.message = message

    def to_payload(self) -> dict:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.code,
            }
        }


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(400, "invalid_request_error", "invalid_param",
                       f"{name} must be a number")
    try:
        val = float(value)
    except OverflowError as error:
        raise ApiError(400, "invalid_request_error", "invalid_param",
                       f"{name} must be finite") from error
    if not math.isfinite(val):
        raise ApiError(400, "invalid_request_error", "invalid_param",
                       f"{name} must be finite")
    return val


def _uint(value, name: str, *, minimum: int = 0, maximum: int = 0xFFFFFFFF) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ApiError(400, "invalid_request_error", "invalid_param",
                       f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _parse_stop(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        if not value:
            raise ApiError(400, "invalid_request_error", "invalid_stop",
                           "stop string must be non-empty")
        return [value]
    if isinstance(value, list) and 1 <= len(value) <= 4:
        if all(isinstance(s, str) and s for s in value):
            return list(value)
    raise ApiError(400, "invalid_request_error", "invalid_stop",
                   "stop must be a non-empty string or list of 1..4 non-empty strings")


class _Generation:
    """Owns a sent request until its terminal event; only the owner reads stdout."""

    def __init__(self, runner, req_id, tokens, spec, eos_ids, *, reset: bool):
        self.runner = runner
        self.req_id = req_id
        self.done = None
        self.terminal = False
        self.cancelled = False
        self._lock = threading.Lock()
        self.events = runner.generate_stream(
            req_id, tokens, spec["max_new_tokens"],
            sampling=spec["sampling"], stop_token_ids=eos_ids, reset=reset)

    def cancel(self):
        with self._lock:
            if not self.terminal and not self.cancelled:
                self.runner.cancel(self.req_id)
                self.cancelled = True

    def __iter__(self):
        try:
            for event in self.events:
                if event["type"] == "done":
                    with self._lock:
                        self.terminal = True
                        self.done = event
                yield event
        except RunnerError as error:
            if error.terminal:
                with self._lock:
                    self.terminal = True
            raise

    def drain(self):
        if not self.terminal:
            self.cancel()
            try:
                for _ in self:
                    pass
            except RunnerError:
                if not self.terminal:
                    raise
            if not self.terminal:
                raise RunnerError("runner_protocol", "generation has no terminal event")


class _OpenAIStreamAdapter:
    """Formats ChatService stream events as OpenAI chat.completion.chunk SSE."""

    def __init__(self, chat: "ChatService", *, include_usage: bool):
        self._chat = chat
        self._include_usage = include_usage

    def on_start(self, req_id: str, created: int, input_tokens: int,
                 reused_tokens: int) -> list[bytes]:
        return [self._chat._chunk_sse(req_id, created, {"role": "assistant"})]

    def on_delta(self, req_id: str, created: int, delta: dict) -> list[bytes]:
        return [self._chat._chunk_sse(req_id, created, delta)]

    def on_finish(self, req_id: str, created: int, finish_reason: str,
                  matched_stop: str | None, input_tokens: int,
                  output_tokens: int, reused_tokens: int) -> list[bytes]:
        chunks = [self._chat._chunk_sse(req_id, created, {},
                                        finish_reason=finish_reason)]
        if self._include_usage:
            chunks.append(self._chat._chunk_sse(
                req_id, created, {},
                usage={
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            ))
        chunks.append(b"data: [DONE]\n\n")
        return chunks


class ChatService:
    """Serializes chat completion requests onto a single persistent runner."""

    def __init__(self, runner, tokenizer, metrics: MetricsStore, *,
                 model_name: str, default_max_tokens: int, max_queue: int):
        self._runner = runner
        self._tokenizer = tokenizer
        self._metrics = metrics
        self._model_name = model_name
        self._default_max_tokens = default_max_tokens
        self._queue_slots = threading.BoundedSemaphore(max_queue + 1)
        self._infer_lock = threading.Lock()
        self._session_tokens: list[int] = []
        self._vocab = int(runner.ready["vocabulary"])
        eos_id = tokenizer.token_to_id(codec.EOS_TOKEN)
        self._eos_ids = [eos_id] if eos_id is not None and 0 <= eos_id < self._vocab else []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def default_max_tokens(self) -> int:
        return self._default_max_tokens

    @property
    def vocab_size(self) -> int:
        return self._vocab

    @property
    def capacity(self) -> int:
        return self._runner.capacity

    def models_payload(self) -> dict:
        return {
            "object": "list",
            "data": [{
                "id": self._model_name,
                "object": "model",
                "created": 0,
                "owned_by": "dsv41fzp",
            }],
        }

    def validate_chat_request(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "invalid_request_error", "invalid_body",
                           "request body must be a JSON object")
        unknown = set(body) - ALLOWED_FIELDS
        if unknown:
            raise ApiError(400, "invalid_request_error", "unsupported_field",
                           f"unsupported fields: {sorted(unknown)}")

        model = body.get("model", self._model_name)
        if not isinstance(model, str) or model != self._model_name:
            raise ApiError(404, "invalid_request_error", "model_not_found",
                           f"unknown model {model!r}; loaded model is {self._model_name!r}")

        n = body.get("n", 1)
        if type(n) is not int or n != 1:
            raise ApiError(400, "invalid_request_error", "unsupported_field",
                           "only n=1 is supported")

        tool_choice = body.get("tool_choice")
        if tool_choice not in (None, "auto"):
            raise ApiError(400, "invalid_request_error", "unsupported_field",
                           "only tool_choice='auto' is supported")

        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise ApiError(400, "invalid_request_error", "invalid_param",
                           "stream must be a boolean")

        include_usage = False
        if "stream_options" in body and body["stream_options"] is not None:
            opts = body["stream_options"]
            if (not isinstance(opts, dict) or
                    set(opts) - {"include_usage"} or
                    not isinstance(opts.get("include_usage", False), bool)):
                raise ApiError(400, "invalid_request_error", "invalid_param",
                               "invalid stream_options")
            include_usage = bool(opts.get("include_usage", False))

        # Default sampling follows docs/MODEL.md §5 (temperature=1.0, top_p=0.95).
        temperature = _finite_number(body.get("temperature", 1.0), "temperature")
        if temperature < 0.0:
            raise ApiError(400, "invalid_request_error", "invalid_param",
                           "temperature must be >= 0")
        top_p = _finite_number(body.get("top_p", 0.95), "top_p")
        if not 0.0 < top_p <= 1.0:
            raise ApiError(400, "invalid_request_error", "invalid_param",
                           "top_p must be in (0, 1]")
        top_k = _uint(body.get("top_k", 0), "top_k")
        seed = _uint(body.get("seed", 0), "seed", maximum=0xFFFFFFFFFFFFFFFF)
        stop_strings = _parse_stop(body.get("stop"))

        max_tokens_raw = body.get("max_completion_tokens", body.get("max_tokens"))
        max_tokens = (self._default_max_tokens if max_tokens_raw is None
                      else _uint(max_tokens_raw, "max_tokens", minimum=1))

        codec_input: dict = {"messages": body.get("messages")}
        for key in ("tools", "thinking_mode", "reasoning_effort"):
            if key in body and body[key] is not None:
                codec_input[key] = body[key]
        try:
            messages, defaults = codec.messages_from_json(codec_input)
            thinking_mode = defaults.get("thinking_mode", "thinking")
            effort = defaults.get("reasoning_effort", "high")
            prompt_ids = codec.encode_chat(
                self._tokenizer, messages,
                thinking_mode=thinking_mode, reasoning_effort=effort,
            )
        except codec.CodecError as error:
            raise ApiError(400, "invalid_request_error", error.code,
                           error.detail) from error

        if not prompt_ids:
            raise ApiError(400, "invalid_request_error", "empty_prompt",
                           "prompt encodes to zero tokens")
        if any(not 0 <= tid < self._vocab for tid in prompt_ids):
            raise ApiError(400, "invalid_request_error", "invalid_token",
                           "prompt token outside runner vocabulary")
        if len(prompt_ids) > self._runner.capacity:
            raise ApiError(400, "invalid_request_error", "context_length_exceeded",
                           f"prompt length {len(prompt_ids)} exceeds capacity {self._runner.capacity}")

        return {
            "prompt_ids": prompt_ids,
            "max_new_tokens": max_tokens,
            "sampling": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
            },
            "stop_strings": stop_strings,
            "thinking_mode": thinking_mode,
            "stream": stream,
            "include_usage": include_usage,
        }

    def _acquire_slot(self) -> None:
        if not self._runner.is_alive():
            self._metrics.set_unhealthy()
            raise ApiError(503, "server_error", "runner_unavailable",
                           "model runner is unavailable")
        if not self._queue_slots.acquire(blocking=False):
            self._metrics.on_rejected()
            raise ApiError(429, "rate_limit_error", "queue_full",
                           "server queue is full")
        self._metrics.on_enqueue()

    def _chunk_sse(self, completion_id: str, created: int, delta: dict,
                   finish_reason: str | None = None,
                   usage: dict | None = None) -> bytes:
        payload: dict = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self._model_name,
            "choices": ([] if usage is not None and finish_reason is None and not delta
                        else [{"index": 0, "delta": delta,
                               "finish_reason": finish_reason}]),
        }
        if usage is not None:
            payload["usage"] = usage
        return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")

    def _prepare_runner_input(self, spec: dict) -> tuple[bool, list[int], int]:
        """Reuse KV state via reset=False when prompt strictly extends cached tokens."""
        prompt_ids = spec["prompt_ids"]
        max_new_tokens = spec["max_new_tokens"]
        cached = self._session_tokens
        if (cached
                and getattr(self._runner, "session_valid", True)
                and self._runner.position == len(cached)
                and len(prompt_ids) > len(cached)
                and prompt_ids[:len(cached)] == cached
                and len(prompt_ids) + max_new_tokens <= self._runner.capacity):
            reused = len(cached)
            self._metrics.on_prefix_cache(hit=True, tokens_reused=reused)
            return False, prompt_ids[reused:], reused
        self._session_tokens = []
        self._metrics.on_prefix_cache(hit=False, tokens_reused=0)
        return True, prompt_ids, 0

    def _update_session_tokens(self, prompt_ids: list[int],
                               generated_ids: list[int],
                               done_event: dict | None,
                               *, clean: bool) -> None:
        if (not clean or done_event is None
                or not getattr(self._runner, "session_valid", True)):
            self._session_tokens = []
            return
        committed = list(prompt_ids) + (generated_ids[:-1] if generated_ids else [])
        if len(committed) == int(done_event["position"]):
            self._session_tokens = committed
        else:
            self._session_tokens = []

    def _matched_stop_string(self, generated_ids: list[int], spec: dict) -> str | None:
        stop_strings = spec.get("stop_strings") or []
        if not stop_strings or not generated_ids:
            return None
        raw = codec.decode_ids(self._tokenizer, generated_ids,
                               skip_special_tokens=False)
        if raw.endswith(codec.EOS_TOKEN):
            raw = raw[:-len(codec.EOS_TOKEN)]
        if spec["thinking_mode"] == "thinking":
            _, sep, body = raw.partition(codec.THINKING_END_TOKEN)
            if not sep:
                return None
        else:
            body = raw
        best_idx = -1
        best_stop = None
        for stop in stop_strings:
            idx = body.find(stop)
            if idx >= 0 and (best_idx < 0 or idx < best_idx):
                best_idx = idx
                best_stop = stop
        dsml_idx = body.find("\n\n" + codec.DSML_CALLS)
        if best_idx >= 0 and (dsml_idx < 0 or best_idx < dsml_idx):
            return best_stop
        return None

    def complete(self, spec: dict) -> dict:
        result = self.execute_blocking(spec, req_id_prefix="chatcmpl")
        message: dict = {
            "role": "assistant",
            "content": result["content"],
            "reasoning_content": result["reasoning_content"],
        }
        if result["tool_calls"]:
            message["tool_calls"] = result["tool_calls"]
        pt = result["prompt_tokens"]
        ct = result["completion_tokens"]
        return {
            "id": result["id"],
            "object": "chat.completion",
            "created": result["created"],
            "model": self._model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": result["finish_reason"],
            }],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
            },
        }

    def execute_blocking(self, spec: dict, *, req_id_prefix: str = "chatcmpl") -> dict:
        self._acquire_slot()
        req_id = f"{req_id_prefix}-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        try:
            with self._infer_lock:
                self._metrics.on_dequeue_start()
                return self._run_blocking(req_id, created, spec)
        finally:
            self._queue_slots.release()

    @contextmanager
    def _generation(self, req_id, tokens, spec, *, reset: bool):
        generation = None
        try:
            if not self._runner.is_alive():
                raise RunnerError("runner_unavailable", "model runner is unavailable",
                                  status_code=503)
            generation = _Generation(
                self._runner, req_id, tokens, spec, self._eos_ids, reset=reset,
            )
            yield generation
        finally:
            try:
                if generation is not None:
                    generation.drain()
            except Exception as error:
                self._session_tokens = []
                self._metrics.set_unhealthy()
                self._runner.close()
                raise ApiError(503, "server_error", "runner_unavailable",
                               "could not drain generation terminal event") from error

    def _run_blocking(self, req_id: str, created: int, spec: dict) -> dict:
        parser = StreamParser(
            self._tokenizer, thinking_mode=spec["thinking_mode"],
            stop_strings=spec["stop_strings"],
        )
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        t0 = time.monotonic()
        first_token_at: float | None = None
        done_event: dict | None = None
        ok = False
        generation = None
        generated_ids: list[int] = []
        reused_tokens = 0
        try:
            reset, runner_tokens, reused_tokens = self._prepare_runner_input(spec)
            with self._generation(req_id, runner_tokens, spec, reset=reset) as generation:
                for event in generation:
                    if event["type"] == "token":
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        tid = int(event["output_token_id"])
                        generated_ids.append(tid)
                        deltas, stop_hit = parser.feed(tid)
                        for d in deltas:
                            if "reasoning_content" in d:
                                reasoning_parts.append(d["reasoning_content"])
                            if "content" in d:
                                content_parts.append(d["content"])
                        if stop_hit:
                            generation.cancel()
                    else:
                        done_event = event
            assert done_event is not None
            final_deltas, finish_reason, tool_calls = parser.finalize(
                str(done_event["finish_reason"]))
            for d in final_deltas:
                if "reasoning_content" in d:
                    reasoning_parts.append(d["reasoning_content"])
                if "content" in d:
                    content_parts.append(d["content"])
            matched_stop = (
                self._matched_stop_string(generated_ids, spec)
                if finish_reason == "stop" and spec["stop_strings"] else None
            )
            ok = True
        except RunnerError as error:
            self._session_tokens = []
            if not self._runner.is_alive():
                self._metrics.set_unhealthy()
            raise ApiError(error.status_code, "server_error", error.code,
                           error.message) from error
        finally:
            final_done = generation.done if generation else done_event
            clean = ok and not (generation is not None and generation.cancelled)
            self._update_session_tokens(
                spec["prompt_ids"], generated_ids, final_done, clean=clean,
            )
            self._record_metrics(
                final_done, t0, first_token_at, ok=ok, cancelled=False,
                prompt_tokens=len(spec["prompt_ids"]) if final_done is not None else 0,
            )

        return {
            "id": req_id,
            "created": created,
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "matched_stop": matched_stop,
            "prompt_tokens": len(spec["prompt_ids"]),
            "completion_tokens": int(done_event["completion_tokens"]),
            "reused_tokens": reused_tokens,
        }

    def stream(self, spec: dict, start_sse, write_chunk, monitor=None) -> None:
        self.execute_stream(
            spec, start_sse, write_chunk,
            _OpenAIStreamAdapter(self, include_usage=spec["include_usage"]),
            monitor=monitor, req_id_prefix="chatcmpl",
        )

    def execute_stream(self, spec: dict, start_sse, write_chunk, adapter,
                       monitor=None, *, req_id_prefix: str = "chatcmpl") -> None:
        self._acquire_slot()
        req_id = f"{req_id_prefix}-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        try:
            with self._infer_lock:
                self._metrics.on_dequeue_start()
                self._run_streaming(req_id, created, spec, start_sse, write_chunk,
                                    adapter, monitor)
        finally:
            self._queue_slots.release()

    def _run_streaming(self, req_id: str, created: int, spec: dict,
                       start_sse, write_chunk, adapter, monitor=None) -> None:
        parser = StreamParser(
            self._tokenizer, thinking_mode=spec["thinking_mode"],
            stop_strings=spec["stop_strings"],
        )
        t0 = time.monotonic()
        first_token_at: float | None = None
        done_event: dict | None = None
        disconnected = threading.Event()
        ok = False
        generation = None
        generated_ids: list[int] = []
        reused_tokens = 0
        try:
            start_sse()
            reset, runner_tokens, reused_tokens = self._prepare_runner_input(spec)
            for chunk in adapter.on_start(
                req_id, created, len(spec["prompt_ids"]), reused_tokens
            ):
                write_chunk(chunk)
            with self._generation(req_id, runner_tokens, spec, reset=reset) as generation:
                def on_disconnect():
                    disconnected.set()
                    generation.cancel()

                try:
                    if monitor is not None:
                        monitor.start(on_disconnect)
                    for event in generation:
                        if event["type"] == "token":
                            if first_token_at is None:
                                first_token_at = time.monotonic()
                            tid = int(event["output_token_id"])
                            generated_ids.append(tid)
                            if disconnected.is_set():
                                continue
                            deltas, stop_hit = parser.feed(tid)
                            for d in deltas:
                                for chunk in adapter.on_delta(req_id, created, d):
                                    write_chunk(chunk)
                            if stop_hit:
                                generation.cancel()
                        else:
                            done_event = event
                finally:
                    if monitor is not None:
                        monitor.close()

            if not disconnected.is_set() and done_event is not None:
                final_deltas, finish_reason, _ = parser.finalize(
                    str(done_event["finish_reason"]))
                matched_stop = (
                    self._matched_stop_string(generated_ids, spec)
                    if finish_reason == "stop" and spec["stop_strings"] else None
                )
                try:
                    for d in final_deltas:
                        for chunk in adapter.on_delta(req_id, created, d):
                            write_chunk(chunk)
                    for chunk in adapter.on_finish(
                        req_id, created, finish_reason, matched_stop,
                        len(spec["prompt_ids"]),
                        int(done_event["completion_tokens"]),
                        reused_tokens,
                    ):
                        write_chunk(chunk)
                except OSError:
                    disconnected.set()
            ok = not disconnected.is_set()
        except OSError:
            disconnected.set()
        except RunnerError as error:
            self._session_tokens = []
            if not self._runner.is_alive():
                self._metrics.set_unhealthy()
            raise ApiError(error.status_code, "server_error", error.code,
                           error.message) from error
        finally:
            final_done = generation.done if generation else done_event
            cancelled = disconnected.is_set()
            clean = (ok and not cancelled
                     and not (generation is not None and generation.cancelled))
            self._update_session_tokens(
                spec["prompt_ids"], generated_ids, final_done, clean=clean,
            )
            self._record_metrics(
                final_done, t0, first_token_at, ok=ok, cancelled=cancelled,
                prompt_tokens=len(spec["prompt_ids"]) if final_done is not None else 0,
            )

    def _record_metrics(self, done_event: dict | None, t0: float,
                        first_token_at: float | None, *, ok: bool,
                        cancelled: bool, prompt_tokens: int = 0) -> None:
        end = time.monotonic()
        pt = prompt_tokens if done_event else 0
        ct = int(done_event["completion_tokens"]) if done_event else 0
        ttft = (first_token_at - t0) if first_token_at is not None else 0.0
        tpot = ((end - first_token_at) / (ct - 1)
                if first_token_at is not None and ct > 1 else 0.0)
        self._metrics.on_finish(
            ok=ok, cancelled=cancelled, prompt_tokens=pt,
            completion_tokens=ct, ttft=ttft, tpot=tpot,
            runner_metrics=done_event.get("metrics") if done_event else None,
        )
