"""Anthropic-compatible POST /v1/messages validation, translation and SSE over ChatService."""

import json
import math

from tools import text_codec as codec

from .openai_api import ApiError, ChatService

ALLOWED_ANTHROPIC_FIELDS = frozenset({
    "model", "messages", "system", "tools", "tool_choice",
    "max_tokens", "temperature", "top_p", "top_k",
    "stop_sequences", "stream", "thinking", "metadata",
})


class AnthropicApiError(Exception):
    """Caller-boundary HTTP error mapped to Anthropic error JSON."""

    def __init__(self, status: int, error_type: str, message: str):
        super().__init__(message)
        self.status = status
        self.error_type = error_type
        self.message = message

    def to_payload(self) -> dict:
        return {
            "type": "error",
            "error": {
                "type": self.error_type,
                "message": self.message,
            },
        }


def anthropic_error_from_api_error(error: ApiError) -> AnthropicApiError:
    """Map ChatService ApiError to Anthropic HTTP status and error.type."""
    mapping = {
        400: "invalid_request_error",
        404: "not_found_error",
        413: "invalid_request_error",
        429: "rate_limit_error",
        500: "api_error",
        503: "overloaded_error",
    }
    err_type = mapping.get(error.status, "api_error")
    return AnthropicApiError(error.status, err_type, error.message)


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnthropicApiError(400, "invalid_request_error", f"{name} must be a number")
    try:
        val = float(value)
    except OverflowError as error:
        raise AnthropicApiError(400, "invalid_request_error", f"{name} must be finite") from error
    if not math.isfinite(val):
        raise AnthropicApiError(400, "invalid_request_error", f"{name} must be finite")
    return val


def _uint(value, name: str, *, minimum: int = 0, maximum: int = 0xFFFFFFFF) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise AnthropicApiError(
            400, "invalid_request_error",
            f"{name} must be an integer in [{minimum}, {maximum}]",
        )
    return value


def _parse_text_blocks(value, label: str, *, allow_empty_list: bool = False) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise AnthropicApiError(400, "invalid_request_error", f"{label} must be a string or list of text blocks")
    if not value and not allow_empty_list:
        raise AnthropicApiError(400, "invalid_request_error", f"{label} must not be empty")
    parts: list[str] = []
    for idx, block in enumerate(value):
        if not isinstance(block, dict):
            raise AnthropicApiError(400, "invalid_request_error", f"{label}[{idx}] must be an object")
        btype = block.get("type")
        if btype != "text":
            raise AnthropicApiError(
                400, "invalid_request_error",
                f"{label}[{idx}].type={btype!r} is not supported; only text blocks are supported",
            )
        text = block.get("text")
        if not isinstance(text, str):
            raise AnthropicApiError(400, "invalid_request_error", f"{label}[{idx}].text must be a string")
        parts.append(text)
    return "\n\n".join(parts)


def _parse_stop_sequences(value) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise AnthropicApiError(400, "invalid_request_error", "stop_sequences must be a list of strings")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise AnthropicApiError(
                400, "invalid_request_error",
                f"stop_sequences[{idx}] must be a non-empty string",
            )
        out.append(item)
    return out


def _convert_tools(tools_raw) -> list[dict]:
    if not isinstance(tools_raw, list):
        raise AnthropicApiError(400, "invalid_request_error", "tools must be a list")
    converted: list[dict] = []
    for idx, tool in enumerate(tools_raw):
        if not isinstance(tool, dict):
            raise AnthropicApiError(400, "invalid_request_error", f"tools[{idx}] must be an object")
        name = tool.get("name")
        schema = tool.get("input_schema")
        desc = tool.get("description")
        if not isinstance(name, str) or not name:
            raise AnthropicApiError(400, "invalid_request_error", f"tools[{idx}].name must be a non-empty string")
        if not isinstance(schema, dict):
            raise AnthropicApiError(400, "invalid_request_error", f"tools[{idx}].input_schema must be an object")
        if desc is not None and not isinstance(desc, str):
            raise AnthropicApiError(400, "invalid_request_error", f"tools[{idx}].description must be a string")
        fn: dict = {"name": name, "parameters": schema}
        if desc is not None:
            fn["description"] = desc
        converted.append({"type": "function", "function": fn})
    return converted


def _convert_messages(messages_raw, system_raw) -> list[dict]:
    if not isinstance(messages_raw, list) or not messages_raw:
        raise AnthropicApiError(400, "invalid_request_error", "messages must be a non-empty list")

    out: list[dict] = []
    if system_raw is not None:
        sys_text = _parse_text_blocks(system_raw, "system", allow_empty_list=True)
        out.append({"role": "system", "content": sys_text})

    for idx, msg in enumerate(messages_raw):
        label = f"messages[{idx}]"
        if not isinstance(msg, dict):
            raise AnthropicApiError(400, "invalid_request_error", f"{label} must be an object")
        role = msg.get("role")
        if role not in ("user", "assistant"):
            raise AnthropicApiError(
                400, "invalid_request_error",
                f"{label}.role must be 'user' or 'assistant'",
            )
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise AnthropicApiError(
                400, "invalid_request_error",
                f"{label}.content must be a string or non-empty list of blocks",
            )

        if role == "user":
            for b_idx, block in enumerate(content):
                b_label = f"{label}.content[{b_idx}]"
                if not isinstance(block, dict):
                    raise AnthropicApiError(400, "invalid_request_error", f"{b_label} must be an object")
                btype = block.get("type")
                if btype == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise AnthropicApiError(400, "invalid_request_error", f"{b_label}.text must be a string")
                    out.append({"role": "user", "content": text})
                elif btype == "tool_result":
                    tool_use_id = block.get("tool_use_id")
                    if not isinstance(tool_use_id, str) or not tool_use_id:
                        raise AnthropicApiError(
                            400, "invalid_request_error",
                            f"{b_label}.tool_use_id must be a non-empty string",
                        )
                    res_content = block.get("content")
                    if res_content is None:
                        res_text = ""
                    else:
                        res_text = _parse_text_blocks(res_content, f"{b_label}.content", allow_empty_list=True)
                    out.append({"role": "tool", "tool_call_id": tool_use_id, "content": res_text})
                else:
                    raise AnthropicApiError(
                        400, "invalid_request_error",
                        f"{b_label}.type={btype!r} is not supported",
                    )
        else:
            thinking_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            for b_idx, block in enumerate(content):
                b_label = f"{label}.content[{b_idx}]"
                if not isinstance(block, dict):
                    raise AnthropicApiError(400, "invalid_request_error", f"{b_label} must be an object")
                btype = block.get("type")
                if btype == "thinking":
                    thinking = block.get("thinking")
                    if not isinstance(thinking, str):
                        raise AnthropicApiError(400, "invalid_request_error", f"{b_label}.thinking must be a string")
                    thinking_parts.append(thinking)
                elif btype == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise AnthropicApiError(400, "invalid_request_error", f"{b_label}.text must be a string")
                    text_parts.append(text)
                elif btype == "tool_use":
                    tid = block.get("id")
                    name = block.get("name")
                    inp = block.get("input")
                    if not isinstance(tid, str) or not tid:
                        raise AnthropicApiError(400, "invalid_request_error", f"{b_label}.id must be a non-empty string")
                    if not isinstance(name, str) or not name:
                        raise AnthropicApiError(400, "invalid_request_error", f"{b_label}.name must be a non-empty string")
                    if not isinstance(inp, dict):
                        raise AnthropicApiError(400, "invalid_request_error", f"{b_label}.input must be an object")
                    tool_calls.append({
                        "id": tid,
                        "type": "function",
                        "function": {"name": name, "arguments": inp},
                    })
                else:
                    raise AnthropicApiError(
                        400, "invalid_request_error",
                        f"{b_label}.type={btype!r} is not supported",
                    )
            entry: dict = {"role": "assistant", "content": "".join(text_parts)}
            if thinking_parts:
                entry["reasoning_content"] = "".join(thinking_parts)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
    return out


def _map_stop_reason(finish_reason: str, matched_stop: str | None) -> tuple[str, str | None]:
    if finish_reason == "tool_calls":
        return "tool_use", None
    if finish_reason == "length":
        return "max_tokens", None
    if finish_reason == "stop" and matched_stop is not None:
        return "stop_sequence", matched_stop
    return "end_turn", None


def _full_tool_name(call: dict) -> str:
    name = call["function"]["name"]
    ns = call.get("namespace")
    return f"{ns}::{name}" if ns else name


class _AnthropicStreamAdapter:
    """Formats ChatService stream events as Anthropic Messages SSE events."""

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._block_index = 0
        self._open_type: str | None = None
        self._emitted_blocks = 0

    @staticmethod
    def _sse(event_name: str, payload: dict) -> bytes:
        body = json.dumps(payload, ensure_ascii=False)
        return f"event: {event_name}\ndata: {body}\n\n".encode("utf-8")

    def _close_open(self) -> list[bytes]:
        if self._open_type is None:
            return []
        chunk = self._sse("content_block_stop", {
            "type": "content_block_stop",
            "index": self._block_index,
        })
        self._open_type = None
        self._block_index += 1
        return [chunk]

    def on_start(self, req_id: str, created: int, input_tokens: int,
                 reused_tokens: int) -> list[bytes]:
        return [self._sse("message_start", {
            "type": "message_start",
            "message": {
                "id": req_id,
                "type": "message",
                "role": "assistant",
                "model": self._model_name,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 0,
                    "cache_read_input_tokens": reused_tokens,
                },
            },
        })]

    def on_delta(self, req_id: str, created: int, delta: dict) -> list[bytes]:
        chunks: list[bytes] = []
        if "reasoning_content" in delta and delta["reasoning_content"]:
            if self._open_type != "thinking":
                chunks.extend(self._close_open())
                chunks.append(self._sse("content_block_start", {
                    "type": "content_block_start",
                    "index": self._block_index,
                    "content_block": {"type": "thinking", "thinking": ""},
                }))
                self._open_type = "thinking"
                self._emitted_blocks += 1
            chunks.append(self._sse("content_block_delta", {
                "type": "content_block_delta",
                "index": self._block_index,
                "delta": {"type": "thinking_delta", "thinking": delta["reasoning_content"]},
            }))

        if "content" in delta and delta["content"]:
            if self._open_type != "text":
                chunks.extend(self._close_open())
                chunks.append(self._sse("content_block_start", {
                    "type": "content_block_start",
                    "index": self._block_index,
                    "content_block": {"type": "text", "text": ""},
                }))
                self._open_type = "text"
                self._emitted_blocks += 1
            chunks.append(self._sse("content_block_delta", {
                "type": "content_block_delta",
                "index": self._block_index,
                "delta": {"type": "text_delta", "text": delta["content"]},
            }))

        if "tool_calls" in delta and delta["tool_calls"]:
            chunks.extend(self._close_open())
            for call in delta["tool_calls"]:
                idx = self._block_index
                self._block_index += 1
                self._emitted_blocks += 1
                chunks.append(self._sse("content_block_start", {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": _full_tool_name(call),
                        "input": {},
                    },
                }))
                chunks.append(self._sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": call["function"]["arguments"],
                    },
                }))
                chunks.append(self._sse("content_block_stop", {
                    "type": "content_block_stop",
                    "index": idx,
                }))
        return chunks

    def on_finish(self, req_id: str, created: int, finish_reason: str,
                  matched_stop: str | None, input_tokens: int,
                  output_tokens: int, reused_tokens: int) -> list[bytes]:
        chunks = self._close_open()
        if self._emitted_blocks == 0:
            idx = self._block_index
            self._block_index += 1
            chunks.append(self._sse("content_block_start", {
                "type": "content_block_start",
                "index": idx,
                "content_block": {"type": "text", "text": ""},
            }))
            chunks.append(self._sse("content_block_stop", {
                "type": "content_block_stop",
                "index": idx,
            }))
        stop_reason, stop_sequence = _map_stop_reason(finish_reason, matched_stop)
        chunks.append(self._sse("message_delta", {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": stop_sequence,
            },
            "usage": {
                "output_tokens": output_tokens,
            },
        }))
        chunks.append(self._sse("message_stop", {"type": "message_stop"}))
        return chunks


class AnthropicService:
    """Validates Anthropic /v1/messages requests and delegates execution to ChatService."""

    def __init__(self, chat: ChatService):
        self._chat = chat

    def validate_messages_request(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise AnthropicApiError(400, "invalid_request_error", "request body must be a JSON object")
        unknown = set(body) - ALLOWED_ANTHROPIC_FIELDS
        if unknown:
            raise AnthropicApiError(
                400, "invalid_request_error", f"unsupported fields: {sorted(unknown)}",
            )

        model = body.get("model")
        if model is None:
            raise AnthropicApiError(400, "invalid_request_error", "model is required")
        if not isinstance(model, str) or model != self._chat.model_name:
            raise AnthropicApiError(
                404, "not_found_error",
                f"unknown model {model!r}; loaded model is {self._chat.model_name!r}",
            )

        if "max_tokens" not in body or body["max_tokens"] is None:
            raise AnthropicApiError(400, "invalid_request_error", "max_tokens is required")
        max_tokens = _uint(body["max_tokens"], "max_tokens", minimum=1)

        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise AnthropicApiError(400, "invalid_request_error", "stream must be a boolean")

        if "metadata" in body and body["metadata"] is not None and not isinstance(body["metadata"], dict):
            raise AnthropicApiError(400, "invalid_request_error", "metadata must be an object")

        tool_choice = body.get("tool_choice")
        if tool_choice is not None:
            if (not isinstance(tool_choice, dict)
                    or tool_choice.get("type") != "auto"
                    or not set(tool_choice) <= {"type", "disable_parallel_tool_use"}):
                raise AnthropicApiError(
                    400, "invalid_request_error", "only tool_choice={'type': 'auto'} is supported",
                )

        thinking_mode = "thinking"
        thinking_cfg = body.get("thinking")
        if thinking_cfg is not None:
            if not isinstance(thinking_cfg, dict):
                raise AnthropicApiError(400, "invalid_request_error", "thinking must be an object")
            t_type = thinking_cfg.get("type")
            if t_type == "disabled":
                if set(thinking_cfg) != {"type"}:
                    raise AnthropicApiError(400, "invalid_request_error", "unexpected fields in disabled thinking")
                thinking_mode = "chat"
            elif t_type == "enabled":
                if not set(thinking_cfg) <= {"type", "budget_tokens"}:
                    raise AnthropicApiError(400, "invalid_request_error", "unexpected fields in thinking")
                if "budget_tokens" in thinking_cfg:
                    _uint(thinking_cfg["budget_tokens"], "thinking.budget_tokens", minimum=1)
                thinking_mode = "thinking"
            else:
                raise AnthropicApiError(
                    400, "invalid_request_error", "thinking.type must be 'enabled' or 'disabled'",
                )

        temperature = _finite_number(body.get("temperature", 1.0), "temperature")
        if temperature < 0.0:
            raise AnthropicApiError(400, "invalid_request_error", "temperature must be >= 0")
        top_p = _finite_number(body.get("top_p", 0.95), "top_p")
        if not 0.0 < top_p <= 1.0:
            raise AnthropicApiError(400, "invalid_request_error", "top_p must be in (0, 1]")
        top_k = _uint(body.get("top_k", 0), "top_k")
        stop_strings = _parse_stop_sequences(body.get("stop_sequences"))

        messages = _convert_messages(body.get("messages"), body.get("system"))
        codec_input: dict = {
            "messages": messages,
            "thinking_mode": thinking_mode,
            "reasoning_effort": "high",
        }
        if "tools" in body and body["tools"] is not None:
            codec_input["tools"] = _convert_tools(body["tools"])

        try:
            normalized_msgs, defaults = codec.messages_from_json(codec_input)
            prompt_ids = codec.encode_chat(
                self._chat.tokenizer, normalized_msgs,
                thinking_mode=defaults.get("thinking_mode", thinking_mode),
                reasoning_effort=defaults.get("reasoning_effort", "high"),
            )
        except codec.CodecError as error:
            raise AnthropicApiError(400, "invalid_request_error", error.detail) from error

        if not prompt_ids:
            raise AnthropicApiError(400, "invalid_request_error", "prompt encodes to zero tokens")
        if any(not 0 <= tid < self._chat.vocab_size for tid in prompt_ids):
            raise AnthropicApiError(400, "invalid_request_error", "prompt token outside runner vocabulary")
        if len(prompt_ids) > self._chat.capacity:
            raise AnthropicApiError(
                400, "invalid_request_error",
                f"prompt length {len(prompt_ids)} exceeds capacity {self._chat.capacity}",
            )

        return {
            "prompt_ids": prompt_ids,
            "max_new_tokens": max_tokens,
            "sampling": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": 0,
            },
            "stop_strings": stop_strings,
            "thinking_mode": thinking_mode,
            "stream": stream,
            "include_usage": True,
        }

    def create_message(self, spec: dict) -> dict:
        try:
            result = self._chat.execute_blocking(spec, req_id_prefix="msg")
        except ApiError as error:
            raise anthropic_error_from_api_error(error) from error

        content_blocks: list[dict] = []
        if result["reasoning_content"]:
            content_blocks.append({"type": "thinking", "thinking": result["reasoning_content"]})
        if result["content"] or (not result["reasoning_content"] and not result["tool_calls"]):
            content_blocks.append({"type": "text", "text": result["content"]})
        for call in result["tool_calls"]:
            try:
                parsed_input = json.loads(call["function"]["arguments"])
            except ValueError:
                parsed_input = {}
            content_blocks.append({
                "type": "tool_use",
                "id": call["id"],
                "name": _full_tool_name(call),
                "input": parsed_input,
            })

        stop_reason, stop_sequence = _map_stop_reason(
            result["finish_reason"], result["matched_stop"],
        )
        return {
            "id": result["id"],
            "type": "message",
            "role": "assistant",
            "model": self._chat.model_name,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": stop_sequence,
            "usage": {
                "input_tokens": result["prompt_tokens"],
                "output_tokens": result["completion_tokens"],
                "cache_read_input_tokens": result["reused_tokens"],
            },
        }

    def stream_message(self, spec: dict, start_sse, write_chunk, monitor=None) -> None:
        try:
            self._chat.execute_stream(
                spec, start_sse, write_chunk,
                _AnthropicStreamAdapter(self._chat.model_name),
                monitor=monitor, req_id_prefix="msg",
            )
        except ApiError as error:
            raise anthropic_error_from_api_error(error) from error
