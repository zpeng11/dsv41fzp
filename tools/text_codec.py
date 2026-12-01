#!/usr/bin/env python3
"""P0081/P0086 text and DSML codec with caller-supplied tokenizer artifacts.

Chat rendering and completion parsing follow the official encoding text rules
without importing reference code.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

sys.dont_write_bytecode = True

BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
SYSTEM_TOKEN = "<｜System｜>"
USER_TOKEN = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINKING_START_TOKEN = "<think>"
THINKING_END_TOKEN = "</think>"
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAP = {"low": 50, "high": 75, "max": 100}

DSML_CALLS = "<｜DSML｜ calls>"
DSML_CALLS_END = "</｜DSML｜ calls>"
DSML_INVOKE_END = "</｜DSML｜ invoke>"
DSML_PARAMETER_END = "</｜DSML｜ parameter>"
TOOLS_TEMPLATE = '''## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
'''

SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
UNSUPPORTED_MESSAGE_KEYS = (
    ("content_blocks", "unsupported-multimodal"),
    ("image", "unsupported-multimodal"),
    ("image_url", "unsupported-multimodal"),
    ("task", "unsupported-field"),
    ("response_format", "unsupported-field"),
)


class CodecError(Exception):
    """Input, tokenizer or protocol failure with a stable category."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = str(detail)


def load_tokenizer(path: str | Path):
    """Load the pinned tokenizer artifact without padding or truncating inputs."""
    target = Path(path)
    try:
        import tokenizers
    except ImportError as error:
        raise CodecError(
            "tokenizer-dependency", "tokenizers==0.22.1 is required"
        ) from error
    if tokenizers.__version__ != "0.22.1":
        raise CodecError("tokenizer-dependency", "tokenizers==0.22.1 is required")
    try:
        tokenizer = tokenizers.Tokenizer.from_file(str(target))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    except Exception as error:
        raise CodecError("tokenizer", f"{target}: {error}") from error


def encode_text(tokenizer, text: str, *, add_special_tokens: bool = False) -> list[int]:
    """Encode raw text without implicitly wrapping it in BOS/EOS."""
    if not isinstance(text, str):
        raise CodecError("invalid-text", "text must be a string")
    try:
        return list(tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)
    except Exception as error:
        raise CodecError("tokenizer", f"cannot encode text: {error}") from error


def decode_ids(tokenizer, ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
    """Decode token ids, either keeping or skipping the tokenizer's special tokens."""
    values = list(ids)
    for index, value in enumerate(values):
        if (type(value) is not int or not 0 <= value <= 0xFFFFFFFF
                or tokenizer.id_to_token(value) is None):
            raise CodecError("invalid-id", f"unknown id at position {index}: {value!r}")
    try:
        return tokenizer.decode(values, skip_special_tokens=skip_special_tokens)
    except Exception as error:
        raise CodecError("tokenizer", f"cannot decode ids: {error}") from error


def parse_ids(text: str, *, fmt: str = "auto") -> list[int]:
    """Parse a JSON array or comma-separated token id line."""
    if not isinstance(text, str):
        raise CodecError("invalid-ids", "ids input must be a string")
    stripped = text.strip()
    if fmt == "auto":
        fmt = "json" if stripped.startswith("[") else "csv"

    if fmt == "json":
        try:
            values = json.loads(stripped)
        except (json.JSONDecodeError, ValueError) as error:
            raise CodecError("invalid-ids", f"invalid JSON ids: {error}") from error
        if not isinstance(values, list):
            raise CodecError("invalid-ids", "JSON ids must be an array")
    elif fmt == "csv":
        if not stripped:
            values = []
        else:
            values = []
            for piece in stripped.split(","):
                piece = piece.strip()
                if not piece.isdigit():
                    raise CodecError("invalid-ids", f"invalid CSV token id: {piece!r}")
                values.append(int(piece))
    else:
        raise CodecError("invalid-ids", f"unknown ids format: {fmt!r}")

    for value in values:
        if type(value) is not int or value < 0:
            raise CodecError("invalid-ids", f"invalid token id: {value!r}")
    return values


def format_ids(ids: Iterable[int], *, fmt: str = "json") -> str:
    """Format token ids as a compact JSON array or comma-separated line."""
    values = list(ids)
    for value in values:
        if type(value) is not int or value < 0:
            raise CodecError("invalid-id", f"invalid token id: {value!r}")
    if fmt == "json":
        return json.dumps(values, separators=(",", ":"))
    if fmt == "csv":
        return ",".join(str(value) for value in values)
    raise CodecError("invalid-ids", f"unknown ids format: {fmt!r}")


def messages_from_json(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Unwrap a message list or a case object, rejecting unsupported container fields."""
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict):
        raise CodecError(
            "invalid-messages", "messages JSON must be a list or an object with 'messages'"
        )

    if "tool_calls" in data:
        raise CodecError("unsupported-tools", "tool_calls belongs to assistant messages")
    if "content_blocks" in data or "images" in data or "image" in data:
        raise CodecError(
            "unsupported-multimodal", "top-level multimodal fields are not supported"
        )
    unknown = set(data) - {"messages", "thinking_mode", "reasoning_effort", "tools"}
    if unknown:
        raise CodecError(
            "unsupported-field", f"unsupported top-level keys: {sorted(unknown)}"
        )

    messages = data.get("messages")
    if not isinstance(messages, list):
        raise CodecError("invalid-messages", "object input requires a 'messages' list")
    if "tools" in data:
        if not isinstance(data["tools"], list):
            raise CodecError("invalid-tools", "tools must be a list")
        if data["tools"]:
            messages = list(messages)
            if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                if "tools" in messages[0]:
                    raise CodecError("invalid-tools", "tools specified both at top level and in system")
                messages[0] = dict(messages[0], tools=data["tools"])
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": data["tools"]})
    defaults = {
        key: data[key] for key in ("thinking_mode", "reasoning_effort") if key in data
    }
    return messages, defaults


def _message_text(message: dict[str, Any], key: str, label: str) -> str:
    value = message.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise CodecError("invalid-messages", f"{label}.{key} must be a string")
    if any(marker in value for marker in (IMAGE_PLACEHOLDER, "<image>", "</image>")):
        raise CodecError(
            "unsupported-multimodal", f"{label}.{key} contains the image placeholder"
        )
    return value


def _json_text(value: Any, code: str = "invalid-tools") -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise CodecError(code, f"expected JSON data: {error}") from error


def _attribute(value: Any, label: str, code: str = "invalid-tools") -> str:
    if not isinstance(value, str) or any(c in value for c in '\"<>\r\n'):
        raise CodecError(code, f"{label} must be a DSML attribute string")
    return value


def _tool_name(name: Any, namespace: Any = None, *, code: str = "invalid-tools") -> str:
    name = _attribute(name, "tool name", code)
    if isinstance(namespace, dict):
        namespace = namespace.get("name")
        if namespace is None:
            raise CodecError(code, "namespace requires a name")
    if namespace is not None:
        namespace = _attribute(namespace, "namespace", code)
        if not namespace or "::" in namespace:
            raise CodecError(code, "invalid namespace")
    prefix, separator, bare = name.partition("::")
    if separator:
        if not prefix or namespace not in (None, prefix):
            raise CodecError(code, "conflicting tool namespaces")
        namespace, name = prefix, bare
    if not name or "::" in name:
        raise CodecError(code, "invalid tool name")
    return name if namespace is None else f"{namespace}::{name}"


def _normalize_tools(value: Any, *, calls: bool = False) -> list[dict[str, Any]]:
    """Validate function tools at the caller boundary and prepare DSML fields."""
    if not isinstance(value, list):
        raise CodecError("invalid-tools", "tools/tool_calls must be a list")
    result = []
    for tool in value:
        if (not isinstance(tool, dict) or tool.get("type", "function") != "function"
                or not isinstance(tool.get("function"), dict)):
            raise CodecError("invalid-tools", "expected a function tool object")
        function = dict(tool["function"])
        namespace = tool.get("namespace")
        if namespace is None:
            namespace = function.get("namespace")
        function["name"] = _tool_name(function.get("name"), namespace)
        function.pop("namespace", None)
        if calls:
            if "arguments" not in function:
                raise CodecError("invalid-tools", "tool call requires arguments")
            original = arguments = function["arguments"]
            for _ in range(2):
                if not isinstance(arguments, str):
                    break
                try:
                    arguments = json.loads(arguments)
                except RecursionError as error:
                    raise CodecError("invalid-tools", "tool arguments exceed JSON nesting depth") from error
                except ValueError:
                    break
            if not isinstance(arguments, dict):
                arguments = {"arguments": original}
            for key in arguments:
                _attribute(key, "parameter name")
            call_id = tool.get("id") or function.get("id", "")
            if not isinstance(call_id, str):
                raise CodecError("invalid-tools", "tool call id must be a string")
            function = {"name": function["name"], "arguments": arguments, "id": call_id}
        elif isinstance(namespace, dict) and namespace.get("description"):
            description = namespace["description"]
            if not isinstance(description, str) or not isinstance(function.get("description") or "", str):
                raise CodecError("invalid-tools", "tool descriptions must be strings")
            function["description"] = description + "\n" + (function.get("description") or "")
        _json_text(function)
        result.append(function)
    return result


def _render_tool_calls(calls: list[dict[str, Any]]) -> str:
    """Render validated calls, preserving parameter order and literal string values."""
    if not calls:
        return ""
    invokes = []
    for call in calls:
        parameters = []
        for key, value in call["arguments"].items():
            string = isinstance(value, str)
            text = value if string else _json_text(value)
            parameters.append(
                f'<｜DSML｜ parameter name="{key}" string="{str(string).lower()}">'
                + text + DSML_PARAMETER_END
            )
        invokes.append(
            f'<｜DSML｜ invoke name="{call["name"]}">\n'
            + "\n".join(parameters) + "\n" + DSML_INVOKE_END
        )
    return "\n\n" + DSML_CALLS + "\n" + "\n".join(invokes) + "\n" + DSML_CALLS_END


def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
    """Validate text/tool messages, merge user turns and order tool result slots."""
    if not isinstance(messages, list):
        raise CodecError("invalid-messages", "messages must be a JSON list")

    normalized: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        label = f"messages[{index}]"
        if not isinstance(message, dict):
            raise CodecError("invalid-messages", f"{label} must be an object")

        for key, code in UNSUPPORTED_MESSAGE_KEYS:
            if key in message:
                raise CodecError(code, f"{label}.{key} is not supported")

        role = message.get("role")
        if not isinstance(role, str):
            raise CodecError("invalid-messages", f"{label}.role must be a string")
        if role == "tool_result":
            raise CodecError("unsupported-tools", f"{label}: use role 'tool' for results")
        if ("tools" in message and role != "system") or ("tool_calls" in message and role != "assistant"):
            raise CodecError("unsupported-tools", f"{label}: tools require system, calls require assistant")
        if role not in SUPPORTED_ROLES:
            raise CodecError(
                "unsupported-role", f"{label}.role={role!r} is not supported"
            )

        allowed = {"role", "content"}
        if role == "assistant":
            allowed.update(("reasoning_content", "wo_eos", "tool_calls"))
        elif role == "system":
            allowed.add("tools")
        elif role == "tool":
            allowed.add("tool_call_id")
        unknown = set(message) - allowed
        if unknown:
            raise CodecError("unsupported-field", f"{label}: unsupported keys {sorted(unknown)}")

        content = message.get("content")
        if isinstance(content, (list, dict)):
            raise CodecError(
                "unsupported-multimodal",
                f"{label}.content is structured; only text is supported",
            )
        content = _message_text(message, "content", label)

        if role == "assistant":
            reasoning = _message_text(message, "reasoning_content", label)
            wo_eos = message.get("wo_eos", False)
            if not isinstance(wo_eos, bool):
                raise CodecError("invalid-messages", f"{label}.wo_eos must be a boolean")
            normalized.append(
                {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning or "",
                    "wo_eos": wo_eos,
                    "tool_calls": _normalize_tools(message.get("tool_calls", []), calls=True),
                }
            )
        elif role == "system":
            normalized.append({"role": role, "content": content,
                               "tools": _normalize_tools(message.get("tools", []))})
        elif role == "tool":
            call_id = message.get("tool_call_id", "")
            if not isinstance(call_id, str):
                raise CodecError("invalid-tools", f"{label}.tool_call_id must be a string")
            normalized.append({"role": "user", "blocks": [
                {"content": "<tool_result>" + content + "</tool_result>", "id": call_id}]})
        else:
            normalized.append({"role": role, "blocks": [{"content": content}]})

    merged: list[dict[str, Any]] = []
    for message in normalized:
        if message["role"] == "user" and merged and merged[-1]["role"] == "user":
            merged[-1]["blocks"].extend(message["blocks"])
        else:
            merged.append(message)
    order = {}
    for message in merged:
        if message["role"] == "assistant" and message["tool_calls"]:
            order = {call["id"]: index for index, call in enumerate(message["tool_calls"]) if call["id"]}
        elif message["role"] == "user":
            blocks = message.pop("blocks")
            results = iter(sorted((block for block in blocks if "id" in block),
                                  key=lambda block: order.get(block["id"], 0)))
            message["content"] = "\n\n".join(
                (next(results) if "id" in block else block)["content"] for block in blocks
            )
    return merged


def _last_user_index(messages: list[dict[str, Any]]) -> int:
    """Last user turn, counting mid-conversation system messages as user turns."""
    last = -1
    for index, message in enumerate(messages):
        if message["role"] == "user" or (
            message["role"] == "system" and index > 0
        ):
            last = index
    return last


def _reasoning_budget(effort: Any) -> int:
    if effort is None:
        effort = "high"
    if type(effort) is int and 1 <= effort <= 100:
        return effort
    if isinstance(effort, str) and effort in REASONING_EFFORT_MAP:
        return REASONING_EFFORT_MAP[effort]
    raise CodecError(
        "invalid-reasoning-effort",
        f"invalid reasoning effort {effort!r}; expected an int in [1, 100] "
        f"or one of {sorted(REASONING_EFFORT_MAP)}",
    )


def render_chat(
    messages: Any,
    *,
    thinking_mode: str = "thinking",
    reasoning_effort: Any = "high",
    drop_thinking: bool = True,
    add_generation_prompt: bool = True,
    add_bos: bool = True,
) -> str:
    """Render text and tool chat messages with the official V4.1 text rules."""
    if thinking_mode not in ("chat", "thinking"):
        raise CodecError(
            "invalid-thinking-mode",
            f"invalid thinking mode {thinking_mode!r}; expected 'chat' or 'thinking'",
        )
    budget = _reasoning_budget(reasoning_effort)
    normalized = _normalize_messages(messages)
    if any(message.get("tools") for message in normalized):
        drop_thinking = False
    thinking = thinking_mode == "thinking"
    last_user = _last_user_index(normalized)

    parts: list[str] = [BOS_TOKEN] if add_bos else []
    for index, message in enumerate(normalized):
        role = message["role"]

        if index == 0:
            if thinking or role == "system":
                parts.append(SYSTEM_TOKEN)
            if thinking:
                parts.append(REASONING_EFFORT_TEMPLATE.format(budget=budget))

        if role == "system":
            if index > 0:
                parts.append(SYSTEM_TOKEN)
            parts.append(message["content"])
            if message["tools"]:
                parts.append("\n\n" + TOOLS_TEMPLATE.format(
                    tool_schemas="\n".join(_json_text(tool) for tool in message["tools"])))
        elif role == "user":
            parts.append(USER_TOKEN)
            parts.append(message["content"])
        else:
            if thinking and (not drop_thinking or index > last_user):
                parts.append(message["reasoning_content"])
                parts.append(THINKING_END_TOKEN)
            parts.append(message["content"])
            parts.append(_render_tool_calls(message["tool_calls"]))
            if not message["wo_eos"]:
                parts.append(EOS_TOKEN)

        has_next = index + 1 < len(normalized)
        if has_next and normalized[index + 1]["role"] != "assistant":
            continue
        if role == "user" or (role == "system" and index > 0):
            if add_generation_prompt or has_next:
                parts.append(ASSISTANT_TOKEN)
                if thinking and (not drop_thinking or index >= last_user):
                    parts.append(THINKING_START_TOKEN)
                else:
                    parts.append(THINKING_END_TOKEN)

    return "".join(parts)


def encode_chat(tokenizer, messages: Any, **render_kwargs: Any) -> list[int]:
    """Render chat messages and encode the resulting prompt to token ids."""
    return encode_text(tokenizer, render_chat(messages, **render_kwargs))


def _parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse a complete calls block, retaining non-string JSON parameter spelling."""
    if not text.startswith(DSML_CALLS + "\n") or not text.endswith(DSML_CALLS_END):
        raise CodecError("invalid-completion", "expected a complete DSML calls block")
    index = len(DSML_CALLS) + 1
    end = len(text) - len(DSML_CALLS_END)
    calls = []
    while index < end:
        invoke = re.match(r'<｜DSML｜ invoke name="([^"]*)">\n', text[index:])
        if invoke is None:
            raise CodecError("invalid-completion", "invalid DSML invoke header")
        name = _tool_name(invoke[1], code="invalid-completion")
        index += invoke.end()
        arguments = {}
        if text.startswith("\n" + DSML_INVOKE_END, index):
            index += 1
        while text.startswith("<｜DSML｜ parameter", index):
            parameter = re.match(
                r'<｜DSML｜ parameter name="([^"]*)" string="(true|false)">', text[index:],
            )
            if parameter is None:
                raise CodecError("invalid-completion", "invalid DSML parameter")
            key = _attribute(parameter[1], "parameter name", "invalid-completion")
            if key in arguments:
                raise CodecError("invalid-completion", f"duplicate parameter {key!r}")
            index += parameter.end()
            parameter_end = text.find(DSML_PARAMETER_END, index)
            if parameter_end < 0:
                raise CodecError("invalid-completion", "missing DSML parameter ending")
            value = text[index:parameter_end]
            index = parameter_end + len(DSML_PARAMETER_END)
            if not text.startswith("\n", index):
                raise CodecError("invalid-completion", "expected newline after DSML parameter")
            index += 1
            if parameter[2] == "true":
                value = _json_text(value, "invalid-completion")
            else:
                try:
                    _json_text(json.loads(value), "invalid-completion")
                except (ValueError, RecursionError) as error:
                    raise CodecError("invalid-completion", "non-string parameter must contain JSON within nesting limits") from error
            arguments[key] = value
        if not text.startswith(DSML_INVOKE_END + "\n", index):
            raise CodecError("invalid-completion", "missing DSML invoke ending")
        index += len(DSML_INVOKE_END) + 1
        namespace, separator, bare = name.partition("::")
        call = {"type": "function", "function": {
            "name": bare if separator else name,
            "arguments": "{" + ", ".join(_json_text(key) + ": " + value
                                         for key, value in arguments.items()) + "}",
        }}
        if separator:
            call["namespace"] = namespace
        calls.append(call)
    if index != end:
        raise CodecError("invalid-completion", "unexpected text after tool calls")
    return calls


def parse_completion(text: str, *, thinking_mode: str = "thinking") -> dict[str, Any]:
    """Parse generated assistant text after the prompt prefix into an OpenAI message."""
    if not isinstance(text, str):
        raise CodecError("invalid-completion", "completion must be a string")
    if thinking_mode not in ("chat", "thinking"):
        raise CodecError("invalid-thinking-mode", "expected 'chat' or 'thinking'")
    reasoning = ""
    if thinking_mode == "thinking":
        reasoning, separator, text = text.partition(THINKING_END_TOKEN)
        if not separator:
            raise CodecError("invalid-completion", "missing </think>")
    content, separator, calls_text = text.partition("\n\n" + DSML_CALLS)
    calls = []
    if separator:
        if calls_text.endswith(EOS_TOKEN):
            calls_text = calls_text[:-len(EOS_TOKEN)]
        calls = _parse_tool_calls(DSML_CALLS + calls_text)
    else:
        if not content.endswith(EOS_TOKEN):
            raise CodecError("invalid-completion", "missing EOS token")
        content = content[:-len(EOS_TOKEN)]
    for token in (BOS_TOKEN, EOS_TOKEN, THINKING_START_TOKEN, THINKING_END_TOKEN, "｜DSML｜"):
        if token in content or token in reasoning:
            raise CodecError("invalid-completion", f"unexpected special token {token!r} in content")
    return {"role": "assistant", "content": content, "reasoning_content": reasoning,
            "tool_calls": calls}


def _read_argument(literal: str | None, path: str | None) -> str:
    if literal is not None:
        return literal
    if path is None:
        raise CodecError("input", "missing input")
    if path == "-":
        return sys.stdin.read()
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise CodecError("input", f"{path}: {error}") from error


def _load_messages(path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        data = json.loads(_read_argument(None, path))
    except (ValueError, RecursionError) as error:
        raise CodecError("invalid-messages", f"invalid JSON: {error}") from error
    return messages_from_json(data)


def _effort_argument(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return value
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    encode = subparsers.add_parser(
        "encode", aliases=["encode-text"], help="encode raw text"
    )
    encode.add_argument("--tokenizer", required=True)
    source = encode.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="literal text")
    source.add_argument("--text-file", help="UTF-8 text file, or - for stdin")
    encode.add_argument("--ids-format", choices=("json", "csv"), default="json")

    chat = subparsers.add_parser(
        "chat", aliases=["encode-chat"], help="encode text/tool chat messages"
    )
    chat.add_argument("--tokenizer", required=True)
    chat.add_argument("--messages", required=True, help="JSON list/object, or - for stdin")
    chat.add_argument("--thinking-mode", choices=("chat", "thinking"))
    chat.add_argument(
        "--reasoning-effort",
        help="int in [1,100] or low/high/max; default high or case value",
    )
    chat.add_argument(
        "--drop-thinking", action=argparse.BooleanOptionalAction, default=True
    )
    chat.add_argument(
        "--generation-prompt", action=argparse.BooleanOptionalAction, default=True
    )
    chat.add_argument("--bos", action=argparse.BooleanOptionalAction, default=True)
    chat.add_argument("--ids-format", choices=("json", "csv"), default="json")

    decode = subparsers.add_parser("decode", help="decode token ids to text")
    decode.add_argument("--tokenizer", required=True)
    source = decode.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", help="JSON array or comma-separated ids")
    source.add_argument("--ids-file", help="UTF-8 file, or - for stdin")
    decode.add_argument(
        "--ids-format", choices=("auto", "json", "csv"), default="auto"
    )
    special = decode.add_mutually_exclusive_group()
    special.add_argument(
        "--skip-special-tokens", dest="skip_special_tokens", action="store_true"
    )
    special.add_argument(
        "--keep-special-tokens", dest="skip_special_tokens", action="store_false"
    )
    decode.set_defaults(skip_special_tokens=False)

    parse = subparsers.add_parser("parse", help="parse a complete assistant completion")
    source = parse.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="completion after the assistant/thinking prompt prefix")
    source.add_argument("--text-file", help="UTF-8 completion file, or - for stdin")
    parse.add_argument("--thinking-mode", choices=("chat", "thinking"), default="thinking")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "parse":
            message = parse_completion(_read_argument(args.text, args.text_file),
                                       thinking_mode=args.thinking_mode)
            sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
            return 0
        tokenizer = load_tokenizer(args.tokenizer)

        if args.command in ("encode", "encode-text"):
            text = _read_argument(args.text, args.text_file)
            ids = encode_text(tokenizer, text)
            sys.stdout.write(format_ids(ids, fmt=args.ids_format) + "\n")
        elif args.command in ("chat", "encode-chat"):
            messages, defaults = _load_messages(args.messages)
            thinking_mode = (
                args.thinking_mode
                if args.thinking_mode is not None
                else defaults.get("thinking_mode", "thinking")
            )
            effort = (
                _effort_argument(args.reasoning_effort)
                if args.reasoning_effort is not None
                else defaults.get("reasoning_effort", "high")
            )
            ids = encode_chat(
                tokenizer,
                messages,
                thinking_mode=thinking_mode,
                reasoning_effort=effort,
                drop_thinking=args.drop_thinking,
                add_generation_prompt=args.generation_prompt,
                add_bos=args.bos,
            )
            sys.stdout.write(format_ids(ids, fmt=args.ids_format) + "\n")
        else:
            ids = parse_ids(_read_argument(args.ids, args.ids_file), fmt=args.ids_format)
            sys.stdout.write(
                decode_ids(
                    tokenizer, ids, skip_special_tokens=args.skip_special_tokens
                )
            )
    except CodecError as error:
        print(f"error: {error.code}: {error.detail}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
