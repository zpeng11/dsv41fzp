#!/usr/bin/env python3
"""P0081 text/chat codec using tokenizers==0.22.1 and caller-supplied artifacts.

Chat rendering follows the official encoding.py text rules without importing
reference code. Only system/user/assistant text messages are supported.
"""

import argparse
import json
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

SUPPORTED_ROLES = ("system", "user", "assistant")
UNSUPPORTED_MESSAGE_KEYS = (
    ("tools", "unsupported-tools"),
    ("tool_calls", "unsupported-tools"),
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

    if "tools" in data or "tool_calls" in data:
        raise CodecError("unsupported-tools", "top-level tool fields are not supported")
    if "content_blocks" in data or "images" in data or "image" in data:
        raise CodecError(
            "unsupported-multimodal", "top-level multimodal fields are not supported"
        )
    unknown = set(data) - {"messages", "thinking_mode", "reasoning_effort"}
    if unknown:
        raise CodecError(
            "unsupported-field", f"unsupported top-level keys: {sorted(unknown)}"
        )

    messages = data.get("messages")
    if not isinstance(messages, list):
        raise CodecError("invalid-messages", "object input requires a 'messages' list")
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


def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
    """Validate text messages and merge consecutive user turns."""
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
        if role in ("tool", "tool_result"):
            raise CodecError(
                "unsupported-tools", f"{label}.role={role!r} is not supported"
            )
        if role not in SUPPORTED_ROLES:
            raise CodecError(
                "unsupported-role", f"{label}.role={role!r} is not supported"
            )

        allowed = {"role", "content"}
        if role == "assistant":
            allowed.update(("reasoning_content", "wo_eos"))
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
                }
            )
        else:
            normalized.append({"role": role, "content": content})

    merged: list[dict[str, Any]] = []
    for message in normalized:
        if message["role"] == "user" and merged and merged[-1]["role"] == "user":
            merged[-1] = {
                "role": "user",
                "content": merged[-1]["content"] + "\n\n" + message["content"],
            }
        else:
            merged.append(message)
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
    """Render text-only chat messages with the official V4.1 text rules."""
    if thinking_mode not in ("chat", "thinking"):
        raise CodecError(
            "invalid-thinking-mode",
            f"invalid thinking mode {thinking_mode!r}; expected 'chat' or 'thinking'",
        )
    budget = _reasoning_budget(reasoning_effort)
    normalized = _normalize_messages(messages)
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
        elif role == "user":
            parts.append(USER_TOKEN)
            parts.append(message["content"])
        else:
            if thinking and (not drop_thinking or index > last_user):
                parts.append(message["reasoning_content"])
                parts.append(THINKING_END_TOKEN)
            parts.append(message["content"])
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
    except (json.JSONDecodeError, ValueError) as error:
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
        "chat", aliases=["encode-chat"], help="encode text chat messages"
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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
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
