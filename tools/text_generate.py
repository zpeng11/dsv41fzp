#!/usr/bin/env python3
"""Text generation CLI bridging text_codec and the one-shot df_model_run CLI."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
if __package__:
    from . import text_codec as codec
else:
    import text_codec as codec


def read_input(literal, path):
    if literal is not None:
        return literal
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def parse_steps(text, prompt, generate, *, allow_early_stop=False):
    """Validate the external runner protocol including prompt and feedback positions."""
    lines = text.splitlines()
    expected = len(prompt) + generate - 1
    if allow_early_stop:
        if not len(prompt) <= len(lines) <= expected:
            raise codec.CodecError("runner-protocol", "unexpected step count")
    elif len(lines) != expected:
        raise codec.CodecError("runner-protocol", "unexpected step count")
    steps = []
    for index, line in enumerate(lines):
        try:
            step = json.loads(line)
        except ValueError as error:
            raise codec.CodecError("runner-protocol", "invalid JSON step") from error
        if (not isinstance(step, dict) or
                any(type(step.get(key)) is not int for key in
                    ("position", "token_id", "greedy_token")) or
                step["position"] != index + 1 or
                not 0 <= step["greedy_token"] < 129280):
            raise codec.CodecError("runner-protocol", "invalid position or token")
        if "sampled_token" in step and (
                type(step["sampled_token"]) is not int or
                not 0 <= step["sampled_token"] < 129280):
            raise codec.CodecError("runner-protocol", "invalid sampled token")
        if index < len(prompt):
            token = prompt[index]
        else:
            prev = steps[-1]
            token = prev.get("sampled_token", prev["greedy_token"])
        if step["token_id"] != token:
            raise codec.CodecError("runner-protocol", "prompt/feedback token mismatch")
        steps.append(step)
    return steps


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "checkpoint", "engram-tables", "tokenizer"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--generate", type=int, required=True,
                        help="number of output tokens, including the last prompt prediction")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file")
    source.add_argument("--messages")
    parser.add_argument("--thinking-mode", choices=("chat", "thinking"))
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--drop-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--generation-prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--metrics")
    parser.add_argument("--logits")
    parser.add_argument("--stop-on-eos", action="store_true")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.generate < 1:
        parser.error("--generate must be at least 1")
    if not 1 <= args.capacity <= 0xFFFFFFFF:
        parser.error("--capacity must be in [1,4294967295]")
    try:
        tokenizer = codec.load_tokenizer(args.tokenizer)
        if args.messages is not None:
            messages, defaults = codec.messages_from_json(
                json.loads(read_input(None, args.messages)))
            effort = args.reasoning_effort
            if effort is not None:
                try:
                    effort = int(effort)
                except ValueError:
                    pass
            options = {
                "thinking_mode": args.thinking_mode or defaults.get("thinking_mode", "thinking"),
                "reasoning_effort": effort if effort is not None else defaults.get("reasoning_effort", "high"),
                "drop_thinking": args.drop_thinking,
                "add_generation_prompt": args.generation_prompt, "add_bos": args.bos,
            }
            prompt = codec.encode_chat(tokenizer, messages, **options)
            source = {"type": "chat", "messages": messages, **options}
        else:
            text = read_input(args.text, args.text_file)
            prompt = codec.encode_text(tokenizer, text)
            source = {"type": "text", "text": text}
        if not prompt:
            raise codec.CodecError("input", "prompt must encode to at least one token")
        if any(not 0 <= token < 129280 for token in prompt):
            raise codec.CodecError("input", "prompt token is outside the model vocabulary")
        if len(prompt) + args.generate - 1 > args.capacity:
            raise codec.CodecError("capacity", "capacity cannot hold prompt and feedback steps")
        command = [args.runner, "--checkpoint", args.checkpoint,
                   "--engram-tables", args.engram_tables,
                   "--tokens", codec.format_ids(prompt, fmt="csv"),
                   "--capacity", str(args.capacity), "--generate", str(args.generate - 1)]
        for name in ("metrics", "logits"):
            value = getattr(args, name)
            if value is not None:
                command.extend(["--" + name, value])
        if args.stop_on_eos:
            eos_id = tokenizer.token_to_id(codec.EOS_TOKEN)
            if eos_id is None:
                raise codec.CodecError("input", "tokenizer does not define EOS token")
            command.extend(["--stop-token-id", str(eos_id)])
        for flag, attr in (("--temperature", "temperature"), ("--top-p", "top_p"),
                           ("--top-k", "top_k"), ("--seed", "seed")):
            value = getattr(args, attr)
            if value is not None:
                command.extend([flag, str(value)])
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise codec.CodecError("runner", f"exit {result.returncode}: {result.stderr.strip()}")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        steps = parse_steps(result.stdout, prompt, args.generate,
                            allow_early_stop=args.stop_on_eos)
        generated = [step.get("sampled_token", step["greedy_token"])
                     for step in steps[len(prompt) - 1:]]
        output = {"input": source, "prompt_token_ids": prompt,
                  "generated_token_ids": generated,
                  "generated_text": codec.decode_ids(tokenizer, generated, skip_special_tokens=True),
                  "steps": steps, "command": command,
                  "generate": args.generate, "capacity": args.capacity}
        print(json.dumps(output, ensure_ascii=False))
    except codec.CodecError as error:
        print(f"error: {error.code}: {error.detail}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
