#!/usr/bin/env python3
"""P0050 layer.2 Compressor-to-compressed-KV checkpoint binding parity.

Run after ``df_compressed_kv_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_compressed_kv.py --exe <executor>
    python3 tests/tools/test_ckpt_compressed_kv.py --exe <a> --exe <b>
    python3 tests/tools/test_ckpt_compressed_kv.py --exe <a> \\
        --asan-exe <a> --asan-preload <libasan.so>

The fixture is an independently written synthetic checkpoint containing the
five layer.2 tensors plus same-shaped decoys.  Payload digests, exact BF16 to
FP32 widening, the actual returned Compressor state chain and every compressed
row/seam are computed here, without importing the tool in this process.

The tool is imported only in a fresh subprocess.  No case skips; validation,
protocol, identity and executor faults are non-zero failures.
"""

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

# The parent may import the reference freely.  The tool must not be imported
# here: its fresh-source gate rejects preloaded numeric dependencies.
from ref import compressor as ref_compressor  # noqa: E402
from ref import compressed_kv as ref_compressed_kv  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_compressed_kv.py"
PROTOCOL = "compressed-kv-ckpt-v1"
LAYER = 2
MODEL_SHAPE = (5120, 512, 128)
SHAPE = (4, 96, 64)
ALT_SHAPE = (4, 128, 96)
STEPS = 5
MULTI_STEPS = 7
MARKER = "P0050_COMPRESSED_KV_CKPT_CASES"

WKV = "layers.2.attn.compressor.wkv.weight"
WGATE = "layers.2.attn.compressor.wgate.weight"
NORM = "layers.2.attn.compressor.norm.weight"
WK = "layers.2.attn.indexer.wk.weight"
KNORM = "layers.2.attn.indexer.k_norm.weight"
TENSOR_ORDER = (WKV, WGATE, NORM, WK, KNORM)
SHORT = {WKV: "wkv", WGATE: "wgate", NORM: "norm", WK: "wk", KNORM: "knorm"}
SHORT_ORDER = ("wkv", "wgate", "norm", "wk", "knorm")
WIDTH = {
    "pending_kv": 4,
    "pending_score": 4,
    "latent": 2,
    "main_packed": 1,
    "main_scales": 1,
    "index_packed": 1,
    "index_scales": 1,
    "index_projected_bf16": 2,
    "index_normalized_bf16": 2,
    "index_rotated_bf16": 2,
    "main_rotated_bf16": 2,
}
ROWS = ("main_packed", "main_scales", "index_packed", "index_scales")
SEAMS = ("index_projected_bf16", "index_normalized_bf16",
         "index_rotated_bf16", "main_rotated_bf16")

DRIVER = r'''
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]
try:
    if action == "preloaded_import":
        import ref.compressor  # noqa: F401
    if action == "preloaded_base":
        import tools.ckpt_compressor  # noqa: F401
    from tools import ckpt_compressed_kv as tool

    checkpoint = request.get("checkpoint")
    reference = request.get("reference")
    shape = tuple(request.get("shape", ()))

    def bindings():
        return tool.load_bindings(checkpoint, reference, shape)

    if action == "import_only":
        result = {"ok": True, "modules": sorted(
            name for name in sys.modules
            if name == "tools.ckpt_compressed_kv" or name.startswith("ref."))}
    elif action == "load_bindings":
        bindings()
        result = {"ok": True}
    elif action == "input_tokens":
        result = {"ok": True, "tokens": [
            list(row) for row in tool.input_tokens(request["steps"], shape)]}
    elif action == "build_request":
        built = tool.build_request(
            bindings(), [tuple(row) for row in request["tokens"]],
            request["steps"], request.get("trace", False),
            test_shape=request.get("test_shape", False))
        if isinstance(built, tuple):
            built = built[0]
        if isinstance(built, bytes):
            built = built.decode()
        result = {"ok": True, "request": str(built)}
    elif action == "parse_response":
        tool.parse_response(
            request["text"], bindings(), request["steps"],
            request.get("trace", False),
            test_shape=request.get("test_shape", False))
        result = {"ok": True}
    elif action == "module_drift":
        tool.base.__spec__ = None
        tool._modules()
        result = {"ok": True}
    elif action == "run":
        if request.get("binding_drift"):
            from dataclasses import replace
            original_load = tool.load_bindings
            def changed_load(*args, **kwargs):
                binding = original_load(*args, **kwargs)
                tensors = dict(binding.tensors)
                tensors[tool.WK] = replace(tensors[tool.WK], offset=tensors[tool.WK].offset + 2)
                return replace(binding, tensors=tensors)
            tool.load_bindings = changed_load
        extra = {}
        if request.get("executor_env"):
            extra["executor_env"] = request["executor_env"]
        report = tool.run(
            checkpoint, request["executables"], reference,
            steps=request["steps"], stage=request["stage"], shape=shape,
            test_shape=request["test_shape"], **extra)
        result = {"ok": True, "report": report}
    else:
        result = {"ok": False, "type": "UnknownAction", "code": "argument",
                  "detail": action}
except BaseException as exc:
    result = {"ok": False, "type": type(exc).__name__,
              "code": getattr(exc, "code", None), "detail": str(exc),
              "report": getattr(exc, "report", None)}
json.dump(result, sys.stdout)
'''.replace("@ROOT@", repr(str(ROOT)))

VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
    0x0000, 0x8000, 0x4000, 0xC000,
)


def _input_tokens(steps, shape):
    dim = shape[0]
    return tuple(
        tuple(
            (int((index + position) % 5 == 0) << 15)
            | ((118 + ((index * 5 + position * 3) % 7)) << 7)
            | ((37 * index + 11 * position + 13) % 128)
            for index in range(dim))
        for position in range(steps))


def _shape_layout(shape):
    dim, head, index = shape
    return {
        WKV: ((head, dim), None),
        WGATE: ((head, dim), None),
        NORM: ((head,), None),
        WK: ((index, head), None),
        KNORM: ((index,), None),
    }


def _config(shape):
    dim, head, index = shape
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head, "n_layers": 4,
        "n_mtp_layers": 0, "n_heads": 2, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": 8, "rope_head_dim": 64, "o_groups": 2, "o_lora_rank": 8,
        "kv_source_layers": [2], "index_source_layers": [2],
        "compress_ratios": [0, 2, 2, 2], "hc_mult": 1,
        "index_n_heads": 2, "index_head_dim": index,
        "engram_layer_ids": [], "engram_num_embeddings": [],
        "engram_max_ngram_size": 1, "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def _decoys(shape):
    dim, head, index = shape
    return (
        ("layers.1.attn.compressor.wkv.weight", (head, dim), 17),
        ("layers.1.attn.compressor.wgate.weight", (head, dim), 23),
        ("layers.3.attn.compressor.norm.weight", (head,), 29),
        ("layers.1.attn.indexer.wk.weight", (index, head), 31),
        ("layers.3.attn.indexer.k_norm.weight", (index,), 37),
        ("layers.2.attn.compressor.wkv.scale", (head, dim), 41),
        ("layers.2.attn.indexer.wk.scale", (index, head), 43),
        ("layers.2.attn.indexer.k_norm.bias", (index,), 47),
        ("layers.20.attn.indexer.wk.weight", (index, head), 53),
    )


TOKENS = _input_tokens(STEPS, SHAPE)


class ToolFailure(Exception):
    """A fresh tool subprocess reported a coded failure."""

    def __init__(self, result):
        self.code = result.get("code")
        self.kind = result.get("type")
        self.detail = result.get("detail", "")
        self.report = result.get("report")
        super().__init__(f"{self.kind}({self.code}): {self.detail}")


def _product(shape):
    return math.prod(shape)


def _payload(shape, seed):
    return b"".join(
        VALID_BF16[(seed + 5 * index + index // 7) % len(VALID_BF16)].to_bytes(2, "little")
        for index in range(_product(shape)))


def _values(payload):
    return tuple(int.from_bytes(payload[index:index + 2], "little")
                 for index in range(0, len(payload), 2))


def _widened(payload):
    return b"".join((value << 16).to_bytes(4, "little") for value in _values(payload))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_role=None,
                     index_mutate=None):
    """Write an independent minimal checkpoint and return (ckpt, ref, truth)."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    layout = _shape_layout(shape)
    entries = {name: {"dtype": "BF16", "shape": dims,
                      "payload": _payload(dims, seed)}
               for name, dims, seed in _decoys(shape)}
    entries.update({
        WKV: {"dtype": "BF16", "shape": layout[WKV][0], "payload": _payload(layout[WKV][0], 101)},
        WGATE: {"dtype": "BF16", "shape": layout[WGATE][0], "payload": _payload(layout[WGATE][0], 211)},
        NORM: {"dtype": "BF16", "shape": layout[NORM][0], "payload": _payload(layout[NORM][0], 307)},
        WK: {"dtype": "BF16", "shape": layout[WK][0], "payload": _payload(layout[WK][0], 401)},
        KNORM: {"dtype": "BF16", "shape": layout[KNORM][0], "payload": _payload(layout[KNORM][0], 503)},
    })
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    ordered = [name for name in entries if name not in TENSOR_ORDER]
    ordered += [name for name in entries if name in TENSOR_ORDER]
    shards = [ordered[index::3] for index in range(3)]
    truth = {}
    for file_index, names in enumerate(shards):
        if not names:
            continue
        path = checkpoint / f"model-{file_index + 1:05d}-of-00003.safetensors"
        header, blocks, begin = {}, [], 0
        for name in names:
            entry = entries[name]
            data = entry["payload"]
            offsets = tuple(entry.get("header_offsets",
                                      (begin, begin + len(data))))
            header[name] = {
                "dtype": entry["dtype"], "shape": list(entry["shape"]),
                "data_offsets": list(offsets)}
            blocks.append(data)
            begin += len(data)
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * ((-len(raw)) % 8)
        path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"".join(blocks))
        data_start = 8 + len(raw)
        begin = 0
        for name in names:
            data = entries[name]["payload"]
            truth[name] = {
                "name": name, "shard": path, "file": file_index,
                "offset": data_start + begin, "length": len(data),
                "dtype": entries[name]["dtype"],
                "shape": tuple(entries[name]["shape"]), "payload": data}
            begin += len(data)

    weight_map = {name: truth[name]["shard"].name for name in entries if name in truth}
    if index_mutate is not None:
        index_mutate(weight_map)
    total = sum(len(entry["payload"]) for entry in entries.values())
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}))

    if truncate_role is not None:
        path = truth[truncate_role]["shard"]
        raw = path.read_bytes()
        header_length = int.from_bytes(raw[:8], "little")
        path.write_bytes(raw[:8 + header_length])
    return checkpoint, reference, truth


def _fields(tokens, context):
    fields = {}
    for token in tokens:
        if token.count("=") != 1:
            raise AssertionError(f"{context}: malformed field {token!r}")
        name, value = token.split("=", 1)
        if not name or not value or name in fields:
            raise AssertionError(f"{context}: duplicate or empty field {name!r}")
        fields[name] = value
    return fields


def _decode(value, name, count, width, context):
    digits = width * 2
    if len(value) != count * digits or re.fullmatch(r"[0-9a-f]+", value) is None:
        raise AssertionError(f"{context}.{name}: malformed hex payload")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def _header_fields(line, steps, trace, shape):
    tokens = line.split(" ")
    if len(tokens) != 9 or tokens[:2] != [PROTOCOL, "request"]:
        raise AssertionError(f"bad response header: {line!r}")
    fields = _fields(tokens[2:], "header")
    if set(fields) != {"layer", "test", "d", "l", "i", "steps", "trace"}:
        raise AssertionError(f"response header fields: {line!r}")
    for name, wanted in (("layer", LAYER), ("d", shape[0]), ("l", shape[1]),
                         ("i", shape[2]), ("steps", steps),
                         ("trace", int(bool(trace)))):
        if int(fields[name]) != wanted:
            raise AssertionError(f"response header {name} mismatch: {line!r}")
    if int(fields["test"]) not in (0, 1):
        raise AssertionError(f"response header test flag: {line!r}")
    return {name: int(value) for name, value in fields.items()}


def parse_executor_response(text, steps, trace, shape, test_shape):
    dim, head, index = shape
    lines = text.splitlines()
    if len(lines) != 6 + steps:
        raise AssertionError(
            f"response line count {len(lines)} != {6 + steps}: {text!r}")
    header = _header_fields(lines[0], steps, trace, shape)
    if header["test"] != int(bool(test_shape)):
        raise AssertionError(f"response test flag {header['test']} != {int(bool(test_shape))}")
    echoes = {}
    keys = []
    pattern = re.compile(
        rf"{re.escape(PROTOCOL)} tensor key=(\S+) name=(\S+) dtype=bf16 "
        rf"file=(\d+) offset=(\d+) length=(\d+)")
    for line in lines[1:6]:
        match = pattern.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad descriptor echo: {line!r}")
        key = match.group(1)
        if key in echoes:
            raise AssertionError(f"duplicate descriptor echo: {key}")
        echoes[key] = {
            "name": match.group(2), "file": int(match.group(3)),
            "offset": int(match.group(4)), "length": int(match.group(5))}
        keys.append(key)
    if tuple(keys) != SHORT_ORDER:
        raise AssertionError(f"descriptor echo order {keys} != {list(SHORT_ORDER)}")

    counts = {
        "pending_kv": head, "pending_score": head, "latent": head,
        "main_packed": head // 2, "main_scales": head // 16,
        "index_packed": index // 2, "index_scales": index // 32,
        "index_projected_bf16": index, "index_normalized_bf16": index,
        "index_rotated_bf16": index, "main_rotated_bf16": head,
    }
    parsed = []
    for position, line in enumerate(lines[6:]):
        match = re.fullmatch(
            rf"{re.escape(PROTOCOL)} step=(\d+) next=(\d+) completed=([01])(.*)",
            line)
        if match is None:
            raise AssertionError(f"bad step line: {line!r}")
        if int(match.group(1)) != position:
            raise AssertionError(f"non-contiguous step index: {line!r}")
        next_position = int(match.group(2))
        completed = int(match.group(3))
        fields = {}
        parts = [part.strip() for part in match.group(4).split(";")]
        for token in parts[0].split():
            name, value = token.split("=", 1)
            if name in fields:
                raise AssertionError(f"duplicate step field: {name}")
            fields[name] = value
        for part in parts[1:]:
            if not part:
                continue
            for token in part.split():
                name, value = token.split("=", 1)
                if name in fields:
                    raise AssertionError(f"duplicate step field: {name}")
                fields[name] = value

        required = {"pending_kv", "pending_score"}
        if completed:
            required |= {"start", "slot", "latent", *ROWS}
            if trace:
                required |= set(SEAMS)
        if set(fields) != required:
            raise AssertionError(
                f"step {position} fields {sorted(fields)} != {sorted(required)}")
        if completed:
            if int(fields["start"]) != position - 1:
                raise AssertionError(f"step {position}: wrong group start")
            if int(fields["slot"]) != position // 2:
                raise AssertionError(f"step {position}: wrong cache slot")
        if next_position != position + 1:
            raise AssertionError(f"step {position}: next {next_position}")
        if completed != int(position % 2 == 1):
            raise AssertionError(f"step {position}: completion phase")
        record = {
            "position": position, "next": next_position,
            "completed": bool(completed), "latent": None,
        }
        for name in required - {"start", "slot"}:
            record[name] = _decode(fields[name], name, counts[name],
                                   WIDTH[name], f"step{position}")
        if completed:
            record["start"] = int(fields["start"])
            record["slot"] = int(fields["slot"])
        parsed.append(record)
    return {"header": header, "echoes": echoes, "steps": parsed}


def _compressor_params(truth):
    return ref_compressor.CompressorParams(
        _values(truth[WKV]["payload"]),
        _values(truth[WGATE]["payload"]),
        _values(truth[NORM]["payload"]))


def _compressed_params(truth):
    return ref_compressed_kv.CompressedKvParams(
        _values(truth[WK]["payload"]),
        _values(truth[KNORM]["payload"]))


def reference_steps(tokens, truth, shape, trace):
    dim, head, index = shape
    compressor_params = _compressor_params(truth)
    params = _compressed_params(truth)
    state = ref_compressor.CompressorState(0, (0,) * head, (0,) * head)
    steps = []
    compressed_calls = 0
    for position, token in enumerate(tokens):
        output = ref_compressor._compressor_step(
            token, position, state, compressor_params,
            dim=dim, head_dim=head, observe=False)
        completed = output.latent_bf16 is not None
        record = {
            "position": position,
            "next": output.state.next_position,
            "completed": completed,
            "pending_kv": tuple(output.state.pending_kv_bits),
            "pending_score": tuple(output.state.pending_score_bits),
            "latent": None if output.latent_bf16 is None else tuple(output.latent_bf16),
        }
        if completed:
            compressed_calls += 1
            traced = ref_compressed_kv._compressed_kv(
                output.latent_bf16, position, params,
                head_dim=head, index_head_dim=index, observe=trace)
            rows = traced.output if trace else traced
            record["start"] = rows.location.group_start_position
            record["slot"] = rows.location.cache_slot
            for name in ROWS:
                record[name] = tuple(getattr(rows, name))
            if trace:
                for name in SEAMS:
                    record[name] = tuple(getattr(traced, name))
        state = output.state  # the actually returned state carries forward
        steps.append(record)
    return steps, compressed_calls


class CompressedKvCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.reference, self.truth = build_checkpoint(
            self.root / "base", shape=SHAPE)

    # ------------------------------------------------------------------ helpers
    def tool_call(self, action, **payload):
        payload["action"] = action
        process = subprocess.run(
            [sys.executable, "-c", DRIVER], input=json.dumps(payload),
            text=True, capture_output=True, timeout=3600,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        if not result.get("ok"):
            raise ToolFailure(result)
        return result

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 steps=STEPS, stage="worktree", shape=SHAPE, test_shape=True,
                 executor_env=None, **kwargs):
        environment = EXECUTOR_ENV if executor_env is None else executor_env
        return self.tool_call(
            "run",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=[str(EXE)] if executables is None else [str(item) for item in executables],
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape, executor_env=environment, **kwargs)["report"]

    def load(self, checkpoint=None, reference=None, shape=SHAPE):
        return self.tool_call(
            "load_bindings",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            shape=list(shape))

    def request_for(self, tokens, trace, shape=SHAPE, test_shape=True,
                    checkpoint=None, reference=None):
        return self.tool_call(
            "build_request",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            shape=list(shape), tokens=[list(token) for token in tokens],
            steps=len(tokens), trace=bool(trace),
            test_shape=test_shape)["request"]

    def assert_failure(self, codes, function, *args, **kwargs):
        with self.assertRaises(ToolFailure) as caught:
            function(*args, **kwargs)
        failure = caught.exception
        self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
        return failure

    def invoke(self, request, executable=None, argv=None):
        executable = str(EXE if executable is None else executable)
        command = [executable] + ([] if argv is None else list(argv))
        env = dict(os.environ)
        env.update(EXECUTOR_ENV.get(str(Path(executable).absolute()), {}))
        return subprocess.run(command, input=request, text=True,
                              capture_output=True, timeout=120, env=env)

    def execute_chain(self, trace, tokens=None, shape=SHAPE, test_shape=True,
                      checkpoint=None, reference=None):
        tokens = TOKENS if tokens is None else tokens
        process = self.invoke(self.request_for(
            tokens, trace, shape, test_shape, checkpoint, reference))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stderr, "")
        return parse_executor_response(process.stdout, len(tokens), trace,
                                       shape, test_shape)

    def assert_chain(self, result, trace, tokens=None, shape=SHAPE,
                     truth=None):
        tokens = TOKENS if tokens is None else tokens
        truth = self.truth if truth is None else truth
        dim, head, index = shape
        expected, compressed_calls = reference_steps(tokens, truth, shape, trace)
        self.assertEqual(compressed_calls, len(tokens) // 2)
        self.assertEqual(len(result["steps"]), len(tokens))
        params = _compressed_params(truth)
        for position, (actual, want) in enumerate(zip(result["steps"], expected)):
            with self.subTest(step=position, trace=trace):
                self.assertEqual(actual["position"], position)
                self.assertEqual(actual["next"], want["next"])
                self.assertEqual(actual["completed"], want["completed"])
                self.assertEqual(actual["pending_kv"], want["pending_kv"])
                self.assertEqual(actual["pending_score"], want["pending_score"])
                self.assertEqual(actual["latent"], want["latent"])
                if want["completed"]:
                    self.assertEqual(actual["start"], want["start"])
                    self.assertEqual(actual["slot"], want["slot"])
                    for name in ROWS:
                        self.assertEqual(actual[name], want[name], name)
                    rebuilt = ref_compressed_kv._compressed_kv(
                        actual["latent"], position, params,
                        head_dim=head, index_head_dim=index, observe=trace)
                    rows = rebuilt.output if trace else rebuilt
                    self.assertEqual(actual["main_packed"],
                                     tuple(rows.main_packed))
                    self.assertEqual(actual["main_scales"],
                                     tuple(rows.main_scales))
                    self.assertEqual(actual["index_packed"],
                                     tuple(rows.index_packed))
                    self.assertEqual(actual["index_scales"],
                                     tuple(rows.index_scales))
                    if trace:
                        for name in SEAMS:
                            self.assertEqual(actual[name], want[name], name)
                            self.assertEqual(actual[name],
                                             tuple(getattr(rebuilt, name)), name)
                else:
                    for name in ROWS + SEAMS:
                        self.assertNotIn(name, actual)

    def fake_forward(self, name, transform="", after=""):
        path = self.root / name
        base = Path(EXE).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "data = sys.stdin.read()\n"
            f"process = subprocess.run([{str(base)!r}], input=data, text=True, "
            f"capture_output=True, env={{**os.environ, "
            f"**{EXECUTOR_ENV.get(str(base), {})!r}}})\n"
            "if process.returncode or process.stderr:\n"
            "    sys.stderr.write(process.stderr)\n"
            "    sys.exit(process.returncode or 1)\n"
            "lines = process.stdout.splitlines()\n"
            + (transform + "\n" if transform else "")
            + "sys.stdout.write('\\n'.join(lines) + '\\n')\n"
            + (after + "\n" if after else "")
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    def assert_rejected(self, process):
        self.assertEqual(process.returncode, 2, process.stderr)
        self.assertEqual(process.stdout, "")
        self.assertTrue(process.stderr.startswith("compressed_kv_ckpt_exec: "),
                        process.stderr)
        self.assertEqual(len(process.stderr.splitlines()), 1, process.stderr)
        for diagnostic in ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                           "LeakSanitizer", "runtime error:"):
            self.assertNotIn(diagnostic, process.stderr)

    def _edit_header(self, request, name, value):
        lines = request.splitlines()
        pattern = re.compile(rf"(?<!\S){re.escape(name)}=\S+")
        changed, count = pattern.subn(f"{name}={value}", lines[0], count=1)
        self.assertEqual(count, 1, f"missing request header field {name}")
        lines[0] = changed
        return "\n".join(lines) + "\n"

    def _edit_descriptor(self, request, key, position, value):
        lines = request.splitlines()
        for index, line in enumerate(lines):
            parts = line.split()
            if len(parts) == 6 and parts[0] == key and parts[1] == "bf16":
                parts[position] = str(value)
                lines[index] = " ".join(parts)
                return "\n".join(lines) + "\n"
        self.fail(f"no descriptor line for {key}")

    # ------------------------------------------------------- binding / fixture
    def test_fixture_binds_exactly_five_layer2_tensors(self):
        report = self.run_tool()
        self.assertTrue(report["pass"])
        records = report["binding"]
        self.assertEqual(set(records), set(SHORT_ORDER))
        for name in TENSOR_ORDER:
            short = SHORT[name]
            entry = self.truth[name]
            record = records[short]
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], str(entry["shard"].absolute()))
            self.assertEqual(record["offset"], entry["offset"], name)
            self.assertEqual(record["length"], entry["length"], name)
            self.assertEqual(record["dtype"], "BF16", name)
            self.assertEqual(tuple(record["shape"]), entry["shape"], name)
            self.assertEqual(record["elements"], len(entry["payload"]) // 2, name)
            self.assertEqual(record["payload"]["sha256"],
                             _sha256(entry["payload"]), name)
            self.assertEqual(record["payload"]["storage"], "BF16", name)
            self.assertEqual(record["widening"]["fp32_sha256"],
                             _sha256(_widened(entry["payload"])), name)
            self.assertTrue(record["widening"]["pass"], name)
            read = record["reads"][0]
            self.assertEqual(read["tensor"], name)
            self.assertEqual(read["offset"], entry["offset"])
            self.assertEqual(read["length"], entry["length"])
            self.assertEqual(read["sha256"], _sha256(entry["payload"]))
            self.assertEqual(entry["offset"] % 2, 0, name)
            header_length = int.from_bytes(entry["shard"].read_bytes()[:8],
                                           "little")
            self.assertEqual(header_length % 8, 0, name)
        dim, head, index = SHAPE
        self.assertEqual(records["wkv"]["length"], head * dim * 2)
        self.assertEqual(records["wgate"]["length"], head * dim * 2)
        self.assertEqual(records["norm"]["length"], head * 2)
        self.assertEqual(records["wk"]["length"], index * head * 2)
        self.assertEqual(records["knorm"]["length"], index * 2)
        selected = {record["name"] for record in records.values()}
        for name, _, _ in _decoys(SHAPE):
            self.assertNotIn(name, selected)

    def test_missing_wrong_dtype_shape_length_and_escapes_fail_closed(self):
        def retype(entries):
            entries[WK]["dtype"] = "F32"
            entries[WK]["payload"] = _widened(entries[WK]["payload"])
            return entries

        def reshape(entries):
            entries[WK]["shape"] = (96, 64)
            return entries

        def norm_2d(entries):
            entries[KNORM]["shape"] = (64, 1)
            return entries

        def short_header(entries):
            entries[WKV]["header_offsets"] = (
                0, len(entries[WKV]["payload"]) - 1)
            return entries

        def beyond(entries):
            length = len(entries[WKV]["payload"])
            entries[WKV]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        cases = (
            ("dtype", dict(mutate=retype)),
            ("shape", dict(mutate=reshape)),
            ("knorm-shape", dict(mutate=norm_2d)),
            ("length", dict(mutate=short_header)),
            ("beyond", dict(mutate=beyond)),
            ("truncated", dict(truncate_role=WKV)),
        )
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = build_checkpoint(
                    self.root / ("bad-" + label), **options)
                codes = {"dtype"} if label == "dtype" else (
                    {"offset_gap"} if label == "beyond" else {
                        "matrix", "shape", "descriptor", "binding", "length",
                        "row_layout", "structure", "size_mismatch", "short_read",
                        "io", "incomplete_buffer"})
                self.assert_failure(codes, self.load, checkpoint, reference)

        def missing_shard(weight_map):
            weight_map[WK] = "missing.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "missing-shard", index_mutate=missing_shard)
        self.assert_failure({"io", "index_path", "descriptor", "structure",
                             "missing", "matrix"},
                            self.load, checkpoint, reference)

        def escape(weight_map):
            weight_map[WK] = "../evil.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "escape", index_mutate=escape)
        self.assert_failure({"io", "index_path", "descriptor", "structure",
                             "identity", "missing", "matrix"},
                            self.load, checkpoint, reference)

    def test_decoys_renames_and_drops_are_not_selected(self):
        def rename(entries):
            entries["layers.5.attn.indexer.wk.weight"] = entries.pop(WK)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "renamed", mutate=rename)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

        def drop_knorm(entries):
            entries.pop(KNORM)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "drop-knorm", mutate=drop_knorm)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

        def wrong_cache_name(entries):
            entries["layers.2.attn.indexer.wk.weight.extra"] = entries.pop(WK)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "wrong-name", mutate=wrong_cache_name)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

    # ---------------------------------------------------------- executor wire
    def test_executor_ordinary_real_state_chain_matches_reference(self):
        result = self.execute_chain(trace=False)
        self.assert_chain(result, trace=False)
        for index, name in enumerate(TENSOR_ORDER):
            echo = result["echoes"][SHORT[name]]
            entry = self.truth[name]
            self.assertEqual(echo["name"], name)
            self.assertEqual(echo["file"], index)
            self.assertEqual(echo["offset"], entry["offset"])
            self.assertEqual(echo["length"], entry["length"])

    def test_executor_trace_seams_and_completed_latent_are_direct(self):
        result = self.execute_chain(trace=True)
        self.assert_chain(result, trace=True)
        for position, step in enumerate(result["steps"]):
            if step["completed"]:
                self.assertEqual(len(step["index_projected_bf16"]), SHAPE[2])
                self.assertEqual(len(step["index_normalized_bf16"]), SHAPE[2])
                self.assertEqual(len(step["index_rotated_bf16"]), SHAPE[2])
                self.assertEqual(len(step["main_rotated_bf16"]), SHAPE[1])
            else:
                self.assertIsNone(step["latent"])

    def test_multiple_groups_and_pending_tail_use_real_state_carry(self):
        tokens = _input_tokens(MULTI_STEPS, SHAPE)
        report = self.run_tool(steps=MULTI_STEPS)
        self.assertTrue(report["pass"])
        self.assertEqual(report["oracle"]["calls"], MULTI_STEPS)
        self.assertEqual(report["oracle"]["compressed_calls"], MULTI_STEPS // 2)
        parsed = self.execute_chain(False, tokens=tokens)
        self.assert_chain(parsed, trace=False, tokens=tokens)
        steps = parsed["steps"]
        self.assertTrue(steps[1]["completed"])
        self.assertTrue(steps[3]["completed"])
        self.assertTrue(steps[5]["completed"])
        self.assertFalse(steps[-1]["completed"])
        self.assertEqual(len(parsed["steps"]), MULTI_STEPS)

    def test_alternate_synthetic_shape_plumbs_all_five_lengths(self):
        checkpoint, reference, truth = build_checkpoint(
            self.root / "alt", shape=ALT_SHAPE)
        report = self.run_tool(checkpoint=checkpoint, reference=reference,
                               shape=ALT_SHAPE)
        self.assertTrue(report["pass"])
        self.assertEqual(report["shape"], {
            "dim": ALT_SHAPE[0], "head_dim": ALT_SHAPE[1],
            "index_head_dim": ALT_SHAPE[2]})
        tokens = _input_tokens(STEPS, ALT_SHAPE)
        parsed = self.execute_chain(
            False, tokens=tokens, shape=ALT_SHAPE,
            checkpoint=checkpoint, reference=reference)
        self.assert_chain(parsed, trace=False, tokens=tokens,
                          shape=ALT_SHAPE, truth=truth)
        self.assertEqual(parsed["steps"][1]["main_scales"], tuple(
            parsed["steps"][1]["main_scales"]))
        self.assertEqual(len(parsed["steps"][1]["main_packed"]),
                         ALT_SHAPE[1] // 2)
        self.assertEqual(len(parsed["steps"][1]["main_scales"]),
                         ALT_SHAPE[1] // 16)
        self.assertEqual(len(parsed["steps"][1]["index_packed"]),
                         ALT_SHAPE[2] // 2)
        self.assertEqual(len(parsed["steps"][1]["index_scales"]),
                         ALT_SHAPE[2] // 32)

    def test_build_request_tokens_and_descriptors_match_independent_truth(self):
        request = self.request_for(TOKENS, trace=False)
        lines = request.splitlines()
        head = lines[0].split()
        self.assertEqual(head[:2], ["head", "op=run"])
        fields = _fields(head[2:], "request head")
        self.assertEqual(set(fields), {"test", "d", "l", "i", "steps",
                                       "trace", "layer"})
        for name, wanted in (("test", "1"), ("d", "4"), ("l", "96"),
                             ("i", "64"), ("steps", "5"), ("trace", "0"),
                             ("layer", "2")):
            self.assertEqual(fields[name], wanted)
        files = {}
        inputs = {}
        descriptors = {}
        for line in lines[1:]:
            parts = line.split()
            if parts[0] == "file":
                files[int(parts[1])] = Path(
                    bytes.fromhex(parts[2]).decode("utf-8")).absolute()
            elif parts[0] in SHORT_ORDER:
                self.assertEqual(len(parts), 6)
                key, name, index = parts[0], parts[2], int(parts[3])
                self.assertEqual(parts[1], "bf16")
                self.assertEqual(name, TENSOR_ORDER[index])
                self.assertEqual(SHORT[name], key)
                entry = self.truth[name]
                self.assertEqual(int(parts[4]), entry["offset"])
                self.assertEqual(int(parts[5]), entry["length"])
                descriptors[key] = entry
            elif parts[0] == "input":
                inputs[int(parts[1])] = tuple(
                    int(value, 16) for value in parts[2:])
        self.assertEqual(set(files), set(range(5)))
        self.assertEqual(set(descriptors), set(SHORT_ORDER))
        for index, name in enumerate(TENSOR_ORDER):
            self.assertEqual(files[index], self.truth[name]["shard"].absolute())
        self.assertEqual(inputs, {position: token for position, token in
                                  enumerate(TOKENS)})
        tokens = self.tool_call("input_tokens", shape=list(SHAPE),
                                steps=STEPS)["tokens"]
        self.assertEqual(tuple(tuple(row) for row in tokens), TOKENS)

    def test_parse_response_requires_five_echoes_and_exact_step_fields(self):
        response = self.invoke(self.request_for(TOKENS, True)).stdout
        self.tool_call(
            "parse_response", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE), text=response,
            steps=STEPS, trace=True, test_shape=True)

        lines = response.splitlines()
        mutations = {}
        echo = next(line for line in lines
                    if line.startswith(f"{PROTOCOL} tensor key=wkv "))
        mutations["echo-offset"] = response.replace(
            echo, re.sub(r"offset=(\d+)",
                         lambda m: f"offset={int(m.group(1)) + 2}", echo, 1), 1)
        mutations["missing-echo"] = "\n".join(
            line for line in lines if line != echo) + "\n"
        mutations["duplicate-echo"] = "\n".join(
            lines[:1] + [lines[1]] + lines[1:]) + "\n"
        step = lines[6]
        mutations["missing-field"] = response.replace(
            step, re.sub(r" ; pending_score=[0-9a-f]+", "", step, 1), 1)
        mutations["extra-field"] = response.replace(
            step, step + " ; extra=00", 1)
        mutations["duplicate-field"] = response.replace(
            step, step + " ; pending_kv=00000000", 1)
        mutations["bad-hex"] = response.replace(step, step.replace(
            "pending_kv=", "pending_kv=G", 1), 1)
        mutations["wrong-next"] = response.replace(
            step, re.sub(r" next=\d+", " next=9", step, 1), 1)
        completed = next(line for line in lines
                         if " completed=1 " in line and " latent=" in line)
        mutations["compressor-trace"] = response.replace(
            completed, completed + " ; trace_kv=00000000", 1)
        mutations["missing-trace-seam"] = response.replace(
            completed,
            re.sub(r" ; index_projected_bf16=[0-9a-f]+", "", completed, 1), 1)
        for label, text in mutations.items():
            with self.subTest(label=label):
                self.assert_failure(
                    {"protocol", "descriptor", "mismatch", "binding"},
                    self.tool_call, "parse_response",
                    checkpoint=str(self.checkpoint),
                    reference=str(self.reference), shape=list(SHAPE),
                    text=text, steps=STEPS, trace=True, test_shape=True)

    def test_executor_rejects_unknown_arguments_and_wide_numbers(self):
        request = self.request_for(TOKENS, trace=True)
        lines = request.splitlines()
        with self.subTest(label="extra-argv"):
            process = self.invoke(request, argv=["--bogus"])
            self.assert_rejected(process)
        variants = {
            "wide-d": self._edit_header(request, "d", 4294967296),
            "wide-l": self._edit_header(request, "l", 4294967296),
            "wide-i": self._edit_header(request, "i", 4294967296),
            "zero-steps": self._edit_header(request, "steps", 0),
            "wide-steps": self._edit_header(request, "steps", 65),
            "full-test": self._edit_header(request, "test", 0),
            "wrong-layer": self._edit_header(request, "layer", 3),
            "bad-trace": self._edit_header(request, "trace", 2),
            "unknown-head": request.replace(lines[0], lines[0] + " extra=1", 1),
            "dtype": self._edit_descriptor(request, "wkv", 1, "f32"),
            "wide-offset": self._edit_descriptor(request, "wkv", 4, 1 << 64),
            "short-length": self._edit_descriptor(request, "wgate", 5, -1),
            "outside-offset": self._edit_descriptor(request, "wgate", 4, 1 << 20),
            "wrong-name": self._edit_descriptor(
                request, "wk", 2, "layers.3.attn.indexer.wk.weight"),
            "wrong-index": self._edit_descriptor(request, "wk", 3, 9),
        }
        missing_input = [line for line in lines
                         if not line.startswith("input 3 ")]
        variants["missing-input"] = "\n".join(missing_input) + "\n"
        noncontiguous = [line.replace("input 2 ", "input 9 ", 1)
                         if line.startswith("input 2 ") else line
                         for line in lines]
        variants["noncontiguous-input"] = "\n".join(noncontiguous) + "\n"
        duplicate = list(lines)
        duplicate.insert(12, lines[11])
        variants["duplicate-input"] = "\n".join(duplicate) + "\n"
        wrapped = self._edit_header(request, "d", 18446744073709551615)
        variants["d-plus2-wrap"] = "\n".join(
            [wrapped.splitlines()[0], lines[-1]]) + "\n"
        for label, text in variants.items():
            with self.subTest(label=label):
                self.assert_rejected(self.invoke(text))

    def test_executor_short_and_outside_intervals_are_not_silently_read(self):
        request = self.request_for(TOKENS, trace=False)
        for label, key, position, value in (
                ("short", "wgate", 5, None),
                ("outside", "wgate", 4, 1 << 20)):
            lines = request.splitlines()
            for index, line in enumerate(lines):
                parts = line.split()
                if len(parts) == 6 and parts[0] == key and parts[1] == "bf16":
                    parts[position] = str(int(parts[position]) - 1 if value is None
                                          else value)
                    lines[index] = " ".join(parts)
                    break
            with self.subTest(label=label):
                self.assert_rejected(self.invoke("\n".join(lines) + "\n"))

    # --------------------------------------------------------- tool run faults
    def test_fake_executor_nonzero_crash_garbage_and_empty_never_skip(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                self.assert_failure({"executor", "protocol", "io", "mismatch"},
                                    self.run_tool, executables=[path])

    def test_fake_executor_malformed_and_mismatching_rows_fail(self):
        transforms = {
            "missing-field": "lines[6] = __import__('re').sub(r' ; pending_score=[0-9a-f]+', '', lines[6], 1)",
            "extra-field": "lines[6] = lines[6] + ' ; extra=00'",
            "duplicate-field": "lines[6] = lines[6] + ' ; pending_kv=00000000'",
            "bad-hex": "lines[6] = lines[6].replace('pending_kv=', 'pending_kv=G', 1)",
            "wrong-next": "lines[6] = __import__('re').sub(r' next=\\d+', ' next=9', lines[6], 1)",
            "wrong-completed": "lines[6] = lines[6].replace('completed=0', 'completed=1', 1)",
            "wrong-start": (
                "for i, line in enumerate(lines):\n"
                "    if ' completed=1 ' in line and ' latent=' in line:\n"
                "        lines[i] = __import__('re').sub(r' start=\\d+', ' start=9', line, 1)\n"
                "        break"),
            "wrong-slot": (
                "for i, line in enumerate(lines):\n"
                "    if ' completed=1 ' in line and ' latent=' in line:\n"
                "        lines[i] = __import__('re').sub(r' slot=\\d+', ' slot=9', line, 1)\n"
                "        break"),
            "wrong-latent": (
                "for i, line in enumerate(lines):\n"
                "    if ' latent=' in line:\n"
                "        lines[i] = __import__('re').sub(r'latent=([0-9a-f])', "
                "lambda m: 'latent=' + ('0' if m.group(1) != '0' else '1'), line, 1)\n"
                "        break"),
            "wrong-packed": (
                "for i, line in enumerate(lines):\n"
                "    if ' main_packed=' in line:\n"
                "        lines[i] = __import__('re').sub(r'main_packed=([0-9a-f]{2})', "
                "lambda m: 'main_packed=' + ('00' if m.group(1) != '00' else '01'), line, 1)\n"
                "        break"),
            "compressor-trace": (
                "for i, line in enumerate(lines):\n"
                "    if ' latent=' in line:\n"
                "        lines[i] = line + ' ; trace_kv=00000000'\n"
                "        break"),
            "missing-trace-seam": (
                "for i, line in enumerate(lines):\n"
                "    if ' ; index_projected_bf16=' in line:\n"
                "        lines[i] = __import__('re').sub("
                "r' ; index_projected_bf16=[0-9a-f]+', '', line, 1)\n"
                "        break"),
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                code = "mismatch" if label in {
                    "wrong-start", "wrong-slot", "wrong-latent", "wrong-packed"} else "protocol"
                failure = self.assert_failure({code}, self.run_tool, executables=[path])
                process = failure.report["processes"][-1]
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")

    def test_successful_stderr_non_utf8_and_identity_drift_are_failures(self):
        path = self.fake_forward(
            "stderr-success",
            after="sys.stderr.write('runtime error: signed integer overflow\\n')")
        failure = self.assert_failure({"executor"}, self.run_tool,
                                      executables=[path])
        process = failure.report["processes"][-1]
        self.assertEqual(process["returncode"], 0)
        self.assertTrue(process["completed"])
        self.assertEqual(process["failure"], "stderr")
        self.assertIn("runtime error:", process["stderr"])
        parsed = parse_executor_response(process["stdout"], STEPS, False,
                                         SHAPE, True)
        self.assert_chain(parsed, trace=False)

        for name, stdout, stderr, status, code, reason in (
                ("bad-exit", bytes.fromhex("ff"), bytes.fromhex("fe"), 7,
                 "executor", "exit"),
                ("bad-stdout", bytes.fromhex("ff"), b"", 0, "protocol",
                 "encoding"),
                ("bad-stderr", b"", bytes.fromhex("fe"), 0, "executor",
                 "stderr")):
            with self.subTest(case=name):
                path = self.root / name
                path.write_text(
                    f"#!{sys.executable}\nimport os\n"
                    f"os.write(1, {stdout!r})\nos.write(2, {stderr!r})\n"
                    f"raise SystemExit({status})\n")
                path.chmod(0o755)
                failure = self.assert_failure({code}, self.run_tool,
                                              executables=[path])
                process = failure.report["processes"][-1]
                self.assertEqual(process["status"], "exited")
                self.assertTrue(process["completed"])
                self.assertEqual(process["returncode"], status)
                self.assertEqual(process["stdout_bytes"], stdout.hex())
                self.assertEqual(process["stderr_bytes"], stderr.hex())
                self.assertEqual(process["failure"], reason)

        drifting = self.fake_forward(
            "drifting",
            after="with open(__file__, 'a') as handle:\n"
                  "    handle.write('\\n# drift\\n')")
        self.assert_failure({"identity"}, self.run_tool,
                            executables=[drifting])

    def test_rejection_assertion_does_not_accept_faults(self):
        for status, stdout, stderr in (
                (0, "", ""), (-11, "", ""),
                (2, "", "compressed_kv_ckpt_exec: AddressSanitizer fault\\n"),
                (2, "", "compressed_kv_ckpt_exec: invalid\\nruntime error: fault\\n"),
                (2, "unexpected", "compressed_kv_ckpt_exec: invalid\\n")):
            with self.subTest(status=status, stderr=stderr):
                with self.assertRaises(AssertionError):
                    self.assert_rejected(subprocess.CompletedProcess(
                        [], status, stdout, stderr))

    # --------------------------------------------------------- report / run
    def test_report_captures_oracle_window_comparisons_and_repeated_exe(self):
        executables = [str(path) for path in EXES]
        if len(executables) == 1:
            executables = executables * 2
        report = self.run_tool(executables=executables)
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], "P0050")
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertTrue(report["test_shape"])
        self.assertEqual(report["steps"], STEPS)
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["shape"], {
            "dim": SHAPE[0], "head_dim": SHAPE[1],
            "index_head_dim": SHAPE[2]})
        self.assertEqual(report["initial_state"], {
            "next_position": 0,
            "pending_kv": ["00000000"] * SHAPE[1],
            "pending_score": ["00000000"] * SHAPE[1]})
        self.assertEqual(len(report["inputs"]), STEPS)
        for position, token in enumerate(TOKENS):
            self.assertEqual(report["inputs"][position]["position"], position)
            self.assertEqual(
                report["inputs"][position]["sha256"],
                _sha256(b"".join(value.to_bytes(2, "little")
                                 for value in token)))

        oracle = report["oracle"]
        self.assertEqual(oracle["calls"], STEPS)
        self.assertEqual(oracle["compressed_calls"], STEPS // 2)
        self.assertEqual(len(oracle["steps"]), STEPS)
        for position, step in enumerate(oracle["steps"]):
            self.assertEqual(step["position"], position)
            self.assertEqual(step["next"], position + 1)
            self.assertEqual(step["completed"], position % 2 == 1)
            self.assertEqual(len(step["pending_kv"]), SHAPE[1])
            self.assertEqual(len(step["pending_score"]), SHAPE[1])
            if step["completed"]:
                self.assertEqual(len(step["latent"]), SHAPE[1])
                self.assertEqual(len(step["main_packed"]), SHAPE[1] // 2)
                self.assertEqual(len(step["main_scales"]), SHAPE[1] // 16)
                self.assertEqual(len(step["index_packed"]), SHAPE[2] // 2)
                self.assertEqual(len(step["index_scales"]), SHAPE[2] // 32)
            else:
                self.assertNotIn("latent", step)

        self.assertGreater(report["comparisons"]["total"], 0)
        self.assertEqual(len(report["executors"]), len(executables))
        for executable in report["executors"]:
            self.assertTrue(executable["pass"])
            self.assertEqual(len(executable["modes"]), 2)
            self.assertEqual({mode["trace"] for mode in executable["modes"]},
                             {0, 1})
            for mode in executable["modes"]:
                self.assertTrue(mode["pass"])
                self.assertGreater(mode["comparisons"], 0)
                process = mode["process"]
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertTrue(process["completed"])

        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertEqual(window["start"]["sources"], window["end"]["sources"])
        self.assertIsInstance(window["start"]["sources"], list)
        self.assertIsInstance(window["start"]["modules"], dict)
        self.assertEqual(window["start"]["modules"]["tools.ckpt_compressor"]["loader"],
                         "source-only")
        self.assertIn("checkpoint", window["start"])
        self.assertEqual(report["oracle"]["calls"], STEPS)

    def test_formal_stage_is_not_faked(self):
        self.assert_failure({"argument", "dirty"}, self.run_tool,
                            stage="formal", test_shape=True)
        self.assert_failure({"argument", "dirty", "shape"}, self.run_tool,
                            stage="formal", test_shape=False)
        self.assert_failure({"argument"}, self.run_tool, stage="bogus")
        report = self.run_tool(stage="worktree", test_shape=True)
        self.assertNotEqual(report["evidence_class"], "formal_clean")
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")

    def test_missing_executor_and_asan_preload_scope_fail_closed(self):
        self.assert_failure({"argument", "io"}, self.run_tool, executables=[])
        self.assert_failure({"io", "argument"}, self.run_tool,
                            executables=[self.root / "missing-executor"])

        marker = self.root / "asan-marker"
        path = self.root / "asan"
        path.write_text(
            f"#!/bin/sh\nprintf '%s' \"$LD_PRELOAD\" > \"{marker}\"\nexit 3\n")
        path.chmod(0o755)
        self.assert_failure(
            {"executor", "protocol", "io"}, self.run_tool,
            executables=[path],
            executor_env={str(path.absolute()): {"LD_PRELOAD": "/tmp/libasan.so"}})
        self.assertEqual(marker.read_text(), "/tmp/libasan.so")
        self.assertNotIn("LD_PRELOAD", os.environ)

    # ------------------------------------------------------------ fresh / CLI
    def test_tool_import_is_fresh_and_rejects_preloaded_reference(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_compressed_kv", result["modules"])
        self.assertIn("ref.compressor", result["modules"])
        failure = self.assert_failure({None}, self.tool_call,
                                      "preloaded_import")
        self.assertIn("loaded before", failure.detail.lower())
        self.assertIn("ref.compressor", failure.detail)
        failure = self.assert_failure({None}, self.tool_call, "preloaded_base")
        self.assertIn("loaded before", failure.detail)
        self.assertIn("tools.ckpt_compressor", failure.detail)
        self.assert_failure({"identity"}, self.tool_call, "module_drift")

    def test_binding_identity_uses_actually_loaded_descriptors(self):
        failure = self.assert_failure({"identity"}, self.run_tool, binding_drift=True)
        self.assertEqual(failure.report["failure"]["stage"], "identity_start")
        self.assertNotIn("oracle", failure.report)
        self.assertEqual(failure.report["processes"], [])

    def test_harness_and_report_target_negative_controls(self):
        script = str(Path(__file__).resolve())
        exe_a = self.root / "exe-a"
        exe_b = self.root / "exe-b"
        for path in (exe_a, exe_b):
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o755)
        preload = self.root / "libasan.so"
        preload.write_text("")

        def run_self(*arguments):
            return subprocess.run([sys.executable, script, *arguments],
                                  capture_output=True, text=True, timeout=120)

        helped = run_self("--help")
        self.assertEqual(helped.returncode, 0, helped.stderr)
        for forbidden in ("--test-shape", "--allow-dirty", "--control"):
            self.assertNotIn(forbidden, helped.stdout)
        for arguments in (
                (),
                ("--bogus",),
                ("--exe", str(exe_a), "--case", "__definitely_absent__"),
                ("--exe", str(exe_a), "--case", "test_fixture",
                 "--case", "__definitely_absent__"),
                ("--exe", str(exe_a), "--asan-exe", str(exe_a)),
                ("--exe", str(exe_a), "--asan-exe", str(exe_b),
                 "--asan-preload", str(preload))):
            with self.subTest(arguments=arguments):
                process = run_self(*arguments)
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertNotIn("skip", process.stderr.lower())

        existing = self.root / "exists.json"
        existing.write_text("keep")
        inside = self.checkpoint / "report.json"
        for target in (existing, inside):
            process = subprocess.run(
                [sys.executable, str(TOOL), str(self.checkpoint),
                 "--exe", str(EXE), "--reference", str(self.reference),
                 "--json", str(target)],
                capture_output=True, text=True, timeout=120)
            with self.subTest(target=target):
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertIn("report target already exists" if target == existing else
                              "report target is inside checkpoint", process.stderr)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse(inside.exists())

    def test_runner_rejects_skips_errors_and_no_match(self):
        class SkipControl(unittest.TestCase):
            def test_control(self):
                self.skipTest("negative control")

        class ErrorControl(unittest.TestCase):
            def test_control(self):
                raise RuntimeError("negative control")

        self.assertEqual(run_suite(unittest.TestSuite(
            [SkipControl("test_control")]), stream=io.StringIO()), 1)
        self.assertEqual(run_suite(unittest.TestSuite(
            [ErrorControl("test_control")]), stream=io.StringIO()), 1)
        self.assertEqual(run_suite(unittest.TestSuite(), stream=io.StringIO()), 0)


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def gather(arguments):
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(CompressedKvCheckpointTests)
    if not arguments.case:
        return suite
    wanted = [text.replace("-", "_") for text in arguments.case]
    selected = unittest.TestSuite()
    matched = [False] * len(wanted)
    for test in iter_tests(suite):
        hits = [index for index, text in enumerate(wanted)
                if text in test.id().replace("-", "_")]
        if hits:
            selected.addTest(test)
            for index in hits:
                matched[index] = True
    if not all(matched):
        return unittest.TestSuite()
    return selected


def run_suite(suite, stream=None):
    result = unittest.TextTestRunner(verbosity=2, stream=stream).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, EXECUTOR_ENV, EXE
    parser = argparse.ArgumentParser(
        description="P0050 layer.2 compressed-KV checkpoint parity")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXES = [path.absolute() for path in arguments.exe]
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None:
        if not ASAN_PRELOAD.is_file():
            parser.error("--asan-preload must name an existing library")
        if not ASAN_EXES <= {path.resolve() for path in EXES}:
            parser.error("every --asan-exe must also be passed as --exe")
    if not EXES:
        parser.error("--exe is required")
    for path in EXES:
        if not path.is_file():
            print(f"missing executor: {path}", file=sys.stderr)
            return 1
    EXECUTOR_ENV = {str(path.absolute()): {"LD_PRELOAD": str(ASAN_PRELOAD)}
                    for path in EXES if path.resolve() in ASAN_EXES}
    EXE = str(EXES[0].absolute())
    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    return run_suite(suite)


if __name__ == "__main__":
    sys.exit(main())
