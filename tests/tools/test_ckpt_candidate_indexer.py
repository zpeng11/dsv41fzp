#!/usr/bin/env python3
"""P0055 layer.20 ratio-1 candidate-indexer checkpoint binding and wire parity.

The synthetic checkpoint is written here from independent config, index, shard
headers and raw payload bytes.  It contains exactly the ten layer.20 tensors
from ``scratch/p0055-checkpoint/protocol.md``; no ``wgate``.  Decoy snapshots
are separate negative fixtures, never mixed into the valid one.

Expectations are one shared composition of the accepted references: the actual
``ratio1_index_k`` row, the actual ``fp8_linear(wq_a)`` + ``rms_norm(q_norm)``
query, and the actual ``candidate_indexer`` over the complete row history.  The
tool's oracle, response parser or expected report is never used to build an
expectation.

Run after ``df_candidate_indexer_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_candidate_indexer.py --exe <executor>
    python3 tests/tools/test_ckpt_candidate_indexer.py \\
        --exe <debug> --exe <release> --exe <asan> \\
        --asan-exe <asan> --asan-preload <libasan.so> --artifacts <newdir>

Every subprocess goes through :func:`process`, which seals stdin, stdout,
stderr and the return code (including timeout bytes) before any assertion.
No case skips; missing material, protocol, identity and executor faults are
non-zero failures.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from ref import candidate_indexer as ref_candidate  # noqa: E402
from ref import fp8_linear as ref_fp8  # noqa: E402
from ref import full_indexer as ref_full  # noqa: E402
from ref import mhc as ref_mhc  # noqa: E402
from ref import ratio1_index_k as ref_ratio1  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_candidate_indexer.py"
EXEC_SOURCE = ROOT / "tests" / "attn" / "candidate_indexer_ckpt_exec.cpp"
PLAN = "P0055"
PROTOCOL = "candidate-indexer-ckpt-v1"
LAYER = 20
PROGRAM = "candidate_indexer_ckpt_exec"
MARKER = "P0055_CANDIDATE_INDEXER_CKPT_CASES"
SUMMARY_MARKER = MARKER + "_SUMMARY"

MODEL_SHAPE = (5120, 512, 128, 1280, 32)
SHAPE = (32, 64, 64, 32, 2)
ALT_SHAPE = (32, 64, 96, 32, 2)
D, L, I, R, H = SHAPE
STEPS = 5
MULTI_STEPS = 9

WKV = "layers.20.attn.compressor.wkv.weight"
NORM = "layers.20.attn.compressor.norm.weight"
WK = "layers.20.attn.indexer.wk.weight"
KNORM = "layers.20.attn.indexer.k_norm.weight"
WQA = "layers.20.attn.wq_a.weight"
WQA_SCALE = "layers.20.attn.wq_a.scale"
QNORM = "layers.20.attn.q_norm.weight"
WQB = "layers.20.attn.indexer.wq_b.weight"
WQB_SCALE = "layers.20.attn.indexer.wq_b.scale"
WPROJ = "layers.20.attn.indexer.weights_proj.weight"

TENSOR_ORDER = (WKV, NORM, WK, KNORM, WQA, WQA_SCALE, QNORM,
                WQB, WQB_SCALE, WPROJ)
SHORT = {WKV: "wkv", NORM: "norm", WK: "wk", KNORM: "knorm",
         WQA: "wqa_weight", WQA_SCALE: "wqa_scale", QNORM: "qnorm",
         WQB: "wqb_weight", WQB_SCALE: "wqb_scale", WPROJ: "wproj"}
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)
STORAGE = {WKV: "BF16", NORM: "BF16", WK: "BF16", KNORM: "BF16",
           WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0", QNORM: "BF16",
           WQB: "F8_E4M3", WQB_SCALE: "F8_E8M0", WPROJ: "BF16"}
WIRE = {"BF16": "bf16", "F8_E4M3": "f8_e4m3", "F8_E8M0": "f8_e8m0"}

VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
    0x0000, 0x8000, 0x4000, 0xC000,
)
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0x48,
             0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xBC, 0xC0, 0xC8)
E8M0_CODES = (125, 126, 127, 128)

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ENVS = {}
ARTIFACTS = None
SERIAL = 0

DRIVER = r'''
import copy
import dataclasses
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, @ROOT@)
request = json.load(sys.stdin)
action = request["action"]


def encode(value):
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    if dataclasses.is_dataclass(value):
        return {field.name: encode(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


from pathlib import Path

TOOL_NAME = "tools.ckpt_candidate_indexer"
TOOL_PATH = Path(@ROOT@) / "tools/ckpt_candidate_indexer.py"


def _code_drift(*_args, **_kwargs):
    raise RuntimeError("reference callable code drift")


class _TestToolLoader(importlib.abc.Loader):
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256(source).hexdigest()

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest() != self.digest:
            raise RuntimeError("tool source changed before test execution")
        module.__file__ = str(TOOL_PATH)
        exec(compile(self.source, str(TOOL_PATH), "exec", dont_inherit=True),
             module.__dict__)


def load_tool():
    """Explicit source-only load: never read a stale __pycache__."""
    if TOOL_NAME in sys.modules:
        raise RuntimeError(f"tool was loaded before this test child: {TOOL_NAME}")
    import tools  # noqa: F401
    source = TOOL_PATH.read_bytes()
    loader = _TestToolLoader(source)
    spec = importlib.machinery.ModuleSpec(
        TOOL_NAME, loader, origin=str(TOOL_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules[TOOL_NAME] = module
    try:
        loader.exec_module(module)
        if hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest() != loader.digest:
            raise RuntimeError("tool source changed during test execution")
    except BaseException:
        sys.modules.pop(TOOL_NAME, None)
        raise
    return module


def profiled(tool, function):
    """Count actual reference entry calls without replacing their identities."""
    targets = {
        tool.ref_ratio1._ratio1_index_k.__code__: "ratio1",
        tool.ref_fp8_linear.fp8_linear.__code__: "fp8",
        tool.ref_mhc.rms_norm.__code__: "rms",
        tool.ref_candidate._candidate_indexer.__code__: "candidate",
        tool.oracle_steps.__code__: "oracle_steps",
    }
    counts = {"ratio1": 0, "fp8": 0, "rms": 0, "candidate": 0,
              "oracle_steps": 0}

    def profiler(frame, event, _argument):
        if event == "call":
            name = targets.get(frame.f_code)
            if name is not None:
                counts[name] += 1

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        value = function()
    except BaseException as error:
        return None, counts, error
    finally:
        sys.setprofile(previous)
    return value, counts, None


try:
    if action == "preloaded_import":
        import ref.candidate_indexer  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_base":
        import tools.ckpt_compressor  # noqa: F401
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    elif action == "preloaded_self":
        sys.modules[TOOL_NAME] = type(sys)(TOOL_NAME)
        tool = load_tool()
        result = {"incorrectly_accepted": True}
    else:
        tool = load_tool()

        shape = tuple(request.get("shape", ()))

        def bindings():
            return tool.load_bindings(
                request["checkpoint"], request.get("reference"), shape)

        def tokens():
            return tool.input_tokens(request["steps"], shape)

        if action == "import_only":
            result = {"modules": sorted(
                name for name in sys.modules
                if name == "tools.ckpt_candidate_indexer"
                or name.startswith("ref."))}
        elif action == "module_identities":
            result = {"modules": tool._modules()}
        elif action == "module_drift":
            identities = tool._modules()
            name = next(iter(tool._MODULE_OBJECTS))
            sys.modules[name].__spec__ = None
            tool._modules()
            result = {"identities": identities}
        elif action == "self_loader_drift":
            tool.__spec__.loader = None
            tool._modules()
            result = {"incorrectly_accepted": True}
        elif action == "source_drift":
            original = tool._SELF_SHA256
            try:
                tool._SELF_SHA256 = "0" * 64
                tool._source_records()
            finally:
                tool._SELF_SHA256 = original
            result = {"incorrectly_accepted": True}
        elif action == "layout":
            result = {"layout": tool.expected_layout(shape)}
        elif action == "input_tokens":
            result = {"tokens": [list(row) for row in tokens()]}
        elif action == "load_bindings":
            binding = bindings()
            result = {"root": str(binding.root),
                      "revision": binding.revision,
                      "shape": list(binding.shape),
                      "tensors": {
                          name: {"name": tensor.name,
                                 "path": tensor.path,
                                 "offset": tensor.offset,
                                 "length": tensor.length,
                                 "dtype": tensor.dtype,
                                 "shape": list(tensor.shape),
                                 "codes": list(tensor.codes),
                                 "payload_sha256": tensor.payload_sha256,
                                 "widened_sha256": tensor.widened_sha256,
                                 "read": tensor.read}
                          for name, tensor in binding.tensors.items()}}
        elif action == "oracle_steps":
            observed, counts, error = profiled(
                tool, lambda: tool.oracle_steps(
                    [tuple(row) for row in request["tokens"]],
                    bindings(), request["steps"], shape))
            if error is not None:
                raise error
            result = {"steps": observed["steps"], "calls": observed["calls"],
                      "profile": counts}
        elif action == "build_request":
            result = {"request": tool.build_request(
                bindings(), [tuple(row) for row in request["tokens"]],
                request["steps"], request["trace"],
                test_shape=request.get("test_shape", False))}
        elif action == "parse_response":
            parsed = tool.parse_response(
                request["text"], bindings(), request["steps"],
                request["trace"], test_shape=request.get("test_shape", False))
            result = {"parsed": parsed}
        elif action == "compare_steps":
            total, fields = tool.compare_steps(
                request["parsed"], request["expected"], request["trace"], shape)
            result = {"total": total, "fields": fields}
        elif action == "run":
            kwargs = {}
            if request.get("executor_env"):
                kwargs["executor_env"] = request["executor_env"]
            if request.get("artifacts"):
                kwargs["artifacts"] = Path(request["artifacts"])
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), steps=request["steps"],
                    stage=request["stage"], shape=shape,
                    test_shape=request.get("test_shape", False), **kwargs))
            if error is not None:
                raise error
            result = {"report": report, "profile": counts}
        elif action == "run_counted":
            if request.get("binding_drift"):
                original_load = tool.load_bindings

                def changed(checkpoint, reference=None, shape=shape):
                    binding = original_load(checkpoint, reference, shape)
                    tensors = dict(binding.tensors)
                    name = next(iter(tensors))
                    tensor = tensors[name]
                    tensors[name] = dataclasses.replace(
                        tensor, offset=tensor.offset + 2)
                    return dataclasses.replace(binding, tensors=tensors)

                tool.load_bindings = changed
            kwargs = {}
            if request.get("executor_env"):
                kwargs["executor_env"] = request["executor_env"]
            if request.get("artifacts"):
                kwargs["artifacts"] = Path(request["artifacts"])
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), steps=request["steps"],
                    stage=request["stage"], shape=shape,
                    test_shape=request.get("test_shape", False), **kwargs))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts}
        elif action == "run_counted_fault":
            injected = {"done": False, "target": None}
            target_name = request["callable"]
            targets = {
                "ratio1": (tool.ref_ratio1, "_ratio1_index_k"),
                "fp8": (tool.ref_fp8_linear, "fp8_linear"),
                "rms": (tool.ref_mhc, "rms_norm"),
                "candidate": (tool.ref_candidate, "_candidate_indexer"),
            }
            module, attribute = targets[target_name]
            original_callable = getattr(module, attribute)

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or phase != request["phase"]:
                    return
                if request["fault"] == "rebind":
                    def replacement(*args, **kwargs):
                        return original_callable(*args, **kwargs)
                    setattr(module, attribute, replacement)
                    injected["target"] = repr(replacement)
                elif request["fault"] == "code":
                    original_callable.__code__ = _code_drift.__code__
                    injected["target"] = "code"
                else:
                    return
                injected["done"] = True
            kwargs = {"progress": progress}
            if request.get("executor_env"):
                kwargs["executor_env"] = request["executor_env"]
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), steps=request["steps"],
                    stage=request["stage"], shape=shape,
                    test_shape=request.get("test_shape", False), **kwargs))
            if error is not None:
                result = {"accepted": False,
                          "error_type": type(error).__name__,
                          "code": getattr(error, "code", None),
                          "detail": str(error),
                          "report": getattr(error, "report", None),
                          "profile": counts,
                          "injected": injected["done"]}
            else:
                result = {"accepted": True, "report": report,
                          "profile": counts,
                          "injected": injected["done"]}
        elif action == "binding_drift":
            original = tool.load_bindings

            def changed(checkpoint, reference=None, shape=shape):
                binding = original(checkpoint, reference, shape)
                tensors = dict(binding.tensors)
                name = next(iter(tensors))
                tensor = tensors[name]
                tensors[name] = dataclasses.replace(
                    tensor, offset=tensor.offset + 2)
                return dataclasses.replace(binding, tensors=tensors)

            tool.load_bindings = changed
            kwargs = {}
            if request.get("executor_env"):
                kwargs["executor_env"] = request["executor_env"]
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), steps=request["steps"],
                    stage=request["stage"], shape=shape,
                    test_shape=request.get("test_shape", False), **kwargs))
            if error is not None:
                raise error
            result = {"report": report, "profile": counts}
        elif action == "run_fault":
            injected = {"done": False}

            def progress(phase, detail=None, **kwargs):
                if injected["done"] or request["phase"] != phase:
                    return
                kind = request["fault"]
                if kind == "payload":
                    path = Path(request["path"])
                    with path.open("r+b") as stream:
                        stream.seek(request["offset"])
                        value = stream.read(1)
                        stream.seek(request["offset"])
                        stream.write(bytes([value[0] ^ 1]))
                elif kind == "source":
                    Path(request["extra_source"]).write_text(
                        "changed source identity\n")
                else:
                    return
                injected["done"] = True

            kwargs = {"progress": progress}
            if request.get("executor_env"):
                kwargs["executor_env"] = request["executor_env"]
            report, counts, error = profiled(
                tool, lambda: tool.run(
                    request["checkpoint"], request["executables"],
                    request.get("reference"), steps=request["steps"],
                    stage=request["stage"], shape=shape,
                    test_shape=request.get("test_shape", False), **kwargs))
            if error is not None:
                raise error
            result = {"report": report, "injected": injected["done"],
                      "profile": counts}
        else:
            raise AssertionError("unknown action " + action)

    if result.get("incorrectly_accepted", False):
        raise AssertionError("negative control was accepted")
    print(json.dumps({"ok": True, "result": encode(result)}))
except BaseException as error:
    print(json.dumps({"ok": False, "error_type": type(error).__name__,
                      "code": getattr(error, "code", None),
                      "detail": str(error),
                      "report": encode(getattr(error, "report", None)),
                      "result": encode(locals().get("result"))}))
    sys.exit(2)
'''.replace("@ROOT@", repr(str(ROOT)))


class ToolFailure(Exception):
    def __init__(self, result):
        self.code = result.get("code")
        self.kind = result.get("error_type")
        self.detail = result.get("detail", "")
        self.report = result.get("report")
        super().__init__(f"{self.kind}({self.code}): {self.detail}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _product(shape):
    return math.prod(shape)


def _values(payload):
    return tuple(int.from_bytes(payload[index:index + 2], "little")
                 for index in range(0, len(payload), 2))


def _widened(payload):
    return b"".join((value << 16).to_bytes(4, "little") for value in _values(payload))


def layout(shape=SHAPE):
    dim, head, index, rank, heads = shape
    return {
        WKV: (STORAGE[WKV], (head, dim)),
        NORM: (STORAGE[NORM], (head,)),
        WK: (STORAGE[WK], (index, head)),
        KNORM: (STORAGE[KNORM], (index,)),
        WQA: (STORAGE[WQA], (rank, dim)),
        WQA_SCALE: (STORAGE[WQA_SCALE], (rank // 32, dim // 32)),
        QNORM: (STORAGE[QNORM], (rank,)),
        WQB: (STORAGE[WQB], (heads * index, rank)),
        WQB_SCALE: (STORAGE[WQB_SCALE],
                    (heads * index // 32, rank // 32)),
        WPROJ: (STORAGE[WPROJ], (heads, dim)),
    }


def _bf16_payload(shape, seed):
    return b"".join(
        VALID_BF16[(seed + 5 * index + index // 7) % len(VALID_BF16)]
        .to_bytes(2, "little") for index in range(_product(shape)))


def _fp8_payload(shape, seed):
    return bytes(FP8_CODES[(seed + 7 * index + index // 11) % len(FP8_CODES)]
                 for index in range(_product(shape)))


def _scale_payload(shape, seed):
    return bytes(E8M0_CODES[(seed + 3 * index) % len(E8M0_CODES)]
                 for index in range(_product(shape)))


def payload_for(dtype, shape, seed):
    if dtype == "BF16":
        return _bf16_payload(shape, seed)
    if dtype == "F8_E4M3":
        return _fp8_payload(shape, seed)
    if dtype == "F8_E8M0":
        return _scale_payload(shape, seed)
    raise AssertionError(f"unknown dtype {dtype}")


def tokens_for(steps, shape=SHAPE):
    """The accepted artificial finite BF16 recipe, generated independently."""
    dim = shape[0]
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 118 + ((index * 5 + position * 3) % 7)
            fraction = (37 * index + 11 * position + 13) % 128
            sign = int((index + position) % 5 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


def _config(shape):
    dim, head, index, rank, heads = shape
    ratios = [0, 0] + [2] * 18 + [1]
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head, "n_layers": 21,
        "n_mtp_layers": 0, "n_heads": 2, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": rank, "rope_head_dim": 64, "o_groups": 2,
        "o_lora_rank": 8, "kv_source_layers": [2, 8, 14, 20],
        "index_source_layers": [2, 8, 14, 20], "compress_ratios": ratios,
        "hc_mult": 1, "index_n_heads": heads, "index_head_dim": index,
        "engram_layer_ids": [], "engram_num_embeddings": [],
        "engram_max_ngram_size": 1, "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_role=None,
                     index_mutate=None, extras=(), alias_offsets=False,
                     sparse=False):
    """Write exactly the ten selected tensors plus caller-supplied decoys.

    ``sparse`` keeps the correct headers, lengths and file extents but leaves
    payload bytes as unwritten holes; it is only for identity/dirty gate tests
    that must stop before the first payload read.
    """
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    def make_payload(dtype, dims, seed):
        if sparse:
            width = 2 if dtype == "BF16" else 1
            return b"\0" * (_product(dims) * width)
        return payload_for(dtype, dims, seed)

    tensors = layout(shape)
    entries = {}
    for name, dtype, dims, seed in extras:
        entries[name] = {"dtype": dtype, "shape": dims,
                         "payload": make_payload(dtype, dims, seed)}
    entries.update({
        name: {"dtype": STORAGE[name], "shape": tensors[name][1],
               "payload": make_payload(STORAGE[name], tensors[name][1],
                                      101 + 53 * index)}
        for index, name in enumerate(TENSOR_ORDER)})
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    ordered = [name for name in entries if name not in TENSOR_ORDER]
    ordered += [name for name in entries if name in TENSOR_ORDER]
    shards = [[], [], []]
    even = [name for name in ordered if len(entries[name]["payload"]) % 2 == 0]
    odd = [name for name in ordered if len(entries[name]["payload"]) % 2 == 1]
    for index, name in enumerate(even):
        shards[index % 3].append(name)
    for index, name in enumerate(odd):
        shards[index % 3].append(name)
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
            if alias_offsets and name in (WKV, WQB):
                offsets = (0, len(data))
            header[name] = {"dtype": entry["dtype"],
                            "shape": list(entry["shape"]),
                            "data_offsets": list(offsets)}
            blocks.append(data)
            begin += len(data)
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * ((-len(raw)) % 8)
        prefix = len(raw).to_bytes(8, "little") + raw
        if sparse:
            with path.open("wb") as output:
                output.write(prefix)
                output.truncate(8 + len(raw) + sum(
                    len(entries[name]["payload"]) for name in names))
        else:
            path.write_bytes(prefix + b"".join(blocks))
        data_start = 8 + len(raw)
        begin = 0
        for name in names:
            data = entries[name]["payload"]
            truth[name] = {"name": name, "shard": path, "file": file_index,
                           "offset": data_start + begin, "length": len(data),
                           "dtype": entries[name]["dtype"],
                           "shape": tuple(entries[name]["shape"]),
                           "payload": data}
            begin += len(data)

    weight_map = {name: truth[name]["shard"].name
                  for name in entries if name in truth}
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


def raw_offsets(checkpoint, name):
    index = json.loads(
        (Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(shard.absolute()), 8 + header_length + begin, end - begin)


def _row_params(truth):
    return ref_ratio1.Ratio1IndexKParams(
        _values(truth[WKV]["payload"]),
        _values(truth[NORM]["payload"]),
        _values(truth[WK]["payload"]),
        _values(truth[KNORM]["payload"]))


def _candidate_params(truth, shape):
    _, _, index, rank, heads = shape
    return ref_full.FullIndexerParams(
        FP8Matrix(heads * index, rank,
                  tuple(truth[WQB]["payload"]),
                  tuple(truth[WQB_SCALE]["payload"])),
        _values(truth[WPROJ]["payload"]))


def _row(token, position, params, shape):
    dim, head, index, _, _ = shape
    if tuple(shape) == MODEL_SHAPE:
        return ref_ratio1.trace_ratio1_index_k(token, position, params)
    return ref_ratio1._ratio1_index_k(
        token, position, params, dim=dim, head_dim=head,
        index_head_dim=index, observe=True)


def _candidate(token, qr, position, history, params, shape):
    dim, _, index, rank, heads = shape
    if tuple(shape) == MODEL_SHAPE:
        return ref_candidate.trace_candidate_indexer(
            token, qr, position, history, params)
    return ref_candidate._candidate_indexer(
        token, qr, position, history, params, dim=dim, q_rank=rank,
        heads=heads, index_head_dim=index, observe=True)


def reference_composition(tokens, truth, shape=SHAPE):
    """One actual row -> qr -> candidate chain shared by every mode and exe."""
    dim, _, index, rank, _ = shape
    row_params = _row_params(truth)
    candidate_params = _candidate_params(truth, shape)
    wq_a = FP8Matrix(rank, dim, tuple(truth[WQA]["payload"]),
                     tuple(truth[WQA_SCALE]["payload"]))
    qnorm = _values(truth[QNORM]["payload"])
    history_packed, history_scales = [], []
    records = []
    for position, token in enumerate(tokens):
        row_trace = _row(token, position, row_params, shape)
        row = row_trace.output
        if row.position != position:
            raise AssertionError("reference row position differs")
        projected = ref_fp8.fp8_linear(token, wq_a)
        qr = ref_mhc.rms_norm(projected, qnorm)
        history_packed.extend(row.packed)
        history_scales.extend(row.scales)
        history = ref_full.FullIndexerHistory(
            tuple(history_packed), tuple(history_scales))
        candidate_trace = _candidate(
            token, qr, position, history, candidate_params, shape)
        output = candidate_trace.output
        visible = position + 1
        record = {
            "position": position, "row_position": position,
            "visible_rows": visible,
            "block_count": (visible + 7) // 8,
            "index_packed": tuple(row.packed),
            "index_scales": tuple(row.scales),
            "qr_bf16": tuple(qr),
            "history_packed": tuple(history_packed),
            "history_scales": tuple(history_scales),
            "selected": tuple(output.selected),
            "blocks": tuple(output.pool.blocks),
        }
        for name, attribute in (
                ("row_projected_bf16", "projected_bf16"),
                ("row_latent_bf16", "latent_bf16"),
                ("row_index_projected_bf16", "index_projected_bf16"),
                ("row_index_normalized_bf16", "index_normalized_bf16"),
                ("row_index_rotated_bf16", "index_rotated_bf16")):
            record[name] = tuple(getattr(row_trace, attribute))
        for name in ("q_projected_bf16", "q_rotated_bf16", "q_packed",
                     "q_scales", "weights_projected_bf16",
                     "weights_scaled_bf16", "score_bf16",
                     "block_score_bf16"):
            record[name] = tuple(getattr(candidate_trace, name))
        records.append(record)
    return records


FIELD_WIDTH = {
    "index_packed": 1, "index_scales": 1, "qr_bf16": 2,
    "history_packed": 1, "history_scales": 1, "selected": 4, "blocks": 4,
    "row_projected_bf16": 2, "row_latent_bf16": 2,
    "row_index_projected_bf16": 2, "row_index_normalized_bf16": 2,
    "row_index_rotated_bf16": 2, "q_projected_bf16": 2,
    "q_rotated_bf16": 2, "q_packed": 1, "q_scales": 1,
    "weights_projected_bf16": 2, "weights_scaled_bf16": 2,
    "score_bf16": 2, "block_score_bf16": 2,
}
FORMAL_FIELDS = ("index_packed", "index_scales", "qr_bf16", "history_packed",
                 "history_scales", "selected", "blocks")
TRACE_FIELDS = ("row_projected_bf16", "row_latent_bf16",
                "row_index_projected_bf16", "row_index_normalized_bf16",
                "row_index_rotated_bf16", "q_projected_bf16",
                "q_rotated_bf16", "q_packed", "q_scales",
                "weights_projected_bf16", "weights_scaled_bf16",
                "score_bf16", "block_score_bf16")
_HEAD = re.compile(
    rf"{re.escape(PROTOCOL)} response op=run layer=(\d+) test=([01]) "
    rf"d=(\d+) l=(\d+) i=(\d+) r=(\d+) h=(\d+) steps=(\d+) trace=([01])")
_ECHO = re.compile(
    rf"{re.escape(PROTOCOL)} tensor key=(\S+) name=(\S+) "
    rf"dtype=(bf16|f8_e4m3|f8_e8m0) file=(\d+) offset=(\d+) length=(\d+)")
_STEP = re.compile(
    rf"{re.escape(PROTOCOL)} step=(\d+) row_position=(\d+) "
    rf"visible_rows=(\d+) block_count=(\d+)(.*)")
_HEX = re.compile(r"[0-9a-f]*")


def _pairs(tokens, context):
    fields = {}
    for token in tokens:
        if (not token or token != token.strip() or " " in token
                or "\t" in token or token.count("=") != 1):
            raise AssertionError(f"{context}: malformed field {token!r}")
        name, value = token.split("=", 1)
        if not name or name in fields:
            raise AssertionError(f"{context}: duplicate or empty field {name!r}")
        fields[name] = value
    return fields


def _canonical(value, name):
    if value != "0" and value.startswith("0"):
        raise AssertionError(f"{name}: non-canonical decimal {value!r}")
    return int(value)


def _decode(value, name, count, context):
    digits = FIELD_WIDTH[name] * 2
    if len(value) != count * digits or _HEX.fullmatch(value) is None:
        raise AssertionError(
            f"{context}.{name}: expected {count} {digits}-digit hex values")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def _field_count(name, shape, visible):
    dim, head, index, rank, heads = shape
    blocks = (visible + 7) // 8
    return {
        "index_packed": index // 2, "index_scales": index // 32,
        "qr_bf16": rank, "history_packed": visible * (index // 2),
        "history_scales": visible * (index // 32),
        "selected": min(512, visible), "blocks": min(2048, blocks),
        "row_projected_bf16": head, "row_latent_bf16": head,
        "row_index_projected_bf16": index,
        "row_index_normalized_bf16": index,
        "row_index_rotated_bf16": index,
        "q_projected_bf16": heads * index,
        "q_rotated_bf16": heads * index,
        "q_packed": heads * index // 2,
        "q_scales": heads * index // 32,
        "weights_projected_bf16": heads,
        "weights_scaled_bf16": heads,
        "score_bf16": visible, "block_score_bf16": blocks,
    }[name]


def parse_response(text, steps, trace, shape, test_shape):
    dim, head, index, rank, heads = shape
    if (not text.endswith("\n") or text.endswith("\n\n")
            or "\r" in text):
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != 11 + steps:
        raise AssertionError(
            f"response line count {len(lines)} != {11 + steps}")
    header = _HEAD.fullmatch(lines[0])
    if header is None:
        raise AssertionError(f"bad response header: {lines[0]!r}")
    got = tuple(_canonical(value, "header")
                for value in header.groups())
    wanted = (LAYER, int(bool(test_shape)), dim, head, index, rank, heads,
              steps, int(bool(trace)))
    if got != wanted:
        raise AssertionError(f"response header mismatch: {lines[0]!r}")

    echoes = {}
    for line in lines[1:11]:
        match = _ECHO.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad tensor echo: {line!r}")
        key, name, dtype, file, offset, length = match.groups()
        if key in echoes:
            raise AssertionError(f"duplicate tensor echo: {key}")
        echoes[key] = {"name": name, "dtype": dtype,
                       "file": _canonical(file, "file"),
                       "offset": _canonical(offset, "offset"),
                       "length": _canonical(length, "length")}
    if tuple(echoes) != SHORT_ORDER:
        raise AssertionError(f"tensor echo order {tuple(echoes)}")

    records = []
    for position, line in enumerate(lines[11:]):
        match = _STEP.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad step line: {line!r}")
        step, row_position, visible, blocks, rest = match.groups()
        step = _canonical(step, "step")
        row_position = _canonical(row_position, "row_position")
        visible = _canonical(visible, "visible_rows")
        blocks = _canonical(blocks, "block_count")
        if (step, row_position, visible,
                blocks) != (position, position, position + 1,
                            (position + 1 + 7) // 8):
            raise AssertionError(f"step {position}: progression mismatch")
        if not rest.startswith(" ; ") or rest.endswith(" "):
            raise AssertionError(f"step {position}: bad segment separator")
        names = list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])
        parts = rest.split(" ; ")
        if parts[0] or any(not part for part in parts[1:]):
            raise AssertionError(f"step {position}: empty segment")
        fields = _pairs(parts[1:], f"step{position}")
        if tuple(fields) != tuple(names):
            raise AssertionError(
                f"step {position}: fields {tuple(fields)} != {tuple(names)}")
        record = {"position": position, "row_position": row_position,
                  "visible_rows": visible, "block_count": blocks}
        for name in names:
            record[name] = _decode(
                fields[name], name, _field_count(name, shape, visible),
                f"step{position}")
        records.append(record)
    return {"header": {"test": got[1], "trace": got[8]},
            "echoes": echoes, "steps": records}


def process(argv, *, payload=None, timeout=600, cwd="/tmp", env=None):
    """Run one child and seal its raw stdin/stdout/stderr/return code."""
    global SERIAL
    SERIAL += 1
    started = time.time_ns()
    if isinstance(payload, (bytes, bytearray, str)):
        raw = payload if isinstance(payload, bytes) else str(payload).encode()
    else:
        raw = None if payload is None else json.dumps(payload).encode()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("LD_PRELOAD", None)
    environment.pop("ASAN_OPTIONS", None)
    environment.pop("UBSAN_OPTIONS", None)
    if env:
        environment.update(env)
    timed_out = False
    launch_error = None
    available = {"stdout_bytes": 0, "stderr_bytes": 0}
    try:
        completed = subprocess.run(
            [str(item) for item in argv], input=raw, capture_output=True,
            cwd=cwd, env=environment, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        timed_out = True
        stdout = error.stdout or b""
        stderr = error.stderr or b""
        available = {"stdout_bytes": len(stdout),
                     "stderr_bytes": len(stderr)}
        completed = subprocess.CompletedProcess(argv, -1, stdout, stderr)
    except OSError as error:
        launch_error = f"{type(error).__name__}: {error}"
        completed = subprocess.CompletedProcess(
            argv, None, b"", launch_error.encode("utf-8", "replace"))
    stdin = b"" if raw is None else raw
    if ARTIFACTS is not None:
        prefix = ARTIFACTS / f"{SERIAL:04d}"
        prefix.with_suffix(".stdout").write_bytes(completed.stdout)
        prefix.with_suffix(".stderr").write_bytes(completed.stderr)
        if raw is not None:
            prefix.with_suffix(".request").write_bytes(raw)
        prefix.with_suffix(".json").write_text(json.dumps({
            "argv": [str(item) for item in argv], "cwd": str(cwd),
            "start_ns": started, "end_ns": time.time_ns(),
            "returncode": completed.returncode, "timed_out": timed_out,
            "error": launch_error, "available_bytes": available,
            "stdin_bytes": len(stdin),
            "stdin_sha256": _sha(stdin),
            "stdout_sha256": _sha(completed.stdout),
            "stderr_sha256": _sha(completed.stderr),
            "environment": {name: environment.get(name) for name in
                            ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS")}},
            indent=2) + "\n")
    return {"argv": [str(item) for item in argv],
            "returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr,
            "stdin": stdin, "error": launch_error,
            "timed_out": timed_out, "available_bytes": available,
            "stdin_sha256": _sha(stdin),
            "stdout_sha256": _sha(completed.stdout),
            "stderr_sha256": _sha(completed.stderr)}


def probe(action, timeout=3600, **request):
    return process([sys.executable, "-c", DRIVER],
                   payload={"action": action, **request}, timeout=timeout)


def tool_call(action, timeout=3600, **payload):
    completed = probe(action, timeout=timeout, **payload)
    if completed["timed_out"]:
        raise AssertionError(f"tool action {action} timed out")
    if completed["returncode"] != 0:
        try:
            result = json.loads(completed["stdout"])
        except (TypeError, ValueError):
            raise AssertionError(
                f"tool action {action} exited {completed['returncode']}: "
                f"{completed['stderr']!r}") from None
        raise ToolFailure(result)
    try:
        result = json.loads(completed["stdout"])
    except (TypeError, ValueError):
        raise AssertionError(
            f"tool action {action}: non-JSON stdout {completed['stdout']!r}")
    if not result.get("ok"):
        raise ToolFailure(result)
    return result["result"]


def _file_info(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": _sha(path.read_bytes()),
            "bytes": path.stat().st_size}


def summarize(result, artifacts, executables):
    failures = {test.id() for test, _ in result.failures}
    errors = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errors or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failures or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    passed = sum(1 for item in tests if item["status"] == "pass")
    success = (not result.failures and not result.errors and not result.skipped
               and all(item["status"] == "pass" for item in tests))
    sources = {
        "test": _file_info(SCRIPT),
        "tool": _file_info(TOOL),
        "executor_source": _file_info(EXEC_SOURCE),
        "reference": [_file_info(path) for path in (
            ROOT / "ref" / "ratio1_index_k.py",
            ROOT / "ref" / "candidate_indexer.py",
            ROOT / "ref" / "full_indexer.py",
            ROOT / "ref" / "fp8_linear.py",
            ROOT / "ref" / "mhc.py")],
    }
    return {
        "marker": SUMMARY_MARKER,
        "cases": len(tests),
        "passed": passed,
        "success": bool(success),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "tests": tests,
        "executables": [_file_info(path) for path in executables],
        "artifacts": None if artifacts is None else {
            "path": str(artifacts), "files": sorted(
                item.name for item in artifacts.iterdir() if item.is_file())
            if artifacts.is_dir() else []},
        "sources": sources,
    }


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self._started = {}
        self.subtest_status = {}

    def addSubTest(self, test, subtest, err):
        if err is not None:
            status = ("fail" if isinstance(err[1], test.failureException)
                      else "error")
            if self.subtest_status.get(test.id()) != "error":
                self.subtest_status[test.id()] = status
        super().addSubTest(test, subtest, err)

    def startTest(self, test):
        self._started[test.id()] = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        self.records.append(
            (test.id(), time.perf_counter() - self._started.pop(test.id())))
        super().stopTest(test)


class CandidateIndexerCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="p0055-ckpt-candidate-")
        cls.root = Path(cls.temp.name)
        cls.checkpoint, cls.reference, cls.truth = build_checkpoint(
            cls.root / "valid")
        cls.tokens = tokens_for(STEPS, SHAPE)
        cls.expected = reference_composition(cls.tokens, cls.truth, SHAPE)
        cls.report = None
        cls.profile = None
        cls.report_error = None

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def tool_call(self, action, **payload):
        return tool_call(action, **payload)

    def run_tool(self, checkpoint=None, reference=None, executables=None,
                 steps=STEPS, stage="worktree", shape=SHAPE, test_shape=True,
                 executor_env=None, artifacts=None):
        return self.tool_call(
            "run", checkpoint=str(self.checkpoint if checkpoint is None
                                  else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=([str(EXES[0])] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape,
            executor_env=(ENVS if executor_env is None else executor_env),
            artifacts=(None if artifacts is None else str(artifacts)))["report"]

    def shared_report(self):
        cls = type(self)
        if cls.report_error is not None:
            raise AssertionError(cls.report_error)
        if cls.report is None:
            artifacts = cls.root / "tool-artifacts"
            try:
                result = self.tool_call(
                    "run", checkpoint=str(cls.checkpoint),
                    reference=str(cls.reference), executables=[str(item)
                                                               for item in EXES],
                    steps=STEPS, stage="worktree", shape=list(SHAPE),
                    test_shape=True, executor_env=ENVS,
                    artifacts=str(artifacts))
                cls.profile = result["profile"]
                cls.report = result["report"]
            except BaseException as error:
                cls.report_error = repr(error)
                raise
        return cls.report

    def failure(self, codes, function, *args, **kwargs):
        with self.assertRaises(ToolFailure) as caught:
            function(*args, **kwargs)
        failure = caught.exception
        if codes is not None:
            self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
        return failure

    def invoke(self, request, executable=None, argv=None):
        executable = Path(EXES[0] if executable is None else executable)
        environment = dict(ENVS.get(str(executable.absolute()), {}))
        return process([executable] + ([] if argv is None else list(argv)),
                       payload=request, timeout=600, env=environment)

    def assert_chain(self, parsed, expected, trace):
        self.assertEqual(len(parsed["steps"]), len(expected))
        names = list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])
        for actual, want in zip(parsed["steps"], expected):
            for name in ("position", "row_position", "visible_rows",
                         "block_count"):
                self.assertEqual(actual[name], want[name], name)
            for name in names:
                self.assertEqual(actual[name], want[name], name)

    def assert_rejected(self, completed):
        self.assertEqual(completed["returncode"], 2, completed["stderr"])
        self.assertEqual(completed["stdout"], b"")
        text = completed["stderr"].decode("utf-8", errors="replace")
        self.assertTrue(text.startswith(PROGRAM + ": "), text)
        self.assertEqual(len(text.splitlines()), 1, text)
        for diagnostic in ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                           "LeakSanitizer", "runtime error:"):
            self.assertNotIn(diagnostic, text)

    def fake_forward(self, name, transform="", after="", terminator="\n"):
        path = self.root / name
        base = Path(EXES[0]).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "data = sys.stdin.read()\n"
            f"process = subprocess.run([{str(base)!r}], input=data, text=True, "
            f"capture_output=True, env={{**os.environ, "
            f"**{ENVS.get(str(base), {})!r}}})\n"
            "if process.returncode or process.stderr:\n"
            "    sys.stderr.write(process.stderr)\n"
            "    sys.exit(process.returncode or 1)\n"
            "lines = process.stdout.splitlines()\n"
            + (transform + "\n" if transform else "")
            + f"sys.stdout.write('\\n'.join(lines) + {terminator!r})\n"
            + (after + "\n" if after else "")
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    # ------------------------------------------------------------- binding
    def test_exact_ten_layer20_tensors_no_wgate_and_raw_offsets(self):
        result = self.tool_call(
            "load_bindings", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE))
        tensors = result["tensors"]
        self.assertEqual(set(tensors), set(TENSOR_ORDER))
        self.assertEqual(len(tensors), 10)
        self.assertNotIn("wgate", " ".join(tensors))
        for name in TENSOR_ORDER:
            record = tensors[name]
            path, offset, length = raw_offsets(self.checkpoint, name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], path)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], STORAGE[name], name)
            self.assertEqual(tuple(record["shape"]), self.truth[name]["shape"])
            self.assertEqual(len(record["codes"]),
                             _product(self.truth[name]["shape"]))
            self.assertEqual(record["payload_sha256"],
                             _sha(self.truth[name]["payload"]))
            self.assertEqual(record["read"]["sha256"],
                             _sha(self.truth[name]["payload"]))
            if STORAGE[name] == "BF16":
                self.assertEqual(record["widened_sha256"],
                                 _sha(_widened(self.truth[name]["payload"])))
            else:
                self.assertIsNone(record["widened_sha256"])
        self.assertEqual(self.truth[WKV]["length"], L * D * 2)
        self.assertEqual(self.truth[WQA]["length"], R * D)
        self.assertEqual(self.truth[WQA_SCALE]["length"], 1)
        self.assertEqual(self.truth[WQB]["length"], H * I * R)
        self.assertEqual(self.truth[WQB_SCALE]["length"], H * I // 32)

    def test_layout_matches_independent_bytes_for_both_private_shapes(self):
        for shape in (SHAPE, ALT_SHAPE):
            independent = layout(shape)
            declared = self.tool_call(
                "layout", shape=list(shape))["layout"]
            self.assertEqual(set(declared), set(TENSOR_ORDER))
            for name in TENSOR_ORDER:
                storage, dims = independent[name]
                nbytes = _product(dims) * (2 if storage == "BF16" else 1)
                self.assertEqual(tuple(declared[name][1]), dims, name)
                self.assertEqual(declared[name][2], storage, name)
                self.assertEqual(declared[name][3], nbytes, name)
                self.assertEqual(
                    _product(dims) * (2 if storage == "BF16" else 1), nbytes)
        model = self.tool_call("layout", shape=list(MODEL_SHAPE))["layout"]
        self.assertEqual(tuple(model[WKV][1]), (512, 5120))
        self.assertEqual(model[WKV][3], 512 * 5120 * 2)
        self.assertEqual(tuple(model[WQB][1]), (4096, 1280))
        self.assertEqual(model[WQB][3], 4096 * 1280)
        self.assertEqual(tuple(model[WQB_SCALE][1]), (128, 40))

    def test_wrong_layer_dtype_shape_length_short_read_alias_and_escape(self):
        def rename(entries):
            entries["layers.5.attn.indexer.wq_b.weight"] = entries.pop(WQB)
            return entries

        def drop(entries):
            entries.pop(QNORM)
            return entries

        def wrong_suffix(entries):
            entries[f"{WKV}.extra"] = entries.pop(WKV)
            return entries

        def retype(entries):
            entries[WKV]["dtype"] = "F32"
            entries[WKV]["payload"] = bytes(len(entries[WKV]["payload"]) * 2)
            return entries

        def reshape(entries):
            entries[WQB]["shape"] = (R, H * I)
            return entries

        def scale_shape(entries):
            entries[WQA_SCALE]["shape"] = (2, 1)
            return entries

        def short_header(entries):
            entries[WKV]["header_offsets"] = (
                0, len(entries[WKV]["payload"]) - 1)
            return entries

        def beyond(entries):
            length = len(entries[WKV]["payload"])
            entries[WKV]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        cases = (("layer", dict(mutate=rename)),
                 ("drop", dict(mutate=drop)),
                 ("suffix", dict(mutate=wrong_suffix)),
                 ("dtype", dict(mutate=retype)),
                 ("shape", dict(mutate=reshape)),
                 ("scale-shape", dict(mutate=scale_shape)),
                 ("length", dict(mutate=short_header)),
                 ("beyond", dict(mutate=beyond)),
                 ("alias", dict(alias_offsets=True)),
                 ("truncated", dict(truncate_role=WKV)))
        codes = {"dtype", "matrix", "shape", "descriptor", "binding",
                 "length", "row_layout", "structure", "size_mismatch",
                 "short_read", "io", "incomplete_buffer", "offset",
                 "offset_gap", "overlap", "alias", "missing", "unexpected",
                 "index_json", "index_unknown_shard", "index_extra_tensor"}
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.failure(codes, self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference), shape=list(SHAPE))

        def missing_shard(weight_map):
            weight_map[WQB] = "missing.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "missing-shard", index_mutate=missing_shard)
        self.failure(codes, self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(SHAPE))

        def escape(weight_map):
            weight_map[WKV] = "../evil.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "escape", index_mutate=escape)
        self.failure({"index_path"}, self.tool_call, "load_bindings",
                     checkpoint=str(checkpoint), reference=str(reference),
                     shape=list(SHAPE))

    def test_decoys_and_same_payload_suffixes_are_ignored_by_name(self):
        cases = (
            ("layer2", (("layers.2.attn.indexer.wq_b.weight", "F8_E4M3",
                         (H * I, R), 7),)),
            ("wgate", (("layers.20.attn.compressor.wgate.weight", "BF16",
                        (L, D), 11),)),
            ("scale-suffix", (("layers.20.attn.wq_a.scale.extra", "F8_E8M0",
                               (R // 32, D // 32), 366),)),
        )
        for label, extras in cases:
            with self.subTest(label=label):
                checkpoint, reference, truth = build_checkpoint(
                    self.root / ("decoy-" + label), extras=extras)
                result = self.tool_call(
                    "load_bindings", checkpoint=str(checkpoint),
                    reference=str(reference), shape=list(SHAPE))
                self.assertEqual(set(result["tensors"]), set(TENSOR_ORDER))
                self.assertEqual(len(result["tensors"]), 10)
                for name in TENSOR_ORDER:
                    record = result["tensors"][name]
                    self.assertEqual(record["offset"], truth[name]["offset"])
                    self.assertEqual(record["payload_sha256"],
                                     _sha(truth[name]["payload"]))
                for name, _, _, _ in extras:
                    self.assertNotIn(name, result["tensors"])
                self.assertNotIn("wgate", " ".join(result["tensors"]))
                if label == "scale-suffix":
                    extra = extras[0][0]
                    self.assertNotEqual(extra, WQA_SCALE)
                    self.assertEqual(
                        _sha(payload_for("F8_E8M0", (R // 32, D // 32), 366)),
                        result["tensors"][WQA_SCALE]["payload_sha256"])
        # Replacing the selected target with a wrong name or suffix is a real
        # missing binding, unlike an unrelated same-shape or same-payload tensor.
        def rename(entries):
            entries["layers.5.attn.indexer.wq_b.weight"] = entries.pop(WQB)
            return entries

        def wrong_suffix(entries):
            entries[f"{WKV}.extra"] = entries.pop(WKV)
            return entries

        for label, mutate in (("wrong-name", rename),
                              ("wrong-suffix", wrong_suffix)):
            with self.subTest(label=label):
                checkpoint, reference, _ = build_checkpoint(
                    self.root / ("target-" + label), mutate=mutate)
                self.failure({"missing", "matrix", "binding"},
                             self.tool_call, "load_bindings",
                             checkpoint=str(checkpoint),
                             reference=str(reference), shape=list(SHAPE))

    # --------------------------------------------------- shared real chain
    def test_main_success_all_executors_ordinary_and_trace_share_one_oracle(self):
        report = self.shared_report()
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], PLAN)
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertTrue(report["test_shape"])
        self.assertEqual(report["steps"], STEPS)
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        self.assertEqual(report["environment_contract"], "ENV-A")
        self.assertEqual(report["layer"], LAYER)
        self.assertEqual(report["comparisons"]["total"] > 0, True)
        self.assertEqual(len(report["executors"]), len(EXES))
        for record in report["executors"]:
            self.assertTrue(record["pass"])
            self.assertEqual(len(record["modes"]), 2)
            self.assertEqual({mode["trace"] for mode in record["modes"]}, {0, 1})
            for mode in record["modes"]:
                self.assertTrue(mode["pass"])
                self.assertGreater(mode["comparisons"], 0)
                completed = mode["process"]
                self.assertEqual(completed["returncode"], 0)
                self.assertEqual(completed["stderr"], "")
                self.assertTrue(completed["completed"])
                self.assertEqual(completed["status"], "exited")
                self.assertEqual(bytes.fromhex(completed["stdout_bytes"]),
                                 completed["stdout"].encode())
                self.assertEqual(bytes.fromhex(completed["stderr_bytes"]), b"")
        self.assertEqual(len(report["processes"]), len(EXES) * 2)
        self.assertEqual(len(report["binding"]), 10)
        self.assertEqual(set(report["binding"]), set(SHORT_ORDER))
        self.assertEqual(len(report["inputs"]), STEPS)
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertIn("boundaries", window)
        oracle = report["oracle"]
        self.assertEqual(oracle["steps"], STEPS)
        self.assertEqual(len(oracle["records"]), STEPS)
        self.assertEqual(oracle["chain_calls"],
                         {"ratio1_trace": STEPS, "fp8_linear": STEPS,
                          "rms_norm": STEPS, "candidate_trace": STEPS})
        self.assertIn("one fresh", oracle["reuse"])
        artifacts = Path(report["artifacts"]["directory"])
        self.assertTrue(artifacts.is_dir())
        self.assertGreater(len(report["artifacts"]["files"]), 0)
        request_text = "".join(
            path.read_text(errors="replace")
            for path in artifacts.glob("exec*-trace*.request.txt"))
        self.assertNotIn("wgate", request_text)

    def test_report_inputs_are_independent_row_channel_recipe(self):
        report = self.shared_report()
        for position, token in enumerate(self.tokens):
            record = report["inputs"][position]
            self.assertEqual(record["position"], position)
            self.assertEqual(record["elements"], D)
            self.assertEqual(tuple(int(code, 16) for code in record["codes"]),
                             token)
            self.assertEqual(record["sha256"], _sha(b"".join(
                code.to_bytes(2, "little") for code in token)))
        rows = {tuple(int(code, 16) for code in record["codes"])
                for record in report["inputs"]}
        self.assertEqual(len(rows), STEPS)
        for row in rows:
            self.assertGreater(len(set(row)), 1)
            self.assertTrue(all((code & 0x7F80) != 0x7F80 for code in row))

    def test_direct_executor_ordinary_and_trace_match_shared_composition(self):
        report = self.shared_report()
        for record in report["executors"]:
            for mode in record["modes"]:
                trace = mode["trace"]
                with self.subTest(trace=trace, executable=record["path"]):
                    parsed = parse_response(
                        mode["process"]["stdout"], STEPS, trace, SHAPE, True)
                    self.assert_chain(parsed, self.expected, trace)
                    for index, name in enumerate(TENSOR_ORDER):
                        echo = parsed["echoes"][SHORT[name]]
                        self.assertEqual(echo["name"], name)
                        self.assertEqual(echo["file"], index)
                        self.assertEqual(echo["offset"],
                                         self.truth[name]["offset"])
                        self.assertEqual(echo["length"],
                                         self.truth[name]["length"])
                        self.assertEqual(echo["dtype"], WIRE[STORAGE[name]])
                    self.assertEqual(
                        parsed["steps"][-1]["visible_rows"], STEPS)
                    self.assertEqual(
                        parsed["steps"][-1]["block_count"], 1)
                    self.assertEqual(
                        parsed["steps"][-1]["selected"],
                        self.expected[-1]["selected"])
                    self.assertEqual(
                        parsed["steps"][-1]["blocks"],
                        self.expected[-1]["blocks"])

    def test_nine_steps_cross_block_and_share_one_composition(self):
        tokens = tokens_for(MULTI_STEPS, SHAPE)
        expected = reference_composition(tokens, self.truth, SHAPE)
        self.assertEqual(expected[-1]["visible_rows"], 9)
        self.assertEqual(expected[-1]["block_count"], 2)
        self.assertEqual(expected[-1]["blocks"], (0, 1))
        report = self.run_tool(
            executables=EXES, steps=MULTI_STEPS,
            artifacts=self.root / "multi-artifacts")
        self.assertTrue(report["pass"])
        self.assertEqual(report["oracle"]["steps"], MULTI_STEPS)
        self.assertEqual(len(report["oracle"]["records"]), MULTI_STEPS)
        self.assertEqual(report["oracle"]["chain_calls"]["ratio1_trace"],
                         MULTI_STEPS)
        mode = report["executors"][0]["modes"][0]
        self.assertEqual(mode["trace"], 0)
        parsed = parse_response(
            mode["process"]["stdout"], MULTI_STEPS, 0, SHAPE, True)
        self.assert_chain(parsed, expected, False)

    def test_alternate_private_shape_96_carries_all_lengths(self):
        checkpoint, reference, truth = build_checkpoint(
            self.root / "alt", shape=ALT_SHAPE)
        tokens = tokens_for(STEPS, ALT_SHAPE)
        expected = reference_composition(tokens, truth, ALT_SHAPE)
        report = self.run_tool(checkpoint=checkpoint, reference=reference,
                               shape=ALT_SHAPE)
        self.assertTrue(report["pass"])
        mode = report["executors"][0]["modes"][0]
        self.assertEqual(mode["trace"], 0)
        parsed = parse_response(
            mode["process"]["stdout"], STEPS, 0, ALT_SHAPE, True)
        self.assert_chain(parsed, expected, False)
        alt_i = ALT_SHAPE[2]
        self.assertEqual(len(parsed["steps"][0]["index_packed"]), alt_i // 2)
        self.assertEqual(len(parsed["steps"][0]["index_scales"]), alt_i // 32)
        self.assertEqual(len(parsed["steps"][-1]["history_packed"]),
                         STEPS * alt_i // 2)

    def test_oracle_steps_profile_counts_and_records_are_shared(self):
        report = self.shared_report()
        self.assertEqual(self.profile,
                         {"ratio1": STEPS, "fp8": 2 * STEPS,
                          "rms": 3 * STEPS, "candidate": STEPS,
                          "oracle_steps": 1})
        self.assertEqual(report["oracle"]["chain_calls"],
                         {"ratio1_trace": STEPS, "fp8_linear": STEPS,
                          "rms_norm": STEPS, "candidate_trace": STEPS})
        records = report["oracle"]["records"]
        self.assertEqual(len(records), STEPS)
        for position, (actual, want) in enumerate(
                zip(records, self.expected)):
            self.assertEqual(actual["position"], position)
            for name in ("row_position", "visible_rows", "block_count"):
                self.assertEqual(actual[name], want[name])
            for name in FORMAL_FIELDS + TRACE_FIELDS:
                digits = FIELD_WIDTH[name] * 2
                expected = [f"{value:0{digits}x}" for value in want[name]]
                self.assertEqual(actual[name], expected, name)

    def test_binding_and_source_identity_drift_are_detected_before_oracle(self):
        failure = self.failure({"identity", "descriptor", "binding"},
                               self.tool_call, "binding_drift",
                               checkpoint=str(self.checkpoint),
                               reference=str(self.reference),
                               executables=[str(EXES[0])], steps=STEPS,
                               stage="worktree", shape=list(SHAPE),
                               test_shape=True, executor_env=ENVS)
        self.assertIsNotNone(failure.report)
        self.assertNotIn("oracle", failure.report)
        self.assertEqual(failure.report.get("processes", []), [])
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=STEPS, stage="worktree", shape=list(SHAPE),
            test_shape=True, binding_drift=True, executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "identity")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle_steps"], 0)
        self.assertNotIn("oracle", counted["report"])

        self.failure({"identity"}, self.tool_call, "source_drift")
        self.failure({"identity"}, self.tool_call, "module_drift")

    def test_reference_callable_rebind_and_code_drift_before_oracle(self):
        for callable_name in ("ratio1", "fp8", "rms", "candidate"):
            for fault in ("rebind", "code"):
                with self.subTest(callable=callable_name, fault=fault):
                    counted = self.tool_call(
                        "run_counted_fault",
                        checkpoint=str(self.checkpoint),
                        reference=str(self.reference),
                        executables=[str(EXES[0])], steps=STEPS,
                        stage="worktree", shape=list(SHAPE), test_shape=True,
                        phase="binding", fault=fault,
                        callable=callable_name, executor_env=ENVS)
                    self.assertTrue(counted["injected"])
                    self.assertFalse(counted["accepted"])
                    self.assertEqual(counted["profile"]["oracle_steps"], 0)
                    self.assertNotIn("oracle", counted["report"])
                    self.assertEqual(counted["code"], "identity")

    def test_formal_test_shape_and_dirty_gates_are_distinct(self):
        # Argument gate: synthetic shape can never be formal evidence.
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=STEPS, stage="formal", shape=list(SHAPE), test_shape=True,
            executor_env=ENVS)
        self.assertFalse(counted["accepted"])
        self.assertEqual(counted["code"], "argument")
        self.assertIsNotNone(counted["report"])
        self.assertEqual(counted["profile"]["oracle_steps"], 0)

        # Dirty gate: real run() on a sparse MODEL_SHAPE header.  The run stops
        # at the identity dirty check before any weight payload is read.  The
        # repository is normally already dirty; when it is clean, a fixed
        # untracked probe is created and unconditionally removed afterwards.
        checkpoint, reference, _ = build_checkpoint(
            self.root / "formal-header", shape=MODEL_SHAPE, sparse=True)
        probe = ROOT / "tests/tools/_p0055_dirty_probe.py"
        created = False
        try:
            status = subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(status.returncode, 0, status.stderr)
            if not status.stdout.strip():
                try:
                    with probe.open("x") as stream:
                        stream.write("P0055 temporary dirty probe\n")
                    created = True
                except FileExistsError:
                    self.fail(f"dirty probe already exists: {probe}")
            counted = self.tool_call(
                "run_counted", checkpoint=str(checkpoint),
                reference=str(reference), executables=[str(EXES[0])],
                steps=STEPS, stage="formal", shape=list(MODEL_SHAPE),
                test_shape=False, executor_env=ENVS)
            self.assertFalse(counted["accepted"])
            self.assertEqual(counted["code"], "dirty")
            self.assertEqual(counted["profile"]["oracle_steps"], 0)
            self.assertEqual(counted["report"]["failure"]["code"], "dirty")
            self.assertEqual(counted["report"]["failure"]["stage"],
                             "identity_initial")
        finally:
            if created and probe.exists():
                probe.unlink()

        report = self.shared_report()
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")

    def test_payload_and_executor_drift_are_rejected_with_raw_process(self):
        checkpoint, reference, truth = build_checkpoint(
            self.root / "payload-drift")
        shard = truth[WKV]["shard"]
        failure = self.failure(
            {"identity", "executor"}, self.tool_call, "run_fault",
            checkpoint=str(checkpoint), reference=str(reference),
            executables=[str(EXES[0])], steps=STEPS, stage="worktree",
            shape=list(SHAPE), test_shape=True, phase="oracle_done",
            fault="payload", path=str(shard),
            offset=truth[WKV]["offset"], executor_env=ENVS)
        self.assertTrue(failure.report)
        self.assertFalse(failure.report.get("pass", True))
        drifting = self.fake_forward(
            "drifting",
            after="with open(__file__, 'a') as handle:\n"
                  "    handle.write('\\n# drift\\n')")
        failure = self.failure({"identity"}, self.run_tool,
                               executables=[drifting])
        self.assertTrue(failure.report["processes"])
        self.assertEqual(failure.report["processes"][-1]["returncode"], 0)

    # ----------------------------------------------------------- protocol
    def test_protocol_rejects_ordered_ids_pool_and_formal_row_failures(self):
        transforms = {
            "selected-order": (
                "for i, line in enumerate(lines):\n"
                "    if ' selected=' in line:\n"
                "        key = ' selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start)\n"
                "        value = line[start:end]\n"
                "        if len(value) >= 16 and value[:8] != value[8:16]:\n"
                "            lines[i] = line[:start] + value[8:16] + value[:8] "
                "+ value[16:] + line[end:]\n"
                "            break"),
            "selected-length": (
                "for i, line in enumerate(lines):\n"
                "    if ' selected=' in line:\n"
                "        key = ' selected='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.index(' ;', start)\n"
                "        lines[i] = line[:start] + line[start:end][:-8] "
                "+ line[end:]\n"
                "        break"),
            "blocks-duplicate": (
                "for i, line in enumerate(lines):\n"
                "    if ' blocks=' in line:\n"
                "        key = ' blocks='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.find(' ;', start)\n"
                "        if end < 0:\n"
                "            end = len(line)\n"
                "        value = line[start:end]\n"
                "        if len(value) >= 16:\n"
                "            lines[i] = line[:start] + value[:8] + value[:8] "
                "+ line[end:]\n"
                "            break"),
            "blocks-length": (
                "for i, line in enumerate(lines):\n"
                "    if ' blocks=' in line:\n"
                "        key = ' blocks='\n"
                "        start = line.index(key) + len(key)\n"
                "        end = line.find(' ;', start)\n"
                "        if end < 0:\n"
                "            end = len(line)\n"
                "        value = line[start:end]\n"
                "        if len(value) >= 16:\n"
                "            lines[i] = line[:start] + value[:-8] + line[end:]\n"
                "            break"),
            "row-position": (
                "for i, line in enumerate(lines):\n"
                "    if ' row_position=' in line:\n"
                "        lines[i] = line.replace(' row_position=', "
                "' row_position=9', 1)\n"
                "        break"),
            "visible-rows": (
                "for i, line in enumerate(lines):\n"
                "    if ' visible_rows=' in line:\n"
                "        lines[i] = line.replace(' visible_rows=', "
                "' visible_rows=9', 1)\n"
                "        break"),
            "block-count": (
                "for i, line in enumerate(lines):\n"
                "    if ' block_count=' in line:\n"
                "        lines[i] = line.replace(' block_count=', "
                "' block_count=9', 1)\n"
                "        break"),
            "formal-missing": (
                "for i, line in enumerate(lines):\n"
                "    if ' history_scales=' in line:\n"
                "        import re\n"
                "        lines[i] = re.sub(r' ; history_scales=[0-9a-f]*', '', "
                "line, 1)\n"
                "        break"),
            "field-duplicate": (
                "for i, line in enumerate(lines):\n"
                "    if ' selected=' in line:\n"
                "        lines[i] = line + ' ; selected=00000000'\n"
                "        break"),
            "bad-hex": (
                "for i, line in enumerate(lines):\n"
                "    if ' qr_bf16=' in line:\n"
                "        key = ' qr_bf16='\n"
                "        start = line.index(key) + len(key)\n"
                "        lines[i] = line[:start] + 'G' + line[start + 1:]\n"
                "        break"),
            "header-order": (
                "import re\n"
                "m = re.match(r'(\\S+ \\S+ op=run layer=\\d+) test=(\\S+) "
                "d=(\\S+) l=(\\S+) (.*)', lines[0])\n"
                "lines[0] = (m.group(1) + ' test=' + m.group(2) + "
                "' l=' + m.group(4) + ' d=' + m.group(3) + ' ' + "
                "m.group(5))"),
            "tensor-order": "lines[1], lines[2] = lines[2], lines[1]",
            "tensor-extra": "lines[1] = lines[1] + ' extra=1'",
            "uppercase-hex": (
                "import re\n"
                "for i, line in enumerate(lines):\n"
                "    if ' index_packed=' in line:\n"
                "        match = re.search(r'index_packed=([0-9a-f]+)', line)\n"
                "        lines[i] = (line[:match.start(1)] + 'A' + "
                "line[match.start(1) + 1:])\n"
                "        break"),
            "test-mismatch": (
                "lines[0] = lines[0].replace(' test=1 ', ' test=0 ', 1)"),
            "trace-mismatch": (
                "lines[0] = lines[0].replace(' trace=0', ' trace=1', 1)"),
            "layer-mismatch": (
                "lines[0] = lines[0].replace(' layer=20', ' layer=19', 1)"),
            "trailing-blank": "lines = lines + ['']",
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                failure = self.failure({"protocol", "mismatch"},
                                       self.run_tool, executables=[path],
                                       steps=MULTI_STEPS)
                self.assertTrue(failure.report["processes"])
                self.assertEqual(
                    failure.report["processes"][-1]["returncode"], 0)
        path = self.fake_forward("no-final-lf", terminator="")
        failure = self.failure({"protocol", "mismatch"},
                               self.run_tool, executables=[path],
                               steps=MULTI_STEPS)
        self.assertEqual(failure.report["processes"][-1]["returncode"], 0)

    def test_executor_rejects_unknown_arguments_wide_and_bad_descriptors(self):
        request = tool_call(
            "build_request", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE),
            tokens=[list(token) for token in self.tokens], steps=STEPS,
            trace=1, test_shape=True)["request"]
        self.assert_rejected(self.invoke(request, argv=["--bogus"]))
        lines = request.splitlines()

        def edit_header(name, value):
            pattern = re.compile(rf"(?<!\S){re.escape(name)}=\S+")
            changed, count = pattern.subn(f"{name}={value}", lines[0], count=1)
            self.assertEqual(count, 1)
            return changed

        def edit_descriptor(key, position, value):
            body = list(lines)
            for index, line in enumerate(body):
                parts = line.split()
                if len(parts) == 6 and parts[0] == key:
                    parts[position] = str(value)
                    body[index] = " ".join(parts)
                    return body
            self.fail(f"no descriptor line for {key}")

        variants = {
            "wide-d": [edit_header("d", 4294967296)] + lines[1:],
            "wide-l": [edit_header("l", 4294967296)] + lines[1:],
            "wide-i": [edit_header("i", 4294967296)] + lines[1:],
            "wide-r": [edit_header("r", 4294967296)] + lines[1:],
            "wide-h": [edit_header("h", 4294967296)] + lines[1:],
            "zero-steps": [edit_header("steps", 0)] + lines[1:],
            "wide-steps": [edit_header("steps", 65)] + lines[1:],
            "wrong-layer": [edit_header("layer", 21)] + lines[1:],
            "bad-trace": [edit_header("trace", 2)] + lines[1:],
            "unknown-head": [lines[0] + " extra=1"] + lines[1:],
            "dtype": edit_descriptor("wqb_weight", 1, "bf16"),
            "wide-offset": edit_descriptor("wqb_weight", 4, 1 << 64),
            "short-length": edit_descriptor("wqa_weight", 5, -1),
            "outside-offset": edit_descriptor("wqa_weight", 4, 1 << 20),
            "wrong-name": edit_descriptor(
                "wqb_weight", 2, "layers.3.attn.indexer.wq_b.weight"),
            "wrong-index": edit_descriptor("wqb_weight", 3, 9),
            "missing-input": [line for line in lines
                              if not line.startswith("input 3 ")],
        }
        noncontiguous = [line.replace("input 2 ", "input 9 ", 1)
                         if line.startswith("input 2 ") else line
                         for line in lines]
        variants["noncontiguous-input"] = noncontiguous
        duplicate = list(lines)
        duplicate.insert(11 + 2, lines[11 + 2])
        variants["duplicate-input"] = duplicate
        for label, body in variants.items():
            with self.subTest(label=label):
                self.assert_rejected(self.invoke("\n".join(body) + "\n"))

    def test_executor_short_outside_alias_and_wide_requests_fail_closed(self):
        request = tool_call(
            "build_request", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE),
            tokens=[list(token) for token in self.tokens], steps=STEPS,
            trace=0, test_shape=True)["request"]
        for label, key, position, value in (
                ("short", "wqa_weight", 5, None),
                ("outside", "wqa_weight", 4, 1 << 20)):
            lines = request.splitlines()
            for index, line in enumerate(lines):
                parts = line.split()
                if len(parts) == 6 and parts[0] == key:
                    parts[position] = str(int(parts[position]) - 1
                                          if value is None else value)
                    lines[index] = " ".join(parts)
                    break
            else:
                self.fail(f"no descriptor line for {key}")
            with self.subTest(label=label):
                self.assert_rejected(self.invoke("\n".join(lines) + "\n"))

    # ---------------------------------------------------------- raw faults
    def test_executor_faults_preserve_raw_stdout_stderr_and_returncode(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
            "partial": (f"#!/bin/sh\nprintf '{PROTOCOL} response op=run "
                        f"layer=20'\n"),
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                failure = self.failure(
                    {"executor", "protocol", "io", "mismatch"},
                    self.run_tool, executables=[path])
                process_record = failure.report["processes"][-1]
                self.assertTrue(process_record["completed"])
                self.assertEqual(process_record["status"], "exited")
                self.assertIsInstance(process_record["returncode"], int)
                self.assertEqual(
                    bytes.fromhex(process_record["stdout_bytes"]).decode(
                        "utf-8", errors="replace"), process_record["stdout"])
                self.assertEqual(
                    bytes.fromhex(process_record["stderr_bytes"]).decode(
                        "utf-8", errors="replace"), process_record["stderr"])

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
                failure = self.failure({code}, self.run_tool,
                                       executables=[path])
                process_record = failure.report["processes"][-1]
                self.assertEqual(process_record["status"], "exited")
                self.assertEqual(process_record["returncode"], status)
                self.assertEqual(process_record["stdout_bytes"], stdout.hex())
                self.assertEqual(process_record["stderr_bytes"], stderr.hex())
                self.assertEqual(_sha(bytes.fromhex(
                    process_record["stdout_bytes"])), _sha(stdout))
                self.assertEqual(_sha(bytes.fromhex(
                    process_record["stderr_bytes"])), _sha(stderr))
                self.assertEqual(process_record["failure"], reason)

    def test_timeout_launch_oserror_and_missing_executor_are_distinct(self):
        path = self.root / "timeout"
        path.write_text(
            f"#!{sys.executable}\nimport sys, time\n"
            "sys.stdout.write('early'); sys.stdout.flush()\n"
            "time.sleep(30)\n")
        path.chmod(0o755)
        completed = process([path], payload=None, timeout=0.2)
        self.assertTrue(completed["timed_out"])
        self.assertEqual(completed["stdout"], b"early")
        self.assertEqual(completed["stdout_sha256"], _sha(b"early"))
        self.assertEqual(completed["available_bytes"]["stdout_bytes"],
                         len(b"early"))

        # An existing but non-executable child reaches the real launch OSError
        # path; a missing path is rejected earlier as an argument/io fault.
        nonexec = self.root / "not-executable"
        nonexec.write_text("not an executable\n")
        nonexec.chmod(0o644)
        launch = process([nonexec], payload=b"", timeout=5)
        self.assertIsNone(launch["returncode"])
        self.assertTrue(launch["error"])
        self.assertIn("Error", launch["error"])
        self.assertEqual(launch["stdin_sha256"], _sha(b""))
        self.assertEqual(launch["stdout_sha256"], _sha(b""))
        failure = self.failure({"executor", "io"}, self.run_tool,
                               executables=[nonexec])
        process_record = failure.report["processes"][-1]
        self.assertEqual(process_record["status"], "launch")
        self.assertIsNone(process_record["returncode"])
        self.assertEqual(process_record["failure"], "launch")

        bad = process([sys.executable, "-c",
                       "import os;os.write(1,b'\\xff');os.write(2,b'\\xfe')"],
                      payload=None, timeout=5)
        self.assertEqual(bad["stdout"], b"\xff")
        self.assertEqual(bad["stderr"], b"\xfe")
        self.assertEqual(bad["stdout_sha256"], _sha(b"\xff"))
        self.assertEqual(bad["stderr_sha256"], _sha(b"\xfe"))

        self.failure({"io", "argument"}, self.run_tool, executables=[])
        failure = self.failure({"io", "argument"}, self.run_tool,
                               executables=[self.root / "missing-executor"])
        self.assertEqual(failure.report.get("processes", []), [])

    def test_new_artifact_directory_and_inside_checkpoint_are_rejected(self):
        existing = self.root / "existing-artifacts"
        existing.mkdir()
        result = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=STEPS, stage="worktree", shape=list(SHAPE),
            test_shape=True, artifacts=str(existing), executor_env=ENVS)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["code"], "argument")
        self.assertIsNotNone(result["report"])
        self.assertEqual(result["profile"]["oracle_steps"], 0)
        inside = self.checkpoint / "inside-artifacts"
        result = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXES[0])],
            steps=STEPS, stage="worktree", shape=list(SHAPE),
            test_shape=True, artifacts=str(inside), executor_env=ENVS)
        self.assertFalse(result["accepted"])
        self.assertIn(result["code"], {"argument", "io"})
        self.assertFalse(inside.exists())
        self.assertEqual(result["profile"]["oracle_steps"], 0)

    # --------------------------------------------------------------- ASan
    def test_asan_preload_is_scoped_to_the_exact_child(self):
        self.assertNotIn("LD_PRELOAD", os.environ)
        report = self.shared_report()
        asan = {str(path) for path in ASAN_EXES}
        for record in report["executors"]:
            for mode in record["modes"]:
                environment = mode["process"].get("environment", {})
                if record["path"] in asan:
                    self.assertEqual(environment.get("LD_PRELOAD"),
                                     str(ASAN_PRELOAD))
                    self.assertIn("ASAN_OPTIONS", environment)
                else:
                    self.assertNotIn("LD_PRELOAD", environment)

    # ------------------------------------------------------------- harness
    def test_import_is_fresh_source_only_and_preload_is_rejected(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_candidate_indexer", result["modules"])
        for module in ("ref.ratio1_index_k", "ref.candidate_indexer",
                       "ref.full_indexer", "ref.fp8_linear"):
            self.assertIn(module, result["modules"])
        failure = self.failure({None, "identity"}, self.tool_call,
                               "preloaded_import")
        self.assertIn("ref.candidate_indexer", failure.detail)
        failure = self.failure({None}, self.tool_call, "preloaded_base")
        self.assertIn("loaded before", failure.detail)
        self.assertIn("tools.ckpt_compressor", failure.detail)
        failure = self.failure({None}, self.tool_call, "preloaded_self")
        self.assertIn("loaded before", failure.detail)
        failure = self.failure({"identity"}, self.tool_call,
                               "self_loader_drift")
        self.assertIn("identity", failure.detail.lower())
        modules = self.tool_call("module_identities")["modules"]
        for identity in modules.values():
            self.assertEqual(identity.get("loader"), "source-only")
            self.assertFalse(identity.get("preloaded_before_import", True))

    def test_case_filter_requires_every_substring(self):
        suite = gather(argparse.Namespace(case=["test_main_success"]))
        self.assertIsNotNone(suite)
        self.assertGreater(suite.countTestCases(), 0)
        suite = gather(argparse.Namespace(
            case=["test_main_success", "__definitely_absent__"]))
        self.assertIsNone(suite)

    def test_summary_marker_fields_and_controls(self):
        class FakeTest:
            def __init__(self, identity):
                self.identity = identity

            def id(self):
                return self.identity

        passed = types.SimpleNamespace(
            failures=[], errors=[], skipped=[], subtest_status={},
            records=[("test_a", 0.25)])
        summary = summarize(passed, None, [])
        self.assertEqual(summary["marker"], SUMMARY_MARKER)
        self.assertEqual(summary["cases"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["failures"], 0)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["skipped"], 0)
        self.assertEqual(summary["tests"][0]["status"], "pass")
        self.assertGreater(summary["tests"][0]["duration"], 0)
        self.assertIn("tool", summary["sources"])
        fake = types.SimpleNamespace(
            failures=[(FakeTest("test_b"), "")],
            errors=[(FakeTest("test_c"), "")],
            skipped=[(FakeTest("test_d"), "")],
            subtest_status={"test_e": "fail"},
            records=[("test_b", 0.1), ("test_c", 0.1), ("test_d", 0.1),
                     ("test_e", 0.1)])
        summary = summarize(fake, None, [])
        self.assertFalse(summary["success"])
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["passed"], 0)
        statuses = {item["id"]: item["status"] for item in summary["tests"]}
        self.assertEqual(statuses["test_b"], "fail")
        self.assertEqual(statuses["test_c"], "error")
        self.assertEqual(statuses["test_d"], "skip")
        self.assertEqual(statuses["test_e"], "fail")

    def test_no_skip_and_no_tool_import_at_module_scope(self):
        tree = ast.parse(SCRIPT.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "skip":
                raise AssertionError("test file must not skip")
            if isinstance(node, ast.Name) and node.id == "skipTest":
                raise AssertionError("test file must not skip")
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name,
                                        "tools.ckpt_candidate_indexer")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "tools.ckpt_candidate_indexer")


def gather(arguments):
    loader = unittest.TestLoader()
    tests = list(loader.loadTestsFromTestCase(CandidateIndexerCheckpointTests))
    wanted = list(getattr(arguments, "case", []))
    if not wanted:
        return unittest.TestSuite(tests)
    matched = [False] * len(wanted)
    selected = []
    for test in tests:
        identity = test.id().replace("-", "_")
        hits = [index for index, text in enumerate(wanted)
                if text.replace("-", "_") in identity]
        if hits:
            selected.append(test)
            for index in hits:
                matched[index] = True
    if not all(matched):
        for index, hit in enumerate(matched):
            if not hit:
                print("No tests match " + wanted[index])
        return None
    return unittest.TestSuite(selected)


def _exit_code(result):
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ENVS, ARTIFACTS
    parser = argparse.ArgumentParser(
        description="P0055 layer.20 candidate-indexer checkpoint parity")
    parser.add_argument("--exe", action="append", required=True, type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args(argv)
    EXES = [path.resolve() for path in arguments.exe]
    if any(not path.is_file() for path in EXES):
        parser.error("all executors must exist")
    sanitized = [path.resolve() for path in arguments.asan_exe]
    if sanitized and (not arguments.asan_preload
                      or not arguments.asan_preload.is_file()):
        parser.error("--asan-exe requires existing --asan-preload")
    if any(path not in EXES for path in sanitized):
        parser.error("--asan-exe must identify a supplied --exe")
    ASAN_EXES = set(sanitized)
    ASAN_PRELOAD = (arguments.asan_preload.resolve()
                    if arguments.asan_preload is not None else None)
    ENVS = {str(path): {
        "LD_PRELOAD": str(ASAN_PRELOAD),
        "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1:exitcode=86",
        "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        for path in sanitized}
    if arguments.artifacts is not None:
        ARTIFACTS = arguments.artifacts.resolve()
        try:
            ARTIFACTS.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print(f"artifact directory already exists: {ARTIFACTS}",
                  file=sys.stderr)
            return 2
        except OSError as error:
            print(f"cannot create artifact directory: {error}",
                  file=sys.stderr)
            return 2
    suite = gather(arguments)
    count = 0 if suite is None else suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if suite is None or count == 0:
        return 2
    result = unittest.TextTestRunner(
        verbosity=2, resultclass=RecordingResult).run(suite)
    code = _exit_code(result)
    if arguments.json:
        summary = summarize(result, ARTIFACTS, EXES)
        print(f"{SUMMARY_MARKER} " + json.dumps(summary), flush=True)
        print(json.dumps(summary), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
