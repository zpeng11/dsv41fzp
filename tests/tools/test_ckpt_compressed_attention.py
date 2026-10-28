#!/usr/bin/env python3
"""P0052 layer.2 compressed-attention checkpoint binding and chain seams.

The fixture is an independently written synthetic checkpoint containing exactly
the twenty-one ``layers.2.attn`` tensors from docs/COMPRESSED_ATTENTION.md §5
plus layer.0 / layer.20 / wrong-suffix decoys.  Safetensors headers, raw payload
bytes, offsets and bounded intervals are checked here without using the tool's
selector or its expected-value construction.

The tool is imported only in a fresh subprocess.  This file checks the new
binding, the wo_a raw-to-BF16 conversion, the five-step chain seams (completed
groups, pending tail, latent-to-rows, current-KV window continuation) and the
ordinary/trace/multi-executor reuse of one accepted reference.  It does not
rebuild the accepted composition oracle: component numerics stay owned by the
reviewed ``ref/`` chain, while this file independently checks identity and
wiring.

No case skips.  Validation, protocol, identity, executor and report-target
faults are non-zero failures.  Response tampering is a harness check only and
is never reported as a real arithmetic mutation.

Run after ``df_compressed_attention_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_compressed_attention.py --exe <executor>
    python3 tests/tools/test_ckpt_compressed_attention.py --exe <a> --exe <b>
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

# The parent may import the accepted reference freely; the tool itself must be
# imported only in a fresh subprocess.
from ref import dequant as ref_dequant  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_compressed_attention.py"
PLAN = "P0052"
PROTOCOL = "p0052-compressed-attention-ckpt-v1"
LAYER = 2
PROGRAM = "compressed_attention_ckpt_exec"

# D, R, A, L, G, O rank, index heads, index row width (docs/MODEL.md §1).
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
ALT_SHAPE = (96, 32, 2, 64, 2, 32, 2, 64)
STEPS = 5
WINDOW = 128
RATIO = 2
MARKER = "P0052_CKPT_COMPRESSED_ATTENTION_CASES"

ATTN = "layers.2.attn"
INDEXER = f"{ATTN}.indexer"
COMPRESSOR = f"{ATTN}.compressor"

WQA_W = f"{ATTN}.wq_a.weight"
WQA_S = f"{ATTN}.wq_a.scale"
WQB_W = f"{ATTN}.wq_b.weight"
WQB_S = f"{ATTN}.wq_b.scale"
WKV_W = f"{ATTN}.wkv.weight"
WKV_S = f"{ATTN}.wkv.scale"
WOA_W = f"{ATTN}.wo_a.weight"
WOA_S = f"{ATTN}.wo_a.scale"
WOB_W = f"{ATTN}.wo_b.weight"
WOB_S = f"{ATTN}.wo_b.scale"
QNORM = f"{ATTN}.q_norm.weight"
KVNORM = f"{ATTN}.kv_norm.weight"
SINK = f"{ATTN}.attn_sink"
IWQB_W = f"{INDEXER}.wq_b.weight"
IWQB_S = f"{INDEXER}.wq_b.scale"
WPROJ = f"{INDEXER}.weights_proj.weight"
WK = f"{INDEXER}.wk.weight"
KNORM = f"{INDEXER}.k_norm.weight"
CWKV = f"{COMPRESSOR}.wkv.weight"
CWGATE = f"{COMPRESSOR}.wgate.weight"
CNORM = f"{COMPRESSOR}.norm.weight"

TENSOR_ORDER = (
    WQA_W, WQA_S, WQB_W, WQB_S, WKV_W, WKV_S, WOA_W, WOA_S, WOB_W, WOB_S,
    QNORM, KVNORM, SINK, IWQB_W, IWQB_S, WPROJ, WK, KNORM,
    CWKV, CWGATE, CNORM,
)
SHORT = {
    WQA_W: "wqa_weight", WQA_S: "wqa_scale", WQB_W: "wqb_weight",
    WQB_S: "wqb_scale", WKV_W: "wkv_weight", WKV_S: "wkv_scale",
    WOA_W: "woa_weight", WOA_S: "woa_scale", WOB_W: "wob_weight",
    WOB_S: "wob_scale", QNORM: "qnorm_weight", KVNORM: "kvnorm_weight",
    SINK: "sink", IWQB_W: "indexer_wqb_weight",
    IWQB_S: "indexer_wqb_scale", WPROJ: "indexer_weights_proj",
    WK: "indexer_wk", KNORM: "indexer_k_norm", CWKV: "compressor_wkv",
    CWGATE: "compressor_wgate", CNORM: "compressor_norm",
}
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)

# tool-v2 descriptor rows: the twenty run rows keep the converted wo_a under
# its binding key with bf16 dtype; the two convert rows carry raw wo_a
# weight/scale.  Together they cover all twenty-one bindings plus the artifact.
RUN_DESCRIPTOR_ROWS = tuple(
    SHORT[name] for name in TENSOR_ORDER if name != WOA_S
)
CONVERT_DESCRIPTOR_ROWS = (SHORT[WOA_W], SHORT[WOA_S])
TRACE_FIELDS = (
    "qr_bf16", "projected_q_bf16", "projected_kv_bf16", "rotated_q_bf16",
    "rotated_kv_bf16", "kv_codes", "kv_scales", "selected",
    "candidates_bf16", "indices", "attention_bf16", "inverse_bf16",
)
SEQ_MAGIC = b"P52SEQ01"

# One little-endian code sequence per element.  BF16 anchors are finite and
# non-zero; E4M3 excludes the two NaN encodings; E8M0 excludes 0xFF.
VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
    0x4000, 0xC000, 0x3F40, 0xBF40,
)
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0x48,
             0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xBC, 0xC0, 0xC8)
E8M0_CODES = (125, 126, 127, 128)
SINK_BITS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)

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
    from tools import ckpt_compressed_attention as tool

    checkpoint = request.get("checkpoint")
    reference = request.get("reference")
    shape = tuple(request.get("shape", ()))

    def bindings():
        return tool.load_bindings(checkpoint, reference, shape)

    def identities():
        return tool._modules()

    if action == "import_only":
        result = {"ok": True, "modules": sorted(
            name for name in sys.modules
            if name == "tools.ckpt_compressed_attention" or name.startswith("ref."))}
    elif action == "module_identities":
        result = {"ok": True, "modules": identities()}
    elif action == "module_drift":
        tool.base.__spec__ = None
        identities()
        result = {"ok": True}
    elif action == "layout":
        result = {"ok": True, "layout": tool.expected_layout(shape)}
    elif action == "tokens":
        result = {"ok": True, "tokens": [
            list(row) for row in tool.input_tokens(request["steps"], shape)],
            "initial_state": list(tool.initial_state(shape))}
    elif action == "sequence":
        tokens = tool.input_tokens(request["steps"], shape)
        written = tool.write_sequence(request["path"], tokens, shape)
        result = {"ok": True, "sequence": written,
                  "tokens": [list(row) for row in tokens]}
    elif action == "descriptor":
        from types import SimpleNamespace
        binding = bindings()
        tokens = tool.input_tokens(request["steps"], shape)
        sequence = tool.write_sequence(
            request["sequence"], tokens, shape)
        conversion = tool.conversion_descriptor(
            binding, request["converted"], shape)
        converted = SimpleNamespace(
            path=str(request["converted"]),
            size=__import__("os").path.getsize(request["converted"]))
        text = tool.descriptor_text(
            binding, request["steps"], request["trace"],
            converted, shape, sequence)
        result = {"ok": True, "conversion": conversion,
                  "descriptor": text, "sequence": sequence}
    elif action == "classify":
        def compare(hidden_expected, hidden_actual, current_expected=0x3F80,
                    current_actual=0x3F80, trace=0, inverse_expected=0,
                    inverse_actual=0):
            base_record = {
                "position": 0, "next": 1, "completed": False, "rows": 0,
                "pending_kv": (0,), "pending_score": (0,),
                "hidden_bf16": (hidden_expected,),
                "current_kv_bf16": (current_expected,),
            }
            actual_record = {
                "position": 0, "next": 1, "completed": False, "rows": 0,
                "pending_kv": (0,), "pending_score": (0,),
                "hidden_bf16": (hidden_actual,),
                "current_kv_bf16": (current_actual,),
            }
            for name in request["trace_fields"]:
                base_record[name] = (inverse_expected if name == "inverse_bf16"
                                     else 0,)
                actual_record[name] = (inverse_actual if name == "inverse_bf16"
                                       else 0,)
            try:
                tool.compare_steps([actual_record], [base_record], trace, shape)
            except tool.ConsumptionError as error:
                return error.code
            return "ok"

        result = {"ok": True,
                  "hidden_nan": compare(0x7FC1, 0x7FC2),
                  "hidden_nan_vs_inf": compare(0x7FC1, 0x7F80),
                  "current_nan": compare(0x3F80, 0x3F80,
                                         current_expected=0x7FC1,
                                         current_actual=0x7FC2),
                  "inverse_nan": compare(0x3F80, 0x3F80, trace=1,
                                         inverse_expected=0x7FC1,
                                         inverse_actual=0x7FC2)}
    elif action == "load_bindings":
        bindings()
        result = {"ok": True}
    elif action == "source_records":
        result = {"ok": True, "sources": tool._source_records()}
    elif action == "run":
        if request.get("binding_drift"):
            from dataclasses import replace
            original_load = tool.load_bindings
            def changed_load(*args, **kwargs):
                binding = original_load(*args, **kwargs)
                if isinstance(binding, tuple):
                    return binding
                tensors = dict(getattr(binding, "tensors", {}))
                if tensors:
                    first = next(iter(tensors))
                    tensors[first] = replace(
                        tensors[first], offset=tensors[first].offset + 2)
                    return replace(binding, tensors=tensors)
                return binding
            tool.load_bindings = changed_load
        extra = {}
        if request.get("executor_env"):
            extra["executor_env"] = request["executor_env"]
        report = tool.run(
            checkpoint, request["executables"], reference,
            steps=request["steps"], stage=request["stage"], shape=shape,
            test_shape=request.get("test_shape", False), **extra)
        result = {"ok": True, "report": report}
    elif action == "run_counted":
        calls = []
        original_oracle = tool.oracle_steps

        def counted_oracle(*args, **kwargs):
            observed = original_oracle(*args, **kwargs)
            calls.append(observed)
            return observed

        tool.oracle_steps = counted_oracle
        events = []

        def progress(phase, detail):
            events.append({"phase": phase, "detail": detail})

        extra = {"progress": progress}
        if request.get("executor_env"):
            extra["executor_env"] = request["executor_env"]
        report = tool.run(
            checkpoint, request["executables"], reference,
            steps=request["steps"], stage=request["stage"], shape=shape,
            test_shape=request.get("test_shape", False), **extra)
        result = {"ok": True, "report": report, "oracle_calls": len(calls),
                  "progress": events}
    elif action == "dirty_gate":
        check_clean = getattr(tool, "_check_clean", tool.base._check_clean)
        check_clean(False, {"git": {"dirty": True}}, "control")
        check_clean(True, {"git": {"dirty": False}}, "clean-control")
        check_clean(True, {"git": {"dirty": True}}, "control")
        result = {"ok": True}
    elif action == "window_drift":
        original = tool._source_records
        calls = [0]

        def drifted(*args, **kwargs):
            records = original(*args, **kwargs)
            calls[0] += 1
            if calls[0] >= 3:
                records = [dict(record) for record in records]
                records[0]["sha256"] = "0" * 64
            return records

        tool._source_records = drifted
        extra = {}
        if request.get("executor_env"):
            extra["executor_env"] = request["executor_env"]
        tool.run(checkpoint, request["executables"], reference,
                 steps=request["steps"], stage=request["stage"], shape=shape,
                 test_shape=request.get("test_shape", False), **extra)
        result = {"ok": True}
    elif action == "source_drift":
        original = tool._SELF_SHA256
        try:
            tool._SELF_SHA256 = "0" * 64
            tool._source_records()
        finally:
            tool._SELF_SHA256 = original
        result = {"ok": True}
    elif action == "gate_clean":
        check_clean = getattr(tool, "_check_clean", tool.base._check_clean)
        check_clean(False, {"git": {"dirty": False}}, "worktree-clean")
        result = {"ok": True}
    else:
        result = {"ok": False, "type": "UnknownAction", "code": "argument",
                  "detail": action}
except BaseException as exc:
    result = {"ok": False, "type": type(exc).__name__,
              "code": getattr(exc, "code", None), "detail": str(exc),
              "report": getattr(exc, "report", None)}
json.dump(result, sys.stdout)
'''.replace("@ROOT@", repr(str(ROOT)))


class ToolFailure(Exception):
    """A fresh tool subprocess reported a coded failure."""

    def __init__(self, result):
        self.code = result.get("code")
        self.kind = result.get("type")
        self.detail = result.get("detail", "")
        self.report = result.get("report")
        super().__init__(f"{self.kind}({self.code}): {self.detail}")


# --------------------------------------------------------------------------- #
# Independent fixture: layout, raw bytes and safetensors binding.
# --------------------------------------------------------------------------- #

def _product(shape):
    return math.prod(shape)


def layout(shape8=MODEL_SHAPE):
    """Ordered twenty-one tensors with runtime, shape, storage and byte length."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape8
    q_rows = heads * head_dim
    middle = groups * o_rank
    group_width = q_rows // groups
    return {
        WQA_W: ("float8_e4m3fn", (q_rank, dim), "F8_E4M3", q_rank * dim),
        WQA_S: ("float8_e8m0fnu", (q_rank // 32, dim // 32), "F8_E8M0",
                (q_rank // 32) * (dim // 32)),
        WQB_W: ("float8_e4m3fn", (q_rows, q_rank), "F8_E4M3", q_rows * q_rank),
        WQB_S: ("float8_e8m0fnu", (q_rows // 32, q_rank // 32), "F8_E8M0",
                (q_rows // 32) * (q_rank // 32)),
        WKV_W: ("float8_e4m3fn", (head_dim, dim), "F8_E4M3", head_dim * dim),
        WKV_S: ("float8_e8m0fnu", (head_dim // 32, dim // 32), "F8_E8M0",
                (head_dim // 32) * (dim // 32)),
        WOA_W: ("bfloat16", (middle, group_width), "F8_E4M3",
                middle * group_width),
        WOA_S: (None, (middle // 32, group_width // 32), "F8_E8M0",
                (middle // 32) * (group_width // 32)),
        WOB_W: ("float8_e4m3fn", (dim, middle), "F8_E4M3", dim * middle),
        WOB_S: ("float8_e8m0fnu", (dim // 32, middle // 32), "F8_E8M0",
                (dim // 32) * (middle // 32)),
        QNORM: ("bfloat16", (q_rank,), "BF16", q_rank * 2),
        KVNORM: ("bfloat16", (head_dim,), "BF16", head_dim * 2),
        SINK: ("float32", (heads,), "F32", heads * 4),
        IWQB_W: ("float8_e4m3fn", (index_heads * index_dim, q_rank),
                 "F8_E4M3", index_heads * index_dim * q_rank),
        IWQB_S: ("float8_e8m0fnu",
                 (index_heads * index_dim // 32, q_rank // 32), "F8_E8M0",
                 (index_heads * index_dim // 32) * (q_rank // 32)),
        WPROJ: ("bfloat16", (index_heads, dim), "BF16", index_heads * dim * 2),
        WK: ("bfloat16", (index_dim, head_dim), "BF16", index_dim * head_dim * 2),
        KNORM: ("bfloat16", (index_dim,), "BF16", index_dim * 2),
        CWKV: ("float32", (head_dim, dim), "BF16", head_dim * dim * 2),
        CWGATE: ("float32", (head_dim, dim), "BF16", head_dim * dim * 2),
        CNORM: ("bfloat16", (head_dim,), "BF16", head_dim * 2),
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


def _sink_payload(shape, seed):
    return b"".join(
        SINK_BITS[(seed + index) % len(SINK_BITS)].to_bytes(4, "little")
        for index in range(_product(shape)))


def payload_for(storage, shape, seed):
    if storage == "BF16":
        return _bf16_payload(shape, seed)
    if storage == "F8_E4M3":
        return _fp8_payload(shape, seed)
    if storage == "F8_E8M0":
        return _scale_payload(shape, seed)
    if storage == "F32":
        return _sink_payload(shape, seed)
    raise AssertionError(f"unknown storage {storage}")


def _decoy_specs(shape8):
    """Same-shape layer.0/20 and wrong-suffix noise; none matches layer.2."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape8
    q_rows = heads * head_dim
    middle = groups * o_rank
    group_width = q_rows // groups
    return (
        ("layers.0.attn.wq_a.weight", "F8_E4M3", (q_rank, dim), 17),
        ("layers.0.attn.wq_a.scale", "F8_E8M0",
         (q_rank // 32, dim // 32), 19),
        ("layers.0.attn.wq_b.weight", "F8_E4M3", (q_rows, q_rank), 23),
        ("layers.0.attn.wkv.weight", "F8_E4M3", (head_dim, dim), 29),
        ("layers.0.attn.wo_a.weight", "F8_E4M3", (middle, group_width), 31),
        ("layers.0.attn.wo_b.weight", "F8_E4M3", (dim, middle), 37),
        ("layers.0.attn.attn_sink", "F32", (heads,), 41),
        ("layers.0.attn.indexer.wk.weight", "BF16", (index_dim, head_dim), 43),
        ("layers.0.attn.indexer.k_norm.weight", "BF16", (index_dim,), 47),
        ("layers.0.attn.indexer.weights_proj.weight", "BF16",
         (index_heads, dim), 53),
        ("layers.0.attn.compressor.wkv.weight", "BF16", (head_dim, dim), 59),
        ("layers.0.attn.compressor.wgate.weight", "BF16", (head_dim, dim), 61),
        ("layers.0.attn.compressor.norm.weight", "BF16", (head_dim,), 67),
        ("layers.20.attn.indexer.wq_b.weight", "F8_E4M3",
         (index_heads * index_dim, q_rank), 71),
        (f"{WQA_W}.bak", "F8_E4M3", (q_rank, dim), 73),
        (f"{ATTN}.wq_a.bias", "BF16", (q_rank,), 79),
        (f"{INDEXER}.weights_proj.bias", "BF16", (index_heads,), 83),
    )


def _config(shape8):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape8
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head_dim, "n_layers": 4,
        "n_mtp_layers": 0, "n_heads": heads, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": q_rank, "rope_head_dim": 64, "o_groups": groups,
        "o_lora_rank": o_rank, "kv_source_layers": [2],
        "index_source_layers": [2], "compress_ratios": [0, 2, 2, 2],
        "hc_mult": 1, "index_n_heads": index_heads,
        "index_head_dim": index_dim, "engram_layer_ids": [],
        "engram_num_embeddings": [], "engram_max_ngram_size": 1,
        "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def build_checkpoint(root, shape8=SHAPE, mutate=None, truncate_name=None,
                     index_mutate=None, decoy_payload=True):
    """Write a minimal checkpoint/reference pair and return (ckpt, ref, truth)."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape8))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    tensors = layout(shape8)
    entries = {}
    for name, storage, dims, seed in _decoy_specs(shape8):
        entries[name] = {"dtype": storage, "shape": dims,
                         "payload": payload_for(storage, dims, seed)}
    for index, name in enumerate(TENSOR_ORDER):
        runtime, dims, storage, nbytes = tensors[name]
        payload = payload_for(storage, dims, 101 + 53 * index)
        assert len(payload) == nbytes, (name, len(payload), nbytes)
        entries[name] = {"dtype": storage, "shape": dims, "payload": payload}
    if decoy_payload:
        # A layer.0 E8M0 scale with exactly the selected payload: binding must
        # be by name, never by payload identity.
        entries["layers.0.attn.indexer.wq_b.scale"] = {
            "dtype": "F8_E8M0", "shape": tensors[IWQB_S][1],
            "payload": entries[IWQB_S]["payload"]}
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
            header[name] = {"dtype": entry["dtype"],
                            "shape": list(entry["shape"]),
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

    if truncate_name is not None:
        path = truth[truncate_name]["shard"]
        raw = path.read_bytes()
        header_length = int.from_bytes(raw[:8], "little")
        path.write_bytes(raw[:8 + header_length])
    return checkpoint, reference, truth


def raw_offsets(checkpoint, name):
    """Independent index/header parse: absolute path, offset, length, dtype, shape."""
    index = json.loads(
        (Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(shard.absolute()), 8 + header_length + begin, end - begin,
            entry["dtype"], tuple(entry["shape"]))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _widened_sha(payload):
    return _sha256(b"".join(
        (int.from_bytes(payload[index:index + 2], "little") << 16).to_bytes(4, "little")
        for index in range(0, len(payload), 2)))


def convert_wo_a_bytes(truth, shape8=SHAPE):
    """Independent raw wo_a -> BF16 conversion through the accepted dequant core."""
    dim, q_rank, heads, head_dim, groups, o_rank, _, _ = shape8
    middle = groups * o_rank
    group_width = heads * head_dim // groups
    weight = truth[WOA_W]["payload"]
    scale = truth[WOA_S]["payload"]
    scale_cols = group_width // 32
    converted = bytearray()
    for row in range(0, middle, 32):
        weight_raw = weight[row * group_width:(row + 32) * group_width]
        scale_raw = scale[(row // 32) * scale_cols:
                          (row // 32 + 1) * scale_cols]
        block = ref_dequant.dequantize_fp8_weights(
            ref_dequant.Tensor(tuple(weight_raw), (32, group_width)),
            ref_dequant.Tensor(tuple(scale_raw), (1, scale_cols)),
            output="bf16").data
        converted.extend(b"".join(value.to_bytes(2, "little") for value in block))
    return bytes(converted)


# --------------------------------------------------------------------------- #
# Report accessors and independent checks.
# --------------------------------------------------------------------------- #

def binding_records(report):
    value = report.get("binding")
    if isinstance(value, list):
        return {record["name"]: record for record in value}
    if isinstance(value, dict):
        result = {}
        for key, record in value.items():
            if isinstance(record, dict) and "name" in record:
                result[record["name"]] = record
            else:
                result[key] = record
        return result
    raise AssertionError("report has no binding records")


def _bits(values):
    if isinstance(values, str):
        text = values.replace(" ", "")
        return tuple(int(text[index:index + 4], 16)
                     for index in range(0, len(text), 4))
    return tuple(int(value, 16) if isinstance(value, str) else int(value)
                 for value in values)


def _field(value, count):
    """Decode exactly ``count`` hex/integer values; infer contiguous token width."""
    if isinstance(value, (list, tuple)):
        return tuple(int(item, 16) if isinstance(item, str) else int(item)
                     for item in value)
    tokens = str(value).split()
    if len(tokens) == count:
        return tuple(int(token, 16) for token in tokens)
    text = "".join(tokens)
    if not count or len(text) % count:
        raise AssertionError(f"field has {len(text)} hex digits for {count} values")
    width = len(text) // count
    return tuple(int(text[index:index + width], 16)
                 for index in range(0, len(text), width))


def sequence_bytes(token_codes, steps):
    """The frozen tool-v2 sequence: 16-byte header plus steps*D BF16 tokens."""
    header = SEQ_MAGIC + int(steps).to_bytes(4, "little") + b"\0\0\0\0"
    body = b"".join(int(code).to_bytes(2, "little")
                    for token in token_codes for code in token)
    return header + body


def exit_suite(result):
    return int(not result.wasSuccessful() or bool(result.skipped))


class CompressedAttentionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.reference, self.truth = build_checkpoint(
            self.root / "base")

    # ------------------------------------------------------------- helpers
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
                 steps=STEPS, shape=SHAPE, stage="worktree",
                 executor_env=None, **kwargs):
        environment = EXECUTOR_ENV if executor_env is None else executor_env
        payload = dict(
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=([str(EXE)] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, shape=list(shape), stage=stage,
            test_shape=tuple(shape) != MODEL_SHAPE,
            executor_env=environment, **kwargs)
        return self.tool_call("run", **payload)["report"]

    def load(self, checkpoint=None, reference=None, shape=SHAPE):
        return self.tool_call(
            "load_bindings",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            shape=list(shape))

    def assert_failure(self, codes, function, *args, **kwargs):
        with self.assertRaises(ToolFailure) as caught:
            function(*args, **kwargs)
        failure = caught.exception
        self.assertIn(failure.code, codes, str(failure))
        self.assertNotIn("skip", failure.detail.lower())
        return failure

    def fake_forward(self, name, transform="", after=""):
        path = self.root / name
        base = Path(EXE).absolute()
        source = (
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "data = sys.stdin.buffer.read()\n"
            f"process = subprocess.run([{str(base)!r}, *sys.argv[1:]], "
            f"input=data, capture_output=True, env={{**os.environ, "
            f"**{EXECUTOR_ENV.get(str(base), {})!r}}})\n"
            "if process.returncode or process.stderr:\n"
            "    sys.stderr.buffer.write(process.stderr)\n"
            "    sys.exit(process.returncode or 1)\n"
            "lines = process.stdout.splitlines()\n"
            "if sys.argv[1:2] == ['run']:\n"
            + ("".join("    " + line + "\n"
                       for line in transform.splitlines()) if transform else "")
            + ("    " + after.replace("\n", "\n    ") + "\n" if after else "")
            + "sys.stdout.buffer.write(b'\\n'.join(lines) + b'\\n')\n"
        )
        path.write_text(source)
        path.chmod(0o755)
        return path

    # ------------------------------------------------ fixture / binding
    def test_fixture_binds_exactly_twenty_one_layer2_tensors(self):
        report = self.run_tool()
        self.assertTrue(report["pass"])
        records = binding_records(report)
        self.assertEqual(set(records), set(TENSOR_ORDER))
        for name in TENSOR_ORDER:
            entry = self.truth[name]
            record = records[name]
            path, offset, length, dtype, shape = raw_offsets(self.checkpoint, name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], path)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], dtype, name)
            self.assertEqual(tuple(record["shape"]), shape, name)
            self.assertEqual(record["payload"]["sha256"],
                             _sha256(entry["payload"]), name)
            self.assertEqual(record["reads"][0]["sha256"],
                             _sha256(entry["payload"]), name)
            if dtype == "BF16":
                self.assertEqual(record["widening"]["fp32_sha256"],
                                 _widened_sha(entry["payload"]), name)
                self.assertTrue(record["widening"]["pass"], name)
                self.assertEqual(offset % 2, 0, name)
            else:
                self.assertEqual(length,
                                 _product(entry["shape"]) *
                                 (4 if dtype == "F32" else 1), name)
        selected = set(records)
        for name, _, _, _ in _decoy_specs(SHAPE):
            self.assertNotIn(name, selected)
        self.assertEqual(set(records), set(TENSOR_ORDER))

    def test_model_private_and_alt_layouts_declare_exact_bytes(self):
        independent = layout(MODEL_SHAPE)
        declared = self.tool_call(
            "layout", shape=list(MODEL_SHAPE))["layout"]
        self.assertEqual(set(declared), set(TENSOR_ORDER))
        for name in TENSOR_ORDER:
            runtime, shape, storage, nbytes = independent[name]
            got = declared[name]
            self.assertEqual(tuple(got[1]), shape, name)
            self.assertEqual(got[2], storage, name)
            if len(got) > 3:
                self.assertEqual(got[3], nbytes, name)
        self.assertEqual(independent[WQA_S][3], 40 * 160)
        self.assertEqual(independent[WQB_W][3], 64 * 512 * 1280)
        self.assertEqual(independent[WOA_W][3], 8192 * 4096)
        self.assertEqual(independent[WOB_W][3], 5120 * 8192)
        self.assertEqual(independent[IWQB_W][3], 4096 * 1280)
        self.assertEqual(independent[CWKV][3], 512 * 5120 * 2)
        for shape8 in (SHAPE, ALT_SHAPE):
            local = layout(shape8)
            for name in TENSOR_ORDER:
                self.assertEqual(local[name][3],
                                 _product(local[name][1]) *
                                 {"BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1,
                                  "F32": 4}[local[name][2]], name)

    def test_missing_wrong_dtype_shape_offset_bounds_and_truncation_fail(self):
        def retype(entries):
            entries[WQB_W]["dtype"] = "F32"
            entries[WQB_W]["payload"] = bytes(len(entries[WQB_W]["payload"]) * 4)
            return entries

        def bf16_as_fp8(entries):
            entries[QNORM]["dtype"] = "F8_E4M3"
            return entries

        def reshape(entries):
            entries[WQB_W]["shape"] = (32, 64)
            return entries

        def scale_shape(entries):
            entries[WQA_S]["shape"] = (2, 2)
            return entries

        def short_header(entries):
            entries[WKV_W]["header_offsets"] = (
                0, len(entries[WKV_W]["payload"]) - 1)
            return entries

        def beyond(entries):
            length = len(entries[WKV_W]["payload"])
            entries[WKV_W]["header_offsets"] = (1 << 20, (1 << 20) + length)
            return entries

        def drop(entries):
            entries.pop(SINK)
            return entries

        def rename(entries):
            entries["layers.5.attn.wq_b.weight"] = entries.pop(WQB_W)
            return entries

        def wrong_suffix(entries):
            entries[f"{CWKV}.extra"] = entries.pop(CWKV)
            return entries

        cases = (
            ("dtype", dict(mutate=retype)),
            ("bf16-as-fp8", dict(mutate=bf16_as_fp8)),
            ("shape", dict(mutate=reshape)),
            ("scale-shape", dict(mutate=scale_shape)),
            ("offset-gap", dict(mutate=short_header)),
            ("beyond-bounds", dict(mutate=beyond)),
            ("missing", dict(mutate=drop)),
            ("renamed", dict(mutate=rename)),
            ("wrong-suffix", dict(mutate=wrong_suffix)),
            ("truncated", dict(truncate_name=WKV_W)),
        )
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.assert_failure(
                    {"dtype", "matrix", "shape", "descriptor", "binding",
                     "length", "row_layout", "structure", "size_mismatch",
                     "short_read", "io", "incomplete_buffer", "offset",
                     "offset_gap", "missing", "payload", "tensor"},
                    self.load, checkpoint, reference)

    def test_layer0_decoys_and_same_payload_scale_do_not_cross_wire(self):
        report = self.run_tool()
        records = binding_records(report)
        self.assertEqual(records[IWQB_S]["payload"]["sha256"],
                         _sha256(self.truth[IWQB_S]["payload"]))
        self.assertEqual(records[IWQB_S]["name"], IWQB_S)
        decoy = self.truth["layers.0.attn.indexer.wq_b.scale"]
        self.assertEqual(decoy["payload"], self.truth[IWQB_S]["payload"])
        self.assertNotEqual(decoy["offset"], self.truth[IWQB_S]["offset"])

        def drop_wo_a(entries):
            entries.pop(WOA_W)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "drop-woa", mutate=drop_wo_a)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

        def reroute_index(weight_map):
            weight_map[IWQB_W] = "missing.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "missing-shard", index_mutate=reroute_index)
        self.assert_failure({"io", "index_path", "descriptor", "structure",
                             "missing", "matrix"},
                            self.load, checkpoint, reference)

    # ------------------------------------------------ tool import / identity
    def test_tool_import_is_fresh_source_only_and_rejects_preload(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_compressed_attention", result["modules"])
        for module in ("ref.compressor", "ref.compressed_attention",
                       "ref.compressed_kv", "ref.dequant"):
            self.assertIn(module, result["modules"])
        failure = self.assert_failure({None, "identity"}, self.tool_call,
                                      "preloaded_import")
        self.assertIn("ref.compressor", failure.detail)
        failure = self.assert_failure({None}, self.tool_call, "preloaded_base")
        self.assertIn("loaded before", failure.detail)
        self.assertIn("tools.ckpt_compressor", failure.detail)
        self.assert_failure({"identity"}, self.tool_call, "module_drift")
        modules = self.tool_call("module_identities")["modules"]
        for identity in modules.values():
            self.assertEqual(identity.get("loader"), "source-only")
            self.assertFalse(identity.get("preloaded_before_import", True))

    def test_binding_source_module_window_identity_and_dirty_gates(self):
        failure = self.assert_failure({"identity"}, self.run_tool,
                                      binding_drift=True)
        self.assertNotIn("oracle", failure.report)
        self.assertEqual(failure.report["processes"], [])
        self.assert_failure({"identity"}, self.tool_call, "source_drift")
        self.assert_failure(
            {"identity"}, self.tool_call, "window_drift",
            checkpoint=str(self.checkpoint), reference=str(self.reference),
            executables=[str(EXE)], steps=STEPS, shape=list(SHAPE),
            stage="worktree", test_shape=True, executor_env=EXECUTOR_ENV)
        self.assert_failure({"dirty"}, self.tool_call, "dirty_gate")
        self.tool_call("gate_clean")

    def test_worktree_is_explicitly_nonformal_and_formal_dirty_rejected(self):
        report = self.run_tool()
        self.assertNotEqual(report["evidence_class"], "formal_clean")
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertIn(report["evidence_class"].lower(),
                      {"synthetic_nonformal", "stage_worktree_nonformal"})
        self.assert_failure({"argument", "dirty", "shape"}, self.run_tool,
                            stage="formal")
        self.assert_failure({"argument", "dirty", "shape"}, self.run_tool,
                            stage="bogus")

    # ------------------------------------------------ five-step chain seams
    def test_steps5_groups_pending_latent_rows_and_window_continuation(self):
        report = self.run_tool()
        self.assertTrue(report["pass"])
        self.assertEqual(report["steps"], STEPS)
        self.assertGreaterEqual(report.get("comparisons", {}).get("total", 0),
                                STEPS)
        oracle = report["oracle"]
        chain = oracle["records"]
        self.assertEqual(len(chain), STEPS)
        initial = report["initial_state"]
        self.assertEqual(initial["next_position"], 0)
        self.assertEqual(len(_field(initial["pending_kv"], SHAPE[3])), SHAPE[3])
        self.assertEqual(len(_field(initial["pending_score"], SHAPE[3])), SHAPE[3])
        dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = SHAPE
        q_count = heads * head_dim
        previous_current = None
        for position, step in enumerate(chain):
            completed = bool(position % RATIO)
            rows = (position + 1) // RATIO
            local_rows = min(position, WINDOW - 1)
            source_rows = local_rows + 1
            selected_rows = min(512, rows)
            slots = (1 if position == 0 else WINDOW) + selected_rows
            with self.subTest(step=position):
                self.assertEqual(step["next"], position + 1)
                self.assertEqual(step["completed"], completed)
                self.assertEqual(step["rows"], rows)
                self.assertEqual(len(_field(step["pending_kv"], head_dim)),
                                 head_dim)
                self.assertEqual(
                    len(_field(step["pending_score"], head_dim)), head_dim)
                self.assertEqual(len(_field(step["hidden_bf16"], dim)), dim)
                current = _field(step["current_kv_bf16"], head_dim)
                self.assertEqual(len(current), head_dim)
                self.assertTrue(all((value & 0x7F80) != 0x7F80
                                    for value in current))
                if completed:
                    self.assertEqual(step["start"], position - 1)
                    self.assertEqual(step["slot"], position // RATIO)
                    self.assertEqual(len(_field(step["latent"], head_dim)),
                                     head_dim)
                    self.assertEqual(
                        len(_field(step["main_packed"], head_dim // 2)),
                        head_dim // 2)
                    self.assertEqual(
                        len(_field(step["main_scales"], head_dim // 16)),
                        head_dim // 16)
                    self.assertEqual(
                        len(_field(step["index_packed"], index_dim // 2)),
                        index_dim // 2)
                    self.assertEqual(
                        len(_field(step["index_scales"], index_dim // 32)),
                        index_dim // 32)
                else:
                    for name in ("start", "slot", "latent", "main_packed",
                                 "main_scales", "index_packed", "index_scales"):
                        self.assertNotIn(name, step)
                trace = step.get("trace", step)
                lengths = {
                    "qr_bf16": q_rank,
                    "projected_q_bf16": q_count,
                    "projected_kv_bf16": head_dim,
                    "rotated_q_bf16": q_count,
                    "rotated_kv_bf16": head_dim,
                    "kv_codes": head_dim,
                    "kv_scales": head_dim // 32,
                    "selected": selected_rows,
                    "candidates_bf16": (source_rows + selected_rows) * head_dim,
                    "indices": slots,
                    "attention_bf16": q_count,
                    "inverse_bf16": q_count,
                }
                for name, length in lengths.items():
                    self.assertEqual(len(_field(trace[name], length)), length,
                                     name)
            if previous_current is not None:
                # Each step's own actual current row changes; the sequence
                # carries tokens only, so all position>=1 outputs above are the
                # window-continuation seam checked against the same oracle.
                self.assertNotEqual(previous_current, current)
            previous_current = current
        self.assertEqual(sum(step["completed"] for step in chain),
                         STEPS // RATIO)
        self.assertFalse(chain[-1]["completed"])
        self.assertEqual([step["rows"] for step in chain], [0, 1, 1, 2, 2])
        self.assertEqual([step["completed"] for step in chain],
                         [False, True, False, True, False])

    def test_ordinary_trace_and_multiple_executors_share_one_reference(self):
        executables = [str(path) for path in EXES]
        if len(executables) == 1:
            executables = executables * 2
        counted = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=executables,
            steps=STEPS, shape=list(SHAPE), stage="worktree",
            test_shape=True, executor_env=EXECUTOR_ENV)
        self.assertEqual(counted["oracle_calls"], 1)
        events = counted["progress"]
        self.assertEqual(sum(item["phase"] == "conversion" for item in events), 1)
        self.assertEqual([item["detail"]["position"] for item in events
                          if item["phase"] == "oracle_step"], list(range(STEPS)))
        self.assertEqual(events[-1]["phase"], "done")
        report = counted["report"]
        self.assertTrue(report["pass"])
        self.assertGreater(len(report["executors"]), 1)
        for executable in report["executors"]:
            self.assertTrue(executable["pass"])
            modes = executable["modes"]
            self.assertEqual({mode["trace"] for mode in modes}, {0, 1})
            for mode in modes:
                self.assertTrue(mode["pass"])
                process = mode["process"]
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertTrue(process["completed"])
                for step_name, stage in mode["fields"].items():
                    for name, item in stage.items():
                        self.assertEqual(item["expected_sha256"],
                                         item["actual_sha256"],
                                         f"step {step_name}.{name}")
        # Ordinary and trace are the same execution core: the two formal
        # outputs agree, while only trace modes expose the twelve seams.
        baseline = report["executors"][0]["modes"][0]
        for executable in report["executors"]:
            for mode in executable["modes"]:
                for step_name in baseline["fields"]:
                    for name in ("hidden_bf16", "current_kv_bf16"):
                        self.assertEqual(
                            mode["fields"][step_name][name]["actual_sha256"],
                            baseline["fields"][step_name][name]["actual_sha256"],
                            f"{step_name}.{name}")
                    if mode["trace"]:
                        for name in TRACE_FIELDS:
                            self.assertIn(name, mode["fields"][step_name])
                    else:
                        for name in TRACE_FIELDS:
                            self.assertNotIn(name, mode["fields"][step_name])
        oracle = report["oracle"]
        self.assertEqual(oracle["compressor_calls"], STEPS)
        self.assertEqual(oracle["compressed_kv_calls"], STEPS // RATIO)
        self.assertEqual(oracle["attention_calls"], STEPS)

    def test_hidden_nan_class_is_limited_to_hidden_output(self):
        result = self.tool_call(
            "classify", shape=list(SHAPE), trace_fields=list(TRACE_FIELDS))
        self.assertEqual(result["hidden_nan"], "ok")
        self.assertEqual(result["hidden_nan_vs_inf"], "mismatch")
        self.assertEqual(result["current_nan"], "mismatch")
        self.assertEqual(result["inverse_nan"], "mismatch")

    def test_binding_payload_identity_is_raw_bytes_and_woa_conversion_independent(self):
        report = self.run_tool()
        records = binding_records(report)
        for name in TENSOR_ORDER:
            path, offset, length, _, _ = raw_offsets(self.checkpoint, name)
            raw = Path(path).read_bytes()[offset:offset + length]
            with self.subTest(name=name):
                self.assertEqual(len(raw), length)
                self.assertEqual(records[name]["payload"]["sha256"],
                                 _sha256(raw))
                self.assertEqual(records[name]["reads"][0]["sha256"],
                                 _sha256(raw))
        dim, q_rank, heads, head_dim, groups, o_rank, _, _ = SHAPE
        middle = groups * o_rank
        group_width = heads * head_dim // groups
        weight = self.truth[WOA_W]["payload"]
        scale = self.truth[WOA_S]["payload"]
        converted = convert_wo_a_bytes(self.truth, SHAPE)
        self.assertEqual(len(converted), middle * group_width * 2)
        conversion = report["conversion"]
        self.assertEqual(conversion["converted"]["sha256"], _sha256(converted))
        self.assertEqual(conversion["verification"]["elements"],
                         middle * group_width)
        self.assertTrue(conversion["verification"]["pass"])
        self.assertNotEqual(conversion["converted"]["sha256"],
                            _sha256(weight + scale))
        # Raw checkpoint payloads are unchanged after the run.
        for name in TENSOR_ORDER:
            path, offset, length, _, _ = raw_offsets(self.checkpoint, name)
            self.assertEqual(Path(path).read_bytes()[offset:offset + length],
                             self.truth[name]["payload"])

        # tool-v2 sequence: 16-byte P52SEQ01 header, u32 steps, u32 zero,
        # then steps*D little-endian BF16 tokens only.
        seq_path = self.root / "sequence.bin"
        seq = self.tool_call(
            "sequence", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE), steps=STEPS,
            path=str(seq_path))
        tokens = tuple(tuple(row) for row in seq["tokens"])
        expected_seq = sequence_bytes(tokens, STEPS)
        self.assertEqual(seq_path.read_bytes(), expected_seq)
        self.assertEqual(seq["sequence"]["bytes"], len(expected_seq))
        self.assertEqual(seq["sequence"]["sha256"], _sha256(expected_seq))
        self.assertEqual(seq["sequence"]["steps"], STEPS)
        self.assertEqual(expected_seq[:8], SEQ_MAGIC)
        self.assertEqual(int.from_bytes(expected_seq[8:12], "little"), STEPS)
        self.assertEqual(expected_seq[12:16], b"\0\0\0\0")

        # Convert descriptor carries the two raw wo_a rows; the run descriptor
        # carries the converted BF16 row under the same binding key.
        (self.root / "independent-woa.bf16").write_bytes(converted)
        desc = self.tool_call(
            "descriptor", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE), steps=STEPS,
            trace=1, converted=str(self.root / "independent-woa.bf16"),
            sequence=str(seq_path))
        conversion_text = desc["conversion"]
        descriptor = desc["descriptor"]
        convert_rows = [line.split()[1] for line in conversion_text.splitlines()
                        if line.startswith("row ")]
        run_rows = [line.split()[1] for line in descriptor.splitlines()
                    if line.startswith("row ")]
        self.assertEqual(tuple(convert_rows), CONVERT_DESCRIPTOR_ROWS)
        self.assertEqual(tuple(run_rows), RUN_DESCRIPTOR_ROWS)
        self.assertIn(f"row {SHORT[WOA_W]} bf16 ", descriptor)
        self.assertIn(f"row {SHORT[WOA_W]} f8e4m3 ", conversion_text)
        self.assertIn(f"row {SHORT[WOA_S]} f8e8m0 ", conversion_text)
        self.assertEqual(set(run_rows) | {SHORT[WOA_S]}, set(SHORT.values()))
        self.assertIn("sequence ", descriptor)
        self.assertEqual(desc["sequence"]["sha256"], _sha256(expected_seq))

    def test_report_captures_inputs_state_window_and_not_old_report(self):
        report = self.run_tool()
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], PLAN)
        self.assertEqual(report.get("layer", LAYER), LAYER)
        self.assertEqual(report["steps"], STEPS)
        self.assertEqual(len(binding_records(report)), len(TENSOR_ORDER))
        inputs = report.get("inputs", report.get("tokens"))
        self.assertEqual(len(inputs), STEPS)
        for position in range(STEPS):
            item = inputs[position] if isinstance(inputs, list) else inputs[str(position)]
            if isinstance(item, dict):
                self.assertEqual(item["position"], position)
                codes = _field(item["codes"], SHAPE[0]) if "codes" in item else None
                if codes is not None:
                    self.assertEqual(item["sha256"],
                                     _sha256(b"".join(
                                         value.to_bytes(2, "little")
                                         for value in codes)))
            else:
                codes = _field(item, SHAPE[0])
            if codes is not None:
                self.assertEqual(len(codes), SHAPE[0])
                self.assertTrue(all((value & 0x7F80) != 0x7F80
                                    for value in codes))
        state = report["initial_state"]
        if isinstance(state, dict):
            self.assertEqual(state["next_position"], 0)
            pending_kv, pending_score = state["pending_kv"], state["pending_score"]
        else:
            self.assertEqual(state[0], 0)
            pending_kv, pending_score = state[1], state[2]
        self.assertEqual(len(_field(pending_kv, SHAPE[3])), SHAPE[3])
        self.assertEqual(len(_field(pending_score, SHAPE[3])), SHAPE[3])
        window = report["evidence_window"]
        self.assertTrue(window["stable"])
        self.assertEqual(window["initial"], window["start"])
        self.assertEqual(window["start"], window["end"])
        self.assertEqual(window["start"]["sources"], window["end"]["sources"])
        self.assertIn("checkpoint", window["start"])
        self.assertGreater(len(report["processes"]), 0)
        for process in report["processes"]:
            self.assertIn("returncode", process)
            self.assertIn("stdout", process)
            self.assertIn("stderr", process)
        artifacts = report["working_artifacts"]
        self.assertTrue(artifacts["removed_after_run"])
        self.assertFalse(Path(artifacts["directory"]).exists())
        self.assertFalse(any(key in report for key in
                             ("old_report", "previous_report", "concatenated")))

    # ------------------------------------------------ harness faults
    def test_protocol_tampering_is_harness_only_not_arithmetic(self):
        """Mutations below corrupt executor text only; no numeric claim is made."""
        transforms = {
            "drop-last": "lines = lines[:-1]",
            "duplicate-last": "lines = lines + [lines[-1]]",
            "extra-line": "lines = lines + [b'garbage']",
            "header": "lines[0] = b'BAD' + lines[0][3:]",
            "hex": (
                "import re\n"
                "last = lines[-1]\n"
                "match = re.search(rb'[0-9a-f]{4}', last)\n"
                "if match:\n"
                "    token = match.group(0)\n"
                "    replacement = b'0000' if token != b'0000' else b'0001'\n"
                "    last = last[:match.start()] + replacement + "
                "last[match.end():]\n"
                "lines[-1] = last"),
            "missing-field": (
                "import re\n"
                "last = lines[-1]\n"
                "last = re.sub(rb' ; [a-z_]+=[^ ;]*', b'', last, count=1)\n"
                "lines[-1] = last"),
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                failure = self.assert_failure(
                    {"protocol", "mismatch", "descriptor", "executor"},
                    self.run_tool, executables=[path])
                process = failure.report["processes"][-1]
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")
                self.assertIn("stdout", process)
                self.assertIn("stderr", process)

    def test_executor_faults_store_raw_returncode_stdout_and_stderr(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; printf 'full-error' >&2; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
            "partial": "#!/bin/sh\nprintf 'P52SEQ01'\n",
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                failure = self.assert_failure(
                    {"executor", "protocol", "io", "mismatch", "conversion",
                     "conversion_mismatch"},
                    self.run_tool, executables=[path])
                self.assertFalse(failure.report["pass"])
                process = failure.report["processes"][-1]
                self.assertIn("returncode", process)
                self.assertIn("stdout", process)
                self.assertIn("stderr", process)
        self.assert_failure({"conversion"}, self.run_tool,
                            executables=[self.root / "empty"])
        path = self.fake_forward(
            "stderr-success",
            after="sys.stderr.write('runtime error: signed integer overflow\\n')")
        failure = self.assert_failure({"executor"}, self.run_tool,
                                      executables=[path])
        process = failure.report["processes"][-1]
        self.assertEqual(process["returncode"], 0)
        self.assertEqual(process["failure"], "stderr")
        self.assertIn("runtime error:", process["stderr"])

        # A converter that exits zero but changes the verified payload must be
        # rejected before the oracle can reuse the same bytes on both sides.
        drift = self.root / "converted-drift"
        drift.write_text(
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            f"base = {str(Path(EXE).absolute())!r}\n"
            "process = subprocess.run([base, *sys.argv[1:]], "
            "capture_output=True, env={**os.environ, "
            f"**{EXECUTOR_ENV.get(str(Path(EXE).absolute()), {})!r}}})\n"
            "if process.returncode or process.stderr:\n"
            "    sys.stderr.buffer.write(process.stderr)\n"
            "    sys.exit(process.returncode or 1)\n"
            "if sys.argv[1:2] == ['convert-woa']:\n"
            "    descriptor = sys.argv[sys.argv.index('--descriptor') + 1]\n"
            "    for line in open(descriptor, encoding='utf-8'):\n"
            "        if line.startswith('output '):\n"
            "            target = bytes.fromhex(line.split()[1]).decode()\n"
            "            with open(target, 'ab') as handle:\n"
            "                handle.write(b'\\x00\\x00')\n"
            "            break\n"
            "sys.stdout.buffer.write(process.stdout)\n")
        drift.chmod(0o755)
        failure = self.assert_failure(
            {"conversion", "conversion_mismatch", "identity"},
            self.run_tool, executables=[drift])
        process = failure.report["processes"][-1]
        self.assertEqual(process["returncode"], 0)
        self.assertIn("stdout", process)
        for name, stdout, stderr, status in (
                ("bad-exit", bytes.fromhex("ff"), bytes.fromhex("fe"), 7),
                ("bad-stdout", bytes.fromhex("ff"), b"", 0),
                ("bad-stderr", b"", bytes.fromhex("fe"), 0)):
            with self.subTest(case=name):
                path = self.root / name
                path.write_text(
                    f"#!{sys.executable}\nimport os\n"
                    f"os.write(1, {stdout!r})\nos.write(2, {stderr!r})\n"
                    f"raise SystemExit({status})\n")
                path.chmod(0o755)
                failure = self.assert_failure(
                    {"executor", "protocol"}, self.run_tool,
                    executables=[path])
                process = failure.report["processes"][-1]
                self.assertEqual(process["returncode"], status)
                self.assertEqual(process["stdout_hex"], stdout.hex())
                self.assertEqual(process["stderr_hex"], stderr.hex())
        self.assert_failure({"argument", "io"}, self.run_tool, executables=[])
        self.assert_failure({"io", "argument"}, self.run_tool,
                            executables=[self.root / "missing-executor"])

    def test_report_target_runner_controls_and_synthetic_not_formal(self):
        report = self.run_tool()
        self.assertNotEqual(report["evidence_class"], "formal_clean")
        self.assertIn(report["evidence_class"].lower(),
                      {"synthetic_nonformal", "stage_worktree_nonformal"})
        self.assertFalse(report.get("real_model_activation", False))

        script = str(Path(__file__).resolve())
        exe = self.root / "runner-exe"
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        helped = subprocess.run([sys.executable, script, "--help"],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(helped.returncode, 0, helped.stderr)
        for forbidden in ("--allow-dirty", "--test-shape", "--control"):
            self.assertNotIn(forbidden, helped.stdout)
        existing = self.root / "exists.json"
        existing.write_text("keep")
        inside = self.checkpoint / "report.json"
        for target in (existing, inside):
            process = subprocess.run(
                [sys.executable, str(TOOL), str(self.checkpoint),
                 "--exe", str(exe), "--reference", str(self.reference),
                 "--json", str(target)],
                capture_output=True, text=True, timeout=120)
            with self.subTest(target=target):
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertIn("already exists" if target == existing
                              else "inside checkpoint", process.stderr)
        self.assertEqual(existing.read_text(), "keep")
        self.assertFalse(inside.exists())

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
    suite = loader.loadTestsFromTestCase(CompressedAttentionCheckpointTests)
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


EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
EXECUTOR_ENV = {}
EXE = None


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, EXECUTOR_ENV, EXE
    parser = argparse.ArgumentParser(
        description="P0052 layer.2 compressed-attention checkpoint parity")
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
