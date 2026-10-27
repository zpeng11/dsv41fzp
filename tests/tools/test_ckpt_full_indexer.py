#!/usr/bin/env python3
"""P0051 layer.2 Full-indexer checkpoint binding, snaphot and pipeline parity.

Run after ``df_full_indexer_ckpt_exec`` is built::

    python3 tests/tools/test_ckpt_full_indexer.py --exe <executor>
    python3 tests/tools/test_ckpt_full_indexer.py --exe <a> --exe <b>
    python3 tests/tools/test_ckpt_full_indexer.py --exe <a> \\
        --asan-exe <a> --asan-preload <libasan.so>

The fixture is an independently written synthetic checkpoint containing the
eleven layer.2 tensors plus layer.0 same-shape decoys, a same-payload E8M0
decoy scale and wrong-suffix decoys.  Safetensors headers, raw payload bytes,
offsets, dtypes, exact BF16 widening and every expected value are derived in
this file or from the accepted upstream references; the tool and its selector
are never used to construct an expectation.

The expected query is built by actually plumbing the accepted components:
Compressor state -> completed latent -> compressed-KV index rows (history) and
wq_a -> q_norm (qr), then the Full-indexer reference at the final position.  A
single fresh reference serves ordinary/trace and every ``--exe``; no old report
is concatenated.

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

# The parent may import the reference freely.  The tool itself must not be
# imported here: its fresh-source gate rejects preloaded numeric dependencies.
from ref import compressor as ref_compressor  # noqa: E402
from ref import compressed_kv as ref_compressed_kv  # noqa: E402
from ref import fp8_linear as ref_fp8_linear  # noqa: E402
from ref import full_indexer as ref_full_indexer  # noqa: E402
from ref import mhc as ref_mhc  # noqa: E402

TOOL = ROOT / "tools" / "ckpt_full_indexer.py"
PLAN = "P0051"
PROTOCOL = "full-indexer-ckpt-v1"
LAYER = 2
PROGRAM = "full_indexer_ckpt_exec"

# (D, L, I, R, H): hidden, compressor head dim, index head dim, q_lora rank,
# index heads.  Model values are cited by docs/MODEL.md §1; the small shape is
# the same computation core with D and R multiples of 32.
MODEL_SHAPE = (5120, 512, 128, 1280, 32)
SHAPE = (32, 96, 64, 32, 2)
ALT_SHAPE = (32, 128, 96, 32, 2)
D, L, I, R, H = SHAPE
STEPS = 5
MULTI_STEPS = 6
MARKER = "P0051_FULL_INDEXER_CKPT_CASES"

COMPRESSOR = "layers.2.attn.compressor"
INDEXER = "layers.2.attn.indexer"
ATTN = "layers.2.attn"

WKV = f"{COMPRESSOR}.wkv.weight"
WGATE = f"{COMPRESSOR}.wgate.weight"
CNORM = f"{COMPRESSOR}.norm.weight"
WK = f"{INDEXER}.wk.weight"
KNORM = f"{INDEXER}.k_norm.weight"
WQA_W = f"{ATTN}.wq_a.weight"
WQA_S = f"{ATTN}.wq_a.scale"
QNORM = f"{ATTN}.q_norm.weight"
WQB_W = f"{INDEXER}.wq_b.weight"
WQB_S = f"{INDEXER}.wq_b.scale"
WPROJ = f"{INDEXER}.weights_proj.weight"

TENSOR_ORDER = (WKV, WGATE, CNORM, WK, KNORM,
                WQA_W, WQA_S, QNORM, WQB_W, WQB_S, WPROJ)
SHORT = {WKV: "wkv", WGATE: "wgate", CNORM: "norm", WK: "wk",
         KNORM: "knorm", WQA_W: "wqa_weight", WQA_S: "wqa_scale",
         QNORM: "qnorm", WQB_W: "wqb_weight", WQB_S: "wqb_scale",
         WPROJ: "wproj"}
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)

# Storage dtypes exactly as the checkpoint spells them, and the executor's
# lower-case wire tokens.  The middleware is checked by the tool; the executor
# only receives the three tokens below.
STORAGE = {WKV: "BF16", WGATE: "BF16", CNORM: "BF16", WK: "BF16",
           KNORM: "BF16", WQA_W: "F8_E4M3", WQA_S: "F8_E8M0",
           QNORM: "BF16", WQB_W: "F8_E4M3", WQB_S: "F8_E8M0",
           WPROJ: "BF16"}
WIRE_DTYPE = {"BF16": "bf16", "F8_E4M3": "f8_e4m3", "F8_E8M0": "f8_e8m0"}

# One little-endian code sequence per element.  BF16 anchors are finite,
# non-zero and include both zero signs; E4M3 anchors exclude the NaN codes.
VALID_BF16 = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
    0x0000, 0x8000, 0x4000, 0xC000,
)
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0x48,
             0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xBC, 0xC0, 0xC8)
E8M0_CODES = (125, 126, 127, 128)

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
    from tools import ckpt_full_indexer as tool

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
            if name == "tools.ckpt_full_indexer" or name.startswith("ref."))}
    elif action == "module_identities":
        result = {"ok": True, "modules": identities()}
    elif action == "module_drift":
        tool.base.__spec__ = None
        identities()
        result = {"ok": True}
    elif action == "layout":
        result = {"ok": True, "layout": tool.expected_layout(shape)}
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
    elif action == "run":
        if request.get("binding_drift"):
            from dataclasses import replace
            original_load = tool.load_bindings
            def changed_load(*args, **kwargs):
                binding = original_load(*args, **kwargs)
                tensors = dict(binding.tensors)
                first = next(iter(tensors))
                tensors[first] = replace(
                    tensors[first], offset=tensors[first].offset + 2)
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
    elif action == "dirty_gate":
        tool._check_clean(False, {"git": {"dirty": True}}, "control")
        tool._check_clean(True, {"git": {"dirty": True}}, "control")
        result = {"ok": True}
    elif action == "source_drift":
        original = tool._SELF_SHA256
        try:
            tool._SELF_SHA256 = "0" * 64
            tool._source_records()
        finally:
            tool._SELF_SHA256 = original
        result = {"ok": True}
    elif action == "run_counted":
        calls = []
        original_oracle = tool.oracle_steps

        def counted_oracle(*args, **kwargs):
            observed = original_oracle(*args, **kwargs)
            calls.append(observed)
            return observed

        tool.oracle_steps = counted_oracle
        extra = {}
        if request.get("executor_env"):
            extra["executor_env"] = request["executor_env"]
        report = tool.run(
            checkpoint, request["executables"], reference,
            steps=request["steps"], stage=request["stage"], shape=shape,
            test_shape=request["test_shape"], **extra)
        result = {"ok": True, "report": report, "oracle_calls": len(calls),
                  "observed": calls[-1] if calls else None}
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
# Independent fixture: shapes, raw bytes, safetensors layout and truth.
# --------------------------------------------------------------------------- #

def _product(shape):
    return math.prod(shape)


def layout(shape=SHAPE):
    """Exact eleven-tensor layout for (D, L, I, R, H) with model storage dtypes."""
    dim, head, index, q_rank, heads = shape
    return {
        WKV: (STORAGE[WKV], (head, dim)),
        WGATE: (STORAGE[WGATE], (head, dim)),
        CNORM: (STORAGE[CNORM], (head,)),
        WK: (STORAGE[WK], (index, head)),
        KNORM: (STORAGE[KNORM], (index,)),
        WQA_W: (STORAGE[WQA_W], (q_rank, dim)),
        WQA_S: (STORAGE[WQA_S], (q_rank // 32, dim // 32)),
        QNORM: (STORAGE[QNORM], (q_rank,)),
        WQB_W: (STORAGE[WQB_W], (heads * index, q_rank)),
        WQB_S: (STORAGE[WQB_S], (heads * index // 32, q_rank // 32)),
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


def _values(payload):
    return tuple(int.from_bytes(payload[index:index + 2], "little")
                 for index in range(0, len(payload), 2))


def _byte_values(payload):
    return tuple(payload)


def _widened(payload):
    return b"".join((value << 16).to_bytes(4, "little") for value in _values(payload))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _decoy_names(shape):
    """Same-shape layer.0 decoys plus wrong-suffix noise; names never match layer.2."""
    dim, head, index, q_rank, heads = shape
    return (
        ("layers.0.attn.compressor.wkv.weight", "BF16", (head, dim), 17),
        ("layers.0.attn.compressor.wgate.weight", "BF16", (head, dim), 23),
        ("layers.0.attn.compressor.norm.weight", "BF16", (head,), 29),
        ("layers.0.attn.indexer.wk.weight", "BF16", (index, head), 31),
        ("layers.0.attn.indexer.k_norm.weight", "BF16", (index,), 37),
        ("layers.0.attn.wq_a.weight", "F8_E4M3", (q_rank, dim), 41),
        ("layers.0.attn.wq_a.scale", "F8_E8M0",
         (q_rank // 32, dim // 32), 43),
        ("layers.0.attn.q_norm.weight", "BF16", (q_rank,), 47),
        ("layers.0.attn.indexer.wq_b.weight", "F8_E4M3",
         (heads * index, q_rank), 53),
        ("layers.0.attn.indexer.weights_proj.weight", "BF16",
         (heads, dim), 59),
        ("layers.20.attn.indexer.wq_b.weight", "F8_E4M3",
         (heads * index, q_rank), 61),
        (f"{INDEXER}.wk.bias", "BF16", (index, head), 67),
        (f"{ATTN}.wq_a.bias", "BF16", (q_rank,), 71),
        (f"{INDEXER}.weights_proj.bias", "BF16", (heads,), 73),
    )


def _config(shape):
    dim, head, index, q_rank, heads = shape
    return {
        "vocab_size": 16, "dim": dim, "head_dim": head, "n_layers": 4,
        "n_mtp_layers": 0, "n_heads": 2, "n_routed_experts": 2,
        "n_shared_experts": 1, "n_activated_experts": 1, "moe_inter_dim": 8,
        "q_lora_rank": q_rank, "rope_head_dim": 64, "o_groups": 2,
        "o_lora_rank": 8, "kv_source_layers": [2], "index_source_layers": [2],
        "compress_ratios": [0, 2, 2, 2], "hc_mult": 1,
        "index_n_heads": heads, "index_head_dim": index,
        "engram_layer_ids": [], "engram_num_embeddings": [],
        "engram_max_ngram_size": 1, "engram_n_heads": 1, "engram_head_dim": 1,
        "dspark_block_size": 0, "dspark_target_layer_ids": [],
        "dspark_markov_rank": 1, "dspark_n_routed_experts": 0,
        "vision_n_layers": 0, "vision_dim": 1, "vision_inter_dim": 1,
        "vision_patch_size": 1, "vision_downsample_ratio": 1,
        "dtype": "bf16", "expert_dtype": "bf16",
    }


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_role=None,
                     index_mutate=None, decoy_payload=False):
    """Write an independent minimal checkpoint and return (ckpt, ref, truth)."""
    root = Path(root)
    reference = root / "reference"
    checkpoint = root / "ckpt"
    config = json.dumps(_config(shape))
    for base in (reference, checkpoint):
        (base / "inference").mkdir(parents=True, exist_ok=True)
        (base / "config.json").write_text(config)
        (base / "inference" / "config.json").write_text(config)

    tensors = layout(shape)
    entries = {}
    for name, dtype, dims, seed in _decoy_names(shape):
        entries[name] = {"dtype": dtype, "shape": dims,
                         "payload": payload_for(dtype, dims, seed)}
    entries.update({
        name: {"dtype": STORAGE[name], "shape": tensors[name][1],
               "payload": payload_for(STORAGE[name], tensors[name][1],
                                      101 + 53 * index)}
        for index, name in enumerate(TENSOR_ORDER)})
    if decoy_payload:
        # A layer.0 E8M0 scale with exactly the selected payload: selection must
        # be by name, never by payload identity.
        entries["layers.0.attn.indexer.wq_b.scale"] = {
            "dtype": STORAGE[WQB_S], "shape": tensors[WQB_S][1],
            "payload": entries[WQB_S]["payload"]}
    if mutate is not None:
        entries = mutate(entries)
        if entries is None:
            raise AssertionError("fixture mutation must return entries")

    ordered = [name for name in entries if name not in TENSOR_ORDER]
    ordered += [name for name in entries if name in TENSOR_ORDER]
    # Each shard's bytes are packed from a multiple-of-8 data start.  An odd
    # payload must therefore be the last tensor of its shard, so every later
    # BF16 tensor (and every following shard) starts two-byte aligned.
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
        raw += b" " * ((-len(raw)) % 8)  # safetensors aligns the JSON header.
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

    if truncate_role is not None:
        path = truth[truncate_role]["shard"]
        raw = path.read_bytes()
        header_length = int.from_bytes(raw[:8], "little")
        path.write_bytes(raw[:8 + header_length])
    return checkpoint, reference, truth


def raw_offsets(checkpoint, name):
    """Independent index and shard-header parse: path, absolute offset, length."""
    index = json.loads(
        (Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = Path(checkpoint) / index["weight_map"][name]
    blob = shard.read_bytes()
    header_length = int.from_bytes(blob[:8], "little")
    entry = json.loads(blob[8:8 + header_length])[name]
    begin, end = entry["data_offsets"]
    return (str(shard.absolute()), 8 + header_length + begin, end - begin)


# --------------------------------------------------------------------------- #
# Independent expected pipeline from the accepted upstream references.
# --------------------------------------------------------------------------- #

def _compressor_params(truth):
    return ref_compressor.CompressorParams(
        _values(truth[WKV]["payload"]),
        _values(truth[WGATE]["payload"]),
        _values(truth[CNORM]["payload"]))


def _compressed_params(truth):
    return ref_compressed_kv.CompressedKvParams(
        _values(truth[WK]["payload"]),
        _values(truth[KNORM]["payload"]))


def _wq_a_matrix(truth, shape):
    dim, _, _, q_rank, _ = shape
    return ref_fp8_linear.FP8Matrix(
        q_rank, dim, _byte_values(truth[WQA_W]["payload"]),
        _byte_values(truth[WQA_S]["payload"]))


def _wq_b_matrix(truth, shape):
    _, _, index, q_rank, heads = shape
    return ref_fp8_linear.FP8Matrix(
        heads * index, q_rank, _byte_values(truth[WQB_W]["payload"]),
        _byte_values(truth[WQB_S]["payload"]))


def _weights_proj(truth):
    return _values(truth[WPROJ]["payload"])


def _compressor_step(token, position, state, params, shape, observe=False):
    dim, head, _, _, _ = shape
    if tuple(shape) == MODEL_SHAPE:
        if observe:
            return ref_compressor.trace_compressor_step(
                token, position, state, params)
        return ref_compressor.compressor_step(
            token, position, state, params)
    return ref_compressor._compressor_step(
        token, position, state, params, dim=dim, head_dim=head,
        observe=observe)


def _compressed_row(latent, position, params, shape):
    _, head, index, _, _ = shape
    if tuple(shape) == MODEL_SHAPE:
        return ref_compressed_kv.compressed_kv(latent, position, params)
    return ref_compressed_kv._compressed_kv(
        latent, position, params, head_dim=head, index_head_dim=index)


def reference_pipeline(tokens, truth, shape=SHAPE, trace=False):
    """One actual upstream pipeline; the same result is reused by all calls."""
    dim, head, index, q_rank, heads = shape
    compressor_params = _compressor_params(truth)
    compressed_params = _compressed_params(truth)
    state = ref_compressor.CompressorState(0, (0,) * head, (0,) * head)
    history_packed, history_scales = [], []
    steps = []
    for position, token in enumerate(tokens):
        output = _compressor_step(token, position, state, compressor_params,
                                  shape)
        state = output.state
        completed = output.latent_bf16 is not None
        record = {
            "position": position, "next": state.next_position,
            "completed": completed, "rows": (position + 1) // 2,
            "pending_kv": tuple(state.pending_kv_bits),
            "pending_score": tuple(state.pending_score_bits),
            "latent": None,
        }
        if completed:
            row = _compressed_row(output.latent_bf16, position,
                                  compressed_params, shape)
            history_packed.extend(row.index_packed)
            history_scales.extend(row.index_scales)
            record.update({
                "start": row.location.group_start_position,
                "slot": row.location.cache_slot,
                "latent": tuple(output.latent_bf16),
                "main_packed": tuple(row.main_packed),
                "main_scales": tuple(row.main_scales),
                "index_packed": tuple(row.index_packed),
                "index_scales": tuple(row.index_scales),
            })
        steps.append(record)

        # The compressor's actual returned state is carried forward; nothing is
        # recomputed from an expected substitution.

    query_position = len(tokens) - 1
    x = tuple(tokens[query_position])
    projected = ref_fp8_linear.fp8_linear(x, _wq_a_matrix(truth, shape))
    qr = ref_mhc.rms_norm(projected, _values(truth[QNORM]["payload"]))
    params = ref_full_indexer.FullIndexerParams(
        _wq_b_matrix(truth, shape), _weights_proj(truth))
    history = ref_full_indexer.FullIndexerHistory(
        tuple(history_packed), tuple(history_scales))
    if tuple(shape) == MODEL_SHAPE:
        if trace:
            observed = ref_full_indexer.trace_full_indexer(
                x, qr, query_position, history, params)
            output = observed.output
        else:
            output = ref_full_indexer.full_indexer(
                x, qr, query_position, history, params)
            observed = None
    else:
        observed = ref_full_indexer._full_indexer(
            x, qr, query_position, history, params, dim=dim,
            q_rank=q_rank, heads=heads, index_head_dim=index,
            observe=trace)
        output = observed.output if trace else observed
    query = {"position": query_position, "rows": len(history_packed) // (index // 2),
             "qr_bf16": tuple(qr),
             "history_packed": tuple(history_packed),
             "history_scales": tuple(history_scales),
             "n": len(output), "selected": tuple(output)}
    if trace:
        query.update({
            "q_projected_bf16": tuple(observed.q_projected_bf16),
            "q_rotated_bf16": tuple(observed.q_rotated_bf16),
            "q_packed": tuple(observed.q_packed),
            "q_scales": tuple(observed.q_scales),
            "weights_projected_bf16": tuple(observed.weights_projected_bf16),
            "weights_scaled_bf16": tuple(observed.weights_scaled_bf16),
            "score_bf16": tuple(observed.score_bf16),
        })
    return {"steps": steps, "query": query,
            "history": (tuple(history_packed), tuple(history_scales))}


# --------------------------------------------------------------------------- #
# Strict executor response parsing (unified full-indexer-ckpt-v1 wire).
# --------------------------------------------------------------------------- #

FIELD_WIDTH = {
    "selected": 8, "qr_bf16": 4, "history_packed": 2, "history_scales": 2,
    "q_projected_bf16": 4, "q_rotated_bf16": 4, "q_packed": 2,
    "q_scales": 2, "weights_projected_bf16": 4, "weights_scaled_bf16": 4,
    "score_bf16": 4, "pending_kv": 8, "pending_score": 8, "latent": 4,
    "main_packed": 2, "main_scales": 2, "index_packed": 2, "index_scales": 2,
}
_ECHO = re.compile(
    rf"{re.escape(PROTOCOL)} tensor key=(\S+) name=(\S+) "
    rf"dtype=(bf16|f8_e4m3|f8_e8m0) file=(\d+) offset=(\d+) length=(\d+)")
_STEP = re.compile(
    rf"{re.escape(PROTOCOL)} step=(\d+) next=(\d+) completed=([01]) "
    rf"rows=(\d+)(.*)")
_QUERY = re.compile(
    rf"{re.escape(PROTOCOL)} query=(\d+) rows=(\d+) n=(\d+)(.*)")
_HEAD = re.compile(
    rf"{re.escape(PROTOCOL)} request layer=(\d+) test=([01]) d=(\d+) l=(\d+) "
    rf"i=(\d+) r=(\d+) h=(\d+) steps=(\d+) trace=([01])")
_HEX = re.compile(r"[0-9a-f]*")


def _pairs(tokens, context):
    fields = {}
    for token in tokens:
        if token.count("=") != 1:
            raise AssertionError(f"{context}: malformed field {token!r}")
        name, value = token.split("=", 1)
        if not name or name in fields:
            raise AssertionError(f"{context}: duplicate or empty field {name!r}")
        fields[name] = value
    return fields


def _decode(value, name, count, context):
    digits = FIELD_WIDTH[name]
    if len(value) != count * digits or _HEX.fullmatch(value) is None:
        raise AssertionError(
            f"{context}.{name}: expected {count} {digits}-digit hex tokens")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def _segments(rest, context):
    chunks = [chunk.strip() for chunk in rest.split(";")]
    return _pairs([chunk for chunk in chunks if chunk], context)


def parse_executor_response(text, steps, trace, shape, test_shape):
    """Parse the unified executor response without using the tool."""
    dim, head, index, q_rank, heads = shape
    lines = text.splitlines()
    if len(lines) != 2 + len(TENSOR_ORDER) + steps:
        raise AssertionError(
            f"response line count {len(lines)} != "
            f"{2 + len(TENSOR_ORDER) + steps}: {text!r}")

    header = _HEAD.fullmatch(lines[0])
    if header is None:
        raise AssertionError(f"bad response header: {lines[0]!r}")
    layer, test, got_d, got_l, got_i, got_r, got_h, got_steps, got_trace = \
        (int(value) for value in header.groups())
    if (layer, test, got_d, got_l, got_i, got_r, got_h, got_steps,
            got_trace) != (LAYER, int(bool(test_shape)), dim, head, index,
                           q_rank, heads, steps, int(bool(trace))):
        raise AssertionError(f"response header mismatch: {lines[0]!r}")

    echoes = {}
    for line in lines[1:1 + len(TENSOR_ORDER)]:
        match = _ECHO.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad descriptor echo: {line!r}")
        key, name, dtype, file, offset, length = match.groups()
        if key in echoes:
            raise AssertionError(f"duplicate descriptor echo: {key}")
        echoes[key] = {"name": name, "dtype": dtype, "file": int(file),
                       "offset": int(offset), "length": int(length)}
    if tuple(echoes) != SHORT_ORDER:
        raise AssertionError(
            f"descriptor echo order {tuple(echoes)} != {list(SHORT_ORDER)}")

    completed_slots = 0
    parsed_steps = []
    for position, line in enumerate(
            lines[1 + len(TENSOR_ORDER):1 + len(TENSOR_ORDER) + steps]):
        match = _STEP.fullmatch(line)
        if match is None:
            raise AssertionError(f"bad step line: {line!r}")
        step, nxt, completed, rows, rest = match.groups()
        if int(step) != position or int(nxt) != position + 1:
            raise AssertionError(f"non-contiguous step progression: {line!r}")
        if int(rows) != (position + 1) // 2:
            raise AssertionError(f"step {position}: wrong cumulative rows")
        completed = int(completed)
        if completed != int(position % 2 == 1):
            raise AssertionError(f"wrong completion phase: {line!r}")
        meta_text, separator, payload_text = rest.partition(" ; ")
        if not separator:
            raise AssertionError(f"step {position}: missing payload separator")
        expected_meta = {"start", "slot"} if completed else set()
        meta = _pairs(meta_text.split(), f"step{position} metadata")
        if set(meta) != expected_meta:
            raise AssertionError(
                f"step {position} metadata {sorted(meta)} != "
                f"{sorted(expected_meta)}")
        fields = _pairs(
            [chunk.strip() for chunk in payload_text.split(";") if chunk.strip()],
            f"step{position}")
        required = {"pending_kv", "pending_score"}
        if completed:
            required |= {"latent", "main_packed", "main_scales",
                         "index_packed", "index_scales"}
        if set(fields) != required:
            raise AssertionError(
                f"step {position} fields {sorted(fields)} != {sorted(required)}")
        record = {"position": position, "next": int(nxt),
                  "completed": bool(completed), "rows": int(rows)}
        for name in required:
            record[name] = _decode(fields[name], name,
                                   {"pending_kv": head, "pending_score": head,
                                    "latent": head, "main_packed": head // 2,
                                    "main_scales": head // 16,
                                    "index_packed": index // 2,
                                    "index_scales": index // 32}[name],
                                   f"step{position}")
        if completed:
            if int(meta["start"]) != position - 1:
                raise AssertionError(f"step {position}: wrong group start")
            if int(meta["slot"]) != completed_slots:
                raise AssertionError(f"step {position}: wrong cache slot")
            record["start"], record["slot"] = int(meta["start"]), int(meta["slot"])
            completed_slots += 1
        parsed_steps.append(record)

    match = _QUERY.fullmatch(lines[-1])
    if match is None:
        raise AssertionError(f"bad query line: {lines[-1]!r}")
    query_position, rows, n, rest = match.groups()
    query_position, rows, n = int(query_position), int(rows), int(n)
    if query_position != steps - 1:
        raise AssertionError(f"query position {query_position} != {steps - 1}")
    if rows != (query_position + 1) // 2:
        raise AssertionError(f"query rows {rows} != derived history rows")
    if n != min(512, rows):
        raise AssertionError(f"query n {n} != min(top-k, rows)")
    fields = _segments(rest, "query")
    required = {"qr_bf16", "history_packed", "history_scales", "selected"}
    if trace:
        required |= {"q_projected_bf16", "q_rotated_bf16", "q_packed",
                     "q_scales", "weights_projected_bf16",
                     "weights_scaled_bf16", "score_bf16"}
    if set(fields) != required:
        raise AssertionError(
            f"query fields {sorted(fields)} != {sorted(required)}")
    counts = {"qr_bf16": q_rank, "history_packed": rows * index // 2,
              "history_scales": rows * index // 32, "selected": n,
              "q_projected_bf16": heads * index,
              "q_rotated_bf16": heads * index, "q_packed": heads * index // 2,
              "q_scales": heads * index // 32, "weights_projected_bf16": heads,
              "weights_scaled_bf16": heads, "score_bf16": rows}
    query = {"position": query_position, "rows": rows, "n": n}
    for name in required:
        query[name] = _decode(fields[name], name, counts[name], "query")
    return {"header": {"test": test, "trace": got_trace},
            "echoes": echoes, "steps": parsed_steps, "query": query}


# --------------------------------------------------------------------------- #
# Test case.
# --------------------------------------------------------------------------- #

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
EXECUTOR_ENV = {}
EXE = None


class FullIndexerCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint, self.reference, self.truth = build_checkpoint(
            self.root / "base", decoy_payload=True)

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
                 steps=STEPS, stage="worktree", shape=SHAPE, test_shape=True,
                 executor_env=None, **kwargs):
        environment = EXECUTOR_ENV if executor_env is None else executor_env
        return self.tool_call(
            "run",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            executables=([str(EXE)] if executables is None
                         else [str(item) for item in executables]),
            steps=steps, stage=stage, shape=list(shape),
            test_shape=test_shape, executor_env=environment, **kwargs)["report"]

    def load(self, checkpoint=None, reference=None, shape=SHAPE):
        return self.tool_call(
            "load_bindings",
            checkpoint=str(self.checkpoint if checkpoint is None else checkpoint),
            reference=str(self.reference if reference is None else reference),
            shape=list(shape))

    def tokens_for(self, steps):
        return tuple(tuple(row) for row in self.tool_call(
            "input_tokens", shape=list(SHAPE), steps=steps)["tokens"])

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
        tokens = self.tokens_for(STEPS) if tokens is None else tokens
        process = self.invoke(self.request_for(
            tokens, trace, shape, test_shape, checkpoint, reference))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stderr, "")
        return parse_executor_response(process.stdout, len(tokens), trace,
                                       shape, test_shape)

    def assert_chain(self, result, expected, trace):
        self.assertEqual(len(result["steps"]), len(expected["steps"]))
        for actual, want in zip(result["steps"], expected["steps"]):
            with self.subTest(step=want["position"], trace=trace):
                self.assertEqual(actual["position"], want["position"])
                self.assertEqual(actual["next"], want["next"])
                self.assertEqual(actual["completed"], want["completed"])
                self.assertEqual(actual["rows"], want["rows"])
                self.assertEqual(actual["pending_kv"], want["pending_kv"])
                self.assertEqual(actual["pending_score"], want["pending_score"])
                if want["completed"]:
                    self.assertEqual(actual["start"], want["start"])
                    self.assertEqual(actual["slot"], want["slot"])
                    self.assertEqual(actual["latent"], want["latent"])
                    for name in ("main_packed", "main_scales", "index_packed",
                                 "index_scales"):
                        self.assertEqual(actual[name], want[name], name)
                else:
                    for name in ("latent", "main_packed", "main_scales",
                                 "index_packed", "index_scales"):
                        self.assertNotIn(name, actual)
        query, want_query = result["query"], expected["query"]
        self.assertEqual(query["position"], want_query["position"])
        self.assertEqual(query["rows"], want_query["rows"])
        self.assertEqual(query["n"], want_query["n"])
        self.assertEqual(query["qr_bf16"], want_query["qr_bf16"])
        self.assertEqual(query["history_packed"], want_query["history_packed"])
        self.assertEqual(query["history_scales"], want_query["history_scales"])
        self.assertEqual(query["selected"], want_query["selected"])
        for name in ("q_projected_bf16", "q_rotated_bf16", "q_packed",
                     "q_scales", "weights_projected_bf16",
                     "weights_scaled_bf16", "score_bf16"):
            if trace:
                self.assertEqual(query[name], want_query[name], name)
            else:
                self.assertNotIn(name, query)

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
        self.assertTrue(process.stderr.startswith(f"{PROGRAM}: "), process.stderr)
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
            if len(parts) == 6 and parts[0] == key:
                parts[position] = str(value)
                lines[index] = " ".join(parts)
                return "\n".join(lines) + "\n"
        self.fail(f"no descriptor line for {key}")

    # ------------------------------------------------ fixture / binding
    def test_fixture_binds_exactly_eleven_layer2_tensors(self):
        report = self.run_tool()
        self.assertTrue(report["pass"])
        records = report["binding"]
        self.assertEqual(set(records), set(SHORT_ORDER))
        for name in TENSOR_ORDER:
            short = SHORT[name]
            entry = self.truth[name]
            record = records[short]
            path, offset, length = raw_offsets(self.checkpoint, name)
            self.assertEqual(record["name"], name)
            self.assertEqual(record["path"], path)
            self.assertEqual(record["offset"], offset, name)
            self.assertEqual(record["length"], length, name)
            self.assertEqual(record["dtype"], STORAGE[name], name)
            self.assertEqual(tuple(record["shape"]), entry["shape"], name)
            self.assertEqual(record["elements"],
                             length // (2 if STORAGE[name] == "BF16" else 1), name)
            self.assertEqual(record["payload"]["sha256"],
                             _sha256(entry["payload"]), name)
            self.assertEqual(record["reads"][0]["sha256"],
                             _sha256(entry["payload"]), name)
            if STORAGE[name] == "BF16":
                widening = record.get("widening", {})
                self.assertEqual(widening.get("fp32_sha256"),
                                 _sha256(_widened(entry["payload"])), name)
                self.assertTrue(widening.get("pass"), name)
            else:
                self.assertIn(record["dtype"], ("F8_E4M3", "F8_E8M0"))
            self.assertEqual(entry["offset"] % (2 if STORAGE[name] == "BF16" else 1),
                             0, name)
        self.assertEqual(self.truth[CNORM]["length"], L * 2)
        self.assertEqual(self.truth[WKV]["length"], L * D * 2)
        self.assertEqual(self.truth[WQA_W]["length"], R * D)
        self.assertEqual(self.truth[WQA_S]["length"], (R // 32) * (D // 32))
        self.assertEqual(self.truth[WQB_W]["length"], H * I * R)
        self.assertEqual(self.truth[WQB_S]["length"], (H * I // 32) * (R // 32))
        self.assertEqual(self.truth[WPROJ]["length"], H * D * 2)
        selected = {record["name"] for record in records.values()}
        for name, _, _, _ in _decoy_names(SHAPE):
            self.assertNotIn(name, selected)

    def test_model_and_small_layouts_have_exact_shapes_and_byte_lengths(self):
        layout_value = self.tool_call("layout", shape=list(MODEL_SHAPE))["layout"]
        d_model, l_model, i_model, r_model, h_model = MODEL_SHAPE
        expected = {
            WKV: (l_model, d_model), WGATE: (l_model, d_model),
            CNORM: (l_model,), WK: (i_model, l_model), KNORM: (i_model,),
            WQA_W: (r_model, d_model),
            WQA_S: (r_model // 32, d_model // 32),
            QNORM: (r_model,),
            WQB_W: (h_model * i_model, r_model),
            WQB_S: (h_model * i_model // 32, r_model // 32),
            WPROJ: (h_model, d_model),
        }
        for name, shape in expected.items():
            self.assertEqual(tuple(layout_value[name][1]), shape, name)
        independent = layout(MODEL_SHAPE)
        for name, (dtype, shape) in independent.items():
            self.assertEqual(dtype, STORAGE[name], name)
            self.assertEqual(shape, expected[name], name)
        self.assertEqual(_product(independent[WQA_S][1]), 40 * 160)
        self.assertEqual(_product(independent[WQB_W][1]), 4096 * 1280)
        self.assertEqual(_product(independent[WQB_S][1]), 128 * 40)
        self.assertEqual(independent[WPROJ][1], (32, 5120))

    def test_missing_wrong_dtype_shape_length_offset_and_truncation_fail(self):
        def retype(entries):
            entries[WQB_W]["dtype"] = "F32"
            entries[WQB_W]["payload"] = bytes(len(entries[WQB_W]["payload"]) * 4)
            return entries

        def bf16_as_fp8(entries):
            entries[QNORM]["dtype"] = "F8_E4M3"
            return entries

        def reshape(entries):
            entries[WQB_W]["shape"] = (R, H * I)
            return entries

        def scale_shape(entries):
            entries[WQA_S]["shape"] = (R // 32 + 1, D // 32)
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
            ("bf16-as-fp8", dict(mutate=bf16_as_fp8)),
            ("shape", dict(mutate=reshape)),
            ("scale-shape", dict(mutate=scale_shape)),
            ("length", dict(mutate=short_header)),
            ("beyond", dict(mutate=beyond)),
            ("truncated", dict(truncate_role=WKV)),
        )
        for label, options in cases:
            with self.subTest(label=label):
                checkpoint, reference, _ = build_checkpoint(
                    self.root / ("bad-" + label), **options)
                self.assert_failure(
                    {"dtype", "matrix", "shape", "descriptor", "binding",
                     "length", "row_layout", "structure", "size_mismatch",
                     "short_read", "io", "incomplete_buffer", "offset",
                     "offset_gap"},
                    self.load, checkpoint, reference)

        def missing_shard(weight_map):
            weight_map[WQB_W] = "missing.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "missing-shard", index_mutate=missing_shard)
        self.assert_failure({"io", "index_path", "descriptor", "structure",
                             "missing", "matrix"},
                            self.load, checkpoint, reference)

        def escape(weight_map):
            weight_map[WKV] = "../evil.safetensors"

        checkpoint, reference, _ = build_checkpoint(
            self.root / "escape", index_mutate=escape)
        self.assert_failure({"io", "index_path", "descriptor", "structure",
                             "identity", "missing", "matrix"},
                            self.load, checkpoint, reference)

    def test_wrong_layer_renames_drops_and_same_payload_scale_decoy(self):
        def rename(entries):
            entries["layers.5.attn.indexer.wq_b.weight"] = entries.pop(WQB_W)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "renamed", mutate=rename)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

        def drop_qnorm(entries):
            entries.pop(QNORM)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "drop-qnorm", mutate=drop_qnorm)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

        def wrong_suffix(entries):
            entries[f"{WKV}.extra"] = entries.pop(WKV)
            return entries

        checkpoint, reference, _ = build_checkpoint(
            self.root / "wrong-suffix", mutate=wrong_suffix)
        self.assert_failure({"missing", "matrix", "binding", "tensor"},
                            self.load, checkpoint, reference)

        # The same-payload layer.0 scale already exists; selecting layer.2 must
        # still bind the layer.2 name and bytes.
        report = self.run_tool()
        self.assertEqual(report["binding"]["wqb_scale"]["name"], WQB_S)
        self.assertEqual(report["binding"]["wqb_scale"]["payload"]["sha256"],
                         _sha256(self.truth[WQB_S]["payload"]))

    # ------------------------------------------------ tool import identity
    def test_tool_import_is_fresh_source_only_and_rejects_preload(self):
        result = self.tool_call("import_only")
        self.assertIn("tools.ckpt_full_indexer", result["modules"])
        for module in ("ref.compressor", "ref.compressed_kv",
                       "ref.full_indexer"):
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

    def test_binding_and_source_identity_drift_are_detected(self):
        failure = self.assert_failure({"identity"}, self.run_tool,
                                      binding_drift=True)
        self.assertNotIn("oracle", failure.report)
        self.assertEqual(failure.report["processes"], [])

    def test_dirty_and_source_identity_gates_are_transparent(self):
        self.assert_failure({"dirty"}, self.tool_call, "dirty_gate")
        self.assert_failure({"identity"}, self.tool_call, "source_drift")

    def test_oracle_steps_runs_once_and_exposes_actual_seams(self):
        tokens = self.tokens_for(STEPS)
        expected = reference_pipeline(tokens, self.truth, SHAPE, trace=True)
        result = self.tool_call(
            "run_counted", checkpoint=str(self.checkpoint),
            reference=str(self.reference), executables=[str(EXE)],
            steps=STEPS, stage="worktree", shape=list(SHAPE),
            test_shape=True, executor_env=EXECUTOR_ENV)
        self.assertTrue(result["report"]["pass"])
        self.assertEqual(result["oracle_calls"], 1)
        observed = result["observed"]
        self.assertEqual(len(observed["upstream"]), STEPS)
        query = observed["query"]
        for name in ("position", "rows", "n"):
            self.assertEqual(query[name], expected["query"][name], name)
        for name in ("qr_bf16", "history_packed", "history_scales", "selected",
                     "q_projected_bf16", "q_rotated_bf16", "q_packed",
                     "q_scales", "weights_projected_bf16",
                     "weights_scaled_bf16", "score_bf16"):
            self.assertEqual(tuple(query[name]), expected["query"][name], name)

    # ------------------------------------------------ request / response wire
    def test_build_request_matches_independent_truth(self):
        tokens = self.tokens_for(STEPS)
        request = self.request_for(tokens, trace=False)
        lines = request.splitlines()
        head = lines[0].split()
        self.assertEqual(head[:2], ["head", "op=run"])
        fields = _pairs(head[2:], "request head")
        self.assertEqual(set(fields), {"test", "d", "l", "i", "r", "h",
                                       "steps", "trace", "layer"})
        for name, wanted in (("test", "1"), ("d", str(D)), ("l", str(L)),
                             ("i", str(I)), ("r", str(R)), ("h", str(H)),
                             ("steps", str(STEPS)), ("trace", "0"),
                             ("layer", "2")):
            self.assertEqual(fields[name], wanted)
        files, descriptors, inputs = {}, {}, {}
        for line in lines[1:]:
            parts = line.split()
            if parts[0] == "file":
                files[int(parts[1])] = Path(
                    bytes.fromhex(parts[2]).decode("utf-8")).absolute()
            elif len(parts) == 6 and parts[0] in SHORT_ORDER:
                key, name, index = parts[0], parts[2], int(parts[3])
                self.assertEqual(key, SHORT[name])
                self.assertEqual(parts[1], WIRE_DTYPE[STORAGE[name]])
                self.assertEqual(name, TENSOR_ORDER[index])
                entry = self.truth[name]
                self.assertEqual(int(parts[4]), entry["offset"])
                self.assertEqual(int(parts[5]), entry["length"])
                descriptors[key] = entry
            elif parts[0] == "input":
                inputs[int(parts[1])] = tuple(
                    int(value, 16) for value in parts[2:])
        self.assertEqual(set(files), set(range(len(TENSOR_ORDER))))
        self.assertEqual(set(descriptors), set(SHORT_ORDER))
        for index, name in enumerate(TENSOR_ORDER):
            self.assertEqual(files[index], self.truth[name]["shard"].absolute())
        self.assertEqual(inputs, {position: token for position, token in
                                  enumerate(tokens)})
        self.assertEqual(len(tokens), STEPS)
        for token in tokens:
            self.assertEqual(len(token), D)
            self.assertTrue(all((code & 0x7F80) != 0x7F80 for code in token))

    def test_executor_ordinary_pipeline_matches_independent_reference(self):
        tokens = self.tokens_for(STEPS)
        expected = reference_pipeline(tokens, self.truth, SHAPE, trace=False)
        result = self.execute_chain(trace=False, tokens=tokens)
        self.assert_chain(result, expected, trace=False)
        for index, name in enumerate(TENSOR_ORDER):
            echo = result["echoes"][SHORT[name]]
            entry = self.truth[name]
            self.assertEqual(echo["name"], name)
            self.assertEqual(echo["file"], index)
            self.assertEqual(echo["offset"], entry["offset"])
            self.assertEqual(echo["length"], entry["length"])
            self.assertEqual(echo["dtype"], WIRE_DTYPE[STORAGE[name]])
        # The actual upstream history is exactly the completed index rows.
        self.assertEqual(expected["history"][0],
                         tuple(v for step in expected["steps"]
                               if step["completed"]
                               for v in step["index_packed"]))
        self.assertEqual(expected["history"][1],
                         tuple(v for step in expected["steps"]
                               if step["completed"]
                               for v in step["index_scales"]))

    def test_executor_trace_seams_match_reference_and_share_one_oracle(self):
        tokens = self.tokens_for(STEPS)
        expected = reference_pipeline(tokens, self.truth, SHAPE, trace=True)
        result = self.execute_chain(trace=True, tokens=tokens)
        self.assert_chain(result, expected, trace=True)
        self.assertEqual(len(result["query"]["score_bf16"]), STEPS // 2)
        report = self.run_tool()
        oracle = report["oracle"]
        self.assertEqual(oracle["full_indexer_trace_calls"], 1)
        self.assertEqual(oracle["wq_a_calls"], 1)
        self.assertEqual(oracle["rms_norm_calls"], 1)
        self.assertEqual(oracle["query_position"], STEPS - 1)
        self.assertIn("reuse", oracle)

    def test_step_groups_pending_tail_and_input_unchanged(self):
        # Odd steps leave the final group pending; even steps make the final
        # completed group immediately visible in that step.
        for steps in (STEPS, MULTI_STEPS):
            with self.subTest(steps=steps):
                tokens = self.tokens_for(steps)
                expected = reference_pipeline(tokens, self.truth, SHAPE,
                                              trace=False)
                result = self.execute_chain(trace=False, tokens=tokens)
                self.assert_chain(result, expected, trace=False)
                self.assertEqual(
                    sum(step["completed"] for step in result["steps"]),
                    steps // 2)
                self.assertEqual(result["steps"][-1]["completed"],
                                 steps % 2 == 0)
                self.assertEqual(result["query"]["rows"], steps // 2)
                self.assertEqual(result["query"]["n"], steps // 2)
                report = self.run_tool(steps=steps)
                self.assertTrue(report["pass"])
                self.assertEqual(len(report["inputs"]), steps)
                for position, token in enumerate(tokens):
                    self.assertEqual(report["inputs"][position]["position"],
                                     position)
                    self.assertEqual(
                        report["inputs"][position]["sha256"],
                        _sha256(b"".join(code.to_bytes(2, "little")
                                         for code in token)))
                # Read-only payload bytes are unchanged after the run.
                for name in TENSOR_ORDER:
                    path, _, _ = raw_offsets(self.checkpoint, name)
                    self.assertIn(self.truth[name]["payload"],
                                  Path(path).read_bytes())

    def test_alternate_synthetic_shape_plumbs_all_lengths(self):
        checkpoint, reference, truth = build_checkpoint(
            self.root / "alt", shape=ALT_SHAPE)
        report = self.run_tool(checkpoint=checkpoint, reference=reference,
                               shape=ALT_SHAPE)
        self.assertTrue(report["pass"])
        tokens = tuple(tuple(row) for row in self.tool_call(
            "input_tokens", shape=list(ALT_SHAPE), steps=STEPS)["tokens"])
        expected = reference_pipeline(tokens, truth, ALT_SHAPE, trace=False)
        parsed = self.execute_chain(
            False, tokens=tokens, shape=ALT_SHAPE, checkpoint=checkpoint,
            reference=reference)
        self.assert_chain(parsed, expected, trace=False)
        _, alt_l, alt_i, _, _ = ALT_SHAPE
        rows = STEPS // 2
        self.assertEqual(len(parsed["query"]["history_packed"]),
                         rows * alt_i // 2)
        self.assertEqual(len(parsed["query"]["history_scales"]),
                         rows * alt_i // 32)
        self.assertEqual(parsed["steps"][1]["main_packed"],
                         tuple(parsed["steps"][1]["main_packed"]))
        self.assertEqual(len(parsed["steps"][1]["main_packed"]), alt_l // 2)
        self.assertEqual(len(parsed["steps"][1]["main_scales"]), alt_l // 16)

    def test_parse_response_requires_exact_fields_and_rejects_tampering(self):
        tokens = self.tokens_for(STEPS)
        response = self.invoke(self.request_for(tokens, True)).stdout
        self.tool_call(
            "parse_response", checkpoint=str(self.checkpoint),
            reference=str(self.reference), shape=list(SHAPE), text=response,
            steps=STEPS, trace=True, test_shape=True)
        parse_executor_response(response, STEPS, True, SHAPE, True)

        lines = response.splitlines()
        mutations = {}
        header = lines[0]
        mutations["header-trace"] = response.replace(
            header, header.replace("trace=1", "trace=0", 1), 1)
        mutations["header-extra"] = response.replace(
            header, header + " extra=1", 1)
        echo = lines[1]
        mutations["echo-missing"] = "\n".join(
            line for line in lines if line != echo) + "\n"
        mutations["echo-duplicate"] = "\n".join(
            lines[:1] + [echo] + lines[1:]) + "\n"
        mutations["echo-offset"] = response.replace(
            echo, re.sub(r"offset=(\d+)",
                         lambda m: f"offset={int(m.group(1)) + 2}", echo, 1), 1)
        queries = [line for line in lines if " query=" in line]
        self.assertEqual(len(queries), 1)
        query = queries[0]
        mutations["query-missing-field"] = response.replace(
            query, re.sub(r" ; q_scales=[0-9a-f]*", "", query, 1), 1)
        mutations["query-extra-field"] = response.replace(
            query, query + " ; extra=00", 1)
        mutations["query-duplicate-field"] = response.replace(
            query, query + " ; selected=00000000", 1)
        mutations["query-bad-hex"] = response.replace(
            query, query.replace("selected=", "selected=G", 1), 1)
        mutations["query-n"] = response.replace(
            query, re.sub(r" n=\d+", " n=999", query, 1), 1)
        mutations["query-rows"] = response.replace(
            query, re.sub(r" rows=\d+", " rows=9", query, 1), 1)
        steps_ = [line for line in lines if " step=" in line]
        mutations["step-missing"] = response.replace(
            steps_[0], re.sub(r" ; pending_score=[0-9a-f]*", "", steps_[0], 1), 1)
        mutations["step-extra"] = response.replace(
            steps_[0], steps_[0] + " ; extra=00", 1)
        mutations["step-duplicate"] = response.replace(
            steps_[0], steps_[0] + " ; pending_kv=00000000", 1)
        mutations["step-next"] = response.replace(
            steps_[0], re.sub(r" next=\d+", " next=9", steps_[0], 1), 1)
        for label, text in mutations.items():
            with self.subTest(label=label):
                self.assert_failure(
                    {"protocol", "descriptor", "mismatch", "binding"},
                    self.tool_call, "parse_response",
                    checkpoint=str(self.checkpoint),
                    reference=str(self.reference), shape=list(SHAPE),
                    text=text, steps=STEPS, trace=True, test_shape=True)

    def test_response_tampering_is_comparator_only(self):
        transforms = {
            "selected": (
                "import re\n"
                "for i, line in enumerate(lines):\n"
                "    if ' query=' in line:\n"
                "        match = re.search(r'selected=([0-9a-f]+)', line)\n"
                "        value = match.group(1)\n"
                "        tail = '00000001' if value[-8:] != '00000001' else '00000002'\n"
                "        lines[i] = line[:match.start(1)] + value[:-8] + tail + "
                "line[match.end(1):]\n"
                "        break"),
            "qr": (
                "for i, line in enumerate(lines):\n"
                "    if ' query=' in line:\n"
                "        lines[i] = __import__('re').sub("
                "r'qr_bf16=([0-9a-f])', lambda m: 'qr_bf16=' + "
                "('0' if m.group(1) != '0' else '1'), line, 1)\n"
                "        break"),
            "score": (
                "for i, line in enumerate(lines):\n"
                "    if ' query=' in line:\n"
                "        lines[i] = __import__('re').sub("
                "r'score_bf16=([0-9a-f])', lambda m: 'score_bf16=' + "
                "('0' if m.group(1) != '0' else '1'), line, 1)\n"
                "        break"),
            "index-row": (
                "for i, line in enumerate(lines):\n"
                "    if ' completed=1 ' in line and ' index_packed=' in line:\n"
                "        lines[i] = __import__('re').sub("
                "r'index_packed=([0-9a-f]{2})', lambda m: 'index_packed=' + "
                "('00' if m.group(1) != '00' else '01'), line, 1)\n"
                "        break"),
            "history-packed": (
                "for i, line in enumerate(lines):\n"
                "    if ' query=' in line:\n"
                "        lines[i] = __import__('re').sub("
                "r'history_packed=([0-9a-f]{2})', lambda m: 'history_packed=' + "
                "('00' if m.group(1) != '00' else '01'), line, 1)\n"
                "        break"),
            "missing-query": (
                "lines = [line for line in lines if ' query=' not in line]"),
        }
        for label, transform in transforms.items():
            path = self.fake_forward(label, transform=transform)
            with self.subTest(label=label):
                code = ("protocol" if label == "missing-query"
                        else "mismatch")
                failure = self.assert_failure({code}, self.run_tool,
                                              executables=[path])
                process = failure.report["processes"][-1]
                self.assertEqual(process["returncode"], 0)
                self.assertEqual(process["stderr"], "")

    def test_executor_rejects_unknown_arguments_and_wide_requests(self):
        tokens = self.tokens_for(STEPS)
        request = self.request_for(tokens, True)
        lines = request.splitlines()
        with self.subTest(label="extra-argv"):
            self.assert_rejected(self.invoke(request, argv=["--bogus"]))
        variants = {
            "wide-d": self._edit_header(request, "d", 4294967296),
            "wide-l": self._edit_header(request, "l", 4294967296),
            "wide-i": self._edit_header(request, "i", 4294967296),
            "wide-r": self._edit_header(request, "r", 4294967296),
            "wide-h": self._edit_header(request, "h", 4294967296),
            "zero-steps": self._edit_header(request, "steps", 0),
            "wide-steps": self._edit_header(request, "steps", 65),
            "full-test": self._edit_header(request, "test", 0),
            "wrong-layer": self._edit_header(request, "layer", 3),
            "bad-trace": self._edit_header(request, "trace", 2),
            "unknown-head": request.replace(lines[0], lines[0] + " extra=1", 1),
            "dtype": self._edit_descriptor(request, "wqb_weight", 1, "bf16"),
            "wide-offset": self._edit_descriptor(
                request, "wqb_weight", 4, 1 << 64),
            "short-length": self._edit_descriptor(
                request, "wqa_weight", 5, -1),
            "outside-offset": self._edit_descriptor(
                request, "wqa_weight", 4, 1 << 20),
            "wrong-name": self._edit_descriptor(
                request, "wqb_weight", 2,
                "layers.3.attn.indexer.wq_b.weight"),
            "wrong-index": self._edit_descriptor(
                request, "wqb_weight", 3, 9),
        }
        missing_input = [line for line in lines
                         if not line.startswith("input 3 ")]
        variants["missing-input"] = "\n".join(missing_input) + "\n"
        noncontiguous = [line.replace("input 2 ", "input 9 ", 1)
                         if line.startswith("input 2 ") else line
                         for line in lines]
        variants["noncontiguous-input"] = "\n".join(noncontiguous) + "\n"
        duplicate = list(lines)
        duplicate.insert(1 + len(TENSOR_ORDER) + 2, lines[1 + len(TENSOR_ORDER) + 2])
        variants["duplicate-input"] = "\n".join(duplicate) + "\n"
        wrapped = self._edit_header(request, "d", 18446744073709551615)
        variants["d-plus2-wrap"] = "\n".join(
            [wrapped.splitlines()[0], lines[-1]]) + "\n"
        for label, text in variants.items():
            with self.subTest(label=label):
                self.assert_rejected(self.invoke(text))

    def test_executor_short_and_outside_intervals_are_not_silently_read(self):
        tokens = self.tokens_for(STEPS)
        request = self.request_for(tokens, trace=False)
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
            with self.subTest(label=label):
                self.assert_rejected(self.invoke("\n".join(lines) + "\n"))

    # ------------------------------------------------ tool run faults
    def test_fake_executor_nonzero_crash_garbage_empty_no_match(self):
        faults = {
            "exit": "#!/bin/sh\nprintf 'partial'; exit 3\n",
            "crash": "#!/bin/sh\nkill -SEGV $$\n",
            "garbage": "#!/bin/sh\nprintf 'garbage\\n'\n",
            "empty": "#!/bin/sh\nexit 0\n",
            "partial": "#!/bin/sh\nprintf 'full-indexer-ckpt-v1 request layer=2'\n",
        }
        for label, body in faults.items():
            path = self.root / label
            path.write_text(body)
            path.chmod(0o755)
            with self.subTest(label=label):
                self.assert_failure({"executor", "protocol", "io", "mismatch"},
                                    self.run_tool, executables=[path])

    def test_successful_stderr_non_utf8_and_identity_drift_fail(self):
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

    def test_formal_stage_is_not_faked(self):
        self.assert_failure({"argument", "dirty", "shape"}, self.run_tool,
                            stage="formal", test_shape=True)
        self.assert_failure({"argument", "dirty", "shape"}, self.run_tool,
                            stage="formal", test_shape=False)
        self.assert_failure({"argument"}, self.run_tool, stage="bogus")
        report = self.run_tool(stage="worktree", test_shape=True)
        self.assertNotEqual(report["evidence_class"], "formal_clean")
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")

    # ------------------------------------------------ report / CLI
    def test_report_captures_snapshot_oracle_window_and_repeated_exe(self):
        executables = [str(path) for path in EXES]
        if len(executables) == 1:
            executables = executables * 2
        tokens = self.tokens_for(STEPS)
        expected = reference_pipeline(tokens, self.truth, SHAPE, trace=True)
        report = self.run_tool(executables=executables)
        self.assertTrue(report["pass"])
        self.assertEqual(report["plan"], PLAN)
        self.assertEqual(report["requested_stage"], "worktree")
        self.assertTrue(report["test_shape"])
        self.assertEqual(report["steps"], STEPS)
        self.assertEqual(report["evidence_class"], "synthetic_nonformal")
        if isinstance(report.get("shape"), dict):
            self.assertEqual(sorted(report["shape"].values()),
                             sorted([D, L, I, R, H]))
        self.assertEqual(len(report["binding"]), len(TENSOR_ORDER))
        self.assertEqual(len(report["inputs"]), STEPS)
        for position, token in enumerate(tokens):
            self.assertEqual(report["inputs"][position]["position"], position)
            self.assertEqual(
                report["inputs"][position]["sha256"],
                _sha256(b"".join(code.to_bytes(2, "little") for code in token)))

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
        self.assertIn("checkpoint", window["start"])
        oracle = report["oracle"]
        self.assertEqual(oracle["compressor_calls"], STEPS)
        self.assertEqual(oracle["compressed_kv_calls"], STEPS // 2)
        self.assertEqual(oracle["full_indexer_trace_calls"], 1)
        self.assertEqual(oracle["query_position"], STEPS - 1)
        self.assertEqual(oracle["query"]["n"], expected["query"]["n"])
        self.assertEqual(oracle["query"]["rows"], STEPS // 2)
        self.assertEqual(len(oracle["upstream_steps"]), STEPS)
        self.assertEqual(expected["query"]["n"], STEPS // 2)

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

    def test_harness_report_target_and_runner_negative_controls(self):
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

        # A report target must be new and outside the checkpoint.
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
                self.assertIn("report target already exists" if target == existing
                              else "report target is inside checkpoint",
                              process.stderr)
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
    suite = loader.loadTestsFromTestCase(FullIndexerCheckpointTests)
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
        description="P0051 layer.2 Full-indexer checkpoint parity")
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
