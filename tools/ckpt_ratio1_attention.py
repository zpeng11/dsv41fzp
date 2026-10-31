#!/usr/bin/env python3
"""P0058 layer.20 ratio-1 Full attention checkpoint binding and parity.

Twenty layer.20 tensors are selected by exact name: the thirteen main-attention
tensors, the three retrieval tensors and the four BF16 upstream row-production
tensors.  Every tensor is read as one exact bounded interval after its shard
header and the fixed MODEL layout have passed.  The main FP8 ``attn.wkv`` and
the upstream BF16 ``compressor.wkv`` are distinct bindings.  No ``wgate`` token
is read.

Each artificial finite BF16 input first produces the formal ratio1_kv row and
that row is appended to the caller's two-way history.  The same input and the
updated full history then enter the ratio-1 Full attention reference; only the
formal current_kv advances the local SWA window.  One fresh upstream call and
one fresh attention trace per position are shared by ordinary/trace and every
executor.  ``wo_a`` is converted once by the first executor, independently
dequantized in Python with full-payload finiteness, and shared by all modes.

``stage="formal"`` requires a fresh clean process, the complete model shape and
a stable source/executor/checkpoint window.  ``stage="worktree"`` is explicitly
non-formal.  Exit: 0 pass, 1 validation or parity failure, 2 argument, I/O,
dirty, or identity failure; never skip.
"""

import argparse
import ast
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types

_MODULE_FRAME_CODE = sys._getframe().f_code

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_BASE_NAME = "tools.ckpt_compressor"
_BASE_PATH = ROOT / "tools/ckpt_compressor.py"
_BASE_SOURCE = _BASE_PATH.read_bytes()
_BASE_SHA256 = hashlib.sha256(_BASE_SOURCE).hexdigest()
if _BASE_NAME in sys.modules:
    raise RuntimeError(f"required loader was loaded before this tool: {_BASE_NAME}")
_EXTERNAL_REFERENCE = (
    "ref.ratio1_attention", "ref.ratio1_kv", "ref.dequant", "ref.fp8_linear",
    "ref.bf16_grouped_linear", "ref.full_indexer", "ref.candidate_indexer",
    "ref.compressed_attention", "ref.shared_expert", "ref.rope",
)
_EXTERNALLY_LOADED = [name for name in _EXTERNAL_REFERENCE if name in sys.modules]
if _EXTERNALLY_LOADED:
    raise RuntimeError(
        "required reference modules were loaded before this tool: "
        + ", ".join(_EXTERNALLY_LOADED))


class _BaseSourceLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(_BASE_PATH.read_bytes()).hexdigest() != _BASE_SHA256:
            raise RuntimeError("Compressor loader source changed before execution")
        module.__file__ = str(_BASE_PATH)
        exec(compile(_BASE_SOURCE, str(_BASE_PATH), "exec", dont_inherit=True),
             module.__dict__)


_BASE_LOADER = _BaseSourceLoader()
_BASE_SPEC = importlib.machinery.ModuleSpec(
    _BASE_NAME, _BASE_LOADER, origin=str(_BASE_PATH))
base = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_NAME] = base
try:
    _BASE_LOADER.exec_module(base)
    if base._DISK_BEFORE_IMPORT[_BASE_PATH] != _BASE_SHA256:
        raise RuntimeError("Compressor loader source changed during bootstrap")
except BaseException:
    sys.modules.pop(_BASE_NAME, None)
    raise

_EXTRA_FRESH = (
    "ref.ratio1_attention", "ref.ratio1_kv", "ref.dequant", "ref.fp8_linear",
    "ref.bf16_grouped_linear", "ref.full_indexer", "ref.candidate_indexer",
    "ref.compressed_attention", "ref.shared_expert", "ref.rope",
)
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import bf16_grouped_linear as ref_bf16_grouped  # noqa: E402
    from ref import candidate_indexer as ref_candidate_indexer  # noqa: E402
    from ref import compressed_attention as ref_compressed_attention  # noqa: E402
    from ref import dequant as ref_dequant  # noqa: E402
    from ref import fp8_linear as ref_fp8_linear  # noqa: E402
    from ref import full_indexer as ref_full_indexer  # noqa: E402
    from ref import ratio1_attention as ref_ratio1_attention  # noqa: E402
    from ref import ratio1_kv as ref_ratio1_kv  # noqa: E402
    from ref import rope as ref_rope  # noqa: E402,F401
    from ref import shared_expert as ref_shared_expert  # noqa: E402,F401
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

_MISSING_MODULES = [name for name in _EXTRA_FRESH if name not in sys.modules]
if _MISSING_MODULES:
    raise RuntimeError(
        f"required reference modules were not imported: {_MISSING_MODULES}")

ConsumptionError = base.ConsumptionError
EvidenceError = base.EvidenceError
inv = base.inv
bounded = base.bounded
TensorDescriptor = base.TensorDescriptor
TensorBinding = base.TensorBinding
Binding = base.Binding

PLAN = "P0058"
LAYER = 20
PROTOCOL = "ratio1-attention-ckpt-v1"
MAGIC = b"P58INP01"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)  # D,R,A,L,G,O,H,I
SMALL_SHAPES = ((32, 32, 2, 64, 2, 32, 2, 64),
                (32, 32, 2, 96, 2, 32, 2, 96))
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 1, 63
WINDOW = ref_compressed_attention._WINDOW
TOPK = ref_compressed_attention._TOPK
CANDIDATE_BLOCK = ref_candidate_indexer._BLOCK_SIZE
CANDIDATE_TOPK_BLOCKS = ref_candidate_indexer._TOPK_BLOCKS
EXECUTOR_TIMEOUT = 24 * 60 * 60
CONVERTED_WO_A = "wo_a.bf16"
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
_PROCESS_PID = os.getpid()
_RUN_COUNT = 0
_FORMAL_CONSUMED = False

PREFIX = "layers.20.attn"
INDEXER = f"{PREFIX}.indexer"
COMPRESSOR = f"{PREFIX}.compressor"

WQA = f"{PREFIX}.wq_a.weight"
WQA_SCALE = f"{PREFIX}.wq_a.scale"
WQB = f"{PREFIX}.wq_b.weight"
WQB_SCALE = f"{PREFIX}.wq_b.scale"
WKV = f"{PREFIX}.wkv.weight"
WKV_SCALE = f"{PREFIX}.wkv.scale"
WOA = f"{PREFIX}.wo_a.weight"
WOA_SCALE = f"{PREFIX}.wo_a.scale"
WOB = f"{PREFIX}.wo_b.weight"
WOB_SCALE = f"{PREFIX}.wo_b.scale"
QNORM = f"{PREFIX}.q_norm.weight"
KVNORM = f"{PREFIX}.kv_norm.weight"
SINK = f"{PREFIX}.attn_sink"
IWQB = f"{INDEXER}.wq_b.weight"
IWQB_SCALE = f"{INDEXER}.wq_b.scale"
IWPROJ = f"{INDEXER}.weights_proj.weight"
CWKV = f"{COMPRESSOR}.wkv.weight"
CNORM = f"{COMPRESSOR}.norm.weight"
IWK = f"{INDEXER}.wk.weight"
IKNORM = f"{INDEXER}.k_norm.weight"

# Main-attention 13, retrieval 3, upstream BF16 row production 4.
TENSOR_ORDER = (
    WQA, WQA_SCALE, WQB, WQB_SCALE, WKV, WKV_SCALE, WOA, WOA_SCALE, WOB,
    WOB_SCALE, QNORM, KVNORM, SINK, IWQB, IWQB_SCALE, IWPROJ, IWK, IKNORM,
    CWKV, CNORM,
)
SHORT = {
    WQA: "wqa_weight", WQA_SCALE: "wqa_scale",
    WQB: "wqb_weight", WQB_SCALE: "wqb_scale",
    WKV: "wkv_weight", WKV_SCALE: "wkv_scale",
    WOA: "woa_weight", WOA_SCALE: "woa_scale",
    WOB: "wob_weight", WOB_SCALE: "wob_scale",
    QNORM: "qnorm_weight", KVNORM: "kvnorm_weight", SINK: "sink",
    IWQB: "indexer_wqb_weight", IWQB_SCALE: "indexer_wqb_scale",
    IWPROJ: "indexer_weights_proj", IWK: "indexer_wk",
    IKNORM: "indexer_k_norm", CWKV: "compressor_wkv", CNORM: "compressor_norm",
}
STORAGE = {
    WQA: "F8_E4M3", WQA_SCALE: "F8_E8M0", WQB: "F8_E4M3",
    WQB_SCALE: "F8_E8M0", WKV: "F8_E4M3", WKV_SCALE: "F8_E8M0",
    WOA: "F8_E4M3", WOA_SCALE: "F8_E8M0", WOB: "F8_E4M3",
    WOB_SCALE: "F8_E8M0", QNORM: "BF16", KVNORM: "BF16", SINK: "F32",
    IWQB: "F8_E4M3", IWQB_SCALE: "F8_E8M0", IWPROJ: "BF16",
    IWK: "BF16", IKNORM: "BF16", CWKV: "BF16", CNORM: "BF16",
}
RUNTIME = {
    WQA: "float8_e4m3fn", WQA_SCALE: "float8_e8m0fnu",
    WQB: "float8_e4m3fn", WQB_SCALE: "float8_e8m0fnu",
    WKV: "float8_e4m3fn", WKV_SCALE: "float8_e8m0fnu",
    WOA: "float8_e4m3fn", WOA_SCALE: "float8_e8m0fnu",
    WOB: "float8_e4m3fn", WOB_SCALE: "float8_e8m0fnu",
    QNORM: "bfloat16", KVNORM: "bfloat16", SINK: "float32",
    IWQB: "float8_e4m3fn", IWQB_SCALE: "float8_e8m0fnu",
    IWPROJ: "bfloat16", IWK: "bfloat16", IKNORM: "bfloat16",
    CWKV: "bfloat16", CNORM: "bfloat16",
}
DTYPE_TOKEN = {
    "F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0", "BF16": "bf16", "F32": "f32",
}

# Runtime row order is all 20 raw tensors; the converted wo_a is a separate
# CLI artifact, never a replacement row or a twenty-first binding.
ROW_ORDER = TENSOR_ORDER
RUN_ROWS = ROW_ORDER

UPSTREAM_FIELDS = ("kv_main_packed", "kv_main_scales", "kv_index_packed",
                   "kv_index_scales")
FORMAL_FIELDS = UPSTREAM_FIELDS + ("hidden_bf16", "current_kv_bf16",
                                   "selected", "candidate_blocks")
TRACE_FIELDS = ("qr_bf16", "rotated_q_bf16", "candidates_bf16", "indices",
                "attention_bf16", "inverse_bf16")
WIDTH = {
    "kv_main_packed": 1, "kv_main_scales": 1,
    "kv_index_packed": 1, "kv_index_scales": 1,
    "hidden_bf16": 2, "current_kv_bf16": 2,
    "selected": 4, "candidate_blocks": 4,
    "qr_bf16": 2, "rotated_q_bf16": 2, "candidates_bf16": 2, "indices": 4,
    "attention_bf16": 2, "inverse_bf16": 2,
}
HEADER_FIELDS = ("op", "layer", "d", "r", "a", "l", "g", "o", "h", "i",
                 "steps", "trace")
STEP_META = ("position", "n", "rows", "selected_rows", "blocks", "pool_blocks",
             "kv_position", "pool_position", "pool_visible")
STEP_DIGESTS = ("history_main_fnv", "history_index_fnv", "history_swa_fnv")
STEP_VALUES = ("kv_main_packed", "kv_main_scales", "kv_index_packed",
               "kv_index_scales", "hidden_bf16", "current_kv_bf16", "selected",
               "candidate_blocks")
STEP_ORDER = ("position", "n", "rows", "selected_rows", "blocks",
              "pool_blocks", "kv_position", *STEP_DIGESTS,
              "kv_main_packed", "kv_main_scales", "kv_index_packed",
              "kv_index_scales", "hidden_bf16", "current_kv_bf16", "selected",
              "pool_position", "pool_visible", "candidate_blocks")
_DECIMAL = re.compile(r"^[0-9]+$")
_HEX = re.compile(r"^[0-9a-f]*$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXTRA_SOURCES_REL = ("tests/attn/ratio1_attention_ckpt_exec.cpp",)
_EXTRA_GLOBS = (
    ("tests/attn", ("ratio1_attention_ckpt_*.cpp",
                    "ratio1_attention_ckpt_*.h")),
)


def _extra_sources_initial():
    paths = {ROOT / relative for relative in _EXTRA_SOURCES_REL}
    for relative, patterns in _EXTRA_GLOBS:
        directory = ROOT / relative
        if directory.is_dir():
            for pattern in patterns:
                paths.update(path for path in directory.glob(pattern)
                             if path.is_file())
    return tuple(sorted(paths, key=str))


_EXTRA_SOURCES = _extra_sources_initial()
_EXTRA_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _EXTRA_SOURCES
}


def _shape(shape):
    try:
        values = tuple(shape)
    except TypeError as error:
        raise ConsumptionError(
            "argument", "shape must contain D,R,A,L,G,O,H,I") from error
    if len(values) != 8:
        raise ConsumptionError("argument", "shape must contain D,R,A,L,G,O,H,I")
    try:
        return ref_compressed_attention._shape(values)
    except (TypeError, ValueError) as error:
        raise ConsumptionError("argument", str(error)) from None


def _product(values):
    total = 1
    for value in values:
        total *= value
    return total


def expected_layout(shape=MODEL_SHAPE):
    """Return {tensor name: (runtime, shape, storage, exact bytes)}."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    group_width = q_rows // groups
    return {
        WQA: (RUNTIME[WQA], (rank, dim), STORAGE[WQA], rank * dim),
        WQA_SCALE: (RUNTIME[WQA_SCALE], (rank // 32, dim // 32),
                    STORAGE[WQA_SCALE], (rank // 32) * (dim // 32)),
        WQB: (RUNTIME[WQB], (q_rows, rank), STORAGE[WQB], q_rows * rank),
        WQB_SCALE: (RUNTIME[WQB_SCALE], (q_rows // 32, rank // 32),
                    STORAGE[WQB_SCALE], (q_rows // 32) * (rank // 32)),
        WKV: (RUNTIME[WKV], (head_dim, dim), STORAGE[WKV], head_dim * dim),
        WKV_SCALE: (RUNTIME[WKV_SCALE], (head_dim // 32, dim // 32),
                    STORAGE[WKV_SCALE], (head_dim // 32) * (dim // 32)),
        WOA: (RUNTIME[WOA], (o_rows, group_width), STORAGE[WOA],
              o_rows * group_width),
        WOA_SCALE: (RUNTIME[WOA_SCALE], (o_rows // 32, group_width // 32),
                    STORAGE[WOA_SCALE],
                    (o_rows // 32) * (group_width // 32)),
        WOB: (RUNTIME[WOB], (dim, o_rows), STORAGE[WOB], dim * o_rows),
        WOB_SCALE: (RUNTIME[WOB_SCALE], (dim // 32, o_rows // 32),
                    STORAGE[WOB_SCALE], (dim // 32) * (o_rows // 32)),
        QNORM: (RUNTIME[QNORM], (rank,), STORAGE[QNORM], rank * 2),
        KVNORM: (RUNTIME[KVNORM], (head_dim,), STORAGE[KVNORM], head_dim * 2),
        SINK: (RUNTIME[SINK], (heads,), STORAGE[SINK], heads * 4),
        IWQB: (RUNTIME[IWQB], (index_heads * index_dim, rank), STORAGE[IWQB],
               index_heads * index_dim * rank),
        IWQB_SCALE: (RUNTIME[IWQB_SCALE],
                     (index_heads * index_dim // 32, rank // 32),
                     STORAGE[IWQB_SCALE],
                     (index_heads * index_dim // 32) * (rank // 32)),
        IWPROJ: (RUNTIME[IWPROJ], (index_heads, dim), STORAGE[IWPROJ],
                 index_heads * dim * 2),
        IWK: (RUNTIME[IWK], (index_dim, head_dim), STORAGE[IWK],
              index_dim * head_dim * 2),
        IKNORM: (RUNTIME[IKNORM], (index_dim,), STORAGE[IKNORM],
                 index_dim * 2),
        CWKV: (RUNTIME[CWKV], (head_dim, dim), STORAGE[CWKV],
               head_dim * dim * 2),
        CNORM: (RUNTIME[CNORM], (head_dim,), STORAGE[CNORM], head_dim * 2),
    }


def _selected_snapshot(checkpoint, reference, shape):
    """Validate configs, index, and only the twenty selected shard headers."""
    shape = _shape(shape)
    root = Path(checkpoint).absolute()
    if not root.is_dir():
        raise ConsumptionError("argument", f"not a checkpoint directory: {root}")
    try:
        bounded._checked(inv.check_configs(root, reference))
        index_path = root / inv.INDEX_NAME
        with index_path.open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("index_json", "weight_map must be an object")
        layout = expected_layout(shape)
        headers = {}
        descriptors = {}
        for name in TENSOR_ORDER:
            shard_name = weight_map.get(name)
            if shard_name is None:
                raise ConsumptionError("matrix", f"missing {name}")
            shard_name = bounded._basename(shard_name)
            if shard_name not in headers:
                headers[shard_name] = inv.read_header(root / shard_name)
            shard = headers[shard_name]
            entries = [entry for entry in shard.entries if entry.name == name]
            if len(entries) != 1:
                raise ConsumptionError("matrix", f"missing unique {name}")
            entry = entries[0]
            runtime, wanted_shape, storage, wanted_bytes = layout[name]
            expected = inv.Expected(
                name, wanted_shape, (storage,), runtime,
                "P0058 fixed layer.20 binding", None)
            bounded._checked(inv.compare({name: expected},
                                         {name: (shard, entry)})[0])
            if (entry.dtype != storage or tuple(entry.shape) != wanted_shape
                    or entry.end - entry.begin != wanted_bytes):
                raise ConsumptionError(
                    "matrix", f"{name}: dtype, shape or byte length mismatch")
            descriptors[name] = TensorDescriptor(
                name, str(Path(shard.path).absolute()),
                shard.data_start + entry.begin, wanted_bytes, entry.dtype,
                tuple(entry.shape))
    except ConsumptionError:
        raise
    except inv.CheckError as error:
        raise ConsumptionError(error.code, error.detail) from None
    except inv.UsageError as error:
        raise ConsumptionError("argument", str(error)) from None
    except OSError as error:
        raise ConsumptionError("io", str(error)) from None
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ConsumptionError("structure", str(error)) from None
    return root, root.resolve().name, descriptors


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE,
                  shape=MODEL_SHAPE):
    """Read all twenty tensors once and validate every encoded payload domain."""
    shape = _shape(shape)
    root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        if descriptor.dtype == "BF16":
            codes = base._codes_from_bytes(data, name)
            if len(codes) != _product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: element count mismatch")
            _, widened_sha = base._widen_bf16(codes, name)
        elif descriptor.dtype == "F32":
            if len(data) % 4:
                raise ConsumptionError(
                    "row_layout", f"{name}: F32 payload is not 4-byte aligned")
            codes = tuple(int.from_bytes(data[index:index + 4], "little")
                          for index in range(0, len(data), 4))
            if len(codes) != _product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: element count mismatch")
            if any((code & 0x7F800000) == 0x7F800000 for code in codes):
                raise ConsumptionError("payload", f"{name}: non-finite F32 payload")
            widened_sha = None
        else:
            codes = tuple(data)
            if len(codes) != _product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: byte count mismatch")
            if descriptor.dtype == "F8_E4M3" and any(
                    code in (0x7F, 0xFF) for code in codes):
                raise ConsumptionError(
                    "payload", f"{name}: NaN weight code is not accepted")
            if descriptor.dtype == "F8_E8M0" and 0xFF in codes:
                raise ConsumptionError(
                    "payload", f"{name}: NaN scale code is not accepted")
            widened_sha = None
        tensors[name] = TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return Binding(root, revision, shape, tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    """Construct one reproducible finite BF16 token row per position."""
    dim, _, _, head_dim, _, _, _, _ = _shape(shape)
    return base.input_tokens(steps, (dim, head_dim))


def _counts(shape, position):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    local_rows = min(position, WINDOW - 1)
    n = local_rows + 1
    rows = position + 1
    selected = min(TOPK, rows)
    blocks = (rows + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK
    pool_blocks = min(CANDIDATE_TOPK_BLOCKS, blocks)
    slots = (1 if position == 0 else WINDOW) + selected
    return {
        "local_rows": local_rows, "n": n, "rows": rows,
        "selected": selected, "blocks": blocks, "pool_blocks": pool_blocks,
        "slots": slots,
    }


def _field_counts(shape, position):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    size = _counts(shape, position)
    return {
        "kv_main_packed": head_dim // 2,
        "kv_main_scales": head_dim // 16,
        "kv_index_packed": index_dim // 2,
        "kv_index_scales": index_dim // 32,
        "hidden_bf16": dim, "current_kv_bf16": head_dim,
        "selected": size["selected"],
        "candidate_blocks": size["pool_blocks"],
        "qr_bf16": rank, "rotated_q_bf16": heads * head_dim,
        "candidates_bf16": (size["n"] + size["selected"]) * head_dim,
        "indices": size["slots"], "attention_bf16": heads * head_dim,
        "inverse_bf16": heads * head_dim,
    }


def _fnv1a64(parts):
    value = FNV_OFFSET
    for data in parts:
        for byte in data:
            value ^= byte
            value = (value * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return value


def _bf16_bytes(values):
    return b"".join((value & 0xFFFF).to_bytes(2, "little") for value in values)


def _history_digests(main_packed, main_scales, index_packed, index_scales,
                     swa_bf16):
    return {
        "history_main_fnv": _fnv1a64(
            (bytes(main_packed), bytes(main_scales))),
        "history_index_fnv": _fnv1a64(
            (bytes(index_packed), bytes(index_scales))),
        "history_swa_fnv": _fnv1a64((_bf16_bytes(swa_bf16),)),
    }


def _fp8_matrix(name, n, k, binding):
    pair = {
        WQA: WQA_SCALE, WQB: WQB_SCALE, WKV: WKV_SCALE,
        WOA: WOA_SCALE, WOB: WOB_SCALE, IWQB: IWQB_SCALE,
    }[name]
    return ref_fp8_linear.FP8Matrix(
        n, k, tuple(binding.tensors[name].codes),
        tuple(binding.tensors[pair].codes))


def _kv_params(binding):
    return ref_ratio1_kv.Ratio1KvParams(
        tuple(binding.tensors[CWKV].codes),
        tuple(binding.tensors[CNORM].codes),
        tuple(binding.tensors[IWK].codes),
        tuple(binding.tensors[IKNORM].codes))


def _attention_params(binding, converted, shape):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    return ref_ratio1_attention.Ratio1AttentionParams(
        wq_a=_fp8_matrix(WQA, rank, dim, binding),
        q_norm_weight_bf16=tuple(binding.tensors[QNORM].codes),
        wq_b=_fp8_matrix(WQB, q_rows, rank, binding),
        wkv=_fp8_matrix(WKV, head_dim, dim, binding),
        kv_norm_weight_bf16=tuple(binding.tensors[KVNORM].codes),
        indexer=ref_full_indexer.FullIndexerParams(
            _fp8_matrix(IWQB, index_heads * index_dim, rank, binding),
            tuple(binding.tensors[IWPROJ].codes)),
        wo_a=ref_bf16_grouped.Bf16GroupedMatrix(
            groups, o_rank, q_rows // groups, tuple(converted.codes)),
        wo_b=_fp8_matrix(WOB, dim, o_rows, binding),
        sink_bits=tuple(binding.tensors[SINK].codes),
    )


def _kv_step(token, position, params, shape):
    dim, _, _, head_dim, _, _, _, index_dim = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_ratio1_kv.ratio1_kv(token, position, params)
    return ref_ratio1_kv._ratio1_kv(
        token, position, params, dim=dim, head_dim=head_dim,
        index_head_dim=index_dim, observe=False)


def _attention_trace(token, position, history, params, shape):
    if tuple(shape) == MODEL_SHAPE:
        return ref_ratio1_attention.trace_ratio1_attention(
            token, position, history, params)
    return ref_ratio1_attention._ratio1_attention(
        token, position, history, params, shape=shape, trace=True)


def oracle_steps(tokens, binding, steps, converted, shape=MODEL_SHAPE,
                 progress=None):
    """One formal upstream call and one observed attention core per position."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(tokens) != steps:
        raise ConsumptionError("input", "token count differs from steps")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise ConsumptionError("input", "token length does not match D")
        base._widen_bf16(token, f"input[{position}]")
    kv_params = _kv_params(binding)
    attention_params = _attention_params(binding, converted, shape)
    local_history = []
    main_packed, main_scales = [], []
    index_packed, index_scales = [], []
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    index_packed_stride, index_scale_stride = index_dim // 2, index_dim // 32
    records = []
    for position, token in enumerate(tokens):
        started = time.monotonic()
        try:
            rows = _kv_step(tuple(token), position, kv_params, shape)
            size = _counts(shape, position)
            if rows.position != position:
                raise ValueError("upstream position differs from the input")
            if (len(rows.main_packed) != packed_stride
                    or len(rows.main_scales) != scale_stride
                    or len(rows.index_packed) != index_packed_stride
                    or len(rows.index_scales) != index_scale_stride):
                raise ValueError("upstream row length differs from its metadata")
            main_packed.extend(rows.main_packed)
            main_scales.extend(rows.main_scales)
            index_packed.extend(rows.index_packed)
            index_scales.extend(rows.index_scales)
            if (len(main_packed) != size["rows"] * packed_stride
                    or len(main_scales) != size["rows"] * scale_stride
                    or len(index_packed) != size["rows"] * index_packed_stride
                    or len(index_scales) != size["rows"] * index_scale_stride):
                raise ValueError("visible history length differs from position")
            history = ref_ratio1_attention.Ratio1AttentionHistory(
                tuple(local_history), tuple(main_packed), tuple(main_scales),
                ref_full_indexer.FullIndexerHistory(
                    tuple(index_packed), tuple(index_scales)))
            trace = _attention_trace(
                tuple(token), position, history, attention_params, shape)
            output = trace.output
            if (output.selection.pool.position != position
                    or output.selection.pool.visible_rows != size["rows"]):
                raise ValueError("candidate pool metadata differs from position")
            if len(output.selection.selected) != size["selected"]:
                raise ValueError("selected slot count differs from metadata")
            if len(output.selection.pool.blocks) != size["pool_blocks"]:
                raise ValueError("candidate block count differs from metadata")
            record = {
                "position": position, "n": size["n"], "rows": size["rows"],
                "selected_rows": size["selected"], "blocks": size["blocks"],
                "pool_blocks": size["pool_blocks"], "kv_position": position,
                "pool_position": output.selection.pool.position,
                "pool_visible": output.selection.pool.visible_rows,
                "kv_main_packed": tuple(rows.main_packed),
                "kv_main_scales": tuple(rows.main_scales),
                "kv_index_packed": tuple(rows.index_packed),
                "kv_index_scales": tuple(rows.index_scales),
                "hidden_bf16": tuple(output.hidden_bf16),
                "current_kv_bf16": tuple(output.current_kv_bf16),
                "selected": tuple(output.selection.selected),
                "candidate_blocks": tuple(output.selection.pool.blocks),
                **{name: tuple(getattr(trace, name)) for name in TRACE_FIELDS},
            }
            for name in ("selected", "candidate_blocks", "indices"):
                record[name] = tuple(value & 0xFFFFFFFF
                                     for value in record[name])
            record.update(_history_digests(
                main_packed, main_scales, index_packed, index_scales,
                local_history))
            counts = _field_counts(shape, position)
            for name, length in counts.items():
                if len(record[name]) != length:
                    raise ValueError(f"{name} length differs from its metadata")
            local_history.extend(output.current_kv_bf16)
            keep = (WINDOW - 1) * head_dim
            if len(local_history) > keep:
                del local_history[:len(local_history) - keep]
            records.append(record)
            if progress is not None:
                progress("oracle_step", position=position,
                         rows=size["rows"], selected=size["selected"],
                         seconds=round(time.monotonic() - started, 3))
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError(
                "oracle", f"position {position}: {error}") from None
    return records


def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _row_line(key, dtype, shape, path, offset, length):
    dimensions = ",".join(str(value) for value in shape)
    return f"row {key} {dtype} {dimensions} {_path_hex(path)} {offset} {length}"


def _head_line(op, shape, steps, trace):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    return (f"head {PROTOCOL} op={op} layer={LAYER} d={dim} r={rank} "
            f"a={heads} l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def conversion_descriptor(binding, output, shape=MODEL_SHAPE):
    shape = _shape(shape)
    lines = [_head_line("convert-woa", shape, 1, 0),
             _row_line("woa_weight", "f8e4m3", binding.tensors[WOA].shape,
                       binding.tensors[WOA].path, binding.tensors[WOA].offset,
                       binding.tensors[WOA].length),
             _row_line("woa_scale", "f8e8m0", binding.tensors[WOA_SCALE].shape,
                       binding.tensors[WOA_SCALE].path,
                       binding.tensors[WOA_SCALE].offset,
                       binding.tensors[WOA_SCALE].length),
             f"output {_path_hex(output)}"]
    return "\n".join(lines) + "\n"


def descriptor_text(binding, steps, trace, converted, shape, sequence):
    """Build the strict head-plus-20-row run descriptor for one mode."""
    shape = _shape(shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    lines = [_head_line("run", shape, steps, trace)]
    for name in RUN_ROWS:
        tensor = binding.tensors[name]
        lines.append(_row_line(
            SHORT[name], DTYPE_TOKEN[STORAGE[name]], tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    _ = (converted, sequence)
    return "\n".join(lines) + "\n"


def write_descriptor(path, text):
    target = Path(path).absolute()
    data = text.encode("utf-8")
    with target.open("xb") as output:
        output.write(data)
    return {"path": str(target), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def sequence_payload(tokens, shape=MODEL_SHAPE):
    """P58INP01 + steps + zero + steps*D raw BF16 little-endian codes."""
    dim, _, _, _, _, _, _, _ = _shape(shape)
    if any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token width differs from D")
    body = bytearray()
    for token in tokens:
        for code in token:
            body += int(code).to_bytes(2, "little")
    return MAGIC + struct.pack("<II", len(tokens), 0) + bytes(body)


def write_sequence(path, tokens, shape=MODEL_SHAPE):
    payload = sequence_payload(tokens, shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "steps": len(tokens)}


def write_inputs(path, tokens, shape=MODEL_SHAPE):
    """Named alias for the P58INP01 input sequence writer."""
    return write_sequence(path, tokens, shape)


class ConvertedWoA:
    """Verified converted BF16 payload plus its source/executor identity."""

    def __init__(self, path, size, sha256, codes, widened_sha256, process,
                 verification):
        self.path = path
        self.size = size
        self.sha256 = sha256
        self.codes = codes
        self.widened_sha256 = widened_sha256
        self.process = process
        self.verification = verification


def verify_conversion(binding, converted, shape=MODEL_SHAPE):
    """Stream every wo_a block through the independent Python dequantizer."""
    shape = _shape(shape)
    dim, _, heads, head_dim, groups, o_rank, _, _ = shape
    rows = groups * o_rank
    cols = heads * head_dim // groups
    weight = binding.tensors[WOA]
    scale = binding.tensors[WOA_SCALE]
    expected_bytes = rows * cols * 2
    if os.path.getsize(converted) != expected_bytes:
        raise ConsumptionError(
            "conversion", "converted payload byte length mismatch")
    digest = hashlib.sha256()
    comparisons = 0
    block = 32
    try:
        weight_fd = os.open(weight.path, os.O_RDONLY)
        scale_fd = os.open(scale.path, os.O_RDONLY)
        converted_fd = os.open(converted, os.O_RDONLY)
        try:
            scale_cols = cols // 32
            for row in range(0, rows, block):
                weight_raw = os.pread(
                    weight_fd, block * cols, weight.offset + row * cols)
                scale_raw = os.pread(
                    scale_fd, scale_cols, scale.offset + (row // block) * scale_cols)
                actual = os.pread(
                    converted_fd, 2 * block * cols, 2 * row * cols)
                if (len(weight_raw), len(scale_raw), len(actual)) != (
                        block * cols, scale_cols, 2 * block * cols):
                    raise ConsumptionError(
                        "short_read", f"wo_a conversion band row={row}")
                try:
                    expected = ref_dequant.dequantize_fp8_weights(
                        ref_dequant.Tensor(weight_raw, (block, cols)),
                        ref_dequant.Tensor(scale_raw, (1, scale_cols)),
                        output="bf16").data
                except (TypeError, ValueError, ArithmeticError) as error:
                    raise ConsumptionError(
                        "oracle", f"wo_a conversion row={row}: {error}") from None
                if any((value & 0x7F80) == 0x7F80 for value in expected):
                    raise ConsumptionError(
                        "conversion", f"wo_a row={row}: non-finite converted BF16")
                for index, value in enumerate(expected):
                    offset = 2 * index
                    got = actual[offset] | (actual[offset + 1] << 8)
                    if value != got:
                        raise ConsumptionError(
                            "conversion_mismatch",
                            f"wo_a row={row + index // cols} "
                            f"col={index % cols}: {value:#06x} != {got:#06x}")
                comparisons += len(expected)
                digest.update(actual)
        finally:
            os.close(weight_fd)
            os.close(scale_fd)
            os.close(converted_fd)
    except ConsumptionError:
        raise
    except OSError as error:
        raise ConsumptionError(
            "io", f"conversion verification: {error}") from None
    return {"elements": comparisons, "bytes": expected_bytes,
            "sha256": digest.hexdigest(), "pass": True,
            "reference": "ref/dequant.py::dequantize_fp8_weights(output='bf16')",
            "bands": rows // block, "block": block}


def _load_converted(path, binding, process, verification, shape=MODEL_SHAPE):
    data = Path(path).read_bytes()
    if len(data) % 2:
        raise ConsumptionError(
            "conversion", "converted BF16 payload is not 2-byte aligned")
    digest = hashlib.sha256(data).hexdigest()
    if (verification.get("sha256") != digest
            or verification.get("bytes") != len(data)):
        raise ConsumptionError(
            "identity", "converted payload changed after independent verification")
    codes = tuple(int.from_bytes(data[index:index + 2], "little")
                  for index in range(0, len(data), 2))
    _, widened_sha = base._widen_bf16(codes, "wo_a converted")
    shape = _shape(shape)
    rows = shape[4] * shape[5]
    cols = shape[2] * shape[3] // shape[4]
    if len(codes) != rows * cols:
        raise ConsumptionError(
            "conversion", "converted wo_a element count mismatch")
    return ConvertedWoA(
        str(Path(path).absolute()), len(data), digest, codes, widened_sha,
        process, verification)


def _capture(record, name, raw):
    raw = raw or b""
    record[name] = raw.decode("utf-8", errors="backslashreplace")
    record[name + "_hex"] = raw.hex()


def _execute_cli(executable, arguments, context, *, environment=None,
                 identity=None):
    record = {"context": context, "argv": [str(executable), *arguments],
              "returncode": None, "stdout": "", "stderr": "",
              "stdout_hex": "", "stderr_hex": "", "completed": False}
    if identity is not None:
        record["request"] = dict(identity)
    env = None
    if environment is not None:
        env = dict(os.environ)
        env.update({str(key): str(value) for key, value in environment.items()})
        record["environment"] = {key: env[key] for key in base._ENV_WHITELIST
                                 if key in env}
    try:
        proc = subprocess.run(
            [str(executable), *arguments], capture_output=True,
            timeout=EXECUTOR_TIMEOUT, env=env)
    except subprocess.TimeoutExpired as error:
        _capture(record, "stdout", error.stdout)
        _capture(record, "stderr", error.stderr)
        record.update(status="timeout", failure="timeout")
        raise EvidenceError(
            "executor", f"{context}: timed out", {"process": record}) from None
    except OSError as error:
        record.update(status="launch", stderr=str(error), failure="launch")
        raise EvidenceError(
            "executor", f"{context}: {error}", {"process": record}) from None
    _capture(record, "stdout", proc.stdout)
    _capture(record, "stderr", proc.stderr)
    record.update(status="exited", returncode=proc.returncode, completed=True)
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError(
            "executor", f"{context}: exited {proc.returncode}",
            {"process": record}) from None
    try:
        proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        record["failure"] = "encoding"
        raise EvidenceError(
            "protocol", f"{context}: stdout is not UTF-8",
            {"process": record}) from None
    if proc.stderr:
        record["failure"] = "stderr"
        raise EvidenceError(
            "executor", f"{context}: executor wrote to stderr",
            {"process": record}) from None
    return record


def _parse_conversion(text):
    if text.startswith("err "):
        kind = next((token[5:] for token in text.split()
                     if token.startswith("kind=")), "executor")
        raise ConsumptionError(kind, text)
    match = re.fullmatch(r"ok ; converted_bytes=([1-9][0-9]*)\n", text)
    if match is None:
        raise ConsumptionError("protocol", "malformed conversion response")
    return int(match.group(1))


def _convert(executable, binding, workdir, environment, shape, progress=None):
    output = Path(workdir) / CONVERTED_WO_A
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / "convert-woa.descriptor"
    text = conversion_descriptor(binding, output, shape)
    descriptor = write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", executor=str(executable))
    process = _execute_cli(
        executable, ["convert-woa", "--descriptor", str(descriptor_path)],
        "convert-woa", environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = _parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, shape)
        return _load_converted(output, binding, process, verification, shape)
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(
            error.code, error.detail, {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(
            wrapped.code, wrapped.detail, {"process": process}) from None


def _ordered_fields(tokens, names):
    if len(tokens) != len(names):
        raise ConsumptionError("protocol", "wrong response field count")
    values = {}
    for token, name in zip(tokens, names):
        prefix = name + "="
        if not token.startswith(prefix):
            raise ConsumptionError(
                "protocol", f"field order mismatch: expected {name}")
        values[name] = token[len(prefix):]
    return values


def _decimal(text, name):
    if _DECIMAL.fullmatch(text) is None:
        raise ConsumptionError("protocol", f"{name} is not unsigned decimal")
    if len(text) > 1 and text[0] == "0":
        raise ConsumptionError("protocol", f"{name} is not canonical decimal")
    return int(text)


def _decode_field(value, name, count, width):
    digits = width * 2
    if count == 0:
        if value:
            raise ConsumptionError(
                "protocol", f"{name}: expected an empty value list")
        return ()
    tokens = value.split(" ")
    if len(tokens) != count:
        raise ConsumptionError(
            "protocol", f"{name}: expected {count} values, got {len(tokens)}")
    if any(len(token) != digits or not _HEX.fullmatch(token) for token in tokens):
        raise ConsumptionError("protocol", f"{name}: wrong width or encoding")
    return tuple(int(token, 16) for token in tokens)


def read_response(text, binding, steps, trace=0, test_shape=False,
                  shape=MODEL_SHAPE):
    """Validate the strict executor response and decode one record per step."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or steps < 1):
        raise ConsumptionError("argument", "steps must be a positive integer")
    if binding is not None and tuple(shape) == MODEL_SHAPE:
        shape = tuple(binding.shape)
    shape = _shape(shape)
    if not text.endswith("\n") or "\r" in text:
        raise ConsumptionError(
            "protocol", "response must be LF-terminated without CR")
    lines = text[:-1].split("\n")
    if any(line == "" for line in lines):
        raise ConsumptionError("protocol", "response contains an empty line")
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    if len(lines) != steps + 1:
        raise ConsumptionError(
            "protocol", f"expected {steps + 1} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 14 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (("layer", LAYER), ("d", dim), ("r", rank),
                         ("a", heads), ("l", head_dim), ("g", groups),
                         ("o", o_rank), ("h", index_heads),
                         ("i", index_dim), ("steps", steps),
                         ("trace", trace)):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    counts = _field_counts(shape, 0)
    results = []
    for position in range(steps):
        counts = _field_counts(shape, position)
        names = STEP_ORDER + (TRACE_FIELDS if trace else ())
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        if _decimal(words[2], "step") != position:
            raise ConsumptionError(
                "protocol", f"step {position}: step number mismatch")
        values = _ordered_fields(parts[1:], names)
        record = {"position": position}
        size = _counts(shape, position)
        expected_meta = {
            "position": position, "n": size["n"], "rows": size["rows"],
            "selected_rows": size["selected"], "blocks": size["blocks"],
            "pool_blocks": size["pool_blocks"], "kv_position": position,
            "pool_position": position, "pool_visible": size["rows"],
        }
        for name in STEP_META:
            value = _decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in STEP_DIGESTS:
            if len(values[name]) != 16 or not _HEX.fullmatch(values[name]):
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} encoding")
            record[name] = int(values[name], 16)
        for name in (*STEP_VALUES, *(TRACE_FIELDS if trace else ())):
            record[name] = _decode_field(
                values[name], f"step {position}.{name}",
                counts[name], WIDTH[name])
        record["selected"] = tuple(value & 0xFFFFFFFF
                                   for value in record["selected"])
        record["candidate_blocks"] = tuple(
            value & 0xFFFFFFFF for value in record["candidate_blocks"])
        record["indices"] = tuple(
            value & 0xFFFFFFFF for value in record.get("indices", ()))
        results.append(record)
    return results


def _raw_unsigned(value, width):
    return int(value) & ((1 << (width * 8)) - 1)


def _bits_sha(values, width):
    digest = hashlib.sha256()
    for value in values:
        digest.update(_raw_unsigned(value, width).to_bytes(width, "little"))
    return digest.hexdigest()


def _is_nan(value, width):
    if width == 2:
        return (value & 0x7FFF) > 0x7F80
    if width == 4:
        return (value & 0x7FFFFFFF) > 0x7F800000
    return False


def _compare_nan_class(name, expected, actual, width):
    """Finite/Inf/signed-zero stay bit-exact; only NaN payloads compare by class."""
    if len(expected) != len(actual):
        raise ConsumptionError(
            "mismatch", f"{name}: length {len(actual)} != {len(expected)}")
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left == right:
            continue
        if _is_nan(left, width) and _is_nan(right, width):
            continue
        raise ConsumptionError(
            "mismatch", f"{name}[{index}]: expected {left:#x}, got {right:#x}")
    return {"elements": len(expected),
            "expected_sha256": _bits_sha(expected, width),
            "actual_sha256": _bits_sha(actual, width),
            "nan_class_only": True, "pass": True}


def _compare_int32(name, expected, actual):
    """Compare raw two's-complement bits so no negative value reaches to_bytes."""
    expected = tuple(_raw_unsigned(value, 4) for value in expected)
    actual = tuple(_raw_unsigned(value, 4) for value in actual)
    if len(expected) != len(actual):
        raise ConsumptionError(
            "mismatch", f"{name}: length {len(actual)} != {len(expected)}")
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            raise ConsumptionError(
                "mismatch", f"{name}[{index}]: expected {left:#010x}, "
                            f"got {right:#010x}")
    return {"elements": len(expected),
            "expected_sha256": _bits_sha(expected, 4),
            "actual_sha256": _bits_sha(actual, 4), "pass": True}


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Compare upstream rows, formal products, history identity and seams."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    shape = _shape(shape)
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        if got["position"] != want["position"]:
            raise ConsumptionError("protocol", "step position mismatch")
        stage = {}
        for name in STEP_META:
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        for name in STEP_DIGESTS:
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        for name in (*STEP_VALUES, *(TRACE_FIELDS if trace else ())):
            if name == "hidden_bf16":
                stage[name] = _compare_nan_class(
                    f"step {want['position']}.{name}", want[name], got[name],
                    WIDTH[name])
            elif WIDTH[name] == 4:
                stage[name] = _compare_int32(
                    f"step {want['position']}.{name}", want[name], got[name])
            else:
                stage[name] = base._compare_values(
                    f"step {want['position']}.{name}", want[name], got[name],
                    WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total, reports


def _hex_values(values, width):
    digits = width * 2
    return [f"{_raw_unsigned(value, width):0{digits}x}" for value in values]


def _step_report(record):
    report = {name: record[name] for name in STEP_META}
    for name in STEP_DIGESTS:
        report[name] = f"{record[name]:016x}"
    for name in (*STEP_VALUES, *TRACE_FIELDS):
        report[name] = _hex_values(record[name], WIDTH[name])
    return report


def _binding_report(binding):
    items = {}
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        item = {"name": name, "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": STORAGE[name]},
                "reads": [tensor.read]}
        if tensor.dtype == "BF16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        items[SHORT[name]] = item
    return items


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = base._read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")


def _payload_codes(descriptor, data, name):
    """Decode one re-read interval exactly as load_bindings did."""
    if descriptor.dtype == "BF16":
        codes = base._codes_from_bytes(data, name)
        if len(codes) != _product(descriptor.shape):
            raise ConsumptionError(
                "row_layout", f"{name}: element count mismatch")
        base._widen_bf16(codes, name)
        return codes
    if descriptor.dtype == "F32":
        if len(data) % 4:
            raise ConsumptionError(
                "row_layout", f"{name}: F32 payload is not 4-byte aligned")
        codes = tuple(int.from_bytes(data[index:index + 4], "little")
                      for index in range(0, len(data), 4))
        if len(codes) != _product(descriptor.shape):
            raise ConsumptionError(
                "row_layout", f"{name}: element count mismatch")
        if any((code & 0x7F800000) == 0x7F800000 for code in codes):
            raise ConsumptionError("payload", f"{name}: non-finite F32 payload")
        return codes
    codes = tuple(data)
    if len(codes) != _product(descriptor.shape):
        raise ConsumptionError("row_layout", f"{name}: byte count mismatch")
    if descriptor.dtype == "F8_E4M3" and any(code in (0x7F, 0xFF) for code in codes):
        raise ConsumptionError("payload", f"{name}: NaN weight code is not accepted")
    if descriptor.dtype == "F8_E8M0" and 0xFF in codes:
        raise ConsumptionError("payload", f"{name}: NaN scale code is not accepted")
    return codes


def _verify_binding_codes(binding, descriptors, digests):
    """Re-read every interval and prove binding.codes still equals its bytes."""
    if set(binding.tensors) != set(TENSOR_ORDER):
        raise ConsumptionError("identity", "binding tensor set changed")
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        tensor = binding.tensors[name]
        observed = (tensor.name, tensor.path, tensor.offset, tensor.length,
                    tensor.dtype, tuple(tensor.shape))
        selected = (descriptor.name, descriptor.path, descriptor.offset,
                    descriptor.length, descriptor.dtype,
                    tuple(descriptor.shape))
        if observed != selected:
            raise ConsumptionError(
                "identity", f"binding tensor differs from its snapshot: {name}")
        data, read = base._read_interval(descriptor, f"{name} codes")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")
        if tuple(_payload_codes(descriptor, data, name)) != tuple(tensor.codes):
            raise ConsumptionError(
                "identity", f"binding codes differ from payload bytes: {name}")


def _verify_converted_codes(converted, binding, shape=MODEL_SHAPE):
    """Prove converted.codes still equals the independently verified file."""
    data = Path(converted.path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    verification = converted.verification
    if (len(data) != converted.size or digest != converted.sha256
            or verification.get("sha256") != digest
            or verification.get("bytes") != len(data)
            or verification.get("pass") is not True):
        raise ConsumptionError(
            "identity", "converted payload differs from its verified artifact")
    codes = tuple(int.from_bytes(data[index:index + 2], "little")
                  for index in range(0, len(data), 2))
    if codes != tuple(converted.codes):
        raise ConsumptionError(
            "identity", "converted codes differ from the verified artifact")
    _, widened_sha = base._widen_bf16(codes, "wo_a converted")
    if widened_sha != converted.widened_sha256:
        raise ConsumptionError(
            "identity", "converted widening identity changed")


def _verify_material(binding, descriptors, digests, converted, shape):
    """Protect key callables and both in-memory payload identities."""
    _ = shape
    _callable_identity()
    _verify_binding_codes(binding, descriptors, digests)
    _verify_converted_codes(converted, binding)


def _file_sha256(path):
    return base._file_sha256(path)


def _source_records(executor_sources=None):
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    paths = [Path(path).absolute() for path in (_EXTRA_SOURCES if executor_sources is None
                                               else executor_sources)]
    extras = [(_SELF_PATH, _SELF_SHA256, "tools/ckpt_ratio1_attention.py")]
    extras += [(path, _EXTRA_SOURCES_INITIAL.get(path), path.relative_to(ROOT).as_posix()
                if path.is_relative_to(ROOT) else str(path))
               for path in paths]
    for path, loaded, relative in extras:
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        if loaded is None:
            raise ConsumptionError(
                "identity", f"source appeared after import: {relative}")
        sha256 = _file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    return sources


def _module_identities():
    if (globals().get("__spec__") is not _SELF_SPEC
            or globals().get("__loader__") is not _SELF_LOADER
            or Path(globals().get("__file__", "")).resolve() != _SELF_PATH):
        raise ConsumptionError(
            "identity", "tool module identity changed: loader/spec/file")
    if _SELF_SPEC is not None and (
            _SELF_SPEC.loader is not _SELF_LOADER
            or Path(_SELF_SPEC.origin).resolve() != _SELF_PATH):
        raise ConsumptionError("identity", "tool module identity changed: spec")
    if (sys.modules.get(_BASE_NAME) is not base
            or base.__loader__ is not _BASE_LOADER
            or base.__spec__ is not _BASE_SPEC
            or _BASE_SPEC.loader is not _BASE_LOADER
            or Path(_BASE_SPEC.origin) != _BASE_PATH
            or Path(base.__file__) != _BASE_PATH):
        raise ConsumptionError(
            "identity", "Compressor loader module identity changed")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    try:
        current = base._module_identities()
    except (RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise ConsumptionError("identity", str(error)) from None
    current[_BASE_NAME] = {
        "origin": str(_BASE_PATH), "source_sha256": _BASE_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_compressor.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_attention.py", "loader": "source-only"}
    return current


def _callable_state(targets):
    state = {}
    for label, module, name in targets:
        function = globals()[name] if module is None else getattr(module, name)
        code = getattr(function, "__code__", None)
        if not callable(function) or code is None:
            raise ConsumptionError(
                "identity", f"required callable is missing: {label}")
        defaults = (None if function.__defaults__ is None
                    else tuple(function.__defaults__))
        kwdefaults = (None if function.__kwdefaults__ is None
                      else dict(function.__kwdefaults__))
        state[label] = (function, code, defaults, kwdefaults)
    return state


_CALLABLE_TARGETS = (
    ("run", None, "run"),
    ("load_bindings", None, "load_bindings"),
    ("_selected_snapshot", None, "_selected_snapshot"),
    ("_identity", None, "_identity"),
    ("_module_identities", None, "_module_identities"),
    ("_source_records", None, "_source_records"),
    ("_self_source_check", None, "_self_source_check"),
    ("oracle_steps", None, "oracle_steps"),
    ("descriptor_text", None, "descriptor_text"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("_history_digests", None, "_history_digests"),
    ("verify_conversion", None, "verify_conversion"),
    ("_verify_binding_codes", None, "_verify_binding_codes"),
    ("_verify_converted_codes", None, "_verify_converted_codes"),
    ("_verify_material", None, "_verify_material"),
    ("_kv_step", None, "_kv_step"),
    ("_attention_trace", None, "_attention_trace"),
    ("_convert", None, "_convert"),
    ("_load_converted", None, "_load_converted"),
    ("_execute_cli", None, "_execute_cli"),
    ("_parse_conversion", None, "_parse_conversion"),
    ("_artifact_guard", None, "_artifact_guard"),
    ("ref.ratio1_kv.ratio1_kv", ref_ratio1_kv, "ratio1_kv"),
    ("ref.ratio1_kv._ratio1_kv", ref_ratio1_kv, "_ratio1_kv"),
    ("ref.ratio1_attention.trace_ratio1_attention", ref_ratio1_attention,
     "trace_ratio1_attention"),
    ("ref.ratio1_attention._ratio1_attention", ref_ratio1_attention,
     "_ratio1_attention"),
    ("ref.dequant.dequantize_fp8_weights", ref_dequant,
     "dequantize_fp8_weights"),
)


def _callable_identity():
    current = _callable_state(_CALLABLE_TARGETS)
    if set(current) != set(_CALLABLE_INITIAL):
        raise ConsumptionError("identity", "called function set changed")
    for label, value in current.items():
        initial = _CALLABLE_INITIAL[label]
        if (value[0] is not initial[0] or value[1] is not initial[1]
                or value[2] != initial[2] or value[3] != initial[3]):
            raise ConsumptionError(
                "identity", f"called function identity changed: {label}")
    report = {}
    for label, module, name in _CALLABLE_TARGETS:
        function = globals()[name] if module is None else getattr(module, name)
        code = function.__code__
        # CPython may quicken adaptive bytecode in place after a call, so
        # marshal.dumps(code) is not stable.  Function/code object identity is
        # checked above; this is a report fingerprint over stable metadata.
        fingerprint = hashlib.sha256(repr((
            code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_stacksize, code.co_flags,
            code.co_code, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_firstlineno, code.co_filename,
            code.co_name, code.co_qualname,
        )).encode("utf-8")).hexdigest()
        report[label] = {
            "module": __name__ if module is None else getattr(
                module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": fingerprint,
        }
    return report


def _self_source_check():
    """Prove the executing module code and every definition match the source."""
    source = _SELF_PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != _SELF_SHA256:
        raise RuntimeError("tool source changed before the execution self-check")
    compiled = compile(source, str(_SELF_PATH), "exec", dont_inherit=True)
    if _MODULE_FRAME_CODE != compiled:
        raise RuntimeError(
            "executing module code does not match the current source")
    top = {item.co_name: item for item in compiled.co_consts
           if isinstance(item, types.CodeType)
           and not item.co_name.startswith("<")}
    tree = ast.parse(source, filename=str(_SELF_PATH))
    top_functions = {}
    top_classes = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_functions[node.name] = top.get(node.name)
        elif isinstance(node, ast.ClassDef):
            top_classes[node.name] = top.get(node.name)
    if (len(top_functions) + len(top_classes) != len(top)
            or any(code is None for code in
                   (*top_functions.values(), *top_classes.values()))):
        raise RuntimeError("module-level definition set differs from its source")
    # Do not trust __module__: an attacker can spoof it.  Every top-level
    # definition must still be bound to the exact compiled code with this
    # module's globals, and no extra module-level function may appear.
    for name, expected in top_functions.items():
        function = globals().get(name)
        if (not isinstance(function, types.FunctionType)
                or function.__code__ != expected
                or function.__globals__ is not globals()):
            raise RuntimeError(
                f"executing function does not match its source: {name}")
    for name, value in globals().items():
        if isinstance(value, types.FunctionType) and name not in top_functions:
            raise RuntimeError(
                f"unexpected module-level executable global: {name}")
    for name, class_code in top_classes.items():
        klass = globals().get(name)
        if not isinstance(klass, type):
            raise RuntimeError(
                f"executing class does not match its source: {name}")
        methods = {item.co_name: item for item in class_code.co_consts
                   if isinstance(item, types.CodeType)}
        for member_name, member in vars(klass).items():
            if not isinstance(member, types.FunctionType):
                continue
            expected = methods.get(member_name)
            if (expected is None or member.__code__ != expected
                    or member.__globals__ is not globals()):
                raise RuntimeError(
                    f"executing method does not match its source: "
                    f"{name}.{member_name}")
    functions = {name: globals()[name] for name in top_functions}
    classes = {name: globals()[name] for name in top_classes}
    return {"path": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
            "functions": len(functions), "classes": len(classes),
            "module_code_matches_source": True,
            "code_matches_source": True}


def _identity(checkpoint, descriptors, executables, reference,
              executor_sources=None):
    try:
        self_code = _self_source_check()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(executor_sources),
            "modules": _modules(), "callables": _callable_identity(),
            "self_code": self_code,
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(
                checkpoint, descriptors, reference)}


def _modules():
    current = _module_identities()
    if current != _MODULE_INITIAL:
        raise ConsumptionError("identity", "loaded source closure changed")
    return current


_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__,
           sys.modules[name].__spec__)
    for name in base._MODULE_PATHS
    if name in sys.modules and name != __name__
}
_MODULE_INITIAL = _module_identities()


def _artifact_guard(record, name):
    path = Path(record["path"])
    try:
        size = path.stat().st_size
        sha256 = _file_sha256(path)
    except OSError as error:
        raise ConsumptionError(
            "identity", f"{name}: runtime artifact is unavailable: {error}") from None
    if size != record["bytes"] or sha256 != record["sha256"]:
        raise ConsumptionError(
            "identity", f"{name}: runtime artifact changed during the run")


def _verify_artifacts(sequence, converted=None, descriptors=None):
    _artifact_guard(sequence, "inputs")
    if converted is not None:
        _artifact_guard({"path": converted.path, "bytes": converted.size,
                         "sha256": converted.sha256}, "converted wo_a")
    for trace, record in (descriptors or {}).items():
        _artifact_guard(record, f"run descriptor trace={trace}")


def _boundary(report, start, current, point):
    if current != start:
        raise ConsumptionError(
            "identity", f"source, executor, or checkpoint identity changed at {point}")
    report["evidence_window"].setdefault("boundaries", []).append(
        {"point": point, "stable": True})
    return current


def _executor_list(executables, asan_exes):
    paths = []
    flags = {}
    values = [(item, False) for item in executables]
    values += [(item, True) for item in asan_exes]
    for item, is_asan in values:
        path = Path(item).absolute()
        key = str(path)
        if key not in flags:
            paths.append(path)
            flags[key] = bool(is_asan)
        elif is_asan:
            flags[key] = True
    if not paths:
        raise ConsumptionError("argument", "at least one --exe is required")
    if any(not path.is_file() for path in paths):
        raise ConsumptionError("io", "executor is not a file")
    return paths, flags


def _artifact_target(target, checkpoint):
    target = Path(target).absolute()
    if os.path.lexists(target):
        raise ConsumptionError(
            "argument", f"artifact target already exists: {target}")
    try:
        inside = target.resolve().is_relative_to(Path(checkpoint).resolve())
    except OSError as error:
        raise ConsumptionError(
            "io", f"cannot resolve artifact target: {error}") from None
    if inside:
        raise ConsumptionError("argument", "artifact target is inside checkpoint")
    return target


def _exclusive_write(directory, name, data):
    path = directory / name
    with path.open("xb") as output:
        output.write(data)
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def _save_process(directory, stem, request_text, process):
    if directory is None or process is None:
        return []
    files = [_exclusive_write(directory, f"{stem}.descriptor",
                              request_text.encode("utf-8"))]
    for name in ("stdout", "stderr"):
        try:
            raw = bytes.fromhex(process.get(name + "_hex", ""))
        except ValueError:
            raw = b""
        files.append(_exclusive_write(directory, f"{stem}.{name}.bin", raw))
    record = {key: process.get(key) for key in
              ("context", "argv", "status", "returncode", "completed",
               "failure", "request", "environment")}
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files.append(_exclusive_write(directory, f"{stem}.process.json", payload))
    return files


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, test_shape=False,
        artifacts=None, asan_exes=(), asan_preload=None, executor_env=None,
        executor_sources=None, progress=None):
    """Run the fixed layer.20 upstream-plus-attention consumption."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "stage": stage, "test_shape": bool(test_shape),
              "formal_clean": False, "steps": steps,
              "evidence_class": "none", "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder},
              "counts": {"bound_tensors": len(TENSOR_ORDER),
                         "run_rows": len(RUN_ROWS),
                         "converted_payloads": 0}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    workdir = None
    try:
        if stage not in ("formal", "worktree"):
            raise ConsumptionError("argument", "stage must be formal or worktree")
        shape = _shape(shape)
        if test_shape and shape not in SMALL_SHAPES:
            raise ConsumptionError(
                "argument", "synthetic shape is outside the executor set")
        if test_shape and stage == "formal":
            raise ConsumptionError(
                "argument", "synthetic shape cannot be formal evidence")
        if not test_shape and shape != MODEL_SHAPE:
            raise ConsumptionError(
                "argument", "non-test evidence fixes the model shape")
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or not MIN_STEPS <= steps <= MAX_STEPS):
            raise ConsumptionError(
                "argument",
                f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
        require_clean = stage == "formal"
        if stage == "formal":
            if (_FORMAL_CONSUMED or invocation != 1
                    or os.getpid() != _PROCESS_PID):
                raise ConsumptionError(
                    "argument",
                    "formal evidence requires a fresh process and its first run")
            _FORMAL_CONSUMED = True
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        if isinstance(asan_exes, (str, os.PathLike)):
            asan_exes = [asan_exes]
        executables, is_asan = _executor_list(executables, asan_exes)
        if executor_sources is not None:
            executor_sources = [Path(path).absolute() for path in executor_sources]
        preload = None
        if asan_preload is not None:
            preload = Path(asan_preload).absolute()
            if not preload.is_file():
                raise ConsumptionError("io", "asan preload is not a file")
            if not any(is_asan[str(path)] for path in executables):
                raise ConsumptionError(
                    "argument", "asan preload requires at least one --asan-exe")
        env_by_path = {}
        for key, value in (executor_env or {}).items():
            env_by_path[str(Path(key).absolute())] = dict(value)

        def child_environment(path):
            environment = dict(env_by_path.get(str(path), {}))
            if is_asan[str(path)] and preload is not None:
                environment["LD_PRELOAD"] = str(preload)
            return environment or None
        if artifacts is not None:
            artifact_directory = _artifact_target(artifacts, checkpoint)
            try:
                artifact_directory.mkdir(exist_ok=False)
            except FileExistsError:
                raise ConsumptionError(
                    "argument",
                    f"artifact target already exists: {artifact_directory}") from None
            except OSError as error:
                raise ConsumptionError(
                    "io", f"cannot create artifact target: {error}") from None
            report["artifacts"] = {
                "directory": str(artifact_directory),
                "raw": "descriptor/stdout/stderr/process records"}
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        if tuple(binding.shape) != tuple(shape):
            raise ConsumptionError(
                "identity", "binding shape differs from the selected snapshot")
        if (set(binding.tensors) != set(TENSOR_ORDER)
                or len(binding.tensors) != len(TENSOR_ORDER)):
            raise ConsumptionError(
                "identity", "binding tensor set differs from the selected snapshot")
        for name in TENSOR_ORDER:
            descriptor = descriptors[name]
            tensor = binding.tensors[name]
            observed = (tensor.name, tensor.path, tensor.offset, tensor.length,
                        tensor.dtype, tuple(tensor.shape))
            selected = (descriptor.name, descriptor.path, descriptor.offset,
                        descriptor.length, descriptor.dtype,
                        tuple(descriptor.shape))
            if observed != selected:
                raise ConsumptionError(
                    "identity",
                    f"binding tensor differs from the selected snapshot: {name}")
        report.update(
            checkpoint=str(binding.root), revision=binding.revision,
            layer=LAYER,
            shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                   "head_dim": shape[3], "groups": shape[4],
                   "o_rank": shape[5], "index_heads": shape[6],
                   "index_head_dim": shape[7]})
        report["binding"] = _binding_report(binding)
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic "
                      "BF16 recipe",
            "semantics": "artificial finite BF16 activations; the same x feeds "
                         "upstream ratio1_kv and ratio1_attention at each step; "
                         "no prior hidden becomes the next input",
        }
        report["inputs"] = [
            {"position": position, "elements": shape[0],
             "codes": [f"{code:04x}" for code in token],
             "sha256": _bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
        digests = _payload_digests(binding)
        note("binding", tensors=len(TENSOR_ORDER))

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0058-ratio1-attention-"))
        try:
            workdir.resolve().relative_to(root.resolve())
        except ValueError:
            pass
        else:
            raise ConsumptionError(
                "argument", "working directory is inside checkpoint")
        report["working_directory"] = str(workdir)
        report["working_artifacts"] = {
            "directory": str(workdir),
            "retention": "runtime-only temporary files; not repository evidence",
            "identities_survive_cleanup": True,
            "note": "descriptor, input sequence and converted payload are removed "
                    "after the run; path/bytes/sha256 records stay authoritative",
        }

        current_stage = "binding_verify"
        _verify_binding_codes(binding, descriptors, digests)
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_sequence(workdir / "inputs.bin", tokens, shape)
        report["sequence"] = sequence
        _artifact_guard(sequence, "inputs")
        if artifact_directory is not None:
            artifact_files.append(_exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", bytes=sequence["bytes"])

        current_stage = "conversion_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        _verify_artifacts(sequence)
        _verify_binding_codes(binding, descriptors, digests)
        current_stage = "conversion"
        converted = _convert(
            executables[0], binding, workdir,
            child_environment(executables[0]), shape, note)
        report["counts"]["converted_payloads"] = 1
        report["conversion"] = {
            "executor": str(executables[0]),
            "raw": {
                "weight": {
                    "name": WOA, "path": binding.tensors[WOA].path,
                    "offset": binding.tensors[WOA].offset,
                    "length": binding.tensors[WOA].length,
                    "payload_sha256": binding.tensors[WOA].payload_sha256},
                "scale": {
                    "name": WOA_SCALE, "path": binding.tensors[WOA_SCALE].path,
                    "offset": binding.tensors[WOA_SCALE].offset,
                    "length": binding.tensors[WOA_SCALE].length,
                    "payload_sha256": binding.tensors[WOA_SCALE].payload_sha256},
            },
            "converted": {"path": converted.path, "bytes": converted.size,
                          "sha256": converted.sha256,
                          "widened_sha256": converted.widened_sha256},
            "verification": converted.verification,
            "all_finite": True,
            "process": converted.process,
        }
        report["processes"].append(converted.process)
        current_stage = "conversion_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence, converted)
        _verify_binding_codes(binding, descriptors, digests)
        _verify_converted_codes(converted, binding)
        note("conversion_done", bytes=converted.size)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence, converted)
        _verify_material(binding, descriptors, digests, converted, shape)
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, converted, shape, note)
        report["oracle"] = {
            "source": "ref/ratio1_kv.py::ratio1_kv (formal row production) + "
                      "ref/ratio1_attention.py::trace_ratio1_attention",
            "steps": steps, "upstream_calls": steps, "attention_trace_calls": steps,
            "reuse": "one fresh upstream call and one fresh attention trace per "
                     "position shared by ordinary/trace and every executor",
            "history": "formal upstream rows append N=p+1; formal current_kv "
                       "maintains the recent W-1 SWA rows",
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence, converted)
        _verify_binding_codes(binding, descriptors, digests)
        _verify_converted_codes(converted, binding)
        note("oracle_done", steps=steps)

        total = 0
        descriptors_text = {}
        descriptor_texts = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, converted, shape, sequence)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptors_text[trace] = write_descriptor(target, text)
            descriptor_texts[trace] = text
            if artifact_directory is not None:
                artifact_files.append(_exclusive_write(
                    artifact_directory, f"run-trace{trace}.descriptor",
                    text.encode("utf-8")))
        _verify_artifacts(sequence, converted, descriptors_text)
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": _file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            report["executors"].append(record)
            child_env = child_environment(executable)
            for trace in (0, 1):
                descriptor = descriptors_text[trace]
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, converted, descriptors_text)
                _verify_binding_codes(binding, descriptors, digests)
                _verify_converted_codes(converted, binding)
                current_stage = f"execute:{executable}:trace={trace}"
                try:
                    process = _execute_cli(
                        executable,
                        ["run", "--descriptor", descriptor["path"],
                         "--inputs", sequence["path"],
                         "--converted-wo-a", converted.path,
                         "--trace", str(trace)],
                        current_stage, environment=child_env,
                        identity={"descriptor": descriptor,
                                  "inputs": sequence,
                                  "converted_wo_a": {
                                      "path": converted.path,
                                      "bytes": converted.size,
                                      "sha256": converted.sha256}})
                except EvidenceError as error:
                    failed = error.report.get("process") if error.report else None
                    if failed is not None:
                        report["processes"].append(failed)
                        try:
                            artifact_files.extend(_save_process(
                                artifact_directory,
                                f"exec{number}-trace{trace}",
                                descriptor_texts[trace], failed))
                        except OSError:
                            pass
                    raise
                report["processes"].append(process)
                artifact_files.extend(_save_process(
                    artifact_directory, f"exec{number}-trace{trace}",
                    descriptor_texts[trace], process))
                mode = {"trace": trace, "asan": asan, "process": process,
                        "pass": False}
                record["modes"].append(mode)
                current_stage = f"executor_after:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, converted, descriptors_text)
                _verify_binding_codes(binding, descriptors, digests)
                _verify_converted_codes(converted, binding)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = read_response(
                    process["stdout"], binding, steps, trace, test_shape, shape)
                comparisons, fields = compare_run(parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, converted, descriptors_text)
        _verify_converted_codes(converted, binding)
        end = _identity(root, descriptors, executables, reference,
                        executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        evidence_class = base._evidence_class(stage, test_shape)
        formal_clean = bool(
            stage == "formal" and not test_shape
            and tuple(shape) == MODEL_SHAPE
            and not end["git"]["dirty"]
            and report["evidence_window"]["stable"])
        if formal_clean:
            evidence_class = "formal_clean"
        if artifact_directory is not None:
            report["artifacts"].update(files=artifact_files,
                                       raw="descriptor/stdout/stderr/process records")
        report.update(
            {"pass": True, **end["git"], "payload_digests": digests,
             "comparisons": {"total": total}, "formal_clean": formal_clean,
             "evidence_class": evidence_class})
        note("done", comparisons=total, evidence_class=evidence_class)
        _callable_identity()
        return report
    except ConsumptionError as error:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(files=artifact_files)
        failure = base._failure_report(report, error, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(error.code, error.detail, failure) from None
    except (OSError, ValueError, TypeError) as error:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
        wrapped = ConsumptionError("io", str(error))
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(files=artifact_files)
        failure = base._failure_report(report, wrapped, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(wrapped.code, wrapped.detail, failure) from None


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0058 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True,
                        type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path,
                        help="executor marked ASan; may also repeat --exe")
    parser.add_argument("--asan-preload", default=None, type=Path,
                        help="library preloaded only in marked child processes")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"token count in [{MIN_STEPS}, {MAX_STEPS}]")
    parser.add_argument("--stage", choices=("worktree", "formal"),
                        default="worktree",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--executor-source", action="append", default=[], type=Path,
                        help="executor C++ source/header for the identity window")
    parser.add_argument("--report", dest="report_path", required=True, type=Path,
                        help="new JSON report path")
    parser.add_argument("--artifacts", type=Path, default=None,
                        help="new directory for raw per-process evidence")
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.report_path)
        report = run(args.checkpoint, args.reference, args.exe,
                     steps=args.steps, stage=args.stage,
                     artifacts=args.artifacts, asan_exes=args.asan_exe,
                     asan_preload=args.asan_preload,
                     executor_sources=args.executor_source or None,
                     progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        base._write_report(target, report)
    except ConsumptionError as error:
        report = (error.report
                  if isinstance(error, EvidenceError) and error.report else {
                      "plan": PLAN, "pass": False, "formal_clean": False,
                      "evidence_class": "none",
                      "failure": {"code": error.code, "detail": error.detail,
                                  "stage": "main"}})
        report["evidence_class"] = "none"
        report["formal_clean"] = False
        report["command"] = [sys.executable, *sys.argv]
        if target is not None:
            try:
                base._write_report(target, report)
            except OSError as failure:
                print(f"RESULT FAIL {error}; report: {failure}", file=sys.stderr)
                return 2
        print(f"RESULT FAIL {error}", file=sys.stderr)
        return 2 if error.code in ("argument", "io", "dirty", "identity") else 1
    except OSError as error:
        failure = {"plan": PLAN, "pass": False, "formal_clean": False,
                   "evidence_class": "none",
                   "failure": {"code": "io", "detail": str(error),
                               "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0058 layer.{LAYER}: 20 bound tensors / 20 run rows / "
          f"{report['counts']['converted_payloads']} converted payload(s); "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


_CALLABLE_INITIAL = _callable_state(_CALLABLE_TARGETS)
_SELF_CODE = _self_source_check()


if __name__ == "__main__":
    sys.exit(main())
