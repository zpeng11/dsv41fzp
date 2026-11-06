#!/usr/bin/env python3
"""P0066 layer.20 Full -> layer.21 ratio-1 Reuse residual-sublayer parity.

One fresh composition reference advances two independent artificial finite BF16
sequences from their own canonical empty states.  Per position the layer.20 Full
runtime borrows nothing and commits its returned state; the layer.21 Reuse
sublayer takes an artificial residual and explicit non-default incoming pre,
borrows the source's already-committed main prefix plus its formal selection,
and commits its own residual/pre/current-KV and local window.  The tool never
appends a row, rolls a window, feeds a residual back as the next token, or
updates any state by hand.

The accepted P0058/P0061/P0064 binding, bounded-read, source-only import,
``wo_a`` conversion, independent dequant verification, identity and timing
conventions are reused.  Only ``layers.21.attn`` and
``layers.21.hc_attn_{fn,scale,base}`` / ``attn_norm.weight`` are added; layer.24
is never bound or executed.  Each role's ``wo_a`` is converted and independently
verified exactly once.

``stage="formal"`` requires a fresh clean process, the complete model shape and
a stable source/executor/checkpoint window.  ``stage="worktree"`` is explicitly
non-formal.  ``sample=True`` is a separate non-formal one-step, one-executor,
trace=1 entry for bounded sampling.  The bare ``run()`` API has no wall-clock
guard; the hard deadline belongs only to the supervised CLI entry, where
sampling defaults to 900 s and a formal run requires an explicit budget.  Exit:
0 pass, 1 validation or parity failure, 2 argument, I/O, dirty, identity or
supervisor failure; never skip.
"""

import argparse
import ast
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
import tempfile
import time
import types

_MODULE_FRAME_CODE = sys._getframe().f_code

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_HELPERS = {}


def _load_helper(name, relative):
    if name in sys.modules:
        raise RuntimeError(f"required helper was loaded before this tool: {name}")
    path = ROOT / relative
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()

    class SourceLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"helper source changed before execution: {name}")
            module.__file__ = str(path)
            exec(compile(source, str(path), "exec", dont_inherit=True),
                 module.__dict__)

    loader = SourceLoader()
    spec = importlib.machinery.ModuleSpec(name, loader, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        loader.exec_module(module)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"helper source changed during execution: {name}")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    _HELPERS[name] = (module, loader, spec, path, digest)
    return module


if "tools.ckpt_ratio1_attention_sublayer" in sys.modules:
    raise RuntimeError("ratio-1 Full sublayer was loaded before this tool")
p0064 = _load_helper("tools.ckpt_ratio1_attention_sublayer",
                     "tools/ckpt_ratio1_attention_sublayer.py")
source_evidence_tool = _load_helper(
    "tools._ratio1_reuse_sublayer_source", "tools/_ratio1_reuse_sublayer_source.py")
base, inv = p0064.base, p0064.inv
attention_tool = p0064.attention_tool
ref_runtime = p0064.ref_runtime
ref_mhc = p0064.ref_mhc
ConsumptionError, EvidenceError = p0064.ConsumptionError, p0064.EvidenceError

_FRESH_REFERENCE = (
    "ref.ratio1_reuse_attention",
    "ref.ratio1_reuse_attention_runtime",
    "ref.ratio1_reuse_attention_sublayer",
)
_PRELOADED_REFERENCE = [name for name in _FRESH_REFERENCE if name in sys.modules]
if _PRELOADED_REFERENCE:
    raise RuntimeError(
        "required reuse reference modules were loaded before this tool: "
        + ", ".join(_PRELOADED_REFERENCE))
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import ratio1_reuse_attention as ref_reuse  # noqa: E402
    from ref import ratio1_reuse_attention_runtime as ref_reuse_runtime  # noqa: E402
    from ref import ratio1_reuse_attention_sublayer as ref_sublayer  # noqa: E402
    from ref.candidate_indexer import CandidatePool, CandidateIndexerOutput  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)
_MISSING_REFERENCE = [name for name in _FRESH_REFERENCE if name not in sys.modules]
if _MISSING_REFERENCE:
    raise RuntimeError(
        f"required reuse references were not imported: {_MISSING_REFERENCE}")

PLAN = "P0066"
PROGRAM = "ratio1_reuse_attention_sublayer_ckpt_exec"
PROTOCOL = "p0066-ratio1-reuse-attention-sublayer-ckpt-v1"
MAGIC = b"P66SEQ01"
SOURCE_LAYER = 20
REUSE_LAYER = 21
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 1, p0064.MAX_STEPS
MIN_EVIDENCE_STEPS = 5
MODEL_SHAPE = p0064.MODEL_SHAPE
REUSE_MODEL_SHAPE = tuple(MODEL_SHAPE[:6])
SMALL_SHAPES = p0064.SMALL_SHAPES
WINDOW, TOPK = p0064.WINDOW, p0064.TOPK
H, MIX = p0064.H, p0064.MIX

_R_PREFIX = f"layers.{REUSE_LAYER}.attn"
R_WQA = f"{_R_PREFIX}.wq_a.weight"
R_WQA_SCALE = f"{_R_PREFIX}.wq_a.scale"
R_WQB = f"{_R_PREFIX}.wq_b.weight"
R_WQB_SCALE = f"{_R_PREFIX}.wq_b.scale"
R_WKV = f"{_R_PREFIX}.wkv.weight"
R_WKV_SCALE = f"{_R_PREFIX}.wkv.scale"
R_WOA = f"{_R_PREFIX}.wo_a.weight"
R_WOA_SCALE = f"{_R_PREFIX}.wo_a.scale"
R_WOB = f"{_R_PREFIX}.wo_b.weight"
R_WOB_SCALE = f"{_R_PREFIX}.wo_b.scale"
R_QNORM = f"{_R_PREFIX}.q_norm.weight"
R_KVNORM = f"{_R_PREFIX}.kv_norm.weight"
R_SINK = f"{_R_PREFIX}.attn_sink"

SOURCE_TENSOR_ORDER = p0064.previous.TENSOR_ORDER
if len(SOURCE_TENSOR_ORDER) != 20:
    raise RuntimeError("source layer.20 tensor inventory changed")
REUSE_TENSOR_ORDER = (
    R_WQA, R_WQA_SCALE, R_WQB, R_WQB_SCALE, R_WKV, R_WKV_SCALE,
    R_WOA, R_WOA_SCALE, R_WOB, R_WOB_SCALE, R_QNORM, R_KVNORM, R_SINK,
)
if len(REUSE_TENSOR_ORDER) != 13:
    raise RuntimeError("reuse layer.21 tensor inventory changed")
HC_PREFIX = f"layers.{REUSE_LAYER}.hc_attn"
HC_FN = f"{HC_PREFIX}_fn"
HC_SCALE = f"{HC_PREFIX}_scale"
HC_BASE = f"{HC_PREFIX}_base"
NORM_NAME = f"layers.{REUSE_LAYER}.attn_norm.weight"
HC_ORDER = (HC_FN, HC_SCALE, HC_BASE, NORM_NAME)
_HC_ACCEPTED = {
    HC_FN: frozenset({"F32", "BF16"}),
    HC_SCALE: frozenset({"F32", "BF16"}),
    HC_BASE: frozenset({"F32", "BF16"}),
    NORM_NAME: frozenset({"BF16"}),
}
TENSOR_ORDER = (*SOURCE_TENSOR_ORDER, *REUSE_TENSOR_ORDER, *HC_ORDER)
if len(TENSOR_ORDER) != 37 or len(set(TENSOR_ORDER)) != 37:
    raise RuntimeError("fixed P0066 tensor inventory must be 37")
_REUSE_TO_SOURCE = dict(zip(REUSE_TENSOR_ORDER, SOURCE_TENSOR_ORDER[:13]))

RUN_KEYS = dict(p0064.previous.SHORT)
RUN_KEYS.update({
    R_WQA: "reuse_wqa_weight", R_WQA_SCALE: "reuse_wqa_scale",
    R_WQB: "reuse_wqb_weight", R_WQB_SCALE: "reuse_wqb_scale",
    R_WKV: "reuse_wkv_weight", R_WKV_SCALE: "reuse_wkv_scale",
    R_WOA: "reuse_woa_weight", R_WOA_SCALE: "reuse_woa_scale",
    R_WOB: "reuse_wob_weight", R_WOB_SCALE: "reuse_wob_scale",
    R_QNORM: "reuse_qnorm_weight", R_KVNORM: "reuse_kvnorm_weight",
    R_SINK: "reuse_sink",
})
RUN_KEYS.update({
    HC_FN: "hc_fn", HC_SCALE: "hc_scale", HC_BASE: "hc_base",
    NORM_NAME: "attn_norm",
})
SHORT = RUN_KEYS
DTYPE_TOKEN = attention_tool.DTYPE_TOKEN
STORAGE = dict(p0064.previous.STORAGE)
for _name in REUSE_TENSOR_ORDER:
    STORAGE[_name] = p0064.previous.STORAGE[_REUSE_TO_SOURCE[_name]]
del _name

_ROLE_OPERATION = {"source": "convert-source-woa",
                   "reuse": "convert-reuse-woa"}
_ROLE_TENSORS = {
    "source": (SOURCE_TENSOR_ORDER[6], SOURCE_TENSOR_ORDER[7],
               "woa_weight", "woa_scale"),
    "reuse": (R_WOA, R_WOA_SCALE, "woa_weight", "woa_scale"),
}
CONVERTED_NAMES = {"source": "wo_a.source.bf16",
                   "reuse": "wo_a.reuse.bf16"}
ROLES = ("source", "reuse")

STEP_META = ("next", "pool_position", "pool_visible", "r_next",
             "r_selection_position", "r_selection_visible")
STEP_ORDER = (
    "main_packed", "main_scales", "index_packed", "index_scales",
    "swa_bf16", "hidden_bf16", "current_kv_bf16", "selected",
    "candidate_blocks", "r_swa_bf16", "r_residual_bf16",
    "r_next_pre_bits", "r_current_kv_bf16", "r_selected",
)
TRACE_FIELDS = ("collapsed_bf16", "normalized_bf16",
                "attention_hidden_bf16")
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4, "r_next": 4,
    "r_selection_position": 4, "r_selection_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1,
    "index_scales": 1, "swa_bf16": 2, "hidden_bf16": 2,
    "current_kv_bf16": 2, "selected": 4, "candidate_blocks": 4,
    "r_swa_bf16": 2, "r_residual_bf16": 2, "r_next_pre_bits": 4,
    "r_current_kv_bf16": 2, "r_selected": 4,
    "collapsed_bf16": 2, "normalized_bf16": 2,
    "attention_hidden_bf16": 2,
}
WIDTH = FIELD_WIDTH
HEADER_FIELDS = ("op", "source", "reuse", "d", "r", "a", "l", "g", "o",
                 "h", "i", "steps", "trace")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_SUPERVISOR_PATH = (ROOT / "tools/_ratio1_reuse_sublayer_supervisor.py").resolve()
_SUPERVISOR_SHA256 = hashlib.sha256(_SUPERVISOR_PATH.read_bytes()).hexdigest()
_SUPERVISOR = _load_helper(
    "tools._ratio1_reuse_sublayer_supervisor",
    "tools/_ratio1_reuse_sublayer_supervisor.py")
_EXECUTOR_PATH = (ROOT / "tests/attn/"
                         "ratio1_reuse_attention_sublayer_ckpt_exec.cpp")
_DEFAULT_EXECUTOR_SOURCES = (
    "tests/attn/ratio1_reuse_attention_sublayer_ckpt_exec.cpp",
)
_EXTRA_GLOBS = (
    ("tests/attn", ("ratio1_reuse_attention_sublayer_ckpt_*.cpp",
                    "ratio1_reuse_attention_sublayer_ckpt_*.h")),
)
_PROCESS_PID = os.getpid()
_RUN_COUNT = 0
_FORMAL_CONSUMED = False
_SANITIZER_KEYS = p0064._SANITIZER_KEYS
_PRE_BITS = p0064._PRE_BITS
_INPUT_RECIPE = {
    "source": "accepted finite deterministic BF16 token row per position",
    "reuse_residual": "copy=0..3,column=0..D-1; "
                      "sign=((column+2*copy+position)%5==0); "
                      "exponent=120+((column//32+copy+position)%6); "
                      "fraction=(29*column+17*copy+3+11*position)%128",
    "incoming_pre_fp32_bits": list(_PRE_BITS),
    "encoding": "P66SEQ01 + steps + reserved=0, then per step row-major "
                "[D] source BF16 uint16, [H,D] reuse residual BF16 uint16 "
                "and [H] incoming pre FP32 uint32, little-endian",
}

_FRESH_REFERENCE_PATHS = {
    "ref.ratio1_reuse_attention": ROOT / "ref/ratio1_reuse_attention.py",
    "ref.ratio1_reuse_attention_runtime":
        ROOT / "ref/ratio1_reuse_attention_runtime.py",
    "ref.ratio1_reuse_attention_sublayer":
        ROOT / "ref/ratio1_reuse_attention_sublayer.py",
}
_FRESH_REFERENCE_INITIAL = {
    name: hashlib.sha256(path.read_bytes()).hexdigest()
    for name, path in _FRESH_REFERENCE_PATHS.items()
}


def _extra_sources_initial():
    paths = {ROOT / relative for relative in _DEFAULT_EXECUTOR_SOURCES}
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

_shape = p0064._shape
_counts = p0064.previous._counts
_decimal = p0064._decimal
_decode_field = p0064._decode_field
_ordered_fields = p0064._ordered_fields
_compare_int32 = p0064._compare_int32
_hex_values = p0064._hex_values
_stat_identity = p0064._stat_identity
_file_sha256 = base._file_sha256
_file_identity = base._file_identity
_artifact_guard = p0064._artifact_guard
_artifact_target = p0064._artifact_target
_converted_guard = p0064._converted_guard
_write_report = p0064._write_report
_save_process = p0064._save_process
_execute_timed = p0064._execute_timed
_executor_list = p0064._executor_list
_boundary = p0064._boundary
_evidence_class = base._evidence_class
_check_clean = base._check_clean
_launch = p0064._launch
_child_environment = p0064._child_environment
_fingerprint_codes = p0064._fingerprint_codes
_residual_row = p0064._residual_row
_hc_fp32_bits = p0064._hc_fp32_bits
_tensor_length = p0064._tensor_length
_write_descriptor = p0064.previous.write_descriptor


class _Phase:
    """Expose an operation before it starts and preserve its elapsed outcome."""

    def __init__(self, progress, phase, **detail):
        self.progress = progress
        self.phase = phase
        self.detail = detail

    def __enter__(self):
        self.started = time.monotonic()
        if self.progress is not None:
            self.progress(self.phase, event="begin", **self.detail)
        return self

    def __exit__(self, kind, value, traceback):
        if self.progress is not None:
            try:
                self.progress(self.phase, event="error" if kind else "end",
                              elapsed_seconds=round(time.monotonic() - self.started, 6),
                              **self.detail)
            except BaseException:
                if kind is None:
                    raise
        return False


def _verify_converted_codes(converted, binding, shape=MODEL_SHAPE, *, checks=None):
    """Recheck bytes at every boundary; decode unchanged immutable codes once."""
    if checks is None:
        return attention_tool._verify_converted_codes(converted, binding, shape)
    verification = converted.verification
    metadata = (str(converted.path), converted.size, converted.sha256,
                converted.widened_sha256, verification.get("sha256"),
                verification.get("bytes"), verification.get("pass"))
    key = str(converted.path)
    previous = checks["converted"].get(key)
    if previous is not None and (
            previous[0] is not converted or previous[1] is not converted.codes
            or previous[2] is not verification or previous[3] != metadata):
        raise ConsumptionError("identity", "converted in-memory identity changed")
    data = Path(converted.path).read_bytes()
    checks["counts"]["converted_reads"] += 1
    digest = hashlib.sha256(data).hexdigest()
    if (len(data) != converted.size or digest != converted.sha256
            or verification.get("sha256") != digest
            or verification.get("bytes") != len(data)
            or verification.get("pass") is not True):
        raise ConsumptionError(
            "identity", "converted payload differs from its verified artifact")
    if previous is None:
        if type(converted.codes) is not tuple or any(
                type(value) is not int for value in converted.codes):
            raise ConsumptionError("identity", "converted codes must be immutable integers")
        codes = tuple(int.from_bytes(data[index:index + 2], "little")
                      for index in range(0, len(data), 2))
        checks["counts"]["converted_decodes"] += 1
        if codes != converted.codes:
            raise ConsumptionError(
                "identity", "converted codes differ from the verified artifact")
        _, widened_sha = base._widen_bf16(codes, "wo_a converted")
        if widened_sha != converted.widened_sha256:
            raise ConsumptionError("identity", "converted widening identity changed")
        checks["converted"][key] = (
            converted, converted.codes, verification, metadata)


def _reuse_layout(shape=MODEL_SHAPE):
    """Return the layer.21 raw layout by substituting the accepted rows."""
    shape = _shape(shape)
    source = p0064.previous.expected_layout(shape)
    layout = {name: source[_REUSE_TO_SOURCE[name]]
              for name in REUSE_TENSOR_ORDER}
    layout.update(_hc_layout(shape))
    return layout


def _raw_binding_records(root, names, layout):
    """Independently parse the raw index and safetensors entries for names."""
    root = Path(root).absolute()
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError(
                "descriptor", "raw index weight_map is not an object")
        records = {}
        for name in names:
            shard_name = weight_map.get(name)
            if not isinstance(shard_name, str):
                raise ConsumptionError("descriptor", f"raw index missing {name}")
            if (not shard_name or Path(shard_name).name != shard_name
                    or shard_name in (".", "..")):
                raise ConsumptionError(
                    "descriptor", f"unsafe raw shard name for {name}")
            path = (root / shard_name).absolute()
            with path.open("rb") as source:
                prefix = source.read(8)
                if len(prefix) != 8:
                    raise ConsumptionError(
                        "descriptor", f"short raw header: {path}")
                header_length = int.from_bytes(prefix, "little")
                if header_length > inv.MAX_HEADER_BYTES:
                    raise ConsumptionError(
                        "descriptor", f"raw header too large: {path}")
                raw = source.read(header_length)
                if len(raw) != header_length:
                    raise ConsumptionError(
                        "descriptor", f"short raw header: {path}")
            header = json.loads(raw.decode("utf-8"),
                                object_pairs_hook=inv._reject_duplicates,
                                parse_constant=inv._reject_constant)
            entry = header.get(name) if isinstance(header, dict) else None
            if (not isinstance(entry, dict)
                    or set(entry) != {"dtype", "shape", "data_offsets"}):
                raise ConsumptionError(
                    "descriptor", f"invalid raw header entry for {name}")
            dtype, tensor_shape, offsets = (
                entry["dtype"], entry["shape"], entry["data_offsets"])
            if (not isinstance(dtype, str)
                    or not isinstance(tensor_shape, list)
                    or not all(isinstance(value, int)
                               and not isinstance(value, bool)
                               and value >= 0 for value in tensor_shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or not all(isinstance(value, int)
                               and not isinstance(value, bool)
                               and value >= 0 for value in offsets)
                    or offsets[1] < offsets[0]):
                raise ConsumptionError(
                    "descriptor", f"malformed raw metadata for {name}")
            _, wanted_shape, storage, _ = layout[name]
            accepted = _HC_ACCEPTED.get(name, frozenset({storage}))
            if (dtype not in accepted or tuple(tensor_shape) != wanted_shape
                    or offsets[1] - offsets[0]
                    != _tensor_length(wanted_shape, dtype)):
                raise ConsumptionError(
                    "descriptor",
                    f"{name}: raw header dtype/shape/length mismatch "
                    f"({dtype} {tensor_shape} {offsets[1] - offsets[0]})")
            records[name] = base.TensorDescriptor(
                name, str(path), 8 + header_length + offsets[0],
                offsets[1] - offsets[0], dtype, tuple(tensor_shape))
        return records
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            inv.CheckError, AttributeError) as exc:
        raise ConsumptionError(
            "descriptor", f"raw metadata parse failed: {exc}") from None


def _selected_snapshot(checkpoint, reference, shape):
    """Select the accepted twenty, the thirteen layer.21 and four HC rows."""
    shape = _shape(shape)
    root, revision, descriptors = p0064.previous._selected_snapshot(
        checkpoint, reference, shape)
    layout = _reuse_layout(shape)
    raw = _raw_binding_records(root, (*REUSE_TENSOR_ORDER, *HC_ORDER), layout)
    descriptors.update(raw)
    if tuple(descriptors) != TENSOR_ORDER or len(descriptors) != 37:
        raise ConsumptionError(
            "descriptor", "combined tensor order differs from the fixed list")
    return root, revision, descriptors


def expected_layout(shape=MODEL_SHAPE):
    """Return all thirty-seven tensors; HC defaults to F32 storage."""
    shape = _shape(shape)
    layout = {
        name: (runtime, tuple(tensor_shape), storage, nbytes)
        for name, (runtime, tensor_shape, storage, nbytes)
        in p0064.previous.expected_layout(shape).items()
    }
    for name in REUSE_TENSOR_ORDER:
        layout[name] = p0064.previous.expected_layout(shape)[_REUSE_TO_SOURCE[name]]
    layout.update(_hc_layout(shape))
    if tuple(layout) != TENSOR_ORDER or len(layout) != 37:
        raise ConsumptionError(
            "structure", "combined layout must list exactly thirty-seven tensors")
    return layout


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE,
                  shape=MODEL_SHAPE):
    """Read all thirty-seven tensors once and record their real storage dtype."""
    shape = _shape(shape)
    root, revision, descriptors = _selected_snapshot(
        checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        codes = attention_tool._payload_codes(descriptor, data, name)
        widened_sha = None
        if descriptor.dtype == "BF16":
            _, widened_sha = base._widen_bf16(codes, name)
        tensors[name] = base.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape,
            tuple(codes), hashlib.sha256(data).hexdigest(), widened_sha, read)
    return base.Binding(root, revision, shape, tensors)


def _hc_layout(shape=MODEL_SHAPE):
    dim = _shape(shape)[0]
    return {
        HC_FN: ("float32", (MIX, H * dim), "F32", MIX * H * dim * 4),
        HC_SCALE: ("float32", (3,), "F32", 3 * 4),
        HC_BASE: ("float32", (MIX,), "F32", MIX * 4),
        NORM_NAME: ("bfloat16", (dim,), "BF16", dim * 2),
    }


def _hc_params(binding, shape):
    dim = _shape(shape)[0]
    hc = ref_mhc.HcParams(
        dim, _hc_fp32_bits(binding.tensors[HC_FN]),
        _hc_fp32_bits(binding.tensors[HC_SCALE]),
        _hc_fp32_bits(binding.tensors[HC_BASE]))
    norm = tuple(binding.tensors[NORM_NAME].codes)
    if len(norm) != dim:
        raise ConsumptionError("row_layout", "attn_norm length does not equal D")
    return hc, norm


def _fp8_matrix(name, scale_name, rows, columns, binding):
    return p0064.attention_tool.ref_fp8_linear.FP8Matrix(
        rows, columns, tuple(binding.tensors[name].codes),
        tuple(binding.tensors[scale_name].codes))


def _reuse_attention_params(binding, converted, shape):
    """Build the layer.21 Reuse parameter set without any producer fields."""
    dim, rank, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    return ref_reuse.Ratio1ReuseAttentionParams(
        wq_a=_fp8_matrix(R_WQA, R_WQA_SCALE, rank, dim, binding),
        q_norm_weight_bf16=tuple(binding.tensors[R_QNORM].codes),
        wq_b=_fp8_matrix(R_WQB, R_WQB_SCALE, q_rows, rank, binding),
        wkv=_fp8_matrix(R_WKV, R_WKV_SCALE, head_dim, dim, binding),
        kv_norm_weight_bf16=tuple(binding.tensors[R_KVNORM].codes),
        wo_a=p0064.attention_tool.ref_bf16_grouped.Bf16GroupedMatrix(
            groups, o_rank, q_rows // groups, tuple(converted.codes)),
        wo_b=_fp8_matrix(R_WOB, R_WOB_SCALE, dim, o_rows, binding),
        sink_bits=tuple(binding.tensors[R_SINK].codes),
    )


def _validate_bf16_non_nan(values, name):
    """Accept finite or Inf BF16 raw codes and reject NaN encodings."""
    for code in values:
        if (code & 0x7F80) == 0x7F80 and (code & 0x7F) != 0:
            raise ValueError(f"{name} contains a NaN BF16 code")


def _validate_fp32_non_nan(bits, name):
    """Accept finite or Inf raw FP32 bits and reject NaN encodings."""
    for code in bits:
        if (code & 0x7F800000) == 0x7F800000 and (code & 0x007FFFFF) != 0:
            raise ValueError(f"{name} contains a NaN FP32 code")


def _source_initial_state():
    return ref_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())


def _reuse_initial_state():
    return ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(0, ())


def _source_step(input_bf16, position, state, params, *, shape=MODEL_SHAPE):
    """One actual Full runtime call through the ordinary entry."""
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_runtime.ratio1_attention_step(
            input_bf16, position, state, params)
    return ref_runtime._evaluate(
        input_bf16, position, state, params, shape=shape, observe=False)


def _inherited_source_output(record):
    """Restore one complete, validated formal result without evaluating Full."""
    state = ref_runtime.Ratio1AttentionRuntimeState(
        record["next"], record["main_packed"], record["main_scales"],
        record["index_packed"], record["index_scales"], record["swa_bf16"])
    selection = CandidateIndexerOutput(
        record["selected"], CandidatePool(
            record["pool_position"], record["pool_visible"], record["candidate_blocks"]))
    attention = ref_runtime.full.Ratio1AttentionOutput(
        record["hidden_bf16"], record["current_kv_bf16"], selection)
    return ref_runtime.Ratio1AttentionRuntimeOutput(state, attention)


def _reuse_step(residual_bf16, incoming_pre_bits, position, state, shared,
                selection, params, *, shape=MODEL_SHAPE, trace=False):
    """One actual Reuse sublayer call; it commits its own result state."""
    return ref_sublayer._run(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=tuple(shape)[:6], trace=trace,
    )


def _validate_source_state(state, position, shape):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    rows = position + 1
    if state.next_position != rows:
        raise ValueError("source state progress differs from the step")
    if (len(state.main_packed) != rows * head_dim // 2
            or len(state.main_scales) != rows * head_dim // 16
            or len(state.index_packed) != rows * index_dim // 2
            or len(state.index_scales) != rows * index_dim // 32
            or len(state.swa_bf16) != min(rows, WINDOW - 1) * head_dim):
        raise ValueError("source state length differs from its progress")


def _validate_reuse_state(state, position, shape):
    head_dim = _shape(shape)[3]
    rows = position + 1
    if state.next_position != rows:
        raise ValueError("reuse state progress differs from the step")
    if len(state.swa_bf16) != min(rows, WINDOW - 1) * head_dim:
        raise ValueError("reuse window length differs from progress")


def _validate_selected_values(selected, rows, name):
    if len(selected) != min(TOPK, rows):
        raise ValueError(f"{name} count differs from metadata")
    previous = -1
    for slot in selected:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise ValueError(f"{name} slot is not an integer")
        if not 0 <= slot < rows:
            raise ValueError(f"{name} slot is outside the visible rows")
        if slot <= previous:
            raise ValueError(f"{name} slots must be strictly ascending")
        previous = slot


def _validate_selection(selection, position, rows, name):
    if selection.position != position:
        raise ValueError(f"{name}.position differs from the step")
    if selection.visible_rows != rows:
        raise ValueError(f"{name}.visible_rows differs from the step")
    _validate_selected_values(selection.selected, rows, name)


def _source_snapshot(state, selection):
    return (
        state.next_position, tuple(state.main_packed),
        tuple(state.main_scales), tuple(state.index_packed),
        tuple(state.index_scales), tuple(state.swa_bf16),
        selection.position, selection.visible_rows,
        tuple(selection.selected),
    )


def _field_counts(shape, position):
    """Exact element counts of the post-step state, formal and trace fields."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    size = _counts(shape, position)
    rows = position + 1
    local = min(rows, WINDOW - 1)
    _ = (rank, heads, groups, o_rank, index_heads, index_dim)
    return {
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": local * head_dim,
        "hidden_bf16": dim, "current_kv_bf16": head_dim,
        "selected": size["selected"],
        "candidate_blocks": size["pool_blocks"],
        "r_swa_bf16": local * head_dim,
        "r_residual_bf16": H * dim,
        "r_next_pre_bits": H,
        "r_current_kv_bf16": head_dim,
        "r_selected": size["selected"],
        "collapsed_bf16": dim,
        "normalized_bf16": dim,
        "attention_hidden_bf16": dim,
    }


def _names(position, trace):
    _ = position
    return (*STEP_ORDER, *(TRACE_FIELDS if trace else ()))


def input_rows(steps, shape=MODEL_SHAPE):
    """Return source tokens plus one artificial reuse residual/pre per position."""
    shape = _shape(shape)
    dim = shape[0]
    if (not isinstance(steps, int) or isinstance(steps, bool) or steps < 1):
        raise ConsumptionError("argument", "steps must be a positive integer")
    tokens = p0064.previous.input_tokens(steps, shape)
    pre = tuple(_PRE_BITS)
    if len(pre) != H:
        raise ConsumptionError("input", "incoming pre recipe does not match H")
    rows = []
    for position, token in enumerate(tokens):
        rows.append({
            "source_bf16": tuple(token),
            "residual_bf16": _residual_row(position, dim),
            "incoming_pre_bits": pre,
        })
    return tuple(rows)


def oracle_steps(rows, binding, steps, conversions, shape=MODEL_SHAPE,
                 progress=None, *, source_evidence=None):
    """Evaluate Reuse against inherited Full records or a synthetic source run."""
    shape = _shape(shape)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(rows) != steps:
        raise ConsumptionError("input", "row count differs from steps")
    dim = shape[0]
    for position, row in enumerate(rows):
        if len(row["source_bf16"]) != dim:
            raise ConsumptionError(
                "input", f"source[{position}] width differs from D")
        if len(row["residual_bf16"]) != H * dim:
            raise ConsumptionError(
                "input", f"row {position}: residual width differs from H*D")
        if len(row["incoming_pre_bits"]) != H:
            raise ConsumptionError(
                "input", f"row {position}: incoming pre width differs from H")
        base._widen_bf16(row["source_bf16"], f"source[{position}]")
        base._widen_bf16(row["residual_bf16"], f"residual[{position}]")
        for index, value in enumerate(row["incoming_pre_bits"]):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value <= 0xFFFFFFFF):
                raise ConsumptionError(
                    "input", f"row {position}.pre[{index}] is not a raw uint32")

    with _Phase(progress, "oracle_parameters"):
        source_params = (ref_runtime.Ratio1AttentionRuntimeParams(
            p0064.previous._kv_params(binding),
            p0064.previous._attention_params(binding, conversions["source"], shape))
            if source_evidence is None else None)
        hc, norm = _hc_params(binding, shape)
        reuse_params = ref_sublayer.Ratio1ReuseAttentionSublayerParams(
            hc, norm, _reuse_attention_params(binding, conversions["reuse"], shape))
    source_state = _source_initial_state()
    reuse_state = _reuse_initial_state()
    records = []
    for position, row in enumerate(rows):
        started = time.monotonic()
        try:
            if source_evidence is None:
                with _Phase(progress, "oracle_source", position=position):
                    source_output = _source_step(
                        tuple(row["source_bf16"]), position, source_state,
                        source_params, shape=shape)
            else:
                with _Phase(progress, "source_inherit", position=position):
                    source_output = _inherited_source_output(
                        source_evidence.records[position])
            source_result = source_output.attention
            source_state = source_output.state
            _validate_source_state(source_state, position, shape)
            size = _counts(shape, position)

            pool = source_result.selection.pool
            if (pool.position != position
                    or pool.visible_rows != size["rows"]
                    or len(pool.blocks) != size["pool_blocks"]
                    or len(source_result.selection.selected)
                    != size["selected"]):
                raise ValueError("source pool or selection metadata differs")
            _validate_selected_values(
                source_result.selection.selected, size["rows"], "selected")
            selection = ref_reuse.make_ratio1_reuse_selection(source_result)
            _validate_selection(
                selection, position, size["rows"], "r_selected")
            shared = ref_reuse_runtime.Ratio1ReuseAttentionSharedHistory(
                source_state.main_packed, source_state.main_scales)
            if (shared.main_packed is not source_state.main_packed
                    or shared.main_scales is not source_state.main_scales):
                raise ValueError("reuse shared adapter changed the main prefix")
            snapshot = _source_snapshot(source_state, selection)

            with _Phase(progress, "oracle_reuse", position=position):
                trace = _reuse_step(
                    tuple(row["residual_bf16"]),
                    tuple(row["incoming_pre_bits"]), position, reuse_state,
                    shared, selection, reuse_params, shape=shape, trace=True)
            output = trace.output
            reuse_state = output.state
            _validate_reuse_state(reuse_state, position, shape)
            if snapshot != _source_snapshot(source_state, selection):
                raise ValueError("reuse changed a source state or selection borrow")
            _validate_bf16_non_nan(
                source_result.current_kv_bf16, "source current_kv")
            _validate_bf16_non_nan(output.current_kv_bf16, "reuse current_kv")
            _validate_bf16_non_nan(output.residual_bf16, "reuse residual")
            _validate_fp32_non_nan(output.next_pre_bits, "reuse next_pre")
            base._widen_bf16(trace.collapsed_bf16, "collapsed")
            base._widen_bf16(trace.normalized_bf16, "normalized")
            base._widen_bf16(trace.attention_hidden_bf16, "attention hidden")

            record = {
                "position": position, "rows": size["rows"],
                "selected_rows": size["selected"], "blocks": size["blocks"],
                "pool_blocks": size["pool_blocks"],
                "next": source_state.next_position,
                "pool_position": pool.position,
                "pool_visible": pool.visible_rows,
                "main_packed": tuple(source_state.main_packed),
                "main_scales": tuple(source_state.main_scales),
                "index_packed": tuple(source_state.index_packed),
                "index_scales": tuple(source_state.index_scales),
                "swa_bf16": tuple(source_state.swa_bf16),
                "hidden_bf16": tuple(source_result.hidden_bf16),
                "current_kv_bf16": tuple(source_result.current_kv_bf16),
                "selected": tuple(value & 0xFFFFFFFF
                                  for value in source_result.selection.selected),
                "candidate_blocks": tuple(value & 0xFFFFFFFF
                                          for value in pool.blocks),
                "r_next": reuse_state.next_position,
                "r_selection_position": selection.position,
                "r_selection_visible": selection.visible_rows,
                "r_swa_bf16": tuple(reuse_state.swa_bf16),
                "r_residual_bf16": tuple(output.residual_bf16),
                "r_next_pre_bits": tuple(output.next_pre_bits),
                "r_current_kv_bf16": tuple(output.current_kv_bf16),
                "r_selected": tuple(value & 0xFFFFFFFF
                                    for value in selection.selected),
                "collapsed_bf16": tuple(trace.collapsed_bf16),
                "normalized_bf16": tuple(trace.normalized_bf16),
                "attention_hidden_bf16": tuple(trace.attention_hidden_bf16),
            }
            counts = _field_counts(shape, position)
            for name, length in counts.items():
                if len(record[name]) != length:
                    raise ValueError(f"{name} length differs from its metadata")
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


def sequence_payload(rows, shape=MODEL_SHAPE):
    """P66SEQ01 + steps + zero + per-step source, residual and pre payloads."""
    dim = _shape(shape)[0]
    body = bytearray()
    for position, row in enumerate(rows):
        source = row["source_bf16"]
        residual = row["residual_bf16"]
        pre = row["incoming_pre_bits"]
        if len(source) != dim:
            raise ConsumptionError(
                "input", f"row {position}: source width differs from D")
        if len(residual) != H * dim:
            raise ConsumptionError(
                "input", f"row {position}: residual width differs from H*D")
        if len(pre) != H:
            raise ConsumptionError(
                "input", f"row {position}: incoming pre width differs from H")
        for index, code in enumerate(source):
            if (not isinstance(code, int) or isinstance(code, bool)
                    or not 0 <= code <= 0xFFFF):
                raise ConsumptionError(
                    "input", f"row {position}.source[{index}] is not uint16")
            body += int(code).to_bytes(2, "little")
        for index, code in enumerate(residual):
            if (not isinstance(code, int) or isinstance(code, bool)
                    or not 0 <= code <= 0xFFFF):
                raise ConsumptionError(
                    "input", f"row {position}.residual[{index}] is not uint16")
            body += int(code).to_bytes(2, "little")
        for index, code in enumerate(pre):
            if (not isinstance(code, int) or isinstance(code, bool)
                    or not 0 <= code <= 0xFFFFFFFF):
                raise ConsumptionError(
                    "input", f"row {position}.pre[{index}] is not uint32")
            body += int(code).to_bytes(4, "little")
    return MAGIC + struct.pack("<II", len(rows), 0) + bytes(body)


def write_sequence(path, rows, shape=MODEL_SHAPE):
    payload = sequence_payload(rows, shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    step_bytes = _shape(shape)[0] * 2 + H * _shape(shape)[0] * 2 + H * 4
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "steps": len(rows), "step_bytes": step_bytes}


write_inputs = write_sequence


def _head_line(op, shape, steps, trace):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    return (
        f"head {PROTOCOL} op={op} source={SOURCE_LAYER} reuse={REUSE_LAYER} "
        f"d={dim} r={rank} a={heads} l={head_dim} g={groups} o={o_rank} "
        f"h={index_heads} i={index_dim} steps={steps} trace={int(trace)}")


def descriptor_text(binding, steps, trace, converted_source, converted_reuse,
                    shape, sequence):
    """Build the strict head plus thirty-seven-row run descriptor."""
    shape = _shape(shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    _ = (converted_source, converted_reuse, sequence)
    lines = [_head_line("run", shape, steps, trace)]
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        lines.append(attention_tool._row_line(
            SHORT[name], DTYPE_TOKEN[tensor.dtype], tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    return "\n".join(lines) + "\n"


def conversion_descriptor(binding, role, output, shape=MODEL_SHAPE):
    """Build the two-row raw conversion descriptor for one role."""
    shape = _shape(shape)
    if role not in ROLES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    weight_name, scale_name, weight_key, scale_key = _ROLE_TENSORS[role]
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    lines = [
        _head_line(_ROLE_OPERATION[role], shape, 1, 0),
        attention_tool._row_line(
            weight_key, DTYPE_TOKEN[weight.dtype], weight.shape,
            weight.path, weight.offset, weight.length),
        attention_tool._row_line(
            scale_key, DTYPE_TOKEN[scale.dtype], scale.shape,
            scale.path, scale.offset, scale.length),
        f"output {attention_tool._path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def verify_conversion(binding, converted, role, shape=MODEL_SHAPE):
    """Stream one role's raw wo_a through the independent dequant reference."""
    shape = _shape(shape)
    dim, _, heads, head_dim, groups, o_rank, _, _ = shape
    rows = groups * o_rank
    cols = heads * head_dim // groups
    weight_name, scale_name, _, _ = _ROLE_TENSORS[role]
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    expected_bytes = rows * cols * 2
    if os.path.getsize(converted) != expected_bytes:
        raise ConsumptionError(
            "conversion", f"layer.{REUSE_LAYER} converted payload byte length "
                          f"mismatch")
    digest = hashlib.sha256()
    comparisons = 0
    block = 32
    dequant = attention_tool.ref_dequant
    try:
        weight_fd = os.open(weight.path, os.O_RDONLY)
        scale_fd = os.open(scale.path, os.O_RDONLY)
        converted_fd = os.open(converted, os.O_RDONLY)
        try:
            scale_cols = cols // block
            for row in range(0, rows, block):
                weight_raw = os.pread(
                    weight_fd, block * cols, weight.offset + row * cols)
                scale_raw = os.pread(
                    scale_fd, scale_cols,
                    scale.offset + (row // block) * scale_cols)
                actual = os.pread(
                    converted_fd, 2 * block * cols, 2 * row * cols)
                if (len(weight_raw), len(scale_raw), len(actual)) != (
                        block * cols, scale_cols, 2 * block * cols):
                    raise ConsumptionError(
                        "short_read", f"wo_a conversion band row={row}")
                try:
                    expected = dequant.dequantize_fp8_weights(
                        dequant.Tensor(weight_raw, (block, cols)),
                        dequant.Tensor(scale_raw, (1, scale_cols)),
                        output="bf16").data
                except (TypeError, ValueError, ArithmeticError) as error:
                    raise ConsumptionError(
                        "oracle", f"wo_a conversion row={row}: {error}") from None
                if any((value & 0x7F80) == 0x7F80 for value in expected):
                    raise ConsumptionError(
                        "conversion", f"wo_a row={row}: non-finite BF16")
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
            "io", f"wo_a conversion verification: {error}") from None
    return {"role": role, "weight": weight_name, "scale": scale_name,
            "elements": comparisons, "bytes": expected_bytes,
            "sha256": digest.hexdigest(), "pass": True,
            "reference": "ref/dequant.py::dequantize_fp8_weights(output='bf16')",
            "bands": rows // block, "block": block}


def _convert(executable, binding, role, workdir, environment, shape,
             progress=None, *, source_evidence=None):
    """Convert and independently verify one role's wo_a exactly once."""
    output = Path(workdir) / CONVERTED_NAMES[role]
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / f"convert-{role}.descriptor"
    text = conversion_descriptor(binding, role, output, shape)
    descriptor = _write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", role=role, executor=str(executable))
    operation = _ROLE_OPERATION[role]
    with _Phase(progress, "convert_execute", role=role):
        process = _launch(
            executable, [operation, "--descriptor", str(descriptor_path)],
            f"convert-woa:{role}", environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = attention_tool._parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        with _Phase(progress, "convert_verify", role=role):
            if role == "source" and source_evidence is not None:
                verification = source_evidence_tool.verify_source_conversion(
                    source_evidence, output)
            else:
                verification = verify_conversion(binding, output, role, shape)
        with _Phase(progress, "convert_load", role=role):
            return attention_tool._load_converted(
                output, binding, process, verification, shape)
    except EvidenceError:
        raise
    except source_evidence_tool.SourceEvidenceError as error:
        raise EvidenceError(
            "identity", str(error), {"process": process}) from None
    except ConsumptionError as error:
        raise EvidenceError(
            error.code, error.detail, {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(
            wrapped.code, wrapped.detail, {"process": process}) from None


def read_response(text, binding, steps, trace=0, test_shape=False,
                  shape=MODEL_SHAPE):
    """Validate the strict executor response and decode one record per step."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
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
    if len(header) != 15 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (("source", SOURCE_LAYER), ("reuse", REUSE_LAYER),
                         ("d", dim), ("r", rank), ("a", heads),
                         ("l", head_dim), ("g", groups), ("o", o_rank),
                         ("h", index_heads), ("i", index_dim),
                         ("steps", steps), ("trace", trace)):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    results = []
    for position in range(steps):
        counts = _field_counts(shape, position)
        names = (*STEP_META, *_names(position, trace))
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        if _decimal(words[2], "step") != position:
            raise ConsumptionError(
                "protocol", f"step {position}: step number mismatch")
        values = _ordered_fields(parts[1:], names)
        size = _counts(shape, position)
        expected_meta = {
            "next": position + 1, "pool_position": position,
            "pool_visible": size["rows"], "r_next": position + 1,
            "r_selection_position": position,
            "r_selection_visible": size["rows"],
        }
        record = {"position": position, "rows": size["rows"],
                  "selected_rows": size["selected"], "blocks": size["blocks"],
                  "pool_blocks": size["pool_blocks"]}
        for name in STEP_META:
            value = _decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in _names(position, trace):
            record[name] = _decode_field(
                values[name], f"step {position}.{name}",
                counts[name], FIELD_WIDTH[name])
        for name in ("selected", "candidate_blocks", "r_selected"):
            record[name] = tuple(value & 0xFFFFFFFF for value in record[name])
        results.append(record)
    return results


parse_response = read_response


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Bit-exact comparison for every field, including legal final Inf."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    _shape(shape)
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        if got["position"] != want["position"]:
            raise ConsumptionError("protocol", "step position mismatch")
        for name in ("next", "rows", "selected_rows", "blocks", "pool_blocks",
                     "pool_position", "pool_visible", "r_next",
                     "r_selection_position", "r_selection_visible"):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        fields = {}
        for name in _names(want["position"], trace):
            label = f"step {want['position']}.{name}"
            if FIELD_WIDTH[name] == 4:
                fields[name] = _compare_int32(label, want[name], got[name])
            else:
                fields[name] = base._compare_values(
                    label, want[name], got[name], FIELD_WIDTH[name])
        total += sum(value["elements"] for value in fields.values())
        reports[str(want["position"])] = fields
    return total, reports


compare_steps = compare_run


def _step_report(record):
    report = {name: record[name] for name in
              ("position", "next", "rows", "selected_rows", "blocks",
               "pool_blocks", "pool_position", "pool_visible", "r_next",
               "r_selection_position", "r_selection_visible")}
    for name in (*STEP_ORDER, *TRACE_FIELDS):
        report[name] = _hex_values(record[name], FIELD_WIDTH[name])
    return report


def _binding_report(binding):
    items = {}
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        layer = (SOURCE_LAYER if name in SOURCE_TENSOR_ORDER else
                 REUSE_LAYER if name in REUSE_TENSOR_ORDER else REUSE_LAYER)
        item = {"name": name, "layer": layer, "path": tensor.path,
                "offset": tensor.offset, "length": tensor.length,
                "dtype": tensor.dtype, "shape": list(tensor.shape),
                "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": tensor.dtype},
                "reads": [tensor.read]}
        if tensor.dtype == "BF16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        items[SHORT[name]] = item
    return items


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256
            for name in TENSOR_ORDER}


def _verify_binding_codes(binding, descriptors, digests, *, checks=None):
    """Re-read every interval and bind immutable decoded values to its digest."""
    if set(binding.tensors) != set(TENSOR_ORDER) or len(binding.tensors) != 37:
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
        metadata = (*observed, digests[name], tensor.payload_sha256,
                    tensor.widened_sha256)
        previous = None if checks is None else checks["raw"].get(name)
        if previous is not None and (
                previous[0] is not tensor or previous[1] is not tensor.codes
                or previous[2] != metadata):
            raise ConsumptionError(
                "identity", f"binding in-memory identity changed: {name}")
        data, read = base._read_interval(descriptor, f"{name} codes")
        if checks is not None:
            checks["counts"]["raw_reads"] += 1
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")
        if previous is None:
            if type(tensor.codes) is not tuple or any(
                    type(value) is not int for value in tensor.codes):
                raise ConsumptionError(
                    "identity", f"binding codes must be immutable integers: {name}")
            if checks is not None:
                checks["counts"]["raw_decodes"] += 1
            if tuple(attention_tool._payload_codes(descriptor, data, name)) != tensor.codes:
                raise ConsumptionError(
                    "identity", f"binding codes differ from payload bytes: {name}")
            if checks is not None:
                checks["raw"][name] = (tensor, tensor.codes, metadata)


def _verify_material(binding, descriptors, digests, conversions, *, checks=None,
                     progress=None, boundary=None):
    """Reject callable, raw payload and converted drift before consumption."""
    with _Phase(progress, "callable_guard", boundary=boundary):
        _callable_identity()
    with _Phase(progress, "raw_guard", boundary=boundary):
        _verify_binding_codes(binding, descriptors, digests, checks=checks)
    for role, converted in conversions.items():
        with _Phase(progress, "converted_guard", role=role, boundary=boundary):
            _verify_converted_codes(converted, binding, checks=checks)


def _source_records(executor_sources=None):
    sources = p0064._source_records(None)
    seen = {record["path"] for record in sources}
    extras = [
        (_SELF_PATH, _SELF_SHA256,
         "tools/ckpt_ratio1_reuse_attention_sublayer.py"),
        (_SUPERVISOR_PATH, _SUPERVISOR_SHA256,
         "tools/_ratio1_reuse_sublayer_supervisor.py"),
        (ROOT / "tools/_ratio1_reuse_sublayer_source.py",
         _HELPERS["tools._ratio1_reuse_sublayer_source"][4],
         "tools/_ratio1_reuse_sublayer_source.py"),
    ]
    extras += [
        (path, _FRESH_REFERENCE_INITIAL[name],
         _FRESH_REFERENCE_PATHS[name].relative_to(ROOT).as_posix())
        for name, path in _FRESH_REFERENCE_PATHS.items()
    ]
    if executor_sources is not None:
        paths = [Path(path).absolute() for path in executor_sources]
        required = True
    else:
        paths = list(_EXTRA_SOURCES)
        required = False
    extras += [
        (path, _EXTRA_SOURCES_INITIAL.get(path,
                                          hashlib.sha256(path.read_bytes()).hexdigest()
                                          if path.is_file() else None),
         path.relative_to(ROOT).as_posix()
         if path.is_relative_to(ROOT) else str(path))
        for path in paths
    ]
    for path, loaded, relative in extras:
        if str(path) in seen:
            continue
        if not path.is_file():
            if required:
                raise ConsumptionError(
                    "io", f"required source file is missing: {relative}")
            continue
        if loaded is None:
            raise ConsumptionError(
                "identity", f"source appeared after import: {relative}")
        sha256 = _file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        sources.append({"relative": relative, "path": str(path),
                        "sha256": sha256, "loaded_sha256": loaded})
        seen.add(str(path))
    return sources


_MODULE_OBJECTS = dict(p0064._MODULE_OBJECTS)
for _fresh_name in _FRESH_REFERENCE:
    _fresh_module = sys.modules[_fresh_name]
    _MODULE_OBJECTS[_fresh_name] = (
        _fresh_module, _fresh_module.__loader__, _fresh_module.__spec__)
_MODULE_OBJECTS[__name__] = (sys.modules[__name__], _SELF_LOADER, _SELF_SPEC)
del _fresh_name, _fresh_module


def _modules():
    if source_evidence_tool is not _HELPERS["tools._ratio1_reuse_sublayer_source"][0]:
        raise ConsumptionError("identity", "source evidence helper alias changed")
    for name, (module, loader, spec, path, digest) in _HELPERS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec or spec.loader is not loader
                or Path(spec.origin) != path or Path(module.__file__) != path
                or _file_sha256(path) != digest):
            raise ConsumptionError(
                "identity", f"helper module identity changed: {name}")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    if (globals().get("__spec__") is not _SELF_SPEC
            or globals().get("__loader__") is not _SELF_LOADER
            or Path(globals().get("__file__", "")).resolve() != _SELF_PATH
            or (_SELF_SPEC is not None and _SELF_SPEC.loader is not _SELF_LOADER)):
        raise ConsumptionError(
            "identity", "tool module identity changed: loader/spec/file")
    try:
        current = p0064._modules()
    except (RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise ConsumptionError("identity", str(error)) from None
    for name in _FRESH_REFERENCE:
        item = current.get(name)
        path = _FRESH_REFERENCE_PATHS[name]
        if (item is None
                or item.get("source_sha256") != _FRESH_REFERENCE_INITIAL[name]
                or _file_sha256(path) != _FRESH_REFERENCE_INITIAL[name]):
            raise ConsumptionError(
                "identity", f"new composition reference identity changed: {name}")
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_reuse_attention_sublayer.py",
        "loader": "source-only"}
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
    ("_source_step", None, "_source_step"),
    ("_inherited_source_output", None, "_inherited_source_output"),
    ("source_evidence.load_source", source_evidence_tool, "load_source"),
    ("source_evidence.validate_binding", source_evidence_tool, "validate_binding"),
    ("source_evidence.verify_source_conversion", source_evidence_tool, "verify_source_conversion"),
    ("source_evidence.guard", source_evidence_tool, "guard"),
    ("source_evidence.self_identity", source_evidence_tool, "self_identity"),
    ("_reuse_step", None, "_reuse_step"),
    ("oracle_steps", None, "oracle_steps"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("descriptor_text", None, "descriptor_text"),
    ("conversion_descriptor", None, "conversion_descriptor"),
    ("verify_conversion", None, "verify_conversion"),
    ("_convert", None, "_convert"),
    ("sequence_payload", None, "sequence_payload"),
    ("write_inputs", None, "write_inputs"),
    ("_step_report", None, "_step_report"),
    ("run", None, "run"),
    ("load_bindings", None, "load_bindings"),
    ("expected_layout", None, "expected_layout"),
    ("_selected_snapshot", None, "_selected_snapshot"),
    ("_reuse_attention_params", None, "_reuse_attention_params"),
    ("_source_records", None, "_source_records"),
    ("_modules", None, "_modules"),
    ("_identity", None, "_identity"),
    ("_self_source_check", None, "_self_source_check"),
    ("_verify_binding_codes", None, "_verify_binding_codes"),
    ("_verify_converted_codes", None, "_verify_converted_codes"),
    ("_verify_material", None, "_verify_material"),
    ("_launch", None, "_launch"),
    ("_save_process", None, "_save_process"),
    ("p0064.load_bindings", p0064, "load_bindings"),
    ("p0064.expected_layout", p0064, "expected_layout"),
    ("p0064._sublayer_step", p0064, "_sublayer_step"),
    ("p0064._convert", p0064, "_convert"),
    ("p0064.previous._selected_snapshot",
     p0064.previous, "_selected_snapshot"),
    ("p0064.previous._kv_params", p0064.previous, "_kv_params"),
    ("p0064.previous._attention_params", p0064.previous, "_attention_params"),
    ("p0064.previous._counts", p0064.previous, "_counts"),
    ("p0064.previous.input_tokens", p0064.previous, "input_tokens"),
    ("ref.ratio1_reuse_attention.make_ratio1_reuse_selection",
     ref_reuse, "make_ratio1_reuse_selection"),
    ("ref.ratio1_reuse_attention_runtime._ratio1_reuse_attention_step",
     ref_reuse_runtime, "_ratio1_reuse_attention_step"),
    ("ref.ratio1_reuse_attention_runtime.ratio1_reuse_attention_step",
     ref_reuse_runtime, "ratio1_reuse_attention_step"),
    ("ref.ratio1_reuse_attention_sublayer._run", ref_sublayer, "_run"),
    ("ref.ratio1_reuse_attention_sublayer.ratio1_reuse_attention_sublayer_step",
     ref_sublayer, "ratio1_reuse_attention_sublayer_step"),
    ("ref.ratio1_reuse_attention_sublayer.trace_ratio1_reuse_attention_sublayer_step",
     ref_sublayer, "trace_ratio1_reuse_attention_sublayer_step"),
    ("ref.mhc.hc_mixes", ref_mhc, "hc_mixes"),
    ("ref.mhc.hc_pre", ref_mhc, "hc_pre"),
    ("ref.mhc.hc_post", ref_mhc, "hc_post"),
    ("ref.mhc.rms_norm", ref_mhc, "rms_norm"),
    ("ref.ratio1_attention_runtime.ratio1_attention_step",
     ref_runtime, "ratio1_attention_step"),
    ("ref.ratio1_attention_runtime._evaluate", ref_runtime, "_evaluate"),
    ("tools.ckpt_compressor._git_identity", base, "_git_identity"),
    ("tools.ckpt_compressor._read_interval", base, "_read_interval"),
    ("tools.ckpt_compressor._widen_bf16", base, "_widen_bf16"),
    ("tools.ckpt_compressor._compare_values", base, "_compare_values"),
)


def _callable_identity():
    if source_evidence_tool is not _HELPERS["tools._ratio1_reuse_sublayer_source"][0]:
        raise ConsumptionError("identity", "source evidence helper alias changed")
    try:
        source_evidence_tool.self_identity()
    except source_evidence_tool.SourceEvidenceError as error:
        raise ConsumptionError("identity", str(error)) from None
    try:
        p0064._self_source_check()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    report = p0064._callable_identity()
    current = _callable_state(_CALLABLE_TARGETS)
    if set(current) != set(_CALLABLE_INITIAL):
        raise ConsumptionError("identity", "called function set changed")
    for label, value in current.items():
        initial = _CALLABLE_INITIAL[label]
        if (value[0] is not initial[0] or value[1] is not initial[1]
                or value[2] != initial[2] or value[3] != initial[3]):
            raise ConsumptionError(
                "identity", f"called function identity changed: {label}")
    for label, module, name in _CALLABLE_TARGETS:
        function = globals()[name] if module is None else getattr(module, name)
        code = function.__code__
        report[f"p0066.{label}"] = {
            "module": __name__ if module is None else getattr(
                module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": hashlib.sha256(repr((
                code.co_argcount, code.co_posonlyargcount,
                code.co_kwonlyargcount, code.co_nlocals, code.co_stacksize,
                code.co_flags, code.co_code, code.co_names, code.co_varnames,
                code.co_freevars, code.co_cellvars, code.co_firstlineno,
                code.co_filename, code.co_name, code.co_qualname,
            )).encode("utf-8")).hexdigest(),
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
    functions, classes = {}, {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = top.get(node.name)
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = top.get(node.name)
    if any(code is None for code in (*functions.values(), *classes.values())):
        raise RuntimeError("module-level definition set differs from its source")
    for name, expected in functions.items():
        function = globals().get(name)
        if (not isinstance(function, types.FunctionType)
                or function.__code__ != expected
                or function.__globals__ is not globals()):
            raise RuntimeError(
                f"executing function does not match its source: {name}")
    alias_initial = globals().get("_ALIAS_INITIAL")
    if alias_initial is None:
        raise RuntimeError("module alias snapshot is unavailable")
    for name, value in globals().items():
        if not isinstance(value, types.FunctionType) or name in functions:
            continue
        if alias_initial.get(name) is not value:
            raise RuntimeError(
                f"unexpected module-level executable global: {name}")
    for name, class_code in classes.items():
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
    return {"path": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
            "functions": len(functions), "classes": len(classes),
            "module_code_matches_source": True, "code_matches_source": True}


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


def _conversion_report(role, converted, binding):
    weight_name, scale_name, _, _ = _ROLE_TENSORS[role]
    converted_stat = _stat_identity(converted.path)
    return {
        "role": role, "executor": converted.process.get("argv", [None])[0],
        "raw": {
            "weight": {"name": weight_name,
                       "path": binding.tensors[weight_name].path,
                       "offset": binding.tensors[weight_name].offset,
                       "length": binding.tensors[weight_name].length,
                       "payload_sha256":
                           binding.tensors[weight_name].payload_sha256},
            "scale": {"name": scale_name,
                      "path": binding.tensors[scale_name].path,
                      "offset": binding.tensors[scale_name].offset,
                      "length": binding.tensors[scale_name].length,
                      "payload_sha256":
                          binding.tensors[scale_name].payload_sha256},
        },
        "converted": {"path": converted.path, "bytes": converted.size,
                      "sha256": converted.sha256,
                      "widened_sha256": converted.widened_sha256,
                      "stat": converted_stat},
        "verification": converted.verification,
        "all_finite": True, "process": converted.process,
        "stat_identity": converted_stat,
    }


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, test_shape=False, sample=False,
        artifacts=None, asan_exes=(), asan_preload=None, executor_env=None,
        executor_sources=None, progress=None, trace=None,
        source_evidence=None, source_evidence_sha256=None):
    """Run the fixed layer.20 Full -> layer.21 Reuse sublayer continuation."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT

    started = time.monotonic()

    def note(phase, **detail):
        detail = {"offset_seconds": round(time.monotonic() - started, 6), **detail}
        report["timings"].append({"phase": phase, **detail})
        if progress is not None:
            progress(phase, detail)

    def source_guard():
        if inherited is not None:
            try:
                source_evidence_tool.guard(inherited)
            except source_evidence_tool.SourceEvidenceError as error:
                raise ConsumptionError("identity", str(error)) from None

    checks = {"raw": {}, "converted": {},
              "counts": {"raw_reads": 0, "raw_decodes": 0,
                         "converted_reads": 0, "converted_decodes": 0}}
    report = {"plan": PLAN, "program": PROGRAM, "pass": False,
              "timings": [], "payload_checks": checks["counts"],
              "requested_stage": stage, "stage": stage,
              "test_shape": bool(test_shape), "sample": bool(sample),
              "formal_clean": False, "steps": steps,
              "evidence_class": "none", "processes": [],
              "executors": [], "environment_contract": "ENV-A",
              "runtime_profile": 0,
              "runtime_profile_note": "0 means no profiling or alternate "
                                      "runtime core; the new composition "
                                      "still evaluates the ordinary runtimes "
                                      "internally",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder},
              "counts": {"bound_tensors": len(TENSOR_ORDER),
                         "run_rows": len(TENSOR_ORDER),
                         "converted_payloads": 0}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    workdir = None
    inherited = None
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
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise ConsumptionError("argument", "steps must be an integer")
        if sample:
            if stage != "worktree":
                raise ConsumptionError(
                    "argument", "sample evidence is non-formal worktree only")
            if steps not in (1, DEFAULT_STEPS):
                raise ConsumptionError(
                    "argument", "sample steps must be one")
            if trace is not None and (not isinstance(trace, int)
                                      or isinstance(trace, bool)
                                      or trace != 1):
                raise ConsumptionError(
                    "argument", "sample evidence runs trace=1 only")
            steps = 1
            report["steps"] = steps
        else:
            minimum_steps = MIN_STEPS if test_shape else MIN_EVIDENCE_STEPS
            if not minimum_steps <= steps <= MAX_STEPS:
                raise ConsumptionError(
                    "argument",
                    f"steps must be an integer in "
                    f"[{minimum_steps}, {MAX_STEPS}]")
            if trace is not None:
                raise ConsumptionError(
                    "argument", "ordinary runs execute both trace modes; "
                                "do not pass --trace")
        if os.environ.get("LD_PRELOAD"):
            raise ConsumptionError(
                "argument", "parent LD_PRELOAD is not accepted; sanitizer "
                            "preload is child-only")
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
        if sample and len(executables) != 1:
            raise ConsumptionError(
                "argument", "sample evidence accepts exactly one executor")
        if executor_sources is not None:
            executor_sources = [Path(path).absolute()
                                for path in executor_sources]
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
        if artifacts is not None:
            artifact_directory = _artifact_target(artifacts, checkpoint)
            try:
                artifact_directory.mkdir(mode=0o700, exist_ok=False)
            except FileExistsError:
                raise ConsumptionError(
                    "argument",
                    f"artifact target already exists: {artifact_directory}") from None
            except OSError as error:
                raise ConsumptionError(
                    "io", f"cannot create artifact target: {error}") from None
            report["artifacts"] = {
                "directory": str(artifact_directory),
                "raw": "descriptor/stdout/stderr/process/timing records, mode 0600"}
        rows = input_rows(steps, shape)
        inherited = None
        if (source_evidence is None) != (source_evidence_sha256 is None):
            raise ConsumptionError(
                "argument", "source evidence path and SHA-256 must be provided together")
        if source_evidence is None and not test_shape:
            raise ConsumptionError(
                "argument", "real runs require explicit approved Full source evidence")
        if source_evidence is not None:
            current_stage = "source_evidence"
            with _Phase(note, "source_evidence"):
                try:
                    inherited = source_evidence_tool.load_source(
                        source_evidence, source_evidence_sha256, shape,
                        [row["source_bf16"] for row in rows], root=ROOT,
                        synthetic=test_shape)
                except source_evidence_tool.SourceEvidenceError as error:
                    raise ConsumptionError("identity", str(error)) from None
            report["source_inheritance"] = inherited.summary
        for position, row in enumerate(rows):
            base._widen_bf16(
                row["residual_bf16"], f"input[{position}].residual")
            base._widen_bf16(
                row["source_bf16"], f"input[{position}].source")
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables), sample=bool(sample))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        with _Phase(note, "binding"):
            binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        if tuple(binding.shape) != tuple(shape):
            raise ConsumptionError(
                "identity", "binding shape differs from the selected snapshot")
        if (set(binding.tensors) != set(TENSOR_ORDER)
                or len(binding.tensors) != 37):
            raise ConsumptionError(
                "identity",
                "binding tensor set differs from the selected snapshot")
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
            source_layer=SOURCE_LAYER, reuse_layer=REUSE_LAYER,
            shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                   "head_dim": shape[3], "groups": shape[4],
                   "o_rank": shape[5], "index_heads": shape[6],
                   "index_head_dim": shape[7]})
        if inherited is not None:
            try:
                source_evidence_tool.validate_binding(
                    inherited, binding, SOURCE_TENSOR_ORDER, RUN_KEYS)
            except source_evidence_tool.SourceEvidenceError as error:
                raise ConsumptionError("identity", str(error)) from None
        report["binding"] = _binding_report(binding)
        report["hc"] = {
            "storage": {name: binding.tensors[name].dtype for name in HC_ORDER},
            "fn_fp32": _fingerprint_codes(
                p0064._hc_fp32_bits(binding.tensors[HC_ORDER[0]]), 4),
            "scale_fp32": _fingerprint_codes(
                p0064._hc_fp32_bits(binding.tensors[HC_ORDER[1]]), 4),
            "base_fp32": _fingerprint_codes(
                p0064._hc_fp32_bits(binding.tensors[HC_ORDER[2]]), 4),
            "norm_bf16": _fingerprint_codes(
                tuple(binding.tensors[HC_ORDER[3]].codes), 2),
        }
        report["input_recipe"] = _INPUT_RECIPE
        report["inputs"] = [
            {"position": position,
             "source": {"elements": len(row["source_bf16"]),
                        **_fingerprint_codes(row["source_bf16"], 2)},
             "reuse_residual": {"elements": len(row["residual_bf16"]),
                                **_fingerprint_codes(
                                    row["residual_bf16"], 2)},
             "reuse_pre": {"elements": len(row["incoming_pre_bits"]),
                           **_fingerprint_codes(
                               row["incoming_pre_bits"], 4)}}
            for position, row in enumerate(rows)]
        report["state_capacity"] = {
            "initial_next_position": 0,
            "source_rows": steps,
            "source_swa_rows": min(steps, WINDOW - 1),
            "reuse_swa_rows": min(steps, WINDOW - 1)}
        report["initial_state"] = {
            "next_position": 0, "main_packed": [], "main_scales": [],
            "index_packed": [], "index_scales": [], "swa_bf16": [],
            "r_next": 0, "r_swa_bf16": []}
        digests = _payload_digests(binding)
        with _Phase(note, "raw_guard", boundary="binding"):
            _verify_binding_codes(binding, descriptors, digests, checks=checks)
        note("binding", tensors=len(TENSOR_ORDER))

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        _check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0066-ratio1-reuse-sublayer-"))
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
            "note": "descriptors, input sequence and converted payloads are "
                    "removed after the run; path/bytes/sha256 records stay "
                    "authoritative",
        }

        current_stage = "binding_verify"
        with _Phase(note, "raw_guard", boundary=current_stage):
            _verify_binding_codes(binding, descriptors, digests, checks=checks)
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_sequence(workdir / "inputs.bin", rows, shape)
        report["sequence"] = sequence
        _artifact_guard(sequence, "inputs")
        if artifact_directory is not None:
            artifact_files.append(p0064.previous._exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", bytes=sequence["bytes"])

        source_guard()
        current_stage = "conversion_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        p0064.previous._verify_artifacts(sequence)
        with _Phase(note, "raw_guard", boundary="conversion_before"):
            _verify_binding_codes(binding, descriptors, digests, checks=checks)
        conversions = {}
        for role in ROLES:
            current_stage = f"conversion:{role}"
            converted = _convert(
                executables[0], binding, role, workdir,
                _child_environment(
                    executables[0], is_asan, env_by_path, preload),
                shape, note, source_evidence=inherited)
            report["processes"].append(converted.process)
            report["counts"]["converted_payloads"] += 1
            report.setdefault("conversions", {})[role] = _conversion_report(
                role, converted, binding)
            conversions[role] = converted
            current_stage = f"conversion_after:{role}"
            _boundary(report, start, _identity(
                root, descriptors, executables, reference, executor_sources),
                current_stage)
            p0064.previous._verify_artifacts(sequence)
            _converted_guard(
                converted, _stat_identity(converted.path))
            with _Phase(note, "raw_guard", boundary=current_stage):
                _verify_binding_codes(binding, descriptors, digests, checks=checks)
            with _Phase(note, "converted_guard", role=role, boundary=current_stage):
                _verify_converted_codes(converted, binding, checks=checks)
            note("conversion_done", role=role, bytes=converted.size)

        source_guard()
        current_stage = "oracle_before"
        oracle_before_started = time.monotonic()
        note("oracle_before", event="begin")
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        p0064.previous._verify_artifacts(sequence)
        for converted in conversions.values():
            _converted_guard(converted, _stat_identity(converted.path))
        _verify_material(binding, descriptors, digests, conversions,
                         checks=checks, progress=note, boundary=current_stage)
        note("oracle_before", event="end",
             elapsed_seconds=round(time.monotonic() - oracle_before_started, 6))
        current_stage = "oracle"
        with _Phase(note, "oracle"):
            expected = oracle_steps(
                rows, binding, steps, conversions, shape, note,
                source_evidence=inherited)
        report["oracle"] = {
            "source": "ref/ratio1_reuse_attention_sublayer.py::_run(trace=True)",
            "steps": steps, "runtime_calls": steps,
            "source_evaluation": "inherited" if inherited is not None else "synthetic_recomputed",
            "source_runtime_calls": 0 if inherited is not None else steps,
            "reuse_runtime_calls": steps,
            "runtime_profile": 0,
            "runtime_profile_note": "no profiling or alternate runtime core; "
                                    "each step evaluates the new Reuse sublayer; "
                                    "Full records are inherited when supplied",
            "state_threading": "source full records are inherited when supplied; "
                               "the new Reuse continues only its returned state; "
                               "no external append, window roll, or residual back-feed",
            "selection": "make_ratio1_reuse_selection(source formal output)",
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        p0064.previous._verify_artifacts(sequence)
        for converted in conversions.values():
            _converted_guard(converted, _stat_identity(converted.path))
        with _Phase(note, "raw_guard", boundary=current_stage):
            _verify_binding_codes(binding, descriptors, digests, checks=checks)
        for role, converted in conversions.items():
            with _Phase(note, "converted_guard", role=role, boundary=current_stage):
                _verify_converted_codes(converted, binding, checks=checks)
        note("oracle_done", steps=steps)

        modes = (1,) if sample else (0, 1)
        descriptors_text = {}
        descriptor_texts = {}
        for trace_mode in modes:
            text = descriptor_text(
                binding, steps, trace_mode, conversions["source"],
                conversions["reuse"], shape, sequence)
            target = workdir / f"run-trace{trace_mode}.descriptor"
            descriptors_text[trace_mode] = _write_descriptor(target, text)
            descriptor_texts[trace_mode] = text
            if artifact_directory is not None:
                artifact_files.append(p0064.previous._exclusive_write(
                    artifact_directory, f"run-trace{trace_mode}.descriptor",
                    text.encode("utf-8")))
        p0064.previous._verify_artifacts(sequence, descriptors_text)
        total = 0
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": _file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            report["executors"].append(record)
            child_env = _child_environment(
                executable, is_asan, env_by_path, preload)
            for trace_mode in modes:
                descriptor = descriptors_text[trace_mode]
                source_guard()
                current_stage = (
                    f"executor_before:{executable}:trace={trace_mode}")
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                p0064.previous._verify_artifacts(sequence, descriptors_text)
                for converted in conversions.values():
                    _converted_guard(
                        converted, _stat_identity(converted.path))
                _verify_material(binding, descriptors, digests, conversions,
                                 checks=checks, progress=note, boundary=current_stage)
                current_stage = f"execute:{executable}:trace={trace_mode}"
                identity = {
                    "descriptor": descriptor, "inputs": sequence,
                    "converted_source_wo_a": {
                        "path": conversions["source"].path,
                        "bytes": conversions["source"].size,
                        "sha256": conversions["source"].sha256},
                    "converted_reuse_wo_a": {
                        "path": conversions["reuse"].path,
                        "bytes": conversions["reuse"].size,
                        "sha256": conversions["reuse"].sha256},
                }
                try:
                    with _Phase(note, "executor", path=str(executable), trace=trace_mode):
                        process = _launch(
                            executable,
                            ["run", "--descriptor", descriptor["path"],
                             "--inputs", sequence["path"],
                             "--converted-source-wo-a",
                             conversions["source"].path,
                             "--converted-reuse-wo-a",
                             conversions["reuse"].path,
                             "--trace", str(trace_mode)],
                            current_stage, environment=child_env,
                            identity=identity)
                except EvidenceError as error:
                    failed = (error.report.get("process")
                              if error.report else None)
                    if failed is not None:
                        report["processes"].append(failed)
                        try:
                            artifact_files.extend(_save_process(
                                artifact_directory,
                                f"exec{number}-trace{trace_mode}",
                                descriptor_texts[trace_mode], failed))
                        except OSError:
                            pass
                    raise
                report["processes"].append(process)
                artifact_files.extend(_save_process(
                    artifact_directory, f"exec{number}-trace{trace_mode}",
                    descriptor_texts[trace_mode], process))
                mode = {"trace": trace_mode, "asan": asan,
                        "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace_mode}"
                with _Phase(note, "compare", path=str(executable), trace=trace_mode):
                    parsed = read_response(
                        process["stdout"], binding, steps, trace_mode,
                        test_shape, shape)
                    comparisons, fields = compare_run(
                        parsed, expected, trace_mode, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace_mode}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                p0064.previous._verify_artifacts(sequence, descriptors_text)
                for converted in conversions.values():
                    _converted_guard(
                        converted, _stat_identity(converted.path))
                note("executor", path=str(executable), trace=trace_mode,
                     comparisons=comparisons)
            record["pass"] = True

        source_guard()
        current_stage = "identity_end"
        p0064.previous._verify_artifacts(sequence, descriptors_text)
        for role, converted in conversions.items():
            _converted_guard(converted, _stat_identity(converted.path))
            with _Phase(note, "converted_guard", role=role, boundary=current_stage):
                _verify_converted_codes(converted, binding, checks=checks)
        with _Phase(note, "raw_guard", boundary=current_stage):
            _verify_binding_codes(binding, descriptors, digests, checks=checks)
        end = _identity(root, descriptors, executables, reference,
                        executor_sources)
        _check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        evidence_class = _evidence_class(stage, test_shape)
        formal_clean = bool(
            stage == "formal" and not sample and not test_shape
            and tuple(shape) == MODEL_SHAPE
            and not end["git"]["dirty"]
            and report["evidence_window"]["stable"])
        if formal_clean:
            evidence_class = "formal_clean"
        if artifact_directory is not None:
            report["artifacts"].update(files=artifact_files)
        report.update(
            {"pass": True, **end["git"], "payload_digests": digests,
             "comparisons": {"total": total}, "formal_clean": formal_clean,
             "evidence_class": evidence_class, "runtime_profile": 0})
        note("done", comparisons=total, evidence_class=evidence_class)
        return report
    except source_evidence_tool.SourceEvidenceError as error:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
        wrapped = ConsumptionError("identity", str(error))
        failure = base._failure_report(report, wrapped, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(wrapped.code, wrapped.detail, failure) from None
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
    print(f"P0066 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def _pending_report(report_path):
    return f"{report_path}.p0066-pending-{os.getpid()}"


def _publish_report(pending, final):
    """Publish without ever replacing an existing target (O_EXCL semantics)."""
    try:
        os.link(pending, final)
    except FileExistsError:
        raise FileExistsError(f"report path already exists: {final}") from None
    os.chmod(final, 0o600)
    try:
        os.unlink(pending)
    except OSError:
        pass


def _failure_report(code, detail, stage, sample, supervisor=None,
                    timeout=None):
    return {
        "plan": PLAN, "program": PROGRAM, "pass": False,
        "formal_clean": False, "evidence_class": "none",
        "sample": bool(sample),
        "supervisor": supervisor or {
            "timeout_seconds": timeout, "timed_out": False,
        },
        "failure": {"code": code, "detail": detail, "stage": stage},
        "command": [sys.executable, *sys.argv],
    }


def _read_pending_report(pending):
    """Read only a pending report produced by this tool's worker."""
    try:
        data = Path(pending).read_bytes()
    except OSError:
        return None
    try:
        report = json.loads(data.decode("utf-8"))
    except (UnicodeError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def _normalized_failure(candidate, code, detail, stage, sample, result,
                        timeout):
    failure = None
    if isinstance(candidate, dict):
        item = candidate.get("failure")
        if (isinstance(item, dict) and isinstance(item.get("code"), str)
                and isinstance(item.get("detail"), str)):
            failure = {"code": item["code"], "detail": item["detail"],
                       "stage": item.get("stage") if isinstance(
                           item.get("stage"), str) else stage}
    if failure is None:
        failure = {"code": code, "detail": detail, "stage": stage}
    return {
        "plan": PLAN, "program": PROGRAM, "pass": False,
        "formal_clean": False, "evidence_class": "none",
        "sample": bool(sample), "requested_stage": stage,
        "supervisor": {
            "timeout_seconds": timeout,
            "timed_out": bool(result["timed_out"]),
            "leaked_children": bool(result["leaked_children"]),
            "cleanup": result.get("cleanup"),
            "group_gone": result.get("group_gone"),
            "elapsed_seconds": result["elapsed_seconds"],
            "last_phase": result["last_phase"],
            "active_phase": result.get("active_phase"),
            "active_detail": result.get("active_detail"),
            "last_completed_phase": result.get("last_completed_phase"),
            "phase_timeline": result["phase_timeline"],
            "returncode": result["returncode"],
            "signal": result["signal"],
        },
        "worker_returncode": result["returncode"],
        "worker_signal": result["signal"],
        "timings": (candidate.get("timings", []) if isinstance(candidate, dict) else []),
        "payload_checks": (candidate.get("payload_checks", {})
                           if isinstance(candidate, dict) else {}),
        "failure": failure,
        "command": [sys.executable, *sys.argv],
    }


def _success_report_valid(report, sample, stage):
    """Accept only a complete, plan-consistent successful worker report."""
    if not isinstance(report, dict):
        return False, "worker report is not a JSON object"
    if report.get("plan") != PLAN or report.get("program") != PROGRAM:
        return False, "worker report plan/program differs"
    if report.get("pass") is not True:
        return False, "worker report pass is not true"
    if not isinstance(report.get("steps"), int) or isinstance(
            report.get("steps"), bool):
        return False, "worker report steps is invalid"
    if report.get("sample") is not bool(sample):
        return False, "worker report sample flag differs"
    evidence = report.get("evidence_class")
    formal = report.get("formal_clean")
    if not isinstance(formal, bool) or not isinstance(evidence, str):
        return False, "worker report formal/evidence type differs"
    if (evidence == "formal_clean") != formal:
        return False, "worker report formal evidence classification differs"
    if sample and formal:
        return False, "sample worker report claims formal evidence"
    if formal is True:
        if (stage != "formal" or evidence != "formal_clean"
                or report.get("requested_stage") != "formal"):
            return False, "formal worker report is inconsistent"
    if not isinstance(report.get("comparisons"), dict):
        return False, "worker report comparisons is missing"
    return True, None


def _supervised_entry(argv):
    """Outer process-group supervisor for the CLI path.

    Sampling defaults to a 900 s deadline.  A formal run requires an explicit
    ``--supervisor-timeout``; other non-formal runs are not silently capped.
    """
    timeout = None
    explicit_timeout = False
    sample = False
    stage = "worktree"
    checkpoint = None
    report_path = None
    child_argv = []
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--supervisor-timeout":
            if index + 1 >= len(argv):
                print("RESULT FAIL argument: --supervisor-timeout needs a value",
                      file=sys.stderr)
                return 2
            raw = argv[index + 1]
            try:
                timeout = float(raw)
            except ValueError:
                print("RESULT FAIL argument: invalid supervisor timeout",
                      file=sys.stderr)
                return 2
            if not math.isfinite(timeout) or timeout <= 0:
                print("RESULT FAIL argument: supervisor timeout must be "
                      "finite and positive", file=sys.stderr)
                return 2
            explicit_timeout = True
            index += 2
            continue
        if item.startswith("--supervisor-timeout="):
            raw = item.split("=", 1)[1]
            try:
                timeout = float(raw)
            except ValueError:
                print("RESULT FAIL argument: invalid supervisor timeout",
                      file=sys.stderr)
                return 2
            if not math.isfinite(timeout) or timeout <= 0:
                print("RESULT FAIL argument: supervisor timeout must be "
                      "finite and positive", file=sys.stderr)
                return 2
            explicit_timeout = True
            index += 1
            continue
        if item == "--sample":
            sample = True
            child_argv.append(item)
            index += 1
            continue
        if item == "--checkpoint" and index + 1 < len(argv):
            checkpoint = argv[index + 1]
            child_argv.extend([item, argv[index + 1]])
            index += 2
            continue
        if item.startswith("--checkpoint="):
            checkpoint = item.split("=", 1)[1]
            child_argv.append(item)
            index += 1
            continue
        if item == "--stage" and index + 1 < len(argv):
            stage = argv[index + 1]
            child_argv.extend([item, argv[index + 1]])
            index += 2
            continue
        if item.startswith("--stage="):
            stage = item.split("=", 1)[1]
            child_argv.append(item)
            index += 1
            continue
        if item in ("--report", "--json"):
            if index + 1 >= len(argv):
                print(f"RESULT FAIL argument: {item} needs a value",
                      file=sys.stderr)
                return 2
            report_path = argv[index + 1]
            index += 2
            continue
        if item.startswith("--report=") or item.startswith("--json="):
            report_path = item.split("=", 1)[1]
            index += 1
            continue
        child_argv.append(item)
        index += 1
    if sample and not explicit_timeout:
        timeout = 15 * 60
    if stage == "formal" and not explicit_timeout:
        print("RESULT FAIL argument: formal stage requires an explicit "
              "--supervisor-timeout budget", file=sys.stderr)
        return 2
    final = None
    pending = None
    if report_path is not None:
        if checkpoint is None:
            print("RESULT FAIL argument: --checkpoint is required before a "
                  "report can be validated", file=sys.stderr)
            return 2
        try:
            final = base._validate_report_target(checkpoint, report_path)
            pending_target = base._validate_report_target(
                checkpoint, _pending_report(final))
        except ConsumptionError as error:
            print(f"RESULT FAIL {error.code}: {error.detail}", file=sys.stderr)
            return 2
        pending = str(pending_target)
        child_argv.extend(["--report", pending])
    environment = dict(os.environ)
    environment["P0066_SUPERVISED"] = "1"
    try:
        result = _SUPERVISOR.run_supervised(
            [sys.executable, str(_SELF_PATH), *child_argv],
            timeout, env=environment, phase_prefix="P0066", subreaper=True)
    except ValueError as error:
        print(f"RESULT FAIL argument: {error}", file=sys.stderr)
        return 2
    sys.stdout.write(result["stdout"])
    sys.stdout.flush()
    sys.stderr.write(result["stderr"])
    sys.stderr.flush()
    if result["timed_out"] or result["leaked_children"]:
        code = "timeout" if result["timed_out"] else "process_group_leak"
        detail = ("worker process group exceeded the hard deadline and was "
                  "terminated" if result["timed_out"] else
                  "worker leader exited but its process group survived and "
                  "was terminated")
        failure = _failure_report(
            code, detail, result["last_phase"] or "supervisor", sample,
            supervisor={
                "timeout_seconds": timeout,
                "timed_out": bool(result["timed_out"]),
                "leaked_children": bool(result["leaked_children"]),
                "cleanup": result.get("cleanup"),
                "group_gone": result.get("group_gone"),
                "elapsed_seconds": result["elapsed_seconds"],
                "last_phase": result["last_phase"],
                "active_phase": result.get("active_phase"),
                "active_detail": result.get("active_detail"),
                "last_completed_phase": result.get("last_completed_phase"),
                "phase_timeline": result["phase_timeline"],
                "signal": result["signal"],
                "returncode": result["returncode"],
            }, timeout=timeout)
        if pending is not None:
            try:
                os.unlink(pending)
            except OSError:
                pass
            try:
                _write_report(final, failure)
            except OSError:
                pass
        print(f"RESULT FAIL {code}: phase={result['last_phase']} "
              f"elapsed={result['elapsed_seconds']}s", file=sys.stderr)
        return 1
    if pending is not None:
        candidate = _read_pending_report(pending)
        if result["returncode"] != 0:
            failure = _normalized_failure(
                candidate, "worker", f"worker exited with code "
                f"{result['returncode']}", "worker", sample, result, timeout)
            try:
                os.unlink(pending)
            except OSError:
                pass
            try:
                _write_report(final, failure)
            except OSError:
                pass
            print(f"RESULT FAIL worker: returncode={result['returncode']}",
                  file=sys.stderr)
            return result["returncode"]
        if candidate is None:
            failure = _normalized_failure(
                None, "io", "worker did not produce a valid report",
                "supervisor", sample, result, timeout)
            try:
                os.unlink(pending)
            except OSError:
                pass
            try:
                _write_report(final, failure)
            except OSError as error:
                print(f"RESULT FAIL io: cannot write report: {error}",
                      file=sys.stderr)
                return 2
            return 1
        valid, reason = _success_report_valid(candidate, sample, stage)
        if not valid:
            failure = _normalized_failure(
                candidate, "invalid_worker_report", reason, "supervisor",
                sample, result, timeout)
            try:
                os.unlink(pending)
            except OSError:
                pass
            try:
                _write_report(final, failure)
            except OSError as error:
                print(f"RESULT FAIL io: cannot write report: {error}",
                      file=sys.stderr)
                return 2
            print(f"RESULT FAIL invalid_worker_report: {reason}",
                  file=sys.stderr)
            return 1
        try:
            _publish_report(pending, final)
        except OSError as error:
            try:
                os.unlink(pending)
            except OSError:
                pass
            print(f"RESULT FAIL io: cannot publish report: {error}",
                  file=sys.stderr)
            return 2
    return result["returncode"]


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
    parser.add_argument("--steps", type=int, default=None,
                        help="row count in [5, 63] for ordinary runs; "
                             "sample defaults to one")
    parser.add_argument("--stage", choices=("worktree", "formal"),
                        default="worktree",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--source-evidence", type=Path,
                        help="approved complete Full source report")
    parser.add_argument("--source-evidence-sha256",
                        help="expected SHA-256 of the approved source report")
    parser.add_argument("--sample", action="store_true",
                        help="non-formal one-step, one-executor, trace=1 "
                             "sampling entry (default budget 900 s)")
    parser.add_argument("--trace", type=int, choices=(0, 1), default=None,
                        help="sample mode fixes trace=1 when --sample is set")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path,
                        help="executor C++ source/header for the identity window")
    parser.add_argument("--report", "--json", dest="report_path",
                        required=True, type=Path,
                        help="new JSON report path")
    parser.add_argument("--artifacts", type=Path, default=None,
                        help="new directory for raw per-process evidence")
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.report_path)
        steps = (1 if args.steps is None and args.sample else
                 DEFAULT_STEPS if args.steps is None else args.steps)
        report = run(args.checkpoint, args.reference, args.exe,
                     steps=steps, stage=args.stage,
                     sample=args.sample, trace=args.trace,
                     artifacts=args.artifacts, asan_exes=args.asan_exe,
                     asan_preload=args.asan_preload,
                     executor_sources=args.executor_source or None,
                     progress=_progress, source_evidence=args.source_evidence,
                     source_evidence_sha256=args.source_evidence_sha256)
        report["command"] = [sys.executable, *sys.argv]
        _write_report(target, report)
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
                _write_report(target, report)
            except OSError as failure:
                print(f"RESULT FAIL {error}; report: {failure}",
                      file=sys.stderr)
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
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0066 layer.{SOURCE_LAYER}->{REUSE_LAYER} {PROGRAM}: "
          f"{len(TENSOR_ORDER)} bound tensors / {len(TENSOR_ORDER)} run rows / "
          f"{report['counts']['converted_payloads']} converted payload(s); "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


_CALLABLE_INITIAL = _callable_state(_CALLABLE_TARGETS)
_SOURCE_FUNCTION_NAMES = frozenset(
    node.name for node in ast.parse(
        _SELF_PATH.read_bytes(), filename=str(_SELF_PATH)).body
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
_ALIAS_INITIAL = {
    name: value for name, value in globals().items()
    if isinstance(value, types.FunctionType)
    and name not in _SOURCE_FUNCTION_NAMES}


if __name__ == "__main__":
    if os.environ.get("P0066_SUPERVISED") == "1":
        sys.exit(main())
    sys.exit(_supervised_entry(sys.argv[1:]))
