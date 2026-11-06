#!/usr/bin/env python3
"""P0065 layer.20 ratio-1 Full block checkpoint parity.

One new block reference consumes artificial finite BF16 residual rows and
explicit non-default incoming pre bits from the canonical empty runtime state.
The returned ``output.state`` directly enters the next step; the tool never
appends a row or rolls a window.  Ordinary, trace and every executor share that
one composition; each executor threads its own returned state.

The accepted P0064 twenty-four attention bindings and ``wo_a`` conversion are
reused.  The FFN half of the same ``layers.20`` snapshot is bound from its own
names: mHC, RMSNorm, Gate weight/bias (plus an optional, validated but text
unselected ``gate.bias_vl``), the complete routed-expert table and the shared
expert's three matrices.  HC parameters may be stored as F32 or BF16 and are
decoded exactly to FP32 raw bits; norm weights are BF16 only.  Descriptor dtypes
are the observed storage dtypes.

``stage="formal"`` requires a fresh clean process, the complete model and FFN
shapes, at least five steps and no reuse.  ``stage="worktree"`` is explicitly
non-formal.  Exit: 0 pass, 1 validation or parity failure, 2 argument, I/O,
dirty, or identity failure; never skip.
"""

import argparse
import ast
import hashlib
import json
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

if "tools.ckpt_ratio1_attention_sublayer" in sys.modules:
    raise RuntimeError("ratio-1 attention sublayer was loaded before this tool")
previous = sys.modules.get("tools.ckpt_ratio1_attention_sublayer")
if previous is None:
    from tools import ckpt_ratio1_attention_sublayer as previous  # noqa: E402

base, inv = previous.base, previous.inv
attention_tool = previous.attention_tool
ref_runtime = previous.ref_runtime
runtime_tool = sys.modules["tools.ckpt_ratio1_attention_runtime"]
ConsumptionError = previous.ConsumptionError
EvidenceError = previous.EvidenceError

# The new composition oracle and its FFN dependencies must not be preloaded.
_FRESH_BLOCK_MODULES = (
    "ref.ratio1_block", "ref.ffn", "ref.swa_block", "ref.full_moe", "ref.moe",
)
_PRELOADED_BLOCK_MODULES = sorted(
    name for name in _FRESH_BLOCK_MODULES if name in sys.modules)
if _PRELOADED_BLOCK_MODULES:
    raise RuntimeError(
        "required ratio-1 block or FFN modules were loaded before this tool: "
        + ", ".join(_PRELOADED_BLOCK_MODULES))

_BLOCK_RELATIVE = "ref/ratio1_block.py"
_BLOCK_PATH = (ROOT / _BLOCK_RELATIVE).resolve()
_BLOCK_PRE_IMPORT_SHA = hashlib.sha256(_BLOCK_PATH.read_bytes()).hexdigest()
_NEW_ORACLE_SOURCES = {
    "ref.ratio1_block": "ref/ratio1_block.py",
    "ref.ffn": "ref/ffn.py",
    "ref.swa_block": "ref/swa_block.py",
    "ref.full_moe": "ref/full_moe.py",
    "ref.moe": "ref/moe.py",
}
_PRE_ORACLE_HASHES = {
    name: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    for name, relative in _NEW_ORACLE_SOURCES.items()
}
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import ratio1_block as ref_block  # noqa: E402
    from ref import ffn as ref_ffn  # noqa: E402
    from ref import swa_block as ref_swa_block  # noqa: E402
    from ref import mhc as ref_mhc  # noqa: E402
    from ref import router as ref_router  # noqa: E402
    from ref import expert as ref_expert  # noqa: E402
    from ref import moe as ref_moe  # noqa: E402
    from ref import full_moe as ref_full_moe  # noqa: E402
    from ref import shared_expert as ref_shared  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)
if Path(ref_block.__file__).resolve() != _BLOCK_PATH:
    raise RuntimeError("imported ref.ratio1_block origin differs from its source")
for _name, _relative in _NEW_ORACLE_SOURCES.items():
    if hashlib.sha256((ROOT / _relative).read_bytes()).hexdigest() != _PRE_ORACLE_HASHES[_name]:
        raise RuntimeError(f"{_relative} changed during its import window")
del _name, _relative

PLAN = "P0065"
PROGRAM = "ratio1_block_ckpt_exec"
PROTOCOL = "p0065-ratio1-block-ckpt-v1"
MAGIC = b"P65SEQ01"
LAYER = 20
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = previous.MIN_STEPS, previous.MAX_STEPS
MIN_EVIDENCE_STEPS = 5
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
MODEL_FFN_SHAPE = (2304, 384)
WINDOW, TOPK = previous.WINDOW, previous.TOPK
H = previous.H
MIX = previous.MIX

ATTENTION_ORDER = previous.TENSOR_ORDER
HC_PREFIX = f"layers.{LAYER}.hc_ffn"
FFN_PREFIX = f"layers.{LAYER}.ffn"
GATE_PREFIX = f"{FFN_PREFIX}.gate"
EXPERTS_PREFIX = f"{FFN_PREFIX}.experts"
SHARED_PREFIX = f"{FFN_PREFIX}.shared_experts"
GATE_WEIGHT = f"{GATE_PREFIX}.weight"
GATE_BIAS = f"{GATE_PREFIX}.bias"
GATE_BIAS_VL = f"{GATE_PREFIX}.bias_vl"
HC_FFN_FN = f"{HC_PREFIX}_fn"
HC_FFN_BASE = f"{HC_PREFIX}_base"
HC_FFN_SCALE = f"{HC_PREFIX}_scale"
FFN_NORM = f"layers.{LAYER}.ffn_norm.weight"
MATRICES = ("w1", "w2", "w3")

STATE_FIELDS = previous.STATE_FIELDS
FORMAL_FIELDS = previous.FORMAL_FIELDS
TRACE_FIELDS = ("attention_residual_bf16", "attention_pre_bits")
STEP_META = previous.STEP_META
STEP_ORDER = (*STEP_META, *STATE_FIELDS, *FORMAL_FIELDS)
FIELD_WIDTH = {
    **{name: previous.FIELD_WIDTH[name] for name in STATE_FIELDS},
    "residual_bf16": 2, "next_pre_bits": 4, "current_kv_bf16": 2,
    "selected": 4, "candidate_blocks": 4,
    "attention_residual_bf16": 2, "attention_pre_bits": 4,
}
HEADER_FIELDS = ("op", "layer", "d", "r", "a", "l", "g", "o", "h", "i",
                 "ffn_i", "ffn_e", "steps", "trace")
WIDTH = FIELD_WIDTH
_BYTES = {**previous._BYTES, "I8": 1}
_DTYPE_TOKEN = {**attention_tool.DTYPE_TOKEN, "I8": "i8"}
_HC_BF16_WIDENED = frozenset((
    previous.HC_FN, previous.HC_SCALE, previous.HC_BASE,
    HC_FFN_FN, HC_FFN_BASE, HC_FFN_SCALE))

RUN_KEYS = dict(previous.RUN_KEYS)
RUN_KEYS.update({
    GATE_WEIGHT: "gate_weight", GATE_BIAS: "gate_bias",
    GATE_BIAS_VL: "gate_bias_vl", HC_FFN_FN: "hc_ffn_fn",
    HC_FFN_BASE: "hc_ffn_base", HC_FFN_SCALE: "hc_ffn_scale",
    FFN_NORM: "ffn_norm",
})
for _matrix in MATRICES:
    for _part in ("weight", "scale"):
        RUN_KEYS[f"{SHARED_PREFIX}.{_matrix}.{_part}"] = (
            f"shared_{_matrix}_{_part}")
del _matrix, _part

_PRE_BITS = previous._PRE_BITS
_INPUT_RECIPE = {
    "residual": previous._INPUT_RECIPE["residual"],
    "incoming_pre_fp32_bits": list(_PRE_BITS),
    "encoding": "P65SEQ01 + steps + reserved=0, then per step row-major "
                "[H,D] BF16 uint16 and H FP32 uint32, little-endian",
}

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_DEFAULT_EXECUTOR_SOURCES = ("tests/block/ratio1_block_ckpt_exec.cpp",)
_EXTRA_GLOBS = (
    ("tests/block", ("ratio1_block_ckpt_*.cpp", "ratio1_block_ckpt_*.h")),
)
_REQUIRED_SOURCES = (
    "tests/block/ratio1_block_production_fixture.h",
    "tests/block/swa_block_ckpt_support.h",
    "tests/attn/swa_sublayer_ckpt_support.h",
    "tests/attn/swa_ckpt_support.h",
)
_SOURCE_EXPLICIT = (
    "include/df/block/ratio1_block.h",
    "src/block/ratio1_block.cpp",
    "src/block/ratio1_block_detail.h",
)
_PROCESS_PID = os.getpid()
_RUN_COUNT = 0
_FORMAL_CONSUMED = False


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
_REQUIRED_SOURCE_PATHS = tuple(ROOT / relative for relative in _REQUIRED_SOURCES)
_REQUIRED_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _REQUIRED_SOURCE_PATHS
}
_SOURCE_EXPLICIT_PATHS = tuple((ROOT / relative).resolve()
                               for relative in _SOURCE_EXPLICIT)
_SOURCE_EXPLICIT_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _SOURCE_EXPLICIT_PATHS
}

_shape = previous._shape
_counts = previous._counts
_decimal = previous._decimal
_decode_field = previous._decode_field
_ordered_fields = previous._ordered_fields
_compare_int32 = previous._compare_int32
_hex_values = previous._hex_values
_fingerprint_codes = previous._fingerprint_codes
_stat_identity = base._stat_identity
_file_sha256 = base._file_sha256
_file_identity = base._file_identity
_artifact_guard = previous._artifact_guard
_artifact_target = previous._artifact_target
_converted_guard = previous._converted_guard
_write_report = previous._write_report
_save_process = previous._save_process
_execute_timed = previous._execute_timed
_executor_list = previous._executor_list
_boundary = previous._boundary
_check_clean = base._check_clean
_evidence_class = base._evidence_class
_child_environment = previous._child_environment
_launch = previous._launch
_exclusive_write = runtime_tool._exclusive_write
_verify_artifacts = runtime_tool._verify_artifacts
verify_conversion = attention_tool.verify_conversion
_load_converted = attention_tool._load_converted
_kv_params = runtime_tool._kv_params
_attention_params = runtime_tool._attention_params


def _validate_ffn_shape(value):
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ConsumptionError("structure", "ffn_shape must be a sequence") from exc
    if len(values) != 2:
        raise ConsumptionError("structure", "ffn_shape must be (I, N)")
    intermediate, count = values
    if (not isinstance(intermediate, int) or isinstance(intermediate, bool)
            or intermediate <= 0 or intermediate % 32):
        raise ConsumptionError(
            "structure", "FFN intermediate dimension must be positive 32-aligned")
    if (not isinstance(count, int) or isinstance(count, bool) or count <= 0):
        raise ConsumptionError("structure", "FFN expert count must be positive")
    return intermediate, count


def _ffn_shape_values(shape, ffn_shape):
    shape = _shape(shape)
    intermediate, count = _validate_ffn_shape(ffn_shape)
    dim = shape[0]
    if dim % 32:
        raise ConsumptionError("structure", "hidden dimension must be 32-aligned")
    return count, dim, intermediate


def _matrix_shape(matrix, intermediate, dim):
    return (dim, intermediate) if matrix == "w2" else (intermediate, dim)


def ffn_fixed_order(with_bias_vl=False):
    """The fixed FFN rows; ``bias_vl`` is present only when the checkpoint has it."""
    names = [GATE_WEIGHT, GATE_BIAS]
    if with_bias_vl:
        names.append(GATE_BIAS_VL)
    names.extend((HC_FFN_FN, HC_FFN_BASE, HC_FFN_SCALE, FFN_NORM))
    return tuple(names)


def _shared_order():
    return tuple(f"{SHARED_PREFIX}.{matrix}.{part}"
                 for matrix in MATRICES for part in ("weight", "scale"))


def _expert_order(count):
    return tuple(f"{EXPERTS_PREFIX}.{expert_id}.{matrix}.{part}"
                 for expert_id in range(count) for matrix in MATRICES
                 for part in ("weight", "scale"))


def ffn_order(count, with_bias_vl=False):
    return ffn_fixed_order(with_bias_vl) + _shared_order() + _expert_order(count)


def tensor_order(count, with_bias_vl=False):
    return ATTENTION_ORDER + ffn_order(count, with_bias_vl)


def _run_key(name):
    """Derive the stable run row key, including every expert of any count."""
    if name in RUN_KEYS:
        return RUN_KEYS[name]
    if name.startswith(EXPERTS_PREFIX + "."):
        remainder = name[len(EXPERTS_PREFIX) + 1:]
        expert_id, matrix, part = remainder.split(".")
        return f"expert_{expert_id}_{matrix}_{part}"
    raise ConsumptionError("descriptor", f"no run row key for {name}")


def _ffn_layout(dim, intermediate, count, with_bias_vl):
    layout = {
        GATE_WEIGHT: ("bfloat16", (count, dim), frozenset({"BF16"})),
        GATE_BIAS: ("float32", (count,), frozenset({"F32"})),
    }
    if with_bias_vl:
        layout[GATE_BIAS_VL] = ("float32", (count,), frozenset({"F32"}))
    layout.update({
        HC_FFN_FN: ("float32", (MIX, H * dim), frozenset({"F32", "BF16"})),
        HC_FFN_BASE: ("float32", (MIX,), frozenset({"F32", "BF16"})),
        HC_FFN_SCALE: ("float32", (3,), frozenset({"F32", "BF16"})),
        FFN_NORM: ("bfloat16", (dim,), frozenset({"BF16"})),
    })
    for matrix in MATRICES:
        rows, cols = _matrix_shape(matrix, intermediate, dim)
        name = f"{SHARED_PREFIX}.{matrix}"
        layout[name + ".weight"] = (
            "float8_e4m3fn", (rows, cols), frozenset({"F8_E4M3"}))
        layout[name + ".scale"] = (
            "float8_e8m0fnu", (rows // 32, cols // 32),
            frozenset({"F8_E8M0"}))
    for expert_id in range(count):
        for matrix in MATRICES:
            rows, cols = _matrix_shape(matrix, intermediate, dim)
            name = f"{EXPERTS_PREFIX}.{expert_id}.{matrix}"
            layout[name + ".weight"] = (
                "float4_e2m1fn_x2", (rows, cols // 2), frozenset({"I8"}))
            layout[name + ".scale"] = (
                "float8_e8m0fnu", (rows, cols // 32), frozenset({"F8_E8M0"}))
    return layout


def expected_layout(shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
                    with_bias_vl=False):
    """Return every attention and FFN tensor with its default storage encoding."""
    shape = _shape(shape)
    count, dim, intermediate = _ffn_shape_values(shape, ffn_shape)
    layout = dict(previous.expected_layout(shape))
    for name, (runtime, tensor_shape, accepted) in _ffn_layout(
            dim, intermediate, count, with_bias_vl).items():
        storage = "BF16" if name == FFN_NORM else "F32" if name in (
            HC_FFN_FN, HC_FFN_BASE, HC_FFN_SCALE) else (
            "F8_E4M3" if name.endswith(".weight") and SHARED_PREFIX in name
            else "F8_E8M0" if name.endswith(".scale")
            else "F32" if name == GATE_BIAS or name == GATE_BIAS_VL
            else "BF16" if name == GATE_WEIGHT else "I8")
        layout[name] = (runtime, tuple(tensor_shape), storage,
                        _tensor_length(tensor_shape, storage))
    order = tensor_order(count, with_bias_vl)
    if tuple(layout) != order:
        raise ConsumptionError(
            "structure", "combined layout order differs from the fixed list")
    return layout


def _element_bytes(storage):
    try:
        return _BYTES[storage]
    except KeyError:
        raise ConsumptionError(
            "structure", f"unsupported storage {storage!r}") from None


def _tensor_length(shape, storage):
    length = _element_bytes(storage)
    for extent in shape:
        length *= extent
    return length


def _raw_ffn_binding_records(root, shape, ffn_shape):
    """Independently parse every layer.20 FFN index and shard-header binding."""
    root = Path(root).absolute()
    count, dim, intermediate = _ffn_shape_values(shape, ffn_shape)
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError(
                "descriptor", "raw index weight_map is not an object")
        with_bias_vl = GATE_BIAS_VL in weight_map
        names = ffn_order(count, with_bias_vl)
        layout = _ffn_layout(dim, intermediate, count, with_bias_vl)
        headers = {}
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
            if path not in headers:
                shard = inv.read_header(path)
                headers[path] = (shard.data_start,
                                 {entry.name: entry for entry in shard.entries})
            data_start, entries = headers[path]
            entry = entries.get(name)
            if entry is None:
                raise ConsumptionError(
                    "descriptor", f"invalid raw header entry for {name}")
            dtype, tensor_shape = entry.dtype, tuple(entry.shape)
            _, wanted_shape, accepted = layout[name]
            if dtype not in accepted or tensor_shape != wanted_shape:
                raise ConsumptionError(
                    "descriptor", f"{name}: raw header dtype/shape mismatch "
                                  f"({dtype} {list(tensor_shape)})")
            length = entry.end - entry.begin
            if length != _tensor_length(wanted_shape, dtype):
                raise ConsumptionError(
                    "descriptor", f"{name}: raw header byte length mismatch")
            records[name] = base.TensorDescriptor(
                name, str(path), data_start + entry.begin, length, dtype,
                tensor_shape)
        if tuple(records) != names:
            raise ConsumptionError(
                "descriptor", "FFN tensor order differs from the fixed list")
        return records, with_bias_vl
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            inv.CheckError) as exc:
        raise ConsumptionError(
            "descriptor", f"raw metadata parse failed: {exc}") from None


def _check_descriptor_ranges(descriptors):
    """Reject overlapping or aliased read intervals on the same shard."""
    grouped = {}
    for name, descriptor in descriptors.items():
        grouped.setdefault(descriptor.path, []).append(
            (descriptor.offset, descriptor.offset + descriptor.length, name))
    for path, items in grouped.items():
        items.sort()
        previous_end = None
        previous_name = None
        for begin, end, name in items:
            if begin < 0 or end <= begin:
                raise ConsumptionError(
                    "offset", f"{name}: invalid interval on {path}")
            if previous_end is not None and begin < previous_end:
                raise ConsumptionError(
                    "alias", f"{name}: storage overlaps {previous_name}")
            previous_end, previous_name = end, name


def _selected_snapshot(checkpoint, reference, shape=MODEL_SHAPE,
                       ffn_shape=MODEL_FFN_SHAPE):
    """Select the accepted attention rows plus the same layer.20 FFN rows."""
    shape = _shape(shape)
    count, _, _ = _ffn_shape_values(shape, ffn_shape)
    root, revision, descriptors = previous._selected_snapshot(
        checkpoint, reference, shape)
    raw, with_bias_vl = _raw_ffn_binding_records(root, shape, ffn_shape)
    descriptors.update(raw)
    _check_descriptor_ranges(descriptors)
    order = tensor_order(count, with_bias_vl)
    if tuple(descriptors) != order or len(descriptors) != len(order):
        raise ConsumptionError(
            "descriptor", "combined tensor order differs from the fixed list")
    return root, revision, descriptors, with_bias_vl


def _binding_codes(descriptor, data, name):
    """Decode one interval, retaining byte payloads without element expansion."""
    if descriptor.dtype in ("F8_E4M3", "F8_E8M0", "I8"):
        length = 1
        for extent in descriptor.shape:
            length *= extent
        if len(data) != length:
            raise ConsumptionError("row_layout", f"{name}: byte count mismatch")
        if descriptor.dtype == "F8_E4M3" and any(
                code in (0x7F, 0xFF) for code in data):
            raise ConsumptionError(
                "payload", f"{name}: NaN weight code is not accepted")
        if descriptor.dtype == "F8_E8M0" and 0xFF in data:
            raise ConsumptionError(
                "payload", f"{name}: NaN scale code is not accepted")
        return data
    return attention_tool._payload_codes(descriptor, data, name)


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE,
                  shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE):
    """Read every attention and FFN tensor once and record actual storage dtype."""
    shape = _shape(shape)
    count, _, _ = _ffn_shape_values(shape, ffn_shape)
    root, revision, descriptors, with_bias_vl = _selected_snapshot(
        checkpoint, reference, shape, ffn_shape)
    tensors = {}
    for name in tensor_order(count, with_bias_vl):
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        codes = _binding_codes(descriptor, data, name)
        widened_sha = None
        if descriptor.dtype == "BF16":
            widened, widened_sha = base._widen_bf16(codes, name)
            if name in _HC_BF16_WIDENED:
                codes = widened
        tensors[name] = base.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape,
            codes, hashlib.sha256(data).hexdigest(), widened_sha, read)
    return base.Binding(root, revision, shape, tensors)


def initial_state(shape=MODEL_SHAPE):
    """Return the canonical empty runtime state; no capacity is represented."""
    _ = _shape(shape)
    return previous.initial_state(shape)


def input_rows(steps, shape=MODEL_SHAPE):
    return previous.input_rows(steps, shape)


def _field_counts(shape, position):
    """Exact element counts of the post-step state, formal and trace fields."""
    shape = _shape(shape)
    old = previous._field_counts(shape, position)
    return {
        **{name: old[name] for name in STATE_FIELDS},
        "residual_bf16": H * shape[0],
        "next_pre_bits": H,
        "current_kv_bf16": shape[3],
        "selected": old["selected"],
        "candidate_blocks": old["candidate_blocks"],
        "attention_residual_bf16": H * shape[0],
        "attention_pre_bits": H,
    }


def _names(position, trace):
    _ = position
    return (*STATE_FIELDS, *FORMAL_FIELDS,
            *(TRACE_FIELDS if trace else ()))


def _nan_bf16(value):
    return (value & 0x7F80) == 0x7F80 and (value & 0x7F) != 0


def _finite_bf16(values, name):
    if any((value & 0x7F80) == 0x7F80 for value in values):
        raise ConsumptionError("mismatch", f"{name} contains nonfinite BF16")


def _finite_or_inf_bf16(values, name):
    if any(_nan_bf16(value) for value in values):
        raise ConsumptionError("mismatch", f"{name} contains NaN BF16")


def _finite_fp32(values, name):
    if any((value & 0x7FFFFFFF) >= 0x7F800000 for value in values):
        raise ConsumptionError("mismatch", f"{name} contains nonfinite FP32")


def _validate_success_values(record):
    _finite_bf16(record["swa_bf16"], "swa_bf16")
    _finite_or_inf_bf16(record["residual_bf16"], "residual_bf16")
    _finite_bf16(record["current_kv_bf16"], "current_kv_bf16")
    _finite_fp32(record["next_pre_bits"], "next_pre_bits")
    if "attention_residual_bf16" in record:
        _finite_bf16(record["attention_residual_bf16"],
                     "attention_residual_bf16")
        _finite_fp32(record["attention_pre_bits"], "attention_pre_bits")


def _block_step(residual_bf16, incoming_pre_bits, position, state, params, *,
                shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE, observe=True):
    """Single seam for the shared new Block composition oracle core."""
    return ref_block._evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        shape=_shape(shape), ffn_shape=_validate_ffn_shape(ffn_shape),
        observe=observe)


def _ffn_expert(binding, expert_id, intermediate, dim):
    matrices = []
    for matrix in MATRICES:
        rows, cols = _matrix_shape(matrix, intermediate, dim)
        name = f"{EXPERTS_PREFIX}.{expert_id}.{matrix}"
        weight = binding.tensors[name + ".weight"].codes
        scale = binding.tensors[name + ".scale"].codes
        if len(weight) != rows * (cols // 2):
            raise ConsumptionError(
                "row_layout", f"{name}.weight: packed length mismatch")
        if len(scale) != rows * (cols // 32):
            raise ConsumptionError(
                "row_layout", f"{name}.scale: scale length mismatch")
        matrices.append(ref_expert.FP4Matrix(rows, cols, weight, scale))
    return ref_moe.FP4Expert(*matrices)


def _ffn_shared(binding, matrix, intermediate, dim):
    rows, cols = _matrix_shape(matrix, intermediate, dim)
    name = f"{SHARED_PREFIX}.{matrix}"
    weight = binding.tensors[name + ".weight"].codes
    scale = binding.tensors[name + ".scale"].codes
    if len(weight) != rows * cols:
        raise ConsumptionError(
            "row_layout", f"{name}.weight: payload length mismatch")
    if len(scale) != (rows // 32) * (cols // 32):
        raise ConsumptionError(
            "row_layout", f"{name}.scale: scale length mismatch")
    return ref_shared.FP8Matrix(rows, cols, weight, scale)


def _hc_codes(tensor):
    """Return decoded FP32 HC bits; BF16 HC storage was widened at binding."""
    if tensor.dtype == "F32":
        return tuple(tensor.codes)
    if tensor.dtype == "BF16":
        return tuple(tensor.codes)
    raise ConsumptionError(
        "matrix", f"{tensor.name}: unsupported HC storage {tensor.dtype}")


def _attention_hc_params(binding, shape):
    dim = _shape(shape)[0]
    hc = ref_mhc.HcParams(
        dim, _hc_codes(binding.tensors[previous.HC_FN]),
        _hc_codes(binding.tensors[previous.HC_SCALE]),
        _hc_codes(binding.tensors[previous.HC_BASE]))
    norm = tuple(binding.tensors[previous.NORM_NAME].codes)
    if len(norm) != dim:
        raise ConsumptionError(
            "row_layout", "attn_norm length does not equal D")
    return hc, norm


def _ffn_params(binding, shape, ffn_shape, with_bias_vl):
    shape = _shape(shape)
    count, dim, intermediate = _ffn_shape_values(shape, ffn_shape)
    hc = ref_mhc.HcParams(
        dim, _hc_codes(binding.tensors[HC_FFN_FN]),
        _hc_codes(binding.tensors[HC_FFN_SCALE]),
        _hc_codes(binding.tensors[HC_FFN_BASE]))
    norm = binding.tensors[FFN_NORM].codes
    gate = ref_router.GateMatrix(
        count, dim, binding.tensors[GATE_WEIGHT].codes)
    bias = binding.tensors[GATE_BIAS].codes
    bias_vl = (
        binding.tensors[GATE_BIAS_VL].codes
        if with_bias_vl and GATE_BIAS_VL in binding.tensors else None)
    experts = tuple(
        _ffn_expert(binding, expert_id, intermediate, dim)
        for expert_id in range(count))
    shared = tuple(
        _ffn_shared(binding, matrix, intermediate, dim) for matrix in MATRICES)
    return ref_block.SwaBlockFfnParams(
        hc, norm, gate, bias, experts, shared[0], shared[1], shared[2],
        False, bias_vl)


def _block_params(binding, converted, shape, ffn_shape, with_bias_vl):
    attention_hc, norm = _attention_hc_params(binding, shape)
    attention = ref_block.Ratio1AttentionSublayerParams(
        attention_hc, norm,
        ref_runtime.Ratio1AttentionRuntimeParams(
            _kv_params(binding), _attention_params(binding, converted, shape)))
    return ref_block.Ratio1BlockParams(
        attention, _ffn_params(binding, shape, ffn_shape, with_bias_vl))


def oracle_steps(rows, binding, steps, converted, shape=MODEL_SHAPE,
                 ffn_shape=MODEL_FFN_SHAPE, with_bias_vl=None, progress=None):
    """One new Block step per position; state comes only from its output."""
    shape = _shape(shape)
    ffn_shape = _validate_ffn_shape(ffn_shape)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(rows) != steps:
        raise ConsumptionError("input", "row count differs from steps")
    if with_bias_vl is None:
        with_bias_vl = GATE_BIAS_VL in binding.tensors
    dim = shape[0]
    for position, row in enumerate(rows):
        residual = row["residual_bf16"]
        pre = row["incoming_pre_bits"]
        if len(residual) != H * dim:
            raise ConsumptionError("input", "residual length does not equal H*D")
        if len(pre) != H:
            raise ConsumptionError(
                "input", "incoming pre length does not equal H")
        base._widen_bf16(residual, f"input[{position}].residual")
        for index, value in enumerate(pre):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value <= 0xFFFFFFFF):
                raise ConsumptionError(
                    "input", f"input[{position}].incoming_pre[{index}] is not "
                             f"a raw uint32")
    params = _block_params(binding, converted, shape, ffn_shape, with_bias_vl)
    state = initial_state(shape)
    records = []
    for position, row in enumerate(rows):
        started = time.monotonic()
        try:
            trace = _block_step(
                tuple(row["residual_bf16"]), tuple(row["incoming_pre_bits"]),
                position, state, params, shape=shape, ffn_shape=ffn_shape,
                observe=True)
            output = trace.output
            state = output.state
            if state.next_position != position + 1:
                raise ValueError("state progress differs from the step")
            size = _counts(shape, position)
            pool = output.selection.pool
            if pool.position != position or pool.visible_rows != size["rows"]:
                raise ValueError("candidate pool metadata differs from position")
            if len(output.selection.selected) != size["selected"]:
                raise ValueError("selected slot count differs from metadata")
            if len(pool.blocks) != size["pool_blocks"]:
                raise ValueError("candidate block count differs from metadata")
            record = {
                "position": position, "next": state.next_position,
                "rows": size["rows"], "selected_rows": size["selected"],
                "blocks": size["blocks"], "pool_blocks": size["pool_blocks"],
                "pool_position": pool.position, "pool_visible": pool.visible_rows,
                "main_packed": tuple(state.main_packed),
                "main_scales": tuple(state.main_scales),
                "index_packed": tuple(state.index_packed),
                "index_scales": tuple(state.index_scales),
                "swa_bf16": tuple(state.swa_bf16),
                "residual_bf16": tuple(output.residual_bf16),
                "next_pre_bits": tuple(output.next_pre_bits),
                "current_kv_bf16": tuple(output.current_kv_bf16),
                "selected": tuple(value & 0xFFFFFFFF
                                  for value in output.selection.selected),
                "candidate_blocks": tuple(value & 0xFFFFFFFF
                                          for value in pool.blocks),
                "attention_residual_bf16": tuple(trace.attention_residual_bf16),
                "attention_pre_bits": tuple(trace.attention_pre_bits),
            }
            counts = _field_counts(shape, position)
            for name, length in counts.items():
                if len(record[name]) != length:
                    raise ValueError(f"{name} length differs from its metadata")
            _validate_success_values(record)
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


def _head_line(op, shape, steps, trace, ffn_shape):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    intermediate, count = _validate_ffn_shape(ffn_shape)
    return (f"head {PROTOCOL} op={op} layer={LAYER} d={dim} r={rank} "
            f"a={heads} l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} ffn_i={intermediate} ffn_e={count} "
            f"steps={steps} trace={int(trace)}")


def conversion_descriptor(binding, output, shape=MODEL_SHAPE,
                          ffn_shape=MODEL_FFN_SHAPE):
    """Build the strict converter descriptor; FFN rows are not converted."""
    lines = [
        _head_line("convert-woa", shape, 1, 0, ffn_shape),
        attention_tool._row_line(
            "woa_weight", "f8e4m3", binding.tensors[attention_tool.WOA].shape,
            binding.tensors[attention_tool.WOA].path,
            binding.tensors[attention_tool.WOA].offset,
            binding.tensors[attention_tool.WOA].length),
        attention_tool._row_line(
            "woa_scale", "f8e8m0",
            binding.tensors[attention_tool.WOA_SCALE].shape,
            binding.tensors[attention_tool.WOA_SCALE].path,
            binding.tensors[attention_tool.WOA_SCALE].offset,
            binding.tensors[attention_tool.WOA_SCALE].length),
        f"output {attention_tool._path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def descriptor_text(binding, steps, trace, converted, shape, sequence,
                    ffn_shape=MODEL_FFN_SHAPE, with_bias_vl=None):
    """Old attention rows followed by the same layer.20 FFN rows."""
    shape = _shape(shape)
    ffn_shape = _validate_ffn_shape(ffn_shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if with_bias_vl is None:
        with_bias_vl = GATE_BIAS_VL in binding.tensors
    count = ffn_shape[1]
    lines = [_head_line("run", shape, steps, trace, ffn_shape)]
    for name in ATTENTION_ORDER:
        tensor = binding.tensors[name]
        lines.append(attention_tool._row_line(
            previous.RUN_KEYS[name], _DTYPE_TOKEN[tensor.dtype],
            tensor.shape, tensor.path, tensor.offset, tensor.length))
    for name in ffn_order(count, with_bias_vl):
        tensor = binding.tensors[name]
        lines.append(attention_tool._row_line(
            _run_key(name), _DTYPE_TOKEN[tensor.dtype], tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    _ = (converted, sequence)
    return "\n".join(lines) + "\n"


def _convert(executable, binding, workdir, environment, shape, ffn_shape,
             progress=None):
    output = Path(workdir) / attention_tool.CONVERTED_WO_A
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / "convert-woa.descriptor"
    text = conversion_descriptor(binding, output, shape, ffn_shape)
    descriptor = attention_tool.write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", executor=str(executable))
    process = _launch(
        executable, ["convert-woa", "--descriptor", str(descriptor_path)],
        "convert-woa", environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = attention_tool._parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, shape)
        return _load_converted(
            output, binding, process, verification, shape)
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(
            error.code, error.detail, {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(
            wrapped.code, wrapped.detail, {"process": process}) from None


def _binding_report(binding):
    items = {}
    for name in binding.tensors:
        tensor = binding.tensors[name]
        item = {"name": name, "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": tensor.dtype},
                "reads": [tensor.read]}
        if tensor.dtype == "BF16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        items[_run_key(name)] = item
    return items


def _payload_digests(binding):
    return {name: tensor.payload_sha256
            for name, tensor in binding.tensors.items()}


def _verify_binding_codes(binding, descriptors, digests):
    """Re-read every interval and prove the bound payloads are the consumed ones."""
    if set(binding.tensors) != set(descriptors) or len(binding.tensors) != len(
            descriptors):
        raise ConsumptionError("identity", "binding tensor set changed")
    for name in descriptors:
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
        observed = _binding_codes(descriptor, data, name)
        if descriptor.dtype == "BF16" and name in _HC_BF16_WIDENED:
            observed, _ = base._widen_bf16(observed, name)
        if observed != tensor.codes:
            raise ConsumptionError(
                "identity", f"binding codes differ from payload bytes: {name}")


def _verify_material(binding, descriptors, digests, converted):
    """Reject callable, raw payload and converted drift before consumption."""
    _callable_identity()
    _verify_binding_codes(binding, descriptors, digests)
    attention_tool._verify_converted_codes(converted, binding)


def _source_records(executor_sources=None):
    paths = [Path(path).absolute()
             for path in (_EXTRA_SOURCES if executor_sources is None
                          else executor_sources)]
    sources = previous._source_records()
    seen = {record["path"] for record in sources}
    extras = [(_SELF_PATH, _SELF_SHA256, "tools/ckpt_ratio1_block.py")]
    extras += [
        (path, _SOURCE_EXPLICIT_INITIAL[path],
         path.relative_to(ROOT).as_posix()
         if path.is_relative_to(ROOT) else str(path))
        for path in _SOURCE_EXPLICIT_PATHS
    ]
    extras += [
        (path, _REQUIRED_SOURCES_INITIAL[path], relative)
        for path, relative in zip(_REQUIRED_SOURCE_PATHS, _REQUIRED_SOURCES)
    ]
    extras += [
        (path, _EXTRA_SOURCES_INITIAL.get(path),
         path.relative_to(ROOT).as_posix()
         if path.is_relative_to(ROOT) else str(path))
        for path in paths
    ]
    for path, loaded, relative in extras:
        if str(path) in seen:
            continue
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
        sources.append({"relative": relative, "path": str(path),
                        "sha256": sha256, "loaded_sha256": loaded})
        seen.add(str(path))
    return sources


_NEW_MODULE_OBJECTS = {}
_NEW_MODULE_IDENTITIES = {}
for _module_name, _module in list(sys.modules.items()):
    if not _module_name.startswith("ref."):
        continue
    _loader = getattr(_module, "__loader__", None)
    if not isinstance(_loader, base._SourceOnlyLoader):
        continue
    _path = Path(_module.__file__).resolve()
    _digest = hashlib.sha256(_path.read_bytes()).hexdigest()
    _loaded = base._DISK_BEFORE_IMPORT.get(_path)
    if _loaded != _digest:
        raise RuntimeError(
            f"oracle module source changed after its import: {_module_name}")
    _NEW_MODULE_OBJECTS[_module_name] = (
        _module, _loader, getattr(_module, "__spec__", None), _path, _digest)
    _NEW_MODULE_IDENTITIES[_module_name] = {
        "origin": str(_path), "source_sha256": _digest,
        "preloaded_before_import": _module_name in base.IMPORT_MODULE_IDENTITIES,
        "source": _path.relative_to(ROOT).as_posix(), "loader": "source-only",
    }
del _module_name, _module, _loader, _path, _digest, _loaded
_REQUIRED_NEW_MODULES = frozenset(_NEW_ORACLE_SOURCES)
_MISSING_NEW_MODULES = sorted(_REQUIRED_NEW_MODULES - set(_NEW_MODULE_IDENTITIES))
if _MISSING_NEW_MODULES:
    raise RuntimeError(
        "required Block oracle modules were not imported: "
        + ", ".join(_MISSING_NEW_MODULES))


def _modules():
    for name, (module, loader, spec, path, digest) in _NEW_MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or getattr(module, "__spec__", None) is not spec
                or (spec is not None and spec.loader is not loader)
                or Path(module.__file__).resolve() != path
                or _file_sha256(path) != digest):
            raise ConsumptionError(
                "identity", f"oracle module identity changed: {name}")
    if (globals().get("__spec__") is not _SELF_SPEC
            or globals().get("__loader__") is not _SELF_LOADER
            or Path(globals().get("__file__", "")).resolve() != _SELF_PATH
            or (_SELF_SPEC is not None and _SELF_SPEC.loader is not _SELF_LOADER)):
        raise ConsumptionError(
            "identity", "tool module identity changed: loader/spec/file")
    try:
        current = previous._modules()
    except (RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise ConsumptionError("identity", str(error)) from None
    current.update(_NEW_MODULE_IDENTITIES)
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_block.py", "loader": "source-only"}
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
    ("_block_step", None, "_block_step"),
    ("oracle_steps", None, "oracle_steps"),
    ("initial_state", None, "initial_state"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("run", None, "run"),
    ("load_bindings", None, "load_bindings"),
    ("_selected_snapshot", None, "_selected_snapshot"),
    ("_check_descriptor_ranges", None, "_check_descriptor_ranges"),
    ("_raw_ffn_binding_records", None, "_raw_ffn_binding_records"),
    ("_ffn_params", None, "_ffn_params"),
    ("_ffn_layout", None, "_ffn_layout"),
    ("_binding_codes", None, "_binding_codes"),
    ("descriptor_text", None, "descriptor_text"),
    ("conversion_descriptor", None, "conversion_descriptor"),
    ("_convert", None, "_convert"),
    ("verify_conversion", None, "verify_conversion"),
    ("_load_converted", None, "_load_converted"),
    ("_verify_binding_codes", None, "_verify_binding_codes"),
    ("_verify_material", None, "_verify_material"),
    ("_source_records", None, "_source_records"),
    ("_modules", None, "_modules"),
    ("_self_source_check", None, "_self_source_check"),
    ("_identity", None, "_identity"),
    ("_launch", None, "_launch"),
    ("_save_process", None, "_save_process"),
    ("ref.ratio1_block._evaluate", ref_block, "_evaluate"),
    ("ref.ratio1_block.ratio1_block_step", ref_block, "ratio1_block_step"),
    ("ref.ratio1_block.trace_ratio1_block_step", ref_block,
     "trace_ratio1_block_step"),
    ("ref.ratio1_block._ffn_metadata", ref_block, "_ffn_metadata"),
    ("ref.ratio1_block._snapshot_ffn", ref_block, "_snapshot_ffn"),
    ("ref.swa_block._snapshot_ffn", ref_swa_block, "_snapshot_ffn"),
    ("ref.swa_block._ffn_metadata", ref_swa_block, "_ffn_metadata"),
    ("ref.swa_block._hc_params", ref_swa_block, "_hc_params"),
    ("ref.swa_block._encoded_sequence", ref_swa_block, "_encoded_sequence"),
    ("ref.swa_block._gate_matrix", ref_swa_block, "_gate_matrix"),
    ("ref.swa_block._experts", ref_swa_block, "_experts"),
    ("ref.ffn._evaluate", ref_ffn, "_evaluate"),
    ("ref.ffn.ffn", ref_ffn, "ffn"),
    ("ref.ffn._shared_matrices", ref_ffn, "_shared_matrices"),
    ("ref.ffn.full_moe", ref_ffn, "full_moe"),
    ("ref.full_moe.moe", ref_full_moe, "moe"),
    ("ref.full_moe._evaluate", ref_full_moe, "_evaluate"),
    ("ref.full_moe.routed", ref_full_moe, "routed"),
    ("ref.full_moe.shared_expert", ref_full_moe, "shared_expert"),
    ("ref.moe.routed", ref_moe, "routed"),
    ("ref.moe._evaluate", ref_moe, "_evaluate"),
    ("ref.moe.route", ref_moe, "route"),
    ("ref.moe.expert", ref_moe, "expert"),
    ("ref.shared_expert.shared_expert", ref_shared, "shared_expert"),
    ("ref.router.route", ref_router, "route"),
    ("ref.expert.expert", ref_expert, "expert"),
)


def _callable_identity():
    try:
        previous._self_source_check()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    report = previous._callable_identity()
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
        report[label] = {
            "module": __name__ if module is None else getattr(
                module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": hashlib.sha256(repr((
                code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
                code.co_nlocals, code.co_stacksize, code.co_flags,
                code.co_code, code.co_names, code.co_varnames, code.co_freevars,
                code.co_cellvars, code.co_firstlineno, code.co_filename,
                code.co_name, code.co_qualname,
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


def sequence_payload(rows, shape=MODEL_SHAPE):
    """P65SEQ01 + steps + zero + per-step H*D uint16 then H uint32."""
    dim = _shape(shape)[0]
    body = bytearray()
    for position, row in enumerate(rows):
        residual = row["residual_bf16"]
        pre = row["incoming_pre_bits"]
        if len(residual) != H * dim:
            raise ConsumptionError(
                "input", f"row {position}: residual width differs from H*D")
        if len(pre) != H:
            raise ConsumptionError(
                "input", f"row {position}: incoming pre width differs from H")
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
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "steps": len(rows),
            "step_bytes": H * _shape(shape)[0] * 2 + H * 4}


write_inputs = write_sequence


def read_response(text, binding, steps, trace=0, test_shape=False,
                  shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE):
    """Validate the strict executor response and decode one record per step."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ConsumptionError("argument", "steps must be a positive integer")
    if binding is not None and tuple(shape) == MODEL_SHAPE:
        shape = tuple(binding.shape)
    shape = _shape(shape)
    intermediate, count = _validate_ffn_shape(ffn_shape)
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
    if len(header) != len(HEADER_FIELDS) + 2 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (("layer", LAYER), ("d", dim), ("r", rank),
                         ("a", heads), ("l", head_dim), ("g", groups),
                         ("o", o_rank), ("h", index_heads), ("i", index_dim),
                         ("ffn_i", intermediate), ("ffn_e", count),
                         ("steps", steps), ("trace", trace)):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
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
        size = _counts(shape, position)
        expected_meta = {"next": position + 1,
                         "pool_position": position,
                         "pool_visible": size["rows"]}
        record = {"position": position, "rows": size["rows"],
                  "selected_rows": size["selected"], "blocks": size["blocks"],
                  "pool_blocks": size["pool_blocks"]}
        for name in STEP_META:
            value = _decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in (*STATE_FIELDS, *FORMAL_FIELDS,
                     *(TRACE_FIELDS if trace else ())):
            record[name] = _decode_field(
                values[name], f"step {position}.{name}",
                counts[name], FIELD_WIDTH[name])
        record["selected"] = tuple(value & 0xFFFFFFFF
                                   for value in record["selected"])
        record["candidate_blocks"] = tuple(
            value & 0xFFFFFFFF for value in record["candidate_blocks"])
        results.append(record)
    return results


parse_response = read_response


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Bit-exact comparison for every field; success has no NaN exception."""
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
                     "pool_position", "pool_visible"):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        fields = {}
        for name in _names(want["position"], trace):
            label = f"step {want['position']}.{name}"
            if FIELD_WIDTH[name] == 4:
                fields[name] = _compare_int32(
                    label, want[name], got[name])
            else:
                fields[name] = base._compare_values(
                    label, want[name], got[name], FIELD_WIDTH[name])
        _validate_success_values(got)
        total += sum(value["elements"] for value in fields.values())
        reports[str(want["position"])] = fields
    return total, reports


compare_steps = compare_run


def _step_report(record):
    report = {name: record[name] for name in
              ("position", "next", "rows", "selected_rows", "blocks",
               "pool_blocks", "pool_position", "pool_visible")}
    for name in (*STATE_FIELDS, *FORMAL_FIELDS, *TRACE_FIELDS):
        report[name] = _hex_values(record[name], FIELD_WIDTH[name])
    return report


def _ffn_report(binding, shape, ffn_shape, with_bias_vl):
    count, dim, intermediate = _ffn_shape_values(shape, ffn_shape)
    hc = {
        "storage": {name: binding.tensors[name].dtype for name in (
            HC_FFN_FN, HC_FFN_BASE, HC_FFN_SCALE, FFN_NORM)},
        "fn_fp32": _fingerprint_codes(
            _hc_codes(binding.tensors[HC_FFN_FN]), 4),
        "base_fp32": _fingerprint_codes(
            _hc_codes(binding.tensors[HC_FFN_BASE]), 4),
        "scale_fp32": _fingerprint_codes(
            _hc_codes(binding.tensors[HC_FFN_SCALE]), 4),
        "norm_bf16": _fingerprint_codes(binding.tensors[FFN_NORM].codes, 2),
    }
    gate = {
        "n": count, "d": dim,
        "weight_bf16": _fingerprint_codes(
            binding.tensors[GATE_WEIGHT].codes, 2),
        "bias_fp32": _fingerprint_codes(binding.tensors[GATE_BIAS].codes, 4),
        "bias_vl_fp32": (
            _fingerprint_codes(binding.tensors[GATE_BIAS_VL].codes, 4)
            if with_bias_vl else None),
        "image_token": False,
        "selected_bias": "gate.bias (text path)",
    }
    shared = {}
    for matrix in MATRICES:
        rows, cols = _matrix_shape(matrix, intermediate, dim)
        name = f"{SHARED_PREFIX}.{matrix}"
        shared[matrix] = {
            "n": rows, "k": cols,
            "weight": _fingerprint_codes(
                binding.tensors[name + ".weight"].codes, 1),
            "scale": _fingerprint_codes(
                binding.tensors[name + ".scale"].codes, 1),
        }
    return {
        "namespace": FFN_PREFIX, "dim": dim, "intermediate": intermediate,
        "routed_experts": count, "bias_vl_present": with_bias_vl,
        "hc": hc, "gate": gate, "shared": shared,
        "expert_table": {
            "routed_experts": count, "intermediate": intermediate,
            "descriptors": len(ffn_order(count, with_bias_vl)),
            "scope": "complete table bound, read and preflighted; routing "
                     "consumes the same-step Attention seam"},
    }


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, ffn_shape=MODEL_FFN_SHAPE,
        test_shape=False, artifacts=None, asan_exes=(), asan_preload=None,
        executor_env=None, executor_sources=None, progress=None):
    """Run the fixed layer.20 ratio-1 Full block continuation."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "program": PROGRAM, "pass": False,
              "requested_stage": stage, "stage": stage,
              "test_shape": bool(test_shape), "formal_clean": False,
              "steps": steps, "evidence_class": "none", "processes": [],
              "executors": [], "environment_contract": "ENV-A",
              "runtime_profile": 0,
              "runtime_profile_note": "0 means no profiling or alternate "
                                      "runtime core; the new Block still "
                                      "evaluates the ordinary Attention and "
                                      "FFN cores internally",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder},
              "counts": {"bound_tensors": 0, "run_rows": 0,
                         "converted_payloads": 0}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    workdir = None
    try:
        if stage not in ("formal", "worktree"):
            raise ConsumptionError("argument", "stage must be formal or worktree")
        shape = _shape(shape)
        ffn_shape = _validate_ffn_shape(ffn_shape)
        if test_shape and shape not in SMALL_SHAPES:
            raise ConsumptionError(
                "argument", "synthetic shape is outside the executor set")
        if test_shape and stage == "formal":
            raise ConsumptionError(
                "argument", "synthetic shape cannot be formal evidence")
        if not test_shape and shape != MODEL_SHAPE:
            raise ConsumptionError(
                "argument", "non-test evidence fixes the model shape")
        if stage == "formal" and tuple(ffn_shape) != MODEL_FFN_SHAPE:
            raise ConsumptionError(
                "argument", "formal evidence fixes the complete FFN shape")
        minimum_steps = MIN_STEPS if test_shape else MIN_EVIDENCE_STEPS
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or not minimum_steps <= steps <= MAX_STEPS):
            raise ConsumptionError(
                "argument",
                f"steps must be an integer in "
                f"[{minimum_steps}, {MAX_STEPS}]")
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
                "raw": "descriptor/stdout/stderr/process/timing records, mode 0600"}
        rows = input_rows(steps, shape)
        for position, row in enumerate(rows):
            base._widen_bf16(row["residual_bf16"], f"input[{position}].residual")
        note("arguments", shape=list(shape), ffn_shape=list(ffn_shape),
             steps=steps, executors=len(executables))
        count = ffn_shape[1]

        current_stage = "identity_initial"
        root, revision, descriptors, with_bias_vl = _selected_snapshot(
            checkpoint, reference, shape, ffn_shape)
        expected = tensor_order(count, with_bias_vl)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape, ffn_shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        if tuple(binding.shape) != tuple(shape):
            raise ConsumptionError(
                "identity", "binding shape differs from the selected snapshot")
        if set(binding.tensors) != set(expected) or len(binding.tensors) != len(
                expected):
            raise ConsumptionError(
                "identity", "binding tensor set differs from the selected snapshot")
        for name in expected:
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
                   "index_head_dim": shape[7]},
            ffn_shape={"intermediate": ffn_shape[0], "routed_experts": count},
            bias_vl_present=with_bias_vl,
            counts={"bound_tensors": len(expected),
                    "run_rows": len(expected), "converted_payloads": 0,
                    "attention_rows": len(ATTENTION_ORDER),
                    "ffn_rows": len(ffn_order(count, with_bias_vl)),
                    "routed_experts": count})
        report["binding"] = _binding_report(binding)
        report["hc"] = {
            "storage": {name: binding.tensors[name].dtype
                        for name in previous.HC_ORDER},
            "fn_fp32": _fingerprint_codes(
                _hc_codes(binding.tensors[previous.HC_FN]), 4),
            "scale_fp32": _fingerprint_codes(
                _hc_codes(binding.tensors[previous.HC_SCALE]), 4),
            "base_fp32": _fingerprint_codes(
                _hc_codes(binding.tensors[previous.HC_BASE]), 4),
            "norm_bf16": _fingerprint_codes(
                binding.tensors[previous.NORM_NAME].codes, 2),
        }
        report["ffn"] = _ffn_report(binding, shape, ffn_shape, with_bias_vl)
        report["input_recipe"] = _INPUT_RECIPE
        report["inputs"] = [
            {"position": position,
             "residual": {"elements": len(row["residual_bf16"]),
                          **_fingerprint_codes(row["residual_bf16"], 2)},
             "incoming_pre": {"elements": len(row["incoming_pre_bits"]),
                              **_fingerprint_codes(
                                  row["incoming_pre_bits"], 4)}}
            for position, row in enumerate(rows)]
        report["state_capacity"] = {
            "initial_next_position": 0,
            "compressed_rows": steps,
            "swa_rows": min(steps, WINDOW - 1)}
        report["initial_state"] = {
            "next_position": 0,
            "main_packed": [], "main_scales": [], "index_packed": [],
            "index_scales": [], "swa_bf16": []}
        digests = _payload_digests(binding)
        _verify_binding_codes(binding, descriptors, digests)
        note("binding", tensors=len(expected))

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        _check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0065-ratio1-block-"))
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
            "note": "descriptor, input sequence and converted payload are "
                    "removed after the run; path/bytes/sha256 records stay "
                    "authoritative",
        }

        current_stage = "binding_verify"
        _verify_binding_codes(binding, descriptors, digests)
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_sequence(workdir / "inputs.bin", rows, shape)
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
        converter = next(
            (executable for executable in executables
             if not is_asan[str(executable)]), None)
        if converter is None:
            raise ConsumptionError(
                "argument", "conversion requires a non-ASan executor")
        converted = _convert(
            converter, binding, workdir,
            _child_environment(converter, is_asan, env_by_path, preload),
            shape, ffn_shape, note)
        converted_stat = _stat_identity(converted.path)
        report["counts"]["converted_payloads"] = 1
        report["conversion"] = {
            "executor": str(converter),
            "raw": {
                "weight": {
                    "name": attention_tool.WOA,
                    "path": binding.tensors[attention_tool.WOA].path,
                    "offset": binding.tensors[attention_tool.WOA].offset,
                    "length": binding.tensors[attention_tool.WOA].length,
                    "payload_sha256":
                        binding.tensors[attention_tool.WOA].payload_sha256},
                "scale": {
                    "name": attention_tool.WOA_SCALE,
                    "path": binding.tensors[attention_tool.WOA_SCALE].path,
                    "offset": binding.tensors[attention_tool.WOA_SCALE].offset,
                    "length": binding.tensors[attention_tool.WOA_SCALE].length,
                    "payload_sha256":
                        binding.tensors[attention_tool.WOA_SCALE].payload_sha256},
            },
            "converted": {"path": converted.path, "bytes": converted.size,
                          "sha256": converted.sha256,
                          "widened_sha256": converted.widened_sha256,
                          "stat": converted_stat},
            "verification": converted.verification,
            "all_finite": True,
            "process": converted.process,
        }
        report["processes"].append(converted.process)
        current_stage = "conversion_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_binding_codes(binding, descriptors, digests)
        attention_tool._verify_converted_codes(converted, binding)
        note("conversion_done", bytes=converted.size)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_material(binding, descriptors, digests, converted)
        current_stage = "oracle"
        oracle = oracle_steps(
            rows, binding, steps, converted, shape, ffn_shape, with_bias_vl,
            note)
        report["oracle"] = {
            "source": "ref/ratio1_block.py::_evaluate(observe=True)",
            "steps": steps, "runtime_calls": steps, "runtime_profile": 0,
            "runtime_profile_note": "no profiling or alternate runtime core; "
                                    "each step evaluates the ordinary Attention "
                                    "and FFN cores inside the new Block",
            "state_threading": "previous returned output.state is the next "
                               "call input; no external history append or "
                               "window roll",
            "reuse": "one fresh Block step per position shared by "
                     "ordinary/trace and every executor",
            "attention_to_ffn": "FFN consumes the same-step Attention "
                                "residual and next pre",
            "records": [_step_report(record) for record in oracle],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_binding_codes(binding, descriptors, digests)
        attention_tool._verify_converted_codes(converted, binding)
        note("oracle_done", steps=steps)

        total = 0
        descriptors_text = {}
        descriptor_texts = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, converted, shape,
                                   sequence, ffn_shape, with_bias_vl)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptors_text[trace] = attention_tool.write_descriptor(target, text)
            descriptor_texts[trace] = text
            if artifact_directory is not None:
                artifact_files.append(_exclusive_write(
                    artifact_directory, f"run-trace{trace}.descriptor",
                    text.encode("utf-8")))
        _verify_artifacts(sequence, descriptors_text)
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": _file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            report["executors"].append(record)
            child_env = _child_environment(
                executable, is_asan, env_by_path, preload)
            for trace in (0, 1):
                descriptor = descriptors_text[trace]
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, descriptors_text)
                _converted_guard(converted, converted_stat)
                _verify_material(binding, descriptors, digests, converted)
                current_stage = f"execute:{executable}:trace={trace}"
                try:
                    process = _launch(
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
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = read_response(
                    process["stdout"], binding, steps, trace, test_shape, shape,
                    ffn_shape)
                comparisons, fields = compare_run(parsed, oracle, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, descriptors_text)
                _converted_guard(converted, converted_stat)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, descriptors_text)
        _converted_guard(converted, converted_stat)
        attention_tool._verify_converted_codes(converted, binding)
        _verify_binding_codes(binding, descriptors, digests)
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
            stage == "formal" and not test_shape
            and tuple(shape) == MODEL_SHAPE
            and tuple(ffn_shape) == MODEL_FFN_SHAPE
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
    print(f"P0065 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def _report_bytes(report):
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_report_fd(fd, payload):
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("report write made no progress")
        view = view[written:]
    os.fsync(fd)


def _reserve_report(checkpoint, target_path):
    """Refuse an existing target, create parents and reserve a mode-0600 file."""
    target = base._validate_report_target(checkpoint, target_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ConsumptionError(
            "io", f"cannot create report parent: {error}") from None
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise ConsumptionError(
            "argument", f"report target already exists: {target}") from None
    except OSError as error:
        raise ConsumptionError(
            "io", f"cannot create report target: {error}") from None
    try:
        os.fchmod(fd, 0o600)
    except OSError as error:
        os.close(fd)
        raise ConsumptionError(
            "io", f"cannot set report mode: {error}") from None
    return target, fd


def _report_write_failed(report, error):
    """Mark the completed result as a report-write failure without dropping it."""
    original = report.get("failure")
    report["pass"] = False
    report["formal_clean"] = False
    report["evidence_class"] = "none"
    report["failure"] = {"code": "io",
                         "detail": f"report write failed: {error}",
                         "stage": "report_write"}
    if original is not None:
        report["original_failure"] = original
    return report


def _fallback_report(report, error):
    """Keep the complete report in an already-created artifact directory."""
    directory = (report.get("artifacts") or {}).get("directory")
    if not directory:
        return None
    try:
        return _exclusive_write(
            Path(directory), "report.json", _report_bytes(report))
    except OSError:
        return None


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
                        help=f"row count in [{MIN_EVIDENCE_STEPS}, {MAX_STEPS}]")
    parser.add_argument("--stage", choices=("worktree", "formal"),
                        default="worktree",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path,
                        help="executor C++ source/header for the identity window")
    parser.add_argument("--report", dest="report_path", required=True, type=Path,
                        help="new JSON report path")
    parser.add_argument("--artifacts", type=Path, default=None,
                        help="new directory for raw per-process evidence")
    args = parser.parse_args(argv)
    target = None
    fd = None
    try:
        target, fd = _reserve_report(args.checkpoint, args.report_path)
        report = run(args.checkpoint, args.reference, args.exe,
                     steps=args.steps, stage=args.stage,
                     artifacts=args.artifacts, asan_exes=args.asan_exe,
                     asan_preload=args.asan_preload,
                     executor_sources=args.executor_source or None,
                     progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        try:
            _write_report_fd(fd, _report_bytes(report))
            os.close(fd)
            fd = None
        except OSError as error:
            _report_write_failed(report, error)
            fallback = _fallback_report(report, error)
            print(f"RESULT FAIL report write: {error}"
                  + (f"; fallback: {fallback['path']}" if fallback else ""),
                  file=sys.stderr)
            return 2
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
        if fd is not None:
            try:
                _write_report_fd(fd, _report_bytes(report))
                os.close(fd)
                fd = None
            except OSError as failure:
                _report_write_failed(report, failure)
                fallback = _fallback_report(report, failure)
                print(f"RESULT FAIL {error}; report: {failure}"
                      + (f"; fallback: {fallback['path']}" if fallback else ""),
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
        if fd is not None:
            try:
                _write_report_fd(fd, _report_bytes(failure))
                os.close(fd)
                fd = None
            except OSError as write_error:
                _report_write_failed(failure, write_error)
                fallback = _fallback_report(failure, write_error)
                print(f"RESULT FAIL I/O error: {error}; report: {write_error}"
                      + (f"; fallback: {fallback['path']}" if fallback else ""),
                      file=sys.stderr)
                return 2
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    print(f"P0065 layer.{LAYER} {PROGRAM}: "
          f"{report['counts']['bound_tensors']} bound tensors / "
          f"{report['counts']['run_rows']} run rows / "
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
    sys.exit(main())
