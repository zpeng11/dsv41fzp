#!/usr/bin/env python3
"""P0064 layer.20 ratio-1 Full attention residual-sublayer checkpoint parity.

One new sublayer reference consumes artificial finite BF16 residual rows and
explicit non-default incoming pre bits from the canonical empty runtime state.
The returned ``output.state`` directly enters the next step; the tool never
appends a row or rolls a window.  Ordinary, trace and every executor share that
one composition; each executor threads its own returned state.  The accepted
P0058/P0061 twenty-tensor binding, source-only import, ``wo_a`` conversion and
identity conventions are reused; only ``hc_attn_fn``, ``hc_attn_scale``,
``hc_attn_base`` and ``attn_norm.weight`` are added.

HC parameters may be stored as F32 or BF16 and are decoded exactly to FP32 raw
bits; ``attn_norm.weight`` is BF16 only.  The descriptor wire dtype is the
observed storage dtype.  Success is bit-exact for every field, including a
terminal residual Inf; there is no NaN-class exception.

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


if "tools.ckpt_ratio1_attention_runtime" in sys.modules:
    raise RuntimeError("ratio-1 attention runtime was loaded before this tool")
previous = _load_helper("tools.ckpt_ratio1_attention_runtime",
                        "tools/ckpt_ratio1_attention_runtime.py")
base, inv = previous.base, previous.inv
attention_tool = previous.previous
ref_runtime = previous.ref_runtime
ConsumptionError, EvidenceError = previous.ConsumptionError, previous.EvidenceError

# The new composition oracle must not be preloaded; compile it from the
# repository's source-only closure so its bytes are the fingerprinted bytes.
if "ref.ratio1_attention_sublayer" in sys.modules:
    raise RuntimeError("ratio-1 attention sublayer was loaded before this tool")
_SUBL_RELATIVE = "ref/ratio1_attention_sublayer.py"
_SUBL_PATH = (ROOT / _SUBL_RELATIVE).resolve()
_SUBL_PRE_IMPORT_SHA = hashlib.sha256(_SUBL_PATH.read_bytes()).hexdigest()
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import mhc as ref_mhc  # noqa: E402
    from ref import ratio1_attention_sublayer as ref_sublayer  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)
if Path(ref_sublayer.__file__).resolve() != _SUBL_PATH:
    raise RuntimeError("imported ref.ratio1_attention_sublayer origin differs")
if base._file_sha256(_SUBL_PATH) != _SUBL_PRE_IMPORT_SHA:
    raise RuntimeError("ref/ratio1_attention_sublayer.py changed during import")

PLAN = "P0064"
PROGRAM = "ratio1_attention_sublayer_ckpt_exec"
PROTOCOL = "p0064-ratio1-attention-sublayer-ckpt-v1"
MAGIC = b"P64SEQ01"
LAYER = 20
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 1, previous.MAX_STEPS
MIN_EVIDENCE_STEPS = 5
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
WINDOW, TOPK = previous.WINDOW, previous.TOPK
H = ref_mhc._H
MIX = ref_mhc._MIX

HC_PREFIX = f"layers.{LAYER}.hc_attn"
HC_FN = f"{HC_PREFIX}_fn"
HC_SCALE = f"{HC_PREFIX}_scale"
HC_BASE = f"{HC_PREFIX}_base"
NORM_NAME = f"layers.{LAYER}.attn_norm.weight"
HC_ORDER = (HC_FN, HC_SCALE, HC_BASE, NORM_NAME)
DESCRIPTOR_ORDER = (*previous.TENSOR_ORDER, *HC_ORDER)
TENSOR_ORDER = DESCRIPTOR_ORDER
SHORT = dict(previous.SHORT)
SHORT.update({HC_FN: "hc_fn", HC_SCALE: "hc_scale", HC_BASE: "hc_base",
              NORM_NAME: "attn_norm"})
RUN_KEYS = SHORT
_HC_ACCEPTED = {
    HC_FN: frozenset({"F32", "BF16"}),
    HC_SCALE: frozenset({"F32", "BF16"}),
    HC_BASE: frozenset({"F32", "BF16"}),
    NORM_NAME: frozenset({"BF16"}),
}
_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4}

STATE_FIELDS = previous.STATE_FIELDS
FORMAL_FIELDS = ("residual_bf16", "next_pre_bits", "current_kv_bf16",
                 "selected", "candidate_blocks")
TRACE_FIELDS = ("collapsed_bf16", "normalized_bf16", "attention_hidden_bf16")
STEP_META = previous.STEP_META
STEP_ORDER = (*STEP_META, *STATE_FIELDS, *FORMAL_FIELDS)
FIELD_WIDTH = {
    **{name: previous.FIELD_WIDTH[name] for name in STATE_FIELDS},
    "residual_bf16": 2, "next_pre_bits": 4, "current_kv_bf16": 2,
    "selected": 4, "candidate_blocks": 4,
    "collapsed_bf16": 2, "normalized_bf16": 2, "attention_hidden_bf16": 2,
}
HEADER_FIELDS = previous.HEADER_FIELDS
WIDTH = FIELD_WIDTH

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXECUTOR_PATH = ROOT / "tests/attn/ratio1_attention_sublayer_ckpt_exec.cpp"
_DEFAULT_EXECUTOR_SOURCES = (
    "tests/attn/ratio1_attention_sublayer_ckpt_exec.cpp",
)
_EXTRA_GLOBS = (
    ("tests/attn", ("ratio1_attention_sublayer_ckpt_*.cpp",
                    "ratio1_attention_sublayer_ckpt_*.h")),
)
# The ckpt TU includes only the two attention/KV fixtures directly.  The
# runtime and sublayer production fixtures are inherited evidence files, not
# compile dependencies of this TU; they stay in the identity closure because
# the accepted runtime and the new sublayer share that fixture ancestry.
_REQUIRED_SOURCES = (
    "tests/attn/ratio1_attention_production_fixture.h",
    "tests/attn/ratio1_kv_production_fixture.h",
    "tests/attn/ratio1_attention_runtime_production_fixture.h",
    "tests/attn/ratio1_attention_sublayer_production_fixture.h",
)
_PROCESS_PID = os.getpid()
_RUN_COUNT = 0
_FORMAL_CONSUMED = False
_SANITIZER_KEYS = ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS",
                   "LSAN_OPTIONS", "MSAN_OPTIONS")

_PRE_BITS = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
_INPUT_RECIPE = {
    "residual": "copy=0..3,column=0..D-1; "
                "sign=((column+2*copy+position)%5==0); "
                "exponent=120+((column//32+copy+position)%6); "
                "fraction=(29*column+17*copy+3+11*position)%128",
    "incoming_pre_fp32_bits": list(_PRE_BITS),
    "encoding": "P64SEQ01 + steps + reserved=0, then per step row-major "
                "[H,D] BF16 uint16 and H FP32 uint32, little-endian",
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
_REQUIRED_SOURCE_PATHS = tuple(ROOT / relative for relative in _REQUIRED_SOURCES)
_REQUIRED_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _REQUIRED_SOURCE_PATHS
}

_shape = previous._shape
_counts = previous._counts
_decimal = previous._decimal
_decode_field = previous._decode_field
_ordered_fields = previous._ordered_fields
_compare_int32 = previous._compare_int32
_hex_values = previous._hex_values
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
_evidence_class = base._evidence_class
_check_clean = base._check_clean
verify_conversion = attention_tool.verify_conversion


def _hc_layout(shape):
    dim = _shape(shape)[0]
    return {
        HC_FN: ("float32", (MIX, H * dim), "F32", MIX * H * dim * 4),
        HC_SCALE: ("float32", (3,), "F32", 3 * 4),
        HC_BASE: ("float32", (MIX,), "F32", MIX * 4),
        NORM_NAME: ("bfloat16", (dim,), "BF16", dim * 2),
    }


def expected_layout(shape=MODEL_SHAPE):
    """Return all twenty-four tensors; HC defaults to F32 storage."""
    shape = _shape(shape)
    layout = {
        name: (runtime, tuple(tensor_shape), storage, nbytes)
        for name, (runtime, tensor_shape, storage, nbytes)
        in previous.expected_layout(shape).items()
    }
    layout.update(_hc_layout(shape))
    if tuple(layout) != TENSOR_ORDER or len(layout) != 24:
        raise ConsumptionError(
            "structure", "combined layout must list exactly twenty-four tensors")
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


def _raw_hc_binding_records(root):
    """Independently parse the four new raw index and safetensors bindings."""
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
        for name in HC_ORDER:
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
                    raise ConsumptionError("descriptor", f"short raw header: {path}")
                header_length = int.from_bytes(prefix, "little")
                if header_length > inv.MAX_HEADER_BYTES:
                    raise ConsumptionError("descriptor", f"raw header too large: {path}")
                raw = source.read(header_length)
                if len(raw) != header_length:
                    raise ConsumptionError("descriptor", f"short raw header: {path}")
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
            if (not isinstance(dtype, str) or not isinstance(tensor_shape, list)
                    or not all(isinstance(value, int) and not isinstance(value, bool)
                               and value >= 0 for value in tensor_shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or not all(isinstance(value, int) and not isinstance(value, bool)
                               and value >= 0 for value in offsets)
                    or offsets[1] < offsets[0]):
                raise ConsumptionError(
                    "descriptor", f"malformed raw metadata for {name}")
            records[name] = base.TensorDescriptor(
                name, str(path), 8 + header_length + offsets[0],
                offsets[1] - offsets[0], dtype, tuple(tensor_shape))
        return records
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            inv.CheckError) as exc:
        raise ConsumptionError(
            "descriptor", f"raw metadata parse failed: {exc}") from None


def _selected_snapshot(checkpoint, reference, shape):
    """Select the accepted twenty plus the four new raw layer.20 bindings."""
    shape = _shape(shape)
    root, revision, descriptors = attention_tool._selected_snapshot(
        checkpoint, reference, shape)
    raw = _raw_hc_binding_records(root)
    layout = _hc_layout(shape)
    for name in HC_ORDER:
        parsed = raw[name]
        _, wanted_shape, default_storage, _ = layout[name]
        accepted = _HC_ACCEPTED[name]
        if (parsed.dtype not in accepted or parsed.shape != wanted_shape
                or parsed.length != _tensor_length(wanted_shape, parsed.dtype)):
            raise ConsumptionError(
                "descriptor", f"{name}: raw header dtype/shape/length mismatch "
                              f"({parsed.dtype} {list(parsed.shape)} "
                              f"{parsed.length}); expected {default_storage} "
                              f"or {sorted(accepted)}")
        descriptors[name] = parsed
    if tuple(descriptors) != TENSOR_ORDER or len(descriptors) != 24:
        raise ConsumptionError(
            "descriptor", "combined tensor order differs from the fixed list")
    return root, revision, descriptors


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE,
                  shape=MODEL_SHAPE):
    """Read all twenty-four tensors once and record their real storage dtype."""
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


def _hc_fp32_bits(tensor):
    """Decode actual F32/BF16 HC storage to FP32 raw bits without coercion."""
    if tensor.dtype == "F32":
        return tuple(tensor.codes)
    if tensor.dtype == "BF16":
        return tuple(int(code) << 16 for code in tensor.codes)
    raise ConsumptionError(
        "matrix", f"{tensor.name}: unsupported HC storage {tensor.dtype}")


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


def _fingerprint_codes(values, width):
    return {"length": len(values) * width,
            "sha256": hashlib.sha256(
                b"".join(int(value).to_bytes(width, "little")
                         for value in values)).hexdigest()}


def initial_state(shape=MODEL_SHAPE):
    """Return the canonical empty runtime state; no capacity is represented."""
    _ = _shape(shape)
    return previous.initial_state(shape)


def _residual_row(position, dim):
    return tuple(
        (int((column + 2 * copy + position) % 5 == 0) << 15)
        | ((120 + ((column // 32 + copy + position) % 6)) << 7)
        | ((29 * column + 17 * copy + 3 + 11 * position) % 128)
        for copy in range(H) for column in range(dim)
    )


def input_rows(steps, shape=MODEL_SHAPE):
    """Return one artificial residual/pre mapping per position."""
    dim = _shape(shape)[0]
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ConsumptionError("argument", "steps must be a positive integer")
    pre = tuple(_PRE_BITS)
    if len(pre) != H:
        raise ConsumptionError(
            "input", "incoming pre recipe does not match fixed H")
    rows = []
    for position in range(steps):
        rows.append({
            "residual_bf16": _residual_row(position, dim),
            "incoming_pre_bits": pre,
        })
    return tuple(rows)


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
        "collapsed_bf16": shape[0],
        "normalized_bf16": shape[0],
        "attention_hidden_bf16": shape[0],
    }


def _names(position, trace):
    _ = position
    return (*STATE_FIELDS, *FORMAL_FIELDS,
            *(TRACE_FIELDS if trace else ()))


def _sublayer_step(residual_bf16, incoming_pre_bits, position, state, params, *,
                   shape=MODEL_SHAPE, observe=True):
    """Single seam for the shared new-composition oracle core."""
    return ref_sublayer._evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        shape=_shape(shape), observe=observe)


_runtime_step = _sublayer_step


def oracle_steps(rows, binding, steps, converted, shape=MODEL_SHAPE,
                 progress=None):
    """One new composition step per position; state comes only from its output."""
    shape = _shape(shape)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(rows) != steps:
        raise ConsumptionError("input", "row count differs from steps")
    dim = shape[0]
    for position, row in enumerate(rows):
        residual = row["residual_bf16"]
        pre = row["incoming_pre_bits"]
        if len(residual) != H * dim:
            raise ConsumptionError("input", "residual length does not equal H*D")
        if len(pre) != H:
            raise ConsumptionError("input", "incoming pre length does not equal H")
        base._widen_bf16(residual, f"input[{position}].residual")
        for index, value in enumerate(pre):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value <= 0xFFFFFFFF):
                raise ConsumptionError(
                    "input", f"input[{position}].incoming_pre[{index}] is not "
                             f"a raw uint32")
    hc, norm = _hc_params(binding, shape)
    params = ref_sublayer.Ratio1AttentionSublayerParams(
        hc, norm,
        ref_runtime.Ratio1AttentionRuntimeParams(
            previous._kv_params(binding),
            previous._attention_params(binding, converted, shape)))
    state = initial_state(shape)
    records = []
    for position, row in enumerate(rows):
        started = time.monotonic()
        try:
            trace = _sublayer_step(
                tuple(row["residual_bf16"]), tuple(row["incoming_pre_bits"]),
                position, state, params, shape=shape, observe=True)
            output = trace.output
            state = output.state
            if state.next_position != position + 1:
                raise ValueError("state progress differs from the step")
            size = previous._counts(shape, position)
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
    if len(header) != 14 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (("layer", LAYER), ("d", dim), ("r", rank),
                         ("a", heads), ("l", head_dim), ("g", groups),
                         ("o", o_rank), ("h", index_heads), ("i", index_dim),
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
        size = previous._counts(shape, position)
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
    """Bit-exact comparison for every field, including a terminal Inf residual."""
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


def _replace_head(text):
    head, rest = text.split("\n", 1)
    if head.count(previous.PROTOCOL) != 1:
        raise ConsumptionError("protocol", "binding descriptor head changed")
    return head.replace(previous.PROTOCOL, PROTOCOL) + "\n" + rest


def conversion_descriptor(binding, output, shape=MODEL_SHAPE):
    return _replace_head(previous.conversion_descriptor(binding, output, shape))


def descriptor_text(binding, steps, trace, converted, shape, sequence):
    """Twenty accepted rows followed by the four new raw layer.20 rows."""
    text = _replace_head(previous.descriptor_text(
        binding, steps, trace, converted, shape, sequence))
    lines = text.rstrip("\n").split("\n")
    for name in HC_ORDER:
        tensor = binding.tensors[name]
        lines.append(attention_tool._row_line(
            RUN_KEYS[name], attention_tool.DTYPE_TOKEN[tensor.dtype],
            tensor.shape, tensor.path, tensor.offset, tensor.length))
    return "\n".join(lines) + "\n"


def sequence_payload(rows, shape=MODEL_SHAPE):
    """P64SEQ01 + steps + zero + per-step H*D uint16 then H uint32."""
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


def _convert(executable, binding, workdir, environment, shape, progress=None):
    output = Path(workdir) / attention_tool.CONVERTED_WO_A
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / "convert-woa.descriptor"
    text = conversion_descriptor(binding, output, shape)
    descriptor = previous.write_descriptor(descriptor_path, text)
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
        return attention_tool._load_converted(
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
    for name in TENSOR_ORDER:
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
        items[RUN_KEYS[name]] = item
    return items


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = base._read_interval(
            binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")


def _verify_binding_codes(binding, descriptors, digests):
    """Re-read every interval and prove the bound twenty-four are the consumed ones."""
    if set(binding.tensors) != set(TENSOR_ORDER) or len(binding.tensors) != 24:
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
        if tuple(attention_tool._payload_codes(descriptor, data, name)) != tuple(
                tensor.codes):
            raise ConsumptionError(
                "identity", f"binding codes differ from payload bytes: {name}")


def _verify_material(binding, descriptors, digests, converted):
    """Reject callable, HC/raw payload and converted drift before consumption."""
    _callable_identity()
    _verify_binding_codes(binding, descriptors, digests)
    attention_tool._verify_converted_codes(converted, binding)


def _source_records(executor_sources=None):
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    paths = [Path(path).absolute()
             for path in (_EXTRA_SOURCES if executor_sources is None
                          else executor_sources)]
    extras = [
        (previous._SELF_PATH, previous._SELF_SHA256,
         "tools/ckpt_ratio1_attention_runtime.py"),
        (attention_tool._SELF_PATH, attention_tool._SELF_SHA256,
         "tools/ckpt_ratio1_attention.py"),
        (_SELF_PATH, _SELF_SHA256,
         "tools/ckpt_ratio1_attention_sublayer.py"),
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


_MODULE_OBJECTS = dict(previous._MODULE_OBJECTS)
_MODULE_OBJECTS[ref_sublayer.__name__] = (
    ref_sublayer, ref_sublayer.__loader__, ref_sublayer.__spec__)
_MODULE_OBJECTS[previous.__name__] = (
    previous, previous.__loader__, previous.__spec__)
_MODULE_OBJECTS[attention_tool.__name__] = (
    attention_tool, attention_tool.__loader__, attention_tool.__spec__)


def _modules():
    for name, (module, loader, spec, path, digest) in _HELPERS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec or spec.loader is not loader
                or Path(spec.origin) != path or Path(module.__file__) != path
                or _file_sha256(path) != digest):
            raise ConsumptionError(
                "identity", f"helper module identity changed: {name}")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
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
    item = current.get(ref_sublayer.__name__)
    if item is None or item.get("source_sha256") != _SUBL_PRE_IMPORT_SHA:
        raise ConsumptionError(
            "identity", "new composition oracle module identity changed")
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_attention_sublayer.py",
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
    ("_sublayer_step", None, "_sublayer_step"),
    ("_runtime_step", None, "_runtime_step"),
    ("oracle_steps", None, "oracle_steps"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("run", None, "run"),
    ("load_bindings", None, "load_bindings"),
    ("_selected_snapshot", None, "_selected_snapshot"),
    ("_hc_params", None, "_hc_params"),
    ("descriptor_text", None, "descriptor_text"),
    ("conversion_descriptor", None, "conversion_descriptor"),
    ("_convert", None, "_convert"),
    ("_source_records", None, "_source_records"),
    ("_modules", None, "_modules"),
    ("_self_source_check", None, "_self_source_check"),
    ("_verify_binding_codes", None, "_verify_binding_codes"),
    ("_verify_material", None, "_verify_material"),
    ("_launch", None, "_launch"),
    ("_save_process", None, "_save_process"),
    ("ref.ratio1_attention_sublayer._evaluate", ref_sublayer, "_evaluate"),
    ("ref.ratio1_attention_sublayer.ratio1_attention_sublayer_step",
     ref_sublayer, "ratio1_attention_sublayer_step"),
    ("ref.ratio1_attention_sublayer.trace_ratio1_attention_sublayer_step",
     ref_sublayer, "trace_ratio1_attention_sublayer_step"),
    ("ref.ratio1_attention_sublayer.hc_mixes", ref_sublayer, "hc_mixes"),
    ("ref.ratio1_attention_sublayer.hc_pre", ref_sublayer, "hc_pre"),
    ("ref.ratio1_attention_sublayer.hc_post", ref_sublayer, "hc_post"),
    ("ref.ratio1_attention_sublayer.rms_norm", ref_sublayer, "rms_norm"),
    ("ref.mhc.hc_mixes", ref_mhc, "hc_mixes"),
    ("ref.mhc.hc_pre", ref_mhc, "hc_pre"),
    ("ref.mhc.hc_post", ref_mhc, "hc_post"),
    ("ref.mhc.rms_norm", ref_mhc, "rms_norm"),
    ("verify_conversion", None, "verify_conversion"),
    ("tools.ckpt_ratio1_attention_runtime._execute_cli", previous,
     "_execute_cli"),
    ("tools.ckpt_ratio1_attention_runtime._exclusive_write", previous,
     "_exclusive_write"),
    ("ref.ratio1_attention._selected_snapshot", attention_tool,
     "_selected_snapshot"),
    ("ref.ratio1_attention._payload_codes", attention_tool, "_payload_codes"),
    ("ref.ratio1_attention._verify_converted_codes", attention_tool,
     "_verify_converted_codes"),
    ("ref.ratio1_attention._parse_conversion", attention_tool,
     "_parse_conversion"),
    ("ref.ratio1_attention._row_line", attention_tool, "_row_line"),
    ("tools.ckpt_compressor._checkpoint_metadata", base,
     "_checkpoint_metadata"),
    ("tools.ckpt_compressor._git_identity", base, "_git_identity"),
    ("tools.ckpt_compressor._check_clean", base, "_check_clean"),
    ("tools.ckpt_compressor._evidence_class", base, "_evidence_class"),
    ("tools.ckpt_compressor._failure_report", base, "_failure_report"),
    ("tools.ckpt_compressor._validate_report_target", base,
     "_validate_report_target"),
    ("tools.ckpt_compressor._read_interval", base, "_read_interval"),
    ("tools.ckpt_compressor._widen_bf16", base, "_widen_bf16"),
    ("tools.ckpt_compressor._compare_values", base, "_compare_values"),
    ("tools.ckpt_compressor._file_sha256", base, "_file_sha256"),
    ("tools.ckpt_compressor._file_identity", base, "_file_identity"),
    ("tools.ckpt_compressor._stat_identity", base, "_stat_identity"),
)


def _callable_identity():
    try:
        previous._self_source_check()
        attention_tool._self_source_check()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    report = previous._callable_identity()
    for label, item in attention_tool._callable_identity().items():
        report[f"attention:{label}"] = item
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


def _child_environment(path, is_asan, env_by_path, preload):
    environment = {
        key: value for key, value in env_by_path.get(str(path), {}).items()
        if key not in _SANITIZER_KEYS
    }
    if is_asan[str(path)]:
        environment["ASAN_OPTIONS"] = (
            "detect_leaks=1:halt_on_error=1:exitcode=86")
        environment["UBSAN_OPTIONS"] = (
            "halt_on_error=1:print_stacktrace=1")
        if preload is not None:
            environment["LD_PRELOAD"] = str(preload)
    return environment or None


def _launch(executable, arguments, context, *, environment=None, identity=None):
    """Launch one child with parent sanitizer variables removed from its base env."""
    saved = {key: os.environ.pop(key) for key in _SANITIZER_KEYS
             if key in os.environ}
    try:
        return _execute_timed(executable, arguments, context,
                              environment=environment, identity=identity)
    finally:
        os.environ.update(saved)


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, test_shape=False, artifacts=None,
        asan_exes=(), asan_preload=None, executor_env=None,
        executor_sources=None, progress=None):
    """Run the fixed layer.20 residual-sublayer continuation."""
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
                                      "runtime core; the new composition "
                                      "still evaluates the ordinary runtime "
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
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables))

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
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        if tuple(binding.shape) != tuple(shape):
            raise ConsumptionError(
                "identity", "binding shape differs from the selected snapshot")
        if (set(binding.tensors) != set(TENSOR_ORDER)
                or len(binding.tensors) != 24):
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
        report["hc"] = {
            "storage": {name: binding.tensors[name].dtype for name in HC_ORDER},
            "fn_fp32": _fingerprint_codes(
                _hc_fp32_bits(binding.tensors[HC_FN]), 4),
            "scale_fp32": _fingerprint_codes(
                _hc_fp32_bits(binding.tensors[HC_SCALE]), 4),
            "base_fp32": _fingerprint_codes(
                _hc_fp32_bits(binding.tensors[HC_BASE]), 4),
            "norm_bf16": _fingerprint_codes(
                tuple(binding.tensors[NORM_NAME].codes), 2),
        }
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

        workdir = Path(tempfile.mkdtemp(prefix="p0064-ratio1-attention-sublayer-"))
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
            artifact_files.append(previous._exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", bytes=sequence["bytes"])

        current_stage = "conversion_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        previous._verify_artifacts(sequence)
        _verify_binding_codes(binding, descriptors, digests)
        current_stage = "conversion"
        converted = _convert(
            executables[0], binding, workdir,
            _child_environment(executables[0], is_asan, env_by_path, preload),
            shape, note)
        converted_stat = _stat_identity(converted.path)
        report["counts"]["converted_payloads"] = 1
        report["conversion"] = {
            "executor": str(executables[0]),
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
        previous._verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_binding_codes(binding, descriptors, digests)
        attention_tool._verify_converted_codes(converted, binding)
        note("conversion_done", bytes=converted.size)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        previous._verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_material(binding, descriptors, digests, converted)
        current_stage = "oracle"
        expected = oracle_steps(rows, binding, steps, converted, shape, note)
        report["oracle"] = {
            "source": "ref/ratio1_attention_sublayer.py::_evaluate(observe=True)",
            "steps": steps, "runtime_calls": steps, "runtime_profile": 0,
            "runtime_profile_note": "no profiling or alternate runtime core; "
                                    "each step evaluates the ordinary runtime "
                                    "inside the new composition",
            "state_threading": "previous returned output.state is the next "
                               "call input; no external history append or "
                               "window roll",
            "reuse": "one fresh composition step per position shared by "
                     "ordinary/trace and every executor",
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        previous._verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_binding_codes(binding, descriptors, digests)
        attention_tool._verify_converted_codes(converted, binding)
        note("oracle_done", steps=steps)

        total = 0
        descriptors_text = {}
        descriptor_texts = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, converted, shape,
                                   sequence)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptors_text[trace] = previous.write_descriptor(target, text)
            descriptor_texts[trace] = text
            if artifact_directory is not None:
                artifact_files.append(previous._exclusive_write(
                    artifact_directory, f"run-trace{trace}.descriptor",
                    text.encode("utf-8")))
        previous._verify_artifacts(sequence, descriptors_text)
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
                previous._verify_artifacts(sequence, descriptors_text)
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
                    process["stdout"], binding, steps, trace, test_shape, shape)
                comparisons, fields = compare_run(parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                previous._verify_artifacts(sequence, descriptors_text)
                _converted_guard(converted, converted_stat)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        previous._verify_artifacts(sequence, descriptors_text)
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
    print(f"P0064 phase={phase}" + (f" {fields}" if fields else ""),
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
    try:
        target = base._validate_report_target(args.checkpoint, args.report_path)
        report = run(args.checkpoint, args.reference, args.exe,
                     steps=args.steps, stage=args.stage,
                     artifacts=args.artifacts, asan_exes=args.asan_exe,
                     asan_preload=args.asan_preload,
                     executor_sources=args.executor_source or None,
                     progress=_progress)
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
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0064 layer.{LAYER} {PROGRAM}: {len(TENSOR_ORDER)} bound tensors / "
          f"{len(TENSOR_ORDER)} run rows / "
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
