#!/usr/bin/env python3
"""P0043 fixed layers.0 SWA-sublayer checkpoint parity.

The public CLI binds the thirteen raw `layers.0.attn` tensors reused by the
P0042 SWA tool plus the four new sublayer materials
`layers.0.hc_attn_fn`, `layers.0.hc_attn_base`, `layers.0.hc_attn_scale` and
`layers.0.attn_norm.weight`.  The first executor converts raw FP8 `wo_a`
through the production `dequantize_fp8_weights` API into a temporary BF16 file;
Python checks every converted word against `ref/dequant.py` in 32-row bands
before the same file is reused by ordinary/trace runs of every executor.  Raw
checkpoint files are never written.

The new `ref/swa_sublayer.py` chain is the only oracle: an artificial finite
residual, explicit non-default incoming pre, position and history enter the
actual mHC -> RMSNorm -> SWA -> mHC composition once.  The result is shared by
both formal outputs and every `--exe`.  An optional strict cache lets an
internal worktree run reuse that result.  Public snapshot evidence requires a
committed clean checkout.  `stage="worktree"` is an internal, explicitly
non-formal mode used before human approval; it can never report
`formal_clean`.  Exit: 0 pass, 1 validation/parity failure, 2 argument, I/O,
dirty-checkout, or cache failure; never skip.
"""

import argparse
import base64
import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Every numerical helper this tool composes must enter through this fresh
# process; a preloaded module could otherwise supply code that is not the code
# fingerprinted below.  The accepted loaders are checked as well: importing base
# first must happen here, in order, not before this entry point.
_REQUIRED_NEW_MODULES = frozenset({"ref.swa_sublayer"})
_REQUIRED_FRESH_MODULES = frozenset({
    "ref.swa_attention", "ref.attention_projection",
    "ref.attention_output_projection", "ref.rope", "ref.sparse_attention",
    "ref.act_quant", "ref.dequant", "ref.bf16_grouped_linear", "ref.fp8_linear",
    "ref.compute", "ref.fp8_compute", "ref.formats", "ref.mhc",
    "ref.shared_expert", "ref.expert", "ref.router",
    "ref._rope_math", "ref._sparse_attention_math",
}) | _REQUIRED_NEW_MODULES
_REQUIRED_LOADERS = frozenset({
    "tools.ckpt_swa_attention", "tools.ckpt_attention_output_projection",
    "tools.ckpt_attention_projection", "tools.ckpt_sparse_attention",
})
_PRELOADED_MODULES = frozenset(sys.modules)
_PRELOADED_REQUIRED = sorted(
    (_REQUIRED_FRESH_MODULES | _REQUIRED_LOADERS) & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required SWA-sublayer modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))

# Accepted loaders are imported, not copied.  ckpt_swa_attention already owns
# the fresh-process gate and the thirteen-tensor attention binding/conversion.
from tools import ckpt_swa_attention as base  # noqa: E402

# Capture the imported source bytes before and after import so a write during
# the import window cannot silently supply different code.
_SUBL_RELATIVE = "ref/swa_sublayer.py"
_SUBL_PATH = (ROOT / _SUBL_RELATIVE).resolve()
_SUBL_PRE_IMPORT_SHA = hashlib.sha256(_SUBL_PATH.read_bytes()).hexdigest()
import ref.swa_sublayer as ref_sublayer  # noqa: E402
if Path(ref_sublayer.__file__).resolve() != _SUBL_PATH:
    raise RuntimeError("imported ref.swa_sublayer origin differs from the closure")
if base.bounded._file_sha256(_SUBL_PATH) != _SUBL_PRE_IMPORT_SHA:
    raise RuntimeError("ref/swa_sublayer.py changed during its import window")

ConsumptionError = base.ConsumptionError
EvidenceError = base.EvidenceError
inv = base.inv
PREFIX = base.PREFIX
ATTENTION_TENSOR_ORDER = base.TENSOR_ORDER
HC_PREFIX = f"layers.0.hc_attn"
NORM_NAME = f"layers.0.attn_norm.weight"
HC_ORDER = (f"{HC_PREFIX}_fn", f"{HC_PREFIX}_base", f"{HC_PREFIX}_scale", NORM_NAME)
TENSOR_ORDER = ATTENTION_TENSOR_ORDER + HC_ORDER
MODEL_SHAPE = base.MODEL_SHAPE
TEST_SHAPE = base.TEST_SHAPE
DEFAULT_POSITION = base.DEFAULT_POSITION
EXECUTOR_TIMEOUT = base.EXECUTOR_TIMEOUT
H = base.ref_mhc._H
WINDOW = base.attn_window()
MIX = (2 + H) * H

RESPONSE_WIDTHS = {
    "ordinary_output_bf16": 4,
    "ordinary_next_pre": 8,
    "ordinary_current_kv_bf16": 4,
    "trace_output_bf16": 4,
    "trace_next_pre": 8,
    "trace_current_kv_bf16": 4,
    "trace_post_bits": 8,
    "trace_comb_bits": 8,
    "trace_collapsed_bf16": 4,
    "trace_normalized_bf16": 4,
    "trace_swa_hidden_bf16": 4,
}
EXPECTATION_FIELDS = (
    "output_bf16", "next_pre_bits", "current_kv_bf16",
    "post_bits", "comb_bits", "collapsed_bf16", "normalized_bf16",
    "swa_hidden_bf16",
)
_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4}
_HC_STORAGE = frozenset({"F32", "BF16"})
_DTYPE_TOKEN = base._DTYPE_TOKEN
_INPUT_RECIPE = {
    "residual": "copy=0..H-1,column=0..D-1; sign=((column+2*copy)%5==0); "
                "exponent=120+((column//32+copy)%6); "
                "fraction=(29*column+17*copy+3)%128",
    "incoming_pre_fp32_bits": [0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000],
    "history": base._HISTORY_RECIPE,
    "encoding": "row-major [H,D] BF16 uint16, H raw FP32 uint32 and [row,L] "
                "BF16 history; little-endian fingerprints",
}
_SOURCE_EXPLICIT = (
    "include/df/attn/swa_sublayer.h",
    "src/attn/swa_sublayer.cpp",
    "src/attn/swa_sublayer_detail.h",
    "tools/ckpt_swa_sublayer.py",
    "tests/attn/swa_sublayer_ckpt_exec.cpp",
    "tests/attn/swa_sublayer_ckpt_support.h",
    "tests/tools/test_ckpt_swa_sublayer.py",
)


@dataclass(frozen=True)
class Case:
    position: int
    residual_bf16: tuple
    incoming_pre_bits: tuple
    history_bf16: tuple
    history_rows: int
    rows: int
    slots: int


@dataclass(frozen=True)
class HcPayload:
    fn: tuple
    base: tuple
    scale: tuple
    norm: tuple
    reads: tuple
    storage: dict


def _source_paths():
    paths = set(base._source_paths())
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        paths.add(path)
    return tuple(sorted(paths, key=str))


def _source_records():
    return [{"relative": path.relative_to(ROOT).as_posix(),
             **base._file_identity(path)} for path in _source_paths()]


def _module_path(module):
    path = getattr(module, "__file__", None)
    return None if path is None else Path(path).resolve()


def _module_identities():
    """Merge the accepted attention closure with the new sublayer module."""
    identities = {name: dict(item) for name, item in base.IMPORT_MODULE_IDENTITIES.items()}
    path = _module_path(ref_sublayer)
    if path is None:
        raise RuntimeError("required sublayer oracle module has no source file")
    if path != _SUBL_PATH:
        raise RuntimeError("required sublayer oracle module origin changed after import")
    identities[ref_sublayer.__name__] = {
        "origin": str(path),
        "source_sha256": _SUBL_PRE_IMPORT_SHA,
        "preloaded_before_import": ref_sublayer.__name__ in _PRELOADED_MODULES,
    }
    missing = (base._REQUIRED_MODULES | _REQUIRED_NEW_MODULES) - set(identities)
    if missing:
        raise RuntimeError(f"required oracle modules were not imported: {sorted(missing)}")
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()


def _shape(shape):
    return base._shape(shape)


def _hc_layout(shape):
    d = _shape(shape)[0]
    return {
        f"{HC_PREFIX}_fn": ("float32", ((2 + H) * H, H * d), _HC_STORAGE),
        f"{HC_PREFIX}_base": ("float32", ((2 + H) * H,), _HC_STORAGE),
        f"{HC_PREFIX}_scale": ("float32", (3,), _HC_STORAGE),
        NORM_NAME: ("bfloat16", (d,), frozenset({"BF16"})),
    }


def expected_layout(shape=MODEL_SHAPE):
    """Return all seventeen tensors with runtime, shape and accepted storage."""
    layout = {name: (runtime, tuple(tensor_shape), frozenset({storage}))
              for name, (runtime, tensor_shape, storage)
              in base.expected_layout(shape).items()}
    layout.update(_hc_layout(shape))
    if tuple(layout) != TENSOR_ORDER or len(layout) != 17:
        raise ConsumptionError(
            "structure", "combined layout must list exactly seventeen tensors")
    return layout


def _element_bytes(storage):
    try:
        return _BYTES[storage]
    except KeyError as exc:
        raise ConsumptionError("structure", f"unsupported storage {storage!r}") from exc


def _tensor_length(shape, storage):
    length = _element_bytes(storage)
    for extent in shape:
        length *= extent
    return length


def _hc_descriptors(snapshot, shape):
    descriptors = []
    for name, (runtime, wanted_shape, accepted) in _hc_layout(shape).items():
        expected = snapshot.expected.get(name)
        actual = snapshot.tensors.get(name)
        if expected is None or actual is None:
            raise ConsumptionError("matrix", f"{name}: missing expectation or observed tensor")
        if (expected.name != name or expected.runtime != runtime
                or tuple(expected.shape) != wanted_shape
                or not accepted.issubset(set(expected.storage))):
            raise ConsumptionError("structure", f"{name}: independent expectation mismatch")
        base.bounded._checked(inv.compare({name: expected}, {name: actual})[0])
        shard, entry = actual
        if (entry.name != name or entry.dtype not in accepted
                or tuple(entry.shape) != wanted_shape):
            raise ConsumptionError(
                "matrix", f"{name}: observed dtype/shape {entry.dtype} "
                          f"{list(entry.shape)} is not accepted")
        length = entry.end - entry.begin
        wanted_length = _tensor_length(wanted_shape, entry.dtype)
        if length != wanted_length:
            raise ConsumptionError(
                "row_layout", f"{name}: byte length {length} != {wanted_length}")
        descriptors.append(base.TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            length, entry.dtype, tuple(entry.shape)))
    if tuple(item.name for item in descriptors) != HC_ORDER:
        raise ConsumptionError("descriptor", "mHC/norm tensor order mismatch")
    return tuple(descriptors)


def tensor_descriptors(snapshot, shape=MODEL_SHAPE):
    """Validate the thirteen attention plus four sublayer bindings."""
    attention = base.tensor_descriptors(snapshot, shape)
    descriptors = tuple(attention) + _hc_descriptors(snapshot, shape)
    if (tuple(item.name for item in descriptors) != TENSOR_ORDER
            or len(descriptors) != 17):
        raise ConsumptionError("descriptor", "combined tensor order mismatch")
    return descriptors


def _raw_hc_binding_records(root):
    """Independent parse of the four new raw index/header bindings."""
    root = Path(root).absolute()
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("descriptor", "raw index weight_map is not an object")
        records = {}
        for name in HC_ORDER:
            shard_name = weight_map.get(name)
            if not isinstance(shard_name, str):
                raise ConsumptionError("descriptor", f"raw index missing {name}")
            if (not shard_name or Path(shard_name).name != shard_name
                    or shard_name in (".", "..")):
                raise ConsumptionError("descriptor", f"unsafe raw shard name for {name}")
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
            if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
                raise ConsumptionError("descriptor", f"invalid raw header entry for {name}")
            dtype, tensor_shape, offsets = (
                entry["dtype"], entry["shape"], entry["data_offsets"])
            if (not isinstance(dtype, str) or not isinstance(tensor_shape, list)
                    or not all(isinstance(value, int) and not isinstance(value, bool)
                               and value >= 0 for value in tensor_shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or not all(isinstance(value, int) and not isinstance(value, bool)
                               and value >= 0 for value in offsets)
                    or offsets[1] < offsets[0]):
                raise ConsumptionError("descriptor", f"malformed raw metadata for {name}")
            records[name] = base.TensorDescriptor(
                name, str(path), 8 + header_length + offsets[0],
                offsets[1] - offsets[0], dtype, tuple(tensor_shape))
        return records
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            inv.CheckError) as exc:
        raise ConsumptionError("descriptor", f"raw metadata parse failed: {exc}") from None


def verify_descriptors(snapshot, descriptors, shape=MODEL_SHAPE):
    """Check attention bindings with the accepted loader and the new four independently."""
    if (tuple(item.name for item in descriptors) != TENSOR_ORDER
            or len(descriptors) != 17):
        raise ConsumptionError("descriptor", "descriptor order or names differ")
    by_name = {item.name: item for item in descriptors}
    attention_records = base.verify_descriptors(
        snapshot, [by_name[name] for name in ATTENTION_TENSOR_ORDER], shape)
    raw = _raw_hc_binding_records(snapshot.root)
    layout = _hc_layout(shape)
    records = []
    for name in HC_ORDER:
        descriptor = by_name[name]
        parsed = raw[name]
        _, wanted_shape, accepted = layout[name]
        if (parsed.dtype not in accepted or parsed.shape != wanted_shape
                or parsed.length != _tensor_length(wanted_shape, parsed.dtype)):
            raise ConsumptionError(
                "descriptor", f"{name}: raw header dtype/shape/length mismatch")
        if descriptor != parsed:
            raise ConsumptionError(
                "descriptor", f"{name}: bound path/offset/length/metadata differs from "
                              "the raw index/header binding")
        records.append({"tensor": name, "path": parsed.path,
                        "offset": parsed.offset, "length": parsed.length,
                        "dtype": parsed.dtype, "shape": list(parsed.shape),
                        "source": "independent raw index and safetensors header parse",
                        "pass": True})
    return tuple(attention_records) + tuple(records)


def _decode_fp32_parameter(data, dtype, name):
    """Decode actual F32/BF16 storage to FP32 raw bits without silent coercion."""
    if dtype == "F32":
        if len(data) % 4:
            raise ConsumptionError("row_layout", f"{name}: F32 payload is not element aligned")
        return tuple(int.from_bytes(data[offset:offset + 4], "little")
                     for offset in range(0, len(data), 4))
    if dtype == "BF16":
        if len(data) % 2:
            raise ConsumptionError("row_layout", f"{name}: BF16 payload is not element aligned")
        return tuple(int.from_bytes(data[offset:offset + 2], "little") << 16
                     for offset in range(0, len(data), 2))
    raise ConsumptionError("matrix", f"{name}: unsupported storage dtype {dtype}")


def _read_exact(descriptor, context):
    data = b"".join(base._pread_chunks(descriptor))
    if len(data) != descriptor.length:
        raise ConsumptionError("short_read", f"{context}: {len(data)} != {descriptor.length}")
    return data


def _read_descriptor(snapshot, name, runtime, shape):
    expected = snapshot.expected.get(name)
    actual = snapshot.tensors.get(name)
    if expected is None or actual is None:
        raise ConsumptionError("matrix", f"{name}: no independent expectation or observed entry")
    if expected.name != name or expected.runtime != runtime or tuple(expected.shape) != tuple(shape):
        raise ConsumptionError("matrix", f"{name}: unsupported independent expectation")
    base.bounded._checked(inv.compare({name: expected}, {name: actual})[0])
    return actual


def _element_count(shape):
    count = 1
    for extent in shape:
        count *= extent
    return count


def read_hc(snapshot, d):
    """Read layer-0 mHC and attn_norm with actual storage-dtype widening."""
    shapes = {
        f"{HC_PREFIX}_fn": ((2 + H) * H, H * d),
        f"{HC_PREFIX}_base": ((2 + H) * H,),
        f"{HC_PREFIX}_scale": (3,),
    }
    values, reads, storage = {}, [], {}
    for name, shape in shapes.items():
        shard, entry = _read_descriptor(snapshot, name, "float32", shape)
        descriptor = base.TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            entry.end - entry.begin, entry.dtype, tuple(entry.shape))
        data = _read_exact(descriptor, name)
        decoded = _decode_fp32_parameter(data, entry.dtype, name)
        if len(decoded) != _element_count(shape):
            raise ConsumptionError("row_layout", f"{name}: decoded element count mismatch")
        read = {**base.descriptor_identity(descriptor), "dtype": entry.dtype,
                "decoded_fp32_sha256": hashlib.sha256(
                    base.front._codes_bytes(decoded, 4)).hexdigest()}
        values[name] = decoded
        reads.append(read)
        storage[name] = entry.dtype
    shard, entry = _read_descriptor(snapshot, NORM_NAME, "bfloat16", (d,))
    descriptor = base.TensorDescriptor(
        NORM_NAME, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
        entry.end - entry.begin, entry.dtype, tuple(entry.shape))
    data = _read_exact(descriptor, NORM_NAME)
    if entry.dtype != "BF16" or len(data) != d * 2:
        raise ConsumptionError("row_layout", f"{NORM_NAME}: payload mismatch")
    norm = tuple(int.from_bytes(data[offset:offset + 2], "little")
                 for offset in range(0, len(data), 2))
    reads.append({**base.descriptor_identity(descriptor), "dtype": entry.dtype})
    storage[NORM_NAME] = entry.dtype
    return HcPayload(values[f"{HC_PREFIX}_fn"], values[f"{HC_PREFIX}_base"],
                     values[f"{HC_PREFIX}_scale"], norm, tuple(reads), storage)


def input_case(shape=MODEL_SHAPE, position=DEFAULT_POSITION):
    """One artificial finite residual/pre plus chronological finite history."""
    d = _shape(shape)[0]
    if not 0 <= position < 1_048_576:
        raise ConsumptionError("input", "position is outside the model context")
    history_rows = min(position, WINDOW - 1)
    residual = tuple((int((column + 2 * copy) % 5 == 0) << 15)
                     | ((120 + ((column // 32 + copy) % 6)) << 7)
                     | ((29 * column + 17 * copy + 3) % 128)
                     for copy in range(H) for column in range(d))
    incoming = tuple(_INPUT_RECIPE["incoming_pre_fp32_bits"])
    if len(incoming) != H:
        raise ConsumptionError("input", "incoming pre recipe does not match fixed H")
    history = tuple((int((row + channel) % 5 == 0) << 15)
                    | ((118 + (3 * row + channel // 32) % 7) << 7)
                    | ((31 * channel + 19 * row + 5) % 128)
                    for row in range(history_rows) for channel in range(shape[3]))
    case = Case(position, residual, incoming, history, history_rows,
                history_rows + 1, 1 if position == 0 else WINDOW)
    if len(residual) != H * d or len(history) != history_rows * shape[3]:
        raise ConsumptionError("input", "artificial material length mismatch")
    return case


def _build_payloads(snapshot, shape):
    return base._build_payloads(snapshot, shape)


def _matrix(payload):
    return base._matrix(payload)


@contextlib.contextmanager
def _sublayer_bounded():
    """Extend the accepted bounded adapter to the new sublayer module names."""
    patched = []
    original_snapshot = ref_sublayer._snapshot
    original_encoded = ref_sublayer._encoded
    original_matrix_snapshot = ref_sublayer._matrix_snapshot
    original_validated = ref_sublayer._validated_snapshot

    def large(values):
        return isinstance(values, (bytes, bytearray, memoryview, base.back.MappedU16))

    def snapshot(values, name, expected, prechecked):
        if large(values):
            if len(values) != expected or len(values) != prechecked:
                raise ValueError(f"{name} length changed while taking its snapshot")
            return values
        return original_snapshot(values, name, expected, prechecked)

    def encoded(values, width):
        if isinstance(values, (bytes, bytearray, memoryview)):
            return values
        return original_encoded(values, width)

    def matrix_snapshot(n, k, codes, scales):
        if large(codes) and large(scales):
            if len(codes) != n * k or len(scales) != (n // 32) * (k // 32):
                raise ValueError("matrix snapshot length does not match its dimensions")
            if any((int(code) & 0x7F) == 0x7F for code in codes):
                raise ValueError("NaN weight codes are not accepted")
            if any(int(code) == 0xFF for code in scales):
                raise ValueError("NaN weight scale codes are not accepted")
            return base.ref_fp8.FP8Matrix(n, k, codes, scales)
        return original_matrix_snapshot(n, k, codes, scales)

    def validated_snapshot(values, name):
        if large(values):
            if any((int(value) & 0x7F80) == 0x7F80 for value in values):
                raise ValueError(f"{name} contains nonfinite BF16 values")
            return values
        return original_validated(values, name)

    targets = (
        ("_snapshot", snapshot), ("_encoded", encoded),
        ("_matrix_snapshot", matrix_snapshot),
        ("_validated_snapshot", validated_snapshot),
    )
    try:
        for name, replacement in targets:
            original = getattr(ref_sublayer, name)
            setattr(ref_sublayer, name, replacement)
            patched.append((name, original))
        yield
    finally:
        for name, original in reversed(patched):
            setattr(ref_sublayer, name, original)


_ORACLE_INVOCATIONS = 0


def _oracle(payloads, hc, sink_bits, wo_a, codes, scales, case, shape):
    """Evaluate the new sublayer reference once with bounded payload views."""
    global _ORACLE_INVOCATIONS
    _ORACLE_INVOCATIONS += 1
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    q_count = heads * head_dim
    middle = groups * o_rank
    matrices = {short: _matrix(payloads.matrices[short]) for short in base.front.MATRIX_ORDER}
    grouped = base.ref_grouped.Bf16GroupedMatrix(groups, o_rank, q_count // groups, wo_a)
    fp8 = base.ref_fp8.FP8Matrix(d, middle, codes, scales)
    hc_params = base.ref_mhc.HcParams(d, hc.fn, hc.scale, hc.base)
    try:
        with base._bounded_reference(), _sublayer_bounded():
            trace = ref_sublayer._evaluate(
                case.residual_bf16, case.incoming_pre_bits, case.position,
                case.history_bf16, hc_params, hc.norm,
                matrices["wq_a"], tuple(payloads.q_norm), matrices["wq_b"],
                matrices["wkv"], tuple(payloads.kv_norm), grouped, fp8,
                tuple(sink_bits), observe=True, shape=shape)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    output = trace.output
    return {
        "output_bf16": tuple(output.output_bf16),
        "next_pre_bits": tuple(output.next_pre_bits),
        "current_kv_bf16": tuple(output.current_kv_bf16),
        "post_bits": tuple(trace.post_bits),
        "comb_bits": tuple(trace.comb_bits),
        "collapsed_bf16": tuple(trace.collapsed_bf16),
        "normalized_bf16": tuple(trace.normalized_bf16),
        "swa_hidden_bf16": tuple(trace.swa_hidden_bf16),
    }


def _expectation_record(expectation):
    return {name: list(values) for name, values in expectation.items()}


_CACHE_WIDTHS = {
    "output_bf16": 16, "next_pre_bits": 32, "current_kv_bf16": 16,
    "post_bits": 32, "comb_bits": 32, "collapsed_bf16": 16,
    "normalized_bf16": 16, "swa_hidden_bf16": 16,
}


def _expected_lengths(shape):
    d, _, _, head_dim, groups, o_rank = _shape(shape)
    return {
        "output_bf16": H * d,
        "next_pre_bits": H,
        "current_kv_bf16": head_dim,
        "post_bits": H,
        "comb_bits": H * H,
        "collapsed_bf16": d,
        "normalized_bf16": d,
        "swa_hidden_bf16": d,
    }


def _validate_expectation_values(expectation, shape, code):
    lengths = _expected_lengths(shape)
    for name, width in _CACHE_WIDTHS.items():
        values = expectation[name]
        if len(values) != lengths[name]:
            raise ConsumptionError(
                code, f"{name}: {len(values)} values != expected {lengths[name]}")
        limit = 1 << width
        for index, value in enumerate(values):
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value < limit):
                raise ConsumptionError(
                    code, f"{name}[{index}]: invalid {width}-bit value {value!r}")
    checks = (
        (_finite_or_inf_bf16, "output_bf16"),
        (_finite_fp32, "next_pre_bits"),
        (_finite_bf16, "current_kv_bf16"),
        (_finite_bf16, "collapsed_bf16"),
        (_finite_bf16, "normalized_bf16"),
        (_finite_bf16, "swa_hidden_bf16"),
        (_finite_fp32, "post_bits"),
        (_finite_fp32, "comb_bits"),
    )
    for function, name in checks:
        try:
            function(expectation[name], name)
        except ConsumptionError as exc:
            raise ConsumptionError(code, exc.detail) from None
    if len(expectation["post_bits"]) != H or len(expectation["comb_bits"]) != H * H:
        raise ConsumptionError(code, "mHC coefficient length mismatch")


def _expectation_from_record(record, shape):
    if not isinstance(record, dict) or set(record) != set(EXPECTATION_FIELDS):
        raise ConsumptionError("cache", "cached expectation has the wrong fields")
    values = {}
    for name in EXPECTATION_FIELDS:
        item = record[name]
        if not isinstance(item, list):
            raise ConsumptionError("cache", f"{name}: cached payload is not an array")
        values[name] = tuple(item)
    _validate_expectation_values(values, shape, "cache")
    return values


def _closure_sha(sources):
    payload = [[record["relative"], record["sha256"]] for record in sources]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _cache_identity(raw_payloads, sources, hc, case, shape, converted_sha):
    return {
        "shape": list(shape), "position": case.position,
        "residual_sha256": _sequence_sha(case.residual_bf16, 2),
        "incoming_pre_sha256": _sequence_sha(case.incoming_pre_bits, 4),
        "history_sha256": _sequence_sha(case.history_bf16, 2),
        "converted_wo_a_sha256": converted_sha,
        "tensors": {item["tensor"]: item["sha256"] for item in raw_payloads},
        "hc_storage": hc.storage,
        "hc_fn_fp32_sha256": _sequence_sha(hc.fn, 4),
        "hc_base_fp32_sha256": _sequence_sha(hc.base, 4),
        "hc_scale_fp32_sha256": _sequence_sha(hc.scale, 4),
        "norm_bf16_sha256": _sequence_sha(hc.norm, 2),
        "source_closure_sha256": _closure_sha(sources),
        "adapter": "tools/ckpt_swa_sublayer.py:bounded-reference-v1",
        "modules": IMPORT_MODULE_IDENTITIES,
    }


def _sequence_sha(values, width):
    return hashlib.sha256(b"".join(int(value).to_bytes(width, "little")
                                   for value in values)).hexdigest()


def _load_expectation(path, identity, shape):
    try:
        with Path(path).open(encoding="utf-8") as source:
            record = json.load(source, object_pairs_hook=inv._reject_duplicates,
                               parse_constant=inv._reject_constant)
    except OSError as exc:
        raise ConsumptionError("io", f"cannot read expectation cache: {exc}") from None
    except (ValueError, TypeError, inv.CheckError) as exc:
        raise ConsumptionError("cache", f"invalid expectation cache: {exc}") from None
    try:
        if not isinstance(record, dict) or record.get("identity") != identity:
            raise ConsumptionError(
                "cache", "expectation cache identity does not match this run")
        return _expectation_from_record(record.get("expectation"), shape)
    except ConsumptionError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ConsumptionError("cache", f"invalid expectation cache: {exc}") from None


def _store_expectation(path, identity, expectation):
    target = Path(path)
    temporary = target.with_name(target.name + f".tmp-{os.getpid()}")
    created = False
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            output = temporary.open("x", encoding="utf-8")
        except FileExistsError:
            raise ConsumptionError(
                "cache", f"temporary cache path already exists: {temporary}") from None
        created = True
        with output:
            json.dump({"identity": identity,
                       "expectation": _expectation_record(expectation)},
                      output, sort_keys=True)
            output.write("\n")
        try:
            os.link(temporary, target)
        except FileExistsError:
            raise ConsumptionError("cache", f"expectation cache already exists: {target}") from None
    except ConsumptionError:
        raise
    except OSError as exc:
        raise ConsumptionError("io", f"cannot write expectation cache: {exc}") from None
    finally:
        if created:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _path_hex(path):
    return os.fsencode(path).hex()


def _file_lines(paths):
    return [f"file {index} {_path_hex(path)}" for index, path in enumerate(paths)]


def build_conversion_request(descriptors, output, shape=MODEL_SHAPE, test_shape=False):
    return base.build_conversion_request(descriptors, output, shape, test_shape)


def _run_descriptors(descriptors, converted):
    by_name = base._descriptor_map(descriptors)
    selected = []
    for name in TENSOR_ORDER:
        if name == f"{PREFIX}.wo_a.scale":
            continue
        if name == f"{PREFIX}.wo_a.weight":
            selected.append(base.TensorDescriptor(
                name, str(Path(converted).absolute()), 0,
                os.path.getsize(converted), "BF16",
                by_name[name].shape))
        else:
            selected.append(by_name[name])
    return selected


_RUN_KEYS = {
    f"{PREFIX}.wq_a.weight": "wq_a_weight",
    f"{PREFIX}.wq_a.scale": "wq_a_scale",
    f"{PREFIX}.wq_b.weight": "wq_b_weight",
    f"{PREFIX}.wq_b.scale": "wq_b_scale",
    f"{PREFIX}.wkv.weight": "wkv_weight",
    f"{PREFIX}.wkv.scale": "wkv_scale",
    f"{PREFIX}.q_norm.weight": "q_norm",
    f"{PREFIX}.kv_norm.weight": "kv_norm",
    f"{PREFIX}.attn_sink": "sink",
    f"{PREFIX}.wo_a.weight": "wo_a_bf16",
    f"{PREFIX}.wo_b.weight": "wo_b_weight",
    f"{PREFIX}.wo_b.scale": "wo_b_scale",
    f"{HC_PREFIX}_fn": "hc_fn",
    f"{HC_PREFIX}_base": "hc_base",
    f"{HC_PREFIX}_scale": "hc_scale",
    NORM_NAME: "norm",
}


def build_run_request(descriptors, converted, case, shape=MODEL_SHAPE, test_shape=False):
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    if len(case.residual_bf16) != H * d:
        raise ConsumptionError("input", "residual length does not equal H*D")
    if len(case.incoming_pre_bits) != H:
        raise ConsumptionError("input", "incoming pre length does not equal H")
    if len(case.history_bf16) != case.history_rows * head_dim:
        raise ConsumptionError("input", "history length does not equal h*L")
    selected = _run_descriptors(descriptors, converted)
    paths = []
    for descriptor in selected:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    lines = [
        f"head op=run d={d} r={r} a={heads} l={head_dim} g={groups} "
        f"o={o_rank} position={case.position} trace=1 test={int(test_shape)}",
        *_file_lines(paths),
        "residual " + " ".join(f"{value:04x}" for value in case.residual_bf16),
        "pre " + " ".join(f"{value:08x}" for value in case.incoming_pre_bits),
        "history " + " ".join(f"{value:04x}" for value in case.history_bf16),
    ]
    for descriptor in selected:
        token = _DTYPE_TOKEN[descriptor.dtype]
        lines.append(f"{_RUN_KEYS[descriptor.name]} {token} "
                     f"{paths.index(descriptor.path)} {descriptor.offset} "
                     f"{descriptor.length}")
    return "\n".join(lines) + "\n"


def _decode_output(raw):
    if raw is None:
        return "", None, True
    try:
        return raw.decode("utf-8"), None, True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), {
            "encoding": "base64", "data": base64.b64encode(raw).decode("ascii")}, False


def _execute(executable, request, context):
    """Run one executor while preserving non-UTF8 diagnostics instead of raising."""
    record = {"context": context, "path": str(executable), "returncode": None,
              "stdout": "", "stderr": "", "completed": False}
    payload = request.encode("utf-8") if isinstance(request, str) else request
    try:
        proc = subprocess.run([str(executable)], input=payload, capture_output=True,
                              timeout=EXECUTOR_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        stdout, stdout_bytes, _ = _decode_output(exc.stdout)
        stderr, stderr_bytes, _ = _decode_output(exc.stderr)
        record.update({"stdout": stdout, "stderr": stderr, "failure": "timeout"})
        if stdout_bytes is not None:
            record["stdout_bytes"] = stdout_bytes
        if stderr_bytes is not None:
            record["stderr_bytes"] = stderr_bytes
        raise EvidenceError("executor", f"{context}: timed out", {"process": record}) from None
    except OSError as exc:
        record.update({"stderr": str(exc), "failure": "launch"})
        raise EvidenceError("executor", f"{context}: {exc}", {"process": record}) from None
    stdout, stdout_bytes, stdout_ok = _decode_output(proc.stdout)
    stderr, stderr_bytes, _ = _decode_output(proc.stderr)
    record.update({"returncode": proc.returncode, "stdout": stdout, "stderr": stderr,
                   "completed": True})
    if stdout_bytes is not None:
        record["stdout_bytes"] = stdout_bytes
    if stderr_bytes is not None:
        record["stderr_bytes"] = stderr_bytes
    if not stdout_ok:
        record["failure"] = "encoding"
        raise EvidenceError("protocol", f"{context}: executor stdout is not UTF-8",
                            {"process": record}) from None
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError(
            "executor", f"{context}: executor exited {proc.returncode}", {"process": record})
    lines = stdout.splitlines()
    if len(lines) != 1:
        record["failure"] = "response_lines"
        raise EvidenceError(
            "protocol", f"{context}: expected one stdout line, got {len(lines)}",
            {"process": record})
    return lines[0], record


def parse_response(response, context):
    if response.startswith("err "):
        kind = next((token[5:] for token in response.split() if token.startswith("kind=")),
                    "executor")
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok ; "):
        raise ConsumptionError("protocol", f"{context}: unexpected response {response[:64]!r}")
    fields = {}
    for chunk in response[len("ok ; "):].split(" ; "):
        if not chunk or chunk != chunk.strip() or chunk.count("=") != 1:
            raise ConsumptionError("protocol", f"{context}: malformed response chunk")
        name, values = chunk.split("=", 1)
        if name not in RESPONSE_WIDTHS:
            raise ConsumptionError("protocol", f"{context}: unexpected response field {name!r}")
        if name in fields:
            raise ConsumptionError("protocol", f"{context}: duplicate response field {name!r}")
        tokens = values.split(" ")
        width = RESPONSE_WIDTHS[name]
        if not tokens or any(not token or len(token) != width or not base._HEX.fullmatch(token)
                             for token in tokens):
            raise ConsumptionError(
                "protocol", f"{context}: field {name!r} is not {width}-digit lowercase hex")
        fields[name] = [int(token, 16) for token in tokens]
    missing = set(RESPONSE_WIDTHS) - set(fields)
    extra = set(fields) - set(RESPONSE_WIDTHS)
    if missing or extra:
        raise ConsumptionError(
            "protocol", f"{context}: response fields missing={sorted(missing)} "
                        f"extra={sorted(extra)}")
    return fields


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


def compare_case(fields, expectation, case, shape):
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"response fields {sorted(fields)} != {sorted(RESPONSE_WIDTHS)}")
    d, _, heads, head_dim, _, _ = _shape(shape)
    pairs = (
        ("ordinary_output_bf16", "output_bf16", 16),
        ("ordinary_next_pre", "next_pre_bits", 32),
        ("ordinary_current_kv_bf16", "current_kv_bf16", 16),
        ("trace_output_bf16", "output_bf16", 16),
        ("trace_next_pre", "next_pre_bits", 32),
        ("trace_current_kv_bf16", "current_kv_bf16", 16),
        ("trace_post_bits", "post_bits", 32),
        ("trace_comb_bits", "comb_bits", 32),
        ("trace_collapsed_bf16", "collapsed_bf16", 16),
        ("trace_normalized_bf16", "normalized_bf16", 16),
        ("trace_swa_hidden_bf16", "swa_hidden_bf16", 16),
    )
    compared = 0
    stages = {}
    for actual_name, expected_name, width in pairs:
        want = expectation[expected_name]
        got = fields.get(actual_name)
        compared += base.values_equal(want, got, width, actual_name)
        stages[actual_name] = base._stage_record(want, got, width)
    for ordinary, traced, width in (
            ("ordinary_output_bf16", "trace_output_bf16", 16),
            ("ordinary_next_pre", "trace_next_pre", 32),
            ("ordinary_current_kv_bf16", "trace_current_kv_bf16", 16)):
        want = fields[ordinary]
        got = fields[traced]
        compared += base.values_equal(want, got, width, f"{ordinary} vs {traced}")
        stages[f"{ordinary}_vs_{traced}"] = base._stage_record(want, got, width)
    _finite_or_inf_bf16(fields["ordinary_output_bf16"], "ordinary_output_bf16")
    _finite_or_inf_bf16(fields["trace_output_bf16"], "trace_output_bf16")
    _finite_fp32(fields["ordinary_next_pre"], "ordinary_next_pre")
    _finite_fp32(fields["trace_next_pre"], "trace_next_pre")
    _finite_bf16(fields["ordinary_current_kv_bf16"], "ordinary_current_kv_bf16")
    _finite_bf16(fields["trace_current_kv_bf16"], "trace_current_kv_bf16")
    _finite_bf16(fields["trace_collapsed_bf16"], "trace_collapsed_bf16")
    _finite_bf16(fields["trace_normalized_bf16"], "trace_normalized_bf16")
    _finite_bf16(fields["trace_swa_hidden_bf16"], "trace_swa_hidden_bf16")
    if len(fields["trace_collapsed_bf16"]) != d:
        raise ConsumptionError("mismatch", "collapsed length does not equal D")
    if len(fields["trace_normalized_bf16"]) != d:
        raise ConsumptionError("mismatch", "normalized length does not equal D")
    if len(fields["trace_swa_hidden_bf16"]) != d:
        raise ConsumptionError("mismatch", "SWA hidden length does not equal D")
    if len(fields["ordinary_output_bf16"]) != H * d:
        raise ConsumptionError("mismatch", "output length does not equal H*D")
    if len(fields["ordinary_current_kv_bf16"]) != head_dim:
        raise ConsumptionError("mismatch", "current KV length does not equal L")
    if len(fields["trace_post_bits"]) != H or len(fields["trace_comb_bits"]) != H * H:
        raise ConsumptionError("mismatch", "mHC observation length mismatch")
    if len(fields["ordinary_next_pre"]) != H or len(fields["trace_next_pre"]) != H:
        raise ConsumptionError("mismatch", "next pre length does not equal H")
    if len(fields["ordinary_current_kv_bf16"]) != head_dim or \
            len(fields["trace_current_kv_bf16"]) != head_dim:
        raise ConsumptionError("mismatch", "current KV length does not equal L")
    if len(fields["trace_output_bf16"]) != H * d:
        raise ConsumptionError("mismatch", "trace output length does not equal H*D")
    return compared, stages


def _stat_identity(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "ctime_ns": info.st_ctime_ns, "ino": info.st_ino, "dev": info.st_dev}


def _file_identity(path):
    path = Path(path).absolute()
    return {"path": str(path), **_stat_identity(path),
            "sha256": base.bounded._file_sha256(path)}


def _verify_module_sources(sources):
    """The bytes imported by this process are still the source snapshot bytes."""
    by_relative = {record["relative"]: record["sha256"] for record in sources}
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        origin = Path(item["origin"]).resolve()
        try:
            relative = origin.relative_to(ROOT).as_posix()
        except ValueError:
            raise ConsumptionError(
                "identity", f"module source is outside the repository: {name}")
        if by_relative.get(relative) != item["source_sha256"]:
            raise ConsumptionError(
                "identity", f"module source changed after import: {name} ({relative})")
    return len(IMPORT_MODULE_IDENTITIES)


def _checkpoint_metadata_identity(root, reference):
    identity = base._checkpoint_metadata_identity(root, reference)
    raw = _raw_hc_binding_records(root)
    identity["sublayer_raw_bindings"] = {
        name: {"path": item.path, "offset": item.offset, "length": item.length,
               "dtype": item.dtype, "shape": list(item.shape)}
        for name, item in raw.items()}
    return identity


def _identity(checkpoint, executables, reference):
    sources = _source_records()
    _verify_module_sources(sources)
    return {
        "git": base.bounded._source_identity(),
        "sources": sources,
        "modules": IMPORT_MODULE_IDENTITIES,
        "binaries": [_file_identity(executable) for executable in executables],
        "checkpoint": _checkpoint_metadata_identity(checkpoint, reference),
    }


def _check_git(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError("dirty", f"evidence {point} snapshot is dirty")


def _failure_report(report, error, stage):
    result = dict(report)
    result.update({"pass": False, "failure": {"code": error.code,
                                               "detail": error.detail, "stage": stage}})
    if isinstance(error, EvidenceError) and error.report:
        process = error.report.get("process")
        if process is not None and process not in result.setdefault("processes", []):
            result["processes"].append(process)
        for name, value in error.report.items():
            if name != "process":
                result.setdefault("failure_evidence", {}).update({name: value})
    return result


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, test_shape=False, stage="formal",
        position=DEFAULT_POSITION, expectation_cache=None, progress=None):
    """Run the fixed-layer real-weight sublayer composition.

    `stage="formal"` is the only CLI mode and requires a committed clean
    checkout.  `stage="worktree"` is internal and explicitly non-formal; it
    reports `stage_worktree_nonformal` and never claims formal acceptance.
    One reference evaluation is shared by both formal outputs and every
    executor; `expectation_cache` optionally reuses it across calls.
    """
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    require_clean = stage == "formal"
    if require_clean:
        if test_shape:
            raise ConsumptionError(
                "argument", "formal evidence fixes the complete model shape")
        if _shape(shape) != MODEL_SHAPE:
            raise ConsumptionError(
                "argument", "formal evidence fixes the complete model shape")
        if expectation_cache is not None:
            raise ConsumptionError(
                "argument", "formal evidence requires a fresh reference; "
                            "the cache is internal worktree only")
    if expectation_cache is not None:
        expectation_cache = _validate_cache_path(checkpoint, expectation_cache)
    evidence_class = "formal_clean" if require_clean else "stage_worktree_nonformal"

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": "P0043", "pass": False, "evidence_class": evidence_class,
              "stage": stage, "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder}}
    current_stage = "arguments"
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(executable).absolute() for executable in executables]
        if not executables:
            raise ConsumptionError("argument", "at least one --exe is required")
        if any(not executable.is_file() for executable in executables):
            raise ConsumptionError("io", "executor is not a file")
        _shape(shape)
        case = input_case(shape, position)
        note("arguments", shape=list(shape), position=position,
             executors=len(executables), test_shape=bool(test_shape))

        current_stage = "identity_initial"
        initial = _identity(checkpoint, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_git(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "checkpoint_inspection"
        snapshot = base.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = tensor_descriptors(snapshot, shape)
        binding = verify_descriptors(snapshot, descriptors, shape)
        report.update({"checkpoint": str(snapshot.root), "revision": snapshot.revision,
                       "shape": {"d": shape[0], "r": shape[1], "a": shape[2],
                                 "l": shape[3], "g": shape[4], "o": shape[5]},
                       "tensor_count": len(descriptors), "binding": binding})
        note("binding", tensors=len(binding), norm=NORM_NAME)

        current_stage = "identity_start"
        start = _identity(snapshot.root, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata changed "
                            "during checkpoint inspection")
        _check_git(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "payload_read"
        payloads = _build_payloads(snapshot, shape)
        sink_bits, sink_payload = base.read_sink(base._descriptor_map(descriptors)[base.SINK_TENSOR])
        hc = read_hc(snapshot, shape[0])
        raw_payloads = [base.descriptor_identity(item) for item in descriptors]
        raw_by_name = {item["tensor"]: item for item in raw_payloads}
        for read in tuple(payloads.reads) + tuple(hc.reads):
            base._check_read_identity(raw_by_name, read)
        if raw_by_name[base.SINK_TENSOR]["sha256"] != sink_payload["sha256"]:
            raise ConsumptionError("identity", "sink read differs from the raw payload")
        report.update({
            "sink": sink_payload,
            "hc": {"reads": list(hc.reads), "storage": hc.storage,
                   "fn_fp32": _fingerprint_codes(hc.fn, 4),
                   "base_fp32": _fingerprint_codes(hc.base, 4),
                   "scale_fp32": _fingerprint_codes(hc.scale, 4),
                   "norm_bf16": _fingerprint_codes(hc.norm, 2)},
            "input_recipe": _INPUT_RECIPE,
            "case": {"position": case.position, "history_rows": case.history_rows,
                     "rows": case.rows, "slots": case.slots,
                     "residual": {"elements": len(case.residual_bf16),
                                  **_fingerprint_codes(case.residual_bf16, 2)},
                     "incoming_pre": {"elements": len(case.incoming_pre_bits),
                                      **_fingerprint_codes(case.incoming_pre_bits, 4)},
                     "history": {"elements": len(case.history_bf16),
                                 **_fingerprint_codes(case.history_bf16, 2)}},
            "raw_payloads": raw_payloads,
            "sources": start["sources"], "modules": start["modules"],
            "binaries": start["binaries"]})
        note("payload_read", tensors=len(raw_payloads), hc_storage=hc.storage)

        with _temporary_directory(checkpoint, "p0043-wo-a-") as directory:
            converted = Path(directory) / "wo_a.bf16"
            current_stage = "conversion_execute"
            request = build_conversion_request(descriptors, converted, shape, test_shape)
            try:
                response, convert_process = _execute(
                    executables[0], request, "convert")
            except base.back.EvidenceError as exc:
                if exc.report and "process" in exc.report:
                    report["processes"].append(exc.report["process"])
                raise
            report["processes"].append(convert_process)
            report["conversion_process"] = convert_process
            note("conversion_execute", returncode=convert_process["returncode"])

            current_stage = "conversion_protocol"
            try:
                converted_bytes = base.back.parse_conversion_response(response, "convert")
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail, {"process": convert_process}) from None
            if converted_bytes != os.path.getsize(converted):
                raise EvidenceError("protocol", "executor converted byte count mismatch",
                                    {"process": convert_process})
            current_stage = "conversion_compare"
            conversion = base.back.verify_conversion(descriptors, converted,
                                                     base._back_shape(shape))
            converted_start = _file_identity(converted)
            if converted_start["sha256"] != conversion["sha256"]:
                raise ConsumptionError("identity", "converted fingerprint differs from verification")
            report["converted"] = {"start": converted_start, "verification": conversion}
            note("conversion_compare", elements=conversion["elements"],
                 sha256=conversion["sha256"])

            current_stage = "oracle"
            identity = _cache_identity(raw_payloads, start["sources"], hc, case,
                                       shape, converted_start["sha256"])
            by_name = base._descriptor_map(descriptors)
            wo_b = by_name[f"{PREFIX}.wo_b.weight"]
            wo_b_scale = by_name[f"{PREFIX}.wo_b.scale"]
            owner_b, codes_view = base._mapped_view(wo_b)
            owner_scale, scales_view = base._mapped_view(wo_b_scale)
            if owner_b.sha256 != raw_by_name[wo_b.name]["sha256"]:
                raise ConsumptionError("identity", "wo_b mmap view differs from the raw payload")
            if owner_scale.sha256 != raw_by_name[wo_b_scale.name]["sha256"]:
                raise ConsumptionError(
                    "identity", "wo_b scale view differs from the raw payload")
            owner_a = base.back.MappedU16(converted)
            oracle_before = _ORACLE_INVOCATIONS
            try:
                if expectation_cache is not None and Path(expectation_cache).is_file():
                    expectation = _load_expectation(expectation_cache, identity, shape)
                    report["oracle"] = {"source": "strict expectation cache",
                                        "identity": identity, "calls": 0,
                                        "reuse": "cache shared by every executor and both outputs"}
                    note("oracle_cache",
                         elements=sum(len(value) for value in expectation.values()))
                else:
                    note("oracle_start", residual_elements=len(case.residual_bf16))
                    expectation = _oracle(
                        payloads, hc, sink_bits, owner_a, codes_view, scales_view,
                        case, shape)
                    if expectation_cache is not None:
                        _store_expectation(expectation_cache, identity, expectation)
                    report["oracle"] = {
                        "source": "ref/swa_sublayer.py::_evaluate(observe=True)",
                        "identity": identity, "calls": 1,
                        "reuse": "same result shared by every executor and both outputs"}
                    note("oracle_done",
                         elements=sum(len(value) for value in expectation.values()))
            finally:
                owner_a.close()
                owner_scale.close()
                owner_b.close()
                report.setdefault("oracle", {})["invocations"] = (
                    _ORACLE_INVOCATIONS - oracle_before)

            total = 0
            for executable in executables:
                record = {"path": str(executable),
                          "sha256": base.bounded._file_sha256(executable), "pass": False}
                report["executors"].append(record)
                current_stage = f"run_execute:{executable}"
                request = build_run_request(descriptors, converted, case, shape, test_shape)
                try:
                    response, process = _execute(executable, request,
                                                 f"run {executable}")
                except base.back.EvidenceError as exc:
                    if exc.report and "process" in exc.report:
                        process = exc.report["process"]
                        record["process"] = process
                        report["processes"].append(process)
                    raise
                record["process"] = process
                report["processes"].append(process)
                note("executor", path=str(executable), returncode=process["returncode"])
                current_stage = f"run_protocol:{executable}"
                try:
                    fields = parse_response(response, f"run {executable}")
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
                current_stage = f"run_compare:{executable}"
                try:
                    comparisons, stages = compare_case(fields, expectation, case, shape)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
                total += comparisons
                record.update({"comparisons": comparisons, "stages": stages, "pass": True})

            converted_end = _file_identity(converted)
            report["converted"]["end"] = converted_end
            if converted_start != converted_end:
                raise ConsumptionError("identity", "converted payload drifted during verification")

        current_stage = "identity_end"
        end_raw = [base.descriptor_identity(item) for item in descriptors]
        base._require_same_payloads(raw_payloads, end_raw)
        end = _identity(snapshot.root, executables, reference)
        report["evidence_window"]["end"] = end
        _check_git(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        report.update({"pass": True, **start["git"], "comparisons": {"total": total},
                       "command": command})
        report["evidence_window"]["stable"] = True
        note("done", comparisons=total, evidence_class=evidence_class)
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail,
                            _failure_report(report, exc, current_stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc),
                            _failure_report(report, wrapped, current_stage)) from None


def _fingerprint_codes(values, width):
    return {"length": len(values) * width,
            "sha256": hashlib.sha256(
                b"".join(int(value).to_bytes(width, "little")
                         for value in values)).hexdigest()}


def _inside(path, root):
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        raise ConsumptionError("argument", f"cannot resolve path: {path}") from None


def _validate_cache_path(checkpoint, expectation_cache):
    target = Path(expectation_cache).absolute()
    if target.is_symlink():
        raise ConsumptionError("argument", f"cache target is a symlink: {target}")
    if os.path.lexists(target) and not target.is_file():
        raise ConsumptionError("argument", f"cache target is not a regular file: {target}")
    if _inside(target, Path(checkpoint)):
        raise ConsumptionError("argument", "cache target is inside checkpoint")
    return target


def _temporary_directory(checkpoint, prefix):
    root = Path(checkpoint).resolve()
    for candidate in (Path(tempfile.gettempdir()), Path("/tmp"), Path.home()):
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved == root or resolved.is_relative_to(root):
            continue
        if resolved.is_dir():
            return tempfile.TemporaryDirectory(prefix=prefix, dir=resolved)
    raise ConsumptionError("argument", "no temporary directory outside the checkpoint")


def _validate_report_target(checkpoint, json_path):
    target = json_path.absolute()
    if os.path.lexists(target):
        raise ConsumptionError("argument", f"report target already exists: {target}")
    if target.resolve().is_relative_to(Path(checkpoint).resolve()):
        raise ConsumptionError("argument", "report target is inside checkpoint")
    return target


def _write_report(target, report):
    with target.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0043 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] +
        " Public evidence requires a committed clean checkout.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = _validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference,
                     stage="formal", progress=_progress)
        report["command"] += ["--json", str(target)]
        _write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0043", "pass": False,
            "failure": {"code": exc.code, "detail": exc.detail, "stage": "main"}}
        report.setdefault("command", [sys.executable, str(Path(__file__).resolve()),
                                      str(args.checkpoint)])
        for executable in args.exe:
            report["command"] += ["--exe", str(Path(executable).absolute())]
        report["command"] += ["--reference", str(Path(args.reference).absolute()),
                              "--json", str(Path(args.json_path).absolute())]
        if target is not None:
            try:
                _write_report(target, report)
            except OSError as write_error:
                print(f"RESULT FAIL {exc}; report write failed: {write_error}", file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty", "cache") else 1
    except OSError as exc:
        if target is not None:
            failure = {"plan": "P0043", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0043 checkpoint {report['revision']}: {report['tensor_count']} tensors; "
          f"{len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
