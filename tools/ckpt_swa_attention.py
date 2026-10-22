#!/usr/bin/env python3
"""P0042 fixed layers.0 pure-SWA checkpoint parity.

The public CLI binds exactly the thirteen raw `layers.0.attn` tensors of one
layer: the eight pre-RoPE projection tensors, `attn_sink`, and the four output
projection tensors.  The first executor converts raw FP8 `wo_a` through the
production `dequantize_fp8_weights` API into a temporary BF16 file; Python then
checks every converted word against `ref/dequant.py` in 32-row bands before the
same file is reused by ordinary/trace runs of every executor.  Raw checkpoint
files are never written.

A fresh repository reference computes the complete composition once and is
reused by every executor and by both formal outputs; an optional strict cache
lets an internal worktree run reuse that result.  Public snapshot evidence
requires a committed clean checkout.  `stage="worktree"` is an internal,
explicitly non-formal mode used before human approval; it can never report
`formal_clean`.  Exit: 0 pass, 1 validation/parity failure, 2 argument, I/O,
dirty-checkout, or cache failure; never skip.
"""

import argparse
import contextlib
import hashlib
import json
import mmap
import os
import platform
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Every numerical helper this tool composes must enter through this fresh
# process; a preloaded module could otherwise supply code that is not the code
# fingerprinted below.
_REQUIRED_MODULES = frozenset({
    "ref.swa_attention", "ref.attention_projection",
    "ref.attention_output_projection", "ref.rope", "ref.sparse_attention",
    "ref.act_quant", "ref.dequant", "ref.bf16_grouped_linear", "ref.fp8_linear",
    "ref.compute", "ref.fp8_compute", "ref.formats", "ref.mhc",
    "ref.shared_expert", "ref.expert", "ref.router",
    "ref._rope_math", "ref._sparse_attention_math",
})
_PRELOADED_MODULES = frozenset(sys.modules)
_PRELOADED_REQUIRED = sorted(_REQUIRED_MODULES & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required SWA/RoPE/sparse modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))

# The P0039 loader is imported first so its fresh-process gate runs before the
# P0038 loader can pull shared oracle helpers into this process.  Accepted
# loaders are imported, not copied.
from tools import ckpt_attention_output_projection as back  # noqa: E402
from tools import ckpt_attention_projection as front  # noqa: E402
from tools import ckpt_sparse_attention as sink_tool  # noqa: E402

import ref._rope_math as ref_rope_math  # noqa: E402
import ref._sparse_attention_math as ref_sparse_math  # noqa: E402
import ref.act_quant as ref_act_quant  # noqa: E402
import ref.attention_output_projection as ref_output  # noqa: E402
import ref.attention_projection as ref_projection  # noqa: E402
import ref.bf16_grouped_linear as ref_grouped  # noqa: E402
import ref.compute as ref_compute  # noqa: E402
import ref.dequant as ref_dequant  # noqa: E402
import ref.formats as ref_formats  # noqa: E402
import ref.fp8_compute as ref_fp8_compute  # noqa: E402
import ref.fp8_linear as ref_fp8  # noqa: E402
import ref.mhc as ref_mhc  # noqa: E402
import ref.rope as ref_rope  # noqa: E402
import ref.shared_expert as ref_shared_expert  # noqa: E402
import ref.sparse_attention as ref_sparse  # noqa: E402
import ref.swa_attention as ref_swa  # noqa: E402

ConsumptionError = front.ConsumptionError
EvidenceError = back.EvidenceError
bounded = front.bounded
inv = front.inv
PREFIX = front.PREFIX
SINK_TENSOR = f"{PREFIX}.attn_sink"
FRONT_TENSOR_ORDER = front.TENSOR_ORDER
BACK_TENSOR_ORDER = back.TENSOR_ORDER
TENSOR_ORDER = FRONT_TENSOR_ORDER + (SINK_TENSOR,) + BACK_TENSOR_ORDER
# D, Q rank, heads, head_dim, groups, O rank (docs/MODEL.md).
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
# Internal reduced matrices only; heads/head_dim stay model-fixed.
TEST_SHAPE = (32, 32, 64, 512, 1, 32)
DEFAULT_POSITION = 65
EXECUTOR_TIMEOUT = back.EXECUTOR_TIMEOUT
RESPONSE_WIDTHS = {
    "hidden_bf16": 4,
    "current_kv_bf16": 4,
    "trace_hidden_bf16": 4,
    "trace_current_kv_bf16": 4,
    "projected_q_bf16": 4,
    "projected_kv_bf16": 4,
    "rotated_q_bf16": 4,
    "rotated_kv_bf16": 4,
    "kv_codes": 2,
    "kv_scales": 2,
    "window_bf16": 4,
    "indices": 8,
    "attention_bf16": 4,
    "inverse_bf16": 4,
}
TRACE_FIELDS = (
    "projected_q_bf16", "projected_kv_bf16", "rotated_q_bf16", "rotated_kv_bf16",
    "kv_codes", "kv_scales", "window_bf16", "indices", "attention_bf16",
    "inverse_bf16",
)
# Fields whose NaN payloads are compared by numeric class; every other field is
# bit-exact.  Only the final hidden result inherits the COMPUTE NaN latitude.
NAN_CLASS_FIELDS = frozenset({"hidden_bf16", "trace_hidden_bf16"})
_STORAGE = {
    "float8_e4m3fn": "F8_E4M3",
    "float8_e8m0fnu": "F8_E8M0",
    "bfloat16": "BF16",
    "float32": "F32",
}
_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4}
_HEX = re.compile(r"^[0-9a-f]+$")
_DTYPE_TOKEN = {
    "F8_E4M3": "f8_e4m3", "F8_E8M0": "f8_e8m0",
    "BF16": "bf16", "F32": "f32",
}
_INPUT_RECIPE = {
    "case": "mixed",
    "recipe": "i=0..D-1; sign=(i%3==0); exponent=121+(i//32)%11; "
              "fraction=(37*i+11)%128",
    "encoding": "finite BF16 raw uint16; one little-endian sequence",
}
_HISTORY_RECIPE = {
    "case": "mixed",
    "recipe": "row=i//L, channel=i%L; sign=(row+channel)%5==0; "
              "exponent=118+(3*row+channel//32)%7; "
              "fraction=(31*channel+19*row+5)%128",
    "encoding": "finite BF16 raw uint16; [row,channel] row-major",
}
_ORACLE_MODULES = (
    ref_rope_math, ref_sparse_math, ref_act_quant, ref_output, ref_projection,
    ref_grouped, ref_compute, ref_dequant, ref_formats, ref_fp8_compute,
    ref_fp8, ref_mhc, ref_rope, ref_shared_expert, ref_sparse, ref_swa,
)


_SOURCE_GLOBS = (
    ("include/df", ("*.h",)),
    ("ref", ("*.py",)),
    ("src", ("*.cpp", "*.h")),
)
_SOURCE_EXPLICIT = (
    "VERSION",
    "tools/ckpt_swa_attention.py",
    "tools/ckpt_attention_projection.py",
    "tools/ckpt_attention_output_projection.py",
    "tools/ckpt_sparse_attention.py",
    "tools/ckpt_expert.py",
    "tools/ckpt_inventory.py",
    "tests/attn/swa_attention_ckpt_exec.cpp",
    "tests/attn/swa_ckpt_support.h",
    "tests/tools/test_ckpt_swa_attention.py",
    "tests/core/ckpt_exec_support.h",
)


def _source_paths():
    paths = set()
    for relative, patterns in _SOURCE_GLOBS:
        directory = ROOT / relative
        if not directory.is_dir():
            raise ConsumptionError("io", f"required source directory is missing: {relative}")
        for pattern in patterns:
            paths.update(path.resolve() for path in directory.rglob(pattern)
                         if path.is_file())
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        paths.add(path)
    return tuple(sorted(paths, key=str))


def _source_records():
    return [{"relative": path.relative_to(ROOT).as_posix(),
             **sink_tool._file_identity(path)} for path in _source_paths()]


def _module_path(module):
    path = getattr(module, "__file__", None)
    return None if path is None else Path(path).resolve()


def _module_identities():
    """Merge every accepted loader's captured modules with this tool's imports."""
    identities = {}
    for inherited in (front.IMPORT_MODULE_IDENTITIES, back.IMPORT_MODULE_IDENTITIES):
        for name, item in inherited.items():
            identities[name] = dict(item)
    for module in _ORACLE_MODULES:
        path = _module_path(module)
        if path is None:
            raise RuntimeError(f"required oracle module has no source file: {module.__name__}")
        loaded = front.IMPORT_SOURCE_FINGERPRINTS.get(str(path))
        if loaded is None:
            loaded = back.IMPORT_SOURCE_FINGERPRINTS.get(str(path))
        if loaded is None:
            raise RuntimeError(f"required oracle source is outside the closure: {path}")
        identities[module.__name__] = {
            "origin": str(path), "source_sha256": loaded,
            "preloaded_before_import": module.__name__ in _PRELOADED_MODULES,
        }
    missing = _REQUIRED_MODULES - set(identities)
    if missing:
        raise RuntimeError(f"required oracle modules were not imported: {sorted(missing)}")
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()


@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    path: str
    offset: int
    length: int
    dtype: str
    shape: tuple


@dataclass(frozen=True)
class Case:
    position: int
    input_bf16: tuple
    history_bf16: tuple
    history_rows: int
    rows: int
    slots: int


def _shape(shape):
    try:
        values = tuple(shape)
    except TypeError as exc:
        raise ConsumptionError("structure", "shape must be a sequence") from exc
    if len(values) != 6:
        raise ConsumptionError("structure", "shape must be D,R,A,L,G,O")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError("structure", f"invalid dimension {value!r}")
    d, r, heads, head_dim, groups, o_rank = values
    if heads != front.MODEL_SHAPE[2] or head_dim != front.MODEL_SHAPE[3]:
        raise ConsumptionError("structure", "SWA attention fixes model heads and head_dim")
    if d % inv.FP8_BLOCK or r % inv.FP8_BLOCK or (groups * o_rank) % inv.FP8_BLOCK:
        raise ConsumptionError("structure", "D, R and G*O must be multiples of 32")
    q_count = heads * head_dim
    if q_count % groups or (q_count // groups) % inv.FP8_BLOCK:
        raise ConsumptionError("structure", "A*L must split into 32-aligned groups")
    return values


def _front_shape(shape):
    d, r, heads, head_dim, _, _ = _shape(shape)
    return d, r, heads, head_dim


def _back_shape(shape):
    d, _, heads, head_dim, groups, o_rank = _shape(shape)
    return d, groups, o_rank, heads * head_dim // groups


def expected_layout(shape=MODEL_SHAPE):
    """Return the ordered thirteen tensors with runtime, shape and storage."""
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    layout = {}
    for name, (runtime, tensor_shape) in front.expected_layout(
            (d, r, heads, head_dim)).items():
        layout[name] = (runtime, tuple(tensor_shape), _STORAGE[runtime])
    layout[SINK_TENSOR] = ("float32", (heads,), "F32")
    for name, (runtime, tensor_shape, storage) in back.expected_layout(
            _back_shape(shape)).items():
        layout[name] = (runtime, tuple(tensor_shape), storage)
    if tuple(layout) != TENSOR_ORDER or len(layout) != 13:
        raise ConsumptionError("structure", "combined layout must list exactly thirteen tensors")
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


def tensor_descriptors(snapshot, shape=MODEL_SHAPE):
    """Validate the observed thirteen bindings against independent expectations."""
    layout = expected_layout(shape)
    descriptors = []
    for name, (runtime, wanted_shape, storage) in layout.items():
        expected = snapshot.expected.get(name)
        actual = snapshot.tensors.get(name)
        if expected is None or actual is None:
            raise ConsumptionError("matrix", f"{name}: missing expectation or observed tensor")
        if (expected.name != name or expected.runtime != runtime
                or tuple(expected.shape) != wanted_shape or storage not in expected.storage):
            raise ConsumptionError("structure", f"{name}: independent expectation mismatch")
        bounded._checked(inv.compare({name: expected}, {name: actual})[0])
        shard, entry = actual
        if (entry.name != name or entry.dtype != storage
                or tuple(entry.shape) != wanted_shape):
            raise ConsumptionError(
                "matrix", f"{name}: observed dtype/shape {entry.dtype} "
                          f"{list(entry.shape)} != {storage} {list(wanted_shape)}")
        length = entry.end - entry.begin
        wanted_length = _tensor_length(wanted_shape, storage)
        if length != wanted_length:
            raise ConsumptionError(
                "row_layout", f"{name}: byte length {length} != {wanted_length}")
        descriptors.append(TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            length, entry.dtype, tuple(entry.shape)))
    if tuple(item.name for item in descriptors) != TENSOR_ORDER:
        raise ConsumptionError("descriptor", "tensor order mismatch")
    return tuple(descriptors)


def _raw_binding_records(root, names=TENSOR_ORDER):
    """One combined independent parse of the index and every selected shard header."""
    root = Path(root).absolute()
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("descriptor", "raw index weight_map is not an object")
        records = {}
        headers = {}
        for name in names:
            shard_name = weight_map.get(name)
            if not isinstance(shard_name, str):
                raise ConsumptionError("descriptor", f"raw index missing {name}")
            if (not shard_name or Path(shard_name).name != shard_name
                    or shard_name in (".", "..")):
                raise ConsumptionError("descriptor", f"unsafe raw shard name for {name}")
            path = (root / shard_name).absolute()
            if path not in headers:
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
                headers[path] = (8 + header_length, json.loads(
                    raw.decode("utf-8"), object_pairs_hook=inv._reject_duplicates,
                    parse_constant=inv._reject_constant))
            data_start, header = headers[path]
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
            records[name] = TensorDescriptor(
                name, str(path), data_start + offsets[0], offsets[1] - offsets[0],
                dtype, tuple(tensor_shape))
        return records
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            inv.CheckError) as exc:
        raise ConsumptionError("descriptor", f"raw metadata parse failed: {exc}") from None


def verify_descriptors(snapshot, descriptors, shape=MODEL_SHAPE):
    """Every one of the thirteen bindings must equal its independent raw header."""
    by_name = _descriptor_map(descriptors)
    if tuple(item.name for item in descriptors) != TENSOR_ORDER:
        raise ConsumptionError("descriptor", "descriptor order or names differ")
    raw = _raw_binding_records(snapshot.root)
    layout = expected_layout(shape)
    records = []
    for name in TENSOR_ORDER:
        descriptor = by_name[name]
        parsed = raw[name]
        _, wanted_shape, storage = layout[name]
        wanted_length = _tensor_length(wanted_shape, storage)
        if (parsed.dtype != storage or parsed.shape != wanted_shape
                or parsed.length != wanted_length):
            raise ConsumptionError(
                "descriptor", f"{name}: raw header dtype/shape/length mismatch")
        if descriptor != parsed:
            raise ConsumptionError(
                "descriptor", f"{name}: bound path/offset/length/metadata differs from "
                              "the raw index/header binding")
        records.append({"tensor": name, "path": parsed.path,
                        "offset": parsed.offset, "length": parsed.length,
                        "dtype": parsed.dtype, "shape": list(parsed.shape),
                        "source": "combined independent raw index and safetensors header parse",
                        "pass": True})
    return records


def _descriptor_map(descriptors):
    result = {descriptor.name: descriptor for descriptor in descriptors}
    if len(result) != len(descriptors):
        raise ConsumptionError("descriptor", "duplicate tensor descriptor")
    return result


def _pread_chunks(descriptor, chunk_size=1 << 20):
    try:
        fd = os.open(descriptor.path, os.O_RDONLY)
        try:
            position, remaining = descriptor.offset, descriptor.length
            while remaining:
                count = min(remaining, chunk_size)
                data = os.pread(fd, count, position)
                if len(data) != count:
                    raise ConsumptionError(
                        "short_read", f"{descriptor.name}: {len(data)} != {count}")
                yield data
                position += count
                remaining -= count
        finally:
            os.close(fd)
    except ConsumptionError:
        raise
    except OSError as exc:
        raise ConsumptionError("io", f"{descriptor.name}: {exc}") from None


def descriptor_identity(descriptor):
    digest = hashlib.sha256()
    for chunk in _pread_chunks(descriptor):
        digest.update(chunk)
    return {"tensor": descriptor.name, "path": descriptor.path,
            "offset": descriptor.offset, "length": descriptor.length,
            "dtype": descriptor.dtype, "shape": list(descriptor.shape),
            "sha256": digest.hexdigest()}


class MappedBytes:
    """Read-only mmap view retaining the map owner for one raw descriptor."""

    def __init__(self, descriptor):
        self.path = descriptor.path
        self._file = open(descriptor.path, "rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if descriptor.offset > len(self._map) or descriptor.length > len(self._map) - descriptor.offset:
            self.close()
            raise ConsumptionError("short_read", f"{descriptor.name}: interval leaves its file")
        self.view = memoryview(self._map)[descriptor.offset:descriptor.offset + descriptor.length]
        self.sha256 = hashlib.sha256(self.view).hexdigest()

    def close(self):
        view = getattr(self, "view", None)
        if view is not None:
            view.release()
            self.view = None
        mapping = getattr(self, "_map", None)
        if mapping is not None:
            mapping.close()
            self._map = None
        source = getattr(self, "_file", None)
        if source is not None:
            source.close()
            self._file = None


def _mapped_view(descriptor):
    owner = MappedBytes(descriptor)
    return owner, owner.view


def _require_same_payloads(before, after):
    if after != before:
        raise ConsumptionError("identity", "checkpoint tensor payloads changed during the run")


def _check_read_identity(raw_by_name, read):
    if raw_by_name[read["tensor"]]["sha256"] != read["sha256"]:
        raise ConsumptionError(
            "identity", f"loader read differs from the raw payload: {read['tensor']}")


def read_sink(descriptor):
    bits, payload = sink_tool.read_sink(descriptor)
    return tuple(bits), payload


def _bf16_codes(values):
    return tuple(int(value) for value in values)


def input_case(shape=MODEL_SHAPE, position=DEFAULT_POSITION):
    """One reproducible finite input plus one chronological finite history."""
    d, _, heads, head_dim, _, _ = _shape(shape)
    if not 0 <= position < 1_048_576:
        raise ConsumptionError("input", "position is outside the model context")
    history_rows = min(position, attn_window() - 1)
    inputs = tuple((int(index % 3 == 0) << 15)
                   | ((121 + (index // 32) % 11) << 7)
                   | ((37 * index + 11) % 128)
                   for index in range(d))
    history = tuple((int((row + channel) % 5 == 0) << 15)
                    | ((118 + (3 * row + channel // 32) % 7) << 7)
                    | ((31 * channel + 19 * row + 5) % 128)
                    for row in range(history_rows) for channel in range(head_dim))
    case = Case(position, inputs, history, history_rows, history_rows + 1,
               1 if position == 0 else attn_window())
    return case


def attn_window():
    """Fixed SWA window from docs/MODEL.md, mirrored by the public header."""
    return 128


def _build_payloads(snapshot, shape):
    """Read the eight front tensors through the accepted bounded loader."""
    d, r, heads, head_dim, _, _ = _shape(shape)
    payloads = front.read_payload(snapshot, (d, r, heads, head_dim))
    return payloads


def _matrix(payload):
    return front._matrix(payload)


@contextlib.contextmanager
def _bounded_reference():
    """Keep validated mmap/bytes payloads out of giant Python tuples."""
    patched = []

    def is_large(values):
        return isinstance(values, (bytes, bytearray, memoryview, back.MappedU16))

    def snapshot(values, name, expected, prechecked):
        if is_large(values):
            if len(values) != expected or len(values) != prechecked:
                raise ValueError(f"{name} length changed while taking its snapshot")
            return values
        return original_snapshot(values, name, expected, prechecked)

    def encoded(values, width):
        if isinstance(values, (bytes, bytearray, memoryview)):
            return values
        return original_encoded(values, width)

    def matrix_snapshot(n, k, codes, scales):
        if is_large(codes) and is_large(scales):
            if len(codes) != n * k or len(scales) != (n // 32) * (k // 32):
                raise ValueError("matrix snapshot length does not match its dimensions")
            raw = codes if isinstance(codes, bytes) else bytes(codes)
            scale_raw = scales if isinstance(scales, bytes) else bytes(scales)
            if 0x7F in raw or 0xFF in raw:
                raise ValueError("NaN weight codes are not accepted")
            if 0xFF in scale_raw:
                raise ValueError("NaN weight scale codes are not accepted")
            return ref_fp8.FP8Matrix(n, k, codes, scales)
        return original_matrix_snapshot(n, k, codes, scales)

    def validated_snapshot(values, name):
        if is_large(values):
            if any((int(value) & 0x7F80) == 0x7F80 for value in values):
                raise ValueError(f"{name} contains nonfinite BF16 values")
            return values
        return original_validated(values, name)

    targets = (
        (ref_swa, "_snapshot", snapshot), (ref_swa, "_encoded", encoded),
        (ref_swa, "_matrix_snapshot", matrix_snapshot),
        (ref_swa, "_validated_snapshot", validated_snapshot),
        (ref_projection, "_snapshot", snapshot), (ref_projection, "_encoded", encoded),
        (ref_projection, "_matrix_snapshot", matrix_snapshot),
        (ref_fp8, "_snapshot", snapshot), (ref_fp8, "_encoded", encoded),
        (ref_fp8, "_matrix_snapshot", matrix_snapshot),
        (ref_output, "_snapshot", snapshot), (ref_output, "_matrix_snapshot", matrix_snapshot),
        (ref_grouped, "_snapshot", snapshot),
        (ref_grouped, "_validated_snapshot", validated_snapshot),
    )
    originals = {}
    try:
        original_snapshot = ref_swa._snapshot
        original_encoded = ref_swa._encoded
        original_matrix_snapshot = ref_swa._matrix_snapshot
        original_validated = ref_swa._validated_snapshot
        for module, name, replacement in targets:
            key = (module, name)
            if key not in originals:
                originals[key] = getattr(module, name)
            setattr(module, name, replacement)
            patched.append(key)
        yield
    finally:
        for module, name in reversed(patched):
            setattr(module, name, originals[(module, name)])


def _oracle(payloads, sink_bits, wo_a, wo_b_codes, wo_b_scales, case, shape):
    """Evaluate the accepted composition reference once with bounded payload views."""
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    q_count = heads * head_dim
    middle = groups * o_rank
    matrices = {short: _matrix(payloads.matrices[short]) for short in front.MATRIX_ORDER}
    grouped = ref_grouped.Bf16GroupedMatrix(groups, o_rank, q_count // groups, wo_a)
    fp8 = ref_fp8.FP8Matrix(d, middle, wo_b_codes, wo_b_scales)
    try:
        with _bounded_reference():
            trace = ref_swa._evaluate(
                tuple(case.input_bf16), case.position, tuple(case.history_bf16),
                matrices["wq_a"], tuple(payloads.q_norm), matrices["wq_b"],
                matrices["wkv"], tuple(payloads.kv_norm), grouped, fp8,
                tuple(sink_bits), observe=True, shape=shape)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    output = {
        "hidden_bf16": tuple(trace.output.hidden_bf16),
        "current_kv_bf16": tuple(trace.output.current_kv_bf16),
    }
    for name in TRACE_FIELDS:
        output[name] = tuple(getattr(trace, name))
    return output


def _expectation_record(expectation):
    return {name: list(values) for name, values in expectation.items()}


def _expectation_from_record(record):
    if not isinstance(record, dict) or set(record) != (set(TRACE_FIELDS) | {
            "hidden_bf16", "current_kv_bf16"}):
        raise ConsumptionError("cache", "cached expectation has the wrong fields")
    return {name: tuple(record[name]) for name in record}


def _closure_sha(sources):
    payload = [[record["relative"], record["sha256"]] for record in sources]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _cache_identity(raw_payloads, sources, case, shape, converted_sha):
    return {
        "shape": list(shape), "position": case.position,
        "input_sha256": _sequence_sha(case.input_bf16),
        "history_sha256": _sequence_sha(case.history_bf16),
        "converted_wo_a_sha256": converted_sha,
        "tensors": {item["tensor"]: item["sha256"] for item in raw_payloads},
        "source_closure_sha256": _closure_sha(sources),
        "adapter": "tools/ckpt_swa_attention.py:bounded-reference-v1",
        "modules": IMPORT_MODULE_IDENTITIES,
    }


def _sequence_sha(values):
    return hashlib.sha256(b"".join(int(value).to_bytes(2, "little")
                                   for value in values)).hexdigest()


def _load_expectation(path, identity):
    try:
        with Path(path).open(encoding="utf-8") as source:
            record = json.load(source)
    except OSError as exc:
        raise ConsumptionError("io", f"cannot read expectation cache: {exc}") from None
    except (ValueError, TypeError) as exc:
        raise ConsumptionError("cache", f"invalid expectation cache: {exc}") from None
    if record.get("identity") != identity:
        raise ConsumptionError("cache", "expectation cache identity does not match this run")
    return _expectation_from_record(record.get("expectation"))


def _store_expectation(path, identity, expectation):
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as output:
            json.dump({"identity": identity,
                       "expectation": _expectation_record(expectation)},
                      output, sort_keys=True)
            output.write("\n")
        os.replace(temporary, target)
    except OSError as exc:
        raise ConsumptionError("io", f"cannot write expectation cache: {exc}") from None


def _path_hex(path):
    return os.fsencode(path).hex()


def _file_lines(paths):
    return [f"file {index} {_path_hex(path)}" for index, path in enumerate(paths)]


def build_conversion_request(descriptors, output, shape=MODEL_SHAPE, test_shape=False):
    return back.conversion_request(descriptors, output, _back_shape(shape), test_shape)


def _run_descriptors(descriptors, converted):
    by_name = _descriptor_map(descriptors)
    selected = [by_name[name] for name in TENSOR_ORDER
                if name not in (f"{PREFIX}.wo_a.weight", f"{PREFIX}.wo_a.scale")]
    selected.append(TensorDescriptor(
        f"{PREFIX}.wo_a.weight", str(Path(converted).absolute()), 0,
        os.path.getsize(converted), "BF16",
        by_name[f"{PREFIX}.wo_a.weight"].shape))
    return selected


def build_run_request(descriptors, converted, case, shape=MODEL_SHAPE, test_shape=False):
    d, r, heads, head_dim, groups, o_rank = _shape(shape)
    if len(case.input_bf16) != d:
        raise ConsumptionError("input", "input length does not equal D")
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
        "input " + " ".join(f"{value:04x}" for value in case.input_bf16),
        "history " + " ".join(f"{value:04x}" for value in case.history_bf16),
    ]
    by_name = {descriptor.name: descriptor for descriptor in selected}
    for name in TENSOR_ORDER:
        if name == f"{PREFIX}.wo_a.scale":
            continue
        descriptor = by_name[name]
        token = _DTYPE_TOKEN[descriptor.dtype]
        key = {
            f"{PREFIX}.wq_a.weight": "wq_a_weight",
            f"{PREFIX}.wq_a.scale": "wq_a_scale",
            f"{PREFIX}.wq_b.weight": "wq_b_weight",
            f"{PREFIX}.wq_b.scale": "wq_b_scale",
            f"{PREFIX}.wkv.weight": "wkv_weight",
            f"{PREFIX}.wkv.scale": "wkv_scale",
            f"{PREFIX}.q_norm.weight": "q_norm",
            f"{PREFIX}.kv_norm.weight": "kv_norm",
            SINK_TENSOR: "sink",
            f"{PREFIX}.wo_a.weight": "wo_a_bf16",
            f"{PREFIX}.wo_b.weight": "wo_b_weight",
            f"{PREFIX}.wo_b.scale": "wo_b_scale",
        }[name]
        lines.append(f"{key} {token} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    return "\n".join(lines) + "\n"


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
        if not tokens or any(not token or len(token) != width or not _HEX.fullmatch(token)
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


def _nan(value, width):
    if width == 32:
        return (value & 0x7FFFFFFF) > 0x7F800000
    if width == 16:
        return (value & 0x7FFF) > 0x7F80
    return False


def values_equal(want, got, width, context, allow_nan_class=False):
    limit = 1 << width
    if got is None or len(want) != len(got):
        raise ConsumptionError(
            "mismatch", f"{context}: length {None if got is None else len(got)} != {len(want)}")
    for index, (expected, actual) in enumerate(zip(want, got)):
        if not isinstance(actual, int) or isinstance(actual, bool) or not 0 <= actual < limit:
            raise ConsumptionError(
                "protocol", f"{context}[{index}]: {width}-bit value out of range: {actual!r}")
        if not 0 <= expected < limit:
            raise ConsumptionError(
                "mismatch", f"{context}[{index}]: expected value out of range: {expected!r}")
        if expected != actual and not (
                allow_nan_class and _nan(expected, width) and _nan(actual, width)):
            raise ConsumptionError(
                "mismatch", f"{context}[{index}]: expected {expected:#x}, got {actual:#x}")
    return len(want)


def _stage_record(expected, actual, width):
    return {"elements": len(expected),
            "expected_sha256": hashlib.sha256(
                front._codes_bytes(expected, width // 8)).hexdigest(),
            "actual_sha256": hashlib.sha256(
                front._codes_bytes(actual, width // 8)).hexdigest(),
            "pass": True}


def _finite_bf16(values, name):
    if any((value & 0x7F80) == 0x7F80 for value in values):
        raise ConsumptionError("mismatch", f"{name} contains nonfinite BF16")


def _reference_indices(expectation, case):
    """Reference indices are the expectation; the window formula only cross-checks."""
    values = tuple(expectation["indices"])
    formula = ([-1] * (case.slots - case.rows) + list(range(case.rows))
               if case.position else [0])
    if values != tuple(formula):
        raise ConsumptionError("mismatch", "reference indices differ from the window formula")
    return tuple(value & 0xFFFFFFFF for value in values)


def compare_case(fields, expectation, case, shape):
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"response fields {sorted(fields)} != {sorted(RESPONSE_WIDTHS)}")
    d, _, heads, head_dim, _, _ = _shape(shape)
    q_count = heads * head_dim
    expected_indices = _reference_indices(expectation, case)
    pairs = (
        ("hidden_bf16", "hidden_bf16", 16, True),
        ("current_kv_bf16", "current_kv_bf16", 16, False),
        ("trace_hidden_bf16", "hidden_bf16", 16, True),
        ("trace_current_kv_bf16", "current_kv_bf16", 16, False),
        ("projected_q_bf16", "projected_q_bf16", 16, False),
        ("projected_kv_bf16", "projected_kv_bf16", 16, False),
        ("rotated_q_bf16", "rotated_q_bf16", 16, False),
        ("rotated_kv_bf16", "rotated_kv_bf16", 16, False),
        ("kv_codes", "kv_codes", 8, False),
        ("kv_scales", "kv_scales", 8, False),
        ("window_bf16", "window_bf16", 16, False),
        ("indices", None, 32, False),
        ("attention_bf16", "attention_bf16", 16, False),
        ("inverse_bf16", "inverse_bf16", 16, False),
    )
    compared = 0
    stages = {}
    for actual_name, expected_name, width, allow_nan in pairs:
        want = expected_indices if expected_name is None else expectation[expected_name]
        got = fields.get(actual_name)
        compared += values_equal(want, got, width, actual_name, allow_nan)
        stages[actual_name] = _stage_record(want, got, width)
    _finite_bf16(fields["current_kv_bf16"], "current_kv_bf16")
    _finite_bf16(fields["trace_current_kv_bf16"], "trace_current_kv_bf16")
    for ordinary, traced, allow_nan in (
            ("hidden_bf16", "trace_hidden_bf16", True),
            ("current_kv_bf16", "trace_current_kv_bf16", False)):
        values_equal(fields[ordinary], fields[traced], 16, f"{ordinary} vs {traced}",
                     allow_nan)
        stages[f"{ordinary}_vs_{traced}"] = _stage_record(
            fields[ordinary], fields[traced], 16)
        compared += len(fields[ordinary])
    window = fields["window_bf16"]
    rows = case.rows
    if len(window) != rows * head_dim:
        raise ConsumptionError("mismatch", "window length does not equal n*L")
    if window[:case.history_rows * head_dim] != list(case.history_bf16):
        raise ConsumptionError("mismatch", "window does not preserve chronological history")
    if window[(rows - 1) * head_dim:] != fields["current_kv_bf16"]:
        raise ConsumptionError("mismatch", "window last row is not the current KV row")
    if len(fields["projected_q_bf16"]) != q_count or len(fields["attention_bf16"]) != q_count:
        raise ConsumptionError("mismatch", "attention-width field length does not equal A*L")
    return compared, stages


def _stat_identity(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "ctime_ns": info.st_ctime_ns, "ino": info.st_ino, "dev": info.st_dev}


def _file_identity(path):
    path = Path(path).absolute()
    return {"path": str(path), **_stat_identity(path),
            "sha256": bounded._file_sha256(path)}


def _header_identity(path):
    path = Path(path).absolute()
    info = _stat_identity(path)
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ConsumptionError("identity", f"short shard header: {path}")
        length = int.from_bytes(prefix, "little")
        if length > inv.MAX_HEADER_BYTES or 8 + length > info["size"]:
            raise ConsumptionError("identity", f"invalid shard header extent: {path}")
        header = prefix + source.read(length)
    if len(header) != 8 + length:
        raise ConsumptionError("identity", f"short shard header: {path}")
    return {"path": str(path), "header_length": length,
            "header_sha256": hashlib.sha256(header).hexdigest(), "stat": info}


def _verify_module_sources(sources):
    """The bytes imported by this process are still the source snapshot bytes."""
    by_relative = {record["relative"]: record["sha256"] for record in sources}
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        origin = Path(item["origin"]).resolve()
        try:
            relative = origin.relative_to(ROOT).as_posix()
        except ValueError:
            raise ConsumptionError("identity", f"module source is outside the repository: {name}")
        if by_relative.get(relative) != item["source_sha256"]:
            raise ConsumptionError(
                "identity", f"module source changed after import: {name} ({relative})")
    return len(IMPORT_MODULE_IDENTITIES)


def _checkpoint_metadata_identity(root, reference):
    root = Path(root).absolute()
    reference_root = Path(reference).absolute()
    index_path = root / inv.INDEX_NAME
    try:
        raw = _raw_binding_records(root)
        index = _file_identity(index_path)
        with index_path.open(encoding="utf-8") as source:
            parsed = json.load(source, object_pairs_hook=inv._reject_duplicates,
                               parse_constant=inv._reject_constant)
        weight_map = parsed.get("weight_map") if isinstance(parsed, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("identity", "checkpoint index weight_map is not an object")
        shard_names = set()
        for name in weight_map.values():
            if (not isinstance(name, str) or not name or Path(name).name != name
                    or name in (".", "..")):
                raise ConsumptionError("identity", "checkpoint index has an unsafe shard name")
            shard_names.add(name)
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, inv.CheckError) as exc:
        raise ConsumptionError("identity", f"cannot fingerprint checkpoint metadata: {exc}") from None
    return {
        "root": str(root), "revision": root.resolve().name,
        "index": index,
        "configs": [_file_identity(root / relative) for relative in inv.CONFIG_FILES],
        "reference": {"root": str(reference_root),
                      "configs": [_file_identity(reference_root / relative)
                                  for relative in inv.CONFIG_FILES]},
        "raw_bindings": {name: {"path": item.path, "offset": item.offset,
                                "length": item.length, "dtype": item.dtype,
                                "shape": list(item.shape)}
                         for name, item in raw.items()},
        "shards": [_header_identity(root / name) for name in sorted(shard_names)],
    }


def _identity(checkpoint, executables, reference):
    sources = _source_records()
    _verify_module_sources(sources)
    return {
        "git": bounded._source_identity(),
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
    if isinstance(error, back.EvidenceError) and error.report:
        process = error.report.get("process")
        if process is not None and process not in result.setdefault("processes", []):
            result["processes"].append(process)
        for key, value in error.report.items():
            if key != "process":
                result.setdefault("failure_evidence", {}).update({key: value})
    return result


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, test_shape=False, stage="formal",
        position=DEFAULT_POSITION, expectation_cache=None, progress=None):
    """Run the fixed-layer real-weight composition.

    `stage="formal"` is the only CLI mode and requires a committed clean
    checkout.  `stage="worktree"` is internal and explicitly non-formal; it
    reports `stage_worktree_nonformal` and never claims formal acceptance.
    One reference evaluation is shared by every executor and both formal
    outputs; `expectation_cache` optionally reuses it across calls.
    """
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    require_clean = stage == "formal"
    evidence_class = "formal_clean" if require_clean else "stage_worktree_nonformal"

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": "P0042", "pass": False, "evidence_class": evidence_class,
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
        snapshot = bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = tensor_descriptors(snapshot, shape)
        binding = verify_descriptors(snapshot, descriptors, shape)
        report.update({"checkpoint": str(snapshot.root), "revision": snapshot.revision,
                       "shape": {"d": shape[0], "r": shape[1], "a": shape[2],
                                 "l": shape[3], "g": shape[4], "o": shape[5]},
                       "tensor_count": len(descriptors), "binding": binding})
        note("binding", tensors=len(binding), sink=SINK_TENSOR)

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
        sink_bits, sink_payload = read_sink(_descriptor_map(descriptors)[SINK_TENSOR])
        raw_payloads = [descriptor_identity(item) for item in descriptors]
        raw_by_name = {item["tensor"]: item for item in raw_payloads}
        for read in payloads.reads:
            _check_read_identity(raw_by_name, read)
        if raw_by_name[SINK_TENSOR]["sha256"] != sink_payload["sha256"]:
            raise ConsumptionError("identity", "sink read differs from the raw payload")
        report.update({
            "sink": sink_payload,
            "input_recipe": _INPUT_RECIPE, "history_recipe": _HISTORY_RECIPE,
            "case": {"position": case.position, "history_rows": case.history_rows,
                     "rows": case.rows, "slots": case.slots,
                     "input": {"elements": len(case.input_bf16),
                               **_fingerprint(front._codes_bytes(case.input_bf16, 2))},
                     "history": {"elements": len(case.history_bf16),
                                 **_fingerprint(front._codes_bytes(case.history_bf16, 2))}},
            "raw_payloads": raw_payloads,
            "sources": start["sources"], "modules": start["modules"],
            "binaries": start["binaries"]})
        note("payload_read", tensors=len(raw_payloads))

        with tempfile.TemporaryDirectory(prefix="p0042-wo-a-") as directory:
            converted = Path(directory) / "wo_a.bf16"
            current_stage = "conversion_execute"
            request = build_conversion_request(descriptors, converted, shape, test_shape)
            try:
                response, convert_process = back._execute(executables[0], request, "convert")
            except back.EvidenceError as exc:
                if exc.report and "process" in exc.report:
                    report["processes"].append(exc.report["process"])
                raise
            report["processes"].append(convert_process)
            report["conversion_process"] = convert_process
            note("conversion_execute", returncode=convert_process["returncode"])

            current_stage = "conversion_protocol"
            try:
                converted_bytes = back.parse_conversion_response(response, "convert")
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail, {"process": convert_process}) from None
            if converted_bytes != os.path.getsize(converted):
                raise EvidenceError("protocol", "executor converted byte count mismatch",
                                    {"process": convert_process})
            current_stage = "conversion_compare"
            conversion = back.verify_conversion(descriptors, converted, _back_shape(shape))
            converted_start = _file_identity(converted)
            if converted_start["sha256"] != conversion["sha256"]:
                raise ConsumptionError("identity", "converted fingerprint differs from verification")
            report["converted"] = {"start": converted_start, "verification": conversion}
            note("conversion_compare", elements=conversion["elements"],
                 sha256=conversion["sha256"])

            current_stage = "oracle"
            identity = _cache_identity(raw_payloads, start["sources"], case, shape,
                                       converted_start["sha256"])
            wo_b = _descriptor_map(descriptors)[f"{PREFIX}.wo_b.weight"]
            wo_b_scale = _descriptor_map(descriptors)[f"{PREFIX}.wo_b.scale"]
            owner_b, codes_view = _mapped_view(wo_b)
            owner_scale, scales_view = _mapped_view(wo_b_scale)
            if owner_b.sha256 != raw_by_name[wo_b.name]["sha256"]:
                raise ConsumptionError("identity", "wo_b mmap view differs from the raw payload")
            if owner_scale.sha256 != raw_by_name[wo_b_scale.name]["sha256"]:
                raise ConsumptionError("identity", "wo_b scale view differs from the raw payload")
            owner_a = back.MappedU16(converted)
            try:
                if expectation_cache is not None and Path(expectation_cache).is_file():
                    expectation = _load_expectation(expectation_cache, identity)
                    report["oracle"] = {"source": "strict expectation cache",
                                        "identity": identity, "calls": 0,
                                        "reuse": "cache shared by every executor and both outputs"}
                    note("oracle_cache", elements=sum(len(v) for v in expectation.values()))
                else:
                    note("oracle_start", elements_estimate=len(case.input_bf16))
                    expectation = _oracle(payloads, sink_bits, owner_a, codes_view,
                                          scales_view, case, shape)
                    if expectation_cache is not None:
                        _store_expectation(expectation_cache, identity, expectation)
                    report["oracle"] = {
                        "source": "ref/swa_attention.py::_evaluate(observe=True)",
                        "identity": identity, "calls": 1,
                        "reuse": "same result shared by every executor and both outputs"}
                    note("oracle_done", elements=sum(len(v) for v in expectation.values()))
            finally:
                owner_a.close()
                owner_scale.close()
                owner_b.close()

            total = 0
            for executable in executables:
                record = {"path": str(executable),
                          "sha256": bounded._file_sha256(executable), "pass": False}
                report["executors"].append(record)
                current_stage = f"run_execute:{executable}"
                request = build_run_request(descriptors, converted, case, shape, test_shape)
                try:
                    response, process = back._execute(executable, request,
                                                      f"run {executable}")
                except back.EvidenceError as exc:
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
        end_raw = [descriptor_identity(item) for item in descriptors]
        _require_same_payloads(raw_payloads, end_raw)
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


def _fingerprint(data):
    return {"length": len(data), "sha256": hashlib.sha256(data).hexdigest()}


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
    print(f"P0042 phase={phase}" + (f" {fields}" if fields else ""),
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
            "plan": "P0042", "pass": False,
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
            failure = {"plan": "P0042", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0042 checkpoint {report['revision']}: {report['tensor_count']} tensors; "
          f"{len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
