#!/usr/bin/env python3
"""P0039 fixed-layer attention output-projection checkpoint parity.

The public CLI binds exactly the four raw `layers.0.attn.wo_a/wo_b` tensors at
the fixed model shape.  The first executor converts wo_a through the production
`dequantize_fp8_weights` API into a new temporary BF16 file.  Python then checks
every converted word against `ref/dequant.py` in 32-row bands before that exact
file is reused by ordinary/trace calls of every executor.  Raw checkpoint files
are never written.  Public snapshot evidence requires a clean git checkout;
private small shapes exist only for synthetic tests and cannot be selected by
CLI arguments.  Exit: 0 pass, 1 validation failure, 2 argument/I/O failure.
"""

import argparse
import base64
import hashlib
import json
import math
import mmap
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_EXTRA_SOURCE_RELATIVES = (
    "tools/ckpt_attention_output_projection.py",
    "tests/core/attention_output_projection_ckpt_exec.cpp",
)
_NEW_FRESH_MODULES = frozenset({
    "ref.attention_output_projection", "ref.bf16_grouped_linear", "ref.dequant",
})
_PRELOADED_NEW_MODULES = sorted(_NEW_FRESH_MODULES & frozenset(sys.modules))
if _PRELOADED_NEW_MODULES:
    raise RuntimeError(
        "required output-projection oracle modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_NEW_MODULES))
_EXTRA_IMPORT_FINGERPRINTS = {
    str((ROOT / relative).resolve()): hashlib.sha256(
        (ROOT / relative).read_bytes()).hexdigest()
    for relative in _EXTRA_SOURCE_RELATIVES
}

# Import the accepted P0038 loader/identity implementation rather than copying it.
from tools import ckpt_attention_projection as base  # noqa: E402
from ref import attention_output_projection as ref_output  # noqa: E402
from ref import bf16_grouped_linear as ref_bf16_grouped  # noqa: E402
from ref import dequant as ref_dequant  # noqa: E402
from ref import fp8_linear as ref_fp8_linear  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.dequant import Tensor as DequantTensor  # noqa: E402
from ref.dequant import dequantize_fp8_weights  # noqa: E402
from ref.fp8_linear import FP8Matrix  # noqa: E402

ConsumptionError = base.ConsumptionError
PREFIX = "layers.0.attn"
TENSOR_ORDER = tuple(f"{PREFIX}.{short}.{part}"
                     for short in ("wo_a", "wo_b")
                     for part in ("weight", "scale"))
MODEL_SHAPE = (5120, 8, 1024, 4096)  # D,G,N,K; M=G*N.
BLOCK = 32
EXECUTOR_TIMEOUT = 24 * 60 * 60
INPUT_RECIPE = {
    "case": "mixed",
    "recipe": "i=0..G*K-1; group=i//K; sign=(i%5==0); "
              "exponent=120+(group+i//32)%8; fraction=(43*i+17*group+9)%128",
    "encoding": "finite BF16 raw uint16; little-endian fingerprint",
}
RESPONSE_WIDTHS = {
    "output_bf16": 4,
    "trace_output_bf16": 4,
    "wo_a_accumulator_bits": 8,
    "wo_a_bf16": 4,
    "wo_b_codes": 2,
    "wo_b_scales": 2,
}
_HEX = re.compile(r"^[0-9a-f]+$")
_NEW_MODULES = (ref_output, ref_bf16_grouped, ref_dequant)
IMPORT_SOURCE_FINGERPRINTS = dict(base.IMPORT_SOURCE_FINGERPRINTS)
IMPORT_SOURCE_FINGERPRINTS.update(_EXTRA_IMPORT_FINGERPRINTS)
IMPORT_MODULE_IDENTITIES = dict(base.IMPORT_MODULE_IDENTITIES)
for _module in _NEW_MODULES:
    _path = Path(_module.__file__).resolve()
    _loaded = base.IMPORT_SOURCE_FINGERPRINTS.get(str(_path))
    if _loaded is None:
        raise RuntimeError(f"new oracle source is outside captured closure: {_path}")
    IMPORT_MODULE_IDENTITIES[_module.__name__] = {
        "origin": str(_path), "source_sha256": _loaded,
        "preloaded_before_import": False,
    }
del _module, _path, _loaded


class EvidenceError(ConsumptionError):
    """Failure carrying a serializable partial report and complete process records."""

    def __init__(self, code, detail, report=None):
        super().__init__(code, detail)
        self.report = report


@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    path: str
    offset: int
    length: int
    dtype: str
    shape: tuple


class MappedU16(Sequence):
    """Read-only little-endian uint16 sequence retaining an mmap owner."""

    def __init__(self, path):
        self.path = str(Path(path).absolute())
        self._file = open(self.path, "rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._map) % 2:
            self.close()
            raise ConsumptionError("conversion", "converted BF16 file has odd byte length")

    def __len__(self):
        return len(self._map) // 2

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                raw = self._map[2 * start:2 * stop]
                return tuple(int.from_bytes(raw[pos:pos + 2], "little")
                             for pos in range(0, len(raw), 2))
            return tuple(self[pos] for pos in range(start, stop, step))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = 2 * index
        return self._map[start] | (self._map[start + 1] << 8)

    def close(self):
        mapping = getattr(self, "_map", None)
        if mapping is not None:
            mapping.close()
            self._map = None
        source = getattr(self, "_file", None)
        if source is not None:
            source.close()
            self._file = None


class _ReferenceAdapter:
    """Keep independently validated mmap/bytes payloads out of giant Python tuples."""

    def __init__(self, wo_a, wo_b):
        self.wo_a, self.wo_b = wo_a, wo_b
        self.saved = None

    def __enter__(self):
        self.saved = (ref_output._validate_matrix, ref_output._snapshot,
                      ref_output._matrix_snapshot, ref_fp8_linear._inputs)

        def grouped(matrix):
            if matrix is not self.wo_a:
                raise ValueError("unexpected wo_a descriptor")
            return matrix

        def fp8_snapshot(n, k, codes, scales):
            if n != self.wo_b.n or k != self.wo_b.k:
                raise ValueError("unexpected wo_b shape")
            return FP8Matrix(n, k, codes, scales)

        def fp8_inputs(input_bf16, matrix):
            if matrix.n != self.wo_b.n or matrix.k != self.wo_b.k:
                raise ValueError("unexpected wo_b descriptor")
            values = tuple(input_bf16)
            if len(values) != matrix.k or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    or not 0 <= value <= 0xFFFF or (value & 0x7F80) == 0x7F80
                    for value in values):
                raise ValueError("invalid wo_b BF16 input")
            return values, matrix

        def stable_snapshot(values, name, expected_length, prechecked_length):
            if values is self.wo_b.w_codes or values is self.wo_b.scale_b:
                if len(values) != expected_length or len(values) != prechecked_length:
                    raise ValueError(f"{name} length changed")
                return values
            return self.saved[1](values, name, expected_length, prechecked_length)

        ref_output._validate_matrix = grouped
        ref_output._snapshot = stable_snapshot
        ref_output._matrix_snapshot = fp8_snapshot
        ref_fp8_linear._inputs = fp8_inputs
        return self

    def __exit__(self, *_):
        (ref_output._validate_matrix, ref_output._snapshot,
         ref_output._matrix_snapshot, ref_fp8_linear._inputs) = self.saved


def _shape(shape):
    try:
        d, g, n, k = tuple(shape)
    except (TypeError, ValueError) as exc:
        raise ConsumptionError("structure", "shape must be D,G,N,K") from exc
    for value in (d, g, n, k):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError("structure", f"invalid dimension {value!r}")
    middle = g * n
    if d % BLOCK or middle % BLOCK or k % BLOCK:
        raise ConsumptionError("structure", "D, G*N and K must be multiples of 32")
    return d, g, n, k, middle


def expected_layout(shape=MODEL_SHAPE):
    d, _, _, k, middle = _shape(shape)
    return {
        f"{PREFIX}.wo_a.weight": ("bfloat16", (middle, k), "F8_E4M3"),
        f"{PREFIX}.wo_a.scale": (None, (middle // BLOCK, k // BLOCK), "F8_E8M0"),
        f"{PREFIX}.wo_b.weight": ("float8_e4m3fn", (d, middle), "F8_E4M3"),
        f"{PREFIX}.wo_b.scale": ("float8_e8m0fnu",
                                  (d // BLOCK, middle // BLOCK), "F8_E8M0"),
    }


def tensor_descriptors(snapshot, shape=MODEL_SHAPE):
    descriptors = []
    for name, (runtime, wanted_shape, storage) in expected_layout(shape).items():
        expected = snapshot.expected.get(name)
        actual = snapshot.tensors.get(name)
        if expected is None or actual is None:
            raise ConsumptionError("matrix", f"{name}: missing expectation or observed tensor")
        shard, entry = actual
        if (expected.name != name or expected.runtime != runtime
                or tuple(expected.shape) != wanted_shape or expected.storage != (storage,)):
            raise ConsumptionError("structure", f"{name}: independent expectation mismatch")
        base.bounded._checked(base.inv.compare({name: expected}, {name: actual})[0])
        if (entry.name != name or entry.dtype != storage or tuple(entry.shape) != wanted_shape):
            raise ConsumptionError("matrix", f"{name}: wrong name, dtype, or shape")
        length = entry.end - entry.begin
        wanted_length = 1
        for extent in wanted_shape:
            wanted_length *= extent
        if length != wanted_length:
            raise ConsumptionError("row_layout", f"{name}: byte length {length} != {wanted_length}")
        descriptors.append(TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            length, entry.dtype, tuple(entry.shape)))
    if tuple(item.name for item in descriptors) != TENSOR_ORDER:
        raise ConsumptionError("descriptor", "tensor order mismatch")
    return tuple(descriptors)


def _raw_binding_records(snapshot):
    """Re-read index and shard headers without using inventory selector results."""
    root = Path(snapshot.root).absolute()
    try:
        with (root / base.inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=base.inv._reject_duplicates,
                              parse_constant=base.inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("descriptor", "raw index weight_map is not an object")
        records = {}
        for name in TENSOR_ORDER:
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
                    raise ConsumptionError("descriptor", f"short raw header prefix: {path}")
                header_length = int.from_bytes(prefix, "little")
                if header_length > base.inv.MAX_HEADER_BYTES:
                    raise ConsumptionError("descriptor", f"raw header too large: {path}")
                raw = source.read(header_length)
                if len(raw) != header_length:
                    raise ConsumptionError("descriptor", f"short raw header: {path}")
            header = json.loads(raw.decode("utf-8"),
                                object_pairs_hook=base.inv._reject_duplicates,
                                parse_constant=base.inv._reject_constant)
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
                name, str(path), 8 + header_length + offsets[0],
                offsets[1] - offsets[0], dtype, tuple(tensor_shape))
        return records
    except ConsumptionError:
        raise
    except (OSError, UnicodeError, ValueError, TypeError, KeyError,
            base.inv.CheckError) as exc:
        raise ConsumptionError("descriptor", f"raw metadata parse failed: {exc}") from None


def verify_descriptors(snapshot, descriptors, shape=MODEL_SHAPE):
    by_name = _descriptor_map(descriptors)
    if tuple(descriptor.name for descriptor in descriptors) != TENSOR_ORDER:
        raise ConsumptionError("descriptor", "descriptor order or names differ")
    raw = _raw_binding_records(snapshot)
    layout = expected_layout(shape)
    records = []
    for name in TENSOR_ORDER:
        descriptor = by_name[name]
        parsed = raw[name]
        _, wanted_shape, wanted_dtype = layout[name]
        wanted_length = math.prod(wanted_shape)
        if (parsed.dtype != wanted_dtype or parsed.shape != wanted_shape
                or parsed.length != wanted_length):
            raise ConsumptionError(
                "descriptor", f"{name}: raw header dtype/shape/length mismatch")
        if descriptor != parsed:
            raise ConsumptionError(
                "descriptor", f"{name}: bound path/offset/length/metadata differs from raw header")
        records.append({"tensor": name, "path": parsed.path,
                        "offset": parsed.offset, "length": parsed.length,
                        "dtype": parsed.dtype, "shape": list(parsed.shape),
                        "source": "independent raw index and safetensors header parse",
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


def input_case(shape=MODEL_SHAPE):
    _, g, _, k, _ = _shape(shape)
    values = tuple((int(index % 5 == 0) << 15)
                   | ((120 + ((index // k) + index // 32) % 8) << 7)
                   | ((43 * index + 17 * (index // k) + 9) % 128)
                   for index in range(g * k))
    return values


def _path_hex(path):
    return os.fsencode(path).hex()


def _file_lines(paths):
    return [f"file {index} {_path_hex(path)}" for index, path in enumerate(paths)]


def conversion_request(descriptors, output, shape=MODEL_SHAPE, test_shape=False):
    _, _, _, k, middle = _shape(shape)
    by_name = _descriptor_map(descriptors)
    selected = [by_name[f"{PREFIX}.wo_a.{part}"] for part in ("weight", "scale")]
    paths = []
    for descriptor in selected:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    lines = [f"head op=convert rows={middle} cols={k} test={int(test_shape)}",
             *_file_lines(paths)]
    for descriptor, key, dtype in zip(selected, ("wo_a_weight", "wo_a_scale"),
                                      ("f8_e4m3", "f8_e8m0")):
        lines.append(f"{key} {dtype} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    lines.append(f"output {_path_hex(str(Path(output).absolute()))}")
    return "\n".join(lines) + "\n"


def run_request(descriptors, converted, input_bf16, shape=MODEL_SHAPE, test_shape=False):
    d, g, n, k, _ = _shape(shape)
    if len(input_bf16) != g * k:
        raise ConsumptionError("input", "input length does not equal G*K")
    by_name = _descriptor_map(descriptors)
    raw = [by_name[f"{PREFIX}.wo_b.{part}"] for part in ("weight", "scale")]
    paths = [str(Path(converted).absolute())]
    for descriptor in raw:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    lines = [f"head op=run d={d} g={g} n={n} k={k} trace=1 test={int(test_shape)}",
             *_file_lines(paths),
             "input " + " ".join(f"{value:04x}" for value in input_bf16),
             f"wo_a_bf16 bf16 0 0 {os.path.getsize(converted)}"]
    for descriptor, key, dtype in zip(raw, ("wo_b_weight", "wo_b_scale"),
                                      ("f8_e4m3", "f8_e8m0")):
        lines.append(f"{key} {dtype} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    return "\n".join(lines) + "\n"


def _captured_output(value):
    """Return JSON-safe text, preserving undecodable bytes in an adjacent encoding record."""
    if value is None:
        return "", None
    if isinstance(value, str):
        return value, None
    raw = bytes(value)
    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), {
            "encoding": "base64", "data": base64.b64encode(raw).decode("ascii")}


def _execute(executable, request, context):
    record = {"context": context, "path": str(executable), "returncode": None,
              "stdout": "", "stderr": "", "completed": False}
    try:
        proc = subprocess.run([str(executable)], input=request, capture_output=True,
                              text=True, timeout=EXECUTOR_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        stdout, stdout_bytes = _captured_output(exc.stdout)
        stderr, stderr_bytes = _captured_output(exc.stderr)
        record.update({"stdout": stdout, "stderr": stderr, "failure": "timeout"})
        if stdout_bytes is not None:
            record["stdout_bytes"] = stdout_bytes
        if stderr_bytes is not None:
            record["stderr_bytes"] = stderr_bytes
        raise EvidenceError("executor", f"{context}: timed out", {"process": record}) from None
    except OSError as exc:
        record.update({"stderr": str(exc), "failure": "launch"})
        raise EvidenceError("executor", f"{context}: {exc}", {"process": record}) from None
    record.update({"returncode": proc.returncode, "stdout": proc.stdout,
                   "stderr": proc.stderr, "completed": True})
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError(
            "executor", f"{context}: executor exited {proc.returncode}", {"process": record})
    lines = proc.stdout.splitlines()
    if len(lines) != 1:
        record["failure"] = "response_lines"
        raise EvidenceError(
            "protocol", f"{context}: expected one stdout line, got {len(lines)}",
            {"process": record})
    return lines[0], record


def parse_conversion_response(response, context):
    if response.startswith("err "):
        kind = next((token[5:] for token in response.split() if token.startswith("kind=")),
                    "executor")
        raise ConsumptionError(kind, f"{context}: {response}")
    match = re.fullmatch(r"ok ; converted_bytes=([1-9][0-9]*)", response)
    if match is None:
        raise ConsumptionError("protocol", f"{context}: malformed conversion response")
    return int(match.group(1))


def parse_response(response, context):
    if response.startswith("err "):
        kind = next((token[5:] for token in response.split() if token.startswith("kind=")),
                    "executor")
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok ; "):
        raise ConsumptionError("protocol", f"{context}: unexpected response")
    fields = {}
    for chunk in response[len("ok ; "):].split(" ; "):
        if chunk.count("=") != 1 or chunk != chunk.strip():
            raise ConsumptionError("protocol", f"{context}: malformed field")
        name, encoded = chunk.split("=", 1)
        if name not in RESPONSE_WIDTHS or name in fields:
            raise ConsumptionError("protocol", f"{context}: unexpected/duplicate field {name}")
        width = RESPONSE_WIDTHS[name]
        tokens = encoded.split(" ")
        if not tokens or any(len(token) != width or not _HEX.fullmatch(token)
                             for token in tokens):
            raise ConsumptionError("protocol", f"{context}: invalid {name} encoding")
        fields[name] = tuple(int(token, 16) for token in tokens)
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError("protocol", f"{context}: incomplete response")
    return fields


def _file_identity(path):
    path = Path(path).absolute()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ino": stat.st_ino, "dev": stat.st_dev,
            "sha256": base.bounded._file_sha256(path)}


def verify_conversion(descriptors, converted, shape=MODEL_SHAPE):
    """Stream all wo_a blocks through the independent Python dequant reference."""
    _, _, _, k, middle = _shape(shape)
    by_name = _descriptor_map(descriptors)
    weight = by_name[f"{PREFIX}.wo_a.weight"]
    scale = by_name[f"{PREFIX}.wo_a.scale"]
    expected_bytes = middle * k * 2
    if os.path.getsize(converted) != expected_bytes:
        raise ConsumptionError("conversion", "converted payload byte length mismatch")
    digest = hashlib.sha256()
    comparisons = 0
    try:
        weight_fd = os.open(weight.path, os.O_RDONLY)
        scale_fd = os.open(scale.path, os.O_RDONLY)
        converted_fd = os.open(converted, os.O_RDONLY)
        try:
            scale_cols = k // BLOCK
            for row in range(0, middle, BLOCK):
                weight_raw = os.pread(weight_fd, BLOCK * k, weight.offset + row * k)
                scale_raw = os.pread(scale_fd, scale_cols,
                                     scale.offset + (row // BLOCK) * scale_cols)
                actual = os.pread(converted_fd, 2 * BLOCK * k, 2 * row * k)
                if (len(weight_raw), len(scale_raw), len(actual)) != (
                        BLOCK * k, scale_cols, 2 * BLOCK * k):
                    raise ConsumptionError("short_read", f"wo_a conversion band row={row}")
                try:
                    expected = dequantize_fp8_weights(
                        DequantTensor(weight_raw, (BLOCK, k)),
                        DequantTensor(scale_raw, (1, scale_cols)), output="bf16").data
                except (TypeError, ValueError, ArithmeticError) as exc:
                    raise ConsumptionError("oracle", f"wo_a conversion row={row}: {exc}") from None
                for index, value in enumerate(expected):
                    offset = 2 * index
                    got = actual[offset] | (actual[offset + 1] << 8)
                    if value != got:
                        raise ConsumptionError(
                            "conversion_mismatch", f"wo_a row={row + index // k} "
                                                   f"col={index % k}: {value:#06x} != {got:#06x}")
                comparisons += len(expected)
                digest.update(actual)
        finally:
            os.close(weight_fd)
            os.close(scale_fd)
            os.close(converted_fd)
    except ConsumptionError:
        raise
    except OSError as exc:
        raise ConsumptionError("io", f"conversion verification: {exc}") from None
    return {"elements": comparisons, "bytes": expected_bytes,
            "sha256": digest.hexdigest(), "pass": True,
            "reference": "ref/dequant.py::dequantize_fp8_weights(output='bf16')",
            "bands": middle // BLOCK, "block": BLOCK}


def _mapped_bytes(descriptor, mappings):
    path = str(Path(descriptor.path).absolute())
    owner = mappings.get(path)
    if owner is None:
        source = open(path, "rb")
        mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        mappings[path] = (source, mapping)
    else:
        _, mapping = owner
    view = memoryview(mapping)[descriptor.offset:descriptor.offset + descriptor.length]
    if len(view) != descriptor.length:
        raise ConsumptionError("short_read", f"{descriptor.name}: mapped interval is short")
    return view


def oracle(descriptors, converted, input_bf16, shape=MODEL_SHAPE):
    """Evaluate the accepted composition reference once with memory-bounded payload views."""
    d, g, n, k, middle = _shape(shape)
    by_name = _descriptor_map(descriptors)
    weight = by_name[f"{PREFIX}.wo_b.weight"]
    scale = by_name[f"{PREFIX}.wo_b.scale"]
    wo_a = MappedU16(converted)
    mappings = {}
    views = []
    try:
        if len(wo_a) != middle * k:
            raise ConsumptionError("conversion", "converted wo_a element count mismatch")
        wo_a_matrix = Bf16GroupedMatrix(g, n, k, wo_a)
        views = [_mapped_bytes(weight, mappings), _mapped_bytes(scale, mappings)]
        wo_b = FP8Matrix(d, middle, views[0], views[1])
        try:
            # The private reference shape is A,L,G,R,D; A=G and L=K derive the
            # exact grouped width K without inventing a second shape convention.
            with _ReferenceAdapter(wo_a_matrix, wo_b):
                result = ref_output._evaluate(
                    tuple(input_bf16), wo_a_matrix, wo_b, observe=True,
                    shape=(g, k, g, n, d))
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ConsumptionError("oracle", str(exc)) from None
        return {
            "output_bf16": tuple(result.output_bf16),
            "trace_output_bf16": tuple(result.output_bf16),
            "wo_a_accumulator_bits": tuple(result.wo_a_accumulator_bits),
            "wo_a_bf16": tuple(result.wo_a_bf16),
            "wo_b_codes": tuple(result.wo_b_codes),
            "wo_b_scales": tuple(result.wo_b_scales),
        }
    finally:
        for view in views:
            view.release()
        for source, mapping in mappings.values():
            mapping.close()
            source.close()
        wo_a.close()


def compare(fields, expected):
    lengths = {}
    total = 0
    for name, width in (("output_bf16", 16), ("trace_output_bf16", 16),
                        ("wo_a_accumulator_bits", 32), ("wo_a_bf16", 16),
                        ("wo_b_codes", 8), ("wo_b_scales", 8)):
        want, got = expected[name], fields.get(name)
        base.values_equal(want, got, width, name)
        lengths[name] = {"elements": len(want),
                         "expected_sha256": hashlib.sha256(base._codes_bytes(want, width // 8)).hexdigest(),
                         "actual_sha256": hashlib.sha256(base._codes_bytes(got, width // 8)).hexdigest(),
                         "pass": True}
        total += len(want)
    base.values_equal(fields["output_bf16"], fields["trace_output_bf16"], 16,
                      "ordinary vs trace")
    return total, lengths


def _source_records(root=ROOT, import_fingerprints=None):
    """Bind current disk bytes to the source bytes captured before oracle imports."""
    root = Path(root).resolve()
    fingerprints = IMPORT_SOURCE_FINGERPRINTS if import_fingerprints is None else import_fingerprints
    relatives = tuple(dict.fromkeys(base.SOURCE_CLOSURE + _EXTRA_SOURCE_RELATIVES))
    records = []
    for relative in relatives:
        path = (root / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source missing: {relative}")
        sha256 = base.bounded._file_sha256(path)
        loaded = fingerprints.get(str(path))
        if loaded is None:
            raise ConsumptionError("identity", f"source was not captured before import: {relative}")
        if loaded != sha256:
            raise ConsumptionError("identity", f"loaded source changed after import: {relative}")
        records.append({"relative": relative, "path": str(path), "sha256": sha256,
                        "loaded_sha256": loaded})
    return records


def _identity(snapshot, descriptors, executables, reference):
    return {"git": base.bounded._source_identity(), "sources": _source_records(),
            "modules": IMPORT_MODULE_IDENTITIES,
            "import_window": {"preloaded_new_modules": _PRELOADED_NEW_MODULES,
                              "fresh_process_required": True},
            "binaries": [_file_identity(executable) for executable in executables],
            "checkpoint": base._checkpoint_identity(snapshot, descriptors, reference)}


def _check_git_window(initial, current, point, require_clean):
    if point == "start" and initial != current:
        raise ConsumptionError(
            "identity", "git identity changed between initial and start snapshots")
    if require_clean and current["dirty"]:
        raise ConsumptionError("dirty", f"evidence {point} snapshot is dirty")


def _failure_report(report, error, stage):
    result = dict(report)
    result.update({"pass": False, "failure": {"code": error.code,
                                               "detail": error.detail,
                                               "stage": stage}})
    if isinstance(error, EvidenceError) and error.report:
        evidence = dict(error.report)
        process = evidence.pop("process", None)
        if process is not None and process not in result.setdefault("processes", []):
            result["processes"].append(process)
        if evidence:
            result.setdefault("failure_evidence", {}).update(evidence)
    return result


def run(checkpoint, executables, reference=base.inv.DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, test_shape=False):
    report = {"plan": "P0039", "pass": False, "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(), "machine": platform.machine(),
                              "python": platform.python_version(), "byteorder": sys.byteorder}}
    stage = "arguments"
    try:
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(executable).absolute() for executable in executables]
        if not executables:
            raise ConsumptionError("argument", "at least one --exe is required")
        if any(not executable.is_file() for executable in executables):
            raise ConsumptionError("io", "executor is not a file")
        initial_git = base.bounded._source_identity()
        report["initial_git"] = initial_git
        if not test_shape and initial_git["dirty"]:
            raise ConsumptionError(
                "dirty", "real checkpoint evidence requires a committed clean checkout")

        stage = "checkpoint_inspection"
        snapshot = base.bounded.inspect_checkpoint(checkpoint, reference)
        descriptors = tensor_descriptors(snapshot, shape)
        binding = verify_descriptors(snapshot, descriptors, shape)
        report.update({"checkpoint": str(snapshot.root), "revision": snapshot.revision,
                       "shape": {"d": shape[0], "g": shape[1], "n": shape[2], "k": shape[3]},
                       "binding": binding})
        stage = "identity_start"
        start = _identity(snapshot, descriptors, executables, reference)
        report["evidence_window"] = {"stable": False, "start": start}
        _check_git_window(initial_git, start["git"], "start", not test_shape)
        raw = [descriptor_identity(descriptor) for descriptor in descriptors]
        bits = input_case(shape)
        report.update({"raw_payloads": raw,
                       "input_recipe": INPUT_RECIPE,
                       "input": {"elements": len(bits),
                                 "sha256": hashlib.sha256(
                                     base._codes_bytes(bits, 2)).hexdigest()},
                       "storage": {
                           f"{PREFIX}.wo_a.weight": {
                               "runtime": "bfloat16", "storage": "F8_E4M3"},
                           f"{PREFIX}.wo_a.scale": {
                               "runtime": None, "storage": "F8_E8M0"}},
                       "sources": start["sources"], "modules": start["modules"],
                       "binaries": start["binaries"]})

        with tempfile.TemporaryDirectory(prefix="p0039-wo-a-") as directory:
            converted = Path(directory) / "wo_a.bf16"
            stage = "conversion_execute"
            request = conversion_request(descriptors, converted, shape, test_shape)
            try:
                response, convert_process = _execute(
                    executables[0], request, "convert")
            except EvidenceError as exc:
                if exc.report and "process" in exc.report:
                    report["processes"].append(exc.report["process"])
                raise
            report["processes"].append(convert_process)
            report["conversion_process"] = convert_process
            stage = "conversion_protocol"
            try:
                converted_bytes = parse_conversion_response(response, "convert")
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail,
                                    {"process": convert_process}) from None
            if converted_bytes != os.path.getsize(converted):
                raise EvidenceError(
                    "protocol", "executor converted byte count mismatch",
                    {"process": convert_process})
            stage = "conversion_compare"
            conversion = verify_conversion(descriptors, converted, shape)
            converted_start = _file_identity(converted)
            if converted_start["sha256"] != conversion["sha256"]:
                raise ConsumptionError(
                    "identity", "converted fingerprint differs from verification")
            report["converted"] = {"start": converted_start,
                                   "verification": conversion}
            stage = "oracle"
            expected = oracle(descriptors, converted, bits, shape)
            report["oracle"] = {
                "source": "ref/attention_output_projection.py::_evaluate(observe=True)",
                "calls": 1, "reuse": "same checked converted payload and one result"}
            total = 0
            for executable in executables:
                record = {"path": str(executable),
                          "sha256": base.bounded._file_sha256(executable),
                          "pass": False}
                report["executors"].append(record)
                stage = f"run_execute:{executable}"
                request = run_request(descriptors, converted, bits, shape, test_shape)
                try:
                    response, process = _execute(executable, request, f"run {executable}")
                except EvidenceError as exc:
                    if exc.report and "process" in exc.report:
                        process = exc.report["process"]
                        record["process"] = process
                        report["processes"].append(process)
                    raise
                record["process"] = process
                report["processes"].append(process)
                stage = f"run_protocol:{executable}"
                try:
                    fields = parse_response(response, f"run {executable}")
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                stage = f"run_compare:{executable}"
                try:
                    comparisons, stages = compare(fields, expected)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail,
                                        {"process": process}) from None
                total += comparisons
                record.update({"stages": stages, "comparisons": comparisons,
                               "pass": True})
            converted_end = _file_identity(converted)
            report["converted"]["end"] = converted_end
            if converted_start != converted_end:
                raise ConsumptionError(
                    "identity", "converted payload drifted during verification")

        stage = "identity_end"
        end = _identity(snapshot, descriptors, executables, reference)
        report["evidence_window"]["end"] = end
        _check_git_window(initial_git, end["git"], "end", not test_shape)
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        report.update({"pass": True, **start["git"],
                       "comparisons": {"total": total}, "command": command})
        report["evidence_window"]["stable"] = True
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail,
                            _failure_report(report, exc, stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc),
                            _failure_report(report, wrapped, stage)) from None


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--reference", default=base.inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = _validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference)
        report["command"] += ["--json", str(target)]
        _write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0039", "pass": False,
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
                print(f"RESULT FAIL {exc}; report write failed: {write_error}",
                      file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty") else 1
    except OSError as exc:
        if target is not None:
            failure = {"plan": "P0039", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0039 checkpoint {report['revision']}: {len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
