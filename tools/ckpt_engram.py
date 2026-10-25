#!/usr/bin/env python3
"""P0045 fixed layers.1 Engram checkpoint parity.

The CLI binds only the six `layers.1.engram` tensors needed by one explicit
single-token consumption: `embed.weight`, `embed.scale`, `wkv.weight`,
`wkv.scale`, `q_weight` and `k_weight`.  It reads exactly the selected
`embed.weight` row (`J` bytes) and the same-row `embed.scale` row (`J/32`
bytes) for every explicit hash id, in caller order and including repeats; the
full table is never mapped or traversed.  `wkv`, `q_weight` and `k_weight` are
read through exact bounded intervals only.

One artificial finite residual, explicit hash ids and matching selected rows
enter `ref/engram.py` once.  That reference result is shared by the ordinary and
trace outputs of every `--exe`.  Public snapshot evidence requires a committed
clean checkout.  `stage="worktree"` and `test_shape=True` are internal,
explicitly non-formal modes; they can never report `formal_clean`.  Exit: 0
pass, 1 validation/parity failure, 2 argument, I/O, dirty-checkout, or identity
failure; never skip.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import json
import mmap
import os
import platform
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The complete mathematical/source closure is fingerprinted before any
# reference or loader module is imported.  A preloaded helper would otherwise
# be able to supply code that differs from the bytes bound below.
_SOURCE_GLOBS = (
    ("include/df", ("*.h",)),
    ("ref", ("*.py",)),
    ("src/attn", ("*.cpp", "*.h")),
    ("src/core", ("*.cpp", "*.h")),
    ("src/quant", ("*.cpp", "*.h")),
)
_SOURCE_EXPLICIT = (
    "VERSION",
    "tools/ckpt_engram.py",
    "tools/ckpt_expert.py",
    "tools/ckpt_inventory.py",
    "tests/attn/engram_ckpt_exec.cpp",
    "tests/attn/engram_ckpt_support.h",
    "tests/core/ckpt_exec_support.h",
    "tests/tools/test_ckpt_engram.py",
)
_REQUIRED_FRESH_MODULES = frozenset({
    "ref.engram", "ref.dequant", "ref.fp8_linear", "ref.fp8_compute",
    "ref.act_quant", "ref.compute", "ref.formats", "ref.mhc", "ref.router",
    "ref.shared_expert", "ref.expert", "ref._sparse_attention_math",
    "tools.ckpt_expert", "tools.ckpt_inventory",
})


def _collect_source_paths():
    paths = set()
    for relative, patterns in _SOURCE_GLOBS:
        directory = ROOT / relative
        if not directory.is_dir():
            raise RuntimeError(f"required source directory is missing: {relative}")
        for pattern in patterns:
            paths.update(path.resolve() for path in directory.rglob(pattern)
                         if path.is_file())
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise RuntimeError(f"required source file is missing: {relative}")
        paths.add(path)
    return tuple(sorted(paths, key=str))


_PRELOADED_MODULES = frozenset(sys.modules)
_SOURCE_PATHS = _collect_source_paths()
_DISK_BEFORE_IMPORT = {
    path: hashlib.sha256(path.read_bytes()).hexdigest() for path in _SOURCE_PATHS}
_PRELOADED_REQUIRED = sorted(_REQUIRED_FRESH_MODULES & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required Engram modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))


def _module_name(relative):
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


_MODULE_PATHS = {}
for _path in _SOURCE_PATHS:
    if _path.suffix != ".py":
        continue
    _relative = _path.relative_to(ROOT)
    _name = _module_name(_relative)
    if _name in _MODULE_PATHS and _MODULE_PATHS[_name] != _path:
        raise RuntimeError(f"duplicate source module name: {_name}")
    _MODULE_PATHS[_name] = _path
    # ckpt_expert puts tests/quant on sys.path before importing its helpers.
    if _relative.parts[:2] == ("tests", "quant") and _relative.name != "__init__.py":
        _MODULE_PATHS.setdefault(_path.stem, _path)


class _SourceOnlyLoader(importlib.abc.Loader):
    """Compile repository source directly; never consult a timestamp pyc."""

    def __init__(self, fullname, path):
        self.fullname = fullname
        self.path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = self.path.read_bytes()
        if hashlib.sha256(source).hexdigest() != _DISK_BEFORE_IMPORT[self.path]:
            raise RuntimeError(f"source bytes changed before execution: {self.path}")
        code = compile(source, str(self.path), "exec", dont_inherit=True)
        module.__file__ = str(self.path)
        module.__loader__ = self
        exec(code, module.__dict__)


class _SourceOnlyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        file = _MODULE_PATHS.get(fullname)
        if file is None:
            return None
        is_package = file.name == "__init__.py"
        spec = importlib.machinery.ModuleSpec(
            fullname, _SourceOnlyLoader(fullname, file), origin=str(file),
            is_package=is_package)
        if is_package:
            spec.submodule_search_locations = [str(file.parent)]
        return spec


_SOURCE_ONLY_FINDER = _SourceOnlyFinder()
sys.meta_path.insert(0, _SOURCE_ONLY_FINDER)
try:
    # Only the small accepted loader is reused.  Importing a whole attention
    # tool here would run its independent fresh-process gate against modules
    # this tool legitimately needs.
    from tools import ckpt_expert as bounded  # noqa: E402

    import ref.engram as ref_engram  # noqa: E402
    import ref.fp8_linear as ref_fp8_linear  # noqa: E402
finally:
    sys.meta_path.remove(_SOURCE_ONLY_FINDER)
del _path, _relative, _name

_DISK_AFTER_IMPORT = {
    path: hashlib.sha256(path.read_bytes()).hexdigest() for path in _SOURCE_PATHS}
if _DISK_BEFORE_IMPORT != _DISK_AFTER_IMPORT:
    changed = sorted(str(path) for path in _DISK_BEFORE_IMPORT
                     if _DISK_BEFORE_IMPORT[path] != _DISK_AFTER_IMPORT.get(path))
    raise RuntimeError(f"source changed during Engram imports: {changed[:3]}")


def _module_path(module):
    path = getattr(module, "__file__", None)
    return None if path is None else Path(path).resolve()


def _module_identities():
    identities = {}
    for name in sorted(_REQUIRED_FRESH_MODULES):
        module = sys.modules.get(name)
        if module is None:
            raise RuntimeError(f"required Engram module was not imported: {name}")
        path = _module_path(module)
        expected = _MODULE_PATHS.get(name)
        if path is None or expected is None or path != expected:
            raise RuntimeError(f"required Engram module origin differs: {name}")
        try:
            relative = path.relative_to(ROOT).as_posix()
        except ValueError:
            raise RuntimeError(f"required Engram module is outside the repository: {name}")
        source_hash = _DISK_BEFORE_IMPORT.get(path)
        if source_hash is None:
            raise RuntimeError(f"required Engram module is outside the source closure: {name}")
        identities[name] = {
            "origin": str(path), "source_sha256": source_hash,
            "preloaded_before_import": False, "source": relative,
            "loader": "source-only",
        }
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()

ConsumptionError = bounded.ConsumptionError


class EvidenceError(ConsumptionError):
    """Failure carrying a serializable partial report and process records."""

    def __init__(self, code, detail, report=None):
        super().__init__(code, detail)
        self.report = report


inv = bounded.inv
PREFIX = "layers.1.engram"
EMBED_WEIGHT = f"{PREFIX}.embed.weight"
EMBED_SCALE = f"{PREFIX}.embed.scale"
WKV_WEIGHT = f"{PREFIX}.wkv.weight"
WKV_SCALE = f"{PREFIX}.wkv.scale"
Q_WEIGHT = f"{PREFIX}.q_weight"
K_WEIGHT = f"{PREFIX}.k_weight"
TENSOR_ORDER = (EMBED_WEIGHT, EMBED_SCALE, WKV_WEIGHT, WKV_SCALE,
                Q_WEIGHT, K_WEIGHT)
COPIES = 4
TABLE_ROWS = 384_006_168
MODEL_SHAPE = (5120, 24, 256)
DEFAULT_REFERENCE = inv.DEFAULT_REFERENCE
EXECUTOR_TIMEOUT = 3600
_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4}
_DTYPE_TOKEN = {"F8_E4M3": "f8_e4m3", "F8_E8M0": "f8_e8m0",
                "BF16": "bf16", "F32": "f32"}
_HEX = re.compile(r"^[0-9a-f]+$")

RESPONSE_WIDTHS = {
    "ordinary_output_bf16": 4,
    "trace_output_bf16": 4,
    "trace_rows_bf16": 4,
    "trace_kv_bf16": 4,
    "trace_h_mean_bits": 8,
    "trace_h_denominator_bits": 8,
    "trace_h_inverse_bits": 8,
    "trace_key_mean_bits": 8,
    "trace_key_denominator_bits": 8,
    "trace_key_inverse_bits": 8,
    "trace_rstd_bits": 8,
    "trace_dot_accumulator_bits": 8,
    "trace_dot_rstd_bits": 8,
    "trace_dot_bits": 8,
    "trace_sqrt_bits": 8,
    "trace_gate_bits": 8,
    "trace_merged_bits": 8,
}
TRACE_FIELDS = (
    "rows_bf16", "kv_bf16", "h_mean_bits", "h_denominator_bits",
    "h_inverse_bits", "key_mean_bits", "key_denominator_bits",
    "key_inverse_bits", "rstd_bits", "dot_accumulator_bits",
    "dot_rstd_bits", "dot_bits", "sqrt_bits", "gate_bits", "merged_bits",
)
EXPECTATION_FIELDS = ("output_bf16",) + TRACE_FIELDS
_INPUT_RECIPE = {
    "case": "mixed",
    "residual": "copy=0..3,column=0..D-1; sign=((column+2*copy)%5==0); "
                "exponent=120+((column//32+copy)%6); "
                "fraction=(29*column+17*copy+3)%128",
    "q_weight": "actual layers.1.engram.q_weight BF16 payload",
    "k_weight": "actual layers.1.engram.k_weight BF16 payload",
    "hash_ids": "explicit ordered table rows; repeats preserved; range [0,T)",
    "encoding": "row-major [H,D] BF16 uint16; row-major [C,J] E4M3FN and "
                "[C,J/32] E8M0 selected rows; little-endian fingerprints",
}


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
    hash_ids: tuple
    residual_bf16: tuple


@dataclass(frozen=True)
class Rows:
    w_codes: bytes
    scales: bytes
    reads: tuple


def _shape(shape):
    try:
        d, c, j = shape
    except (TypeError, ValueError):
        raise ConsumptionError("structure", "shape must be (d,c,j)") from None
    for name, value in (("d", d), ("c", c), ("j", j)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError("structure", f"{name} must be a positive integer")
    if d % 32 or j % 32:
        raise ConsumptionError("structure", "d and j must be positive multiples of 32")
    if (COPIES + 1) * d % 32:
        raise ConsumptionError("structure", "(H+1)*D must be a multiple of 32")
    return d, c, j


def expected_layout(shape=MODEL_SHAPE):
    d, c, j = _shape(shape)
    n, k = (COPIES + 1) * d, c * j
    return {
        EMBED_WEIGHT: ("float8_e4m3fn", (TABLE_ROWS, j), frozenset({"F8_E4M3"})),
        EMBED_SCALE: ("float8_e8m0fnu", (TABLE_ROWS, j // 32), frozenset({"F8_E8M0"})),
        WKV_WEIGHT: ("float8_e4m3fn", (n, k), frozenset({"F8_E4M3"})),
        WKV_SCALE: ("float8_e8m0fnu", (n // 32, k // 32), frozenset({"F8_E8M0"})),
        Q_WEIGHT: ("bfloat16", (COPIES, d), frozenset({"BF16"})),
        K_WEIGHT: ("bfloat16", (COPIES, d), frozenset({"BF16"})),
    }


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
    layout = expected_layout(shape)
    descriptors = []
    for name, (runtime, wanted_shape, accepted) in layout.items():
        expected = snapshot.expected.get(name)
        actual = snapshot.tensors.get(name)
        if expected is None or actual is None:
            raise ConsumptionError("matrix", f"{name}: missing expectation or observed tensor")
        if (expected.name != name or expected.runtime != runtime
                or tuple(expected.shape) != wanted_shape
                or not accepted.issubset(set(expected.storage))):
            raise ConsumptionError("structure", f"{name}: independent expectation mismatch")
        bounded._checked(inv.compare({name: expected}, {name: actual})[0])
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
        descriptors.append(TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            length, entry.dtype, tuple(entry.shape)))
    if tuple(item.name for item in descriptors) != TENSOR_ORDER:
        raise ConsumptionError("descriptor", "Engram tensor order mismatch")
    return tuple(descriptors)


def _raw_binding_records(root):
    root = Path(root).absolute()
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source, object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("descriptor", "raw index weight_map is not an object")
        records, headers = {}, {}
        for name in TENSOR_ORDER:
            shard_name = weight_map.get(name)
            if not isinstance(shard_name, str):
                raise ConsumptionError("descriptor", f"raw index missing {name}")
            if (not shard_name or Path(shard_name).name != shard_name
                    or shard_name in (".", "..")):
                raise ConsumptionError("descriptor", f"unsafe raw shard name for {name}")
            path = (root / shard_name).absolute()
            if path not in headers:
                size = path.stat().st_size
                with path.open("rb") as source:
                    prefix = source.read(8)
                    if len(prefix) != 8:
                        raise ConsumptionError("descriptor", f"short raw header: {path}")
                    header_length = int.from_bytes(prefix, "little")
                    if header_length > inv.MAX_HEADER_BYTES:
                        raise ConsumptionError("descriptor", f"raw header too large: {path}")
                    if 8 + header_length > size:
                        raise ConsumptionError("descriptor", f"truncated raw header: {path}")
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
    if (tuple(item.name for item in descriptors) != TENSOR_ORDER
            or len(descriptors) != len(TENSOR_ORDER)):
        raise ConsumptionError("descriptor", "descriptor order or names differ")
    raw = _raw_binding_records(snapshot.root)
    layout = expected_layout(shape)
    records = []
    for descriptor in descriptors:
        parsed = raw[descriptor.name]
        _, wanted_shape, accepted = layout[descriptor.name]
        if (parsed.dtype not in accepted or parsed.shape != wanted_shape
                or parsed.length != _tensor_length(wanted_shape, parsed.dtype)):
            raise ConsumptionError(
                "descriptor", f"{descriptor.name}: raw header dtype/shape/length mismatch")
        if descriptor != parsed:
            raise ConsumptionError(
                "descriptor", f"{descriptor.name}: bound path/offset/length/metadata "
                              "differs from the raw index/header binding")
        records.append({"tensor": parsed.name, "path": parsed.path,
                        "offset": parsed.offset, "length": parsed.length,
                        "dtype": parsed.dtype, "shape": list(parsed.shape),
                        "source": "independent raw index and safetensors header parse",
                        "pass": True})
    return tuple(records)


def _descriptor_map(descriptors):
    result = {descriptor.name: descriptor for descriptor in descriptors}
    if len(result) != len(descriptors):
        raise ConsumptionError("descriptor", "duplicate tensor descriptor")
    return result


def _pread_exact(path, offset, length, context):
    if not isinstance(offset, int) or offset < 0 or not isinstance(length, int) or length < 0:
        raise ConsumptionError("row_layout", f"{context}: invalid interval")
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            chunks, position, remaining = [], offset, length
            while remaining:
                chunk = os.pread(fd, remaining, position)
                if not chunk:
                    break
                chunks.append(chunk)
                position += len(chunk)
                remaining -= len(chunk)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ConsumptionError("io", f"{context}: {exc}") from None
    data = b"".join(chunks)
    if len(data) != length:
        raise ConsumptionError("short_read", f"{context}: {len(data)} != {length}")
    return data


def _read_identity(descriptor, data):
    return {"tensor": descriptor.name, "path": descriptor.path,
            "offset": descriptor.offset, "length": descriptor.length,
            "dtype": descriptor.dtype, "shape": list(descriptor.shape),
            "sha256": hashlib.sha256(data).hexdigest()}


def _read_descriptor(descriptor):
    data = _pread_exact(descriptor.path, descriptor.offset, descriptor.length,
                        descriptor.name)
    return data, _read_identity(descriptor, data)


class _MappedBytes:
    """Exact read-only file interval mapped with page-aligned bounds."""

    def __init__(self, descriptor):
        self.path = descriptor.path
        self.offset = descriptor.offset
        self.length = descriptor.length
        self._fd = os.open(descriptor.path, os.O_RDONLY)
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            aligned = descriptor.offset - descriptor.offset % page
            delta = descriptor.offset - aligned
            size = delta + descriptor.length
            if size == 0:
                self._map = None
                self.view = memoryview(b"")
            else:
                self._map = mmap.mmap(self._fd, size, access=mmap.ACCESS_READ,
                                      offset=aligned)
                self.view = memoryview(self._map)[delta:delta + descriptor.length]
        except Exception:
            os.close(self._fd)
            raise

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.length)
            if step == 1:
                return self.view[start:stop].tobytes()
            return bytes(self[i] for i in range(start, stop, step))
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        return self.view[index]

    def close(self):
        if getattr(self, "view", None) is not None:
            self.view.release()
            self.view = None
        if getattr(self, "_map", None) is not None:
            self._map.close()
            self._map = None
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None


class _MappedSequence(_MappedBytes, Sequence):
    """Sequence wrapper accepted by the shared FP8 reference metadata checks."""


def _hash_id_list(c):
    pattern = (TABLE_ROWS - 1, 0, TABLE_ROWS - 1, 5, 5, 17, 0, 3, 3, 11, 23,
               2, 2, 8, 19, 7, 7, 13, 1, 1, 21, 6, 6, 12)
    if c <= len(pattern):
        return tuple(pattern[:c])
    return tuple(pattern[index % len(pattern)] for index in range(c))


def _checked_hash_ids(hash_ids, count):
    if not isinstance(hash_ids, (tuple, list)):
        raise ConsumptionError("input", "hash_ids must be a sequence")
    if len(hash_ids) != count:
        raise ConsumptionError("input", f"hash_ids length {len(hash_ids)} != {count}")
    values = []
    for index, value in enumerate(hash_ids):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConsumptionError("input", f"hash_ids[{index}] is not a non-bool integer")
        if not 0 <= value < TABLE_ROWS:
            raise ConsumptionError(
                "input", f"hash_ids[{index}]={value} is outside [0,{TABLE_ROWS})")
        values.append(value)
    return tuple(values)


def input_case(shape=MODEL_SHAPE, hash_ids=None):
    d, c, j = _shape(shape)
    if hash_ids is None:
        hash_ids = _hash_id_list(c)
    hash_ids = _checked_hash_ids(hash_ids, c)
    residual = tuple((int((column + 2 * copy) % 5 == 0) << 15)
                     | ((120 + ((column // 32 + copy) % 6)) << 7)
                     | ((29 * column + 17 * copy + 3) % 128)
                     for copy in range(COPIES) for column in range(d))
    return Case(hash_ids, residual)


def _row_descriptor(parent, name, row, row_bytes):
    offset = parent.offset + row * row_bytes
    if (offset < parent.offset or row_bytes < 0
            or offset + row_bytes > parent.offset + parent.length):
        raise ConsumptionError("row_range", f"{name}: row {row} leaves its payload")
    return TensorDescriptor(name, parent.path, offset, row_bytes,
                            parent.dtype, (row_bytes,))


def read_rows(snapshot, descriptors, shape=MODEL_SHAPE, hash_ids=None):
    """Read each selected row's weight and same-row scale in caller order."""
    d, c, j = _shape(shape)
    if hash_ids is None:
        hash_ids = _hash_id_list(c)
    hash_ids = _checked_hash_ids(hash_ids, c)
    by_name = _descriptor_map(descriptors)
    weight, scale = by_name[EMBED_WEIGHT], by_name[EMBED_SCALE]
    if weight.dtype != "F8_E4M3" or scale.dtype != "F8_E8M0":
        raise ConsumptionError("row_layout", "Engram table dtype mismatch")
    if tuple(weight.shape) != (TABLE_ROWS, j) or tuple(scale.shape) != (TABLE_ROWS, j // 32):
        raise ConsumptionError("row_layout", "Engram table shape mismatch")
    codes, factors, reads = [], [], []
    for column, row in enumerate(hash_ids):
        wd = _row_descriptor(weight, f"{EMBED_WEIGHT}[{row}]", row, j)
        sd = _row_descriptor(scale, f"{EMBED_SCALE}[{row}]", row, j // 32)
        wdata, wread = _read_descriptor(wd)
        sdata, sread = _read_descriptor(sd)
        if len(wdata) != j or len(sdata) != j // 32:
            raise ConsumptionError("row_layout", f"column {column}: selected row length mismatch")
        codes.append(wdata)
        factors.append(sdata)
        reads.append({"column": column, "hash_id": row,
                      "weight": wread, "scale": sread, "pass": True})
    return Rows(b"".join(codes), b"".join(factors), tuple(reads))


def _oracle(rows, wkv_weight, wkv_scale, q_weight, k_weight, case, shape):
    d, c, j = _shape(shape)
    n, k = (COPIES + 1) * d, c * j
    matrix = ref_fp8_linear.FP8Matrix(n, k, wkv_weight, wkv_scale)
    params = ref_engram.EngramParams(
        ref_engram.EngramRows(case.hash_ids, rows.w_codes, rows.scales),
        matrix, q_weight, k_weight)
    try:
        if _shape(shape) == MODEL_SHAPE:
            trace = ref_engram.trace_engram_consume(case.residual_bf16, params)
        else:
            private = ref_engram._Shape(COPIES, d, c, j, TABLE_ROWS)
            trace = ref_engram._evaluate(
                case.residual_bf16, params, shape=private, observe=True)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", str(exc)) from None
    values = {"output_bf16": tuple(trace.output_bf16)}
    for name in TRACE_FIELDS:
        values[name] = tuple(getattr(trace, name))
    return values


def _expected_lengths(shape):
    d, c, j = _shape(shape)
    return {
        "output_bf16": COPIES * d, "rows_bf16": c * j,
        "kv_bf16": (COPIES + 1) * d, "merged_bits": COPIES * d,
        "h_mean_bits": COPIES, "h_denominator_bits": COPIES,
        "h_inverse_bits": COPIES, "key_mean_bits": COPIES,
        "key_denominator_bits": COPIES, "key_inverse_bits": COPIES,
        "rstd_bits": COPIES, "dot_accumulator_bits": COPIES,
        "dot_rstd_bits": COPIES, "dot_bits": COPIES, "sqrt_bits": COPIES,
        "gate_bits": COPIES,
    }


def _fingerprint(values, width):
    return {"length": len(values) * width,
            "sha256": hashlib.sha256(
                b"".join(int(value).to_bytes(width, "little") for value in values)).hexdigest()}


def _path_hex(path):
    return os.fsencode(path).hex()


def _file_lines(paths):
    return [f"file {index} {_path_hex(path)}" for index, path in enumerate(paths)]


def build_run_request(descriptors, rows, case, shape=MODEL_SHAPE, test_shape=False):
    d, c, j = _shape(shape)
    by_name = _descriptor_map(descriptors)
    wkv_weight, wkv_scale = by_name[WKV_WEIGHT], by_name[WKV_SCALE]
    q_weight, k_weight = by_name[Q_WEIGHT], by_name[K_WEIGHT]
    selected = [by_name[EMBED_WEIGHT], by_name[EMBED_SCALE],
                wkv_weight, wkv_scale, q_weight, k_weight]
    paths = []
    for descriptor in selected:
        if descriptor.path not in paths:
            paths.append(descriptor.path)
    lines = [f"head op=run test={int(test_shape)} d={d} c={c} j={j} trace=1",
             *_file_lines(paths),
             "residual " + " ".join(f"{value:04x}" for value in case.residual_bf16)]
    for read in rows.reads:
        weight = {"path": read["weight"]["path"], "offset": read["weight"]["offset"],
                  "length": read["weight"]["length"]}
        scale = {"path": read["scale"]["path"], "offset": read["scale"]["offset"],
                 "length": read["scale"]["length"]}
        lines.append(
            f"row {read['column']} {read['hash_id']} "
            f"f8_e4m3 {paths.index(weight['path'])} {weight['offset']} {weight['length']} "
            f"f8_e8m0 {paths.index(scale['path'])} {scale['offset']} {scale['length']}")
    for descriptor, key, token in (
            (wkv_weight, "wkv_weight", "f8_e4m3"),
            (wkv_scale, "wkv_scale", "f8_e8m0"),
            (q_weight, "q_weight", "bf16"),
            (k_weight, "k_weight", "bf16")):
        lines.append(f"{key} {token} {paths.index(descriptor.path)} "
                     f"{descriptor.offset} {descriptor.length}")
    return "\n".join(lines) + "\n", paths


def _decode_output(raw):
    if raw is None:
        return "", None, True
    try:
        return raw.decode("utf-8"), None, True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), None, False


def _execute(executable, request, context, env=None):
    record = {"context": context, "path": str(executable), "returncode": None,
              "stdout": "", "stderr": "", "completed": False}
    environment = None
    if env:
        environment = os.environ.copy()
        environment.update({str(key): str(value) for key, value in env.items()})
        record["env_overrides"] = {str(key): str(value) for key, value in env.items()}
    try:
        proc = subprocess.run([str(executable)], input=request.encode("utf-8"),
                              capture_output=True, timeout=EXECUTOR_TIMEOUT,
                              env=environment)
    except subprocess.TimeoutExpired as exc:
        stdout, _, _ = _decode_output(exc.stdout)
        stderr, _, _ = _decode_output(exc.stderr)
        record.update({"stdout": stdout, "stderr": stderr, "failure": "timeout"})
        raise EvidenceError("executor", f"{context}: timed out", {"process": record}) from None
    except OSError as exc:
        record.update({"stderr": str(exc), "failure": "launch"})
        raise EvidenceError("executor", f"{context}: {exc}", {"process": record}) from None
    stdout, _, stdout_ok = _decode_output(proc.stdout)
    stderr, _, _ = _decode_output(proc.stderr)
    record.update({"returncode": proc.returncode, "stdout": stdout, "stderr": stderr,
                   "completed": True})
    if not stdout_ok:
        record["failure"] = "encoding"
        raise EvidenceError("protocol", f"{context}: executor stdout is not UTF-8",
                            {"process": record}) from None
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError("executor", f"{context}: executor exited {proc.returncode}",
                            {"process": record}) from None
    lines = stdout.splitlines()
    if len(lines) != 1:
        record["failure"] = "response_lines"
        raise EvidenceError("protocol", f"{context}: expected one stdout line, "
                                        f"got {len(lines)}", {"process": record}) from None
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


def _values_equal(want, got, width, context):
    if got is None:
        raise ConsumptionError("protocol", f"{context}: response field is missing")
    if len(want) != len(got):
        raise ConsumptionError("protocol", f"{context}: {len(got)} != {len(want)} values")
    for index, (left, right) in enumerate(zip(want, got)):
        if left != right:
            raise ConsumptionError(
                "mismatch", f"{context}[{index}]: {right:#0{width // 4 + 2}x} "
                           f"!= {left:#0{width // 4 + 2}x}")
    return len(want)


def _stage_record(want, got, width):
    return {"elements": len(want),
            "expected_sha256": _fingerprint(want, width // 8)["sha256"],
            "actual_sha256": _fingerprint(got, width // 8)["sha256"],
            "pass": True}


def compare_case(fields, expectation, shape):
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"response fields {sorted(fields)} != {sorted(RESPONSE_WIDTHS)}")
    lengths = _expected_lengths(shape)
    pairs = [("ordinary_output_bf16", "output_bf16", 16),
             ("trace_output_bf16", "output_bf16", 16)]
    pairs += [(f"trace_{name}", name, 32 if name.endswith("_bits") else 16)
              for name in TRACE_FIELDS]
    compared, stages = 0, {}
    for actual_name, expected_name, width in pairs:
        want = expectation[expected_name]
        got = fields.get(actual_name)
        if len(want) != lengths[expected_name]:
            raise ConsumptionError("mismatch", f"{expected_name}: reference length mismatch")
        compared += _values_equal(want, got, width, actual_name)
        stages[actual_name] = _stage_record(want, got, width)
    compared += _values_equal(fields["ordinary_output_bf16"],
                              fields["trace_output_bf16"], 16,
                              "ordinary_output_bf16 vs trace_output_bf16")
    stages["ordinary_output_bf16_vs_trace"] = _stage_record(
        fields["ordinary_output_bf16"], fields["trace_output_bf16"], 16)
    _finite_or_inf_bf16(fields["ordinary_output_bf16"], "ordinary_output_bf16")
    _finite_or_inf_bf16(fields["trace_output_bf16"], "trace_output_bf16")
    _finite_bf16(fields["trace_rows_bf16"], "trace_rows_bf16")
    _finite_bf16(fields["trace_kv_bf16"], "trace_kv_bf16")
    for name in ("trace_h_mean_bits", "trace_h_denominator_bits", "trace_h_inverse_bits",
                 "trace_key_mean_bits", "trace_key_denominator_bits",
                 "trace_key_inverse_bits", "trace_rstd_bits",
                 "trace_dot_accumulator_bits", "trace_dot_rstd_bits",
                 "trace_dot_bits", "trace_sqrt_bits", "trace_gate_bits",
                 "trace_merged_bits"):
        _finite_fp32(fields[name], name)
    for name, expected in lengths.items():
        actual = fields["trace_" + name] if name != "output_bf16" else fields["trace_output_bf16"]
        if len(actual) != expected:
            raise ConsumptionError("mismatch", f"{name}: response length mismatch")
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
    try:
        size = path.stat().st_size
        with path.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ConsumptionError("identity", f"short raw header: {path}")
            header_length = int.from_bytes(prefix, "little")
            if header_length > inv.MAX_HEADER_BYTES:
                raise ConsumptionError("identity", f"raw header too large: {path}")
            if 8 + header_length > size:
                raise ConsumptionError("identity", f"truncated raw header: {path}")
            raw = source.read(header_length)
            if len(raw) != header_length:
                raise ConsumptionError("identity", f"short raw header: {path}")
    except OSError as exc:
        raise ConsumptionError("io", f"{path}: {exc}") from None
    return {"path": str(path), **_stat_identity(path),
            "header_length": header_length,
            "header_sha256": hashlib.sha256(prefix + raw).hexdigest()}


def _source_records():
    records = []
    for path in _SOURCE_PATHS:
        relative = path.relative_to(ROOT).as_posix()
        sha256 = bounded._file_sha256(path)
        loaded = _DISK_BEFORE_IMPORT.get(path)
        if loaded != sha256:
            raise ConsumptionError("identity", f"source changed after import: {relative}")
        records.append({"relative": relative, "path": str(path), "sha256": sha256,
                        "loaded_sha256": loaded})
    return records


def _verify_module_sources(records):
    by_relative = {record["relative"]: record["sha256"] for record in records}
    for name, item in IMPORT_MODULE_IDENTITIES.items():
        relative = item["source"]
        if by_relative.get(relative) != item["source_sha256"]:
            raise ConsumptionError(
                "identity", f"module source changed after import: {name} ({relative})")
    return len(IMPORT_MODULE_IDENTITIES)


def _checkpoint_metadata_identity(root, reference):
    root = Path(root).absolute()
    reference_root = Path(reference).absolute()
    raw = _raw_binding_records(root)
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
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
        "index": _file_identity(root / inv.INDEX_NAME),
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


def _boundary(report, start, current, point):
    if current != start:
        raise ConsumptionError("identity", f"identity changed at {point}")
    report["evidence_window"].setdefault("boundaries", []).append(
        {"point": point, "stable": True})
    return current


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


def _descriptor_digest(descriptor):
    owner = _MappedBytes(descriptor)
    digest = hashlib.sha256()
    try:
        for start in range(0, len(owner), 1 << 20):
            digest.update(owner.view[start:min(len(owner), start + (1 << 20))].tobytes())
    finally:
        owner.close()
    return {"tensor": descriptor.name, "path": descriptor.path,
            "offset": descriptor.offset, "length": descriptor.length,
            "dtype": descriptor.dtype, "shape": list(descriptor.shape),
            "sha256": digest.hexdigest()}


def _payload_digests(descriptors):
    by_name = _descriptor_map(descriptors)
    return {name: _descriptor_digest(by_name[name])
            for name in (WKV_WEIGHT, WKV_SCALE, Q_WEIGHT, K_WEIGHT)}


def _row_payload(rows):
    return {"w_codes_sha256": hashlib.sha256(rows.w_codes).hexdigest(),
            "scales_sha256": hashlib.sha256(rows.scales).hexdigest(),
            "reads": list(rows.reads)}


def run(checkpoint, executables, reference=DEFAULT_REFERENCE, *,
        shape=MODEL_SHAPE, test_shape=False, stage="formal",
        hash_ids=None, executor_env=None, progress=None):
    """Run the fixed layer.1 Engram consumption on explicit selected rows.

    `stage="formal"` is the only CLI mode and fixes the complete model shape and
    a committed clean checkout.  `stage="worktree"` is internal and explicitly
    non-formal.  `test_shape=True` is a synthetic reduced-shape mode reported as
    `synthetic_nonformal`; it never claims real-weight acceptance.
    """
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    d, c, j = _shape(shape)
    if test_shape and stage == "formal":
        raise ConsumptionError(
            "argument", "synthetic shape cannot be used as formal evidence")
    if stage == "formal" and (shape != MODEL_SHAPE or test_shape):
        raise ConsumptionError("argument", "formal evidence fixes the complete model shape")
    require_clean = stage == "formal"
    evidence_class = ("formal_clean" if require_clean else
                      "synthetic_nonformal" if test_shape else
                      "stage_worktree_nonformal")

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": "P0045", "pass": False, "evidence_class": evidence_class,
              "stage": stage, "test_shape": bool(test_shape), "processes": [],
              "executors": [], "environment_contract": "ENV-A",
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
        env_by_path = {}
        for key, value in (executor_env or {}).items():
            env_by_path[str(Path(key).absolute())] = dict(value)
        if hash_ids is None:
            hash_ids = _hash_id_list(c)
            hash_source = "tool default explicit recipe"
        else:
            hash_ids = _checked_hash_ids(tuple(hash_ids), c)
            hash_source = "caller supplied"
        hash_ids = _checked_hash_ids(hash_ids, c)
        case = input_case(shape, hash_ids)
        note("arguments", shape=[d, c, j], executors=len(executables),
             test_shape=bool(test_shape))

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
                       "shape": {"d": d, "c": c, "j": j},
                       "fixed": {"copies": COPIES, "table_rows": TABLE_ROWS},
                       "tensor_count": len(descriptors), "binding": binding})
        note("binding", tensors=len(binding))

        current_stage = "identity_start"
        start = _identity(snapshot.root, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata "
                            "changed during checkpoint inspection")
        _check_git(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "row_read"
        rows = read_rows(snapshot, descriptors, shape, hash_ids)
        by_name = _descriptor_map(descriptors)
        note("row_read", columns=len(rows.reads), hash_ids=len(hash_ids))
        raw_payloads = _payload_digests(descriptors)
        row_payload = _row_payload(rows)
        report.update({
            "input_recipe": _INPUT_RECIPE,
            "hash_ids": {"source": hash_source, "values": list(hash_ids),
                         "count": len(hash_ids), "table_rows": TABLE_ROWS,
                         "repeats": sorted({value for value in hash_ids
                                            if hash_ids.count(value) > 1})},
            "rows": list(rows.reads),
            "case": {"residual": {"elements": len(case.residual_bf16),
                                  **_fingerprint(case.residual_bf16, 2)}},
            "raw_payloads": raw_payloads,
        })

        current_stage = "oracle_boundary_before"
        _boundary(report, start, _identity(snapshot.root, executables, reference),
                  "oracle_before")

        current_stage = "oracle"
        wkv_owner = _MappedSequence(by_name[WKV_WEIGHT])
        wkv_scale_owner = _MappedSequence(by_name[WKV_SCALE])
        q_data, q_identity = _read_descriptor(by_name[Q_WEIGHT])
        k_data, k_identity = _read_descriptor(by_name[K_WEIGHT])
        if q_identity != raw_payloads[Q_WEIGHT] or k_identity != raw_payloads[K_WEIGHT]:
            raise ConsumptionError("identity", "q/k payload changed before the oracle")
        q_values = tuple(int.from_bytes(q_data[index:index + 2], "little")
                         for index in range(0, len(q_data), 2))
        k_values = tuple(int.from_bytes(k_data[index:index + 2], "little")
                         for index in range(0, len(k_data), 2))
        try:
            expectation = _oracle(rows, wkv_owner, wkv_scale_owner,
                                  q_values, k_values, case, shape)
        finally:
            wkv_scale_owner.close()
            wkv_owner.close()
        current_stage = "oracle_boundary_after"
        _boundary(report, start, _identity(snapshot.root, executables, reference),
                  "oracle_after")
        if _payload_digests(descriptors) != raw_payloads:
            raise ConsumptionError("identity", "Engram payloads changed during the oracle")
        report["oracle"] = {
            "source": "ref/engram.py trace_engram_consume" if shape == MODEL_SHAPE
                      else "ref/engram.py::_evaluate(private shape, observe=True)",
            "calls": 1, "reuse": "same result shared by every executor and both outputs",
            "fields": {name: {"elements": len(values), **_fingerprint(
                values, 4 if name.endswith("_bits") else 2)}
                for name, values in expectation.items()}}
        note("oracle_done", elements=sum(len(value) for value in expectation.values()))

        total = 0
        for executable in executables:
            current_stage = f"run_boundary_before:{executable}"
            _boundary(report, start, _identity(snapshot.root, executables, reference),
                      f"executor_before:{executable.name}")
            if _row_payload(read_rows(snapshot, descriptors, shape, hash_ids)) != row_payload:
                raise ConsumptionError("identity", "selected Engram rows changed before an executor")
            if {name: _descriptor_digest(by_name[name])
                    for name in (Q_WEIGHT, K_WEIGHT)} != {
                        name: raw_payloads[name] for name in (Q_WEIGHT, K_WEIGHT)}:
                raise ConsumptionError("identity", "q/k payloads changed before an executor")
            record = {"path": str(executable),
                      "sha256": bounded._file_sha256(executable), "pass": False}
            if record["sha256"] != next(
                    item["sha256"] for item in start["binaries"]
                    if item["path"] == str(executable)):
                raise ConsumptionError("identity", "executor fingerprint differs from start")
            report["executors"].append(record)
            current_stage = f"run_execute:{executable}"
            request, paths = build_run_request(descriptors, rows, case, shape, test_shape)
            try:
                response, process = _execute(
                    executable, request, f"run {executable}",
                    env=env_by_path.get(str(executable)))
            except EvidenceError as exc:
                if exc.report and "process" in exc.report:
                    record["process"] = exc.report["process"]
                    report["processes"].append(exc.report["process"])
                raise
            record["process"] = process
            report["processes"].append(process)
            note("executor", path=str(executable), returncode=process["returncode"])
            current_stage = f"run_boundary_after:{executable}"
            _boundary(report, start, _identity(snapshot.root, executables, reference),
                      f"executor_after:{executable.name}")
            if _row_payload(read_rows(snapshot, descriptors, shape, hash_ids)) != row_payload:
                raise ConsumptionError("identity", "selected Engram rows changed after an executor")
            current_stage = f"run_protocol:{executable}"
            try:
                fields = parse_response(response, f"run {executable}")
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
            current_stage = f"run_compare:{executable}"
            try:
                comparisons, stages = compare_case(fields, expectation, shape)
            except ConsumptionError as exc:
                raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
            total += comparisons
            record.update({"comparisons": comparisons, "stages": stages,
                           "request_paths": paths, "pass": True})

        current_stage = "identity_end"
        if _payload_digests(descriptors) != raw_payloads:
            raise ConsumptionError("identity", "Engram payloads changed during the run")
        end = _identity(snapshot.root, executables, reference)
        report["evidence_window"]["end"] = end
        _check_git(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute())]
        if hash_source == "caller supplied":
            command += ["--hash-ids", ",".join(str(value) for value in hash_ids)]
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


def _parse_hash_ids(text, count):
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            values = json.loads(stripped, object_pairs_hook=inv._reject_duplicates,
                                parse_constant=inv._reject_constant)
        except (ValueError, TypeError, inv.CheckError) as exc:
            raise ConsumptionError("argument", f"cannot parse --hash-ids: {exc}") from None
        if not isinstance(values, list):
            raise ConsumptionError("argument", "--hash-ids JSON must be a list")
        return _checked_hash_ids(tuple(values), count)
    is_file = False
    try:
        is_file = len(os.fsencode(stripped)) <= 4096 and Path(stripped).is_file()
    except OSError:
        is_file = False
    if is_file:
        try:
            values = json.loads(Path(stripped).read_text(encoding="utf-8"),
                                object_pairs_hook=inv._reject_duplicates,
                                parse_constant=inv._reject_constant)
        except (OSError, ValueError, TypeError, inv.CheckError) as exc:
            raise ConsumptionError("argument", f"cannot parse --hash-ids: {exc}") from None
        if not isinstance(values, list):
            raise ConsumptionError("argument", "--hash-ids JSON must be a list")
        return _checked_hash_ids(tuple(values), count)
    parts = [part for part in re.split(r"[,\s]+", stripped) if part]
    try:
        values = tuple(int(part, 10) for part in parts)
    except ValueError as exc:
        raise ConsumptionError("argument", f"malformed --hash-ids: {exc}") from None
    return _checked_hash_ids(values, count)


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0045 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] +
        " Public evidence requires a committed clean checkout.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--hash-ids", default=None,
                        help="24 decimal ids separated by commas/space or a JSON list")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = _validate_report_target(args.checkpoint, args.json_path)
        hash_ids = None if args.hash_ids is None else _parse_hash_ids(
            args.hash_ids, MODEL_SHAPE[1])
        report = run(args.checkpoint, args.exe, args.reference,
                     stage="formal", hash_ids=hash_ids, progress=_progress)
        report["command"] += ["--json", str(target)]
        _write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": "P0045", "pass": False,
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
        return 2 if exc.code in ("argument", "io", "dirty", "identity") else 1
    except OSError as exc:
        if target is not None:
            failure = {"plan": "P0045", "pass": False,
                       "failure": {"code": "io", "detail": str(exc), "stage": "main"}}
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0045 checkpoint {report['revision']}: {report['tensor_count']} tensors; "
          f"{len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
