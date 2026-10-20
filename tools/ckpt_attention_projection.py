#!/usr/bin/env python3
"""P0038 fixed-layer pre-RoPE attention projection checkpoint parity.

Binds exactly the eight `layers.0.attn` tensors: the three FP8 weight/scale pairs
and the two BF16 RMSNorm weights.  The tool validates the observed dtype and
shape against the independent header expectation, reads every bound payload as a
bounded pread interval, snapshots the full bytes, and evaluates one reproducible
artificial finite BF16 input through the direct `ref/attention_projection.py`
trace entry exactly once.  That trace is reused by the ordinary and observed
production calls and by every `--exe`.

The public CLI is fixed to the full model shape.  `run(..., shape=..., test_shape=True)`
is reserved for synthetic tests that exercise the same composition core through
the private `_for_shape` entry; it is never selected by argument parsing.
Exit: 0 pass, 1 validation failure, 2 argument or I/O error; never skip.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))

# The source manifest is collected and fingerprinted before any oracle module is
# imported.  Every relevant directory is swept so a newly added numeric file cannot
# be omitted by an ad-hoc list; explicit tool/executor dependencies are mandatory.
_SOURCE_GLOBS = (
    ("ref", ("*.py",)),
    ("src/quant", ("*.h", "*.cpp")),
    ("src/core", ("*.h", "*.cpp")),
    ("include/df/core", ("*.h",)),
    ("include/df/quant", ("*.h",)),
)
_SOURCE_EXPLICIT = (
    "VERSION",
    "tools/ckpt_attention_projection.py",
    "tools/ckpt_expert.py",
    "tools/ckpt_inventory.py",
    "tests/core/attention_projection_ckpt_exec.cpp",
    "tests/core/ckpt_exec_support.h",
)


def _collect_source_paths():
    paths = set()
    for relative, patterns in _SOURCE_GLOBS:
        directory = ROOT / relative
        if not directory.is_dir():
            raise RuntimeError(f"required source directory is missing: {relative}")
        matched = set()
        for pattern in patterns:
            matched.update(path for path in directory.glob(pattern) if path.is_file())
        if not matched:
            raise RuntimeError(f"source directory has no matching files: {relative}")
        paths.update(path.resolve() for path in matched)
    for relative in _SOURCE_EXPLICIT:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise RuntimeError(f"required source file is missing: {relative}")
        paths.add(path)
    return tuple(sorted(paths, key=str))


def _path_fingerprints(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


_REQUIRED_FRESH_MODULES = frozenset({
    "ref.attention_projection", "ref.act_quant", "ref.compute", "ref.fp8_compute",
    "ref.fp8_linear", "ref.formats", "ref.expert", "ref.router", "ref.mhc",
    "ref.shared_expert", "tools.ckpt_expert", "tools.ckpt_inventory",
})
_PRELOADED_MODULES = frozenset(sys.modules)
_PRELOADED_REQUIRED_MODULES = sorted(_REQUIRED_FRESH_MODULES & _PRELOADED_MODULES)
if _PRELOADED_REQUIRED_MODULES:
    raise RuntimeError(
        "required reference/loader modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED_MODULES))
_SOURCE_PATHS = _collect_source_paths()
SOURCE_CLOSURE = tuple(path.relative_to(ROOT).as_posix() for path in _SOURCE_PATHS)
_DISK_BEFORE_IMPORT = _path_fingerprints(_SOURCE_PATHS)

import ref.act_quant as ref_act_quant
import ref.compute as ref_compute
import ref.expert as ref_expert
import ref.formats as ref_formats
import ref.fp8_compute as ref_fp8_compute
import ref.mhc as ref_mhc
import ref.router as ref_router
import ref.shared_expert as ref_shared_expert
from ref import attention_projection as ref_attention
from ref import fp8_linear as ref_fp8_linear
from ref.attention_projection import trace_attention_projection as ref_trace_attention_projection
from ref.fp8_linear import FP8Matrix
from tools import ckpt_expert as bounded

_DISK_AFTER_IMPORT = _path_fingerprints(_SOURCE_PATHS)
if _DISK_BEFORE_IMPORT != _DISK_AFTER_IMPORT:
    _changed = sorted(path for path in _DISK_BEFORE_IMPORT
                      if _DISK_BEFORE_IMPORT[path] != _DISK_AFTER_IMPORT.get(path))
    raise RuntimeError(f"source changed during import: {_changed[:3]}")
IMPORT_SOURCE_FINGERPRINTS = dict(_DISK_AFTER_IMPORT)

ConsumptionError = bounded.ConsumptionError
inv = bounded.inv
PREFIX = "layers.0.attn"
MATRIX_ORDER = ("wq_a", "wq_b", "wkv")
NORM_ORDER = ("q_norm", "kv_norm")
TENSOR_ORDER = tuple(
    [f"{PREFIX}.{short}.{part}" for short in MATRIX_ORDER
     for part in ("weight", "scale")]
    + [f"{PREFIX}.{short}.weight" for short in NORM_ORDER]
)
MODEL_SHAPE = (5120, 1280, 64, 512)
INPUT_RECIPE = {
    "case": "mixed",
    "recipe": "i=0..D-1; g=i//32; sign=(i%3==0); exponent=121+g%11; "
              "fraction=(37*i+11)%128",
    "encoding": "BF16 uint16=(sign<<15)|(exponent<<7)|fraction; "
                "one little-endian uint16 sequence",
}
EXECUTOR_TIMEOUT = 3600
RESPONSE_WIDTHS = {
    "q": 4, "kv": 4, "trace_q": 4, "trace_kv": 4,
    "q_a_codes": 2, "q_a_scales": 2, "q_a_bf16": 4, "qr_bf16": 4,
    "q_b_codes": 2, "q_b_scales": 2, "kv_codes": 2, "kv_scales": 2,
    "kv_projected_bf16": 4,
}
_HEX = re.compile(r"^[0-9a-f]+$")
def _module_path(module):
    path = getattr(module, "__file__", None)
    return None if path is None else Path(path).resolve()


_MODULES = (ref_attention, ref_act_quant, ref_compute, ref_fp8_compute, ref_fp8_linear,
            ref_formats, ref_expert, ref_router, ref_mhc, ref_shared_expert,
            bounded, bounded.inv)
IMPORT_MODULE_IDENTITIES = {}
for _module in _MODULES:
    _path = _module_path(_module)
    if _path is None:
        raise RuntimeError(f"required module has no source file: {_module.__name__}")
    if _module.__name__ in _PRELOADED_MODULES:
        raise RuntimeError(
            f"required module was preloaded before the tool: {_module.__name__}")
    _source_sha256 = IMPORT_SOURCE_FINGERPRINTS.get(str(_path))
    if _source_sha256 is None:
        raise RuntimeError(f"required module source is outside the closure: {_path}")
    IMPORT_MODULE_IDENTITIES[_module.__name__] = {
        "origin": str(_path), "source_sha256": _source_sha256,
        "preloaded_before_import": False,
    }
del _module, _path, _source_sha256


@dataclass(frozen=True)
class Tensor:
    name: str
    path: str
    offset: int
    length: int


@dataclass(frozen=True)
class MatrixPayload:
    name: str
    n: int
    k: int
    w_codes: bytes
    scale_b: bytes
    reads: tuple


@dataclass(frozen=True)
class Payloads:
    matrices: dict
    q_norm: tuple
    kv_norm: tuple
    reads: tuple
    storage: dict


@dataclass(frozen=True)
class OracleCase:
    name: str
    input_bf16: tuple
    trace: object


def _fingerprint(data):
    return {"length": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _codes_bytes(values, width):
    return b"".join(value.to_bytes(width, "little") for value in values)


def _bf16_codes(data):
    return tuple(int.from_bytes(data[index:index + 2], "little")
                 for index in range(0, len(data), 2))


def _shape(shape):
    d, r, heads, head_dim = shape
    dimensions = tuple(_dimension(value) for value in (d, r, head_dim))
    if not isinstance(heads, int) or isinstance(heads, bool):
        raise ConsumptionError("structure", "head count must be an integer")
    if heads <= 0:
        raise ConsumptionError("structure", "head count must be positive")
    for value in dimensions:
        if value % inv.FP8_BLOCK:
            raise ConsumptionError("structure", "D, R and head_dim must be multiples of 32")
    return dimensions[0], dimensions[1], heads, dimensions[2]


def _dimension(value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConsumptionError("structure", f"invalid dimension {value!r}")
    return value


def expected_layout(shape):
    """Return {tensor name: (runtime, shape)} for the fixed eight tensors."""
    d, r, heads, head_dim = _shape(shape)
    q_rows = heads * head_dim
    return {
        f"{PREFIX}.wq_a.weight": ("float8_e4m3fn", (r, d)),
        f"{PREFIX}.wq_a.scale": ("float8_e8m0fnu", (r // inv.FP8_BLOCK, d // inv.FP8_BLOCK)),
        f"{PREFIX}.wq_b.weight": ("float8_e4m3fn", (q_rows, r)),
        f"{PREFIX}.wq_b.scale": ("float8_e8m0fnu",
                                 (q_rows // inv.FP8_BLOCK, r // inv.FP8_BLOCK)),
        f"{PREFIX}.wkv.weight": ("float8_e4m3fn", (head_dim, d)),
        f"{PREFIX}.wkv.scale": ("float8_e8m0fnu",
                                (head_dim // inv.FP8_BLOCK, d // inv.FP8_BLOCK)),
        f"{PREFIX}.q_norm.weight": ("bfloat16", (r,)),
        f"{PREFIX}.kv_norm.weight": ("bfloat16", (head_dim,)),
    }


def _dimensions(snapshot, shape):
    layout = expected_layout(shape)
    for name, (runtime, tensor_shape) in layout.items():
        expected = snapshot.expected.get(name)
        if expected is None:
            raise ConsumptionError("structure", f"{name}: missing independent expectation")
        if (expected.name != name or expected.runtime != runtime
                or tuple(expected.shape) != tuple(tensor_shape)):
            raise ConsumptionError(
                "structure", f"{name}: unsupported independent expectation")
    return _shape(shape)


def _select(snapshot, name, runtime, shape):
    expected = snapshot.expected.get(name)
    actual = snapshot.tensors.get(name)
    if expected is None or actual is None:
        raise ConsumptionError("matrix", f"{name}: no independent expectation or observed entry")
    if (expected.name != name or expected.runtime != runtime
            or tuple(expected.shape) != tuple(shape)):
        raise ConsumptionError("matrix", f"{name}: unsupported independent expectation")
    entry = actual[1]
    if (entry.name != name or tuple(entry.shape) != tuple(shape)
            or entry.dtype not in expected.storage):
        raise ConsumptionError(
            "matrix", f"{name}: observed dtype/shape {entry.dtype} {list(entry.shape)} "
                      f"does not match {runtime} {list(shape)}")
    bounded._checked(inv.compare({name: expected}, {name: actual})[0])
    return actual


def _read_exact(pair, context):
    """One bounded absolute read via pread, retaining the interval and fingerprint."""
    shard, entry = pair
    length = entry.end - entry.begin
    offset = shard.data_start + entry.begin
    if not isinstance(length, int) or length <= 0 or not isinstance(offset, int) or offset < 0:
        raise ConsumptionError("row_layout", f"{context}: invalid interval")
    chunks = []
    try:
        fd = os.open(shard.path, os.O_RDONLY)
        try:
            position, remaining = offset, length
            while remaining:
                buf = os.pread(fd, remaining, position)
                if not buf:
                    break
                chunks.append(buf)
                position += len(buf)
                remaining -= len(buf)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ConsumptionError("io", f"{context}: {exc}") from None
    data = b"".join(chunks)
    if len(data) != length:
        raise ConsumptionError("short_read", f"{context}: {len(data)} != {length}")
    read = {"tensor": entry.name, "shard": str(Path(shard.path).absolute()), "offset": offset,
            "length": length, "dtype": entry.dtype,
            "sha256": hashlib.sha256(data).hexdigest()}
    return data, read


def read_payload(snapshot, shape=None):
    """Read all eight tensors at full shape, keeping actual storage dtypes."""
    shape = MODEL_SHAPE if shape is None else shape
    d, r, heads, head_dim = _dimensions(snapshot, shape)
    q_rows = heads * head_dim
    matrices, reads, storage = {}, [], {}

    def read_matrix(short, n, k):
        base = f"{PREFIX}.{short}"
        weight_pair = _select(snapshot, base + ".weight", "float8_e4m3fn", (n, k))
        scale_pair = _select(snapshot, base + ".scale", "float8_e8m0fnu",
                             (n // inv.FP8_BLOCK, k // inv.FP8_BLOCK))
        weight_bytes, weight_read = _read_exact(weight_pair, base + ".weight")
        scale_bytes, scale_read = _read_exact(scale_pair, base + ".scale")
        if len(weight_bytes) != n * k:
            raise ConsumptionError("row_layout", f"{base}.weight: payload length mismatch")
        if len(scale_bytes) != (n // inv.FP8_BLOCK) * (k // inv.FP8_BLOCK):
            raise ConsumptionError("row_layout", f"{base}.scale: payload length mismatch")
        reads.extend((weight_read, scale_read))
        storage[base + ".weight"] = weight_pair[1].dtype
        storage[base + ".scale"] = scale_pair[1].dtype
        matrices[short] = MatrixPayload(base, n, k, weight_bytes, scale_bytes,
                                        (weight_read, scale_read))

    read_matrix("wq_a", r, d)
    read_matrix("wq_b", q_rows, r)
    read_matrix("wkv", head_dim, d)

    norms = {}
    for short, length in (("q_norm", r), ("kv_norm", head_dim)):
        name = f"{PREFIX}.{short}.weight"
        pair = _select(snapshot, name, "bfloat16", (length,))
        if pair[1].dtype != "BF16":
            raise ConsumptionError("row_layout", f"{name}: actual storage is not BF16")
        data, read = _read_exact(pair, name)
        if len(data) != length * 2:
            raise ConsumptionError("row_layout", f"{name}: payload length mismatch")
        norms[short] = _bf16_codes(data)
        reads.append(read)
        storage[name] = pair[1].dtype
    return Payloads(matrices, norms["q_norm"], norms["kv_norm"], tuple(reads), storage)


def tensor_descriptors(snapshot, shape=None):
    """Absolute (path, offset, length) for the eight tensors the executor binds."""
    shape = MODEL_SHAPE if shape is None else shape
    layout = expected_layout(shape)
    descriptors = []
    for name, (_, tensor_shape) in layout.items():
        actual = snapshot.tensors.get(name)
        if actual is None:
            raise ConsumptionError("structure", f"{name}: missing observed entry")
        shard, entry = actual
        if tuple(entry.shape) != tuple(tensor_shape):
            raise ConsumptionError("shape", f"{name}: {list(entry.shape)} != {list(tensor_shape)}")
        descriptors.append(Tensor(name, str(Path(shard.path).absolute()),
                                  shard.data_start + entry.begin, entry.end - entry.begin))
    return descriptors


def verify_descriptors(snapshot, descriptors):
    """Every binding must equal the validated header: name, file, offset, length."""
    for tensor in descriptors:
        actual = snapshot.tensors.get(tensor.name)
        if actual is None:
            raise ConsumptionError("descriptor", f"{tensor.name}: no observed entry")
        shard, entry = actual
        expected = (str(Path(shard.path).absolute()), shard.data_start + entry.begin,
                    entry.end - entry.begin)
        if (tensor.path, tensor.offset, tensor.length) != expected:
            raise ConsumptionError(
                "descriptor",
                f"{tensor.name}: ({tensor.path}, {tensor.offset}, {tensor.length}) != {expected}")
    return len(descriptors)


def input_case(d):
    """One reproducible finite BF16 input accepted by every projection."""
    bits = tuple((int(index % 3 == 0) << 15)
                 | ((121 + (index // inv.FP8_BLOCK) % 11) << 7)
                 | ((37 * index + 11) % 128)
                 for index in range(d))
    if len(bits) != d:
        raise ConsumptionError("input", "input recipe length mismatch")
    return {INPUT_RECIPE["case"]: bits}


def _dtype_token(snapshot, name):
    actual = snapshot.tensors.get(name)
    if actual is None:
        raise ConsumptionError("structure", f"{name}: missing observed entry")
    dtype = actual[1].dtype
    if dtype not in ("F8_E4M3", "F8_E8M0", "BF16"):
        raise ConsumptionError("matrix", f"{name}: unsupported storage dtype {dtype}")
    return dtype.lower()


def build_request(snapshot, input_bits, descriptors, *, shape=None,
                  test_shape=False):
    """One executor request: header, input, and one descriptor per bound tensor."""
    shape = MODEL_SHAPE if shape is None else shape
    by_name = {tensor.name: tensor for tensor in descriptors}
    if len(by_name) != len(descriptors):
        raise ConsumptionError("descriptor", "duplicate tensor descriptor")
    d, r, heads, head_dim = _shape(shape)
    if len(input_bits) != d:
        raise ConsumptionError("input", f"input length {len(input_bits)} != D {d}")
    file_index, files = {}, []
    if test_shape:
        lines = [f"head d={d} r={r} a={heads} l={head_dim} trace=1 test=1"]
    else:
        lines = ["head trace=1 test=0"]

    def file_of(path):
        if path not in file_index:
            file_index[path] = len(files)
            files.append(path)
            lines.append(f"file {file_index[path]} {os.fsencode(path).hex()}")
        return file_index[path]

    def emit(keyword, name, dtype=None):
        tensor = by_name.get(name)
        if tensor is None:
            raise ConsumptionError("descriptor", f"missing descriptor for {name}")
        prefix = f"{keyword} {dtype}" if dtype is not None else keyword
        lines.append(f"{prefix} {file_of(tensor.path)} {tensor.offset} {tensor.length}")

    lines.append("input " + " ".join(f"{value:04x}" for value in input_bits))
    for short in MATRIX_ORDER:
        for part, keyword in (("weight", "w"), ("scale", "s")):
            name = f"{PREFIX}.{short}.{part}"
            emit(f"{short} {keyword}", name, _dtype_token(snapshot, name))
    for short in NORM_ORDER:
        emit(short, f"{PREFIX}.{short}.weight")
    return "\n".join(lines) + "\n", files


def parse_response(response, context):
    """Parse the canonical `ok ; field=<fixed-width lowercase hex>...` response.

    Exactly the thirteen production fields are required.  Every field must have
    one '=', a canonical field name, and at least one token of exactly its stage
    width: two hex digits for E4M3/E8M0 bytes and four for BF16 raw bits.
    """
    if response.startswith("err "):
        kind = "executor"
        for token in response[len("err "):].split(" "):
            if token.startswith("kind="):
                kind = token[len("kind="):]
        raise ConsumptionError(kind, f"{context}: {response}")
    if not response.startswith("ok ; "):
        raise ConsumptionError("protocol", f"{context}: unexpected response {response[:64]!r}")
    fields = {}
    for chunk in response[len("ok ; "):].split(" ; "):
        if not chunk or chunk != chunk.strip() or chunk.count("=") != 1:
            raise ConsumptionError("protocol", f"{context}: malformed response chunk {chunk[:64]!r}")
        name, values = chunk.split("=", 1)
        if name not in RESPONSE_WIDTHS:
            raise ConsumptionError("protocol", f"{context}: unexpected response field {name!r}")
        if name in fields:
            raise ConsumptionError("protocol", f"{context}: duplicate response field {name!r}")
        tokens = values.split(" ")
        digits = RESPONSE_WIDTHS[name]
        if not tokens or any(not token or len(token) != digits or not _HEX.fullmatch(token)
                             for token in tokens):
            raise ConsumptionError(
                "protocol", f"{context}: field {name!r} is not {digits}-digit lowercase hex")
        fields[name] = [int(token, 16) for token in tokens]
    missing = set(RESPONSE_WIDTHS) - set(fields)
    extra = set(fields) - set(RESPONSE_WIDTHS)
    if missing or extra:
        raise ConsumptionError(
            "protocol", f"{context}: response fields missing={sorted(missing)} extra={sorted(extra)}")
    return fields


def _run_executor(executable, request, context):
    try:
        proc = subprocess.run([str(executable)], input=request, capture_output=True, text=True,
                              timeout=EXECUTOR_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise ConsumptionError("executor", f"{context}: {exc}") from None
    if proc.returncode != 0:
        raise ConsumptionError("executor",
                               f"{context}: executor exited {proc.returncode}: "
                               f"{proc.stderr.strip()[-500:]}")
    lines = proc.stdout.splitlines()
    if len(lines) != 1:
        raise ConsumptionError("protocol", f"{context}: expected one response line, got {len(lines)}")
    return parse_response(lines[0], context)


def _matrix(payload):
    return FP8Matrix(payload.n, payload.k, payload.w_codes, payload.scale_b)


def oracle_cases(payloads, inputs, *, shape=None, test_shape=False):
    """One direct-reference trace per input, reused by plain, trace and every executor."""
    shape = MODEL_SHAPE if shape is None else shape
    matrices = {short: _matrix(payloads.matrices[short]) for short in MATRIX_ORDER}
    cases = []
    for name, bits in inputs.items():
        try:
            if test_shape:
                trace = ref_attention._evaluate(
                    tuple(bits), matrices["wq_a"], payloads.q_norm, matrices["wq_b"],
                    matrices["wkv"], payloads.kv_norm, observe=True, shape=shape)
            else:
                trace = ref_trace_attention_projection(
                    tuple(bits), matrices["wq_a"], payloads.q_norm, matrices["wq_b"],
                    matrices["wkv"], payloads.kv_norm)
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ConsumptionError("oracle", f"input={name}: {exc}") from None
        cases.append(OracleCase(name, tuple(bits), trace))
    return cases


def _expectation(case):
    trace = case.trace
    return {
        "name": case.name,
        "input": list(case.input_bf16),
        "q": list(trace.output.q_bf16),
        "kv": list(trace.output.kv_bf16),
        "q_a_codes": list(trace.q_a_codes),
        "q_a_scales": list(trace.q_a_scales),
        "q_a_bf16": list(trace.q_a_bf16),
        "qr_bf16": list(trace.qr_bf16),
        "q_b_codes": list(trace.q_b_codes),
        "q_b_scales": list(trace.q_b_scales),
        "kv_codes": list(trace.kv_codes),
        "kv_scales": list(trace.kv_scales),
        "kv_projected_bf16": list(trace.kv_projected_bf16),
    }


def _nan(value, width):
    if width == 32:
        return (value & 0x7FFFFFFF) > 0x7F800000
    if width == 16:
        return (value & 0x7FFF) > 0x7F80
    return False


def values_equal(want, got, width, context):
    """Finite/Inf/signed-zero bit-exact; NaN compared by class for BF16."""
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
        if expected != actual and not (_nan(expected, width) and _nan(actual, width)):
            raise ConsumptionError(
                "mismatch", f"{context}[{index}]: expected {expected:#x}, got {actual:#x}")
    return len(want)


def _stage_record(expected, actual, width):
    return {"elements": len(expected),
            "expected_sha256": hashlib.sha256(_codes_bytes(expected, width // 8)).hexdigest(),
            "actual_sha256": hashlib.sha256(_codes_bytes(actual, width // 8)).hexdigest(),
            "pass": True}


def compare_case(fields, expectation):
    if set(fields) != set(RESPONSE_WIDTHS):
        raise ConsumptionError(
            "protocol", f"response fields {sorted(fields)} != {sorted(RESPONSE_WIDTHS)}")
    compared = 0
    stages = {}
    pairs = (
        ("q", "q", 16),
        ("kv", "kv", 16),
        ("trace_q", "q", 16),
        ("trace_kv", "kv", 16),
        ("q_a_codes", "q_a_codes", 8),
        ("q_a_scales", "q_a_scales", 8),
        ("q_a_bf16", "q_a_bf16", 16),
        ("qr_bf16", "qr_bf16", 16),
        ("q_b_codes", "q_b_codes", 8),
        ("q_b_scales", "q_b_scales", 8),
        ("kv_codes", "kv_codes", 8),
        ("kv_scales", "kv_scales", 8),
        ("kv_projected_bf16", "kv_projected_bf16", 16),
    )
    for actual, expected, width in pairs:
        expected_values = expectation[expected]
        actual_values = fields.get(actual)
        compared += values_equal(expected_values, actual_values, width, actual)
        stages[actual] = _stage_record(expected_values, actual_values, width)
    for ordinary, traced, width in (("q", "trace_q", 16), ("kv", "trace_kv", 16)):
        ordinary_values = fields.get(ordinary, [])
        traced_values = fields.get(traced)
        compared += values_equal(ordinary_values, traced_values, width,
                                 f"{ordinary} vs {traced}")
        stages[f"{ordinary}_vs_{traced}"] = _stage_record(
            ordinary_values, traced_values, width)
    return compared, stages


def verify(snapshot, expectations, descriptors, executables, *, shape=None,
           test_shape=False):
    shape = MODEL_SHAPE if shape is None else shape
    records, total = [], 0
    for executable in executables:
        try:
            executable_sha = bounded._file_sha256(executable)
        except OSError as exc:
            raise ConsumptionError("executor", f"executor {executable}: {exc}") from None
        record = {"path": str(executable), "sha256": executable_sha, "cases": []}
        for expectation in expectations:
            request, files = build_request(snapshot, expectation["input"], descriptors,
                                           shape=shape, test_shape=test_shape)
            context = f"exe={executable} input={expectation['name']}"
            fields = _run_executor(executable, request, context)
            comparisons, stages = compare_case(fields, expectation)
            total += comparisons
            record["cases"].append({"case": expectation["name"], "files": files,
                                    "comparisons": comparisons, "stages": stages,
                                    "pass": True})
        records.append(record)
    return records, total


def _source_files():
    """Hash the complete consumed source/loader closure; missing entries fail."""
    sources = []
    for relative in SOURCE_CLOSURE:
        path = (ROOT / relative).resolve()
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        sha256 = bounded._file_sha256(path)
        loaded = IMPORT_SOURCE_FINGERPRINTS.get(str(path))
        if loaded is None:
            raise ConsumptionError(
                "identity", f"source was not captured at import: {relative}")
        if loaded != sha256:
            raise ConsumptionError(
                "identity", f"loaded source changed after import: {relative}")
        sources.append({"path": str(path), "relative": relative, "sha256": sha256})
    return sources


def _stat_identity(path):
    try:
        stat = Path(path).stat()
    except OSError as exc:
        raise ConsumptionError("io", f"cannot stat {path}: {exc}") from None
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ino": stat.st_ino, "dev": stat.st_dev}


def _shard_header_identity(path):
    """Fingerprint only one bounded safetensors header plus the shard stat identity."""
    path = Path(path)
    stat = _stat_identity(path)
    try:
        with path.open("rb") as source:
            head = source.read(8)
            if len(head) != 8:
                raise ConsumptionError("identity", f"shard header is truncated: {path}")
            length = int.from_bytes(head, "little")
            if length > inv.MAX_HEADER_BYTES or 8 + length > stat["size"]:
                raise ConsumptionError("identity", f"invalid shard header extent: {path}")
            header = head + source.read(length)
            if len(header) != 8 + length:
                raise ConsumptionError("identity", f"short shard header: {path}")
    except OSError as exc:
        raise ConsumptionError("io", f"cannot read shard header {path}: {exc}") from None
    return {"path": str(path), "header_length": length,
            "header_sha256": hashlib.sha256(header).hexdigest(), "stat": stat}


def _config_identity(root):
    root = Path(root)
    configs = []
    for relative in ("config.json", "inference/config.json"):
        path = root / relative
        if not path.is_file():
            raise ConsumptionError("io", f"config is missing: {path}")
        configs.append({"path": str(path), "sha256": bounded._file_sha256(path),
                        "stat": _stat_identity(path)})
    return configs


def _checkpoint_identity(snapshot, descriptors, reference=inv.DEFAULT_REFERENCE):
    """Index/config/reference fingerprints and selected-shard header/stat identities."""
    root = Path(snapshot.root)
    index = root / inv.INDEX_NAME
    if not index.is_file():
        raise ConsumptionError("io", f"checkpoint index is missing: {index}")
    reference_root = Path(reference).resolve()
    shards = [_shard_header_identity(path)
              for path in sorted({Path(tensor.path) for tensor in descriptors}, key=str)]
    return {"root": str(root), "revision": snapshot.revision,
            "expected_tensors": len(snapshot.expected),
            "observed_tensors": len(snapshot.tensors),
            "index": {"path": str(index), "sha256": bounded._file_sha256(index),
                      "stat": _stat_identity(index)},
            "configs": _config_identity(root),
            "reference": {"root": str(reference_root),
                          "configs": _config_identity(reference_root)},
            "shards": shards}


def _binary_identity(executables):
    binaries = []
    for executable in executables:
        path = Path(executable)
        if not path.is_file():
            raise ConsumptionError("io", f"executor is not a file: {path}")
        binaries.append({"path": str(path), "sha256": bounded._file_sha256(path),
                         "stat": _stat_identity(path)})
    return binaries


def _evidence_identity(snapshot, descriptors, executables,
                       reference=inv.DEFAULT_REFERENCE):
    """Complete pre/post evidence identity: code, binaries, headers and stats."""
    return {"git": bounded._source_identity(), "sources": _source_files(),
            "modules": IMPORT_MODULE_IDENTITIES,
            "import_window": {"disk_before_import_equals_after": True,
                              "preloaded_required_modules": [],
                              "fresh_process_required": True},
            "binaries": _binary_identity(executables),
            "checkpoint": _checkpoint_identity(snapshot, descriptors, reference)}


def _fresh_evidence(snapshot, descriptors, *, shape=None, test_shape=False):
    shape = MODEL_SHAPE if shape is None else shape
    payloads = read_payload(snapshot, shape)
    cases = oracle_cases(payloads, input_case(_shape(shape)[0]), shape=shape,
                         test_shape=test_shape)
    expectations = [_expectation(case) for case in cases]
    files = {}
    for tensor in descriptors:
        files.setdefault(tensor.path, os.path.getsize(tensor.path))
    matrices = {
        short: {"name": payload.name, "n": payload.n, "k": payload.k,
                "payloads": {"w_codes": _fingerprint(payload.w_codes),
                             "scale_b": _fingerprint(payload.scale_b)},
                "reads": list(payload.reads)}
        for short, payload in payloads.matrices.items()
    }
    evidence = {
        "environment_contract": "ENV-A",
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "python": platform.python_version(), "byteorder": sys.byteorder},
        "checkpoint": str(snapshot.root), "revision": snapshot.revision,
        "snapshot": {"root": str(snapshot.root), "revision": snapshot.revision,
                     "expected_tensors": len(snapshot.expected),
                     "observed_tensors": len(snapshot.tensors)},
        "reference_entry": ("ref/attention_projection.py::_evaluate(observe=True) for the "
                            "test-only small shape" if test_shape else
                            "ref/attention_projection.py::trace_attention_projection once"),
        "inputs_recipe": INPUT_RECIPE,
        "inputs": [{"case": case.name, "d": len(case.input_bf16),
                    **_fingerprint(_codes_bytes(case.input_bf16, 2))} for case in cases],
        "matrices": matrices,
        "norms": {
            "q_norm": {"name": f"{PREFIX}.q_norm.weight", "storage": payloads.storage[
                f"{PREFIX}.q_norm.weight"],
                "payload": _fingerprint(_codes_bytes(payloads.q_norm, 2))},
            "kv_norm": {"name": f"{PREFIX}.kv_norm.weight", "storage": payloads.storage[
                f"{PREFIX}.kv_norm.weight"],
                "payload": _fingerprint(_codes_bytes(payloads.kv_norm, 2))},
        },
        "storage": dict(payloads.storage),
        "mapping": {"files": [{"path": path, "mmap_bytes": size}
                              for path, size in sorted(files.items())],
                    "file_mmap_bytes": sum(files.values()),
                    "bound_tensor_bytes": sum(tensor.length for tensor in descriptors),
                    "oracle_pread_bytes": sum(read["length"] for read in payloads.reads),
                    "read_intervals": list(payloads.reads)},
    }
    return evidence, expectations


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *, shape=None,
        test_shape=False):
    """Return evidence only after independent reads and every production comparison passes."""
    shape = MODEL_SHAPE if shape is None else shape
    if isinstance(executables, (str, os.PathLike)):
        executables = [executables]
    executables = [Path(path).absolute() for path in executables]
    if not executables:
        raise ConsumptionError("argument", "at least one executor is required")
    for executable in executables:
        if not executable.is_file():
            raise ConsumptionError("io", f"executor is not a file: {executable}")

    snapshot = bounded.inspect_checkpoint(checkpoint, reference)
    _dimensions(snapshot, shape)
    descriptors = tensor_descriptors(snapshot, shape)
    verify_descriptors(snapshot, descriptors)
    start = _evidence_identity(snapshot, descriptors, executables, reference)
    rechecked = bounded.inspect_checkpoint(checkpoint, reference)
    if (rechecked.root != snapshot.root or rechecked.revision != snapshot.revision
            or rechecked.expected != snapshot.expected
            or rechecked.tensors != snapshot.tensors):
        raise ConsumptionError(
            "identity", "checkpoint metadata changed between the initial inspection "
                        "and the start snapshot")
    if tensor_descriptors(rechecked, shape) != descriptors:
        raise ConsumptionError(
            "identity", "checkpoint descriptor metadata changed after the start snapshot")
    evidence, expectations = _fresh_evidence(snapshot, descriptors, shape=shape,
                                             test_shape=test_shape)
    executor_records, comparisons = verify(snapshot, expectations, descriptors, executables,
                                           shape=shape, test_shape=test_shape)
    end = _evidence_identity(snapshot, descriptors, executables, reference)
    if start != end:
        raise ConsumptionError(
            "identity", "source, executor, checkpoint metadata or stat identity drifted "
                        "during the evidence window")
    command = [sys.executable, str(Path(__file__).resolve()), str(snapshot.root)]
    for executable in executables:
        command += ["--exe", str(executable)]
    command += ["--reference", str(Path(reference).absolute())]
    return {"plan": "P0038", "decision": "D0030", "pass": True, **start["git"], **evidence,
            "sources": start["sources"], "binaries": start["binaries"],
            "evidence_window": {
                "stable": True, "start": start, "end": end,
                "policy": "fresh-process import gate, source closure before/after import "
                          "and across the run, executor bytes/stats, checkpoint and "
                          "reference configs, and selected-shard header/stat identity",
                "recheck": "checkpoint metadata re-inspected after the start snapshot "
                           "and matched the initial snapshot",
                "proves": "For the stable, non-concurrent evidence window, no required "
                          "reference/loader module was preloaded; each imported module "
                          "origin and source hash comes from the captured disk closure; "
                          "source files and executor bytes are unchanged; checkpoint and "
                          "reference configs and selected-shard headers/stats are "
                          "unchanged. It does not prove bytecode equivalence, concurrent "
                          "atomicity, or changes outside this window."},
            "oracle": {"source": "computed", "calls": len(expectations),
                       "reuse": "ordinary, trace and every executor share each case"},
            "executors": executor_records,
            "comparison_policy": "finite/Inf/signed-zero bit-exact; NaN by stage numeric class",
            "comparisons": {"total": comparisons}, "command": command}


def _validate_report_target(checkpoint, json_path):
    target = json_path.absolute()
    if os.path.lexists(target):
        raise ConsumptionError("argument", f"report target already exists: {target}")
    try:
        inside = target.resolve().is_relative_to(Path(checkpoint).resolve())
    except OSError as exc:
        raise ConsumptionError("io", f"cannot resolve report target: {exc}") from None
    if inside:
        raise ConsumptionError("argument", f"report target is inside checkpoint: {target}")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", required=True, action="append", type=Path,
                        help="file-mapping attention projection executor; repeat to share one oracle")
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--json", dest="json_path", type=Path)
    args = parser.parse_args(argv)
    try:
        target = _validate_report_target(args.checkpoint, args.json_path) if args.json_path else None
        report = run(args.checkpoint, args.exe, args.reference)
        if target:
            report["command"] += ["--json", str(target)]
            with target.open("x", encoding="utf-8") as output:
                output.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    except ConsumptionError as exc:
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io") else 1
    except OSError as exc:
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    print(f"P0038 checkpoint {report['revision']}: D={MODEL_SHAPE[0]} R={MODEL_SHAPE[1]} "
          f"A={MODEL_SHAPE[2]} L={MODEL_SHAPE[3]}; {len(report['executors'])} executor(s); "
          f"{report['comparisons']['total']} comparisons; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
