#!/usr/bin/env python3
"""P0049 fixed layers.2 Compressor checkpoint binding and sequential parity.

The CLI binds only the three `layers.2.attn.compressor` tensors: the two BF16
projection matrices and the post-pool BF16 RMSNorm weight.  Every payload is
read as one exact bounded interval and verified element by element as a BF16
code whose exact FP32 widening is `code << 16`; no FP32 copy is read from disk.

One new `ref/compressor.py::trace_compressor_step` oracle consumes an artificial
finite BF16 token sequence, carrying the actually returned state from step to
step.  The same oracle is reused by the ordinary (`trace=0`) and full-trace
(`trace=1`) executor modes and by every `--exe`.

`stage="formal"` is the only evidence mode that can report `formal_clean`; it
requires a committed clean checkout and a stable identity window.  The internal
`stage="worktree"` mode is explicitly non-formal.  Exit: 0 pass, 1 validation or
parity failure, 2 argument, I/O, dirty, or identity failure; never skip.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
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

# The source closure is fingerprinted before any reference or loader module is
# imported.  The engine-side closure mirrors the actual consumed reference,
# attention, core, quant, include, tool, support and executor sources.
_SOURCE_GLOBS = (
    ("ref", ("*.py",)),
    ("tests/quant", ("*.py",)),
    ("src/attn", ("*.cpp", "*.h")),
    ("src/core", ("*.cpp", "*.h")),
    ("src/quant", ("*.cpp", "*.h")),
    ("include/df", ("**/*.h",)),
)
_SOURCE_EXPLICIT = (
    "VERSION",
    "tools/ckpt_compressor.py",
    "tools/ckpt_expert.py",
    "tools/ckpt_inventory.py",
    "tests/core/ckpt_exec_support.h",
    "tests/attn/compressor_ckpt_exec.cpp",
)
_SOURCE_OPTIONAL_GLOBS = (
    ("tests/attn", ("compressor_ckpt_*.cpp", "compressor_ckpt_*.h")),
)
_REQUIRED_FRESH_MODULES = frozenset({
    "ref.compressor", "ref._sparse_attention_math", "ref.formats", "ref.mhc",
    "ref.router", "ref.shared_expert", "ref.expert", "ref.act_quant",
    "ref.compute", "ref.fp8_compute", "tools.ckpt_expert", "tools.ckpt_inventory",
})

PLAN = "P0049"
PREFIX = "layers.2.attn.compressor"
LAYER = 2
MODEL_SHAPE = (5120, 512)
WKV = f"{PREFIX}.wkv.weight"
WGATE = f"{PREFIX}.wgate.weight"
NORM = f"{PREFIX}.norm.weight"
TENSOR_ORDER = (WKV, WGATE, NORM)
SHORT = {WKV: "wkv", WGATE: "wgate", NORM: "norm"}
PROTOCOL = "compressor-ckpt-v1"
MIN_STEPS = 5
MAX_STEPS = 63
DEFAULT_STEPS = 5
EXECUTOR_TIMEOUT = 3600
TRACE_WIDTH = {"pending_kv": 4, "pending_score": 4, "latent": 2,
               "trace_kv": 4, "trace_score": 4, "trace_pooled": 4,
               "trace_norminput": 2}
_HEX = re.compile(r"^[0-9a-f]*$")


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
    for relative, patterns in _SOURCE_OPTIONAL_GLOBS:
        directory = ROOT / relative
        if not directory.is_dir():
            continue
        for pattern in patterns:
            paths.update(path.resolve() for path in directory.glob(pattern)
                         if path.is_file())
    return tuple(sorted(paths, key=str))


def _module_name(relative):
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


_PRELOADED_MODULES = frozenset(sys.modules)
_SOURCE_PATHS = _collect_source_paths()
_DISK_BEFORE_IMPORT = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in _SOURCE_PATHS}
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
_PRELOADED_REQUIRED = sorted(
    (set(_MODULE_PATHS) & _PRELOADED_MODULES) - {__name__})
if _PRELOADED_REQUIRED:
    raise RuntimeError(
        "required reference/loader modules were loaded before this tool; "
        "run the verifier in a fresh process: " + ", ".join(_PRELOADED_REQUIRED))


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
    # The small accepted loader is reused; importing a whole old verification
    # tool here would run its own fresh-process gate against these imports.
    from tools import ckpt_expert as bounded  # noqa: E402
    import ref.compressor as ref_compressor  # noqa: E402
    from ref import formats as ref_formats  # noqa: E402
finally:
    sys.meta_path.remove(_SOURCE_ONLY_FINDER)
del _path, _relative, _name

_DISK_AFTER_IMPORT = {
    path: hashlib.sha256(path.read_bytes()).hexdigest() for path in _SOURCE_PATHS}
if _DISK_BEFORE_IMPORT != _DISK_AFTER_IMPORT:
    _changed = sorted(str(path) for path in _DISK_BEFORE_IMPORT
                      if _DISK_BEFORE_IMPORT[path] != _DISK_AFTER_IMPORT.get(path))
    raise RuntimeError(f"source changed during Compressor imports: {_changed[:3]}")


def _module_path(module):
    path = getattr(module, "__file__", None)
    return None if path is None else Path(path).resolve()


def _module_identities():
    identities = {}
    for name in sorted((set(sys.modules) & set(_MODULE_PATHS)) - {__name__}):
        module = sys.modules[name]
        path = _module_path(module)
        expected = _MODULE_PATHS[name]
        if path is None or path != expected or path.suffix != ".py":
            raise RuntimeError(f"required Compressor module origin differs: {name}")
        loader = getattr(module, "__loader__", None)
        spec = getattr(module, "__spec__", None)
        if (not isinstance(loader, _SourceOnlyLoader) or loader.path != expected
                or loader.fullname != name or spec is None
                or spec.loader is not loader or Path(spec.origin).resolve() != expected):
            raise RuntimeError(f"required Compressor module loader differs: {name}")
        source_hash = _DISK_BEFORE_IMPORT.get(path)
        if source_hash is None:
            raise RuntimeError(f"required Compressor module is outside the closure: {name}")
        identities[name] = {
            "origin": str(path), "source_sha256": source_hash,
            "preloaded_before_import": False,
            "source": path.relative_to(ROOT).as_posix(), "loader": "source-only",
        }
    missing = sorted(_REQUIRED_FRESH_MODULES - set(identities))
    if missing:
        raise RuntimeError(f"required Compressor modules were not imported: {missing}")
    return identities


IMPORT_MODULE_IDENTITIES = _module_identities()
_IMPORT_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__, sys.modules[name].__spec__)
    for name in IMPORT_MODULE_IDENTITIES
}


ConsumptionError = bounded.ConsumptionError


class EvidenceError(ConsumptionError):
    def __init__(self, code, detail, report=None):
        super().__init__(code, detail)
        self.report = report


inv = bounded.inv


@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    path: str
    offset: int
    length: int
    dtype: str
    shape: tuple


@dataclass(frozen=True)
class TensorBinding:
    name: str
    path: str
    offset: int
    length: int
    dtype: str
    shape: tuple
    codes: tuple
    payload_sha256: str
    widened_sha256: str
    read: dict


@dataclass(frozen=True)
class Binding:
    root: Path
    revision: str
    shape: tuple
    tensors: dict


def _product(shape):
    total = 1
    for value in shape:
        total *= value
    return total


def _shape(shape):
    try:
        dim, head_dim = tuple(shape)
    except (TypeError, ValueError) as exc:
        raise ConsumptionError("argument", "shape must be (dim, head_dim)") from exc
    for name, value in (("dim", dim), ("head_dim", head_dim)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError("argument", f"{name} must be a positive integer")
    return dim, head_dim


def expected_layout(shape=MODEL_SHAPE):
    dim, head_dim = _shape(shape)
    matrix = (head_dim, dim)
    return {
        WKV: ("float32", matrix, "BF16", head_dim * dim * 2),
        WGATE: ("float32", matrix, "BF16", head_dim * dim * 2),
        NORM: ("bfloat16", (head_dim,), "BF16", head_dim * 2),
    }


def tensor_descriptors(snapshot, shape=MODEL_SHAPE):
    layout = expected_layout(shape)
    descriptors = {}
    for name in TENSOR_ORDER:
        runtime, wanted_shape, storage, wanted_bytes = layout[name]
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
                or tuple(entry.shape) != wanted_shape
                or entry.end - entry.begin != wanted_bytes):
            raise ConsumptionError("matrix", f"{name}: wrong dtype, shape, or byte length")
        descriptors[name] = TensorDescriptor(
            name, str(Path(shard.path).absolute()),
            shard.data_start + entry.begin, wanted_bytes, entry.dtype,
            tuple(entry.shape))
    return descriptors


def _shard_header(path, expected_length=None):
    path = Path(path).absolute()
    try:
        size = path.stat().st_size
        with path.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ConsumptionError("descriptor", f"short safetensors header: {path}")
            length = int.from_bytes(prefix, "little")
            if length > inv.MAX_HEADER_BYTES or 8 + length > size:
                raise ConsumptionError("descriptor", f"invalid safetensors header extent: {path}")
            raw = source.read(length)
            if len(raw) != length:
                raise ConsumptionError("descriptor", f"short safetensors header: {path}")
    except OSError as exc:
        raise ConsumptionError("io", f"{path}: {exc}") from None
    try:
        header = json.loads(raw.decode("utf-8"),
                            object_pairs_hook=inv._reject_duplicates,
                            parse_constant=inv._reject_constant)
    except (UnicodeError, ValueError, TypeError, inv.CheckError) as exc:
        raise ConsumptionError("descriptor", f"{path}: malformed header: {exc}") from None
    if expected_length is not None and length != expected_length:
        raise ConsumptionError("descriptor", "safetensors header length changed")
    return header, length


def _selected_snapshot(checkpoint, reference, shape):
    """Validate configs/index/shard headers and select only the fixed three tensors."""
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
        names = {bounded._basename(value) for value in weight_map.values()}
        names.update(bounded._basename(path.name) for path in root.iterdir()
                     if path.name.endswith(".safetensors"))
        shards = {name: inv.read_header(root / name) for name in sorted(names)}
        bounded._checked(inv.check_index(index_path, shards))
    except ConsumptionError:
        raise
    except inv.CheckError as exc:
        raise ConsumptionError(exc.code, exc.detail) from None
    except inv.UsageError as exc:
        raise ConsumptionError("argument", str(exc)) from None
    except OSError as exc:
        raise ConsumptionError("io", str(exc)) from None
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ConsumptionError("structure", str(exc)) from None
    observed = {entry.name: (shard, entry)
                for shard in shards.values() for entry in shard.entries}
    layout = expected_layout(shape)
    expected = {}
    selected = {}
    for name in TENSOR_ORDER:
        runtime, wanted_shape, storage, _ = layout[name]
        expected[name] = inv.Expected(name, wanted_shape, (storage,), runtime,
                                      "selected layers.2.attn.compressor binding", None)
        if name in observed:
            selected[name] = observed[name]
    bounded._checked(inv.compare(expected, selected)[0])
    descriptors = {}
    for name in TENSOR_ORDER:
        shard, entry = selected[name]
        _, wanted_shape, storage, wanted_bytes = layout[name]
        if (entry.name != name or entry.dtype != storage
                or tuple(entry.shape) != wanted_shape
                or entry.end - entry.begin != wanted_bytes):
            raise ConsumptionError("matrix", f"{name}: wrong dtype, shape, or byte length")
        descriptors[name] = TensorDescriptor(
            name, str(Path(shard.path).absolute()), shard.data_start + entry.begin,
            wanted_bytes, entry.dtype, tuple(entry.shape))
    return root, root.resolve().name, descriptors


def _read_interval(descriptor, context=None):
    context = context or descriptor.name
    try:
        size = os.path.getsize(descriptor.path)
        if (descriptor.offset < 8 or descriptor.length <= 0
                or descriptor.offset + descriptor.length > size):
            raise ConsumptionError(
                "descriptor", f"{context}: interval [{descriptor.offset},"
                              f"{descriptor.offset + descriptor.length}) is outside {size}")
        fd = os.open(descriptor.path, os.O_RDONLY)
        try:
            data = os.pread(fd, descriptor.length, descriptor.offset)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ConsumptionError("io", f"{context}: {exc}") from None
    if len(data) != descriptor.length:
        raise ConsumptionError(
            "short_read", f"{context}: {len(data)} != {descriptor.length}")
    return data, {"tensor": descriptor.name, "path": descriptor.path,
                  "offset": descriptor.offset, "length": descriptor.length,
                  "sha256": hashlib.sha256(data).hexdigest()}


def _widen_bf16(codes, name):
    """Reject non-finite codes and verify exact BF16 -> FP32 widening per element."""
    if any((code & 0x7F80) == 0x7F80 for code in codes):
        raise ConsumptionError("payload", f"{name}: non-finite BF16 payload")
    widened = []
    for code in codes:
        value = code << 16
        if (value >> 16) != code or ref_formats.fp32_bits_to_bf16(value) != code:
            raise ConsumptionError("widening", f"{name}: element is not an exact BF16 widening")
        widened.append(value)
    raw = b"".join(value.to_bytes(4, "little") for value in widened)
    return tuple(widened), hashlib.sha256(raw).hexdigest()


def _codes_from_bytes(data, name):
    if len(data) % 2:
        raise ConsumptionError("row_layout", f"{name}: BF16 payload is not 2-byte aligned")
    return tuple(int.from_bytes(data[index:index + 2], "little")
                 for index in range(0, len(data), 2))


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE, shape=MODEL_SHAPE):
    """Bind the three fixed tensors and verify every byte and exact BF16 widening."""
    dim, head_dim = _shape(shape)
    root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = _read_interval(descriptor)
        codes = _codes_from_bytes(data, name)
        if len(codes) != _product(descriptor.shape):
            raise ConsumptionError("row_layout", f"{name}: payload element count mismatch")
        _, widened_sha = _widen_bf16(codes, name)
        tensors[name] = TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset, descriptor.length,
            descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    _ = (dim, head_dim)
    return Binding(root, revision, (dim, head_dim), tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    """Construct reproducible finite low-amplitude BF16 tokens, one row per position."""
    dim, _ = _shape(shape)
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 118 + ((index * 5 + position * 3) % 7)
            fraction = (37 * index + 11 * position + 13) % 128
            sign = int((index + position) % 5 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


def initial_state(shape=MODEL_SHAPE):
    _, head_dim = _shape(shape)
    return 0, (0,) * head_dim, (0,) * head_dim


def _params(binding):
    return ref_compressor.CompressorParams(
        binding.tensors[WKV].codes, binding.tensors[WGATE].codes,
        binding.tensors[NORM].codes)


def _trace(token, position, state, params, shape):
    dim, head_dim = _shape(shape)
    try:
        if shape == MODEL_SHAPE:
            return ref_compressor.trace_compressor_step(token, position, state, params)
        return ref_compressor._compressor_step(
            token, position, state, params, dim=dim, head_dim=head_dim, observe=True)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ConsumptionError("oracle", f"position {position}: {exc}") from None


def oracle_steps(tokens, binding, steps, shape=MODEL_SHAPE):
    """Run exactly one trace call per step, feeding back the actually returned state."""
    dim, head_dim = _shape(shape)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps != len(tokens):
        raise ConsumptionError("argument", "tokens and steps disagree")
    if any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token length does not match D")
    for position, token in enumerate(tokens):
        _widen_bf16(token, f"input[{position}]")
    params = _params(binding)
    next_position, pending_kv, pending_score = initial_state(shape)
    state = ref_compressor.CompressorState(next_position, pending_kv, pending_score)
    results = []
    for position, token in enumerate(tokens):
        trace = _trace(token, position, state, params, shape)
        output = trace.output
        completed = output.latent_bf16 is not None
        if output.state.next_position != position + 1:
            raise ConsumptionError("oracle", f"position {position}: wrong next position")
        if completed != (position % 2 == 1):
            raise ConsumptionError("oracle", f"position {position}: wrong completion phase")
        if (len(output.state.pending_kv_bits) != head_dim
                or len(output.state.pending_score_bits) != head_dim
                or len(trace.kv_projected_bits) != head_dim
                or len(trace.score_projected_bits) != head_dim):
            raise ConsumptionError("oracle", f"position {position}: wrong state or seam length")
        if completed:
            if (output.latent_bf16 is None or len(output.latent_bf16) != head_dim
                    or trace.pooled_bits is None or len(trace.pooled_bits) != head_dim
                    or trace.norm_input_bf16 is None
                    or len(trace.norm_input_bf16) != head_dim):
                raise ConsumptionError("oracle", f"position {position}: incomplete seams")
        elif (trace.pooled_bits is not None or trace.norm_input_bf16 is not None
              or output.latent_bf16 is not None):
            raise ConsumptionError("oracle", f"position {position}: pending seam is present")
        results.append({
            "position": position,
            "next": output.state.next_position,
            "completed": completed,
            "pending_kv": tuple(output.state.pending_kv_bits),
            "pending_score": tuple(output.state.pending_score_bits),
            "latent": None if output.latent_bf16 is None else tuple(output.latent_bf16),
            "kv": tuple(trace.kv_projected_bits),
            "score": tuple(trace.score_projected_bits),
            "pooled": None if trace.pooled_bits is None else tuple(trace.pooled_bits),
            "norminput": None if trace.norm_input_bf16 is None
                          else tuple(trace.norm_input_bf16),
        })
        state = output.state  # the actual returned state, never an expected substitute
    return results


def _hex_codes(values, width):
    digits = width * 2
    return "".join(f"{int(value):0{digits}x}" for value in values)


def build_request(binding, tokens, steps, trace, test_shape=False):
    """Build the executor request; trace selects the ordinary or full-trace mode."""
    dim, head_dim = _shape(binding.shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = 1 if trace else 0
    if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 64:
        raise ConsumptionError("argument", "steps must be an integer in [1, 64]")
    if len(tokens) != steps:
        raise ConsumptionError("argument", "token count does not match steps")
    lines = [f"head op=run test={int(bool(test_shape))} d={dim} l={head_dim} "
             f"steps={steps} trace={trace} layer={LAYER}"]
    for index, name in enumerate(TENSOR_ORDER):
        lines.append(f"file {index} {os.fsencode(binding.tensors[name].path).hex()}")
    for index, name in enumerate(TENSOR_ORDER):
        tensor = binding.tensors[name]
        lines.append(f"{SHORT[name]} bf16 {name} {index} {tensor.offset} {tensor.length}")
    for position, token in enumerate(tokens):
        lines.append(f"input {position} " + " ".join(f"{code:04x}" for code in token))
    return "\n".join(lines) + "\n"


def _pairs(tokens, expected):
    if len(tokens) != len(expected):
        raise ConsumptionError("protocol", "wrong field count")
    fields = {}
    for token in tokens:
        if token.count("=") != 1:
            raise ConsumptionError("protocol", f"malformed field {token!r}")
        name, value = token.split("=", 1)
        if name not in expected or name in fields:
            raise ConsumptionError("protocol", f"unexpected or duplicate field {name}")
        fields[name] = value
    if set(fields) != set(expected):
        raise ConsumptionError("protocol", "missing response field")
    return fields


def _integer(text, name):
    try:
        value = int(text, 10)
    except (TypeError, ValueError) as exc:
        raise ConsumptionError("protocol", f"{name} is not decimal") from exc
    if value < 0:
        raise ConsumptionError("protocol", f"{name} is negative")
    return value


def _decode(value, name, count, width):
    digits = width * 2
    if len(value) != count * digits or not _HEX.fullmatch(value):
        raise ConsumptionError("protocol", f"{name}: wrong length or encoding")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def parse_response(text, binding, steps, trace, test_shape=False):
    """Validate the strict executor response and return one raw-bit record per step."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = 1 if trace else 0
    dim, head_dim = _shape(binding.shape)
    lines = text.splitlines()
    if len(lines) != 4 + steps:
        raise ConsumptionError(
            "protocol", f"expected {4 + steps} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 8 or header[:2] != [PROTOCOL, "request"]:
        raise ConsumptionError("protocol", "malformed response header")
    fields = _pairs(header[2:], {"layer", "test", "d", "l", "steps", "trace"})
    for name, wanted in (("layer", LAYER), ("test", int(bool(test_shape))),
                         ("d", dim), ("l", head_dim), ("steps", steps), ("trace", trace)):
        if _integer(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"response header {name} mismatch")
    for index, name in enumerate(TENSOR_ORDER):
        tokens = lines[1 + index].split(" ")
        if len(tokens) != 8 or tokens[:2] != [PROTOCOL, "tensor"]:
            raise ConsumptionError("protocol", f"malformed tensor echo {index}")
        echo = _pairs(tokens[2:], {"key", "name", "dtype", "file", "offset", "length"})
        tensor = binding.tensors[name]
        if (echo["key"] != SHORT[name] or echo["name"] != name or echo["dtype"] != "bf16"
                or _integer(echo["file"], "file") != index
                or _integer(echo["offset"], "offset") != tensor.offset
                or _integer(echo["length"], "length") != tensor.length):
            raise ConsumptionError("protocol", f"tensor echo {name} differs from binding")
    records = []
    for position in range(steps):
        tokens = lines[4 + position].split(" ", 4)
        if len(tokens) != 5 or tokens[0] != PROTOCOL:
            raise ConsumptionError("protocol", f"step {position}: malformed line")
        if not tokens[1].startswith("step=") or _integer(tokens[1][5:], "step") != position:
            raise ConsumptionError("protocol", f"step {position}: wrong step index")
        if not tokens[2].startswith("next="):
            raise ConsumptionError("protocol", f"step {position}: missing next")
        if not tokens[3].startswith("completed="):
            raise ConsumptionError("protocol", f"step {position}: missing completed")
        next_position = _integer(tokens[2][5:], "next")
        completed = _integer(tokens[3][10:], "completed")
        if completed not in (0, 1):
            raise ConsumptionError("protocol", f"step {position}: invalid completed flag")
        rest = tokens[4]
        if rest.startswith(" ; "):
            rest = rest[3:]
        elif rest.startswith("; "):
            rest = rest[2:]
        else:
            raise ConsumptionError("protocol", f"step {position}: missing field separator")
        segments = rest.split(" ; ")
        values = {}
        for segment in segments:
            if segment.count("=") != 1:
                raise ConsumptionError("protocol", f"step {position}: malformed field")
            name, encoded = segment.split("=", 1)
            if name not in TRACE_WIDTH or name in values:
                raise ConsumptionError("protocol", f"step {position}: unexpected field {name}")
            values[name] = encoded
        required = {"pending_kv", "pending_score"}
        if completed:
            required.add("latent")
        if trace:
            required.update(("trace_kv", "trace_score"))
            if completed:
                required.update(("trace_pooled", "trace_norminput"))
        if set(values) != required:
            raise ConsumptionError("protocol", f"step {position}: wrong field set")
        record = {"position": position, "next": next_position,
                  "completed": bool(completed)}
        for name, encoded in values.items():
            record[name] = _decode(encoded, f"step {position}.{name}",
                                   head_dim, TRACE_WIDTH[name])
        records.append(record)
    return records


def _bits_sha(values, width):
    digest = hashlib.sha256()
    for value in values:
        digest.update(int(value).to_bytes(width, "little"))
    return digest.hexdigest()


def _compare_values(name, expected, actual, width):
    if len(expected) != len(actual):
        raise ConsumptionError("mismatch", f"{name}: length {len(actual)} != {len(expected)}")
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            raise ConsumptionError(
                "mismatch", f"{name}[{index}]: expected {left:#x}, got {right:#x}")
    return {"elements": len(expected),
            "expected_sha256": _bits_sha(expected, width),
            "actual_sha256": _bits_sha(actual, width), "pass": True}


def compare_steps(parsed, expected, trace):
    records = {}
    total = 0
    for want, got in zip(expected, parsed):
        if got["position"] != want["position"]:
            raise ConsumptionError("protocol", "step position mismatch")
        if got["next"] != want["next"]:
            raise ConsumptionError("mismatch", f"step {want['position']}: next mismatch")
        if got["completed"] != want["completed"]:
            raise ConsumptionError("mismatch", f"step {want['position']}: completion mismatch")
        stage = {}
        stage["pending_kv"] = _compare_values(
            f"step{want['position']}.pending_kv", want["pending_kv"], got["pending_kv"], 4)
        stage["pending_score"] = _compare_values(
            f"step{want['position']}.pending_score", want["pending_score"],
            got["pending_score"], 4)
        if want["completed"]:
            stage["latent"] = _compare_values(
                f"step{want['position']}.latent", want["latent"], got["latent"], 2)
        if trace:
            stage["trace_kv"] = _compare_values(
                f"step{want['position']}.trace_kv", want["kv"], got["trace_kv"], 4)
            stage["trace_score"] = _compare_values(
                f"step{want['position']}.trace_score", want["score"], got["trace_score"], 4)
            if want["completed"]:
                stage["trace_pooled"] = _compare_values(
                    f"step{want['position']}.trace_pooled", want["pooled"],
                    got["trace_pooled"], 4)
                stage["trace_norminput"] = _compare_values(
                    f"step{want['position']}.trace_norminput", want["norminput"],
                    got["trace_norminput"], 2)
        total += sum(item["elements"] for item in stage.values())
        records[str(want["position"])] = stage
    return total, records


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stat_identity(path):
    info = Path(path).stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "ctime_ns": info.st_ctime_ns, "ino": info.st_ino, "dev": info.st_dev}


def _file_identity(path):
    path = Path(path).absolute()
    return {"path": str(path), **_stat_identity(path),
            "sha256": _file_sha256(path)}


def _header_identity(path):
    path = Path(path).absolute()
    header, length = _shard_header(path)
    raw = b""
    with path.open("rb") as source:
        prefix = source.read(8 + length)
    raw = prefix
    return {"path": str(path), **_stat_identity(path), "header_length": length,
            "header_sha256": hashlib.sha256(raw).hexdigest()}


def _git_identity(checkpoint=None):
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                                  capture_output=True, text=True, timeout=60).stdout
        sha = git("rev-parse", "HEAD").strip()
        raw = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "-z",
             "--untracked-files=normal"], check=True, capture_output=True,
            timeout=60).stdout
        tokens = raw.split(b"\0")
        entries, index = [], 0
        while index < len(tokens):
            token = tokens[index]
            index += 1
            if not token:
                continue
            if len(token) < 4:
                raise ConsumptionError("identity", "malformed git status entry")
            code, relative = token[:2], os.fsdecode(token[3:])
            entries.append(relative)
            if code[:1] in (b"R", b"C") and index < len(tokens):
                entries.append(os.fsdecode(tokens[index]))
                index += 1
        return {"git_sha": sha, "version": (ROOT / "VERSION").read_text().strip(),
                "dirty": bool(entries), "status_entries": sorted(entries)[:50],
                "excluded_checkpoint_entries": []}
    except ConsumptionError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise ConsumptionError("io", f"cannot record source identity: {exc}") from None


def _source_records():
    records = []
    for path in _SOURCE_PATHS:
        relative = path.relative_to(ROOT).as_posix()
        sha256 = _file_sha256(path)
        loaded = _DISK_BEFORE_IMPORT.get(path)
        if loaded != sha256:
            raise ConsumptionError("identity", f"source changed after import: {relative}")
        records.append({"relative": relative, "path": str(path), "sha256": sha256,
                        "loaded_sha256": loaded})
    return records


def _checkpoint_metadata(root, descriptors, reference):
    root = Path(root).absolute()
    reference_root = Path(reference).absolute()
    index = root / inv.INDEX_NAME
    shards = sorted({Path(item.path) for item in descriptors.values()}, key=str)
    return {
        "root": str(root), "revision": root.resolve().name,
        "index": _file_identity(index),
        "configs": [_file_identity(root / relative) for relative in inv.CONFIG_FILES],
        "reference": {"root": str(reference_root),
                      "configs": [_file_identity(reference_root / relative)
                                  for relative in inv.CONFIG_FILES]},
        "shards": [_header_identity(path) for path in shards],
        "tensors": {name: {"path": item.path, "offset": item.offset,
                           "length": item.length, "dtype": item.dtype,
                           "shape": list(item.shape)}
                    for name, item in descriptors.items()},
    }


def _live_module_identities():
    for name, (module, loader, spec) in _IMPORT_MODULE_OBJECTS.items():
        current = sys.modules.get(name)
        if (current is not module or getattr(current, "__loader__", None) is not loader
                or getattr(current, "__spec__", None) is not spec):
            raise ConsumptionError("identity", f"loaded module identity changed: {name}")
    try:
        identities = _module_identities()
    except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
        raise ConsumptionError("identity", str(exc)) from None
    if identities != IMPORT_MODULE_IDENTITIES:
        raise ConsumptionError("identity", "loaded module origin or loader changed")
    return identities


def _identity(checkpoint, descriptors, executables, reference):
    return {"git": _git_identity(checkpoint), "sources": _source_records(),
            "modules": _live_module_identities(),
            "binaries": [_file_identity(executable) for executable in executables],
            "checkpoint": _checkpoint_metadata(checkpoint, descriptors, reference)}


def _check_clean(require_clean, identity, point):
    if require_clean and identity["git"]["dirty"]:
        raise ConsumptionError("dirty", f"formal evidence {point} snapshot is dirty")


def _boundary(report, start, current, point):
    if current != start:
        raise ConsumptionError("identity", f"source, executor, or checkpoint identity changed at {point}")
    report["evidence_window"].setdefault("boundaries", []).append(
        {"point": point, "stable": True})
    return current


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = _read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError("identity", f"{name}: payload changed during the run")


_ENV_WHITELIST = ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "LSAN_OPTIONS",
                  "MSAN_OPTIONS", "ASAN_SYMBOLIZER_PATH", "DYLD_INSERT_LIBRARIES")


def _execute(executable, request, context, environment=None):
    record = {"context": context, "argv": [str(executable)], "status": None,
              "returncode": None, "stdout": "", "stderr": "", "completed": False,
              "request_sha256": hashlib.sha256(request.encode("utf-8")).hexdigest(),
              "request_bytes": len(request.encode("utf-8"))}
    env = None
    if environment is not None:
        env = dict(os.environ)
        env.update({str(key): str(value) for key, value in environment.items()})
        record["environment"] = {key: env[key] for key in _ENV_WHITELIST if key in env}
    def capture(stdout, stderr):
        for name, value in (("stdout", stdout), ("stderr", stderr)):
            raw = value or b""
            record[name] = raw.decode("utf-8", errors="backslashreplace")
            record[name + "_bytes"] = raw.hex()

    try:
        proc = subprocess.run([str(executable)], input=request.encode("utf-8"),
                              capture_output=True, timeout=EXECUTOR_TIMEOUT, env=env)
    except subprocess.TimeoutExpired as exc:
        capture(exc.stdout, exc.stderr)
        record.update({"status": "timeout", "failure": "timeout"})
        raise EvidenceError("executor", f"{context}: timed out", {"process": record}) from None
    except OSError as exc:
        record.update({"status": "launch", "stderr": str(exc), "failure": "launch"})
        raise EvidenceError("executor", f"{context}: {exc}", {"process": record}) from None
    capture(proc.stdout, proc.stderr)
    record.update({"status": "exited", "returncode": proc.returncode,
                   "completed": True})
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError("executor", f"{context}: exited {proc.returncode}",
                            {"process": record})
    try:
        proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        record["failure"] = "encoding"
        raise EvidenceError("protocol", f"{context}: executor stdout is not UTF-8",
                            {"process": record}) from None
    if proc.stderr:
        record["failure"] = "stderr"
        raise EvidenceError("executor", f"{context}: executor wrote to stderr",
                            {"process": record})
    return record


def _failure_report(report, error, stage):
    result = dict(report)
    result.update({"pass": False, "evidence_class": "none",
                   "failure": {"code": error.code, "detail": error.detail, "stage": stage}})
    if isinstance(error, EvidenceError) and error.report:
        process = error.report.get("process")
        if process is not None and process not in result.setdefault("processes", []):
            result["processes"].append(process)
    return result


def _step_report(step):
    report = {"position": step["position"], "next": step["next"],
              "completed": step["completed"]}
    for name, width in (("pending_kv", 4), ("pending_score", 4),
                        ("latent", 2), ("kv", 4), ("score", 4),
                        ("pooled", 4), ("norminput", 2)):
        values = step[name]
        report[name] = None if values is None else list(
            f"{value:0{width * 2}x}" for value in values)
    return report


def _evidence_class(stage, test_shape):
    if stage == "formal":
        return "formal_clean"
    if test_shape:
        return "synthetic_nonformal"
    return "stage_worktree_nonformal"


def run(checkpoint, executables, reference=inv.DEFAULT_REFERENCE, *, steps=DEFAULT_STEPS,
        stage="formal", shape=MODEL_SHAPE, test_shape=False, executor_env=None,
        progress=None):
    """Run the fixed layer.2 consumption; only formal + clean can report formal_clean."""
    if stage not in ("formal", "worktree"):
        raise ConsumptionError("argument", "stage must be formal or worktree")
    if test_shape and stage == "formal":
        raise ConsumptionError("argument", "synthetic shape cannot be used as formal evidence")
    if stage == "formal" and (tuple(shape) != MODEL_SHAPE or test_shape):
        raise ConsumptionError("argument", "formal evidence fixes the complete model shape")
    dim, head_dim = _shape(shape)
    if test_shape and (dim > 8 or head_dim > 8):
        raise ConsumptionError("argument", "synthetic test shape exceeds the executor bound")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or steps < MIN_STEPS or steps > MAX_STEPS or steps % 2 == 0):
        raise ConsumptionError("argument", "steps must be odd and in [5, 63]")
    require_clean = stage == "formal"

    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "test_shape": bool(test_shape), "steps": steps,
              "evidence_class": "none", "processes": [], "executors": [],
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
        env_by_path = {}
        for key, value in (executor_env or {}).items():
            env_by_path[str(Path(key).absolute())] = dict(value)
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            _widen_bf16(token, f"input[{position}]")
        note("arguments", shape=[dim, head_dim], steps=steps, executors=len(executables))

        current_stage = "identity_initial"
        initial_root, initial_revision, initial_descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(initial_root, initial_descriptors, executables, reference)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        _check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "checkpoint_inspection"
        binding = load_bindings(checkpoint, reference, shape)
        descriptors = {name: TensorDescriptor(
            tensor.name, tensor.path, tensor.offset, tensor.length,
            tensor.dtype, tensor.shape) for name, tensor in binding.tensors.items()}
        report.update({
            "checkpoint": str(binding.root), "revision": binding.revision,
            "layer": LAYER, "shape": {"dim": dim, "head_dim": head_dim},
            "binding": {SHORT[name]: {
                "name": name, "path": binding.tensors[name].path,
                "offset": binding.tensors[name].offset,
                "length": binding.tensors[name].length,
                "dtype": binding.tensors[name].dtype,
                "shape": list(binding.tensors[name].shape),
                "elements": len(binding.tensors[name].codes),
                "payload": {"sha256": binding.tensors[name].payload_sha256,
                            "storage": "BF16"},
                "widening": {"element_rule": "code_bf16 << 16; "
                                            "fp32_bits_to_bf16(widened) == code_bf16",
                             "fp32_sha256": binding.tensors[name].widened_sha256,
                             "pass": True},
                "reads": [binding.tensors[name].read],
            } for name in TENSOR_ORDER},
            "input_recipe": {
                "token": "BF16 uint16=(sign<<15)|(exponent<<7)|fraction; "
                         "exponent=118+((i*5+position*3)%7); "
                         "fraction=(37*i+11*position+13)%128; sign=(i+position)%5==0",
                "semantics": "finite, nonzero, low-amplitude artificial CPU inputs",
                "encoding": "little-endian uint16; one explicit sequence per position",
            },
            "inputs": [{"position": position, "elements": dim,
                        "codes": [f"{code:04x}" for code in token],
                        "sha256": hashlib.sha256(b"".join(
                            code.to_bytes(2, "little") for code in token)).hexdigest()}
                       for position, token in enumerate(tokens)],
            "initial_state": {"next_position": 0,
                              "pending_kv": ["00000000"] * head_dim,
                              "pending_score": ["00000000"] * head_dim},
        })
        note("binding", tensors=len(binding.tensors))

        current_stage = "identity_start"
        start = _identity(checkpoint, descriptors, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding metadata changed "
                            "during checkpoint inspection")
        _check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start
        digests = _payload_digests(binding)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(checkpoint, descriptors, executables, reference),
                  "oracle_before")

        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, shape)
        report["oracle"] = {
            "source": "ref/compressor.py::trace_compressor_step",
            "calls": steps, "ordinary_calls": 0,
            "reuse": "one trace per step shared by ordinary/trace executor modes",
            "steps": [_step_report(step) for step in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(checkpoint, descriptors, executables, reference),
                  "oracle_after")
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        total = 0
        for executable in executables:
            record = {"path": str(executable), "sha256": _file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            for trace_mode in (0, 1):
                current_stage = f"executor_before:{executable.name}:trace={trace_mode}"
                _boundary(report, start, _identity(
                    checkpoint, descriptors, executables, reference),
                    f"executor_before:{executable.name}:trace={trace_mode}")
                _verify_payloads(binding, digests)
                request = build_request(binding, tokens, steps, trace_mode,
                                        test_shape=test_shape)
                current_stage = f"execute:{executable}:trace={trace_mode}"
                process = _execute(executable, request,
                                   f"run {executable} trace={trace_mode}",
                                   environment=env_by_path.get(str(executable)))
                report["processes"].append(process)
                note("executor", path=str(executable), trace=trace_mode,
                     returncode=process["returncode"],
                     stdout_lines=len(process["stdout"].splitlines()))
                mode = {"trace": trace_mode, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"protocol:{executable}:trace={trace_mode}"
                try:
                    parsed = parse_response(process["stdout"], binding, steps,
                                            trace_mode, test_shape=test_shape)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
                current_stage = f"compare:{executable}:trace={trace_mode}"
                try:
                    comparisons, fields = compare_steps(parsed, expected, trace_mode)
                except ConsumptionError as exc:
                    raise EvidenceError(exc.code, exc.detail, {"process": process}) from None
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields, "pass": True})
                current_stage = f"executor_after:{executable.name}:trace={trace_mode}"
                _boundary(report, start, _identity(
                    checkpoint, descriptors, executables, reference),
                    f"executor_after:{executable.name}:trace={trace_mode}")
                _verify_payloads(binding, digests)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_payloads(binding, digests)
        end = _identity(checkpoint, descriptors, executables, reference)
        report["evidence_window"]["end"] = end
        _check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "source, executor, or checkpoint identity drifted")
        command = [sys.executable, str(Path(__file__).resolve()), str(Path(checkpoint).absolute())]
        for executable in executables:
            command += ["--exe", str(executable)]
        command += ["--reference", str(Path(reference).absolute()),
                    "--steps", str(steps), "--stage", stage]
        report.update({"pass": True, **start["git"],
                       "evidence_class": _evidence_class(stage, test_shape),
                       "comparisons": {"total": total}, "command": command,
                       "payload_digests": digests})
        report["evidence_window"]["stable"] = True
        note("done", comparisons=total, evidence_class=report["evidence_class"])
        return report
    except ConsumptionError as exc:
        raise EvidenceError(exc.code, exc.detail,
                            _failure_report(report, exc, current_stage)) from None
    except OSError as exc:
        wrapped = ConsumptionError("io", str(exc))
        raise EvidenceError("io", str(exc),
                            _failure_report(report, wrapped, current_stage)) from None


def _validate_report_target(checkpoint, target):
    target = Path(target).absolute()
    if os.path.lexists(target):
        raise ConsumptionError("argument", f"report target already exists: {target}")
    try:
        inside = target.resolve().is_relative_to(Path(checkpoint).resolve())
    except OSError as exc:
        raise ConsumptionError("io", f"cannot resolve report target: {exc}") from None
    if inside:
        raise ConsumptionError("argument", "report target is inside checkpoint")
    return target


def _write_report(target, report):
    with target.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0049 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], type=Path, required=True)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help="odd token count in [5, 63]")
    parser.add_argument("--stage", choices=("formal", "worktree"), default="formal",
                        help="worktree is explicitly non-formal")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = _validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference, steps=args.steps,
                     stage=args.stage, progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        _write_report(target, report)
    except ConsumptionError as exc:
        report = exc.report if isinstance(exc, EvidenceError) and exc.report else {
            "plan": PLAN, "pass": False, "evidence_class": "none",
            "failure": {"code": exc.code, "detail": exc.detail, "stage": "main"}}
        report["evidence_class"] = "none"
        report["command"] = [sys.executable, *sys.argv]
        if target is not None:
            try:
                _write_report(target, report)
            except OSError as write_error:
                print(f"RESULT FAIL {exc}; report write failed: {write_error}",
                      file=sys.stderr)
                return 2
        print(f"RESULT FAIL {exc}", file=sys.stderr)
        return 2 if exc.code in ("argument", "io", "dirty", "identity") else 1
    except OSError as exc:
        failure = {"plan": PLAN, "pass": False, "evidence_class": "none",
                   "failure": {"code": "io", "detail": str(exc), "stage": "main"},
                   "command": [sys.executable, *sys.argv]}
        if target is not None:
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {exc}", file=sys.stderr)
        return 2
    modes = sum(len(record["modes"]) for record in report["executors"])
    print(f"P0049 checkpoint {report['revision']}: 3 tensors; "
          f"{len(report['executors'])} executor(s), {modes} mode(s); "
          f"{report['comparisons']['total']} value comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
