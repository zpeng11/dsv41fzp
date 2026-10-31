#!/usr/bin/env python3
"""P0057 layer.20 ratio-1 main-KV/index-K checkpoint binding and parity.

Only the four layer.20 BF16 tensors that produce the ratio-1 main KV row and
index K row are selected by name.  Each tensor is read as one exact bounded
interval after its own shard header and the fixed MODEL layout have passed.
No unrelated shard, query, retrieval, ``wgate`` or ``attn.wkv`` material is
opened.

One fresh ``ref/ratio1_kv.py`` trace is evaluated per artificial finite BF16
input, and that observed reference is reused by the ordinary and full-trace
executor modes of every ``--exe``.  The executor wire carries only the formal
rows plus the contracted trace seams; both BF16 reconstructions are compared
in Python through the accepted dequantizers.

``stage="formal"`` requires a clean checkout with the complete model shape,
``test_shape=False`` and a stable source/executor/checkpoint window.
``stage="worktree"`` is explicitly non-formal.  Exit: 0 pass, 1 validation or
parity failure, 2 argument, I/O, dirty, or identity failure; never skip.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import marshal
import os
from pathlib import Path
import platform
import re
import sys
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
_EXTERNAL_REFERENCE = ("ref.ratio1_kv", "ref.dequant")
_EXTERNALLY_LOADED = [name for name in _EXTERNAL_REFERENCE
                      if name in sys.modules]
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

_EXTRA_FRESH = ("ref.ratio1_kv", "ref.dequant")

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import dequant as ref_dequant  # noqa: E402
    from ref import ratio1_kv as ref_ratio1  # noqa: E402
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

PLAN = "P0057"
LAYER = 20
PROTOCOL = "ratio1-kv-ckpt-v1"
MODEL_SHAPE = (5120, 512, 128)  # (D, L, I)
SMALL_SHAPES = ((32, 96, 64), (32, 128, 96))
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 1, 63

WKV = "layers.20.attn.compressor.wkv.weight"
NORM = "layers.20.attn.compressor.norm.weight"
WK = "layers.20.attn.indexer.wk.weight"
KNORM = "layers.20.attn.indexer.k_norm.weight"
TENSOR_ORDER = (WKV, NORM, WK, KNORM)
SHORT = {WKV: "wkv", NORM: "norm", WK: "wk", KNORM: "knorm"}
STORAGE = {WKV: "BF16", NORM: "BF16", WK: "BF16", KNORM: "BF16"}
RUNTIME = {WKV: "bfloat16", NORM: "bfloat16", WK: "bfloat16",
           KNORM: "bfloat16"}
DTYPE_TOKEN = {name: "bf16" for name in TENSOR_ORDER}
DTYPE = DTYPE_TOKEN

FORMAL_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales")
TRACE_FIELDS = ("latent_bf16", "main_rotated_bf16", "index_projected_bf16",
                "index_normalized_bf16", "index_rotated_bf16")
RECON_FIELDS = ("main_reconstructed_bf16", "index_reconstructed_bf16")
FIELD_WIDTH = {"main_packed": 1, "main_scales": 1, "index_packed": 1,
               "index_scales": 1, "latent_bf16": 2, "main_rotated_bf16": 2,
               "index_projected_bf16": 2, "index_normalized_bf16": 2,
               "index_rotated_bf16": 2, "main_reconstructed_bf16": 2,
               "index_reconstructed_bf16": 2}
HEADER_FIELDS = ("op", "test", "d", "l", "i", "steps", "trace", "layer")
_DECIMAL = re.compile(r"^[0-9]+$")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXTRA_SOURCES_REL = ("tests/attn/ratio1_kv_ckpt_exec.cpp",
                      "tests/attn/ratio1_kv_production_fixture.h")
_EXTRA_SOURCES = tuple(ROOT / relative for relative in _EXTRA_SOURCES_REL)
_EXTRA_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _EXTRA_SOURCES
}


def _shape(shape):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise ConsumptionError("argument", "shape must contain D, L, I") from error
    if len(dimensions) != 3:
        raise ConsumptionError("argument", "shape must contain D, L, I")
    for name, value in zip(("D", "L", "I"), dimensions):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConsumptionError(
                "argument", f"{name} must be a positive integer")
    dim, head, index = dimensions
    if head < 64 or head % 16 or head > 1 << 24:
        raise ConsumptionError(
            "argument", "L must be at least 64, a multiple of 16 and at most 2**24")
    if index < 64 or index % 32 or index > 1 << 24:
        raise ConsumptionError(
            "argument", "I must be at least 64, a multiple of 32 and at most 2**24")
    return dim, head, index


def expected_layout(shape=MODEL_SHAPE):
    """Return {tensor name: (runtime, shape, storage, bytes)} in fixed order."""
    dim, head, index = _shape(shape)
    return {
        WKV: (RUNTIME[WKV], (head, dim), STORAGE[WKV], head * dim * 2),
        NORM: (RUNTIME[NORM], (head,), STORAGE[NORM], head * 2),
        WK: (RUNTIME[WK], (index, head), STORAGE[WK], index * head * 2),
        KNORM: (RUNTIME[KNORM], (index,), STORAGE[KNORM], index * 2),
    }


def _selected_snapshot(checkpoint, reference, shape):
    """Validate configs, index and only the four selected shard headers."""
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
                "P0057 fixed layer.20 binding", None)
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
    """Bind the four selected tensors and verify exact BF16 widening."""
    shape = _shape(shape)
    root, revision, descriptors = _selected_snapshot(checkpoint, reference, shape)
    tensors = {}
    for name in TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        codes = base._codes_from_bytes(data, name)
        if len(codes) != base._product(descriptor.shape):
            raise ConsumptionError(
                "row_layout", f"{name}: payload element count mismatch")
        _, widened_sha = base._widen_bf16(codes, name)
        tensors[name] = TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return Binding(root, revision, shape, tensors)


def input_tokens(steps, shape=MODEL_SHAPE):
    """Construct one reproducible finite BF16 token row per position."""
    dim, head, _ = _shape(shape)
    return base.input_tokens(steps, (dim, head))


def _field_counts(shape):
    _, head, index = _shape(shape)
    return {"main_packed": head // 2, "main_scales": head // 16,
            "index_packed": index // 2, "index_scales": index // 32,
            "latent_bf16": head, "main_rotated_bf16": head,
            "index_projected_bf16": index, "index_normalized_bf16": index,
            "index_rotated_bf16": index,
            "main_reconstructed_bf16": head,
            "index_reconstructed_bf16": index}


def _names(trace):
    return FORMAL_FIELDS + (TRACE_FIELDS if trace else ())


def _reconstruct(record, shape):
    _, head, index = _shape(shape)
    main = ref_dequant.dequantize_main_kv(
        ref_dequant.Tensor(tuple(record["main_packed"]), (head // 2,)),
        ref_dequant.Tensor(tuple(record["main_scales"]), (head // 16,)),
        output="bf16").data
    index_row = ref_dequant.dequantize_index_k(
        ref_dequant.Tensor(tuple(record["index_packed"]), (index // 2,)),
        ref_dequant.Tensor(tuple(record["index_scales"]), (index // 32,)),
        output="bf16").data
    return {"main_reconstructed_bf16": main,
            "index_reconstructed_bf16": index_row}


def _oracle_trace(token, position, params, shape):
    dim, head, index = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_ratio1.trace_ratio1_kv(token, position, params)
    return ref_ratio1._ratio1_kv(
        token, position, params, dim=dim, head_dim=head,
        index_head_dim=index, observe=True)


def oracle_steps(tokens, binding, steps, shape=MODEL_SHAPE):
    """Evaluate one fresh observed reference per input; no state is carried."""
    dim, head, index = _shape(shape)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps != len(tokens):
        raise ConsumptionError("argument", "tokens and steps disagree")
    if len(tokens) != steps or not MIN_STEPS <= steps <= MAX_STEPS:
        raise ConsumptionError("argument", "steps are outside the accepted range")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise ConsumptionError("input", "token length does not match D")
        base._widen_bf16(token, f"input[{position}]")
    params = ref_ratio1.Ratio1KvParams(
        binding.tensors[WKV].codes, binding.tensors[NORM].codes,
        binding.tensors[WK].codes, binding.tensors[KNORM].codes)
    counts = _field_counts(shape)
    records = []
    for position, token in enumerate(tokens):
        try:
            trace = _oracle_trace(token, position, params, shape)
            output = trace.output
            if output.position != position:
                raise ValueError("returned position differs from the input")
            record = {"position": position}
            for name in FORMAL_FIELDS:
                record[name] = tuple(getattr(output, name))
            for name in TRACE_FIELDS:
                record[name] = tuple(getattr(trace, name))
            for name in (*FORMAL_FIELDS, *TRACE_FIELDS):
                if len(record[name]) != counts[name]:
                    raise ValueError(f"{name} length does not match its metadata")
            record.update(_reconstruct(record, shape))
            records.append(record)
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError(
                "oracle", f"position {position}: {error}") from None
    return records


def request(binding, tokens, steps, trace, test_shape=False):
    """Build the strict executor request for one ordinary or trace mode."""
    dim, head, index = _shape(binding.shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(tokens) != steps:
        raise ConsumptionError("argument", "token count does not match steps")
    lines = [f"{PROTOCOL} head op=run test={int(bool(test_shape))} d={dim} "
             f"l={head} i={index} steps={steps} trace={trace} layer={LAYER}"]
    for number, name in enumerate(TENSOR_ORDER):
        lines.append(f"file {number} {os.fsencode(binding.tensors[name].path).hex()}")
    for number, name in enumerate(TENSOR_ORDER):
        tensor = binding.tensors[name]
        lines.append(f"{SHORT[name]} {DTYPE_TOKEN[name]} {name} {number} "
                     f"{tensor.offset} {tensor.length}")
    for position, token in enumerate(tokens):
        if len(token) != dim:
            raise ConsumptionError("input", "token width differs from D")
        base._widen_bf16(token, f"input[{position}]")
        lines.append(f"input {position} "
                     + " ".join(f"{code:04x}" for code in token))
    return "\n".join(lines) + "\n"


def _decimal(text, name):
    if _DECIMAL.fullmatch(text) is None:
        raise ConsumptionError("protocol", f"{name} is not unsigned decimal")
    if len(text) > 1 and text[0] == "0":
        raise ConsumptionError("protocol", f"{name} is not canonical decimal")
    return int(text)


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


def _parse_segments(parts, names, counts):
    if len(parts) != len(names):
        raise ConsumptionError(
            "protocol", f"expected {len(names)} fields, got {len(parts)}")
    values = {}
    for part, name in zip(parts, names):
        prefix = name + "="
        if not part.startswith(prefix):
            raise ConsumptionError(
                "protocol", f"field order mismatch: expected {name}")
        value = part[len(prefix):]
        values[name] = base._decode(value, name, counts[name], FIELD_WIDTH[name])
    return values


def read_response(text, binding, steps, trace=0, test_shape=False):
    """Validate the strict executor response and decode one record per step."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ConsumptionError("argument", "steps must be a positive integer")
    if not text.endswith("\n") or "\r" in text:
        raise ConsumptionError(
            "protocol", "response must be LF-terminated without CR")
    lines = text[:-1].split("\n")
    if any(line == "" for line in lines):
        raise ConsumptionError("protocol", "response contains an empty line")
    dim, head, index = _shape(binding.shape)
    if len(lines) != 5 + steps:
        raise ConsumptionError(
            "protocol", f"expected {5 + steps} response lines, got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 10 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["layer"] != str(LAYER):
        raise ConsumptionError("protocol", "response op or layer mismatch")
    if fields["test"] not in ("0", "1") or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response test/trace must be 0 or 1")
    for name, wanted in (("test", int(bool(test_shape))), ("d", dim),
                         ("l", head), ("i", index), ("steps", steps),
                         ("trace", trace)):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    for number, name in enumerate(TENSOR_ORDER):
        parts = lines[number + 1].split(" ")
        if len(parts) != 8 or parts[:2] != [PROTOCOL, "tensor"]:
            raise ConsumptionError("protocol", f"tensor echo {name} malformed")
        echo = _ordered_fields(
            parts[2:], ("key", "name", "dtype", "file", "offset", "length"))
        tensor = binding.tensors[name]
        if (echo["key"] != SHORT[name] or echo["name"] != name
                or echo["dtype"] != DTYPE_TOKEN[name]
                or _decimal(echo["file"], "file") != number
                or _decimal(echo["offset"], "offset") != tensor.offset
                or _decimal(echo["length"], "length") != tensor.length):
            raise ConsumptionError(
                "protocol", f"{name}: tensor echo differs from binding")
    counts = _field_counts(binding.shape)
    names = _names(trace)
    results = []
    for position in range(steps):
        parts = lines[5 + position].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[0] != PROTOCOL:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        meta = _ordered_fields(words[1:], ("step", "position"))
        step = _decimal(meta["step"], "step")
        declared = _decimal(meta["position"], "position")
        if step != position or declared != position:
            raise ConsumptionError(
                "protocol", f"step {position}: progression mismatch")
        record = {"position": position}
        record.update(_parse_segments(parts[1:], names, counts))
        results.append(record)
    return results


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Compare formal rows, trace seams and both independent reconstructions."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        if got["position"] != want["position"]:
            raise ConsumptionError("protocol", "step position mismatch")
        stage = {}
        for name in _names(trace):
            stage[name] = base._compare_values(
                f"step {want['position']}.{name}", want[name], got[name],
                FIELD_WIDTH[name])
        rebuilt = _reconstruct(got, shape)
        for name in RECON_FIELDS:
            stage[name] = base._compare_values(
                f"step {want['position']}.{name}", want[name], rebuilt[name],
                FIELD_WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total, reports


def _binding_report(binding):
    report = {}
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        report[SHORT[name]] = {
            "name": name, "path": tensor.path, "offset": tensor.offset,
            "length": tensor.length, "dtype": tensor.dtype,
            "shape": list(tensor.shape), "elements": len(tensor.codes),
            "payload": {"sha256": tensor.payload_sha256,
                        "storage": STORAGE[name]},
            "widening": {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"},
            "reads": [tensor.read],
        }
    return report


def _hex_values(values, width):
    digits = width * 2
    return [f"{value:0{digits}x}" for value in values]


def _step_report(record):
    report = {"position": record["position"]}
    for name in (*FORMAL_FIELDS, *TRACE_FIELDS, *RECON_FIELDS):
        report[name] = _hex_values(record[name], FIELD_WIDTH[name])
    return report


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


def _write_artifact(directory, name, data):
    path = directory / name
    with path.open("xb") as output:
        output.write(data)
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def _attach_request(process, request_text):
    encoded = request_text.encode("utf-8")
    process["request_utf8"] = request_text
    process["request_sha256"] = hashlib.sha256(encoded).hexdigest()
    process["request_bytes"] = len(encoded)
    return process


def _save_process(directory, number, trace, request_text, process):
    if directory is None or process is None:
        return []
    stem = f"exec{number}-trace{trace}"
    files = [_write_artifact(directory, f"{stem}.request.txt",
                             request_text.encode("utf-8"))]
    for name in ("stdout", "stderr"):
        try:
            raw = bytes.fromhex(process.get(name + "_bytes", ""))
        except ValueError:
            raw = b""
        files.append(_write_artifact(directory, f"{stem}.{name}.bin", raw))
    record = {key: process.get(key) for key in
              ("context", "argv", "status", "returncode", "completed",
               "failure", "request_sha256", "request_bytes", "environment")}
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files.append(_write_artifact(directory, f"{stem}.process.json", payload))
    return files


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
        "source": "tools/ckpt_ratio1_kv.py", "loader": "source-only"}
    return current


def _source_records():
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    extras = ((_SELF_PATH, _SELF_SHA256, "tools/ckpt_ratio1_kv.py"),)
    extras += tuple(
        (path, _EXTRA_SOURCES_INITIAL[path], relative)
        for path, relative in zip(_EXTRA_SOURCES, _EXTRA_SOURCES_REL))
    for path, loaded, relative in extras:
        if not path.is_file():
            raise ConsumptionError("io", f"required source file is missing: {relative}")
        if loaded is None:
            raise ConsumptionError(
                "identity", f"source appeared after import: {relative}")
        sha256 = base._file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    return sources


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
    ("oracle_steps", None, "oracle_steps"),
    ("request", None, "request"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("_reconstruct", None, "_reconstruct"),
    ("ref.ratio1_kv.trace_ratio1_kv", ref_ratio1, "trace_ratio1_kv"),
    ("ref.ratio1_kv.ratio1_kv", ref_ratio1, "ratio1_kv"),
    ("ref.ratio1_kv._ratio1_kv", ref_ratio1, "_ratio1_kv"),
    ("ref.dequant.dequantize_main_kv", ref_dequant,
     "dequantize_main_kv"),
    ("ref.dequant.dequantize_index_k", ref_dequant,
     "dequantize_index_k"),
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
        try:
            fingerprint = hashlib.sha256(marshal.dumps(code)).hexdigest()
        except (ValueError, TypeError) as error:
            raise ConsumptionError(
                "identity", f"cannot fingerprint callable {label}: {error}") from None
        report[label] = {
            "module": __name__ if module is None else getattr(
                module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": fingerprint,
        }
    return report


def _identity(checkpoint, descriptors, executables, reference):
    try:
        self_code = _self_source_check()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(),
            "modules": _modules(), "callables": _callable_identity(),
            "self_code": self_code,
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(
                checkpoint, descriptors, reference)}


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256 for name in TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in TENSOR_ORDER:
        _, read = base._read_interval(binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")


def _modules():
    try:
        current = _module_identities()
    except ConsumptionError:
        raise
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


def _callable_initial():
    return _callable_state(_CALLABLE_TARGETS)


_CALLABLE_INITIAL = _callable_initial()


def _self_source_check():
    """Prove the executing module code and every definition match the source."""
    source = _SELF_PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != _SELF_SHA256:
        raise RuntimeError("tool source changed before the execution self-check")
    compiled = compile(source, str(_SELF_PATH), "exec", dont_inherit=True)
    if _MODULE_FRAME_CODE != compiled:
        raise RuntimeError(
            "executing module code does not match the current source")
    functions, classes = {}, {}
    for name, value in globals().items():
        if isinstance(value, types.FunctionType) and value.__module__ == __name__:
            functions[name] = value
        elif (isinstance(value, type)
              and getattr(value, "__module__", None) == __name__):
            classes[name] = value
    if not functions:
        raise RuntimeError("tool self-check found no executing functions")
    top = {item.co_name: item for item in compiled.co_consts
           if isinstance(item, types.CodeType)}
    for name, function in functions.items():
        expected = top.get(name)
        if expected is None or function.__code__ != expected:
            raise RuntimeError(
                f"executing function does not match its source: {name}")
    for name, klass in classes.items():
        class_code = top.get(name)
        if class_code is None:
            raise RuntimeError(
                f"executing class does not match its source: {name}")
        methods = {item.co_name: item for item in class_code.co_consts
                   if isinstance(item, types.CodeType)}
        for member_name, member in vars(klass).items():
            if not isinstance(member, types.FunctionType):
                continue
            expected = methods.get(member_name)
            if expected is None or member.__code__ != expected:
                raise RuntimeError(
                    f"executing method does not match its source: "
                    f"{name}.{member_name}")
    return {"path": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
            "functions": len(functions), "classes": len(classes),
            "module_code_matches_source": True,
            "code_matches_source": True}


def _executor_list(executables, asan_exes):
    paths = []
    flags = {}
    values = []
    for item in executables:
        values.append((item, False))
    for item in asan_exes:
        values.append((item, True))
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


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, test_shape=False,
        artifacts=None, asan_exes=(), asan_preload=None,
        executor_env=None, progress=None):
    """Run the fixed layer.20 dual-row consumption; formal requires clean state."""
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
                              "byteorder": sys.byteorder}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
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
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        if isinstance(asan_exes, (str, os.PathLike)):
            asan_exes = [asan_exes]
        executables, is_asan = _executor_list(executables, asan_exes)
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
            report["artifacts"] = {"directory": str(artifact_directory),
                                   "raw": "request/stdout/stderr/process records"}
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference)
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
            shape={"dim": shape[0], "head_dim": shape[1],
                   "index_head_dim": shape[2]})
        report["binding"] = _binding_report(binding)
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic BF16 recipe",
            "semantics": "artificial finite BF16 token activations; one "
                         "independent row per position, never a prior step output",
        }
        report["inputs"] = [
            {"position": position, "elements": shape[0],
             "codes": [f"{code:04x}" for code in token],
             "sha256": base._bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
        digests = _payload_digests(binding)
        note("binding", tensors=len(TENSOR_ORDER))

        current_stage = "identity_start"
        start = _identity(checkpoint, descriptors, executables, reference)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "binding_verify"
        _verify_payloads(binding, digests)
        base._boundary(
            report, start,
            _identity(checkpoint, descriptors, executables, reference),
            "binding_verify")

        current_stage = "oracle_before"
        base._boundary(
            report, start,
            _identity(checkpoint, descriptors, executables, reference),
            "oracle_before")
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, shape)
        report["oracle"] = {
            "source": "ref/ratio1_kv.py::trace_ratio1_kv; full shape uses the "
                      "public entry, synthetic shapes use the same-core observe entry",
            "calls": steps, "ordinary_calls": 0, "trace_calls": steps,
            "reused_for_ordinary_steps": steps,
            "reuse": "one fresh observed reference per input shared by "
                     "ordinary/trace and every executor",
            "steps": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        base._boundary(
            report, start,
            _identity(checkpoint, descriptors, executables, reference),
            "oracle_after")
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        total = 0
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": base._file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            report["executors"].append(record)
            environment = dict(env_by_path.get(str(executable), {}))
            if asan and preload is not None:
                environment["LD_PRELOAD"] = str(preload)
            child_env = environment or None
            for trace in (0, 1):
                current_stage = f"executor_before:{executable}:trace={trace}"
                base._boundary(
                    report, start,
                    _identity(checkpoint, descriptors, executables, reference),
                    current_stage)
                _verify_payloads(binding, digests)
                request_text = request(binding, tokens, steps, trace, test_shape)
                current_stage = f"execute:{executable}:trace={trace}"
                try:
                    process = base._execute(
                        executable, request_text, current_stage, child_env)
                except EvidenceError as error:
                    failed = error.report.get("process") if error.report else None
                    if failed is not None:
                        _attach_request(failed, request_text)
                        report["processes"].append(failed)
                        try:
                            artifact_files.extend(_save_process(
                                artifact_directory, number, trace,
                                request_text, failed))
                        except OSError:
                            pass
                    raise
                _attach_request(process, request_text)
                report["processes"].append(process)
                artifact_files.extend(_save_process(
                    artifact_directory, number, trace, request_text, process))
                mode = {"trace": trace, "asan": asan, "process": process,
                        "pass": False}
                record["modes"].append(mode)
                current_stage = f"executor_after:{executable}:trace={trace}"
                base._boundary(
                    report, start,
                    _identity(checkpoint, descriptors, executables, reference),
                    current_stage)
                _verify_payloads(binding, digests)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = read_response(
                    process["stdout"], binding, steps, trace, test_shape)
                comparisons, fields = compare_run(
                    parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        end = _identity(checkpoint, descriptors, executables, reference)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        report["evidence_window"].update(end=end, stable=True)
        evidence_class = base._evidence_class(stage, test_shape)
        formal_clean = bool(stage == "formal" and not test_shape
                            and not end["git"]["dirty"]
                            and report["evidence_window"]["stable"])
        if formal_clean:
            evidence_class = "formal_clean"
        if artifact_directory is not None:
            report["artifacts"].update(
                files=artifact_files,
                raw="request/stdout/stderr/process records")
        report.update(
            {"pass": True, **end["git"], "payload_digests": digests,
             "comparisons": {"total": total}, "formal_clean": formal_clean,
             "evidence_class": evidence_class})
        note("done", comparisons=total, evidence_class=evidence_class)
        _callable_identity()
        return report
    except ConsumptionError as error:
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(files=artifact_files)
        failure = base._failure_report(report, error, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(error.code, error.detail, failure) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(files=artifact_files)
        failure = base._failure_report(report, wrapped, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(wrapped.code, wrapped.detail, failure) from None


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0057 phase={phase}" + (f" {fields}" if fields else ""),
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
                     asan_preload=args.asan_preload, progress=_progress)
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
    print(f"P0057 layer.{LAYER}: {len(TENSOR_ORDER)} tensors; "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


_SELF_CODE = _self_source_check()


if __name__ == "__main__":
    sys.exit(main())
