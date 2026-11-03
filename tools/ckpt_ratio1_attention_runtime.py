#!/usr/bin/env python3
"""P0061 layer.20 ratio-1 Full attention runtime checkpoint integration.

One new runtime reference consumes an artificial finite BF16 sequence from the
canonical empty state.  Its returned ``output.state`` directly enters the next
step; the tool never appends the dual row or rolls the local window itself.
Ordinary, trace and every executor share that reference; only final hidden
permits NaN-class comparison.  Twenty layer.20 tensors and the single ``wo_a``
conversion reuse the accepted P0058 binding and identity conventions.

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


if "tools.ckpt_ratio1_attention" in sys.modules:
    raise RuntimeError("ratio-1 attention helper was loaded before this tool")
previous = _load_helper("tools.ckpt_ratio1_attention",
                        "tools/ckpt_ratio1_attention.py")
base, inv = previous.base, previous.inv
ConsumptionError, EvidenceError = previous.ConsumptionError, previous.EvidenceError

if "ref.ratio1_attention_runtime" in sys.modules:
    raise RuntimeError("ratio-1 attention runtime was loaded before this tool")
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import ratio1_attention_runtime as ref_runtime  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

PLAN = "P0061"
PROGRAM = "ratio1_attention_runtime_ckpt_exec"
PROTOCOL = "p0061-ratio1-attention-runtime-ckpt-v1"
MAGIC = b"P61SEQ01"
LAYER = 20
DEFAULT_STEPS, MIN_STEPS, MAX_STEPS = previous.DEFAULT_STEPS, previous.MIN_STEPS, previous.MAX_STEPS
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
WINDOW, TOPK = previous.WINDOW, previous.TOPK
TENSOR_ORDER, SHORT, STORAGE = (previous.TENSOR_ORDER, previous.SHORT,
                                previous.STORAGE)
CONVERTED_WO_A = previous.CONVERTED_WO_A

STATE_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales",
                "swa_bf16")
FORMAL_FIELDS = ("hidden_bf16", "current_kv_bf16", "selected",
                 "candidate_blocks")
TRACE_FIELDS = ("qr_bf16",)
STEP_META = ("next", "pool_position", "pool_visible")
STEP_ORDER = (*STEP_META, *STATE_FIELDS, *FORMAL_FIELDS)
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "swa_bf16": 2, "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4, "qr_bf16": 2,
}
HEADER_FIELDS = ("op", "layer", "d", "r", "a", "l", "g", "o", "h", "i",
                 "steps", "trace")
WIDTH = FIELD_WIDTH

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXECUTOR_PATH = ROOT / "tests/attn/ratio1_attention_runtime_ckpt_exec.cpp"
_DEFAULT_EXECUTOR_SOURCES = (
    "tests/attn/ratio1_attention_runtime_ckpt_exec.cpp",
)
_EXTRA_GLOBS = (
    ("tests/attn", ("ratio1_attention_runtime_ckpt_*.cpp",
                    "ratio1_attention_runtime_ckpt_*.h")),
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

# Production fixtures included by the executor TU; always part of identity,
# including when --executor-source replaces the default executor set.
_REQUIRED_SOURCES = (
    "tests/attn/ratio1_attention_production_fixture.h",
    "tests/attn/ratio1_kv_production_fixture.h",
)
_REQUIRED_SOURCE_PATHS = tuple(ROOT / relative for relative in _REQUIRED_SOURCES)
_REQUIRED_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _REQUIRED_SOURCE_PATHS
}

_shape = previous._shape
expected_layout = previous.expected_layout
_selected_snapshot = previous._selected_snapshot
load_bindings = previous.load_bindings
input_tokens = previous.input_tokens
verify_conversion = previous.verify_conversion
_load_converted = previous._load_converted
write_descriptor = previous.write_descriptor
_execute_cli = previous._execute_cli
_parse_conversion = previous._parse_conversion
_artifact_guard = previous._artifact_guard
_payload_digests = previous._payload_digests
_verify_payloads = previous._verify_payloads
_binding_report = previous._binding_report
_boundary = previous._boundary
_file_sha256 = previous._file_sha256
_bits_sha = previous._bits_sha
_hex_values = previous._hex_values
_decimal = previous._decimal
_decode_field = previous._decode_field
_compare_nan_class = previous._compare_nan_class
_compare_int32 = previous._compare_int32
_verify_binding_codes = previous._verify_binding_codes
_verify_converted_codes = previous._verify_converted_codes
_counts = previous._counts
_kv_params = previous._kv_params
_attention_params = previous._attention_params
_stat_identity = base._stat_identity

_MODULE_OBJECTS = dict(previous._MODULE_OBJECTS)
_MODULE_OBJECTS[previous.__name__] = (
    previous, previous.__loader__, previous.__spec__)

_CALLABLE_TARGETS = (
    ("_runtime_step", None, "_runtime_step"),
    ("oracle_steps", None, "oracle_steps"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("run", None, "run"),
    ("_source_records", None, "_source_records"),
    ("_self_source_check", None, "_self_source_check"),
    ("_modules", None, "_modules"),
    ("_convert", None, "_convert"),
    ("_execute_timed", None, "_execute_timed"),
    ("verify_conversion", None, "verify_conversion"),
    ("load_bindings", None, "load_bindings"),
    ("_load_converted", None, "_load_converted"),
    ("ref.dequant.dequantize_fp8_weights", previous.ref_dequant,
     "dequantize_fp8_weights"),
    ("ref.ratio1_attention_runtime._evaluate", ref_runtime, "_evaluate"),
)


def initial_state(shape=MODEL_SHAPE):
    """Return the canonical empty state; unused capacity is not represented."""
    _ = _shape(shape)
    return ref_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())


def _runtime_step(input_bf16, position, state, params, *,
                  shape=MODEL_SHAPE, observe=False):
    """Single seam for the shared ordinary/trace runtime core."""
    return ref_runtime._evaluate(input_bf16, position, state, params,
                                 shape=shape, observe=observe)


def _field_counts(shape, position):
    """Exact element counts of the post-step state and formal fields."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    size = _counts(shape, position)
    rows = position + 1
    _ = (rank, heads, groups, o_rank, index_heads)
    return {
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": min(rows, WINDOW - 1) * head_dim,
        "hidden_bf16": dim,
        "current_kv_bf16": head_dim,
        "selected": size["selected"],
        "candidate_blocks": size["pool_blocks"],
        "qr_bf16": rank,
    }


def _names(position, trace):
    """Value fields emitted after the three step metadata fields."""
    _ = position
    return (*STATE_FIELDS, *FORMAL_FIELDS,
            *(TRACE_FIELDS if trace else ()))


def oracle_steps(tokens, binding, steps, converted, shape=MODEL_SHAPE,
                 progress=None):
    """One shared runtime step per position; state comes only from output.state."""
    shape = _shape(shape)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(tokens) != steps:
        raise ConsumptionError("input", "token count differs from steps")
    for position, token in enumerate(tokens):
        if len(token) != shape[0]:
            raise ConsumptionError("input", "token length does not match D")
        base._widen_bf16(token, f"input[{position}]")
    params = ref_runtime.Ratio1AttentionRuntimeParams(
        _kv_params(binding), _attention_params(binding, converted, shape))
    state = initial_state(shape)
    records = []
    for position, token in enumerate(tokens):
        started = time.monotonic()
        try:
            trace = _runtime_step(tuple(token), position, state, params,
                                  shape=shape, observe=True)
            output = trace.output
            result = output.attention
            state = output.state
            size = _counts(shape, position)
            if state.next_position != position + 1:
                raise ValueError("state progress differs from the step")
            pool = result.selection.pool
            if pool.position != position or pool.visible_rows != size["rows"]:
                raise ValueError("candidate pool metadata differs from position")
            if len(result.selection.selected) != size["selected"]:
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
                "hidden_bf16": tuple(result.hidden_bf16),
                "current_kv_bf16": tuple(result.current_kv_bf16),
                "selected": tuple(value & 0xFFFFFFFF
                                  for value in result.selection.selected),
                "candidate_blocks": tuple(value & 0xFFFFFFFF
                                          for value in pool.blocks),
                "qr_bf16": tuple(trace.qr_bf16),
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
    """Bit-exact comparison with the NaN-class rule only for final hidden."""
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
            if name == "hidden_bf16":
                fields[name] = _compare_nan_class(
                    label, want[name], got[name], FIELD_WIDTH[name])
            elif FIELD_WIDTH[name] == 4:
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
    return _replace_head(previous.descriptor_text(
        binding, steps, trace, converted, shape, sequence))


def sequence_payload(tokens, shape=MODEL_SHAPE):
    """P61SEQ01 + steps + zero + steps*D raw BF16 little-endian codes."""
    dim = _shape(shape)[0]
    if any(len(token) != dim for token in tokens):
        raise ConsumptionError("input", "token width differs from D")
    body = b"".join(int(code).to_bytes(2, "little")
                    for token in tokens for code in token)
    return MAGIC + struct.pack("<II", len(tokens), 0) + body


def write_sequence(path, tokens, shape=MODEL_SHAPE):
    payload = sequence_payload(tokens, shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "steps": len(tokens)}


write_inputs = write_sequence


def _exclusive_write(directory, name, data):
    path = Path(directory) / name
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    os.chmod(path, 0o600)
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def _write_report(target, report):
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path = Path(target)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    os.chmod(path, 0o600)


def _execute_timed(executable, arguments, context, *, environment=None,
                   identity=None):
    started = time.monotonic()
    try:
        process = _execute_cli(
            executable, arguments, context,
            environment=environment, identity=identity)
    except EvidenceError as error:
        failed = error.report.get("process") if error.report else None
        if failed is not None:
            failed["started_monotonic"] = started
            failed["elapsed_seconds"] = round(time.monotonic() - started, 6)
        raise
    process["started_monotonic"] = started
    process["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return process


def _convert(executable, binding, workdir, environment, shape, progress=None):
    output = Path(workdir) / CONVERTED_WO_A
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / "convert-woa.descriptor"
    text = conversion_descriptor(binding, output, shape)
    descriptor = write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", executor=str(executable))
    process = _execute_timed(
        executable, ["convert-woa", "--descriptor", str(descriptor_path)],
        "convert-woa", environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = _parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, shape)
        return _load_converted(output, binding, process, verification, shape)
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(
            error.code, error.detail, {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(
            wrapped.code, wrapped.detail, {"process": process}) from None


def _save_process(directory, stem, request_text, process):
    if directory is None or process is None:
        return []
    files = [_exclusive_write(directory, f"{stem}.descriptor",
                              request_text.encode("utf-8"))]
    for name in ("stdout", "stderr"):
        try:
            raw = bytes.fromhex(process.get(name + "_hex", ""))
        except ValueError:
            raw = b""
        files.append(_exclusive_write(directory, f"{stem}.{name}.bin", raw))
    record = {key: process.get(key) for key in
              ("context", "argv", "status", "returncode", "completed",
               "failure", "request", "environment", "started_monotonic",
               "elapsed_seconds")}
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files.append(_exclusive_write(directory, f"{stem}.process.json", payload))
    timing = {key: process.get(key) for key in
              ("started_monotonic", "elapsed_seconds", "status", "returncode")}
    files.append(_exclusive_write(
        directory, f"{stem}.timing.json",
        (json.dumps(timing, indent=2, sort_keys=True) + "\n").encode("utf-8")))
    return files


def _converted_guard(converted, identity):
    current = _stat_identity(converted.path)
    if current != identity:
        raise ConsumptionError(
            "identity", "converted payload stat changed during the run")


def _verify_artifacts(sequence, descriptors=None):
    _artifact_guard(sequence, "inputs")
    for trace, record in (descriptors or {}).items():
        _artifact_guard(record, f"run descriptor trace={trace}")


def _executor_list(executables, asan_exes):
    paths = []
    flags = {}
    values = [(item, False) for item in executables]
    values += [(item, True) for item in asan_exes]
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


def _source_records(executor_sources=None):
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    paths = [Path(path).absolute()
             for path in (_EXTRA_SOURCES if executor_sources is None
                          else executor_sources)]
    extras = [
        (_SELF_PATH, _SELF_SHA256, "tools/ckpt_ratio1_attention_runtime.py"),
        (previous._SELF_PATH, previous._SELF_SHA256,
         "tools/ckpt_ratio1_attention.py"),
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
        current = previous._module_identities()
    except (RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise ConsumptionError("identity", str(error)) from None
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_attention_runtime.py",
        "loader": "source-only"}
    return current


def _self_source_check():
    """Prove the executing module code and every defined symbol match the source."""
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


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, test_shape=False, artifacts=None,
        asan_exes=(), asan_preload=None, executor_env=None,
        executor_sources=None, progress=None):
    """Run the fixed layer.20 runtime continuation."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT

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
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or not MIN_STEPS <= steps <= MAX_STEPS):
            raise ConsumptionError(
                "argument",
                f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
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

        def child_environment(path):
            environment = dict(env_by_path.get(str(path), {}))
            if is_asan[str(path)]:
                environment["ASAN_OPTIONS"] = (
                    "detect_leaks=1:halt_on_error=1:exitcode=86")
                environment["UBSAN_OPTIONS"] = (
                    "halt_on_error=1:print_stacktrace=1")
                if preload is not None:
                    environment["LD_PRELOAD"] = str(preload)
            return environment or None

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
        tokens = input_tokens(steps, shape)
        for position, token in enumerate(tokens):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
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
            shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                   "head_dim": shape[3], "groups": shape[4],
                   "o_rank": shape[5], "index_heads": shape[6],
                   "index_head_dim": shape[7]})
        report["binding"] = _binding_report(binding)
        report["input_recipe"] = {
            "source": "ckpt_compressor.input_tokens accepted deterministic "
                      "BF16 recipe",
            "semantics": "artificial finite BF16 activations; no prior hidden "
                         "becomes the next input; the runtime appends its own "
                         "dual row and rolls its own local window",
        }
        report["inputs"] = [
            {"position": position, "elements": shape[0],
             "codes": [f"{code:04x}" for code in token],
             "sha256": _bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
        report["state_capacity"] = {
            "initial_next_position": 0,
            "compressed_rows": steps,
            "swa_rows": min(steps, WINDOW - 1)}
        report["initial_state"] = {
            "next_position": 0,
            "main_packed": [], "main_scales": [], "index_packed": [],
            "index_scales": [], "swa_bf16": []}
        digests = _payload_digests(binding)
        note("binding", tensors=len(TENSOR_ORDER))

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0061-ratio1-attention-runtime-"))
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
        sequence = write_sequence(workdir / "inputs.bin", tokens, shape)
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
        converted = _convert(
            executables[0], binding, workdir,
            child_environment(executables[0]), shape, note)
        converted_stat = _stat_identity(converted.path)
        report["counts"]["converted_payloads"] = 1
        report["conversion"] = {
            "executor": str(executables[0]),
            "raw": {
                "weight": {
                    "name": previous.WOA, "path": binding.tensors[previous.WOA].path,
                    "offset": binding.tensors[previous.WOA].offset,
                    "length": binding.tensors[previous.WOA].length,
                    "payload_sha256":
                        binding.tensors[previous.WOA].payload_sha256},
                "scale": {
                    "name": previous.WOA_SCALE,
                    "path": binding.tensors[previous.WOA_SCALE].path,
                    "offset": binding.tensors[previous.WOA_SCALE].offset,
                    "length": binding.tensors[previous.WOA_SCALE].length,
                    "payload_sha256":
                        binding.tensors[previous.WOA_SCALE].payload_sha256},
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
        _verify_converted_codes(converted, binding)
        note("conversion_done", bytes=converted.size)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        current_stage = "oracle"
        expected = oracle_steps(tokens, binding, steps, converted, shape, note)
        report["oracle"] = {
            "source": "ref/ratio1_attention_runtime.py::_evaluate(observe=True)",
            "steps": steps, "runtime_calls": steps,
            "state_threading": "previous returned output.state is the next "
                               "call input; no external history append or "
                               "window roll",
            "reuse": "one fresh runtime step per position shared by "
                     "ordinary/trace and every executor",
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence)
        _converted_guard(converted, converted_stat)
        _verify_binding_codes(binding, descriptors, digests)
        note("oracle_done", steps=steps)

        total = 0
        descriptors_text = {}
        descriptor_texts = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, converted, shape,
                                   sequence)
            target = workdir / f"run-trace{trace}.descriptor"
            descriptors_text[trace] = write_descriptor(target, text)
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
            child_env = child_environment(executable)
            for trace in (0, 1):
                descriptor = descriptors_text[trace]
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_artifacts(sequence, descriptors_text)
                _converted_guard(converted, converted_stat)
                current_stage = f"execute:{executable}:trace={trace}"
                try:
                    process = _execute_timed(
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
                _verify_artifacts(sequence, descriptors_text)
                _converted_guard(converted, converted_stat)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, descriptors_text)
        _converted_guard(converted, converted_stat)
        _verify_converted_codes(converted, binding)
        _verify_binding_codes(binding, descriptors, digests)
        end = _identity(root, descriptors, executables, reference,
                        executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        evidence_class = base._evidence_class(stage, test_shape)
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
             "evidence_class": evidence_class})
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
    print(f"P0061 phase={phase}" + (f" {fields}" if fields else ""),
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
    print(f"P0061 layer.{LAYER}: {len(TENSOR_ORDER)} bound tensors / "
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
