#!/usr/bin/env python3
"""P0062 layer.20 Full runtime -> layer.24 Reindex runtime checkpoint parity.

One new double-runtime reference advances two independent artificial finite BF16
sequences from their own canonical empty states.  The layer.20 Full runtime keeps
its returned state; the layer.24 Reindex runtime borrows that step's exact shared
main/index prefix and the source runtime's formal CandidatePool, while owning its
own local window.  The tool never appends a dual row or rolls either window.

Thirty-six tensors, both ``wo_a`` conversions and their independent verification
reuse ``tools/ckpt_reindex_attention.py`` unchanged.  Ordinary, trace and every
executor share one oracle; only final hidden uses the NaN-class comparison.

``stage="formal"`` requires a fresh clean process, the complete model shape and a
stable source/executor/checkpoint window.  ``stage="worktree"`` is explicitly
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


if "tools.ckpt_reindex_attention" in sys.modules:
    raise RuntimeError("reindex attention helper was loaded before this tool")
p0059 = _load_helper("tools.ckpt_reindex_attention",
                     "tools/ckpt_reindex_attention.py")
base, inv = p0059.base, p0059.inv
ConsumptionError, EvidenceError = p0059.ConsumptionError, p0059.EvidenceError
previous = p0059.previous

_FRESH_REFERENCE = ("ref.ratio1_attention_runtime", "ref.reindex_attention_runtime")
_PRELOADED_REFERENCE = [name for name in _FRESH_REFERENCE if name in sys.modules]
if _PRELOADED_REFERENCE:
    raise RuntimeError(
        "required runtime reference modules were loaded before this tool: "
        + ", ".join(_PRELOADED_REFERENCE))
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import ratio1_attention_runtime as ref_ratio1_runtime  # noqa: E402
    from ref import reindex_attention_runtime as ref_reindex_runtime  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)
_MISSING_REFERENCE = [name for name in _FRESH_REFERENCE if name not in sys.modules]
if _MISSING_REFERENCE:
    raise RuntimeError(
        f"required runtime references were not imported: {_MISSING_REFERENCE}")

PLAN = "P0062"
PROGRAM = "reindex_attention_runtime_ckpt_exec"
PROTOCOL = "p0062-reindex-attention-runtime-ckpt-v1"
MAGIC = b"P62SEQ01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
LAYER = SOURCE_LAYER
DEFAULT_STEPS, MIN_STEPS, MAX_STEPS = (
    p0059.DEFAULT_STEPS, p0059.MIN_STEPS, p0059.MAX_STEPS)
MODEL_SHAPE = p0059.MODEL_SHAPE
SMALL_SHAPES = p0059.SMALL_SHAPES
WINDOW, TOPK = p0059.WINDOW, p0059.TOPK
TENSOR_ORDER = p0059.ALL_TENSOR_ORDER
SOURCE_TENSOR_ORDER = p0059.SOURCE_TENSOR_ORDER
CONSUMER_TENSOR_ORDER = p0059.CONSUMER_TENSOR_ORDER
ROLE_NAMES = p0059.ROLE_NAMES
CONVERTED_WO_A = p0059.CONVERTED_NAMES

STEP_META = ("next", "pool_position", "pool_visible", "c_next",
             "c_selection_position", "c_selection_visible")
STATE_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales",
                "swa_bf16", "c_swa_bf16")
FORMAL_FIELDS = ("hidden_bf16", "current_kv_bf16", "selected",
                 "candidate_blocks", "c_hidden_bf16", "c_current_kv_bf16",
                 "c_selected")
TRACE_FIELDS = ("qr_bf16", "c_qr_bf16")
STEP_ORDER = (
    "next", "main_packed", "main_scales", "index_packed", "index_scales",
    "swa_bf16", "hidden_bf16", "current_kv_bf16", "selected",
    "candidate_blocks", "pool_position", "pool_visible", "c_next",
    "c_swa_bf16", "c_hidden_bf16", "c_current_kv_bf16", "c_selected",
    "c_selection_position", "c_selection_visible")
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4, "c_next": 4,
    "c_selection_position": 4, "c_selection_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "swa_bf16": 2, "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4, "c_swa_bf16": 2, "c_hidden_bf16": 2,
    "c_current_kv_bf16": 2, "c_selected": 4, "qr_bf16": 2, "c_qr_bf16": 2,
}
HEADER_FIELDS = ("op", "source", "consumer", "d", "r", "a", "l", "g", "o",
                 "h", "i", "steps", "trace")
WIDTH = FIELD_WIDTH

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXECUTOR_PATH = ROOT / "tests/attn/reindex_attention_runtime_ckpt_exec.cpp"
_DEFAULT_EXECUTOR_SOURCES = ("tests/attn/reindex_attention_runtime_ckpt_exec.cpp",)
_EXTRA_GLOBS = (
    ("tests/attn", ("reindex_attention_runtime_ckpt_*.cpp",
                    "reindex_attention_runtime_ckpt_*.h")),
)
_REQUIRED_SOURCES = (
    "tests/attn/ratio1_attention_production_fixture.h",
    "tests/attn/ratio1_kv_production_fixture.h",
    "tests/attn/reindex_attention_production_fixture.h",
    "tests/attn/reindex_attention_runtime_production_fixture.h",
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

# Reuse the accepted binding, conversion, field and gate helpers unchanged.
expected_layout = p0059.expected_layout
load_bindings = p0059.load_bindings
verify_conversion = p0059.verify_conversion
_counts = previous._counts
_consumer_attention_params = p0059._consumer_attention_params
_validate_selection = p0059._validate_selection
normalize_tokens = p0059.normalize_tokens
_write_descriptor = previous.write_descriptor
_artifact_guard = previous._artifact_guard
_execute_cli = previous._execute_cli
_parse_conversion = previous._parse_conversion
_load_converted = previous._load_converted
_verify_binding_codes = p0059._verify_binding_codes
_verify_converted_codes = p0059._verify_converted_codes
_binding_report = p0059._binding_report
_payload_digests = p0059._payload_digests
_binding_inputs_report = p0059._inputs_report
_verify_artifacts = p0059._verify_artifacts
_verify_material = p0059._verify_material
_boundary = p0059._boundary
_executor_list = p0059._executor_list
_artifact_target = p0059._artifact_target
_check_parent_environment = p0059._check_parent_environment
_decimal = previous._decimal
_decode_field = previous._decode_field
_ordered_fields = previous._ordered_fields
_compare_nan_class = previous._compare_nan_class
_compare_int32 = previous._compare_int32
_hex_values = previous._hex_values
_file_sha256 = base._file_sha256

_INITIAL_MODULE_IDENTITIES = base._module_identities()
_MODULE_OBJECTS = dict(p0059._MODULE_OBJECTS)
_MODULE_OBJECTS[__name__] = (sys.modules[__name__], _SELF_LOADER, _SELF_SPEC)

_CALLABLE_TARGETS = (
    ("_source_runtime_step", None, "_source_runtime_step"),
    ("_consumer_runtime_step", None, "_consumer_runtime_step"),
    ("oracle_steps", None, "oracle_steps"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("descriptor_text", None, "descriptor_text"),
    ("conversion_descriptor", None, "conversion_descriptor"),
    ("_convert_role", None, "_convert_role"),
    ("_step_report", None, "_step_report"),
    ("run", None, "run"),
    ("_source_records", None, "_source_records"),
    ("_modules", None, "_modules"),
    ("_identity", None, "_identity"),
    ("_self_source_check", None, "_self_source_check"),
    ("_exclusive_write", None, "_exclusive_write"),
    ("_save_process", None, "_save_process"),
    ("_execute_timed", None, "_execute_timed"),
    ("load_bindings", p0059, "load_bindings"),
    ("expected_layout", p0059, "expected_layout"),
    ("verify_conversion", p0059, "verify_conversion"),
    ("p0059._consumer_attention_params", p0059, "_consumer_attention_params"),
    ("p0059._binding_report", p0059, "_binding_report"),
    ("p0059._payload_digests", p0059, "_payload_digests"),
    ("p0059._selected_snapshot", p0059, "_selected_snapshot"),
    ("p0059._verify_binding_codes", p0059, "_verify_binding_codes"),
    ("p0059._verify_converted_codes", p0059, "_verify_converted_codes"),
    ("p0059._inputs_report", p0059, "_inputs_report"),
    ("p0059._source_records", p0059, "_source_records"),
    ("p0059._self_source_check", p0059, "_self_source_check"),
    ("previous._kv_params", previous, "_kv_params"),
    ("previous._attention_params", previous, "_attention_params"),
    ("previous._counts", previous, "_counts"),
    ("previous._execute_cli", previous, "_execute_cli"),
    ("previous._parse_conversion", previous, "_parse_conversion"),
    ("previous._load_converted", previous, "_load_converted"),
    ("previous.write_descriptor", previous, "write_descriptor"),
    ("previous._artifact_guard", previous, "_artifact_guard"),
    ("previous._row_line", previous, "_row_line"),
    ("previous._path_hex", previous, "_path_hex"),
    ("ref_ratio1_runtime._evaluate", ref_ratio1_runtime, "_evaluate"),
    ("ref_ratio1_runtime.ratio1_attention_step", ref_ratio1_runtime,
     "ratio1_attention_step"),
    ("ref_ratio1_runtime.trace_ratio1_attention_step", ref_ratio1_runtime,
     "trace_ratio1_attention_step"),
    ("ref_reindex_runtime._reindex_attention_step", ref_reindex_runtime,
     "_reindex_attention_step"),
    ("ref_reindex_runtime.reindex_attention_step", ref_reindex_runtime,
     "reindex_attention_step"),
    ("ref_reindex_runtime.trace_reindex_attention_step", ref_reindex_runtime,
     "trace_reindex_attention_step"),
)

_TYPE_TARGETS = (
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeState", ref_ratio1_runtime,
     "Ratio1AttentionRuntimeState"),
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeParams", ref_ratio1_runtime,
     "Ratio1AttentionRuntimeParams"),
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeOutput", ref_ratio1_runtime,
     "Ratio1AttentionRuntimeOutput"),
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeTrace", ref_ratio1_runtime,
     "Ratio1AttentionRuntimeTrace"),
    ("ref_reindex_runtime.ReindexAttentionRuntimeState", ref_reindex_runtime,
     "ReindexAttentionRuntimeState"),
    ("ref_reindex_runtime.ReindexAttentionSharedHistory", ref_reindex_runtime,
     "ReindexAttentionSharedHistory"),
    ("ref_reindex_runtime.ReindexAttentionRuntimeOutput", ref_reindex_runtime,
     "ReindexAttentionRuntimeOutput"),
    ("ref_reindex_runtime.ReindexAttentionRuntimeTrace", ref_reindex_runtime,
     "ReindexAttentionRuntimeTrace"),
    ("ref_full_indexer.FullIndexerHistory", p0059.ref_full_indexer,
     "FullIndexerHistory"),
)


def _shape(shape):
    return p0059._shape(shape)


def _source_initial_state():
    return ref_ratio1_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())


def _consumer_initial_state():
    return ref_reindex_runtime.ReindexAttentionRuntimeState(0, ())


def _source_runtime_step(input_bf16, position, state, params, *,
                         shape=MODEL_SHAPE, observe=False):
    """One actual Full runtime call, public when the full shape is untraced."""
    if tuple(shape) == tuple(MODEL_SHAPE):
        function = (ref_ratio1_runtime.trace_ratio1_attention_step if observe
                    else ref_ratio1_runtime.ratio1_attention_step)
        return function(input_bf16, position, state, params)
    return ref_ratio1_runtime._evaluate(
        input_bf16, position, state, params, shape=shape, observe=observe)


def _consumer_runtime_step(input_bf16, position, state, shared, pool, params, *,
                           shape=MODEL_SHAPE, observe=False):
    """One actual Reindex runtime call over the source step's exact borrows."""
    if tuple(shape) == tuple(MODEL_SHAPE):
        function = (ref_reindex_runtime.trace_reindex_attention_step if observe
                    else ref_reindex_runtime.reindex_attention_step)
        return function(input_bf16, position, state, shared, pool, params)
    return ref_reindex_runtime._reindex_attention_step(
        input_bf16, position, state, shared, pool, params, shape=shape)


def _field_counts(shape, position):
    """Exact widths of both post-step states and both formal products."""
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    size = _counts(shape, position)
    rows = position + 1
    local = min(rows, WINDOW - 1)
    _ = (heads, groups, o_rank, index_heads)
    return {
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": local * head_dim,
        "hidden_bf16": dim, "current_kv_bf16": head_dim,
        "selected": size["selected"],
        "candidate_blocks": size["pool_blocks"],
        "c_swa_bf16": local * head_dim,
        "c_hidden_bf16": dim, "c_current_kv_bf16": head_dim,
        "c_selected": size["selected"],
        "qr_bf16": rank, "c_qr_bf16": rank,
    }


def _names(position, trace):
    _ = position
    return (*STEP_ORDER, *(TRACE_FIELDS if trace else ()))


def _head_line(op, shape, steps, trace):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    return (
        f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
        f"consumer={CONSUMER_LAYER} d={dim} r={rank} a={heads} l={head_dim} "
        f"g={groups} o={o_rank} h={index_heads} i={index_dim} steps={steps} "
        f"trace={int(trace)}")


def oracle_steps(source_tokens, consumer_tokens, binding, steps,
                 source_converted, consumer_converted, shape=MODEL_SHAPE,
                 progress=None):
    """One Full runtime step then one Reindex runtime step per position."""
    shape = _shape(shape)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(source_tokens) != steps or len(consumer_tokens) != steps:
        raise ConsumptionError("input", "token count differs from steps")
    dim = shape[0]
    for role, tokens in (("source", source_tokens),
                         ("consumer", consumer_tokens)):
        for position, token in enumerate(tokens):
            if len(token) != dim:
                raise ConsumptionError(
                    "input", f"{role}[{position}] width differs from D")
            base._widen_bf16(token, f"{role}[{position}]")

    source_params = ref_ratio1_runtime.Ratio1AttentionRuntimeParams(
        previous._kv_params(binding),
        previous._attention_params(binding, source_converted, shape))
    consumer_params = _consumer_attention_params(
        binding, consumer_converted, shape)
    source_state = _source_initial_state()
    consumer_state = _consumer_initial_state()
    records = []
    for position, (source, consumer) in enumerate(
            zip(source_tokens, consumer_tokens)):
        started = time.monotonic()
        try:
            source_trace = _source_runtime_step(
                tuple(source), position, source_state, source_params,
                shape=shape, observe=True)
            source_output = source_trace.output
            source_result = source_output.attention
            source_state = source_output.state
            size = _counts(shape, position)
            if source_state.next_position != position + 1:
                raise ValueError("source state progress differs from the step")
            if (len(source_state.main_packed) != (position + 1) * shape[3] // 2
                    or len(source_state.main_scales)
                    != (position + 1) * shape[3] // 16
                    or len(source_state.index_packed)
                    != (position + 1) * shape[7] // 2
                    or len(source_state.index_scales)
                    != (position + 1) * shape[7] // 32
                    or len(source_state.swa_bf16)
                    != min(position + 1, WINDOW - 1) * shape[3]):
                raise ValueError("source state length differs from its progress")

            pool = source_result.selection.pool
            if (pool.position != position
                    or pool.visible_rows != size["rows"]
                    or len(pool.blocks) != size["pool_blocks"]
                    or len(source_result.selection.selected) != size["selected"]):
                raise ValueError("source pool or selection metadata differs")
            _validate_selection(
                tuple(source_result.selection.selected), size["rows"], None,
                "selected")

            shared = ref_reindex_runtime.ReindexAttentionSharedHistory(
                source_state.main_packed, source_state.main_scales,
                p0059.ref_full_indexer.FullIndexerHistory(
                    source_state.index_packed, source_state.index_scales))
            source_snapshot = (
                source_state.main_packed, source_state.main_scales,
                source_state.index_packed, source_state.index_scales,
                source_state.swa_bf16)
            pool_snapshot = (tuple(pool.blocks), pool.position, pool.visible_rows)
            consumer_trace = _consumer_runtime_step(
                tuple(consumer), position, consumer_state, shared, pool,
                consumer_params, shape=shape, observe=True)
            consumer_output = consumer_trace.output
            consumer_result = consumer_output.attention
            consumer_state = consumer_output.state
            if consumer_state.next_position != position + 1:
                raise ValueError("consumer state progress differs from the step")
            if len(consumer_state.swa_bf16) != (
                    min(position + 1, WINDOW - 1) * shape[3]):
                raise ValueError("consumer window length differs from progress")
            if (source_snapshot != (
                    source_state.main_packed, source_state.main_scales,
                    source_state.index_packed, source_state.index_scales,
                    source_state.swa_bf16)
                    or pool_snapshot != (
                        tuple(pool.blocks), pool.position, pool.visible_rows)):
                raise ValueError("consumer changed a source borrow")
            if (consumer_result.selection.position != position
                    or consumer_result.selection.visible_rows != size["rows"]):
                raise ValueError("consumer selection metadata differs")
            slots = p0059.ref_reindex_indexer._pool_slots(position, pool)
            _validate_selection(
                tuple(consumer_result.selection.selected), size["rows"], slots,
                "c_selected")
            base._widen_bf16(
                source_result.current_kv_bf16, "source current_kv")
            base._widen_bf16(
                consumer_result.current_kv_bf16, "consumer current_kv")

            record = {
                "position": position, "rows": size["rows"],
                "next": source_state.next_position,
                "main_packed": tuple(source_state.main_packed),
                "main_scales": tuple(source_state.main_scales),
                "index_packed": tuple(source_state.index_packed),
                "index_scales": tuple(source_state.index_scales),
                "swa_bf16": tuple(source_state.swa_bf16),
                "hidden_bf16": tuple(source_result.hidden_bf16),
                "current_kv_bf16": tuple(source_result.current_kv_bf16),
                "selected": tuple(value & 0xFFFFFFFF
                                  for value in source_result.selection.selected),
                "candidate_blocks": tuple(value & 0xFFFFFFFF
                                          for value in pool.blocks),
                "pool_position": pool.position,
                "pool_visible": pool.visible_rows,
                "c_next": consumer_state.next_position,
                "c_swa_bf16": tuple(consumer_state.swa_bf16),
                "c_hidden_bf16": tuple(consumer_result.hidden_bf16),
                "c_current_kv_bf16": tuple(consumer_result.current_kv_bf16),
                "c_selected": tuple(value & 0xFFFFFFFF
                                    for value in consumer_result.selection.selected),
                "c_selection_position": consumer_result.selection.position,
                "c_selection_visible": consumer_result.selection.visible_rows,
                "qr_bf16": tuple(source_trace.qr_bf16),
                "c_qr_bf16": tuple(consumer_trace.qr_bf16),
            }
            counts = _field_counts(shape, position)
            for name, length in counts.items():
                if len(record[name]) != length:
                    raise ValueError(f"{name} length differs from its metadata")
            records.append(record)
            if progress is not None:
                progress("oracle_step", {
                    "position": position, "rows": size["rows"],
                    "selected": size["selected"],
                    "seconds": round(time.monotonic() - started, 3)})
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError(
                "oracle", f"position {position}: {error}") from None
    return records


def descriptor_text(binding, steps, trace, shape=MODEL_SHAPE):
    """Build the strict head plus thirty-six-row run descriptor for one mode."""
    shape = _shape(shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    lines = [_head_line("run", shape, steps, trace)]
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        lines.append(previous._row_line(
            p0059.SHORT[name], p0059._dtype_token(name), tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    return "\n".join(lines) + "\n"


def conversion_descriptor(binding, output, role="source", shape=MODEL_SHAPE):
    """Build the two-row conversion descriptor for one actual role."""
    shape = _shape(shape)
    weight, scale, weight_name, scale_name, weight_key, scale_key = (
        p0059._conversion_source(binding, role))
    lines = [
        _head_line(p0059._ROLE_OPERATION[role], shape, 1, 0),
        previous._row_line(weight_key, p0059._dtype_token(weight_name),
                           weight.shape, weight.path, weight.offset,
                           weight.length),
        previous._row_line(scale_key, p0059._dtype_token(scale_name),
                           scale.shape, scale.path, scale.offset,
                           scale.length),
        f"output {previous._path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def _convert_role(executable, binding, role, workdir, environment, shape,
                  progress=None):
    """Convert and independently verify one role's wo_a exactly once."""
    if role not in ROLE_NAMES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    output = Path(workdir) / CONVERTED_WO_A[role]
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / f"convert-{role}.descriptor"
    text = conversion_descriptor(binding, output, role, shape)
    descriptor = _write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", {"role": role, "executor": str(executable)})
    operation = p0059._ROLE_OPERATION[role]
    process = _execute_timed(
        executable, [operation, "--descriptor", str(descriptor_path)],
        operation, environment=environment, identity=descriptor)
    try:
        _artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = _parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, role, shape)
        converted = _load_converted(output, binding, process, verification,
                                    shape)
        return converted, descriptor
    except EvidenceError:
        raise
    except ConsumptionError as error:
        raise EvidenceError(
            error.code, error.detail, {"process": process}) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        raise EvidenceError(
            wrapped.code, wrapped.detail, {"process": process}) from None


def read_response(text, binding, steps, trace=0, test_shape=False,
                  shape=MODEL_SHAPE):
    """Validate the strict response and decode both states and products."""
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
    if len(header) != 15 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = _ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (("source", SOURCE_LAYER),
                         ("consumer", CONSUMER_LAYER), ("d", dim),
                         ("r", rank), ("a", heads), ("l", head_dim),
                         ("g", groups), ("o", o_rank), ("h", index_heads),
                         ("i", index_dim), ("steps", steps), ("trace", trace)):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    results = []
    for position in range(steps):
        counts = _field_counts(shape, position)
        names = _names(position, trace)
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        if _decimal(words[2], "step") != position:
            raise ConsumptionError(
                "protocol", f"step {position}: step number mismatch")
        values = _ordered_fields(parts[1:], names)
        rows = position + 1
        expected_meta = {
            "next": rows, "pool_position": position, "pool_visible": rows,
            "c_next": rows, "c_selection_position": position,
            "c_selection_visible": rows,
        }
        record = {"position": position, "rows": rows}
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
        for name in ("selected", "candidate_blocks", "c_selected"):
            record[name] = tuple(value & 0xFFFFFFFF for value in record[name])
        results.append(record)
    return results


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Bit-exact comparison; only final hidden uses the existing NaN class."""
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
        for name in STEP_META:
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        fields = {}
        for name in _names(want["position"], trace):
            label = f"step {want['position']}.{name}"
            if name in STEP_META:
                fields[name] = _compare_int32(label, (want[name],), (got[name],))
            elif name in ("hidden_bf16", "c_hidden_bf16"):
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
    report = {name: record[name]
              for name in ("position", "rows", *STEP_META)}
    for name in (*STATE_FIELDS, *FORMAL_FIELDS, *TRACE_FIELDS):
        report[name] = _hex_values(record[name], FIELD_WIDTH[name])
    return report


def sequence_payload(source_tokens, consumer_tokens, shape=MODEL_SHAPE):
    """P62SEQ01 + steps + zero + per position source D then consumer D."""
    dim = _shape(shape)[0]
    if len(source_tokens) != len(consumer_tokens):
        raise ConsumptionError("input", "source and consumer step counts differ")
    body = bytearray()
    for source, consumer in zip(source_tokens, consumer_tokens):
        if len(source) != dim or len(consumer) != dim:
            raise ConsumptionError("input", "token width differs from D")
        for code in source:
            body += int(code).to_bytes(2, "little")
        for code in consumer:
            body += int(code).to_bytes(2, "little")
    payload = MAGIC + struct.pack("<II", len(source_tokens), 0) + bytes(body)
    expected = 16 + len(source_tokens) * dim * 4
    if len(payload) != expected:
        raise ConsumptionError(
            "input", "input payload length differs from steps*D*4")
    return payload


def write_inputs(path, source_tokens, consumer_tokens, shape=MODEL_SHAPE):
    payload = sequence_payload(source_tokens, consumer_tokens, shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "steps": len(source_tokens)}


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
    descriptor = os.open(Path(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                         0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    os.chmod(target, 0o600)


def _execute_timed(executable, arguments, context, *, environment=None,
                   identity=None):
    started = time.monotonic()
    try:
        process = _execute_cli(
            executable, arguments, context, environment=environment,
            identity=identity)
    except EvidenceError as error:
        failed = error.report.get("process") if error.report else None
        if failed is not None:
            failed["started_monotonic"] = started
            failed["elapsed_seconds"] = round(time.monotonic() - started, 6)
        raise
    process["started_monotonic"] = started
    process["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return process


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


def _conversion_report(role, binding, executable, converted, descriptor):
    weight_name, scale_name, _, _ = p0059._ROLE_TENSORS[role]
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    return {
        "role": role, "executor": str(executable), "descriptor": descriptor,
        "raw": {
            "weight": {"name": weight_name, "path": weight.path,
                       "offset": weight.offset, "length": weight.length,
                       "payload_sha256": weight.payload_sha256},
            "scale": {"name": scale_name, "path": scale.path,
                      "offset": scale.offset, "length": scale.length,
                      "payload_sha256": scale.payload_sha256},
        },
        "converted": {"path": converted.path, "bytes": converted.size,
                      "sha256": converted.sha256,
                      "widened_sha256": converted.widened_sha256},
        "verification": converted.verification, "all_finite": True,
        "process": converted.process,
    }


def _source_records(executor_sources=None):
    supplied = (() if executor_sources is None else
                tuple(Path(path).absolute() for path in executor_sources))
    paths = list(dict.fromkeys([
        *_REQUIRED_SOURCE_PATHS, *_EXTRA_SOURCES, *supplied]))
    sources = p0059._source_records(paths)
    seen = {record["path"] for record in sources}
    extras = [(_SELF_PATH, _SELF_SHA256,
               "tools/ckpt_reindex_attention_runtime.py")]
    extras += [
        (path, _REQUIRED_SOURCES_INITIAL[path], relative)
        for path, relative in zip(_REQUIRED_SOURCE_PATHS, _REQUIRED_SOURCES)
    ]
    extras += [
        (path, _EXTRA_SOURCES_INITIAL.get(
            path, _REQUIRED_SOURCES_INITIAL.get(path)),
         path.relative_to(ROOT).as_posix()
         if path.is_relative_to(ROOT) else str(path))
        for path in paths
    ]
    for path, loaded, relative in extras:
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        sha256 = _file_sha256(path)
        if loaded is None:
            if path in _REQUIRED_SOURCES_INITIAL or path in _EXTRA_SOURCES_INITIAL:
                raise ConsumptionError(
                    "identity", f"required source was missing at import: {relative}")
            loaded = sha256
        elif sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) in seen:
            continue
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
    if (globals().get("__spec__") is not _SELF_SPEC
            or globals().get("__loader__") is not _SELF_LOADER
            or Path(globals().get("__file__", "")).resolve() != _SELF_PATH
            or (_SELF_SPEC is not None and _SELF_SPEC.loader is not _SELF_LOADER)):
        raise ConsumptionError(
            "identity", "tool module identity changed: loader/spec/file")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    try:
        current = base._module_identities()
    except (RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _INITIAL_MODULE_IDENTITIES:
        raise ConsumptionError("identity", "loaded source closure changed")
    for name in _FRESH_REFERENCE:
        if name not in current:
            raise ConsumptionError(
                "identity", f"new runtime reference is not source-only: {name}")
    current[p0059.__name__] = {
        "origin": str(p0059._SELF_PATH),
        "source_sha256": p0059._SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_reindex_attention.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_reindex_attention_runtime.py",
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


def _object_state(targets):
    state = {}
    for label, module, name in targets:
        value = globals().get(name) if module is None else getattr(module, name, None)
        if value is None:
            raise ConsumptionError(
                "identity", f"required object is missing: {label}")
        state[label] = value
    return state


def _code_fingerprint(code):
    return hashlib.sha256(repr((
        code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
        code.co_nlocals, code.co_stacksize, code.co_flags,
        code.co_code, code.co_names, code.co_varnames, code.co_freevars,
        code.co_cellvars, code.co_firstlineno, code.co_filename,
        code.co_name, code.co_qualname,
    )).encode("utf-8")).hexdigest()


def _callable_identity():
    report = dict(p0059._callable_identity())
    current = _callable_state(_CALLABLE_TARGETS)
    if set(current) != set(_CALLABLE_INITIAL):
        raise ConsumptionError("identity", "called function set changed")
    for label, value in current.items():
        initial = _CALLABLE_INITIAL[label]
        if (value[0] is not initial[0] or value[1] is not initial[1]
                or value[2] != initial[2] or value[3] != initial[3]):
            raise ConsumptionError(
                "identity", f"called function identity changed: {label}")
    types_current = _object_state(_TYPE_TARGETS)
    if set(types_current) != set(_TYPE_INITIAL):
        raise ConsumptionError("identity", "called type set changed")
    for label, value in types_current.items():
        if value is not _TYPE_INITIAL[label]:
            raise ConsumptionError(
                "identity", f"called type identity changed: {label}")
    for label, module, name in _CALLABLE_TARGETS:
        function = globals()[name] if module is None else getattr(module, name)
        code = function.__code__
        report[label] = {
            "module": __name__ if module is None else getattr(
                module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": _code_fingerprint(code),
        }
    for label, module, name in _TYPE_TARGETS:
        value = globals()[name] if module is None else getattr(module, name)
        report[label] = {
            "module": getattr(value, "__module__",
                              getattr(module, "__name__", label)),
            "qualname": getattr(value, "__qualname__", name),
            "object": True,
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
        p0059._self_source_check()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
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


def _conversion_artifact(converted):
    return {"path": converted.path, "bytes": converted.size,
            "sha256": converted.sha256}


def run(checkpoint, exes, steps=DEFAULT_STEPS, reference=None, report=None,
        artifacts=None, stage="worktree", test_shape=False,
        executor_sources=(), asan_exes=(), asan_preload=None, *,
        shape=MODEL_SHAPE, executor_env=None, progress=None,
        input_tokens=None):
    """Run the fixed layer.20 -> layer.24 double-runtime continuation."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT
    report_target = None

    def note(phase, detail):
        if progress is not None:
            progress(phase, detail)

    result = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "stage": stage, "test_shape": bool(test_shape),
              "formal_clean": False, "steps": steps,
              "layers": {"source": SOURCE_LAYER, "consumer": CONSUMER_LAYER},
              "evidence_class": "none", "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder},
              "conversion": {},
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
        if not test_shape and tuple(shape) != tuple(MODEL_SHAPE):
            raise ConsumptionError(
                "argument", "non-test evidence fixes the model shape")
        if (not isinstance(steps, int) or isinstance(steps, bool)
                or not MIN_STEPS <= steps <= MAX_STEPS):
            raise ConsumptionError(
                "argument",
                f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
        require_clean = stage == "formal"
        if stage == "formal" and (
                _FORMAL_CONSUMED or invocation != 1
                or os.getpid() != _PROCESS_PID):
            raise ConsumptionError(
                "argument",
                "formal evidence requires a fresh process and its first run")
        if stage == "formal":
            _FORMAL_CONSUMED = True
        _check_parent_environment()
        reference = inv.DEFAULT_REFERENCE if reference is None else reference
        if isinstance(exes, (str, os.PathLike)):
            exes = [exes]
        if isinstance(asan_exes, (str, os.PathLike)):
            asan_exes = [asan_exes]
        executables, is_asan = _executor_list(exes, asan_exes)
        if executor_sources:
            executor_sources = [Path(path).absolute()
                                for path in executor_sources]
        else:
            executor_sources = None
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
            path_key = str(Path(key).absolute())
            if path_key in env_by_path:
                raise ConsumptionError(
                    "argument", f"duplicate executor environment: {path_key}")
            if not isinstance(value, dict):
                raise ConsumptionError(
                    "argument",
                    f"executor environment must be a mapping: {path_key}")
            environment = {str(name): str(item) for name, item in value.items()}
            if path_key not in is_asan:
                raise ConsumptionError(
                    "argument", f"executor environment is not selected: {path_key}")
            if (not is_asan[path_key] and any(
                    name in environment
                    for name in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS"))):
                raise ConsumptionError(
                    "argument", "sanitizer environment requires an explicitly "
                    "marked --asan-exe")
            env_by_path[path_key] = environment

        def child_environment(path):
            environment = dict(env_by_path.get(str(path), {}))
            if is_asan[str(path)]:
                if preload is not None:
                    environment["LD_PRELOAD"] = str(preload)
                environment["ASAN_OPTIONS"] = (
                    "detect_leaks=1:halt_on_error=1:exitcode=86")
                environment["UBSAN_OPTIONS"] = (
                    "halt_on_error=1:print_stacktrace=1")
            return environment or None

        if report is not None:
            report_target = base._validate_report_target(checkpoint, report)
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
            result["artifacts"] = {
                "directory": str(artifact_directory),
                "raw": "descriptor/stdout/stderr/process/timing records, mode 0600"}
        source_tokens, consumer_tokens = normalize_tokens(
            input_tokens, steps, shape)
        note("arguments", {"shape": list(shape), "steps": steps,
                           "executors": len(executables),
                           "tensors": len(TENSOR_ORDER)})

        current_stage = "identity_initial"
        root, revision, descriptors = p0059._selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
        result["initial_git"] = initial["git"]
        result["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", {"dirty": initial["git"]["dirty"]})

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
        result.update(
            checkpoint=str(binding.root), revision=binding.revision,
            shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                   "head_dim": shape[3], "groups": shape[4],
                   "o_rank": shape[5], "index_heads": shape[6],
                   "index_head_dim": shape[7]})
        result["binding"] = _binding_report(binding)
        result["binding_layers"] = {
            "source": list(SOURCE_TENSOR_ORDER),
            "consumer": list(CONSUMER_TENSOR_ORDER)}
        result["input_recipe"] = {
            "source": "accepted ckpt_compressor.input_tokens deterministic "
                      "BF16 recipe for layer.20",
            "consumer": "accepted P0056 _consumer_tokens deterministic finite "
                        "BF16 recipe for layer.24",
            "semantics": "two independent artificial finite BF16 sequences; "
                         "each layer's own input is supplied per step; neither "
                         "is a continuous hidden or real model activation",
        }
        result["inputs"] = _binding_inputs_report(
            source_tokens, consumer_tokens, shape)
        result["state_capacity"] = {
            "source_next_position": 0,
            "source_compressed_rows": steps,
            "source_swa_rows": min(steps, WINDOW - 1),
            "consumer_next_position": 0,
            "consumer_swa_rows": min(steps, WINDOW - 1),
        }
        result["initial_state"] = {
            "source": {"next_position": 0, "main_packed": [], "main_scales": [],
                       "index_packed": [], "index_scales": [], "swa_bf16": []},
            "consumer": {"next_position": 0, "swa_bf16": []},
        }
        digests = _payload_digests(binding)
        note("binding", {"tensors": len(TENSOR_ORDER)})

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        base._check_clean(require_clean, start, "start")
        result["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0062-reindex-runtime-"))
        try:
            workdir.resolve().relative_to(root.resolve())
        except ValueError:
            pass
        else:
            raise ConsumptionError(
                "argument", "working directory is inside checkpoint")
        result["working_directory"] = str(workdir)
        result["working_artifacts"] = {
            "directory": str(workdir),
            "retention": "runtime-only temporary files; not repository evidence",
            "identities_survive_cleanup": True,
            "note": "descriptors, input sequence and converted payloads are "
                    "removed after the run; path/bytes/sha256 records stay "
                    "authoritative",
        }

        current_stage = "binding_verify"
        _verify_binding_codes(binding, descriptors, digests)
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_inputs(
            workdir / "inputs.bin", source_tokens, consumer_tokens, shape)
        result["sequence"] = sequence
        _artifact_guard(sequence, "inputs")
        if artifact_directory is not None:
            artifact_files.append(_exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", {"bytes": sequence["bytes"]})

        current_stage = "conversion_before"
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        _verify_artifacts(sequence)
        _verify_binding_codes(binding, descriptors, digests)
        conversions = {}
        conversion_descriptors = {}
        for role in ROLE_NAMES:
            current_stage = f"conversion:{role}"
            try:
                converted, descriptor = _convert_role(
                    executables[0], binding, role, workdir,
                    child_environment(executables[0]), shape, note)
            except EvidenceError as error:
                failed = error.report.get("process") if error.report else None
                if failed is not None:
                    result["processes"].append(failed)
                    try:
                        artifact_files.extend(_save_process(
                            artifact_directory, f"convert-{role}",
                            conversion_descriptor(
                                binding,
                                Path(workdir) / CONVERTED_WO_A[role],
                                role, shape),
                            failed))
                    except OSError:
                        pass
                raise
            result["processes"].append(converted.process)
            artifact_files.extend(_save_process(
                artifact_directory, f"convert-{role}",
                conversion_descriptor(
                    binding, Path(workdir) / CONVERTED_WO_A[role],
                    role, shape),
                converted.process))
            conversions[role] = converted
            conversion_descriptors[role] = descriptor
            result["conversion"][role] = _conversion_report(
                role, binding, executables[0], converted, descriptor)
            result["counts"]["converted_payloads"] = len(conversions)
            note("conversion_done", {"role": role, "bytes": converted.size,
                                     "executor": str(executables[0])})

        current_stage = "conversion_after"
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence, conversions)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)

        current_stage = "oracle_before"
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence, conversions)
        _verify_material(binding, descriptors, digests, conversions, shape)
        current_stage = "oracle"
        expected = oracle_steps(
            source_tokens, consumer_tokens, binding, steps,
            conversions["source"], conversions["consumer"], shape, note)
        public_entry = tuple(shape) == tuple(MODEL_SHAPE)
        result["oracle"] = {
            "source": (
                "ref/ratio1_attention_runtime.py::trace_ratio1_attention_step "
                "(layer.20 Full state) then "
                "ref/reindex_attention_runtime.py::"
                "trace_reindex_attention_step (layer.24 Reindex state)"
                if public_entry else
                "private same-core runtime entries for both layers"),
            "entry": "public_trace" if public_entry else "private_observe",
            "steps": steps, "source_runtime_calls": steps,
            "consumer_runtime_calls": steps,
            "state_threading": "each layer's previous returned output.state is "
                               "the next call's state; no external row append "
                               "or window roll",
            "final_hidden_rule": "only layer outputs hidden use the existing "
                                 "NaN-class comparison; all other finite/Inf "
                                 "fields are bit-exact",
            "transfer": {
                "shared_prefix": "the post-step layer.20 formal state's exact "
                                 "main/index visible prefix, including the "
                                 "current row, is borrowed read-only",
                "pool": "the layer.20 formal CandidatePool is passed unchanged "
                        "to the consumer and never re-selected",
                "consumer_window": "the layer.24 runtime commits its own window "
                                   "from its own current_kv",
            },
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence, conversions)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)
        note("oracle_done", {"steps": steps})

        total = 0
        run_descriptors = {}
        run_texts = {}
        for trace in (0, 1):
            text = descriptor_text(binding, steps, trace, shape)
            target = workdir / f"run-trace{trace}.descriptor"
            run_descriptors[trace] = _write_descriptor(target, text)
            run_texts[trace] = text
            if artifact_directory is not None:
                artifact_files.append(_exclusive_write(
                    artifact_directory, f"run-trace{trace}.descriptor",
                    text.encode("utf-8")))
        _verify_artifacts(sequence, conversions, run_descriptors)
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": _file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            result["executors"].append(record)
            child_env = child_environment(executable)
            for trace in (0, 1):
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(result, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                _verify_artifacts(sequence, conversions, run_descriptors)
                _verify_binding_codes(binding, descriptors, digests)
                for converted in conversions.values():
                    _verify_converted_codes(converted, shape)
                current_stage = f"execute:{executable}:trace={trace}"
                arguments = [
                    "run", "--descriptor", run_descriptors[trace]["path"],
                    "--inputs", sequence["path"],
                    "--converted-wo-a", conversions["source"].path,
                    "--converted-consumer-wo-a", conversions["consumer"].path,
                    "--trace", str(trace)]
                identity = {
                    "descriptor": run_descriptors[trace],
                    "inputs": sequence,
                    "converted_wo_a": _conversion_artifact(
                        conversions["source"]),
                    "converted_consumer_wo_a": _conversion_artifact(
                        conversions["consumer"]),
                }
                try:
                    process = _execute_timed(
                        executable, arguments, current_stage,
                        environment=child_env, identity=identity)
                except EvidenceError as error:
                    failed = error.report.get("process") if error.report else None
                    if failed is not None:
                        result["processes"].append(failed)
                        try:
                            artifact_files.extend(_save_process(
                                artifact_directory,
                                f"exec{number}-trace{trace}",
                                run_texts[trace], failed))
                        except OSError:
                            pass
                    raise
                result["processes"].append(process)
                artifact_files.extend(_save_process(
                    artifact_directory, f"exec{number}-trace{trace}",
                    run_texts[trace], process))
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
                _boundary(result, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                _verify_artifacts(sequence, conversions, run_descriptors)
                _verify_binding_codes(binding, descriptors, digests)
                for converted in conversions.values():
                    _verify_converted_codes(converted, shape)
                note("executor", {"path": str(executable), "trace": trace,
                                  "comparisons": comparisons})
            record["pass"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, conversions, run_descriptors)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)
        end = _identity(root, descriptors, executables, reference,
                        executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        result["evidence_window"].update(end=end, stable=True)
        result["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        evidence_class = base._evidence_class(stage, test_shape)
        formal_clean = bool(
            stage == "formal" and not test_shape
            and tuple(shape) == tuple(MODEL_SHAPE)
            and not end["git"]["dirty"]
            and result["evidence_window"]["stable"])
        if formal_clean:
            evidence_class = "formal_clean"
        if artifact_directory is not None:
            result["artifacts"].update(
                files=artifact_files,
                raw="descriptor/stdout/stderr/process/timing records, mode 0600")
        result.update(
            {"pass": True, **end["git"], "payload_digests": digests,
             "comparisons": {"total": total}, "formal_clean": formal_clean,
             "evidence_class": evidence_class})
        note("done", {"comparisons": total,
                      "evidence_class": evidence_class})
        if report_target is not None:
            _write_report(report_target, result)
        return result
    except ConsumptionError as error:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
        if artifact_directory is not None and "artifacts" in result:
            result["artifacts"].update(files=artifact_files)
        failure = base._failure_report(result, error, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(error.code, error.detail, failure) from None
    except (OSError, ValueError, TypeError) as error:
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
        wrapped = ConsumptionError("io", str(error))
        if artifact_directory is not None and "artifacts" in result:
            result["artifacts"].update(files=artifact_files)
        failure = base._failure_report(result, wrapped, current_stage)
        failure["formal_clean"] = False
        raise EvidenceError(wrapped.code, wrapped.detail, failure) from None


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0062 phase={phase}" + (f" {fields}" if fields else ""),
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
        report = run(args.checkpoint, args.exe, steps=args.steps,
                     reference=args.reference, artifacts=args.artifacts,
                     stage=args.stage, asan_exes=args.asan_exe,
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
                print(f"RESULT FAIL {error}; report: {failure}",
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
        if target is not None:
            try:
                _write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0062 layers.{SOURCE_LAYER}->{CONSUMER_LAYER}: "
          f"{len(TENSOR_ORDER)} bound tensors / "
          f"{len(TENSOR_ORDER)} run rows / "
          f"{report['counts']['converted_payloads']} converted payload(s); "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


_CALLABLE_INITIAL = _callable_state(_CALLABLE_TARGETS)
_TYPE_INITIAL = _object_state(_TYPE_TARGETS)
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
