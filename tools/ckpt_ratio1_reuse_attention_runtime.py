#!/usr/bin/env python3
"""P0063 layer.20 Full -> layer.24 Reindex -> layer.25 Reuse runtime handoff.

One new triple-runtime reference advances three independent artificial finite
BF16 sequences from their own canonical empty states.  Per position the layer.20
Full runtime commits its returned state and publishes the candidate pool, the
layer.24 Reindex runtime borrows that step's exact shared main/index prefix and
pool while owning its local window, and the layer.25 Reuse runtime borrows the
same main prefix plus the latest formal Reindex selection while owning its
local window.  The tool never appends a row, rolls a window, or changes any
next position by hand.

The forty-nine tensors, three ``wo_a`` conversions and their independent
verification reuse ``tools/ckpt_ratio1_reuse_attention.py`` unchanged.  There is
no runtime trace mode: every configuration runs the ordinary public entries,
and one new orchestration reference is shared by every executor.  Only each
layer's hidden output uses the NaN-class comparison.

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


if "tools.ckpt_ratio1_reuse_attention" in sys.modules:
    raise RuntimeError("ratio-1 reuse attention helper was loaded before this tool")
p0060 = _load_helper("tools.ckpt_ratio1_reuse_attention",
                     "tools/ckpt_ratio1_reuse_attention.py")
base, inv = p0060.base, p0060.inv
ConsumptionError, EvidenceError = p0060.ConsumptionError, p0060.EvidenceError
previous = p0060.previous

_FRESH_REFERENCE = (
    "ref.ratio1_attention_runtime",
    "ref.reindex_attention_runtime",
    "ref.ratio1_reuse_attention_runtime",
)
_PRELOADED_REFERENCE = [name for name in _FRESH_REFERENCE if name in sys.modules]
if _PRELOADED_REFERENCE:
    raise RuntimeError(
        "required runtime reference modules were loaded before this tool: "
        + ", ".join(_PRELOADED_REFERENCE))
sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    from ref import ratio1_attention_runtime as ref_ratio1_runtime  # noqa: E402
    from ref import reindex_attention_runtime as ref_reindex_runtime  # noqa: E402
    from ref import ratio1_reuse_attention_runtime as ref_reuse_runtime  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)
_MISSING_REFERENCE = [name for name in _FRESH_REFERENCE if name not in sys.modules]
if _MISSING_REFERENCE:
    raise RuntimeError(
        f"required runtime references were not imported: {_MISSING_REFERENCE}")

PLAN = "P0063"
PROGRAM = "ratio1_reuse_attention_runtime_ckpt_exec"
PROTOCOL = "p0063-ratio1-reuse-attention-runtime-ckpt-v1"
MAGIC = b"P63SEQ01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
REUSE_LAYER = 25
LAYER = SOURCE_LAYER
ROLE_NAMES = p0060.ROLES
DEFAULT_STEPS, MIN_STEPS, MAX_STEPS = (
    p0060.DEFAULT_STEPS, p0060.MIN_STEPS, p0060.MAX_STEPS)
MODEL_SHAPE = p0060.MODEL_SHAPE
SMALL_SHAPES = p0060.SMALL_SHAPES
WINDOW, TOPK = p0060.WINDOW, p0060.TOPK
TENSOR_ORDER = p0060.ALL_TENSOR_ORDER
SOURCE_TENSOR_ORDER = p0060.SOURCE_TENSOR_ORDER
CONSUMER_TENSOR_ORDER = p0060.CONSUMER_TENSOR_ORDER
REUSE_TENSOR_ORDER = p0060.REUSE_TENSOR_ORDER
CONVERTED_WO_A = p0060.CONVERTED_NAMES
SHORT = p0060.SHORT

STEP_META = ("next", "pool_position", "pool_visible", "c_next",
             "c_selection_position", "c_selection_visible",
             "r_next", "r_selection_position", "r_selection_visible")
STATE_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales",
                "swa_bf16", "c_swa_bf16", "r_swa_bf16")
FORMAL_FIELDS = ("hidden_bf16", "current_kv_bf16", "selected",
                 "candidate_blocks", "c_hidden_bf16", "c_current_kv_bf16",
                 "c_selected", "r_hidden_bf16", "r_current_kv_bf16",
                 "r_selected")
STEP_ORDER = (
    "next", "main_packed", "main_scales", "index_packed", "index_scales",
    "swa_bf16", "hidden_bf16", "current_kv_bf16", "selected",
    "candidate_blocks", "pool_position", "pool_visible", "c_next",
    "c_swa_bf16", "c_hidden_bf16", "c_current_kv_bf16", "c_selected",
    "c_selection_position", "c_selection_visible", "r_next", "r_swa_bf16",
    "r_hidden_bf16", "r_current_kv_bf16", "r_selection_position",
    "r_selection_visible", "r_selected")
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4, "c_next": 4,
    "c_selection_position": 4, "c_selection_visible": 4, "r_next": 4,
    "r_selection_position": 4, "r_selection_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1, "index_scales": 1,
    "swa_bf16": 2, "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4, "c_swa_bf16": 2, "c_hidden_bf16": 2,
    "c_current_kv_bf16": 2, "c_selected": 4, "r_swa_bf16": 2,
    "r_hidden_bf16": 2, "r_current_kv_bf16": 2, "r_selected": 4,
}
HEADER_FIELDS = ("op", "source", "consumer", "reuse", "d", "r", "a", "l",
                 "g", "o", "h", "i", "steps")
WIDTH = FIELD_WIDTH

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_EXECUTOR_PATH = ROOT / "tests/attn/ratio1_reuse_attention_runtime_ckpt_exec.cpp"
_DEFAULT_EXECUTOR_SOURCES = (
    "tests/attn/ratio1_reuse_attention_runtime_ckpt_exec.cpp",
)
_EXTRA_GLOBS = (
    ("tests/attn", ("ratio1_reuse_attention_runtime_ckpt_*.cpp",
                    "ratio1_reuse_attention_runtime_ckpt_*.h")),
)
_REQUIRED_SOURCES = (
    "tests/attn/ratio1_attention_production_fixture.h",
    "tests/attn/ratio1_attention_runtime_production_fixture.h",
    "tests/attn/ratio1_kv_production_fixture.h",
    "tests/attn/reindex_attention_production_fixture.h",
    "tests/attn/reindex_attention_runtime_production_fixture.h",
    "tests/attn/ratio1_reuse_attention_fixture.h",
    "tests/attn/ratio1_reuse_attention_runtime_production_fixture.h",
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

# Reuse the accepted three-layer binding, conversion, field and gate helpers.
expected_layout = p0060.expected_layout
load_bindings = p0060.load_bindings
verify_conversion = p0060.verify_conversion
_selected_snapshot = p0060._selected_snapshot
_normalize_tokens = p0060.normalize_tokens
_validate_reuse_selection = p0060._validate_reuse_selection
_reuse_attention_params = p0060._reuse_attention_params
_verify_binding_codes = p0060._verify_binding_codes
_verify_converted_codes = p0060._verify_converted_codes
_binding_report = p0060._binding_report
_payload_digests = p0060._payload_digests
_binding_inputs_report = p0060._inputs_report
_conversion_report = p0060._conversion_report
_preload_identity = p0060._preload_identity
_dtype_token = p0060._dtype_token
_conversion_source = p0060._conversion_source
_role_operation = p0060._ROLE_OPERATION

_counts = previous.previous._counts
_consumer_attention_params = previous._consumer_attention_params
_validate_selection = previous._validate_selection
_boundary = previous._boundary
_executor_list = previous._executor_list
_artifact_target = previous._artifact_target
_check_parent_environment = previous._check_parent_environment

_kv_params = previous.previous._kv_params
_attention_params = previous.previous._attention_params
_row_line = previous.previous._row_line
_path_hex = previous.previous._path_hex
_artifact_guard = previous.previous._artifact_guard
_parse_conversion = previous.previous._parse_conversion
_load_converted = previous.previous._load_converted
_decimal = previous.previous._decimal
_decode_field = previous.previous._decode_field
_ordered_fields = previous.previous._ordered_fields
_compare_nan_class = previous.previous._compare_nan_class
_compare_int32 = previous.previous._compare_int32
_hex_values = previous.previous._hex_values
_execute_cli = p0060._execute_cli
_file_sha256 = base._file_sha256
_widen_bf16 = base._widen_bf16
_compare_values = base._compare_values
_pool_slots = p0060.ref_reindex_indexer._pool_slots
_make_reuse_selection = p0060.ref_reuse.make_ratio1_reuse_selection
_ref_reuse = p0060.ref_reuse
_ref_full_indexer = p0060.ref_full_indexer
_runtime_shared_core = ref_ratio1_runtime._shared_core

_INITIAL_MODULE_IDENTITIES = base._module_identities()
_MODULE_OBJECTS = dict(p0060._MODULE_OBJECTS)
for _fresh_name in _FRESH_REFERENCE:
    _fresh_module = sys.modules[_fresh_name]
    _MODULE_OBJECTS[_fresh_name] = (
        _fresh_module, _fresh_module.__loader__, _fresh_module.__spec__)
_MODULE_OBJECTS[__name__] = (sys.modules[__name__], _SELF_LOADER, _SELF_SPEC)
del _fresh_name, _fresh_module

_CALLABLE_TARGETS = (
    ("_source_runtime_step", None, "_source_runtime_step"),
    ("_consumer_runtime_step", None, "_consumer_runtime_step"),
    ("_reuse_runtime_step", None, "_reuse_runtime_step"),
    ("oracle_steps", None, "oracle_steps"),
    ("read_response", None, "read_response"),
    ("compare_run", None, "compare_run"),
    ("descriptor_text", None, "descriptor_text"),
    ("conversion_descriptor", None, "conversion_descriptor"),
    ("_convert_role", None, "_convert_role"),
    ("sequence_payload", None, "sequence_payload"),
    ("write_inputs", None, "write_inputs"),
    ("_step_report", None, "_step_report"),
    ("run", None, "run"),
    ("_source_records", None, "_source_records"),
    ("_modules", None, "_modules"),
    ("_identity", None, "_identity"),
    ("_self_source_check", None, "_self_source_check"),
    ("_exclusive_write", None, "_exclusive_write"),
    ("_write_report", None, "_write_report"),
    ("_require_mode", None, "_require_mode"),
    ("_write_bytes", None, "_write_bytes"),
    ("_write_descriptor", None, "_write_descriptor"),
    ("_verify_artifacts", None, "_verify_artifacts"),
    ("_save_process", None, "_save_process"),
    ("_execute_timed", None, "_execute_timed"),
    ("_field_counts", None, "_field_counts"),
    ("_head_line", None, "_head_line"),
    ("p0060.load_bindings", p0060, "load_bindings"),
    ("p0060.expected_layout", p0060, "expected_layout"),
    ("p0060.verify_conversion", p0060, "verify_conversion"),
    ("p0060._selected_snapshot", p0060, "_selected_snapshot"),
    ("p0060._reuse_attention_params", p0060, "_reuse_attention_params"),
    ("p0060._validate_reuse_selection", p0060, "_validate_reuse_selection"),
    ("p0060._binding_report", p0060, "_binding_report"),
    ("p0060._payload_digests", p0060, "_payload_digests"),
    ("p0060._inputs_report", p0060, "_inputs_report"),
    ("p0060._verify_binding_codes", p0060, "_verify_binding_codes"),
    ("p0060._verify_converted_codes", p0060, "_verify_converted_codes"),
    ("p0060._execute_cli", p0060, "_execute_cli"),
    ("p0060._preload_identity", p0060, "_preload_identity"),
    ("p0060._conversion_source", p0060, "_conversion_source"),
    ("p0060._dtype_token", p0060, "_dtype_token"),
    ("p0060.ref_reuse.make_ratio1_reuse_selection",
     p0060.ref_reuse, "make_ratio1_reuse_selection"),
    ("p0060.ref_reindex_indexer._pool_slots",
     p0060.ref_reindex_indexer, "_pool_slots"),
    ("p0060.previous._consumer_attention_params",
     previous, "_consumer_attention_params"),
    ("p0060.previous._validate_selection", previous, "_validate_selection"),
    ("p0060.previous._verify_artifacts", previous, "_verify_artifacts"),
    ("p0060.previous._boundary", previous, "_boundary"),
    ("p0060.previous._executor_list", previous, "_executor_list"),
    ("p0060.previous._artifact_target", previous, "_artifact_target"),
    ("p0060.previous._check_parent_environment",
     previous, "_check_parent_environment"),
    ("p0060.previous.previous._kv_params", previous.previous, "_kv_params"),
    ("p0060.previous.previous._attention_params",
     previous.previous, "_attention_params"),
    ("p0060.previous.previous._counts", previous.previous, "_counts"),
    ("p0060.previous.previous._parse_conversion",
     previous.previous, "_parse_conversion"),
    ("p0060.previous.previous._load_converted",
     previous.previous, "_load_converted"),
    ("p0060.previous.previous._artifact_guard",
     previous.previous, "_artifact_guard"),
    ("p0060.previous.previous._decimal", previous.previous, "_decimal"),
    ("p0060.previous.previous._decode_field",
     previous.previous, "_decode_field"),
    ("p0060.previous.previous._ordered_fields",
     previous.previous, "_ordered_fields"),
    ("p0060.previous.previous._compare_nan_class",
     previous.previous, "_compare_nan_class"),
    ("p0060.previous.previous._compare_int32",
     previous.previous, "_compare_int32"),
    ("p0060.previous.previous._hex_values",
     previous.previous, "_hex_values"),
    ("p0060.previous.previous._row_line", previous.previous, "_row_line"),
    ("p0060.previous.previous._path_hex", previous.previous, "_path_hex"),
    ("base._widen_bf16", base, "_widen_bf16"),
    ("ref_ratio1_runtime._evaluate", ref_ratio1_runtime, "_evaluate"),
    ("ref_ratio1_runtime._manifest", ref_ratio1_runtime, "_manifest"),
    ("ref_ratio1_runtime._prepare", ref_ratio1_runtime, "_prepare"),
    ("ref_ratio1_runtime._run_kv", ref_ratio1_runtime, "_run_kv"),
    ("ref_ratio1_runtime._run_attention",
     ref_ratio1_runtime, "_run_attention"),
    ("ref_ratio1_runtime.ratio1_attention_step",
     ref_ratio1_runtime, "ratio1_attention_step"),
    ("ref_reindex_runtime._position", ref_reindex_runtime, "_position"),
    ("ref_reindex_runtime._window", ref_reindex_runtime, "_window"),
    ("ref_reindex_runtime._reindex_attention_step",
     ref_reindex_runtime, "_reindex_attention_step"),
    ("ref_reindex_runtime.reindex_attention_step",
     ref_reindex_runtime, "reindex_attention_step"),
    ("ref_reuse_runtime._position", ref_reuse_runtime, "_position"),
    ("ref_reuse_runtime._ratio1_reuse_attention_step",
     ref_reuse_runtime, "_ratio1_reuse_attention_step"),
    ("ref_reuse_runtime.ratio1_reuse_attention_step",
     ref_reuse_runtime, "ratio1_reuse_attention_step"),
    ("ref._reuse_compressed_attention_core._project",
     _runtime_shared_core, "_project"),
    ("ref._reuse_compressed_attention_core._consume",
     _runtime_shared_core, "_consume"),
)

_TYPE_TARGETS = (
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeState",
     ref_ratio1_runtime, "Ratio1AttentionRuntimeState"),
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeParams",
     ref_ratio1_runtime, "Ratio1AttentionRuntimeParams"),
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeOutput",
     ref_ratio1_runtime, "Ratio1AttentionRuntimeOutput"),
    ("ref_ratio1_runtime.Ratio1AttentionRuntimeTrace",
     ref_ratio1_runtime, "Ratio1AttentionRuntimeTrace"),
    ("ref_ratio1_runtime._Prepared", ref_ratio1_runtime, "_Prepared"),
    ("ref_reindex_runtime.ReindexAttentionRuntimeState",
     ref_reindex_runtime, "ReindexAttentionRuntimeState"),
    ("ref_reindex_runtime.ReindexAttentionSharedHistory",
     ref_reindex_runtime, "ReindexAttentionSharedHistory"),
    ("ref_reindex_runtime.ReindexAttentionRuntimeOutput",
     ref_reindex_runtime, "ReindexAttentionRuntimeOutput"),
    ("ref_reindex_runtime.ReindexAttentionRuntimeTrace",
     ref_reindex_runtime, "ReindexAttentionRuntimeTrace"),
    ("ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState",
     ref_reuse_runtime, "Ratio1ReuseAttentionRuntimeState"),
    ("ref_reuse_runtime.Ratio1ReuseAttentionSharedHistory",
     ref_reuse_runtime, "Ratio1ReuseAttentionSharedHistory"),
    ("ref_reuse_runtime.Ratio1ReuseAttentionRuntimeOutput",
     ref_reuse_runtime, "Ratio1ReuseAttentionRuntimeOutput"),
    ("ref_reuse.Ratio1ReuseSelection", _ref_reuse, "Ratio1ReuseSelection"),
    ("ref_reuse.Ratio1ReuseAttentionParams", _ref_reuse,
     "Ratio1ReuseAttentionParams"),
    ("ref_reuse.Ratio1ReuseAttentionOutput", _ref_reuse,
     "Ratio1ReuseAttentionOutput"),
    ("ref_full_indexer.FullIndexerHistory", _ref_full_indexer,
     "FullIndexerHistory"),
)


def _shape(shape):
    return p0060._shape(shape)


def _source_initial_state():
    return ref_ratio1_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())


def _consumer_initial_state():
    return ref_reindex_runtime.ReindexAttentionRuntimeState(0, ())


def _reuse_initial_state():
    return ref_reuse_runtime.Ratio1ReuseAttentionRuntimeState(0, ())


def _source_runtime_step(input_bf16, position, state, params, *,
                         shape=MODEL_SHAPE):
    """One actual Full runtime call through the ordinary entry at model shape."""
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_ratio1_runtime.ratio1_attention_step(
            input_bf16, position, state, params)
    return ref_ratio1_runtime._evaluate(
        input_bf16, position, state, params, shape=shape, observe=False)


def _consumer_runtime_step(input_bf16, position, state, shared, pool, params, *,
                           shape=MODEL_SHAPE):
    """One actual Reindex runtime call over the source step's exact borrows."""
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_reindex_runtime.reindex_attention_step(
            input_bf16, position, state, shared, pool, params)
    return ref_reindex_runtime._reindex_attention_step(
        input_bf16, position, state, shared, pool, params, shape=shape).output


def _reuse_runtime_step(input_bf16, position, state, shared, selection, params, *,
                        shape=MODEL_SHAPE):
    """One actual Reuse runtime call; it commits its own window and position."""
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_reuse_runtime.ratio1_reuse_attention_step(
            input_bf16, position, state, shared, selection, params)
    return ref_reuse_runtime._ratio1_reuse_attention_step(
        input_bf16, position, state, shared, selection, params,
        shape=tuple(shape)[:6])


def _field_counts(shape, position):
    """Exact widths of all three post-step states and all formal products."""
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
        "r_swa_bf16": local * head_dim,
        "r_hidden_bf16": dim, "r_current_kv_bf16": head_dim,
        "r_selected": size["selected"],
    }


def _names(position, trace=0):
    """P0063 has no trace mode; the argument is only a fixed-shape guard."""
    _ = position
    if trace not in (0,):
        raise ConsumptionError("argument", "P0063 does not provide runtime trace")
    return STEP_ORDER


def _head_line(op, shape, steps):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    return (
        f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
        f"consumer={CONSUMER_LAYER} reuse={REUSE_LAYER} d={dim} r={rank} "
        f"a={heads} l={head_dim} g={groups} o={o_rank} h={index_heads} "
        f"i={index_dim} steps={steps}")


def _validate_source_state(state, position, shape):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    rows = position + 1
    if state.next_position != rows:
        raise ValueError("source state progress differs from the step")
    if (len(state.main_packed) != rows * head_dim // 2
            or len(state.main_scales) != rows * head_dim // 16
            or len(state.index_packed) != rows * index_dim // 2
            or len(state.index_scales) != rows * index_dim // 32
            or len(state.swa_bf16) != min(rows, WINDOW - 1) * head_dim):
        raise ValueError("source state length differs from its progress")


def _validate_local_state(state, position, shape, name):
    head_dim = shape[3]
    rows = position + 1
    if state.next_position != rows:
        raise ValueError(f"{name} state progress differs from the step")
    if len(state.swa_bf16) != min(rows, WINDOW - 1) * head_dim:
        raise ValueError(f"{name} window length differs from progress")


def oracle_steps(source_tokens, consumer_tokens, reuse_tokens, binding, steps,
                 conversions, shape=MODEL_SHAPE, progress=None):
    """One Full, one Reindex and one Reuse runtime step per position."""
    shape = _shape(shape)
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    for role, tokens in (("source", source_tokens),
                         ("consumer", consumer_tokens),
                         ("reuse", reuse_tokens)):
        if len(tokens) != steps:
            raise ConsumptionError("input", f"{role} token count differs from steps")
        for position, token in enumerate(tokens):
            if len(token) != dim:
                raise ConsumptionError(
                    "input", f"{role}[{position}] width differs from D")
            base._widen_bf16(token, f"{role}[{position}]")

    source_params = ref_ratio1_runtime.Ratio1AttentionRuntimeParams(
        _kv_params(binding),
        _attention_params(binding, conversions["source"], shape))
    consumer_params = _consumer_attention_params(
        binding, conversions["consumer"], shape)
    reuse_params = _reuse_attention_params(
        binding, conversions["reuse"], shape)
    source_state = _source_initial_state()
    consumer_state = _consumer_initial_state()
    reuse_state = _reuse_initial_state()
    records = []
    for position, (source, consumer, reuse) in enumerate(
            zip(source_tokens, consumer_tokens, reuse_tokens)):
        started = time.monotonic()
        try:
            source_output = _source_runtime_step(
                tuple(source), position, source_state, source_params,
                shape=shape)
            source_result = source_output.attention
            source_state = source_output.state
            _validate_source_state(source_state, position, shape)
            size = _counts(shape, position)

            pool = source_result.selection.pool
            if (pool.position != position
                    or pool.visible_rows != size["rows"]
                    or len(pool.blocks) != size["pool_blocks"]
                    or len(source_result.selection.selected) != size["selected"]):
                raise ValueError("source pool or selection metadata differs")
            _validate_selection(
                tuple(source_result.selection.selected), size["rows"], None,
                "selected")

            shared_packed = source_state.main_packed
            shared_scales = source_state.main_scales
            shared_index = _ref_full_indexer.FullIndexerHistory(
                source_state.index_packed, source_state.index_scales)
            shared = ref_reindex_runtime.ReindexAttentionSharedHistory(
                shared_packed, shared_scales, shared_index)
            if (shared.main_packed is not shared_packed
                    or shared.main_scales is not shared_scales):
                raise ValueError("reindex shared adapter changed the main prefix")
            source_snapshot = (
                source_state.next_position,
                tuple(source_state.main_packed),
                tuple(source_state.main_scales),
                tuple(source_state.index_packed),
                tuple(source_state.index_scales),
                tuple(source_state.swa_bf16))
            pool_snapshot = (tuple(pool.blocks), pool.position, pool.visible_rows)

            consumer_output = _consumer_runtime_step(
                tuple(consumer), position, consumer_state, shared, pool,
                consumer_params, shape=shape)
            consumer_result = consumer_output.attention
            consumer_state = consumer_output.state
            _validate_local_state(consumer_state, position, shape, "consumer")
            if (consumer_result.selection.position != position
                    or consumer_result.selection.visible_rows != size["rows"]):
                raise ValueError("consumer selection metadata differs")
            slots = _pool_slots(position, pool)
            _validate_selection(
                tuple(consumer_result.selection.selected), size["rows"], slots,
                "c_selected")
            if source_snapshot != (
                    source_state.next_position,
                    tuple(source_state.main_packed),
                    tuple(source_state.main_scales),
                    tuple(source_state.index_packed),
                    tuple(source_state.index_scales),
                    tuple(source_state.swa_bf16)):
                raise ValueError("consumer changed a source state borrow")
            if pool_snapshot != (
                    tuple(pool.blocks), pool.position, pool.visible_rows):
                raise ValueError("consumer changed the source pool borrow")

            selection = _make_reuse_selection(consumer_result)
            _validate_reuse_selection(
                selection, position, size["rows"],
                consumer_result.selection.selected, "r_selected")
            reuse_shared = ref_reuse_runtime.Ratio1ReuseAttentionSharedHistory(
                shared_packed, shared_scales)
            if (reuse_shared.main_packed is not shared_packed
                    or reuse_shared.main_scales is not shared_scales):
                raise ValueError("reuse shared adapter changed the main prefix")
            selection_snapshot = (
                selection.position, selection.visible_rows,
                tuple(selection.selected))

            reuse_output = _reuse_runtime_step(
                tuple(reuse), position, reuse_state, reuse_shared, selection,
                reuse_params, shape=shape)
            reuse_result = reuse_output.attention
            reuse_state = reuse_output.state
            _validate_local_state(reuse_state, position, shape, "reuse")
            if source_snapshot != (
                    source_state.next_position,
                    tuple(source_state.main_packed),
                    tuple(source_state.main_scales),
                    tuple(source_state.index_packed),
                    tuple(source_state.index_scales),
                    tuple(source_state.swa_bf16)):
                raise ValueError("reuse changed a source state borrow")
            if selection_snapshot != (
                    selection.position, selection.visible_rows,
                    tuple(selection.selected)):
                raise ValueError("reuse changed the borrowed selection")

            base._widen_bf16(
                source_result.current_kv_bf16, "source current_kv")
            base._widen_bf16(
                consumer_result.current_kv_bf16, "consumer current_kv")
            base._widen_bf16(
                reuse_result.current_kv_bf16, "reuse current_kv")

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
                "c_selected": tuple(
                    value & 0xFFFFFFFF
                    for value in consumer_result.selection.selected),
                "c_selection_position": consumer_result.selection.position,
                "c_selection_visible": consumer_result.selection.visible_rows,
                "r_next": reuse_state.next_position,
                "r_swa_bf16": tuple(reuse_state.swa_bf16),
                "r_hidden_bf16": tuple(reuse_result.hidden_bf16),
                "r_current_kv_bf16": tuple(reuse_result.current_kv_bf16),
                "r_selection_position": selection.position,
                "r_selection_visible": selection.visible_rows,
                "r_selected": tuple(value & 0xFFFFFFFF
                                    for value in selection.selected),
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


def descriptor_text(binding, steps, shape=MODEL_SHAPE):
    """Build the strict head plus forty-nine-row run descriptor."""
    shape = _shape(shape)
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    lines = [_head_line("run", shape, steps)]
    for name in TENSOR_ORDER:
        tensor = binding.tensors[name]
        lines.append(_row_line(
            SHORT[name], _dtype_token(name), tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    return "\n".join(lines) + "\n"


def conversion_descriptor(binding, output, role="source", shape=MODEL_SHAPE):
    """Build the two-row conversion descriptor for one actual role."""
    shape = _shape(shape)
    weight, scale, weight_name, scale_name, weight_key, scale_key = (
        _conversion_source(binding, role))
    lines = [
        _head_line(_role_operation[role], shape, 1),
        _row_line(weight_key, _dtype_token(weight_name), weight.shape,
                  weight.path, weight.offset, weight.length),
        _row_line(scale_key, _dtype_token(scale_name), scale.shape,
                  scale.path, scale.offset, scale.length),
        f"output {_path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def _converted_path(workdir, role):
    return Path(workdir) / CONVERTED_WO_A[role]


def _convert_role(executable, binding, role, workdir, environment, shape,
                  progress=None):
    """Convert and independently verify one role's wo_a exactly once."""
    if role not in ROLE_NAMES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    output = _converted_path(workdir, role)
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / f"convert-{role}.descriptor"
    text = conversion_descriptor(binding, output, role, shape)
    descriptor = _write_descriptor(descriptor_path, text)
    _artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", {"role": role, "executor": str(executable)})
    operation = _role_operation[role]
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


def read_response(text, binding, steps, test_shape=False, shape=MODEL_SHAPE):
    """Validate the strict response and decode all three states and products."""
    _ = test_shape
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ConsumptionError("argument", "steps must be a positive integer")
    if binding is not None and tuple(shape) == tuple(MODEL_SHAPE):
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
    if fields["op"] != "run":
        raise ConsumptionError("protocol", "response op mismatch")
    for name, wanted in (("source", SOURCE_LAYER),
                         ("consumer", CONSUMER_LAYER), ("reuse", REUSE_LAYER),
                         ("d", dim), ("r", rank), ("a", heads), ("l", head_dim),
                         ("g", groups), ("o", o_rank), ("h", index_heads),
                         ("i", index_dim), ("steps", steps)):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    results = []
    for position in range(steps):
        counts = _field_counts(shape, position)
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        if _decimal(words[2], "step") != position:
            raise ConsumptionError(
                "protocol", f"step {position}: step number mismatch")
        values = _ordered_fields(parts[1:], STEP_ORDER)
        rows = position + 1
        expected_meta = {
            "next": rows, "pool_position": position, "pool_visible": rows,
            "c_next": rows, "c_selection_position": position,
            "c_selection_visible": rows, "r_next": rows,
            "r_selection_position": position, "r_selection_visible": rows,
        }
        record = {"position": position, "rows": rows}
        for name in STEP_META:
            value = _decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in (*STATE_FIELDS, *FORMAL_FIELDS):
            record[name] = _decode_field(
                values[name], f"step {position}.{name}",
                counts[name], FIELD_WIDTH[name])
        for name in ("selected", "candidate_blocks", "c_selected", "r_selected"):
            record[name] = tuple(value & 0xFFFFFFFF for value in record[name])
        results.append(record)
    return results


def compare_run(parsed, expected, shape=MODEL_SHAPE):
    """Bit-exact comparison; only each layer's hidden uses the NaN class."""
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
        for name in STEP_ORDER:
            label = f"step {want['position']}.{name}"
            if name in STEP_META:
                fields[name] = _compare_int32(label, (want[name],), (got[name],))
            elif name in ("hidden_bf16", "c_hidden_bf16", "r_hidden_bf16"):
                fields[name] = _compare_nan_class(
                    label, want[name], got[name], FIELD_WIDTH[name])
            elif FIELD_WIDTH[name] == 4:
                fields[name] = _compare_int32(label, want[name], got[name])
            else:
                fields[name] = _compare_values(
                    label, want[name], got[name], FIELD_WIDTH[name])
        total += sum(value["elements"] for value in fields.values())
        reports[str(want["position"])] = fields
    return total, reports


compare_steps = compare_run


def _step_report(record):
    report = {name: record[name]
              for name in ("position", "rows", *STEP_META)}
    for name in (*STATE_FIELDS, *FORMAL_FIELDS):
        report[name] = _hex_values(record[name], FIELD_WIDTH[name])
    return report


def sequence_payload(source_tokens, consumer_tokens, reuse_tokens,
                     shape=MODEL_SHAPE):
    """P63SEQ01 + steps + zero + per position source D, consumer D, reuse D."""
    dim = _shape(shape)[0]
    counts = {len(source_tokens), len(consumer_tokens), len(reuse_tokens)}
    if len(counts) != 1:
        raise ConsumptionError("input", "input sequence step counts differ")
    body = bytearray()
    for source, consumer, reuse in zip(
            source_tokens, consumer_tokens, reuse_tokens):
        for token in (source, consumer, reuse):
            if len(token) != dim:
                raise ConsumptionError("input", "token width differs from D")
            for code in token:
                body += int(code).to_bytes(2, "little")
    payload = (MAGIC + struct.pack("<II", len(source_tokens), 0)
               + bytes(body))
    expected = 16 + len(source_tokens) * dim * 6
    if len(payload) != expected:
        raise ConsumptionError(
            "input", "input payload length differs from steps*D*6")
    return payload


def _require_mode(path, mode, label):
    """Require one artifact's exact permission bits."""
    try:
        actual = Path(path).stat().st_mode & 0o777
    except OSError as error:
        raise ConsumptionError(
            "identity", f"{label}: runtime artifact is unavailable: {error}") from None
    if actual != mode:
        raise ConsumptionError(
            "identity",
            f"{label}: mode is {actual:04o}, expected {mode:04o}")


def _write_bytes(path, data, label):
    """Create one owner-only file with O_EXCL and verify its mode."""
    target = Path(path).absolute()
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            os.unlink(target)
        except OSError:
            pass
        raise
    os.chmod(target, 0o600)
    _require_mode(target, 0o600, label)
    return {"path": str(target), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def write_inputs(path, source_tokens, consumer_tokens, reuse_tokens,
                 shape=MODEL_SHAPE):
    payload = sequence_payload(
        source_tokens, consumer_tokens, reuse_tokens, shape)
    record = _write_bytes(path, payload, "input sequence")
    record["steps"] = len(source_tokens)
    return record


def _write_descriptor(path, text):
    return _write_bytes(path, text.encode("utf-8"), "descriptor")


def _exclusive_write(directory, name, data):
    return _write_bytes(Path(directory) / name, data, f"raw {name}")


def _write_report(target, report):
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_bytes(target, data, "report")


def _verify_artifacts(sequence, conversions=None, descriptors=None):
    """Verify inherited bytes plus owner-only modes at every boundary."""
    previous._verify_artifacts(sequence, conversions, descriptors)
    _require_mode(sequence["path"], 0o600, "input sequence")
    for role, converted in (conversions or {}).items():
        _require_mode(converted.path, 0o600, f"converted wo_a {role}")
    for label, record in (descriptors or {}).items():
        _require_mode(record["path"], 0o600, f"run descriptor {label}")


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
               "elapsed_seconds", "started", "ended", "seconds")}
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    files.append(_exclusive_write(directory, f"{stem}.process.json", payload))
    timing = {key: process.get(key) for key in
              ("started_monotonic", "elapsed_seconds", "status", "returncode")}
    files.append(_exclusive_write(
        directory, f"{stem}.timing.json",
        (json.dumps(timing, indent=2, sort_keys=True) + "\n").encode("utf-8")))
    return files


def _source_records(executor_sources=None):
    supplied = (() if executor_sources is None else
                tuple(Path(path).absolute() for path in executor_sources))
    paths = list(dict.fromkeys([
        *_REQUIRED_SOURCE_PATHS, *_EXTRA_SOURCES, *supplied]))
    sources = p0060._source_records(paths)
    seen = {record["path"] for record in sources}
    extras = [(_SELF_PATH, _SELF_SHA256,
               "tools/ckpt_ratio1_reuse_attention_runtime.py")]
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


def _shared_core_identity():
    """Pin the exact shared-core module reached through each runtime."""
    for name in _FRESH_REFERENCE:
        module = sys.modules.get(name)
        if (module is None
                or getattr(module, "_shared_core", None) is not _runtime_shared_core):
            raise ConsumptionError(
                "identity", f"runtime shared core lookup changed: {name}")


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
    _shared_core_identity()
    current[p0060.__name__] = {
        "origin": str(p0060._SELF_PATH),
        "source_sha256": p0060._SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_reuse_attention.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_reuse_attention_runtime.py",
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
    report = dict(p0060._callable_identity())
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
    for label, check in (
            ("ratio1_attention", previous.previous._self_source_check),
            ("reindex_attention", previous._self_source_check),
            ("ratio1_reuse_attention", p0060._self_source_check),
            ("ratio1_reuse_attention_runtime", _self_source_check)):
        try:
            check()
        except RuntimeError as error:
            raise ConsumptionError("identity", f"{label}: {error}") from None
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(executor_sources),
            "modules": _modules(), "callables": _callable_identity(),
            "self_code": _self_source_check(),
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(
                checkpoint, descriptors, reference)}


def _conversion_artifact(converted):
    return {"path": converted.path, "bytes": converted.size,
            "sha256": converted.sha256}


def _verify_material(binding, descriptors, digests, conversions, shape):
    _callable_identity()
    _verify_binding_codes(binding, descriptors, digests)
    for converted in conversions.values():
        _verify_converted_codes(converted, shape)


def run(checkpoint, exes, steps=DEFAULT_STEPS, reference=None, report=None,
        artifacts=None, stage="worktree", test_shape=False,
        executor_sources=(), asan_exes=(), asan_preload=None, *,
        shape=MODEL_SHAPE, executor_env=None, progress=None,
        input_tokens=None):
    """Run the fixed layer.20 -> layer.24 -> layer.25 triple-runtime handoff."""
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
              "layers": {"source": SOURCE_LAYER,
                         "consumer": CONSUMER_LAYER,
                         "reuse": REUSE_LAYER},
              "evidence_class": "none", "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder},
              "conversion": {},
              "permissions": {"artifact_directory": None, "descriptors": "0600",
                              "inputs": "0600", "converted": "0600",
                              "report": "0600", "raw": "0600"},
              "counts": {"bound_tensors": len(TENSOR_ORDER),
                         "run_rows": len(TENSOR_ORDER),
                         "converted_payloads": 0}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    workdir = None
    preload = None
    preload_identity = None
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
        if asan_preload is not None:
            preload = Path(asan_preload).absolute()
            if not preload.is_file():
                raise ConsumptionError("io", "asan preload is not a file")
            if not any(is_asan[str(path)] for path in executables):
                raise ConsumptionError(
                    "argument", "asan preload requires at least one --asan-exe")
            preload_identity = _preload_identity(preload)
            result["asan_preload"] = {
                **preload_identity, "stable": False}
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

        def check_preload():
            if preload_identity is not None and (
                    _preload_identity(preload) != preload_identity):
                raise ConsumptionError(
                    "identity",
                    f"asan preload identity changed at {current_stage}")

        if report is not None:
            report_target = base._validate_report_target(checkpoint, report)
        if artifacts is not None:
            artifact_directory = _artifact_target(artifacts, checkpoint)
            try:
                artifact_directory.mkdir(mode=0o700, exist_ok=False)
                os.chmod(artifact_directory, 0o700)
            except FileExistsError:
                raise ConsumptionError(
                    "argument",
                    f"artifact target already exists: {artifact_directory}") from None
            except OSError as error:
                raise ConsumptionError(
                    "io", f"cannot create artifact target: {error}") from None
            _require_mode(artifact_directory, 0o700, "artifact directory")
            result["artifacts"] = {
                "directory": str(artifact_directory),
                "raw": "directory mode 0700; descriptor/stdout/stderr/"
                       "process/timing records mode 0600"}
            result["permissions"] = {
                "artifact_directory": "0700", "descriptors": "0600",
                "inputs": "0600", "converted": "0600",
                "report": "0600", "raw": "0600"}
        tokens = _normalize_tokens(input_tokens, steps, shape)
        note("arguments", {"shape": list(shape), "steps": steps,
                           "executors": len(executables),
                           "tensors": len(TENSOR_ORDER)})

        current_stage = "identity_initial"
        check_preload()
        root, revision, descriptors = _selected_snapshot(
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
            "consumer": list(CONSUMER_TENSOR_ORDER),
            "reuse": list(REUSE_TENSOR_ORDER)}
        result["input_recipe"] = {
            "source": "accepted ckpt_compressor.input_tokens deterministic "
                      "BF16 recipe for layer.20",
            "consumer": "accepted P0056 _consumer_tokens deterministic finite "
                        "BF16 recipe for layer.24",
            "reuse": "P0060 _reuse_tokens deterministic finite BF16 recipe "
                     "for layer.25",
            "semantics": "three independent artificial finite BF16 sequences; "
                         "each layer's own input is supplied per step; none is "
                         "a continuous hidden or real model activation",
            "sharing": "one triple-runtime orchestration reference per step is "
                       "shared by every ordinary executor; no runtime trace",
        }
        result["inputs"] = _binding_inputs_report(tokens, shape)
        result["state_capacity"] = {
            "source_next_position": 0,
            "source_compressed_rows": steps,
            "source_swa_rows": min(steps, WINDOW - 1),
            "consumer_next_position": 0,
            "consumer_swa_rows": min(steps, WINDOW - 1),
            "reuse_next_position": 0,
            "reuse_swa_rows": min(steps, WINDOW - 1),
        }
        result["initial_state"] = {
            "source": {"next_position": 0, "main_packed": [], "main_scales": [],
                       "index_packed": [], "index_scales": [], "swa_bf16": []},
            "consumer": {"next_position": 0, "swa_bf16": []},
            "reuse": {"next_position": 0, "swa_bf16": []},
        }
        digests = _payload_digests(binding)
        note("binding", {"tensors": len(TENSOR_ORDER)})

        current_stage = "identity_start"
        check_preload()
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        base._check_clean(require_clean, start, "start")
        result["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0063-reuse-runtime-"))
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
        check_preload()
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_inputs(
            workdir / "inputs.bin", tokens[0], tokens[1], tokens[2], shape)
        result["sequence"] = sequence
        _artifact_guard(sequence, "inputs")
        if artifact_directory is not None:
            artifact_files.append(_exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", {"bytes": sequence["bytes"]})

        current_stage = "conversion_before"
        check_preload()
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        _verify_artifacts(sequence)
        _verify_binding_codes(binding, descriptors, digests)
        conversions = {}
        for role in ROLE_NAMES:
            current_stage = f"conversion:{role}"
            output = _converted_path(workdir, role)
            text = conversion_descriptor(binding, output, role, shape)
            try:
                converted, descriptor = _convert_role(
                    executables[0], binding, role, workdir,
                    child_environment(executables[0]), shape, note)
            except EvidenceError as error:
                failed = (error.report.get("process")
                          if error.report else None)
                if failed is not None:
                    result["processes"].append(failed)
                    try:
                        artifact_files.extend(_save_process(
                            artifact_directory, f"convert-{role}", text,
                            failed))
                    except OSError:
                        pass
                raise
            _require_mode(converted.path, 0o600, f"{role} converted wo_a")
            result["processes"].append(converted.process)
            artifact_files.extend(_save_process(
                artifact_directory, f"convert-{role}", text,
                converted.process))
            conversions[role] = converted
            result["conversion"][role] = _conversion_report(
                role, binding, executables[0], converted, descriptor)
            result["counts"]["converted_payloads"] = len(conversions)
            note("conversion_done", {
                "role": role, "bytes": converted.size,
                "executor": str(executables[0])})

        current_stage = "conversion_after"
        check_preload()
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence, conversions)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)

        current_stage = "oracle_before"
        check_preload()
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence, conversions)
        _verify_material(binding, descriptors, digests, conversions, shape)
        current_stage = "oracle"
        expected = oracle_steps(
            tokens[0], tokens[1], tokens[2], binding, steps, conversions,
            shape, note)
        public_entry = tuple(shape) == tuple(MODEL_SHAPE)
        result["oracle"] = {
            "source": (
                "ref/ratio1_attention_runtime.py::ratio1_attention_step "
                "(layer.20 Full state) then "
                "ref/reindex_attention_runtime.py::reindex_attention_step "
                "(layer.24 Reindex state) then "
                "ref/ratio1_reuse_attention_runtime.py::"
                "ratio1_reuse_attention_step (layer.25 Reuse state)"
                if public_entry else
                "private same-core runtime entries for all three layers"),
            "entry": "public_step" if public_entry else "private_step",
            "steps": steps, "source_runtime_calls": steps,
            "consumer_runtime_calls": steps, "reuse_runtime_calls": steps,
            "trace": "not provided by P0063; ordinary entries only",
            "state_threading": "each layer's previous returned output.state is "
                               "the next call's state; no external row append, "
                               "window roll or next-position write",
            "final_hidden_rule": "only hidden_bf16, c_hidden_bf16 and "
                                 "r_hidden_bf16 use the existing NaN-class "
                                 "comparison; all other fields are bit-exact",
            "transfer": {
                "shared_prefix": "the post-step layer.20 formal state's exact "
                                 "main visible prefix, including the current "
                                 "row, is borrowed read-only by layer.24 and "
                                 "layer.25",
                "pool": "the layer.20 formal CandidatePool is passed unchanged "
                        "to the consumer and never re-selected",
                "selection": "make_ratio1_reuse_selection borrows the formal "
                             "Reindex selection; position/visible/selected are "
                             "not recomputed or republished",
                "windows": "Reindex and Reuse each commit only their own "
                           "window from their own current_kv",
            },
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        check_preload()
        _boundary(result, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_artifacts(sequence, conversions)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)
        note("oracle_done", {"steps": steps})

        total = 0
        run_text = descriptor_text(binding, steps, shape)
        run_descriptor = _write_descriptor(
            workdir / "run.descriptor", run_text)
        if artifact_directory is not None:
            artifact_files.append(_exclusive_write(
                artifact_directory, "run.descriptor",
                run_text.encode("utf-8")))
        _verify_artifacts(sequence, conversions, {"run": run_descriptor})
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": _file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            result["executors"].append(record)
            child_env = child_environment(executable)
            current_stage = f"executor_before:{executable}"
            check_preload()
            _boundary(result, start, _identity(
                root, descriptors, executables, reference,
                executor_sources), current_stage)
            _verify_artifacts(sequence, conversions, {"run": run_descriptor})
            _verify_binding_codes(binding, descriptors, digests)
            for converted in conversions.values():
                _verify_converted_codes(converted, shape)
            current_stage = f"execute:{executable}"
            arguments = [
                "run", "--descriptor", run_descriptor["path"],
                "--inputs", sequence["path"],
                "--converted-wo-a", conversions["source"].path,
                "--converted-consumer-wo-a", conversions["consumer"].path,
                "--converted-reuse-wo-a", conversions["reuse"].path]
            identity = {
                "descriptor": run_descriptor,
                "inputs": sequence,
                "converted_wo_a": _conversion_artifact(
                    conversions["source"]),
                "converted_consumer_wo_a": _conversion_artifact(
                    conversions["consumer"]),
                "converted_reuse_wo_a": _conversion_artifact(
                    conversions["reuse"]),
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
                            artifact_directory, f"exec{number}", run_text,
                            failed))
                    except OSError:
                        pass
                raise
            result["processes"].append(process)
            artifact_files.extend(_save_process(
                artifact_directory, f"exec{number}", run_text, process))
            mode = {"trace": 0, "ordinary": True, "asan": asan,
                    "process": process, "pass": False}
            record["modes"].append(mode)
            current_stage = f"compare:{executable}"
            parsed = read_response(
                process["stdout"], binding, steps, test_shape, shape)
            comparisons, fields = compare_run(parsed, expected, shape)
            total += comparisons
            mode.update({"comparisons": comparisons, "fields": fields,
                         "pass": True})
            current_stage = f"executor_after:{executable}"
            check_preload()
            _boundary(result, start, _identity(
                root, descriptors, executables, reference,
                executor_sources), current_stage)
            _verify_artifacts(sequence, conversions, {"run": run_descriptor})
            _verify_binding_codes(binding, descriptors, digests)
            for converted in conversions.values():
                _verify_converted_codes(converted, shape)
            note("executor", {"path": str(executable),
                              "comparisons": comparisons})
            record["pass"] = True

        if preload_identity is not None:
            current_stage = "asan_preload_after"
            if _preload_identity(preload) != preload_identity:
                raise ConsumptionError(
                    "identity", "asan preload identity changed during the run")
            result["asan_preload"]["stable"] = True

        current_stage = "identity_end"
        _verify_artifacts(sequence, conversions, {"run": run_descriptor})
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)
        if artifact_directory is not None:
            _require_mode(artifact_directory, 0o700, "artifact directory")
        end = _identity(root, descriptors, executables, reference,
                        executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        result["evidence_window"].update(end=end, stable=True)
        result["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        workdir = None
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
                raw="directory mode 0700; descriptor/stdout/stderr/"
                    "process/timing records mode 0600")
        result.update(
            {"pass": True, **end["git"], "payload_digests": digests,
             "comparisons": {"total": total}, "formal_clean": formal_clean,
             "evidence_class": evidence_class})
        note("done", {"comparisons": total,
                      "evidence_class": evidence_class})
        _callable_identity()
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
    print(f"P0063 phase={phase}" + (f" {fields}" if fields else ""),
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
    print(f"P0063 layers.{SOURCE_LAYER}->{CONSUMER_LAYER}->{REUSE_LAYER}: "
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
