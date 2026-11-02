#!/usr/bin/env python3
"""P0060 layer.20 Full -> layer.24 Reindex -> layer.25 Reuse checkpoint handoff.

Forty-nine tensors are bound from one checkpoint snapshot: the accepted
layer.20 and layer.24 materials plus the thirteen layer.25 reuse tensors.  Each
layer ``wo_a`` is converted once by the first selected executor and
independently dequantized over its complete payload.  Per position the formal
layer.20 ``ratio1_kv`` row extends the shared main/index history, layer.20 Full
publishes the candidate pool, layer.24 Reindex consumes that unchanged pool and
the same shared prefix, and layer.25 Reuse consumes the latest formal Reindex
selection through the contract adapter plus the same shared main prefix.  Only
each layer's own successful ``current_kv`` advances its local window.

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
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import types

_MODULE_FRAME_CODE = sys._getframe().f_code

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_PREVIOUS_NAME = "tools.ckpt_reindex_attention"
_PREVIOUS_PATH = ROOT / "tools/ckpt_reindex_attention.py"
_PREVIOUS_SOURCE = _PREVIOUS_PATH.read_bytes()
_PREVIOUS_SHA256 = hashlib.sha256(_PREVIOUS_SOURCE).hexdigest()
if _PREVIOUS_NAME in sys.modules:
    raise RuntimeError(f"required source tool was preloaded: {_PREVIOUS_NAME}")


class _PreviousSourceLoader(importlib.abc.Loader):
    """Bootstrap the accepted source tool without consulting bytecode."""

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if hashlib.sha256(_PREVIOUS_PATH.read_bytes()).hexdigest() != _PREVIOUS_SHA256:
            raise RuntimeError("source tool changed before bootstrap")
        module.__file__ = str(_PREVIOUS_PATH)
        exec(compile(_PREVIOUS_SOURCE, str(_PREVIOUS_PATH), "exec",
                     dont_inherit=True), module.__dict__)


_PREVIOUS_LOADER = _PreviousSourceLoader()
_PREVIOUS_SPEC = importlib.machinery.ModuleSpec(
    _PREVIOUS_NAME, _PREVIOUS_LOADER, origin=str(_PREVIOUS_PATH))
previous = importlib.util.module_from_spec(_PREVIOUS_SPEC)
sys.modules[_PREVIOUS_NAME] = previous
try:
    _PREVIOUS_LOADER.exec_module(previous)
    if hashlib.sha256(_PREVIOUS_PATH.read_bytes()).hexdigest() != _PREVIOUS_SHA256:
        raise RuntimeError("source tool changed during bootstrap")
except BaseException:
    sys.modules.pop(_PREVIOUS_NAME, None)
    raise

base = previous.base
inv = previous.inv
bounded = previous.bounded
ConsumptionError = previous.ConsumptionError
EvidenceError = previous.EvidenceError
TensorDescriptor = base.TensorDescriptor
TensorBinding = base.TensorBinding
Binding = base.Binding

_FRESH_REFERENCE = ("ref.ratio1_reuse_attention",)
_PRELOADED_REFERENCE = [name for name in _FRESH_REFERENCE if name in sys.modules]
if _PRELOADED_REFERENCE:
    raise RuntimeError(
        "required reference modules were loaded before this tool: "
        + ", ".join(_PRELOADED_REFERENCE))

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    import ref.ratio1_reuse_attention as ref_reuse  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

_MISSING_REFERENCE = [name for name in _FRESH_REFERENCE if name not in sys.modules]
if _MISSING_REFERENCE:
    raise RuntimeError(
        f"required reference modules were not imported: {_MISSING_REFERENCE}")

ref_ratio1_attention = previous.ref_ratio1_attention
ref_reindex = previous.ref_reindex
ref_reindex_indexer = previous.ref_reindex_indexer
ref_full_indexer = previous.ref_full_indexer
ref_fp8_linear = previous.ref_fp8_linear
ref_bf16_grouped = previous.ref_bf16_grouped
ref_dequant = previous.previous.ref_dequant

PLAN = "P0060"
PROTOCOL = "ratio1-reuse-attention-ckpt-v1"
MAGIC = b"P60INP01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
REUSE_LAYER = 25
LAYER = SOURCE_LAYER
ROLES = ("source", "consumer", "reuse")
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
DEFAULT_STEPS = previous.DEFAULT_STEPS
MIN_STEPS, MAX_STEPS = previous.MIN_STEPS, previous.MAX_STEPS
WINDOW = previous.WINDOW
TOPK = previous.TOPK
FNV_OFFSET = previous.FNV_OFFSET
FNV_PRIME = previous.FNV_PRIME
EXECUTOR_TIMEOUT = previous.previous.EXECUTOR_TIMEOUT
_PROCESS_PID = os.getpid()
_RUN_COUNT = 0
_FORMAL_CONSUMED = False

SOURCE_TENSOR_ORDER = previous.SOURCE_TENSOR_ORDER
CONSUMER_TENSOR_ORDER = previous.CONSUMER_TENSOR_ORDER

_R_PREFIX = "layers.25.attn"
R_WQA = f"{_R_PREFIX}.wq_a.weight"
R_WQA_SCALE = f"{_R_PREFIX}.wq_a.scale"
R_WQB = f"{_R_PREFIX}.wq_b.weight"
R_WQB_SCALE = f"{_R_PREFIX}.wq_b.scale"
R_WKV = f"{_R_PREFIX}.wkv.weight"
R_WKV_SCALE = f"{_R_PREFIX}.wkv.scale"
R_WOA = f"{_R_PREFIX}.wo_a.weight"
R_WOA_SCALE = f"{_R_PREFIX}.wo_a.scale"
R_WOB = f"{_R_PREFIX}.wo_b.weight"
R_WOB_SCALE = f"{_R_PREFIX}.wo_b.scale"
R_QNORM = f"{_R_PREFIX}.q_norm.weight"
R_KVNORM = f"{_R_PREFIX}.kv_norm.weight"
R_SINK = f"{_R_PREFIX}.attn_sink"
REUSE_TENSOR_ORDER = (
    R_WQA, R_WQA_SCALE, R_WQB, R_WQB_SCALE, R_WKV, R_WKV_SCALE,
    R_WOA, R_WOA_SCALE, R_WOB, R_WOB_SCALE, R_QNORM, R_KVNORM, R_SINK,
)
ALL_TENSOR_ORDER = (*SOURCE_TENSOR_ORDER, *CONSUMER_TENSOR_ORDER,
                    *REUSE_TENSOR_ORDER)
TENSOR_ORDER = ALL_TENSOR_ORDER
RUN_ROWS = ALL_TENSOR_ORDER
SOURCE_SET = frozenset(SOURCE_TENSOR_ORDER)
CONSUMER_SET = frozenset(CONSUMER_TENSOR_ORDER)
REUSE_SET = frozenset(REUSE_TENSOR_ORDER)
if len(ALL_TENSOR_ORDER) != 49 or len(REUSE_TENSOR_ORDER) != 13:
    raise RuntimeError("fixed P0060 tensor inventory changed")

REUSE_SHORT = {
    R_WQA: "r_wqa_weight", R_WQA_SCALE: "r_wqa_scale",
    R_WQB: "r_wqb_weight", R_WQB_SCALE: "r_wqb_scale",
    R_WKV: "r_wkv_weight", R_WKV_SCALE: "r_wkv_scale",
    R_WOA: "r_woa_weight", R_WOA_SCALE: "r_woa_scale",
    R_WOB: "r_wob_weight", R_WOB_SCALE: "r_wob_scale",
    R_QNORM: "r_qnorm_weight", R_KVNORM: "r_kvnorm_weight", R_SINK: "r_sink",
}
SHORT = {**previous.SHORT, **previous.CONSUMER_SHORT, **REUSE_SHORT}
REUSE_TO_SOURCE = dict(zip(REUSE_TENSOR_ORDER, (
    previous.SOURCE_TENSOR_ORDER[0], previous.SOURCE_TENSOR_ORDER[1],
    previous.SOURCE_TENSOR_ORDER[2], previous.SOURCE_TENSOR_ORDER[3],
    previous.SOURCE_TENSOR_ORDER[4], previous.SOURCE_TENSOR_ORDER[5],
    previous.SOURCE_TENSOR_ORDER[6], previous.SOURCE_TENSOR_ORDER[7],
    previous.SOURCE_TENSOR_ORDER[8], previous.SOURCE_TENSOR_ORDER[9],
    previous.SOURCE_TENSOR_ORDER[10], previous.SOURCE_TENSOR_ORDER[11],
    previous.SOURCE_TENSOR_ORDER[12])))
STORAGE = dict(previous.STORAGE)
RUNTIME = dict(previous.RUNTIME)
DTYPE_TOKEN = dict(previous.DTYPE_TOKEN)
for _name, _source in REUSE_TO_SOURCE.items():
    STORAGE[_name] = previous.STORAGE[_source]
    RUNTIME[_name] = previous.RUNTIME[_source]
del _name, _source

_SOURCE_WOA = previous.SOURCE_TENSOR_ORDER[6]
_SOURCE_WOA_SCALE = previous.SOURCE_TENSOR_ORDER[7]
_ROLE_OPERATION = {
    "source": "convert-source-woa", "consumer": "convert-consumer-woa",
    "reuse": "convert-reuse-woa"}
_ROLE_TENSORS = {
    "source": (_SOURCE_WOA, _SOURCE_WOA_SCALE, "woa_weight", "woa_scale"),
    "consumer": (previous.C_WOA, previous.C_WOA_SCALE,
                 "c_woa_weight", "c_woa_scale"),
    "reuse": (R_WOA, R_WOA_SCALE, "r_woa_weight", "r_woa_scale"),
}
CONVERTED_NAMES = {
    "source": "wo_a.source.bf16", "consumer": "wo_a.consumer.bf16",
    "reuse": "wo_a.reuse.bf16",
}

SOURCE_STEP_ORDER = previous.SOURCE_STEP_ORDER
CONSUMER_STEP_ORDER = previous.CONSUMER_STEP_ORDER
SOURCE_META = previous.SOURCE_META
SOURCE_DIGESTS = previous.SOURCE_DIGESTS
SOURCE_VALUES = previous.SOURCE_VALUES
SOURCE_TRACE_FIELDS = previous.SOURCE_TRACE_FIELDS
CONSUMER_HASH_FIELDS = previous.CONSUMER_HASH_FIELDS
CONSUMER_META_FIELDS = previous.CONSUMER_META_FIELDS
CONSUMER_VALUE_FIELDS = previous.CONSUMER_VALUE_FIELDS
CONSUMER_TRACE_FIELDS = previous.CONSUMER_TRACE_FIELDS
REUSE_HASH_FIELDS = (
    "r_history_main_fnv", "r_history_swa_fnv", "r_selected_fnv")
REUSE_META_FIELDS = (
    "r_selection_position", "r_selection_visible",
    "r_selection_identity", "r_main_identity")
REUSE_VALUE_FIELDS = (
    "r_selected", "r_hidden_bf16", "r_current_kv_bf16")
REUSE_TRACE_FIELDS = (
    "r_rotated_q_bf16", "r_candidates_bf16", "r_indices",
    "r_attention_bf16", "r_inverse_bf16")
REUSE_STEP_ORDER = (
    "r_history_main_fnv", "r_history_swa_fnv", "r_selection_position",
    "r_selection_visible", "r_selected_fnv", "r_selection_identity",
    "r_main_identity", "r_selected", "r_hidden_bf16", "r_current_kv_bf16")
TRACE_ORDER = (*SOURCE_TRACE_FIELDS, *CONSUMER_TRACE_FIELDS,
               *REUSE_TRACE_FIELDS)
HEADER_FIELDS = ("op", "source", "consumer", "reuse", "d", "r", "a", "l",
                 "g", "o", "h", "i", "steps", "trace")
REUSE_WIDTH = {
    "r_selected": 4, "r_hidden_bf16": 2, "r_current_kv_bf16": 2,
    "r_rotated_q_bf16": 2, "r_candidates_bf16": 2, "r_indices": 4,
    "r_attention_bf16": 2, "r_inverse_bf16": 2,
}
WIDTH = {**previous.WIDTH, **REUSE_WIDTH}
_HEX16 = re.compile(r"^[0-9a-f]{16}$")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")
_REUSE_REF_PATH = Path(ref_reuse.__file__).resolve()
_REUSE_REF_SHA256 = hashlib.sha256(_REUSE_REF_PATH.read_bytes()).hexdigest()

_DEFAULT_REQUIRED_SOURCE = (
    ROOT / "tests/attn/ratio1_reuse_attention_ckpt_exec.cpp")
_DEFAULT_OPTIONAL_SOURCES = tuple(
    path for path in (
        ROOT / "tests/attn/ratio1_reuse_attention_fixture.h",
        ROOT / "tests/attn/ratio1_attention_production_fixture.h",
        ROOT / "tests/attn/ratio1_kv_production_fixture.h",
        ROOT / "tests/attn/reindex_attention_production_fixture.h",
        *sorted(ROOT.glob("tests/attn/ratio1_reuse_attention_ckpt_*.h")),
        *sorted(ROOT.glob("tests/attn/ratio1_reuse_attention_ckpt_*.cpp")),
    ) if path.is_file())
_INCLUDE_ROOTS = (
    ROOT / "tests/attn", ROOT / "tests/core", ROOT / "tests/quant",
    ROOT / "src/attn", ROOT / "src/core", ROOT / "src/quant",
    ROOT / "include")


def _quoted_includes(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ()
    return tuple(
        line.split('"', 2)[1] for line in text.splitlines()
        if line.strip().startswith('#include "') and line.count('"') >= 2)


def _include_closure(required, optional=()):
    """Resolve every quoted include; missing required roots/links fail closed."""
    seen = set()
    pending = []
    for path in required:
        path = Path(path).absolute()
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source root is missing: {path}")
        pending.append(path)
    for path in optional:
        path = Path(path).absolute()
        if path.is_file():
            pending.append(path)
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source include is missing: {path}")
        seen.add(path)
        for include in _quoted_includes(path):
            candidates = []
            if include.startswith("df/"):
                candidates.append(ROOT / "include" / include)
            else:
                candidates.append(path.parent / include)
                candidates.extend(root / include for root in _INCLUDE_ROOTS)
            found = False
            for candidate in candidates:
                candidate = candidate.resolve()
                try:
                    candidate.relative_to(ROOT)
                except ValueError:
                    continue
                if candidate.is_file():
                    pending.append(candidate)
                    found = True
                    break
            if not found:
                raise ConsumptionError(
                    "io", f"unresolved quoted include {include!r} in {path}")
    return tuple(sorted(seen, key=str))


_DEFAULT_SOURCES = _include_closure(
    (_DEFAULT_REQUIRED_SOURCE,), _DEFAULT_OPTIONAL_SOURCES)
_EXTRA_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _DEFAULT_SOURCES
}

_INITIAL_MODULE_IDENTITIES = base._module_identities()
_NEW_MODULE_OBJECTS = {}
for _name, _module in sorted(sys.modules.items()):
    if _name != "ref.ratio1_reuse_attention" and not _name.startswith("ref."):
        continue
    if _name in previous._MODULE_OBJECTS:
        continue
    _loader = getattr(_module, "__loader__", None)
    _spec = getattr(_module, "__spec__", None)
    if _loader is None or _spec is None:
        raise RuntimeError(
            f"new reference module was not source-only loaded: {_name}")
    _NEW_MODULE_OBJECTS[_name] = (_module, _loader, _spec)
if "ref.ratio1_reuse_attention" not in _NEW_MODULE_OBJECTS:
    raise RuntimeError("ref.ratio1_reuse_attention module object was not pinned")
_MODULE_OBJECTS = {
    **previous._MODULE_OBJECTS, **_NEW_MODULE_OBJECTS,
    __name__: (sys.modules[__name__], _SELF_LOADER, _SELF_SPEC)}
del _name, _module, _loader, _spec


def _shape(shape):
    return previous._shape(shape)


def _product(values):
    return base._product(values)


def expected_layout(shape=MODEL_SHAPE):
    """Return the forty-nine fixed tensor expectations in protocol order."""
    shape = _shape(shape)
    layout = dict(previous.expected_layout(shape))
    for reuse, source in REUSE_TO_SOURCE.items():
        layout[reuse] = layout[source]
    return layout


def _reuse_snapshot(root, shape, descriptors):
    """Bind the thirteen layer.25 tensors from the same index and headers."""
    layout = expected_layout(shape)
    try:
        with (root / inv.INDEX_NAME).open(encoding="utf-8") as source:
            index = json.load(source,
                              object_pairs_hook=inv._reject_duplicates,
                              parse_constant=inv._reject_constant)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ConsumptionError("index_json", "weight_map must be an object")
        headers = {}
        for name in REUSE_TENSOR_ORDER:
            shard_name = weight_map.get(name)
            if not isinstance(shard_name, str) or not shard_name:
                raise ConsumptionError("matrix", f"missing {name}")
            if bounded._basename(shard_name) != shard_name:
                raise ConsumptionError(
                    "index_json", f"unsafe shard name: {shard_name!r}")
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
                "P0060 fixed layer.25 binding", None)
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
        if set(descriptors) != set(ALL_TENSOR_ORDER):
            raise ConsumptionError("descriptor", "selected tensor set mismatch")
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
    return descriptors


def _selected_snapshot(checkpoint, reference=inv.DEFAULT_REFERENCE,
                       shape=MODEL_SHAPE):
    """Bind layer.20/24/25 descriptors from one checkpoint snapshot."""
    shape = _shape(shape)
    reference = inv.DEFAULT_REFERENCE if reference is None else reference
    root, revision, descriptors = previous._selected_snapshot(
        checkpoint, reference, shape)
    descriptors = _reuse_snapshot(root, shape, dict(descriptors))
    return root, revision, descriptors


def _payload_codes(descriptor, data, name):
    return previous._payload_codes(descriptor, data, name)


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE,
                  shape=MODEL_SHAPE):
    """Read once and validate every encoded payload of all forty-nine tensors."""
    shape = _shape(shape)
    reference = inv.DEFAULT_REFERENCE if reference is None else reference
    root, revision, descriptors = _selected_snapshot(
        checkpoint, reference, shape)
    inherited = previous.load_bindings(checkpoint, reference, shape)
    if inherited.root != root or inherited.revision != revision:
        raise ConsumptionError("identity", "inherited binding snapshot changed")
    tensors = dict(inherited.tensors)
    for name in REUSE_TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        codes, widened_sha = _payload_codes(descriptor, data, name)
        tensors[name] = TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    if set(tensors) != set(ALL_TENSOR_ORDER):
        raise ConsumptionError("identity", "binding tensor set changed")
    return Binding(root, revision, shape, tensors)


def _reuse_tokens(steps, shape=MODEL_SHAPE):
    """Independent finite BF16 reuse recipe varied by row and channel."""
    dim = _shape(shape)[0]
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ConsumptionError("argument", "steps must be a positive integer")
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 119 + ((index * 5 + position * 13) % 7)
            fraction = (97 * index + 23 * position + 11) % 128
            sign = int((index * 7 + position * 3) % 11 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


def default_tokens(steps, shape=MODEL_SHAPE):
    """Three deterministic independent input sequences."""
    source, consumer = previous.default_tokens(steps, shape)
    reuse = _reuse_tokens(steps, shape)
    return (source, consumer, reuse)


def normalize_tokens(value, steps, shape=MODEL_SHAPE):
    """Accept None, a {source, consumer, reuse} mapping, or a triple."""
    dim = _shape(shape)[0]
    if value is None:
        return default_tokens(steps, shape)
    if isinstance(value, dict):
        if set(value) != set(ROLES):
            raise ConsumptionError(
                "argument",
                "input_tokens mapping needs source, consumer and reuse")
        sequences = tuple(value[role] for role in ROLES)
    else:
        try:
            sequences = tuple(value)
        except TypeError:
            sequences = ()
        if len(sequences) != 3:
            raise ConsumptionError(
                "argument",
                "input_tokens must be None or a (source, consumer, reuse) triple")
    result = []
    for role, tokens in zip(ROLES, sequences):
        try:
            rows = tuple(tuple(token) for token in tokens)
        except TypeError:
            raise ConsumptionError(
                "input", f"{role} sequence is not a sequence of tokens") from None
        if len(rows) != steps:
            raise ConsumptionError(
                "input", f"{role} sequence length differs from steps")
        for position, row in enumerate(rows):
            if len(row) != dim:
                raise ConsumptionError(
                    "input", f"{role}[{position}] width differs from D")
            for code in row:
                if (not isinstance(code, int) or isinstance(code, bool)
                        or not 0 <= code <= 0xFFFF):
                    raise ConsumptionError(
                        "input", f"{role}[{position}] is not a raw uint16")
            base._widen_bf16(row, f"{role}[{position}]")
        result.append(rows)
    return tuple(result)


def _reuse_field_counts(shape, position):
    dim, rank, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    size = previous.previous._counts(shape, position)
    return {
        "r_selected": size["selected"],
        "r_hidden_bf16": dim,
        "r_current_kv_bf16": head_dim,
        "r_rotated_q_bf16": heads * head_dim,
        "r_candidates_bf16": (size["n"] + size["selected"]) * head_dim,
        "r_indices": size["slots"],
        "r_attention_bf16": heads * head_dim,
        "r_inverse_bf16": heads * head_dim,
    }


def _reuse_meta(position, shape):
    size = previous.previous._counts(shape, position)
    return {
        "r_selection_position": position,
        "r_selection_visible": size["rows"],
        "r_selection_identity": 1,
        "r_main_identity": 1,
    }


def _selected_fnv(values):
    return previous._pool_digest(tuple(values))


def _fp8_matrix(name, scale_name, n, k, binding):
    return ref_fp8_linear.FP8Matrix(
        n, k, tuple(binding.tensors[name].codes),
        tuple(binding.tensors[scale_name].codes))


def _reuse_attention_params(binding, converted, shape):
    dim, rank, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    return ref_reuse.Ratio1ReuseAttentionParams(
        wq_a=_fp8_matrix(R_WQA, R_WQA_SCALE, rank, dim, binding),
        q_norm_weight_bf16=tuple(binding.tensors[R_QNORM].codes),
        wq_b=_fp8_matrix(R_WQB, R_WQB_SCALE, q_rows, rank, binding),
        wkv=_fp8_matrix(R_WKV, R_WKV_SCALE, head_dim, dim, binding),
        kv_norm_weight_bf16=tuple(binding.tensors[R_KVNORM].codes),
        wo_a=ref_bf16_grouped.Bf16GroupedMatrix(
            groups, o_rank, q_rows // groups, tuple(converted.codes)),
        wo_b=_fp8_matrix(R_WOB, R_WOB_SCALE, dim, o_rows, binding),
        sink_bits=tuple(binding.tensors[R_SINK].codes),
    )


def _kv_step(token, position, params, shape):
    return previous.previous._kv_step(token, position, params, shape)


def _source_trace(token, position, history, params, shape):
    return previous._source_trace(token, position, history, params, shape)


def _consumer_trace(token, position, history, pool, params, shape):
    return previous._consumer_trace(token, position, history, pool, params,
                                    shape)


def _reuse_trace(token, position, history, selection, params, shape):
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_reuse.trace_ratio1_reuse_attention(
            token, position, history, selection, params)
    return ref_reuse._evaluate(
        token, position, history, selection, params,
        shape=tuple(shape)[:6], observe=True)


def _validate_reuse_selection(selection, position, visible_rows, expected,
                              name):
    """Borrowed fields must be the formal producer selection itself."""
    if not isinstance(selection, ref_reuse.Ratio1ReuseSelection):
        raise ValueError("adapter returned a different selection type")
    if selection.position != position:
        raise ValueError("adapter position differs from the step")
    if selection.visible_rows != visible_rows:
        raise ValueError("adapter visible rows differ from the prefix")
    if selection.selected is not expected:
        raise ValueError("adapter did not borrow the formal selected span")
    previous._validate_selection(tuple(selection.selected), visible_rows,
                                 None, name)


def oracle_steps(source_tokens, consumer_tokens, reuse_tokens, binding, steps,
                 conversions, shape=MODEL_SHAPE, progress=None):
    """Run one formal upstream and three observed attention cores per step."""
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
                    "input", f"{role}[{position}] length does not match D")
            base._widen_bf16(token, f"{role}[{position}]")

    kv_params = previous.previous._kv_params(binding)
    source_params = previous.previous._attention_params(
        binding, conversions["source"], shape)
    consumer_params = previous._consumer_attention_params(
        binding, conversions["consumer"], shape)
    reuse_params = _reuse_attention_params(
        binding, conversions["reuse"], shape)
    source_local, consumer_local, reuse_local = [], [], []
    main_packed, main_scales = [], []
    index_packed, index_scales = [], []
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    index_packed_stride, index_scale_stride = index_dim // 2, index_dim // 32
    records = []
    for position, (source, consumer, reuse) in enumerate(
            zip(source_tokens, consumer_tokens, reuse_tokens)):
        started = time.monotonic()
        try:
            rows = _kv_step(tuple(source), position, kv_params, shape)
            size = previous.previous._counts(shape, position)
            if rows.position != position:
                raise ValueError("upstream position differs from the input")
            if (len(rows.main_packed) != packed_stride
                    or len(rows.main_scales) != scale_stride
                    or len(rows.index_packed) != index_packed_stride
                    or len(rows.index_scales) != index_scale_stride):
                raise ValueError("upstream row length differs from its metadata")
            main_packed.extend(rows.main_packed)
            main_scales.extend(rows.main_scales)
            index_packed.extend(rows.index_packed)
            index_scales.extend(rows.index_scales)
            if (len(main_packed) != size["rows"] * packed_stride
                    or len(main_scales) != size["rows"] * scale_stride
                    or len(index_packed) != size["rows"] * index_packed_stride
                    or len(index_scales) != size["rows"] * index_scale_stride):
                raise ValueError("visible history length differs from position")

            shared_main_packed = tuple(main_packed)
            shared_main_scales = tuple(main_scales)
            shared_index = ref_full_indexer.FullIndexerHistory(
                tuple(index_packed), tuple(index_scales))
            source_history = ref_ratio1_attention.Ratio1AttentionHistory(
                tuple(source_local), shared_main_packed, shared_main_scales,
                shared_index)
            source_trace = _source_trace(
                tuple(source), position, source_history, source_params, shape)
            source_output = source_trace.output
            if (source_output.selection.pool.position != position
                    or source_output.selection.pool.visible_rows
                    != size["rows"]):
                raise ValueError("candidate pool metadata differs from position")
            if len(source_output.selection.selected) != size["selected"]:
                raise ValueError("selected slot count differs from metadata")
            if (len(source_output.selection.pool.blocks)
                    != size["pool_blocks"]):
                raise ValueError("candidate block count differs from metadata")
            pool = source_output.selection.pool
            slots = ref_reindex_indexer._pool_slots(position, pool)
            previous._validate_selection(
                tuple(source_output.selection.selected), size["rows"], None,
                "selected")
            base._widen_bf16(
                source_output.current_kv_bf16, "source current_kv")

            consumer_history = ref_reindex.ReindexAttentionHistory(
                tuple(consumer_local), shared_main_packed,
                shared_main_scales, shared_index)
            c_history_main = previous.previous._fnv1a64(
                (bytes(consumer_history.main_packed),
                 bytes(consumer_history.main_scales)))
            c_history_index = previous.previous._fnv1a64(
                (bytes(consumer_history.index.packed),
                 bytes(consumer_history.index.scales)))
            c_history_swa = previous.previous._fnv1a64(
                (previous.previous._bf16_bytes(consumer_history.swa_bf16),))
            consumer_trace = _consumer_trace(
                tuple(consumer), position, consumer_history, pool,
                consumer_params, shape)
            consumer_output = consumer_trace.output
            if (consumer_output.selection.position != position
                    or consumer_output.selection.visible_rows
                    != size["rows"]):
                raise ValueError(
                    "consumer selection metadata differs from position")
            previous._validate_selection(
                tuple(consumer_output.selection.selected), size["rows"], slots,
                "c_selected")
            base._widen_bf16(
                consumer_output.current_kv_bf16, "consumer current_kv")

            selection = ref_reuse.make_ratio1_reuse_selection(consumer_output)
            _validate_reuse_selection(
                selection, position, size["rows"],
                consumer_output.selection.selected, "r_selected")
            reuse_history = ref_reuse.Ratio1ReuseAttentionHistory(
                tuple(reuse_local), shared_main_packed, shared_main_scales)
            if (reuse_history.main_packed is not
                    consumer_history.main_packed
                    or reuse_history.main_scales is not
                    consumer_history.main_scales):
                raise ValueError("reuse did not borrow the shared main prefix")
            reuse_trace = _reuse_trace(
                tuple(reuse), position, reuse_history, selection, reuse_params,
                shape)
            reuse_output = reuse_trace.output
            base._widen_bf16(
                reuse_output.current_kv_bf16, "reuse current_kv")
            if (len(reuse_trace.rotated_q_bf16) != heads * head_dim
                    or len(reuse_trace.candidates_bf16)
                    != (size["n"] + size["selected"]) * head_dim
                    or len(reuse_trace.indices) != size["slots"]
                    or len(reuse_trace.attention_bf16) != heads * head_dim
                    or len(reuse_trace.inverse_bf16) != heads * head_dim):
                raise ValueError("reuse trace length differs from metadata")

            record = {
                "position": position, "n": size["n"], "rows": size["rows"],
                "selected_rows": size["selected"], "blocks": size["blocks"],
                "pool_blocks": size["pool_blocks"], "kv_position": position,
                "pool_position": pool.position,
                "pool_visible": pool.visible_rows,
                "kv_main_packed": tuple(rows.main_packed),
                "kv_main_scales": tuple(rows.main_scales),
                "kv_index_packed": tuple(rows.index_packed),
                "kv_index_scales": tuple(rows.index_scales),
                "hidden_bf16": tuple(source_output.hidden_bf16),
                "current_kv_bf16": tuple(source_output.current_kv_bf16),
                "selected": tuple(source_output.selection.selected),
                "candidate_blocks": tuple(pool.blocks),
                **{name: tuple(getattr(source_trace, name))
                   for name in SOURCE_TRACE_FIELDS},
                "c_history_main_fnv": c_history_main,
                "c_history_index_fnv": c_history_index,
                "c_history_swa_fnv": c_history_swa,
                "c_pool_position": pool.position,
                "c_pool_visible": pool.visible_rows,
                "c_pool_fnv": previous._pool_digest(pool.blocks),
                "c_hidden_bf16": tuple(consumer_output.hidden_bf16),
                "c_current_kv_bf16": tuple(consumer_output.current_kv_bf16),
                "c_selection_position": consumer_output.selection.position,
                "c_selection_visible": consumer_output.selection.visible_rows,
                "c_selected": tuple(consumer_output.selection.selected),
                **{name: tuple(getattr(consumer_trace, name[2:]))
                   for name in CONSUMER_TRACE_FIELDS},
                "r_history_main_fnv": previous.previous._fnv1a64(
                    (bytes(main_packed), bytes(main_scales))),
                "r_history_swa_fnv": previous.previous._fnv1a64(
                    (previous.previous._bf16_bytes(tuple(reuse_local)),)),
                "r_selection_position": selection.position,
                "r_selection_visible": selection.visible_rows,
                "r_selected_fnv": _selected_fnv(selection.selected),
                "r_selection_identity": 1,
                "r_main_identity": 1,
                "r_selected": tuple(selection.selected),
                "r_hidden_bf16": tuple(reuse_output.hidden_bf16),
                "r_current_kv_bf16": tuple(reuse_output.current_kv_bf16),
                **{name: tuple(getattr(reuse_trace, name[2:]))
                   for name in REUSE_TRACE_FIELDS},
            }
            for name in ("selected", "candidate_blocks", "indices",
                         "c_selected", "c_indices", "r_selected",
                         "r_indices"):
                record[name] = tuple(value & 0xFFFFFFFF
                                     for value in record[name])
            record.update(previous.previous._history_digests(
                main_packed, main_scales, index_packed, index_scales,
                source_local))
            counts = previous.previous._field_counts(shape, position)
            counts.update(previous._consumer_field_counts(shape, position))
            counts.update(_reuse_field_counts(shape, position))
            for name, length in counts.items():
                if len(record[name]) != length:
                    raise ValueError(f"{name} length differs from its metadata")
            source_local.extend(source_output.current_kv_bf16)
            consumer_local.extend(consumer_output.current_kv_bf16)
            reuse_local.extend(reuse_output.current_kv_bf16)
            keep = (WINDOW - 1) * head_dim
            for local in (source_local, consumer_local, reuse_local):
                if len(local) > keep:
                    del local[:len(local) - keep]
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


def _head_line(op, shape, steps, trace):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    fields = (f"op={op} source={SOURCE_LAYER} consumer={CONSUMER_LAYER} "
              f"reuse={REUSE_LAYER} d={dim} r={rank} a={heads} "
              f"l={head_dim} g={groups} o={o_rank} h={index_heads} "
              f"i={index_dim} steps={steps} trace={int(trace)}")
    return f"head {PROTOCOL} {fields}"


def _dtype_token(name):
    return DTYPE_TOKEN[STORAGE[name]]


def _conversion_source(binding, role):
    """Resolve the actual role tensors; canonical keys are only a view."""
    if role not in ROLES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    weight_name, scale_name, weight_key, scale_key = _ROLE_TENSORS[role]
    weight = binding.tensors.get(weight_name)
    scale = binding.tensors.get(scale_name)
    if weight is None or scale is None:
        raise ConsumptionError("identity", f"{role} wo_a binding is missing")
    if weight.name != weight_name or scale.name != scale_name:
        raise ConsumptionError(
            "identity", f"{role} wo_a binding name differs from its role")
    if (weight.dtype != STORAGE[weight_name]
            or scale.dtype != STORAGE[scale_name]):
        raise ConsumptionError(
            "identity", f"{role} wo_a binding dtype differs from its role")
    return weight, scale, weight_name, scale_name, weight_key, scale_key


def _conversion_view(binding, role):
    """Expose actual role tensors under the accepted helper's canonical keys."""
    weight, scale, weight_name, scale_name, _, _ = _conversion_source(
        binding, role)
    view = Binding(
        binding.root, binding.revision, binding.shape,
        {previous.previous.WOA: weight,
         previous.previous.WOA_SCALE: scale})
    if (view.tensors[previous.previous.WOA].name != weight_name
            or view.tensors[previous.previous.WOA_SCALE].name != scale_name):
        raise ConsumptionError(
            "identity", "conversion adapter changed its actual tensor names")
    return view


def conversion_descriptor(binding, output, role="source", shape=MODEL_SHAPE):
    """Build the two-row conversion descriptor for one role."""
    shape = _shape(shape)
    weight, scale, weight_name, scale_name, weight_key, scale_key = (
        _conversion_source(binding, role))
    lines = [
        _head_line(_ROLE_OPERATION[role], shape, 1, 0),
        previous.previous._row_line(
            weight_key, _dtype_token(weight_name), weight.shape,
            weight.path, weight.offset, weight.length),
        previous.previous._row_line(
            scale_key, _dtype_token(scale_name), scale.shape,
            scale.path, scale.offset, scale.length),
        f"output {previous.previous._path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def verify_conversion(binding, path, role="source", shape=MODEL_SHAPE):
    """Stream the full role wo_a payload through the independent dequantizer."""
    _conversion_source(binding, role)
    result = dict(previous.previous.verify_conversion(
        _conversion_view(binding, role), Path(path), shape))
    weight_name, scale_name, _, _ = _ROLE_TENSORS[role]
    result.update({
        "role": role,
        "actual": {"weight": weight_name, "scale": scale_name},
        "canonical_keys": {
            "weight": previous.previous.WOA,
            "scale": previous.previous.WOA_SCALE},
        "adapter": "actual role intervals exposed under accepted helper keys",
    })
    return result


def _converted_path(workdir, role):
    return Path(workdir) / CONVERTED_NAMES[role]


def _convert_role(executable, binding, role, workdir, environment, shape,
                  progress=None):
    """Convert and fully verify one role's wo_a once."""
    if role not in ROLES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    output = _converted_path(workdir, role)
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / f"convert-{role}.descriptor"
    text = conversion_descriptor(binding, output, role, shape)
    descriptor = write_descriptor(descriptor_path, text)
    previous.previous._artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", {"role": role, "executor": str(executable)})
    operation = _ROLE_OPERATION[role]
    process = _execute_cli(
        executable, [operation, "--descriptor", str(descriptor_path)],
        operation, environment=environment, identity=descriptor)
    try:
        previous.previous._artifact_guard(
            descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = previous.previous._parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, role, shape)
        converted = previous.previous._load_converted(
            output, binding, process, verification, shape)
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


def descriptor_text(binding, steps, trace, shape=MODEL_SHAPE):
    """Build the strict head-plus-forty-nine-row run descriptor for one mode."""
    shape = _shape(shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    lines = [_head_line("run", shape, steps, trace)]
    for name in ALL_TENSOR_ORDER:
        tensor = binding.tensors[name]
        lines.append(previous.previous._row_line(
            SHORT[name], _dtype_token(name), tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    return "\n".join(lines) + "\n"


def write_descriptor(path, text):
    return previous.write_descriptor(path, text)


def sequence_payload(source_tokens, consumer_tokens, reuse_tokens,
                     shape=MODEL_SHAPE):
    """P60INP01 + steps + zero + per position source D, consumer D, reuse D."""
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


def write_inputs(path, source_tokens, consumer_tokens, reuse_tokens,
                 shape=MODEL_SHAPE):
    payload = sequence_payload(
        source_tokens, consumer_tokens, reuse_tokens, shape)
    target = Path(path).absolute()
    with target.open("xb") as output:
        output.write(payload)
    return {"path": str(target), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "steps": len(source_tokens)}


def _verify_binding_codes(binding, descriptors, digests):
    """Re-read every interval and prove binding codes equal its actual bytes."""
    if type(binding) is not Binding:
        raise ConsumptionError("identity", "binding type changed")
    if set(binding.tensors) != set(ALL_TENSOR_ORDER):
        raise ConsumptionError(
            "identity", "binding tensor set differs from the selected snapshot")
    for name in ALL_TENSOR_ORDER:
        descriptor = descriptors[name]
        tensor = binding.tensors[name]
        if (type(descriptor) is not TensorDescriptor
                or type(tensor) is not TensorBinding):
            raise ConsumptionError(
                "identity", f"binding material type changed: {name}")
        observed = (tensor.name, tensor.path, tensor.offset, tensor.length,
                    tensor.dtype, tuple(tensor.shape))
        selected = (descriptor.name, descriptor.path, descriptor.offset,
                    descriptor.length, descriptor.dtype,
                    tuple(descriptor.shape))
        if observed != selected:
            raise ConsumptionError(
                "identity", f"binding tensor differs from its snapshot: {name}")
        data, read = base._read_interval(descriptor, f"{name} codes")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")
        codes, widened_sha = _payload_codes(descriptor, data, name)
        if tuple(codes) != tuple(tensor.codes):
            raise ConsumptionError(
                "identity", f"binding codes differ from payload bytes: {name}")
        if widened_sha is not None and widened_sha != tensor.widened_sha256:
            raise ConsumptionError(
                "identity", f"binding widened identity changed: {name}")


def _verify_converted_codes(converted, shape=MODEL_SHAPE):
    previous._verify_converted_codes(converted, shape)


def _binding_report(binding):
    items = {}
    for name in ALL_TENSOR_ORDER:
        tensor = binding.tensors[name]
        if name in SOURCE_SET:
            role, layer = "source", SOURCE_LAYER
        elif name in CONSUMER_SET:
            role, layer = "consumer", CONSUMER_LAYER
        else:
            role, layer = "reuse", REUSE_LAYER
        source_name = (previous.CONSUMER_TO_SOURCE.get(name)
                       or REUSE_TO_SOURCE.get(name) or name)
        item = {"key": SHORT[name], "name": name, "role": role,
                "layer": layer, "path": tensor.path,
                "offset": tensor.offset, "length": tensor.length,
                "dtype": tensor.dtype, "shape": list(tensor.shape),
                "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": STORAGE[source_name]},
                "reads": [tensor.read]}
        if tensor.dtype == "BF16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        items[SHORT[name]] = item
    return items


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256
            for name in ALL_TENSOR_ORDER}


def _inputs_report(tokens, shape):
    dim = _shape(shape)[0]
    entries = {}
    for role, sequence in zip(ROLES, tokens):
        entries[role] = [
            {"position": position, "elements": dim,
             "codes": [f"{code:04x}" for code in token],
             "sha256": base._bits_sha(token, 2)}
            for position, token in enumerate(sequence)]
    return entries


def read_response(text, binding, steps, trace=0, test_shape=False,
                  shape=MODEL_SHAPE):
    """Validate the strict response and decode source, consumer and reuse."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if (not isinstance(steps, int) or isinstance(steps, bool) or steps < 1):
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
    if len(header) != 16 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = previous.previous._ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (
            ("source", SOURCE_LAYER), ("consumer", CONSUMER_LAYER),
            ("reuse", REUSE_LAYER), ("d", dim), ("r", rank),
            ("a", heads), ("l", head_dim), ("g", groups),
            ("o", o_rank), ("h", index_heads), ("i", index_dim),
            ("steps", steps), ("trace", trace)):
        if previous.previous._decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    names = list(SOURCE_STEP_ORDER) + list(CONSUMER_STEP_ORDER)
    names += list(REUSE_STEP_ORDER)
    if trace:
        names += list(TRACE_ORDER)
    results = []
    for position in range(steps):
        size = previous.previous._counts(shape, position)
        counts = previous.previous._field_counts(shape, position)
        counts.update(previous._consumer_field_counts(shape, position))
        counts.update(_reuse_field_counts(shape, position))
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        if previous.previous._decimal(words[2], "step") != position:
            raise ConsumptionError(
                "protocol", f"step {position}: step number mismatch")
        values = previous.previous._ordered_fields(parts[1:], names)
        record = {"position": position}
        expected_meta = {
            "position": position, "n": size["n"], "rows": size["rows"],
            "selected_rows": size["selected"], "blocks": size["blocks"],
            "pool_blocks": size["pool_blocks"], "kv_position": position,
            "pool_position": position, "pool_visible": size["rows"],
        }
        expected_meta.update(previous._consumer_meta(position, shape))
        expected_meta.update(_reuse_meta(position, shape))
        for name in (*SOURCE_META, *CONSUMER_META_FIELDS, *REUSE_META_FIELDS):
            value = previous.previous._decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in (*SOURCE_DIGESTS, *CONSUMER_HASH_FIELDS,
                     *REUSE_HASH_FIELDS):
            if _HEX16.fullmatch(values[name]) is None:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} encoding")
            record[name] = int(values[name], 16)
        value_names = list(SOURCE_VALUES) + list(CONSUMER_VALUE_FIELDS)
        value_names += list(REUSE_VALUE_FIELDS)
        if trace:
            value_names += list(TRACE_ORDER)
        for name in value_names:
            record[name] = previous.previous._decode_field(
                values[name], f"step {position}.{name}",
                counts[name], WIDTH[name])
        for name in ("selected", "candidate_blocks", "indices", "c_selected",
                     "c_indices", "r_selected", "r_indices"):
            if name in record:
                record[name] = tuple(value & 0xFFFFFFFF
                                     for value in record[name])
        results.append(record)
    return results


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Compare the inherited products and the new Reuse seam."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    shape = _shape(shape)
    total, reports = previous.compare_run(parsed, expected, trace, shape)
    reuse_names = list(REUSE_VALUE_FIELDS)
    if trace:
        reuse_names += list(REUSE_TRACE_FIELDS)
    for got, want in zip(parsed, expected):
        stage = reports[str(want["position"])]
        for name in (*REUSE_META_FIELDS, *REUSE_HASH_FIELDS):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        for name in reuse_names:
            if name == "r_hidden_bf16":
                stage[name] = previous.previous._compare_nan_class(
                    f"step {want['position']}.{name}", want[name], got[name],
                    WIDTH[name])
            elif WIDTH[name] == 4:
                stage[name] = previous.previous._compare_int32(
                    f"step {want['position']}.{name}", want[name], got[name])
            else:
                stage[name] = base._compare_values(
                    f"step {want['position']}.{name}", want[name], got[name],
                    WIDTH[name])
        total += sum(stage[name]["elements"] for name in reuse_names)
    return total, reports


def _step_report(record):
    report = previous._step_report(record)
    for name in REUSE_META_FIELDS:
        report[name] = record[name]
    for name in REUSE_HASH_FIELDS:
        report[name] = f"{record[name]:016x}"
    for name in (*REUSE_VALUE_FIELDS, *REUSE_TRACE_FIELDS):
        report[name] = previous.previous._hex_values(record[name], WIDTH[name])
    return report


def _source_records(executor_sources=None):
    sources = base._source_records()
    seen = {record["path"] for record in sources}
    extras = [
        (_SELF_PATH, _SELF_SHA256, "tools/ckpt_ratio1_reuse_attention.py"),
        (_REUSE_REF_PATH, _REUSE_REF_SHA256, "ref/ratio1_reuse_attention.py"),
        (previous.previous._SELF_PATH, previous.previous._SELF_SHA256,
         "tools/ckpt_ratio1_attention.py"),
        (previous._SELF_PATH, previous._SELF_SHA256,
         "tools/ckpt_reindex_attention.py"),
    ]
    paths = list(_DEFAULT_SOURCES)
    if executor_sources is not None:
        requested = [Path(path).absolute() for path in executor_sources]
        paths.extend(requested)
        paths.extend(_include_closure(requested))
        paths = list(dict.fromkeys(paths))
    for path in paths:
        path = Path(path).absolute()
        try:
            relative = path.relative_to(ROOT).as_posix()
        except ValueError:
            relative = str(path)
        loaded = _EXTRA_SOURCES_INITIAL.get(path)
        extras.append((path, loaded, relative))
    for path, loaded, relative in extras:
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        sha256 = base._file_sha256(path)
        if loaded is None:
            loaded = sha256
        elif sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    return sources


def _modules():
    if (globals().get("__spec__") is not _SELF_SPEC
            or globals().get("__loader__") is not _SELF_LOADER
            or Path(globals().get("__file__", "")).resolve() != _SELF_PATH):
        raise ConsumptionError(
            "identity", "tool module identity changed: loader/spec/file")
    if _SELF_SPEC is not None and (
            _SELF_SPEC.loader is not _SELF_LOADER
            or Path(_SELF_SPEC.origin).resolve() != _SELF_PATH):
        raise ConsumptionError("identity", "tool module identity changed: spec")
    if (sys.modules.get(_PREVIOUS_NAME) is not previous
            or previous.__loader__ is not _PREVIOUS_LOADER
            or previous.__spec__ is not _PREVIOUS_SPEC
            or _PREVIOUS_SPEC.loader is not _PREVIOUS_LOADER
            or Path(_PREVIOUS_SPEC.origin).resolve() != _PREVIOUS_PATH
            or Path(previous.__file__).resolve() != _PREVIOUS_PATH):
        raise ConsumptionError(
            "identity", "bootstrap reindex tool identity changed")
    if (sys.modules.get(previous.previous.__name__) is not previous.previous
            or previous.previous.__loader__ is not previous._PREVIOUS_LOADER
            or previous.previous.__spec__ is not previous._PREVIOUS_SPEC
            or previous._PREVIOUS_SPEC.loader is not previous._PREVIOUS_LOADER
            or Path(previous._PREVIOUS_SPEC.origin).resolve()
            != previous._PREVIOUS_PATH
            or Path(previous.previous.__file__).resolve()
            != previous._PREVIOUS_PATH):
        raise ConsumptionError(
            "identity", "bootstrap ratio1 attention tool identity changed")
    if (sys.modules.get(previous.previous._BASE_NAME) is not base
            or base.__loader__ is not previous.previous._BASE_LOADER
            or base.__spec__ is not previous.previous._BASE_SPEC
            or previous.previous._BASE_SPEC.loader
            is not previous.previous._BASE_LOADER
            or Path(previous.previous._BASE_SPEC.origin).resolve()
            != previous.previous._BASE_PATH
            or Path(base.__file__).resolve()
            != previous.previous._BASE_PATH):
        raise ConsumptionError(
            "identity", "bootstrap checkpoint loader identity changed")
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
        if spec is not None and (
                spec.loader is not loader
                or module.__file__ is None or spec.origin is None
                or Path(spec.origin).resolve()
                != Path(module.__file__).resolve()):
            raise ConsumptionError(
                "identity", f"loaded module descriptor changed: {name}")
    try:
        current = base._module_identities()
    except (RuntimeError, TypeError, ValueError, AttributeError) as error:
        raise ConsumptionError("identity", str(error)) from None
    previous_initial = previous._INITIAL_MODULE_IDENTITIES
    missing = sorted(set(previous_initial) - set(current))
    if missing:
        raise ConsumptionError(
            "identity", f"previous source closure is missing: {missing}")
    projected = {name: current[name] for name in previous_initial}
    if projected != previous_initial:
        raise ConsumptionError(
            "identity", "previous source closure descriptors changed")
    if current != _INITIAL_MODULE_IDENTITIES:
        raise ConsumptionError("identity", "loaded source closure changed")
    for name in _FRESH_REFERENCE:
        if name not in current:
            raise ConsumptionError(
                "identity", f"new reference module is not source-only: {name}")
    current[previous.previous._BASE_NAME] = {
        "origin": str(previous.previous._BASE_PATH),
        "source_sha256": previous.previous._BASE_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_compressor.py", "loader": "source-only"}
    current[previous.__name__] = {
        "origin": str(previous._SELF_PATH),
        "source_sha256": previous._SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_reindex_attention.py", "loader": "source-only"}
    current[previous.previous.__name__] = {
        "origin": str(previous.previous._SELF_PATH),
        "source_sha256": previous.previous._SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_attention.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_reuse_attention.py", "loader": "source-only"}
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
    return previous._code_fingerprint(code)


def _callable_identity():
    report = dict(previous._callable_identity())
    current = _callable_state(_EXTRA_CALLABLE_TARGETS)
    if set(current) != set(_EXTRA_CALLABLE_INITIAL):
        raise ConsumptionError("identity", "new called function set changed")
    for label, value in current.items():
        initial = _EXTRA_CALLABLE_INITIAL[label]
        if (value[0] is not initial[0] or value[1] is not initial[1]
                or value[2] != initial[2] or value[3] != initial[3]):
            raise ConsumptionError(
                "identity", f"called function identity changed: {label}")
    current_types = _object_state(_TYPE_TARGETS)
    if set(current_types) != set(_TYPE_INITIAL):
        raise ConsumptionError("identity", "new called type set changed")
    for label, value in current_types.items():
        if value is not _TYPE_INITIAL[label]:
            raise ConsumptionError(
                "identity", f"called type identity changed: {label}")
    for label, module, name in _EXTRA_CALLABLE_TARGETS:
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
    top_functions = {}
    top_classes = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_functions[node.name] = top.get(node.name)
        elif isinstance(node, ast.ClassDef):
            top_classes[node.name] = top.get(node.name)
    if (len(top_functions) + len(top_classes) != len(top)
            or any(code is None for code in
                   (*top_functions.values(), *top_classes.values()))):
        raise RuntimeError("module-level definition set differs from its source")
    for name, expected in top_functions.items():
        function = globals().get(name)
        if (not isinstance(function, types.FunctionType)
                or function.__code__ != expected
                or function.__globals__ is not globals()):
            raise RuntimeError(
                f"executing function does not match its source: {name}")
    for name, value in globals().items():
        if isinstance(value, types.FunctionType) and name not in top_functions:
            raise RuntimeError(
                f"unexpected module-level executable global: {name}")
    for name, class_code in top_classes.items():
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
            "functions": len(top_functions), "classes": len(top_classes),
            "module_code_matches_source": True,
            "code_matches_source": True}


def _identity(checkpoint, descriptors, executables, reference,
              executor_sources=None):
    for label, check in (
            ("ratio1_attention", previous.previous._self_source_check),
            ("reindex_attention", previous._self_source_check),
            ("ratio1_reuse_attention", _self_source_check)):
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


def _preload_identity(path):
    """Pin the resolved ASan preload path, size and bytes."""
    resolved = Path(path).resolve()
    try:
        size = resolved.stat().st_size
        sha256 = base._file_sha256(resolved)
    except OSError as error:
        raise ConsumptionError(
            "io", f"cannot identify asan preload: {error}") from None
    return {"path": str(resolved), "size": size, "sha256": sha256}


def _capture(record, name, raw):
    raw = raw or b""
    record[name] = raw.decode("utf-8", errors="backslashreplace")
    record[name + "_hex"] = raw.hex()


def _execute_cli(executable, arguments, context, *, environment=None,
                 identity=None):
    """Run one child and retain exact env, argv, window, timing and raw bytes."""
    record = {"context": context, "argv": [str(executable), *arguments],
              "returncode": None, "stdout": "", "stderr": "",
              "stdout_hex": "", "stderr_hex": "", "completed": False,
              "started": None, "ended": None, "seconds": None}
    if identity is not None:
        record["request"] = dict(identity)
    env = dict(os.environ)
    if environment is not None:
        env.update({str(key): str(value) for key, value in environment.items()})
    record["environment"] = dict(env)
    started = time.monotonic()
    record["started"] = started
    try:
        proc = subprocess.run(
            [str(executable), *arguments], capture_output=True,
            timeout=EXECUTOR_TIMEOUT, env=env)
    except subprocess.TimeoutExpired as error:
        ended = time.monotonic()
        record.update(ended=ended, seconds=round(ended - started, 6))
        _capture(record, "stdout", error.stdout)
        _capture(record, "stderr", error.stderr)
        record.update(status="timeout", failure="timeout")
        raise EvidenceError(
            "executor", f"{context}: timed out", {"process": record}) from None
    except OSError as error:
        ended = time.monotonic()
        record.update(ended=ended, seconds=round(ended - started, 6))
        record.update(status="launch", stderr=str(error), failure="launch")
        raise EvidenceError(
            "executor", f"{context}: {error}", {"process": record}) from None
    ended = time.monotonic()
    _capture(record, "stdout", proc.stdout)
    _capture(record, "stderr", proc.stderr)
    record.update(status="exited", returncode=proc.returncode, completed=True,
                  ended=ended, seconds=round(ended - started, 6))
    if proc.returncode != 0:
        record["failure"] = "exit"
        raise EvidenceError(
            "executor", f"{context}: exited {proc.returncode}",
            {"process": record}) from None
    try:
        proc.stdout.decode("utf-8")
    except UnicodeDecodeError:
        record["failure"] = "encoding"
        raise EvidenceError(
            "protocol", f"{context}: stdout is not UTF-8",
            {"process": record}) from None
    if proc.stderr:
        record["failure"] = "stderr"
        raise EvidenceError(
            "executor", f"{context}: executor wrote to stderr",
            {"process": record}) from None
    return record


def _exclusive_write(directory, name, data):
    """Write one raw evidence file with owner-only permissions."""
    path = Path(directory) / name
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        output.write(data)
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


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
               "failure", "request", "environment", "started", "ended",
               "seconds")}
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode(
        "utf-8")
    files.append(_exclusive_write(directory, f"{stem}.process.json", payload))
    return files


def _write_report(target, report):
    """Write the report exclusively with owner-only permissions."""
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(
        "utf-8")
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        output.write(data)


def _conversion_report(role, binding, executable, converted, descriptor):
    weight_name, scale_name, _, _ = _ROLE_TENSORS[role]
    weight = binding.tensors[weight_name]
    scale = binding.tensors[scale_name]
    return {
        "role": role,
        "executor": str(executable),
        "descriptor": descriptor,
        "raw": {
            "weight": {
                "name": weight_name, "path": weight.path,
                "offset": weight.offset, "length": weight.length,
                "payload_sha256": weight.payload_sha256},
            "scale": {
                "name": scale_name, "path": scale.path,
                "offset": scale.offset, "length": scale.length,
                "payload_sha256": scale.payload_sha256},
        },
        "converted": {
            "path": converted.path, "bytes": converted.size,
            "sha256": converted.sha256,
            "widened_sha256": converted.widened_sha256},
        "verification": converted.verification,
        "all_finite": True,
        "process": converted.process,
    }


def run(checkpoint, reference, executables, steps=DEFAULT_STEPS, *,
        stage="worktree", shape=MODEL_SHAPE, test_shape=False,
        artifacts=None, asan_exes=(), asan_preload=None, executor_env=None,
        executor_sources=None, progress=None, input_tokens=None):
    """Run the fixed layer.20 -> layer.24 -> layer.25 shared handoff."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT

    def note(phase, detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "stage": stage, "test_shape": bool(test_shape),
              "formal_clean": False, "steps": steps,
              "layers": {"source": SOURCE_LAYER,
                         "consumer": CONSUMER_LAYER,
                         "reuse": REUSE_LAYER},
              "layer": SOURCE_LAYER, "consumer_layer": CONSUMER_LAYER,
              "reuse_layer": REUSE_LAYER,
              "evidence_class": "none", "processes": [], "executors": [],
              "environment_contract": "ENV-A",
              "environment": {"platform": platform.platform(),
                              "machine": platform.machine(),
                              "python": platform.python_version(),
                              "byteorder": sys.byteorder},
              "conversion": {},
              "counts": {"bound_tensors": len(ALL_TENSOR_ORDER),
                         "run_rows": len(RUN_ROWS),
                         "converted_payloads": 0}}
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    workdir = None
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
        previous._check_parent_environment()
        reference = inv.DEFAULT_REFERENCE if reference is None else reference
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        if isinstance(asan_exes, (str, os.PathLike)):
            asan_exes = [asan_exes]
        executables, is_asan = previous._executor_list(executables, asan_exes)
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
            preload_identity = _preload_identity(preload)
            report["asan_preload"] = {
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
                    "argument",
                    f"executor environment is not selected: {path_key}")
            if not is_asan[path_key] and any(
                    name in environment
                    for name in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS")):
                raise ConsumptionError(
                    "argument", "sanitizer environment requires an explicitly "
                    "marked --asan-exe")
            env_by_path[path_key] = environment

        def child_environment(path):
            environment = dict(env_by_path.get(str(path), {}))
            if is_asan[str(path)] and preload is not None:
                environment["LD_PRELOAD"] = str(preload)
            return environment or None

        def check_preload():
            if preload_identity is not None and (
                    _preload_identity(preload) != preload_identity):
                raise ConsumptionError(
                    "identity",
                    f"asan preload identity changed at {current_stage}")

        if artifacts is not None:
            artifact_directory = previous._artifact_target(artifacts, checkpoint)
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
                "raw": "descriptor/stdout/stderr/process records"}
        tokens = normalize_tokens(input_tokens, steps, shape)
        note("arguments", {"shape": list(shape), "steps": steps,
                           "executors": len(executables),
                           "tensors": len(ALL_TENSOR_ORDER)})

        current_stage = "identity_initial"
        check_preload()
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError(
                "identity", "binding tensor differs from the selected snapshot")
        if type(binding) is not Binding:
            raise ConsumptionError("identity", "binding type changed")
        if (set(binding.tensors) != set(ALL_TENSOR_ORDER)
                or len(binding.tensors) != len(ALL_TENSOR_ORDER)):
            raise ConsumptionError(
                "identity",
                "binding tensor set differs from the selected snapshot")
        for name in ALL_TENSOR_ORDER:
            if type(binding.tensors[name]) is not TensorBinding:
                raise ConsumptionError(
                    "identity", f"binding material type changed: {name}")
        digests = _payload_digests(binding)
        _verify_binding_codes(binding, descriptors, digests)
        report.update(
            checkpoint=str(binding.root), revision=binding.revision,
            shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                   "head_dim": shape[3], "groups": shape[4],
                   "o_rank": shape[5], "index_heads": shape[6],
                   "index_head_dim": shape[7]})
        report["binding"] = _binding_report(binding)
        report["binding_layers"] = {
            "source": list(SOURCE_TENSOR_ORDER),
            "consumer": list(CONSUMER_TENSOR_ORDER),
            "reuse": list(REUSE_TENSOR_ORDER)}
        report["input_recipe"] = {
            "source": "accepted ckpt_compressor.input_tokens deterministic "
                      "BF16 recipe for layer.20",
            "consumer": "P0056 _consumer_tokens deterministic finite BF16 "
                        "recipe for layer.24",
            "reuse": "P0060 _reuse_tokens deterministic finite BF16 recipe "
                     "for layer.25",
            "semantics": "three artificial independent finite BF16 sequences; "
                         "each step feeds its own layer input and is not a "
                         "continuous hidden-state forward",
            "sharing": "one reference composition per step is shared by "
                       "ordinary/trace and every executor",
        }
        report["inputs"] = _inputs_report(tokens, shape)
        note("binding", {"tensors": len(ALL_TENSOR_ORDER)})

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference,
                          executor_sources)
        if start != initial:
            raise ConsumptionError(
                "identity", "source, executor, config, index, or binding "
                            "metadata changed during checkpoint inspection")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        workdir = Path(tempfile.mkdtemp(prefix="p0060-ratio1-reuse-attention-"))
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
            "note": "descriptors, input sequence and converted payloads are "
                    "removed after the run; path/bytes/sha256 records stay "
                    "authoritative",
        }

        current_stage = "binding_verify"
        _verify_binding_codes(binding, descriptors, digests)
        check_preload()
        previous._boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_inputs(
            workdir / "inputs.bin", tokens[0], tokens[1], tokens[2], shape)
        report["sequence"] = sequence
        previous.previous._artifact_guard(sequence, "inputs")
        if artifact_directory is not None:
            artifact_files.append(_exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", {"bytes": sequence["bytes"]})

        current_stage = "conversion_before"
        check_preload()
        previous._boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        previous._verify_artifacts(sequence)
        _verify_binding_codes(binding, descriptors, digests)
        conversions = {}
        for role in ROLES:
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
                    report["processes"].append(failed)
                    try:
                        artifact_files.extend(_save_process(
                            artifact_directory, f"convert-{role}", text,
                            failed))
                    except OSError:
                        pass
                raise
            report["processes"].append(converted.process)
            artifact_files.extend(_save_process(
                artifact_directory, f"convert-{role}", text,
                converted.process))
            conversions[role] = converted
            report["conversion"][role] = _conversion_report(
                role, binding, executables[0], converted, descriptor)
            report["counts"]["converted_payloads"] = len(conversions)
            note("conversion_done", {
                "role": role, "bytes": converted.size,
                "executor": str(executables[0])})

        current_stage = "conversion_after"
        check_preload()
        previous._boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        previous._verify_artifacts(sequence, conversions)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)

        current_stage = "oracle_before"
        check_preload()
        previous._boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        previous._verify_artifacts(sequence, conversions)
        _verify_material(binding, descriptors, digests, conversions, shape)
        current_stage = "oracle"
        expected = oracle_steps(
            tokens[0], tokens[1], tokens[2], binding, steps, conversions,
            shape, note)
        public_entry = tuple(shape) == tuple(MODEL_SHAPE)
        report["oracle"] = {
            "source": (
                "ref/ratio1_kv.py::ratio1_kv (ordinary upstream) + "
                "ref/ratio1_attention.py::trace_ratio1_attention (source) + "
                "ref/reindex_attention.py::trace_reindex_attention (consumer) + "
                "ref/ratio1_reuse_attention.py::trace_ratio1_reuse_attention "
                "(reuse)"
                if public_entry else
                "private same-core entries: "
                "ref/ratio1_kv.py::_ratio1_kv, "
                "ref/ratio1_attention.py::_ratio1_attention, "
                "ref/reindex_attention.py::_reindex_attention, "
                "ref/ratio1_reuse_attention.py::_evaluate(observe=True)"),
            "entry": "public_trace" if public_entry else "private_observe",
            "steps": steps, "upstream_calls": steps,
            "source_attention_trace_calls": steps,
            "consumer_attention_trace_calls": steps,
            "reuse_attention_trace_calls": steps,
            "reuse": "one fresh upstream ordinary call, one fresh source "
                     "trace, one fresh consumer trace and one fresh reuse "
                     "trace per position, shared by ordinary/trace and every "
                     "executor",
            "transfer": {
                "pool": "the same formal source CandidatePool is passed "
                        "unchanged to reindex_attention; it is not re-selected",
                "selection": "make_ratio1_reuse_selection borrows the formal "
                             "Reindex selection; position/visible/selected are "
                             "not recomputed",
                "history": "the same source-main prefix is passed to Reindex "
                           "and Reuse; each layer maintains its own local SWA "
                           "from its own current_kv",
                "local": "source, consumer and reuse local histories are "
                         "independent and only each layer's own current_kv "
                         "advances its window",
            },
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        check_preload()
        previous._boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        previous._verify_artifacts(sequence, conversions)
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
            run_descriptors[trace] = write_descriptor(target, text)
            run_texts[trace] = text
            if artifact_directory is not None:
                artifact_files.append(_exclusive_write(
                    artifact_directory, f"run-trace{trace}.descriptor",
                    text.encode("utf-8")))
        previous._verify_artifacts(sequence, conversions, run_descriptors)
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": base._file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            report["executors"].append(record)
            child_env = child_environment(executable)
            for trace in (0, 1):
                current_stage = f"executor_before:{executable}:trace={trace}"
                check_preload()
                previous._boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                previous._verify_artifacts(
                    sequence, conversions, run_descriptors)
                _verify_binding_codes(binding, descriptors, digests)
                for converted in conversions.values():
                    _verify_converted_codes(converted, shape)
                current_stage = f"execute:{executable}:trace={trace}"
                arguments = [
                    "run", "--descriptor", run_descriptors[trace]["path"],
                    "--inputs", sequence["path"],
                    "--converted-wo-a", conversions["source"].path,
                    "--converted-consumer-wo-a", conversions["consumer"].path,
                    "--converted-reuse-wo-a", conversions["reuse"].path,
                    "--trace", str(trace)]
                identity = {
                    "descriptor": run_descriptors[trace],
                    "inputs": sequence,
                    "converted_wo_a": _conversion_artifact(
                        conversions["source"]),
                    "converted_consumer_wo_a": _conversion_artifact(
                        conversions["consumer"]),
                    "converted_reuse_wo_a": _conversion_artifact(
                        conversions["reuse"]),
                }
                try:
                    process = _execute_cli(
                        executable, arguments, current_stage,
                        environment=child_env, identity=identity)
                except EvidenceError as error:
                    failed = (error.report.get("process")
                              if error.report else None)
                    if failed is not None:
                        report["processes"].append(failed)
                        try:
                            artifact_files.extend(_save_process(
                                artifact_directory,
                                f"exec{number}-trace{trace}",
                                run_texts[trace], failed))
                        except OSError:
                            pass
                    raise
                report["processes"].append(process)
                artifact_files.extend(_save_process(
                    artifact_directory, f"exec{number}-trace{trace}",
                    run_texts[trace], process))
                mode = {"trace": trace, "asan": asan, "process": process,
                        "pass": False}
                record["modes"].append(mode)
                current_stage = f"executor_after:{executable}:trace={trace}"
                check_preload()
                previous._boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                previous._verify_artifacts(
                    sequence, conversions, run_descriptors)
                _verify_binding_codes(binding, descriptors, digests)
                for converted in conversions.values():
                    _verify_converted_codes(converted, shape)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = read_response(
                    process["stdout"], binding, steps, trace, test_shape, shape)
                comparisons, fields = compare_run(
                    parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
                note("executor", {"path": str(executable), "trace": trace,
                                  "comparisons": comparisons})
            record["pass"] = True

        if preload_identity is not None:
            current_stage = "asan_preload_after"
            if _preload_identity(preload) != preload_identity:
                raise ConsumptionError(
                    "identity", "asan preload identity changed during the run")
            report["asan_preload"]["stable"] = True

        current_stage = "identity_end"
        previous._verify_artifacts(sequence, conversions, run_descriptors)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)
        end = _identity(root, descriptors, executables, reference,
                        executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError(
                "identity", "source, executor, or checkpoint identity drifted")
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
        workdir = None
        evidence_class = base._evidence_class(stage, test_shape)
        formal_clean = bool(
            stage == "formal" and not test_shape
            and tuple(shape) == tuple(MODEL_SHAPE)
            and not end["git"]["dirty"]
            and report["evidence_window"]["stable"])
        if formal_clean:
            evidence_class = "formal_clean"
        if artifact_directory is not None:
            report["artifacts"].update(
                files=artifact_files,
                raw="descriptor/stdout/stderr/process records")
        report.update(
            {"pass": True, **end["git"], "payload_digests": digests,
             "comparisons": {"total": total}, "formal_clean": formal_clean,
             "evidence_class": evidence_class})
        note("done", {"comparisons": total,
                      "evidence_class": evidence_class})
        _callable_identity()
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
    print(f"P0060 phase={phase}" + (f" {fields}" if fields else ""),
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
        target = base._validate_report_target(
            args.checkpoint, args.report_path)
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
    print(f"P0060 layers.{SOURCE_LAYER}->{CONSUMER_LAYER}->{REUSE_LAYER}: "
          f"{len(ALL_TENSOR_ORDER)} bound tensors / "
          f"{len(RUN_ROWS)} run rows / "
          f"{report['counts']['converted_payloads']} converted payload(s); "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


_TYPE_TARGETS = (
    ("p0060.Binding", None, "Binding"),
    ("p0060.TensorDescriptor", None, "TensorDescriptor"),
    ("p0060.TensorBinding", None, "TensorBinding"),
    ("previous.ConvertedWoA", previous.previous, "ConvertedWoA"),
    ("ref.ratio1_reuse_attention.Ratio1ReuseSelection", ref_reuse,
     "Ratio1ReuseSelection"),
    ("ref.ratio1_reuse_attention.Ratio1ReuseAttentionHistory", ref_reuse,
     "Ratio1ReuseAttentionHistory"),
    ("ref.ratio1_reuse_attention.Ratio1ReuseAttentionParams", ref_reuse,
     "Ratio1ReuseAttentionParams"),
    ("ref.ratio1_reuse_attention.Ratio1ReuseAttentionOutput", ref_reuse,
     "Ratio1ReuseAttentionOutput"),
    ("ref.ratio1_reuse_attention.Ratio1ReuseAttentionTrace", ref_reuse,
     "Ratio1ReuseAttentionTrace"),
    ("ref.ratio1_reuse_attention._SelectedRows", ref_reuse, "_SelectedRows"),
    ("ref.ratio1_reuse_attention._Prepared", ref_reuse, "_Prepared"),
    ("ref.ratio1_reuse_attention.attention", ref_reuse, "attention"),
    ("ref.ratio1_reuse_attention.sparse", ref_reuse, "sparse"),
    ("ref.ratio1_reuse_attention._shared_core", ref_reuse, "_shared_core"),
    ("ref.reindex_attention.ReindexAttentionOutput", ref_reindex,
     "ReindexAttentionOutput"),
    ("ref.reindex_attention.ReindexAttentionSelection", ref_reindex,
     "ReindexAttentionSelection"),
    ("ref.ratio1_attention.Ratio1AttentionOutput", ref_ratio1_attention,
     "Ratio1AttentionOutput"),
    ("ref.fp8_linear.FP8Matrix", ref_fp8_linear, "FP8Matrix"),
    ("ref.bf16_grouped_linear.Bf16GroupedMatrix", ref_bf16_grouped,
     "Bf16GroupedMatrix"),
)

_EXTRA_CALLABLE_TARGETS = (
    ("p0060.run", None, "run"),
    ("p0060.load_bindings", None, "load_bindings"),
    ("p0060.expected_layout", None, "expected_layout"),
    ("p0060.oracle_steps", None, "oracle_steps"),
    ("p0060.descriptor_text", None, "descriptor_text"),
    ("p0060.conversion_descriptor", None, "conversion_descriptor"),
    ("p0060.verify_conversion", None, "verify_conversion"),
    ("p0060.read_response", None, "read_response"),
    ("p0060.compare_run", None, "compare_run"),
    ("p0060._convert_role", None, "_convert_role"),
    ("p0060._conversion_source", None, "_conversion_source"),
    ("p0060._conversion_view", None, "_conversion_view"),
    ("p0060._reuse_trace", None, "_reuse_trace"),
    ("p0060._reuse_attention_params", None, "_reuse_attention_params"),
    ("p0060._kv_step", None, "_kv_step"),
    ("p0060._source_trace", None, "_source_trace"),
    ("p0060._consumer_trace", None, "_consumer_trace"),
    ("p0060._selected_fnv", None, "_selected_fnv"),
    ("p0060._quoted_includes", None, "_quoted_includes"),
    ("p0060._include_closure", None, "_include_closure"),
    ("p0060._source_records", None, "_source_records"),
    ("p0060._modules", None, "_modules"),
    ("p0060._callable_identity", None, "_callable_identity"),
    ("p0060._self_source_check", None, "_self_source_check"),
    ("p0060._identity", None, "_identity"),
    ("p0060._payload_codes", None, "_payload_codes"),
    ("p0060._verify_binding_codes", None, "_verify_binding_codes"),
    ("p0060._verify_converted_codes", None, "_verify_converted_codes"),
    ("p0060._verify_material", None, "_verify_material"),
    ("p0060._binding_report", None, "_binding_report"),
    ("p0060._payload_digests", None, "_payload_digests"),
    ("p0060._inputs_report", None, "_inputs_report"),
    ("previous._source_trace", previous, "_source_trace"),
    ("previous._consumer_trace", previous, "_consumer_trace"),
    ("previous._consumer_attention_params", previous,
     "_consumer_attention_params"),
    ("previous._selected_snapshot", previous, "_selected_snapshot"),
    ("previous._payload_codes", previous, "_payload_codes"),
    ("previous._validate_selection", previous, "_validate_selection"),
    ("previous._verify_converted_codes", previous, "_verify_converted_codes"),
    ("previous._pool_digest", previous, "_pool_digest"),
    ("previous._boundary", previous, "_boundary"),
    ("previous._executor_list", previous, "_executor_list"),
    ("previous._artifact_target", previous, "_artifact_target"),
    ("p0060._preload_identity", None, "_preload_identity"),
    ("p0060._capture", None, "_capture"),
    ("p0060._execute_cli", None, "_execute_cli"),
    ("p0060._exclusive_write", None, "_exclusive_write"),
    ("p0060._save_process", None, "_save_process"),
    ("previous._verify_artifacts", previous, "_verify_artifacts"),
    ("previous._check_parent_environment", previous,
     "_check_parent_environment"),
    ("previous._conversion_artifact", previous, "_conversion_artifact"),
    ("previous.previous._kv_step", previous.previous, "_kv_step"),
    ("previous.previous._attention_params", previous.previous,
     "_attention_params"),
    ("previous.previous._kv_params", previous.previous, "_kv_params"),
    ("previous.previous._counts", previous.previous, "_counts"),
    ("previous.previous._field_counts", previous.previous, "_field_counts"),
    ("previous.previous._history_digests", previous.previous,
     "_history_digests"),
    ("previous.previous._fnv1a64", previous.previous, "_fnv1a64"),
    ("previous.previous._bf16_bytes", previous.previous, "_bf16_bytes"),
    ("previous.previous._hex_values", previous.previous, "_hex_values"),
    ("previous.previous._compare_nan_class", previous.previous,
     "_compare_nan_class"),
    ("previous.previous._compare_int32", previous.previous, "_compare_int32"),
    ("previous.previous._decode_field", previous.previous, "_decode_field"),
    ("previous.previous._ordered_fields", previous.previous,
     "_ordered_fields"),
    ("previous.previous._decimal", previous.previous, "_decimal"),
    ("previous.previous._row_line", previous.previous, "_row_line"),
    ("previous.previous._path_hex", previous.previous, "_path_hex"),
    ("previous.previous._artifact_guard", previous.previous,
     "_artifact_guard"),
    ("previous.previous._parse_conversion", previous.previous,
     "_parse_conversion"),
    ("previous.previous._load_converted", previous.previous,
     "_load_converted"),
    ("previous.previous.verify_conversion", previous.previous,
     "verify_conversion"),
    ("base._read_interval", base, "_read_interval"),
    ("base._widen_bf16", base, "_widen_bf16"),
    ("base._codes_from_bytes", base, "_codes_from_bytes"),
    ("base._compare_values", base, "_compare_values"),
    ("base._bits_sha", base, "_bits_sha"),
    ("base._file_sha256", base, "_file_sha256"),
    ("base._git_identity", base, "_git_identity"),
    ("base._file_identity", base, "_file_identity"),
    ("base._checkpoint_metadata", base, "_checkpoint_metadata"),
    ("base._check_clean", base, "_check_clean"),
    ("base._failure_report", base, "_failure_report"),
    ("base._evidence_class", base, "_evidence_class"),
    ("base._module_identities", base, "_module_identities"),
    ("base._source_records", base, "_source_records"),
    ("base._validate_report_target", base, "_validate_report_target"),
    ("p0060._write_report", None, "_write_report"),
    ("ref.ratio1_reuse_attention.trace_ratio1_reuse_attention", ref_reuse,
     "trace_ratio1_reuse_attention"),
    ("ref.ratio1_reuse_attention._evaluate", ref_reuse, "_evaluate"),
    ("ref.ratio1_reuse_attention.make_ratio1_reuse_selection", ref_reuse,
     "make_ratio1_reuse_selection"),
    ("ref.ratio1_reuse_attention._prepare", ref_reuse, "_prepare"),
    ("ref.ratio1_reuse_attention._selection", ref_reuse, "_selection"),
    ("ref.ratio1_reuse_attention._project", ref_reuse, "_project"),
    ("ref.ratio1_reuse_attention._consume", ref_reuse, "_consume"),
    ("ref.ratio1_reuse_attention._row_snapshot", ref_reuse, "_row_snapshot"),
    ("ref.ratio1_reuse_attention._selected_snapshot", ref_reuse,
     "_selected_snapshot"),
    ("ref.ratio1_reuse_attention._matrix_metadata", ref_reuse,
     "_matrix_metadata"),
    ("ref.ratio1_reuse_attention._matrix_snapshot", ref_reuse,
     "_matrix_snapshot"),
    ("ref.ratio1_reuse_attention._grouped_matrix_metadata", ref_reuse,
     "_grouped_matrix_metadata"),
    ("ref.ratio1_reuse_attention._validated_snapshot", ref_reuse,
     "_validated_snapshot"),
    ("ref.ratio1_reuse_attention._encoded", ref_reuse, "_encoded"),
    ("ref.ratio1_reuse_attention._require_finite_bf16", ref_reuse,
     "_require_finite_bf16"),
    ("ref.ratio1_reuse_attention._sequence_metadata", ref_reuse,
     "_sequence_metadata"),
    ("ref.ratio1_reuse_attention._snapshot", ref_reuse, "_snapshot"),
    ("ref.ratio1_reuse_attention._shape", ref_reuse, "_shape"),
    ("ref.reindex_indexer._pool_slots", ref_reindex_indexer, "_pool_slots"),
)

_TYPE_INITIAL = _object_state(_TYPE_TARGETS)
_EXTRA_CALLABLE_INITIAL = _callable_state(_EXTRA_CALLABLE_TARGETS)
_SELF_CODE = _self_source_check()


if __name__ == "__main__":
    sys.exit(main())
