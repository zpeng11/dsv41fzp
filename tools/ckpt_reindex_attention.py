#!/usr/bin/env python3
"""P0059 layer.20 -> layer.24 Reindex attention checkpoint binding and parity.

Thirty-six tensors are bound from one checkpoint snapshot: the twenty accepted
layer.20 tensors and the sixteen layer.24 main/retrieval tensors.  Each layer
``wo_a`` is converted once by the first selected executor and independently
dequantized over its complete payload.  Per position the formal layer.20
``ratio1_kv`` row is appended to the shared two-way history, the formal layer.20
attention produces the candidate pool, and the unchanged pool plus that history
prefix feed the layer.24 Reindex attention on its own input, parameters and SWA
history.  Only each layer's own successful ``current_kv`` advances its local
window.  The public full-shape trace entries share the same numerical cores;
the two prior small shapes use their private same-core entries.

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
import sys
import tempfile
import time
import types

_MODULE_FRAME_CODE = sys._getframe().f_code

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_PREVIOUS_NAME = "tools.ckpt_ratio1_attention"
_PREVIOUS_PATH = ROOT / "tools/ckpt_ratio1_attention.py"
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

_FRESH_REFERENCE = ("ref.reindex_attention", "ref.reindex_indexer")
_PRELOADED_REFERENCE = [name for name in _FRESH_REFERENCE if name in sys.modules]
if _PRELOADED_REFERENCE:
    raise RuntimeError(
        "required reference modules were loaded before this tool: "
        + ", ".join(_PRELOADED_REFERENCE))

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    import ref.reindex_attention as ref_reindex  # noqa: E402
    import ref.reindex_indexer as ref_reindex_indexer  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

_MISSING_REFERENCE = [name for name in _FRESH_REFERENCE if name not in sys.modules]
if _MISSING_REFERENCE:
    raise RuntimeError(
        f"required reference modules were not imported: {_MISSING_REFERENCE}")

ref_bf16_grouped = previous.ref_bf16_grouped
ref_candidate = previous.ref_candidate_indexer
ref_fp8_linear = previous.ref_fp8_linear
ref_full_indexer = previous.ref_full_indexer
ref_ratio1_attention = previous.ref_ratio1_attention

PLAN = "P0059"
PROTOCOL = "reindex-attention-ckpt-v1"
MAGIC = b"P59INP01"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
LAYER = SOURCE_LAYER
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
DEFAULT_STEPS = previous.DEFAULT_STEPS
MIN_STEPS, MAX_STEPS = previous.MIN_STEPS, previous.MAX_STEPS
WINDOW = previous.WINDOW
TOPK = previous.TOPK
CANDIDATE_BLOCK = previous.CANDIDATE_BLOCK
CANDIDATE_TOPK_BLOCKS = previous.CANDIDATE_TOPK_BLOCKS
FNV_OFFSET = previous.FNV_OFFSET
FNV_PRIME = previous.FNV_PRIME
_PROCESS_PID = os.getpid()
_RUN_COUNT = 0
_FORMAL_CONSUMED = False

SOURCE_TENSOR_ORDER = previous.TENSOR_ORDER
if len(SOURCE_TENSOR_ORDER) != 20:
    raise RuntimeError("accepted layer.20 tensor order changed")

CONSUMER_TENSOR_ORDER = tuple(
    "layers.24.attn" + name[len("layers.20.attn"):]
    for name in SOURCE_TENSOR_ORDER[:16])
CONSUMER_TO_SOURCE = dict(zip(CONSUMER_TENSOR_ORDER, SOURCE_TENSOR_ORDER[:16]))
SOURCE_TO_CONSUMER = dict(zip(SOURCE_TENSOR_ORDER[:16], CONSUMER_TENSOR_ORDER))
ALL_TENSOR_ORDER = (*SOURCE_TENSOR_ORDER, *CONSUMER_TENSOR_ORDER)
TENSOR_ORDER = ALL_TENSOR_ORDER
RUN_ROWS = ALL_TENSOR_ORDER
SOURCE_SET = frozenset(SOURCE_TENSOR_ORDER)
CONSUMER_SET = frozenset(CONSUMER_TENSOR_ORDER)

CONSUMER_SHORT = {
    name: "c_" + previous.SHORT[CONSUMER_TO_SOURCE[name]]
    for name in CONSUMER_TENSOR_ORDER
}
SHORT = {**previous.SHORT, **CONSUMER_SHORT}
STORAGE = dict(previous.STORAGE)
DTYPE_TOKEN = dict(previous.DTYPE_TOKEN)
RUNTIME = dict(previous.RUNTIME)
for _name in CONSUMER_TENSOR_ORDER:
    _source = CONSUMER_TO_SOURCE[_name]
    STORAGE[_name] = previous.STORAGE[_source]
    RUNTIME[_name] = previous.RUNTIME[_source]
del _name, _source

C_WQA = SOURCE_TO_CONSUMER[previous.WQA]
C_WQA_SCALE = SOURCE_TO_CONSUMER[previous.WQA_SCALE]
C_WQB = SOURCE_TO_CONSUMER[previous.WQB]
C_WQB_SCALE = SOURCE_TO_CONSUMER[previous.WQB_SCALE]
C_WKV = SOURCE_TO_CONSUMER[previous.WKV]
C_WKV_SCALE = SOURCE_TO_CONSUMER[previous.WKV_SCALE]
C_WOA = SOURCE_TO_CONSUMER[previous.WOA]
C_WOA_SCALE = SOURCE_TO_CONSUMER[previous.WOA_SCALE]
C_WOB = SOURCE_TO_CONSUMER[previous.WOB]
C_WOB_SCALE = SOURCE_TO_CONSUMER[previous.WOB_SCALE]
C_QNORM = SOURCE_TO_CONSUMER[previous.QNORM]
C_KVNORM = SOURCE_TO_CONSUMER[previous.KVNORM]
C_SINK = SOURCE_TO_CONSUMER[previous.SINK]
C_IWQB = SOURCE_TO_CONSUMER[previous.IWQB]
C_IWQB_SCALE = SOURCE_TO_CONSUMER[previous.IWQB_SCALE]
C_IWPROJ = SOURCE_TO_CONSUMER[previous.IWPROJ]

ROLE_NAMES = ("source", "consumer")
_ROLE_OPERATION = {
    "source": "convert-source-woa", "consumer": "convert-consumer-woa"}
_ROLE_TENSORS = {
    "source": (previous.WOA, previous.WOA_SCALE,
               previous.SHORT[previous.WOA], previous.SHORT[previous.WOA_SCALE]),
    "consumer": (C_WOA, C_WOA_SCALE,
                 "c_" + previous.SHORT[previous.WOA],
                 "c_" + previous.SHORT[previous.WOA_SCALE]),
}
CONVERTED_NAMES = {
    "source": "wo_a.source.bf16", "consumer": "wo_a.consumer.bf16"}

HEADER_FIELDS = ("op", "source", "consumer", "d", "r", "a", "l", "g", "o",
                 "h", "i", "steps", "trace")
SOURCE_META = previous.STEP_META
SOURCE_DIGESTS = previous.STEP_DIGESTS
SOURCE_VALUES = previous.STEP_VALUES
SOURCE_TRACE_FIELDS = previous.TRACE_FIELDS
SOURCE_STEP_ORDER = previous.STEP_ORDER
SOURCE_WIDTH = previous.WIDTH
CONSUMER_STEP_ORDER = (
    "c_history_main_fnv", "c_history_index_fnv", "c_history_swa_fnv",
    "c_pool_position", "c_pool_visible", "c_pool_fnv",
    "c_hidden_bf16", "c_current_kv_bf16",
    "c_selection_position", "c_selection_visible", "c_selected",
)
CONSUMER_HASH_FIELDS = (
    "c_history_main_fnv", "c_history_index_fnv", "c_history_swa_fnv",
    "c_pool_fnv",
)
CONSUMER_META_FIELDS = (
    "c_pool_position", "c_pool_visible",
    "c_selection_position", "c_selection_visible",
)
CONSUMER_VALUE_FIELDS = (
    "c_hidden_bf16", "c_current_kv_bf16", "c_selected")
CONSUMER_TRACE_FIELDS = (
    "c_qr_bf16", "c_rotated_q_bf16", "c_candidates_bf16", "c_indices",
    "c_attention_bf16", "c_inverse_bf16",
)
CONSUMER_WIDTH = {
    "c_hidden_bf16": 2, "c_current_kv_bf16": 2, "c_selected": 4,
    "c_qr_bf16": 2, "c_rotated_q_bf16": 2, "c_candidates_bf16": 2,
    "c_indices": 4, "c_attention_bf16": 2, "c_inverse_bf16": 2,
}
WIDTH = {**SOURCE_WIDTH, **CONSUMER_WIDTH}
_DECIMAL = re.compile(r"^[0-9]+$")
_HEX = re.compile(r"^[0-9a-f]*$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")

_DEFAULT_REQUIRED_SOURCE = ROOT / "tests/attn/reindex_attention_ckpt_exec.cpp"
_DEFAULT_OPTIONAL_SOURCES = (
    ROOT / "tests/attn/reindex_attention_production_fixture.h",
    ROOT / "tests/attn/ratio1_attention_production_fixture.h",
    ROOT / "tests/attn/ratio1_kv_production_fixture.h",
    *sorted(ROOT.glob("tests/attn/reindex_attention_ckpt_*.h")),
    *sorted(ROOT.glob("tests/attn/reindex_attention_ckpt_*.cpp")),
)
_DEFAULT_SOURCES = tuple(dict.fromkeys(
    (_DEFAULT_REQUIRED_SOURCE, *_DEFAULT_OPTIONAL_SOURCES)))
_EXTRA_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _DEFAULT_SOURCES
}

_INITIAL_MODULE_IDENTITIES = base._module_identities()
_MODULE_OBJECTS = {
    name: (sys.modules[name], sys.modules[name].__loader__,
           sys.modules[name].__spec__)
    for name in _INITIAL_MODULE_IDENTITIES if name in sys.modules
}
_MODULE_OBJECTS[previous._BASE_NAME] = (
    base, previous._BASE_LOADER, previous._BASE_SPEC)
_MODULE_OBJECTS[previous.__name__] = (
    previous, previous.__loader__, previous.__spec__)
_MODULE_OBJECTS[__name__] = (
    sys.modules[__name__], _SELF_LOADER, _SELF_SPEC)


def _shape(shape):
    return previous._shape(shape)


def expected_layout(shape=MODEL_SHAPE):
    """Return the thirty-six fixed tensor expectations in protocol order."""
    shape = _shape(shape)
    layout = dict(previous.expected_layout(shape))
    for consumer, source in zip(CONSUMER_TENSOR_ORDER, SOURCE_TENSOR_ORDER[:16]):
        layout[consumer] = layout[source]
    return layout


def _consumer_snapshot(root, shape, descriptors):
    """Bind the sixteen layer.24 tensors from the same index and shard headers."""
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
        for name in CONSUMER_TENSOR_ORDER:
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
                "P0059 fixed layer.24 binding", None)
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
    """Bind source and consumer descriptors from one checkpoint snapshot."""
    shape = _shape(shape)
    reference = inv.DEFAULT_REFERENCE if reference is None else reference
    root, revision, descriptors = previous._selected_snapshot(
        checkpoint, reference, shape)
    descriptors = _consumer_snapshot(root, shape, dict(descriptors))
    return root, revision, descriptors


def _payload_codes(descriptor, data, name):
    """Decode one interval exactly as its binding did, returning widened identity."""
    if descriptor.dtype == "BF16":
        codes = base._codes_from_bytes(data, name)
        if len(codes) != base._product(descriptor.shape):
            raise ConsumptionError(
                "row_layout", f"{name}: element count mismatch")
        _, widened_sha = base._widen_bf16(codes, name)
        return codes, widened_sha
    if descriptor.dtype == "F32":
        if len(data) % 4:
            raise ConsumptionError(
                "row_layout", f"{name}: F32 payload is not 4-byte aligned")
        codes = tuple(int.from_bytes(data[index:index + 4], "little")
                      for index in range(0, len(data), 4))
        if len(codes) != base._product(descriptor.shape):
            raise ConsumptionError(
                "row_layout", f"{name}: element count mismatch")
        if any((code & 0x7F800000) == 0x7F800000 for code in codes):
            raise ConsumptionError("payload", f"{name}: non-finite F32 payload")
        return codes, None
    codes = tuple(data)
    if len(codes) != base._product(descriptor.shape):
        raise ConsumptionError("row_layout", f"{name}: byte count mismatch")
    if descriptor.dtype == "F8_E4M3" and any(
            code in (0x7F, 0xFF) for code in codes):
        raise ConsumptionError(
            "payload", f"{name}: NaN weight code is not accepted")
    if descriptor.dtype == "F8_E8M0" and 0xFF in codes:
        raise ConsumptionError(
            "payload", f"{name}: NaN scale code is not accepted")
    return codes, None


def load_bindings(checkpoint, reference=inv.DEFAULT_REFERENCE,
                  shape=MODEL_SHAPE):
    """Read once and validate every encoded payload of all thirty-six tensors."""
    shape = _shape(shape)
    reference = inv.DEFAULT_REFERENCE if reference is None else reference
    root, revision, descriptors = _selected_snapshot(
        checkpoint, reference, shape)
    source_binding = previous.load_bindings(checkpoint, reference, shape)
    if source_binding.root != root or source_binding.revision != revision:
        raise ConsumptionError("identity", "source binding snapshot changed")
    tensors = dict(source_binding.tensors)
    for name in CONSUMER_TENSOR_ORDER:
        descriptor = descriptors[name]
        data, read = base._read_interval(descriptor)
        codes, widened_sha = _payload_codes(descriptor, data, name)
        tensors[name] = TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return Binding(root, revision, shape, tensors)


def _consumer_tokens(steps, shape=MODEL_SHAPE):
    """Independent finite BF16 consumer recipe varied by row and channel."""
    dim = _shape(shape)[0]
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ConsumptionError("argument", "steps must be a positive integer")
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 119 + ((index * 3 + position * 11) % 7)
            fraction = (71 * index + 19 * position + 7) % 128
            sign = int((index * 5 + position * 2) % 9 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


def default_tokens(steps, shape=MODEL_SHAPE):
    """Two deterministic independent input sequences."""
    return (previous.input_tokens(steps, shape),
            _consumer_tokens(steps, shape))


def normalize_tokens(value, steps, shape=MODEL_SHAPE):
    """Accept None, a {source, consumer} mapping, or a (source, consumer) pair."""
    dim = _shape(shape)[0]
    if value is None:
        return default_tokens(steps, shape)
    if isinstance(value, dict):
        if set(value) != {"source", "consumer"}:
            raise ConsumptionError(
                "argument", "input_tokens mapping needs source and consumer")
        pair = (value["source"], value["consumer"])
    else:
        try:
            pair = tuple(value)
        except TypeError:
            pair = ()
        if len(pair) != 2:
            raise ConsumptionError(
                "argument",
                "input_tokens must be None or a (source, consumer) pair")
    result = []
    for role, tokens in zip(ROLE_NAMES, pair):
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


def _validate_selection(values, rows, slots, name):
    expected = min(TOPK, rows)
    if len(values) != expected:
        raise ValueError(f"{name} count does not match min(topk, rows)")
    allowed = None if slots is None else set(slots)
    previous_value = -1
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} entry is not an integer")
        if not 0 <= value < rows:
            raise ValueError(f"{name} entry is outside the visible rows")
        if value <= previous_value:
            raise ValueError(f"{name} is not strictly ascending")
        if allowed is not None and value not in allowed:
            raise ValueError(f"{name} entry is outside the explicit pool")
        previous_value = value


def _consumer_field_counts(shape, position):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    size = previous._counts(shape, position)
    return {
        "c_hidden_bf16": dim, "c_current_kv_bf16": head_dim,
        "c_selected": size["selected"],
        "c_qr_bf16": rank, "c_rotated_q_bf16": heads * head_dim,
        "c_candidates_bf16": (size["n"] + size["selected"]) * head_dim,
        "c_indices": size["slots"],
        "c_attention_bf16": heads * head_dim,
        "c_inverse_bf16": heads * head_dim,
    }


def _consumer_meta(position, shape):
    size = previous._counts(shape, position)
    return {
        "c_pool_position": position, "c_pool_visible": size["rows"],
        "c_selection_position": position, "c_selection_visible": size["rows"],
    }


def _source_trace(token, position, history, params, shape):
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_ratio1_attention.trace_ratio1_attention(
            token, position, history, params)
    return ref_ratio1_attention._ratio1_attention(
        token, position, history, params, shape=shape, trace=True)


def _consumer_trace(token, position, history, pool, params, shape):
    if tuple(shape) == tuple(MODEL_SHAPE):
        return ref_reindex.trace_reindex_attention(
            token, position, history, pool, params)
    return ref_reindex._reindex_attention(
        token, position, history, pool, params, shape=shape, trace=True)


def _fp8_matrix(name, scale_name, n, k, binding):
    return ref_fp8_linear.FP8Matrix(
        n, k, tuple(binding.tensors[name].codes),
        tuple(binding.tensors[scale_name].codes))


def _consumer_attention_params(binding, converted, shape):
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        _shape(shape))
    q_rows = heads * head_dim
    o_rows = groups * o_rank
    return ref_reindex.ReindexAttentionParams(
        wq_a=_fp8_matrix(C_WQA, C_WQA_SCALE, rank, dim, binding),
        q_norm_weight_bf16=tuple(binding.tensors[C_QNORM].codes),
        wq_b=_fp8_matrix(C_WQB, C_WQB_SCALE, q_rows, rank, binding),
        wkv=_fp8_matrix(C_WKV, C_WKV_SCALE, head_dim, dim, binding),
        kv_norm_weight_bf16=tuple(binding.tensors[C_KVNORM].codes),
        indexer=ref_full_indexer.FullIndexerParams(
            _fp8_matrix(C_IWQB, C_IWQB_SCALE, index_heads * index_dim,
                        rank, binding),
            tuple(binding.tensors[C_IWPROJ].codes)),
        wo_a=ref_bf16_grouped.Bf16GroupedMatrix(
            groups, o_rank, q_rows // groups, tuple(converted.codes)),
        wo_b=_fp8_matrix(C_WOB, C_WOB_SCALE, dim, o_rows, binding),
        sink_bits=tuple(binding.tensors[C_SINK].codes),
    )


def _pool_digest(blocks):
    data = b"".join(int(block).to_bytes(4, "little") for block in blocks)
    return previous._fnv1a64((data,))


def oracle_steps(source_tokens, consumer_tokens, binding, steps,
                 source_converted, consumer_converted, shape=MODEL_SHAPE,
                 progress=None):
    """Run one formal upstream, source trace and consumer trace per position."""
    shape = _shape(shape)
    dim, rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(source_tokens) != steps or len(consumer_tokens) != steps:
        raise ConsumptionError("input", "token count differs from steps")
    for role, tokens in (("source", source_tokens),
                         ("consumer", consumer_tokens)):
        for position, token in enumerate(tokens):
            if len(token) != dim:
                raise ConsumptionError(
                    "input", f"{role}[{position}] length does not match D")
            base._widen_bf16(token, f"{role}[{position}]")

    kv_params = previous._kv_params(binding)
    source_params = previous._attention_params(
        binding, source_converted, shape)
    consumer_params = _consumer_attention_params(
        binding, consumer_converted, shape)
    source_local = []
    consumer_local = []
    main_packed, main_scales = [], []
    index_packed, index_scales = [], []
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    index_packed_stride, index_scale_stride = index_dim // 2, index_dim // 32
    records = []
    for position, (source, consumer) in enumerate(
            zip(source_tokens, consumer_tokens)):
        started = time.monotonic()
        try:
            rows = previous._kv_step(tuple(source), position, kv_params, shape)
            size = previous._counts(shape, position)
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

            shared_index = ref_full_indexer.FullIndexerHistory(
                tuple(index_packed), tuple(index_scales))
            source_history = ref_ratio1_attention.Ratio1AttentionHistory(
                tuple(source_local), tuple(main_packed), tuple(main_scales),
                shared_index)
            source_trace = _source_trace(
                tuple(source), position, source_history, source_params, shape)
            source_output = source_trace.output
            if (source_output.selection.pool.position != position
                    or source_output.selection.pool.visible_rows != size["rows"]):
                raise ValueError("candidate pool metadata differs from position")
            if len(source_output.selection.selected) != size["selected"]:
                raise ValueError("selected slot count differs from metadata")
            if len(source_output.selection.pool.blocks) != size["pool_blocks"]:
                raise ValueError("candidate block count differs from metadata")
            pool = source_output.selection.pool
            slots = ref_reindex_indexer._pool_slots(position, pool)
            _validate_selection(
                tuple(source_output.selection.selected), size["rows"], None,
                "selected")
            base._widen_bf16(
                source_output.current_kv_bf16, "source current_kv")

            consumer_history = ref_reindex.ReindexAttentionHistory(
                tuple(consumer_local), tuple(main_packed), tuple(main_scales),
                shared_index)
            c_history_main = previous._fnv1a64(
                (bytes(consumer_history.main_packed),
                 bytes(consumer_history.main_scales)))
            c_history_index = previous._fnv1a64(
                (bytes(consumer_history.index.packed),
                 bytes(consumer_history.index.scales)))
            c_history_swa = previous._fnv1a64(
                (previous._bf16_bytes(consumer_history.swa_bf16),))
            consumer_trace = _consumer_trace(
                tuple(consumer), position, consumer_history, pool,
                consumer_params, shape)
            consumer_output = consumer_trace.output
            if (consumer_output.selection.position != position
                    or consumer_output.selection.visible_rows != size["rows"]):
                raise ValueError("consumer selection metadata differs from position")
            _validate_selection(
                tuple(consumer_output.selection.selected), size["rows"], slots,
                "c_selected")
            base._widen_bf16(
                consumer_output.current_kv_bf16, "consumer current_kv")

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
                "c_pool_fnv": _pool_digest(pool.blocks),
                "c_hidden_bf16": tuple(consumer_output.hidden_bf16),
                "c_current_kv_bf16": tuple(consumer_output.current_kv_bf16),
                "c_selection_position": consumer_output.selection.position,
                "c_selection_visible": consumer_output.selection.visible_rows,
                "c_selected": tuple(consumer_output.selection.selected),
                **{name: tuple(getattr(consumer_trace, name[2:]))
                   for name in CONSUMER_TRACE_FIELDS},
            }
            for name in ("selected", "candidate_blocks", "indices",
                         "c_selected", "c_indices"):
                record[name] = tuple(value & 0xFFFFFFFF
                                     for value in record[name])
            record.update(previous._history_digests(
                main_packed, main_scales, index_packed, index_scales,
                source_local))
            counts = previous._field_counts(shape, position)
            counts.update(_consumer_field_counts(shape, position))
            for name, length in counts.items():
                if len(record[name]) != length:
                    raise ValueError(f"{name} length differs from its metadata")
            source_local.extend(source_output.current_kv_bf16)
            consumer_local.extend(consumer_output.current_kv_bf16)
            keep = (WINDOW - 1) * head_dim
            if len(source_local) > keep:
                del source_local[:len(source_local) - keep]
            if len(consumer_local) > keep:
                del consumer_local[:len(consumer_local) - keep]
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
              f"d={dim} r={rank} a={heads} l={head_dim} g={groups} "
              f"o={o_rank} h={index_heads} i={index_dim} steps={steps} "
              f"trace={int(trace)}")
    return f"head {PROTOCOL} {fields}"


def _dtype_token(name):
    """Return the protocol dtype token for one bound tensor name."""
    return DTYPE_TOKEN[STORAGE[name]]


def _conversion_source(binding, role):
    """Resolve the actual role tensors; the canonical keys are only a view."""
    if role not in ROLE_NAMES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    weight_name, scale_name, weight_key, scale_key = _ROLE_TENSORS[role]
    weight = binding.tensors.get(weight_name)
    scale = binding.tensors.get(scale_name)
    if weight is None or scale is None:
        raise ConsumptionError(
            "identity", f"{role} wo_a binding is missing")
    if weight.name != weight_name or scale.name != scale_name:
        raise ConsumptionError(
            "identity", f"{role} wo_a binding name differs from its role")
    if (weight.dtype != previous.STORAGE[previous.WOA]
            or scale.dtype != previous.STORAGE[previous.WOA_SCALE]):
        raise ConsumptionError(
            "identity", f"{role} wo_a binding dtype differs from its role")
    return weight, scale, weight_name, scale_name, weight_key, scale_key


def _conversion_view(binding, role):
    """Expose actual role tensors under the accepted helper's canonical keys."""
    weight, scale, weight_name, scale_name, _, _ = _conversion_source(
        binding, role)
    view = Binding(
        binding.root, binding.revision, binding.shape,
        {previous.WOA: weight, previous.WOA_SCALE: scale})
    if (view.tensors[previous.WOA].name != weight_name
            or view.tensors[previous.WOA_SCALE].name != scale_name):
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
        previous._row_line(
            weight_key, _dtype_token(weight_name), weight.shape,
            weight.path, weight.offset, weight.length),
        previous._row_line(
            scale_key, _dtype_token(scale_name), scale.shape,
            scale.path, scale.offset, scale.length),
        f"output {previous._path_hex(output)}",
    ]
    return "\n".join(lines) + "\n"


def verify_conversion(binding, path, role="source", shape=MODEL_SHAPE):
    """Stream the full role wo_a payload through the independent dequantizer."""
    _conversion_source(binding, role)
    result = previous.verify_conversion(
        _conversion_view(binding, role), Path(path), shape)
    weight_name, scale_name, _, _ = _ROLE_TENSORS[role]
    result = dict(result)
    result.update({
        "role": role,
        "actual": {"weight": weight_name, "scale": scale_name},
        "canonical_keys": {
            "weight": previous.WOA, "scale": previous.WOA_SCALE},
        "adapter": "actual role intervals exposed under accepted helper keys",
    })
    return result


def _converted_path(workdir, role):
    return Path(workdir) / CONVERTED_NAMES[role]


def _convert_role(executable, binding, role, workdir, environment, shape,
                  progress=None):
    """Convert and fully verify one role's wo_a once."""
    if role not in ROLE_NAMES:
        raise ConsumptionError("argument", f"unknown conversion role: {role}")
    output = _converted_path(workdir, role)
    if os.path.lexists(output):
        raise ConsumptionError(
            "argument", f"converted output already exists: {output}")
    descriptor_path = Path(workdir) / f"convert-{role}.descriptor"
    text = conversion_descriptor(binding, output, role, shape)
    descriptor = previous.write_descriptor(descriptor_path, text)
    previous._artifact_guard(descriptor, "convert descriptor")
    if progress is not None:
        progress("conversion", {"role": role, "executor": str(executable)})
    operation = _ROLE_OPERATION[role]
    process = previous._execute_cli(
        executable, [operation, "--descriptor", str(descriptor_path)],
        operation, environment=environment, identity=descriptor)
    try:
        previous._artifact_guard(descriptor, "convert descriptor after")
        if not output.is_file():
            raise ConsumptionError(
                "conversion", "executor did not create the converted payload")
        declared = previous._parse_conversion(process["stdout"])
        if declared != output.stat().st_size:
            raise ConsumptionError(
                "conversion", "declared and actual byte lengths differ")
        verification = verify_conversion(binding, output, role, shape)
        converted = previous._load_converted(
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
    """Build the strict head-plus-thirty-six-row run descriptor for one mode."""
    shape = _shape(shape)
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise ConsumptionError(
            "argument", f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    lines = [_head_line("run", shape, steps, trace)]
    for name in SOURCE_TENSOR_ORDER:
        tensor = binding.tensors[name]
        lines.append(previous._row_line(
            previous.SHORT[name], _dtype_token(name), tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    for name in CONSUMER_TENSOR_ORDER:
        tensor = binding.tensors[name]
        lines.append(previous._row_line(
            CONSUMER_SHORT[name], _dtype_token(name), tensor.shape,
            tensor.path, tensor.offset, tensor.length))
    return "\n".join(lines) + "\n"


def write_descriptor(path, text):
    return previous.write_descriptor(path, text)


def sequence_payload(source_tokens, consumer_tokens, shape=MODEL_SHAPE):
    """P59INP01 + steps + zero + per position source D then consumer D."""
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


def _verify_binding_codes(binding, descriptors, digests):
    """Re-read every interval and prove binding codes equal its actual bytes."""
    if type(binding) is not Binding:
        raise ConsumptionError("identity", "binding type changed")
    if set(binding.tensors) != set(ALL_TENSOR_ORDER):
        raise ConsumptionError("identity", "binding tensor set changed")
    for name in ALL_TENSOR_ORDER:
        descriptor = descriptors[name]
        tensor = binding.tensors[name]
        if type(descriptor) is not TensorDescriptor or type(tensor) is not TensorBinding:
            raise ConsumptionError("identity", f"binding material type changed: {name}")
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
    """Prove a converted file still equals its independent verification record."""
    if type(converted) is not previous.ConvertedWoA:
        raise ConsumptionError("identity", "converted material type changed")
    shape = _shape(shape)
    dim, _, heads, head_dim, groups, o_rank, _, _ = shape
    rows = groups * o_rank
    cols = heads * head_dim // groups
    expected_bytes = rows * cols * 2
    data = Path(converted.path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    verification = converted.verification
    if (len(data) != converted.size or len(data) != expected_bytes
            or digest != converted.sha256
            or verification.get("sha256") != digest
            or verification.get("bytes") != len(data)
            or verification.get("pass") is not True
            or verification.get("elements") != rows * cols):
        raise ConsumptionError(
            "identity", "converted payload differs from its verified artifact")
    codes = tuple(int.from_bytes(data[index:index + 2], "little")
                  for index in range(0, len(data), 2))
    if codes != tuple(converted.codes):
        raise ConsumptionError(
            "identity", "converted codes differ from the verified artifact")
    _, widened_sha = base._widen_bf16(codes, "converted wo_a")
    if widened_sha != converted.widened_sha256:
        raise ConsumptionError(
            "identity", "converted widening identity changed")


def _binding_report(binding):
    items = {}
    for name in ALL_TENSOR_ORDER:
        tensor = binding.tensors[name]
        source_name = CONSUMER_TO_SOURCE.get(name, name)
        item = {"key": SHORT[name], "name": name,
                "layer": SOURCE_LAYER if name in SOURCE_SET else CONSUMER_LAYER,
                "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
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


def _inputs_report(source_tokens, consumer_tokens, shape):
    dim = _shape(shape)[0]
    entries = {}
    for role, tokens in (("source", source_tokens),
                         ("consumer", consumer_tokens)):
        entries[role] = [
            {"position": position, "elements": dim,
             "codes": [f"{code:04x}" for code in token],
             "sha256": base._bits_sha(token, 2)}
            for position, token in enumerate(tokens)]
    return entries


def read_response(text, binding, steps, trace=0, test_shape=False,
                  shape=MODEL_SHAPE):
    """Validate the strict response and decode source plus consumer records."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    if (not isinstance(steps, int) or isinstance(steps, bool) or steps < 1):
        raise ConsumptionError("argument", "steps must be a positive integer")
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
    fields = previous._ordered_fields(header[2:], HEADER_FIELDS)
    if fields["op"] != "run" or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response op/trace mismatch")
    for name, wanted in (("source", SOURCE_LAYER), ("consumer", CONSUMER_LAYER),
                         ("d", dim), ("r", rank), ("a", heads),
                         ("l", head_dim), ("g", groups), ("o", o_rank),
                         ("h", index_heads), ("i", index_dim),
                         ("steps", steps), ("trace", trace)):
        if previous._decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    names = list(SOURCE_STEP_ORDER) + list(CONSUMER_STEP_ORDER)
    if trace:
        names += list(SOURCE_TRACE_FIELDS) + list(CONSUMER_TRACE_FIELDS)
    results = []
    for position in range(steps):
        counts = previous._field_counts(shape, position)
        counts.update(_consumer_field_counts(shape, position))
        size = previous._counts(shape, position)
        parts = lines[position + 1].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        if previous._decimal(words[2], "step") != position:
            raise ConsumptionError(
                "protocol", f"step {position}: step number mismatch")
        values = previous._ordered_fields(parts[1:], names)
        record = {"position": position}
        expected_meta = {
            "position": position, "n": size["n"], "rows": size["rows"],
            "selected_rows": size["selected"], "blocks": size["blocks"],
            "pool_blocks": size["pool_blocks"], "kv_position": position,
            "pool_position": position, "pool_visible": size["rows"],
        }
        expected_meta.update(_consumer_meta(position, shape))
        for name in SOURCE_META:
            value = previous._decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in CONSUMER_META_FIELDS:
            value = previous._decimal(values[name], name)
            if value != expected_meta[name]:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} mismatch")
            record[name] = value
        for name in (*SOURCE_DIGESTS, *CONSUMER_HASH_FIELDS):
            if _HEX16.fullmatch(values[name]) is None:
                raise ConsumptionError(
                    "protocol", f"step {position}: {name} encoding")
            record[name] = int(values[name], 16)
        value_names = list(SOURCE_VALUES) + list(CONSUMER_VALUE_FIELDS)
        if trace:
            value_names += list(SOURCE_TRACE_FIELDS) + list(CONSUMER_TRACE_FIELDS)
        for name in value_names:
            record[name] = previous._decode_field(
                values[name], f"step {position}.{name}",
                counts[name], WIDTH[name])
        for name in ("selected", "candidate_blocks", "indices",
                     "c_selected", "c_indices"):
            if name in record:
                record[name] = tuple(value & 0xFFFFFFFF
                                     for value in record[name])
        results.append(record)
    return results


def compare_run(parsed, expected, trace=0, shape=MODEL_SHAPE):
    """Compare upstream rows, both formal products, identity hashes and seams."""
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    trace = int(trace)
    shape = _shape(shape)
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    value_names = list(SOURCE_VALUES) + list(CONSUMER_VALUE_FIELDS)
    if trace:
        value_names += list(SOURCE_TRACE_FIELDS) + list(CONSUMER_TRACE_FIELDS)
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        if got["position"] != want["position"]:
            raise ConsumptionError("protocol", "step position mismatch")
        for name in (*SOURCE_META, *CONSUMER_META_FIELDS,
                     *SOURCE_DIGESTS, *CONSUMER_HASH_FIELDS):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}: {name} differs")
        stage = {}
        for name in value_names:
            if name in ("hidden_bf16", "c_hidden_bf16"):
                stage[name] = previous._compare_nan_class(
                    f"step {want['position']}.{name}", want[name], got[name],
                    WIDTH[name])
            elif WIDTH[name] == 4:
                stage[name] = previous._compare_int32(
                    f"step {want['position']}.{name}", want[name], got[name])
            else:
                stage[name] = base._compare_values(
                    f"step {want['position']}.{name}", want[name], got[name],
                    WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total, reports


def _step_report(record):
    report = {name: record[name]
              for name in (*SOURCE_META, *CONSUMER_META_FIELDS)}
    for name in (*SOURCE_DIGESTS, *CONSUMER_HASH_FIELDS):
        report[name] = f"{record[name]:016x}"
    for name in (*SOURCE_VALUES, *CONSUMER_VALUE_FIELDS,
                 *SOURCE_TRACE_FIELDS, *CONSUMER_TRACE_FIELDS):
        report[name] = previous._hex_values(record[name], WIDTH[name])
    return report


def _source_records(executor_sources=None):
    sources = previous._source_records()
    seen = {record["path"] for record in sources}
    for module in (ref_reindex, ref_reindex_indexer):
        path = str(Path(module.__file__).resolve())
        if path not in seen:
            raise ConsumptionError(
                "identity", f"required new reference source is missing: {path}")
    extras = [(_SELF_PATH, _SELF_SHA256, "tools/ckpt_reindex_attention.py")]
    if executor_sources is None:
        paths = list(_DEFAULT_SOURCES)
    else:
        paths = [Path(path).absolute() for path in executor_sources]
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
    if (sys.modules.get(previous._BASE_NAME) is not base
            or base.__loader__ is not previous._BASE_LOADER
            or base.__spec__ is not previous._BASE_SPEC
            or previous._BASE_SPEC.loader is not previous._BASE_LOADER
            or Path(previous._BASE_SPEC.origin) != previous._BASE_PATH
            or Path(base.__file__) != previous._BASE_PATH):
        raise ConsumptionError(
            "identity", "Compressor loader module identity changed")
    if (sys.modules.get(previous.__name__) is not previous
            or previous.__loader__ is not _PREVIOUS_LOADER
            or previous.__spec__ is not _PREVIOUS_SPEC
            or _PREVIOUS_SPEC.loader is not _PREVIOUS_LOADER
            or Path(_PREVIOUS_SPEC.origin) != _PREVIOUS_PATH
            or Path(previous.__file__) != _PREVIOUS_PATH):
        raise ConsumptionError(
            "identity", "previous source tool identity changed")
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
                "identity", f"new reference module is not source-only: {name}")
    current[previous._BASE_NAME] = {
        "origin": str(previous._BASE_PATH),
        "source_sha256": previous._BASE_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_compressor.py", "loader": "source-only"}
    current[previous.__name__] = {
        "origin": str(previous._SELF_PATH),
        "source_sha256": previous._SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_ratio1_attention.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_reindex_attention.py", "loader": "source-only"}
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
            "module": getattr(value, "__module__", getattr(module, "__name__", label)),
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
    try:
        previous._self_source_check()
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


def _verify_artifacts(sequence, conversions=None, descriptors=None):
    previous._artifact_guard(sequence, "inputs")
    for role, converted in (conversions or {}).items():
        previous._artifact_guard(
            _conversion_artifact(converted), f"converted wo_a {role}")
    for trace, record in (descriptors or {}).items():
        previous._artifact_guard(record, f"run descriptor trace={trace}")


def _verify_material(binding, descriptors, digests, conversions, shape):
    _callable_identity()
    _verify_binding_codes(binding, descriptors, digests)
    for converted in conversions.values():
        _verify_converted_codes(converted, shape)


def _boundary(report, start, current, point):
    if current != start:
        raise ConsumptionError(
            "identity", f"source, executor, or checkpoint identity changed at {point}")
    report["evidence_window"].setdefault("boundaries", []).append(
        {"point": point, "stable": True})
    return current


def _executor_list(executables, asan_exes):
    return previous._executor_list(executables, asan_exes)


def _artifact_target(target, checkpoint):
    return previous._artifact_target(target, checkpoint)


def _exclusive_write(directory, name, data):
    path = directory / name
    with path.open("xb") as output:
        output.write(data)
    return {"path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def _save_process(directory, stem, request_text, process):
    return previous._save_process(directory, stem, request_text, process)


def _check_parent_environment():
    present = [name for name in base._ENV_WHITELIST if os.environ.get(name)]
    if present:
        raise ConsumptionError(
            "environment",
            "parent Python must not carry sanitizer environment "
            f"({', '.join(present)}); pass it only through executor_env")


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
    """Run the fixed layer.20 -> layer.24 Reindex attention consumption."""
    global _RUN_COUNT, _FORMAL_CONSUMED
    _RUN_COUNT += 1
    invocation = _RUN_COUNT

    def note(phase, detail):
        if progress is not None:
            progress(phase, detail)

    report = {"plan": PLAN, "pass": False, "requested_stage": stage,
              "stage": stage, "test_shape": bool(test_shape),
              "formal_clean": False, "steps": steps,
              "layers": {"source": SOURCE_LAYER, "consumer": CONSUMER_LAYER},
              "layer": SOURCE_LAYER, "consumer_layer": CONSUMER_LAYER,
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
                "raw": "descriptor/stdout/stderr/process records"}
        source_tokens, consumer_tokens = normalize_tokens(
            input_tokens, steps, shape)
        note("arguments", {"shape": list(shape), "steps": steps,
                           "executors": len(executables),
                           "tensors": len(ALL_TENSOR_ORDER)})

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference,
                            executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", {"dirty": initial["git"]["dirty"]})

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if type(binding) is not Binding:
            raise ConsumptionError("identity", "binding type changed")
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        if tuple(binding.shape) != tuple(shape):
            raise ConsumptionError(
                "identity", "binding shape differs from the selected snapshot")
        if (set(binding.tensors) != set(ALL_TENSOR_ORDER)
                or len(binding.tensors) != len(ALL_TENSOR_ORDER)):
            raise ConsumptionError(
                "identity", "binding tensor set differs from the selected snapshot")
        if any(type(descriptors[name]) is not TensorDescriptor or
               type(binding.tensors[name]) is not TensorBinding
               for name in ALL_TENSOR_ORDER):
            raise ConsumptionError("identity", "binding material type changed")
        for name in ALL_TENSOR_ORDER:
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
            shape={"dim": shape[0], "q_rank": shape[1], "heads": shape[2],
                   "head_dim": shape[3], "groups": shape[4],
                   "o_rank": shape[5], "index_heads": shape[6],
                   "index_head_dim": shape[7]})
        report["binding"] = _binding_report(binding)
        report["binding_layers"] = {
            "source": list(SOURCE_TENSOR_ORDER),
            "consumer": list(CONSUMER_TENSOR_ORDER)}
        report["input_recipe"] = {
            "source": "accepted ckpt_compressor.input_tokens deterministic "
                      "BF16 recipe for layer.20",
            "consumer": "P0056 _consumer_tokens deterministic finite BF16 "
                        "recipe for layer.24",
            "semantics": "two artificial independent finite BF16 sequences; "
                         "each step feeds its own layer input",
        }
        report["inputs"] = _inputs_report(
            source_tokens, consumer_tokens, shape)
        digests = _payload_digests(binding)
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

        workdir = Path(tempfile.mkdtemp(prefix="p0059-reindex-attention-"))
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
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "binding_verify")

        current_stage = "inputs"
        sequence = write_inputs(
            workdir / "inputs.bin", source_tokens, consumer_tokens, shape)
        report["sequence"] = sequence
        previous._artifact_guard(sequence, "inputs")
        if artifact_directory is not None:
            artifact_files.append(_exclusive_write(
                artifact_directory, "inputs.bin",
                Path(sequence["path"]).read_bytes()))
        note("inputs", {"bytes": sequence["bytes"]})

        current_stage = "conversion_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_before")
        _verify_artifacts(sequence)
        _verify_binding_codes(binding, descriptors, digests)
        conversions = {}
        descriptors_text = {}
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
            descriptors_text[role] = descriptor
            report["conversion"][role] = _conversion_report(
                role, binding, executables[0], converted, descriptor)
            report["counts"]["converted_payloads"] = len(conversions)
            note("conversion_done", {
                "role": role, "bytes": converted.size,
                "executor": str(executables[0])})

        current_stage = "conversion_after"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "conversion_after")
        _verify_artifacts(sequence, conversions)
        _verify_binding_codes(binding, descriptors, digests)
        for converted in conversions.values():
            _verify_converted_codes(converted, shape)

        current_stage = "oracle_before"
        _boundary(report, start, _identity(
            root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        _verify_artifacts(sequence, conversions)
        _verify_material(binding, descriptors, digests, conversions, shape)
        current_stage = "oracle"
        expected = oracle_steps(
            source_tokens, consumer_tokens, binding, steps,
            conversions["source"], conversions["consumer"], shape, note)
        public_entry = tuple(shape) == tuple(MODEL_SHAPE)
        report["oracle"] = {
            "source": (
                "ref/ratio1_kv.py::ratio1_kv (ordinary upstream) + "
                "ref/ratio1_attention.py::trace_ratio1_attention (source) + "
                "ref/reindex_attention.py::trace_reindex_attention (consumer)"
                if public_entry else
                "private same-core entries: ratio1_kv, _ratio1_attention, "
                "_reindex_attention"),
            "entry": "public_trace" if public_entry else "private_observe",
            "steps": steps, "upstream_calls": steps,
            "source_attention_trace_calls": steps,
            "consumer_attention_trace_calls": steps,
            "reuse": "one fresh upstream ordinary call, one fresh source trace "
                     "and one fresh consumer trace per position, shared by "
                     "ordinary/trace and every executor",
            "transfer": {
                "pool": "the same formal source CandidatePool is passed "
                        "unchanged to reindex_attention; it is not re-selected",
                "history": "the same mainstream/index prefix plus the "
                           "consumer's own local SWA rows are passed to "
                           "reindex_attention",
                "local": "source and consumer maintain independent local "
                         "SWA histories from their own current_kv",
            },
            "records": [_step_report(record) for record in expected],
        }
        current_stage = "oracle_after"
        _boundary(report, start, _identity(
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
            run_descriptors[trace] = write_descriptor(target, text)
            run_texts[trace] = text
            if artifact_directory is not None:
                artifact_files.append(_exclusive_write(
                    artifact_directory, f"run-trace{trace}.descriptor",
                    text.encode("utf-8")))
        _verify_artifacts(sequence, conversions, run_descriptors)
        for number, executable in enumerate(executables):
            asan = is_asan[str(executable)]
            record = {"path": str(executable),
                      "sha256": base._file_sha256(executable),
                      "asan": asan, "modes": [], "pass": False}
            report["executors"].append(record)
            child_env = child_environment(executable)
            for trace in (0, 1):
                current_stage = f"executor_before:{executable}:trace={trace}"
                _boundary(report, start, _identity(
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
                    process = previous._execute_cli(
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
                _boundary(report, start, _identity(
                    root, descriptors, executables, reference,
                    executor_sources), current_stage)
                _verify_artifacts(sequence, conversions, run_descriptors)
                _verify_binding_codes(binding, descriptors, digests)
                for converted in conversions.values():
                    _verify_converted_codes(converted, shape)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = read_response(
                    process["stdout"], binding, steps, trace, test_shape, shape)
                comparisons, fields = compare_run(parsed, expected, trace, shape)
                total += comparisons
                mode.update({"comparisons": comparisons, "fields": fields,
                             "pass": True})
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
        report["evidence_window"].update(end=end, stable=True)
        report["working_artifacts"]["removed_after_run"] = True
        shutil.rmtree(workdir, ignore_errors=True)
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
    print(f"P0059 phase={phase}" + (f" {fields}" if fields else ""),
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
                base._write_report(target, failure)
            except OSError:
                pass
        print(f"RESULT FAIL I/O error: {error}", file=sys.stderr)
        return 2
    print(f"P0059 layers.{SOURCE_LAYER}->{CONSUMER_LAYER}: "
          f"{len(ALL_TENSOR_ORDER)} bound tensors / "
          f"{len(RUN_ROWS)} run rows / "
          f"{report['counts']['converted_payloads']} converted payload(s); "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


_TYPE_TARGETS = (
    ("p0059.TensorDescriptor", None, "TensorDescriptor"),
    ("p0059.TensorBinding", None, "TensorBinding"),
    ("p0059.Binding", None, "Binding"),
    ("previous.ConvertedWoA", previous, "ConvertedWoA"),
    ("ref.reindex_attention.CandidatePool", ref_reindex, "CandidatePool"),
    ("ref.reindex_attention.Tensor", ref_reindex, "Tensor"),
    ("ref.reindex_attention.FP8Matrix", ref_reindex, "FP8Matrix"),
    ("ref.reindex_attention.Bf16GroupedMatrix", ref_reindex, "Bf16GroupedMatrix"),
    ("ref.reindex_attention.FullIndexerHistory", ref_reindex, "FullIndexerHistory"),
    ("ref.reindex_attention.FullIndexerParams", ref_reindex, "FullIndexerParams"),
    ("ref.reindex_attention._Prepared", ref_reindex, "_Prepared"),
    ("ref.reindex_attention.ReindexAttentionHistory", ref_reindex,
     "ReindexAttentionHistory"),
    ("ref.reindex_attention.ReindexAttentionParams", ref_reindex,
     "ReindexAttentionParams"),
    ("ref.reindex_attention.ReindexAttentionSelection", ref_reindex,
     "ReindexAttentionSelection"),
    ("ref.reindex_attention.ReindexAttentionOutput", ref_reindex,
     "ReindexAttentionOutput"),
    ("ref.reindex_attention.ReindexAttentionTrace", ref_reindex,
     "ReindexAttentionTrace"),
    ("ref.reindex_indexer.ReindexIndexerTrace", ref_reindex_indexer,
     "ReindexIndexerTrace"),
    ("ref.candidate_indexer.CandidatePool", ref_candidate, "CandidatePool"),
    ("ref.candidate_indexer.CandidateIndexerOutput", ref_candidate,
     "CandidateIndexerOutput"),
    ("ref.full_indexer.FullIndexerHistory", ref_full_indexer,
     "FullIndexerHistory"),
    ("ref.full_indexer.FullIndexerParams", ref_full_indexer,
     "FullIndexerParams"),
    ("ref.bf16_grouped_linear.Bf16GroupedMatrix", ref_bf16_grouped,
     "Bf16GroupedMatrix"),
    ("ref.fp8_linear.FP8Matrix", ref_fp8_linear, "FP8Matrix"),
    ("ref.ratio1_attention.Ratio1AttentionHistory", ref_ratio1_attention,
     "Ratio1AttentionHistory"),
    ("ref.ratio1_attention.Ratio1AttentionParams", ref_ratio1_attention,
     "Ratio1AttentionParams"),
    ("ref.ratio1_attention.Ratio1AttentionTrace", ref_ratio1_attention,
     "Ratio1AttentionTrace"),
)

_EXTRA_CALLABLE_TARGETS = (
    ("p0059.run", None, "run"),
    ("p0059.oracle_steps", None, "oracle_steps"),
    ("p0059.descriptor_text", None, "descriptor_text"),
    ("p0059.conversion_descriptor", None, "conversion_descriptor"),
    ("p0059.verify_conversion", None, "verify_conversion"),
    ("p0059.read_response", None, "read_response"),
    ("p0059.compare_run", None, "compare_run"),
    ("p0059._convert_role", None, "_convert_role"),
    ("p0059._conversion_source", None, "_conversion_source"),
    ("p0059._conversion_view", None, "_conversion_view"),
    ("p0059._payload_codes", None, "_payload_codes"),
    ("p0059._verify_binding_codes", None, "_verify_binding_codes"),
    ("p0059._verify_converted_codes", None, "_verify_converted_codes"),
    ("p0059._source_trace", None, "_source_trace"),
    ("p0059._consumer_trace", None, "_consumer_trace"),
    ("p0059._consumer_attention_params", None, "_consumer_attention_params"),
    ("p0059.load_bindings", None, "load_bindings"),
    ("p0059._selected_snapshot", None, "_selected_snapshot"),
    ("p0059._source_records", None, "_source_records"),
    ("p0059._modules", None, "_modules"),
    ("p0059._identity", None, "_identity"),
    ("p0059._self_source_check", None, "_self_source_check"),
    ("p0059.previous._attention_params", previous, "_attention_params"),
    ("p0059.previous._kv_params", previous, "_kv_params"),
    ("p0059.previous._counts", previous, "_counts"),
    ("p0059.previous._field_counts", previous, "_field_counts"),
    ("p0059.previous._history_digests", previous, "_history_digests"),
    ("p0059.previous._bf16_bytes", previous, "_bf16_bytes"),
    ("p0059.previous._fnv1a64", previous, "_fnv1a64"),
    ("p0059.previous._hex_values", previous, "_hex_values"),
    ("p0059.previous._compare_nan_class", previous, "_compare_nan_class"),
    ("p0059.previous._compare_int32", previous, "_compare_int32"),
    ("p0059.previous._decode_field", previous, "_decode_field"),
    ("p0059.previous._ordered_fields", previous, "_ordered_fields"),
    ("p0059.previous._decimal", previous, "_decimal"),
    ("p0059.previous._kv_step", previous, "_kv_step"),
    ("p0059.previous._write_descriptor", previous, "write_descriptor"),
    ("p0059.previous._path_hex", previous, "_path_hex"),
    ("p0059.previous._row_line", previous, "_row_line"),
    ("p0059.previous._artifact_guard", previous, "_artifact_guard"),
    ("p0059.previous._artifact_target", previous, "_artifact_target"),
    ("p0059.previous._save_process", previous, "_save_process"),
    ("p0059.previous._execute_cli", previous, "_execute_cli"),
    ("p0059.previous._parse_conversion", previous, "_parse_conversion"),
    ("p0059.previous._load_converted", previous, "_load_converted"),
    ("p0059.previous.verify_conversion", previous, "verify_conversion"),
    ("p0059.previous._executor_list", previous, "_executor_list"),
    ("p0059.base._read_interval", base, "_read_interval"),
    ("p0059.base._widen_bf16", base, "_widen_bf16"),
    ("p0059.base._codes_from_bytes", base, "_codes_from_bytes"),
    ("p0059.base._compare_values", base, "_compare_values"),
    ("p0059.base._bits_sha", base, "_bits_sha"),
    ("p0059.base._product", base, "_product"),
    ("p0059.base._file_sha256", base, "_file_sha256"),
    ("p0059.base._git_identity", base, "_git_identity"),
    ("p0059.base._file_identity", base, "_file_identity"),
    ("p0059.base._checkpoint_metadata", base, "_checkpoint_metadata"),
    ("p0059.base._check_clean", base, "_check_clean"),
    ("p0059.base._failure_report", base, "_failure_report"),
    ("p0059.base._evidence_class", base, "_evidence_class"),
    ("p0059.base._module_identities", base, "_module_identities"),
    ("p0059.base._source_records", base, "_source_records"),
    ("p0059.base._validate_report_target", base, "_validate_report_target"),
    ("p0059.base._write_report", base, "_write_report"),
    ("p0059.ref_reindex.trace_reindex_attention", ref_reindex,
     "trace_reindex_attention"),
    ("p0059.ref_reindex._reindex_attention", ref_reindex,
     "_reindex_attention"),
    ("p0059.ref_reindex._prepare", ref_reindex, "_prepare"),
    ("p0059.ref_reindex._select", ref_reindex, "_select"),
    ("p0059.ref_reindex._compact_selected", ref_reindex, "_compact_selected"),
    ("p0059.ref_reindex._pool_slots", ref_reindex, "_pool_slots"),
    ("p0059.ref_reindex._row_snapshot", ref_reindex, "_row_snapshot"),
    ("p0059.ref_reindex._query_and_weights", ref_reindex, "_query_and_weights"),
    ("p0059.ref_reindex._score_row", ref_reindex, "_score_row"),
    ("p0059.ref_reindex._select_pool", ref_reindex, "_select_pool"),
    ("p0059.ref_reindex_indexer._pool_slots", ref_reindex_indexer,
     "_pool_slots"),
    ("p0059.ref_reindex_indexer._query_and_weights", ref_reindex_indexer,
     "_query_and_weights"),
    ("p0059.ref_reindex_indexer._score_row", ref_reindex_indexer,
     "_score_row"),
    ("p0059.ref_reindex_indexer._select_pool", ref_reindex_indexer,
     "_select_pool"),
    ("p0059.ref_reindex_indexer._row_snapshot", ref_reindex_indexer,
     "_row_snapshot"),
)

_TYPE_INITIAL = _object_state(_TYPE_TARGETS)
_EXTRA_CALLABLE_INITIAL = _callable_state(_EXTRA_CALLABLE_TARGETS)
_SELF_CODE = _self_source_check()


if __name__ == "__main__":
    sys.exit(main())
