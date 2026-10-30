#!/usr/bin/env python3
"""P0056 layer.20 -> layer.24 pooled Reindex checkpoint binding and parity.

One artificial finite BF16 sequence per layer is driven from position zero.  At
every step the accepted layer.20 chain actually produces one formal index row,
appends it to one explicit history, generates source ``qr`` through the source
``wq_a``/``q_norm`` and runs the formal candidate indexer.  The same-step formal
candidate pool and the history prefix are then handed unchanged to the layer.24
consumer, which independently generates its own ``qr`` from its own input and
weights and runs the pooled Reindex entry.

The single new composition is shared by ordinary/trace executor modes and by
every ``--exe``.  The accepted source-only loader, bounded-read, safetensors
header, checkpoint and source identity guards are reused; only the new layer.24
tensors and the new consumer seams are added.  ``stage="formal"`` requires a
clean checkout and a stable identity window; ``stage="worktree"`` is explicitly
non-formal.  Exit: 0 pass, 1 validation or parity failure, 2 argument, I/O,
dirty, or identity failure; never skip.
"""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import sys
import types

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_PREVIOUS_NAME = "tools.ckpt_candidate_indexer"
_PREVIOUS_PATH = ROOT / "tools/ckpt_candidate_indexer.py"
_PREVIOUS_SOURCE = _PREVIOUS_PATH.read_bytes()
_PREVIOUS_SHA256 = hashlib.sha256(_PREVIOUS_SOURCE).hexdigest()
if _PREVIOUS_NAME in sys.modules:
    raise RuntimeError(f"required source tool was preloaded: {_PREVIOUS_NAME}")


class _PreviousSourceLoader(importlib.abc.Loader):
    """Bootstrap the existing source tool once, without consulting bytecode."""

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
ConsumptionError = previous.ConsumptionError
EvidenceError = previous.EvidenceError

_FRESH_EXTRA = "ref.reindex_indexer"
if _FRESH_EXTRA in sys.modules:
    raise RuntimeError(f"required reference module was loaded before this tool: {_FRESH_EXTRA}")

sys.meta_path.insert(0, base._SOURCE_ONLY_FINDER)
try:
    import ref.reindex_indexer as ref_reindex  # noqa: E402
finally:
    sys.meta_path.remove(base._SOURCE_ONLY_FINDER)

ref_full_indexer = previous.ref_full_indexer
ref_fp8_linear = previous.ref_fp8_linear
ref_mhc = previous.ref_mhc
ref_candidate = previous.ref_candidate

PLAN = "P0056"
PROTOCOL = "reindex-indexer-ckpt-v1"
SOURCE_LAYER = 20
CONSUMER_LAYER = 24
LAYER = SOURCE_LAYER
DEFAULT_STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
MODEL_SHAPE = previous.MODEL_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
TOPK = previous.TOPK
BLOCK_SIZE = previous.BLOCK_SIZE
TOPK_BLOCKS = previous.TOPK_BLOCKS

C_WQA = "layers.24.attn.wq_a.weight"
C_WQA_SCALE = "layers.24.attn.wq_a.scale"
C_QNORM = "layers.24.attn.q_norm.weight"
C_WQB = "layers.24.attn.indexer.wq_b.weight"
C_WQB_SCALE = "layers.24.attn.indexer.wq_b.scale"
C_WPROJ = "layers.24.attn.indexer.weights_proj.weight"
CONSUMER_TENSOR_ORDER = (C_WQA, C_WQA_SCALE, C_QNORM, C_WQB, C_WQB_SCALE,
                         C_WPROJ)
SOURCE_TENSOR_ORDER = previous.TENSOR_ORDER
ALL_TENSOR_ORDER = (*SOURCE_TENSOR_ORDER, *CONSUMER_TENSOR_ORDER)
TENSOR_ORDER = ALL_TENSOR_ORDER

_CONSUMER_FROM_SOURCE = {
    C_WQA: previous.WQA, C_WQA_SCALE: previous.WQA_SCALE,
    C_QNORM: previous.QNORM, C_WQB: previous.WQB,
    C_WQB_SCALE: previous.WQB_SCALE, C_WPROJ: previous.WPROJ,
}
CONSUMER_SHORT = {
    C_WQA: "c_wqa_weight", C_WQA_SCALE: "c_wqa_scale",
    C_QNORM: "c_qnorm", C_WQB: "c_wqb_weight",
    C_WQB_SCALE: "c_wqb_scale", C_WPROJ: "c_wproj",
}
SHORT = {**previous.SHORT, **CONSUMER_SHORT}
DTYPE_TOKEN = {**previous.DTYPE_TOKEN,
               **{name: previous.DTYPE_TOKEN[source]
                  for name, source in _CONSUMER_FROM_SOURCE.items()}}
STORAGE = {**previous.STORAGE,
           **{name: previous.STORAGE[source]
              for name, source in _CONSUMER_FROM_SOURCE.items()}}
RUNTIME = {**previous.RUNTIME,
           **{name: previous.RUNTIME[source]
              for name, source in _CONSUMER_FROM_SOURCE.items()}}

SOURCE_FORMAL_FIELDS = previous.FORMAL_FIELDS
CONSUMER_FORMAL_FIELDS = ("c_qr_bf16", "c_selected")
SOURCE_TRACE_FIELDS = previous.TRACE_FIELDS
CONSUMER_TRACE_FIELDS = (
    "c_q_projected_bf16", "c_q_rotated_bf16", "c_q_packed", "c_q_scales",
    "c_weights_projected_bf16", "c_weights_scaled_bf16",
    "c_pool_slots", "c_pool_score_bf16")
FORMAL_FIELDS = (*SOURCE_FORMAL_FIELDS, *CONSUMER_FORMAL_FIELDS)
TRACE_FIELDS = (*SOURCE_TRACE_FIELDS, *CONSUMER_TRACE_FIELDS)
FIELD_WIDTH = {
    **previous.FIELD_WIDTH,
    "c_qr_bf16": 2, "c_selected": 4,
    "c_q_projected_bf16": 2, "c_q_rotated_bf16": 2, "c_q_packed": 1,
    "c_q_scales": 1, "c_weights_projected_bf16": 2,
    "c_weights_scaled_bf16": 2, "c_pool_slots": 4, "c_pool_score_bf16": 2,
}
_CONSUMER_TRACE_ATTRS = (
    "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "pool_slots",
    "pool_score_bf16")
_HEX = re.compile(r"^[0-9a-f]*$")

_SELF_PATH = Path(__file__).resolve()
_SELF_SHA256 = hashlib.sha256(_SELF_PATH.read_bytes()).hexdigest()
_SELF_SPEC = globals().get("__spec__")
_SELF_LOADER = globals().get("__loader__")

_DEFAULT_REQUIRED_SOURCE = ROOT / "tests/attn/reindex_indexer_ckpt_exec.cpp"
_DEFAULT_OPTIONAL_SOURCES = (
    ROOT / "tests/attn/reindex_indexer_production_fixture.h",
    *sorted(ROOT.glob("tests/attn/reindex_indexer_ckpt_*.h")),
    *sorted(ROOT.glob("tests/attn/reindex_indexer_ckpt_*.cpp")),
)
_DEFAULT_SOURCES = tuple(dict.fromkeys(
    (_DEFAULT_REQUIRED_SOURCE, *_DEFAULT_OPTIONAL_SOURCES)))
_EXTRA_SOURCES_INITIAL = {
    path: (hashlib.sha256(path.read_bytes()).hexdigest()
           if path.is_file() else None)
    for path in _DEFAULT_SOURCES
}

# This snapshot is taken after every module this tool can call is loaded, so it
# also covers ref.reindex_indexer; the accepted source guard stays untouched.
_INITIAL_MODULE_IDENTITIES = base._module_identities()
_MODULE_OBJECTS = {
    previous._BASE_NAME: (base, base.__loader__, base.__spec__),
    previous.__name__: (previous, previous.__loader__, previous.__spec__),
    __name__: (sys.modules[__name__], globals().get("__loader__"),
               globals().get("__spec__")),
}


def _shape(shape):
    return previous._shape(shape)


def expected_layout(shape=MODEL_SHAPE):
    """Return the fixed 16-tensor layout in protocol order."""
    shape = _shape(shape)
    source = previous.expected_layout(shape)
    layout = {name: source[name] for name in SOURCE_TENSOR_ORDER}
    layout.update({name: source[_CONSUMER_FROM_SOURCE[name]]
                   for name in CONSUMER_TENSOR_ORDER})
    return layout


def _consumer_snapshot(root, shape, descriptors):
    """Bind the six layer.24 consumers from the same index and shard headers."""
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
            if Path(shard_name).name != shard_name:
                raise ConsumptionError(
                    "index_json", f"unsafe shard name: {shard_name!r}")
            if shard_name not in headers:
                headers[shard_name] = inv.read_header(root / shard_name)
            shard = headers[shard_name]
            entries = [entry for entry in shard.entries if entry.name == name]
            if len(entries) != 1:
                raise ConsumptionError("matrix", f"missing unique {name}")
            entry = entries[0]
            _, wanted_shape, storage, wanted_bytes = layout[name]
            if (entry.dtype != storage or tuple(entry.shape) != wanted_shape
                    or entry.end - entry.begin != wanted_bytes):
                raise ConsumptionError(
                    "matrix", f"{name}: dtype, shape or byte length mismatch")
            descriptors[name] = base.TensorDescriptor(
                name, str(Path(shard.path).absolute()),
                shard.data_start + entry.begin, wanted_bytes, entry.dtype,
                tuple(entry.shape))
        if set(descriptors) != set(ALL_TENSOR_ORDER):
            raise ConsumptionError("descriptor", "selected tensor set mismatch")
    except ConsumptionError:
        raise
    except inv.CheckError as error:
        raise ConsumptionError(error.code, error.detail) from None
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ConsumptionError("structure", str(error)) from None
    return descriptors


def _selected_snapshot(checkpoint, reference=None, shape=MODEL_SHAPE):
    """Source ten through the accepted tool; add the six consumer descriptors."""
    shape = _shape(shape)
    reference = inv.DEFAULT_REFERENCE if reference is None else reference
    root, revision, descriptors = previous._selected_snapshot(
        checkpoint, reference, shape)
    descriptors = _consumer_snapshot(root, shape, dict(descriptors))
    return root, revision, descriptors


def load_bindings(checkpoint, reference=None, shape=MODEL_SHAPE):
    """Read every fixed tensor once and validate its encoded payload domain."""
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
        if DTYPE_TOKEN[name] == "bf16":
            codes = base._codes_from_bytes(data, name)
            if len(codes) != base._product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: element count mismatch")
            _, widened_sha = base._widen_bf16(codes, name)
        else:
            codes = tuple(data)
            if len(codes) != base._product(descriptor.shape):
                raise ConsumptionError(
                    "row_layout", f"{name}: byte count mismatch")
            if (DTYPE_TOKEN[name] == "f8_e4m3"
                    and any(code in (0x7F, 0xFF) for code in codes)):
                raise ConsumptionError(
                    "payload", f"{name}: NaN weight code is not accepted")
            if DTYPE_TOKEN[name] == "f8_e8m0" and 0xFF in codes:
                raise ConsumptionError(
                    "payload", f"{name}: NaN scale code is not accepted")
            widened_sha = None
        tensors[name] = base.TensorBinding(
            descriptor.name, descriptor.path, descriptor.offset,
            descriptor.length, descriptor.dtype, descriptor.shape, codes,
            hashlib.sha256(data).hexdigest(), widened_sha, read)
    return base.Binding(root, revision, shape, tensors)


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
    """Two deterministic, finite and distinct input sequences."""
    return (previous.input_tokens(steps, shape),
            _consumer_tokens(steps, shape))


def normalize_tokens(value, steps, shape=MODEL_SHAPE):
    """Accept None or an explicit (source, consumer) pair of token sequences."""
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
    for role, tokens in zip(("source", "consumer"), pair):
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


def _pool_slots(position, blocks):
    """Validate the passive pool structure and expand ascending global slots."""
    rows = position + 1
    block_count = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    pool_block_count = min(TOPK_BLOCKS, block_count)
    latest = (rows - 1) // BLOCK_SIZE
    if len(blocks) != pool_block_count:
        raise ValueError("pool blocks count does not match the candidate spec")
    previous_block = -1
    for index, value in enumerate(blocks):
        if (not isinstance(value, int) or isinstance(value, bool)
                or not 0 <= value <= 0x7FFFFFFF):
            raise ValueError("pool block is not a non-negative int32")
        if value >= block_count:
            raise ValueError("pool block is outside the visible blocks")
        if value <= previous_block:
            raise ValueError("pool blocks are not strictly ascending")
        if index == pool_block_count - 1 and value != latest:
            raise ValueError("pool blocks must end with the latest block")
        previous_block = value
    slots = tuple(
        slot for block in blocks
        for slot in range(block * BLOCK_SIZE,
                          min((block + 1) * BLOCK_SIZE, rows)))
    expected = ((pool_block_count - 1) * BLOCK_SIZE
                + (rows - latest * BLOCK_SIZE))
    if len(slots) != expected:
        raise ValueError("pool expansion does not match the pool structure")
    if len(slots) > TOPK_BLOCKS * BLOCK_SIZE:
        raise ValueError("candidate pool exceeds the model pool limit")
    if len(slots) < min(TOPK, rows):
        raise ValueError("candidate pool cannot cover the required selection")
    return slots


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


def _consumer_query(token, binding, shape, calls=None):
    dim, _, _, rank, _ = _shape(shape)
    try:
        wq_a = previous._fp8_matrix(
            rank, dim, binding.tensors[C_WQA].codes,
            binding.tensors[C_WQA_SCALE].codes)
        q_a = ref_fp8_linear.fp8_linear(tuple(token), wq_a)
        if calls is not None:
            calls["consumer_fp8_linear"] += 1
        if len(q_a) != rank:
            raise ValueError("consumer wq_a projection width does not match R")
        qr = ref_mhc.rms_norm(
            tuple(q_a), tuple(binding.tensors[C_QNORM].codes))
        if calls is not None:
            calls["consumer_rms_norm"] += 1
        if len(qr) != rank:
            raise ValueError("consumer q_norm output width does not match R")
    except ConsumptionError:
        raise
    except (TypeError, ValueError, ArithmeticError) as error:
        raise ConsumptionError("oracle", str(error)) from None
    return tuple(qr)


def _consumer_params(binding, shape):
    dim, _, index, rank, heads = _shape(shape)
    wq_b = previous._fp8_matrix(
        heads * index, rank, binding.tensors[C_WQB].codes,
        binding.tensors[C_WQB_SCALE].codes)
    return ref_full_indexer.FullIndexerParams(
        wq_b, tuple(binding.tensors[C_WPROJ].codes))


def _reindex(token, qr, position, history, pool, params, shape, observe=True):
    dim, _, index, rank, heads = _shape(shape)
    if tuple(shape) == MODEL_SHAPE:
        return ref_reindex.trace_reindex_indexer(
            tuple(token), tuple(qr), position, history, pool, params)
    return ref_reindex._reindex_indexer(
        tuple(token), tuple(qr), position, history, pool, params,
        dim=dim, q_rank=rank, heads=heads, index_head_dim=index,
        observe=observe)


def _field_counts(shape, position):
    dim, head, index, rank, heads = _shape(shape)
    rows = position + 1
    block_count = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    pool_block_count = min(TOPK_BLOCKS, block_count)
    latest = (rows - 1) // BLOCK_SIZE
    pool_slots = ((pool_block_count - 1) * BLOCK_SIZE
                  + (rows - latest * BLOCK_SIZE))
    counts = dict(previous._field_counts(shape, rows))
    counts.update({
        "c_qr_bf16": rank, "c_selected": min(TOPK, rows),
        "c_q_projected_bf16": heads * index,
        "c_q_rotated_bf16": heads * index,
        "c_q_packed": heads * index // 2,
        "c_q_scales": heads * index // 32,
        "c_weights_projected_bf16": heads,
        "c_weights_scaled_bf16": heads,
        "c_pool_slots": pool_slots, "c_pool_score_bf16": pool_slots,
    })
    return counts


def _names(trace):
    return list(FORMAL_FIELDS) + (list(TRACE_FIELDS) if trace else [])


def oracle_steps(source_tokens, consumer_tokens, binding, steps,
                 shape=MODEL_SHAPE):
    """One shared chain: source row/qr/pool then consumer qr/reindex per step."""
    shape = _shape(shape)
    dim, _, index, _, _ = shape
    if (len(source_tokens) != steps or len(consumer_tokens) != steps
            or any(len(token) != dim
                   for token in (*source_tokens, *consumer_tokens))):
        raise ConsumptionError(
            "input", "token shape differs from requested sequence")
    row_params = previous._row_params(binding)
    candidate_params = previous._candidate_params(binding, shape)
    consumer_params = _consumer_params(binding, shape)
    history_packed, history_scales = [], []
    packed_stride, scale_stride = index // 2, index // 32
    calls = {"ratio1_trace": 0, "fp8_linear": 0, "rms_norm": 0,
             "candidate_trace": 0, "consumer_fp8_linear": 0,
             "consumer_rms_norm": 0, "reindex_trace": 0}
    records = []
    for position, (source, consumer) in enumerate(
            zip(source_tokens, consumer_tokens)):
        try:
            row_trace = previous._ratio1_row(
                source, position, row_params, shape)
            calls["ratio1_trace"] += 1
            row = row_trace.output
            if row.position != position:
                raise ValueError("row position does not match the step")
            if (len(row.packed) != packed_stride
                    or len(row.scales) != scale_stride):
                raise ValueError("formal row length does not match I")
            source_qr = previous._query(source, binding, shape, calls)
            history_packed.extend(row.packed)
            history_scales.extend(row.scales)
            visible = position + 1
            if (len(history_packed) != visible * packed_stride
                    or len(history_scales) != visible * scale_stride):
                raise ValueError("visible history length does not match p+1")
            history = ref_full_indexer.FullIndexerHistory(
                tuple(history_packed), tuple(history_scales))
            candidate_trace = previous._candidate(
                source, source_qr, position, history, candidate_params, shape)
            calls["candidate_trace"] += 1
            candidate_output = candidate_trace.output
            block_count = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
            pool_block_count = min(TOPK_BLOCKS, block_count)
            if (candidate_output.pool.position != position
                    or candidate_output.pool.visible_rows != visible
                    or len(candidate_output.selected) != min(TOPK, visible)
                    or len(candidate_output.pool.blocks) != pool_block_count):
                raise ValueError("candidate selection or pool metadata mismatch")
            slots = _pool_slots(position, candidate_output.pool.blocks)
            pool = candidate_output.pool
            consumer_qr = _consumer_query(consumer, binding, shape, calls)
            reindex_trace = _reindex(
                consumer, consumer_qr, position, history, pool,
                consumer_params, shape)
            calls["reindex_trace"] += 1
            if tuple(reindex_trace.pool_slots) != slots:
                raise ValueError("consumer pool slots differ from the source pool")
            _validate_selection(
                tuple(reindex_trace.output), visible, slots, "c_selected")
            _validate_selection(
                tuple(candidate_output.selected), visible, None, "selected")

            record = {
                "position": position, "row_position": row.position,
                "visible_rows": visible, "block_count": block_count,
                "c_position": position, "c_visible_rows": visible,
                "index_packed": tuple(row.packed),
                "index_scales": tuple(row.scales),
                "qr_bf16": tuple(source_qr),
                "history_packed": tuple(history_packed),
                "history_scales": tuple(history_scales),
                "selected": tuple(candidate_output.selected),
                "blocks": tuple(candidate_output.pool.blocks),
                "c_qr_bf16": tuple(consumer_qr),
                "c_selected": tuple(reindex_trace.output),
            }
            for name, attribute in zip(
                    previous.ROW_TRACE_FIELDS, previous._ROW_TRACE_ATTRS):
                record[name] = tuple(getattr(row_trace, attribute))
            for name in previous.CANDIDATE_TRACE_FIELDS:
                record[name] = tuple(getattr(candidate_trace, name))
            for name, attribute in zip(
                    CONSUMER_TRACE_FIELDS, _CONSUMER_TRACE_ATTRS):
                record[name] = tuple(getattr(reindex_trace, attribute))
            counts = _field_counts(shape, position)
            for name in _names(True):
                if len(record[name]) != counts[name]:
                    raise ValueError(f"{name} length does not match its metadata")
            records.append(record)
        except ConsumptionError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ConsumptionError(
                "oracle", f"position {position}: {error}") from None
    return {"steps": records, "calls": calls}


def build_request(binding, source_tokens, consumer_tokens, steps, trace,
                  test_shape=False):
    dim, head, index, rank, heads = _shape(binding.shape)
    if (trace not in (0, 1) or len(source_tokens) != steps
            or len(consumer_tokens) != steps):
        raise ConsumptionError("argument", "invalid request steps/trace")
    lines = [
        f"{PROTOCOL} head op=run source={SOURCE_LAYER} "
        f"consumer={CONSUMER_LAYER} test={int(bool(test_shape))} d={dim} "
        f"l={head} i={index} r={rank} h={heads} steps={steps} "
        f"trace={int(trace)}"
    ]
    for number, name in enumerate(ALL_TENSOR_ORDER):
        lines.append(
            f"file {number} {os.fsencode(binding.tensors[name].path).hex()}")
    for number, name in enumerate(ALL_TENSOR_ORDER):
        tensor = binding.tensors[name]
        lines.append(f"{SHORT[name]} {DTYPE_TOKEN[name]} {name} {number} "
                     f"{tensor.offset} {tensor.length}")
    for position, (source, consumer) in enumerate(
            zip(source_tokens, consumer_tokens)):
        if len(source) != dim or len(consumer) != dim:
            raise ConsumptionError("input", "token width differs from D")
        lines.append(f"input source {position} "
                     + " ".join(f"{code:04x}" for code in source))
        lines.append(f"input consumer {position} "
                     + " ".join(f"{code:04x}" for code in consumer))
    return "\n".join(lines) + "\n"


def _decimal(text, name):
    return previous._decimal(text, name)


def _decode(value, name, count, width):
    digits = width * 2
    if len(value) != count * digits or _HEX.fullmatch(value) is None:
        raise ConsumptionError(
            "protocol", f"{name}: wrong length or encoding")
    return tuple(int(value[index:index + digits], 16)
                 for index in range(0, len(value), digits))


def _parse_segments(parts, names, counts):
    if len(parts) != len(names):
        raise ConsumptionError(
            "protocol", f"expected {len(names)} fields, got {len(parts)}")
    values = {}
    for segment, name in zip(parts, names):
        if segment.count("=") != 1:
            raise ConsumptionError("protocol", f"malformed field {segment!r}")
        key, encoded = segment.split("=", 1)
        if key != name:
            raise ConsumptionError(
                "protocol", f"field order mismatch: expected {name}, got {key}")
        values[name] = _decode(encoded, name, counts[name], FIELD_WIDTH[name])
    return values


def parse_response(text, binding, steps, trace, test_shape=False):
    if trace not in (0, 1):
        raise ConsumptionError("argument", "trace must be 0 or 1")
    if not text.endswith("\n") or "\r" in text:
        raise ConsumptionError(
            "protocol", "response must be LF-terminated without CR")
    lines = text[:-1].split("\n")
    if any(line == "" for line in lines):
        raise ConsumptionError("protocol", "response contains an empty line")
    dim, head, index, rank, heads = _shape(binding.shape)
    if len(lines) != 1 + len(ALL_TENSOR_ORDER) + steps:
        raise ConsumptionError(
            "protocol",
            f"expected {1 + len(ALL_TENSOR_ORDER) + steps} response lines, "
            f"got {len(lines)}")
    header = lines[0].split(" ")
    if len(header) != 13 or header[:2] != [PROTOCOL, "response"]:
        raise ConsumptionError("protocol", "response header mismatch")
    fields = previous._ordered_fields(
        header[2:], ("op", "source", "consumer", "test", "d", "l", "i", "r",
                     "h", "steps", "trace"))
    if fields["op"] != "run":
        raise ConsumptionError("protocol", "response op mismatch")
    if fields["source"] != str(SOURCE_LAYER):
        raise ConsumptionError("protocol", "response source layer mismatch")
    if fields["consumer"] != str(CONSUMER_LAYER):
        raise ConsumptionError("protocol", "response consumer layer mismatch")
    if fields["test"] not in ("0", "1") or fields["trace"] not in ("0", "1"):
        raise ConsumptionError("protocol", "response test/trace must be 0 or 1")
    for name, wanted in (("test", int(bool(test_shape))), ("d", dim),
                         ("l", head), ("i", index), ("r", rank),
                         ("h", heads), ("steps", steps),
                         ("trace", int(trace))):
        if _decimal(fields[name], name) != wanted:
            raise ConsumptionError("protocol", f"header {name} mismatch")
    for number, name in enumerate(ALL_TENSOR_ORDER):
        parts = lines[number + 1].split(" ")
        if len(parts) != 8 or parts[:2] != [PROTOCOL, "tensor"]:
            raise ConsumptionError(
                "protocol", f"tensor echo {name} malformed")
        echo = previous._ordered_fields(
            parts[2:], ("key", "name", "dtype", "file", "offset", "length"))
        tensor = binding.tensors[name]
        if (echo["key"] != SHORT[name] or echo["name"] != name
                or echo["dtype"] != DTYPE_TOKEN[name]
                or _decimal(echo["file"], "file") != number
                or _decimal(echo["offset"], "offset") != tensor.offset
                or _decimal(echo["length"], "length") != tensor.length):
            raise ConsumptionError(
                "protocol", f"{name}: tensor echo differs")
    results = []
    expected_names = _names(trace)
    for position in range(steps):
        parts = lines[1 + len(ALL_TENSOR_ORDER) + position].split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 7 or words[0] != PROTOCOL:
            raise ConsumptionError(
                "protocol", f"step {position}: malformed meta")
        prefixes = ("step=", "row_position=", "visible_rows=", "block_count=",
                    "c_position=", "c_visible_rows=")
        meta = {}
        for token, prefix in zip(words[1:], prefixes):
            if not token.startswith(prefix):
                raise ConsumptionError(
                    "protocol", f"step {position}: expected {prefix}")
            meta[prefix[:-1]] = _decimal(token[len(prefix):], prefix[:-1])
        visible = position + 1
        block_count = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
        if (meta["step"] != position or meta["row_position"] != position
                or meta["visible_rows"] != visible
                or meta["block_count"] != block_count
                or meta["c_position"] != position
                or meta["c_visible_rows"] != visible):
            raise ConsumptionError(
                "protocol", f"step {position}: progression mismatch")
        counts = _field_counts(binding.shape, position)
        record = {"position": position, "row_position": meta["row_position"],
                  "visible_rows": visible, "block_count": block_count,
                  "c_position": meta["c_position"],
                  "c_visible_rows": meta["c_visible_rows"]}
        record.update(_parse_segments(parts[1:], expected_names, counts))
        try:
            slots = _pool_slots(position, record["blocks"])
            _validate_selection(
                record["selected"], visible, None, "selected")
            _validate_selection(
                record["c_selected"], visible, slots, "c_selected")
            if trace and tuple(record["c_pool_slots"]) != slots:
                raise ValueError(
                    "consumer pool slots differ from the source pool")
        except ValueError as error:
            raise ConsumptionError(
                "protocol", f"step {position}: {error}") from None
        results.append(record)
    return results


def compare_steps(parsed, expected, trace, shape=MODEL_SHAPE):
    if len(parsed) != len(expected):
        raise ConsumptionError("protocol", "comparison step count mismatch")
    total, reports = 0, {}
    for got, want in zip(parsed, expected):
        for name in ("position", "row_position", "visible_rows", "block_count",
                     "c_position", "c_visible_rows"):
            if got[name] != want[name]:
                raise ConsumptionError(
                    "mismatch", f"step {want['position']}.{name}: differs")
        stage = {}
        for name in _names(trace):
            stage[name] = base._compare_values(
                name, want[name], got[name], FIELD_WIDTH[name])
        total += sum(item["elements"] for item in stage.values())
        reports[str(want["position"])] = stage
    return total, reports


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
    for name, (module, loader, spec) in _MODULE_OBJECTS.items():
        if (sys.modules.get(name) is not module
                or module.__loader__ is not loader
                or module.__spec__ is not spec):
            raise ConsumptionError("identity", f"loaded module changed: {name}")
    try:
        current = base._module_identities()
    except RuntimeError as error:
        raise ConsumptionError("identity", str(error)) from None
    if current != _INITIAL_MODULE_IDENTITIES:
        raise ConsumptionError("identity", "loaded source closure changed")
    current[previous._BASE_NAME] = {
        "origin": str(previous._BASE_PATH),
        "source_sha256": previous._BASE_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_compressor.py", "loader": "source-only"}
    current[previous.__name__] = {
        "origin": str(previous._SELF_PATH),
        "source_sha256": previous._SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_candidate_indexer.py", "loader": "source-only"}
    current[__name__] = {
        "origin": str(_SELF_PATH), "source_sha256": _SELF_SHA256,
        "preloaded_before_import": False,
        "source": "tools/ckpt_reindex_indexer.py", "loader": "source-only"}
    return current


def _source_records(executor_sources=None):
    sources = previous._source_records()
    seen = {record["path"] for record in sources}
    extras = [(_SELF_PATH, _SELF_SHA256, "tools/ckpt_reindex_indexer.py")]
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
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        sha256 = base._file_sha256(path)
        if loaded is not None and sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        extras.append((path, sha256, relative))
    for path, loaded, relative in extras:
        if not path.is_file():
            raise ConsumptionError(
                "io", f"required source file is missing: {relative}")
        sha256 = base._file_sha256(path)
        if sha256 != loaded:
            raise ConsumptionError(
                "identity", f"source changed after import: {relative}")
        if str(path) not in seen:
            sources.append({"relative": relative, "path": str(path),
                            "sha256": sha256, "loaded_sha256": loaded})
            seen.add(str(path))
    return sources


def _consumer_callable_state(targets):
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


_CONSUMER_CALLABLE_TARGETS = (
    ("oracle_steps", None, "oracle_steps"),
    ("ref.reindex_indexer.trace_reindex_indexer", ref_reindex,
     "trace_reindex_indexer"),
    ("ref.reindex_indexer._reindex_indexer", ref_reindex, "_reindex_indexer"),
    ("_consumer_query", None, "_consumer_query"),
    ("_consumer_params", None, "_consumer_params"),
    ("_reindex", None, "_reindex"),
    ("_pool_slots", None, "_pool_slots"),
)
_CONSUMER_CALLABLE_INITIAL = _consumer_callable_state(_CONSUMER_CALLABLE_TARGETS)


def _callable_identity():
    source = previous._callable_identity()
    current = _consumer_callable_state(_CONSUMER_CALLABLE_TARGETS)
    if set(current) != set(_CONSUMER_CALLABLE_INITIAL):
        raise ConsumptionError("identity", "consumer called function set changed")
    for label, value in current.items():
        initial = _CONSUMER_CALLABLE_INITIAL[label]
        if (value[0] is not initial[0] or value[1] is not initial[1]
                or value[2] != initial[2] or value[3] != initial[3]):
            raise ConsumptionError(
                "identity", f"called function identity changed: {label}")
    report = dict(source)
    for label, module, name in _CONSUMER_CALLABLE_TARGETS:
        function = globals()[name] if module is None else getattr(module, name)
        code = function.__code__
        report[label] = {
            "module": __name__ if module is None else getattr(
                module, "__name__", label),
            "qualname": function.__qualname__,
            "firstlineno": code.co_firstlineno,
            "argcount": code.co_argcount,
            "code_sha256": hashlib.sha256(code.co_code).hexdigest(),
        }
    return report


def _identity(checkpoint, descriptors, executables, reference,
              executor_sources=None):
    return {"git": base._git_identity(checkpoint),
            "sources": _source_records(executor_sources),
            "modules": _modules(), "callables": _callable_identity(),
            "self_code": _SELF_CODE,
            "binaries": [base._file_identity(path) for path in executables],
            "checkpoint": base._checkpoint_metadata(
                checkpoint, descriptors, reference)}


def _binding_report(binding):
    report = {}
    for name in ALL_TENSOR_ORDER:
        tensor = binding.tensors[name]
        item = {"key": SHORT[name], "name": name,
                "layer": SOURCE_LAYER if name in SOURCE_TENSOR_ORDER
                else CONSUMER_LAYER,
                "path": tensor.path, "offset": tensor.offset,
                "length": tensor.length, "dtype": tensor.dtype,
                "shape": list(tensor.shape), "elements": len(tensor.codes),
                "payload": {"sha256": tensor.payload_sha256,
                            "storage": DTYPE_TOKEN[name]},
                "reads": [tensor.read]}
        if DTYPE_TOKEN[name] == "bf16":
            item["widening"] = {
                "fp32_sha256": tensor.widened_sha256, "pass": True,
                "element_rule": "BF16 code << 16, verified exact round trip"}
        report[SHORT[name]] = item
    return report


def _payload_digests(binding):
    return {name: binding.tensors[name].payload_sha256
            for name in ALL_TENSOR_ORDER}


def _verify_payloads(binding, digests):
    for name in ALL_TENSOR_ORDER:
        _, read = base._read_interval(
            binding.tensors[name], f"{name} identity")
        if read["sha256"] != digests[name]:
            raise ConsumptionError(
                "identity", f"payload changed during the run: {name}")


def _hex_values(values, width):
    return previous._hex_values(values, width)


def _sha256_bits(values, width):
    return base._bits_sha(values, width)


def _step_report(record):
    position = record["position"]
    visible = record["visible_rows"]
    block_count = record["block_count"]
    pool_block_count = min(TOPK_BLOCKS, block_count)
    slots = _pool_slots(position, record["blocks"])
    pooled = {
        "position": position, "visible_rows": visible,
        "block_count": block_count, "pool_block_count": pool_block_count,
        "pool_slot_count": len(slots),
        "blocks": _hex_values(record["blocks"], 4),
        "slots": _hex_values(slots, 4),
        "slots_sha256": _sha256_bits(slots, 4),
    }
    source = {
        "row": {"position": record["row_position"],
                "index_packed": _hex_values(record["index_packed"], 1),
                "index_scales": _hex_values(record["index_scales"], 1)},
        "qr_bf16": _hex_values(record["qr_bf16"], 2),
        "history": {"rows": visible,
                    "packed": _hex_values(record["history_packed"], 1),
                    "scales": _hex_values(record["history_scales"], 1)},
        "selected": _hex_values(record["selected"], 4),
        "pool": dict(pooled),
        "trace": {name: _hex_values(record[name], FIELD_WIDTH[name])
                  for name in SOURCE_TRACE_FIELDS},
    }
    consumer = {
        "c_qr_bf16": _hex_values(record["c_qr_bf16"], 2),
        "c_selected": _hex_values(record["c_selected"], 4),
        "trace": {name: _hex_values(record[name], FIELD_WIDTH[name])
                  for name in CONSUMER_TRACE_FIELDS},
    }
    return {
        "position": position,
        "source": source,
        "consumer": consumer,
        "shared_pool": {
            **pooled,
            "source_history_sha256": _sha256_bits(
                (*record["history_packed"], *record["history_scales"]), 1),
            "consumer_pool_slots_sha256": _sha256_bits(
                record["c_pool_slots"], 4),
            "consumer_pool_slots_identical": (
                tuple(record["c_pool_slots"]) == slots),
            "history_source": "the same committed prefix tuple is passed to "
                              "the consumer; it is not re-derived from a trace",
            "pool_source": "the same formal source CandidatePool is passed to "
                           "the consumer; it is not re-selected",
        },
    }


def _check_parent_environment():
    present = [name for name in base._ENV_WHITELIST if os.environ.get(name)]
    if present:
        raise ConsumptionError(
            "environment",
            "parent Python must not carry sanitizer environment "
            f"({', '.join(present)}); pass it only through executor_env")


def _record_environment(process, environment):
    process["executor_env"] = (
        {str(key): str(value) for key, value in environment.items()}
        if environment is not None else {})
    process["executor_env_source"] = (
        "executor_env" if environment is not None else "inherited")
    return process


def _write_inputs(report, source_tokens, consumer_tokens, shape):
    dim = shape[0]
    entries = {}
    for role, tokens in (("source", source_tokens),
                         ("consumer", consumer_tokens)):
        flat = tuple(code for token in tokens for code in token)
        entries[role] = {
            "role": role, "steps": len(tokens), "elements": len(flat),
            "per_step_sha256": [base._bits_sha(token, 2) for token in tokens],
            "sha256": base._bits_sha(flat, 2),
            "codes": [[f"{code:04x}" for code in token] for token in tokens],
        }
    report["inputs"] = entries
    report["input_recipe"] = {
        "source": "accepted ckpt_compressor.input_tokens deterministic BF16 "
                  "recipe for the source layer",
        "consumer": "independent deterministic finite BF16 recipe varied by "
                    "row and channel for layer.24",
        "semantics": "two artificial finite BF16 sequences; every step feeds "
                     "its own layer input, source row, qr, pool and consumer "
                     "qr/reindex",
        "actual": {
            "source_sha256": entries["source"]["sha256"],
            "consumer_sha256": entries["consumer"]["sha256"],
            "distinct": entries["source"]["sha256"]
            != entries["consumer"]["sha256"],
        },
    }
    if not report["input_recipe"]["actual"]["distinct"]:
        raise ConsumptionError(
            "input", "source and consumer input sequences must be distinct")


def run(checkpoint, executables, reference=None, *, steps=DEFAULT_STEPS,
        stage="formal", shape=MODEL_SHAPE, test_shape=False, input_tokens=None,
        executor_env=None, executor_sources=None, progress=None, artifacts=None):
    """Run the new layer.20 -> layer.24 Reindex handoff; only formal+clean is formal."""
    def note(phase, **detail):
        if progress is not None:
            progress(phase, detail)

    report = {
        "plan": PLAN, "pass": False, "requested_stage": stage,
        "test_shape": bool(test_shape), "steps": steps,
        "layers": {"source": SOURCE_LAYER, "consumer": CONSUMER_LAYER},
        "source_layer": SOURCE_LAYER, "consumer_layer": CONSUMER_LAYER,
        "tensor_count": len(ALL_TENSOR_ORDER),
        "evidence_class": "none", "processes": [], "executors": [],
        "environment_contract": "ENV-A",
        "environment": {"platform": platform.platform(),
                        "machine": platform.machine(),
                        "python": platform.python_version(),
                        "byteorder": sys.byteorder},
    }
    current_stage = "arguments"
    artifact_directory = None
    artifact_files = []
    try:
        shape = _shape(shape)
        reference = inv.DEFAULT_REFERENCE if reference is None else reference
        if stage not in ("formal", "worktree"):
            raise ConsumptionError(
                "argument", "stage must be formal or worktree")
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
        _check_parent_environment()
        if isinstance(executables, (str, os.PathLike)):
            executables = [executables]
        executables = [Path(path).absolute() for path in executables]
        if not executables or any(not path.is_file() for path in executables):
            raise ConsumptionError(
                "io", "at least one existing executor is required")
        envs = {}
        for path, value in (executor_env or {}).items():
            key = str(Path(path).absolute())
            if key in envs:
                raise ConsumptionError(
                    "argument", f"duplicate executor environment: {key}")
            if not isinstance(value, dict):
                raise ConsumptionError(
                    "argument",
                    f"executor environment must be a mapping: {key}")
            envs[key] = {str(name): str(item) for name, item in value.items()}
        if artifacts is not None:
            artifact_directory = previous._artifact_target(
                artifacts, checkpoint)
            try:
                artifact_directory.mkdir(exist_ok=False)
            except FileExistsError:
                raise ConsumptionError(
                    "argument",
                    f"artifact target already exists: {artifact_directory}") from None
            except OSError as error:
                raise ConsumptionError(
                    "io", f"cannot create artifact target: {error}") from None
            report["artifacts"] = {"directory": str(artifact_directory)}
        source_tokens, consumer_tokens = normalize_tokens(
            input_tokens, steps, shape)
        for position, token in enumerate((*source_tokens, *consumer_tokens)):
            base._widen_bf16(token, f"input[{position}]")
        note("arguments", shape=list(shape), steps=steps,
             executors=len(executables), tensors=len(ALL_TENSOR_ORDER))

        current_stage = "identity_initial"
        root, revision, descriptors = _selected_snapshot(
            checkpoint, reference, shape)
        initial = _identity(root, descriptors, executables, reference, executor_sources)
        report["initial_git"] = initial["git"]
        report["evidence_window"] = {"stable": False, "initial": initial}
        base._check_clean(require_clean, initial, "initial")
        note("identity_initial", dirty=initial["git"]["dirty"])

        current_stage = "binding"
        binding = load_bindings(checkpoint, reference, shape)
        if binding.root != root or binding.revision != revision:
            raise ConsumptionError("identity", "binding snapshot changed")
        descriptors = {
            name: base.TensorDescriptor(
                tensor.name, tensor.path, tensor.offset, tensor.length,
                tensor.dtype, tensor.shape)
            for name, tensor in binding.tensors.items()}
        report.update(
            checkpoint=str(binding.root), revision=binding.revision,
            layer=SOURCE_LAYER, consumer_layer=CONSUMER_LAYER,
            shape={"dim": shape[0], "head_dim": shape[1],
                   "index_head_dim": shape[2], "q_rank": shape[3],
                   "heads": shape[4]})
        report["binding"] = _binding_report(binding)
        report["binding_layers"] = {
            "source": list(SOURCE_TENSOR_ORDER),
            "consumer": list(CONSUMER_TENSOR_ORDER)}
        _write_inputs(report, source_tokens, consumer_tokens, shape)
        digests = _payload_digests(binding)

        current_stage = "identity_start"
        start = _identity(root, descriptors, executables, reference, executor_sources)
        if start != initial:
            raise ConsumptionError("identity", "binding identity changed")
        base._check_clean(require_clean, start, "start")
        report["evidence_window"]["start"] = start

        current_stage = "oracle_before"
        base._boundary(
            report, start,
            _identity(root, descriptors, executables, reference, executor_sources),
            "oracle_before")
        current_stage = "oracle"
        expected = oracle_steps(
            source_tokens, consumer_tokens, binding, steps, shape)
        public_entry = tuple(shape) == tuple(MODEL_SHAPE)
        report["oracle"] = {
            "source": (
                "ref/ratio1_index_k.py::trace_ratio1_index_k + "
                "ref/fp8_linear.py::fp8_linear + ref/mhc.py::rms_norm + "
                "ref/candidate_indexer.py::trace_candidate_indexer + "
                "ref/fp8_linear.py::fp8_linear (consumer) + "
                "ref/mhc.py::rms_norm (consumer) + "
                "ref/reindex_indexer.py::trace_reindex_indexer"
                if public_entry else
                "private same-core observe entries for source row, candidate, "
                "consumer query and reindex"),
            "entry": "public_trace" if public_entry else "private_observe",
            "steps": steps,
            "chain_calls": dict(expected["calls"]),
            "reuse": "one fresh per-step source row+qr+candidate then "
                     "consumer qr+reindex chain shared by ordinary/trace and "
                     "every executor",
            "transfer": {
                "handoff": "the same-step formal source CandidatePool and the "
                           "committed history prefix are the consumer "
                           "materials; no hand-made row/pool and no "
                           "trace-derived formal result",
                "history": "one full prefix tuple is passed unchanged to "
                           "reindex_indexer",
                "pool": "one formal CandidatePool is passed unchanged to "
                        "reindex_indexer",
                "slots": "the consumer trace pool_slots must equal the "
                         "expansion of the source formal blocks",
            },
            "records": [_step_report(record)
                        for record in expected["steps"]],
        }
        current_stage = "oracle_after"
        base._boundary(
            report, start,
            _identity(root, descriptors, executables, reference, executor_sources),
            "oracle_after")
        _verify_payloads(binding, digests)
        note("oracle_done", steps=steps)

        total = 0
        for number, executable in enumerate(executables):
            record = {"path": str(executable),
                      "sha256": base._file_sha256(executable),
                      "modes": [], "pass": False}
            report["executors"].append(record)
            environment = envs.get(str(executable))
            for trace in (0, 1):
                current_stage = (
                    f"executor_before:{executable}:trace={trace}")
                base._boundary(
                    report, start,
                    _identity(root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_payloads(binding, digests)
                request = build_request(
                    binding, source_tokens, consumer_tokens, steps, trace,
                    test_shape)
                current_stage = f"execute:{executable}:trace={trace}"
                try:
                    process = base._execute(
                        executable, request, current_stage, environment)
                except EvidenceError as error:
                    failed = (error.report.get("process")
                              if error.report else None)
                    if failed is not None:
                        _record_environment(failed, environment)
                        previous._attach_request(failed, request)
                        report["processes"].append(failed)
                        try:
                            artifact_files.extend(previous._save_process(
                                artifact_directory, number, trace, request,
                                failed))
                        except OSError:
                            pass
                    raise
                _record_environment(process, environment)
                previous._attach_request(process, request)
                report["processes"].append(process)
                artifact_files.extend(previous._save_process(
                    artifact_directory, number, trace, request, process))
                mode = {"trace": trace, "process": process, "pass": False}
                record["modes"].append(mode)
                current_stage = f"compare:{executable}:trace={trace}"
                parsed = parse_response(
                    process["stdout"], binding, steps, trace, test_shape)
                comparisons, fields = compare_steps(
                    parsed, expected["steps"], trace, shape)
                total += comparisons
                mode.update(
                    {"comparisons": comparisons, "fields": fields,
                     "pass": True})
                current_stage = f"executor_after:{executable}:trace={trace}"
                base._boundary(
                    report, start,
                    _identity(root, descriptors, executables, reference, executor_sources),
                    current_stage)
                _verify_payloads(binding, digests)
                note("executor", path=str(executable), trace=trace,
                     comparisons=comparisons)
            record["pass"] = True

        current_stage = "identity_end"
        end = _identity(root, descriptors, executables, reference, executor_sources)
        base._check_clean(require_clean, end, "end")
        if start != end:
            raise ConsumptionError("identity", "identity drift at end")
        report["evidence_window"].update(end=end, stable=True)
        if artifact_directory is not None:
            report["artifacts"].update(
                files=artifact_files,
                raw="request/stdout/stderr/process records")
        report.update(
            {"pass": True, **start["git"], "payload_digests": digests,
             "comparisons": {"total": total},
             "evidence_class": base._evidence_class(stage, test_shape),
             "formal_clean": bool(stage == "formal" and not start["git"]["dirty"]
                                  and report["evidence_window"]["stable"])})
        note("done", comparisons=total,
             evidence_class=report["evidence_class"])
        _callable_identity()
        return report
    except ConsumptionError as error:
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(
                files=artifact_files,
                raw="request/stdout/stderr/process records")
        raise EvidenceError(
            error.code, error.detail,
            base._failure_report(report, error, current_stage)) from None
    except (OSError, ValueError, TypeError) as error:
        wrapped = ConsumptionError("io", str(error))
        if artifact_directory is not None and "artifacts" in report:
            report["artifacts"].update(
                files=artifact_files,
                raw="request/stdout/stderr/process records")
        raise EvidenceError(
            wrapped.code, wrapped.detail,
            base._failure_report(report, wrapped, current_stage)) from None


def _progress(phase, detail):
    fields = " ".join(f"{key}={value}" for key, value in detail.items())
    print(f"P0056 phase={phase}" + (f" {fields}" if fields else ""),
          file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--exe", action="append", default=[], required=True,
                        type=Path)
    parser.add_argument("--reference", default=inv.DEFAULT_REFERENCE, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"sequence length in [{MIN_STEPS}, {MAX_STEPS}]")
    parser.add_argument("--stage", choices=("worktree", "formal"),
                        default="worktree",
                        help="formal requires a clean checkout")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path,
                        help="executor C++ source for the identity window")
    parser.add_argument("--artifacts", type=Path, default=None,
                        help="new directory for raw per-process evidence")
    parser.add_argument("--json", dest="json_path", required=True, type=Path)
    args = parser.parse_args(argv)
    target = None
    try:
        target = base._validate_report_target(args.checkpoint, args.json_path)
        report = run(args.checkpoint, args.exe, args.reference,
                     steps=args.steps, stage=args.stage,
                     executor_sources=args.executor_source or None,
                     artifacts=args.artifacts, progress=_progress)
        report["command"] = [sys.executable, *sys.argv]
        base._write_report(target, report)
    except ConsumptionError as error:
        report = (error.report
                  if isinstance(error, EvidenceError) and error.report else {
                      "plan": PLAN, "pass": False, "evidence_class": "none",
                      "formal_clean": False,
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
        failure = {"plan": PLAN, "pass": False, "evidence_class": "none",
                   "formal_clean": False,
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
    print(f"P0056 layers.{SOURCE_LAYER}->{CONSUMER_LAYER}: "
          f"{len(ALL_TENSOR_ORDER)} tensors; "
          f"{len(report['executors'])} executor(s); steps={report['steps']}; "
          f"{report['comparisons']['total']} comparisons; "
          f"{report['evidence_class']}; RESULT PASS")
    return 0


def _code_children(code):
    return {item.co_name: item for item in code.co_consts
            if isinstance(item, types.CodeType)}


def _self_source_check():
    """Prove the executing top-level code matches the current tool source."""
    source = _SELF_PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != _SELF_SHA256:
        raise RuntimeError("tool source changed before the execution self-check")
    functions, classes = {}, {}
    for name, value in globals().items():
        if isinstance(value, types.FunctionType) and value.__module__ == __name__:
            functions[name] = value
        elif (isinstance(value, type)
              and getattr(value, "__module__", None) == __name__):
            classes[name] = value
    if not functions:
        raise RuntimeError("tool self-check found no executing functions")
    filename = next(iter(functions.values())).__code__.co_filename
    compiled = compile(source, filename, "exec", dont_inherit=True)
    top = _code_children(compiled)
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
        methods = _code_children(class_code)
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
            "code_matches_source": True}


_SELF_CODE = _self_source_check()


if __name__ == "__main__":
    sys.exit(main())
