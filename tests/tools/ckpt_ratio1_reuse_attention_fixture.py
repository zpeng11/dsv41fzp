#!/usr/bin/env python3
"""P0060 layer.20 -> layer.24 -> layer.25 ratio-1 Reuse checkpoint fixture.

The independent local material is one synthetic safetensors snapshot with
exactly forty-nine selected tensors:

* the accepted P0059 layer.20 source twenty (thirteen main-attention, five
  indexer and two compressor tensors);
* the accepted P0059 layer.24 consumer sixteen (thirteen main-attention and
  three retrieval tensors);
* the new layer.25 Reuse thirteen main-attention tensors only.  That layer has
  no Compressor/Indexer material in this contract.

Raw ``wo_a`` weights stay raw in the checkpoint.  Conversion expectations and
the three-layer truth are composed only from accepted ``ref/`` entries and the
local codecs below; no tool oracle, parser or binder is used.  At every step
the ordinary ``ref/ratio1_kv.py`` row feeds the actual layer.20
``ref/ratio1_attention.py`` Full trace, its formal pool feeds the layer.24
``ref/reindex_attention.py`` trace, and the adapted layer.24 selection plus the
layer.20 shared main prefix feed the layer.25
``ref/ratio1_reuse_attention.py`` trace.  Each layer advances only its own
``current_kv`` local SWA history.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import ckpt_reindex_attention_fixture as previous  # noqa: E402
from ref import dequant as ref_dequant  # noqa: E402
from ref import ratio1_attention as ref_attention  # noqa: E402
from ref import ratio1_kv as ref_ratio1_kv  # noqa: E402
from ref import ratio1_reuse_attention as ref_reuse  # noqa: E402
from ref import reindex_attention as ref_reindex_attention  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

PLAN = "P0060"
PROTOCOL = "ratio1-reuse-attention-ckpt-v1"
MAGIC = b"P60INP01"
SOURCE_LAYER = previous.SOURCE_LAYER
CONSUMER_LAYER = previous.CONSUMER_LAYER
REUSE_LAYER = 25
LAYER = SOURCE_LAYER
ROLES = ("source", "consumer", "reuse")

MODEL_SHAPE = previous.MODEL_SHAPE
SHAPE = previous.SHAPE
WIDE_SHAPE = previous.WIDE_SHAPE
SMALL_SHAPES = previous.SMALL_SHAPES
STEPS = previous.STEPS
MIN_STEPS, MAX_STEPS = previous.MIN_STEPS, previous.MAX_STEPS
WINDOW = previous.WINDOW
TOPK = previous.TOPK
BLOCK_SIZE = previous.BLOCK_SIZE
TOPK_BLOCKS = previous.TOPK_BLOCKS

SOURCE_PREFIX = previous.SOURCE_PREFIX
CONSUMER_PREFIX = previous.CONSUMER_PREFIX
REUSE_PREFIX = f"layers.{REUSE_LAYER}.attn"

SOURCE_ORDER = previous.SOURCE_ORDER
CONSUMER_ORDER = previous.CONSUMER_ORDER
MAIN_SOURCE_ORDER = SOURCE_ORDER[:13]
REUSE_ORDER = tuple(
    name.replace(SOURCE_PREFIX + ".", REUSE_PREFIX + ".", 1)
    for name in MAIN_SOURCE_ORDER
)
TENSOR_ORDER = SOURCE_ORDER + CONSUMER_ORDER + REUSE_ORDER
LAYER_ORDERS = {
    SOURCE_LAYER: SOURCE_ORDER,
    CONSUMER_LAYER: CONSUMER_ORDER,
    REUSE_LAYER: REUSE_ORDER,
}
SOURCE_MAIN_ORDER = previous.SOURCE_MAIN_ORDER
SOURCE_RETRIEVAL_ORDER = previous.SOURCE_RETRIEVAL_ORDER
SOURCE_UPSTREAM_ORDER = previous.SOURCE_UPSTREAM_ORDER
CONSUMER_MAIN_ORDER = previous.CONSUMER_ORDER[:13]
CONSUMER_RETRIEVAL_ORDER = previous.CONSUMER_ORDER[13:16]

SHORT = dict(previous.SHORT)
for _source, _reuse in zip(MAIN_SOURCE_ORDER, REUSE_ORDER):
    SHORT[_reuse] = "r_" + previous.SHORT[_source]
SHORT_ORDER = tuple(SHORT[name] for name in TENSOR_ORDER)
SHORT_TO_NAME = {SHORT[name]: name for name in TENSOR_ORDER}

STORAGE = dict(previous.STORAGE)
WIRE = dict(previous.WIRE)
for _source, _reuse in zip(MAIN_SOURCE_ORDER, REUSE_ORDER):
    STORAGE[_reuse] = previous.STORAGE[_source]
    WIRE[_reuse] = previous.WIRE[_source]

SEED = dict(previous.SEED)
for _index, _reuse in enumerate(REUSE_ORDER):
    SEED[_reuse] = 1801 + 73 * _index

DTYPE_TOKEN = previous.DTYPE_TOKEN
ELEMENT_BYTES = previous.ELEMENT_BYTES

REUSE_DECOY_NAMES = (
    f"{REUSE_PREFIX}.indexer.wq_b.weight",
    f"{REUSE_PREFIX}.indexer.wq_b.scale",
    f"{REUSE_PREFIX}.indexer.weights_proj.weight",
    f"{REUSE_PREFIX}.indexer.wk.weight",
    f"{REUSE_PREFIX}.indexer.k_norm.weight",
    f"{REUSE_PREFIX}.compressor.wkv.weight",
    f"{REUSE_PREFIX}.compressor.norm.weight",
    f"{REUSE_PREFIX}.compressor.wgate.weight",
    f"{REUSE_PREFIX}.wo_a.bf16",
    f"layers.{REUSE_LAYER + 1}.attn.wq_a.weight",
)

META_FIELDS = previous.META_FIELDS
UPSTREAM_FIELDS = previous.UPSTREAM_FIELDS
SOURCE_STEP_ORDER = previous.SOURCE_STEP_ORDER
SOURCE_TRACE_FIELDS = previous.SOURCE_TRACE_FIELDS
CONSUMER_STEP_ORDER = previous.CONSUMER_STEP_ORDER
CONSUMER_TRACE_FIELDS = previous.CONSUMER_TRACE_FIELDS
REUSE_STEP_ORDER = (
    "r_history_main_fnv", "r_history_swa_fnv",
    "r_selection_position", "r_selection_visible", "r_selected_fnv",
    "r_selection_identity", "r_main_identity", "r_selected",
    "r_hidden_bf16", "r_current_kv_bf16",
)
REUSE_TRACE_FIELDS = (
    "r_rotated_q_bf16", "r_candidates_bf16", "r_indices",
    "r_attention_bf16", "r_inverse_bf16",
)
STEP_ORDER = SOURCE_STEP_ORDER + CONSUMER_STEP_ORDER + REUSE_STEP_ORDER
TRACE_FIELDS = (
    SOURCE_TRACE_FIELDS + CONSUMER_TRACE_FIELDS + REUSE_TRACE_FIELDS
)
RECORD_FIELDS = STEP_ORDER + TRACE_FIELDS
SCALAR_FIELDS = frozenset(previous.SCALAR_FIELDS) | frozenset((
    "r_selection_position", "r_selection_visible",
    "r_selection_identity", "r_main_identity",
))
HASH_FIELDS = frozenset(previous.HASH_FIELDS) | frozenset((
    "r_history_main_fnv", "r_history_swa_fnv", "r_selected_fnv",
))
FIELD_WIDTH = dict(previous.FIELD_WIDTH)
FIELD_WIDTH.update({
    "r_selected": 4, "r_hidden_bf16": 2, "r_current_kv_bf16": 2,
    "r_rotated_q_bf16": 2, "r_candidates_bf16": 2, "r_indices": 4,
    "r_attention_bf16": 2, "r_inverse_bf16": 2,
})
NAN_CLASS_FIELDS = frozenset(("r_hidden_bf16",))
HEADER_FIELDS = (
    "op", "source", "consumer", "reuse", "d", "r", "a", "l", "g", "o",
    "h", "i", "steps", "trace",
)
DESCRIPTOR_HEAD = HEADER_FIELDS

VALID_BF16 = previous.VALID_BF16
FP8_CODES = previous.FP8_CODES
E8M0_CODES = previous.E8M0_CODES
SINK_BITS = previous.SINK_BITS

_HEX = re.compile(r"[0-9a-f]*")
_DECIMAL = re.compile(r"0|[1-9][0-9]*")

ARTIFACTS = None
SERIAL = 0
_EXPECTATION_CACHE = {}


def _sha(data):
    return previous._sha(data)


def _private_write(path, data):
    """Create one artifact exclusively with owner-only permissions."""
    descriptor = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = None
            stream.write(data)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def configure(artifacts=None):
    global ARTIFACTS
    ARTIFACTS = None if artifacts is None else Path(artifacts)
    previous.configure(None)


def process(argv, *, payload=None, timeout=600, cwd="/tmp", env=None):
    """Run one child with the accepted seal and private raw artifacts."""
    global SERIAL
    SERIAL += 1
    started = time.time_ns()
    if isinstance(payload, (bytes, bytearray, str)):
        raw = payload if isinstance(payload, bytes) else str(payload).encode()
    else:
        raw = None if payload is None else json.dumps(payload).encode()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for name in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS"):
        environment.pop(name, None)
    if env:
        environment.update(env)
    timed_out = False
    launch_error = None
    available = {"stdout_bytes": 0, "stderr_bytes": 0}
    try:
        completed = subprocess.run(
            [str(item) for item in argv], input=raw, capture_output=True,
            cwd=cwd, env=environment, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        timed_out = True
        stdout = error.stdout or b""
        stderr = error.stderr or b""
        available = {"stdout_bytes": len(stdout),
                     "stderr_bytes": len(stderr)}
        completed = subprocess.CompletedProcess(argv, -1, stdout, stderr)
    except OSError as error:
        launch_error = f"{type(error).__name__}: {error}"
        completed = subprocess.CompletedProcess(
            argv, None, b"", launch_error.encode("utf-8", "replace"))
    stdin = b"" if raw is None else raw
    if ARTIFACTS is not None:
        prefix = ARTIFACTS / f"{SERIAL:04d}"
        _private_write(prefix.with_suffix(".stdout"), completed.stdout)
        _private_write(prefix.with_suffix(".stderr"), completed.stderr)
        if raw is not None:
            _private_write(prefix.with_suffix(".request"), raw)
        _private_write(
            prefix.with_suffix(".json"),
            (json.dumps({
                "argv": [str(item) for item in argv], "cwd": str(cwd),
                "start_ns": started, "end_ns": time.time_ns(),
                "returncode": completed.returncode, "timed_out": timed_out,
                "error": launch_error, "available_bytes": available,
                "stdin_bytes": len(stdin), "stdin_sha256": _sha(stdin),
                "stdout_sha256": _sha(completed.stdout),
                "stderr_sha256": _sha(completed.stderr),
                "environment": {name: environment.get(name) for name in
                                ("LD_PRELOAD", "ASAN_OPTIONS",
                                 "UBSAN_OPTIONS")}},
                indent=2) + "\n").encode())
    return {"argv": [str(item) for item in argv],
            "returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr,
            "stdin": stdin, "error": launch_error, "timed_out": timed_out,
            "available_bytes": available, "stdin_sha256": _sha(stdin),
            "stdout_sha256": _sha(completed.stdout),
            "stderr_sha256": _sha(completed.stderr)}


def _values(payload, width=2):
    return previous._values(payload, width)


def widened(payload):
    return previous.widened(payload)


def product(values):
    return previous.product(values)


def _shape(shape):
    return previous._shape(shape)


def _reuse_shape(shape):
    return tuple(_shape(shape)[:6])


def geometry(position):
    return previous.geometry(position)


def field_count(shape, position):
    return _field_counts(shape, position)


def payload_for(storage, dims, seed):
    return previous.payload_for(storage, dims, seed)


def raw_offsets(checkpoint, name):
    return previous.raw_offsets(checkpoint, name)


def layout(shape=MODEL_SHAPE):
    """Independent forty-nine-row layout derived from the accepted geometry."""
    base = previous.layout(shape)
    result = {name: base[name] for name in previous.TENSOR_ORDER}
    for source, reuse in zip(MAIN_SOURCE_ORDER, REUSE_ORDER):
        runtime, dims, storage, nbytes = base[source]
        result[reuse] = (runtime, tuple(dims), storage, nbytes)
    return {name: result[name] for name in TENSOR_ORDER}


def conversion_layout(shape=MODEL_SHAPE):
    return previous.conversion_layout(shape)


def _reuse_decoys(shape):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    width = q_rows // groups
    return (
        (f"{REUSE_PREFIX}.indexer.wq_b.weight", "F8_E4M3",
         (index_heads * index_dim, q_rank), 131),
        (f"{REUSE_PREFIX}.indexer.wq_b.scale", "F8_E8M0",
         (index_heads * index_dim // 32, q_rank // 32), 137),
        (f"{REUSE_PREFIX}.indexer.weights_proj.weight", "BF16",
         (index_heads, dim), 139),
        (f"{REUSE_PREFIX}.indexer.wk.weight", "BF16",
         (index_dim, head_dim), 149),
        (f"{REUSE_PREFIX}.indexer.k_norm.weight", "BF16", (index_dim,), 151),
        (f"{REUSE_PREFIX}.compressor.wkv.weight", "BF16",
         (head_dim, dim), 157),
        (f"{REUSE_PREFIX}.compressor.norm.weight", "BF16", (head_dim,), 163),
        (f"{REUSE_PREFIX}.compressor.wgate.weight", "BF16",
         (head_dim, dim), 167),
        (f"{REUSE_PREFIX}.wo_a.bf16", "BF16", (middle, width), 173),
        (f"layers.{REUSE_LAYER + 1}.attn.wq_a.weight", "F8_E4M3",
         (q_rank, dim), 179),
    )


def build_checkpoint(root, shape=SHAPE, mutate=None, truncate_name=None,
                     index_mutate=None, extras=(), alias_offsets=False,
                     sparse=False):
    """Write the forty-nine selected tensors plus the accepted local decoys."""
    independent = layout(shape)
    reuse_specs = tuple(
        (name, STORAGE[name], independent[name][1], SEED[name])
        for name in REUSE_ORDER)
    all_extras = list(reuse_specs) + list(_reuse_decoys(shape))
    present = {name for name, _, _, _ in all_extras}
    for name, storage, dims, seed in extras:
        if name not in present:
            all_extras.append((name, storage, dims, seed))
            present.add(name)
    return previous.build_checkpoint(
        root, shape=shape, mutate=mutate, truncate_name=truncate_name,
        index_mutate=index_mutate, extras=tuple(all_extras),
        alias_offsets=alias_offsets, sparse=sparse)


# --------------------------------------------------------------- input codec #
def source_tokens(steps, shape=SHAPE, offset=0):
    """Accepted P0058/P0059 source recipe, independent of later outputs."""
    return previous.tokens_for(steps, shape, offset)


def consumer_tokens(steps, shape=SHAPE):
    """Accepted P0059 consumer recipe, independent of the source sequence."""
    return previous.consumer_tokens(steps, shape)


def reuse_tokens(steps, shape=SHAPE):
    """New layer.25 artificial finite BF16 sequence, independent of both peers."""
    dim = _shape(shape)[0]
    rows = []
    for position in range(steps):
        row = []
        for index in range(dim):
            exponent = 120 + ((index * 7 + position * 13) % 7)
            fraction = (113 * index + 29 * position + 3) % 128
            sign = int((index * 3 + position * 7) % 11 == 0)
            row.append((sign << 15) | (exponent << 7) | fraction)
        rows.append(tuple(row))
    return tuple(rows)


tokens_for = source_tokens


def inputs_bytes(source, consumer, reuse, steps=None):
    """Frozen P60INP01: magic, u32 steps, u32 zero, interleaved three roles."""
    if steps is None:
        steps = len(source)
    if len(source) != steps or len(consumer) != steps or len(reuse) != steps:
        raise AssertionError("token count differs from steps")
    width = len(source[0]) if source else 0
    if any(len(row) != width for row in (*source, *consumer, *reuse)):
        raise AssertionError("token width differs between roles")
    header = MAGIC + int(steps).to_bytes(4, "little") + b"\0\0\0\0"
    body = bytearray()
    for source_row, consumer_row, reuse_row in zip(source, consumer, reuse):
        for row in (source_row, consumer_row, reuse_row):
            for code in row:
                body += int(code).to_bytes(2, "little")
    expected = 16 + steps * width * 6
    if len(header) + len(body) != expected:
        raise AssertionError("input stream length differs from protocol")
    return bytes(header) + bytes(body)


def write_inputs(path, source, consumer, reuse):
    data = inputs_bytes(source, consumer, reuse)
    Path(path).write_bytes(data)
    return {"path": str(Path(path).absolute()), "bytes": len(data),
            "sha256": _sha(data), "steps": len(source)}


# -------------------------------------------------------------- conversion #
def role_names(role):
    if role == "source":
        return previous.WOA, previous.WOA_SCALE
    if role == "consumer":
        return previous.CONSUMER_ORDER[6], previous.CONSUMER_ORDER[7]
    if role == "reuse":
        return REUSE_ORDER[6], REUSE_ORDER[7]
    raise AssertionError(f"unknown conversion role: {role}")


def convert_wo_a_bytes(truth, shape=SHAPE, role="source"):
    """Independent raw FP8 ``wo_a`` -> BF16 conversion through accepted dequant."""
    _, _, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    width = heads * head_dim // groups
    middle = groups * o_rank
    weight_name, scale_name = role_names(role)
    if weight_name not in truth or scale_name not in truth:
        raise AssertionError(f"unknown conversion role: {role}")
    weight = truth[weight_name]["payload"]
    scale = truth[scale_name]["payload"]
    scale_columns = width // 32
    converted = bytearray()
    for row in range(0, middle, 32):
        weight_raw = weight[row * width:(row + 32) * width]
        scale_raw = scale[(row // 32) * scale_columns:
                          (row // 32 + 1) * scale_columns]
        block = ref_dequant.dequantize_fp8_weights(
            ref_dequant.Tensor(tuple(weight_raw), (32, width)),
            ref_dequant.Tensor(tuple(scale_raw), (1, scale_columns)),
            output="bf16").data
        converted.extend(b"".join(value.to_bytes(2, "little") for value in block))
    return bytes(converted)


def write_converted_wo_a(path, truth, shape=SHAPE, role="source"):
    data = convert_wo_a_bytes(truth, shape, role)
    Path(path).write_bytes(data)
    return {"path": str(Path(path).absolute()), "bytes": len(data),
            "sha256": _sha(data), "role": role}


def conversion_expectation(truth, shape=SHAPE, role="source"):
    data = convert_wo_a_bytes(truth, shape, role)
    geometry_value = conversion_layout(shape)
    weight_name, scale_name = role_names(role)
    return {
        "role": role,
        "raw_weight_name": weight_name,
        "raw_scale_name": scale_name,
        "raw_weight_sha256": _sha(truth[weight_name]["payload"]),
        "raw_scale_sha256": _sha(truth[scale_name]["payload"]),
        "converted_sha256": _sha(data), "bytes": len(data),
        "elements": geometry_value["elements"], "pass": True, "data": data,
    }


# ------------------------------------------------------------- descriptor #
def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _head_line(op, shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
            f"consumer={CONSUMER_LAYER} reuse={REUSE_LAYER} d={dim} "
            f"r={q_rank} a={heads} l={head_dim} g={groups} o={o_rank} "
            f"h={index_heads} i={index_dim} steps={steps} trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, steps=STEPS, trace=0):
    """Frozen run descriptor: HEAD plus the forty-nine raw checkpoint rows."""
    lines = [_head_line("run", shape, steps, trace)]
    for name in TENSOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE, role="source"):
    """Frozen convert descriptor: HEAD plus that layer's two raw wo_a rows."""
    op = f"convert-{role}-woa"
    weight_name, scale_name = role_names(role)
    lines = [_head_line(op, shape, 1, 0)]
    for name in (weight_name, scale_name):
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], WIRE[name], row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_bytes(truth, shape=SHAPE, steps=STEPS, trace=0):
    text = build_descriptor(truth, shape, steps, trace)
    return text.encode(), text


def write_descriptor(path, text):
    target = Path(path).absolute()
    data = text.encode("utf-8")
    target.write_bytes(data)
    return {"path": str(target), "bytes": len(data), "sha256": _sha(data)}


# --------------------------------------------------------------- expectation #
def _fnv1a64(data):
    return previous._fnv1a64(data)


def _bytes_bf16(values):
    return previous._bytes_bf16(values)


def _bytes_u8(values):
    return previous._bytes_u8(values)


def _bytes_u32(values):
    return previous._bytes_u32(values)


def _field_counts(shape, position):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    del groups, o_rank, index_heads
    geo = geometry(position)
    return {
        "kv_main_packed": head_dim // 2,
        "kv_main_scales": head_dim // 16,
        "kv_index_packed": index_dim // 2,
        "kv_index_scales": index_dim // 32,
        "hidden_bf16": dim,
        "current_kv_bf16": head_dim,
        "selected": geo["selected_rows"],
        "candidate_blocks": geo["pool_blocks"],
        "c_hidden_bf16": dim,
        "c_current_kv_bf16": head_dim,
        "c_selected": geo["selected_rows"],
        "qr_bf16": q_rank,
        "rotated_q_bf16": heads * head_dim,
        "candidates_bf16": (geo["source_rows"] + geo["selected_rows"])
        * head_dim,
        "indices": geo["slots"],
        "attention_bf16": heads * head_dim,
        "inverse_bf16": heads * head_dim,
        "c_qr_bf16": q_rank,
        "c_rotated_q_bf16": heads * head_dim,
        "c_candidates_bf16": (geo["source_rows"] + geo["selected_rows"])
        * head_dim,
        "c_indices": geo["slots"],
        "c_attention_bf16": heads * head_dim,
        "c_inverse_bf16": heads * head_dim,
        "r_selected": geo["selected_rows"],
        "r_hidden_bf16": dim,
        "r_current_kv_bf16": head_dim,
        "r_rotated_q_bf16": heads * head_dim,
        "r_candidates_bf16": (geo["source_rows"] + geo["selected_rows"])
        * head_dim,
        "r_indices": geo["slots"],
        "r_attention_bf16": heads * head_dim,
        "r_inverse_bf16": heads * head_dim,
    }


def _fp8_names(weight_name, scale_name, n, k, truth):
    return FP8Matrix(n, k, tuple(truth[weight_name]["payload"]),
                     tuple(truth[scale_name]["payload"]))


def _reuse_attention_params(truth, shape):
    dim, q_rank, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    converted = _values(convert_wo_a_bytes(truth, shape, "reuse"))
    order = REUSE_ORDER
    return ref_reuse.Ratio1ReuseAttentionParams(
        wq_a=_fp8_names(order[0], order[1], q_rank, dim, truth),
        q_norm_weight_bf16=_values(truth[order[10]]["payload"]),
        wq_b=_fp8_names(order[2], order[3], q_rows, q_rank, truth),
        wkv=_fp8_names(order[4], order[5], head_dim, dim, truth),
        kv_norm_weight_bf16=_values(truth[order[11]]["payload"]),
        wo_a=Bf16GroupedMatrix(groups, o_rank, q_rows // groups, converted),
        wo_b=_fp8_names(order[8], order[9], dim, middle, truth),
        sink_bits=_values(truth[order[12]]["payload"], 4),
    )


def _cache_key(source, consumer, reuse, truth, shape):
    names = tuple(sorted(truth))
    digests = tuple((name, _sha(truth[name]["payload"])) for name in names)
    return (tuple(shape), tuple(tuple(row) for row in source),
            tuple(tuple(row) for row in consumer),
            tuple(tuple(row) for row in reuse), digests)


def _ensure_independent(name, rows):
    if len(rows) != len({tuple(row) for row in rows}):
        raise AssertionError(f"{name} input rows must be independent")


def reference_steps(source, consumer, reuse, truth, shape=SHAPE, cache=True):
    """One shared three-layer composition advanced only by each own current KV."""
    key = _cache_key(source, consumer, reuse, truth, shape) if cache else None
    if cache and key in _EXPECTATION_CACHE:
        return _EXPECTATION_CACHE[key]
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    if not source or len(source) != len(consumer) or len(source) != len(reuse):
        raise AssertionError("source, consumer and reuse must have equal steps")
    _ensure_independent("source", source)
    _ensure_independent("consumer", consumer)
    _ensure_independent("reuse", reuse)
    kv_params = ref_ratio1_kv.Ratio1KvParams(
        _values(truth[previous.CWKV]["payload"]),
        _values(truth[previous.CNORM]["payload"]),
        _values(truth[previous.IWK]["payload"]),
        _values(truth[previous.IKNORM]["payload"]))
    source_params = previous._source_attention_params(truth, shape)
    consumer_params = previous._consumer_attention_params(truth, shape)
    reuse_params = _reuse_attention_params(truth, shape)
    source_swa, consumer_swa, reuse_swa = [], [], []
    main_rows, index_rows, records = [], [], []
    for position, (source_token, consumer_token, reuse_token) in enumerate(
            zip(source, consumer, reuse)):
        if any(len(token) != dim
               for token in (source_token, consumer_token, reuse_token)):
            raise AssertionError("token width differs from D")
        upstream = ref_ratio1_kv._ratio1_kv(
            tuple(source_token), position, kv_params, dim=dim,
            head_dim=head_dim, index_head_dim=index_dim, observe=False)
        main_rows.append((tuple(upstream.main_packed),
                          tuple(upstream.main_scales)))
        index_rows.append((tuple(upstream.index_packed),
                           tuple(upstream.index_scales)))
        main_packed = tuple(value for row in main_rows for value in row[0])
        main_scales = tuple(value for row in main_rows for value in row[1])
        index_packed = tuple(value for row in index_rows for value in row[0])
        index_scales = tuple(value for row in index_rows for value in row[1])
        source_history = ref_attention.Ratio1AttentionHistory(
            tuple(source_swa), main_packed, main_scales,
            FullIndexerHistory(index_packed, index_scales))
        source_trace = ref_attention._ratio1_attention(
            tuple(source_token), position, source_history, source_params,
            shape=shape, trace=True)
        source_output = source_trace.output
        pool = source_output.selection.pool
        if pool.position != position or pool.visible_rows != position + 1:
            raise AssertionError("source formal pool metadata differs")
        consumer_history = ref_reindex_attention.ReindexAttentionHistory(
            tuple(consumer_swa), main_packed, main_scales,
            FullIndexerHistory(index_packed, index_scales))
        consumer_trace = ref_reindex_attention._reindex_attention(
            tuple(consumer_token), position, consumer_history, pool,
            consumer_params, shape=shape, trace=True)
        consumer_output = consumer_trace.output
        if (consumer_output.selection.position != position
                or consumer_output.selection.visible_rows != position + 1):
            raise AssertionError("consumer selection metadata differs")
        reuse_selection = ref_reuse.make_ratio1_reuse_selection(
            consumer_output)
        if (reuse_selection.position != consumer_output.selection.position
                or reuse_selection.visible_rows
                != consumer_output.selection.visible_rows
                or reuse_selection.selected
                != consumer_output.selection.selected):
            raise AssertionError("formal selection adaptation differs")
        reuse_history = ref_reuse.Ratio1ReuseAttentionHistory(
            tuple(reuse_swa), main_packed, main_scales)
        reuse_trace = ref_reuse._evaluate(
            tuple(reuse_token), position, reuse_history, reuse_selection,
            reuse_params, shape=_reuse_shape(shape), observe=True)
        reuse_output = reuse_trace.output
        geo = geometry(position)
        record = {
            "position": position, "n": geo["n"], "rows": geo["rows"],
            "selected_rows": geo["selected_rows"], "blocks": geo["blocks"],
            "pool_blocks": geo["pool_blocks"],
            "kv_position": geo["kv_position"],
            "history_main_fnv": _fnv1a64(
                _bytes_u8(main_packed) + _bytes_u8(main_scales)),
            "history_index_fnv": _fnv1a64(
                _bytes_u8(index_packed) + _bytes_u8(index_scales)),
            "history_swa_fnv": _fnv1a64(_bytes_bf16(source_swa)),
            "kv_main_packed": tuple(upstream.main_packed),
            "kv_main_scales": tuple(upstream.main_scales),
            "kv_index_packed": tuple(upstream.index_packed),
            "kv_index_scales": tuple(upstream.index_scales),
            "hidden_bf16": tuple(source_output.hidden_bf16),
            "current_kv_bf16": tuple(source_output.current_kv_bf16),
            "selected": tuple(value & 0xFFFFFFFF
                              for value in source_output.selection.selected),
            "pool_position": pool.position,
            "pool_visible": pool.visible_rows,
            "candidate_blocks": tuple(value & 0xFFFFFFFF
                                      for value in pool.blocks),
            "qr_bf16": tuple(source_trace.qr_bf16),
            "rotated_q_bf16": tuple(source_trace.rotated_q_bf16),
            "candidates_bf16": tuple(source_trace.candidates_bf16),
            "indices": tuple(value & 0xFFFFFFFF
                             for value in source_trace.indices),
            "attention_bf16": tuple(source_trace.attention_bf16),
            "inverse_bf16": tuple(source_trace.inverse_bf16),
            "c_history_main_fnv": _fnv1a64(
                _bytes_u8(main_packed) + _bytes_u8(main_scales)),
            "c_history_index_fnv": _fnv1a64(
                _bytes_u8(index_packed) + _bytes_u8(index_scales)),
            "c_history_swa_fnv": _fnv1a64(_bytes_bf16(consumer_swa)),
            "c_pool_position": pool.position,
            "c_pool_visible": pool.visible_rows,
            "c_pool_fnv": _fnv1a64(_bytes_u32(pool.blocks)),
            "c_hidden_bf16": tuple(consumer_output.hidden_bf16),
            "c_current_kv_bf16": tuple(consumer_output.current_kv_bf16),
            "c_selection_position": consumer_output.selection.position,
            "c_selection_visible": consumer_output.selection.visible_rows,
            "c_selected": tuple(value & 0xFFFFFFFF
                                for value in consumer_output.selection.selected),
            "c_qr_bf16": tuple(consumer_trace.qr_bf16),
            "c_rotated_q_bf16": tuple(consumer_trace.rotated_q_bf16),
            "c_candidates_bf16": tuple(consumer_trace.candidates_bf16),
            "c_indices": tuple(value & 0xFFFFFFFF
                               for value in consumer_trace.indices),
            "c_attention_bf16": tuple(consumer_trace.attention_bf16),
            "c_inverse_bf16": tuple(consumer_trace.inverse_bf16),
            "r_history_main_fnv": _fnv1a64(
                _bytes_u8(main_packed) + _bytes_u8(main_scales)),
            "r_history_swa_fnv": _fnv1a64(_bytes_bf16(reuse_swa)),
            "r_selection_position": reuse_selection.position,
            "r_selection_visible": reuse_selection.visible_rows,
            "r_selected_fnv": _fnv1a64(_bytes_u32(reuse_selection.selected)),
            "r_selection_identity": 1,
            "r_main_identity": 1,
            "r_selected": tuple(value & 0xFFFFFFFF
                                for value in reuse_selection.selected),
            "r_hidden_bf16": tuple(reuse_output.hidden_bf16),
            "r_current_kv_bf16": tuple(reuse_output.current_kv_bf16),
            "r_rotated_q_bf16": tuple(reuse_trace.rotated_q_bf16),
            "r_candidates_bf16": tuple(reuse_trace.candidates_bf16),
            "r_indices": tuple(value & 0xFFFFFFFF
                               for value in reuse_trace.indices),
            "r_attention_bf16": tuple(reuse_trace.attention_bf16),
            "r_inverse_bf16": tuple(reuse_trace.inverse_bf16),
        }
        counts = _field_counts(shape, position)
        for name in STEP_ORDER + TRACE_FIELDS:
            if name in SCALAR_FIELDS or name in HASH_FIELDS:
                continue
            if len(record[name]) != counts[name]:
                raise AssertionError(
                    f"{name} length {len(record[name])} != {counts[name]}")
        if record["n"] != geo["source_rows"]:
            raise AssertionError("local source prefix differs")
        for name in ("rows", "pool_visible", "c_pool_visible",
                     "c_selection_visible", "r_selection_visible"):
            if record[name] != position + 1:
                raise AssertionError(f"{name} differs")
        for name in ("pool_position", "c_pool_position",
                     "r_selection_position"):
            if record[name] != position:
                raise AssertionError(f"{name} differs")
        if tuple(record["c_selected"]) != tuple(sorted(set(record["c_selected"]))):
            raise AssertionError("consumer selected is not sorted unique")
        if tuple(record["r_selected"]) != tuple(sorted(set(record["r_selected"]))):
            raise AssertionError("reuse selected is not sorted unique")
        if any(value >= position + 1 or value < 0
               for value in record["c_selected"]):
            raise AssertionError("consumer selected is outside visible slots")
        if record["r_selected"] != record["c_selected"]:
            raise AssertionError("reuse selection did not borrow the formal one")
        if record["r_history_main_fnv"] != record["history_main_fnv"]:
            raise AssertionError("reuse did not borrow the shared main prefix")
        source_swa.extend(source_output.current_kv_bf16)
        consumer_swa.extend(consumer_output.current_kv_bf16)
        reuse_swa.extend(reuse_output.current_kv_bf16)
        for rows in (source_swa, consumer_swa, reuse_swa):
            keep = (WINDOW - 1) * head_dim
            if len(rows) > keep:
                del rows[:len(rows) - keep]
        records.append(record)
    if cache:
        _EXPECTATION_CACHE[key] = records
    return records


# ------------------------------------------------------------ wire decoding #
def _decimal(text, name):
    if _DECIMAL.fullmatch(text) is None:
        raise AssertionError(f"{name}: non-canonical decimal {text!r}")
    return int(text)


def _decode(value, name, count, context):
    """Decode one field with the local field-width table, not old globals."""
    if count == 0:
        if value:
            raise AssertionError(f"{context}.{name}: expected empty list")
        return ()
    tokens = value.split(" ")
    digits = FIELD_WIDTH[name] * 2
    if len(tokens) != count:
        raise AssertionError(
            f"{context}.{name}: expected {count} values, got {len(tokens)}")
    if any(len(token) != digits or _HEX.fullmatch(token) is None
           for token in tokens):
        raise AssertionError(f"{context}.{name}: wrong width or encoding")
    return tuple(int(token, 16) for token in tokens)


def _pairs(tokens, names, context):
    return previous._pairs(tokens, names, context)


def _segments(tokens, names, context):
    """Decode scalar ``name=value`` and payload ``name <hex>`` segments."""
    if len(tokens) != len(names):
        raise AssertionError(f"{context}: field count {len(tokens)}")
    fields = {}
    for token, name in zip(tokens, names):
        if "=" in token:
            observed, value = token.split("=", 1)
            if observed != name:
                raise AssertionError(f"{context}: field order at {name}")
            if name in fields:
                raise AssertionError(f"{context}: duplicate {name}")
            fields[name] = value
        else:
            observed, value = token.split(" ", 1)
            if observed != name:
                raise AssertionError(f"{context}: field order at {name}")
            if name in fields:
                raise AssertionError(f"{context}: duplicate {name}")
            fields[name] = value
    return fields


def _header(text, steps, trace, shape):
    words = text.split(" ")
    if len(words) != 16 or words[:2] != [PROTOCOL, "response"]:
        raise AssertionError(f"bad response header: {text!r}")
    fields = _pairs(words[2:], HEADER_FIELDS, "header")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    wanted = {
        "op": "run", "source": SOURCE_LAYER, "consumer": CONSUMER_LAYER,
        "reuse": REUSE_LAYER, "d": dim, "r": q_rank, "a": heads,
        "l": head_dim, "g": groups, "o": o_rank, "h": index_heads,
        "i": index_dim, "steps": steps, "trace": int(trace),
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "source": SOURCE_LAYER,
            "consumer": CONSUMER_LAYER, "reuse": REUSE_LAYER,
            "trace": int(trace)}


def parse_response(text, truth=None, steps=STEPS, trace=0, test_shape=False,
                   shape=SHAPE):
    """Parse the frozen response with local code; never call the tool parser."""
    del truth, test_shape
    if not text.endswith("\n") or text.endswith("\n\n") or "\r" in text:
        raise AssertionError("response must end with exactly one LF")
    lines = text[:-1].split("\n")
    if any(not line or line != line.strip() for line in lines):
        raise AssertionError("response has an empty or padded line")
    if len(lines) != steps + 1:
        raise AssertionError(
            f"response line count {len(lines)} != {steps + 1}")
    header = _header(lines[0], steps, trace, shape)
    names = list(STEP_ORDER) + (list(TRACE_FIELDS) if trace else [])
    records = []
    for position in range(steps):
        line = lines[position + 1]
        parts = line.split(" ; ")
        words = parts[0].split(" ")
        if len(words) != 3 or words[:2] != [PROTOCOL, "step"]:
            raise AssertionError(f"bad step line: {line!r}")
        if _decimal(words[2], "step") != position:
            raise AssertionError(f"step {position}: step number mismatch")
        fields = _pairs(parts[1:], names, f"step{position}")
        counts = _field_counts(shape, position)
        geo = geometry(position)
        record = {"position": position}
        for name in META_FIELDS:
            value = fields[name]
            if name in HASH_FIELDS:
                if len(value) != 16 or _HEX.fullmatch(value) is None:
                    raise AssertionError(f"step {position}: {name} encoding")
                record[name] = value
            else:
                record[name] = _decimal(value, name)
        expected_meta = {
            "n": geo["n"], "rows": geo["rows"],
            "selected_rows": geo["selected_rows"], "blocks": geo["blocks"],
            "pool_blocks": geo["pool_blocks"], "kv_position": position,
        }
        for name, expected in expected_meta.items():
            if record[name] != expected:
                raise AssertionError(f"step {position}: {name} mismatch")
        for name in UPSTREAM_FIELDS + (
                "hidden_bf16", "current_kv_bf16", "selected",
                "candidate_blocks"):
            record[name] = _decode(fields[name], name, counts[name],
                                   f"step{position}")
        record["pool_position"] = _decimal(fields["pool_position"],
                                           "pool_position")
        record["pool_visible"] = _decimal(fields["pool_visible"],
                                          "pool_visible")
        if record["pool_position"] != position:
            raise AssertionError(f"step {position}: pool position differs")
        if record["pool_visible"] != position + 1:
            raise AssertionError(f"step {position}: pool visible differs")
        for name in CONSUMER_STEP_ORDER:
            value = fields[name]
            if name in HASH_FIELDS:
                if len(value) != 16 or _HEX.fullmatch(value) is None:
                    raise AssertionError(f"step {position}: {name} encoding")
                record[name] = value
            elif name in SCALAR_FIELDS:
                record[name] = _decimal(value, name)
            else:
                record[name] = _decode(value, name, counts[name],
                                       f"step{position}")
        if record["c_pool_position"] != position:
            raise AssertionError(f"step {position}: c_pool_position differs")
        if record["c_pool_visible"] != position + 1:
            raise AssertionError(f"step {position}: c_pool_visible differs")
        if record["c_selection_position"] != position:
            raise AssertionError(
                f"step {position}: c_selection_position differs")
        if record["c_selection_visible"] != position + 1:
            raise AssertionError(
                f"step {position}: c_selection_visible differs")
        if tuple(record["c_selected"]) != tuple(sorted(set(
                record["c_selected"]))):
            raise AssertionError(f"step {position}: c_selected not sorted")
        if any(value >= position + 1 for value in record["c_selected"]):
            raise AssertionError(f"step {position}: c_selected out of range")
        for name in REUSE_STEP_ORDER:
            value = fields[name]
            if name in HASH_FIELDS:
                if len(value) != 16 or _HEX.fullmatch(value) is None:
                    raise AssertionError(f"step {position}: {name} encoding")
                record[name] = value
            elif name in SCALAR_FIELDS:
                record[name] = _decimal(value, name)
            else:
                record[name] = _decode(value, name, counts[name],
                                       f"step{position}")
        if record["r_selection_position"] != position:
            raise AssertionError(
                f"step {position}: r_selection_position differs")
        if record["r_selection_visible"] != position + 1:
            raise AssertionError(
                f"step {position}: r_selection_visible differs")
        if record["r_selection_identity"] != 1:
            raise AssertionError(
                f"step {position}: selection identity differs")
        if record["r_main_identity"] != 1:
            raise AssertionError(f"step {position}: main identity differs")
        if tuple(record["r_selected"]) != tuple(sorted(set(
                record["r_selected"]))):
            raise AssertionError(f"step {position}: r_selected not sorted")
        if any(value >= position + 1 for value in record["r_selected"]):
            raise AssertionError(f"step {position}: r_selected out of range")
        if tuple(record["r_selected"]) != tuple(record["c_selected"]):
            raise AssertionError(
                f"step {position}: reuse selection differs from consumer")
        if record["r_history_main_fnv"] != record["history_main_fnv"]:
            raise AssertionError(
                f"step {position}: reuse shared main prefix differs")
        if trace:
            for name in TRACE_FIELDS:
                record[name] = _decode(fields[name], name, counts[name],
                                       f"step{position}")
        records.append(record)
    return {"header": header, "steps": records}


def _is_nan_bf16(value):
    return (value & 0x7FFF) > 0x7F80


def _is_inf_bf16(value):
    return (value & 0x7FFF) == 0x7F80


def _valid_bits(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value < (1 << (8 * FIELD_WIDTH[name]))


def _same(name, left, right):
    if left == right:
        return True
    if name in NAN_CLASS_FIELDS:
        return _is_nan_bf16(left) and _is_nan_bf16(right)
    return False


def compare_records(parsed, expected, trace=0, shape=SHAPE):
    """Compare all formal products and trace seams.

    Only the final layer.25 ``r_hidden_bf16`` product applies the existing NaN
    class rule.  Every upstream product, local current KV row, shared history
    row, selection and trace seam remains finite and bit-exact.
    """
    records = parsed["steps"] if isinstance(parsed, dict) else parsed
    if len(records) != len(expected):
        raise AssertionError("comparison step count mismatch")
    total, fields = 0, {}
    for got, want in zip(records, expected):
        if got["position"] != want["position"]:
            raise AssertionError("position differs")
        stage = {}
        names = list(STEP_ORDER)
        if trace:
            names += list(TRACE_FIELDS)
        for name in names:
            if isinstance(want[name], (list, tuple)):
                if (len(got[name]) != len(want[name])
                        or not all(_valid_bits(name, value)
                                   for value in (*got[name], *want[name]))):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                if name not in NAN_CLASS_FIELDS:
                    for value in (*got[name], *want[name]):
                        if FIELD_WIDTH[name] == 2 and (
                                _is_nan_bf16(value) or _is_inf_bf16(value)):
                            raise AssertionError(
                                f"step {want['position']}.{name} is not finite")
                if not all(_same(name, left, right)
                           for left, right in zip(got[name], want[name])):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                elements = len(want[name])
            else:
                if str(got[name]) != str(want[name]):
                    raise AssertionError(
                        f"step {want['position']}.{name} differs")
                elements = 1
            stage[name] = {"elements": elements, "equal": True}
        total += sum(item["elements"] for item in stage.values())
        fields[str(want["position"])] = stage
    return total, fields


# --------------------------------------------------------------- harness #
RecordingResult = previous.RecordingResult


def _file_info(path):
    return previous._file_info(path)


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None):
    failures = {test.id() for test, _ in result.failures}
    errors = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errors or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failures or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    passed = sum(1 for item in tests if item["status"] == "pass")
    success = (not result.failures and not result.errors and not result.skipped
               and all(item["status"] == "pass" for item in tests))
    return {
        "marker": marker, "cases": len(tests), "passed": passed,
        "success": bool(success), "failures": len(result.failures),
        "errors": len(result.errors), "skipped": len(result.skipped),
        "tests": tests,
        "executables": [_file_info(path) for path in executables],
        "artifacts": None if artifacts is None else {
            "path": str(artifacts), "files": sorted(
                item.name for item in artifacts.iterdir() if item.is_file())
            if artifacts.is_dir() else []},
        "sources": {
            "test": _file_info(script), "tool": _file_info(tool),
            "executor_source": _file_info(exec_source),
            "reference": [_file_info(path) for path in (
                ROOT / "ref" / "ratio1_reuse_attention.py",
                ROOT / "ref" / "reindex_attention.py",
                ROOT / "ref" / "ratio1_attention.py",
                ROOT / "ref" / "ratio1_kv.py",
                ROOT / "ref" / "reindex_indexer.py",
                ROOT / "ref" / "candidate_indexer.py",
                ROOT / "ref" / "dequant.py",
                ROOT / "ref" / "fp8_linear.py",
                ROOT / "ref" / "bf16_grouped_linear.py",
                ROOT / "ref" / "full_indexer.py",
                ROOT / "ref" / "rope.py")],
        },
    }


__all__ = (
    "ARTIFACTS", "BLOCK_SIZE", "CONSUMER_LAYER", "CONSUMER_MAIN_ORDER",
    "CONSUMER_ORDER", "CONSUMER_PREFIX", "CONSUMER_RETRIEVAL_ORDER",
    "CONSUMER_STEP_ORDER", "CONSUMER_TRACE_FIELDS", "DESCRIPTOR_HEAD",
    "DTYPE_TOKEN", "ELEMENT_BYTES", "FIELD_WIDTH", "FP8_CODES",
    "HASH_FIELDS", "HEADER_FIELDS", "LAYER", "LAYER_ORDERS", "MAGIC",
    "MAIN_SOURCE_ORDER", "MAX_STEPS", "META_FIELDS", "MIN_STEPS",
    "MODEL_SHAPE", "NAN_CLASS_FIELDS", "PLAN", "PROTOCOL", "RECORD_FIELDS",
    "REUSE_DECOY_NAMES", "REUSE_LAYER", "REUSE_ORDER", "REUSE_PREFIX",
    "REUSE_STEP_ORDER", "REUSE_TRACE_FIELDS", "ROLES", "SCALAR_FIELDS",
    "SEED", "SHAPE", "SHORT", "SHORT_ORDER", "SHORT_TO_NAME", "SMALL_SHAPES",
    "SOURCE_LAYER", "SOURCE_MAIN_ORDER", "SOURCE_ORDER", "SOURCE_PREFIX",
    "SOURCE_RETRIEVAL_ORDER", "SOURCE_STEP_ORDER", "SOURCE_TRACE_FIELDS",
    "SOURCE_UPSTREAM_ORDER", "STEP_ORDER", "STORAGE", "STEPS", "TOPK",
    "TOPK_BLOCKS", "TRACE_FIELDS", "TENSOR_ORDER", "UPSTREAM_FIELDS",
    "VALID_BF16", "WIDE_SHAPE", "WINDOW", "WIRE",
    "build_checkpoint", "build_descriptor", "compare_records", "configure",
    "consumer_tokens", "conversion_descriptor", "conversion_expectation",
    "conversion_layout", "convert_wo_a_bytes", "descriptor_bytes",
    "field_count", "geometry", "inputs_bytes", "layout", "parse_response",
    "payload_for", "process", "product", "raw_offsets", "reference_steps",
    "role_names", "reuse_tokens", "source_tokens", "summarize", "tokens_for",
    "widened", "write_converted_wo_a", "write_descriptor", "write_inputs",
    "_sha", "_shape", "_values",
)
