#!/usr/bin/env python3
"""P0066 independent fixture for the ratio-1 Reuse residual sublayer.

The accepted P0059/P0061 layer.20 raw twenty, the P0063 source prefix and the
P0064 HC/norm encoding are reused only as material.  This module owns the new
layer.21 surface:

* a 37-row synthetic snapshot (layer.20 source twenty, layer.21 Reuse thirteen,
  layer.21 ``hc_attn_{fn,scale,base}`` and ``attn_norm``);
* the ``P66SEQ01`` artificial stream, one source row plus one residual/pre pair
  per position;
* the strict response grammar shared by ordinary and trace executors;
* one expectation composed only from the reviewed ``ref/ratio1_attention_
  runtime`` source runtime and the new ``ref/ratio1_reuse_attention_sublayer``
  core.  Each runtime keeps its own canonical empty state and advances only
  through returned formal state.

No tool binding selector, oracle, parser or report is used as truth.
"""

import io
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_reindex_attention_fixture as base  # noqa: E402
import ratio1_attention_sublayer_ckpt_fixture as hc_fixture  # noqa: E402
import reindex_attention_runtime_ckpt_fixture as full_fixture  # noqa: E402
from ref import dequant as ref_dequant  # noqa: E402
from ref import ratio1_reuse_attention as ref_reuse  # noqa: E402
from ref import ratio1_reuse_attention_runtime as ref_runtime  # noqa: E402
from ref import ratio1_reuse_attention_sublayer as ref_sublayer  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.mhc import HcParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

PLAN = "P0066"
PROGRAM = "ratio1_reuse_attention_sublayer_ckpt_exec"
PROTOCOL = "p0066-ratio1-reuse-attention-sublayer-ckpt-v1"
MAGIC = b"P66SEQ01"
SOURCE_LAYER = 20
REUSE_LAYER = 21
LAYER = SOURCE_LAYER

H = 4
MODEL_SHAPE = base.MODEL_SHAPE
SHAPE = base.SHAPE
WIDE_SHAPE = base.WIDE_SHAPE
SMALL_SHAPES = (SHAPE, WIDE_SHAPE)
STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
WINDOW = base.WINDOW
TOPK = base.TOPK
BLOCK_SIZE = base.BLOCK_SIZE
TOPK_BLOCKS = base.TOPK_BLOCKS

SOURCE_ORDER = base.SOURCE_ORDER
MAIN_SOURCE_ORDER = base.SOURCE_ORDER[:13]
REUSE_ORDER = tuple(
    name.replace(f"layers.{SOURCE_LAYER}.", f"layers.{REUSE_LAYER}.", 1)
    for name in MAIN_SOURCE_ORDER
)
HC_PREFIX = f"layers.{REUSE_LAYER}.hc_attn"
HC_FN = f"{HC_PREFIX}_fn"
HC_SCALE = f"{HC_PREFIX}_scale"
HC_BASE = f"{HC_PREFIX}_base"
NORM = f"layers.{REUSE_LAYER}.attn_norm.weight"
EXTRA_ORDER = (HC_FN, HC_SCALE, HC_BASE, NORM)

DESCRIPTOR_ORDER = SOURCE_ORDER + REUSE_ORDER + EXTRA_ORDER
TENSOR_ORDER = DESCRIPTOR_ORDER

SHORT = dict(base.SHORT)
for _source, _reuse in zip(MAIN_SOURCE_ORDER, REUSE_ORDER):
    SHORT[_reuse] = "reuse_" + base.SHORT[_source]
SHORT.update({HC_FN: "hc_fn", HC_SCALE: "hc_scale", HC_BASE: "hc_base",
              NORM: "attn_norm"})
SHORT_ORDER = tuple(SHORT[name] for name in DESCRIPTOR_ORDER)
SHORT_TO_NAME = {SHORT[name]: name for name in DESCRIPTOR_ORDER}

STORAGE = dict(base.STORAGE)
WIRE = dict(base.WIRE)
for _source, _reuse in zip(MAIN_SOURCE_ORDER, REUSE_ORDER):
    STORAGE[_reuse] = base.STORAGE[_source]
    WIRE[_reuse] = base.WIRE[_source]
STORAGE.update({HC_FN: "F32", HC_SCALE: "F32",
                HC_BASE: "F32", NORM: "BF16"})
WIRE.update({HC_FN: "f32", HC_SCALE: "f32",
             HC_BASE: "f32", NORM: "bf16"})
ELEMENT_BYTES = base.ELEMENT_BYTES
DTYPE_TOKEN = base.DTYPE_TOKEN
WOA, WOA_SCALE = base.WOA, base.WOA_SCALE
REUSE_WOA, REUSE_WOA_SCALE = REUSE_ORDER[6], REUSE_ORDER[7]
CONVERTED_SOURCE = "converted-source-wo-a"
CONVERTED_REUSE = "converted-reuse-wo-a"

_SEED = {name: 101 + 53 * index for index, name in enumerate(SOURCE_ORDER)}
for _index, _name in enumerate(REUSE_ORDER):
    _SEED[_name] = 2201 + 73 * _index

STATE_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales",
                "swa_bf16")
FORMAL_FIELDS = ("hidden_bf16", "current_kv_bf16", "selected",
                 "candidate_blocks")
REUSE_STATE_FIELDS = ("r_swa_bf16",)
REUSE_FORMAL_FIELDS = ("r_residual_bf16", "r_next_pre_bits",
                       "r_current_kv_bf16", "r_selected")
TRACE_FIELDS = ("collapsed_bf16", "normalized_bf16",
                "attention_hidden_bf16")
STEP_META = ("next", "pool_position", "pool_visible", "r_next",
             "r_selection_position", "r_selection_visible")
STEP_ORDER = (STEP_META + STATE_FIELDS + FORMAL_FIELDS + REUSE_STATE_FIELDS
              + REUSE_FORMAL_FIELDS)
HEADER_FIELDS = ("op", "source", "reuse", "d", "r", "a", "l", "g", "o", "h",
                 "i", "steps", "trace")
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4, "r_next": 4,
    "r_selection_position": 4, "r_selection_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1,
    "index_scales": 1, "swa_bf16": 2,
    "hidden_bf16": 2, "current_kv_bf16": 2, "selected": 4,
    "candidate_blocks": 4,
    "r_swa_bf16": 2, "r_residual_bf16": 2, "r_next_pre_bits": 4,
    "r_current_kv_bf16": 2, "r_selected": 4,
    "collapsed_bf16": 2, "normalized_bf16": 2,
    "attention_hidden_bf16": 2,
}

# Explicit non-default artificial pre; every step uses the same FP32 bits.
INCOMING_PRE_BITS = hc_fixture.INCOMING_PRE_BITS

_DEFAULT_DTYPES = {"hc_fn": "F32", "hc_scale": "F32",
                   "hc_base": "F32", "attn_norm": "BF16"}
_NAME_TO_KEY = {HC_FN: "hc_fn", HC_SCALE: "hc_scale",
                HC_BASE: "hc_base", NORM: "attn_norm"}

_product = base._product
_shape = base._shape
_sha = base._sha
_values = base._values
geometry = base.geometry
raw_offsets = base.raw_offsets
conversion_layout = base.conversion_layout
primary_file_mode = hc_fixture.primary_file_mode
configure = base.configure
process = base.process


def _dtype_map(dtypes=None):
    result = dict(_DEFAULT_DTYPES)
    for key, value in (dtypes or {}).items():
        short = _NAME_TO_KEY.get(key, key)
        if short not in _DEFAULT_DTYPES:
            raise AssertionError(f"unknown dtype key {key!r}")
        if value not in ("F32", "BF16"):
            raise AssertionError(f"unsupported new tensor dtype {value!r}")
        result[short] = value
    return result


def _new_dims(name, dim):
    if name == HC_FN:
        return (hc_fixture.MIX, H * dim)
    if name == HC_SCALE:
        return (3,)
    if name == HC_BASE:
        return (hc_fixture.MIX,)
    if name == NORM:
        return (dim,)
    raise AssertionError(f"no independent shape for {name}")


def _new_payload(name, dtype, dims):
    """Reuse the accepted P0064 HC/norm byte recipe under the layer.21 name."""
    old_name = {HC_FN: hc_fixture.HC_FN, HC_SCALE: hc_fixture.HC_SCALE,
                HC_BASE: hc_fixture.HC_BASE, NORM: hc_fixture.NORM}[name]
    return hc_fixture._new_payload(old_name, dtype, dims)


def layout(shape=SHAPE, hc_dtypes=None):
    """Independent 37-row snapshot layout, including actual HC storage."""
    shape = _shape(shape)
    dtypes = _dtype_map(hc_dtypes)
    dim = shape[0]
    source = base.layout(shape)
    result = {name: source[name] for name in SOURCE_ORDER}
    for name in REUSE_ORDER:
        counterpart = SOURCE_ORDER[REUSE_ORDER.index(name)]
        runtime, dims, storage, nbytes = source[counterpart]
        result[name] = (runtime, tuple(dims), storage, nbytes)
    for name in EXTRA_ORDER:
        storage = dtypes[_NAME_TO_KEY[name]]
        dims = _new_dims(name, dim)
        runtime = "bfloat16" if name == NORM else "float32"
        result[name] = (
            runtime, dims, storage, _product(dims) * ELEMENT_BYTES[storage])
    return {name: result[name] for name in DESCRIPTOR_ORDER}


def build_checkpoint(root, shape=SHAPE, hc_dtypes=None, mutate=None,
                     truncate_name=None, index_mutate=None, extras=(),
                     alias_offsets=False, sparse=False):
    """Write the 37 selected tensors plus accepted local decoys."""
    shape = _shape(shape)
    dtypes = _dtype_map(hc_dtypes)
    dim = shape[0]

    def inject(entries):
        for name in EXTRA_ORDER:
            dtype = dtypes[_NAME_TO_KEY[name]]
            dims = _new_dims(name, dim)
            entries[name] = {"dtype": dtype, "shape": dims,
                             "payload": _new_payload(name, dtype, dims)}
        return entries if mutate is None else mutate(entries)

    reuse_specs = tuple(
        (name, STORAGE[name], layout(shape)[name][1], _SEED[name])
        for name in REUSE_ORDER)
    all_extras = tuple(reuse_specs) + tuple(extras)
    checkpoint, reference, truth = base.build_checkpoint(
        root, shape=shape, mutate=inject, truncate_name=truncate_name,
        index_mutate=index_mutate, extras=all_extras,
        alias_offsets=alias_offsets, sparse=sparse)
    hc_fixture._rewrite_config(checkpoint, reference)
    return checkpoint, reference, truth


# --------------------------------------------------------------- parameters #
def _decode_stored(payload, dtype):
    width = 4 if dtype == "F32" else 2
    values = _values(payload, width)
    if dtype == "BF16":
        return tuple(value << 16 for value in values)
    if dtype == "F32":
        return values
    raise AssertionError(f"unsupported header dtype {dtype!r}")


def _fp8(name, scale_name, rows, columns, truth):
    return FP8Matrix(rows, columns, tuple(truth[name]["payload"]),
                     tuple(truth[scale_name]["payload"]))


def convert_wo_a_bytes(truth, shape=SHAPE, role="source"):
    """Independent raw FP8 ``wo_a`` -> BF16 conversion for either layer."""
    _, _, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    width = heads * head_dim // groups
    middle = groups * o_rank
    if role == "source":
        weight_name, scale_name = WOA, WOA_SCALE
    elif role == "reuse":
        weight_name, scale_name = REUSE_WOA, REUSE_WOA_SCALE
    else:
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
        converted.extend(b"".join(value.to_bytes(2, "little")
                                  for value in block))
    return bytes(converted)


def write_converted_wo_a(path, truth, shape=SHAPE, role="source"):
    record = _write_exclusive(path, convert_wo_a_bytes(truth, shape, role))
    record["role"] = role
    return record


def reuse_params(truth, shape=SHAPE):
    dim, q_rank, heads, head_dim, groups, o_rank, _, _ = _shape(shape)
    q_rows = heads * head_dim
    middle = groups * o_rank
    order = REUSE_ORDER
    converted = _values(convert_wo_a_bytes(truth, shape, "reuse"))
    return ref_reuse.Ratio1ReuseAttentionParams(
        wq_a=_fp8(order[0], order[1], q_rank, dim, truth),
        q_norm_weight_bf16=_values(truth[order[10]]["payload"]),
        wq_b=_fp8(order[2], order[3], q_rows, q_rank, truth),
        wkv=_fp8(order[4], order[5], head_dim, dim, truth),
        kv_norm_weight_bf16=_values(truth[order[11]]["payload"]),
        wo_a=Bf16GroupedMatrix(groups, o_rank, q_rows // groups, converted),
        wo_b=_fp8(order[8], order[9], dim, middle, truth),
        sink_bits=_values(truth[order[12]]["payload"], 4),
    )


def params(truth, shape=SHAPE):
    """Build the reviewed sublayer parameters from frozen checkpoint bytes."""
    shape = _shape(shape)
    dim = shape[0]
    if truth[NORM]["dtype"] != "BF16":
        raise AssertionError("attn_norm must be stored as BF16")
    fn = _decode_stored(truth[HC_FN]["payload"], truth[HC_FN]["dtype"])
    scale = _decode_stored(truth[HC_SCALE]["payload"],
                           truth[HC_SCALE]["dtype"])
    hc_base = _decode_stored(truth[HC_BASE]["payload"],
                             truth[HC_BASE]["dtype"])
    norm = tuple(_values(truth[NORM]["payload"], 2))
    if len(fn) != hc_fixture.MIX * H * dim:
        raise AssertionError("hc_attn_fn element count differs from shape")
    if len(scale) != 3 or len(hc_base) != hc_fixture.MIX:
        raise AssertionError("hc scale/base element count differs from shape")
    if len(norm) != dim:
        raise AssertionError("attn_norm element count differs from D")
    return ref_sublayer.Ratio1ReuseAttentionSublayerParams(
        HcParams(dim, fn, scale, hc_base), norm,
        reuse_params(truth, shape))


def source_params(truth, shape=SHAPE):
    return full_fixture.full_params(truth, shape)


def full_empty_state():
    return full_fixture.ref_full_runtime.Ratio1AttentionRuntimeState(
        0, (), (), (), (), ())


def empty_state(shape=SHAPE):
    """Canonical ``p=0`` Reuse state with an empty local window."""
    _ = _shape(shape)
    return ref_runtime.Ratio1ReuseAttentionRuntimeState(0, ())


# ------------------------------------------------------------------- inputs #
def residual_row(position, shape=SHAPE):
    """P0064-style artificial finite residual, distinct for each position."""
    return hc_fixture.residual_row(position, shape)


def input_rows(steps, shape=SHAPE):
    """One independent source row, residual and non-default pre per step."""
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise AssertionError(
            f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    shape = _shape(shape)
    source_rows = base.tokens_for(steps, shape)
    rows = []
    for position, source_row in enumerate(source_rows):
        residual = residual_row(position, shape)
        if len(source_row) != shape[0] or len(residual) != H * shape[0]:
            raise AssertionError("source or residual length differs")
        if any((code & 0x7F80) == 0x7F80 for code in (*source_row, *residual)):
            raise AssertionError("artificial rows must be finite BF16")
        rows.append({"position": position, "source_bf16": source_row,
                     "residual_bf16": residual,
                     "incoming_pre_bits": INCOMING_PRE_BITS})
    if len({tuple(row["source_bf16"]) for row in rows}) != len(rows):
        raise AssertionError("source rows must be independent")
    if len({tuple(row["residual_bf16"]) for row in rows}) != len(rows):
        raise AssertionError("residual rows must be independent")
    return tuple(rows)


def sequence_payload(rows, shape=SHAPE):
    """P66SEQ01: magic, u32 steps, u32 zero, then source/residual/pre."""
    dim = _shape(shape)[0]
    for row in rows:
        if (len(row["source_bf16"]) != dim
                or len(row["residual_bf16"]) != H * dim
                or len(row["incoming_pre_bits"]) != H):
            raise AssertionError("step material length differs from D/H*D/H")
    header = MAGIC + len(rows).to_bytes(4, "little") + b"\0\0\0\0"
    body = bytearray()
    for row in rows:
        for code in row["source_bf16"]:
            body.extend(int(code).to_bytes(2, "little"))
        for code in row["residual_bf16"]:
            body.extend(int(code).to_bytes(2, "little"))
        for code in row["incoming_pre_bits"]:
            body.extend(int(code).to_bytes(4, "little"))
    return header + bytes(body)


def _write_exclusive(path, data):
    target = Path(path).absolute()
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with io.FileIO(descriptor, "wb", closefd=True) as output:
            output.write(data)
            output.flush()
    except BaseException:
        try:
            os.unlink(target)
        except OSError:
            pass
        raise
    return {"path": str(target), "bytes": len(data), "sha256": _sha(data)}


def write_sequence(path, rows, shape=SHAPE):
    record = _write_exclusive(path, sequence_payload(rows, shape))
    record["steps"] = len(rows)
    return record


def write_inputs(path, rows, shape=SHAPE):
    return write_sequence(path, rows, shape)


def write_descriptor(path, text):
    return _write_exclusive(path, text.encode("utf-8"))


# --------------------------------------------------------------- descriptor #
def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _head_line(op, shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} source={SOURCE_LAYER} "
            f"reuse={REUSE_LAYER} d={dim} r={q_rank} a={heads} "
            f"l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def _wire_for(name, row):
    dtype = row["dtype"]
    if name in EXTRA_ORDER:
        if name == NORM:
            if dtype != "BF16":
                raise AssertionError("attn_norm must be BF16")
        elif dtype not in ("F32", "BF16"):
            raise AssertionError("HC tensors must be F32 or BF16")
    elif dtype != STORAGE[name]:
        raise AssertionError(f"{name} storage drifted from its fixed dtype")
    return DTYPE_TOKEN[dtype]


def build_descriptor(truth, shape=SHAPE, steps=STEPS, trace=0):
    """Run descriptor: head plus the 37 fixed raw checkpoint rows."""
    lines = [_head_line("run", shape, steps, trace)]
    for name in DESCRIPTOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], _wire_for(name, row), row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE, role="source"):
    """Convert descriptor: head, two raw wo_a rows and the output path."""
    if role not in ("source", "reuse"):
        raise AssertionError(f"unknown conversion role: {role}")
    op = f"convert-{role}-woa"
    weight_name, scale_name = ((WOA, WOA_SCALE) if role == "source"
                               else (REUSE_WOA, REUSE_WOA_SCALE))
    lines = [_head_line(op, shape, 1, 0)]
    for name, key in ((weight_name, SHORT[WOA]),
                      (scale_name, SHORT[WOA_SCALE])):
        row = truth[name]
        lines.append(_row_line(
            key, _wire_for(name, row), row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_text(truth, shape=SHAPE, steps=STEPS, trace=0):
    return build_descriptor(truth, shape, steps, trace)


# -------------------------------------------------------------- expectation #
def field_count(shape, position):
    """Expected wire elements for one committed source/Reuse step."""
    dim, _, _, head_dim, _, _, _, index_dim = _shape(shape)
    geo = geometry(position)
    rows = position + 1
    return {
        "next": 1, "pool_position": 1, "pool_visible": 1, "r_next": 1,
        "r_selection_position": 1, "r_selection_visible": 1,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": min(position + 1, WINDOW - 1) * head_dim,
        "hidden_bf16": dim,
        "current_kv_bf16": head_dim,
        "selected": geo["selected_rows"],
        "candidate_blocks": geo["pool_blocks"],
        "r_swa_bf16": min(position + 1, WINDOW - 1) * head_dim,
        "r_residual_bf16": H * dim,
        "r_next_pre_bits": H,
        "r_current_kv_bf16": head_dim,
        "r_selected": geo["selected_rows"],
        "collapsed_bf16": dim,
        "normalized_bf16": dim,
        "attention_hidden_bf16": dim,
        "rows": rows,
        "local_rows": min(position, WINDOW - 1),
        "pool_blocks": geo["pool_blocks"],
    }


def _record(position, full_output, sublayer_trace):
    selection = full_output.attention.selection
    pool = selection.pool
    state = full_output.state
    output = sublayer_trace.output
    if (output.state.next_position != position + 1
            or pool.position != position
            or pool.visible_rows != position + 1):
        raise AssertionError("source or Reuse progress differs")
    return {
        "position": position,
        "next": state.next_position,
        "pool_position": pool.position,
        "pool_visible": pool.visible_rows,
        "r_next": output.state.next_position,
        "r_selection_position": pool.position,
        "r_selection_visible": pool.visible_rows,
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa_bf16": tuple(state.swa_bf16),
        "hidden_bf16": tuple(full_output.attention.hidden_bf16),
        "current_kv_bf16": tuple(full_output.attention.current_kv_bf16),
        "selected": tuple(value & 0xFFFFFFFF for value in selection.selected),
        "candidate_blocks": tuple(value & 0xFFFFFFFF for value in pool.blocks),
        "r_swa_bf16": tuple(output.state.swa_bf16),
        "r_residual_bf16": tuple(output.residual_bf16),
        "r_next_pre_bits": tuple(output.next_pre_bits),
        "r_current_kv_bf16": tuple(output.current_kv_bf16),
        "r_selected": tuple(value & 0xFFFFFFFF for value in selection.selected),
        "collapsed_bf16": tuple(sublayer_trace.collapsed_bf16),
        "normalized_bf16": tuple(sublayer_trace.normalized_bf16),
        "attention_hidden_bf16": tuple(
            sublayer_trace.attention_hidden_bf16),
    }


def _check_record(record, shape, position):
    counts = field_count(shape, position)
    if record["position"] != position:
        raise AssertionError("expected record position differs")
    if record["next"] != position + 1 or record["r_next"] != position + 1:
        raise AssertionError("expected next position differs")
    if (record["pool_position"] != position
            or record["r_selection_position"] != position):
        raise AssertionError("expected selection position differs")
    if (record["pool_visible"] != position + 1
            or record["r_selection_visible"] != position + 1):
        raise AssertionError("expected selection visible rows differ")
    for name in STEP_ORDER + TRACE_FIELDS:
        if name in STEP_META:
            continue
        if not isinstance(record[name], tuple):
            raise AssertionError(f"expected {name} is not a tuple")
        if len(record[name]) != counts[name]:
            raise AssertionError(f"{name} length differs from geometry")
    if record["r_selected"] != record["selected"]:
        raise AssertionError("Reuse did not borrow the source selection")
    if (record["r_swa_bf16"]
            and record["r_swa_bf16"][-shape[3]:]
            != record["r_current_kv_bf16"]):
        raise AssertionError("Reuse window does not end with current KV")


def reference_steps(rows, truth, shape=SHAPE):
    """Advance source Full and the new Reuse sublayer from empty states."""
    if not rows:
        raise AssertionError("at least one input row is required")
    shape = _shape(shape)
    dim, _, _, head_dim, _, _, _, _ = shape
    source_parameters = source_params(truth, shape)
    parameters = params(truth, shape)
    full = full_empty_state()
    reuse = empty_state(shape)
    records = []
    for position, row in enumerate(rows):
        if row.get("position") != position:
            raise AssertionError("input row position differs")
        source_row = tuple(row["source_bf16"])
        residual = tuple(row["residual_bf16"])
        pre = tuple(row["incoming_pre_bits"])
        if (len(source_row) != dim or len(residual) != H * dim
                or len(pre) != H):
            raise AssertionError("input row length differs")
        full_output = full_fixture.ref_full_runtime._evaluate(
            source_row, position, full, source_parameters,
            shape=shape, observe=False)
        full = full_output.state
        shared = ref_runtime.Ratio1ReuseAttentionSharedHistory(
            full.main_packed, full.main_scales)
        selection = ref_reuse.make_ratio1_reuse_selection(
            full_output.attention)
        trace = ref_sublayer._run(
            residual, pre, position, reuse, shared, selection, parameters,
            shape=shape[:6], trace=True)
        reuse = trace.output.state
        record = _record(position, full_output, trace)
        _check_record(record, shape, position)
        records.append(record)
    return records


# ------------------------------------------------------------ wire decoding #
def _decimal(text, name):
    if not text or any(character not in "0123456789"
                       for character in text):
        raise AssertionError(f"{name}: non-canonical decimal {text!r}")
    return int(text)


def _decode(value, name, count, context):
    if count == 0:
        if value:
            raise AssertionError(f"{context}.{name}: expected empty list")
        return ()
    tokens = value.split(" ")
    digits = FIELD_WIDTH[name] * 2
    if len(tokens) != count:
        raise AssertionError(
            f"{context}.{name}: expected {count} values, got {len(tokens)}")
    if any(len(token) != digits
           or any(character not in "0123456789abcdef" for character in token)
           for token in tokens):
        raise AssertionError(f"{context}.{name}: wrong width or encoding")
    return tuple(int(token, 16) for token in tokens)


def _pairs(tokens, names, context):
    if len(tokens) != len(names):
        raise AssertionError(f"{context}: field count {len(tokens)}")
    fields = {}
    for token, name in zip(tokens, names):
        prefix = name + "="
        if not token.startswith(prefix):
            raise AssertionError(f"{context}: field order at {name}")
        if name in fields:
            raise AssertionError(f"{context}: duplicate {name}")
        fields[name] = token[len(prefix):]
    return fields


def _header(text, steps, trace, shape):
    words = text.split(" ")
    if len(words) != len(HEADER_FIELDS) + 2 or \
            words[:2] != [PROTOCOL, "response"]:
        raise AssertionError(f"bad response header: {text!r}")
    fields = _pairs(words[2:], HEADER_FIELDS, "header")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    wanted = {
        "op": "run", "source": SOURCE_LAYER, "reuse": REUSE_LAYER,
        "d": dim, "r": q_rank, "a": heads, "l": head_dim, "g": groups,
        "o": o_rank, "h": index_heads, "i": index_dim, "steps": steps,
        "trace": int(trace),
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "trace": int(trace), "source": SOURCE_LAYER,
            "reuse": REUSE_LAYER}


def parse_response(text, steps=STEPS, trace=0, shape=SHAPE):
    """Parse the frozen response with local code; never call the tool parser."""
    if not isinstance(trace, int) or isinstance(trace, bool) or trace not in (0, 1):
        raise AssertionError("trace must be 0 or 1")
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
        counts = field_count(shape, position)
        record = {"position": position}
        for name in STEP_META:
            record[name] = _decimal(fields[name], name)
        if record["next"] != position + 1 or record["r_next"] != position + 1:
            raise AssertionError(f"step {position}: next position differs")
        if (record["pool_position"] != position
                or record["r_selection_position"] != position):
            raise AssertionError(f"step {position}: selection position differs")
        if (record["pool_visible"] != position + 1
                or record["r_selection_visible"] != position + 1):
            raise AssertionError(f"step {position}: visible rows differ")
        for name in STEP_ORDER:
            if name in STEP_META:
                continue
            record[name] = _decode(
                fields[name], name, counts[name], f"step{position}")
        if record["r_selected"] != record["selected"]:
            raise AssertionError(f"step {position}: selection handoff differs")
        if trace:
            for name in TRACE_FIELDS:
                record[name] = _decode(
                    fields[name], name, counts[name], f"step{position}")
        records.append(record)
    return {"header": header, "steps": records}


def compare_records(parsed, expected_records, trace=0, shape=SHAPE):
    """Strict bit comparison: no NaN-class exemption anywhere."""
    records = parsed["steps"] if isinstance(parsed, dict) else parsed
    if len(records) != len(expected_records):
        raise AssertionError("comparison step count mismatch")
    total, fields = 0, {}
    for got, want in zip(records, expected_records):
        if got["position"] != want["position"]:
            raise AssertionError("position differs")
        stage = {}
        names = list(STEP_ORDER) + (list(TRACE_FIELDS) if trace else [])
        for name in names:
            if isinstance(want[name], (list, tuple)):
                if len(got[name]) != len(want[name]):
                    raise AssertionError(
                        f"step {want['position']}.{name} length differs")
                if tuple(got[name]) != tuple(want[name]):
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
    _ = shape
    return total, fields


# --------------------------------------------------------------- harness #
def _file_info(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": _sha(path.read_bytes()),
            "bytes": path.stat().st_size}


_FIXTURE_SOURCES = (
    ROOT / "tests/tools/ckpt_reindex_attention_fixture.py",
    ROOT / "tests/tools/reindex_attention_runtime_ckpt_fixture.py",
    ROOT / "tests/tools/ratio1_attention_sublayer_ckpt_fixture.py",
    ROOT / "ref/ratio1_attention_runtime.py",
    ROOT / "ref/ratio1_reuse_attention.py",
    ROOT / "ref/ratio1_reuse_attention_runtime.py",
    ROOT / "ref/ratio1_reuse_attention_sublayer.py",
)


def identity_snapshot(script, tool, exec_source, executables=()):
    references = sorted((ROOT / "ref").glob("*.py"))
    return {
        "test": _file_info(script),
        "fixture": _file_info(ROOT / "tests/tools/"
                             "ratio1_reuse_attention_sublayer_ckpt_fixture.py"),
        "tool": _file_info(tool),
        "executor_source": _file_info(exec_source),
        "executables": [_file_info(path) for path in executables],
        "fixtures": [_file_info(path) for path in _FIXTURE_SOURCES],
        "reference": [_file_info(path) for path in references],
    }


def _identity_drift(start, end):
    drift = []
    for name in ("test", "fixture", "tool", "executor_source"):
        before, after = start.get(name, {}), end.get(name, {})
        if (before.get("path") != after.get("path")
                or before.get("sha256") != after.get("sha256")
                or before.get("missing") != after.get("missing")):
            drift.append(name)
    for name in ("executables", "fixtures", "reference"):
        before, after = start.get(name, []), end.get(name, [])
        if len(before) != len(after):
            drift.append(f"{name}-count")
            continue
        for index, (left, right) in enumerate(zip(before, after)):
            if (left.get("path") != right.get("path")
                    or left.get("sha256") != right.get("sha256")
                    or left.get("missing") != right.get("missing")):
                drift.append(f"{name}[{index}]")
    return drift


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None, identities_start=None):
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
    identities = identity_snapshot(script, tool, exec_source, executables)
    start = identities if identities_start is None else identities_start
    drift = _identity_drift(start, identities)
    complete = all(
        not record.get("missing")
        for record in (identities["test"], identities["fixture"],
                       identities["tool"], identities["executor_source"],
                       *identities["executables"], *identities["fixtures"],
                       *identities["reference"]))
    success = (not result.failures and not result.errors and not result.skipped
               and all(item["status"] == "pass" for item in tests)
               and complete and not drift)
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
        "identities": identities,
        "identity_start": start,
        "identity_drift": drift,
        "identities_complete": complete,
        "sources": identities,
    }


__all__ = (
    "BLOCK_SIZE", "CONVERTED_REUSE", "CONVERTED_SOURCE", "DESCRIPTOR_ORDER",
    "DTYPE_TOKEN", "ELEMENT_BYTES", "EXTRA_ORDER", "FIELD_WIDTH",
    "FORMAL_FIELDS", "H", "HC_BASE", "HC_FN", "HC_SCALE", "HEADER_FIELDS",
    "INCOMING_PRE_BITS", "LAYER", "MAGIC", "MAX_STEPS", "MIN_STEPS",
    "MODEL_SHAPE", "NORM", "PLAN", "PROGRAM", "PROTOCOL", "REUSE_LAYER",
    "REUSE_ORDER", "REUSE_STATE_FIELDS", "REUSE_FORMAL_FIELDS", "SHAPE",
    "SHORT", "SHORT_ORDER", "SHORT_TO_NAME", "SMALL_SHAPES", "SOURCE_LAYER",
    "SOURCE_ORDER", "STATE_FIELDS", "STEP_META", "STEP_ORDER", "STEPS",
    "STORAGE", "TENSOR_ORDER", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS",
    "WIDE_SHAPE", "WINDOW", "WIRE", "build_checkpoint", "build_descriptor",
    "compare_records", "configure", "conversion_descriptor",
    "conversion_layout", "convert_wo_a_bytes", "descriptor_text",
    "empty_state", "field_count", "geometry", "identity_snapshot",
    "input_rows", "layout", "params", "parse_response", "primary_file_mode",
    "process", "raw_offsets", "reference_steps", "residual_row",
    "reuse_params", "sequence_payload", "source_params", "summarize",
    "write_converted_wo_a", "write_descriptor", "write_inputs",
    "write_sequence", "WOA", "WOA_SCALE",
)
