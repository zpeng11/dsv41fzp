#!/usr/bin/env python3
"""P0064 independent fixture for the ratio-1 residual sublayer checkpoint.

The accepted P0058/P0061 fixtures own the twenty raw layer.20 tensors, the raw
``wo_a`` conversion bytes, the candidate geometry and the artificial BF16
recipe.  This module adds only the P0064 surface:

* four independently encoded tensors appended after the twenty old rows --
  ``hc_attn_fn``, ``hc_attn_scale``, ``hc_attn_base`` and ``attn_norm`` -- with
  their actual F32/BF16 storage dtypes and the BF16-only norm rule;
* the ``P64SEQ01`` binary stream carrying one artificial finite ``H*D`` BF16
  residual and one explicit non-default ``H`` FP32 pre per step;
* the strict response grammar for five committed state prefixes, five formal
  products and the three new trace seams;
* one expectation built exclusively from the reviewed
  ``ref/ratio1_attention_sublayer.py`` core, threading each returned formal
  state directly into the next step.

No tool output, tool parser or tool oracle is used as truth.  The fixture never
imports ``tools.ckpt_ratio1_attention_sublayer``.
"""

import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "quant",
               ROOT / "tests" / "core", ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_ratio1_attention_fixture as base  # noqa: E402
import ratio1_attention_runtime_ckpt_fixture as previous  # noqa: E402

PLAN = "P0064"
PROGRAM = "ratio1_attention_sublayer_ckpt_exec"
PROTOCOL = "p0064-ratio1-attention-sublayer-ckpt-v1"
MAGIC = b"P64SEQ01"
LAYER = 20

H = 4
MIX = (2 + H) * H
MODEL_SHAPE = base.MODEL_SHAPE
SHAPE = base.SHAPE
WIDE_SHAPE = base.WIDE_SHAPE
SMALL_SHAPES = (SHAPE, WIDE_SHAPE)
STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
WINDOW = previous.WINDOW
TOPK = previous.TOPK
BLOCK_SIZE = base.BLOCK_SIZE
TOPK_BLOCKS = base.TOPK_BLOCKS

HC_FN = "layers.20.hc_attn_fn"
HC_SCALE = "layers.20.hc_attn_scale"
HC_BASE = "layers.20.hc_attn_base"
NORM = "layers.20.attn_norm.weight"
EXTRA_ORDER = (HC_FN, HC_SCALE, HC_BASE, NORM)

DESCRIPTOR_ORDER = base.DESCRIPTOR_ORDER + EXTRA_ORDER
TENSOR_ORDER = DESCRIPTOR_ORDER
MAIN_ORDER = base.MAIN_ORDER
RETRIEVAL_ORDER = base.RETRIEVAL_ORDER
UPSTREAM_ORDER = base.UPSTREAM_ORDER

SHORT = {**base.SHORT, HC_FN: "hc_fn", HC_SCALE: "hc_scale",
         HC_BASE: "hc_base", NORM: "attn_norm"}
SHORT_ORDER = tuple(SHORT[name] for name in DESCRIPTOR_ORDER)
SHORT_TO_NAME = {SHORT[name]: name for name in DESCRIPTOR_ORDER}
STORAGE = {**base.STORAGE, HC_FN: "F32", HC_SCALE: "F32",
           HC_BASE: "F32", NORM: "BF16"}
DTYPE_TOKEN = {"BF16": "bf16", "F32": "f32",
               "F8_E4M3": "f8e4m3", "F8_E8M0": "f8e8m0"}
WIRE = {**base.WIRE, HC_FN: "f32", HC_SCALE: "f32",
        HC_BASE: "f32", NORM: "bf16"}
ELEMENT_BYTES = base.ELEMENT_BYTES
WOA, WOA_SCALE = base.WOA, base.WOA_SCALE
CONTEXT = previous.CONTEXT

VALID_BF16 = base.VALID_BF16
FP8_CODES = base.FP8_CODES
E8M0_CODES = base.E8M0_CODES
SINK_BITS = base.SINK_BITS

STATE_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales",
                "swa_bf16")
FORMAL_FIELDS = ("residual_bf16", "next_pre_bits", "current_kv_bf16",
                 "selected", "candidate_blocks")
TRACE_FIELDS = ("collapsed_bf16", "normalized_bf16",
                "attention_hidden_bf16")
STEP_META = ("next", "pool_position", "pool_visible")
STEP_ORDER = STEP_META + STATE_FIELDS + FORMAL_FIELDS
HEADER_FIELDS = base.HEADER_FIELDS
FIELD_WIDTH = {
    "next": 4, "pool_position": 4, "pool_visible": 4,
    "main_packed": 1, "main_scales": 1, "index_packed": 1,
    "index_scales": 1, "swa_bf16": 2,
    "residual_bf16": 2, "next_pre_bits": 4, "current_kv_bf16": 2,
    "selected": 4, "candidate_blocks": 4,
    "collapsed_bf16": 2, "normalized_bf16": 2, "attention_hidden_bf16": 2,
}
HASH_FIELDS = ()

# Explicit non-default artificial pre; every step uses the same FP32 bits.
INCOMING_PRE_BITS = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)

_DEFAULT_DTYPES = {"hc_fn": "F32", "hc_scale": "F32",
                   "hc_base": "F32", "attn_norm": "BF16"}
_NAME_TO_KEY = {HC_FN: "hc_fn", HC_SCALE: "hc_scale",
                HC_BASE: "hc_base", NORM: "attn_norm"}

_HC_FN_ANCHORS = (0x3D00, 0xBE00, 0x3E80, 0xBD80, 0x3F00, 0xBE80,
                  0x3F20, 0x3F40, 0x3E00, 0xBE00, 0x3D80, 0xBD80)
_HC_BASE_ANCHORS = (0x3C80, 0xBC80, 0x3D00, 0xBD00, 0x3D80, 0xBD80,
                    0x3E00, 0xBE00, 0x3E80, 0xBE80, 0x3F00, 0xBF00)
_HC_SCALE_ANCHORS = (0x3F00, 0x3E80, 0x3D80)
_NORM_ANCHORS = (0x3F80, 0xBF00, 0x3F00, 0xBE80, 0x3FC0, 0x4000,
                 0x3F40, 0xBF40)

_product = base._product
_shape = previous._shape
_sha = base._sha
_values = base._values
geometry = previous.geometry
raw_offsets = base.raw_offsets
conversion_layout = base.conversion_layout
convert_wo_a_bytes = base.convert_wo_a_bytes
conversion_expectation = base.conversion_expectation
RecordingResult = base.RecordingResult
primary_file_mode = previous.primary_file_mode
configure = previous.configure
process = previous.process


def _wire(dtype):
    try:
        return DTYPE_TOKEN[dtype]
    except KeyError as error:
        raise AssertionError(f"unsupported storage dtype {dtype!r}") from error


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


def _anchor(name, index):
    if name == HC_FN:
        return _HC_FN_ANCHORS[index % len(_HC_FN_ANCHORS)]
    if name == HC_BASE:
        return _HC_BASE_ANCHORS[index % len(_HC_BASE_ANCHORS)]
    if name == HC_SCALE:
        return _HC_SCALE_ANCHORS[index % len(_HC_SCALE_ANCHORS)]
    if name == NORM:
        return _NORM_ANCHORS[index % len(_NORM_ANCHORS)]
    raise AssertionError(f"no independent anchor for {name}")


def _low16(index):
    return (0x4E21 + 0x1237 * index) & 0xFFFF


def _new_payload(name, dtype, dims):
    count = _product(dims)
    out = bytearray()
    for index in range(count):
        value = _anchor(name, index)
        if dtype == "F32":
            raw = (value << 16) | _low16(index)
            out.extend(raw.to_bytes(4, "little"))
        else:
            out.extend(value.to_bytes(2, "little"))
    return bytes(out)


def _new_dims(name, dim):
    if name == HC_FN:
        return (MIX, H * dim)
    if name == HC_SCALE:
        return (3,)
    if name == HC_BASE:
        return (MIX,)
    if name == NORM:
        return (dim,)
    raise AssertionError(f"no independent shape for {name}")


def _rewrite_config(checkpoint, reference):
    for root in (Path(checkpoint), Path(reference)):
        for relative in ("config.json", "inference/config.json"):
            path = root / relative
            data = json.loads(path.read_text())
            data["hc_mult"] = H
            path.write_text(json.dumps(data))


def layout(shape=SHAPE, hc_dtypes=None):
    """Independent 24-row checkpoint layout, including actual new dtypes."""
    shape = _shape(shape)
    dtypes = _dtype_map(hc_dtypes)
    dim = shape[0]
    result = dict(base.layout(shape))
    for name in EXTRA_ORDER:
        storage = dtypes[_NAME_TO_KEY[name]]
        dims = _new_dims(name, dim)
        runtime = "bfloat16" if name == NORM else "float32"
        result[name] = (
            runtime, dims, storage, _product(dims) * ELEMENT_BYTES[storage])
    return result


def build_checkpoint(root, shape=SHAPE, hc_dtypes=None, mutate=None,
                     truncate_name=None, index_mutate=None, extras=(),
                     alias_offsets=False, sparse=False):
    """Write the twenty accepted tensors plus four independently encoded ones."""
    dtypes = _dtype_map(hc_dtypes)
    dim = _shape(shape)[0]

    def inject(entries):
        for name in EXTRA_ORDER:
            dtype = dtypes[_NAME_TO_KEY[name]]
            dims = _new_dims(name, dim)
            entries[name] = {"dtype": dtype, "shape": dims,
                             "payload": _new_payload(name, dtype, dims)}
        return entries if mutate is None else mutate(entries)

    checkpoint, reference, truth = base.build_checkpoint(
        root, shape=shape, mutate=inject, truncate_name=truncate_name,
        index_mutate=index_mutate, extras=extras,
        alias_offsets=alias_offsets, sparse=sparse)
    _rewrite_config(checkpoint, reference)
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
    if len(fn) != MIX * H * dim:
        raise AssertionError("hc_attn_fn element count differs from shape")
    if len(scale) != 3 or len(hc_base) != MIX:
        raise AssertionError("hc scale/base element count differs from shape")
    if len(norm) != dim:
        raise AssertionError("attn_norm element count differs from D")
    from ref.mhc import HcParams
    from ref.ratio1_attention_sublayer import Ratio1AttentionSublayerParams
    return Ratio1AttentionSublayerParams(
        HcParams(dim, fn, scale, hc_base), norm,
        previous.params(truth, shape))


def empty_state(shape=SHAPE):
    """Canonical ``p=0`` state with every valid history prefix empty."""
    return previous.empty_state(shape)


# ------------------------------------------------------------------- inputs #
def residual_row(position, shape=SHAPE):
    """P0043-style artificial finite residual, distinct for each position."""
    dim = _shape(shape)[0]
    return tuple(
        (int((column + 2 * copy + position) % 5 == 0) << 15)
        | ((120 + ((column // 32 + copy + position) % 6)) << 7)
        | ((29 * column + 17 * copy + 3 + 11 * position) % 128)
        for copy in range(H) for column in range(dim))


def input_rows(steps, shape=SHAPE):
    """One explicit non-default BP32 pre and one artificial BF16 residual."""
    if (not isinstance(steps, int) or isinstance(steps, bool)
            or not MIN_STEPS <= steps <= MAX_STEPS):
        raise AssertionError(
            f"steps must be an integer in [{MIN_STEPS}, {MAX_STEPS}]")
    shape = _shape(shape)
    rows = []
    for position in range(steps):
        residual = residual_row(position, shape)
        if len(residual) != H * shape[0]:
            raise AssertionError("residual length differs from H*D")
        if any((code & 0x7F80) == 0x7F80 for code in residual):
            raise AssertionError("artificial residual must be finite BF16")
        rows.append({"position": position, "residual_bf16": residual,
                     "incoming_pre_bits": INCOMING_PRE_BITS})
    if len({row["residual_bf16"] for row in rows}) != len(rows):
        raise AssertionError("artificial residual rows must be independent")
    return tuple(rows)


def sequence_payload(rows, shape=SHAPE):
    """P64SEQ01: magic, u32 steps, u32 zero, then residual/pre per step."""
    dim = _shape(shape)[0]
    for row in rows:
        residual = _get(row, "residual_bf16")
        pre = _get(row, "incoming_pre_bits")
        if len(residual) != H * dim or len(pre) != H:
            raise AssertionError("step material length differs from H*D/H")
    header = MAGIC + len(rows).to_bytes(4, "little") + b"\0\0\0\0"
    body = bytearray()
    for row in rows:
        for code in _get(row, "residual_bf16"):
            body.extend(int(code).to_bytes(2, "little"))
        for code in _get(row, "incoming_pre_bits"):
            body.extend(int(code).to_bytes(4, "little"))
    return header + bytes(body)


def _get(value, name):
    if isinstance(value, dict):
        return value[name]
    return getattr(value, name)


def _write_exclusive(path, data):
    target = Path(path).absolute()
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with io.FileIO(fd, "wb", closefd=True) as output:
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


def write_converted_wo_a(path, truth, shape=SHAPE):
    return _write_exclusive(path, convert_wo_a_bytes(truth, shape))


def write_descriptor(path, text):
    return _write_exclusive(path, text.encode("utf-8"))


# --------------------------------------------------------------- descriptor #
def _path_hex(path):
    return os.fsencode(str(Path(path).absolute())).hex()


def _head_line(op, shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    return (f"head {PROTOCOL} op={op} layer={LAYER} d={dim} r={q_rank} "
            f"a={heads} l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} steps={steps} trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, steps=STEPS, trace=0):
    """Run descriptor: old head plus twenty old rows and four new rows."""
    lines = [_head_line("run", shape, steps, trace)]
    for name in DESCRIPTOR_ORDER:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], _wire(row["dtype"]), row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE):
    """Convert descriptor: head, the two raw wo_a rows and the output."""
    lines = [_head_line("convert-woa", shape, 1, 0)]
    for name in (base.WOA, base.WOA_SCALE):
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], _wire(row["dtype"]), row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def descriptor_text(truth, shape=SHAPE, steps=STEPS, trace=0):
    return build_descriptor(truth, shape, steps, trace)


# -------------------------------------------------------------- expectation #
def oracle_kind(shape=SHAPE):
    """The reviewed new sublayer core is the only expectation source."""
    _shape(shape)
    return "reference"


def field_count(shape, position):
    """Expected wire elements for one committed step."""
    dim, _, _, head_dim, _, _, _, index_dim = _shape(shape)
    geo = geometry(position)
    rows = position + 1
    return {
        "next": 1, "pool_position": 1, "pool_visible": 1,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa_bf16": min(rows, WINDOW - 1) * head_dim,
        "residual_bf16": H * dim,
        "next_pre_bits": H,
        "current_kv_bf16": head_dim,
        "selected": geo["selected_rows"],
        "candidate_blocks": geo["pool_blocks"],
        "collapsed_bf16": dim,
        "normalized_bf16": dim,
        "attention_hidden_bf16": dim,
        "rows": rows,
        "local_rows": min(position, WINDOW - 1),
        "pool_blocks": geo["pool_blocks"],
    }


def _record(position, output, trace):
    selection = output.selection
    pool = selection.pool
    state = output.state
    return {
        "position": position,
        "next": state.next_position,
        "pool_position": pool.position,
        "pool_visible": pool.visible_rows,
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa_bf16": tuple(state.swa_bf16),
        "residual_bf16": tuple(output.residual_bf16),
        "next_pre_bits": tuple(output.next_pre_bits),
        "current_kv_bf16": tuple(output.current_kv_bf16),
        "selected": tuple(value & 0xFFFFFFFF
                          for value in selection.selected),
        "candidate_blocks": tuple(value & 0xFFFFFFFF
                                  for value in pool.blocks),
        "collapsed_bf16": tuple(trace.collapsed_bf16),
        "normalized_bf16": tuple(trace.normalized_bf16),
        "attention_hidden_bf16": tuple(trace.attention_hidden_bf16),
    }


def _check_record(record, shape, position):
    counts = field_count(shape, position)
    if record["position"] != position:
        raise AssertionError("expected record position differs")
    if record["next"] != position + 1:
        raise AssertionError("expected next position differs")
    if record["pool_position"] != position:
        raise AssertionError("expected pool position differs")
    if record["pool_visible"] != position + 1:
        raise AssertionError("expected pool visible row count differs")
    for name in STEP_ORDER + TRACE_FIELDS:
        if name in ("next", "pool_position", "pool_visible"):
            continue
        if not isinstance(record[name], tuple):
            raise AssertionError(f"expected {name} is not a tuple")
        if len(record[name]) != counts[name]:
            raise AssertionError(f"{name} length differs from geometry")


def reference_steps(rows, truth, shape=SHAPE):
    """Thread each returned formal state through the reviewed new core."""
    if not rows:
        raise AssertionError("at least one input row is required")
    shape = _shape(shape)
    dim = shape[0]
    parameters = params(truth, shape)
    from ref import ratio1_attention_sublayer as ref_sublayer
    from ref import ratio1_attention_runtime as ref_runtime

    state = ref_runtime.Ratio1AttentionRuntimeState(0, (), (), (), (), ())
    records = []
    for position, row in enumerate(rows):
        if _get(row, "position") != position:
            raise AssertionError("input row position differs")
        residual = tuple(_get(row, "residual_bf16"))
        pre = tuple(_get(row, "incoming_pre_bits"))
        if len(residual) != H * dim or len(pre) != H:
            raise AssertionError("input row length differs from H*D/H")
        trace = ref_sublayer._evaluate(
            residual, pre, position, state, parameters,
            shape=shape, observe=True)
        output = trace.output
        record = _record(position, output, trace)
        _check_record(record, shape, position)
        state = output.state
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
        "op": "run", "layer": LAYER, "d": dim, "r": q_rank, "a": heads,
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
    return {"op": "run", "trace": int(trace), "layer": LAYER}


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
        if record["next"] != position + 1:
            raise AssertionError(f"step {position}: next position differs")
        if record["pool_position"] != position:
            raise AssertionError(f"step {position}: pool position differs")
        if record["pool_visible"] != position + 1:
            raise AssertionError(f"step {position}: pool visible differs")
        for name in STATE_FIELDS + FORMAL_FIELDS:
            record[name] = _decode(
                fields[name], name, counts[name], f"step{position}")
        if trace:
            for name in TRACE_FIELDS:
                record[name] = _decode(
                    fields[name], name, counts[name], f"step{position}")
        records.append(record)
    return {"header": header, "steps": records}


def _valid_bits(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return 0 <= value < (1 << (8 * FIELD_WIDTH[name]))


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
                if not all(_valid_bits(name, value)
                           for value in (*got[name], *want[name])):
                    raise AssertionError(
                        f"step {want['position']}.{name} has invalid bits")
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
    del shape
    return total, fields


# --------------------------------------------------------------- harness #
def _file_info(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "missing": True}
    return {"path": str(path), "sha256": _sha(path.read_bytes()),
            "bytes": path.stat().st_size}


_FIXTURE_SOURCES = (
    ROOT / "tests/tools/ckpt_ratio1_attention_fixture.py",
    ROOT / "tests/tools/ratio1_attention_runtime_ckpt_fixture.py",
    ROOT / "tests/attn/ratio1_attention_runtime_expected.py",
    ROOT / "tests/attn/ratio1_attention_expected.py",
    ROOT / "tests/attn/ratio1_kv_expected.py",
)


def identity_snapshot(script, tool, exec_source, executables=()):
    references = sorted((ROOT / "ref").glob("*.py"))
    return {
        "test": _file_info(script),
        "fixture": _file_info(ROOT / "tests/tools/"
                             "ratio1_attention_sublayer_ckpt_fixture.py"),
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
    "BLOCK_SIZE", "CONTEXT", "DESCRIPTOR_ORDER", "ELEMENT_BYTES",
    "EXTRA_ORDER", "FIELD_WIDTH", "FORMAL_FIELDS", "FP8_CODES", "H",
    "HC_BASE", "HC_FN", "HC_SCALE", "HEADER_FIELDS", "INCOMING_PRE_BITS",
    "LAYER", "MAGIC", "MAIN_ORDER", "MAX_STEPS", "MIN_STEPS", "MIX",
    "MODEL_SHAPE", "NORM", "PLAN", "PROGRAM", "PROTOCOL", "RETRIEVAL_ORDER",
    "SHAPE", "SHORT", "SHORT_ORDER", "SHORT_TO_NAME", "SMALL_SHAPES",
    "STATE_FIELDS", "STEP_META", "STEP_ORDER", "STEPS", "STORAGE",
    "TENSOR_ORDER", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "UPSTREAM_ORDER",
    "WIDE_SHAPE", "WINDOW", "WIRE", "build_checkpoint", "build_descriptor",
    "compare_records", "configure", "conversion_descriptor",
    "conversion_expectation", "conversion_layout", "convert_wo_a_bytes",
    "descriptor_text", "empty_state", "field_count", "geometry",
    "identity_snapshot", "input_rows", "layout", "oracle_kind", "params",
    "parse_response", "primary_file_mode",
    "process", "raw_offsets", "reference_steps", "residual_row",
    "sequence_payload", "summarize", "write_converted_wo_a",
    "write_descriptor", "write_inputs", "write_sequence", "WOA",
    "WOA_SCALE",
)
