#!/usr/bin/env python3
"""P0065 independent fixture for the layer.20 ratio-1 Full Block checkpoint.

The accepted P0064 fixture owns the twenty-four layer.20 Attention tensors, the
raw ``wo_a`` conversion bytes, the canonical empty runtime state and the
artificial residual/pre recipe.  This module adds only the P0065 surface:

* the complete ``layers.20`` FFN group -- mHC, RMSNorm, Gate weight/bias plus
  the provided but unselected ``bias_vl``, the shared three-matrix expert and
  every routed expert -- with their actual F32/BF16/E4M3/E8M0/I8 storage;
* one same-shape ``layers.0`` FFN decoy group with different payload bytes, so
  a binding that keeps the display layer but reuses layer-0 material fails;
* the ``P65SEQ01`` stream carrying one artificial finite ``H*D`` BF16 residual
  and one explicit non-default ``H`` FP32 pre per step;
* the strict response grammar for five committed state prefixes, five FFN
  formal products and the two contracted trace seams.

One expectation is produced by the reviewed ``ref/ratio1_block.py`` composition
only, threading each returned formal state into the next step.  No tool output,
tool parser, tool oracle or stitched half-layer report is used as truth.  The
fixture never imports ``tools.ckpt_ratio1_block``.
"""

import hashlib
import io
import json
import math
import os
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "tools", ROOT / "tests" / "quant",
               ROOT / "tests" / "core", ROOT / "tests" / "attn",
               ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ckpt_ratio1_attention_fixture as base  # noqa: E402
import ratio1_attention_sublayer_ckpt_fixture as attention  # noqa: E402

PLAN = "P0065"
PROGRAM = "ratio1_block_ckpt_exec"
PROTOCOL = "p0065-ratio1-block-ckpt-v1"
MAGIC = b"P65SEQ01"
LAYER = 20
DECOY_LAYER = 0

H = attention.H
MIX = attention.MIX
MODEL_SHAPE = attention.MODEL_SHAPE
SHAPE = attention.SHAPE
WIDE_SHAPE = attention.WIDE_SHAPE
SMALL_SHAPES = attention.SMALL_SHAPES
MODEL_FFN_SHAPE = (2304, 384)
FFN_SHAPE = (32, 9)
FFN_SHAPES = (FFN_SHAPE,)
STEPS = 5
MIN_STEPS, MAX_STEPS = 5, 63
WINDOW = attention.WINDOW
TOPK = attention.TOPK
BLOCK_SIZE = attention.BLOCK_SIZE
TOPK_BLOCKS = attention.TOPK_BLOCKS
MATRICES = ("w1", "w2", "w3")

# --------------------------------------------------------------- FFN names #
FFN_PREFIX = f"layers.{LAYER}.ffn"
HC_FFN = f"layers.{LAYER}.hc_ffn"
HC_FN = f"{HC_FFN}_fn"
HC_BASE = f"{HC_FFN}_base"
HC_SCALE = f"{HC_FFN}_scale"
NORM = f"layers.{LAYER}.ffn_norm.weight"
GATE = f"{FFN_PREFIX}.gate"
GATE_WEIGHT = f"{GATE}.weight"
GATE_BIAS = f"{GATE}.bias"
GATE_BIAS_VL = f"{GATE}.bias_vl"
EXPERTS = f"{FFN_PREFIX}.experts"
SHARED = f"{FFN_PREFIX}.shared_experts"

DECOY_PREFIX = f"layers.{DECOY_LAYER}.ffn"
DECOY_HC_FFN = f"layers.{DECOY_LAYER}.hc_ffn"
DECOY_NORM = f"layers.{DECOY_LAYER}.ffn_norm.weight"
DECOY_GATE = f"{DECOY_PREFIX}.gate"
DECOY_EXPERTS = f"{DECOY_PREFIX}.experts"
DECOY_SHARED = f"{DECOY_PREFIX}.shared_experts"


def _matrix_dims(matrix, inter, dim):
    return (dim, inter) if matrix == "w2" else (inter, dim)


def _packed_dims(matrix, inter, dim):
    rows, cols = _matrix_dims(matrix, inter, dim)
    return (rows, cols // 2)


def _scale_dims(matrix, inter, dim):
    rows, cols = _matrix_dims(matrix, inter, dim)
    return (rows, cols // 32)


def ffn_fixed_order(count=None, bias_vl=True):
    del count
    names = (GATE_WEIGHT, GATE_BIAS)
    if bias_vl:
        names += (GATE_BIAS_VL,)
    return names + (HC_FN, HC_BASE, HC_SCALE, NORM)


def shared_order():
    return tuple(f"{SHARED}.{matrix}.{part}" for matrix in MATRICES
                 for part in ("weight", "scale"))


def expert_order(count):
    return tuple(f"{EXPERTS}.{expert}.{matrix}.{part}"
                 for expert in range(count) for matrix in MATRICES
                 for part in ("weight", "scale"))


def ffn_order(count, bias_vl=True):
    return (ffn_fixed_order(bias_vl=bias_vl) + shared_order()
            + expert_order(count))


DESCRIPTOR_ORDER = attention.DESCRIPTOR_ORDER + ffn_order(FFN_SHAPE[1])
TENSOR_ORDER = DESCRIPTOR_ORDER
MAIN_ORDER = attention.MAIN_ORDER
RETRIEVAL_ORDER = attention.RETRIEVAL_ORDER
UPSTREAM_ORDER = attention.UPSTREAM_ORDER
EXTRA_ORDER = attention.EXTRA_ORDER

SHORT = dict(attention.SHORT)
_FFN_SHORT = {
    GATE_WEIGHT: "gate_weight", GATE_BIAS: "gate_bias",
    GATE_BIAS_VL: "gate_bias_vl", HC_FN: "hc_ffn_fn",
    HC_BASE: "hc_ffn_base", HC_SCALE: "hc_ffn_scale",
    NORM: "ffn_norm",
    f"{SHARED}.w1.weight": "shared_w1_weight",
    f"{SHARED}.w1.scale": "shared_w1_scale",
    f"{SHARED}.w2.weight": "shared_w2_weight",
    f"{SHARED}.w2.scale": "shared_w2_scale",
    f"{SHARED}.w3.weight": "shared_w3_weight",
    f"{SHARED}.w3.scale": "shared_w3_scale",
}
for _expert in range(FFN_SHAPE[1]):
    for _matrix in MATRICES:
        _FFN_SHORT[f"{EXPERTS}.{_expert}.{_matrix}.weight"] = (
            f"expert_{_expert}_{_matrix}_weight")
        _FFN_SHORT[f"{EXPERTS}.{_expert}.{_matrix}.scale"] = (
            f"expert_{_expert}_{_matrix}_scale")
SHORT.update(_FFN_SHORT)
SHORT_ORDER = tuple(SHORT[name] for name in DESCRIPTOR_ORDER)
SHORT_TO_NAME = {SHORT[name]: name for name in DESCRIPTOR_ORDER}

STORAGE = {**attention.STORAGE,
           HC_FN: "F32", HC_BASE: "F32", HC_SCALE: "F32", NORM: "BF16",
           GATE_WEIGHT: "BF16", GATE_BIAS: "F32", GATE_BIAS_VL: "F32"}
for _expert in range(FFN_SHAPE[1]):
    for _matrix in MATRICES:
        STORAGE[f"{EXPERTS}.{_expert}.{_matrix}.weight"] = "I8"
        STORAGE[f"{EXPERTS}.{_expert}.{_matrix}.scale"] = "F8_E8M0"
for _matrix in MATRICES:
    STORAGE[f"{SHARED}.{_matrix}.weight"] = "F8_E4M3"
    STORAGE[f"{SHARED}.{_matrix}.scale"] = "F8_E8M0"

DTYPE_TOKEN = {**attention.DTYPE_TOKEN, "I8": "i8"}
WIRE = {name: DTYPE_TOKEN[STORAGE[name]] for name in DESCRIPTOR_ORDER}
ELEMENT_BYTES = {**attention.ELEMENT_BYTES, "I8": 1}
WOA, WOA_SCALE = attention.WOA, attention.WOA_SCALE
CONTEXT = attention.CONTEXT

VALID_BF16 = base.VALID_BF16
FP8_CODES = base.FP8_CODES
E8M0_CODES = (120, 121, 122, 123, 124, 125, 126, 127)
SINK_BITS = base.SINK_BITS

STATE_FIELDS = attention.STATE_FIELDS
FORMAL_FIELDS = attention.FORMAL_FIELDS
TRACE_FIELDS = ("attention_residual_bf16", "attention_pre_bits")
STEP_META = attention.STEP_META
STEP_ORDER = STEP_META + STATE_FIELDS + FORMAL_FIELDS
HEADER_FIELDS = ("op", "layer", "d", "r", "a", "l", "g", "o", "h", "i",
                 "ffn_i", "ffn_e", "steps", "trace")
FIELD_WIDTH = {**attention.FIELD_WIDTH,
               "attention_residual_bf16": 2, "attention_pre_bits": 4}
HASH_FIELDS = ()

# Explicit non-default artificial pre; every step uses the same FP32 bits.
INCOMING_PRE_BITS = attention.INCOMING_PRE_BITS

_DEFAULT_FFN_DTYPES = {"hc_ffn_fn": "F32", "hc_ffn_base": "F32",
                       "hc_ffn_scale": "F32", "ffn_norm": "BF16"}
_FFN_DTYPE_KEY = {HC_FN: "hc_ffn_fn", HC_BASE: "hc_ffn_base",
                  HC_SCALE: "hc_ffn_scale", NORM: "ffn_norm"}

_BF16_ANCHORS = (0x3F80, 0xBF00, 0x3F00, 0xBE80, 0x3FC0, 0x4000,
                 0x3F40, 0xBF40)
_F32_HIGH = (0x3C80, 0xBC80, 0x3D00, 0xBD00, 0x3D80, 0xBD80,
             0x3E00, 0xBE00, 0x3E80, 0xBE80, 0x3F00, 0xBF00)
_FP4_CODES = (0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77)

_product = base._product
_shape = attention._shape
_sha = base._sha
_values = base._values
geometry = attention.geometry
raw_offsets = attention.raw_offsets
conversion_layout = attention.conversion_layout
convert_wo_a_bytes = attention.convert_wo_a_bytes
conversion_expectation = attention.conversion_expectation
primary_file_mode = attention.primary_file_mode
configure = attention.configure
process = attention.process
RecordingResult = base.RecordingResult


class BlockRecordingResult(base.RecordingResult):
    """Record the parent of a failed or skipped subtest with its traceback."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.subtest_failures = []
        self.skip_status = {}

    def addSubTest(self, test, subtest, err):
        if err is not None:
            status = ("fail" if isinstance(err[1], test.failureException)
                      else "error")
            self.subtest_failures.append({
                "test": test.id(),
                "subtest": str(subtest),
                "status": status,
                "traceback": "".join(
                    traceback.format_exception(*err)).rstrip("\n"),
            })
        super().addSubTest(test, subtest, err)

    def addSkip(self, test, reason):
        parent = getattr(test, "test_case", test)
        self.skip_status[parent.id()] = "skip"
        super().addSkip(test, reason)


def _ffn_shape(ffn_shape=FFN_SHAPE):
    try:
        values = tuple(ffn_shape)
    except TypeError as error:
        raise AssertionError("ffn_shape must contain intermediate and count") \
            from error
    if len(values) != 2:
        raise AssertionError("ffn_shape must contain intermediate and count")
    inter, count = values
    for label, value in (("I", inter), ("E", count)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise AssertionError(f"{label} must be a positive integer")
    if inter % 32:
        raise AssertionError("I must be a multiple of 32")
    return inter, count


def _ffn_dtypes(dtypes=None):
    result = dict(_DEFAULT_FFN_DTYPES)
    for key, value in (dtypes or {}).items():
        short = _FFN_DTYPE_KEY.get(key, key)
        if short not in _DEFAULT_FFN_DTYPES:
            continue
        if value not in ("F32", "BF16"):
            raise AssertionError(f"unsupported FFN storage dtype {value!r}")
        result[short] = value
    return result


_ATTENTION_DTYPE_KEYS = frozenset(("hc_fn", "hc_scale", "hc_base",
                                   "attn_norm"))


def _attention_dtypes(dtypes):
    return {key: value for key, value in (dtypes or {}).items()
            if key in _ATTENTION_DTYPE_KEYS}


def _matrix_rows(matrix, inter, dim):
    return _matrix_dims(matrix, inter, dim)


# --------------------------------------------------------------- payloads #
def _stream(name, salt, count):
    out = bytearray()
    counter = 0
    while len(out) < count:
        out += hashlib.sha256(
            f"{name}|{salt}|{counter}".encode("utf-8")).digest()
        counter += 1
    return bytes(out[:count])


def _bf16_bytes(stream):
    return b"".join(
        _BF16_ANCHORS[byte % len(_BF16_ANCHORS)].to_bytes(2, "little")
        for byte in stream)


def _f32_bytes(stream):
    out = bytearray()
    for index, byte in enumerate(stream):
        high = _F32_HIGH[byte % len(_F32_HIGH)]
        low = (byte << 8) | stream[(index + 1) % len(stream)]
        out.extend(((high << 16) | low).to_bytes(4, "little"))
    return bytes(out)


def _fp8_bytes(stream):
    return bytes(FP8_CODES[byte % len(FP8_CODES)] for byte in stream)


def _e8m0_bytes(stream):
    return bytes(E8M0_CODES[byte % len(E8M0_CODES)] for byte in stream)


def _i8_bytes(stream):
    return bytes((byte & 0x07) | (((byte >> 3) & 0x07) << 4)
                 for byte in stream)


def _payload(name, storage, dims, salt=0):
    count = _product(dims)
    if storage == "BF16":
        data = _bf16_bytes(_stream(name, salt, count))
    elif storage == "F32":
        data = _f32_bytes(_stream(name, salt, count))
    elif storage == "F8_E4M3":
        data = _fp8_bytes(_stream(name, salt, count))
    elif storage == "F8_E8M0":
        data = _e8m0_bytes(_stream(name, salt, count))
    elif storage == "I8":
        data = _i8_bytes(_stream(name, salt, count))
    else:
        raise AssertionError(f"unsupported FFN storage {storage!r}")
    if len(data) != count * ELEMENT_BYTES[storage]:
        raise AssertionError(f"{name}: independent payload length mismatch")
    return data


def _name_present(entries, name):
    return name in entries


# ------------------------------------------------------------------ layout #
def ffn_layout(shape=SHAPE, ffn_shape=FFN_SHAPE, dtypes=None, bias_vl=True):
    """Independent layer.20 FFN layout with actual storage dtype and bytes."""
    dim = _shape(shape)[0]
    inter, count = _ffn_shape(ffn_shape)
    chosen = _ffn_dtypes(dtypes)
    result = {}
    for name in (HC_FN, HC_BASE, HC_SCALE, NORM, GATE_WEIGHT, GATE_BIAS,
                 GATE_BIAS_VL):
        if name == GATE_BIAS_VL and not bias_vl:
            continue
        storage = (chosen[_FFN_DTYPE_KEY[name]]
                   if name in _FFN_DTYPE_KEY else STORAGE[name])
        if name == HC_FN:
            dims = (MIX, H * dim)
        elif name == HC_BASE:
            dims = (MIX,)
        elif name == HC_SCALE:
            dims = (3,)
        elif name == NORM:
            dims = (dim,)
        elif name == GATE_WEIGHT:
            dims = (count, dim)
        else:
            dims = (count,)
        runtime = ("bfloat16" if storage == "BF16" else "float32")
        result[name] = (runtime, dims, storage,
                        _product(dims) * ELEMENT_BYTES[storage])
    for matrix in MATRICES:
        rows, cols = _matrix_dims(matrix, inter, dim)
        name = f"{SHARED}.{matrix}.weight"
        result[name] = ("float8_e4m3fn", (rows, cols), "F8_E4M3",
                        rows * cols)
        name = f"{SHARED}.{matrix}.scale"
        result[name] = ("float8_e8m0fnu", (rows // 32, cols // 32),
                        "F8_E8M0", (rows // 32) * (cols // 32))
    for expert in range(count):
        for matrix in MATRICES:
            rows, cols = _matrix_dims(matrix, inter, dim)
            name = f"{EXPERTS}.{expert}.{matrix}.weight"
            result[name] = ("float4_e2m1fn_x2", (rows, cols // 2), "I8",
                            rows * (cols // 2))
            name = f"{EXPERTS}.{expert}.{matrix}.scale"
            result[name] = ("float8_e8m0fnu", (rows, cols // 32), "F8_E8M0",
                            rows * (cols // 32))
    return result


def layout(shape=SHAPE, ffn_shape=FFN_SHAPE, hc_dtypes=None, bias_vl=True):
    """Independent combined 24-Attention + FFN layout."""
    result = dict(attention.layout(shape, _attention_dtypes(hc_dtypes)))
    result.update(ffn_layout(shape, ffn_shape, hc_dtypes, bias_vl))
    return result


def _rewrite_config(checkpoint, reference, ffn_shape, bias_vl=True):
    inter, count = _ffn_shape(ffn_shape)
    for root in (Path(checkpoint), Path(reference)):
        for relative in ("config.json", "inference/config.json"):
            path = root / relative
            data = json.loads(path.read_text())
            data["hc_mult"] = H
            data["moe_inter_dim"] = inter
            data["n_routed_experts"] = count
            data["n_shared_experts"] = 1
            data["n_activated_experts"] = min(6, count)
            data["vision_n_layers"] = 1 if bias_vl else 0
            path.write_text(json.dumps(data))


def _decoy_name(name):
    prefix = f"layers.{LAYER}."
    if not name.startswith(prefix):
        raise AssertionError(f"not a layer {LAYER} FFN name: {name}")
    return f"layers.{DECOY_LAYER}." + name[len(prefix):]


def build_checkpoint(root, shape=SHAPE, ffn_shape=FFN_SHAPE, hc_dtypes=None,
                     mutate=None, truncate_name=None, index_mutate=None,
                     extras=(), alias_offsets=False, sparse=False,
                     decoy=True, bias_vl=True):
    """Write the twenty-four Attention rows, layer.20 FFN and layer.0 decoy."""
    _ffn_shape(ffn_shape)
    truth_layout = ffn_layout(shape, ffn_shape, hc_dtypes, bias_vl)

    def inject(entries):
        for name, (_runtime, dims, storage, _nbytes) in truth_layout.items():
            entries[name] = {
                "dtype": storage, "shape": tuple(dims),
                "payload": _payload(name, storage, dims, 0)}
            if decoy:
                decoy_name = _decoy_name(name)
                entries[decoy_name] = {
                    "dtype": storage, "shape": tuple(dims),
                    "payload": _payload(decoy_name, storage, dims, 1)}
        return entries if mutate is None else mutate(entries)

    checkpoint, reference, truth = attention.build_checkpoint(
        root, shape=shape, hc_dtypes=_attention_dtypes(hc_dtypes),
        mutate=inject, truncate_name=truncate_name,
        index_mutate=index_mutate, extras=extras,
        alias_offsets=alias_offsets, sparse=sparse)
    _rewrite_config(checkpoint, reference, ffn_shape, bias_vl)
    return checkpoint, reference, truth


def decoy_names(ffn_shape=FFN_SHAPE, bias_vl=True):
    return tuple(_decoy_name(name)
                 for name in ffn_order(ffn_shape[1], bias_vl))


# --------------------------------------------------------------- parameters #
def _decode_stored(payload, dtype):
    width = 4 if dtype == "F32" else 2
    values = _values(payload, width)
    if dtype == "BF16":
        return tuple(value << 16 for value in values)
    if dtype == "F32":
        return values
    raise AssertionError(f"unsupported FFN HC dtype {dtype!r}")


def _storage(truth, name):
    record = truth.get(name)
    if record is None:
        raise AssertionError(f"missing FFN tensor {name}")
    return record


def params(truth, shape=SHAPE, ffn_shape=FFN_SHAPE, bias_vl=True):
    """Build the reviewed Block parameters from frozen checkpoint bytes."""
    dim = _shape(shape)[0]
    inter, count = _ffn_shape(ffn_shape)
    if _storage(truth, NORM)["dtype"] != "BF16":
        raise AssertionError("ffn_norm must be stored as BF16")
    fn = _decode_stored(_storage(truth, HC_FN)["payload"],
                        _storage(truth, HC_FN)["dtype"])
    scale = _decode_stored(_storage(truth, HC_SCALE)["payload"],
                           _storage(truth, HC_SCALE)["dtype"])
    hc_base = _decode_stored(_storage(truth, HC_BASE)["payload"],
                             _storage(truth, HC_BASE)["dtype"])
    norm = tuple(_values(_storage(truth, NORM)["payload"], 2))
    if len(fn) != MIX * H * dim:
        raise AssertionError("hc_ffn_fn element count differs from shape")
    if len(scale) != 3 or len(hc_base) != MIX:
        raise AssertionError("FFN hc scale/base element count differs")
    if len(norm) != dim:
        raise AssertionError("ffn_norm element count differs from D")

    gate_weight = tuple(_values(_storage(truth, GATE_WEIGHT)["payload"], 2))
    bias = tuple(_values(_storage(truth, GATE_BIAS)["payload"], 4))
    if len(gate_weight) != count * dim:
        raise AssertionError("gate weight element count differs")
    if len(bias) != count:
        raise AssertionError("gate bias element count differs")
    vision = None
    if bias_vl:
        vision = tuple(_values(_storage(truth, GATE_BIAS_VL)["payload"], 4))
        if len(vision) != count:
            raise AssertionError("vision bias element count differs")
        if bias == vision:
            raise AssertionError("selected and vision bias must differ")

    from ref.expert import FP4Matrix
    from ref.moe import FP4Expert
    from ref.ratio1_block import Ratio1BlockParams
    from ref.router import GateMatrix
    from ref.shared_expert import FP8Matrix
    from ref.swa_block import SwaBlockFfnParams

    experts = []
    for expert in range(count):
        matrices = []
        for matrix in MATRICES:
            rows, cols = _matrix_dims(matrix, inter, dim)
            weight = _storage(truth,
                              f"{EXPERTS}.{expert}.{matrix}.weight")["payload"]
            scale_b = _storage(truth,
                               f"{EXPERTS}.{expert}.{matrix}.scale")["payload"]
            if len(weight) != rows * (cols // 2):
                raise AssertionError("expert packed weight length differs")
            if len(scale_b) != rows * (cols // 32):
                raise AssertionError("expert scale length differs")
            matrices.append(FP4Matrix(rows, cols, _values(weight, 1),
                                      _values(scale_b, 1)))
        experts.append(FP4Expert(*matrices))

    shared = []
    for matrix in MATRICES:
        rows, cols = _matrix_dims(matrix, inter, dim)
        weight = _storage(truth, f"{SHARED}.{matrix}.weight")["payload"]
        scale_b = _storage(truth, f"{SHARED}.{matrix}.scale")["payload"]
        if len(weight) != rows * cols:
            raise AssertionError("shared weight length differs")
        if len(scale_b) != (rows // 32) * (cols // 32):
            raise AssertionError("shared scale length differs")
        shared.append(FP8Matrix(rows, cols, _values(weight, 1),
                                _values(scale_b, 1)))

    from ref.mhc import HcParams
    ffn_params = SwaBlockFfnParams(
        HcParams(dim, fn, scale, hc_base), norm,
        GateMatrix(count, dim, gate_weight), bias, tuple(experts),
        shared[0], shared[1], shared[2], False, vision)
    return Ratio1BlockParams(attention.params(truth, shape), ffn_params)


def empty_state(shape=SHAPE):
    """Canonical ``p=0`` formal runtime state with every prefix empty."""
    _shape(shape)
    from ref.ratio1_attention_runtime import Ratio1AttentionRuntimeState
    return Ratio1AttentionRuntimeState(0, (), (), (), (), ())


# ------------------------------------------------------------------- inputs #
def residual_row(position, shape=SHAPE):
    return attention.residual_row(position, shape)


def input_rows(steps, shape=SHAPE):
    return attention.input_rows(steps, shape)


def sequence_payload(rows, shape=SHAPE):
    return attention.sequence_payload(rows, shape).replace(
        attention.MAGIC, MAGIC, 1)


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


def _head_line(op, shape, ffn_shape, steps, trace):
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    inter, count = _ffn_shape(ffn_shape)
    return (f"head {PROTOCOL} op={op} layer={LAYER} d={dim} r={q_rank} "
            f"a={heads} l={head_dim} g={groups} o={o_rank} h={index_heads} "
            f"i={index_dim} ffn_i={inter} ffn_e={count} steps={steps} "
            f"trace={int(trace)}")


def _row_line(key, dtype, dims, path, offset, length):
    shape = ",".join(str(value) for value in dims)
    return (f"row {key} {dtype} {shape} {_path_hex(path)} "
            f"{offset} {length}")


def build_descriptor(truth, shape=SHAPE, ffn_shape=FFN_SHAPE, steps=STEPS,
                     trace=0, bias_vl=True):
    """Run descriptor: the twenty-four Attention rows and the FFN group."""
    inter, count = _ffn_shape(ffn_shape)
    del inter
    order = attention.DESCRIPTOR_ORDER + ffn_order(count, bias_vl)
    lines = [_head_line("run", shape, ffn_shape, steps, trace)]
    for name in order:
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], _wire(row["dtype"]), row["shape"], row["shard"],
            row["offset"], row["length"]))
    return "\n".join(lines) + "\n"


def conversion_descriptor(truth, output, shape=SHAPE, ffn_shape=FFN_SHAPE):
    """Convert descriptor: head, the two raw wo_a rows and the output."""
    lines = [_head_line("convert-woa", shape, ffn_shape, 1, 0)]
    for name in (base.WOA, base.WOA_SCALE):
        row = truth[name]
        lines.append(_row_line(
            SHORT[name], _wire(row["dtype"]), row["shape"], row["shard"],
            row["offset"], row["length"]))
    lines.append(f"output {_path_hex(output)}")
    return "\n".join(lines) + "\n"


def _wire(dtype):
    try:
        return DTYPE_TOKEN[dtype]
    except KeyError as error:
        raise AssertionError(f"unsupported storage dtype {dtype!r}") from error


def descriptor_text(truth, shape=SHAPE, ffn_shape=FFN_SHAPE, steps=STEPS,
                    trace=0, bias_vl=True):
    return build_descriptor(truth, shape, ffn_shape, steps, trace, bias_vl)


# -------------------------------------------------------------- expectation #
def oracle_kind(shape=SHAPE, ffn_shape=FFN_SHAPE):
    """The reviewed Block composition is the only expectation source."""
    _shape(shape)
    _ffn_shape(ffn_shape)
    return "reference"


def field_count(shape, position, ffn_shape=FFN_SHAPE):
    """Expected wire elements for one committed step and both seams."""
    del ffn_shape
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
        "attention_residual_bf16": H * dim,
        "attention_pre_bits": H,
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
        "attention_residual_bf16": tuple(trace.attention_residual_bf16),
        "attention_pre_bits": tuple(trace.attention_pre_bits),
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


def reference_steps(rows, truth, shape=SHAPE, ffn_shape=FFN_SHAPE,
                    bias_vl=True):
    """Thread each returned formal state through one new Block trace."""
    if not rows:
        raise AssertionError("at least one input row is required")
    shape = _shape(shape)
    inter, count = _ffn_shape(ffn_shape)
    del inter, count
    dim = shape[0]
    parameters = params(truth, shape, ffn_shape, bias_vl)
    from ref import ratio1_block as ref_block

    state = empty_state(shape)
    records = []
    for position, row in enumerate(rows):
        if _get(row, "position") != position:
            raise AssertionError("input row position differs")
        residual = tuple(_get(row, "residual_bf16"))
        pre = tuple(_get(row, "incoming_pre_bits"))
        if len(residual) != H * dim or len(pre) != H:
            raise AssertionError("input row length differs from H*D/H")
        trace = ref_block._evaluate(
            residual, pre, position, state, parameters,
            observe=True, shape=shape, ffn_shape=ffn_shape)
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


def _header(text, steps, trace, shape, ffn_shape):
    words = text.split(" ")
    if len(words) != len(HEADER_FIELDS) + 2 or \
            words[:2] != [PROTOCOL, "response"]:
        raise AssertionError(f"bad response header: {text!r}")
    fields = _pairs(words[2:], HEADER_FIELDS, "header")
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        _shape(shape)
    inter, count = _ffn_shape(ffn_shape)
    wanted = {
        "op": "run", "layer": LAYER, "d": dim, "r": q_rank, "a": heads,
        "l": head_dim, "g": groups, "o": o_rank, "h": index_heads,
        "i": index_dim, "ffn_i": inter, "ffn_e": count,
        "steps": steps, "trace": int(trace),
    }
    for name in HEADER_FIELDS:
        observed = fields[name]
        if name == "op":
            if observed != wanted[name]:
                raise AssertionError("response op mismatch")
        elif _decimal(observed, name) != wanted[name]:
            raise AssertionError(f"response header {name} mismatch")
    return {"op": "run", "trace": int(trace), "layer": LAYER,
            "ffn_i": inter, "ffn_e": count}


def parse_response(text, steps=STEPS, trace=0, shape=SHAPE,
                   ffn_shape=FFN_SHAPE):
    """Parse the frozen response with local code; never call the tool parser."""
    _ffn_shape(ffn_shape)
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
    header = _header(lines[0], steps, trace, shape, ffn_shape)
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
        counts = field_count(shape, position, ffn_shape)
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
    ROOT / "tests/tools/ratio1_attention_sublayer_ckpt_fixture.py",
    ROOT / "tests/attn/ratio1_attention_runtime_expected.py",
    ROOT / "tests/attn/ratio1_attention_expected.py",
    ROOT / "tests/attn/ratio1_kv_expected.py",
    ROOT / "tests/block/ratio1_block_ckpt_exec.cpp",
)


def identity_snapshot(script, tool, exec_source, executables=()):
    references = sorted((ROOT / "ref").glob("*.py"))
    return {
        "test": _file_info(script),
        "fixture": _file_info(ROOT / "tests/tools/"
                             "ratio1_block_ckpt_fixture.py"),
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


def _artifact_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(str(path.relative_to(directory))
                  for path in directory.rglob("*") if path.is_file())


def _artifact_modes(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return {}
    return {str(path.relative_to(directory)): path.stat().st_mode & 0o777
            for path in directory.rglob("*") if path.is_file()}


def _parent_id(test):
    return getattr(test, "test_case", test).id()


def summarize(marker, result, script, tool, exec_source, executables,
              artifacts=None, identities_start=None):
    failures = {_parent_id(test) for test, _ in result.failures}
    errors = {_parent_id(test) for test, _ in result.errors}
    skipped = {_parent_id(test) for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    subtest_skip = getattr(result, "skip_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errors or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failures or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped or
                  subtest_skip.get(identifier) == "skip" else "pass")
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
        "failed_subtests": list(getattr(result, "subtest_failures", ())),
        "executables": [_file_info(path) for path in executables],
        "artifacts": None if artifacts is None else {
            "path": str(artifacts), "files": _artifact_files(artifacts),
            "modes": _artifact_modes(artifacts)},
        "identities": identities,
        "identity_start": start,
        "identity_drift": drift,
        "identities_complete": complete,
        "sources": identities,
    }


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "DECOY_LAYER", "DECOY_PREFIX", "DESCRIPTOR_ORDER",
    "ELEMENT_BYTES", "EXPERTS", "EXTRA_ORDER", "FIELD_WIDTH", "FFN_FIXED_ORDER",
    "FFN_ORDER", "FFN_PREFIX", "FFN_SHAPE", "FFN_SHAPES", "FORMAL_FIELDS",
    "FP8_CODES", "GATE", "GATE_BIAS", "GATE_BIAS_VL", "GATE_WEIGHT", "H",
    "HC_BASE", "HC_FN", "HC_FFN", "HC_SCALE", "HEADER_FIELDS",
    "INCOMING_PRE_BITS", "LAYER", "MAGIC", "MAIN_ORDER", "MATRICES",
    "MAX_STEPS", "MIN_STEPS", "MIX", "MODEL_FFN_SHAPE", "MODEL_SHAPE", "NORM",
    "PLAN", "PROGRAM", "PROTOCOL", "RETRIEVAL_ORDER", "SHAPE", "SHARED",
    "SHORT", "SHORT_ORDER", "SHORT_TO_NAME", "SMALL_SHAPES", "STATE_FIELDS",
    "STEP_META", "STEP_ORDER", "STEPS", "STORAGE", "TENSOR_ORDER", "TOPK",
    "TOPK_BLOCKS", "TRACE_FIELDS", "UPSTREAM_ORDER", "WIDE_SHAPE", "WINDOW",
    "WIRE", "BlockRecordingResult", "build_checkpoint", "build_descriptor",
    "compare_records", "configure", "conversion_descriptor",
    "conversion_expectation", "conversion_layout", "convert_wo_a_bytes",
    "decoy_names", "descriptor_text", "empty_state", "expert_order",
    "ffn_fixed_order", "ffn_layout", "ffn_order", "field_count", "geometry",
    "identity_snapshot", "input_rows", "layout", "oracle_kind", "params",
    "parse_response", "primary_file_mode", "process", "raw_offsets",
    "reference_steps", "residual_row", "sequence_payload", "shared_order",
    "summarize", "write_converted_wo_a", "write_descriptor", "write_inputs",
    "write_sequence", "WOA", "WOA_SCALE",
)
