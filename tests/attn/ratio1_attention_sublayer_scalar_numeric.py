#!/usr/bin/env python3
"""P0064 residual-sublayer wire materials and reviewed-reference projection.

Numeric truth comes only from the reviewed upper reference
``ref/ratio1_attention_sublayer.py``.  One observed evaluation is cached per
material and shared by the ordinary response, the trace response and every
configured executable.  State and attention parameters are borrowed through the
accepted P0061 production numeric material module; that old fixture closure
imports independent expectation modules, but no expectation function or
accepted suite is executed here.  The new residual, incoming-pre, mHC and norm
material is encoded locally by deterministic bit anchors.

The C++ executor owns ``ratio1-sublayer-v1``.  This module is the single Python
place that knows the wire: one fixed header, `` ; `` separated payloads, and a
response whose state prefix, formal roles and optional three-seam observation
are checked by exact length, order and width.
"""

import dataclasses
import functools
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_fixture as attention_fixture  # noqa: E402
import ratio1_attention_runtime_scalar_numeric as runtime_numeric  # noqa: E402
from ref import mhc as mhc_impl  # noqa: E402
from ref import ratio1_attention_sublayer as impl  # noqa: E402

MODEL_SHAPE = tuple(runtime_numeric.MODEL_SHAPE)
SHAPE = tuple(runtime_numeric.SHAPE)
WIDE_SHAPE = (32, 32, 2, 96, 2, 32, 2, 96)
HEAD2_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
WINDOW = runtime_numeric.WINDOW
TOPK = runtime_numeric.TOPK
BLOCK_SIZE = runtime_numeric.BLOCK_SIZE
TOPK_BLOCKS = runtime_numeric.TOPK_BLOCKS
CONTEXT = runtime_numeric.CONTEXT
VERSION = "ratio1-sublayer-v1"

MHC_COPIES = mhc_impl._H
MHC_MIX_COUNT = mhc_impl._MIX

STATE_FIELDS = (
    "state_position", "main_packed", "main_scales", "index_packed",
    "index_scales", "swa",
)
OUTPUT_FIELDS = (
    "residual", "next_pre", "current_kv", "selected", "pool_position",
    "pool_visible", "blocks",
)
TRACE_FIELDS = ("collapsed", "normalized", "attention_hidden")
PAYLOAD_NAMES = (
    "residual", "incoming", "hc_fn", "hc_scale", "hc_base", "norm",
    "swa", "main_packed", "main_scales", "index_packed", "index_scales",
    "kv_wkv", "kv_norm", "kv_wk", "kv_knorm", "q_norm", "attn_kv_norm",
    "index_weights", "wq_a_codes", "wq_a_scales", "wq_b_codes",
    "wq_b_scales", "wkv_codes", "wkv_scales", "wo_b_codes",
    "wo_b_scales", "wo_a", "index_wq_b_codes", "index_wq_b_scales", "sink",
)
ERROR_KINDS = runtime_numeric.ERROR_KINDS
SCALAR_FIELDS = frozenset(("state_position", "pool_position", "pool_visible"))
WIDTHS = {
    "state_position": 0,
    "main_packed": 2, "main_scales": 2, "index_packed": 2,
    "index_scales": 2, "swa": 4, "residual": 4, "next_pre": 8,
    "current_kv": 4, "selected": 8, "pool_position": 0,
    "pool_visible": 0, "blocks": 8, "collapsed": 4, "normalized": 4,
    "attention_hidden": 4,
}
FLAGS = (
    "state_changed", "workspace_changed", "formal_changed", "trace_changed",
    "readonly_changed", "tail_intact", "mxcsr_changed",
)
_FLAG_RE = " ".join(rf"{name}=([01])" for name in FLAGS)
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) " + _FLAG_RE + r"$")
OK_RE = re.compile(
    rf"^{re.escape(VERSION)} ok n=(0|[1-9][0-9]*) "
    rf"blocks=(0|[1-9][0-9]*) " + _FLAG_RE + r"$")

SUMMARY_FIELDS = frozenset((
    "marker", "suite", "cases", "passed", "success", "failures", "errors",
    "skipped", "tests", "executables", "asan_executables", "asan_preload",
    "artifacts", "protocol", "sources", "executable_identities", "duration",
))

# Non-default pre bits: 1/2, -1/4, 5/4, 3/4.
INCOMING = (0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000)
HC_FN_ANCHORS = (
    0x3F800000, 0xBF000000, 0x3E800000, 0xBE000000, 0x3F000000,
    0x00000000, 0x3D800000, 0xBD000000,
)
HC_BASE_ANCHORS = (
    0x00000000, 0x3E800000, 0xBE800000, 0x3F000000, 0xBF000000,
    0x3D800000, 0xBD800000, 0x00000000,
)
HC_SCALE = (0x3F800000, 0x3F000000, 0x3F800000)


def _sequence(length, anchors, offset):
    return tuple(anchors[(index + offset) % len(anchors)]
                 for index in range(length))


def _residual(shape, offset=0):
    anchors = attention_fixture.INPUT_ANCHORS
    width = shape[0]
    return tuple(anchors[(index + offset + (index // width) * 5) % len(anchors)]
                 for index in range(MHC_COPIES * width))


def _norm(shape, offset=1):
    return _sequence(shape[0], attention_fixture.NORM_ANCHORS, offset)


def _hc_fn(shape):
    return _sequence(MHC_MIX_COUNT * MHC_COPIES * shape[0], HC_FN_ANCHORS, 0)


def _hc_base():
    return _sequence(MHC_MIX_COUNT, HC_BASE_ANCHORS, 0)


def hexline(values, width):
    """Reject an out-of-range value before any narrowing to the wire width."""
    limit = 1 << (4 * width)
    for value in values:
        if (isinstance(value, bool) or not isinstance(value, int) or
                not 0 <= value < limit):
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
    return "".join(f"{value:0{width}x}" for value in values)


def strict_json_loads(text):
    """Decode JSON while rejecting duplicate object keys."""
    def hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=hook)


def validate_summary(summary):
    """Reject an unknown or duplicate summary field before using its values."""
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    unknown = set(summary) - SUMMARY_FIELDS
    if unknown:
        raise ValueError("unknown summary fields: " + ", ".join(sorted(unknown)))
    missing = SUMMARY_FIELDS - set(summary)
    if missing:
        raise ValueError("missing summary fields: " + ", ".join(sorted(missing)))
    return summary


@dataclasses.dataclass(frozen=True)
class Material:
    """Every read-only payload and the committed prefix of one sublayer step."""

    shape: tuple
    position: int
    state_position: int
    capacity_rows: int
    residual: tuple
    incoming: tuple
    hc_fn: tuple
    hc_scale: tuple
    hc_base: tuple
    norm: tuple
    swa: tuple
    main_packed: tuple
    main_scales: tuple
    index_packed: tuple
    index_scales: tuple
    kv_wkv: tuple
    kv_norm: tuple
    kv_wk: tuple
    kv_knorm: tuple
    q_norm: tuple
    attn_kv_norm: tuple
    index_weights: tuple
    wq_a_codes: tuple
    wq_a_scales: tuple
    wq_b_codes: tuple
    wq_b_scales: tuple
    wkv_codes: tuple
    wkv_scales: tuple
    wo_b_codes: tuple
    wo_b_scales: tuple
    wo_a: tuple
    index_wq_b_codes: tuple
    index_wq_b_scales: tuple
    sink: tuple
    budget: int = 12288

    @property
    def rows(self):
        return self.position + 1

    @property
    def local_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def selected_capacity(self):
        return min(TOPK, self.rows)

    @property
    def pool_capacity(self):
        return min(TOPK_BLOCKS,
                   (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE)

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def segments(self):
        return (
            ("residual", self.residual, 4),
            ("incoming", self.incoming, 8),
            ("hc_fn", self.hc_fn, 8),
            ("hc_scale", self.hc_scale, 8),
            ("hc_base", self.hc_base, 8),
            ("norm", self.norm, 4),
            ("swa", self.swa, 4),
            ("main_packed", self.main_packed, 2),
            ("main_scales", self.main_scales, 2),
            ("index_packed", self.index_packed, 2),
            ("index_scales", self.index_scales, 2),
            ("kv_wkv", self.kv_wkv, 4),
            ("kv_norm", self.kv_norm, 4),
            ("kv_wk", self.kv_wk, 4),
            ("kv_knorm", self.kv_knorm, 4),
            ("q_norm", self.q_norm, 4),
            ("attn_kv_norm", self.attn_kv_norm, 4),
            ("index_weights", self.index_weights, 4),
            ("wq_a_codes", self.wq_a_codes, 2),
            ("wq_a_scales", self.wq_a_scales, 2),
            ("wq_b_codes", self.wq_b_codes, 2),
            ("wq_b_scales", self.wq_b_scales, 2),
            ("wkv_codes", self.wkv_codes, 2),
            ("wkv_scales", self.wkv_scales, 2),
            ("wo_b_codes", self.wo_b_codes, 2),
            ("wo_b_scales", self.wo_b_scales, 2),
            ("wo_a", self.wo_a, 4),
            ("index_wq_b_codes", self.index_wq_b_codes, 2),
            ("index_wq_b_scales", self.index_wq_b_scales, 2),
            ("sink", self.sink, 8),
        )


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    call_position: object = None
    note: str = ""

    @property
    def position(self):
        return (self.material.position if self.call_position is None
                else self.call_position)

    @property
    def rejection(self):
        return self.expected_error is not None

    def line(self):
        material = self.material
        header = (
            f"{VERSION} op=evaluate shape={material.token()} "
            f"position={self.position} state={material.state_position} "
            f"trace={int(self.trace)} variant={self.variant} "
            f"capacity={material.capacity_rows} budget={material.budget}")
        payload = " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in material.segments())
        return header + " : " + payload


def _from_runtime(shape, position, base, *, state_position=None,
                  capacity_rows=0, budget=12288, residual_offset=0,
                  norm_offset=1):
    """Wrap the accepted P0061 material with the new sublayer-only inputs."""
    shape = tuple(shape)
    return Material(
        shape=shape,
        position=position,
        state_position=(position if state_position is None else state_position),
        capacity_rows=capacity_rows,
        residual=_residual(shape, residual_offset),
        incoming=INCOMING,
        hc_fn=_hc_fn(shape),
        hc_scale=HC_SCALE,
        hc_base=_hc_base(),
        norm=_norm(shape, norm_offset),
        swa=tuple(base.swa),
        main_packed=tuple(base.main_packed),
        main_scales=tuple(base.main_scales),
        index_packed=tuple(base.index_packed),
        index_scales=tuple(base.index_scales),
        kv_wkv=tuple(base.kv_wkv),
        kv_norm=tuple(base.kv_norm),
        kv_wk=tuple(base.kv_wk),
        kv_knorm=tuple(base.kv_knorm),
        q_norm=tuple(base.q_norm),
        attn_kv_norm=tuple(base.attn_kv_norm),
        index_weights=tuple(base.index_weights),
        wq_a_codes=tuple(base.wq_a_codes),
        wq_a_scales=tuple(base.wq_a_scales),
        wq_b_codes=tuple(base.wq_b_codes),
        wq_b_scales=tuple(base.wq_b_scales),
        wkv_codes=tuple(base.wkv_codes),
        wkv_scales=tuple(base.wkv_scales),
        wo_b_codes=tuple(base.wo_b_codes),
        wo_b_scales=tuple(base.wo_b_scales),
        wo_a=tuple(base.wo_a),
        index_wq_b_codes=tuple(base.index_wq_b_codes),
        index_wq_b_scales=tuple(base.index_wq_b_scales),
        sink=tuple(base.sink),
        budget=budget,
    )


@functools.lru_cache(maxsize=None)
def _material(shape, position, variant, mutation, early_index, capacity_rows,
              budget, residual_offset, norm_offset):
    base = runtime_numeric.material(
        shape=shape, position=position, variant=variant, mutation=mutation,
        early_index=early_index, capacity_rows=capacity_rows, budget=budget)
    return _from_runtime(
        shape, position, base, capacity_rows=capacity_rows, budget=budget,
        residual_offset=residual_offset, norm_offset=norm_offset)


def material(shape=SHAPE, position=3, *, variant=0, mutation=False,
             early_index=False, capacity_rows=0, budget=12288,
             residual_offset=0, norm_offset=1):
    """Return one deterministic sublayer material (cached by every input)."""
    return _material(tuple(shape), position, variant, mutation, early_index,
                     capacity_rows, budget, residual_offset, norm_offset)


def material_from_state(state, position, shape=SHAPE, *, variant=0,
                        mutation=False, early_index=False, capacity_rows=0,
                        budget=12288, residual_offset=0, norm_offset=1,
                        state_position=None):
    """Build a step whose committed prefix is the previous response state."""
    base = runtime_numeric.material_from_state(
        state, position, shape=shape, variant=variant, mutation=mutation,
        early_index=early_index, capacity_rows=capacity_rows, budget=budget,
        state_position=state_position)
    return _from_runtime(
        shape, position, base, state_position=state_position,
        capacity_rows=capacity_rows, budget=budget,
        residual_offset=residual_offset, norm_offset=norm_offset)


def empty_state(shape=SHAPE):
    """Return the canonical p=0 state with every valid prefix empty."""
    return runtime_numeric.empty_state(shape)


def state_from_response(response):
    """Project a success response onto the six committed state fields."""
    return runtime_numeric.state_from_response(response)


def replace(material_value, **changes):
    return dataclasses.replace(material_value, **changes)


def _reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


def _params(material_value):
    hc = mhc_impl.HcParams(
        material_value.shape[0], material_value.hc_fn,
        material_value.hc_scale, material_value.hc_base)
    return impl.Ratio1AttentionSublayerParams(
        hc=hc,
        norm_weight_bf16=material_value.norm,
        attention=runtime_numeric._params(material_value),
    )


def _state(material_value):
    return runtime_numeric._state(material_value)


@functools.lru_cache(maxsize=None)
def trace_reference(material_value):
    """Evaluate the reviewed sublayer once with trace enabled for one material."""
    try:
        result = impl._evaluate(
            material_value.residual, material_value.incoming,
            material_value.position, _state(material_value),
            _params(material_value), shape=material_value.shape,
            observe=True, max_precision=material_value.budget,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _reference_error(error)}
    output = result.output
    state = output.state
    expected = {
        "state_position": state.next_position,
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa": tuple(state.swa_bf16),
        "residual": tuple(output.residual_bf16),
        "next_pre": tuple(output.next_pre_bits),
        "current_kv": tuple(output.current_kv_bf16),
        "selected": tuple(output.selection.selected),
        "pool_position": output.selection.pool.position,
        "pool_visible": output.selection.pool.visible_rows,
        "blocks": tuple(output.selection.pool.blocks),
        "collapsed": tuple(result.collapsed_bf16),
        "normalized": tuple(result.normalized_bf16),
        "attention_hidden": tuple(result.attention_hidden_bf16),
    }
    return expected


def expected_case(case):
    """Project the cached trace onto one ordinary or trace wire expectation."""
    if case.expected_error is not None:
        return {
            "error": case.expected_error,
            "workspace_changed": 0 if case.external else None,
            "state_changed": 0,
            "formal_changed": 0,
            "trace_changed": 0,
        }
    reference = trace_reference(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the upper reference: "
            f"{reference['error']}")
    expected = {name: reference[name] for name in STATE_FIELDS}
    expected.update({name: reference[name] for name in OUTPUT_FIELDS})
    if case.trace:
        expected.update({name: reference[name] for name in TRACE_FIELDS})
    return expected


def expected_counts(material_value, trace):
    shape = material_value.shape
    hidden, _, _, head_dim, _, _, _, index_dim = shape
    rows = material_value.rows
    counts = {
        "state_position": None,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa": min(rows, WINDOW - 1) * head_dim,
        "residual": MHC_COPIES * hidden,
        "next_pre": MHC_COPIES,
        "current_kv": head_dim,
        "selected": material_value.selected_capacity,
        "blocks": material_value.pool_capacity,
    }
    if trace:
        counts["collapsed"] = hidden
        counts["normalized"] = hidden
        counts["attention_hidden"] = hidden
    return counts


def _flags(match, offset):
    return {name: int(match.group(offset + index))
            for index, name in enumerate(FLAGS)}


def parse(case, line):
    """Parse one executor line, checking header flags, order and width."""
    if not line or line.rstrip("\n") != line or "\r" in line:
        raise AssertionError(f"{case.name}: malformed response line")
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        if " ; " in line:
            raise AssertionError(f"{case.name}: error response has a payload")
        result = {"error": match.group(1)}
        result.update(_flags(match, 2))
        return result
    segments = line.split(" ; ")
    match = OK_RE.fullmatch(segments[0])
    if match is None:
        raise AssertionError(f"{case.name}: malformed success header")
    result = {"n": int(match.group(1)),
              "block_count": int(match.group(2))}
    result.update(_flags(match, 3))
    names = list(STATE_FIELDS) + list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    counts = expected_counts(case.material, case.trace)
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        if name in SCALAR_FIELDS:
            if not re.fullmatch(r"(?:0|[1-9][0-9]*)", payload):
                raise AssertionError(f"{case.name}: malformed {name}")
            result[name] = int(payload)
            continue
        width = WIDTHS[name]
        if not re.fullmatch(r"[0-9a-f]*", payload) or len(payload) % width:
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if name in ("selected", "blocks"):
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    if result["n"] != len(result["selected"]):
        raise AssertionError(f"{case.name}: n header differs from selected")
    if result["block_count"] != len(result["blocks"]):
        raise AssertionError(f"{case.name}: blocks header differs from field")
    return result


def field_equal(name, actual, expected):
    """Successful values match bitwise; no NaN exception is admitted."""
    if isinstance(expected, int) or isinstance(actual, int):
        return actual == expected
    return tuple(actual) == tuple(expected)


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "Case", "ERROR_KINDS", "FLAGS", "HEAD2_SHAPE",
    "INCOMING", "MHC_COPIES", "MHC_MIX_COUNT", "MODEL_SHAPE", "OUTPUT_FIELDS",
    "PAYLOAD_NAMES", "SCALAR_FIELDS", "SHAPE", "STATE_FIELDS",
    "SUMMARY_FIELDS", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "VERSION",
    "WIDE_SHAPE", "WINDOW", "empty_state", "expected_case", "expected_counts",
    "field_equal", "hexline", "material", "material_from_state", "parse",
    "replace", "state_from_response", "strict_json_loads", "trace_reference",
    "validate_summary",
)
