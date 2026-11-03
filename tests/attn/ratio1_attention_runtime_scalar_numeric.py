#!/usr/bin/env python3
"""P0061 runtime-step wire materials and reviewed-reference projection.

Numeric truth comes only from the reviewed upper reference
``ref/ratio1_attention_runtime.py``.  One observed evaluation is cached per
material and shared by the ordinary response, the observing response and every
configured executable. The accepted fixture module supplies encoded materials;
its import closure includes independent expectation definitions, but no test-side
expectation function or accepted suite is executed here.

The C++ executor owns ``ratio1-runtime-v1``.  This module is the single Python
place that knows the wire: one fixed header, `` ; `` separated payloads, and a
response whose state prefix, formal roles and optional qr observation are
checked by exact length, order and width.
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

import ratio1_attention_runtime_fixture as fixture  # noqa: E402
from ref import ratio1_attention as attention_impl  # noqa: E402
from ref import ratio1_attention_runtime as impl  # noqa: E402
from ref import ratio1_kv as kv_impl  # noqa: E402

MODEL_SHAPE = tuple(fixture.MODEL_SHAPE)
SHAPE = tuple(fixture.SHAPE)
WIDE_SHAPE = (32, 32, 2, 96, 2, 32, 2, 96)
HEAD2_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
WINDOW = 128
TOPK = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048
CONTEXT = attention_impl._CONTEXT
VERSION = "ratio1-runtime-v1"

STATE_FIELDS = (
    "state_position", "main_packed", "main_scales", "index_packed",
    "index_scales", "swa",
)
OUTPUT_FIELDS = (
    "hidden", "current_kv", "selected", "pool_position", "pool_visible",
    "blocks",
)
TRACE_FIELDS = ("qr",)
PAYLOAD_NAMES = (
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "kv_wkv", "kv_norm", "kv_wk", "kv_knorm", "q_norm",
    "attn_kv_norm", "index_weights", "wq_a_codes", "wq_a_scales",
    "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales", "wo_b_codes",
    "wo_b_scales", "wo_a", "index_wq_b_codes", "index_wq_b_scales", "sink",
)
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
SCALAR_FIELDS = frozenset(("state_position", "pool_position", "pool_visible"))
WIDTHS = {
    "state_position": 0,
    "main_packed": 2, "main_scales": 2, "index_packed": 2,
    "index_scales": 2, "swa": 4, "hidden": 4, "current_kv": 4,
    "selected": 8, "pool_position": 0, "pool_visible": 0, "blocks": 8,
    "qr": 4,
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


def is_bf16_nan(bits):
    return (isinstance(bits, int) and not isinstance(bits, bool) and
            0 <= bits <= 0xFFFF and
            (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0)


@dataclasses.dataclass(frozen=True)
class Material:
    """Every read-only payload and the committed prefix of one runtime step."""

    shape: tuple
    position: int
    state_position: int
    capacity_rows: int
    input: tuple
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
            ("input", self.input, 4),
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


def _from_parts(shape, position, inputs, state, params, *, state_position=None,
                capacity_rows=0, budget=12288):
    return Material(
        shape=tuple(shape),
        position=position,
        state_position=(position if state_position is None else state_position),
        capacity_rows=capacity_rows,
        input=tuple(inputs),
        swa=tuple(state.swa_bf16),
        main_packed=tuple(state.main_packed),
        main_scales=tuple(state.main_scales),
        index_packed=tuple(state.index_packed),
        index_scales=tuple(state.index_scales),
        kv_wkv=tuple(params.kv.wkv_weight_bf16),
        kv_norm=tuple(params.kv.norm_weight_bf16),
        kv_wk=tuple(params.kv.wk_weight_bf16),
        kv_knorm=tuple(params.kv.k_norm_weight_bf16),
        q_norm=tuple(params.attention.q_norm_weight_bf16),
        attn_kv_norm=tuple(params.attention.kv_norm_weight_bf16),
        index_weights=tuple(params.attention.indexer.weights_proj_bf16),
        wq_a_codes=tuple(params.attention.wq_a.w_codes),
        wq_a_scales=tuple(params.attention.wq_a.scale_b),
        wq_b_codes=tuple(params.attention.wq_b.w_codes),
        wq_b_scales=tuple(params.attention.wq_b.scale_b),
        wkv_codes=tuple(params.attention.wkv.w_codes),
        wkv_scales=tuple(params.attention.wkv.scale_b),
        wo_b_codes=tuple(params.attention.wo_b.w_codes),
        wo_b_scales=tuple(params.attention.wo_b.scale_b),
        wo_a=tuple(params.attention.wo_a.weight_bf16),
        index_wq_b_codes=tuple(params.attention.indexer.wq_b.w_codes),
        index_wq_b_scales=tuple(params.attention.indexer.wq_b.scale_b),
        sink=tuple(params.attention.sink_bits),
        budget=budget,
    )


@functools.lru_cache(maxsize=None)
def _material(shape, position, variant, mutation, early_index, capacity_rows,
              budget):
    state = fixture.synthetic_state(
        position, shape=shape, variant=variant, early_index=early_index)
    inputs = fixture.input_token(position, shape=shape)
    params = fixture.params(shape=shape, mutation=mutation)
    if early_index:
        params = dataclasses.replace(
            params, attention=dataclasses.replace(
                params.attention, indexer=dataclasses.replace(
                    params.attention.indexer,
                    weights_proj_bf16=(0,) * (shape[6] * shape[0]),
                ),
            ))
    return _from_parts(shape, position, inputs, state, params,
                       capacity_rows=capacity_rows, budget=budget)


def material(shape=SHAPE, position=3, *, variant=0, mutation=False,
             early_index=False, capacity_rows=0, budget=12288):
    """Return one deterministic material (cached by every encoding input)."""
    return _material(tuple(shape), position, variant, mutation, early_index,
                     capacity_rows, budget)


def material_from_state(state, position, shape=SHAPE, *, variant=0,
                        mutation=False, early_index=False, capacity_rows=0,
                        budget=12288, state_position=None):
    """Build a step whose committed prefix is the previous response state."""
    inputs = fixture.input_token(position, shape=shape)
    params = fixture.params(shape=shape, mutation=mutation)
    if early_index:
        params = dataclasses.replace(
            params, attention=dataclasses.replace(
                params.attention, indexer=dataclasses.replace(
                    params.attention.indexer,
                    weights_proj_bf16=(0,) * (shape[6] * shape[0]),
                ),
            ))
    return _from_parts(shape, position, inputs, state, params,
                       state_position=state_position,
                       capacity_rows=capacity_rows, budget=budget)


def empty_state(shape=SHAPE):
    """Return the canonical p=0 state with every valid prefix empty."""
    return fixture.synthetic_state(0, shape=tuple(shape))


def state_from_response(response):
    """Project a success response onto the six committed state fields."""
    return fixture.as_expected_state(
        fixture.STATE_TYPE(*(response[name] for name in STATE_FIELDS)))


def replace(material_value, **changes):
    return dataclasses.replace(material_value, **changes)


def _reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


def _params(material_value):
    shape = material_value.shape
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        shape)
    middle = groups * o_rank
    return impl.Ratio1AttentionRuntimeParams(
        kv=kv_impl.Ratio1KvParams(
            material_value.kv_wkv, material_value.kv_norm,
            material_value.kv_wk, material_value.kv_knorm),
        attention=attention_impl.Ratio1AttentionParams(
            wq_a=attention_impl.FP8Matrix(
                q_rank, hidden, material_value.wq_a_codes,
                material_value.wq_a_scales),
            q_norm_weight_bf16=material_value.q_norm,
            wq_b=attention_impl.FP8Matrix(
                heads * head_dim, q_rank, material_value.wq_b_codes,
                material_value.wq_b_scales),
            wkv=attention_impl.FP8Matrix(
                head_dim, hidden, material_value.wkv_codes,
                material_value.wkv_scales),
            kv_norm_weight_bf16=material_value.attn_kv_norm,
            indexer=attention_impl.FullIndexerParams(
                attention_impl.FP8Matrix(
                    index_heads * index_dim, q_rank,
                    material_value.index_wq_b_codes,
                    material_value.index_wq_b_scales),
                material_value.index_weights),
            wo_a=attention_impl.Bf16GroupedMatrix(
                groups, o_rank, heads * head_dim // groups,
                material_value.wo_a),
            wo_b=attention_impl.FP8Matrix(
                hidden, middle, material_value.wo_b_codes,
                material_value.wo_b_scales),
            sink_bits=material_value.sink,
        ),
    )


def _state(material_value):
    return impl.Ratio1AttentionRuntimeState(
        material_value.state_position, material_value.main_packed,
        material_value.main_scales, material_value.index_packed,
        material_value.index_scales, material_value.swa)


@functools.lru_cache(maxsize=None)
def trace_reference(material_value):
    """Evaluate the reviewed runtime once with trace enabled for one material."""
    try:
        result = impl._evaluate(
            material_value.input, material_value.position,
            _state(material_value), _params(material_value),
            shape=material_value.shape, observe=True,
            max_precision=material_value.budget,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _reference_error(error)}
    state, output = result.output.state, result.output.attention
    expected = {
        "state_position": state.next_position,
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa": tuple(state.swa_bf16),
        "hidden": tuple(output.hidden_bf16),
        "current_kv": tuple(output.current_kv_bf16),
        "selected": tuple(output.selection.selected),
        "pool_position": output.selection.pool.position,
        "pool_visible": output.selection.pool.visible_rows,
        "blocks": tuple(output.selection.pool.blocks),
        "qr": tuple(result.qr_bf16),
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
    hidden, q_rank, _, head_dim, _, _, _, index_dim = shape
    rows = material_value.rows
    local_rows = material_value.local_rows
    counts = {
        "state_position": None,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa": min(rows, WINDOW - 1) * head_dim,
        "hidden": hidden,
        "current_kv": head_dim,
        "selected": material_value.selected_capacity,
        "blocks": material_value.pool_capacity,
    }
    if trace:
        counts["qr"] = q_rank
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
    """Finite values and Inf match bitwise; only hidden NaN classifies by kind."""
    if name == "hidden":
        if len(actual) != len(expected):
            return False
        for got, want in zip(actual, expected):
            if is_bf16_nan(want):
                if not is_bf16_nan(got):
                    return False
            elif got != want:
                return False
        return True
    return actual == expected


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "Case", "ERROR_KINDS", "FLAGS", "HEAD2_SHAPE",
    "MODEL_SHAPE", "OUTPUT_FIELDS", "PAYLOAD_NAMES", "SCALAR_FIELDS", "SHAPE",
    "STATE_FIELDS", "SUMMARY_FIELDS", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS",
    "VERSION", "WIDE_SHAPE", "WINDOW", "empty_state", "expected_case",
    "expected_counts", "field_equal", "hexline", "is_bf16_nan", "material",
    "material_from_state", "parse", "replace", "state_from_response",
    "strict_json_loads", "trace_reference", "validate_summary",
)
