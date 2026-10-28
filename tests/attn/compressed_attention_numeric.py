#!/usr/bin/env python3
"""P0052 production compressed-attention fixtures and reference projection.

Numeric truth comes only from the reviewed composition core
``ref.compressed_attention._evaluate``.  One trace evaluation is cached per
material and projected onto both the ordinary and trace wire responses, so the
ordinary path never recomputes numeric work.  The wire protocol is the one
owned by the C++ executor: short field names and the fixed twenty-one-segment
payload order.
"""

import dataclasses
import functools
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import test_compressed_attention as reviewed  # noqa: E402
from ref import compressed_attention as impl  # noqa: E402

SHAPE = tuple(reviewed.SHAPE)
WIDE_SHAPE = (32, 32, 2, 96, 2, 32, 2, 96)
MODEL_SHAPE = tuple(reviewed.MODEL_SHAPE)
WINDOW = reviewed.WINDOW
TOPK = reviewed.TOPK
RATIO = 2
CONTEXT = impl._CONTEXT
VERSION = "compressed-attention-v1"

OUTPUT_FIELDS = ("hidden", "current_kv")
TRACE_FIELDS = (
    "qr", "projected_q", "projected_kv", "rotated_q", "rotated_kv",
    "kv_codes", "kv_scales", "selected", "candidates", "indices",
    "attention", "inverse",
)
SPARSE_SCALE_BITS = {
    64: 0x3E000000,
    96: 0x3DD105EC,
    512: 0x3D3504F3,
}
WIDTHS = {
    "hidden": 4, "current_kv": 4, "qr": 4, "projected_q": 4,
    "projected_kv": 4, "rotated_q": 4, "rotated_kv": 4, "kv_codes": 2,
    "kv_scales": 2, "selected": 8, "candidates": 4, "indices": 8,
    "attention": 4, "inverse": 4,
}

PAYLOAD_NAMES = (
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "q_norm", "kv_norm", "index_weights", "wq_a_codes",
    "wq_a_scales", "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales",
    "wo_b_codes", "wo_b_scales", "wo_a", "index_wq_b_codes",
    "index_wq_b_scales", "sink",
)

ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) "
    r"workspace=([01]) formal=([01]) trace=([01])$")
OK_PREFIX = f"{VERSION} ok"


def hexline(values, width):
    """Reject an out-of-range value before any narrowing to the wire width."""
    limit = 1 << (4 * width)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or \
                not 0 <= value < limit:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
    return "".join(f"{value:0{width}x}" for value in values)


def _fp32_fraction(bits):
    """Decode one finite positive FP32 bit pattern as an exact rational."""
    exponent = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent == 0:
        significand, exponent = fraction, -149
    else:
        significand, exponent = 0x800000 | fraction, exponent - 150
    return (Fraction(significand << exponent) if exponent >= 0
            else Fraction(significand, 1 << -exponent))


def certified_sparse_scale(head_dim):
    """Certify ``1/sqrt(head_dim)`` by exact squares and midpoint decisions.

    The comparison never takes a floating square root: every candidate is
    decoded to a rational, squared exactly and compared with one.  The private
    widths are probes for the shared core only; they add no model contract.
    """
    if head_dim not in SPARSE_SCALE_BITS:
        raise ValueError("head_dim has no certified private sparse scale")
    low, high = 0, 0x3F800000
    while low < high:
        middle = (low + high + 1) // 2
        if head_dim * _fp32_fraction(middle) ** 2 <= 1:
            low = middle
        else:
            high = middle - 1
    if head_dim * _fp32_fraction(low) ** 2 == 1:
        return low
    upper = low + 1
    midpoint = (_fp32_fraction(low) + _fp32_fraction(upper)) / 2
    comparison = head_dim * midpoint * midpoint
    if comparison < 1:
        return upper
    if comparison > 1:
        return low
    return low if low & 1 == 0 else upper


def verify_sparse_scales():
    """Return the certified widths after checking every private constant."""
    for head_dim, expected in SPARSE_SCALE_BITS.items():
        if certified_sparse_scale(head_dim) != expected:
            raise AssertionError(
                f"private sparse scale for L={head_dim} is not certified")
    return tuple(SPARSE_SCALE_BITS)


@dataclasses.dataclass(frozen=True)
class Material:
    """Every read-only payload of one private compressed-attention call."""

    shape: tuple
    position: int
    input: tuple
    swa: tuple
    main_packed: tuple
    main_scales: tuple
    index_packed: tuple
    index_scales: tuple
    q_norm: tuple
    kv_norm: tuple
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
        return (self.position + 1) // RATIO

    @property
    def local_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def selected_capacity(self):
        return min(TOPK, self.rows)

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
            ("q_norm", self.q_norm, 4),
            ("kv_norm", self.kv_norm, 4),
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

    def line(self):
        m = self.material
        header = (
            f"{VERSION} op=evaluate shape={m.token()} "
            f"position={m.position} trace={int(self.trace)} "
            f"variant={self.variant} budget={m.budget}")
        payload = " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in m.segments())
        return header + " : " + payload


@functools.lru_cache(maxsize=None)
def _material(shape, position, mutation, zero, budget):
    x, _, history, params = reviewed.fixture(
        position, shape=shape, zero=zero, mutation=mutation)
    width = shape[2] * shape[3] // shape[4]
    return Material(
        shape=shape,
        position=position,
        input=tuple(x),
        swa=tuple(history.swa_bf16),
        main_packed=tuple(history.main_packed),
        main_scales=tuple(history.main_scales),
        index_packed=tuple(history.index.packed),
        index_scales=tuple(history.index.scales),
        q_norm=tuple(params.q_norm_weight_bf16),
        kv_norm=tuple(params.kv_norm_weight_bf16),
        index_weights=tuple(params.indexer.weights_proj_bf16),
        wq_a_codes=tuple(params.wq_a.w_codes),
        wq_a_scales=tuple(params.wq_a.scale_b),
        wq_b_codes=tuple(params.wq_b.w_codes),
        wq_b_scales=tuple(params.wq_b.scale_b),
        wkv_codes=tuple(params.wkv.w_codes),
        wkv_scales=tuple(params.wkv.scale_b),
        wo_b_codes=tuple(params.wo_b.w_codes),
        wo_b_scales=tuple(params.wo_b.scale_b),
        wo_a=tuple(params.wo_a.weight_bf16),
        index_wq_b_codes=tuple(params.indexer.wq_b.w_codes),
        index_wq_b_scales=tuple(params.indexer.wq_b.scale_b),
        sink=tuple(params.sink_bits),
        budget=budget,
    )


def material(shape=SHAPE, position=3, *, mutation=False, zero=False,
             budget=12288):
    """Return one deterministic private-shape material (cached)."""
    return _material(tuple(shape), position, mutation, zero, budget)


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
    return impl.CompressedAttentionParams(
        wq_a=impl.FP8Matrix(
            q_rank, hidden, material_value.wq_a_codes,
            material_value.wq_a_scales),
        q_norm_weight_bf16=material_value.q_norm,
        wq_b=impl.FP8Matrix(
            heads * head_dim, q_rank, material_value.wq_b_codes,
            material_value.wq_b_scales),
        wkv=impl.FP8Matrix(
            head_dim, hidden, material_value.wkv_codes,
            material_value.wkv_scales),
        kv_norm_weight_bf16=material_value.kv_norm,
        indexer=impl.FullIndexerParams(
            impl.FP8Matrix(
                index_heads * index_dim, q_rank,
                material_value.index_wq_b_codes,
                material_value.index_wq_b_scales),
            material_value.index_weights),
        wo_a=impl.Bf16GroupedMatrix(
            groups, o_rank, heads * head_dim // groups,
            material_value.wo_a),
        wo_b=impl.FP8Matrix(
            hidden, groups * o_rank, material_value.wo_b_codes,
            material_value.wo_b_scales),
        sink_bits=material_value.sink,
    )


def _history(material_value):
    return impl.CompressedAttentionHistory(
        material_value.swa,
        material_value.main_packed,
        material_value.main_scales,
        impl.FullIndexerHistory(
            material_value.index_packed, material_value.index_scales),
    )


def invoke(material_value, *, observe):
    """Call only the reviewed composition core, never the independent oracle."""
    return impl._evaluate(
        material_value.input, material_value.position, _history(material_value),
        _params(material_value), observe=observe,
        shape=material_value.shape, max_precision=material_value.budget,
    )


@functools.lru_cache(maxsize=None)
def trace_reference(material_value):
    """Evaluate the reviewed core once with trace enabled for one material."""
    try:
        result = invoke(material_value, observe=True)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _reference_error(error)}
    expected = {
        "hidden": tuple(result.output.hidden_bf16),
        "current_kv": tuple(result.output.current_kv_bf16),
    }
    for name in TRACE_FIELDS:
        expected[name] = tuple(getattr(result, f"{name}_bf16", ())) \
            if name not in ("kv_codes", "kv_scales", "selected", "indices") \
            else tuple(getattr(result, name))
    return expected


def expected_case(case):
    """Project the cached trace onto one ordinary or trace wire expectation."""
    if case.expected_error is not None:
        return {
            "error": case.expected_error,
            "workspace": 0 if case.external else None,
            "formal": 0,
            "trace": 0,
        }
    reference = trace_reference(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the upper reference: "
            f"{reference['error']}")
    expected = {"n": len(reference["selected"])}
    for name in OUTPUT_FIELDS:
        expected[name] = reference[name]
    if case.trace:
        for name in TRACE_FIELDS:
            expected[name] = reference[name]
    return expected


def expected_counts(material_value, trace):
    shape = material_value.shape
    hidden, q_rank, heads, head_dim, _, _, _, _ = shape
    local = material_value.local_rows
    source_rows = local + 1
    selected = material_value.selected_capacity
    local_slots = 1 if material_value.position == 0 else WINDOW
    counts = {
        "hidden": hidden,
        "current_kv": head_dim,
    }
    if trace:
        counts.update({
            "qr": q_rank,
            "projected_q": heads * head_dim,
            "projected_kv": head_dim,
            "rotated_q": heads * head_dim,
            "rotated_kv": head_dim,
            "kv_codes": head_dim,
            "kv_scales": head_dim // 32,
            "selected": selected,
            "candidates": (source_rows + selected) * head_dim,
            "indices": local_slots + selected,
            "attention": heads * head_dim,
            "inverse": heads * head_dim,
        })
    return counts


def parse(case, line):
    """Parse one executor line, checking field order, width and count."""
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {
            "error": match.group(1),
            "workspace": int(match.group(2)),
            "formal": int(match.group(3)),
            "trace": int(match.group(4)),
        }
    segments = line.split(" ; ")
    if not segments or segments[0] != OK_PREFIX:
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    names = list(OUTPUT_FIELDS) + (list(TRACE_FIELDS) if case.trace else [])
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    counts = expected_counts(case.material, case.trace)
    result = {}
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = WIDTHS[name]
        if not re.fullmatch(r"[0-9a-f]*", payload) or len(payload) % width:
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if name in ("selected", "indices"):
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    return result


__all__ = (
    "CONTEXT", "Case", "ERROR_KINDS", "Material", "MODEL_SHAPE",
    "OUTPUT_FIELDS", "PAYLOAD_NAMES", "RATIO", "SHAPE", "SPARSE_SCALE_BITS",
    "TOPK", "TRACE_FIELDS", "VERSION", "WIDE_SHAPE", "WINDOW",
    "certified_sparse_scale", "expected_case", "expected_counts", "hexline",
    "invoke", "material", "parse", "replace", "trace_reference",
    "verify_sparse_scales",
)
