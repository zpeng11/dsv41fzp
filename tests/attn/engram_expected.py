#!/usr/bin/env python3
"""P0045 independent Engram consumption expectations.

Reuses accepted expectation components only (exact Fraction formats, quant /
FP8 dot / mHC nonlinear / router sqrt); never imports ref/engram.py.  Each
stage consumes the previous expected bits, and ``sqrt_bits`` is the unsigned
clamped magnitude.  Directed fault variants replay completed wrong wirings.
"""

import sys
from collections import namedtuple
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT, _ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import test_act_quant as quant_expected  # noqa: E402
import test_formats as fmt  # noqa: E402
import test_fp8_compute as dot_expected  # noqa: E402
import test_router as router_expected  # noqa: E402

Shape = namedtuple("Shape", "h d c j t")
MODEL = Shape(4, 5120, 24, 256, 384_006_168)
SMALL = Shape(4, 32, 2, 32, 384_006_168)
NORM_EPS = mhc_expected.NORM_EPS
CLAMP = Fraction(1, 10 ** 6)
_SIGN = 0x80000000
_INF32 = 0x7F800000
_STATISTIC_LIMIT = 1 << 24

OUTPUT_FIELD = "output_bf16"
TRACE_FIELDS = (
    "output_bf16", "rows_bf16", "kv_bf16", "h_mean_bits",
    "h_denominator_bits", "h_inverse_bits", "key_mean_bits",
    "key_denominator_bits", "key_inverse_bits", "rstd_bits",
    "dot_accumulator_bits", "dot_rstd_bits", "dot_bits", "sqrt_bits",
    "gate_bits", "merged_bits",
)


def fp32(exact, negative_zero=False):
    return mhc_expected.fp32(exact, negative_zero)


def bf16_of(bits):
    return mhc_expected.bf16_of(bits)


def widen(bits):
    return bits << 16


def finite32(bits):
    return (bits & 0x7FFFFFFF) < _INF32


def checked_shape(shape):
    """Read the private ``(h, d, c, j, t)`` dimensions without importing the reference."""
    names = ("h", "d", "c", "j", "t")
    if all(hasattr(shape, name) for name in names):
        values = tuple(getattr(shape, name) for name in names)
    else:
        values = tuple(shape)
    if len(values) != len(names):
        raise ValueError("shape must contain h, d, c, j and t")
    for name, value in zip(names, values):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    h, depth, columns, width, rows = values
    if depth > _STATISTIC_LIMIT:
        raise ValueError("D must be at most 2**24")
    if depth % 32 or width % 32:
        raise ValueError("D and J must be positive multiples of 32")
    return h, depth, columns, width, rows


def fixed_scale(width):
    """``a = R(real(1/sqrt(D)))`` via the accepted independent rsqrt lattice search."""
    return mhc_expected.rsqrt_bits(fp32(Fraction(width)))


def clamp_bits():
    """``c = R(10^-6)`` from the official Engram clamp constant."""
    return fp32(CLAMP)


def sqrt_bits(bits):
    """``R(real(sqrt(x)))`` for a nonnegative finite FP32 encoding."""
    if bits & _SIGN:
        raise ValueError("sqrt expectation operand must be nonnegative")
    return router_expected.expected_sqrt(bits)


def dequant_row(codes, scales):
    """E4M3FN x exact power-of-two E8M0 scale, BF16 landing, signed zeros kept."""
    row = []
    for index, code in enumerate(codes):
        value = fmt.expected_e4m3fn(code)
        factor = fmt.expected_e8m0(scales[index // 32])
        if value is None or factor is None:
            raise ValueError("Engram row codes must be finite E4M3FN/E8M0")
        product = value * factor
        bits = fmt.nearest_fp32_bits(
            product,
            negative_zero=bool(code & 0x80) if product == 0 else False,
        )
        row.append(fmt.nearest_bf16_bits(bits))
    return tuple(row)


def dequant_rows(w_codes, scales, *, shape, fault=None):
    """Reconstruct every selected row in the caller's column order."""
    _h, _depth, columns, width, _rows = checked_shape(shape)
    stride = width // 32
    codes = tuple(w_codes)
    factors = tuple(scales)
    if fault == "column-reverse":
        order = range(columns - 1, -1, -1)
    else:
        order = range(columns)
    rows = []
    for column in order:
        source = (column + 1) % columns if fault == "scale-column-offset" else column
        rows.extend(dequant_row(
            codes[column * width:(column + 1) * width],
            factors[source * stride:(source + 1) * stride],
        ))
    return tuple(rows)


def quantize_row(bits):
    """Independent dynamic activation quantization of the concatenated rows."""
    _trace, codes, scales = quant_expected.expected_trace(tuple(bits))
    return codes, scales


def linear_outputs(codes, scales, matrix):
    """Independent FP8 row traversal with [row // 32, block] scale selection."""
    stride = matrix.k // 32
    output = []
    for row in range(matrix.n):
        start = row * matrix.k
        band = (row // 32) * stride
        _blocks, _acc, bf16_bits = dot_expected.expected_trace(
            tuple(codes), tuple(matrix.w_codes[start:start + matrix.k]),
            tuple(scales), tuple(matrix.scale_b[band:band + stride]),
        )
        output.append(bf16_bits)
    return tuple(output)


def projected_kv(rows_bf16, matrix):
    """Quantize the concatenated rows once, then evaluate every wkv output row."""
    codes, scales = quantize_row(rows_bf16)
    return codes, scales, linear_outputs(codes, scales, matrix)


def _statistics(values, *, divisor=None):
    """``mean = R(S([R(x*x)])/D)``, ``denominator = R(mean+en)``, ``inverse = rsqrt``."""
    squares = [mhc_expected.mul_bits(bits, bits) for bits in values]
    total = mhc_expected.sequential_sum(squares)
    mean = mhc_expected.div_bits(
        total, fp32(Fraction(len(values) if divisor is None else divisor)))
    denominator = mhc_expected.add_bits(mean, fp32(NORM_EPS))
    return mean, denominator, mhc_expected.rsqrt_bits(denominator)


def expected_gate(dot_bits, *, fault=None):
    """Return the clamped magnitude, unsigned root, signed sigmoid argument and gate."""
    magnitude = dot_bits & 0x7FFFFFFF
    if fault == "omit-clamp":
        clamped = magnitude
    else:
        clamped = magnitude if magnitude > clamp_bits() else clamp_bits()
    root = sqrt_bits(clamped)
    signed = root if fault == "drop-sign" else root | (dot_bits & _SIGN)
    if fault == "gate-half":
        gate = fp32(Fraction(1, 2))
    elif fault == "gate-one":
        gate = fp32(Fraction(1))
    else:
        gate = mhc_expected.sigmoid_bits(signed)
    return clamped, root, signed, gate


def expected_chain(residual_bf16, hash_ids, w_codes, scales, wkv,
                   q_weight_bf16, k_weight_bf16, *, shape=MODEL,
                   fault=None):
    """Evaluate the complete contracted chain and every traced seam."""
    h, depth, columns, width, _table = checked_shape(shape)
    flat = h * depth
    key_length = columns * width
    kv_len = (h + 1) * depth
    if len(residual_bf16) != flat:
        raise ValueError("residual length must be H*D")
    if len(hash_ids) != columns:
        raise ValueError("hash_ids length must be C")
    if len(q_weight_bf16) != flat or len(k_weight_bf16) != flat:
        raise ValueError("gate weights must be H*D")
    if len(w_codes) != key_length or len(scales) != columns * (width // 32):
        raise ValueError("row materials do not match the shape")
    if (wkv.n, wkv.k) != (kv_len, key_length):
        raise ValueError("wkv shape must be [N, K]")

    rows_bf16 = dequant_rows(w_codes, scales, shape=shape, fault=fault)
    _codes, _input_scales, kv_bf16 = projected_kv(rows_bf16, wkv)
    if len(kv_bf16) != kv_len:
        raise ValueError("wkv output length must be N")
    if fault == "value-split-offset":
        kv_bf16 = kv_bf16[:flat] + kv_bf16[flat - 1:kv_len - 1]
    elif fault == "shared-value-first":
        kv_bf16 = kv_bf16[:flat] + (kv_bf16[flat],) * (kv_len - flat)

    key_bf16 = kv_bf16[:flat]
    value_bf16 = kv_bf16[flat:kv_len]
    value = tuple(widen(bits) for bits in value_bf16)
    residual = tuple(widen(bits) for bits in residual_bf16)

    if fault == "merge-statistics":
        shared_h = tuple(residual)
        shared_k = tuple(widen(bits) for bits in key_bf16)
        h_mean_shared = mhc_expected.div_bits(
            mhc_expected.sequential_sum(
                [mhc_expected.mul_bits(bits, bits) for bits in shared_h]),
            fp32(Fraction(flat)))
        k_mean_shared = mhc_expected.div_bits(
            mhc_expected.sequential_sum(
                [mhc_expected.mul_bits(bits, bits) for bits in shared_k]),
            fp32(Fraction(flat)))

    q_values = tuple(widen(bits) for bits in q_weight_bf16)
    k_values = tuple(widen(bits) for bits in k_weight_bf16)
    if fault == "q-identity":
        q_values = (widen(0x3F80),) * flat
    if fault == "k-identity":
        k_values = (widen(0x3F80),) * flat

    scale = fixed_scale(depth)
    epsilon = fp32(NORM_EPS)

    h_mean, h_denominator, h_inverse = [], [], []
    key_mean, key_denominator, key_inverse = [], [], []
    rstd_bits, dot_accumulator, dot_rstd, dot_values = [], [], [], []
    root_bits, gate_bits, merged_bits = [], [], []

    for copy in range(h):
        h_row = residual[copy * depth:(copy + 1) * depth]
        key_row = [widen(bits) for bits in key_bf16[copy * depth:(copy + 1) * depth]]
        q_row = q_values[copy * depth:(copy + 1) * depth]
        k_row = k_values[copy * depth:(copy + 1) * depth]

        if fault == "merge-statistics":
            mean_h = h_mean_shared
            mean_k = k_mean_shared
            denominator_h = mhc_expected.add_bits(mean_h, epsilon)
            denominator_k = mhc_expected.add_bits(mean_k, epsilon)
            inverse_h = mhc_expected.rsqrt_bits(denominator_h)
            inverse_k = mhc_expected.rsqrt_bits(denominator_k)
        else:
            divisor = flat if fault == "mean-divisor-flat" else None
            mean_h, denominator_h, inverse_h = _statistics(h_row, divisor=divisor)
            mean_k, denominator_k, inverse_k = _statistics(key_row, divisor=divisor)

        rstd = inverse_h if fault == "single-rstd" else \
            mhc_expected.mul_bits(inverse_h, inverse_k)

        terms = []
        for channel in range(depth):
            product = mhc_expected.mul_bits(q_row[channel], k_row[channel])
            weighted = mhc_expected.mul_bits(h_row[channel], product)
            terms.append(mhc_expected.mul_bits(weighted, key_row[channel]))
        if fault == "reverse-reduction":
            terms.reverse()
        accumulator = mhc_expected.sequential_sum(terms)
        if fault == "omit-rstd":
            scaled_by_rstd = accumulator
            dot = mhc_expected.mul_bits(accumulator, scale)
        else:
            scaled_by_rstd = mhc_expected.mul_bits(accumulator, rstd)
            dot = mhc_expected.mul_bits(scaled_by_rstd, scale)

        clamped, root, _signed, gate = expected_gate(dot, fault=fault)

        for channel in range(depth):
            shared = value[0] if fault == "shared-value-first" else value[channel]
            if fault == "omit-gate":
                merged = mhc_expected.add_bits(h_row[channel], shared)
            else:
                merged = mhc_expected.add_bits(
                    h_row[channel], mhc_expected.mul_bits(gate, shared))
            merged_bits.append(merged)

        h_mean.append(mean_h)
        h_denominator.append(denominator_h)
        h_inverse.append(inverse_h)
        key_mean.append(mean_k)
        key_denominator.append(denominator_k)
        key_inverse.append(inverse_k)
        rstd_bits.append(rstd)
        dot_accumulator.append(accumulator)
        dot_rstd.append(scaled_by_rstd)
        dot_values.append(dot)
        root_bits.append(root)
        gate_bits.append(gate)

    output = tuple(bf16_of(bits) for bits in merged_bits)
    return {
        OUTPUT_FIELD: output,
        "rows_bf16": rows_bf16,
        "kv_bf16": kv_bf16,
        "h_mean_bits": tuple(h_mean),
        "h_denominator_bits": tuple(h_denominator),
        "h_inverse_bits": tuple(h_inverse),
        "key_mean_bits": tuple(key_mean),
        "key_denominator_bits": tuple(key_denominator),
        "key_inverse_bits": tuple(key_inverse),
        "rstd_bits": tuple(rstd_bits),
        "dot_accumulator_bits": tuple(dot_accumulator),
        "dot_rstd_bits": tuple(dot_rstd),
        "dot_bits": tuple(dot_values),
        "sqrt_bits": tuple(root_bits),
        "gate_bits": tuple(gate_bits),
        "merged_bits": tuple(merged_bits),
    }
