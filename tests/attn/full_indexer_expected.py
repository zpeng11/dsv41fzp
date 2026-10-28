#!/usr/bin/env python3
"""P0051 independent expectations for the single-query Full indexer.

The chain consumes only accepted independent expectation components:

* ``tests/core/bf16_grouped_expected.expected_grouped`` for the mixing weights,
* ``tests/core/rope_expected`` for the certified YaRN factors and rotation,
* ``tests/attn/compressed_kv_expected.expected_fp4_quant`` for index_qk packing.

The FP8 activation quantization and block-scaled Q projection are rebuilt here
from exact rationals and the independent ``tests/quant/test_formats`` bit-field
definitions.  Scores, selection, stage landings and every composed seam are
likewise derived from exact arithmetic.  No numerical helper from ``ref/`` is
imported, no host floating-point operation forms an expectation, and no
expectation calls the module under test.
"""

import bisect
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import rope_expected  # noqa: E402
import test_formats as fmt  # noqa: E402

SIGN32 = 0x80000000
INF32 = 0x7F800000
MAX32 = 0x7F7FFFFF
INF16 = 0x7F80
ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = rope_expected.CONTEXT
TOPK = 512
MIXING_SCALE_BITS = 0x3C800000
MIXING_SCALE = Fraction(1, 64)

TRACE_FIELDS = ("output", "q_projected_bf16", "q_rotated_bf16", "q_packed",
                "q_scales", "weights_projected_bf16", "weights_scaled_bf16",
                "score_bf16")
FAULTS = ("qr-uses-x", "weights-use-qr", "query-position", "slot-position",
          "index-main-profile", "mix-scale", "truncate-stage-bf16",
          "truncate-dot", "truncate-weighted", "truncate-headsum",
          "skip-dot-bf16", "fp32-reduction", "tie-high", "keep-rank-order")

_E2M1 = tuple(fmt.expected_e2m1(code) for code in range(8))
_E4M3 = tuple(fmt.expected_e4m3fn(code) for code in range(0x7F))
_AMAX_FLOOR = 0x38D1B717
_INVERSE_448 = 0x3B124925
_CLAMP_448 = 0x43E00000


def _encode_e4m3(bits):
    """Nearest E4M3FN code for one clamped binary32 pattern, ties to even."""
    sign = (bits >> 24) & 0x80
    magnitude_bits = bits & 0x7FFFFFFF
    if magnitude_bits == 0:
        return sign
    magnitude = fmt.expected_binary(magnitude_bits, 23)
    index = bisect.bisect_left(_E4M3, magnitude)
    if index == len(_E4M3):
        raise ValueError("clamped activation exceeds the E4M3FN maximum")
    if _E4M3[index] == magnitude:
        code = index
    else:
        lower = index - 1
        lower_distance = magnitude - _E4M3[lower]
        upper_distance = _E4M3[index] - magnitude
        if lower_distance < upper_distance:
            code = lower
        elif upper_distance < lower_distance:
            code = index
        else:
            code = lower if lower % 2 == 0 else index
    return sign | code


def _act_quant(bf16_bits):
    """Independent one-row BF16 to E4M3FN/E8M0 activation quantization."""
    bits = tuple(bf16_bits)
    if not bits or len(bits) % 32:
        raise ValueError("activation length must be positive and divisible by 32")
    codes, scales = [], []
    inverse = fmt.expected_binary(_INVERSE_448, 23)
    for offset in range(0, len(bits), 32):
        group = bits[offset:offset + 32]
        amax = max((code & 0x7FFF) << 16 for code in group)
        bounded = max(amax, _AMAX_FLOOR)
        product = _fp32_bits(fmt.expected_binary(bounded, 23) * inverse)
        _require_finite_fp32(product, "activation scale product")
        exponent = ((product >> 23) & 0xFF) - 127 + bool(product & 0x7FFFFF)
        scales.append(exponent + 127)
        for code in group:
            sign = 0x80000000 if code & 0x8000 else 0
            magnitude = code & 0x7FFF
            if magnitude == 0:
                codes.append(sign >> 24)
                continue
            value = fmt.expected_binary(magnitude << 16, 23)
            exact = -value if sign else value
            quotient = _fp32_bits(exact * _power2(-exponent))
            _require_finite_fp32(quotient, "activation quotient")
            if (quotient & 0x7FFFFFFF) > _CLAMP_448:
                quotient = (quotient & SIGN32) | _CLAMP_448
            codes.append(_encode_e4m3(quotient))
    return tuple(codes), tuple(scales)


def _fp8_product(a_code, w_code):
    negative = bool((a_code ^ w_code) & 0x80)
    exact = _E4M3[a_code & 0x7F] * _E4M3[w_code & 0x7F]
    if negative:
        exact = -exact
    return _fp32_bits(exact, exact == 0 and negative)


def _fp8_add(left, right):
    exact = _value_fp32(left) + _value_fp32(right)
    negative_zero = exact == 0 and bool(left & right & SIGN32)
    result = _fp32_bits(exact, negative_zero)
    _require_finite_fp32(result, "FP8 block accumulation")
    return result


def _fp8_scale(bits, code):
    if not 0 <= code <= 0xFE:
        raise ValueError("FP8 scale code is not a finite power of two")
    if (bits & 0x7FFFFFFF) == 0:
        return bits
    result = _fp32_bits(_value_fp32(bits) * _power2(code - 127))
    _require_finite_fp32(result, "FP8 scaled block")
    return result


def _fp8_dot(a_codes, w_codes, scale_a, scale_b):
    """Independent block-scaled FP8 dot for the expectation's finite-output domain.

    A non-finite intermediate is rejected here because it cannot belong to a
    successful expectation; the runtime failure boundary itself is exercised
    directly against the core, not inferred from this helper.
    """
    if len(a_codes) != len(w_codes) or len(a_codes) % 32:
        raise ValueError("FP8 dot operands must share a positive K multiple of 32")
    if len(scale_a) != len(a_codes) // 32 or len(scale_b) != len(scale_a):
        raise ValueError("FP8 block-scale lengths must equal K/32")
    if any(code in (0x7F, 0xFF) for code in a_codes + w_codes):
        raise ValueError("FP8 dot does not accept NaN codes")
    accumulator = 0
    for block in range(len(scale_a)):
        dot = 0
        for index in range(32 * block, 32 * block + 32):
            product = _fp8_product(a_codes[index], w_codes[index])
            _require_finite_fp32(product, "FP8 product")
            dot = _fp8_add(dot, product)
        after_a = _fp8_scale(dot, scale_a[block])
        scaled = _fp8_scale(after_a, scale_b[block])
        accumulator = _fp8_add(accumulator, scaled)
    converted = fmt.nearest_bf16_bits(accumulator)
    if not _finite_bf16(converted):
        raise ValueError("FP8 dot produced a non-finite BF16 result")
    return accumulator, converted


def _certify_mixing_scale():
    """Certify 2**-6 as the RNE binary32 result of 128**-1/2 * 32**-1/2."""
    exact = Fraction(1, 4096)
    if Fraction(1, 64) ** 2 != exact:
        raise ArithmeticError("the fixed mixing-scale square relation failed")
    if fmt.expected_binary(MIXING_SCALE_BITS, 23) != MIXING_SCALE:
        raise ArithmeticError("the embedded mixing-scale bits are not 2**-6")
    below = fmt.expected_binary(MIXING_SCALE_BITS - 1, 23)
    above = fmt.expected_binary(MIXING_SCALE_BITS + 1, 23)
    if not ((below + MIXING_SCALE) / 2) ** 2 < exact < \
            ((MIXING_SCALE + above) / 2) ** 2:
        raise ArithmeticError("2**-6 is not the nearest binary32 square root")


_certify_mixing_scale()


def _power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else \
        Fraction(1, 1 << -exponent)


def _fp32_bits(exact, negative_zero=False):
    """Round an exact dyadic rational to binary32 bits with RNE and gradual underflow."""
    exact = exact if isinstance(exact, Fraction) else Fraction(exact)
    sign = SIGN32 if exact < 0 or (exact == 0 and negative_zero) else 0
    magnitude = abs(exact)
    if magnitude == 0:
        return sign
    numerator, denominator = magnitude.numerator, magnitude.denominator
    if denominator & (denominator - 1):
        raise ArithmeticError("expected arithmetic produced a non-dyadic value")
    exponent = 1 - denominator.bit_length()
    bit_length = numerator.bit_length()
    top = exponent + bit_length - 1
    if top > 127:
        return sign | INF32
    if top >= -126:
        shift = bit_length - 24
        if shift > 0:
            dropped = numerator & ((1 << shift) - 1)
            midpoint = 1 << (shift - 1)
            rounded = numerator >> shift
            if dropped > midpoint or (dropped == midpoint and rounded & 1):
                rounded += 1
            if rounded == 1 << 24:
                rounded >>= 1
                top += 1
        else:
            rounded = numerator << -shift
        if top > 127:
            return sign | INF32
        return sign | ((top + 127) << 23) | (rounded & 0x7FFFFF)
    shift = -149 - exponent
    if shift > 0:
        dropped = numerator & ((1 << shift) - 1)
        midpoint = 1 << (shift - 1)
        rounded = numerator >> shift
        if dropped > midpoint or (dropped == midpoint and rounded & 1):
            rounded += 1
    else:
        rounded = numerator << -shift
    if rounded >= 1 << 23:
        return sign | 0x00800000 | (rounded & 0x7FFFFF)
    return sign | rounded


def _finite_fp32(bits):
    return (bits & 0x7FFFFFFF) < INF32


def _finite_bf16(bits):
    return (bits & 0x7FFF) < INF16


def _require_finite_fp32(bits, name):
    if not _finite_fp32(bits):
        raise ValueError(f"{name} is non-finite")


def _require_finite_bf16(row, name):
    if any(not _finite_bf16(bits) for bits in row):
        raise ValueError(f"{name} contains non-finite BF16 values")


def _bf16_landing(bits, name, *, truncate=False):
    out = (bits >> 16) & 0xFFFF if truncate else fmt.nearest_bf16_bits(bits)
    if not _finite_bf16(out):
        raise ValueError(f"{name} BF16 landing is non-finite")
    return out


def _value_bf16(bits):
    if not _finite_bf16(bits):
        raise ValueError("finite BF16 expected")
    return fmt.expected_binary(bits, 7)


def _value_fp32(bits):
    _require_finite_fp32(bits, "FP32 operand")
    return fmt.expected_binary(bits, 23)


def _dimension(value, name, minimum, multiple):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < minimum or value % multiple:
        raise ValueError(f"{name} has an unsupported private shape")
    return value


def _sequence(value, name):
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    return tuple(value)


def _matrix_shape(matrix, heads, q_rank, index_head_dim):
    for attribute in ("n", "k", "w_codes", "scale_b"):
        if not hasattr(matrix, attribute):
            raise TypeError("wq_b must be an FP8 matrix descriptor")
    n, k = matrix.n, matrix.k
    if not isinstance(n, int) or isinstance(n, bool) or \
            not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("matrix dimensions must be integers")
    if (n, k) != (heads * index_head_dim, q_rank):
        raise ValueError("wq_b shape does not match the Full indexer layout")
    codes = _sequence(matrix.w_codes, "wq_b.w_codes")
    scales = _sequence(matrix.scale_b, "wq_b.scale_b")
    if len(codes) != n * k or len(scales) != (n // 32) * (k // 32):
        raise ValueError("wq_b payload lengths do not match its dimensions")
    return codes, scales


def _reconstruct_index(packed, scales):
    """Rebuild one index_qk row; E8M0 codes 0..254 are all legal powers of two."""
    packed, scales = tuple(packed), tuple(scales)
    if len(packed) * 2 != len(scales) * 32:
        raise ValueError("packed and scale lengths do not describe one index row")
    result = []
    for group, code in enumerate(scales):
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError("scale codes must be integers")
        if not 0 <= code <= 0xFE:
            raise ValueError("index scale code is not a finite power of two")
        scale = _power2(code - 127)
        for index in range(32):
            byte = packed[group * 16 + index // 2]
            if not isinstance(byte, int) or isinstance(byte, bool) or \
                    not 0 <= byte <= 0xFF:
                raise TypeError("packed bytes must be integers")
            nibble = byte & 0xF if index % 2 == 0 else byte >> 4
            magnitude = _E2M1[nibble & 7]
            negative = bool(nibble & 8)
            exact = (-magnitude if negative else magnitude) * scale
            bits = _fp32_bits(exact, negative and magnitude == 0)
            converted = fmt.nearest_bf16_bits(bits)
            if not _finite_bf16(converted):
                raise ValueError("history BF16 reconstruction is non-finite")
            result.append(converted)
    return tuple(result)


def _reconstruct_main(packed, scales):
    packed, scales = tuple(packed), tuple(scales)
    if len(packed) * 2 != len(scales) * 16:
        raise ValueError("packed and scale lengths do not describe one main row")
    result = []
    for group, code in enumerate(scales):
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError("scale codes must be integers")
        scale = fmt.expected_e4m3fn(code)
        if scale is None or scale <= 0:
            raise ValueError("main scale code is not finite and positive")
        for index in range(16):
            byte = packed[group * 8 + index // 2]
            if not isinstance(byte, int) or isinstance(byte, bool) or \
                    not 0 <= byte <= 0xFF:
                raise TypeError("packed bytes must be integers")
            nibble = byte & 0xF if index % 2 == 0 else byte >> 4
            magnitude = _E2M1[nibble & 7]
            negative = bool(nibble & 8)
            exact = (-magnitude if negative else magnitude) * scale
            bits = _fp32_bits(exact, negative and magnitude == 0)
            converted = fmt.nearest_bf16_bits(bits)
            if not _finite_bf16(converted):
                raise ValueError("main BF16 reconstruction is non-finite")
            result.append(converted)
    return tuple(result)


def _reconstruct(packed, scales, profile):
    voice = _reconstruct_main if profile == "main_kv" else _reconstruct_index
    return voice(packed, scales)


def _history_rows(packed, scales, rows, index_head_dim, profile):
    if rows == 0:
        if packed or scales:
            raise ValueError("empty history must have no encoded rows")
        return ()
    stride = index_head_dim // (16 if profile == "main_kv" else 32)
    if len(packed) != rows * index_head_dim // 2 or \
            len(scales) != rows * stride:
        raise ValueError("history lengths do not match the derived row count")
    result = []
    for row in range(rows):
        data = packed[row * index_head_dim // 2:(row + 1) * index_head_dim // 2]
        codes = scales[row * stride:(row + 1) * stride]
        result.append(_reconstruct(data, codes, profile))
    return tuple(result)


def _fp8_projection(input_bf16, matrix):
    """Independent FP8 linear from the activation and block-dot expectations."""
    codes, input_scales = _act_quant(tuple(input_bf16))
    k, stride = matrix.k, matrix.k // 32
    output = []
    for row in range(matrix.n):
        offset = row * k
        scale_offset = (row // 32) * stride
        _, converted = _fp8_dot(
            codes,
            tuple(matrix.w_codes[offset:offset + k]),
            input_scales,
            tuple(matrix.scale_b[scale_offset:scale_offset + stride]),
        )
        output.append(converted)
    return tuple(output)


def _mixing_weights(input_bf16, dim, heads, weights_bf16, mix_scale,
                    fault):
    projected, _ = grouped_expected.expected_grouped(
        tuple(input_bf16), 1, heads, dim, tuple(weights_bf16))
    profile_fault = fault == "truncate-stage-bf16"
    scaled = []
    for bits in projected:
        exact = _value_bf16(bits) * mix_scale
        product = _fp32_bits(exact, exact == 0 and bool(bits & 0x8000))
        _require_finite_fp32(product, "scaled mixing-weight product")
        if profile_fault:
            converted = (product >> 16) & 0xFFFF
        else:
            converted = fmt.nearest_bf16_bits(product)
        if not _finite_bf16(converted):
            raise ValueError("scaled mixing weight is non-finite")
        scaled.append(converted)
    return projected, tuple(scaled)


def _score_slot(q_reconstructed, k_row, weights_scaled, heads, index_head_dim,
                fault=None):
    """One slot under the contracted per-head ordered reduction."""
    dot_truncate = fault in ("truncate-stage-bf16", "truncate-dot")
    weighted_truncate = fault in ("truncate-stage-bf16", "truncate-weighted")
    score_truncate = fault in ("truncate-stage-bf16", "truncate-headsum")
    head_sum = 0
    for head in range(heads):
        dot = 0
        for channel in range(index_head_dim):
            q_bits = q_reconstructed[head * index_head_dim + channel]
            k_bits = k_row[channel]
            exact = _value_bf16(q_bits) * _value_bf16(k_bits)
            product = _fp32_bits(
                exact, exact == 0 and bool((q_bits ^ k_bits) & 0x8000))
            _require_finite_fp32(product, "score product")
            dot_exact = _value_fp32(dot) + _value_fp32(product)
            dot = _fp32_bits(dot_exact, dot_exact == 0 and
                             bool(dot & product & SIGN32))
            _require_finite_fp32(dot, "score dot prefix")
        if fault == "skip-dot-bf16":
            relu_bits = dot if _value_fp32(dot) > 0 else 0
        else:
            dot_bf16 = _bf16_landing(dot, "score dot", truncate=dot_truncate)
            relu_bits = (dot_bf16 << 16) if _value_bf16(dot_bf16) > 0 else 0
        weight = weights_scaled[head] << 16
        weighted_exact = _value_fp32(relu_bits) * _value_fp32(weight)
        weighted = _fp32_bits(
            weighted_exact,
            weighted_exact == 0 and bool((relu_bits ^ weight) & SIGN32))
        _require_finite_fp32(weighted, "weighted score product")
        if fault == "fp32-reduction":
            contribution = weighted
        else:
            contribution = _bf16_landing(
                weighted, "weighted score", truncate=weighted_truncate) << 16
        head_exact = _value_fp32(head_sum) + _value_fp32(contribution)
        head_sum = _fp32_bits(
            head_exact,
            head_exact == 0 and bool(head_sum & contribution & SIGN32))
        _require_finite_fp32(head_sum, "head sum")
    return _bf16_landing(head_sum, "score", truncate=score_truncate)


def expected_score(q_reconstructed, k_row, weights_scaled, heads,
                   index_head_dim, fault=None):
    """Independent ``_score_row`` equivalence for direct seam tests."""
    return _score_slot(q_reconstructed, k_row, weights_scaled, heads,
                       index_head_dim, fault)


def score_value(bits):
    """Numeric value of one finite BF16 score, treating both zeros as equal."""
    return _value_bf16(bits)


def select_scores(scores, limit, fault=None):
    """Score-descending/slot-ascending selection, then ascending slot delivery."""
    scores = tuple(scores)
    if limit < 0 or limit > len(scores):
        raise ValueError("selection limit is outside the row count")
    values = tuple(score_value(bits) for bits in scores)
    if fault == "tie-high":
        order = sorted(range(len(scores)), key=lambda slot: (-values[slot], -slot))
    elif fault == "keep-rank-order":
        order = sorted(range(len(scores)), key=lambda slot: (-values[slot], slot))
        return tuple(order[:limit])
    else:
        order = sorted(range(len(scores)), key=lambda slot: (-values[slot], slot))
    return tuple(sorted(order[:limit]))


def expected_full_indexer(x_bf16, qr_bf16, position, history, params, *,
                          dim=32, q_rank=32, heads=2, index_head_dim=64,
                          max_precision=12288, fault=None):
    """Rebuild the public/private Full indexer and every contracted trace seam."""
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown Full indexer expectation fault")
    _dimension(dim, "dim", 1, 1)
    _dimension(q_rank, "q_rank", 32, 32)
    _dimension(heads, "heads", 1, 1)
    _dimension(index_head_dim, "index_head_dim", ROPE_DIM, 32)
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")

    x = _sequence(x_bf16, "x_bf16")
    qr = _sequence(qr_bf16, "qr_bf16")
    if len(x) != dim:
        raise ValueError("x_bf16 length must equal dim")
    if len(qr) != q_rank:
        raise ValueError("qr_bf16 length must equal q_rank")
    _require_finite_bf16(x, "x_bf16")
    _require_finite_bf16(qr, "qr_bf16")
    if not hasattr(params, "wq_b") or not hasattr(params, "weights_proj_bf16"):
        raise TypeError("params must describe wq_b and weights_proj_bf16")
    weights = _sequence(params.weights_proj_bf16, "weights_proj_bf16")
    if len(weights) != heads * dim:
        raise ValueError("weights_proj_bf16 length must equal heads*dim")
    _require_finite_bf16(weights, "weights_proj_bf16")
    _matrix_shape(params.wq_b, heads, q_rank, index_head_dim)
    if not hasattr(history, "packed") or not hasattr(history, "scales"):
        raise TypeError("history must describe packed and scales")
    packed = _sequence(history.packed, "history.packed")
    scales = _sequence(history.scales, "history.scales")

    profile = "main_kv" if fault == "index-main-profile" else "index_qk"
    rows = (position + 1) // 2
    if rows == 0:
        if packed or scales:
            raise ValueError("empty history must be empty")
        return {name: () for name in TRACE_FIELDS}

    k_rows = _history_rows(packed, scales, rows, index_head_dim, "index_qk")

    q_input = x if fault == "qr-uses-x" else qr
    if len(q_input) != q_rank:
        raise ValueError("the requested Q wiring fault needs D equal to R")
    q_projected = _fp8_projection(q_input, params.wq_b)

    factor_position = position
    if fault == "query-position":
        factor_position = max(position - 1, 0)
    elif fault == "slot-position":
        factor_position = position // 2
    factors = rope_expected.factors(factor_position, "yarn")
    q_rotated, _ = rope_expected.rotate(
        q_projected, factors["cos_bits"], factors["sin_bits"],
        heads=heads, head_dim=index_head_dim, rope_dim=ROPE_DIM)
    _require_finite_bf16(q_rotated, "q_rotated_bf16")

    mixed_input = qr if fault == "weights-use-qr" else x
    if len(mixed_input) != dim:
        raise ValueError("the requested mixing wiring fault needs D equal to R")
    mix_scale = Fraction(1, 32) if fault == "mix-scale" else MIXING_SCALE
    weights_projected, weights_scaled = _mixing_weights(
        mixed_input, dim, heads, weights, mix_scale, fault)

    packed_q, scales_q, reconstructed = [], [], []
    for head in range(heads):
        row = q_rotated[head * index_head_dim:(head + 1) * index_head_dim]
        head_packed, head_scales = kv_expected.expected_fp4_quant(row, profile)
        head_reconstructed = _reconstruct(head_packed, head_scales, profile)
        _require_finite_bf16(head_reconstructed, "q reconstruction")
        packed_q.extend(head_packed)
        scales_q.extend(head_scales)
        reconstructed.extend(head_reconstructed)

    score = tuple(
        _score_slot(tuple(reconstructed), k_row, weights_scaled, heads,
                    index_head_dim, fault)
        for k_row in k_rows)
    limit = min(TOPK, rows)
    output = select_scores(score, limit, fault)
    return {
        "output": output,
        "q_projected_bf16": q_projected,
        "q_rotated_bf16": q_rotated,
        "q_packed": tuple(packed_q),
        "q_scales": tuple(scales_q),
        "weights_projected_bf16": weights_projected,
        "weights_scaled_bf16": weights_scaled,
        "score_bf16": score,
    }


__all__ = (
    "CONTEXT", "FAULTS", "MIXING_SCALE", "MIXING_SCALE_BITS", "ROPE_DIM",
    "TOPK", "TRACE_FIELDS", "expected_full_indexer", "expected_score",
    "score_value", "select_scores",
)
