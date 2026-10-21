#!/usr/bin/env python3
"""P0040 independent certified expectations for fixed-model RoPE tests.

The module uses only integer and Fraction arithmetic.  FP32/BF16 rounding is
constructed from their lattices, fixed frequencies are derived by exact root
midpoint comparisons, and trigonometric results are enclosed by an independent
pi identity plus strict Taylor remainders.  It does not import ref/ or production
helpers and does not contain a copied frequency table.
"""

from fractions import Fraction
from functools import lru_cache


SIGN32 = 0x80000000
INF32 = 0x7F800000
MAX32 = 0x7F7FFFFF
INF16 = 0x7F80
MAX16 = 0x7F7F
HEAD_DIM = 512
ROPE_DIM = 64
CONTEXT = 1_048_576
_PROFILES = {
    "base": (10_000, False),
    "yarn": (160_000, True),
}


def _power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def _require_uint(bits, width, name):
    if not isinstance(bits, int) or isinstance(bits, bool):
        raise TypeError(f"{name} must be an integer bit pattern")
    if not 0 <= bits < 1 << width:
        raise ValueError(f"{name} must fit in {width} bits")
    return bits


def _binary_value(bits, fraction_width):
    exponent = (bits >> fraction_width) & 0xFF
    fraction = bits & ((1 << fraction_width) - 1)
    if exponent == 0xFF:
        return None
    magnitude = (
        Fraction(fraction, 1 << fraction_width) * _power2(-126)
        if exponent == 0
        else (1 + Fraction(fraction, 1 << fraction_width)) * _power2(exponent - 127)
    )
    return -magnitude if bits >> (fraction_width + 8) else magnitude


def fp32_value(bits):
    """Decode one finite binary32 bit pattern to an exact Fraction."""
    bits = _require_uint(bits, 32, "FP32 bits")
    value = _binary_value(bits, 23)
    if value is None:
        raise ValueError("finite FP32 bits are required")
    return value


def bf16_value(bits):
    """Decode one finite BF16 bit pattern to an exact Fraction."""
    bits = _require_uint(bits, 16, "BF16 bits")
    value = _binary_value(bits, 7)
    if value is None:
        raise ValueError("finite BF16 bits are required")
    return value


def finite_fp32(bits):
    return isinstance(bits, int) and not isinstance(bits, bool) and 0 <= bits < 1 << 32 \
        and (bits & 0x7FFFFFFF) < INF32


def finite_bf16(bits):
    return isinstance(bits, int) and not isinstance(bits, bool) and 0 <= bits < 1 << 16 \
        and (bits & 0x7FFF) < INF16


def round_fp32(value, negative_zero=False):
    """Round an exact rational to binary32 by adjacent-lattice distance and RNE."""
    exact = value if isinstance(value, Fraction) else Fraction(value)
    sign = SIGN32 if exact < 0 or (exact == 0 and negative_zero) else 0
    magnitude = abs(exact)
    maximum = _binary_value(MAX32, 23)
    if magnitude >= maximum + _power2(103):
        return sign | INF32
    if magnitude > maximum:
        return sign | MAX32
    low, high = 0, MAX32
    while low < high:
        middle = (low + high) // 2
        if _binary_value(middle, 23) < magnitude:
            low = middle + 1
        else:
            high = middle
    upper = low
    upper_value = _binary_value(upper, 23)
    if upper == 0 or upper_value == magnitude:
        return sign | upper
    lower = upper - 1
    lower_value = _binary_value(lower, 23)
    lower_distance = magnitude - lower_value
    upper_distance = upper_value - magnitude
    if lower_distance < upper_distance:
        chosen = lower
    elif upper_distance < lower_distance:
        chosen = upper
    else:
        chosen = lower if lower % 2 == 0 else upper
    return sign | chosen


def fp32_to_bf16(bits):
    """Round finite binary32 bits to BF16 by an independent BF16 lattice search."""
    bits = _require_uint(bits, 32, "FP32 bits")
    if not finite_fp32(bits):
        raise ValueError("finite FP32 bits are required")
    sign = (bits >> 16) & 0x8000
    magnitude = abs(fp32_value(bits))
    maximum = _binary_value(MAX16, 7)
    if magnitude >= maximum + _power2(119):
        return sign | INF16
    if magnitude > maximum:
        return sign | MAX16
    low, high = 0, MAX16
    while low < high:
        middle = (low + high) // 2
        if _binary_value(middle, 7) < magnitude:
            low = middle + 1
        else:
            high = middle
    upper = low
    upper_value = _binary_value(upper, 7)
    if upper == 0 or upper_value == magnitude:
        return sign | upper
    lower = upper - 1
    lower_value = _binary_value(lower, 7)
    lower_distance = magnitude - lower_value
    upper_distance = upper_value - magnitude
    if lower_distance < upper_distance:
        chosen = lower
    elif upper_distance < lower_distance:
        chosen = upper
    else:
        chosen = lower if lower % 2 == 0 else upper
    return sign | chosen


def widen_bf16(bits):
    bits = _require_uint(bits, 16, "BF16 bits")
    if not finite_bf16(bits):
        raise ValueError("finite BF16 bits are required")
    return bits << 16


def _checked_fp32(exact, negative_zero=False):
    bits = round_fp32(exact, negative_zero)
    if not finite_fp32(bits):
        raise ValueError("expectation produced a non-finite FP32 result")
    return bits


def add_fp32(left, right):
    left_value, right_value = fp32_value(left), fp32_value(right)
    exact = left_value + right_value
    negative_zero = exact == 0 and bool(left & right & SIGN32)
    return _checked_fp32(exact, negative_zero)


def sub_fp32(left, right):
    return add_fp32(left, _require_uint(right, 32, "FP32 bits") ^ SIGN32)


def mul_fp32(left, right):
    exact = fp32_value(left) * fp32_value(right)
    negative_zero = exact == 0 and bool((left ^ right) & SIGN32)
    return _checked_fp32(exact, negative_zero)


def div_fp32(numerator, denominator):
    denominator_value = fp32_value(denominator)
    if denominator_value == 0:
        raise ValueError("division denominator is zero")
    exact = fp32_value(numerator) / denominator_value
    negative_zero = exact == 0 and bool((numerator ^ denominator) & SIGN32)
    return _checked_fp32(exact, negative_zero)


def _floor(value):
    return value.numerator // value.denominator


def _ceil(value):
    return -_floor(-value)


def _neg_interval(interval):
    return -interval[1], -interval[0]


def _round_interval(interval, name):
    low_bits = round_fp32(interval[0])
    high_bits = round_fp32(interval[1])
    if low_bits != high_bits:
        raise ArithmeticError(f"{name} rounding was not certified")
    return low_bits


def _atan_reciprocal_interval(denominator, precision):
    target = _power2(-(precision + 16))
    total = Fraction(0)
    index = 0
    while True:
        term = Fraction(1 if index % 2 == 0 else -1,
                        (2 * index + 1) * denominator ** (2 * index + 1))
        total += term
        index += 1
        omitted = Fraction(1 if index % 2 == 0 else -1,
                           (2 * index + 1) * denominator ** (2 * index + 1))
        if abs(omitted) < target:
            other = total + omitted
            return (other, total) if other < total else (total, other)


@lru_cache(maxsize=8)
def _pi_interval(precision):
    half = _atan_reciprocal_interval(2, precision)
    third = _atan_reciprocal_interval(3, precision)
    return 4 * (half[0] + third[0]), 4 * (half[1] + third[1])


def _ln_unit_interval(value, precision):
    if not 1 <= value <= 2:
        raise ValueError("reduced logarithm argument must be in [1, 2]")
    y = (value - 1) / (value + 1)
    if y == 0:
        return Fraction(0), Fraction(0)
    target = _power2(-(precision + 16))
    square = y * y
    power = y
    total = Fraction(0)
    index = 0
    while True:
        total += power / (2 * index + 1)
        index += 1
        power *= square
        tail = 2 * power / ((2 * index + 1) * (1 - square))
        if tail < target:
            low = 2 * total
            return low, low + tail


@lru_cache(maxsize=8)
def _ln2_interval(precision):
    return _ln_unit_interval(Fraction(2), precision)


def _ln_positive_interval(value, precision):
    if value <= 0:
        raise ValueError("logarithm argument must be positive")
    reduced = value
    exponent = 0
    while reduced >= 2:
        reduced /= 2
        exponent += 1
    while reduced < 1:
        reduced *= 2
        exponent -= 1
    unit = _ln_unit_interval(reduced, precision)
    ln2 = _ln2_interval(precision)
    if exponent >= 0:
        return unit[0] + exponent * ln2[0], unit[1] + exponent * ln2[1]
    return unit[0] + exponent * ln2[1], unit[1] + exponent * ln2[0]


@lru_cache(maxsize=1)
def _certified_yarn_boundaries():
    for precision in (192, 384, 768, 1536, 3072, 6144, 12288):
        pi_low, pi_high = _pi_interval(precision)
        theta_ln = _ln_positive_interval(Fraction(160_000), precision)
        certified = []
        for beta, operation in ((32, "floor"), (1, "ceil")):
            argument_low = Fraction(65_536, 2 * beta) / pi_high
            argument_high = Fraction(65_536, 2 * beta) / pi_low
            numerator_low = _ln_positive_interval(argument_low, precision)[0]
            numerator_high = _ln_positive_interval(argument_high, precision)[1]
            corr_low = Fraction(64) * numerator_low / (2 * theta_ln[1])
            corr_high = Fraction(64) * numerator_high / (2 * theta_ln[0])
            lower = _floor(corr_low) if operation == "floor" else _ceil(corr_low)
            upper = _floor(corr_high) if operation == "floor" else _ceil(corr_high)
            certified.append(lower if lower == upper else None)
        if None not in certified:
            return max(certified[0], 0), min(certified[1], 63)
    raise ArithmeticError("YaRN correction boundaries were not certified")


def yarn_boundaries():
    """Return the independently certified fixed YaRN low/high indices."""
    return _certified_yarn_boundaries()


def _root32_rne(theta, power):
    if power == 0:
        return round_fp32(Fraction(1))
    target = theta ** power
    low, high = 0, round_fp32(Fraction(theta))
    while low <= high:
        middle = (low + high) // 2
        candidate = _binary_value(middle, 23)
        if candidate ** 32 <= target:
            low = middle + 1
        else:
            high = middle - 1
    lower = high
    lower_value = _binary_value(lower, 23)
    lower_power = lower_value ** 32
    if lower_power == target:
        return lower
    upper = lower + 1
    midpoint = (lower_value + _binary_value(upper, 23)) / 2
    midpoint_power = midpoint ** 32
    if target < midpoint_power:
        return lower
    if target > midpoint_power:
        return upper
    return lower if lower % 2 == 0 else upper


@lru_cache(maxsize=2)
def frequencies(profile):
    """Return all 32 certified fixed-model frequency FP32 bit patterns."""
    if not isinstance(profile, str):
        raise TypeError("profile must be a string")
    if profile not in _PROFILES:
        raise ValueError("profile must be 'base' or 'yarn'")
    theta, use_yarn = _PROFILES[profile]
    one = round_fp32(Fraction(1))
    dimension = round_fp32(Fraction(ROPE_DIM))
    result = []
    for index in range(ROPE_DIM // 2):
        exponent = div_fp32(round_fp32(Fraction(2 * index)), dimension)
        if fp32_value(exponent) != Fraction(index, ROPE_DIM // 2):
            raise ArithmeticError("fixed exponent did not retain its exact rational value")
        power_bits = _root32_rne(theta, index)
        result.append(div_fp32(one, power_bits))
    if not use_yarn:
        return tuple(result)

    low, high = _certified_yarn_boundaries()
    denominator = round_fp32(Fraction(max(high - low, Fraction(1, 1000))))
    factor = round_fp32(Fraction(16))
    zero, one_bits = round_fp32(Fraction(0)), one
    mixed = []
    for index, frequency in enumerate(result):
        ramp = div_fp32(round_fp32(Fraction(index - low)), denominator)
        if fp32_value(ramp) < 0:
            ramp = zero
        elif fp32_value(ramp) > 1:
            ramp = one_bits
        smooth = sub_fp32(one_bits, ramp)
        stretched_weight = sub_fp32(one_bits, smooth)
        stretched = mul_fp32(div_fp32(frequency, factor), stretched_weight)
        original = mul_fp32(frequency, smooth)
        mixed.append(add_fp32(stretched, original))
    return tuple(mixed)


def _taylor_scalar_interval(value, cosine, precision):
    target = _power2(-(precision + 32))
    if cosine:
        term = Fraction(1)
        total = term
        degree = 0
        while True:
            next_degree = degree + 2
            term *= -value * value / ((degree + 1) * next_degree)
            remainder = abs(term)
            if remainder < target:
                return total - remainder, total + remainder
            total += term
            degree = next_degree
    term = value
    total = term
    degree = 1
    while True:
        next_degree = degree + 2
        term *= -value * value / ((degree + 1) * next_degree)
        remainder = abs(term)
        if remainder < target:
            return total - remainder, total + remainder
        total += term
        degree = next_degree


def _reduced_sincos_intervals(reduced, precision):
    low, high = reduced
    sin_low = _taylor_scalar_interval(low, False, precision)[0]
    sin_high = _taylor_scalar_interval(high, False, precision)[1]
    sin_interval = sin_low, sin_high
    if high <= 0:
        cos_interval = (_taylor_scalar_interval(low, True, precision)[0],
                        _taylor_scalar_interval(high, True, precision)[1])
    elif low >= 0:
        cos_interval = (_taylor_scalar_interval(high, True, precision)[0],
                        _taylor_scalar_interval(low, True, precision)[1])
    else:
        left = _taylor_scalar_interval(low, True, precision)[0]
        right = _taylor_scalar_interval(high, True, precision)[0]
        cos_interval = min(left, right), Fraction(1)
    return cos_interval, sin_interval


@lru_cache(maxsize=256)
def sincos_bits(phase_bits):
    """Correctly round sin/cos of one already-rounded nonnegative FP32 phase."""
    phase_bits = _require_uint(phase_bits, 32, "phase bits")
    if not finite_fp32(phase_bits):
        raise ValueError("phase must be finite")
    phase = fp32_value(phase_bits)
    if phase < 0:
        raise ValueError("RoPE phase must be nonnegative")
    if phase == 0:
        return round_fp32(Fraction(1)), round_fp32(Fraction(0))

    for precision in (192, 384, 768, 1536, 3072, 6144, 12288):
        pi_low, pi_high = _pi_interval(precision)
        quotient_low = 2 * phase / pi_high
        quotient_high = 2 * phase / pi_low
        quadrant_low = _floor(quotient_low + Fraction(1, 2))
        quadrant_high = _floor(quotient_high + Fraction(1, 2))
        if quadrant_low != quadrant_high:
            continue
        quadrant = quadrant_low
        reduced = (phase - quadrant * pi_high / 2,
                   phase - quadrant * pi_low / 2)
        if reduced[0] < -pi_low / 4 or reduced[1] > pi_low / 4:
            continue
        cosine, sine = _reduced_sincos_intervals(reduced, precision)
        turn = quadrant % 4
        if turn == 0:
            restored_cosine, restored_sine = cosine, sine
        elif turn == 1:
            restored_cosine, restored_sine = _neg_interval(sine), cosine
        elif turn == 2:
            restored_cosine, restored_sine = _neg_interval(cosine), _neg_interval(sine)
        else:
            restored_cosine, restored_sine = sine, _neg_interval(cosine)
        try:
            return (_round_interval(restored_cosine, "cosine"),
                    _round_interval(restored_sine, "sine"))
        except ArithmeticError:
            continue
    raise ArithmeticError("sine/cosine rounding was not certified within the budget")


@lru_cache(maxsize=64)
def factors(position, profile):
    """Return certified frequency, phase, cosine and sine FP32 tuples."""
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < CONTEXT:
        raise ValueError(f"position must be in [0, {CONTEXT})")
    frequency_bits = frequencies(profile)
    position_bits = round_fp32(Fraction(position))
    phase_bits = tuple(mul_fp32(position_bits, frequency) for frequency in frequency_bits)
    pairs = tuple(sincos_bits(phase) for phase in phase_bits)
    return {
        "frequency_bits": frequency_bits,
        "phase_bits": phase_bits,
        "cos_bits": tuple(pair[0] for pair in pairs),
        "sin_bits": tuple(pair[1] for pair in pairs),
    }


def pair_fp32(a_bits, b_bits, cos_bits, sin_bits, *, inverse=False):
    """Apply one raw FP32 complex pair with four products and two rounded sums."""
    for bits, name in ((a_bits, "a"), (b_bits, "b"), (cos_bits, "cosine"),
                       (sin_bits, "sine")):
        _require_uint(bits, 32, f"{name} bits")
        if not finite_fp32(bits):
            raise ValueError(f"{name} must be finite")
    if not isinstance(inverse, bool):
        raise TypeError("inverse must be bool")
    tangent = sin_bits ^ SIGN32 if inverse else sin_bits
    ac = mul_fp32(a_bits, cos_bits)
    bt = mul_fp32(b_bits, tangent)
    at = mul_fp32(a_bits, tangent)
    bc = mul_fp32(b_bits, cos_bits)
    return sub_fp32(ac, bt), add_fp32(at, bc)


def rotate(input_bf16, cos_bits, sin_bits, *, heads, head_dim,
           rope_dim=ROPE_DIM, inverse=False):
    """Rotate each head tail and return BF16 output plus final rotated FP32 bits."""
    if not isinstance(heads, int) or isinstance(heads, bool):
        raise TypeError("heads must be an integer")
    if not isinstance(head_dim, int) or isinstance(head_dim, bool):
        raise TypeError("head_dim must be an integer")
    if not isinstance(rope_dim, int) or isinstance(rope_dim, bool):
        raise TypeError("rope_dim must be an integer")
    if heads <= 0 or head_dim <= 0 or rope_dim <= 0 or rope_dim % 2 or rope_dim > head_dim:
        raise ValueError("heads/head_dim must be positive and rope_dim must be positive, even and <= head_dim")
    if not isinstance(inverse, bool):
        raise TypeError("inverse must be bool")

    inputs = tuple(input_bf16)
    cosine = tuple(cos_bits)
    sine = tuple(sin_bits)
    if len(inputs) != heads * head_dim:
        raise ValueError("input length must equal heads * head_dim")
    if len(cosine) != rope_dim // 2 or len(sine) != rope_dim // 2:
        raise ValueError("factor lengths must equal rope_dim / 2")
    for bits in inputs:
        _require_uint(bits, 16, "input BF16 bits")
        if not finite_bf16(bits):
            raise ValueError("all BF16 inputs must be finite")
    for bits in cosine + sine:
        _require_uint(bits, 32, "factor FP32 bits")
        if not finite_fp32(bits):
            raise ValueError("all factors must be finite")

    output = list(inputs)
    rotated = []
    for head in range(heads):
        start = head * head_dim + head_dim - rope_dim
        for pair in range(rope_dim // 2):
            offset = start + 2 * pair
            real, imaginary = pair_fp32(
                widen_bf16(inputs[offset]), widen_bf16(inputs[offset + 1]),
                cosine[pair], sine[pair], inverse=inverse,
            )
            rotated.extend((real, imaginary))
            output[offset] = fp32_to_bf16(real)
            output[offset + 1] = fp32_to_bf16(imaginary)
    return tuple(output), tuple(rotated)


__all__ = (
    "CONTEXT", "HEAD_DIM", "ROPE_DIM", "add_fp32", "bf16_value", "div_fp32",
    "factors", "finite_bf16", "finite_fp32", "fp32_to_bf16", "fp32_value",
    "frequencies", "mul_fp32", "pair_fp32", "rotate", "round_fp32",
    "sincos_bits", "sub_fp32", "widen_bf16", "yarn_boundaries",
)
