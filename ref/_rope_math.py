"""P0040 private integer numerical core for the fixed-model RoPE reference.

The stable helpers consume and return binary32 bit patterns.  Transcendental
results are returned only after exact rational interval endpoints round to the
same binary32 encoding; exhaustion raises ``ArithmeticError``.  Private
``_pi_interval``, ``_ln_fraction_interval``, ``_yarn_boundaries``, and
``_sincos_interval`` expose proof artifacts for focused tests, not general math
APIs.  An attempt at precision ``p`` uses exact rational endpoints and drives
each analytic remainder below ``2**-(p + 8)``.  Thus ``p`` is the contract's
binary interval/iteration budget; exact fractions remove an additional grid
rounding error rather than granting an unbounded precision attempt.
"""

from fractions import Fraction
from functools import lru_cache

from ref.expert import _fraction_to_fp32_bits, _multiply_fp32_bits
from ref.formats import _binary_to_fp32_bits, _finite_parts, _unsigned
from ref.fp8_compute import _add_bits


_SIGN = 0x80000000
_INF = 0x7F800000
_ONE = 0x3F800000
_INITIAL_PRECISION = 192
_DEFAULT_MAX_PRECISION = 12288
_SERIES_GUARD_BITS = 8

# Fixed model facts are defined only here and come from docs/MODEL.md §1, §2.4.1.
_MODEL = {
    "rope_dim": 64,
    "context_limit": 1_048_576,
    "base": {"theta": 10_000},
    "yarn": {
        "theta": 160_000,
        "original_seq_len": 65_536,
        "factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
    },
}


def _finite_bits(bits: int, name: str = "operand") -> int:
    """Validate one finite binary32 encoding while retaining either signed zero."""
    bits = _unsigned(bits, 32)
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError(f"{name} must be a finite FP32 encoding")
    return bits


def _finite_fraction(bits: int) -> Fraction:
    """Decode a validated finite binary32 encoding without a float carrier."""
    bits = _finite_bits(bits)
    significand, exponent = _finite_parts(bits)
    magnitude = (
        Fraction(significand << exponent)
        if exponent >= 0
        else Fraction(significand, 1 << -exponent)
    )
    return -magnitude if bits & _SIGN else magnitude


def add_bits(a: int, b: int) -> int:
    """Perform one exact integer-aligned binary32 RNE addition."""
    result = _add_bits(
        _finite_bits(a, "left operand"), _finite_bits(b, "right operand")
    )
    return _finite_bits(result, "addition result")


def multiply_bits(a: int, b: int) -> int:
    """Perform one binary32 RNE multiplication with gradual underflow."""
    result = _multiply_fp32_bits(
        _finite_bits(a, "left operand"), _finite_bits(b, "right operand")
    )
    return _finite_bits(result, "multiplication result")


def divide_bits(a: int, b: int) -> int:
    """Perform one finite binary32 division, correctly rounded by exact rationals."""
    a = _finite_bits(a, "numerator")
    b = _finite_bits(b, "denominator")
    if b & 0x7FFFFFFF == 0:
        raise ValueError("denominator must be nonzero")
    if a & 0x7FFFFFFF == 0:
        return (a ^ b) & _SIGN
    sign = (a ^ b) & _SIGN
    numerator, exponent_a = _finite_parts(a)
    denominator, exponent_b = _finite_parts(b)
    exponent = exponent_a - exponent_b
    if exponent >= 0:
        numerator <<= exponent
    else:
        denominator <<= -exponent
    value = Fraction(numerator, denominator)
    result = _fraction_to_fp32_bits(-value if sign else value)
    return _finite_bits(result, "division result")


def integer_bits(value: int) -> int:
    """Correctly round an integer to binary32 without a host floating conversion."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("value must be an integer")
    result = _binary_to_fp32_bits(_SIGN if value < 0 else 0, abs(value), 0)
    return _finite_bits(result, "integer conversion result")


def _validate_precision(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    if value > _DEFAULT_MAX_PRECISION:
        raise ValueError(f"{name} must be at most {_DEFAULT_MAX_PRECISION}")
    return value


def _precision_attempts(max_precision: int):
    max_precision = _validate_precision(max_precision, "max_precision")
    precision = _INITIAL_PRECISION
    while precision <= max_precision:
        yield precision
        precision *= 2


def _outward_dyadic(
    lower: Fraction, upper: Fraction, precision: int
) -> tuple[Fraction, Fraction]:
    """Project an enclosure outward onto the signed grid with step ``2**-p``."""
    if lower > upper:
        raise ValueError("interval endpoints are reversed")
    precision = _validate_precision(precision, "precision")
    scale = 1 << precision
    low = (lower.numerator * scale) // lower.denominator
    high = -((-upper.numerator * scale) // upper.denominator)
    return Fraction(low, scale), Fraction(high, scale)


def _alternating_atan_interval(reciprocal: int, precision: int) -> tuple[Fraction, Fraction]:
    """Enclose atan(1/reciprocal) with its alternating-series next term."""
    threshold = Fraction(1, 1 << (precision + _SERIES_GUARD_BITS))
    x = Fraction(1, reciprocal)
    square = x * x
    term = x
    total = term
    index = 0
    while True:
        index += 1
        term *= square
        next_signed = -term / (2 * index + 1) if index & 1 else term / (2 * index + 1)
        if abs(next_signed) <= threshold:
            other = total + next_signed
            return (min(total, other), max(total, other))
        total += next_signed


@lru_cache(maxsize=8)
def _pi_interval(precision: int) -> tuple[Fraction, Fraction]:
    """Enclose pi through Machin's identity with strict alternating remainders."""
    precision = _validate_precision(precision, "precision")
    a_lower, a_upper = _alternating_atan_interval(5, precision)
    b_lower, b_upper = _alternating_atan_interval(239, precision)
    return _outward_dyadic(
        16 * a_lower - 4 * b_upper,
        16 * a_upper - 4 * b_lower,
        precision,
    )


def _floor_log2(value: Fraction) -> int:
    """Return floor(log2(value)) for one positive exact rational."""
    if value <= 0:
        raise ValueError("logarithm argument must be positive")
    numerator, denominator = value.numerator, value.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        return exponent - (numerator < denominator << exponent)
    return exponent - ((numerator << -exponent) < denominator)


def _atanh_interval(value: Fraction, precision: int) -> tuple[Fraction, Fraction]:
    """Enclose atanh(value), 0 <= value <= 1/3, with a positive tail bound."""
    if not 0 <= value <= Fraction(1, 3):
        raise ValueError("atanh series argument must be in [0, 1/3]")
    if value == 0:
        return Fraction(0), Fraction(0)
    threshold = Fraction(1, 1 << (precision + _SERIES_GUARD_BITS))
    square = value * value
    power = value
    total = power
    index = 0
    while True:
        index += 1
        power *= square
        first_omitted = power / (2 * index + 1)
        tail = first_omitted / (1 - square)
        if tail <= threshold:
            return total, total + tail
        total += first_omitted


@lru_cache(maxsize=8)
def _ln2_interval(precision: int) -> tuple[Fraction, Fraction]:
    lower, upper = _atanh_interval(Fraction(1, 3), precision)
    return _outward_dyadic(2 * lower, 2 * upper, precision)


def _scale_interval(
    lower: Fraction, upper: Fraction, multiplier: int
) -> tuple[Fraction, Fraction]:
    if multiplier >= 0:
        return multiplier * lower, multiplier * upper
    return multiplier * upper, multiplier * lower


@lru_cache(maxsize=32)
def _ln_fraction_interval(value: Fraction, precision: int) -> tuple[Fraction, Fraction]:
    """Enclose ln(value) after exact power-of-two reduction to [1, 2)."""
    if not isinstance(value, Fraction):
        value = Fraction(value)
    if value <= 0:
        raise ValueError("logarithm argument must be positive")
    precision = _validate_precision(precision, "precision")
    exponent = _floor_log2(value)
    reduced = value / (1 << exponent) if exponent >= 0 else value * (1 << -exponent)
    argument = (reduced - 1) / (reduced + 1)
    reduced_lower, reduced_upper = _atanh_interval(argument, precision)
    reduced_lower *= 2
    reduced_upper *= 2
    ln2_lower, ln2_upper = _ln2_interval(precision)
    scale_lower, scale_upper = _scale_interval(ln2_lower, ln2_upper, exponent)
    return _outward_dyadic(
        scale_lower + reduced_lower,
        scale_upper + reduced_upper,
        precision,
    )


def _ceil(value: Fraction) -> int:
    return -((-value.numerator) // value.denominator)


def _certified_floor(lower: Fraction, upper: Fraction) -> int | None:
    lower_floor = lower.numerator // lower.denominator
    upper_floor = upper.numerator // upper.denominator
    return lower_floor if lower_floor == upper_floor else None


def _certified_ceil(lower: Fraction, upper: Fraction) -> int | None:
    lower_ceil, upper_ceil = _ceil(lower), _ceil(upper)
    return lower_ceil if lower_ceil == upper_ceil else None


def _positive_ratio_interval(
    numerator_lower: Fraction,
    numerator_upper: Fraction,
    denominator_lower: Fraction,
    denominator_upper: Fraction,
) -> tuple[Fraction, Fraction]:
    if numerator_lower < 0 or denominator_lower <= 0:
        raise ValueError("positive interval ratio required")
    return numerator_lower / denominator_upper, numerator_upper / denominator_lower


@lru_cache(maxsize=8)
def _yarn_boundaries(max_precision: int = _DEFAULT_MAX_PRECISION) -> tuple[int, int]:
    """Independently certify the fixed YaRN floor/ceil boundary integers."""
    params = _MODEL["yarn"]
    dimension = _MODEL["rope_dim"]
    for precision in _precision_attempts(max_precision):
        pi_lower, pi_upper = _pi_interval(precision)
        ln_pi_lower, _ = _ln_fraction_interval(pi_lower, precision)
        _, ln_pi_upper = _ln_fraction_interval(pi_upper, precision)
        ln2_lower, ln2_upper = _ln2_interval(precision)
        ln_theta_lower, ln_theta_upper = _ln_fraction_interval(
            Fraction(params["theta"]), precision
        )

        results = []
        for beta in (params["beta_fast"], params["beta_slow"]):
            power = (
                params["original_seq_len"] // (beta * 2)
            ).bit_length() - 1
            numerator_lower = power * ln2_lower - ln_pi_upper
            numerator_upper = power * ln2_upper - ln_pi_lower
            corr_lower, corr_upper = _positive_ratio_interval(
                dimension * numerator_lower,
                dimension * numerator_upper,
                2 * ln_theta_lower,
                2 * ln_theta_upper,
            )
            results.append((corr_lower, corr_upper))

        low = _certified_floor(*results[0])
        high = _certified_ceil(*results[1])
        if low is not None and high is not None:
            return max(low, 0), min(high, dimension - 1)
    raise ArithmeticError("YaRN boundary intervals did not certify unique integers")


def _pow_root_bits(theta: int, numerator: int, denominator: int) -> int:
    """Round theta**(numerator/denominator) by exact powered-midpoint comparisons."""
    if numerator == 0:
        return _ONE
    target = theta ** numerator
    low = _ONE
    high = integer_bits(theta)
    while low < high:
        middle = (low + high + 1) // 2
        value = _finite_fraction(middle)
        if value ** denominator <= target:
            low = middle
        else:
            high = middle - 1
    lower_value = _finite_fraction(low)
    lower_power = lower_value ** denominator
    if lower_power == target:
        return low
    upper = low + 1
    midpoint = (lower_value + _finite_fraction(upper)) / 2
    comparison = midpoint ** denominator
    if target < comparison:
        return low
    if target > comparison:
        return upper
    return low if low & 1 == 0 else upper


def _base_frequency_bits(theta: int) -> tuple[int, ...]:
    dimension = _MODEL["rope_dim"]
    count = dimension // 2
    dimension_bits = integer_bits(dimension)
    frequencies = []
    for index in range(count):
        exponent_bits = divide_bits(integer_bits(2 * index), dimension_bits)
        exponent = _finite_fraction(exponent_bits)
        power_bits = _pow_root_bits(theta, exponent.numerator, exponent.denominator)
        frequencies.append(divide_bits(_ONE, power_bits))
    return tuple(frequencies)


@lru_cache(maxsize=2)
def frequency_bits(profile: str) -> tuple[int, ...]:
    """Return the 32 fixed-model binary32 RoPE frequencies for ``base`` or ``yarn``."""
    if not isinstance(profile, str):
        raise TypeError("profile must be a string")
    if profile not in ("base", "yarn"):
        raise ValueError("profile must be 'base' or 'yarn'")
    frequencies = _base_frequency_bits(_MODEL[profile]["theta"])
    if profile == "base":
        return frequencies

    low, high = _yarn_boundaries()
    denominator = max(Fraction(high - low), Fraction(1, 1000))
    denominator_bits = _fraction_to_fp32_bits(denominator)
    factor_bits = integer_bits(_MODEL["yarn"]["factor"])
    mixed = []
    for index, frequency in enumerate(frequencies):
        ramp = divide_bits(integer_bits(index - low), denominator_bits)
        if ramp & _SIGN:
            ramp = 0
        elif ramp > _ONE:
            ramp = _ONE
        smooth = add_bits(_ONE, ramp ^ _SIGN)
        one_minus_smooth = add_bits(_ONE, smooth ^ _SIGN)
        scaled = multiply_bits(divide_bits(frequency, factor_bits), one_minus_smooth)
        retained = multiply_bits(frequency, smooth)
        mixed.append(add_bits(scaled, retained))
    return tuple(mixed)


def _nearest_integer(value: Fraction) -> int:
    """Round an exact rational to the nearest integer, ties to even."""
    floor = value.numerator // value.denominator
    remainder = value - floor
    if remainder < Fraction(1, 2):
        return floor
    if remainder > Fraction(1, 2):
        return floor + 1
    return floor if floor & 1 == 0 else floor + 1


def _mul_interval_by_integer(
    lower: Fraction, upper: Fraction, multiplier: int
) -> tuple[Fraction, Fraction]:
    return _scale_interval(lower, upper, multiplier)


def _sin_point_interval(value: Fraction, precision: int) -> tuple[Fraction, Fraction]:
    negative = value < 0
    value = abs(value)
    threshold = Fraction(1, 1 << (precision + _SERIES_GUARD_BITS))
    square = value * value
    term = value
    total = term
    index = 0
    while True:
        index += 1
        term = -term * square / ((2 * index) * (2 * index + 1))
        if abs(term) <= threshold:
            lower, upper = min(total, total + term), max(total, total + term)
            return (-upper, -lower) if negative else (lower, upper)
        total += term


def _cos_point_interval(value: Fraction, precision: int) -> tuple[Fraction, Fraction]:
    value = abs(value)
    threshold = Fraction(1, 1 << (precision + _SERIES_GUARD_BITS))
    square = value * value
    term = Fraction(1)
    total = term
    index = 0
    while True:
        index += 1
        term = -term * square / ((2 * index - 1) * (2 * index))
        if abs(term) <= threshold:
            return min(total, total + term), max(total, total + term)
        total += term


def _reduced_sincos_interval(
    lower: Fraction, upper: Fraction, precision: int
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Bound sin/cos on one reduced interval, explicitly including cos's extremum."""
    sin_lower = _sin_point_interval(lower, precision)[0]
    sin_upper = _sin_point_interval(upper, precision)[1]
    cos_at_lower = _cos_point_interval(lower, precision)
    cos_at_upper = _cos_point_interval(upper, precision)
    cos_lower = min(cos_at_lower[0], cos_at_upper[0])
    if lower <= 0 <= upper:
        cos_upper = Fraction(1)
    elif abs(lower) <= abs(upper):
        cos_upper = cos_at_lower[1]
    else:
        cos_upper = cos_at_upper[1]
    return (sin_lower, sin_upper), (cos_lower, cos_upper)


def _negate_interval(interval: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return -interval[1], -interval[0]


def _restore_quadrant(
    quadrant: int,
    sine: tuple[Fraction, Fraction],
    cosine: tuple[Fraction, Fraction],
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    quadrant &= 3
    if quadrant == 0:
        return cosine, sine
    if quadrant == 1:
        return _negate_interval(sine), cosine
    if quadrant == 2:
        return _negate_interval(cosine), _negate_interval(sine)
    return sine, _negate_interval(cosine)


def _sincos_interval(
    phase: Fraction, precision: int
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] | None:
    """Return certified (cos, sin) intervals at one precision, or request a retry."""
    pi_lower, pi_upper = _pi_interval(precision)
    if phase >= 0:
        quotient_lower = 2 * phase / pi_upper
        quotient_upper = 2 * phase / pi_lower
    else:
        quotient_lower = 2 * phase / pi_lower
        quotient_upper = 2 * phase / pi_upper
    quadrant_lower = _nearest_integer(quotient_lower)
    quadrant_upper = _nearest_integer(quotient_upper)
    if quadrant_lower != quadrant_upper:
        return None
    quadrant = quadrant_lower

    product_lower, product_upper = _mul_interval_by_integer(
        pi_lower / 2, pi_upper / 2, quadrant
    )
    reduced_lower = phase - product_upper
    reduced_upper = phase - product_lower
    if reduced_lower < -pi_lower / 4 or reduced_upper > pi_lower / 4:
        return None
    sine, cosine = _reduced_sincos_interval(
        reduced_lower, reduced_upper, precision
    )
    restored_cosine, restored_sine = _restore_quadrant(quadrant, sine, cosine)
    return (
        _outward_dyadic(*restored_cosine, precision),
        _outward_dyadic(*restored_sine, precision),
    )


def _interval_bits(interval: tuple[Fraction, Fraction]) -> int | None:
    lower = _fraction_to_fp32_bits(interval[0])
    upper = _fraction_to_fp32_bits(interval[1])
    return lower if lower == upper else None


@lru_cache(maxsize=512)
def _sincos_cached(phase_bits: int, max_precision: int) -> tuple[int, int]:
    phase_bits = _finite_bits(phase_bits, "phase")
    if phase_bits & 0x7FFFFFFF == 0:
        return _ONE, phase_bits
    phase = _finite_fraction(phase_bits)
    for precision in _precision_attempts(max_precision):
        intervals = _sincos_interval(phase, precision)
        if intervals is None:
            continue
        cosine = _interval_bits(intervals[0])
        sine = _interval_bits(intervals[1])
        if cosine is not None and sine is not None:
            return cosine, sine
    raise ArithmeticError("sin/cos binary32 rounding intervals did not converge")


def sincos_bits(
    phase_bits: int, *, max_precision: int = _DEFAULT_MAX_PRECISION
) -> tuple[int, int]:
    """Return correctly rounded ``(cos_bits, sin_bits)`` for a finite FP32 phase.

    Certification starts at 192 bits and doubles through ``max_precision``.  The
    model's legal position/frequency phases are the resource target; arbitrary
    finite binary32 inputs are accepted for certification attempts but are not
    promised to converge within the fixed budget.
    """
    phase_bits = _finite_bits(phase_bits, "phase")
    max_precision = _validate_precision(max_precision, "max_precision")
    return _sincos_cached(phase_bits, max_precision)
