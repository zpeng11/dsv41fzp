"""P0041 integer/rational certifications for sparse-attention constants and exp.

Every transcendental result is accepted only when a strict rational enclosure has
one binary32 RNE encoding.  Exponential attempts start at 192 binary digits and
double through 12288.  A Taylor attempt has at most ``precision + 64`` terms;
its positive tail is bounded geometrically after reduction by 256.  Arithmetic
is projected outward to a dyadic grid whose guard width covers every series and
squaring projection, so denominators and intermediate integer widths remain
bounded by the selected precision rather than growing through exact squaring.
"""

from fractions import Fraction
from functools import lru_cache

from ref.expert import _fraction_to_fp32_bits
from ref.formats import _finite_parts, _unsigned


_SIGN = 0x80000000
_INF = 0x7F800000
_ONE = 0x3F800000
_INITIAL_PRECISION = 192
_DEFAULT_MAX_PRECISION = 12288
_PRECISIONS = (0, 192, 384, 768, 1536, 3072, 6144, 12288)


def _finite_fraction(bits: int) -> Fraction:
    """Decode one finite binary32 encoding without a floating-point carrier."""
    bits = _unsigned(bits, 32)
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError("exp input must be a finite FP32 encoding")
    significand, exponent = _finite_parts(bits)
    magnitude = (
        Fraction(significand << exponent)
        if exponent >= 0
        else Fraction(significand, 1 << -exponent)
    )
    return -magnitude if bits & _SIGN else magnitude


def _validate_precision(precision: int, name: str = "precision") -> int:
    if not isinstance(precision, int) or isinstance(precision, bool):
        raise TypeError(f"{name} must be an integer")
    if precision not in _PRECISIONS:
        raise ValueError(f"{name} must be zero or 192 doubled through 12288")
    return precision


def _floor_dyadic(value: Fraction, precision: int) -> Fraction:
    scale = 1 << precision
    return Fraction((value.numerator * scale) // value.denominator, scale)


def _ceil_dyadic(value: Fraction, precision: int) -> Fraction:
    scale = 1 << precision
    return Fraction(-((-value.numerator * scale) // value.denominator), scale)


def _outward(
    lower: Fraction, upper: Fraction, precision: int
) -> tuple[Fraction, Fraction]:
    if lower > upper:
        raise ValueError("interval endpoints are reversed")
    return _floor_dyadic(lower, precision), _ceil_dyadic(upper, precision)


def _positive_reduced_exp(
    value: Fraction, precision: int
) -> tuple[Fraction, Fraction]:
    """Enclose exp(value), 0 <= value < 1/2, with a finite positive series.

    Successive true terms shrink by less than one half.  At most ``p + 64``
    iterations put their geometric tail below the target; using
    ``p + bit_length(p + 64) + 20`` grid bits keeps the accumulated outward
    projection allowance below that target as well.  Thus the stopping test and
    every intermediate numerator width are bounded functions of ``p``.
    """
    if not 0 <= value < Fraction(1, 2):
        raise ValueError("reduced exponential argument must be in [0, 1/2)")
    if value == 0:
        return Fraction(1), Fraction(1)

    work = precision + (precision + 64).bit_length() + 20
    threshold = Fraction(1, 1 << (precision + 12))
    term_lower = term_upper = Fraction(1)
    sum_lower = sum_upper = Fraction(1)
    for index in range(1, precision + 65):
        term_lower, term_upper = _outward(
            term_lower * value / index,
            term_upper * value / index,
            work,
        )
        sum_lower, sum_upper = _outward(
            sum_lower + term_lower,
            sum_upper + term_upper,
            work,
        )
        next_upper = _ceil_dyadic(
            term_upper * value / (index + 1), work
        )
        tail_upper = next_upper / (1 - value / (index + 2))
        if tail_upper <= threshold:
            return _outward(sum_lower, sum_upper + tail_upper, precision)
    raise ArithmeticError("exponential series exceeded its finite iteration bound")


@lru_cache(maxsize=64)
def _exp_interval(value: Fraction, precision: int) -> tuple[Fraction, Fraction]:
    """Return a strict outward dyadic enclosure of real exp(value).

    The input is reduced by 256.  Positive arguments use the positive Taylor
    enclosure directly.  Negative arguments first invert the unrounded reduced
    exp enclosure with exchanged endpoints.  Eight outward-rounded squarings
    then restore the original scale in the selected sign domain.
    """
    if not isinstance(value, Fraction):
        value = Fraction(value)
    precision = _validate_precision(precision)
    if precision == 0:
        raise ArithmeticError("zero precision budget cannot certify exp")
    if value == 0:
        return Fraction(1), Fraction(1)

    magnitude = abs(value)
    reduced = magnitude / 256
    if reduced >= Fraction(1, 2):
        raise ValueError("exp proof argument is outside the certified reduction range")
    lower, upper = _positive_reduced_exp(reduced, precision)
    if value < 0:
        lower, upper = _outward(1 / upper, 1 / lower, precision)
    for _ in range(8):
        lower, upper = _outward(lower * lower, upper * upper, precision)
    return lower, upper


def _fp32_value(bits: int) -> Fraction:
    significand, exponent = _finite_parts(bits)
    return (
        Fraction(significand << exponent)
        if exponent >= 0
        else Fraction(significand, 1 << -exponent)
    )


@lru_cache(maxsize=64)
def scale_bits(head_dim: int) -> int:
    """Round real ``1/sqrt(head_dim)`` by exact square and midpoint decisions."""
    if not isinstance(head_dim, int) or isinstance(head_dim, bool):
        raise TypeError("head_dim must be an integer")
    if head_dim <= 0:
        raise ValueError("head_dim must be positive")

    low, high = 0, _ONE
    while low < high:
        middle = (low + high + 1) // 2
        if head_dim * _fp32_value(middle) ** 2 <= 1:
            low = middle
        else:
            high = middle - 1
    if head_dim * _fp32_value(low) ** 2 == 1:
        return low
    upper = low + 1
    midpoint = (_fp32_value(low) + _fp32_value(upper)) / 2
    comparison = head_dim * midpoint * midpoint
    if comparison < 1:
        return upper
    if comparison > 1:
        return low
    return low if low & 1 == 0 else upper


INITIAL_MAX_BITS = _fraction_to_fp32_bits(Fraction(-(10 ** 30)))


@lru_cache(maxsize=512)
def _exp_bits_cached(bits: int, max_precision: int) -> int:
    value = _finite_fraction(bits)
    if value == 0:
        return _ONE
    if value <= -104:
        return 0
    if value >= 89:
        raise ValueError("exponential result is nonfinite")

    precision = _INITIAL_PRECISION
    while precision <= max_precision:
        lower, upper = _exp_interval(value, precision)
        lower_bits = _fraction_to_fp32_bits(lower)
        upper_bits = _fraction_to_fp32_bits(upper)
        if lower_bits == upper_bits:
            if (lower_bits & 0x7FFFFFFF) >= _INF:
                raise ValueError("exponential result is nonfinite")
            return lower_bits
        precision *= 2
    raise ArithmeticError("exponential binary32 rounding interval did not converge")


def exp_bits(bits: int, *, max_precision: int = _DEFAULT_MAX_PRECISION) -> int:
    """Correctly round real exp of one finite binary32 input.

    Exact zero and the proven ``x <= -104`` / ``x >= 89`` threshold branches do
    not consume a certification attempt, so they remain decisive with a zero
    budget.  Other values require agreement at one legal doubling precision.
    """
    bits = _unsigned(bits, 32)
    max_precision = _validate_precision(max_precision, "max_precision")
    return _exp_bits_cached(bits, max_precision)
