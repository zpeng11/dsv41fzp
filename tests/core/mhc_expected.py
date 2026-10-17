#!/usr/bin/env python3
"""P0035 independent mHC / RMSNorm expectation construction.

Standard library only.  Expectations are built from exact Fraction arithmetic,
the frozen FP32/BF16 encoding searches of tests/quant/test_formats.py, and
certified exp / sigmoid / rsqrt intervals.  Nothing here imports or calls
ref/mhc.py, host libm, Decimal exponentials or NumPy, and every later expected
stage consumes only the bits produced by the earlier expected stage.
"""

import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
_QUANT = str(_ROOT / "tests" / "quant")
if _QUANT not in sys.path:
    sys.path.insert(0, _QUANT)

import test_formats as fmt

H = 4
T = 20
ROWS = (2 + H) * H
NORM_EPS = Fraction(1, 10 ** 20)
HC_EPS = Fraction(1, 10 ** 6)
TWO = Fraction(2)
_INF32 = 0x7F800000
_SIGN = 0x80000000
_MAX_FINITE = 0x7F7FFFFF

RMS_FIELDS = ("output", "mean_bits", "denominator_bits", "inverse_bits",
              "normalized_bits", "weighted_bits")
SPLIT_FIELDS = (
    "output", "pre_logits_bits", "pre_sigmoid_bits", "post_logits_bits",
    "post_sigmoid_bits", "comb_logits_bits", "row_max_bits", "shifted_bits",
    "exp_bits", "initial_row_denominators_bits", "softmax_bits",
    "initial_column_denominators_bits", "initial_comb_bits",
    "iteration_row_denominators_bits", "iteration_row_comb_bits",
    "iteration_column_denominators_bits", "iteration_column_comb_bits",
)
MIXES_FIELDS = ("output", "mean_bits", "denominator_bits", "inverse_bits",
                "linear_bits", "mixes_bits", "split")
PRE_FIELDS = ("output", "collapsed_bits")
POST_FIELDS = ("output", "expanded_bits", "mixed_bits", "merged_bits")


def fp32(exact, negative_zero=False):
    return fmt.nearest_fp32_bits(exact, negative_zero)


def bf16_of(bits):
    return fmt.nearest_bf16_bits(bits)


def widen16(bits):
    return bits << 16


def finite32(bits):
    return (bits & 0x7FFFFFFF) < _INF32


def value(bits):
    if not finite32(bits):
        raise ValueError("non-finite FP32 expectation operand")
    decoded = fmt.expected_binary(bits, 23)
    if decoded is None:
        raise ValueError("non-finite FP32 expectation operand")
    return decoded


def _checked(exact, negative_zero=False):
    bits = fmt.nearest_fp32_bits(exact, negative_zero)
    if not finite32(bits):
        raise ValueError("expectation produced a non-finite FP32 result")
    return bits


def add_bits(left, right):
    exact = value(left) + value(right)
    return _checked(exact, exact == 0 and (left & right & _SIGN) != 0)


def sub_bits(left, right):
    exact = value(left) - value(right)
    negative_zero = exact == 0 and left == _SIGN and right == 0
    return _checked(exact, negative_zero)


def mul_bits(left, right):
    exact = value(left) * value(right)
    return _checked(exact, exact == 0 and bool((left ^ right) & _SIGN))


def div_bits(numerator, denominator):
    if value(denominator) == 0:
        raise ValueError("division denominator is zero")
    exact = value(numerator) / value(denominator)
    return _checked(exact, exact == 0 and bool((numerator ^ denominator) & _SIGN))


def sequential_sum(terms):
    acc = 0
    for term in terms:
        acc = add_bits(acc, term)
    return acc


def _outward(quantity, precision, upper=False):
    scaled = quantity * (1 << precision)
    whole, remainder = divmod(scaled.numerator, scaled.denominator)
    return Fraction(whole + bool(upper and remainder), 1 << precision)


def _exp_positive(upper_value, terms, precision):
    """Bound exp(upper_value), upper_value >= 0, with a Taylor sum and remainder."""
    reduced, squares = upper_value, 0
    while reduced > Fraction(1, 2):
        reduced /= 2
        squares += 1
    term = total = Fraction(1)
    for index in range(1, terms + 1):
        term *= reduced / index
        total += term
    next_term = term * reduced / (terms + 1)
    low = _outward(total, precision)
    high = _outward(total + next_term / (1 - reduced / (terms + 2)), precision, upper=True)
    for _ in range(squares):
        low = _outward(low * low, precision)
        high = _outward(high * high, precision, upper=True)
    return low, high


@lru_cache(maxsize=None)
def _exp_negative_interval(magnitude):
    """Certified (low, high) bracket of exp(-magnitude) with both ends rounding alike."""
    if magnitude < 0:
        raise ValueError("exp interval magnitude must be nonnegative")
    if magnitude > Fraction(104):
        return Fraction(0), fmt.power2(-150)
    best = None
    for terms in (24, 48, 96, 192, 384):
        low_pos, high_pos = _exp_positive(magnitude, terms, 32 * terms)
        low, high = 1 / high_pos, 1 / low_pos
        best = (low, high, terms)
        if fp32(low) == fp32(high):
            return low, high
    low, high, terms = best
    raise ArithmeticError(
        f"exp(-{magnitude}) rounding not certified at {terms} terms")


@lru_cache(maxsize=None)
def exp_bits(bits):
    argument = value(bits)
    if argument > 0:
        raise ValueError("mHC exp arguments are nonpositive shifted logits")
    return _round_interval(_exp_negative_interval(-argument))


def _round_interval(bracket):
    low_bits, high_bits = fp32(bracket[0]), fp32(bracket[1])
    if low_bits != high_bits:
        raise ArithmeticError(f"nonlinear rounding not certified: {bracket}")
    return low_bits


@lru_cache(maxsize=None)
def sigmoid_bits(bits):
    argument = value(bits)
    if argument >= 0:
        low_exp, high_exp = _exp_negative_interval(argument)
        low, high = 1 / (1 + high_exp), 1 / (1 + low_exp)
    else:
        low_exp, high_exp = _exp_negative_interval(-argument)
        low, high = low_exp / (1 + low_exp), high_exp / (1 + high_exp)
    return _round_interval((low, high))


def _rsqrt_fraction(radicand):
    """Correctly rounded 1/sqrt(radicand) by FP32 grid search and squared midpoints."""
    if radicand <= 0:
        raise ValueError("rsqrt radicand must be positive")
    low, high = 1, _MAX_FINITE
    while low < high:
        middle = (low + high) // 2
        if fmt.expected_binary(middle, 23) ** 2 * radicand < 1:
            low = middle + 1
        else:
            high = middle
    upper = low
    upper_value = fmt.expected_binary(upper, 23)
    if upper_value * upper_value * radicand == 1:
        return upper
    lower = upper - 1
    midpoint = (fmt.expected_binary(lower, 23) + upper_value) / 2
    comparison = midpoint * midpoint * radicand
    if comparison > 1:
        return lower
    if comparison < 1:
        return upper
    return lower if lower % 2 == 0 else upper


@lru_cache(maxsize=None)
def rsqrt_bits(bits):
    return _rsqrt_fraction(value(bits))


def _rows(values, width, name):
    result = tuple(tuple(row) for row in values)
    for row in result:
        if len(row) != width:
            raise ValueError(f"{name} rows must have length {width}")
    return result


def expected_rms_norm(x_bf16, weight_bf16, fault=None):
    x = tuple(widen16(bits) for bits in x_bf16)
    weight = tuple(widen16(bits) for bits in weight_bf16)
    if not x or len(x) != len(weight):
        raise ValueError("rms_norm operands must be equal nonzero lengths")
    squares = [mul_bits(bits, bits) for bits in x]
    mean = div_bits(sequential_sum(squares), fp32(Fraction(len(x))))
    denominator = mean if fault == "omit-eps" else add_bits(mean, fp32(NORM_EPS))
    inverse = rsqrt_bits(denominator)
    normalized = [mul_bits(bits, inverse) for bits in x]
    if fault == "premature-bf16":
        weighted = [mul_bits(weight[i], widen16(bf16_of(normalized[i])))
                    for i in range(len(x))]
    else:
        weighted = [mul_bits(weight[i], normalized[i]) for i in range(len(x))]
    return dict(
        output=tuple(bf16_of(bits) for bits in weighted),
        mean_bits=mean, denominator_bits=denominator, inverse_bits=inverse,
        normalized_bits=tuple(normalized), weighted_bits=tuple(weighted),
    )


def expected_split_sinkhorn(mixes_bits, scale_bits, base_bits, fault=None):
    mixes = tuple(mixes_bits)
    scale = tuple(scale_bits)
    base = tuple(base_bits)
    if len(mixes) != ROWS or len(scale) != 3 or len(base) != ROWS:
        raise ValueError("split_sinkhorn operand shapes")
    epsilon = fp32(NORM_EPS) if fault == "eps-is-norm-eps" else fp32(HC_EPS)
    add_epsilon = fault != "omit-eps"

    def bias(bits):
        return add_bits(bits, epsilon) if add_epsilon else bits

    pre_logits = [add_bits(mul_bits(mixes[j], scale[0]), base[j]) for j in range(H)]
    pre_sigmoid = [sigmoid_bits(bits) for bits in pre_logits]
    pre = [bias(bits) for bits in pre_sigmoid]
    post_logits = [add_bits(mul_bits(mixes[H + j], scale[1]), base[H + j])
                   for j in range(H)]
    post_sigmoid = [sigmoid_bits(bits) for bits in post_logits]
    post = [mul_bits(fp32(TWO), bits) for bits in post_sigmoid]
    comb_logits = [add_bits(mul_bits(mixes[2 * H + j * H + k], scale[2]),
                            base[2 * H + j * H + k])
                   for j in range(H) for k in range(H)]

    row_max = []
    for j in range(H):
        best = j * H
        for k in range(1, H):
            if value(comb_logits[j * H + k]) > value(comb_logits[best]):
                best = j * H + k
        row_max.append(comb_logits[best])
    shifted = [sub_bits(comb_logits[j * H + k], row_max[j])
               for j in range(H) for k in range(H)]
    exponentials = [exp_bits(bits) for bits in shifted]
    initial_row_denominators = [sequential_sum(exponentials[j * H:(j + 1) * H])
                                for j in range(H)]
    if fault == "eps-before-divide":
        softmax = [div_bits(exponentials[j * H + k],
                            add_bits(initial_row_denominators[j], epsilon))
                   for j in range(H) for k in range(H)]
    else:
        softmax = [bias(div_bits(exponentials[j * H + k],
                                 initial_row_denominators[j]))
                   for j in range(H) for k in range(H)]

    def column_denominators(matrix):
        denominators = []
        for k in range(H):
            if fault == "axis-swap":
                indices = [k * H + other for other in range(H)]
            else:
                indices = [j * H + k for j in range(H)]
            denominators.append(sequential_sum([matrix[index] for index in indices]))
        return [bias(item) for item in denominators]

    if fault == "init-skip-column":
        matrix = list(softmax)
        initial_column_denominators = []
        initial_column_matrix = tuple(matrix)
    else:
        initial_column_denominators = column_denominators(softmax)
        matrix = [div_bits(softmax[j * H + k], initial_column_denominators[k])
                  for j in range(H) for k in range(H)]
        initial_column_matrix = tuple(matrix)

    round_row_denominators, round_row_matrix = [], []
    round_column_denominators, round_column_matrix = [], []
    for _ in range(T - 1):
        if fault == "iteration-order":
            column_den = column_denominators(matrix)
            matrix = [div_bits(matrix[j * H + k], column_den[k])
                      for j in range(H) for k in range(H)]
            round_column_denominators.append(tuple(column_den))
            round_column_matrix.append(tuple(matrix))
            row_den = [bias(sequential_sum([matrix[j * H + k] for k in range(H)]))
                       for j in range(H)]
            matrix = [div_bits(matrix[j * H + k], row_den[j])
                      for j in range(H) for k in range(H)]
            round_row_denominators.append(tuple(row_den))
            round_row_matrix.append(tuple(matrix))
        else:
            row_den = [bias(sequential_sum([matrix[j * H + k] for k in range(H)]))
                       for j in range(H)]
            matrix = [div_bits(matrix[j * H + k], row_den[j])
                      for j in range(H) for k in range(H)]
            round_row_denominators.append(tuple(row_den))
            round_row_matrix.append(tuple(matrix))
            column_den = column_denominators(matrix)
            matrix = [div_bits(matrix[j * H + k], column_den[k])
                      for j in range(H) for k in range(H)]
            round_column_denominators.append(tuple(column_den))
            round_column_matrix.append(tuple(matrix))

    return dict(
        output=(tuple(pre), tuple(post), tuple(matrix)),
        pre_logits_bits=tuple(pre_logits), pre_sigmoid_bits=tuple(pre_sigmoid),
        post_logits_bits=tuple(post_logits), post_sigmoid_bits=tuple(post_sigmoid),
        comb_logits_bits=tuple(comb_logits), row_max_bits=tuple(row_max),
        shifted_bits=tuple(shifted), exp_bits=tuple(exponentials),
        initial_row_denominators_bits=tuple(initial_row_denominators),
        softmax_bits=tuple(softmax),
        initial_column_denominators_bits=tuple(initial_column_denominators),
        initial_comb_bits=initial_column_matrix,
        iteration_row_denominators_bits=tuple(round_row_denominators),
        iteration_row_comb_bits=tuple(round_row_matrix),
        iteration_column_denominators_bits=tuple(round_column_denominators),
        iteration_column_comb_bits=tuple(round_column_matrix),
    )


def expected_hc_mixes(residual_bf16, fn_bits, scale_bits, base_bits, fault=None):
    flat = [widen16(bits) for bits in residual_bf16]
    fn = tuple(fn_bits)
    if not flat or len(flat) % H or len(fn) != ROWS * len(flat):
        raise ValueError("hc_mixes residual and fn shapes")
    rows = [fn[index * len(flat):(index + 1) * len(flat)] for index in range(ROWS)]
    divisor = fp32(Fraction(len(flat) // H if fault == "mean-over-hidden"
                            else len(flat)))
    squares = [mul_bits(bits, bits) for bits in flat]
    mean = div_bits(sequential_sum(squares), divisor)
    denominator = add_bits(mean, fp32(NORM_EPS))
    inverse = rsqrt_bits(denominator)
    linear = []
    for row in rows:
        order = range(len(flat) - 1, -1, -1) if fault == "reverse-projection" \
            else range(len(flat))
        linear.append(sequential_sum([mul_bits(flat[k], row[k]) for k in order]))
    mixes = [mul_bits(item, inverse) for item in linear]
    if fault == "premature-bf16":
        mixes = [widen16(bf16_of(item)) for item in mixes]
    split = expected_split_sinkhorn(mixes, scale_bits, base_bits)
    return dict(
        output=split["output"], mean_bits=mean, denominator_bits=denominator,
        inverse_bits=inverse, linear_bits=tuple(linear), mixes_bits=tuple(mixes),
        split=split,
    )


def expected_hc_pre(residual_bf16, pre_bits, fault=None):
    flat = [widen16(bits) for bits in residual_bf16]
    pre = tuple(pre_bits)
    if len(flat) % H or not flat or len(pre) != H:
        raise ValueError("hc_pre operand shapes")
    depth = len(flat) // H
    collapsed = []
    for d in range(depth):
        if fault == "duplicate-residual":
            doubled = [add_bits(flat[h * depth + d], flat[h * depth + d])
                       for h in range(H)]
            collapsed.append(sequential_sum(
                [mul_bits(pre[h], doubled[h]) for h in range(H)]))
        else:
            collapsed.append(sequential_sum(
                [mul_bits(pre[h], flat[h * depth + d]) for h in range(H)]))
    return dict(output=tuple(bf16_of(bits) for bits in collapsed),
                collapsed_bits=tuple(collapsed))


def expected_hc_post(x_bf16, residual_bf16, post_bits, comb_bits, fault=None):
    x = [widen16(bits) for bits in x_bf16]
    flat = [widen16(bits) for bits in residual_bf16]
    post = tuple(post_bits)
    comb = tuple(comb_bits)
    if not x or len(flat) != H * len(x) or len(post) != H or len(comb) != H * H:
        raise ValueError("hc_post operand shapes")
    depth = len(x)
    expanded, mixed, merged = [], [], []
    for k in range(H):
        for d in range(depth):
            item = mul_bits(post[k], x[d])
            if fault == "comb-transpose":
                terms = [mul_bits(comb[k * H + j], flat[j * depth + d]) for j in range(H)]
            else:
                terms = [mul_bits(comb[j * H + k], flat[j * depth + d]) for j in range(H)]
            partial = sequential_sum(terms)
            if fault == "omit-residual":
                total = item
            elif fault == "duplicate-residual":
                total = add_bits(item, add_bits(partial, partial))
            else:
                total = add_bits(item, partial)
            expanded.append(item)
            mixed.append(partial)
            merged.append(total)
    return dict(output=tuple(bf16_of(bits) for bits in merged),
                expanded_bits=tuple(expanded), mixed_bits=tuple(mixed),
                merged_bits=tuple(merged))
