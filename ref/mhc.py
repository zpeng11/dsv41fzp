"""P0035: single-token mHC residual mixing and RMSNorm CPU oracle under docs/BLOCK.md.

The fixed mainline contract uses binary32 RNE at every stated stage and keeps all
public inputs and outputs as encoded bit patterns. The ordinary and observing
entry points share one numerical core. Nonlinear results are certified with
exact rational comparisons and isolated Decimal intervals; failure to certify is
an error rather than a host-libm fallback.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import isqrt

from ref.expert import _fraction_to_fp32_bits, _multiply_fp32_bits
from ref.formats import _unsigned, fp32_bits_to_bf16
from ref.router import (
    _add_fp32_bits,
    _decimal_context,
    _divide_fp32_bits,
    _encoded_sequence,
    _finite_fraction,
    _require_finite_bf16,
    _require_finite_fp32,
)


_SIGN = 0x80000000
_INF = 0x7F800000
_ONE = 0x3F800000
_TWO = 0x40000000
_H = 4
_T = 20
_MIX = (2 + _H) * _H
_STATISTIC_LIMIT = 1 << 24
_INITIAL_PRECISION = 192
_MAX_PRECISION = 3072
_EXP_ZERO = Fraction(-104)
_EXP_OVERFLOW = Fraction(8873, 100)
_SIGMOID_SATURATION = Fraction(104)

_NORM_EPSILON_BITS = _fraction_to_fp32_bits(Fraction(1, 10 ** 20))
_HC_EPSILON_BITS = _fraction_to_fp32_bits(Fraction(1, 10 ** 6))


@dataclass(frozen=True)
class HcParams:
    """Row-major FP32 mHC parameters snapshotted at construction and revalidated per entry."""

    dim: int
    fn_bits: Sequence[int]
    scale_bits: Sequence[int]
    base_bits: Sequence[int]

    def __post_init__(self):
        dim, fn, scale, base = _validate_params(
            self.dim, self.fn_bits, self.scale_bits, self.base_bits
        )
        object.__setattr__(self, "dim", dim)
        object.__setattr__(self, "fn_bits", fn)
        object.__setattr__(self, "scale_bits", scale)
        object.__setattr__(self, "base_bits", base)


@dataclass(frozen=True)
class RMSNormTrace:
    output: tuple[int, ...]
    mean_bits: int
    denominator_bits: int
    inverse_bits: int
    normalized_bits: tuple[int, ...]
    weighted_bits: tuple[int, ...]


@dataclass(frozen=True)
class HcPreTrace:
    output: tuple[int, ...]
    collapsed_bits: tuple[int, ...]


@dataclass(frozen=True)
class HcPostTrace:
    output: tuple[int, ...]
    expanded_bits: tuple[int, ...]
    mixed_bits: tuple[int, ...]
    merged_bits: tuple[int, ...]


@dataclass(frozen=True)
class SplitSinkhornTrace:
    output: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    pre_logits_bits: tuple[int, ...]
    pre_sigmoid_bits: tuple[int, ...]
    post_logits_bits: tuple[int, ...]
    post_sigmoid_bits: tuple[int, ...]
    comb_logits_bits: tuple[int, ...]
    row_max_bits: tuple[int, ...]
    shifted_bits: tuple[int, ...]
    exp_bits: tuple[int, ...]
    initial_row_denominators_bits: tuple[int, ...]
    softmax_bits: tuple[int, ...]
    initial_column_denominators_bits: tuple[int, ...]
    initial_comb_bits: tuple[int, ...]
    iteration_row_denominators_bits: tuple[tuple[int, ...], ...]
    iteration_row_comb_bits: tuple[tuple[int, ...], ...]
    iteration_column_denominators_bits: tuple[tuple[int, ...], ...]
    iteration_column_comb_bits: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class HcMixesTrace:
    output: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    mean_bits: int
    denominator_bits: int
    inverse_bits: int
    linear_bits: tuple[int, ...]
    mixes_bits: tuple[int, ...]
    split: SplitSinkhornTrace


def _finite(bits: int, stage: str) -> int:
    """Reject a nonfinite FP32 stage result, allowing subnormals and signed zeros."""
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError(f"{stage} must be finite")
    return bits


def _positive(bits: int, stage: str) -> int:
    """Require a strictly positive finite FP32 value, as needed by denominators."""
    if bits & _SIGN or not 0 < (bits & 0x7FFFFFFF) < _INF:
        raise ValueError(f"{stage} must be finite and positive")
    return bits


def _add(left: int, right: int, stage: str) -> int:
    return _finite(_add_fp32_bits(left, right), stage)


def _subtract(left: int, right: int, stage: str) -> int:
    return _finite(_add_fp32_bits(left, right ^ _SIGN), stage)


def _multiply(left: int, right: int, stage: str) -> int:
    return _finite(_multiply_fp32_bits(left, right), stage)


def _divide(numerator: int, denominator: int, stage: str) -> int:
    return _finite(_divide_fp32_bits(numerator, _positive(denominator, stage)), stage)


def _sum(values, stage: str = "reduction prefix sum") -> int:
    """Accumulate an ordered FP32 sequence from positive zero, checking every prefix."""
    total = 0
    for value in values:
        total = _add(total, value, stage)
    return total


def _integer_bits(value: int) -> int:
    """Encode a small exact integer count as a binary32 divisor."""
    return _fraction_to_fp32_bits(Fraction(value))


def _exp_fp32_bits(bits: int) -> int:
    """Correctly round the real exponential once for one finite binary32 input.

    Decimal exp is correctly rounded but ignores the context rounding mode, so
    each attempt encloses the exact result with half an ulp on both sides before
    either endpoint is rounded back to binary32. The decimal argument is consumed
    only when it exactly reproduces the binary32 input, so no argument-conversion
    error enters the enclosure; otherwise precision doubles. Inputs at or above
    88.73 exceed 2**128 and cannot produce a finite binary32; inputs at or below
    -104 fall below 2**-150 and round to positive zero.
    """
    bits = _unsigned(bits, 32)
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError("exp input must be finite FP32")
    value = _finite_fraction(bits)
    if value >= _EXP_OVERFLOW:
        raise ValueError("exponential result must be finite")
    if value <= _EXP_ZERO:
        return 0
    precision = _INITIAL_PRECISION
    while precision <= _MAX_PRECISION:
        context = _decimal_context(precision)
        argument = context.divide(Decimal(value.numerator), Decimal(value.denominator))
        if Fraction(argument) != value:
            precision *= 2
            continue
        exponential = context.exp(argument)
        center = Fraction(exponential)
        half = Fraction(10) ** (exponential.adjusted() - precision + 1) / 2
        lower = _fraction_to_fp32_bits(center - half)
        upper = _fraction_to_fp32_bits(center + half)
        if lower == upper:
            return _finite(lower, "exponential result")
        precision *= 2
    raise ArithmeticError("exponential binary32 rounding interval did not converge")


def _sigmoid_fp32_bits(bits: int) -> int:
    """Correctly round the real logistic function once for one finite binary32 input.

    The interval for ``exp(-t)`` is transported through the exact rational form
    ``1/(1+E)`` in the decreasing direction, and the decimal argument is consumed
    only when it exactly reproduces the negated binary32 input. Inputs at or above
    104 give a value within 2**-150 of one and round to one; inputs at or below
    -104 round to positive zero.
    """
    bits = _unsigned(bits, 32)
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError("sigmoid input must be finite FP32")
    value = _finite_fraction(bits)
    if value >= _SIGMOID_SATURATION:
        return _ONE
    if value <= -_SIGMOID_SATURATION:
        return 0
    argument_value = -value
    precision = _INITIAL_PRECISION
    while precision <= _MAX_PRECISION:
        context = _decimal_context(precision)
        argument = context.divide(
            Decimal(argument_value.numerator), Decimal(argument_value.denominator)
        )
        if Fraction(argument) != argument_value:
            precision *= 2
            continue
        exponential = context.exp(argument)
        center = Fraction(exponential)
        half = Fraction(10) ** (exponential.adjusted() - precision + 1) / 2
        lower = _fraction_to_fp32_bits(1 / (1 + center + half))
        upper = _fraction_to_fp32_bits(1 / (1 + center - half))
        if lower == upper:
            return _finite(lower, "sigmoid result")
        precision *= 2
    raise ArithmeticError("sigmoid binary32 rounding interval did not converge")


def _rsqrt_fp32_bits(bits: int) -> int:
    """Correctly round the real reciprocal square root in a single rounding.

    Integer ``isqrt`` on the reciprocal supplies a starting point; exact rational
    comparisons locate the adjacent binary32 values and an exact squared midpoint
    comparison applies ties to even. The result is not a rounded square root
    divided into one.
    """
    bits = _unsigned(bits, 32)
    if bits & _SIGN or not 0 < (bits & 0x7FFFFFFF) < _INF:
        raise ValueError("rsqrt input must be finite and positive")
    value = _finite_fraction(bits)
    reciprocal = 1 / value
    scale = 200
    approximation = Fraction(
        isqrt((reciprocal.numerator << (2 * scale)) // reciprocal.denominator),
        1 << scale,
    )
    candidate = min(_fraction_to_fp32_bits(approximation), 0x7F7FFFFF)
    while candidate > 0 and value * _finite_fraction(candidate) ** 2 > 1:
        candidate -= 1
    while candidate < 0x7F7FFFFF and value * _finite_fraction(candidate + 1) ** 2 <= 1:
        candidate += 1
    lower = _finite_fraction(candidate)
    upper = Fraction(1 << 128) if candidate == 0x7F7FFFFF else _finite_fraction(candidate + 1)
    midpoint = (lower + upper) / 2
    comparison = value * midpoint * midpoint
    if comparison < 1:
        rounded = candidate + 1
    elif comparison > 1:
        rounded = candidate
    else:
        rounded = candidate if candidate & 1 == 0 else candidate + 1
    return _finite(rounded, "rsqrt result")


def _rms_norm(x_bf16, weight_bf16, *, observe: bool):
    """Normalize one BF16 hidden row and scale it by one BF16 weight row."""
    x = _encoded_sequence(x_bf16, 16)
    weight = _encoded_sequence(weight_bf16, 16)
    if len(x) != len(weight):
        raise ValueError("weight length must equal input length")
    d = len(x)
    if not 0 < d <= _STATISTIC_LIMIT:
        raise ValueError("D must be positive and at most 2**24")
    _require_finite_bf16(x, "input")
    _require_finite_bf16(weight, "weight")

    mean = _divide(
        _sum(
            (_multiply(value << 16, value << 16, "squared input") for value in x),
            "squared-input prefix sum",
        ),
        _integer_bits(d),
        "mean",
    )
    denominator = _add(mean, _NORM_EPSILON_BITS, "denominator")
    inverse = _rsqrt_fp32_bits(denominator)
    normalized, weighted, output = [], [], []
    for value, scale in zip(x, weight):
        norm = _multiply(value << 16, inverse, "normalized value")
        scaled = _multiply(scale << 16, norm, "weighted value")
        normalized.append(norm)
        weighted.append(scaled)
        output.append(fp32_bits_to_bf16(scaled))
    if observe:
        return RMSNormTrace(
            tuple(output), mean, denominator, inverse,
            tuple(normalized), tuple(weighted),
        )
    return tuple(output)


def _validate_params(dim, fn_bits, scale_bits, base_bits):
    """Snapshot and completely validate one parameter description."""
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("dim must be an integer")
    if dim <= 0 or _H * dim > _STATISTIC_LIMIT:
        raise ValueError("dim must be positive with H*D at most 2**24")
    fn = _encoded_sequence(fn_bits, 32)
    scale = _encoded_sequence(scale_bits, 32)
    base = _encoded_sequence(base_bits, 32)
    if len(scale) != 3:
        raise ValueError("scale length must be 3")
    if len(base) != _MIX:
        raise ValueError("base length must be (2+H)*H")
    if len(fn) != _MIX * _H * dim:
        raise ValueError("fn length must be (2+H)*H*H*D")
    _require_finite_fp32(fn, "fn")
    _require_finite_fp32(scale, "scale")
    _require_finite_fp32(base, "base")
    return dim, fn, scale, base


def _hc_params(params):
    """Recheck and snapshot one already-validated parameter description."""
    if not isinstance(params, HcParams):
        raise TypeError("params must be an HcParams")
    return _validate_params(
        params.dim, params.fn_bits, params.scale_bits, params.base_bits
    )


def _split_inputs(mixes_bits, scale_bits, base_bits):
    """Snapshot and validate every coefficient-split input before computation."""
    mixes = _encoded_sequence(mixes_bits, 32)
    scale = _encoded_sequence(scale_bits, 32)
    base = _encoded_sequence(base_bits, 32)
    if len(mixes) != _MIX:
        raise ValueError("mixes length must be (2+H)*H")
    if len(scale) != 3:
        raise ValueError("scale length must be 3")
    if len(base) != _MIX:
        raise ValueError("base length must be (2+H)*H")
    _require_finite_fp32(mixes, "mixes")
    _require_finite_fp32(scale, "scale")
    _require_finite_fp32(base, "base")
    return mixes, scale, base


def _split_sinkhorn(mixes, scale, base, *, observe: bool):
    """Split pre/post/comb coefficients and balance comb with finite Sinkhorn rounds."""
    pre_logits, pre_sigmoid, pre = [], [], []
    for j in range(_H):
        logit = _add(
            _multiply(mixes[j], scale[0], "pre logit product"), base[j], "pre logit"
        )
        sigmoid = _sigmoid_fp32_bits(logit)
        pre_logits.append(logit)
        pre_sigmoid.append(sigmoid)
        pre.append(_add(sigmoid, _HC_EPSILON_BITS, "pre coefficient"))
    post_logits, post_sigmoid, post = [], [], []
    for j in range(_H):
        logit = _add(
            _multiply(mixes[_H + j], scale[1], "post logit product"),
            base[_H + j], "post logit",
        )
        sigmoid = _sigmoid_fp32_bits(logit)
        post_logits.append(logit)
        post_sigmoid.append(sigmoid)
        post.append(_multiply(sigmoid, _TWO, "post coefficient"))
    comb_logits = []
    for j in range(_H):
        for k in range(_H):
            index = 2 * _H + j * _H + k
            comb_logits.append(_add(
                _multiply(mixes[index], scale[2], "comb logit product"),
                base[index], "comb logit",
            ))

    comb = list(comb_logits)
    row_max, shifted, exp_bits = [], [], []
    initial_row_denominators, softmax = [], []
    for j in range(_H):
        maximum = 0
        maximum_value = _finite_fraction(comb[j * _H])
        for k in range(1, _H):
            candidate = _finite_fraction(comb[j * _H + k])
            if candidate > maximum_value:
                maximum_value = candidate
                maximum = k
        maximum_bits = comb[j * _H + maximum]
        row_max.append(maximum_bits)
        row_exp = []
        for k in range(_H):
            difference = _subtract(comb[j * _H + k], maximum_bits, "shifted comb logit")
            shifted.append(difference)
            row_exp.append(_exp_fp32_bits(difference))
            exp_bits.append(row_exp[-1])
        denominator = _positive(_sum(row_exp), "initial row denominator")
        initial_row_denominators.append(denominator)
        for k in range(_H):
            quotient = _divide(row_exp[k], denominator, "softmax quotient")
            updated = _add(quotient, _HC_EPSILON_BITS, "softmax coefficient")
            comb[j * _H + k] = updated
            softmax.append(updated)

    initial_column_denominators = []
    initial_comb = [0] * (_H * _H)
    for k in range(_H):
        column = [comb[j * _H + k] for j in range(_H)]
        denominator = _positive(
            _add(_sum(column), _HC_EPSILON_BITS, "initial column denominator"),
            "initial column denominator",
        )
        initial_column_denominators.append(denominator)
        for j in range(_H):
            updated = _divide(comb[j * _H + k], denominator, "initial column coefficient")
            comb[j * _H + k] = updated
            initial_comb[j * _H + k] = updated

    iteration_row_denominators, iteration_row_comb = [], []
    iteration_column_denominators, iteration_column_comb = [], []
    for _ in range(_T - 1):
        row_denominators = []
        for j in range(_H):
            row = [comb[j * _H + k] for k in range(_H)]
            denominator = _positive(
                _add(_sum(row), _HC_EPSILON_BITS, "row denominator"), "row denominator"
            )
            row_denominators.append(denominator)
            for k in range(_H):
                comb[j * _H + k] = _divide(comb[j * _H + k], denominator, "row coefficient")
        iteration_row_denominators.append(tuple(row_denominators))
        iteration_row_comb.append(tuple(comb))
        column_denominators = []
        for k in range(_H):
            column = [comb[j * _H + k] for j in range(_H)]
            denominator = _positive(
                _add(_sum(column), _HC_EPSILON_BITS, "column denominator"),
                "column denominator",
            )
            column_denominators.append(denominator)
            for j in range(_H):
                comb[j * _H + k] = _divide(
                    comb[j * _H + k], denominator, "column coefficient"
                )
        iteration_column_denominators.append(tuple(column_denominators))
        iteration_column_comb.append(tuple(comb))

    output = (tuple(pre), tuple(post), tuple(comb))
    if observe:
        return SplitSinkhornTrace(
            output,
            tuple(pre_logits),
            tuple(pre_sigmoid),
            tuple(post_logits),
            tuple(post_sigmoid),
            tuple(comb_logits),
            tuple(row_max),
            tuple(shifted),
            tuple(exp_bits),
            tuple(initial_row_denominators),
            tuple(softmax),
            tuple(initial_column_denominators),
            tuple(initial_comb),
            tuple(iteration_row_denominators),
            tuple(iteration_row_comb),
            tuple(iteration_column_denominators),
            tuple(iteration_column_comb),
        )
    return output


def _hc_mixes(residual_bf16, params, *, observe: bool):
    """Project the flattened residual stream and split its coefficients."""
    dim, fn, scale, base = _hc_params(params)
    flat = _encoded_sequence(residual_bf16, 16)
    if len(flat) != _H * dim:
        raise ValueError("residual length must be H*D")
    _require_finite_bf16(flat, "residual")

    length = len(flat)
    mean = _divide(
        _sum(
            (_multiply(value << 16, value << 16, "squared residual") for value in flat),
            "squared-residual prefix sum",
        ),
        _integer_bits(length),
        "mean",
    )
    denominator = _add(mean, _NORM_EPSILON_BITS, "denominator")
    inverse = _rsqrt_fp32_bits(denominator)
    linear = []
    for row in range(_MIX):
        offset = row * length
        linear.append(_sum(
            (
                _multiply(flat[index] << 16, fn[offset + index], "projection product")
                for index in range(length)
            ),
            "projection prefix sum",
        ))
    mixes = [_multiply(value, inverse, "mix coefficient") for value in linear]
    split = _split_sinkhorn(mixes, scale, base, observe=observe)
    if observe:
        return HcMixesTrace(
            split.output, mean, denominator, inverse,
            tuple(linear), tuple(mixes), split,
        )
    return split


def _hc_pre(residual_bf16, pre_bits, *, observe: bool):
    """Collapse the H residual copies into one BF16 row using the pre coefficients."""
    pre = _encoded_sequence(pre_bits, 32)
    if len(pre) != _H:
        raise ValueError("pre length must be H")
    _require_finite_fp32(pre, "pre")
    flat = _encoded_sequence(residual_bf16, 16)
    length = len(flat)
    if length <= 0 or length % _H or length > _STATISTIC_LIMIT:
        raise ValueError("residual length must be a positive multiple of H and at most 2**24")
    _require_finite_bf16(flat, "residual")

    hidden = length // _H
    collapsed = []
    for column in range(hidden):
        collapsed.append(_sum(
            (
                _multiply(pre[copy], flat[copy * hidden + column] << 16, "collapse product")
                for copy in range(_H)
            ),
            "collapse prefix sum",
        ))
    output = tuple(fp32_bits_to_bf16(value) for value in collapsed)
    if observe:
        return HcPreTrace(output, tuple(collapsed))
    return output


def _hc_post(x_bf16, residual_bf16, post_bits, comb_bits, *, observe: bool):
    """Expand one BF16 row into H copies and mix the residual copies through comb."""
    x = _encoded_sequence(x_bf16, 16)
    post = _encoded_sequence(post_bits, 32)
    comb = _encoded_sequence(comb_bits, 32)
    residual = _encoded_sequence(residual_bf16, 16)
    hidden = len(x)
    if hidden <= 0 or _H * hidden > _STATISTIC_LIMIT:
        raise ValueError("D must be positive with H*D at most 2**24")
    if len(post) != _H:
        raise ValueError("post length must be H")
    if len(comb) != _H * _H:
        raise ValueError("comb length must be H*H")
    if len(residual) != _H * hidden:
        raise ValueError("residual length must be H*D")
    _require_finite_bf16(x, "input")
    _require_finite_bf16(residual, "residual")
    _require_finite_fp32(post, "post")
    _require_finite_fp32(comb, "comb")

    expanded_bits, mixed_bits, merged_bits, output = [], [], [], []
    for copy in range(_H):
        for column in range(hidden):
            expanded = _multiply(post[copy], x[column] << 16, "expanded value")
            mixed = _sum(
                (
                    _multiply(
                        comb[source * _H + copy],
                        residual[source * hidden + column] << 16,
                        "mixed product",
                    )
                    for source in range(_H)
                ),
                "mixed prefix sum",
            )
            merged = _add(expanded, mixed, "merged value")
            expanded_bits.append(expanded)
            mixed_bits.append(mixed)
            merged_bits.append(merged)
            output.append(fp32_bits_to_bf16(merged))
    if observe:
        return HcPostTrace(
            tuple(output), tuple(expanded_bits), tuple(mixed_bits), tuple(merged_bits)
        )
    return tuple(output)


def rms_norm(x_bf16: Sequence[int], weight_bf16: Sequence[int]) -> tuple[int, ...]:
    """Normalize one BF16 hidden row and scale it by one BF16 weight row."""
    return _rms_norm(x_bf16, weight_bf16, observe=False)


def trace_rms_norm(x_bf16: Sequence[int], weight_bf16: Sequence[int]) -> RMSNormTrace:
    """Observe the RMSNorm statistics on the ordinary execution core."""
    return _rms_norm(x_bf16, weight_bf16, observe=True)


def hc_mixes(
    residual_bf16: Sequence[int], params: HcParams
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Project the flat residual stream and return the pre, post, and comb coefficients."""
    return _hc_mixes(residual_bf16, params, observe=False)


def trace_hc_mixes(residual_bf16: Sequence[int], params: HcParams) -> HcMixesTrace:
    """Observe the projection, statistics, and coefficient split on the ordinary core."""
    return _hc_mixes(residual_bf16, params, observe=True)


def hc_split_sinkhorn(
    mixes_bits: Sequence[int], scale_bits: Sequence[int], base_bits: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Split one mix vector into pre, post, and Sinkhorn-balanced comb coefficients."""
    mixes, scale, base = _split_inputs(mixes_bits, scale_bits, base_bits)
    return _split_sinkhorn(mixes, scale, base, observe=False)


def trace_hc_split_sinkhorn(
    mixes_bits: Sequence[int], scale_bits: Sequence[int], base_bits: Sequence[int]
) -> SplitSinkhornTrace:
    """Observe every contracted coefficient-split and Sinkhorn stage."""
    mixes, scale, base = _split_inputs(mixes_bits, scale_bits, base_bits)
    return _split_sinkhorn(mixes, scale, base, observe=True)


def hc_pre(residual_bf16: Sequence[int], pre_bits: Sequence[int]) -> tuple[int, ...]:
    """Collapse the H residual copies into one BF16 row using the pre coefficients."""
    return _hc_pre(residual_bf16, pre_bits, observe=False)


def trace_hc_pre(residual_bf16: Sequence[int], pre_bits: Sequence[int]) -> HcPreTrace:
    """Observe the collapsed FP32 row on the ordinary execution core."""
    return _hc_pre(residual_bf16, pre_bits, observe=True)


def hc_post(
    x_bf16: Sequence[int],
    residual_bf16: Sequence[int],
    post_bits: Sequence[int],
    comb_bits: Sequence[int],
) -> tuple[int, ...]:
    """Expand one BF16 row into H copies and mix the residual copies through comb."""
    return _hc_post(x_bf16, residual_bf16, post_bits, comb_bits, observe=False)


def trace_hc_post(
    x_bf16: Sequence[int],
    residual_bf16: Sequence[int],
    post_bits: Sequence[int],
    comb_bits: Sequence[int],
) -> HcPostTrace:
    """Observe the expanded, mixed, and merged FP32 rows on the ordinary core."""
    return _hc_post(x_bf16, residual_bf16, post_bits, comb_bits, observe=True)
