#!/usr/bin/env python3
"""P0049 independent ratio-2 Compressor expectations.

Rebuilds the contracted projection, per-channel max-shift softmax, pooling and
RMSNorm from accepted expectation components only (exact Fraction RNE and the
certified exp / rsqrt / RMSNorm primitives of tests/core/mhc_expected.py).
Nothing here imports ref/compressor or its arithmetic helpers.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402

TRACE_FIELDS = ("output", "kv_projected_bits", "score_projected_bits",
                "pooled_bits", "norm_input_bf16")
OUTPUT_FIELDS = ("state", "latent_bf16")
STATE_FIELDS = ("next_position", "pending_kv_bits", "pending_score_bits")
NORM_EPS = mhc_expected.NORM_EPS
_SIGN = 0x80000000
_INF32 = 0x7F800000
_ZERO32 = 0


def fp32(exact, negative_zero=False):
    return mhc_expected.fp32(exact, negative_zero)


def bf16_of(bits):
    return mhc_expected.bf16_of(bits)


def widen(bits):
    return bits << 16


def finite32(bits):
    return (bits & 0x7FFFFFFF) < _INF32


def value(bits):
    return mhc_expected.value(bits)


def add_bits(left, right):
    return mhc_expected.add_bits(left, right)


def sub_bits(left, right):
    return mhc_expected.sub_bits(left, right)


def mul_bits(left, right):
    return mhc_expected.mul_bits(left, right)


def div_bits(numerator, denominator):
    return mhc_expected.div_bits(numerator, denominator)


def sequential_sum(terms):
    return mhc_expected.sequential_sum(terms)


def exp_bits(bits):
    return mhc_expected.exp_bits(bits)


def _project(input_bf16, weight_bf16, dim, head_dim, *, fault=None):
    """Ordered per-channel FP32 projection with optional completed faults."""
    result = []
    for channel in range(head_dim):
        terms = []
        for index in range(dim):
            product = mul_bits(widen(input_bf16[index]),
                               widen(weight_bf16[channel * dim + index]))
            if fault == "product-bf16":
                product = widen(bf16_of(product))
            terms.append(product)
        if fault == "reverse-projection":
            terms.reverse()
        total = sequential_sum(terms)
        if fault == "projection-bf16":
            total = widen(bf16_of(total))
        result.append(total)
    return tuple(result)


def _maximum(left, right):
    """Select the larger value and keep slot 0 on an exact tie."""
    return left if value(left) >= value(right) else right


def _positive_denominator(bits):
    if not finite32(bits) or value(bits) <= 0:
        raise ValueError("softmax denominator must be finite and positive")
    return bits


def _rms_norm_fp32(x_bits, weight_bf16):
    """Apply the accepted RMSNorm stages to FP32 inputs without a BF16 landing."""
    x = tuple(x_bits)
    weight = tuple(widen(bits) for bits in weight_bf16)
    if not x or len(x) != len(weight):
        raise ValueError("rms_norm operands must be equal nonzero lengths")
    squares = [mul_bits(bits, bits) for bits in x]
    mean = div_bits(sequential_sum(squares), fp32(Fraction(len(x))))
    denominator = add_bits(mean, fp32(NORM_EPS))
    inverse = mhc_expected.rsqrt_bits(denominator)
    normalized = [mul_bits(bits, inverse) for bits in x]
    weighted = [mul_bits(weight[index], normalized[index])
                for index in range(len(x))]
    return tuple(bf16_of(bits) for bits in weighted)


def _pool(pending_kv, pending_score, kv, score, norm_weight_bf16, head_dim,
          *, fault=None):
    """Pool one completed channel pair and produce both norm-input view and latent."""
    pooled, norm_input, rms_input = [], [], []
    for channel in range(head_dim):
        if fault == "channel-shift":
            source = (channel + 1) % head_dim
            slot_kv = (pending_kv[source], kv[source])
            slot_score = (pending_score[source], score[source])
        elif fault == "slot-swap":
            slot_kv = (kv[channel], pending_kv[channel])
            slot_score = (pending_score[channel], score[channel])
        else:
            slot_kv = (pending_kv[channel], kv[channel])
            slot_score = (pending_score[channel], score[channel])

        maximum = _maximum(slot_score[0], slot_score[1])
        if fault == "omit-max":
            shifted = slot_score
        else:
            shifted = (sub_bits(slot_score[0], maximum),
                       sub_bits(slot_score[1], maximum))
        exponentials = tuple(exp_bits(bits) for bits in shifted)
        if fault == "single-slot-denominator":
            denominator = _positive_denominator(sequential_sum(exponentials[:1]))
        else:
            denominator = _positive_denominator(sequential_sum(exponentials))
        probabilities = tuple(div_bits(bits, denominator)
                              for bits in exponentials)
        if fault == "probability-bf16":
            probabilities = tuple(widen(bf16_of(bits)) for bits in probabilities)
        terms = [mul_bits(slot_kv[0], probabilities[0]),
                 mul_bits(slot_kv[1], probabilities[1])]
        total = sequential_sum(terms)
        pooled.append(total)
        landing = bf16_of(total)
        norm_input.append(landing)
        rms_input.append(total if fault == "pooled-bf16-bypass"
                         else widen(landing))
    return tuple(pooled), tuple(norm_input), tuple(rms_input)


def expected_step(input_bf16, position, pending_kv_bits, pending_score_bits,
                  wkv_weight_bf16, wgate_weight_bf16, norm_weight_bf16, *,
                  dim, head_dim, fault=None):
    """Evaluate one step and every contracted trace seam."""
    kv = _project(tuple(input_bf16), tuple(wkv_weight_bf16), dim, head_dim,
                  fault=fault)
    score = _project(tuple(input_bf16), tuple(wgate_weight_bf16), dim, head_dim,
                     fault=fault)
    if position % 2 == 0:
        return {
            "next_position": position + 1,
            "pending_kv_bits": kv,
            "pending_score_bits": score,
            "latent_bf16": None,
            "kv_projected_bits": kv,
            "score_projected_bits": score,
            "pooled_bits": None,
            "norm_input_bf16": None,
        }

    pooled, norm_input, rms_input = _pool(
        tuple(pending_kv_bits), tuple(pending_score_bits), kv, score,
        tuple(norm_weight_bf16), head_dim, fault=fault,
    )
    if fault == "pooled-bf16-bypass":
        latent = _rms_norm_fp32(rms_input, tuple(norm_weight_bf16))
    else:
        latent = mhc_expected.expected_rms_norm(
            norm_input, tuple(norm_weight_bf16))["output"]
    return {
        "next_position": position + 1,
        "pending_kv_bits": (_ZERO32,) * head_dim,
        "pending_score_bits": (_ZERO32,) * head_dim,
        "latent_bf16": latent,
        "kv_projected_bits": kv,
        "score_projected_bits": score,
        "pooled_bits": pooled,
        "norm_input_bf16": norm_input,
    }
