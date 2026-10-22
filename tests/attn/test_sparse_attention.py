#!/usr/bin/env python3
"""P0041 directed Python sparse-attention reference acceptance.

The numeric oracle below is local to this test and uses exact ``Fraction``
IEEE rounding plus an independently bounded exponential series.  It does not
call the sparse-attention implementation's arithmetic, scale, or exp helpers.

Entry points:
    python3 tests/attn/test_sparse_attention.py
    python3 tests/attn/test_sparse_attention.py --suite numeric
    python3 tests/attn/test_sparse_attention.py --suite contract
    python3 tests/attn/test_sparse_attention.py --suite environment
"""

import argparse
import contextlib
import ctypes
import dataclasses
import decimal
import io
import math
import platform
import sys
import types
import unittest
from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ref import sparse_attention as impl  # noqa: E402

MARKER = "P0041_SPARSE_ATTENTION_CASES"
MASK32 = 0xFF800000
INF32 = 0x7F800000
INF16 = 0x7F80
NAN16 = 0x7FC1
NAN32 = 0x7FC00001
ONE32 = 0x3F800000
INITIAL_MAX = None
SMALL = impl._Shape(2, 4, 8, 130)
TINY = impl._Shape(1, 4, 4, 130)


def power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


@lru_cache(maxsize=None)
def binary_value(bits, fraction_width):
    fraction_mask = (1 << fraction_width) - 1
    fraction = bits & fraction_mask
    exponent = (bits >> fraction_width) & 0xFF
    if exponent == 0xFF:
        return None
    magnitude = (Fraction(fraction, 1 << fraction_width) * power2(-126)
                 if exponent == 0 else
                 (1 + Fraction(fraction, 1 << fraction_width)) * power2(exponent - 127))
    return -magnitude if bits >> (fraction_width + 8) else magnitude


@lru_cache(maxsize=None)
def fp32_value(bits):
    return binary_value(bits, 23)


@lru_cache(maxsize=None)
def bf16_value(bits):
    return binary_value(bits, 7)


def round_fp32(exact, negative_zero=False):
    exact = Fraction(exact)
    sign = 0x80000000 if exact < 0 or (exact == 0 and negative_zero) else 0
    magnitude = abs(exact)
    maximum = fp32_value(0x7F7FFFFF)
    if magnitude >= maximum + power2(103):
        return sign | INF32
    if magnitude > maximum:
        return sign | 0x7F7FFFFF
    low, high = 0, 0x7F7FFFFF
    while low < high:
        middle = (low + high) // 2
        if fp32_value(middle) < magnitude:
            low = middle + 1
        else:
            high = middle
    upper = low
    if upper == 0 or fp32_value(upper) == magnitude:
        return sign | upper
    lower = upper - 1
    dl = magnitude - fp32_value(lower)
    du = fp32_value(upper) - magnitude
    chosen = lower if dl < du else upper
    if dl == du:
        chosen = lower if lower % 2 == 0 else upper
    return sign | chosen


def round_bf16_value(exact, negative_zero=False):
    fp = round_fp32(exact, negative_zero)
    return fp32_to_bf16(fp)


def fp32_to_bf16(bits):
    sign = (bits >> 16) & 0x8000
    exponent, fraction = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    if exponent == 0xFF:
        return sign | (0x7FC0 if fraction else INF16)
    upper = bits >> 16
    lower = bits & 0xFFFF
    increment = lower > 0x8000 or (lower == 0x8000 and upper & 1)
    return (upper + increment) & 0xFFFF


def checked(bits, label):
    if bits & 0x7FFFFFFF >= INF32:
        raise ValueError(f"independent {label} became nonfinite")
    return bits


def add32(left, right):
    a, b = fp32_value(left), fp32_value(right)
    exact = a + b
    negative_zero = exact == 0 and a == 0 and b == 0 and left >> 31 and right >> 31
    return checked(round_fp32(exact, negative_zero), "addition")


def mul32(left, right):
    exact = fp32_value(left) * fp32_value(right)
    negative_zero = exact == 0 and bool((left ^ right) & 0x80000000)
    return checked(round_fp32(exact, negative_zero), "multiplication")


def div32(left, right):
    denominator = fp32_value(right)
    if denominator == 0:
        raise ValueError("independent zero denominator")
    exact = fp32_value(left) / denominator
    negative_zero = exact == 0 and bool((left ^ right) & 0x80000000)
    return checked(round_fp32(exact, negative_zero), "division")


def negate32(bits):
    return bits ^ 0x80000000


def exp_interval_nonnegative(value, precision):
    reduced = value / 256
    term = Fraction(1)
    total = Fraction(1)
    index = 0
    threshold = power2(-precision)
    while True:
        index += 1
        term = term * reduced / index
        total += term
        next_term = term * reduced / (index + 1)
        ratio = reduced / (index + 2)
        if ratio < 1 and next_term / (1 - ratio) <= threshold:
            lower, upper = total, total + next_term / (1 - ratio)
            break
    for _ in range(8):
        lower, upper = lower * lower, upper * upper
    return lower, upper


def independent_exp(bits):
    value = fp32_value(bits)
    if value == 0:
        return ONE32
    if value <= -104:
        return 0
    for precision in (192, 384, 768, 1536):
        if value > 0:
            lower, upper = exp_interval_nonnegative(value, precision)
        else:
            positive_low, positive_high = exp_interval_nonnegative(-value, precision)
            lower, upper = 1 / positive_high, 1 / positive_low
        low_bits, high_bits = round_fp32(lower), round_fp32(upper)
        if low_bits == high_bits:
            return checked(low_bits, "exponential")
    raise ArithmeticError("independent exponential interval did not certify")


def scale_bits(width):
    root = math.isqrt(width)
    if root * root != width:
        raise AssertionError("directed independent evaluator uses square head dimensions")
    return round_fp32(Fraction(1, root))


INITIAL_MAX = round_fp32(Fraction(-10**30))


def order(bits):
    magnitude = bits & 0x7FFFFFFF
    return -magnitude if bits & 0x80000000 else magnitude


def expected_evaluate(q, kv, kv_rows, indices, sink, shape, *,
                      denominator_bf16=False, value_fp32=False,
                      mask_as_row_zero=False, dedupe=False,
                      omit_rescale=False, sink_value=False,
                      value_row_offset=0, q_head_shift=0,
                      skip_zero_value_terms=False):
    """Independent staged evaluator, with explicit completed fault variants."""
    heads, width = shape.heads, shape.head_dim
    slots = len(indices)
    blocks = (slots + 63) // 64
    rows = tuple(tuple(kv[row * width:(row + 1) * width]) for row in range(kv_rows))
    effective = list(indices)
    if mask_as_row_zero:
        effective = [0 if index == -1 else index for index in effective]
    if dedupe:
        seen = set()
        effective = [(-1 if index in seen and index != -1 else index) for index in effective]
        seen.clear()
        for slot, index in enumerate(indices):
            if index != -1:
                if index in seen:
                    effective[slot] = -1
                else:
                    seen.add(index)

    scores = [MASK32] * (heads * slots)
    exps = [0] * (heads * slots)
    weights = [0] * (heads * slots)
    maxima = [INITIAL_MAX] * (heads * blocks)
    rescales = [ONE32] * (heads * blocks)
    block_sums = [0] * (heads * blocks)
    running_sums = [0] * (heads * blocks)
    numerator = [0] * (heads * width)
    normalized = [0] * (heads * width)
    sink_exps = [0] * heads
    normalizers = [0] * heads
    selected = any(index != -1 for index in effective)

    if selected:
        scale = scale_bits(width)
        current_max = [INITIAL_MAX] * heads
        current_sum = [0] * heads
        for block in range(blocks):
            begin, end = block * 64, min((block + 1) * 64, slots)
            for head in range(heads):
                qbase = ((head + q_head_shift) % heads) * width
                outbase, sbase = head * width, head * slots
                new_max = current_max[head]
                for slot in range(begin, end):
                    row_index = effective[slot]
                    if row_index == -1:
                        continue
                    dot = 0
                    for channel in range(width):
                        product = mul32(q[qbase + channel] << 16,
                                        rows[row_index][channel] << 16)
                        dot = add32(dot, product)
                    score = mul32(dot, scale)
                    scores[sbase + slot] = score
                    if order(score) > order(new_max):
                        new_max = score
                rho = independent_exp(add32(current_max[head], negate32(new_max)))
                if omit_rescale and block:
                    rho = ONE32
                total = 0
                denominator_total = 0
                for slot in range(begin, begin + 64):
                    exponent = 0
                    if slot < slots and effective[slot] != -1:
                        exponent = independent_exp(add32(scores[sbase + slot], negate32(new_max)))
                        exps[sbase + slot] = exponent
                        weights[sbase + slot] = fp32_to_bf16(exponent)
                    total = add32(total, exponent)
                    denominator_weight = ((weights[sbase + slot] << 16)
                                          if slot < slots and denominator_bf16 else exponent)
                    denominator_total = add32(denominator_total, denominator_weight)
                current_sum[head] = add32(mul32(current_sum[head], rho),
                                          denominator_total if denominator_bf16 else total)
                for channel in range(width):
                    out_index = outbase + channel
                    acc = mul32(numerator[out_index], rho)
                    for slot in range(begin, begin + 64):
                        weight, value = 0, 0
                        if slot < slots and effective[slot] != -1:
                            exp = exps[sbase + slot]
                            weight = exp if value_fp32 else weights[sbase + slot] << 16
                            row_index = (effective[slot] + value_row_offset) % kv_rows
                            value = rows[row_index][channel] << 16
                        if not skip_zero_value_terms or weight or value:
                            acc = add32(acc, mul32(weight, value))
                    numerator[out_index] = acc
                current_max[head] = new_max
                history = head * blocks + block
                maxima[history], rescales[history] = new_max, rho
                block_sums[history], running_sums[history] = total, current_sum[head]

        for head in range(heads):
            sink_exps[head] = independent_exp(add32(sink[head], negate32(current_max[head])))
            denominator = add32(current_sum[head], sink_exps[head])
            normalizers[head] = denominator
            for channel in range(width):
                index = head * width + channel
                value = numerator[index]
                if sink_value:
                    value = add32(value, sink_exps[head])
                normalized[index] = div32(value, denominator)

    output = tuple(fp32_to_bf16(value) for value in normalized)
    return {
        "output_bf16": output,
        "score_bits": tuple(scores),
        "exp_bits": tuple(exps),
        "weight_bf16": tuple(weights),
        "max_bits": tuple(maxima),
        "rescale_bits": tuple(rescales),
        "block_sum_bits": tuple(block_sums),
        "running_sum_bits": tuple(running_sums),
        "numerator_bits": tuple(numerator),
        "normalized_bits": tuple(normalized),
        "sink_exp_bits": tuple(sink_exps),
        "normalizer_bits": tuple(normalizers),
    }


def b16(value):
    return round_bf16_value(Fraction(value))


def f32(value):
    return round_fp32(Fraction(value))


def fixture(shape=SMALL, *, long=False, mutable=False):
    q = (b16(1), b16(Fraction(1, 2)), b16(-1), b16(Fraction(1, 4)),
         b16(-1), b16(2), b16(Fraction(1, 2)), b16(-Fraction(1, 2)))
    q = q[:shape.heads * shape.head_dim]
    rows = (
        (b16(1), b16(2), b16(Fraction(1, 2)), b16(-1)),
        (b16(-1), b16(Fraction(1, 2)), b16(2), b16(1)),
        (b16(2), b16(-Fraction(1, 2)), b16(-1), b16(Fraction(1, 4))),
    )
    kv = tuple(item for row in rows for item in row)
    sink = (f32(0), f32(-1))[:shape.heads]
    if long:
        indices = tuple(
            0 if slot in (0, 63, 65) else
            1 if slot in (1, 64) else
            2 if slot == 62 else -1
            for slot in range(66)
        )
    else:
        indices = (2, -1, 0, 2, 1)
    values = (q, kv, len(rows), indices, sink)
    if mutable:
        return tuple(list(value) if isinstance(value, tuple) else value for value in values)
    return values


def assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.SparseAttentionTrace)
    names = tuple(wanted)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)), names)
    test.assertTrue(getattr(type(actual), "__dataclass_params__").frozen)
    for name in names:
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)


def mutated_module(old, new, label):
    source = (ROOT / "ref" / "sparse_attention.py").read_text()
    if source.count(old) != 1:
        raise AssertionError(f"mutation anchor {label!r} count={source.count(old)}")
    module = types.ModuleType(f"p0041_mutant_{label}")
    module.__file__ = str(ROOT / "ref" / "sparse_attention.py")
    sys.modules[module.__name__] = module
    try:
        exec(compile(source.replace(old, new), module.__file__, "exec"), module.__dict__)
    finally:
        sys.modules.pop(module.__name__, None)
    return module


class NumericTests(unittest.TestCase):
    def test_independent_multiblock_boundary_mask_tail_repeat_order_and_complete_trace(self):
        q, kv, rows, indices, sink = fixture(long=True)
        wanted = expected_evaluate(q, kv, rows, indices, sink, SMALL)
        ordinary = impl._evaluate(q, kv, rows, indices, sink, shape=SMALL)
        traced = impl._evaluate(q, kv, rows, indices, sink, shape=SMALL, trace=True)
        self.assertEqual(ordinary, wanted["output_bf16"])
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output_bf16, ordinary)
        self.assertEqual(len(traced.max_bits), SMALL.heads * 2)
        self.assertEqual(traced.score_bits[2 * 66 - 1], wanted["score_bits"][-1])
        for head in range(SMALL.heads):
            base = head * 66
            self.assertEqual(traced.score_bits[base + 2], MASK32)
            self.assertEqual(traced.exp_bits[base + 2], 0)
            self.assertEqual(traced.weight_bf16[base + 2], 0)

    def test_fp32_denominator_bf16_value_weight_shared_kv_and_sink_only_denominator(self):
        shape = TINY
        q = (b16(1), 0, 0, 0)
        kv = (
            b16(Fraction(1, 4)), b16(2), b16(-1), b16(Fraction(1, 2)),
            b16(-Fraction(1, 2)), b16(-1), b16(3), b16(1),
        )
        indices, sink = (0, 1), (f32(0),)
        wanted = expected_evaluate(q, kv, 2, indices, sink, shape)
        trace = impl._evaluate(q, kv, 2, indices, sink, shape=shape, trace=True)
        assert_trace(self, trace, wanted)
        self.assertTrue(any((bits & 0xFFFF) != 0 for bits in trace.exp_bits))
        self.assertTrue(any((bits >> 16) != weight
                            for bits, weight in zip(trace.exp_bits, trace.weight_bf16)))
        self.assertNotEqual(
            expected_evaluate(q, kv, 2, indices, sink, shape,
                              denominator_bf16=True)["normalized_bits"],
            trace.normalized_bits,
        )
        self.assertNotEqual(
            expected_evaluate(q, kv, 2, indices, sink, shape,
                              value_fp32=True)["numerator_bits"],
            trace.numerator_bits,
        )
        self.assertNotEqual(
            expected_evaluate(q, kv, 2, indices, sink, shape,
                              sink_value=True)["output_bf16"],
            trace.output_bf16,
        )
        self.assertEqual(trace.normalizer_bits[0],
                         add32(trace.running_sum_bits[-1], trace.sink_exp_bits[0]))

    def test_empty_and_all_invalid_have_canonical_trace_without_kv_or_exp(self):
        q = (b16(1), b16(-1), 0, 0)
        sink = (f32(88),)
        for indices in ((), (-1,) * 65):
            with self.subTest(slots=len(indices)):
                wanted = expected_evaluate(q, (), 0, indices, sink, TINY)
                with patch.object(impl.math, "exp_bits",
                                  side_effect=AssertionError("empty path called exp")):
                    trace = impl._evaluate(q, (), 0, indices, sink,
                                           shape=TINY, trace=True, max_precision=0)
                assert_trace(self, trace, wanted)
                self.assertEqual(trace.output_bf16, (0,) * TINY.head_dim)
                self.assertTrue(all(bits == MASK32 for bits in trace.score_bits))
                self.assertTrue(all(bits == INITIAL_MAX for bits in trace.max_bits))
                self.assertTrue(all(bits == ONE32 for bits in trace.rescale_bits))
                for name in ("exp_bits", "weight_bf16", "block_sum_bits",
                             "running_sum_bits", "numerator_bits", "normalized_bits",
                             "sink_exp_bits", "normalizer_bits"):
                    self.assertTrue(all(bits == 0 for bits in getattr(trace, name)), name)

    def test_full_model_public_entries_consume_all_heads_channels_with_few_candidates(self):
        self.assertEqual(impl._MODEL, impl._Shape(64, 512, 1_048_576 + 128, 128 + 512))
        heads, width = impl._MODEL.heads, impl._MODEL.head_dim
        scale = 0x3D3504F3
        lower_midpoint = (fp32_value(scale - 1) + fp32_value(scale)) / 2
        upper_midpoint = (fp32_value(scale) + fp32_value(scale + 1)) / 2
        self.assertLess(lower_midpoint * lower_midpoint, Fraction(1, width))
        self.assertGreater(upper_midpoint * upper_midpoint, Fraction(1, width))
        q = [0] * (heads * width)
        for head in range(heads):
            q[head * width] = b16(1 + head % 4)
        q = tuple(q)
        row0 = tuple(b16(1 if channel == 0 else (-1 if channel % 3 else 1))
                     for channel in range(width))
        row1 = tuple(b16(1 if channel == 0 else (2 if channel % 5 else Fraction(1, 2)))
                     for channel in range(width))
        kv = row0 + row1
        indices = (1, 0)
        scores = tuple(mul32(q[head * width] << 16, scale) for head in range(heads))
        sink = tuple(score if head % 2 == 0 else f32(-128)
                     for head, score in enumerate(scores))
        output, score_bits, exp_bits, weight_bits = [], [], [], []
        max_bits, rescale_bits, block_sums, running_sums = [], [], [], []
        numerator_bits, normalized_bits, sink_exp_bits, normalizer_bits = [], [], [], []
        for head, score in enumerate(scores):
            denominator = f32(3 if head % 2 == 0 else 2)
            expected_row = []
            for left, right in zip(row1, row0):
                numerator = add32(left << 16, right << 16)
                normalized = div32(numerator, denominator)
                numerator_bits.append(numerator)
                normalized_bits.append(normalized)
                expected_row.append(fp32_to_bf16(normalized))
            output.extend(expected_row)
            score_bits.extend((score, score))
            exp_bits.extend((ONE32, ONE32))
            weight_bits.extend((b16(1), b16(1)))
            max_bits.append(score)
            rescale_bits.append(0)
            block_sums.append(f32(2))
            running_sums.append(f32(2))
            sink_exp_bits.append(ONE32 if head % 2 == 0 else 0)
            normalizer_bits.append(denominator)
        wanted = {
            "output_bf16": tuple(output), "score_bits": tuple(score_bits),
            "exp_bits": tuple(exp_bits), "weight_bf16": tuple(weight_bits),
            "max_bits": tuple(max_bits), "rescale_bits": tuple(rescale_bits),
            "block_sum_bits": tuple(block_sums), "running_sum_bits": tuple(running_sums),
            "numerator_bits": tuple(numerator_bits), "normalized_bits": tuple(normalized_bits),
            "sink_exp_bits": tuple(sink_exp_bits), "normalizer_bits": tuple(normalizer_bits),
        }
        self.assertEqual(impl.sparse_attention(q, kv, 2, indices, sink), wanted["output_bf16"])
        assert_trace(self, impl.trace_sparse_attention(q, kv, 2, indices, sink), wanted)


class SensitivityTests(unittest.TestCase):
    def test_matching_baselines_detect_completed_index_mask_rescale_sink_weight_v_and_head_faults(self):
        q, kv, rows, _indices, sink = fixture(long=True)
        q = (b16(1), 0, 0, 0, b16(-1), 0, 0, 0)
        indices = tuple(
            1 if slot in (0, 1) else
            2 if slot == 64 else -1
            for slot in range(66)
        )

        def prove(label, args, shape, **fault):
            baseline = expected_evaluate(*args, shape)
            actual = impl._evaluate(*args, shape=shape, trace=True)
            assert_trace(self, actual, baseline)
            wrong = expected_evaluate(*args, shape, **fault)
            differing = [name for name in baseline if wrong[name] != baseline[name]]
            self.assertTrue(differing, f"{label} completed without an observable fault")
            self.assertTrue(any(getattr(actual, name) != wrong[name] for name in differing),
                            f"{label} was not detected")

        common = (q, kv, rows, indices, sink)
        cases = (
            ("mask-read-row-zero", common, SMALL, {"mask_as_row_zero": True}),
            ("deduplicate-repeated-index", common, SMALL, {"dedupe": True}),
            ("omit-cross-block-rescale", common, SMALL, {"omit_rescale": True}),
            ("sink-contributes-value", common, SMALL, {"sink_value": True}),
            ("separate-v-row", common, SMALL, {"value_row_offset": 1}),
            ("cross-head-q", common, SMALL, {"q_head_shift": 1}),
        )
        for label, args, shape, fault in cases:
            with self.subTest(fault=label):
                prove(label, args, shape, **fault)

        weight_q = (b16(1), 0, 0, 0)
        weight_kv = (
            b16(Fraction(1, 4)), b16(2), b16(-1), b16(Fraction(1, 2)),
            b16(-Fraction(1, 2)), b16(-1), b16(3), b16(1),
        )
        weight_args = (weight_q, weight_kv, 2, (0, 1), (f32(0),))
        for label, fault in (
            ("bf16-denominator", {"denominator_bf16": True}),
            ("fp32-value-weight", {"value_fp32": True}),
        ):
            with self.subTest(fault=label):
                prove(label, weight_args, TINY, **fault)

        baseline = expected_evaluate(*common, SMALL)
        for label, changed in (
            ("wrong-index", tuple(0 if slot == 0 else index
                                  for slot, index in enumerate(indices))),
            ("wrong-order", tuple(reversed(indices))),
        ):
            with self.subTest(fault=label):
                args = (q, kv, rows, changed, sink)
                wrong = expected_evaluate(*args, SMALL)
                self.assertNotEqual(wrong["score_bits"], baseline["score_bits"])
                actual = impl._evaluate(*args, shape=SMALL, trace=True)
                assert_trace(self, actual, wrong)


    def test_actual_source_mutants_are_detected_after_successful_baseline_and_wrong_evaluation(self):
        source_mutations = (
            (
                "wrong-index-row",
                "row = selected[index]\n                    dot = 0",
                "row = selected[2 if index == 1 else 1]\n                    dot = 0",
            ),
            (
                "omit-rescale",
                "acc = arithmetic.multiply_bits(numerator[output_index], rho)",
                "acc = numerator[output_index]",
            ),
            (
                "fp32-value-weight",
                "weight = weights[slot_offset + slot] << 16",
                "weight = exponentials[slot_offset + slot]",
            ),
            (
                "sink-enters-numerator",
                "normalized[index] = arithmetic.divide_bits(numerator[index], denominator)",
                "normalized[index] = arithmetic.divide_bits(\n                    arithmetic.add_bits(numerator[index], sink_exp[head]), denominator\n                )",
            ),
        )
        q, kv, rows, _indices, sink = fixture(long=True)
        q = (b16(1), 0, 0, 0, b16(-1), 0, 0, 0)
        multiblock_indices = tuple(
            1 if slot in (0, 1) else 2 if slot == 64 else -1
            for slot in range(66)
        )
        weight_q = (b16(1), 0, 0, 0)
        weight_kv = (
            b16(Fraction(1, 4)), b16(2), b16(-1), b16(Fraction(1, 2)),
            b16(-Fraction(1, 2)), b16(-1), b16(3), b16(1),
        )
        fixtures = {
            "wrong-index-row": ((q, kv, rows, multiblock_indices, sink), SMALL),
            "omit-rescale": ((q, kv, rows, multiblock_indices, sink), SMALL),
            "fp32-value-weight": ((weight_q, weight_kv, 2, (0, 1), (f32(0),)), TINY),
            "sink-enters-numerator": ((weight_q, weight_kv, 2, (0, 1), (f32(0),)), TINY),
        }
        for label, old, new in source_mutations:
            args, shape = fixtures[label]
            wanted = expected_evaluate(*args, shape)
            baseline = impl._evaluate(*args, shape=shape, trace=True)
            assert_trace(self, baseline, wanted)
            mutant = mutated_module(old, new, label)
            wrong = mutant._evaluate(*args, shape=mutant._Shape(
                shape.heads, shape.head_dim, shape.kv_row_limit, shape.slot_limit),
                trace=True)
            self.assertIsInstance(wrong, mutant.SparseAttentionTrace)
            differing = [name for name in wanted if tuple(getattr(wrong, name)) != wanted[name]]
            self.assertTrue(differing, f"source mutant {label} survived")
            self.assertTrue(any(tuple(getattr(baseline, name)) != tuple(getattr(wrong, name))
                                for name in differing), label)


class NumericCallBeforePrecheck(AssertionError):
    pass


class PayloadReadError(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raise PayloadReadError("payload read")

    def __iter__(self):
        raise PayloadReadError("payload iterated")


class SparseKV(Sequence):
    def __init__(self, rows, width, allowed):
        self.rows = rows
        self.width = width
        self.allowed = set(allowed)
        self.reads = []

    def __len__(self):
        return len(self.rows) * self.width

    def __getitem__(self, index):
        if isinstance(index, slice):
            raise PayloadReadError("KV slice/copy forbidden")
        row, channel = divmod(index, self.width)
        if row not in self.allowed:
            raise PayloadReadError(f"unselected row {row} read")
        self.reads.append((row, channel))
        return self.rows[row][channel]


class ContractTests(unittest.TestCase):
    @staticmethod
    def numeric_guards():
        guards = []
        for module, names in (
            (impl.arithmetic, ("add_bits", "multiply_bits", "divide_bits")),
            (impl.math, ("scale_bits", "exp_bits")),
        ):
            for name in names:
                if hasattr(module, name):
                    guards.append(patch.object(
                        module, name, side_effect=NumericCallBeforePrecheck(name)))
        return guards

    def assert_precheck(self, args, error, **kwargs):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for trace in (False, True):
                with self.subTest(trace=trace):
                    with self.assertRaises(error):
                        impl._evaluate(*args, trace=trace, **kwargs)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_metadata_types_shapes_capacities_encodings_and_indices_precheck(self):
        q, kv, rows, indices, sink = fixture()
        multidimensional = memoryview(bytearray(4)).cast("B", shape=(2, 2))
        cases = (
            ((q, kv, True, indices, sink), TypeError),
            ((q, kv, -1, indices, sink), ValueError),
            ((q, kv, SMALL.kv_row_limit + 1, indices, sink), ValueError),
            ((object(), kv, rows, indices, sink), TypeError),
            ((q, object(), rows, indices, sink), TypeError),
            ((q, kv, rows, object(), sink), TypeError),
            ((q, kv, rows, indices, object()), TypeError),
            ((multidimensional, kv, rows, indices, sink), TypeError),
            ((q[:-1], kv, rows, indices, sink), ValueError),
            ((q, kv[:-1], rows, indices, sink), ValueError),
            ((q, kv, rows, indices, sink[:-1]), ValueError),
            ((q, kv, rows, (-1,) * (SMALL.slot_limit + 1), sink), ValueError),
            ((q, kv, rows, (True,), sink), TypeError),
            ((q, kv, rows, (-2,), sink), ValueError),
            ((q, kv, rows, (rows,), sink), ValueError),
            ((q[:-1] + (True,), kv, rows, indices, sink), TypeError),
            ((q[:-1] + (1 << 16,), kv, rows, indices, sink), ValueError),
            ((q[:-1] + (INF16,), kv, rows, indices, sink), ValueError),
            ((q, kv, rows, indices, sink[:-1] + (NAN32,)), ValueError),
        )
        for args, error in cases:
            with self.subTest(error=error.__name__, slots=len(args[3]) if isinstance(args[3], Sequence) else None):
                self.assert_precheck(args, error, shape=SMALL)

        bad_selected = list(kv)
        bad_selected[2 * SMALL.head_dim + 1] = NAN16
        self.assert_precheck((q, tuple(bad_selected), rows, indices, sink),
                             ValueError, shape=SMALL)
        shape_cases = (
            ((2, 4, 8, 130), TypeError),
            (impl._Shape(True, 4, 8, 130), TypeError),
            (impl._Shape(0, 4, 8, 130), ValueError),
            (impl._Shape(1, 0, 8, 130), ValueError),
            (impl._Shape(1, 4, -1, 130), ValueError),
            (impl._Shape(1, 4, 8, -1), ValueError),
        )
        tiny_args = fixture(TINY)
        for shape, error in shape_cases:
            with self.subTest(shape=shape):
                self.assert_precheck(tiny_args, error, shape=shape)

    def test_all_metadata_and_indices_precede_payload_numeric_work(self):
        q, kv, rows, indices, sink = fixture()
        cases = (
            ((ExplodingPayload(len(q)), kv[:-1], rows, indices, sink), ValueError),
            ((q[:-1], ExplodingPayload(len(kv)), rows, indices, sink), ValueError),
        )
        for args, error in cases:
            with self.subTest(args=type(args[0]).__name__):
                self.assert_precheck(args, error, shape=SMALL)

    def test_unselected_kv_is_never_read_and_duplicate_selected_row_snapshots_once(self):
        q, kv, rows, _indices, sink = fixture()
        split = tuple(tuple(kv[row * SMALL.head_dim:(row + 1) * SMALL.head_dim])
                      for row in range(rows))
        spy = SparseKV(split, SMALL.head_dim, {2})
        indices = (2, -1, 2, 2)
        wanted = expected_evaluate(q, kv, rows, indices, sink, SMALL)
        trace = impl._evaluate(q, spy, rows, indices, sink, shape=SMALL, trace=True)
        assert_trace(self, trace, wanted)
        self.assertEqual(spy.reads, [(2, channel) for channel in range(SMALL.head_dim)])

        bad_unselected = list(kv)
        bad_unselected[SMALL.head_dim] = NAN16
        self.assertEqual(
            impl._evaluate(q, tuple(bad_unselected), rows, indices, sink, shape=SMALL),
            wanted["output_bf16"],
        )

    def test_source_rows_beyond_slot_capacity_remain_sparse_and_max_slots_all_invalid(self):
        large = impl._Shape(1, 4, 641, 640)
        rows = tuple(
            tuple(b16((row + channel) % 4 - 1) for channel in range(large.head_dim))
            for row in range(641)
        )
        spy = SparseKV(rows, large.head_dim, {640})
        q = (b16(1), 0, 0, 0)
        sink = (f32(0),)
        wanted = expected_evaluate(q, tuple(item for row in rows for item in row),
                                   641, (640,), sink, large)
        trace = impl._evaluate(q, spy, 641, (640,), sink, shape=large, trace=True)
        assert_trace(self, trace, wanted)
        self.assertEqual(spy.reads, [(640, channel) for channel in range(large.head_dim)])

        bomb = SparseKV(rows, large.head_dim, set())
        empty = impl._evaluate(q, bomb, 641, (-1,) * large.slot_limit, sink,
                               shape=large, trace=True, max_precision=0)
        self.assertEqual(empty.output_bf16, (0,) * large.head_dim)
        self.assertEqual(bomb.reads, [])
        self.assertEqual(len(empty.score_bits), large.slot_limit)
        self.assertEqual(len(empty.max_bits), (large.slot_limit + 63) // 64)

    def test_complete_immutable_snapshots_and_frozen_trace(self):
        q, kv, rows, indices, sink = fixture(mutable=True)
        originals = tuple(tuple(value) if isinstance(value, list) else value
                          for value in (q, kv, rows, indices, sink))
        wanted = expected_evaluate(*originals, SMALL)
        real_multiply = impl.arithmetic.multiply_bits
        fired = [False]

        def mutate_after_snapshot(*args, **kwargs):
            if not fired[0]:
                fired[0] = True
                q[:] = [0] * len(q)
                kv[:] = [0] * len(kv)
                indices[:] = [-1] * len(indices)
                sink[:] = [0] * len(sink)
            return real_multiply(*args, **kwargs)

        with patch.object(impl.arithmetic, "multiply_bits", side_effect=mutate_after_snapshot):
            trace = impl._evaluate(q, kv, rows, indices, sink, shape=SMALL, trace=True)
        self.assertTrue(fired[0])
        assert_trace(self, trace, wanted)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output_bf16 = ()

    def test_public_wrappers_select_model_shape_and_trace_flag(self):
        args = tuple(object() for _ in range(5))
        result = object()
        with patch.object(impl, "_evaluate", return_value=result) as core:
            self.assertIs(impl.sparse_attention(*args), result)
            core.assert_called_once_with(*args, shape=impl._MODEL)
            core.reset_mock()
            self.assertIs(impl.trace_sparse_attention(*args), result)
            core.assert_called_once_with(*args, shape=impl._MODEL, trace=True)

    def test_nonfinite_intermediates_fail_without_partial_trace(self):
        huge = b16(fp32_value(0x7F7F0000))
        q = (huge, huge, 0, 0)
        kv = (huge, huge, 0, 0)
        for trace in (False, True):
            with self.subTest(trace=trace):
                with patch.object(impl, "SparseAttentionTrace",
                                  side_effect=AssertionError("partial trace published")):
                    with self.assertRaises(ValueError):
                        impl._evaluate(q, kv, 1, (0,), (f32(0),),
                                       shape=TINY, trace=trace)

        q = (0,) * 4
        kv = (b16(1),) * 4
        with self.assertRaises(ValueError):
            impl._evaluate(q, kv, 1, (0,), (f32(89),), shape=TINY, trace=True)

    def test_extreme_low_valid_score_and_sink_can_leave_zero_normalizer(self):
        q = (0x7F7F, 0, 0, 0)
        kv = (b16(-Fraction(1, 2)), 0, 0, 0)
        sink = (0xFF7FFFFF,)
        with patch.object(impl, "SparseAttentionTrace",
                          side_effect=AssertionError("partial trace published")):
            with self.assertRaises(ValueError):
                impl._evaluate(q, kv, 1, (0,), sink, shape=TINY, trace=True)

    def test_signed_zero_inputs_and_all_tail_padding_zero_additions_are_retained(self):
        q = (0,) * 4
        kv = (0x8000, 0, 0, 0)
        add_calls = []
        real_add = impl.arithmetic.add_bits

        def record_add(left, right):
            add_calls.append((left, right))
            return real_add(left, right)

        with patch.object(impl.arithmetic, "add_bits", side_effect=record_add):
            trace = impl._evaluate(q, kv, 1, (0,), (f32(0),),
                                   shape=TINY, trace=True)
        wanted = expected_evaluate(q, kv, 1, (0,), (f32(0),), TINY)
        assert_trace(self, trace, wanted)
        self.assertEqual(trace.score_bits, (0,))
        self.assertEqual(trace.numerator_bits, (0,) * 4)
        self.assertGreaterEqual(sum(left == 0 and right == 0 for left, right in add_calls),
                                63 * TINY.head_dim + 6)

    def test_precision_validation_and_certification_exhaustion(self):
        q = (b16(1), 0, 0, 0)
        kv = (b16(1), 0, 0, 0, b16(2), 0, 0, 0)
        sink = (f32(0),)
        for invalid, error in ((True, TypeError), (-1, ValueError), (1, ValueError),
                               (193, ValueError), (12289, ValueError)):
            with self.subTest(max_precision=invalid):
                with self.assertRaises(error):
                    impl._evaluate(q, kv, 2, (0, 1), sink, shape=TINY,
                                   max_precision=invalid)
        for trace in (False, True):
            with self.subTest(trace=trace):
                with patch.object(impl, "SparseAttentionTrace",
                                  side_effect=AssertionError("partial trace published")):
                    with self.assertRaises(ArithmeticError):
                        impl._evaluate(q, kv, 2, (0, 1), sink, shape=TINY,
                                       trace=trace, max_precision=0)
        self.assertEqual(
            impl._evaluate((0,) * 4, (0,) * 4, 1, (0,), (0,),
                           shape=TINY, max_precision=0),
            (0,) * 4,
        )


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    @staticmethod
    def decimal_state(context):
        return (context.prec, context.Emin, context.Emax, context.rounding,
                context.capitals, context.clamp, dict(context.traps), dict(context.flags))

    def test_eight_mxcsr_modes_sticky_and_decimal_context_on_success_and_failures(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        q = (b16(1), 0, 0, 0)
        kv = (b16(1), 0, 0, 0, b16(2), 0, 0, 0)
        indices, sink = (0, 1), (f32(0),)
        wanted = expected_evaluate(q, kv, 2, indices, sink, TINY)
        huge = b16(fp32_value(0x7F7F0000))
        paths = (
            ("ordinary", lambda: impl._evaluate(q, kv, 2, indices, sink, shape=TINY), "ok"),
            ("trace", lambda: impl._evaluate(q, kv, 2, indices, sink,
                                               shape=TINY, trace=True), "trace"),
            ("reject", lambda: impl._evaluate(q, kv, 2, (2,), sink, shape=TINY), "value"),
            ("numeric", lambda: impl._evaluate((huge, huge, 0, 0),
                                                 (huge, huge, 0, 0), 1, (0,), sink,
                                                 shape=TINY), "value"),
            ("exhaust", lambda: impl._evaluate(q, kv, 2, indices, sink,
                                                 shape=TINY, max_precision=0), "arithmetic"),
        )
        modes = (0, 0x2000, 0x4000, 0x6000, 0x8000, 0x0040, 0x8040, 0xA040)
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 3, -3, 3
                context.rounding = decimal.ROUND_FLOOR
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                for mode in modes:
                    for sticky in (0, 0x3F):
                        for label, call, kind in paths:
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | mode | sticky
                            setting.control = ((setting.control & ~0xC00)
                                               | ((mode >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((mode, sticky, label, "set"))
                                continue
                            before = self.Fenv()
                            library.fegetenv(ctypes.byref(before))
                            decimal_before = self.decimal_state(context)
                            try:
                                result = call()
                                outcome = "ok"
                            except ValueError:
                                result, outcome = None, "value"
                            except ArithmeticError:
                                result, outcome = None, "arithmetic"
                            except Exception as error:
                                result, outcome = None, type(error).__name__
                            after = self.Fenv()
                            library.fegetenv(ctypes.byref(after))
                            detail = (mode, sticky, label)
                            if after.mxcsr != before.mxcsr:
                                failures.append((*detail, "MXCSR changed"))
                            if self.decimal_state(context) != decimal_before:
                                failures.append((*detail, "Decimal changed"))
                            if kind == "ok" and (outcome != "ok" or result != wanted["output_bf16"]):
                                failures.append((*detail, f"ordinary {outcome}"))
                            elif kind == "trace":
                                if outcome != "ok":
                                    failures.append((*detail, f"trace {outcome}"))
                                else:
                                    try:
                                        assert_trace(self, result, wanted)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                            elif kind in ("value", "arithmetic") and outcome != kind:
                                failures.append((*detail, f"wanted {kind}, got {outcome}"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_is_nonzero_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(["--suite", "numeric", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)


SUITES = {
    "all": (NumericTests, SensitivityTests, ContractTests, EnvironmentTests, HarnessTests),
    "numeric": (NumericTests, SensitivityTests),
    "contract": (ContractTests, HarnessTests),
    "environment": (EnvironmentTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0041 sparse-attention Python acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0041 skip control")
                raise RuntimeError("P0041 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(
            loader.loadTestsFromTestCase(case) for case in SUITES[arguments.suite])
        if arguments.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(text in test.id() for text in arguments.case)
            )
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
