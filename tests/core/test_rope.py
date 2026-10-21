#!/usr/bin/env python3
"""P0040 directed RoPE slow-reference acceptance.

Only this file is collected by its CLI.  Numeric truth comes from the independent
``tests/core/rope_expected.py`` rational/interval implementation; no expectation
uses the implementation's frequency, trigonometric, or rotation helpers.

Entry points:
    python3 tests/core/test_rope.py
    python3 tests/core/test_rope.py --suite numeric
    python3 tests/core/test_rope.py --suite wiring
    python3 tests/core/test_rope.py --suite contract
    python3 tests/core/test_rope.py --suite environment
    python3 tests/core/test_rope.py --case <repeatable-substring>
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
import unittest
from collections.abc import Sequence
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import rope_expected as expected  # noqa: E402
import test_formats as fmt  # noqa: E402
from ref import _rope_math as rope_math  # noqa: E402
from ref import rope as impl  # noqa: E402

MARKER = "P0040_ROPE_CASES"
MODEL_SHAPE = (64, 512, 64)
SMALL_SHAPE = (2, 128, 64)
TINY_SHAPE = (1, 64, 64)
ENV_SHAPE = TINY_SHAPE
CONTEXT = 1_048_576
TRAINING_LENGTH = 65_536
INF16 = 0x7F80
NAN16 = 0x7FC1

BF16_ANCHORS = (
    0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81, 0x8000, 0x0001,
    0x8001, 0x4123, 0xC0A0, 0x3F00, 0xBF80, 0x0080, 0x8080, 0x7E80,
)


def sequence(length, offset=0):
    return tuple(
        BF16_ANCHORS[(index * 5 + index // 17 + offset) % len(BF16_ANCHORS)]
        for index in range(length)
    )


def fixture(shape=SMALL_SHAPE, *, mutable=False):
    heads, head_dim, _rope_dim = shape
    q = sequence(heads * head_dim, 1)
    kv = sequence(head_dim, 7)
    if mutable:
        return list(q), list(kv)
    return q, kv


def expected_factors(position, profile):
    values = expected.factors(position, profile)
    names = ("frequency_bits", "phase_bits", "cos_bits", "sin_bits")
    if isinstance(values, dict):
        return {name: tuple(values[name]) for name in names}
    return {name: tuple(value) for name, value in zip(names, values, strict=True)}


def expected_qkv(position, profile, q, kv, shape=SMALL_SHAPE):
    heads, head_dim, rope_dim = shape
    factors = expected_factors(position, profile)
    q_output, q_rotated = expected.rotate(
        tuple(q), factors["cos_bits"], factors["sin_bits"],
        heads=heads, head_dim=head_dim, rope_dim=rope_dim,
    )
    kv_output, kv_rotated = expected.rotate(
        tuple(kv), factors["cos_bits"], factors["sin_bits"],
        heads=1, head_dim=head_dim, rope_dim=rope_dim,
    )
    return (q_output, kv_output), factors, q_rotated + kv_rotated


def expected_inverse(position, profile, values, shape=SMALL_SHAPE):
    heads, head_dim, rope_dim = shape
    factors = expected_factors(position, profile)
    output, rotated = expected.rotate(
        tuple(values), factors["cos_bits"], factors["sin_bits"],
        heads=heads, head_dim=head_dim, rope_dim=rope_dim, inverse=True,
    )
    return output, factors, rotated


def assert_trace(test, actual, output, factors, rotated):
    test.assertIsInstance(actual, impl.RopeTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        ("output", "frequency_bits", "phase_bits", "cos_bits", "sin_bits",
         "rotated_bits"),
    )
    test.assertTrue(getattr(type(actual), "__dataclass_params__").frozen)
    wanted = {
        "output": output,
        "frequency_bits": factors["frequency_bits"],
        "phase_bits": factors["phase_bits"],
        "cos_bits": factors["cos_bits"],
        "sin_bits": factors["sin_bits"],
        "rotated_bits": rotated,
    }
    for name, value in wanted.items():
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), value, name)


def finite32(bits):
    return (bits & 0x7FFFFFFF) < 0x7F800000


def decimal_state(context):
    return (context.prec, context.Emin, context.Emax, context.rounding,
            context.capitals, context.clamp, dict(context.traps), dict(context.flags))


def fp32_value(bits):
    return fmt.expected_binary(bits, 23)


def bf16_value(bits):
    return fmt.expected_binary(bits, 7)


def rounded32(value, negative_zero=False):
    return fmt.nearest_fp32_bits(value, negative_zero=negative_zero)


def direct_reciprocal_pow_bits(theta, power):
    """Wrong variant: round theta**(-power/32) directly instead of 1/R32(pow)."""
    if power == 0:
        return 0x3F800000
    target = Fraction(1, theta ** power)
    low, high = 0, 0x3F800000
    while low <= high:
        middle = (low + high) // 2
        value = expected.fp32_value(middle)
        if value ** 32 <= target:
            low = middle + 1
        else:
            high = middle - 1
    lower = high
    upper = lower + 1
    midpoint = (expected.fp32_value(lower) + expected.fp32_value(upper)) / 2
    midpoint_power = midpoint ** 32
    if target < midpoint_power:
        return lower
    if target > midpoint_power:
        return upper
    return lower if lower % 2 == 0 else upper


def inverse_after_omitted_forward_bf16(source, forward_rotated, factors, shape):
    """Wrong composition: inverse consumes forward FP32 tails before BF16 writeback."""
    heads, head_dim, rope_dim = shape
    output = list(source)
    cursor = 0
    for head in range(heads):
        start = head * head_dim + head_dim - rope_dim
        for pair in range(rope_dim // 2):
            real, imaginary = expected.pair_fp32(
                forward_rotated[cursor], forward_rotated[cursor + 1],
                factors["cos_bits"][pair], factors["sin_bits"][pair], inverse=True,
            )
            output[start + pair * 2] = expected.fp32_to_bf16(real)
            output[start + pair * 2 + 1] = expected.fp32_to_bf16(imaginary)
            cursor += 2
    return tuple(output)


def faulty_arithmetic_rotate(values, cos_bits, sin_bits, *, heads, head_dim,
                             rope_dim=64, inverse=False, mode="truncate",
                             return_rotated=False):
    """Independent deliberately wrong writeback/FMA variants for sensitivity."""
    source = tuple(values)
    output = list(source)
    rotated = []
    start = head_dim - rope_dim
    for head in range(heads):
        row = head * head_dim
        for pair in range(rope_dim // 2):
            index = row + start + pair * 2
            a = bf16_value(source[index])
            b = bf16_value(source[index + 1])
            c = fp32_value(cos_bits[pair])
            s = fp32_value(sin_bits[pair])
            if inverse:
                s = -s
            if mode == "fma":
                rounded_bs = fp32_value(rounded32(b * s))
                rounded_bc = fp32_value(rounded32(b * c))
                re_bits = rounded32(a * c - rounded_bs)
                im_bits = rounded32(a * s + rounded_bc)
            else:
                ac = fp32_value(rounded32(a * c))
                bs = fp32_value(rounded32(b * s))
                ass = fp32_value(rounded32(a * s))
                bc = fp32_value(rounded32(b * c))
                re_bits = rounded32(ac - bs)
                im_bits = rounded32(ass + bc)
            rotated.extend((re_bits, im_bits))
            if mode == "truncate":
                output[index] = re_bits >> 16
                output[index + 1] = im_bits >> 16
            else:
                output[index] = fmt.nearest_bf16_bits(re_bits)
                output[index + 1] = fmt.nearest_bf16_bits(im_bits)
    result = tuple(output)
    return (result, tuple(rotated)) if return_rotated else result


def wrong_pairing(values, factors, shape=SMALL_SHAPE):
    heads, head_dim, rope_dim = shape
    source = tuple(values)
    output = list(source)
    start = head_dim - rope_dim
    for head in range(heads):
        row = head * head_dim
        tail = source[row + start:row + head_dim]
        shifted = tail[1:] + tail[:1]
        rotated, _ = expected.rotate(
            shifted, factors["cos_bits"], factors["sin_bits"],
            heads=1, head_dim=rope_dim, rope_dim=rope_dim,
        )
        restored = rotated[-1:] + rotated[:-1]
        output[row + start:row + head_dim] = restored
    return tuple(output)


def wrong_tail(values, factors, shape=SMALL_SHAPE):
    heads, head_dim, rope_dim = shape
    source = tuple(values)
    output = list(source)
    for head in range(heads):
        row = head * head_dim
        prefix = source[row:row + rope_dim]
        rotated, _ = expected.rotate(
            prefix, factors["cos_bits"], factors["sin_bits"],
            heads=1, head_dim=rope_dim, rope_dim=rope_dim,
        )
        output[row:row + rope_dim] = rotated
    return tuple(output)


def wrong_heads(values, factors, shape=SMALL_SHAPE):
    heads, head_dim, rope_dim = shape
    rows = [tuple(values[index * head_dim:(index + 1) * head_dim])
            for index in range(heads)]
    displaced = tuple(item for row in rows[1:] + rows[:1] for item in row)
    output, _ = expected.rotate(
        displaced, factors["cos_bits"], factors["sin_bits"],
        heads=heads, head_dim=head_dim, rope_dim=rope_dim,
    )
    return output


class NumericTests(unittest.TestCase):
    def test_all_independent_frequencies_match_both_profiles_and_differ(self):
        tables = {}
        for profile in ("base", "yarn"):
            with self.subTest(profile=profile):
                wanted = tuple(expected.frequencies(profile))
                actual = tuple(rope_math.frequency_bits(profile))
                self.assertEqual(len(wanted), 32)
                self.assertEqual(actual, wanted)
                self.assertTrue(all(finite32(bits) and bits > 0 for bits in actual))
                tables[profile] = actual
        self.assertNotEqual(tables["base"], tables["yarn"])
        self.assertTrue(any(left != right
                            for left, right in zip(tables["base"], tables["yarn"])))
        official_binary64 = (
            max(math.floor(64 * math.log(65_536 / (32 * 2 * math.pi))
                           / (2 * math.log(160_000))), 0),
            min(math.ceil(64 * math.log(65_536 / (1 * 2 * math.pi))
                          / (2 * math.log(160_000))), 63),
        )
        self.assertEqual(expected.yarn_boundaries(), (15, 25))
        self.assertEqual(rope_math._yarn_boundaries(), (15, 25))
        self.assertEqual(official_binary64, (15, 25))

    def test_frequency_reciprocal_order_phase_rounding_and_quadrant_boundaries(self):
        for profile, theta in (("base", 10_000), ("yarn", 160_000)):
            frequencies = expected.frequencies(profile)
            if profile == "base":
                direct = tuple(direct_reciprocal_pow_bits(theta, index)
                               for index in range(32))
                differing = [index for index in range(32)
                             if direct[index] != frequencies[index]]
                self.assertTrue(differing, "direct reciprocal-power fault was not exposed")
                self.assertEqual(tuple(rope_math.frequency_bits(profile)), frequencies)

        position = CONTEXT - 1
        factors = expected_factors(position, "yarn")
        exact_phase_faults = []
        position_exact = Fraction(position)
        for index, frequency in enumerate(factors["frequency_bits"]):
            exact_product = position_exact * expected.fp32_value(frequency)
            rounded_value = expected.fp32_value(factors["phase_bits"][index])
            if exact_product != rounded_value:
                exact_phase_faults.append(index)
        self.assertTrue(exact_phase_faults,
                        "sincos must consume the rounded phase, not the exact product")

        pi_low, pi_high = expected._pi_interval(384)
        pi_mid = (pi_low + pi_high) / 2
        near_reduction, near_extremum = [], []
        for sample_position in (TRAINING_LENGTH - 1, TRAINING_LENGTH, 262_144,
                                777_777, CONTEXT - 1):
            sample = expected_factors(sample_position, "yarn")
            for index, phase in enumerate(sample["phase_bits"]):
                value = expected.fp32_value(phase)
                odd = 2 * round(float(2 * value / pi_mid - Fraction(1, 2))) + 1
                reduction_distance = abs(value - Fraction(odd) * pi_mid / 4)
                quadrant = round(float(2 * value / pi_mid))
                extremum_distance = abs(value - Fraction(quadrant) * pi_mid / 2)
                near_reduction.append((reduction_distance, sample_position, index, phase))
                near_extremum.append((extremum_distance, sample_position, index, phase))
        for label, sample in (("reduction", min(near_reduction)),
                              ("extremum", min(near_extremum))):
            _distance, sample_position, index, phase = sample
            wanted_cos, wanted_sin = expected.sincos_bits(phase)
            self.assertEqual(
                rope_math.sincos_bits(phase), (wanted_cos, wanted_sin),
                (label, sample_position, index, hex(phase)),
            )

    def test_math_intervals_are_dyadic_and_enclose_independent_truth(self):
        for precision in (192, 384):
            pi_interval = rope_math._pi_interval(precision)
            independent_pi = expected._pi_interval(precision + 192)
            self.assertLessEqual(pi_interval[0], independent_pi[0])
            self.assertGreaterEqual(pi_interval[1], independent_pi[1])
            for endpoint in pi_interval:
                self.assertEqual((1 << precision) % endpoint.denominator, 0)

        candidates = []
        for position in (TRAINING_LENGTH, 777_777, CONTEXT - 1):
            factors = expected_factors(position, "yarn")
            candidates.extend(factors["phase_bits"])
        pi_mid = sum(expected._pi_interval(384), Fraction(0)) / 2
        selected = (
            min(candidates, key=lambda bits: min(
                abs(expected.fp32_value(bits) - Fraction(2 * k + 1) * pi_mid / 4)
                for k in range(max(1, int(2 * expected.fp32_value(bits) / pi_mid) - 2),
                               int(2 * expected.fp32_value(bits) / pi_mid) + 3))),
            min(candidates, key=lambda bits: min(
                abs(expected.fp32_value(bits) - Fraction(k) * pi_mid / 2)
                for k in range(max(0, int(2 * expected.fp32_value(bits) / pi_mid) - 2),
                               int(2 * expected.fp32_value(bits) / pi_mid) + 3))),
        )
        for phase_bits in selected:
            phase = expected.fp32_value(phase_bits)
            intervals = rope_math._sincos_interval(phase, 192)
            self.assertIsNotNone(intervals)
            independent_bits = expected.sincos_bits(phase_bits)
            for interval, wanted_bits in zip(intervals, independent_bits, strict=True):
                for endpoint in interval:
                    self.assertEqual((1 << 192) % endpoint.denominator, 0)
                self.assertEqual(rope_math._interval_bits(interval), wanted_bits)
            self.assertEqual(rope_math.sincos_bits(phase_bits), independent_bits)

    def test_positions_profiles_forward_inverse_and_complete_trace(self):
        q, kv = fixture()
        positions = (0, 1, TRAINING_LENGTH - 1, TRAINING_LENGTH,
                     262_144, CONTEXT - 1)
        for profile in ("base", "yarn"):
            for position in positions:
                with self.subTest(profile=profile, position=position):
                    wanted, factors, rotated = expected_qkv(
                        position, profile, q, kv)
                    ordinary = impl._evaluate(
                        position, profile, q, kv, observe=False, shape=SMALL_SHAPE)
                    traced = impl._evaluate(
                        position, profile, q, kv, observe=True, shape=SMALL_SHAPE)
                    self.assertEqual(ordinary, wanted)
                    assert_trace(self, traced, wanted, factors, rotated)
                    self.assertEqual(traced.output, ordinary)
                    self.assertEqual(rotated[:2 * 64], traced.rotated_bits[:2 * 64])
                    self.assertEqual(rotated[2 * 64:], traced.rotated_bits[2 * 64:])

                    inverse_input = wanted[0]
                    inverse, inverse_factors, inverse_rotated = expected_inverse(
                        position, profile, inverse_input)
                    actual_inverse = impl._evaluate(
                        position, profile, inverse_input, None, inverse=True,
                        observe=False, shape=SMALL_SHAPE)
                    inverse_trace = impl._evaluate(
                        position, profile, inverse_input, None, inverse=True,
                        observe=True, shape=SMALL_SHAPE)
                    self.assertEqual(actual_inverse, inverse)
                    assert_trace(self, inverse_trace, inverse, inverse_factors,
                                 inverse_rotated)

    def test_real_full_model_public_qkv_and_inverse(self):
        heads, head_dim, rope_dim = MODEL_SHAPE
        q = sequence(heads * head_dim, 3)
        kv = sequence(head_dim, 11)
        position, profile = TRAINING_LENGTH, "yarn"
        factors = expected_factors(position, profile)
        wanted_q, q_rotated = expected.rotate(
            q, factors["cos_bits"], factors["sin_bits"],
            heads=heads, head_dim=head_dim, rope_dim=rope_dim,
        )
        wanted_kv, kv_rotated = expected.rotate(
            kv, factors["cos_bits"], factors["sin_bits"],
            heads=1, head_dim=head_dim, rope_dim=rope_dim,
        )
        actual_q, actual_kv = impl.rope_qkv(position, profile, q, kv)
        self.assertEqual((actual_q, actual_kv), (wanted_q, wanted_kv))
        trace = impl.trace_rope_qkv(position, profile, q, kv)
        assert_trace(self, trace, (wanted_q, wanted_kv), factors,
                     q_rotated + kv_rotated)
        inverse, inverse_rotated = expected.rotate(
            wanted_q, factors["cos_bits"], factors["sin_bits"],
            heads=heads, head_dim=head_dim, rope_dim=rope_dim, inverse=True,
        )
        self.assertEqual(
            impl.rope_attention_inverse(position, profile, wanted_q), inverse)
        inverse_trace = impl.trace_rope_attention_inverse(
            position, profile, wanted_q)
        assert_trace(self, inverse_trace, inverse, factors, inverse_rotated)
        prefix = head_dim - rope_dim
        for head in (0, 1, heads - 1):
            start = head * head_dim
            self.assertEqual(actual_q[start:start + prefix], q[start:start + prefix])
        self.assertEqual(actual_kv[:prefix], kv[:prefix])

    def test_signed_zero_subnormals_and_bf16_writeback_rounding(self):
        values = [0] * 64
        anchors = (0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F,
                   0x0080, 0x8080, 0x3F81, 0xBF81, 0x7EFD, 0xFEFD)
        values[:len(anchors)] = anchors
        values = tuple(values)
        for profile in ("base", "yarn"):
            wanted, factors, rotated = expected_inverse(
                0, profile, values, TINY_SHAPE)
            actual = impl._evaluate(
                0, profile, values, None, inverse=True, observe=True,
                shape=TINY_SHAPE)
            assert_trace(self, actual, wanted, factors, rotated)
            self.assertIn(0x80000000, rotated)
            self.assertTrue(any(0 < (bits & 0x7FFFFFFF) < 0x00800000
                                for bits in rotated))
            self.assertTrue(any(0 < (bits & 0x7FFF) < 0x0080 for bits in wanted))

        position = 37
        factors = expected_factors(position, "base")
        rich = sequence(64, 4)
        wanted, rotated = expected.rotate(
            rich, factors["cos_bits"], factors["sin_bits"],
            heads=1, head_dim=64,
        )
        actual = impl._evaluate(
            position, "base", rich, None, inverse=True, observe=True,
            shape=TINY_SHAPE)
        inverse_wanted, inverse_rotated = expected.rotate(
            rich, factors["cos_bits"], factors["sin_bits"],
            heads=1, head_dim=64, inverse=True,
        )
        assert_trace(self, actual, inverse_wanted, factors, inverse_rotated)
        self.assertTrue(any((bits >> 16) != code
                            for bits, code in zip(inverse_rotated, inverse_wanted)))
        self.assertNotEqual(
            faulty_arithmetic_rotate(
                rich, factors["cos_bits"], factors["sin_bits"], heads=1,
                head_dim=64, inverse=True, mode="truncate"),
            inverse_wanted,
        )
        self.assertNotEqual(wanted, inverse_wanted)
        self.assertNotEqual(rotated, inverse_rotated)


class WiringTests(unittest.TestCase):
    def test_matching_baseline_detects_profile_position_direction_pair_head_tail_bf16_fma(self):
        position, profile = 12_345, "yarn"
        q, kv = fixture()
        correct, factors, rotated = expected_qkv(position, profile, q, kv)
        actual = impl._evaluate(
            position, profile, q, kv, observe=True, shape=SMALL_SHAPE)
        assert_trace(self, actual, correct, factors, rotated)

        wrong_profile, _, _ = expected_qkv(position, "base", q, kv)
        wrong_position, _, _ = expected_qkv(position + 1, profile, q, kv)
        wrong_direction, _wrong_factors, _wrong_rotated = expected_inverse(
            position, profile, q)
        kv_base, _ = expected.rotate(
            kv, expected_factors(position, "base")["cos_bits"],
            expected_factors(position, "base")["sin_bits"],
            heads=1, head_dim=128,
        )
        mismatched_pair = (correct[0], kv_base)
        pair_fault = (wrong_pairing(q, factors), correct[1])
        head_fault = (wrong_heads(q, factors), correct[1])
        tail_fault = (wrong_tail(q, factors), correct[1])
        truncate_bf16 = (
            faulty_arithmetic_rotate(
                q, factors["cos_bits"], factors["sin_bits"], heads=2,
                head_dim=128, mode="truncate"),
            faulty_arithmetic_rotate(
                kv, factors["cos_bits"], factors["sin_bits"], heads=1,
                head_dim=128, mode="truncate"),
        )
        fma_q, fma_q_rotated = faulty_arithmetic_rotate(
            q, factors["cos_bits"], factors["sin_bits"], heads=2,
            head_dim=128, mode="fma", return_rotated=True)
        fma_kv, fma_kv_rotated = faulty_arithmetic_rotate(
            kv, factors["cos_bits"], factors["sin_bits"], heads=1,
            head_dim=128, mode="fma", return_rotated=True)
        fma = (fma_q, fma_kv)
        variants = {
            "wrong-profile": wrong_profile,
            "wrong-position": wrong_position,
            "wrong-direction": (wrong_direction, correct[1]),
            "mismatched-q-kv-factors": mismatched_pair,
            "wrong-adjacent-pair": pair_fault,
            "wrong-head": head_fault,
            "wrong-tail": tail_fault,
            "truncate-bf16": truncate_bf16,
        }
        for label, wrong in variants.items():
            with self.subTest(fault=label):
                self.assertNotEqual(wrong, actual.output)
        self.assertNotEqual(fma_q_rotated + fma_kv_rotated, actual.rotated_bits)

        correct_inverse, _inverse_factors, _inverse_rotated = expected_inverse(
            position, profile, correct[0])
        actual_inverse = impl._evaluate(
            position, profile, correct[0], None, inverse=True,
            observe=False, shape=SMALL_SHAPE)
        self.assertEqual(actual_inverse, correct_inverse)
        omitted_forward_bf16 = inverse_after_omitted_forward_bf16(
            q, rotated[:2 * 64], factors, SMALL_SHAPE)
        self.assertNotEqual(omitted_forward_bf16, actual_inverse)

    def test_trace_rotated_layout_is_all_q_heads_then_shared_kv(self):
        q, kv = fixture()
        wanted, factors, rotated = expected_qkv(777, "base", q, kv)
        trace = impl._evaluate(
            777, "base", q, kv, observe=True, shape=SMALL_SHAPE)
        assert_trace(self, trace, wanted, factors, rotated)
        q_tail = 2 * 64
        self.assertEqual(trace.rotated_bits[:q_tail], rotated[:q_tail])
        self.assertEqual(trace.rotated_bits[q_tail:], rotated[q_tail:])
        self.assertEqual(len(trace.rotated_bits), 3 * 64)

    def test_public_wrappers_select_direction_observation_and_model_shape(self):
        sentinels = tuple(object() for _ in range(4))
        result = object()
        with patch.object(impl, "_evaluate", return_value=result) as core:
            self.assertIs(impl.rope_qkv(*sentinels[:4]), result)
            core.assert_called_with(*sentinels[:4], shape=MODEL_SHAPE)
            core.reset_mock()
            self.assertIs(impl.trace_rope_qkv(*sentinels[:4]), result)
            core.assert_called_with(*sentinels[:4], observe=True, shape=MODEL_SHAPE)
            core.reset_mock()
            self.assertIs(impl.rope_attention_inverse(*sentinels[:3]), result)
            core.assert_called_with(
                sentinels[0], sentinels[1], sentinels[2],
                inverse=True, shape=MODEL_SHAPE,
            )
            core.reset_mock()
            self.assertIs(impl.trace_rope_attention_inverse(*sentinels[:3]), result)
            core.assert_called_with(
                sentinels[0], sentinels[1], sentinels[2],
                inverse=True, observe=True, shape=MODEL_SHAPE,
            )


class NumericCallBeforePrecheck(AssertionError):
    pass


class PayloadAccessBeforeMetadataError(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("payload read before metadata completed")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload read before metadata completed")


class ReadBomb(Sequence):
    def __len__(self):
        raise PayloadAccessBeforeMetadataError("length read before metadata completed")

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("payload read before metadata completed")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload read before metadata completed")


class ContractTests(unittest.TestCase):
    @staticmethod
    def numeric_disabled():
        names = ("frequency_bits", "sincos_bits", "integer_bits", "add_bits",
                 "multiply_bits", "divide_bits")
        return tuple(
            patch.object(rope_math, name,
                         side_effect=NumericCallBeforePrecheck(name))
            for name in names if hasattr(rope_math, name)
        )

    def assert_precheck_rejects(self, values, error=ValueError, **kwargs):
        guards = self.numeric_disabled()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        impl._evaluate(*values, observe=observe, **kwargs)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_metadata_types_domains_shapes_and_sequences_reject_before_numeric(self):
        q, kv = fixture()
        multidimensional = memoryview(bytearray(4)).cast("B", shape=(2, 2))
        cases = (
            ((True, "base", q, kv), TypeError, SMALL_SHAPE),
            ((1.5, "base", q, kv), TypeError, SMALL_SHAPE),
            ((-1, "base", q, kv), ValueError, SMALL_SHAPE),
            ((CONTEXT, "base", q, kv), ValueError, SMALL_SHAPE),
            ((1, True, q, kv), TypeError, SMALL_SHAPE),
            ((1, "BASE", q, kv), ValueError, SMALL_SHAPE),
            ((1, "base", object(), kv), TypeError, SMALL_SHAPE),
            ((1, "base", {0: 1}, kv), TypeError, SMALL_SHAPE),
            ((1, "base", {0, 1}, kv), TypeError, SMALL_SHAPE),
            ((1, "base", multidimensional, kv), TypeError, SMALL_SHAPE),
            ((1, "base", q[:-1], kv), ValueError, SMALL_SHAPE),
            ((1, "base", q, kv[:-1]), ValueError, SMALL_SHAPE),
            ((1, "base", q[:-1] + (True,), kv), TypeError, SMALL_SHAPE),
            ((1, "base", q[:-1] + (1 << 16,), kv), ValueError, SMALL_SHAPE),
            ((1, "base", q[:-1] + (INF16,), kv), ValueError, SMALL_SHAPE),
            ((1, "base", q, kv[:-1] + (NAN16,)), ValueError, SMALL_SHAPE),
        )
        for values, error, shape in cases:
            with self.subTest(values=(values[0], values[1]), error=error.__name__):
                self.assert_precheck_rejects(values, error, shape=shape)

        shape_cases = (
            ((1, 64), ValueError),
            ((1, 64, 64, 1), ValueError),
            ((True, 64, 64), TypeError),
            ((0, 64, 64), ValueError),
            ((1, 63, 64), ValueError),
            ((1, 128, 32), ValueError),
            ((1, 32, 64), ValueError),
        )
        tiny = fixture(TINY_SHAPE)
        for shape, error in shape_cases:
            with self.subTest(shape=shape):
                self.assert_precheck_rejects(
                    (1, "base", tiny[0], tiny[1]), error, shape=shape)

    def test_all_metadata_precedes_payload_and_late_nonfinite_prefix_is_scanned(self):
        q, kv = fixture()
        cases = (
            ((1, "invalid", ReadBomb(), ReadBomb()), ValueError),
            ((1, "base", ExplodingPayload(len(q)), kv[:-1]), ValueError),
            ((1, "base", q[:-1], ExplodingPayload(len(kv))), ValueError),
        )
        for values, error in cases:
            with self.subTest(profile=values[1]):
                self.assert_precheck_rejects(values, error, shape=SMALL_SHAPE)

        prefix_last = 128 - 64 - 1
        bad_q = list(q)
        bad_q[prefix_last] = INF16
        bad_kv = list(kv)
        bad_kv[prefix_last] = NAN16
        self.assert_precheck_rejects(
            (1, "base", tuple(bad_q), kv), ValueError, shape=SMALL_SHAPE)
        self.assert_precheck_rejects(
            (1, "base", q, tuple(bad_kv)), ValueError, shape=SMALL_SHAPE)

    def test_complete_snapshots_for_q_kv_and_inverse(self):
        position = 54_321
        q, kv = fixture(mutable=True)
        original_q, original_kv = tuple(q), tuple(kv)
        wanted, _factors, _rotated = expected_qkv(
            position, "yarn", original_q, original_kv)
        real_multiply = rope_math.multiply_bits
        fired = [False]

        def mutate_after_snapshot(*args, **kwargs):
            if not fired[0]:
                fired[0] = True
                q[:] = [0] * len(q)
                kv[:] = [0] * len(kv)
            return real_multiply(*args, **kwargs)

        with patch.object(rope_math, "multiply_bits",
                          side_effect=mutate_after_snapshot):
            result = impl._evaluate(
                position, "yarn", q, kv, observe=False, shape=SMALL_SHAPE)
        self.assertTrue(fired[0])
        self.assertEqual(result, wanted)
        self.assertNotEqual((tuple(q), tuple(kv)), (original_q, original_kv))

        inverse = list(original_q)
        inverse_before = tuple(inverse)
        inverse_wanted, _factors, _rotated = expected_inverse(
            position + 1, "yarn", inverse_before)
        fired = [False]

        def mutate_inverse(*args, **kwargs):
            if not fired[0]:
                fired[0] = True
                inverse[:] = [0] * len(inverse)
            return real_multiply(*args, **kwargs)

        with patch.object(rope_math, "multiply_bits",
                          side_effect=mutate_inverse):
            result = impl._evaluate(
                position + 1, "yarn", inverse, None, inverse=True,
                observe=True, shape=SMALL_SHAPE)
        self.assertTrue(fired[0])
        self.assertEqual(result.output, inverse_wanted)
        self.assertNotEqual(tuple(inverse), inverse_before)

        clean_q, clean_kv = fixture(mutable=True)
        before = (tuple(clean_q), tuple(clean_kv))
        impl._evaluate(9, "base", clean_q, clean_kv,
                       observe=True, shape=SMALL_SHAPE)
        self.assertEqual((tuple(clean_q), tuple(clean_kv)), before)

    def test_trace_is_frozen_and_public_entries_share_one_core(self):
        q, kv = fixture(TINY_SHAPE)
        wanted, factors, rotated = expected_qkv(
            19, "base", q, kv, TINY_SHAPE)
        trace = impl._evaluate(
            19, "base", q, kv, observe=True, shape=TINY_SHAPE)
        assert_trace(self, trace, wanted, factors, rotated)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output = ()

    def test_finite_fp32_may_round_to_bf16_inf_and_intermediate_overflow_fails(self):
        factors = expected_factors(1, "base")
        for inverse in (False, True):
            finite_case = None
            for second_code in range(0xFF7F, 0xFE7F, -1):
                candidate = [0] * 64
                candidate[0], candidate[1] = 0x7F7F, second_code
                try:
                    output, rotated = expected.rotate(
                        tuple(candidate), factors["cos_bits"], factors["sin_bits"],
                        heads=1, head_dim=64, inverse=inverse,
                    )
                except ValueError:
                    continue
                if any((bits & 0x7FFF) == INF16 for bits in output) \
                        and all(finite32(bits) for bits in rotated):
                    finite_case = tuple(candidate), output, rotated
                    break
            self.assertIsNotNone(
                finite_case, f"no finite-FP32/BF16-inf boundary found inverse={inverse}")
            values, wanted, rotated = finite_case
            if inverse:
                trace = impl._evaluate(
                    1, "base", values, None, inverse=True, observe=True,
                    shape=TINY_SHAPE)
                assert_trace(self, trace, wanted, factors, rotated)
            else:
                zero_kv = (0,) * 64
                kv_output, kv_rotated = expected.rotate(
                    zero_kv, factors["cos_bits"], factors["sin_bits"],
                    heads=1, head_dim=64,
                )
                trace = impl._evaluate(
                    1, "base", values, zero_kv, observe=True, shape=TINY_SHAPE)
                assert_trace(self, trace, (wanted, kv_output), factors,
                             rotated + kv_rotated)
            flattened = trace.output if inverse else trace.output[0]
            self.assertTrue(any((bits & 0x7FFF) == INF16 for bits in flattened))
            self.assertTrue(all(finite32(bits) for bits in trace.rotated_bits))

        overflow = [0] * 64
        overflow[0], overflow[1] = 0x7F7F, 0xFF7F
        overflow = tuple(overflow)
        zero_kv = (0,) * 64
        for inverse in (False, True):
            with self.assertRaises(ValueError):
                expected.rotate(
                    overflow, factors["cos_bits"], factors["sin_bits"],
                    heads=1, head_dim=64, inverse=inverse,
                )
            for observe in (False, True):
                with self.subTest(inverse=inverse, observe=observe):
                    with patch.object(
                            impl, "RopeTrace",
                            side_effect=AssertionError("partial trace published")):
                        with self.assertRaises(ValueError):
                            impl._evaluate(
                                1, "base", overflow,
                                None if inverse else zero_kv,
                                inverse=inverse, observe=observe, shape=TINY_SHAPE)

    def test_certification_budget_exhaustion_propagates_without_result(self):
        q, kv = fixture(TINY_SHAPE)
        with self.assertRaises(ValueError):
            impl._evaluate(
                7, "base", q, kv, observe=False, shape=TINY_SHAPE,
                max_precision=12_289,
            )
        wanted, _factors, _rotated = expected_qkv(
            999_983, "yarn", q, kv, TINY_SHAPE)
        self.assertEqual(
            impl._evaluate(999_983, "yarn", q, kv, observe=False,
                           shape=TINY_SHAPE),
            wanted,
        )
        for inverse in (False, True):
            for observe in (False, True):
                values = (q, None) if inverse else (q, kv)
                with self.subTest(inverse=inverse, observe=observe):
                    with patch.object(
                            impl, "RopeTrace",
                            side_effect=AssertionError("partial trace published")):
                        with self.assertRaises(ArithmeticError):
                            impl._evaluate(
                                999_979, "yarn", *values, inverse=inverse,
                                observe=observe, shape=TINY_SHAPE,
                                max_precision=1,
                            )

    def test_expected_module_is_independent_of_ref_rope_helpers(self):
        self.assertNotIn("ref", vars(expected))
        self.assertNotIn("impl", vars(expected))
        guards = []
        for name in ("frequency_bits", "sincos_bits", "integer_bits", "add_bits",
                     "multiply_bits", "divide_bits"):
            if hasattr(rope_math, name):
                guards.append(patch.object(
                    rope_math, name, side_effect=AssertionError(name)))
        try:
            for guard in guards:
                guard.start()
            factors = expected_factors(321, "base")
            values = sequence(64, 2)
            output, rotated = expected.rotate(
                values, factors["cos_bits"], factors["sin_bits"],
                heads=1, head_dim=64,
            )
            self.assertEqual(len(output), 64)
            self.assertEqual(len(rotated), 64)
        finally:
            for guard in reversed(guards):
                guard.stop()


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    def test_all_32_mxcsr_controls_sticky_and_decimal_state_with_cold_certifications(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        q, kv = fixture(ENV_SHAPE)
        position = 888_001
        wanted, factors, rotated = expected_qkv(
            position, "yarn", q, kv, ENV_SHAPE)
        inverse_wanted, inverse_factors, inverse_rotated = expected_inverse(
            position, "yarn", q, ENV_SHAPE)
        cold_specs = ((888_101, False), (888_103, True),
                      (888_107, False), (888_109, True))
        cold_wanted = {}
        for cold, inverse in cold_specs:
            cold_wanted[(cold, inverse)] = (
                expected_inverse(cold, "yarn", q, ENV_SHAPE)
                if inverse else expected_qkv(cold, "yarn", q, kv, ENV_SHAPE)
            )
        overflow = [0] * 64
        overflow[0], overflow[1] = 0x7F7F, 0xFF7F
        overflow = tuple(overflow)
        paths = (
            ("ordinary-forward", lambda: impl._evaluate(
                position, "yarn", q, kv, observe=False, shape=ENV_SHAPE), "forward"),
            ("trace-forward", lambda: impl._evaluate(
                position, "yarn", q, kv, observe=True, shape=ENV_SHAPE),
             "forward-trace"),
            ("ordinary-inverse", lambda: impl._evaluate(
                position, "yarn", q, None, inverse=True, observe=False,
                shape=ENV_SHAPE), "inverse"),
            ("trace-inverse", lambda: impl._evaluate(
                position, "yarn", q, None, inverse=True, observe=True,
                shape=ENV_SHAPE), "inverse-trace"),
            ("parameter-reject", lambda: impl._evaluate(
                -1, "yarn", q, kv, observe=False, shape=ENV_SHAPE), "value"),
            ("runtime-overflow-forward", lambda: impl._evaluate(
                1, "base", overflow, (0,) * 64, observe=True,
                shape=ENV_SHAPE), "value"),
            ("runtime-overflow-inverse", lambda: impl._evaluate(
                1, "base", overflow, None, inverse=True, observe=True,
                shape=ENV_SHAPE), "value"),
            ("runtime-exhaustion", lambda: impl._evaluate(
                position + 2, "yarn", q, kv, observe=True, shape=ENV_SHAPE,
                max_precision=1), "arithmetic"),
        )

        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        cold_index = 0
        try:
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 3, -3, 3
                context.rounding = decimal.ROUND_FLOOR
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                for mode_index, mode in enumerate(
                        rounding | denormals
                        for rounding in (0, 0x2000, 0x4000, 0x6000)
                        for denormals in (0, 0x8000, 0x0040, 0x8040)):
                    for sticky in (0, 0x3F):
                        selected_paths = list(paths)
                        if sticky == 0 and mode_index in (0, 5, 10, 15):
                            cold, inverse = cold_specs[cold_index]
                            cold_index += 1
                            selected_paths.append((
                                f"cold-{cold}-{'inverse' if inverse else 'forward'}",
                                lambda cold=cold, inverse=inverse: impl._evaluate(
                                    cold, "yarn", q, None if inverse else kv,
                                    inverse=inverse, observe=True, shape=ENV_SHAPE),
                                ("cold", cold, inverse),
                            ))
                        for label, call, kind in selected_paths:
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | mode | sticky
                            setting.control = ((setting.control & ~0xC00)
                                               | ((mode >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((mode, sticky, label, "set failed"))
                                continue
                            before = self.Fenv()
                            if library.fegetenv(ctypes.byref(before)):
                                failures.append((mode, sticky, label, "get-before failed"))
                                continue
                            decimal_before = decimal_state(context)
                            try:
                                result = call()
                                outcome = ("ok", result)
                            except ValueError:
                                outcome = ("value", None)
                            except ArithmeticError:
                                outcome = ("arithmetic", None)
                            except Exception as error:
                                outcome = ("unexpected", type(error).__name__)
                            after = self.Fenv()
                            got_after = library.fegetenv(ctypes.byref(after)) == 0
                            decimal_after = decimal_state(context)
                            detail = (mode, sticky, label)
                            if not got_after:
                                failures.append((*detail, "get-after failed"))
                                continue
                            if before.mxcsr != setting.mxcsr:
                                failures.append((*detail, "requested MXCSR not installed"))
                            if after.mxcsr != before.mxcsr:
                                failures.append((*detail, "complete MXCSR changed"))
                            if decimal_after != decimal_before:
                                failures.append((*detail, "Decimal context changed"))
                            if isinstance(kind, tuple) and kind[0] == "cold":
                                cold, inverse = kind[1], kind[2]
                                cold_output, cold_factors, cold_rotated = \
                                    cold_wanted[(cold, inverse)]
                                if outcome[0] != "ok":
                                    failures.append((*detail, f"cold became {outcome[0]}"))
                                else:
                                    try:
                                        assert_trace(self, outcome[1], cold_output,
                                                     cold_factors, cold_rotated)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                            elif kind == "forward":
                                if outcome != ("ok", wanted):
                                    failures.append((*detail, f"numeric/outcome {outcome[0]}"))
                            elif kind == "forward-trace":
                                if outcome[0] != "ok":
                                    failures.append((*detail, f"became {outcome[0]}"))
                                else:
                                    try:
                                        assert_trace(self, outcome[1], wanted, factors, rotated)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                            elif kind == "inverse":
                                if outcome != ("ok", inverse_wanted):
                                    failures.append((*detail, f"numeric/outcome {outcome[0]}"))
                            elif kind == "inverse-trace":
                                if outcome[0] != "ok":
                                    failures.append((*detail, f"became {outcome[0]}"))
                                else:
                                    try:
                                        assert_trace(self, outcome[1], inverse_wanted,
                                                     inverse_factors, inverse_rotated)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                            elif outcome[0] != kind:
                                failures.append((*detail, f"became {outcome[0]}"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(cold_index, len(cold_specs))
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

    def test_no_match_returns_nonzero_and_prints_marker(self):
        code, output, _ = self.invoke(
            ["--suite", "numeric", "--case", "no-such-rope-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_error_and_skip_are_nonzero(self):
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)

    def test_repeated_case_filters_are_or_combined(self):
        code, output, _ = self.invoke([
            "--suite", "contract", "--case", "no_match_returns_nonzero",
            "--case", "error_and_skip_are_nonzero",
        ])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 2", output)


SUITES = {
    "all": (NumericTests, WiringTests, ContractTests, EnvironmentTests, HarnessTests),
    "numeric": (NumericTests,),
    "wiring": (WiringTests,),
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
    parser = argparse.ArgumentParser(description="P0040 RoPE Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0040 skip control")
                raise RuntimeError("P0040 error control")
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
