#!/usr/bin/env python3
"""P0049 directed Python ratio-2 Compressor acceptance.

Numeric truth comes from tests/attn/compressor_expected.py, which rebuilds the
chain from accepted exact Fraction / certified exp / RMSNorm expectation
components and never imports ref/compressor.  A small D=4/L=3 fixture covers
two-step completion, continuous groups, signed zeros, subnormal probabilities
and exp underflow; one public full-model step is real arithmetic with zero
payloads and is not a numeric sweep of the model domain.

Directed faults make the actual core complete a wrong calculation through the
documented private seams and compare it with an independent faulty baseline.

Entry points:
    python3 tests/attn/test_compressor.py
    python3 tests/attn/test_compressor.py --suite combination|contract|environment
    python3 tests/attn/test_compressor.py --case <name substring>
"""

import argparse
import contextlib
import ctypes
import dataclasses
import decimal
import io
import platform
import sys
import unittest
from array import array
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressor_expected as expected  # noqa: E402
import mhc_expected  # noqa: E402
from ref import compressor as impl  # noqa: E402
from ref import mhc as mhc_ref  # noqa: E402

MARKER = "P0049_COMPRESSOR_CASES"
DIM = 4
HEAD_DIM = 3
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
NAN32 = 0x7FC00001
ZERO = 0

INPUT0 = (0x3F80, 0xBE99, 0x3F33, 0x0000)
INPUT1 = (0xBFC0, 0x3E99, 0xBF80, 0x4000)
ANCHORS = (0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
           0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0)


def sequence(length, offset=0):
    return tuple(ANCHORS[(index + offset) % len(ANCHORS)] for index in range(length))


WKV = sequence(HEAD_DIM * DIM, 1)
WGATE = sequence(HEAD_DIM * DIM, 5)
NORM = sequence(HEAD_DIM, 7)


def params(wkv=WKV, wgate=WGATE, norm=NORM):
    return impl.CompressorParams(wkv, wgate, norm)


def state(next_position, pending_kv, pending_score):
    return impl.CompressorState(next_position, pending_kv, pending_score)


def zeros(length):
    return (ZERO,) * length


def run(input_bf16, position, current, configuration, *, observe=False,
        dim=DIM, head_dim=HEAD_DIM, max_precision=12288):
    return impl._compressor_step(
        input_bf16, position, current, configuration,
        dim=dim, head_dim=head_dim, observe=observe,
        max_precision=max_precision,
    )


def wanted(input_bf16, position, current, configuration, *, fault=None,
           dim=DIM, head_dim=HEAD_DIM):
    return expected.expected_step(
        input_bf16, position, current.pending_kv_bits,
        current.pending_score_bits, configuration.wkv_weight_bf16,
        configuration.wgate_weight_bf16, configuration.norm_weight_bf16,
        dim=dim, head_dim=head_dim, fault=fault,
    )


def assert_state(test, actual, wanted_result):
    test.assertIsInstance(actual, impl.CompressorState)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)),
                     expected.STATE_FIELDS)
    test.assertIs(type(actual.next_position), int)
    test.assertEqual(actual.next_position, wanted_result["next_position"])
    for name in ("pending_kv_bits", "pending_score_bits"):
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_result[name], name)


def assert_output(test, actual, wanted_result):
    test.assertIsInstance(actual, impl.CompressorOutput)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)),
                     expected.OUTPUT_FIELDS)
    assert_state(test, actual.state, wanted_result)
    if wanted_result["latent_bf16"] is None:
        test.assertIsNone(actual.latent_bf16)
    else:
        test.assertIs(type(actual.latent_bf16), tuple)
        test.assertEqual(actual.latent_bf16, wanted_result["latent_bf16"])


def assert_trace(test, actual, wanted_result):
    test.assertIsInstance(actual, impl.CompressorTrace)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)),
                     expected.TRACE_FIELDS)
    test.assertTrue(getattr(type(actual), "__dataclass_params__").frozen)
    assert_output(test, actual.output, wanted_result)
    for name in ("kv_projected_bits", "score_projected_bits"):
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_result[name], name)
    for name in ("pooled_bits", "norm_input_bf16"):
        value = getattr(actual, name)
        if wanted_result[name] is None:
            test.assertIsNone(value, name)
        else:
            test.assertIs(type(value), tuple, name)
            test.assertEqual(value, wanted_result[name], name)


def assert_both(test, input_bf16, position, current, configuration, **options):
    result = wanted(input_bf16, position, current, configuration, **options)
    assert_output(test, run(input_bf16, position, current, configuration,
                            **options), result)
    assert_trace(test, run(input_bf16, position, current, configuration,
                           observe=True, **options), result)
    return result


class CombinationTests(unittest.TestCase):
    def test_two_step_completes_one_group(self):
        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        p0 = assert_both(self, INPUT0, 0, first, configuration)
        self.assertEqual(len(p0["pending_kv_bits"]), HEAD_DIM)
        self.assertEqual(p0["next_position"], 1)
        second = state(1, p0["pending_kv_bits"], p0["pending_score_bits"])
        p1 = assert_both(self, INPUT1, 1, second, configuration)
        self.assertEqual(p1["pending_kv_bits"], zeros(HEAD_DIM))
        self.assertEqual(p1["pending_score_bits"], zeros(HEAD_DIM))
        self.assertIsNotNone(p1["latent_bf16"])
        self.assertEqual(len(p1["latent_bf16"]), HEAD_DIM)

    def test_new_state_is_actually_carried_into_the_next_step(self):
        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        even = run(INPUT0, 0, first, configuration)
        self.assertEqual(even.state.next_position, 1)
        self.assertEqual(even.state.pending_kv_bits,
                         wanted(INPUT0, 0, first, configuration)["pending_kv_bits"])
        odd = run(INPUT1, 1, even.state, configuration)
        expected_odd = wanted(INPUT1, 1, even.state, configuration)
        self.assertEqual(odd.latent_bf16, expected_odd["latent_bf16"])
        self.assertEqual(odd.state.next_position, 2)
        self.assertEqual(odd.state.pending_kv_bits, zeros(HEAD_DIM))
        self.assertEqual(odd.state.pending_score_bits, zeros(HEAD_DIM))

    def test_continuous_groups_and_unfinished_tail(self):
        configuration = params()
        current = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        for position, input_bits in enumerate(
                (INPUT0, INPUT1, INPUT1, INPUT0, INPUT0, INPUT1, INPUT0)):
            result = run(input_bits, position, current, configuration)
            expected_result = wanted(input_bits, position, current, configuration)
            assert_output(self, result, expected_result)
            if position % 2:
                self.assertIsNotNone(result.latent_bf16)
            else:
                self.assertIsNone(result.latent_bf16)
                self.assertEqual(result.state.pending_kv_bits,
                                 expected_result["pending_kv_bits"])
            current = result.state
        self.assertEqual(current.next_position, 7)
        self.assertIsNone(result.latent_bf16)
        self.assertEqual(current.pending_kv_bits, expected_result["pending_kv_bits"])

    def test_context_endpoint_returns_a_terminal_state(self):
        configuration = params((0x3F80,), (0,), (0x3F80,))
        initial = state(impl._CONTEXT - 2, (0,), (0,))
        pending = run((0x3F80,), impl._CONTEXT - 2, initial, configuration,
                      dim=1, head_dim=1).state
        terminal = run((0x3F80,), impl._CONTEXT - 1, pending, configuration,
                       observe=True, dim=1, head_dim=1)
        assert_trace(self, terminal, wanted(
            (0x3F80,), impl._CONTEXT - 1, pending, configuration,
            dim=1, head_dim=1))
        self.assertEqual(terminal.output.state.next_position, impl._CONTEXT)
        self.assertEqual(terminal.output.state.pending_kv_bits, (0,))
        self.assertEqual(terminal.output.state.pending_score_bits, (0,))
        with self.assertRaises(ValueError):
            run((0x3F80,), impl._CONTEXT, terminal.output.state, configuration,
                dim=1, head_dim=1)

    def test_even_step_reports_projections_and_no_pooling(self):
        configuration = params()
        current = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        result = wanted(INPUT0, 0, current, configuration)
        self.assertIsNone(result["pooled_bits"])
        self.assertIsNone(result["norm_input_bf16"])
        self.assertIsNone(result["latent_bf16"])
        traced = run(INPUT0, 0, current, configuration, observe=True)
        assert_trace(self, traced, result)
        self.assertIsNone(traced.pooled_bits)
        self.assertIsNone(traced.norm_input_bf16)
        self.assertEqual(len(traced.kv_projected_bits), HEAD_DIM)
        self.assertEqual(len(traced.score_projected_bits), HEAD_DIM)

    def test_odd_step_clears_state_with_positive_zero(self):
        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        current = run(INPUT0, 0, first, configuration).state
        traced = run(INPUT1, 1, current, configuration, observe=True)
        self.assertEqual(traced.output.state.pending_kv_bits, zeros(HEAD_DIM))
        self.assertEqual(traced.output.state.pending_score_bits, zeros(HEAD_DIM))
        for value in traced.output.state.pending_kv_bits:
            self.assertEqual(value, 0x00000000)
        for value in traced.output.state.pending_score_bits:
            self.assertEqual(value, 0x00000000)
        self.assertEqual(len(traced.pooled_bits), HEAD_DIM)
        self.assertEqual(len(traced.norm_input_bf16), HEAD_DIM)
        self.assertEqual(len(traced.output.latent_bf16), HEAD_DIM)

    def test_max_shift_and_exp_underflow_keep_the_other_slot(self):
        tail = mhc_expected.fp32(Fraction(-110))
        fixtures = (
            (params((0x3F80,), (0xC2DC,), (0x3F80,)),
             state(1, (0x3F800000,), (0x00000000,)), 0x3F800000),
            (params((0x3F80,), (0x0000,), (0x3F80,)),
             state(1, (0x3F800000,), (tail,)), 0x3F800000),
        )
        for configuration, current, pooled in fixtures:
            result = run((0x3F80,), 1, current, configuration, observe=True,
                         dim=1, head_dim=1)
            self.assertEqual(result.pooled_bits, (pooled,))
            self.assertEqual(result.output.latent_bf16, (0x3F80,))
            wanted_result = wanted((0x3F80,), 1, current, configuration,
                                   dim=1, head_dim=1)
            self.assertEqual(wanted_result["pooled_bits"], (pooled,))
            self.assertEqual(wanted_result["latent_bf16"], (0x3F80,))
        self.assertEqual(mhc_expected.exp_bits(tail), 0)

    def test_subnormal_probability_is_legal(self):
        configuration = params((0x7F00,), (0xC2CE,), (0x3F80,))
        current = state(1, (0x00000000,), (0x00000000,))
        traced = run((0x3F80,), 1, current, configuration, observe=True,
                     dim=1, head_dim=1)
        result = wanted((0x3F80,), 1, current, configuration, dim=1, head_dim=1)
        assert_trace(self, traced, result)
        self.assertNotEqual(traced.pooled_bits[0], 0)
        self.assertLess(
            mhc_expected.exp_bits(mhc_expected.fp32(Fraction(-103))),
            0x00800000)
        self.assertEqual(traced.output.latent_bf16, (0x3F80,))

    def test_signed_zero_slots_and_tie_select_slot_zero(self):
        configuration = params((0x3F80,), (0x0000,), (0x3F80,))
        current = state(1, (0x3F800000,), (0x80000000,))
        traced = run((0x3F80,), 1, current, configuration, observe=True,
                     dim=1, head_dim=1)
        self.assertEqual(traced.pooled_bits, (0x3F800000,))
        self.assertEqual(traced.output.state.pending_kv_bits, (0,))
        self.assertEqual(traced.output.state.pending_score_bits, (0,))
        assert_trace(self, traced, wanted((0x3F80,), 1, current, configuration,
                                          dim=1, head_dim=1))

    def test_final_legal_bf16_inf_is_preserved(self):
        configuration = params(
            (0x3F80, 0, 0, 0,
             0x3D00, 0, 0, 0,
             0x3D00, 0, 0, 0,
             0x3D00, 0, 0, 0),
            zeros(16), (0x7F00,) * 4,
        )
        first = state(0, zeros(4), zeros(4))
        p0 = run((0x3F80, 0, 0, 0), 0, first, configuration, dim=4, head_dim=4)
        p1 = run((0x3F80, 0, 0, 0), 1, p0.state, configuration,
                 dim=4, head_dim=4, observe=True)
        self.assertEqual(p1.norm_input_bf16, (0x3F80, 0x3D00, 0x3D00, 0x3D00))
        self.assertEqual(p1.output.latent_bf16[0], 0x7F80)
        for value in p1.output.latent_bf16:
            self.assertFalse((value & 0x7F80) == 0x7F80 and (value & 0x7F))
        self.assertEqual(p1.output.latent_bf16[1:], (0x7D00,) * 3)
        self.assertEqual(
            p1.output.latent_bf16,
            wanted((0x3F80, 0, 0, 0), 1, p0.state, configuration,
                   dim=4, head_dim=4)["latent_bf16"])

    def test_ordinary_and_trace_share_the_same_core(self):
        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        calls = {"project": 0, "pool": 0}
        real_project, real_pool = impl._project, impl._pool

        def project(*args, **options):
            calls["project"] += 1
            return real_project(*args, **options)

        def pool(*args, **options):
            calls["pool"] += 1
            return real_pool(*args, **options)

        with patch.object(impl, "_project", side_effect=project), \
                patch.object(impl, "_pool", side_effect=pool):
            even = run(INPUT0, 0, first, configuration)
            even_trace = run(INPUT0, 0, first, configuration, observe=True)
            current = even.state
            odd = run(INPUT1, 1, current, configuration)
            odd_trace = run(INPUT1, 1, current, configuration, observe=True)
        self.assertEqual(calls, {"project": 8, "pool": 2})
        self.assertEqual(even_trace.output, even)
        self.assertEqual(odd_trace.output, odd)

    def test_trace_is_frozen(self):
        traced = run(INPUT0, 0, state(0, zeros(HEAD_DIM), zeros(HEAD_DIM)),
                     params(), observe=True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.kv_projected_bits = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.output.latent_bf16 = ()


def _wrong_rms_on_fp32(pooled_bits, weight_bf16):
    """Complete the accepted RMSNorm stages without the contracted BF16 landing."""
    values = tuple(pooled_bits)
    weight = tuple(bit << 16 for bit in weight_bf16)
    mean = mhc_ref._divide(
        mhc_ref._sum((mhc_ref._multiply(bit, bit, "squared input")
                      for bit in values), "squared-input prefix sum"),
        mhc_ref._integer_bits(len(values)), "mean",
    )
    denominator = mhc_ref._add(mean, mhc_ref._NORM_EPSILON_BITS, "denominator")
    inverse = mhc_ref._rsqrt_fp32_bits(denominator)
    output = []
    for bit, scale in zip(values, weight):
        normalized = mhc_ref._multiply(bit, inverse, "normalized value")
        output.append(impl.fp32_bits_to_bf16(
            mhc_ref._multiply(scale, normalized, "weighted value")))
    return tuple(output)


class WiringFaultTests(unittest.TestCase):
    @staticmethod
    def negative_tail():
        """Scores -100/-103 with one large kv slot: shift and denominator matter."""
        configuration = params((0x5D80,), (0xC2CE,), (0x3F80,))
        current = state(1, (0x00000000,), (mhc_expected.fp32(Fraction(-100)),))
        return (0x3F80,), 1, current, configuration, 1, 1

    @staticmethod
    def order_fixture():
        """Finite cancellation makes the projection reduction order observable."""
        configuration = params((0x7F7F, 0xFF7F, 0x3F80, 0x3F80),
                               (0x0000,) * 4, (0x3F80,))
        current = state(1, (0x00000000,), (0x00000000,))
        return (0x3F80, 0x3F80, 0x3F80, 0x3F80), 1, current, configuration, 4, 1

    @staticmethod
    def patchers(fault):
        real_sum, real_multiply = impl._sum, impl._multiply
        real_subtract, real_divide = impl._subtract, impl._divide
        real_pool, real_rms = impl._pool, impl.rms_norm

        def sum_wrapper(values, stage="reduction prefix sum"):
            if fault == "projection-bf16" and stage in (
                    "kv prefix sum", "score prefix sum"):
                return impl.fp32_bits_to_bf16(real_sum(values, stage)) << 16
            if fault == "reverse-projection" and stage in (
                    "kv prefix sum", "score prefix sum"):
                return real_sum(tuple(values)[::-1], stage)
            if fault == "single-slot-denominator" and stage == "softmax denominator":
                return real_sum(tuple(values)[:1], stage)
            return real_sum(values, stage)

        def multiply_wrapper(left, right, stage):
            product = real_multiply(left, right, stage)
            if fault == "product-bf16" and stage in (
                    "kv product", "score product"):
                return impl.fp32_bits_to_bf16(product) << 16
            return product

        def subtract_wrapper(left, right, stage):
            if fault == "omit-max" and stage == "score shifted":
                return left
            return real_subtract(left, right, stage)

        def divide_wrapper(numerator, denominator, stage):
            value = real_divide(numerator, denominator, stage)
            if fault == "probability-bf16" and stage == "probability":
                return impl.fp32_bits_to_bf16(value) << 16
            return value

        def pool_wrapper(pending_kv, pending_score, kv, score, head_dim,
                         max_precision):
            if fault == "slot-swap":
                return real_pool(kv, pending_score, pending_kv, score,
                                 head_dim, max_precision)
            if fault == "channel-shift":
                return real_pool(
                    tuple(pending_kv[1:]) + tuple(pending_kv[:1]),
                    tuple(pending_score[1:]) + tuple(pending_score[:1]),
                    tuple(kv[1:]) + tuple(kv[:1]),
                    tuple(score[1:]) + tuple(score[:1]),
                    head_dim, max_precision)
            return real_pool(pending_kv, pending_score, kv, score, head_dim,
                             max_precision)

        patchers = [
            patch.object(impl, "_sum", side_effect=sum_wrapper),
            patch.object(impl, "_multiply", side_effect=multiply_wrapper),
            patch.object(impl, "_subtract", side_effect=subtract_wrapper),
            patch.object(impl, "_divide", side_effect=divide_wrapper),
            patch.object(impl, "_pool", side_effect=pool_wrapper),
        ]
        if fault == "pooled-bf16-bypass":
            recorded = {}

            def pool_recording(*args, **options):
                pooled, norm_input = real_pool(*args, **options)
                recorded["pooled"] = pooled
                return pooled, norm_input

            def rms_wrapper(norm_input, weight):
                return _wrong_rms_on_fp32(recorded["pooled"], weight)

            patchers[4] = patch.object(impl, "_pool",
                                       side_effect=pool_recording)
            patchers.append(patch.object(impl, "rms_norm",
                                         side_effect=rms_wrapper))
        return patchers

    def test_completed_faults_match_independent_faulty_baseline(self):
        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        current = run(INPUT0, 0, first, configuration).state
        standard = (INPUT1, 1, current, configuration, DIM, HEAD_DIM)
        cases = {
            "projection-bf16": standard,
            "product-bf16": standard,
            "reverse-projection": self.order_fixture(),
            "probability-bf16": standard,
            "pooled-bf16-bypass": standard,
            "slot-swap": standard,
            "channel-shift": standard,
            "omit-max": self.negative_tail(),
            "single-slot-denominator": self.negative_tail(),
        }
        for fault, (input_bits, position, current_state, config, dim,
                    head_dim) in cases.items():
            with self.subTest(fault=fault):
                correct = wanted(input_bits, position, current_state, config,
                                 dim=dim, head_dim=head_dim)
                faulty = wanted(input_bits, position, current_state, config,
                                fault=fault, dim=dim, head_dim=head_dim)
                patchers = self.patchers(fault)
                try:
                    for patcher in patchers:
                        patcher.start()
                    actual = run(input_bits, position, current_state, config,
                                 observe=True, dim=dim, head_dim=head_dim)
                finally:
                    for patcher in reversed(patchers):
                        patcher.stop()
                assert_trace(self, actual, faulty)
                fields = ("kv_projected_bits", "score_projected_bits",
                          "pooled_bits", "norm_input_bf16")
                actual_fields = tuple(getattr(actual, name) for name in fields)
                correct_fields = tuple(correct[name] for name in fields)
                self.assertTrue(
                    actual_fields != correct_fields or
                    actual.output.latent_bf16 != correct["latent_bf16"], fault)

    def test_negative_tail_and_order_baselines_actually_differ(self):
        tail = self.negative_tail()
        input_bits, position, current, configuration, dim, head_dim = tail
        correct = wanted(input_bits, position, current, configuration,
                         dim=dim, head_dim=head_dim)
        for fault in ("omit-max", "single-slot-denominator"):
            faulty = wanted(input_bits, position, current, configuration,
                            fault=fault, dim=dim, head_dim=head_dim)
            with self.subTest(fixture="tail", fault=fault):
                self.assertNotEqual(faulty["pooled_bits"], correct["pooled_bits"])
        order = self.order_fixture()
        input_bits, position, current, configuration, dim, head_dim = order
        correct = wanted(input_bits, position, current, configuration,
                         dim=dim, head_dim=head_dim)
        faulty = wanted(input_bits, position, current, configuration,
                        fault="reverse-projection", dim=dim, head_dim=head_dim)
        with self.subTest(fixture="order", fault="reverse-projection"):
            self.assertNotEqual(faulty["kv_projected_bits"],
                                correct["kv_projected_bits"])


class NumericCallBeforePrecheck(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class PayloadAccessBeforeMetadataError(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("payload read before metadata")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload read before metadata")


class PrecheckAndSnapshotTests(unittest.TestCase):
    @staticmethod
    def numeric_guards():
        names = ("_project", "_pool", "_multiply", "_sum", "_subtract",
                 "_divide", "_maximum", "exp_bits", "fp32_bits_to_bf16",
                 "rms_norm")
        return [patch.object(impl, name,
                             side_effect=NumericCallBeforePrecheck(name))
                for name in names]

    def call_disabled(self, input_bits, position, current, configuration,
                      error, *, dim=DIM, head_dim=HEAD_DIM):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            with self.assertRaises(error):
                run(input_bits, position, current, configuration,
                    dim=dim, head_dim=head_dim)
            with self.assertRaises(error):
                run(input_bits, position, current, configuration, observe=True,
                    dim=dim, head_dim=head_dim)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_types_shapes_encodings_and_positions_precede_numeric(self):
        good = params()
        initial = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        bad_type = object()
        two_d = memoryview(bytearray(2 * DIM)).cast("H", shape=(DIM, 1))
        two_d_pending = memoryview(bytearray(4 * HEAD_DIM)).cast(
            "I", shape=(1, HEAD_DIM))
        cases = (
            ("input-type", (bad_type, 0, initial, good), TypeError, DIM, HEAD_DIM),
            ("input-2d", (two_d, 0, initial, good), TypeError, DIM, HEAD_DIM),
            ("input-length", (INPUT0[:-1], 0, initial, good), ValueError,
             DIM, HEAD_DIM),
            ("input-bool", (INPUT0[:-1] + (True,), 0, initial, good),
             TypeError, DIM, HEAD_DIM),
            ("input-nonfinite", (INPUT0[:-1] + (INF16,), 0, initial, good),
             ValueError, DIM, HEAD_DIM),
            ("input-encoding", (INPUT0[:-1] + (0x10000,), 0, initial, good),
             ValueError, DIM, HEAD_DIM),
            ("wkv-type", (INPUT0, 0,
                          state(0, zeros(HEAD_DIM), zeros(HEAD_DIM)),
                          params(bad_type, WGATE, NORM)), TypeError,
             DIM, HEAD_DIM),
            ("wkv-length", (INPUT0, 0, initial,
                            params(WKV[:-1], WGATE, NORM)), ValueError,
             DIM, HEAD_DIM),
            ("wkv-bool", (INPUT0, 0, initial,
                          params(WKV[:-1] + (True,), WGATE, NORM)), TypeError,
             DIM, HEAD_DIM),
            ("wkv-nonfinite", (INPUT0, 0, initial,
                               params(WKV[:-1] + (INF16,), WGATE, NORM)),
             ValueError, DIM, HEAD_DIM),
            ("wgate-length", (INPUT0, 0, initial,
                              params(WKV, WGATE[:-1], NORM)), ValueError,
             DIM, HEAD_DIM),
            ("norm-length", (INPUT0, 0, initial,
                             params(WKV, WGATE, NORM[:-1])), ValueError,
             DIM, HEAD_DIM),
            ("norm-nonfinite", (INPUT0, 0, initial,
                                params(WKV, WGATE, NORM[:-1] + (NAN16,))),
             ValueError, DIM, HEAD_DIM),
            ("norm-bool", (INPUT0, 0, initial,
                           params(WKV, WGATE, NORM[:-1] + (True,))), TypeError,
             DIM, HEAD_DIM),
            ("pending-kv-2d", (INPUT0, 0,
                               state(0, two_d_pending, zeros(HEAD_DIM)), good),
             TypeError, DIM, HEAD_DIM),
            ("pending-kv-length", (INPUT0, 0,
                                   state(0, zeros(HEAD_DIM - 1),
                                         zeros(HEAD_DIM)), good), ValueError,
             DIM, HEAD_DIM),
            ("pending-kv-bool", (INPUT0, 0,
                                 state(0, (True,) + zeros(HEAD_DIM - 1),
                                       zeros(HEAD_DIM)), good), TypeError,
             DIM, HEAD_DIM),
            ("pending-kv-nonfinite", (INPUT0, 0,
                                      state(0, (INF32,) + zeros(HEAD_DIM - 1),
                                            zeros(HEAD_DIM)), good), ValueError,
             DIM, HEAD_DIM),
            ("pending-score-length", (INPUT0, 0,
                                      state(0, zeros(HEAD_DIM),
                                            zeros(HEAD_DIM - 1)), good),
             ValueError, DIM, HEAD_DIM),
            ("pending-score-bool", (INPUT0, 0,
                                    state(0, zeros(HEAD_DIM),
                                          (True,) + zeros(HEAD_DIM - 1)),
                                    good), TypeError, DIM, HEAD_DIM),
            ("pending-score-nan", (INPUT0, 0,
                                   state(0, zeros(HEAD_DIM),
                                         (NAN32,) + zeros(HEAD_DIM - 1)),
                                   good), ValueError, DIM, HEAD_DIM),
            ("even-negative-zero", (INPUT0, 0,
                                    state(0, (0x80000000,) + zeros(HEAD_DIM - 1),
                                          zeros(HEAD_DIM)), good), ValueError,
             DIM, HEAD_DIM),
            ("even-subnormal", (INPUT0, 0,
                                state(0, (0x00000001,) + zeros(HEAD_DIM - 1),
                                      zeros(HEAD_DIM)), good), ValueError,
             DIM, HEAD_DIM),
            ("even-score-residue", (INPUT0, 0,
                                    state(0, zeros(HEAD_DIM),
                                          (0x00000001,) + zeros(HEAD_DIM - 1)),
                                    good), ValueError, DIM, HEAD_DIM),
            ("state-type", (INPUT0, 0, object(), good), TypeError, DIM, HEAD_DIM),
            ("params-type", (INPUT0, 0, initial, object()), TypeError,
             DIM, HEAD_DIM),
            ("position-bool", (INPUT0, True, initial, good), TypeError,
             DIM, HEAD_DIM),
            ("position-negative", (INPUT0, -1, initial, good), ValueError,
             DIM, HEAD_DIM),
            ("position-context", (INPUT0, impl._CONTEXT, initial, good),
             ValueError, DIM, HEAD_DIM),
            ("terminal-not-callable", (INPUT0, impl._CONTEXT,
                                       state(impl._CONTEXT, zeros(HEAD_DIM),
                                             zeros(HEAD_DIM)), good),
             ValueError, DIM, HEAD_DIM),
            ("terminal-mismatch", (INPUT0, impl._CONTEXT - 1,
                                   state(impl._CONTEXT, zeros(HEAD_DIM),
                                         zeros(HEAD_DIM)), good),
             ValueError, DIM, HEAD_DIM),
            ("position-mismatch", (INPUT0, 0,
                                   state(1, zeros(HEAD_DIM), zeros(HEAD_DIM)),
                                   good), ValueError, DIM, HEAD_DIM),
            ("next-position-range", (INPUT0, 0,
                                     state(impl._CONTEXT + 1, zeros(HEAD_DIM),
                                           zeros(HEAD_DIM)), good), ValueError,
             DIM, HEAD_DIM),
            ("dim-bool", (INPUT0, 0, initial, good), TypeError, True, HEAD_DIM),
            ("dim-zero", (INPUT0, 0, initial, good), ValueError, 0, HEAD_DIM),
            ("head-dim-bool", (INPUT0, 0, initial, good), TypeError, DIM, True),
            ("head-dim-zero", (INPUT0, 0, initial, good), ValueError, DIM, 0),
            ("head-dim-limit", (INPUT0, 0, initial, good), ValueError, DIM,
             (1 << 24) + 1),
        )
        for label, arguments, error, dim, head_dim in cases:
            with self.subTest(case=label):
                self.call_disabled(*arguments, error, dim=dim, head_dim=head_dim)

    def test_observe_and_precision_metadata_are_checked(self):
        good = params()
        initial = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        for value, error in ((1, TypeError), (None, TypeError), ("yes", TypeError)):
            with self.subTest(observe=value):
                with self.assertRaises(error):
                    impl._compressor_step(INPUT0, 0, initial, good, dim=DIM,
                                          head_dim=HEAD_DIM, observe=value)
        for value, error in ((True, TypeError), (1, ValueError), (191, ValueError),
                             (24576, ValueError)):
            with self.subTest(max_precision=value):
                with self.assertRaises(error):
                    run(INPUT0, 0, initial, good, max_precision=value)

    def test_even_phase_validates_norm_weight_and_empty_state_late(self):
        initial = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        for norm, error in ((NORM[:-1], ValueError),
                            (NORM[:-1] + (NAN16,), ValueError),
                            (NORM[:-1] + (True,), TypeError)):
            with self.subTest(norm=norm):
                self.call_disabled(INPUT0, 0, initial,
                                   params(WKV, WGATE, norm), error)

    def test_metadata_union_precedes_payload_snapshots(self):
        good = params()
        expected_pending = zeros(HEAD_DIM)
        cases = (
            ("input-before-wgate-length",
             (ExplodingPayload(DIM), 0, state(0, expected_pending,
                                              zeros(HEAD_DIM)),
              params(WKV, WGATE[:-1], NORM))),
            ("input-before-norm-length",
             (ExplodingPayload(DIM), 0, state(0, expected_pending,
                                              zeros(HEAD_DIM)),
              params(WKV, WGATE, NORM[:-1]))),
            ("input-before-state-length",
             (ExplodingPayload(DIM), 0, state(0, zeros(HEAD_DIM - 1),
                                              zeros(HEAD_DIM)), good)),
            ("input-before-position-mismatch",
             (ExplodingPayload(DIM), 0, state(1, expected_pending,
                                              zeros(HEAD_DIM)), good)),
            ("input-before-sequence-type",
             (ExplodingPayload(DIM), 0, state(0, expected_pending,
                                              zeros(HEAD_DIM)),
              params(WKV, object(), NORM))),
        )
        for label, arguments in cases:
            with self.subTest(case=label):
                with self.assertRaises((ValueError, TypeError)):
                    run(*arguments)

    @staticmethod
    def mutable_values():
        configuration_values = (
            list(WKV), list(WGATE), list(NORM),
        )
        state_values = (list(zeros(HEAD_DIM)), list(zeros(HEAD_DIM)))
        return configuration_values, state_values

    def test_full_snapshots_include_every_payload(self):
        for observe in (False, True):
            with self.subTest(observe=observe):
                configuration_values, state_values = self.mutable_values()
                configuration = impl.CompressorParams(*configuration_values)
                current = impl.CompressorState(0, *state_values)
                baseline = wanted(INPUT0, 0, current, configuration)
                sources = tuple(configuration_values) + tuple(state_values)
                before = tuple(tuple(source) for source in sources)
                real_multiply = impl._multiply
                fired = [False]

                def mutate_then_run(*args, **options):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real_multiply(*args, **options)

                with patch.object(impl, "_multiply", side_effect=mutate_then_run):
                    result = run(INPUT0, 0, current, configuration,
                                 observe=observe)
                self.assertTrue(fired[0])
                if observe:
                    assert_trace(self, result, baseline)
                else:
                    assert_output(self, result, baseline)
                self.assertNotEqual(tuple(tuple(source) for source in sources),
                                    before)

    def test_entry_resnapshots_instead_of_trusting_descriptors(self):
        configuration_values, state_values = self.mutable_values()
        configuration = impl.CompressorParams(*configuration_values)
        current = impl.CompressorState(0, *state_values)
        configuration_values[0][:] = [0x3F80] * len(configuration_values[0])
        configuration_values[1][:] = [0x0000] * len(configuration_values[1])
        baseline = wanted(INPUT0, 0, current, configuration)
        traced = run(INPUT0, 0, current, configuration, observe=True)
        assert_trace(self, traced, baseline)
        self.assertNotEqual(baseline["kv_projected_bits"],
                            wanted(INPUT0, 0, current, params())["kv_projected_bits"])

    def test_callers_unchanged_on_success_rejection_and_runtime_failure(self):
        for outcome in ("success", "rejection", "runtime"):
            with self.subTest(outcome=outcome):
                configuration_values, state_values = self.mutable_values()
                configuration = impl.CompressorParams(*configuration_values)
                current = impl.CompressorState(0, *state_values)
                if outcome == "rejection":
                    state_values[0][0] = True
                elif outcome == "runtime":
                    for source in (configuration_values[0],
                                   configuration_values[1]):
                        source[:] = [0x7F7F] * len(source)
                sources = tuple(configuration_values) + tuple(state_values)
                before = tuple(tuple(source) for source in sources)
                if outcome == "success":
                    run(INPUT0, 0, current, configuration)
                elif outcome == "rejection":
                    with self.assertRaises(TypeError):
                        run(INPUT0, 0, current, configuration)
                else:
                    with self.assertRaises(ValueError):
                        run((0x7F7F,) * DIM, 0, current, configuration)
                self.assertEqual(tuple(tuple(source) for source in sources),
                                 before)


class RuntimeBoundaryTests(unittest.TestCase):
    def test_projection_product_overflow_is_rejected(self):
        for name, wkv, wgate in (
                ("kv", (0x7F7F,), (0x0000,)),
                ("score", (0x0000,), (0x7F7F,))):
            with self.subTest(stage=name):
                configuration = params(wkv, wgate, (0x3F80,))
                current = state(0, (0,), (0,))
                with patch.object(impl, "CompressorTrace",
                                  side_effect=PartialResultPublished("trace")):
                    with self.assertRaisesRegex(ValueError, "product"):
                        run((0x7F7F,), 0, current, configuration,
                            dim=1, head_dim=1)
                    with self.assertRaisesRegex(ValueError, "product"):
                        run((0x7F7F,), 0, current, configuration, observe=True,
                            dim=1, head_dim=1)

    def test_projection_prefix_overflow_is_rejected(self):
        for name, wkv, wgate in (
                ("kv", (0x7F7F, 0x7F7F), (0x0000, 0x0000)),
                ("score", (0x0000, 0x0000), (0x7F7F, 0x7F7F))):
            with self.subTest(stage=name):
                configuration = params(wkv, wgate, (0x3F80,))
                current = state(0, (0,), (0,))
                with self.assertRaisesRegex(ValueError, "prefix sum"):
                    run((0x3F80, 0x3F80), 0, current, configuration,
                        dim=2, head_dim=1)

    def test_score_difference_overflow_is_rejected(self):
        configuration = params((0x3F80,), (0x7F7F,), (0x3F80,))
        first = state(0, (0,), (0,))
        pending = run((0x3F80,), 0, first, configuration, dim=1, head_dim=1).state
        self.assertEqual(pending.pending_score_bits, (0x7F7F0000,))
        with self.assertRaisesRegex(ValueError, "score shifted"):
            run((0xBF80,), 1, pending, configuration, dim=1, head_dim=1)
        with self.assertRaisesRegex(ValueError, "score shifted"):
            run((0xBF80,), 1, pending, configuration, observe=True,
                dim=1, head_dim=1)

    def test_pooled_bf16_inf_is_rejected_by_rms_norm(self):
        configuration = params((0x7F7E,), (0x0000,), (0x3F80,))
        first = state(0, (0,), (0,))
        pending = run((0x3F81,), 0, first, configuration, dim=1, head_dim=1).state
        called = []
        real_rms = impl.rms_norm

        def counted(norm_input, weight):
            called.append(tuple(norm_input))
            return real_rms(norm_input, weight)

        with patch.object(impl, "rms_norm", side_effect=counted):
            with self.assertRaises(ValueError):
                run((0x3F81,), 1, pending, configuration, dim=1, head_dim=1)
            with self.assertRaises(ValueError):
                run((0x3F81,), 1, pending, configuration, observe=True,
                    dim=1, head_dim=1)
        self.assertEqual(called, [(0x7F80,), (0x7F80,)])

    def test_certification_exhaustion_propagates_without_a_result(self):
        configuration = params((0x3F80,), (0xBF80,), (0x3F80,))
        current = state(1, (0x3F800000,), (0x00000000,))
        with patch.object(impl, "CompressorTrace",
                          side_effect=PartialResultPublished("trace")), \
                patch.object(impl, "CompressorOutput",
                             side_effect=PartialResultPublished("output")):
            with self.assertRaises(ArithmeticError):
                run((0x3F80,), 1, current, configuration,
                    dim=1, head_dim=1, max_precision=0)
            with self.assertRaises(ArithmeticError):
                run((0x3F80,), 1, current, configuration, observe=True,
                    dim=1, head_dim=1, max_precision=0)

    def test_zero_budget_still_handles_exact_and_tail_arguments(self):
        configuration = params((0x3F80,), (0x0000,), (0x3F80,))
        for pending_score in (0x00000000,
                              mhc_expected.fp32(Fraction(-104)),
                              mhc_expected.fp32(Fraction(-110))):
            with self.subTest(pending=hex(pending_score)):
                current = state(1, (0x3F800000,), (pending_score,))
                traced = run((0x3F80,), 1, current, configuration, observe=True,
                             dim=1, head_dim=1, max_precision=0)
                assert_trace(self, traced, wanted((0x3F80,), 1, current,
                                                  configuration, dim=1, head_dim=1))
                self.assertEqual(traced.output.latent_bf16, (0x3F80,))

    def test_success_has_no_nan_and_finite_seams(self):
        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        current = run(INPUT0, 0, first, configuration).state
        traced = run(INPUT1, 1, current, configuration, observe=True)
        for name in ("kv_projected_bits", "score_projected_bits", "pooled_bits"):
            for bits in getattr(traced, name):
                self.assertLess(bits & 0x7FFFFFFF, INF32, name)
        for bits in traced.output.latent_bf16:
            self.assertFalse((bits & 0x7F80) == 0x7F80 and (bits & 0x7F),
                             "latent contains NaN")
        self.assertEqual(traced.output.latent_bf16,
                         wanted(INPUT1, 1, current, configuration)["latent_bf16"])


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._DIM, 5120)
        self.assertEqual(impl._HEAD_DIM, 512)
        self.assertEqual(impl._CONTEXT, 1_048_576)
        self.assertEqual(impl._RATIO, 2)

    def test_public_wrappers_select_the_model_shape(self):
        sentinel = object()
        input_bits, position = object(), object()
        current, configuration = object(), object()
        with patch.object(impl, "_compressor_step", return_value=sentinel) as core:
            self.assertIs(impl.compressor_step(input_bits, position, current,
                                               configuration), sentinel)
            core.assert_called_once_with(
                input_bits, position, current, configuration,
                dim=impl._DIM, head_dim=impl._HEAD_DIM, observe=False)
            core.reset_mock()
            self.assertIs(impl.trace_compressor_step(input_bits, position,
                                                     current, configuration),
                          sentinel)
            core.assert_called_once_with(
                input_bits, position, current, configuration,
                dim=impl._DIM, head_dim=impl._HEAD_DIM, observe=True)

    def test_one_public_full_model_step_is_real_arithmetic(self):
        """Zero payloads still traverse every product and prefix add once."""
        length = impl._HEAD_DIM * impl._DIM
        configuration = impl.CompressorParams(
            array("H", [0]) * length,
            array("H", [0]) * length,
            array("H", [1]) * impl._HEAD_DIM,
        )
        input_bits = array("H", [0]) * impl._DIM
        current = impl.CompressorState(0, (0,) * impl._HEAD_DIM,
                                       (0,) * impl._HEAD_DIM)
        before = (bytes(input_bits), bytes(configuration.wkv_weight_bf16))
        result = impl.compressor_step(input_bits, 0, current, configuration)
        self.assertIsInstance(result, impl.CompressorOutput)
        self.assertEqual(result.state.next_position, 1)
        self.assertEqual(result.state.pending_kv_bits,
                         (0,) * impl._HEAD_DIM)
        self.assertEqual(result.state.pending_score_bits,
                         (0,) * impl._HEAD_DIM)
        self.assertIsNone(result.latent_bf16)
        self.assertEqual((bytes(input_bits), bytes(configuration.wkv_weight_bf16)),
                         before)


class EnvironmentTests(unittest.TestCase):
    """Python promise only: control bits, existing sticky, Decimal isolation."""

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
                context.capitals, context.clamp, dict(context.traps),
                dict(context.flags))

    @staticmethod
    def subnormal_args():
        state_value = state(1, (0x00000000,), (0x00000000,))
        configuration = params((0x7F00,), (0xC2CE,), (0x3F80,))
        return (0x3F80,), 1, state_value, configuration

    def test_import_does_not_initialize_accelerators(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_rounding_denormals_sticky_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        configuration = params()
        first = state(0, zeros(HEAD_DIM), zeros(HEAD_DIM))
        current = run(INPUT0, 0, first, configuration).state
        reference_ordinary = run(INPUT1, 1, current, configuration)
        reference_trace = run(INPUT1, 1, current, configuration, observe=True)
        reference_fields = tuple(getattr(reference_trace, name)
                                 for name in expected.TRACE_FIELDS)
        tail = WiringFaultTests.negative_tail()
        reject = state(0, (0x80000000,) + zeros(HEAD_DIM - 1), zeros(HEAD_DIM))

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
                for rounding in (0x0000, 0x4000):
                    for denormals in (0x0000, 0x8000, 0x0040, 0x8040):
                        for sticky in (0, 0x3F):
                            detail = (rounding, denormals, sticky)
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | rounding | denormals | sticky
                            setting.control = ((setting.control & ~0xC00) |
                                               ((rounding >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((*detail, "set failed"))
                                continue
                            before = self.Fenv()
                            library.fegetenv(ctypes.byref(before))
                            decimal_before = self.decimal_state(context)
                            try:
                                ordinary = run(INPUT1, 1, current, configuration)
                                traced = run(INPUT1, 1, current, configuration,
                                             observe=True)
                                with self.assertRaises(ValueError):
                                    run(INPUT0, 0, reject, configuration)
                                with self.assertRaises(ValueError):
                                    run((0x7F7F,) * DIM, 0,
                                        state(0, zeros(HEAD_DIM),
                                              zeros(HEAD_DIM)),
                                        params((0x7F7F,) * (HEAD_DIM * DIM),
                                               (0x7F7F,) * (HEAD_DIM * DIM),
                                               NORM))
                                with self.assertRaises(ArithmeticError):
                                    run(tail[0], tail[1], tail[2], tail[3],
                                        dim=1, head_dim=1, max_precision=0)
                                outcome = ("ok", ordinary, traced)
                            except Exception as error:  # noqa: BLE001
                                outcome = ("error", type(error).__name__, None)
                            after = self.Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if (after.mxcsr & ~0x3F, after.control) != \
                                    (before.mxcsr & ~0x3F, before.control):
                                failures.append((*detail, "control changed"))
                            if (after.mxcsr & sticky) != sticky or \
                                    (after.status & sticky) != sticky:
                                failures.append((*detail, "sticky cleared"))
                            if self.decimal_state(context) != decimal_before:
                                failures.append((*detail, "Decimal changed"))
                            if outcome[0] != "ok":
                                failures.append((*detail, outcome))
                            elif outcome[1] != reference_ordinary or tuple(
                                    getattr(outcome[2], name)
                                    for name in expected.TRACE_FIELDS
                            ) != reference_fields:
                                failures.append((*detail, "environment changed output"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))

    def test_daz_and_ftz_do_not_flush_the_subnormal_probability(self):
        input_bits, position, current, configuration = self.subnormal_args()
        expected_result = wanted(input_bits, position, current, configuration,
                                 dim=1, head_dim=1)
        self.assertNotEqual(expected_result["pooled_bits"][0], 0)
        self.assertEqual(expected_result["latent_bf16"], (0x3F80,))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        baseline = None
        try:
            for mode in (0x0000, 0x0040, 0x8000, 0x8040):
                setting = self.Fenv.from_buffer_copy(bytes(saved))
                setting.mxcsr = 0x1F80 | mode
                setting.control = (setting.control & ~0xC00) | 0x3F
                self.assertEqual(library.fesetenv(ctypes.byref(setting)), 0)
                traced = run(input_bits, position, current, configuration,
                             observe=True, dim=1, head_dim=1)
                fields = tuple(getattr(traced, name)
                               for name in expected.TRACE_FIELDS)
                with self.subTest(daz=bool(mode & 0x0040),
                                  ftz=bool(mode & 0x8000)):
                    assert_trace(self, traced, expected_result)
                    if baseline is None:
                        baseline = fields
                    else:
                        self.assertEqual(fields, baseline)
        finally:
            self.assertEqual(library.fesetenv(ctypes.byref(saved)), 0)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_real_no_match_is_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "combination", "--case", "__p0049_no_such_case__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_shared_runner_returns_nonzero_for_error_and_skip(self):
        class ErrorCase(unittest.TestCase):
            def runTest(self):
                raise RuntimeError("P0049 error control")

        class SkipCase(unittest.TestCase):
            def runTest(self):
                self.skipTest("P0049 skip control")

        for case, expected_code in ((ErrorCase(), 1), (SkipCase(), 1)):
            with self.subTest(case=type(case).__name__):
                suite = unittest.TestSuite([case])
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    self.assertEqual(run_suite(suite), expected_code)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, PrecheckAndSnapshotTests,
            RuntimeBoundaryTests, PublicRoutingTests, EnvironmentTests,
            HarnessTests),
    "combination": (CombinationTests, WiringFaultTests),
    "contract": (PrecheckAndSnapshotTests, RuntimeBoundaryTests,
                 PublicRoutingTests, HarnessTests),
    "environment": (EnvironmentTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def run_suite(suite):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0049 Compressor Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(case)
        for case in SUITES[arguments.suite])
    if arguments.case:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(text in test.id() for text in arguments.case))
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    return run_suite(suite)


if __name__ == "__main__":
    sys.exit(main())
