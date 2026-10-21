#!/usr/bin/env python3
"""P0039 attention output-projection composition reference acceptance.

Small private model-like shapes exercise the real composition core. Expectations
combine the independently checked grouped-BF16 arithmetic model with the already
accepted activation-quantization and FP8-dot expectations; they never ask the new
composition wrapper to calculate its own truth.

Entry points:
    python3 tests/core/test_attention_output_projection.py
    python3 tests/core/test_attention_output_projection.py --suite combination
    python3 tests/core/test_attention_output_projection.py --suite contract
    python3 tests/core/test_attention_output_projection.py --suite environment
    python3 tests/core/test_attention_output_projection.py --case <substring>
"""

import argparse
import contextlib
import ctypes
import dataclasses
import io
import platform
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import mhc_expected  # noqa: E402
import test_act_quant as quant_expected  # noqa: E402
import test_formats as fmt  # noqa: E402
import test_fp8_compute as dot_expected  # noqa: E402
import ref.fp8_linear as linear_module  # noqa: E402
from ref import attention_output_projection as impl  # noqa: E402

MARKER = "P0039_ATTENTION_OUTPUT_PROJECTION_CASES"
MODEL_SHAPE = (64, 512, 8, 1024, 5120)
SHAPE = (4, 32, 2, 32, 64)
ENV_SHAPE = (2, 32, 2, 16, 32)
A, L, G, R, D = SHAPE
K = A * L // G
M = G * R
INF16 = 0x7F80
NAN16 = 0x7FC1
INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
WEIGHT_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                  0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
FP8_CODES = (0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
             0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0)


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)] for index in range(length))


def grouped_matrix(g, n, k, seed=0):
    weights = tuple(
        WEIGHT_ANCHORS[(group * 7 + row * 5 + column * 3 + column // 9 + seed)
                       % len(WEIGHT_ANCHORS)]
        for group in range(g) for row in range(n) for column in range(k)
    )
    return impl.Bf16GroupedMatrix(g, n, k, weights)


def fp8_matrix(n, k, seed=0, scale_base=0x79):
    weights = tuple(
        FP8_CODES[(row * 5 + column * 3 + column // 11 + seed) % len(FP8_CODES)]
        for row in range(n) for column in range(k)
    )
    scales = tuple(
        scale_base + (row_band * 3 + block + seed) % 5
        for row_band in range(n // 32) for block in range(k // 32)
    )
    return impl.FP8Matrix(n, k, weights, scales)


def fixture(shape=SHAPE, *, mutable=False):
    heads, head_dim, groups, rank, hidden = shape
    width = heads * head_dim // groups
    middle = groups * rank
    values = [
        sequence(groups * width, INPUT_ANCHORS),
        grouped_matrix(groups, rank, width, 2),
        fp8_matrix(hidden, middle, 3),
    ]
    if mutable:
        values[0] = list(values[0])
        values[1] = dataclasses.replace(values[1], weight_bf16=list(values[1].weight_bf16))
        values[2] = dataclasses.replace(
            values[2], w_codes=list(values[2].w_codes), scale_b=list(values[2].scale_b)
        )
    return tuple(values)


def expected_quant(bits):
    _, codes, scales = quant_expected.expected_trace(tuple(bits))
    return codes, scales


def expected_linear_codes(codes, scales, matrix):
    stride = matrix.k // 32
    output = []
    for row in range(matrix.n):
        start = row * matrix.k
        scale_start = (row // 32) * stride
        _, _, bf16 = dot_expected.expected_trace(
            codes,
            tuple(matrix.w_codes[start:start + matrix.k]),
            scales,
            tuple(matrix.scale_b[scale_start:scale_start + stride]),
        )
        output.append(bf16)
    return tuple(output)


def expected_linear(bits, matrix):
    codes, scales = expected_quant(bits)
    return codes, scales, expected_linear_codes(codes, scales, matrix)


def stages(input_bf16, wo_a, wo_b, *, grouped_fault=None, middle_override=None,
           codes_override=None, wo_b_override=None):
    middle, accumulators = grouped_expected.expected_grouped(
        tuple(input_bf16), wo_a.g, wo_a.n, wo_a.k, tuple(wo_a.weight_bf16), grouped_fault
    )
    if middle_override is not None:
        middle = tuple(middle_override)
    if codes_override is None:
        codes, scales = expected_quant(middle)
    else:
        codes, scales = codes_override
    selected = wo_b if wo_b_override is None else wo_b_override
    output = expected_linear_codes(codes, scales, selected)
    return {
        "output_bf16": output,
        "wo_a_accumulator_bits": accumulators,
        "wo_a_bf16": middle,
        "wo_b_codes": codes,
        "wo_b_scales": scales,
    }


_BASELINE = None
_ENV_BASELINE = None


def baseline():
    global _BASELINE
    if _BASELINE is None:
        args = fixture()
        _BASELINE = args, stages(*args)
    return _BASELINE


def environment_baseline():
    global _ENV_BASELINE
    if _ENV_BASELINE is None:
        args = fixture(ENV_SHAPE)
        _ENV_BASELINE = args, stages(*args)
    return _ENV_BASELINE


def assert_trace(test, actual, expected):
    test.assertIsInstance(actual, impl.AttentionOutputProjectionTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        ("output_bf16", "wo_a_accumulator_bits", "wo_a_bf16",
         "wo_b_codes", "wo_b_scales"),
    )
    for name in ("output_bf16", "wo_a_accumulator_bits", "wo_a_bf16",
                 "wo_b_codes", "wo_b_scales"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), expected[name], name)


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
        raise PayloadAccessBeforeMetadataError("payload read before metadata union completed")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload read before metadata union completed")


class ReadBomb(Sequence):
    """A metadata-valid sequence that fails if length or payload is inspected."""

    def __len__(self):
        raise PayloadAccessBeforeMetadataError("earlier material length was read")

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("earlier material payload was read")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("earlier material payload was read")


class CombinationTests(unittest.TestCase):
    def test_real_components_match_independent_non_square_multi_group_expectation(self):
        args, expected = baseline()
        ordinary = impl._evaluate(*args, observe=False, shape=SHAPE)
        traced = impl._evaluate(*args, observe=True, shape=SHAPE)
        self.assertEqual(ordinary, expected["output_bf16"])
        assert_trace(self, traced, expected)
        self.assertEqual(traced.output_bf16, ordinary)
        self.assertEqual(len(ordinary), D)
        self.assertEqual(len(traced.wo_a_bf16), M)
        self.assertEqual(len(traced.wo_a_accumulator_bits), M)
        self.assertEqual(len(traced.wo_b_codes), M)
        self.assertEqual(len(traced.wo_b_scales), M // 32)
        first_group = traced.wo_a_bf16[:R]
        second_group = traced.wo_a_bf16[R:]
        self.assertNotEqual(first_group, second_group)
        self.assertNotEqual(first_group[0], first_group[-1])
        self.assertNotEqual(second_group[0], second_group[-1])
        self.assertGreater(len(set(args[2].scale_b)), 1)

    def test_trace_is_frozen_and_ordinary_trace_use_one_shared_core(self):
        args, expected = baseline()
        traced = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_trace(self, traced, expected)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.output_bf16 = ()

        sentinel = object()
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            with patch.object(impl, "_MODEL_SHAPE", SHAPE):
                self.assertIs(impl.attention_output_projection(*args), sentinel)
                self.assertFalse(core.call_args.kwargs["observe"])
                self.assertIs(impl.trace_attention_output_projection(*args), sentinel)
                self.assertTrue(core.call_args.kwargs["observe"])

    def test_actual_grouped_bf16_result_is_quantized_once_for_cross_group_wo_b(self):
        args, expected = baseline()
        real_quant = linear_module.act_quant
        for observe in (False, True):
            with self.subTest(observe=observe):
                calls = []

                def spy(values):
                    calls.append(tuple(values))
                    return real_quant(values)

                with patch.object(linear_module, "act_quant", side_effect=spy):
                    result = impl._evaluate(*args, observe=observe, shape=SHAPE)
                self.assertEqual(calls, [expected["wo_a_bf16"]])
                output = result.output_bf16 if observe else result
                self.assertEqual(output, expected["output_bf16"])
                self.assertEqual(len(calls[0]), M)
                self.assertNotEqual(calls[0][:R], calls[0][R:])

    def test_public_full_model_shape_uses_controlled_wiring_probe(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        sentinels = tuple(object() for _ in range(3))
        inputs = SimpleNamespace(name="inputs")
        grouped = SimpleNamespace(name="wo_a")
        fp8 = SimpleNamespace(name="wo_b")
        middle = tuple(0x3F80 + index % 3 for index in range(8192))
        accumulators = tuple(0x3F800000 + index % 3 for index in range(8192))
        output = tuple(0x3E80 + index % 5 for index in range(5120))
        codes = tuple(index % 0x7F for index in range(8192))
        scales = (0x7F,) * (8192 // 32)

        def prepare(*values, shape):
            self.assertEqual(values, sentinels)
            self.assertEqual(shape, MODEL_SHAPE)
            return inputs, grouped, fp8

        first = SimpleNamespace(output_bf16=middle, accumulator_bits=accumulators)
        second = SimpleNamespace(output_bf16=output, input_codes=codes, input_scales=scales)
        for entry, observe in ((impl.attention_output_projection, False),
                               (impl.trace_attention_output_projection, True)):
            with self.subTest(observe=observe):
                with patch.object(impl, "_prepare", side_effect=prepare), \
                     patch.object(impl, "_evaluate_grouped", return_value=first) as grouped_call, \
                     patch.object(impl, "fp8_linear", return_value=output) as ordinary_call, \
                     patch.object(impl, "trace_fp8_linear", return_value=second) as trace_call:
                    result = entry(*sentinels)
                grouped_call.assert_called_once_with(inputs, grouped)
                selected = trace_call if observe else ordinary_call
                selected.assert_called_once_with(middle, fp8)
                (ordinary_call if observe else trace_call).assert_not_called()
                if observe:
                    self.assertEqual(result.output_bf16, output)
                    self.assertEqual(result.wo_a_accumulator_bits, accumulators)
                    self.assertEqual(result.wo_a_bf16, middle)
                    self.assertEqual(result.wo_b_codes, codes)
                    self.assertEqual(result.wo_b_scales, scales)
                else:
                    self.assertEqual(result, output)


class WiringSensitivityTests(unittest.TestCase):
    @staticmethod
    def wrong_scale_matrix(matrix):
        scales = tuple(matrix.scale_b[1:]) + tuple(matrix.scale_b[:1])
        return dataclasses.replace(matrix, scale_b=scales)

    @staticmethod
    def quantize_fp32_without_bf16(accumulator_bits):
        codes, scales = [], []
        for start in range(0, len(accumulator_bits), 32):
            block = accumulator_bits[start:start + 32]
            maximum = max(bits & 0x7FFFFFFF for bits in block)
            bounded = max(maximum, quant_expected.FL32_1E_4_BITS)
            product = mhc_expected.mul_bits(bounded, quant_expected.FL32_1_448_BITS)
            exponent = quant_expected.ceil_log2(mhc_expected.value(product))
            scales.append(exponent + 127)
            for bits in block:
                quotient = mhc_expected.fp32(
                    mhc_expected.value(bits) / fmt.power2(exponent),
                    negative_zero=bits == 0x80000000,
                )
                clamped = (quotient & 0x80000000) | min(
                    quotient & 0x7FFFFFFF, quant_expected.CLAMP_LIMIT_BITS
                )
                codes.append(quant_expected.encode_e4m3_from_bits(clamped))
        return tuple(codes), tuple(scales)

    def test_wrong_wirings_complete_and_have_real_stage_or_output_differences(self):
        args, correct = baseline()
        input_bf16, wo_a, wo_b = args
        actual = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_trace(self, actual, correct)

        swapped = stages(*args, grouped_fault="swap-input-groups")
        wrong_middle = correct["wo_a_bf16"][R:] + correct["wo_a_bf16"][:R]
        middle_case = stages(*args, middle_override=wrong_middle)
        no_bf16_codes = self.quantize_fp32_without_bf16(correct["wo_a_accumulator_bits"])
        no_bf16 = stages(*args, codes_override=no_bf16_codes)
        wrong_scale_matrix = self.wrong_scale_matrix(wo_b)
        wrong_scale = stages(input_bf16, wo_a, wrong_scale_matrix)

        self.assertNotEqual(swapped["wo_a_bf16"], correct["wo_a_bf16"])
        self.assertNotEqual(swapped["output_bf16"], correct["output_bf16"])
        self.assertNotEqual(middle_case["wo_b_codes"], correct["wo_b_codes"])
        self.assertNotEqual(middle_case["output_bf16"], correct["output_bf16"])
        self.assertNotEqual(no_bf16_codes,
                            (correct["wo_b_codes"], correct["wo_b_scales"]))
        self.assertNotEqual(no_bf16["output_bf16"], correct["output_bf16"])
        self.assertNotEqual(wrong_scale["output_bf16"], correct["output_bf16"])

        original_grouped = impl._evaluate_grouped
        with patch.object(impl, "_evaluate_grouped", side_effect=lambda inputs, matrix: dataclasses.replace(
                original_grouped(inputs, matrix), output_bf16=swapped["wo_a_bf16"])):
            faulty = impl._evaluate(*args, observe=True, shape=SHAPE)
        self.assertEqual(faulty.wo_a_bf16, swapped["wo_a_bf16"])
        self.assertEqual(faulty.output_bf16, swapped["output_bf16"])

        with patch.object(impl, "_evaluate_grouped", side_effect=lambda inputs, matrix: dataclasses.replace(
                original_grouped(inputs, matrix), output_bf16=wrong_middle)):
            faulty = impl._evaluate(*args, observe=True, shape=SHAPE)
        self.assertEqual(faulty.wo_b_codes, middle_case["wo_b_codes"])
        self.assertEqual(faulty.output_bf16, middle_case["output_bf16"])

        real_quant = linear_module.act_quant
        with patch.object(linear_module, "act_quant", side_effect=lambda values: (
                no_bf16_codes if tuple(values) == correct["wo_a_bf16"] else real_quant(values))):
            faulty = impl._evaluate(*args, observe=True, shape=SHAPE)
        self.assertEqual((faulty.wo_b_codes, faulty.wo_b_scales), no_bf16_codes)
        self.assertEqual(faulty.output_bf16, no_bf16["output_bf16"])

        faulty = impl._evaluate(input_bf16, wo_a, wrong_scale_matrix,
                                observe=True, shape=SHAPE)
        self.assertEqual(faulty.output_bf16, wrong_scale["output_bf16"])


class PrecheckAndSnapshotTests(unittest.TestCase):
    @staticmethod
    def disabled_numeric():
        return (
            patch.object(impl, "_evaluate_grouped",
                         side_effect=NumericCallBeforePrecheck("grouped numeric work")),
            patch.object(impl, "fp8_linear",
                         side_effect=NumericCallBeforePrecheck("fp8 numeric work")),
            patch.object(impl, "trace_fp8_linear",
                         side_effect=NumericCallBeforePrecheck("fp8 trace work")),
        )

    def assert_precheck_rejects(self, values, error=ValueError, shape=SHAPE):
        guards = self.disabled_numeric()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        impl._evaluate(*values, observe=observe, shape=shape)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_all_external_metadata_precedes_any_payload_access(self):
        input_bf16, wo_a, wo_b = baseline()[0]
        cases = (
            (ExplodingPayload(len(input_bf16)), wo_a,
             dataclasses.replace(wo_b, scale_b=wo_b.scale_b[:-1])),
            (input_bf16,
             dataclasses.replace(wo_a, weight_bf16=ExplodingPayload(len(wo_a.weight_bf16))),
             dataclasses.replace(wo_b, w_codes=wo_b.w_codes[:-1])),
            (input_bf16, dataclasses.replace(wo_a, weight_bf16=wo_a.weight_bf16[:-1]),
             dataclasses.replace(wo_b, w_codes=ExplodingPayload(len(wo_b.w_codes)))),
        )
        for values in cases:
            self.assert_precheck_rejects(values)

    def test_fp8_sequence_types_reject_before_any_length_or_payload_access(self):
        _, wo_a, wo_b = baseline()[0]
        multidimensional = memoryview(bytearray(4)).cast("B", shape=(2, 2))
        invalid = (
            ("dict", {index: 0 for index in range(4)}),
            ("set", {0, 1, 2, 3}),
            ("nonsequence", object()),
            ("multidimensional-memoryview", multidimensional),
        )
        for field in ("w_codes", "scale_b"):
            for label, bad in invalid:
                with self.subTest(field=field, value=label):
                    guarded_wo_a = dataclasses.replace(wo_a, weight_bf16=ReadBomb())
                    if field == "w_codes":
                        guarded_wo_b = dataclasses.replace(wo_b, w_codes=bad)
                    else:
                        guarded_wo_b = dataclasses.replace(
                            wo_b, w_codes=ReadBomb(), scale_b=bad
                        )
                    self.assert_precheck_rejects(
                        (ReadBomb(), guarded_wo_a, guarded_wo_b), TypeError
                    )

        # The four-key dictionary has exactly the expected E8M0 payload length;
        # accepting its keys as an encoded tuple would violate the sequence contract.
        self.assertEqual(len(wo_b.scale_b), 4)
        exact_length_dict = {index: wo_b.scale_b[index] for index in range(4)}
        self.assert_precheck_rejects(
            (ReadBomb(), dataclasses.replace(wo_a, weight_bf16=ReadBomb()),
             dataclasses.replace(wo_b, w_codes=ReadBomb(), scale_b=exact_length_dict)),
            TypeError,
        )

    def test_types_shapes_widths_and_late_matrix_content_reject_before_numeric_work(self):
        input_bf16, wo_a, wo_b = baseline()[0]
        cases = (
            ((5, wo_a, wo_b), TypeError),
            ((input_bf16[:-1], wo_a, wo_b), ValueError),
            ((input_bf16[:-1] + (True,), wo_a, wo_b), TypeError),
            ((input_bf16[:-1] + (1 << 16,), wo_a, wo_b), ValueError),
            ((input_bf16[:-1] + (INF16,), wo_a, wo_b), ValueError),
            ((input_bf16, object(), wo_b), TypeError),
            ((input_bf16, dataclasses.replace(wo_a, g=G + 1), wo_b), ValueError),
            ((input_bf16, dataclasses.replace(wo_a, weight_bf16=
                wo_a.weight_bf16[:-1] + (NAN16,)), wo_b), ValueError),
            ((input_bf16, wo_a, object()), TypeError),
            ((input_bf16, wo_a, dataclasses.replace(wo_b, n=D + 32)), ValueError),
            ((input_bf16, wo_a, dataclasses.replace(
                wo_b, w_codes=wo_b.w_codes[:-1] + (0x7F,))), ValueError),
            ((input_bf16, wo_a, dataclasses.replace(
                wo_b, scale_b=wo_b.scale_b[:-1] + (0xFF,))), ValueError),
            ((input_bf16, wo_a, dataclasses.replace(
                wo_b, scale_b=wo_b.scale_b[:-1] + (True,))), TypeError),
        )
        for values, error in cases:
            with self.subTest(error=error.__name__):
                self.assert_precheck_rejects(values, error)

    def test_private_shape_validation_precedes_numeric_work(self):
        args = baseline()[0]
        cases = (
            ((4, 32, 2, 32), ValueError),
            ((4, 32, 2, 32, 64, 1), ValueError),
            ((True, 32, 2, 32, 64), TypeError),
            ((4, 31, 3, 32, 64), ValueError),
            ((4, 32, 2, 31, 64), ValueError),
            ((4, 32, 2, 32, 63), ValueError),
        )
        for shape, error in cases:
            with self.subTest(shape=shape):
                self.assert_precheck_rejects(args, error, shape)

    def test_complete_snapshots_cover_both_stages_and_callers_are_not_mutated(self):
        _, expected = baseline()
        for observe in (False, True):
            values = fixture(mutable=True)
            sources = (values[0], values[1].weight_bf16,
                       values[2].w_codes, values[2].scale_b)
            before = tuple(tuple(source) for source in sources)
            original = impl._evaluate_grouped
            fired = [False]

            def mutate_after_snapshot(inputs, matrix):
                if not fired[0]:
                    fired[0] = True
                    for source in sources:
                        source[:] = [0] * len(source)
                return original(inputs, matrix)

            with patch.object(impl, "_evaluate_grouped", side_effect=mutate_after_snapshot):
                result = impl._evaluate(*values, observe=observe, shape=SHAPE)
            self.assertTrue(fired[0])
            output = result.output_bf16 if observe else result
            self.assertEqual(output, expected["output_bf16"])
            self.assertNotEqual(tuple(tuple(source) for source in sources), before)

        values = fixture(mutable=True)
        sources = (values[0], values[1].weight_bf16,
                   values[2].w_codes, values[2].scale_b)
        before = tuple(tuple(source) for source in sources)
        impl._evaluate(*values, observe=True, shape=SHAPE)
        self.assertEqual(tuple(tuple(source) for source in sources), before)


class RuntimeBoundaryTests(unittest.TestCase):
    @staticmethod
    def identity_grouped(shape=SHAPE):
        heads, head_dim, groups, rank, hidden = shape
        width = heads * head_dim // groups
        weights = []
        for group in range(groups):
            for row in range(rank):
                for column in range(width):
                    weights.append(0x3F80 if column == row % width else 0)
        return impl.Bf16GroupedMatrix(groups, rank, width, tuple(weights))

    @staticmethod
    def final_matrix(kind, n=D, k=M):
        if kind == "inf":
            row = (0x7E,) * k
        else:
            row = (0x7E,) * 32 + (0xFE,) * 32 + (0,) * (k - 64)
        return impl.FP8Matrix(
            n, k, row * n, (0xFE,) * ((n // 32) * (k // 32))
        )

    def test_actual_grouped_fp32_failure_and_bf16_inf_boundary_reject(self):
        shape = ENV_SHAPE
        heads, head_dim, groups, rank, hidden = shape
        width = heads * head_dim // groups
        middle = groups * rank
        wo_b = fp8_matrix(hidden, middle, 1)

        product_weights = (0x7F7F,) * (groups * rank * width)
        product_args = ((0x4000,) * (groups * width),
                        impl.Bf16GroupedMatrix(groups, rank, width, product_weights), wo_b)
        for observe in (False, True):
            with self.subTest(boundary="fp32-product", observe=observe):
                with self.assertRaises(ValueError):
                    impl._evaluate(*product_args, observe=observe, shape=shape)

        # A finite FP32 sum just above the largest finite BF16 rounding interval
        # becomes BF16 Inf, which the actual FP8 component then rejects.
        weights = []
        for _group in range(groups):
            for _row in range(rank):
                weights.extend((0x7F7F, 0x7B00) + (0,) * (width - 2))
        inf_args = ((0x3F80,) * (groups * width),
                    impl.Bf16GroupedMatrix(groups, rank, width, tuple(weights)), wo_b)
        grouped = impl._evaluate_grouped(
            impl._validated_input(inf_args[0], groups * width),
            impl._validate_matrix(inf_args[1]),
        )
        self.assertIn(INF16, grouped.output_bf16)
        for observe in (False, True):
            with self.subTest(boundary="middle-inf", observe=observe):
                with self.assertRaises(ValueError):
                    impl._evaluate(*inf_args, observe=observe, shape=shape)

    def test_actual_final_inf_and_nan_are_successful_results(self):
        input_bf16 = (0x3F80,) * (G * K)
        wo_a = self.identity_grouped()
        for kind in ("inf", "nan"):
            with self.subTest(kind=kind):
                wo_b = self.final_matrix(kind)
                ordinary = impl._evaluate(input_bf16, wo_a, wo_b,
                                          observe=False, shape=SHAPE)
                traced = impl._evaluate(input_bf16, wo_a, wo_b,
                                        observe=True, shape=SHAPE)
                self.assertEqual(traced.output_bf16, ordinary)
                if kind == "inf":
                    self.assertEqual(ordinary, (INF16,) * D)
                else:
                    self.assertTrue(all(dot_expected.is_nan_bf16_bits(code)
                                        for code in ordinary))

    def test_component_exceptions_propagate_without_trace_construction(self):
        args = baseline()[0]
        for observe in (False, True):
            selected = "trace_fp8_linear" if observe else "fp8_linear"
            for symbol in ("_evaluate_grouped", selected):
                error = ArithmeticError(f"{symbol} failure")
                with self.subTest(observe=observe, symbol=symbol):
                    with patch.object(impl, "AttentionOutputProjectionTrace",
                                      side_effect=AssertionError("partial trace")), \
                         patch.object(impl, symbol, side_effect=error):
                        with self.assertRaises(ArithmeticError) as caught:
                            impl._evaluate(*args, observe=observe, shape=SHAPE)
                    self.assertIs(caught.exception, error)


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    def test_complete_mxcsr_is_unchanged_on_success_and_rejection(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        args, expected = environment_baseline()
        rejected = (args[0][:-1],) + args[1:]
        heads, head_dim, groups, rank, hidden = ENV_SHAPE
        width = heads * head_dim // groups
        runtime = (
            (0x4000,) * (groups * width),
            impl.Bf16GroupedMatrix(
                groups, rank, width, (0x7F7F,) * (groups * rank * width)
            ),
            args[2],
        )
        paths = ((False, args, False), (True, args, False),
                 (False, rejected, True), (True, rejected, True),
                 (False, runtime, True), (True, runtime, True))
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for rounding in (0x0000, 0x2000, 0x4000, 0x6000):
                for denormals in (0x0000, 0x8000, 0x0040, 0x8040):
                    for sticky in (0, 0x3F):
                        for observe, values, reject in paths:
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | rounding | denormals | sticky
                            setting.control = ((setting.control & ~0xC00)
                                               | ((rounding >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((rounding, denormals, sticky, "set"))
                                continue
                            before = self.Fenv()
                            library.fegetenv(ctypes.byref(before))
                            try:
                                result = impl._evaluate(*values, observe=observe,
                                                        shape=ENV_SHAPE)
                                outcome = ("ok", result)
                            except ValueError:
                                outcome = ("reject", None)
                            after = self.Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if bytes(after) != bytes(before):
                                failures.append((rounding, denormals, sticky,
                                                 observe, reject, "environment changed"))
                            if reject:
                                if outcome[0] != "reject":
                                    failures.append((rounding, denormals, sticky,
                                                     observe, "accepted reject"))
                            elif outcome[0] != "ok":
                                failures.append((rounding, denormals, sticky,
                                                 observe, "rejected success"))
                            else:
                                output = (outcome[1].output_bf16 if observe
                                          else outcome[1])
                                if output != expected["output_bf16"]:
                                    failures.append((rounding, denormals, sticky,
                                                     observe, "numeric drift"))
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

    def test_no_match_returns_nonzero(self):
        code, output, _ = self.invoke(["--suite", "combination", "--case", "absent"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_error_and_skip_controls_return_nonzero(self):
        for control in ("error", "skip"):
            code, _, _ = self.invoke(["--control", control])
            self.assertEqual(code, 1)


SUITES = {
    "all": (CombinationTests, WiringSensitivityTests, PrecheckAndSnapshotTests,
            RuntimeBoundaryTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringSensitivityTests),
    "contract": (PrecheckAndSnapshotTests, RuntimeBoundaryTests),
    "environment": (EnvironmentTests,),
    "harness": (HarnessTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0039 attention output-projection Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0039 skip control")
                raise RuntimeError("P0039 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                                   for case in SUITES[arguments.suite])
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
