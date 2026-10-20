#!/usr/bin/env python3
"""P0038 pre-RoPE Q and shared-KV projection reference acceptance.

The suite builds every numeric expectation from the independent activation
quantization, FP8 dot and RMSNorm expectations already accepted upstream. It
never uses ref/attention_projection, ref/fp8_linear or the shared-expert private
matrix wrapper as its own truth.

Small private shapes exercise the real composition core. The public entries are
checked for their fixed model shape, full A*L Q routing and pre-numeric
rejection without allocating the dense model-sized weights.

Entry points:
    python3 tests/core/test_attention_projection.py
    python3 tests/core/test_attention_projection.py --suite combination
    python3 tests/core/test_attention_projection.py --suite contract
    python3 tests/core/test_attention_projection.py --suite environment
    python3 tests/core/test_attention_projection.py --case <name substring>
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

import mhc_expected
import test_act_quant as quant_expected
import test_fp8_compute as dot_expected
import test_formats as fmt
import ref.fp8_linear as linear_module
from ref import attention_projection as impl

MARKER = "P0038_ATTENTION_PROJECTION_CASES"
MODEL_SHAPE = (5120, 1280, 64, 512)
SHAPE = (64, 64, 2, 64)
ENV_SHAPE = (32, 32, 2, 32)
D, R, HEADS, L = SHAPE
INF16 = 0x7F80
NAN16 = 0x7FC1
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))


def bf16_of_exact(value):
    return fmt.nearest_bf16_bits(mhc_expected.fp32(value))


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)] for index in range(length))


INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)


def matrix(n, k, seed, scale_base=0x7A):
    """Deterministic row-major FP8 matrix with distinct K blocks and row bands."""
    weights = tuple(
        VALID_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for col in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return impl.FP8Matrix(n, k, weights, scales)


def fixture(*, mutable=False):
    """Return one small, non-square, multi-band projection fixture."""
    inputs = sequence(D, INPUT_ANCHORS)
    q_norm = sequence(R, NORM_ANCHORS, 2)
    kv_norm = sequence(L, NORM_ANCHORS, 7)
    wq_a = matrix(R, D, 1)
    wq_b = matrix(HEADS * L, R, 2)
    wkv = matrix(L, D, 7)
    values = [inputs, wq_a, q_norm, wq_b, wkv, kv_norm]
    if mutable:
        values[0] = list(inputs)
        values[2] = list(q_norm)
        values[5] = list(kv_norm)
        for index in (1, 3, 4):
            values[index] = dataclasses.replace(
                values[index],
                w_codes=list(values[index].w_codes),
                scale_b=list(values[index].scale_b),
            )
    return tuple(values)


def alternating_matrix(n, k):
    """Sparse rows with unit and alternating 1/128 column taps at scale one."""
    weights = [0] * (n * k)
    for row in range(n):
        weights[row * k] = 0x38
        if row % 2:
            weights[row * k + 1] = 0x04
    return impl.FP8Matrix(n, k, tuple(weights), (0x7F,) * ((n // 32) * (k // 32)))


def max_norm_fixture():
    """Input ones plus unit/1/128 projections overflow only after RMSNorm."""
    args = list(fixture())
    args[0] = (0x3F80,) * D
    args[4] = alternating_matrix(L, D)
    args[5] = (0x7F7F,) * L
    return tuple(args)


def qr_inf_fixture(shape=SHAPE):
    """Real q_a projection plus max norm weight produces nonfinite qr."""
    d, r, heads, head_dim = shape
    return (
        (0x3F80,) * d,
        alternating_matrix(r, d),
        (0x7F7F,) * r,
        matrix(heads * head_dim, r, 2),
        matrix(head_dim, d, 7),
        sequence(head_dim, NORM_ANCHORS, 7),
    )


def expected_quant(bf16_bits):
    groups, codes, scales = quant_expected.expected_trace(tuple(bf16_bits))
    return codes, scales


def expected_linear_codes(codes, scales, matrix_value):
    """Independent row traversal and [row // 32, block] scale selection."""
    stride = matrix_value.k // 32
    output = []
    for row in range(matrix_value.n):
        weights = tuple(matrix_value.w_codes[row * matrix_value.k:(row + 1) * matrix_value.k])
        band = (row // 32) * stride
        row_scales = tuple(matrix_value.scale_b[band:band + stride])
        blocks, accumulator, bf16_bits = dot_expected.expected_trace(
            codes, weights, scales, row_scales
        )
        output.append(bf16_bits)
    return tuple(output)


def expected_linear(bf16_bits, matrix_value):
    codes, scales = expected_quant(bf16_bits)
    return expected_linear_codes(codes, scales, matrix_value)


def expected_rms(bf16_bits, weight):
    return mhc_expected.expected_rms_norm(tuple(bf16_bits), tuple(weight))["output"]


def projection_fp32(input_bf16, matrix_value):
    """Expose accepted dot expectations before the mandatory BF16 boundary."""
    codes, scales = expected_quant(input_bf16)
    stride = matrix_value.k // 32
    return tuple(dot_expected.expected_trace(
        codes, matrix_value.w_codes[row * matrix_value.k:(row + 1) * matrix_value.k],
        scales, matrix_value.scale_b[(row // 32) * stride:(row // 32 + 1) * stride],
    )[1] for row in range(matrix_value.n))


def rms_without_input_bf16(bits, weight):
    """Faulty boundary probe: normalize FP32 projection bits without BF16 conversion."""
    squares = [mhc_expected.mul_bits(value, value) for value in bits]
    mean = mhc_expected.div_bits(mhc_expected.sequential_sum(squares),
                                mhc_expected.fp32(len(bits)))
    denominator = mhc_expected.add_bits(mean, mhc_expected.fp32(mhc_expected.NORM_EPS))
    inverse = mhc_expected.rsqrt_bits(denominator)
    return tuple(fmt.nearest_bf16_bits(mhc_expected.mul_bits(
        scale << 16, mhc_expected.mul_bits(value, inverse)))
        for value, scale in zip(bits, weight))


def quant_without_input_bf16(bits):
    """Faulty boundary probe: quantize FP32 norm bits without BF16 conversion."""
    codes, scales = [], []
    for start in range(0, len(bits), 32):
        block = bits[start:start + 32]
        maximum = max(value & 0x7FFFFFFF for value in block)
        bounded = max(maximum, quant_expected.FL32_1E_4_BITS)
        product = mhc_expected.mul_bits(bounded, quant_expected.FL32_1_448_BITS)
        exponent = quant_expected.ceil_log2(mhc_expected.value(product))
        scales.append(exponent + 127)
        for value in block:
            quotient = mhc_expected.fp32(
                mhc_expected.value(value) / fmt.power2(exponent),
                negative_zero=value == 0x80000000,
            )
            clamped = (quotient & 0x80000000) | min(
                quotient & 0x7FFFFFFF, quant_expected.CLAMP_LIMIT_BITS)
            codes.append(quant_expected.encode_e4m3_from_bits(clamped))
    return tuple(codes), tuple(scales)


def stages(input_bf16, wq_a, q_norm, wq_b, wkv, kv_norm, *, qr_override=None,
           q_codes_override=None, wq_b_override=None, wkv_override=None,
           kv_override=None):
    """Independent boundary chain; each stage consumes only the previous bits."""
    q_a_codes, q_a_scales = expected_quant(input_bf16)
    q_a_bf16 = expected_linear_codes(q_a_codes, q_a_scales, wq_a)
    qr_bf16 = expected_rms(q_a_bf16, q_norm) if qr_override is None else qr_override
    if q_codes_override is None:
        q_b_codes, q_b_scales = expected_quant(qr_bf16)
    else:
        q_b_codes, q_b_scales = q_codes_override
    q_bf16 = expected_linear_codes(
        q_b_codes, q_b_scales, wq_b if wq_b_override is None else wq_b_override
    )
    kv_codes, kv_scales = expected_quant(input_bf16)
    v_bf16 = expected_linear_codes(
        kv_codes, kv_scales, wkv if wkv_override is None else wkv_override
    )
    kv_bf16 = expected_rms(v_bf16, kv_norm) if kv_override is None else kv_override
    return {
        "q_a_codes": q_a_codes,
        "q_a_scales": q_a_scales,
        "q_a_bf16": q_a_bf16,
        "qr_bf16": qr_bf16,
        "q_b_codes": q_b_codes,
        "q_b_scales": q_b_scales,
        "q_bf16": q_bf16,
        "kv_codes": kv_codes,
        "kv_scales": kv_scales,
        "v_bf16": v_bf16,
        "kv_projected_bf16": v_bf16,
        "kv_bf16": kv_bf16,
    }


_BASELINE = None
_ENV_BASELINE = None


def baseline():
    global _BASELINE
    if _BASELINE is None:
        args = fixture()
        _BASELINE = (args, stages(*args))
    return _BASELINE


def environment_baseline():
    """Small cached fixture for the 32-setting floating-environment sweep."""
    global _ENV_BASELINE
    if _ENV_BASELINE is None:
        d, r, heads, head_dim = ENV_SHAPE
        args = (
            sequence(d, INPUT_ANCHORS),
            matrix(r, d, 1),
            sequence(r, NORM_ANCHORS, 2),
            matrix(heads * head_dim, r, 2),
            matrix(head_dim, d, 7),
            sequence(head_dim, NORM_ANCHORS, 7),
        )
        _ENV_BASELINE = (args, stages(*args))
    return _ENV_BASELINE


def assert_output(test, result, expected):
    test.assertIsInstance(result, impl.AttentionProjectionOutput)
    test.assertIs(type(result.q_bf16), tuple)
    test.assertIs(type(result.kv_bf16), tuple)
    test.assertEqual(result.q_bf16, expected["q_bf16"])
    test.assertEqual(result.kv_bf16, expected["kv_bf16"])


def assert_trace(test, trace, expected):
    test.assertIsInstance(trace, impl.AttentionProjectionTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(trace)),
        ("output", "q_a_codes", "q_a_scales", "q_a_bf16", "qr_bf16",
         "q_b_codes", "q_b_scales", "kv_codes", "kv_scales",
         "kv_projected_bf16"),
    )
    assert_output(test, trace.output, expected)
    for name in ("q_a_codes", "q_a_scales", "q_a_bf16", "qr_bf16",
                 "q_b_codes", "q_b_scales", "kv_codes", "kv_scales",
                 "kv_projected_bf16"):
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), expected[name], name)


class NumericCallBeforePrecheck(AssertionError):
    pass


def selector(observe):
    return "trace_fp8_linear" if observe else "fp8_linear"


def linear_result(observe, value, bits):
    return dataclasses.replace(value, output_bf16=tuple(bits)) if observe else tuple(bits)


class CombinationTests(unittest.TestCase):
    def test_real_components_match_independent_boundaries_and_output(self):
        args, expected = baseline()
        ordinary = impl._evaluate(*args, observe=False, shape=SHAPE)
        trace = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_output(self, ordinary, expected)
        assert_trace(self, trace, expected)
        self.assertEqual(trace.output, ordinary)

        self.assertEqual(len(ordinary.q_bf16), HEADS * L)
        self.assertEqual(len(ordinary.kv_bf16), L)
        self.assertNotEqual(expected["q_a_bf16"], args[0])
        self.assertNotEqual(expected["qr_bf16"], expected["q_a_bf16"])
        self.assertNotEqual(expected["kv_bf16"], expected["v_bf16"])

        unweighted_q = expected_rms(expected["q_a_bf16"], (0x3F80,) * R)
        unweighted_kv = expected_rms(expected["v_bf16"], (0x3F80,) * L)
        self.assertNotEqual(expected["qr_bf16"], unweighted_q)
        self.assertNotEqual(expected["kv_bf16"], unweighted_kv)
        self.assertNotEqual(args[2], (0x3F80,) * R)
        self.assertNotEqual(args[5], (0x3F80,) * L)

        self.assertEqual(len(trace.q_a_scales), D // 32)
        self.assertEqual(len(trace.q_b_scales), R // 32)
        self.assertEqual(len(trace.kv_scales), D // 32)
        self.assertGreater(len(set(args[1].scale_b)), 1)
        self.assertGreater(len(set(args[3].scale_b)), 1)
        self.assertGreater(len(set(args[4].scale_b)), 1)

    def test_trace_is_frozen_and_contains_only_composition_boundaries(self):
        args, expected = baseline()
        trace = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_trace(self, trace, expected)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.qr_bf16 = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output.kv_bf16 = ()
        for value in (trace.q_a_codes, trace.q_a_scales, trace.q_a_bf16,
                      trace.qr_bf16, trace.q_b_codes, trace.q_b_scales,
                      trace.kv_codes, trace.kv_scales, trace.kv_projected_bf16):
            self.assertNotIsInstance(value, dict)

    def test_q_norm_is_consumed_and_wq_b_requantizes_qr(self):
        args, expected = baseline()
        trace = impl._evaluate(*args, observe=True, shape=SHAPE)
        q_a_quant = expected_quant(expected["q_a_bf16"])
        input_quant = expected_quant(args[0])
        qr_quant = expected_quant(expected["qr_bf16"])
        self.assertEqual((trace.q_b_codes, trace.q_b_scales), qr_quant)
        self.assertNotEqual(trace.q_b_codes, q_a_quant[0])
        self.assertNotEqual(trace.q_b_codes, input_quant[0])
        self.assertNotEqual(trace.q_b_scales, input_quant[1])
        self.assertEqual(trace.qr_bf16, expected_rms(expected["q_a_bf16"], args[2]))

        real_act_quant = linear_module.act_quant
        for observe in (False, True):
            with self.subTest(observe=observe):
                calls = []

                def spy(bf16_bits):
                    calls.append(tuple(bf16_bits))
                    return real_act_quant(bf16_bits)

                with patch.object(linear_module, "act_quant", side_effect=spy):
                    impl._evaluate(*args, observe=observe, shape=SHAPE)
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[0], args[0])
                self.assertEqual(calls[1], expected["qr_bf16"])
                self.assertEqual(calls[2], args[0])

    def test_public_model_shape_constant_and_public_full_q_routing(self):
        # Controlled routing probe: the shape constant is patched to the small
        # fixture so the public entries can exercise A*L layout. This is not
        # full-model dense numerical evidence; the real constant is asserted.
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        args, expected = baseline()

        disabled = [patch.object(impl, name, side_effect=NumericCallBeforePrecheck(name))
                    for name in ("fp8_linear", "trace_fp8_linear", "rms_norm")]
        try:
            for active in disabled:
                active.start()
            for entry in (impl.attention_projection, impl.trace_attention_projection):
                with self.subTest(entry=entry.__name__):
                    with self.assertRaises(ValueError):
                        entry(*args)
        finally:
            for active in reversed(disabled):
                active.stop()

        with patch.object(impl, "_MODEL_SHAPE", SHAPE):
            ordinary = impl.attention_projection(*args)
            trace = impl.trace_attention_projection(*args)
        assert_output(self, ordinary, expected)
        assert_trace(self, trace, expected)
        self.assertEqual(len(ordinary.q_bf16), HEADS * L)
        self.assertNotEqual(len(ordinary.q_bf16), L)
        self.assertEqual(ordinary.q_bf16[:L], expected["q_bf16"][:L])
        self.assertEqual(ordinary.q_bf16[-L:], expected["q_bf16"][-L:])
        self.assertNotEqual(ordinary.q_bf16[:L], ordinary.q_bf16[-L:])

    def test_public_full_model_shape_routing_with_mocked_stages(self):
        # Controlled component probe at the unchanged real MODEL_SHAPE. _prepare
        # and all numeric stages are replaced, so this proves public routing and
        # 32768-output layout only; it is not dense model-sized numerical evidence.
        d, r, heads, head_dim = MODEL_SHAPE
        sentinels = tuple(object() for _ in range(6))
        inputs = SimpleNamespace(name="input", length=d)
        wq_a = SimpleNamespace(name="wq_a", n=r, k=d)
        q_weight = SimpleNamespace(name="q_norm", length=r)
        wq_b = SimpleNamespace(name="wq_b", n=heads * head_dim, k=r)
        wkv = SimpleNamespace(name="wkv", n=head_dim, k=d)
        kv_weight = SimpleNamespace(name="kv_norm", length=head_dim)
        prepared = (inputs, wq_a, q_weight, wq_b, wkv, kv_weight)

        q_a_bits = (0x3F80,) * r
        qr_bits = (0x3F00,) * r
        v_bits = (0x3F80,) * head_dim
        q_bits = tuple(0x3C00 + index % 7 for index in range(heads * head_dim))
        kv_bits = (0x3E00,) * head_dim
        q_a_codes = (0x38,) * d
        q_a_scales = (0x7F,) * (d // 32)
        q_b_codes = (0x39,) * r
        q_b_scales = (0x7F,) * (r // 32)
        kv_codes = (0x3A,) * d
        kv_scales = (0x7F,) * (d // 32)

        def stage_result(observe, bits, codes, scales):
            if not observe:
                return bits
            return SimpleNamespace(output_bf16=bits, input_codes=codes,
                                   input_scales=scales)

        def unexpected(*values):
            raise AssertionError("unselected linear entry was called")

        for entry, observe in ((impl.attention_projection, False),
                               (impl.trace_attention_projection, True)):
            with self.subTest(observe=observe):
                prepare_calls = [0]

                def prepare(*values, shape):
                    prepare_calls[0] += 1
                    self.assertEqual(shape, MODEL_SHAPE)
                    self.assertEqual(values, sentinels)
                    return prepared

                linear_calls = [0]

                def linear(value, matrix_value):
                    linear_calls[0] += 1
                    if linear_calls[0] == 1:
                        self.assertIs(value, inputs)
                        self.assertIs(matrix_value, wq_a)
                        return stage_result(observe, q_a_bits, q_a_codes, q_a_scales)
                    if linear_calls[0] == 2:
                        self.assertEqual(value, qr_bits)
                        self.assertIs(matrix_value, wq_b)
                        return stage_result(observe, q_bits, q_b_codes, q_b_scales)
                    if linear_calls[0] == 3:
                        self.assertIs(value, inputs)
                        self.assertIs(matrix_value, wkv)
                        return stage_result(observe, v_bits, kv_codes, kv_scales)
                    raise AssertionError("unexpected extra linear stage")

                norm_calls = [0]

                def norm(value, weight):
                    norm_calls[0] += 1
                    if norm_calls[0] == 1:
                        self.assertEqual(value, q_a_bits)
                        self.assertIs(weight, q_weight)
                        return qr_bits
                    if norm_calls[0] == 2:
                        self.assertEqual(value, v_bits)
                        self.assertIs(weight, kv_weight)
                        return kv_bits
                    raise AssertionError("unexpected extra normalization")

                selected = selector(observe)
                unselected = "fp8_linear" if observe else "trace_fp8_linear"
                with patch.object(impl, "_prepare", side_effect=prepare), \
                        patch.object(impl, selected, side_effect=linear), \
                        patch.object(impl, unselected, side_effect=unexpected), \
                        patch.object(impl, "rms_norm", side_effect=norm):
                    result = entry(*sentinels)
                self.assertEqual(prepare_calls, [1])
                self.assertEqual(linear_calls, [3])
                self.assertEqual(norm_calls, [2])
                output = result.output if observe else result
                self.assertEqual(output.q_bf16, q_bits)
                self.assertEqual(output.kv_bf16, kv_bits)
                self.assertEqual(len(output.q_bf16), heads * head_dim)
                self.assertEqual(len(output.kv_bf16), head_dim)
                if observe:
                    self.assertEqual(result.q_a_codes, q_a_codes)
                    self.assertEqual(result.q_a_scales, q_a_scales)
                    self.assertEqual(result.q_a_bf16, q_a_bits)
                    self.assertEqual(result.qr_bf16, qr_bits)
                    self.assertEqual(result.q_b_codes, q_b_codes)
                    self.assertEqual(result.q_b_scales, q_b_scales)
                    self.assertEqual(result.kv_codes, kv_codes)
                    self.assertEqual(result.kv_scales, kv_scales)
                    self.assertEqual(result.kv_projected_bf16, v_bits)


class WiringSensitivityTests(unittest.TestCase):
    @staticmethod
    def shifted_scale_matrix(matrix_value):
        stride = matrix_value.k // 32
        bands = matrix_value.n // 32
        scales = []
        for band in range(bands):
            source = (band + 1) % bands
            start = source * stride
            scales.extend(matrix_value.scale_b[start:start + stride])
        return dataclasses.replace(matrix_value, scale_b=tuple(scales))

    @staticmethod
    def rotated_row_matrix(matrix_value):
        block = matrix_value.w_codes[:32]
        return dataclasses.replace(matrix_value, w_codes=tuple(matrix_value.w_codes[32:]) + tuple(block))

    def run_hooked(self, linear_hook=None, norm_hook=None):
        args, _ = baseline()
        patches = []
        if linear_hook is not None:
            patches.append(patch.object(impl, "fp8_linear", side_effect=linear_hook))
        if norm_hook is not None:
            patches.append(patch.object(impl, "rms_norm", side_effect=norm_hook))
        try:
            for active in patches:
                active.start()
            return impl._evaluate(*args, observe=False, shape=SHAPE)
        finally:
            for active in reversed(patches):
                active.stop()

    def linear_fault(self, fault):
        original = impl.fp8_linear
        calls = [0]

        def hook(bf16_bits, matrix_value):
            calls[0] += 1
            result = original(bf16_bits, matrix_value)
            if fault == "stale-quantization" and calls[0] == 2:
                return original(baseline()[0][0], matrix_value)
            if fault == "omit-output" and calls[0] == 2:
                return result[:-1]
            return result

        return hook

    def norm_fault(self, fault):
        original = impl.rms_norm
        calls = [0]

        def hook(bf16_bits, weight):
            calls[0] += 1
            if calls[0] == 1:
                if fault == "skip-q-norm":
                    return tuple(bf16_bits)
                if fault == "wrong-q-intermediate":
                    normalized = mhc_expected.expected_rms_norm(
                        tuple(bf16_bits), tuple(weight))["normalized_bits"]
                    return tuple(fmt.nearest_bf16_bits(bits) for bits in normalized)
                if fault == "truncate-bf16":
                    weighted = mhc_expected.expected_rms_norm(
                        tuple(bf16_bits), tuple(weight))["weighted_bits"]
                    return tuple((bits >> 16) & 0xFFFF for bits in weighted)
                if fault == "premature-normalized-bf16":
                    return mhc_expected.expected_rms_norm(
                        tuple(bf16_bits), tuple(weight),
                        fault="premature-bf16")["output"]
                if fault == "omit-q-a-projection":
                    return original(baseline()[0][0], weight)
            if calls[0] == 2:
                if fault == "skip-kv-norm":
                    return tuple(bf16_bits)
                if fault == "wrong-kv-intermediate":
                    normalized = mhc_expected.expected_rms_norm(
                        tuple(bf16_bits), tuple(weight))["normalized_bits"]
                    return tuple(fmt.nearest_bf16_bits(bits) for bits in normalized)
            return original(bf16_bits, weight)

        return hook

    def test_faulty_wirings_complete_and_differ_from_same_case_baseline(self):
        args, correct = baseline()
        # Both reference entries are evaluated on the same case before mutation.
        actual_correct = impl._evaluate(*args, observe=False, shape=SHAPE)
        actual_trace = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_output(self, actual_correct, correct)
        assert_trace(self, actual_trace, correct)
        self.assertEqual(actual_trace.output, actual_correct)
        input_bf16, wq_a, q_norm, wq_b, wkv, kv_norm = args
        q_a_expected = correct["q_a_bf16"]
        v_expected = correct["v_bf16"]

        wrong_q_normalized = tuple(fmt.nearest_bf16_bits(bits) for bits in
                                   mhc_expected.expected_rms_norm(
                                       q_a_expected, q_norm)["normalized_bits"])
        truncated_qr = tuple((bits >> 16) & 0xFFFF for bits in
                             mhc_expected.expected_rms_norm(
                                 q_a_expected, q_norm)["weighted_bits"])
        premature_qr = mhc_expected.expected_rms_norm(
            q_a_expected, q_norm, fault="premature-bf16")["output"]
        omitted_q_a_qr = expected_rms(input_bf16, q_norm)
        wrong_kv_normalized = tuple(fmt.nearest_bf16_bits(bits) for bits in
                                    mhc_expected.expected_rms_norm(
                                        v_expected, kv_norm)["normalized_bits"])

        hook_cases = (
            ("skip-q-norm", "skip-q-norm",
             stages(*args, qr_override=q_a_expected)),
            ("wrong-q-intermediate", "wrong-q-intermediate",
             stages(*args, qr_override=wrong_q_normalized)),
            ("truncate-bf16-boundary", "truncate-bf16",
             stages(*args, qr_override=truncated_qr)),
            ("premature-normalized-bf16", "premature-normalized-bf16",
             stages(*args, qr_override=premature_qr)),
            ("omit-q-a-projection", "omit-q-a-projection",
             stages(*args, qr_override=omitted_q_a_qr)),
            ("stale-quantization", "stale-quantization",
             stages(*args, q_codes_override=expected_quant(input_bf16))),
            ("skip-kv-norm", "skip-kv-norm",
             stages(*args, kv_override=v_expected)),
            ("wrong-kv-intermediate", "wrong-kv-intermediate",
             stages(*args, kv_override=wrong_kv_normalized)),
            ("omit-output", "omit-output",
             dict(correct, q_bf16=correct["q_bf16"][:-1])),
        )
        for label, fault, expected in hook_cases:
            with self.subTest(wiring=label):
                if label in ("omit-output", "stale-quantization"):
                    result = self.run_hooked(linear_hook=self.linear_fault(fault))
                else:
                    result = self.run_hooked(norm_hook=self.norm_fault(fault))
                assert_output(self, result, expected)
                if label == "premature-normalized-bf16":
                    with patch.object(impl, "rms_norm", side_effect=self.norm_fault(fault)):
                        faulty_trace = impl._evaluate(*args, observe=True, shape=SHAPE)
                    self.assertEqual(faulty_trace.qr_bf16, premature_qr)
                    self.assertNotEqual(faulty_trace.qr_bf16, actual_trace.qr_bf16)
                    self.assertEqual(faulty_trace.output, result)
                else:
                    self.assertNotEqual((result.q_bf16, result.kv_bf16),
                                        (actual_correct.q_bf16, actual_correct.kv_bf16))

        matrix_cases = (
            ("wrong-scale-band", self.shifted_scale_matrix(wq_b), wkv),
            ("wrong-weight-rows", self.rotated_row_matrix(wq_b), wkv),
            ("wrong-kv-scale-band", wq_b, self.shifted_scale_matrix(wkv)),
            ("wrong-kv-weight-rows", wq_b, self.rotated_row_matrix(wkv)),
        )
        for label, wrong_q_b, wrong_wkv in matrix_cases:
            with self.subTest(wiring=label):
                expected = stages(*args, wq_b_override=wrong_q_b, wkv_override=wrong_wkv)
                result = impl._evaluate(
                    input_bf16, wq_a, q_norm, wrong_q_b, wrong_wkv, kv_norm,
                    observe=False, shape=SHAPE,
                )
                assert_output(self, result, expected)
                self.assertNotEqual((result.q_bf16, result.kv_bf16),
                                    (actual_correct.q_bf16, actual_correct.kv_bf16))

        with self.subTest(wiring="truncate-bf16-boundary-stage"):
            self.assertNotEqual(truncated_qr, correct["qr_bf16"])
        with self.subTest(wiring="premature-normalized-bf16-stage"):
            self.assertNotEqual(premature_qr, correct["qr_bf16"])
        with self.subTest(wiring="omit-q-a-projection-stage"):
            self.assertNotEqual(omitted_q_a_qr, correct["qr_bf16"])
        with self.subTest(wiring="wrong-q-intermediate-stage"):
            self.assertNotEqual(wrong_q_normalized, correct["qr_bf16"])
        with self.subTest(wiring="wrong-kv-intermediate-stage"):
            self.assertNotEqual(wrong_kv_normalized, correct["kv_bf16"])

    def test_omitted_projection_and_norm_bf16_boundaries_are_detected(self):
        args, expected = baseline()
        correct = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_trace(self, correct, expected)
        for index, occurrence, field in ((1, 1, "qr_bf16"), (4, 2, "kv_bf16")):
            with self.subTest(boundary=field):
                projected = projection_fp32(args[0], args[index])
                weight = args[2] if occurrence == 1 else args[5]
                bypass = rms_without_input_bf16(projected, weight)
                original = impl.rms_norm
                calls = []

                def without_projection_boundary(values, scales):
                    calls.append(tuple(values))
                    if len(calls) == occurrence:
                        return rms_without_input_bf16(projected, scales)
                    return original(values, scales)

                with patch.object(impl, "rms_norm", side_effect=without_projection_boundary):
                    faulty = impl._evaluate(*args, observe=True, shape=SHAPE)
                observed = faulty.qr_bf16 if occurrence == 1 else faulty.output.kv_bf16
                baseline_stage = correct.qr_bf16 if occurrence == 1 else correct.output.kv_bf16
                self.assertEqual(observed, bypass)
                self.assertNotEqual(observed, baseline_stage)
                if occurrence == 1:
                    assert_output(self, faulty.output, stages(*args, qr_override=bypass))
                else:
                    self.assertEqual(faulty.output.q_bf16, correct.output.q_bf16)

        weighted = mhc_expected.expected_rms_norm(correct.q_a_bf16, args[2])["weighted_bits"]
        bypass_codes, bypass_scales = quant_without_input_bf16(weighted)
        original_quant = linear_module.act_quant
        calls = []

        def without_norm_boundary(values):
            calls.append(tuple(values))
            if len(calls) == 2:
                return quant_without_input_bf16(weighted)
            return original_quant(values)

        with patch.object(linear_module, "act_quant", side_effect=without_norm_boundary):
            faulty = impl._evaluate(*args, observe=True, shape=SHAPE)
        self.assertEqual(len(calls), 3)
        self.assertEqual((faulty.q_b_codes, faulty.q_b_scales), (bypass_codes, bypass_scales))
        self.assertNotEqual((faulty.q_b_codes, faulty.q_b_scales),
                            (correct.q_b_codes, correct.q_b_scales))
        assert_output(self, faulty.output, stages(
            *args, q_codes_override=(bypass_codes, bypass_scales)))

    def test_trace_stale_qr_quantization_stage_differs(self):
        args, correct = baseline()
        actual = impl._evaluate(*args, observe=True, shape=SHAPE)
        assert_trace(self, actual, correct)
        original = impl.trace_fp8_linear
        calls = [0]
        saved = {}

        def hook(bf16_bits, matrix_value):
            calls[0] += 1
            if calls[0] == 1:
                trace = original(bf16_bits, matrix_value)
                saved["q_a"] = trace.output_bf16
                return trace
            if calls[0] == 2:
                # Reuse q_a's quantization for wq_b instead of requantizing qr.
                return original(saved["q_a"], matrix_value)
            return original(bf16_bits, matrix_value)

        with patch.object(impl, "trace_fp8_linear", side_effect=hook):
            faulty = impl._evaluate(*args, observe=True, shape=SHAPE)
        stale_codes, stale_scales = expected_quant(correct["q_a_bf16"])
        self.assertEqual((faulty.q_b_codes, faulty.q_b_scales),
                         (stale_codes, stale_scales))
        self.assertNotEqual(faulty.q_b_codes, correct["q_b_codes"])
        self.assertEqual(faulty.qr_bf16, correct["qr_bf16"])
        self.assertEqual(faulty.output.q_bf16,
                         expected_linear_codes(stale_codes, stale_scales, args[3]))
        self.assertEqual(faulty.output.kv_bf16, correct["kv_bf16"])
        self.assertNotEqual(faulty.output.q_bf16, correct["q_bf16"])


class PayloadAccessBeforeMetadataError(AssertionError):
    pass


class ExplodingPayload(Sequence):
    """Metadata-valid length whose elements must not be read by precheck."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("payload read during metadata validation")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload read during metadata validation")


class PrecheckAndSnapshotTests(unittest.TestCase):
    @staticmethod
    def numeric_disabled():
        return [patch.object(impl, name, side_effect=NumericCallBeforePrecheck(name))
                for name in ("fp8_linear", "trace_fp8_linear", "rms_norm")]

    def call_disabled(self, values, expected_error):
        patches = self.numeric_disabled()
        try:
            for active in patches:
                active.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(expected_error):
                        impl._evaluate(*values, observe=observe, shape=SHAPE)
        finally:
            for active in reversed(patches):
                active.stop()

    def test_types_bool_width_shape_and_late_kv_errors_precede_numeric_work(self):
        args, _ = baseline()
        input_bf16, wq_a, q_norm, wq_b, wkv, kv_norm = args
        cases = (
            ("input-type", (5,) + args[1:], TypeError),
            ("input-bool", (input_bf16[:-1] + (True,),) + args[1:], TypeError),
            ("input-width", (input_bf16[:-1] + (1 << 16,),) + args[1:], ValueError),
            ("input-length", (input_bf16[:-1],) + args[1:], ValueError),
            ("input-nonfinite", (input_bf16[:-1] + (INF16,),) + args[1:], ValueError),
            ("q-norm-type", args[:2] + (object(),) + args[3:], TypeError),
            ("q-norm-length", args[:2] + (q_norm[:-1],) + args[3:], ValueError),
            ("q-norm-bool", args[:2] + (q_norm[:-1] + (True,),) + args[3:], TypeError),
            ("q-norm-nonfinite", args[:2] + (q_norm[:-1] + (NAN16,),) + args[3:],
             ValueError),
            ("kv-norm-length", args[:5] + (kv_norm[:-1],), ValueError),
            ("kv-norm-width", args[:5] + (kv_norm[:-1] + (1 << 16,),), ValueError),
            ("kv-norm-bool", args[:5] + (kv_norm[:-1] + (False,),), TypeError),
            ("kv-norm-nonfinite", args[:5] + (kv_norm[:-1] + (INF16,),), ValueError),
            ("wq-a-type", (input_bf16, object()) + args[2:], TypeError),
            ("wq-a-shape", (input_bf16, dataclasses.replace(wq_a, n=R + 32)) + args[2:],
             ValueError),
            ("wq-b-shape", args[:3] + (dataclasses.replace(wq_b, n=HEADS * L + 32),) +
             args[4:], ValueError),
            ("wkv-type", args[:4] + (object(),) + args[5:], TypeError),
            ("wkv-shape", args[:4] + (dataclasses.replace(wkv, k=D + 32),) + args[5:],
             ValueError),
            ("wkv-late-code-nan", args[:4] + (dataclasses.replace(
                wkv, w_codes=wkv.w_codes[:-1] + (0x7F,)),) + args[5:], ValueError),
            ("wkv-late-scale-nan", args[:4] + (dataclasses.replace(
                wkv, scale_b=wkv.scale_b[:-1] + (0xFF,)),) + args[5:], ValueError),
            ("wkv-late-bool", args[:4] + (dataclasses.replace(
                wkv, w_codes=wkv.w_codes[:-1] + (True,)),) + args[5:], TypeError),
            ("wkv-late-width", args[:4] + (dataclasses.replace(
                wkv, scale_b=wkv.scale_b[:-1] + (1 << 8,)),) + args[5:], ValueError),
            ("wq-b-late-scale-nan", args[:3] + (dataclasses.replace(
                wq_b, scale_b=wq_b.scale_b[:-1] + (0xFF,)),) + args[4:], ValueError),
        )
        for label, values, error in cases:
            with self.subTest(case=label):
                self.call_disabled(values, error)

    def test_private_shape_metadata_errors_precede_numeric_work(self):
        args, _ = baseline()
        cases = (
            ("short", (64, 64, 2), ValueError),
            ("long", (64, 64, 2, 64, 1), ValueError),
            ("bool-d", (True, 64, 2, 64), TypeError),
            ("bool-heads", (64, 64, True, 64), TypeError),
            ("zero-heads", (64, 64, 0, 64), ValueError),
            ("nonmultiple", (63, 64, 2, 64), ValueError),
            ("oversized-norm", (64, 1 << 24, 2, 64), ValueError),
        )
        for label, shape, error in cases:
            with self.subTest(case=label):
                patches = self.numeric_disabled()
                try:
                    for active in patches:
                        active.start()
                    for observe in (False, True):
                        with self.subTest(observe=observe):
                            with self.assertRaises(error):
                                impl._evaluate(*args, observe=observe, shape=shape)
                finally:
                    for active in reversed(patches):
                        active.stop()

    def test_all_metadata_precedes_any_payload_access(self):
        args, _ = baseline()
        input_bf16, wq_a, q_norm, wq_b, wkv, kv_norm = args
        cases = (
            ("late-q-norm-length",
             (ExplodingPayload(D), wq_a, q_norm[:-1], wq_b, wkv, kv_norm)),
            ("late-kv-norm-length",
             (ExplodingPayload(D), wq_a, q_norm, wq_b, wkv, kv_norm[:-1])),
            ("late-matrix-scale-length",
             (ExplodingPayload(D), wq_a, q_norm, wq_b,
              dataclasses.replace(wkv, scale_b=wkv.scale_b[:-1]), kv_norm)),
            ("late-matrix-code-length",
             (ExplodingPayload(D), wq_a, q_norm, wq_b,
              dataclasses.replace(wkv, w_codes=wkv.w_codes[:-1]), kv_norm)),
        )
        for label, values in cases:
            with self.subTest(case=label):
                self.call_disabled(values, ValueError)

    @staticmethod
    def mutable_sources(values):
        return [values[0], values[2], values[5], values[1].w_codes,
                values[1].scale_b, values[3].w_codes, values[3].scale_b,
                values[4].w_codes, values[4].scale_b]

    def test_entries_use_complete_snapshots_including_kv_and_do_not_mutate_callers(self):
        _, expected = baseline()
        for observe in (False, True):
            with self.subTest(observe=observe):
                values = fixture(mutable=True)
                sources = self.mutable_sources(values)
                before = tuple(tuple(source) for source in sources)
                original = getattr(impl, selector(observe))
                fired = [False]

                def mutate_after_snapshot(bf16_bits, matrix_value):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return original(bf16_bits, matrix_value)

                with patch.object(impl, selector(observe),
                                  side_effect=mutate_after_snapshot):
                    result = impl._evaluate(*values, observe=observe, shape=SHAPE)
                self.assertTrue(fired[0])
                actual = result.output if observe else result
                assert_output(self, actual, expected)
                self.assertNotEqual(tuple(tuple(source) for source in sources), before)

        clean_values = fixture(mutable=True)
        clean_sources = self.mutable_sources(clean_values)
        clean_before = tuple(tuple(source) for source in clean_sources)
        impl._evaluate(*clean_values, observe=True, shape=SHAPE)
        self.assertEqual(tuple(tuple(source) for source in clean_sources), clean_before)

    def test_caller_material_state_survives_success_parameter_and_runtime_outcomes(self):
        def state(values):
            return (
                tuple(id(value) for value in values[1:2] + values[3:5]),
                tuple(tuple(source) for source in self.mutable_sources(values)),
            )

        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                values = fixture(mutable=True)
                before = state(values)
                if outcome == "success":
                    impl._evaluate(*values, observe=False, shape=SHAPE)
                elif outcome == "parameter":
                    broken = values[:2] + (values[2][:-1],) + values[3:]
                    with self.assertRaises(ValueError):
                        impl._evaluate(*broken, observe=False, shape=SHAPE)
                else:
                    error = ArithmeticError("injected numeric failure")
                    with patch.object(impl, "rms_norm", side_effect=error):
                        with self.assertRaises(ArithmeticError) as caught:
                            impl._evaluate(*values, observe=False, shape=SHAPE)
                    self.assertIs(caught.exception, error)
                self.assertEqual(state(values), before)


class RuntimeBoundaryTests(unittest.TestCase):
    @staticmethod
    def output_guards():
        return (
            patch.object(impl, "AttentionProjectionOutput",
                         side_effect=NumericCallBeforePrecheck("partial output")),
            patch.object(impl, "AttentionProjectionTrace",
                         side_effect=NumericCallBeforePrecheck("partial trace")),
        )

    def test_nonfinite_q_a_qr_and_v_are_rejected_without_partial_result(self):
        # Controlled boundary injection: each upstream stage really runs and its
        # formal BF16 output is then replaced, isolating the next input-domain check.
        args, _ = baseline()
        for observe in (False, True):
            for label, stage, bits in (("q-a-inf", "linear", 1),
                                       ("qr-inf", "norm", 1),
                                       ("v-inf", "linear", 3)):
                with self.subTest(observe=observe, boundary=label):
                    guards = self.output_guards()
                    try:
                        for guard in guards:
                            guard.start()
                        if stage == "linear":
                            original = getattr(impl, selector(observe))
                            calls = [0]

                            def hook(bf16_bits, matrix_value):
                                calls[0] += 1
                                result = original(bf16_bits, matrix_value)
                                if calls[0] == bits:
                                    width = R if label == "q-a-inf" else L
                                    return linear_result(observe, result, (INF16,) * width)
                                return result

                            active_patch = patch.object(
                                impl, selector(observe), side_effect=hook)
                            with active_patch:
                                with self.assertRaises(ValueError):
                                    impl._evaluate(*args, observe=observe, shape=SHAPE)
                        else:
                            original_norm = impl.rms_norm
                            calls = [0]

                            def norm_hook(bf16_bits, weight):
                                calls[0] += 1
                                result = original_norm(bf16_bits, weight)
                                if calls[0] == bits:
                                    return (INF16,) * len(bf16_bits)
                                return result

                            with patch.object(impl, "rms_norm", side_effect=norm_hook):
                                with self.assertRaises(ValueError):
                                    impl._evaluate(*args, observe=observe, shape=SHAPE)
                    finally:
                        for guard in reversed(guards):
                            guard.stop()

    def test_final_q_may_be_inf_or_nan_and_kv_may_be_inf(self):
        args, expected = baseline()
        injected = (("q-inf", INF16), ("q-nan", NAN16))
        for observe in (False, True):
            for label, code in injected:
                with self.subTest(observe=observe, final=label):
                    original = getattr(impl, selector(observe))
                    calls = [0]

                    def hook(bf16_bits, matrix_value):
                        calls[0] += 1
                        result = original(bf16_bits, matrix_value)
                        if calls[0] == 2:
                            return linear_result(observe, result, (code,) * (HEADS * L))
                        return result

                    with patch.object(impl, selector(observe), side_effect=hook):
                        result = impl._evaluate(*args, observe=observe, shape=SHAPE)
                    output = result.output if observe else result
                    self.assertEqual(output.q_bf16, (code,) * (HEADS * L))
                    self.assertEqual(output.kv_bf16, expected["kv_bf16"])
                    if observe:
                        self.assertEqual(result.q_b_codes, expected["q_b_codes"])
                        self.assertEqual(result.kv_projected_bf16, expected["v_bf16"])

            with self.subTest(observe=observe, final="kv-inf"):
                original_norm = impl.rms_norm
                calls = [0]

                def norm_hook(bf16_bits, weight):
                    calls[0] += 1
                    result = original_norm(bf16_bits, weight)
                    if calls[0] == 2:
                        return (INF16,) * len(bf16_bits)
                    return result

                with patch.object(impl, "rms_norm", side_effect=norm_hook):
                    result = impl._evaluate(*args, observe=observe, shape=SHAPE)
                output = result.output if observe else result
                self.assertEqual(output.kv_bf16, (INF16,) * L)
                self.assertEqual(output.q_bf16, expected["q_bf16"])

    @staticmethod
    def overflow_matrix(n, k):
        return impl.FP8Matrix(
            n, k, (0x7E,) * (n * k), (0xFE,) * ((n // 32) * (k // 32))
        )

    def test_actual_component_overflow_is_rejected_without_partial_result(self):
        args, _ = baseline()
        cases = (
            ("q-a-overflow", (args[0], self.overflow_matrix(R, D)) + args[2:]),
            ("qr-inf", qr_inf_fixture()),
            ("wkv-overflow", args[:4] + (self.overflow_matrix(L, D),) + args[5:]),
        )
        for observe in (False, True):
            for label, values in cases:
                with self.subTest(observe=observe, boundary=label):
                    guards = self.output_guards()
                    try:
                        for guard in guards:
                            guard.start()
                        with self.assertRaises(ValueError):
                            impl._evaluate(*values, observe=observe, shape=SHAPE)
                    finally:
                        for guard in reversed(guards):
                            guard.stop()

    def test_real_terminal_q_inf_nan_and_kv_inf_succeed(self):
        args, expected = baseline()
        q_codes, _ = expected_quant(expected["qr_bf16"])
        positive = tuple(0x7E if code < 0x80 else 0xFE for code in q_codes)
        negative = tuple(0x7E if code >= 0x80 else 0xFE for code in q_codes)
        row_nan = positive[:32] + negative[32:]
        count = HEADS * L
        scales = (0xFE,) * ((count // 32) * (R // 32))
        final_cases = (
            ("q-inf", impl.FP8Matrix(count, R, positive * count, scales), 0x7F80),
            ("q-nan", impl.FP8Matrix(count, R, row_nan * count, scales), 0x7FC0),
        )
        for observe in (False, True):
            for label, matrix_value, code in final_cases:
                with self.subTest(observe=observe, final=label):
                    result = impl._evaluate(
                        args[0], args[1], args[2], matrix_value, args[4], args[5],
                        observe=observe, shape=SHAPE,
                    )
                    output = result.output if observe else result
                    self.assertEqual(len(output.q_bf16), count)
                    if label == "q-nan":
                        self.assertTrue(all(dot_expected.is_nan_bf16_bits(bits)
                                            for bits in output.q_bf16))
                    else:
                        self.assertEqual(output.q_bf16, (code,) * count)
                    self.assertEqual(output.kv_bf16, expected["kv_bf16"])
                    if observe:
                        self.assertEqual(result.q_b_codes, expected["q_b_codes"])
                        self.assertEqual(result.kv_projected_bf16, expected["v_bf16"])

            with self.subTest(observe=observe, final="kv-inf"):
                kv_args = max_norm_fixture()
                kv_expected = stages(*kv_args)
                result = impl._evaluate(*kv_args, observe=observe, shape=SHAPE)
                output = result.output if observe else result
                assert_output(self, output, kv_expected)
                self.assertIn(0x7F80, output.kv_bf16)
                self.assertIn(0x7F7E, output.kv_bf16)
                if observe:
                    assert_trace(self, result, kv_expected)

    def test_stage_exceptions_propagate_without_result_construction(self):
        args, _ = baseline()

        def failing_at(original, occurrence, error):
            calls = [0]

            def hook(*values):
                calls[0] += 1
                if calls[0] == occurrence:
                    raise error
                return original(*values)

            return hook, calls

        for observe in (False, True):
            selected = selector(observe)
            for symbol, occurrences in ((selected, 3), ("rms_norm", 2)):
                original = getattr(impl, symbol)
                for occurrence in range(1, occurrences + 1):
                    with self.subTest(observe=observe, stage=symbol,
                                      occurrence=occurrence):
                        error = ArithmeticError(f"{symbol} occurrence {occurrence} failed")
                        hook, calls = failing_at(original, occurrence, error)
                        guards = self.output_guards()
                        try:
                            for guard in guards:
                                guard.start()
                            with patch.object(impl, symbol, side_effect=hook):
                                with self.assertRaises(ArithmeticError) as caught:
                                    impl._evaluate(*args, observe=observe, shape=SHAPE)
                            self.assertIs(caught.exception, error)
                            self.assertEqual(calls[0], occurrence)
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

    def test_env_a_rounding_denormals_and_existing_sticky(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        args, expected = environment_baseline()
        bad_args = args[:2] + (args[2][:-1],) + args[3:]
        runtime_args = qr_inf_fixture(ENV_SHAPE)
        paths = (
            ("ordinary", False, args, "success", False),
            ("trace", True, args, "success", False),
            ("ordinary-reject", False, bad_args, "reject", True),
            ("trace-reject", True, bad_args, "reject", True),
            ("ordinary-runtime", False, runtime_args, "runtime", False),
            ("trace-runtime", True, runtime_args, "runtime", False),
        )
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        observations = []
        try:
            for rounding in (0x0000, 0x2000, 0x4000, 0x6000):
                for denormals in (0x0000, 0x8000, 0x0040, 0x8040):
                    mode = rounding | denormals
                    for sticky in (0, 0x3F):
                        for label, observe, values, kind, reject in paths:
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | mode | sticky
                            setting.control = ((setting.control & ~0xC00)
                                               | ((mode >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            meta = (mode, rounding, denormals, sticky, label,
                                    observe, kind, reject)
                            if library.fesetenv(ctypes.byref(setting)):
                                observations.append((meta, setting, None, None, None))
                                continue
                            before = self.Fenv()
                            if library.fegetenv(ctypes.byref(before)):
                                observations.append((meta, setting, None, None, None))
                                continue
                            try:
                                result = impl._evaluate(*values, observe=observe,
                                                        shape=ENV_SHAPE)
                                outcome = ("ok", result)
                            except ValueError:
                                outcome = ("value-error", None)
                            except Exception as error:
                                outcome = ("unexpected", type(error).__name__)
                            after = self.Fenv()
                            got_after = library.fegetenv(ctypes.byref(after)) == 0
                            observations.append(
                                (meta, setting, before, after if got_after else None,
                                 outcome))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        restored_state = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(restored_state)), 0)
        self.assertEqual(bytes(restored_state), bytes(saved))

        failures = []
        for meta, setting, before, after, outcome in observations:
            mode, rounding, denormals, sticky, label, observe, kind, reject = meta
            detail = (mode, rounding, denormals, sticky, label)
            if before is None or after is None:
                failures.append((detail, "environment capture failed"))
                continue
            if (before.mxcsr, before.control, before.status & 0x3F) != \
                    (setting.mxcsr, setting.control, sticky):
                failures.append((detail, "requested environment not installed"))
            if (after.mxcsr & ~0x3F, after.control) != \
                    (setting.mxcsr & ~0x3F, setting.control):
                failures.append((detail, "control changed"))
            if (after.mxcsr & sticky) != sticky or (after.status & sticky) != sticky:
                failures.append((detail, "existing sticky cleared"))
            if kind == "success":
                if outcome[0] != "ok":
                    failures.append((detail, f"successful call became {outcome[0]}"))
                    continue
                result = outcome[1]
                output = result.output if observe else result
                try:
                    assert_output(self, output, expected)
                    if observe:
                        assert_trace(self, result, expected)
                except AssertionError as error:
                    failures.append((detail, str(error)))
            elif outcome[0] != "value-error":
                failures.append((detail, f"expected runtime/reject, got {outcome[0]}"))
        self.assertEqual(failures, [], repr(failures))


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_returns_nonzero(self):
        code, output, _ = self.invoke(["--suite", "combination", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_error_and_skip_controls_return_nonzero(self):
        for control in ("error", "skip"):
            with self.subTest(control=control):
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
        description="P0038 attention projection Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0038 skip control")
                raise RuntimeError("P0038 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                                   for case in SUITES[arguments.suite])
        if arguments.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(selector_text in test.id() for selector_text in arguments.case))
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
