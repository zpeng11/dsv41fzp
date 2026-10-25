#!/usr/bin/env python3
"""P0045 directed Python Engram-consumption acceptance.

Numeric truth comes from tests/attn/engram_expected.py, which rebuilds the
chain from accepted expectation components and never imports ref/engram.py.
A small real D=32/C=3/J=32 chain covers dequantization + FP8 wkv + gating; the
full model shape is only a controlled wiring probe (scripted _prepare, dequant
and wkv) and does not claim numeric parity.  Fault tests make the actual core
complete a wrong calculation through patched dependencies and compare against
the same-case independent faulty baseline, not merely a rejection.

Entry points:
    python3 tests/attn/test_engram.py
    python3 tests/attn/test_engram.py --suite combination|contract|environment
    python3 tests/attn/test_engram.py --case <name substring>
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
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import engram_expected as expected  # noqa: E402
from ref import engram as impl  # noqa: E402
from ref.dequant import Tensor  # noqa: E402

MARKER = "P0045_ENGRAM_CASES"
TINY = impl._Shape(4, 32, 3, 32, impl._MODEL.t)
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
NAN32 = 0x7FC00001

CODES = (0x30, 0xB0, 0x38, 0xB8, 0x40, 0xC0, 0x28, 0xA8, 0x50, 0xD0, 0x00, 0x80)
RESIDUAL = (0x3F80, 0xBF80, 0x3F00, 0xBF00, 0x0000, 0x8000, 0x4000, 0xC000,
            0x3E80, 0xBE80, 0x4040, 0xC040)
GATE = (0x3F80, 0xBF80, 0x3F00, 0xBF00, 0x3E00, 0xBE00, 0x4000, 0xC000,
        0x0000, 0x8000, 0x3D80, 0xBD80)
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))


def matrix(shape, seed=1, code_anchor=CODES):
    n, k = (shape.h + 1) * shape.d, shape.c * shape.j
    codes = tuple(code_anchor[(row * 5 + col * 3 + col // 7 + seed)
                              % len(code_anchor)]
                  for row in range(n) for col in range(k))
    scales = tuple(0x7A + (band * 3 + col + seed) % 4
                   for band in range(n // 32) for col in range(k // 32))
    return impl.FP8Matrix(n, k, codes, scales)


def standard_args(shape=TINY, *, zero_q=False):
    """Mixed-sign small fixture with signed-zero rows and 12 distinct values."""
    code_row = tuple(CODES[(index * 5 + 1) % len(CODES)]
                     for index in range(shape.c * shape.j))
    scales = tuple(0x7A + (column * 3 + block + 1) % 4
                   for column in range(shape.c)
                   for block in range(shape.j // 32))
    residual = tuple(RESIDUAL[(index * 5 + 1) % len(RESIDUAL)]
                     for index in range(shape.h * shape.d))
    q = list(GATE[(index * 7 + 1) % len(GATE)] for index in range(shape.h * shape.d))
    if zero_q:
        q = [0] * len(q)
    else:
        for copy in range(shape.h):
            if copy % 2:
                for index in range(copy * shape.d, (copy + 1) * shape.d):
                    q[index] ^= 0x8000
    k = tuple(GATE[(index * 11 + 2) % len(GATE)]
              for index in range(shape.h * shape.d))
    hash_ids = tuple((5, 1, 5, 9)[index] for index in range(shape.c))
    return (residual, hash_ids, code_row, scales, matrix(shape), tuple(q), k)


def params(values):
    residual, hash_ids, w_codes, scales, wkv, q, k = values
    return impl.EngramParams(
        impl.EngramRows(hash_ids, w_codes, scales), wkv, q, k)


_BASELINES = {}


def baseline(shape=TINY, *, zero_q=False):
    key = (shape, zero_q)
    if key not in _BASELINES:
        values = standard_args(shape, zero_q=zero_q)
        _BASELINES[key] = (
            values,
            expected.expected_chain(
                *values, shape=shape,
            ),
        )
    return _BASELINES[key]


def run_ordinary(values, shape=TINY):
    return impl._evaluate(values[0], params(values), shape=shape, observe=False)


def run_trace(values, shape=TINY):
    return impl._evaluate(values[0], params(values), shape=shape, observe=True)


def assert_output(test, result, wanted):
    test.assertIs(type(result), tuple)
    test.assertEqual(result, wanted[expected.OUTPUT_FIELD])


def assert_trace(test, trace, wanted):
    test.assertIsInstance(trace, impl.EngramTrace)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(trace)),
                     expected.TRACE_FIELDS)
    test.assertTrue(getattr(type(trace), "__dataclass_params__").frozen)
    for name in expected.TRACE_FIELDS:
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), wanted[name], name)


class CombinationTests(unittest.TestCase):
    def test_small_real_chain_matches_independent_trace(self):
        values, wanted = baseline()
        ordinary, traced = run_ordinary(values), run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output_bf16, ordinary)
        self.assertEqual(len(ordinary), TINY.h * TINY.d)
        self.assertEqual(len(traced.rows_bf16), TINY.c * TINY.j)
        self.assertEqual(len(traced.kv_bf16), (TINY.h + 1) * TINY.d)
        self.assertEqual(len(traced.merged_bits), TINY.h * TINY.d)
        for name in ("h_mean_bits", "h_denominator_bits", "h_inverse_bits",
                     "key_mean_bits", "key_denominator_bits", "key_inverse_bits",
                     "rstd_bits", "dot_accumulator_bits", "dot_rstd_bits",
                     "dot_bits", "sqrt_bits", "gate_bits"):
            self.assertEqual(len(getattr(traced, name)), TINY.h, name)
        self.assertNotEqual(ordinary, values[0])
        self.assertIn(0x0000, traced.rows_bf16)
        self.assertGreater(len(set(traced.kv_bf16[TINY.h * TINY.d:])), 1)

    def test_signed_root_clamp_and_shared_value(self):
        values, wanted = baseline()
        traced = run_trace(values)
        signs = [bool(bits & 0x80000000) for bits in traced.dot_bits]
        self.assertIn(True, signs)
        self.assertIn(False, signs)
        for root, dot, gate in zip(traced.sqrt_bits, traced.dot_bits,
                                   traced.gate_bits):
            self.assertFalse(root & 0x80000000)
            signed = root | (dot & 0x80000000)
            self.assertEqual(gate, expected.mhc_expected.sigmoid_bits(signed))
        self.assertTrue(any(gate < 0x3F000000 for gate in traced.gate_bits))
        self.assertTrue(any(gate > 0x3F000000 for gate in traced.gate_bits))
        flat = TINY.h * TINY.d
        self.assertEqual(traced.kv_bf16[:flat], wanted["kv_bf16"][:flat])
        self.assertEqual(traced.kv_bf16[flat:], wanted["kv_bf16"][flat:])

    def test_clamp_neighborhood_uses_floor_not_half_gate(self):
        values, wanted = baseline(zero_q=True)
        traced = run_trace(values)
        floor = expected.clamp_bits()
        root = expected.sqrt_bits(floor)
        self.assertTrue(all(dot == 0 for dot in traced.dot_bits))
        self.assertEqual(traced.sqrt_bits, (root,) * TINY.h)
        self.assertEqual(traced.gate_bits,
                         (expected.mhc_expected.sigmoid_bits(root),) * TINY.h)
        self.assertGreater(traced.gate_bits[0], 0x3F000000)
        assert_trace(self, traced, wanted)
        omitted = expected.expected_chain(*values, shape=TINY, fault="omit-clamp")
        self.assertEqual(omitted["sqrt_bits"], (0,) * TINY.h)
        self.assertEqual(omitted["gate_bits"], (0x3F000000,) * TINY.h)

    def test_clamp_adjacent_encodings_at_controlled_dot_seam(self):
        values, _ = baseline()
        floor = expected.clamp_bits()
        real_multiply = impl._multiply
        for magnitude in (0, floor - 1, floor, floor + 1):
            for sign in (0, 0x80000000):
                bits = magnitude | sign
                with self.subTest(dot=hex(bits)):
                    def controlled_dot(left, right, stage):
                        if stage == "scaled dot":
                            return bits
                        return real_multiply(left, right, stage)

                    with patch.object(impl, "_multiply", side_effect=controlled_dot):
                        trace = run_trace(values)
                    _, root, _, gate = expected.expected_gate(bits)
                    self.assertEqual(trace.dot_bits, (bits,) * TINY.h)
                    self.assertEqual(trace.sqrt_bits, (root,) * TINY.h)
                    self.assertEqual(trace.gate_bits, (gate,) * TINY.h)

    def test_cancellation_rounding_at_controlled_projection_seam(self):
        shape = impl._Shape(1, 32, 1, 32, 2)
        ones = (0x3F80,) * shape.d
        q = (0x4B80, 0x3F80, 0xCB80) + (0,) * (shape.d - 3)
        matrix_value = impl.FP8Matrix(64, 32, (0,) * (64 * 32), (127,) * 2)
        values = (ones, (1,), (0,) * 32, (127,), matrix_value, q, ones)
        kv = ones + ones
        real_sum = impl._sum
        terms = [expected.mhc_expected.mul_bits(bits << 16, 0x3F800000)
                 for bits in q]
        correct = expected.mhc_expected.sequential_sum(terms)
        reversed_sum = expected.mhc_expected.sequential_sum(terms[::-1])
        self.assertEqual(correct, 0)
        self.assertEqual(reversed_sum, 0x3F800000)

        def reverse_dot(items, stage):
            if stage == "dot prefix sum":
                items = tuple(items)[::-1]
            return real_sum(items, stage)

        with patch.object(impl, "fp8_linear", return_value=kv):
            ordinary = run_ordinary(values, shape)
            trace = run_trace(values, shape)
            with patch.object(impl, "_sum", side_effect=reverse_dot):
                wrong = run_trace(values, shape)
        self.assertEqual(trace.output_bf16, ordinary)
        self.assertEqual(trace.dot_accumulator_bits, (correct,))
        self.assertEqual(wrong.dot_accumulator_bits, (reversed_sum,))
        inverse = expected.mhc_expected.rsqrt_bits(expected.fp32(
            Fraction(1) + expected.NORM_EPS))
        rstd = expected.mhc_expected.mul_bits(inverse, inverse)
        scale = expected.fixed_scale(shape.d)
        for result, accumulator in ((trace, correct), (wrong, reversed_sum)):
            dot = expected.mhc_expected.mul_bits(
                expected.mhc_expected.mul_bits(accumulator, rstd), scale)
            _, root, _, gate = expected.expected_gate(dot)
            self.assertEqual(result.dot_bits, (dot,))
            self.assertEqual(result.sqrt_bits, (root,))
            self.assertEqual(result.gate_bits, (gate,))
            merged = expected.mhc_expected.add_bits(
                0x3F800000, expected.mhc_expected.mul_bits(gate, 0x3F800000))
            self.assertEqual(result.merged_bits, (merged,) * shape.d)
            self.assertEqual(result.output_bf16,
                             (expected.bf16_of(merged),) * shape.d)
        self.assertNotEqual(trace.gate_bits, wrong.gate_bits)
        self.assertNotEqual(trace.merged_bits, wrong.merged_bits)

    def test_column_order_and_scale_pairing(self):
        values, wanted = baseline()
        self.assertEqual(len(values[2]), TINY.c * TINY.j)
        for label in ("column-reverse", "scale-column-offset"):
            with self.subTest(fault=label):
                faulty = expected.expected_chain(
                    *values, shape=TINY, fault=label)
                self.assertNotEqual(faulty["rows_bf16"], wanted["rows_bf16"])
                self.assertNotEqual(faulty["kv_bf16"], wanted["kv_bf16"])
                self.assertNotEqual(faulty[expected.OUTPUT_FIELD],
                                    wanted[expected.OUTPUT_FIELD])

    def test_ordinary_and_trace_share_the_same_core(self):
        values, wanted = baseline()
        calls = {"dequant": 0, "linear": 0}
        real_dequant, real_linear = impl.dequantize_engram, impl.fp8_linear

        def counted_dequant(*args, **options):
            calls["dequant"] += 1
            return real_dequant(*args, **options)

        def counted_linear(*args, **options):
            calls["linear"] += 1
            return real_linear(*args, **options)

        with patch.object(impl, "dequantize_engram", side_effect=counted_dequant), \
                patch.object(impl, "fp8_linear", side_effect=counted_linear):
            ordinary, traced = run_ordinary(values), run_trace(values)
        self.assertEqual(calls, {"dequant": 2, "linear": 2})
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output_bf16, ordinary)

    def test_trace_is_frozen(self):
        trace = run_trace(baseline()[0])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.gate_bits = ()


class WiringFaultTests(unittest.TestCase):
    """Every injected fault is executed by the real core, not just by the expectation."""

    @staticmethod
    def faulted(fault):
        """Return (patched core call, independent faulty baseline) for one wiring fault."""
        values, wanted = baseline()
        residual, hash_ids, w_codes, scales, wkv, q, k = values
        real_dequant, real_linear = impl.dequantize_engram, impl.fp8_linear
        real_multiply, real_sum, real_prepare = impl._multiply, impl._sum, impl._prepare
        real_divide, real_sigmoid = impl._divide, impl._sigmoid_fp32_bits
        real_sqrt = impl._sqrt_fp32_bits

        def patch_dequant(kind):
            def wrapper(data, factors, *, output):
                if kind == "column-reverse":
                    result = real_dequant(data, factors, output=output)
                    columns, width = data.shape
                    stride = width // 32
                    rows = []
                    for column in range(columns - 1, -1, -1):
                        rows.extend(result.data[column * width:(column + 1) * width])
                    return Tensor(tuple(rows), (columns, width))
                columns, width = data.shape
                stride = width // 32
                shifted = []
                for column in range(columns):
                    source = (column + 1) % columns
                    shifted.extend(factors.data[source * stride:(source + 1) * stride])
                return real_dequant(data, Tensor(tuple(shifted), (columns, stride)),
                                    output=output)
            return patch.object(impl, "dequantize_engram", side_effect=wrapper)

        def patch_linear(kind):
            def wrapper(input_bits, descriptor):
                kv = real_linear(input_bits, descriptor)
                flat = TINY.h * TINY.d
                if kind == "value-split-offset":
                    return kv[:flat] + kv[flat - 1:len(kv) - 1]
                return kv[:flat] + (kv[flat],) * (len(kv) - flat)
            return patch.object(impl, "fp8_linear", side_effect=wrapper)

        def patch_multiply(stage, mode):
            def wrapper(left, right, name):
                if name == stage:
                    return left if mode == "left" else right
                return real_multiply(left, right, name)
            return patch.object(impl, "_multiply", side_effect=wrapper)

        def patch_sum():
            def wrapper(values, stage="reduction prefix sum"):
                if stage == "dot prefix sum":
                    return real_sum(tuple(values)[::-1], stage)
                return real_sum(values, stage)
            return patch.object(impl, "_sum", side_effect=wrapper)

        def patch_divide():
            def wrapper(numerator, denominator, stage):
                if stage in ("residual mean", "key mean"):
                    return real_divide(
                        numerator, impl._integer_bits(TINY.h * TINY.d), stage)
                return real_divide(numerator, denominator, stage)
            return patch.object(impl, "_divide", side_effect=wrapper)

        def patch_sigmoid(mode):
            def wrapper(bits):
                if mode == "drop-sign":
                    return real_sigmoid(bits & 0x7FFFFFFF)
                return 0x3F000000 if mode == "gate-half" else 0x3F800000
            return patch.object(impl, "_sigmoid_fp32_bits", side_effect=wrapper)

        def patch_prepare(kind):
            def wrapper(residual, descriptor, *, shape):
                prepared = list(real_prepare(residual, descriptor, shape=shape))
                index = 6 if kind == "q-identity" else 7
                prepared[index] = (0x3F80,) * (shape.h * shape.d)
                return tuple(prepared)
            return patch.object(impl, "_prepare", side_effect=wrapper)

        patchers = {
            "column-reverse": patch_dequant("column-reverse"),
            "scale-column-offset": patch_dequant("scale"),
            "value-split-offset": patch_linear("value-split-offset"),
            "shared-value-first": patch_linear("shared"),
            "single-rstd": patch_multiply("rstd", "left"),
            "omit-rstd": patch_multiply("dot rstd product", "left"),
            "omit-gate": patch_multiply("gated value", "right"),
            "reverse-reduction": patch_sum(),
            "mean-divisor-flat": patch_divide(),
            "drop-sign": patch_sigmoid("drop-sign"),
            "gate-half": patch_sigmoid("gate-half"),
            "gate-one": patch_sigmoid("gate-one"),
            "q-identity": patch_prepare("q-identity"),
            "k-identity": patch_prepare("k-identity"),
        }
        faulty_expected = expected.expected_chain(
            *values, shape=TINY, fault=fault)
        return patchers[fault], faulty_expected, wanted

    def test_completed_faults_match_independent_faulty_baseline(self):
        changed = {
            "column-reverse": ("rows_bf16",),
            "scale-column-offset": ("rows_bf16",),
            "value-split-offset": ("merged_bits",),
            "shared-value-first": ("merged_bits",),
            "single-rstd": ("rstd_bits", "dot_bits"),
            "omit-rstd": ("dot_rstd_bits", "dot_bits"),
            "omit-gate": ("merged_bits",),
            "mean-divisor-flat": ("h_mean_bits", "key_mean_bits"),
            "drop-sign": ("gate_bits",),
            "gate-half": ("gate_bits",),
            "gate-one": ("gate_bits",),
            "q-identity": ("dot_accumulator_bits",),
            "k-identity": ("dot_accumulator_bits",),
        }
        for fault, fields in changed.items():
            with self.subTest(fault=fault):
                patcher, faulty_expected, wanted = self.faulted(fault)
                with patcher:
                    trace = run_trace(baseline()[0])
                assert_trace(self, trace, faulty_expected)
                self.assertTrue(any(getattr(trace, name) != wanted[name]
                                    for name in fields), fault)
                expected_fields = tuple(getattr(trace, name)
                                        for name in expected.TRACE_FIELDS)
                self.assertNotEqual(
                    expected_fields,
                    tuple(wanted[name] for name in expected.TRACE_FIELDS))

    def test_clamp_omission_is_detected_on_the_floor_case(self):
        values, wanted = baseline(zero_q=True)
        floor = expected.clamp_bits()
        real_sqrt = impl._sqrt_fp32_bits

        def omit(bits):
            return 0 if bits == floor else real_sqrt(bits)

        faulty = expected.expected_chain(*values, shape=TINY, fault="omit-clamp")
        with patch.object(impl, "_sqrt_fp32_bits", side_effect=omit):
            trace = run_trace(values)
        assert_trace(self, trace, faulty)
        self.assertNotEqual(trace.sqrt_bits, wanted["sqrt_bits"])
        self.assertNotEqual(trace.gate_bits, wanted["gate_bits"])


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
        names = ("dequantize_engram", "fp8_linear", "_rsqrt_fp32_bits",
                 "_sigmoid_fp32_bits", "_sqrt_fp32_bits")
        return [patch.object(impl, name,
                             side_effect=NumericCallBeforePrecheck(name))
                for name in names]

    def call_disabled(self, values, error, shape=TINY):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        impl._evaluate(values[0], params(values), shape=shape,
                                       observe=observe)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_types_shapes_lengths_encoding_and_nonfinite_precede_numeric(self):
        values = standard_args()
        residual, hash_ids, w_codes, scales, wkv, q, k = values
        two_d = memoryview(bytearray(2 * len(residual))).cast(
            "H", shape=(len(residual), 1))
        shape_like = (4, TINY.d, TINY.c, TINY.j, TINY.t)
        cases = (
            ("shape-tuple", (residual, hash_ids, w_codes, scales, wkv, q, k),
             TypeError, shape_like),
            ("residual-type", (object(),) + values[1:], TypeError, TINY),
            ("residual-2d", (two_d,) + values[1:], TypeError, TINY),
            ("residual-length", (residual[:-1],) + values[1:], ValueError, TINY),
            ("residual-bool", (residual[:-1] + (True,),) + values[1:],
             TypeError, TINY),
            ("residual-nonfinite", (residual[:-1] + (INF16,),) + values[1:],
             ValueError, TINY),
            ("hash-length", (residual, hash_ids[:-1]) + values[2:],
             ValueError, TINY),
            ("hash-bool", (residual, hash_ids[:-1] + (True,)) + values[2:],
             TypeError, TINY),
            ("hash-negative", (residual, hash_ids[:-1] + (-1,)) + values[2:],
             ValueError, TINY),
            ("hash-limit", (residual, hash_ids[:-1] + (TINY.t,)) + values[2:],
             ValueError, TINY),
            ("codes-length", (residual, hash_ids, w_codes[:-1]) + values[3:],
             ValueError, TINY),
            ("codes-width", (residual, hash_ids, w_codes[:-1] + (256,)) + values[3:],
             ValueError, TINY),
            ("codes-nan", (residual, hash_ids, w_codes[:-1] + (0x7F,)) + values[3:],
             ValueError, TINY),
            ("scales-nan", (residual, hash_ids, w_codes, scales[:-1] + (0xFF,)) +
             values[4:], ValueError, TINY),
            ("wkv-shape", (residual, hash_ids, w_codes, scales,
                           dataclasses.replace(wkv, n=wkv.n + 32)) + values[5:],
             ValueError, TINY),
            ("q-length", values[:5] + (q[:-1], k), ValueError, TINY),
            ("k-nonfinite", values[:6] + (k[:-1] + (NAN16,),), ValueError, TINY),
            ("d-zero", values, ValueError, impl._Shape(4, 0, 3, 32, TINY.t)),
            ("d-not-multiple", values, ValueError,
             impl._Shape(4, 48, 3, 32, TINY.t)),
            ("j-not-multiple", values, ValueError,
             impl._Shape(4, 32, 3, 48, TINY.t)),
            ("d-limit", values, ValueError,
             impl._Shape(4, (1 << 24) + 32, 3, 32, TINY.t)),
            ("shape-bool", values, TypeError,
             impl._Shape(True, 32, 3, 32, TINY.t)),
        )
        for label, case_values, error, shape in cases:
            with self.subTest(case=label):
                self.call_disabled(case_values, error, shape=shape)

    def test_late_matrix_materials_precede_all_numeric_calls(self):
        values = standard_args()
        matrix_value = values[4]
        for field, last in (("w_codes", 0x7F), ("scale_b", 0xFF)):
            data = getattr(matrix_value, field)
            with self.subTest(field=field, error="content"):
                broken_matrix = dataclasses.replace(
                    matrix_value, **{field: data[:-1] + (last,)})
                broken = values[:4] + (broken_matrix,) + values[5:]
                self.call_disabled(broken, ValueError)
            with self.subTest(field=field, error="length"):
                broken_matrix = dataclasses.replace(
                    matrix_value, **{field: data[:-1]})
                broken = (ExplodingPayload(len(values[0])),) + values[1:4] + \
                    (broken_matrix,) + values[5:]
                self.call_disabled(broken, ValueError)
        q = values[5][:-1] + (INF16,)
        self.call_disabled(values[:5] + (q, values[6]), ValueError)

    def test_metadata_union_precedes_payload_snapshots(self):
        values = standard_args()
        residual, hash_ids, w_codes, scales, wkv, q, k = values
        trap = ExplodingPayload(len(residual))
        late = (
            ("q-length", (trap, hash_ids, w_codes, scales, wkv, q[:-1], k)),
            ("wkv-shape", (trap, hash_ids, w_codes, scales,
                           dataclasses.replace(wkv, k=wkv.k + 32), q, k)),
            ("hash-length", (trap, hash_ids[:-1], w_codes, scales, wkv, q, k)),
        )
        for label, case_values in late:
            with self.subTest(case=label):
                self.call_disabled(case_values, ValueError)
        with self.assertRaises(PayloadAccessBeforeMetadataError):
            impl._evaluate(trap, params(values), shape=TINY, observe=False)

    @staticmethod
    def mutable_values(values):
        mutable = list(values)
        sources = []
        for index in (0, 1, 2, 3):
            mutable[index] = list(mutable[index])
            sources.append(mutable[index])
        for index in (5, 6):
            mutable[index] = list(mutable[index])
            sources.append(mutable[index])
        matrix_value = mutable[4]
        mutable[4] = impl.FP8Matrix(
            matrix_value.n, matrix_value.k, list(matrix_value.w_codes),
            list(matrix_value.scale_b))
        sources.extend((mutable[4].w_codes, mutable[4].scale_b))
        return tuple(mutable), sources

    def test_full_snapshots_include_every_payload(self):
        values, wanted = baseline()
        for entry, assert_result in ((run_ordinary, assert_output),
                                     (run_trace, assert_trace)):
            with self.subTest(entry=entry.__name__):
                mutable, sources = self.mutable_values(values)
                before = tuple(tuple(source) for source in sources)
                real = impl.dequantize_engram
                fired = [False]

                def mutate_then_run(*args, **options):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real(*args, **options)

                with patch.object(impl, "dequantize_engram",
                                  side_effect=mutate_then_run):
                    result = entry(mutable)
                self.assertTrue(fired[0])
                assert_result(self, result, wanted)
                self.assertNotEqual(tuple(tuple(source) for source in sources),
                                    before)

    def test_entry_resnapshots_instead_of_trusting_the_descriptor(self):
        values = standard_args()
        mutable, _ = self.mutable_values(values)
        descriptor = params(mutable)
        descriptor.rows.w_codes[:] = [0x00] * len(descriptor.rows.w_codes)
        descriptor.rows.scales[:] = [0x7B] * len(descriptor.rows.scales)
        wanted = expected.expected_chain(
            mutable[0], mutable[1], tuple(descriptor.rows.w_codes),
            tuple(descriptor.rows.scales), mutable[4], mutable[5], mutable[6],
            shape=TINY)
        traced = impl._evaluate(mutable[0], descriptor, shape=TINY, observe=True)
        assert_trace(self, traced, wanted)
        self.assertNotEqual(wanted[expected.OUTPUT_FIELD],
                            baseline()[1][expected.OUTPUT_FIELD])

    def test_callers_unchanged_on_success_rejection_and_runtime_failure(self):
        values, _ = baseline()
        mutable, sources = self.mutable_values(values)
        before = tuple(tuple(source) for source in sources)
        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                if outcome == "success":
                    run_ordinary(mutable)
                elif outcome == "parameter":
                    broken = list(mutable)
                    broken[1] = broken[1][:-1] + [True]
                    with self.assertRaises(TypeError):
                        run_ordinary(tuple(broken))
                else:
                    broken = tuple(mutable[:4]) + (
                        impl.FP8Matrix(mutable[4].n, mutable[4].k,
                                       (0x7E,) * (mutable[4].n * mutable[4].k),
                                       (0xFE,) * len(mutable[4].scale_b)),
                        mutable[5], mutable[6])
                    with self.assertRaises(ValueError):
                        run_ordinary(broken)
                self.assertEqual(tuple(tuple(source) for source in sources),
                                 before)


class RuntimeBoundaryTests(unittest.TestCase):
    def test_row_dequantization_overflow_is_rejected_before_the_matrix(self):
        values = standard_args()
        codes = list(values[2])
        factors = list(values[3])
        codes[0], factors[0] = 0x7E, 0xFE
        broken = (values[0], values[1], tuple(codes), tuple(factors)) + values[4:]
        with patch.object(impl, "fp8_linear",
                          side_effect=NumericCallBeforePrecheck("fp8_linear")):
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaisesRegex(ValueError, "rows_bf16"):
                        impl._evaluate(broken[0], params(broken), shape=TINY,
                                       observe=observe)

    def test_matrix_overflow_is_rejected_before_the_gate(self):
        values = standard_args()
        descriptor = values[4]
        broken_matrix = impl.FP8Matrix(
            descriptor.n, descriptor.k, (0x7E,) * (descriptor.n * descriptor.k),
            (0xFE,) * len(descriptor.scale_b))
        broken = values[:4] + (broken_matrix,) + values[5:]
        guards = [patch.object(impl, name,
                               side_effect=NumericCallBeforePrecheck(name))
                  for name in ("_rsqrt_fp32_bits", "_sigmoid_fp32_bits",
                               "_sqrt_fp32_bits")]
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaisesRegex(ValueError, "kv_bf16"):
                        impl._evaluate(broken[0], params(broken), shape=TINY,
                                       observe=observe)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_finite_gate_operands_overflow_without_later_zero_rescue(self):
        values = standard_args()
        hidden = TINY.h * TINY.d
        q = (0x7F7F,) * hidden
        k = (0x7F7F,) * hidden
        broken = ((0,) * hidden,) + values[1:5] + (q, k)
        before = tuple(tuple(value) if isinstance(value, tuple) else value
                       for value in broken)
        with patch.object(impl, "EngramTrace",
                          side_effect=PartialResultPublished("trace")):
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaisesRegex(ValueError, "qk product"):
                        impl._evaluate(broken[0], params(broken), shape=TINY,
                                       observe=observe)
        self.assertEqual(broken, before)

    def test_certification_exhaustion_propagates_without_a_trace(self):
        values, _ = baseline()
        for name in ("_rsqrt_fp32_bits", "_sigmoid_fp32_bits",
                     "_sqrt_fp32_bits"):
            error = ArithmeticError(f"{name} exhausted")
            with self.subTest(stage=name):
                with patch.object(impl, name, side_effect=error), \
                        patch.object(impl, "EngramTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ArithmeticError) as caught:
                        run_ordinary(values)
                    self.assertIs(caught.exception, error)
                    with self.assertRaises(ArithmeticError):
                        run_trace(values)

    def test_stage_exceptions_propagate_without_partial_result(self):
        values, _ = baseline()
        for name in ("dequantize_engram", "fp8_linear"):
            error = ArithmeticError(f"{name} failed")
            real = getattr(impl, name)
            with self.subTest(stage=name):
                with patch.object(impl, name, side_effect=error), \
                        patch.object(impl, "EngramTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ArithmeticError) as caught:
                        run_ordinary(values)
                    self.assertIs(caught.exception, error)
                    with self.assertRaises(ArithmeticError):
                        run_trace(values)

    def test_success_has_no_nan(self):
        traced = run_trace(baseline()[0])
        for name in ("rows_bf16", "kv_bf16", "output_bf16"):
            for bits in getattr(traced, name):
                self.assertFalse((bits & 0x7F80) == 0x7F80 and (bits & 0x7F),
                                 f"{name} contains NaN")
        for name in expected.TRACE_FIELDS[3:]:
            for bits in getattr(traced, name):
                self.assertLess(bits & 0x7FFFFFFF, INF32,
                                f"{name} is not finite")


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL,
                         impl._Shape(4, 5120, 24, 256, 384_006_168))
        self.assertEqual(impl._MODEL.t, 384_006_168)

    def test_public_wrappers_select_model_and_core(self):
        sentinel = object()
        residual, payload = object(), object()
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.engram_consume(residual, payload), sentinel)
            core.assert_called_once_with(
                residual, payload, shape=impl._MODEL, observe=False)
            core.reset_mock()
            self.assertIs(impl.trace_engram_consume(residual, payload), sentinel)
            core.assert_called_once_with(
                residual, payload, shape=impl._MODEL, observe=True)

    def test_same_core_probe_at_patched_small_shape(self):
        values, wanted = baseline()
        with patch.object(impl, "_MODEL", TINY):
            ordinary = impl.engram_consume(values[0], params(values))
            traced = impl.trace_engram_consume(values[0], params(values))
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)

    def test_full_model_controlled_wiring_probe(self):
        """Only _prepare, dequantize_engram, fp8_linear and sigmoid are scripted."""
        shape = impl._MODEL
        hidden, flat = shape.d, shape.h * shape.d
        setup = {
            "dequant": 0,
            "linear": 0,
        }
        rows = (0x0000,) * (shape.c * shape.j)
        kv = (0x0000,) * flat + (0x3F80,) * shape.d
        residual = (0x3F80,) * flat
        q = (0x3F80,) * flat
        k = (0x3F80,) * flat
        descriptor = SimpleNamespace(n=(shape.h + 1) * shape.d,
                                     k=shape.c * shape.j)

        def prepare(value, payload, *, shape):
            self.assertIs(value, residual)
            self.assertIs(payload, sentinel_params)
            self.assertEqual(shape, impl._MODEL)
            return (impl._MODEL, (0,) * shape.c, (0x00,) * (shape.c * shape.j),
                    (0x7F,) * (shape.c * (shape.j // 32)), descriptor,
                    residual, q, k)

        def dequant(data, scales, *, output):
            setup["dequant"] += 1
            self.assertEqual(data.shape, (shape.c, shape.j))
            self.assertEqual(scales.shape, (shape.c, shape.j // 32))
            self.assertEqual(output, "bf16")
            return SimpleNamespace(data=rows)

        def linear(input_bits, matrix):
            setup["linear"] += 1
            self.assertEqual(tuple(input_bits), rows)
            self.assertIs(matrix, descriptor)
            return kv

        sentinel_params = object()
        with patch.object(impl, "_prepare", side_effect=prepare), \
                patch.object(impl, "dequantize_engram", side_effect=dequant), \
                patch.object(impl, "fp8_linear", side_effect=linear), \
                patch.object(impl, "_sigmoid_fp32_bits",
                             return_value=0x3F000000):
            ordinary = impl.engram_consume(residual, sentinel_params)
            traced = impl.trace_engram_consume(residual, sentinel_params)
        self.assertEqual(setup, {"dequant": 2, "linear": 2})
        self.assertEqual(ordinary, (0x3FC0,) * flat)
        self.assertEqual(traced.output_bf16, ordinary)
        self.assertEqual(traced.rows_bf16, rows)
        self.assertEqual(traced.kv_bf16, kv)
        self.assertEqual(len(traced.merged_bits), flat)
        self.assertEqual(len(traced.h_mean_bits), shape.h)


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
        """Real rows: code 0x38 x E8M0 0x00 lands on BF16 0x0040 (2^-127)."""
        codes = (0x38,) * (TINY.c * TINY.j)
        scales = (0x00,) * (TINY.c * (TINY.j // 32))
        n, k = (TINY.h + 1) * TINY.d, TINY.c * TINY.j
        zero = impl.FP8Matrix(n, k, (0x00,) * (n * k),
                              (0x7F,) * ((n // 32) * (k // 32)))
        residual = (0x3F80,) * (TINY.h * TINY.d)
        gates = (0x3F80,) * (TINY.h * TINY.d)
        return (residual, tuple(range(TINY.c)), codes, scales, zero, gates, gates)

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

        subnormal = self.subnormal_args()
        reference_ordinary = run_ordinary(subnormal)
        reference_trace = run_trace(subnormal)
        self.assertEqual(set(reference_trace.rows_bf16), {0x0040})
        reference_fields = tuple(getattr(reference_trace, name)
                                 for name in expected.TRACE_FIELDS)
        reject = list(subnormal)
        reject[1] = tuple(reject[1][:-1]) + (True,)
        reject = tuple(reject)

        def overflowing(input_bits, descriptor):
            return (INF16,) * descriptor.n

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
                for rounding in (0x0000, 0x2000, 0x4000, 0x6000):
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
                                ordinary = run_ordinary(subnormal)
                                traced = run_trace(subnormal)
                                with self.assertRaises(TypeError):
                                    run_ordinary(reject)
                                with patch.object(impl, "fp8_linear",
                                                  side_effect=overflowing):
                                    with self.assertRaises(ValueError):
                                        run_ordinary(subnormal)
                                for name in ("dequantize_engram", "fp8_linear"):
                                    with patch.object(
                                            impl, name,
                                            side_effect=ArithmeticError(name)):
                                        with self.assertRaises(ArithmeticError):
                                            run_ordinary(subnormal)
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

    def test_daz_does_not_flush_the_real_row_subnormal(self):
        """E4M3 0x38 x E8M0 0x00 is 2^-127 and must land on BF16 0x0040."""
        shape = impl._Shape(1, 32, 1, 32, 2)
        n, k = (shape.h + 1) * shape.d, shape.c * shape.j
        values = ((0,) * (shape.h * shape.d), (1,), (0x38,) * k, (0x00,),
                  impl.FP8Matrix(n, k, (0x00,) * (n * k),
                                 (0x7F,) * ((n // 32) * (k // 32))),
                  (0x3F80,) * (shape.h * shape.d),
                  (0x3F80,) * (shape.h * shape.d))

        def run():
            descriptor = params(values)
            return impl._evaluate(values[0], descriptor, shape=shape, observe=True)

        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        baseline_fields = None
        try:
            for mode in (0x0000, 0x0040, 0x8000, 0x8040):
                setting = self.Fenv.from_buffer_copy(bytes(saved))
                setting.mxcsr = 0x1F80 | mode
                setting.control = (setting.control & ~0xC00) | 0x3F
                self.assertEqual(library.fesetenv(ctypes.byref(setting)), 0)
                trace = run()
                fields = tuple(getattr(trace, name)
                               for name in expected.TRACE_FIELDS)
                with self.subTest(daz=bool(mode & 0x0040), ftz=bool(mode & 0x8000)):
                    self.assertEqual(set(trace.rows_bf16), {0x0040})
                    self.assertEqual(trace.output_bf16,
                                     (0x0000,) * (shape.h * shape.d))
                    if baseline_fields is None:
                        baseline_fields = fields
                    else:
                        self.assertEqual(fields, baseline_fields)
        finally:
            self.assertEqual(library.fesetenv(ctypes.byref(saved)), 0)

    def test_trace_rejection_and_runtime_representatives(self):
        subnormal = self.subnormal_args()
        reject = list(subnormal)
        reject[1] = tuple(reject[1][:-1]) + (True,)
        with self.assertRaises(TypeError):
            run_trace(tuple(reject))
        with patch.object(impl, "fp8_linear",
                          side_effect=lambda input_bits, descriptor:
                          (INF16,) * descriptor.n):
            with self.assertRaises(ValueError):
                run_trace(subnormal)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_and_controls_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "combination", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)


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


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="P0045 Engram-consumption Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0045 skip control")
                raise RuntimeError("P0045 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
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
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
