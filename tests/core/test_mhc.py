#!/usr/bin/env python3
"""P0035 directed mHC / RMSNorm slow-reference acceptance.

Only this module is collected by its CLI.  Expectations come from
tests/core/mhc_expected.py: exact Fraction arithmetic, the frozen FP32/BF16
encoding searches of test_formats, and certified exp/sigmoid/rsqrt intervals.
No expectation calls a ref/mhc.py helper, Decimal exp, or libm, and each later
stage consumes only the expected bits of the earlier stage.
"""

import argparse
import ctypes
import dataclasses
import decimal
import platform
import sys
import unittest
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import mhc_expected as expected
import test_formats as fmt
from ref import mhc as impl

H = expected.H
T = expected.T
ROWS = expected.ROWS
HIDDEN = 4
FLAT = ROWS * H * HIDDEN
NORM_EPS = expected.NORM_EPS
HC_EPS = expected.HC_EPS


def fp32(exact, negative_zero=False):
    return expected.fp32(exact, negative_zero)


def bf16(exact, negative_zero=False):
    return fmt.nearest_bf16_bits(fp32(exact, negative_zero))


def finite32(bits):
    return (bits & 0x7FFFFFFF) < 0x7F800000


def finite16(bits):
    return (bits & 0x7F80) != 0x7F80


def subnormal32(bits):
    return 0 < (bits & 0x7FFFFFFF) < 0x00800000


def subnormal16(bits):
    return 0 < (bits & 0x7FFF) < 0x0080


def decimal_state(context):
    return (context.prec, context.Emin, context.Emax, context.rounding,
            dict(context.traps), dict(context.flags))


def compare_record(test, got, wanted, fields, prefix=""):
    for name in fields:
        test.assertEqual(getattr(got, name), wanted[name], prefix + name)


def compare_mixes(test, got, wanted, prefix=""):
    for name in expected.MIXES_FIELDS:
        if name == "split":
            compare_record(test, got.split, wanted["split"],
                           expected.SPLIT_FIELDS, prefix + "split.")
        else:
            test.assertEqual(getattr(got, name), wanted[name], prefix + name)


def mix_fixture(depth=HIDDEN):
    residual = tuple(bf16(Fraction((h + 1) * (d + 1) - 8, 16))
                     for h in range(H) for d in range(depth))
    fn = tuple(fp32(Fraction((index % 7) - 3, 32) + Fraction(((index + k) % 5) - 2, 64))
               for index in range(ROWS) for k in range(H * depth))
    scale = (fp32(Fraction(3, 2)), fp32(Fraction(1)), fp32(Fraction(-1)))
    base = tuple(fp32(Fraction((index % 5) - 2, 2)) for index in range(ROWS))
    return residual, fn, scale, base


def rms_fixture():
    x = tuple(bf16(Fraction(v)) for v in (1, -2, Fraction(1, 2), 0, 3))
    weight = tuple(bf16(Fraction(v)) for v in (1, Fraction(-1, 4), 2, Fraction(3, 2), -3))
    return x, weight


def small_mixes():
    """Pre/post/comb mixes spanning sigmoid and exp tails."""
    pre = [-200, -1, 0, 200]
    post = [0, -100, 100, 3]
    comb = ((0, -103, -104, -105),
            (-10, -10, -10, -10),
            (-200, -150, Fraction(-1, 2), 0),
            (-1000, -50, -20, Fraction(-1, 2)))
    values = [fp32(Fraction(v)) for v in pre + post]
    values += [fp32(Fraction(v)) for row in comb for v in row]
    scale = (fp32(Fraction(1)), fp32(Fraction(1)), fp32(Fraction(1)))
    base = tuple(fp32(Fraction(0)) for _ in range(ROWS))
    return tuple(values), scale, base


def params(depth, rows, scale, base):
    return impl.HcParams(depth, rows, scale, base)


def forge_params(dimension, fn, scale, base):
    """Bypass HcParams construction to model a descriptor the entry must revalidate."""
    forged = object.__new__(impl.HcParams)
    object.__setattr__(forged, "dim", dimension)
    object.__setattr__(forged, "fn_bits", fn)
    object.__setattr__(forged, "scale_bits", scale)
    object.__setattr__(forged, "base_bits", base)
    return forged


def assert_rms(test, x, weight):
    wanted = expected.expected_rms_norm(x, weight)
    trace = impl.trace_rms_norm(x, weight)
    test.assertTrue(dataclasses.is_dataclass(trace))
    compare_record(test, trace, wanted, expected.RMS_FIELDS)
    test.assertEqual(impl.rms_norm(x, weight), wanted["output"])
    return wanted


def assert_mixes(test, residual, rows, scale, base):
    wanted = expected.expected_hc_mixes(residual, rows, scale, base)
    trace = impl.trace_hc_mixes(residual, params(len(residual) // H, rows, scale, base))
    compare_mixes(test, trace, wanted)
    test.assertEqual(impl.hc_mixes(residual, params(len(residual) // H, rows, scale, base)),
                     wanted["output"])
    return wanted


def assert_split(test, mixes, scale, base):
    wanted = expected.expected_split_sinkhorn(mixes, scale, base)
    trace = impl.trace_hc_split_sinkhorn(mixes, scale, base)
    compare_record(test, trace, wanted, expected.SPLIT_FIELDS)
    test.assertEqual(impl.hc_split_sinkhorn(mixes, scale, base), wanted["output"])
    return wanted


class ExpectationTests(unittest.TestCase):
    def test_epsilon_constants_and_nonlinear_anchors(self):
        self.assertEqual(fp32(NORM_EPS), 0x1E3CE508)
        self.assertEqual(fp32(HC_EPS), 0x358637BD)
        self.assertEqual(expected.rsqrt_bits(fp32(Fraction(1))), 0x3F800000)
        self.assertEqual(expected.rsqrt_bits(fp32(Fraction(4))), 0x3F000000)
        self.assertEqual(expected.exp_bits(fp32(Fraction(0))), 0x3F800000)
        self.assertEqual(expected.sigmoid_bits(fp32(Fraction(0))), 0x3F000000)
        self.assertEqual(bf16(Fraction(1)), 0x3F80)
        self.assertEqual(expected.bf16_of(fp32(Fraction(1))), 0x3F80)
        self.assertEqual(expected.bf16_of(0x3F808000), 0x3F80)
        self.assertEqual(expected.bf16_of(0x7F7FFFFF), 0x7F80)

    def test_separate_epsilon_roles(self):
        self.assertNotEqual(expected.rsqrt_bits(fp32(NORM_EPS)),
                            expected.rsqrt_bits(fp32(HC_EPS)))
        self.assertNotEqual(fp32(NORM_EPS), fp32(HC_EPS))


class NonlinearTests(unittest.TestCase):
    def test_rsqrt_grid_subnormals_and_powers(self):
        cases = (0x00800000, 0x3F800000, 0x40000000, 0x40800000, 0x4B000000,
                 0x7F7FFFFF, 0x00000001, 0x3FC00000)
        for bits in cases:
            with self.subTest(bits=hex(bits)):
                result = expected.rsqrt_bits(bits)
                self.assertTrue(finite32(result))
                self.assertGreater(result, 0)
                grid = fmt.expected_binary(result, 23)
                self.assertLessEqual(grid * grid * expected.value(bits), Fraction(2))
        self.assertEqual(expected.rsqrt_bits(0x3F800000), 0x3F800000)
        self.assertEqual(expected.rsqrt_bits(0x40800000), 0x3F000000)

    def test_rsqrt_squared_midpoint_even_rule(self):
        for lower in (0x3F800000, 0x40000000, 0x3D800000, 0x4B000000):
            upper = lower + 1
            midpoint = (fmt.expected_binary(lower, 23)
                        + fmt.expected_binary(upper, 23)) / 2
            tie = expected._rsqrt_fraction(1 / (midpoint * midpoint))
            self.assertEqual(tie, lower if lower % 2 == 0 else upper, hex(lower))
        with self.assertRaises(ValueError):
            expected._rsqrt_fraction(Fraction(-1))
        with self.assertRaises(ValueError):
            expected.rsqrt_bits(0x80000000)

    def test_exp_and_sigmoid_certified_bounds_monotone(self):
        arguments = (0, -1, -2, -10, -50, -103, -104, -105, -200, -1000)
        previous = None
        for value in arguments:
            bits = fp32(Fraction(value))
            with self.subTest(bits=hex(bits)):
                result = expected.exp_bits(bits)
                if previous is not None:
                    self.assertLessEqual(result, previous)
                previous = result
        self.assertEqual(expected.exp_bits(fp32(Fraction(-105))), 0)
        self.assertEqual(expected.exp_bits(fp32(Fraction(-1000))), 0)
        self.assertEqual(expected.sigmoid_bits(fp32(Fraction(-1))),
                         expected.sigmoid_bits(fp32(Fraction(-1))))
        self.assertEqual(expected.sigmoid_bits(fp32(Fraction(1000))), 0x3F800000)
        self.assertEqual(expected.sigmoid_bits(fp32(Fraction(-1000))), 0)
        with self.assertRaises(ValueError):
            expected.exp_bits(fp32(Fraction(1)))
        with self.assertRaises(ArithmeticError):
            expected._round_interval((Fraction(1), Fraction(2)))


class StageTests(unittest.TestCase):
    def test_rms_norm_complete_trace_and_ordinary(self):
        x, weight = rms_fixture()
        wanted = assert_rms(self, x, weight)
        self.assertEqual(tuple(type(b) for b in wanted["output"]), (int,) * len(x))
        self.assertEqual(len(wanted["normalized_bits"]), len(x))

    def test_rms_norm_zero_stream_uses_epsilon_and_nonuniform_weight(self):
        x = (bf16(0),) * 3
        weight = (bf16(Fraction(1)), bf16(Fraction(2)), bf16(Fraction(3)))
        wanted = assert_rms(self, x, weight)
        self.assertEqual(wanted["mean_bits"], 0)
        self.assertEqual(wanted["denominator_bits"], fp32(NORM_EPS))
        self.assertEqual(wanted["inverse_bits"], expected.rsqrt_bits(fp32(NORM_EPS)))
        self.assertEqual(wanted["output"], (0,) * 3)

    def test_rms_norm_tiny_stream_epsilon_dominates(self):
        x = (bf16(fmt.power2(-70)),) * 2
        weight = (bf16(Fraction(1)), bf16(Fraction(1)))
        wanted = assert_rms(self, x, weight)
        self.assertNotEqual(wanted["denominator_bits"], wanted["mean_bits"])
        self.assertGreater(wanted["inverse_bits"], 0x4F000000)
        faulty = expected.expected_rms_norm(x, weight, fault="omit-eps")
        self.assertNotEqual(faulty["denominator_bits"], wanted["denominator_bits"])

    def test_rms_norm_product_overflow_fail_closed(self):
        x = (0x7F7F,)
        weight = (bf16(Fraction(1)),)
        for entry in (impl.rms_norm, impl.trace_rms_norm):
            with self.subTest(entry=entry.__name__):
                with self.assertRaises(ValueError):
                    entry(x, weight)

    def test_hc_mixes_complete_trace_stage_flow(self):
        residual, rows, scale, base = mix_fixture()
        wanted = assert_mixes(self, residual, rows, scale, base)
        self.assertEqual(wanted["split"]["output"][:2], wanted["output"][:2])
        self.assertEqual(len(wanted["split"]["iteration_row_comb_bits"]), T - 1)
        self.assertEqual(wanted["split"]["output"][2],
                         wanted["split"]["iteration_column_comb_bits"][-1])

    def test_hc_mixes_projection_and_axis_order(self):
        residual, rows, scale, base = mix_fixture()
        wanted = assert_mixes(self, residual, rows, scale, base)
        for fault, field in (("mean-over-hidden", "mixes_bits"),
                             ("premature-bf16", "mixes_bits")):
            with self.subTest(fault=fault):
                wrong = expected.expected_hc_mixes(residual, rows, scale, base, fault=fault)
                self.assertNotEqual(wrong[field], wanted[field])

    def test_hc_mixes_projection_order_cancellation(self):
        zero = (fp32(Fraction(0)),) * (H * HIDDEN)
        first = (fp32(Fraction(2) ** 24), fp32(Fraction(1)),
                 fp32(-Fraction(2) ** 24)) + (fp32(Fraction(0)),) * (H * HIDDEN - 3)
        fn = first + zero * (ROWS - 1)
        residual = (bf16(Fraction(1)),) * 3 + (bf16(Fraction(0)),) * (H * HIDDEN - 3)
        scale = (fp32(Fraction(1)), fp32(Fraction(1)), fp32(Fraction(1)))
        base = tuple(fp32(Fraction(0)) for _ in range(ROWS))
        wanted = assert_mixes(self, residual, fn, scale, base)
        self.assertEqual(wanted["linear_bits"][0], 0)
        trace = impl.trace_hc_mixes(residual, params(HIDDEN, fn, scale, base))
        self.assertEqual(trace.linear_bits[0], 0)
        wrong = expected.expected_hc_mixes(residual, fn, scale, base,
                                           fault="reverse-projection")
        self.assertEqual(wrong["linear_bits"][0], fp32(Fraction(1)))
        self.assertNotEqual(wrong["linear_bits"], wanted["linear_bits"])
        self.assertNotEqual(wrong["linear_bits"][0], trace.linear_bits[0])

    def test_hc_split_sinkhorn_complete_trace(self):
        mixes, scale, base = small_mixes()
        assert_split(self, mixes, scale, base)
        residual, rows, sc, bs = mix_fixture()
        want_mixes = expected.expected_hc_mixes(residual, rows, sc, bs)["mixes_bits"]
        assert_split(self, want_mixes, sc, bs)

    def test_sinkhorn_nonuniform_matrix_row_and_column_sums(self):
        mixes, scale, base = small_mixes()
        wanted = assert_split(self, mixes, scale, base)
        self.assertEqual(len(wanted["iteration_row_comb_bits"]), T - 1)
        for matrix in wanted["iteration_column_comb_bits"]:
            total = Fraction(0)
            for entry in matrix:
                total += expected.value(entry)
            self.assertGreater(total, 0)

    def test_hc_pre_and_post_complete_trace(self):
        residual, rows, scale, base = mix_fixture()
        mixes = expected.expected_hc_mixes(residual, rows, scale, base)
        pre = mixes["output"][0]
        post = mixes["output"][1]
        comb = mixes["output"][2]
        wanted_pre = expected.expected_hc_pre(residual, pre)
        trace_pre = impl.trace_hc_pre(residual, pre)
        compare_record(self, trace_pre, wanted_pre, expected.PRE_FIELDS)
        self.assertEqual(impl.hc_pre(residual, pre), wanted_pre["output"])

        x = tuple(bf16(Fraction(d + 1, 4)) for d in range(HIDDEN))
        wanted_post = expected.expected_hc_post(x, residual, post, comb)
        trace_post = impl.trace_hc_post(x, residual, post, comb)
        compare_record(self, trace_post, wanted_post, expected.POST_FIELDS)
        self.assertEqual(impl.hc_post(x, residual, post, comb), wanted_post["output"])

    def test_nonuniform_mix_direction_and_post_terms(self):
        residual, rows, scale, base = mix_fixture()
        mixes = expected.expected_hc_mixes(residual, rows, scale, base)
        post, comb = mixes["output"][1], mixes["output"][2]
        x = tuple(bf16(Fraction(d - 1, 2)) for d in range(HIDDEN))
        wanted = expected.expected_hc_post(x, residual, post, comb)
        swapped = expected.expected_hc_post(x, residual, post, comb,
                                            fault="comb-transpose")
        row_major = tuple(comb[j * H + k] for j in range(H) for k in range(H))
        transposed = tuple(comb[k * H + j] for j in range(H) for k in range(H))
        self.assertNotEqual(row_major, transposed)
        self.assertNotEqual(swapped["merged_bits"], wanted["merged_bits"])
        self.assertNotEqual(expected.expected_hc_post(x, residual, post, comb,
                                                      fault="omit-residual")["merged_bits"],
                            wanted["merged_bits"])

    def test_final_bf16_inf_is_allowed_and_rejected_on_reentry(self):
        residual = (bf16(0),) * (H * HIDDEN)
        post = (fp32(Fraction(1842, 100) * 10 ** 18),) * H
        comb = (fp32(Fraction(0)),) * (H * H)
        x = (bf16(Fraction(2) ** 64),) * HIDDEN
        wanted = expected.expected_hc_post(x, residual, post, comb)
        trace = impl.trace_hc_post(x, residual, post, comb)
        compare_record(self, trace, wanted, expected.POST_FIELDS)
        self.assertEqual(impl.hc_post(x, residual, post, comb), wanted["output"])
        self.assertTrue(finite32(wanted["merged_bits"][0]))
        self.assertEqual(wanted["output"][0], 0x7F80)
        for entry in (impl.hc_pre, impl.trace_hc_pre):
            with self.subTest(entry=entry.__name__):
                with self.assertRaises(ValueError):
                    entry(residual[:-1] + (0x7F80,), (fp32(Fraction(1)),) * H)

    def test_ordinary_and_trace_records_frozen(self):
        residual, rows, scale, base = mix_fixture()
        trace = impl.trace_hc_mixes(residual, params(HIDDEN, rows, scale, base))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.mean_bits = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.split.softmax_bits = ()
        descriptor = impl.HcParams(HIDDEN, rows, scale, base)
        with self.assertRaises((dataclasses.FrozenInstanceError, AttributeError, TypeError)):
            descriptor.dim = 1

    def test_exp_sweep_through_shifted_logits(self):
        mixes, scale, base = small_mixes()
        assert_split(self, mixes, scale, base)

    def test_rsqrt_through_reachable_denominators(self):
        for magnitude in (Fraction(3, 2), 3, 7, Fraction(5, 4), Fraction(11, 8)):
            x = (bf16(magnitude),) * 2
            weight = (bf16(Fraction(1)), bf16(Fraction(1)))
            wanted = assert_rms(self, x, weight)
            self.assertEqual(wanted["denominator_bits"], fp32(magnitude * magnitude))
            self.assertEqual(wanted["inverse_bits"],
                             expected.rsqrt_bits(wanted["denominator_bits"]))


class ValidationTests(unittest.TestCase):
    def test_all_ten_entries_precheck_and_immutability(self):
        x, weight = rms_fixture()
        residual, fn, scale, base = mix_fixture()
        mixes = expected.expected_hc_mixes(residual, fn, scale, base)
        pre, post, comb = mixes["output"]
        x_post = (bf16(Fraction(1)),) * HIDDEN
        calls = (
            ("rms_norm", impl.rms_norm, (x, weight), (0x7F80,)),
            ("trace_rms_norm", impl.trace_rms_norm, (x, weight), (0x7F80,)),
            ("hc_mixes", impl.hc_mixes,
             (residual, params(HIDDEN, fn, scale, base)), (0x7F80,)),
            ("trace_hc_mixes", impl.trace_hc_mixes,
             (residual, params(HIDDEN, fn, scale, base)), (0x7F80,)),
            ("hc_split_sinkhorn", impl.hc_split_sinkhorn,
             (mixes["mixes_bits"], scale, base), (0x7F800000,)),
            ("trace_hc_split_sinkhorn", impl.trace_hc_split_sinkhorn,
             (mixes["mixes_bits"], scale, base), (0x7F800000,)),
            ("hc_pre", impl.hc_pre, (residual, pre), (0x7F80,)),
            ("trace_hc_pre", impl.trace_hc_pre, (residual, pre), (0x7F80,)),
            ("hc_post", impl.hc_post, (x_post, residual, post, comb), (0x7F80,)),
            ("trace_hc_post", impl.trace_hc_post,
             (x_post, residual, post, comb), (0x7F80,)),
        )
        for name, entry, arguments, nonfinite in calls:
            with self.subTest(entry=name):
                before = tuple(tuple(item) if isinstance(item, (tuple, list)) else item
                               for item in arguments)
                entry(*arguments)
                after = tuple(tuple(item) if isinstance(item, (tuple, list)) else item
                              for item in arguments)
                self.assertEqual(after, before, f"{name} mutated its input")
                with self.assertRaises(TypeError):
                    entry(5, *arguments[1:])
                with self.assertRaises(TypeError):
                    entry(arguments[0][:-1] + (True,), *arguments[1:])
                with self.assertRaises(ValueError):
                    entry(arguments[0][:-1] + nonfinite, *arguments[1:])

    def test_hc_params_constructor_negative_controls(self):
        residual, fn, scale, base = mix_fixture()
        good = impl.HcParams(HIDDEN, fn, scale, base)
        self.assertEqual(good.dim, HIDDEN)
        self.assertEqual(tuple(good.fn_bits), tuple(fn))
        self.assertEqual(tuple(good.scale_bits), tuple(scale))
        self.assertEqual(tuple(good.base_bits), tuple(base))
        bad = (
            ("bool-dim", (True, fn, scale, base), TypeError),
            ("float-dim", (float(HIDDEN), fn, scale, base), TypeError),
            ("zero-dim", (0, fn, scale, base), ValueError),
            ("negative-dim", (-1, fn, scale, base), ValueError),
            ("short-fn", (HIDDEN, fn[:-1], scale, base), ValueError),
            ("long-fn", (HIDDEN, fn + (0,), scale, base), ValueError),
            ("short-scale", (HIDDEN, fn, scale[:-1], base), ValueError),
            ("long-scale", (HIDDEN, fn, scale + (0,), base), ValueError),
            ("short-base", (HIDDEN, fn, scale, base[:-1]), ValueError),
            ("long-base", (HIDDEN, fn, scale, base + (0,)), ValueError),
            ("nonfinite-fn", (HIDDEN, fn[:-1] + (0x7F800000,), scale, base), ValueError),
            ("nonfinite-scale", (HIDDEN, fn, scale[:-1] + (0x7FC00000,), base), ValueError),
            ("nonfinite-base", (HIDDEN, fn, scale, base[:-1] + (0x7F800000,)), ValueError),
            ("bool-fn", (HIDDEN, fn[:-1] + (True,), scale, base), TypeError),
            ("negative-base", (HIDDEN, fn, scale, base[:-1] + (-1,)), ValueError),
            ("generator-fn", (HIDDEN, (value for value in fn), scale, base), TypeError),
            ("generator-scale", (HIDDEN, fn, (value for value in scale), base), TypeError),
            ("generator-base", (HIDDEN, fn, scale, (value for value in base)), TypeError),
            ("nested-fn", (HIDDEN, [list(fn[:H * HIDDEN])] * ROWS, scale, base), TypeError),
            ("nested-base", (HIDDEN, fn, scale, [list(base)]), TypeError),
        )
        for label, arguments, error in bad:
            with self.subTest(case=label):
                sources = tuple(list(value) if isinstance(value, list) else value
                                for value in arguments[1:])
                with self.assertRaises(error):
                    impl.HcParams(*arguments)
                self.assertEqual(
                    tuple(list(value) if isinstance(value, list) else value
                          for value in arguments[1:]), sources)

    def test_hc_params_failed_construction_leaves_no_mutable_state(self):
        residual, fn, scale, base = mix_fixture()
        fn_list, scale_list, base_list = list(fn), list(scale), list(base)
        snapshot = (list(fn_list), list(scale_list), list(base_list))
        with self.assertRaises(ValueError):
            impl.HcParams(HIDDEN, fn_list[:-1], scale_list, base_list)
        with self.assertRaises(TypeError):
            impl.HcParams(HIDDEN, (value for value in fn_list), scale_list, base_list)
        with self.assertRaises(ValueError):
            impl.HcParams(HIDDEN, fn_list, scale_list, base_list[:-1] + [0x7F800000])
        self.assertEqual((fn_list, scale_list, base_list), snapshot)
        descriptor = impl.HcParams(HIDDEN, fn_list, scale_list, base_list)
        fn_list[:] = [0] * len(fn_list)
        scale_list[:] = [0] * len(scale_list)
        base_list[:] = [0] * len(base_list)
        wanted = expected.expected_hc_mixes(residual, tuple(fn), tuple(scale), tuple(base))
        self.assertEqual(impl.hc_mixes(residual, descriptor), wanted["output"])

    def test_entries_revalidate_forged_descriptors(self):
        residual, fn, scale, base = mix_fixture()
        wanted = expected.expected_hc_mixes(residual, fn, scale, base)
        self.assertEqual(impl.hc_mixes(residual, forge_params(HIDDEN, fn, scale, base)),
                         wanted["output"])
        bad = (
            ("bool-dim", True, fn, scale, base, TypeError),
            ("zero-dim", 0, fn, scale, base, ValueError),
            ("negative-dim", -1, fn, scale, base, ValueError),
            ("float-dim", float(HIDDEN), fn, scale, base, TypeError),
            ("short-fn", HIDDEN, fn[:-1], scale, base, ValueError),
            ("nonfinite-fn", HIDDEN, fn[:-1] + (0x7F800000,), scale, base, ValueError),
            ("bool-fn", HIDDEN, fn[:-1] + (True,), scale, base, TypeError),
            ("short-scale", HIDDEN, fn, scale[:-1], base, ValueError),
            ("nonfinite-base", HIDDEN, fn, scale, base[:-1] + (0x7FC00000,), ValueError),
            ("short-base", HIDDEN, fn, scale, base[:-1], ValueError),
            ("generator-fn", HIDDEN, (value for value in fn), scale, base, TypeError),
            ("nested-fn", HIDDEN, [list(fn[:H * HIDDEN])] * ROWS, scale, base, TypeError),
        )
        for entry in (impl.hc_mixes, impl.trace_hc_mixes):
            for label, dimension, rows, scale_values, base_values, error in bad:
                with self.subTest(entry=entry.__name__, case=label):
                    with self.assertRaises(error):
                        entry(residual, forge_params(dimension, rows, scale_values,
                                                     base_values))

    def test_encoding_and_sequence_validation(self):
        x, weight = rms_fixture()
        residual, rows, scale, base = mix_fixture()
        descriptor = params(HIDDEN, rows, scale, base)
        rms_entries = (impl.rms_norm, impl.trace_rms_norm)
        mix_entries = (impl.hc_mixes, impl.trace_hc_mixes)
        for entry in rms_entries:
            for bad in (5, 1.5, None, iter((0,))):
                with self.subTest(entry=entry.__name__, bad=bad):
                    with self.assertRaises(TypeError):
                        entry(bad, weight)
                    with self.assertRaises(TypeError):
                        entry(x, bad)
            for bad, error in ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                               (0x10000, ValueError), (0x7F80, ValueError)):
                with self.subTest(entry=entry.__name__, element=bad):
                    with self.assertRaises(error):
                        entry(x[:-1] + (bad,), weight)
                    with self.assertRaises(error):
                        entry(x, weight[:-1] + (bad,))
            with self.assertRaises(ValueError):
                entry(x[:-1], weight)
            with self.assertRaises(ValueError):
                entry(x, weight[:-1])
        for entry in mix_entries:
            with self.assertRaises(ValueError):
                entry(x, descriptor)
            with self.assertRaises(TypeError):
                entry(5, descriptor)
            with self.assertRaises(TypeError):
                entry(residual, object())
            with self.assertRaises(ValueError):
                entry(residual[:-1], descriptor)
        two_d = memoryview(bytearray(4)).cast("B", shape=[1, 4])
        for entry in rms_entries:
            with self.assertRaises(TypeError):
                entry(two_d, weight)
        bad_pre = (fp32(Fraction(1)),) * (H - 1)
        with self.assertRaises(ValueError):
            impl.hc_pre(residual, bad_pre)
        with self.assertRaises(ValueError):
            impl.hc_pre(residual[:-1], (fp32(Fraction(1)),) * H)
        post = (fp32(Fraction(1)),) * H
        comb = (fp32(Fraction(1)),) * (H * H)
        good_x = (bf16(Fraction(1)),) * HIDDEN
        with self.assertRaises(ValueError):
            impl.hc_post(good_x[:-1], residual, post, comb)
        with self.assertRaises(ValueError):
            impl.hc_post(good_x, residual[:-1], post, comb)
        with self.assertRaises(ValueError):
            impl.hc_post(good_x, residual, post[:-1], comb)
        with self.assertRaises(ValueError):
            impl.hc_post(good_x, residual, post, comb[:-1])

    def test_late_parameter_error_precedes_numeric_failure(self):
        x = (0x7F7F,)
        weight = (True,)
        for entry in (impl.rms_norm, impl.trace_rms_norm):
            with self.subTest(entry=entry.__name__):
                with self.assertRaises(TypeError):
                    entry(x, weight)
        residual, rows, scale, base = mix_fixture()
        with self.assertRaises(TypeError):
            impl.HcParams(HIDDEN, rows, scale, base[:-1] + (True,))
        with self.assertRaises(TypeError):
            impl.trace_hc_split_sinkhorn(
                expected.expected_hc_mixes(residual, rows, scale, base)["mixes_bits"],
                scale, base[:-1] + (True,))
        # A late forged error must win over a first-operand numeric failure: the
        # overflowing residual would raise ValueError only if computation started.
        overflow_residual = residual[:-1] + (0x7F7F,)
        forged = forge_params(HIDDEN, rows, scale, base[:-1] + (True,))
        for entry in (impl.hc_mixes, impl.trace_hc_mixes):
            with self.subTest(entry=entry.__name__):
                with self.assertRaises(TypeError):
                    entry(overflow_residual, forged)

    def test_snapshot_before_computation_and_input_immutability(self):
        residual, fn, scale, base = mix_fixture()
        wanted = expected.expected_hc_mixes(residual, fn, scale, base)
        fn_list, scale_list, base_list = list(fn), list(scale), list(base)
        descriptor = impl.HcParams(HIDDEN, fn_list, scale_list, base_list)
        fn_list[:] = [0] * len(fn_list)
        scale_list[:] = [0] * len(scale_list)
        base_list[:] = [0] * len(base_list)
        self.assertEqual(impl.hc_mixes(list(residual), descriptor), wanted["output"])

        for entry in (impl.hc_mixes, impl.trace_hc_mixes):
            with self.subTest(entry=entry.__name__, outcome="success"):
                residual_list = list(residual)
                fn_list, scale_list, base_list = list(fn), list(scale), list(base)
                forged = forge_params(HIDDEN, fn_list, scale_list, base_list)
                objects = [residual_list, fn_list, scale_list, base_list]
                before = [list(item) for item in objects]
                entry(residual_list, forged)
                self.assertEqual([list(item) for item in objects], before)
            with self.subTest(entry=entry.__name__, outcome="failure"):
                residual_list = list(residual)
                residual_list[-1] = 0x7F7F
                fn_list, scale_list, base_list = list(fn), list(scale), list(base)
                forged = forge_params(HIDDEN, fn_list, scale_list, base_list)
                objects = [residual_list, fn_list, scale_list, base_list]
                before = [list(item) for item in objects]
                with self.assertRaises(ValueError):
                    entry(residual_list, forged)
                self.assertEqual([list(item) for item in objects], before)

    def test_all_ten_entries_immutability_on_success_and_failure(self):
        x, weight = rms_fixture()
        residual, fn, scale, base = mix_fixture()
        mixes = expected.expected_hc_mixes(residual, fn, scale, base)
        pre, post, comb = mixes["output"]
        x_post = (bf16(Fraction(1)),) * HIDDEN
        split_mixes, split_scale, split_base = small_mixes()

        def simple(sources):
            def build():
                objects = [list(item) for item in sources]
                return objects, objects
            return build

        def mix_build():
            residual_list = list(residual)
            fn_list, scale_list, base_list = list(fn), list(scale), list(base)
            forged = forge_params(HIDDEN, fn_list, scale_list, base_list)
            return [residual_list, forged], [residual_list, fn_list, scale_list, base_list]

        cases = (
            (impl.rms_norm, simple((x, weight)), 0x7F80),
            (impl.trace_rms_norm, simple((x, weight)), 0x7F80),
            (impl.hc_mixes, mix_build, 0x7F80),
            (impl.trace_hc_mixes, mix_build, 0x7F80),
            (impl.hc_split_sinkhorn, simple((split_mixes, split_scale, split_base)), 0x7F800000),
            (impl.trace_hc_split_sinkhorn, simple((split_mixes, split_scale, split_base)),
             0x7F800000),
            (impl.hc_pre, simple((residual, pre)), 0x7F80),
            (impl.trace_hc_pre, simple((residual, pre)), 0x7F80),
            (impl.hc_post, simple((x_post, residual, post, comb)), 0x7F80),
            (impl.trace_hc_post, simple((x_post, residual, post, comb)), 0x7F80),
        )
        for entry, build, nonfinite in cases:
            with self.subTest(entry=entry.__name__, outcome="success"):
                arguments, objects = build()
                before = [list(item) for item in objects]
                entry(*arguments)
                self.assertEqual([list(item) for item in objects], before)
            with self.subTest(entry=entry.__name__, outcome="failure"):
                arguments, objects = build()
                arguments[0][-1] = nonfinite
                before = [list(item) for item in objects]
                with self.assertRaises(ValueError):
                    entry(*arguments)
                self.assertEqual([list(item) for item in objects], before)

    def test_entries_consume_only_snapshot_under_injection(self):
        x, weight = rms_fixture()
        residual, fn, scale, base = mix_fixture()
        mixes = expected.expected_hc_mixes(residual, fn, scale, base)
        pre, post, comb = mixes["output"]
        x_post = (bf16(Fraction(1)),) * HIDDEN
        split_mixes, split_scale, split_base = small_mixes()
        wanted_rms = expected.expected_rms_norm(x, weight)
        wanted_split = expected.expected_split_sinkhorn(split_mixes, split_scale, split_base)
        wanted_pre = expected.expected_hc_pre(residual, pre)
        wanted_post = expected.expected_hc_post(x_post, residual, post, comb)

        def injected_call(entry, arguments, targets):
            fired = {"done": False}
            original = impl._multiply

            def injected(left, right, *extra, **keywords):
                if not fired["done"]:
                    fired["done"] = True
                    for target in targets:
                        target[:] = [0] * len(target)
                return original(left, right, *extra, **keywords)

            with patch.object(impl, "_multiply", side_effect=injected):
                result = entry(*arguments)
            self.assertTrue(fired["done"],
                            f"{entry.__name__}: first numeric helper was not reached")
            return result

        for entry in (impl.rms_norm, impl.trace_rms_norm):
            x_list, weight_list = list(x), list(weight)
            result = injected_call(entry, [x_list, weight_list], [x_list, weight_list])
            if entry is impl.rms_norm:
                self.assertEqual(result, wanted_rms["output"])
            else:
                compare_record(self, result, wanted_rms, expected.RMS_FIELDS)

        for entry in (impl.hc_mixes, impl.trace_hc_mixes):
            residual_list = list(residual)
            fn_list, scale_list, base_list = list(fn), list(scale), list(base)
            forged = forge_params(HIDDEN, fn_list, scale_list, base_list)
            result = injected_call(entry, [residual_list, forged],
                                   [residual_list, fn_list, scale_list, base_list])
            if entry is impl.hc_mixes:
                self.assertEqual(result, mixes["output"])
            else:
                compare_mixes(self, result, mixes)

        for entry in (impl.hc_split_sinkhorn, impl.trace_hc_split_sinkhorn):
            mixes_list = list(split_mixes)
            scale_list, base_list = list(split_scale), list(split_base)
            result = injected_call(entry, [mixes_list, scale_list, base_list],
                                   [mixes_list, scale_list, base_list])
            if entry is impl.hc_split_sinkhorn:
                self.assertEqual(result, wanted_split["output"])
            else:
                compare_record(self, result, wanted_split, expected.SPLIT_FIELDS)

        for entry in (impl.hc_pre, impl.trace_hc_pre):
            residual_list, pre_list = list(residual), list(pre)
            result = injected_call(entry, [residual_list, pre_list],
                                   [residual_list, pre_list])
            if entry is impl.hc_pre:
                self.assertEqual(result, wanted_pre["output"])
            else:
                compare_record(self, result, wanted_pre, expected.PRE_FIELDS)

        for entry in (impl.hc_post, impl.trace_hc_post):
            x_list, residual_list = list(x_post), list(residual)
            post_list, comb_list = list(post), list(comb)
            result = injected_call(entry,
                                   [x_list, residual_list, post_list, comb_list],
                                   [x_list, residual_list, post_list, comb_list])
            if entry is impl.hc_post:
                self.assertEqual(result, wanted_post["output"])
            else:
                compare_record(self, result, wanted_post, expected.POST_FIELDS)

    def test_failed_call_publishes_no_partial_trace(self):
        residual, rows, scale, base = mix_fixture()
        bad_residual = residual[:-1] + (0x7F7F,)
        for entry in (impl.hc_mixes, impl.trace_hc_mixes):
            with self.subTest(entry=entry.__name__):
                with self.assertRaises(ValueError):
                    entry(bad_residual, params(HIDDEN, rows, scale, base))


class CertificationTests(unittest.TestCase):
    def test_precision_budget_exhaustion_propagates_with_same_case_baseline(self):
        mixes, scale, base = small_mixes()
        residual, fn, mix_scale, mix_base = mix_fixture()
        baseline_split = impl.hc_split_sinkhorn(mixes, scale, base)
        baseline_mixes = impl.hc_mixes(residual, params(HIDDEN, fn, mix_scale, mix_base))
        wanted_split = expected.expected_split_sinkhorn(mixes, scale, base)
        wanted_mixes = expected.expected_hc_mixes(residual, fn, mix_scale, mix_base)
        self.assertEqual(impl.trace_hc_split_sinkhorn(mixes, scale, base).output,
                         wanted_split["output"])
        self.assertEqual(baseline_mixes, wanted_mixes["output"])

        cases = (
            (impl.hc_split_sinkhorn, (mixes, scale, base)),
            (impl.trace_hc_split_sinkhorn, (mixes, scale, base)),
            (impl.hc_mixes, (residual, params(HIDDEN, fn, mix_scale, mix_base))),
            (impl.trace_hc_mixes, (residual, params(HIDDEN, fn, mix_scale, mix_base))),
        )
        for attribute, value in (("_MAX_PRECISION", 0),
                                 ("_INITIAL_PRECISION", impl._MAX_PRECISION + 1)):
            for entry, arguments in cases:
                with self.subTest(injection=attribute, entry=entry.__name__):
                    with patch.object(impl, attribute, value):
                        with self.assertRaises(ArithmeticError):
                            entry(*arguments)
        # Exhaustion under injection must leave baseline, and the independent
        # expectation (which never reads the injected module attribute) intact.
        self.assertEqual(impl.hc_split_sinkhorn(mixes, scale, base), baseline_split)
        self.assertEqual(impl.hc_mixes(residual, params(HIDDEN, fn, mix_scale, mix_base)),
                         baseline_mixes)
        self.assertEqual(expected.expected_split_sinkhorn(mixes, scale, base)["output"],
                         wanted_split["output"])
        self.assertEqual(expected.expected_hc_mixes(residual, fn, mix_scale, mix_base)["output"],
                         wanted_mixes["output"])

    def test_injected_exhaustion_is_confined_to_the_nonlinear_budget(self):
        residual, fn, scale, base = mix_fixture()
        wanted = expected.expected_hc_mixes(residual, fn, scale, base)
        with patch.object(impl, "_MAX_PRECISION", 0):
            # rsqrt and every add/multiply are outside the exp/sigmoid budget, so
            # an rms_norm case that needs no exponential still completes.
            x = (bf16(Fraction(3, 2)),) * 2
            weight = (bf16(Fraction(1)),) * 2
            self.assertEqual(impl.rms_norm(x, weight),
                             expected.expected_rms_norm(x, weight)["output"])
            self.assertEqual(impl.trace_rms_norm(x, weight).inverse_bits,
                             expected.expected_rms_norm(x, weight)["inverse_bits"])
        self.assertEqual(impl.hc_mixes(residual, params(HIDDEN, fn, scale, base)),
                         wanted["output"])


class StagedRejectionTests(unittest.TestCase):
    """Rejections are recorded separately and never used as numeric variants."""

    def assert_rejected(self, entry, arguments, stage):
        with self.assertRaisesRegex(ValueError, stage):
            entry(*arguments)

    def pre_fixture(self, column):
        values = [bf16(Fraction(0))] * (H * HIDDEN)
        for index, value in enumerate(column):
            values[index * HIDDEN] = value
        return tuple(values), (fp32(Fraction(1)),) * H

    def test_hc_pre_prefix_overflow_survives_later_cancellation(self):
        residual, coefficients = self.pre_fixture((0x7F7F, 0x7F7F, 0xFF7F, 0xFF7F))
        control_residual, _ = self.pre_fixture((0x7F7F, 0, 0xFF7F, 0xFF7F))
        self.assertEqual(expected.expected_hc_pre(control_residual, coefficients)["output"],
                         impl.hc_pre(control_residual, coefficients))
        for entry in (impl.hc_pre, impl.trace_hc_pre):
            with self.subTest(entry=entry.__name__):
                self.assert_rejected(entry, (residual, coefficients), "collapse prefix sum")

    def test_hc_post_product_prefix_and_merge_overflow(self):
        zero_residual = (bf16(Fraction(0)),) * (H * HIDDEN)
        zero_comb = (fp32(Fraction(0)),) * (H * H)
        zero_post = (fp32(Fraction(0)),) * H

        product_x = (bf16(fmt.power2(70)),) * HIDDEN
        product_post = (fp32(fmt.power2(70)),) * H

        maximum = fp32(fmt.expected_binary(0x7F7F, 7))
        prefix_values = [bf16(Fraction(0))] * (H * HIDDEN)
        for index, value in enumerate((maximum, maximum, maximum ^ 0x80000000,
                                       maximum ^ 0x80000000)):
            prefix_values[index * HIDDEN] = expected.bf16_of(value)
        prefix_residual = tuple(prefix_values)
        prefix_comb = tuple(fp32(Fraction(1)) if index % H == 0 else fp32(Fraction(0))
                            for index in range(H * H))
        prefix_x = (bf16(Fraction(0)),) * HIDDEN

        merge_x = (bf16(fmt.power2(63)),) * HIDDEN
        merge_post = (fp32(fmt.power2(64)),) * H
        merge_residual = (bf16(fmt.power2(63)),) + (bf16(Fraction(0)),) * (H * HIDDEN - 1)
        merge_comb = (fp32(fmt.power2(64)),) + (fp32(Fraction(0)),) * (H * H - 1)

        for entry in (impl.hc_post, impl.trace_hc_post):
            cases = (
                ("product", (product_x, zero_residual, product_post, zero_comb)),
                ("prefix", (prefix_x, prefix_residual, zero_post, prefix_comb)),
                ("merge", (merge_x, merge_residual, merge_post, merge_comb)),
            )
            for label, arguments in cases:
                with self.subTest(entry=entry.__name__, boundary=label):
                    stage = {"product": "expanded value", "prefix": "mixed prefix sum",
                             "merge": "merged value"}[label]
                    self.assert_rejected(entry, arguments, stage)

    def test_hc_split_row_max_subtraction_overflow(self):
        maximum = fp32(fmt.expected_binary(0x7F7FFFFF, 23))
        comb = (maximum, maximum ^ 0x80000000) + (fp32(Fraction(0)),) * (H * H - 2)
        mixes = (fp32(Fraction(0)),) * (2 * H) + comb
        scale = (fp32(Fraction(1)),) * 3
        base = (fp32(Fraction(0)),) * ROWS
        control_comb = (maximum, fp32(Fraction(0))) \
            + (fp32(Fraction(0)),) * (H * H - 2)
        control_mixes = (fp32(Fraction(0)),) * (2 * H) + control_comb
        self.assertEqual(expected.expected_split_sinkhorn(control_mixes, scale, base)["output"],
                         impl.hc_split_sinkhorn(control_mixes, scale, base))
        for entry in (impl.hc_split_sinkhorn, impl.trace_hc_split_sinkhorn):
            with self.subTest(entry=entry.__name__):
                self.assert_rejected(entry, (mixes, scale, base), "shifted comb logit")


class SensitivityTests(unittest.TestCase):
    def test_completed_stage_variants_expose_numeric_differences(self):
        residual, rows, scale, base = mix_fixture()
        correct = expected.expected_hc_mixes(residual, rows, scale, base)
        cases = (
            ("mean-over-hidden", "mixes_bits"),
            ("premature-bf16", "mixes_bits"),
        )
        for fault, field in cases:
            with self.subTest(fault=fault):
                wrong = expected.expected_hc_mixes(residual, rows, scale, base, fault=fault)
                self.assertNotEqual(wrong[field], correct[field])

        mixes, small_scale, small_base = small_mixes()
        correct_split = expected.expected_split_sinkhorn(mixes, small_scale, small_base)
        for fault, field in (("eps-before-divide", "softmax_bits"),
                             ("axis-swap", "initial_comb_bits"),
                             ("iteration-order", "iteration_row_comb_bits"),
                             ("init-skip-column", "initial_comb_bits"),
                             ("omit-eps", "output"),
                             ("eps-is-norm-eps", "initial_comb_bits")):
            with self.subTest(fault=fault):
                wrong = expected.expected_split_sinkhorn(mixes, small_scale, small_base,
                                                         fault=fault)
                self.assertNotEqual(wrong[field], correct_split[field])

        x, weight = rms_fixture()
        correct_rms = expected.expected_rms_norm(x, weight)
        for fault, field in (("premature-bf16", "weighted_bits"),):
            with self.subTest(fault=fault):
                wrong = expected.expected_rms_norm(x, weight, fault=fault)
                self.assertNotEqual(wrong[field], correct_rms[field])

        tiny_x = (bf16(fmt.power2(-70)),) * 2
        tiny_weight = (bf16(Fraction(1)),) * 2
        correct_tiny = expected.expected_rms_norm(tiny_x, tiny_weight)
        wrong_eps = expected.expected_rms_norm(tiny_x, tiny_weight, fault="omit-eps")
        self.assertNotEqual(wrong_eps["denominator_bits"], correct_tiny["denominator_bits"])

        mixes_full = expected.expected_hc_mixes(residual, rows, scale, base)["output"]
        pre, post, comb = mixes_full
        wanted_pre = expected.expected_hc_pre(residual, pre)
        self.assertNotEqual(expected.expected_hc_pre(residual, pre,
                                                     fault="duplicate-residual")["collapsed_bits"],
                            wanted_pre["collapsed_bits"])
        x_post = (bf16(Fraction(1)),) * HIDDEN
        wanted_post = expected.expected_hc_post(x_post, residual, post, comb)
        for fault in ("comb-transpose", "omit-residual", "duplicate-residual"):
            with self.subTest(fault=fault):
                self.assertNotEqual(
                    expected.expected_hc_post(x_post, residual, post, comb,
                                              fault=fault)["merged_bits"],
                    wanted_post["merged_bits"])

    def test_self_consistent_baseline_still_matches_implementation(self):
        residual, rows, scale, base = mix_fixture()
        assert_mixes(self, residual, rows, scale, base)


class IndependenceTests(unittest.TestCase):
    def test_expectations_do_not_call_module_entries(self):
        residual, rows, scale, base = mix_fixture()
        x, weight = rms_fixture()
        names = ("rms_norm", "trace_rms_norm", "hc_mixes", "trace_hc_mixes",
                 "hc_split_sinkhorn", "trace_hc_split_sinkhorn", "hc_pre",
                 "trace_hc_pre", "hc_post", "trace_hc_post")
        patches = []
        for name in names:
            if hasattr(impl, name):
                patches.append(patch.object(
                    impl, name, side_effect=AssertionError(name)))
        try:
            for active in patches:
                active.start()
            wanted = expected.expected_hc_mixes(residual, rows, scale, base)
            self.assertEqual(tuple(wanted), expected.MIXES_FIELDS)
            self.assertEqual(tuple(wanted["split"]), expected.SPLIT_FIELDS)
            self.assertEqual(tuple(expected.expected_rms_norm(x, weight)),
                             expected.RMS_FIELDS)
        finally:
            for active in reversed(patches):
                active.stop()

    def test_expectation_module_has_no_decimal_or_impl_dependency(self):
        self.assertNotIn("decimal", vars(expected))
        self.assertFalse(any(name in vars(expected) for name in ("impl", "mhc")))


class EnvironmentTests(unittest.TestCase):
    def test_decimal_ambient_context_is_unchanged(self):
        x, weight = rms_fixture()
        residual, rows, scale, base = mix_fixture()
        wanted_rms = expected.expected_rms_norm(x, weight)
        wanted_mixes = expected.expected_hc_mixes(residual, rows, scale, base)
        pre_values = [bf16(Fraction(0))] * (H * HIDDEN)
        for index, value in enumerate((0x7F7F, 0x7F7F, 0xFF7F, 0xFF7F)):
            pre_values[index * HIDDEN] = value
        pre_overflow = (tuple(pre_values), (fp32(Fraction(1)),) * H)
        for rounding in (decimal.ROUND_FLOOR, decimal.ROUND_CEILING):
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 2, -2, 2
                context.rounding = rounding
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                for path in ("ordinary", "trace", "parameter-reject", "runtime-reject",
                             "overflow-reject"):
                    with self.subTest(rounding=rounding, path=path):
                        identity = decimal.getcontext()
                        self.assertIs(identity, context)
                        before = decimal_state(context)
                        if path == "ordinary":
                            self.assertEqual(impl.rms_norm(x, weight),
                                             wanted_rms["output"])
                            self.assertEqual(
                                impl.hc_mixes(residual,
                                              params(HIDDEN, rows, scale, base)),
                                wanted_mixes["output"])
                        elif path == "trace":
                            compare_record(self, impl.trace_rms_norm(x, weight),
                                           wanted_rms, expected.RMS_FIELDS)
                            compare_mixes(
                                self,
                                impl.trace_hc_mixes(residual,
                                                    params(HIDDEN, rows, scale, base)),
                                wanted_mixes)
                        elif path == "parameter-reject":
                            with self.assertRaises(ValueError):
                                impl.rms_norm(x[:-1], weight)
                        elif path == "runtime-reject":
                            with self.assertRaises(ValueError):
                                impl.rms_norm((0x7F7F,), (bf16(Fraction(1)),))
                        else:
                            with self.assertRaises(ValueError):
                                impl.hc_pre(*pre_overflow)
                        self.assertIs(decimal.getcontext(), identity,
                                      "entry replaced the caller Decimal context")
                        self.assertEqual(decimal_state(decimal.getcontext()), before)
                        self.assertEqual(decimal_state(context), before)

    def test_decimal_leak_checker_detects_perturbation(self):
        original = decimal.getcontext()
        self.assertIs(decimal.getcontext(), original)
        self.assertEqual(decimal_state(decimal.getcontext()),
                         decimal_state(original))
        replacement = decimal.Context(prec=3, Emin=-2, Emax=2,
                                      rounding=decimal.ROUND_FLOOR)
        decimal.setcontext(replacement)
        try:
            self.assertIsNot(decimal.getcontext(), original)
            self.assertNotEqual(decimal_state(decimal.getcontext()),
                                decimal_state(original))
        finally:
            decimal.setcontext(original)
        self.assertIs(decimal.getcontext(), original)
        self.assertEqual(decimal_state(decimal.getcontext()), decimal_state(original))

    def test_env_a_masked_fenv_control_and_sticky_contract(self):
        self.assertEqual(sys.platform, "linux", "ENV-A requires Linux")
        self.assertEqual(platform.machine(), "x86_64", "ENV-A requires x86_64")
        self.assertEqual(platform.libc_ver()[0], "glibc", "ENV-A requires glibc")

        class Fenv(ctypes.Structure):
            _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                        ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                        ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                        ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                        ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                        ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                        ("mxcsr", ctypes.c_uint)]
        self.assertEqual(ctypes.sizeof(Fenv), 32)
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(library, name).argtypes = (ctypes.POINTER(Fenv),)
            getattr(library, name).restype = ctypes.c_int

        x, weight = rms_fixture()
        residual, rows, scale, base = mix_fixture()
        wanted_rms = expected.expected_rms_norm(x, weight)
        wanted_mixes = expected.expected_hc_mixes(residual, rows, scale, base)
        descriptor = params(HIDDEN, rows, scale, base)

        sub_x = (bf16(fmt.power2(-125)),) * 2
        sub_weight = (bf16(fmt.power2(-40)),) * 2
        wanted_sub_rms = expected.expected_rms_norm(sub_x, sub_weight)
        sub_mixes, sub_scale, sub_base = small_mixes()
        wanted_sub_split = expected.expected_split_sinkhorn(sub_mixes, sub_scale, sub_base)
        pre_residual = (bf16(fmt.power2(-120)),) * (H * HIDDEN)
        pre_coefficients = (fp32(fmt.power2(-20)),) * H
        wanted_sub_pre = expected.expected_hc_pre(pre_residual, pre_coefficients)
        post_x = (bf16(fmt.power2(-120)),) * HIDDEN
        post_residual = (bf16(Fraction(0)),) * (H * HIDDEN)
        post_coefficients = (fp32(fmt.power2(-10)),) * H
        post_comb = (fp32(Fraction(0)),) * (H * H)
        wanted_sub_post = expected.expected_hc_post(post_x, post_residual,
                                                    post_coefficients, post_comb)
        self.assertTrue(any(subnormal32(bits) for bits in wanted_sub_rms["weighted_bits"]))
        self.assertTrue(any(subnormal16(bits) for bits in wanted_sub_rms["output"]))
        self.assertTrue(any(subnormal32(bits) for bits in wanted_sub_split["exp_bits"]))
        self.assertTrue(any(subnormal32(bits) for bits in wanted_sub_pre["collapsed_bits"]))
        self.assertTrue(any(subnormal32(bits) for bits in wanted_sub_post["merged_bits"]))
        self.assertTrue(any(subnormal16(bits) for bits in wanted_sub_post["output"]))

        paths = (
            ("ordinary-rms", impl.rms_norm, (x, weight), False,
             lambda result: [] if result == wanted_rms["output"] else ["rms"]),
            ("trace-rms", impl.trace_rms_norm, (x, weight), False,
             lambda result: [(name,) for name in expected.RMS_FIELDS
                             if getattr(result, name) != wanted_rms[name]]),
            ("ordinary-rms-subnormal", impl.rms_norm, (sub_x, sub_weight), False,
             lambda result: [] if result == wanted_sub_rms["output"] else ["rms-sub"]),
            ("trace-rms-subnormal", impl.trace_rms_norm, (sub_x, sub_weight), False,
             lambda result: [(name,) for name in expected.RMS_FIELDS
                             if getattr(result, name) != wanted_sub_rms[name]]),
            ("ordinary-mixes", impl.hc_mixes, (residual, descriptor), False,
             lambda result: [] if result == wanted_mixes["output"] else ["mixes"]),
            ("trace-mixes", impl.trace_hc_mixes, (residual, descriptor), False,
             self._mixes_checker(wanted_mixes)),
            ("ordinary-split-subnormal", impl.hc_split_sinkhorn,
             (sub_mixes, sub_scale, sub_base), False,
             lambda result: [] if result == wanted_sub_split["output"] else ["split-sub"]),
            ("trace-split-subnormal", impl.trace_hc_split_sinkhorn,
             (sub_mixes, sub_scale, sub_base), False,
             lambda result: [(name,) for name in expected.SPLIT_FIELDS
                             if getattr(result, name) != wanted_sub_split[name]]),
            ("ordinary-pre-subnormal", impl.hc_pre,
             (pre_residual, pre_coefficients), False,
             lambda result: [] if result == wanted_sub_pre["output"] else ["pre-sub"]),
            ("trace-pre-subnormal", impl.trace_hc_pre,
             (pre_residual, pre_coefficients), False,
             lambda result: [(name,) for name in expected.PRE_FIELDS
                             if getattr(result, name) != wanted_sub_pre[name]]),
            ("ordinary-post-subnormal", impl.hc_post,
             (post_x, post_residual, post_coefficients, post_comb), False,
             lambda result: [] if result == wanted_sub_post["output"] else ["post-sub"]),
            ("trace-post-subnormal", impl.trace_hc_post,
             (post_x, post_residual, post_coefficients, post_comb), False,
             lambda result: [(name,) for name in expected.POST_FIELDS
                             if getattr(result, name) != wanted_sub_post[name]]),
            ("parameter-reject", impl.rms_norm, (x[:-1], weight), True, None),
            ("runtime-reject", impl.rms_norm, ((0x7F7F,), (bf16(Fraction(1)),)),
             True, None),
        )
        saved = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for mode in (rounding | denormals
                         for rounding in (0, 0x2000, 0x4000, 0x6000)
                         for denormals in (0, 0x8000, 0x40, 0x8040)):
                for status in (0, 0x3F):
                    for label, entry, arguments, reject, checker in paths:
                        setting = Fenv.from_buffer_copy(bytes(saved))
                        setting.mxcsr = 0x1F80 | mode | status
                        setting.control = ((setting.control & ~0xC00)
                                           | ((mode >> 3) & 0xC00) | 0x3F)
                        setting.status = (setting.status & ~0x3F) | status
                        if library.fesetenv(ctypes.byref(setting)):
                            failures.append((mode, status, label, "set failed"))
                            continue
                        try:
                            result = entry(*arguments)
                        except ValueError:
                            if not reject:
                                failures.append((mode, status, label, "unexpected rejection"))
                        else:
                            if reject:
                                failures.append((mode, status, label, "overflow accepted"))
                            else:
                                failures.extend((mode, status, label, *detail)
                                                for detail in checker(result))
                        after = Fenv()
                        library.fegetenv(ctypes.byref(after))
                        if (after.mxcsr & ~0x3F, after.control) != \
                                (setting.mxcsr & ~0x3F, setting.control):
                            failures.append((mode, status, label, "control changed"))
                        if (after.mxcsr & status) != status or (after.status & status) != status:
                            failures.append((mode, status, label, "existing sticky cleared"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        after_restore = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(after_restore)), 0)
        self.assertEqual(bytes(after_restore), bytes(saved))
        self.assertEqual(failures, [], repr(failures))

    @staticmethod
    def _mixes_checker(wanted):
        def check(result):
            details = [(name,) for name in expected.MIXES_FIELDS if name != "split"
                       and getattr(result, name) != wanted[name]]
            details += [("split." + name,) for name in expected.SPLIT_FIELDS
                        if getattr(result.split, name) != wanted["split"][name]]
            return details
        return check


SUITES = {
    "all": (ExpectationTests, NonlinearTests, StageTests, ValidationTests,
            CertificationTests, StagedRejectionTests, SensitivityTests,
            IndependenceTests, EnvironmentTests),
    "core": (ExpectationTests, NonlinearTests, StageTests, IndependenceTests),
    "validation": (ValidationTests,),
    "certification": (CertificationTests,),
    "rejection": (StagedRejectionTests,),
    "sensitivity": (SensitivityTests,),
    "environment": (EnvironmentTests,),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0035 mHC/RMSNorm oracle acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in SUITES[args.suite])
    if args.case:
        suite = unittest.TestSuite(test for test in iter_tests(suite)
                                   if any(token in test.id() for token in args.case))
    if suite.countTestCases() == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    print("P0035 directed mHC/RMSNorm acceptance; standard library only", flush=True)
    print(f"Python: {sys.version}; platform: {platform.platform()}; machine: {platform.machine()}",
          flush=True)
    sys.exit(main())
