#!/usr/bin/env python3
"""P0037 FFN Python-reference composition and contract acceptance."""

import argparse
import ctypes
import dataclasses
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

import mhc_expected
import test_formats as fmt
import test_full_moe as full_expected
import test_mhc as mhc_fixtures
import test_moe as routed_expected
from ref import ffn as impl

H = mhc_expected.H
D = 32
INF16 = 0x7F80
INF32 = 0x7F800000
MARKER = "P0037_FFN_REFERENCE_CASES"


def fp32(value):
    return mhc_expected.fp32(Fraction(value))


def bf16(value):
    return fmt.nearest_bf16_bits(fp32(value))


def forge_hc(dim, fn_bits, scale_bits, base_bits):
    value = object.__new__(impl.HcParams)
    object.__setattr__(value, "dim", dim)
    object.__setattr__(value, "fn_bits", fn_bits)
    object.__setattr__(value, "scale_bits", scale_bits)
    object.__setattr__(value, "base_bits", base_bits)
    return value


def fixture(*, mutable=False):
    residual, fn, scale, base = mhc_fixtures.mix_fixture(D)
    incoming = tuple(fp32(value) for value in
                     (Fraction(1, 2), Fraction(-1, 4), Fraction(5, 4), Fraction(3, 4)))
    norm = tuple(bf16(Fraction(((index * 5) % 13) - 6, 8))
                 for index in range(D))
    _, gate, bias, bias_vl, experts = routed_expected.fixture()
    _, shared_w1, shared_w2, shared_w3 = full_expected.shared_expected.fixture(D, D)
    values = [residual, incoming, impl.HcParams(D, fn, scale, base), norm,
              gate, bias, experts, shared_w1, shared_w2, shared_w3]
    if mutable:
        values[0] = list(residual)
        values[1] = list(incoming)
        values[2] = forge_hc(D, list(fn), list(scale), list(base))
        values[3] = list(norm)
        values[4] = dataclasses.replace(gate, weight_bf16=list(gate.weight_bf16))
        values[5] = list(bias)
        mutable_experts = []
        for expert in experts:
            matrices = []
            for matrix in (expert.w1, expert.w2, expert.w3):
                matrices.append(dataclasses.replace(
                    matrix, w_packed=list(matrix.w_packed), scale_b=list(matrix.scale_b)))
            mutable_experts.append(impl.FP4Expert(*matrices))
        values[6] = mutable_experts
        for index in (7, 8, 9):
            matrix = values[index]
            values[index] = dataclasses.replace(
                matrix, w_codes=list(matrix.w_codes), scale_b=list(matrix.scale_b))
    return tuple(values), {"image_token": True, "bias_vl_bits": list(bias_vl) if mutable else bias_vl}


def expert_table_state(experts):
    return (
        tuple(id(expert) for expert in experts),
        tuple((id(expert.w1), id(expert.w2), id(expert.w3)) for expert in experts),
        tuple(
            tuple((matrix.n, matrix.k, tuple(matrix.w_packed), tuple(matrix.scale_b))
                  for matrix in (expert.w1, expert.w2, expert.w3))
            for expert in experts
        ),
    )


def caller_sequences(args, kwargs):
    sequences = []
    for value in args:
        if isinstance(value, impl.HcParams):
            sequences.extend((value.fn_bits, value.scale_bits, value.base_bits))
        elif isinstance(value, impl.GateMatrix):
            sequences.append(value.weight_bf16)
        elif isinstance(value, impl.FP4Expert):
            for matrix in (value.w1, value.w2, value.w3):
                sequences.extend((matrix.w_packed, matrix.scale_b))
        elif isinstance(value, impl.FP8Matrix):
            sequences.extend((value.w_codes, value.scale_b))
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if value and isinstance(value[0], impl.FP4Expert):
                for expert in value:
                    for matrix in (expert.w1, expert.w2, expert.w3):
                        sequences.extend((matrix.w_packed, matrix.scale_b))
            else:
                sequences.append(value)
    if kwargs.get("bias_vl_bits") is not None:
        sequences.append(kwargs["bias_vl_bits"])
    return sequences


def independent_expected(args, kwargs):
    residual, incoming, hc, norm, gate, bias, experts, w1, w2, w3 = args
    mixes = mhc_expected.expected_hc_mixes(
        tuple(residual), tuple(hc.fn_bits), tuple(hc.scale_bits), tuple(hc.base_bits))
    next_pre, post, comb = mixes["output"]
    collapsed = mhc_expected.expected_hc_pre(tuple(residual), tuple(incoming))["output"]
    normalized = mhc_expected.expected_rms_norm(collapsed, tuple(norm))["output"]
    moe_args = (normalized, gate, tuple(bias), tuple(experts), w1, w2, w3)
    moe = full_expected.expected_case(moe_args, kwargs)["output_bf16"]
    output = mhc_expected.expected_hc_post(moe, tuple(residual), post, comb)["output"]
    return {
        "output_bf16": output,
        "next_pre_bits": next_pre,
        "post_bits": post,
        "comb_bits": comb,
        "collapsed_bf16": collapsed,
        "normalized_bf16": normalized,
        "moe_bf16": moe,
    }


_BASELINE = None


def baseline():
    global _BASELINE
    if _BASELINE is None:
        args, kwargs = fixture()
        _BASELINE = (args, kwargs, independent_expected(args, kwargs))
    return _BASELINE


def assert_output(test, result, expected):
    test.assertIsInstance(result, impl.FfnOutput)
    test.assertIs(type(result.output_bf16), tuple)
    test.assertIs(type(result.next_pre_bits), tuple)
    test.assertEqual(result.output_bf16, expected["output_bf16"])
    test.assertEqual(result.next_pre_bits, expected["next_pre_bits"])


def assert_trace(test, trace, expected):
    test.assertIsInstance(trace, impl.FfnTrace)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(trace)),
                     ("output", "post_bits", "comb_bits", "collapsed_bf16",
                      "normalized_bf16", "moe_bf16"))
    assert_output(test, trace.output, expected)
    for name in ("post_bits", "comb_bits", "collapsed_bf16",
                 "normalized_bf16", "moe_bf16"):
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), expected[name], name)


class NumericCallBeforePrecheck(AssertionError):
    pass


class CombinationTests(unittest.TestCase):
    def test_real_components_match_independent_boundaries_and_output(self):
        args, kwargs, expected = baseline()
        direct = impl.ffn(*args, **kwargs)
        trace = impl.trace_ffn(*args, **kwargs)
        assert_output(self, direct, expected)
        assert_trace(self, trace, expected)
        self.assertEqual(trace.output, direct)
        self.assertNotEqual(args[1], expected["next_pre_bits"])
        self.assertNotEqual(expected["collapsed_bf16"], expected["normalized_bf16"])
        self.assertNotEqual(expected["normalized_bf16"], expected["moe_bf16"])
        self.assertNotEqual(direct.output_bf16, tuple(args[0]))

    def test_trace_is_frozen_and_contains_only_composition_boundaries(self):
        args, kwargs, expected = baseline()
        trace = impl.trace_ffn(*args, **kwargs)
        assert_trace(self, trace, expected)
        self.assertEqual(tuple(field.name for field in dataclasses.fields(impl.FfnOutput)),
                         ("output_bf16", "next_pre_bits"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.moe_bf16 = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output.next_pre_bits = ()
        for value in dataclasses.astuple(trace):
            self.assertNotIsInstance(value, dict)

    def test_bf16_rounding_boundaries_are_preserved_between_real_components(self):
        args, kwargs, expected = baseline()
        trace = impl.trace_ffn(*args, **kwargs)
        collapsed_fp32 = mhc_expected.expected_hc_pre(tuple(args[0]), tuple(args[1]))[
            "collapsed_bits"]
        normalized_fp32 = mhc_expected.expected_rms_norm(
            expected["collapsed_bf16"], tuple(args[3]))["weighted_bits"]
        self.assertEqual(trace.collapsed_bf16,
                         tuple(fmt.nearest_bf16_bits(value) for value in collapsed_fp32))
        self.assertEqual(trace.normalized_bf16,
                         tuple(fmt.nearest_bf16_bits(value) for value in normalized_fp32))
        self.assertTrue(any((value & 0xFFFF) for value in collapsed_fp32))
        self.assertTrue(any((value & 0xFFFF) for value in normalized_fp32))

    def test_image_selection_reaches_real_full_moe_and_changes_routing(self):
        args, kwargs, _ = baseline()
        text_expected = independent_expected(args, {"image_token": False,
                                                     "bias_vl_bits": kwargs["bias_vl_bits"]})
        image_expected = independent_expected(args, kwargs)
        text = impl.trace_ffn(*args, image_token=False,
                              bias_vl_bits=kwargs["bias_vl_bits"])
        image = impl.trace_ffn(*args, **kwargs)
        assert_trace(self, text, text_expected)
        assert_trace(self, image, image_expected)
        text_route = full_expected.routed_expected.expected_combination(
            text.normalized_bf16, args[4], args[5], args[6], image_token=False,
            bias_vl_bits=kwargs["bias_vl_bits"])[1]
        image_route = full_expected.routed_expected.expected_combination(
            image.normalized_bf16, args[4], args[5], args[6], image_token=True,
            bias_vl_bits=kwargs["bias_vl_bits"])[1]
        self.assertNotEqual(text_route, image_route)
        self.assertNotEqual(text.moe_bf16, image.moe_bf16)


class WiringSensitivityTests(unittest.TestCase):
    def test_wrong_wirings_complete_and_differ_from_same_case_baseline(self):
        args, kwargs, correct = baseline()
        residual, incoming, hc, norm, gate, bias, experts, w1, w2, w3 = args
        next_pre, post, comb = (correct[name] for name in
                                ("next_pre_bits", "post_bits", "comb_bits"))

        current_pre_collapsed = mhc_expected.expected_hc_pre(residual, next_pre)["output"]
        current_pre_norm = mhc_expected.expected_rms_norm(current_pre_collapsed, norm)["output"]
        current_pre_moe = full_expected.expected_case(
            (current_pre_norm, gate, bias, experts, w1, w2, w3), kwargs)["output_bf16"]
        current_pre_output = mhc_expected.expected_hc_post(
            current_pre_moe, residual, post, comb)["output"]

        wrong_residual = residual[D:] + residual[:D]
        stale_residual_output = mhc_expected.expected_hc_post(
            correct["moe_bf16"], wrong_residual, post, comb)["output"]
        zero_residual = (0,) * len(residual)
        omitted_residual_output = mhc_expected.expected_hc_post(
            correct["moe_bf16"], zero_residual, post, comb)["output"]
        duplicated_residual_output = mhc_expected.expected_hc_post(
            correct["moe_bf16"], residual, post, comb, fault="duplicate-residual")["output"]

        collapsed_as_moe = full_expected.expected_case(
            (correct["collapsed_bf16"], gate, bias, experts, w1, w2, w3), kwargs)[
                "output_bf16"]
        wrong_intermediate_output = mhc_expected.expected_hc_post(
            collapsed_as_moe, residual, post, comb)["output"]

        variants = (
            ("current-next-pre", current_pre_output, correct["next_pre_bits"]),
            ("wrong-post-residual", stale_residual_output, correct["next_pre_bits"]),
            ("omit-residual", omitted_residual_output, correct["next_pre_bits"]),
            ("duplicate-residual", duplicated_residual_output, correct["next_pre_bits"]),
            ("skip-normalized-boundary", wrong_intermediate_output,
             correct["next_pre_bits"]),
            ("return-incoming-pre", correct["output_bf16"], tuple(incoming)),
        )
        correct_record = (correct["output_bf16"], correct["next_pre_bits"])
        for label, output, returned_pre in variants:
            with self.subTest(wiring=label):
                faulty_record = (output, returned_pre)
                self.assertNotEqual(faulty_record, correct_record)
                self.assertTrue(all(isinstance(value, int) for value in output))


class PrecheckAndSnapshotTests(unittest.TestCase):
    @staticmethod
    def numeric_disabled():
        return [patch.object(impl, name, side_effect=NumericCallBeforePrecheck(name))
                for name in ("hc_mixes", "hc_pre", "rms_norm", "full_moe", "hc_post")]

    def test_late_union_errors_precede_every_numeric_call(self):
        args, kwargs, expected = baseline()
        residual, incoming, hc, norm, gate, bias, experts, w1, w2, w3 = args
        broken_experts = list(experts)
        selected = full_expected.expected_case(
            (expected["normalized_bf16"], gate, bias, experts, w1, w2, w3),
            kwargs)["routed"]["indices"]
        unselected = next(index for index in range(len(experts)) if index not in selected)
        bad_w2 = dataclasses.replace(
            broken_experts[unselected].w2,
            scale_b=broken_experts[unselected].w2.scale_b[:-1] + (0xFF,))
        broken_experts[unselected] = dataclasses.replace(
            broken_experts[unselected], w2=bad_w2)
        cases = (
            ("late-hc", (residual, incoming,
             forge_hc(D, hc.fn_bits, hc.scale_bits, hc.base_bits[:-1] + (True,)),
             norm, gate, bias, experts, w1, w2, w3), kwargs, TypeError),
            ("late-norm", args[:3] + (norm[:-1] + (True,),) + args[4:], kwargs, TypeError),
            ("late-shared-scale", args[:-1] + (dataclasses.replace(
                w3, scale_b=w3.scale_b[:-1] + (0xFF,)),), kwargs, ValueError),
            ("late-shared-code", args[:-1] + (dataclasses.replace(
                w3, w_codes=w3.w_codes[:-1] + (0x7F,)),), kwargs, ValueError),
            ("unselected-expert", args[:6] + (tuple(broken_experts),) + args[7:],
             kwargs, ValueError),
            ("unused-vision-bias", args,
             {"image_token": False,
              "bias_vl_bits": kwargs["bias_vl_bits"][:-1] + (INF32,)}, ValueError),
        )
        for label, values, options, error in cases:
            for entry in (impl.ffn, impl.trace_ffn):
                with self.subTest(case=label, entry=entry.__name__):
                    patches = self.numeric_disabled()
                    try:
                        for active in patches:
                            active.start()
                        with self.assertRaises(error):
                            entry(*values, **options)
                    finally:
                        for active in reversed(patches):
                            active.stop()

    def test_shape_type_bool_and_nonfinite_inputs_are_rejected_before_numeric_work(self):
        args, kwargs, _ = baseline()
        cases = (
            ("residual-type", (5,) + args[1:], kwargs, TypeError),
            ("residual-shape", (args[0][:-1],) + args[1:], kwargs, ValueError),
            ("residual-bool", (args[0][:-1] + (True,),) + args[1:], kwargs, TypeError),
            ("residual-nonfinite", (args[0][:-1] + (INF16,),) + args[1:], kwargs,
             ValueError),
            ("incoming-shape", args[:1] + (args[1][:-1],) + args[2:], kwargs,
             ValueError),
            ("incoming-nonfinite", args[:1] + (args[1][:-1] + (INF32,),) + args[2:],
             kwargs, ValueError),
            ("norm-shape", args[:3] + (args[3][:-1],) + args[4:], kwargs, ValueError),
            ("image-bool", args, {"image_token": 1,
                                   "bias_vl_bits": kwargs["bias_vl_bits"]}, TypeError),
            ("expert-type", args[:6] + ((object(),) + args[6][1:],) + args[7:], kwargs,
             TypeError),
        )
        for label, values, options, error in cases:
            for entry in (impl.ffn, impl.trace_ffn):
                with self.subTest(case=label, entry=entry.__name__):
                    patches = self.numeric_disabled()
                    try:
                        for active in patches:
                            active.start()
                        with self.assertRaises(error):
                            entry(*values, **options)
                    finally:
                        for active in reversed(patches):
                            active.stop()

    def test_cross_component_dimension_mismatches_precede_numeric_work(self):
        args, kwargs, _ = baseline()
        _, shared_w1_i64, shared_w2_i64, shared_w3_i64 = \
            full_expected.shared_expected.fixture(D, 64)
        gate_d64 = dataclasses.replace(
            args[4], k=64, weight_bf16=args[4].weight_bf16 + args[4].weight_bf16)
        routed_d64 = tuple(
            impl.FP4Expert(
                full_expected.routed_expected.independent_expert.matrix(32, 64,
                                                                        1 + index),
                full_expected.routed_expected.independent_expert.matrix(64, 32,
                                                                        2 + index),
                full_expected.routed_expected.independent_expert.matrix(32, 64,
                                                                        7 + index),
            )
            for index, expert in enumerate(args[6])
        )
        _, shared_w1_d64, shared_w2_d64, shared_w3_d64 = \
            full_expected.shared_expected.fixture(64, 32)
        cases = (
            ("gate-D-vs-hc", args[:4] +
             (gate_d64, args[5], routed_d64) + args[7:]),
            ("shared-D-vs-hc", args[:7] +
             (shared_w1_d64, shared_w2_d64, shared_w3_d64)),
            ("shared-I-vs-routed", args[:7] +
             (shared_w1_i64, shared_w2_i64, shared_w3_i64)),
        )
        for label, values in cases:
            for entry in (impl.ffn, impl.trace_ffn):
                with self.subTest(case=label, entry=entry.__name__):
                    patches = self.numeric_disabled()
                    try:
                        for active in patches:
                            active.start()
                        with self.assertRaises(ValueError):
                            entry(*values, **kwargs)
                    finally:
                        for active in reversed(patches):
                            active.stop()

    def test_entries_use_complete_snapshots_and_do_not_mutate_callers(self):
        immutable_args, immutable_kwargs, expected = baseline()
        for entry in (impl.ffn, impl.trace_ffn):
            with self.subTest(entry=entry.__name__):
                args, kwargs = fixture(mutable=True)
                sources = [value for value in caller_sequences(args, kwargs)
                           if isinstance(value, list)]
                before = tuple(tuple(value) for value in sources)
                original = impl.hc_mixes
                fired = {"value": False}

                def mutate_after_precheck(*values, **options):
                    if not fired["value"]:
                        fired["value"] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                        args[6].clear()
                    return original(*values, **options)

                with patch.object(impl, "hc_mixes", side_effect=mutate_after_precheck):
                    result = entry(*args, **kwargs)
                self.assertTrue(fired["value"])
                actual = result.output if isinstance(result, impl.FfnTrace) else result
                assert_output(self, actual, expected)
                self.assertNotEqual(tuple(tuple(value) for value in sources), before)

                clean_args, clean_kwargs = fixture(mutable=True)
                clean_sources = [value for value in caller_sequences(clean_args, clean_kwargs)
                                 if isinstance(value, list)]
                clean_before = tuple(tuple(value) for value in clean_sources)
                entry(*clean_args, **clean_kwargs)
                self.assertEqual(tuple(tuple(value) for value in clean_sources), clean_before)

    def test_expert_table_descriptors_and_payloads_survive_all_outcomes(self):
        for entry in (impl.ffn, impl.trace_ffn):
            for outcome in ("success", "parameter", "runtime"):
                with self.subTest(entry=entry.__name__, outcome=outcome):
                    args, kwargs = fixture(mutable=True)
                    experts = args[6]
                    table_before = list(experts)
                    state_before = expert_table_state(experts)
                    if outcome == "parameter":
                        values = args[:3] + (args[3][:-1],) + args[4:]
                        with self.assertRaises(ValueError):
                            entry(*values, **kwargs)
                    elif outcome == "runtime":
                        error = ArithmeticError("injected numeric failure")
                        with patch.object(impl, "hc_mixes", side_effect=error):
                            with self.assertRaises(ArithmeticError) as caught:
                                entry(*args, **kwargs)
                        self.assertIs(caught.exception, error)
                    else:
                        entry(*args, **kwargs)
                    self.assertEqual(experts, table_before)
                    self.assertEqual(expert_table_state(experts), state_before)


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
        args, kwargs, expected = baseline()
        bad_args = (args[0][:-1],) + args[1:]
        paths = (("ordinary", impl.ffn, args, kwargs, False),
                 ("trace", impl.trace_ffn, args, kwargs, False),
                 ("ordinary-reject", impl.ffn, bad_args, kwargs, True),
                 ("trace-reject", impl.trace_ffn, bad_args, kwargs, True))
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for mode in (0, 0x2000 | 0x8040):
                for sticky in (0, 0x21):
                    for label, entry, values, options, reject in paths:
                        setting = self.Fenv.from_buffer_copy(bytes(saved))
                        setting.mxcsr = 0x1F80 | mode | sticky
                        setting.control = ((setting.control & ~0xC00)
                                           | ((mode >> 3) & 0xC00) | 0x3F)
                        setting.status = (setting.status & ~0x3F) | sticky
                        if library.fesetenv(ctypes.byref(setting)):
                            failures.append((mode, sticky, label, "set failed"))
                            continue
                        try:
                            result = entry(*values, **options)
                        except ValueError:
                            if not reject:
                                failures.append((mode, sticky, label, "unexpected rejection"))
                        else:
                            if reject:
                                failures.append((mode, sticky, label, "rejection accepted"))
                            elif isinstance(result, impl.FfnTrace):
                                try:
                                    assert_trace(self, result, expected)
                                except AssertionError as error:
                                    failures.append((mode, sticky, label, str(error)))
                            else:
                                try:
                                    assert_output(self, result, expected)
                                except AssertionError as error:
                                    failures.append((mode, sticky, label, str(error)))
                        after = self.Fenv()
                        if library.fegetenv(ctypes.byref(after)):
                            failures.append((mode, sticky, label, "get failed"))
                        elif (after.mxcsr & ~0x3F, after.control) != \
                                (setting.mxcsr & ~0x3F, setting.control):
                            failures.append((mode, sticky, label, "control changed"))
                        elif (after.mxcsr & sticky) != sticky or (after.status & sticky) != sticky:
                            failures.append((mode, sticky, label, "existing sticky cleared"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        restored_state = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(restored_state)), 0)
        self.assertEqual(bytes(restored_state), bytes(saved))
        self.assertEqual(failures, [], repr(failures))


class RuntimeBoundaryTests(unittest.TestCase):
    def test_nonfinite_intermediate_boundaries_fail_without_partial_result(self):
        args, kwargs, _ = baseline()
        cases = (
            ("collapsed-inf", "hc_pre", (INF16,) * D),
            ("normalized-inf", "rms_norm", (INF16,) * D),
            ("moe-inf", "full_moe", (INF16,) * D),
            ("moe-nan", "full_moe", (0x7FC1,) * D),
        )
        for entry in (impl.ffn, impl.trace_ffn):
            for label, symbol, value in cases:
                with self.subTest(entry=entry.__name__, boundary=label), \
                     patch.object(impl, symbol, return_value=value), \
                     patch.object(impl, "FfnOutput",
                                  side_effect=NumericCallBeforePrecheck("partial output")), \
                     patch.object(impl, "FfnTrace",
                                  side_effect=NumericCallBeforePrecheck("partial trace")):
                    with self.assertRaises(ValueError):
                        entry(*args, **kwargs)

    def test_stage_exceptions_propagate_without_result_construction(self):
        args, kwargs, _ = baseline()
        for entry in (impl.ffn, impl.trace_ffn):
            for symbol in ("hc_mixes", "hc_pre", "rms_norm", "full_moe", "hc_post"):
                error = ArithmeticError(f"{symbol} failed")
                with self.subTest(entry=entry.__name__, stage=symbol), \
                     patch.object(impl, symbol, side_effect=error), \
                     patch.object(impl, "FfnOutput",
                                  side_effect=NumericCallBeforePrecheck("partial output")), \
                     patch.object(impl, "FfnTrace",
                                  side_effect=NumericCallBeforePrecheck("partial trace")):
                    with self.assertRaises(ArithmeticError) as caught:
                        entry(*args, **kwargs)
                    self.assertIs(caught.exception, error)

    def test_final_post_may_return_bf16_infinity_after_finite_boundaries(self):
        args, kwargs, _ = baseline()
        large_x = (bf16(Fraction(2) ** 64),) * D
        large_post = (fp32(Fraction(1842, 100) * 10 ** 18),) * H
        zero_comb = (0,) * (H * H)
        next_pre = (fp32(1), fp32(2), fp32(3), fp32(4))
        for entry in (impl.ffn, impl.trace_ffn):
            with self.subTest(entry=entry.__name__), \
                 patch.object(impl, "hc_mixes",
                              return_value=(next_pre, large_post, zero_comb)), \
                 patch.object(impl, "full_moe", return_value=large_x):
                result = entry(*args, **kwargs)
            output = result.output if isinstance(result, impl.FfnTrace) else result
            self.assertEqual(output.next_pre_bits, next_pre)
            self.assertEqual(output.output_bf16, (INF16,) * (H * D))


SUITES = {
    "all": (CombinationTests, WiringSensitivityTests, PrecheckAndSnapshotTests,
            RuntimeBoundaryTests, EnvironmentTests),
    "combination": (CombinationTests, WiringSensitivityTests),
    "contract": (PrecheckAndSnapshotTests, RuntimeBoundaryTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0037 FFN Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0037 skip control")
                raise RuntimeError("P0037 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                                   for case in SUITES[arguments.suite])
        if arguments.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(selector in test.id() for selector in arguments.case))
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
