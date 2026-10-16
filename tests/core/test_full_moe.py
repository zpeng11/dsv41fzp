#!/usr/bin/env python3
"""P0031 full-MoE composition, independent join expectations, and failure contracts.

Older suites supply fixtures and independent expectations, not collected tests.
Source mutations live in full_moe_sensitivity.py.
"""

import argparse
import contextlib
import ctypes
import dataclasses
import decimal
import functools
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_formats as fmt
import test_moe as routed_expected
import test_shared_expert as shared_expected
from ref import expert as expert_impl
from ref import full_moe as impl

D = H = 32
N = 9
INF = 0x7F800000
QNAN = 0x7FC00000
MARKER = "P0031_MEASURABLE_CASES"


def independent_merge(routed_bits, shared_bf16):
    """Use exact test-side FP32 addition and an independent BF16 grid search."""
    if len(routed_bits) != len(shared_bf16):
        raise ValueError("join lengths differ")
    merged = tuple(routed_expected.expected_add(a, b << 16)
                   for a, b in zip(routed_bits, shared_bf16))
    return merged, tuple(fmt.nearest_bf16_bits(bits) for bits in merged)


def make_text_case():
    _, gate, bias, _, experts = routed_expected.fixture()
    inputs, w1, w2, w3 = shared_expected.fixture(D, H)
    return (inputs, gate, bias, experts, w1, w2, w3), {}


def make_image_case():
    args, _ = make_text_case()
    return args, {"image_token": True, "bias_vl_bits": routed_expected.fixture()[3]}


CASE_BUILDERS = {"text": make_text_case, "image": make_image_case}


def expected_case(args, kwargs):
    """Each expected stage consumes only the preceding independent expectation."""
    route, indices, traces, partials, output = routed_expected.expected_combination(
        *args[:4], **kwargs)
    shared = shared_expected.expected_shared_expert(args[0], *args[4:])
    merged, final = independent_merge(output, shared["output_bf16"])
    return {
        "routed": {"route": route, "indices": indices, "expert_traces": traces,
                   "partial_sums_bits": partials, "output_bits": output},
        "shared": shared, "merged_bits": merged, "output_bf16": final,
    }


@functools.lru_cache(maxsize=None)
def case_expectation(name):
    return expected_case(*CASE_BUILDERS[name]())


def assert_fp32_vector(test, actual, expected, label):
    expected = tuple(shared_expected.NAN if (value & 0x7FFFFFFF) > INF else value
                     for value in expected)
    shared_expected.check_sequence(test, actual, expected, label, 32)


def assert_bf16_vector(test, actual, expected, label):
    expected = tuple(shared_expected.NAN if (value & 0x7FFF) > 0x7F80 else value
                     for value in expected)
    shared_expected.check_sequence(test, actual, expected, label, 16)


def assert_trace(test, trace, expected):
    test.assertIsInstance(trace, impl.MoETrace)
    routed = expected["routed"]
    routed_expected.assert_route_trace(test, trace.routed.route, routed["route"])
    test.assertEqual(trace.routed.expert_indices, routed["indices"])
    test.assertEqual(trace.routed.expert_traces, routed["expert_traces"])
    routed_expected.assert_fp32_partials(
        test, trace.routed.partial_sums_bits, routed["partial_sums_bits"])
    assert_fp32_vector(test, trace.routed.output_bits, routed["output_bits"], "routed")
    shared_expected.check_trace(test, trace.shared, expected["shared"], "shared")
    assert_fp32_vector(test, trace.merged_bits, expected["merged_bits"], "merged")
    assert_bf16_vector(test, trace.output_bf16, expected["output_bf16"], "output")


def hidden_rejection_case():
    args, kwargs = make_text_case()
    negative_overflow = shared_expected.constant_matrix(H, D, 0xFE, 0xFE)
    return ((0x3F80,) * D, *args[1:4], negative_overflow, *args[5:]), kwargs


class RealCombinationTests(unittest.TestCase):
    def test_real_text_and_image_all_stages(self):
        for name, maker in CASE_BUILDERS.items():
            with self.subTest(case=name):
                args, kwargs = maker()
                expected = case_expectation(name)
                direct = impl.moe(*args, **kwargs)
                trace = impl.trace_moe(*args, **kwargs)
                assert_bf16_vector(self, direct, expected["output_bf16"], name)
                assert_trace(self, trace, expected)
                self.assertEqual(trace.output_bf16, direct)
                self.assertTrue(any(expected["routed"]["output_bits"]))
                self.assertTrue(any(expected["shared"]["output_bf16"]))
                without_shared = tuple(fmt.nearest_bf16_bits(x)
                                       for x in expected["routed"]["output_bits"])
                self.assertNotEqual(direct, without_shared)
        self.assertNotEqual(case_expectation("text")["routed"]["indices"],
                            case_expectation("image")["routed"]["indices"])

    def test_shared_core_and_same_input_snapshot(self):
        args, kwargs = make_image_case()
        for entry, names in ((impl.moe, ("routed", "shared_expert")),
                             (impl.trace_moe, ("trace_routed", "trace_shared_expert"))):
            with self.subTest(entry=entry.__name__), contextlib.ExitStack() as stack:
                core = stack.enter_context(patch.object(impl, "_evaluate", wraps=impl._evaluate))
                calls = [stack.enter_context(patch.object(impl, name, wraps=getattr(impl, name)))
                         for name in names]
                entry(*args, **kwargs)
                core.assert_called_once()
                for call in calls:
                    call.assert_called_once()
                self.assertIs(calls[0].call_args.args[0], calls[1].call_args.args[0])
                self.assertEqual(calls[0].call_args.args[0], args[0])

    def test_frozen_trace_and_image_fallback(self):
        args, _ = make_text_case()
        trace = impl.trace_moe(*args)
        self.assertEqual(tuple(field.name for field in dataclasses.fields(trace)),
                         ("routed", "shared", "merged_bits", "output_bf16"))
        self.assertIsInstance(trace.routed, impl.RoutedTrace)
        self.assertIsInstance(trace.shared, impl.SharedExpertTrace)
        self.assertIs(type(trace.merged_bits), tuple)
        self.assertIs(type(trace.output_bf16), tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output_bf16 = ()
        for entry in (impl.moe, impl.trace_moe):
            self.assertEqual(entry(*args), entry(*args, image_token=True))


class MergeBoundaryTests(unittest.TestCase):
    CASES = (
        (0, 0x0001, 0x00010000, 0x0001),
        (0x80000001, 0x0001, 0x0000FFFF, 0x0001),
        (0, 0x8000, 0, 0),
        (0x80000000, 0x8000, 0x80000000, 0x8000),
        (0x3F800000, 0xBF80, 0, 0),
        (0x00000001, 0x8001, 0x8000FFFF, 0x8001),
        (0x3F808000, 0, 0x3F808000, 0x3F80),
        (0x3F818000, 0, 0x3F818000, 0x3F82),
        (0x3F817FFF, 0x3400, 0x3F818000, 0x3F82),
        (0x3F800000, 0x0001, 0x3F800000, 0x3F80),
        (0x7F7FFFFF, 0x7F7F, INF, 0x7F80),
        (0xFF7FFFFF, 0xFF7F, 0xFF800000, 0xFF80),
        (INF, 0xFF80, QNAN, 0x7FC0),
        (0xFF800000, 0x3F80, 0xFF800000, 0xFF80),
        (0x7FC01234, 0, QNAN, 0x7FC0),
        (0x3F800000, 0xFF81, QNAN, 0x7FC0),
    )

    def test_directed_merge_boundaries(self):
        for routed, shared, merged, output in self.CASES:
            with self.subTest(routed=hex(routed), shared=hex(shared)):
                expected = independent_merge((routed,), (shared,))
                assert_fp32_vector(self, expected[0], (merged,), "independent merge")
                assert_bf16_vector(self, expected[1], (output,), "independent conversion")
                actual = impl._merge((routed,), (shared,))
                assert_fp32_vector(self, actual[0], expected[0], "merge")
                assert_bf16_vector(self, actual[1], expected[1], "conversion")

    def test_public_entries_propagate_special_branch_outputs(self):
        args, kwargs = make_text_case()
        routed = tuple(item[0] for item in self.CASES) * 2
        shared = tuple(item[1] for item in self.CASES) * 2
        expected = independent_merge(routed, shared)
        rtrace = dataclasses.replace(impl.trace_routed(*args[:4]), output_bits=routed)
        strace = dataclasses.replace(impl.trace_shared_expert(args[0], *args[4:]),
                                    output_bf16=shared)
        with patch.object(impl, "routed", return_value=routed), \
             patch.object(impl, "shared_expert", return_value=shared), \
             patch.object(impl, "trace_routed", return_value=rtrace), \
             patch.object(impl, "trace_shared_expert", return_value=strace):
            direct, trace = impl.moe(*args, **kwargs), impl.trace_moe(*args, **kwargs)
        assert_bf16_vector(self, direct, expected[1], "injected direct")
        assert_fp32_vector(self, trace.merged_bits, expected[0], "injected merge")
        assert_bf16_vector(self, trace.output_bf16, expected[1], "injected trace")

    def test_join_input_and_comparator_guards(self):
        for values, error in ((((0,), (0, 0)), ValueError),
                              (((True,), (0,)), TypeError),
                              (((1 << 32,), (0,)), ValueError),
                              (((0,), (-1,)), ValueError)):
            with self.assertRaises(error):
                impl._merge(*values)
        for compare, nan, width in ((assert_bf16_vector, 0x7FC0, 16),
                                    (assert_fp32_vector, QNAN, 32)):
            compare(self, (nan | 1 | (1 << (width - 1)),), (nan,), "valid NaN payload")
            for wrong in (-1, True, 1 << width, (1 << width) | nan, 0):
                with self.assertRaises(AssertionError):
                    compare(self, (wrong,), (nan,), "bad raw value")


class ValidationOrderMismatch(AssertionError):
    pass


@contextlib.contextmanager
def branches_disabled():
    with contextlib.ExitStack() as stack:
        for name in ("routed", "trace_routed", "shared_expert", "trace_shared_expert"):
            stack.enter_context(patch.object(
                impl, name, side_effect=ValidationOrderMismatch("evaluation before precheck")))
        yield


class UnionValidationTests(unittest.TestCase):
    def test_union_rejections_precede_both_branches(self):
        args, _ = make_text_case()
        inputs, gate, bias, experts, w1, w2, w3 = args
        cases = []
        for index in (4, 5, 6):
            for field, code in (("w_codes", 0x7F), ("scale_b", 0xFF)):
                matrix = args[index]
                values = getattr(matrix, field)
                broken = dataclasses.replace(matrix, **{field: values[:-1] + (code,)})
                cases.append((f"{index}/{field}/late", args[:index] + (broken,) + args[index + 1:], {}, ValueError))
        h64 = (shared_expected.matrix(64, D), shared_expected.matrix(D, 64), shared_expected.matrix(64, D))
        d64 = (shared_expected.matrix(H, 64), shared_expected.matrix(64, H), shared_expected.matrix(H, 64))
        broken = list(experts)
        broken[-1] = dataclasses.replace(experts[-1], w2=dataclasses.replace(
            experts[-1].w2, scale_b=experts[-1].w2.scale_b[:-1] + (0xFF,)))
        self.assertNotIn(N - 1, case_expectation("text")["routed"]["indices"])
        vision = make_image_case()[1]["bias_vl_bits"]
        view = memoryview(bytes(H * D)).cast("B", shape=(H, D))
        cases.extend((
            ("shared H", args[:4] + h64, {}, ValueError),
            ("shared D", args[:4] + d64, {}, ValueError),
            ("shared type", args[:4] + (object(), w2, w3), {}, TypeError),
            ("shared length", args[:4] + (dataclasses.replace(w1, w_codes=w1.w_codes[:-1]), w2, w3), {}, ValueError),
            ("shared bool", args[:4] + (dataclasses.replace(w1, w_codes=(True,) + w1.w_codes[1:]), w2, w3), {}, TypeError),
            ("shared ndim", args[:4] + (dataclasses.replace(w1, w_codes=view), w2, w3), {}, TypeError),
            ("input length", (inputs[:-1],) + args[1:], {}, ValueError),
            ("input nonfinite", (inputs[:-1] + (0x7F80,),) + args[1:], {}, ValueError),
            ("input type", (5,) + args[1:], {}, TypeError),
            ("expert iterator", args[:3] + (iter(experts),) + args[4:], {}, TypeError),
            ("unselected expert", args[:3] + (tuple(broken),) + args[4:], {}, ValueError),
            ("unused vision bias", args, {"bias_vl_bits": vision[:-1] + (INF,)}, ValueError),
            ("unused text bias", args[:2] + (bias[:-1] + (INF,),) + args[3:],
             {"image_token": True, "bias_vl_bits": vision}, ValueError),
            ("image bool", args, {"image_token": 1}, TypeError),
        ))
        for label, values, options, error in cases:
            for entry in (impl.moe, impl.trace_moe):
                with self.subTest(case=label, entry=entry.__name__), branches_disabled():
                    with self.assertRaises(error):
                        entry(*values, **options)

    def test_input_snapshotted_once_for_both_entries(self):
        class Once(Sequence):
            def __init__(self, values):
                self.values, self.iterations = values, 0

            def __len__(self):
                return len(self.values)

            def __getitem__(self, index):
                return self.values[index]

            def __iter__(self):
                self.iterations += 1
                if self.iterations != 1:
                    raise ValidationOrderMismatch("caller input read again")
                return iter(self.values)

        args, kwargs = make_image_case()
        for entry in (impl.moe, impl.trace_moe):
            sequence = Once(args[0])
            result = entry(sequence, *args[1:], **kwargs)
            output = result.output_bf16 if isinstance(result, impl.MoETrace) else result
            self.assertEqual(output, case_expectation("image")["output_bf16"])
            self.assertEqual(sequence.iterations, 1)

    def test_only_snapshots_are_consumed_and_readonly_inputs_survive(self):
        args, kwargs = make_image_case()
        for entry, symbol in ((impl.moe, "routed"), (impl.trace_moe, "trace_routed")):
            with self.subTest(entry=entry.__name__):
                buffers = []

                def mutable(values):
                    values = list(values)
                    buffers.append(values)
                    return values

                def matrix(value):
                    if isinstance(value, expert_impl.FP4Matrix):
                        return dataclasses.replace(value, w_packed=mutable(value.w_packed),
                                                   scale_b=mutable(value.scale_b))
                    return dataclasses.replace(value, w_codes=mutable(value.w_codes),
                                               scale_b=mutable(value.scale_b))

                experts = [impl.FP4Expert(*(matrix(m) for m in (e.w1, e.w2, e.w3)))
                           for e in args[3]]
                values = (mutable(args[0]), dataclasses.replace(args[1],
                          weight_bf16=mutable(args[1].weight_bf16)), mutable(args[2]),
                          experts, *(matrix(m) for m in args[4:]))
                options = dict(kwargs, bias_vl_bits=mutable(kwargs["bias_vl_bits"]))
                snapshot = tuple(tuple(value) for value in buffers)
                result = entry(*values, **options)
                self.assertEqual(tuple(tuple(value) for value in buffers), snapshot)
                expected = result.output_bf16 if isinstance(result, impl.MoETrace) else result
                self.assertEqual(expected, case_expectation("image")["output_bf16"])
                original = getattr(impl, symbol)

                def mutate(*positional, **keywords):
                    for value in buffers:
                        value[:] = [0] * len(value)
                    experts.clear()
                    return original(*positional, **keywords)

                with patch.object(impl, symbol, side_effect=mutate):
                    result = entry(*values, **options)
                actual = result.output_bf16 if isinstance(result, impl.MoETrace) else result
                self.assertEqual(actual, expected)


class FailurePropagationTests(unittest.TestCase):
    def test_branch_failures_propagate_without_join_or_result(self):
        args, kwargs = make_image_case()
        for entry, symbols in ((impl.moe, ("routed", "shared_expert")),
                               (impl.trace_moe, ("trace_routed", "trace_shared_expert"))):
            for symbol in symbols:
                for error in (ValueError("hidden refused"), ArithmeticError("uncertified")):
                    with self.subTest(entry=entry.__name__, branch=symbol, error=type(error)), \
                         patch.object(impl, symbol, side_effect=error), \
                         patch.object(impl, "_merge", side_effect=ValidationOrderMismatch("partial join")):
                        with self.assertRaises(type(error)) as caught:
                            entry(*args, **kwargs)
                        self.assertIs(caught.exception, error)

    def test_actual_shared_hidden_rejection(self):
        args, kwargs = hidden_rejection_case()
        for entry in (impl.moe, impl.trace_moe):
            with patch.object(impl, "_merge", side_effect=ValidationOrderMismatch("partial join")):
                with self.assertRaisesRegex(ValueError, "bridge output"):
                    entry(*args, **kwargs)


def environment_cases():
    args, kwargs = make_text_case()
    runtime_args, runtime_kwargs = hidden_rejection_case()
    return (("success", args, kwargs, None),
            ("parameter", (args[0][:-1],) + args[1:], kwargs, ValueError),
            ("hidden", runtime_args, runtime_kwargs, ValueError))


class EnvironmentTests(unittest.TestCase):
    def test_decimal_context_is_preserved(self):
        expected = case_expectation("text")
        for rounding in (decimal.ROUND_FLOOR, decimal.ROUND_CEILING):
            for entry in (impl.moe, impl.trace_moe):
                for label, args, kwargs, error in environment_cases():
                    with self.subTest(rounding=rounding, entry=entry.__name__, path=label), \
                         decimal.localcontext() as context:
                        context.prec, context.Emin, context.Emax = 2, -2, 2
                        context.rounding = rounding
                        for signal in context.traps:
                            context.traps[signal] = True
                        context.clear_flags()
                        context.flags[decimal.Inexact] = True
                        before = (context.prec, context.Emin, context.Emax, context.rounding,
                                  dict(context.traps), dict(context.flags))
                        if error:
                            with self.assertRaises(error):
                                entry(*args, **kwargs)
                        else:
                            value = entry(*args, **kwargs)
                            if isinstance(value, impl.MoETrace):
                                assert_trace(self, value, expected)
                            else:
                                self.assertEqual(value, expected["output_bf16"])
                        after = (context.prec, context.Emin, context.Emax, context.rounding,
                                 dict(context.traps), dict(context.flags))
                        self.assertEqual(after, before)

    def test_env_a_control_sticky_and_restoration(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))

        class Fenv(ctypes.Structure):
            _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                        ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                        ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                        ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                        ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                        ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                        ("mxcsr", ctypes.c_uint)]

        self.assertEqual((ctypes.sizeof(Fenv), Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(Fenv),)
            function.restype = ctypes.c_int
        expected, cases = case_expectation("text"), environment_cases()
        saved = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        calls = 0
        for rounding in (0, 0x2000, 0x4000, 0x6000):
            for denormals in (0, 0x8000, 0x40, 0x8040):
                for sticky in (0, 0x3F):
                    for entry in (impl.moe, impl.trace_moe):
                        for label, args, kwargs, error in cases:
                            setting = Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | rounding | denormals | sticky
                            setting.control = ((setting.control & ~0xC3F) |
                                               ((rounding >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            before, after, restored_state = Fenv(), Fenv(), Fenv()
                            result = caught = None
                            try:
                                installed = library.fesetenv(ctypes.byref(setting))
                                before_code = library.fegetenv(ctypes.byref(before))
                                try:
                                    result = entry(*args, **kwargs)
                                except Exception as exception:
                                    caught = exception
                                after_code = library.fegetenv(ctypes.byref(after))
                            finally:
                                restored = library.fesetenv(ctypes.byref(saved))
                                restore_code = library.fegetenv(ctypes.byref(restored_state))
                            calls += 1
                            with self.subTest(mode=hex(rounding | denormals), sticky=sticky,
                                              entry=entry.__name__, path=label):
                                self.assertEqual((installed, before_code, after_code, restored, restore_code), (0,) * 5)
                                self.assertEqual(bytes(restored_state), bytes(saved))
                                self.assertEqual(before.mxcsr, setting.mxcsr)
                                self.assertEqual(before.control, setting.control)
                                self.assertEqual(before.status & 0x3F, sticky)
                                self.assertEqual((after.mxcsr & ~0x3F, after.control),
                                                 (before.mxcsr & ~0x3F, before.control))
                                self.assertEqual(after.mxcsr & sticky, sticky)
                                self.assertEqual(after.status & sticky, sticky)
                                self.assertIs(type(caught) if caught else None, error)
                                if error is None:
                                    if isinstance(result, impl.MoETrace):
                                        assert_trace(self, result, expected)
                                    else:
                                        self.assertEqual(result, expected["output_bf16"])
        self.assertEqual(calls, 192)
        print(f"P0031_ENV_CALLS {calls}", flush=True)


class HarnessTests(unittest.TestCase):
    def test_entry_failures_and_external_cwd(self):
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        environment.pop("PYTHONPATH", None)
        commands = ((["--suite", "merge", "--case", "test_directed_merge_boundaries"], 0),
                    (["--case", "not_a_test"], 2),
                    (["--control", "error"], 1), (["--control", "skip"], 1))
        with tempfile.TemporaryDirectory(prefix="p0031-cwd-") as directory:
            for arguments, expected in commands:
                with self.subTest(arguments=arguments):
                    process = subprocess.run([sys.executable, str(Path(__file__).resolve()), *arguments],
                                             cwd=directory, env=environment, capture_output=True,
                                             text=True, timeout=120)
                    self.assertEqual(process.returncode, expected, process.stdout + process.stderr)
                    if expected == 0:
                        self.assertIn(f"{MARKER} 1", process.stdout)


SUITE_CLASSES = {
    "combination": (RealCombinationTests,), "merge": (MergeBoundaryTests,),
    "validation": (UnionValidationTests, FailurePropagationTests),
    "environment": (EnvironmentTests,), "harness": (HarnessTests,),
}
SUITE_CLASSES["all"] = tuple(case for cases in SUITE_CLASSES.values() for case in cases)


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0031 full-MoE oracle acceptance")
    parser.add_argument("--suite", choices=tuple(SUITE_CLASSES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0031 skip control")
                raise RuntimeError("P0031 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                                   for case in SUITE_CLASSES[arguments.suite])
        if arguments.cases:
            suite = unittest.TestSuite(test for test in iter_tests(suite)
                                      if any(selector in test.id() for selector in arguments.cases))
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
