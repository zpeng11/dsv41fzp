#!/usr/bin/env python3
"""P0039 directed acceptance for the independent BF16 grouped linear oracle.

Only this new module is collected by its CLI. Numeric truth comes from exact
Fraction decoding and independent FP32/BF16 grid rounding in test_formats.
"""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bf16_grouped_expected as expected  # noqa: E402
import test_formats as fmt  # noqa: E402
from ref import bf16_grouped_linear as impl  # noqa: E402


MARKER = "P0039_BF16_GROUPED_CASES"
TRACE_FIELDS = ("output_bf16", "accumulator_bits")
ONE = 0x3F80


class ValidationOrderMismatch(AssertionError):
    """Sentinel proving evaluation started before complete prevalidation."""


def matrix(g, n, k, rows):
    rows = tuple(tuple(row) for row in rows)
    if len(rows) != g * n or any(len(row) != k for row in rows):
        raise ValueError("rows do not match G*N by K")
    return impl.Bf16GroupedMatrix(
        g, n, k, tuple(value for row in rows for value in row)
    )


def fixture(*, mutable=False):
    inputs = (ONE, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0)
    rows = (
        (ONE, 0, 0), (0, ONE, 0), (0, 0, ONE),
        (ONE, ONE, 0), (0, ONE, ONE), (ONE, 0, ONE),
    )
    descriptor = matrix(2, 3, 3, rows)
    if mutable:
        return list(inputs), dataclasses.replace(
            descriptor, weight_bf16=list(descriptor.weight_bf16)
        )
    return inputs, descriptor


def check_trace(test, trace, want):
    test.assertIsInstance(trace, impl.Bf16GroupedLinearTrace)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(trace)), TRACE_FIELDS)
    test.assertEqual(trace.output_bf16, want[0])
    test.assertEqual(trace.accumulator_bits, want[1])
    for field, width in ((trace.output_bf16, 16), (trace.accumulator_bits, 32)):
        test.assertIs(type(field), tuple)
        for value in field:
            test.assertIs(type(value), int)
            test.assertGreaterEqual(value, 0)
            test.assertLess(value, 1 << width)


def check_grouped(test, inputs, descriptor):
    want = expected.expected_grouped(
        tuple(inputs), descriptor.g, descriptor.n, descriptor.k,
        tuple(descriptor.weight_bf16),
    )
    trace = impl.trace_bf16_grouped_linear(inputs, descriptor)
    check_trace(test, trace, want)
    test.assertEqual(impl.bf16_grouped_linear(inputs, descriptor), want[0])
    return want


class NumericTests(unittest.TestCase):
    def test_group_row_column_layout_and_complete_outputs(self):
        inputs, descriptor = fixture()
        output, accumulators = check_grouped(self, inputs, descriptor)
        self.assertEqual(output, (ONE, 0x4000, 0x4040, 0x4110, 0x4130, 0x4120))
        self.assertEqual(len(accumulators), descriptor.g * descriptor.n)
        self.assertEqual(accumulators, tuple(code << 16 for code in output))
        self.assertNotEqual(output[:descriptor.n], output[descriptor.n:])

    def test_sequential_rounding_cancellation_and_k_order(self):
        descriptor = matrix(1, 2, 3, (
            (0x4B80, ONE, 0xCB80),
            (0x4B80, 0xCB80, ONE),
        ))
        inputs = (ONE,) * 3
        output, accumulators = check_grouped(self, inputs, descriptor)
        self.assertEqual(accumulators, (0, 0x3F800000))
        exact_dot = expected.expected_grouped(
            inputs, 1, 2, 3, descriptor.weight_bf16, fault="exact-dot"
        )
        reverse_k = expected.expected_grouped(
            inputs, 1, 2, 3, descriptor.weight_bf16, fault="reverse-k"
        )
        self.assertNotEqual(exact_dot[1], accumulators)
        self.assertNotEqual(reverse_k[1], accumulators)
        self.assertEqual(output, (0, ONE))

    def test_bf16_rne_even_odd_ties_and_required_landing(self):
        descriptor = matrix(1, 2, 2, (
            (ONE, 0x3B80),
            (0x3F81, 0x3B80),
        ))
        output, accumulators = check_grouped(self, (ONE, ONE), descriptor)
        self.assertEqual(accumulators, (0x3F808000, 0x3F818000))
        self.assertEqual(output, (0x3F80, 0x3F82))
        truncated = expected.expected_grouped(
            (ONE, ONE), 1, 2, 2, descriptor.weight_bf16, fault="truncate-bf16"
        )
        self.assertNotEqual(truncated[0], output)

    def test_zero_subnormal_gradual_underflow_and_signed_zero(self):
        descriptor = matrix(1, 4, 1, (
            (0,), (0x8000,), (0x3780,), (0x3700,),
        ))
        output, accumulators = check_grouped(self, (0x0001,), descriptor)
        self.assertEqual(accumulators, (0, 0, 1, 0))
        self.assertEqual(output, (0, 0, 0, 0))

    def test_finite_fp32_result_may_round_to_bf16_infinity(self):
        descriptor = matrix(1, 1, 2, ((0x7F7F, 0x7B00),))
        output, accumulators = check_grouped(self, (ONE, ONE), descriptor)
        self.assertTrue(expected.finite_fp32(accumulators[0]))
        self.assertEqual(output, (0x7F80,))

    def test_product_and_prefix_overflow_reject_before_later_cancellation(self):
        product = ((0x4000, 0x4000), matrix(1, 1, 2, ((0x7F7F, 0xFF7F),)))
        prefix = ((ONE, ONE, ONE), matrix(1, 1, 3, ((0x7F7F, 0x7F7F, 0xFF7F),)))
        self.assertEqual(
            sum((expected.value_bf16(a) * expected.value_bf16(w)
                 for a, w in zip(product[0], product[1].weight_bf16)), Fraction(0)),
            0,
        )
        for entry in (impl.bf16_grouped_linear, impl.trace_bf16_grouped_linear):
            for label, args in (("product", product), ("prefix", prefix)):
                with self.subTest(entry=entry.__name__, label=label):
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        entry(*args)


class StructureTests(unittest.TestCase):
    def test_frozen_descriptor_trace_and_shared_evaluate_core(self):
        inputs, descriptor = fixture()
        trace = impl.trace_bf16_grouped_linear(inputs, descriptor)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            descriptor.g = 3
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output_bf16 = ()

        sentinel = impl.Bf16GroupedLinearTrace((7,), (9,))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertEqual(impl.bf16_grouped_linear(inputs, descriptor), (7,))
            first_args = core.call_args.args
            self.assertIs(type(first_args[0]), tuple)
            self.assertIs(type(first_args[1].weight_bf16), tuple)
            self.assertIs(impl.trace_bf16_grouped_linear(inputs, descriptor), sentinel)
        self.assertEqual(core.call_count, 2)

    def test_private_validation_and_evaluation_interfaces(self):
        inputs, descriptor = fixture()
        dimensions, payload = impl._matrix_metadata(descriptor, "wo_a")
        self.assertEqual(dimensions, (2, 3, 3))
        self.assertIs(payload[0], descriptor.weight_bf16)
        self.assertEqual(payload[1:], ("wo_a.weight_bf16", 18))
        snapshot = impl._validate_matrix(descriptor)
        self.assertEqual(snapshot, descriptor)
        self.assertIs(type(snapshot.weight_bf16), tuple)
        input_snapshot = impl._validated_input(inputs, descriptor.g * descriptor.k)
        self.assertIs(type(input_snapshot), tuple)
        trace = impl._evaluate(input_snapshot, snapshot)
        check_trace(self, trace, expected.expected_grouped(
            inputs, descriptor.g, descriptor.n, descriptor.k,
            descriptor.weight_bf16,
        ))


class ValidationTests(unittest.TestCase):
    def entries(self):
        return (impl.bf16_grouped_linear, impl.trace_bf16_grouped_linear)

    def test_descriptor_dimensions_lengths_and_sequence_metadata(self):
        inputs, descriptor = fixture()
        for entry in self.entries():
            with self.assertRaises(TypeError):
                entry(inputs, object())
            for change, error in (
                ({"g": True}, TypeError), ({"n": 1.0}, TypeError),
                ({"k": "3"}, TypeError), ({"g": 0}, ValueError),
                ({"n": -1}, ValueError), ({"k": 0}, ValueError),
                ({"weight_bf16": 5}, TypeError),
                ({"weight_bf16": descriptor.weight_bf16[:-1]}, ValueError),
                ({"weight_bf16": descriptor.weight_bf16 + (0,)}, ValueError),
            ):
                with self.subTest(entry=entry.__name__, change=change):
                    with self.assertRaises(error):
                        entry(inputs, dataclasses.replace(descriptor, **change))
            view = memoryview(bytearray(36)).cast("H", shape=(6, 3))
            with self.assertRaises(TypeError):
                entry(inputs, dataclasses.replace(descriptor, weight_bf16=view))

    def test_input_sequence_length_bool_width_and_finiteness(self):
        inputs, descriptor = fixture()
        for entry in self.entries():
            for bad in (5, 1.5, True, None, iter(inputs), (v for v in inputs)):
                with self.assertRaises(TypeError):
                    entry(bad, descriptor)
            for bad in ((), inputs[:-1], inputs + (0,)):
                with self.assertRaises(ValueError):
                    entry(bad, descriptor)
            for bad, error in (
                (True, TypeError), (1.0, TypeError), (-1, ValueError),
                (0x10000, ValueError), (0x7F80, ValueError),
                (0xFF80, ValueError), (0x7FC1, ValueError),
            ):
                with self.subTest(entry=entry.__name__, bad=bad):
                    with self.assertRaises(error):
                        entry(inputs[:-1] + (bad,), descriptor)
            view = memoryview(bytearray(12)).cast("H", shape=(2, 3))
            with self.assertRaises(TypeError):
                entry(view, descriptor)

    def test_late_group_weight_is_fully_validated_before_evaluation(self):
        inputs, descriptor = fixture()
        for bad, error in (
            (True, TypeError), (1.0, TypeError), (-1, ValueError),
            (0x10000, ValueError), (0x7F80, ValueError),
            (0xFF80, ValueError), (0x7FC1, ValueError),
        ):
            changed = dataclasses.replace(
                descriptor, weight_bf16=descriptor.weight_bf16[:-1] + (bad,)
            )
            for entry in self.entries():
                with self.subTest(entry=entry.__name__, bad=bad), \
                     patch.object(impl, "_evaluate",
                                  side_effect=ValidationOrderMismatch("evaluated")):
                    with self.assertRaises(error):
                        entry(inputs, changed)

    def test_all_metadata_and_lengths_precede_any_payload_read(self):
        class ExplodingSequence(Sequence):
            def __init__(self, length):
                self.length = length
                self.reads = 0

            def __len__(self):
                return self.length

            def __getitem__(self, index):
                self.reads += 1
                raise ValidationOrderMismatch("payload read")

        for entry in self.entries():
            weights = ExplodingSequence(18)
            short_input = ExplodingSequence(5)
            descriptor = impl.Bf16GroupedMatrix(2, 3, 3, weights)
            with self.assertRaises(ValueError):
                entry(short_input, descriptor)
            self.assertEqual((short_input.reads, weights.reads), (0, 0))

            bad_weights = ExplodingSequence(17)
            good_input = ExplodingSequence(6)
            descriptor = impl.Bf16GroupedMatrix(2, 3, 3, bad_weights)
            with self.assertRaises(ValueError):
                entry(good_input, descriptor)
            self.assertEqual((good_input.reads, bad_weights.reads), (0, 0))

    def test_snapshot_length_change_and_immutable_consumption(self):
        class ChangingSequence(Sequence):
            def __init__(self, reported, values):
                self.reported = reported
                self.values = tuple(values)

            def __len__(self):
                return self.reported

            def __getitem__(self, index):
                return self.values[index]

        inputs, descriptor = fixture()
        cases = (
            (ChangingSequence(len(inputs), inputs[:-1]), descriptor),
            (ChangingSequence(len(inputs), inputs + (0,)), descriptor),
            (inputs, dataclasses.replace(
                descriptor,
                weight_bf16=ChangingSequence(
                    len(descriptor.weight_bf16), descriptor.weight_bf16[:-1]
                ),
            )),
            (inputs, dataclasses.replace(
                descriptor,
                weight_bf16=ChangingSequence(
                    len(descriptor.weight_bf16), descriptor.weight_bf16 + (0,)
                ),
            )),
        )
        for entry in self.entries():
            for args in cases:
                with self.assertRaises(ValueError):
                    entry(*args)

        mutable_input, mutable_matrix = fixture(mutable=True)
        original_input = mutable_input[:]
        original_weights = mutable_matrix.weight_bf16[:]
        want = expected.expected_grouped(
            tuple(original_input), mutable_matrix.g, mutable_matrix.n,
            mutable_matrix.k, tuple(original_weights),
        )
        original_multiply = impl._multiply_fp32_bits
        changed = [False]

        def mutate(left, right):
            if not changed[0]:
                changed[0] = True
                mutable_input[:] = [0] * len(mutable_input)
                mutable_matrix.weight_bf16[:] = [0] * len(mutable_matrix.weight_bf16)
            return original_multiply(left, right)

        with patch.object(impl, "_multiply_fp32_bits", side_effect=mutate):
            trace = impl.trace_bf16_grouped_linear(mutable_input, mutable_matrix)
        self.assertTrue(changed[0])
        check_trace(self, trace, want)

    def test_public_calls_never_modify_mutable_inputs(self):
        for entry in self.entries():
            inputs, descriptor = fixture(mutable=True)
            before = (inputs[:], descriptor.weight_bf16[:])
            entry(inputs, descriptor)
            self.assertEqual((inputs, descriptor.weight_bf16), before)
            descriptor.weight_bf16[-1] = 0x7F80
            before = (inputs[:], descriptor.weight_bf16[:])
            with self.assertRaises(ValueError):
                entry(inputs, descriptor)
            self.assertEqual((inputs, descriptor.weight_bf16), before)


class SensitivityTests(unittest.TestCase):
    def test_completed_wrong_layout_reduction_and_landing_models_differ(self):
        inputs, descriptor = fixture()
        baseline = expected.expected_grouped(
            inputs, descriptor.g, descriptor.n, descriptor.k,
            descriptor.weight_bf16,
        )
        self.assertEqual(impl.trace_bf16_grouped_linear(inputs, descriptor),
                         impl.Bf16GroupedLinearTrace(baseline[0], baseline[1]))
        completed = (
            "swap-input-groups", "cross-group-weight", "rotate-rows",
        )
        for fault in completed:
            with self.subTest(fault=fault):
                wrong = expected.expected_grouped(
                    inputs, descriptor.g, descriptor.n, descriptor.k,
                    descriptor.weight_bf16, fault=fault,
                )
                self.assertEqual(len(wrong[0]), len(baseline[0]))
                self.assertNotEqual(wrong, baseline)

        order_matrix = matrix(1, 2, 3, (
            (0x4B80, ONE, 0xCB80), (0x4B80, 0xCB80, ONE),
        ))
        order_input = (ONE,) * 3
        order_baseline = expected.expected_grouped(
            order_input, 1, 2, 3, order_matrix.weight_bf16
        )
        for fault in ("reverse-k", "exact-dot"):
            wrong = expected.expected_grouped(
                order_input, 1, 2, 3, order_matrix.weight_bf16, fault=fault
            )
            self.assertEqual(len(wrong[0]), len(order_baseline[0]))
            self.assertNotEqual(wrong, order_baseline)

        fma_input = (0x0001, 0x0001)
        fma_matrix = matrix(1, 1, 2, ((0x3780, 0x3700),))
        fma_baseline = expected.expected_grouped(
            fma_input, 1, 1, 2, fma_matrix.weight_bf16
        )
        fma_wrong = expected.expected_grouped(
            fma_input, 1, 1, 2, fma_matrix.weight_bf16,
            fault="step-fma",
        )
        self.assertEqual(fma_baseline, ((0,), (1,)))
        self.assertEqual(fma_wrong, ((0,), (2,)))
        self.assertEqual(fma_wrong[0], fma_baseline[0])
        self.assertNotEqual(fma_wrong[1], fma_baseline[1])
        self.assertEqual(
            impl.trace_bf16_grouped_linear(fma_input, fma_matrix).accumulator_bits,
            fma_baseline[1],
        )

        tie_matrix = matrix(1, 2, 2, ((ONE, 0x3B80), (0x3F81, 0x3B80)))
        tie_baseline = expected.expected_grouped(
            (ONE, ONE), 1, 2, 2, tie_matrix.weight_bf16
        )
        wrong = expected.expected_grouped(
            (ONE, ONE), 1, 2, 2, tie_matrix.weight_bf16,
            fault="truncate-bf16",
        )
        self.assertEqual(wrong[1], tie_baseline[1])
        self.assertNotEqual(wrong[0], tie_baseline[0])


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [
            ("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
            ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
            ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
            ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
            ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
            ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
            ("mxcsr", ctypes.c_uint),
        ]

    def test_complete_mxcsr_success_parameter_and_runtime_rejection(self):
        self.assertEqual(
            (sys.platform, platform.machine(), platform.libc_ver()[0]),
            ("linux", "x86_64", "glibc"),
        )
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        layout = fixture()
        rounding = (
            (ONE, ONE, ONE),
            matrix(1, 2, 3, (
                (0x4B80, ONE, 0xCB80),
                (0x4B80, 0xCB80, ONE),
            )),
        )
        underflow = (
            (0x0001, 0x0001),
            matrix(1, 1, 2, ((0x3780, 0x3700),)),
        )
        tie = (
            (ONE, ONE),
            matrix(1, 2, 2, ((ONE, 0x3B80), (0x3F81, 0x3B80))),
        )
        successes = tuple(
            (label, args, expected.expected_grouped(
                args[0], args[1].g, args[1].n, args[1].k,
                args[1].weight_bf16,
            ))
            for label, args in (
                ("layout-success", layout),
                ("rounding-cancellation-success", rounding),
                ("subnormal-underflow-success", underflow),
                ("bf16-tie-success", tie),
            )
        )
        self.assertEqual(successes[1][2][1], (0, 0x3F800000))
        self.assertEqual(successes[2][2], ((0,), (1,)))
        self.assertEqual(successes[3][2], (
            (0x3F80, 0x3F82), (0x3F808000, 0x3F818000),
        ))
        parameter = (layout[0][:-1] + (0x7F80,), layout[1])
        runtime = ((0x4000,), matrix(1, 1, 1, ((0x7F7F,),)))
        paths = tuple(
            (f"{entry.__name__}-{label}", entry, args, None, want)
            for entry in (impl.bf16_grouped_linear, impl.trace_bf16_grouped_linear)
            for label, args, want in successes
        ) + tuple(
            (f"{entry.__name__}-{kind}", entry, args, ValueError, None)
            for entry in (impl.bf16_grouped_linear, impl.trace_bf16_grouped_linear)
            for kind, args in (
                ("parameter-reject", parameter),
                ("runtime-reject", runtime),
            )
        )
        settings = tuple(
            (rounding | denormals, sticky, False)
            for rounding in (0, 0x2000, 0x4000, 0x6000)
            for denormals in (0, 0x8000, 0x40, 0x8040)
            for sticky in (0, 0x3F)
        ) + ((0, 0, True), (0, 0x3F, True))

        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for mode, sticky, unmask_overflow in settings:
                for label, entry, args, expected_error, want in paths:
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | mode | sticky
                    if unmask_overflow:
                        setting.mxcsr &= ~0x400
                    setting.control = (
                        (setting.control & ~0xC3F)
                        | ((mode >> 3) & 0xC00) | 0x3F
                    )
                    setting.status = (setting.status & ~0x3F) | sticky
                    detail = (mode, sticky, unmask_overflow, label)
                    if library.fesetenv(ctypes.byref(setting)):
                        failures.append(detail + ("set failed",))
                        continue
                    before = self.Fenv()
                    library.fegetenv(ctypes.byref(before))
                    result = error = None
                    try:
                        result = entry(*args)
                    except Exception as caught:
                        error = caught
                    after = self.Fenv()
                    library.fegetenv(ctypes.byref(after))
                    if bytes(after) != bytes(before):
                        failures.append(detail + ("environment changed",))
                    if expected_error is None:
                        if error is not None:
                            failures.append(detail + (type(error).__name__,))
                        elif entry is impl.trace_bf16_grouped_linear:
                            if (result.output_bf16, result.accumulator_bits) != want:
                                failures.append(detail + ("trace mismatch",))
                        elif result != want[0]:
                            failures.append(detail + ("ordinary mismatch",))
                    elif type(error) is not expected_error:
                        failures.append(detail + (
                            "wrong rejection", type(error).__name__ if error else None,
                        ))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        restored_state = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(restored_state)), 0)
        self.assertEqual(bytes(restored_state), bytes(saved))
        self.assertEqual(failures, [], repr(failures))


SUITES = {
    "numeric": (NumericTests, StructureTests),
    "validation": (ValidationTests,),
    "sensitivity": (SensitivityTests,),
    "environment": (EnvironmentTests,),
    "all": (NumericTests, StructureTests, ValidationTests,
            SensitivityTests, EnvironmentTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0039 BF16 grouped reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(case) for case in SUITES[args.suite]
    )
    if args.case:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(selector in test.id() for selector in args.case)
        )
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    print("P0039 BF16 grouped reference acceptance; standard library only", flush=True)
    print(
        f"Python: {sys.version}; platform: {platform.platform()}; "
        f"machine: {platform.machine()}",
        flush=True,
    )
    sys.exit(main())
