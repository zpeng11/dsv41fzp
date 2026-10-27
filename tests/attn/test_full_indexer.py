#!/usr/bin/env python3
"""P0051 Full Indexer reference contract, environment and acceptance entry."""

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
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "tests/quant", ROOT / "tests/core", ROOT / "tests/attn"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from ref import full_indexer as impl  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402
from full_indexer_numeric import CombinationTests, WiringFaultTests, RuntimeDomainTests  # noqa: E402

MARKER = "P0051_FULL_INDEXER_CASES"
DIM, RANK, HEADS, INDEX_DIM = 32, 32, 2, 64


def zero_case(position=3):
    rows = (position + 1) // 2
    params = impl.FullIndexerParams(
        FP8Matrix(HEADS * INDEX_DIM, RANK, (0,) * (HEADS * INDEX_DIM * RANK),
                  (127,) * (HEADS * INDEX_DIM // 32)),
        (0,) * (HEADS * DIM),
    )
    history = impl.FullIndexerHistory((0,) * (rows * INDEX_DIM // 2),
                                      (127,) * (rows * INDEX_DIM // 32))
    return (0x3F80,) * DIM, (0x4000,) * RANK, position, history, params


def run(*args, observe=False, **options):
    dimensions = dict(dim=DIM, q_rank=RANK, heads=HEADS, index_head_dim=INDEX_DIM)
    dimensions.update(options)
    return impl._full_indexer(*args, observe=observe, **dimensions)


def payloads(args):
    x, qr, _, history, params = args
    return (x, qr, params.wq_b.w_codes, params.wq_b.scale_b,
            params.weights_proj_bf16, history.packed, history.scales)


def replaced(args, role, values):
    x, qr, position, history, params = args
    if role == 0:
        x = values
    elif role == 1:
        qr = values
    elif role in (2, 3):
        matrix = dataclasses.replace(params.wq_b, **{("w_codes" if role == 2 else "scale_b"): values})
        params = dataclasses.replace(params, wq_b=matrix)
    elif role == 4:
        params = dataclasses.replace(params, weights_proj_bf16=values)
    elif role in (5, 6):
        history = dataclasses.replace(history, **{("packed" if role == 5 else "scales"): values})
    else:
        raise AssertionError("unknown payload role")
    return x, qr, position, history, params


class PayloadReadBeforeMetadata(AssertionError):
    pass


class PrematureEvaluation(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raise PayloadReadBeforeMetadata("read before complete metadata validation")

    def __iter__(self):
        raise PayloadReadBeforeMetadata("read before complete metadata validation")


class OnePassPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        self.reads += 1
        return value if self.reads <= len(self.values) else True


class ShrinkingPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def __iter__(self):
        return iter(self.values[:-1])


class ContractTests(unittest.TestCase):
    def guarded(self, args, error, **options):
        with contextlib.ExitStack() as stack:
            for name in ("fp8_linear", "bf16_grouped_linear", "_factors", "_rotate", "fp4_act_quant"):
                stack.enter_context(patch.object(impl, name, side_effect=PrematureEvaluation(name)))
            for observe in (False, True):
                with self.assertRaises(error):
                    run(*args, observe=observe, **options)

    def test_all_payload_types_widths_and_finite_domains_precede_evaluation(self):
        args = zero_case()
        for role, source in enumerate(payloads(args)):
            width = 16 if role in (0, 1, 4) else 8
            invalid = [(True, TypeError), (None, TypeError), (1.5, TypeError),
                       (-1, ValueError), (1 << width, ValueError)]
            if width == 16:
                invalid += [(0x7F80, ValueError), (0xFF80, ValueError), (0x7FC1, ValueError)]
            elif role == 2:
                invalid += [(0x7F, ValueError), (0xFF, ValueError)]
            elif role in (3, 6):
                invalid += [(0xFF, ValueError)]
            for bad, error in invalid:
                with self.subTest(role=role, value=bad):
                    self.guarded(replaced(args, role, tuple(source[:-1]) + (bad,)), error)
            for bad, error in ((object(), TypeError), ((v for v in source), TypeError),
                               (tuple(source[:-1]), ValueError)):
                with self.subTest(role=role, container=type(bad).__name__):
                    self.guarded(replaced(args, role, bad), error)
        view = memoryview(bytearray(2 * DIM)).cast("H", shape=(DIM, 1))
        self.guarded(replaced(args, 0, view), TypeError)

    def test_position_descriptors_and_private_metadata_are_checked(self):
        args = zero_case()
        for position, error in ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                                (1_048_576, ValueError)):
            self.guarded(args[:2] + (position,) + args[3:], error)
        self.guarded(args[:3] + (object(), args[4]), TypeError)
        self.guarded(args[:4] + (object(),), TypeError)
        self.guarded(args[:4] + (dataclasses.replace(args[4], wq_b=object()),), TypeError)
        for key, value, error in (("dim", True, TypeError), ("dim", 31, ValueError),
                                  ("q_rank", 0, ValueError), ("heads", False, TypeError),
                                  ("heads", 0, ValueError), ("index_head_dim", 32, ValueError),
                                  ("index_head_dim", 65, ValueError),
                                  ("max_precision", True, TypeError),
                                  ("max_precision", 0, ValueError),
                                  ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                self.guarded(args, error, **{key: value})
        for observe in (None, 1, "yes"):
            with self.assertRaises(TypeError):
                run(*args, observe=observe)
        wrong = dataclasses.replace(args[4].wq_b, n=HEADS * INDEX_DIM + 32)
        self.guarded(args[:4] + (dataclasses.replace(args[4], wq_b=wrong),), ValueError)

    def test_complete_metadata_union_before_any_payload_read(self):
        args = zero_case()
        for early in range(6):
            variant = replaced(args, early, ExplodingPayload(len(payloads(args)[early])))
            variant = replaced(variant, 6, args[3].scales[:-1])
            self.guarded(variant, ValueError)
        variant = replaced(args, 0, ExplodingPayload(DIM))
        self.guarded(variant[:2] + (-1,) + variant[3:], ValueError)
        self.guarded(replaced(variant, 4, object()), TypeError)

    def test_each_payload_is_snapshotted_once(self):
        args = zero_case()
        for observe in (False, True):
            sources = [OnePassPayload(values) for values in payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = replaced(variant, role, source)
            actual = run(*variant, observe=observe)
            self.assertEqual(actual, run(*args, observe=observe))
            self.assertEqual([source.reads for source in sources], [len(source) for source in sources])

    def test_changing_snapshot_length_is_rejected_before_evaluation(self):
        args = zero_case()
        for role, source in enumerate(payloads(args)):
            with self.subTest(role=role):
                self.guarded(replaced(args, role, ShrinkingPayload(source)), ValueError)

    def test_all_snapshots_survive_source_mutation_after_preflight(self):
        args = zero_case()
        real = impl.fp8_linear
        for observe in (False, True):
            sources = [list(values) for values in payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = replaced(variant, role, source)
            calls = []

            def mutate_then_evaluate(*values, **kwargs):
                calls.append(1)
                for source in sources:
                    source[:] = [0xFF] * len(source)
                return real(*values, **kwargs)

            with patch.object(impl, "fp8_linear", side_effect=mutate_then_evaluate):
                actual = run(*variant, observe=observe)
            self.assertEqual(actual, run(*args, observe=observe))
            self.assertEqual(calls, [1])

    def test_descriptors_are_passive_and_calls_resnapshot(self):
        args = zero_case()
        codes = list(args[4].wq_b.w_codes)
        variant = replaced(args, 2, codes)
        self.assertEqual(run(*variant), (0, 1))
        codes[-1] = 0x7F
        self.guarded(variant, ValueError)

    def test_materials_unchanged_on_success_rejection_and_runtime_failure(self):
        args = zero_case()
        for observe in (False, True):
            for kind in ("success", "rejection", "runtime"):
                sources = [list(values) for values in payloads(args)]
                if kind == "rejection":
                    sources[-1][-1] = 0xFF
                elif kind == "runtime":
                    sources[0][0] = sources[4][0] = 0x7F7F
                variant = args
                for role, source in enumerate(sources):
                    variant = replaced(variant, role, source)
                before = tuple(tuple(source) for source in sources)
                with self.subTest(kind=kind, observe=observe):
                    if kind == "success":
                        run(*variant, observe=observe)
                    else:
                        with self.assertRaises(ValueError):
                            run(*variant, observe=observe)
                    self.assertEqual(tuple(tuple(source) for source in sources), before)

    def test_history_decode_inf_is_external_rejection_before_q_projection(self):
        args = zero_case()
        variant = replaced(replaced(args, 5, (0x77,) * len(args[3].packed)),
                           6, (0xFE,) * len(args[3].scales))
        self.guarded(variant, ValueError)
        for scale in (0x00, 0xFE):
            valid = replaced(args, 6, (scale,) * len(args[3].scales))
            self.assertEqual(run(*valid), (0, 1))


class RoutingTests(unittest.TestCase):
    def test_public_entries_fix_full_model_shape(self):
        args = (object(),) * 5
        sentinel = object()
        for entry, observe in ((impl.full_indexer, False), (impl.trace_full_indexer, True)):
            with patch.object(impl, "_full_indexer", return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(*args, dim=5120, q_rank=1280, heads=32,
                                             index_head_dim=128, observe=observe)

    def test_empty_history_validates_all_external_content_without_evaluation(self):
        args = zero_case(0)
        with contextlib.ExitStack() as stack:
            for name in ("fp8_linear", "bf16_grouped_linear", "_factors", "_rotate", "fp4_act_quant"):
                stack.enter_context(patch.object(impl, name, side_effect=PrematureEvaluation(name)))
            self.assertEqual(run(*args), ())
            traced = run(*args, observe=True)
            for field in dataclasses.fields(traced):
                self.assertEqual(getattr(traced, field.name), ())
            bad = replaced(args, 4, (0,) * (HEADS * DIM - 1) + (0x7F80,))
            with self.assertRaises(ValueError):
                run(*bad)
            bad = replaced(args, 3, (0xFF,) * len(args[4].wq_b.scale_b))
            with self.assertRaises(ValueError):
                run(*bad)

    def test_ordinary_trace_share_component_calls_and_one_factor_generation(self):
        args = zero_case()
        for observe in (False, True):
            calls = []
            with contextlib.ExitStack() as stack:
                for name in ("fp8_linear", "bf16_grouped_linear", "_factors", "_rotate", "fp4_act_quant"):
                    real = getattr(impl, name)

                    def record(*values, _name=name, _real=real, **kwargs):
                        calls.append((_name, values, kwargs))
                        return _real(*values, **kwargs)

                    stack.enter_context(patch.object(impl, name, side_effect=record))
                result = run(*args, observe=observe)
            names = [name for name, _, _ in calls]
            self.assertEqual(names.count("fp8_linear"), 1)
            self.assertEqual(names.count("bf16_grouped_linear"), 1)
            self.assertEqual(names.count("_factors"), 1)
            self.assertEqual(names.count("fp4_act_quant"), HEADS)
            factors = next(values for name, values, _ in calls if name == "_factors")
            self.assertEqual(factors, (3, "yarn", 12288))
            self.assertEqual(result.output if observe else result, (0, 1))

    def test_trace_and_descriptors_are_frozen(self):
        args = zero_case()
        trace = run(*args, observe=True)
        for value in (args[3], args[4], trace):
            for field in dataclasses.fields(value):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(value, field.name, None)
        for field in dataclasses.fields(trace):
            self.assertIsInstance(getattr(trace, field.name), tuple)

    def test_delayed_visibility_fault_completes_and_loses_newest_group(self):
        args = zero_case(3)
        baseline = run(*args, observe=True)
        self.assertEqual(baseline.output, (0, 1))
        self.assertEqual(baseline.score_bf16, (0, 0))
        real = impl._prepare

        def delay_newest(*values, **kwargs):
            prepared = real(*values, **kwargs)
            position, rows, x, qr, weights, matrix, history = prepared
            return position, rows - 1, x, qr, weights, matrix, history[:-1]

        with patch.object(impl, "_prepare", side_effect=delay_newest):
            ordinary = run(*args)
            trace = run(*args, observe=True)
        self.assertEqual(ordinary, (0,))
        self.assertEqual(trace.output, ordinary)
        self.assertEqual(trace.score_bf16, (0,))
        self.assertEqual(trace.q_projected_bf16, baseline.q_projected_bf16)
        self.assertNotEqual(trace.output, baseline.output)

    def test_selection_compares_signed_scores_and_treats_both_zeros_as_ties(self):
        scores = (0xBF80, 0, 0x8000, 0x3F80) + (0,) * 511
        selected = impl._select(scores)
        self.assertEqual(selected, tuple(range(1, 513)))
        self.assertNotIn(0, selected)
        self.assertNotIn(513, selected)
        self.assertNotIn(514, selected)

    def test_certification_exhaustion_does_not_publish_trace(self):
        args = zero_case(7)
        for observe in (False, True):
            with patch.object(impl, "FullIndexerTrace", side_effect=PrematureEvaluation("trace")):
                with self.assertRaises(ArithmeticError):
                    run(*args, observe=observe, max_precision=1)


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    def test_no_accelerator_initialization(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_representative_controls_sticky_flags_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        lib = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(lib, name).argtypes = (ctypes.POINTER(self.Fenv),)
            getattr(lib, name).restype = ctypes.c_int
        args = zero_case(7)
        codes = [0] * len(args[4].wq_b.w_codes)
        for row in range(HEADS * INDEX_DIM):
            codes[row * RANK + row % RANK] = 0x38 if row < INDEX_DIM else 0xB8
        weights = (0x3F80,) * DIM + (0xBF00,) * DIM
        args = replaced(replaced(args, 2, tuple(codes)), 4, weights)
        args = replaced(args, 5, (0x22,) * len(args[3].packed))
        args = replaced(args, 6, (0,) + (127,) * (len(args[3].scales) - 1))
        baseline = run(*args, observe=True)
        self.assertTrue(any(value & 0x7FFF for value in baseline.score_bf16))
        rejected = replaced(args, 6, (0xFF,) * len(args[3].scales))
        runtime = replaced(replaced(args, 0, (0x7F7F,) + args[0][1:]),
                           4, (0x7F7F,) + args[4].weights_proj_bf16[1:])
        cases = ((args, None, 12288), (rejected, ValueError, 12288),
                 (runtime, ValueError, 12288), (args, ArithmeticError, 1))
        saved = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(saved)), 0)
        failures = []

        def decimal_state(ctx):
            return (ctx.prec, ctx.Emin, ctx.Emax, ctx.rounding, ctx.capitals,
                    ctx.clamp, dict(ctx.traps), dict(ctx.flags))

        try:
            with decimal.localcontext() as ctx:
                ctx.prec, ctx.Emin, ctx.Emax, ctx.rounding = 3, -3, 3, decimal.ROUND_FLOOR
                for signal in ctx.traps:
                    ctx.traps[signal] = True
                ctx.clear_flags()
                ctx.flags[decimal.Inexact] = True
                expected_decimal = decimal_state(ctx)
                for controls in (0, 0x2000, 0x4000, 0x6000, 0x40, 0x8000, 0x8040, 0xE040):
                    for sticky in (0, 0x3F):
                        setting = self.Fenv.from_buffer_copy(bytes(saved))
                        setting.mxcsr = 0x1F80 | controls | sticky
                        setting.control = ((setting.control & ~0xC00) |
                                           ((controls >> 3) & 0xC00) | 0x3F)
                        setting.status = (setting.status & ~0x3F) | sticky
                        for observe in (False, True):
                            for values, error, precision in cases:
                                if lib.fesetenv(ctypes.byref(setting)):
                                    failures.append("set failed")
                                    continue
                                before = self.Fenv()
                                lib.fegetenv(ctypes.byref(before))
                                outcome = None
                                try:
                                    outcome = run(*values, observe=observe, max_precision=precision)
                                    if error is not None:
                                        failures.append("missing failure")
                                except Exception as caught:
                                    if error is None or type(caught) is not error:
                                        failures.append(("wrong error", type(caught).__name__))
                                after = self.Fenv()
                                lib.fegetenv(ctypes.byref(after))
                                if (after.mxcsr & ~0x3F, after.control) != \
                                        (before.mxcsr & ~0x3F, before.control):
                                    failures.append("control changed")
                                if after.mxcsr & sticky != sticky or after.status & sticky != sticky:
                                    failures.append("existing sticky cleared")
                                if decimal_state(ctx) != expected_decimal:
                                    failures.append("Decimal changed")
                                if error is None and outcome != (baseline if observe else baseline.output):
                                    failures.append("output changed")
        finally:
            restored = lib.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [])
        final = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))


class HarnessTests(unittest.TestCase):
    def test_real_no_match_and_partial_no_match_are_nonzero(self):
        for filters in (("__p0051_no_match__",),
                        ("public_entries_fix_full_model_shape", "__p0051_no_match__")):
            stdout, stderr = io.StringIO(), io.StringIO()
            args = ["--suite", "contract"]
            for text in filters:
                args += ["--case", text]
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(args)
            self.assertEqual(code, 2)
            self.assertIn(f"{MARKER} 0", stdout.getvalue())

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def runTest(self):
                raise RuntimeError("P0051 error control")

        class SkipCase(unittest.TestCase):
            def runTest(self):
                self.skipTest("P0051 skip control")

        for case in (ErrorCase(), SkipCase()):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run_suite(unittest.TestSuite([case])), 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, RuntimeDomainTests, ContractTests,
            RoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests, RuntimeDomainTests),
    "contract": (ContractTests, RoutingTests, HarnessTests),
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
    parser = argparse.ArgumentParser(description="P0051 Full Indexer Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    loaded = unittest.TestSuite(unittest.TestLoader().loadTestsFromTestCase(case)
                                for case in SUITES[args.suite])
    tests = list(iter_tests(loaded))
    if args.case:
        missing = [text for text in args.case if not any(text in test.id() for test in tests)]
        if missing:
            print(f"{MARKER} 0", flush=True)
            print("unmatched case filters: " + repr(missing), file=sys.stderr)
            return 2
        tests = [test for test in tests if any(text in test.id() for text in args.case)]
    print(f"{MARKER} {len(tests)}", flush=True)
    if not tests:
        return 2
    return run_suite(unittest.TestSuite(tests))


if __name__ == "__main__":
    sys.exit(main())
