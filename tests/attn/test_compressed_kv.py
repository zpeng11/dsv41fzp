#!/usr/bin/env python3
"""P0050 directed reference, interface and environment acceptance for compressed rows."""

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

from ref import compressed_kv as impl  # noqa: E402
from compressed_kv_numeric import (  # noqa: E402
    CombinationTests, WiringFaultTests, fixture, run, wanted, assert_output, assert_trace,
)

MARKER = "P0050_COMPRESSED_KV_CASES"
HEAD_DIM = 96
INDEX_DIM = 64


class PayloadReadBeforeMetadata(AssertionError):
    pass


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raise PayloadReadBeforeMetadata("payload read before metadata")

    def __iter__(self):
        raise PayloadReadBeforeMetadata("payload read before metadata")


class OnePassPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        self.reads += 1
        return value if self.reads <= len(self.values) else 0x7F80


class ShrinkingPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def __iter__(self):
        return iter(self.values[:-1])


def zero_params(head_dim=HEAD_DIM, index_dim=INDEX_DIM):
    return impl.CompressedKvParams((0,) * (head_dim * index_dim), (0x3F80,) * index_dim)


def projected_params(values, norm=None):
    weights = [0] * (HEAD_DIM * INDEX_DIM)
    for index, value in enumerate(values):
        weights[index * HEAD_DIM] = value
    return impl.CompressedKvParams(
        weights, (0x3F80,) * INDEX_DIM if norm is None else norm,
    )


def latent_one():
    return (0x3F80,) + (0,) * (HEAD_DIM - 1)


class ContractTests(unittest.TestCase):
    def guarded(self, latent, position, params, error, **options):
        with contextlib.ExitStack() as stack:
            for name in ("bf16_grouped_linear", "rms_norm", "_factors", "_rotate", "fp4_act_quant"):
                stack.enter_context(patch.object(impl, name, side_effect=PrematureEvaluation(name)))
            for observe in (False, True):
                with self.assertRaises(error):
                    run(latent, position, params, observe=observe, **options)

    def test_types_lengths_encodings_and_finite_domain_precede_evaluation(self):
        latent, params = fixture()
        for role, source in (("latent", latent), ("wk", params.wk_weight_bf16),
                             ("norm", params.k_norm_weight_bf16)):
            for bad, error in ((True, TypeError), (1.5, TypeError), (None, TypeError),
                               (-1, ValueError), (0x10000, ValueError),
                               (0x7F80, ValueError), (0xFF80, ValueError), (0x7FC1, ValueError)):
                value = tuple(source[:-1]) + (bad,)
                args = (value if role == "latent" else latent, 7, impl.CompressedKvParams(
                    value if role == "wk" else params.wk_weight_bf16,
                    value if role == "norm" else params.k_norm_weight_bf16,
                ))
                with self.subTest(role=role, bad=bad):
                    self.guarded(*args, error)
            for value, error in ((tuple(source[:-1]), ValueError), (object(), TypeError),
                                 ((value for value in source), TypeError)):
                args = (value if role == "latent" else latent, 7, impl.CompressedKvParams(
                    value if role == "wk" else params.wk_weight_bf16,
                    value if role == "norm" else params.k_norm_weight_bf16,
                ))
                with self.subTest(role=role, container=type(value).__name__):
                    self.guarded(*args, error)
        for position, error in ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                                (0, ValueError), (2, ValueError), (impl._CONTEXT, ValueError)):
            self.guarded(latent, position, params, error)
        self.guarded(latent, 7, object(), TypeError)
        view = memoryview(bytearray(2 * HEAD_DIM)).cast("H", shape=(HEAD_DIM, 1))
        self.guarded(view, 7, params, TypeError)
        self.guarded(None, 7, params, TypeError)

    def test_private_shape_observe_and_budget_metadata(self):
        latent, params = fixture()
        for key, value, error in (
                ("head_dim", True, TypeError), ("head_dim", 32, ValueError),
                ("head_dim", 65, ValueError), ("index_head_dim", False, TypeError),
                ("index_head_dim", 32, ValueError), ("index_head_dim", 65, ValueError),
                ("index_head_dim", (1 << 24) + 32, ValueError),
                ("max_precision", True, TypeError), ("max_precision", 0, ValueError),
                ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                self.guarded(latent, 7, params, error, **{key: value})
        for value in (1, None, "yes"):
            with self.assertRaises(TypeError):
                run(latent, 7, params, observe=value)

    def test_complete_metadata_union_before_any_payload_read(self):
        latent, params = fixture()
        cases = (
            (ExplodingPayload(HEAD_DIM), 7,
             dataclasses.replace(params, k_norm_weight_bf16=params.k_norm_weight_bf16[:-1])),
            (ExplodingPayload(HEAD_DIM), 7,
             dataclasses.replace(params, wk_weight_bf16=object())),
            (ExplodingPayload(HEAD_DIM), 6, params),
            (latent[:-1], 7, dataclasses.replace(params,
                                               wk_weight_bf16=ExplodingPayload(HEAD_DIM * INDEX_DIM))),
        )
        for arguments in cases:
            for observe in (False, True):
                with self.assertRaises((TypeError, ValueError)):
                    run(*arguments, observe=observe)

    def test_each_payload_is_snapshotted_once(self):
        latent, params = fixture()
        baseline = wanted(latent, 7, params)
        for observe in (False, True):
            payloads = [OnePassPayload(values) for values in
                        (latent, params.wk_weight_bf16, params.k_norm_weight_bf16)]
            actual = run(payloads[0], 7, impl.CompressedKvParams(*payloads[1:]), observe=observe)
            (assert_trace if observe else assert_output)(self, actual, baseline)
            self.assertEqual([source.reads for source in payloads],
                             [len(source) for source in payloads])

    def test_changing_snapshot_length_is_rejected_before_numeric(self):
        latent, params = fixture()
        self.guarded(ShrinkingPayload(latent), 7, params, ValueError)
        self.guarded(latent, 7, dataclasses.replace(
            params, wk_weight_bf16=ShrinkingPayload(params.wk_weight_bf16)), ValueError)
        self.guarded(latent, 7, dataclasses.replace(
            params, k_norm_weight_bf16=ShrinkingPayload(params.k_norm_weight_bf16)), ValueError)

    def test_all_snapshots_survive_source_changes_after_preflight(self):
        initial, original = fixture()
        baseline = wanted(initial, 7, original)
        real = impl.bf16_grouped_linear
        for observe in (False, True):
            sources = [list(values) for values in
                       (initial, original.wk_weight_bf16, original.k_norm_weight_bf16)]
            params = impl.CompressedKvParams(*sources[1:])
            calls = []

            def mutate_then_evaluate(values, matrix):
                calls.append(1)
                for source in sources:
                    source[:] = [0] * len(source)
                return real(values, matrix)

            with patch.object(impl, "bf16_grouped_linear", side_effect=mutate_then_evaluate):
                actual = run(sources[0], 7, params, observe=observe)
            self.assertEqual(calls, [1])
            (assert_trace if observe else assert_output)(self, actual, baseline)

    def test_descriptor_is_passive_and_every_call_resnapshots(self):
        latent, original = fixture()
        wk = list(original.wk_weight_bf16)
        params = dataclasses.replace(original, wk_weight_bf16=wk)
        wk[:] = [0] * len(wk)
        baseline = wanted(latent, 7, params)
        self.assertNotEqual(baseline["index_projected_bf16"],
                            wanted(latent, 7, original)["index_projected_bf16"])
        assert_trace(self, run(latent, 7, params, observe=True), baseline)

    def test_input_materials_unchanged_on_success_rejection_and_runtime_failure(self):
        initial, original = fixture()
        for observe in (False, True):
            for kind in ("success", "rejection", "runtime"):
                sources = [list(values) for values in
                           (initial, original.wk_weight_bf16, original.k_norm_weight_bf16)]
                if kind == "rejection":
                    sources[2][-1] = True
                elif kind == "runtime":
                    sources[0][0] = 0x7F7F
                    sources[1][0] = 0x7F7F
                before = tuple(tuple(source) for source in sources)
                args = (sources[0], 7, impl.CompressedKvParams(*sources[1:]))
                with self.subTest(observe=observe, kind=kind):
                    if kind == "success":
                        run(*args, observe=observe)
                    else:
                        with self.assertRaises(TypeError if kind == "rejection" else ValueError):
                            run(*args, observe=observe)
                    self.assertEqual(tuple(tuple(source) for source in sources), before)


class RuntimeTests(unittest.TestCase):
    def rejected(self, latent, params, pattern=None, *, position=3, error=ValueError, **options):
        for observe in (False, True):
            with patch.object(impl, "CompressedKvOutput", side_effect=PartialResultPublished("output")), \
                    patch.object(impl, "CompressedKvTrace", side_effect=PartialResultPublished("trace")), \
                    patch.object(impl, "CompressedKvLocation", side_effect=PartialResultPublished("location")):
                if pattern:
                    with self.assertRaisesRegex(error, pattern):
                        run(latent, position, params, observe=observe, **options)
                else:
                    with self.assertRaises(error):
                        run(latent, position, params, observe=observe, **options)

    def test_projection_product_and_prefix_failures_do_not_publish(self):
        latent = (0x7F7F,) + (0,) * (HEAD_DIM - 1)
        self.rejected(latent, projected_params((0x7F7F,) + (0,) * (INDEX_DIM - 1)), "product")
        wk = [0] * (HEAD_DIM * INDEX_DIM)
        wk[:2] = [0x7F7F, 0x7F7F]
        params = impl.CompressedKvParams(wk, (0x3F80,) * INDEX_DIM)
        self.rejected((0x3F80, 0x3F80) + (0,) * (HEAD_DIM - 2), params, "accumulator")

    def test_projection_bf16_inf_reaches_finite_rmsnorm_boundary(self):
        latent = (0x3F81,) + (0,) * (HEAD_DIM - 1)
        params = projected_params((0x7F7E,) + (0,) * (INDEX_DIM - 1))
        captured = []
        real = impl.rms_norm

        def record(values, weight):
            captured.append(tuple(values))
            return real(values, weight)

        with patch.object(impl, "rms_norm", side_effect=record):
            self.rejected(latent, params, "nonfinite")
        self.assertEqual([values[0] for values in captured], [0x7F80, 0x7F80])

    def test_rmsnorm_arithmetic_overflow_propagates(self):
        self.rejected(latent_one(), projected_params((0x6780,) + (0,) * (INDEX_DIM - 1)))

    def test_normalized_bf16_inf_is_rejected_before_rotation(self):
        values = (0x3F80,) * 16 + (0x3E00,) + (0,) * (INDEX_DIM - 17)
        norm = (0x7F00,) + (0x3F80,) * (INDEX_DIM - 1)
        params = projected_params(values, norm)
        captured = []
        real = impl.rms_norm

        def record(values, weights):
            result = real(values, weights)
            captured.append(result)
            return result

        with patch.object(impl, "rms_norm", side_effect=record), \
                patch.object(impl, "_rotate", side_effect=PrematureEvaluation("rotation")):
            self.rejected(latent_one(), params, "normalized index K")
        self.assertEqual([values[0] for values in captured], [0x7F80, 0x7F80])

    def test_index_rotation_fp32_overflow_and_bf16_inf_are_distinct_failures(self):
        values = (0x3F80,) * INDEX_DIM
        for pair, expected_stage in (((0x7F7F, 0x7F7F), "addition result"),
                                     ((0x7F7E, 0x7F25), "rotated index K")):
            norm = list((0x3F80,) * INDEX_DIM)
            norm[:2] = pair
            with self.subTest(pair=pair):
                self.rejected(latent_one(), projected_params(values, norm), expected_stage)

    def test_main_rotation_fp32_overflow_and_bf16_inf_do_not_publish_index_row(self):
        for pair in ((0x7F7F, 0x7F7F), (0x7F7E, 0x7F25)):
            latent = [0] * HEAD_DIM
            latent[-64:-62] = pair
            completed_index = []
            real = impl.fp4_act_quant

            def quantize(values, profile):
                result = real(values, profile)
                completed_index.append(profile)
                return result

            with patch.object(impl, "fp4_act_quant", side_effect=quantize):
                self.rejected(latent, zero_params())
            self.assertEqual(completed_index, ["index_qk", "index_qk"])

    def test_main_scale_domain_is_checked_after_successful_index_quantization(self):
        latent = (0x4529,) + (0,) * (HEAD_DIM - 1)
        calls = []
        real = impl.fp4_act_quant

        def quantize(values, profile):
            result = real(values, profile)
            calls.append(profile)
            return result

        with patch.object(impl, "fp4_act_quant", side_effect=quantize):
            self.rejected(latent, zero_params(), "conservative scale domain")
        self.assertEqual(calls, ["index_qk", "index_qk"])

    def test_latent_has_no_pre_rotation_conservative_magnitude_limit(self):
        latent = [0] * HEAD_DIM
        latent[-64] = 0x4529
        params = zero_params()
        assert_trace(self, run(latent, 3, params, observe=True), wanted(latent, 3, params))

    def test_actual_rope_certification_exhaustion_propagates(self):
        latent, params = fixture()
        self.rejected(latent, params, position=7, error=ArithmeticError, max_precision=1)

    def test_successful_index_encoding_can_reconstruct_inf(self):
        from ref.dequant import Tensor, dequantize_index_k

        head_dim, index_dim = 96, 96
        wk = [0] * (head_dim * index_dim)
        for row in range(index_dim):
            wk[row * head_dim] = 0x3F80
        norm = (0x7F7F,) + (0x3F80,) * (index_dim - 1)
        params = impl.CompressedKvParams(wk, norm)
        traced = run(latent_one(), 1, params, index_head_dim=index_dim, observe=True)
        decoded = dequantize_index_k(Tensor(traced.output.index_packed, (index_dim // 2,)),
                                    Tensor(traced.output.index_scales, (index_dim // 32,)), output="bf16")
        self.assertEqual(decoded.data[0], 0x7F80)
        assert_trace(self, traced, wanted(latent_one(), 1, params, index_head_dim=index_dim))


class RoutingTests(unittest.TestCase):
    def test_public_entries_fix_model_shape_and_hide_profiles(self):
        self.assertEqual((impl._HEAD_DIM, impl._INDEX_HEAD_DIM, impl._ROPE_DIM,
                          impl._CONTEXT, impl._RATIO), (512, 128, 64, 1_048_576, 2))
        sentinel = object()
        args = (object(), object(), object())
        for entry, observe in ((impl.compressed_kv, False), (impl.trace_compressed_kv, True)):
            with patch.object(impl, "_compressed_kv", return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(*args, head_dim=512, index_head_dim=128, observe=observe)

    def test_same_core_calls_actual_components_once_and_reuses_factors(self):
        latent, params = fixture()
        for observe in (False, True):
            recorded = []
            with contextlib.ExitStack() as stack:
                for name in ("bf16_grouped_linear", "rms_norm", "_factors", "_rotate", "fp4_act_quant"):
                    real = getattr(impl, name)

                    def record(*args, _name=name, _real=real, **kwargs):
                        recorded.append((_name, args, kwargs))
                        return _real(*args, **kwargs)

                    stack.enter_context(patch.object(impl, name, side_effect=record))
                result = run(latent, 7, params, observe=observe)
            self.assertEqual([item[0] for item in recorded],
                             ["bf16_grouped_linear", "rms_norm", "_factors", "_rotate",
                              "fp4_act_quant", "_rotate", "fp4_act_quant"])
            self.assertEqual(recorded[2][1], (6, "yarn", 12288))
            self.assertIs(recorded[3][1][1], recorded[5][1][1])
            self.assertIs(recorded[3][1][2], recorded[5][1][2])
            self.assertEqual(recorded[5][1][0], tuple(latent))
            baseline = wanted(latent, 7, params)
            (assert_trace if observe else assert_output)(self, result, baseline)

    def test_output_location_and_trace_are_frozen(self):
        latent, params = fixture()
        traced = run(latent, 7, params, observe=True)
        for obj in (traced, traced.output, traced.output.location, params):
            for field in dataclasses.fields(obj):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(obj, field.name, None)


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

    def test_rounding_denormals_existing_sticky_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        lib = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(lib, name).argtypes = (ctypes.POINTER(self.Fenv),)
            getattr(lib, name).restype = ctypes.c_int
        latent, params = fixture()
        baseline = run(latent, 7, params, observe=True)
        bad = dataclasses.replace(params, k_norm_weight_bf16=(0x7F80,) * INDEX_DIM)
        runtime_latent = (0x4529,) + (0,) * (HEAD_DIM - 1)
        runtime_params = zero_params()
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
                dec = decimal_state(ctx)
                for rounding in (0, 0x2000, 0x4000, 0x6000):
                    for denormals in (0, 0x40, 0x8000, 0x8040):
                        for sticky in (0, 0x3F):
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | rounding | denormals | sticky
                            setting.control = ((setting.control & ~0xC00) |
                                               ((rounding >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            cases = ((latent, params, None, 12288), (latent, bad, ValueError, 12288),
                                     (runtime_latent, runtime_params, ValueError, 12288),
                                     (latent, params, ArithmeticError, 1))
                            for observe in (False, True):
                                for values, config, error, precision in cases:
                                    if lib.fesetenv(ctypes.byref(setting)):
                                        failures.append("set failed")
                                        continue
                                    before = self.Fenv()
                                    lib.fegetenv(ctypes.byref(before))
                                    outcome = None
                                    try:
                                        outcome = run(values, 7, config, observe=observe,
                                                      max_precision=precision)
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
                                    if decimal_state(ctx) != dec:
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
        for cases in (("__p0050_no_match__",),
                      ("public_entries_fix_model_shape", "__p0050_no_match__")):
            output, errors = io.StringIO(), io.StringIO()
            args = ["--suite", "contract"]
            for case in cases:
                args += ["--case", case]
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = main(args)
            self.assertEqual(code, 2)
            self.assertIn(f"{MARKER} 0", output.getvalue())

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def runTest(self):
                raise RuntimeError("P0050 error control")

        class SkipCase(unittest.TestCase):
            def runTest(self):
                self.skipTest("P0050 skip control")

        for case in (ErrorCase(), SkipCase()):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run_suite(unittest.TestSuite([case])), 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, ContractTests, RuntimeTests,
            RoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests),
    "contract": (ContractTests, RuntimeTests, RoutingTests, HarnessTests),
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
    parser = argparse.ArgumentParser(description="P0050 compressed-row Python-reference acceptance")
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
