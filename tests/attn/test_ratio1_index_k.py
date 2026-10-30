#!/usr/bin/env python3
"""P0055 ratio-1 index-row reference contract, composition and acceptance entry."""

import contextlib
import ctypes
import dataclasses
import decimal
import io
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_expected as expected  # noqa: E402
import candidate_indexer_fixture as fixture  # noqa: E402
from ref import bf16_grouped_linear as grouped_module  # noqa: E402
from ref import ratio1_index_k as impl  # noqa: E402

MARKER = "P0055_RATIO1_INDEX_K_CASES"
DIM, HEAD_DIM, INDEX_DIM = fixture.DIM, fixture.HEAD_DIM, fixture.INDEX_HEAD_DIM


def run(x, position, params, *, observe=False, dim=DIM, head_dim=HEAD_DIM,
        index_head_dim=INDEX_DIM, max_precision=12288):
    return impl._ratio1_index_k(
        x, position, params, dim=dim, head_dim=head_dim,
        index_head_dim=index_head_dim, observe=observe,
        max_precision=max_precision)


def wanted(x, position, params, *, dim=DIM, head_dim=HEAD_DIM,
           index_head_dim=INDEX_DIM, fault=None):
    return expected.expected_ratio1_index_k(
        x, position, params, dim=dim, head_dim=head_dim,
        index_head_dim=index_head_dim, fault=fault)


def assert_row(test, actual, wanted_row):
    test.assertIsInstance(actual, impl.Ratio1IndexKRow)
    test.assertEqual(fixture.frozen_fields(actual), expected.ROW_FIELDS)
    test.assertIs(type(actual.position), int)
    test.assertEqual(actual.position, wanted_row["position"])
    test.assertIs(type(actual.packed), tuple)
    test.assertIs(type(actual.scales), tuple)
    test.assertEqual(actual.packed, wanted_row["packed"])
    test.assertEqual(actual.scales, wanted_row["scales"])
    with test.assertRaises(dataclasses.FrozenInstanceError):
        actual.position = 0
    with test.assertRaises(dataclasses.FrozenInstanceError):
        actual.packed = ()


def assert_trace(test, actual, wanted_trace):
    test.assertIsInstance(actual, impl.Ratio1IndexKTrace)
    test.assertEqual(fixture.frozen_fields(actual), expected.RATIO1_TRACE_FIELDS)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        actual.output = None
    assert_row(test, actual.output, wanted_trace["output"])
    for name in expected.RATIO1_TRACE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_trace[name], name)


def assert_both(test, x, position, params, **options):
    result = wanted(x, position, params, **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(x, position, params, **run_options)
    assert_row(test, ordinary, result["output"])
    trace = run(x, position, params, observe=True, **run_options)
    assert_trace(test, trace, result)
    test.assertEqual(trace.output, ordinary)
    return result


def _differs(left, right):
    return any(left[name] != right[name] for name in expected.RATIO1_TRACE_FIELDS)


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


def _payloads(args):
    x, _, params = args
    return (x, params.wkv_weight_bf16, params.norm_weight_bf16,
            params.wk_weight_bf16, params.k_norm_weight_bf16)


def _replaced(args, role, values):
    x, position, params = args
    fields = ("wkv_weight_bf16", "norm_weight_bf16", "wk_weight_bf16",
              "k_norm_weight_bf16")
    if role == 0:
        x = values
    else:
        params = dataclasses.replace(params, **{fields[role - 1]: values})
    return x, position, params


def _guarded(test, args, error, **options):
    with contextlib.ExitStack() as stack:
        for name in ("bf16_grouped_linear", "rms_norm", "_factors", "_rotate",
                     "fp4_act_quant"):
            stack.enter_context(
                patch.object(impl, name, side_effect=PrematureEvaluation(name)))
        for observe in (False, True):
            with test.assertRaises(error):
                run(*args, observe=observe, **options)


def _landing(bits):
    return (bits >> 16) & 0xFFFF


def _fault_patches(name, position):
    """Return real module seams whose replacements complete the wrong arithmetic."""
    if name in ("position-zero", "query-position", "slot-position"):
        shift = {"position-zero": lambda value: 0,
                 "query-position": lambda value: max(value - 1, 0),
                 "slot-position": lambda value: value // 2}[name]
        real = impl._factors

        def replacement(value, profile, max_precision):
            return real(shift(value), profile, max_precision)
        return (("_factors", replacement),)
    if name == "skip-latent-norm":
        real = impl.rms_norm
        calls = {"value": 0}

        def replacement(values, weight):
            calls["value"] += 1
            if calls["value"] == 1:
                return tuple(values)
            return real(values, weight)
        return (("rms_norm", replacement),)
    if name == "rotate-before-wk":
        real = impl.bf16_grouped_linear
        calls = {"value": 0}

        def replacement(values, matrix):
            calls["value"] += 1
            if calls["value"] == 2:
                _, _, cosines, sines = impl._factors(
                    position, "yarn", 12288)
                values, _ = impl._rotate(
                    values, cosines, sines, heads=1, head_dim=HEAD_DIM,
                    rope_dim=expected.ROPE_DIM, inverse=False)
            return real(values, matrix)
        return (("bf16_grouped_linear", replacement),)
    if name == "truncate-projection":
        def replacement(values, matrix):
            traced = grouped_module.trace_bf16_grouped_linear(values, matrix)
            return tuple(_landing(bits) for bits in traced.accumulator_bits)
        return (("bf16_grouped_linear", replacement),)
    if name == "index-main-profile":
        real = impl.fp4_act_quant

        def replacement(row, profile):
            return real(row, "main_kv")
        return (("fp4_act_quant", replacement),)
    if name == "reverse-nibbles":
        real = impl.fp4_act_quant

        def replacement(row, profile):
            packed, scales = real(row, profile)
            return (tuple((byte >> 4) | ((byte & 0xF) << 4) for byte in packed),
                    scales)
        return (("fp4_act_quant", replacement),)
    raise ValueError(f"unknown completed ratio-1 fault {name!r}")


def _nonfinite_at(stage):
    """Inject one non-finite BF16 landing so the next finite barrier rejects it."""
    nonfinite = 0x7F80
    if stage in ("projected", "index_projected"):
        real = impl.bf16_grouped_linear
        calls = {"value": 0}
        target = 1 if stage == "projected" else 2

        def replacement(values, matrix):
            calls["value"] += 1
            if calls["value"] > target:
                raise PrematureEvaluation("later projection reached")
            output = list(real(values, matrix))
            if calls["value"] == target:
                output[0] = nonfinite
            return tuple(output)
        return (("bf16_grouped_linear", replacement),)
    if stage in ("latent", "index_normalized"):
        real = impl.rms_norm
        calls = {"value": 0}
        target = 1 if stage == "latent" else 2

        def replacement(values, weight):
            calls["value"] += 1
            if calls["value"] > target:
                raise PrematureEvaluation("later normalization reached")
            output = list(real(values, weight))
            if calls["value"] == target:
                output[0] = nonfinite
            return tuple(output)
        return (("rms_norm", replacement),)
    if stage == "index_rotated":
        real = impl._rotate

        def replacement(values, cosines, sines, **options):
            output, rotated = real(values, cosines, sines, **options)
            output = list(output)
            output[0] = nonfinite
            return tuple(output), rotated
        return (("_rotate", replacement),)
    raise ValueError(f"unknown non-finite stage {stage!r}")


class CombinationTests(unittest.TestCase):
    def test_private_shape_seams_and_trace(self):
        args = fixture.ratio1_fixture(position=7)
        result = assert_both(self, *args)
        row = result["output"]
        self.assertIs(type(row["position"]), int)
        self.assertEqual(row["position"], 7)
        self.assertEqual(len(row["packed"]), INDEX_DIM // 2)
        self.assertEqual(len(row["scales"]), INDEX_DIM // 32)
        self.assertEqual(len(result["projected_bf16"]), HEAD_DIM)
        self.assertEqual(len(result["latent_bf16"]), HEAD_DIM)
        self.assertEqual(len(result["index_projected_bf16"]), INDEX_DIM)
        self.assertEqual(len(result["index_normalized_bf16"]), INDEX_DIM)
        self.assertEqual(len(result["index_rotated_bf16"]), INDEX_DIM)
        self.assertTrue(result["projected_bf16"])
        self.assertTrue(result["index_rotated_bf16"])

    def test_positions_zero_seven_eight_are_ratio1(self):
        for position in (0, 7, 8):
            with self.subTest(position=position):
                args = fixture.ratio1_fixture(position=position)
                result = assert_both(self, *args)
                self.assertEqual(result["output"]["position"], position)
                self.assertEqual(len(result["output"]["packed"]),
                                 INDEX_DIM // 2)
                self.assertEqual(len(result["output"]["scales"]),
                                 INDEX_DIM // 32)
                self.assertEqual(len(result["index_rotated_bf16"]),
                                 INDEX_DIM)

    def test_tail_rotation_and_prefix(self):
        index_head_dim = 96
        args = fixture.ratio1_fixture(index_head_dim=index_head_dim, position=7)
        result = assert_both(self, *args, index_head_dim=index_head_dim)
        prefix = index_head_dim - expected.ROPE_DIM
        self.assertEqual(
            result["index_rotated_bf16"][:prefix],
            result["index_normalized_bf16"][:prefix])
        self.assertNotEqual(
            result["index_rotated_bf16"][prefix:prefix + expected.ROPE_DIM],
            result["index_normalized_bf16"][prefix:prefix + expected.ROPE_DIM])
        self.assertEqual(len(result["output"]["scales"]),
                         index_head_dim // 32)

    def test_zero_projection_is_deterministic(self):
        x, position, params = fixture.ratio1_zero_fixture()
        first = assert_both(self, x, position, params)
        second = wanted(x, position, params)
        self.assertEqual(first, second)
        self.assertTrue(all(bits & 0x7FFF == 0
                            for bits in first["index_rotated_bf16"]))
        self.assertTrue(all(byte & 0x77 == 0
                            for byte in first["output"]["packed"]))
        self.assertTrue(any(byte & 0x88
                            for byte in first["output"]["packed"]))

    def test_legal_reconstruction_inf_encoding_is_published(self):
        x, position, params = fixture.ratio1_fixture(position=7)
        injected = (0x7F7F,) * INDEX_DIM
        packed, scales = expected.kv_expected.expected_fp4_quant(
            injected, "index_qk")
        self.assertEqual(scales, (0xFD,) * (INDEX_DIM // 32))
        with patch.object(impl, "_rotate", return_value=(injected, ())):
            ordinary = run(x, position, params)
            trace = run(x, position, params, observe=True)
        self.assertEqual((ordinary.packed, ordinary.scales), (packed, scales))
        self.assertEqual(trace.index_rotated_bf16, injected)
        self.assertEqual(trace.output, ordinary)
        from ref.dequant import Tensor, dequantize_index_k
        rebuilt = dequantize_index_k(
            Tensor(packed, (len(packed),)), Tensor(scales, (len(scales),)),
            output="bf16").data
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in rebuilt))

    def test_results_repeat_and_materials_stay_unchanged(self):
        x, position, params = fixture.ratio1_fixture(position=7)
        snapshot = (x, params.wkv_weight_bf16, params.norm_weight_bf16,
                    params.wk_weight_bf16, params.k_norm_weight_bf16)
        first = assert_both(self, x, position, params)
        second = assert_both(self, x, position, params)
        self.assertEqual(first, second)
        self.assertEqual(snapshot,
                         (x, params.wkv_weight_bf16, params.norm_weight_bf16,
                          params.wk_weight_bf16, params.k_norm_weight_bf16))


class WiringFaultTests(unittest.TestCase):
    def _check(self, name, position=7):
        x, _, params = fixture.ratio1_fixture(position=position)
        baseline = wanted(x, position, params)
        faulty = wanted(x, position, params, fault=name)
        self.assertTrue(_differs(faulty, baseline), name)
        if name == "truncate-projection":
            # Prove the compressor projection itself changed, not only wk.
            self.assertNotEqual(faulty["projected_bf16"],
                                baseline["projected_bf16"])
        for observe in (False, True):
            with contextlib.ExitStack() as stack:
                for attribute, replacement in _fault_patches(name, position):
                    stack.enter_context(
                        patch.object(impl, attribute, replacement))
                actual = run(x, position, params, observe=observe)
            if observe:
                assert_trace(self, actual, faulty)
            else:
                assert_row(self, actual, faulty["output"])
        assert_row(self, run(x, position, params), baseline["output"])

    def test_completed_wiring_faults(self):
        for name in ("position-zero", "query-position", "slot-position",
                     "skip-latent-norm", "rotate-before-wk",
                     "truncate-projection", "index-main-profile",
                     "reverse-nibbles"):
            with self.subTest(fault=name):
                self._check(name)


class RuntimeDomainTests(unittest.TestCase):
    def test_nonfinite_stage_injections_are_barriered(self):
        x, position, params = fixture.ratio1_fixture(position=7)
        for stage in ("projected", "latent", "index_projected",
                      "index_normalized", "index_rotated"):
            for observe in (False, True):
                with self.subTest(stage=stage, observe=observe):
                    with contextlib.ExitStack() as stack:
                        for attribute, replacement in _nonfinite_at(stage):
                            stack.enter_context(
                                patch.object(impl, attribute, replacement))
                        if stage != "index_rotated":
                            stack.enter_context(patch.object(
                                impl, "_factors",
                                side_effect=PrematureEvaluation("rope factors")))
                        stack.enter_context(patch.object(
                            impl, "fp4_act_quant",
                            side_effect=PrematureEvaluation("quantizer")))
                        with self.assertRaises(ValueError):
                            run(x, position, params, observe=observe)


class ContractTests(unittest.TestCase):
    def test_all_payload_types_widths_and_finite_domains_precede_evaluation(self):
        args = fixture.ratio1_fixture(position=3)
        for role, source in enumerate(_payloads(args)):
            for bad, error in ((True, TypeError), (None, TypeError),
                               (1.5, TypeError), (-1, ValueError),
                               (1 << 16, ValueError), (0x7F80, ValueError),
                               (0xFF80, ValueError), (0x7FC1, ValueError)):
                with self.subTest(role=role, value=bad):
                    _guarded(self, _replaced(
                        args, role, tuple(source[:-1]) + (bad,)), error)
            for bad, error in ((object(), TypeError),
                               ((value for value in source), TypeError),
                               (tuple(source[:-1]), ValueError)):
                with self.subTest(role=role, container=type(bad).__name__):
                    _guarded(self, _replaced(args, role, bad), error)
        view = memoryview(bytearray(2 * DIM)).cast("H", shape=(DIM, 1))
        _guarded(self, _replaced(args, 0, view), TypeError)

    def test_position_descriptors_and_private_metadata_are_checked(self):
        args = fixture.ratio1_fixture(position=3)
        for position, error in ((True, TypeError), (1.0, TypeError),
                                (-1, ValueError), (1_048_576, ValueError)):
            _guarded(self, args[:1] + (position,) + args[2:], error)
        _guarded(self, args[:2] + (object(),), TypeError)
        for key, value, error in (("dim", True, TypeError), ("dim", 0, ValueError),
                                  ("head_dim", 0, ValueError),
                                  ("head_dim", 1 << 25, ValueError),
                                  ("index_head_dim", 32, ValueError),
                                  ("index_head_dim", 65, ValueError),
                                  ("max_precision", True, TypeError),
                                  ("max_precision", 0, ValueError),
                                  ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                _guarded(self, args, error, **{key: value})
        for observe in (None, 1, "yes"):
            with self.assertRaises(TypeError):
                run(*args, observe=observe)

    def test_complete_metadata_union_before_any_payload_read(self):
        args = fixture.ratio1_fixture(position=3)
        payloads = _payloads(args)
        for role in range(len(payloads)):
            # The exploding payload has a wrong length, so the metadata union
            # must reject it before any element is read.
            variant = _replaced(args, role,
                                ExplodingPayload(len(payloads[role]) + 1))
            _guarded(self, variant, ValueError)
        # An earlier payload has its correct length but must stay unread when a
        # later role fails the complete metadata union.
        for early in range(len(payloads) - 1):
            variant = _replaced(args, early,
                                ExplodingPayload(len(payloads[early])))
            variant = _replaced(variant, len(payloads) - 1,
                                payloads[-1][:-1])
            _guarded(self, variant, ValueError)
        variant = _replaced(args, 0, ExplodingPayload(DIM))
        _guarded(self, variant[:1] + (-1,) + variant[2:], ValueError)
        _guarded(self, variant[:2] + (object(),), TypeError)

    def test_each_payload_is_snapshotted_once(self):
        args = fixture.ratio1_fixture(position=3)
        for observe in (False, True):
            sources = [OnePassPayload(values) for values in _payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = _replaced(variant, role, source)
            actual = run(*variant, observe=observe)
            self.assertEqual(actual, run(*args, observe=observe))
            self.assertEqual([source.reads for source in sources],
                             [len(source) for source in sources])

    def test_changing_snapshot_length_and_mutation_are_contained(self):
        args = fixture.ratio1_fixture(position=3)
        for role, source in enumerate(_payloads(args)):
            _guarded(self, _replaced(args, role, ShrinkingPayload(source)),
                     ValueError)
        real = impl.bf16_grouped_linear
        for observe in (False, True):
            sources = [list(values) for values in _payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = _replaced(variant, role, source)
            calls = []

            def mutate_then_evaluate(*values, **kwargs):
                calls.append(1)
                for source in sources:
                    source[:] = [0x7F80] * len(source)
                return real(*values, **kwargs)

            with patch.object(impl, "bf16_grouped_linear",
                              side_effect=mutate_then_evaluate):
                actual = run(*variant, observe=observe)
            self.assertEqual(actual, run(*args, observe=observe))
            self.assertEqual(calls, [1, 1])

    def test_descriptors_are_passive_and_calls_resnapshot(self):
        args = fixture.ratio1_fixture(position=3)
        codes = list(args[2].wk_weight_bf16)
        variant = _replaced(args, 3, codes)
        run(*variant)
        codes[-1] = 0x7F80
        _guarded(self, variant, ValueError)

    def test_materials_unchanged_on_success_rejection_and_runtime_failure(self):
        args = fixture.ratio1_fixture(position=3)
        for observe in (False, True):
            for kind in ("success", "rejection", "runtime"):
                sources = [list(values) for values in _payloads(args)]
                if kind == "rejection":
                    sources[4][-1] = 0x7F80
                variant = args
                for role, source in enumerate(sources):
                    variant = _replaced(variant, role, source)
                before = tuple(tuple(source) for source in sources)
                with self.subTest(kind=kind, observe=observe):
                    if kind == "success":
                        run(*variant, observe=observe)
                    elif kind == "runtime":
                        with patch.object(impl, "bf16_grouped_linear",
                                          return_value=(0x7F80,) * HEAD_DIM):
                            with self.assertRaises(ValueError):
                                run(*variant, observe=observe)
                    else:
                        with self.assertRaises(ValueError):
                            run(*variant, observe=observe)
                    self.assertEqual(
                        tuple(tuple(source) for source in sources), before)


class RoutingTests(unittest.TestCase):
    def test_public_entries_fix_full_model_shape(self):
        args = (object(),) * 3
        sentinel = object()
        for entry, observe in ((impl.ratio1_index_k, False),
                               (impl.trace_ratio1_index_k, True)):
            with patch.object(impl, "_ratio1_index_k",
                              return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(
                    *args, dim=5120, head_dim=512, index_head_dim=128,
                    observe=observe)

    def test_ordinary_and_trace_share_component_calls(self):
        args = fixture.ratio1_fixture(position=7)
        wanted_result = wanted(*args)
        for observe in (False, True):
            calls = []
            with contextlib.ExitStack() as stack:
                for name in ("bf16_grouped_linear", "rms_norm", "_factors",
                             "_rotate", "fp4_act_quant"):
                    real = getattr(impl, name)

                    def record(*values, _name=name, _real=real, **kwargs):
                        calls.append(_name)
                        return _real(*values, **kwargs)

                    stack.enter_context(
                        patch.object(impl, name, side_effect=record))
                result = run(*args, observe=observe)
            self.assertEqual(calls.count("bf16_grouped_linear"), 2)
            self.assertEqual(calls.count("rms_norm"), 2)
            self.assertEqual(calls.count("_factors"), 1)
            self.assertEqual(calls.count("_rotate"), 1)
            self.assertEqual(calls.count("fp4_act_quant"), 1)
            if observe:
                assert_trace(self, result, wanted_result)
            else:
                assert_row(self, result, wanted_result["output"])

    def test_trace_and_row_are_frozen(self):
        x, position, params = fixture.ratio1_fixture(position=7)
        trace = run(x, position, params, observe=True)
        for value in (params, trace.output, trace):
            for field in dataclasses.fields(value):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(value, field.name, None)
        for field in dataclasses.fields(trace):
            if field.name == "output":
                self.assertIsInstance(getattr(trace, field.name),
                                      impl.Ratio1IndexKRow)
            else:
                self.assertIsInstance(getattr(trace, field.name), tuple)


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

    def test_hostile_decimal_context_does_not_change_results(self):
        args = fixture.ratio1_fixture(position=7)
        baseline = run(*args)
        context = decimal.getcontext()
        saved = (context.prec, context.Emin, context.Emax, context.rounding)
        try:
            context.prec, context.Emin, context.Emax, context.rounding = \
                3, -3, 3, decimal.ROUND_FLOOR
            self.assertEqual(run(*args), baseline)
        finally:
            context.prec, context.Emin, context.Emax, context.rounding = saved

    def test_representative_mxcsr_controls_and_sticky_are_preserved(self):
        lib = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(lib, name).argtypes = (ctypes.POINTER(self.Fenv),)
            getattr(lib, name).restype = ctypes.c_int
        args = fixture.ratio1_fixture(position=7)
        baseline = run(*args)
        self.assertTrue(any(value for value in baseline.packed))
        saved = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for controls in (0, 0x2000, 0x4000, 0x6000, 0x8040):
                for sticky in (0, 0x3F):
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | controls | sticky
                    setting.control = ((setting.control & ~0xC00) |
                                       ((controls >> 3) & 0xC00) | 0x3F)
                    setting.status = (setting.status & ~0x3F) | sticky
                    if lib.fesetenv(ctypes.byref(setting)):
                        failures.append("set failed")
                        continue
                    before = self.Fenv()
                    lib.fegetenv(ctypes.byref(before))
                    if run(*args) != baseline:
                        failures.append("output changed")
                    after = self.Fenv()
                    lib.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F, after.control) != \
                            (before.mxcsr & ~0x3F, before.control):
                        failures.append("control changed")
                    if after.mxcsr & sticky != sticky or \
                            after.status & sticky != sticky:
                        failures.append("existing sticky cleared")
        finally:
            restored = lib.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [])


class HarnessTests(unittest.TestCase):
    def test_unmatched_case_filter_is_nonzero(self):
        main = fixture.make_main(MARKER, SUITES, "P0055 ratio-1 index K")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main(["--case", "__p0055_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", stdout.getvalue())

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def runTest(self):
                raise RuntimeError("P0055 error control")

        class SkipCase(unittest.TestCase):
            def runTest(self):
                self.skipTest("P0055 skip control")

        for case in (ErrorCase, SkipCase):
            main = fixture.make_main(MARKER, {"all": (case,)}, "control")
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([]), 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, RuntimeDomainTests,
            ContractTests, RoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests, RuntimeDomainTests),
    "contract": (ContractTests, RoutingTests, HarnessTests),
    "environment": (EnvironmentTests,),
}


if __name__ == "__main__":
    sys.exit(fixture.make_main(
        MARKER, SUITES, "P0055 ratio-1 index K Python-reference acceptance")())
