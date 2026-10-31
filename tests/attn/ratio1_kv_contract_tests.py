"""P0057 ratio-1 dual-row reference input, snapshot, routing and environment acceptance."""

import contextlib
import ctypes
import dataclasses
import decimal
import platform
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

import ratio1_kv_expected as expected  # noqa: E402
import ratio1_kv_fixture as fixture  # noqa: E402
from ref import ratio1_kv as impl  # noqa: E402

ROPE_DIM = expected.ROPE_DIM
CONTEXT = expected.CONTEXT
OUTPUT_FIELDS = tuple(expected.OUTPUT_FIELDS)
TRACE_FIELDS = tuple(expected.TRACE_FIELDS)

_COMPONENTS = ("bf16_grouped_linear", "rms_norm", "_factors", "_rotate",
               "fp4_act_quant")
_PARAM_FIELDS = ("wkv_weight_bf16", "norm_weight_bf16", "wk_weight_bf16",
                 "k_norm_weight_bf16")


class PrematureEvaluation(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raise AssertionError("payload read before metadata validation")

    def __iter__(self):
        raise AssertionError("payload iterated before metadata validation")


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
    if role == 0:
        x = values
    else:
        params = dataclasses.replace(
            params, **{_PARAM_FIELDS[role - 1]: values})
    return x, position, params


def _guarded(test, args, error, **options):
    with contextlib.ExitStack() as stack:
        for name in _COMPONENTS:
            stack.enter_context(patch.object(
                impl, name, side_effect=PrematureEvaluation(name)))
        for observe in (False, True):
            with test.assertRaises(error):
                fixture.run(*args, observe=observe, **options)


class ContractTests(unittest.TestCase):
    def test_all_payload_types_widths_and_finite_domains_precede_evaluation(self):
        args = fixture.fixture(position=3)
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
        length = len(args[0])
        view = memoryview(bytearray(2 * length)).cast("H", shape=(length, 1))
        _guarded(self, _replaced(args, 0, view), TypeError)

    def test_position_descriptors_and_private_metadata_are_checked(self):
        args = fixture.fixture(position=3)
        exploding = _replaced(args, 0, ExplodingPayload(len(args[0])))
        for position, error in ((True, TypeError), (False, TypeError),
                                (1.0, TypeError), (-1, ValueError),
                                (CONTEXT, ValueError)):
            _guarded(self, args[:1] + (position,) + args[2:], error)
        _guarded(self, args[:2] + (object(),), TypeError)
        for key, value, error in (
                ("dim", True, TypeError), ("dim", 0, ValueError),
                ("dim", -1, ValueError), ("head_dim", True, TypeError),
                ("head_dim", 0, ValueError), ("head_dim", ROPE_DIM - 1, ValueError),
                ("head_dim", ROPE_DIM + 1, ValueError),
                ("head_dim", 1 << 25, ValueError),
                ("index_head_dim", False, TypeError),
                ("index_head_dim", ROPE_DIM // 2, ValueError),
                ("index_head_dim", ROPE_DIM + 1, ValueError),
                ("index_head_dim", 1 << 25, ValueError),
                ("max_precision", True, TypeError),
                ("max_precision", 0, ValueError),
                ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                with patch.object(impl, "_prepare",
                                  side_effect=PrematureEvaluation("prepare")):
                    _guarded(self, exploding, error, **{key: value})
        for observe in (None, 1, "yes"):
            with patch.object(impl, "_prepare",
                              side_effect=PrematureEvaluation("prepare")):
                with self.assertRaises(TypeError):
                    fixture.run(*exploding, observe=observe)

        x, position, params = fixture.fixture(position=0)
        result = fixture.run(x, position, params)
        head_dim = len(params.norm_weight_bf16)
        index_head_dim = len(params.k_norm_weight_bf16)
        self.assertEqual(result.position, 0)
        self.assertEqual(len(result.main_packed), head_dim // 2)
        self.assertEqual(len(result.main_scales), head_dim // 16)
        self.assertEqual(len(result.index_packed), index_head_dim // 2)
        self.assertEqual(len(result.index_scales), index_head_dim // 32)

    def test_complete_metadata_union_before_any_payload_read(self):
        args = fixture.fixture(position=3)
        payloads = _payloads(args)
        for role in range(len(payloads)):
            variant = _replaced(
                args, role, ExplodingPayload(len(payloads[role]) + 1))
            _guarded(self, variant, ValueError)
        for early in range(len(payloads) - 1):
            variant = _replaced(
                args, early, ExplodingPayload(len(payloads[early])))
            variant = _replaced(variant, len(payloads) - 1, payloads[-1][:-1])
            _guarded(self, variant, ValueError)
        variant = _replaced(args, 0, ExplodingPayload(len(payloads[0])))
        _guarded(self, variant[:1] + (-1,) + variant[2:], ValueError)
        _guarded(self, variant[:2] + (object(),), TypeError)

    def test_each_payload_is_snapshotted_once(self):
        args = fixture.fixture(position=3)
        for observe in (False, True):
            sources = [OnePassPayload(values) for values in _payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = _replaced(variant, role, source)
            actual = fixture.run(*variant, observe=observe)
            self.assertEqual(actual, fixture.run(*args, observe=observe))
            self.assertEqual([source.reads for source in sources],
                             [len(source) for source in sources])

    def test_changing_snapshot_length_and_mutation_are_contained(self):
        args = fixture.fixture(position=3)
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
                actual = fixture.run(*variant, observe=observe)
            self.assertEqual(actual, fixture.run(*args, observe=observe))
            self.assertEqual(calls, [1, 1])

    def test_descriptors_are_passive_and_calls_resnapshot(self):
        args = fixture.fixture(position=3)
        for role, source in enumerate(_payloads(args)):
            with self.subTest(role=role):
                codes = list(source)
                variant = _replaced(args, role, codes)
                fixture.run(*variant)
                codes[-1] = 0x7F80
                _guarded(self, variant, ValueError)

    def test_materials_unchanged_on_success_rejection_and_runtime_failure(self):
        args = fixture.fixture(position=3)
        real = impl.fp4_act_quant

        def main_path_failure(row, profile):
            if profile == "main_kv":
                raise ValueError("P0057 main-path failure")
            return real(row, profile)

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
                        fixture.run(*variant, observe=observe)
                    elif kind == "runtime":
                        with patch.object(impl, "fp4_act_quant",
                                          side_effect=main_path_failure):
                            with self.assertRaises(ValueError):
                                fixture.run(*variant, observe=observe)
                    else:
                        with self.assertRaises(ValueError):
                            fixture.run(*variant, observe=observe)
                    self.assertEqual(
                        tuple(tuple(source) for source in sources), before)


class RoutingTests(unittest.TestCase):
    def test_public_entries_fix_full_model_shape(self):
        args = (object(),) * 3
        sentinel = object()
        for entry, observe in ((impl.ratio1_kv, False),
                               (impl.trace_ratio1_kv, True)):
            with patch.object(impl, "_ratio1_kv",
                              return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(
                    *args, dim=5120, head_dim=512, index_head_dim=128,
                    observe=observe)

    def test_ordinary_and_trace_share_component_calls(self):
        args = fixture.fixture(position=7)
        x, position, params = args
        dim = len(x)
        head_dim = len(params.norm_weight_bf16)
        index_head_dim = len(params.k_norm_weight_bf16)
        for observe in (False, True):
            baseline = fixture.run(*args, observe=observe)
            order = []
            records = {}
            with contextlib.ExitStack() as stack:
                for name in _COMPONENTS:
                    real = getattr(impl, name)

                    def record(*values, _name=name, _real=real, **kwargs):
                        result = _real(*values, **kwargs)
                        order.append(_name)
                        records.setdefault(_name, []).append(
                            (values, kwargs, result))
                        return result

                    stack.enter_context(patch.object(
                        impl, name, side_effect=record))
                actual = fixture.run(*args, observe=observe)
            self.assertEqual(actual, baseline)
            self.assertEqual(len(records["bf16_grouped_linear"]), 2)
            self.assertEqual(len(records["rms_norm"]), 2)
            self.assertEqual(len(records["_factors"]), 1)
            self.assertEqual(len(records["_rotate"]), 2)
            self.assertEqual(len(records["fp4_act_quant"]), 2)

            grouped = records["bf16_grouped_linear"]
            projection, index_projection = grouped[0][0][1], grouped[1][0][1]
            self.assertEqual((projection.n, projection.k),
                             (head_dim, dim))
            self.assertEqual((index_projection.n, index_projection.k),
                             (index_head_dim, head_dim))

            latent = records["rms_norm"][0][2]
            index_normalized = records["rms_norm"][1][2]
            rotations = records["_rotate"]
            self.assertIs(grouped[1][0][0], latent)
            self.assertIs(rotations[0][0][0], index_normalized)
            self.assertIs(rotations[1][0][0], latent)
            self.assertIs(rotations[0][0][1], rotations[1][0][1])
            self.assertIs(rotations[0][0][2], rotations[1][0][2])
            self.assertEqual(rotations[0][1]["head_dim"], index_head_dim)
            self.assertEqual(rotations[1][1]["head_dim"], head_dim)
            for _, options, _ in rotations:
                self.assertEqual(options["rope_dim"], ROPE_DIM)
                self.assertIs(options["inverse"], False)
            self.assertEqual(records["_factors"][0][0],
                             (position, "yarn", 12288))

            quant = records["fp4_act_quant"]
            self.assertEqual([call[0][1] for call in quant],
                             ["index_qk", "main_kv"])
            rotates = [index for index, name in enumerate(order)
                       if name == "_rotate"]
            quantizes = [index for index, name in enumerate(order)
                         if name == "fp4_act_quant"]
            self.assertLess(rotates[0], rotates[1])
            self.assertLess(quantizes[0], rotates[1])
            self.assertLess(quantizes[0], quantizes[1])

    def test_trace_and_output_are_frozen(self):
        x, position, params = fixture.fixture(position=7)
        trace = fixture.run(x, position, params, observe=True)
        self.assertEqual(tuple(field.name for field in dataclasses.fields(trace)),
                         TRACE_FIELDS)
        self.assertEqual(
            tuple(field.name for field in dataclasses.fields(trace.output)),
            OUTPUT_FIELDS)
        self.assertIs(type(trace.output.position), int)
        for name in OUTPUT_FIELDS[1:]:
            self.assertIs(type(getattr(trace.output, name)), tuple, name)
        for name in TRACE_FIELDS[1:]:
            self.assertIs(type(getattr(trace, name)), tuple, name)
        for value in (params, trace.output, trace):
            for field in dataclasses.fields(value):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(value, field.name, None)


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

    def test_environment_matches_env_a(self):
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv),
                          self.Fenv.control.offset, self.Fenv.mxcsr.offset),
                         (32, 0, 28))

    def test_representative_controls_sticky_and_decimal_survive_all_outcomes(self):
        lib = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(lib, name).argtypes = (ctypes.POINTER(self.Fenv),)
            getattr(lib, name).restype = ctypes.c_int
        args = fixture.fixture(position=7)
        x, position, params = args
        index_head_dim = len(params.k_norm_weight_bf16)
        rejected = dataclasses.replace(
            params, k_norm_weight_bf16=(0x7F80,) * index_head_dim)
        baseline = fixture.run(*args, observe=True)
        self.assertTrue(any(baseline.latent_bf16))
        self.assertTrue(any(baseline.main_rotated_bf16))
        self.assertTrue(any(baseline.index_rotated_bf16))
        self.assertTrue(any(baseline.output.main_packed))
        self.assertTrue(any(baseline.output.index_packed))
        real = impl.fp4_act_quant

        def main_path_failure(row, profile):
            if profile == "main_kv":
                raise ValueError("P0057 main-path failure")
            return real(row, profile)

        def execute(mode, observe):
            if mode == "rejection":
                return fixture.run(x, position, rejected, observe=observe)
            if mode == "runtime":
                with patch.object(impl, "fp4_act_quant",
                                  side_effect=main_path_failure):
                    return fixture.run(*args, observe=observe)
            if mode == "exhaustion":
                return fixture.run(*args, observe=observe, max_precision=1)
            return fixture.run(*args, observe=observe)

        def decimal_state(context):
            return (context.prec, context.Emin, context.Emax,
                    context.rounding, context.capitals, context.clamp,
                    dict(context.traps), dict(context.flags))

        modes = (("success", None), ("rejection", ValueError),
                 ("runtime", ValueError), ("exhaustion", ArithmeticError))
        control_bits = ((0x0000, 0), (0x2000, 0), (0x4000, 0), (0x6000, 0),
                        (0x8040, 0), (0x2040, 0x3F), (0x4040, 0x3F),
                        (0xE040, 0x3F))
        saved = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 3, -3, 3
                context.rounding = decimal.ROUND_FLOOR
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                expected_decimal = decimal_state(context)
                for bits, sticky in control_bits:
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | bits | sticky
                    setting.control = ((setting.control & ~0xC00) |
                                       ((bits >> 3) & 0xC00) | 0x3F)
                    setting.status = (setting.status & ~0x3F) | sticky
                    if lib.fesetenv(ctypes.byref(setting)):
                        failures.append("set failed")
                        continue
                    before = self.Fenv()
                    lib.fegetenv(ctypes.byref(before))
                    for mode, error in modes:
                        for observe in (False, True):
                            outcome = None
                            try:
                                outcome = execute(mode, observe)
                                if error is not None:
                                    failures.append(("missing failure", mode))
                            except Exception as caught:
                                if error is None or type(caught) is not error:
                                    failures.append(
                                        ("wrong error", mode,
                                         type(caught).__name__))
                            after = self.Fenv()
                            lib.fegetenv(ctypes.byref(after))
                            if (after.mxcsr & ~0x3F, after.control) != \
                                    (before.mxcsr & ~0x3F, before.control):
                                failures.append("control changed")
                            if after.mxcsr & sticky != sticky or \
                                    after.status & sticky != sticky:
                                failures.append("existing sticky cleared")
                            if decimal_state(context) != expected_decimal:
                                failures.append("Decimal changed")
                            if error is None and outcome != (
                                    baseline if observe else baseline.output):
                                failures.append("output changed")
        finally:
            restored = lib.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [])
        final = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
