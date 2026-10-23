#!/usr/bin/env python3
"""P0043 directed Python SWA sublayer acceptance.

Numeric truth comes only from tests/attn/swa_sublayer_expected.py, which
recombines the accepted mHC/RMSNorm and pure-SWA expectations.  The sublayer
core is never used as its own oracle.

Scope and classification:
    * One real small-shape chain (D=32, q=32, A=2, L=64, G=2, R=32) runs at
      p=1 with caller-supplied non-default pre, distinct residual copies and
      manually supplied history of the contracted length; it is not a real
      cache trace.  A second p=0 chain covers the one-hot first-layer pre.
    * Full-model public entries are exercised by a controlled wiring probe at
      the real shape (components scripted, no dense weights) and by a
      same-core probe with the model constant patched to the small shape.
      Neither claims full-model numeric acceptance.
    * Intermediate non-finite rejection is shown with all-real components via
      an intentionally overflowing output-projection matrix.  Injections are
      labelled separately and never presented as real-chain evidence.
    * Environment coverage is the Python-side promise only; the complete-MXCSR
      production guarantee is a separate obligation.

Entry points:
    python3 tests/attn/test_swa_sublayer.py
    python3 tests/attn/test_swa_sublayer.py --suite combination
    python3 tests/attn/test_swa_sublayer.py --suite contract
    python3 tests/attn/test_swa_sublayer.py --suite environment
    python3 tests/attn/test_swa_sublayer.py --case <name substring>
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

import mhc_expected  # noqa: E402
import swa_sublayer_expected as expected  # noqa: E402
import test_mhc as mhc_fixtures  # noqa: E402
from ref import swa_sublayer as impl  # noqa: E402

MARKER = "P0043_SWA_SUBLAYER_CASES"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
TINY = (32, 32, 2, 64, 2, 32)
H = 4
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
NAN32 = 0x7FC00001
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))

INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)
INCOMING = tuple(
    mhc_expected.fp32(value)
    for value in (Fraction(1, 2), Fraction(-1, 4), Fraction(5, 4),
                  Fraction(3, 4))
)
INITIAL = (mhc_expected.fp32(Fraction(1)), 0, 0, 0)


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)] for index in range(length))


def history_sequence(rows, head_dim):
    return tuple(
        INPUT_ANCHORS[(channel + 7 + row * 5) % len(INPUT_ANCHORS)]
        for row in range(rows) for channel in range(head_dim)
    )


def matrix(n, k, seed, scale_base=0x7A):
    weights = tuple(
        VALID_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for col in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return impl.FP8Matrix(n, k, weights, scales)


def grouped(groups, rows, width, seed=0):
    weights = tuple(
        GROUP_ANCHORS[(group * 7 + row * 5 + col * 3 + col // 9 + seed)
                      % len(GROUP_ANCHORS)]
        for group in range(groups) for row in range(rows) for col in range(width)
    )
    return impl.Bf16GroupedMatrix(groups, rows, width, weights)


def standard_args(position, shape=TINY, incoming=INCOMING):
    """Real small-shape fixture with caller-supplied pre and distinct copies."""
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    residual, fn, scale, base = mhc_fixtures.mix_fixture(hidden)
    hc = impl.HcParams(hidden, fn, scale, base)
    rows = min(position, impl._WINDOW - 1)
    return (
        residual,
        tuple(incoming),
        position,
        history_sequence(rows, head_dim),
        hc,
        sequence(hidden, NORM_ANCHORS, 1),
        matrix(q_rank, hidden, 1),
        sequence(q_rank, NORM_ANCHORS, 2),
        matrix(heads * head_dim, q_rank, 2, scale_base=0x74),
        matrix(head_dim, hidden, 7),
        sequence(head_dim, NORM_ANCHORS, 7),
        grouped(groups, o_rank, heads * head_dim // groups, 2),
        matrix(hidden, groups * o_rank, 3),
        sequence(heads, SINK_ANCHORS),
    )


def overflow_args(position=1, shape=TINY):
    """Same real chain but the final projection legitimately lands on BF16 Inf."""
    values = list(standard_args(position, shape))
    hidden, _q_rank, _heads, _head_dim, groups, o_rank = shape
    middle = groups * o_rank
    values[12] = impl.FP8Matrix(
        hidden, middle, (0x7E,) * (hidden * middle),
        (0xFE,) * ((hidden // 32) * (middle // 32)),
    )
    return tuple(values)


_BASELINES = {}


def baseline(position=1, shape=TINY, incoming=INCOMING):
    key = (shape, position, tuple(incoming))
    if key not in _BASELINES:
        args = standard_args(position, shape, incoming)
        _BASELINES[key] = (args, expected.chain(*args, shape=shape))
    return _BASELINES[key]


def assert_output(test, result, wanted):
    test.assertIsInstance(result, impl.SwaSublayerOutput)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(result)),
        expected.OUTPUT_FIELDS,
    )
    test.assertTrue(getattr(type(result), "__dataclass_params__").frozen)
    for name in expected.OUTPUT_FIELDS:
        test.assertIs(type(getattr(result, name)), tuple, name)
        test.assertEqual(getattr(result, name), wanted[name], name)


def assert_trace(test, trace, wanted):
    test.assertIsInstance(trace, impl.SwaSublayerTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(trace)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(trace), "__dataclass_params__").frozen)
    assert_output(test, trace.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), wanted[name], name)


def run_ordinary(values, shape=TINY):
    return impl._evaluate(*values, observe=False, shape=shape)


def run_trace(values, shape=TINY):
    return impl._evaluate(*values, observe=True, shape=shape)


def forged_hc(dim, fn_bits, scale_bits, base_bits):
    value = object.__new__(impl.HcParams)
    object.__setattr__(value, "dim", dim)
    object.__setattr__(value, "fn_bits", fn_bits)
    object.__setattr__(value, "scale_bits", scale_bits)
    object.__setattr__(value, "base_bits", base_bits)
    return value


class CombinationTests(unittest.TestCase):
    def test_small_real_chain_matches_independent_boundaries(self):
        args, wanted = baseline(1)
        ordinary = run_ordinary(args)
        traced = run_trace(args)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        hidden, _q, _a, head_dim, _g, _r = TINY
        self.assertEqual(len(ordinary.output_bf16), H * hidden)
        self.assertEqual(len(ordinary.next_pre_bits), H)
        self.assertEqual(len(ordinary.current_kv_bf16), head_dim)
        for name in ("collapsed_bf16", "normalized_bf16", "swa_hidden_bf16"):
            self.assertEqual(len(getattr(traced, name)), hidden, name)
        self.assertNotEqual(args[1], wanted["next_pre_bits"])
        self.assertNotEqual(wanted["collapsed_bf16"], wanted["normalized_bf16"])
        self.assertNotEqual(wanted["normalized_bf16"], wanted["swa_hidden_bf16"])
        self.assertNotEqual(ordinary.output_bf16, args[0])
        self.assertTrue(all((value & 0x7FFFFFFF) < INF32
                            for value in ordinary.next_pre_bits))
        self.assertTrue(all((value & 0x7F80) != 0x7F80
                            for value in ordinary.current_kv_bf16))

    def test_first_layer_initial_pre_at_position_zero(self):
        args, wanted = baseline(0, incoming=INITIAL)
        self.assertEqual(args[3], ())
        self.assertEqual(args[1], INITIAL)
        self.assertEqual(sum(1 for value in args[1] if value != 0), 1)
        ordinary = run_ordinary(args)
        traced = run_trace(args)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(wanted["collapsed_bf16"], args[0][:TINY[0]])
        self.assertEqual(len(ordinary.current_kv_bf16), TINY[3])
        self.assertNotEqual(set(ordinary.current_kv_bf16), {0})
        captured = {}
        real = impl.hc_pre

        def spy(residual, pre):
            captured["pre"] = tuple(pre)
            return real(residual, pre)

        with patch.object(impl, "hc_pre", side_effect=spy):
            run_ordinary(args)
        self.assertEqual(captured["pre"], INITIAL)

    def test_position_history_and_normalized_input_reach_swa(self):
        args, wanted = baseline(1)
        traced = run_trace(args)
        captured = {}
        real = impl.attention._evaluate

        def spy(input_bits, position, history, *rest, **options):
            captured["input"] = tuple(input_bits)
            captured["position"] = position
            captured["history"] = tuple(history)
            captured["options"] = options
            return real(input_bits, position, history, *rest, **options)

        with patch.object(impl.attention, "_evaluate", side_effect=spy):
            result = run_ordinary(args)
        self.assertEqual(captured["input"], wanted["normalized_bf16"])
        self.assertEqual(captured["position"], args[2])
        self.assertEqual(captured["history"], args[3])
        self.assertIs(captured["options"]["observe"], False)
        self.assertEqual(result.current_kv_bf16, wanted["current_kv_bf16"])

    def test_current_kv_is_rebuilt_from_normalized_not_history(self):
        args, wanted = baseline(1)
        traced = run_trace(args)
        rows = [args[3][index * TINY[3]:(index + 1) * TINY[3]]
                for index in range(len(args[3]) // TINY[3])]
        self.assertTrue(rows)
        self.assertNotIn(traced.output.current_kv_bf16, rows)
        self.assertNotEqual(traced.output.current_kv_bf16,
                            traced.normalized_bf16)
        self.assertEqual(traced.output.current_kv_bf16,
                         wanted["current_kv_bf16"])
        self.assertEqual(len(traced.output.current_kv_bf16), TINY[3])

    def test_trace_is_frozen_and_contains_only_sublayer_boundaries(self):
        args, _ = baseline(1)
        trace = run_trace(args)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.collapsed_bf16 = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output.next_pre_bits = ()

    def test_ordinary_and_trace_share_the_same_numeric_stages(self):
        args, _ = baseline(1)
        calls = {name: 0 for name in ("hc_mixes", "hc_pre", "rms_norm",
                                      "attention", "hc_post")}
        owners = (("hc_mixes", impl), ("hc_pre", impl),
                  ("rms_norm", impl), ("attention", impl.attention),
                  ("hc_post", impl))
        patches = []
        originals = {}
        for name, owner in owners:
            target = "_evaluate" if name == "attention" else name
            originals[name] = getattr(owner, target)

            def counted(*values, _name=name, _real=originals[name], **options):
                calls[_name] += 1
                return _real(*values, **options)

            patches.append(patch.object(owner, target, side_effect=counted))
        try:
            for active in patches:
                active.start()
            ordinary = run_ordinary(args)
            traced = run_trace(args)
        finally:
            for active in reversed(patches):
                active.stop()
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(calls, {"hc_mixes": 2, "hc_pre": 2, "rms_norm": 2,
                                 "attention": 2, "hc_post": 2})

    def test_private_shape_iterator_is_snapshotted_once(self):
        args, wanted = baseline(1)
        for entry, assert_result in ((run_ordinary, assert_output),
                                     (run_trace, assert_trace)):
            with self.subTest(entry=entry.__name__):
                result = entry(args, iter(TINY))
                assert_result(self, result, wanted)


class WiringSensitivityTests(unittest.TestCase):
    def test_wrong_incoming_pre_completes_and_differs(self):
        args, base = baseline(1)
        next_pre = base["next_pre_bits"]
        wrong_collapsed = expected.collapse(args[0], next_pre)
        self.assertNotEqual(wrong_collapsed, base["collapsed_bf16"])
        real = impl.hc_pre

        def hooked(residual, pre_bits):
            return real(residual, next_pre)

        with patch.object(impl, "hc_pre", side_effect=hooked):
            faulty = run_trace(args)
        self.assertEqual(faulty.collapsed_bf16, wrong_collapsed)
        self.assertNotEqual(faulty.normalized_bf16, base["normalized_bf16"])
        self.assertNotEqual(faulty.output.output_bf16, base["output_bf16"])
        self.assertEqual(faulty.output.next_pre_bits, base["next_pre_bits"])

    def test_omitted_norm_completes_and_changes_kv(self):
        args, base = baseline(1)

        with patch.object(impl, "rms_norm",
                          side_effect=lambda collapsed, weight: tuple(collapsed)):
            faulty = run_trace(args)
        self.assertEqual(faulty.normalized_bf16, faulty.collapsed_bf16)
        self.assertNotEqual(faulty.normalized_bf16, base["normalized_bf16"])
        self.assertNotEqual(faulty.output.current_kv_bf16,
                            base["current_kv_bf16"])
        self.assertNotEqual(faulty.output.output_bf16, base["output_bf16"])

    def test_wrong_intermediate_residual_and_returned_pre_complete(self):
        args, base = baseline(1)
        hidden = TINY[0]
        real_attention = impl.attention._evaluate
        real_post = impl.hc_post
        real_mixes = impl.hc_mixes

        def collapsed_hidden(*values, **options):
            result = real_attention(*values, **options)
            return SimpleNamespace(hidden_bf16=base["collapsed_bf16"],
                                   current_kv_bf16=result.current_kv_bf16)

        def permuted_residual(x, residual, post_bits, comb_bits):
            return real_post(x, residual[hidden:] + residual[:hidden],
                             post_bits, comb_bits)

        def returned_pre(residual, hc):
            next_pre, post_bits, comb_bits = real_mixes(residual, hc)
            return args[1], post_bits, comb_bits

        variants = (
            ("collapsed-as-hidden",
             patch.object(impl.attention, "_evaluate",
                          side_effect=collapsed_hidden), "output"),
            ("permuted-residual", patch.object(impl, "hc_post",
                                               side_effect=permuted_residual),
             "output"),
            ("returned-incoming-pre", patch.object(impl, "hc_mixes",
                                                   side_effect=returned_pre),
             "pre"),
        )
        for label, hook, changed in variants:
            with self.subTest(wiring=label):
                with hook:
                    faulty = run_trace(args)
                self.assertEqual(faulty.collapsed_bf16, base["collapsed_bf16"])
                self.assertEqual(faulty.normalized_bf16, base["normalized_bf16"])
                self.assertEqual(faulty.output.current_kv_bf16,
                                 base["current_kv_bf16"])
                if changed == "output":
                    self.assertNotEqual(faulty.output.output_bf16,
                                        base["output_bf16"])
                    self.assertEqual(faulty.output.next_pre_bits,
                                     base["next_pre_bits"])
                else:
                    self.assertEqual(faulty.output.output_bf16,
                                     base["output_bf16"])
                    self.assertEqual(faulty.output.next_pre_bits, args[1])
                    self.assertNotEqual(faulty.output.next_pre_bits,
                                        base["next_pre_bits"])
                if label == "collapsed-as-hidden":
                    self.assertEqual(faulty.swa_hidden_bf16,
                                     base["collapsed_bf16"])
                else:
                    self.assertEqual(faulty.swa_hidden_bf16,
                                     base["swa_hidden_bf16"])

    def test_duplicate_and_omitted_residual_expectations_differ(self):
        args, base = baseline(1)
        for fault in ("duplicate-residual", "omit-residual"):
            with self.subTest(fault=fault):
                wrong = expected.post(
                    base["swa_hidden_bf16"], args[0], base["post_bits"],
                    base["comb_bits"], fault=fault,
                )
                self.assertNotEqual(wrong, base["output_bf16"])
                self.assertTrue(all(isinstance(value, int) for value in wrong))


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
        return [
            patch.object(impl, "hc_mixes",
                         side_effect=NumericCallBeforePrecheck("hc_mixes")),
            patch.object(impl, "hc_pre",
                         side_effect=NumericCallBeforePrecheck("hc_pre")),
            patch.object(impl, "rms_norm",
                         side_effect=NumericCallBeforePrecheck("rms_norm")),
            patch.object(impl, "hc_post",
                         side_effect=NumericCallBeforePrecheck("hc_post")),
            patch.object(impl.attention, "_evaluate",
                         side_effect=NumericCallBeforePrecheck("attention")),
        ]

    def call_disabled(self, values, error, shape=TINY):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        impl._evaluate(*values, observe=observe, shape=shape)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_types_shapes_lengths_bools_and_nonfinite_precede_numeric(self):
        args, _ = baseline(1)
        (residual, incoming, _position, history, hc, norm, wq_a, q_norm,
         wq_b, wkv, kv_norm, wo_a, wo_b, sink) = args
        other_dim = forged_hc(
            TINY[0] * 2,
            tuple(mhc_expected.fp32(mhc_expected.Fraction(index % 7 - 3, 32))
                  for index in range(mhc_expected.ROWS * H * TINY[0] * 2)),
            hc.scale_bits, hc.base_bits,
        )
        two_d = memoryview(bytearray(2 * len(residual))).cast(
            "H", shape=(len(residual), 1))
        cases = (
            ("position-bool", (residual, incoming, True, history) + args[4:],
             TypeError),
            ("position-negative", (residual, incoming, -1, history) + args[4:],
             ValueError),
            ("position-limit", (residual, incoming, 1 << 20, history) + args[4:],
             ValueError),
            ("residual-type", (object(),) + args[1:], TypeError),
            ("residual-2d", (two_d,) + args[1:], TypeError),
            ("residual-length", (residual[:-1],) + args[1:], ValueError),
            ("residual-bool", (residual[:-1] + (True,),) + args[1:], TypeError),
            ("residual-width", (residual[:-1] + (1 << 16,),) + args[1:],
             ValueError),
            ("residual-nonfinite", (residual[:-1] + (INF16,),) + args[1:],
             ValueError),
            ("incoming-length", args[:1] + (incoming[:-1],) + args[2:],
             ValueError),
            ("incoming-bool", args[:1] + (incoming[:-1] + (True,),) + args[2:],
             TypeError),
            ("incoming-nonfinite", args[:1] + (incoming[:-1] + (INF32,),) +
             args[2:], ValueError),
            ("hc-type", args[:4] + (object(),) + args[5:], TypeError),
            ("hc-dim", args[:4] + (other_dim,) + args[5:], ValueError),
            ("hc-scale-length", args[:4] + (forged_hc(
                TINY[0], hc.fn_bits, hc.scale_bits[:-1], hc.base_bits),) +
             args[5:], ValueError),
            ("hc-base-bool", args[:4] + (forged_hc(
                TINY[0], hc.fn_bits, hc.scale_bits,
                hc.base_bits[:-1] + (True,)),) + args[5:], TypeError),
            ("hc-fn-nonfinite", args[:4] + (forged_hc(
                TINY[0], hc.fn_bits[:-1] + (INF32,), hc.scale_bits,
                hc.base_bits),) + args[5:], ValueError),
            ("hc-base-nonfinite", args[:4] + (forged_hc(
                TINY[0], hc.fn_bits, hc.scale_bits,
                hc.base_bits[:-1] + (NAN32,)),) + args[5:], ValueError),
            ("norm-length", args[:5] + (norm[:-1],) + args[6:], ValueError),
            ("norm-nonfinite", args[:5] + (norm[:-1] + (NAN16,),) + args[6:],
             ValueError),
            ("history-length", args[:3] + (history[:-1],) + args[4:],
             ValueError),
            ("history-nonfinite", args[:3] + (history[:-1] + (INF16,),) +
             args[4:], ValueError),
            ("q-norm-length", args[:7] + (q_norm[:-1],) + args[8:], ValueError),
            ("kv-norm-length", args[:10] + (kv_norm[:-1],) + args[11:],
             ValueError),
            ("sink-length", args[:13] + (sink[:-1],), ValueError),
            ("sink-nonfinite", args[:13] + (sink[:-1] + (NAN32,),), ValueError),
            ("sink-bool", args[:13] + (sink[:-1] + (True,),), TypeError),
            ("wq-a-type", args[:6] + (object(),) + args[7:], TypeError),
            ("wq-a-shape", args[:6] + (dataclasses.replace(
                wq_a, n=TINY[1] + 32),) + args[7:], ValueError),
            ("wq-b-shape", args[:8] + (dataclasses.replace(
                wq_b, k=TINY[1] + 32),) + args[9:], ValueError),
            ("wkv-shape", args[:9] + (dataclasses.replace(
                wkv, k=TINY[0] + 32),) + args[10:], ValueError),
            ("wo-b-shape", args[:12] + (dataclasses.replace(
                wo_b, n=TINY[0] + 32), sink), ValueError),
            ("wo-b-scale-nan", args[:12] + (dataclasses.replace(
                wo_b, scale_b=wo_b.scale_b[:-1] + (0xFF,)), sink), ValueError),
            ("wo-b-code-nan", args[:12] + (dataclasses.replace(
                wo_b, w_codes=wo_b.w_codes[:-1] + (0x7F,)), sink), ValueError),
            ("wo-a-groups", args[:11] + (dataclasses.replace(
                wo_a, g=TINY[4] + 1),) + args[12:], ValueError),
            ("wo-a-nonfinite", args[:11] + (dataclasses.replace(
                wo_a, weight_bf16=wo_a.weight_bf16[:-1] + (INF16,)),) +
             args[12:], ValueError),
        )
        for label, values, error in cases:
            with self.subTest(case=label):
                self.call_disabled(values, error)

    def test_private_shape_validation_precedes_numeric(self):
        args, _ = baseline(1)
        cases = (
            ("short", (32, 32, 2, 64, 2), ValueError),
            ("long", (32, 32, 2, 64, 2, 32, 1), ValueError),
            ("bool-dim", (True, 32, 2, 64, 2, 32), TypeError),
            ("zero-heads", (32, 32, 0, 64, 2, 32), ValueError),
            ("narrow-head-dim", (32, 32, 2, 63, 2, 32), ValueError),
            ("group-mismatch", (32, 32, 2, 64, 3, 32), ValueError),
            ("hidden-not-multiple", (33, 32, 2, 64, 2, 32), ValueError),
            ("rank-not-multiple", (32, 32, 2, 64, 2, 33), ValueError),
            ("non-iterable", 32, TypeError),
        )
        for label, shape, error in cases:
            with self.subTest(case=label):
                self.call_disabled(args, error, shape=shape)

    def test_metadata_union_precedes_payload_snapshots(self):
        args, _ = baseline(1)
        (residual, incoming, position, history, hc, norm, wq_a, q_norm,
         wq_b, wkv, kv_norm, wo_a, wo_b, sink) = args
        trap = ExplodingPayload(len(residual))
        late_metadata = (
            ("wo-b-shape", (trap, incoming, position, history, hc, norm,
                            wq_a, q_norm, wq_b, wkv, kv_norm, wo_a,
                            dataclasses.replace(wo_b, n=TINY[0] + 32), sink)),
            ("sink-length", (trap, incoming, position, history, hc, norm,
                             wq_a, q_norm, wq_b, wkv, kv_norm, wo_a, wo_b,
                             sink[:-1])),
            ("history-length", (trap, incoming, position, history[:-1], hc,
                                norm, wq_a, q_norm, wq_b, wkv, kv_norm, wo_a,
                                wo_b, sink)),
            ("hc-base-length", (trap, incoming, position, history,
                                forged_hc(TINY[0], hc.fn_bits, hc.scale_bits,
                                          hc.base_bits[:-1]), norm, wq_a,
                                q_norm, wq_b, wkv, kv_norm, wo_a, wo_b, sink)),
        )
        for label, values in late_metadata:
            with self.subTest(case=label):
                self.call_disabled(values, ValueError)
        with self.subTest(case="valid-payload-reaches-snapshot"):
            with self.assertRaises(PayloadAccessBeforeMetadataError):
                impl._evaluate(trap, incoming, position, history, hc, norm,
                               wq_a, q_norm, wq_b, wkv, kv_norm, wo_a, wo_b,
                               sink, shape=TINY)

    @staticmethod
    def mutable_values(args):
        values = list(args)
        sources = []
        for index in (0, 1, 3, 5, 7, 10, 13):
            values[index] = list(values[index])
            sources.append(values[index])
        hc = values[4]
        values[4] = forged_hc(TINY[0], list(hc.fn_bits), list(hc.scale_bits),
                              list(hc.base_bits))
        sources.extend((values[4].fn_bits, values[4].scale_bits,
                        values[4].base_bits))
        for index in (6, 8, 9, 12):
            values[index] = dataclasses.replace(
                values[index], w_codes=list(values[index].w_codes),
                scale_b=list(values[index].scale_b))
            sources.extend((values[index].w_codes, values[index].scale_b))
        values[11] = dataclasses.replace(
            values[11], weight_bf16=list(values[11].weight_bf16))
        sources.append(values[11].weight_bf16)
        return tuple(values), sources

    def test_full_snapshots_include_hc_and_all_matrices(self):
        args, wanted = baseline(3)
        for entry, assert_result in ((run_ordinary, assert_output),
                                     (run_trace, assert_trace)):
            with self.subTest(entry=entry.__name__):
                values, sources = self.mutable_values(args)
                before = tuple(tuple(source) for source in sources)
                real = impl.hc_mixes
                fired = [False]

                def mutate_then_run(residual, hc_value):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real(residual, hc_value)

                with patch.object(impl, "hc_mixes", side_effect=mutate_then_run):
                    result = entry(values, TINY)
                self.assertTrue(fired[0])
                assert_result(self, result, wanted)
                self.assertNotEqual(
                    tuple(tuple(source) for source in sources), before)

    def test_callers_unchanged_on_success_rejection_and_runtime_failure(self):
        args, _ = baseline(1)
        values, sources = self.mutable_values(args)
        before = tuple(tuple(source) for source in sources)
        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                if outcome == "success":
                    run_ordinary(values)
                elif outcome == "parameter":
                    broken = values[:13] + (values[13][:-1] + [True],)
                    broken_sink_before = tuple(broken[-1])
                    with self.assertRaises(TypeError):
                        run_ordinary(broken)
                    self.assertEqual(tuple(broken[-1]), broken_sink_before)
                else:
                    error = ArithmeticError("injected numeric failure")
                    with patch.object(impl, "rms_norm", side_effect=error):
                        with self.assertRaises(ArithmeticError) as caught:
                            run_ordinary(values)
                    self.assertIs(caught.exception, error)
                self.assertEqual(tuple(tuple(source) for source in sources),
                                 before)


class RuntimeBoundaryTests(unittest.TestCase):
    def test_actual_nonfinite_hidden_is_rejected_by_post(self):
        """Exercise the hidden-to-post rejection with real numerical components."""
        args = overflow_args(1)
        captured = {}
        real_attention = impl.attention._evaluate
        real_post = impl.hc_post

        def attention_spy(*values, **options):
            result = real_attention(*values, **options)
            captured["hidden"] = tuple(result.hidden_bf16)
            captured["current"] = tuple(result.current_kv_bf16)
            return result

        def post_spy(hidden, residual, post_bits, comb_bits):
            captured["post_input"] = tuple(hidden)
            return real_post(hidden, residual, post_bits, comb_bits)

        for observe in (False, True):
            with self.subTest(observe=observe):
                captured.clear()
                with patch.object(impl.attention, "_evaluate",
                                  side_effect=attention_spy), \
                        patch.object(impl, "hc_post", side_effect=post_spy), \
                        patch.object(impl, "SwaSublayerOutput",
                                     side_effect=PartialResultPublished("output")), \
                        patch.object(impl, "SwaSublayerTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError) as caught:
                        impl._evaluate(*args, observe=observe, shape=TINY)
                self.assertTrue(any((value & 0x7F80) == 0x7F80
                                    for value in captured["hidden"]))
                self.assertEqual(captured["post_input"], captured["hidden"])
                self.assertTrue(all((value & 0x7F80) != 0x7F80
                                    for value in captured["current"]))
                self.assertIn("nonfinite", str(caught.exception))

    def test_intermediate_domain_rejections_publish_no_partial_result(self):
        """Inject boundary values without claiming whole-chain reachability."""
        args, base = baseline(1)
        hidden = TINY[0]
        current = base["current_kv_bf16"]
        cases = (
            ("collapsed-inf", "hc_pre", (INF16,) * hidden),
            ("normalized-inf", "rms_norm", (INF16,) * hidden),
            ("hidden-inf", "attention", SimpleNamespace(
                hidden_bf16=(INF16,) * hidden, current_kv_bf16=current)),
            ("hidden-nan", "attention", SimpleNamespace(
                hidden_bf16=(NAN16,) * hidden, current_kv_bf16=current)),
        )
        for label, stage, value in cases:
            for observe in (False, True):
                with self.subTest(boundary=label, observe=observe):
                    target = (impl.attention if stage == "attention" else impl)
                    name = "_evaluate" if stage == "attention" else stage
                    with patch.object(target, name, return_value=value), \
                            patch.object(impl, "SwaSublayerOutput",
                                         side_effect=PartialResultPublished("output")), \
                            patch.object(impl, "SwaSublayerTrace",
                                         side_effect=PartialResultPublished("trace")):
                        with self.assertRaises(ValueError):
                            impl._evaluate(*args, observe=observe, shape=TINY)

    def test_stage_exceptions_propagate_without_early_result_or_kv(self):
        args, _ = baseline(1)
        stages = (("hc_mixes", impl), ("hc_pre", impl), ("rms_norm", impl),
                  ("attention", impl.attention), ("hc_post", impl))
        for name, owner in stages:
            error = ArithmeticError(f"{name} failed")
            target = "_evaluate" if name == "attention" else name
            for observe in (False, True):
                with self.subTest(stage=name, observe=observe):
                    with patch.object(owner, target, side_effect=error), \
                            patch.object(impl, "SwaSublayerOutput",
                                         side_effect=PartialResultPublished("output")), \
                            patch.object(impl, "SwaSublayerTrace",
                                         side_effect=PartialResultPublished("trace")):
                        with self.assertRaises(ArithmeticError) as caught:
                            impl._evaluate(*args, observe=observe, shape=TINY)
                    self.assertIs(caught.exception, error)

    def test_final_post_infinity_is_successful_without_nan(self):
        """Script post coefficients to exercise its finite-FP32/BF16-Inf boundary."""
        args, base = baseline(1)
        hidden = TINY[0]
        large = expected.bf16(2 ** 64)
        large_post = (expected.fp32(1842 * 10 ** 16),) * H
        exact = (Fraction(2 ** 64) * mhc_expected.value(large_post[0]))
        finite_bits = mhc_expected.fmt.nearest_fp32_bits(exact)
        self.assertTrue(mhc_expected.finite32(finite_bits))
        self.assertEqual(mhc_expected.fmt.nearest_bf16_bits(finite_bits), INF16)
        zero_comb = (0,) * (H * H)
        next_pre = (expected.fp32(1), expected.fp32(2), expected.fp32(3),
                    expected.fp32(4))
        swa_result = SimpleNamespace(hidden_bf16=(large,) * hidden,
                                     current_kv_bf16=base["current_kv_bf16"])
        for observe in (False, True):
            with self.subTest(observe=observe):
                with patch.object(impl, "hc_mixes",
                                  return_value=(next_pre, large_post, zero_comb)), \
                        patch.object(impl.attention, "_evaluate",
                                     return_value=swa_result):
                    result = impl._evaluate(*args, observe=observe, shape=TINY)
                output = result.output if observe else result
                self.assertEqual(output.output_bf16, (INF16,) * (H * hidden))
                self.assertEqual(output.next_pre_bits, next_pre)
                self.assertEqual(output.current_kv_bf16,
                                 base["current_kv_bf16"])
                self.assertFalse(any((value & 0x7FFF) > 0x7F80
                                     for value in output.output_bf16))


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._WINDOW, 128)
        self.assertEqual(impl._MODEL_SHAPE, impl.attention._MODEL_SHAPE)

    def test_public_wrappers_select_real_shape_and_core(self):
        sentinel = object()
        args = tuple(object() for _ in range(14))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.swa_sublayer(*args), sentinel)
            core.assert_called_once_with(
                *args, observe=False, shape=impl._MODEL_SHAPE)
            core.reset_mock()
            self.assertIs(impl.trace_swa_sublayer(*args), sentinel)
            core.assert_called_once_with(
                *args, observe=True, shape=impl._MODEL_SHAPE)

    def test_public_wrapper_same_core_probe_at_patched_small_shape(self):
        args, wanted = baseline(1)
        with patch.object(impl, "_MODEL_SHAPE", TINY):
            ordinary = impl.swa_sublayer(*args)
            traced = impl.trace_swa_sublayer(*args)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)

    def test_full_model_controlled_wiring_probe_with_real_dimensions(self):
        hidden, q_rank, heads, head_dim, groups, o_rank = MODEL_SHAPE
        for position in (0, 200):
            rows = min(position, impl._WINDOW - 1) + 1
            with self.subTest(position=position):
                sentinels = tuple(object() for _ in range(14))
                prepared = (
                    SimpleNamespace(name="residual"),
                    SimpleNamespace(name="incoming"),
                    position,
                    (0x3F80,) * ((rows - 1) * head_dim),
                    SimpleNamespace(name="hc"),
                    SimpleNamespace(name="norm"),
                    SimpleNamespace(name="wq_a"),
                    SimpleNamespace(name="q_norm"),
                    SimpleNamespace(name="wq_b"),
                    SimpleNamespace(name="wkv"),
                    SimpleNamespace(name="kv_norm"),
                    SimpleNamespace(name="wo_a"),
                    SimpleNamespace(name="wo_b"),
                    (0x3F800000,) * heads,
                )
                next_pre = (0x3F800000,) * H
                post_bits = (0x3F000000,) * H
                comb_bits = (0x3D000000,) * (H * H)
                collapsed = (0x3F11,) * hidden
                normalized = (0x3F21,) * hidden
                swa_hidden = (0x3F41,) * hidden
                current = (0x3E81,) * head_dim
                output = (0x3F31,) * (H * hidden)

                def prepare(*values, shape):
                    self.assertEqual(values, sentinels)
                    self.assertEqual(shape, MODEL_SHAPE)
                    return prepared

                def mixes_hook(residual, hc):
                    self.assertIs(residual, prepared[0])
                    self.assertIs(hc, prepared[4])
                    return next_pre, post_bits, comb_bits

                def pre_hook(residual, incoming):
                    self.assertIs(residual, prepared[0])
                    self.assertIs(incoming, prepared[1])
                    return collapsed

                def norm_hook(values, weight):
                    self.assertEqual(tuple(values), collapsed)
                    self.assertIs(weight, prepared[5])
                    return normalized

                def attention_hook(input_bits, pos, history, wq_a, q_weight,
                                   wq_b, wkv, kv_weight, wo_a, wo_b, sink, *,
                                   observe, shape):
                    self.assertEqual(tuple(input_bits), normalized)
                    self.assertEqual(pos, position)
                    self.assertEqual(tuple(history), prepared[3])
                    self.assertIs(wq_a, prepared[6])
                    self.assertIs(q_weight, prepared[7])
                    self.assertIs(wq_b, prepared[8])
                    self.assertIs(wkv, prepared[9])
                    self.assertIs(kv_weight, prepared[10])
                    self.assertIs(wo_a, prepared[11])
                    self.assertIs(wo_b, prepared[12])
                    self.assertIs(sink, prepared[13])
                    self.assertIs(observe, False)
                    self.assertEqual(shape, MODEL_SHAPE)
                    return SimpleNamespace(hidden_bf16=swa_hidden,
                                           current_kv_bf16=current)

                def post_hook(h, residual, post_value, comb_value):
                    self.assertEqual(tuple(h), swa_hidden)
                    self.assertIs(residual, prepared[0])
                    self.assertEqual(post_value, post_bits)
                    self.assertEqual(comb_value, comb_bits)
                    return output

                for entry, observe in ((impl.swa_sublayer, False),
                                       (impl.trace_swa_sublayer, True)):
                    with self.subTest(entry=entry.__name__):
                        with patch.object(impl, "_prepare", side_effect=prepare), \
                                patch.object(impl, "hc_mixes",
                                             side_effect=mixes_hook), \
                                patch.object(impl, "hc_pre",
                                             side_effect=pre_hook), \
                                patch.object(impl, "rms_norm",
                                             side_effect=norm_hook), \
                                patch.object(impl.attention, "_evaluate",
                                             side_effect=attention_hook), \
                                patch.object(impl, "hc_post",
                                             side_effect=post_hook):
                            result = entry(*sentinels)
                        if observe:
                            self.assertEqual(result.output.output_bf16, output)
                            self.assertEqual(result.output.next_pre_bits, next_pre)
                            self.assertEqual(result.output.current_kv_bf16, current)
                            self.assertEqual(result.post_bits, post_bits)
                            self.assertEqual(result.comb_bits, comb_bits)
                            self.assertEqual(result.collapsed_bf16, collapsed)
                            self.assertEqual(result.normalized_bf16, normalized)
                            self.assertEqual(result.swa_hidden_bf16, swa_hidden)
                        else:
                            self.assertEqual(result.output_bf16, output)
                            self.assertEqual(result.next_pre_bits, next_pre)
                            self.assertEqual(result.current_kv_bf16, current)


class EnvironmentTests(unittest.TestCase):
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

    def test_rounding_denormals_sticky_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        success_args, wanted = baseline(1)
        reject_args = success_args[:13] + (
            success_args[13][:-1] + (NAN32,),
        )
        runtime_args = overflow_args(1)
        paths = (
            ("ordinary", False, success_args, "success"),
            ("trace", True, success_args, "success"),
            ("reject", False, reject_args, "value"),
            ("runtime", False, runtime_args, "value"),
        )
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
                            for label, observe, values, kind in paths:
                                mode = rounding | denormals
                                setting = self.Fenv.from_buffer_copy(bytes(saved))
                                setting.mxcsr = 0x1F80 | mode | sticky
                                setting.control = ((setting.control & ~0xC00)
                                                   | ((mode >> 3) & 0xC00) | 0x3F)
                                setting.status = (setting.status & ~0x3F) | sticky
                                detail = (mode, sticky, label)
                                if library.fesetenv(ctypes.byref(setting)):
                                    failures.append((*detail, "set failed"))
                                    continue
                                before = self.Fenv()
                                library.fegetenv(ctypes.byref(before))
                                if (before.mxcsr, before.control,
                                        before.status & 0x3F) != (
                                        setting.mxcsr, setting.control, sticky):
                                    failures.append((*detail,
                                                     "environment not installed"))
                                    continue
                                decimal_before = self.decimal_state(context)
                                try:
                                    result = impl._evaluate(
                                        *values, observe=observe, shape=TINY)
                                    outcome = ("ok", result)
                                except ValueError:
                                    outcome = ("value-error", None)
                                except Exception as error:
                                    outcome = (type(error).__name__, None)
                                after = self.Fenv()
                                library.fegetenv(ctypes.byref(after))
                                if (after.mxcsr & ~0x3F, after.control) != \
                                        (before.mxcsr & ~0x3F, before.control):
                                    failures.append((*detail,
                                                     "control bits changed"))
                                if (after.mxcsr & sticky) != sticky or \
                                        (after.status & sticky) != sticky:
                                    failures.append((*detail,
                                                     "existing sticky cleared"))
                                if self.decimal_state(context) != decimal_before:
                                    failures.append((*detail,
                                                     "Decimal context changed"))
                                if kind == "success":
                                    if outcome[0] != "ok":
                                        failures.append((*detail,
                                                         f"success became {outcome[0]}"))
                                        continue
                                    try:
                                        if observe:
                                            assert_trace(self, outcome[1], wanted)
                                        else:
                                            assert_output(self, outcome[1], wanted)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                                elif outcome[0] != "value-error":
                                    failures.append((*detail,
                                                     f"wanted {kind}, got {outcome[0]}"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_is_nonzero_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "combination", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)


SUITES = {
    "all": (CombinationTests, WiringSensitivityTests, PrecheckAndSnapshotTests,
            RuntimeBoundaryTests, PublicRoutingTests, EnvironmentTests,
            HarnessTests),
    "combination": (CombinationTests, WiringSensitivityTests),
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
        description="P0043 SWA sublayer Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0043 skip control")
                raise RuntimeError("P0043 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(
            loader.loadTestsFromTestCase(case) for case in SUITES[arguments.suite])
        if arguments.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(text in test.id() for text in arguments.case)
            )
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
