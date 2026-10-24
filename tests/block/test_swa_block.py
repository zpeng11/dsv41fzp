#!/usr/bin/env python3
"""P0044 directed Python SWA Block acceptance.

Numeric truth comes only from tests/block/swa_block_expected.py, which joins
the accepted SWA-sublayer and FFN independent expectations at the two Block
seams.  Neither sublayer is used as its own oracle and ref/swa_block is never
imported by the expectation module.

Scope and classification:
    * One real small-shape chain (D=32, Q=32, A=2, L=64, G=2, O=32,
      I=32, E=9) runs at p=1 with caller-supplied non-default pre, distinct
      residual copies and manually supplied history.  p=0 covers the first
      layer one-hot pre; p=127/128 cover the window boundary.
    * The public entries are exercised by a controlled wiring probe at the
      real model dimensions (I=2304, E=384) with scripted components and by a
      same-core probe with both model shapes patched to the small shape.
      Neither claims full-model numeric acceptance.
    * The Attention-to-FFN non-finite seam is shown by controlled injection at
      the seam; whole-chain reachability of that boundary is not claimed.  The
      small real chain is asserted finite.
    * Environment coverage is the Python-side promise only; the complete-MXCSR
      production guarantee is a separate obligation.

Entry points:
    python3 tests/block/test_swa_block.py
    python3 tests/block/test_swa_block.py --suite combination
    python3 tests/block/test_swa_block.py --suite contract
    python3 tests/block/test_swa_block.py --suite environment
    python3 tests/block/test_swa_block.py --case <name substring>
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
               ROOT / "tests" / "attn", Path(__file__).resolve().parent):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import swa_block_expected as expected  # noqa: E402
import test_ffn as ffn_fixtures  # noqa: E402
import test_swa_sublayer as sublayer_fixtures  # noqa: E402
from ref import swa_block as impl  # noqa: E402

MARKER = "P0044_SWA_BLOCK_CASES"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
MODEL_FFN_SHAPE = (2304, 384)
TINY = (32, 32, 2, 64, 2, 32)
FFN_TINY = (32, 9)
H = 4
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
NAN32 = 0x7FC00001
INCOMING = tuple(
    mhc_expected.fp32(value)
    for value in (Fraction(1, 2), Fraction(-1, 4), Fraction(5, 4),
                  Fraction(3, 4))
)
INITIAL = (mhc_expected.fp32(Fraction(1)), 0, 0, 0)


def fp32(value):
    return mhc_expected.fp32(Fraction(value))


def bf16(value):
    return mhc_expected.bf16_of(fp32(value))


def forged_hc(cls, dim, fn_bits, scale_bits, base_bits):
    value = object.__new__(cls)
    object.__setattr__(value, "dim", dim)
    object.__setattr__(value, "fn_bits", fn_bits)
    object.__setattr__(value, "scale_bits", scale_bits)
    object.__setattr__(value, "base_bits", base_bits)
    return value


def fixture(position=1, shape=TINY, ffn_shape=FFN_TINY, incoming=INCOMING,
            image_token=True):
    """Real small components from the two accepted sublayer fixtures."""
    (
        residual, pre, position, history, hc, norm, wq_a, q_norm, wq_b, wkv,
        kv_norm, wo_a, wo_b, sink,
    ) = sublayer_fixtures.standard_args(position, shape, incoming)
    ffn_args, ffn_kwargs = ffn_fixtures.fixture()
    (_ffn_residual, _ffn_pre, ffn_hc, ffn_norm, gate, bias, experts,
     shared_w1, shared_w2, shared_w3) = ffn_args
    attention = impl.SwaBlockAttentionParams(
        hc_params=hc,
        norm_weight_bf16=norm,
        wq_a=wq_a,
        q_norm_weight_bf16=q_norm,
        wq_b=wq_b,
        wkv=wkv,
        kv_norm_weight_bf16=kv_norm,
        wo_a=wo_a,
        wo_b=wo_b,
        sink_bits=sink,
    )
    ffn = impl.SwaBlockFfnParams(
        hc_params=ffn_hc,
        norm_weight_bf16=ffn_norm,
        gate=gate,
        bias_bits=bias,
        experts=experts,
        shared_w1=shared_w1,
        shared_w2=shared_w2,
        shared_w3=shared_w3,
        image_token=image_token,
        bias_vl_bits=ffn_kwargs["bias_vl_bits"],
    )
    return (residual, pre, position, history,
            impl.SwaBlockParams(attention=attention, ffn=ffn))


_BASELINES = {}


def baseline(position=1, shape=TINY, ffn_shape=FFN_TINY, incoming=INCOMING,
             image_token=True):
    key = (shape, ffn_shape, position, tuple(incoming), image_token)
    if key not in _BASELINES:
        values = fixture(position, shape, ffn_shape, incoming, image_token)
        _BASELINES[key] = (
            values,
            expected.chain(*values, shape=shape, ffn_shape=ffn_shape,
                           image_token=image_token),
        )
    return _BASELINES[key]


def replace_attention(params, **changes):
    return dataclasses.replace(params, attention=dataclasses.replace(
        params.attention, **changes))


def replace_ffn(params, **changes):
    return dataclasses.replace(params, ffn=dataclasses.replace(
        params.ffn, **changes))


def run_ordinary(values, shape=TINY, ffn_shape=FFN_TINY):
    return impl._evaluate(*values, observe=False, shape=shape,
                          ffn_shape=ffn_shape)


def run_trace(values, shape=TINY, ffn_shape=FFN_TINY):
    return impl._evaluate(*values, observe=True, shape=shape,
                          ffn_shape=ffn_shape)


def assert_bits(test, values, width, label):
    test.assertIs(type(values), tuple, label)
    for index, value in enumerate(values):
        test.assertIs(type(value), int, f"{label}[{index}] type")
        test.assertGreaterEqual(value, 0, f"{label}[{index}] range")
        test.assertLess(value, 1 << width, f"{label}[{index}] range")


def assert_output(test, result, wanted):
    test.assertIsInstance(result, impl.SwaBlockOutput)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(result)),
        expected.OUTPUT_FIELDS,
    )
    test.assertTrue(getattr(type(result), "__dataclass_params__").frozen)
    for name in expected.OUTPUT_FIELDS:
        test.assertIs(type(getattr(result, name)), tuple, name)
        test.assertEqual(getattr(result, name), wanted[name], name)
    assert_bits(test, result.output_bf16, 16, "output_bf16")
    assert_bits(test, result.next_pre_bits, 32, "next_pre_bits")
    assert_bits(test, result.current_kv_bf16, 16, "current_kv_bf16")


def assert_trace(test, trace, wanted):
    test.assertIsInstance(trace, impl.SwaBlockTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(trace)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(trace), "__dataclass_params__").frozen)
    assert_output(test, trace.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), wanted[name], name)
    assert_bits(test, trace.attention_residual_bf16, 16,
                "attention_residual_bf16")
    assert_bits(test, trace.attention_pre_bits, 32, "attention_pre_bits")


def is_finite_bf16(values):
    return all((value & 0x7F80) != 0x7F80 for value in values)


def is_finite_fp32(values):
    return all((value & 0x7F800000) < 0x7F800000 for value in values)


class CombinationTests(unittest.TestCase):
    def test_small_real_chain_matches_independent_seams_and_output(self):
        values, wanted = baseline(1)
        ordinary = run_ordinary(values)
        traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        hidden, _q, _a, head_dim, _g, _r = TINY
        self.assertEqual(len(ordinary.output_bf16), H * hidden)
        self.assertEqual(len(ordinary.next_pre_bits), H)
        self.assertEqual(len(ordinary.current_kv_bf16), head_dim)
        self.assertEqual(traced.attention_residual_bf16,
                         wanted["attention_output_bf16"])
        self.assertEqual(traced.attention_pre_bits,
                         wanted["attention_next_pre_bits"])
        self.assertNotEqual(ordinary.output_bf16, tuple(values[0]))
        self.assertNotEqual(ordinary.next_pre_bits, tuple(values[1]))
        self.assertNotEqual(ordinary.next_pre_bits,
                            traced.attention_pre_bits)
        self.assertTrue(is_finite_bf16(traced.attention_residual_bf16))
        self.assertTrue(is_finite_bf16(ordinary.output_bf16))
        self.assertTrue(is_finite_fp32(ordinary.next_pre_bits))

    def test_first_layer_onehot_pre_at_position_zero(self):
        values, wanted = baseline(0, incoming=INITIAL)
        self.assertEqual(values[3], ())
        self.assertEqual(values[1], INITIAL)
        self.assertEqual(sum(1 for value in values[1] if value != 0), 1)
        ordinary = run_ordinary(values)
        traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertTrue(is_finite_bf16(ordinary.current_kv_bf16))
        self.assertNotEqual(set(ordinary.current_kv_bf16), {0})
        captured = {}
        real = impl.sublayer.hc_pre

        def spy(residual, pre):
            captured["pre"] = tuple(pre)
            return real(residual, pre)

        with patch.object(impl.sublayer, "hc_pre", side_effect=spy):
            run_ordinary(values)
        self.assertEqual(captured["pre"], INITIAL)

    def test_position_one_and_window_boundary_history(self):
        results = {}
        for position in (1, 127, 128):
            with self.subTest(position=position):
                values, wanted = baseline(position)
                rows = min(position, 128 - 1)
                self.assertEqual(len(values[3]), rows * TINY[3])
                ordinary = run_ordinary(values)
                traced = run_trace(values)
                assert_output(self, ordinary, wanted)
                assert_trace(self, traced, wanted)
                results[position] = ordinary.current_kv_bf16
        self.assertEqual(len(set(results.values())), len(results))
        values, _ = baseline(128)
        captured = {}
        real = impl.sublayer.attention._evaluate

        def spy(input_bits, position, history, *rest, **options):
            captured["input"] = tuple(input_bits)
            captured["position"] = position
            captured["history"] = tuple(history)
            captured["shape"] = options["shape"]
            return real(input_bits, position, history, *rest, **options)

        with patch.object(impl.sublayer.attention, "_evaluate",
                          side_effect=spy):
            run_ordinary(values)
        self.assertEqual(captured["position"], 128)
        self.assertEqual(captured["history"], tuple(values[3]))
        self.assertEqual(captured["shape"], TINY)
        self.assertEqual(len(captured["history"]), 127 * TINY[3])

    def test_attention_residual_and_pre_are_the_ffn_inputs(self):
        values, wanted = baseline(1)
        traced = run_trace(values)
        self.assertEqual(traced.attention_residual_bf16,
                         wanted["attention_output_bf16"])
        self.assertNotEqual(traced.attention_residual_bf16, tuple(values[0]))
        self.assertEqual(traced.attention_pre_bits,
                         wanted["attention_next_pre_bits"])
        self.assertNotEqual(traced.attention_pre_bits, tuple(values[1]))
        direct = expected.ffn_output(
            traced.attention_residual_bf16, traced.attention_pre_bits,
            values[4].ffn,
        )
        self.assertEqual(traced.output.output_bf16, direct["output_bf16"])
        self.assertEqual(traced.output.next_pre_bits, direct["next_pre_bits"])
        self.assertNotEqual(traced.output.next_pre_bits,
                            traced.attention_pre_bits)
        self.assertEqual(traced.output.current_kv_bf16,
                         wanted["current_kv_bf16"])

    def test_image_token_and_bias_vl_only_reach_ffn(self):
        text_values, text_expected = baseline(image_token=False)
        image_values, image_expected = baseline(image_token=True)
        text = run_trace(text_values)
        image = run_trace(image_values)
        assert_trace(self, text, text_expected)
        assert_trace(self, image, image_expected)
        self.assertEqual(text.attention_residual_bf16,
                         image.attention_residual_bf16)
        self.assertEqual(text.attention_pre_bits, image.attention_pre_bits)
        self.assertNotEqual(text_expected["moe_indices"],
                            image_expected["moe_indices"])
        self.assertNotEqual(text.output.output_bf16, image.output.output_bf16)
        self.assertEqual(text.output.current_kv_bf16,
                         image.output.current_kv_bf16)

    def test_trace_is_frozen_raw_bits_and_entries_share_one_core(self):
        values, wanted = baseline(1)
        calls = {"attention": 0, "ffn": 0}
        real_attention = impl.sublayer._evaluate
        real_ffn = impl.ffn_sublayer.ffn

        def attention_core(*arguments, **options):
            calls["attention"] += 1
            return real_attention(*arguments, **options)

        def ffn_core(*arguments, **options):
            calls["ffn"] += 1
            return real_ffn(*arguments, **options)

        with patch.object(impl.sublayer, "_evaluate",
                          side_effect=attention_core), \
                patch.object(impl.ffn_sublayer, "ffn", side_effect=ffn_core):
            ordinary = run_ordinary(values)
            traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(calls, {"attention": 2, "ffn": 2})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.attention_pre_bits = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.output.next_pre_bits = ()

    def test_private_shapes_are_snapshotted_once(self):
        values, wanted = baseline(1)
        ordinary = impl._evaluate(*values, observe=False, shape=iter(TINY),
                                  ffn_shape=iter(FFN_TINY))
        traced = impl._evaluate(*values, observe=True, shape=iter(TINY),
                                ffn_shape=iter(FFN_TINY))
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)


class WiringSensitivityTests(unittest.TestCase):
    """Every wrong wiring is fully evaluated and differs from its own baseline."""

    def test_ffn_using_block_residual_or_block_pre_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        cases = (
            ("block-residual", values[0], wanted["attention_pre_bits"]),
            ("block-pre", wanted["attention_residual_bf16"], values[1]),
        )
        real = impl.ffn_sublayer.ffn
        for label, residual, pre in cases:
            with self.subTest(wiring=label):
                def faulty(_residual, _pre, *rest, **options):
                    return real(residual, pre, *rest, **options)

                with patch.object(impl.ffn_sublayer, "ffn",
                                  side_effect=faulty):
                    result = run_ordinary(values)
                wrong = expected.ffn_output(residual, pre, values[4].ffn)
                self.assertEqual(result.output_bf16, wrong["output_bf16"])
                self.assertEqual(result.next_pre_bits, wrong["next_pre_bits"])
                self.assertNotEqual(
                    (result.output_bf16, result.next_pre_bits),
                    (correct.output_bf16, correct.next_pre_bits))

    def test_omitted_and_duplicated_residual_complete_and_differ(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        for fault in ("omit-residual", "duplicate-residual"):
            with self.subTest(fault=fault):
                def faulty_post(hidden, residual, post_bits, comb_bits,
                                _fault=fault):
                    return expected.post_output(
                        hidden, residual, post_bits, comb_bits, fault=_fault)

                with patch.object(impl.ffn_sublayer, "hc_post",
                                  side_effect=faulty_post):
                    result = run_ordinary(values)
                wrong = expected.post_output(
                    wanted["ffn_moe_bf16"],
                    wanted["attention_residual_bf16"],
                    wanted["ffn_post_bits"], wanted["ffn_comb_bits"],
                    fault=fault,
                )
                self.assertEqual(result.output_bf16, wrong)
                self.assertEqual(result.next_pre_bits, correct.next_pre_bits)
                self.assertNotEqual(
                    (result.output_bf16, result.next_pre_bits),
                    (correct.output_bf16, correct.next_pre_bits))
                self.assertTrue(is_finite_bf16(result.output_bf16))

    def test_returned_attention_pre_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        real = impl.ffn_sublayer.ffn

        def faulty(*arguments, **options):
            result = real(*arguments, **options)
            return dataclasses.replace(
                result, next_pre_bits=wanted["attention_pre_bits"])

        with patch.object(impl.ffn_sublayer, "ffn", side_effect=faulty):
            result = run_ordinary(values)
        self.assertEqual(result.output_bf16, correct.output_bf16)
        self.assertEqual(result.next_pre_bits, wanted["attention_pre_bits"])
        self.assertNotEqual(result.next_pre_bits, correct.next_pre_bits)

    def test_wrong_kv_transfer_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        wrong_kv = tuple(values[3][:TINY[3]])
        self.assertTrue(wrong_kv)
        self.assertNotEqual(wrong_kv, correct.current_kv_bf16)
        real = impl.sublayer._evaluate

        def faulty(*arguments, **options):
            result = real(*arguments, **options)
            return dataclasses.replace(result, current_kv_bf16=wrong_kv)

        with patch.object(impl.sublayer, "_evaluate", side_effect=faulty):
            result = run_ordinary(values)
        self.assertEqual(result.current_kv_bf16, wrong_kv)
        self.assertEqual(result.output_bf16, correct.output_bf16)
        self.assertEqual(result.next_pre_bits, correct.next_pre_bits)
        self.assertNotEqual(result.current_kv_bf16, correct.current_kv_bf16)
        self.assertEqual(wanted["attention_residual_bf16"],
                         expected.chain(*values, shape=TINY,
                                        ffn_shape=FFN_TINY)[
                                            "attention_residual_bf16"])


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
            patch.object(impl.sublayer, "_evaluate",
                         side_effect=NumericCallBeforePrecheck("attention")),
            patch.object(impl.ffn_sublayer, "ffn",
                         side_effect=NumericCallBeforePrecheck("ffn")),
        ]

    def call_disabled(self, values, error, shape=TINY, ffn_shape=FFN_TINY,
                      entries=None):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for entry, observe in (entries or ((impl._evaluate, False),
                                               (impl._evaluate, True))):
                with self.subTest(entry=observe):
                    with self.assertRaises(error):
                        if entry is impl._evaluate:
                            entry(*values, observe=observe, shape=shape,
                                  ffn_shape=ffn_shape)
                        else:
                            entry(*values)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_metadata_union_precedes_payload_snapshots(self):
        values, _ = baseline(1)
        residual, incoming, position, history, params = values
        trap = ExplodingPayload(len(residual))
        cases = (
            ("history-length", trap, history[:-1], params),
            ("sink-length", trap, history,
             replace_attention(params, sink_bits=params.attention.sink_bits[:-1])),
            ("attention-hc-dim", trap, history, replace_attention(
                params, hc_params=forged_hc(
                    type(params.attention.hc_params), TINY[0] * 2,
                    params.attention.hc_params.fn_bits,
                    params.attention.hc_params.scale_bits,
                    params.attention.hc_params.base_bits))),
            ("ffn-hc-dim", trap, history, replace_ffn(
                params, hc_params=forged_hc(
                    type(params.ffn.hc_params), TINY[0] * 2,
                    params.ffn.hc_params.fn_bits,
                    params.ffn.hc_params.scale_bits,
                    params.ffn.hc_params.base_bits))),
            ("gate-width", trap, history, replace_ffn(
                params, gate=dataclasses.replace(
                    params.ffn.gate, k=TINY[0] * 2))),
            ("expert-scale-length", trap, history, replace_ffn(
                params, experts=(dataclasses.replace(
                    params.ffn.experts[0],
                    w2=dataclasses.replace(
                        params.ffn.experts[0].w2,
                        scale_b=params.ffn.experts[0].w2.scale_b[:-1])),) +
                params.ffn.experts[1:])),
            ("shared-shape", trap, history, replace_ffn(
                params, shared_w1=dataclasses.replace(
                    params.ffn.shared_w1, n=TINY[0] + 32))),
        )
        for label, payload, rows, broken in cases:
            with self.subTest(case=label):
                self.call_disabled(
                    (payload, incoming, position, rows, broken), ValueError)
        with self.subTest(case="valid-payload-reaches-snapshot"):
            with self.assertRaises(PayloadAccessBeforeMetadataError):
                impl._evaluate(trap, incoming, position, history, params,
                               shape=TINY, ffn_shape=FFN_TINY)

    def test_late_unselected_expert_and_unused_bias_precede_evaluation(self):
        values, wanted = baseline(1, image_token=False)
        residual, incoming, position, history, params = values
        selected = set(wanted["moe_indices"])
        unselected = next(index for index in range(len(params.ffn.experts))
                          if index not in selected)
        expert = params.ffn.experts[unselected]
        broken_w2 = dataclasses.replace(
            expert.w2, scale_b=expert.w2.scale_b[:-1] + (0xFF,))
        broken_experts = list(params.ffn.experts)
        broken_experts[unselected] = dataclasses.replace(expert, w2=broken_w2)
        broken = replace_ffn(params, experts=tuple(broken_experts))
        self.call_disabled((residual, incoming, position, history, broken),
                           ValueError)
        unused_bias = replace_ffn(
            params, image_token=False,
            bias_vl_bits=params.ffn.bias_vl_bits[:-1] + (INF32,))
        self.call_disabled((residual, incoming, position, history, unused_bias),
                           ValueError)
        NaN_attention = replace_attention(
            params, wq_b=dataclasses.replace(
                params.attention.wq_b,
                w_codes=params.attention.wq_b.w_codes[:-1] + (0x7F,)))
        self.call_disabled((residual, incoming, position, history,
                            NaN_attention), ValueError)

    def test_types_lengths_nonfinite_and_cross_shapes_precede_numeric(self):
        values, _ = baseline(1)
        residual, incoming, position, history, params = values
        cases = (
            ("params-type", (residual, incoming, position, history, object()),
             TypeError),
            ("position-bool", (residual, incoming, True, history, params),
             TypeError),
            ("position-negative", (residual, incoming, -1, history, params),
             ValueError),
            ("position-limit", (residual, incoming, 1 << 20, history, params),
             ValueError),
            ("residual-type", (object(), incoming, position, history, params),
             TypeError),
            ("residual-length", (residual[:-1], incoming, position, history,
                                 params), ValueError),
            ("residual-bool", (residual[:-1] + (True,), incoming, position,
                               history, params), TypeError),
            ("residual-width", (residual[:-1] + (1 << 16,), incoming, position,
                                history, params), ValueError),
            ("residual-nonfinite", (residual[:-1] + (INF16,), incoming,
                                    position, history, params), ValueError),
            ("incoming-length", (residual, incoming[:-1], position, history,
                                 params), ValueError),
            ("incoming-bool", (residual, incoming[:-1] + (True,), position,
                               history, params), TypeError),
            ("incoming-nonfinite", (residual, incoming[:-1] + (INF32,),
                                    position, history, params), ValueError),
            ("history-nonfinite", (residual, incoming, position,
                                   history[:-1] + (INF16,), params), ValueError),
            ("attention-hc-type", (residual, incoming, position, history,
                                   replace_attention(params,
                                                     hc_params=object())),
             TypeError),
            ("attention-norm-length", (residual, incoming, position, history,
                                       replace_attention(
                                           params, norm_weight_bf16=(
                                               params.attention.
                                               norm_weight_bf16[:-1]))),
             ValueError),
            ("ffn-gate-type", (residual, incoming, position, history,
                               replace_ffn(params, gate=object())), TypeError),
            ("ffn-bias-length", (residual, incoming, position, history,
                                 replace_ffn(
                                     params, bias_bits=(
                                         params.ffn.bias_bits[:-1]))),
             ValueError),
            ("ffn-image-bool", (residual, incoming, position, history,
                                replace_ffn(params, image_token=1)), TypeError),
            ("ffn-expert-type", (residual, incoming, position, history,
                                 replace_ffn(
                                     params, experts=(object(),) +
                                     params.ffn.experts[1:])), TypeError),
        )
        for label, broken, error in cases:
            with self.subTest(case=label):
                self.call_disabled(broken, error)

    def test_private_shape_validation_precedes_numeric(self):
        values, _ = baseline(1)
        cases = (
            ("short-attention", TINY[:-1], FFN_TINY, ValueError),
            ("long-attention", TINY + (1,), FFN_TINY, ValueError),
            ("bool-dim", (True,) + TINY[1:], FFN_TINY, TypeError),
            ("group-mismatch", TINY[:4] + (3, TINY[5]), FFN_TINY, ValueError),
            ("short-ffn", TINY, FFN_TINY[:-1], ValueError),
            ("ffn-intermediate", TINY, (TINY[0] + 1, FFN_TINY[1]), ValueError),
            ("ffn-experts", TINY, (TINY[0], 5), ValueError),
            ("bool-ffn", TINY, (True, FFN_TINY[1]), TypeError),
            ("non-iterable", 32, FFN_TINY, TypeError),
        )
        for label, shape, ffn_shape, error in cases:
            with self.subTest(case=label):
                self.call_disabled(values, error, shape, ffn_shape)

    def test_entries_use_complete_snapshots_and_do_not_mutate_callers(self):
        _values, wanted = baseline(1)
        for entry, assert_result in ((run_ordinary, assert_output),
                                     (run_trace, assert_trace)):
            with self.subTest(entry=entry.__name__):
                values, sources = mutable_values()
                before = tuple(tuple(source) for source in sources)
                real = impl.sublayer.hc_mixes
                fired = [False]

                def mutate_then_run(residual, hc):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real(residual, hc)

                with patch.object(impl.sublayer, "hc_mixes",
                                  side_effect=mutate_then_run):
                    result = entry(values)
                self.assertTrue(fired[0])
                assert_result(self, result, wanted)
                self.assertNotEqual(
                    tuple(tuple(source) for source in sources), before)

                clean, clean_sources = mutable_values()
                clean_before = tuple(tuple(source) for source in clean_sources)
                entry(clean)
                self.assertEqual(
                    tuple(tuple(source) for source in clean_sources),
                    clean_before)

    def test_callers_unchanged_on_success_rejection_and_runtime_failure(self):
        values, _ = baseline(1)
        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                mutable, sources = mutable_values()
                before = tuple(tuple(source) for source in sources)
                if outcome == "success":
                    run_ordinary(mutable)
                elif outcome == "parameter":
                    broken = replace_attention(
                        mutable[4], sink_bits=mutable[4].attention.sink_bits[
                            :-1] + [True])
                    with self.assertRaises(TypeError):
                        run_ordinary((mutable[0], mutable[1], mutable[2],
                                      mutable[3], broken))
                else:
                    error = ArithmeticError("injected numeric failure")
                    with patch.object(impl.ffn_sublayer, "ffn", side_effect=error):
                        with self.assertRaises(ArithmeticError) as caught:
                            run_ordinary(mutable)
                    self.assertIs(caught.exception, error)
                self.assertEqual(
                    tuple(tuple(source) for source in sources), before)


def mutable_values():
    """Build small real materials whose borrowed sequences are all mutable."""
    values = fixture(1)
    residual, incoming, position, history, params = values
    sources = []
    residual = list(residual)
    incoming = list(incoming)
    history = list(history)
    sources.extend((residual, incoming, history))

    attention = params.attention
    attention_hc = forged_hc(
        type(attention.hc_params), attention.hc_params.dim,
        list(attention.hc_params.fn_bits),
        list(attention.hc_params.scale_bits),
        list(attention.hc_params.base_bits),
    )
    sources.extend((attention_hc.fn_bits, attention_hc.scale_bits,
                    attention_hc.base_bits))
    attention_changes = {
        "hc_params": attention_hc,
        "norm_weight_bf16": list(attention.norm_weight_bf16),
        "q_norm_weight_bf16": list(attention.q_norm_weight_bf16),
        "kv_norm_weight_bf16": list(attention.kv_norm_weight_bf16),
        "sink_bits": list(attention.sink_bits),
    }
    sources.extend((attention_changes["norm_weight_bf16"],
                    attention_changes["q_norm_weight_bf16"],
                    attention_changes["kv_norm_weight_bf16"],
                    attention_changes["sink_bits"]))
    for name in ("wq_a", "wq_b", "wkv", "wo_b"):
        matrix = getattr(attention, name)
        replaced = dataclasses.replace(
            matrix, w_codes=list(matrix.w_codes),
            scale_b=list(matrix.scale_b))
        attention_changes[name] = replaced
        sources.extend((replaced.w_codes, replaced.scale_b))
    wo_a = dataclasses.replace(
        attention.wo_a, weight_bf16=list(attention.wo_a.weight_bf16))
    attention_changes["wo_a"] = wo_a
    sources.append(wo_a.weight_bf16)
    attention = dataclasses.replace(attention, **attention_changes)

    ffn = params.ffn
    ffn_hc = forged_hc(
        type(ffn.hc_params), ffn.hc_params.dim,
        list(ffn.hc_params.fn_bits), list(ffn.hc_params.scale_bits),
        list(ffn.hc_params.base_bits),
    )
    sources.extend((ffn_hc.fn_bits, ffn_hc.scale_bits, ffn_hc.base_bits))
    gate = dataclasses.replace(ffn.gate, weight_bf16=list(ffn.gate.weight_bf16))
    sources.append(gate.weight_bf16)
    bias = list(ffn.bias_bits)
    sources.append(bias)
    experts = []
    for expert in ffn.experts:
        matrices = []
        for matrix in (expert.w1, expert.w2, expert.w3):
            replaced = dataclasses.replace(
                matrix, w_packed=list(matrix.w_packed),
                scale_b=list(matrix.scale_b))
            matrices.append(replaced)
            sources.extend((replaced.w_packed, replaced.scale_b))
        experts.append(type(expert)(*matrices))
    shared = []
    for matrix in (ffn.shared_w1, ffn.shared_w2, ffn.shared_w3):
        replaced = dataclasses.replace(
            matrix, w_codes=list(matrix.w_codes),
            scale_b=list(matrix.scale_b))
        shared.append(replaced)
        sources.extend((replaced.w_codes, replaced.scale_b))
    bias_vl = list(ffn.bias_vl_bits) if ffn.bias_vl_bits is not None else None
    if bias_vl is not None:
        sources.append(bias_vl)
    ffn = dataclasses.replace(
        ffn, hc_params=ffn_hc, norm_weight_bf16=list(ffn.norm_weight_bf16),
        gate=gate, bias_bits=bias, experts=tuple(experts),
        shared_w1=shared[0], shared_w2=shared[1], shared_w3=shared[2],
        bias_vl_bits=bias_vl,
    )
    sources.append(ffn.norm_weight_bf16)
    params = dataclasses.replace(params, attention=attention, ffn=ffn)
    return (residual, incoming, position, history, params), sources


class RuntimeBoundaryTests(unittest.TestCase):
    def test_controlled_nonfinite_seam_is_rejected_without_partial_delivery(self):
        """Controlled seam injection; whole-chain reachability is not claimed."""
        values, wanted = baseline(1)
        self.assertTrue(is_finite_bf16(wanted["attention_residual_bf16"]))
        self.assertTrue(is_finite_bf16(wanted["output_bf16"]))
        current = wanted["current_kv_bf16"]
        pre = wanted["attention_pre_bits"]
        for label, bad in (("inf", INF16), ("nan", NAN16)):
            for observe in (False, True):
                with self.subTest(value=label, observe=observe):
                    result = impl.sublayer.SwaSublayerOutput(
                        (bad,) * (H * TINY[0]), pre, current)
                    with patch.object(impl.sublayer, "_evaluate",
                                      return_value=result), \
                            patch.object(impl, "SwaBlockOutput",
                                         side_effect=PartialResultPublished(
                                             "output")), \
                            patch.object(impl, "SwaBlockTrace",
                                         side_effect=PartialResultPublished(
                                             "trace")):
                        with self.assertRaises(ValueError):
                            impl._evaluate(*values, observe=observe,
                                           shape=TINY, ffn_shape=FFN_TINY)

    def test_sub_layer_failures_propagate_without_result_or_trace(self):
        values, _ = baseline(1)
        for name, target, attribute in (
            ("attention", impl.sublayer, "_evaluate"),
            ("ffn", impl.ffn_sublayer, "ffn"),
        ):
            error = ArithmeticError(f"{name} failed")
            for observe in (False, True):
                with self.subTest(stage=name, observe=observe):
                    with patch.object(target, attribute, side_effect=error), \
                            patch.object(impl, "SwaBlockOutput",
                                         side_effect=PartialResultPublished(
                                             "output")), \
                            patch.object(impl, "SwaBlockTrace",
                                         side_effect=PartialResultPublished(
                                             "trace")):
                        with self.assertRaises(ArithmeticError) as caught:
                            impl._evaluate(*values, observe=observe,
                                           shape=TINY,
                                           ffn_shape=FFN_TINY)
                    self.assertIs(caught.exception, error)

    def test_final_ffn_bf16_infinity_is_not_filtered_again(self):
        values, _ = baseline(1)
        next_pre = (fp32(1), fp32(2), fp32(3), fp32(4))
        expected_output = (INF16,) * (H * TINY[0])
        ffn_result = impl.ffn_sublayer.FfnOutput(expected_output, next_pre)
        attention = impl.sublayer.SwaSublayerOutput(
            (0x3F80,) * (H * TINY[0]), (fp32(1),) * H,
            (0x3F80,) * TINY[3])
        for observe in (False, True):
            with self.subTest(observe=observe):
                with patch.object(impl.sublayer, "_evaluate",
                                  return_value=attention), \
                        patch.object(impl.ffn_sublayer, "ffn",
                                     return_value=ffn_result):
                    result = impl._evaluate(*values, observe=observe,
                                            shape=TINY, ffn_shape=FFN_TINY)
                output = result.output if observe else result
                self.assertEqual(output.output_bf16, expected_output)
                self.assertEqual(output.next_pre_bits, next_pre)
                self.assertEqual(output.current_kv_bf16,
                                 attention.current_kv_bf16)
                if observe:
                    self.assertEqual(result.attention_pre_bits,
                                     attention.next_pre_bits)
                    self.assertEqual(result.attention_residual_bf16,
                                     attention.output_bf16)
                    assert_bits(self, result.attention_pre_bits, 32,
                                "attention_pre_bits")
                self.assertFalse(any((value & 0x7FFF) > 0x7F80
                                     for value in output.output_bf16))


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._MODEL_FFN_SHAPE, MODEL_FFN_SHAPE)
        self.assertEqual(impl._MODEL_SHAPE, impl.sublayer._MODEL_SHAPE)

    def test_public_wrappers_select_real_shapes_and_core(self):
        sentinel = object()
        values = tuple(object() for _ in range(5))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.swa_block(*values), sentinel)
            core.assert_called_once_with(
                *values, observe=False, shape=impl._MODEL_SHAPE,
                ffn_shape=impl._MODEL_FFN_SHAPE)
            core.reset_mock()
            self.assertIs(impl.trace_swa_block(*values), sentinel)
            core.assert_called_once_with(
                *values, observe=True, shape=impl._MODEL_SHAPE,
                ffn_shape=impl._MODEL_FFN_SHAPE)

    def test_public_same_core_probe_at_patched_small_shapes(self):
        values, wanted = baseline(1)
        with patch.object(impl, "_MODEL_SHAPE", TINY), \
                patch.object(impl, "_MODEL_FFN_SHAPE", FFN_TINY):
            ordinary = impl.swa_block(*values)
            traced = impl.trace_swa_block(*values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)

    def test_full_model_controlled_wiring_probe_with_real_dimensions(self):
        """Script components at the real dimensions; no numerical parity claim."""
        small, _ = baseline(1)
        small_attention, _ = impl._snapshot_attention(
            small[4].attention, small[0], small[1], small[2], small[3],
            shape=TINY)
        small_ffn = impl._snapshot_ffn(
            small[4].ffn, hidden=TINY[0], ffn_shape=FFN_TINY)
        hidden, _q, _a, head_dim, _g, _r = MODEL_SHAPE
        for position in (0, 200):
            with self.subTest(position=position):
                residual = (0x3F21,) * (H * hidden)
                history = (0x3E41,) * (min(position, 127) * head_dim)
                inputs = (residual, INCOMING, position, history)
                values = (*inputs, small[4])
                seam_residual = (0x3F11,) * (H * hidden)
                seam_pre = (0x3F000000,) * H
                current = (0x3E81,) * head_dim
                final_output = (0x3F31,) * (H * hidden)
                final_pre = (0x3F400000,) * H
                captured = {}
                attention_result = impl.sublayer.SwaSublayerOutput(
                    seam_residual, seam_pre, current)
                ffn_result = impl.ffn_sublayer.FfnOutput(final_output, final_pre)

                attention_args = tuple(
                    getattr(small_attention, field.name)
                    for field in dataclasses.fields(small_attention))
                ffn_args = tuple(
                    getattr(small_ffn, name) for name in (
                        "hc_params", "norm_weight_bf16", "gate", "bias_bits",
                        "experts", "shared_w1", "shared_w2", "shared_w3"))

                def attention_metadata(*arguments, **options):
                    self.assertEqual(arguments, (small[4].attention, *inputs))
                    self.assertEqual(options, {"shape": MODEL_SHAPE})

                def ffn_metadata(*arguments, **options):
                    self.assertEqual(arguments, (small[4].ffn,))
                    self.assertEqual(options, {
                        "hidden": hidden, "ffn_shape": MODEL_FFN_SHAPE})

                def attention_snapshot(*arguments, **options):
                    self.assertEqual(arguments, (small[4].attention, *inputs))
                    self.assertEqual(options, {"shape": MODEL_SHAPE})
                    return small_attention, inputs

                def ffn_snapshot(*arguments, **options):
                    self.assertEqual(arguments, (small[4].ffn,))
                    self.assertEqual(options, {
                        "hidden": hidden, "ffn_shape": MODEL_FFN_SHAPE})
                    return small_ffn

                def attention_hook(*arguments, **options):
                    captured["attention"] = options
                    self.assertEqual(arguments, (*inputs, *attention_args))
                    self.assertEqual(options, {
                        "observe": False, "shape": MODEL_SHAPE})
                    return attention_result

                def ffn_hook(*arguments, **options):
                    captured["ffn"] = options
                    self.assertEqual(arguments, (
                        seam_residual, seam_pre, *ffn_args))
                    self.assertEqual(options, {
                        "image_token": small_ffn.image_token,
                        "bias_vl_bits": small_ffn.bias_vl_bits})
                    return ffn_result

                for entry, observe in ((impl.swa_block, False),
                                       (impl.trace_swa_block, True)):
                    with self.subTest(entry=entry.__name__):
                        with patch.object(impl, "_attention_metadata",
                                          side_effect=attention_metadata), \
                                patch.object(impl, "_ffn_metadata",
                                             side_effect=ffn_metadata), \
                                patch.object(impl, "_snapshot_attention",
                                             side_effect=attention_snapshot), \
                                patch.object(impl, "_snapshot_ffn",
                                             side_effect=ffn_snapshot), \
                                patch.object(impl.sublayer, "_evaluate",
                                             side_effect=attention_hook), \
                                patch.object(impl.ffn_sublayer, "ffn",
                                             side_effect=ffn_hook):
                            result = entry(*values)
                        self.assertEqual(captured["ffn"].get("observe", False),
                                         False)
                        if observe:
                            self.assertEqual(result.output.output_bf16,
                                             final_output)
                            self.assertEqual(result.output.next_pre_bits,
                                             final_pre)
                            self.assertEqual(result.output.current_kv_bf16,
                                             current)
                            self.assertEqual(result.attention_residual_bf16,
                                             seam_residual)
                            self.assertEqual(result.attention_pre_bits,
                                             seam_pre)
                        else:
                            self.assertEqual(result.output_bf16, final_output)
                            self.assertEqual(result.next_pre_bits, final_pre)
                            self.assertEqual(result.current_kv_bf16, current)
                self.assertEqual(len(seam_residual), H * hidden)
                self.assertEqual(len(current), head_dim)
                self.assertEqual(MODEL_FFN_SHAPE, (2304, 384))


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

        success, wanted = baseline(1)
        reject = (success[0], success[1], success[2], success[3],
                  replace_attention(success[4], sink_bits=(
                      success[4].attention.sink_bits[:-1] + (INF32,))))
        seam = impl.sublayer.SwaSublayerOutput(
            (INF16,) * (H * TINY[0]), wanted["attention_pre_bits"],
            wanted["current_kv_bf16"])
        paths = (
            ("ordinary", False, success, None, "success"),
            ("trace", True, success, None, "success"),
            ("reject", False, reject, None, "value"),
            ("runtime", False, success, seam, "value"),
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
                            for label, observe, values, injection, kind in paths:
                                mode = rounding | denormals
                                setting = self.Fenv.from_buffer_copy(
                                    bytes(saved))
                                setting.mxcsr = 0x1F80 | mode | sticky
                                setting.control = (
                                    (setting.control & ~0xC00)
                                    | ((mode >> 3) & 0xC00) | 0x3F)
                                setting.status = (
                                    (setting.status & ~0x3F) | sticky)
                                detail = (mode, sticky, label)
                                if library.fesetenv(ctypes.byref(setting)):
                                    failures.append((*detail, "set failed"))
                                    continue
                                decimal_before = self.decimal_state(context)
                                try:
                                    if injection is None:
                                        result = impl._evaluate(
                                            *values, observe=observe,
                                            shape=TINY, ffn_shape=FFN_TINY)
                                    else:
                                        with patch.object(
                                                impl.sublayer, "_evaluate",
                                                return_value=injection):
                                            result = impl._evaluate(
                                                *values, observe=observe,
                                                shape=TINY,
                                                ffn_shape=FFN_TINY)
                                    outcome = ("ok", result)
                                except ValueError:
                                    outcome = ("value-error", None)
                                except Exception as error:
                                    outcome = (type(error).__name__, None)
                                after = self.Fenv()
                                library.fegetenv(ctypes.byref(after))
                                if (after.mxcsr & ~0x3F,
                                        after.control) != (
                                        setting.mxcsr & ~0x3F,
                                        setting.control):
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
                                                         f"success became "
                                                         f"{outcome[0]}"))
                                        continue
                                    try:
                                        if observe:
                                            assert_trace(self, outcome[1],
                                                         wanted)
                                        else:
                                            assert_output(self, outcome[1],
                                                          wanted)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                                elif outcome[0] != "value-error":
                                    failures.append((*detail,
                                                     f"wanted {kind}, got "
                                                     f"{outcome[0]}"))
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
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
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
        description="P0044 SWA Block Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0044 skip control")
                raise RuntimeError("P0044 error control")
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
