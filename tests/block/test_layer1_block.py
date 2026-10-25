#!/usr/bin/env python3
"""P0046 directed Python layer.1 composition acceptance.

Numeric truth comes only from tests/block/layer1_block_expected.py, which
rebuilds the Engram prefix from tests/attn/engram_expected.py and the pure SWA
Block from tests/block/swa_block_expected.py and joins them at the contracted
Engram-to-Block residual handoff.  Neither ref/layer1_block.py nor a copy of
the composition under test is used as an oracle.

Scope and classification:
    * One real small-shape chain (Engram H=4/D=32/C=3/J=32 joined to Block
      D=32, Q=32, A=2, L=64, G=2, O=32, I=32, E=9) runs at p=1 with
      caller-supplied non-default pre and history.  p=0 covers the first-layer
      one-hot pre; the window-boundary history length is checked by a cheap
      argument probe rather than a second expensive expectation.
    * The public entries are exercised by a controlled wiring probe at the real
      model dimensions with scripted component cores and by a same-core probe
      with the fixed model shapes patched to the small shape.  Neither claims
      full-model numeric acceptance.
    * Wrong stage order, a bypassed Engram residual and a wrong incoming pre
      are fully evaluated and compared with their own independent baselines.
    * The Engram-to-Block Inf/NaN seam is shown by controlled injection at that
      seam; whole-chain reachability of the boundary is not claimed.  A legal
      final Block Inf is passed through without a new finiteness filter.
    * Environment coverage is the shared Python-component boundary only; the
      complete-MXCSR production guarantee is a separate obligation.

Entry points:
    python3 tests/block/test_layer1_block.py
    python3 tests/block/test_layer1_block.py --suite combination
    python3 tests/block/test_layer1_block.py --suite contract
    python3 tests/block/test_layer1_block.py --suite environment
    python3 tests/block/test_layer1_block.py --case <name substring> [--case ...]

``combination`` is the numeric composition plus wiring-fault suite, matching
the accepted block/engram drivers; ``contract`` is precheck, freeze, runtime
and public routing; ``environment`` is the CPython fenv/Decimal boundary.
"""

import argparse
import contextlib
import ctypes
import dataclasses
import decimal
import inspect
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
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import layer1_block_expected as expected  # noqa: E402
import mhc_expected  # noqa: E402
import test_engram as engram_fixtures  # noqa: E402
import test_swa_block as block_fixtures  # noqa: E402
from ref import engram as engram_impl  # noqa: E402
from ref import layer1_block as impl  # noqa: E402

MARKER = "P0046_LAYER1_BLOCK_CASES"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
MODEL_FFN_SHAPE = (2304, 384)
MODEL_ENGRAM = engram_impl._MODEL
TINY = (32, 32, 2, 64, 2, 32)
FFN_TINY = (32, 9)
ENGRAM_TINY = engram_impl._Shape(4, 32, 3, 32, MODEL_ENGRAM.t)
H = 4
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
NAN32 = 0x7FC00001
INCOMING = block_fixtures.INCOMING
INITIAL = block_fixtures.INITIAL


def fp32(value):
    return mhc_expected.fp32(Fraction(value))


def fixture(position=1, shape=TINY, ffn_shape=FFN_TINY, incoming=INCOMING,
            image_token=False):
    """Real small Engram and Block materials joined by the new parameter type."""
    engram_values = engram_fixtures.standard_args(ENGRAM_TINY)
    engram_params = engram_fixtures.params(engram_values)
    block_values = block_fixtures.fixture(
        position, shape, ffn_shape, incoming, image_token)
    params = impl.Layer1BlockParams(engram_params, block_values[4])
    return (engram_values[0], block_values[1], block_values[2], block_values[3],
            params)


_BASELINES = {}


def baseline(position=1, shape=TINY, ffn_shape=FFN_TINY, incoming=INCOMING,
             image_token=False):
    key = (shape, ffn_shape, position, tuple(incoming), image_token)
    if key not in _BASELINES:
        values = fixture(position, shape, ffn_shape, incoming, image_token)
        _BASELINES[key] = (
            values,
            expected.chain(*values, shape=shape, ffn_shape=ffn_shape,
                           engram_shape=ENGRAM_TINY),
        )
    return _BASELINES[key]


def replace_engram(params, **changes):
    return dataclasses.replace(params, engram=dataclasses.replace(
        params.engram, **changes))


def replace_engram_rows(params, **changes):
    return dataclasses.replace(params, engram=dataclasses.replace(
        params.engram, rows=dataclasses.replace(
            params.engram.rows, **changes)))


def replace_block(params, **changes):
    return dataclasses.replace(params, block=dataclasses.replace(
        params.block, **changes))


def replace_attention(params, **changes):
    return dataclasses.replace(params, block=dataclasses.replace(
        params.block, attention=dataclasses.replace(
            params.block.attention, **changes)))


def replace_ffn(params, **changes):
    return dataclasses.replace(params, block=dataclasses.replace(
        params.block, ffn=dataclasses.replace(params.block.ffn, **changes)))


def run_ordinary(values, shape=TINY, ffn_shape=FFN_TINY,
                 engram_shape=ENGRAM_TINY):
    return impl._evaluate(*values, observe=False, shape=shape,
                          ffn_shape=ffn_shape, engram_shape=engram_shape)


def run_trace(values, shape=TINY, ffn_shape=FFN_TINY,
              engram_shape=ENGRAM_TINY):
    return impl._evaluate(*values, observe=True, shape=shape,
                          ffn_shape=ffn_shape, engram_shape=engram_shape)


def assert_bits(test, values, width, label):
    test.assertIs(type(values), tuple, label)
    for index, value in enumerate(values):
        test.assertIs(type(value), int, f"{label}[{index}] type")
        test.assertGreaterEqual(value, 0, f"{label}[{index}] range")
        test.assertLess(value, 1 << width, f"{label}[{index}] range")


def assert_output(test, result, wanted):
    test.assertIsInstance(result, impl.block.SwaBlockOutput)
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
    test.assertIsInstance(trace, impl.Layer1BlockTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(trace)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(trace), "__dataclass_params__").frozen)
    assert_output(test, trace.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), wanted[name], name)
    assert_bits(test, trace.engram_residual_bf16, 16, "engram_residual_bf16")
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
        hidden = TINY[0]
        self.assertEqual(len(ordinary.output_bf16), H * hidden)
        self.assertEqual(len(ordinary.next_pre_bits), H)
        self.assertEqual(len(ordinary.current_kv_bf16), TINY[3])
        self.assertEqual(traced.engram_residual_bf16,
                         wanted["engram_residual_bf16"])
        self.assertEqual(traced.attention_residual_bf16,
                         wanted["attention_output_bf16"])
        self.assertEqual(traced.attention_pre_bits,
                         wanted["attention_next_pre_bits"])
        self.assertNotEqual(traced.engram_residual_bf16, tuple(values[0]))
        self.assertNotEqual(ordinary.output_bf16, tuple(values[0]))
        self.assertNotEqual(ordinary.next_pre_bits, tuple(values[1]))
        self.assertNotEqual(ordinary.next_pre_bits,
                            traced.attention_pre_bits)
        self.assertTrue(is_finite_bf16(traced.engram_residual_bf16))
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

    def test_window_boundary_history_reaches_the_layer(self):
        values = fixture(128)
        self.assertEqual(len(values[3]), 127 * TINY[3])
        seen = {}

        def block_hook(residual, incoming, position, history, params,
                       **options):
            seen.update(position=position, history=tuple(history))
            return impl.block.SwaBlockOutput(
                (0x3F00,) * (H * TINY[0]), (0x3F000000,) * H,
                (0x3F80,) * TINY[3])

        with patch.object(impl.engram, "_evaluate",
                          return_value=(0x3F80,) * (H * TINY[0])), \
                patch.object(impl.block, "_evaluate", side_effect=block_hook):
            impl._evaluate(*values, observe=False, shape=TINY,
                           ffn_shape=FFN_TINY, engram_shape=ENGRAM_TINY)
        self.assertEqual(seen["position"], 128)
        self.assertEqual(seen["history"], tuple(values[3]))
        self.assertEqual(len(seen["history"]), 127 * TINY[3])

    def test_ordinary_and_trace_share_one_numerical_core(self):
        values, wanted = baseline(1)
        calls = {"engram": 0, "block": 0}
        observes = {"engram": [], "block": []}
        real_engram = impl.engram._evaluate
        real_block = impl.block._evaluate

        def engram_core(*arguments, **options):
            calls["engram"] += 1
            observes["engram"].append(options.get("observe"))
            return real_engram(*arguments, **options)

        def block_core(*arguments, **options):
            calls["block"] += 1
            observes["block"].append(options.get("observe"))
            return real_block(*arguments, **options)

        with patch.object(impl.engram, "_evaluate", side_effect=engram_core), \
                patch.object(impl.block, "_evaluate", side_effect=block_core):
            ordinary = run_ordinary(values)
            traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(calls, {"engram": 2, "block": 2})
        self.assertEqual(observes["engram"], [False, False])
        self.assertEqual(observes["block"], [False, True])

    def test_trace_is_frozen_raw_bits(self):
        traced = run_trace(baseline(1)[0])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.engram_residual_bf16 = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.output.next_pre_bits = ()

    def test_private_shapes_are_snapshotted_once(self):
        values, wanted = baseline(1)
        ordinary = impl._evaluate(*values, observe=False, shape=iter(TINY),
                                  ffn_shape=iter(FFN_TINY),
                                  engram_shape=ENGRAM_TINY)
        traced = impl._evaluate(*values, observe=True, shape=iter(TINY),
                                ffn_shape=iter(FFN_TINY),
                                engram_shape=ENGRAM_TINY)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)


class WiringSensitivityTests(unittest.TestCase):
    """Every wrong wiring is fully evaluated and differs from its own baseline."""

    def test_bypassed_engram_residual_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        real = impl.block._evaluate

        def bypass(residual, incoming, position, history, params, **options):
            return real(values[0], incoming, position, history, params, **options)

        with patch.object(impl.block, "_evaluate", side_effect=bypass):
            result = run_ordinary(values)
        wrong = expected.block_stage(
            values[0], values[1], values[2], values[3], values[4].block,
            shape=TINY, ffn_shape=FFN_TINY)
        self.assertEqual(result.output_bf16, wrong["output_bf16"])
        self.assertEqual(result.next_pre_bits, wrong["next_pre_bits"])
        self.assertEqual(result.current_kv_bf16, wrong["current_kv_bf16"])
        self.assertNotEqual(
            (result.output_bf16, result.next_pre_bits, result.current_kv_bf16),
            (correct.output_bf16, correct.next_pre_bits,
             correct.current_kv_bf16))
        self.assertNotEqual(wrong["output_bf16"], wanted["output_bf16"])

    def test_wrong_incoming_pre_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        wrong_pre = tuple(values[1])[::-1]
        self.assertNotEqual(wrong_pre, tuple(values[1]))
        real = impl.block._evaluate

        def wrong(residual, incoming, position, history, params, **options):
            return real(residual, wrong_pre, position, history, params,
                        **options)

        with patch.object(impl.block, "_evaluate", side_effect=wrong):
            result = run_ordinary(values)
        faulty = expected.block_stage(
            wanted["engram_residual_bf16"], wrong_pre, values[2], values[3],
            values[4].block, shape=TINY, ffn_shape=FFN_TINY)
        self.assertEqual(result.output_bf16, faulty["output_bf16"])
        self.assertEqual(result.next_pre_bits, faulty["next_pre_bits"])
        self.assertNotEqual(result.output_bf16, correct.output_bf16)
        self.assertNotEqual(result.next_pre_bits, correct.next_pre_bits)

    def test_reordered_block_before_engram_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        real_engram = impl.engram._evaluate
        real_block = impl.block._evaluate
        first = {}

        def reordered(residual, params, **options):
            first["block"] = real_block(
                values[0], values[1], values[2], values[3], values[4].block,
                observe=False, shape=TINY, ffn_shape=FFN_TINY)
            return real_engram(first["block"].output_bf16, params, **options)

        with patch.object(impl.engram, "_evaluate", side_effect=reordered):
            result = run_ordinary(values)
        faulty = expected.reordered_chain(
            *values, shape=TINY, ffn_shape=FFN_TINY,
            engram_shape=ENGRAM_TINY)
        self.assertEqual(result.output_bf16, faulty["output_bf16"])
        self.assertEqual(result.next_pre_bits, faulty["next_pre_bits"])
        self.assertEqual(result.current_kv_bf16, faulty["current_kv_bf16"])
        self.assertNotEqual(faulty["engram_residual_bf16"],
                            wanted["engram_residual_bf16"])
        self.assertNotEqual(result.output_bf16, correct.output_bf16)

    def test_numeric_stage_order_is_engram_then_block(self):
        values, wanted = baseline(1)
        order = []

        def engram_hook(*arguments, **options):
            order.append(("engram", options.get("observe")))
            return (0x3F80,) * (H * TINY[0])

        def block_hook(residual, incoming, position, history, params,
                       *, observe, shape, ffn_shape):
            order.append(("block", observe))
            output = impl.block.SwaBlockOutput(
                (0x3F00,) * (H * TINY[0]), (0x3F000000,) * H,
                (0x3F80,) * TINY[3])
            if observe:
                return impl.block.SwaBlockTrace(
                    output, (0x3F10,) * (H * TINY[0]), (0x3F200000,) * H)
            return output

        with patch.object(impl.engram, "_evaluate", side_effect=engram_hook), \
                patch.object(impl.block, "_evaluate", side_effect=block_hook):
            run_ordinary(values)
            run_trace(values)
        self.assertEqual(order, [("engram", False), ("block", False),
                                 ("engram", False), ("block", True)])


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
            patch.object(impl.engram, "_evaluate",
                         side_effect=NumericCallBeforePrecheck("engram")),
            patch.object(impl.block, "_evaluate",
                         side_effect=NumericCallBeforePrecheck("block")),
        ]

    def call_disabled(self, values, error, shape=TINY, ffn_shape=FFN_TINY,
                      engram_shape=ENGRAM_TINY):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        impl._evaluate(*values, observe=observe, shape=shape,
                                       ffn_shape=ffn_shape,
                                       engram_shape=engram_shape)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_metadata_union_precedes_payload_snapshots(self):
        values = fixture(1)
        residual, incoming, position, history, params = values
        trap = ExplodingPayload(len(residual))
        hc_attention = params.block.attention.hc_params
        hc_ffn = params.block.ffn.hc_params
        cases = (
            ("history-length", trap, history[:-1], params),
            ("sink-length", trap, history,
             replace_attention(params, sink_bits=(
                 params.block.attention.sink_bits[:-1]))),
            ("attention-hc-dim", trap, history, replace_attention(
                params, hc_params=block_fixtures.forged_hc(
                    type(hc_attention), TINY[0] * 2, hc_attention.fn_bits,
                    hc_attention.scale_bits, hc_attention.base_bits))),
            ("ffn-hc-dim", trap, history, replace_ffn(
                params, hc_params=block_fixtures.forged_hc(
                    type(hc_ffn), TINY[0] * 2, hc_ffn.fn_bits,
                    hc_ffn.scale_bits, hc_ffn.base_bits))),
            ("gate-width", trap, history, replace_ffn(
                params, gate=dataclasses.replace(
                    params.block.ffn.gate, k=TINY[0] * 2))),
            ("engram-hash-length", trap, history, replace_engram_rows(
                params, hash_ids=params.engram.rows.hash_ids[:-1])),
            ("engram-q-length", trap, history, replace_engram(
                params, q_weight_bf16=params.engram.q_weight_bf16[:-1])),
            ("engram-wkv-shape", trap, history, replace_engram(
                params, wkv=dataclasses.replace(
                    params.engram.wkv, n=params.engram.wkv.n + 32))),
        )
        for label, payload, rows, broken in cases:
            with self.subTest(case=label):
                self.call_disabled((payload, incoming, position, rows, broken),
                                   ValueError)
        with self.subTest(case="cross-shape-before-payload"):
            self.call_disabled(
                (trap, incoming, position, history, params), ValueError,
                engram_shape=engram_impl._Shape(4, TINY[0] * 2, 3, 32,
                                                MODEL_ENGRAM.t))
        with self.subTest(case="valid-payload-reaches-snapshot"):
            with self.assertRaises(PayloadAccessBeforeMetadataError):
                impl._evaluate(trap, incoming, position, history, params,
                               shape=TINY, ffn_shape=FFN_TINY,
                               engram_shape=ENGRAM_TINY)

    def test_material_content_checks_precede_every_numeric_call(self):
        values, wanted = baseline(1)
        residual, incoming, position, history, params = values
        selected = set(wanted["moe_indices"])
        unselected = next(index for index in range(len(params.block.ffn.experts))
                          if index not in selected)
        expert = params.block.ffn.experts[unselected]
        broken_experts = list(params.block.ffn.experts)
        broken_experts[unselected] = dataclasses.replace(
            expert, w2=dataclasses.replace(
                expert.w2, scale_b=expert.w2.scale_b[:-1] + (0xFF,)))
        unselected_params = replace_ffn(params, experts=tuple(broken_experts))
        bias_vl = params.block.ffn.bias_vl_bits
        self.assertIsNotNone(bias_vl)
        cases = (
            ("residual-nonfinite", (residual[:-1] + (INF16,), incoming,
                                    position, history, params)),
            ("incoming-nonfinite", (residual, incoming[:-1] + (INF32,),
                                    position, history, params)),
            ("history-nonfinite", (residual, incoming, position,
                                   history[:-1] + (INF16,), params)),
            ("rows-nan", (residual, incoming, position, history,
                          replace_engram_rows(
                              params, w_codes=(
                                  params.engram.rows.w_codes[:-1] + (0x7F,))))),
            ("scales-nan", (residual, incoming, position, history,
                            replace_engram_rows(
                                params, scales=(
                                    params.engram.rows.scales[:-1] + (0xFF,))))),
            ("hash-limit", (residual, incoming, position, history,
                            replace_engram_rows(
                                params, hash_ids=(
                                    params.engram.rows.hash_ids[:-1]
                                    + (MODEL_ENGRAM.t,))))),
            ("q-nonfinite", (residual, incoming, position, history,
                             replace_engram(
                                 params, q_weight_bf16=(
                                     params.engram.q_weight_bf16[:-1]
                                     + (NAN16,))))),
            ("wkv-nan", (residual, incoming, position, history,
                         replace_engram(
                             params, wkv=dataclasses.replace(
                                 params.engram.wkv,
                                 w_codes=(params.engram.wkv.w_codes[:-1]
                                          + (0x7F,)))))),
            ("attention-nan", (residual, incoming, position, history,
                               replace_attention(
                                   params, wq_b=dataclasses.replace(
                                       params.block.attention.wq_b,
                                       w_codes=(params.block.attention.wq_b.
                                                w_codes[:-1] + (0x7F,)))))),
            ("unselected-expert", (residual, incoming, position, history,
                                   unselected_params)),
            ("unused-vision-bias", (residual, incoming, position, history,
                                    replace_ffn(
                                        params, image_token=False,
                                        bias_vl_bits=(
                                            bias_vl[:-1] + (INF32,))))),
            ("text-token-required", (residual, incoming, position, history,
                                     replace_ffn(params, image_token=True))),
        )
        for label, broken in cases:
            with self.subTest(case=label):
                self.call_disabled(broken, ValueError)

    def test_types_lengths_and_cross_shapes_precede_numeric(self):
        values = fixture(1)
        residual, incoming, position, history, params = values
        rows = params.engram.rows
        cases = (
            ("params-type", (residual, incoming, position, history, object()),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("params-block-type", (residual, incoming, position, history,
                                   impl.Layer1BlockParams(
                                       params.engram, object())),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("params-engram-type", (residual, incoming, position, history,
                                    impl.Layer1BlockParams(
                                        object(), params.block)),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("position-bool", (residual, incoming, True, history, params),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("position-negative", (residual, incoming, -1, history, params),
             ValueError, TINY, FFN_TINY, ENGRAM_TINY),
            ("position-limit", (residual, incoming, 1 << 20, history, params),
             ValueError, TINY, FFN_TINY, ENGRAM_TINY),
            ("residual-type", (object(), incoming, position, history, params),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("residual-length", (residual[:-1], incoming, position, history,
                                 params), ValueError, TINY, FFN_TINY,
             ENGRAM_TINY),
            ("residual-bool", (residual[:-1] + (True,), incoming, position,
                               history, params), TypeError, TINY, FFN_TINY,
             ENGRAM_TINY),
            ("residual-width", (residual[:-1] + (1 << 16,), incoming, position,
                                history, params), ValueError, TINY, FFN_TINY,
             ENGRAM_TINY),
            ("incoming-length", (residual, incoming[:-1], position, history,
                                 params), ValueError, TINY, FFN_TINY,
             ENGRAM_TINY),
            ("incoming-bool", (residual, incoming[:-1] + (True,), position,
                               history, params), TypeError, TINY, FFN_TINY,
             ENGRAM_TINY),
            ("history-type", (residual, incoming, position, object(), params),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("hash-bool", (residual, incoming, position, history,
                           replace_engram_rows(
                               params, hash_ids=rows.hash_ids[:-1] + (True,))),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("hash-negative", (residual, incoming, position, history,
                               replace_engram_rows(
                                   params,
                                   hash_ids=rows.hash_ids[:-1] + (-1,))),
             ValueError, TINY, FFN_TINY, ENGRAM_TINY),
            ("codes-width", (residual, incoming, position, history,
                             replace_engram_rows(
                                 params,
                                 w_codes=rows.w_codes[:-1] + (256,))),
             ValueError, TINY, FFN_TINY, ENGRAM_TINY),
            ("ffn-image-bool", (residual, incoming, position, history,
                                replace_ffn(params, image_token=1)),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("ffn-bias-length", (residual, incoming, position, history,
                                 replace_ffn(
                                     params, bias_bits=(
                                         params.block.ffn.bias_bits[:-1]))),
             ValueError, TINY, FFN_TINY, ENGRAM_TINY),
            ("ffn-gate-type", (residual, incoming, position, history,
                               replace_ffn(params, gate=object())),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("ffn-expert-type", (residual, incoming, position, history,
                                 replace_ffn(
                                     params, experts=(
                                         object(),)
                                     + params.block.ffn.experts[1:])),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("attention-hc-type", (residual, incoming, position, history,
                                   replace_attention(params, hc_params=object())),
             TypeError, TINY, FFN_TINY, ENGRAM_TINY),
            ("attention-norm-length", (residual, incoming, position, history,
                                       replace_attention(
                                           params, norm_weight_bf16=(
                                               params.block.attention.
                                               norm_weight_bf16[:-1]))),
             ValueError, TINY, FFN_TINY, ENGRAM_TINY),
            ("short-shape", (residual, incoming, position, history, params),
             ValueError, TINY[:-1], FFN_TINY, ENGRAM_TINY),
            ("long-shape", (residual, incoming, position, history, params),
             ValueError, TINY + (1,), FFN_TINY, ENGRAM_TINY),
            ("bool-shape", (residual, incoming, position, history, params),
             TypeError, (True,) + TINY[1:], FFN_TINY, ENGRAM_TINY),
            ("group-mismatch", (residual, incoming, position, history, params),
             ValueError, TINY[:4] + (3, TINY[5]), FFN_TINY, ENGRAM_TINY),
            ("short-ffn", (residual, incoming, position, history, params),
             ValueError, TINY, FFN_TINY[:-1], ENGRAM_TINY),
            ("ffn-intermediate", (residual, incoming, position, history,
                                  params), ValueError, TINY,
             (TINY[0] + 1, FFN_TINY[1]), ENGRAM_TINY),
            ("ffn-experts", (residual, incoming, position, history, params),
             ValueError, TINY, (TINY[0], 5), ENGRAM_TINY),
            ("engram-h-not-model", (residual, incoming, position, history,
                                    params), ValueError, TINY, FFN_TINY,
             engram_impl._Shape(2, TINY[0], 3, 32, MODEL_ENGRAM.t)),
            ("engram-d-mismatch", (residual, incoming, position, history,
                                   params), ValueError, TINY, FFN_TINY,
             engram_impl._Shape(4, TINY[0] * 2, 3, 32, MODEL_ENGRAM.t)),
            ("engram-d-zero", (residual, incoming, position, history, params),
             ValueError, TINY, FFN_TINY,
             engram_impl._Shape(4, 0, 3, 32, MODEL_ENGRAM.t)),
            ("engram-j-not-multiple", (residual, incoming, position, history,
                                       params), ValueError, TINY, FFN_TINY,
             engram_impl._Shape(4, 32, 3, 48, MODEL_ENGRAM.t)),
            ("engram-bool-h", (residual, incoming, position, history, params),
             TypeError, TINY, FFN_TINY,
             engram_impl._Shape(True, 32, 3, 32, MODEL_ENGRAM.t)),
            ("engram-tuple", (residual, incoming, position, history, params),
             TypeError, TINY, FFN_TINY,
             (4, 32, 3, 32, MODEL_ENGRAM.t)),
        )
        for label, broken, error, shape, ffn_shape, engram_shape in cases:
            with self.subTest(case=label):
                self.call_disabled(broken, error, shape, ffn_shape,
                                   engram_shape)

    def test_private_shape_validation_precedes_numeric(self):
        values = fixture(1)
        cases = (
            ("short-attention", TINY[:-1], FFN_TINY, ENGRAM_TINY, ValueError),
            ("long-attention", TINY + (1,), FFN_TINY, ENGRAM_TINY, ValueError),
            ("bool-dim", (True,) + TINY[1:], FFN_TINY, ENGRAM_TINY, TypeError),
            ("short-ffn", TINY, FFN_TINY[:-1], ENGRAM_TINY, ValueError),
            ("ffn-intermediate", TINY, (TINY[0] + 1, FFN_TINY[1]),
             ENGRAM_TINY, ValueError),
            ("engram-h", TINY, FFN_TINY,
             engram_impl._Shape(2, 32, 3, 32, MODEL_ENGRAM.t), ValueError),
            ("engram-d", TINY, FFN_TINY,
             engram_impl._Shape(4, 64, 3, 32, MODEL_ENGRAM.t), ValueError),
            ("engram-d-limit", TINY, FFN_TINY,
             engram_impl._Shape(4, (1 << 24) + 32, 3, 32, MODEL_ENGRAM.t),
             ValueError),
            ("engram-tuple", TINY, FFN_TINY,
             (4, 32, 3, 32, MODEL_ENGRAM.t), TypeError),
            ("non-iterable-shape", 32, FFN_TINY, ENGRAM_TINY, TypeError),
        )
        for label, shape, ffn_shape, engram_shape, error in cases:
            with self.subTest(case=label):
                self.call_disabled(values, error, shape, ffn_shape,
                                   engram_shape)

    def test_full_snapshots_are_frozen_against_caller_mutation(self):
        _values, wanted = baseline(1)
        for entry, assert_result in ((run_ordinary, assert_output),
                                     (run_trace, assert_trace)):
            with self.subTest(entry=entry.__name__):
                values, sources = mutable_values()
                before = tuple(tuple(source) for source in sources)
                real = impl.engram._evaluate
                fired = [False]

                def mutate_then_run(*arguments, **options):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real(*arguments, **options)

                with patch.object(impl.engram, "_evaluate",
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
        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                mutable, sources = mutable_values()
                before = tuple(tuple(source) for source in sources)
                if outcome == "success":
                    run_ordinary(mutable)
                elif outcome == "parameter":
                    broken = list(mutable)
                    broken[4] = replace_ffn(mutable[4], image_token=True)
                    with self.assertRaises(ValueError):
                        run_ordinary(tuple(broken))
                else:
                    with patch.object(impl.engram, "_evaluate",
                                      side_effect=ArithmeticError("injected")):
                        with self.assertRaises(ArithmeticError):
                            run_ordinary(mutable)
                self.assertEqual(
                    tuple(tuple(source) for source in sources), before)


def mutable_values():
    """Build the small real materials with every borrowed sequence mutable."""
    block_values, block_sources = block_fixtures.mutable_values()
    ffn = dataclasses.replace(block_values[4].ffn, image_token=False)
    block_params = dataclasses.replace(block_values[4], ffn=ffn)
    engram_values, engram_sources = \
        engram_fixtures.PrecheckAndSnapshotTests.mutable_values(
            engram_fixtures.standard_args(ENGRAM_TINY))
    engram_params = engram_fixtures.params(engram_values)
    params = impl.Layer1BlockParams(engram_params, block_params)
    values = (engram_values[0], block_values[1], block_values[2],
              block_values[3], params)
    return values, engram_sources + block_sources


def subnormal_values():
    """Engram rows at 2^-127 amplified into a normal value by the wkv scale."""
    shape = ENGRAM_TINY
    rows = shape.c * shape.j
    n, k = (shape.h + 1) * shape.d, rows
    wkv = engram_impl.FP8Matrix(
        n, k, (0x7E,) * (n * k),
        (0xFE,) * ((n // 32) * (k // 32)))
    standard = engram_fixtures.standard_args(shape)
    engram_params = engram_impl.EngramParams(
        engram_impl.EngramRows(
            tuple(range(shape.c)), (0x38,) * rows,
            (0x00,) * (shape.c * (shape.j // 32))),
        wkv, standard[5], standard[6])
    block_values = block_fixtures.fixture(1, TINY, FFN_TINY, INCOMING, False)
    params = impl.Layer1BlockParams(engram_params, block_values[4])
    return (standard[0], block_values[1], block_values[2], block_values[3],
            params)


class RuntimeBoundaryTests(unittest.TestCase):
    def test_engram_nonfinite_seam_fails_before_block_without_trace(self):
        values = fixture(1)
        for label, bad in (("inf", INF16), ("nan", NAN16)):
            for observe in (False, True):
                with self.subTest(value=label, observe=observe), \
                        patch.object(impl.engram, "_evaluate",
                                     return_value=(bad,) * (H * TINY[0])), \
                        patch.object(impl.block, "_evaluate",
                                     side_effect=AssertionError(
                                         "block ran on a nonfinite seam")), \
                        patch.object(
                            impl, "Layer1BlockTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError):
                        impl._evaluate(*values, observe=observe, shape=TINY,
                                       ffn_shape=FFN_TINY,
                                       engram_shape=ENGRAM_TINY)

    def test_final_block_infinity_is_not_filtered_again(self):
        values = fixture(1)
        seam = (0x3F80,) * (H * TINY[0])
        final = impl.block.SwaBlockOutput(
            (INF16,) * (H * TINY[0]), (0x3F400000,) * H,
            (0x3F80,) * TINY[3])
        traced_result = impl.block.SwaBlockTrace(
            final, (0x3F10,) * (H * TINY[0]), (0x3F200000,) * H)

        def block_hook(*arguments, observe, **options):
            return traced_result if observe else final

        with patch.object(impl.engram, "_evaluate", return_value=seam), \
                patch.object(impl.block, "_evaluate", side_effect=block_hook):
            ordinary = impl._evaluate(*values, observe=False, shape=TINY,
                                      ffn_shape=FFN_TINY,
                                      engram_shape=ENGRAM_TINY)
            traced = impl._evaluate(*values, observe=True, shape=TINY,
                                    ffn_shape=FFN_TINY,
                                    engram_shape=ENGRAM_TINY)
        self.assertEqual(ordinary, final)
        self.assertEqual(traced.output, final)
        self.assertEqual(traced.engram_residual_bf16, seam)
        self.assertEqual(traced.attention_residual_bf16,
                         traced_result.attention_residual_bf16)
        self.assertEqual(traced.attention_pre_bits,
                         traced_result.attention_pre_bits)

    def test_upstream_certification_and_core_failures_propagate(self):
        values = fixture(1)
        targets = (
            ("engram-rsqrt", impl.engram, "_rsqrt_fp32_bits"),
            ("engram-sigmoid", impl.engram, "_sigmoid_fp32_bits"),
            ("engram-sqrt", impl.engram, "_sqrt_fp32_bits"),
            ("block-sublayer", impl.block.sublayer, "_evaluate"),
            ("block-core", impl.block, "_evaluate"),
        )
        for label, module, name in targets:
            error = ArithmeticError(f"{label} exhausted")
            for observe in (False, True):
                with self.subTest(stage=label, observe=observe), \
                        patch.object(module, name, side_effect=error), \
                        patch.object(
                            impl, "Layer1BlockTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ArithmeticError) as caught:
                        impl._evaluate(*values, observe=observe, shape=TINY,
                                       ffn_shape=FFN_TINY,
                                       engram_shape=ENGRAM_TINY)
                    self.assertIs(caught.exception, error)

    def test_rejection_and_late_failure_publish_no_trace(self):
        values = fixture(1)
        broken = list(values)
        broken[4] = replace_ffn(values[4], image_token=True)
        for label, call, error in (
            ("reject", lambda: impl._evaluate(
                *broken, observe=True, shape=TINY, ffn_shape=FFN_TINY,
                engram_shape=ENGRAM_TINY), ValueError),
            ("engram", lambda: run_trace(values), ArithmeticError),
            ("block", lambda: run_trace(values), ArithmeticError),
        ):
            with self.subTest(stage=label), patch.object(
                    impl, "Layer1BlockTrace",
                    side_effect=PartialResultPublished("trace")):
                if label == "reject":
                    with self.assertRaises(error):
                        call()
                else:
                    target = (impl.engram if label == "engram" else impl.block)
                    with patch.object(target, "_evaluate",
                                      side_effect=error("injected")):
                        with self.assertRaises(error):
                            call()


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl.block._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl.block._MODEL_FFN_SHAPE, MODEL_FFN_SHAPE)
        self.assertEqual(impl.engram._MODEL,
                         engram_impl._Shape(4, 5120, 24, 256, 384_006_168))
        self.assertEqual(MODEL_ENGRAM.d, MODEL_SHAPE[0])

    def test_public_signatures_have_no_shape_knobs(self):
        names = ["residual_bf16", "incoming_pre_bits", "position",
                 "history_bf16", "params"]
        self.assertEqual(list(inspect.signature(impl.layer1_block).parameters),
                         names)
        self.assertEqual(
            list(inspect.signature(impl.trace_layer1_block).parameters),
            names)

    def test_public_wrappers_select_real_shapes_and_core(self):
        sentinel = object()
        values = tuple(object() for _ in range(5))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.layer1_block(*values), sentinel)
            self.assertEqual(core.call_args.kwargs, {
                "observe": False, "shape": MODEL_SHAPE,
                "ffn_shape": MODEL_FFN_SHAPE, "engram_shape": MODEL_ENGRAM})
            core.reset_mock()
            self.assertIs(impl.trace_layer1_block(*values), sentinel)
            self.assertEqual(core.call_args.kwargs, {
                "observe": True, "shape": MODEL_SHAPE,
                "ffn_shape": MODEL_FFN_SHAPE, "engram_shape": MODEL_ENGRAM})

    def test_public_same_core_probe_at_patched_small_shapes(self):
        values, wanted = baseline(1)
        with patch.object(impl.block, "_MODEL_SHAPE", TINY), \
                patch.object(impl.block, "_MODEL_FFN_SHAPE", FFN_TINY), \
                patch.object(impl.engram, "_MODEL", ENGRAM_TINY):
            ordinary = impl.layer1_block(*values)
            traced = impl.trace_layer1_block(*values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)

    def test_full_model_controlled_wiring_probe_with_real_dimensions(self):
        """Script component boundaries at the real dimensions; no parity claim."""
        small = fixture(1)
        small_attention, _ = impl.block._snapshot_attention(
            small[4].block.attention, small[0], small[1], small[2], small[3],
            shape=TINY)
        small_ffn = impl.block._snapshot_ffn(
            small[4].block.ffn, hidden=TINY[0], ffn_shape=FFN_TINY)
        hidden, _q, _a, head_dim, _g, _r = MODEL_SHAPE
        engram_out = (0x3F11,) * (H * hidden)
        prep_residual = (0x3F21,) * (H * hidden)
        prep_hash = tuple(range(MODEL_ENGRAM.c))
        prep_codes = (0x00,) * (MODEL_ENGRAM.c * MODEL_ENGRAM.j)
        prep_scales = (0x7F,) * (MODEL_ENGRAM.c * (MODEL_ENGRAM.j // 32))
        prep_q = (0x3F80,) * (H * hidden)
        prep_k = (0x3E80,) * (H * hidden)
        prep_wkv = SimpleNamespace(
            n=(H + 1) * MODEL_ENGRAM.d,
            k=MODEL_ENGRAM.c * MODEL_ENGRAM.j)
        final = impl.block.SwaBlockOutput(
            (0x3F31,) * (H * hidden), (0x3F400000,) * H,
            (0x3E81,) * head_dim)
        seam_residual = (0x3F12,) * (H * hidden)
        seam_pre = (0x3F200000,) * H
        trace_result = impl.block.SwaBlockTrace(
            final, seam_residual, seam_pre)

        for position in (0, 200):
            history = (0x3E41,) * (min(position, 127) * head_dim)
            residual = (0x3F21,) * (H * hidden)
            inputs = (residual, tuple(INCOMING), position, history)
            values = (*inputs, small[4])
            for entry, observe in ((impl.layer1_block, False),
                                   (impl.trace_layer1_block, True)):
                with self.subTest(position=position, entry=entry.__name__):
                    seen = {}

                    def engram_prepare(residual_bf16, params, *, shape):
                        self.assertIs(residual_bf16, residual)
                        self.assertIs(params, small[4].engram)
                        self.assertEqual(shape, MODEL_ENGRAM)
                        return (MODEL_ENGRAM, prep_hash, prep_codes,
                                prep_scales, prep_wkv, prep_residual, prep_q,
                                prep_k)

                    def attention_metadata(params, residuals, incoming,
                                           pos, histories, *, shape):
                        self.assertIs(params, small[4].block.attention)
                        self.assertEqual((residuals, incoming, pos, histories),
                                         inputs)
                        self.assertEqual(shape, MODEL_SHAPE)

                    def ffn_metadata(params, *, hidden, ffn_shape):
                        self.assertIs(params, small[4].block.ffn)
                        self.assertEqual(hidden, MODEL_SHAPE[0])
                        self.assertEqual(ffn_shape, MODEL_FFN_SHAPE)

                    def snapshot_attention(params, residuals, incoming, pos,
                                           histories, *, shape):
                        self.assertIs(params, small[4].block.attention)
                        self.assertIs(residuals, prep_residual)
                        self.assertEqual((incoming, pos, histories),
                                         inputs[1:])
                        self.assertEqual(shape, MODEL_SHAPE)
                        return (small_attention,
                                (residuals, incoming, pos, histories))

                    def snapshot_ffn(params, *, hidden, ffn_shape):
                        self.assertIs(params, small[4].block.ffn)
                        self.assertEqual(hidden, MODEL_SHAPE[0])
                        self.assertEqual(ffn_shape, MODEL_FFN_SHAPE)
                        return small_ffn

                    def engram_evaluate(residual_bf16, params, *, shape,
                                        observe):
                        self.assertIs(residual_bf16, prep_residual)
                        self.assertIsInstance(params, engram_impl.EngramParams)
                        self.assertEqual(tuple(params.rows.hash_ids), prep_hash)
                        self.assertEqual(tuple(params.rows.w_codes),
                                         prep_codes)
                        self.assertEqual(tuple(params.rows.scales),
                                         prep_scales)
                        self.assertIs(params.wkv, prep_wkv)
                        self.assertIs(params.q_weight_bf16, prep_q)
                        self.assertIs(params.k_weight_bf16, prep_k)
                        self.assertEqual(shape, MODEL_ENGRAM)
                        self.assertIs(observe, False)
                        seen["engram"] = True
                        return engram_out

                    def block_evaluate(residual_bf16, incoming, pos, histories,
                                       params, *, observe, shape, ffn_shape):
                        self.assertEqual(residual_bf16, engram_out)
                        self.assertEqual((incoming, pos, histories),
                                         inputs[1:])
                        self.assertIsInstance(
                            params, impl.block.SwaBlockParams)
                        self.assertIs(params.attention, small_attention)
                        self.assertIs(params.ffn, small_ffn)
                        self.assertEqual(shape, MODEL_SHAPE)
                        self.assertEqual(ffn_shape, MODEL_FFN_SHAPE)
                        self.assertIs(observe, entry is impl.trace_layer1_block)
                        seen["block"] = True
                        return trace_result if observe else final

                    with patch.object(impl.engram, "_prepare",
                                      side_effect=engram_prepare), \
                            patch.object(impl.block, "_attention_metadata",
                                         side_effect=attention_metadata), \
                            patch.object(impl.block, "_ffn_metadata",
                                         side_effect=ffn_metadata), \
                            patch.object(impl.block, "_snapshot_attention",
                                         side_effect=snapshot_attention), \
                            patch.object(impl.block, "_snapshot_ffn",
                                         side_effect=snapshot_ffn), \
                            patch.object(impl.engram, "_evaluate",
                                         side_effect=engram_evaluate), \
                            patch.object(impl.block, "_evaluate",
                                         side_effect=block_evaluate):
                        result = entry(*values)
                    self.assertEqual(seen, {"engram": True, "block": True})
                    if observe:
                        self.assertEqual(result.output, final)
                        self.assertEqual(result.engram_residual_bf16,
                                         engram_out)
                        self.assertEqual(result.attention_residual_bf16,
                                         seam_residual)
                        self.assertEqual(result.attention_pre_bits, seam_pre)
                    else:
                        self.assertEqual(result, final)
        self.assertEqual(len(engram_out), H * hidden)
        self.assertEqual(len(prep_residual), H * hidden)
        self.assertEqual(MODEL_SHAPE[0], MODEL_ENGRAM.d)


class EnvironmentTests(unittest.TestCase):
    """Shared Python-component boundary; complete-MXCSR is not claimed."""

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

    @staticmethod
    def library():
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(EnvironmentTests.Fenv),)
            function.restype = ctypes.c_int
        return library

    @staticmethod
    def set_mode(library, saved, rounding, denormals, sticky):
        setting = EnvironmentTests.Fenv.from_buffer_copy(bytes(saved))
        setting.mxcsr = 0x1F80 | rounding | denormals | sticky
        setting.control = ((setting.control & ~0xC00)
                           | ((rounding >> 3) & 0xC00) | 0x3F)
        setting.status = (setting.status & ~0x3F) | sticky
        if library.fesetenv(ctypes.byref(setting)):
            raise RuntimeError("failed to set the test environment")
        return setting

    def test_rounding_denormals_sticky_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))
        library = self.library()
        success, wanted = baseline(1)
        broken = list(success)
        broken[4] = replace_ffn(success[4], image_token=True)
        reject = tuple(broken)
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
                modes = [
                    (rounding, denormals, sticky)
                    for rounding in (0x0000, 0x2000, 0x4000, 0x6000)
                    for denormals in (0x0000, 0x8040)
                    for sticky in (0, 0x3F)
                ]
                modes.extend(((0x0000, 0x0040, 0), (0x0000, 0x8000, 0)))
                for rounding, denormals, sticky in modes:
                    detail = (rounding, denormals, sticky)
                    setting = self.set_mode(
                        library, saved, rounding, denormals, sticky)
                    before = self.Fenv()
                    library.fegetenv(ctypes.byref(before))
                    decimal_before = self.decimal_state(context)
                    try:
                        ordinary = run_ordinary(success)
                        outcome = ("ok", ordinary)
                    except Exception as error:  # noqa: BLE001
                        outcome = (type(error).__name__, None)
                    representative = (
                        rounding == 0
                        and denormals in (0x0000, 0x8040)
                        and sticky == 0)
                    if representative:
                        try:
                            traced = run_trace(success)
                            trace_outcome = ("ok", traced)
                        except Exception as error:  # noqa: BLE001
                            trace_outcome = (type(error).__name__, None)
                    after = self.Fenv()
                    library.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F,
                            after.control) != (
                            before.mxcsr & ~0x3F, before.control):
                        failures.append((*detail, "control changed"))
                    if (after.mxcsr & sticky) != sticky or \
                            (after.status & sticky) != sticky:
                        failures.append((*detail, "sticky cleared"))
                    if self.decimal_state(context) != decimal_before:
                        failures.append((*detail, "Decimal changed"))
                    if outcome[0] != "ok":
                        failures.append((*detail, outcome))
                        continue
                    try:
                        assert_output(self, outcome[1], wanted)
                    except AssertionError as error:
                        failures.append((*detail, str(error)))
                    if representative:
                        if trace_outcome[0] != "ok":
                            failures.append((*detail, trace_outcome))
                        else:
                            try:
                                assert_trace(self, trace_outcome[1],
                                             wanted)
                            except AssertionError as error:
                                failures.append((*detail, str(error)))

                # One rejection and one runtime representative under DAZ+FTZ.
                setting = self.set_mode(library, saved, 0, 0x8040, 0x3F)
                for label in ("reject", "runtime"):
                    before = self.Fenv()
                    library.fegetenv(ctypes.byref(before))
                    decimal_before = self.decimal_state(context)
                    if label == "reject":
                        with self.assertRaises(ValueError):
                            run_ordinary(reject)
                    else:
                        with patch.object(
                                impl.engram, "_evaluate",
                                return_value=(INF16,) * (H * TINY[0])):
                            with self.assertRaises(ValueError):
                                run_ordinary(success)
                    after = self.Fenv()
                    library.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F,
                            after.control) != (setting.mxcsr & ~0x3F,
                                               setting.control):
                        failures.append((label, "control changed"))
                    if (after.mxcsr & 0x3F) != 0x3F or \
                            (after.status & 0x3F) != 0x3F:
                        failures.append((label, "sticky cleared"))
                    if self.decimal_state(context) != decimal_before:
                        failures.append((label, "Decimal changed"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))

    def test_engram_subnormal_rows_are_stable_under_daz_and_ftz(self):
        values = subnormal_values()
        wanted = expected.chain(*values, shape=TINY, ffn_shape=FFN_TINY,
                                engram_shape=ENGRAM_TINY)
        self.assertNotEqual(wanted["engram_residual_bf16"], tuple(values[0]))
        library = self.library()
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for denormals in (0x0000, 0x8040):
                detail = (denormals,)
                setting = self.set_mode(library, saved, 0, denormals, 0)
                try:
                    result = run_ordinary(values)
                except Exception as error:  # noqa: BLE001
                    failures.append((*detail, type(error).__name__))
                    continue
                after = self.Fenv()
                library.fegetenv(ctypes.byref(after))
                if (after.mxcsr & ~0x3F,
                        after.control) != (setting.mxcsr & ~0x3F,
                                           setting.control):
                    failures.append((*detail, "control changed"))
                try:
                    assert_output(self, result, wanted)
                except AssertionError as error:
                    failures.append((*detail, str(error)))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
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

    def test_repeated_case_filters_are_unions(self):
        code, output, _ = self.invoke(
            ["--suite", "contract", "--case", "test_model_constants",
             "--case", "test_public_wrappers_select_real_shapes"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 2", output)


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
        description="P0046 layer.1 composition Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0046 skip control")
                raise RuntimeError("P0046 error control")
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
