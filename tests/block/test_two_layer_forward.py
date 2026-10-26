#!/usr/bin/env python3
"""P0047 directed Python test for the fixed layer.0 -> layer.1 composition.

Numeric truth comes only from tests/block/two_layer_forward_expected.py, which
joins the accepted P0044 and P0046 independent expectations at the two
cross-layer seams.  Neither ref/two_layer_forward.py nor a copy of the
composition under test is used as an oracle.

Scope and classification:
    * One real small-shape chain (D=32, Q=32, A=2, L=64, G=2, O=32, I=32,
      E=9, Engram H=4/D=32/C=3/J=32) runs at p=1 with caller-supplied
      non-default pre, distinguishable layer parameters and histories.  p=0
      covers the first-layer one-hot pre.
    * The public entries are exercised by a controlled wiring probe at the real
      dimension constants and by a same-core probe with the model shapes patched
      to the small shape.  Neither performs or claims full-model numeric parity.
    * p=127/128 history boundaries and the cross-layer seam are checked with
      scripted component cores, not a second expensive expectation.
    * Wrong residual/pre/history/parameter wiring is fully evaluated and
      compared with its own independent wrong expectation.
    * Environment coverage is the shared Python-component boundary, sampled at
      a few controlled MXCSR modes; complete-MXCSR production evidence is a
      separate obligation of P0047.

Entry points:
    python3 tests/block/test_two_layer_forward.py
    python3 tests/block/test_two_layer_forward.py --suite combination
    python3 tests/block/test_two_layer_forward.py --suite contract
    python3 tests/block/test_two_layer_forward.py --suite environment
    python3 tests/block/test_two_layer_forward.py --case <name> [--case ...]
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
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import test_engram as engram_fixtures  # noqa: E402
import test_layer1_block as layer1_fixtures  # noqa: E402
import test_swa_block as block_fixtures  # noqa: E402
import test_swa_sublayer as sublayer_fixtures  # noqa: E402
import two_layer_forward_expected as expected  # noqa: E402
from ref import engram as engram_impl  # noqa: E402
from ref import layer1_block as layer1_impl  # noqa: E402
from ref import swa_block as block_impl  # noqa: E402
from ref import two_layer_forward as impl  # noqa: E402

MARKER = "P0047_TWO_LAYER_FORWARD_CASES"
MODEL_SHAPE = block_impl._MODEL_SHAPE
MODEL_FFN_SHAPE = block_impl._MODEL_FFN_SHAPE
MODEL_ENGRAM = engram_impl._MODEL
TINY = (32, 32, 2, 64, 2, 32)
FFN_TINY = (32, 9)
ENGRAM_TINY = engram_impl._Shape(4, 32, 3, 32, MODEL_ENGRAM.t)
H = 4
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
INCOMING = block_fixtures.INCOMING
INITIAL = block_fixtures.INITIAL


def _result_class(primary, alias):
    for name in (primary, alias):
        if hasattr(impl, name):
            return name, getattr(impl, name)
    raise AttributeError(f"ref.two_layer_forward exposes neither {primary} nor {alias}")


OUTPUT_NAME, OUTPUT = _result_class("TwoLayerForwardOutput", "Output")
TRACE_NAME, TRACE = _result_class("TwoLayerForwardTrace", "Trace")


def history_variant(position, head_dim, salt=3):
    """Distinct finite layer.1 history of the same contracted length."""
    rows = min(position, sublayer_fixtures.impl._WINDOW - 1)
    anchors = sublayer_fixtures.INPUT_ANCHORS
    return tuple(
        anchors[(channel + 7 + row * 5 + salt) % len(anchors)]
        for row in range(rows) for channel in range(head_dim)
    )


def _reverse(sequence):
    return tuple(reversed(sequence))


def _reverse_in_place(sequence):
    sequence.reverse()
    return sequence


def _reverse_value(value, transform):
    changes = {}
    for name in ("w_codes", "scale_b", "w_packed", "weight_bf16",
                 "fn_bits", "scale_bits", "base_bits"):
        if hasattr(value, name):
            sequence = getattr(value, name)
            if sequence is not None:
                changes[name] = transform(sequence)
    return dataclasses.replace(value, **changes)


def _reverse_expert(expert, transform):
    return type(expert)(
        _reverse_value(expert.w1, transform),
        _reverse_value(expert.w2, transform),
        _reverse_value(expert.w3, transform),
    )


def _reverse_block(params, transform):
    """Return the same valid Block material with every sequence reversed."""
    attention = params.attention
    ffn = params.ffn
    return dataclasses.replace(
        params,
        attention=dataclasses.replace(
            attention,
            hc_params=_reverse_value(attention.hc_params, transform),
            norm_weight_bf16=transform(attention.norm_weight_bf16),
            wq_a=_reverse_value(attention.wq_a, transform),
            q_norm_weight_bf16=transform(attention.q_norm_weight_bf16),
            wq_b=_reverse_value(attention.wq_b, transform),
            wkv=_reverse_value(attention.wkv, transform),
            kv_norm_weight_bf16=transform(attention.kv_norm_weight_bf16),
            wo_a=_reverse_value(attention.wo_a, transform),
            wo_b=_reverse_value(attention.wo_b, transform),
            sink_bits=transform(attention.sink_bits),
        ),
        ffn=dataclasses.replace(
            ffn,
            hc_params=_reverse_value(ffn.hc_params, transform),
            norm_weight_bf16=transform(ffn.norm_weight_bf16),
            gate=_reverse_value(ffn.gate, transform),
            bias_bits=transform(ffn.bias_bits),
            experts=tuple(_reverse_expert(expert, transform)
                          for expert in ffn.experts),
            shared_w1=_reverse_value(ffn.shared_w1, transform),
            shared_w2=_reverse_value(ffn.shared_w2, transform),
            shared_w3=_reverse_value(ffn.shared_w3, transform),
            bias_vl_bits=(None if ffn.bias_vl_bits is None
                          else transform(ffn.bias_vl_bits)),
        ),
    )


def fixture(position=1, shape=TINY, ffn_shape=FFN_TINY, incoming=INCOMING):
    """Real small materials with distinguishable layer parameters/histories."""
    residual, pre, position, layer0_history, block = block_fixtures.fixture(
        position, shape, ffn_shape, incoming, image_token=False)
    engram_values = engram_fixtures.standard_args(ENGRAM_TINY)
    engram = engram_fixtures.params(engram_values)
    layer1 = layer1_impl.Layer1BlockParams(engram, block)
    params = impl.TwoLayerForwardParams(
        _reverse_block(block, _reverse), layer1)
    return (residual, pre, position, layer0_history,
            history_variant(position, shape[3]), params)


_BASELINES = {}


def baseline(position=1, shape=TINY, ffn_shape=FFN_TINY, incoming=INCOMING):
    key = (shape, ffn_shape, position, tuple(incoming))
    if key not in _BASELINES:
        values = fixture(position, shape, ffn_shape, incoming)
        _BASELINES[key] = (
            values,
            expected.chain(*values, shape=shape, ffn_shape=ffn_shape,
                           engram_shape=ENGRAM_TINY),
        )
    return _BASELINES[key]


def replace_layer0(params, **changes):
    return dataclasses.replace(
        params, layer0=dataclasses.replace(params.layer0, **changes))


def replace_l0_attention(params, **changes):
    return replace_layer0(params, attention=dataclasses.replace(
        params.layer0.attention, **changes))


def replace_l0_ffn(params, **changes):
    return replace_layer0(params, ffn=dataclasses.replace(
        params.layer0.ffn, **changes))


def replace_layer1(params, **changes):
    return dataclasses.replace(
        params, layer1=dataclasses.replace(params.layer1, **changes))


def replace_l1_block(params, **changes):
    return replace_layer1(params, block=dataclasses.replace(
        params.layer1.block, **changes))


def replace_l1_attention(params, **changes):
    return replace_l1_block(params, attention=dataclasses.replace(
        params.layer1.block.attention, **changes))


def replace_l1_ffn(params, **changes):
    return replace_l1_block(params, ffn=dataclasses.replace(
        params.layer1.block.ffn, **changes))


def replace_engram(params, **changes):
    return replace_layer1(params, engram=dataclasses.replace(
        params.layer1.engram, **changes))


def replace_engram_rows(params, **changes):
    return replace_engram(params, rows=dataclasses.replace(
        params.layer1.engram.rows, **changes))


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
    test.assertIsInstance(result, OUTPUT)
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
    assert_bits(test, result.layer0_current_kv_bf16, 16,
                "layer0_current_kv_bf16")
    assert_bits(test, result.layer1_current_kv_bf16, 16,
                "layer1_current_kv_bf16")


def assert_trace(test, trace, wanted):
    test.assertIsInstance(trace, TRACE)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(trace)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(trace), "__dataclass_params__").frozen)
    assert_output(test, trace.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), wanted[name], name)
    assert_bits(test, trace.layer0_residual_bf16, 16, "layer0_residual_bf16")
    assert_bits(test, trace.layer0_next_pre_bits, 32, "layer0_next_pre_bits")


def is_finite_bf16(values):
    return all((value & 0x7F80) != 0x7F80 for value in values)


def is_finite_fp32(values):
    return all((value & 0x7F800000) < 0x7F800000 for value in values)


class CombinationTests(unittest.TestCase):
    def test_small_real_chain_matches_independent_results_and_both_seams(self):
        values, wanted = baseline(1)
        ordinary = run_ordinary(values)
        traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(len(ordinary.output_bf16), H * TINY[0])
        self.assertEqual(len(ordinary.next_pre_bits), H)
        self.assertEqual(len(ordinary.layer0_current_kv_bf16), TINY[3])
        self.assertEqual(len(ordinary.layer1_current_kv_bf16), TINY[3])
        self.assertEqual(traced.layer0_residual_bf16,
                         wanted["layer0"]["output_bf16"])
        self.assertEqual(traced.layer0_next_pre_bits,
                         wanted["layer0"]["next_pre_bits"])
        self.assertNotEqual(traced.layer0_residual_bf16, tuple(values[0]))
        self.assertNotEqual(traced.layer0_next_pre_bits, tuple(values[1]))
        self.assertNotEqual(ordinary.output_bf16, tuple(values[0]))
        self.assertNotEqual(ordinary.next_pre_bits, tuple(values[1]))
        direct = expected.layer1_stage(
            traced.layer0_residual_bf16, traced.layer0_next_pre_bits,
            values[2], values[4], values[5].layer1, shape=TINY,
            ffn_shape=FFN_TINY, engram_shape=ENGRAM_TINY)
        self.assertEqual(traced.output.output_bf16, direct["output_bf16"])
        self.assertEqual(traced.output.next_pre_bits, direct["next_pre_bits"])
        self.assertEqual(traced.output.layer1_current_kv_bf16,
                         direct["current_kv_bf16"])
        self.assertNotEqual(values[3], values[4])
        self.assertNotEqual(values[5].layer0, values[5].layer1.block)
        self.assertTrue(is_finite_bf16(traced.layer0_residual_bf16))
        self.assertTrue(is_finite_bf16(ordinary.output_bf16))
        self.assertTrue(is_finite_fp32(ordinary.next_pre_bits))

    def test_position_zero_one_hot_initial_pre(self):
        values, wanted = baseline(0, incoming=INITIAL)
        self.assertEqual(values[3], ())
        self.assertEqual(values[4], ())
        self.assertEqual(values[1], INITIAL)
        self.assertEqual(sum(1 for value in values[1] if value != 0), 1)
        ordinary = run_ordinary(values)
        traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertTrue(is_finite_bf16(ordinary.layer0_current_kv_bf16))
        self.assertTrue(is_finite_bf16(ordinary.layer1_current_kv_bf16))
        self.assertNotEqual(set(ordinary.layer1_current_kv_bf16), {0})

    def test_ordinary_and_trace_share_one_core_without_layer_traces(self):
        values, wanted = baseline(1)
        block_observes = []
        layer1_calls = []
        real_block = block_impl._evaluate
        real_layer1 = layer1_impl._evaluate

        def block_core(*arguments, **options):
            block_observes.append(options.get("observe"))
            return real_block(*arguments, **options)

        def layer1_core(*arguments, **options):
            layer1_calls.append((tuple(arguments[0]), tuple(arguments[1]),
                                 options.get("observe")))
            return real_layer1(*arguments, **options)

        with patch.object(block_impl, "_evaluate", side_effect=block_core), \
                patch.object(layer1_impl, "_evaluate",
                             side_effect=layer1_core):
            ordinary = run_ordinary(values)
            traced = run_trace(values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(block_observes, [False, False, False, False])
        self.assertEqual([entry[2] for entry in layer1_calls], [False, False])
        for residual, pre, _ in layer1_calls:
            self.assertEqual(residual, wanted["layer0_residual_bf16"])
            self.assertEqual(pre, wanted["layer0_next_pre_bits"])

    def test_trace_is_frozen_raw_bits(self):
        traced = run_trace(baseline(1)[0])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.layer0_next_pre_bits = ()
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

    def test_layer1_wrong_residual_or_pre_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        real = layer1_impl._evaluate
        cases = (
            ("original-residual", values[0], wanted["layer0_next_pre_bits"]),
            ("initial-pre", wanted["layer0_residual_bf16"], values[1]),
        )
        for label, residual, pre in cases:
            with self.subTest(wiring=label):
                def wrong(_residual, _incoming, position, history, params,
                          **options):
                    return real(residual, pre, position, history, params,
                                **options)

                with patch.object(layer1_impl, "_evaluate",
                                  side_effect=wrong):
                    result = run_ordinary(values)
                faulty = expected.layer1_stage(
                    residual, pre, values[2], values[4], values[5].layer1,
                    shape=TINY, ffn_shape=FFN_TINY,
                    engram_shape=ENGRAM_TINY)
                self.assertEqual(result.output_bf16, faulty["output_bf16"])
                self.assertEqual(result.next_pre_bits, faulty["next_pre_bits"])
                self.assertEqual(result.layer1_current_kv_bf16,
                                 faulty["current_kv_bf16"])
                self.assertEqual(result.layer0_current_kv_bf16,
                                 correct.layer0_current_kv_bf16)
                self.assertNotEqual(
                    (result.output_bf16, result.next_pre_bits),
                    (correct.output_bf16, correct.next_pre_bits))

    def test_layer0_wrong_history_or_parameters_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        real = block_impl._evaluate
        cases = (
            ("layer1-history", values[4], values[5].layer0),
            ("layer1-params", values[3], values[5].layer1.block),
        )
        for label, history, params in cases:
            with self.subTest(wiring=label):
                calls = [0]

                def wrong(*arguments, **options):
                    calls[0] += 1
                    if calls[0] == 1:
                        residual, incoming, position = arguments[:3]
                        return real(residual, incoming, position, history,
                                    params, **options)
                    return real(*arguments, **options)

                with patch.object(block_impl, "_evaluate", side_effect=wrong):
                    result = run_ordinary(values)
                first = expected.layer0_stage(
                    values[0], values[1], values[2], history, params,
                    shape=TINY, ffn_shape=FFN_TINY)
                faulty = expected.finish(
                    first, values[2], values[4], values[5].layer1,
                    shape=TINY, ffn_shape=FFN_TINY,
                    engram_shape=ENGRAM_TINY)
                self.assertEqual(result.output_bf16, faulty["output_bf16"])
                self.assertEqual(result.next_pre_bits, faulty["next_pre_bits"])
                self.assertEqual(result.layer0_current_kv_bf16,
                                 faulty["layer0_current_kv_bf16"])
                self.assertEqual(result.layer1_current_kv_bf16,
                                 faulty["layer1_current_kv_bf16"])
                self.assertNotEqual(result.output_bf16, correct.output_bf16)

    def test_layer1_crossed_history_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        real = layer1_impl._evaluate

        def wrong(residual, incoming, position, _history, params, **options):
            return real(residual, incoming, position, values[3], params,
                        **options)

        with patch.object(layer1_impl, "_evaluate", side_effect=wrong):
            result = run_ordinary(values)
        faulty = expected.layer1_stage(
            wanted["layer0_residual_bf16"], wanted["layer0_next_pre_bits"],
            values[2], values[3], values[5].layer1, shape=TINY,
            ffn_shape=FFN_TINY, engram_shape=ENGRAM_TINY)
        self.assertEqual(result.output_bf16, faulty["output_bf16"])
        self.assertEqual(result.next_pre_bits, faulty["next_pre_bits"])
        self.assertNotEqual(result.output_bf16, correct.output_bf16)

    def test_wrong_layer1_kv_completes_and_differs(self):
        values, wanted = baseline(1)
        correct = run_ordinary(values)
        wrong_kv = tuple(values[4][:TINY[3]])
        self.assertTrue(wrong_kv)
        self.assertNotEqual(wrong_kv, correct.layer1_current_kv_bf16)
        real = layer1_impl._evaluate

        def wrong(*arguments, **options):
            return dataclasses.replace(
                real(*arguments, **options), current_kv_bf16=wrong_kv)

        with patch.object(layer1_impl, "_evaluate", side_effect=wrong):
            result = run_ordinary(values)
        self.assertEqual(result.layer1_current_kv_bf16, wrong_kv)
        self.assertEqual(result.layer0_current_kv_bf16,
                         correct.layer0_current_kv_bf16)
        self.assertEqual(result.output_bf16, correct.output_bf16)
        self.assertEqual(result.next_pre_bits, correct.next_pre_bits)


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
            patch.object(block_impl, "_evaluate",
                         side_effect=NumericCallBeforePrecheck("layer0")),
            patch.object(layer1_impl, "_evaluate",
                         side_effect=NumericCallBeforePrecheck("layer1")),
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

    def test_metadata_union_precedes_every_payload_snapshot(self):
        values = fixture(1)
        residual, incoming, position, layer0_history, layer1_history, params = values
        trap = ExplodingPayload(len(residual))
        cases = (
            ("layer0-history-length", layer0_history[:-1], layer1_history,
             params),
            ("layer1-history-length", layer0_history, layer1_history[:-1],
             params),
            ("layer0-sink-length", layer0_history, layer1_history,
             replace_l0_attention(
                 params, sink_bits=params.layer0.attention.sink_bits[:-1])),
            ("layer1-attention-norm-length", layer0_history, layer1_history,
             replace_l1_attention(
                 params,
                 norm_weight_bf16=(
                     params.layer1.block.attention.norm_weight_bf16[:-1]))),
            ("layer1-gate-width", layer0_history, layer1_history,
             replace_l1_ffn(params, gate=dataclasses.replace(
                 params.layer1.block.ffn.gate, k=TINY[0] * 2))),
            ("layer1-engram-hash-length", layer0_history, layer1_history,
             replace_engram_rows(
                 params,
                 hash_ids=params.layer1.engram.rows.hash_ids[:-1])),
        )
        for label, layer0_rows, layer1_rows, broken in cases:
            with self.subTest(case=label):
                self.call_disabled(
                    (trap, incoming, position, layer0_rows, layer1_rows,
                     broken), ValueError)
        with self.subTest(case="valid-payload-reaches-snapshot"):
            with self.assertRaises(PayloadAccessBeforeMetadataError):
                impl._evaluate(trap, incoming, position, layer0_history,
                               layer1_history, params, shape=TINY,
                               ffn_shape=FFN_TINY, engram_shape=ENGRAM_TINY)

    def test_all_external_parameter_content_precedes_layer0(self):
        values, wanted = baseline(1)
        residual, incoming, position, layer0_history, layer1_history, params = values
        selected0 = set(wanted["layer0_moe_indices"])
        expert0 = next(expert for index, expert
                       in enumerate(params.layer0.ffn.experts)
                       if index not in selected0)
        experts0 = list(params.layer0.ffn.experts)
        experts0[params.layer0.ffn.experts.index(expert0)] = \
            dataclasses.replace(expert0, w2=dataclasses.replace(
                expert0.w2, scale_b=expert0.w2.scale_b[:-1] + (0xFF,)))
        selected1 = set(wanted["layer1_moe_indices"])
        expert1 = next(expert for index, expert
                       in enumerate(params.layer1.block.ffn.experts)
                       if index not in selected1)
        experts1 = list(params.layer1.block.ffn.experts)
        experts1[params.layer1.block.ffn.experts.index(expert1)] = \
            dataclasses.replace(expert1, w2=dataclasses.replace(
                expert1.w2, scale_b=expert1.w2.scale_b[:-1] + (0xFF,)))
        bias_vl = params.layer1.block.ffn.bias_vl_bits
        self.assertIsNotNone(bias_vl)
        rows = params.layer1.engram.rows
        cases = (
            ("layer0-unselected-expert", replace_l0_ffn(
                params, experts=tuple(experts0))),
            ("layer0-unused-vision-bias", replace_l0_ffn(
                params, image_token=False,
                bias_vl_bits=(params.layer0.ffn.bias_vl_bits[:-1] + (INF32,)))),
            ("layer1-unselected-expert", replace_l1_ffn(
                params, experts=tuple(experts1))),
            ("layer1-unused-vision-bias", replace_l1_ffn(
                params, image_token=False, bias_vl_bits=(bias_vl[:-1] + (INF32,)))),
            ("engram-row-nan", replace_engram_rows(
                params, w_codes=(rows.w_codes[:-1] + (0x7F,)))),
            ("engram-scale-nan", replace_engram_rows(
                params, scales=(rows.scales[:-1] + (0xFF,)))),
            ("engram-hash-limit", replace_engram_rows(
                params, hash_ids=(rows.hash_ids[:-1] + (MODEL_ENGRAM.t,)))),
            ("engram-q-nan", replace_engram(
                params, q_weight_bf16=(
                    params.layer1.engram.q_weight_bf16[:-1] + (NAN16,)))),
            ("engram-wkv-nan", replace_engram(
                params, wkv=dataclasses.replace(
                    params.layer1.engram.wkv,
                    w_codes=(params.layer1.engram.wkv.w_codes[:-1]
                             + (0x7F,))))),
        )
        for label, broken in cases:
            with self.subTest(case=label):
                self.call_disabled(
                    (residual, incoming, position, layer0_history,
                     layer1_history, broken), ValueError)

    def test_types_lengths_and_cross_shapes_precede_numeric(self):
        values = fixture(1)
        residual, incoming, position, layer0_history, layer1_history, params = values
        cases = (
            ("params-type", (residual, incoming, position, layer0_history,
                             layer1_history, object()), TypeError),
            ("layer0-type", (residual, incoming, position, layer0_history,
                             layer1_history,
                             impl.TwoLayerForwardParams(object(),
                                                        params.layer1)),
             TypeError),
            ("layer1-type", (residual, incoming, position, layer0_history,
                             layer1_history,
                             impl.TwoLayerForwardParams(params.layer0,
                                                        object())),
             TypeError),
            ("layer1-block-type", (residual, incoming, position,
                                   layer0_history, layer1_history,
                                   impl.TwoLayerForwardParams(
                                       params.layer0,
                                       layer1_impl.Layer1BlockParams(
                                           params.layer1.engram, object()))),
             TypeError),
            ("layer1-block-object", (residual, incoming, position,
                                     layer0_history, layer1_history,
                                     impl.TwoLayerForwardParams(
                                         params.layer0,
                                         dataclasses.replace(params.layer1,
                                                             block=object()))),
             TypeError),
            ("layer1-engram-type", (residual, incoming, position,
                                    layer0_history, layer1_history,
                                    impl.TwoLayerForwardParams(
                                        params.layer0,
                                        layer1_impl.Layer1BlockParams(
                                            object(),
                                            params.layer1.block))),
             TypeError),
            ("position-bool", (residual, incoming, True, layer0_history,
                               layer1_history, params), TypeError),
            ("position-negative", (residual, incoming, -1, layer0_history,
                                   layer1_history, params), ValueError),
            ("position-limit", (residual, incoming, 1 << 20, layer0_history,
                                layer1_history, params), ValueError),
            ("residual-type", (object(), incoming, position, layer0_history,
                               layer1_history, params), TypeError),
            ("residual-length", (residual[:-1], incoming, position,
                                 layer0_history, layer1_history, params),
             ValueError),
            ("residual-bool", (residual[:-1] + (True,), incoming, position,
                               layer0_history, layer1_history, params),
             TypeError),
            ("residual-width", (residual[:-1] + (1 << 16,), incoming, position,
                                layer0_history, layer1_history, params),
             ValueError),
            ("residual-nonfinite", (residual[:-1] + (INF16,), incoming,
                                    position, layer0_history, layer1_history,
                                    params), ValueError),
            ("incoming-length", (residual, incoming[:-1], position,
                                 layer0_history, layer1_history, params),
             ValueError),
            ("incoming-bool", (residual, incoming[:-1] + (True,), position,
                               layer0_history, layer1_history, params),
             TypeError),
            ("incoming-nonfinite", (residual, incoming[:-1] + (INF32,),
                                    position, layer0_history, layer1_history,
                                    params), ValueError),
            ("incoming-width", (residual, incoming[:-1] + (1 << 32,),
                                position, layer0_history, layer1_history,
                                params), ValueError),
            ("layer0-history-type", (residual, incoming, position, object(),
                                     layer1_history, params), TypeError),
            ("layer0-history-nonfinite", (residual, incoming, position,
                                          layer0_history[:-1] + (INF16,),
                                          layer1_history, params), ValueError),
            ("layer1-history-type", (residual, incoming, position,
                                     layer0_history, object(), params),
             TypeError),
            ("layer1-history-nonfinite", (residual, incoming, position,
                                          layer0_history,
                                          layer1_history[:-1] + (INF16,),
                                          params), ValueError),
            ("layer0-image-token", (residual, incoming, position,
                                    layer0_history, layer1_history,
                                    replace_l0_ffn(params, image_token=True)),
             ValueError),
            ("layer1-image-token", (residual, incoming, position,
                                    layer0_history, layer1_history,
                                    replace_l1_ffn(params, image_token=True)),
             ValueError),
            ("layer0-image-token-int", (residual, incoming, position,
                                        layer0_history, layer1_history,
                                        replace_l0_ffn(params, image_token=1)),
             TypeError),
            ("layer1-image-token-int", (residual, incoming, position,
                                        layer0_history, layer1_history,
                                        replace_l1_ffn(params, image_token=1)),
             TypeError),
            ("layer0-gate-type", (residual, incoming, position, layer0_history,
                                  layer1_history,
                                  replace_l0_ffn(params, gate=object())),
             TypeError),
            ("layer0-expert-type", (residual, incoming, position,
                                    layer0_history, layer1_history,
                                    replace_l0_ffn(
                                        params, experts=(object(),)
                                        + params.layer0.ffn.experts[1:])),
             TypeError),
        )
        for label, broken, error in cases:
            with self.subTest(case=label):
                self.call_disabled(broken, error)
        shape_cases = (
            ("short-block", TINY[:-1], FFN_TINY, ENGRAM_TINY, ValueError),
            ("long-block", TINY + (1,), FFN_TINY, ENGRAM_TINY, ValueError),
            ("bool-dim", (True,) + TINY[1:], FFN_TINY, ENGRAM_TINY,
             TypeError),
            ("group-mismatch", TINY[:4] + (3, TINY[5]), FFN_TINY,
             ENGRAM_TINY, ValueError),
            ("short-ffn", TINY, FFN_TINY[:-1], ENGRAM_TINY, ValueError),
            ("ffn-intermediate", TINY, (TINY[0] + 1, FFN_TINY[1]),
             ENGRAM_TINY, ValueError),
            ("ffn-experts", TINY, (TINY[0], 5), ENGRAM_TINY, ValueError),
            ("engram-h", TINY, FFN_TINY,
             engram_impl._Shape(2, TINY[0], 3, 32, MODEL_ENGRAM.t),
             ValueError),
            ("engram-d", TINY, FFN_TINY,
             engram_impl._Shape(4, TINY[0] * 2, 3, 32, MODEL_ENGRAM.t),
             ValueError),
            ("engram-j", TINY, FFN_TINY,
             engram_impl._Shape(4, TINY[0], 3, 48, MODEL_ENGRAM.t),
             ValueError),
            ("engram-tuple", TINY, FFN_TINY,
             (4, TINY[0], 3, 32, MODEL_ENGRAM.t), TypeError),
        )
        for label, shape, ffn_shape, engram_shape, error in shape_cases:
            with self.subTest(case=label):
                self.call_disabled(values, error, shape, ffn_shape,
                                   engram_shape)
        with self.subTest(case="non-iterable-shape"):
            self.call_disabled(values, TypeError, 32, FFN_TINY, ENGRAM_TINY)

    def test_snapshots_precede_first_numeric_and_freeze_callers(self):
        _values, wanted = baseline(1)
        for entry, assert_result in ((run_ordinary, assert_output),
                                     (run_trace, assert_trace)):
            with self.subTest(entry=entry.__name__):
                values, sources = mutable_values()
                for hc in (values[5].layer0.attention.hc_params,
                           values[5].layer0.ffn.hc_params):
                    for name in ("fn_bits", "scale_bits", "base_bits"):
                        sequence = getattr(hc, name)
                        self.assertIsInstance(sequence, list)
                        self.assertTrue(any(source is sequence
                                            for source in sources))
                before = tuple(tuple(source) for source in sources)
                real = block_impl._evaluate
                fired = [False]

                def mutate_then_run(*arguments, **options):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real(*arguments, **options)

                with patch.object(block_impl, "_evaluate",
                                  side_effect=mutate_then_run):
                    result = entry(values)
                self.assertTrue(fired[0])
                assert_result(self, result, wanted)
                self.assertNotEqual(
                    tuple(tuple(source) for source in sources), before)

    def test_callers_unchanged_on_success_rejection_and_runtime_failure(self):
        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                values, sources = mutable_values()
                before = tuple(tuple(source) for source in sources)
                if outcome == "success":
                    run_ordinary(values)
                elif outcome == "parameter":
                    broken = list(values)
                    broken[5] = replace_l1_ffn(values[5], image_token=True)
                    with self.assertRaises(ValueError):
                        run_ordinary(tuple(broken))
                else:
                    error = ArithmeticError("injected numeric failure")
                    with patch.object(layer1_impl, "_evaluate",
                                      side_effect=error):
                        with self.assertRaises(ArithmeticError) as caught:
                            run_ordinary(values)
                    self.assertIs(caught.exception, error)
                self.assertEqual(
                    tuple(tuple(source) for source in sources), before)


def mutable_values():
    """Build the small real materials with every borrowed sequence mutable."""
    baseline_values = fixture(1)
    _residual, _incoming, position, layer0_history, layer1_history, _params = \
        baseline_values
    layer0_values, layer0_sources = block_fixtures.mutable_values()
    layer0 = dataclasses.replace(
        layer0_values[4],
        ffn=dataclasses.replace(layer0_values[4].ffn, image_token=False))
    attention_hc = layer0.attention.hc_params
    ffn_hc = layer0.ffn.hc_params
    layer0 = _reverse_block(layer0, _reverse_in_place)
    layer0 = dataclasses.replace(
        layer0,
        attention=dataclasses.replace(layer0.attention, hc_params=attention_hc),
        ffn=dataclasses.replace(layer0.ffn, hc_params=ffn_hc))
    layer1_values, layer1_sources = layer1_fixtures.mutable_values()
    rows0 = list(layer0_history)
    rows1 = list(layer1_history)
    sources = list(layer0_sources) + list(layer1_sources) + [rows0, rows1]
    params = impl.TwoLayerForwardParams(layer0, layer1_values[4])
    return (layer0_values[0], layer0_values[1], position, rows0, rows1,
            params), sources


class RuntimeBoundaryTests(unittest.TestCase):
    def test_layer0_nonfinite_seam_is_rejected_before_layer1(self):
        values = fixture(1)
        pre = (0x3F000000,) * H
        kv = (0x3F80,) * TINY[3]
        for label, bad in (("inf", INF16), ("nan", NAN16)):
            for observe in (False, True):
                with self.subTest(value=label, observe=observe), \
                        patch.object(
                            block_impl, "_evaluate", return_value=(
                                block_impl.SwaBlockOutput(
                                    (bad,) * (H * TINY[0]), pre, kv))), \
                        patch.object(layer1_impl, "_evaluate",
                                     side_effect=AssertionError(
                                         "layer.1 ran on a nonfinite seam")), \
                        patch.object(impl, OUTPUT_NAME,
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, TRACE_NAME,
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaises(ValueError):
                        impl._evaluate(*values, observe=observe, shape=TINY,
                                       ffn_shape=FFN_TINY,
                                       engram_shape=ENGRAM_TINY)

    def test_final_layer1_infinity_is_not_filtered_again(self):
        values = fixture(1)
        seam = block_impl.SwaBlockOutput(
            (0x3F80,) * (H * TINY[0]), (0x3F000000,) * H,
            (0x3F80,) * TINY[3])
        final = block_impl.SwaBlockOutput(
            (INF16,) * (H * TINY[0]), (0x3F400000,) * H,
            (0x3F90,) * TINY[3])
        with patch.object(block_impl, "_evaluate", return_value=seam), \
                patch.object(layer1_impl, "_evaluate", return_value=final):
            ordinary = run_ordinary(values)
            traced = run_trace(values)
        self.assertEqual(ordinary.output_bf16, final.output_bf16)
        self.assertEqual(ordinary.next_pre_bits, final.next_pre_bits)
        self.assertEqual(ordinary.layer0_current_kv_bf16, seam.current_kv_bf16)
        self.assertEqual(ordinary.layer1_current_kv_bf16, final.current_kv_bf16)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(traced.layer0_residual_bf16, seam.output_bf16)
        self.assertEqual(traced.layer0_next_pre_bits, seam.next_pre_bits)

    def test_upstream_failures_propagate_without_result_or_trace(self):
        values = fixture(1)
        targets = (
            ("layer0-attention", block_impl.sublayer, "_evaluate"),
            ("layer0-core", block_impl, "_evaluate"),
            ("layer1-engram", layer1_impl.engram, "_evaluate"),
            ("layer1-core", layer1_impl, "_evaluate"),
        )
        for label, module, name in targets:
            error = ArithmeticError(f"{label} exhausted")
            for observe in (False, True):
                with self.subTest(stage=label, observe=observe), \
                        patch.object(module, name, side_effect=error), \
                        patch.object(impl, OUTPUT_NAME,
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, TRACE_NAME,
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaises(ArithmeticError) as caught:
                        impl._evaluate(*values, observe=observe, shape=TINY,
                                       ffn_shape=FFN_TINY,
                                       engram_shape=ENGRAM_TINY)
                    self.assertIs(caught.exception, error)


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual(MODEL_FFN_SHAPE, (2304, 384))
        self.assertEqual(MODEL_ENGRAM,
                         engram_impl._Shape(4, 5120, 24, 256, 384_006_168))
        self.assertEqual(MODEL_ENGRAM.d, MODEL_SHAPE[0])

    def test_public_signatures_have_no_shape_knobs(self):
        names = ["residual_bf16", "incoming_pre_bits", "position",
                 "layer0_history_bf16", "layer1_history_bf16", "params"]
        self.assertEqual(list(inspect.signature(
            impl.two_layer_forward).parameters), names)
        self.assertEqual(list(inspect.signature(
            impl.trace_two_layer_forward).parameters), names)

    def test_public_wrappers_select_real_dimensions_and_core(self):
        sentinel = object()
        values = tuple(object() for _ in range(6))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.two_layer_forward(*values), sentinel)
            core.assert_called_once_with(*values, observe=False,
                                         shape=MODEL_SHAPE,
                                         ffn_shape=MODEL_FFN_SHAPE,
                                         engram_shape=MODEL_ENGRAM)
            core.reset_mock()
            self.assertIs(impl.trace_two_layer_forward(*values), sentinel)
            core.assert_called_once_with(*values, observe=True,
                                         shape=MODEL_SHAPE,
                                         ffn_shape=MODEL_FFN_SHAPE,
                                         engram_shape=MODEL_ENGRAM)

    def test_public_same_core_probe_at_patched_small_shapes(self):
        values, wanted = baseline(1)
        with patch.object(block_impl, "_MODEL_SHAPE", TINY), \
                patch.object(block_impl, "_MODEL_FFN_SHAPE", FFN_TINY), \
                patch.object(engram_impl, "_MODEL", ENGRAM_TINY):
            ordinary = impl.two_layer_forward(*values)
            traced = impl.trace_two_layer_forward(*values)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)

    def test_full_shape_controlled_wiring_with_scripted_prepare_and_cores(self):
        """Full-dimension seam wiring only; no model metadata or numeric parity."""
        hidden, _, _, head_dim, _, _ = MODEL_SHAPE
        position = 3
        residual = (0x3F00,) * (H * hidden)
        incoming = (0x3F000000,) * H
        layer0_history = (0x3E00,) * (position * head_dim)
        layer1_history = (0x3E80,) * (position * head_dim)
        layer1_history_snapshot = (0x3EA0,) * (position * head_dim)
        params = impl.TwoLayerForwardParams(object(), object())
        layer0_params = object()
        layer1_params = object()
        layer0_result = block_impl.SwaBlockOutput(
            (0x3F10,) * (H * hidden), (0x3F200000,) * H,
            (0x3E40,) * head_dim)
        layer1_result = block_impl.SwaBlockOutput(
            (0x3F30,) * (H * hidden), (0x3F400000,) * H,
            (0x3E60,) * head_dim)
        prepared = (MODEL_SHAPE, MODEL_FFN_SHAPE, MODEL_ENGRAM, position,
                    (residual, incoming, position, layer0_history),
                    layer0_params, layer1_history_snapshot, layer1_params)
        calls = {"prepare": 0, "layer0": 0, "layer1": 0}

        def prepare(*arguments, **options):
            calls["prepare"] += 1
            self.assertEqual(arguments, (
                residual, incoming, position, layer0_history, layer1_history,
                params))
            self.assertEqual(options, {
                "shape": MODEL_SHAPE, "ffn_shape": MODEL_FFN_SHAPE,
                "engram_shape": MODEL_ENGRAM})
            return prepared

        def layer0_core(*arguments, **options):
            calls["layer0"] += 1
            self.assertEqual(arguments, (
                residual, incoming, position, layer0_history, layer0_params))
            self.assertEqual(options, {
                "observe": False, "shape": MODEL_SHAPE,
                "ffn_shape": MODEL_FFN_SHAPE})
            return layer0_result

        def layer1_core(*arguments, **options):
            calls["layer1"] += 1
            self.assertEqual(arguments, (
                layer0_result.output_bf16, layer0_result.next_pre_bits,
                position, layer1_history_snapshot, layer1_params))
            self.assertEqual(options, {
                "observe": False, "shape": MODEL_SHAPE,
                "ffn_shape": MODEL_FFN_SHAPE, "engram_shape": MODEL_ENGRAM})
            return layer1_result

        with patch.object(impl, "_prepare", side_effect=prepare), \
                patch.object(block_impl, "_evaluate",
                             side_effect=layer0_core), \
                patch.object(layer1_impl, "_evaluate",
                             side_effect=layer1_core):
            ordinary = impl.two_layer_forward(
                residual, incoming, position, layer0_history, layer1_history,
                params)
            traced = impl.trace_two_layer_forward(
                residual, incoming, position, layer0_history, layer1_history,
                params)
        self.assertEqual(calls, {"prepare": 2, "layer0": 2, "layer1": 2})
        self.assertEqual(ordinary.output_bf16, layer1_result.output_bf16)
        self.assertEqual(ordinary.next_pre_bits, layer1_result.next_pre_bits)
        self.assertEqual(ordinary.layer0_current_kv_bf16,
                         layer0_result.current_kv_bf16)
        self.assertEqual(ordinary.layer1_current_kv_bf16,
                         layer1_result.current_kv_bf16)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(traced.layer0_residual_bf16,
                         layer0_result.output_bf16)
        self.assertEqual(traced.layer0_next_pre_bits,
                         layer0_result.next_pre_bits)
        self.assertEqual(len(ordinary.output_bf16), H * hidden)
        self.assertEqual(len(ordinary.next_pre_bits), H)
        self.assertEqual(len(ordinary.layer0_current_kv_bf16), head_dim)
        self.assertEqual(len(ordinary.layer1_current_kv_bf16), head_dim)

    def test_window_boundary_and_cross_layer_seam_with_scripted_cores(self):
        """p=127/128 history lengths and seam order; no numeric parity claim."""
        for position in (127, 128):
            values = fixture(position)
            layer0_result = block_impl.SwaBlockOutput(
                (0x3F00,) * (H * TINY[0]), (0x3F000000,) * H,
                (0x3F80,) * TINY[3])
            layer1_result = block_impl.SwaBlockOutput(
                (0x3F10,) * (H * TINY[0]), (0x3F400000,) * H,
                (0x3F90,) * TINY[3])
            seen = {}

            def block_hook(residual, incoming, pos, history, params, *,
                           observe, shape, ffn_shape):
                seen["layer0"] = (pos, tuple(history), shape, ffn_shape,
                                  observe)
                return layer0_result

            def layer1_hook(residual, incoming, pos, history, params, *,
                            observe, shape, ffn_shape, engram_shape):
                seen["layer1"] = (pos, tuple(history), shape, ffn_shape,
                                  engram_shape, observe, tuple(residual),
                                  tuple(incoming))
                return layer1_result

            with self.subTest(position=position), \
                    patch.object(block_impl, "_evaluate",
                                 side_effect=block_hook), \
                    patch.object(layer1_impl, "_evaluate",
                                 side_effect=layer1_hook):
                result = run_ordinary(values)
            self.assertEqual(len(values[3]), min(position, 127) * TINY[3])
            self.assertEqual(len(values[4]), min(position, 127) * TINY[3])
            self.assertEqual(seen["layer0"], (
                position, tuple(values[3]), TINY, FFN_TINY, False))
            self.assertEqual(seen["layer1"][:6], (
                position, tuple(values[4]), TINY, FFN_TINY, ENGRAM_TINY,
                False))
            self.assertEqual(seen["layer1"][6], layer0_result.output_bf16)
            self.assertEqual(seen["layer1"][7], layer0_result.next_pre_bits)
            self.assertEqual(result.output_bf16, layer1_result.output_bf16)
            self.assertEqual(result.next_pre_bits, layer1_result.next_pre_bits)
            self.assertEqual(result.layer0_current_kv_bf16,
                             layer0_result.current_kv_bf16)
            self.assertEqual(result.layer1_current_kv_bf16,
                             layer1_result.current_kv_bf16)


class EnvironmentTests(unittest.TestCase):
    """Shared Python-component boundary; complete-MXCSR is not claimed."""

    Fenv = layer1_fixtures.EnvironmentTests.Fenv
    decimal_state = staticmethod(layer1_fixtures.EnvironmentTests.decimal_state)
    library = staticmethod(layer1_fixtures.EnvironmentTests.library)
    set_mode = staticmethod(layer1_fixtures.EnvironmentTests.set_mode)

    def test_controlled_rounding_denormals_sticky_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))
        library = self.library()
        success, wanted = baseline(1)
        broken = list(success)
        broken[5] = replace_l1_ffn(success[5], image_token=True)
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
                modes = ((0x0000, 0x0000, 0), (0x6000, 0x8040, 0x3F),
                         (0x2000, 0x8000, 0))
                for index, (rounding, denormals, sticky) in enumerate(modes):
                    detail = (rounding, denormals, sticky)
                    setting = self.set_mode(
                        library, saved, rounding, denormals, sticky)
                    decimal_before = self.decimal_state(context)
                    try:
                        ordinary = run_ordinary(success)
                        outcome = ("ok", ordinary)
                    except Exception as error:  # noqa: BLE001
                        outcome = (type(error).__name__, None)
                    traced = None
                    if index == 0:
                        try:
                            traced = run_trace(success)
                        except Exception as error:  # noqa: BLE001
                            failures.append((*detail, type(error).__name__))
                    after = self.Fenv()
                    library.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F,
                            after.control) != (setting.mxcsr & ~0x3F,
                                               setting.control):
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
                        if traced is not None:
                            assert_trace(self, traced, wanted)
                    except AssertionError as error:
                        failures.append((*detail, str(error)))

                setting = self.set_mode(library, saved, 0, 0x8040, 0x3F)
                for label in ("reject", "runtime"):
                    decimal_before = self.decimal_state(context)
                    if label == "reject":
                        with self.assertRaises(ValueError):
                            run_ordinary(reject)
                    else:
                        with patch.object(
                                block_impl, "_evaluate",
                                return_value=block_impl.SwaBlockOutput(
                                    (INF16,) * (H * TINY[0]),
                                    (0x3F000000,) * H,
                                    (0x3F80,) * TINY[3])):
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
             "--case", "test_public_signatures_have_no_shape_knobs"])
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
        description="P0047 two-layer forward Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0047 skip control")
                raise RuntimeError("P0047 error control")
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
