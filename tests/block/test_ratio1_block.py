#!/usr/bin/env python3
"""P0065 directed Python acceptance for the ratio-1 Full complete Block.

Numeric truth comes only from tests/block/ratio1_block_expected.py, which joins
the accepted P0064 ratio-1 sublayer and P0037 FFN expectations at the two Block
seams.  ref/ratio1_block is never used as its own oracle.

Scope and classification:
    * One real small-shape chain (D=32, Q=32, L=64, I=32, E=9) runs from the
      canonical empty state for five steps with caller-supplied non-default
      pre and one shared ordinary/trace evaluation.
    * The public entries are exercised by a controlled full-model-shape probe
      with scripted components; it checks wiring and ordering only and makes no
      full-model numeric parity claim.
    * Wrong-wiring negatives complete real evaluation and change a formal result
      or a contracted seam; controlled seam injections never claim natural
      whole-chain reachability.
    * Environment coverage is the Python-side intersection only; the complete
      MXCSR production guarantee remains a separate obligation.

Entry points:
    python3 tests/block/test_ratio1_block.py
    python3 tests/block/test_ratio1_block.py --suite reference
    python3 tests/block/test_ratio1_block.py --case <name substring>
"""

import ast
import contextlib
import dataclasses
import decimal
import io
import math
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", Path(__file__).resolve().parent):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import ratio1_block_expected as expected  # noqa: E402
import ratio1_block_test_support as support  # noqa: E402
from ref import ratio1_block as impl  # noqa: E402
from ref.ffn import FfnOutput  # noqa: E402
from ref.ratio1_attention_sublayer import Ratio1AttentionSublayerOutput  # noqa: E402

MARKER = "P0065_RATIO1_BLOCK_CASES"
MODEL_SHAPE = support.MODEL_SHAPE
MODEL_FFN_SHAPE = (2304, 384)
SHAPE = support.SHAPE
FFN_SHAPE = support.FFN_SHAPE
H = support.H
D = SHAPE[0]
HEAD_DIM = SHAPE[3]
WINDOW = support.WINDOW
INF16, NAN16 = support.INF16, support.NAN16
INF32, NAN32 = support.INF32, support.NAN32


def _first_replaced(values, replacement):
    result = list(values)
    result[0] = replacement
    return tuple(result)


def _with_params(args, params_value):
    return (args[0], args[1], args[2], args[3], params_value)


def _is_finite_bf16(values):
    return all((value & 0x7F80) != 0x7F80 for value in values)


def _is_finite_fp32(values):
    return all((value & 0x7F800000) < 0x7F800000 for value in values)


def _is_nan16(value):
    return (value & 0x7F80) == 0x7F80 and (value & 0x007F) != 0


class CombinationTests(unittest.TestCase):
    def test_five_step_small_chain_nondefault_pre_and_state_progress(self):
        state = support.empty_state()
        params = support.params()
        residual = support.fixture(0)[0]
        for position in range(5):
            with self.subTest(position=position):
                incoming = support.INITIAL if position == 0 else support.INCOMING
                args = (residual, incoming, position, state, params)
                wanted = support.expected_step(*args)
                ordinary = support.run(*args)
                support.assert_output(self, ordinary, wanted)
                if position:
                    self.assertNotEqual(tuple(incoming),
                                        wanted["next_pre_bits"])
                else:
                    self.assertEqual(tuple(incoming), support.INITIAL)
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    ordinary.state.main_packed[:len(state.main_packed)],
                    tuple(state.main_packed),
                )
                self.assertEqual(
                    ordinary.state.index_packed[:len(state.index_packed)],
                    tuple(state.index_packed),
                )
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM,
                )
                self.assertTrue(_is_finite_bf16(ordinary.residual_bf16))
                self.assertTrue(_is_finite_fp32(ordinary.next_pre_bits))
                if position == 3:
                    traced = support.run(*args, observe=True)
                    support.assert_trace(self, traced, wanted)
                    self.assertEqual(traced.output, ordinary)
                state = ordinary.state

    def test_ordinary_and_trace_share_one_core_and_two_sublayers(self):
        args, wanted = support.baseline(3)
        calls = {"attention": 0, "ffn": 0}
        real_attention = impl.attention_sublayer._evaluate
        real_ffn = impl.ffn_sublayer.ffn

        def attention_core(*arguments, **options):
            calls["attention"] += 1
            self.assertFalse(options.get("observe", False))
            return real_attention(*arguments, **options)

        def ffn_core(*arguments, **options):
            calls["ffn"] += 1
            return real_ffn(*arguments, **options)

        with patch.object(impl.attention_sublayer, "_evaluate",
                          side_effect=attention_core), \
                patch.object(impl.ffn_sublayer, "ffn", side_effect=ffn_core), \
                patch.object(
                    impl.attention_sublayer,
                    "trace_ratio1_attention_sublayer_step",
                    side_effect=AssertionError("attention trace entered")), \
                patch.object(impl.ffn_sublayer, "trace_ffn",
                             side_effect=AssertionError("ffn trace entered")):
            ordinary = support.run(*args)
            traced = support.run(*args, observe=True)
        support.assert_output(self, ordinary, wanted)
        support.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(calls, {"attention": 2, "ffn": 2})

        self.assertEqual(traced.attention_residual_bf16,
                         wanted["attention_residual_bf16"])
        self.assertEqual(traced.attention_pre_bits,
                         wanted["attention_pre_bits"])
        self.assertNotEqual(traced.attention_residual_bf16, tuple(args[0]))
        self.assertNotEqual(traced.attention_pre_bits, tuple(args[1]))
        self.assertNotEqual(traced.output.next_pre_bits,
                            traced.attention_pre_bits)
        direct = expected.ffn_output(
            traced.attention_residual_bf16, traced.attention_pre_bits,
            args[4].ffn,
        )
        self.assertEqual(traced.output.residual_bf16, direct["output_bf16"])
        self.assertEqual(traced.output.next_pre_bits, direct["next_pre_bits"])

    def test_attention_receives_explicit_incoming_pre(self):
        args, wanted = support.baseline(3)
        captured = {}
        real = impl.attention_sublayer._evaluate

        def spy(residual, incoming, position, state, params_value, **options):
            captured["residual"] = tuple(residual)
            captured["incoming"] = tuple(incoming)
            captured["position"] = position
            captured["state"] = state
            captured["options"] = options
            return real(residual, incoming, position, state, params_value,
                        **options)

        with patch.object(impl.attention_sublayer, "_evaluate", side_effect=spy):
            actual = support.run(*args)
        support.assert_output(self, actual, wanted)
        self.assertEqual(captured["residual"], tuple(args[0]))
        self.assertEqual(captured["incoming"], tuple(args[1]))
        self.assertEqual(captured["position"], args[2])
        self.assertEqual(captured["state"], args[3])
        self.assertFalse(captured["options"].get("observe", False))


class WiringSensitivityTests(unittest.TestCase):
    """Every wrong wiring is completed and differs from its own baseline."""

    def test_ffn_using_wrong_residual_or_pre_completes_and_differs(self):
        args, wanted = support.baseline(3)
        correct = support.result(3)
        cases = (
            ("block-residual", args[0], wanted["attention_pre_bits"]),
            ("block-pre", wanted["attention_residual_bf16"], args[1]),
        )
        real = impl.ffn_sublayer.ffn
        for label, residual, pre in cases:
            with self.subTest(wiring=label):
                def faulty(_residual, _pre, *rest, **options):
                    return real(residual, pre, *rest, **options)

                with patch.object(impl.ffn_sublayer, "ffn",
                                  side_effect=faulty):
                    actual = support.run(*args)
                wrong = expected.ffn_output(residual, pre, args[4].ffn)
                wrong_wanted = dict(wanted)
                wrong_wanted["residual_bf16"] = wrong["output_bf16"]
                wrong_wanted["next_pre_bits"] = wrong["next_pre_bits"]
                support.assert_output(self, actual, wrong_wanted)
                self.assertNotEqual(
                    (actual.residual_bf16, actual.next_pre_bits),
                    (correct.residual_bf16, correct.next_pre_bits),
                )

    def test_omitted_and_duplicated_residual_complete_and_differ(self):
        args, wanted = support.baseline(3)
        correct = support.result(3)
        for fault in ("omit-residual", "duplicate-residual"):
            with self.subTest(fault=fault):
                def faulty_post(hidden, residual, post_bits, comb_bits,
                                _fault=fault):
                    return expected.post_output(
                        hidden, residual, post_bits, comb_bits, fault=_fault)

                with patch.object(impl.ffn_sublayer, "hc_post",
                                  side_effect=faulty_post):
                    actual = support.run(*args)
                wrong_output = expected.post_output(
                    wanted["ffn_moe_bf16"],
                    wanted["attention_residual_bf16"],
                    wanted["ffn_post_bits"], wanted["ffn_comb_bits"],
                    fault=fault,
                )
                wrong_wanted = dict(wanted)
                wrong_wanted["residual_bf16"] = wrong_output
                support.assert_output(self, actual, wrong_wanted)
                self.assertNotEqual(actual.residual_bf16,
                                    correct.residual_bf16)
                self.assertEqual(actual.next_pre_bits,
                                 correct.next_pre_bits)

    def test_returned_attention_pre_and_wrong_kv_complete_and_differ(self):
        args, wanted = support.baseline(3)
        correct = support.result(3)
        real_ffn = impl.ffn_sublayer.ffn
        real_attention = impl.attention_sublayer._evaluate

        def return_attention_pre(*arguments, **options):
            result = real_ffn(*arguments, **options)
            return dataclasses.replace(
                result, next_pre_bits=wanted["attention_pre_bits"])

        with patch.object(impl.ffn_sublayer, "ffn",
                          side_effect=return_attention_pre):
            returned = support.run(*args)
        self.assertEqual(returned.next_pre_bits, wanted["attention_pre_bits"])
        self.assertNotEqual(returned.next_pre_bits, correct.next_pre_bits)
        self.assertEqual(returned.residual_bf16, correct.residual_bf16)

        wrong_kv = tuple(args[3].swa_bf16[:HEAD_DIM])
        self.assertTrue(wrong_kv)
        self.assertNotEqual(wrong_kv, correct.current_kv_bf16)

        def wrong_current(*arguments, **options):
            result = real_attention(*arguments, **options)
            return dataclasses.replace(result, current_kv_bf16=wrong_kv)

        with patch.object(impl.attention_sublayer, "_evaluate",
                          side_effect=wrong_current):
            actual = support.run(*args)
        self.assertEqual(actual.current_kv_bf16, wrong_kv)
        self.assertNotEqual(actual.current_kv_bf16, correct.current_kv_bf16)
        self.assertEqual(actual.residual_bf16, correct.residual_bf16)
        self.assertEqual(actual.next_pre_bits, correct.next_pre_bits)
        support.assert_state(self, actual.state, wanted["state"])

    def test_wrong_ffn_norm_completes_and_differs(self):
        args, wanted = support.baseline(3)
        correct = support.result(3)
        collapsed = wanted["ffn_collapsed_bf16"]
        weight = tuple(args[4].ffn.norm_weight_bf16)
        wrong_weight = tuple(reversed(weight))
        cases = (
            ("bypass", tuple(collapsed), lambda x, _w: tuple(x)),
            ("wrong-weight", mhc_expected.expected_rms_norm(
                collapsed, wrong_weight)["output"],
             lambda x, _w: mhc_expected.expected_rms_norm(
                 tuple(x), wrong_weight)["output"]),
        )
        for label, normalized, seam in cases:
            with self.subTest(fault=label):
                wrong = expected.ffn_from_normalized(
                    normalized, wanted["attention_residual_bf16"],
                    args[4].ffn,
                    image_token=args[4].ffn.image_token,
                    bias_vl_bits=args[4].ffn.bias_vl_bits,
                )
                with patch.object(impl.ffn_sublayer, "rms_norm",
                                  side_effect=seam):
                    actual = support.run(*args)
                self.assertEqual(actual.residual_bf16, wrong["output_bf16"])
                self.assertEqual(actual.next_pre_bits, wrong["next_pre_bits"])
                self.assertNotEqual(actual.residual_bf16,
                                    correct.residual_bf16)
                self.assertEqual(actual.current_kv_bf16,
                                 correct.current_kv_bf16)


class LegalDomainTests(unittest.TestCase):
    def test_small_chain_is_finite_and_final_ffn_inf_is_kept(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        support.assert_output(self, ordinary, wanted)
        self.assertTrue(_is_finite_bf16(ordinary.residual_bf16))
        self.assertTrue(_is_finite_bf16(ordinary.current_kv_bf16))
        self.assertTrue(_is_finite_fp32(ordinary.next_pre_bits))
        real = impl.ffn_sublayer.ffn

        def legal_inf(*arguments, **options):
            result = real(*arguments, **options)
            return dataclasses.replace(
                result,
                output_bf16=_first_replaced(result.output_bf16, INF16),
            )

        with patch.object(impl.ffn_sublayer, "ffn",
                          side_effect=legal_inf):
            actual = support.run(*args)
        self.assertEqual(actual.residual_bf16[0], INF16)
        self.assertFalse(any(_is_nan16(value) for value in actual.residual_bf16))
        self.assertEqual(actual.next_pre_bits, wanted["next_pre_bits"])
        self.assertEqual(actual.current_kv_bf16, wanted["current_kv_bf16"])
        support.assert_state(self, actual.state, wanted["state"])
        from ratio1_attention_fixture import _assert_selection
        _assert_selection(self, actual.selection, wanted["selection"])

    def test_attention_seam_nonfinite_fails_in_ffn_without_delivery(self):
        args, wanted = support.baseline(3)
        real = impl.attention_sublayer._evaluate

        def inject(*arguments, **options):
            result = real(*arguments, **options)
            return dataclasses.replace(
                result,
                residual_bf16=_first_replaced(result.residual_bf16, INF16),
            )

        for observe in (False, True):
            with self.subTest(observe=observe):
                with patch.object(impl.attention_sublayer, "_evaluate",
                                  side_effect=inject), \
                        patch.object(impl, "Ratio1BlockOutput",
                                     side_effect=support.PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "Ratio1BlockTrace",
                                     side_effect=support.PartialResultPublished(
                                         "trace")):
                    with self.assertRaises(ValueError):
                        support.run(*args, observe=observe)
        retried = support.run(*args)
        support.assert_output(self, retried, wanted)


class PrecheckAndSnapshotTests(unittest.TestCase):
    def test_metadata_union_precedes_payload_for_every_role(self):
        base = support.baseline(3)[0]
        roles = support.active_roles(base)
        for role in roles:
            with self.subTest(role=role):
                values = support.get_role(base, role)
                variant = support.replace_role(
                    base, role, support.ExplodingPayload(len(values)))
                late = roles[(roles.index(role) + 1) % len(roles)]
                late_values = tuple(support.get_role(variant, late))[:-1]
                variant = support.replace_role(variant, late, late_values)
                support.assert_rejected_before_eval(
                    self, variant, (ValueError, TypeError))

    def test_late_ffn_material_precedes_attention_numeric(self):
        args, wanted = support.baseline(3, image_token=False)
        residual, incoming, position, state, params_value = args
        selected = set(wanted["moe_indices"])
        unselected = next(index for index in range(len(params_value.ffn.experts))
                          if index not in selected)
        expert = params_value.ffn.experts[unselected]
        broken_w2 = dataclasses.replace(
            expert.w2, scale_b=expert.w2.scale_b[:-1] + (0xFF,))
        broken_experts = list(params_value.ffn.experts)
        broken_experts[unselected] = dataclasses.replace(
            expert, w2=broken_w2)
        broken = dataclasses.replace(
            params_value,
            ffn=dataclasses.replace(
                params_value.ffn, experts=tuple(broken_experts)))
        support.assert_rejected_before_eval(
            self, (residual, incoming, position, state, broken), ValueError)

        unused_bias = dataclasses.replace(
            params_value,
            ffn=dataclasses.replace(
                params_value.ffn, image_token=False,
                bias_vl_bits=params_value.ffn.bias_vl_bits[:-1] + (INF32,)))
        support.assert_rejected_before_eval(
            self, (residual, incoming, position, state, unused_bias),
            ValueError)

        full_attention = params_value.attention.attention.attention
        bad_wq_b = dataclasses.replace(
            full_attention.wq_b,
            w_codes=full_attention.wq_b.w_codes[:-1] + (0x7F,))
        bad_full = dataclasses.replace(full_attention, wq_b=bad_wq_b)
        bad_runtime = dataclasses.replace(
            params_value.attention.attention, attention=bad_full)
        bad_attention = dataclasses.replace(
            params_value,
            attention=dataclasses.replace(
                params_value.attention, attention=bad_runtime))
        support.assert_rejected_before_eval(
            self, (residual, incoming, position, state, bad_attention),
            ValueError)

    def test_external_types_lengths_nonfinite_and_cross_shapes_reject_before_eval(self):
        base = support.baseline(3)[0]
        residual, incoming, position, state, params_value = base
        two_d = memoryview(bytearray(2 * len(residual))).cast(
            "H", shape=(len(residual), 1))
        cases = []

        def add(label, variant, error=ValueError, **options):
            cases.append((label, variant, error, options))

        add("residual-object", (object(), incoming, position, state,
                                params_value), TypeError)
        add("residual-2d", (two_d, incoming, position, state, params_value),
            TypeError)
        add("residual-length", (tuple(residual)[:-1], incoming, position,
                                state, params_value))
        add("residual-bool", (tuple(residual)[:-1] + (True,), incoming,
                              position, state, params_value), TypeError)
        add("residual-nonfinite", (tuple(residual)[:-1] + (INF16,), incoming,
                                   position, state, params_value))
        add("incoming-object", (residual, object(), position, state,
                                params_value), TypeError)
        add("incoming-length", (residual, tuple(incoming)[:-1], position, state,
                                params_value))
        add("incoming-bool", (residual, tuple(incoming)[:-1] + (True,), position,
                              state, params_value), TypeError)
        add("incoming-nonfinite", (residual, tuple(incoming)[:-1] + (INF32,),
                                   position, state, params_value))
        add("position-bool", (residual, incoming, True, state, params_value),
            TypeError)
        add("position-float", (residual, incoming, 3.0, state, params_value),
            TypeError)
        add("position-negative", (residual, incoming, -1, state, params_value))
        add("position-context", (residual, incoming, support.CONTEXT, state,
                                 params_value))
        add("position-mismatch", (residual, incoming, position + 1, state,
                                  params_value))
        add("state-object", (residual, incoming, position, object(),
                             params_value), TypeError)
        add("state-next-bool", (residual, incoming, position,
                                dataclasses.replace(state, next_position=True),
                                params_value), TypeError)
        add("state-next-negative", (residual, incoming, position,
                                    dataclasses.replace(state, next_position=-1),
                                    params_value))
        add("state-next-over", (residual, incoming, position,
                                dataclasses.replace(
                                    state, next_position=support.CONTEXT + 1),
                                params_value))
        add("state-main-packed", support.replace_role(
            base, "state.main_packed", state.main_packed[:-1]))
        add("state-main-scales", support.replace_role(
            base, "state.main_scales",
            _first_replaced(state.main_scales, 0x7F)))
        add("state-index-packed", support.replace_role(
            base, "state.index_packed", state.index_packed[:-1]))
        add("state-index-scales", support.replace_role(
            base, "state.index_scales",
            _first_replaced(state.index_scales, 0xFF)))
        add("state-swa-length", support.replace_role(
            base, "state.swa_bf16", state.swa_bf16[:-1]))
        add("state-swa-nonfinite", support.replace_role(
            base, "state.swa_bf16", _first_replaced(state.swa_bf16, INF16)))
        add("params-object", (residual, incoming, position, state, object()),
            TypeError)
        add("attention-object", _with_params(
            base, dataclasses.replace(params_value, attention=object())),
            TypeError)
        add("ffn-object", _with_params(
            base, dataclasses.replace(params_value, ffn=object())), TypeError)
        add("attention-hc-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    params_value.attention, hc=object()))), TypeError)
        for label, dim, error in (("attention-hc-dim-bool", True, TypeError),
                                  ("attention-hc-dim-zero", 0, ValueError),
                                  ("attention-hc-dim-wrong", D + 1, ValueError)):
            forged = support.forge_hc(
                params_value.attention.hc, dim=dim)
            add(label, _with_params(
                base, dataclasses.replace(
                    params_value,
                    attention=dataclasses.replace(
                        params_value.attention, hc=forged))), error)
        add("attention-norm-length", support.replace_role(
            base, "attention.norm_weight_bf16",
            params_value.attention.norm_weight_bf16[:-1]))
        add("attention-norm-nonfinite", support.replace_role(
            base, "attention.norm_weight_bf16",
            _first_replaced(params_value.attention.norm_weight_bf16, INF16)))
        add("runtime-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    params_value.attention, attention=object()))), TypeError)
        add("kv-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    params_value.attention,
                    attention=dataclasses.replace(
                        params_value.attention.attention, kv=object())))),
            TypeError)
        for role, value, error in (
                ("attention.attention.kv.wkv_weight_bf16", INF16, ValueError),
                ("attention.attention.kv.wk_weight_bf16", INF16, ValueError),
                ("attention.attention.attention.q_norm_weight_bf16", INF16,
                 ValueError),
                ("attention.attention.attention.sink_bits", NAN32, ValueError),
                ("attention.attention.attention.indexer.weights_proj_bf16",
                 INF16, ValueError),
                ("attention.attention.attention.wq_a.w_codes", 0x7F,
                 ValueError),
                ("attention.attention.attention.wq_a.scale_b", 0xFF,
                 ValueError),
                ("attention.attention.attention.wo_b.w_codes", 0x7F,
                 ValueError),
                ("attention.attention.attention.wo_a.weight_bf16", INF16,
                 ValueError)):
            add(role, support.replace_role(
                base, role, _first_replaced(support.get_role(base, role),
                                            value)), error)
        add("ffn-hc-object", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(params_value.ffn, hc_params=object()))),
            TypeError)
        for label, dim, error in (("ffn-hc-dim-bool", True, TypeError),
                                  ("ffn-hc-dim-wrong", D + 1, ValueError)):
            forged = support.forge_hc(params_value.ffn.hc_params, dim=dim)
            add(label, _with_params(
                base, dataclasses.replace(
                    params_value,
                    ffn=dataclasses.replace(
                        params_value.ffn, hc_params=forged))), error)
        add("ffn-norm-length", support.replace_role(
            base, "ffn.norm_weight_bf16",
            params_value.ffn.norm_weight_bf16[:-1]))
        add("ffn-norm-bool", support.replace_role(
            base, "ffn.norm_weight_bf16",
            _first_replaced(params_value.ffn.norm_weight_bf16, True)), TypeError)
        add("ffn-gate-object", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(params_value.ffn, gate=object()))),
            TypeError)
        add("ffn-gate-width", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn,
                    gate=dataclasses.replace(
                        params_value.ffn.gate, n=FFN_SHAPE[1] + 1)))), ValueError)
        add("ffn-gate-input", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn,
                    gate=dataclasses.replace(
                        params_value.ffn.gate, k=D + 1)))), ValueError)
        add("ffn-bias-length", support.replace_role(
            base, "ffn.bias_bits", params_value.ffn.bias_bits[:-1]))
        add("ffn-bias-nonfinite", support.replace_role(
            base, "ffn.bias_bits",
            _first_replaced(params_value.ffn.bias_bits, INF32)))
        add("ffn-image-bool", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(params_value.ffn, image_token=1))),
            TypeError)
        add("ffn-vl-length", support.replace_role(
            base, "ffn.bias_vl_bits", params_value.ffn.bias_vl_bits[:-1]))
        add("ffn-vl-nonfinite", support.replace_role(
            base, "ffn.bias_vl_bits",
            _first_replaced(params_value.ffn.bias_vl_bits, INF32)))
        add("ffn-experts-object", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(params_value.ffn, experts=object()))),
            TypeError)
        add("ffn-experts-count", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn,
                    experts=params_value.ffn.experts[:-1]))), ValueError)
        add("ffn-expert-type", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn,
                    experts=(object(),) + params_value.ffn.experts[1:]))),
            TypeError)
        add("ffn-expert-matrix-type", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn,
                    experts=(dataclasses.replace(
                        params_value.ffn.experts[0], w1=object()),) +
                    params_value.ffn.experts[1:]))), TypeError)
        expert = params_value.ffn.experts[0]
        add("ffn-expert-packed-length", support.replace_role(
            base, "ffn.experts.0.w1.w_packed", expert.w1.w_packed[:-1]))
        add("ffn-expert-scale-code", support.replace_role(
            base, "ffn.experts.0.w1.scale_b",
            _first_replaced(expert.w1.scale_b, 0xFF)))
        add("shared-object", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn, shared_w1=object()))), TypeError)
        add("shared-shape", _with_params(
            base, dataclasses.replace(
                params_value,
                ffn=dataclasses.replace(
                    params_value.ffn,
                    shared_w1=dataclasses.replace(
                        params_value.ffn.shared_w1, n=D + 32)))), ValueError)
        add("shared-length", support.replace_role(
            base, "ffn.shared_w1.w_codes",
            params_value.ffn.shared_w1.w_codes[:-1]))
        add("shared-code", support.replace_role(
            base, "ffn.shared_w1.w_codes",
            _first_replaced(params_value.ffn.shared_w1.w_codes, 0x7F)))
        add("shared-scale", support.replace_role(
            base, "ffn.shared_w1.scale_b",
            _first_replaced(params_value.ffn.shared_w1.scale_b, 0xFF)))
        add("shape-length", base, ValueError, shape=SHAPE[:-1])
        add("shape-bool", base, TypeError, shape=(True,) + SHAPE[1:])
        add("shape-heads", base, ValueError,
            shape=(SHAPE[0], SHAPE[1], 0) + SHAPE[3:])
        add("shape-head-dim", base, ValueError,
            shape=(SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:])
        add("shape-index-dim", base, ValueError, shape=SHAPE[:-1] + (32,))
        add("ffn-shape-length", base, ValueError, ffn_shape=FFN_SHAPE[:-1])
        add("ffn-shape-intermediate", base, ValueError,
            ffn_shape=(FFN_SHAPE[0] + 1, FFN_SHAPE[1]))
        add("ffn-shape-experts", base, ValueError,
            ffn_shape=(FFN_SHAPE[0], FFN_SHAPE[1] + 1))
        add("ffn-shape-bool", base, TypeError,
            ffn_shape=(True, FFN_SHAPE[1]))
        add("ffn-shape-noniterable", base, TypeError, ffn_shape=32)
        add("precision-bool", base, TypeError, max_precision=True)
        add("precision-zero", base, ValueError, max_precision=0)
        add("precision-high", base, ValueError, max_precision=12289)
        for label, variant, error, options in cases:
            with self.subTest(case=label, error=error.__name__):
                support.assert_rejected_before_eval(
                    self, variant, error, **options)
        for observe in (None, 1, "yes"):
            with self.subTest(observe=observe):
                with self.assertRaises(TypeError):
                    support.run(*base, observe=observe)

    def test_each_payload_is_snapshotted_once(self):
        args, wanted = support.baseline(3)
        roles = support.active_roles(args)
        for observe in (False, True):
            with self.subTest(observe=observe):
                sources = {
                    role: support.OnePassPayload(support.get_role(args, role))
                    for role in roles
                }
                variant = args
                for role, source in sources.items():
                    variant = support.replace_role(variant, role, source)
                actual = support.run(*variant, observe=observe)
                (support.assert_trace if observe else support.assert_output)(
                    self, actual, wanted)
                for role, source in sources.items():
                    self.assertEqual(source.reads, len(source), role)

    def test_snapshots_survive_attention_and_ffn_seam_mutation(self):
        args, wanted = support.baseline(3)
        for stage in ("attention", "ffn"):
            for observe in (False, True):
                with self.subTest(stage=stage, observe=observe):
                    variant = support.as_lists(args)
                    sources = [support.get_role(variant, role)
                               for role in support.active_roles(variant)]
                    fired = [False]
                    if stage == "attention":
                        real = impl.attention_sublayer._evaluate
                    else:
                        real = impl.ffn_sublayer.ffn

                    def mutate_then_run(*values, _real=real, **options):
                        if not fired[0]:
                            fired[0] = True
                            for source in sources:
                                source[:] = [0] * len(source)
                        return _real(*values, **options)

                    with patch.object(
                            impl.attention_sublayer if stage == "attention"
                            else impl.ffn_sublayer,
                            "_evaluate" if stage == "attention" else "ffn",
                            side_effect=mutate_then_run):
                        actual = support.run(*variant, observe=observe)
                    self.assertTrue(fired[0])
                    (support.assert_trace if observe else support.assert_output)(
                        self, actual, wanted)

    def test_cross_call_snapshot_is_fresh_and_materials_stay_unchanged(self):
        args, wanted = support.baseline(3)
        variant = support.as_lists(args)
        first = support.run(*variant)
        support.assert_output(self, first, wanted)
        residual_list = support.get_role(variant, "residual")
        incoming_list = support.get_role(variant, "incoming")
        norm_list = support.get_role(variant, "attention.norm_weight_bf16")
        residual_list[:] = [0x3F80 if index % 2 == 0 else 0xBF80
                            for index in range(len(residual_list))]
        incoming_list[:] = [0x3F800000, 0xBF000000, 0x3F000000, 0xBF800000]
        norm_list[:] = [0x3F80 if index % 2 == 0 else 0xBF80
                        for index in range(len(norm_list))]
        second_wanted = support.expected_step(*support.as_tuples(variant))
        second = support.run(*variant, observe=True)
        support.assert_trace(self, second, second_wanted)
        self.assertNotEqual(second.output.residual_bf16,
                            wanted["residual_bf16"])

        for kind in ("success", "rejection", "runtime"):
            with self.subTest(kind=kind):
                mutable = support.as_lists(args)
                before = support.payload_values(mutable)
                if kind == "success":
                    support.run(*mutable)
                elif kind == "rejection":
                    broken = support.replace_role(
                        mutable, "attention.norm_weight_bf16",
                        _first_replaced(
                            support.get_role(
                                mutable, "attention.norm_weight_bf16"),
                            INF16))
                    with self.assertRaises(ValueError):
                        support.run(*broken)
                else:
                    with patch.object(
                            impl.ffn_sublayer, "ffn",
                            side_effect=ValueError("P0065 injected runtime")):
                        with self.assertRaises(ValueError):
                            support.run(*mutable)
                self.assertEqual(support.payload_values(mutable), before)


class RuntimeBoundaryTests(unittest.TestCase):
    def test_attention_success_then_ffn_failure_publishes_nothing_and_retry(self):
        args, wanted = support.baseline(3)
        variant = support.as_lists(args)
        before = support.payload_values(variant)
        for observe in (False, True):
            for error in (ValueError("P0065 FFN input domain"),
                          ArithmeticError("P0065 exhausted")):
                with self.subTest(observe=observe, error=type(error).__name__):
                    fired = [False]
                    real = impl.attention_sublayer._evaluate

                    def attention_ran(*arguments, **options):
                        fired[0] = True
                        return real(*arguments, **options)

                    with patch.object(impl.attention_sublayer, "_evaluate",
                                      side_effect=attention_ran), \
                            patch.object(impl.ffn_sublayer, "ffn",
                                         side_effect=error), \
                            patch.object(
                                impl, "Ratio1BlockOutput",
                                side_effect=support.PartialResultPublished(
                                    "output")), \
                            patch.object(
                                impl, "Ratio1BlockTrace",
                                side_effect=support.PartialResultPublished(
                                    "trace")):
                        with self.assertRaises(type(error)):
                            support.run(*variant, observe=observe)
                    self.assertTrue(fired[0])
                    self.assertEqual(support.payload_values(variant), before)

        retried = support.run(*variant, observe=True)
        support.assert_trace(self, retried, wanted)
        self.assertEqual(support.payload_values(variant), before)

    def test_sub_layer_failures_propagate_without_result_or_trace(self):
        args, _ = support.baseline(3)
        for name, target, attribute in (
                ("attention", impl.attention_sublayer, "_evaluate"),
                ("ffn", impl.ffn_sublayer, "ffn")):
            error = ArithmeticError(f"{name} failed")
            for observe in (False, True):
                with self.subTest(stage=name, observe=observe):
                    with patch.object(target, attribute, side_effect=error), \
                            patch.object(
                                impl, "Ratio1BlockOutput",
                                side_effect=support.PartialResultPublished(
                                    "output")), \
                            patch.object(
                                impl, "Ratio1BlockTrace",
                                side_effect=support.PartialResultPublished(
                                    "trace")):
                        with self.assertRaises(ArithmeticError) as caught:
                            support.run(*args, observe=observe)
                    self.assertIs(caught.exception, error)


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants_and_public_wrapper_routes(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._MODEL_FFN_SHAPE, MODEL_FFN_SHAPE)
        self.assertEqual(impl._WINDOW, support.WINDOW)
        self.assertEqual(impl._DEFAULT_MAX_PRECISION, 12288)
        sentinel = object()
        values = tuple(object() for _ in range(5))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.ratio1_block_step(*values), sentinel)
            self.assertEqual(core.call_args.args, values)
            options = core.call_args.kwargs
            self.assertEqual(options.get("shape"), impl._MODEL_SHAPE)
            self.assertEqual(options.get("ffn_shape"), impl._MODEL_FFN_SHAPE)
            self.assertIs(options.get("observe"), False)
            self.assertNotIn("trace", options)
            core.reset_mock()
            self.assertIs(impl.trace_ratio1_block_step(*values), sentinel)
            self.assertEqual(core.call_args.args, values)
            options = core.call_args.kwargs
            self.assertEqual(options.get("shape"), impl._MODEL_SHAPE)
            self.assertEqual(options.get("ffn_shape"), impl._MODEL_FFN_SHAPE)
            self.assertIs(options.get("observe"), True)
            self.assertNotIn("trace", options)

    def test_public_same_core_probe_at_patched_small_shapes(self):
        args, wanted = support.baseline(3)
        with patch.object(impl, "_MODEL_SHAPE", SHAPE), \
                patch.object(impl, "_MODEL_FFN_SHAPE", FFN_SHAPE):
            ordinary = impl.ratio1_block_step(*args)
            traced = impl.trace_ratio1_block_step(*args)
        support.assert_output(self, ordinary, wanted)
        support.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)

    def test_controlled_full_model_shape_wiring_probe(self):
        """Script components at model dimensions; no numeric parity claim."""
        small, _ = support.baseline(3)
        small_attention, small_inputs = impl._snapshot_attention(
            small[4].attention, small[0], small[1], small[2], small[3],
            shape=SHAPE)
        small_ffn = impl._snapshot_ffn(
            small[4].ffn, hidden=SHAPE[0], ffn_shape=FFN_SHAPE)
        hidden = MODEL_SHAPE[0]
        head_dim = MODEL_SHAPE[3]
        position = 0
        residual = (0x3F21,) * (H * hidden)
        incoming = support.INCOMING
        state = support.empty_state()
        inputs = (residual, incoming, position, state)
        values = (*inputs, small[4])
        seam_residual = (0x3F11,) * (H * hidden)
        seam_pre = (0x3F000000,) * H
        current = (0x3E81,) * head_dim
        final_output = (0x3F31,) * (H * hidden)
        final_pre = (0x3F400000,) * H
        selection = support.result(3).selection
        attention_result = Ratio1AttentionSublayerOutput(
            state, seam_residual, seam_pre, current, selection)
        ffn_result = FfnOutput(final_output, final_pre)
        captured = {}
        ffn_fields = tuple(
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
            return small_attention, small_inputs

        def ffn_snapshot(*arguments, **options):
            self.assertEqual(arguments, (small[4].ffn,))
            self.assertEqual(options, {
                "hidden": hidden, "ffn_shape": MODEL_FFN_SHAPE})
            return small_ffn

        def attention_hook(*arguments, **options):
            captured["attention"] = options
            self.assertEqual(arguments, (*small_inputs, small_attention))
            self.assertFalse(options.get("observe", False))
            self.assertEqual(options.get("shape"), MODEL_SHAPE)
            return attention_result

        def ffn_hook(*arguments, **options):
            captured["ffn"] = options
            self.assertEqual(arguments, (
                seam_residual, seam_pre, *ffn_fields))
            self.assertEqual(options, {
                "image_token": small_ffn.image_token,
                "bias_vl_bits": small_ffn.bias_vl_bits})
            return ffn_result

        for entry, observe in ((impl.ratio1_block_step, False),
                               (impl.trace_ratio1_block_step, True)):
            with self.subTest(entry=entry.__name__):
                with patch.object(impl, "_attention_metadata",
                                  side_effect=attention_metadata), \
                        patch.object(impl, "_ffn_metadata",
                                     side_effect=ffn_metadata), \
                        patch.object(impl, "_snapshot_attention",
                                     side_effect=attention_snapshot), \
                        patch.object(impl, "_snapshot_ffn",
                                     side_effect=ffn_snapshot), \
                        patch.object(impl.attention_sublayer, "_evaluate",
                                     side_effect=attention_hook), \
                        patch.object(impl.ffn_sublayer, "ffn",
                                     side_effect=ffn_hook):
                    result = entry(*values)
                self.assertFalse(captured["attention"].get("observe", False))
                if observe:
                    self.assertEqual(result.output.residual_bf16, final_output)
                    self.assertEqual(result.output.next_pre_bits, final_pre)
                    self.assertEqual(result.attention_residual_bf16,
                                     seam_residual)
                    self.assertEqual(result.attention_pre_bits, seam_pre)
                else:
                    self.assertEqual(result.residual_bf16, final_output)
                    self.assertEqual(result.next_pre_bits, final_pre)
                    self.assertEqual(result.current_kv_bf16, current)
                captured.clear()
        self.assertEqual(len(seam_residual), H * hidden)
        self.assertEqual(len(current), head_dim)
        self.assertEqual(MODEL_FFN_SHAPE, (2304, 384))


class EnvironmentTests(unittest.TestCase):
    @staticmethod
    def decimal_state(context):
        return (context.prec, context.Emin, context.Emax, context.rounding,
                context.capitals, context.clamp, dict(context.traps),
                dict(context.flags))

    def test_python_float_environment_intersection_and_decimal_isolation(self):
        self.assertEqual(sys.float_info.radix, 2)
        self.assertEqual(sys.float_info.mant_dig, 53)
        self.assertEqual(sys.float_info.epsilon, 2 ** -52)
        self.assertEqual(struct.calcsize("<f"), 4)
        self.assertEqual(struct.calcsize("<d"), 8)

        def f32_bits(value):
            return struct.unpack("<I", struct.pack("<f", value))[0]

        self.assertEqual(f32_bits(1 + 2 ** -24), 0x3F800000)
        self.assertEqual(f32_bits(1 + 3 * 2 ** -24), 0x3F800002)
        smallest = struct.unpack("<f", struct.pack("<I", 1))[0]
        self.assertGreater(smallest, 0)
        self.assertTrue(math.isfinite(smallest))

        args, _ = support.baseline(3)
        context = decimal.getcontext()
        before = self.decimal_state(context)
        support.run(*args)
        reject = support.replace_role(
            support.as_lists(args), "attention.norm_weight_bf16",
            _first_replaced(support.get_role(
                args, "attention.norm_weight_bf16"), INF16))
        with self.assertRaises(ValueError):
            support.run(*reject)
        with patch.object(impl.ffn_sublayer, "ffn",
                          side_effect=ValueError("P0065 environment")):
            with self.assertRaises(ValueError):
                support.run(*args)
        self.assertEqual(self.decimal_state(context), before)

        tree = ast.parse(Path(impl.__file__).read_text(encoding="utf-8"))
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
        for module in modules:
            for forbidden in ("numpy", "torch", "tilelang", "triton", "cupy",
                              "decimal"):
                self.assertFalse(
                    module == forbidden or module.startswith(forbidden + "."),
                    module)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_unmatched_selection_and_unknown_suite_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "reference", "--case", "__p0065_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        with self.assertRaises(SystemExit) as raised:
            with contextlib.redirect_stderr(io.StringIO()):
                main(["--suite", "unknown"])
        self.assertEqual(raised.exception.code, 2)


SUITES = {
    "all": (CombinationTests, WiringSensitivityTests, LegalDomainTests,
            PrecheckAndSnapshotTests, RuntimeBoundaryTests,
            PublicRoutingTests, EnvironmentTests, HarnessTests),
    "reference": (CombinationTests, WiringSensitivityTests, LegalDomainTests,
                  PrecheckAndSnapshotTests, RuntimeBoundaryTests,
                  PublicRoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringSensitivityTests, LegalDomainTests),
    "contract": (PrecheckAndSnapshotTests, RuntimeBoundaryTests,
                 PublicRoutingTests, HarnessTests),
    "environment": (EnvironmentTests,),
}


main = support.make_main(
    MARKER, SUITES, "P0065 ratio-1 Full Block Python acceptance")


if __name__ == "__main__":
    sys.exit(main())
