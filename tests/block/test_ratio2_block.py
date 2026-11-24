#!/usr/bin/env python3
"""P0077 directed Python acceptance for the ratio-2 Full/Reuse Blocks.

Numeric truth is rebuilt by ``ratio2_block_expected`` from accepted component
expectations; ``ref/ratio2_block`` is never used as its own oracle.  Coverage is
the new composition only: empty-history five steps, a position-127 pre-fill
three steps, the actual Attention-to-FFN handoff, Reuse borrowing the group's
main prefix and selection, and FFN failure leaving the state uncommitted.

Entry point:
    python3 tests/block/test_ratio2_block.py
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_runtime_expected as runtime_expected  # noqa: E402
import ratio2_block_expected as expected  # noqa: E402
import ratio2_block_test_support as support  # noqa: E402
from ref import ratio2_block as impl  # noqa: E402

SHAPE_FULL = support.SHAPE_FULL
SHAPE = support.SHAPE
FFN_SHAPE = support.FFN_SHAPE
HEAD_DIM = SHAPE[3]
WINDOW = support.WINDOW


def _state_fields(state):
    return tuple(getattr(state, name) for name in runtime_expected.STATE_FIELDS)


def assert_full_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.Ratio2BlockOutput)
    test.assertEqual(_state_fields(actual.state), _state_fields(wanted["state"]))
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)
    test.assertTrue(hasattr(actual.selection, "position"))
    test.assertEqual(actual.selection.position, wanted["selection"].position)
    test.assertEqual(actual.selection.visible_rows,
                     wanted["selection"].visible_rows)
    test.assertEqual(tuple(actual.selection.selected),
                     tuple(wanted["selection"].selected))


def assert_full_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.Ratio2BlockTrace)
    assert_full_output(test, actual.output, wanted)
    for name in ("attention_residual_bf16", "attention_pre_bits",
                 "collapsed_bf16", "normalized_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)


def assert_reuse_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.Ratio2ReuseBlockOutput)
    test.assertEqual(actual.state.next_position, wanted["state"].next_position)
    test.assertEqual(tuple(actual.state.swa_bf16), wanted["state"].swa_bf16)
    for name in ("residual_bf16", "next_pre_bits", "current_kv_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)


def assert_reuse_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.Ratio2ReuseBlockTrace)
    assert_reuse_output(test, actual.output, wanted)
    for name in ("attention_residual_bf16", "attention_pre_bits",
                 "collapsed_bf16", "normalized_bf16"):
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)


class FullBlockTests(unittest.TestCase):
    def test_five_steps_from_empty_history(self):
        params = support.full_params(SHAPE_FULL)
        state = support.empty_runtime_state(SHAPE_FULL)
        residual = support.residual(0, SHAPE_FULL)
        for position in range(5):
            with self.subTest(position=position):
                incoming = support.INITIAL if position == 0 else support.INCOMING
                wanted = expected.full_chain(
                    residual, incoming, position, state, params,
                    shape=SHAPE_FULL)
                traced = support.run_full(
                    residual, incoming, position, state, params, observe=True)
                assert_full_trace(self, traced, wanted)
                ordinary = support.run_full(
                    residual, incoming, position, state, params)
                assert_full_output(self, ordinary, wanted)
                self.assertEqual(traced.output, ordinary)
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM,
                )
                self.assertNotEqual(ordinary.residual_bf16, tuple(residual))
                self.assertNotEqual(ordinary.next_pre_bits, tuple(incoming))
                state = ordinary.state
                residual = ordinary.residual_bf16

    def test_three_steps_from_position_127(self):
        params = support.full_params(SHAPE_FULL)
        state = support.runtime_state(127, SHAPE_FULL)
        residual = support.residual(127, SHAPE_FULL)
        for position in (127, 128, 129):
            with self.subTest(position=position):
                wanted = expected.full_chain(
                    residual, support.INCOMING, position, state, params,
                    shape=SHAPE_FULL)
                traced = support.run_full(
                    residual, support.INCOMING, position, state, params,
                    observe=True)
                assert_full_trace(self, traced, wanted)
                ordinary = traced.output
                self.assertEqual(
                    len(ordinary.state.swa_bf16), (WINDOW - 1) * HEAD_DIM)
                self.assertEqual(
                    ordinary.state.swa_bf16[:-HEAD_DIM],
                    state.swa_bf16[HEAD_DIM:],
                )
                state = ordinary.state
                residual = ordinary.residual_bf16

    def test_ffn_failure_leaves_state_uncommitted(self):
        params = support.full_params(SHAPE_FULL)
        state = support.empty_runtime_state(SHAPE_FULL)
        residual = support.residual(0, SHAPE_FULL)
        before = _state_fields(state)
        with patch.object(
                impl.publish, "_evaluate",
                wraps=impl.publish._evaluate) as published, patch.object(
                impl.ffn_sublayer, "ffn",
                side_effect=RuntimeError("ffn failure")):
            with self.assertRaises(RuntimeError):
                support.run_full(
                    residual, support.INITIAL, 0, state, params)
        self.assertEqual(published.call_count, 1)
        self.assertEqual(_state_fields(state), before)
        self.assertEqual(state.next_position, 0)

    def test_ordinary_and_trace_share_one_core(self):
        params = support.full_params(SHAPE_FULL)
        state = support.runtime_state(3, SHAPE_FULL)
        residual = support.residual(3, SHAPE_FULL)
        wanted = expected.full_chain(
            residual, support.INCOMING, 3, state, params, shape=SHAPE_FULL)
        calls = {"publish": 0, "ffn": 0}
        real_publish = impl.publish._evaluate
        real_ffn = impl.ffn_sublayer.ffn

        def publish_core(*arguments, **options):
            calls["publish"] += 1
            return real_publish(*arguments, **options)

        def ffn_core(*arguments, **options):
            calls["ffn"] += 1
            return real_ffn(*arguments, **options)

        with patch.object(impl.publish, "_evaluate",
                          side_effect=publish_core), \
                patch.object(impl.ffn_sublayer, "ffn", side_effect=ffn_core):
            ordinary = support.run_full(
                residual, support.INCOMING, 3, state, params)
            traced = support.run_full(
                residual, support.INCOMING, 3, state, params, observe=True)
        assert_full_output(self, ordinary, wanted)
        assert_full_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(calls, {"publish": 2, "ffn": 2})


class ReuseBlockTests(unittest.TestCase):
    def test_five_steps_borrow_group_prefix_and_selection(self):
        params = support.reuse_params(SHAPE)
        state = support.empty_reuse_state(SHAPE)
        residual = support.residual(0, SHAPE_FULL)
        for position in range(5):
            with self.subTest(position=position):
                incoming = support.INITIAL if position == 0 else support.INCOMING
                shared = support.shared_at(position, SHAPE, variant=position)
                selected = support.selection(position, SHAPE_FULL, variant=position)
                wanted = expected.reuse_chain(
                    residual, incoming, position, state, shared, selected,
                    params, shape=SHAPE)
                traced = support.run_reuse(
                    residual, incoming, position, state, shared, selected,
                    params, observe=True)
                assert_reuse_trace(self, traced, wanted)
                ordinary = support.run_reuse(
                    residual, incoming, position, state, shared, selected,
                    params)
                assert_reuse_output(self, ordinary, wanted)
                self.assertEqual(traced.output, ordinary)
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM,
                )
                state = ordinary.state
                residual = ordinary.residual_bf16

    def test_reuse_consumes_the_borrowed_rows_and_selection(self):
        params = support.reuse_params(SHAPE)
        state = support.reuse_state(3, SHAPE)
        shared = support.shared_at(3, SHAPE, variant=1)
        selected = support.selection(3, SHAPE_FULL, variant=1)
        captured = {}
        real = impl.reuse._evaluate

        def spy(input_bf16, position, history, selection, params_value, **options):
            captured["position"] = position
            captured["history"] = history
            captured["selection"] = selection
            captured["params"] = params_value
            return real(input_bf16, position, history, selection,
                        params_value, **options)

        with patch.object(impl.reuse, "_evaluate", side_effect=spy):
            support.run_reuse(
                support.residual(3, SHAPE_FULL), support.INCOMING, 3, state,
                shared, selected, params,
            )
        history = captured["history"]
        self.assertIs(history.main_packed, shared.main_packed)
        self.assertIs(history.main_scales, shared.main_scales)
        self.assertIs(captured["selection"], selected)
        self.assertEqual(captured["position"], 3)
        self.assertEqual(tuple(history.swa_bf16), tuple(state.swa_bf16))
        self.assertIs(captured["params"], params.attention.attention)


if __name__ == "__main__":
    unittest.main(verbosity=2)
