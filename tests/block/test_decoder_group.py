#!/usr/bin/env python3
"""P0074 Python acceptance for the fixed Full + three Reuse decoder group.

Numeric truth is rebuilt from the accepted test-side Full/Reuse Block
expectations; ref/decoder_group.py is never used as its own oracle.  The suite
keeps two real small chains (three steps from empty and three steps from a
private position-127 pre-fill), one pre-constructed wiring mock, and one
group-boundary text-token rejection.  Upstream layer/domain contracts are not
re-proved here.

Entry point:
    python3 tests/block/test_decoder_group.py
"""

import dataclasses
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

import ratio1_block_test_support as full_support  # noqa: E402
import ratio1_reuse_attention_sublayer_test_support as reuse_attention_support  # noqa: E402
import ratio1_reuse_block_test_support as reuse_support  # noqa: E402
from ref import decoder_group as impl  # noqa: E402
from ref.candidate_indexer import CandidateIndexerOutput, CandidatePool  # noqa: E402
from ref.ratio1_attention_runtime import Ratio1AttentionRuntimeState  # noqa: E402
from ref.ratio1_reuse_attention import Ratio1ReuseSelection  # noqa: E402
from ref.ratio1_reuse_attention_runtime import (  # noqa: E402
    Ratio1ReuseAttentionRuntimeState,
    Ratio1ReuseAttentionSharedHistory,
)

FULL_SHAPE = (32, 32, 1, 64, 1, 32, 1, 64)
REUSE_SHAPE = FULL_SHAPE[:6]
FFN_SHAPE = full_support.FFN_SHAPE
HEAD_DIM = FULL_SHAPE[3]
WINDOW = full_support.WINDOW
INCOMING = full_support.INCOMING
INITIAL = full_support.INITIAL


def _reuse_params(reverse_bias=False, reverse_norm=False):
    """Build one distinguishable text-only Reuse parameter group."""
    attention = reuse_attention_support.params(REUSE_SHAPE)
    ffn = reuse_support.ffn_params(image_token=False, bias_vl=True)
    if reverse_bias:
        ffn = dataclasses.replace(
            ffn, bias_bits=tuple(reversed(ffn.bias_bits)))
    if reverse_norm:
        ffn = dataclasses.replace(
            ffn, norm_weight_bf16=tuple(reversed(ffn.norm_weight_bf16)))
    return reuse_support.PARAMS_TYPE(attention=attention, ffn=ffn)


def group_params():
    return impl.DecoderGroupParams(
        full=full_support.params(FULL_SHAPE, image_token=False),
        reuse=(_reuse_params(), _reuse_params(reverse_bias=True),
               _reuse_params(reverse_norm=True)),
    )


def empty_state():
    return impl.DecoderGroupState(
        full_support.empty_state(FULL_SHAPE),
        tuple(reuse_support.empty_state(REUSE_SHAPE) for _ in range(3)),
    )


def prefilled_state(position=127):
    return impl.DecoderGroupState(
        full_support.fixture(position, shape=FULL_SHAPE)[3],
        tuple(reuse_attention_support.fixture(
            position, shape=REUSE_SHAPE, offset=index)[3]
            for index in range(3)),
    )


def expected_step(residual, incoming, position, state, params):
    """Rebuild the whole group from accepted Full/Reuse layer expectations."""
    full_state, reuse_state_values = state
    full = full_support.expected_step(
        residual, incoming, position, full_state, params.full,
        shape=FULL_SHAPE,
    )
    shared = Ratio1ReuseAttentionSharedHistory(
        full["state"].main_packed, full["state"].main_scales)
    pool = full["selection"]["pool"]
    selection = Ratio1ReuseSelection(
        pool["position"], pool["visible_rows"],
        full["selection"]["selected"])
    residuals = [full["residual_bf16"]]
    pres = [full["next_pre_bits"]]
    currents = [full["current_kv_bf16"]]
    windows = [full["state"].swa_bf16]
    reuse_states = []
    for layer_state, layer_params in zip(reuse_state_values, params.reuse):
        layer = reuse_support.expected_step(
            residuals[-1], pres[-1], position, layer_state, shared,
            selection, layer_params, shape=REUSE_SHAPE)
        reuse_states.append(layer["state"])
        residuals.append(layer["residual_bf16"])
        pres.append(layer["next_pre_bits"])
        currents.append(layer["current_kv_bf16"])
        windows.append(layer["state"].swa_bf16)
    return {
        "state": (full["state"], tuple(reuse_states)),
        "residual_bf16": residuals[-1],
        "next_pre_bits": pres[-1],
        "layer_residual_bf16": tuple(residuals),
        "layer_next_pre_bits": tuple(pres),
        "layer_current_kv_bf16": tuple(currents),
        "layer_state_swa_bf16": tuple(windows),
        "shared": shared,
        "selection": selection,
        "candidate_blocks": tuple(pool["blocks"]),
    }


def _full_state_fields(state):
    return (state.next_position, tuple(state.main_packed),
            tuple(state.main_scales), tuple(state.index_packed),
            tuple(state.index_scales), tuple(state.swa_bf16))


def assert_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.DecoderGroupOutput)
    test.assertEqual(actual.residual_bf16, wanted["residual_bf16"])
    test.assertEqual(actual.next_pre_bits, wanted["next_pre_bits"])
    full, reuse = wanted["state"]
    test.assertEqual(_full_state_fields(actual.state.full),
                     _full_state_fields(full))
    test.assertEqual(len(actual.state.reuse), 3)
    for layer, layer_wanted in zip(actual.state.reuse, reuse):
        test.assertEqual(
            (layer.next_position, tuple(layer.swa_bf16)),
            (layer_wanted.next_position, tuple(layer_wanted.swa_bf16)))


def assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.DecoderGroupTrace)
    assert_output(test, actual.output, wanted)
    for name in ("layer_residual_bf16", "layer_next_pre_bits",
                 "layer_current_kv_bf16", "layer_state_swa_bf16"):
        test.assertEqual(getattr(actual, name), wanted[name], name)
    test.assertEqual(tuple(actual.shared.main_packed),
                     tuple(wanted["shared"].main_packed))
    test.assertEqual(tuple(actual.shared.main_scales),
                     tuple(wanted["shared"].main_scales))
    test.assertEqual(actual.selection, wanted["selection"])
    test.assertEqual(actual.candidate_blocks, wanted["candidate_blocks"])


def run_step(residual, incoming, position, state, params, observe=False):
    return impl._evaluate(
        residual, incoming, position, state, params, observe=observe,
        shape=FULL_SHAPE, ffn_shape=FFN_SHAPE)


class NumericChainTests(unittest.TestCase):
    def test_three_steps_from_empty_state(self):
        params = group_params()
        state = empty_state()
        wanted_state = (state.full, state.reuse)
        residual = full_support.fixture(0, shape=FULL_SHAPE)[0]
        incoming = INITIAL
        for position in range(3):
            if position:
                incoming = INCOMING
            wanted = expected_step(
                residual, incoming, position, wanted_state, params)
            traced = run_step(
                residual, incoming, position, state, params, observe=True)
            assert_trace(self, traced, wanted)
            ordinary = traced.output
            self.assertNotEqual(ordinary.residual_bf16, tuple(residual))
            self.assertNotEqual(ordinary.next_pre_bits, tuple(incoming))
            self.assertGreater(len(set(ordinary.residual_bf16)), 1)
            state = ordinary.state
            wanted_state = wanted["state"]
            residual = ordinary.residual_bf16

    def test_three_steps_from_private_position_127(self):
        params = group_params()
        state = prefilled_state(127)
        wanted_state = (state.full, state.reuse)
        residual = full_support.fixture(127, shape=FULL_SHAPE)[0]
        for position in (127, 128, 129):
            wanted = expected_step(
                residual, INCOMING, position, wanted_state, params)
            traced = run_step(
                residual, INCOMING, position, state, params, observe=True)
            assert_trace(self, traced, wanted)
            ordinary = traced.output
            self.assertEqual(len(ordinary.state.full.swa_bf16),
                             (WINDOW - 1) * HEAD_DIM)
            self.assertEqual(ordinary.state.full.swa_bf16[:-HEAD_DIM],
                             state.full.swa_bf16[HEAD_DIM:])
            for layer, old in zip(ordinary.state.reuse, state.reuse):
                self.assertEqual(len(layer.swa_bf16),
                                 (WINDOW - 1) * HEAD_DIM)
                self.assertEqual(layer.swa_bf16[:-HEAD_DIM],
                                 old.swa_bf16[HEAD_DIM:])
            self.assertTrue(any(value != 0
                                for value in ordinary.residual_bf16))
            state = ordinary.state
            wanted_state = wanted["state"]
            residual = ordinary.residual_bf16


class WiringTests(unittest.TestCase):
    def test_full_material_and_previous_layer_seams_are_shared(self):
        params = group_params()
        state = empty_state()
        residual, incoming = (0x3F00,), (0x3F000000,)
        full_state = Ratio1AttentionRuntimeState(1, (1,), (2,), (3,), (4,), (5,))
        reuse_states = tuple(
            Ratio1ReuseAttentionRuntimeState(1, (10 + index,))
            for index in range(3))
        selection = CandidateIndexerOutput(
            (0, 1), CandidatePool(0, 1, (7, 8)))
        full_result = impl.full_block.Ratio1BlockOutput(
            full_state, (0x3F10,), (0x3F100000,), (0x3E10,), selection)
        reuse_results = tuple(
            impl.reuse_block.Ratio1ReuseBlockOutput(
                reuse_states[index], (0x3F20 + index,),
                (0x3F200000 + index,), (0x3E20 + index,))
            for index in range(3))
        full_calls = []
        reuse_calls = []

        def full_hook(*arguments, **options):
            full_calls.append((arguments, options))
            return full_result

        def reuse_hook(*arguments, **options):
            reuse_calls.append((arguments, options))
            return reuse_results[len(reuse_calls) - 1]

        with patch.object(impl.full_block, "_evaluate",
                          side_effect=full_hook), \
                patch.object(impl.reuse_block, "_evaluate",
                             side_effect=reuse_hook):
            traced = run_step(residual, incoming, 0, state, params,
                              observe=True)
        self.assertEqual(len(full_calls), 1)
        self.assertEqual(len(reuse_calls), 3)
        ordinary = traced.output
        self.assertEqual(ordinary.residual_bf16, (0x3F22,))
        self.assertEqual(ordinary.next_pre_bits, (0x3F200002,))
        self.assertEqual((ordinary.state.full, ordinary.state.reuse),
                         (full_state, reuse_states))
        self.assertEqual(traced.layer_current_kv_bf16,
                         ((0x3E10,), (0x3E20,), (0x3E21,), (0x3E22,)))
        self.assertEqual(traced.candidate_blocks, (7, 8))
        self.assertEqual(traced.selection,
                         Ratio1ReuseSelection(0, 1, (0, 1)))
        for index, (arguments, options) in enumerate(reuse_calls):
            layer_residual, layer_pre, position, layer_state, shared, \
                layer_selection, layer_params = arguments
            self.assertEqual(position, 0)
            self.assertIs(layer_state, state.reuse[index])
            self.assertIs(shared, reuse_calls[0][0][4])
            self.assertIs(layer_selection, reuse_calls[0][0][5])
            self.assertIs(layer_params, params.reuse[index])
            self.assertEqual(shared.main_packed, (1,))
            self.assertEqual(shared.main_scales, (2,))
            self.assertEqual(options, {
                "observe": False, "shape": REUSE_SHAPE,
                "ffn_shape": FFN_SHAPE, "max_precision": 12288})
            if index:
                self.assertEqual(layer_residual,
                                 reuse_results[index - 1].residual_bf16)
                self.assertEqual(layer_pre,
                                 reuse_results[index - 1].next_pre_bits)
            else:
                self.assertEqual(layer_residual, full_result.residual_bf16)
                self.assertEqual(layer_pre, full_result.next_pre_bits)

    def test_group_rejects_vision_params_before_any_layer(self):
        params = group_params()
        state = empty_state()
        residual, incoming = (0x3F00,), (0x3F000000,)
        vision_full = dataclasses.replace(
            params.full, ffn=dataclasses.replace(
                params.full.ffn, image_token=True))
        vision_reuse = dataclasses.replace(
            params.reuse[0], ffn=dataclasses.replace(
                params.reuse[0].ffn, image_token=True))
        for variant in (
                dataclasses.replace(params, full=vision_full),
                dataclasses.replace(
                    params, reuse=(vision_reuse,) + params.reuse[1:])):
            with patch.object(
                    impl.full_block, "_evaluate",
                    side_effect=AssertionError("Full ran before reject")), \
                    patch.object(
                        impl.reuse_block, "_evaluate",
                        side_effect=AssertionError("Reuse ran before reject")):
                with self.assertRaises(ValueError):
                    run_step(residual, incoming, 0, state, variant)


if __name__ == "__main__":
    unittest.main(verbosity=2)
