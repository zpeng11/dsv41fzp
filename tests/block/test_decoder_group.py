#!/usr/bin/env python3
"""P0076 Python acceptance for the fixed layer.20..39 decoder group.

Numeric truth is rebuilt from the accepted test-side Full/Reuse/Reindex Block
expectations; ref/decoder_group.py and ref/reindex_block.py are never used as
their own oracles.  The suite keeps two real small chains (three steps from
empty history and three steps from a private position-127 pre-fill) across all
twenty layers, a four-layer compatibility wiring case, a six-layer
Full->Reuse->Reindex->Reuse wiring case, and group-boundary rejections.
Upstream layer/domain contracts are not re-proved here.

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
import reindex_attention_runtime_test_support as reindex_attention_support  # noqa: E402
import reindex_block_test_support as reindex_support  # noqa: E402
from ref import decoder_group as impl  # noqa: E402
from ref import reindex_block  # noqa: E402
from ref.candidate_indexer import CandidateIndexerOutput, CandidatePool  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402
from ref.ratio1_attention_runtime import Ratio1AttentionRuntimeState  # noqa: E402
from ref.ratio1_reuse_attention import Ratio1ReuseSelection  # noqa: E402
from ref.ratio1_reuse_attention_runtime import (  # noqa: E402
    Ratio1ReuseAttentionRuntimeState,
    Ratio1ReuseAttentionSharedHistory,
)
from ref.reindex_attention import ReindexAttentionSelection  # noqa: E402
from ref.reindex_attention_runtime import (  # noqa: E402
    ReindexAttentionOutput,
    ReindexAttentionRuntimeOutput,
    ReindexAttentionRuntimeState,
    ReindexAttentionRuntimeTrace,
    ReindexAttentionSharedHistory,
)

FULL_SHAPE = (32, 32, 1, 64, 1, 32, 1, 64)
REUSE_SHAPE = FULL_SHAPE[:6]
FFN_SHAPE = full_support.FFN_SHAPE
HEAD_DIM = FULL_SHAPE[3]
WINDOW = full_support.WINDOW
INCOMING = full_support.INCOMING
INITIAL = full_support.INITIAL
_LAYER_PLAN = (
    "full", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
)
_GROUP_PARAMS = None


def _reuse_params(variant=0):
    """Build one distinguishable text-only Reuse parameter group."""
    attention = reuse_attention_support.params(REUSE_SHAPE)
    ffn = reuse_support.ffn_params(image_token=False, bias_vl=True)
    if variant & 1:
        ffn = dataclasses.replace(
            ffn, bias_bits=tuple(reversed(ffn.bias_bits)))
    if variant & 2:
        ffn = dataclasses.replace(
            ffn, norm_weight_bf16=tuple(reversed(ffn.norm_weight_bf16)))
    return reuse_support.PARAMS_TYPE(attention=attention, ffn=ffn)


def group_params():
    """Return the complete fixed twenty-layer parameter tuples."""
    global _GROUP_PARAMS
    if _GROUP_PARAMS is None:
        _GROUP_PARAMS = impl.DecoderGroupParams(
            full=full_support.params(FULL_SHAPE, image_token=False),
            reuse=tuple(_reuse_params(index) for index in range(15)),
            reindex=tuple(
                reindex_support.params(FULL_SHAPE, bias_variant=index)
                for index in range(4)),
        )
    return _GROUP_PARAMS


def _prefix_counts(count):
    plan = _LAYER_PLAN[:count]
    return plan.count("reuse"), plan.count("reindex")


def prefix_params(count):
    """Return the first ``count`` layers of the fixed parameter tuples."""
    params = group_params()
    reuse, reindex = _prefix_counts(count)
    return impl.DecoderGroupParams(
        full=params.full, reuse=params.reuse[:reuse],
        reindex=params.reindex[:reindex],
    )


def empty_state():
    return impl.DecoderGroupState(
        full_support.empty_state(FULL_SHAPE),
        tuple(reuse_support.empty_state(REUSE_SHAPE) for _ in range(15)),
        tuple(reindex_support.empty_state() for _ in range(4)),
    )


def prefix_state(count):
    """Return the first ``count`` layers of the canonical empty state."""
    state = empty_state()
    reuse, reindex = _prefix_counts(count)
    return impl.DecoderGroupState(
        state.full, state.reuse[:reuse], state.reindex[:reindex],
    )


def prefilled_state(position=127):
    return impl.DecoderGroupState(
        full_support.fixture(position, shape=FULL_SHAPE)[3],
        tuple(reuse_attention_support.fixture(
            position, shape=REUSE_SHAPE, offset=index)[3]
            for index in range(15)),
        tuple(reindex_attention_support.fixture(
            position, shape=FULL_SHAPE, offset=index)[2]
            for index in range(4)),
    )


def expected_step(residual, incoming, position, wanted_state, params):
    """Rebuild the whole prefix from accepted layer expectations."""
    full_state, reuse_state_values, reindex_state_values = wanted_state
    full = full_support.expected_step(
        residual, incoming, position, full_state, params.full,
        shape=FULL_SHAPE,
    )
    shared = Ratio1ReuseAttentionSharedHistory(
        full["state"].main_packed, full["state"].main_scales)
    reindex_shared = ReindexAttentionSharedHistory(
        full["state"].main_packed, full["state"].main_scales,
        FullIndexerHistory(
            full["state"].index_packed, full["state"].index_scales),
    )
    pool_view = full["selection"]["pool"]
    pool = CandidatePool(
        pool_view["position"], pool_view["visible_rows"],
        tuple(pool_view["blocks"]),
    )
    selection = Ratio1ReuseSelection(
        pool.position, pool.visible_rows, tuple(full["selection"]["selected"]))
    residuals = [full["residual_bf16"]]
    pres = [full["next_pre_bits"]]
    currents = [full["current_kv_bf16"]]
    windows = [full["state"].swa_bf16]
    selected = [tuple(full["selection"]["selected"])]
    candidates = [tuple(pool.blocks)]
    reuse_states = []
    reindex_states = []
    reuse_index = 0
    reindex_index = 0
    plan = _LAYER_PLAN[:1 + len(params.reuse) + len(params.reindex)]
    for kind in plan[1:]:
        if kind == "reuse":
            layer = reuse_support.expected_step(
                residuals[-1], pres[-1], position,
                reuse_state_values[reuse_index], shared, selection,
                params.reuse[reuse_index], shape=REUSE_SHAPE)
            reuse_states.append(layer["state"])
            reuse_index += 1
            selected.append(tuple(selection.selected))
            candidates.append(())
        else:
            layer = reindex_support.expected_step(
                residuals[-1], pres[-1], position,
                reindex_state_values[reindex_index], reindex_shared, pool,
                params.reindex[reindex_index], shape=FULL_SHAPE)
            reindex_states.append(layer["state"])
            reindex_index += 1
            published = layer["selection"]
            selection = Ratio1ReuseSelection(
                published["position"], published["visible_rows"],
                tuple(published["selected"]),
            )
            selected.append(tuple(selection.selected))
            candidates.append(tuple(pool.blocks))
        residuals.append(layer["residual_bf16"])
        pres.append(layer["next_pre_bits"])
        currents.append(layer["current_kv_bf16"])
        windows.append(layer["state"].swa_bf16)
    return {
        "state": (full["state"], tuple(reuse_states), tuple(reindex_states)),
        "residual_bf16": residuals[-1],
        "next_pre_bits": pres[-1],
        "layer_residual_bf16": tuple(residuals),
        "layer_next_pre_bits": tuple(pres),
        "layer_current_kv_bf16": tuple(currents),
        "layer_state_swa_bf16": tuple(windows),
        "shared": shared,
        "selection": Ratio1ReuseSelection(
            pool.position, pool.visible_rows,
            tuple(full["selection"]["selected"])),
        "candidate_blocks": tuple(pool.blocks),
        "layer_selected": tuple(selected),
        "layer_candidate_blocks": tuple(candidates),
    }


def _full_state_fields(state):
    return (state.next_position, tuple(state.main_packed),
            tuple(state.main_scales), tuple(state.index_packed),
            tuple(state.index_scales), tuple(state.swa_bf16))


def _reindex_state_fields(state):
    return (state.next_position, tuple(state.swa_bf16))


def assert_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.DecoderGroupOutput)
    test.assertEqual(actual.residual_bf16, wanted["residual_bf16"])
    test.assertEqual(actual.next_pre_bits, wanted["next_pre_bits"])
    full, reuse, reindex = wanted["state"]
    test.assertEqual(_full_state_fields(actual.state.full),
                     _full_state_fields(full))
    test.assertEqual(len(actual.state.reuse), len(reuse))
    for layer, layer_wanted in zip(actual.state.reuse, reuse):
        test.assertEqual(
            (layer.next_position, tuple(layer.swa_bf16)),
            (layer_wanted.next_position, tuple(layer_wanted.swa_bf16)))
    test.assertEqual(len(actual.state.reindex), len(reindex))
    for layer, layer_wanted in zip(actual.state.reindex, reindex):
        test.assertEqual(_reindex_state_fields(layer),
                         _reindex_state_fields(layer_wanted))


def assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.DecoderGroupTrace)
    assert_output(test, actual.output, wanted)
    for name in ("layer_residual_bf16", "layer_next_pre_bits",
                 "layer_current_kv_bf16", "layer_state_swa_bf16",
                 "layer_selected", "layer_candidate_blocks"):
        test.assertEqual(getattr(actual, name), wanted[name], name)
    test.assertEqual(tuple(actual.shared.main_packed),
                     tuple(wanted["shared"].main_packed))
    test.assertEqual(tuple(actual.shared.main_scales),
                     tuple(wanted["shared"].main_scales))
    test.assertEqual(actual.selection, wanted["selection"])
    test.assertEqual(actual.candidate_blocks, wanted["candidate_blocks"])


def assert_layer_evidence(test, traced):
    """Check group selection reuse and same-step pool evidence per layer."""
    selected = traced.layer_selected
    candidates = traced.layer_candidate_blocks
    plan = _LAYER_PLAN[:len(selected)]
    test.assertEqual(len(candidates), len(plan))
    test.assertEqual(candidates[0], traced.candidate_blocks)
    for start in range(0, len(plan), 4):
        anchor = selected[start]
        for index in range(start, min(start + 4, len(plan))):
            test.assertEqual(selected[index], anchor,
                             f"layer {index} must use group selection")
    for index, kind in enumerate(plan):
        if kind == "reindex":
            test.assertEqual(candidates[index], traced.candidate_blocks)
        elif kind == "reuse":
            test.assertEqual(candidates[index], ())


def run_step(residual, incoming, position, state, params, observe=False):
    return impl._evaluate(
        residual, incoming, position, state, params, observe=observe,
        shape=FULL_SHAPE, ffn_shape=FFN_SHAPE)


class NumericChainTests(unittest.TestCase):
    def test_three_steps_from_empty_state(self):
        params = group_params()
        state = empty_state()
        wanted_state = (state.full, state.reuse, state.reindex)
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
            assert_layer_evidence(self, traced)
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
        wanted_state = (state.full, state.reuse, state.reindex)
        residual = full_support.fixture(127, shape=FULL_SHAPE)[0]
        for position in (127, 128, 129):
            wanted = expected_step(
                residual, INCOMING, position, wanted_state, params)
            traced = run_step(
                residual, INCOMING, position, state, params, observe=True)
            assert_trace(self, traced, wanted)
            assert_layer_evidence(self, traced)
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
            for layer, old in zip(ordinary.state.reindex, state.reindex):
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
    def test_four_layer_compatibility_prefix(self):
        params = prefix_params(4)
        state = prefix_state(4)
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
                             side_effect=reuse_hook), \
                patch.object(impl.reindex_block, "_evaluate",
                             side_effect=AssertionError("unexpected Reindex")):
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

    def test_reindex_pool_and_group_selection_wiring(self):
        params = prefix_params(6)
        state = prefix_state(6)
        residual, incoming = (0x3F00,), (0x3F000000,)
        full_state = Ratio1AttentionRuntimeState(1, (1,), (2,), (3,), (4,), (5,))
        selection = CandidateIndexerOutput(
            (0, 1), CandidatePool(0, 1, (7, 8)))
        full_result = impl.full_block.Ratio1BlockOutput(
            full_state, (0x3F10,), (0x3F100000,), (0x3E10,), selection)
        reuse_states = tuple(
            Ratio1ReuseAttentionRuntimeState(1, (10 + index,))
            for index in range(4))
        reuse_results = tuple(
            impl.reuse_block.Ratio1ReuseBlockOutput(
                reuse_states[index], (0x3F20 + index,),
                (0x3F200000 + index,), (0x3E20 + index,))
            for index in range(4))
        reindex_state = ReindexAttentionRuntimeState(1, (11,))
        reindex_result = reindex_block.ReindexBlockOutput(
            reindex_state, (0x3F30,), (0x3F300000,), (0x3E30,),
            ReindexAttentionSelection(0, 1, (6,)))
        reuse_calls = []
        reindex_calls = []

        def reuse_hook(*arguments, **options):
            reuse_calls.append((arguments, options))
            return reuse_results[len(reuse_calls) - 1]

        def reindex_hook(*arguments, **options):
            reindex_calls.append((arguments, options))
            return reindex_result

        with patch.object(impl.full_block, "_evaluate",
                          return_value=full_result), \
                patch.object(impl.reuse_block, "_evaluate",
                             side_effect=reuse_hook), \
                patch.object(impl.reindex_block, "_evaluate",
                             side_effect=reindex_hook):
            traced = run_step(residual, incoming, 0, state, params,
                              observe=True)
        self.assertEqual(len(reindex_calls), 1)
        self.assertEqual(len(reuse_calls), 4)
        arguments, options = reindex_calls[0]
        layer_residual, layer_pre, position, layer_state, shared, pool, \
            layer_params = arguments
        self.assertEqual((layer_residual, layer_pre, position),
                         ((0x3F22,), (0x3F200002,), 0))
        self.assertIs(layer_state, state.reindex[0])
        self.assertIs(layer_params, params.reindex[0])
        self.assertIs(pool, full_result.selection.pool)
        self.assertEqual(shared.main_packed, (1,))
        self.assertEqual(shared.main_scales, (2,))
        self.assertEqual((shared.index.packed, shared.index.scales),
                         ((3,), (4,)))
        self.assertEqual(options, {
            "observe": False, "shape": FULL_SHAPE,
            "ffn_shape": FFN_SHAPE, "max_precision": 12288})
        for index, (call_arguments, _options) in enumerate(reuse_calls):
            call_residual, call_pre, _, _, call_shared, call_selection, _ = \
                call_arguments
            self.assertIs(call_shared, reuse_calls[0][0][4])
            if index < 3:
                self.assertIs(call_selection, reuse_calls[0][0][5])
            else:
                self.assertEqual(
                    (call_selection.position, call_selection.visible_rows,
                     call_selection.selected),
                    (0, 1, (6,)))
            if index:
                self.assertEqual(
                    (call_residual, call_pre),
                    (reuse_results[index - 1].residual_bf16
                     if index < 3 else reindex_result.residual_bf16,
                     reuse_results[index - 1].next_pre_bits
                     if index < 3 else reindex_result.next_pre_bits))
            else:
                self.assertEqual((call_residual, call_pre),
                                 (full_result.residual_bf16,
                                  full_result.next_pre_bits))
        self.assertEqual(traced.layer_selected,
                         ((0, 1), (0, 1), (0, 1), (0, 1),
                          (6,), (6,)))
        self.assertEqual(traced.layer_candidate_blocks,
                         ((7, 8), (), (), (), (7, 8), ()))
        self.assertEqual(traced.output.residual_bf16, (0x3F23,))
        self.assertEqual(traced.output.next_pre_bits, (0x3F200003,))

    def test_public_entries_use_the_fixed_twenty_layer_plan(self):
        marker = object()
        state, params = empty_state(), group_params()
        with patch.object(impl, "_evaluate", return_value=marker) as evaluate:
            self.assertIs(
                impl.decoder_group_step(None, None, 0, state, params), marker)
            options = evaluate.call_args.kwargs
            self.assertEqual(options["shape"], impl._MODEL_SHAPE)
            self.assertEqual(options["ffn_shape"], impl._MODEL_FFN_SHAPE)
            self.assertFalse(options["observe"])
            self.assertIs(
                impl.trace_decoder_group_step(None, None, 0, state, params),
                marker)
            options = evaluate.call_args.kwargs
            self.assertEqual(options["shape"], impl._MODEL_SHAPE)
            self.assertTrue(options["observe"])

    def test_public_entries_reject_prefix_before_evaluation(self):
        state, params = prefix_state(6), prefix_params(6)
        with patch.object(
                impl, "_evaluate",
                side_effect=AssertionError("prefix reached evaluation")):
            for entry in (impl.decoder_group_step,
                          impl.trace_decoder_group_step):
                with self.assertRaises(ValueError):
                    entry(None, None, 0, state, params)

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
        vision_reindex = dataclasses.replace(
            params.reindex[0], ffn=dataclasses.replace(
                params.reindex[0].ffn, image_token=True))
        for variant in (
                dataclasses.replace(params, full=vision_full),
                dataclasses.replace(
                    params, reuse=(vision_reuse,) + params.reuse[1:]),
                dataclasses.replace(
                    params, reindex=(vision_reindex,) + params.reindex[1:])):
            with patch.object(
                    impl.full_block, "_evaluate",
                    side_effect=AssertionError("Full ran before reject")), \
                    patch.object(
                        impl.reuse_block, "_evaluate",
                        side_effect=AssertionError("Reuse ran before reject")), \
                    patch.object(
                        impl.reindex_block, "_evaluate",
                        side_effect=AssertionError("Reindex ran before reject")):
                with self.assertRaises(ValueError):
                    run_step(residual, incoming, 0, state, variant)

    def test_group_rejects_mismatched_layer_prefix_before_any_layer(self):
        params = prefix_params(6)
        state = prefix_state(20)
        with patch.object(
                impl.full_block, "_evaluate",
                side_effect=AssertionError("Full ran before reject")), \
                patch.object(
                    impl.reuse_block, "_evaluate",
                    side_effect=AssertionError("Reuse ran before reject")), \
                patch.object(
                    impl.reindex_block, "_evaluate",
                    side_effect=AssertionError("Reindex ran before reject")):
            with self.assertRaises(ValueError):
                run_step((0x3F00,), (0x3F000000,), 0, state, params)

    def test_group_rejects_wrong_reindex_state_type_before_any_layer(self):
        params = prefix_params(6)
        state = prefix_state(6)
        forged = dataclasses.replace(
            state, reindex=(object(),) + state.reindex[1:])
        with patch.object(
                impl.full_block, "_evaluate",
                side_effect=AssertionError("Full ran before reject")), \
                patch.object(
                    impl.reuse_block, "_evaluate",
                    side_effect=AssertionError("Reuse ran before reject")), \
                patch.object(
                    impl.reindex_block, "_evaluate",
                    side_effect=AssertionError("Reindex ran before reject")):
            with self.assertRaises(TypeError):
                run_step((0x3F00,), (0x3F000000,), 0, forged, params)


class ReindexBlockBoundaryTests(unittest.TestCase):
    def test_rejects_progress_mismatch_before_evaluation(self):
        _, position, state, shared, pool, _ = (
            reindex_attention_support.fixture(1, shape=FULL_SHAPE))
        residual = full_support.fixture(0, shape=FULL_SHAPE)[0]
        with self.assertRaises(ValueError):
            reindex_support.run(
                residual, INCOMING, position - 1, state, shared, pool,
                reindex_support.params(FULL_SHAPE), shape=FULL_SHAPE)

    def test_rejects_nonfinite_hidden_before_ffn(self):
        _, position, state, shared, pool, _ = (
            reindex_attention_support.fixture(0, shape=FULL_SHAPE))
        residual = full_support.fixture(0, shape=FULL_SHAPE)[0]
        params = reindex_support.params(FULL_SHAPE)
        for bad in (full_support.INF16, full_support.NAN16):
            attention = ReindexAttentionOutput(
                (bad,) * FULL_SHAPE[0],
                (0,) * FULL_SHAPE[3],
                ReindexAttentionSelection(position, position + 1, (0,)),
            )
            trace = ReindexAttentionRuntimeTrace(
                ReindexAttentionRuntimeOutput(state, attention),
                (0,) * FULL_SHAPE[1],
            )
            with patch.object(
                    reindex_block.runtime, "_reindex_attention_step",
                    return_value=trace), \
                    patch.object(
                        reindex_block.ffn_sublayer, "ffn",
                        side_effect=AssertionError("FFN ran on hidden")):
                with self.assertRaises(ValueError):
                    reindex_support.run(
                        residual, INCOMING, position, state, shared, pool,
                        params, shape=FULL_SHAPE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
