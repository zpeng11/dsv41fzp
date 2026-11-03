#!/usr/bin/env python3
"""P0061 ratio-1 runtime numeric and seam acceptance.

All numeric truth comes from ``ratio1_attention_runtime_expected`` composed out
of the accepted P0057/P0058 expectation modules.  Each material is evaluated
once and cached; the ordinary and observing entries share that baseline.  The
long-history case is a single synthetic 513-row step, not a dense replay.  The
Reindex/Reuse tests are controlled descriptor probes: they do not execute a
second numeric chain.
"""

import ast
from dataclasses import replace
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_expected as candidate_expected  # noqa: E402
import ratio1_attention_runtime_expected as expected  # noqa: E402
import ratio1_attention_runtime_fixture as fixture  # noqa: E402
from ref.ratio1_reuse_attention import (  # noqa: E402
    _selection as reuse_selection,
    make_ratio1_reuse_selection,
)
from ref.reindex_indexer import _pool_slots  # noqa: E402

SHAPE = fixture.SHAPE
WINDOW, TOPK = expected.WINDOW, expected.TOPK
HEAD_DIM, INDEX_DIM = SHAPE[3], SHAPE[7]


def _step(position, *, early_index=False, variant=0, mutation=False):
    """Return the cached fixture, independent baseline and ordinary result."""
    key = (position, early_index, variant, mutation)
    if key not in _STEPS:
        state = fixture.synthetic_state(
            position, variant=variant, early_index=early_index)
        inputs = fixture.input_token(position)
        config = fixture.params(mutation=mutation)
        if early_index:
            config = replace(config, attention=replace(
                config.attention, indexer=replace(
                    config.attention.indexer,
                    weights_proj_bf16=(0,) * (SHAPE[6] * SHAPE[0]),
                ),
            ))
        baseline = fixture.wanted(inputs, position, state, config)
        actual = fixture.run(inputs, position, state, config)
        _STEPS[key] = SimpleNamespace(
            inputs=inputs, state=state, params=config, wanted=baseline,
            actual=actual)
    return _STEPS[key]


def _traced(position, *, early_index=False, variant=0, mutation=False):
    key = (position, early_index, variant, mutation)
    if key not in _TRACES:
        case = _step(position, early_index=early_index, variant=variant,
                     mutation=mutation)
        _TRACES[key] = fixture.run(
            case.inputs, position, case.state, case.params, observe=True)
    return _TRACES[key]


def _fault(position, fault, *, early_index=False, variant=0, mutation=False):
    key = (position, fault, early_index, variant, mutation)
    if key not in _FAULTS:
        case = _step(position, early_index=early_index, variant=variant,
                     mutation=mutation)
        _FAULTS[key] = fixture.wanted(
            case.inputs, position, case.state, case.params, fault=fault)
    return _FAULTS[key]


_STEPS = {}
_TRACES = {}
_FAULTS = {}


class NumericTests(unittest.TestCase):
    def test_empty_state_four_step_chain_advances_state_and_dual_rows(self):
        state = fixture.empty_state()
        config = fixture.params()
        for position in range(4):
            with self.subTest(position=position):
                inputs = fixture.input_token(position)
                wanted = fixture.wanted(inputs, position, state, config)
                ordinary = fixture.run(inputs, position, state, config)
                traced = fixture.run(inputs, position, state, config,
                                     observe=True)
                fixture.assert_output(self, ordinary, wanted)
                fixture.assert_trace(self, traced, wanted)
                self.assertEqual(traced.output, ordinary)
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(len(ordinary.state.main_packed),
                                 (position + 1) * HEAD_DIM // 2)
                self.assertEqual(len(ordinary.state.index_packed),
                                 (position + 1) * INDEX_DIM // 2)
                self.assertEqual(len(ordinary.state.swa_bf16),
                                 min(position + 1, WINDOW - 1) * HEAD_DIM)
                selection = ordinary.attention.selection
                self.assertEqual(selection.pool.position, position)
                self.assertEqual(selection.pool.visible_rows, position + 1)
                self.assertEqual(
                    ordinary.state.main_packed[:len(state.main_packed)],
                    tuple(state.main_packed))
                self.assertEqual(
                    ordinary.state.index_packed[:len(state.index_packed)],
                    tuple(state.index_packed))
                if position == 0:
                    self.assertEqual(ordinary.state.swa_bf16,
                                     ordinary.attention.current_kv_bf16)
                    self.assertEqual(selection.selected, (0,))
                state = ordinary.state

    def test_ordinary_and_trace_share_one_step_core(self):
        case = _step(2)
        traced = _traced(2)
        fixture.assert_output(self, case.actual, case.wanted)
        fixture.assert_trace(self, traced, case.wanted)
        self.assertEqual(traced.output, case.actual)
        self.assertEqual(traced.qr_bf16, case.wanted["qr_bf16"])
        self.assertEqual(len(traced.qr_bf16), SHAPE[1])
        self.assertNotEqual(traced.qr_bf16, case.inputs)

    def test_new_dual_rows_commit_at_p_and_pool_publishes_visible_prefix(self):
        case = _step(2)
        produced = case.wanted["rows"]["output"]
        state = case.actual.state
        previous = case.state
        self.assertEqual(
            state.main_packed,
            tuple(previous.main_packed) + tuple(produced["main_packed"]))
        self.assertEqual(
            state.main_scales,
            tuple(previous.main_scales) + tuple(produced["main_scales"]))
        self.assertEqual(
            state.index_packed,
            tuple(previous.index_packed) + tuple(produced["index_packed"]))
        self.assertEqual(
            state.index_scales,
            tuple(previous.index_scales) + tuple(produced["index_scales"]))
        self.assertEqual(state.next_position, 3)
        selection = case.actual.attention.selection
        self.assertEqual(selection.selected, tuple(range(3)))
        self.assertEqual(selection.pool.position, 2)
        self.assertEqual(selection.pool.visible_rows, 3)
        self.assertEqual(
            state.swa_bf16[-HEAD_DIM:],
            case.actual.attention.current_kv_bf16)
        self.assertEqual(len(state.swa_bf16), 3 * HEAD_DIM)

    def test_window_first_eviction_drops_the_oldest_local_row(self):
        case = _step(WINDOW - 1)
        fixture.assert_output(self, case.actual, case.wanted)
        old = tuple(case.state.swa_bf16)
        current = case.actual.attention.current_kv_bf16
        committed = tuple(case.actual.state.swa_bf16)
        self.assertEqual(len(old), (WINDOW - 1) * HEAD_DIM)
        self.assertEqual(len(committed), (WINDOW - 1) * HEAD_DIM)
        self.assertEqual(committed, old[HEAD_DIM:] + tuple(current))
        self.assertNotEqual(committed, old)
        self.assertEqual(committed[:HEAD_DIM], old[HEAD_DIM:2 * HEAD_DIM])
        self.assertEqual(committed[-HEAD_DIM:], current)

    def test_above_topk_history_selects_exactly_k_rows_and_wider_pool(self):
        position = TOPK
        case = _step(position, early_index=True)
        fixture.assert_output(self, case.actual, case.wanted)
        rows = position + 1
        selection = case.actual.attention.selection
        selected = selection.selected
        self.assertEqual(len(selected), TOPK)
        self.assertEqual(selected, tuple(range(TOPK)))
        self.assertNotIn(position, selected)
        self.assertEqual(selection.pool.position, position)
        self.assertEqual(selection.pool.visible_rows, rows)
        blocks = tuple(selection.pool.blocks)
        block_count = (rows + candidate_expected.BLOCK_SIZE - 1) // \
            candidate_expected.BLOCK_SIZE
        self.assertEqual(len(blocks), block_count)
        self.assertEqual(blocks[-1], block_count - 1)
        self.assertEqual(
            blocks,
            candidate_expected.select_blocks(
                case.wanted["attention"]["_selection_block_score_bf16"], rows))
        from_selected = candidate_expected.blocks_from_selected(selected, rows)
        self.assertNotEqual(blocks, from_selected)
        self.assertEqual(_pool_slots(position, selection.pool),
                         tuple(range(rows)))
        state = case.actual.state
        self.assertEqual(state.next_position, rows)
        self.assertEqual(len(state.main_packed), rows * HEAD_DIM // 2)
        self.assertEqual(len(state.index_packed), rows * INDEX_DIM // 2)
        self.assertEqual(len(state.swa_bf16), (WINDOW - 1) * HEAD_DIM)

    def test_expectation_module_has_no_runtime_dependency(self):
        source = Path(expected.__file__).read_text(encoding="utf-8")
        imported = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        self.assertFalse([name for name in imported
                          if name == "ref" or name.startswith("ref.")])
        self.assertFalse([name for name in imported
                          if "ratio1_attention_runtime" in name])

    def test_strong_material_runtime_matches_fault_rule_correct_baseline(self):
        case = _step(2, mutation=True)
        fixture.assert_output(self, case.actual, case.wanted)

    def test_stale_current_row_changes_delivered_output(self):
        correct = _step(2, mutation=True).wanted
        faulty = _fault(2, "stale-current-row", mutation=True)
        self.assertFalse(expected.state_differs(faulty, correct))
        self.assertTrue(expected.output_differs(faulty, correct))

    def test_stale_prefix_changes_delivered_output(self):
        correct = _step(2, mutation=True).wanted
        faulty = _fault(2, "stale-prefix", mutation=True)
        self.assertFalse(expected.state_differs(faulty, correct))
        self.assertTrue(expected.output_differs(faulty, correct))

    def test_wrong_selection_changes_consumed_or_published_slots(self):
        correct = _step(2).wanted
        faulty = _fault(2, "wrong-selection")
        self.assertFalse(expected.state_differs(faulty, correct))
        self.assertNotEqual(
            faulty["attention"]["output"]["selection"]["selected"],
            correct["attention"]["output"]["selection"]["selected"])
        self.assertTrue(expected.output_differs(faulty, correct))

    def test_pool_from_selection_changes_published_blocks(self):
        position = TOPK
        case = _step(position, early_index=True)
        correct = case.wanted
        faulty = _fault(position, "pool-from-selection", early_index=True)
        correct_pool = correct["attention"]["output"]["selection"]["pool"]
        faulty_pool = faulty["attention"]["output"]["selection"]["pool"]
        self.assertNotEqual(faulty_pool["blocks"], correct_pool["blocks"])
        self.assertEqual(
            faulty_pool["blocks"],
            candidate_expected.blocks_from_selected(
                correct["attention"]["output"]["selection"]["selected"],
                position + 1))
        self.assertEqual(faulty_pool["position"], correct_pool["position"])
        self.assertEqual(faulty_pool["visible_rows"],
                         correct_pool["visible_rows"])
        self.assertEqual(
            faulty["attention"]["output"]["selection"]["selected"],
            correct["attention"]["output"]["selection"]["selected"])
        self.assertEqual(faulty["attention"]["output"]["hidden_bf16"],
                         correct["attention"]["output"]["hidden_bf16"])
        self.assertEqual(faulty["attention"]["output"]["current_kv_bf16"],
                         correct["attention"]["output"]["current_kv_bf16"])
        self.assertFalse(expected.state_differs(faulty, correct))

    def test_window_not_rolled_changes_committed_window(self):
        position = WINDOW - 1
        case = _step(position)
        faulty = _fault(position, "window-not-rolled")
        self.assertTrue(expected.state_differs(faulty, case.wanted))
        self.assertEqual(faulty["state"].swa_bf16,
                         tuple(case.state.swa_bf16))
        self.assertEqual(faulty["state"].next_position,
                         case.wanted["state"].next_position)
        self.assertEqual(faulty["attention"]["output"],
                         case.wanted["attention"]["output"])

    def test_published_pool_is_accepted_by_reindex_and_selection_by_reuse(self):
        """Controlled descriptor seams only; no Reindex/Reuse arithmetic runs."""
        case = _step(2)
        output = case.actual.attention
        pool = output.selection.pool
        self.assertEqual(_pool_slots(2, pool), (0, 1, 2))
        selection = make_ratio1_reuse_selection(output)
        self.assertEqual(selection.position, pool.position)
        self.assertEqual(selection.visible_rows, pool.visible_rows)
        self.assertEqual(selection.selected, output.selection.selected)
        self.assertEqual(reuse_selection(selection, 2, 3), 3)


__all__ = ("NumericTests",)
