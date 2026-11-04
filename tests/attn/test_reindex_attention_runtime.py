#!/usr/bin/env python3
"""P0062 Reindex main-attention runtime Python-reference acceptance.

Truth comes only from ``reindex_attention_runtime_test_support``, which
rebuilds one step from the accepted test-side Reindex closure and applies the
new progress/window rule.  This file adds the runtime-only checks: the
two-field state, the borrowed shared descriptor, the single private ordinary/
trace core, the same-execution qr observation, step-to-step commitment, the
window boundaries, a sparse long pool, selected-only main decoding, completed
wrong-material comparisons, precheck ordering and late-failure retry.

Entry points:
    python3 tests/attn/test_reindex_attention_runtime.py
    python3 tests/attn/test_reindex_attention_runtime.py --suite combination
    python3 tests/attn/test_reindex_attention_runtime.py --suite contract
    python3 tests/attn/test_reindex_attention_runtime.py --suite sensitivity
    python3 tests/attn/test_reindex_attention_runtime.py --case <name substring>
"""

import ast
import contextlib
import dataclasses
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import reindex_attention_expected as expected  # noqa: E402
import reindex_attention_runtime_test_support as support  # noqa: E402
from ref import reindex_attention as old_impl  # noqa: E402
from ref import reindex_attention_runtime as impl  # noqa: E402

MARKER = "P0062_REINDEX_ATTENTION_RUNTIME_CASES"
MODEL_SHAPE = support.MODEL_SHAPE
SHAPE = support.SHAPE
WINDOW, TOPK = support.WINDOW, support.TOPK
CONTEXT = support.CONTEXT
INF16, INF32 = 0x7F80, 0x7F800000
NAN16, NAN32 = 0x7FC1, 0x7FC00001
OLD_TRACE_FIELDS = tuple(
    name for name in expected.TRACE_FIELDS
    if name not in support.TRACE_FIELDS)



class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


def _with(args, index, value):
    values = list(args)
    values[index] = value
    return tuple(values)


def _evaluation_targets():
    return support.targets("_project", "_consume", "_select")


def _selection_targets(test):
    targets = support.targets("_select")
    if not targets:
        test.fail("the core exposes no selection seam")
    return targets


def _mapping_targets(test):
    targets = support.targets("_compact_selected")
    if not targets:
        test.fail("the core exposes no compact-selection mapping seam")
    return targets


def _decode_targets(test, name):
    targets = support.targets(name)
    if not targets:
        test.fail(f"the core exposes no {name} seam")
    return targets


def _rejected_before_evaluation(test, args, error, **options):
    guard = PrematureEvaluation("numeric stage reached before rejection")
    targets = _evaluation_targets()
    if not targets:
        test.fail("the core exposes no numeric evaluation seam")
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(patch.object(owner, name, side_effect=guard))
        with test.assertRaises(error):
            support.run(*args, **options)


@contextlib.contextmanager
def _selection_patch(test, selected):
    targets = _selection_targets(test)
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(patch.object(
                owner, name, side_effect=lambda *a, **k: tuple(selected)))
        yield


@contextlib.contextmanager
def _mapping_patch(test):
    targets = _mapping_targets(test)

    def replacement(slots, selected, *args, **options):
        del args, options
        return tuple((slot - 1) % len(slots) for slot in selected)

    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(patch.object(
                owner, name, side_effect=replacement))
        yield


@contextlib.contextmanager
def _decode_patch(test, name, values):
    targets = _decode_targets(test, name)
    with contextlib.ExitStack() as stack:
        for owner, attribute in targets:
            stack.enter_context(patch.object(
                owner, attribute,
                side_effect=lambda *a, **k: SimpleNamespace(data=values)))
        yield


class NumericTests(unittest.TestCase):
    def test_first_step_empty_window_and_current_row(self):
        args, wanted = support.baseline(0)
        trace = support.run(*args)
        support.assert_trace(self, trace, wanted)
        output = trace.output
        selection = output.attention.selection
        self.assertEqual(
            (selection.position, selection.visible_rows, selection.selected),
            (0, 1, (0,)))
        head_dim = SHAPE[3]
        self.assertEqual(output.state.next_position, 1)
        self.assertEqual(output.state.swa_bf16,
                         output.attention.current_kv_bf16)
        self.assertEqual(len(output.state.swa_bf16), head_dim)
        self.assertEqual(len(trace.qr_bf16), SHAPE[1])

    def test_positions_zero_one_two_seven(self):
        head_dim = SHAPE[3]
        for position in (0, 1, 2, 7):
            with self.subTest(position=position):
                args, wanted = support.baseline(position)
                trace = support.run(*args)
                support.assert_trace(self, trace, wanted)
                rows = position + 1
                selection = trace.output.attention.selection
                self.assertEqual(selection.position, position)
                self.assertEqual(selection.visible_rows, rows)
                selected = selection.selected
                self.assertEqual(len(selected), min(TOPK, rows))
                self.assertEqual(selected, tuple(sorted(set(selected))))
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                committed = trace.output.state
                self.assertEqual(committed.next_position, position + 1)
                self.assertEqual(
                    len(committed.swa_bf16),
                    min(position + 1, WINDOW - 1) * head_dim)

    def test_continuous_progression_uses_committed_state(self):
        head_dim = SHAPE[3]
        state = support.runtime_state(support.empty_state())
        for position in range(4):
            with self.subTest(position=position):
                args = support.fixture(position, state=state)
                wanted = support.wanted(*args)
                trace = support.run(*args)
                support.assert_trace(self, trace, wanted)
                old_swa = state.swa_bf16
                current = trace.output.attention.current_kv_bf16
                keep = min(position + 1, WINDOW - 1)
                rolled = ((old_swa + current)[-keep * head_dim:]
                          if keep else ())
                self.assertEqual(trace.output.state.swa_bf16, rolled)
                self.assertEqual(
                    support.runtime_state(wanted["state"]).swa_bf16,
                    trace.output.state.swa_bf16)
                state = trace.output.state

    def test_window_boundaries_first_eviction_and_cross_window(self):
        head_dim = SHAPE[3]
        for position in (125, 126, 127, 128, 129):
            with self.subTest(position=position):
                args, wanted = support.baseline(position)
                trace = support.run(*args)
                support.assert_trace(self, trace, wanted)
                state = args[2]
                self.assertEqual(
                    len(state.swa_bf16),
                    min(position, WINDOW - 1) * head_dim)
                current = trace.output.attention.current_kv_bf16
                keep = min(position + 1, WINDOW - 1)
                rolled = ((state.swa_bf16 + current)[-keep * head_dim:]
                          if keep else ())
                self.assertEqual(trace.output.state.swa_bf16, rolled)
                self.assertEqual(
                    len(trace.output.state.swa_bf16), keep * head_dim)
                if min(position, WINDOW - 1) + 1 > WINDOW - 1:
                    self.assertEqual(
                        trace.output.state.swa_bf16,
                        state.swa_bf16[head_dim:] + current)
                    self.assertNotEqual(
                        trace.output.state.swa_bf16,
                        state.swa_bf16 + current)

    def test_selection_exceeds_topk(self):
        args, wanted = support.baseline(512, early_index=True)
        trace = support.run(*args)
        support.assert_trace(self, trace, wanted)
        selection = trace.output.attention.selection
        self.assertEqual(selection.position, 512)
        self.assertEqual(selection.visible_rows, 513)
        self.assertEqual(len(selection.selected), TOPK)
        self.assertEqual(selection.selected, tuple(range(TOPK)))

    def test_noncontiguous_global_slots_are_published(self):
        """Controlled selection: formal slots stay global, not compact rows."""
        args, _ = support.baseline(520)
        selected = tuple(range(1, TOPK + 1))
        self.assertNotEqual(selected, tuple(range(TOPK)))
        wrong = support.wanted(*args, selection=selected)
        with _selection_patch(self, selected):
            trace = support.run(*args)
        support.assert_trace(self, trace, wrong)
        selection = trace.output.attention.selection
        slots = expected.pool_slots(520, args[4])
        self.assertEqual(slots, tuple(range(521)))
        self.assertEqual(selection.position, 520)
        self.assertEqual(selection.visible_rows, 521)
        self.assertEqual(selection.selected, selected)
        self.assertEqual(len(selection.selected), TOPK)
        self.assertTrue(all(slot in slots for slot in selection.selected))
        self.assertGreaterEqual(max(selection.selected), TOPK)

    def test_candidate_last_block_is_truncated_by_visible_rows(self):
        args, wanted = support.baseline(513)
        trace = support.run(*args)
        support.assert_trace(self, trace, wanted)
        slots = expected.pool_slots(513, args[4])
        self.assertEqual(len(slots), 514)
        self.assertEqual(slots[-1], 513)
        self.assertEqual(args[4].blocks[-1], 64)
        selection = trace.output.attention.selection
        self.assertEqual(selection.visible_rows, 514)
        self.assertLessEqual(max(selection.selected), 513)
        self.assertEqual(len(selection.selected), TOPK)
        self.assertEqual(len(args[3].main_packed), 514 * SHAPE[3] // 2)
        self.assertEqual(len(args[3].index.packed), 514 * SHAPE[7] // 2)

    def test_same_execution_qr_and_single_projection(self):
        args, wanted = support.baseline(3)
        targets = support.targets("_project", "_consume", "_select")
        records = {"_project": 0, "_consume": 0, "_select": 0,
                   "qr": None, "selected_qr": None}
        self.assertEqual({name for _, name in targets},
                         {"_project", "_consume", "_select"})
        with contextlib.ExitStack() as stack:
            for owner, name in targets:
                real = getattr(owner, name)

                def counted(*values, _real=real, _name=name, **options):
                    records[_name] += 1
                    if _name == "_select":
                        records["selected_qr"] = values[1]
                    result = _real(*values, **options)
                    if _name == "_project":
                        records["qr"] = result[0]
                    return result

                stack.enter_context(patch.object(owner, name,
                                                 side_effect=counted))
            trace = support.run(*args)
        support.assert_trace(self, trace, wanted)
        for name in ("_project", "_consume", "_select"):
            self.assertEqual(records[name], 1, name)
        self.assertIs(records["selected_qr"], records["qr"])
        self.assertIs(trace.qr_bf16, records["qr"])

    def test_results_repeat_and_materials_stay_unchanged(self):
        args, wanted = support.baseline(3)
        before = support.payload_values(args)
        first = support.run(*args)
        second = support.run(*args)
        self.assertEqual(first, second)
        support.assert_trace(self, first, wanted)
        self.assertEqual(support.payload_values(args), before)


class ReadGuardTests(unittest.TestCase):
    def test_long_history_reads_only_pool_slots(self):
        """Virtual 16K-row history; selection is a controlled injected seam."""
        rows = 16385
        position = rows - 1
        blocks = tuple(block for block in range((rows + 7) // 8)
                       if block != 1)
        args, payloads, slots = support.virtual_fixture(position, blocks)
        selected = tuple(slots[:TOPK])
        with _selection_patch(self, selected):
            trace = support.run(*args)
        self.assertEqual(trace.output.attention.selection.selected, selected)
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
            self.assertEqual(len(payload.reads), len(slots) * payload.stride,
                             name)
        wanted = support.wanted(
            *args, selection=selected, pool_check=False)
        support.assert_trace(self, trace, wanted)

    def test_illegal_outside_payload_is_never_read(self):
        """Pool-external illegal codes stay untouched; only pooled slices are read."""
        rows = 16401
        position = rows - 1
        blocks = tuple(block for block in range((rows + 7) // 8)
                       if block not in (1, 1000, 2000))
        self.assertEqual(len(blocks), 2048)
        args, payloads, slots = support.virtual_fixture(
            position, blocks, outside_illegal=True)
        selected = tuple(slots[:TOPK])
        with _selection_patch(self, selected):
            trace = support.run(*args)
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertTrue(
                all(index < len(payload) for index in payload.reads), name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
        wanted = support.wanted(
            *args, selection=selected, pool_check=False)
        support.assert_trace(self, trace, wanted)

    def test_only_selected_main_rows_are_decoded(self):
        """Injected decoder counter; no unselected main row reaches the decoder."""
        args, wanted = support.baseline(520)
        targets = _decode_targets(self, "dequantize_main_kv")
        calls = []
        with contextlib.ExitStack() as stack:
            for owner, name in targets:
                real = getattr(owner, name)

                def counted(*values, _real=real, **options):
                    calls.append(1)
                    return _real(*values, **options)

                stack.enter_context(patch.object(owner, name,
                                                 side_effect=counted))
            trace = support.run(*args)
        support.assert_trace(self, trace, wanted)
        self.assertEqual(len(calls), len(
            trace.output.attention.selection.selected))


class SensitivityTests(unittest.TestCase):
    def test_stale_shared_current_row_changes_hidden(self):
        """Completed wrong material: the current shared row is a stale duplicate."""
        args, wanted = support.baseline(3)
        head_dim = SHAPE[3]
        packed_stride, scale_stride = head_dim // 2, head_dim // 16
        shared = args[3]
        wrong_shared = dataclasses.replace(
            shared,
            main_packed=(shared.main_packed[:-packed_stride] +
                         shared.main_packed[-2 * packed_stride:
                                            -packed_stride]),
            main_scales=(shared.main_scales[:-scale_stride] +
                         shared.main_scales[-2 * scale_stride:
                                            -scale_stride]),
        )
        wrong_args = (args[0], args[1], args[2], wrong_shared, args[4],
                      args[5])
        wrong_wanted = support.wanted(*wrong_args)
        self.assertTrue(support.output_differs(
            wanted["attention"], wrong_wanted["attention"]))
        actual = support.run(*wrong_args)
        support.assert_trace(self, actual, wrong_wanted)
        self.assertNotEqual(
            actual.output.attention.hidden_bf16,
            wanted["attention"]["output"]["hidden_bf16"])

    def test_borrowed_source_window_changes_hidden_and_next_window(self):
        """Completed wrong material: a source-layer window replaces this layer's."""
        correct_state = support.chained_state(3)
        args = support.fixture(3, state=correct_state)
        params = support.old_fixture.reindex_params(
            support.attention_fixture.mutation_params())
        shared = dataclasses.replace(
            args[3], main_scales=(0x38,) * len(args[3].main_scales))
        args = _with(_with(args, 3, shared), 5, params)
        wanted = support.wanted(*args)
        support.assert_trace(self, support.run(*args), wanted)
        source_state = support.fixture(3)[2]
        self.assertNotEqual(
            source_state.swa_bf16, args[2].swa_bf16)
        wrong_args = _with(args, 2, source_state)
        wrong_wanted = support.wanted(*wrong_args)
        self.assertTrue(support.output_differs(
            wanted["attention"], wrong_wanted["attention"]))
        self.assertNotEqual(
            wanted["state"].swa_bf16, wrong_wanted["state"].swa_bf16)
        actual = support.run(*wrong_args)
        support.assert_trace(self, actual, wrong_wanted)
        self.assertNotEqual(
            actual.output.attention.hidden_bf16,
            wanted["attention"]["output"]["hidden_bf16"])
        self.assertNotEqual(
            actual.output.state.swa_bf16, wanted["state"].swa_bf16)

    def test_wrong_selection_is_evaluated_and_changes_formal_selection(self):
        """Injected selection seam; the complete wrong selection is evaluated."""
        args = support.fixture(512, early_index=True)
        params = support.old_fixture.reindex_params(
            support.attention_fixture.mutation_params())
        shared = dataclasses.replace(
            args[3], main_packed=(0,) * (TOPK * SHAPE[3] // 2) +
            (0x77,) * (SHAPE[3] // 2),
            main_scales=(0x38,) * len(args[3].main_scales))
        args = _with(_with(args, 3, shared), 5, params)
        wanted = support.wanted(*args)
        support.assert_trace(self, support.run(*args), wanted)
        correct = wanted["attention"]["output"]["selection"]["selected"]
        self.assertEqual(correct, tuple(range(TOPK)))
        wrong = tuple(range(1, TOPK + 1))
        self.assertNotEqual(wrong, correct)
        wrong_wanted = support.wanted(*args, selection=wrong)
        self.assertTrue(expected.selection_differs(
            wanted["attention"], wrong_wanted["attention"]))
        self.assertTrue(support.output_differs(
            wanted["attention"], wrong_wanted["attention"]))
        with _selection_patch(self, wrong):
            actual = support.run(*args)
        support.assert_trace(self, actual, wrong_wanted)
        self.assertEqual(
            actual.output.attention.selection.selected, wrong)
        self.assertNotEqual(
            actual.output.attention.hidden_bf16,
            wanted["attention"]["output"]["hidden_bf16"])

    def test_wrong_global_mapping_changes_hidden(self):
        """Injected compact-mapping seam; formal selection stays global."""
        args = support.fixture(512, early_index=True)
        params = support.old_fixture.reindex_params(
            support.attention_fixture.mutation_params())
        shared = dataclasses.replace(
            args[3], main_packed=(0,) * (TOPK * SHAPE[3] // 2) +
            (0x77,) * (SHAPE[3] // 2),
            main_scales=(0x38,) * len(args[3].main_scales))
        args = _with(_with(args, 3, shared), 5, params)
        wanted = support.wanted(*args)
        support.assert_trace(self, support.run(*args), wanted)
        selected = wanted["attention"]["output"]["selection"]["selected"]
        self.assertEqual(selected, tuple(range(TOPK)))
        wrong_consumed = tuple((slot - 1) % (TOPK + 1) for slot in selected)
        self.assertNotEqual(wrong_consumed, selected)
        wrong_wanted = support.wanted(
            *args, selection=selected, consumed_main_slots=wrong_consumed)
        self.assertFalse(expected.selection_differs(
            wanted["attention"], wrong_wanted["attention"]))
        self.assertTrue(support.output_differs(
            wanted["attention"], wrong_wanted["attention"]))
        with _mapping_patch(self):
            actual = support.run(*args)
        support.assert_trace(self, actual, wrong_wanted)
        self.assertEqual(
            actual.output.attention.selection.selected, selected)
        self.assertNotEqual(
            actual.output.attention.hidden_bf16,
            wanted["attention"]["output"]["hidden_bf16"])

    def test_constant_main_row_changes_hidden(self):
        """Injected decoder seam; the completed constant-row result is checked."""
        args, wanted = support.baseline(3)
        wrong_wanted = support.wanted(*args, fault="constant-main")
        self.assertTrue(support.output_differs(
            wanted["attention"], wrong_wanted["attention"]))
        with _decode_patch(self, "dequantize_main_kv", (0x3F80,) * SHAPE[3]):
            actual = support.run(*args)
        support.assert_trace(self, actual, wrong_wanted)
        self.assertNotEqual(
            actual.output.attention.hidden_bf16,
            wanted["attention"]["output"]["hidden_bf16"])

    def test_stale_writeback_changes_current_row_and_next_window(self):
        """Injected write-back decoder; the completed stale row is evaluated."""
        args, wanted = support.baseline(3)
        head_dim = SHAPE[3]
        local_rows = min(3, WINDOW - 1)
        stale = args[2].swa_bf16[
            (local_rows - 1) * head_dim:local_rows * head_dim]
        wrong_wanted = support.wanted(*args, fault="stale-current")
        self.assertTrue(support.output_differs(
            wanted["attention"], wrong_wanted["attention"]))
        with _decode_patch(self, "dequantize_swa", stale):
            actual = support.run(*args)
        support.assert_trace(self, actual, wrong_wanted)
        self.assertNotEqual(
            actual.output.attention.current_kv_bf16,
            wanted["attention"]["output"]["current_kv_bf16"])
        self.assertNotEqual(
            actual.output.state.swa_bf16, wanted["state"].swa_bf16)

    def test_unrolled_window_is_detected(self):
        """Execute a source variant that preserves the old, full local window."""
        args, wanted = support.baseline(127)
        support.assert_trace(self, support.run(*args), wanted)
        unrolled = support.wanted(*args, fault="unrolled-window")
        tree = ast.parse(Path(impl.__file__).read_text())
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and
                        node.name == "_reindex_attention_step")
        assignments = [node for node in ast.walk(function)
                       if isinstance(node, ast.Assign) and
                       any(isinstance(target, ast.Name) and
                           target.id == "window" for target in node.targets)]
        self.assertEqual(len(assignments), 1)
        assignments[0].value = ast.Attribute(
            value=ast.Name(id="prepared", ctx=ast.Load()),
            attr="swa", ctx=ast.Load())
        variant = ast.fix_missing_locations(ast.Module(
            body=[function], type_ignores=[]))
        namespace = dict(vars(impl))
        exec(compile(variant, "<P0062-unrolled-window>", "exec"), namespace)
        actual = namespace[function.name](*args, shape=SHAPE)
        support.assert_trace(self, actual, unrolled)
        self.assertEqual(unrolled["attention"], wanted["attention"])
        self.assertEqual(actual.output.state.next_position,
                         wanted["state"].next_position)
        self.assertNotEqual(actual.output.state.swa_bf16,
                            wanted["state"].swa_bf16)

    def test_old_partial_payload_is_rejected_not_numeric(self):
        """A stale N-1 shared prefix is a structural rejection, not a detection."""
        args = support.fixture(3)
        for role in ("shared.main_packed", "shared.main_scales",
                     "shared.index.packed", "shared.index.scales"):
            with self.subTest(role=role):
                values = support.get_role(args, role)
                variant = support.replace_role(args, role, values[:-1])
                _rejected_before_evaluation(self, variant, ValueError)

    def test_position_only_change_is_rejected_not_numeric(self):
        """Progress-only disagreement is rejected before any numeric comparison."""
        args, _ = support.baseline(3)
        for next_position, error in (
                (2, ValueError), (True, TypeError), (-1, ValueError),
                (CONTEXT + 1, ValueError)):
            with self.subTest(next_position=next_position):
                state = dataclasses.replace(
                    args[2], next_position=next_position)
                _rejected_before_evaluation(
                    self, _with(args, 2, state), error)


class ContractTests(unittest.TestCase):
    def test_state_shared_output_and_trace_fields_are_minimal(self):
        args, _ = support.baseline(3)
        trace = support.run(*args)
        self.assertEqual(
            support.frozen_fields(impl.ReindexAttentionRuntimeState),
            support.STATE_FIELDS)
        self.assertEqual(
            support.frozen_fields(impl.ReindexAttentionSharedHistory),
            support.SHARED_FIELDS)
        self.assertEqual(
            support.frozen_fields(impl.ReindexAttentionRuntimeOutput),
            support.OUTPUT_FIELDS)
        self.assertEqual(
            support.frozen_fields(impl.ReindexAttentionRuntimeTrace),
            support.TRACE_FIELDS)
        self.assertEqual(support.WINDOW, 128)
        self.assertEqual(support.TOPK, 512)
        self.assertEqual(support.BLOCK_SIZE, 8)
        self.assertEqual(impl._CONTEXT, CONTEXT)
        self.assertEqual(
            support.SHAPE, (32, 32, 2, 64, 2, 32, 2, 64))
        self.assertEqual(
            support.MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024, 32, 128))
        for value in (args[2], args[3], args[4], args[5], trace,
                      trace.output, trace.output.attention,
                      trace.output.attention.selection):
            support._assert_frozen(self, value)
        self.assertIsInstance(
            trace.output.attention, old_impl.ReindexAttentionOutput)
        self.assertIsInstance(
            trace.output.attention.selection, old_impl.ReindexAttentionSelection)
        state, shared = trace.output.state, args[3]
        for name in ("main_packed", "main_scales", "index", "swa_bf16",
                     "next_position"):
            if name in support.STATE_FIELDS:
                continue
            self.assertFalse(hasattr(state, name), name)
        for name in ("swa_bf16", "next_position"):
            self.assertFalse(hasattr(shared, name), name)
        for name in OLD_TRACE_FIELDS:
            self.assertFalse(hasattr(trace, name), name)
        self.assertIs(type(trace.qr_bf16), tuple)
        self.assertEqual(len(trace.qr_bf16), SHAPE[1])

    def test_empty_terminal_and_progress_rules(self):
        empty = support.runtime_state(support.empty_state())
        args = support.fixture(0, state=empty)
        trace = support.run(*args)
        self.assertEqual(trace.output.state.next_position, 1)
        self.assertEqual(len(trace.output.state.swa_bf16), SHAPE[3])
        terminal = impl.ReindexAttentionRuntimeState(CONTEXT, ())
        for position, state, error in (
                (CONTEXT, terminal, ValueError),
                (CONTEXT - 1, terminal, ValueError),
                (3, dataclasses.replace(empty, next_position=2), ValueError),
                (True, empty, TypeError),
                (3.0, empty, TypeError),
                (-1, empty, ValueError),
                (CONTEXT, empty, ValueError)):
            with self.subTest(position=position):
                _rejected_before_evaluation(
                    self, (args[0], position, state, args[3], args[4],
                           args[5]), error)

    def test_window_length_and_finite_domain_are_prechecked(self):
        args, _ = support.baseline(3)
        state = args[2]
        head_dim = SHAPE[3]
        variants = (
            (state.swa_bf16[:-1], ValueError),
            (state.swa_bf16 + state.swa_bf16[:head_dim], ValueError),
            ((INF16,) + state.swa_bf16[1:], ValueError),
            ((NAN16,) + state.swa_bf16[1:], ValueError),
            ((True,) + state.swa_bf16[1:], TypeError),
            ((0x10000,) + state.swa_bf16[1:], ValueError),
        )
        for values, error in variants:
            with self.subTest(error=error.__name__, first=values[0]):
                _rejected_before_evaluation(
                    self, _with(args, 2, dataclasses.replace(
                        state, swa_bf16=values)), error)

    def test_metadata_union_precedes_payload_reads(self):
        args = support.fixture(3)
        for role in support.ROLE_PATHS:
            if role == "pool.blocks":
                continue
            values = support.get_role(args, role)
            bomb = support.replace_role(
                args, role, support.ExplodingPayload(len(values)))
            other = ("shared.main_scales" if role != "shared.main_scales"
                     else "shared.main_packed")
            other_values = support.get_role(bomb, other)
            variant = support.replace_role(bomb, other, other_values[:-1])
            with self.subTest(role=role):
                _rejected_before_evaluation(self, variant, ValueError)
        bomb_input = support.replace_role(
            args, "input", support.ExplodingPayload(len(args[0])))
        _rejected_before_evaluation(
            self, (bomb_input[0], -1, args[2], args[3], args[4], args[5]),
            ValueError)

    def test_descriptor_shape_pool_and_budget_errors_prechecked(self):
        args, _ = support.baseline(3)
        pool = args[4]
        pool_args = support.fixture(16)
        pool16 = pool_args[4]
        for label, variant, error in (
                ("state-object", _with(args, 2, object()), TypeError),
                ("shared-object", _with(args, 3, object()), TypeError),
                ("pool-object", _with(args, 4, object()), TypeError),
                ("params-object", _with(args, 5, object()), TypeError),
                ("shared-index", _with(
                    args, 3, dataclasses.replace(args[3], index=object())),
                 TypeError),
                ("params-indexer", _with(
                    args, 5, dataclasses.replace(args[5], indexer=object())),
                 TypeError),
                ("state-next-bool", _with(
                    args, 2, dataclasses.replace(args[2], next_position=True)),
                 TypeError),
                ("state-next-negative", _with(
                    args, 2, dataclasses.replace(args[2], next_position=-1)),
                 ValueError),
                ("state-next-over", _with(
                    args, 2, dataclasses.replace(
                        args[2], next_position=CONTEXT + 1)), ValueError),
                ("pool-position", _with(
                    args, 4, dataclasses.replace(pool, position=True)),
                 TypeError),
                ("pool-visible", _with(
                    args, 4, dataclasses.replace(pool, visible_rows=3)),
                 ValueError),
                ("pool-blocks-short", _with(
                    pool_args, 4, dataclasses.replace(
                        pool16, blocks=pool16.blocks[:-1])), ValueError),
                ("pool-blocks-order", _with(
                    pool_args, 4, dataclasses.replace(
                        pool16, blocks=(1, 0, 2))), ValueError),
                ("pool-blocks-latest", _with(
                    pool_args, 4, dataclasses.replace(
                        pool16, blocks=(0, 1, 3))), ValueError),
                ("pool-blocks-bool", _with(
                    pool_args, 4, dataclasses.replace(
                        pool16, blocks=(False, 1, 2))), TypeError),
                ("pool-blocks-generator", _with(
                    pool_args, 4, dataclasses.replace(
                        pool16, blocks=(block for block in pool16.blocks))),
                 TypeError),
        ):
            with self.subTest(case=label):
                _rejected_before_evaluation(self, variant, error)
        for key, value, error in (
                ("shape", SHAPE[:-1], ValueError),
                ("shape", SHAPE + (1,), ValueError),
                ("shape", (True,) + SHAPE[1:], TypeError),
                ("shape", (SHAPE[0], SHAPE[1], 0) + SHAPE[3:], ValueError),
                ("shape", (SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:],
                 ValueError),
                ("shape", SHAPE[:4] + (3,) + SHAPE[5:], ValueError),
                ("shape", SHAPE[:6] + (33,) + SHAPE[7:], ValueError),
                ("shape", SHAPE[:-1] + (32,), ValueError),
                ("max_precision", True, TypeError),
                ("max_precision", 0, ValueError),
                ("max_precision", 12289, ValueError),
        ):
            with self.subTest(key=key, value=value):
                _rejected_before_evaluation(self, args, error, **{key: value})

    def test_pool_and_late_parameter_payloads_are_prechecked(self):
        args, wanted = support.baseline(512, early_index=True)
        self.assertNotIn(
            512, wanted["attention"]["output"]["selection"]["selected"])
        scales = args[3].main_scales
        variant = support.replace_role(
            args, "shared.main_scales", scales[:-4] + (0x7F,) * 4)
        _rejected_before_evaluation(self, variant, ValueError)

        args = support.fixture(8)
        packed = args[3].index.packed
        scales = args[3].index.scales
        infinite = support.replace_role(
            args, "shared.index.packed", packed[:-32] + (0x77,) * 32)
        infinite = support.replace_role(
            infinite, "shared.index.scales", scales[:-2] + (0xFE,) * 2)
        _rejected_before_evaluation(self, infinite, ValueError)
        nan_scale = support.replace_role(
            args, "shared.index.scales", scales[:-2] + (0xFF,) * 2)
        _rejected_before_evaluation(self, nan_scale, ValueError)

        args = support.fixture(3)
        for role, value, error in (
                ("params.q_norm_weight_bf16",
                 (INF16,) + args[5].q_norm_weight_bf16[1:], ValueError),
                ("params.kv_norm_weight_bf16",
                 (INF16,) + args[5].kv_norm_weight_bf16[1:], ValueError),
                ("params.sink_bits",
                 (NAN32,) + args[5].sink_bits[1:], ValueError),
                ("params.indexer.weights_proj_bf16",
                 (INF16,) + args[5].indexer.weights_proj_bf16[1:],
                 ValueError),
                ("params.indexer.wq_b.w_codes",
                 (0x7F,) + args[5].indexer.wq_b.w_codes[1:], ValueError),
                ("params.wq_a.w_codes",
                 (0x7F,) + args[5].wq_a.w_codes[1:], ValueError),
                ("params.wq_b.w_codes",
                 (0x7F,) + args[5].wq_b.w_codes[1:], ValueError),
                ("params.wkv.w_codes",
                 (0x7F,) + args[5].wkv.w_codes[1:], ValueError),
                ("params.wo_b.w_codes",
                 (0x7F,) + args[5].wo_b.w_codes[1:], ValueError),
                ("params.wo_b.scale_b",
                 (0xFF,) + args[5].wo_b.scale_b[1:], ValueError),
                ("params.wo_a.weight_bf16",
                 (INF16,) + args[5].wo_a.weight_bf16[1:], ValueError),
        ):
            with self.subTest(role=role):
                _rejected_before_evaluation(
                    self, support.replace_role(args, role, value), error)

    def test_public_entries_route_fixed_model_shape(self):
        sentinel = object()

        class StubTrace:
            def __init__(self, output):
                self.output = output

        args = tuple(object() for _ in range(6))
        for entry, traced in (
                (impl.reindex_attention_step, False),
                (impl.trace_reindex_attention_step, True)):
            with self.subTest(traced=traced):
                with patch.object(
                        impl, "_reindex_attention_step",
                        return_value=StubTrace(sentinel)) as core:
                    result = entry(*args)
                if traced:
                    self.assertIs(result.output, sentinel)
                else:
                    self.assertIs(result, sentinel)
                core.assert_called_once()
                self.assertEqual(core.call_args.args, args)
                self.assertEqual(
                    core.call_args.kwargs.get("shape"), MODEL_SHAPE)
                self.assertNotIn("trace", core.call_args.kwargs)
                self.assertNotIn("observe", core.call_args.kwargs)

    def test_reference_source_uses_shared_components_without_old_trace(self):
        tree = ast.parse(Path(impl.__file__).read_text(encoding="utf-8"))
        imports, calls, definitions = [], [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            elif isinstance(node, ast.Call):
                target = node.func
                name = (target.id if isinstance(target, ast.Name)
                        else target.attr
                        if isinstance(target, ast.Attribute) else "")
                if name:
                    calls.append(name)
                for keyword in node.keywords:
                    self.assertNotEqual(keyword.arg, "trace")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                   ast.ClassDef)):
                definitions.append(node.name)
        for module in imports:
            for forbidden in ("torch", "tilelang", "triton", "cupy", "numpy"):
                self.assertFalse(
                    module == forbidden or module.startswith(forbidden + "."),
                    module)
            self.assertNotIn("expected", module)
            self.assertNotIn("test_", module)
        for name in ("trace_reindex_attention", "trace_ratio1_attention",
                     "trace_ratio1_kv", "trace_compressed_attention",
                     "reindex_attention", "ratio1_attention", "ratio1_kv"):
            self.assertNotIn(name, calls)
        for name in ("dequantize_main_kv", "dequantize_swa", "fp8_linear",
                     "act_quant", "rms_norm", "bf16_grouped_linear"):
            self.assertNotIn(name, calls)
        for name in definitions:
            self.assertFalse(name.startswith(
                ("_decode", "_dequantize", "_quantize", "_dot", "_matmul",
                 "_bf16", "_fp8")), name)


class RuntimeFailureTests(unittest.TestCase):
    def test_late_failure_publishes_nothing_and_retry_matches(self):
        base, wanted = support.baseline(3)
        args = support.as_lists(base)
        before = support.payload_values(args)
        targets = support.targets("_select", "_consume")
        self.assertEqual({name for _, name in targets},
                         {"_select", "_consume"})
        for owner, name in targets:
            with self.subTest(stage=name):
                with contextlib.ExitStack() as stack:
                    failed = stack.enter_context(patch.object(
                        owner, name, side_effect=ValueError(
                            "P0062 injected late failure")))
                    stack.enter_context(patch.object(
                        impl, "ReindexAttentionRuntimeOutput",
                        side_effect=PartialResultPublished("output")))
                    stack.enter_context(patch.object(
                        impl, "ReindexAttentionRuntimeTrace",
                        side_effect=PartialResultPublished("trace")))
                    with self.assertRaisesRegex(ValueError, "late failure"):
                        support.run(*args)
                    self.assertEqual(failed.call_count, 1)
                self.assertEqual(support.payload_values(args), before)
                support.assert_trace(self, support.run(*args), wanted)
                self.assertEqual(support.payload_values(args), before)

    def test_authentication_failure_propagates_without_state_change(self):
        base, wanted = support.baseline(3)
        args = support.as_lists(base)
        before = support.payload_values(args)
        targets = support.targets("_select", "_consume")
        self.assertEqual({name for _, name in targets},
                         {"_select", "_consume"})
        for owner, name in targets:
            with self.subTest(stage=name):
                with contextlib.ExitStack() as stack:
                    failed = stack.enter_context(patch.object(
                        owner, name,
                        side_effect=ArithmeticError("P0062 exhausted")))
                    stack.enter_context(patch.object(
                        impl, "ReindexAttentionRuntimeOutput",
                        side_effect=PartialResultPublished("output")))
                    stack.enter_context(patch.object(
                        impl, "ReindexAttentionRuntimeTrace",
                        side_effect=PartialResultPublished("trace")))
                    with self.assertRaisesRegex(ArithmeticError, "exhausted"):
                        support.run(*args)
                    self.assertEqual(failed.call_count, 1)
                self.assertEqual(support.payload_values(args), before)
                support.assert_trace(self, support.run(*args), wanted)


SUITES = {
    "all": (NumericTests, ReadGuardTests, SensitivityTests, ContractTests,
            RuntimeFailureTests),
    "combination": (NumericTests,),
    "contract": (ContractTests, RuntimeFailureTests),
    "sensitivity": (ReadGuardTests, SensitivityTests),
}


if __name__ == "__main__":
    sys.exit(support.make_main(
        MARKER, SUITES,
        "P0062 Reindex attention runtime acceptance")())
