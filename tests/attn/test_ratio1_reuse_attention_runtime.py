#!/usr/bin/env python3
"""P0063 ratio-1 Reuse main-attention runtime Python-reference acceptance.

Truth comes only from ``ratio1_reuse_attention_runtime_test_support``, which
rebuilds one step from the accepted test-side Reuse closure and applies the new
progress/window rule.  The public full-model entry is only routed with a mock;
small private shapes carry the real arithmetic.  Full/Reindex producers are run
for real at the small private shape to obtain their formal selections.  No
full three-layer runtime real-weight claim is made in this phase.

Entry points:
    python3 tests/attn/test_ratio1_reuse_attention_runtime.py
    python3 tests/attn/test_ratio1_reuse_attention_runtime.py --suite combination
    python3 tests/attn/test_ratio1_reuse_attention_runtime.py --suite contract
    python3 tests/attn/test_ratio1_reuse_attention_runtime.py --suite sensitivity
    python3 tests/attn/test_ratio1_reuse_attention_runtime.py --case <name>
    ... --json
    ... --summary <new path>          (exclusive JSON summary file)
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

import ratio1_reuse_attention_fixture as fx  # noqa: E402
import ratio1_reuse_attention_runtime_test_support as support  # noqa: E402
from ref import ratio1_attention as ratio1_impl  # noqa: E402
from ref import ratio1_reuse_attention_runtime as impl  # noqa: E402
from ref import reindex_attention as reindex_impl  # noqa: E402

MARKER = "P0063_RATIO1_REUSE_ATTENTION_RUNTIME_CASES"
MODEL_SHAPE = support.MODEL_SHAPE
SHAPE, SHAPE_SINGLE = support.SHAPE, support.SHAPE_SINGLE
WINDOW, TOPK, CONTEXT = support.WINDOW, support.TOPK, support.CONTEXT
HEAD_DIM = support.HEAD_DIM
INF16, INF32 = fx.INF16, fx.INF32
NAN16, NAN32 = fx.NAN16, fx.NAN32
OLD_TRACE_FIELDS = ("rotated_q_bf16", "candidates_bf16", "indices",
                    "attention_bf16", "inverse_bf16")


class PrematureEvaluation(AssertionError):
    pass


_UNSET = object()


@contextlib.contextmanager
def _construction_observer():
    """Record new state/output constructions without replacing their types."""
    codes = {
        support.STATE_TYPE.__init__.__code__: "state",
        support.OUTPUT_TYPE.__init__.__code__: "output",
    }
    constructed = []

    def profiler(frame, event, argument):
        del argument
        if event == "call":
            name = codes.get(frame.f_code)
            if name is not None:
                constructed.append(name)

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        yield constructed
    finally:
        sys.setprofile(previous)


def _with(args, index, value):
    values = list(args)
    values[index] = value
    return tuple(values)


def _evaluation_targets(test=None):
    targets = support.targets("_project", "_consume")
    if not targets and test is not None:
        test.fail("the Reuse runtime exposes no numeric evaluation seam")
    return targets


def _rejected_before_evaluation(test, args, error, **options):
    guard = PrematureEvaluation("numeric stage reached before rejection")
    targets = _evaluation_targets(test)
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(patch.object(owner, name, side_effect=guard))
        with test.assertRaises(error):
            support.run(*args, **options)


@contextlib.contextmanager
def _project_mutation(test, sources):
    targets = support.targets("_project")
    if not targets:
        test.fail("the Reuse runtime exposes no _project seam")
    fired = []
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            real = getattr(owner, name)

            def replacement(*values, _real=real, **options):
                result = _real(*values, **options)
                if not fired:
                    fired.append(True)
                    for source in sources:
                        source[:] = [0xFF] * len(source)
                return result

            stack.enter_context(patch.object(
                owner, name, side_effect=replacement))
        yield fired
    if not fired:
        test.fail("the _project seam was not reached")


@contextlib.contextmanager
def _consume_patch(test, *, selected=_UNSET, local_history=_UNSET):
    targets = support.targets("_consume")
    if not targets:
        test.fail("the Reuse runtime exposes no _consume seam")
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            real = getattr(owner, name)

            def replacement(*values, _real=real, _selected=selected,
                            _local=local_history, **options):
                call = list(values)
                if _local is not _UNSET:
                    call[1] = _local
                if _selected is not _UNSET:
                    call[5] = _selected
                return _real(*call, **options)

            stack.enter_context(patch.object(
                owner, name, side_effect=replacement))
        yield


@contextlib.contextmanager
def _dequant_patch(test, row):
    targets = support.targets("dequantize_swa")
    if not targets:
        test.fail("the Reuse core exposes no dequantize_swa seam")
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(patch.object(
                owner, name,
                side_effect=lambda *a, **k: SimpleNamespace(data=row)))
        yield


def _compile_variant(tag, transform):
    """Compile one private-step variant in memory; no worktree edit."""
    tree = ast.parse(Path(impl.__file__).read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and
                    node.name == "_ratio1_reuse_attention_step")
    transform(function)
    variant = ast.fix_missing_locations(ast.Module(
        body=[function], type_ignores=[]))
    namespace = dict(vars(impl))
    exec(compile(variant, f"<P0063-{tag}>", "exec"), namespace)
    return namespace[function.name]


def _unrolled_step():
    """Leave the constructed window at the old local prefix."""
    def transform(function):
        assignments = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "window"
                for target in node.targets)]
        assert len(assignments) == 1
        assignments[0].value = ast.Attribute(
            value=ast.Name(id="prepared", ctx=ast.Load()),
            attr="swa", ctx=ast.Load())

    return _compile_variant("unrolled-window", transform)


def _wrong_progress_step():
    """Construct the same state class with p instead of p+1."""
    def transform(function):
        calls = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call) and
            getattr(node.func, "id", None) ==
            "Ratio1ReuseAttentionRuntimeState"]
        assert len(calls) == 1
        addition = calls[0].args[0]
        assert isinstance(addition, ast.BinOp)
        assert isinstance(addition.op, ast.Add)
        assert isinstance(addition.right, ast.Constant)
        assert addition.right.value == 1
        calls[0].args[0] = addition.left

    return _compile_variant("wrong-progress", transform)


def _sensitive_fixture(position=3):
    """Small test-only material: zero shared rows, strong asymmetric output."""
    rows = position + 1
    history = fx.HISTORY_TYPE(
        fx.local_rows(position, HEAD_DIM, 0),
        (0,) * (rows * HEAD_DIM // 2),
        (0x30,) * (rows * HEAD_DIM // 16),
    )
    return support.baseline(
        position, history_value=history,
        params_value=fx.mutation_params(SHAPE))


class NumericTests(unittest.TestCase):
    def test_small_shapes_and_first_steps(self):
        for shape in (SHAPE, SHAPE_SINGLE):
            head_dim = shape[3]
            for position in (0, 1, 3):
                with self.subTest(shape=shape, position=position):
                    args, wanted = support.baseline(position, shape=shape)
                    actual = support.run(*args, shape=shape)
                    support.assert_step(self, actual, wanted)
                    self.assertEqual(actual.state.next_position, position + 1)
                    self.assertEqual(
                        len(actual.state.swa_bf16),
                        min(position + 1, WINDOW - 1) * head_dim)
                    self.assertEqual(
                        len(actual.attention.hidden_bf16), shape[0])
                    self.assertEqual(
                        len(actual.attention.current_kv_bf16), head_dim)
                    self.assertEqual(
                        actual.attention.current_kv_bf16,
                        actual.state.swa_bf16[-head_dim:])
                    old = tuple(args[2].swa_bf16)
                    if position == 0:
                        self.assertEqual(actual.state.swa_bf16,
                                         actual.attention.current_kv_bf16)
                    else:
                        self.assertEqual(
                            actual.state.swa_bf16,
                            old + actual.attention.current_kv_bf16)

    def test_continuous_six_steps_from_canonical_empty_state(self):
        expected_state = support.empty_state()
        actual_state = support.runtime_state(expected_state)
        for position in range(6):
            with self.subTest(position=position):
                base_args = support.fixture(position)
                expected_args = _with(
                    base_args, 2, support.runtime_state(expected_state))
                actual_args = _with(base_args, 2, actual_state)
                wanted = support.expected_step(*expected_args)
                actual = support.run(*actual_args)
                support.assert_step(self, actual, wanted)
                self.assertEqual(wanted["state"].next_position, position + 1)
                self.assertEqual(actual.state.next_position, position + 1)
                expected_state = wanted["state"]
                actual_state = actual.state
        self.assertIsInstance(expected_state, support.ExpectedState)
        self.assertEqual(expected_state.next_position, 6)

    def test_window_boundaries_126_127_128_129(self):
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                args, wanted = support.baseline(position)
                actual = support.run(*args)
                support.assert_step(self, actual, wanted)
                old = tuple(args[2].swa_bf16)
                self.assertEqual(
                    len(old), min(position, WINDOW - 1) * HEAD_DIM)
                keep = min(position + 1, WINDOW - 1)
                current = actual.attention.current_kv_bf16
                rolled = (old + current)[-keep * HEAD_DIM:]
                self.assertEqual(actual.state.swa_bf16, rolled)
                self.assertEqual(
                    len(actual.state.swa_bf16), keep * HEAD_DIM)
                if position >= WINDOW - 1:
                    self.assertEqual(
                        actual.state.swa_bf16, old[HEAD_DIM:] + current)
                    self.assertNotEqual(
                        actual.state.swa_bf16, old + current)
                else:
                    self.assertEqual(actual.state.swa_bf16, old + current)


class LongContextTests(unittest.TestCase):
    def test_selection_saturated_virtual_rows_read_once(self):
        for position in (TOPK + 7, CONTEXT - 1):
            with self.subTest(position=position):
                args, payloads, slots, wanted = support.virtual_case(position)
                self.assertEqual(len(slots), TOPK)
                self.assertEqual(args[4].visible_rows, position + 1)
                for payload in payloads.values():
                    payload.reads.clear()
                    payload.outside_reads.clear()
                actual = support.run(*args)
                support.assert_step(self, actual, wanted)
                self.assertEqual(actual.state.next_position, position + 1)
                self.assertEqual(
                    len(actual.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM)
                self.assertEqual(actual.attention.current_kv_bf16,
                                 actual.state.swa_bf16[-HEAD_DIM:])
                for name, payload in payloads.items():
                    self.assertEqual(payload.outside_reads, [], name)
                    self.assertEqual(set(payload.reads.values()), {1}, name)
                    self.assertEqual(
                        len(payload.reads), len(slots) * payload.stride, name)

    def test_context_last_step_is_terminal_and_not_reentered(self):
        args, _, _, wanted = support.virtual_case(CONTEXT - 1)
        actual = support.run(*args)
        support.assert_step(self, actual, wanted)
        self.assertEqual(actual.state.next_position, CONTEXT)
        terminal = impl.Ratio1ReuseAttentionRuntimeState(CONTEXT, ())
        for position, state in ((CONTEXT, terminal),
                                (CONTEXT - 1, terminal)):
            with self.subTest(position=position):
                _rejected_before_evaluation(
                    self, _with(_with(args, 1, position), 2, state),
                    ValueError)


class HandoffTests(unittest.TestCase):
    def test_formal_full_and_reindex_producer_results_drive_step(self):
        case = support.formal_case(1)
        self.assertIsInstance(case.full, ratio1_impl.Ratio1AttentionOutput)
        self.assertIsInstance(case.reindex,
                              reindex_impl.ReindexAttentionOutput)
        state_before = (case.state.next_position,
                        tuple(case.state.swa_bf16))
        for label, formal, selection in (
                ("full", case.full, case.full_selection),
                ("reindex", case.reindex, case.reindex_selection)):
            with self.subTest(source=label):
                if label == "full":
                    self.assertEqual(selection.position,
                                     formal.selection.pool.position)
                    self.assertEqual(selection.visible_rows,
                                     formal.selection.pool.visible_rows)
                else:
                    self.assertEqual(selection.position,
                                     formal.selection.position)
                    self.assertEqual(selection.visible_rows,
                                     formal.selection.visible_rows)
                self.assertIs(selection.selected,
                              formal.selection.selected)
                self.assertEqual(tuple(selection.selected),
                                 tuple(formal.selection.selected))
                before = (formal.hidden_bf16, formal.current_kv_bf16,
                          formal.selection)
                args = (case.x, case.position, case.state, case.shared,
                        selection, case.params)
                wanted = support.expected_step(*args)
                actual = support.run(*args)
                support.assert_step(self, actual, wanted)
                self.assertEqual(
                    (formal.hidden_bf16, formal.current_kv_bf16,
                     formal.selection), before)
                self.assertEqual(
                    (case.state.next_position, tuple(case.state.swa_bf16)),
                    state_before)


class ReadGuardTests(unittest.TestCase):
    def test_unselected_poisoned_rows_are_never_read(self):
        position = TOPK + 7
        rows = position + 1
        x, _, history, selection, params = fx.fixture(
            position, selection_variant=1)
        poisoned = fx.poison_rows(history, range(rows - TOPK))
        args = (x, position, support.runtime_state(
                    support.ExpectedState(position, poisoned.swa_bf16)),
                support.SHARED_TYPE(poisoned.main_packed,
                                    poisoned.main_scales),
                selection, params)
        wanted = support.expected_step(*args)
        actual = support.run(*args)
        support.assert_step(self, actual, wanted)


class SensitivityTests(unittest.TestCase):
    def test_unrolled_window_source_variant_changes_state_only(self):
        args, wanted = support.baseline(127)
        correct = support.run(*args)
        support.assert_step(self, correct, wanted)
        variant_wanted = support.expected_step(
            *args, fault="unrolled-window")
        actual = _unrolled_step()(*args, shape=SHAPE)
        support.assert_step(self, actual, variant_wanted)
        self.assertEqual(actual.attention.hidden_bf16,
                         correct.attention.hidden_bf16)
        self.assertEqual(actual.attention.current_kv_bf16,
                         correct.attention.current_kv_bf16)
        self.assertEqual(actual.state.next_position,
                         correct.state.next_position)
        self.assertNotEqual(actual.state.swa_bf16,
                            correct.state.swa_bf16)
        self.assertEqual(len(actual.state.swa_bf16),
                         min(127, WINDOW - 1) * HEAD_DIM)

    def test_wrong_next_position_source_variant_is_visible(self):
        args, wanted = support.baseline(3)
        correct = support.run(*args)
        support.assert_step(self, correct, wanted)
        actual = _wrong_progress_step()(*args, shape=SHAPE)
        wrong = {
            "state": support.ExpectedState(
                3, wanted["state"].swa_bf16),
            "attention": wanted["attention"],
        }
        support.assert_step(self, actual, wrong)
        self.assertEqual(actual.attention, correct.attention)
        self.assertEqual(actual.state.swa_bf16, correct.state.swa_bf16)
        self.assertEqual(actual.state.next_position, 3)
        self.assertNotEqual(actual.state.next_position,
                            correct.state.next_position)

    def test_stale_current_material_changes_output_and_state(self):
        args, wanted = _sensitive_fixture(3)
        correct = support.run(*args)
        support.assert_step(self, correct, wanted)
        wrong = support.expected_step(*args, fault="stale-current")
        self.assertTrue(support.output_differs(wrong, wanted))
        stale = tuple(args[2].swa_bf16[-HEAD_DIM:])
        with _dequant_patch(self, stale):
            actual = support.run(*args)
        support.assert_step(self, actual, wrong)
        self.assertNotEqual(actual.attention.hidden_bf16,
                            correct.attention.hidden_bf16)
        self.assertNotEqual(actual.attention.current_kv_bf16,
                            correct.attention.current_kv_bf16)
        self.assertNotEqual(actual.state.swa_bf16,
                            correct.state.swa_bf16)

    def test_source_layer_window_misuse_changes_hidden(self):
        args, wanted = _sensitive_fixture(3)
        correct = support.run(*args)
        support.assert_step(self, correct, wanted)
        source = fx.local_rows(min(3, WINDOW - 1), HEAD_DIM, 9)
        wrong = support.expected_step(
            *args, fault="source-local-kv", source_swa=source)
        self.assertTrue(support.output_differs(wrong, wanted))
        with _consume_patch(self, local_history=source):
            actual = support.run(*args)
        support.assert_step(self, actual, wrong)
        self.assertNotEqual(actual.attention.hidden_bf16,
                            correct.attention.hidden_bf16)
        self.assertEqual(actual.state.swa_bf16,
                         correct.state.swa_bf16)

    def test_wrong_selection_and_wrong_slot_change_hidden(self):
        args, wanted = support.baseline(1023, mutation=True)
        correct = support.run(*args)
        support.assert_step(self, correct, wanted)
        selected = tuple(args[4].selected)
        self.assertEqual(len(selected), TOPK)
        wrong_selection = fx.selection(1023, variant=1)
        self.assertEqual(
            (wrong_selection.position, wrong_selection.visible_rows),
            (1023, 1024))
        self.assertNotEqual(tuple(wrong_selection.selected), selected)
        wrong_args = _with(args, 4, wrong_selection)
        wrong_wanted = support.expected_step(*wrong_args)
        self.assertTrue(support.output_differs(wrong_wanted, wanted))
        with self.subTest(case="wrong-selection"):
            actual = support.run(*wrong_args)
            support.assert_step(self, actual, wrong_wanted)
            self.assertNotEqual(actual.attention.hidden_bf16,
                                correct.attention.hidden_bf16)
        consumed = selected[TOPK // 2:] * 2
        self.assertEqual(len(consumed), len(selected))
        self.assertNotEqual(consumed, selected)
        slot_wanted = support.expected_step(
            *args, fault="wrong-slot", consumed_slots=consumed)
        self.assertTrue(support.output_differs(slot_wanted, wanted))
        with self.subTest(case="wrong-slot"):
            with _consume_patch(self, selected=consumed):
                actual = support.run(*args)
            support.assert_step(self, actual, slot_wanted)
            self.assertNotEqual(actual.attention.hidden_bf16,
                                correct.attention.hidden_bf16)


class ContractTests(unittest.TestCase):
    def test_frozen_types_are_minimal_and_no_runtime_trace(self):
        args, _ = support.baseline(3)
        actual = support.run(*args)
        self.assertEqual(
            support.frozen_fields(impl.Ratio1ReuseAttentionRuntimeState),
            support.STATE_FIELDS)
        self.assertEqual(
            support.frozen_fields(impl.Ratio1ReuseAttentionSharedHistory),
            support.SHARED_FIELDS)
        self.assertEqual(
            support.frozen_fields(impl.Ratio1ReuseAttentionRuntimeOutput),
            support.OUTPUT_FIELDS)
        for value in (args[2], args[3], args[4], actual, actual.state,
                      actual.attention):
            support._assert_frozen(self, value)
        self.assertIsInstance(actual.attention,
                              support.old_impl.Ratio1ReuseAttentionOutput)
        self.assertFalse(hasattr(impl, "Ratio1ReuseAttentionRuntimeTrace"))
        self.assertFalse(hasattr(impl, "trace_ratio1_reuse_attention_step"))
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._WINDOW, WINDOW)
        self.assertEqual(impl._CONTEXT, CONTEXT)
        for name in OLD_TRACE_FIELDS:
            self.assertFalse(hasattr(actual, name), name)
            self.assertFalse(hasattr(actual.attention, name), name)
        for name in ("main_packed", "main_scales", "selection"):
            self.assertFalse(hasattr(actual.state, name), name)
            self.assertFalse(hasattr(args[3], "swa_bf16"), name)
        self.assertEqual(actual.state.next_position, 4)
        self.assertEqual(len(actual.state.swa_bf16),
                         min(4, WINDOW - 1) * HEAD_DIM)

    def test_public_entry_routes_fixed_model_shape_with_mock_core(self):
        sentinel = object()
        arguments = tuple(object() for _ in range(6))
        with patch.object(impl, "_ratio1_reuse_attention_step",
                          return_value=sentinel) as core:
            result = impl.ratio1_reuse_attention_step(*arguments)
        self.assertIs(result, sentinel)
        core.assert_called_once()
        self.assertEqual(core.call_args.args, arguments)
        self.assertEqual(core.call_args.kwargs.get("shape"), MODEL_SHAPE)
        self.assertNotIn("trace", core.call_args.kwargs)
        self.assertNotIn("observe", core.call_args.kwargs)

    def test_position_and_state_rejections_precede_evaluation(self):
        args, _ = support.baseline(3)
        state = args[2]
        cases = (
            ("state-object", _with(args, 2, object()), TypeError),
            ("position-bool", _with(args, 1, True), TypeError),
            ("position-float", _with(args, 1, 3.0), TypeError),
            ("position-negative", _with(args, 1, -1), ValueError),
            ("position-context", _with(args, 1, CONTEXT), ValueError),
            ("position-mismatch", _with(args, 1, 2), ValueError),
            ("progress-mismatch-only", _with(args, 2, dataclasses.replace(
                state, next_position=2)), ValueError),
            ("next-bool", _with(args, 2, dataclasses.replace(
                state, next_position=True)), TypeError),
            ("next-negative", _with(args, 2, dataclasses.replace(
                state, next_position=-1)), ValueError),
            ("next-over", _with(args, 2, dataclasses.replace(
                state, next_position=CONTEXT + 1)), ValueError),
        )
        for label, variant, error in cases:
            with self.subTest(case=label):
                _rejected_before_evaluation(self, variant, error)
        for values, error in (
                (state.swa_bf16[:-1], ValueError),
                (state.swa_bf16 + state.swa_bf16[:HEAD_DIM], ValueError),
                ((INF16,) + state.swa_bf16[1:], ValueError),
                ((NAN16,) + state.swa_bf16[1:], ValueError),
                ((True,) + state.swa_bf16[1:], TypeError),
                ((0x10000,) + state.swa_bf16[1:], ValueError),
        ):
            with self.subTest(first=values[0], error=error.__name__):
                _rejected_before_evaluation(
                    self, _with(args, 2, dataclasses.replace(
                        state, swa_bf16=values)), error)

    def test_shared_params_selection_and_shape_rejections(self):
        args, _ = support.baseline(3)
        shared, selection, params = args[3], args[4], args[5]
        cases = (
            ("shared-object", _with(args, 3, object()), TypeError),
            ("shared-packed-object", _with(args, 3, dataclasses.replace(
                shared, main_packed=object())), TypeError),
            ("shared-packed-short", _with(args, 3, dataclasses.replace(
                shared, main_packed=shared.main_packed[:-1])), ValueError),
            ("shared-scales-short", _with(args, 3, dataclasses.replace(
                shared, main_scales=shared.main_scales[:-1])), ValueError),
            ("params-object", _with(args, 5, object()), TypeError),
        )
        for attribute in ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
                          "kv_norm_weight_bf16", "wo_a", "wo_b", "sink_bits"):
            cases += ((f"params-{attribute}", _with(
                args, 5, dataclasses.replace(params, **{attribute: object()})),
                TypeError),)
        cases += (
            ("selection-object", _with(args, 4, object()), TypeError),
            ("selection-position", _with(args, 4, dataclasses.replace(
                selection, position=True)), TypeError),
            ("selection-visible", _with(args, 4, dataclasses.replace(
                selection, visible_rows=3)), ValueError),
            ("selection-short", _with(args, 4, dataclasses.replace(
                selection, selected=selection.selected[:-1])), ValueError),
            ("selection-object-field", _with(args, 4, dataclasses.replace(
                selection, selected=object())), TypeError),
        )
        for label, variant, error in cases:
            with self.subTest(case=label):
                _rejected_before_evaluation(self, variant, error)
        for value, error in (
                (SHAPE[:-1], ValueError),
                (SHAPE + (1,), ValueError),
                ((True,) + SHAPE[1:], TypeError),
                ((SHAPE[0], SHAPE[1], 0) + SHAPE[3:], ValueError),
                ((SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:], ValueError),
                (SHAPE[:4] + (3,) + SHAPE[5:], ValueError),
                (SHAPE[:-1] + (33,), ValueError),
        ):
            with self.subTest(shape=value):
                _rejected_before_evaluation(
                    self, args, error, shape=value)
        for value, error in ((True, TypeError), (0, ValueError),
                             (12289, ValueError)):
            with self.subTest(max_precision=value):
                _rejected_before_evaluation(
                    self, args, error, max_precision=value)

    def test_metadata_union_precedes_payload_reads(self):
        args, _ = support.baseline(3)

        def partner(role):
            if role == "shared.main_packed":
                return "shared.main_scales"
            if role == "shared.main_scales":
                return "shared.main_packed"
            if role in ("state.swa_bf16", "selection.selected"):
                return "shared.main_packed"
            return "selection.selected"

        for role in support.ROLE_PATHS:
            values = support.get_role(args, role)
            bomb = support.replace_role(
                args, role, support.ExplodingPayload(len(values)))
            other = partner(role)
            other_values = support.get_role(bomb, other)
            variant = support.replace_role(bomb, other, other_values[:-1])
            with self.subTest(role=role):
                _rejected_before_evaluation(self, variant, ValueError)
        late = support.replace_role(
            args, "params.wo_a.weight_bf16",
            support.ExplodingPayload(len(args[5].wo_a.weight_bf16)))
        late = support.replace_role(
            late, "params.wq_a.w_codes",
            support.get_role(args, "params.wq_a.w_codes")[:-1])
        _rejected_before_evaluation(self, late, ValueError)
        bomb_input = support.replace_role(
            args, "input", support.ExplodingPayload(len(args[0])))
        _rejected_before_evaluation(
            self, _with(bomb_input, 1, -1), ValueError)

    def test_finite_domains_and_selected_scales_reject_before_evaluation(self):
        args, _ = support.baseline(3)
        values = {
            "input": args[0],
            "params.q_norm_weight_bf16": args[5].q_norm_weight_bf16,
            "params.kv_norm_weight_bf16": args[5].kv_norm_weight_bf16,
            "params.sink_bits": args[5].sink_bits,
            "params.wq_a.w_codes": args[5].wq_a.w_codes,
            "params.wq_a.scale_b": args[5].wq_a.scale_b,
            "params.wq_b.w_codes": args[5].wq_b.w_codes,
            "params.wkv.w_codes": args[5].wkv.w_codes,
            "params.wo_b.w_codes": args[5].wo_b.w_codes,
            "params.wo_b.scale_b": args[5].wo_b.scale_b,
            "params.wo_a.weight_bf16": args[5].wo_a.weight_bf16,
        }
        cases = (
            ("input-inf", "input", (INF16,) + values["input"][1:],
             ValueError),
            ("input-nan", "input", (NAN16,) + values["input"][1:],
             ValueError),
            ("input-bool", "input", (True,) + values["input"][1:],
             TypeError),
            ("q-norm-inf", "params.q_norm_weight_bf16",
             (INF16,) + values["params.q_norm_weight_bf16"][1:], ValueError),
            ("kv-norm-inf", "params.kv_norm_weight_bf16",
             (INF16,) + values["params.kv_norm_weight_bf16"][1:], ValueError),
            ("sink-nan", "params.sink_bits",
             (NAN32,) + values["params.sink_bits"][1:], ValueError),
            ("wq-a-codes", "params.wq_a.w_codes",
             (0x7F,) + values["params.wq_a.w_codes"][1:], ValueError),
            ("wq-a-scales", "params.wq_a.scale_b",
             (0xFF,) + values["params.wq_a.scale_b"][1:], ValueError),
            ("wq-b-codes", "params.wq_b.w_codes",
             (0x7F,) + values["params.wq_b.w_codes"][1:], ValueError),
            ("wkv-codes", "params.wkv.w_codes",
             (0x7F,) + values["params.wkv.w_codes"][1:], ValueError),
            ("wo-b-codes", "params.wo_b.w_codes",
             (0x7F,) + values["params.wo_b.w_codes"][1:], ValueError),
            ("wo-b-scales", "params.wo_b.scale_b",
             (0xFF,) + values["params.wo_b.scale_b"][1:], ValueError),
            ("wo-a", "params.wo_a.weight_bf16",
             (INF16,) + values["params.wo_a.weight_bf16"][1:], ValueError),
        )
        for label, role, replacement, error in cases:
            with self.subTest(case=label):
                _rejected_before_evaluation(
                    self, support.replace_role(args, role, replacement), error)
        args7, _ = support.baseline(7)
        shared = args7[3]
        packed_stride, scale_stride = HEAD_DIM // 2, HEAD_DIM // 16
        for scale in (0x00, 0x7F, 0xFF):
            with self.subTest(scale=scale):
                scales = list(shared.main_scales)
                scales[3 * scale_stride:4 * scale_stride] = (
                    [scale] * scale_stride)
                _rejected_before_evaluation(
                    self, _with(args7, 3, dataclasses.replace(
                        shared, main_scales=tuple(scales))), ValueError)
        packed = list(shared.main_packed)
        packed[3 * packed_stride] = -1
        _rejected_before_evaluation(
            self, _with(args7, 3, dataclasses.replace(
                shared, main_packed=tuple(packed))), ValueError)

    def test_snapshot_survives_project_stage_mutation(self):
        base, wanted = support.baseline(3)
        args = support.as_lists(base)
        sources = [support.get_role(args, role)
                   for role in support.ROLE_PATHS]
        with _project_mutation(self, sources) as fired:
            actual = support.run(*args)
        self.assertEqual(fired, [True])
        support.assert_step(self, actual, wanted)

    def test_reference_source_uses_existing_core_no_trace_or_numeric_copy(self):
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
        for name in ("_prepare", "_project", "_consume"):
            self.assertIn(name, calls)
        for name in ("trace_ratio1_reuse_attention", "_evaluate",
                     "trace_reindex_attention", "trace_ratio1_attention",
                     "trace_ratio1_kv", "trace_compressed_attention"):
            self.assertNotIn(name, calls)
        for name in ("dequantize_main_kv", "dequantize_swa", "fp8_linear",
                     "act_quant", "rms_norm", "bf16_grouped_linear"):
            self.assertNotIn(name, calls)
        self.assertFalse(any(name.startswith("trace_") for name in calls))
        for name in definitions:
            self.assertFalse(name.startswith(
                ("_decode", "_dequantize", "_quantize", "_dot", "_matmul",
                 "_bf16", "_fp8")), name)


class RuntimeFailureTests(unittest.TestCase):
    def test_late_failure_publishes_nothing_and_retry_matches(self):
        base, wanted = support.baseline(3)
        args = support.as_lists(base)
        before = support.payload_values(args)
        state_before = (args[2].next_position, tuple(args[2].swa_bf16))
        for name in ("_project", "_consume"):
            targets = support.targets(name)
            self.assertTrue(targets, name)
            with self.subTest(stage=name):
                calls = []
                with _construction_observer() as constructed, \
                        contextlib.ExitStack() as stack:
                    for owner, attribute in targets:
                        real = getattr(owner, attribute)

                        def fail(*values, _real=real, **options):
                            calls.append(1)
                            raise ValueError(
                                f"P0063 injected {name} failure")

                        stack.enter_context(patch.object(
                            owner, attribute, side_effect=fail))
                    with self.assertRaisesRegex(ValueError, "injected"):
                        support.run(*args)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(constructed, [])
                self.assertEqual(support.payload_values(args), before)
                self.assertEqual(
                    (args[2].next_position, tuple(args[2].swa_bf16)),
                    state_before)
                first = support.run(*args)
                support.assert_step(self, first, wanted)
                second = support.run(*args)
                self.assertEqual(first, second)

    def test_authentication_exhaustion_propagates_without_publication(self):
        base, wanted = support.baseline(3)
        args = support.as_lists(base)
        before = support.payload_values(args)
        state_before = (args[2].next_position, tuple(args[2].swa_bf16))
        with _construction_observer() as constructed:
            with patch.object(
                    impl._shared_core, "_consume",
                    side_effect=ArithmeticError("P0063 exhausted")):
                with self.assertRaisesRegex(ArithmeticError, "exhausted"):
                    support.run(*args)
        self.assertEqual(constructed, [])
        self.assertEqual(support.payload_values(args), before)
        self.assertEqual(
            (args[2].next_position, tuple(args[2].swa_bf16)), state_before)
        support.assert_step(self, support.run(*args), wanted)

    def test_sources_stay_unchanged_on_success_rejection_and_runtime(self):
        base, wanted = support.baseline(3)
        for kind in ("success", "rejection", "runtime"):
            with self.subTest(kind=kind):
                args = support.as_lists(base)
                if kind == "rejection":
                    scales = list(support.get_role(
                        args, "shared.main_scales"))
                    scales[-1] = 0x7F
                    args = support.replace_role(
                        args, "shared.main_scales", scales)
                before = support.payload_values(args)
                state_before = (args[2].next_position,
                                tuple(args[2].swa_bf16))
                selection_before = tuple(args[4].selected)
                if kind == "success":
                    support.assert_step(self, support.run(*args), wanted)
                elif kind == "rejection":
                    with self.assertRaises(ValueError):
                        support.run(*args)
                else:
                    with patch.object(
                            impl._shared_core, "_consume",
                            side_effect=ValueError("P0063 injected runtime")):
                        with self.assertRaises(ValueError):
                            support.run(*args)
                self.assertEqual(support.payload_values(args), before)
                self.assertEqual(
                    (args[2].next_position, tuple(args[2].swa_bf16)),
                    state_before)
                self.assertEqual(tuple(args[4].selected), selection_before)


SUITES = {
    "all": (NumericTests, HandoffTests, LongContextTests, ReadGuardTests,
            SensitivityTests, ContractTests, RuntimeFailureTests),
    "combination": (NumericTests, HandoffTests, LongContextTests),
    "contract": (ContractTests, RuntimeFailureTests),
    "sensitivity": (ReadGuardTests, SensitivityTests),
}


if __name__ == "__main__":
    sys.exit(support.make_main(
        MARKER, SUITES,
        "P0063 ratio-1 Reuse attention runtime acceptance")())
