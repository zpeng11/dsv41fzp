#!/usr/bin/env python3
"""P0066 single-sequence ratio-1 Reuse residual sublayer acceptance.

Numeric truth comes only from ``ratio1_reuse_attention_sublayer_test_support`` /
``ratio1_reuse_attention_sublayer_expected``, which compose the accepted
test-side mHC/RMSNorm expectations with the independent ratio-1 Reuse
expectation and restate the reviewed progress/window rule.  The composition
under test is never used as its own oracle.  Ordinary and trace share one
cached expectation on ordinary material; the selection-cap case is evaluated
once.

Metadata, type and content checks are grouped as subtests.  Runtime failures
are injected at the reviewed seams (``hc_pre`` / ``rms_norm`` /
``runtime._ratio1_reuse_attention_step`` / ``hc_post``) with legal external
encodings and are reported as controlled probes, never as naturally reachable
states.  Concurrency is excluded: snapshots are probed by sequential mutation
at a seam and between calls.

Entry points:
    python3 tests/attn/test_ratio1_reuse_attention_sublayer.py
    python3 tests/attn/test_ratio1_reuse_attention_sublayer.py --suite combination
    python3 tests/attn/test_ratio1_reuse_attention_sublayer.py --suite contract
    python3 tests/attn/test_ratio1_reuse_attention_sublayer.py --suite sensitivity
    python3 tests/attn/test_ratio1_reuse_attention_sublayer.py --case <name substring>
"""

import ast
import contextlib
import dataclasses
import inspect
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
import ratio1_reuse_attention_fixture as reuse_fixture  # noqa: E402
import ratio1_reuse_attention_sublayer_test_support as support  # noqa: E402
from ref import ratio1_reuse_attention_sublayer as impl  # noqa: E402

MARKER = "P0066_RATIO1_REUSE_ATTENTION_SUBLAYER_CASES"
MODEL_SHAPE = support.MODEL_SHAPE
SHAPE = support.SHAPE
H = support.H
D = support.D
HEAD_DIM = support.HEAD_DIM
TOPK = support.TOPK
CONTEXT = support.CONTEXT
WINDOW = support.WINDOW
INF16, NAN16 = support.INF16, support.NAN16
INF32, NAN32 = support.INF32, support.NAN32
_UNSET = support._UNSET


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


def _fields(value):
    return support._fields(value)


def _with_params(args, params_value):
    return (args[0], args[1], args[2], args[3], args[4], args[5], params_value)


def _with_shared(args, shared):
    return (args[0], args[1], args[2], args[3], shared, args[5], args[6])


def _numeric_guard(error):
    targets = list(support.numeric_targets())
    targets.extend(support.reuse_targets())
    if not targets:
        raise AssertionError("the sublayer exposes no numeric seam")
    stack = contextlib.ExitStack()
    for owner, name in targets:
        if not callable(getattr(owner, name, None)):
            raise AssertionError(f"missing reviewed numeric seam {name}")
        stack.enter_context(patch.object(owner, name, side_effect=error))
    return stack


def assert_rejected_before_eval(test, args, error, **options):
    guard = PrematureEvaluation("numeric stage reached before rejection")
    with _numeric_guard(guard):
        with test.assertRaises(error):
            support.run(*args, **options)


@contextlib.contextmanager
def guarded_constructions():
    with patch.object(
            impl, "Ratio1ReuseAttentionSublayerOutput",
            side_effect=PartialResultPublished("output")), patch.object(
            impl, "Ratio1ReuseAttentionSublayerTrace",
            side_effect=PartialResultPublished("trace")):
        yield


@contextlib.contextmanager
def reuse_patch(*, input_value=_UNSET, state_swa=_UNSET, hidden_bits=_UNSET):
    targets = support.reuse_targets()
    if not targets:
        raise AssertionError("the Reuse runtime exposes no uncommitted step")
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            real = getattr(owner, name)

            def replacement(*values, _real=real, **options):
                result = support.rewrite_reuse_call(
                    _real, values, options, input_value=input_value,
                    state_swa=state_swa)
                if hidden_bits is not _UNSET:
                    result = support.corrupt_hidden(result, hidden_bits)
                return result

            stack.enter_context(
                patch.object(owner, name, side_effect=replacement))
        yield


class CombinationTests(unittest.TestCase):
    def test_full_runtime_formal_result_drives_sublayer(self):
        import ratio1_attention_runtime_fixture as full_support
        from ref.ratio1_reuse_attention import make_ratio1_reuse_selection

        shape = support.SHAPE_SINGLE
        full_shape = shape + (1, 64)
        source = full_support.run(
            full_support.input_token(0, full_shape), 0,
            full_support.empty_state(full_shape), full_support.params(full_shape),
            shape=full_shape)
        selection = make_ratio1_reuse_selection(source.attention)
        self.assertIs(selection.selected, source.attention.selection.selected)
        shared = support.SHARED_TYPE(
            source.state.main_packed, source.state.main_scales)
        args = (support.residual(shape), support.INCOMING, 0,
                support.empty_state(shape), shared, selection,
                support.params(shape))
        before = (source.state, source.attention)
        wanted = support.expected_step(*args, shape=shape)
        support.assert_both(self, args, wanted, shape=shape)
        with patch.object(impl, "hc_post",
                          side_effect=ValueError("P0066 downstream failure")):
            with self.assertRaisesRegex(ValueError, "downstream failure"):
                support.run(*args, shape=shape)
        self.assertEqual((source.state, source.attention), before)
        self.assertIs(shared.main_packed, source.state.main_packed)
        self.assertIs(shared.main_scales, source.state.main_scales)
        self.assertEqual(args[3].next_position, 0)
        support.assert_output(self, support.run(*args, shape=shape), wanted)

    def test_empty_state_single_step(self):
        args = support.fixture(0)
        wanted = support.expected_step(*args)
        support.assert_both(self, args, wanted)
        ordinary = support.result(0, shape=SHAPE)
        support.assert_output(self, ordinary, wanted)
        self.assertEqual(ordinary.state.next_position, 1)
        self.assertEqual(len(ordinary.state.swa_bf16), HEAD_DIM)
        self.assertNotEqual(tuple(support.INCOMING), wanted["next_pre_bits"])
        self.assertTrue(any(support.INCOMING))

    def test_four_step_chain_continues_prior_state(self):
        committed = support.empty_state()
        previous = None
        for position in range(4):
            with self.subTest(position=position):
                args = list(support.fixture(position))
                args[3] = committed
                args = tuple(args)
                wanted = support.expected_step(*args)
                ordinary = support.run(*args)
                traced = support.run(*args, observe=True)
                support.assert_output(self, ordinary, wanted)
                support.assert_trace(self, traced, wanted)
                self.assertEqual(traced.output, ordinary)
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM)
                if previous is not None:
                    self.assertEqual(
                        ordinary.state.swa_bf16[:len(previous.swa_bf16)],
                        previous.swa_bf16)
                self.assertNotEqual(tuple(support.INCOMING),
                                    wanted["next_pre_bits"])
                previous = ordinary.state
                committed = ordinary.state

    def test_baseline_nondefault_pre_shares_ordinary_and_trace(self):
        args, wanted = support.baseline(3)
        self.assertNotEqual(tuple(support.INCOMING), wanted["next_pre_bits"])
        self.assertTrue(any(support.INCOMING))
        ordinary = support.result(3)
        traced = support.run(*args, observe=True)
        support.assert_output(self, ordinary, wanted)
        support.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(traced.collapsed_bf16, wanted["collapsed_bf16"])
        self.assertEqual(traced.normalized_bf16, wanted["normalized_bf16"])

    def test_window_eviction_positions_126_to_128(self):
        for position in (126, 127, 128):
            with self.subTest(position=position):
                args, wanted = support.baseline(position)
                ordinary = support.result(position)
                support.assert_output(self, ordinary, wanted)
                previous = args[3]
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, WINDOW - 1) * HEAD_DIM)
                if position >= WINDOW - 1:
                    self.assertEqual(
                        ordinary.state.swa_bf16,
                        tuple(previous.swa_bf16)[HEAD_DIM:] +
                        tuple(ordinary.current_kv_bf16))

    def test_selection_cap_representative_consumption(self):
        position = 512
        args, wanted = support.baseline(position, selection_variant=1)
        ordinary = support.result(position, selection_variant=1)
        support.assert_output(self, ordinary, wanted)
        selection = args[5]
        self.assertEqual(len(selection.selected), TOPK)
        self.assertEqual(tuple(selection.selected),
                         tuple(range(position + 1 - TOPK, position + 1)))
        self.assertEqual(selection.visible_rows, position + 1)
        self.assertEqual(ordinary.state.next_position, position + 1)
        self.assertEqual(len(ordinary.current_kv_bf16), HEAD_DIM)
        self.assertEqual(len(ordinary.state.swa_bf16),
                         (WINDOW - 1) * HEAD_DIM)


class ContractTests(unittest.TestCase):
    def test_dataclass_fields_progress_and_frozen(self):
        self.assertEqual(_fields(impl.Ratio1ReuseAttentionSublayerParams),
                         support.PARAMS_FIELDS)
        self.assertEqual(_fields(impl.Ratio1ReuseAttentionSublayerOutput),
                         support.OUTPUT_FIELDS)
        self.assertEqual(_fields(impl.Ratio1ReuseAttentionSublayerTrace),
                         support.TRACE_FIELDS)
        state = support.empty_state()
        self.assertEqual(_fields(state), support.STATE_FIELDS)
        self.assertEqual(state.next_position, 0)
        self.assertIs(type(state.swa_bf16), tuple)
        self.assertEqual(state.swa_bf16, ())
        for position in (0, 1, 3, 126, 127, 128):
            with self.subTest(position=position):
                args = support.fixture(position)
                state = args[3]
                self.assertIs(type(state.next_position), int)
                self.assertEqual(state.next_position, position)
                self.assertEqual(len(state.swa_bf16),
                                 min(position, WINDOW - 1) * HEAD_DIM)
        support.assert_frozen(self, support.params())
        support.assert_frozen(self, state)

    def test_external_types_shapes_bool_finite_reject_before_eval(self):
        base = support.baseline(3)[0]
        residual_bf16, incoming, position, state, shared, selection, \
            params_value = base
        two_d = memoryview(bytearray(2 * len(residual_bf16))).cast(
            "H", shape=(len(residual_bf16), 1))
        cases = []

        def add(label, variant, error=ValueError, **options):
            cases.append((label, variant, error, options))

        add("residual-object", (object(),) + base[1:], TypeError)
        add("residual-2d", (two_d,) + base[1:], TypeError)
        add("residual-length", (tuple(residual_bf16)[:-1],) + base[1:])
        add("residual-bool", (tuple(residual_bf16)[:-1] + (True,),) + base[1:],
            TypeError)
        add("residual-nonfinite", (tuple(residual_bf16)[:-1] + (INF16,),) +
            base[1:])
        add("incoming-object", (residual_bf16, object()) + base[2:], TypeError)
        add("incoming-length", (residual_bf16, tuple(incoming)[:-1]) +
            base[2:])
        add("incoming-bool", (residual_bf16, tuple(incoming)[:-1] + (True,)) +
            base[2:], TypeError)
        add("incoming-nonfinite", (residual_bf16,
                                   tuple(incoming)[:-1] + (INF32,)) + base[2:])
        add("position-bool", (residual_bf16, incoming, True) + base[3:],
            TypeError)
        add("position-float", (residual_bf16, incoming, 3.0) + base[3:],
            TypeError)
        add("position-negative", (residual_bf16, incoming, -1) + base[3:])
        add("position-context", (residual_bf16, incoming, CONTEXT) + base[3:])
        add("position-mismatch", (residual_bf16, incoming, 2) + base[3:])
        add("state-object", (residual_bf16, incoming, position, object()) +
            base[4:], TypeError)
        add("state-next-bool", (residual_bf16, incoming, position,
                                dataclasses.replace(state, next_position=True)) +
            base[4:], TypeError)
        add("state-next-negative", (residual_bf16, incoming, position,
                                    dataclasses.replace(
                                        state, next_position=-1)) + base[4:])
        add("state-next-over", (residual_bf16, incoming, position,
                                dataclasses.replace(
                                    state, next_position=CONTEXT + 1)) + base[4:])
        add("state-swa-length", support.replace_role(
            base, "state.swa_bf16", state.swa_bf16[:-1]))
        add("state-swa-extra", support.replace_role(
            base, "state.swa_bf16", state.swa_bf16 + state.swa_bf16[:HEAD_DIM]))
        add("state-swa-nonfinite", support.replace_role(
            base, "state.swa_bf16", (INF16,) + state.swa_bf16[1:]))
        add("state-swa-bool", support.replace_role(
            base, "state.swa_bf16", (True,) + state.swa_bf16[1:]), TypeError)
        add("shared-object", (residual_bf16, incoming, position, state,
                              object()) + base[5:], TypeError)
        add("shared-packed-object", _with_shared(
            base, dataclasses.replace(shared, main_packed=object())), TypeError)
        add("shared-packed-short", _with_shared(
            base, dataclasses.replace(shared, main_packed=shared.main_packed[:-1])))
        add("shared-scales-short", _with_shared(
            base, dataclasses.replace(shared, main_scales=shared.main_scales[:-1])))
        add("selection-object", (residual_bf16, incoming, position, state,
                                 shared, object(), params_value), TypeError)
        add("selection-position", support.replace_role(
            base, "selection.position", True), TypeError)
        add("selection-visible", support.replace_role(
            base, "selection.visible_rows", 3))
        add("selection-short", support.replace_role(
            base, "selection.selected", tuple(selection.selected)[:-1]))
        add("selection-object-field", support.replace_role(
            base, "selection.selected", object()), TypeError)
        add("selection-order", support.replace_role(
            base, "selection.selected",
            tuple(reversed(tuple(selection.selected)))))
        add("selection-outside", support.replace_role(
            base, "selection.selected", (CONTEXT + 1,) +
            tuple(selection.selected)[1:]))
        add("params-object", _with_params(base, object()), TypeError)
        add("params-hc-object", _with_params(
            base, dataclasses.replace(params_value, hc=object())), TypeError)
        add("params-attention-object", _with_params(
            base, dataclasses.replace(params_value, attention=object())),
            TypeError)
        add("params-attention-field", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    params_value.attention, q_norm_weight_bf16=object()))),
            TypeError)
        add("params-matrix-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    params_value.attention, wq_a=object()))), TypeError)
        for label, dim, error in (("hc-dim-bool", True, TypeError),
                                 ("hc-dim-zero", 0, ValueError),
                                 ("hc-dim-wrong", D + 1, ValueError)):
            forged = support.forge_hc(params_value.hc, dim=dim)
            add(label, _with_params(
                base, dataclasses.replace(params_value, hc=forged)), error)
        add("hc-fn-length", support.replace_role(
            base, "hc.fn_bits", params_value.hc.fn_bits[:-1]))
        add("hc-fn-nonfinite", support.replace_role(
            base, "hc.fn_bits",
            (INF32,) + tuple(params_value.hc.fn_bits)[1:]))
        add("hc-scale-length", support.replace_role(
            base, "hc.scale_bits", params_value.hc.scale_bits[:-1]))
        add("hc-base-length", support.replace_role(
            base, "hc.base_bits", params_value.hc.base_bits[:-1]))
        add("hc-base-nonfinite", support.replace_role(
            base, "hc.base_bits",
            (NAN32,) + tuple(params_value.hc.base_bits)[1:]))
        add("norm-length", support.replace_role(
            base, "norm_weight_bf16", params_value.norm_weight_bf16[:-1]))
        add("norm-bool", support.replace_role(
            base, "norm_weight_bf16",
            (True,) + tuple(params_value.norm_weight_bf16)[1:]), TypeError)
        add("norm-nonfinite", support.replace_role(
            base, "norm_weight_bf16",
            (INF16,) + tuple(params_value.norm_weight_bf16)[1:]))
        for role, value, error in (
                ("attention.wq_a.w_codes", 0x7F, ValueError),
                ("attention.wq_a.scale_b", 0xFF, ValueError),
                ("attention.wq_b.w_codes", 0x7F, ValueError),
                ("attention.wq_b.scale_b", 0xFF, ValueError),
                ("attention.wkv.w_codes", 0x7F, ValueError),
                ("attention.wkv.scale_b", 0xFF, ValueError),
                ("attention.wo_b.w_codes", 0x7F, ValueError),
                ("attention.wo_b.scale_b", 0xFF, ValueError),
                ("attention.wo_a.weight_bf16", INF16, ValueError),
                ("attention.q_norm_weight_bf16", INF16, ValueError),
                ("attention.kv_norm_weight_bf16", INF16, ValueError),
                ("attention.sink_bits", NAN32, ValueError)):
            values = support.get_role(base, role)
            add(role, support.replace_role(
                base, role, (value,) + tuple(values)[1:]), error)
        add("shape-length", base, ValueError, shape=SHAPE[:-1])
        add("shape-extra", base, ValueError, shape=SHAPE + (1,))
        add("shape-bool", base, TypeError, shape=(True,) + SHAPE[1:])
        add("shape-zero-heads", base, ValueError,
            shape=(SHAPE[0], SHAPE[1], 0) + SHAPE[3:])
        add("shape-head-dim", base, ValueError,
            shape=(SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:])
        add("shape-groups", base, ValueError,
            shape=SHAPE[:4] + (3,) + SHAPE[5:])
        add("shape-o-rank", base, ValueError, shape=SHAPE[:-1] + (33,))
        add("precision-bool", base, TypeError, max_precision=True)
        add("precision-zero", base, ValueError, max_precision=0)
        add("precision-high", base, ValueError, max_precision=12289)
        for label, variant, error, options in cases:
            with self.subTest(case=label, error=error.__name__):
                assert_rejected_before_eval(self, variant, error, **options)
        for observe in (None, 1, "yes"):
            with self.subTest(trace=observe):
                with self.assertRaises(TypeError):
                    support.run(*base, observe=observe)

    def test_metadata_union_precedes_payload_for_every_role(self):
        base = support.baseline(3)[0]
        late_roles = ("hc.base_bits", "selection.selected",
                      "attention.sink_bits", "attention.wo_a.weight_bf16")
        for role in support.ROLE_PATHS:
            values = support.get_role(base, role)
            bomb = support.replace_role(
                base, role, support.ExplodingPayload(len(values)))
            for late in late_roles:
                if late == role:
                    continue
                with self.subTest(role=role, late=late):
                    late_values = tuple(support.get_role(bomb, late))[:-1]
                    variant = support.replace_role(bomb, late, late_values)
                    assert_rejected_before_eval(
                        self, variant, (ValueError, TypeError))

    def test_each_payload_is_snapshotted_once(self):
        args, wanted = support.baseline(3)
        selected = tuple(args[5].selected)
        for observe in (False, True):
            with self.subTest(observe=observe):
                variant = args
                sources = {}
                for role in support.ROLE_PATHS:
                    values = support.get_role(args, role)
                    if role == "shared.main_packed":
                        source = support.selected_payload(
                            values, HEAD_DIM // 2, selected, role)
                    elif role == "shared.main_scales":
                        source = support.selected_payload(
                            values, HEAD_DIM // 16, selected, role)
                    else:
                        source = support.OnePassPayload(values)
                    sources[role] = source
                    variant = support.replace_role(variant, role, source)
                actual = support.run(*variant, observe=observe)
                (support.assert_trace if observe else support.assert_output)(
                    self, actual, wanted)
                for role, source in sources.items():
                    if role in ("shared.main_packed", "shared.main_scales"):
                        stride = (HEAD_DIM // 2 if role ==
                                  "shared.main_packed" else HEAD_DIM // 16)
                        self.assertEqual(source.outside_reads, [], role)
                        for slot in selected:
                            for index in range(slot * stride,
                                               (slot + 1) * stride):
                                self.assertEqual(
                                    source.reads.get(index), 1, (role, index))
                    else:
                        self.assertEqual(source.reads, len(source), role)

    def test_snapshots_survive_reuse_seam_mutation(self):
        args, wanted = support.baseline(3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                variant = support.as_lists(args)
                sources = [support.get_role(variant, role)
                           for role in support.ROLE_PATHS]
                targets = support.reuse_targets()
                self.assertTrue(targets)
                fired = [False]
                with contextlib.ExitStack() as stack:
                    for owner, name in targets:
                        real = getattr(owner, name)

                        def mutate_then_run(*values, _real=real, **options):
                            if not fired[0]:
                                fired[0] = True
                                for source in sources:
                                    source[:] = [0] * len(source)
                            return _real(*values, **options)

                        stack.enter_context(patch.object(
                            owner, name, side_effect=mutate_then_run))
                    actual = support.run(*variant, observe=observe)
                self.assertTrue(fired[0])
                (support.assert_trace if observe else support.assert_output)(
                    self, actual, wanted)

    def test_cross_call_snapshot_is_fresh(self):
        args, wanted = support.baseline(3)
        variant = support.as_lists(args)
        first = support.run(*variant)
        support.assert_output(self, first, wanted)
        residual_list = support.get_role(variant, "residual")
        incoming_list = support.get_role(variant, "incoming")
        norm_list = support.get_role(variant, "norm_weight_bf16")
        residual_list[:] = [0x3F80 if index % 2 == 0 else 0xBF80
                            for index in range(len(residual_list))]
        incoming_list[:] = [0x3F800000, 0xBF000000, 0x3F000000, 0xBF800000]
        norm_list[:] = [0x3F80 if index % 2 == 0 else 0xBF80
                        for index in range(len(norm_list))]
        second_wanted = support.expected_step(*variant)
        second = support.run(*variant)
        support.assert_output(self, second, second_wanted)
        self.assertNotEqual(second.residual_bf16, wanted["residual_bf16"])
        self.assertNotEqual(second_wanted["state"], wanted["state"])

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        base = support.baseline(3)[0]
        for kind in ("success", "rejection", "runtime"):
            with self.subTest(kind=kind):
                variant = support.as_lists(base)
                if kind == "rejection":
                    support.get_role(variant, "norm_weight_bf16")[0] = INF16
                before = support.payload_values(variant)
                if kind == "success":
                    support.run(*variant)
                elif kind == "rejection":
                    with self.assertRaises(ValueError):
                        support.run(*variant)
                else:
                    with patch.object(
                            impl.runtime, "_ratio1_reuse_attention_step",
                            side_effect=ValueError(
                                "P0066 injected runtime")):
                        with self.assertRaises(ValueError):
                            support.run(*variant)
                self.assertEqual(support.payload_values(variant), before)

    def test_output_and_trace_fields_share_state(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        traced = support.run(*args, observe=True)
        self.assertIsInstance(ordinary, impl.Ratio1ReuseAttentionSublayerOutput)
        self.assertIsInstance(traced, impl.Ratio1ReuseAttentionSublayerTrace)
        self.assertEqual(_fields(ordinary), support.OUTPUT_FIELDS)
        self.assertEqual(_fields(traced), support.TRACE_FIELDS)
        support.assert_frozen(self, ordinary)
        support.assert_frozen(self, traced)
        self.assertEqual(traced.output, ordinary)
        self.assertIsInstance(ordinary.state, support.STATE_TYPE)
        self.assertEqual(_fields(ordinary.state), support.STATE_FIELDS)
        support.assert_frozen(self, ordinary.state)
        self.assertEqual(ordinary.state.next_position, 4)
        self.assertIs(type(ordinary.next_pre_bits), tuple)
        self.assertEqual(len(ordinary.next_pre_bits), H)
        self.assertIs(type(ordinary.residual_bf16), tuple)
        self.assertEqual(len(ordinary.residual_bf16), H * D)
        self.assertIs(type(ordinary.current_kv_bf16), tuple)
        self.assertEqual(len(ordinary.current_kv_bf16), HEAD_DIM)
        self.assertFalse(hasattr(ordinary, "selection"))
        self.assertFalse(hasattr(ordinary, "hidden_bf16"))
        self.assertFalse(hasattr(traced, "qr_bf16"))
        for name in ("collapsed_bf16", "normalized_bf16",
                     "attention_hidden_bf16"):
            self.assertIs(type(getattr(traced, name)), tuple, name)
            self.assertEqual(len(getattr(traced, name)), D, name)
        self.assertEqual(len(ordinary.state.swa_bf16),
                         min(4, WINDOW - 1) * HEAD_DIM)

    def test_public_entries_route_to_fixed_model_shape(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(
            inspect.signature(impl._run).parameters["shape"].default,
            MODEL_SHAPE)
        sentinel = object()
        arguments = tuple(object() for _ in range(7))
        for entry, trace in (
                (impl.ratio1_reuse_attention_sublayer_step, False),
                (impl.trace_ratio1_reuse_attention_sublayer_step, True)):
            with patch.object(impl, "_run", return_value=sentinel) as core:
                self.assertIs(entry(*arguments), sentinel)
                core.assert_called_once()
                self.assertEqual(core.call_args.args, arguments)
                options = core.call_args.kwargs
                self.assertEqual(options.get("shape"), MODEL_SHAPE)
                self.assertIs(options.get("trace"), trace)

    def test_no_expected_import_or_old_trace_aggregation(self):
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
        self.assertFalse(any(name.startswith("trace_") for name in calls))
        for name in ("hc_mixes", "hc_pre", "rms_norm", "hc_post"):
            self.assertIn(name, calls)
        self.assertTrue(any(name in calls for name in (
            "_ratio1_reuse_attention_step", "ratio1_reuse_attention_step",
            "_ratio1_reuse_attention")))
        self.assertIn("ratio1_reuse_attention_sublayer_step", definitions)
        self.assertIn("trace_ratio1_reuse_attention_sublayer_step", definitions)

    def test_cli_positive_control_and_fail_closed_diagnostics(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        class Empty(unittest.TestCase):
            pass

        suites = {"all": (Selected,), "empty": (Empty,)}
        control = support.make_main(MARKER, suites, "P0066 control")

        def invoke(argv):
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = control(argv)
            return code, stdout.getvalue(), stderr.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            Selected.ran = False
            code, stdout, _ = invoke([
                "--suite", "all", "--case",
                "test_selected_positive_control", "--json",
                "--summary", str(path)])
            self.assertEqual(code, 0)
            self.assertTrue(Selected.ran)
            self.assertIn(f"{MARKER} 1", stdout)
            lines = [line for line in stdout.splitlines()
                     if line.startswith(f"{MARKER}_SUMMARY ")]
            self.assertEqual(len(lines), 1)
            emitted = json.loads(lines[0][len(f"{MARKER}_SUMMARY "):])
            written = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(emitted, written)
            for summary in (emitted, written):
                self.assertIs(summary["success"], True)
                self.assertEqual(summary["skipped"], 0)
                self.assertEqual(summary["run"], 1)
                self.assertEqual(summary["cases"], 1)
                self.assertEqual(summary["tests"][0]["status"], "pass")

        Selected.ran = False
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                control(["--suite", "unknown"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())
        self.assertFalse(Selected.ran)

        for argv, unmatched in (
                (["--suite", "all", "--case", "__p0066_no_match__"],
                 ["__p0066_no_match__"]),
                (["--suite", "all", "--case",
                  "test_selected_positive_control",
                  "--case", "__p0066_no_match__"],
                 ["__p0066_no_match__"]),
                (["--suite", "empty"], None)):
            Selected.ran = False
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "summary.json"
                code, stdout, _ = invoke(argv + ["--json", "--summary",
                                                 str(path)])
                self.assertEqual(code, 2)
                self.assertFalse(Selected.ran)
                self.assertIn(f"{MARKER} 0", stdout)
                summary = json.loads(path.read_text(encoding="utf-8"))
                self.assertIs(summary["success"], False)
                self.assertEqual(summary["skipped"], 0)
                self.assertEqual(summary["run"], 0)
                self.assertEqual(summary["cases"], 0)
                if unmatched is not None:
                    self.assertEqual(summary["unmatched"], unmatched)


class RuntimeTests(unittest.TestCase):
    def test_hidden_nonfinite_publishes_nothing_and_retry(self):
        args = support.as_lists(support.baseline(3)[0])
        wanted = support.baseline(3)[1]
        before = support.payload_values(args)
        for bits in (INF16, NAN16):
            with self.subTest(bits=bits):
                with reuse_patch(hidden_bits=bits), guarded_constructions():
                    with self.assertRaises(ValueError):
                        support.run(*args)
                self.assertEqual(support.payload_values(args), before)
        retried = support.run(*args)
        support.assert_output(self, retried, wanted)
        self.assertEqual(support.payload_values(args), before)

    def test_hc_post_failure_publishes_nothing_and_retry(self):
        args = support.as_lists(support.baseline(3)[0])
        wanted = support.baseline(3)[1]
        before = support.payload_values(args)
        real = impl.hc_post
        fired = [False]

        def fail_once(*values, **options):
            if not fired[0]:
                fired[0] = True
                raise ValueError("P0066 late hc_post failure")
            return real(*values, **options)

        for observe in (False, True):
            with self.subTest(observe=observe):
                fired[0] = False
                with patch.object(impl, "hc_post", side_effect=fail_once), \
                        guarded_constructions():
                    with self.assertRaisesRegex(
                            ValueError, "late hc_post failure"):
                        support.run(*args, observe=observe)
                self.assertTrue(fired[0])
                self.assertEqual(support.payload_values(args), before)
        retried = support.run(*args)
        support.assert_output(self, retried, wanted)
        self.assertEqual(support.payload_values(args), before)

    def test_arithmetic_errors_propagate_without_publication(self):
        args = support.as_lists(support.baseline(3)[0])
        before = support.payload_values(args)
        for label in ("hc-post", "reuse"):
            with self.subTest(case=label):
                if label == "hc-post":
                    context = patch.object(
                        impl, "hc_post",
                        side_effect=ArithmeticError("P0066 exhausted"))
                else:
                    context = patch.object(
                        impl.runtime, "_ratio1_reuse_attention_step",
                        side_effect=ArithmeticError("P0066 exhausted"))
                with context, guarded_constructions():
                    with self.assertRaisesRegex(
                            ArithmeticError, "exhausted"):
                        support.run(*args)
                self.assertEqual(support.payload_values(args), before)

    def test_final_residual_inf_is_kept(self):
        args, wanted = support.baseline(3)
        real = impl.hc_post

        def inf_post(*values):
            return support._first_replaced(real(*values), INF16)

        with patch.object(impl, "hc_post", side_effect=inf_post):
            actual = support.run(*args)
        self.assertEqual(actual.residual_bf16[0], INF16)
        self.assertNotEqual(actual.residual_bf16, wanted["residual_bf16"])
        support.assert_state(self, actual.state, wanted["state"])
        self.assertEqual(actual.next_pre_bits, wanted["next_pre_bits"])
        self.assertEqual(actual.current_kv_bf16, wanted["current_kv_bf16"])


class SensitivityTests(unittest.TestCase):
    def test_legal_wrong_selection_changes_formal_residual(self):
        shape = support.SHAPE_SINGLE
        position = TOPK
        args = list(support.fixture(position, shape=shape, zero=True))
        selected = support.SELECTION_TYPE(
            position, position + 1, tuple(range(TOPK)))
        wrong = support.SELECTION_TYPE(
            position, position + 1, tuple(range(1, TOPK + 1)))
        packed = [0] * ((position + 1) * shape[3] // 2)
        stride = shape[3] // 2
        packed[:stride] = [0x66] * stride
        packed[position * stride:(position + 1) * stride] = [0xEE] * stride
        shared = support.SHARED_TYPE(
            tuple(packed), (0x78,) * ((position + 1) * shape[3] // 16))
        args[0] = (0,) * (H * shape[0])
        args[3] = support.STATE_TYPE(
            position, (0,) * ((WINDOW - 1) * shape[3]))
        args[4] = shared
        args[5] = selected
        args[6] = dataclasses.replace(
            support.params(shape), attention=reuse_fixture.mutation_params(shape))
        args = tuple(args)
        changed = args[:5] + (wrong,) + args[6:]
        wanted = support.expected_step(*args, shape=shape)
        wrong_wanted = support.expected_step(*changed, shape=shape)
        correct = support.run(*args, shape=shape)
        actual = support.run(*changed, shape=shape)
        support.assert_output(self, correct, wanted)
        support.assert_output(self, actual, wrong_wanted)
        self.assertEqual((selected.position, selected.visible_rows),
                         (wrong.position, wrong.visible_rows))
        self.assertNotEqual(selected.selected, wrong.selected)
        self.assertEqual(support.formal_diff(wanted, wrong_wanted),
                         ("residual_bf16",))
        self.assertNotEqual(actual.residual_bf16, correct.residual_bf16)
        self.assertEqual(actual.state, correct.state)
        self.assertEqual(actual.current_kv_bf16, correct.current_kv_bf16)

    def test_material_is_nonzero_heterogeneous(self):
        args, wanted = support.baseline(3)
        residual_bf16 = args[0]
        copies = [tuple(residual_bf16[index * D:(index + 1) * D])
                  for index in range(H)]
        self.assertEqual(len(set(copies)), H)
        self.assertTrue(any(residual_bf16))
        self.assertTrue(any(support.INCOMING))
        self.assertEqual(len(set(support.INCOMING)), H)
        self.assertNotEqual(tuple(support.INCOMING), wanted["next_pre_bits"])
        self.assertTrue(any(args[6].norm_weight_bf16))
        self.assertGreater(len(set(args[6].norm_weight_bf16)), 1)
        self.assertNotEqual(wanted["collapsed_bf16"],
                            wanted["normalized_bf16"])

    def test_reinjected_next_pre_changes_state_window_and_residual(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        fault_wanted = support.expected_step(
            *args, fault="reinject-next-pre")
        next_pre = support.mixes(args[0], args[6])[0]
        real = impl.hc_pre

        def wrong_pre(residual_bf16, pre_bits):
            return real(residual_bf16, next_pre)

        with patch.object(impl, "hc_pre", side_effect=wrong_pre):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        difference = support.formal_diff(wanted, fault_wanted)
        self.assertIn("state", difference)
        self.assertTrue({"residual_bf16", "current_kv_bf16"} &
                        set(difference))
        self.assertNotEqual(actual.state.swa_bf16, ordinary.state.swa_bf16)
        self.assertNotEqual(actual.current_kv_bf16,
                            ordinary.current_kv_bf16)

    def test_omitted_residual_changes_only_formal_residual(self):
        args, wanted = support.baseline(3)
        fault_wanted = support.expected_step(*args, fault="omit-residual")

        def post_without_residual(x_bf16, residual_bf16, post_bits, comb_bits):
            return mhc_expected.expected_hc_post(
                tuple(x_bf16), tuple(residual_bf16), tuple(post_bits),
                tuple(comb_bits), fault="omit-residual")["output"]

        with patch.object(impl, "hc_post",
                          side_effect=post_without_residual):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        difference = support.formal_diff(wanted, fault_wanted)
        self.assertEqual(difference, ("residual_bf16",))
        self.assertNotEqual(actual.residual_bf16, wanted["residual_bf16"])

    def test_bypassed_and_wrong_norm_change_state_current_and_residual(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        real = impl.rms_norm

        def bypass(x_bf16, weight_bf16):
            return tuple(x_bf16)

        def wrong_weight(x_bf16, weight_bf16):
            return real(x_bf16, tuple(reversed(tuple(weight_bf16))))

        for fault, seam in (("bypass-normalize", bypass),
                            ("wrong-norm-weight", wrong_weight)):
            with self.subTest(fault=fault):
                fault_wanted = support.expected_step(*args, fault=fault)
                with patch.object(impl, "rms_norm", side_effect=seam):
                    actual = support.run(*args)
                support.assert_output(self, actual, fault_wanted)
                difference = support.formal_diff(wanted, fault_wanted)
                self.assertIn("state", difference)
                self.assertIn("current_kv_bf16", difference)
                self.assertNotEqual(actual.state.swa_bf16,
                                    ordinary.state.swa_bf16)
                self.assertNotEqual(actual.current_kv_bf16,
                                    ordinary.current_kv_bf16)

    def test_reuse_sees_collapsed_changes_state_current_and_residual(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        fault_wanted = support.expected_step(
            *args, fault="runtime-sees-collapsed")
        with reuse_patch(input_value=wanted["collapsed_bf16"]):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        difference = support.formal_diff(wanted, fault_wanted)
        self.assertIn("state", difference)
        self.assertIn("current_kv_bf16", difference)
        self.assertNotEqual(actual.state.swa_bf16, ordinary.state.swa_bf16)
        self.assertNotEqual(actual.current_kv_bf16, ordinary.current_kv_bf16)

    def test_source_window_misuse_changes_committed_window(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        source = reuse_fixture.local_rows(min(3, WINDOW - 1), HEAD_DIM, 9)
        fault_wanted = support.expected_step(
            *args, fault="source-local-window", source_swa=source)
        with reuse_patch(state_swa=source):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        difference = support.formal_diff(wanted, fault_wanted)
        self.assertIn("state", difference)
        self.assertNotIn("current_kv_bf16", difference)
        self.assertNotEqual(actual.state.swa_bf16, ordinary.state.swa_bf16)
        self.assertEqual(actual.state.next_position, ordinary.state.next_position)
        self.assertEqual(actual.current_kv_bf16, ordinary.current_kv_bf16)

    def test_post_uses_normalized_changes_only_formal_residual(self):
        args, wanted = support.baseline(3)
        fault_wanted = support.expected_step(
            *args, fault="post-uses-normalized")
        real = impl.hc_post

        def post_with_normalized(*values):
            values = list(values)
            values[0] = wanted["normalized_bf16"]
            return real(*values)

        with patch.object(impl, "hc_post",
                          side_effect=post_with_normalized):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        self.assertEqual(support.formal_diff(wanted, fault_wanted),
                         ("residual_bf16",))

    def test_selected_only_read_domain_and_selection_cap(self):
        position = 512
        args = support.fixture(position, selection_variant=1)
        residual_bf16, incoming, _, state, shared, selection, params_value = args
        selected = tuple(selection.selected)
        self.assertEqual(len(selected), TOPK)
        poisoned = support.poison_shared(shared, [0])
        wanted = support.expected_step(
            residual_bf16, incoming, position, state, poisoned, selection,
            params_value)
        packed = support.selected_payload(
            poisoned.main_packed, HEAD_DIM // 2, selected,
            "shared.main_packed")
        scales = support.selected_payload(
            poisoned.main_scales, HEAD_DIM // 16, selected,
            "shared.main_scales")
        variant = support.replace_role(
            support.replace_role(args, "shared.main_packed", packed),
            "shared.main_scales", scales)
        actual = support.run(*variant)
        support.assert_output(self, actual, wanted)
        for source in (packed, scales):
            self.assertEqual(source.outside_reads, [])
            for slot in selected:
                stride = source.stride
                for index in range(slot * stride, (slot + 1) * stride):
                    self.assertEqual(source.reads.get(index), 1)

        plain = support.replace_role(args, "shared", poisoned)
        support.assert_output(
            self, support.run(*plain),
            support.expected_step(*plain))

        for code in (0x00, 0x7F, 0xFF):
            with self.subTest(selected_scale=code):
                bad_scales = list(shared.main_scales)
                bad_scales[selected[0] * (HEAD_DIM // 16)] = code
                bad = dataclasses.replace(shared, main_scales=tuple(bad_scales))
                assert_rejected_before_eval(
                    self, support.replace_role(args, "shared", bad),
                    ValueError)


SUITES = {
    "all": (CombinationTests, ContractTests, RuntimeTests, SensitivityTests),
    "combination": (CombinationTests,),
    "contract": (ContractTests, RuntimeTests),
    "sensitivity": (SensitivityTests,),
}


if __name__ == "__main__":
    sys.exit(support.make_main(
        MARKER, SUITES,
        "P0066 ratio-1 Reuse attention residual sublayer acceptance")())
