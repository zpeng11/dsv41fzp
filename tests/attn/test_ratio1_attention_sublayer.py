#!/usr/bin/env python3
"""P0064 single-sequence ratio-1 Full residual sublayer acceptance.

Numeric truth comes only from tests/attn/ratio1_attention_sublayer_test_support,
which composes the accepted test-side mHC/RMSNorm expectations with the
independent ratio-1 runtime expectation.  The sublayer under test is never used
as its own oracle.  The long 513-row case is evaluated once; ordinary and trace
share one cached expectation on ordinary material.

Dense metadata, type and content checks are grouped as subtests.  Runtime
failures are injected at the documented seams (``hc_pre`` / ``rms_norm`` /
``runtime._evaluate`` / ``hc_post``) with legal external encodings and are not
claims about the real numeric domain.  Concurrency is excluded: snapshots are
probed by sequential mutation at a seam and between calls.

Entry points:
    python3 tests/attn/test_ratio1_attention_sublayer.py
    python3 tests/attn/test_ratio1_attention_sublayer.py --suite combination
    python3 tests/attn/test_ratio1_attention_sublayer.py --suite contract
    python3 tests/attn/test_ratio1_attention_sublayer.py --suite sensitivity
    python3 tests/attn/test_ratio1_attention_sublayer.py --case <name substring>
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
import ratio1_attention_sublayer_test_support as support  # noqa: E402
from ref import ratio1_attention_sublayer as impl  # noqa: E402
from ref.candidate_indexer import CandidateIndexerOutput  # noqa: E402

MARKER = "P0064_RATIO1_ATTENTION_SUBLAYER_CASES"
MODEL_SHAPE = support.MODEL_SHAPE
SHAPE = support.SHAPE
H = support.H
D = SHAPE[0]
HEAD_DIM = SHAPE[3]
TOPK = support.TOPK
CONTEXT = support.CONTEXT
INF16, NAN16 = support.INF16, support.NAN16
INF32, NAN32 = support.INF32, support.NAN32


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


def _fields(value):
    return support._fields(value)


def _same_first(values, replacement):
    return (replacement,) + tuple(values)[1:]


def _first_replaced(values, replacement):
    result = list(values)
    result[0] = replacement
    return tuple(result)


def _with_params(args, params_value):
    return (args[0], args[1], args[2], args[3], params_value)


def assert_rejected_before_eval(test, args, error, **options):
    guard = PrematureEvaluation("numeric stage reached before rejection")
    for observe in (False, True):
        with test.subTest(observe=observe):
            with patch.object(impl, "hc_mixes", side_effect=guard):
                with test.assertRaises(error):
                    support.run(*args, observe=observe, **options)


class CombinationTests(unittest.TestCase):
    def test_empty_state_four_step_chain(self):
        state = support.empty_state()
        config = support.params()
        for position in range(4):
            with self.subTest(position=position):
                args = (support.residual(), support.INCOMING, position,
                        state, config)
                wanted = support.expected_step(*args)
                ordinary = support.run(*args)
                traced = support.run(*args, observe=True)
                support.assert_output(self, ordinary, wanted)
                support.assert_trace(self, traced, wanted)
                self.assertEqual(traced.output, ordinary)
                self.assertNotEqual(tuple(support.INCOMING),
                                    wanted["next_pre_bits"])
                self.assertEqual(ordinary.state.next_position, position + 1)
                self.assertEqual(
                    ordinary.state.main_packed[:len(state.main_packed)],
                    tuple(state.main_packed))
                self.assertEqual(
                    ordinary.state.index_packed[:len(state.index_packed)],
                    tuple(state.index_packed))
                self.assertEqual(
                    len(ordinary.state.swa_bf16),
                    min(position + 1, support.WINDOW - 1) * HEAD_DIM)
                state = ordinary.state

    def test_baseline_nondefault_pre_shares_ordinary_and_trace(self):
        args, wanted = support.baseline(3)
        self.assertNotEqual(tuple(support.INCOMING), wanted["next_pre_bits"])
        self.assertTrue(any(support.INCOMING))
        ordinary = support.result(3)
        traced = support.run(*args, observe=True)
        support.assert_output(self, ordinary, wanted)
        support.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(traced.normalized_bf16, wanted["normalized_bf16"])
        self.assertEqual(traced.collapsed_bf16, wanted["collapsed_bf16"])

    def test_synthetic_positions_126_to_129(self):
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                args, wanted = support.baseline(position)
                ordinary = support.result(position)
                support.assert_output(self, ordinary, wanted)
                previous = args[3]
                committed = ordinary.state
                self.assertEqual(committed.next_position, position + 1)
                self.assertEqual(
                    committed.main_packed[:len(previous.main_packed)],
                    tuple(previous.main_packed))
                self.assertEqual(
                    len(committed.swa_bf16),
                    min(position + 1, support.WINDOW - 1) * HEAD_DIM)
                if position >= support.WINDOW - 1:
                    self.assertEqual(
                        committed.swa_bf16,
                        tuple(previous.swa_bf16)[HEAD_DIM:] +
                        tuple(ordinary.current_kv_bf16))

    def test_n513_selection_representative(self):
        args, wanted = support.baseline(512, early_index=True)
        ordinary = support.result(512, early_index=True)
        support.assert_output(self, ordinary, wanted)
        selection = ordinary.selection
        rows = 513
        self.assertEqual(len(selection.selected), TOPK)
        self.assertEqual(selection.selected, tuple(range(TOPK)))
        self.assertEqual(selection.pool.position, 512)
        self.assertEqual(selection.pool.visible_rows, rows)
        block_count = (rows + support.BLOCK_SIZE - 1) // support.BLOCK_SIZE
        self.assertEqual(len(selection.pool.blocks), block_count)
        self.assertEqual(selection.pool.blocks[-1], block_count - 1)
        committed = ordinary.state
        self.assertEqual(committed.next_position, rows)
        self.assertEqual(len(committed.index_packed),
                         rows * SHAPE[7] // 2)
        self.assertEqual(len(committed.index_scales),
                         rows * SHAPE[7] // 32)


class ContractTests(unittest.TestCase):
    def test_dataclass_fields_progress_and_frozen(self):
        self.assertEqual(_fields(impl.Ratio1AttentionSublayerParams),
                         support.PARAMS_FIELDS)
        self.assertEqual(_fields(impl.Ratio1AttentionSublayerOutput),
                         support.OUTPUT_FIELDS)
        self.assertEqual(_fields(impl.Ratio1AttentionSublayerTrace),
                         support.TRACE_FIELDS)
        self.assertTrue(dataclasses.is_dataclass(
            impl.Ratio1AttentionRuntimeState
            if hasattr(impl, "Ratio1AttentionRuntimeState")
            else support.STATE_TYPE))
        state = support.empty_state()
        self.assertEqual(_fields(state), support.STATE_FIELDS)
        self.assertEqual(state.next_position, 0)
        for name in support.STATE_FIELDS[1:]:
            self.assertIs(type(getattr(state, name)), tuple, name)
            self.assertEqual(getattr(state, name), (), name)
        for position in (1, 3, 127, 128):
            with self.subTest(position=position):
                state = support.fixture(position)[3]
                self.assertIs(type(state.next_position), int)
                self.assertEqual(state.next_position, position)
                self.assertEqual(len(state.main_packed),
                                 position * HEAD_DIM // 2)
                self.assertEqual(len(state.main_scales),
                                 position * HEAD_DIM // 16)
                self.assertEqual(len(state.index_packed),
                                 position * SHAPE[7] // 2)
                self.assertEqual(len(state.index_scales),
                                 position * SHAPE[7] // 32)
                self.assertEqual(len(state.swa_bf16),
                                 min(position, support.WINDOW - 1) * HEAD_DIM)
        support.assert_frozen(self, support.params())
        support.assert_frozen(self, state)

    def test_external_types_shapes_bool_finite_reject_before_eval(self):
        base = support.baseline(3)[0]
        residual_bf16, incoming, position, state, params_value = base
        two_d = memoryview(bytearray(2 * len(residual_bf16))).cast(
            "H", shape=(len(residual_bf16), 1))
        cases = []

        def add(label, variant, error=ValueError, **options):
            cases.append((label, variant, error, options))

        add("residual-object", (object(), incoming, position, state,
                                params_value), TypeError)
        add("residual-2d", (two_d, incoming, position, state, params_value),
            TypeError)
        add("residual-length", (tuple(residual_bf16)[:-1], incoming, position,
                                state, params_value))
        add("residual-bool", (tuple(residual_bf16)[:-1] + (True,), incoming,
                              position, state, params_value), TypeError)
        add("residual-nonfinite", (tuple(residual_bf16)[:-1] + (INF16,),
                                   incoming, position, state, params_value))
        add("incoming-object", (residual_bf16, object(), position, state,
                                params_value), TypeError)
        add("incoming-length", (residual_bf16, tuple(incoming)[:-1], position,
                                state, params_value))
        add("incoming-bool", (residual_bf16, tuple(incoming)[:-1] + (True,),
                              position, state, params_value), TypeError)
        add("incoming-nonfinite", (residual_bf16,
                                   tuple(incoming)[:-1] + (INF32,), position,
                                   state, params_value))
        add("position-bool", (residual_bf16, incoming, True, state,
                              params_value), TypeError)
        add("position-float", (residual_bf16, incoming, 3.0, state,
                               params_value), TypeError)
        add("position-negative", (residual_bf16, incoming, -1, state,
                                  params_value))
        add("position-context", (residual_bf16, incoming, CONTEXT, state,
                                 params_value))
        add("position-mismatch", (residual_bf16, incoming, 2, state,
                                  params_value))
        add("state-object", (residual_bf16, incoming, position, object(),
                             params_value), TypeError)
        add("state-next-bool", (residual_bf16, incoming, position,
                                dataclasses.replace(state, next_position=True),
                                params_value), TypeError)
        add("state-next-negative", (residual_bf16, incoming, position,
                                    dataclasses.replace(
                                        state, next_position=-1),
                                    params_value))
        add("state-next-over", (residual_bf16, incoming, position,
                                dataclasses.replace(
                                    state, next_position=CONTEXT + 1),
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
        add("params-object", (residual_bf16, incoming, position, state,
                              object()), TypeError)
        add("params-hc-object", _with_params(
            base, dataclasses.replace(params_value, hc=object())), TypeError)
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
            _first_replaced(params_value.hc.fn_bits, INF32)))
        add("hc-scale-length", support.replace_role(
            base, "hc.scale_bits", params_value.hc.scale_bits[:-1]))
        add("hc-base-length", support.replace_role(
            base, "hc.base_bits", params_value.hc.base_bits[:-1]))
        add("hc-base-nonfinite", support.replace_role(
            base, "hc.base_bits",
            _first_replaced(params_value.hc.base_bits, NAN32)))
        add("norm-length", support.replace_role(
            base, "norm_weight_bf16", params_value.norm_weight_bf16[:-1]))
        add("norm-bool", support.replace_role(
            base, "norm_weight_bf16",
            _first_replaced(params_value.norm_weight_bf16, True)), TypeError)
        add("norm-nonfinite", support.replace_role(
            base, "norm_weight_bf16",
            _first_replaced(params_value.norm_weight_bf16, INF16)))
        runtime_params = params_value.attention
        add("runtime-object", _with_params(
            base, dataclasses.replace(params_value, attention=object())),
            TypeError)
        add("kv-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(runtime_params, kv=object()))),
            TypeError)
        add("attention-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    runtime_params, attention=object()))), TypeError)
        add("indexer-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    runtime_params,
                    attention=dataclasses.replace(
                        runtime_params.attention, indexer=object())))), TypeError)
        add("matrix-object", _with_params(
            base, dataclasses.replace(
                params_value,
                attention=dataclasses.replace(
                    runtime_params,
                    attention=dataclasses.replace(
                        runtime_params.attention, wq_a=object())))), TypeError)
        for role, value, error in (
                ("attention.kv.wkv_weight_bf16", INF16, ValueError),
                ("attention.kv.norm_weight_bf16", INF16, ValueError),
                ("attention.kv.wk_weight_bf16", INF16, ValueError),
                ("attention.kv.k_norm_weight_bf16", INF16, ValueError),
                ("attention.attention.q_norm_weight_bf16", INF16, ValueError),
                ("attention.attention.kv_norm_weight_bf16", INF16, ValueError),
                ("attention.attention.sink_bits", NAN32, ValueError),
                ("attention.attention.indexer.weights_proj_bf16", INF16,
                 ValueError),
                ("attention.attention.wq_a.w_codes", 0x7F, ValueError),
                ("attention.attention.wq_a.scale_b", 0xFF, ValueError),
                ("attention.attention.wq_b.w_codes", 0x7F, ValueError),
                ("attention.attention.wkv.w_codes", 0x7F, ValueError),
                ("attention.attention.wo_b.w_codes", 0x7F, ValueError),
                ("attention.attention.wo_a.weight_bf16", INF16, ValueError)):
            role_values = support.get_role(base, role)
            add(role, support.replace_role(
                base, role, _first_replaced(role_values, value)), error)
        add("shape-length", base, ValueError, shape=SHAPE[:-1])
        add("shape-bool", base, TypeError, shape=(True,) + SHAPE[1:])
        add("shape-zero-heads", base, ValueError,
            shape=(SHAPE[0], SHAPE[1], 0) + SHAPE[3:])
        add("shape-head-dim", base, ValueError,
            shape=(SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:])
        add("shape-index-dim", base, ValueError, shape=SHAPE[:-1] + (32,))
        add("precision-bool", base, TypeError, max_precision=True)
        add("precision-zero", base, ValueError, max_precision=0)
        add("precision-high", base, ValueError, max_precision=12289)
        for label, variant, error, options in cases:
            with self.subTest(case=label, error=error.__name__):
                assert_rejected_before_eval(self, variant, error, **options)
        for observe in (None, 1, "yes"):
            with self.subTest(observe=observe):
                with self.assertRaises(TypeError):
                    support.run(*base, observe=observe)

    def test_all_full_parameter_fields_dirty_reject_before_eval(self):
        base = support.baseline(3)[0]
        dirty = (
            ("attention.kv.wkv_weight_bf16", INF16),
            ("attention.kv.norm_weight_bf16", INF16),
            ("attention.kv.wk_weight_bf16", INF16),
            ("attention.kv.k_norm_weight_bf16", INF16),
            ("attention.attention.q_norm_weight_bf16", INF16),
            ("attention.attention.kv_norm_weight_bf16", INF16),
            ("attention.attention.sink_bits", NAN32),
            ("attention.attention.indexer.weights_proj_bf16", INF16),
            ("attention.attention.indexer.wq_b.w_codes", 0x7F),
            ("attention.attention.indexer.wq_b.scale_b", 0xFF),
            ("attention.attention.wq_a.w_codes", 0x7F),
            ("attention.attention.wq_a.scale_b", 0xFF),
            ("attention.attention.wq_b.w_codes", 0x7F),
            ("attention.attention.wq_b.scale_b", 0xFF),
            ("attention.attention.wkv.w_codes", 0x7F),
            ("attention.attention.wkv.scale_b", 0xFF),
            ("attention.attention.wo_b.w_codes", 0x7F),
            ("attention.attention.wo_b.scale_b", 0xFF),
            ("attention.attention.wo_a.weight_bf16", INF16),
        )
        for role, value in dirty:
            with self.subTest(role=role):
                variant = support.replace_role(
                    base, role, _first_replaced(support.get_role(base, role),
                                                value))
                assert_rejected_before_eval(self, variant, ValueError)

    def test_metadata_union_precedes_payload_for_every_role(self):
        base = support.baseline(3)[0]
        for role in support.ROLE_PATHS:
            with self.subTest(role=role):
                values = support.get_role(base, role)
                variant = support.replace_role(
                    base, role, support.ExplodingPayload(len(values)))
                late = ("norm_weight_bf16" if role != "norm_weight_bf16"
                        else "hc.base_bits")
                late_values = tuple(support.get_role(variant, late))[:-1]
                variant = support.replace_role(variant, late, late_values)
                with patch.object(impl, "hc_mixes",
                                  side_effect=PrematureEvaluation("ran")):
                    with self.assertRaises((ValueError, TypeError)):
                        support.run(*variant)

    def test_late_hc_and_full_metadata_precede_payload(self):
        base = support.baseline(3)[0]
        variants = (
            (support.replace_role(
                base, "residual",
                support.ExplodingPayload(len(base[0]))), "hc.fn_bits"),
            (support.replace_role(
                base, "norm_weight_bf16",
                support.ExplodingPayload(len(base[4].norm_weight_bf16))),
             "hc.base_bits"),
            (support.replace_role(
                base, "residual",
                support.ExplodingPayload(len(base[0]))),
             "attention.attention.sink_bits"),
            (support.replace_role(
                base, "incoming",
                support.ExplodingPayload(len(base[1]))),
             "attention.attention.wq_a.scale_b"),
        )
        for variant, late in variants:
            with self.subTest(late=late):
                values = tuple(support.get_role(variant, late))[:-1]
                variant = support.replace_role(variant, late, values)
                with patch.object(impl, "hc_mixes",
                                  side_effect=PrematureEvaluation("ran")):
                    with self.assertRaises((ValueError, TypeError)):
                        support.run(*variant)

    def test_each_payload_is_snapshotted_once(self):
        args, wanted = support.baseline(3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                sources = {role: support.OnePassPayload(
                    support.get_role(args, role))
                    for role in support.ROLE_PATHS}
                variant = args
                for role, source in sources.items():
                    variant = support.replace_role(variant, role, source)
                actual = support.run(*variant, observe=observe)
                (support.assert_trace if observe else support.assert_output)(
                    self, actual, wanted)
                for role, source in sources.items():
                    self.assertEqual(source.reads, len(source), role)

    def test_snapshots_survive_runtime_seam_mutation(self):
        args, wanted = support.baseline(3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                variant = support.as_lists(args)
                sources = [support.get_role(variant, role)
                           for role in support.ROLE_PATHS]
                real = impl.runtime._evaluate
                fired = [False]

                def mutate_then_run(*values, **options):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return real(*values, **options)

                with patch.object(impl.runtime, "_evaluate",
                                  side_effect=mutate_then_run):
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
                            impl.runtime, "_evaluate",
                            side_effect=ValueError("P0064 injected runtime")):
                        with self.assertRaises(ValueError):
                            support.run(*variant)
                self.assertEqual(support.payload_values(variant), before)

    def test_output_and_trace_fields_share_runtime_state(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        traced = support.run(*args, observe=True)
        self.assertIsInstance(ordinary, impl.Ratio1AttentionSublayerOutput)
        self.assertIsInstance(traced, impl.Ratio1AttentionSublayerTrace)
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
        self.assertIsInstance(ordinary.selection, CandidateIndexerOutput)
        for name in ("collapsed_bf16", "normalized_bf16",
                     "attention_hidden_bf16"):
            self.assertIs(type(getattr(traced, name)), tuple, name)
            self.assertEqual(len(getattr(traced, name)), D, name)
        self.assertFalse(hasattr(ordinary, "hidden_bf16"))
        self.assertFalse(hasattr(traced, "qr_bf16"))
        self.assertEqual(ordinary.selection.pool.position, 3)
        self.assertEqual(ordinary.selection.pool.visible_rows, 4)
        self.assertEqual(len(ordinary.state.main_packed), 4 * HEAD_DIM // 2)
        self.assertEqual(len(ordinary.state.main_scales), 4 * HEAD_DIM // 16)
        self.assertEqual(len(ordinary.state.index_packed),
                         4 * SHAPE[7] // 2)
        self.assertEqual(len(ordinary.state.index_scales),
                         4 * SHAPE[7] // 32)
        self.assertEqual(len(ordinary.state.swa_bf16),
                         min(4, support.WINDOW - 1) * HEAD_DIM)

    def test_public_entries_route_to_fixed_model_shape(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(
            inspect.signature(impl._evaluate).parameters["shape"].default,
            MODEL_SHAPE)
        sentinel = object()
        arguments = tuple(object() for _ in range(5))
        for entry, observe in (
                (impl.ratio1_attention_sublayer_step, False),
                (impl.trace_ratio1_attention_sublayer_step, True)):
            with patch.object(impl, "_evaluate",
                              return_value=sentinel) as core:
                self.assertIs(entry(*arguments), sentinel)
                core.assert_called_once()
                self.assertEqual(core.call_args.args, arguments)
                options = core.call_args.kwargs
                self.assertEqual(options.get("shape"), MODEL_SHAPE)
                self.assertIs(options.get("observe"), observe)
                self.assertNotIn("trace", options)

    def test_runtime_trace_not_used_and_source_has_no_trace_copy(self):
        args = support.baseline(3)[0]
        seen = []
        real = impl.runtime._evaluate

        def record(*values, **options):
            seen.append(options.get("observe"))
            return real(*values, **options)

        with patch.object(impl.runtime, "_evaluate", side_effect=record), \
                patch.object(
                    impl.runtime, "trace_ratio1_attention_step",
                    side_effect=AssertionError("runtime trace entered")):
            support.run(*args)
            support.run(*args, observe=True)
        self.assertTrue(seen)
        self.assertTrue(all(value is not True for value in seen))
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
        self.assertFalse(any(name.startswith("trace_") for name in calls))
        self.assertIn("trace_ratio1_attention_sublayer_step", definitions)

    def test_cli_positive_control_and_fail_closed_diagnostics(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        class Empty(unittest.TestCase):
            pass

        suites = {"all": (Selected,), "empty": (Empty,)}
        control = support.make_main(MARKER, suites, "P0064 control")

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
                (["--suite", "all", "--case", "__p0064_no_match__"],
                 ["__p0064_no_match__"]),
                (["--suite", "all", "--case",
                  "test_selected_positive_control",
                  "--case", "__p0064_no_match__"],
                 ["__p0064_no_match__"]),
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
    def test_hc_post_value_error_publishes_nothing_and_retry(self):
        args = support.as_lists(support.baseline(3)[0])
        wanted = support.baseline(3)[1]
        before = support.payload_values(args)
        real = impl.hc_post
        fired = [False]

        def fail_once(*values, **options):
            if not fired[0]:
                fired[0] = True
                raise ValueError("P0064 late hc_post failure")
            return real(*values, **options)

        for observe in (False, True):
            with self.subTest(observe=observe):
                fired[0] = False
                with patch.object(impl, "hc_post", side_effect=fail_once), \
                        patch.object(
                            impl, "Ratio1AttentionSublayerOutput",
                            side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "Ratio1AttentionSublayerTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaisesRegex(
                            ValueError, "late hc_post failure"):
                        support.run(*args, observe=observe)
                self.assertTrue(fired[0])
                self.assertEqual(support.payload_values(args), before)
        retried = support.run(*args)
        support.assert_output(self, retried, wanted)
        self.assertEqual(support.payload_values(args), before)

    def test_hc_post_and_runtime_arithmetic_errors_propagate(self):
        args = support.baseline(3)[0]
        before = support.payload_values(args)
        for label, target, error in (
                ("hc-post", "hc_post", ArithmeticError),
                ("runtime", "runtime", ArithmeticError),
                ("runtime-value", "runtime", ValueError)):
            with self.subTest(case=label):
                if target == "hc_post":
                    context = patch.object(
                        impl, "hc_post",
                        side_effect=error("P0064 exhausted"))
                else:
                    context = patch.object(
                        impl.runtime, "_evaluate",
                        side_effect=error("P0064 exhausted"))
                with context, patch.object(
                        impl, "Ratio1AttentionSublayerOutput",
                        side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "Ratio1AttentionSublayerTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(error):
                        support.run(*args)
                self.assertEqual(support.payload_values(args), before)

    def test_collapsed_normalized_and_hidden_nonfinite_rejected(self):
        args = support.baseline(3)[0]
        before = support.payload_values(args)
        for name, bad in (("collapsed", INF16), ("collapsed", NAN16),
                          ("normalized", INF16), ("normalized", NAN16),
                          ("hidden", INF16), ("hidden", NAN16)):
            with self.subTest(seam=name, bits=bad):
                if name == "collapsed":
                    real = impl.hc_pre

                    def injected(residual_bf16, pre_bits, bad=bad, real=real):
                        return _first_replaced(real(residual_bf16, pre_bits),
                                               bad)

                    context = patch.object(impl, "hc_pre",
                                           side_effect=injected)
                    downstream = contextlib.nullcontext()
                elif name == "normalized":
                    real = impl.rms_norm

                    def injected(x_bf16, weight_bf16, bad=bad, real=real):
                        return _first_replaced(real(x_bf16, weight_bf16), bad)

                    context = patch.object(impl, "rms_norm",
                                           side_effect=injected)
                    downstream = contextlib.nullcontext()
                else:
                    real = impl.runtime._evaluate

                    def injected(*values, bad=bad, real=real, **options):
                        step = real(*values, **options)
                        attention = dataclasses.replace(
                            step.attention,
                            hidden_bf16=_first_replaced(
                                step.attention.hidden_bf16, bad))
                        return dataclasses.replace(step, attention=attention)

                    context = patch.object(impl.runtime, "_evaluate",
                                           side_effect=injected)
                    downstream = contextlib.nullcontext()
                with context, downstream, patch.object(
                        impl, "Ratio1AttentionSublayerOutput",
                        side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "Ratio1AttentionSublayerTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError):
                        support.run(*args)
                self.assertEqual(support.payload_values(args), before)

    def test_final_residual_inf_is_kept(self):
        args, wanted = support.baseline(3)
        real = impl.hc_post

        def inf_post(*values):
            return _first_replaced(real(*values), INF16)

        with patch.object(impl, "hc_post", side_effect=inf_post):
            actual = support.run(*args)
        self.assertEqual(actual.residual_bf16[0], INF16)
        self.assertNotEqual(actual.residual_bf16, wanted["residual_bf16"])
        support.assert_state(self, actual.state, wanted["state"])
        self.assertEqual(actual.next_pre_bits, wanted["next_pre_bits"])
        self.assertEqual(actual.current_kv_bf16, wanted["current_kv_bf16"])
        from ratio1_attention_fixture import _assert_selection
        _assert_selection(self, actual.selection, wanted["selection"])


class SensitivityTests(unittest.TestCase):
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
        self.assertTrue(any(args[4].norm_weight_bf16))
        self.assertGreater(len(set(args[4].norm_weight_bf16)), 1)
        self.assertNotEqual(wanted["collapsed_bf16"],
                            wanted["normalized_bf16"])

    def test_reinjected_next_pre_changes_formal_results(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        support.assert_output(self, ordinary, wanted)
        fault_wanted = support.expected_step(
            *args, fault="reinject-next-pre")
        next_pre = support.mixes(args[0], args[4])[0]
        real = impl.hc_pre

        def wrong_pre(residual_bf16, pre_bits):
            return real(residual_bf16, next_pre)

        with patch.object(impl, "hc_pre", side_effect=wrong_pre):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        difference = support.formal_diff(wanted, fault_wanted)
        self.assertIn("current_kv_bf16", difference)
        self.assertNotEqual(actual.current_kv_bf16, ordinary.current_kv_bf16)
        self.assertNotEqual(actual.state.swa_bf16, ordinary.state.swa_bf16)

    def test_omitted_residual_changes_formal_residual(self):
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

    def test_bypassed_and_wrong_norm_change_formal_results(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        support.assert_output(self, ordinary, wanted)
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
                self.assertIn("current_kv_bf16", difference)
                self.assertNotEqual(actual.current_kv_bf16,
                                    ordinary.current_kv_bf16)
                self.assertNotEqual(actual.state.swa_bf16,
                                    ordinary.state.swa_bf16)

    def test_runtime_input_different_source_changes_state_current_selection(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        support.assert_output(self, ordinary, wanted)
        collapsed = wanted["collapsed_bf16"]
        fault_wanted = support.expected_step(
            *args, fault="runtime-sees-collapsed")
        real = impl.runtime._evaluate

        def sees_collapsed(*values, **options):
            values = list(values)
            values[0] = collapsed
            return real(*values, **options)

        with patch.object(impl.runtime, "_evaluate",
                          side_effect=sees_collapsed):
            actual = support.run(*args)
        support.assert_output(self, actual, fault_wanted)
        difference = support.formal_diff(wanted, fault_wanted)
        self.assertIn("current_kv_bf16", difference)
        self.assertNotEqual(actual.current_kv_bf16, ordinary.current_kv_bf16)
        self.assertNotEqual(actual.state.swa_bf16, ordinary.state.swa_bf16)

    def test_kv_input_differs_from_attention_input_changes_committed_rows(self):
        args, wanted = support.baseline(3)
        ordinary = support.result(3)
        support.assert_output(self, ordinary, wanted)
        fault_wanted = support.expected_step(*args, fault="kv-sees-collapsed")
        real = impl.runtime._run_kv
        seen = []

        def sees_collapsed(prepared, **options):
            seen.append(prepared.inputs)
            changed = dataclasses.replace(
                prepared, inputs=wanted["collapsed_bf16"],
            )
            return real(changed, **options)

        with patch.object(impl.runtime, "_run_kv", side_effect=sees_collapsed):
            actual = support.run(*args)
        self.assertEqual(seen, [wanted["normalized_bf16"]])
        support.assert_output(self, actual, fault_wanted)
        self.assertIn("state", support.formal_diff(wanted, fault_wanted))
        fields = ("main_packed", "main_scales", "index_packed", "index_scales")
        self.assertTrue(any(getattr(actual.state, name) !=
                            getattr(ordinary.state, name) for name in fields))


SUITES = {
    "all": (CombinationTests, ContractTests, RuntimeTests, SensitivityTests),
    "combination": (CombinationTests,),
    "contract": (ContractTests, RuntimeTests),
    "sensitivity": (SensitivityTests,),
}


if __name__ == "__main__":
    sys.exit(support.make_main(
        MARKER, SUITES,
        "P0064 ratio-1 attention sublayer acceptance")())
