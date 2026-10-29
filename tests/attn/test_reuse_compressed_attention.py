#!/usr/bin/env python3
"""P0054 Reuse compressed-attention Python-reference acceptance.

Truth comes only from ``tests/attn/reuse_compressed_attention_expected.py``,
which composes the accepted upper-level expectation cores and owns only the
external-selection and Reuse seams.  Small private six-dimensional shapes carry
the real arithmetic; the public full-model entry is exercised by a routing probe
and by static/patch call-count checks, never by dense model-weight numerics.

Entry points:
    python3 tests/attn/test_reuse_compressed_attention.py
    python3 tests/attn/test_reuse_compressed_attention.py --suite combination
    python3 tests/attn/test_reuse_compressed_attention.py --suite contract
    python3 tests/attn/test_reuse_compressed_attention.py --suite environment
    python3 tests/attn/test_reuse_compressed_attention.py --case <name substring>
    python3 tests/attn/test_reuse_compressed_attention.py --json
"""

import argparse
import ast
import contextlib
import ctypes
import dataclasses
import decimal
import inspect
import io
import json
import platform
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_runtime_expected as runtime_expected  # noqa: E402
import reuse_compressed_attention_expected as expected  # noqa: E402
import reuse_compressed_attention_fixture as fixture  # noqa: E402
import test_compressed_attention as old_tools  # noqa: E402
from ref import _reuse_compressed_attention_core as core_impl  # noqa: E402
from ref import compressed_attention as full_impl  # noqa: E402
from ref import compressed_attention_publish as publish_impl  # noqa: E402
from ref import compressed_attention_runtime as runtime_impl  # noqa: E402
from ref import full_indexer as indexer_impl  # noqa: E402
from ref import reuse_compressed_attention as impl  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.compressed_attention_selection import (  # noqa: E402
    CompressedAttentionSelection,
)
from ref.compressed_kv import CompressedKvParams  # noqa: E402
from ref.compressor import CompressorParams  # noqa: E402
from ref.fp8_linear import FP8Matrix  # noqa: E402

MARKER = "P0054_REUSE_COMPRESSED_ATTENTION_CASES"
MODEL_SHAPE = expected.MODEL_SHAPE
SHAPE = fixture.SHAPE
SHAPE_FULL = fixture.SHAPE_FULL
WINDOW, TOPK, RATIO, CONTEXT = (
    expected.WINDOW, expected.TOPK, expected.RATIO, expected.CONTEXT)
INF16, INF32, NAN16 = fixture.INF16, fixture.INF32, fixture.NAN16
HEAD_DIM = SHAPE[3]


def _fp8(matrix):
    return FP8Matrix(matrix.n, matrix.k, matrix.w_codes, matrix.scale_b)


def _grouped(matrix):
    return Bf16GroupedMatrix(matrix.g, matrix.n, matrix.k,
                             matrix.weight_bf16)


def as_params(payload):
    return impl.ReuseCompressedAttentionParams(
        wq_a=_fp8(payload.wq_a),
        q_norm_weight_bf16=payload.q_norm_weight_bf16,
        wq_b=_fp8(payload.wq_b),
        wkv=_fp8(payload.wkv),
        kv_norm_weight_bf16=payload.kv_norm_weight_bf16,
        wo_a=_grouped(payload.wo_a),
        wo_b=_fp8(payload.wo_b),
        sink_bits=payload.sink_bits,
    )


def as_history(payload):
    return impl.ReuseCompressedAttentionHistory(
        payload.swa_bf16, payload.main_packed, payload.main_scales,
    )


def as_selection(payload):
    return CompressedAttentionSelection(
        payload.position, payload.visible_rows, payload.selected,
    )


def as_runtime_state(payload):
    return runtime_impl.CompressedAttentionRuntimeState(
        *(getattr(payload, name) for name in runtime_expected.STATE_FIELDS))


def as_runtime_params(payload):
    attention = payload.attention
    return runtime_impl.CompressedAttentionRuntimeParams(
        compressor=CompressorParams(
            payload.compressor.wkv_weight_bf16,
            payload.compressor.wgate_weight_bf16,
            payload.compressor.norm_weight_bf16,
        ),
        compressed_kv=CompressedKvParams(
            payload.compressed_kv.wk_weight_bf16,
            payload.compressed_kv.k_norm_weight_bf16,
        ),
        attention=full_impl.CompressedAttentionParams(
            wq_a=_fp8(attention.wq_a),
            q_norm_weight_bf16=attention.q_norm_weight_bf16,
            wq_b=_fp8(attention.wq_b),
            wkv=_fp8(attention.wkv),
            kv_norm_weight_bf16=attention.kv_norm_weight_bf16,
            indexer=full_impl.FullIndexerParams(
                _fp8(attention.indexer.wq_b),
                attention.indexer.weights_proj_bf16,
            ),
            wo_a=_grouped(attention.wo_a),
            wo_b=_fp8(attention.wo_b),
            sink_bits=attention.sink_bits,
        ),
    )


def run(input_bf16, position, history, selection, params, *, shape=SHAPE,
        observe=False, max_precision=12288):
    return impl._evaluate(
        input_bf16, position, history, selection, params, shape=shape,
        observe=observe, max_precision=max_precision,
    )


def assert_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.ReuseCompressedAttentionOutput)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.OUTPUT_FIELDS,
    )
    test.assertTrue(getattr(type(actual), "__dataclass_params__").frozen)
    test.assertIs(type(actual.hidden_bf16), tuple)
    test.assertIs(type(actual.current_kv_bf16), tuple)
    test.assertEqual(actual.hidden_bf16, wanted["output"]["hidden_bf16"])
    test.assertEqual(actual.current_kv_bf16, wanted["output"]["current_kv_bf16"])


def assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.ReuseCompressedAttentionTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(actual), "__dataclass_params__").frozen)
    assert_output(test, actual.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)


def assert_sparse_seam(test, actual, wanted, baseline, *, hidden=False):
    """Compare the sparse result while retaining the pre-sparse trace records."""
    assert_output(test, actual.output, wanted)
    test.assertEqual(actual.rotated_q_bf16, baseline["rotated_q_bf16"])
    test.assertEqual(actual.candidates_bf16, baseline["candidates_bf16"])
    test.assertEqual(actual.indices, baseline["indices"])
    test.assertEqual(actual.attention_bf16, wanted["attention_bf16"])
    test.assertEqual(actual.inverse_bf16, wanted["inverse_bf16"])
    if hidden:
        test.assertNotEqual(actual.output.hidden_bf16,
                            baseline["output"]["hidden_bf16"])


_PAYLOADS = {}
_EXPECTED = {}
_ACTUAL = {}


def payload_set(position, *, shape=SHAPE, variant=0, mutation=False,
                selection_variant=0):
    key = (position, shape, variant, mutation, selection_variant)
    if key not in _PAYLOADS:
        _PAYLOADS[key] = (
            fixture.input_token(position, shape, variant),
            position,
            fixture.history(position, shape, variant=variant),
            fixture.selection(position, shape, variant=selection_variant),
            fixture.reuse_params(shape, mutation=mutation),
        )
    return _PAYLOADS[key]


def expected_case(position, *, shape=SHAPE, variant=0, mutation=False,
                  selection_variant=0, fault=None):
    key = (position, shape, variant, mutation, selection_variant, fault)
    if key not in _EXPECTED:
        inputs, _, history, selection, params = payload_set(
            position, shape=shape, variant=variant, mutation=mutation,
            selection_variant=selection_variant)
        _EXPECTED[key] = expected.expected_reuse_compressed_attention(
            inputs, position, history, selection, params, shape=shape,
            fault=fault,
        )
    return _EXPECTED[key]


def actual_case(position, *, shape=SHAPE, variant=0, mutation=False,
                selection_variant=0, observe):
    key = (position, shape, variant, mutation, selection_variant, observe)
    if key not in _ACTUAL:
        inputs, _, history, selection, params = payload_set(
            position, shape=shape, variant=variant, mutation=mutation,
            selection_variant=selection_variant)
        _ACTUAL[key] = run(
            inputs, position, as_history(history), as_selection(selection),
            as_params(params), shape=shape, observe=observe)
    return _ACTUAL[key]


class CombinationTests(unittest.TestCase):
    def test_empty_compressed_history_still_runs_local_attention(self):
        position = 0
        wanted = expected_case(position)
        traced = actual_case(position, observe=True)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.indices, (0,))
        self.assertEqual(traced.candidates_bf16,
                         traced.output.current_kv_bf16)
        self.assertEqual(len(traced.output.hidden_bf16), SHAPE[0])
        self.assertEqual(len(traced.output.current_kv_bf16), HEAD_DIM)

    def test_odd_completed_group_visible_and_even_pending_excluded(self):
        for position in (0, 1, 2, 3):
            with self.subTest(position=position):
                wanted = expected_case(position)
                traced = actual_case(position, observe=True)
                assert_trace(self, traced, wanted)
                rows = (position + 1) // RATIO
                local_rows = min(position, WINDOW - 1)
                self.assertEqual(traced.indices,
                                 expected.swa_expected.expected_indices(position) +
                                 tuple(local_rows + 1 + offset
                                       for offset in range(
                                           len(wanted["selected"]))))
                self.assertEqual(len(wanted["selected"]), min(TOPK, rows))
                self.assertEqual(wanted["selected"],
                                 tuple(sorted(wanted["selected"])))
        self.assertEqual(len(expected_case(1)["selected"]), 1)
        self.assertEqual(len(expected_case(2)["selected"]), 1)
        self.assertEqual(len(expected_case(3)["selected"]), 2)
        history = fixture.history(2)
        pending = fixture.compressed_rows(2)
        with self.assertRaises(ValueError):
            run(*payload_set(2)[:2], as_history(SimpleNamespace(
                swa_bf16=history.swa_bf16, main_packed=pending[0],
                main_scales=pending[1])),
                as_selection(fixture.selection(2)),
                as_params(fixture.reuse_params()), observe=False)

    def test_window_boundaries_keep_local_slots_and_no_compressed_pad(self):
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                wanted = expected_case(position)
                traced = actual_case(position, observe=True)
                assert_trace(self, traced, wanted)
                rows = min(position, WINDOW - 1)
                history = payload_set(position)[2]
                self.assertEqual(
                    traced.candidates_bf16[:rows * HEAD_DIM],
                    tuple(history.swa_bf16))
                self.assertEqual(
                    traced.candidates_bf16[rows * HEAD_DIM:
                                           (rows + 1) * HEAD_DIM],
                    traced.output.current_kv_bf16)
                self.assertEqual(len(traced.indices),
                                 len(expected.swa_expected.expected_indices(position))
                                 + len(wanted["selected"]))
                self.assertNotEqual(len(traced.indices), WINDOW + TOPK)

    def test_second_reuse_step_consumes_its_own_current_kv(self):
        first_wanted = expected_case(0)
        first = actual_case(0, observe=True)
        assert_trace(self, first, first_wanted)
        local = SimpleNamespace(
            swa_bf16=tuple(first.output.current_kv_bf16),
            main_packed=fixture.compressed_rows(1)[0],
            main_scales=fixture.compressed_rows(1)[1],
        )
        inputs = fixture.input_token(1)
        params = fixture.reuse_params()
        selection = fixture.selection(1)
        wanted = expected.expected_reuse_compressed_attention(
            inputs, 1, local, selection, params, shape=SHAPE)
        actual = run(inputs, 1, as_history(local), as_selection(selection),
                     as_params(params), observe=True)
        assert_trace(self, actual, wanted)
        self.assertEqual(local.swa_bf16, first.output.current_kv_bf16)
        self.assertEqual(len(local.swa_bf16), HEAD_DIM)
        source_like = SimpleNamespace(
            swa_bf16=fixture.local_rows(1, HEAD_DIM, variant=9),
            main_packed=local.main_packed, main_scales=local.main_scales,
        )
        wrong = expected.expected_reuse_compressed_attention(
            inputs, 1, source_like, selection, params, shape=SHAPE)
        self.assertNotEqual(wrong["output"]["hidden_bf16"],
                            wanted["output"]["hidden_bf16"])

    def test_large_history_above_topk_consumes_only_selected(self):
        position = 1025
        wanted = expected_case(position, mutation=True)
        traced = actual_case(position, mutation=True, observe=True)
        assert_trace(self, traced, wanted)
        rows = (position + 1) // RATIO
        local_rows = min(position, WINDOW - 1)
        self.assertEqual(rows, 513)
        self.assertEqual(len(wanted["selected"]), TOPK)
        self.assertEqual(wanted["selected"], tuple(range(TOPK)))
        self.assertEqual(len(traced.indices), WINDOW + TOPK)
        self.assertEqual(len(traced.candidates_bf16),
                         (local_rows + 1 + TOPK) * HEAD_DIM)
        history = payload_set(position)[2]
        excluded = rows - 1
        excluded_row = expected.decode_main_row(history, excluded, HEAD_DIM)
        compressed = traced.candidates_bf16[(local_rows + 1) * HEAD_DIM:]
        self.assertNotIn(excluded_row, [
            compressed[offset * HEAD_DIM:(offset + 1) * HEAD_DIM]
            for offset in range(TOPK)
        ])

    def test_ordinary_and_trace_share_the_same_result(self):
        wanted = expected_case(3)
        ordinary = actual_case(3, observe=False)
        traced = actual_case(3, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(ordinary.hidden_bf16, traced.output.hidden_bf16)
        self.assertEqual(ordinary.current_kv_bf16,
                         traced.output.current_kv_bf16)

    def test_full_publish_selection_feeds_reuse(self):
        position = 3
        state = fixture.runtime_state(position)
        params = fixture.runtime_params()
        inputs = fixture.input_token(position, SHAPE_FULL)
        runtime_state = runtime_expected.make_state(
            *(getattr(state, name) for name in runtime_expected.STATE_FIELDS))
        runtime_wanted = runtime_expected.expected_step(
            inputs, position, runtime_state, params, shape=SHAPE_FULL,
            observe=True)
        calls = []
        real_project = publish_impl._project
        real_consume = publish_impl._consume
        real_select = full_impl._select_slots

        def project(*values, **options):
            calls.append("project")
            return real_project(*values, **options)

        def consume(*values, **options):
            calls.append("consume")
            return real_consume(*values, **options)

        def select(*values, **options):
            calls.append("select")
            return real_select(*values, **options)

        with patch.object(publish_impl, "_project", side_effect=project), \
                patch.object(publish_impl, "_consume", side_effect=consume), \
                patch.object(full_impl, "_select_slots", side_effect=select), \
                patch.object(full_impl, "compressed_attention",
                             side_effect=AssertionError("old Full")), \
                patch.object(full_impl, "trace_compressed_attention",
                             side_effect=AssertionError("old trace")), \
                patch.object(runtime_impl, "_evaluate",
                             side_effect=AssertionError("runtime")), \
                patch.object(runtime_impl, "compressed_attention_step",
                             side_effect=AssertionError("runtime")), \
                patch.object(
                    runtime_impl, "trace_compressed_attention_step",
                    side_effect=AssertionError("runtime trace")), \
                patch.object(
                    publish_impl, "trace_compressed_attention_step_publish",
                    side_effect=AssertionError("publish trace")):
            published = publish_impl._evaluate(
                inputs, position, as_runtime_state(state),
                as_runtime_params(params), shape=SHAPE_FULL, observe=True)
        self.assertEqual(calls.count("project"), 1)
        self.assertEqual(calls.count("consume"), 1)
        self.assertEqual(calls.count("select"), 1)
        wanted_selection = SimpleNamespace(
            position=position,
            visible_rows=(position + 1) // RATIO,
            selected=tuple(runtime_wanted["selected"]),
        )
        self.assertEqual(published.output.selection.position,
                         wanted_selection.position)
        self.assertEqual(published.output.selection.visible_rows,
                         wanted_selection.visible_rows)
        self.assertEqual(tuple(published.output.selection.selected),
                         wanted_selection.selected)
        self.assertEqual(published.output.output.state.next_position,
                         runtime_wanted["state"].next_position)
        self.assertEqual(published.output.output.state.main_packed,
                         runtime_wanted["state"].main_packed)
        self.assertEqual(published.output.output.hidden_bf16,
                         runtime_wanted["hidden_bf16"])
        self.assertEqual(published.output.output.current_kv_bf16,
                         runtime_wanted["current_kv_bf16"])
        self.assertEqual(published.latent_bf16, runtime_wanted["latent_bf16"])

        local = fixture.local_rows(position, HEAD_DIM, variant=5)
        published_state = published.output.output.state
        history = SimpleNamespace(
            swa_bf16=local,
            main_packed=runtime_wanted["state"].main_packed,
            main_scales=runtime_wanted["state"].main_scales,
        )
        reuse_params = fixture.reuse_params(mutation=True)
        wanted = expected.expected_reuse_compressed_attention(
            inputs, position, history, wanted_selection, reuse_params,
            shape=SHAPE)
        actual = run(
            inputs, position,
            as_history(SimpleNamespace(
                swa_bf16=local, main_packed=published_state.main_packed,
                main_scales=published_state.main_scales)),
            published.output.selection, as_params(reuse_params), observe=True)
        assert_trace(self, actual, wanted)

    def test_full_publish_continuous_formal_state_and_selection(self):
        params = fixture.runtime_params()
        ref_params = as_runtime_params(params)
        expected_state = runtime_expected.empty_state(SHAPE_FULL)
        state = as_runtime_state(expected_state)
        local = ()
        for position in range(4):
            with self.subTest(position=position):
                inputs = fixture.input_token(position, SHAPE_FULL)
                wanted = runtime_expected.expected_step(
                    inputs, position, expected_state, params, shape=SHAPE_FULL,
                    observe=True)
                ordinary = publish_impl._evaluate(
                    inputs, position, state, ref_params, shape=SHAPE_FULL)
                traced = publish_impl._evaluate(
                    inputs, position, state, ref_params, shape=SHAPE_FULL,
                    observe=True)
                self.assertEqual(traced.output, ordinary)
                self.assertEqual(traced.latent_bf16, wanted["latent_bf16"])
                for field in runtime_expected.STATE_FIELDS:
                    self.assertEqual(getattr(ordinary.output.state, field),
                                     getattr(wanted["state"], field), field)
                self.assertEqual(ordinary.output.hidden_bf16,
                                 wanted["hidden_bf16"])
                self.assertEqual(ordinary.output.current_kv_bf16,
                                 wanted["current_kv_bf16"])
                self.assertEqual(ordinary.selection.position, position)
                self.assertEqual(ordinary.selection.visible_rows,
                                 (position + 1) // RATIO)
                self.assertEqual(ordinary.selection.selected,
                                 tuple(wanted["selected"]))
                state = ordinary.output.state
                expected_state = wanted["state"]
                if position < 2:
                    reuse_inputs = fixture.input_token(position, variant=2)
                    reuse_params = fixture.reuse_params(mutation=True)
                    shared = SimpleNamespace(
                        swa_bf16=local, main_packed=state.main_packed,
                        main_scales=state.main_scales)
                    expected_history = SimpleNamespace(
                        swa_bf16=local,
                        main_packed=expected_state.main_packed,
                        main_scales=expected_state.main_scales)
                    selected = SimpleNamespace(
                        position=position, visible_rows=(position + 1) // RATIO,
                        selected=tuple(wanted["selected"]))
                    reuse_wanted = expected.expected_reuse_compressed_attention(
                        reuse_inputs, position, expected_history, selected,
                        reuse_params, shape=SHAPE)
                    consumed = run(
                        reuse_inputs, position, as_history(shared),
                        ordinary.selection, as_params(reuse_params), observe=True)
                    assert_trace(self, consumed, reuse_wanted)
                    local = (local + consumed.output.current_kv_bf16)[
                        -(WINDOW - 1) * HEAD_DIM:]


def _with_field(value, name, replacement):
    if dataclasses.is_dataclass(value):
        return dataclasses.replace(value, **{name: replacement})
    result = SimpleNamespace(**vars(value))
    setattr(result, name, replacement)
    return result


def _replace_path(value, parts, replacement):
    if not parts:
        return replacement
    head, *tail = parts
    return _with_field(value, head,
                       _replace_path(getattr(value, head), tail, replacement))


def _get_path(value, parts):
    for part in parts:
        value = getattr(value, part)
    return value


def _role_get(args, role):
    inputs, _, history, selection, params = args
    if role == "input":
        return inputs
    if role.startswith("history."):
        return getattr(history, role.split(".", 1)[1])
    if role.startswith("selection."):
        return getattr(selection, role.split(".", 1)[1])
    return _get_path(params, role.split(".")[1:])


def _role_set(args, role, replacement):
    inputs, position, history, selection, params = args
    if role == "input":
        return replacement, position, history, selection, params
    if role.startswith("history."):
        return (inputs, position,
                _with_field(history, role.split(".", 1)[1], replacement),
                selection, params)
    if role.startswith("selection."):
        return (inputs, position, history,
                _with_field(selection, role.split(".", 1)[1], replacement),
                params)
    return (inputs, position, history, selection,
            _replace_path(params, role.split(".")[1:], replacement))


ROLE_PATHS = (
    "input", "history.swa_bf16", "history.main_packed",
    "history.main_scales", "selection.selected",
    "params.q_norm_weight_bf16", "params.kv_norm_weight_bf16",
    "params.sink_bits",
    "params.wq_a.w_codes", "params.wq_a.scale_b",
    "params.wq_b.w_codes", "params.wq_b.scale_b",
    "params.wkv.w_codes", "params.wkv.scale_b",
    "params.wo_b.w_codes", "params.wo_b.scale_b",
    "params.wo_a.weight_bf16",
)


class PrematureEvaluation(AssertionError):
    pass


class PayloadReadBeforeMetadata(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PayloadReadBeforeMetadata("payload read before metadata")

    def __iter__(self):
        raise PayloadReadBeforeMetadata("payload read before metadata")


class OnePassPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        self.reads += 1
        return value if self.reads <= len(self.values) else True


def numeric_guards():
    targets = (
        (impl._shared_core, "fp8_linear"),
        (impl._shared_core, "rms_norm"),
        (impl._shared_core, "act_quant"),
        (impl._shared_core, "dequantize_swa"),
        (impl._shared_core, "dequantize_main_kv"),
        (impl._shared_core.rope, "_evaluate"),
        (impl._shared_core.sparse, "_evaluate"),
        (impl._shared_core.output_projection, "_evaluate"),
        (impl, "_project"),
        (impl, "_consume"),
    )
    seen = set()
    patchers = []
    for owner, name in targets:
        key = (id(owner), name)
        if key in seen or not hasattr(owner, name):
            continue
        seen.add(key)
        patchers.append(patch.object(
            owner, name, side_effect=PrematureEvaluation(name)))
    return patchers


def call_disabled(test, args, error, **options):
    guards = numeric_guards()
    try:
        for guard in guards:
            guard.start()
        for observe in (False, True):
            with test.subTest(observe=observe):
                with test.assertRaises(error):
                    run(args[0], args[1], as_history(args[2]),
                        as_selection(args[3]), as_params(args[4]),
                        observe=observe, **options)
    finally:
        for guard in reversed(guards):
            guard.stop()


def call_ref_disabled(test, values, error, **options):
    """Call the private core directly with already-built reference descriptors."""
    guards = numeric_guards()
    try:
        for guard in guards:
            guard.start()
        for observe in (False, True):
            with test.subTest(observe=observe):
                with test.assertRaises(error):
                    impl._evaluate(*values, observe=observe, **options)
    finally:
        for guard in reversed(guards):
            guard.stop()


class WiringFaultTests(unittest.TestCase):
    def _compare(self, actual, wanted, baseline):
        assert_trace(self, actual, wanted)
        self.assertNotEqual(wanted["output"]["hidden_bf16"],
                            baseline["output"]["hidden_bf16"])
        self.assertNotEqual(actual.output.hidden_bf16,
                            baseline["output"]["hidden_bf16"])

    def test_valid_wrong_selection_changes_hidden(self):
        position = 1025
        inputs, _, history, chosen, params = payload_set(position, mutation=True)
        rows = (position + 1) // RATIO
        packed_stride = HEAD_DIM // 2
        main_packed = ((0x66,) * packed_stride
                       + (0,) * ((rows - 2) * packed_stride)
                       + (0xEE,) * packed_stride)
        history = SimpleNamespace(
            swa_bf16=(0,) * len(history.swa_bf16),
            main_packed=main_packed,
            main_scales=(0x38,) * len(history.main_scales))
        wrong_chosen = fixture.selection(position, variant=1)
        baseline = expected.expected_reuse_compressed_attention(
            inputs, position, history, chosen, params, shape=SHAPE)
        wrong_wanted = expected.expected_reuse_compressed_attention(
            inputs, position, history, wrong_chosen, params, shape=SHAPE)
        correct = run(inputs, position, as_history(history), as_selection(chosen),
                      as_params(params), observe=True)
        wrong = run(inputs, position, as_history(history),
                    as_selection(wrong_chosen), as_params(params), observe=True)
        assert_trace(self, correct, baseline)
        self.assertEqual(baseline["selected"], tuple(range(TOPK)))
        self._compare(wrong, wrong_wanted, baseline)
        self.assertEqual(wrong_wanted["selected"], tuple(range(1, TOPK + 1)))
        self.assertEqual(wrong_wanted["selected"],
                         tuple(sorted(set(wrong_wanted["selected"]))))

    def test_omitted_compressed_branch_changes_hidden(self):
        position = 3
        args = payload_set(position, mutation=True)
        baseline = expected_case(position, mutation=True)
        wanted = expected_case(position, fault="omit-compressed",
                               mutation=True)
        real_sparse = impl._shared_core.sparse._evaluate

        def omit(q, kv, kv_rows, indices, sink, *, shape, **options):
            rows = min(position, WINDOW - 1) + 1
            slots = len(expected.swa_expected.expected_indices(position))
            return real_sparse(q, kv[:rows * HEAD_DIM], rows, indices[:slots],
                               sink, shape=shape, **options)

        with patch.object(impl._shared_core.sparse, "_evaluate",
                          side_effect=omit):
            actual = run(args[0], position, as_history(args[2]),
                         as_selection(args[3]), as_params(args[4]),
                         observe=True)
        assert_sparse_seam(self, actual, wanted, baseline, hidden=True)

    def test_mixed_source_local_window_changes_hidden(self):
        position = 3
        inputs = fixture.input_token(position)
        params = fixture.reuse_params(mutation=True)
        selection = fixture.selection(position)
        base_history = fixture.history(position)
        small_main = (0x01,) * len(base_history.main_scales)
        correct_local = (0x3F80,) * (position * HEAD_DIM)
        wrong_local = (0xBF80,) * (position * HEAD_DIM)
        correct_history = SimpleNamespace(
            swa_bf16=correct_local, main_packed=base_history.main_packed,
            main_scales=small_main)
        wrong_history = SimpleNamespace(
            swa_bf16=wrong_local, main_packed=base_history.main_packed,
            main_scales=small_main)
        baseline = expected.expected_reuse_compressed_attention(
            inputs, position, correct_history, selection, params, shape=SHAPE)
        wanted = expected.expected_reuse_compressed_attention(
            inputs, position, wrong_history, selection, params, shape=SHAPE)
        correct = run(inputs, position, as_history(correct_history),
                      as_selection(selection), as_params(params), observe=True)
        actual = run(inputs, position, as_history(wrong_history),
                     as_selection(selection), as_params(params), observe=True)
        assert_trace(self, correct, baseline)
        assert_trace(self, actual, wanted)
        self.assertNotEqual(wanted["output"]["hidden_bf16"],
                            baseline["output"]["hidden_bf16"])
        self.assertNotEqual(actual.output.hidden_bf16,
                            baseline["output"]["hidden_bf16"])

    def test_constant_main_slot_changes_hidden(self):
        position = 3
        args = payload_set(position, mutation=True)
        baseline = expected_case(position, mutation=True)
        wanted = expected_case(position, fault="constant-main",
                               mutation=True)
        real = impl._shared_core.dequantize_main_kv

        def constant(data, scales, *, output):
            del data, scales
            self.assertEqual(output, "bf16")
            return SimpleNamespace(data=(0x3F80,) * HEAD_DIM)

        with patch.object(impl._shared_core, "dequantize_main_kv",
                          side_effect=constant):
            actual = run(args[0], position, as_history(args[2]),
                         as_selection(args[3]), as_params(args[4]),
                         observe=True)
        self.assertTrue(callable(real))
        self._compare(actual, wanted, baseline)

    def test_rotation_profile_and_slot_offset_seams(self):
        position = 3
        args = payload_set(position, mutation=True)
        baseline = expected_case(position, mutation=True)
        real_rope = impl._shared_core.rope._evaluate
        for fault, inverse_target in (("forward-base", False),
                                      ("inverse-base", True)):
            with self.subTest(fault=fault):
                def rotate(start, profile, values, kv=None, *, inverse=False,
                           **options):
                    if inverse == inverse_target:
                        profile = "base"
                    return real_rope(start, profile, values, kv,
                                     inverse=inverse, **options)

                wanted = expected_case(position, fault=fault, mutation=True)
                with patch.object(impl._shared_core.rope, "_evaluate",
                                  side_effect=rotate):
                    actual = run(args[0], position, as_history(args[2]),
                                 as_selection(args[3]), as_params(args[4]),
                                 observe=True)
                assert_trace(self, actual, wanted)
                self.assertTrue(expected.differs(wanted, baseline))
        real_sparse = impl._shared_core.sparse._evaluate
        rows = min(position, WINDOW - 1) + 1

        def unoffset(q, kv, kv_rows, indices, sink, *, shape, **options):
            mapped = tuple(index - rows if index >= rows else index
                           for index in indices)
            return real_sparse(q, kv, kv_rows, mapped, sink, shape=shape,
                               **options)

        wanted = expected_case(position, fault="unoffset-slots",
                               mutation=True)
        with patch.object(impl._shared_core.sparse, "_evaluate",
                          side_effect=unoffset):
            actual = run(args[0], position, as_history(args[2]),
                         as_selection(args[3]), as_params(args[4]),
                         observe=True)
        assert_sparse_seam(self, actual, wanted, baseline)
        self.assertTrue(expected.differs(
            wanted, baseline,
            fields=("output", "attention_bf16", "inverse_bf16")))

    def test_stale_or_bypassed_local_writeback_changes_trace(self):
        position = 3
        args = payload_set(position, mutation=True)
        baseline = expected_case(position, mutation=True)
        rows = min(position, WINDOW - 1)
        stale = tuple(args[2].swa_bf16[(rows - 1) * HEAD_DIM:rows * HEAD_DIM])
        real = impl._shared_core.dequantize_swa
        self.assertTrue(callable(real))
        wanted = expected.expected_reuse_compressed_attention(
            args[0], position, args[2], args[3], args[4], shape=SHAPE,
            fault="stale-current")
        with patch.object(impl._shared_core, "dequantize_swa",
                          side_effect=lambda *values, **options:
                          SimpleNamespace(data=stale)):
            actual = run(args[0], position, as_history(args[2]),
                         as_selection(args[3]), as_params(args[4]),
                         observe=True)
        assert_trace(self, actual, wanted)
        self.assertTrue(expected.differs(wanted, baseline))

        wanted = expected.expected_reuse_compressed_attention(
            args[0], position, args[2], args[3], args[4], shape=SHAPE,
            fault="bypass-writeback")
        recorded = {}
        real_quant = impl._shared_core.act_quant

        def record(values):
            recorded["rotated"] = tuple(values)
            return real_quant(values)

        with patch.object(impl._shared_core, "act_quant",
                          side_effect=record), \
                patch.object(impl._shared_core, "dequantize_swa",
                             side_effect=lambda *values, **options:
                             SimpleNamespace(data=recorded["rotated"])):
            actual = run(args[0], position, as_history(args[2]),
                         as_selection(args[3]), as_params(args[4]),
                         observe=True)
        assert_trace(self, actual, wanted)
        self.assertTrue(expected.differs(wanted, baseline))


class PrecheckTests(unittest.TestCase):
    def test_position_shape_and_selection_metadata(self):
        args = payload_set(3)
        for position, error in ((True, TypeError), (1.0, TypeError),
                                (-1, ValueError), (CONTEXT, ValueError)):
            with self.subTest(position=position):
                call_disabled(self, (args[0], position, args[2], args[3],
                                     args[4]), error)
        base = (args[0], 3, as_history(args[2]), as_selection(args[3]),
                as_params(args[4]))
        for label, values in (
                ("history", (base[0], base[1], object(), base[3], base[4])),
                ("selection", (base[0], base[1], base[2], object(), base[4])),
                ("params", (base[0], base[1], base[2], base[3], object())),
        ):
            with self.subTest(descriptor=label):
                call_ref_disabled(self, values, TypeError, shape=SHAPE)
        for replacement, error in (
                (_with_field(args[3], "position", 4), ValueError),
                (_with_field(args[3], "visible_rows", 1), ValueError),
                (_with_field(args[3], "position", True), TypeError),
                (_with_field(args[3], "visible_rows", True), TypeError),
        ):
            with self.subTest(selection=replacement):
                call_disabled(self, args[:3] + (replacement, args[4]), error)
        for shape, error in (
                (SHAPE[:-1], ValueError),
                (SHAPE + (64,), ValueError),
                ((True,) + SHAPE[1:], TypeError),
                ((SHAPE[0], SHAPE[1], 0) + SHAPE[3:], ValueError),
                ((SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:], ValueError),
                ((SHAPE[0], SHAPE[1], SHAPE[2], SHAPE[3], 3) + SHAPE[5:],
                 ValueError),
        ):
            with self.subTest(shape=shape):
                call_disabled(self, args, error, shape=shape)

    def test_selection_exact_length_and_strict_order(self):
        for position, selected, error in (
                (0, (0,), ValueError),
                (1, (), ValueError),
                (1, (0, 1), ValueError),
                (3, (0,), ValueError),
                (3, (0, 1, 2, 3), ValueError),
                (3, (1, 0), ValueError),
                (3, (0, 0), ValueError),
                (3, (0, 2), ValueError),
                (3, (-1, 0), ValueError),
                (3, (0, True), TypeError),
        ):
            with self.subTest(position=position, selected=selected):
                args = payload_set(position)
                replacement = _with_field(args[3], "selected", selected)
                call_disabled(self, args[:3] + (replacement, args[4]), error)
        for position, count in ((1025, 511), (1025, 513)):
            with self.subTest(position=position, count=count):
                args = payload_set(position)
                replacement = _with_field(
                    args[3], "selected", tuple(range(count)))
                call_disabled(self, args[:3] + (replacement, args[4]),
                              ValueError)

    def test_selection_length_error_precedes_payload_snapshot(self):
        args = payload_set(1)
        exploding = ExplodingPayload(0)
        replacement = _with_field(args[3], "selected", exploding)
        with self.assertRaises(ValueError):
            run(args[0], 1, as_history(args[2]), as_selection(replacement),
                as_params(args[4]))
        variants = (
            ("selection-empty", 1, lambda value: (
                value[0], value[1], value[2],
                _with_field(value[3], "selected", ()), value[4]),
             ValueError),
            ("input-explodes", 1, lambda value: (
                ExplodingPayload(SHAPE[0]), value[1], value[2],
                _with_field(value[3], "visible_rows", 2), value[4]),
             ValueError),
            ("main-scales-short", 3, lambda value: (
                value[0], value[1],
                _with_field(value[2], "main_scales",
                            value[2].main_scales[:-1]),
                value[3], value[4]), ValueError),
        )
        for label, position, mutate, error in variants:
            with self.subTest(case=label):
                value = mutate(payload_set(position))
                with self.assertRaises(error):
                    run(value[0], position, as_history(value[2]),
                        as_selection(value[3]), as_params(value[4]))

    def test_input_history_and_parameter_domains(self):
        args = payload_set(3)
        inputs = args[0]
        two_d = memoryview(bytearray(2 * SHAPE[0])).cast("H", shape=(SHAPE[0], 1))
        for replacement, error in (
                (object(), TypeError),
                (two_d, TypeError),
                (inputs[:-1], ValueError),
                (inputs[:-1] + (True,), TypeError),
                (inputs[:-1] + (INF16,), ValueError),
                (inputs[:-1] + (NAN16,), ValueError),
                (inputs[:-1] + (0x10000,), ValueError),
                ((value for value in inputs), TypeError),
        ):
            with self.subTest(kind=type(replacement).__name__):
                call_disabled(self, (replacement, 3, args[2], args[3], args[4]),
                              error)
        history = args[2]
        for replacement, error in (
                (_with_field(history, "swa_bf16", history.swa_bf16[:-1]),
                 ValueError),
                (_with_field(
                    history, "swa_bf16", history.swa_bf16[:-1] + (INF16,)),
                 ValueError),
                (_with_field(
                    history, "main_packed", history.main_packed[:-1]),
                 ValueError),
                (_with_field(
                    history, "main_scales", history.main_scales[:-1]),
                 ValueError),
                (_with_field(
                    history, "main_scales",
                    history.main_scales[:-1] + (0x7F,)), ValueError),
                (_with_field(
                    history, "main_scales",
                    history.main_scales[:-1] + (0x00,)), ValueError),
                (_with_field(
                    history, "main_scales",
                    history.main_scales[:-1] + (0x80,)), ValueError),
                (_with_field(
                    history, "main_scales",
                    history.main_scales[:-1] + (0xFF,)), ValueError),
        ):
            with self.subTest(history=type(replacement).__name__):
                call_disabled(self, (args[0], 3, replacement, args[3], args[4]),
                              error)
        params = args[4]
        for replacement, error in (
                (_replace_path(params, ["q_norm_weight_bf16"],
                              params.q_norm_weight_bf16[:-1] + (INF16,)),
                 ValueError),
                (_replace_path(params, ["kv_norm_weight_bf16"],
                              params.kv_norm_weight_bf16[:-1] + (INF16,)),
                 ValueError),
                (_replace_path(params, ["sink_bits"],
                              params.sink_bits[:-1] + (INF32,)), ValueError),
                (_replace_path(params, ["sink_bits"],
                              params.sink_bits[:-1] + (0x7FC00001,)),
                 ValueError),
                (_replace_path(params, ["wq_b", "w_codes"],
                              params.wq_b.w_codes[:-1] + (0x7F,)), ValueError),
                (_replace_path(params, ["wq_b", "w_codes"],
                              params.wq_b.w_codes[:-1] + (0xFF,)), ValueError),
                (_replace_path(params, ["wo_b", "scale_b"],
                              params.wo_b.scale_b[:-1] + (0xFF,)), ValueError),
                (_replace_path(params, ["wq_a", "n"], params.wq_a.n + 32),
                 ValueError),
                (_replace_path(params, ["wkv", "k"], params.wkv.k + 32),
                 ValueError),
                (_replace_path(params, ["wo_a", "g"], params.wo_a.g + 1),
                 ValueError),
        ):
            with self.subTest(params=type(replacement).__name__):
                call_disabled(self, (args[0], 3, args[2], args[3], replacement),
                              error)

    def test_unselected_main_row_scales_are_checked(self):
        position = 1025
        args = payload_set(position)
        rows = (position + 1) // RATIO
        selection = args[3]
        history = args[2]
        self.assertEqual(rows, 513)
        self.assertEqual(len(selection.selected), TOPK)
        self.assertNotIn(rows - 1, selection.selected)
        stride = HEAD_DIM // 16
        for code in (0x00, 0x7F, 0x80, 0xFF):
            with self.subTest(code=code):
                scales = list(history.main_scales)
                scales[(rows - 1) * stride] = code
                replacement = _with_field(
                    history, "main_scales", tuple(scales))
                call_disabled(self, (args[0], position, replacement,
                                     selection, args[4]), ValueError)

    def test_late_parameters_are_checked_before_numeric(self):
        args = payload_set(2)
        params = args[4]
        for replacement, error in (
                (_replace_path(params, ["wo_a", "weight_bf16"],
                              params.wo_a.weight_bf16[:-1] + (INF16,)),
                 ValueError),
                (_replace_path(params, ["wo_b", "w_codes"],
                              params.wo_b.w_codes[:-1] + (True,)), TypeError),
                (_replace_path(params, ["wo_b", "w_codes"],
                              params.wo_b.w_codes[:-1] + (0x7F,)), ValueError),
                (_replace_path(params, ["wo_b", "scale_b"],
                              params.wo_b.scale_b[:-1] + (0xFF,)), ValueError),
                (_replace_path(params, ["wo_a", "weight_bf16"],
                              params.wo_a.weight_bf16[:-1]), ValueError),
        ):
            with self.subTest(error=error):
                call_disabled(self, (args[0], 2, args[2], args[3], replacement),
                              error)

    def test_metadata_union_precedes_any_payload_read(self):
        for position in (3, 0):
            args = payload_set(position)
            for role in ROLE_PATHS:
                source = _role_get(args, role)
                variant = _role_set(args, role, ExplodingPayload(len(source)))
                other = next(
                    candidate for candidate in (
                        "history.main_scales", "history.main_packed",
                        "params.wo_b.scale_b", "params.wq_a.w_codes",
                        "params.sink_bits")
                    if candidate != role and
                    len(_role_get(args, candidate)) > 0)
                values = _role_get(variant, other)
                variant = _role_set(variant, other, values[:-1])
                with self.subTest(position=position, role=role):
                    with self.assertRaises((ValueError, TypeError)):
                        run(variant[0], position, as_history(variant[2]),
                            as_selection(variant[3]), as_params(variant[4]))
        for position, selected in ((1, ()), (0, (0,))):
            with self.subTest(position=position, selected=selected):
                args = payload_set(position)
                variant = _role_set(
                    args, "selection.selected", ExplodingPayload(len(selected)))
                with self.assertRaises(ValueError):
                    run(variant[0], position, as_history(variant[2]),
                        as_selection(variant[3]), as_params(variant[4]))

    def test_content_rejection_follows_complete_snapshot(self):
        position = 3
        args = payload_set(position)
        bad_input = OnePassPayload(tuple(args[0][:-1]) + (INF16,))
        sources = {role: OnePassPayload(_role_get(args, role))
                   for role in ROLE_PATHS if role != "input"}
        variant = (bad_input,) + args[1:]
        for role, source in sources.items():
            variant = _role_set(variant, role, source)
        guards = numeric_guards()
        try:
            for guard in guards:
                guard.start()
            with self.assertRaises(ValueError):
                run(variant[0], position, as_history(variant[2]),
                    as_selection(variant[3]), as_params(variant[4]))
        finally:
            for guard in reversed(guards):
                guard.stop()
        self.assertEqual(bad_input.reads, len(bad_input))
        for role, source in sources.items():
            self.assertEqual(source.reads, len(source), role)

    def test_each_payload_is_snapshotted_once(self):
        position = 3
        baseline = expected_case(position)
        args = payload_set(position)
        for observe in (False, True):
            sources = {role: OnePassPayload(_role_get(args, role))
                       for role in ROLE_PATHS}
            variant = args
            for role, source in sources.items():
                variant = _role_set(variant, role, source)
            actual = run(variant[0], position, as_history(variant[2]),
                         as_selection(variant[3]), as_params(variant[4]),
                         observe=observe)
            (assert_trace if observe else assert_output)(self, actual,
                                                         baseline)
            for role, source in sources.items():
                self.assertEqual(source.reads, len(source), role)

    def test_complete_snapshots_survive_source_mutation(self):
        position = 3
        baseline = expected_case(position)
        args = payload_set(position)
        for observe in (False, True):
            sources = {role: list(_role_get(args, role))
                       for role in ROLE_PATHS}
            variant = args
            for role, source in sources.items():
                variant = _role_set(variant, role, source)
            fired = [False]
            real = impl._shared_core.fp8_linear

            def mutate_then_run(*values, **options):
                if not fired[0]:
                    fired[0] = True
                    for source in sources.values():
                        source[:] = [0] * len(source)
                return real(*values, **options)

            with patch.object(impl._shared_core, "fp8_linear",
                              side_effect=mutate_then_run):
                actual = run(variant[0], position, as_history(variant[2]),
                             as_selection(variant[3]), as_params(variant[4]),
                             observe=observe)
            self.assertTrue(fired[0])
            (assert_trace if observe else assert_output)(self, actual,
                                                         baseline)

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        position = 3
        args = payload_set(position)
        for observe in (False, True):
            for kind in ("success", "rejection", "runtime", "exhaustion"):
                sources = {role: list(_role_get(args, role))
                           for role in ROLE_PATHS}
                variant = args
                for role, source in sources.items():
                    variant = _role_set(variant, role, source)
                if kind == "rejection":
                    sources["history.main_scales"][0] = 0x7F
                before = tuple(tuple(source) for source in sources.values())
                with self.subTest(observe=observe, kind=kind):
                    if kind == "success":
                        run(variant[0], position, as_history(variant[2]),
                            as_selection(variant[3]), as_params(variant[4]),
                            observe=observe)
                    elif kind == "rejection":
                        with self.assertRaises(ValueError):
                            run(variant[0], position, as_history(variant[2]),
                                as_selection(variant[3]),
                                as_params(variant[4]), observe=observe)
                    elif kind == "runtime":
                        with patch.object(
                                impl._shared_core, "dequantize_swa",
                                side_effect=lambda *values, **options:
                                SimpleNamespace(data=(INF16,) * HEAD_DIM)):
                            with self.assertRaises(ValueError):
                                run(variant[0], position,
                                    as_history(variant[2]),
                                    as_selection(variant[3]),
                                    as_params(variant[4]), observe=observe)
                    else:
                        with patch.object(
                                impl._shared_core.sparse, "_evaluate",
                                side_effect=ArithmeticError("exhausted")):
                            with self.assertRaises(ArithmeticError):
                                run(variant[0], position,
                                    as_history(variant[2]),
                                    as_selection(variant[3]),
                                    as_params(variant[4]), observe=observe)
                    self.assertEqual(
                        tuple(tuple(source) for source in sources.values()),
                        before)

    def test_descriptors_are_passive_and_resnapshotted(self):
        position = 3
        baseline = expected_case(position)
        args = payload_set(position)
        codes = list(args[4].wq_b.w_codes)
        params = as_params(args[4])
        params = dataclasses.replace(
            params, wq_b=FP8Matrix(params.wq_b.n, params.wq_b.k, codes,
                                   params.wq_b.scale_b))
        first = run(args[0], position, as_history(args[2]),
                    as_selection(args[3]), as_params(params), observe=True)
        assert_trace(self, first, baseline)
        codes[-1] = 0x7F
        with self.assertRaises(ValueError):
            run(args[0], position, as_history(args[2]),
                as_selection(args[3]), as_params(params))
        codes[-1] = args[4].wq_b.w_codes[-1]
        second = run(args[0], position, as_history(args[2]),
                     as_selection(args[3]), as_params(params), observe=True)
        assert_trace(self, second, baseline)

    def test_runtime_nonfinite_stages_publish_no_partial_result(self):
        position = 1
        args = payload_set(position)
        real_sparse = impl._shared_core.sparse._evaluate
        plans = (
            ("current-kv-inf", lambda: patch.object(
                impl._shared_core, "dequantize_swa",
                side_effect=lambda *values, **options:
                SimpleNamespace(data=(INF16,) * HEAD_DIM))),
            ("attention-inf", lambda: patch.object(
                impl._shared_core.sparse, "_evaluate",
                side_effect=lambda *values, **options:
                (INF16,) * (SHAPE[2] * HEAD_DIM))),
        )
        for label, factory in plans:
            for observe in (False, True):
                with self.subTest(boundary=label, observe=observe):
                    with factory(), \
                            patch.object(
                                impl, "ReuseCompressedAttentionOutput",
                                side_effect=PartialResultPublished("output")), \
                            patch.object(
                                impl, "ReuseCompressedAttentionTrace",
                                side_effect=PartialResultPublished("trace")):
                        with self.assertRaises(ValueError):
                            run(args[0], position, as_history(args[2]),
                                as_selection(args[3]), as_params(args[4]),
                                observe=observe)
        self.assertTrue(callable(real_sparse))

    def test_exhaustion_and_budget_do_not_publish(self):
        position = 1
        args = payload_set(position)
        for observe in (False, True):
            with self.subTest(observe=observe):
                with patch.object(
                        impl._shared_core.sparse, "_evaluate",
                        side_effect=ArithmeticError("exhausted")), \
                        patch.object(
                            impl, "ReuseCompressedAttentionOutput",
                            side_effect=PartialResultPublished("output")), \
                        patch.object(
                            impl, "ReuseCompressedAttentionTrace",
                            side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ArithmeticError):
                        run(args[0], position, as_history(args[2]),
                            as_selection(args[3]), as_params(args[4]),
                            observe=observe)
        for value, error in ((1, ValueError), (True, TypeError),
                             (12289, ValueError)):
            with self.subTest(max_precision=value):
                with self.assertRaises(error):
                    run(args[0], position, as_history(args[2]),
                        as_selection(args[3]), as_params(args[4]),
                        max_precision=value)

    def test_full_publish_failed_stage_preserves_inputs_and_publishes_nothing(self):
        position = 1
        expected_state = runtime_expected.empty_state(SHAPE_FULL)
        inputs0 = fixture.input_token(0, SHAPE_FULL)
        payload = fixture.runtime_params()
        first = runtime_expected.expected_step(
            inputs0, 0, expected_state, payload, shape=SHAPE_FULL, observe=True)
        for observe in (False, True):
            for error in (ValueError, ArithmeticError):
                with self.subTest(observe=observe, error=error.__name__):
                    state = runtime_impl.CompressedAttentionRuntimeState(
                        position,
                        *(list(getattr(first["state"], name))
                          for name in runtime_expected.STATE_FIELDS[1:]))
                    inputs = list(fixture.input_token(position, SHAPE_FULL))
                    before = tuple(tuple(getattr(state, name))
                                   for name in runtime_expected.STATE_FIELDS[1:])
                    with patch.object(publish_impl, "_consume",
                                      side_effect=error("late failure")), \
                            patch.object(
                                publish_impl, "CompressedAttentionPublishedOutput",
                                side_effect=PartialResultPublished("published")), \
                            patch.object(
                                publish_impl, "CompressedAttentionSelection",
                                side_effect=PartialResultPublished("selection")):
                        with self.assertRaises(error):
                            publish_impl._evaluate(
                                inputs, position, state, as_runtime_params(payload),
                                shape=SHAPE_FULL, observe=observe)
                    self.assertEqual(tuple(inputs),
                                     fixture.input_token(position, SHAPE_FULL))
                    self.assertEqual(state.next_position, position)
                    self.assertEqual(
                        tuple(tuple(getattr(state, name))
                              for name in runtime_expected.STATE_FIELDS[1:]), before)


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._WINDOW, WINDOW)
        self.assertEqual(impl._TOPK, TOPK)
        self.assertEqual(impl._RATIO, RATIO)
        self.assertEqual(impl._CONTEXT, CONTEXT)
        self.assertEqual(
            inspect.signature(impl._evaluate).parameters["shape"].default,
            MODEL_SHAPE)

    def test_public_wrappers_route_to_the_model_shape(self):
        sentinel = object()
        arguments = tuple(object() for _ in range(5))
        for entry, observe in (
                (impl.reuse_compressed_attention, False),
                (impl.trace_reuse_compressed_attention, True)):
            with patch.object(impl, "_evaluate",
                              return_value=sentinel) as core:
                self.assertIs(entry(*arguments), sentinel)
                self.assertEqual(core.call_args.args, arguments)
                self.assertEqual(core.call_args.kwargs["observe"], observe)
                self.assertEqual(core.call_args.kwargs["shape"], MODEL_SHAPE)

    def test_full_publish_public_wrappers_route_to_model_shape(self):
        sentinel = object()
        arguments = tuple(object() for _ in range(4))
        for entry, observe in (
                (publish_impl.compressed_attention_step_publish, False),
                (publish_impl.trace_compressed_attention_step_publish, True)):
            with patch.object(publish_impl, "_evaluate",
                              return_value=sentinel) as core:
                self.assertIs(entry(*arguments), sentinel)
                core.assert_called_once()
                self.assertEqual(core.call_args.args, arguments)
                self.assertEqual(core.call_args.kwargs["observe"], observe)
                self.assertEqual(core.call_args.kwargs["shape"],
                                 fixture.MODEL_SHAPE_FULL)

    def test_new_module_does_not_call_full_indexer_runtime_or_publish(self):
        path = Path(impl.__file__)
        tree = ast.parse(path.read_text())
        imports = []
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
            elif isinstance(node, ast.Call):
                function = node.func
                name = (function.attr if isinstance(function, ast.Attribute)
                        else getattr(function, "id", ""))
                calls.append(name)
        forbidden = ("ref.full_indexer", "ref.compressed_attention_runtime",
                     "ref.compressed_attention_publish")
        self.assertFalse(any(module in forbidden for module in imports))
        self.assertFalse(any(name in (
            "full_indexer", "_full_indexer", "compressed_attention",
            "trace_compressed_attention", "compressed_attention_step",
            "compressed_attention_step_publish",
            "trace_compressed_attention_step_publish") for name in calls))
        position = 1
        args = payload_set(position)
        with patch.object(full_impl, "_evaluate",
                          side_effect=AssertionError("old Full")), \
                patch.object(full_impl, "compressed_attention",
                             side_effect=AssertionError("old Full")), \
                patch.object(full_impl, "trace_compressed_attention",
                             side_effect=AssertionError("old trace")), \
                patch.object(indexer_impl, "_full_indexer",
                             side_effect=AssertionError("indexer")), \
                patch.object(indexer_impl, "full_indexer",
                             side_effect=AssertionError("indexer")), \
                patch.object(publish_impl, "_evaluate",
                             side_effect=AssertionError("publish")), \
                patch.object(runtime_impl, "_evaluate",
                             side_effect=AssertionError("runtime")):
            actual = run(args[0], position, as_history(args[2]),
                         as_selection(args[3]), as_params(args[4]),
                         observe=True)
        assert_trace(self, actual, expected_case(position))

    def test_ordinary_and_trace_share_component_call_order(self):
        position = 3
        args = payload_set(position)
        counts = {}
        sequences = {}
        for observe in (False, True):
            calls = []
            with contextlib.ExitStack() as stack:
                for owner, name, label in (
                        (impl._shared_core, "fp8_linear", "fp8_linear"),
                        (impl._shared_core, "rms_norm", "rms_norm"),
                        (impl._shared_core, "act_quant", "act_quant"),
                        (impl._shared_core, "dequantize_swa",
                         "dequantize_swa"),
                        (impl._shared_core, "dequantize_main_kv",
                         "dequantize_main_kv"),
                        (impl._shared_core.rope, "_evaluate", "rope"),
                        (impl._shared_core.sparse, "_evaluate", "sparse"),
                        (impl._shared_core.output_projection, "_evaluate",
                         "output_projection"),
                ):
                    real = getattr(owner, name)

                    def record(*values, _label=label, _real=real, **options):
                        calls.append(_label)
                        return _real(*values, **options)

                    stack.enter_context(patch.object(owner, name,
                                                     side_effect=record))
                actual = run(args[0], position, as_history(args[2]),
                             as_selection(args[3]), as_params(args[4]),
                             observe=observe)
            sequences[observe] = tuple(calls)
            counts[observe] = {
                name: calls.count(name) for name in (
                    "fp8_linear", "rms_norm", "act_quant", "dequantize_swa",
                    "dequantize_main_kv", "rope", "sparse",
                    "output_projection")
            }
            (assert_trace if observe else assert_output)(
                self, actual, expected_case(position))
        self.assertEqual(sequences[False], sequences[True])
        wanted = {
            "fp8_linear": 3, "rms_norm": 2, "act_quant": 1,
            "dequantize_swa": 1, "dequantize_main_kv": 2,
            "rope": 2, "sparse": 1, "output_projection": 1,
        }
        self.assertEqual(counts[False], wanted)
        self.assertEqual(counts[True], wanted)


class EnvironmentTests(unittest.TestCase):
    Fenv = old_tools.EnvironmentTests.Fenv
    decimal_state = staticmethod(old_tools.EnvironmentTests.decimal_state)

    def test_no_accelerator_initialization(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_expected_module_does_not_import_reference_code(self):
        tree = ast.parse(Path(expected.__file__).read_text())
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
        self.assertFalse(any(
            module == "ref" or module.startswith("ref.")
            or "reuse_compressed_attention" in module
            or "compressed_attention_runtime" in module
            or "compressed_attention_publish" in module
            or "full_indexer" in module
            for module in modules))

    def test_rounding_denormals_sticky_and_decimal_isolation(self):
        self.assertEqual(
            (sys.platform, platform.machine(), platform.libc_ver()[0]),
            ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        position = 1
        args = payload_set(position)
        reference = expected_case(position)
        rejected = payload_set(position)
        rejected = (rejected[0], position, rejected[2],
                    _with_field(rejected[3], "selected", ()),
                    rejected[4])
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
                for rounding in (0x0000, 0x4000):
                    for denormals in (0x0000, 0x8040):
                        for sticky in (0, 0x3F):
                            detail = (rounding, denormals, sticky)
                            setting = self.Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = (0x1F80 | rounding | denormals
                                             | sticky)
                            setting.control = ((setting.control & ~0xC00)
                                               | ((rounding >> 3) & 0xC00)
                                               | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((*detail, "set failed"))
                                continue

                            def check_call(label, action, error=None,
                                           verify=None):
                                before = self.Fenv()
                                library.fegetenv(ctypes.byref(before))
                                decimal_before = self.decimal_state(context)
                                try:
                                    outcome = action()
                                except Exception as caught:  # noqa: BLE001
                                    outcome = caught
                                after = self.Fenv()
                                library.fegetenv(ctypes.byref(after))
                                if (after.mxcsr & ~0x3F,
                                        after.control) != (
                                        before.mxcsr & ~0x3F,
                                        before.control):
                                    failures.append(
                                        (*detail, label, "control changed"))
                                if (after.mxcsr & sticky) != sticky or \
                                        (after.status & sticky) != sticky:
                                    failures.append(
                                        (*detail, label, "sticky cleared"))
                                if self.decimal_state(context) != \
                                        decimal_before:
                                    failures.append(
                                        (*detail, label, "Decimal changed"))
                                if error is None:
                                    if isinstance(outcome, Exception):
                                        failures.append(
                                            (*detail, label,
                                             type(outcome).__name__))
                                    elif verify is not None:
                                        try:
                                            verify(outcome)
                                        except AssertionError as assertion:
                                            failures.append(
                                                (*detail, label,
                                                 str(assertion)))
                                elif not isinstance(outcome, error):
                                    failures.append(
                                        (*detail, label,
                                         type(outcome).__name__))

                            def runtime_action():
                                with patch.object(
                                        impl._shared_core, "dequantize_swa",
                                        side_effect=lambda *values, **options:
                                        SimpleNamespace(
                                            data=(INF16,) * HEAD_DIM)):
                                    return run(
                                        args[0], position,
                                        as_history(args[2]),
                                        as_selection(args[3]),
                                        as_params(args[4]))

                            def exhaust_action():
                                with patch.object(
                                        impl._shared_core.sparse, "_evaluate",
                                        side_effect=ArithmeticError(
                                            "exhausted")):
                                    return run(
                                        args[0], position,
                                        as_history(args[2]),
                                        as_selection(args[3]),
                                        as_params(args[4]))

                            check_call(
                                "ordinary",
                                lambda: run(
                                    args[0], position, as_history(args[2]),
                                    as_selection(args[3]), as_params(args[4])),
                                verify=lambda value: assert_output(
                                    self, value, reference))
                            check_call(
                                "trace",
                                lambda: run(
                                    args[0], position, as_history(args[2]),
                                    as_selection(args[3]), as_params(args[4]),
                                    observe=True),
                                verify=lambda value: assert_trace(
                                    self, value, reference))
                            check_call(
                                "reject",
                                lambda: run(
                                    rejected[0], position,
                                    as_history(rejected[2]),
                                    as_selection(rejected[3]),
                                    as_params(rejected[4])),
                                error=ValueError)
                            check_call("runtime", runtime_action,
                                       error=ValueError)
                            check_call("exhaust", exhaust_action,
                                       error=ArithmeticError)
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))

    def test_daz_and_ftz_do_not_change_the_result(self):
        position = 1
        args = payload_set(position)
        reference = expected_case(position)
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        saved = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        baseline = None
        try:
            for mode in (0x0000, 0x0040, 0x8000, 0x8040):
                setting = self.Fenv.from_buffer_copy(bytes(saved))
                setting.mxcsr = 0x1F80 | mode
                setting.control = (setting.control & ~0xC00) | 0x3F
                self.assertEqual(library.fesetenv(ctypes.byref(setting)), 0)
                traced = run(args[0], position, as_history(args[2]),
                             as_selection(args[3]), as_params(args[4]),
                             observe=True)
                fields = tuple(getattr(traced, name)
                               for name in expected.TRACE_FIELDS)
                with self.subTest(daz=bool(mode & 0x0040),
                                  ftz=bool(mode & 0x8000)):
                    assert_trace(self, traced, reference)
                    if baseline is None:
                        baseline = fields
                    else:
                        self.assertEqual(fields, baseline)
        finally:
            self.assertEqual(library.fesetenv(ctypes.byref(saved)), 0)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "combination", "--case", "__p0054_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)

    def test_json_summary_is_emitted_after_the_marker(self):
        code, output, _ = self.invoke(
            ["--suite", "contract", "--case", "test_model_constants",
             "--json"])
        self.assertEqual(code, 0)
        line = next(item for item in output.splitlines()
                    if item.startswith(f"{MARKER}_SUMMARY "))
        summary = json.loads(line[len(f"{MARKER}_SUMMARY "):])
        self.assertEqual(summary["cases"], 1)
        self.assertTrue(summary["success"])


SUITES = {
    "all": (CombinationTests, WiringFaultTests, PrecheckTests,
            PublicRoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests),
    "contract": (PrecheckTests, PublicRoutingTests, HarnessTests),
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
        description="P0054 Reuse compressed-attention Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0054 skip control")
                raise RuntimeError("P0054 error control")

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
    success = result.wasSuccessful() and not result.skipped
    if arguments.json:
        summary = {
            "cases": count,
            "success": success,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
        }
        print(f"{MARKER}_SUMMARY " + json.dumps(summary, sort_keys=True),
              flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
