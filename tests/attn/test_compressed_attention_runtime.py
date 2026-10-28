#!/usr/bin/env python3
"""P0053 single-sequence compressed-attention runtime acceptance.

Truth comes only from ``tests/attn/compressed_attention_runtime_expected.py``,
which composes the accepted Compressor, compressed-KV and compressed-attention
expectation cores and owns the new runtime seams.  Small private shapes carry
the real arithmetic; the public full-model entry is exercised by a controlled
routing probe, never by dense model weights.

Entry points:
    python3 tests/attn/test_compressed_attention_runtime.py
    python3 tests/attn/test_compressed_attention_runtime.py --suite combination
    python3 tests/attn/test_compressed_attention_runtime.py --suite contract
    python3 tests/attn/test_compressed_attention_runtime.py --suite environment
    python3 tests/attn/test_compressed_attention_runtime.py --case <name substring>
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

import compressed_attention_expected as attention_expected  # noqa: E402
import compressed_attention_runtime_expected as expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import compressor_expected as compressor_expected  # noqa: E402
import test_compressed_attention as old_tools  # noqa: E402
from ref import compressed_attention as attention_impl  # noqa: E402
from ref import compressed_attention_runtime as impl  # noqa: E402
from ref import compressed_kv as kv_impl  # noqa: E402
from ref import compressor as compressor_impl  # noqa: E402

MARKER = "P0053_COMPRESSED_ATTENTION_RUNTIME_CASES"
MODEL_SHAPE = expected.MODEL_SHAPE
SHAPE = (32, 32, 1, 64, 1, 32, 1, 64)
WINDOW, TOPK, RATIO, CONTEXT = (
    expected.WINDOW, expected.TOPK, expected.RATIO, expected.CONTEXT)
INF16, INF32, NAN16 = 0x7F80, 0x7F800000, 0x7FC1
INPUT_ANCHORS = old_tools.INPUT_ANCHORS
NORM_ANCHORS = old_tools.NORM_ANCHORS
SINK_ANCHORS = old_tools.SINK_ANCHORS


def sequence(length, offset=0, anchors=INPUT_ANCHORS):
    return tuple(anchors[(index + offset) % len(anchors)]
                 for index in range(length))


def input_token(position, shape=SHAPE):
    return sequence(shape[0], position)


def local_history(rows, head_dim, offset=0):
    return tuple(
        INPUT_ANCHORS[(channel + 7 + row * 5 + offset) % len(INPUT_ANCHORS)]
        for row in range(rows) for channel in range(head_dim)
    )


_PARAMS = {}


def params(shape=SHAPE, mutation=False):
    key = (shape, mutation)
    if key not in _PARAMS:
        hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
            shape)
        attention = (old_tools.mutation_params(shape) if mutation
                     else old_tools.params(shape))
        _PARAMS[key] = impl.CompressedAttentionRuntimeParams(
            compressor=compressor_impl.CompressorParams(
                old_tools.sequence(head_dim * hidden, old_tools.INPUT_ANCHORS, 1),
                old_tools.sequence(head_dim * hidden, old_tools.INPUT_ANCHORS, 5),
                old_tools.sequence(head_dim, old_tools.NORM_ANCHORS, 7),
            ),
            compressed_kv=kv_impl.CompressedKvParams(
                old_tools.sequence(index_dim * head_dim,
                                   old_tools.INPUT_ANCHORS, 4),
                old_tools.sequence(index_dim, old_tools.NORM_ANCHORS, 7),
            ),
            attention=attention,
        )
    return _PARAMS[key]


def synthetic_state(position, shape=SHAPE, variant=0):
    hidden, _, _, head_dim, _, _, _, index_dim = shape
    rows = position // RATIO
    local_rows = min(position, WINDOW - 1)
    main_packed = tuple(
        ((row * 53 + byte * 29 + variant * 7) ^ (byte * 11)) & 0xFF
        for row in range(rows) for byte in range(head_dim // 2)
    )
    main_scales = tuple(
        118 + ((row * 3 + 1 + variant) % 5)
        for row in range(rows) for _ in range(head_dim // 16)
    )
    index_packed = tuple(
        ((row * 37 + byte * 17 + variant * 5) ^ (byte * 5)) & 0xFF
        for row in range(rows) for byte in range(index_dim // 2)
    )
    index_scales = tuple(
        125 + ((row * 3 + 1 + variant) % 4)
        for row in range(rows) for _ in range(index_dim // 32)
    )
    swa = local_history(local_rows, head_dim, variant * 3)
    if position % RATIO:
        pending_kv = tuple(
            0x3F800000 if index % 3 == 0 else (
                0xBF000000 if index % 3 == 1 else 0x3F000000)
            for index in range(head_dim)
        )
        pending_score = tuple(
            0xBF000000 if index % 2 else 0x3F800000
            for index in range(head_dim)
        )
    else:
        pending_kv = (0,) * head_dim
        pending_score = (0,) * head_dim
    return expected.make_state(
        position, pending_kv, pending_score, main_packed, main_scales,
        index_packed, index_scales, swa,
    )


def runtime_state(state):
    if not isinstance(state, expected.ExpectedState):
        return state
    return impl.CompressedAttentionRuntimeState(
        next_position=state.next_position,
        pending_kv_bits=state.pending_kv_bits,
        pending_score_bits=state.pending_score_bits,
        main_packed=state.main_packed,
        main_scales=state.main_scales,
        index_packed=state.index_packed,
        index_scales=state.index_scales,
        swa_bf16=state.swa_bf16,
    )


def as_expected_state(state):
    return expected.ExpectedState(
        *(getattr(state, name) for name in expected.STATE_FIELDS))


def run(input_bf16, position, state, configuration, *, shape=SHAPE,
        observe=False, max_precision=12288):
    return impl._evaluate(
        input_bf16, position, state, configuration, observe=observe,
        shape=shape, max_precision=max_precision,
    )


def assert_state(test, actual, wanted):
    test.assertIsInstance(actual, impl.CompressedAttentionRuntimeState)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.STATE_FIELDS,
    )
    test.assertTrue(
        getattr(type(actual), "__dataclass_params__").frozen)
    test.assertIs(type(actual.next_position), int)
    test.assertEqual(actual.next_position, wanted.next_position)
    for name in expected.STATE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, getattr(wanted, name), name)


def assert_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.CompressedAttentionRuntimeOutput)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.OUTPUT_FIELDS,
    )
    test.assertTrue(
        getattr(type(actual), "__dataclass_params__").frozen)
    assert_state(test, actual.state, wanted["state"])
    test.assertIs(type(actual.hidden_bf16), tuple)
    test.assertIs(type(actual.current_kv_bf16), tuple)
    test.assertEqual(actual.hidden_bf16, wanted["hidden_bf16"])
    test.assertEqual(actual.current_kv_bf16, wanted["current_kv_bf16"])


def assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.CompressedAttentionRuntimeTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(
        getattr(type(actual), "__dataclass_params__").frozen)
    assert_output(test, actual.output, wanted)
    if wanted["latent_bf16"] is None:
        test.assertIsNone(actual.latent_bf16)
    else:
        test.assertIs(type(actual.latent_bf16), tuple)
        test.assertEqual(actual.latent_bf16, wanted["latent_bf16"])
    test.assertIs(type(actual.selected), tuple)
    test.assertEqual(actual.selected, wanted["selected"])


_CASES = {}


def case(position, *, shape=SHAPE, mutation=False, observe=True):
    key = (position, shape, mutation, observe)
    if key not in _CASES:
        configuration = params(shape, mutation)
        state = synthetic_state(position, shape)
        inputs = input_token(position, shape)
        wanted = expected.expected_step(
            inputs, position, state, configuration, shape=shape,
            observe=observe,
        )
        actual = run(inputs, position, runtime_state(state), configuration,
                     shape=shape, observe=observe)
        _CASES[key] = (state, actual, wanted)
    return _CASES[key]


def expected_case(position, fault, *, shape=SHAPE, mutation=False):
    key = ("expected", position, fault, shape, mutation)
    if key not in _CASES:
        configuration = params(shape, mutation)
        state = synthetic_state(position, shape)
        result = expected.expected_step(
            input_token(position, shape), position, state, configuration,
            shape=shape, observe=True, fault=fault,
        )
        _CASES[key] = (state, result)
    return _CASES[key]


_CHAINS = {}


def chain(length=10, shape=SHAPE, mutation=False):
    key = ("chain", 0, length, shape, mutation)
    if key not in _CHAINS:
        configuration = params(shape, mutation)
        expected_state = expected.empty_state(shape)
        actual_state = runtime_state(expected_state)
        records = []
        for position in range(length):
            inputs = input_token(position, shape)
            wanted = expected.expected_step(
                inputs, position, expected_state, configuration,
                shape=shape, observe=True,
            )
            actual = run(inputs, position, actual_state, configuration,
                         shape=shape, observe=True)
            records.append((inputs, position, expected_state, wanted, actual))
            expected_state = wanted["state"]
            actual_state = actual.output.state
        _CHAINS[key] = (records, actual_state, expected_state)
    return _CHAINS[key]


def chain_from(start, steps, shape=SHAPE, mutation=False):
    key = ("chain", start, steps, shape, mutation)
    if key not in _CHAINS:
        configuration = params(shape, mutation)
        expected_state = synthetic_state(start, shape)
        actual_state = runtime_state(expected_state)
        records = []
        for position in range(start, start + steps):
            inputs = input_token(position, shape)
            wanted = expected.expected_step(
                inputs, position, expected_state, configuration,
                shape=shape, observe=True,
            )
            actual = run(inputs, position, actual_state, configuration,
                         shape=shape, observe=True)
            records.append((inputs, position, expected_state, wanted, actual))
            expected_state = wanted["state"]
            actual_state = actual.output.state
        _CHAINS[key] = (records, actual_state, expected_state)
    return _CHAINS[key]


class CombinationTests(unittest.TestCase):
    def test_empty_state_first_step_commits_pending_and_local_row(self):
        state, actual, wanted = case(0)
        assert_trace(self, actual, wanted)
        self.assertFalse(wanted["completed"])
        self.assertIsNone(actual.latent_bf16)
        self.assertEqual(actual.output.state.next_position, 1)
        self.assertNotEqual(set(actual.output.state.pending_kv_bits), {0})
        self.assertNotEqual(set(actual.output.state.pending_score_bits), {0})
        self.assertEqual(actual.output.state.main_packed, ())
        self.assertEqual(actual.output.state.main_scales, ())
        self.assertEqual(actual.output.state.index_packed, ())
        self.assertEqual(actual.output.state.index_scales, ())
        self.assertEqual(actual.output.state.swa_bf16,
                         wanted["current_kv_bf16"])
        self.assertEqual(len(actual.output.state.swa_bf16), SHAPE[3])
        self.assertEqual(actual.selected, ())

    def test_continuous_groups_pending_tail_and_state_chain(self):
        records, actual_final, expected_final = chain(10)
        head_dim, index_dim = SHAPE[3], SHAPE[7]
        for inputs, position, prior_state, wanted, actual in records:
            with self.subTest(position=position):
                assert_trace(self, actual, wanted)
                rows = (position + 1) // RATIO
                local_rows = min(position + 1, WINDOW - 1)
                committed = wanted["state"]
                self.assertEqual(committed.next_position, position + 1)
                self.assertEqual(len(committed.main_packed),
                                 rows * head_dim // 2)
                self.assertEqual(len(committed.main_scales),
                                 rows * head_dim // 16)
                self.assertEqual(len(committed.index_packed),
                                 rows * index_dim // 2)
                self.assertEqual(len(committed.index_scales),
                                 rows * index_dim // 32)
                self.assertEqual(len(committed.swa_bf16),
                                 local_rows * head_dim)
                if position % RATIO:
                    self.assertTrue(wanted["completed"])
                    self.assertIsNotNone(wanted["latent_bf16"])
                    self.assertEqual(len(wanted["latent_bf16"]), head_dim)
                    self.assertEqual(committed.pending_kv_bits,
                                     (0,) * head_dim)
                    self.assertEqual(committed.pending_score_bits,
                                     (0,) * head_dim)
                else:
                    self.assertFalse(wanted["completed"])
                    self.assertIsNone(wanted["latent_bf16"])
                    self.assertEqual(prior_state.pending_kv_bits,
                                     (0,) * head_dim)
                    self.assertEqual(prior_state.pending_score_bits,
                                     (0,) * head_dim)
        self.assertEqual(actual_final.next_position, 10)
        self.assertEqual(expected_final.swa_bf16, actual_final.swa_bf16)
        tail = records[8]
        self.assertEqual(tail[4].output.state.next_position, 9)
        self.assertNotEqual(set(tail[4].output.state.pending_kv_bits), {0})
        self.assertEqual(len(tail[4].output.state.main_packed),
                         4 * head_dim // 2)

    def test_completed_group_is_visible_in_the_completing_step(self):
        state, actual, base = case(3, mutation=True)
        inputs = input_token(3)
        assert_trace(self, actual, base)
        state = dataclasses.replace(
            state, main_packed=(0x77,) * len(state.main_packed),
            main_scales=(0x7E,) * len(state.main_scales))
        base = expected.expected_step(
            inputs, 3, state, params(mutation=True), shape=SHAPE, observe=True)
        actual = run(inputs, 3, runtime_state(state), params(mutation=True),
                     observe=True)
        assert_trace(self, actual, base)
        faulty = expected.expected_step(
            inputs, 3, state, params(mutation=True), shape=SHAPE, observe=True,
            fault="omit-completed")
        self.assertNotEqual(faulty["hidden_bf16"], base["hidden_bf16"])
        self.assertNotEqual(actual.output.hidden_bf16, faulty["hidden_bf16"])
        for position in (1, 3, 5):
            with self.subTest(position=position):
                _, traced, wanted = case(position)
                self.assertEqual(len(traced.selected),
                                 min(TOPK, (position + 1) // RATIO))
                self.assertEqual(traced.selected, wanted["selected"])

    def test_completed_dual_path_rows_share_slot_and_order(self):
        position = 5
        state, actual, wanted = case(position)
        head_dim, index_dim = SHAPE[3], SHAPE[7]
        slot = position // RATIO
        rows = kv_expected.expected_compressed_kv(
            wanted["latent_bf16"], position,
            params().compressed_kv.wk_weight_bf16,
            params().compressed_kv.k_norm_weight_bf16,
            head_dim=head_dim, index_head_dim=index_dim,
        )
        self.assertEqual(rows["location"],
                         {"group_start_position": position - 1,
                          "cache_slot": slot})
        self.assertEqual(
            actual.output.state.main_packed[slot * head_dim // 2:
                                            (slot + 1) * head_dim // 2],
            rows["main_packed"])
        self.assertEqual(
            actual.output.state.main_scales[slot * head_dim // 16:
                                            (slot + 1) * head_dim // 16],
            rows["main_scales"])
        self.assertEqual(
            actual.output.state.index_packed[slot * index_dim // 2:
                                             (slot + 1) * index_dim // 2],
            rows["index_packed"])
        self.assertEqual(
            actual.output.state.index_scales[slot * index_dim // 32:
                                             (slot + 1) * index_dim // 32],
            rows["index_scales"])
        self.assertEqual(
            actual.output.state.main_packed[:slot * head_dim // 2],
            state.main_packed)
        self.assertEqual(
            actual.output.state.index_packed[:slot * index_dim // 2],
            state.index_packed)

    def test_window_boundaries_126_127_128_129(self):
        head_dim = SHAPE[3]
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                state, actual, wanted = case(position)
                old = state.swa_bf16
                current = wanted["current_kv_bf16"]
                keep = min(position + 1, WINDOW - 1)
                combined = old + current
                rolled = combined[len(combined) - keep * head_dim:]
                self.assertEqual(wanted["state"].swa_bf16, rolled)
                self.assertEqual(actual.output.state.swa_bf16, rolled)
                self.assertEqual(len(rolled), keep * head_dim)
                if position >= WINDOW - 1:
                    self.assertEqual(rolled[:head_dim],
                                     old[head_dim:2 * head_dim])
                    self.assertNotEqual(rolled, combined)
                else:
                    self.assertEqual(rolled, combined)

    def test_directed_three_step_window_transition(self):
        records, actual_final, expected_final = chain_from(126, 3)
        head_dim = SHAPE[3]
        for inputs, position, prior_state, wanted, actual in records:
            assert_trace(self, actual, wanted)
            self.assertEqual(actual.output.state.next_position, position + 1)
        self.assertEqual(actual_final.next_position, 129)
        self.assertEqual(len(actual_final.swa_bf16),
                         (WINDOW - 1) * head_dim)
        self.assertEqual(actual_final.swa_bf16, expected_final.swa_bf16)
        self.assertEqual(records[1][4].output.state.swa_bf16[:head_dim],
                         records[1][2].swa_bf16[head_dim:2 * head_dim])

    def test_topk_boundaries_511_512_513(self):
        for position, rows in ((1021, 511), (1023, 512), (1025, 513)):
            with self.subTest(position=position):
                state, actual, wanted = case(position)
                self.assertEqual((position + 1) // RATIO, rows)
                self.assertTrue(wanted["completed"])
                selected = wanted["selected"]
                self.assertEqual(len(selected), min(TOPK, rows))
                self.assertEqual(tuple(sorted(set(selected))), selected)
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                self.assertEqual(actual.selected, selected)
                self.assertEqual(actual.output.hidden_bf16,
                                 wanted["hidden_bf16"])
                if rows > TOPK:
                    self.assertEqual(len(set(range(rows)) - set(selected)),
                                     rows - TOPK)

    def test_ordinary_and_trace_share_minimal_core_fields(self):
        state, traced, wanted = case(3)
        configuration = params()
        ordinary = run(input_token(3), 3, runtime_state(state), configuration,
                       observe=False)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(ordinary.hidden_bf16,
                         traced.output.hidden_bf16)
        self.assertEqual(ordinary.current_kv_bf16,
                         traced.output.current_kv_bf16)
        self.assertEqual(traced.latent_bf16,
                         compressor_expected.expected_step(
                             input_token(3), 3, state.pending_kv_bits,
                             state.pending_score_bits,
                             configuration.compressor.wkv_weight_bf16,
                             configuration.compressor.wgate_weight_bf16,
                             configuration.compressor.norm_weight_bf16,
                             dim=SHAPE[0], head_dim=SHAPE[3])["latent_bf16"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            traced.selected = ()

    def test_inputs_and_external_state_are_unchanged_on_success(self):
        base = synthetic_state(1)
        state = impl.CompressedAttentionRuntimeState(
            next_position=base.next_position,
            pending_kv_bits=list(base.pending_kv_bits),
            pending_score_bits=list(base.pending_score_bits),
            main_packed=list(base.main_packed),
            main_scales=list(base.main_scales),
            index_packed=list(base.index_packed),
            index_scales=list(base.index_scales),
            swa_bf16=list(base.swa_bf16),
        )
        before_position = state.next_position
        before = tuple(tuple(getattr(state, name))
                       for name in expected.STATE_FIELDS[1:])
        run(input_token(1), 1, state, params())
        self.assertEqual(state.next_position, before_position)
        self.assertEqual(
            tuple(tuple(getattr(state, name))
                  for name in expected.STATE_FIELDS[1:]),
            before)


def _flatten(rows):
    return tuple(value for row in rows for value in row)


def forge_rows(state, kind, shape=SHAPE):
    """Return a consumable but wrong committed history of the same lengths."""
    head_dim, index_dim = shape[3], shape[7]
    rows = state.next_position // RATIO
    main = [tuple(state.main_packed[index * head_dim // 2:
                                    (index + 1) * head_dim // 2])
            for index in range(rows)]
    main_scales = [tuple(state.main_scales[index * head_dim // 16:
                                           (index + 1) * head_dim // 16])
                   for index in range(rows)]
    index = [tuple(state.index_packed[index * index_dim // 2:
                                      (index + 1) * index_dim // 2])
             for index in range(rows)]
    index_scales = [tuple(state.index_scales[index * index_dim // 32:
                                             (index + 1) * index_dim // 32])
                    for index in range(rows)]
    if kind in ("duplicate-last", "swap-last", "dual-mismatch"):
        if rows < 2:
            raise ValueError("the forged history needs at least two slots")
    if kind == "duplicate-last":
        main[-1] = main[-2]
        main_scales[-1] = main_scales[-2]
        index[-1] = index[-2]
        index_scales[-1] = index_scales[-2]
    elif kind == "swap-last":
        main[-1], main[-2] = main[-2], main[-1]
        main_scales[-1], main_scales[-2] = main_scales[-2], main_scales[-1]
        index[-1], index[-2] = index[-2], index[-1]
        index_scales[-1], index_scales[-2] = index_scales[-2], index_scales[-1]
    elif kind == "dual-mismatch":
        main[-1], main[-2] = main[-2], main[-1]
        main_scales[-1], main_scales[-2] = main_scales[-2], main_scales[-1]
    else:
        raise ValueError("unknown forged history")
    return expected.make_state(
        state.next_position, state.pending_kv_bits, state.pending_score_bits,
        _flatten(main), _flatten(main_scales), _flatten(index),
        _flatten(index_scales), state.swa_bf16,
    )


class WiringFaultTests(unittest.TestCase):
    def _check_forged(self, position, correct, forged):
        inputs = input_token(position)
        configuration = params(mutation=True)
        correct_wanted = expected.expected_step(
            inputs, position, as_expected_state(correct), configuration,
            shape=SHAPE, observe=True)
        forged_wanted = expected.expected_step(
            inputs, position, forged, configuration, shape=SHAPE, observe=True)
        correct_actual = run(inputs, position, runtime_state(correct),
                             configuration, observe=True)
        forged_actual = run(inputs, position, runtime_state(forged),
                            configuration, observe=True)
        assert_trace(self, correct_actual, correct_wanted)
        assert_trace(self, forged_actual, forged_wanted)
        self.assertTrue(expected.differs(forged_wanted, correct_wanted)
                        or expected.state_differs(forged_wanted["state"],
                                                  correct_wanted["state"]))
        self.assertTrue(
            forged_actual.output.hidden_bf16
            != correct_actual.output.hidden_bf16
            or expected.state_differs(forged_actual.output.state,
                                      correct_actual.output.state))
        return correct_wanted, forged_wanted

    def test_omitted_completed_row_changes_the_next_hidden(self):
        records, _, _ = chain(6)
        correct = records[3][4].output.state
        self.assertEqual(correct.next_position, 4)
        forged = forge_rows(as_expected_state(correct), "duplicate-last")
        self._check_forged(4, correct, forged)

    def test_wrong_slot_order_changes_hidden(self):
        records, _, _ = chain(6)
        correct = records[3][4].output.state
        forged = forge_rows(as_expected_state(correct), "swap-last")
        self._check_forged(4, correct, forged)

    def test_dual_path_slot_mismatch_changes_hidden(self):
        records, _, _ = chain(6)
        correct = records[3][4].output.state
        forged = forge_rows(as_expected_state(correct), "dual-mismatch")
        self._check_forged(4, correct, forged)

    def test_window_not_rolling_changes_the_next_hidden(self):
        position = 128
        head_dim = SHAPE[3]
        records, _, _ = chain_from(126, 3)
        prior = records[1][2].swa_bf16
        current = records[1][4].output.current_kv_bf16
        correct_swa = (prior + current)[-(WINDOW - 1) * head_dim:]
        stale_swa = prior
        base = synthetic_state(position)
        correct = dataclasses.replace(base, swa_bf16=correct_swa)
        stale = dataclasses.replace(base, swa_bf16=stale_swa)
        correct_wanted, stale_wanted = self._check_forged(
            position, runtime_state(correct), stale)
        self.assertEqual(correct_wanted["state"].swa_bf16,
                         correct_swa[head_dim:] + correct_wanted["current_kv_bf16"])
        self.assertEqual(stale_wanted["state"].swa_bf16,
                         stale_swa[head_dim:] + stale_wanted["current_kv_bf16"])
        self.assertEqual(records[1][4].output.state.swa_bf16, correct_swa)


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class PayloadReadBeforeMetadata(AssertionError):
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


COMPONENT_MODULES = {
    "compressor": compressor_impl,
    "compressed_kv": kv_impl,
    "attention": attention_impl,
}
COMPONENT_ENTRIES = {
    "compressor": ("_evaluate", "_compressor_step", "compressor_step",
                   "trace_compressor_step"),
    "compressed_kv": ("_compressed_kv", "compressed_kv",
                      "trace_compressed_kv"),
    "attention": ("_evaluate", "compressed_attention",
                  "trace_compressed_attention"),
}


class ComponentPatches:
    """Patch accepted component entries and any direct aliases in the runtime."""

    def __init__(self, factory):
        self.factory = factory
        self.patchers = []

    def __enter__(self):
        for label, module in COMPONENT_MODULES.items():
            for name in COMPONENT_ENTRIES[label]:
                if not hasattr(module, name):
                    continue
                original = getattr(module, name)
                replacement = self.factory(label, name, original)
                if replacement is None:
                    continue
                self.patchers.append(
                    patch.object(module, name, side_effect=replacement))
                for alias, value in list(vars(impl).items()):
                    if value is original:
                        self.patchers.append(
                            patch.object(impl, alias, side_effect=replacement))
        for item in self.patchers:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self.patchers):
            item.stop()
        return False


def _guard_factory(label, name, original):
    def guard(*values, **options):
        raise PrematureEvaluation(name)

    return guard


ROLE_PATHS = (
    "input",
    "state.pending_kv_bits", "state.pending_score_bits", "state.main_packed",
    "state.main_scales", "state.index_packed", "state.index_scales",
    "state.swa_bf16",
    "params.compressor.wkv_weight_bf16",
    "params.compressor.wgate_weight_bf16",
    "params.compressor.norm_weight_bf16",
    "params.compressed_kv.wk_weight_bf16",
    "params.compressed_kv.k_norm_weight_bf16",
    "params.attention.q_norm_weight_bf16",
    "params.attention.kv_norm_weight_bf16",
    "params.attention.indexer.weights_proj_bf16",
    "params.attention.sink_bits",
    "params.attention.wq_a.w_codes", "params.attention.wq_a.scale_b",
    "params.attention.wq_b.w_codes", "params.attention.wq_b.scale_b",
    "params.attention.wkv.w_codes", "params.attention.wkv.scale_b",
    "params.attention.wo_b.w_codes", "params.attention.wo_b.scale_b",
    "params.attention.wo_a.weight_bf16",
    "params.attention.indexer.wq_b.w_codes",
    "params.attention.indexer.wq_b.scale_b",
)


def get_role(inputs, state, configuration, role):
    if role == "input":
        return inputs
    parts = role.split(".")
    if parts[0] == "state":
        return getattr(state, parts[1])
    if parts[0] == "params":
        owner = getattr(configuration, parts[1])
        for name in parts[2:]:
            owner = getattr(owner, name)
        return owner
    raise AssertionError(f"unknown role {role!r}")


def replace_role(inputs, state, configuration, role, value):
    if role == "input":
        return value, state, configuration
    parts = role.split(".")
    if parts[0] == "state":
        return inputs, dataclasses.replace(state, **{parts[1]: value}), configuration
    if parts[0] == "params":
        def replaced(owner, path):
            name, *remaining = path
            nested = replaced(getattr(owner, name), remaining) if remaining else value
            return dataclasses.replace(owner, **{name: nested})

        return inputs, state, replaced(configuration, parts[1:])
    raise AssertionError(f"unknown role {role!r}")


class PrecheckTests(unittest.TestCase):
    def call_disabled(self, inputs, position, state, configuration, error,
                      **options):
        with ComponentPatches(_guard_factory):
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        run(inputs, position, runtime_state(state),
                            configuration, observe=observe, **options)

    def test_types_lengths_phases_and_positions_precede_numeric(self):
        base = synthetic_state(3)
        good = params()
        inputs = input_token(3)
        two_d = memoryview(bytearray(2 * SHAPE[0])).cast("H", shape=(SHAPE[0], 1))
        cases = (
            ("input-type", object(), 3, base, good, TypeError),
            ("input-2d", two_d, 3, base, good, TypeError),
            ("input-length", inputs[:-1], 3, base, good, ValueError),
            ("input-bool", inputs[:-1] + (True,), 3, base, good, TypeError),
            ("input-nonfinite", inputs[:-1] + (INF16,), 3, base, good,
             ValueError),
            ("input-encoding", inputs[:-1] + (0x10000,), 3, base, good,
             ValueError),
            ("state-type", inputs, 3, object(), good, TypeError),
            ("params-type", inputs, 3, base, object(), TypeError),
            ("position-bool", inputs, True, base, good, TypeError),
            ("position-float", inputs, 3.0, base, good, TypeError),
            ("position-negative", inputs, -1, base, good, ValueError),
            ("position-context", inputs, CONTEXT, base, good, ValueError),
            ("position-mismatch", inputs, 4, base, good, ValueError),
            ("next-position-bool", inputs, 3,
             dataclasses.replace(base, next_position=True), good, TypeError),
            ("next-position-range", inputs, 3,
             dataclasses.replace(base, next_position=CONTEXT + 1), good,
             ValueError),
            ("pending-kv-length", inputs, 3,
             dataclasses.replace(base, pending_kv_bits=base.pending_kv_bits[:-1]),
             good, ValueError),
            ("pending-kv-bool", inputs, 3,
             dataclasses.replace(base, pending_kv_bits=(
                 True,) + base.pending_kv_bits[1:]), good, TypeError),
            ("pending-kv-nonfinite", inputs, 3,
             dataclasses.replace(base, pending_kv_bits=(
                 INF32,) + base.pending_kv_bits[1:]), good, ValueError),
            ("pending-score-bool", inputs, 3,
             dataclasses.replace(base, pending_score_bits=(
                 True,) + base.pending_score_bits[1:]), good, TypeError),
            ("pending-score-nan", inputs, 3,
             dataclasses.replace(base, pending_score_bits=(
                 0x7FC00001,) + base.pending_score_bits[1:]), good, ValueError),
            ("main-packed-length", inputs, 3,
             dataclasses.replace(base, main_packed=base.main_packed[:-1]),
             good, ValueError),
            ("main-scales-zero", inputs, 3,
             dataclasses.replace(base, main_scales=(
                 0,) + base.main_scales[1:]), good, ValueError),
            ("main-scales-nan", inputs, 3,
             dataclasses.replace(base, main_scales=(
                 0x7F,) + base.main_scales[1:]), good, ValueError),
            ("main-scales-sign-zero", inputs, 3,
             dataclasses.replace(base, main_scales=(
                 0x80,) + base.main_scales[1:]), good, ValueError),
            ("index-packed-length", inputs, 3,
             dataclasses.replace(base, index_packed=base.index_packed[:-1]),
             good, ValueError),
            ("index-scales-nan", inputs, 3,
             dataclasses.replace(base, index_scales=(
                 0xFF,) + base.index_scales[1:]), good, ValueError),
            ("swa-length", inputs, 3,
             dataclasses.replace(base, swa_bf16=base.swa_bf16[:-1]), good,
             ValueError),
            ("swa-nonfinite", inputs, 3,
             dataclasses.replace(base, swa_bf16=(
                 INF16,) + base.swa_bf16[1:]), good, ValueError),
            ("shape-length", inputs, 3, base, good, ValueError,
             {"shape": SHAPE[:-1]}),
            ("shape-bool", inputs, 3, base, good, TypeError,
             {"shape": (True,) + SHAPE[1:]}),
            ("shape-zero", inputs, 3, base, good, ValueError,
             {"shape": (SHAPE[0], SHAPE[1], 0) + SHAPE[3:]}),
            ("shape-head-dim", inputs, 3, base, good, ValueError,
             {"shape": (SHAPE[0], SHAPE[1], SHAPE[2], 32) + SHAPE[4:]}),
            ("shape-index-dim", inputs, 3, base, good, ValueError,
             {"shape": SHAPE[:-1] + (32,)}),
            ("max-precision-bool", inputs, 3, base, good, TypeError,
             {"max_precision": True}),
            ("max-precision-zero", inputs, 3, base, good, ValueError,
             {"max_precision": 0}),
            ("max-precision-high", inputs, 3, base, good, ValueError,
             {"max_precision": 12289}),
        )
        for entry in cases:
            label, values, position, state, configuration, error = entry[:6]
            options = entry[6] if len(entry) > 6 else {}
            with self.subTest(case=label):
                self.call_disabled(values, position, state, configuration,
                                   error, **options)
        for observe in (None, 1, "yes"):
            with self.subTest(observe=observe):
                with self.assertRaises(TypeError):
                    impl._evaluate(inputs, 3, runtime_state(base), good,
                                   observe=observe, shape=SHAPE)

    def test_even_phase_still_validates_late_parameters(self):
        base = synthetic_state(4)
        good = params()
        variants = (
            (dataclasses.replace(
                good, compressed_kv=dataclasses.replace(
                    good.compressed_kv,
                    wk_weight_bf16=good.compressed_kv.wk_weight_bf16[:-1])),
             ValueError),
            (dataclasses.replace(
                good, compressed_kv=dataclasses.replace(
                    good.compressed_kv,
                    wk_weight_bf16=good.compressed_kv.wk_weight_bf16[:-1]
                    + (INF16,))), ValueError),
            (dataclasses.replace(
                good, attention=dataclasses.replace(
                    good.attention, wo_a=dataclasses.replace(
                        good.attention.wo_a,
                        weight_bf16=good.attention.wo_a.weight_bf16[:-1]
                        + (INF16,)))), ValueError),
            (dataclasses.replace(
                good, attention=dataclasses.replace(
                    good.attention, wo_b=dataclasses.replace(
                        good.attention.wo_b,
                        w_codes=good.attention.wo_b.w_codes[:-1] + (0x7F,)))),
             ValueError),
            (dataclasses.replace(
                good, attention=dataclasses.replace(
                    good.attention, indexer=dataclasses.replace(
                        good.attention.indexer,
                        weights_proj_bf16=(
                            good.attention.indexer.weights_proj_bf16[:-1]
                            + (INF16,))))), ValueError),
            (dataclasses.replace(
                good, attention=dataclasses.replace(
                    good.attention,
                    sink_bits=good.attention.sink_bits[:-1] + (INF32,))),
             ValueError),
        )
        for configuration, error in variants:
            with self.subTest(error=error):
                self.call_disabled(input_token(4), 4, base, configuration,
                                   error)

    def test_even_step_does_not_execute_the_dual_path_stage(self):
        base = synthetic_state(4)

        def factory(label, name, original):
            if label != "compressed_kv":
                return None

            def unexpected(*values, **options):
                raise AssertionError("dual-path stage ran on an even step")

            return unexpected

        with ComponentPatches(factory):
            for observe in (False, True):
                actual = run(input_token(4), 4, runtime_state(base),
                             params(), observe=observe)
                wanted = expected.expected_step(
                    input_token(4), 4, base, params(), shape=SHAPE,
                    observe=observe)
                (assert_trace if observe else assert_output)(
                    self, actual, wanted)

    def test_metadata_union_precedes_any_payload_read(self):
        base = synthetic_state(3)
        good = params()
        inputs = input_token(3)
        for role in ROLE_PATHS:
            source = get_role(inputs, base, good, role)
            variant = replace_role(inputs, base, good, role,
                                   ExplodingPayload(len(source)))
            other = ("state.main_scales" if role != "state.main_scales"
                     else "state.index_scales")
            other_values = get_role(*variant, other)
            variant = replace_role(*variant, other, other_values[:-1])
            with self.subTest(role=role):
                with self.assertRaises((ValueError, TypeError)):
                    run(variant[0], 3, runtime_state(variant[1]), variant[2])
        variant = replace_role(inputs, base, good, "input",
                               ExplodingPayload(len(inputs)))
        with self.assertRaises(ValueError):
            run(variant[0], -1, runtime_state(variant[1]), variant[2])

    def test_each_payload_is_snapshotted_once(self):
        _, baseline_actual, baseline = case(3)
        base = synthetic_state(3)
        good = params()
        inputs = input_token(3)
        for role in ROLE_PATHS:
            source = OnePassPayload(get_role(inputs, base, good, role))
            variant = replace_role(inputs, base, good, role, source)
            with self.subTest(role=role):
                actual = run(variant[0], 3, runtime_state(variant[1]),
                             variant[2], observe=True)
                assert_trace(self, actual, baseline)
                self.assertEqual(source.reads, len(source))

    def test_complete_snapshots_survive_source_mutation(self):
        base = synthetic_state(3)
        _, _, baseline = case(3)
        inputs, configuration = input_token(3), params()
        sources = [list(get_role(inputs, base, configuration, role))
                   for role in ROLE_PATHS]
        variant_inputs, variant_state, variant_config = inputs, base, configuration
        for role, source in zip(ROLE_PATHS, sources):
            variant_inputs, variant_state, variant_config = replace_role(
                variant_inputs, variant_state, variant_config, role, source)
        fired = [False]

        def factory(label, name, original):
            if label != "compressor":
                return None

            def mutate_then_run(*values, **options):
                if not fired[0]:
                    fired[0] = True
                    for source in sources:
                        source[:] = [0] * len(source)
                return original(*values, **options)

            return mutate_then_run

        with ComponentPatches(factory):
            actual = run(variant_inputs, 3, runtime_state(variant_state),
                         variant_config, observe=True)
        self.assertTrue(fired[0])
        assert_trace(self, actual, baseline)

    def test_descriptors_are_passive_and_resnapshotted(self):
        base = synthetic_state(3)
        codes = list(params().attention.wq_a.w_codes)
        variant = dataclasses.replace(
            params(), attention=dataclasses.replace(
                params().attention, wq_a=dataclasses.replace(
                    params().attention.wq_a, w_codes=codes)))
        first = run(input_token(3), 3, runtime_state(base), variant, observe=True)
        wanted = case(3)[2]
        assert_trace(self, first, wanted)
        codes[-1] = 0x7F
        with self.assertRaises(ValueError):
            run(input_token(3), 3, runtime_state(base), variant)
        codes[-1] = params().attention.wq_a.w_codes[-1]
        second = run(input_token(3), 3, runtime_state(base), variant, observe=True)
        assert_trace(self, second, wanted)


def _attention_output(hidden, current):
    return attention_impl.CompressedAttentionOutput(tuple(hidden), tuple(current))


def _attention_trace(position, shape, hidden, current, selected=()):
    _, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    local_rows = min(position, WINDOW - 1)
    rows = (position + 1) // RATIO
    chosen = tuple(selected) if selected else tuple(
        range(min(TOPK, rows)))
    source_rows = local_rows + 1
    slots = 1 if position == 0 else WINDOW
    output = _attention_output(hidden, current)
    return attention_impl.CompressedAttentionTrace(
        output,
        (0x3F80,) * q_rank,
        (0x3F80,) * (heads * head_dim),
        (0x3F80,) * head_dim,
        (0x3F80,) * (heads * head_dim),
        (0x3F80,) * head_dim,
        (0x38,) * head_dim,
        (0x7F,) * (head_dim // 32),
        chosen,
        (0x3F80,) * ((source_rows + len(chosen)) * head_dim),
        tuple(range(slots + len(chosen))),
        (0x3F80,) * (heads * head_dim),
        (0x3F80,) * (heads * head_dim),
    )


class RuntimeTests(unittest.TestCase):
    def test_generated_nonfinite_latent_fails_the_step(self):
        base = synthetic_state(1)
        for observe in (False, True):
            with self.subTest(observe=observe):
                def factory(label, name, original):
                    if label != "compressor":
                        return None

                    def nonfinite(*values, **options):
                        state = compressor_impl.CompressorState(
                            2, (0,) * SHAPE[3], (0,) * SHAPE[3])
                        return compressor_impl.CompressorOutput(
                            state, (INF16,) * SHAPE[3])

                    return nonfinite

                with ComponentPatches(factory), \
                        patch.object(impl, "CompressedAttentionRuntimeOutput",
                                     side_effect=PartialResultPublished("output")), \
                        patch.object(impl, "CompressedAttentionRuntimeTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError):
                        run(input_token(1), 1, runtime_state(base), params(),
                            observe=observe)

    def test_downstream_failure_does_not_publish_and_retry_matches(self):
        base = synthetic_state(3)
        state = runtime_state(base)
        before_position = state.next_position
        before = tuple(tuple(getattr(state, name))
                       for name in expected.STATE_FIELDS[1:])
        _, baseline_actual, baseline = case(3)
        fired = [False]

        def factory(label, name, original):
            if label != "attention":
                return None

            def fail_once(*values, **options):
                if not fired[0]:
                    fired[0] = True
                    raise ValueError("downstream failure")
                return original(*values, **options)

            return fail_once

        with ComponentPatches(factory), \
                patch.object(impl, "CompressedAttentionRuntimeOutput",
                             side_effect=PartialResultPublished("output")), \
                patch.object(impl, "CompressedAttentionRuntimeTrace",
                             side_effect=PartialResultPublished("trace")):
            with self.assertRaises(ValueError):
                run(input_token(3), 3, state, params(), observe=True)
        self.assertTrue(fired[0])
        self.assertEqual(state.next_position, before_position)
        self.assertEqual(
            tuple(tuple(getattr(state, name))
                  for name in expected.STATE_FIELDS[1:]),
            before)
        retry = run(input_token(3), 3, state, params(), observe=True)
        assert_trace(self, retry, baseline)

    def test_certification_exhaustion_propagates_without_publication(self):
        base = synthetic_state(3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                def factory(label, name, original):
                    def exhausted(*values, **options):
                        raise ArithmeticError("exhausted")

                    return exhausted

                with ComponentPatches(factory), \
                        patch.object(impl, "CompressedAttentionRuntimeOutput",
                                     side_effect=PartialResultPublished("output")), \
                        patch.object(impl, "CompressedAttentionRuntimeTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ArithmeticError):
                        run(input_token(3), 3, runtime_state(base), params(),
                            observe=observe)
        with self.assertRaises(ValueError):
            run(input_token(3), 3, runtime_state(base), params(),
                max_precision=1)


class _ScriptedProbe:
    """Script the accepted component cores while keeping the runtime seams."""

    def __init__(self, position, shape):
        self.position = position
        self.shape = shape
        hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
            shape)
        self.hidden, self.q_rank = hidden, q_rank
        self.heads, self.head_dim = heads, head_dim
        self.index_dim = index_dim
        self.calls = {"compressor": 0, "compressed_kv": 0, "attention": 0}
        self.attention_history = None
        self.attention_params = None
        self.attention_shape = None
        self.next_pending = tuple(
            0x3F800000 + index for index in range(head_dim))
        self.next_score = tuple(
            0xBF000000 - index for index in range(head_dim))
        self.latent = (0x3F80,) * head_dim
        self.main_packed = (0x11,) * (head_dim // 2)
        self.main_scales = (120,) * (head_dim // 16)
        self.index_packed = (0x22,) * (index_dim // 2)
        self.index_scales = (127,) * (index_dim // 32)
        self.hidden_out = (0x3F71,) * hidden
        self.current = (0x3E81,) * head_dim

    def factory(self, label, name, original):
        method = getattr(self, label, None)
        if method is not None:
            return method
        return None

    def compressor(self, *values, **options):
        self.calls["compressor"] += 1
        if self.position % RATIO:
            state = compressor_impl.CompressorState(
                self.position + 1, (0,) * self.head_dim,
                (0,) * self.head_dim)
            return compressor_impl.CompressorOutput(state, self.latent)
        state = compressor_impl.CompressorState(
            self.position + 1, self.next_pending, self.next_score)
        return compressor_impl.CompressorOutput(state, None)

    def compressed_kv(self, *values, **options):
        self.calls["compressed_kv"] += 1
        return kv_impl.CompressedKvOutput(
            kv_impl.CompressedKvLocation(
                self.position - 1, self.position // RATIO),
            self.main_packed, self.main_scales,
            self.index_packed, self.index_scales,
        )

    def attention(self, *values, **options):
        self.calls["attention"] += 1
        for value in values:
            if hasattr(value, "swa_bf16") and hasattr(value, "index"):
                self.attention_history = value
            if hasattr(value, "wq_a") and hasattr(value, "indexer"):
                self.attention_params = value
        self.attention_shape = options.get("shape")
        if options.get("observe"):
            return _attention_trace(
                self.position, self.shape, self.hidden_out, self.current)
        return _attention_output(self.hidden_out, self.current)


class ScriptedWiringTests(unittest.TestCase):
    def _invoke(self, position, observe):
        base = synthetic_state(position)
        probe = _ScriptedProbe(position, SHAPE)
        with ComponentPatches(probe.factory):
            result = run(input_token(position), position, runtime_state(base),
                         params(), shape=SHAPE, observe=observe)
        return base, result, probe

    def test_phase_wiring_and_commit(self):
        head_dim, index_dim = SHAPE[3], SHAPE[7]
        for position, dual in ((1, True), (2, False)):
            with self.subTest(position=position):
                base, result, probe = self._invoke(position, observe=False)
                self.assertEqual(probe.calls["compressor"], 1)
                self.assertEqual(probe.calls["compressed_kv"], 1 if dual else 0)
                self.assertEqual(probe.calls["attention"], 1)
                self.assertEqual(probe.attention_shape, SHAPE)
                self.assertIsInstance(
                    probe.attention_params,
                    attention_impl.CompressedAttentionParams)
                self.assertIsNotNone(probe.attention_history)
                local_rows = min(position, WINDOW - 1)
                rows = (position + 1) // RATIO
                self.assertEqual(
                    len(probe.attention_history.swa_bf16),
                    local_rows * head_dim)
                self.assertEqual(
                    len(probe.attention_history.main_packed),
                    rows * head_dim // 2)
                self.assertEqual(
                    len(probe.attention_history.index.packed),
                    rows * index_dim // 2)
                self.assertEqual(result.hidden_bf16, probe.hidden_out)
                self.assertEqual(result.current_kv_bf16, probe.current)
                committed = result.state
                self.assertEqual(committed.next_position, position + 1)
                if dual:
                    self.assertEqual(
                        committed.main_packed,
                        base.main_packed + probe.main_packed)
                    self.assertEqual(
                        committed.index_packed,
                        base.index_packed + probe.index_packed)
                    self.assertEqual(
                        committed.pending_kv_bits, (0,) * head_dim)
                    self.assertEqual(
                        committed.swa_bf16,
                        base.swa_bf16 + probe.current)
                else:
                    self.assertEqual(committed.main_packed, base.main_packed)
                    self.assertEqual(committed.index_packed, base.index_packed)
                    self.assertEqual(committed.pending_kv_bits,
                                     probe.next_pending)
                    self.assertEqual(
                        committed.swa_bf16, base.swa_bf16 + probe.current)

    def test_trace_uses_the_same_scripted_attention_result(self):
        base, result, probe = self._invoke(1, observe=True)
        self.assertEqual(result.output.hidden_bf16, probe.hidden_out)
        self.assertEqual(result.output.current_kv_bf16, probe.current)
        self.assertEqual(result.latent_bf16, probe.latent)
        self.assertEqual(result.selected,
                         tuple(range(min(TOPK, (1 + 1) // RATIO))))
        self.assertEqual(probe.calls["attention"], 1)
        self.assertEqual(probe.calls["compressed_kv"], 1)


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._WINDOW, WINDOW)
        self.assertEqual(impl.attention._TOPK, TOPK)
        self.assertEqual(impl._RATIO, RATIO)
        self.assertEqual(impl._CONTEXT, CONTEXT)
        self.assertEqual(
            inspect.signature(impl._evaluate).parameters["shape"].default,
            MODEL_SHAPE)

    def test_public_wrappers_route_to_the_model_shape(self):
        sentinel = object()
        arguments = tuple(object() for _ in range(4))
        for entry, observe in (
                (impl.compressed_attention_step, False),
                (impl.trace_compressed_attention_step, True)):
            with patch.object(impl, "_evaluate",
                              return_value=sentinel) as core:
                self.assertIs(entry(*arguments), sentinel)
                self.assertEqual(core.call_args.args, arguments)
                self.assertEqual(core.call_args.kwargs["observe"], observe)
                self.assertEqual(core.call_args.kwargs["shape"], MODEL_SHAPE)

    def test_full_shape_routing_is_not_dense_numerics(self):
        sentinel = object()
        arguments = tuple(object() for _ in range(4))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.compressed_attention_step(*arguments), sentinel)
        self.assertEqual(core.call_args.kwargs["shape"], MODEL_SHAPE)
        self.assertIs(core.call_args.kwargs["observe"], False)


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
            or "compressed_attention_runtime" in module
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
        base = synthetic_state(1)
        inputs = input_token(1)
        configuration = params()
        _, reference_actual, reference = case(1)
        rejected = dataclasses.replace(
            synthetic_state(4), main_scales=(0x7F,) + (118,) * (SHAPE[3] // 16 - 1))

        def runtime_factory(label, name, original):
            if label != "attention":
                return None

            def failed(*values, **options):
                raise ValueError("injected attention runtime failure")

            return failed

        def exhaust_factory(label, name, original):
            def exhausted(*values, **options):
                raise ArithmeticError("exhausted")

            return exhausted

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
                            setting.mxcsr = 0x1F80 | rounding | denormals | sticky
                            setting.control = ((setting.control & ~0xC00)
                                               | ((rounding >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | sticky
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((*detail, "set failed"))
                                continue
                            before = self.Fenv()
                            library.fegetenv(ctypes.byref(before))
                            decimal_before = self.decimal_state(context)
                            try:
                                ordinary = run(inputs, 1, runtime_state(base),
                                               configuration)
                                traced = run(inputs, 1, runtime_state(base),
                                             configuration, observe=True)
                                with self.assertRaises(ValueError):
                                    run(input_token(4), 4,
                                        runtime_state(rejected), configuration)
                                with ComponentPatches(runtime_factory):
                                    with self.assertRaises(ValueError):
                                        run(inputs, 1, runtime_state(base),
                                            configuration)
                                with ComponentPatches(exhaust_factory):
                                    with self.assertRaises(ArithmeticError):
                                        run(inputs, 1, runtime_state(base),
                                            configuration)
                                outcome = ("ok", ordinary, traced)
                            except Exception as error:  # noqa: BLE001
                                outcome = ("error", type(error).__name__, None)
                            after = self.Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if (after.mxcsr & ~0x3F, after.control) != \
                                    (before.mxcsr & ~0x3F, before.control):
                                failures.append((*detail, "control changed"))
                            if (after.mxcsr & sticky) != sticky or \
                                    (after.status & sticky) != sticky:
                                failures.append((*detail, "sticky cleared"))
                            if self.decimal_state(context) != decimal_before:
                                failures.append((*detail, "Decimal changed"))
                            if outcome[0] != "ok":
                                failures.append((*detail, outcome))
                            else:
                                try:
                                    assert_output(self, outcome[1], reference)
                                    assert_trace(self, outcome[2], reference)
                                except AssertionError as assertion:
                                    failures.append((*detail, str(assertion)))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))

    def test_daz_and_ftz_do_not_change_the_result(self):
        base = synthetic_state(1)
        inputs = input_token(1)
        configuration = params()
        _, reference_actual, reference = case(1)
        reference_fields = tuple(getattr(reference_actual, name)
                                 for name in expected.TRACE_FIELDS)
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
                traced = run(inputs, 1, runtime_state(base), configuration,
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
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(
            ["--suite", "combination", "--case", "__p0053_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)

    def test_json_summary_is_emitted_after_the_marker(self):
        code, output, _ = self.invoke(
            ["--suite", "contract", "--case", "test_model_constants", "--json"])
        self.assertEqual(code, 0)
        line = next(item for item in output.splitlines()
                    if item.startswith(f"{MARKER}_SUMMARY "))
        summary = json.loads(line[len(f"{MARKER}_SUMMARY "):])
        self.assertEqual(summary["cases"], 1)
        self.assertTrue(summary["success"])


SUITES = {
    "all": (CombinationTests, WiringFaultTests, PrecheckTests, RuntimeTests,
            ScriptedWiringTests, PublicRoutingTests, EnvironmentTests,
            HarnessTests),
    "combination": (CombinationTests, WiringFaultTests, ScriptedWiringTests),
    "contract": (PrecheckTests, RuntimeTests, PublicRoutingTests, HarnessTests),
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
        description="P0053 compressed-attention runtime acceptance")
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
                    self.skipTest("P0053 skip control")
                raise RuntimeError("P0053 error control")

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
