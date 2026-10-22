#!/usr/bin/env python3
"""P0042 directed Python SWA composition acceptance.

Numeric truth comes only from tests/attn/swa_attention_expected.py, which
recombines the already accepted independent oracles (activation quantization,
FP8 dot, RMSNorm, RoPE, sparse attention, grouped BF16) and an independent
Fraction write-back.  The composition under test never supplies its own truth.

Scope and classification:
    * Combination numerics run at small private shapes only; the window W stays
      at the model's 128 slots and rope_dim at 64.  They are not full-model
      dense numerical evidence.
    * The public full-model entries are exercised by two clearly labelled
      controlled probes: a real-dimension wiring probe (components scripted,
      real unpatched _MODEL_SHAPE) and a wrapper-same-core probe (public
      entries routed through a patched small shape).  Neither allocates dense
      model weights nor claims full-shape numeric acceptance.
    * The environment suite checks the Python-side promises only (masked
      exceptions, control bits unchanged, existing sticky not cleared, caller
      Decimal context isolated).  The complete-MXCSR production promise is a
      separate obligation and is not claimed here.

Entry points:
    python3 tests/attn/test_swa_attention.py
    python3 tests/attn/test_swa_attention.py --suite combination
    python3 tests/attn/test_swa_attention.py --suite contract
    python3 tests/attn/test_swa_attention.py --suite environment
    python3 tests/attn/test_swa_attention.py --case <name substring>
"""

import argparse
import contextlib
import ctypes
import dataclasses
import decimal
import io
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

import swa_attention_expected as expected  # noqa: E402
from ref import swa_attention as impl  # noqa: E402

MARKER = "P0042_SWA_ATTENTION_CASES"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
TINY = (32, 32, 1, 64, 1, 32)
PAIR = (32, 32, 2, 64, 2, 16)
INF16 = 0x7F80
NAN16 = 0x7FC1
NAN32 = 0x7FC00001
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))

INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)] for index in range(length))


def history_sequence(rows, head_dim):
    """Chronological history rows; the per-row offset keeps neighbours distinct."""
    return tuple(
        INPUT_ANCHORS[(channel + 7 + row * 5) % len(INPUT_ANCHORS)]
        for row in range(rows) for channel in range(head_dim)
    )


def matrix(n, k, seed, scale_base=0x7A):
    weights = tuple(
        VALID_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for col in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return impl.FP8Matrix(n, k, weights, scales)


def grouped(groups, rows, width, seed=0):
    weights = tuple(
        GROUP_ANCHORS[(group * 7 + row * 5 + col * 3 + col // 9 + seed)
                      % len(GROUP_ANCHORS)]
        for group in range(groups) for row in range(rows) for col in range(width)
    )
    return impl.Bf16GroupedMatrix(groups, rows, width, weights)


def standard_args(shape, position, *, input_bits=None, wkv=None, kv_norm=None):
    """One small deterministic fixture with position-consistent history length."""
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    rows = min(position, impl._WINDOW - 1)
    # wq_b carries a small scale base so softmax scores stay in a healthy
    # non-saturating range: the wide default spread drives every non-maximal
    # exp weight to zero and hides window/order/padding wiring faults.
    return (
        sequence(hidden, INPUT_ANCHORS) if input_bits is None else tuple(input_bits),
        position,
        history_sequence(rows, head_dim),
        matrix(q_rank, hidden, 1),
        sequence(q_rank, NORM_ANCHORS, 2),
        matrix(heads * head_dim, q_rank, 2, scale_base=0x74),
        matrix(head_dim, hidden, 7) if wkv is None else wkv,
        sequence(head_dim, NORM_ANCHORS, 7) if kv_norm is None else tuple(kv_norm),
        grouped(groups, o_rank, heads * head_dim // groups, 2),
        matrix(hidden, groups * o_rank, 3),
        sequence(heads, SINK_ANCHORS),
    )


def max_writeback_args():
    """All-real fixture whose quantize->dequantize write-back reaches BF16 Inf.

    The input holds a single 1.0; wkv maps it to exactly (1.0, 0, ...); the kv
    norm weight 0x7DFF scales the unit-normalized channel to the max finite
    BF16 0x7F7F; base RoPE at position 0 preserves that channel; and the real
    act_quant -> dequantize_swa roundtrip of 0x7F7F lands on 2**128 -> Inf,
    which the sparse-attention seam must reject.
    """
    hidden, q_rank, heads, head_dim, groups, o_rank = TINY
    crafted_wkv = impl.FP8Matrix(
        head_dim, hidden,
        tuple(56 if index == 0 else 0 for index in range(head_dim * hidden)),
        (0x7F,) * ((head_dim // 32) * (hidden // 32)),
    )
    crafted_norm = ((251 << 7) | 127,) + tuple(
        NORM_ANCHORS[index % len(NORM_ANCHORS)] for index in range(head_dim - 1)
    )
    return standard_args(
        TINY, 0,
        input_bits=tuple(0x3F80 if index == 0 else 0 for index in range(hidden)),
        wkv=crafted_wkv, kv_norm=crafted_norm,
    )


_BASELINES = {}


def baseline(shape, position):
    """Cached immutable fixture plus its independent expected boundaries."""
    key = (shape, position)
    if key not in _BASELINES:
        args = standard_args(shape, position)
        _BASELINES[key] = (args, expected.stages(*args, shape=shape))
    return _BASELINES[key]


def assert_output(test, result, wanted):
    test.assertIsInstance(result, impl.SwaAttentionOutput)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(result)),
        ("hidden_bf16", "current_kv_bf16"),
    )
    test.assertIs(type(result.hidden_bf16), tuple)
    test.assertIs(type(result.current_kv_bf16), tuple)
    test.assertEqual(result.hidden_bf16, wanted["hidden_bf16"])
    test.assertEqual(result.current_kv_bf16, wanted["current_kv_bf16"])


def assert_trace(test, trace, wanted):
    test.assertIsInstance(trace, impl.SwaAttentionTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(trace)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(trace), "__dataclass_params__").frozen)
    assert_output(test, trace.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(trace, name)), tuple, name)
        test.assertEqual(getattr(trace, name), wanted[name], name)


class NumericCallBeforePrecheck(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class PayloadAccessBeforeMetadataError(AssertionError):
    pass


class ExplodingPayload(Sequence):
    """Metadata-valid length whose payload must not be read before snapshots."""

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PayloadAccessBeforeMetadataError("payload read before metadata completed")

    def __iter__(self):
        raise PayloadAccessBeforeMetadataError("payload read before metadata completed")


def with_sparse_transform(window_bits, mapped_indices):
    """Replay a completed wrong sparse wiring through the composition seam."""
    real = impl.sparse._evaluate

    def hooked(q, kv, kv_rows, indices, sink, *, shape, **kwargs):
        return real(q, tuple(window_bits), kv_rows, tuple(mapped_indices), sink,
                    shape=shape, **kwargs)

    return patch.object(impl.sparse, "_evaluate", side_effect=hooked)


def with_dequant_result(row_bits):
    """Controlled seam: the write-back returns the given row verbatim."""
    return patch.object(
        impl, "dequantize_swa",
        side_effect=lambda *values, **kwargs: SimpleNamespace(data=tuple(row_bits)),
    )


def with_rope_fault(inverse_position=None, omit_inverse=False, forward_position=None):
    """Controlled seam: wrong forward/inverse position or omitted inverse."""
    real = impl.rope._evaluate

    def hooked(position, profile, q, kv=None, *, inverse=False, observe=False,
               shape=impl.rope._MODEL_SHAPE, max_precision=12288, **kwargs):
        if inverse:
            if omit_inverse:
                return tuple(q)
            if inverse_position is not None:
                position = inverse_position
            return real(position, profile, q, inverse=True, shape=shape,
                        max_precision=max_precision, **kwargs)
        if forward_position is not None:
            position = forward_position
        return real(position, profile, q, kv, shape=shape,
                    max_precision=max_precision, **kwargs)

    return patch.object(impl.rope, "_evaluate", side_effect=hooked)


def fault_plan(label, base, head_dim):
    """One wrong-but-completing wiring: (hook factory args, expected overrides)."""
    window, indices = base["window_bf16"], base["indices"]
    rows = len(window) // head_dim
    history_rows = tuple(
        window[row * head_dim:(row + 1) * head_dim] for row in range(rows - 1)
    )
    if label == "omit-current":
        mapped = tuple(-1 if index == rows - 1 else index for index in indices)
        return ("sparse", window, mapped), {"indices_override": mapped}
    if label == "duplicate-current":
        first = indices.index(next(index for index in indices if index != -1))
        mapped = tuple(rows - 1 if slot == first else index
                       for slot, index in enumerate(indices))
        return ("sparse", window, mapped), {"indices_override": mapped}
    if label == "history-reversed":
        reversed_window = tuple(
            value for row in reversed(history_rows) for value in row
        ) + window[-head_dim:]
        return ("sparse", reversed_window, indices), {"window_override": reversed_window}
    if label == "stale-old-row":
        stale = history_rows[-1]
        return ("dequant", stale), {"current_override": stale}
    if label == "bypass-quant":
        rotated = base["rotated_kv_bf16"]
        return ("dequant", rotated), {"current_override": rotated}
    if label == "wrong-inverse-position":
        return ("rope-inverse", 1), {"inverse_position": 1}
    if label == "omit-inverse":
        return ("rope-identity",), {"omit_inverse": True}
    if label == "forward-position-zero":
        return ("rope-forward", 0), {"forward_position": 0}
    if label == "compact-padding":
        mapped = tuple(index for index in indices if index != -1)
        return ("sparse", window, mapped), {"indices_override": mapped}
    if label == "moved-padding":
        valid = [index for index in indices if index != -1]
        mapped = tuple(valid + [-1] * (len(indices) - len(valid)))
        return ("sparse", window, mapped), {"indices_override": mapped}
    raise AssertionError(f"unknown wiring fault {label!r}")


def run_wiring_fault(args, shape, plan):
    kind = plan[0]
    if kind == "sparse":
        hook = with_sparse_transform(plan[1], plan[2])
    elif kind == "dequant":
        hook = with_dequant_result(plan[1])
    elif kind == "rope-inverse":
        hook = with_rope_fault(inverse_position=plan[1])
    elif kind == "rope-identity":
        hook = with_rope_fault(omit_inverse=True)
    elif kind == "rope-forward":
        hook = with_rope_fault(forward_position=plan[1])
    else:
        raise AssertionError(kind)
    with hook:
        return impl._evaluate(*args, shape=shape, observe=True)


class CombinationTests(unittest.TestCase):
    def test_p0_single_token_matches_independent_chain(self):
        args, wanted = baseline(TINY, 0)
        ordinary = impl._evaluate(*args, shape=TINY)
        traced = impl._evaluate(*args, shape=TINY, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.output, ordinary)
        self.assertEqual(len(ordinary.hidden_bf16), TINY[0])
        self.assertEqual(len(ordinary.current_kv_bf16), TINY[3])
        self.assertEqual(traced.indices, (0,))
        self.assertEqual(traced.window_bf16, ordinary.current_kv_bf16)
        self.assertEqual(len(traced.kv_codes), TINY[3])
        self.assertEqual(len(traced.kv_scales), TINY[3] // 32)
        self.assertNotEqual(traced.output.current_kv_bf16, traced.rotated_kv_bf16)

    def test_p1_partial_window_keeps_leading_masks_and_history_row(self):
        args, wanted = baseline(TINY, 1)
        ordinary = impl._evaluate(*args, shape=TINY)
        traced = impl._evaluate(*args, shape=TINY, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.indices, (-1,) * 126 + (0, 1))
        self.assertEqual(len(traced.indices), impl._WINDOW)
        self.assertEqual(len(traced.window_bf16), 2 * TINY[3])
        self.assertEqual(traced.window_bf16[:TINY[3]], args[2])
        self.assertEqual(traced.window_bf16[TINY[3]:], traced.output.current_kv_bf16)
        self.assertNotEqual(traced.rotated_kv_bf16, traced.projected_kv_bf16)

    def test_two_heads_full_chain_across_the_block_boundary_p65(self):
        args, wanted = baseline(PAIR, 65)
        ordinary = impl._evaluate(*args, shape=PAIR)
        traced = impl._evaluate(*args, shape=PAIR, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        heads, head_dim = PAIR[2], PAIR[3]
        half = heads * head_dim // 2
        # Distinct per-head Q routing and per-head attention results.
        self.assertNotEqual(traced.projected_q_bf16[:half], traced.projected_q_bf16[half:])
        self.assertNotEqual(traced.inverse_bf16[:half], traced.inverse_bf16[half:])
        self.assertEqual(traced.indices, (-1,) * 62 + tuple(range(66)))
        self.assertEqual(len(traced.window_bf16), 66 * head_dim)
        # Cross-head wiring evidence: swapping the Q halves must change the
        # independent attention evaluation, while the implementation matches
        # the unswapped expectation.
        swapped = traced.rotated_q_bf16[half:] + traced.rotated_q_bf16[:half]
        swapped_attention = expected.expected_sparse(
            swapped, traced.window_bf16, 66, traced.indices, args[10], heads, head_dim,
        )["output_bf16"]
        self.assertNotEqual(swapped_attention, wanted["attention_bf16"])

    def test_full_window_p127_without_masks_matches_independently(self):
        args, wanted = baseline(TINY, 127)
        ordinary = impl._evaluate(*args, shape=TINY)
        traced = impl._evaluate(*args, shape=TINY, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.indices, tuple(range(impl._WINDOW)))
        self.assertEqual(len(traced.window_bf16), impl._WINDOW * TINY[3])
        self.assertEqual(traced.window_bf16[-TINY[3]:], traced.output.current_kv_bf16)
        self.assertNotEqual(traced.rotated_q_bf16, traced.projected_q_bf16)

    def test_p128_mapping_only_clamps_history_at_the_window(self):
        # Mapping evidence without a second full independent chain: the window
        # and candidates saturate exactly as at p = W - 1 while the position
        # still feeds the rotation.
        _, wanted127 = baseline(TINY, 127)
        args = standard_args(TINY, 128)
        traced = impl._evaluate(*args, shape=TINY, observe=True)
        self.assertEqual(traced.indices, tuple(range(impl._WINDOW)))
        self.assertEqual(len(traced.window_bf16), impl._WINDOW * TINY[3])
        self.assertEqual(traced.window_bf16[:impl._WINDOW * TINY[3] - TINY[3]], args[2])
        self.assertNotEqual(traced.rotated_q_bf16, wanted127["rotated_q_bf16"])
        self.assertNotEqual(traced.rotated_kv_bf16, wanted127["rotated_kv_bf16"])

    def test_position_window_and_candidate_mapping_sweep(self):
        for position in (0, 1, 2, 63, 64, 65, 126, 127, 128, 129, 200):
            with self.subTest(position=position):
                args = standard_args(TINY, position)
                traced = impl._evaluate(*args, shape=TINY, observe=True)
                rows = min(position, impl._WINDOW - 1) + 1
                self.assertEqual(traced.indices, expected.expected_indices(position))
                self.assertEqual(len(traced.window_bf16), rows * TINY[3])
                self.assertEqual(traced.window_bf16[:len(args[2])], args[2])
                self.assertEqual(
                    traced.window_bf16[rows * TINY[3] - TINY[3]:],
                    traced.output.current_kv_bf16,
                )


class WiringSensitivityTests(unittest.TestCase):
    STAGE_FIELDS = ("current_kv_bf16", "rotated_q_bf16", "rotated_kv_bf16",
                    "attention_bf16", "inverse_bf16", "hidden_bf16")

    @staticmethod
    def trace_field(trace, name):
        if name in ("hidden_bf16", "current_kv_bf16"):
            return getattr(trace.output, name)
        return getattr(trace, name)

    def prove_venue(self, shape, position, labels):
        args, base = baseline(shape, position)
        head_dim = shape[3]
        ordinary = impl._evaluate(*args, shape=shape)
        traced = impl._evaluate(*args, shape=shape, observe=True)
        assert_output(self, ordinary, base)
        assert_trace(self, traced, base)
        for label in labels:
            with self.subTest(position=position, wiring=label):
                plan, overrides = fault_plan(label, base, head_dim)
                wanted = expected.stages(*args, shape=shape, **overrides)
                faulty = run_wiring_fault(args, shape, plan)
                # A completed wrong evaluation, not an exception, is required.
                # Detection lands on the upstream stage boundaries: the final
                # FP8 output projection may legitimately quantize small faults
                # back onto the same hidden bits, so stage differences count.
                differing = [name for name in self.STAGE_FIELDS
                             if wanted[name] != base[name]]
                self.assertTrue(differing, f"{label} completed without a fault")
                self.assertTrue(any(self.trace_field(faulty, name) != base[name]
                                    for name in differing), label)
                if plan[0] == "sparse":
                    # The seam substitutes what sparse consumes; the published
                    # trace still reports the officially assembled window and
                    # candidates, so only numeric landing points are compared.
                    self.assertEqual(faulty.attention_bf16, wanted["attention_bf16"])
                    self.assertEqual(faulty.inverse_bf16, wanted["inverse_bf16"])
                    self.assertEqual(faulty.output.hidden_bf16, wanted["hidden_bf16"])
                    self.assertEqual(faulty.output.current_kv_bf16,
                                     base["current_kv_bf16"])
                    self.assertNotEqual(faulty.attention_bf16, base["attention_bf16"])
                elif plan[0] == "dequant":
                    assert_trace(self, faulty, wanted)
                    self.assertNotEqual(faulty.attention_bf16, base["attention_bf16"])
                    self.assertNotEqual(faulty.output.current_kv_bf16,
                                        base["current_kv_bf16"])
                elif plan[0] == "rope-forward":
                    assert_trace(self, faulty, wanted)
                    self.assertNotEqual(faulty.rotated_q_bf16, base["rotated_q_bf16"])
                    self.assertNotEqual(faulty.attention_bf16, base["attention_bf16"])
                else:
                    assert_trace(self, faulty, wanted)
                    self.assertEqual(faulty.attention_bf16, base["attention_bf16"])
                    self.assertNotEqual(faulty.inverse_bf16, base["inverse_bf16"])
                    self.assertEqual(faulty.output.current_kv_bf16,
                                     base["current_kv_bf16"])
        return args, base

    def test_p3_window_wirings_complete_and_differ_from_same_case_baseline(self):
        args, base = self.prove_venue(TINY, 3, (
            "omit-current", "duplicate-current",
            "stale-old-row", "bypass-quant", "wrong-inverse-position",
            "omit-inverse", "forward-position-zero",
        ))
        head_dim = TINY[3]
        rows = [base["window_bf16"][row * head_dim:(row + 1) * head_dim]
                for row in range(len(base["window_bf16"]) // head_dim)]
        self.assertTrue(all(left != right for i, left in enumerate(rows)
                            for right in rows[i + 1:]))
        self.assertNotEqual(base["current_kv_bf16"], rows[-2])
        self.assertNotEqual(base["current_kv_bf16"], base["rotated_kv_bf16"])

    def test_p65_window_and_padding_faults_use_real_evaluation_across_blocks(self):
        # Reversal is proven here: with only four valid candidates the p3
        # in-block reorder is legitimately bit-identical, while at p65 the
        # reversed rows cross the 64-slot block boundary.
        self.prove_venue(TINY, 65, ("history-reversed", "compact-padding",
                                    "moved-padding"))


class PrecheckAndSnapshotTests(unittest.TestCase):
    @staticmethod
    def numeric_guards():
        targets = (
            (impl.projection, "_evaluate"), (impl.rope, "_evaluate"),
            (impl, "act_quant"), (impl, "dequantize_swa"),
            (impl.sparse, "_evaluate"), (impl.output_projection, "_evaluate"),
        )
        return [patch.object(owner, name,
                             side_effect=NumericCallBeforePrecheck(name))
                for owner, name in targets]

    def call_disabled(self, values, error):
        guards = self.numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        impl._evaluate(*values, observe=observe, shape=TINY)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_types_positions_lengths_and_late_parameters_precede_numeric(self):
        args, _ = baseline(TINY, 1)
        (input_bits, _position, history, wq_a, q_norm, wq_b, wkv, kv_norm,
         wo_a, wo_b, sink) = args
        cases = (
            ("position-bool", (input_bits, True, history) + args[3:], TypeError),
            ("position-negative", (input_bits, -1, history) + args[3:], ValueError),
            ("position-limit", (input_bits, 1 << 20, history) + args[3:], ValueError),
            ("input-type", (object(), 1, history) + args[3:], TypeError),
            ("input-length", (input_bits[:-1], 1, history) + args[3:], ValueError),
            ("input-bool", (input_bits[:-1] + (True,), 1, history) + args[3:], TypeError),
            ("input-width", (input_bits[:-1] + (1 << 16,), 1, history) + args[3:], ValueError),
            ("input-nonfinite", (input_bits[:-1] + (INF16,), 1, history) + args[3:], ValueError),
            ("history-short", (input_bits, 1, history[:-1]) + args[3:], ValueError),
            ("history-long", (input_bits, 1, history + (0x3F80,)) + args[3:], ValueError),
            ("history-nonfinite", (input_bits, 1, history[:-1] + (NAN16,)) + args[3:], ValueError),
            ("q-norm-length", args[:4] + (q_norm[:-1],) + args[5:], ValueError),
            ("q-norm-nonfinite", args[:4] + (q_norm[:-1] + (INF16,),) + args[5:], ValueError),
            ("kv-norm-length", args[:7] + (kv_norm[:-1],) + args[8:], ValueError),
            ("sink-length", args[:10] + (sink[:-1],), ValueError),
            ("sink-nonfinite", args[:10] + (sink[:-1] + (NAN32,),), ValueError),
            ("sink-bool", args[:10] + (sink[:-1] + (True,),), TypeError),
            ("wq-a-type", args[:3] + (object(),) + args[4:], TypeError),
            ("wq-a-shape", args[:3] + (dataclasses.replace(wq_a, n=TINY[1] + 32),) + args[4:], ValueError),
            ("wq-b-shape", args[:5] + (dataclasses.replace(wq_b, n=TINY[2] * TINY[3] + 32),) + args[6:], ValueError),
            ("wkv-shape", args[:6] + (dataclasses.replace(wkv, k=TINY[0] + 32),) + args[7:], ValueError),
            ("wo-b-shape", args[:9] + (dataclasses.replace(wo_b, n=TINY[0] + 32), sink), ValueError),
            ("wo-b-late-nan-code", args[:9] + (dataclasses.replace(
                wo_b, w_codes=wo_b.w_codes[:-1] + (0x7F,)), sink), ValueError),
            ("wo-b-late-nan-scale", args[:9] + (dataclasses.replace(
                wo_b, scale_b=wo_b.scale_b[:-1] + (0xFF,)), sink), ValueError),
            ("wo-b-late-bool", args[:9] + (dataclasses.replace(
                wo_b, w_codes=wo_b.w_codes[:-1] + (True,)), sink), TypeError),
            ("wo-b-late-width", args[:9] + (dataclasses.replace(
                wo_b, scale_b=wo_b.scale_b[:-1] + (1 << 8,)), sink), ValueError),
            ("wo-a-groups", args[:8] + (dataclasses.replace(wo_a, g=TINY[4] + 1),) + args[9:], ValueError),
            ("wo-a-late-nonfinite", args[:8] + (dataclasses.replace(
                wo_a, weight_bf16=wo_a.weight_bf16[:-1] + (INF16,)),) + args[9:], ValueError),
        )
        for label, values, error in cases:
            with self.subTest(case=label):
                self.call_disabled(values, error)

    def test_private_shape_validation_precedes_numeric_work(self):
        args, _ = baseline(TINY, 1)
        cases = (
            ("short", (32, 32, 1, 64, 1), ValueError),
            ("long", (32, 32, 1, 64, 1, 32, 1), ValueError),
            ("bool-dim", (True, 32, 1, 64, 1, 32), TypeError),
            ("zero-heads", (32, 32, 0, 64, 1, 32), ValueError),
            ("narrow-head-dim", (32, 32, 1, 63, 1, 32), ValueError),
            ("group-mismatch", (32, 32, 2, 64, 3, 16), ValueError),
            ("hidden-not-multiple", (33, 32, 1, 64, 1, 32), ValueError),
            ("middle-not-multiple", (32, 32, 1, 64, 1, 33), ValueError),
            ("non-iterable", 32, TypeError),
        )
        for label, shape, error in cases:
            with self.subTest(case=label):
                guards = self.numeric_guards()
                try:
                    for guard in guards:
                        guard.start()
                    for observe in (False, True):
                        with self.subTest(observe=observe):
                            with self.assertRaises(error):
                                impl._evaluate(*args, observe=observe, shape=shape)
                finally:
                    for guard in reversed(guards):
                        guard.stop()

    def test_shape_and_metadata_precede_any_payload_access(self):
        args, _ = baseline(TINY, 1)
        wo_b = args[9]
        cases = (
            ("late-wo-b-shape",
             (ExplodingPayload(TINY[0]),) + args[1:9] +
             (dataclasses.replace(wo_b, n=TINY[0] + 32), args[10])),
            ("late-history-length",
             (ExplodingPayload(TINY[0]), 1, ()) + args[3:]),
        )
        for label, values in cases:
            with self.subTest(case=label):
                self.call_disabled(values, ValueError)

    @staticmethod
    def mutable_sources(values):
        sources = [values[0], values[2], values[4], values[7], values[10]]
        for index in (3, 5, 6, 9):
            sources.append(values[index].w_codes)
            sources.append(values[index].scale_b)
        sources.append(values[8].weight_bf16)
        return sources

    def test_complete_snapshots_survive_midflight_caller_mutation(self):
        args, wanted = baseline(TINY, 3)
        for observe in (False, True):
            with self.subTest(observe=observe):
                values = list(args)
                values[0] = list(args[0])
                values[2] = list(args[2])
                values[4] = list(args[4])
                values[7] = list(args[7])
                values[10] = list(args[10])
                for index in (3, 5, 6, 9):
                    values[index] = dataclasses.replace(
                        values[index], w_codes=list(values[index].w_codes),
                        scale_b=list(values[index].scale_b))
                values[8] = dataclasses.replace(
                    values[8], weight_bf16=list(values[8].weight_bf16))
                values = tuple(values)
                sources = self.mutable_sources(values)
                original = impl.projection._evaluate
                fired = [False]

                def mutate_then_run(*fn_args, **fn_kwargs):
                    if not fired[0]:
                        fired[0] = True
                        for source in sources:
                            source[:] = [0] * len(source)
                    return original(*fn_args, **fn_kwargs)

                with patch.object(impl.projection, "_evaluate",
                                  side_effect=mutate_then_run):
                    result = impl._evaluate(*values, observe=observe, shape=TINY)
                self.assertTrue(fired[0])
                actual = result.output if observe else result
                assert_output(self, actual, wanted)

    def test_caller_material_state_survives_success_parameter_and_runtime(self):
        def state(values):
            return tuple(tuple(source) for source in self.mutable_sources(values))

        for outcome in ("success", "parameter", "runtime"):
            with self.subTest(outcome=outcome):
                args, _ = baseline(TINY, 3)
                values = list(args)
                values[0] = list(args[0])
                values[2] = list(args[2])
                values[4] = list(args[4])
                values[7] = list(args[7])
                values[10] = list(args[10])
                for index in (3, 5, 6, 9):
                    values[index] = dataclasses.replace(
                        values[index], w_codes=list(values[index].w_codes),
                        scale_b=list(values[index].scale_b))
                values[8] = dataclasses.replace(
                    values[8], weight_bf16=list(values[8].weight_bf16))
                values = tuple(values)
                before = state(values)
                if outcome == "success":
                    impl._evaluate(*values, shape=TINY)
                elif outcome == "parameter":
                    broken = values[:9] + (dataclasses.replace(
                        values[9],
                        scale_b=tuple(values[9].scale_b[:-1]) + (0xFF,)), values[10])
                    with self.assertRaises(ValueError):
                        impl._evaluate(*broken, shape=TINY)
                else:
                    error = ArithmeticError("injected numeric failure")
                    with patch.object(impl.sparse, "_evaluate", side_effect=error):
                        with self.assertRaises(ArithmeticError) as caught:
                            impl._evaluate(*values, shape=TINY)
                    self.assertIs(caught.exception, error)
                self.assertEqual(state(values), before)

    def test_runtime_failures_publish_no_partial_result_or_trace(self):
        args, _ = baseline(TINY, 1)
        heads, head_dim = TINY[2], TINY[3]
        reachable = max_writeback_args()
        real_projection = impl.projection._evaluate
        real_sparse = impl.sparse._evaluate
        real_rope = impl.rope._evaluate

        def projection_with_infinite_q(*fn_args, **fn_kwargs):
            result = real_projection(*fn_args, **fn_kwargs)
            return SimpleNamespace(q_bf16=(INF16,) * (heads * head_dim),
                                   kv_bf16=result.kv_bf16)

        def sparse_infinite_output(*fn_args, **fn_kwargs):
            return (INF16,) * (heads * head_dim)

        def rope_infinite_inverse(position, profile, q, kv=None, *, inverse=False,
                                  **fn_kwargs):
            if inverse:
                return (INF16,) * (heads * head_dim)
            return real_rope(position, profile, q, kv, **fn_kwargs)

        def sparse_exhausts(*fn_args, **fn_kwargs):
            raise ArithmeticError("injected certification exhaustion")

        plans = (
            ("reachable-writeback-overflow", None, reachable, ValueError),
            ("projected-q-inf", patch.object(
                impl.projection, "_evaluate", side_effect=projection_with_infinite_q),
             args, ValueError),
            ("attention-inf-before-inverse", patch.object(
                impl.sparse, "_evaluate", side_effect=sparse_infinite_output),
             args, ValueError),
            ("inverse-inf-before-output-projection", patch.object(
                impl.rope, "_evaluate", side_effect=rope_infinite_inverse),
             args, ValueError),
            ("upstream-exhaustion-propagates", patch.object(
                impl.sparse, "_evaluate", side_effect=sparse_exhausts),
             args, ArithmeticError),
        )
        for label, hook, values, error in plans:
            for observe in (False, True):
                with self.subTest(boundary=label, observe=observe):
                    guards = (
                        patch.object(impl, "SwaAttentionOutput",
                                     side_effect=PartialResultPublished("output")),
                        patch.object(impl, "SwaAttentionTrace",
                                     side_effect=PartialResultPublished("trace")),
                    )
                    try:
                        for guard in guards:
                            guard.start()
                        if hook is not None:
                            hook.start()
                        with self.assertRaises(error):
                            impl._evaluate(*values, observe=observe, shape=TINY)
                    finally:
                        if hook is not None:
                            hook.stop()
                        for guard in reversed(guards):
                            guard.stop()


class RuntimeBoundaryTests(unittest.TestCase):
    def test_all_real_max_bf16_writeback_overflow_is_rejected(self):
        # Reachability, not injection: every component on the path is real.
        # The crafted materials put the max finite BF16 into the rotated KV row
        # (identity rotation at p = 0 keeps that channel); the real quantize ->
        # dequantize roundtrip of that value lands on 2**128, i.e. BF16 Inf,
        # and the real sparse-attention seam rejects the selected row.  The
        # same-call evidence below comes from transparent observers that only
        # record and re-raise; no value is replaced.
        from ref.act_quant import act_quant as real_act_quant
        from ref.dequant import Tensor, dequantize_swa as real_dequantize

        args = max_writeback_args()
        upstream = expected.expected_upstream(
            args[0], 0, args[3], args[4], args[5], args[6], args[7], shape=TINY)
        rotated_kv = upstream[3]
        self.assertEqual(rotated_kv[0], 0x7F7F)
        real_codes, real_scales = real_act_quant(rotated_kv)
        real_current = real_dequantize(
            Tensor(real_codes, (len(real_codes),)),
            Tensor(real_scales, (len(real_scales),)), output="bf16").data
        self.assertIn(0x7F80, real_current)
        self.assertEqual(real_current, expected.expected_dequant_row(
            *expected.expected_quant(rotated_kv)))

        for observe in (False, True):
            with self.subTest(observe=observe):
                observed = {}
                real_sparse = impl.sparse._evaluate
                real_quant = impl.act_quant
                real_dequant = impl.dequantize_swa

                def quant_spy(values):
                    observed["rotated_kv"] = tuple(values)
                    return real_quant(values)

                def dequant_spy(data, scales, *, output):
                    result = real_dequant(data, scales, output=output)
                    observed["writeback"] = tuple(result.data)
                    return result

                def sparse_spy(q, kv, kv_rows, indices, sink, *, shape, **kwargs):
                    head_dim = shape.head_dim
                    observed["window_rows"] = kv_rows
                    observed["window_last_row"] = tuple(
                        kv[(kv_rows - 1) * head_dim:kv_rows * head_dim])
                    try:
                        return real_sparse(q, kv, kv_rows, indices, sink,
                                           shape=shape, **kwargs)
                    except ValueError as error:
                        observed["sparse_error"] = error
                        raise

                with patch.object(impl, "act_quant", side_effect=quant_spy), \
                        patch.object(impl, "dequantize_swa",
                                     side_effect=dequant_spy), \
                        patch.object(impl.sparse, "_evaluate",
                                     side_effect=sparse_spy), \
                        patch.object(impl, "SwaAttentionOutput",
                                     side_effect=PartialResultPublished("output")), \
                        patch.object(impl, "SwaAttentionTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError) as caught:
                        impl._evaluate(*args, observe=observe, shape=TINY)
                self.assertEqual(observed["rotated_kv"][0], 0x7F7F)
                self.assertIn(0x7F80, observed["writeback"])
                self.assertEqual(observed["window_last_row"], observed["writeback"])
                self.assertEqual(observed["window_rows"], 1)
                self.assertIs(caught.exception, observed["sparse_error"])
                self.assertIn("selected KV row", str(caught.exception))

    def test_controlled_injected_overflow_only_propagates(self):
        # Controlled seam injection (patched act_quant): proves propagation and
        # the no-partial-result rule only. Reachability is proven separately
        # above with all-real components.
        args, _ = baseline(TINY, 1)
        head_dim = TINY[3]
        injected = patch.object(
            impl, "act_quant",
            side_effect=lambda values: ((0x7E,) * len(values),
                                        (248,) * (len(values) // 32)))
        for observe in (False, True):
            with self.subTest(observe=observe):
                with injected, \
                        patch.object(impl, "SwaAttentionOutput",
                                     side_effect=PartialResultPublished("output")), \
                        patch.object(impl, "SwaAttentionTrace",
                                     side_effect=PartialResultPublished("trace")):
                    with self.assertRaises(ValueError):
                        impl._evaluate(*args, observe=observe, shape=TINY)
        self.assertEqual(head_dim % 32, 0)


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual(impl._WINDOW, 128)

    def test_public_wrappers_select_the_real_model_shape_and_core(self):
        sentinel = object()
        args = tuple(object() for _ in range(11))
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.swa_attention(*args), sentinel)
            core.assert_called_once_with(
                *args, observe=False, shape=impl._MODEL_SHAPE)
            core.reset_mock()
            self.assertIs(impl.trace_swa_attention(*args), sentinel)
            core.assert_called_once_with(
                *args, observe=True, shape=impl._MODEL_SHAPE)

    def test_public_wrapper_same_core_probe_at_patched_small_shape(self):
        # Wrapper-same-core probe: the public entries run the real numeric core
        # with the model constant patched to the small fixture. This checks
        # public routing, not full-model dense numerics.
        args, wanted = baseline(TINY, 1)
        with patch.object(impl, "_MODEL_SHAPE", TINY):
            ordinary = impl.swa_attention(*args)
            traced = impl.trace_swa_attention(*args)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)

    def test_full_model_controlled_wiring_probe_with_real_dimensions(self):
        # Controlled wiring probe at the real, unpatched _MODEL_SHAPE: _prepare
        # and every expensive component are scripted so the probe observes the
        # dimension-bearing routing and result assembly only. It is not dense
        # full-shape numeric acceptance.
        hidden, q_rank, heads, head_dim, groups, o_rank = MODEL_SHAPE
        for position in (0, 200):
            rows = min(position, impl._WINDOW - 1) + 1
            with self.subTest(position=position):
                sentinels = tuple(object() for _ in range(11))
                prepared = (SimpleNamespace(name="input"), position,
                            (0x3F80,) * ((rows - 1) * head_dim),
                            SimpleNamespace(name="wq_a"),
                            SimpleNamespace(name="q_norm"),
                            SimpleNamespace(name="wq_b"),
                            SimpleNamespace(name="wkv"),
                            SimpleNamespace(name="kv_norm"),
                            SimpleNamespace(name="wo_a"),
                            SimpleNamespace(name="wo_b"),
                            (0x3F800000,) * heads)
                q_bits = (0x3F81,) * (heads * head_dim)
                kv_bits = (0x3F01,) * head_dim
                rotated_q = (0x3F61,) * (heads * head_dim)
                rotated_kv = (0x3EC1,) * head_dim
                codes = (0x38,) * head_dim
                scales = (0x7F,) * (head_dim // 32)
                current_bits = (0x3E81,) * head_dim
                attention = (0x3F41,) * (heads * head_dim)
                inverse_bits = (0x3F21,) * (heads * head_dim)
                hidden_bits = (0x3F11,) * hidden

                def prepare(*values, shape):
                    self.assertEqual(values, sentinels)
                    self.assertEqual(shape, MODEL_SHAPE)
                    return prepared

                def projection_hook(inputs, wqa, qw, wqb, wv, kw, *, observe, shape):
                    self.assertIs(inputs, prepared[0])
                    self.assertIs(wqa, prepared[3])
                    self.assertIs(qw, prepared[4])
                    self.assertIs(wqb, prepared[5])
                    self.assertIs(wv, prepared[6])
                    self.assertIs(kw, prepared[7])
                    self.assertIs(observe, False)
                    self.assertEqual(shape, (hidden, q_rank, heads, head_dim))
                    return SimpleNamespace(q_bf16=q_bits, kv_bf16=kv_bits)

                def rope_hook(pos, profile, q, kv=None, *, inverse=False,
                              observe=False, shape=None, **kwargs):
                    self.assertEqual((pos, profile), (position, "base"))
                    self.assertEqual(shape, (heads, head_dim, 64))
                    if inverse:
                        self.assertIsNone(kv)
                        self.assertEqual(tuple(q), attention)
                        return inverse_bits
                    self.assertEqual(tuple(q), q_bits)
                    self.assertEqual(tuple(kv), kv_bits)
                    return (rotated_q, rotated_kv)

                def dequant_hook(data, scale_tensor, *, output):
                    self.assertEqual(output, "bf16")
                    self.assertIsInstance(data, impl.Tensor)
                    self.assertEqual(data.shape, (head_dim,))
                    self.assertEqual(tuple(data.data), codes)
                    self.assertEqual(scale_tensor.shape, (head_dim // 32,))
                    return SimpleNamespace(data=current_bits)

                def sparse_hook(q, kv, kv_rows, indices, sink, *, shape, **kwargs):
                    self.assertEqual(
                        shape, impl.sparse._Shape(heads, head_dim, 128, 128))
                    self.assertEqual(kv_rows, rows)
                    self.assertEqual(tuple(q), rotated_q)
                    self.assertEqual(
                        tuple(kv), prepared[2] + current_bits)
                    self.assertEqual(tuple(indices), expected.expected_indices(position))
                    self.assertIs(sink, prepared[10])
                    return attention

                def output_hook(values, woa, wob, *, observe, shape):
                    self.assertEqual(tuple(values), inverse_bits)
                    self.assertIs(woa, prepared[8])
                    self.assertIs(wob, prepared[9])
                    self.assertIs(observe, False)
                    self.assertEqual(shape, (heads, head_dim, groups, o_rank, hidden))
                    return hidden_bits

                for entry, observe in ((impl.swa_attention, False),
                                       (impl.trace_swa_attention, True)):
                    with self.subTest(entry=entry.__name__):
                        with patch.object(impl, "_prepare", side_effect=prepare), \
                                patch.object(impl.projection, "_evaluate",
                                             side_effect=projection_hook), \
                                patch.object(impl.rope, "_evaluate",
                                             side_effect=rope_hook), \
                                patch.object(impl, "act_quant",
                                             side_effect=lambda values: (codes, scales)), \
                                patch.object(impl, "dequantize_swa",
                                             side_effect=dequant_hook), \
                                patch.object(impl.sparse, "_evaluate",
                                             side_effect=sparse_hook), \
                                patch.object(impl.output_projection, "_evaluate",
                                             side_effect=output_hook):
                            result = entry(*sentinels)
                        if observe:
                            self.assertEqual(result.output.hidden_bf16, hidden_bits)
                            self.assertEqual(result.output.current_kv_bf16, current_bits)
                            self.assertEqual(result.projected_q_bf16, q_bits)
                            self.assertEqual(result.projected_kv_bf16, kv_bits)
                            self.assertEqual(result.rotated_q_bf16, rotated_q)
                            self.assertEqual(result.rotated_kv_bf16, rotated_kv)
                            self.assertEqual(result.kv_codes, codes)
                            self.assertEqual(result.kv_scales, scales)
                            self.assertEqual(
                                result.window_bf16, prepared[2] + current_bits)
                            self.assertEqual(result.indices,
                                             expected.expected_indices(position))
                            self.assertEqual(result.attention_bf16, attention)
                            self.assertEqual(result.inverse_bf16, inverse_bits)
                        else:
                            self.assertEqual(result.hidden_bf16, hidden_bits)
                            self.assertEqual(result.current_kv_bf16, current_bits)

    def test_candidate_formula_contract_sweep(self):
        for position in (0, 1, 2, 63, 64, 65, 126, 127, 128, 129, 500,
                         (1 << 20) - 1):
            with self.subTest(position=position):
                self.assertEqual(impl._indices(position),
                                 expected.expected_indices(position))
        self.assertEqual(impl._indices(0), (0,))
        self.assertTrue(all(index == -1 for index in impl._indices(1)[:126]))
        self.assertEqual(impl._indices(1)[126:], (0, 1))


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    @staticmethod
    def decimal_state(context):
        return (context.prec, context.Emin, context.Emax, context.rounding,
                context.capitals, context.clamp, dict(context.traps), dict(context.flags))

    def test_rounding_denormals_sticky_and_decimal_isolation(self):
        # Python-side environment promise only: masked exceptions, control bits
        # unchanged, pre-existing sticky not cleared, caller Decimal context
        # untouched, and results independent of rounding/FTZ/DAZ (which also
        # empirically covers the float-valued dequantize_swa on the write-back:
        # its E8M0 scales are exact powers of two and its products stay out of
        # the denormal range). A complete-MXCSR promise is not made here.
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int

        success_args, wanted = baseline(TINY, 0)
        reject_args = success_args[:9] + (
            dataclasses.replace(success_args[9],
                                scale_b=success_args[9].scale_b[:-1] + (0xFF,)),
            success_args[10])
        runtime_args = max_writeback_args()
        paths = (
            ("ordinary", False, success_args, "success"),
            ("trace", True, success_args, "success"),
            ("reject", False, reject_args, "value"),
            ("runtime", False, runtime_args, "value"),
        )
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
                for rounding in (0x0000, 0x2000, 0x4000, 0x6000):
                    for denormals in (0x0000, 0x8000, 0x0040, 0x8040):
                        mode = rounding | denormals
                        for sticky in (0, 0x3F):
                            for label, observe, values, kind in paths:
                                setting = self.Fenv.from_buffer_copy(bytes(saved))
                                setting.mxcsr = 0x1F80 | mode | sticky
                                setting.control = ((setting.control & ~0xC00)
                                                   | ((mode >> 3) & 0xC00) | 0x3F)
                                setting.status = (setting.status & ~0x3F) | sticky
                                detail = (mode, sticky, label)
                                if library.fesetenv(ctypes.byref(setting)):
                                    failures.append((*detail, "set failed"))
                                    continue
                                before = self.Fenv()
                                library.fegetenv(ctypes.byref(before))
                                if (before.mxcsr, before.control,
                                        before.status & 0x3F) != (
                                        setting.mxcsr, setting.control, sticky):
                                    failures.append((*detail, "environment not installed"))
                                    continue
                                decimal_before = self.decimal_state(context)
                                try:
                                    result = impl._evaluate(
                                        *values, observe=observe, shape=TINY)
                                    outcome = ("ok", result)
                                except ValueError:
                                    outcome = ("value-error", None)
                                except Exception as error:
                                    outcome = (type(error).__name__, None)
                                after = self.Fenv()
                                library.fegetenv(ctypes.byref(after))
                                if (after.mxcsr & ~0x3F, after.control) != \
                                        (before.mxcsr & ~0x3F, before.control):
                                    failures.append((*detail, "control bits changed"))
                                if (after.mxcsr & sticky) != sticky or \
                                        (after.status & sticky) != sticky:
                                    failures.append((*detail, "existing sticky cleared"))
                                if self.decimal_state(context) != decimal_before:
                                    failures.append((*detail, "Decimal context changed"))
                                if kind == "success":
                                    if outcome[0] != "ok":
                                        failures.append((*detail,
                                                         f"success became {outcome[0]}"))
                                        continue
                                    try:
                                        if observe:
                                            assert_trace(self, outcome[1], wanted)
                                        else:
                                            assert_output(self, outcome[1], wanted)
                                    except AssertionError as error:
                                        failures.append((*detail, str(error)))
                                elif outcome[0] != "value-error":
                                    failures.append((*detail,
                                                     f"wanted {kind}, got {outcome[0]}"))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        final = self.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(final)), 0)
        self.assertEqual(bytes(final), bytes(saved))
        self.assertEqual(failures, [], repr(failures))


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_no_match_is_nonzero_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(["--suite", "combination", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)


SUITES = {
    "all": (CombinationTests, WiringSensitivityTests, PrecheckAndSnapshotTests,
            RuntimeBoundaryTests, PublicRoutingTests, EnvironmentTests,
            HarnessTests),
    "combination": (CombinationTests, WiringSensitivityTests),
    "contract": (PrecheckAndSnapshotTests, RuntimeBoundaryTests,
                 PublicRoutingTests, HarnessTests),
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
        description="P0042 SWA attention Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0042 skip control")
                raise RuntimeError("P0042 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(
            loader.loadTestsFromTestCase(case) for case in SUITES[arguments.suite])
        if arguments.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(text in test.id() for text in arguments.case)
            )
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
