#!/usr/bin/env python3
"""P0052 explicit-history Full compressed-attention reference acceptance.

Truth comes only from tests/attn/compressed_attention_expected.py, which reuses
the accepted independent component oracles and rebuilds the new seams.  Small
private shapes carry the real full-component numeric chain; the public
full-shape entry is exercised by a scripted wiring probe and by a same-core
routing probe, never by dense model-weight numerics.

Entry points:
    python3 tests/attn/test_compressed_attention.py
    python3 tests/attn/test_compressed_attention.py --suite combination
    python3 tests/attn/test_compressed_attention.py --suite contract
    python3 tests/attn/test_compressed_attention.py --suite environment
    python3 tests/attn/test_compressed_attention.py --case <name substring>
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

import compressed_attention_expected as expected  # noqa: E402
from ref import compressed_attention as impl  # noqa: E402

MARKER = "P0052_COMPRESSED_ATTENTION_CASES"
MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
WINDOW, TOPK = expected.WINDOW, expected.TOPK
INF16, INF32, NAN16 = 0x7F80, 0x7F800000, 0x7FC1
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))

INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)]
                 for index in range(length))


def local_history(rows, head_dim):
    return tuple(
        INPUT_ANCHORS[(channel + 7 + row * 5) % len(INPUT_ANCHORS)]
        for row in range(rows) for channel in range(head_dim)
    )


def matrix(n, k, seed, scale_base=0x7A):
    codes = tuple(
        VALID_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for col in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return impl.FP8Matrix(n, k, codes, scales)


def grouped(groups, rows, width, seed=0):
    weights = tuple(
        GROUP_ANCHORS[(group * 7 + row * 5 + col * 3 + col // 9 + seed)
                      % len(GROUP_ANCHORS)]
        for group in range(groups) for row in range(rows) for col in range(width)
    )
    return impl.Bf16GroupedMatrix(groups, rows, width, weights)


def params(shape=SHAPE):
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    return impl.CompressedAttentionParams(
        wq_a=matrix(q_rank, hidden, 1),
        q_norm_weight_bf16=sequence(q_rank, NORM_ANCHORS, 2),
        wq_b=matrix(heads * head_dim, q_rank, 2, scale_base=0x74),
        wkv=matrix(head_dim, hidden, 7),
        kv_norm_weight_bf16=sequence(head_dim, NORM_ANCHORS, 7),
        indexer=impl.FullIndexerParams(
            matrix(index_heads * index_dim, q_rank, 11, scale_base=0x74),
            sequence(index_heads * hidden, INPUT_ANCHORS, 3),
        ),
        wo_a=grouped(groups, o_rank, heads * head_dim // groups, 2),
        wo_b=matrix(hidden, groups * o_rank, 3),
        sink_bits=sequence(heads, SINK_ANCHORS),
    )


def mutation_params(shape=SHAPE):
    """Balanced mutation fixture: zero main Q and strong, asymmetric wo."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    zero_wq_b = impl.FP8Matrix(
        heads * head_dim, q_rank, (0,) * (heads * head_dim * q_rank),
        (127,) * ((heads * head_dim // 32) * (q_rank // 32)),
    )
    width = heads * head_dim // groups
    wo_a_weights = tuple(
        0x3F80 if group == 0 else 0xBF80
        for group in range(groups) for _row in range(o_rank)
        for _column in range(width)
    )
    return impl.CompressedAttentionParams(
        wq_a=matrix(q_rank, hidden, 1),
        q_norm_weight_bf16=sequence(q_rank, NORM_ANCHORS, 2),
        wq_b=zero_wq_b,
        wkv=matrix(head_dim, hidden, 7),
        kv_norm_weight_bf16=sequence(head_dim, NORM_ANCHORS, 7),
        indexer=impl.FullIndexerParams(
            matrix(index_heads * index_dim, q_rank, 11, scale_base=0x74),
            sequence(index_heads * hidden, INPUT_ANCHORS, 3),
        ),
        wo_a=impl.Bf16GroupedMatrix(groups, o_rank, width, wo_a_weights),
        wo_b=matrix(hidden, groups * o_rank, 5),
        sink_bits=(0x3F000000,) * heads,
    )


def history(position, *, shape=SHAPE, zero=False):
    _, _, _, head_dim, _, _, index_heads, index_dim = shape
    rows = min(position, WINDOW - 1)
    compressed = (position + 1) // expected.RATIO
    if zero:
        swa = (0,) * (rows * head_dim)
        main_packed = (0,) * (compressed * head_dim // 2)
        main_scales = (127,) * (compressed * head_dim // 16)
        index_packed = (0,) * (compressed * index_dim // 2)
        index_scales = (127,) * (compressed * index_dim // 32)
    else:
        swa = local_history(rows, head_dim)
        main_packed = tuple(
            ((row * 53 + byte * 29) ^ (byte * 11)) & 0xFF
            for row in range(compressed)
            for byte in range(head_dim // 2)
        )
        main_scales = tuple(
            118 + ((row * 3 + 1) % 5)
            for row in range(compressed)
            for _ in range(head_dim // 16)
        )
        index_packed = tuple(
            ((row * 37 + byte * 17) ^ (byte * 5)) & 0xFF
            for row in range(compressed)
            for byte in range(index_dim // 2)
        )
        index_scales = tuple(
            125 + ((row * 3 + 1) % 4)
            for row in range(compressed)
            for _ in range(index_dim // 32)
        )
    return impl.CompressedAttentionHistory(
        swa, main_packed, main_scales,
        impl.FullIndexerHistory(index_packed, index_scales),
    )


def fixture(position, *, shape=SHAPE, zero=False, mutation=False):
    hidden = shape[0]
    config = mutation_params(shape) if mutation else params(shape)
    return (sequence(hidden, INPUT_ANCHORS), position,
            history(position, shape=shape, zero=zero), config)


_BASELINES = {}


def baseline(position, *, shape=SHAPE, zero=False, mutation=False):
    key = (position, shape, zero, mutation)
    if key not in _BASELINES:
        args = fixture(position, shape=shape, zero=zero, mutation=mutation)
        _BASELINES[key] = (args, expected.expected_compressed_attention(
            *args, shape=shape))
    return _BASELINES[key]


def run(input_bf16, position, history_value, params_value, *, shape=SHAPE,
        observe=False, max_precision=12288):
    return impl._evaluate(
        input_bf16, position, history_value, params_value, observe=observe,
        shape=shape, max_precision=max_precision,
    )


def assert_output(test, actual, wanted):
    test.assertIsInstance(actual, impl.CompressedAttentionOutput)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.OUTPUT_FIELDS,
    )
    test.assertIs(type(actual.hidden_bf16), tuple)
    test.assertIs(type(actual.current_kv_bf16), tuple)
    test.assertEqual(actual.hidden_bf16, wanted["output"]["hidden_bf16"])
    test.assertEqual(actual.current_kv_bf16, wanted["output"]["current_kv_bf16"])


def assert_trace(test, actual, wanted):
    test.assertIsInstance(actual, impl.CompressedAttentionTrace)
    test.assertEqual(
        tuple(field.name for field in dataclasses.fields(actual)),
        expected.TRACE_FIELDS,
    )
    test.assertTrue(getattr(type(actual), "__dataclass_params__").frozen)
    assert_output(test, actual.output, wanted)
    for name in expected.TRACE_FIELDS[1:]:
        test.assertIs(type(getattr(actual, name)), tuple, name)
        test.assertEqual(getattr(actual, name), wanted[name], name)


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


def payload_roles(args):
    _, _, hist, cfg = args
    return (
        ("input", args[0]),
        ("swa", hist.swa_bf16),
        ("main_packed", hist.main_packed),
        ("main_scales", hist.main_scales),
        ("index_packed", hist.index.packed),
        ("index_scales", hist.index.scales),
        ("q_norm", cfg.q_norm_weight_bf16),
        ("kv_norm", cfg.kv_norm_weight_bf16),
        ("weights_proj", cfg.indexer.weights_proj_bf16),
        ("sink", cfg.sink_bits),
        ("wq_a_codes", cfg.wq_a.w_codes),
        ("wq_a_scales", cfg.wq_a.scale_b),
        ("wq_b_codes", cfg.wq_b.w_codes),
        ("wq_b_scales", cfg.wq_b.scale_b),
        ("wkv_codes", cfg.wkv.w_codes),
        ("wkv_scales", cfg.wkv.scale_b),
        ("index_wq_b_codes", cfg.indexer.wq_b.w_codes),
        ("index_wq_b_scales", cfg.indexer.wq_b.scale_b),
        ("wo_b_codes", cfg.wo_b.w_codes),
        ("wo_b_scales", cfg.wo_b.scale_b),
        ("wo_a", cfg.wo_a.weight_bf16),
    )


def replace_role(args, role, values):
    x, position, hist, cfg = args
    if role == "input":
        x = values
    elif role == "swa":
        hist = dataclasses.replace(hist, swa_bf16=values)
    elif role == "main_packed":
        hist = dataclasses.replace(hist, main_packed=values)
    elif role == "main_scales":
        hist = dataclasses.replace(hist, main_scales=values)
    elif role in ("index_packed", "index_scales"):
        attribute = "packed" if role == "index_packed" else "scales"
        index = dataclasses.replace(hist.index, **{attribute: values})
        hist = dataclasses.replace(hist, index=index)
    elif role == "q_norm":
        cfg = dataclasses.replace(cfg, q_norm_weight_bf16=values)
    elif role == "kv_norm":
        cfg = dataclasses.replace(cfg, kv_norm_weight_bf16=values)
    elif role == "weights_proj":
        cfg = dataclasses.replace(
            cfg, indexer=dataclasses.replace(cfg.indexer,
                                             weights_proj_bf16=values))
    elif role == "sink":
        cfg = dataclasses.replace(cfg, sink_bits=values)
    elif role.endswith("_codes") or role.endswith("_scales"):
        owner, kind = role.rsplit("_", 1)
        attribute = "w_codes" if kind == "codes" else "scale_b"
        if owner == "index_wq_b":
            matrix_value = dataclasses.replace(
                cfg.indexer.wq_b, **{attribute: values})
            cfg = dataclasses.replace(
                cfg, indexer=dataclasses.replace(cfg.indexer, wq_b=matrix_value))
        else:
            cfg = dataclasses.replace(
                cfg, **{owner: dataclasses.replace(
                    getattr(cfg, owner), **{attribute: values})})
    elif role == "wo_a":
        cfg = dataclasses.replace(
            cfg, wo_a=dataclasses.replace(cfg.wo_a, weight_bf16=values))
    else:
        raise AssertionError(f"unknown payload role {role!r}")
    return x, position, hist, cfg


def numeric_guards():
    targets = (
        (impl, "fp8_linear"), (impl, "rms_norm"), (impl.rope, "_evaluate"),
        (impl, "act_quant"), (impl, "dequantize_swa"), (impl, "_select_slots"),
        (impl, "dequantize_main_kv"), (impl.sparse, "_evaluate"),
        (impl.output_projection, "_evaluate"),
    )
    return [patch.object(owner, name,
                         side_effect=PrematureEvaluation(name))
            for owner, name in targets]


class CombinationTests(unittest.TestCase):
    def test_p0_empty_compressed_history_still_runs_main_attention(self):
        args, wanted = baseline(0)
        ordinary = run(*args)
        traced = run(*args, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(traced.selected, ())
        self.assertEqual(traced.indices, (0,))
        self.assertEqual(traced.candidates_bf16, traced.output.current_kv_bf16)
        self.assertEqual(len(traced.output.hidden_bf16), SHAPE[0])
        self.assertEqual(len(traced.output.current_kv_bf16), SHAPE[3])
        calls = []
        real = impl.sparse._evaluate
        with patch.object(impl.sparse, "_evaluate",
                          side_effect=lambda *a, **k: (
                              calls.append(1), real(*a, **k))[1]):
            run(*args, observe=True)
        self.assertEqual(calls, [1])

    def test_pending_and_completed_group_visibility(self):
        for position in (0, 1, 2, 3, 4, 5):
            with self.subTest(position=position):
                args, wanted = baseline(position)
                traced = run(*args, observe=True)
                assert_trace(self, traced, wanted)
                compressed = (position + 1) // expected.RATIO
                self.assertEqual(len(traced.selected), min(TOPK, compressed))
                self.assertTrue(all(0 <= slot < compressed
                                    for slot in traced.selected))
                rows = min(position, WINDOW - 1)
                source_rows = rows + 1
                self.assertEqual(
                    len(traced.candidates_bf16),
                    (source_rows + len(traced.selected)) * SHAPE[3])
                self.assertEqual(
                    len(traced.indices),
                    (1 if position == 0 else WINDOW) + len(traced.selected))
        # Odd positions expose their newly completed group; even positions do not.
        self.assertEqual(len(baseline(1)[1]["selected"]), 1)
        self.assertEqual(len(baseline(2)[1]["selected"]), 1)
        self.assertEqual(len(baseline(3)[1]["selected"]), 2)

    def test_window_boundaries_keep_local_writeback_and_no_compressed_pad(self):
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                args, wanted = baseline(position)
                traced = run(*args, observe=True)
                assert_trace(self, traced, wanted)
                rows = min(position, WINDOW - 1)
                source_rows = rows + 1
                compressed = min(TOPK, (position + 1) // expected.RATIO)
                self.assertEqual(traced.indices,
                                 expected.expected_indices(position) +
                                 tuple(source_rows + offset
                                       for offset in range(compressed)))
                self.assertEqual(
                    traced.candidates_bf16[:rows * SHAPE[3]],
                    args[2].swa_bf16)
                self.assertEqual(
                    traced.candidates_bf16[rows * SHAPE[3]:
                                           (rows + 1) * SHAPE[3]],
                    traced.output.current_kv_bf16)
                self.assertEqual(len(traced.indices),
                                 (1 if position == 0 else WINDOW) + compressed)
                self.assertNotEqual(len(traced.indices), WINDOW + TOPK)

    def test_local_writeback_selected_rows_and_compact_offsets(self):
        position = 3
        args, wanted = baseline(position)
        traced = run(*args, observe=True)
        assert_trace(self, traced, wanted)
        _, _, hist, _ = args
        head_dim = SHAPE[3]
        rows = min(position, WINDOW - 1)
        source_rows = rows + 1
        self.assertNotEqual(traced.output.current_kv_bf16,
                            traced.rotated_kv_bf16)
        self.assertEqual(
            traced.output.current_kv_bf16,
            expected.swa_expected.expected_dequant_row(
                traced.kv_codes, traced.kv_scales))
        decoded = [expected.decode_main_row(hist, slot, head_dim)
                   for slot in traced.selected]
        self.assertEqual(
            traced.candidates_bf16[(rows + 1) * head_dim:],
            tuple(value for row in decoded for value in row))
        self.assertEqual(
            traced.indices[(1 if position == 0 else WINDOW):],
            tuple(source_rows + offset for offset in range(len(decoded))))
        self.assertEqual(traced.selected, tuple(sorted(set(traced.selected))))

    def test_shared_qr_is_the_indexer_input(self):
        args, wanted = baseline(3)
        real_indexer = impl._full_indexer
        real_linear = impl.fp8_linear
        real_norm = impl.rms_norm
        for observe in (False, True):
            with self.subTest(observe=observe):
                linear_inputs, norm_results, index_inputs = [], [], []

                def record_linear(values, matrix):
                    linear_inputs.append(values)
                    return real_linear(values, matrix)

                def record_norm(*values, **kwargs):
                    result = real_norm(*values, **kwargs)
                    norm_results.append(result)
                    return result

                def record_indexer(x_bf16, qr_bf16, *values, **kwargs):
                    index_inputs.append(qr_bf16)
                    return real_indexer(x_bf16, qr_bf16, *values, **kwargs)

                with patch.object(impl, "fp8_linear", side_effect=record_linear), \
                        patch.object(impl, "rms_norm", side_effect=record_norm), \
                        patch.object(impl, "_full_indexer", side_effect=record_indexer):
                    actual = run(*args, observe=observe)
                self.assertEqual(len(linear_inputs), 3)
                self.assertEqual(len(norm_results), 2)
                self.assertEqual(len(index_inputs), 1)
                self.assertIs(linear_inputs[1], norm_results[0])
                self.assertIs(index_inputs[0], norm_results[0])
                self.assertEqual(index_inputs[0], wanted["qr_bf16"])
                if observe:
                    self.assertIs(actual.qr_bf16, norm_results[0])
                    assert_trace(self, actual, wanted)
                else:
                    assert_output(self, actual, wanted)

    def test_large_history_above_topk_consumes_only_selected_slots(self):
        position = 1025
        args, wanted = baseline(position)
        traced = run(*args, observe=True)
        assert_trace(self, traced, wanted)
        _, _, hist, _ = args
        head_dim = SHAPE[3]
        compressed = (position + 1) // expected.RATIO
        self.assertEqual(compressed, 513)
        self.assertEqual(len(traced.selected), TOPK)
        self.assertEqual(traced.selected, tuple(sorted(set(traced.selected))))
        self.assertTrue(all(0 <= slot < compressed for slot in traced.selected))
        self.assertEqual(len(traced.indices), WINDOW + TOPK)
        self.assertEqual(len(traced.candidates_bf16), (WINDOW + TOPK) * head_dim)
        excluded = set(range(compressed)) - set(traced.selected)
        self.assertEqual(len(excluded), 1)
        slot = next(iter(excluded))
        excluded_row = expected.decode_main_row(hist, slot, head_dim)
        rows = min(position, WINDOW - 1)
        compressed_bytes = traced.candidates_bf16[(rows + 1) * head_dim:]
        self.assertNotIn(excluded_row, [
            compressed_bytes[offset * head_dim:(offset + 1) * head_dim]
            for offset in range(TOPK)
        ])
        decoded = tuple(
            expected.decode_main_row(hist, slot, head_dim)
            for slot in traced.selected)
        self.assertEqual(compressed_bytes,
                         tuple(value for row in decoded for value in row))

    def test_heads_are_distinguished_across_the_chain(self):
        args, wanted = baseline(65)
        traced = run(*args, observe=True)
        assert_trace(self, traced, wanted)
        half = SHAPE[2] * SHAPE[3] // 2
        self.assertNotEqual(traced.projected_q_bf16[:half],
                            traced.projected_q_bf16[half:])
        self.assertNotEqual(traced.rotated_q_bf16[:half],
                            traced.rotated_q_bf16[half:])
        self.assertNotEqual(traced.inverse_bf16[:half],
                            traced.inverse_bf16[half:])

    def test_results_repeat_and_inputs_stay_unchanged(self):
        args, wanted = baseline(3)
        before = tuple(tuple(values) for _, values in payload_roles(args))
        ordinary = run(*args)
        traced = run(*args, observe=True)
        assert_output(self, ordinary, wanted)
        assert_trace(self, traced, wanted)
        self.assertEqual(ordinary.hidden_bf16, traced.output.hidden_bf16)
        self.assertEqual(ordinary.current_kv_bf16, traced.output.current_kv_bf16)
        self.assertEqual(tuple(tuple(values) for _, values in payload_roles(args)),
                         before)

    def test_ordinary_and_trace_consume_the_same_component_results(self):
        args, wanted = baseline(3)
        outcomes = {}
        for observe in (False, True):
            calls = []
            with contextlib.ExitStack() as stack:
                for owner, name in ((impl, "fp8_linear"), (impl, "rms_norm"),
                                    (impl.rope, "_evaluate"), (impl, "act_quant"),
                                    (impl, "dequantize_swa"), (impl, "_select_slots"),
                                    (impl, "dequantize_main_kv"),
                                    (impl.sparse, "_evaluate"),
                                    (impl.output_projection, "_evaluate")):
                    real = getattr(owner, name)

                    def record(*values, _name=name, _real=real, **kwargs):
                        calls.append(_name)
                        return _real(*values, **kwargs)

                    stack.enter_context(patch.object(owner, name,
                                                     side_effect=record))
                outcomes[observe] = run(*args, observe=observe)
            calls_by_mode = tuple(calls)
            if observe:
                outcomes["trace_calls"] = calls_by_mode
            else:
                outcomes["ordinary_calls"] = calls_by_mode
        self.assertEqual(outcomes["ordinary_calls"], outcomes["trace_calls"])
        assert_output(self, outcomes[False], wanted)
        assert_trace(self, outcomes[True], wanted)


def _fault_patch(label, args):
    """Return the completed-wrong seam patch for one wiring fault."""
    x, position, hist, cfg = args
    rows = min(position, WINDOW - 1)
    head_dim = SHAPE[3]
    if label == "qr-uses-x":
        real = impl._full_indexer

        def replacement(x_bf16, qr_bf16, *values, **kwargs):
            return real(x_bf16, x_bf16, *values, **kwargs)

        return patch.object(impl, "_full_indexer", side_effect=replacement)
    if label == "omit-compressed":
        return patch.object(impl, "_select_slots", return_value=())
    if label == "wrong-selected":
        real = impl._select_slots

        def replacement(*values, **kwargs):
            selected = real(*values, **kwargs)
            return (selected[0],) + tuple(selected[:-1]) if selected else ()

        return patch.object(impl, "_select_slots", side_effect=replacement)
    if label == "constant-main":
        return patch.object(
            impl, "dequantize_main_kv",
            side_effect=lambda *values, **kwargs: SimpleNamespace(
                data=(0x3F80,) * head_dim))
    if label == "stale-current":
        stale = tuple(hist.swa_bf16[(rows - 1) * head_dim:rows * head_dim])
        return patch.object(
            impl, "dequantize_swa",
            side_effect=lambda *values, **kwargs: SimpleNamespace(data=stale))
    if label == "bypass-writeback":
        return _BypassPatch(impl.act_quant, {})
    if label == "unoffset-slots":
        real = impl.sparse._evaluate
        source_rows = rows + 1

        def replacement(q, kv, kv_rows, indices, sink, *, shape, **kwargs):
            mapped = tuple(
                index - source_rows if index >= source_rows else index
                for index in indices)
            return real(q, kv, kv_rows, mapped, sink, shape=shape, **kwargs)

        return patch.object(impl.sparse, "_evaluate", side_effect=replacement)
    if label in ("forward-base", "inverse-base"):
        real = impl.rope._evaluate
        target_inverse = label == "inverse-base"

        def replacement(start, profile, values, kv=None, *, inverse=False,
                        **kwargs):
            if inverse == target_inverse:
                profile = "base"
            return real(start, profile, values, kv, inverse=inverse, **kwargs)

        return patch.object(impl.rope, "_evaluate", side_effect=replacement)
    raise AssertionError(f"unknown wiring fault {label!r}")


class _BypassPatch:
    def __init__(self, real, recorded):
        self.real = real
        self.recorded = recorded
        self.patches = ()

    def __enter__(self):
        real = self.real
        recorded = self.recorded

        def record(values):
            result = real(values)
            recorded["rotated"] = tuple(values)
            return result

        def bypass(*values, **kwargs):
            return SimpleNamespace(data=recorded["rotated"])

        self.patches = (patch.object(impl, "act_quant", side_effect=record),
                        patch.object(impl, "dequantize_swa",
                                     side_effect=bypass))
        for item in self.patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self.patches):
            item.stop()
        return False


class WiringFaultTests(unittest.TestCase):
    def execute(self, args, label):
        with _fault_patch(label, args):
            return run(*args, observe=True)

    def check(self, position, labels, *, mutation=True):
        args, base = baseline(position, mutation=mutation)
        proof = run(*args, observe=True)
        assert_trace(self, proof, base)
        for label in labels:
            with self.subTest(position=position, fault=label):
                wanted = expected.expected_compressed_attention(
                    *args, shape=SHAPE, fault=label)
                self.assertTrue(expected.differs(wanted, base), label)
                actual = self.execute(args, label)
                if label == "unoffset-slots":
                    for name in ("attention_bf16", "inverse_bf16"):
                        self.assertEqual(getattr(actual, name), wanted[name])
                    assert_output(self, actual.output, wanted)
                    self.assertEqual(actual.indices, base["indices"])
                    self.assertEqual(actual.candidates_bf16,
                                     base["candidates_bf16"])
                else:
                    assert_trace(self, actual, wanted)
                if label in ("omit-compressed", "wrong-selected",
                             "constant-main"):
                    self.assertNotEqual(
                        wanted["output"]["hidden_bf16"],
                        base["output"]["hidden_bf16"], label)
                    self.assertNotEqual(
                        actual.output.hidden_bf16, proof.output.hidden_bf16)
                else:
                    self.assertTrue(
                        expected.differs(wanted, base) and
                        any(getattr(actual, name, None) != base[name]
                            for name in ("attention_bf16", "inverse_bf16")
                            if name in expected.TRACE_FIELDS))
        return args, base

    def test_compressed_branch_errors_change_delivered_hidden(self):
        self.check(3, ("omit-compressed", "wrong-selected", "constant-main"))

    def test_local_writeback_rotation_and_offset_errors(self):
        self.check(3, ("stale-current", "bypass-writeback",
                       "forward-base", "inverse-base", "unoffset-slots"))

    def test_offset_error_uses_a_legal_mapping_beyond_the_window(self):
        args, base = self.check(129, ("unoffset-slots",))
        traced = run(*args, observe=True)
        wanted = expected.expected_compressed_attention(
            *args, shape=SHAPE, fault="unoffset-slots")
        self.assertNotEqual(traced.attention_bf16, wanted["attention_bf16"])
        self.assertTrue(all(-1 <= index < len(traced.candidates_bf16) // SHAPE[3]
                            for index in traced.indices))


class PrecheckTests(unittest.TestCase):
    def call_disabled(self, args, error, **options):
        guards = numeric_guards()
        try:
            for guard in guards:
                guard.start()
            for observe in (False, True):
                with self.subTest(observe=observe):
                    with self.assertRaises(error):
                        run(*args, observe=observe, **options)
        finally:
            for guard in reversed(guards):
                guard.stop()

    def test_payload_types_lengths_and_finite_domains_precede_numeric(self):
        args = fixture(3)
        for role, source in payload_roles(args):
            width = 16 if role in ("input", "swa", "q_norm", "kv_norm",
                                   "weights_proj", "wo_a") else (
                32 if role == "sink" else 8)
            invalid = [(True, TypeError), (None, TypeError), (1.5, TypeError),
                       (-1, ValueError), (1 << width, ValueError)]
            if width == 16:
                invalid += [(INF16, ValueError), (NAN16, ValueError)]
            elif role == "main_scales":
                invalid += [(0x00, ValueError), (0x7F, ValueError),
                            (0xFF, ValueError)]
            elif role == "index_scales":
                invalid += [(0xFF, ValueError)]
            elif role == "sink":
                invalid += [(INF32, ValueError), (0x7FC00001, ValueError)]
            for bad, error in invalid:
                with self.subTest(role=role, value=bad):
                    value = tuple(source[:-1]) + (bad,)
                    self.call_disabled(replace_role(args, role, value), error)
            for bad, error in ((object(), TypeError),
                               ((value for value in source), TypeError),
                               (tuple(source[:-1]), ValueError)):
                with self.subTest(role=role, container=type(bad).__name__):
                    self.call_disabled(replace_role(args, role, bad), error)

    def test_position_history_and_descriptor_metadata(self):
        args = fixture(3)
        for position, error in ((True, TypeError), (1.0, TypeError),
                                (-1, ValueError), (expected.CONTEXT, ValueError)):
            with self.subTest(position=position):
                self.call_disabled(args[:1] + (position,) + args[2:], error)
        self.call_disabled(args[:2] + (object(), args[3]), TypeError)
        self.call_disabled(args[:3] + (object(),), TypeError)
        self.call_disabled(args[:2] + (dataclasses.replace(
            args[2], index=object()), args[3]), TypeError)
        self.call_disabled(args[:3] + (dataclasses.replace(
            args[3], indexer=object()),), TypeError)
        self.call_disabled(args[:3] + (dataclasses.replace(
            args[3], wq_a=object()),), TypeError)
        self.call_disabled(args[:3] + (dataclasses.replace(
            args[3], indexer=dataclasses.replace(
                args[3].indexer, wq_b=object())),), TypeError)
        self.call_disabled(args[:3] + (dataclasses.replace(
            args[3], wo_a=object()),), TypeError)

    def test_private_shape_observe_and_budget_metadata(self):
        args = fixture(3)
        for key, value, error in (
                ("shape", (32, 32, 2, 64, 2, 32, 2), ValueError),
                ("shape", (32, 32, 2, 64, 2, 32, 2, 64, 1), ValueError),
                ("shape", (True, 32, 2, 64, 2, 32, 2, 64), TypeError),
                ("shape", (32, 32, 0, 64, 2, 32, 2, 64), ValueError),
                ("shape", (32, 32, 2, 32, 2, 32, 2, 64), ValueError),
                ("shape", (32, 32, 2, 64, 3, 32, 2, 64), ValueError),
                ("shape", (32, 32, 2, 64, 2, 33, 2, 64), ValueError),
                ("shape", (32, 32, 2, 64, 2, 32, 2, 32), ValueError),
                ("max_precision", True, TypeError),
                ("max_precision", 0, ValueError),
                ("max_precision", 1, ValueError),
                ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                options = {key: value}
                self.call_disabled(args, error, **options)
        for observe in (None, 1, "yes"):
            with self.assertRaises(TypeError):
                impl._evaluate(*args, observe=observe, shape=SHAPE)

    def test_late_parameters_are_checked_before_numeric_work(self):
        args = fixture(3)
        _, _, hist, cfg = args
        variants = (
            (dataclasses.replace(cfg, wo_a=dataclasses.replace(
                cfg.wo_a, weight_bf16=cfg.wo_a.weight_bf16[:-1] + (INF16,))),
             ValueError),
            (dataclasses.replace(cfg, wo_b=dataclasses.replace(
                cfg.wo_b, w_codes=cfg.wo_b.w_codes[:-1] + (0x7F,))),
             ValueError),
            (dataclasses.replace(cfg, wo_b=dataclasses.replace(
                cfg.wo_b, scale_b=cfg.wo_b.scale_b[:-1] + (0xFF,))),
             ValueError),
            (dataclasses.replace(cfg, wo_b=dataclasses.replace(
                cfg.wo_b, w_codes=cfg.wo_b.w_codes[:-1] + (True,))),
             TypeError),
            (dataclasses.replace(cfg, indexer=dataclasses.replace(
                cfg.indexer, weights_proj_bf16=(
                    cfg.indexer.weights_proj_bf16[:-1] + (INF16,)))),
             ValueError),
            (dataclasses.replace(cfg, indexer=dataclasses.replace(
                cfg.indexer, wq_b=dataclasses.replace(
                    cfg.indexer.wq_b, n=cfg.indexer.wq_b.n + 32))),
             ValueError),
            (dataclasses.replace(cfg, wq_a=dataclasses.replace(
                cfg.wq_a, n=cfg.wq_a.n + 32)), ValueError),
            (dataclasses.replace(cfg, wkv=dataclasses.replace(
                cfg.wkv, k=cfg.wkv.k + 32)), ValueError),
            (dataclasses.replace(cfg, wo_a=dataclasses.replace(
                cfg.wo_a, g=cfg.wo_a.g + 1)), ValueError),
        )
        for cfg_value, error in variants:
            with self.subTest(error=error):
                self.call_disabled(args[:3] + (cfg_value,), error)
        broken_history = dataclasses.replace(
            hist, main_scales=hist.main_scales[:-1] + (0x7F,))
        self.call_disabled(args[:2] + (broken_history, cfg), ValueError)

    def test_index_reconstruction_infinity_is_rejected_in_preflight(self):
        args = fixture(3)
        _, _, hist, cfg = args
        packed = list(hist.index.packed)
        scales = list(hist.index.scales)
        packed[0], scales[0] = 0x07, 0xFE
        index = dataclasses.replace(hist.index, packed=packed, scales=scales)
        variant = args[:2] + (dataclasses.replace(hist, index=index), cfg)
        self.call_disabled(variant, ValueError)

    def test_main_scale_encoding_domain_is_checked_in_preflight(self):
        args = fixture(3)
        input_bf16, position, hist, cfg = args
        count = len(hist.main_scales)
        with contextlib.ExitStack() as stack:
            for guard in numeric_guards():
                stack.enter_context(guard)
            for code in (0x80, 0x81):
                with self.subTest(code=code):
                    with self.assertRaises(ValueError):
                        impl._prepare(
                            input_bf16, position,
                            dataclasses.replace(hist,
                                                main_scales=(code,) * count),
                            cfg, shape=SHAPE)
            for code in (0x01, 0x7E):
                with self.subTest(code=code):
                    impl._prepare(
                        input_bf16, position,
                        dataclasses.replace(hist,
                                            main_scales=(code,) * count),
                        cfg, shape=SHAPE)

    def test_empty_compressed_history_still_validates_all_external_content(self):
        args = fixture(0)
        self.call_disabled(replace_role(
            args, "weights_proj",
            args[3].indexer.weights_proj_bf16[:-1] + (INF16,)), ValueError)
        self.call_disabled(replace_role(
            args, "index_wq_b_scales",
            args[3].indexer.wq_b.scale_b[:-1] + (0xFF,)), ValueError)
        self.call_disabled(args[:3] + (dataclasses.replace(
            args[3], sink_bits=args[3].sink_bits[:-1] + (INF32,)),), ValueError)

    def test_metadata_union_precedes_any_payload_read(self):
        args = fixture(3)
        for role, source in payload_roles(args):
            variant = replace_role(args, role, ExplodingPayload(len(source)))
            if role == "main_scales":
                variant = replace_role(variant, "index_scales",
                                       args[2].index.scales[:-1])
            else:
                variant = replace_role(variant, "main_scales",
                                       args[2].main_scales[:-1])
            with self.subTest(role=role):
                self.call_disabled(variant, ValueError)
        variant = replace_role(args, "input", ExplodingPayload(SHAPE[0]))
        self.call_disabled(variant[:1] + (-1,) + variant[2:], ValueError)

    def test_each_payload_is_snapshotted_once(self):
        args, wanted = baseline(3)
        roles = payload_roles(args)
        for observe in (False, True):
            sources = [OnePassPayload(values) for _, values in roles]
            variant = args
            for (role, _), source in zip(roles, sources):
                variant = replace_role(variant, role, source)
            actual = run(*variant, observe=observe)
            (assert_trace if observe else assert_output)(self, actual, wanted)
            self.assertEqual([source.reads for source in sources],
                             [len(source) for source in sources])

    def test_complete_snapshots_survive_source_mutation(self):
        args, wanted = baseline(3)
        roles = payload_roles(args)
        original = impl.fp8_linear
        for observe in (False, True):
            sources = [list(values) for _, values in roles]
            variant = args
            for (role, _), source in zip(roles, sources):
                variant = replace_role(variant, role, source)
            fired = [False]

            def mutate_then_run(*values, **kwargs):
                if not fired[0]:
                    fired[0] = True
                    for source in sources:
                        source[:] = [0] * len(source)
                return original(*values, **kwargs)

            with patch.object(impl, "fp8_linear", side_effect=mutate_then_run):
                actual = run(*variant, observe=observe)
            self.assertTrue(fired[0])
            (assert_trace if observe else assert_output)(self, actual, wanted)

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        args, _ = baseline(3)
        for kind in ("success", "rejection", "runtime"):
            sources = [list(values) for _, values in payload_roles(args)]
            variant = args
            for (role, _), source in zip(payload_roles(args), sources):
                variant = replace_role(variant, role, source)
            if kind == "rejection":
                sources[3][-1] = 0x7F
            before = tuple(tuple(source) for source in sources)
            with self.subTest(kind=kind):
                if kind == "success":
                    run(*variant)
                elif kind == "rejection":
                    with self.assertRaises(ValueError):
                        run(*variant)
                else:
                    with patch.object(
                            impl, "dequantize_swa",
                            side_effect=lambda *values, **kwargs:
                            SimpleNamespace(data=(INF16,) * SHAPE[3])):
                        with self.assertRaises(ValueError):
                            run(*variant)
                self.assertEqual(
                    tuple(tuple(values) for _, values in payload_roles(variant)),
                    before)

    def test_descriptors_are_passive_and_resnapshotted(self):
        args = fixture(3)
        codes = list(args[3].wq_b.w_codes)
        variant = replace_role(args, "wq_b_codes", codes)
        first = run(*variant, observe=True)
        codes[-1] = 0x7F
        with self.assertRaises(ValueError):
            run(*variant)
        self.assertEqual(first.qr_bf16,
                         run(*args, observe=True).qr_bf16)


class RuntimeTests(unittest.TestCase):
    def test_runtime_nonfinite_stages_publish_no_partial_result(self):
        args, _ = baseline(3)
        heads, head_dim, groups, o_rank = SHAPE[2], SHAPE[3], SHAPE[4], SHAPE[5]
        q_rank, hidden = SHAPE[1], SHAPE[0]
        real_rope = impl.rope._evaluate
        real_rms = impl.rms_norm
        calls = {"rms": 0}

        def inf_q(*values, **kwargs):
            return (INF16,) * (heads * head_dim), (0x3F80,) * head_dim

        def inf_inverse(position, profile, values, kv=None, *, inverse=False,
                        **kwargs):
            if inverse:
                return (INF16,) * (heads * head_dim)
            return real_rope(position, profile, values, kv, inverse=inverse,
                             **kwargs)

        def inf_attention(*values, **kwargs):
            return (INF16,) * (heads * head_dim)

        def inf_current(*values, **kwargs):
            return SimpleNamespace(data=(INF16,) * head_dim)

        def inf_rms(values, weight):
            calls["rms"] += 1
            if calls["rms"] == 1:
                return (INF16,) * q_rank
            return real_rms(values, weight)

        plans = (
            ("projected-q-inf", lambda: patch.object(
                impl, "rms_norm", side_effect=inf_rms)),
            ("rotated-q-inf", lambda: patch.object(
                impl.rope, "_evaluate", side_effect=inf_q)),
            ("current-kv-inf", lambda: patch.object(
                impl, "dequantize_swa", side_effect=inf_current)),
            ("attention-inf", lambda: patch.object(
                impl.sparse, "_evaluate", side_effect=inf_attention)),
            ("inverse-inf", lambda: patch.object(
                impl.rope, "_evaluate", side_effect=inf_inverse)),
        )
        for label, factory in plans:
            for observe in (False, True):
                calls["rms"] = 0
                with self.subTest(boundary=label, observe=observe):
                    with factory(), patch.object(
                            impl, "CompressedAttentionOutput",
                            side_effect=PartialResultPublished("output")), \
                            patch.object(impl, "CompressedAttentionTrace",
                                         side_effect=PartialResultPublished(
                                             "trace")):
                        with self.assertRaises(ValueError):
                            run(*args, observe=observe)

    def test_budget_and_injected_exhaustion_do_not_publish(self):
        args, _ = baseline(3)
        for observe in (False, True):
            with patch.object(impl, "_select_slots",
                              side_effect=ArithmeticError("exhausted")), \
                    patch.object(impl, "CompressedAttentionOutput",
                                 side_effect=PartialResultPublished("output")), \
                    patch.object(impl, "CompressedAttentionTrace",
                                 side_effect=PartialResultPublished("trace")):
                with self.assertRaises(ArithmeticError):
                    run(*args, observe=observe)
        with self.assertRaises(ValueError):
            run(*args, max_precision=1)


class _FullShapeProbe:
    """Script the full-model components while keeping real dimensions."""

    def __init__(self, test, position):
        self.test = test
        self.position = position
        self.rows = min(position, WINDOW - 1)
        self.compressed = (position + 1) // expected.RATIO
        self.selected = () if position == 0 else (
            (0,) if self.compressed == 1 else (0, 1))
        hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
            MODEL_SHAPE)
        self.hidden, self.q_rank = hidden, q_rank
        self.heads, self.head_dim = heads, head_dim
        self.groups, self.o_rank = groups, o_rank
        self.index_heads, self.index_dim = index_heads, index_dim
        self.sentinels = tuple(object() for _ in range(4))
        self.local = (0x3F80,) * (self.rows * head_dim)
        self.prepared = (
            position, SimpleNamespace(name="input"), self.local,
            SimpleNamespace(name="q_norm"), SimpleNamespace(name="kv_norm"),
            (0x3F800000,) * heads,
            (0,) * (self.compressed * head_dim // 2),
            (127,) * (self.compressed * head_dim // 16),
            SimpleNamespace(name="index"),
            SimpleNamespace(name="wq_a"), SimpleNamespace(name="wq_b"),
            SimpleNamespace(name="wkv"), SimpleNamespace(name="wo_a"),
            SimpleNamespace(name="wo_b"), SimpleNamespace(name="indexer"),
        )
        self.q_a = (0x3F81,) * q_rank
        self.qr = (0x3F01,) * q_rank
        self.projected_q = (0x3F11,) * (heads * head_dim)
        self.kv_projected = (0x3F21,) * head_dim
        self.projected_kv = (0x3F22,) * head_dim
        self.rotated_q = (0x3F31,) * (heads * head_dim)
        self.rotated_kv = (0x3F41,) * head_dim
        self.codes = (0x38,) * head_dim
        self.scales = (0x7F,) * (head_dim // 32)
        self.current = (0x3E81,) * head_dim
        self.attention = (0x3F51,) * (heads * head_dim)
        self.inverse = (0x3F61,) * (heads * head_dim)
        self.hidden_out = (0x3F71,) * hidden
        self.calls = {"main_decode": 0, "sparse": 0}

    def prepare(self, *values, shape):
        self.test.assertEqual(values, self.sentinels)
        self.test.assertEqual(shape, MODEL_SHAPE)
        return self.prepared

    def fp8(self, values, matrix):
        if matrix is self.prepared[9]:
            return self.q_a
        if matrix is self.prepared[10]:
            return self.projected_q
        self.test.assertIs(matrix, self.prepared[11])
        return self.kv_projected

    def rms(self, values, weight):
        if weight is self.prepared[3]:
            self.test.assertEqual(tuple(values), self.q_a)
            return self.qr
        self.test.assertIs(weight, self.prepared[4])
        self.test.assertEqual(tuple(values), self.kv_projected)
        return self.projected_kv

    def rope(self, position, profile, values, kv=None, *, inverse=False,
             shape=None, **kwargs):
        self.test.assertEqual((position, profile), (self.position, "yarn"))
        self.test.assertEqual(shape, (self.heads, self.head_dim, 64))
        if inverse:
            self.test.assertIsNone(kv)
            self.test.assertEqual(tuple(values), self.attention)
            return self.inverse
        self.test.assertEqual(tuple(values), self.projected_q)
        self.test.assertEqual(tuple(kv), self.projected_kv)
        return self.rotated_q, self.rotated_kv

    def main_decode(self, data, scales, *, output):
        self.calls["main_decode"] += 1
        self.test.assertEqual(output, "bf16")
        self.test.assertEqual(data.shape, (self.head_dim // 2,))
        self.test.assertEqual(scales.shape, (self.head_dim // 16,))
        return SimpleNamespace(data=(0x3F00,) * self.head_dim)

    def sparse(self, q, kv, kv_rows, indices, sink, *, shape, **kwargs):
        self.calls["sparse"] += 1
        source_rows = self.rows + 1
        self.test.assertEqual(shape, impl.sparse._Shape(
            self.heads, self.head_dim, expected.CONTEXT + WINDOW, WINDOW + TOPK))
        self.test.assertEqual(kv_rows, source_rows + len(self.selected))
        self.test.assertEqual(tuple(q), self.rotated_q)
        self.test.assertEqual(len(kv), kv_rows * self.head_dim)
        self.test.assertEqual(
            tuple(indices),
            expected.expected_indices(self.position) +
            tuple(source_rows + offset for offset in range(len(self.selected))))
        self.test.assertIs(sink, self.prepared[5])
        return self.attention

    def output(self, values, wo_a, wo_b, *, observe, shape):
        self.test.assertEqual(tuple(values), self.inverse)
        self.test.assertIs(wo_a, self.prepared[12])
        self.test.assertIs(wo_b, self.prepared[13])
        self.test.assertIs(observe, False)
        self.test.assertEqual(
            shape, (self.heads, self.head_dim, self.groups, self.o_rank,
                    self.hidden))
        return self.hidden_out

    def invoke(self, entry, observe):
        with patch.object(impl, "_prepare", side_effect=self.prepare), \
                patch.object(impl, "fp8_linear", side_effect=self.fp8), \
                patch.object(impl, "rms_norm", side_effect=self.rms), \
                patch.object(impl.rope, "_evaluate", side_effect=self.rope), \
                patch.object(impl, "act_quant",
                             return_value=(self.codes, self.scales)), \
                patch.object(impl, "dequantize_swa",
                             return_value=SimpleNamespace(data=self.current)), \
                patch.object(impl, "_select_slots",
                             return_value=self.selected), \
                patch.object(impl, "dequantize_main_kv",
                             side_effect=self.main_decode), \
                patch.object(impl.sparse, "_evaluate", side_effect=self.sparse), \
                patch.object(impl.output_projection, "_evaluate",
                             side_effect=self.output):
            return entry(*self.sentinels)

    def verify(self, result, observe):
        if observe:
            self.test.assertEqual(result.output.hidden_bf16, self.hidden_out)
            self.test.assertEqual(result.output.current_kv_bf16, self.current)
            self.test.assertEqual(result.qr_bf16, self.qr)
            self.test.assertEqual(result.projected_q_bf16, self.projected_q)
            self.test.assertEqual(result.projected_kv_bf16, self.projected_kv)
            self.test.assertEqual(result.rotated_q_bf16, self.rotated_q)
            self.test.assertEqual(result.rotated_kv_bf16, self.rotated_kv)
            self.test.assertEqual(result.kv_codes, self.codes)
            self.test.assertEqual(result.kv_scales, self.scales)
            self.test.assertEqual(result.selected, self.selected)
            self.test.assertEqual(
                result.indices,
                expected.expected_indices(self.position) +
                tuple(self.rows + 1 + offset
                      for offset in range(len(self.selected))))
            self.test.assertEqual(
                len(result.candidates_bf16),
                (self.rows + 1 + len(self.selected)) * self.head_dim)
            self.test.assertEqual(result.attention_bf16, self.attention)
            self.test.assertEqual(result.inverse_bf16, self.inverse)
        else:
            self.test.assertEqual(result.hidden_bf16, self.hidden_out)
            self.test.assertEqual(result.current_kv_bf16, self.current)


class PublicRoutingTests(unittest.TestCase):
    def test_model_constants(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual((impl._WINDOW, impl._TOPK, impl._RATIO),
                         (WINDOW, TOPK, expected.RATIO))

    def test_public_wrappers_fix_shape_and_observability(self):
        sentinel = object()
        args = tuple(object() for _ in range(4))
        for entry, observe in ((impl.compressed_attention, False),
                               (impl.trace_compressed_attention, True)):
            with patch.object(impl, "_evaluate", return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(*args, observe=observe,
                                             shape=impl._MODEL_SHAPE)

    def test_select_slots_uses_public_indexer_only_at_the_full_shape(self):
        inputs, qr, position, history_value, indexer = (
            object(), object(), 7, object(), object())
        with patch.object(impl, "full_indexer",
                          return_value=("public",)) as public, \
                patch.object(impl, "_full_indexer",
                             return_value=("private",)) as private:
            self.assertEqual(impl._select_slots(
                inputs, qr, position, history_value, indexer,
                shape=MODEL_SHAPE, max_precision=12288), ("public",))
            public.assert_called_once_with(
                inputs, qr, position, history_value, indexer)
            self.assertEqual(impl._select_slots(
                inputs, qr, position, history_value, indexer,
                shape=SHAPE, max_precision=12288), ("private",))
            private.assert_called_once_with(
                inputs, qr, position, history_value, indexer,
                dim=SHAPE[0], q_rank=SHAPE[1], heads=SHAPE[6],
                index_head_dim=SHAPE[7], observe=False, max_precision=12288)
            self.assertEqual(impl._select_slots(
                inputs, qr, position, history_value, indexer,
                shape=MODEL_SHAPE, max_precision=192), ("private",))

    def test_full_model_controlled_wiring_probe(self):
        for position in (0, 200):
            with self.subTest(position=position):
                probe = _FullShapeProbe(self, position)
                for entry, observe in ((impl.compressed_attention, False),
                                       (impl.trace_compressed_attention, True)):
                    probe.calls = {"main_decode": 0, "sparse": 0}
                    result = probe.invoke(entry, observe)
                    probe.verify(result, observe)
                    self.assertEqual(probe.calls["sparse"], 1)
                    self.assertEqual(probe.calls["main_decode"],
                                     len(probe.selected))

    def test_candidate_formula_contract_sweep(self):
        for position in (0, 1, 2, 63, 64, 65, 126, 127, 128, 129, 500, 1025):
            with self.subTest(position=position):
                compressed = (position + 1) // expected.RATIO
                selected = min(TOPK, compressed)
                rows = min(position, WINDOW - 1)
                slots = 1 if position == 0 else WINDOW
                self.assertEqual(impl.swa._indices(position),
                                 expected.expected_indices(position))
                self.assertEqual(len(impl.swa._indices(position)), slots)
                self.assertEqual(slots + selected,
                                 (1 if position == 0 else WINDOW) + selected)
                self.assertLessEqual(slots + selected, WINDOW + TOPK)
                if compressed > TOPK:
                    self.assertEqual((selected, slots + selected),
                                     (TOPK, WINDOW + TOPK))
                self.assertEqual(rows + 1 + selected,
                                 (1 if position == 0 else rows + 1) + selected)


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
                context.capitals, context.clamp, dict(context.traps),
                dict(context.flags))

    def test_no_accelerator_initialization(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_rounding_denormals_sticky_and_decimal_isolation(self):
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]), ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        args, wanted = baseline(3)
        rejected = replace_role(
            args, "main_scales", args[2].main_scales[:-1] + (0x7F,))
        runtime = lambda: patch.object(
            impl, "dequantize_swa",
            side_effect=lambda *values, **kwargs: SimpleNamespace(
                data=(INF16,) * SHAPE[3]))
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
                            for label, observe, values, error in (
                                    ("success", False, args, None),
                                    ("trace", True, args, None),
                                    ("reject", False, rejected, ValueError),
                                    ("runtime", False, args, ValueError)):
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
                                decimal_before = self.decimal_state(context)
                                try:
                                    if label == "runtime":
                                        with runtime():
                                            outcome = run(*values,
                                                          observe=observe)
                                    else:
                                        outcome = run(*values, observe=observe)
                                except Exception as caught:
                                    outcome = caught
                                after = self.Fenv()
                                library.fegetenv(ctypes.byref(after))
                                if (after.mxcsr & ~0x3F, after.control) != \
                                        (before.mxcsr & ~0x3F, before.control):
                                    failures.append((*detail, "control changed"))
                                if after.mxcsr & sticky != sticky or \
                                        after.status & sticky != sticky:
                                    failures.append((*detail, "sticky cleared"))
                                if self.decimal_state(context) != decimal_before:
                                    failures.append((*detail, "Decimal changed"))
                                if error is None:
                                    if isinstance(outcome, Exception):
                                        failures.append(
                                            (*detail, type(outcome).__name__))
                                        continue
                                    try:
                                        if observe:
                                            assert_trace(self, outcome, wanted)
                                        else:
                                            assert_output(self, outcome, wanted)
                                    except AssertionError as assertion:
                                        failures.append((*detail, str(assertion)))
                                elif not isinstance(outcome, error):
                                    failures.append(
                                        (*detail, type(outcome).__name__))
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

    def test_no_match_and_control_error_skip_are_nonzero(self):
        code, output, _ = self.invoke(["--suite", "combination",
                                       "--case", "__p0052_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            with self.subTest(control=control):
                code, _, _ = self.invoke(["--control", control])
                self.assertEqual(code, 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, PrecheckTests, RuntimeTests,
            PublicRoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests),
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
        description="P0052 compressed-attention Python-reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0052 skip control")
                raise RuntimeError("P0052 error control")

        suite = unittest.TestSuite([RunnerControl()])
    else:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite(
            loader.loadTestsFromTestCase(case) for case in SUITES[arguments.suite])
        if arguments.case:
            suite = unittest.TestSuite(
                test for test in iter_tests(suite)
                if any(text in test.id() for text in arguments.case))
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
