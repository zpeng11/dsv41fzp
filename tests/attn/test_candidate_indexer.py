#!/usr/bin/env python3
"""P0055 candidate-indexer reference contract, composition and acceptance entry."""

import contextlib
import ctypes
import dataclasses
import decimal
import io
import math
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_expected as expected  # noqa: E402
import candidate_indexer_fixture as fixture  # noqa: E402
import full_indexer_expected as fiq  # noqa: E402
from ref import candidate_indexer as impl  # noqa: E402
from ref import full_indexer as full_impl  # noqa: E402
from ref.dequant import dequantize_main_kv  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

MARKER = "P0055_CANDIDATE_INDEXER_CASES"
DIM, Q_RANK, HEADS, INDEX_DIM = (fixture.DIM, fixture.Q_RANK, fixture.HEADS,
                                 fixture.INDEX_DIM)
BLOCK = expected.BLOCK_SIZE


def run(x, qr, position, history, params, *, observe=False, dim=DIM,
        q_rank=Q_RANK, heads=HEADS, index_head_dim=INDEX_DIM,
        max_precision=12288):
    return impl._candidate_indexer(
        x, qr, position, history, params, dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim, observe=observe,
        max_precision=max_precision)


def wanted(x, qr, position, history, params, *, dim=DIM, q_rank=Q_RANK,
           heads=HEADS, index_head_dim=INDEX_DIM, fault=None,
           rows_override=None):
    return expected.expected_candidate_indexer(
        x, qr, position, history, params, dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim, fault=fault,
        rows_override=rows_override)


def assert_output(test, actual, wanted_output):
    test.assertIsInstance(actual, impl.CandidateIndexerOutput)
    test.assertEqual(fixture.frozen_fields(actual),
                     expected.OUTPUT_FIELDS)
    test.assertIs(type(actual.selected), tuple)
    test.assertTrue(all(type(slot) is int for slot in actual.selected))
    test.assertEqual(actual.selected, wanted_output["selected"])
    pool = actual.pool
    test.assertIsInstance(pool, impl.CandidatePool)
    test.assertEqual(fixture.frozen_fields(pool), expected.POOL_FIELDS)
    test.assertEqual(pool.position, wanted_output["pool"]["position"])
    test.assertEqual(pool.visible_rows, wanted_output["pool"]["visible_rows"])
    test.assertIs(type(pool.blocks), tuple)
    test.assertTrue(all(type(block) is int for block in pool.blocks))
    test.assertEqual(pool.blocks, wanted_output["pool"]["blocks"])
    for value in (actual, pool):
        with test.assertRaises(dataclasses.FrozenInstanceError):
            setattr(value, fixture.frozen_fields(value)[0], None)


def assert_trace(test, actual, wanted_trace):
    test.assertIsInstance(actual, impl.CandidateIndexerTrace)
    test.assertEqual(fixture.frozen_fields(actual),
                     expected.CANDIDATE_TRACE_FIELDS)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        actual.output = None
    assert_output(test, actual.output, wanted_trace["output"])
    for name in expected.CANDIDATE_TRACE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_trace[name], name)


def assert_both(test, x, qr, position, history, params, **options):
    result = wanted(x, qr, position, history, params, **options)
    run_options = {key: value for key, value in options.items()
                   if key not in ("fault", "rows_override")}
    ordinary = run(x, qr, position, history, params, **run_options)
    assert_output(test, ordinary, result["output"])
    trace = run(x, qr, position, history, params, observe=True, **run_options)
    assert_trace(test, trace, result)
    test.assertEqual(trace.output, ordinary)
    return result


def _differs(left, right):
    return any(left[name] != right[name]
               for name in expected.CANDIDATE_TRACE_FIELDS)


def _numeric_key(bits):
    return -(bits & 0x7FFF) if bits & 0x8000 else bits & 0x7FFF


class PayloadReadBeforeMetadata(AssertionError):
    pass


class PrematureEvaluation(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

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


class ShrinkingPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def __iter__(self):
        return iter(self.values[:-1])


def _payloads(args):
    x, qr, _, history, params = args
    return (x, qr, params.weights_proj_bf16, params.wq_b.w_codes,
            params.wq_b.scale_b, history.packed, history.scales)


def _replaced(args, role, values):
    x, qr, position, history, params = args
    if role == 0:
        x = values
    elif role == 1:
        qr = values
    elif role == 2:
        params = dataclasses.replace(params, weights_proj_bf16=values)
    elif role in (3, 4):
        matrix = dataclasses.replace(
            params.wq_b, **{("w_codes" if role == 3 else "scale_b"): values})
        params = dataclasses.replace(params, wq_b=matrix)
    elif role in (5, 6):
        history = dataclasses.replace(
            history, **{("packed" if role == 5 else "scales"): values})
    else:
        raise AssertionError("unknown payload role")
    return x, qr, position, history, params


def _guarded(test, args, error, **options):
    with contextlib.ExitStack() as stack:
        for name in ("fp8_linear", "bf16_grouped_linear", "_factors", "_rotate",
                     "fp4_act_quant", "_score_row", "_select",
                     "_candidate_blocks"):
            stack.enter_context(
                patch.object(impl, name, side_effect=PrematureEvaluation(name)))
        for observe in (False, True):
            with test.assertRaises(error):
                run(*args, observe=observe, **options)


def _core_patches(name, args, heads, index_head_dim):
    x, qr, position, history, _ = args
    rows = position + 1
    if name == "qr-uses-x":
        real = impl.fp8_linear

        def replacement(values, matrix):
            return real(x, matrix)
        return (("fp8_linear", replacement),)
    if name == "weights-use-qr":
        real = impl.bf16_grouped_linear

        def replacement(values, matrix):
            return real(qr, matrix)
        return (("bf16_grouped_linear", replacement),)
    if name in ("query-position", "slot-position"):
        real = impl._factors
        shift = (lambda value: max(value - 1, 0)) if name == "query-position" \
            else (lambda value: value // 2)

        def replacement(value, profile, max_precision):
            return real(shift(value), profile, max_precision)
        return (("_factors", replacement),)
    if name == "mix-scale":
        return (("_MIXING_SCALE", 0x3D000000),)
    if name == "index-main-profile":
        quantize = impl.fp4_act_quant
        dequantize = impl.dequantize_index_k
        real_tensor = impl.Tensor
        calls = {"value": 0}

        def replacement_quantize(row, profile):
            return quantize(row, "main_kv")

        def replacement_tensor(data, shape):
            data = tuple(data)
            if len(data) != math.prod(shape) and \
                    tuple(shape) == (index_head_dim // 32,) and \
                    len(data) == index_head_dim // 16:
                shape = (index_head_dim // 16,)
            return real_tensor(data, shape)

        def replacement_dequantize(data, scales, output="fp32"):
            calls["value"] += 1
            if calls["value"] <= rows:
                return dequantize(data, scales, output=output)
            return dequantize_main_kv(
                real_tensor(data.data, (index_head_dim // 2,)),
                real_tensor(scales.data, (index_head_dim // 16,)),
                output=output,
            )
        return (("fp4_act_quant", replacement_quantize),
                ("Tensor", replacement_tensor),
                ("dequantize_index_k", replacement_dequantize))
    if name == "truncate-stage-bf16":
        return (("fp32_bits_to_bf16", lambda bits: (bits >> 16) & 0xFFFF),
                ((full_impl, "fp32_bits_to_bf16"),
                 lambda bits: (bits >> 16) & 0xFFFF))
    raise ValueError(f"unknown completed core fault {name!r}")


def _apply_patches(stack, patches):
    for spec in patches:
        if len(spec) == 2 and isinstance(spec[0], tuple):
            (target, attribute), replacement = spec
            stack.enter_context(patch.object(target, attribute, replacement))
        else:
            attribute, replacement = spec
            stack.enter_context(patch.object(impl, attribute, replacement))


def _block_maxima(scores, mode="max"):
    scores = tuple(scores)
    result = []
    for start in range(0, len(scores), BLOCK):
        end = min(start + BLOCK, len(scores))
        if mode == "last":
            result.append(scores[end - 1])
            continue
        chosen, best = scores[start], _numeric_key(scores[start])
        for slot in range(start + 1, end):
            key = _numeric_key(scores[slot])
            if (key < best) if mode == "min" else (key > best):
                chosen, best = scores[slot], key
        result.append(chosen)
    return tuple(result)


def _pool_wrong(name):
    def replacement(scores):
        snapshot = tuple(scores)
        length = len(snapshot)
        mode = ("last" if name == "block-last" else
                "min" if name == "block-min" else "max")
        block_scores = _block_maxima(snapshot, mode)
        count = len(block_scores)
        limit = min(expected.TOPK_BLOCKS, count)
        latest = count - 1
        keys = tuple(_numeric_key(bits) for bits in block_scores)
        if name == "latest-unpinned":
            order = sorted(range(count), key=lambda block: (-keys[block], block))
            return block_scores, tuple(sorted(order[:limit]))
        if name == "block-order-desc":
            order = sorted(range(count), key=lambda block: (keys[block], -block),
                           reverse=True)
            return block_scores, tuple(order[:limit])
        pinned = [] if (name == "pin-unfilled" and length % BLOCK == 0) \
            else [latest]
        others = sorted((block for block in range(count) if block not in pinned),
                        key=lambda block: (-keys[block], block))
        chosen = (pinned + others)[:limit]
        if name == "block-order-rank":
            return block_scores, tuple(chosen)
        return block_scores, tuple(sorted(chosen))
    return replacement


class CombinationTests(unittest.TestCase):
    def test_private_shape_seams_and_trace(self):
        args = fixture.candidate_fixture(position=7)
        assert_both(self, *args)
        rows = 8
        trace = run(*args, observe=True)
        self.assertEqual(trace.output, run(*args))
        self.assertEqual(len(trace.score_bf16), rows)
        self.assertEqual(len(trace.block_score_bf16), (rows + BLOCK - 1) // BLOCK)
        self.assertEqual(len(trace.q_projected_bf16), HEADS * INDEX_DIM)
        self.assertEqual(len(trace.q_rotated_bf16), HEADS * INDEX_DIM)
        self.assertEqual(len(trace.q_packed), HEADS * INDEX_DIM // 2)
        self.assertEqual(len(trace.q_scales), HEADS * INDEX_DIM // 32)
        self.assertEqual(len(trace.weights_projected_bf16), HEADS)
        self.assertEqual(len(trace.weights_scaled_bf16), HEADS)
        self.assertEqual(trace.output.pool.position, 7)
        self.assertEqual(trace.output.pool.visible_rows, rows)
        self.assertEqual(len(trace.output.selected), min(expected.TOPK, rows))
        self.assertEqual(trace.output.selected,
                         tuple(sorted(set(trace.output.selected))))

    def test_visible_rows_are_ratio1_for_zero_seven_eight(self):
        for position in (0, 7, 8, 9):
            with self.subTest(position=position):
                args = fixture.candidate_fixture(position=position)
                result = assert_both(self, *args)
                rows = position + 1
                self.assertEqual(result["output"]["pool"]["visible_rows"], rows)
                self.assertEqual(result["output"]["pool"]["position"], position)
                self.assertEqual(len(result["score_bf16"]), rows)
                self.assertEqual(len(result["block_score_bf16"]),
                                 (rows + BLOCK - 1) // BLOCK)
                self.assertEqual(len(result["output"]["selected"]),
                                 min(expected.TOPK, rows))

    def test_formal_ratio1_rows_and_qr_feed_retrieval(self):
        import full_indexer_numeric as fin
        from ref import ratio1_index_k as row_impl
        from ref.fp8_linear import fp8_linear
        from ref.mhc import rms_norm

        _, _, row_params = fixture.ratio1_fixture(position=0)
        query_params = fixture.candidate_fixture(position=0)[4]
        wq_a = fin._fp8_matrix(Q_RANK, DIM, 3)
        norm = (0x3F80,) * Q_RANK
        packed, scales = [], []
        for position in range(2):
            x = fixture.ratio1_fixture(position=position, offset=position + 2)[0]
            row_expected = expected.expected_ratio1_index_k(
                x, position, row_params, dim=DIM, head_dim=fixture.HEAD_DIM,
                index_head_dim=INDEX_DIM)["output"]
            row = row_impl._ratio1_index_k(
                x, position, row_params, dim=DIM, head_dim=fixture.HEAD_DIM,
                index_head_dim=INDEX_DIM)
            self.assertEqual((row.position, row.packed, row.scales),
                             (position, row_expected["packed"], row_expected["scales"]))
            packed.extend(row.packed)
            scales.extend(row.scales)
            qr = rms_norm(fp8_linear(x, wq_a), norm)
            qr_expected = expected.mhc_expected.expected_rms_norm(
                fiq._fp8_projection(x, wq_a), norm)["output"]
            self.assertEqual(qr, qr_expected)
            history = impl.FullIndexerHistory(tuple(packed), tuple(scales))
            result = assert_both(self, x, qr, position, history, query_params)
            self.assertEqual(result["output"]["pool"]["visible_rows"], position + 1)

    def test_trace_block_scores_match_independent_helper(self):
        args = fixture.candidate_zero_fixture(position=23)
        trace = run(*args, observe=True)
        rows = trace.output.pool.visible_rows
        self.assertEqual(trace.block_score_bf16,
                         expected.block_scores(trace.score_bf16, rows))
        self.assertEqual(trace.output.pool.blocks,
                         expected.select_blocks(trace.block_score_bf16, rows))
        self.assertEqual(len(trace.block_score_bf16),
                         (rows + BLOCK - 1) // BLOCK)

    def test_selection_cap_511_512_513_and_order(self):
        for length in (511, 512, 513):
            with self.subTest(length=length):
                scores = tuple(0x3F80 if slot < 512 else 0xBF80
                               for slot in range(length))
                actual = impl._select(scores)
                self.assertEqual(actual, fiq.select_scores(
                    scores, min(expected.TOPK, length)))
                self.assertEqual(actual, tuple(range(min(length, expected.TOPK))))
                self.assertEqual(actual, tuple(sorted(set(actual))))
        ties = (0,) * 513
        self.assertEqual(impl._select(ties), tuple(range(expected.TOPK)))

    def test_pool_latest_pin_and_block_limits(self):
        for length, count in ((16376, 2047), (16384, 2048),
                              (16385, 2049), (16392, 2049)):
            with self.subTest(length=length):
                scores = [0x3F80] * length
                # Zero only the actual slots of the latest block.  N=16385 has
                # a one-slot final block, so earlier full blocks stay high.
                low = length % BLOCK or BLOCK
                scores[-low:] = [0x0000] * low
                block_scores, blocks = impl._candidate_blocks(tuple(scores))
                self.assertEqual(block_scores,
                                 expected.block_scores(tuple(scores), length))
                self.assertEqual(blocks,
                                 expected.select_blocks(block_scores, length))
                self.assertEqual(len(blocks), min(expected.TOPK_BLOCKS, count))
                self.assertEqual(blocks, tuple(sorted(set(blocks))))
                self.assertIn(count - 1, blocks)
                if count > expected.TOPK_BLOCKS:
                    self.assertNotIn(count - 2, blocks)
                if length % BLOCK:
                    self.assertEqual(block_scores[-2], 0x3F80)
                    self.assertEqual(block_scores[-1], 0x0000)

    def test_block_aggregation_partial_ties_and_both_zeros(self):
        scores = [0x3F80] * 19
        scores[1] = 0x4000
        scores[8], scores[9] = 0x0000, 0x8000
        scores[10], scores[11] = 0x3F80, 0x3F80
        scores[16], scores[17], scores[18] = 0xBF80, 0x8000, 0x0000
        block_scores, blocks = impl._candidate_blocks(tuple(scores))
        self.assertEqual(block_scores[0], 0x4000)
        self.assertEqual(block_scores[1], 0x3F80)
        self.assertEqual(block_scores[2], 0x8000)
        self.assertEqual(block_scores,
                         expected.block_scores(tuple(scores), len(scores)))
        self.assertEqual(blocks,
                         expected.select_blocks(block_scores, len(scores)))
        self.assertEqual(len(block_scores), 3)

    def test_pool_is_not_derived_from_the_position_selection(self):
        length = 520
        scores = tuple(0x3F80 if slot < 512 else 0xBF80
                       for slot in range(length))
        block_scores, correct = impl._candidate_blocks(scores)
        selected = impl._select(scores)
        from_selection = expected.blocks_from_selected(selected, length)
        self.assertEqual(block_scores,
                         expected.block_scores(scores, length))
        self.assertEqual(correct,
                         expected.select_blocks(block_scores, length))
        self.assertEqual(correct, tuple(range((length + BLOCK - 1) // BLOCK)))
        self.assertNotEqual(from_selection, correct)
        self.assertNotIn(correct[-1], from_selection)

    def test_results_repeat_and_materials_stay_unchanged(self):
        args = fixture.candidate_fixture(position=7)
        snapshot = (args[0], args[1], args[3].packed, args[3].scales,
                    args[4].weights_proj_bf16, tuple(args[4].wq_b.w_codes),
                    tuple(args[4].wq_b.scale_b))
        first = assert_both(self, *args)
        second = assert_both(self, *args)
        self.assertEqual(first, second)
        self.assertEqual(snapshot,
                         (args[0], args[1], args[3].packed, args[3].scales,
                          args[4].weights_proj_bf16,
                          tuple(args[4].wq_b.w_codes),
                          tuple(args[4].wq_b.scale_b)))


class WiringFaultTests(unittest.TestCase):
    def _check_core(self, name, position=7):
        args = fixture.candidate_distinguished_fixture(position=position)
        baseline = wanted(*args)
        faulty = wanted(*args, fault=name)
        self.assertTrue(_differs(faulty, baseline), name)
        for observe in (False, True):
            with contextlib.ExitStack() as stack:
                _apply_patches(stack, _core_patches(
                    name, args, HEADS, INDEX_DIM))
                actual = run(*args, observe=observe)
            if observe:
                assert_trace(self, actual, faulty)
            else:
                assert_output(self, actual, faulty["output"])
        assert_output(self, run(*args), baseline["output"])

    def test_completed_core_faults(self):
        for name in ("qr-uses-x", "weights-use-qr", "query-position",
                     "slot-position", "mix-scale", "index-main-profile",
                     "truncate-stage-bf16"):
            with self.subTest(fault=name):
                self._check_core(name)

    def test_completed_ratio2_history_fault(self):
        args = fixture.candidate_fixture(position=7)
        rows = (7 + 1) // 2
        baseline = wanted(*args)
        faulty = wanted(*args, rows_override=rows)
        self.assertTrue(_differs(faulty, baseline))
        self.assertEqual(faulty["output"]["pool"]["visible_rows"], rows)
        real = impl._candidate_prepare

        def replacement(*values, **options):
            position, _, x, qr, weights, matrix, k_rows = real(
                *values, **options)
            count = (position + 1) // 2
            return position, count, x, qr, weights, matrix, k_rows[:count]

        for observe in (False, True):
            with patch.object(impl, "_candidate_prepare", replacement):
                actual = run(*args, observe=observe)
            if observe:
                assert_trace(self, actual, faulty)
            else:
                assert_output(self, actual, faulty["output"])
        assert_output(self, run(*args), baseline["output"])

    def _check_pool(self, name):
        if name in ("latest-unpinned", "pin-unfilled"):
            length = 16392
            scores = [0x3F80] * length
            scores[-BLOCK:] = [0x0000] * BLOCK
        elif name == "block-last" or name == "block-min":
            length = 520
            scores = [0xBF80] * length
            scores[0] = 0x3F80
        else:
            length = 520
            scores = [0xBF80] * length
            scores[3 * BLOCK] = 0x3F80
        scores = tuple(scores)
        block_fault = name if name in ("block-last", "block-min") else None
        block_scores = expected.block_scores(scores, length, fault=block_fault)
        faulty = (block_scores,
                  expected.select_blocks(block_scores, length, fault=name))
        baseline = impl._candidate_blocks(scores)
        self.assertNotEqual(faulty, baseline, name)
        with patch.object(impl, "_candidate_blocks", _pool_wrong(name)):
            actual = impl._candidate_blocks(scores)
        self.assertEqual(actual, faulty, name)
        self.assertEqual(impl._candidate_blocks(scores), baseline)

    def test_completed_pool_faults(self):
        for name in ("latest-unpinned", "pin-unfilled", "block-last",
                     "block-min", "block-order-rank", "block-order-desc"):
            with self.subTest(fault=name):
                self._check_pool(name)

    def test_completed_pool_from_selection_fault(self):
        length = 520
        scores = tuple(0x3F80 if slot < 512 else 0xBF80
                       for slot in range(length))
        real_blocks = impl._candidate_blocks
        real_select = impl._select
        correct_blocks, correct = real_blocks(scores)
        wrong = expected.blocks_from_selected(real_select(scores), length)
        self.assertNotEqual(wrong, correct)

        def replacement(values):
            block_scores, _ = real_blocks(values)
            return block_scores, expected.blocks_from_selected(
                real_select(values), len(values))

        with patch.object(impl, "_candidate_blocks", replacement):
            actual = impl._candidate_blocks(scores)
        self.assertEqual(actual, (correct_blocks, wrong))
        self.assertEqual(real_blocks(scores), (correct_blocks, correct))


class _Reconstructed:
    def __init__(self, data):
        self.data = tuple(data)


def _premature(*args, **kwargs):
    raise PrematureEvaluation("later stage reached")


class RuntimeDomainTests(unittest.TestCase):
    def _expect_rejection(self, args, patches):
        for observe in (False, True):
            with contextlib.ExitStack() as stack:
                for attribute, replacement in patches:
                    stack.enter_context(
                        patch.object(impl, attribute, replacement))
                with self.assertRaises(ValueError):
                    run(*args, observe=observe)

    def test_nonfinite_stage_injections_are_barriered(self):
        args = fixture.candidate_distinguished_fixture(position=3)
        _, _, position, _, _ = args
        rows = position + 1

        real = impl.fp8_linear

        def q_projection_inf(values, matrix):
            output = list(real(values, matrix))
            output[0] = 0x7F80
            return tuple(output)
        self._expect_rejection(args, (
            ("fp8_linear", q_projection_inf), ("_rotate", _premature),
            ("fp4_act_quant", _premature), ("_score_row", _premature),
            ("_candidate_blocks", _premature), ("_select", _premature)))

        real = impl._rotate

        def rotation_inf(values, cosines, sines, **options):
            output, rotated = real(values, cosines, sines, **options)
            output = list(output)
            output[0] = 0x7F80
            return tuple(output), rotated
        self._expect_rejection(args, (
            ("_rotate", rotation_inf), ("fp4_act_quant", _premature),
            ("_score_row", _premature), ("_candidate_blocks", _premature),
            ("_select", _premature)))

        real = impl.dequantize_index_k
        calls = {"value": 0}

        def reconstruction_inf(data, scales, output="fp32"):
            calls["value"] += 1
            if calls["value"] % (rows + 1) == 0:
                return _Reconstructed((0x7F80,) * INDEX_DIM)
            return real(data, scales, output=output)
        self._expect_rejection(args, (
            ("dequantize_index_k", reconstruction_inf),
            ("bf16_grouped_linear", _premature), ("_score_row", _premature),
            ("_candidate_blocks", _premature), ("_select", _premature)))

        real = impl.bf16_grouped_linear

        def weights_inf(values, matrix):
            output = list(real(values, matrix))
            output[0] = 0x7F80
            return tuple(output)
        self._expect_rejection(args, (
            ("bf16_grouped_linear", weights_inf), ("_score_row", _premature),
            ("_candidate_blocks", _premature), ("_select", _premature)))

    def test_injected_factor_exhaustion_propagates(self):
        args = fixture.candidate_distinguished_fixture(position=3)
        with patch.object(impl, "_factors",
                          side_effect=ArithmeticError("injected exhaustion")):
            for observe in (False, True):
                with self.assertRaises(ArithmeticError):
                    run(*args, observe=observe)


class ContractTests(unittest.TestCase):
    def test_all_payload_types_widths_and_finite_domains_precede_evaluation(self):
        args = fixture.candidate_fixture(position=3)
        for role, source in enumerate(_payloads(args)):
            width = 16 if role in (0, 1, 2) else 8
            invalid = [(True, TypeError), (None, TypeError), (1.5, TypeError),
                       (-1, ValueError), (1 << width, ValueError)]
            if width == 16:
                invalid += [(0x7F80, ValueError), (0xFF80, ValueError),
                            (0x7FC1, ValueError)]
            elif role == 3:
                invalid += [(0x7F, ValueError), (0xFF, ValueError)]
            elif role in (4, 6):
                invalid += [(0xFF, ValueError)]
            for bad, error in invalid:
                with self.subTest(role=role, value=bad):
                    _guarded(self, _replaced(
                        args, role, tuple(source[:-1]) + (bad,)), error)
            for bad, error in ((object(), TypeError),
                               ((value for value in source), TypeError),
                               (tuple(source[:-1]), ValueError)):
                with self.subTest(role=role, container=type(bad).__name__):
                    _guarded(self, _replaced(args, role, bad), error)
        view = memoryview(bytearray(2 * DIM)).cast("H", shape=(DIM, 1))
        _guarded(self, _replaced(args, 0, view), TypeError)

    def test_position_descriptors_and_private_metadata_are_checked(self):
        args = fixture.candidate_fixture(position=3)
        for position, error in ((True, TypeError), (1.0, TypeError),
                                (-1, ValueError), (1_048_576, ValueError)):
            _guarded(self, args[:2] + (position,) + args[3:], error)
        _guarded(self, args[:3] + (object(), args[4]), TypeError)
        _guarded(self, args[:4] + (object(),), TypeError)
        _guarded(self, args[:4] + (dataclasses.replace(args[4], wq_b=object()),),
                 TypeError)
        wrong = dataclasses.replace(args[4].wq_b,
                                    n=HEADS * INDEX_DIM + 32)
        _guarded(self, args[:4] + (dataclasses.replace(args[4], wq_b=wrong),),
                 ValueError)
        for key, value, error in (("dim", True, TypeError), ("dim", 31, ValueError),
                                  ("q_rank", 0, ValueError),
                                  ("heads", False, TypeError),
                                  ("heads", 0, ValueError),
                                  ("index_head_dim", 32, ValueError),
                                  ("index_head_dim", 65, ValueError),
                                  ("max_precision", True, TypeError),
                                  ("max_precision", 0, ValueError),
                                  ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                _guarded(self, args, error, **{key: value})
        for observe in (None, 1, "yes"):
            with self.assertRaises(TypeError):
                run(*args, observe=observe)

    def test_complete_metadata_union_before_any_payload_read(self):
        args = fixture.candidate_fixture(position=3)
        payloads = _payloads(args)
        for role in range(len(payloads)):
            variant = _replaced(args, role,
                                ExplodingPayload(len(payloads[role]) + 1))
            _guarded(self, variant, ValueError)
        # An earlier payload has its correct length but must stay unread when a
        # later role fails the complete metadata union.
        for early in range(len(payloads) - 1):
            variant = _replaced(args, early,
                                ExplodingPayload(len(payloads[early])))
            variant = _replaced(variant, len(payloads) - 1,
                                payloads[-1][:-1])
            _guarded(self, variant, ValueError)
        variant = _replaced(args, 0, ExplodingPayload(DIM))
        _guarded(self, variant[:2] + (-1,) + variant[3:], ValueError)
        _guarded(self, variant[:4] + (object(),), TypeError)

    def test_each_payload_is_snapshotted_once(self):
        args = fixture.candidate_fixture(position=3)
        for observe in (False, True):
            sources = [OnePassPayload(values) for values in _payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = _replaced(variant, role, source)
            actual = run(*variant, observe=observe)
            self.assertEqual(actual, run(*args, observe=observe))
            self.assertEqual([source.reads for source in sources],
                             [len(source) for source in sources])

    def test_changing_snapshot_length_and_mutation_are_contained(self):
        args = fixture.candidate_fixture(position=3)
        for role, source in enumerate(_payloads(args)):
            _guarded(self, _replaced(args, role, ShrinkingPayload(source)),
                     ValueError)
        real = impl.fp8_linear
        for observe in (False, True):
            sources = [list(values) for values in _payloads(args)]
            variant = args
            for role, source in enumerate(sources):
                variant = _replaced(variant, role, source)
            calls = []

            def mutate_then_evaluate(*values, **kwargs):
                calls.append(1)
                for source in sources:
                    source[:] = [0xFF] * len(source)
                return real(*values, **kwargs)

            with patch.object(impl, "fp8_linear",
                              side_effect=mutate_then_evaluate):
                actual = run(*variant, observe=observe)
            self.assertEqual(actual, run(*args, observe=observe))
            self.assertEqual(calls, [1])

    def test_descriptors_are_passive_and_calls_resnapshot(self):
        args = fixture.candidate_fixture(position=3)
        codes = list(args[4].wq_b.w_codes)
        variant = _replaced(args, 3, codes)
        run(*variant)
        codes[-1] = 0x7F
        _guarded(self, variant, ValueError)

    def test_history_decode_inf_and_nan_scale_are_external_rejections(self):
        args = fixture.candidate_fixture(position=3)
        rows = 4
        packed_stride = INDEX_DIM // 2
        scale_stride = INDEX_DIM // 32
        packed = (0,) * ((rows - 1) * packed_stride) + \
            (0x77,) * packed_stride
        scales = (127,) * ((rows - 1) * scale_stride) + \
            (0xFE,) * scale_stride
        variant = _replaced(_replaced(args, 5, packed), 6, scales)
        # Earlier rows are valid; only the final row reconstructs to Inf, and
        # the rejection must still precede Q projection.
        with patch.object(impl, "fp8_linear",
                          side_effect=PrematureEvaluation("q projection")):
            for observe in (False, True):
                with self.assertRaises(ValueError):
                    run(*variant, observe=observe)
        nan = (0xFF,) * (rows * scale_stride)
        _guarded(self, _replaced(args, 6, nan), ValueError)
        for scale in (0x00, 0xFE):
            valid = _replaced(_replaced(args, 5, (0,) * len(packed)),
                              6, (scale,) * len(scales))
            run(*valid)

    def test_materials_unchanged_on_success_rejection_and_runtime_failure(self):
        args = fixture.candidate_fixture(position=3)
        for observe in (False, True):
            for kind in ("success", "rejection", "runtime"):
                sources = [list(values) for values in _payloads(args)]
                if kind == "rejection":
                    sources[6][-1] = 0xFF
                variant = args
                for role, source in enumerate(sources):
                    variant = _replaced(variant, role, source)
                before = tuple(tuple(source) for source in sources)
                with self.subTest(kind=kind, observe=observe):
                    if kind == "success":
                        run(*variant, observe=observe)
                    elif kind == "runtime":
                        with patch.object(impl, "_score_row",
                                          return_value=0x7F80):
                            with self.assertRaises(ValueError):
                                run(*variant, observe=observe)
                    else:
                        with self.assertRaises(ValueError):
                            run(*variant, observe=observe)
                    self.assertEqual(
                        tuple(tuple(source) for source in sources), before)

    def test_empty_history_is_rejected_and_one_row_is_accepted(self):
        args = fixture.candidate_fixture(position=0)
        empty = dataclasses.replace(args[3], packed=(), scales=())
        _guarded(self, args[:3] + (empty,) + args[4:], ValueError)
        assert_both(self, *args)


class RoutingTests(unittest.TestCase):
    def test_public_entries_fix_full_model_shape(self):
        args = (object(),) * 5
        sentinel = object()
        for entry, observe in ((impl.candidate_indexer, False),
                               (impl.trace_candidate_indexer, True)):
            with patch.object(impl, "_candidate_indexer",
                              return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once_with(
                    *args, dim=5120, q_rank=1280, heads=32,
                    index_head_dim=128, observe=observe)

    def test_ordinary_and_trace_share_component_calls(self):
        args = fixture.candidate_fixture(position=7)
        wanted_result = wanted(*args)
        rows = 8
        for observe in (False, True):
            calls = []
            with contextlib.ExitStack() as stack:
                for name in ("fp8_linear", "bf16_grouped_linear", "_factors",
                             "_rotate", "fp4_act_quant", "_score_row",
                             "_select", "_candidate_blocks"):
                    real = getattr(impl, name)

                    def record(*values, _name=name, _real=real, **kwargs):
                        calls.append(_name)
                        return _real(*values, **kwargs)

                    stack.enter_context(
                        patch.object(impl, name, side_effect=record))
                result = run(*args, observe=observe)
            self.assertEqual(calls.count("fp8_linear"), 1)
            self.assertEqual(calls.count("bf16_grouped_linear"), 1)
            self.assertEqual(calls.count("_factors"), 1)
            self.assertEqual(calls.count("_rotate"), 1)
            self.assertEqual(calls.count("fp4_act_quant"), HEADS)
            self.assertEqual(calls.count("_score_row"), rows)
            self.assertEqual(calls.count("_select"), 1)
            self.assertEqual(calls.count("_candidate_blocks"), 1)
            if observe:
                assert_trace(self, result, wanted_result)
            else:
                assert_output(self, result, wanted_result["output"])

    def test_trace_output_and_pool_are_frozen(self):
        args = fixture.candidate_fixture(position=7)
        trace = run(*args, observe=True)
        for value in (args[4], args[3], trace.output, trace.output.pool, trace):
            for field in dataclasses.fields(value):
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(value, field.name, None)
        for field in dataclasses.fields(trace):
            if field.name == "output":
                self.assertIsInstance(getattr(trace, field.name),
                                      impl.CandidateIndexerOutput)
            else:
                self.assertIsInstance(getattr(trace, field.name), tuple)


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    def test_no_accelerator_initialization(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_hostile_decimal_context_does_not_change_results(self):
        args = fixture.candidate_fixture(position=7)
        baseline = run(*args)
        context = decimal.getcontext()
        saved = (context.prec, context.Emin, context.Emax, context.rounding)
        try:
            context.prec, context.Emin, context.Emax, context.rounding = \
                3, -3, 3, decimal.ROUND_FLOOR
            self.assertEqual(run(*args), baseline)
        finally:
            context.prec, context.Emin, context.Emax, context.rounding = saved

    def test_representative_mxcsr_controls_and_sticky_are_preserved(self):
        lib = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            getattr(lib, name).argtypes = (ctypes.POINTER(self.Fenv),)
            getattr(lib, name).restype = ctypes.c_int
        args = fixture.candidate_distinguished_fixture(position=7)
        baseline = run(*args)
        trace = run(*args, observe=True)
        self.assertTrue(any(bits & 0x7FFF for bits in trace.score_bf16))
        saved = self.Fenv()
        self.assertEqual(lib.fegetenv(ctypes.byref(saved)), 0)
        failures = []
        try:
            for controls in (0, 0x2000, 0x4000, 0x6000, 0x8040):
                for sticky in (0, 0x3F):
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | controls | sticky
                    setting.control = ((setting.control & ~0xC00) |
                                       ((controls >> 3) & 0xC00) | 0x3F)
                    setting.status = (setting.status & ~0x3F) | sticky
                    if lib.fesetenv(ctypes.byref(setting)):
                        failures.append("set failed")
                        continue
                    before = self.Fenv()
                    lib.fegetenv(ctypes.byref(before))
                    if run(*args) != baseline:
                        failures.append("output changed")
                    after = self.Fenv()
                    lib.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F, after.control) != \
                            (before.mxcsr & ~0x3F, before.control):
                        failures.append("control changed")
                    if after.mxcsr & sticky != sticky or \
                            after.status & sticky != sticky:
                        failures.append("existing sticky cleared")
        finally:
            restored = lib.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [])


class HarnessTests(unittest.TestCase):
    def test_unmatched_case_filter_is_nonzero(self):
        main = fixture.make_main(MARKER, SUITES, "P0055 candidate indexer")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main(["--case", "__p0055_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", stdout.getvalue())

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def runTest(self):
                raise RuntimeError("P0055 error control")

        class SkipCase(unittest.TestCase):
            def runTest(self):
                self.skipTest("P0055 skip control")

        for case in (ErrorCase, SkipCase):
            main = fixture.make_main(MARKER, {"all": (case,)}, "control")
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([]), 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, RuntimeDomainTests,
            ContractTests, RoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests, RuntimeDomainTests),
    "contract": (ContractTests, RoutingTests, HarnessTests),
    "environment": (EnvironmentTests,),
}


if __name__ == "__main__":
    sys.exit(fixture.make_main(
        MARKER, SUITES, "P0055 candidate indexer Python-reference acceptance")())
