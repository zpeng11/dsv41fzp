#!/usr/bin/env python3
"""P0056 Reindex indexer numerical, pool-boundary and sensitivity entry.

The contract/routing/runtime/environment/harness classes live in
``reindex_indexer_contract_tests`` and are aggregated here without filtering.
This module owns the independent-expectation comparisons, the actual-core pool
crop/selection seams, the completed wrong-variant sensitivities and the formal
two-layer source-pool handoff.
"""

import dataclasses
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_fixture as shared_fixture  # noqa: E402
import full_indexer_expected as fiq  # noqa: E402
import full_indexer_numeric as fin  # noqa: E402
import reindex_indexer_expected as expected  # noqa: E402
import reindex_indexer_fixture as fixture  # noqa: E402
from ref import candidate_indexer as candidate_impl  # noqa: E402
from ref import ratio1_index_k as row_impl  # noqa: E402
from ref import reindex_indexer as impl  # noqa: E402
from ref.fp8_linear import fp8_linear  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402
from ref.mhc import rms_norm  # noqa: E402
from reindex_indexer_contract_tests import (  # noqa: E402
    ContractTests, EnvironmentTests, HarnessTests, RoutingTests,
    RuntimeDomainTests,
)

MARKER = "P0056_REINDEX_INDEXER_CASES"
DIM, Q_RANK, HEADS, INDEX_DIM = (fixture.DIM, fixture.Q_RANK, fixture.HEADS,
                                 fixture.INDEX_DIM)
BLOCK = expected.BLOCK_SIZE


def wanted(x, qr, position, history, pool, params, *, fault=None, **options):
    return expected.expected_reindex_indexer(
        x, qr, position, history, pool, params, fault=fault, **options)


def assert_output(test, actual, wanted_output):
    test.assertIs(type(actual), tuple)
    test.assertTrue(all(type(slot) is int for slot in actual))
    test.assertEqual(actual, wanted_output)
    test.assertEqual(actual, tuple(sorted(set(actual))))


def assert_trace(test, actual, wanted_trace):
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)),
                     expected.TRACE_FIELDS)
    assert_output(test, actual.output, wanted_trace["output"])
    for name in expected.TRACE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_trace[name], name)


def assert_both(test, x, qr, position, history, pool, params, **options):
    result = wanted(x, qr, position, history, pool, params, **options)
    ordinary = fixture.run(x, qr, position, history, pool, params, **options)
    assert_output(test, ordinary, result["output"])
    trace = fixture.run(x, qr, position, history, pool, params, observe=True,
                        **options)
    assert_trace(test, trace, result)
    test.assertEqual(trace.output, ordinary)
    return result


def _differs(left, right):
    return any(left[name] != right[name] for name in expected.TRACE_FIELDS)


def _synthetic_pool(rows, excluded):
    """Return a contract-valid cropped pool and its excluded global slots."""
    position = rows - 1
    count = (rows + BLOCK - 1) // BLOCK
    excluded = set(excluded)
    blocks = tuple(block for block in range(count) if block not in excluded)
    pool = {"position": position, "visible_rows": rows, "blocks": blocks}
    slots = expected.pool_slots(position, pool)
    outside = tuple(
        slot
        for block in sorted(excluded)
        for slot in range(block * BLOCK, min((block + 1) * BLOCK, rows))
    )
    return position, pool, slots, outside


class NumericTests(unittest.TestCase):
    def test_small_shape_all_real_seams(self):
        args = fixture.make_fixture(position=7)
        result = assert_both(self, *args)
        self.assertEqual(result["pool_slots"], tuple(range(8)))
        self.assertEqual(len(result["pool_score_bf16"]), 8)
        self.assertEqual(result["output"], tuple(range(8)))
        self.assertEqual(len(result["q_projected_bf16"]), HEADS * INDEX_DIM)
        self.assertEqual(len(result["q_rotated_bf16"]), HEADS * INDEX_DIM)
        self.assertEqual(len(result["q_packed"]), HEADS * INDEX_DIM // 2)
        self.assertEqual(len(result["q_scales"]), HEADS * INDEX_DIM // 32)
        self.assertEqual(len(result["weights_projected_bf16"]), HEADS)
        self.assertEqual(len(result["weights_scaled_bf16"]), HEADS)

    def test_positions_zero_seven_eight_keep_current_row_visible(self):
        for position in (0, 7, 8, 9):
            with self.subTest(position=position):
                args = fixture.make_fixture(position=position)
                result = assert_both(self, *args)
                rows = position + 1
                self.assertEqual(result["pool_slots"], tuple(range(rows)))
                self.assertIn(position, result["pool_slots"])
                self.assertEqual(len(result["pool_score_bf16"]), rows)
                self.assertEqual(len(result["output"]), min(expected.TOPK, rows))

    def test_selection_cap_511_512_513(self):
        for position in (510, 511, 512):
            with self.subTest(position=position):
                args = fixture.make_fixture(position=position)
                result = wanted(*args)
                actual = fixture.run(*args)
                assert_output(self, actual, result["output"])
                self.assertEqual(len(result["output"]),
                                 min(expected.TOPK, position + 1))
        trace = fixture.run(*fixture.make_fixture(position=512), observe=True)
        self.assertEqual(len(trace.pool_slots), 513)
        self.assertEqual(len(trace.pool_score_bf16), 513)

    def test_zero_material_selects_the_lowest_slots(self):
        args = fixture.make_fixture(position=23, zero=True)
        result = assert_both(self, *args)
        self.assertEqual(result["output"], tuple(range(24)))
        self.assertTrue(all(bits == 0 for bits in result["pool_score_bf16"]))

    def test_index_head_dim_96_is_representative(self):
        args = fixture.make_fixture(position=7, index_head_dim=96)
        result = assert_both(self, *args, index_head_dim=96)
        self.assertEqual(len(result["q_projected_bf16"]), HEADS * 96)
        self.assertEqual(len(result["q_packed"]), HEADS * 96 // 2)
        self.assertEqual(len(result["q_scales"]), HEADS * 96 // 32)
        self.assertEqual(result["pool_slots"], tuple(range(8)))

    def test_real_long_pool_heads1_row_decode_and_score(self):
        args = fixture.make_fixture(position=2048, heads=1)
        result = assert_both(self, *args, heads=1)
        self.assertEqual(result["pool_slots"], tuple(range(2049)))
        self.assertEqual(len(result["pool_score_bf16"]), 2049)
        self.assertEqual(len(result["output"]), expected.TOPK)

    def test_all_contract_trace_fields_are_same_execution(self):
        args = fixture.make_fixture(position=8)
        trace = fixture.run(*args, observe=True)
        ordinary = fixture.run(*args)
        self.assertEqual(trace.output, ordinary)
        self.assertEqual(tuple(field.name for field in dataclasses.fields(trace)),
                         expected.TRACE_FIELDS)
        for name in expected.TRACE_FIELDS[1:]:
            self.assertIs(type(getattr(trace, name)), tuple, name)


class PoolBoundaryTests(unittest.TestCase):
    def test_uncropped_pool_impl_matches_expectation(self):
        for position in (0, 7, 8, 15, 16, 23):
            with self.subTest(position=position):
                pool = fixture.make_fixture(position=position)[4]
                actual = impl._pool_slots(position, pool)
                self.assertEqual(actual, expected.pool_slots(position, pool))
                self.assertEqual(actual, tuple(range(position + 1)))

    def test_capacity_boundary_noncontiguous_impl_pool_and_select(self):
        for rows, excluded in ((16384, ()), (16385, (0,)),
                               (16393, (0, 1000))):
            with self.subTest(rows=rows, excluded=excluded):
                position, pool_dict, slots, outside = _synthetic_pool(
                    rows, excluded)
                pool = candidate_impl.CandidatePool(
                    position, rows, pool_dict["blocks"])
                actual = impl._pool_slots(position, pool)
                self.assertEqual(actual, slots)
                self.assertEqual(actual, expected.pool_slots(position, pool_dict))
                self.assertTrue(set(outside).isdisjoint(actual))
                scores = (0x0000,) * len(actual)
                self.assertEqual(impl._select_pool(scores, actual),
                                 expected.select_pool(scores, actual))
                self.assertEqual(
                    impl._select_pool(scores, actual),
                    actual[:min(expected.TOPK, len(actual))])

    def test_pool_crop_excludes_outside_higher_scores(self):
        rows = 16393
        position, pool_dict, slots, outside = _synthetic_pool(rows, (0, 1000))
        pool = candidate_impl.CandidatePool(
            position, rows, pool_dict["blocks"])
        actual_slots = impl._pool_slots(position, pool)
        self.assertEqual(actual_slots, slots)
        scores = [0x0000] * rows
        for slot in outside:
            scores[slot] = 0x3F80
        full = tuple(scores)
        pool_scores = tuple(scores[slot] for slot in actual_slots)
        pool_choice = impl._select_pool(pool_scores, actual_slots)
        masked_choice = expected.select_pool(pool_scores, actual_slots)
        self.assertEqual(pool_choice, masked_choice)
        full_choice = impl._select(full)
        self.assertTrue(set(outside).isdisjoint(pool_choice))
        self.assertTrue(set(outside).issubset(full_choice))
        self.assertNotEqual(pool_choice, full_choice)
        self.assertEqual(len(pool_choice), min(expected.TOPK, rows))

    def test_uncropped_full_history_mask_matches_impl_pool(self):
        rows = 513
        scores = tuple(
            (0x8000, 0x0000, 0xBF80, 0x3F80)[slot % 4] for slot in range(rows))
        slots = tuple(range(rows))
        actual = impl._select_pool(scores, slots)
        masked = fiq.select_scores(scores, min(expected.TOPK, rows))
        self.assertEqual(actual, masked)
        self.assertEqual(actual, expected.select_pool(scores, slots))

    def test_cropped_pool_equals_independent_mask(self):
        rows = 16393
        position, pool_dict, slots, _ = _synthetic_pool(rows, (0, 1000))
        pool = candidate_impl.CandidatePool(
            position, rows, pool_dict["blocks"])
        actual_slots = impl._pool_slots(position, pool)
        full_scores = tuple(
            (0x0000, 0x3F80, 0xBF80, 0x3F00)[slot % 4]
            for slot in range(rows))
        pool_scores = tuple(full_scores[slot] for slot in actual_slots)
        actual = impl._select_pool(pool_scores, actual_slots)
        allowed = {
            slot for block in pool_dict["blocks"]
            for slot in range(block * BLOCK, min((block + 1) * BLOCK, rows))}
        full_ranking = sorted(
            range(rows), key=lambda slot: (-fiq.score_value(full_scores[slot]), slot))
        masked = tuple(sorted(
            [slot for slot in full_ranking if slot in allowed][:expected.TOPK]))
        self.assertEqual(actual, masked)
        self.assertEqual(actual, expected.select_pool(pool_scores, actual_slots))
        self.assertEqual(len(actual), expected.TOPK)

    def test_signed_zero_negative_ties_K512_global_mapping(self):
        slots = tuple(range(10, 523))
        for scores in (
                (0x0000,) * 512 + (0x8000,),
                (0xBF80,) * 513,
                tuple(0x8000 if index % 2 else 0x0000
                      for index in range(513))):
            with self.subTest(kind="all-tie"):
                actual = impl._select_pool(scores, slots)
                self.assertEqual(actual, expected.select_pool(scores, slots))
                self.assertEqual(len(actual), expected.TOPK)
                self.assertEqual(actual, slots[:expected.TOPK])
                self.assertNotIn(slots[512], actual)
        scores = (0xBF80,) * 512 + (0x3F80,)
        actual = impl._select_pool(scores, slots)
        self.assertEqual(actual, expected.select_pool(scores, slots))
        expected_set = set(slots[:511]) | {slots[512]}
        self.assertEqual(actual, tuple(sorted(expected_set)))
        self.assertNotIn(slots[511], actual)


class FaultSensitivityTests(unittest.TestCase):
    def test_cropped_sparse_global_mapping_and_patchable_select_pool(self):
        position, _, slots_full, _ = _synthetic_pool(16393, (0, 1000))
        del position
        slots = slots_full[:513]
        scores = (0x0000,) * 513
        baseline = impl._select_pool(scores, slots)
        self.assertEqual(baseline, slots[:expected.TOPK])
        self.assertEqual(baseline, expected.select_pool(scores, slots))
        local_want = expected.select_pool(scores, slots, fault="local-index")
        wrong_want = expected.select_pool(scores, slots, fault="wrong-slot")
        self.assertNotEqual(local_want, baseline)
        self.assertNotEqual(wrong_want, baseline)

        def local(scores, slots):
            return fiq.select_scores(scores, min(expected.TOPK, len(scores)))

        def rotated(scores, slots):
            local_indices = fiq.select_scores(
                scores, min(expected.TOPK, len(scores)))
            return tuple(sorted(slots[(index + 1) % len(slots)]
                                for index in local_indices))

        with patch.object(impl, "_select_pool", local):
            self.assertEqual(impl._select_pool(scores, slots), local_want)
        with patch.object(impl, "_select_pool", rotated):
            self.assertEqual(impl._select_pool(scores, slots), wrong_want)

    def test_completed_visibility_variants_run_the_actual_core(self):
        position = 8
        args = fixture.make_fixture(position=position)
        normal = wanted(*args)
        baseline = fixture.run(*args, observe=True)
        assert_trace(self, baseline, normal)
        for fault in ("tail-row", "current-row", "ratio2"):
            with self.subTest(fault=fault):
                fault_want = wanted(*args, fault=fault)
                if fault == "tail-row":
                    real_prepare = impl._prepare

                    def tail_prepare(*values, **options):
                        current, slots, x, qr, weights, matrix, k_rows = \
                            real_prepare(*values, **options)
                        return (current, slots + (current + 1,), x, qr,
                                weights, matrix, k_rows + (k_rows[-1],))

                    with patch.object(impl, "_prepare", tail_prepare):
                        actual = fixture.run(*args, observe=True)
                else:
                    target = expected.pool_slots(
                        position, args[4], fault=fault)
                    with patch.object(impl, "_pool_slots",
                                      lambda *values, **options: target):
                        actual = fixture.run(*args, observe=True)
                assert_trace(self, actual, fault_want)
                self.assertTrue(_differs(normal, fault_want))
                self.assertNotEqual(actual.output, baseline.output)

    def test_controlled_sparse_mapping_faults_flow_through_core(self):
        args = fixture.make_fixture(position=8)
        position, _, slots, _ = _synthetic_pool(16393, (0, 1000))
        k_rows = ((0,) * INDEX_DIM,) * len(slots)
        scores = (0,) * (len(slots) - 1) + (0x3F80,)
        query = ((0,) * (HEADS * INDEX_DIM),) * 2 + (
            (0,) * (HEADS * INDEX_DIM // 2),
            (127,) * (HEADS * INDEX_DIM // 32),
            (0,) * (HEADS * INDEX_DIM), (0,) * HEADS, (0,) * HEADS)
        prepared = (position, slots, args[0], args[1],
                    args[5].weights_proj_bf16, args[5].wq_b, k_rows)
        expected_output = expected.select_pool(scores, slots)

        def evaluate(selection=None):
            with patch.object(impl, "_prepare", return_value=prepared), \
                    patch.object(impl, "_query_and_weights", return_value=query), \
                    patch.object(impl, "_score_row", side_effect=scores):
                if selection is None:
                    return fixture.run(*args, observe=True)
                with patch.object(impl, "_select_pool", selection):
                    return fixture.run(*args, observe=True)

        baseline = evaluate()
        self.assertEqual(baseline.output, expected_output)
        self.assertEqual(baseline.pool_slots, slots)
        self.assertEqual(baseline.pool_score_bf16, scores)
        for fault in ("local-index", "wrong-slot", "keep-rank-order"):
            def wrong(values, global_slots, selected_fault=fault):
                return expected.select_pool(values, global_slots,
                                            fault=selected_fault)
            actual = evaluate(wrong)
            self.assertEqual(actual.output, expected.select_pool(
                scores, slots, fault=fault))
            self.assertNotEqual(actual.output, baseline.output)
            self.assertEqual(actual.pool_score_bf16, scores)

    def test_selection_delivery_order_fault_runs_actual_pool(self):
        slots = tuple(range(10, 523))
        scores = (0x0000,) * 512 + (0x3F80,)
        baseline = impl._select_pool(scores, slots)
        self.assertEqual(baseline, expected.select_pool(scores, slots))
        wanted_order = expected.select_pool(
            scores, slots, fault="keep-rank-order")
        self.assertNotEqual(wanted_order, baseline)

        def keep_rank(scores, slots):
            indices = fiq.select_scores(
                scores, min(expected.TOPK, len(scores)), "keep-rank-order")
            return tuple(slots[index] for index in indices)

        with patch.object(impl, "_select_pool", keep_rank):
            self.assertEqual(impl._select_pool(scores, slots), wanted_order)


class HandoffTests(unittest.TestCase):
    def test_two_layer_formal_ratio1_source_pool_handoff(self):
        params_s = shared_fixture.candidate_fixture(position=0, offset=1)[4]
        params_c = shared_fixture.candidate_fixture(position=0, offset=9)[4]
        self.assertNotEqual(params_s.weights_proj_bf16,
                            params_c.weights_proj_bf16)
        row_params = shared_fixture.ratio1_fixture(position=0)[2]
        wq_a_s = fin._fp8_matrix(Q_RANK, DIM, 3)
        wq_a_c = fin._fp8_matrix(Q_RANK, DIM, 13)
        norm_s = (0x3F80,) * Q_RANK
        norm_c = tuple(0x3F00 if index % 3 == 0 else 0x3F80
                       for index in range(Q_RANK))
        packed, scales = [], []
        for position in range(2):
            with self.subTest(position=position):
                x_s = shared_fixture.candidate_fixture(
                    position=position, offset=1 + position)[0]
                x_c = shared_fixture.candidate_fixture(
                    position=position, offset=9 + position)[0]
                self.assertNotEqual(x_s, x_c)
                row = row_impl._ratio1_index_k(
                    x_s, position, row_params, dim=DIM,
                    head_dim=shared_fixture.HEAD_DIM, index_head_dim=INDEX_DIM)
                self.assertEqual(row.position, position)
                packed.extend(row.packed)
                scales.extend(row.scales)
                history = FullIndexerHistory(tuple(packed), tuple(scales))
                qr_s = rms_norm(fp8_linear(x_s, wq_a_s), norm_s)
                qr_c = rms_norm(fp8_linear(x_c, wq_a_c), norm_c)
                self.assertNotEqual(qr_s, qr_c)
                produced = candidate_impl._candidate_indexer(
                    x_s, qr_s, position, history, params_s, dim=DIM,
                    q_rank=Q_RANK, heads=HEADS, index_head_dim=INDEX_DIM)
                pool = produced.pool
                self.assertEqual((pool.position, pool.visible_rows),
                                 (position, position + 1))
                self.assertEqual(pool.blocks, fixture.make_pool(position).blocks)
                result = wanted(x_c, qr_c, position, history, pool, params_c)
                ordinary = fixture.run(x_c, qr_c, position, history, pool, params_c)
                consumer = fixture.run(x_c, qr_c, position, history, pool, params_c,
                                       observe=True)
                source = candidate_impl._candidate_indexer(
                    x_s, qr_s, position, history, params_s, dim=DIM,
                    q_rank=Q_RANK, heads=HEADS, index_head_dim=INDEX_DIM,
                    observe=True)
                self.assertEqual(source.output, produced)
                assert_output(self, ordinary, result["output"])
                assert_trace(self, consumer, result)
                self.assertEqual(consumer.output, ordinary)
                self.assertEqual(consumer.pool_slots, tuple(range(position + 1)))
                self.assertNotEqual(consumer.q_projected_bf16,
                                    source.q_projected_bf16)
                self.assertNotEqual(consumer.q_rotated_bf16, source.q_rotated_bf16)
                self.assertEqual(len(source.q_projected_bf16), HEADS * INDEX_DIM)
                self.assertEqual(len(source.weights_projected_bf16), HEADS)
                self.assertEqual(len(source.score_bf16), position + 1)
                self.assertEqual(len(consumer.pool_score_bf16), position + 1)


_LOCAL_SUITES = (NumericTests, PoolBoundaryTests, FaultSensitivityTests,
                 HandoffTests)
_COMPANION_SUITES = (ContractTests, RoutingTests, RuntimeDomainTests,
                     EnvironmentTests, HarnessTests)

SUITES = {
    "all": _LOCAL_SUITES + _COMPANION_SUITES,
    "new": _LOCAL_SUITES,
    "numeric": (NumericTests,),
    "pool": (PoolBoundaryTests,),
    "fault": (FaultSensitivityTests,),
    "handoff": (HandoffTests,),
    "contract": _COMPANION_SUITES,
    "environment": (EnvironmentTests,),
}


def main(argv=None):
    return shared_fixture.make_main(
        MARKER, SUITES, "P0056 reindex indexer")(argv)


if __name__ == "__main__":
    sys.exit(main())
