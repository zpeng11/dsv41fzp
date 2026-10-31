#!/usr/bin/env python3
"""P0058 ratio-1 Full main-attention reference acceptance.

Truth comes only from ``tests/attn/ratio1_attention_expected.py``, which rebuilds
the closure from accepted upstream expectations.  The suite covers the first
position, parity, window boundaries, the N=p+1 ratio-1 history, real selection
consumption above TOPK, the shared qr/selection execution, completed wrong-seam
arithmetic, preflight ordering, non-finite history barriers, frozen results and
the no-partial-result rule.

Entry points:
    python3 tests/attn/test_ratio1_attention.py
    python3 tests/attn/test_ratio1_attention.py --suite combination
    python3 tests/attn/test_ratio1_attention.py --suite contract
    python3 tests/attn/test_ratio1_attention.py --suite environment
    python3 tests/attn/test_ratio1_attention.py --suite harness
    python3 tests/attn/test_ratio1_attention.py --case <name substring>
"""

import contextlib
import ctypes
import dataclasses
import decimal
import io
import json
import platform
import sys
import tempfile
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

import candidate_indexer_expected as candidate_expected  # noqa: E402
import ratio1_attention_expected as expected  # noqa: E402
import ratio1_attention_fixture as fx  # noqa: E402
from ref import ratio1_attention as impl  # noqa: E402
from ref.candidate_indexer import (  # noqa: E402
    CandidateIndexerOutput,
    CandidatePool,
)

MARKER = "P0058_RATIO1_ATTENTION_CASES"
MODEL_SHAPE = fx.MODEL_SHAPE
SHAPE = fx.SHAPE
WINDOW, TOPK = expected.WINDOW, expected.TOPK
INF16, INF32 = 0x7F80, 0x7F800000
NAN16, NAN32 = 0x7FC1, 0x7FC00001
MAIN_KV_FAULTS = ("omit-compressed", "wrong-selected", "constant-main")


class PrematureEvaluation(AssertionError):
    pass


class PartialResultPublished(AssertionError):
    pass


class ExplodingPayload(Sequence):
    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        raise PrematureEvaluation("payload read before metadata validation")

    def __iter__(self):
        raise PrematureEvaluation("payload iterated before metadata validation")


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


def payload_roles(args):
    _, _, hist, cfg = args
    roles = [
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
    ]
    return tuple(roles)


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
        hist = dataclasses.replace(
            hist, index=dataclasses.replace(hist.index, **{attribute: values}))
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


def _dedupe(targets):
    seen, result = set(), []
    for owner, name in targets:
        key = (id(owner), name)
        if key not in seen:
            seen.add(key)
            result.append((owner, name))
    return result


def _require_candidate_target(test=None):
    if callable(getattr(impl, "_candidate_indexer", None)):
        return impl, "_candidate_indexer"
    message = ("the ratio-1 core must expose impl._candidate_indexer for the "
               "private-shape retrieval seam")
    if test is not None:
        test.fail(message)
    raise AssertionError(message)


def _require_shared_core(test=None):
    core = getattr(impl, "_shared_core", None)
    if core is not None:
        return core
    message = ("the ratio-1 core must expose ref._reuse_compressed_attention_core "
               "as impl._shared_core")
    if test is not None:
        test.fail(message)
    raise AssertionError(message)


def _numeric_targets():
    targets = [_require_candidate_target()]
    core = _require_shared_core()
    for name in ("_project", "_consume", "fp8_linear", "rms_norm", "act_quant",
                 "dequantize_swa", "dequantize_main_kv"):
        if not callable(getattr(core, name, None)):
            raise AssertionError(
                f"impl._shared_core must expose the numeric binding {name!r}")
        targets.append((core, name))
    for alias, names in (
            ("rope", ("_evaluate",)),
            ("sparse", ("_evaluate",)),
            ("output_projection", ("_evaluate",)),
            ("swa", ("_indices",)),
    ):
        module = getattr(core, alias, None)
        if module is None or callable(module):
            raise AssertionError(
                f"impl._shared_core must expose the module binding {alias!r}")
        for name in names:
            if not callable(getattr(module, name, None)):
                raise AssertionError(
                    f"impl._shared_core.{alias} must expose {name!r}")
            targets.append((module, name))
    return _dedupe(targets)


def _numeric_guards():
    return [patch.object(owner, name, side_effect=PrematureEvaluation(name))
            for owner, name in _numeric_targets()]


def _candidate_target(test):
    return _require_candidate_target(test)


def _module_seam(test, aliases, names, description):
    core = _require_shared_core(test)
    for alias in aliases:
        module = getattr(core, alias, None)
        if module is None or callable(module):
            continue
        for name in names:
            if callable(getattr(module, name, None)):
                return module, name
    test.fail(f"impl._shared_core exposes no {description} seam")


def _function_target(test, names, description):
    core = _require_shared_core(test)
    for name in names:
        if callable(getattr(core, name, None)):
            return core, name
    test.fail(f"impl._shared_core exposes no {description} seam")


class _BypassWritebackPatch:
    """Record the real forward KV row and return it instead of its BF16 write-back."""

    def __init__(self, quant_owner, quant_name, dequant_owner, dequant_name):
        self.quant_owner, self.quant_name = quant_owner, quant_name
        self.dequant_owner, self.dequant_name = dequant_owner, dequant_name
        self.recorded = {}
        self.patches = ()

    def __enter__(self):
        real_quant = getattr(self.quant_owner, self.quant_name)
        recorded = self.recorded
        real_dequant = getattr(self.dequant_owner, self.dequant_name)

        def quantize(values):
            recorded["rotated"] = tuple(values)
            return real_quant(values)

        def dequantize(*values, **options):
            if "rotated" in recorded:
                return SimpleNamespace(data=recorded["rotated"])
            return real_dequant(*values, **options)

        self.patches = (
            patch.object(self.quant_owner, self.quant_name, side_effect=quantize),
            patch.object(self.dequant_owner, self.dequant_name,
                         side_effect=dequantize),
        )
        for item in self.patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self.patches):
            item.stop()
        return False


def _fault_patch(test, label, args, shape=SHAPE):
    """Return the completed-wrong seam patch for one wiring fault."""
    _, position, hist, _ = args
    head_dim = shape[3]
    local_rows = min(position, WINDOW - 1)
    source_rows = local_rows + 1
    if label == "constant-main":
        owner, name = _function_target(
            test, ("dequantize_main_kv",), "main-KV decoder")
        return patch.object(
            owner, name,
            side_effect=lambda *values, **options: SimpleNamespace(
                data=(0x3F80,) * head_dim))
    if label == "stale-current":
        if local_rows == 0:
            test.fail("the stale-current fault needs a local row")
        stale = tuple(hist.swa_bf16[
            (local_rows - 1) * head_dim:local_rows * head_dim])
        owner, name = _function_target(
            test, ("dequantize_swa",), "SWA decoder")
        return patch.object(
            owner, name,
            side_effect=lambda *values, **options: SimpleNamespace(data=stale))
    if label == "bypass-writeback":
        quant_owner, quant_name = _function_target(
            test, ("act_quant",), "activation quantizer")
        dequant_owner, dequant_name = _function_target(
            test, ("dequantize_swa",), "SWA decoder")
        return _BypassWritebackPatch(
            quant_owner, quant_name, dequant_owner, dequant_name)
    if label in ("omit-compressed", "wrong-selected", "pool-from-selected",
                 "qr-uses-x"):
        owner, name = _candidate_target(test)
        real = getattr(owner, name)

        def replacement(*values, **options):
            call = list(values)
            if label == "qr-uses-x":
                if len(call) > 1:
                    call[1] = call[0]
                elif "qr_bf16" in options:
                    options["qr_bf16"] = options.get(
                        "x_bf16", call[0] if call else None)
                else:
                    options["qr"] = options.get(
                        "x", call[0] if call else None)
            result = real(*call, **options)
            if label == "omit-compressed":
                return CandidateIndexerOutput((), result.pool)
            if label == "wrong-selected" and result.selected:
                selected = (result.selected[0],) + tuple(result.selected[:-1])
                return CandidateIndexerOutput(selected, result.pool)
            if label == "pool-from-selected":
                blocks = candidate_expected.blocks_from_selected(
                    result.selected, result.pool.visible_rows)
                return CandidateIndexerOutput(
                    result.selected,
                    CandidatePool(result.pool.position,
                                  result.pool.visible_rows, blocks))
            return result

        return patch.object(owner, name, side_effect=replacement)
    if label == "unoffset-slots":
        owner, name = _module_seam(
            test, ("sparse", "sparse_attention"), ("_evaluate",),
            "sparse evaluator")
        real = getattr(owner, name)

        def replacement(*values, **options):
            call = list(values)
            if len(call) > 3:
                call[3] = tuple(
                    index - source_rows if index >= source_rows else index
                    for index in call[3])
            elif "indices" in options:
                options["indices"] = tuple(
                    index - source_rows if index >= source_rows else index
                    for index in options["indices"])
            return real(*call, **options)

        return patch.object(owner, name, side_effect=replacement)
    if label in ("forward-base", "inverse-base"):
        owner, name = _module_seam(
            test, ("rope",), ("_evaluate",), "rope evaluator")
        real = getattr(owner, name)
        target_inverse = label == "inverse-base"

        def replacement(*values, **options):
            inverse = bool(options.get("inverse", False))
            if inverse == target_inverse:
                call = list(values)
                if len(call) > 1:
                    call[1] = "base"
                else:
                    options["profile"] = "base"
                return real(*call, **options)
            return real(*values, **options)

        return patch.object(owner, name, side_effect=replacement)
    raise AssertionError(f"unknown completed ratio-1 attention fault {label!r}")


class CombinationTests(unittest.TestCase):
    def test_first_position_is_a_single_local_slot_and_current_row(self):
        args, wanted = fx.baseline(0)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output.selection.selected, (0,))
        self.assertEqual(traced.output.selection.pool.position, 0)
        self.assertEqual(traced.output.selection.pool.visible_rows, 1)
        head_dim = SHAPE[3]
        self.assertEqual(traced.candidates_bf16[:head_dim],
                         traced.output.current_kv_bf16)
        self.assertEqual(
            traced.candidates_bf16[head_dim:],
            expected.decode_main_row(args[2], 0, head_dim))
        self.assertEqual(traced.indices, (0, 1))
        self.assertEqual(len(traced.output.hidden_bf16), SHAPE[0])
        self.assertEqual(len(traced.output.current_kv_bf16), SHAPE[3])
        self.assertEqual(len(traced.qr_bf16), SHAPE[1])
        self.assertEqual(len(traced.rotated_q_bf16), SHAPE[2] * SHAPE[3])

    def test_parity_and_ratio1_row_count(self):
        for position in (1, 2, 7, 8):
            with self.subTest(position=position):
                args, wanted = fx.baseline(position)
                traced = fx.run(*args, trace=True)
                fx.assert_trace(self, traced, wanted)
                rows = position + 1
                selected = traced.output.selection.selected
                self.assertEqual(traced.output.selection.pool.visible_rows,
                                 rows)
                self.assertEqual(len(selected), min(TOPK, rows))
                self.assertEqual(selected, tuple(sorted(set(selected))))
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                self.assertEqual(len(args[2].main_packed),
                                 rows * SHAPE[3] // 2)
                self.assertEqual(len(args[2].main_scales),
                                 rows * SHAPE[3] // 16)
                self.assertEqual(len(args[2].index.packed),
                                 rows * SHAPE[7] // 2)
                self.assertEqual(len(args[2].index.scales),
                                 rows * SHAPE[7] // 32)
                local = min(position, WINDOW - 1)
                self.assertEqual(len(traced.indices),
                                 (1 if position == 0 else WINDOW) + len(selected))
                self.assertEqual(traced.indices[:1 if position == 0 else WINDOW],
                                 expected.expected_indices(position))
                self.assertEqual(
                    traced.indices[1 if position == 0 else WINDOW:],
                    tuple(local + 1 + offset
                          for offset in range(len(selected))))

    def test_window_boundaries_keep_local_writeback_and_no_pad(self):
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                args, wanted = fx.baseline(position)
                traced = fx.run(*args, trace=True)
                fx.assert_trace(self, traced, wanted)
                local_rows = min(position, WINDOW - 1)
                source_rows = local_rows + 1
                selected = traced.output.selection.selected
                self.assertEqual(
                    traced.candidates_bf16[:local_rows * SHAPE[3]],
                    args[2].swa_bf16)
                self.assertEqual(
                    traced.candidates_bf16[local_rows * SHAPE[3]:
                                           (local_rows + 1) * SHAPE[3]],
                    traced.output.current_kv_bf16)
                self.assertEqual(
                    traced.indices,
                    expected.expected_indices(position) +
                    tuple(source_rows + offset
                          for offset in range(len(selected))))
                self.assertEqual(
                    len(traced.candidates_bf16),
                    (source_rows + len(selected)) * SHAPE[3])
                self.assertNotEqual(
                    len(traced.indices), WINDOW + TOPK)
                if position == 128:
                    self.assertEqual(source_rows, WINDOW)

    def test_above_topk_consumes_exactly_the_selected_main_rows(self):
        args, wanted = fx.baseline(520, early_index=True)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        rows = 521
        selected = traced.output.selection.selected
        self.assertEqual(len(selected), TOPK)
        self.assertEqual(selected, tuple(range(TOPK)))
        self.assertEqual(traced.output.selection.pool.visible_rows, rows)
        compressed_bytes = traced.candidates_bf16[WINDOW * SHAPE[3]:]
        self.assertEqual(len(compressed_bytes), TOPK * SHAPE[3])
        decoded = tuple(
            expected.decode_main_row(args[2], slot, SHAPE[3])
            for slot in selected)
        self.assertEqual(compressed_bytes,
                         tuple(value for row in decoded for value in row))
        excluded = expected.decode_main_row(args[2], 520, SHAPE[3])
        self.assertNotIn(excluded, [
            compressed_bytes[offset * SHAPE[3]:(offset + 1) * SHAPE[3]]
            for offset in range(TOPK)])

    def test_pool_comes_from_candidate_scores_not_from_selected(self):
        args, wanted = fx.baseline(520, early_index=True)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        selected = traced.output.selection.selected
        visible_rows = traced.output.selection.pool.visible_rows
        blocks = candidate_expected.select_blocks(
            wanted["_selection_block_score_bf16"], visible_rows)
        self.assertEqual(traced.output.selection.pool.blocks, blocks)
        self.assertEqual(traced.output.selection.pool.blocks,
                         wanted["output"]["selection"]["pool"]["blocks"])
        from_selected = candidate_expected.blocks_from_selected(
            selected, visible_rows)
        self.assertNotEqual(traced.output.selection.pool.blocks, from_selected)
        self.assertEqual(len(blocks),
                         (visible_rows + candidate_expected.BLOCK_SIZE - 1)
                         // candidate_expected.BLOCK_SIZE)

    def test_shared_qr_and_selection_are_one_execution(self):
        args, wanted = fx.baseline(7)
        candidate_owner, candidate_name = _candidate_target(self)
        real_candidate = getattr(candidate_owner, candidate_name)
        core = _require_shared_core(self)
        real_project = core._project
        real_fp8 = core.fp8_linear
        real_rms = core.rms_norm

        for trace in (False, True):
            with self.subTest(trace=trace):
                records = {
                    "candidate_calls": 0, "project_calls": 0,
                    "fp8": [], "rms": [],
                }

                def candidate(*values, **options):
                    records["candidate_calls"] += 1
                    records["candidate_qr"] = (
                        values[1] if len(values) > 1
                        else options.get("qr_bf16", options.get("qr")))
                    result = real_candidate(*values, **options)
                    records["selection"] = result
                    return result

                def project(*values, **options):
                    records["project_calls"] += 1
                    records["project_args"] = values[1:6]
                    result = real_project(*values, **options)
                    records["project_result"] = result
                    return result

                def fp8(values, matrix):
                    result = real_fp8(values, matrix)
                    records["fp8"].append((values, matrix, result))
                    return result

                def rms(values, weight):
                    result = real_rms(values, weight)
                    records["rms"].append((values, weight, result))
                    return result

                with patch.object(candidate_owner, candidate_name,
                                  side_effect=candidate), \
                        patch.object(core, "_project", side_effect=project), \
                        patch.object(core, "fp8_linear", side_effect=fp8), \
                        patch.object(core, "rms_norm", side_effect=rms):
                    actual = fx.run(*args, trace=trace)

                self.assertEqual(records["project_calls"], 1)
                self.assertEqual(records["candidate_calls"], 1)
                self.assertEqual(len(records["project_args"]), 5)
                wq_a, q_weight, wq_b, wkv, kv_weight = records["project_args"]
                self.assertEqual(
                    sum(1 for _, matrix, _ in records["fp8"]
                        if matrix is wq_a), 1)
                self.assertEqual(
                    sum(1 for _, matrix, _ in records["fp8"]
                        if matrix is wq_b), 1)
                self.assertEqual(
                    sum(1 for _, matrix, _ in records["fp8"]
                        if matrix is wkv), 1)
                self.assertEqual(
                    sum(1 for _, weight, _ in records["rms"]
                        if weight is q_weight), 1)
                self.assertEqual(
                    sum(1 for _, weight, _ in records["rms"]
                        if weight is kv_weight), 1)
                qr = records["project_result"][0]
                self.assertIs(
                    next(values for values, matrix, _ in records["fp8"]
                         if matrix is wq_b), qr)
                self.assertIs(
                    next(result for _, weight, result in records["rms"]
                         if weight is q_weight), qr)
                self.assertIs(records["candidate_qr"], qr)
                self.assertEqual(qr, wanted["qr_bf16"])
                if trace:
                    self.assertIs(actual.qr_bf16, qr)
                    self.assertIs(actual.output.selection,
                                  records["selection"])
                    fx.assert_trace(self, actual, wanted)
                else:
                    self.assertIs(actual.selection, records["selection"])
                    fx.assert_output(self, actual, wanted)

    def test_results_repeat_and_materials_stay_unchanged(self):
        args, wanted = fx.baseline(3)
        before = tuple(tuple(values) for _, values in payload_roles(args))
        first = fx.assert_both(self, *args)
        second = fx.assert_both(self, *args)
        self.assertEqual(first, second)
        self.assertEqual(tuple(tuple(values) for _, values in payload_roles(args)),
                         before)

    def test_final_hidden_accepts_legal_bf16_inf_and_nan(self):
        """Only the output rows reach Inf/NaN; every external material stays finite."""
        args = fx.fixture(3)
        cfg = args[3]
        base_matrix = cfg.wo_b
        width = base_matrix.k
        positive = (0x7E,) * width
        mixed = tuple(0x7E if column < 32 else 0xFE
                      for column in range(width))
        codes = []
        for row in range(base_matrix.n):
            if row == 0:
                codes.extend(positive)
            elif row == 1:
                codes.extend(mixed)
            else:
                codes.extend(base_matrix.w_codes[row * width:(row + 1) * width])
        extreme = type(base_matrix)(
            base_matrix.n, width, tuple(codes),
            (0xFE,) * len(base_matrix.scale_b))
        variant = (args[0], args[1], args[2],
                   dataclasses.replace(cfg, wo_b=extreme))
        wanted = fx.wanted(*variant)
        actual = fx.run(*variant, trace=True)
        fx.assert_trace(self, actual, wanted)
        hidden = wanted["output"]["hidden_bf16"]
        self.assertTrue(any(bits == -1 or fx.is_bf16_nan(bits)
                            for bits in hidden))
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in hidden))


class WiringFaultTests(unittest.TestCase):
    def check(self, label, position=7, *, mutation=True, early_index=False):
        args, base = fx.baseline(position, mutation=mutation,
                                 early_index=early_index)
        fx.assert_trace(self, fx.run(*args, trace=True), base)
        faulty = fx.wanted(*args, fault=label)
        self.assertTrue(expected.differs(faulty, base), label)
        with _fault_patch(self, label, args, SHAPE):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, faulty)
        if label in MAIN_KV_FAULTS:
            self.assertNotEqual(faulty["output"]["hidden_bf16"],
                                base["output"]["hidden_bf16"], label)
            self.assertNotEqual(actual.output.hidden_bf16,
                                base["output"]["hidden_bf16"], label)
        if label == "pool-from-selected":
            self.assertEqual(faulty["output"]["hidden_bf16"],
                             base["output"]["hidden_bf16"])
            self.assertTrue(expected.selection_differs(faulty, base))
        if label == "qr-uses-x":
            self.assertTrue(expected.selection_differs(faulty, base))
        return args, base

    def test_wrong_main_kv_changes_delivered_hidden(self):
        for label in MAIN_KV_FAULTS:
            with self.subTest(fault=label):
                self.check(label)

    def test_local_writeback_rotation_errors(self):
        for label in ("stale-current", "bypass-writeback", "forward-base",
                      "inverse-base"):
            with self.subTest(fault=label):
                self.check(label, mutation=False)

    def test_unoffset_sparse_indices_is_not_trace_field_detection(self):
        """Only p=7, where selected is exactly 0..M-1; no large-history claim."""
        args, base = fx.baseline(7, mutation=False)
        faulty = fx.wanted(*args, fault="unoffset-slots")
        self.assertTrue(expected.differs(faulty, base))
        owner, name = _module_seam(
            self, ("sparse",), ("_evaluate",), "sparse evaluator")
        real = getattr(owner, name)
        source_rows = min(args[1], WINDOW - 1) + 1
        captured = {}

        def capture(*values, **options):
            call = list(values)
            indices = call[3] if len(call) > 3 else options["indices"]
            mapped = tuple(
                index - source_rows if index >= source_rows else index
                for index in indices)
            captured["trace_indices"] = tuple(indices)
            captured["sparse_indices"] = mapped
            if len(call) > 3:
                call[3] = mapped
                return real(*call, **options)
            options["indices"] = mapped
            return real(*values, **options)

        with patch.object(owner, name, side_effect=capture):
            actual = fx.run(*args, trace=True)

        self.assertEqual(captured["sparse_indices"], faulty["indices"])
        self.assertEqual(captured["trace_indices"], base["indices"])
        fx.assert_output(self, actual.output, faulty)
        self.assertEqual(actual.attention_bf16, faulty["attention_bf16"])
        self.assertEqual(actual.inverse_bf16, faulty["inverse_bf16"])
        self.assertEqual(actual.candidates_bf16, faulty["candidates_bf16"])
        self.assertEqual(actual.qr_bf16, faulty["qr_bf16"])
        self.assertEqual(actual.rotated_q_bf16, faulty["rotated_q_bf16"])
        self.assertEqual(actual.indices, base["indices"])
        self.assertNotEqual(actual.attention_bf16, base["attention_bf16"])
        self.assertNotEqual(actual.output.hidden_bf16,
                            base["output"]["hidden_bf16"])

    def test_qr_uses_x_changes_selection_on_a_512_prefix(self):
        self.check("qr-uses-x", position=512)

    def test_pool_from_selected_is_not_the_candidate_pool(self):
        self.check("pool-from-selected", position=520, mutation=False,
                   early_index=True)


class PrecheckTests(unittest.TestCase):
    def test_payload_types_lengths_and_finite_domains_precede_numeric(self):
        args = fx.fixture(3)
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
                invalid += [(INF32, ValueError), (NAN32, ValueError)]
            for bad, error in invalid:
                with self.subTest(role=role, value=bad):
                    self.call_disabled(
                        replace_role(args, role, tuple(source[:-1]) + (bad,)),
                        error)
            for bad, error in ((object(), TypeError),
                               ((value for value in source), TypeError),
                               (tuple(source[:-1]), ValueError)):
                with self.subTest(role=role, container=type(bad).__name__):
                    self.call_disabled(replace_role(args, role, bad), error)
        view = memoryview(bytearray(2 * SHAPE[0])).cast("H", shape=(SHAPE[0], 1))
        self.call_disabled(replace_role(args, "input", view), TypeError)

    def test_position_shape_descriptors_and_budget_precede_numeric(self):
        args = fx.fixture(3)
        for position, error in ((True, TypeError), (False, TypeError),
                                (1.0, TypeError), (-1, ValueError),
                                (expected.CONTEXT, ValueError)):
            with self.subTest(position=position):
                self.call_disabled(args[:1] + (position,) + args[2:], error)
        self.call_disabled(args[:2] + (object(), args[3]), TypeError)
        self.call_disabled(args[:3] + (object(),), TypeError)
        variants = (
            ("history", dataclasses.replace(args[2], index=object()),
             TypeError),
            ("params", dataclasses.replace(args[3], indexer=object()),
             TypeError),
            ("params", dataclasses.replace(args[3], wq_a=object()), TypeError),
            ("params", dataclasses.replace(args[3], wq_b=object()), TypeError),
            ("params", dataclasses.replace(args[3], wkv=object()), TypeError),
            ("params", dataclasses.replace(args[3], wo_a=object()), TypeError),
            ("params", dataclasses.replace(args[3], wo_b=object()), TypeError),
        )
        for role, replacement, error in variants:
            with self.subTest(role=role, replacement=type(replacement).__name__):
                variant = (args[0], args[1], replacement, args[3]) \
                    if role == "history" else \
                    (args[0], args[1], args[2], replacement)
                self.call_disabled(variant, error)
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
                ("max_precision", 12289, ValueError),
        ):
            with self.subTest(key=key, value=value):
                self.call_disabled(args, error, **{key: value})
        for trace in (None, 1, "yes"):
            with patch.object(impl, "_ratio1_attention",
                              wraps=impl._ratio1_attention):
                with self.assertRaises(TypeError):
                    fx.run(*args, trace=trace)

    def test_all_ratio1_index_rows_are_finite_even_when_unselected(self):
        args, base = fx.baseline(520, early_index=True)
        self.assertNotIn(520, base["output"]["selection"]["selected"])
        hist = args[2]
        packed = list(hist.index.packed)
        scales = list(hist.index.scales)
        packed[-32] = 0x07
        scales[-2] = 0xFE
        variant = (args[0], args[1],
                   dataclasses.replace(
                       hist, index=dataclasses.replace(
                           hist.index, packed=tuple(packed),
                           scales=tuple(scales))),
                   args[3])
        self.call_disabled(variant, ValueError)

    def test_all_ratio1_main_scales_are_checked_even_when_unselected(self):
        args, base = fx.baseline(520, early_index=True)
        self.assertNotIn(520, base["output"]["selection"]["selected"])
        hist = args[2]
        scales = list(hist.main_scales)
        scales[-4:] = [0x7F] * 4
        variant = (args[0], args[1],
                   dataclasses.replace(hist, main_scales=tuple(scales)),
                   args[3])
        self.call_disabled(variant, ValueError)

    def test_metadata_union_precedes_any_payload_read(self):
        args = fx.fixture(3)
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

    def test_shrinking_sequences_are_rejected_before_numeric(self):
        args = fx.fixture(3)
        for role, source in payload_roles(args):
            with self.subTest(role=role):
                self.call_disabled(
                    replace_role(args, role, ShrinkingPayload(source)),
                    ValueError)

    def test_each_payload_is_snapshotted_once(self):
        args, wanted = fx.baseline(3)
        roles = payload_roles(args)
        for trace in (False, True):
            sources = [OnePassPayload(values) for _, values in roles]
            variant = args
            for (role, _), source in zip(roles, sources):
                variant = replace_role(variant, role, source)
            actual = fx.run(*variant, trace=trace)
            (fx.assert_trace if trace else fx.assert_output)(
                self, actual, wanted)
            self.assertEqual([source.reads for source in sources],
                             [len(source) for source in sources])

    def test_complete_snapshots_survive_source_mutation(self):
        args, wanted = fx.baseline(3)
        roles = payload_roles(args)
        owner, name = _candidate_target(self)
        real = getattr(owner, name)
        for trace in (False, True):
            sources = [list(values) for _, values in roles]
            variant = args
            for (role, _), source in zip(roles, sources):
                variant = replace_role(variant, role, source)
            fired = [False]

            def mutate_then_run(*values, **options):
                if not fired[0]:
                    fired[0] = True
                    for source in sources:
                        source[:] = [0] * len(source)
                return real(*values, **options)

            with patch.object(owner, name, side_effect=mutate_then_run):
                actual = fx.run(*variant, trace=trace)
            self.assertTrue(fired[0])
            (fx.assert_trace if trace else fx.assert_output)(
                self, actual, wanted)

    def test_descriptors_are_passive_and_resnapshotted(self):
        args = fx.fixture(3)
        codes = list(args[3].wq_a.w_codes)
        variant = replace_role(args, "wq_a_codes", codes)
        first = fx.run(*variant, trace=True)
        codes[-1] = 0x7F
        with self.assertRaises(ValueError):
            fx.run(*variant)
        self.assertEqual(first.qr_bf16, fx.run(*args, trace=True).qr_bf16)

    def call_disabled(self, args, error, **options):
        guards = _numeric_guards()
        if not guards:
            self.fail("the ratio-1 core exposes no numeric seam to disable")
        try:
            for guard in guards:
                guard.start()
            for trace in (False, True):
                with self.subTest(trace=trace):
                    with self.assertRaises(error):
                        fx.run(*args, trace=trace, **options)
        finally:
            for guard in reversed(guards):
                guard.stop()


class RuntimeTests(unittest.TestCase):
    def test_late_inverse_or_projection_failure_publishes_nothing(self):
        args, _ = fx.baseline(3)
        owner, name = _module_seam(
            self, ("rope",), ("_evaluate",), "rope evaluator")
        real = getattr(owner, name)

        def inverse_failure(*values, **options):
            if options.get("inverse", False):
                raise ValueError("P0058 late inverse failure")
            return real(*values, **options)

        for trace in (False, True):
            with self.subTest(stage="inverse", trace=trace):
                with patch.object(owner, name, side_effect=inverse_failure), \
                        patch.object(impl, "Ratio1AttentionOutput",
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "Ratio1AttentionTrace",
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaisesRegex(
                            ValueError, "late inverse failure"):
                        fx.run(*args, trace=trace)

        output_owner, output_name = _module_seam(
            self, ("output_projection",), ("_evaluate",),
            "output-projection evaluator")

        def projection_failure(*values, **options):
            raise ValueError("P0058 late output-projection failure")

        for trace in (False, True):
            with self.subTest(stage="projection", trace=trace):
                with patch.object(output_owner, output_name,
                                  side_effect=projection_failure), \
                        patch.object(impl, "Ratio1AttentionOutput",
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "Ratio1AttentionTrace",
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaisesRegex(
                            ValueError, "late output-projection failure"):
                        fx.run(*args, trace=trace)

    def test_nonfinite_shared_core_landings_are_rejected_downstream(self):
        """Inject BF16 Inf at real seams; the next real component must reject."""
        args, _ = fx.baseline(3)
        sparse_owner, sparse_name = _module_seam(
            self, ("sparse",), ("_evaluate",), "sparse evaluator")
        real_sparse = getattr(sparse_owner, sparse_name)
        fp8_owner, fp8_name = _function_target(
            self, ("fp8_linear",), "FP8 linear")
        real_fp8 = getattr(fp8_owner, fp8_name)

        def sparse_inf(*values, **options):
            result = real_sparse(*values, **options)
            return (INF16,) + tuple(result[1:])

        def fp8_inf(call_number, state):
            def replacement(values, matrix):
                state["calls"] += 1
                result = real_fp8(values, matrix)
                if state["calls"] == call_number:
                    return (INF16,) + tuple(result[1:])
                return result
            return replacement

        for label, patch_factory in (
                ("sparse-inf", lambda: patch.object(
                    sparse_owner, sparse_name, side_effect=sparse_inf)),
                ("projected-q-inf", lambda: patch.object(
                    fp8_owner, fp8_name,
                    side_effect=fp8_inf(2, {"calls": 0}))),
                ("projected-kv-inf", lambda: patch.object(
                    fp8_owner, fp8_name,
                    side_effect=fp8_inf(3, {"calls": 0}))),
        ):
            for trace in (False, True):
                with self.subTest(landing=label, trace=trace):
                    with patch_factory(), \
                            patch.object(impl, "Ratio1AttentionOutput",
                                         side_effect=PartialResultPublished(
                                             "output")), \
                            patch.object(impl, "Ratio1AttentionTrace",
                                         side_effect=PartialResultPublished(
                                             "trace")):
                        with self.assertRaises(ValueError):
                            fx.run(*args, trace=trace)

    def test_candidate_failure_publishes_no_selection_or_hidden(self):
        args, _ = fx.baseline(3)
        owner, name = _candidate_target(self)

        def failure(*values, **options):
            raise ValueError("P0058 candidate failure")

        for trace in (False, True):
            with self.subTest(trace=trace):
                with patch.object(owner, name, side_effect=failure), \
                        patch.object(impl, "Ratio1AttentionOutput",
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "Ratio1AttentionTrace",
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaisesRegex(
                            ValueError, "candidate failure"):
                        fx.run(*args, trace=trace)


class ContractTests(unittest.TestCase):
    def test_public_params_history_and_results_are_frozen(self):
        args, _ = fx.baseline(3)
        traced = fx.run(*args, trace=True)
        for value in (args[2], args[3], traced, traced.output,
                      traced.output.selection, traced.output.selection.pool):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(value, fx.frozen_fields(value)[0], None)

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        args, _ = fx.baseline(3)
        owner, name = _module_seam(
            self, ("rope",), ("_evaluate",), "rope evaluator")
        real = getattr(owner, name)

        def inverse_failure(*values, **options):
            if options.get("inverse", False):
                raise ValueError("P0058 runtime failure")
            return real(*values, **options)

        for trace in (False, True):
            for kind in ("success", "rejection", "runtime"):
                sources = [list(values) for _, values in payload_roles(args)]
                variant = args
                for (role, _), source in zip(payload_roles(args), sources):
                    variant = replace_role(variant, role, source)
                if kind == "rejection":
                    sources[3][-1] = 0x7F
                before = tuple(tuple(source) for source in sources)
                with self.subTest(kind=kind, trace=trace):
                    if kind == "success":
                        fx.run(*variant, trace=trace)
                    elif kind == "rejection":
                        with self.assertRaises(ValueError):
                            fx.run(*variant, trace=trace)
                    else:
                        with patch.object(owner, name,
                                          side_effect=inverse_failure):
                            with self.assertRaises(ValueError):
                                fx.run(*variant, trace=trace)
                    self.assertEqual(
                        tuple(tuple(values)
                              for _, values in payload_roles(variant)),
                        before)


class RoutingTests(unittest.TestCase):
    def test_model_constants_are_the_contract_values(self):
        self.assertEqual(impl._MODEL_SHAPE, MODEL_SHAPE)
        self.assertEqual((impl._WINDOW, impl._TOPK),
                         (WINDOW, TOPK))

    def test_public_wrappers_fix_the_full_model_shape(self):
        sentinel = object()
        args = tuple(object() for _ in range(4))
        for entry, trace in ((impl.ratio1_attention, False),
                             (impl.trace_ratio1_attention, True)):
            with patch.object(impl, "_ratio1_attention",
                              return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once()
                called_args = core.call_args
                self.assertEqual(called_args.args, args)
                self.assertEqual(called_args.kwargs.get("shape"), MODEL_SHAPE)
                self.assertIs(called_args.kwargs.get("trace"), trace)


class EnvironmentTests(unittest.TestCase):
    class Fenv(ctypes.Structure):
        _fields_ = [("control", ctypes.c_ushort),
                    ("reserved1", ctypes.c_ushort),
                    ("status", ctypes.c_ushort),
                    ("reserved2", ctypes.c_ushort),
                    ("tags", ctypes.c_ushort),
                    ("reserved3", ctypes.c_ushort),
                    ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                    ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                    ("selector", ctypes.c_ushort),
                    ("reserved5", ctypes.c_ushort),
                    ("mxcsr", ctypes.c_uint)]

    @staticmethod
    def decimal_state(context):
        return (context.prec, context.Emin, context.Emax, context.rounding,
                context.capitals, context.clamp, dict(context.traps),
                dict(context.flags))

    def test_no_accelerator_initialization(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)

    def test_environment_matches_env_a(self):
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))

    def test_rounding_denormals_and_decimal_survive_all_outcomes(self):
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        args, wanted = fx.baseline(3)
        rejected = replace_role(
            args, "main_scales", args[2].main_scales[:-1] + (0x7F,))
        owner, name = _module_seam(
            self, ("rope",), ("_evaluate",), "rope evaluator")
        real = getattr(owner, name)

        def inverse_failure(*values, **options):
            if options.get("inverse", False):
                raise ValueError("P0058 runtime failure")
            return real(*values, **options)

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
                    for denormals in (0x0000, 0x8040):
                        mode = rounding | denormals
                        for sticky in (0, 0x3F):
                            for label, trace, values, error in (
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
                                        with patch.object(
                                                owner, name,
                                                side_effect=inverse_failure):
                                            outcome = fx.run(
                                                *values, trace=trace)
                                    else:
                                        outcome = fx.run(*values, trace=trace)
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
                                        if trace:
                                            fx.assert_trace(self, outcome, wanted)
                                        else:
                                            fx.assert_output(self, outcome, wanted)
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
    def test_hidden_nan_classifier_rejects_non_bf16_results(self):
        for actual in (0x7FC1, 0xFFC1):
            fx.assert_hidden_equal(self, (actual,), (-1,))
            fx.assert_hidden_equal(self, (actual,), (0x7FC1,))
        for actual in (-1, 0x17FC1, 0x7F80, 0x3F80, True):
            with self.subTest(actual=actual):
                with self.assertRaises(AssertionError):
                    fx.assert_hidden_equal(self, (actual,), (-1,))
        for actual in (0x0000, 0x8000, 0x3F80, 0x7F80, 0xFF80):
            fx.assert_hidden_equal(self, (actual,), (actual,))
        for actual, wanted in ((0x8000, 0x0000), (0xFF80, 0x7F80),
                               (0x3F81, 0x3F80)):
            with self.subTest(actual=actual, wanted=wanted):
                with self.assertRaises(AssertionError):
                    fx.assert_hidden_equal(self, (actual,), (wanted,))

    def test_positive_control_selects_and_emits_one_summary(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        Selected.ran = False
        control = fx.make_main(MARKER, {"all": (Selected,)}, "P0058 control")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = control(["--suite", "all",
                                "--case", "test_selected_positive_control",
                                "--json", "--summary", str(path)])
            self.assertEqual(code, 0)
            self.assertTrue(Selected.ran)
            self.assertIn(f"{MARKER} 1", stdout.getvalue())
            lines = [line for line in stdout.getvalue().splitlines()
                     if line.startswith(f"{MARKER}_SUMMARY ")]
            self.assertEqual(len(lines), 1)
            emitted = json.loads(lines[0][len(f"{MARKER}_SUMMARY "):])
            written = json.loads(path.read_text(encoding="utf-8"))
            for summary in (emitted, written):
                self.assertEqual(summary["cases"], 1)
                self.assertEqual(summary["tests"][0]["status"], "pass")
                self.assertTrue(summary["success"])
                self.assertEqual(summary["suite"], "all")

    def test_no_match_and_partial_no_match_are_nonzero(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        for cases, missing in (
                (("__p0058_no_match__",), ["__p0058_no_match__"]),
                (("test_selected_positive_control", "__p0058_no_match__"),
                 ["__p0058_no_match__"])):
            Selected.ran = False
            control = fx.make_main(MARKER, {"all": (Selected,)}, "P0058 control")
            argv = ["--suite", "all", "--json"]
            for case in cases:
                argv += ["--case", case]
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "summary.json"
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    code = control(argv + ["--summary", str(path)])
                self.assertEqual(code, 2)
                self.assertIn(f"{MARKER} 0", stdout.getvalue())
                self.assertFalse(Selected.ran)
                lines = [line for line in stdout.getvalue().splitlines()
                         if line.startswith(f"{MARKER}_SUMMARY ")]
                self.assertEqual(len(lines), 1)
                emitted = json.loads(lines[0][len(f"{MARKER}_SUMMARY "):])
                written = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(emitted, written)
                for summary in (emitted, written):
                    self.assertEqual(summary["cases"], 0)
                    self.assertFalse(summary["success"])
                    self.assertEqual(summary["unmatched"], missing)
                    self.assertEqual(summary["case"], list(cases))
                    self.assertEqual(summary["suite"], "all")

    def test_summary_target_is_exclusive_and_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            sentinel = b'{"sentinel": true}\n'
            path.write_bytes(sentinel)

            class Selected(unittest.TestCase):
                def test_selected_positive_control(self):
                    pass

            control = fx.make_main(MARKER, {"all": (Selected,)}, "P0058 control")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                with self.assertRaises(FileExistsError):
                    control(["--suite", "all",
                             "--case", "test_selected_positive_control",
                             "--json", "--summary", str(path)])
            self.assertEqual(path.read_bytes(), sentinel)
            with self.assertRaises(FileExistsError):
                fx._write_summary(path, {"marker": MARKER})
            self.assertEqual(path.read_bytes(), sentinel)

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def test_error(self):
                raise RuntimeError("P0058 error control")

        class SkipCase(unittest.TestCase):
            def test_skip(self):
                self.skipTest("P0058 skip control")

        for case, status in ((ErrorCase, "error"), (SkipCase, "skip")):
            control = fx.make_main(MARKER, {"all": (case,)}, "P0058 control")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "summary.json"
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    code = control(["--json", "--summary", str(path)])
                self.assertEqual(code, 1)
                summary = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(summary["cases"], 1)
                self.assertEqual(summary["tests"][0]["status"], status)
                self.assertFalse(summary["success"])
                lines = [line for line in stdout.getvalue().splitlines()
                         if line.startswith(f"{MARKER}_SUMMARY ")]
                self.assertEqual(len(lines), 1)


SUITES = {
    "all": (CombinationTests, WiringFaultTests, PrecheckTests, RuntimeTests,
            ContractTests, RoutingTests, EnvironmentTests, HarnessTests),
    "combination": (CombinationTests, WiringFaultTests),
    "contract": (PrecheckTests, RuntimeTests, ContractTests, RoutingTests,
                 EnvironmentTests, HarnessTests),
    "environment": (EnvironmentTests,),
    "harness": (HarnessTests,),
}


if __name__ == "__main__":
    sys.exit(fx.make_main(
        MARKER, SUITES,
        "P0058 ratio-1 Full attention Python-reference acceptance")())
