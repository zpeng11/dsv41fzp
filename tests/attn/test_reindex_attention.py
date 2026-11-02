#!/usr/bin/env python3
"""P0059 Reindex main-attention Python-reference acceptance.

Truth comes only from ``tests/attn/reindex_attention_expected.py``, which
rebuilds the closure from accepted upstream expectations.  The suite covers the
first position, ratio-1 row counts, window boundaries, the N=513 truncation,
real selection consumption above TOPK, global-slot publication (not compact
pool-local indices), the single shared qr/selection execution, controlled
non-contiguous pools above 16384 and the maximum context, completed wrong-seam
arithmetic, preflight ordering, frozen results, late-failure publication and
the Python environment controls.

Entry points:
    python3 tests/attn/test_reindex_attention.py
    python3 tests/attn/test_reindex_attention.py --suite combination
    python3 tests/attn/test_reindex_attention.py --suite contract
    python3 tests/attn/test_reindex_attention.py --suite environment
    python3 tests/attn/test_reindex_attention.py --suite harness
    python3 tests/attn/test_reindex_attention.py --case <name substring>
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

import candidate_indexer_fixture as shared_fixture  # noqa: E402
import full_indexer_numeric as fin  # noqa: E402
import ratio1_attention_fixture as ratio1_fixture  # noqa: E402
import reindex_attention_expected as expected  # noqa: E402
import reindex_attention_fixture as fx  # noqa: E402
from ref import candidate_indexer as candidate_impl  # noqa: E402
from ref import ratio1_kv as row_impl  # noqa: E402
from ref import reindex_attention as impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.fp8_linear import fp8_linear  # noqa: E402
from ref.full_indexer import FullIndexerHistory  # noqa: E402
from ref.mhc import rms_norm  # noqa: E402

MARKER = "P0059_REINDEX_ATTENTION_CASES"
MODEL_SHAPE = fx.MODEL_SHAPE
SHAPE = fx.SHAPE
LARGE_SHAPE = fx.LARGE_SHAPE
WINDOW, TOPK = expected.WINDOW, expected.TOPK
INF16, INF32 = 0x7F80, 0x7F800000
NAN16, NAN32 = 0x7FC1, 0x7FC00001
_ANCHORS = ratio1_fixture.INPUT_ANCHORS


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
        return value


class VirtualHistory(Sequence):
    """Virtual pool payload that counts reads and can expose illegal tails.

    ``strict`` makes every pool-external access an immediate failure.  The
    non-strict mode returns an illegal encoding outside the pool and records the
    access, proving that an illegal out-of-pool payload is not rejected because
    it is never read.
    """

    def __init__(self, length, stride, slots, value_fn, *, label,
                 outside_value=0, strict=True):
        self.length = length
        self.stride = stride
        self.allowed = frozenset(slots)
        self.value_fn = value_fn
        self.outside_value = outside_value
        self.strict = strict
        self.label = label
        self.reads = {}
        self.outside_reads = []

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.length)
            return tuple(self[item] for item in range(start, stop, step))
        if not isinstance(index, int) or isinstance(index, bool) or \
                not 0 <= index < self.length:
            raise AssertionError(f"{self.label} received an invalid index")
        slot = index // self.stride
        if slot not in self.allowed:
            if self.strict:
                raise AssertionError(
                    f"{self.label} read a pool-external payload")
            self.outside_reads.append(index)
            return self.outside_value
        self.reads[index] = self.reads.get(index, 0) + 1
        return self.value_fn(index)

    def __iter__(self):
        raise AssertionError(f"{self.label} was iterated as a full history")


def _require_shared_core(test=None):
    core = getattr(impl, "_shared_core", None)
    if core is not None:
        return core
    message = "the reindex core must expose ref._reuse_compressed_attention_core"
    if test is not None:
        test.fail(message)
    raise AssertionError(message)


def _select_target(test):
    if callable(getattr(impl, "_select", None)):
        return impl, "_select"
    test.fail("the reindex core must expose impl._select")
    raise AssertionError("impl._select is required")


def _function_target(test, names, description):
    core = _require_shared_core(test)
    for owner in (impl, core):
        for name in names:
            if callable(getattr(owner, name, None)):
                return owner, name
    test.fail(f"the reindex core exposes no {description} seam")
    raise AssertionError(description)


def _module_seam(test, aliases, names, description):
    core = _require_shared_core(test)
    for alias in aliases:
        module = getattr(core, alias, None)
        if module is None or callable(module):
            continue
        for name in names:
            if callable(getattr(module, name, None)):
                return module, name
    test.fail(f"the reindex core exposes no {description} seam")
    raise AssertionError(description)


def _prepared_inputs(prepared):
    """Return the snapshotted x from the private prepared record."""
    for name in ("inputs", "x", "input_bf16"):
        value = getattr(prepared, name, None)
        if isinstance(value, tuple):
            return value
    if dataclasses.is_dataclass(prepared):
        for field in dataclasses.fields(prepared):
            value = getattr(prepared, field.name)
            if isinstance(value, tuple) and len(value) == SHAPE[0]:
                return value
    raise AssertionError("prepared must expose the snapshotted inputs")


def _guarded(test, args, error, **options):
    core = _require_shared_core(test)
    owner, name = _select_target(test)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(
            owner, name, side_effect=PrematureEvaluation(name)))
        for target, attribute in ((core, "_project"), (core, "_consume"),
                                  (impl, "_project"), (impl, "_consume")):
            if callable(getattr(target, attribute, None)):
                stack.enter_context(patch.object(
                    target, attribute,
                    side_effect=PrematureEvaluation(attribute)))
        for trace in (False, True):
            with test.assertRaises(error):
                fx.run(*args, trace=trace, **options)


def _inject_selection(selection):
    return patch.object(impl, "_select",
                        side_effect=lambda *args, **options: tuple(selection))


def _fault_want(args, label, **options):
    result = fx.wanted(*args, fault=label, **options)
    return result, tuple(result["output"]["selection"]["selected"])


class _BypassWriteback:
    """Return the real forward KV row instead of its BF16 write-back."""

    def __init__(self, quant_owner, quant_name, dequant_owner, dequant_name):
        self.quant_owner, self.quant_name = quant_owner, quant_name
        self.dequant_owner, self.dequant_name = dequant_owner, dequant_name
        self.recorded = {}
        self.patches = ()

    def __enter__(self):
        real_quant = getattr(self.quant_owner, self.quant_name)
        real_dequant = getattr(self.dequant_owner, self.dequant_name)
        recorded = self.recorded

        def quantize(values):
            recorded["rotated"] = tuple(values)
            return real_quant(values)

        def dequantize(*values, **options):
            if "rotated" in recorded:
                return SimpleNamespace(data=recorded["rotated"])
            return real_dequant(*values, **options)

        self.patches = (
            patch.object(self.quant_owner, self.quant_name,
                         side_effect=quantize),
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


def _fault_patch(test, label, args):
    _, position, history_value, _, _ = args
    head_dim = SHAPE[3]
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
        stale = tuple(history_value.swa_bf16[
            (local_rows - 1) * head_dim:local_rows * head_dim])
        owner, name = _function_target(test, ("dequantize_swa",), "SWA decoder")
        return patch.object(
            owner, name,
            side_effect=lambda *values, **options: SimpleNamespace(data=stale))
    if label == "bypass-writeback":
        quant_owner, quant_name = _function_target(
            test, ("act_quant",), "activation quantizer")
        dequant_owner, dequant_name = _function_target(
            test, ("dequantize_swa",), "SWA decoder")
        return _BypassWriteback(quant_owner, quant_name,
                                dequant_owner, dequant_name)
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
    raise AssertionError(f"unknown reindex-attention fault {label!r}")


def _virtual_case(position, blocks, *, outside_illegal=False, strict=True,
                  mutation=False):
    """Build a controlled large-pool case; selection is injected by the test."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        LARGE_SHAPE)
    rows = position + 1
    local_rows = min(position, WINDOW - 1)
    pool = fx.make_pool(position, blocks=blocks)
    slots = expected.pool_slots(position, pool)
    main_packed_stride = head_dim // 2
    main_scale_stride = head_dim // 16
    index_packed_stride = index_dim // 2
    index_scale_stride = index_dim // 32
    main_scales_outside = 0x7F if outside_illegal else 0
    index_scales_outside = 0xFF if outside_illegal else 0
    payloads = {
        "main_packed": VirtualHistory(
            rows * main_packed_stride, main_packed_stride, slots,
            lambda index: (((index // main_packed_stride) * 53) +
                           ((index % main_packed_stride) * 29) + 7) & 0xFF,
            label="main_packed", strict=strict),
        "main_scales": VirtualHistory(
            rows * main_scale_stride, main_scale_stride, slots,
            lambda index: 0x38 + ((index // main_scale_stride) % 5),
            outside_value=main_scales_outside,
            label="main_scales", strict=strict),
        "index_packed": VirtualHistory(
            rows * index_packed_stride, index_packed_stride, slots,
            lambda index: (((index // index_packed_stride) * 53) +
                           ((index % index_packed_stride) * 29) + 11) & 0xFF,
            label="index_packed", strict=strict),
        "index_scales": VirtualHistory(
            rows * index_scale_stride, index_scale_stride, slots,
            lambda index: 0x7F, outside_value=index_scales_outside,
            label="index_scales", strict=strict),
    }
    history_value = impl.ReindexAttentionHistory(
        fx.sequence(local_rows * head_dim, _ANCHORS),
        payloads["main_packed"], payloads["main_scales"],
        FullIndexerHistory(payloads["index_packed"], payloads["index_scales"]),
    )
    config = fx.params(LARGE_SHAPE)
    if mutation:
        config = fx.reindex_params(
            ratio1_fixture.mutation_params(LARGE_SHAPE))
    args = (fx.sequence(hidden, _ANCHORS), position, history_value, pool,
            config)
    return args, payloads, slots


class NumericTests(unittest.TestCase):
    def test_first_position_single_local_slot_and_current_row(self):
        args, wanted = fx.baseline(0)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output.selection.position, 0)
        self.assertEqual(traced.output.selection.visible_rows, 1)
        self.assertEqual(traced.output.selection.selected, (0,))
        head_dim = SHAPE[3]
        self.assertEqual(traced.candidates_bf16[:head_dim],
                         traced.output.current_kv_bf16)
        self.assertEqual(
            traced.candidates_bf16[head_dim:],
            expected.decode_main_row(args[2], 0, head_dim))
        self.assertEqual(traced.indices, (0, 1))
        self.assertEqual(len(traced.output.hidden_bf16), SHAPE[0])
        self.assertEqual(len(traced.output.current_kv_bf16), head_dim)
        self.assertEqual(len(traced.qr_bf16), SHAPE[1])
        self.assertEqual(len(traced.rotated_q_bf16), SHAPE[2] * head_dim)

    def test_positions_zero_one_two_seven_eight(self):
        for position in (0, 1, 2, 7, 8):
            with self.subTest(position=position):
                args, wanted = fx.baseline(position)
                traced = fx.run(*args, trace=True)
                fx.assert_trace(self, traced, wanted)
                rows = position + 1
                selected = traced.output.selection.selected
                self.assertEqual(traced.output.selection.visible_rows, rows)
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
                self.assertEqual(
                    traced.indices,
                    expected.expected_indices(position) +
                    tuple(local + 1 + offset for offset in range(len(selected))))

    def test_window_boundaries_126_to_129(self):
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
                if position == 128:
                    self.assertEqual(source_rows, WINDOW)

    def test_513_rows_truncate_to_512_selected(self):
        args, wanted = fx.baseline(512, early_index=True)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        selected = traced.output.selection.selected
        self.assertEqual(len(selected), TOPK)
        self.assertEqual(selected, tuple(range(TOPK)))
        self.assertEqual(traced.output.selection.visible_rows, 513)
        compressed = traced.candidates_bf16[WINDOW * SHAPE[3]:]
        self.assertEqual(len(compressed), TOPK * SHAPE[3])
        decoded = tuple(
            expected.decode_main_row(args[2], slot, SHAPE[3])
            for slot in selected)
        self.assertEqual(compressed,
                         tuple(value for row in decoded for value in row))
        excluded = expected.decode_main_row(args[2], 512, SHAPE[3])
        self.assertNotIn(excluded, [
            compressed[offset * SHAPE[3]:(offset + 1) * SHAPE[3]]
            for offset in range(TOPK)])

    def test_zero_material_ties_select_the_lowest_slots(self):
        args, wanted = fx.baseline(23, zero=True)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(traced.output.selection.selected, tuple(range(24)))

    def test_selection_is_published_as_global_slots(self):
        """The formal selection stays global; only _consume sees compact rows."""
        args = fx.fixture(520)
        wanted = fx.wanted(*args)
        traced = fx.run(*args, trace=True)
        fx.assert_trace(self, traced, wanted)
        selected = traced.output.selection.selected
        slots = expected.pool_slots(520, args[3])
        self.assertEqual(slots, tuple(range(521)))
        compact = tuple(slots.index(slot) for slot in selected)
        self.assertEqual(selected, tuple(sorted(set(selected))))
        main_segment = traced.candidates_bf16[WINDOW * SHAPE[3]:]
        decoded = tuple(
            expected.decode_main_row(args[2], slot, SHAPE[3])
            for slot in selected)
        self.assertEqual(main_segment,
                         tuple(value for row in decoded for value in row))
        if compact != selected:
            compact_rows = tuple(
                expected.decode_main_row(args[2], slot, SHAPE[3])
                for slot in compact)
            self.assertNotEqual(main_segment,
                                tuple(value for row in compact_rows
                                      for value in row))

    def test_shared_qr_and_selection_are_one_execution(self):
        args, wanted = fx.baseline(7)
        core = _require_shared_core(self)
        select_owner, select_name = _select_target(self)
        real_project = core._project
        real_select = getattr(select_owner, select_name)
        real_consume = getattr(core, "_consume")

        for trace in (False, True):
            with self.subTest(trace=trace):
                records = {"project": 0, "select": 0, "consume": 0}

                def project(*values, **options):
                    records["project"] += 1
                    result = real_project(*values, **options)
                    records["qr"] = result[0]
                    return result

                def select(prepared, qr, **options):
                    records["select"] += 1
                    records["select_qr"] = qr
                    result = real_select(prepared, qr, **options)
                    records["selected"] = result
                    return result

                def consume(*values, **options):
                    records["consume"] += 1
                    return real_consume(*values, **options)

                with patch.object(core, "_project", side_effect=project), \
                        patch.object(select_owner, select_name, side_effect=select), \
                        patch.object(core, "_consume", side_effect=consume):
                    actual = fx.run(*args, trace=trace)

                self.assertEqual(records["project"], 1)
                self.assertEqual(records["select"], 1)
                self.assertEqual(records["consume"], 1)
                self.assertIs(records["select_qr"], records["qr"])
                self.assertEqual(records["selected"],
                                 wanted["output"]["selection"]["selected"])
                if trace:
                    self.assertIs(actual.qr_bf16, records["qr"])
                    self.assertEqual(actual.output.selection.selected,
                                     records["selected"])
                    fx.assert_trace(self, actual, wanted)
                else:
                    self.assertEqual(actual.selection.selected,
                                     records["selected"])
                    fx.assert_output(self, actual, wanted)

    def test_results_repeat_and_materials_stay_unchanged(self):
        args, wanted = fx.baseline(3)
        before = tuple(tuple(values) for _, values in fx.payload_roles(args))
        first = fx.assert_both(self, *args)
        second = fx.assert_both(self, *args)
        self.assertEqual(first, second)
        self.assertEqual(
            tuple(tuple(values) for _, values in fx.payload_roles(args)),
            before)

    def test_final_hidden_accepts_legal_bf16_inf_and_nan(self):
        args = fx.fixture(3)
        config = args[4]
        base_matrix = config.wo_b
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
                codes.extend(base_matrix.w_codes[
                    row * width:(row + 1) * width])
        extreme = type(base_matrix)(
            base_matrix.n, width, tuple(codes),
            (0xFE,) * len(base_matrix.scale_b))
        variant = (args[0], args[1], args[2], args[3],
                   dataclasses.replace(config, wo_b=extreme))
        wanted = fx.wanted(*variant)
        actual = fx.run(*variant, trace=True)
        fx.assert_trace(self, actual, wanted)
        hidden = wanted["output"]["hidden_bf16"]
        self.assertTrue(any(bits == -1 or fx.is_bf16_nan(bits)
                            for bits in hidden))
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in hidden))


class ControlledPoolTests(unittest.TestCase):
    def test_16385_noncontiguous_pool_reads_inside_once(self):
        rows = 16385
        position = rows - 1
        blocks = tuple(block for block in range((rows + 7) // 8)
                       if block != 1)
        args, payloads, slots = _virtual_case(position, blocks)
        selected = slots[:TOPK]
        actual = None
        with _inject_selection(selected):
            actual = fx.run(*args, shape=LARGE_SHAPE, trace=True)
        self.assertEqual(actual.output.selection.selected, selected)
        self.assertEqual(actual.output.selection.position, position)
        self.assertEqual(actual.output.selection.visible_rows, rows)
        self.assertEqual(actual.indices,
                         expected.expected_indices(position) +
                         tuple((WINDOW - 1) + 1 + offset
                               for offset in range(len(selected))))
        self.assertEqual(len(actual.candidates_bf16),
                         (WINDOW + len(selected)) * LARGE_SHAPE[3])
        self.assertNotIn(8, slots)
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
            self.assertEqual(len(payload.reads), len(slots) * payload.stride,
                             name)
        wanted = fx.wanted(*args, shape=LARGE_SHAPE, selection=selected,
                           pool_check=False)
        fx.assert_trace(self, actual, wanted)

    def test_16401_illegal_outside_payload_is_never_read(self):
        rows = 16401
        position = rows - 1
        blocks = tuple(block for block in range((rows + 7) // 8)
                       if block not in (1, 1000, 2000))
        self.assertEqual(len(blocks), 2048)
        args, payloads, slots = _virtual_case(
            position, blocks, outside_illegal=True, strict=False)
        selected = slots[:TOPK]
        with _inject_selection(selected):
            actual = fx.run(*args, shape=LARGE_SHAPE, trace=True)
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertTrue(all(index < len(payload) for index in payload.reads),
                            name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
        self.assertEqual(actual.output.selection.selected, selected)
        wanted = fx.wanted(*args, shape=LARGE_SHAPE, selection=selected,
                           pool_check=False)
        fx.assert_trace(self, actual, wanted)

    def test_max_context_virtual_pool_bound(self):
        rows = 1048576
        position = rows - 1
        blocks = tuple(range(0, 2047 * 64, 64)) + (rows // 8 - 1,)
        self.assertEqual(len(blocks), 2048)
        args, payloads, slots = _virtual_case(position, blocks)
        selected = slots[:TOPK]
        with _inject_selection(selected):
            actual = fx.run(*args, shape=LARGE_SHAPE, trace=True)
        self.assertEqual(actual.output.selection.selected, selected)
        self.assertEqual(actual.output.selection.visible_rows, rows)
        self.assertEqual(len(actual.indices), WINDOW + TOPK)
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
            self.assertEqual(len(payload.reads), len(slots) * payload.stride,
                             name)
        wanted = fx.wanted(*args, shape=LARGE_SHAPE, selection=selected,
                           pool_check=False)
        fx.assert_trace(self, actual, wanted)

    def test_only_selected_main_rows_are_decoded(self):
        args, wanted = fx.baseline(520, early_index=True)
        core = _require_shared_core(self)
        self.assertTrue(callable(getattr(core, "dequantize_main_kv", None)))
        real = core.dequantize_main_kv
        calls = []

        def decode(*values, **options):
            calls.append(values)
            return real(*values, **options)

        with patch.object(core, "dequantize_main_kv", side_effect=decode):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, wanted)
        selected = actual.output.selection.selected
        self.assertEqual(len(calls), len(selected))
        self.assertEqual(len(actual.candidates_bf16),
                         (WINDOW + len(selected)) * SHAPE[3])


class WiringFaultTests(unittest.TestCase):
    def test_qr_uses_x_actual_select_seam_changes_513_selection(self):
        args, base = fx.baseline(512)
        faulty, wrong_selected = _fault_want(args, "qr-uses-x")
        self.assertTrue(expected.selection_differs(faulty, base))
        owner, name = _select_target(self)
        real = getattr(owner, name)

        def wrong(prepared, qr, **options):
            return real(prepared, _prepared_inputs(prepared), **options)

        with patch.object(owner, name, side_effect=wrong):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, faulty)
        self.assertEqual(actual.output.selection.selected, wrong_selected)
        self.assertNotEqual(actual.output.selection.selected,
                            base["output"]["selection"]["selected"])

    def test_wrong_selected_and_omit_compressed_change_hidden(self):
        args, base = fx.baseline(7, mutation=True)
        for label in ("wrong-selected", "omit-compressed"):
            with self.subTest(fault=label):
                faulty, wrong_selected = _fault_want(args, label)
                self.assertTrue(expected.differs(faulty, base))
                with _inject_selection(wrong_selected):
                    actual = fx.run(*args, trace=True)
                fx.assert_trace(self, actual, faulty)
                self.assertNotEqual(actual.output.hidden_bf16,
                                    base["output"]["hidden_bf16"])

    def test_source_selection_misuse_changes_hidden(self):
        args, base = fx.baseline(520, mutation=True)
        source = fx.zero_indexer(SHAPE)
        self.assertNotEqual(source.wq_b.w_codes,
                            args[4].indexer.wq_b.w_codes)
        faulty, wrong_selected = _fault_want(
            args, "source-selection", source_indexer=source)
        self.assertTrue(expected.selection_differs(faulty, base))
        self.assertTrue(expected.differs(faulty, base))
        with _inject_selection(wrong_selected):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, faulty)
        self.assertNotEqual(actual.output.hidden_bf16,
                            base["output"]["hidden_bf16"])

    def test_wrong_global_mapping_changes_hidden(self):
        """Controlled compact-as-global +8 consumption, not a full pool run."""
        rows = 16385
        position = rows - 1
        blocks = tuple(block for block in range((rows + 7) // 8)
                       if block != 1)
        args, _payloads, slots = _virtual_case(
            position, blocks, mutation=True)
        selected = tuple(slots[index] for index in range(0, TOPK * 16, 16))
        correct_compact = tuple(slots.index(slot) for slot in selected)
        self.assertEqual(correct_compact, tuple(range(0, TOPK * 16, 16)))
        wrong_compact = tuple(index + 8 for index in correct_compact)
        self.assertLess(max(wrong_compact), len(slots))
        wrong_main_slots = tuple(slots[index] for index in wrong_compact)
        self.assertTrue(set(selected).isdisjoint(wrong_main_slots))

        # This controlled case alone uses a strong contrast: selected main rows
        # decode non-zero, every other pool row decodes zero.
        head_dim = LARGE_SHAPE[3]
        packed_stride, scale_stride = head_dim // 2, head_dim // 16
        selected_set = frozenset(selected)
        main_packed = VirtualHistory(
            rows * packed_stride, packed_stride, slots,
            lambda index: 0x77 if (index // packed_stride) in selected_set
            else 0x00,
            label="main_packed", strict=True)
        main_scales = VirtualHistory(
            rows * scale_stride, scale_stride, slots,
            lambda index: 0x38, label="main_scales", strict=True)
        history_value = impl.ReindexAttentionHistory(
            args[2].swa_bf16, main_packed, main_scales, args[2].index)
        args = (args[0], args[1], history_value, args[3], args[4])

        faulty = fx.wanted(
            *args, shape=LARGE_SHAPE, selection=selected,
            consumed_main_slots=wrong_main_slots, pool_check=False)
        correct = fx.wanted(
            *args, shape=LARGE_SHAPE, selection=selected,
            consumed_main_slots=selected, pool_check=False)
        self.assertNotEqual(faulty["candidates_bf16"],
                            correct["candidates_bf16"])
        self.assertNotEqual(faulty["output"]["hidden_bf16"],
                            correct["output"]["hidden_bf16"])
        with _inject_selection(selected):
            baseline = fx.run(*args, shape=LARGE_SHAPE, trace=True)
        fx.assert_trace(self, baseline, correct)

        real_compact = impl._compact_selected

        def wrong(slots_value, chosen):
            return tuple(index + 8
                         for index in real_compact(slots_value, chosen))

        with _inject_selection(selected), \
                patch.object(impl, "_compact_selected", side_effect=wrong):
            actual = fx.run(*args, shape=LARGE_SHAPE, trace=True)
        self.assertEqual(actual.output.selection.selected, selected)
        fx.assert_trace(self, actual, faulty)
        self.assertEqual(
            actual.indices,
            expected.expected_indices(position) +
            tuple((WINDOW - 1) + 1 + offset
                  for offset in range(len(selected))))
        self.assertEqual(actual.output.selection, baseline.output.selection)
        self.assertNotEqual(actual.output.hidden_bf16,
                            baseline.output.hidden_bf16)

    def test_constant_main_row_changes_hidden(self):
        args, base = fx.baseline(7, mutation=True)
        faulty, _ = _fault_want(args, "constant-main")
        self.assertTrue(expected.differs(faulty, base))
        with _fault_patch(self, "constant-main", args):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, faulty)
        self.assertNotEqual(actual.output.hidden_bf16,
                            base["output"]["hidden_bf16"])

    def test_stale_and_bypass_writeback(self):
        args, base = fx.baseline(7, mutation=False)
        for label in ("stale-current", "bypass-writeback"):
            with self.subTest(fault=label):
                faulty, _ = _fault_want(args, label)
                self.assertTrue(expected.differs(faulty, base))
                with _fault_patch(self, label, args):
                    actual = fx.run(*args, trace=True)
                fx.assert_trace(self, actual, faulty)
                # Seam detection only: current_kv/candidates differ, while the
                # delivered hidden is not claimed to change for this fixture.
                self.assertNotEqual(actual.output.current_kv_bf16,
                                    base["output"]["current_kv_bf16"])
                self.assertNotEqual(actual.candidates_bf16,
                                    base["candidates_bf16"])

    def test_inverse_base_rotation_seam(self):
        args, base = fx.baseline(7, mutation=False)
        faulty, _ = _fault_want(args, "inverse-base")
        self.assertTrue(expected.differs(faulty, base))
        with _fault_patch(self, "inverse-base", args):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, faulty)
        self.assertNotEqual(actual.output.hidden_bf16,
                            base["output"]["hidden_bf16"])

    def test_forward_base_rotation_seam(self):
        """Seam-only detection; final hidden is indistinguishable here."""
        args, base = fx.baseline(7, mutation=False)
        faulty, _ = _fault_want(args, "forward-base")
        self.assertTrue(expected.differs(faulty, base))
        with _fault_patch(self, "forward-base", args):
            actual = fx.run(*args, trace=True)
        fx.assert_trace(self, actual, faulty)
        self.assertNotEqual(actual.rotated_q_bf16,
                            base["rotated_q_bf16"])

    def test_unoffset_sparse_indices(self):
        """Only p=7; compare the wrong-core numerics without altering trace."""
        args, base = fx.baseline(7, mutation=False)
        faulty, _ = _fault_want(args, "unoffset-slots")
        self.assertTrue(expected.differs(faulty, base))
        source_rows = min(args[1], WINDOW - 1) + 1
        owner, name = _module_seam(
            self, ("sparse", "sparse_attention"), ("_evaluate",),
            "sparse evaluator")
        real = getattr(owner, name)
        captured = {}

        def capture(*values, **options):
            call = list(values)
            if len(call) > 3:
                indices = tuple(call[3])
                mapped = tuple(
                    index - source_rows if index >= source_rows else index
                    for index in indices)
                captured["trace_indices"] = indices
                captured["sparse_indices"] = mapped
                call[3] = mapped
                return real(*call, **options)
            indices = tuple(options["indices"])
            mapped = tuple(
                index - source_rows if index >= source_rows else index
                for index in indices)
            captured["trace_indices"] = indices
            captured["sparse_indices"] = mapped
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


class PrecheckTests(unittest.TestCase):
    def test_metadata_union_precedes_payload_reads(self):
        args = fx.fixture(3)
        roles = fx.payload_roles(args)
        for role, source in roles:
            variant = fx.replace_role(
                args, role, ExplodingPayload(len(source) + 1))
            with self.subTest(role=role, kind="wrong-length"):
                _guarded(self, variant, ValueError)
        for role, source in roles:
            if role == "main_scales":
                continue
            variant = fx.replace_role(
                args, role, ExplodingPayload(len(source)))
            variant = fx.replace_role(
                variant, "main_scales", args[2].main_scales[:-1])
            with self.subTest(role=role, kind="union"):
                _guarded(self, variant, ValueError)

    def test_payload_types_widths_and_finite_domains(self):
        args = fx.fixture(3)
        for role, source in fx.payload_roles(args):
            width = 16 if role in ("input", "swa", "q_norm", "kv_norm",
                                   "weights_proj", "wo_a") else (
                32 if role == "sink" else 8)
            invalid = [(True, TypeError), (None, TypeError),
                       (1.5, TypeError), (-1, ValueError),
                       (1 << width, ValueError)]
            if width == 16:
                invalid += [(INF16, ValueError), (NAN16, ValueError)]
            elif role == "main_scales":
                invalid += [(0x00, ValueError), (0x7F, ValueError),
                            (0xFF, ValueError)]
            elif role == "index_scales":
                invalid += [(0xFF, ValueError)]
            elif role in ("wq_a_codes", "wq_b_codes", "wkv_codes",
                          "index_wq_b_codes", "wo_b_codes"):
                invalid += [(0x7F, ValueError), (0xFF, ValueError)]
            elif role in ("wq_a_scales", "wq_b_scales", "wkv_scales",
                          "index_wq_b_scales", "wo_b_scales"):
                invalid += [(0xFF, ValueError)]
            elif role == "sink":
                invalid += [(INF32, ValueError), (NAN32, ValueError)]
            for bad, error in invalid:
                with self.subTest(role=role, value=bad):
                    _guarded(self, fx.replace_role(
                        args, role, tuple(source[:-1]) + (bad,)), error)
            for bad, error in ((object(), TypeError),
                               ((value for value in source), TypeError),
                               (tuple(source[:-1]), ValueError)):
                with self.subTest(role=role, container=type(bad).__name__):
                    _guarded(self, fx.replace_role(args, role, bad), error)
        view = memoryview(bytearray(2 * SHAPE[0])).cast(
            "H", shape=(SHAPE[0], 1))
        _guarded(self, fx.replace_role(args, "input", view), TypeError)

    def test_position_shape_descriptors_and_budget(self):
        args = fx.fixture(3)
        for position, error in ((True, TypeError), (False, TypeError),
                                (1.0, TypeError), (-1, ValueError),
                                (expected.CONTEXT, ValueError)):
            with self.subTest(position=position):
                _guarded(self, args[:1] + (position,) + args[2:], error)
        for index, replacement in (
                (2, object()), (3, object()), (4, object())):
            variant = list(args)
            variant[index] = replacement
            with self.subTest(index=index):
                _guarded(self, tuple(variant), TypeError)
        variants = (
            (dataclasses.replace(args[2], index=object()), TypeError),
            (dataclasses.replace(args[4], indexer=object()), TypeError),
            (dataclasses.replace(args[4], wq_a=object()), TypeError),
            (dataclasses.replace(args[4], wq_b=object()), TypeError),
            (dataclasses.replace(args[4], wkv=object()), TypeError),
            (dataclasses.replace(args[4], wo_a=object()), TypeError),
            (dataclasses.replace(args[4], wo_b=object()), TypeError),
        )
        for replacement, error in variants:
            with self.subTest(replacement=type(replacement).__name__):
                if hasattr(replacement, "wq_a") and not hasattr(
                        replacement, "swa_bf16"):
                    variant = args[:4] + (replacement,)
                else:
                    variant = args[:2] + (replacement,) + args[3:]
                _guarded(self, variant, error)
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
                _guarded(self, args, error, **{key: value})
        for trace in (None, 1, "yes"):
            with self.assertRaises(TypeError):
                fx.run(*args, trace=trace)

    def test_pool_position_rows_order_and_latest(self):
        args = fx.fixture(16)
        for attribute, bad, error in (
                ("position", True, TypeError), ("position", 8.0, TypeError),
                ("position", -1, ValueError), ("position", 15, ValueError),
                ("visible_rows", True, TypeError),
                ("visible_rows", 9.0, TypeError),
                ("visible_rows", 0, ValueError),
                ("visible_rows", 16, ValueError),
                ("visible_rows", 18, ValueError)):
            pool = dataclasses.replace(args[3], **{attribute: bad})
            with self.subTest(attribute=attribute, value=bad):
                _guarded(self, args[:3] + (pool, args[4]), error)
        for blocks, error in (
                ((0, 1), ValueError), ((0, 1, 2, 3), ValueError),
                ((0, 0, 2), ValueError), ((1, 0, 2), ValueError),
                ((0, 1, 3), ValueError), ((-1, 1, 2), ValueError),
                ((False, 1, 2), TypeError), ((0, 1.0, 2), TypeError),
                ((0, None, 2), TypeError), (object(), TypeError),
                ((value for value in (0, 1, 2)), TypeError)):
            pool = dataclasses.replace(args[3], blocks=blocks)
            with self.subTest(blocks=type(blocks).__name__):
                _guarded(self, args[:3] + (pool, args[4]), error)

    def test_missing_latest_rejected_before_history_read(self):
        rows = 16385
        position = rows - 1
        hidden, _, _, head_dim, _, _, _, index_dim = LARGE_SHAPE
        local_rows = min(position, WINDOW - 1)
        history_value = impl.ReindexAttentionHistory(
            ExplodingPayload(local_rows * head_dim),
            ExplodingPayload(rows * head_dim // 2),
            ExplodingPayload(rows * head_dim // 16),
            FullIndexerHistory(
                ExplodingPayload(rows * index_dim // 2),
                ExplodingPayload(rows * index_dim // 32)),
        )
        pool = CandidatePool(position, rows, tuple(range(2048)))
        args = (fx.sequence(hidden, _ANCHORS), position, history_value, pool,
                fx.params(LARGE_SHAPE))
        with self.assertRaisesRegex(ValueError, "latest"):
            fx.run(*args, shape=LARGE_SHAPE)

    def test_all_pool_main_scales_checked_even_unselected(self):
        args, base = fx.baseline(520, early_index=True)
        self.assertNotIn(520, base["output"]["selection"]["selected"])
        scales = list(args[2].main_scales)
        scales[-4:] = [0x7F] * 4
        variant = (args[0], args[1],
                   dataclasses.replace(args[2], main_scales=tuple(scales)),
                   args[3], args[4])
        _guarded(self, variant, ValueError)

    def test_index_scale_255_and_infinite_reconstruction_rejected(self):
        args = fx.fixture(8)
        packed = list(args[2].index.packed)
        scales = list(args[2].index.scales)
        packed[-32:] = [0x77] * 32
        scales[-2:] = [0xFE] * 2
        infinite = (args[0], args[1],
                    dataclasses.replace(
                        args[2],
                        index=dataclasses.replace(
                            args[2].index, packed=tuple(packed),
                            scales=tuple(scales))),
                    args[3], args[4])
        _guarded(self, infinite, ValueError)
        scales[-2:] = [0xFF] * 2
        nan_scale = (args[0], args[1],
                     dataclasses.replace(
                         args[2],
                         index=dataclasses.replace(
                             args[2].index, packed=tuple(packed),
                             scales=tuple(scales))),
                     args[3], args[4])
        _guarded(self, nan_scale, ValueError)

    def test_all_weights_and_late_output_weights_prechecked(self):
        args = fx.fixture(3)
        for role, bad, error in (
                ("wo_a", (INF16,) + args[4].wo_a.weight_bf16[1:], ValueError),
                ("wo_a", args[4].wo_a.weight_bf16[:-1], ValueError),
                ("wo_a", object(), TypeError),
                ("wo_b_codes", (0x7F,) + args[4].wo_b.w_codes[1:], ValueError),
                ("wo_b_scales", (0xFF,) + args[4].wo_b.scale_b[1:],
                 ValueError)):
            with self.subTest(role=role):
                _guarded(self, fx.replace_role(args, role, bad), error)

    def test_snapshots_survive_project_stage_mutation(self):
        args, wanted = fx.baseline(3)
        roles = fx.payload_roles(args)
        core = _require_shared_core(self)
        real = core._project

        for trace in (False, True):
            with self.subTest(trace=trace):
                sources = [list(values) for _, values in roles]
                variant = args
                for (role, _), source in zip(roles, sources):
                    variant = fx.replace_role(variant, role, source)
                fired = []

                def project(*values, **options):
                    result = real(*values, **options)
                    if not fired:
                        fired.append(True)
                        for source in sources:
                            source[:] = [0xFF] * len(source)
                    return result

                with patch.object(core, "_project", side_effect=project):
                    actual = fx.run(*variant, trace=trace)
                self.assertTrue(fired)
                (fx.assert_trace if trace else fx.assert_output)(
                    self, actual, wanted)

    def test_cross_call_resnapshots_descriptors(self):
        args = fx.fixture(3)
        codes = list(args[4].wq_a.w_codes)
        variant = fx.replace_role(args, "wq_a_codes", codes)
        first = fx.run(*variant, trace=True)
        self.assertEqual(first.qr_bf16, fx.run(*args, trace=True).qr_bf16)
        codes[-1] = 0x7F
        with self.assertRaises(ValueError):
            fx.run(*variant)
        self.assertEqual(first.qr_bf16, fx.run(*args, trace=True).qr_bf16)

    def test_each_consumed_payload_is_snapshotted_once(self):
        args = fx.fixture(3)
        roles = fx.payload_roles(args)
        slots = expected.pool_slots(3, args[3])
        strides = {
            "main_packed": SHAPE[3] // 2,
            "main_scales": SHAPE[3] // 16,
            "index_packed": SHAPE[7] // 2,
            "index_scales": SHAPE[7] // 32,
        }
        for trace in (False, True):
            sources = [OnePassPayload(values) for _, values in roles]
            variant = args
            for (role, _), source in zip(roles, sources):
                variant = fx.replace_role(variant, role, source)
            actual = fx.run(*variant, trace=trace)
            (fx.assert_trace if trace else fx.assert_output)(
                self, actual, fx.baseline(3)[1])
            for (role, _), source in zip(roles, sources):
                if role in strides:
                    expected_reads = len(slots) * strides[role]
                elif role == "pool_blocks":
                    expected_reads = len(args[3].blocks)
                else:
                    expected_reads = len(
                        dict(roles)[role])
                self.assertEqual(source.reads, expected_reads, role)


class RuntimeTests(unittest.TestCase):
    def test_late_inverse_or_projection_failure_publishes_nothing(self):
        args, _ = fx.baseline(3)
        owner, name = _module_seam(
            self, ("rope",), ("_evaluate",), "rope evaluator")
        real = getattr(owner, name)

        def inverse_failure(*values, **options):
            if options.get("inverse", False):
                raise ValueError("P0059 late inverse failure")
            return real(*values, **options)

        for trace in (False, True):
            with self.subTest(stage="inverse", trace=trace):
                with patch.object(owner, name, side_effect=inverse_failure), \
                        patch.object(impl, "ReindexAttentionSelection",
                                     side_effect=PartialResultPublished(
                                         "selection")), \
                        patch.object(impl, "ReindexAttentionOutput",
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "ReindexAttentionTrace",
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaisesRegex(
                            ValueError, "late inverse failure"):
                        fx.run(*args, trace=trace)

        output_owner, output_name = _module_seam(
            self, ("output_projection",), ("_evaluate",),
            "output-projection evaluator")

        def projection_failure(*values, **options):
            raise ValueError("P0059 late output-projection failure")

        for trace in (False, True):
            with self.subTest(stage="projection", trace=trace):
                with patch.object(output_owner, output_name,
                                  side_effect=projection_failure), \
                        patch.object(impl, "ReindexAttentionSelection",
                                     side_effect=PartialResultPublished(
                                         "selection")), \
                        patch.object(impl, "ReindexAttentionOutput",
                                     side_effect=PartialResultPublished(
                                         "output")), \
                        patch.object(impl, "ReindexAttentionTrace",
                                     side_effect=PartialResultPublished(
                                         "trace")):
                    with self.assertRaisesRegex(
                            ValueError, "late output-projection failure"):
                        fx.run(*args, trace=trace)

    def test_authentication_and_stage_failures_propagate(self):
        args, _ = fx.baseline(3)
        core = _require_shared_core(self)
        select_owner, select_name = _select_target(self)
        for stage, error in (("select", ArithmeticError),
                             ("project", ValueError)):
            with self.subTest(stage=stage, error=error.__name__):
                with contextlib.ExitStack() as stack:
                    if stage == "select":
                        stack.enter_context(patch.object(
                            select_owner, select_name, side_effect=error))
                    else:
                        stack.enter_context(patch.object(
                            core, "_project", side_effect=error))
                    stack.enter_context(patch.object(
                        impl, "ReindexAttentionOutput",
                        side_effect=PartialResultPublished("output")))
                    stack.enter_context(patch.object(
                        impl, "ReindexAttentionTrace",
                        side_effect=PartialResultPublished("trace")))
                    for trace in (False, True):
                        with self.assertRaises(error):
                            fx.run(*args, trace=trace)

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        args, _ = fx.baseline(3)
        owner, name = _module_seam(
            self, ("rope",), ("_evaluate",), "rope evaluator")
        real = getattr(owner, name)

        def inverse_failure(*values, **options):
            if options.get("inverse", False):
                raise ValueError("P0059 runtime failure")
            return real(*values, **options)

        for kind in ("success", "rejection", "runtime"):
            sources = [list(values) for _, values in fx.payload_roles(args)]
            variant = args
            for (role, _), source in zip(fx.payload_roles(args), sources):
                variant = fx.replace_role(variant, role, source)
            if kind == "rejection":
                sources[3][-4] = 0x7F
            before = tuple(tuple(source) for source in sources)
            with self.subTest(kind=kind):
                if kind == "success":
                    fx.run(*variant)
                elif kind == "rejection":
                    with self.assertRaises(ValueError):
                        fx.run(*variant)
                else:
                    with patch.object(owner, name, side_effect=inverse_failure):
                        with self.assertRaises(ValueError):
                            fx.run(*variant)
                self.assertEqual(
                    tuple(tuple(values)
                          for _, values in fx.payload_roles(variant)),
                    before)


class ContractTests(unittest.TestCase):
    def test_public_types_and_trace_have_only_contracted_fields(self):
        args, _ = fx.baseline(3)
        traced = fx.run(*args, trace=True)
        self.assertEqual(
            fx.frozen_fields(args[2]),
            ("swa_bf16", "main_packed", "main_scales", "index"))
        self.assertEqual(
            fx.frozen_fields(args[4]),
            ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
             "kv_norm_weight_bf16", "indexer", "wo_a", "wo_b", "sink_bits"))
        self.assertEqual(fx.frozen_fields(traced), expected.TRACE_FIELDS)
        self.assertEqual(fx.frozen_fields(traced.output), expected.OUTPUT_FIELDS)
        self.assertEqual(fx.frozen_fields(traced.output.selection),
                         expected.SELECTION_FIELDS)
        for value in (args[2], args[4], traced, traced.output,
                      traced.output.selection):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(value, fx.frozen_fields(value)[0], None)
        self.assertIs(type(traced.output.selection.selected), tuple)
        self.assertTrue(all(type(slot) is int
                            for slot in traced.output.selection.selected))

    def test_public_wrappers_route_full_shape(self):
        sentinel = object()
        args = tuple(object() for _ in range(5))
        for entry, trace in ((impl.reindex_attention, False),
                             (impl.trace_reindex_attention, True)):
            with patch.object(impl, "_reindex_attention",
                              return_value=sentinel) as core:
                self.assertIs(entry(*args), sentinel)
                core.assert_called_once()
                called = core.call_args
                self.assertEqual(called.args, args)
                self.assertEqual(called.kwargs.get("shape"), MODEL_SHAPE)
                self.assertIs(called.kwargs.get("trace"), trace)


class HandoffTests(unittest.TestCase):
    def test_small_source_ratio1_kv_and_formal_pool_handoff(self):
        """Real ratio1_kv rows and a formal source pool feed the new consumer."""
        dim, q_rank, heads, index_dim = 32, 32, 2, 64
        row_base = shared_fixture.ratio1_fixture(
            dim=dim, head_dim=64, index_head_dim=index_dim,
            position=0, offset=1)[2]
        row_params = row_impl.Ratio1KvParams(**{
            field.name: getattr(row_base, field.name)
            for field in dataclasses.fields(row_base)})
        source_params = shared_fixture.candidate_fixture(
            dim=dim, q_rank=q_rank, heads=heads,
            index_head_dim=index_dim, position=0)[4]
        wq_a_source = fin._fp8_matrix(q_rank, dim, 3)
        norm_source = (0x3F80,) * q_rank
        consumer_params = fx.params(SHAPE)
        main_packed, main_scales, index_packed, index_scales = [], [], [], []
        swa = ()
        for position in (0, 1):
            with self.subTest(position=position):
                x_source = shared_fixture.candidate_fixture(
                    position=position, offset=1 + position)[0]
                row = row_impl._ratio1_kv(
                    x_source, position, row_params, dim=dim, head_dim=64,
                    index_head_dim=index_dim)
                main_packed.extend(row.main_packed)
                main_scales.extend(row.main_scales)
                index_packed.extend(row.index_packed)
                index_scales.extend(row.index_scales)
                history_value = impl.ReindexAttentionHistory(
                    swa, tuple(main_packed), tuple(main_scales),
                    FullIndexerHistory(tuple(index_packed),
                                       tuple(index_scales)))
                qr_source = rms_norm(fp8_linear(x_source, wq_a_source),
                                     norm_source)
                produced = candidate_impl._candidate_indexer(
                    x_source, qr_source, position, history_value.index,
                    source_params, dim=dim, q_rank=q_rank, heads=heads,
                    index_head_dim=index_dim)
                pool = produced.pool
                wanted = fx.wanted(x_source, position, history_value, pool,
                                   consumer_params)
                actual = fx.run(x_source, position, history_value, pool,
                                consumer_params, trace=True)
                fx.assert_trace(self, actual, wanted)
                self.assertEqual((pool.position, pool.visible_rows),
                                 (position, position + 1))
                self.assertEqual(pool.blocks,
                                 fx.make_pool(position).blocks)
                swa = actual.output.current_kv_bf16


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

    def test_no_accelerator_initialization_and_env_a(self):
        for name in ("torch", "tilelang", "triton", "cupy"):
            self.assertNotIn(name, sys.modules)
        self.assertEqual((sys.platform, platform.machine(),
                          platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(self.Fenv), self.Fenv.mxcsr.offset),
                         (32, 28))

    def test_representative_controls_sticky_and_decimal_survive(self):
        """Python-level control/sticky/Decimal only; not a full MXCSR claim."""
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(self.Fenv),)
            function.restype = ctypes.c_int
        args, wanted = fx.baseline(3)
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
                before_decimal = self.decimal_state(context)
                for controls in (0x0000, 0x2000, 0x4000, 0x6000, 0x8040):
                    for sticky in (0, 0x3F):
                        setting = self.Fenv.from_buffer_copy(bytes(saved))
                        setting.mxcsr = 0x1F80 | controls | sticky
                        setting.control = ((setting.control & ~0xC00) |
                                           ((controls >> 3) & 0xC00) | 0x3F)
                        setting.status = (setting.status & ~0x3F) | sticky
                        if library.fesetenv(ctypes.byref(setting)):
                            failures.append((controls, sticky, "set failed"))
                            continue
                        before = self.Fenv()
                        library.fegetenv(ctypes.byref(before))
                        outcome = fx.run(*args, trace=True)
                        after = self.Fenv()
                        library.fegetenv(ctypes.byref(after))
                        if (after.mxcsr & ~0x3F, after.control) != \
                                (before.mxcsr & ~0x3F, before.control):
                            failures.append((controls, sticky, "control changed"))
                        if after.mxcsr & sticky != sticky or \
                                after.status & sticky != sticky:
                            failures.append((controls, sticky, "sticky cleared"))
                        if self.decimal_state(context) != before_decimal:
                            failures.append((controls, sticky, "Decimal changed"))
                        try:
                            fx.assert_trace(self, outcome, wanted)
                        except AssertionError as assertion:
                            failures.append((controls, sticky, str(assertion)))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [], repr(failures))


class HarnessTests(unittest.TestCase):
    def test_positive_control_selects_and_emits_one_summary(self):
        class Selected(unittest.TestCase):
            ran = False

            def test_selected_positive_control(self):
                type(self).ran = True

        Selected.ran = False
        control = fx.make_main(MARKER, {"all": (Selected,)}, "P0059 control")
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
                (("__p0059_no_match__",), ["__p0059_no_match__"]),
                (("test_selected_positive_control", "__p0059_no_match__"),
                 ["__p0059_no_match__"])):
            Selected.ran = False
            control = fx.make_main(MARKER, {"all": (Selected,)}, "P0059 control")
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

    def test_summary_target_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            sentinel = b'{"sentinel": true}\n'
            path.write_bytes(sentinel)

            class Selected(unittest.TestCase):
                def test_selected_positive_control(self):
                    pass

            control = fx.make_main(MARKER, {"all": (Selected,)}, "P0059 control")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                with self.assertRaises(FileExistsError):
                    control(["--suite", "all",
                             "--case", "test_selected_positive_control",
                             "--json", "--summary", str(path)])
            self.assertEqual(path.read_bytes(), sentinel)

    def test_error_and_skip_controls_are_nonzero(self):
        class ErrorCase(unittest.TestCase):
            def test_error(self):
                raise RuntimeError("P0059 error control")

        class SkipCase(unittest.TestCase):
            def test_skip(self):
                self.skipTest("P0059 skip control")

        for case, status in ((ErrorCase, "error"), (SkipCase, "skip")):
            control = fx.make_main(MARKER, {"all": (case,)}, "P0059 control")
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
    "all": (NumericTests, ControlledPoolTests, WiringFaultTests, PrecheckTests,
            RuntimeTests, ContractTests, HandoffTests, EnvironmentTests,
            HarnessTests),
    "combination": (NumericTests, ControlledPoolTests, WiringFaultTests,
                    HandoffTests),
    "contract": (PrecheckTests, RuntimeTests, ContractTests),
    "environment": (EnvironmentTests,),
    "harness": (HarnessTests,),
}


if __name__ == "__main__":
    sys.exit(fx.make_main(
        MARKER, SUITES,
        "P0059 Reindex attention Python-reference acceptance")())
