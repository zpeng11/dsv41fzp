#!/usr/bin/env python3
"""P0060 ratio-1 Reuse main-attention Python-reference acceptance.

Truth comes only from ``tests/attn/ratio1_reuse_attention_expected.py``, which
composes accepted test-side expectations and owns the ratio-1 selection,
read-domain and seam facts.  Small private shapes carry the real arithmetic;
the public full-model entry is only routed, never evaluated with dense weights.

Coverage: public routing, p=0/1/7/8 and 126..129, N=511/512/513/521, a
non-contiguous virtual selection and the maximum-context bound, unselected
illegal payload that is never read, selected illegal payload rejected before
projection/consumption, metadata-before-payload ordering, snapshots, formal
Full/Reindex adapter identity and rejection, completed wrong-seam arithmetic,
injected late failure and representative control/Decimal preservation.

Entry points:
    python3 tests/attn/test_ratio1_reuse_attention.py -v
    python3 tests/attn/test_ratio1_reuse_attention.py -k Numeric -v
    python3 tests/attn/test_ratio1_reuse_attention.py -k Handoff -v

No timing or full-shape performance claim is made here.
"""

import argparse
import ast
import contextlib
import ctypes
import dataclasses
import decimal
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

import candidate_indexer_fixture as shared_fixture  # noqa: E402
import ratio1_attention_fixture as ratio1_fixture  # noqa: E402
import ratio1_reuse_attention_expected as expected  # noqa: E402
import ratio1_reuse_attention_fixture as fx  # noqa: E402
import reindex_attention_fixture as reindex_fixture  # noqa: E402
from ref import _reuse_compressed_attention_core as core_impl  # noqa: E402
from ref import ratio1_attention as ratio1_impl  # noqa: E402
from ref import ratio1_kv as row_impl  # noqa: E402
from ref import ratio1_reuse_attention as impl  # noqa: E402
from ref import reindex_attention as reindex_impl  # noqa: E402
from ref import reuse_compressed_attention as old_reuse_impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.compressed_attention_selection import (  # noqa: E402
    CompressedAttentionSelection,
)
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.fp8_linear import FP8Matrix  # noqa: E402

SHAPE = fx.SHAPE
SHAPE_SINGLE = fx.SHAPE_SINGLE
MODEL_SHAPE = fx.MODEL_SHAPE
WINDOW, TOPK, CONTEXT = fx.WINDOW, fx.TOPK, fx.CONTEXT
INF16, INF32 = fx.INF16, fx.INF32
NAN16, NAN32 = fx.NAN16, fx.NAN32
HEAD_DIM = SHAPE[3]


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
        if isinstance(index, slice):
            values = self.values[index]
            self.reads += len(values)
            return values
        value = self.values[index]
        self.reads += 1
        return value


class ShrinkingPayload(Sequence):
    def __init__(self, values):
        self.values = tuple(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]

    def __iter__(self):
        return iter(self.values[:-1])


class VirtualHistory(Sequence):
    """Instrumented main history that only admits reads inside selected slots.

    ``strict`` fails on any outside access; the non-strict mode returns an
    illegal encoding and records the access.  This is an instrument for the
    read-domain tests, not a promise that arbitrary sequences are supported.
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
                    f"{self.label} read a non-selected history payload")
            self.outside_reads.append(index)
            return self.outside_value
        self.reads[index] = self.reads.get(index, 0) + 1
        return self.value_fn(index)

    def __iter__(self):
        raise AssertionError(f"{self.label} was iterated as a full history")


def _dedupe(targets):
    seen, result = set(), []
    for owner, name in targets:
        key = (id(owner), name)
        if key not in seen:
            seen.add(key)
            result.append((owner, name))
    return result


def _callable_owners(name):
    return [owner for owner in (impl, core_impl)
            if callable(getattr(owner, name, None))]


def _module_aliases(alias):
    result, seen = [], set()
    for owner in (impl, core_impl):
        module = getattr(owner, alias, None)
        if module is not None and not callable(module) and id(module) not in seen:
            result.append(module)
            seen.add(id(module))
    return result


def _precheck_targets(test=None):
    targets = []
    for name in ("_project", "_consume"):
        targets.extend((owner, name) for owner in _callable_owners(name))
    for name in ("fp8_linear", "rms_norm", "act_quant"):
        for owner in _callable_owners(name):
            targets.append((owner, name))
    for alias, names in (
            ("rope", ("_evaluate",)), ("sparse", ("_evaluate",)),
            ("output_projection", ("_evaluate",)), ("swa", ("_indices",))):
        for module in _module_aliases(alias):
            for name in names:
                if callable(getattr(module, name, None)):
                    targets.append((module, name))
    targets = _dedupe(targets)
    if not targets:
        message = "the ratio-1 Reuse core exposes no numeric seam to disable"
        if test is not None:
            test.fail(message)
        raise AssertionError(message)
    return targets


def _guarded(test, args, error, **options):
    with contextlib.ExitStack() as stack:
        for owner, name in _precheck_targets(test):
            stack.enter_context(patch.object(
                owner, name, side_effect=PrematureEvaluation(name)))
        for observe in (False, True):
            with test.subTest(observe=observe):
                with test.assertRaises(error):
                    fx.run(*args, observe=observe, **options)


def _patch_named(stack, name, side_effect, test=None):
    owners = _callable_owners(name)
    if not owners:
        message = f"the ratio-1 Reuse core exposes no {name!r} seam"
        if test is not None:
            test.fail(message)
        raise AssertionError(message)
    for owner in owners:
        stack.enter_context(patch.object(owner, name, side_effect=side_effect))


@contextlib.contextmanager
def _fault_patch(test, label, args, *, shape=SHAPE, consumed_slots=None,
                 source_swa=None):
    """Patch one completed-wrong seam; the call is expected to finish."""
    _, position, history_value, _selection, _params = args
    head_dim = shape[3]
    local_rows = min(position, WINDOW - 1)
    source_rows = local_rows + 1
    with contextlib.ExitStack() as stack:
        if label in ("omit-compressed", "wrong-slot", "source-local-kv"):
            owners = _callable_owners("_consume")
            if not owners:
                test.fail("the ratio-1 Reuse core exposes no _consume seam")
            for owner in owners:
                real = getattr(owner, "_consume")

                def replacement(*values, _real=real, _label=label,
                                _consumed=consumed_slots,
                                _source=source_swa, **options):
                    call = list(values)
                    if _label == "omit-compressed":
                        if len(call) > 5:
                            call[5] = ()
                        else:
                            options["selected"] = ()
                    elif _label == "wrong-slot":
                        if len(call) > 5:
                            call[5] = _consumed
                        else:
                            options["selected"] = _consumed
                    else:
                        if len(call) > 1:
                            call[1] = _source
                        else:
                            options["local_history"] = _source
                    return _real(*call, **options)

                stack.enter_context(patch.object(
                    owner, "_consume", side_effect=replacement))
        elif label == "constant-main":
            def constant(*values, **options):
                del values, options
                return SimpleNamespace(data=(0x3F80,) * head_dim)

            _patch_named(stack, "dequantize_main_kv", constant, test)
        elif label == "stale-current":
            if local_rows == 0:
                test.fail("the stale-current fault needs a local row")
            stale = tuple(history_value.swa_bf16[
                (local_rows - 1) * head_dim:local_rows * head_dim])

            def stale_row(*values, **options):
                del values, options
                return SimpleNamespace(data=stale)

            _patch_named(stack, "dequantize_swa", stale_row, test)
        elif label == "bypass-writeback":
            quant_owners = _callable_owners("act_quant")
            dequant_owners = _callable_owners("dequantize_swa")
            if not quant_owners or not dequant_owners:
                test.fail("bypass-writeback needs act_quant and dequantize_swa")
            real_quant = getattr(quant_owners[0], "act_quant")
            real_dequant = getattr(dequant_owners[0], "dequantize_swa")
            recorded = {}

            def quantize(values):
                recorded["rotated"] = tuple(values)
                return real_quant(values)

            def dequantize(*values, **options):
                if "rotated" in recorded:
                    return SimpleNamespace(data=recorded["rotated"])
                return real_dequant(*values, **options)

            for owner in quant_owners:
                stack.enter_context(patch.object(
                    owner, "act_quant", side_effect=quantize))
            for owner in dequant_owners:
                stack.enter_context(patch.object(
                    owner, "dequantize_swa", side_effect=dequantize))
        elif label in ("forward-base", "inverse-base"):
            modules = _module_aliases("rope")
            if not modules:
                test.fail("the ratio-1 Reuse core exposes no rope seam")
            target_inverse = label == "inverse-base"
            for module in modules:
                real = getattr(module, "_evaluate")

                def rotated(*values, _real=real, _target=target_inverse,
                            **options):
                    inverse = bool(options.get("inverse", False))
                    if inverse == _target:
                        call = list(values)
                        if len(call) > 1:
                            call[1] = "base"
                        else:
                            options["profile"] = "base"
                        return _real(*call, **options)
                    return _real(*values, **options)

                stack.enter_context(patch.object(
                    module, "_evaluate", side_effect=rotated))
        elif label == "unoffset-slots":
            modules = _module_aliases("sparse")
            if not modules:
                test.fail("the ratio-1 Reuse core exposes no sparse seam")
            for module in modules:
                real = getattr(module, "_evaluate")

                def sparse(*values, _real=real, **options):
                    call = list(values)
                    if len(call) > 3:
                        call[3] = tuple(
                            index - source_rows if index >= source_rows
                            else index for index in call[3])
                    elif "indices" in options:
                        options["indices"] = tuple(
                            index - source_rows if index >= source_rows
                            else index for index in options["indices"])
                    return _real(*call, **options)

                stack.enter_context(patch.object(
                    module, "_evaluate", side_effect=sparse))
        else:
            test.fail(f"unknown ratio-1 Reuse fault {label!r}")
        yield


@contextlib.contextmanager
def _inverse_failure(message="P0060 injected inverse failure"):
    modules = _module_aliases("rope")
    if not modules:
        raise AssertionError("the ratio-1 Reuse core exposes no rope seam")
    with contextlib.ExitStack() as stack:
        for module in modules:
            real = getattr(module, "_evaluate")

            def replacement(*values, _real=real, **options):
                if options.get("inverse", False):
                    raise ValueError(message)
                return _real(*values, **options)

            stack.enter_context(patch.object(
                module, "_evaluate", side_effect=replacement))
        yield


_HANDOFF = {}


def _handoff_case():
    """Actual ratio1_kv rows plus formal Full/Reindex results at p=1."""
    if "small" in _HANDOFF:
        return _HANDOFF["small"]
    dim, q_rank, heads, head_dim, index_dim = 32, 32, 2, 64, 64
    base = shared_fixture.ratio1_fixture(
        dim=dim, head_dim=head_dim, index_head_dim=index_dim,
        position=0, offset=1)[2]
    row_params = row_impl.Ratio1KvParams(**{
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(base)})
    main_packed, main_scales, index_packed, index_scales = [], [], [], []
    x_source = None
    for position in (0, 1):
        x_source = shared_fixture.candidate_fixture(
            position=position, offset=1 + position)[0]
        row = row_impl._ratio1_kv(
            x_source, position, row_params, dim=dim, head_dim=head_dim,
            index_head_dim=index_dim)
        main_packed.extend(row.main_packed)
        main_scales.extend(row.main_scales)
        index_packed.extend(row.index_packed)
        index_scales.extend(row.index_scales)
    position = 1
    swa = ratio1_fixture.local_history(position, head_dim, 1)
    ratio1_history = ratio1_fixture.HISTORY_TYPE(
        swa, tuple(main_packed), tuple(main_scales),
        FullIndexerHistory(tuple(index_packed), tuple(index_scales)))
    ratio1_params = ratio1_fixture.params(ratio1_fixture.SHAPE)
    full = ratio1_impl._ratio1_attention(
        x_source, position, ratio1_history, ratio1_params,
        shape=ratio1_fixture.SHAPE, trace=False)
    full_trace = ratio1_impl._ratio1_attention(
        x_source, position, ratio1_history, ratio1_params,
        shape=ratio1_fixture.SHAPE, trace=True)
    reindex_history = reindex_fixture.reindex_history(ratio1_history)
    reindex_params = reindex_fixture.reindex_params(ratio1_params)
    reindex = reindex_impl._reindex_attention(
        x_source, position, reindex_history, full.selection.pool,
        reindex_params, shape=ratio1_fixture.SHAPE, trace=False)
    reindex_trace = reindex_impl._reindex_attention(
        x_source, position, reindex_history, full.selection.pool,
        reindex_params, shape=ratio1_fixture.SHAPE, trace=True)
    reuse_history = fx.HISTORY_TYPE(
        swa, tuple(main_packed), tuple(main_scales))
    reuse_params = fx.params(SHAPE)
    _HANDOFF["small"] = SimpleNamespace(
        x=x_source, position=position, ratio1_history=ratio1_history,
        full=full, full_trace=full_trace, reindex=reindex,
        reindex_trace=reindex_trace, reuse_history=reuse_history,
        reuse_params=reuse_params)
    return _HANDOFF["small"]


_LARGE = {}


def _large_formal_case():
    """Formal Full/Reindex selections at N=513; Reindex uses zero retrieval."""
    if "large" in _LARGE:
        return _LARGE["large"]
    position = 512
    x, _, history_value, params = ratio1_fixture.fixture(position)
    full = ratio1_impl._ratio1_attention(
        x, position, history_value, params,
        shape=ratio1_fixture.SHAPE, trace=False)
    reindex_history = reindex_fixture.reindex_history(history_value)
    reindex_params = reindex_fixture.reindex_params(params)
    index_heads, index_dim = ratio1_fixture.SHAPE[6], ratio1_fixture.SHAPE[7]
    hidden, q_rank = ratio1_fixture.SHAPE[0], ratio1_fixture.SHAPE[1]
    n = index_heads * index_dim
    zero_indexer = FullIndexerParams(
        FP8Matrix(n, q_rank, (0,) * (n * q_rank),
                  (127,) * ((n // 32) * (q_rank // 32))),
        (0,) * (index_heads * hidden),
    )
    reindex_params = dataclasses.replace(reindex_params, indexer=zero_indexer)
    reindex = reindex_impl._reindex_attention(
        x, position, reindex_history, full.selection.pool,
        reindex_params, shape=ratio1_fixture.SHAPE, trace=False)
    reuse_history = fx.HISTORY_TYPE(
        history_value.swa_bf16, history_value.main_packed,
        history_value.main_scales)
    reuse_params = fx.params(SHAPE)
    _LARGE["large"] = SimpleNamespace(
        x=x, position=position, full=full, reindex=reindex,
        reuse_history=reuse_history, reuse_params=reuse_params)
    return _LARGE["large"]


_SENSITIVE_FAULT = {}
_SENSITIVE_ACTUAL = {}


def _sensitive_fault_case(*, distinct=False, position=1):
    """Test-only low-amplitude main material with zero-Q strong output.

    The main rows are synthetic and are not claimed to be ratio1_kv output.
    Common main rows are zero so the local/current branch keeps weight; the
    wrong-slot variant uses small distinct rows so changing the consumed
    multiset is visible.
    """
    key = (distinct, position)
    if key in _SENSITIVE_FAULT:
        return _SENSITIVE_FAULT[key]
    rows = position + 1
    packed_stride, scale_stride = HEAD_DIM // 2, HEAD_DIM // 16
    if distinct:
        patterns = (0x00, 0x11, 0x22, 0x33)
        main_packed = tuple(
            patterns[row % len(patterns)]
            for row in range(rows) for _ in range(packed_stride))
    else:
        main_packed = (0,) * (rows * packed_stride)
    main_scales = (0x30,) * (rows * scale_stride)
    history_value = fx.HISTORY_TYPE(
        fx.local_rows(position, HEAD_DIM, 0),
        main_packed, main_scales)
    args = (fx.input_token(position), position, history_value,
            fx.selection(position), fx.mutation_params(SHAPE))
    _SENSITIVE_FAULT[key] = (args, fx.wanted(*args))
    return _SENSITIVE_FAULT[key]


class NumericTests(unittest.TestCase):
    def test_first_position_single_local_slot_and_current_row(self):
        args, wanted = fx.baseline(0)
        traced = fx.run(*args, observe=True)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(traced.indices, (0, 1))
        self.assertEqual(traced.candidates_bf16[:HEAD_DIM],
                         traced.output.current_kv_bf16)
        self.assertEqual(
            traced.candidates_bf16[HEAD_DIM:],
            expected.decode_main_row(args[2], 0, HEAD_DIM))
        self.assertEqual(len(traced.output.hidden_bf16), SHAPE[0])
        self.assertEqual(len(traced.output.current_kv_bf16), HEAD_DIM)

    def test_positions_zero_one_seven_eight(self):
        for position in (0, 1, 7, 8):
            with self.subTest(position=position):
                args, wanted = fx.baseline(position)
                traced = fx.run(*args, observe=True)
                fx.assert_trace(self, traced, wanted)
                rows = position + 1
                local_rows = min(position, WINDOW - 1)
                source_rows = local_rows + 1
                selected = wanted["selected"]
                self.assertEqual(len(selected), min(TOPK, rows))
                self.assertEqual(selected, tuple(sorted(set(selected))))
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                self.assertEqual(
                    traced.indices,
                    expected.expected_indices(position) +
                    tuple(source_rows + offset
                          for offset in range(len(selected))))
                self.assertEqual(len(args[2].main_packed),
                                 rows * HEAD_DIM // 2)
                self.assertEqual(len(args[2].main_scales),
                                 rows * HEAD_DIM // 16)

    def test_window_boundaries_126_to_129(self):
        for position in (126, 127, 128, 129):
            with self.subTest(position=position):
                args, wanted = fx.baseline(position)
                traced = fx.run(*args, observe=True)
                fx.assert_trace(self, traced, wanted)
                local_rows = min(position, WINDOW - 1)
                source_rows = local_rows + 1
                selected = wanted["selected"]
                self.assertEqual(
                    traced.candidates_bf16[:local_rows * HEAD_DIM],
                    tuple(args[2].swa_bf16))
                self.assertEqual(
                    traced.candidates_bf16[local_rows * HEAD_DIM:
                                           source_rows * HEAD_DIM],
                    traced.output.current_kv_bf16)
                self.assertEqual(
                    traced.indices,
                    expected.expected_indices(position) +
                    tuple(source_rows + offset
                          for offset in range(len(selected))))
                self.assertEqual(len(traced.candidates_bf16),
                                 (source_rows + len(selected)) * HEAD_DIM)
                if position >= WINDOW:
                    self.assertEqual(source_rows, WINDOW)

    def test_topk_boundaries_511_512_513_521(self):
        for position in (510, 511, 512, 520):
            with self.subTest(position=position):
                args, wanted = fx.baseline(position)
                traced = fx.run(*args, observe=True)
                fx.assert_trace(self, traced, wanted)
                rows = position + 1
                selected = wanted["selected"]
                self.assertEqual(len(selected), min(TOPK, rows))
                if rows > TOPK:
                    self.assertEqual(selected, tuple(range(TOPK)))
                    excluded = TOPK
                    excluded_row = expected.decode_main_row(
                        args[2], excluded, HEAD_DIM)
                    compressed = traced.candidates_bf16[
                        WINDOW * HEAD_DIM:]
                    self.assertNotIn(excluded_row, [
                        compressed[offset * HEAD_DIM:
                                   (offset + 1) * HEAD_DIM]
                        for offset in range(TOPK)])
                else:
                    self.assertEqual(selected, tuple(range(rows)))
                self.assertEqual(
                    traced.indices,
                    expected.expected_indices(position) +
                    tuple(min(position, WINDOW - 1) + 1 + offset
                          for offset in range(len(selected))))

    def test_single_head_single_group_shape(self):
        args, wanted = fx.baseline(3, shape=SHAPE_SINGLE)
        traced = fx.run(*args, shape=SHAPE_SINGLE, observe=True)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(len(traced.output.hidden_bf16), SHAPE_SINGLE[0])
        self.assertEqual(len(traced.output.current_kv_bf16), SHAPE_SINGLE[3])

    def test_ordinary_and_trace_share_the_same_result(self):
        args, wanted = fx.baseline(3)
        ordinary = fx.run(*args, observe=False)
        traced = fx.run(*args, observe=True)
        fx.assert_output(self, ordinary, wanted)
        fx.assert_trace(self, traced, wanted)
        self.assertEqual(ordinary.hidden_bf16, traced.output.hidden_bf16)
        self.assertEqual(ordinary.current_kv_bf16,
                         traced.output.current_kv_bf16)


class ControlledReadTests(unittest.TestCase):
    def _virtual_args(self, rows, *, outside_illegal=False, strict=True):
        position = rows - 1
        head_dim = SHAPE[3]
        local_rows = min(position, WINDOW - 1)
        chosen = fx.selection(position, variant=2)
        slots = chosen.selected
        packed_stride, scale_stride = head_dim // 2, head_dim // 16
        payloads = {
            "main_packed": VirtualHistory(
                rows * packed_stride, packed_stride, slots,
                lambda index: (((index // packed_stride) * 53) +
                               ((index % packed_stride) * 29) + 7) & 0xFF,
                outside_value=-1 if outside_illegal else 0,
                label="main_packed", strict=strict),
            "main_scales": VirtualHistory(
                rows * scale_stride, scale_stride, slots,
                lambda index: 0x38 + ((index // scale_stride) % 5),
                outside_value=0xFF if outside_illegal else 0,
                label="main_scales", strict=strict),
        }
        history_value = fx.HISTORY_TYPE(
            fx.local_rows(local_rows, head_dim, 3),
            payloads["main_packed"], payloads["main_scales"])
        args = (fx.input_token(position), position, history_value, chosen,
                fx.params())
        return args, payloads, slots

    def test_noncontiguous_large_selection_reads_inside_once(self):
        rows = 16385
        args, payloads, slots = self._virtual_args(
            rows, outside_illegal=True, strict=False)
        wanted = fx.wanted(*args)
        for payload in payloads.values():
            payload.reads.clear()
            payload.outside_reads.clear()
        actual = fx.run(*args, observe=True)
        fx.assert_trace(self, actual, wanted)
        self.assertEqual(actual.indices,
                         expected.expected_indices(args[1]) +
                         tuple(min(args[1], WINDOW - 1) + 1 + offset
                               for offset in range(len(slots))))
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
            self.assertEqual(len(payload.reads),
                             len(slots) * payload.stride, name)

    def test_max_context_virtual_selection_bound(self):
        rows = CONTEXT
        args, payloads, slots = self._virtual_args(rows)
        wanted = fx.wanted(*args)
        for payload in payloads.values():
            payload.reads.clear()
            payload.outside_reads.clear()
        actual = fx.run(*args, observe=True)
        fx.assert_trace(self, actual, wanted)
        self.assertEqual(wanted["visible_rows"], rows)
        self.assertEqual(len(wanted["selected"]), TOPK)
        self.assertEqual(len(actual.indices), WINDOW + TOPK)
        for name, payload in payloads.items():
            self.assertEqual(payload.outside_reads, [], name)
            self.assertEqual(set(payload.reads.values()), {1}, name)
            self.assertEqual(len(payload.reads),
                             len(slots) * payload.stride, name)

    def test_selected_illegal_payload_rejected_before_numeric(self):
        args = fx.fixture(7)
        head_dim = SHAPE[3]
        packed_stride, scale_stride = head_dim // 2, head_dim // 16
        history_value = args[2]
        for label, packed, scales in (
                ("scale-nan", history_value.main_packed,
                 list(history_value.main_scales)),
                ("packed-width", list(history_value.main_packed),
                 history_value.main_scales)):
            with self.subTest(label=label):
                if label == "scale-nan":
                    scales[3 * scale_stride:4 * scale_stride] = (
                        [0xFF] * scale_stride)
                else:
                    packed[3 * packed_stride] = -1
                variant = (
                    args[0], args[1],
                    fx.HISTORY_TYPE(history_value.swa_bf16, tuple(packed),
                                    tuple(scales)),
                    args[3], args[4])
                _guarded(self, variant, ValueError)

    def test_only_selected_main_rows_are_decoded(self):
        args, wanted = fx.baseline(520)
        owners = _callable_owners("dequantize_main_kv")
        if not owners:
            self.fail("the ratio-1 Reuse core exposes no main-row decoder")
        real = getattr(owners[0], "dequantize_main_kv")
        calls = []

        def decode(*values, **options):
            calls.append(values)
            return real(*values, **options)

        with contextlib.ExitStack() as stack:
            for owner in owners:
                stack.enter_context(patch.object(
                    owner, "dequantize_main_kv", side_effect=decode))
            actual = fx.run(*args, observe=True)
        fx.assert_trace(self, actual, wanted)
        selected = wanted["selected"]
        self.assertEqual(len(calls), len(selected))
        self.assertEqual(len(actual.candidates_bf16),
                         (WINDOW + len(selected)) * HEAD_DIM)


class WiringFaultTests(unittest.TestCase):
    def _completed(self, label, *, position=7, mutation=False,
                   consumed_slots=None, source_swa=None):
        args, base = fx.baseline(position, mutation=mutation)
        self.assertTrue(
            any(args[4].wq_b.w_codes),
            "fault material must keep a nonzero main-Q projection")
        options = {}
        if consumed_slots is not None:
            options["consumed_slots"] = consumed_slots
        if source_swa is not None:
            options["source_swa"] = source_swa
        faulty = fx.wanted(*args, fault=label, **options)
        self.assertTrue(expected.differs(faulty, base), label)
        self.assertNotEqual(faulty["output"]["hidden_bf16"],
                            base["output"]["hidden_bf16"], label)
        with _fault_patch(
                self, label, args, shape=SHAPE,
                consumed_slots=consumed_slots, source_swa=source_swa):
            actual = fx.run(*args, observe=True)
        fx.assert_trace(self, actual, faulty)
        self.assertNotEqual(actual.output.hidden_bf16,
                            base["output"]["hidden_bf16"], label)
        return actual, faulty, base

    def _fault_sensitive_completed(self, args, base, label, *,
                                   consumed_slots=None, source_swa=None,
                                   require_hidden=True):
        """Run the same-material correct path once, then one completed fault."""
        key = id(base)
        correct = _SENSITIVE_ACTUAL.get(key)
        if correct is None:
            correct = fx.run(*args, observe=True)
            fx.assert_trace(self, correct, base)
            _SENSITIVE_ACTUAL[key] = correct
        options = {}
        if consumed_slots is not None:
            options["consumed_slots"] = consumed_slots
        if source_swa is not None:
            options["source_swa"] = source_swa
        faulty = fx.wanted(*args, fault=label, **options)
        self.assertTrue(expected.differs(faulty, base), label)
        if require_hidden:
            self.assertNotEqual(faulty["output"]["hidden_bf16"],
                                base["output"]["hidden_bf16"], label)
        with _fault_patch(
                self, label, args, shape=SHAPE,
                consumed_slots=consumed_slots, source_swa=source_swa):
            actual = fx.run(*args, observe=True)
        fx.assert_trace(self, actual, faulty)
        if require_hidden:
            self.assertNotEqual(actual.output.hidden_bf16,
                                base["output"]["hidden_bf16"], label)
        return actual, faulty, base

    def test_omitted_shared_branch_changes_hidden(self):
        actual, _faulty, _base = self._completed("omit-compressed")
        self.assertEqual(actual.indices,
                         expected.expected_indices(7))

    def test_unoffset_sparse_indices_changes_hidden(self):
        self._completed("unoffset-slots")

    def test_constant_main_row_changes_hidden(self):
        self._completed("constant-main")

    def test_stale_current_hidden_and_bypass_seams(self):
        """stale-current keeps the hidden assertion; bypass is seam-only."""
        args, base = _sensitive_fault_case()
        for label in ("stale-current", "bypass-writeback"):
            with self.subTest(fault=label):
                self._fault_sensitive_completed(
                    args, base, label,
                    require_hidden=(label == "stale-current"))

    def test_source_local_window_changes_hidden(self):
        args, base = _sensitive_fault_case()
        source = fx.local_rows(min(args[1], WINDOW - 1), HEAD_DIM, 9)
        self._fault_sensitive_completed(
            args, base, "source-local-kv", source_swa=source)

    def test_forward_base_rotation_seam_difference(self):
        args, base = _sensitive_fault_case()
        actual, _faulty, _base = self._fault_sensitive_completed(
            args, base, "forward-base", require_hidden=False)
        self.assertNotEqual(actual.candidates_bf16, base["candidates_bf16"])

    def test_inverse_rotation_profile_seam_changes_hidden(self):
        self._completed("inverse-base")

    def test_wrong_slot_maps_selected_rows_to_one_known_row(self):
        """Reuse one selected row repeatedly; no unseen slot is introduced."""
        args, base = _sensitive_fault_case(distinct=True, position=7)
        selected = base["selected"]
        self.assertEqual(selected, tuple(range(8)))
        consumed = (3, 3, 3, 3, 4, 5, 6, 7)
        self.assertEqual(len(consumed), len(selected))
        self.assertTrue(set(consumed).issubset(set(selected)))
        self.assertNotEqual(consumed, selected)
        self._fault_sensitive_completed(
            args, base, "wrong-slot", consumed_slots=consumed)


class PrecheckTests(unittest.TestCase):
    def test_payload_types_widths_and_finite_domains(self):
        args = fx.fixture(3)
        for role, source in fx.payload_roles(args):
            if role == "selection":
                continue
            width = 16 if role in ("input", "swa", "q_norm", "kv_norm",
                                   "wo_a") else (
                32 if role == "sink" else 8)
            invalid = [(True, TypeError), (None, TypeError),
                       (1.5, TypeError), (-1, ValueError),
                       (1 << width, ValueError)]
            if width == 16:
                invalid += [(INF16, ValueError), (NAN16, ValueError)]
            elif role == "main_scales":
                invalid += [(0x00, ValueError), (0x7F, ValueError),
                            (0xFF, ValueError)]
            elif role == "sink":
                invalid += [(INF32, ValueError), (NAN32, ValueError)]
            elif role.endswith("_codes"):
                invalid += [(0x7F, ValueError), (0xFF, ValueError)]
            elif role.endswith("_scales"):
                invalid += [(0xFF, ValueError)]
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
                                (CONTEXT, ValueError)):
            with self.subTest(position=position):
                _guarded(self, args[:1] + (position,) + args[2:], error)
        for index, replacement in (
                (2, object()), (3, object()), (4, object())):
            variant = list(args)
            variant[index] = replacement
            with self.subTest(index=index):
                _guarded(self, tuple(variant), TypeError)
        variants = (
            (dataclasses.replace(args[2], swa_bf16=object()), TypeError),
            (dataclasses.replace(args[2], main_packed=object()), TypeError),
            (dataclasses.replace(args[2], main_scales=object()), TypeError),
            (dataclasses.replace(args[4], wq_a=object()), TypeError),
            (dataclasses.replace(args[4], q_norm_weight_bf16=object()),
             TypeError),
            (dataclasses.replace(args[4], wq_b=object()), TypeError),
            (dataclasses.replace(args[4], wkv=object()), TypeError),
            (dataclasses.replace(args[4], kv_norm_weight_bf16=object()),
             TypeError),
            (dataclasses.replace(args[4], wo_a=object()), TypeError),
            (dataclasses.replace(args[4], wo_b=object()), TypeError),
            (dataclasses.replace(args[4], sink_bits=object()), TypeError),
        )
        for replacement, error in variants:
            with self.subTest(replacement=type(replacement).__name__):
                if hasattr(replacement, "swa_bf16"):
                    variant = args[:2] + (replacement,) + args[3:]
                else:
                    variant = args[:4] + (replacement,)
                _guarded(self, variant, error)
        for key, value, error in (
                ("shape", (32, 32, 2, 64, 2), ValueError),
                ("shape", (32, 32, 2, 64, 2, 32, 1), ValueError),
                ("shape", (True, 32, 2, 64, 2, 32), TypeError),
                ("shape", (32, 32, 0, 64, 2, 32), ValueError),
                ("shape", (32, 32, 2, 32, 2, 32), ValueError),
                ("shape", (32, 33, 2, 64, 2, 32), ValueError),
                ("shape", (32, 32, 2, 64, 3, 32), ValueError),
                ("shape", (32, 32, 2, 64, 2, 33), ValueError),
                ("max_precision", True, TypeError),
                ("max_precision", 0, ValueError),
                ("max_precision", 12289, ValueError),
        ):
            with self.subTest(key=key, value=value):
                _guarded(self, args, error, **{key: value})
        for observe in (None, 1, "yes"):
            with self.subTest(observe=observe):
                with self.assertRaises(TypeError):
                    fx.run(*args, observe=observe)

    def test_selection_metadata_position_prefix_length_and_order(self):
        args = fx.fixture(512)
        base = args[3]
        self.assertEqual(len(base.selected), TOPK)
        variants = (
            (dataclasses.replace(base, position=511), ValueError),
            (dataclasses.replace(base, position=513), ValueError),
            (dataclasses.replace(base, position=True), TypeError),
            (dataclasses.replace(base, position=512.0), TypeError),
            (dataclasses.replace(base, position=-1), ValueError),
            (dataclasses.replace(base, visible_rows=512), ValueError),
            (dataclasses.replace(base, visible_rows=514), ValueError),
            (dataclasses.replace(base, visible_rows=0), ValueError),
            (dataclasses.replace(base, visible_rows=True), TypeError),
            (dataclasses.replace(base, visible_rows=513.0), TypeError),
            (dataclasses.replace(base, selected=base.selected[:-1]),
             ValueError),
            (dataclasses.replace(base, selected=base.selected + (512,)),
             ValueError),
            (dataclasses.replace(base, selected=base.selected[:0]),
             ValueError),
            (dataclasses.replace(base, selected=object()), TypeError),
            (dataclasses.replace(
                base, selected=(value for value in base.selected)),
             TypeError),
            (dataclasses.replace(
                base, selected=(base.selected[1], base.selected[0]) +
                base.selected[2:]), ValueError),
            (dataclasses.replace(
                base, selected=(base.selected[0],) + base.selected),
             ValueError),
            (dataclasses.replace(
                base, selected=(-1,) + base.selected[1:]), ValueError),
            (dataclasses.replace(
                base, selected=base.selected[:-1] + (513,)), ValueError),
            (dataclasses.replace(
                base, selected=(True,) + base.selected[1:]), TypeError),
            (dataclasses.replace(
                base, selected=(1.0,) + base.selected[1:]), TypeError),
            (dataclasses.replace(
                base, selected=(None,) + base.selected[1:]), TypeError),
        )
        for selection_value, error in variants:
            with self.subTest(error=error.__name__,
                              selection=type(selection_value).__name__):
                _guarded(self, args[:3] + (selection_value,) + args[4:],
                         error)

    def test_unselected_main_payload_not_checked(self):
        args, base = fx.baseline(520)
        poisoned = fx.poison_rows(args[2], range(TOPK, 521))
        variant = (args[0], args[1], poisoned, args[3], args[4])
        actual = fx.run(*variant, observe=True)
        fx.assert_trace(self, actual, base)

    def test_selected_main_payload_checked_before_numeric(self):
        args = fx.fixture(7)
        head_dim = SHAPE[3]
        packed_stride, scale_stride = head_dim // 2, head_dim // 16
        history_value = args[2]
        for scale in (0x00, 0x7F, 0xFF):
            with self.subTest(scale=scale):
                scales = list(history_value.main_scales)
                scales[3 * scale_stride:4 * scale_stride] = (
                    [scale] * scale_stride)
                variant = (
                    args[0], args[1],
                    dataclasses.replace(history_value,
                                        main_scales=tuple(scales)),
                    args[3], args[4])
                _guarded(self, variant, ValueError)
        packed = list(history_value.main_packed)
        packed[3 * packed_stride] = -1
        variant = (
            args[0], args[1],
            dataclasses.replace(history_value, main_packed=tuple(packed)),
            args[3], args[4])
        _guarded(self, variant, ValueError)

    def test_metadata_union_precedes_any_payload_read(self):
        args = fx.fixture(3)
        for role, source in fx.payload_roles(args):
            variant = fx.replace_role(
                args, role, ExplodingPayload(len(source) + 1))
            with self.subTest(role=role, kind="wrong-length"):
                _guarded(self, variant, ValueError)
            variant = fx.replace_role(
                args, role, ExplodingPayload(len(source)))
            if role == "selection":
                variant = fx.replace_role(
                    variant, "main_scales",
                    args[2].main_scales[:-1])
            else:
                variant = fx.replace_role(
                    variant, "selection", args[3].selected[:-1])
            with self.subTest(role=role, kind="union"):
                _guarded(self, variant, ValueError)

    def test_shrinking_sequences_rejected_before_numeric(self):
        args = fx.fixture(3)
        for role in ("input", "swa", "q_norm", "kv_norm", "selection"):
            source = dict(fx.payload_roles(args))[role]
            with self.subTest(role=role):
                _guarded(self, fx.replace_role(
                    args, role, ShrinkingPayload(source)), ValueError)

    def test_each_selected_payload_is_snapshotted_once(self):
        args, wanted = fx.baseline(520)
        roles = fx.payload_roles(args)
        strides = {
            "main_packed": HEAD_DIM // 2,
            "main_scales": HEAD_DIM // 16,
        }
        selected = wanted["selected"]
        for observe in (False, True):
            with self.subTest(observe=observe):
                sources = [OnePassPayload(values) for _, values in roles]
                variant = args
                for (role, _), source in zip(roles, sources):
                    variant = fx.replace_role(variant, role, source)
                actual = fx.run(*variant, observe=observe)
                (fx.assert_trace if observe else fx.assert_output)(
                    self, actual, wanted)
                for (role, source_values), source in zip(roles, sources):
                    if role in strides:
                        expected_reads = len(selected) * strides[role]
                    else:
                        expected_reads = len(source_values)
                    self.assertEqual(source.reads, expected_reads, role)

    def test_snapshots_survive_project_stage_mutation(self):
        args, wanted = fx.baseline(3)
        roles = fx.payload_roles(args)
        owners = _callable_owners("_project")
        if not owners:
            self.fail("the ratio-1 Reuse core exposes no _project seam")
        for observe in (False, True):
            with self.subTest(observe=observe):
                sources = [list(values) for _, values in roles]
                variant = args
                for (role, _), source in zip(roles, sources):
                    variant = fx.replace_role(variant, role, source)
                fired = []
                with contextlib.ExitStack() as stack:
                    for owner in owners:
                        real = getattr(owner, "_project")

                        def replacement(*values, _real=real, **options):
                            result = _real(*values, **options)
                            if not fired:
                                fired.append(True)
                                for source in sources:
                                    source[:] = [0xFF] * len(source)
                            return result

                        stack.enter_context(patch.object(
                            owner, "_project", side_effect=replacement))
                    actual = fx.run(*variant, observe=observe)
                self.assertTrue(fired)
                (fx.assert_trace if observe else fx.assert_output)(
                    self, actual, wanted)

    def test_cross_call_resnapshots_descriptors(self):
        args = fx.fixture(3)
        codes = list(args[4].wq_a.w_codes)
        variant = fx.replace_role(args, "wq_a_codes", codes)
        first = fx.run(*variant, observe=True)
        self.assertEqual(first.rotated_q_bf16,
                         fx.run(*args, observe=True).rotated_q_bf16)
        codes[-1] = 0x7F
        with self.assertRaises(ValueError):
            fx.run(*variant)
        self.assertEqual(first.rotated_q_bf16,
                         fx.run(*args, observe=True).rotated_q_bf16)

    def test_materials_unchanged_on_success_rejection_and_runtime(self):
        args = fx.fixture(3)
        for kind in ("success", "rejection", "runtime"):
            with self.subTest(kind=kind):
                roles = fx.payload_roles(args)
                sources = [list(values) for _, values in roles]
                variant = args
                for (role, _), source in zip(roles, sources):
                    variant = fx.replace_role(variant, role, source)
                if kind == "rejection":
                    position = [role for role, _ in roles].index("main_scales")
                    sources[position][-1] = 0x7F
                before = tuple(tuple(source) for source in sources)
                if kind == "success":
                    fx.run(*variant)
                elif kind == "rejection":
                    with self.assertRaises(ValueError):
                        fx.run(*variant)
                else:
                    with _inverse_failure():
                        with self.assertRaises(ValueError):
                            fx.run(*variant)
                self.assertEqual(
                    tuple(tuple(values)
                          for _, values in fx.payload_roles(variant)),
                    before)


class RuntimeTests(unittest.TestCase):
    def test_late_inverse_or_projection_failure_publishes_nothing(self):
        args = fx.fixture(3)
        output_type = getattr(impl, "Ratio1ReuseAttentionOutput", None)
        trace_type = getattr(impl, "Ratio1ReuseAttentionTrace", None)
        if output_type is None or trace_type is None:
            self.fail("the ratio-1 Reuse module must expose its result types")
        for stage in ("inverse", "projection"):
            for observe in (False, True):
                with self.subTest(stage=stage, observe=observe):
                    with contextlib.ExitStack() as stack:
                        if stage == "inverse":
                            stack.enter_context(_inverse_failure(
                                "P0060 late inverse failure"))
                        else:
                            modules = _module_aliases("output_projection")
                            if not modules:
                                self.fail(
                                    "the core exposes no output projection")
                            for module in modules:
                                stack.enter_context(patch.object(
                                    module, "_evaluate",
                                    side_effect=ValueError(
                                        "P0060 late projection failure")))
                        stack.enter_context(patch.object(
                            impl, "Ratio1ReuseAttentionOutput",
                            side_effect=PartialResultPublished("output")))
                        stack.enter_context(patch.object(
                            impl, "Ratio1ReuseAttentionTrace",
                            side_effect=PartialResultPublished("trace")))
                        with self.assertRaisesRegex(
                                ValueError, "late (inverse|projection) failure"):
                            fx.run(*args, observe=observe)

    def test_reduced_certified_budget_is_forwarded(self):
        """192 is a legal reduced budget; every numeric stage sees it."""
        args, wanted = fx.baseline(3)
        reduced = 192
        owners = _callable_owners("_project")
        rope_modules = _module_aliases("rope")
        sparse_modules = _module_aliases("sparse")
        if not owners or not rope_modules or not sparse_modules:
            self.fail("the ratio-1 Reuse core exposes incomplete numeric seams")
        records = {"project": [], "rope": [], "sparse": []}
        with contextlib.ExitStack() as stack:
            for owner in owners:
                real = getattr(owner, "_project")

                def project(*values, _real=real, **options):
                    records["project"].append(options.get("max_precision"))
                    return _real(*values, **options)

                stack.enter_context(patch.object(
                    owner, "_project", side_effect=project))
            for module in rope_modules:
                real = getattr(module, "_evaluate")

                def rotated(*values, _real=real, **options):
                    records["rope"].append(options.get("max_precision"))
                    return _real(*values, **options)

                stack.enter_context(patch.object(
                    module, "_evaluate", side_effect=rotated))
            for module in sparse_modules:
                real = getattr(module, "_evaluate")

                def sparse(*values, _real=real, **options):
                    records["sparse"].append(options.get("max_precision"))
                    return _real(*values, **options)

                stack.enter_context(patch.object(
                    module, "_evaluate", side_effect=sparse))
            actual = fx.run(*args, observe=True, max_precision=reduced)
        fx.assert_trace(self, actual, wanted)
        for name, values in records.items():
            self.assertTrue(values, name)
            self.assertEqual(set(values), {reduced}, name)

    def test_nonfinite_attention_is_rejected_by_real_inverse(self):
        """Inject Inf after the real sparse stage; the real inverse rejects it."""
        args = fx.fixture(3)
        sparse_modules = _module_aliases("sparse")
        rope_modules = _module_aliases("rope")
        if not sparse_modules or not rope_modules:
            self.fail("the ratio-1 Reuse core exposes incomplete numeric seams")
        inverse_calls = []
        with contextlib.ExitStack() as stack:
            for module in sparse_modules:
                real = getattr(module, "_evaluate")

                def inject(*values, _real=real, **options):
                    result = _real(*values, **options)
                    if not isinstance(result, tuple):
                        raise AssertionError("sparse output must be a tuple")
                    output = list(result)
                    output[0] = INF16
                    return tuple(output)

                stack.enter_context(patch.object(
                    module, "_evaluate", side_effect=inject))
            for module in rope_modules:
                real = getattr(module, "_evaluate")

                def rotated(*values, _real=real, **options):
                    if options.get("inverse", False):
                        inverse_calls.append(True)
                    return _real(*values, **options)

                stack.enter_context(patch.object(
                    module, "_evaluate", side_effect=rotated))
            with self.assertRaises(ValueError):
                fx.run(*args, observe=True)
        self.assertTrue(inverse_calls, "the real inverse must be reached")

    def test_injected_budget_and_stage_failures_propagate(self):
        args = fx.fixture(3)
        for key, value, error in (
                ("max_precision", True, TypeError),
                ("max_precision", 0, ValueError),
                ("max_precision", 12289, ValueError)):
            with self.subTest(key=key, value=value):
                _guarded(self, args, error, **{key: value})
        owners = _callable_owners("_project")
        if not owners:
            self.fail("the ratio-1 Reuse core exposes no _project seam")
        for observe in (False, True):
            with self.subTest(stage="project", observe=observe):
                with contextlib.ExitStack() as stack:
                    for owner in owners:
                        stack.enter_context(patch.object(
                            owner, "_project",
                            side_effect=ArithmeticError(
                                "P0060 injected project failure")))
                    with self.assertRaisesRegex(
                            ArithmeticError, "injected project failure"):
                        fx.run(*args, observe=observe)
        consume_owners = _callable_owners("_consume")
        if not consume_owners:
            self.fail("the ratio-1 Reuse core exposes no _consume seam")
        for observe in (False, True):
            with self.subTest(stage="consume", observe=observe):
                with contextlib.ExitStack() as stack:
                    for owner in consume_owners:
                        stack.enter_context(patch.object(
                            owner, "_consume",
                            side_effect=ValueError(
                                "P0060 injected consume failure")))
                    with self.assertRaisesRegex(
                            ValueError, "injected consume failure"):
                        fx.run(*args, observe=observe)


class ContractTests(unittest.TestCase):
    def test_public_types_and_trace_have_only_contracted_fields(self):
        args = fx.fixture(3)
        traced = fx.run(*args, observe=True)
        self.assertEqual(fx.frozen_fields(args[2]),
                         ("swa_bf16", "main_packed", "main_scales"))
        self.assertEqual(
            fx.frozen_fields(args[3]),
            ("position", "visible_rows", "selected"))
        self.assertEqual(
            fx.frozen_fields(args[4]),
            ("wq_a", "q_norm_weight_bf16", "wq_b", "wkv",
             "kv_norm_weight_bf16", "wo_a", "wo_b", "sink_bits"))
        self.assertEqual(fx.frozen_fields(traced), expected.TRACE_FIELDS)
        self.assertEqual(fx.frozen_fields(traced.output),
                         expected.OUTPUT_FIELDS)
        for value in (args[2], args[3], args[4], traced, traced.output):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(value, fx.frozen_fields(value)[0], None)
        self.assertIs(type(args[3].position), int)
        self.assertIs(type(args[3].visible_rows), int)
        self.assertIs(type(args[3].selected), tuple)

    def test_public_wrappers_route_the_full_model_shape(self):
        sentinel = object()
        args = tuple(object() for _ in range(5))
        for entry, observe in (
                (impl.ratio1_reuse_attention, False),
                (impl.trace_ratio1_reuse_attention, True)):
            with self.subTest(entry=entry.__name__):
                with patch.object(impl, "_evaluate",
                                  return_value=sentinel) as core:
                    self.assertIs(entry(*args), sentinel)
                    core.assert_called_once()
                    called = core.call_args
                    self.assertEqual(called.args, args)
                    self.assertEqual(called.kwargs.get("shape"), MODEL_SHAPE)
                    self.assertIs(called.kwargs.get("observe"), observe)

    def test_public_constants_match_the_model_shape(self):
        self.assertEqual(MODEL_SHAPE, (5120, 1280, 64, 512, 8, 1024))
        self.assertEqual((WINDOW, TOPK, CONTEXT), (128, 512, 1048576))
        for name, value in (
                ("_MODEL_SHAPE", MODEL_SHAPE), ("_WINDOW", WINDOW),
                ("_TOPK", TOPK), ("_CONTEXT", CONTEXT)):
            if hasattr(impl, name):
                self.assertEqual(getattr(impl, name), value, name)

    def test_expectation_module_does_not_import_ref(self):
        source = Path(expected.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
        imported = [name for name in names
                    if name == "ref" or name.startswith("ref.")]
        self.assertEqual(imported, [])


class HandoffTests(unittest.TestCase):
    @staticmethod
    def _sensitive_shared_history(case, full_slots, reindex_slots):
        """Synthetic sensitive main rows for this failed method only.

        The rows are not ratio1_kv output: common slots are zero, and each
        selection's unique slot carries the opposite strong encoding so the
        formal Full/Reindex difference is not hidden by softmax domination.
        """
        head_dim = SHAPE[3]
        packed_stride, scale_stride = head_dim // 2, head_dim // 16
        rows = case.position + 1
        full_only = set(full_slots) - set(reindex_slots)
        reindex_only = set(reindex_slots) - set(full_slots)
        if not full_only or not reindex_only:
            raise AssertionError("formal selections must have a symmetric difference")
        packed, scales = [], []
        for slot in range(rows):
            if slot in full_only:
                byte = 0x77
            elif slot in reindex_only:
                byte = 0xFF
            else:
                byte = 0x00
            packed.extend([byte] * packed_stride)
            scales.extend([0x38] * scale_stride)
        return fx.HISTORY_TYPE(
            case.reuse_history.swa_bf16, tuple(packed), tuple(scales))

    def test_small_actual_ratio1_kv_full_reindex_handoff(self):
        case = _handoff_case()
        full_selection = impl.make_ratio1_reuse_selection(case.full)
        reindex_selection = impl.make_ratio1_reuse_selection(case.reindex)
        self.assertIs(full_selection.selected,
                      case.full.selection.selected)
        self.assertIs(reindex_selection.selected,
                      case.reindex.selection.selected)
        for label, selection_value, formal in (
                ("full", full_selection, case.full),
                ("reindex", reindex_selection, case.reindex)):
            with self.subTest(source=label):
                wanted = expected.expected_ratio1_reuse_attention(
                    case.x, case.position, case.reuse_history,
                    selection_value, case.reuse_params, shape=SHAPE)
                actual = fx.run(
                    case.x, case.position, case.reuse_history,
                    selection_value, case.reuse_params, observe=True)
                fx.assert_trace(self, actual, wanted)
                self.assertEqual(selection_value.position, case.position)
                self.assertEqual(selection_value.visible_rows,
                                 case.position + 1)
                self.assertEqual(tuple(selection_value.selected),
                                 tuple(formal.selection.selected))
        self.assertEqual(len(case.reuse_history.main_packed),
                         (case.position + 1) * HEAD_DIM // 2)

    def test_adapter_does_not_read_pool_blocks_or_evaluate(self):
        case = _handoff_case()
        blocks = case.full.selection.pool.blocks
        replacement = CandidatePool(
            case.full.selection.pool.position,
            case.full.selection.pool.visible_rows,
            ExplodingPayload(len(blocks)))
        output = dataclasses.replace(
            case.full,
            selection=dataclasses.replace(
                case.full.selection, pool=replacement))
        with patch.object(impl, "_evaluate",
                          side_effect=PrematureEvaluation("adapter evaluated")):
            adapted = impl.make_ratio1_reuse_selection(output)
            reindex_adapted = impl.make_ratio1_reuse_selection(case.reindex)
        self.assertIs(adapted.selected, case.full.selection.selected)
        self.assertEqual(adapted.position,
                         case.full.selection.pool.position)
        self.assertEqual(adapted.visible_rows,
                         case.full.selection.pool.visible_rows)
        self.assertIs(reindex_adapted.selected,
                      case.reindex.selection.selected)

    def test_adapter_rejects_wrong_types_traces_and_ratio2(self):
        case = _handoff_case()
        wrong = (
            object(),
            case.full_trace,
            case.reindex_trace,
            SimpleNamespace(selection=case.full.selection),
            old_reuse_impl.ReuseCompressedAttentionOutput((), ()),
            CompressedAttentionSelection(0, 1, (0,)),
        )
        for value in wrong:
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(TypeError):
                    impl.make_ratio1_reuse_selection(value)

    def test_topk_formal_selections_diverge_and_reuse_consumes_each(self):
        """Each run receives one complete legal selection and prechecks it."""
        case = _large_formal_case()
        full_selection = impl.make_ratio1_reuse_selection(case.full)
        reindex_selection = impl.make_ratio1_reuse_selection(case.reindex)
        full_slots = tuple(full_selection.selected)
        reindex_slots = tuple(reindex_selection.selected)
        for slots in (full_slots, reindex_slots):
            self.assertEqual(len(slots), TOPK)
            self.assertEqual(tuple(sorted(slots)), slots)
            self.assertEqual(len(set(slots)), TOPK)
            self.assertTrue(all(0 <= slot < case.position + 1
                                for slot in slots))
        self.assertNotEqual(
            full_slots, tuple(range(TOPK)),
            "the fixture must not tie to the zero-index prefix")
        self.assertNotEqual(full_slots, reindex_slots)
        # Keep both formal selections; only Reuse's shared main material and
        # parameters are test-local, sensitive synthetic rows for this method.
        reuse_history = self._sensitive_shared_history(
            case, full_slots, reindex_slots)
        reuse_params = fx.mutation_params(SHAPE)
        wanted_full = expected.expected_ratio1_reuse_attention(
            case.x, case.position, reuse_history, full_selection,
            reuse_params, shape=SHAPE)
        wanted_reindex = expected.expected_ratio1_reuse_attention(
            case.x, case.position, reuse_history, reindex_selection,
            reuse_params, shape=SHAPE)
        actual_full = fx.run(
            case.x, case.position, reuse_history, full_selection,
            reuse_params, observe=True)
        actual_reindex = fx.run(
            case.x, case.position, reuse_history, reindex_selection,
            reuse_params, observe=True)
        fx.assert_trace(self, actual_full, wanted_full)
        fx.assert_trace(self, actual_reindex, wanted_reindex)
        self.assertNotEqual(
            actual_full.output.hidden_bf16,
            actual_reindex.output.hidden_bf16,
            "using the older Full selection must change the consumed result")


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

    def test_representative_control_and_decimal_survive(self):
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
        sticky = 0x3F
        try:
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 3, -3, 3
                context.rounding = decimal.ROUND_FLOOR
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                context.flags[decimal.Inexact] = True
                before_decimal = self.decimal_state(context)
                for controls in (0x0000, 0x8040):
                    setting = self.Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | controls | sticky
                    setting.control = ((setting.control & ~0xC00) |
                                       ((controls >> 3) & 0xC00) | 0x3F)
                    setting.status = (setting.status & ~0x3F) | sticky
                    if library.fesetenv(ctypes.byref(setting)):
                        failures.append((controls, "set failed"))
                        continue
                    before = self.Fenv()
                    library.fegetenv(ctypes.byref(before))
                    outcome = fx.run(*args, observe=True)
                    after = self.Fenv()
                    library.fegetenv(ctypes.byref(after))
                    if (after.mxcsr & ~0x3F, after.control) != \
                            (before.mxcsr & ~0x3F, before.control):
                        failures.append((controls, "control changed"))
                    if after.mxcsr & sticky != sticky or \
                            after.status & sticky != sticky:
                        failures.append((controls, "sticky cleared"))
                    if self.decimal_state(context) != before_decimal:
                        failures.append((controls, "Decimal changed"))
                    try:
                        fx.assert_trace(self, outcome, wanted)
                    except AssertionError as assertion:
                        failures.append((controls, str(assertion)))
        finally:
            restored = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restored, 0)
        self.assertEqual(failures, [], repr(failures))


SUITES = {
    "combination": (NumericTests, ControlledReadTests, WiringFaultTests, HandoffTests),
    "contract": (PrecheckTests, RuntimeTests, ContractTests),
    "environment": (EnvironmentTests,),
}


def main():
    # Keep the original unittest CLI when --suite is not used.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--suite", choices=("all", *SUITES))
    args, remaining = parser.parse_known_args()
    if args.suite is None:
        unittest.main(verbosity=2)
    if remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    classes = (tuple(cls for group in SUITES.values() for cls in group)
               if args.suite == "all" else SUITES[args.suite])
    cases = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                              for cls in classes)
    result = unittest.TextTestRunner(verbosity=2).run(cases)
    return 0 if result.testsRun and result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
