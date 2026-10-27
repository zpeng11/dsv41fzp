#!/usr/bin/env python3
"""P0051 Full indexer composition and wiring-fault numerics.

Numeric truth comes only from tests/attn/full_indexer_expected.py.  Directed
faults patch the real seams of ``ref/full_indexer.py`` so the production core
completes the wrong arithmetic; each result must equal the independent faulty
expectation and differ from the correct baseline.  The main driver owns the
contract, routing and environment suites; this module exports reusable
fixtures, helpers and the CombinationTests, WiringFaultTests and
RuntimeDomainTests classes.
"""

import contextlib
import dataclasses
import math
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

import full_indexer_expected as expected  # noqa: E402
from ref import full_indexer as impl  # noqa: E402
from ref.dequant import Tensor, dequantize_main_kv  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

_PARAMS_TYPE = impl.FullIndexerParams
_HISTORY_TYPE = impl.FullIndexerHistory
_TRACE_TYPE = impl.FullIndexerTrace

_STEP, _Q_RANK, _HEADS, _INDEX = 32, 32, 2, 64
_FULL_STEP, _FULL_Q_RANK, _FULL_HEADS, _FULL_INDEX = 5120, 1280, 32, 128

_ANCHORS = (
    0x3F80, 0xBF00, 0x3F40, 0xBB00, 0x4040, 0xC020, 0x3B00, 0x8000,
    0x0000, 0x3E80, 0xBE80, 0x4120, 0xC120, 0x3D80, 0xBD80, 0x4000,
)
_FP8_ANCHORS = (0x38, 0xB8, 0x30, 0xB0, 0x3C, 0xBC, 0x40, 0xC0)
_FP8_POSITIVE = (0x38, 0x30, 0x3C, 0x40)
_POSITIVE = (0x3F00, 0x3F80, 0x3F40, 0x3C00)
_EXTREME_BYTE = 0x77
_EXTREME_SCALE = 252
_OVERFLOW_SCALE = 254


def _positive_sequence(length, offset=0):
    return tuple(_POSITIVE[(index + offset) % len(_POSITIVE)]
                 for index in range(length))


def _sequence(length, offset=0):
    return tuple(
        _ANCHORS[(index * 5 + offset) % len(_ANCHORS)]
        for index in range(length)
    )


def _fp8_matrix(rows, columns, offset=0, *, code=None, scale=None):
    if rows % 32 or columns % 32:
        raise ValueError("FP8 fixture dimensions must be multiples of 32")
    if code is None:
        values = [0] * (rows * columns)
        for row in range(rows):
            base = row * columns
            for step, value in enumerate(_FP8_ANCHORS):
                values[base + (row * 37 + step * 101 + offset) % columns] = value
        w_codes = tuple(values)
    else:
        w_codes = bytes([code]) * (rows * columns)
    if scale is None:
        scale_b = tuple(
            118 + ((index * 3 + offset) % 3)
            for index in range((rows // 32) * (columns // 32))
        )
    else:
        scale_b = bytes([scale]) * ((rows // 32) * (columns // 32))
    return FP8Matrix(rows, columns, w_codes, scale_b)


def history_fixture(rows, index_head_dim, offset=0, *, zero=False):
    """Return one deterministic index_qk history prefix of ``rows`` slots."""
    if rows < 0:
        raise ValueError("row count must be nonnegative")
    if zero:
        packed = (0,) * (rows * index_head_dim // 2)
        scales = (127,) * (rows * (index_head_dim // 32))
        return _HISTORY_TYPE(packed, scales)
    packed = tuple(
        ((row * 53 + byte * 29 + offset * 7) ^ (byte * 11)) & 0xFF
        for row in range(rows)
        for byte in range(index_head_dim // 2)
    )
    scales = tuple(
        125 + ((row * 3 + offset) % 5)
        for row in range(rows)
        for _ in range(index_head_dim // 32)
    )
    return _HISTORY_TYPE(packed, scales)


def fixture(dim=_STEP, q_rank=_Q_RANK, heads=_HEADS, index_head_dim=_INDEX,
            position=7, *, zero_history=False, offset=0):
    """Return ``(x, qr, history, params)`` for one private Full indexer shape."""
    rows = (position + 1) // 2
    x = _sequence(dim, offset)
    qr = _sequence(q_rank, offset + 7)
    weights = _sequence(heads * dim, offset + 3)
    history = history_fixture(rows, index_head_dim, offset + 5, zero=zero_history)
    params = _PARAMS_TYPE(
        _fp8_matrix(heads * index_head_dim, q_rank, offset),
        weights,
    )
    return x, qr, history, params


def run(x_bf16, qr_bf16, position, history, params, *, dim=_STEP,
        q_rank=_Q_RANK, heads=_HEADS, index_head_dim=_INDEX, observe=False,
        max_precision=12288):
    """Call the shared private core at the requested private dimensions."""
    return impl._full_indexer(
        x_bf16, qr_bf16, position, history, params,
        dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim, observe=observe,
        max_precision=max_precision,
    )


def wanted(x_bf16, qr_bf16, position, history, params, *, dim=_STEP,
           q_rank=_Q_RANK, heads=_HEADS, index_head_dim=_INDEX,
           max_precision=12288, fault=None):
    """Return the independent expectation for the same composition."""
    return expected.expected_full_indexer(
        x_bf16, qr_bf16, position, history, params,
        dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim, max_precision=max_precision,
        fault=fault,
    )


def _fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


def _assert_frozen(test, value):
    parameters = getattr(type(value), "__dataclass_params__", None)
    test.assertIsNotNone(parameters)
    test.assertTrue(parameters.frozen)
    with test.assertRaises(dataclasses.FrozenInstanceError):
        setattr(value, _fields(value)[0], None)


def assert_output(test, actual, wanted_result):
    """Compare the ordinary tuple result against an independent expectation."""
    test.assertIs(type(actual), tuple)
    for slot in actual:
        test.assertIs(type(slot), int)
    test.assertEqual(actual, wanted_result["output"])


def assert_trace(test, actual, wanted_result):
    """Compare a frozen trace, including its ordinary output, seam by seam."""
    test.assertIsInstance(actual, _TRACE_TYPE)
    test.assertEqual(_fields(actual), expected.TRACE_FIELDS)
    _assert_frozen(test, actual)
    assert_output(test, actual.output, wanted_result)
    for name in expected.TRACE_FIELDS[1:]:
        value = getattr(actual, name)
        test.assertIs(type(value), tuple, name)
        test.assertEqual(value, wanted_result[name], name)


def assert_both(test, x_bf16, qr_bf16, position, history, params, **options):
    result = wanted(x_bf16, qr_bf16, position, history, params, **options)
    run_options = {key: value for key, value in options.items()
                   if key != "fault"}
    ordinary = run(x_bf16, qr_bf16, position, history, params, **run_options)
    assert_output(test, ordinary, result)
    trace = run(x_bf16, qr_bf16, position, history, params, observe=True,
                **run_options)
    assert_trace(test, trace, result)
    test.assertEqual(trace.output, ordinary)
    return result


def _differs(left, right):
    return any(left[name] != right[name] for name in expected.TRACE_FIELDS)


def _wrong_score_row(name):
    """Directed completed wrong reduction built from the core's own primitives."""
    infinity = 0x7F800000

    def finite(bits):
        return (bits & 0x7FFFFFFF) < infinity

    def replacement(q, k, scaled_weights, heads, I):
        head_sum = 0
        for head in range(heads):
            base = head * I
            dot = 0
            for channel in range(I):
                product = impl._multiply_fp32_bits(
                    q[base + channel] << 16, k[channel] << 16)
                if not finite(product):
                    raise ValueError("variant dot product is nonfinite")
                dot = impl._add_bits(dot, product)
                if not finite(dot):
                    raise ValueError("variant dot accumulator is nonfinite")
            if name == "skip-dot-bf16":
                relu = dot if not (dot & 0x80000000) and (
                    dot & 0x7FFFFFFF) else 0
            else:
                dot_bf16 = impl.fp32_bits_to_bf16(dot)
                if (dot_bf16 & 0x7F80) == 0x7F80:
                    raise ValueError("variant dot is nonfinite")
                relu = (dot_bf16 << 16) if not (
                    dot_bf16 & 0x8000 or (dot_bf16 & 0x7FFF) == 0) else 0
            weighted = impl._multiply_fp32_bits(
                relu, scaled_weights[head] << 16)
            if not finite(weighted):
                raise ValueError("variant weighted product is nonfinite")
            if name == "fp32-reduction":
                contribution = weighted
            else:
                contribution = impl.fp32_bits_to_bf16(weighted) << 16
            head_sum = impl._add_bits(head_sum, contribution)
            if not finite(head_sum):
                raise ValueError("variant head sum is nonfinite")
        return impl.fp32_bits_to_bf16(head_sum)
    return replacement


def _fault_spec(name, x_bf16, qr_bf16, position, dim, q_rank, heads,
                index_head_dim):
    """Return the real module seams and replacements for one completed fault."""
    rows = (position + 1) // 2
    if name == "qr-uses-x":
        real = impl.fp8_linear

        def replacement(values, matrix):
            return real(x_bf16, matrix)
        return (("fp8_linear", replacement),)
    if name == "weights-use-qr":
        real = impl.bf16_grouped_linear

        def replacement(values, matrix):
            return real(qr_bf16, matrix)
        return (("bf16_grouped_linear", replacement),)
    if name in ("query-position", "slot-position"):
        real = impl._factors
        shift = (lambda value: max(value - 1, 0)) if name == "query-position" \
            else (lambda value: value // 2)

        def replacement(value, profile, max_precision):
            return real(shift(value), profile, max_precision)
        return (("_factors", replacement),)
    if name == "index-main-profile":
        # This fault cross-wires both the quantization profile and its resulting
        # I/16 scale layout: Q is encoded and rebuilt as main_kv while history
        # keeps its real index rows.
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
                Tensor(data.data, (index_head_dim // 2,)),
                Tensor(scales.data, (index_head_dim // 16,)),
                output=output,
            )
        return (
            ("fp4_act_quant", replacement_quantize),
            ("Tensor", replacement_tensor),
            ("dequantize_index_k", replacement_dequantize),
        )
    if name == "mix-scale":
        return (("_MIXING_SCALE", 0x3D000000),)
    if name == "truncate-stage-bf16":
        return (("fp32_bits_to_bf16", lambda bits: (bits >> 16) & 0xFFFF),)
    if name == "tie-high":
        real = impl._select

        def replacement(scores):
            count = len(scores)
            chosen = real(tuple(reversed(scores)))
            return tuple(sorted(count - 1 - slot for slot in chosen))
        return (("_select", replacement),)
    if name == "keep-rank-order":
        real = impl._select

        def replacement(scores):
            chosen = real(scores)
            return tuple(sorted(
                chosen,
                key=lambda slot: (-expected.score_value(scores[slot]), slot),
            ))
        return (("_select", replacement),)
    raise ValueError(f"unknown completed fault {name!r}")


def _distinguished_fixture(position=7):
    """Positive, head-distinguishing inputs with non-tied selectable scores."""
    heads, width = _HEADS, _INDEX
    rows = (position + 1) // 2
    x = (0x3F80,) * _STEP
    qr = (0x3F80,) * _Q_RANK
    weights = tuple(
        (0x3F00 if head % 2 == 0 else 0x3F80)
        for head in range(heads)
        for _ in range(_STEP)
    )
    w_codes = [0] * (heads * width * _Q_RANK)
    for row in range(heads * width):
        base = row * _Q_RANK
        block = row // 32
        for step in range(4):
            w_codes[base + (row * 37 + step * 101 + block * 7) % _Q_RANK] = \
                _FP8_POSITIVE[(step + block) % len(_FP8_POSITIVE)]
    scales = tuple(
        118 + ((index * 2 + 1) % 5)
        for index in range((heads * width // 32) * (_Q_RANK // 32))
    )
    params = _PARAMS_TYPE(FP8Matrix(
        heads * width, _Q_RANK, tuple(w_codes), scales), weights)
    packed = tuple(
        0x11 + ((row + byte) % 3) * 0x10 + (row + byte) % 3
        for row in range(rows)
        for byte in range(width // 2)
    )
    history = _HISTORY_TYPE(
        packed,
        tuple(125 + ((row * 2 + 1) % 4)
              for row in range(rows) for _ in range(width // 32)),
    )
    return x, qr, history, params


def _check_fault(test, name, *, position=7, zero_history=False,
                 index_head_dim=_INDEX, distinguished=False):
    if distinguished:
        x, qr, history, params = _distinguished_fixture(position)
    else:
        x, qr, history, params = fixture(
            position=position, index_head_dim=index_head_dim,
            zero_history=zero_history)
    baseline = wanted(x, qr, position, history, params,
                      index_head_dim=index_head_dim)
    faulty = wanted(x, qr, position, history, params,
                    index_head_dim=index_head_dim, fault=name)
    test.assertTrue(_differs(faulty, baseline), name)

    def execute(observe):
        with contextlib.ExitStack() as stack:
            for attribute, replacement in _fault_spec(
                    name, x, qr, position, _STEP, _Q_RANK, _HEADS,
                    index_head_dim):
                stack.enter_context(
                    patch.object(impl, attribute, replacement))
            return run(x, qr, position, history, params,
                       index_head_dim=index_head_dim, observe=observe)

    ordinary = execute(False)
    trace = execute(True)
    assert_output(test, ordinary, faulty)
    assert_trace(test, trace, faulty)
    assert_output(test, run(x, qr, position, history, params,
                            index_head_dim=index_head_dim), baseline)


def _public_fixture():
    x = _sequence(_FULL_STEP, 2)
    qr = _sequence(_FULL_Q_RANK, 5)
    weights = tuple([0x3F80]) * (_FULL_HEADS * _FULL_STEP)
    params = _PARAMS_TYPE(
        _fp8_matrix(_FULL_HEADS * _FULL_INDEX, _FULL_Q_RANK, code=0x38),
        weights,
    )
    return x, qr, _HISTORY_TYPE((), ()), params


def _score_fixture(name):
    """Directed BF16 rows whose selected landing produces a non-representable value."""
    heads, width = 2, _INDEX
    q = [0] * (heads * width)
    k = [0] * width
    if name == "truncate-dot":
        q[0] = k[0] = 0x3F89
        weights = (0x3F80, 0)
    elif name == "truncate-weighted":
        q[0], k[0] = 0x3F89, 0x3F80
        weights = (0x3F89, 0)
    elif name == "truncate-headsum":
        q[0] = q[width] = k[0] = 0x3F80
        weights = (0x3F81, 0x3F82)
    else:
        raise ValueError(f"unknown score landing fault {name!r}")
    return tuple(q), tuple(k), tuple(weights)


def _score_landing_patch(name, heads):
    real = impl.fp32_bits_to_bf16
    if name == "truncate-dot":
        targets = set(range(0, 2 * heads, 2))
    elif name == "truncate-weighted":
        targets = set(range(1, 2 * heads, 2))
    elif name == "truncate-headsum":
        targets = {2 * heads}
    else:
        raise ValueError(f"unknown score landing fault {name!r}")
    calls = {"value": 0}

    def replacement(bits):
        index = calls["value"]
        calls["value"] += 1
        if index in targets:
            return (bits >> 16) & 0xFFFF
        return real(bits)
    return replacement



class CombinationTests(unittest.TestCase):
    def test_private_shape_seams_and_trace(self):
        x, qr, history, params = fixture(position=7)
        result = assert_both(self, x, qr, 7, history, params)
        trace = run(x, qr, 7, history, params, observe=True)
        self.assertEqual(len(trace.output), min(expected.TOPK, 4))
        self.assertEqual(trace.output, tuple(sorted(set(trace.output))))
        self.assertEqual(len(result["q_projected_bf16"]), _HEADS * _INDEX)
        self.assertEqual(len(result["q_rotated_bf16"]), _HEADS * _INDEX)
        self.assertEqual(len(result["q_packed"]), _HEADS * _INDEX // 2)
        self.assertEqual(len(result["q_scales"]), _HEADS * _INDEX // 32)
        self.assertEqual(len(result["weights_projected_bf16"]), _HEADS)
        self.assertEqual(len(result["weights_scaled_bf16"]), _HEADS)
        self.assertEqual(len(result["score_bf16"]), 4)
        self.assertTrue(result["q_projected_bf16"])
        self.assertTrue(result["q_packed"])

    def test_empty_history_private_and_public_full_shape(self):
        x, qr, history, params = fixture(position=0)
        self.assertEqual(history.packed, ())
        result = assert_both(self, x, qr, 0, history, params)
        for name in expected.TRACE_FIELDS:
            self.assertEqual(result[name], (), name)

        x, qr, history, params = _public_fixture()
        ordinary = impl.full_indexer(x, qr, 0, history, params)
        trace = impl.trace_full_indexer(x, qr, 0, history, params)
        self.assertEqual(ordinary, ())
        self.assertIsInstance(trace, _TRACE_TYPE)
        for name in expected.TRACE_FIELDS:
            self.assertEqual(getattr(trace, name), (), name)
        self.assertEqual(len(params.weights_proj_bf16),
                         _FULL_HEADS * _FULL_STEP)

    def test_visibility_odd_completion_and_even_pending(self):
        for position in range(5):
            with self.subTest(position=position):
                rows = (position + 1) // 2
                x, qr, history, params = fixture(position=position)
                result = assert_both(self, x, qr, position, history, params)
                self.assertEqual(len(result["score_bf16"]), rows)
                self.assertEqual(
                    rows, position // 2 + (1 if position % 2 else 0))
                if rows:
                    self.assertEqual(
                        len(result["output"]), min(expected.TOPK, rows))

    def test_visible_counts_511_512_513_and_real_truncation(self):
        for position, rows, delivered in ((1021, 511, 511),
                                          (1023, 512, 512),
                                          (1025, 513, 512)):
            with self.subTest(position=position):
                x, qr, history, params = fixture(position=position)
                self.assertEqual((position + 1) // 2, rows)
                result = assert_both(self, x, qr, position, history, params)
                self.assertEqual(len(result["score_bf16"]), rows)
                output = result["output"]
                self.assertEqual(len(output), delivered)
                self.assertEqual(output, tuple(sorted(set(output))))
                self.assertTrue(all(0 <= slot < rows for slot in output))
                if rows > expected.TOPK:
                    self.assertEqual(len(set(output)), expected.TOPK)
                    self.assertTrue(set(range(rows)) - set(output))

    def test_full_topk_ties_select_lowest_slots(self):
        position = 1025
        x, qr, history, params = fixture(position=position, zero_history=True)
        result = assert_both(self, x, qr, position, history, params)
        self.assertEqual(set(result["score_bf16"]), {0})
        self.assertEqual(result["output"], tuple(range(expected.TOPK)))
        self.assertNotIn(expected.TOPK, result["output"])

    def test_negative_mixing_weights_are_preserved(self):
        x, qr, history, params = fixture(position=7)
        weights = tuple(
            [0xBF80] * _STEP + [0x3F80] * _STEP)
        negative = _PARAMS_TYPE(params.wq_b, weights)
        result = assert_both(self, x, qr, 7, history, negative)
        self.assertTrue(result["weights_scaled_bf16"][0] & 0x8000)
        self.assertFalse(result["weights_scaled_bf16"][1] & 0x8000)
        self.assertTrue(result["weights_scaled_bf16"][0] & 0x7FFF)
        self.assertTrue(result["weights_scaled_bf16"][1] & 0x7FFF)

    def test_tail_rotation_and_head_packing_boundaries(self):
        index_head_dim = 96
        x, qr, history, params = fixture(
            position=7, index_head_dim=index_head_dim)
        result = assert_both(self, x, qr, 7, history, params,
                             index_head_dim=index_head_dim)
        for head in range(_HEADS):
            base = head * index_head_dim
            prefix = index_head_dim - expected.ROPE_DIM
            self.assertEqual(
                result["q_rotated_bf16"][base:base + prefix],
                result["q_projected_bf16"][base:base + prefix])
            self.assertNotEqual(
                result["q_rotated_bf16"][base + prefix:base + index_head_dim],
                result["q_projected_bf16"][base + prefix:base + index_head_dim])
        self.assertEqual(len(result["q_packed"]),
                         _HEADS * index_head_dim // 2)
        self.assertEqual(len(result["q_scales"]),
                         _HEADS * index_head_dim // 32)

    def test_heads_are_distinguished(self):
        x, qr, history, params = _distinguished_fixture(position=7)
        result = assert_both(self, x, qr, 7, history, params)
        self.assertNotEqual(
            result["q_projected_bf16"][:_INDEX],
            result["q_projected_bf16"][_INDEX:2 * _INDEX])
        self.assertNotEqual(
            result["q_rotated_bf16"][:_INDEX],
            result["q_rotated_bf16"][_INDEX:2 * _INDEX])
        self.assertNotEqual(
            result["weights_projected_bf16"][0],
            result["weights_projected_bf16"][1])
        self.assertGreater(len(set(result["score_bf16"])), 1)

    def test_negative_score_reduction_is_signed(self):
        q = [0] * (_HEADS * _INDEX)
        k = [0] * _INDEX
        q[0] = q[_INDEX] = k[0] = 0x3F80
        weights = (0xBF00, 0x3E80)
        expected_bits = expected.expected_score(
            tuple(q), tuple(k), weights, _HEADS, _INDEX)
        actual = impl._score_row(
            tuple(q), tuple(k), weights, _HEADS, _INDEX)
        self.assertEqual(actual, expected_bits)
        self.assertTrue(actual & 0x8000)

    def test_score_ordered_head_reduction(self):
        q = [0] * (3 * _INDEX)
        k = [0] * _INDEX
        q[0], q[_INDEX], q[2 * _INDEX] = 0x4B80, 0x3F80, 0x4B80
        k[0] = 0x3F80
        weights = (0x3F80, 0x3F80, 0xBF80)
        expected_bits = expected.expected_score(
            tuple(q), tuple(k), weights, 3, _INDEX)
        self.assertEqual(expected_bits, 0)
        self.assertEqual(
            impl._score_row(tuple(q), tuple(k), weights, 3, _INDEX),
            expected_bits)

    def test_score_final_bf16_midpoints(self):
        for second, wanted in ((0x3BFE, 0x4001), (0x3C00, 0x4002),
                               (0x3C01, 0x4002)):
            with self.subTest(second=second):
                q = [0] * (_HEADS * _INDEX)
                k = [0] * _INDEX
                q[0], q[_INDEX], k[0] = 0x4001, second, 0x3F80
                weights = (0x3F80, 0x3F80)
                expected_bits = expected.expected_score(
                    tuple(q), tuple(k), weights, _HEADS, _INDEX)
                self.assertEqual(expected_bits, wanted)
                self.assertEqual(
                    impl._score_row(tuple(q), tuple(k), weights, _HEADS,
                                    _INDEX),
                    expected_bits)

    def test_dot_bf16_overflow_precedes_relu_and_cancellation(self):
        k = [0] * _INDEX
        k[0], k[1] = 0x3F80, 0x5D00
        q = [0] * (_HEADS * _INDEX)
        q[0], q[1] = 0x7F7F, 0x5D80
        q[_INDEX], q[_INDEX + 1] = 0xFF7F, 0xDD80
        weights = (0x3F80, 0x3F80)
        with self.assertRaisesRegex(ValueError, "indexer dot is nonfinite"):
            impl._score_row(tuple(q), tuple(k), weights, _HEADS, _INDEX)
        with self.assertRaisesRegex(ValueError,
                                    "score dot BF16 landing is non-finite"):
            expected.expected_score(tuple(q), tuple(k), weights, _HEADS,
                                    _INDEX)
        negative = [0] * _INDEX
        negative[0], negative[1] = 0xFF7F, 0xDD80
        with self.assertRaisesRegex(ValueError, "indexer dot is nonfinite"):
            impl._score_row(tuple(negative), tuple(k), (0x3F80,), 1, _INDEX)

    def test_results_repeat_and_inputs_stay_unchanged(self):
        x, qr, history, params = fixture(position=7)
        snapshot = (x, qr, history.packed, history.scales,
                    params.weights_proj_bf16, tuple(params.wq_b.w_codes),
                    tuple(params.wq_b.scale_b))
        ordinary = run(x, qr, 7, history, params)
        trace = run(x, qr, 7, history, params, observe=True)
        assert_output(self, ordinary, wanted(x, qr, 7, history, params))
        assert_trace(self, trace, wanted(x, qr, 7, history, params))
        self.assertEqual(trace.output, ordinary)
        self.assertEqual(
            snapshot,
            (x, qr, history.packed, history.scales,
             params.weights_proj_bf16, tuple(params.wq_b.w_codes),
             tuple(params.wq_b.scale_b)),
        )


class WiringFaultTests(unittest.TestCase):
    def test_score_row_stage_landings(self):
        for name in ("truncate-dot", "truncate-weighted", "truncate-headsum"):
            with self.subTest(fault=name):
                q, k, weights = _score_fixture(name)
                baseline = expected.expected_score(q, k, weights, _HEADS, _INDEX)
                faulty = expected.expected_score(
                    q, k, weights, _HEADS, _INDEX, fault=name)
                self.assertNotEqual(baseline, faulty, name)
                self.assertEqual(
                    impl._score_row(q, k, weights, _HEADS, _INDEX), baseline)
                with patch.object(
                        impl, "fp32_bits_to_bf16",
                        _score_landing_patch(name, _HEADS)):
                    actual = impl._score_row(q, k, weights, _HEADS, _INDEX)
                self.assertEqual(actual, faulty, name)

    def test_score_reduction_wrong_variants(self):
        cases = (
            ("skip-dot-bf16", (0x3F80, 0x3F80), (0x3F80, 0x3F81),
             (0x3F89, 0x3F89)),
            ("fp32-reduction", (0x3F80, 0x3F80), (0x3F80, 0x3F82),
             (0x4040, 0x3F89)),
        )
        for name, first, second, weights in cases:
            with self.subTest(variant=name):
                q = [0] * (_HEADS * _INDEX)
                k = [0] * _INDEX
                q[0], q[1] = first[0], first[1]
                q[_INDEX], q[_INDEX + 1] = first[0], first[1]
                k[0], k[1] = second[0], second[1]
                baseline = expected.expected_score(
                    tuple(q), tuple(k), weights, _HEADS, _INDEX)
                faulty = expected.expected_score(
                    tuple(q), tuple(k), weights, _HEADS, _INDEX, fault=name)
                self.assertNotEqual(baseline, faulty, name)
                self.assertEqual(
                    impl._score_row(tuple(q), tuple(k), weights, _HEADS,
                                    _INDEX),
                    baseline)
                wrong = _wrong_score_row(name)
                self.assertEqual(
                    wrong(tuple(q), tuple(k), weights, _HEADS, _INDEX),
                    faulty)

    def test_completed_wiring_faults(self):
        cases = (
            ("qr-uses-x", 7, False, False),
            ("weights-use-qr", 7, False, False),
            ("query-position", 7, False, False),
            ("slot-position", 7, False, False),
            ("index-main-profile", 7, False, False),
            ("mix-scale", 7, False, False),
            ("truncate-stage-bf16", 7, False, True),
            ("keep-rank-order", 7, False, True),
            ("tie-high", 1025, True, False),
        )
        for name, position, zero_history, distinguished in cases:
            with self.subTest(fault=name):
                _check_fault(self, name, position=position,
                             zero_history=zero_history,
                             distinguished=distinguished)


class RuntimeDomainTests(unittest.TestCase):
    def _extreme_quantizer(self, scale_code):
        def replacement(row, profile):
            return (
                (_EXTREME_BYTE,) * (len(row) // 2),
                (scale_code,) * (len(row) // 32),
            )
        return replacement

    def test_dot_product_infinity_is_a_running_failure(self):
        x, qr, _, params = fixture(position=7)
        rows = (7 + 1) // 2
        history = _HISTORY_TYPE(
            (_EXTREME_BYTE,) * (rows * _INDEX // 2),
            (_EXTREME_SCALE,) * (rows * _INDEX // 32),
        )
        with patch.object(impl, "fp4_act_quant",
                          self._extreme_quantizer(_EXTREME_SCALE)):
            for observe in (False, True):
                with self.assertRaisesRegex(ValueError,
                                            "indexer dot product"):
                    run(x, qr, 7, history, params, observe=observe)

    def test_injected_legal_reconstruction_infinity_is_rejected(self):
        # Scale 254 is injected: the natural index_qk quantizer stops below
        # this encoding, so this proves the stage guard, not natural reachability.
        x, qr, history, params = fixture(position=7)
        with patch.object(impl, "fp4_act_quant",
                          self._extreme_quantizer(_OVERFLOW_SCALE)):
            for observe in (False, True):
                with self.assertRaisesRegex(ValueError,
                                            "q reconstructed"):
                    run(x, qr, 7, history, params, observe=observe)

    def test_empty_public_shape_does_not_evaluate(self):
        x, qr, history, params = _public_fixture()
        with patch.object(impl, "fp8_linear",
                          side_effect=AssertionError("projection ran")):
            self.assertEqual(
                impl.full_indexer(x, qr, 0, history, params), ())


__all__ = (
    "CombinationTests", "RuntimeDomainTests", "WiringFaultTests",
    "assert_both", "assert_output", "assert_trace", "fixture",
    "history_fixture", "run", "wanted",
)


if __name__ == "__main__":
    unittest.main()
