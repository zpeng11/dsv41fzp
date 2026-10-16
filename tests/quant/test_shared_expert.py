#!/usr/bin/env python3
"""P0029 directed FP8 shared-expert acceptance; standard library only.

The numeric oracle is an independent test-side composition: activation
quantization expectations feed independent FP8 grouped-dot expectations, whose
BF16 projections feed the independent no-weight SwiGLU expectation, then a
second expected quantization feeds W2.  No shared-expert implementation helper
is used to construct an expected value.  Importing older test modules reuses
those already-independent Fraction/grid expectations without collecting their
suites.
"""

import argparse
import ctypes
import dataclasses
import decimal
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_act_quant as quant_expected  # noqa: E402
import test_expert as expert_expected  # noqa: E402
import test_fp8_compute as fp8_expected  # noqa: E402
from ref import shared_expert as impl  # noqa: E402


NAN = fp8_expected.NAN_SENTINEL
BRIDGE_FIELDS = expert_expected.BRIDGE_FIELDS
SMALL_FP8_CODES = (
    0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
    0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0,
)
TRACE_FIELDS = (
    "input_codes", "input_scales", "gate_bf16", "up_bf16", "bridge",
    "hidden_codes", "hidden_scales", "output_bf16",
)


class ValidationOrderMismatch(AssertionError):
    """A sentinel proving payload or arithmetic was reached before validation."""


def expected_linear(codes, scales, matrix):
    """Independent FP8 matrix application with the [N/32,K/32] scale grid."""
    outputs = []
    scale_cols = matrix.k // 32
    for row in range(matrix.n):
        weight_start = row * matrix.k
        scale_start = (row // 32) * scale_cols
        _, _, bf16 = fp8_expected.expected_trace(
            codes,
            matrix.w_codes[weight_start:weight_start + matrix.k],
            scales,
            matrix.scale_b[scale_start:scale_start + scale_cols],
        )
        outputs.append(bf16)
    return tuple(outputs)


def expected_shared_expert(input_bf16, w1, w2, w3):
    """Build every expected stage only from the expected preceding stage."""
    _, input_codes, input_scales = quant_expected.expected_trace(input_bf16)
    gate = expected_linear(input_codes, input_scales, w1)
    up = expected_linear(input_codes, input_scales, w3)
    bridge = expert_expected.expected_bridge(gate, up)
    _, hidden_codes, hidden_scales = quant_expected.expected_trace(bridge["bf16_bits"])
    output = expected_linear(hidden_codes, hidden_scales, w2)
    return {
        "input_codes": input_codes,
        "input_scales": input_scales,
        "gate_bf16": gate,
        "up_bf16": up,
        "bridge": bridge,
        "hidden_codes": hidden_codes,
        "hidden_scales": hidden_scales,
        "output_bf16": output,
    }


def matrix(n, k, seed=0, *, scale_base=0x7A):
    """Deterministic FP8 matrix with distinct rows and 32-row scale bands."""
    weights = tuple(
        SMALL_FP8_CODES[(row * 5 + col * 3 + col // 11 + seed) % len(SMALL_FP8_CODES)]
        for row in range(n) for col in range(k)
    )
    scale_cols = k // 32
    scales = tuple(
        scale_base + (scale_row * 3 + col + seed) % 4
        for scale_row in range(n // 32) for col in range(scale_cols)
    )
    return impl.FP8Matrix(n, k, weights, scales)


def constant_matrix(n, k, code, scale):
    return impl.FP8Matrix(
        n, k, (code,) * (n * k), (scale,) * ((n // 32) * (k // 32))
    )


def opposing_matrix(n, k, scale=0xFE):
    """Each row has positive and negative overflowing K blocks."""
    if k < 64:
        raise ValueError("opposing matrix needs at least two K blocks")
    row = (0x7E,) * 32 + (0xFE,) * 32 + (0,) * (k - 64)
    return impl.FP8Matrix(
        n, k, row * n, (scale,) * ((n // 32) * (k // 32))
    )


def fixture(d=32, h=32):
    anchors = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81, 0x8000, 0x0001)
    inputs = tuple(anchors[index % len(anchors)] for index in range(d))
    return inputs, matrix(h, d, 1), matrix(d, h, 2), matrix(h, d, 7)


def check_sequence(test, actual, expected, label, width=16):
    test.assertIs(type(actual), tuple, label)
    test.assertEqual(len(actual), len(expected), label)
    for index, (got, want) in enumerate(zip(actual, expected)):
        test.assertIs(type(got), int, f"{label}[{index}] type")
        test.assertGreaterEqual(got, 0, f"{label}[{index}] range")
        test.assertLess(got, 1 << width, f"{label}[{index}] range")
        fp8_expected.check_bits(got, want, f"{label}[{index}]", width)


def check_trace(test, actual, expected, label="trace"):
    test.assertIsInstance(actual, impl.SharedExpertTrace, label)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)), TRACE_FIELDS)
    for name in TRACE_FIELDS:
        value = getattr(actual, name)
        if name == "bridge":
            test.assertIsInstance(value, expert_expected.impl.BridgeTrace, label)
            for field in BRIDGE_FIELDS:
                width = 16 if field == "bf16_bits" else 32
                check_sequence(test, getattr(value, field), expected[name][field],
                               f"{label}.{name}.{field}", width)
        else:
            check_sequence(test, value, expected[name], f"{label}.{name}", 16)


def check_shared_expert(test, args, *, label="shared"):
    expected = expected_shared_expert(*args)
    traced = impl.trace_shared_expert(*args)
    check_trace(test, traced, expected, label)
    direct = impl.shared_expert(*args)
    check_sequence(test, direct, expected["output_bf16"], f"{label}.direct")
    return expected


class NumericTests(unittest.TestCase):
    def test_check_sequence_rejects_invalid_raw_values_and_classifies_nan(self):
        for actual in ((-1,), (True,), (1 << 16,)):
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                check_sequence(self, actual, (NAN,), "invalid-raw")
        check_sequence(self, (0x7FC1,), (NAN,), "nan-payload")

    def test_rectangular_32_64_96_all_stages_and_both_entries(self):
        for d, h in ((32, 64), (64, 96), (96, 32)):
            with self.subTest(d=d, h=h):
                check_shared_expert(self, fixture(d, h), label=f"d{d}-h{h}")

    def test_scale_grid_row_31_32_and_w2_shape(self):
        args = fixture(64, 96)
        expected = check_shared_expert(self, args, label="scale-grid")
        w1, w2 = args[1], args[2]
        self.assertNotEqual(
            w1.scale_b[:w1.k // 32],
            w1.scale_b[w1.k // 32:2 * (w1.k // 32)],
        )
        self.assertNotEqual(expected["gate_bf16"][31], expected["gate_bf16"][32])
        self.assertEqual(len(w2.scale_b), (w2.n // 32) * (w2.k // 32))
        self.assertEqual((w2.n, w2.k), (64, 96))

    def test_actual_two_quantizations_and_shared_first_quant_result(self):
        args = fixture(32, 64)
        with patch.object(impl, "act_quant", wraps=impl.act_quant) as quantize, \
             patch.object(impl, "fp8_grouped_dot", wraps=impl.fp8_grouped_dot) as dot, \
             patch.object(impl, "trace_swiglu", wraps=impl.trace_swiglu) as bridge:
            actual = impl.trace_shared_expert(*args)
        self.assertEqual(quantize.call_count, 2)
        self.assertEqual(quantize.call_args_list[0].args[0], args[0])
        self.assertEqual(quantize.call_args_list[1].args[0], actual.bridge.bf16_bits)
        h, d = args[1].n, args[2].n
        self.assertEqual(dot.call_count, 2 * h + d)
        for call in dot.call_args_list[:2 * h]:
            self.assertEqual(call.args[0], actual.input_codes)
            self.assertEqual(call.args[2], actual.input_scales)
            self.assertEqual(call.kwargs.get("output"), "bf16")
        for call in dot.call_args_list[2 * h:]:
            self.assertEqual(call.args[0], actual.hidden_codes)
            self.assertEqual(call.args[2], actual.hidden_scales)
        self.assertEqual(bridge.call_count, 1)
        self.assertIsNone(bridge.call_args.kwargs.get("route_weight_bits"))
        check_trace(self, actual, expected_shared_expert(*args), "actual-composition")

    def test_zero_signed_zero_and_finite_bitwise_classification(self):
        inputs = (0x0000, 0x8000, 0x0001, 0x8001) * 8
        zero = constant_matrix(32, 32, 0, 0x7F)
        expected = check_shared_expert(self, (inputs, zero, zero, zero), label="zeros")
        self.assertEqual(expected["output_bf16"], (0,) * 32)
        for name in ("gate_bf16", "up_bf16", "output_bf16"):
            self.assertTrue(all(code != NAN for code in expected[name]))


class SpecialValueTests(unittest.TestCase):
    def test_projection_infinities_are_recovered_by_real_bridge(self):
        inputs = (0x3F80,) * 32
        finite = constant_matrix(64, 32, 0x38, 0x7F)
        positive = constant_matrix(64, 32, 0x7E, 0xFE)
        negative = constant_matrix(64, 32, 0xFE, 0xFE)
        final = matrix(32, 64, 3)
        cases = (
            (positive, finite, 0x7F80, None),
            (finite, positive, None, 0x7F80),
            (finite, negative, None, 0xFF80),
            (positive, positive, 0x7F80, 0x7F80),
            (positive, negative, 0x7F80, 0xFF80),
        )
        for gate, up, gate_code, up_code in cases:
            with self.subTest(gate=gate_code, up=up_code):
                expected = check_shared_expert(
                    self, (inputs, gate, final, up), label="projection-inf"
                )
                if gate_code is not None:
                    self.assertEqual(expected["gate_bf16"], (gate_code,) * 64)
                if up_code is not None:
                    self.assertEqual(expected["up_bf16"], (up_code,) * 64)
                self.assertTrue(all(
                    code != NAN and (code & 0x7F80) != 0x7F80
                    for code in expected["bridge"]["bf16_bits"]
                ))

    def test_hidden_nonfinite_rejected_before_second_quant_and_w2(self):
        inputs = (0x3F80,) * 32
        gate = constant_matrix(64, 32, 0xFE, 0xFE)
        up = constant_matrix(64, 32, 0x38, 0x7F)
        final = matrix(32, 64, 3)
        _, codes, scales = quant_expected.expected_trace(inputs)
        self.assertEqual(expected_linear(codes, scales, gate), (0xFF80,) * 64)
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            with self.subTest(entry=entry.__name__), \
                 patch.object(impl, "act_quant", wraps=impl.act_quant) as quantize, \
                 patch.object(impl, "fp8_grouped_dot", wraps=impl.fp8_grouped_dot) as dot:
                with self.assertRaises(ValueError):
                    entry(inputs, gate, final, up)
                self.assertEqual(quantize.call_count, 1)
                self.assertEqual(dot.call_count, gate.n + up.n)

    def test_final_w2_infinity_and_nan_are_legal(self):
        inputs = (0x3F80,) * 32
        first = constant_matrix(64, 32, 0x38, 0x7F)
        for final, nan in (
            (constant_matrix(32, 64, 0x7E, 0xFE), False),
            (opposing_matrix(32, 64), True),
        ):
            with self.subTest(nan=nan):
                expected = check_shared_expert(
                    self, (inputs, first, final, first), label="final-special"
                )
                if nan:
                    self.assertTrue(all(code == NAN for code in expected["output_bf16"]))
                else:
                    self.assertEqual(expected["output_bf16"], (0x7F80,) * 32)

    def test_silu_arithmetic_error_propagates_without_partial_result(self):
        args = fixture()
        with patch.object(impl, "swiglu", side_effect=ArithmeticError("certification")):
            with self.assertRaisesRegex(ArithmeticError, "certification"):
                impl.shared_expert(*args)
        with patch.object(impl, "trace_swiglu", side_effect=ArithmeticError("certification")):
            with self.assertRaisesRegex(ArithmeticError, "certification"):
                impl.trace_shared_expert(*args)


class ValidationTests(unittest.TestCase):
    def test_input_type_length_content_and_memoryview_rejection(self):
        inputs, w1, w2, w3 = fixture()
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            for bad in (5, 1.5, None, True, iter(inputs), (code for code in inputs), {1, 2}):
                with self.subTest(entry=entry.__name__, bad=type(bad).__name__):
                    with self.assertRaises(TypeError):
                        entry(bad, w1, w2, w3)
            for bad in ((), inputs[:-1], inputs + (0,)):
                with self.assertRaises(ValueError):
                    entry(bad, w1, w2, w3)
            for bad, error in ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                               (65536, ValueError), (0x7F80, ValueError),
                               (0xFF80, ValueError), (0x7FC1, ValueError)):
                changed = inputs[:-1] + (bad,)
                with self.subTest(entry=entry.__name__, content=bad):
                    with self.assertRaises(error):
                        entry(changed, w1, w2, w3)
            multidim = memoryview(bytes(64)).cast("B", shape=(32, 2))
            with self.assertRaises(TypeError):
                entry(multidim, w1, w2, w3)

    def test_matrix_descriptor_dims_lengths_and_shapes(self):
        inputs, w1, w2, w3 = fixture()
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            with self.assertRaises(TypeError):
                entry(inputs, object(), w2, w3)
            changes = (
                (dict(n=True), TypeError), (dict(k=32.0), TypeError),
                (dict(n=0), ValueError), (dict(k=-32), ValueError),
                (dict(n=31), ValueError), (dict(k=33), ValueError),
                (dict(w_codes=w1.w_codes[:-1]), ValueError),
                (dict(w_codes=w1.w_codes + (0,)), ValueError),
                (dict(scale_b=()), ValueError),
                (dict(scale_b=w1.scale_b + (0,)), ValueError),
            )
            for change, error in changes:
                with self.subTest(entry=entry.__name__, change=tuple(change)):
                    with self.assertRaises(error):
                        entry(inputs, dataclasses.replace(w1, **change), w2, w3)
            with self.assertRaises(ValueError):
                entry(inputs, w1, matrix(64, 32), w3)
            with self.assertRaises(ValueError):
                entry(inputs, w1, w2, matrix(64, 32))

    def test_late_content_errors_in_each_matrix(self):
        inputs, w1, w2, w3 = fixture(32, 64)
        matrices = [w1, w2, w3]
        byte_errors = ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                       (256, ValueError), (0x7F, ValueError), (0xFF, ValueError))
        scale_errors = ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                        (256, ValueError), (0xFF, ValueError))
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            for position in range(3):
                for bad, error in byte_errors:
                    changed = list(matrices)
                    payload = list(changed[position].w_codes)
                    payload[-1] = bad
                    changed[position] = dataclasses.replace(changed[position], w_codes=payload)
                    with self.subTest(entry=entry.__name__, matrix=position, weight=bad), \
                         patch.object(impl, "act_quant",
                                      side_effect=ValidationOrderMismatch("compute started")):
                        with self.assertRaises(error):
                            entry(inputs, *changed)
                for bad, error in scale_errors:
                    changed = list(matrices)
                    payload = list(changed[position].scale_b)
                    payload[-1] = bad
                    changed[position] = dataclasses.replace(changed[position], scale_b=payload)
                    with self.subTest(entry=entry.__name__, matrix=position, scale=bad), \
                         patch.object(impl, "act_quant",
                                      side_effect=ValidationOrderMismatch("compute started")):
                        with self.assertRaises(error):
                            entry(inputs, *changed)

    def test_multidimensional_matrix_memoryviews_rejected(self):
        inputs, w1, w2, w3 = fixture()
        weights = memoryview(bytes(w1.n * w1.k)).cast("B", shape=(w1.n, w1.k))
        scales = memoryview(bytes(len(w1.scale_b))).cast(
            "B", shape=(w1.n // 32, w1.k // 32)
        )
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            with self.assertRaises(TypeError):
                entry(inputs, dataclasses.replace(w1, w_codes=weights), w2, w3)
            with self.assertRaises(TypeError):
                entry(inputs, dataclasses.replace(w1, scale_b=scales), w2, w3)

    def test_all_metadata_precedes_any_payload_read(self):
        class ExplodingSequence(Sequence):
            def __init__(self, length):
                self.length = length
                self.reads = 0
            def __len__(self):
                return self.length
            def __getitem__(self, index):
                self.reads += 1
                raise ValidationOrderMismatch("payload read before metadata rejection")

        for entry in (impl.shared_expert, impl.trace_shared_expert):
            short_input = ExplodingSequence(31)
            with self.assertRaises(ValueError):
                entry(short_input, matrix(32, 32), matrix(32, 32), matrix(32, 32))
            self.assertEqual(short_input.reads, 0)

            bad_weights = ExplodingSequence(32 * 32 - 1)
            descriptor = impl.FP8Matrix(32, 32, bad_weights, ExplodingSequence(1))
            with self.assertRaises(ValueError):
                entry(ExplodingSequence(32), descriptor, matrix(32, 32), matrix(32, 32))
            self.assertEqual(bad_weights.reads, 0)

            payloads = [ExplodingSequence(32), ExplodingSequence(32 * 32),
                        ExplodingSequence(1), ExplodingSequence(64 * 32),
                        ExplodingSequence(2), ExplodingSequence(32 * 32),
                        ExplodingSequence(1)]
            bad_w2 = impl.FP8Matrix(64, 32, payloads[3], payloads[4])
            with self.assertRaises(ValueError):
                entry(payloads[0], impl.FP8Matrix(32, 32, payloads[1], payloads[2]),
                      bad_w2, impl.FP8Matrix(32, 32, payloads[5], payloads[6]))
            self.assertTrue(all(payload.reads == 0 for payload in payloads))

    def test_snapshot_shrink_and_growth_rejected_before_compute(self):
        class ChangingSequence(Sequence):
            def __init__(self, reported_length, values):
                self.reported_length = reported_length
                self.values = tuple(values)
            def __len__(self):
                return self.reported_length
            def __getitem__(self, index):
                return self.values[index]

        inputs, w1, w2, w3 = fixture()
        cases = []
        for values in (inputs, w1.w_codes, w1.scale_b):
            cases.append(ChangingSequence(len(values), values[:-1]))
            cases.append(ChangingSequence(len(values), values + (0,)))
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            for index, changing in enumerate(cases):
                values = [inputs, w1, w2, w3]
                if index < 2:
                    values[0] = changing
                elif index < 4:
                    values[1] = dataclasses.replace(w1, w_codes=changing)
                else:
                    values[1] = dataclasses.replace(w1, scale_b=changing)
                with self.subTest(entry=entry.__name__, case=index), \
                     patch.object(impl, "act_quant",
                                  side_effect=ValidationOrderMismatch("compute started")):
                    with self.assertRaises(ValueError):
                        entry(*values)

    def test_validation_precedes_compute_for_late_matrix_errors(self):
        inputs, w1, w2, w3 = fixture(32, 64)
        bad = dataclasses.replace(w3, scale_b=w3.scale_b[:-1] + (0xFF,))
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            with patch.object(impl, "act_quant",
                              side_effect=ValidationOrderMismatch("compute started")):
                with self.assertRaises(ValueError):
                    entry(inputs, w1, w2, bad)

    def test_computation_consumes_only_snapshots_after_first_quantization(self):
        class CountingSequence(Sequence):
            def __init__(self, values):
                self.values = tuple(values)
                self.locked = False
                self.reads = 0
            def __len__(self):
                return len(self.values)
            def __getitem__(self, index):
                if self.locked:
                    raise ValidationOrderMismatch("original sequence read after snapshot")
                self.reads += 1
                return self.values[index]

        base = fixture(32, 64)
        expected = expected_shared_expert(*base)
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            sequences = [CountingSequence(values) for values in (
                base[0], base[1].w_codes, base[1].scale_b,
                base[2].w_codes, base[2].scale_b,
                base[3].w_codes, base[3].scale_b,
            )]
            values = (
                sequences[0],
                impl.FP8Matrix(base[1].n, base[1].k, sequences[1], sequences[2]),
                impl.FP8Matrix(base[2].n, base[2].k, sequences[3], sequences[4]),
                impl.FP8Matrix(base[3].n, base[3].k, sequences[5], sequences[6]),
            )
            real_quant = impl.act_quant
            def locking_quant(snapshot):
                for sequence in sequences:
                    sequence.locked = True
                return real_quant(snapshot)
            with patch.object(impl, "act_quant", side_effect=locking_quant):
                actual = entry(*values)
            self.assertTrue(all(sequence.locked and sequence.reads for sequence in sequences))
            if entry is impl.trace_shared_expert:
                check_trace(self, actual, expected, "snapshot-only-trace")
            else:
                check_sequence(self, actual, expected["output_bf16"], "snapshot-only-direct")

    def test_inputs_unchanged_and_readonly_storage_may_be_shared(self):
        inputs, w1, w2, _ = fixture(32, 64)
        mutable_input = list(inputs)
        weights, scales = list(w1.w_codes), list(w1.scale_b)
        shared = impl.FP8Matrix(w1.n, w1.k, weights, scales)
        snapshot = (mutable_input[:], weights[:], scales[:])
        check_shared_expert(self, (mutable_input, shared, w2, shared), label="shared-readonly")
        self.assertEqual((mutable_input, weights, scales), snapshot)

        def mutable_args(values):
            data, first, second, third = values
            payloads = [list(data), list(first.w_codes), list(first.scale_b),
                        list(second.w_codes), list(second.scale_b),
                        list(third.w_codes), list(third.scale_b)]
            return payloads, (
                payloads[0],
                impl.FP8Matrix(first.n, first.k, payloads[1], payloads[2]),
                impl.FP8Matrix(second.n, second.k, payloads[3], payloads[4]),
                impl.FP8Matrix(third.n, third.k, payloads[5], payloads[6]),
            )

        payloads, values = mutable_args(fixture(32, 64))
        payloads[-1][-1] = 0xFF
        snapshots = [payload[:] for payload in payloads]
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            with self.assertRaises(ValueError):
                entry(*values)
            self.assertEqual(payloads, snapshots)

        hidden_values = (
            (0x3F80,) * 32,
            constant_matrix(64, 32, 0xFE, 0xFE),
            matrix(32, 64, 3),
            constant_matrix(64, 32, 0x38, 0x7F),
        )
        payloads, values = mutable_args(hidden_values)
        snapshots = [payload[:] for payload in payloads]
        for entry in (impl.shared_expert, impl.trace_shared_expert):
            with self.assertRaises(ValueError):
                entry(*values)
            self.assertEqual(payloads, snapshots)


class StructureTests(unittest.TestCase):
    def test_frozen_matrix_and_trace_tuple_fields(self):
        args = fixture(32, 64)
        trace = impl.trace_shared_expert(*args)
        self.assertTrue(dataclasses.is_dataclass(trace))
        for name in TRACE_FIELDS:
            value = getattr(trace, name)
            if name != "bridge":
                self.assertIs(type(value), tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output_bf16 = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            args[1].n = 32

    def test_plain_and_trace_entries_share_evaluate_core(self):
        sentinel = object()
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.shared_expert(*fixture()), sentinel)
            self.assertIs(core.call_args.kwargs["observe"], False)
            self.assertIs(impl.trace_shared_expert(*fixture()), sentinel)
            self.assertIs(core.call_args.kwargs["observe"], True)

    def test_public_upstream_calls_are_composed_without_route_weight(self):
        args = fixture()
        input_codes, input_scales = (0x11,) * 32, (0x22,)
        hidden = (0x3F80,) * 32
        hidden_codes, hidden_scales = (0x33,) * 32, (0x44,)
        outputs = iter((0x3F00 + index for index in range(96)))
        with patch.object(impl, "act_quant",
                          side_effect=((input_codes, input_scales),
                                       (hidden_codes, hidden_scales))) as quantize, \
             patch.object(impl, "fp8_grouped_dot",
                          side_effect=lambda *a, **k: next(outputs)) as dot, \
             patch.object(impl, "swiglu", return_value=hidden) as bridge:
            result = impl.shared_expert(*args)
        self.assertEqual(quantize.call_count, 2)
        self.assertEqual(quantize.call_args_list[0].args[0], args[0])
        self.assertEqual(quantize.call_args_list[1].args[0], hidden)
        self.assertEqual(dot.call_count, 96)
        self.assertEqual(bridge.call_count, 1)
        self.assertNotIn("route_weight_bits", bridge.call_args.kwargs)
        self.assertEqual(len(result), 32)


class EnvironmentTests(unittest.TestCase):
    def test_decimal_ambient_context_is_not_inherited_or_polluted(self):
        args = fixture()
        expected = expected_shared_expert(*args)
        for rounding in (decimal.ROUND_FLOOR, decimal.ROUND_CEILING):
            with decimal.localcontext() as context:
                context.prec, context.Emin, context.Emax = 2, -2, 2
                context.rounding = rounding
                for signal in context.traps:
                    context.traps[signal] = True
                context.clear_flags()
                before = (context.prec, context.Emin, context.Emax, context.rounding,
                          dict(context.traps), dict(context.flags))
                self.assertEqual(impl.shared_expert(*args), expected["output_bf16"])
                traced = impl.trace_shared_expert(*args)
                self.assertEqual(traced.output_bf16, expected["output_bf16"])
                after = (context.prec, context.Emin, context.Emax, context.rounding,
                         dict(context.traps), dict(context.flags))
                self.assertEqual(after, before)

    def test_masked_rounding_denormal_modes_preserve_controls_and_sticky(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))

        class Fenv(ctypes.Structure):
            _fields_ = [
                ("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                ("mxcsr", ctypes.c_uint),
            ]

        self.assertEqual((ctypes.sizeof(Fenv), Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(Fenv),)
            function.restype = ctypes.c_int
        saved = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        args = fixture()
        expected = expected_shared_expert(*args)
        modes = tuple(
            (f"round-{rounding:#x}-denorm-{denormals:#x}", rounding | denormals)
            for rounding in (0, 0x2000, 0x4000, 0x6000)
            for denormals in (0, 0x8000, 0x40, 0x8040)
        )
        records, failures = [], []
        invalid_input = args[0][:-1] + (0x7F80,)
        hidden_args = (
            (0x3F80,) * 32,
            constant_matrix(64, 32, 0xFE, 0xFE),
            matrix(32, 64, 3),
            constant_matrix(64, 32, 0x38, 0x7F),
        )
        try:
            for mode_name, mode in modes:
                for status in (0, 0x3F):
                    for entry in (impl.shared_expert, impl.trace_shared_expert):
                        for kind, values, expected_error in (
                            ("success", args, None),
                            ("input-reject", (invalid_input, *args[1:]), ValueError),
                            ("hidden-reject", hidden_args, ValueError),
                        ):
                            setting = Fenv.from_buffer_copy(bytes(saved))
                            setting.mxcsr = 0x1F80 | mode | status
                            setting.control = ((setting.control & ~0xC3F) |
                                               ((mode >> 3) & 0xC00) | 0x3F)
                            setting.status = (setting.status & ~0x3F) | status
                            if library.fesetenv(ctypes.byref(setting)):
                                failures.append((mode_name, status, entry.__name__, kind, "set"))
                                continue
                            before = Fenv()
                            library.fegetenv(ctypes.byref(before))
                            label = (mode_name, status, entry.__name__, kind)
                            if bytes(before) != bytes(setting):
                                failures.append(label + ("setting not installed",))
                            error = None
                            try:
                                result = entry(*values)
                            except Exception as caught:
                                result, error = None, caught
                            after = Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if ((expected_error is None and error is not None) or
                                    (expected_error is not None and type(error) is not expected_error)):
                                failures.append(label + ("wrong outcome", type(error).__name__ if error else None))
                            if (after.mxcsr & ~0x3F, after.control) != (
                                before.mxcsr & ~0x3F, before.control
                            ):
                                failures.append(label + ("control changed",))
                            if (after.mxcsr & status) != status or (after.status & status) != status:
                                failures.append(label + ("existing sticky cleared",))
                            if expected_error is None:
                                records.append((entry, result, label))
        finally:
            restore = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restore, 0)
        restored = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(restored)), 0)
        self.assertEqual(bytes(restored), bytes(saved))
        self.assertEqual(failures, [])
        for entry, result, label in records:
            if entry is impl.trace_shared_expert:
                check_trace(self, result, expected, ".".join(map(str, label)))
            else:
                check_sequence(self, result, expected["output_bf16"],
                               ".".join(map(str, label)))


class HarnessTests(unittest.TestCase):
    def test_absolute_runner_outside_source_and_only_selected_new_case(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory(prefix="p0029-cwd-") as directory:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--suite", "numeric",
                 "--case", "test_zero_signed_zero"],
                cwd=directory, env=environment, capture_output=True, text=True, timeout=120,
            )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("P0029_MEASURABLE_CASES 1", process.stdout)
        self.assertNotIn("test_expert.", process.stderr)
        self.assertNotIn("test_fp8_compute.", process.stderr)
        self.assertNotIn("test_act_quant.", process.stderr)

    def test_runner_error_skip_and_missing_dependency_are_nonzero(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        script = Path(__file__).resolve()
        for control in ("error", "skip"):
            process = subprocess.run(
                [sys.executable, str(script), "--control", control],
                env=environment, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(process.returncode, 0, control)
        with tempfile.TemporaryDirectory(prefix="p0029-missing-") as directory:
            copied = Path(directory) / script.name
            copied.write_bytes(script.read_bytes())
            process = subprocess.run(
                [sys.executable, str(copied), "--suite", "numeric"],
                cwd=directory, env=environment, capture_output=True, text=True, timeout=60,
            )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("ModuleNotFoundError", process.stderr)


NUMERIC_CLASSES = (NumericTests, SpecialValueTests, StructureTests)
SUITE_CLASSES = {
    "numeric": NUMERIC_CLASSES,
    "validation": (ValidationTests,),
    "environment": (EnvironmentTests,),
    "harness": (HarnessTests,),
    "all": (*NUMERIC_CLASSES, ValidationTests, EnvironmentTests, HarnessTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def gather_suite(arguments):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(case) for case in SUITE_CLASSES[arguments.suite]
    )
    if arguments.cases:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(selector in test.id() for selector in arguments.cases)
        )
    return suite


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0029 FP8 shared-expert acceptance")
    parser.add_argument("--suite", choices=tuple(SUITE_CLASSES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0029 runner skip control")
                raise RuntimeError("P0029 runner error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        suite = gather_suite(arguments)
    count = suite.countTestCases()
    print(f"P0029_MEASURABLE_CASES {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    print("P0029 FP8 shared-expert acceptance; standard library only", flush=True)
    print(f"Python: {sys.version}; platform: {platform.platform()}; machine: {platform.machine()}",
          flush=True)
    sys.exit(main())
