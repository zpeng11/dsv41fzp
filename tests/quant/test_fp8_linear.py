#!/usr/bin/env python3
"""P0038 standalone FP8 matrix reference acceptance; standard library only.

Expectations reuse the independently accepted activation-quantization and FP8
grouped-dot components from existing test modules.  They never call the new
reference or a copy of its row traversal to construct an expected value.

Entry points:
    python3 tests/quant/test_fp8_linear.py
    python3 tests/quant/test_fp8_linear.py --suite numeric
    python3 tests/quant/test_fp8_linear.py --suite sensitivity
    python3 tests/quant/test_fp8_linear.py --case <name substring>
"""

import argparse
import ctypes
import dataclasses
import hashlib
import importlib.util
import json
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
import test_fp8_compute as fp8_expected  # noqa: E402
from ref import fp8_linear as impl  # noqa: E402
from ref import shared_expert  # noqa: E402


NAN = fp8_expected.NAN_SENTINEL
TRACE_FIELDS = ("input_codes", "input_scales", "output_bf16")
SMALL_FP8_CODES = (
    0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
    0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0,
)
INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81, 0x8000, 0x0001)


class ValidationOrderMismatch(AssertionError):
    """A sentinel proving payload or arithmetic was reached before validation."""


def matrix(n, k, seed=0, *, scale_base=0x7A):
    """Deterministic matrix with distinct rows and per-block K scales."""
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
    return impl.FP8Matrix(n, k, (code,) * (n * k), (scale,) * ((n // 32) * (k // 32)))


def opposing_matrix(n, k, scale=0xFE):
    """Row with positive and negative overflowing K blocks."""
    row = (0x7E,) * 32 + (0xFE,) * 32 + (0,) * (k - 64)
    return impl.FP8Matrix(n, k, row * n, (scale,) * ((n // 32) * (k // 32)))


def fixture(n=64, k=96):
    inputs = tuple(INPUT_ANCHORS[index % len(INPUT_ANCHORS)] for index in range(k))
    return inputs, matrix(n, k, 1)


def expected_linear(input_bf16, descriptor):
    """Compose accepted quantization and dot expectations row by row."""
    _, input_codes, input_scales = quant_expected.expected_trace(input_bf16)
    scale_cols = descriptor.k // 32
    output = []
    for row in range(descriptor.n):
        weight_start = row * descriptor.k
        scale_start = (row // 32) * scale_cols
        _, _, bf16 = fp8_expected.expected_trace(
            input_codes,
            descriptor.w_codes[weight_start:weight_start + descriptor.k],
            input_scales,
            descriptor.scale_b[scale_start:scale_start + scale_cols],
        )
        output.append(bf16)
    return input_codes, input_scales, tuple(output)


def check_sequence(test, actual, expected, label, width=16):
    test.assertIs(type(actual), tuple, label)
    test.assertEqual(len(actual), len(expected), label)
    for index, (got, want) in enumerate(zip(actual, expected)):
        test.assertIs(type(got), int, f"{label}[{index}] type")
        test.assertGreaterEqual(got, 0, f"{label}[{index}] range")
        test.assertLess(got, 1 << width, f"{label}[{index}] range")
        fp8_expected.check_bits(got, want, f"{label}[{index}]", width)


def check_trace(test, actual, expected, label="trace"):
    test.assertIsInstance(actual, impl.Fp8LinearTrace, label)
    test.assertEqual(tuple(field.name for field in dataclasses.fields(actual)), TRACE_FIELDS)
    for name in TRACE_FIELDS:
        width = 16 if name == "output_bf16" else 8
        check_sequence(test, getattr(actual, name), expected[name], f"{label}.{name}", width)


def check_linear(test, input_bf16, descriptor, *, label="matrix"):
    input_codes, input_scales, output = expected_linear(input_bf16, descriptor)
    traced = impl.trace_fp8_linear(input_bf16, descriptor)
    check_trace(test, traced, {
        "input_codes": input_codes,
        "input_scales": input_scales,
        "output_bf16": output,
    }, label)
    direct = impl.fp8_linear(input_bf16, descriptor)
    check_sequence(test, direct, output, f"{label}.direct")
    return output


class NumericTests(unittest.TestCase):
    def test_rectangular_multiple_scale_blocks_first_last_and_full_output(self):
        for n, k in ((64, 96), (96, 64), (64, 128)):
            with self.subTest(n=n, k=k):
                inputs, descriptor = fixture(n, k)
                output = check_linear(self, inputs, descriptor, label=f"n{n}-k{k}")
                self.assertEqual(len(output), n)
                scale_cols = k // 32
                first_row = descriptor.scale_b[:scale_cols]
                second_row = descriptor.scale_b[scale_cols:2 * scale_cols]
                self.assertNotEqual(first_row, second_row)
                if n >= 96:
                    third_row = descriptor.scale_b[2 * scale_cols:3 * scale_cols]
                    self.assertNotEqual(second_row, third_row)
                self.assertNotEqual(output[0], output[n - 1])
                self.assertNotEqual(output[31], output[32])

    def test_actual_quantization_is_consumed_once_by_every_row(self):
        inputs, descriptor = fixture(64, 96)
        _, expected_codes, expected_scales = quant_expected.expected_trace(inputs)
        expected = expected_linear(inputs, descriptor)[2]
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            with patch.object(impl, "act_quant", wraps=impl.act_quant) as quantize, \
                 patch.object(impl, "fp8_grouped_dot", wraps=impl.fp8_grouped_dot) as dot, \
                 patch.object(shared_expert, "_linear",
                              side_effect=AssertionError("old linear helper used")):
                result = entry(inputs, descriptor)
            self.assertEqual(quantize.call_count, 1)
            self.assertEqual(quantize.call_args.args[0], inputs)
            self.assertEqual(dot.call_count, descriptor.n)
            for call in dot.call_args_list:
                self.assertEqual(call.args[0], expected_codes)
                self.assertEqual(call.args[2], expected_scales)
                self.assertEqual(call.kwargs.get("output"), "bf16")
            if entry is impl.trace_fp8_linear:
                self.assertEqual(result.output_bf16, expected)
            else:
                self.assertEqual(result, expected)

    def test_hand_derived_block_first_layout_basis(self):
        n, k = 64, 64
        inputs = (0x3F80,) * k
        _, input_codes, input_scales = quant_expected.expected_trace(inputs)
        scale_table = ((0x7A, 0x7C), (0x7E, 0x80))
        weights = []
        for row in range(n):
            row_weights = [0] * k
            row_weights[32 * (row % 2)] = 0x38
            weights.extend(row_weights)
        descriptor = impl.FP8Matrix(
            n, k, tuple(weights),
            tuple(code for block in scale_table for code in block),
        )

        basis = {}
        for n_block, scale_row in enumerate(scale_table):
            for k_block in range(2):
                marker_row = [0] * k
                marker_row[32 * k_block] = 0x38
                _, _, bf16 = fp8_expected.expected_trace(
                    input_codes, tuple(marker_row), input_scales, scale_row
                )
                basis[(n_block, k_block)] = bf16
        self.assertEqual(len(set(basis.values())), 4)
        expected = tuple(basis[(row // 32, row % 2)] for row in range(n))

        traced = impl.trace_fp8_linear(inputs, descriptor)
        self.assertEqual(traced.output_bf16, expected)
        self.assertEqual(impl.fp8_linear(inputs, descriptor), expected)
        self.assertEqual(expected[0], basis[(0, 0)])
        self.assertEqual(expected[31], basis[(0, 1)])
        self.assertEqual(expected[32], basis[(1, 0)])
        self.assertEqual(expected[63], basis[(1, 1)])

    def test_success_infinity_and_nan_are_results_not_failures(self):
        n, k = 64, 96
        inputs = (0x3F80,) * k
        cases = (
            ("positive-inf", constant_matrix(n, k, 0x7E, 0xFE), 0x7F80, False),
            ("negative-inf", constant_matrix(n, k, 0xFE, 0xFE), 0xFF80, False),
            ("opposite-inf-nan", opposing_matrix(n, k), NAN, True),
        )
        for label, descriptor, expected_code, is_nan in cases:
            with self.subTest(label=label):
                check_linear(self, inputs, descriptor, label=label)
                actual = impl.trace_fp8_linear(inputs, descriptor).output_bf16
                self.assertEqual(impl.fp8_linear(inputs, descriptor), actual)
                self.assertEqual(len(actual), n)
                for code in actual:
                    if is_nan:
                        self.assertTrue(fp8_expected.is_nan_bf16_bits(code), code)
                    else:
                        self.assertEqual(code, expected_code)


class StructureTests(unittest.TestCase):
    def test_frozen_trace_fields_and_plain_trace_share_core(self):
        inputs, descriptor = fixture(32, 64)
        trace = impl.trace_fp8_linear(inputs, descriptor)
        self.assertTrue(dataclasses.is_dataclass(trace))
        for name in TRACE_FIELDS:
            self.assertIs(type(getattr(trace, name)), tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            trace.output_bf16 = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            descriptor.n = 32

        sentinel = object()
        with patch.object(impl, "_evaluate", return_value=sentinel) as core:
            self.assertIs(impl.fp8_linear(inputs, descriptor), sentinel)
            self.assertIs(core.call_args.kwargs["observe"], False)
            self.assertIs(impl.trace_fp8_linear(inputs, descriptor), sentinel)
            self.assertIs(core.call_args.kwargs["observe"], True)

    def test_matrix_type_is_the_shared_expert_alias(self):
        self.assertIs(impl.FP8Matrix, shared_expert.FP8Matrix)
        inputs, descriptor = fixture(32, 64)
        self.assertIsInstance(descriptor, shared_expert.FP8Matrix)
        self.assertIsInstance(descriptor, impl.FP8Matrix)


class ValidationTests(unittest.TestCase):
    def test_input_type_bool_width_length_and_memoryview_rejection(self):
        inputs, descriptor = fixture(32, 64)
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            for bad in (5, 1.5, None, True, iter(inputs), (code for code in inputs), {1, 2}):
                with self.subTest(entry=entry.__name__, bad=type(bad).__name__):
                    with self.assertRaises(TypeError):
                        entry(bad, descriptor)
            for bad in ((), inputs[:-1], inputs + (0,)):
                with self.assertRaises(ValueError):
                    entry(bad, descriptor)
            for bad, error in ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                               (65536, ValueError), (0x7F80, ValueError),
                               (0xFF80, ValueError), (0x7FC1, ValueError)):
                with self.subTest(entry=entry.__name__, content=bad):
                    with self.assertRaises(error):
                        entry(inputs[:-1] + (bad,), descriptor)
            multidim = memoryview(bytes(128)).cast("B", shape=(64, 2))
            with self.assertRaises(TypeError):
                entry(multidim, descriptor)

    def test_matrix_descriptor_dims_lengths_and_shapes(self):
        inputs, descriptor = fixture(32, 64)
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            with self.assertRaises(TypeError):
                entry(inputs, object())
            changes = (
                (dict(n=True), TypeError), (dict(k=32.0), TypeError),
                (dict(n=0), ValueError), (dict(k=-32), ValueError),
                (dict(n=31), ValueError), (dict(k=33), ValueError),
                (dict(w_codes=descriptor.w_codes[:-1]), ValueError),
                (dict(w_codes=descriptor.w_codes + (0,)), ValueError),
                (dict(scale_b=()), ValueError),
                (dict(scale_b=descriptor.scale_b + (0,)), ValueError),
            )
            for change, error in changes:
                with self.subTest(entry=entry.__name__, change=tuple(change)):
                    with self.assertRaises(error):
                        entry(inputs, dataclasses.replace(descriptor, **change))

    def test_late_invalid_weight_and_scale_precede_compute(self):
        inputs, descriptor = fixture(64, 96)
        weight_errors = ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                         (256, ValueError), (0x7F, ValueError), (0xFF, ValueError))
        scale_errors = ((True, TypeError), (1.0, TypeError), (-1, ValueError),
                        (256, ValueError), (0xFF, ValueError))
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            for bad, error in weight_errors:
                changed = dataclasses.replace(
                    descriptor, w_codes=descriptor.w_codes[:-1] + (bad,)
                )
                with self.subTest(entry=entry.__name__, weight=bad), \
                     patch.object(impl, "act_quant",
                                  side_effect=ValidationOrderMismatch("compute started")), \
                     patch.object(impl, "fp8_grouped_dot",
                                  side_effect=ValidationOrderMismatch("dot started")):
                    with self.assertRaises(error):
                        entry(inputs, changed)
            for bad, error in scale_errors:
                changed = dataclasses.replace(
                    descriptor, scale_b=descriptor.scale_b[:-1] + (bad,)
                )
                with self.subTest(entry=entry.__name__, scale=bad), \
                     patch.object(impl, "act_quant",
                                  side_effect=ValidationOrderMismatch("compute started")), \
                     patch.object(impl, "fp8_grouped_dot",
                                  side_effect=ValidationOrderMismatch("dot started")):
                    with self.assertRaises(error):
                        entry(inputs, changed)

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

        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            short_input = ExplodingSequence(31)
            with self.assertRaises(ValueError):
                entry(short_input, matrix(32, 32))
            self.assertEqual(short_input.reads, 0)

            bad_weights = ExplodingSequence(32 * 32 - 1)
            descriptor = impl.FP8Matrix(32, 32, bad_weights, ExplodingSequence(1))
            with self.assertRaises(ValueError):
                entry(ExplodingSequence(32), descriptor)
            self.assertEqual(bad_weights.reads, 0)

            dims = ExplodingSequence(32 * 32)
            descriptor = impl.FP8Matrix(31, 32, dims, ExplodingSequence(1))
            with self.assertRaises(ValueError):
                entry(ExplodingSequence(32), descriptor)
            self.assertEqual(dims.reads, 0)

    def test_snapshot_length_change_rejected_before_compute(self):
        class ChangingSequence(Sequence):
            def __init__(self, reported_length, values):
                self.reported_length = reported_length
                self.values = tuple(values)

            def __len__(self):
                return self.reported_length

            def __getitem__(self, index):
                return self.values[index]

        inputs, descriptor = fixture(32, 64)
        cases = (
            (0, ChangingSequence(len(inputs), inputs[:-1])),
            (0, ChangingSequence(len(inputs), inputs + (0,))),
            (1, ChangingSequence(len(descriptor.w_codes), descriptor.w_codes[:-1])),
            (1, ChangingSequence(len(descriptor.w_codes), descriptor.w_codes + (0,))),
            (2, ChangingSequence(len(descriptor.scale_b), descriptor.scale_b[:-1])),
            (2, ChangingSequence(len(descriptor.scale_b), descriptor.scale_b + (0,))),
        )
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            for position, changing in cases:
                values = [inputs, descriptor]
                if position == 0:
                    values[0] = changing
                elif position == 1:
                    values[1] = dataclasses.replace(descriptor, w_codes=changing)
                else:
                    values[1] = dataclasses.replace(descriptor, scale_b=changing)
                with self.subTest(entry=entry.__name__, position=position), \
                     patch.object(impl, "act_quant",
                                  side_effect=ValidationOrderMismatch("compute started")):
                    with self.assertRaises(ValueError):
                        entry(*values)

    def test_inputs_unchanged_on_success_and_failure(self):
        inputs, descriptor = fixture(32, 64)
        mutable_input = list(inputs)
        weights, scales = list(descriptor.w_codes), list(descriptor.scale_b)
        shared = impl.FP8Matrix(descriptor.n, descriptor.k, weights, scales)
        snapshot = (mutable_input[:], weights[:], scales[:])
        check_linear(self, mutable_input, shared, label="mutable-success")
        self.assertEqual((mutable_input, weights, scales), snapshot)

        bad_weights = list(descriptor.w_codes)
        bad_weights[-1] = 0xFF
        bad = impl.FP8Matrix(descriptor.n, descriptor.k, bad_weights, list(descriptor.scale_b))
        bad_snapshot = (mutable_input[:], bad_weights[:], list(descriptor.scale_b))
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            with self.assertRaises(ValueError):
                entry(mutable_input, bad)
            self.assertEqual((mutable_input, bad_weights, list(descriptor.scale_b)), bad_snapshot)

    def test_computation_consumes_only_snapshots_after_quantization(self):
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

        base_input, base_matrix = fixture(32, 64)
        expected = expected_linear(base_input, base_matrix)[2]
        for entry in (impl.fp8_linear, impl.trace_fp8_linear):
            sequences = [CountingSequence(values) for values in (
                base_input, base_matrix.w_codes, base_matrix.scale_b,
            )]
            descriptor = impl.FP8Matrix(
                base_matrix.n, base_matrix.k, sequences[1], sequences[2]
            )
            real_quant = impl.act_quant

            def locking_quant(snapshot):
                for sequence in sequences:
                    sequence.locked = True
                return real_quant(snapshot)

            with patch.object(impl, "act_quant", side_effect=locking_quant):
                result = entry(sequences[0], descriptor)
            self.assertTrue(all(
                sequence.locked and sequence.reads for sequence in sequences
            ))
            output = result.output_bf16 if entry is impl.trace_fp8_linear else result
            check_sequence(self, output, expected, "snapshot-only")

    def test_composition_helpers_metadata_and_snapshot_contract(self):
        inputs, descriptor = fixture(32, 64)
        (n, k), sequences = impl._matrix_metadata(descriptor, "proj")
        self.assertEqual((n, k), (descriptor.n, descriptor.k))
        self.assertIs(sequences[0][0], descriptor.w_codes)
        self.assertEqual(sequences[0][1:], ("proj.w_codes", n * k))
        self.assertIs(sequences[1][0], descriptor.scale_b)
        self.assertEqual(sequences[1][1:], ("proj.scale_b", (n // 32) * (k // 32)))

        class Unreadable:
            def __len__(self):
                raise AssertionError("metadata helper read a payload length")

            def __getitem__(self, index):
                raise AssertionError("metadata helper read payload")

        unreadable = impl.FP8Matrix(32, 32, Unreadable(), Unreadable())
        self.assertEqual(impl._matrix_metadata(unreadable, "u")[0], (32, 32))
        for bad, error in ((object(), TypeError), (impl.FP8Matrix(True, 32, (), ()), TypeError),
                           (impl.FP8Matrix(32, 32.0, (), ()), TypeError),
                           (impl.FP8Matrix(0, 32, (), ()), ValueError),
                           (impl.FP8Matrix(32, 33, (), ()), ValueError)):
            with self.assertRaises(error):
                impl._matrix_metadata(bad, "bad")

        frozen = impl._matrix_snapshot(
            descriptor.n, descriptor.k, tuple(descriptor.w_codes), tuple(descriptor.scale_b)
        )
        self.assertIsInstance(frozen, impl.FP8Matrix)
        self.assertIs(type(frozen.w_codes), tuple)
        self.assertIs(type(frozen.scale_b), tuple)
        self.assertEqual(frozen, descriptor)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            frozen.k = 32
        for bad_codes, bad_scales, error in (
            (descriptor.w_codes[:-1], descriptor.scale_b, ValueError),
            (descriptor.w_codes + (0,), descriptor.scale_b, ValueError),
            (descriptor.w_codes, descriptor.scale_b[:-1], ValueError),
            (descriptor.w_codes[:-1] + (True,), descriptor.scale_b, TypeError),
            (descriptor.w_codes[:-1] + (-1,), descriptor.scale_b, ValueError),
            (descriptor.w_codes[:-1] + (0x7F,), descriptor.scale_b, ValueError),
            (descriptor.w_codes, descriptor.scale_b[:-1] + (0xFF,), ValueError),
        ):
            with self.assertRaises(error):
                impl._matrix_snapshot(
                    descriptor.n, descriptor.k, tuple(bad_codes), tuple(bad_scales)
                )


class EnvironmentTests(unittest.TestCase):
    def test_complete_mxcsr_unchanged_for_matrix_success_and_rejection(self):
        self.assertEqual((sys.platform, platform.machine(), platform.libc_ver()[0]),
                         ("linux", "x86_64", "glibc"))
        self.assertEqual((ctypes.sizeof(fp8_expected.Fenv),
                          fp8_expected.Fenv.mxcsr.offset), (32, 28))
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(fp8_expected.Fenv),)
            function.restype = ctypes.c_int
        saved = fp8_expected.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)

        success_args = fixture(32, 32)
        input_codes, input_scales, expected = expected_linear(*success_args)
        reject_args = (success_args[0][:-1] + (0x7F80,), success_args[1])
        roundings = (
            ("nearest", 0), ("upward", 0x4000),
            ("downward", 0x2000), ("toward-zero", 0x6000),
        )
        denormals = (
            ("none", 0), ("ftz", 0x8000), ("daz", 0x40), ("ftz-daz", 0x8040),
        )
        settings = tuple(
            (f"{rounding_name}-{denormal_name}-sticky-{sticky_name}",
             rounding | denormal, sticky, False)
            for rounding_name, rounding in roundings
            for denormal_name, denormal in denormals
            for sticky_name, sticky in (("clear", 0), ("set", 0x3F))
        ) + (
            ("unmasked-overflow-sticky-clear", 0, 0, True),
            ("unmasked-overflow-sticky-set", 0, 0x3F, True),
        )
        failures, records = [], []
        try:
            for setting_name, mode, status, unmask_overflow in settings:
                for entry in (impl.fp8_linear, impl.trace_fp8_linear):
                    for kind, args, expected_error in (
                        ("success", success_args, None),
                        ("reject", reject_args, ValueError),
                    ):
                        setting = fp8_expected.Fenv.from_buffer_copy(bytes(saved))
                        setting.mxcsr = 0x1F80 | mode | status
                        if unmask_overflow:
                            setting.mxcsr &= ~0x400
                        setting.control = ((setting.control & ~0xC3F) |
                                           ((mode >> 3) & 0xC00) | 0x3F)
                        setting.status = (setting.status & ~0x3F) | status
                        if library.fesetenv(ctypes.byref(setting)):
                            failures.append((setting_name, entry.__name__,
                                             kind, "set"))
                            continue
                        before = fp8_expected.Fenv()
                        library.fegetenv(ctypes.byref(before))
                        label = (setting_name, entry.__name__, kind)
                        if bytes(before) != bytes(setting):
                            failures.append(label + ("setting not installed",))
                        error, result = None, None
                        try:
                            result = entry(*args)
                        except Exception as caught:
                            error = caught
                        after = fp8_expected.Fenv()
                        library.fegetenv(ctypes.byref(after))
                        if ((expected_error is None and error is not None) or
                                (expected_error is not None and
                                 type(error) is not expected_error)):
                            failures.append(label + (
                                "wrong outcome",
                                type(error).__name__ if error else None,
                            ))
                        if after.mxcsr != before.mxcsr or after.control != before.control:
                            failures.append(label + (
                                "floating environment changed",
                                hex(before.mxcsr), hex(after.mxcsr),
                            ))
                        if (after.mxcsr & status) != status or (after.status & status) != status:
                            failures.append(label + ("sticky flags lost",))
                        if expected_error is None:
                            records.append((entry, result, label))
        finally:
            restore = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restore, 0)
        restored = fp8_expected.Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(restored)), 0)
        self.assertEqual(bytes(restored), bytes(saved))
        self.assertEqual(failures, [])
        for entry, result, label in records:
            if entry is impl.trace_fp8_linear:
                check_trace(self, result, {
                    "input_codes": input_codes,
                    "input_scales": input_scales,
                    "output_bf16": expected,
                }, ".".join(map(str, label)))
            else:
                check_sequence(self, result, expected, ".".join(map(str, label)))


LINEAR_EVALUATE = "    output = tuple(output)\n"
MUTATIONS = (
    ("wrong-weight-row", ((
        "weight_offset = row * matrix.k",
        "weight_offset = ((row + 1) % matrix.n) * matrix.k",
    ),)),
    ("wrong-scale-row", ((
        "scale_offset = (row // 32) * scale_stride",
        "scale_offset = 0",
    ),)),
    ("wrong-k-scale-column", ((
        "matrix.scale_b[scale_offset:scale_offset + scale_stride],",
        "matrix.scale_b[scale_offset:scale_offset + scale_stride][::-1],",
    ),)),
    ("missing-output-row", ((LINEAR_EVALUATE, "    output = tuple(output[:-1])\n"),)),
)


def load_mutant(path, source, slug):
    """Execute a temporary source module without retaining a sys.modules entry."""
    name = f"_p0038_fp8_linear_mutant_{slug.replace('-', '_')}"
    if name in sys.modules:
        raise RuntimeError(f"temporary module name already present: {name}")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    if name in sys.modules:
        raise RuntimeError(f"temporary module leaked into sys.modules: {name}")
    return module


def module_probe(module, input_bf16, descriptor):
    direct = module.fp8_linear(input_bf16, descriptor)
    traced = module.trace_fp8_linear(input_bf16, descriptor)
    if direct != traced.output_bf16:
        raise RuntimeError("ordinary and trace entries completed with different outputs")
    return {
        "direct": direct,
        "trace": traced.output_bf16,
        "input_codes": traced.input_codes,
        "input_scales": traced.input_scales,
    }


class SensitivityTests(unittest.TestCase):
    def test_wrong_row_scale_map_and_missing_output_are_detected(self):
        source_path = ROOT / "ref" / "fp8_linear.py"
        guarded = (source_path, Path(__file__).resolve())
        digests = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in guarded}
        pristine_source = source_path.read_text()
        inputs, descriptor = fixture(64, 96)
        input_codes, input_scales, expected = expected_linear(inputs, descriptor)
        baseline = module_probe(sys.modules[impl.__name__], inputs, descriptor)
        self.assertEqual(baseline, {
            "direct": expected,
            "trace": expected,
            "input_codes": input_codes,
            "input_scales": input_scales,
        })
        evidence = []
        with tempfile.TemporaryDirectory(prefix="p0038-sensitivity-") as directory:
            for slug, replacements in MUTATIONS:
                text = pristine_source
                for anchor, replacement in replacements:
                    self.assertEqual(text.count(anchor), 1, slug)
                    text = text.replace(anchor, replacement)
                mutant = load_mutant(Path(directory) / f"{slug}.py", text, slug)
                candidate = module_probe(mutant, inputs, descriptor)
                self.assertEqual(candidate["direct"], candidate["trace"], slug)
                self.assertNotEqual(candidate, baseline, slug)
                if slug == "missing-output-row":
                    self.assertEqual(len(candidate["direct"]), descriptor.n - 1)
                    self.assertEqual(candidate["direct"], expected[:-1])
                else:
                    self.assertEqual(len(candidate["direct"]), descriptor.n)
                    self.assertNotEqual(candidate["direct"], expected)
                changed = [index for index, pair in enumerate(
                    zip(baseline["direct"], candidate["direct"])
                ) if pair[0] != pair[1]]
                evidence.append({
                    "class": slug,
                    "baseline_length": len(baseline["direct"]),
                    "candidate_length": len(candidate["direct"]),
                    "first_changed": changed[0] if changed else None,
                    "changed_outputs": len(changed),
                })
        for path, digest in digests.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        print("P0038_SENSITIVITY " + json.dumps(evidence, separators=(",", ":"),
                                                 sort_keys=True), flush=True)


class HarnessTests(unittest.TestCase):
    def test_absolute_runner_outside_source_and_only_selected_new_case(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory(prefix="p0038-cwd-") as directory:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--suite", "numeric",
                 "--case", "test_rectangular"],
                cwd=directory, env=environment, capture_output=True, text=True, timeout=120,
            )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("P0038_MEASURABLE_CASES 1", process.stdout)
        self.assertNotIn("test_shared_expert.", process.stderr)
        self.assertNotIn("test_fp8_compute.", process.stderr)
        self.assertNotIn("test_act_quant.", process.stderr)

    def test_runner_error_and_skip_controls_exit_nonzero(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        for control in ("error", "skip"):
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--control", control],
                env=environment, capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(process.returncode, 0, control)


NUMERIC_CLASSES = (NumericTests, StructureTests)
SUITE_CLASSES = {
    "numeric": NUMERIC_CLASSES,
    "validation": (ValidationTests,),
    "environment": (EnvironmentTests,),
    "sensitivity": (SensitivityTests,),
    "harness": (HarnessTests,),
    "all": (*NUMERIC_CLASSES, ValidationTests, EnvironmentTests,
            SensitivityTests, HarnessTests),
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
    parser = argparse.ArgumentParser(description="P0038 FP8 matrix reference acceptance")
    parser.add_argument("--suite", choices=tuple(SUITE_CLASSES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0038 runner skip control")
                raise RuntimeError("P0038 runner error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        suite = gather_suite(arguments)
    count = suite.countTestCases()
    print(f"P0038_MEASURABLE_CASES {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    print("P0038 FP8 matrix reference acceptance; standard library only", flush=True)
    print(f"Python: {sys.version}; platform: {platform.platform()}; "
          f"machine: {platform.machine()}", flush=True)
    sys.exit(main())
