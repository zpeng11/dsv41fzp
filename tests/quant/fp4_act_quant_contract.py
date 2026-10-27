#!/usr/bin/env python3
"""P0048 interface and host-environment contract checks for ref.fp4_act_quant.

This module owns only the interface/state boundaries that are independent of
numeric expectations: metadata and content validation order, whole-row
snapshots, input immutability, trace immutability, and MXCSR preservation.
The plain and traced entry points are the only reference calls used here; no
dequantization composition or legacy oracle is involved.
"""

import collections.abc
import ctypes
import dataclasses
import platform
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ref.fp4_act_quant import (  # noqa: E402
    Fp4QuantTrace,
    fp4_act_quant,
    trace_fp4_act_quant,
)


ENTRY_POINTS = (fp4_act_quant, trace_fp4_act_quant)
GROUP = {"main_kv": 16, "index_qk": 32}
SIGN = 0x8000
MAX_MAIN = 0x4528


class ValidationOrderMismatch(AssertionError):
    """A computation helper ran before the whole-row content preflight."""


def valid_bits(profile, groups=1):
    """Legal finite row for a profile, with subnormals, zeros, and boundaries."""
    group_size = GROUP[profile]
    if profile == "main_kv":
        pattern = (
            0x3F80, 0x8000, 0x0001, 0x8001, 0x3880, 0x0000, 0x007F, 0x807F,
            0x4528, 0xC528, 0x4148, 0xC148, 0x43E0, 0xC3E0, 0x0000, 0x8000,
        )
    else:
        pattern = (
            0x3F80, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080, 0x007F, 0x807F,
            0x7F7F, 0xFF7F, 0x4528, 0xC528, 0x43E0, 0xC3E0, 0x0000, 0x8000,
        )
    return tuple(pattern[index % len(pattern)]
                 for index in range(group_size * groups))


def entries():
    return ENTRY_POINTS


class ChangingSequence(collections.abc.Sequence):
    """Returns legal values for exactly one snapshot pass, then nonfinite ones."""

    def __init__(self, values):
        self._values = tuple(values)
        self.reads = 0

    def __len__(self):
        return len(self._values)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self._values[index]
        value = self._values[index]
        self.reads += 1
        return value if self.reads <= len(self._values) else 0x7F80


class ContractTests(unittest.TestCase):
    """Metadata, content, memoryview, snapshot, immutability, and trace state."""

    def test_profile_types_and_values(self):
        bits = valid_bits("main_kv")
        for entry in entries():
            for profile in GROUP:
                with self.subTest(entry=entry.__name__, profile=profile):
                    entry(valid_bits(profile), profile)
            for bad in (True, False, 0, 1, None, [], {}, set(), b"main_kv", object()):
                with self.subTest(entry=entry.__name__, bad=type(bad).__name__):
                    with self.assertRaises(TypeError):
                        entry(bits, bad)
            for bad in ("", "MAIN_KV", "main", "index", "main_kv ", "index_qk\n"):
                with self.subTest(entry=entry.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        entry(bits, bad)

    def test_length_metadata(self):
        for profile, group_size in GROUP.items():
            for groups in (1, 2, 3):
                data = (0x3F80,) * (group_size * groups)
                for entry in entries():
                    with self.subTest(entry=entry.__name__, profile=profile, groups=groups):
                        entry(data, profile)
            bad_lengths = {0, 1, group_size - 1, group_size + 1,
                           2 * group_size - 1, 2 * group_size + 1,
                           3 * group_size + 2, 48}
            for length in sorted(bad_lengths):
                if length != 0 and length % group_size == 0:
                    continue
                for entry in entries():
                    with self.subTest(entry=entry.__name__, profile=profile, length=length):
                        with self.assertRaises(ValueError):
                            entry((0x3F80,) * length, profile)

    def test_metadata_precedes_content(self):
        for profile, group_size in GROUP.items():
            bad_content = (1.0,) * group_size
            for entry in entries():
                with self.subTest(entry=entry.__name__, profile=profile, kind="length"):
                    with self.assertRaises(ValueError):
                        entry((1.0,) * (group_size - 1), profile)
                with self.subTest(entry=entry.__name__, profile=profile, kind="profile-value"):
                    with self.assertRaises(ValueError):
                        entry(bad_content, "bogus")
                with self.subTest(entry=entry.__name__, profile=profile, kind="profile-type"):
                    with self.assertRaises(TypeError):
                        entry(bad_content, True)

    def test_content_types_and_domains(self):
        type_errors = (True, False, 1.0, None, "0x3F80", (0x3F80,), object())
        range_errors = (-1, 0x10000, -0x10000, 1 << 99)
        nonfinite = tuple(code | sign for sign in (0, 0x8000)
                          for code in range(0x7F80, 0x8000))
        for profile, group_size in GROUP.items():
            data = list(valid_bits(profile, 2))
            positions = (0, group_size - 1, group_size, len(data) - 1)
            for bad in type_errors:
                for position in positions:
                    probe = list(data)
                    probe[position] = bad
                    for entry in entries():
                        with self.subTest(entry=entry.__name__, profile=profile,
                                          bad=type(bad).__name__, position=position):
                            with self.assertRaises(TypeError):
                                entry(probe, profile)
            for bad in range_errors:
                for position in positions:
                    probe = list(data)
                    probe[position] = bad
                    for entry in entries():
                        with self.subTest(entry=entry.__name__, profile=profile,
                                          bad=bad, position=position):
                            with self.assertRaises(ValueError):
                                entry(probe, profile)
            for bad in nonfinite:
                for position in positions:
                    probe = list(data)
                    probe[position] = bad
                    for entry in entries():
                        with self.subTest(entry=entry.__name__, profile=profile,
                                          bad=hex(bad), position=position):
                            with self.assertRaises(ValueError):
                                entry(probe, profile)

    def test_main_domain_boundary(self):
        for entry in entries():
            with self.subTest(entry=entry.__name__, kind="accepted"):
                entry((MAX_MAIN,) * 16, "main_kv")
            for bad in (MAX_MAIN + 1, 0x7F7F, 0xFF7F, 0xC529):
                with self.subTest(entry=entry.__name__, bad=hex(bad)):
                    with self.assertRaises(ValueError):
                        entry((bad,) + (0x0000,) * 15, "main_kv")
        for entry in entries():
            with self.subTest(entry=entry.__name__, kind="index-max"):
                entry((0x7F7F,) * 32, "index_qk")

    def test_non_sequence_containers(self):
        bits = valid_bits("main_kv")
        generator = (code for code in bits)
        iterator = iter(bits)
        for entry in entries():
            for bad in (5, 1.5, None, True, object(), generator, iterator,
                        set(bits), dict.fromkeys(bits), "0" * len(bits),
                        [[0x3F80]] * len(bits)):
                with self.subTest(entry=entry.__name__, bad=type(bad).__name__):
                    with self.assertRaises(TypeError):
                        entry(bad, "main_kv")

    def test_memoryview_dimensions_and_values(self):
        for profile, group_size in GROUP.items():
            expected_data = valid_bits(profile, 2)
            contiguous = memoryview(bytearray(2 * len(expected_data))).cast("H")
            for index, code in enumerate(expected_data):
                contiguous[index] = code
            strided = memoryview(bytearray(4 * len(expected_data))).cast("H")[::2]
            for index, code in enumerate(expected_data):
                strided[index] = code
            for entry in entries():
                expected = entry(expected_data, profile)
                for view in (contiguous, strided):
                    snapshot = view.tobytes()
                    with self.subTest(entry=entry.__name__, profile=profile,
                                      view=view.shape):
                        self.assertEqual(entry(view, profile), expected)
                        self.assertEqual(view.tobytes(), snapshot)
            invalid = (
                memoryview(bytes(2)).cast("H", shape=()),
                memoryview(bytes(2 * group_size)).cast("H", shape=(group_size, 1)),
                memoryview(bytes(2 * group_size)).cast("H", shape=(group_size, 1, 1)),
            )
            with patch("ref.fp4_act_quant._group_scale",
                       side_effect=ValidationOrderMismatch(
                           "content computed before memoryview dimensions")) as checked:
                for entry in entries():
                    for view in invalid:
                        with self.subTest(entry=entry.__name__, profile=profile,
                                          shape=view.shape):
                            with self.assertRaises(TypeError):
                                entry(view, profile)
                self.assertEqual(checked.call_count, 0)

    def test_all_content_preflight_precedes_group_scale(self):
        for profile, group_size in GROUP.items():
            bad_rows = [
                (0x3F80,) * group_size + (1.0,) * (group_size - 1) + (0x0000,),
                (0x3F80,) * (2 * group_size - 1) + (True,),
                (0x3F80,) * (2 * group_size - 1) + (0x10000,),
                (0x3F80,) * (2 * group_size - 1) + (0x7F80,),
            ]
            if profile == "main_kv":
                bad_rows.append((0x3F80,) * (2 * group_size - 1) + (MAX_MAIN + 1,))
            with patch("ref.fp4_act_quant._group_scale",
                       side_effect=ValidationOrderMismatch(
                           "group scale computed before content preflight")) as scale, \
                    patch("ref.fp4_act_quant._encode_e4m3fn",
                          side_effect=ValidationOrderMismatch(
                              "E4M3FN encoding ran before content preflight")) as e4m3, \
                    patch("ref.fp4_act_quant._encode_e2m1",
                          side_effect=ValidationOrderMismatch(
                              "E2M1 encoding ran before content preflight")) as e2m1:
                for entry in entries():
                    for bad in bad_rows:
                        with self.subTest(entry=entry.__name__, profile=profile,
                                          bad=type(bad[-1]).__name__):
                            with self.assertRaises((TypeError, ValueError)):
                                entry(bad, profile)
                self.assertEqual(scale.call_count, 0)
                self.assertEqual(e4m3.call_count, 0)
                self.assertEqual(e2m1.call_count, 0)

    def test_snapshot_before_computation(self):
        for profile, group_size in GROUP.items():
            values = valid_bits(profile, 2)
            baseline = {entry.__name__: entry(values, profile) for entry in entries()}
            for entry in entries():
                source = ChangingSequence(values)
                with self.subTest(entry=entry.__name__, profile=profile):
                    self.assertEqual(entry(source, profile), baseline[entry.__name__])
                    self.assertEqual(source.reads, len(values))

    def test_input_not_rewritten(self):
        for profile, group_size in GROUP.items():
            data = list(valid_bits(profile, 2))
            snapshot = list(data)
            for entry in entries():
                with self.subTest(entry=entry.__name__, profile=profile, kind="list"):
                    entry(data, profile)
                    self.assertEqual(data, snapshot)
                    self.assertIs(type(data), list)
            view = memoryview(bytearray(2 * len(data))).cast("H")
            for index, code in enumerate(data):
                view[index] = code
            raw = view.tobytes()
            for entry in entries():
                with self.subTest(entry=entry.__name__, profile=profile, kind="memoryview"):
                    entry(view, profile)
                    self.assertEqual(view.tobytes(), raw)

    def test_trace_is_frozen_and_flat(self):
        for profile, groups in (("main_kv", 3), ("index_qk", 2)):
            bits = valid_bits(profile, groups)
            trace = trace_fp4_act_quant(bits, profile)
            plain = fp4_act_quant(bits, profile)
            self.assertIsInstance(trace, Fp4QuantTrace)
            self.assertTrue(dataclasses.is_dataclass(trace))
            self.assertEqual((trace.packed, trace.scales), plain)
            lengths = {
                "packed": len(bits) // 2,
                "scales": len(bits) // GROUP[profile],
                "amax_bits": len(bits) // GROUP[profile],
                "bounded_amax_bits": len(bits) // GROUP[profile],
                "scale_input_bits": len(bits) // GROUP[profile],
                "quotient_bits": len(bits),
                "clamped_bits": len(bits),
            }
            self.assertEqual(set(lengths), {field.name for field in dataclasses.fields(trace)})
            for name, length in lengths.items():
                with self.subTest(profile=profile, field=name):
                    value = getattr(trace, name)
                    self.assertIs(type(value), tuple)
                    self.assertEqual(len(value), length)
                    self.assertTrue(all(type(item) is int for item in value))
            self.assertTrue(all(0 <= code <= 0xFF for code in trace.packed))
            self.assertTrue(all(type(code) is int for code in trace.packed))
            if profile == "main_kv":
                self.assertTrue(all(1 <= code <= 0x7E for code in trace.scales))
            else:
                self.assertTrue(all(1 <= code <= 0xFD for code in trace.scales))
            for name in ("amax_bits", "bounded_amax_bits", "scale_input_bits",
                         "quotient_bits", "clamped_bits"):
                self.assertTrue(all(0 <= value <= 0xFFFFFFFF for value in getattr(trace, name)))
            for name in lengths:
                with self.subTest(profile=profile, frozen=name):
                    with self.assertRaises(dataclasses.FrozenInstanceError):
                        setattr(trace, name, ())
            with self.assertRaises(TypeError):
                trace.packed[0] = 0


class EnvironmentTests(unittest.TestCase):
    """The reference must not depend on host rounding, FTZ, DAZ, or status flags."""

    def _fenv(self):
        class Fenv(ctypes.Structure):
            """glibc x86_64 fenv_t from the supported host's bits/fenv.h."""

            _fields_ = [
                ("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
                ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
                ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
                ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
                ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
                ("selector", ctypes.c_ushort), ("reserved5", ctypes.c_ushort),
                ("mxcsr", ctypes.c_uint),
            ]

        self.assertEqual(sys.platform, "linux",
                         "floating-environment probe needs the supported Linux host")
        self.assertEqual(platform.machine(), "x86_64")
        self.assertEqual(platform.libc_ver()[0], "glibc")
        self.assertEqual(ctypes.sizeof(Fenv), 32)
        self.assertEqual(Fenv.mxcsr.offset, 28)
        library = ctypes.CDLL("libm.so.6")
        for name in ("fegetenv", "fesetenv"):
            function = getattr(library, name)
            function.argtypes = (ctypes.POINTER(Fenv),)
            function.restype = ctypes.c_int
        return library, Fenv

    def test_mxcsr_preserved_across_rounding_ftz_daz_and_status(self):
        library, Fenv = self._fenv()
        saved = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(saved)), 0)
        inputs = {
            "main_kv": valid_bits("main_kv", 2),
            "index_qk": valid_bits("index_qk", 1),
        }
        baseline = {
            (profile, entry.__name__): entry(bits, profile)
            for profile, bits in inputs.items()
            for entry in entries()
        }
        rejections = (
            ((0x3F80,) * 15 + (MAX_MAIN + 1,), "main_kv", ValueError),
            ((0x3F80,) * 31 + (0x7F80,), "index_qk", ValueError),
            ((0x3F80,) * 16, "bogus", ValueError),
            ((0x3F80,) * 16, True, TypeError),
        )
        environments = (
            ("nearest", 0), ("upward", 0x4000), ("downward", 0x2000),
            ("toward-zero", 0x6000), ("ftz", 0x8000), ("daz", 0x40),
            ("ftz-daz", 0x8040), ("unmasked-overflow", 0),
        )
        failures = []
        try:
            for name, mode in environments:
                for status in (0, 0x3F):
                    setting = Fenv.from_buffer_copy(bytes(saved))
                    setting.mxcsr = 0x1F80 | mode | status
                    if name == "unmasked-overflow":
                        setting.mxcsr &= ~0x400
                    if library.fesetenv(ctypes.byref(setting)):
                        failures.append((name, status, "set failed"))
                        continue
                    for profile, bits in inputs.items():
                        for entry in entries():
                            before = Fenv()
                            library.fegetenv(ctypes.byref(before))
                            if before.mxcsr != setting.mxcsr:
                                failures.append((name, status, "environment not installed"))
                            try:
                                result = entry(bits, profile)
                            except Exception as error:
                                failures.append((name, status, profile, entry.__name__,
                                                 "exception", type(error).__name__))
                                continue
                            after = Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if after.mxcsr != before.mxcsr:
                                failures.append((name, status, profile, entry.__name__,
                                                 "MXCSR changed"))
                            if result != baseline[(profile, entry.__name__)]:
                                failures.append((name, status, profile, entry.__name__,
                                                 "output changed"))
                    for bad, profile, error_type in rejections:
                        for entry in entries():
                            before = Fenv()
                            library.fegetenv(ctypes.byref(before))
                            try:
                                entry(bad, profile)
                            except error_type:
                                pass
                            except Exception as error:
                                failures.append((name, status, entry.__name__,
                                                 "wrong rejection", type(error).__name__))
                            else:
                                failures.append((name, status, entry.__name__,
                                                 "rejection accepted"))
                            after = Fenv()
                            library.fegetenv(ctypes.byref(after))
                            if after.mxcsr != before.mxcsr:
                                failures.append((name, status, entry.__name__,
                                                 "rejection changed MXCSR"))
        finally:
            restore_result = library.fesetenv(ctypes.byref(saved))
        self.assertEqual(restore_result, 0)
        restored = Fenv()
        self.assertEqual(library.fegetenv(ctypes.byref(restored)), 0)
        self.assertEqual(bytes(restored), bytes(saved))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    print("P0048 FP4 activation-quant interface/environment contract; standard library only",
          flush=True)
    print(f"Python: {sys.version}; platform: {platform.platform()}; machine: {platform.machine()}",
          flush=True)
    unittest.main(verbosity=2)
