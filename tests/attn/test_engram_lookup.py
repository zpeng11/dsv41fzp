#!/usr/bin/env python3
"""P0079 caller-side Engram lookup acceptance.

Row ids come only from ``ref/engram_lookup.py``.  Expected code/scale bytes are
read back from the fixture with ``os.pread`` and BF16 comes from
``ref/dequant.dequantize_engram``, so the executor never supplies its own truth.
The three tables are produced by the accepted offline generator; the two source
files stay sparse and are ftruncated to the real table extents, with only the
selected rows written.

Entry points:
    python3 tests/attn/test_engram_lookup.py --exe <path> --suite parity
    python3 tests/attn/test_engram_lookup.py --boundary <path> --suite consumer
    python3 tests/attn/test_engram_lookup.py --boundary <path> --suite contract

``--exe`` is repeatable so Debug/Release/ASan executables share one expected
set.  ``--boundary`` is repeatable and covers the public caller boundary only.
"""

import argparse
import dataclasses
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from ref import dequant as ref_dequant  # noqa: E402
from ref import engram as ref_engram  # noqa: E402
from ref import engram_lookup as ref_lookup  # noqa: E402
from tools import ckpt_lib as lib  # noqa: E402
from tools import gen_engram_tables as gen  # noqa: E402

MARKER = "P0079_ENGRAM_LOOKUP_CASES"
VOCABULARY = 129280
COMPRESSED = 99092
COLUMNS = 24
ROW_BYTES = 256
SCALE_BYTES = 8
TABLE_ROWS = (384_006_168, 384_016_682)
PAD_TOKEN_ID = 2
VERSION = "engram-lookup-v1"

# Start, same compressed id (5 and 99097), pad token and its alias, one DEAD
# token, the last vocabulary id, and a four-gram-deep history.
PARITY_SEQUENCE = ((0, True), (5, True), (99097, True), (2, True),
                   (7, False), (129279, True), (99094, True), (3, True))
# The public boundary executor runs step(3) then step(9) from an empty history.
BOUNDARY_SEQUENCE = ((3, True), (9, True))

SUITE = "parity"
EXES = []
BOUNDARIES = []
_FIXTURE = None
_DIRECTORY = None
_CONSUME = None


def _tables():
    token_map = tuple(token if token < COMPRESSED else token % COMPRESSED
                      for token in range(VOCABULARY))
    multipliers = tuple(
        tuple(1_000_000_000_001 + 2_000_006 * layer + 2 * shift
              for shift in range(4))
        for layer in range(2))
    primes = gen.select_primes()
    tables = ref_lookup.Tables(token_map=token_map, multipliers=multipliers,
                               primes=primes, pad_token_id=PAD_TOKEN_ID)
    if tuple(sum(layer) for layer in primes) != TABLE_ROWS:
        raise AssertionError("generator primes do not fill the model tables")
    return tables


TABLES = _tables()


@dataclasses.dataclass(frozen=True)
class Fixture:
    root: Path
    tables: Path
    paths: tuple
    scales: tuple


@dataclasses.dataclass(frozen=True)
class LayerRows:
    ids: tuple
    codes: bytes
    scales: bytes
    bf16: tuple


def _material(layer, row):
    codes = bytes((row * 13 + column * 5 + layer * 7) & 0x3F
                  for column in range(ROW_BYTES))
    scales = bytes(0x7E + ((row // 32 + column + layer) & 1)
                   for column in range(SCALE_BYTES))
    return codes, scales


def _selected_rows(sequence):
    state = ref_lookup.LookupState(TABLES)
    rows = (set(), set())
    for token, active in sequence:
        selected = state.step(token, active)
        for layer in range(2):
            rows[layer].update(selected[layer])
    return rows


def _build_fixture():
    global _DIRECTORY
    _DIRECTORY = tempfile.TemporaryDirectory(prefix="engram-lookup-")
    root = Path(_DIRECTORY.name)
    tables_path = root / "engram_tables.bin"
    gen.write_tables(tables_path, TABLES)
    rows = (set(), set())
    for sequence in (PARITY_SEQUENCE, BOUNDARY_SEQUENCE):
        selected = _selected_rows(sequence)
        for layer in range(2):
            rows[layer].update(selected[layer])
    paths, scales = [], []
    for layer in range(2):
        handle, name = tempfile.mkstemp(prefix=f"table{layer + 1}-", dir=root)
        scales_offset = TABLE_ROWS[layer] * ROW_BYTES
        os.ftruncate(handle, scales_offset + TABLE_ROWS[layer] * SCALE_BYTES)
        for row in sorted(rows[layer]):
            codes, values = _material(layer, row)
            if os.pwrite(handle, codes, row * ROW_BYTES) != ROW_BYTES:
                raise AssertionError("short fixture code write")
            if os.pwrite(handle, values, scales_offset + row * SCALE_BYTES) != SCALE_BYTES:
                raise AssertionError("short fixture scale write")
        os.close(handle)
        paths.append(Path(name))
        scales.append(scales_offset)
    return Fixture(root, tables_path, tuple(paths), tuple(scales))


def fixture():
    global _FIXTURE
    if _FIXTURE is None:
        _FIXTURE = _build_fixture()
    return _FIXTURE


def _read_rows(fx, layer, ids):
    codes, scales = bytearray(), bytearray()
    handle = os.open(fx.paths[layer], os.O_RDONLY)
    try:
        for row in ids:
            codes += os.pread(handle, ROW_BYTES, row * ROW_BYTES)
            scales += os.pread(handle, SCALE_BYTES,
                               fx.scales[layer] + row * SCALE_BYTES)
    finally:
        os.close(handle)
    if len(codes) != len(ids) * ROW_BYTES or len(scales) != len(ids) * SCALE_BYTES:
        raise AssertionError("fixture row extent is short")
    return bytes(codes), bytes(scales)


def expected_steps(fx, sequence):
    state = ref_lookup.LookupState(TABLES)
    steps = []
    for token, active in sequence:
        selected = state.step(token, active)
        layers = []
        for layer in range(2):
            ids = tuple(selected[layer])
            codes, scales = _read_rows(fx, layer, ids)
            bf16 = ref_dequant.dequantize_engram(
                ref_dequant.Tensor(codes, (COLUMNS, ROW_BYTES)),
                ref_dequant.Tensor(scales, (COLUMNS, SCALE_BYTES)),
                output="bf16").data
            layers.append(LayerRows(ids, codes, scales, bf16))
        steps.append(tuple(layers))
    return tuple(steps)


def _execute(exe, fx, sequence, consume_last=False):
    lines = []
    for index, (token, active) in enumerate(sequence):
        line = f"{token} {int(active)}"
        if consume_last:
            line += f" {int(index == len(sequence) - 1)}"
        lines.append(line)
    args = [str(exe), str(fx.tables)]
    for layer in range(2):
        args += [str(fx.paths[layer]), "0", str(fx.scales[layer])]
    try:
        process = subprocess.run(args, input="\n".join(lines) + "\n", text=True,
                                 capture_output=True, timeout=1800)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {exe}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(f"executor failed {process.returncode}: "
                             f"{process.stderr[-2000:]}")
    return process.stdout.splitlines()


def _parse(line, index):
    if line.startswith(f"{VERSION} err "):
        return None
    prefix, fields = lib.parse_fields(line)
    if prefix != f"{VERSION} step={index}":
        raise AssertionError(f"step {index}: framing {prefix!r}")
    return fields


def _payload(fields, name, width, count):
    values = lib.parse_hex(fields[name], width, name)
    if len(values) != count:
        raise AssertionError(f"{name}: {len(values)} tokens, expected {count}")
    return values


def _first_difference(actual, expected):
    for index, (left, right) in enumerate(zip(actual, expected)):
        if left != right:
            return index
    return min(len(actual), len(expected))


def _assert_payload(test, label, actual, expected):
    if list(actual) == list(expected):
        return
    index = _first_difference(actual, expected)
    test.fail(f"{label}[{index}]: {actual[index]:#x} != {expected[index]:#x}")


# One small consume case only: the same formulas live in engram_lookup_exec.cpp.
_WKV_CODES = bytes((97 * row + 31 * column + 11) & 0x3F
                   for row in range(160) for column in range(6144))
_WKV_SCALES = bytes(0x7E + (((row // 32) + (column // 32)) & 1)
                    for row in range(0, 160, 32) for column in range(0, 6144, 32))
_RESIDUAL = tuple(0xBF00 if index % 3 == 0 else 0x3F00 for index in range(128))
_Q = tuple(0x3F80 if index % 2 == 0 else 0xBF80 for index in range(128))
_K = tuple(0xBF00 if index % 5 == 0 else 0x3F00 for index in range(128))


def _consume_expected(rows, layer):
    params = ref_engram.EngramParams(
        ref_engram.EngramRows(rows.ids, rows.codes, rows.scales),
        ref_engram.FP8Matrix(160, 6144, _WKV_CODES, _WKV_SCALES), _Q, _K)
    shape = ref_engram._Shape(4, 32, COLUMNS, ROW_BYTES, TABLE_ROWS[layer])
    return tuple(ref_engram._evaluate(_RESIDUAL, params, shape=shape, observe=False))


def consume_expected():
    global _CONSUME
    if _CONSUME is None:
        last = expected_steps(fixture(), PARITY_SEQUENCE)[-1]
        _CONSUME = tuple(_consume_expected(last[layer], layer) for layer in range(2))
    return _CONSUME


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EXES:
            raise unittest.SkipTest("no --exe was given")
        cls.fixture = fixture()
        cls.expected = expected_steps(cls.fixture, PARITY_SEQUENCE)

    def test_rows_match_reference_and_sparse_fixture(self):
        for exe in EXES:
            lines = _execute(exe, self.fixture, PARITY_SEQUENCE)
            self.assertEqual(len(lines), len(PARITY_SEQUENCE))
            for index, (line, wanted) in enumerate(zip(lines, self.expected)):
                fields = _parse(line, index)
                self.assertIsNotNone(fields, f"{exe}: step {index} rejected")
                self.assertEqual(fields["position"], str(index + 1))
                self.assertEqual(fields["token"], str(PARITY_SEQUENCE[index][0]))
                self.assertEqual(fields["active"], str(int(PARITY_SEQUENCE[index][1])))
                for layer, suffix in enumerate(("1", "14")):
                    want = wanted[layer]
                    _assert_payload(self, f"{exe.name}.{index}.ids{suffix}",
                                    _payload(fields, f"ids{suffix}", 8, COLUMNS),
                                    want.ids)
                    _assert_payload(self, f"{exe.name}.{index}.codes{suffix}",
                                    _payload(fields, f"codes{suffix}", 1,
                                             COLUMNS * ROW_BYTES),
                                    want.codes)
                    _assert_payload(self, f"{exe.name}.{index}.scales{suffix}",
                                    _payload(fields, f"scales{suffix}", 1,
                                             COLUMNS * SCALE_BYTES),
                                    want.scales)
                    _assert_payload(self, f"{exe.name}.{index}.bf16_{suffix}",
                                    _payload(fields, f"bf16_{suffix}", 2,
                                             COLUMNS * ROW_BYTES),
                                    want.bf16)

    def test_one_small_consume_uses_the_selected_rows(self):
        expected = consume_expected()
        for exe in EXES:
            lines = _execute(exe, self.fixture, PARITY_SEQUENCE, consume_last=True)
            fields = _parse(lines[-1], len(PARITY_SEQUENCE) - 1)
            self.assertIsNotNone(fields, f"{exe}: final step rejected")
            for layer, suffix in enumerate(("1", "14")):
                _assert_payload(self, f"{exe.name}.consume{suffix}",
                                _payload(fields, f"consume{suffix}", 2, 128),
                                expected[layer])


class BoundaryTests(unittest.TestCase):
    def test_public_boundary_suite(self):
        # The contract suite truncates and rewrites its own layer-14 source, so
        # each executor gets a fresh sparse fixture rather than a shared one.
        for exe in BOUNDARIES:
            fx = _build_fixture()
            args = [str(SUITE), str(fx.tables)]
            for layer in range(2):
                args += [str(fx.paths[layer]), "0", str(fx.scales[layer])]
            try:
                process = subprocess.run([str(exe), "--suite", *args],
                                         capture_output=True, text=True,
                                         timeout=1800)
            except (OSError, subprocess.TimeoutExpired) as error:
                self.fail(f"cannot run boundary {exe}: {error}")
            self.assertEqual(process.returncode, 0, process.stderr[-2000:])
            self.assertEqual(process.stderr, "")
            self.assertEqual(process.stdout.strip(), f"PASS {SUITE}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("parity", "consumer", "contract"),
                        default="parity")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--boundary", action="append", default=[], type=Path)
    parser.add_argument("--case", default=None)
    arguments = parser.parse_args(argv)
    global SUITE, EXES, BOUNDARIES
    SUITE = arguments.suite
    EXES = [Path(exe) for exe in arguments.exe]
    BOUNDARIES = [Path(exe) for exe in arguments.boundary]
    if SUITE == "parity" and not EXES:
        parser.error("--exe is required for the parity suite")
    if SUITE != "parity" and not BOUNDARIES:
        parser.error("--boundary is required for consumer/contract")
    tests = unittest.TestLoader().loadTestsFromTestCase(
        ParityTests if SUITE == "parity" else BoundaryTests)
    if arguments.case:
        tests = unittest.TestSuite(
            test for test in tests if arguments.case in test.id())
    if tests.countTestCases() == 0:
        parser.error(f"no test matches --case {arguments.case!r}")
    return 0 if unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
