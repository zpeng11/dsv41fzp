#!/usr/bin/env python3
"""P0055 shared fixtures and CLI for ratio-1 row and candidate indexer tests.

Fixtures only build encoded material from the accepted upstream shapes; they do
not score or select.  The CLI keeps the repository's ``--suite``/``--case``
convention and adds an optional per-method JSON summary so one run can be
archived without any extra numerical work.
"""

import argparse
import dataclasses
import json
import sys
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import full_indexer_numeric as fin  # noqa: E402
from ref import ratio1_index_k as ratio1_impl  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

DIM, HEAD_DIM, INDEX_HEAD_DIM = 32, 64, 64
Q_RANK, HEADS, INDEX_DIM = 32, 2, 64

_ROW_ANCHORS = (
    0x3F80, 0xBF00, 0x3F40, 0xBB00, 0x4040, 0xC020, 0x3B00, 0x8000,
    0x0000, 0x3E80, 0xBE80, 0x4120, 0xC120, 0x3D80, 0xBD80, 0x4000,
)
_QR_ANCHORS = (
    0x3F00, 0xBF80, 0x3E00, 0xBE00, 0x4020, 0xC040, 0x3C80, 0xBC80,
    0x0000, 0x8000, 0x3F20, 0xBF20, 0x3D00, 0xBD00, 0x3FC0, 0xBFC0,
)
_POSITIVE = (0x3F80, 0x3F00, 0x3E80, 0x4000)
_MATRIX_POSITIVE = (0x3F80, 0x3F00, 0x4000, 0x3E80)
_MATRIX_NEGATIVE = (0xBF80, 0xBF00, 0xC000, 0xBE80)


def _vector(length, offset=0, anchors=_ROW_ANCHORS):
    return tuple(
        anchors[(index * 5 + (index // 16) * 3 + offset) % len(anchors)]
        for index in range(length)
    )


def _positive(length, offset=0):
    return tuple(_POSITIVE[(index + offset + index // 4) % len(_POSITIVE)]
                 for index in range(length))


def _matrix(rows, columns, offset=0):
    """Row- and channel-aware finite BF16 material for non-degenerate weights."""
    values = []
    for row in range(rows):
        for column in range(columns):
            index = (row * 7 + column * 3 + (row // 16) * 5 + offset) % \
                len(_ROW_ANCHORS)
            value = _ROW_ANCHORS[index]
            if column == (row * 5 + offset) % columns:
                value = _MATRIX_POSITIVE[(row + offset) % len(_MATRIX_POSITIVE)]
            elif column == (row * 11 + offset + 1) % columns:
                value = _MATRIX_NEGATIVE[(row + offset) % len(_MATRIX_NEGATIVE)]
            values.append(value)
    return tuple(values)


def ratio1_fixture(dim=DIM, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
                   position=7, offset=0):
    """Return ``(x, position, params)`` with row-aware, non-constant weights."""
    x = _vector(dim, offset)
    params = ratio1_impl.Ratio1IndexKParams(
        _matrix(head_dim, dim, offset + 1),
        _positive(head_dim, offset + 2),
        _matrix(index_head_dim, head_dim, offset + 3),
        _positive(index_head_dim, offset + 4),
    )
    return x, position, params


def ratio1_zero_fixture(dim=DIM, head_dim=HEAD_DIM,
                        index_head_dim=INDEX_HEAD_DIM, position=7):
    """Return a zero-projection fixture with unit norm gains and non-zero x."""
    params = ratio1_impl.Ratio1IndexKParams(
        (0,) * (head_dim * dim),
        (0x3F80,) * head_dim,
        (0,) * (index_head_dim * head_dim),
        (0x3F80,) * index_head_dim,
    )
    return _vector(dim, 0), position, params


def history_fixture(rows, index_head_dim, offset=0, *, zero=False):
    if rows < 0:
        raise ValueError("row count must be nonnegative")
    if zero:
        return FullIndexerHistory(
            (0,) * (rows * index_head_dim // 2),
            (127,) * (rows * (index_head_dim // 32)),
        )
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
    return FullIndexerHistory(packed, scales)


def candidate_fixture(dim=DIM, q_rank=Q_RANK, heads=HEADS,
                      index_head_dim=INDEX_DIM, position=7, offset=0,
                      *, zero_history=False):
    """Return ``(x, qr, position, history, params)`` with ``N=position+1`` rows.

    ``x`` and ``qr`` use different anchor tables so the two upstream wiring
    faults are observable; weights are row-aware.
    """
    x = _vector(dim, offset)
    qr = _vector(q_rank, offset + 7, _QR_ANCHORS)
    if x == qr:
        raise AssertionError("candidate fixture x and qr must differ")
    weights = _matrix(heads, dim, offset + 3)
    params = FullIndexerParams(
        fin._fp8_matrix(heads * index_head_dim, q_rank, offset), weights)
    history = history_fixture(position + 1, index_head_dim, offset + 5,
                              zero=zero_history)
    return x, qr, position, history, params


def candidate_zero_fixture(dim=DIM, q_rank=Q_RANK, heads=HEADS,
                           index_head_dim=INDEX_DIM, position=7):
    """Return an all-zero-score fixture: zero Q strength and zero mixing weights."""
    params = FullIndexerParams(
        FP8Matrix(heads * index_head_dim, q_rank,
                  (0,) * (heads * index_head_dim * q_rank),
                  (127,) * ((heads * index_head_dim // 32) * (q_rank // 32))),
        (0,) * (heads * dim),
    )
    history = history_fixture(position + 1, index_head_dim, zero=True)
    return ((0x3F80,) * dim, (0x3F80,) * q_rank, position, history, params)


def candidate_distinguished_fixture(dim=DIM, q_rank=Q_RANK, heads=HEADS,
                                    index_head_dim=INDEX_DIM, position=7):
    """Positive, head-distinguishing materials for completed wiring faults.

    ``x`` and ``qr`` are different encoded vectors and the two heads see
    different mixing weights; history rows use distinct encodings, though some
    rows may still tie numerically.  No all-non-tied claim is made.
    """
    x = _vector(dim, offset=1)
    qr = _vector(q_rank, offset=2, anchors=_QR_ANCHORS)
    if x == qr:
        raise AssertionError("distinguished fixture x and qr must differ")
    weights = tuple(
        _MATRIX_POSITIVE[(head + channel) % len(_MATRIX_POSITIVE)]
        for head in range(heads) for channel in range(dim)
    )
    w_codes = [0] * (heads * index_head_dim * q_rank)
    for row in range(heads * index_head_dim):
        base = row * q_rank
        block = row // 32
        for step in range(4):
            w_codes[base + (row * 37 + step * 101 + block * 7) % q_rank] = \
                fin._FP8_POSITIVE[(step + block) % len(fin._FP8_POSITIVE)]
    scales = tuple(
        118 + ((index * 2 + 1) % 5)
        for index in range((heads * index_head_dim // 32) * (q_rank // 32))
    )
    params = FullIndexerParams(
        FP8Matrix(heads * index_head_dim, q_rank, tuple(w_codes), scales),
        weights,
    )
    rows = position + 1
    packed = tuple(
        0x11 + ((row * 5 + byte * 3) % 7) * 0x10 + (row + byte) % 3
        for row in range(rows)
        for byte in range(index_head_dim // 2)
    )
    history = FullIndexerHistory(
        packed,
        tuple(125 + ((row * 3 + byte) % 5)
              for row in range(rows) for byte in range(index_head_dim // 32)),
    )
    return x, qr, position, history, params


def frozen_fields(value):
    return tuple(field.name for field in dataclasses.fields(value))


class RecordingResult(unittest.TextTestResult):
    """Text result that also records each test's wall-clock duration."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self._started = {}
        self.subtest_status = {}

    def addSubTest(self, test, subtest, err):
        if err is not None:
            status = ("fail" if isinstance(err[1], test.failureException)
                      else "error")
            if self.subtest_status.get(test.id()) != "error":
                self.subtest_status[test.id()] = status
        super().addSubTest(test, subtest, err)

    def startTest(self, test):
        self._started[test.id()] = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        self.records.append(
            (test.id(), time.perf_counter() - self._started.pop(test.id())))
        super().stopTest(test)


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def summarize(marker, result, duration):
    failed = {test.id() for test, _ in result.failures}
    errored = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errored or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failed or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    counts = {status: sum(1 for item in tests if item["status"] == status)
              for status in ("pass", "fail", "error", "skip")}
    summary = {
        "marker": marker,
        "cases": len(tests),
        "passed": counts["pass"],
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "method_failures": counts["fail"],
        "method_errors": counts["error"],
        "method_skipped": counts["skip"],
        "success": bool(result.wasSuccessful() and not result.skipped),
        "duration": round(duration, 6),
        "tests": tests,
    }
    return summary


def make_main(marker, suites, description):
    """Build one argparse entry sharing suite/case/json behaviour."""

    def main(argv=None):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("--suite", choices=tuple(suites), default="all")
        parser.add_argument("--case", action="append", default=[])
        parser.add_argument("--json", action="store_true")
        args = parser.parse_args(argv)
        loaded = unittest.TestSuite(
            unittest.TestLoader().loadTestsFromTestCase(test_case)
            for test_case in suites[args.suite])
        tests = list(iter_tests(loaded))
        if args.case:
            missing = [text for text in args.case
                       if not any(text in test.id() for test in tests)]
            if missing:
                print(f"{marker} 0", flush=True)
                if args.json:
                    empty = {"marker": marker, "cases": 0, "passed": 0,
                             "failures": 0, "errors": 0, "skipped": 0,
                             "method_failures": 0, "method_errors": 0,
                             "method_skipped": 0, "success": False,
                             "duration": 0.0, "tests": [],
                             "unmatched": missing}
                    print(f"{marker}_SUMMARY " + json.dumps(empty, sort_keys=True),
                          flush=True)
                print("unmatched case filters: " + repr(missing),
                      file=sys.stderr)
                return 2
            tests = [test for test in tests
                     if any(text in test.id() for text in args.case)]
        print(f"{marker} {len(tests)}", flush=True)
        if not tests:
            if args.json:
                empty = {"marker": marker, "cases": 0, "passed": 0,
                         "failures": 0, "errors": 0, "skipped": 0,
                         "method_failures": 0, "method_errors": 0,
                         "method_skipped": 0, "success": False,
                         "duration": 0.0, "tests": []}
                print(f"{marker}_SUMMARY " + json.dumps(empty, sort_keys=True),
                      flush=True)
            return 2
        suite = unittest.TestSuite(tests)
        started = time.perf_counter()
        runner = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult)
        result = runner.run(suite)
        duration = time.perf_counter() - started
        summary = summarize(marker, result, duration)
        if args.json:
            print(f"{marker}_SUMMARY " + json.dumps(summary, sort_keys=True),
                  flush=True)
        return 0 if summary["success"] else 1

    return main


__all__ = (
    "DIM", "HEAD_DIM", "INDEX_HEAD_DIM", "Q_RANK", "HEADS", "INDEX_DIM",
    "RecordingResult", "candidate_distinguished_fixture", "candidate_fixture",
    "candidate_zero_fixture", "frozen_fields", "history_fixture",
    "iter_tests", "make_main", "ratio1_fixture", "ratio1_zero_fixture",
    "summarize",
)
