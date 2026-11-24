#!/usr/bin/env python3
"""P0045 production Engram-consumption parity through the versioned executor.

Correct expectations come only from the reviewed ``ref/engram.py``
``_evaluate(..., observe=True)`` at the fixed private SAME-core shape
H=4, D=32, C=3, J=32, T=384006168.  The fixture generator is reused from the
accepted ``tests/attn/test_engram.py``; that suite is not collected here.  One
cached oracle run per profile feeds ordinary and trace cases.

Entry points:
    python3 tests/attn/test_engram_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_engram_scalar.py --exe <path> --suite environment
"""

import argparse
import dataclasses
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import test_engram as accepted  # noqa: E402
from ref import engram as impl  # noqa: E402

EXE = None
VERSION = "engram-v1"
MODEL_T = impl._MODEL.t
LAYER14_T = 384_016_682
SHAPE = impl._Shape(4, 32, 3, 32, MODEL_T)
H, D, C, J = SHAPE.h, SHAPE.d, SHAPE.c, SHAPE.j
K = C * J
N = (H + 1) * D
WKV_SCALES = (N // 32) * (K // 32)
HALF = 0x3F000000
SIGN = 0x80000000
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")

TRACE_FIELDS = (
    "rows_bf16", "kv_bf16", "h_mean_bits", "h_denominator_bits",
    "h_inverse_bits", "key_mean_bits", "key_denominator_bits",
    "key_inverse_bits", "rstd_bits", "dot_accumulator_bits",
    "dot_rstd_bits", "dot_bits", "sqrt_bits", "gate_bits", "merged_bits",
)
PARITY_FIELDS = ("out",) + TRACE_FIELDS
BF16_FIELDS = ("out", "rows_bf16", "kv_bf16")


@dataclasses.dataclass(frozen=True)
class Material:
    residual: tuple
    hash_ids: tuple
    row_codes: tuple
    row_scales: tuple
    wkv_codes: tuple
    wkv_scales: tuple
    q: tuple
    k: tuple


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = True
    budget: int = 12288
    profile: str = ""
    op: str = "evaluate"
    table: str = "layer1"

    def line(self):
        head = (f"{VERSION} op={self.op} shape=h{H}d{D}c{C}j{J} "
                f"table={self.table} trace={int(self.trace)} "
                f"budget={self.budget}")
        sections = (
            ("residual", self.material.residual, 4),
            ("hash", self.material.hash_ids, 16),
            ("rowcodes", self.material.row_codes, 2),
            ("rowscale", self.material.row_scales, 2),
            ("wkvcode", self.material.wkv_codes, 2),
            ("wkvscale", self.material.wkv_scales, 2),
            ("q", self.material.q, 4),
            ("k", self.material.k, 4),
        )
        return head + " : " + " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in sections)


def hexline(values, width):
    return "".join(f"{value:0{width}x}" for value in values)


def material_from(values):
    residual, hash_ids, w_codes, scales, wkv, q_weight, k_weight = values
    return Material(tuple(residual), tuple(hash_ids), tuple(w_codes),
                    tuple(scales), tuple(wkv.w_codes), tuple(wkv.scale_b),
                    tuple(q_weight), tuple(k_weight))


def unit_material(selectors, residual_row, q_row, k_row, hash_ids):
    codes = [0] * (N * K)
    for row, column, code in selectors:
        codes[row * K + column] = code
    return Material(
        tuple(residual_row) * H,
        tuple(hash_ids),
        (0x38,) * K,
        (0x7F,) * C,
        tuple(codes),
        (0x7F,) * WKV_SCALES,
        tuple(q_row) * H,
        tuple(k_row) * H,
    )


@lru_cache(maxsize=None)
def fixture(profile):
    if profile == "standard":
        return material_from(accepted.standard_args(SHAPE))
    if profile == "zero-q":
        return material_from(accepted.standard_args(SHAPE, zero_q=True))
    if profile == "negative-clamp":
        residual_row = [0x3F80] + [0x0000] * (D - 1)
        q_row = [0xB380] + [0x0000] * (D - 1)
        selectors = tuple((copy * D, 0, 0x38) for copy in range(H))
        return unit_material(selectors, residual_row, q_row,
                             [0x3F80] * D, (7, 2, 7))
    if profile == "cancel":
        residual_row = [0x3F80, 0x3F80] + [0x0000] * (D - 2)
        ones = [0x3F80] * D
        selectors = tuple(
            entry for copy in range(H)
            for entry in ((copy * D, 0, 0x38), (copy * D + 1, 1, 0xB8)))
        return unit_material(selectors, residual_row, ones, ones,
                             (0, 4, MODEL_T - 1))
    raise AssertionError(profile)


@lru_cache(maxsize=None)
def oracle(profile):
    material = fixture(profile)
    params = impl.EngramParams(
        impl.EngramRows(material.hash_ids, material.row_codes,
                        material.row_scales),
        impl.FP8Matrix(N, K, material.wkv_codes, material.wkv_scales),
        material.q, material.k)
    return impl._evaluate(material.residual, params, shape=SHAPE, observe=True)


def reference_fields(trace):
    fields = {"out": tuple(trace.output_bf16)}
    for name in TRACE_FIELDS:
        fields[name] = tuple(getattr(trace, name))
    return fields


def expected_lengths(case):
    if not case.trace:
        return {"out": H * D}
    result = {"out": H * D, "rows_bf16": K, "kv_bf16": N,
              "merged_bits": H * D}
    for name in TRACE_FIELDS:
        if name not in result:
            result[name] = H
    return result


def parse(case, line):
    if line.startswith(f"{VERSION} err "):
        parts = line.split()
        if len(parts) != 3 or parts[2] not in ERROR_KINDS:
            raise AssertionError(f"{case.name}: malformed error response {line!r}")
        return {"error": parts[2]}
    if case.op in ("validate", "weights"):
        if line != f"{VERSION} ok":
            raise AssertionError(f"{case.name}: malformed response {line!r}")
        return {}
    segments = line.split(" ; ")
    if not segments or segments[0] != f"{VERSION} ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    lengths = expected_lengths(case)
    result = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        if not separator or name not in lengths or name in result:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = 4 if name in BF16_FIELDS else 8
        if not payload or len(payload) % width or not re.fullmatch(
                r"[0-9a-f]+", payload):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if len(values) != lengths[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {lengths[name]}")
        result[name] = values
    if set(result) != set(lengths):
        raise AssertionError(f"{case.name}: response fields differ "
                             f"{set(result) ^ set(lengths)}")
    return result


def execute(cases, extra=(), timeout=1800):
    try:
        process = subprocess.run(
            [str(EXE), *extra],
            input="".join(case.line() + "\n" for case in cases),
            text=True, capture_output=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {EXE}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


_CASE_CACHE = {}


def run_cached(cases):
    missing = []
    for case in cases:
        if case not in _CASE_CACHE and case not in missing:
            missing.append(case)
    if missing:
        for case, response in zip(missing, execute(missing)):
            _CASE_CACHE[case] = response
    return [_CASE_CACHE[case] for case in cases]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response, wanted):
    test.assertNotIn("error", response, response)
    names = PARITY_FIELDS if case.trace else ("out",)
    for name in names:
        compare(test, f"{case.name}.{name}", response[name], wanted[name])


CORRECT_CASES = (
    Case("standard.ordinary", fixture("standard"), False, profile="standard"),
    Case("standard.trace", fixture("standard"), True, profile="standard"),
    Case("zero-q.ordinary", fixture("zero-q"), False, profile="zero-q"),
    Case("zero-q.trace", fixture("zero-q"), True, profile="zero-q"),
    Case("negative-clamp.ordinary", fixture("negative-clamp"), False,
         profile="negative-clamp"),
    Case("negative-clamp.trace", fixture("negative-clamp"), True,
         profile="negative-clamp"),
    Case("cancel.ordinary", fixture("cancel"), False, profile="cancel"),
    Case("cancel.trace", fixture("cancel"), True, profile="cancel"),
)


def at(values, index, value):
    changed = list(values)
    changed[index] = value
    return tuple(changed)


def rejection_cases():
    base = fixture("standard")
    return (
        Case("bad-residual", dataclasses.replace(
            base, residual=at(base.residual, 0, 0x7F80))),
        Case("bad-q", dataclasses.replace(base, q=at(base.q, 0, 0x7F80))),
        Case("bad-k", dataclasses.replace(base, k=at(base.k, 0, 0x7F80))),
        Case("bad-rowcode", dataclasses.replace(
            base, row_codes=at(base.row_codes, 0, 0x7F))),
        Case("bad-rowscale", dataclasses.replace(
            base, row_scales=at(base.row_scales, 0, 0xFF))),
        Case("bad-wkvcode", dataclasses.replace(
            base, wkv_codes=at(base.wkv_codes, 0, 0x7F))),
        Case("bad-wkvscale", dataclasses.replace(
            base, wkv_scales=at(base.wkv_scales, 0, 0xFF))),
    )


def runtime_cases():
    base = fixture("standard")
    rows = dataclasses.replace(
        base, row_codes=at(base.row_codes, 0, 0x7E),
        row_scales=at(base.row_scales, 0, 0xFE))
    kv = dataclasses.replace(
        base, wkv_codes=at(base.wkv_codes, 0, 0x7E),
        wkv_scales=at(base.wkv_scales, 0, 0xFE))
    qk = dataclasses.replace(
        base, q=at(base.q, 0, 0x7F7F), k=at(base.k, 0, 0x7F7F))
    return (
        Case("runtime-rows", rows),
        Case("runtime-kv", kv),
        Case("runtime-qk", qk),
        Case("cert-exhaust", base, budget=0),
    )


class ParityTests(unittest.TestCase):
    def test_every_case_matches_the_reviewed_upper_oracle(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           reference_fields(oracle(case.profile)))
        indexed = {case.name: response for case, response in zip(CORRECT_CASES, responses)}
        for profile in ("standard", "zero-q", "negative-clamp", "cancel"):
            self.assertEqual(indexed[f"{profile}.ordinary"]["out"],
                             indexed[f"{profile}.trace"]["out"])

    def test_signed_clamp_zero_and_cancellation_landings(self):
        standard = oracle("standard")
        self.assertTrue(any(bits & SIGN for bits in standard.dot_bits))
        self.assertTrue(any(not bits & SIGN for bits in standard.dot_bits))
        self.assertTrue(any(gate < HALF for gate in standard.gate_bits))
        self.assertTrue(any(gate > HALF for gate in standard.gate_bits))

        zero = oracle("zero-q")
        cancel = oracle("cancel")
        self.assertEqual(zero.dot_accumulator_bits, (0,) * H)
        self.assertEqual(cancel.dot_accumulator_bits, (0,) * H)
        self.assertEqual(zero.sqrt_bits, (zero.sqrt_bits[0],) * H)
        self.assertEqual(cancel.sqrt_bits, zero.sqrt_bits)
        self.assertTrue(all(gate > HALF for gate in zero.gate_bits))
        self.assertTrue(all(gate > HALF for gate in cancel.gate_bits))
        self.assertNotEqual(cancel.kv_bf16[0] & 0x8000,
                            cancel.kv_bf16[1] & 0x8000)
        self.assertEqual(cancel.kv_bf16[0] & 0x7FFF,
                         cancel.kv_bf16[1] & 0x7FFF)

        negative = oracle("negative-clamp")
        self.assertTrue(all(bits & SIGN for bits in negative.dot_bits))
        self.assertEqual(negative.sqrt_bits, zero.sqrt_bits)
        self.assertTrue(all(gate < HALF for gate in negative.gate_bits))

        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response, reference_fields(oracle(case.profile)))

    def test_rows_kv_and_merged_payloads_are_consumed(self):
        trace = oracle("standard")
        material = fixture("standard")
        self.assertIn(0x0000, trace.rows_bf16)
        self.assertIn(0x8000, trace.rows_bf16)
        self.assertNotEqual(tuple(trace.merged_bits),
                            tuple(value << 16 for value in material.residual))
        self.assertNotEqual(tuple(trace.output_bf16), material.residual)
        self.assertGreater(len(set(trace.kv_bf16[H * D:])), 1)
        self.assertNotEqual(tuple(trace.kv_bf16[:H * D]),
                            tuple(trace.kv_bf16[H * D:]))


RUNTIME_ERRORS = ("invalid_argument", "invalid_argument", "invalid_argument",
                  "runtime_error")


class RejectionTests(unittest.TestCase):
    def test_nonfinite_and_nan_encodings_reject(self):
        cases = rejection_cases()
        for case, response in zip(cases, run_cached(cases)):
            with self.subTest(case=case.name):
                self.assertEqual(response, {"error": "invalid_argument"})

    def test_generated_overflow_and_exhausted_budget_reject(self):
        cases = runtime_cases()
        for case, response, error in zip(cases, run_cached(cases), RUNTIME_ERRORS):
            with self.subTest(case=case.name):
                self.assertEqual(response, {"error": error})


class IdentityTests(unittest.TestCase):
    def test_fixed_table_identity_accepts_only_its_row_range(self):
        base = fixture("standard")
        last = len(base.hash_ids) - 1
        tail = dataclasses.replace(
            base, hash_ids=at(base.hash_ids, last, LAYER14_T - 1))
        limit = dataclasses.replace(
            base, hash_ids=at(base.hash_ids, last, LAYER14_T))
        cases = (
            Case("layer1.legal", base, False, op="validate", table="layer1"),
            Case("layer14.tail", tail, False, op="validate", table="layer14"),
            Case("layer1.layer14-tail", tail, False, op="validate",
                 table="layer1"),
            Case("layer14.limit", limit, False, op="validate", table="layer14"),
            Case("layer1.layer14-limit", limit, False, op="validate",
                 table="layer1"),
        )
        responses = run_cached(cases)
        self.assertEqual(responses[0], {})
        self.assertEqual(responses[1], {})
        for response in responses[2:]:
            self.assertEqual(response, {"error": "invalid_argument"})

    def test_weight_preflight_is_independent_of_step_rows(self):
        base = fixture("standard")
        bad_wkv = dataclasses.replace(
            base, wkv_codes=at(base.wkv_codes, 0, 0x7F),
            wkv_scales=at(base.wkv_scales, 0, 0xFF))
        bad_q = dataclasses.replace(base, q=at(base.q, 0, 0x7F80))
        cases = (
            Case("weights.legal", base, False, op="weights"),
            Case("weights.bad-wkv", bad_wkv, False, op="weights"),
            Case("weights.bad-q", bad_q, False, op="weights"),
        )
        responses = run_cached(cases)
        self.assertEqual(responses[0], {})
        for response in responses[1:]:
            self.assertEqual(response, {"error": "invalid_argument"})


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        cases = (CORRECT_CASES[0], CORRECT_CASES[1], CORRECT_CASES[7],
                 rejection_cases()[0]) + runtime_cases()
        baseline = execute(cases)
        for case, response in zip(cases[:3], baseline):
            check_case(self, case, response, reference_fields(oracle(case.profile)))
        self.assertEqual(baseline[3], {"error": "invalid_argument"})
        for response, error in zip(baseline[4:], RUNTIME_ERRORS):
            self.assertEqual(response, {"error": error})
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(
                        execute(cases, (f"--mxcsr={mode}", f"--status={status}")),
                        baseline)


SUITES = {
    "parity": (ParityTests, RejectionTests, IdentityTests),
    "environment": (EnvironmentTests,),
    "all": (ParityTests, RejectionTests, IdentityTests, EnvironmentTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0045 production Engram-consumption scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                               for case in SUITES[arguments.suite])
    if arguments.case:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(text in test.id() for text in arguments.case))
    if suite.countTestCases() == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
