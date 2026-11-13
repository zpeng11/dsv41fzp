#!/usr/bin/env python3
"""P0052 production compressed-attention scalar parity acceptance.

Numeric truth comes only from the reviewed ``ref/compressed_attention.py`` core
(``_evaluate``).  One trace evaluation is cached per input material and shared
by the ordinary and trace responses.
The independent composition oracle is never rerun here.

Entry points:
    python3 tests/attn/test_compressed_attention_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_compressed_attention_scalar.py --exe <path> --suite environment

Reusable directed API for production-mutant runs:
    import test_compressed_attention_scalar as t
    case = t.FIXTURES["p3-trace"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)
    t.numeric_mismatches(case, response)
"""

import argparse
import dataclasses
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_numeric as numeric  # noqa: E402

EXE = None
VERSION = numeric.VERSION
MARKER = "P0052_COMPRESSED_ATTENTION_SCALAR_CASES"
SHAPE = numeric.SHAPE
WIDE_SHAPE = numeric.WIDE_SHAPE
WINDOW, TOPK, RATIO = numeric.WINDOW, numeric.TOPK, numeric.RATIO
CONTEXT = numeric.CONTEXT
INF16, INF32 = 0x7F80, 0x7F800000
ERROR_KINDS = numeric.ERROR_KINDS
OUTPUT_FIELDS = numeric.OUTPUT_FIELDS
TRACE_FIELDS = numeric.TRACE_FIELDS
Case = numeric.Case


def _material(shape=SHAPE, position=3, **options):
    return numeric.material(shape, position, **options)


def _case(name, shape, position, *, trace, mutation=False, zero=False,
          variant="correct", expected_error=None):
    return Case(
        name, _material(shape, position, mutation=mutation, zero=zero),
        trace=trace, variant=variant, expected_error=expected_error,
    )


def _bad(name, base, **changes):
    expected = changes.pop("expected_error", "invalid_argument")
    trace = changes.pop("trace", True)
    return Case(name, dataclasses.replace(base, **changes), trace=trace,
                variant="correct", expected_error=expected)


def build_fixtures():
    fixtures = {}
    for position in (0, 1, 2, 3, 127, 128, 129, 1021, 1023, 1025):
        fixtures[f"p{position}-trace"] = _case(
            f"p{position}-trace", SHAPE, position, trace=True)
    for position in (0, 3, 129, 1025):
        fixtures[f"p{position}-ordinary"] = _case(
            f"p{position}-ordinary", SHAPE, position, trace=False)
    for position in (3, 129):
        fixtures[f"wide-i96-p{position}-trace"] = _case(
            f"wide-i96-p{position}-trace", WIDE_SHAPE, position, trace=True)
    fixtures["wide-i96-p3-ordinary"] = _case(
        "wide-i96-p3-ordinary", WIDE_SHAPE, 3, trace=False)

    fixtures["sens-p3-trace"] = _case(
        "sens-p3-trace", SHAPE, 3, trace=True, mutation=True)
    fixtures["sens-p129-trace"] = _case(
        "sens-p129-trace", SHAPE, 129, trace=True, mutation=True)

    base = _material(SHAPE, 3)
    fixtures["bad-input"] = _bad(
        "bad-input", base, input=(INF16,) + base.input[1:])
    fixtures["bad-input-ordinary"] = _bad(
        "bad-input-ordinary", base, trace=False,
        input=(INF16,) + base.input[1:])
    fixtures["bad-history-swa"] = _bad(
        "bad-history-swa", base, swa=(INF16,) + base.swa[1:])
    fixtures["bad-history-index"] = _bad(
        "bad-history-index", base,
        index_scales=base.index_scales[:-1] + (0xFF,))
    fixtures["bad-scale"] = _bad(
        "bad-scale", base, main_scales=base.main_scales[:-1] + (0x7F,))
    fixtures["bad-sink"] = _bad(
        "bad-sink", base, sink=(INF32,) + base.sink[1:])

    fixtures["runtime-failure"] = Case(
        "runtime-failure", base, trace=True, variant="runtime-failure",
        expected_error=("invalid_argument",))
    exhaust = dataclasses.replace(base, budget=1)
    fixtures["exhaust"] = Case(
        "exhaust", exhaust, trace=False, variant="exhaust",
        expected_error=("runtime_error",))
    return fixtures


FIXTURES = build_fixtures()


def _map_reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


class ExecutorFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def raw_execution(exe, cases, extra=(), timeout=1800):
    """Run cases through one executor and return its raw process evidence."""
    batch = [cases] if isinstance(cases, Case) else list(cases)
    binary = Path(exe)
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(item.line() + "\n" for item in batch),
            text=True, capture_output=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        def output_text(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""

        evidence = {
            "argv": [str(binary), *extra], "returncode": None,
            "stdout": output_text(getattr(error, "stdout", None)),
            "stderr": output_text(getattr(error, "stderr", None)),
            "execution_error": type(error).__name__,
        }
        raise ExecutorFailure(
            f"cannot run executor {binary}: {error}", evidence) from error
    evidence = {
        "argv": [str(binary), *extra],
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
    }
    if process.returncode or process.stderr:
        raise ExecutorFailure(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}",
            evidence)
    lines = process.stdout.splitlines()
    if len(lines) != len(batch):
        raise ExecutorFailure(
            f"expected {len(batch)} responses, got {len(lines)}", evidence)
    try:
        responses = [numeric.parse(item, line) for item, line in zip(batch, lines)]
    except AssertionError as error:
        raise ExecutorFailure(str(error), evidence) from error
    evidence["responses"] = responses
    return (responses[0] if isinstance(cases, Case) else responses), evidence


def execute(exe, cases, extra=(), timeout=1800):
    return raw_execution(exe, cases, extra, timeout)[0]


def execute_all(cases, extra=()):
    return execute(EXE, cases, extra=extra)


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def _assert_error(test, case, response, wanted):
    test.assertIn("error", response, response)
    allowed = wanted["error"]
    if isinstance(allowed, str):
        allowed = (allowed,)
    test.assertIn(response["error"], allowed, response)


def check_case(test, case, response):
    """Assert either the contracted rejection or full numeric equality."""
    wanted = numeric.expected_case(case)
    if "error" in wanted:
        _assert_error(test, case, response, wanted)
        return
    test.assertNotIn("error", response, response)
    for name in OUTPUT_FIELDS:
        compare(test, f"{case.name}.{name}", response[name], wanted[name])
    for name in TRACE_FIELDS:
        if case.trace:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
        else:
            test.assertNotIn(name, response, case.name)


def check(case, response):
    """Standalone numeric check for directed mutant runs."""
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    """Return differing numeric fields; raise if the case did not succeed."""
    wanted = numeric.expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    names = list(OUTPUT_FIELDS) + (list(TRACE_FIELDS) if case.trace else [])
    return [name for name in names if response.get(name) != wanted[name]]


def _shape_token(material):
    return material.token()


class ParityTests(unittest.TestCase):
    def test_base_positions_ordinary_and_trace(self):
        names = ("p0-ordinary", "p0-trace", "p1-trace", "p2-trace",
                 "p3-ordinary", "p3-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_trace_reuses_the_ordinary_result(self):
        ordinary = FIXTURES["p3-ordinary"]
        traced = FIXTURES["p3-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in OUTPUT_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)

    def test_p0_empty_compressed_history(self):
        response = execute_all([FIXTURES["p0-trace"]])[0]
        check_case(self, FIXTURES["p0-trace"], response)
        self.assertEqual(response["selected"], ())
        self.assertEqual(response["indices"], (0,))
        self.assertEqual(response["candidates"], response["current_kv"])

    def test_window_boundaries_127_128_129(self):
        cases = [FIXTURES[f"p{position}-trace"]
                 for position in (127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                material = case.material
                local = material.local_rows
                source_rows = local + 1
                selected = material.selected_capacity
                self.assertEqual(len(response["selected"]), selected)
                self.assertEqual(len(response["indices"]),
                                 1 if material.position == 0 else WINDOW + selected)
                self.assertEqual(len(response["candidates"]),
                                 (source_rows + selected) * material.shape[3])
                self.assertEqual(response["indices"][-selected:],
                                 tuple(source_rows + offset
                                       for offset in range(selected)))
        self.assertEqual(FIXTURES["p127-trace"].material.local_rows, 127)
        self.assertEqual(FIXTURES["p128-trace"].material.local_rows, 127)
        self.assertEqual(FIXTURES["p129-trace"].material.local_rows, 127)

    def test_visible_counts_511_512_513_and_real_truncation(self):
        cases = [FIXTURES[f"p{position}-trace"]
                 for position in (1021, 1023, 1025)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                material = case.material
                rows = material.rows
                selected = response["selected"]
                self.assertEqual(rows, {1021: 511, 1023: 512, 1025: 513}[
                    material.position])
                self.assertEqual(len(selected), min(TOPK, rows))
                self.assertEqual(selected, tuple(sorted(set(selected))))
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                self.assertEqual(len(response["indices"]),
                                 WINDOW + len(selected))
                if rows > TOPK:
                    self.assertEqual(len(set(selected)), TOPK)
                    self.assertEqual(len(set(range(rows)) - set(selected)),
                                     rows - TOPK)
        self.assertEqual(FIXTURES["p1021-trace"].material.rows, 511)
        self.assertEqual(FIXTURES["p1023-trace"].material.rows, 512)
        self.assertEqual(FIXTURES["p1025-trace"].material.rows, 513)

    def test_wide_l_i_96_is_legal(self):
        for name in ("wide-i96-p3-ordinary", "wide-i96-p3-trace",
                     "wide-i96-p129-trace"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=case.name):
                check_case(self, case, response)
                material = case.material
                self.assertEqual(material.shape[3], 96)
                self.assertEqual(material.shape[7], 96)
                self.assertEqual(len(response["hidden"]), material.shape[0])
                self.assertEqual(len(response["current_kv"]), material.shape[3])
                if case.trace:
                    self.assertEqual(len(response["qr"]), material.shape[1])
                    self.assertEqual(len(response["projected_q"]),
                                     material.shape[2] * material.shape[3])

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            self.assertNotEqual(tuple(case.material.shape), tuple(numeric.MODEL_SHAPE))


REJECTIONS = ("bad-input", "bad-input-ordinary", "bad-history-swa",
              "bad-history-index", "bad-scale", "bad-sink")
NUMERIC_FAILURES = ("runtime-failure", "exhaust")


class RejectionTests(unittest.TestCase):
    def test_nonfinite_nan_and_nonpositive_scale_payloads_are_rejected(self):
        cases = [FIXTURES[name] for name in REJECTIONS]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_numeric_domain_and_certification_failures(self):
        cases = [FIXTURES[name] for name in NUMERIC_FAILURES]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_private_sparse_scale_certificate(self):
        self.assertEqual(numeric.verify_sparse_scales(), (64, 96, 512))
        for head_dim, expected in numeric.SPARSE_SCALE_BITS.items():
            self.assertGreater(head_dim * numeric._fp32_fraction(expected) ** 2, 0)
            self.assertEqual(numeric.certified_sparse_scale(head_dim), expected)


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = ("p0-trace", "p3-ordinary", "p3-trace", "p129-trace",
                     "wide-i96-p3-trace", "sens-p3-trace") + REJECTIONS + \
    NUMERIC_FAILURES


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        cases = [FIXTURES[name] for name in ENVIRONMENT_CASES]
        baseline = execute_all(cases)
        for case, response in zip(cases, baseline):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(
                        execute_all(cases, (f"--mxcsr={mode}",
                                            f"--status={status}")),
                        baseline)


SUITES = {
    "parity": (ParityTests, RejectionTests),
    "environment": (EnvironmentTests,),
    "all": (ParityTests, RejectionTests, EnvironmentTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def gather(arguments):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                               for case in SUITES[arguments.suite])
    if not arguments.case:
        return suite
    wanted = [text.replace("-", "_") for text in arguments.case]
    return unittest.TestSuite(
        test for test in iter_tests(suite)
        if any(text in test.id().replace("-", "_") for text in wanted))


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0052 production compressed-attention scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
