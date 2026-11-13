#!/usr/bin/env python3
"""P0053 production compressed-attention runtime scalar acceptance.

Numeric truth comes only from the reviewed
``ref/compressed_attention_runtime.py`` core. One trace evaluation is cached per
material and shared by the ordinary and observing responses. The independent expectation suite is never rerun here.

Entry points:
    python3 tests/attn/test_compressed_attention_runtime_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_compressed_attention_runtime_scalar.py --exe <path> --suite environment

Reusable directed API for production-mutant runs:
    import test_compressed_attention_runtime_scalar as t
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

import compressed_attention_runtime_numeric as numeric  # noqa: E402

EXE = None
VERSION = numeric.VERSION
MARKER = "P0053_COMPRESSED_ATTENTION_RUNTIME_SCALAR_CASES"
SHAPE = numeric.SHAPE
WIDE_SHAPE = numeric.WIDE_SHAPE
MODEL_SHAPE = numeric.MODEL_SHAPE
WINDOW, TOPK, RATIO = numeric.WINDOW, numeric.TOPK, numeric.RATIO
INF16, INF32 = 0x7F80, 0x7F800000
ERROR_KINDS = numeric.ERROR_KINDS
STATE_FIELDS = numeric.STATE_FIELDS
OUTPUT_FIELDS = numeric.OUTPUT_FIELDS
TRACE_FIELDS = numeric.TRACE_FIELDS
Case = numeric.Case


def _material(shape=SHAPE, position=3, *, capacity_rows=0, state=None):
    if state is None:
        return numeric.material(shape, position, capacity_rows=capacity_rows)
    return numeric.material_from_state(
        state, position, shape=shape, capacity_rows=capacity_rows)


def _case(name, shape, position, *, trace, state=None, capacity_rows=0,
          variant="correct", expected_error=None, position_override=None,
          **changes):
    material = _material(shape, position, capacity_rows=capacity_rows,
                         state=state)
    if changes:
        material = dataclasses.replace(material, **changes)
    return Case(name, material, trace=trace, variant=variant,
                expected_error=expected_error,
                position_override=position_override)


def _bad(name, base, *, expected_error="invalid_argument", trace=True,
         variant="correct"):
    return Case(name, base, trace=trace, variant=variant,
                expected_error=expected_error)


def _replace_state(material, **changes):
    return dataclasses.replace(
        material, state=dataclasses.replace(material.state, **changes))


def build_fixtures():
    fixtures = {}
    for position in (0, 1, 2, 3, 126, 127, 128, 129):
        fixtures[f"p{position}-trace"] = _case(
            f"p{position}-trace", SHAPE, position, trace=True)
    for position in (0, 3, 129):
        fixtures[f"p{position}-ordinary"] = _case(
            f"p{position}-ordinary", SHAPE, position, trace=False)
    for position in (3, 129):
        fixtures[f"wide96-p{position}-trace"] = _case(
            f"wide96-p{position}-trace", WIDE_SHAPE, position, trace=True)
    fixtures["wide96-p3-ordinary"] = _case(
        "wide96-p3-ordinary", WIDE_SHAPE, 3, trace=False)

    base = numeric.material(SHAPE, 3)
    fixtures["bad-input"] = _bad(
        "bad-input", dataclasses.replace(base, input=(INF16,) + base.input[1:]))
    fixtures["bad-pending"] = _bad(
        "bad-pending", _replace_state(
            base, pending_kv_bits=(INF32,) + tuple(base.state.pending_kv_bits[1:])))
    even = numeric.material(SHAPE, 2)
    fixtures["bad-pending-phase"] = _bad(
        "bad-pending-phase", _replace_state(
            even, pending_kv_bits=(0x3F800000,) + tuple(
                even.state.pending_kv_bits[1:])))
    fixtures["bad-history"] = _bad(
        "bad-history", _replace_state(
            base, swa_bf16=(INF16,) + tuple(base.state.swa_bf16[1:])))
    fixtures["bad-scale"] = _bad(
        "bad-scale", _replace_state(
            base, main_scales=(0,) + tuple(base.state.main_scales[1:])))
    fixtures["bad-index-scale"] = _bad(
        "bad-index-scale", _replace_state(
            base, index_scales=(0xFF,) + tuple(base.state.index_scales[1:])))
    fixtures["bad-sink"] = _bad(
        "bad-sink", dataclasses.replace(base, sink=(INF32,) + base.sink[1:]))
    fixtures["bad-weight"] = _bad(
        "bad-weight", dataclasses.replace(
            base, wq_a_codes=(0x7F,) + base.wq_a_codes[1:]))

    fixtures["runtime-failure"] = Case(
        "runtime-failure", base, trace=True, variant="runtime-failure",
        expected_error=("invalid_argument",))
    fixtures["exhaust"] = Case(
        "exhaust", dataclasses.replace(base, budget=1), trace=False,
        variant="exhaust", expected_error=("runtime_error",))
    return fixtures


FIXTURES = build_fixtures()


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


def expected(case):
    """Return the cached-reference expectation for one case."""
    return numeric.expected_case(case)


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
    wanted = expected(case)
    if "error" in wanted:
        _assert_error(test, case, response, wanted)
        return
    test.assertNotIn("error", response, response)
    test.assertEqual(response["tail"], 1, case.name)
    for name in STATE_FIELDS:
        actual = response[name]
        target = wanted[name]
        if name == "state_position":
            test.assertEqual(actual, target, f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", actual, target)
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
    wanted = expected(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    names = list(STATE_FIELDS) + list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    return [name for name in names if response.get(name) != wanted[name]]


class ParityTests(unittest.TestCase):
    def test_base_positions_ordinary_and_trace(self):
        names = ("p0-ordinary", "p0-trace", "p1-trace", "p2-trace",
                 "p3-ordinary", "p3-trace", "p126-trace", "p129-ordinary")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_continuous_chain_state_propagation(self):
        state = numeric.empty_state(SHAPE)
        for position in range(10):
            case = _case(f"chain-p{position}", SHAPE, position, trace=True,
                         state=state)
            wanted = expected(case)
            response = execute_all([case])[0]
            with self.subTest(position=position):
                check_case(self, case, response)
                reference = numeric.state_from_expected(wanted)
                produced = numeric.state_from_response(response)
                self.assertEqual(produced, reference,
                                 f"chain step {position} state")
            state = numeric.state_from_response(response)
        self.assertEqual(state.next_position, 10)

    def test_completed_group_is_visible_in_the_completing_step(self):
        for position in (1, 3, 5):
            case = _case(f"group-p{position}", SHAPE, position, trace=True)
            response = execute_all([case])[0]
            with self.subTest(position=position):
                check_case(self, case, response)
                self.assertIn(position // RATIO, response["selected"])
                self.assertGreater(len(response["latent"]), 0)

    def test_window_boundaries_127_128_129(self):
        cases = [FIXTURES[f"p{position}-trace"]
                 for position in (127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(
                    len(response["swa"]),
                    min(case.material.position + 1, WINDOW - 1) * SHAPE[3])

    def test_topk_boundaries_511_512_513(self):
        pairs = ((1021, 511), (1023, 512), (1025, 513))
        cases = [_case(f"topk-p{position}", SHAPE, position, trace=True)
                 for position, _ in pairs]
        for (position, rows), case, response in zip(
                pairs, cases, execute_all(cases)):
            with self.subTest(position=position):
                check_case(self, case, response)
                selected = response["selected"]
                self.assertEqual(case.material.next_rows, rows)
                self.assertEqual(len(selected), min(TOPK, rows))
                self.assertEqual(tuple(sorted(set(selected))), selected)
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                if rows > TOPK:
                    self.assertEqual(len(set(selected)), TOPK)
                    self.assertEqual(len(set(range(rows)) - set(selected)),
                                     rows - TOPK)

    def test_wide_private_96_is_legal(self):
        for name in ("wide96-p3-ordinary", "wide96-p3-trace",
                     "wide96-p129-trace"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=case.name):
                check_case(self, case, response)
                material = case.material
                self.assertEqual(material.shape[3], 96)
                self.assertEqual(material.shape[7], 96)
                self.assertEqual(len(response["hidden"]), material.shape[0])
                self.assertEqual(len(response["current_kv"]), material.shape[3])

    def test_ordinary_and_trace_share_the_same_result(self):
        ordinary, traced = (FIXTURES["p3-ordinary"], FIXTURES["p3-trace"])
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in OUTPUT_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[1]["state_position"], 4)

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            self.assertNotEqual(tuple(case.material.shape), tuple(MODEL_SHAPE))


REJECTIONS = ("bad-input", "bad-pending", "bad-pending-phase", "bad-history",
              "bad-scale", "bad-index-scale", "bad-sink", "bad-weight")
NUMERIC_FAILURES = ("runtime-failure", "exhaust")


class RejectionTests(unittest.TestCase):
    def test_nonfinite_nan_and_phase_payloads_are_rejected(self):
        cases = [FIXTURES[name] for name in REJECTIONS]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_numeric_domain_and_certification_failures(self):
        cases = [FIXTURES[name] for name in NUMERIC_FAILURES]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = ("p0-trace", "p2-trace", "p3-ordinary", "p3-trace",
                     "p129-trace", "wide96-p3-trace") + REJECTIONS + \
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
        description="P0053 production compressed-attention runtime acceptance")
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
