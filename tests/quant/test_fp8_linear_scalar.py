#!/usr/bin/env python3
"""P0038 production FP8 matrix scalar acceptance against the accepted reference.

The executor is compared with ref.fp8_linear and with the independent expectations
composed from the accepted activation-quantization and FP8 dot test modules. Only
this new suite is collected; the accepted component suites are not rerun.

Entry points:
    python3 tests/quant/test_fp8_linear_scalar.py --exe <df_fp8_linear_exec> --suite parity
    python3 tests/quant/test_fp8_linear_scalar.py --exe <df_fp8_linear_exec> --suite harness
"""

import argparse
import dataclasses
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_fp8_linear as accepted  # noqa: E402
from ref import fp8_linear as reference  # noqa: E402
from test_fp8_compute import is_nan_bf16_bits  # noqa: E402

EXE = None
FILL8 = 0xA5
FILL16 = 0xA5A5
ROW_SERIAL = {"DF_PROJECTION_ROW_PARALLEL": "0", "DF_EXPERT_ROW_PARALLEL": "0",
              "DF_EXPERT_ROW_WORKERS": "3"}
ROW_PARALLEL = {"DF_PROJECTION_ROW_PARALLEL": "1", "DF_EXPERT_ROW_PARALLEL": "0",
                "DF_EXPERT_ROW_WORKERS": "3"}


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    descriptor: object
    inputs: tuple
    trace: bool = False
    out_cap: int = 0
    trace_cap: tuple = ()
    work_cap: tuple = ()

    @property
    def n(self):
        return self.descriptor.n

    @property
    def k(self):
        return self.descriptor.k

    def line(self):
        head = ["fp8_linear_trace" if self.trace else "fp8_linear",
                f"n={self.n}", f"k={self.k}"]
        if self.out_cap != self.n:
            head.append(f"out_cap={self.out_cap}")
        if self.work_cap:
            head.append("work_cap={},{}".format(*self.work_cap))
        if self.trace and self.trace_cap != (self.k, self.k // 32):
            head.append("trace_cap={},{}".format(*self.trace_cap))
        sections = (self.inputs, self.descriptor.w_codes, self.descriptor.scale_b)
        return " ".join(head) + " : " + " ; ".join(
            " ".join(f"{value:x}" for value in section) for section in sections)


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def parse(case, line):
    if line.startswith("err "):
        parts = line.split()
        if len(parts) != 3 or parts[0] != "err" or parts[1] != "invalid_argument" or \
                parts[2] not in ("changed=0", "changed=1"):
            raise AssertionError(f"{case.name}: malformed error response {line!r}")
        return {"error": parts[2]}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    fields = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        width = {"out": 4, "input_codes": 2, "input_scales": 2}.get(name)
        if not separator or width is None or name in fields:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        fields[name] = tuple(int(token, 16) for token in tokens)
    expected = {"out"} | ({"input_codes", "input_scales"} if case.trace else set())
    if set(fields) != expected:
        raise AssertionError(f"{case.name}: fields differ: {set(fields) ^ expected}")
    if len(fields["out"]) != case.out_cap:
        raise AssertionError(f"{case.name}: output capacity mismatch")
    if case.trace:
        if len(fields["input_codes"]) != case.trace_cap[0] or \
                len(fields["input_scales"]) != case.trace_cap[1]:
            raise AssertionError(f"{case.name}: trace capacity mismatch")
    return fields


def execute(cases, extra=(), env=None):
    environment = None if env is None else {**os.environ, **env}
    try:
        process = subprocess.run([str(EXE), *extra],
                                 input="".join(case.line() + "\n" for case in cases),
                                 text=True, capture_output=True, timeout=900,
                                 env=environment)
    except OSError as error:
        raise AssertionError(f"cannot launch executor: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr.strip()[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def expected(case):
    input_codes, input_scales, output = accepted.expected_linear(case.inputs,
                                                                case.descriptor)
    reference_output = reference.fp8_linear(case.inputs, case.descriptor)
    reference_trace = reference.trace_fp8_linear(case.inputs, case.descriptor)
    if tuple(reference_trace.input_codes) != tuple(input_codes) or \
            tuple(reference_trace.input_scales) != tuple(input_scales) or \
            len(reference_output) != len(output):
        raise AssertionError(f"{case.name}: accepted/reference shape mismatch")
    for got, want in zip(reference_output, output):
        if not equal_bf16(got, want):
            raise AssertionError(f"{case.name}: accepted/reference output mismatch")
    for got, want in zip(reference_trace.output_bf16, output):
        if not equal_bf16(got, want):
            raise AssertionError(f"{case.name}: accepted/reference trace mismatch")
    return tuple(input_codes), tuple(input_scales), tuple(output)


def equal_bf16(actual, wanted):
    if is_nan_bf16_bits(wanted):
        return is_nan_bf16_bits(actual)
    return actual == wanted


def check(case, response):
    input_codes, input_scales, output = expected(case)
    if response.get("error"):
        raise AssertionError(f"{case.name}: unexpected rejection")
    got_out = response["out"]
    for index, wanted in enumerate(output):
        if not equal_bf16(got_out[index], wanted):
            raise AssertionError(
                f"{case.name}.out[{index}]: expected {wanted:#x}, got {got_out[index]:#x}")
    if any(value != FILL16 for value in got_out[case.n:]):
        raise AssertionError(f"{case.name}: wrote past the output prefix")
    if case.trace:
        got_codes = response["input_codes"]
        got_scales = response["input_scales"]
        if tuple(got_codes[:case.k]) != input_codes:
            raise AssertionError(f"{case.name}: input codes mismatch")
        if tuple(got_scales[:case.k // 32]) != input_scales:
            raise AssertionError(f"{case.name}: input scales mismatch")
        if any(value != FILL8 for value in got_codes[case.k:]):
            raise AssertionError(f"{case.name}: wrote past the code prefix")
        if any(value != FILL8 for value in got_scales[case.k // 32:]):
            raise AssertionError(f"{case.name}: wrote past the scale prefix")


def inputs(k):
    return tuple(accepted.INPUT_ANCHORS[index % len(accepted.INPUT_ANCHORS)]
                 for index in range(k))


def check_row_parallel(cases):
    serial = execute(cases, env=ROW_SERIAL)
    for case, response in zip(cases, serial):
        check(case, response)
    parallel = execute(cases, env=ROW_PARALLEL)
    if parallel != serial:
        raise AssertionError(
            "row-parallel responses differ from serial: " +
            ", ".join(case.name for case, left, right
                      in zip(cases, serial, parallel) if left != right))


def descriptors():
    return (
        ("small", accepted.fixture(32, 32)[1]),
        ("rect", accepted.matrix(32, 64, seed=2)),
        ("tall", accepted.matrix(64, 32, seed=3)),
        ("wide", accepted.matrix(32, 96, seed=4)),
        ("default", accepted.fixture()[1]),
        ("opposing", accepted.opposing_matrix(64, 96)),
        ("constant", accepted.constant_matrix(32, 32, 0x38, 0x7F)),
    )


def parity_cases():
    cases = []
    for label, descriptor in descriptors():
        values = inputs(descriptor.k)
        cases.append(Case(f"{label}.ordinary", descriptor, values, out_cap=descriptor.n))
        cases.append(Case(f"{label}.ordinary-tail", descriptor, values,
                          out_cap=descriptor.n + 3))
        cases.append(Case(f"{label}.trace", descriptor, values, trace=True,
                          out_cap=descriptor.n,
                          trace_cap=(descriptor.k, descriptor.k // 32)))
        cases.append(Case(f"{label}.trace-tail", descriptor, values, trace=True,
                          out_cap=descriptor.n + 2,
                          trace_cap=(descriptor.k + 2, descriptor.k // 32 + 2)))
    return cases


class ParityTests(unittest.TestCase):
    def test_ordinary_matches_accepted_expectation(self):
        check_row_parallel([case for case in parity_cases() if not case.trace])

    def test_trace_matches_accepted_expectation(self):
        check_row_parallel([case for case in parity_cases() if case.trace])

    def test_row_worker_counts_preserve_serial_output(self):
        case = parity_cases()[0]
        serial = execute([case], env=ROW_SERIAL)[0]
        check(case, serial)
        for workers in ("1", "2", "64", "invalid"):
            with self.subTest(workers=workers):
                parallel = execute([case], env={
                    "DF_PROJECTION_ROW_PARALLEL": "1",
                    "DF_EXPERT_ROW_PARALLEL": "0",
                    "DF_EXPERT_ROW_WORKERS": workers})[0]
                self.assertEqual(parallel, serial)


class HarnessTests(unittest.TestCase):
    def test_executor_faults_are_detected(self):
        case = parity_cases()[0]
        for fault in ("crash", "exit", "garbage", "mismatch", "drop"):
            with self.assertRaises(AssertionError, msg=fault):
                response = execute([case], extra=[f"--fault={fault}"])[0]
                check(case, response)

    def test_malformed_requests_fail_the_executor(self):
        payload = "0 ; 0 ; 0"
        lines = (
            f"bogus n=32 k=32 : {payload}",
            f"fp8_linear n=32 : {payload}",
            f"fp8_linear n=32 k=32 : 0 ; 0",
            f"fp8_linear n=32 k=32 trace_cap=32,1 : {payload}",
            f"fp8_linear n=32 k=32 bad=1 : {payload}",
            f"fp8_linear n=32 k=32 : 10000 ; 0 ; 0",
        )
        for line in lines:
            process = subprocess.run([str(EXE)], input=line + "\n",
                                     text=True, capture_output=True, timeout=900)
            if process.returncode == 0:
                raise AssertionError(f"malformed request was accepted: {line!r}")


SUITES = {"parity": (ParityTests,), "harness": (HarnessTests,),
          "all": (ParityTests, HarnessTests)}


def gather_suite(arguments):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(case) for case in SUITES[arguments.suite])
    if arguments.cases:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(selector in test.id() for selector in arguments.cases))
    return suite


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description="P0038 FP8 matrix scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    suite = gather_suite(arguments)
    count = suite.countTestCases()
    print(f"P0038_FP8_LINEAR_CASES {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
