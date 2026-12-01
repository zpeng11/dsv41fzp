#!/usr/bin/env python3
"""P0039 production BF16 grouped scalar acceptance.

Only this module is collected. Production ordinary/trace results are compared
bit-for-bit with ref.bf16_grouped_linear and the independent exact expectations
in bf16_grouped_expected; the accepted reference suite is not rerun.

Entry points:
    python3 tests/core/test_bf16_grouped_linear_scalar.py --exe <exe> --suite parity
    python3 tests/core/test_bf16_grouped_linear_scalar.py --exe <exe> --suite environment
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
sys.path.insert(0, str(ROOT / "tests" / "core"))

import bf16_grouped_expected as independent  # noqa: E402
from ref import bf16_grouped_linear as oracle  # noqa: E402

EXE = None
MARKER = "P0039_BF16_GROUPED_SCALAR_CASES"
FILL16 = 0xA5A5
FILL32 = 0xA5A5A5A5
ROW_SERIAL = {"DF_PROJECTION_ROW_PARALLEL": "0", "DF_EXPERT_ROW_PARALLEL": "0",
              "DF_EXPERT_ROW_WORKERS": "3"}
ROW_PARALLEL = {"DF_PROJECTION_ROW_PARALLEL": "1", "DF_EXPERT_ROW_PARALLEL": "0",
                "DF_EXPERT_ROW_WORKERS": "3"}


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    inputs: tuple
    matrix: oracle.Bf16GroupedMatrix
    trace: bool = False
    out_cap: int | None = None
    work_cap: int | None = None
    trace_cap: int | None = None
    variant: str = "correct"

    @property
    def output_count(self):
        return self.matrix.g * self.matrix.n

    def line(self):
        out_cap = self.output_count if self.out_cap is None else self.out_cap
        work_cap = self.output_count if self.work_cap is None else self.work_cap
        trace_cap = self.output_count if self.trace_cap is None else self.trace_cap
        head = [
            "bf16_grouped",
            f"g={self.matrix.g}",
            f"n={self.matrix.n}",
            f"k={self.matrix.k}",
            f"trace={int(self.trace)}",
            f"variant={self.variant}",
        ]
        if out_cap != self.output_count:
            head.append(f"out_cap={out_cap}")
        if work_cap != self.output_count:
            head.append(f"work_cap={work_cap}")
        if self.trace and trace_cap != self.output_count:
            head.append(f"trace_cap={trace_cap}")
        return " ".join(head) + " : " + " ; ".join(
            hexline(values) for values in (self.inputs, self.matrix.weight_bf16)
        )


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def matrix(g, n, k, rows):
    flattened = tuple(value for row in rows for value in row)
    return oracle.Bf16GroupedMatrix(g, n, k, flattened)


def parse(case, line):
    if line.startswith("err "):
        parts = line.split()
        if (len(parts) != 4 or parts[:2] != ["err", "invalid_argument"]
                or not re.fullmatch(r"changed=[01]", parts[2])
                or not re.fullmatch(r"formal=[01]", parts[3])):
            raise AssertionError(f"{case.name}: malformed error response {line!r}")
        return {
            "error": "invalid_argument",
            "changed": parts[2].split("=")[1],
            "formal": parts[3].split("=")[1],
        }
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    fields = {}
    widths = {"out": 4, "accumulator": 8}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        width = widths.get(name)
        if not separator or width is None or name in fields:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        values = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", value)
               for value in values):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        fields[name] = tuple(int(value, 16) for value in values)
    wanted_fields = {"out", "accumulator"} if case.trace else {"out"}
    if set(fields) != wanted_fields:
        raise AssertionError(
            f"{case.name}: fields differ: {set(fields) ^ wanted_fields}")
    out_cap = case.output_count if case.out_cap is None else case.out_cap
    if len(fields["out"]) != out_cap:
        raise AssertionError(f"{case.name}: output capacity mismatch")
    if case.trace:
        trace_cap = (case.output_count if case.trace_cap is None
                     else case.trace_cap)
        if len(fields["accumulator"]) != trace_cap:
            raise AssertionError(f"{case.name}: trace capacity mismatch")
    return fields


def execute(cases, extra=(), exe=None, env=None):
    binary = Path(exe) if exe is not None else EXE
    environment = None if env is None else {**os.environ, **env}
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(case.line() + "\n" for case in cases),
            text=True,
            capture_output=True,
            timeout=900,
            env=environment,
        )
    except OSError as error:
        raise AssertionError(f"cannot launch executor: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr.strip()[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def expected(case, fault=None):
    exact = independent.expected_grouped(
        case.inputs, case.matrix.g, case.matrix.n, case.matrix.k,
        case.matrix.weight_bf16, fault=fault,
    )
    if fault is None:
        traced = oracle.trace_bf16_grouped_linear(case.inputs, case.matrix)
        ordinary = oracle.bf16_grouped_linear(case.inputs, case.matrix)
        if ((tuple(ordinary), tuple(traced.output_bf16),
             tuple(traced.accumulator_bits))
                != (exact[0], exact[0], exact[1])):
            raise AssertionError(f"{case.name}: oracle/independent mismatch")
    return exact


def check(case, response, fault=None):
    if response.get("error"):
        raise AssertionError(f"{case.name}: unexpected rejection {response}")
    output, accumulator = expected(case, fault=fault)
    if tuple(response["out"][:case.output_count]) != output:
        raise AssertionError(f"{case.name}: output mismatch")
    if any(value != FILL16 for value in response["out"][case.output_count:]):
        raise AssertionError(f"{case.name}: output tail changed")
    if case.trace:
        if tuple(response["accumulator"][:case.output_count]) != accumulator:
            raise AssertionError(f"{case.name}: accumulator trace mismatch")
        if any(value != FILL32
               for value in response["accumulator"][case.output_count:]):
            raise AssertionError(f"{case.name}: trace tail changed")


def cases():
    one = 0x3F80
    layout = Case(
        "layout",
        (one, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0),
        matrix(2, 3, 3, (
            (one, 0, 0), (0, one, 0), (0, 0, one),
            (one, one, 0), (0, one, one), (one, 0, one),
        )),
    )
    cancellation = Case(
        "cancellation",
        (one, one, one),
        matrix(1, 2, 3, (
            (0x4B80, one, 0xCB80),
            (0x4B80, 0xCB80, one),
        )),
    )
    tie = Case(
        "tie",
        (one, one),
        matrix(1, 2, 2, ((one, 0x3B80), (0x3F81, 0x3B80))),
    )
    underflow = Case(
        "underflow",
        (0x0001, 0x0001),
        matrix(1, 1, 2, ((0x3780, 0x3700),)),
    )
    infinity = Case(
        "bf16-infinity",
        (one, one),
        matrix(1, 1, 2, ((0x7F7F, 0x7B00),)),
    )
    return layout, cancellation, tie, underflow, infinity


def rejections():
    sample = cases()[0]
    invalid_input = dataclasses.replace(
        sample, name="nonfinite-input",
        inputs=sample.inputs[:-1] + (0x7F80,),
    )
    runtime = Case(
        "runtime-product-overflow", (0x4000,),
        matrix(1, 1, 1, ((0x7F7F,),)),
    )
    runtime_rows = Case(
        "runtime-product-overflow-rows", (0x4000,),
        matrix(1, 3, 1, ((0x3F80,), (0x7F7F,), (0x3F80,))),
    )
    return [request for case in (invalid_input, runtime, runtime_rows)
            for request in (case, dataclasses.replace(case, trace=True))]


class ParityTests(unittest.TestCase):
    def test_ordinary_and_trace_match_upper_oracle_bitwise(self):
        requests = []
        for sample in cases():
            requests.extend((
                dataclasses.replace(sample, name=sample.name + ".ordinary"),
                dataclasses.replace(sample, name=sample.name + ".ordinary-tail",
                                    out_cap=sample.output_count + 2,
                                    work_cap=sample.output_count + 3),
                dataclasses.replace(sample, name=sample.name + ".trace",
                                    trace=True),
                dataclasses.replace(sample, name=sample.name + ".trace-tail",
                                    trace=True, out_cap=sample.output_count + 2,
                                    work_cap=sample.output_count + 3,
                                    trace_cap=sample.output_count + 2),
            ))
        serial = execute(requests, env=ROW_SERIAL)
        for case, response in zip(requests, serial):
            with self.subTest(case=case.name):
                check(case, response)
        for case, response, baseline in zip(requests, execute(requests, env=ROW_PARALLEL),
                                            serial):
            with self.subTest(case=case.name, row_parallel=True):
                self.assertEqual(response, baseline)

    def test_row_worker_counts_preserve_serial_output(self):
        case = cases()[0]
        serial = execute([case], env=ROW_SERIAL)[0]
        check(case, serial)
        for workers in ("1", "2", "8", "invalid"):
            with self.subTest(workers=workers):
                parallel = execute([case], env={
                    "DF_PROJECTION_ROW_PARALLEL": "1",
                    "DF_EXPERT_ROW_PARALLEL": "0",
                    "DF_EXPERT_ROW_WORKERS": workers})[0]
                self.assertEqual(parallel, serial)

    def test_accumulator_distinguishes_fma_and_output_landing_distinguishes_truncation(self):
        _, _, tie, underflow, _ = cases()
        fma_correct = expected(underflow)
        fma_wrong = expected(underflow, fault="step-fma")
        self.assertEqual((fma_correct, fma_wrong),
                         (((0,), (1,)), ((0,), (2,))))
        response = execute([dataclasses.replace(underflow, trace=True)])[0]
        check(dataclasses.replace(underflow, trace=True), response)
        self.assertNotEqual(response["accumulator"], fma_wrong[1])

        tie_correct = expected(tie)
        tie_wrong = expected(tie, fault="truncate-bf16")
        self.assertEqual(tie_correct[1], tie_wrong[1])
        self.assertNotEqual(tie_correct[0], tie_wrong[0])

    def test_wrong_group_variants_are_real_evaluations_and_detected_numerically(self):
        base = dataclasses.replace(cases()[0], trace=True)
        base_response = execute([base])[0]
        check(base, base_response)
        requests = [
            dataclasses.replace(base, name=f"layout.{variant}", variant=variant)
            for variant in ("swap-input-groups", "cross-group-weight")
        ]
        for case, response in zip(requests, execute(requests)):
            with self.subTest(variant=case.variant):
                check(case, response, fault=case.variant)
                self.assertNotEqual(response["out"], base_response["out"])
                self.assertNotEqual(response["accumulator"],
                                    base_response["accumulator"])

    def test_nonfinite_input_and_runtime_overflow_are_rejected_without_formal_writes(self):
        for case, response in zip(rejections(), execute(rejections())):
            with self.subTest(case=case.name, trace=case.trace):
                self.assertEqual(response.get("error"), "invalid_argument")
                self.assertEqual(response["formal"], "0")
                if case.name == "nonfinite-input":
                    self.assertEqual(response["changed"], "0")
                elif case.name == "runtime-product-overflow-rows":
                    self.assertEqual(response["changed"], "1")


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz",
               "overflow_unmasked")
MXCSR_STATUSES = ("0", "3f")


class EnvironmentTests(unittest.TestCase):
    def test_results_and_rejections_are_identical_under_every_mxcsr_mode(self):
        requests = []
        for sample in cases():
            requests.extend((sample, dataclasses.replace(sample, trace=True)))
        requests.extend(rejections())
        baseline = execute(requests, env=ROW_SERIAL)
        for case, response in zip(requests, baseline):
            with self.subTest(case=case.name, trace=case.trace):
                if case.name in ("nonfinite-input", "runtime-product-overflow",
                                 "runtime-product-overflow-rows"):
                    self.assertEqual(response.get("error"), "invalid_argument")
                else:
                    check(case, response)
        underflow = baseline[[case.name for case in requests].index("underflow") + 1]
        self.assertTrue(any((value & 0x7F800000) == 0 and value != 0
                            for value in underflow["accumulator"]))

        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    flags = (f"--mxcsr={mode}", f"--status={status}")
                    self.assertEqual(execute(requests, flags, env=ROW_SERIAL), baseline)
                    self.assertEqual(execute(requests, flags, env=ROW_PARALLEL),
                                     baseline)


SUITES = {"parity": (ParityTests,), "environment": (EnvironmentTests,)}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0039 production BF16 grouped scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), required=True)
    parser.add_argument("--case", dest="selectors", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(test_case)
        for test_case in SUITES[arguments.suite]
    )
    if arguments.selectors:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(selector in test.id() for selector in arguments.selectors)
        )
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
