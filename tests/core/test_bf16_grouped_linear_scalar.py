#!/usr/bin/env python3
"""P0039 production BF16 grouped scalar acceptance.

Only this module is collected. Production ordinary/trace results are compared
bit-for-bit with ref.bf16_grouped_linear and the independent exact expectations
in bf16_grouped_expected; the accepted reference suite is not rerun.

Entry points:
    python3 tests/core/test_bf16_grouped_linear_scalar.py --exe <exe> --suite parity
    python3 tests/core/test_bf16_grouped_linear_scalar.py --exe <exe> --suite harness
"""

import argparse
import dataclasses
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


def execute(cases, extra=(), exe=None):
    binary = Path(exe) if exe is not None else EXE
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(case.line() + "\n" for case in cases),
            text=True,
            capture_output=True,
            timeout=900,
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
        for case, response in zip(requests, execute(requests)):
            with self.subTest(case=case.name):
                check(case, response)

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

    def test_parameter_and_runtime_rejections_are_not_numerical_matches(self):
        sample = cases()[0]
        invalid_input = dataclasses.replace(
            sample, name="nonfinite-input",
            inputs=sample.inputs[:-1] + (0x7F80,),
        )
        runtime = Case(
            "runtime-product-overflow", (0x4000,),
            matrix(1, 1, 1, ((0x7F7F,),)),
        )
        requests = []
        for case in (invalid_input, runtime):
            requests.extend((case, dataclasses.replace(case, trace=True)))
        for case, response in zip(requests, execute(requests)):
            with self.subTest(case=case.name, trace=case.trace):
                self.assertEqual(response.get("error"), "invalid_argument")
                self.assertEqual(response["formal"], "0")
                if case.name == "nonfinite-input":
                    self.assertEqual(response["changed"], "0")


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke_raw(arguments, payload):
        return subprocess.run(
            [str(EXE), *arguments], input=payload, text=True,
            capture_output=True, timeout=900,
        )

    def test_missing_executable_is_reported(self):
        with self.assertRaises(AssertionError):
            execute([cases()[0]], exe=Path("/nonexistent/df_bf16_grouped_linear_exec"))

    def test_bad_process_and_protocol_outputs_are_harness_failures(self):
        sample = cases()[0]
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "overwide"):
            with self.subTest(fault=fault):
                with self.assertRaises(AssertionError):
                    response = execute([sample], extra=[f"--fault={fault}"])[0]
                    check(sample, response)

    def test_malformed_requests_fail_before_numeric_comparison(self):
        sample = cases()[0]
        header, _, payload = sample.line().partition(" : ")
        sections = payload.split(" ; ")
        lines = (
            "bogus " + header.removeprefix("bf16_grouped ") + " : " + payload,
            header.replace(" g=2", "") + " : " + payload,
            header.replace(" g=2", " g=2 g=2") + " : " + payload,
            header + " bogus=1 : " + payload,
            header.replace("variant=correct", "variant=bogus") + " : " + payload,
            header + " : " + sections[0],
            header + " : " + sections[0] + " 1 ; " + sections[1],
            header + " : " + sections[0] + " 10000 ; " + sections[1],
            header + " : " + sections[0].replace("3f80", "zzzz", 1)
            + " ; " + sections[1],
        )
        for line in lines:
            with self.subTest(line=line[:70]):
                process = self.invoke_raw((), line + "\n")
                self.assertNotEqual(process.returncode, 0, process.stdout)
                self.assertIn("bf16_grouped_linear_exec:", process.stderr)


SUITES = {"parity": (ParityTests,), "harness": (HarnessTests,)}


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
