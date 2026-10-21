#!/usr/bin/env python3
"""P0039 production attention-output-projection scalar acceptance."""

import argparse
import dataclasses
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "core"), str(ROOT / "tests" / "quant")]

import test_attention_output_projection as accepted  # noqa: E402
from ref import attention_output_projection as oracle  # noqa: E402
from test_fp8_compute import is_nan_bf16_bits  # noqa: E402

EXE = None
MARKER = "P0039_ATTENTION_OUTPUT_PROJECTION_SCALAR_CASES"
SHAPE = accepted.SHAPE
A, L, G, N, D = SHAPE
K = A * L // G
M = G * N
FIELDS = ("out", "wo_a_accumulator_bits", "wo_a_bf16", "wo_b_codes", "wo_b_scales")
WIDTHS = {"out": 4, "wo_a_accumulator_bits": 8, "wo_a_bf16": 4,
          "wo_b_codes": 2, "wo_b_scales": 2}


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    args: tuple
    trace: bool = False
    variant: str = "correct"
    shape: tuple = SHAPE

    def line(self):
        input_bf16, wo_a, wo_b = self.args
        heads, head_dim, groups, rank, hidden = self.shape
        width = heads * head_dim // groups
        sections = (input_bf16, wo_a.weight_bf16, wo_b.w_codes, wo_b.scale_b)
        head = (f"output_projection d={hidden} g={groups} n={rank} k={width} "
                f"trace={int(self.trace)} variant={self.variant}")
        return head + " : " + " ; ".join(hexline(values) for values in sections)


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def parse(case, line):
    if line.startswith("err "):
        parts = line.split()
        if (len(parts) != 4 or parts[0] != "err"
                or parts[1] not in ("invalid_argument", "runtime_error")
                or not re.fullmatch(r"changed=[01]", parts[2])
                or not re.fullmatch(r"formal=[01]", parts[3])):
            raise AssertionError(f"{case.name}: malformed error {line!r}")
        return {"error": parts[1], "changed": parts[2][-1], "formal": parts[3][-1]}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    values = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        width = WIDTHS.get(name)
        if not separator or width is None or name in values:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values[name] = tuple(int(token, 16) for token in tokens)
    expected = set(FIELDS if case.trace else ("out",))
    if set(values) != expected:
        raise AssertionError(f"{case.name}: fields differ {set(values) ^ expected}")
    lengths = {"out": case.shape[4], "wo_a_accumulator_bits": case.shape[2] * case.shape[3],
               "wo_a_bf16": case.shape[2] * case.shape[3],
               "wo_b_codes": case.shape[2] * case.shape[3],
               "wo_b_scales": case.shape[2] * case.shape[3] // 32}
    for name, payload in values.items():
        if len(payload) != lengths[name]:
            raise AssertionError(f"{case.name}: {name} length mismatch")
    return values


def execute(cases, extra=(), exe=None):
    binary = Path(exe) if exe is not None else EXE
    try:
        process = subprocess.run([str(binary), *extra],
                                 input="".join(case.line() + "\n" for case in cases),
                                 text=True, capture_output=True, timeout=900)
    except OSError as error:
        raise AssertionError(f"cannot launch executor: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def expected(case):
    result = oracle._evaluate(*case.args, observe=case.trace, shape=case.shape)
    if not case.trace:
        return {"out": tuple(result)}
    return {"out": tuple(result.output_bf16),
            "wo_a_accumulator_bits": tuple(result.wo_a_accumulator_bits),
            "wo_a_bf16": tuple(result.wo_a_bf16),
            "wo_b_codes": tuple(result.wo_b_codes),
            "wo_b_scales": tuple(result.wo_b_scales)}


def check(case, response):
    if "error" in response:
        raise AssertionError(f"{case.name}: unexpected rejection {response}")
    wanted = expected(case)
    for name, expected_values in wanted.items():
        for index, (actual, target) in enumerate(zip(response[name], expected_values)):
            if name == "out" and is_nan_bf16_bits(target):
                equal = is_nan_bf16_bits(actual)
            else:
                equal = actual == target
            if not equal:
                raise AssertionError(
                    f"{case.name}.{name}[{index}]: expected {target:#x}, got {actual:#x}")


_BASE = None


def base_args():
    global _BASE
    if _BASE is None:
        _BASE = accepted.fixture()
    return _BASE


def final_args(kind):
    input_bf16 = (0x3F80,) * (G * K)
    wo_a = accepted.RuntimeBoundaryTests.identity_grouped()
    wo_b = accepted.RuntimeBoundaryTests.final_matrix(kind)
    return input_bf16, wo_a, wo_b


class ParityTests(unittest.TestCase):
    def test_real_small_shape_matches_upper_oracle_at_every_boundary(self):
        cases = [Case("ordinary", base_args()), Case("trace", base_args(), trace=True)]
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check(case, response)
        self.assertEqual(responses[0]["out"], responses[1]["out"])
        self.assertNotEqual(responses[1]["wo_a_bf16"][:N],
                            responses[1]["wo_a_bf16"][N:])
        self.assertGreater(len(set(responses[1]["wo_b_scales"])), 1)

    def test_final_inf_and_nan_classes_match(self):
        cases = [Case(f"{kind}.{trace}", final_args(kind), trace=trace)
                 for kind in ("inf", "nan") for trace in (False, True)]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                check(case, response)
                if case.name.startswith("inf"):
                    self.assertEqual(response["out"], (0x7F80,) * D)
                else:
                    self.assertTrue(all(is_nan_bf16_bits(value) for value in response["out"]))


WIRING_FIELDS = {
    "wrong-group": "wo_a_bf16",
    "wrong-row": "wo_a_bf16",
    "wrong-k": "wo_a_accumulator_bits",
    "wrong-scale": "out",
    "wrong-middle": "wo_b_codes",
    "skip-bf16": "wo_b_codes",
    "skip-quant": "out",
}


class WiringTests(unittest.TestCase):
    def test_completing_faulty_wirings_have_stage_and_output_differences(self):
        baseline_case = Case("baseline", base_args(), trace=True)
        baseline = execute([baseline_case])[0]
        check(baseline_case, baseline)
        cases = [Case(variant, base_args(), trace=True, variant=variant)
                 for variant in WIRING_FIELDS]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(variant=case.variant):
                self.assertNotIn("error", response)
                self.assertNotEqual(response[WIRING_FIELDS[case.variant]],
                                    baseline[WIRING_FIELDS[case.variant]])
                self.assertNotEqual(response["out"], baseline["out"])
                if case.variant == "skip-bf16":
                    expected_codes = accepted.WiringSensitivityTests.quantize_fp32_without_bf16(
                        baseline["wo_a_accumulator_bits"])
                    self.assertEqual((response["wo_b_codes"], response["wo_b_scales"]),
                                     expected_codes)
                    expected_output = accepted.expected_linear_codes(
                        *expected_codes, base_args()[2])
                    self.assertEqual(response["out"], expected_output)


REJECT_VARIANTS = (
    "reject-short-input", "reject-short-wo-a", "reject-short-wo-b-code",
    "reject-short-wo-b-scale", "reject-late-wo-a", "reject-late-code",
    "reject-late-scale", "reject-capacity", "reject-alias-output",
)


class ContractTests(unittest.TestCase):
    def test_external_refusals_are_atomic(self):
        cases = [Case(f"{variant}.{trace}", base_args(), trace=trace, variant=variant)
                 for variant in REJECT_VARIANTS for trace in (False, True)]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertEqual(response["changed"], "0", response)
                self.assertEqual(response["formal"], "0", response)


class HarnessTests(unittest.TestCase):
    def test_missing_executable_and_executor_faults_are_detected(self):
        case = Case("base", base_args())
        with self.assertRaises(AssertionError):
            execute([case], exe=Path("/nonexistent/df_attention_output_projection_exec"))
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "overwide"):
            with self.subTest(fault=fault):
                with self.assertRaises(AssertionError):
                    response = execute([case], extra=[f"--fault={fault}"])[0]
                    check(case, response)

    def test_malformed_requests_fail(self):
        case = Case("base", base_args())
        header, _, payload = case.line().partition(" : ")
        sections = payload.split(" ; ")
        lines = (
            "bogus " + header.removeprefix("output_projection ") + " : " + payload,
            "output_projection g=2 n=32 k=64 : " + payload,
            "output_projection d=64 d=64 g=2 n=32 k=64 : " + payload,
            "output_projection d=64 g=2 n=32 k=64 bogus=1 : " + payload,
            "output_projection d=64 g=2 n=32 k=64 variant=bogus : " + payload,
            "output_projection d=64 g=2 n=32 k=64 : " + " ; ".join(sections[:3]),
            "output_projection d=64 g=2 n=32 k=64 : "
            + " ; ".join([sections[0] + " 10000"] + sections[1:]),
        )
        for line in lines:
            process = subprocess.run([str(EXE)], input=line + "\n", text=True,
                                     capture_output=True, timeout=900)
            self.assertNotEqual(process.returncode, 0, line)
            self.assertIn("attention_output_projection_exec:", process.stderr)


SUITES = {"parity": (ParityTests,), "wiring": (WiringTests,),
          "contract": (ContractTests,), "harness": (HarnessTests,),
          "all": (ParityTests, WiringTests, ContractTests, HarnessTests)}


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
    if arguments.cases:
        suite = unittest.TestSuite(test for test in iter_tests(suite)
                                   if any(text in test.id() for text in arguments.cases))
    return suite


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description="P0039 output projection scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0039 skip control")
                raise RuntimeError("P0039 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
