#!/usr/bin/env python3
"""P0038 production ATTENTION projection scalar acceptance.

The executor is compared with the accepted upper oracle
``ref.attention_projection._evaluate`` on the small private core shape. Only the
accepted fixture generator is reused from tests/core/test_attention_projection.py;
that suite is not collected here.

Entry points:
    python3 tests/core/test_attention_projection_scalar.py --exe <exe> --suite parity
    python3 tests/core/test_attention_projection_scalar.py --exe <exe> --suite wiring
    python3 tests/core/test_attention_projection_scalar.py --exe <exe> --suite contract
    python3 tests/core/test_attention_projection_scalar.py --exe <exe> --suite harness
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

import test_attention_projection as accepted  # noqa: E402
from ref import attention_projection as oracle  # noqa: E402
from test_fp8_compute import is_nan_bf16_bits  # noqa: E402

EXE = None
MARKER = "P0038_ATTENTION_PROJECTION_SCALAR_CASES"
SHAPE = (64, 64, 2, 64)
D, R, HEADS, L = SHAPE
QCOUNT = HEADS * L
ORDINARY_FIELDS = ("q", "kv")
TRACE_FIELDS = ("q", "kv", "q_a_codes", "q_a_scales", "q_a_bf16", "qr_bf16",
                "q_b_codes", "q_b_scales", "kv_codes", "kv_scales",
                "kv_projected_bf16")
WIDTHS = {"q": 4, "kv": 4, "q_a_codes": 2, "q_a_scales": 2, "q_a_bf16": 4,
          "qr_bf16": 4, "q_b_codes": 2, "q_b_scales": 2, "kv_codes": 2,
          "kv_scales": 2, "kv_projected_bf16": 4}


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    args: tuple
    trace: bool = False
    variant: str = "correct"
    shape: tuple = SHAPE

    def line(self):
        input_bits, wq_a, q_norm, wq_b, wkv, kv_norm = self.args
        sections = (input_bits, wq_a.w_codes, wq_a.scale_b, q_norm,
                    wq_b.w_codes, wq_b.scale_b, wkv.w_codes, wkv.scale_b,
                    kv_norm)
        head = (f"attention d={self.shape[0]} r={self.shape[1]} "
                f"heads={self.shape[2]} head_dim={self.shape[3]} "
                f"trace={int(self.trace)} variant={self.variant}")
        return head + " : " + " ; ".join(hexline(section) for section in sections)


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def parse(case, line):
    if line.startswith("err "):
        parts = line.split()
        if (len(parts) != 4 or parts[0] != "err" or parts[1] != "invalid_argument"
                or not re.fullmatch(r"changed=[01]", parts[2])
                or not re.fullmatch(r"formal=[01]", parts[3])):
            raise AssertionError(f"{case.name}: malformed error response {line!r}")
        return {"error": "invalid_argument", "changed": parts[2].split("=")[1],
                "formal": parts[3].split("=")[1]}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    fields = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        width = WIDTHS.get(name)
        if not separator or width is None or name in fields:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        fields[name] = tuple(int(token, 16) for token in tokens)
    expected = set(TRACE_FIELDS if case.trace else ORDINARY_FIELDS)
    if set(fields) != expected:
        raise AssertionError(f"{case.name}: fields differ: {set(fields) ^ expected}")
    if len(fields["q"]) != QCOUNT or len(fields["kv"]) != L:
        raise AssertionError(f"{case.name}: output shape mismatch")
    if case.trace:
        lengths = {"q_a_codes": D, "q_a_scales": D // 32, "q_a_bf16": R,
                   "qr_bf16": R, "q_b_codes": R, "q_b_scales": R // 32,
                   "kv_codes": D, "kv_scales": D // 32,
                   "kv_projected_bf16": L}
        for name, length in lengths.items():
            if len(fields[name]) != length:
                raise AssertionError(f"{case.name}: {name} length mismatch")
    return fields


def execute(cases, extra=(), exe=None):
    binary = Path(exe) if exe is not None else EXE
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(case.line() + "\n" for case in cases),
            text=True, capture_output=True, timeout=900)
    except OSError as error:
        raise AssertionError(f"cannot launch executor: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr.strip()[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def equal_bf16(actual, wanted):
    if is_nan_bf16_bits(wanted):
        return is_nan_bf16_bits(actual)
    return actual == wanted


def expected(case):
    result = oracle._evaluate(*case.args, observe=case.trace, shape=case.shape)
    if not case.trace:
        return {"q": tuple(result.q_bf16), "kv": tuple(result.kv_bf16)}
    output = result.output
    return {
        "q": tuple(output.q_bf16),
        "kv": tuple(output.kv_bf16),
        "q_a_codes": tuple(result.q_a_codes),
        "q_a_scales": tuple(result.q_a_scales),
        "q_a_bf16": tuple(result.q_a_bf16),
        "qr_bf16": tuple(result.qr_bf16),
        "q_b_codes": tuple(result.q_b_codes),
        "q_b_scales": tuple(result.q_b_scales),
        "kv_codes": tuple(result.kv_codes),
        "kv_scales": tuple(result.kv_scales),
        "kv_projected_bf16": tuple(result.kv_projected_bf16),
    }


def check(case, response):
    if response.get("error"):
        raise AssertionError(f"{case.name}: unexpected rejection {response}")
    wanted = expected(case)
    for name, values in wanted.items():
        actual = response[name]
        if len(actual) != len(values):
            raise AssertionError(f"{case.name}: {name} length mismatch")
        for index, (got, want) in enumerate(zip(actual, values)):
            if not equal_bf16(got, want):
                raise AssertionError(
                    f"{case.name}.{name}[{index}]: expected {want:#x}, got {got:#x}")


def identity_norm(args):
    input_bits, wq_a, q_norm, wq_b, wkv, kv_norm = args
    return (input_bits, wq_a, (0x3F80,) * len(q_norm), wq_b, wkv,
            (0x3F80,) * len(kv_norm))


_BASE = None


def base_args():
    global _BASE
    if _BASE is None:
        _BASE = accepted.fixture()
    return _BASE


def final_class_args():
    """Actual legal compositions that end in BF16 Inf and NaN classes."""
    args, stages = accepted.baseline()
    q_codes, _ = accepted.expected_quant(stages["qr_bf16"])
    positive = tuple(0x7E if code < 0x80 else 0xFE for code in q_codes)
    negative = tuple(0x7E if code >= 0x80 else 0xFE for code in q_codes)
    row_nan = positive[:32] + negative[32:]
    scales = (0xFE,) * ((QCOUNT // 32) * (R // 32))
    matrix_type = accepted.impl.FP8Matrix
    q_inf = matrix_type(QCOUNT, R, positive * QCOUNT, scales)
    q_nan = matrix_type(QCOUNT, R, row_nan * QCOUNT, scales)
    kv_inf = accepted.max_norm_fixture()
    return ((("q-inf", args[:3] + (q_inf,) + args[4:])),
            ("q-nan", args[:3] + (q_nan,) + args[4:]),
            ("kv-inf", kv_inf))


class ParityTests(unittest.TestCase):
    def test_fixture_is_nonidentity_multiband(self):
        args = base_args()
        input_bits, wq_a, q_norm, wq_b, wkv, kv_norm = args
        self.assertGreater(len(set(q_norm)), 1)
        self.assertGreater(len(set(kv_norm)), 1)
        for matrix_value in (wq_a, wq_b, wkv):
            self.assertGreater(len(set(matrix_value.scale_b)), 1)
        identity = identity_norm(args)
        actual = execute([Case("identity", identity, trace=True)])[0]
        wanted = expected(Case("base", args, trace=True))
        check(Case("identity", identity, trace=True), actual)
        self.assertNotEqual((actual["q"], actual["kv"]), (wanted["q"], wanted["kv"]))

    def test_ordinary_and_trace_match_the_upper_oracle_at_every_stage(self):
        cases = []
        for label, args in (("base", base_args()), ("identity", identity_norm(base_args()))):
            cases.extend((Case(label + ".ordinary", args),
                          Case(label + ".trace", args, trace=True)))
        for case, response in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                check(case, response)
                if case.trace:
                    trace = expected(case)
                    ordinary = expected(Case(case.name, case.args))
                    self.assertEqual((trace["q"], trace["kv"]),
                                     (ordinary["q"], ordinary["kv"]))
                    self.assertNotEqual(trace["qr_bf16"], trace["q_a_bf16"])
                    self.assertNotEqual(trace["kv_projected_bf16"], trace["kv"])
                    self.assertNotEqual(trace["q_b_codes"], trace["q_a_codes"])

    def test_finite_inf_and_nan_classes_are_bitwise_exact(self):
        cases = []
        labels = []
        for label, args in final_class_args():
            for trace in (False, True):
                cases.append(Case(f"{label}.{'trace' if trace else 'ordinary'}", args,
                                  trace=trace))
                labels.append((label, trace))
        for case, response, (label, trace) in zip(cases, execute(cases), labels):
            with self.subTest(case=case.name):
                check(case, response)
                wanted = expected(case)
                if label == "q-inf":
                    self.assertTrue(all(value == 0x7F80 for value in wanted["q"]))
                elif label == "q-nan":
                    self.assertTrue(all(is_nan_bf16_bits(value) for value in wanted["q"]))
                else:
                    self.assertTrue(any(value == 0x7F80 for value in wanted["kv"]))
                    self.assertFalse(any(is_nan_bf16_bits(value) for value in wanted["kv"]))


WIRING_FIELDS = {
    "skip-q-norm": "qr_bf16",
    "wrong-q-intermediate": "qr_bf16",
    "truncate-qr": "qr_bf16",
    "omit-q-a": "qr_bf16",
    "stale-requant": "q_b_codes",
    "skip-kv-norm": "kv",
    "wrong-kv-intermediate": "kv",
    "truncate-kv": "kv",
    "wrong-q-scale-band": "q",
    "wrong-q-weight-rows": "q",
    "wrong-kv-scale-band": "kv",
    "wrong-kv-weight-rows": "kv",
}


class WiringTests(unittest.TestCase):
    def test_faulty_real_wirings_differ_from_the_same_case_baseline(self):
        args = base_args()
        baseline_case = Case("baseline", args, trace=True)
        baseline = execute([baseline_case])[0]
        self.assertNotIn("error", baseline)
        check(baseline_case, baseline)
        cases = [Case(variant, args, trace=True, variant=variant)
                 for variant in WIRING_FIELDS]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(variant=case.variant):
                self.assertNotIn("error", response)
                field = WIRING_FIELDS[case.variant]
                self.assertNotEqual(response[field], baseline[field],
                                    f"{case.variant} did not change {field}")
                self.assertNotEqual((response["q"], response["kv"]),
                                    (baseline["q"], baseline["kv"]),
                                    f"{case.variant} did not change the output")


REJECT_VARIANTS = (
    "reject-short-q-norm",
    "reject-short-wq-b-codes",
    "reject-short-wkv-scales",
    "reject-short-input",
    "reject-nonfinite-input",
    "reject-nonfinite-kv-norm",
    "reject-late-code",
    "reject-late-scale",
    "reject-alias-output",
    "reject-capacity",
    "reject-cross-wq-a-rows",
)


class ContractTests(unittest.TestCase):
    def test_external_refusals_are_atomic_and_separate_from_wiring(self):
        args = base_args()
        cases = []
        for variant in REJECT_VARIANTS:
            for trace in (False, True):
                cases.append(Case(f"{variant}.{'trace' if trace else 'ordinary'}", args,
                                  trace=trace, variant=variant))
        for case, response in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertEqual(response["changed"], "0", response)
                self.assertEqual(response["formal"], "0", response)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke_raw(arguments, payload):
        return subprocess.run([str(EXE), *arguments], input=payload, text=True,
                              capture_output=True, timeout=900)

    def test_missing_executable_is_reported(self):
        case = Case("base", base_args())
        with self.assertRaises(AssertionError):
            execute([case], exe=Path("/nonexistent/df_attention_projection_exec"))

    def test_executor_faults_are_detected(self):
        case = Case("base", base_args())
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "overwide"):
            with self.subTest(fault=fault):
                with self.assertRaises(AssertionError):
                    response = execute([case], extra=[f"--fault={fault}"])[0]
                    check(case, response)

    def test_malformed_requests_fail_the_executor(self):
        case = Case("base", base_args())
        header, _, payload = case.line().partition(" : ")
        fields = payload.split(" ; ")
        lines = (
            "bogus " + header.removeprefix("attention ") + " : " + payload,
            "attention r=64 heads=2 head_dim=64 : " + payload,
            "attention d=64 d=64 r=64 heads=2 head_dim=64 : " + payload,
            "attention d=64 r=64 heads=2 head_dim=64 bogus=1 : " + payload,
            "attention d=64 r=64 heads=2 head_dim=64 variant=bogus : " + payload,
            "attention d=64 r=64 heads=2 head_dim=64 trace=0 : "
            + " ; ".join(fields[:8]),
            "attention d=64 r=64 heads=2 head_dim=64 trace=0 : "
            + " ; ".join([fields[0] + " 1"] + fields[1:]),
            "attention d=64 r=64 heads=2 head_dim=64 trace=0 : "
            + " ; ".join([fields[0] + " 10000"] + fields[1:]),
            "attention d=64 r=64 heads=2 head_dim=64 trace=0 : "
            + " ; ".join([fields[0].replace("3f81", "zzzz", 1)] + fields[1:]),
            "attention d=64 r=64 heads=2 head_dim=64 trace=0 : "
            + " ; ".join([fields[0] + " " + fields[0].split()[0]] + fields[1:]),
        )
        for line in lines:
            with self.subTest(line=line[:60]):
                process = self.invoke_raw((), line + "\n")
                self.assertNotEqual(process.returncode, 0, process.stdout)
                self.assertIn("attention_projection_exec:", process.stderr)


SUITES = {
    "parity": (ParityTests,),
    "wiring": (WiringTests,),
    "contract": (ContractTests,),
    "harness": (HarnessTests,),
    "all": (ParityTests, WiringTests, ContractTests, HarnessTests),
}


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
    parser = argparse.ArgumentParser(
        description="P0038 attention projection scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0038 skip control")
                raise RuntimeError("P0038 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        suite = gather_suite(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
