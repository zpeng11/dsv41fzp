#!/usr/bin/env python3
"""P0048 production FP4 activation-quantization scalar acceptance.

The dedicated executor is compared with the accepted ``ref.fp4_act_quant`` plain
and trace entry points. Reconstruction expectations come only from the accepted
``ref.dequant`` BF16 entry points; this module never imports or reruns the older
P0048 reference suites.

Entry points:
    python3 tests/quant/test_fp4_act_quant_scalar.py --exe <df_fp4_act_quant_exec> --suite parity
    python3 tests/quant/test_fp4_act_quant_scalar.py --exe <df_fp4_act_quant_exec> --suite harness
"""

import argparse
import dataclasses
import os
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ref import fp4_act_quant as reference  # noqa: E402
from ref.dequant import Tensor, dequantize_index_k, dequantize_main_kv  # noqa: E402

EXE = None
ASAN_PRELOAD = None
FILL8 = 0xA5
FILL16 = 0xA5A5
GROUP = {"main_kv": 16, "index_qk": 32}
UPPER = {"main_kv": 0x4528, "index_qk": 0x7F7F}
DECODER = {"main_kv": dequantize_main_kv, "index_qk": dequantize_index_k}
OPS = {
    (False, False): "fp4_act_quant",
    (True, False): "fp4_act_quant_trace",
    (False, True): "fp4_act_quant_reconstruct",
    (True, True): "fp4_act_quant_trace_reconstruct",
}
FIELDS = {
    "packed": 2,
    "scales": 2,
    "amax_bits": 8,
    "bounded_amax_bits": 8,
    "scale_input_bits": 8,
    "quotient_bits": 8,
    "clamped_bits": 8,
    "out": 4,
}
TRACE_FIELDS = ("amax_bits", "bounded_amax_bits", "scale_input_bits",
                "quotient_bits", "clamped_bits")

# Stable interface for the production-variant sensitivity driver: import Case,
# execute, check, NumericMismatch and run the parity suite. Numeric disagreement
# raises NumericMismatch; protocol, process and harness faults raise other errors.
NUMERIC_TEST_IDS = (
    "ParityTests.test_all_legal_amax_and_signed_endpoints",
    "ParityTests.test_all_generated_scales_reconstruct",
    "ParityTests.test_multiple_unequal_groups_and_packing",
    "ParityTests.test_midpoints_zeros_subnormals_and_overflow",
    "ParityTests.test_all_legal_codes_against_large_anchor",
    "ParityTests.test_ordinary_and_trace_agree",
    "ParityTests.test_capacity_tails_and_reconstruction",
    "RejectionTests.test_main_domain_nonfinite_and_shape_rejections",
    "RejectionTests.test_accepted_boundaries",
)


class NumericMismatch(AssertionError):
    """Production output differs numerically from the accepted reference."""


class ProtocolMismatch(AssertionError):
    """The executor response, process, or request protocol is unusable."""


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    profile: str
    values: tuple
    trace: bool = False
    reconstruct: bool = False
    packed_cap: int = None
    scale_cap: int = None
    trace_cap: tuple = None
    out_cap: int = None
    expect_error: bool = False

    @property
    def k(self):
        return len(self.values)

    @property
    def group(self):
        return GROUP[self.profile]

    @property
    def packed_length(self):
        return self.k // 2

    @property
    def scale_length(self):
        return self.k // self.group

    @property
    def expected_packed_cap(self):
        return self.packed_length if self.packed_cap is None else self.packed_cap

    @property
    def expected_scale_cap(self):
        return self.scale_length if self.scale_cap is None else self.scale_cap

    @property
    def expected_trace_cap(self):
        if self.trace_cap is not None:
            return self.trace_cap
        groups = self.scale_length
        return (groups, groups, groups, self.k, self.k)

    @property
    def expected_out_cap(self):
        return self.k if self.out_cap is None else self.out_cap

    def line(self):
        head = [f"op={OPS[(self.trace, self.reconstruct)]}",
                f"profile={self.profile}", f"k={self.k}"]
        if self.packed_cap is not None:
            head.append(f"packed_cap={self.packed_cap}")
        if self.scale_cap is not None:
            head.append(f"scale_cap={self.scale_cap}")
        if self.trace_cap is not None:
            head.append("trace_cap={},{},{},{},{}".format(*self.trace_cap))
        if self.out_cap is not None:
            head.append(f"out_cap={self.out_cap}")
        payload = " ".join(f"{value:04x}" for value in self.values)
        return " ".join(head) + " : " + payload


def group_pattern(anchor, group):
    return [anchor, anchor | 0x8000] + [0, 0x8000] * ((group - 2) // 2)


def batches(profile, per_line=256):
    """One group per legal BF16 amplitude, batched to keep requests linear."""
    group = GROUP[profile]
    for start in range(0, UPPER[profile] + 1, per_line):
        amplitudes = range(start, min(start + per_line, UPPER[profile] + 1))
        values = []
        for amplitude in amplitudes:
            values.extend(group_pattern(amplitude, group))
        yield tuple(amplitudes), tuple(values)


@lru_cache(maxsize=None)
def representatives(profile):
    """First legal amplitude that generates each scale code, by accepted ref."""
    representatives = {}
    for amplitudes, values in batches(profile):
        scales = reference.fp4_act_quant(values, profile)[1]
        for amplitude, code in zip(amplitudes, scales):
            representatives.setdefault(code, amplitude)
    return tuple(sorted(representatives.items()))


def expected(case):
    if case.trace:
        trace = reference.trace_fp4_act_quant(case.values, case.profile)
        plain = (trace.packed, trace.scales)
        fields = {name: getattr(trace, name) for name in TRACE_FIELDS}
    else:
        plain = reference.fp4_act_quant(case.values, case.profile)
        fields = {}
    fields["packed"], fields["scales"] = plain
    if case.reconstruct:
        data = Tensor(plain[0], (case.packed_length,))
        scales = Tensor(plain[1], (case.scale_length,))
        fields["out"] = DECODER[case.profile](data, scales, output="bf16").data
    return fields


def parse(case, line):
    if line.startswith("err "):
        parts = line.split()
        if len(parts) != 3 or parts[0] != "err" or parts[1] != "invalid_argument" or \
                parts[2] not in ("changed=0", "changed=1"):
            raise ProtocolMismatch(f"{case.name}: malformed error response {line!r}")
        return {"error": parts[2]}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise ProtocolMismatch(f"{case.name}: malformed response {line!r}")
    fields = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        if not separator or name in fields:
            raise ProtocolMismatch(f"{case.name}: malformed field {segment!r}")
        if name == "input":
            if payload not in ("unchanged", "changed"):
                raise ProtocolMismatch(f"{case.name}: malformed input state {payload!r}")
            fields[name] = payload
            continue
        width = FIELDS.get(name)
        if width is None:
            raise ProtocolMismatch(f"{case.name}: unknown field {name!r}")
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise ProtocolMismatch(f"{case.name}: malformed {name} encoding")
        fields[name] = tuple(int(token, 16) for token in tokens)
    wanted = {"packed", "scales", "input"}
    if case.trace:
        wanted |= set(TRACE_FIELDS)
    if case.reconstruct:
        wanted.add("out")
    if set(fields) != wanted:
        raise ProtocolMismatch(f"{case.name}: fields differ: {set(fields) ^ wanted}")
    return fields


def executor_environment():
    environment = os.environ.copy()
    if ASAN_PRELOAD is not None:
        environment['LD_PRELOAD'] = str(ASAN_PRELOAD)
    return environment


def execute(cases, extra=(), timeout=900):
    if EXE is None:
        raise ProtocolMismatch("no executor configured")
    try:
        process = subprocess.run([str(EXE), *extra],
                                 input="".join(case.line() + "\n" for case in cases),
                                 text=True, capture_output=True, timeout=timeout,
                                 env=executor_environment())
    except OSError as error:
        raise ProtocolMismatch(f"cannot launch executor: {error}") from error
    if process.returncode or process.stderr:
        raise ProtocolMismatch(
            f"executor failed {process.returncode}: {process.stderr.strip()[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise ProtocolMismatch(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def check(case, response):
    if case.expect_error:
        if response.get("error") is None:
            raise NumericMismatch(f"{case.name}: expected a library rejection")
        if response["error"] != "changed=0":
            raise NumericMismatch(f"{case.name}: rejection mutated an output")
        return
    if response.get("error") is not None:
        raise ProtocolMismatch(f"{case.name}: unexpected rejection")
    if response["input"] != "unchanged":
        raise NumericMismatch(f"{case.name}: input was modified")
    wanted = expected(case)
    caps = {
        "packed": case.expected_packed_cap,
        "scales": case.expected_scale_cap,
        "out": case.expected_out_cap,
    }
    trace_caps = dict(zip(TRACE_FIELDS, case.expected_trace_cap))
    for name, values in wanted.items():
        got = response[name]
        capacity = trace_caps[name] if name in trace_caps else caps[name]
        if len(got) != capacity:
            raise ProtocolMismatch(
                f"{case.name}.{name}: response length {len(got)} != {capacity}")
        for index, value in enumerate(values):
            if got[index] != value:
                raise NumericMismatch(
                    f"{case.name}.{name}[{index}]: expected {value:#x}, got {got[index]:#x}")
        if name in trace_caps:
            fill = 0xFFFFFFFF
        elif name == "out":
            fill = FILL16
        else:
            fill = FILL8
        if any(value != fill for value in got[len(values):]):
            raise NumericMismatch(f"{case.name}.{name}: wrote past the result prefix")


def run_cases(test, cases):
    responses = execute(cases)
    for case, response in zip(cases, responses):
        with test.subTest(case=case.name):
            check(case, response)


class ParityTests(unittest.TestCase):
    def test_all_legal_amax_and_signed_endpoints(self):
        """Every legal BF16 amplitude determines its group scale and both signs."""
        for profile in GROUP:
            cases = []
            for amplitudes, values in batches(profile):
                cases.append(Case(
                    f"{profile}.amax.{amplitudes[0]:04x}-{amplitudes[-1]:04x}",
                    profile, values, trace=True))
            run_cases(self, cases)
            got = {code for code, _ in representatives(profile)}
            limit = 0x7F if profile == "main_kv" else 0xFE
            self.assertEqual(got, set(range(1, limit)))

    def test_all_generated_scales_reconstruct(self):
        """Representative anchors and signed endpoints for every generated scale."""
        for profile in GROUP:
            group = GROUP[profile]
            values = []
            for _, amplitude in representatives(profile):
                half = amplitude >> 1
                small = 1 if amplitude else 0
                values.extend([amplitude, amplitude | 0x8000, half, half | 0x8000,
                               small, small | 0x8000, 0, 0x8000])
                values.extend([0] * (group - 8))
            case = Case(f"{profile}.reconstruct.scales", profile, tuple(values),
                        trace=True, reconstruct=True)
            run_cases(self, [case])

    def test_multiple_unequal_groups_and_packing(self):
        """Groups with different anchors must keep independent scales and order."""
        for profile in GROUP:
            group = GROUP[profile]
            anchors = (0x3C41, 0x3F80, 0x40C0, 0x4528 if profile == "main_kv" else 0x7F60)
            values = []
            for index, anchor in enumerate(anchors):
                pattern = [anchor, anchor | 0x8000, 1, 0x8001, 0x0000, 0x8000]
                pattern.extend([(index + 1) & 0x7FFF] * (group - len(pattern)))
                values.extend(pattern)
            case = Case(f"{profile}.groups", profile, tuple(values),
                        trace=True, reconstruct=True)
            run_cases(self, [case])

    def test_midpoints_zeros_subnormals_and_overflow(self):
        midpoints = (0x3E80, 0x3F40, 0x3FA0, 0x3FE0, 0x4020, 0x4060, 0x40A0)
        for profile in GROUP:
            group = GROUP[profile]
            anchor = 0x40C0
            values = []
            for midpoint in midpoints:
                part = [anchor, midpoint - 1, midpoint, midpoint + 1,
                        (midpoint - 1) | 0x8000, midpoint | 0x8000,
                        (midpoint + 1) | 0x8000]
                part.extend([0] * (group - len(part)))
                values.extend(part)
            run_cases(self, [Case(f"{profile}.midpoints", profile, tuple(values),
                                  trace=True, reconstruct=True)])

            zeros = [0, 0x8000, 1, 0x8001, 0x007F, 0x807F, 0x0002, 0x8002]
            zeros.extend([0] * (group - len(zeros)))
            run_cases(self, [Case(f"{profile}.zeros", profile, tuple(zeros),
                                  trace=True, reconstruct=True)])

        for amplitude in (0x7F5F, 0x7F60, 0x7F7F):
            values = [amplitude, amplitude | 0x8000] + [0] * 30
            run_cases(self, [Case(f"index_qk.inf.{amplitude:04x}", "index_qk",
                                  tuple(values), reconstruct=True)])
        run_cases(self, [Case("main_kv.max.reconstruct", "main_kv",
                              tuple(group_pattern(0x4528, 16)), reconstruct=True)])

    def test_all_legal_codes_against_large_anchor(self):
        """Every legal BF16 code as a non-anchor member of a maximum-scale group."""
        for profile in GROUP:
            group = GROUP[profile]
            anchor = UPPER[profile]
            members = [sign | magnitude for sign in (0, 0x8000)
                       for magnitude in range(anchor + 1)]
            cases = []
            stride = group - 1
            for start in range(0, len(members), stride * 128):
                chunk = members[start:start + stride * 128]
                values = []
                for offset in range(0, len(chunk), stride):
                    part = chunk[offset:offset + stride]
                    values.append(anchor)
                    values.extend(part)
                    values.extend([0] * (stride - len(part)))
                cases.append(Case(
                    f"{profile}.codes.{start // stride:04d}", profile,
                    tuple(values), trace=True))
            run_cases(self, cases)

    def test_ordinary_and_trace_agree(self):
        cases = []
        for profile in GROUP:
            group = GROUP[profile]
            values = [0x40C0, 0x3E80, 0x8000, 0x0001, 0x8001]
            values.extend([(index * 0x0401) & UPPER[profile] for index in range(group - 5)])
            cases.append(Case(f"{profile}.plain", profile, tuple(values)))
            cases.append(Case(f"{profile}.traced", profile, tuple(values), trace=True))
            cases.append(Case(f"{profile}.plain-tail", profile, tuple(values),
                              packed_cap=len(values) // 2 + 3,
                              scale_cap=len(values) // group + 2))
            cases.append(Case(f"{profile}.trace-tail", profile, tuple(values), trace=True,
                              packed_cap=len(values) // 2 + 3,
                              scale_cap=len(values) // group + 2))
        run_cases(self, cases)

    def test_capacity_tails_and_reconstruction(self):
        for profile in GROUP:
            group = GROUP[profile]
            values = group_pattern(0x3F80, group) * 2
            case = Case(f"{profile}.all-tails", profile, tuple(values),
                        trace=True, reconstruct=True,
                        packed_cap=len(values) // 2 + 3,
                        scale_cap=len(values) // group + 2,
                        out_cap=len(values) + 3)
            run_cases(self, [case])


class RejectionTests(unittest.TestCase):
    def test_main_domain_nonfinite_and_shape_rejections(self):
        clauses = []
        for amplitude in (0x4529, 0x7F7F, 0xC529, 0x7F80, 0x7FFF, 0xFF80, 0xFFFF):
            values = [amplitude] + [0] * 15
            clauses.append(Case(f"main_kv.reject.{amplitude:04x}", "main_kv",
                                tuple(values), expect_error=True))
        for amplitude in (0x7F80, 0x7FFF, 0xFF80, 0xFFFF):
            values = [amplitude] + [0] * 31
            clauses.append(Case(f"index_qk.reject.{amplitude:04x}", "index_qk",
                                tuple(values), expect_error=True))
        clauses.append(Case("main_kv.reject.empty", "main_kv", (), expect_error=True))
        clauses.append(Case("index_qk.reject.empty", "index_qk", (), expect_error=True))
        clauses.append(Case("main_kv.reject.length", "main_kv", (0,) * 15,
                            expect_error=True))
        clauses.append(Case("index_qk.reject.length", "index_qk", (0,) * 31,
                            expect_error=True))
        clauses.append(Case("main_kv.reject.packed-cap", "main_kv", (0,) * 16,
                            packed_cap=7, expect_error=True))
        clauses.append(Case("main_kv.reject.scale-cap", "main_kv", (0,) * 16,
                            scale_cap=0, expect_error=True))
        clauses.append(Case("index_qk.reject.trace-cap", "index_qk", (0,) * 32,
                            trace=True, trace_cap=(1, 1, 1, 31, 32),
                            expect_error=True))
        clauses.append(Case("main_kv.reject.trace-cap-long", "main_kv", (0,) * 16,
                            trace=True, trace_cap=(2, 1, 1, 16, 16),
                            expect_error=True))
        clauses.append(Case("index_qk.reject.trace-cap-long", "index_qk", (0,) * 32,
                            trace=True, trace_cap=(1, 1, 1, 32, 33),
                            expect_error=True))
        run_cases(self, clauses)

    def test_accepted_boundaries(self):
        run_cases(self, [
            Case("main_kv.max", "main_kv", tuple(group_pattern(0x4528, 16)),
                 trace=True, reconstruct=True),
            Case("main_kv.min-nonzero", "main_kv",
                 tuple([1, 0x8001] + [0] * 14), reconstruct=True),
            Case("index_qk.max", "index_qk", tuple(group_pattern(0x7F7F, 32)),
                 trace=True, reconstruct=True),
        ])


class HarnessTests(unittest.TestCase):
    def test_executor_faults_are_detected(self):
        case = Case("harness.sample", "main_kv", tuple(group_pattern(0x40C0, 16)),
                    trace=True, reconstruct=True)
        for fault in ("crash", "exit", "garbage", "mismatch", "drop"):
            with self.subTest(fault=fault):
                with self.assertRaises(AssertionError):
                    response = execute([case], extra=[f"--fault={fault}"])[0]
                    check(case, response)

    def test_malformed_requests_fail_the_executor(self):
        payload = " ".join(["0000"] * 16)
        lines = (
            f"bogus profile=main_kv k=16 : {payload}",
            f"fp4_act_quant profile=main_kv k=16 : {payload}",
            f"op=fp4_act_quant k=16 : {payload}",
            f"op=fp4_act_quant profile=main_kv : {payload}",
            f"op=fp4_act_quant profile=MAIN_KV k=16 : {payload}",
            f"op=fp4_act_quant profile=main_kv k=16 k=16 : {payload}",
            f"op=fp4_act_quant profile=main_kv k=16 extra=1 : {payload}",
            f"op=fp4_act_quant profile=main_kv k=16 : {' '.join(['0000'] * 15)}",
            f"op=fp4_act_quant profile=main_kv k=16 : {payload} ; {payload}",
            f"op=fp4_act_quant profile=main_kv k=16 : {' '.join(['0000'] * 15)} 10000",
            f"op=fp4_act_quant profile=main_kv k=16 : {' '.join(['0000'] * 15)} 00000",
            f"op=fp4_act_quant profile=main_kv k=16 : {' '.join(['0000'] * 15)} 0x10",
            f"op=fp4_act_quant profile=main_kv k=16 trace_cap=1,1,1,16,16 : {payload}",
            f"op=fp4_act_quant profile=main_kv k=16 out_cap=16 : {payload}",
            f"op=fp4_act_quant_trace profile=main_kv k=16 trace_cap=1,1,1,16 : {payload}",
            f"op=fp4_act_quant profile=main_kv k=16 {payload}",
        )
        for line in lines:
            with self.subTest(line=line[:48]):
                process = subprocess.run([str(EXE)], input=line + "\n",
                                         text=True, capture_output=True, timeout=60,
                                         env=executor_environment())
                if process.returncode == 0:
                    raise AssertionError(f"malformed request was accepted: {line!r}")

    def test_library_rejection_is_not_a_protocol_fault(self):
        line = Case("harness.reject", "main_kv", (0x4529,) + (0,) * 15).line()
        process = subprocess.run([str(EXE)], input=line + "\n",
                                 text=True, capture_output=True, timeout=60,
                                 env=executor_environment())
        if process.returncode != 0 or process.stderr:
            raise AssertionError(
                f"valid request with an out-of-domain value failed: {process.stderr!r}")
        if process.stdout.strip() != "err invalid_argument changed=0":
            raise AssertionError(f"unexpected rejection response {process.stdout!r}")

    def test_batches_many_requests_per_process(self):
        cases = [Case(f"batch.{index}", "main_kv",
                      tuple(group_pattern(0x3C00 + index, 16)))
                 for index in range(8)]
        run_cases(self, cases)


class Probe(unittest.TestCase):
    mode = None

    def test_probe(self):
        if self.mode == "error":
            raise RuntimeError("P0048 intentional driver error")
        self.skipTest("P0048 intentional driver skip")


class DriverTests(unittest.TestCase):
    def test_error_skip_and_no_match_fail_closed(self):
        if EXE is None:
            raise ProtocolMismatch("driver probes need the configured executor")
        for mode, expected_code in (("error", 1), ("skip", 1), ("no-match", 2)):
            selector = (["--case", "P0048-no-such-case"] if mode == "no-match"
                        else ["--driver-probe", mode])
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--exe", str(EXE), *selector]
            process = subprocess.run(command, cwd="/tmp", text=True,
                                     capture_output=True, timeout=60)
            if process.returncode != expected_code:
                raise AssertionError(
                    f"{mode}: exit {process.returncode}, expected {expected_code}: "
                    f"{process.stdout[-1000:]} {process.stderr[-1000:]}")
            if mode == "no-match" and "no tests selected" not in process.stderr:
                raise AssertionError(
                    f"no-match exited {expected_code} for another reason: "
                    f"{process.stderr[-1000:]}")


SUITES = {
    "parity": (ParityTests, RejectionTests),
    "harness": (HarnessTests, DriverTests),
    "all": (ParityTests, RejectionTests, HarnessTests, DriverTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def gather_suite(arguments):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(case) for case in SUITES[arguments.suite])
    selectors = []
    for selector in arguments.cases:
        selectors.extend(NUMERIC_TEST_IDS if selector == "numeric" else (selector,))
    if selectors:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(selector in test.id() for selector in selectors))
    return suite


def main(argv=None):
    global EXE, ASAN_PRELOAD
    parser = argparse.ArgumentParser(description="P0048 FP4 activation quantization acceptance")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--asan-preload", type=Path, help="preload only in C++ executor children")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
    parser.add_argument("--driver-probe", choices=("error", "skip", "no-match"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    ASAN_PRELOAD = arguments.asan_preload.resolve() if arguments.asan_preload else None
    if ASAN_PRELOAD is not None and not ASAN_PRELOAD.is_file():
        parser.error("--asan-preload must name a file")
    if arguments.driver_probe:
        if arguments.driver_probe == "no-match":
            return 2
        Probe.mode = arguments.driver_probe
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Probe)
    else:
        if arguments.exe is None:
            parser.error("--exe is required")
        EXE = arguments.exe
        suite = gather_suite(arguments)
    count = suite.countTestCases()
    print(f"P0048_FP4_ACT_QUANT_CASES {count}", flush=True)
    if count == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
