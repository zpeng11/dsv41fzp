#!/usr/bin/env python3
"""P0045 production Engram-consumption parity through the versioned executor.

Correct expectations come only from the reviewed ``ref/engram.py``
``_evaluate(..., observe=True)`` at the fixed private SAME-core shape
H=4, D=32, C=3, J=32, T=384006168.  The fixture generator is reused from the
accepted ``tests/attn/test_engram.py``; that suite is not collected here.  One
cached oracle run per profile feeds ordinary, trace and every repeated
``--exe``.

Entry points:
    python3 tests/attn/test_engram_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_engram_scalar.py --exe <path> --suite contract
    python3 tests/attn/test_engram_scalar.py --exe <path> --suite harness
    python3 tests/attn/test_engram_scalar.py --exe <a> --exe <b> --suite all
"""

import argparse
import contextlib
import dataclasses
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import test_engram as accepted  # noqa: E402
from ref import engram as impl  # noqa: E402

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
VERSION = "engram-v1"
MARKER = "P0045_ENGRAM_SCALAR_CASES"
MODEL_T = impl._MODEL.t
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
    variant: str = "correct"
    budget: int = 12288
    profile: str = ""

    def line(self):
        head = (f"{VERSION} op=evaluate shape=h{H}d{D}c{C}j{J} "
                f"trace={int(self.trace)} variant={self.variant} "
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
        if (len(parts) != 5 or parts[:2] != [VERSION, "err"]
                or parts[2] not in ERROR_KINDS
                or not re.fullmatch(r"workspace=[01]", parts[3])
                or not re.fullmatch(r"formal=[01]", parts[4])):
            raise AssertionError(f"{case.name}: malformed error response {line!r}")
        return {"error": parts[2], "workspace": int(parts[3][-1]),
                "formal": int(parts[4][-1])}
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


def response_equal(first, second):
    if set(first) != set(second):
        return False
    return all(value == second[name] for name, value in first.items())


def launch_env(binary):
    """Add the sanitizer runtime only to explicitly marked executables."""
    if ASAN_PRELOAD is None or Path(binary).resolve() not in ASAN_EXES:
        return None
    environment = dict(os.environ)
    inherited = environment.get("LD_PRELOAD")
    environment["LD_PRELOAD"] = (
        str(ASAN_PRELOAD) + (":" + inherited if inherited else ""))
    environment.setdefault("ASAN_OPTIONS", "detect_leaks=1")
    environment.setdefault("UBSAN_OPTIONS", "print_stacktrace=1")
    return environment


def execute(cases, extra=(), exe=None, timeout=1800):
    binaries = [Path(exe)] if exe is not None else list(EXES)
    if not binaries:
        raise AssertionError("no executor configured")
    runs = []
    for binary in binaries:
        try:
            process = subprocess.run(
                [str(binary), *extra],
                input="".join(case.line() + "\n" for case in cases),
                text=True, capture_output=True, timeout=timeout,
                env=launch_env(binary),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AssertionError(f"cannot run executor {binary}: {error}") from error
        if process.returncode or process.stderr:
            raise AssertionError(
                f"executor failed {process.returncode}: {process.stderr[-2000:]}")
        lines = process.stdout.splitlines()
        if len(lines) != len(cases):
            raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
        runs.append([parse(case, line) for case, line in zip(cases, lines)])
    for index, case in enumerate(cases):
        for other in runs[1:]:
            if not response_equal(runs[0][index], other[index]):
                raise AssertionError(f"{case.name}: executables disagree")
    return runs[0]


_CASE_CACHE = {}


def run_cached(cases):
    exe_key = tuple(str(path) for path in EXES)
    missing = []
    for case in cases:
        if (case, exe_key) not in _CASE_CACHE and case not in missing:
            missing.append(case)
    if missing:
        for case, response in zip(missing, execute(missing)):
            _CASE_CACHE[(case, exe_key)] = response
    return [_CASE_CACHE[(case, exe_key)] for case in cases]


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


def external_cases():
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
        Case("bad-hash", dataclasses.replace(
            base, hash_ids=at(base.hash_ids, 0, MODEL_T))),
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


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        cases = external_cases()
        for case, response in zip(cases, run_cached(cases)):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertEqual(response.get("workspace"), 0, response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)

    def test_rows_kv_and_qk_runtime_failures_change_only_workspace(self):
        cases = runtime_cases()
        for case, response in zip(cases, run_cached(cases)):
            with self.subTest(case=case.name):
                self.assertIn(response.get("error"), ERROR_KINDS, response)
                self.assertEqual(response.get("workspace"), 1, response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)
                self.assertNotIn("rows_bf16", response)


class ControlTests(unittest.TestCase):
    """Runner-only probes: they never execute a query."""

    def test_control_marker_one(self):
        pass

    def test_control_marker_two(self):
        pass


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD
        saved = (list(EXES), set(ASAN_EXES), ASAN_PRELOAD)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            EXES, ASAN_EXES, ASAN_PRELOAD = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_asan_preload_is_applied_only_to_marked_executable(self):
        global ASAN_EXES, ASAN_PRELOAD
        saved = (set(ASAN_EXES), ASAN_PRELOAD)
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libasan.so"
            plain = Path(directory) / "plain"
            marked = Path(directory) / "marked"
            for path in (library, plain, marked):
                path.write_text("")
            try:
                ASAN_PRELOAD = library
                ASAN_EXES = {marked.resolve()}
                self.assertIsNone(launch_env(plain))
                with patch.dict(os.environ, {"LD_PRELOAD": "/existing.so"}):
                    environment = launch_env(marked)
            finally:
                ASAN_EXES, ASAN_PRELOAD = saved
        self.assertEqual(environment["LD_PRELOAD"],
                         f"{library}:/existing.so")
        self.assertIn("ASAN_OPTIONS", environment)
        self.assertIn("UBSAN_OPTIONS", environment)

    def test_asan_options_are_rejected_without_a_marked_executable(self):
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-preload", "/tmp/libasan.so",
                         "--suite", "harness", "--case", "control_marker_one"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe", str(EXES[0]),
                         "--suite", "harness", "--case", "control_marker_one"])

    def test_missing_executable_faults_and_executor_faults_are_detected(self):
        sample = Case("sample", fixture("standard"), True)
        wanted = reference_fields(oracle("standard"))
        with self.assertRaises(AssertionError):
            execute([sample], exe=Path("/nonexistent/df_engram_exec"))
        response = execute([sample], extra=["--fault=none"], exe=EXES[0])[0]
        check_case(self, sample, response, wanted)
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "short"):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                response = execute([sample], extra=[f"--fault={fault}"],
                                   exe=EXES[0])[0]
                check_case(self, sample, response, wanted)

    def test_malformed_requests_are_nonzero_and_rejected(self):
        sample = Case("sample", fixture("standard"), True)
        line = sample.line()
        header, _, payload = line.partition(" : ")
        fields = payload.split(" ; ")

        def joined(parts):
            return header + " : " + " ; ".join(parts)

        prefix, _, body = fields[0].partition("=")
        bad_hex = f"{prefix}=z{body[1:]}"
        hash_prefix, _, hash_body = fields[1].partition("=")
        bad_hash_width = f"{hash_prefix}={hash_body[:-1]}"
        malformed = (
            line.replace(VERSION, "engram-v0", 1),
            line.replace(" op=evaluate", "", 1),
            line.replace(f"shape=h{H}d{D}c{C}j{J}",
                         f"shape=h{H}d{D}c{C}j{J + 32}", 1),
            line.replace(f"shape=h{H}d{D}c{C}j{J} ", "", 1),
            line.replace("op=evaluate", "op=evaluate op=evaluate", 1),
            line.replace("variant=correct", "variant=bogus", 1),
            line.replace("trace=1", "trace=2", 1),
            line.replace("budget=12288", "budget=12288 extra=1", 1),
            line.replace("residual=", "resid=", 1),
            joined(fields[:-1]),
            joined(fields + [fields[-1]]),
            joined([bad_hex] + fields[1:]),
            joined([fields[0] + "0000"] + fields[1:]),
            joined([fields[0][:-4]] + fields[1:]),
            joined([fields[0], bad_hash_width] + fields[2:]),
        )
        for request in malformed:
            with self.subTest(line=request[:60]):
                process = subprocess.run([str(EXES[0])], input=request + "\n",
                                         text=True, capture_output=True, timeout=60,
                                         env=launch_env(EXES[0]))
                self.assertNotEqual(process.returncode, 0, request[:200])
                self.assertIn("engram_exec:", process.stderr)

    def test_no_match_error_skip_and_repeated_filters_are_nonzero_or_counted(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            code, _, _ = self.invoke(["--control", control])
            self.assertEqual(code, 1)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--exe", str(EXES[-1]), "--suite", "harness",
            "--case", "control_marker_one"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "harness", "--case", "control_marker"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 2", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "all", "--case", "control_marker_one"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
    "harness": (HarnessTests, ControlTests),
    "all": (ParityTests, ContractTests, HarnessTests, ControlTests),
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
    if arguments.case:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(text in test.id() for text in arguments.case))
    return suite


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD
    parser = argparse.ArgumentParser(
        description="P0045 production Engram-consumption scalar acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    EXES = list(arguments.exe)
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None:
        if not ASAN_PRELOAD.is_file():
            parser.error("--asan-preload must name an existing library")
        if not ASAN_EXES <= {path.resolve() for path in EXES}:
            parser.error("every --asan-exe must also be passed as --exe")
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0045 skip control")
                raise RuntimeError("P0045 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        if not EXES:
            parser.error("--exe is required")
        suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
