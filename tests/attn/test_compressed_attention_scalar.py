#!/usr/bin/env python3
"""P0052 production compressed-attention scalar parity acceptance.

Numeric truth comes only from the reviewed ``ref/compressed_attention.py`` core
(``_evaluate``).  One trace evaluation is cached per input material and shared
by the ordinary response, the trace response and every ``--exe`` executable.
The independent composition oracle is never rerun here.

Entry points:
    python3 tests/attn/test_compressed_attention_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_compressed_attention_scalar.py --exe <path> --suite contract
    python3 tests/attn/test_compressed_attention_scalar.py --exe <path> --suite harness
    python3 tests/attn/test_compressed_attention_scalar.py --exe <a> --exe <b> --suite all

Reusable directed API for production-mutant runs:
    import test_compressed_attention_scalar as t
    case = t.FIXTURES["p3-trace"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)
    t.numeric_mismatches(case, response)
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
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import compressed_attention_numeric as numeric  # noqa: E402

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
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
          variant="correct", expected_error=None, external=True):
    return Case(
        name, _material(shape, position, mutation=mutation, zero=zero),
        trace=trace, variant=variant, expected_error=expected_error,
        external=external,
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

    safe = _material(SHAPE, 0)
    range_material = dataclasses.replace(safe, position=CONTEXT)
    fixtures["bad-position"] = Case(
        "bad-position", range_material, trace=False, variant="bad-position",
        expected_error="invalid_argument")

    fixtures["runtime-failure"] = Case(
        "runtime-failure", base, trace=True, variant="runtime-failure",
        expected_error=("invalid_argument",), external=False)
    exhaust = dataclasses.replace(base, budget=1)
    fixtures["exhaust"] = Case(
        "exhaust", exhaust, trace=False, variant="exhaust",
        expected_error=("runtime_error",), external=False)

    for name in ("short-hidden", "short-current", "alias-work"):
        fixtures[name] = Case(
            name, base, trace=True, variant=name,
            expected_error="invalid_argument")
    return fixtures


FIXTURES = build_fixtures()


def _map_reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


def launch_env(exe, preload=None):
    """Apply a sanitizer runtime to one C++ subprocess, never to Python."""
    path = Path(exe).resolve()
    selected = preload
    if selected is None:
        if ASAN_PRELOAD is None or path not in ASAN_EXES:
            return None
        selected = ASAN_PRELOAD
    environment = dict(os.environ)
    inherited = environment.get("LD_PRELOAD")
    environment["LD_PRELOAD"] = (
        str(selected) + (":" + inherited if inherited else ""))
    environment.setdefault("ASAN_OPTIONS", "detect_leaks=1")
    environment.setdefault("UBSAN_OPTIONS", "print_stacktrace=1")
    return environment


class ExecutorFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def raw_execution(exe, cases, preload=None, extra=(), timeout=1800):
    """Run cases through one executor and return its raw process evidence."""
    batch = [cases] if isinstance(cases, Case) else list(cases)
    binary = Path(exe)
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(item.line() + "\n" for item in batch),
            text=True, capture_output=True, timeout=timeout,
            env=launch_env(binary, preload),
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


def execute(exe, cases, preload=None, extra=(), timeout=1800):
    return raw_execution(exe, cases, preload, extra, timeout)[0]


def response_equal(first, second):
    return set(first) == set(second) and all(
        value == second[name] for name, value in first.items())


def execute_all(cases, extra=()):
    if not EXES:
        raise AssertionError("no executor configured")
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    runs = [execute(binary, batch, extra=extra) for binary in EXES]
    for index in range(len(batch)):
        for other in runs[1:]:
            if not response_equal(runs[0][index], other[index]):
                raise AssertionError(f"{batch[index].name}: executables disagree")
    return runs[0][0] if single else runs[0]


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
    test.assertEqual(response["formal"], 0, response)
    test.assertEqual(response["trace"], 0, response)
    if wanted["workspace"] is not None:
        test.assertEqual(response["workspace"], wanted["workspace"], response)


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


class ContractTests(unittest.TestCase):
    def test_external_payload_rejections_are_atomic(self):
        names = ("bad-input", "bad-input-ordinary", "bad-history-swa",
                 "bad-history-index", "bad-scale", "bad-sink")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["workspace"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)

    def test_out_of_context_position_is_rejected(self):
        case = FIXTURES["bad-position"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["error"], "invalid_argument")
        self.assertEqual(response["workspace"], 0)
        self.assertEqual(response["formal"], 0)
        self.assertEqual(response["trace"], 0)

    def test_success_reference_rejection_cannot_pass_parity(self):
        case = FIXTURES["p3-trace"]
        with patch.object(numeric, "trace_reference",
                          return_value={"error": "invalid_argument"}):
            with self.assertRaisesRegex(AssertionError, "success case rejected"):
                numeric.expected_case(case)

    def test_private_sparse_scale_certificate(self):
        self.assertEqual(numeric.verify_sparse_scales(), (64, 96, 512))
        for head_dim, expected in numeric.SPARSE_SCALE_BITS.items():
            self.assertGreater(head_dim * numeric._fp32_fraction(expected) ** 2, 0)
            self.assertEqual(numeric.certified_sparse_scale(head_dim), expected)

    def test_runtime_and_exhaustion_keep_formal_outputs(self):
        names = ("runtime-failure", "exhaust")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)

    def test_capacity_and_storage_probes_are_rejected(self):
        names = ("short-hidden", "short-current", "alias-work")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace"], 0)


def _raw_response(case):
    process = subprocess.run(
        [str(EXES[0])], input=case.line() + "\n", text=True,
        capture_output=True, timeout=60, env=launch_env(EXES[0]))
    if process.returncode or process.stderr or not process.stdout.strip():
        raise AssertionError(
            f"cannot read a raw response: {process.returncode} {process.stderr}")
    return process.stdout.strip()


FAKE_SCRIPT = """#!/usr/bin/env python3
import os
import signal
import sys

sys.stdin.read()
raw = open({payload!r}, encoding="utf-8").read().rstrip("\\n")
mode = {mode!r}
if mode == "crash":
    os.kill(os.getpid(), signal.SIGSEGV)
elif mode == "exit":
    print(raw)
    sys.exit(3)
elif mode == "garbage":
    print("not-the-protocol")
elif mode == "missing":
    print(raw.rsplit(" ; ", 1)[0])
elif mode == "short":
    print(raw[:-1])
elif mode == "mismatch":
    marker = raw.find(" ; ")
    equal = raw.find("=", marker)
    chars = list(raw)
    chars[equal + 1] = "1" if chars[equal + 1] != "1" else "0"
    print("".join(chars))
elif mode == "drop":
    pass
elif mode == "extra":
    print(raw + " ; bogus=00")
else:
    raise SystemExit(4)
"""


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0052 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0052 skip control")

    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD
        saved = (list(EXES), set(ASAN_EXES), ASAN_PRELOAD)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            EXES, ASAN_EXES, ASAN_PRELOAD = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_asan_preload_only_marked_executable(self):
        global ASAN_EXES, ASAN_PRELOAD
        saved = (set(ASAN_EXES), ASAN_PRELOAD)
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libasan.so"
            plain = Path(directory) / "plain"
            marked = Path(directory) / "marked"
            fake = Path(directory) / "fake"
            for path in (library, plain, marked, fake):
                path.write_text("")
            try:
                ASAN_PRELOAD = library
                ASAN_EXES = {marked.resolve()}
                self.assertIsNone(launch_env(plain))
                self.assertIsNone(launch_env(fake))
                with patch.dict(os.environ, {"LD_PRELOAD": "/existing.so"}):
                    environment = launch_env(marked)
            finally:
                ASAN_EXES, ASAN_PRELOAD = saved
        self.assertEqual(environment["LD_PRELOAD"],
                         f"{library}:/existing.so")
        self.assertIn("ASAN_OPTIONS", environment)
        self.assertIn("UBSAN_OPTIONS", environment)

    def test_asan_arguments_require_pairing(self):
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-preload",
                         "/tmp/libasan.so", "--suite", "harness",
                         "--case", "p3-trace"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe", str(EXES[0]),
                         "--suite", "harness", "--case", "p3-trace"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe",
                         "/nonexistent/other", "--asan-preload",
                         "/tmp/libasan.so", "--suite", "harness",
                         "--case", "p3-trace"])

    def test_fake_executables_are_detected(self):
        sample = FIXTURES["p3-trace"]
        raw = _raw_response(sample)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            for mode in ("crash", "exit", "garbage", "missing", "short",
                         "drop", "extra", "mismatch"):
                path = Path(directory) / mode
                path.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                                   mode=mode))
                path.chmod(0o755)
                with self.subTest(mode=mode):
                    if mode == "mismatch":
                        response = execute(path, sample)
                        with self.assertRaises(AssertionError):
                            check(sample, response)
                    else:
                        with self.assertRaises(ExecutorFailure) as caught:
                            execute(path, sample)
                        self.assertEqual(caught.exception.evidence["argv"], [str(path)])
                        self.assertIsInstance(caught.exception.evidence["returncode"], int)
                        self.assertIsInstance(caught.exception.evidence["stdout"], str)
                        self.assertIsInstance(caught.exception.evidence["stderr"], str)
                    self.assertIsNone(launch_env(path))
        check(sample, execute(EXES[0], sample))

    def test_out_of_range_payload_is_rejected_before_formatting(self):
        case = FIXTURES["p3-trace"]
        material = dataclasses.replace(case.material,
                                       input=(0x10000,) + case.material.input[1:])
        with self.assertRaises(ValueError):
            Case("too-wide", material, trace=True).line()

    def test_malformed_requests_exit_nonzero(self):
        sample = FIXTURES["p3-trace"]
        line = sample.line()
        header, _, payload = line.partition(" : ")
        fields = payload.split(" ; ")
        shape = sample.material.token()

        def joined(parts):
            return header + " : " + " ; ".join(parts)

        tokens = header.split(" ")
        malformed = (
            line.replace(VERSION, "compressed-attention-v0", 1),
            line.replace("op=evaluate", "op=other", 1),
            line.replace(f"shape={shape}", "shape=32x32x2x65x2x32x2x64", 1),
            line.replace(f"shape={shape}", "shape=32x32x2x64x2x32x2x64x1", 1),
            line.replace(f"shape={shape}", "shape=64x64x2x64x2x32x2x64", 1),
            line.replace("trace=1", "trace=2", 1),
            line.replace("variant=correct", "variant=bogus", 1),
            line.replace("budget=12288", "budget=abc", 1),
            line.replace("budget=12288", "budget=4294967296", 1),
            line.replace("position=3", "position=-1", 1),
            line.replace("position=3", "position=4294967296", 1),
            " ".join(tokens + ["extra=1"]) + " : " + payload,
            " ".join(tokens + ["op=evaluate"]) + " : " + payload,
            " ".join(tokens[:-1]) + " : " + payload,
            line.replace(" : ", " ", 1),
            joined(fields[:-1]),
            joined(fields + [fields[-1]]),
            joined([fields[0], fields[2], fields[1]] + fields[3:]),
            joined(["input=z" + fields[0].split("=", 1)[1][1:]] + fields[1:]),
            joined([fields[0][:-4]] + fields[1:]),
            joined([fields[0] + "0000"] + fields[1:]),
            joined(["input=" + fields[0].split("=", 1)[1].upper()]
                   + fields[1:]),
            payload,
        )
        for request in malformed:
            with self.subTest(line=request[:70]):
                process = subprocess.run(
                    [str(EXES[0])], input=request + "\n", text=True,
                    capture_output=True, timeout=60, env=launch_env(EXES[0]))
                self.assertNotEqual(process.returncode, 0, request[:200])
                self.assertIn("compressed_attention_exec:", process.stderr)

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run_suite(unittest.TestSuite([case]))
                self.assertEqual(code, 1)

    def test_no_match_repeated_filters_and_arbitrary_cwd(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "base_positions", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "all", "--case",
            "base_positions"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case", "p3-trace"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--exe",
                 str(EXES[0]), "--suite", "parity", "--case", "no-such-case"],
                text=True, capture_output=True, timeout=120, cwd=directory)
        self.assertEqual(process.returncode, 2)
        self.assertIn(f"{MARKER} 0", process.stdout)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
    "harness": (HarnessTests,),
    "all": (ParityTests, ContractTests, HarnessTests),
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
    selected = unittest.TestSuite()
    matched = [False] * len(wanted)
    for test in iter_tests(suite):
        hits = [index for index, text in enumerate(wanted)
                if text in test.id().replace("-", "_")]
        if hits:
            selected.addTest(test)
            for index in hits:
                matched[index] = True
    for text, hit in zip(wanted, matched):
        if hit:
            continue
        exact = [name for name in FIXTURES
                 if name.replace("-", "_") == text]
        names = exact or [name for name in FIXTURES
                          if text in name.replace("-", "_")]
        if not names:
            return unittest.TestSuite()
        for name in names:
            case = FIXTURES[name]

            def run(case=case):
                check_case(unittest.TestCase(), case, execute_all([case])[0])

            selected.addTest(unittest.FunctionTestCase(
                run, description=f"directed:{name}"))
    return selected


def run_suite(suite):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD
    parser = argparse.ArgumentParser(
        description="P0052 production compressed-attention scalar acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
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
    if not EXES:
        parser.error("--exe is required")
    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    return run_suite(suite)


if __name__ == "__main__":
    sys.exit(main())
