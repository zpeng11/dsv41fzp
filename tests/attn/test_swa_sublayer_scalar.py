#!/usr/bin/env python3
"""P0043 production SWA-sublayer parity through the versioned executor.

Correct expectations come only from the reviewed ``ref/swa_sublayer.py``
``_evaluate(..., observe=True)`` at the same private shape.  Wrong-wiring
expectations call that same reviewed composition while replacing exactly one
seam (incoming pre, residual set, RMSNorm, SWA hidden, current KV); the
executor's own arithmetic is never the expectation.  One cached oracle run per
profile feeds ordinary, trace and every repeated ``--exe``.

Private reduced matrix shape: D=32, Q rank=32, A=64, L=512, G=64, O=1.  The
model's heads, head_dim, window and RoPE width stay real.

Entry points:
    python3 tests/attn/test_swa_sublayer_scalar.py --exe <path>
    python3 tests/attn/test_swa_sublayer_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_swa_sublayer_scalar.py --exe <path> --suite contract
    python3 tests/attn/test_swa_sublayer_scalar.py --exe <path> --suite harness
    python3 tests/attn/test_swa_sublayer_scalar.py --exe <a> --exe <b> --suite all
"""

import argparse
import contextlib
import dataclasses
import io
import re
import subprocess
import sys
import unittest
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import mhc_expected  # noqa: E402
from ref import swa_sublayer as impl  # noqa: E402

EXES = []
VERSION = "swa-sublayer-v1"
MARKER = "P0043_SWA_SUBLAYER_SCALAR_CASES"
SHAPE = (32, 32, 64, 512, 64, 1)
PROFILES = {"p0": 0, "p1": 1, "p65": 65, "p127": 127, "p128": 128}
WINDOW = 128
D, QRANK, HEADS, HEAD_DIM, GROUPS, ORANK = SHAPE
QCOUNT = HEADS * HEAD_DIM
L = HEAD_DIM
H = 4

INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))
INCOMING = tuple(
    mhc_expected.fp32(value)
    for value in (Fraction(1, 2), Fraction(-1, 4), Fraction(5, 4),
                  Fraction(3, 4))
)
INITIAL = (mhc_expected.fp32(Fraction(1)), 0, 0, 0)
ROWS = mhc_expected.ROWS

FIELDS = ("next_pre", "out", "current", "post", "comb", "collapsed",
          "normalized", "swa_hidden")
WRONG_VARIANTS = ("wrong-pre", "wrong-residual", "skip-norm",
                  "wrong-current", "collapsed-as-hidden")
EXTERNAL_VARIANTS = ("bad-residual", "bad-incoming", "bad-hc-fn", "bad-norm",
                     "bad-history", "bad-sink", "bad-precision", "bad-capacity")
RUNTIME_VARIANTS = ("runtime-collapsed", "runtime-hidden")
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    profile: str
    trace: bool = True
    variant: str = "correct"
    precision: int = 12288

    def line(self):
        fields = [VERSION, "op=evaluate", f"profile={self.profile}",
                  f"trace={int(self.trace)}", f"variant={self.variant}"]
        if self.precision != 12288:
            fields.append(f"precision={self.precision}")
        return " ".join(fields)


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)] for index in range(length))


def residual_sequence(depth):
    return tuple(
        mhc_expected.bf16_of(mhc_expected.fp32(Fraction((h + 1) * (d + 1) - 8, 16)))
        for h in range(H) for d in range(depth)
    )


def hc_sequences(depth):
    rows = tuple(
        mhc_expected.fp32(
            Fraction((index % 7) - 3, 32) + Fraction(((index + k) % 5) - 2, 64))
        for index in range(ROWS) for k in range(H * depth)
    )
    scale = (mhc_expected.fp32(Fraction(3, 2)), mhc_expected.fp32(Fraction(1)),
             mhc_expected.fp32(Fraction(-1)))
    base = tuple(mhc_expected.fp32(Fraction((index % 5) - 2, 2))
                 for index in range(ROWS))
    return rows, scale, base


def history_sequence(rows, head_dim):
    return tuple(INPUT_ANCHORS[(channel + 7 + row * 5) % len(INPUT_ANCHORS)]
                 for row in range(rows) for channel in range(head_dim))


def matrix(n, k, seed, scale_base=0x7A):
    weights = tuple(
        VALID_CODES[(row * 5 + column * 3 + column // 11 + seed) % len(VALID_CODES)]
        for row in range(n) for column in range(k)
    )
    scales = tuple(
        scale_base + (band * 3 + block + seed) % 4
        for band in range(n // 32) for block in range(k // 32)
    )
    return impl.FP8Matrix(n, k, weights, scales)


def grouped(groups, rows, width, seed=0):
    weights = tuple(
        GROUP_ANCHORS[(group * 7 + row * 5 + column * 3 + column // 9 + seed)
                      % len(GROUP_ANCHORS)]
        for group in range(groups) for row in range(rows) for column in range(width)
    )
    return impl.Bf16GroupedMatrix(groups, rows, width, weights)


@lru_cache(maxsize=None)
def fixture_args(profile):
    position = PROFILES[profile]
    rows = 0 if position == 0 else min(position, WINDOW - 1)
    fn, scale, base = hc_sequences(D)
    hc = impl.HcParams(D, fn, scale, base)
    return (
        residual_sequence(D),
        INITIAL if position == 0 else INCOMING,
        position,
        history_sequence(rows, HEAD_DIM),
        hc,
        sequence(D, NORM_ANCHORS, 1),
        matrix(QRANK, D, 1),
        sequence(QRANK, NORM_ANCHORS, 2),
        matrix(QCOUNT, QRANK, 2, scale_base=0x74),
        matrix(HEAD_DIM, D, 7),
        sequence(HEAD_DIM, NORM_ANCHORS, 7),
        grouped(GROUPS, ORANK, QCOUNT // GROUPS, 2),
        matrix(D, GROUPS * ORANK, 3),
        sequence(HEADS, SINK_ANCHORS),
    )


@lru_cache(maxsize=None)
def oracle(profile):
    """The reviewed composition, observed once per profile and reused."""
    return impl._evaluate(*fixture_args(profile), shape=SHAPE, observe=True)


def reference_fields(trace):
    return {
        "next_pre": tuple(trace.output.next_pre_bits),
        "out": tuple(trace.output.output_bf16),
        "current": tuple(trace.output.current_kv_bf16),
        "post": tuple(trace.post_bits),
        "comb": tuple(trace.comb_bits),
        "collapsed": tuple(trace.collapsed_bf16),
        "normalized": tuple(trace.normalized_bf16),
        "swa_hidden": tuple(trace.swa_hidden_bf16),
    }


@lru_cache(maxsize=None)
def oracle_variant(profile, variant):
    """Reviewed composition with exactly one wrong seam."""
    args = fixture_args(profile)
    base = oracle(profile)
    if variant == "wrong-pre":
        real_pre = impl.hc_pre
        next_pre = tuple(base.output.next_pre_bits)

        def hooked_pre(residual, pre):
            return real_pre(residual, next_pre)

        with patch.object(impl, "hc_pre", side_effect=hooked_pre):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
    elif variant == "wrong-residual":
        real_post = impl.hc_post

        def hooked_post(x, residual, post_bits, comb_bits):
            return real_post(x, residual[D:] + residual[:D], post_bits, comb_bits)

        with patch.object(impl, "hc_post", side_effect=hooked_post):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
    elif variant == "skip-norm":
        with patch.object(impl, "rms_norm",
                          side_effect=lambda collapsed, weight: tuple(collapsed)):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
    elif variant == "wrong-current":
        real_attention = impl.attention._evaluate
        history = args[3]
        if not history:
            raise AssertionError("wrong-current needs a nonempty history")
        stale = tuple(history[-L:])

        def hooked_attention(*values, **options):
            result = real_attention(*values, **options)
            return SimpleNamespace(hidden_bf16=result.hidden_bf16,
                                   current_kv_bf16=stale)

        with patch.object(impl.attention, "_evaluate", side_effect=hooked_attention):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
    elif variant == "collapsed-as-hidden":
        real_attention = impl.attention._evaluate
        collapsed = tuple(base.collapsed_bf16)

        def hooked_attention(*values, **options):
            result = real_attention(*values, **options)
            return SimpleNamespace(hidden_bf16=collapsed,
                                   current_kv_bf16=result.current_kv_bf16)

        with patch.object(impl.attention, "_evaluate", side_effect=hooked_attention):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
    else:
        raise AssertionError(f"unknown variant {variant}")
    return reference_fields(trace)


def expected_lengths(case):
    result = {"next_pre": H, "out": H * D, "current": L}
    if case.trace:
        result.update(post=H, comb=H * H, collapsed=D, normalized=D,
                      swa_hidden=D)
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
        width = 8 if name in ("next_pre", "post", "comb") else 4
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(token, 16) for token in tokens)
        if len(values) != lengths[name]:
            raise AssertionError(
                f"{case.name}: {name} length {len(values)} != {lengths[name]}")
        result[name] = values
    if set(result) != set(lengths):
        raise AssertionError(f"{case.name}: response fields differ "
                             f"{set(result) ^ set(lengths)}")
    return result


def response_equal(first, second):
    if set(first) != set(second):
        return False
    for name, value in first.items():
        if value != second[name]:
            return False
    return True


def execute(cases, extra=(), exe=None):
    binaries = [Path(exe)] if exe is not None else list(EXES)
    if not binaries:
        raise AssertionError("no executor configured")
    runs = []
    for binary in binaries:
        try:
            process = subprocess.run(
                [str(binary), *extra],
                input="".join(case.line() + "\n" for case in cases),
                text=True, capture_output=True, timeout=1800,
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
        first = runs[0][index]
        for other in runs[1:]:
            if not response_equal(first, other[index]):
                raise AssertionError(f"{case.name}: executables disagree")
    return runs[0]


_CASE_CACHE = {}


def run_cached(cases):
    """Per-case cache: a filtered run still executes its own correct baseline."""
    exe_key = tuple(str(path) for path in EXES)
    missing = []
    for case in cases:
        if (case, exe_key) not in _CASE_CACHE and case not in missing:
            missing.append(case)
    if missing:
        responses = execute(missing)
        for case, response in zip(missing, responses):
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
    for field in ("next_pre", "out", "current"):
        compare(test, f"{case.name}.{field}", response[field], wanted[field])
    if case.trace:
        for field in ("post", "comb", "collapsed", "normalized", "swa_hidden"):
            compare(test, f"{case.name}.{field}", response[field], wanted[field])


def divergence(response, baseline):
    for field in FIELDS:
        if field in response and field in baseline and response[field] != baseline[field]:
            return field
    return None


CORRECT_CASES = (
    Case("p0.ordinary", "p0", False),
    Case("p0.trace", "p0", True),
    Case("p1.trace", "p1", True),
    Case("p65.trace", "p65", True),
)

VARIANT_CASES = (
    Case("wrong-pre", "p1", True, "wrong-pre"),
    Case("wrong-residual", "p1", True, "wrong-residual"),
    Case("skip-norm", "p1", True, "skip-norm"),
    Case("wrong-current", "p1", True, "wrong-current"),
    Case("collapsed-as-hidden", "p1", True, "collapsed-as-hidden"),
)

ERROR_CASES = (
    Case("bad-residual", "p1", True, "bad-residual"),
    Case("bad-incoming", "p1", True, "bad-incoming"),
    Case("bad-hc-fn", "p1", True, "bad-hc-fn"),
    Case("bad-norm", "p1", True, "bad-norm"),
    Case("bad-history", "p1", True, "bad-history"),
    Case("bad-sink", "p0", True, "bad-sink"),
    Case("bad-precision", "p0", True, "bad-precision", precision=100),
    Case("bad-capacity", "p0", True, "bad-capacity"),
    Case("runtime-collapsed", "p1", True, "runtime-collapsed"),
    Case("runtime-hidden", "p1", True, "runtime-hidden"),
    Case("cert-exhaust", "p1", True, "cert-exhaust", precision=0),
)


class ParityTests(unittest.TestCase):
    def test_reduced_shape_parity_across_representative_positions(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response, reference_fields(oracle(case.profile)))
        indexed = {case.name: response for case, response in zip(CORRECT_CASES, responses)}
        self.assertEqual(indexed["p0.ordinary"]["out"], indexed["p0.trace"]["out"])
        self.assertEqual(indexed["p0.ordinary"]["current"],
                         indexed["p0.trace"]["current"])
        self.assertEqual(indexed["p0.ordinary"]["next_pre"],
                         indexed["p0.trace"]["next_pre"])
        self.assertNotEqual(indexed["p1.trace"]["current"],
                            indexed["p1.trace"]["swa_hidden"])
        self.assertTrue(any(indexed["p1.trace"]["out"]))
        self.assertTrue(any(indexed["p1.trace"]["current"]))

    def test_nondefault_pre_and_position_reach_the_composition(self):
        base = reference_fields(oracle("p1"))
        first = reference_fields(oracle("p0"))
        self.assertEqual(fixture_args("p0")[1], INITIAL)
        self.assertEqual(fixture_args("p1")[1], INCOMING)
        self.assertNotEqual(base["collapsed"], first["collapsed"])
        self.assertNotEqual(base["current"], first["current"])
        self.assertNotEqual(base["out"], first["out"])

    def test_wrong_wiring_completes_matches_reference_and_diverges(self):
        baseline_cases = (Case("p1.trace", "p1", True),)
        baseline = run_cached(baseline_cases)[0]
        check_case(self, baseline_cases[0], baseline,
                   reference_fields(oracle("p1")))
        responses = run_cached(VARIANT_CASES)
        for case, response in zip(VARIANT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           oracle_variant(case.profile, case.variant))
                self.assertIsNotNone(divergence(response, baseline),
                                     f"{case.name} has no numerical landing difference")

    def test_wrong_current_publishes_the_stale_history_row(self):
        response = run_cached((Case("wrong-current", "p1", True,
                                    "wrong-current"),))[0]
        history = fixture_args("p1")[3]
        self.assertEqual(response["current"], tuple(history[-L:]))
        self.assertNotEqual(response["current"],
                            tuple(oracle("p1").output.current_kv_bf16))

    def test_skip_norm_feeds_the_collapsed_row_to_swa(self):
        response = run_cached((Case("skip-norm", "p1", True, "skip-norm"),))[0]
        self.assertEqual(response["normalized"], response["collapsed"])
        self.assertNotEqual(response["normalized"],
                            tuple(oracle("p1").normalized_bf16))


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic_and_runtime_failures_only_change_workspace(self):
        responses = run_cached(ERROR_CASES)
        by_name = {case.name: response for case, response in zip(ERROR_CASES, responses)}
        for name in ("bad-residual", "bad-incoming", "bad-hc-fn", "bad-norm",
                     "bad-history", "bad-sink", "bad-precision", "bad-capacity"):
            response = by_name[name]
            self.assertEqual(response.get("error"), "invalid_argument", response)
            self.assertEqual(response.get("workspace"), 0, response)
            self.assertEqual(response.get("formal"), 0, response)
        for name in RUNTIME_VARIANTS:
            response = by_name[name]
            self.assertIn(response.get("error"), ERROR_KINDS, response)
            self.assertEqual(response.get("workspace"), 1, response)
            self.assertEqual(response.get("formal"), 0, response)
            self.assertNotIn("out", response)
            self.assertNotIn("current", response)
        cert = by_name["cert-exhaust"]
        self.assertIn(cert.get("error"), ("runtime_error", "overflow_error"), cert)
        self.assertEqual(cert.get("formal"), 0, cert)
        self.assertNotIn("out", cert)


class ControlTests(unittest.TestCase):
    """Runner-only probes: they never execute a query."""

    def test_control_marker_one(self):
        pass

    def test_control_marker_two(self):
        pass


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        global EXES
        saved = list(EXES)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            EXES = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_missing_executable_faults_and_malformed_protocol_are_detected(self):
        sample = Case("sample", "p0", True)
        with self.assertRaises(AssertionError):
            execute([sample], exe=Path("/nonexistent/df_swa_sublayer_exec"))
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "short"):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                response = execute([sample], extra=[f"--fault={fault}"],
                                   exe=EXES[0])[0]
                check_case(self, sample, response,
                           reference_fields(oracle(sample.profile)))
        malformed = (
            "swa-sublayer-v0 op=evaluate profile=p0 trace=0 variant=correct",
            "swa-sublayer-v1",
            "swa-sublayer-v1 op=bogus profile=p0 trace=0 variant=correct",
            "swa-sublayer-v1 op=evaluate profile=p0 trace=0",
            "swa-sublayer-v1 op=evaluate profile=p0 profile=p1 trace=0 variant=correct",
            "swa-sublayer-v1 op=evaluate profile=bad trace=0 variant=correct",
            "swa-sublayer-v1 op=evaluate profile=p0 trace=2 variant=correct",
            "swa-sublayer-v1 op=evaluate profile=p0 trace=0 variant=bad",
            "swa-sublayer-v1 op=evaluate profile=p0 trace=0 variant=correct extra=1",
            "swa-sublayer-v1 op=evaluate profile=p0 trace=x variant=correct",
            "swa-sublayer-v1 op=evaluate profile=p0 trace=0 variant=correct precision=abc",
        )
        for line in malformed:
            with self.subTest(line=line):
                process = subprocess.run([str(EXES[0])], input=line + "\n",
                                         text=True, capture_output=True, timeout=60)
                self.assertNotEqual(process.returncode, 0, line)
                self.assertIn("swa_sublayer_exec:", process.stderr)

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
    global EXES
    parser = argparse.ArgumentParser(
        description="P0043 production SWA-sublayer scalar acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    EXES = list(arguments.exe)
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0043 skip control")
                raise RuntimeError("P0043 error control")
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
