#!/usr/bin/env python3
"""P0060 production ratio-1 Reuse scalar acceptance.

Numeric truth comes only from the reviewed ``ref/ratio1_reuse_attention.py``
core.  One trace evaluation is cached per material and shared by the ordinary
response, the observing response and every ``--exe`` executable.  The accepted
independent Python suites are never rerun here, and no Full/Reindex producer
chain is replayed.

Entry points:
    python3 tests/attn/test_ratio1_reuse_attention_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_ratio1_reuse_attention_scalar.py --exe <a> --exe <b> --suite contract
    python3 tests/attn/test_ratio1_reuse_attention_scalar.py --exe <path> --suite harness --json
    python3 tests/attn/test_ratio1_reuse_attention_scalar.py --exe <path> \
        --asan-exe <path> --asan-preload <libasan> --suite parity

Directed API for production-mutant runs:
    import test_ratio1_reuse_attention_scalar as t
    case = t.FIXTURES["reuse-p3-trace"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)
    t.numeric_mismatches(case, response)
"""

import argparse
import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_reuse_attention_numeric as numeric  # noqa: E402

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
_INVOCATION_COUNTER = itertools.count()
VERSION = numeric.VERSION
MARKER = "P0060_RATIO1_REUSE_ATTENTION_SCALAR_CASES"
SHAPE = numeric.SHAPE
SHAPE_SINGLE = numeric.SHAPE_SINGLE
SHAPE_WIDE = numeric.SHAPE_WIDE
MODEL_SHAPE = numeric.MODEL_SHAPE
WINDOW, TOPK, CONTEXT = numeric.WINDOW, numeric.TOPK, numeric.CONTEXT
ERROR_KINDS = numeric.ERROR_KINDS
Case = numeric.Case


def _case(name, material, *, trace, variant="correct", expected_error=None,
          external=True, position_override=None):
    return Case(name, material, trace=trace, variant=variant,
                expected_error=expected_error, external=external,
                position_override=position_override)


def _invalid(name, material, *, variant, trace=True, external=True,
             position_override=None):
    return _case(name, material, trace=trace, variant=variant,
                 expected_error="invalid_argument", external=external,
                 position_override=position_override)


def build_fixtures():
    fixtures = {}

    # One material per position feeds ordinary and trace where both are useful.
    for position in (0, 1, 7, 8, 126, 127, 128, 129):
        material = numeric.reuse_material(position)
        fixtures[f"reuse-p{position}-trace"] = _case(
            f"reuse-p{position}-trace", material, trace=True)
        if position in (0, 8, 129):
            fixtures[f"reuse-p{position}-ordinary"] = _case(
                f"reuse-p{position}-ordinary", material, trace=False)

    # N=511,512,513,521. Above top-k the selected set is the upper window so
    # row 0 stays unselected for the read-domain probe.
    for position in (510, 511, 512, 520):
        material = numeric.reuse_material(position, selection_variant=1)
        fixtures[f"reuse-p{position}-trace"] = _case(
            f"reuse-p{position}-trace", material, trace=True)
    fixtures["reuse-p511-ordinary"] = _case(
        "reuse-p511-ordinary", numeric.reuse_material(511), trace=False)

    # Shape coverage: 2x64 is the default, 1x64 and 1x96 are singleton probes.
    fixtures["reuse-shape-2x64-trace"] = _case(
        "reuse-shape-2x64-trace",
        numeric.reuse_material(3, shape=SHAPE), trace=True)
    fixtures["reuse-shape-1x64-trace"] = _case(
        "reuse-shape-1x64-trace",
        numeric.reuse_material(3, shape=SHAPE_SINGLE), trace=True)
    fixtures["reuse-shape-1x96-trace"] = _case(
        "reuse-shape-1x96-trace",
        numeric.reuse_material(3, shape=SHAPE_WIDE), trace=True)

    # Constructed sensitivity material for later source-mutant runs.
    fixtures["reuse-sensitive-p7-trace"] = _case(
        "reuse-sensitive-p7-trace",
        numeric.sensitive_material(7), trace=True)
    fixtures["reuse-sensitive-p7-distinct"] = _case(
        "reuse-sensitive-p7-distinct",
        numeric.sensitive_material(7, distinct=True), trace=True)

    base = numeric.reuse_material(3)
    for variant in (
            "bad-input", "bad-history", "bad-scale", "bad-sink", "bad-weight",
            "bad-selection-position", "bad-selection-visible",
            "bad-selection-short", "bad-selection-long", "bad-slot",
            "bad-order", "short-history", "short-swa", "short-main-packed",
            "short-main-scales", "short-selected", "short-hidden",
            "short-current", "short-work-candidates", "short-work-indices",
            "short-work-attention", "short-work-inverse", "short-work-hidden",
            "alias-work", "short-wo-a", "short-wo-b-codes", "short-sink"):
        name = f"reuse-{variant}"
        fixtures[name] = _invalid(name, base, variant=variant)
    fixtures["reuse-bad-position"] = _invalid(
        "reuse-bad-position", numeric.reuse_material(0), variant="bad-position",
        trace=False, position_override=CONTEXT)
    fixtures["reuse-runtime-failure"] = _case(
        "reuse-runtime-failure", base, trace=True, variant="runtime-failure",
        expected_error="invalid_argument", external=False)
    fixtures["reuse-exhaust"] = _case(
        "reuse-exhaust", dataclasses.replace(base, budget=1), trace=False,
        variant="exhaust", expected_error="runtime_error", external=False)
    fixtures["reuse-unselected-illegal-scale"] = _case(
        "reuse-unselected-illegal-scale",
        numeric.reuse_material(512, selection_variant=1), trace=True,
        variant="unselected-illegal-scale")
    return fixtures


FIXTURES = build_fixtures()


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
    environment.setdefault(
        "ASAN_OPTIONS", "detect_leaks=1:halt_on_error=1:exitcode=86")
    environment.setdefault(
        "UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1:exitcode=86")
    return environment


class ExecutorFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _file_digest(path):
    try:
        return _digest(Path(path).read_bytes())
    except OSError:
        return None


_SOURCE_FILES = (
    "tests/attn/ratio1_reuse_attention_exec.cpp",
    "tests/attn/ratio1_reuse_attention_numeric.py",
    "tests/attn/ratio1_reuse_attention_fixture.h",
    "tests/attn/test_ratio1_reuse_attention_scalar.py",
    "ref/ratio1_reuse_attention.py",
    "src/attn/ratio1_reuse_attention.cpp",
    "src/attn/ratio1_reuse_attention_detail.h",
    "include/df/attn/ratio1_reuse_attention.h",
    "include/df/attn/ratio1_reuse_selection.h",
)


def _source_identities():
    identities = {}
    for relative in _SOURCE_FILES:
        path = ROOT / relative
        try:
            identities[relative] = _digest(path.read_bytes())
        except OSError:
            identities[relative] = None
    return identities


def _save_invocation(exe, cases, stdin_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    exe_path = Path(exe).resolve()
    profile = "asan" if exe_path in ASAN_EXES else "plain"
    exe_hash = evidence.get("exe_before_sha256")
    serial = next(_INVOCATION_COUNTER)
    stem = (f"{serial:05d}-{exe_path.name}-"
            f"{(exe_hash or 'nohash')[:12]}-{profile}")
    stdin_path = ARTIFACTS / f"{stem}.stdin"
    stdout_path = ARTIFACTS / f"{stem}.stdout"
    stderr_path = ARTIFACTS / f"{stem}.stderr"
    meta_path = ARTIFACTS / f"{stem}.json"
    stdout_bytes = evidence.get("stdout_bytes", b"") or b""
    stderr_bytes = evidence.get("stderr_bytes", b"") or b""
    stdin_path.write_bytes(stdin_bytes)
    stdout_path.write_bytes(stdout_bytes)
    stderr_path.write_bytes(stderr_bytes)
    start_ns = evidence.get("start_time_ns")
    end_ns = evidence.get("end_time_ns")
    metadata = {
        "invocation": serial,
        "cases": [case.name for case in cases],
        "trace": [case.trace for case in cases],
        "variants": [case.variant for case in cases],
        "exe": str(exe_path),
        "exe_name": exe_path.name,
        "exe_sha256": exe_hash,
        "exe_before_sha256": exe_hash,
        "exe_after_sha256": evidence.get("exe_after_sha256"),
        "source_before_sha256": evidence.get("source_before"),
        "source_after_sha256": evidence.get("source_after"),
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "elapsed_ns": (None if start_ns is None or end_ns is None
                       else end_ns - start_ns),
        "profile": profile,
        "argv": evidence.get("argv"),
        "returncode": evidence.get("returncode"),
        "execution_error": evidence.get("execution_error"),
        "timeout": bool(evidence.get("timeout", False)),
        "launch_env_explicit": evidence.get("launch_env_explicit"),
        "launch_environment": evidence.get("launch_environment"),
        "stdin_sha256": _digest(stdin_bytes),
        "stdout_sha256": _digest(stdout_bytes),
        "stderr_sha256": _digest(stderr_bytes),
        "stdin_length": len(stdin_bytes),
        "stdout_length": len(stdout_bytes),
        "stderr_length": len(stderr_bytes),
        "stdin_file": str(stdin_path),
        "stdout_file": str(stdout_path),
        "stderr_file": str(stderr_path),
        "metadata_file": str(meta_path),
    }
    descriptor = os.open(meta_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                         0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, indent=2) + "\n")
    os.chmod(meta_path, 0o600)
    evidence["artifacts"] = metadata
    return metadata


def raw_execution(exe, cases, preload=None, extra=(), timeout=1800):
    """Run cases through one executor and retain raw bytes before decoding."""
    batch = [cases] if isinstance(cases, Case) else list(cases)
    stdin_bytes = "".join(item.line() + "\n" for item in batch).encode()
    binary = Path(exe)
    environment = launch_env(binary, preload)
    evidence = {
        "argv": [str(binary), *extra],
        "start_time_ns": time.time_ns(),
        "source_before": _source_identities(),
        "exe_before_sha256": _file_digest(binary),
        "launch_env_explicit": environment is not None,
        "launch_environment": (dict(environment) if environment is not None
                               else dict(os.environ)),
        "returncode": None,
        "stdout_bytes": b"",
        "stderr_bytes": b"",
        "execution_error": None,
        "timeout": False,
    }

    def raw(value):
        if value is None:
            return b""
        if isinstance(value, bytes):
            return value
        return value.encode()

    process = None
    failure = None
    try:
        try:
            process = subprocess.run(
                [str(binary), *extra], input=stdin_bytes, capture_output=True,
                timeout=timeout, env=environment,
            )
            evidence.update({
                "returncode": process.returncode,
                "stdout_bytes": process.stdout or b"",
                "stderr_bytes": process.stderr or b"",
            })
        except subprocess.TimeoutExpired as error:
            evidence.update({
                "stdout_bytes": raw(getattr(error, "stdout", None)),
                "stderr_bytes": raw(getattr(error, "stderr", None)),
                "execution_error": type(error).__name__,
                "timeout": True,
            })
            failure = ExecutorFailure(
                f"executor timed out after {timeout}s: {binary}", evidence)
            failure.__cause__ = error
        except OSError as error:
            evidence["execution_error"] = type(error).__name__
            failure = ExecutorFailure(
                f"cannot run executor {binary}: {error}", evidence)
            failure.__cause__ = error
    finally:
        # Record the closure identity before any verdict, including failures.
        end_ns = time.time_ns()
        evidence.update({
            "end_time_ns": end_ns,
            "source_after": _source_identities(),
            "exe_after_sha256": _file_digest(binary),
        })
        _save_invocation(binary, batch, stdin_bytes, evidence)

    if failure is not None:
        raise failure

    # The complete invocation is archived above, before return-code, stderr
    # and parse verdicts, so failed or malformed runs retain their raw bytes.
    try:
        stdin_text = stdin_bytes.decode("utf-8")
        stdout_text = evidence["stdout_bytes"].decode("utf-8")
        stderr_text = evidence["stderr_bytes"].decode("utf-8")
    except UnicodeDecodeError as error:
        evidence["execution_error"] = "UnicodeDecodeError"
        raise ExecutorFailure(
            "executor streams are not valid UTF-8", evidence) from error
    evidence.update({
        "stdin": stdin_text,
        "stdout": stdout_text,
        "stderr": stderr_text,
    })
    if process.returncode or stderr_text:
        raise ExecutorFailure(
            f"executor failed {process.returncode}: {stderr_text[-2000:]}",
            evidence)
    lines = stdout_text.splitlines()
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


def expected(case):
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
    test.assertEqual(response["state"], 0, response)
    test.assertEqual(response["formal"], 0, response)
    test.assertEqual(response["trace"], 0, response)
    test.assertEqual(response["tail"], 1, response)
    if wanted["workspace"] is not None:
        test.assertEqual(response["workspace"], wanted["workspace"], response)


def check_case(test, case, response):
    wanted = expected(case)
    if "error" in wanted:
        _assert_error(test, case, response, wanted)
        return
    test.assertNotIn("error", response, response)
    test.assertEqual(response["tail"], 1, case.name)
    for name, target in wanted.items():
        if name == "error":
            continue
        compare(test, f"{case.name}.{name}", response[name], target)


def check(case, response):
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    wanted = expected(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    return [name for name in wanted
            if name != "error" and response.get(name) != wanted[name]]


class ParityTests(unittest.TestCase):
    def test_short_positions_ordinary_and_trace(self):
        names = ("reuse-p0-ordinary", "reuse-p0-trace", "reuse-p1-trace",
                 "reuse-p7-trace", "reuse-p8-ordinary", "reuse-p8-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_window_boundaries_126_to_129(self):
        cases = [FIXTURES[f"reuse-p{position}-trace"]
                 for position in (126, 127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(
                    len(response["candidates"]),
                    (case.material.local_rows + 1
                     + case.material.selected_rows) * SHAPE[3])

    def test_topk_boundaries_511_512_513_521(self):
        for position in (510, 511, 512, 520):
            name = f"reuse-p{position}-trace"
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertEqual(case.material.rows, position + 1)
                self.assertEqual(len(case.material.selected),
                                 min(TOPK, position + 1))
                self.assertEqual(len(set(case.material.selected)),
                                 min(TOPK, position + 1))

    def test_shape_two_heads_64_and_single_96(self):
        for name, head_dim in (("reuse-shape-2x64-trace", 64),
                               ("reuse-shape-1x64-trace", 64),
                               ("reuse-shape-1x96-trace", 96)):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertEqual(len(response["current_kv"]), head_dim)

    def test_ordinary_and_trace_share_the_same_result(self):
        ordinary = FIXTURES["reuse-p8-ordinary"]
        traced = FIXTURES["reuse-p8-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in ("hidden", "current_kv"):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_sensitive_zero_q_strong_output_material(self):
        common = FIXTURES["reuse-sensitive-p7-trace"]
        distinct = FIXTURES["reuse-sensitive-p7-distinct"]
        responses = execute_all([common, distinct])
        check_case(self, common, responses[0])
        check_case(self, distinct, responses[1])
        self.assertNotEqual(responses[0]["hidden"], responses[1]["hidden"])
        self.assertEqual(common.material.selected, distinct.material.selected)

    def test_comparator_negative_control_detects_a_changed_hidden(self):
        case = FIXTURES["reuse-p8-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(numeric_mismatches(case, response), [])
        changed = dict(response)
        hidden = list(response["hidden"])
        hidden[0] ^= 0x0001
        changed["hidden"] = tuple(hidden)
        self.assertIn("hidden", numeric_mismatches(case, changed))

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            self.assertNotEqual(tuple(case.material.shape), MODEL_SHAPE)


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        names = ("reuse-bad-input", "reuse-bad-history", "reuse-bad-scale",
                 "reuse-bad-sink", "reuse-bad-weight",
                 "reuse-bad-selection-position",
                 "reuse-bad-selection-visible", "reuse-bad-selection-short",
                 "reuse-bad-selection-long", "reuse-bad-slot",
                 "reuse-bad-order")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["workspace"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)
                self.assertEqual(response["tail"], 1)

    def test_capacity_and_storage_probes_are_rejected(self):
        names = ("reuse-short-history", "reuse-short-swa",
                 "reuse-short-main-packed", "reuse-short-main-scales",
                 "reuse-short-selected", "reuse-short-hidden",
                 "reuse-short-current", "reuse-short-work-candidates",
                 "reuse-short-work-indices", "reuse-short-work-attention",
                 "reuse-short-work-inverse", "reuse-short-work-hidden",
                 "reuse-alias-work", "reuse-short-wo-a",
                 "reuse-short-wo-b-codes", "reuse-short-sink")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace"], 0)

    def test_selected_scale_rejected_before_numeric(self):
        case = FIXTURES["reuse-bad-scale"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["error"], "invalid_argument")

    def test_unselected_illegal_scale_can_succeed(self):
        case = FIXTURES["reuse-unselected-illegal-scale"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertNotIn("error", response)
        self.assertNotIn(0, case.material.selected)

    def test_runtime_failure_and_exhaust_publish_nothing(self):
        for name in ("reuse-runtime-failure", "reuse-exhaust"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["workspace"], 1)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)
                self.assertEqual(response["tail"], 1)

    def test_success_reference_rejection_cannot_pass_parity(self):
        case = FIXTURES["reuse-p7-trace"]
        with patch.object(numeric, "reuse_trace",
                          return_value={"error": "invalid_argument"}):
            with self.assertRaisesRegex(AssertionError, "success case rejected"):
                numeric.expected_case(case)

    def test_structured_rejection_is_not_a_harness_failure(self):
        case = FIXTURES["reuse-bad-input"]
        response = execute(EXES[0], case)
        self.assertEqual(response["error"], "invalid_argument")
        process = subprocess.run(
            [str(EXES[0])], input=case.line() + "\n", text=True,
            capture_output=True, timeout=60, env=launch_env(EXES[0]))
        self.assertEqual(process.returncode, 0)
        self.assertEqual(process.stderr, "")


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
elif mode == "extra":
    print(raw + " ; bogus=00")
elif mode == "drop":
    pass
else:
    raise SystemExit(4)
"""


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0060 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0060 skip control")

    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS
        saved = (list(EXES), set(ASAN_EXES), ASAN_PRELOAD, ARTIFACTS)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS = saved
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
                         "--case", "p7"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe", str(EXES[0]),
                         "--suite", "harness", "--case", "p7"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe",
                         "/nonexistent/other", "--asan-preload",
                         "/tmp/libasan.so", "--suite", "harness",
                         "--case", "p7"])

    def test_fake_executables_are_detected(self):
        sample = FIXTURES["reuse-p7-trace"]
        raw = _raw_response(sample)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            for mode in ("crash", "exit", "garbage", "missing", "short",
                         "drop", "extra"):
                path = Path(directory) / mode
                path.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                                   mode=mode))
                path.chmod(0o755)
                with self.subTest(mode=mode):
                    with self.assertRaises(ExecutorFailure) as caught:
                        execute(path, sample)
                    self.assertEqual(caught.exception.evidence["argv"],
                                     [str(path)])
                    self.assertIsInstance(
                        caught.exception.evidence["returncode"], int)
                    self.assertIsInstance(
                        caught.exception.evidence["stdout"], str)
                    self.assertIsInstance(
                        caught.exception.evidence["stderr"], str)
                    self.assertIsNone(launch_env(path))
        check(sample, execute(EXES[0], sample))

    def test_out_of_range_payload_is_rejected_before_formatting(self):
        case = FIXTURES["reuse-p7-trace"]
        material = dataclasses.replace(
            case.material, input=(0x10000,) + case.material.input[1:])
        with self.assertRaises(ValueError):
            Case("too-wide", material, trace=True).line()

    def test_malformed_requests_exit_nonzero(self):
        sample = FIXTURES["reuse-p7-trace"]
        line = sample.line()
        header, _, payload = line.partition(" : ")
        fields = payload.split(" ; ")
        shape = sample.material.token()

        def joined(parts):
            return header + " : " + " ; ".join(parts)

        tokens = header.split(" ")
        malformed = (
            line.replace(VERSION, "ratio1-reuse-attention-v0", 1),
            line.replace("op=reuse", "op=other", 1),
            line.replace(f"shape={shape}", "shape=32x32x1x65x1x32", 1),
            line.replace(f"shape={shape}", "shape=32x32x1x64x1x32x1", 1),
            line.replace(f"shape={shape}", "shape=64x64x1x64x1x32", 1),
            line.replace("trace=1", "trace=2", 1),
            line.replace("variant=correct", "variant=bogus", 1),
            line.replace("budget=12288", "budget=abc", 1),
            line.replace("position=7", "position=-1", 1),
            " ".join(tokens + ["extra=1"]) + " : " + payload,
            " ".join(tokens[:-1]) + " : " + payload,
            line.replace(" : ", " ", 1),
            line.replace(" : ", " :  : ", 1),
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
                self.assertIn("ratio1_reuse_attention_exec:",
                              process.stderr)

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run_suite(unittest.TestSuite([case]))
                self.assertEqual(code, 1)

    def test_no_match_any_filter_and_arbitrary_cwd(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "short_positions", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "all", "--case",
            "short_positions"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "reuse-p7-trace"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--exe",
                 str(EXES[0]), "--suite", "parity", "--case", "no-such-case"],
                text=True, capture_output=True, timeout=120, cwd=directory)
        self.assertEqual(process.returncode, 2)
        self.assertIn(f"{MARKER} 0", process.stdout)

    def test_json_summary_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            code, output, _ = self.invoke([
                "--exe", str(EXES[0]), "--suite", "parity", "--case",
                "reuse-p7-trace", "--json", "--artifacts", directory])
            metadata = json.loads("\n".join(output.splitlines()[1:]))
            self.assertEqual(code, 0)
            self.assertEqual(metadata["suite"], "parity")
            self.assertEqual(metadata["count"], 1)
            self.assertEqual(metadata["success"], 1)
            self.assertEqual(metadata["failures"], [])
            records = [json.loads(path.read_text())
                       for path in sorted(Path(directory).glob("*.json"))]
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["cases"], ["reuse-p7-trace"])
            self.assertEqual(record["returncode"], 0)
            self.assertEqual(record["timeout"], False)
            self.assertIsNotNone(record["exe_sha256"])
            for name in ("stdin", "stdout", "stderr"):
                path = Path(record[f"{name}_file"])
                data = path.read_bytes()
                self.assertEqual(_digest(data), record[f"{name}_sha256"])
            self.assertGreater(Path(record["stdin_file"]).stat().st_size, 0)
            self.assertGreater(Path(record["stdout_file"]).stat().st_size, 0)
            self.assertGreater(Path(record["stdin_file"]).read_text().count(
                "\n"), 0)
            self.assertEqual(Path(record["stderr_file"]).read_bytes(), b"")
            self.assertEqual(record["stderr_sha256"], _digest(b""))

    def test_fixture_filter_respects_suite(self):
        for suite, expected in (("parity", 2), ("contract", 0),
                                ("harness", 2)):
            with self.subTest(suite=suite):
                code, output, _ = self.invoke([
                    "--exe", str(EXES[0]), "--suite", suite, "--case",
                    "reuse-bad-input"])
                self.assertEqual(code, expected)
                if expected == 2:
                    self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "reuse-p7-trace"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)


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


def _fixture_allowed(name, suite):
    """Directed fixture fallback never crosses the selected suite boundary."""
    rejection = FIXTURES[name].expected_error is not None
    if suite == "parity":
        return not rejection
    if suite == "contract":
        return rejection
    if suite == "harness":
        return False
    return True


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
        allowed = [name for name in FIXTURES
                   if _fixture_allowed(name, arguments.suite)]
        exact = [name for name in allowed
                 if name.replace("-", "_") == text]
        names = exact or [name for name in allowed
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


def run_suite_json(suite, arguments):
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    summary = {
        "marker": MARKER,
        "suite": arguments.suite,
        "count": suite.countTestCases(),
        "success": suite.countTestCases() - len(result.failures)
        - len(result.errors) - len(result.skipped),
        "failures": [text for _, text in result.failures + result.errors],
        "skipped": [text for _, text in result.skipped],
        "executables": [str(Path(path).resolve()) for path in EXES],
        "asan_executables": sorted(str(path) for path in ASAN_EXES),
        "asan_preload": (None if ASAN_PRELOAD is None
                         else str(Path(ASAN_PRELOAD).resolve())),
        "artifacts": (None if ARTIFACTS is None else str(ARTIFACTS)),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if not result.wasSuccessful() or result.skipped:
        sys.stderr.write(stream.getvalue())
        return 1
    return 0


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS
    parser = argparse.ArgumentParser(
        description="P0060 ratio-1 Reuse production acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    arguments = parser.parse_args(argv)
    EXES = list(arguments.exe)
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    ARTIFACTS = arguments.artifacts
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
    if arguments.json:
        return run_suite_json(suite, arguments)
    return run_suite(suite)


if __name__ == "__main__":
    sys.exit(main())
