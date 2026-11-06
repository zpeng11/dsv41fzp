#!/usr/bin/env python3
"""P0065 production ratio-1 Full Block scalar acceptance.

Correct expectations come only from the reviewed upper-level
``ref/ratio1_block`` entry, evaluated once with trace per material and shared by
the ordinary response, the trace response and every configured executable.  The
executor's own arithmetic is never the expectation.  The five-step chain drives
each executable with that executable's own previous response state; the first
executable's state is never injected into another.

Entry points:
    python3 tests/block/test_ratio1_block_scalar.py --exe <path>
    python3 tests/block/test_ratio1_block_scalar.py --exe <a> --exe <b> --suite parity
    python3 tests/block/test_ratio1_block_scalar.py --exe <path> --suite contract
    python3 tests/block/test_ratio1_block_scalar.py --exe <path> --suite harness
    python3 tests/block/test_ratio1_block_scalar.py --exe <release> \
        --asan-exe <asan> --asan-preload /path/libasan.so --suite parity

``--asan-preload`` is applied only to the marked C++ subprocess.  This Python
process, CTest and any compiler never receive it.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_block_scalar_numeric as numeric  # noqa: E402

MARKER = "P0065_RATIO1_BLOCK_SCALAR_CASES"
SUMMARY_MARKER = "P0065_RATIO1_BLOCK_SCALAR_CASES_SUMMARY"
VERSION = numeric.VERSION
Case = numeric.Case
SHAPE = numeric.SHAPE
FFN_SHAPE = numeric.FFN_SHAPE
WINDOW = numeric.WINDOW
TOPK = numeric.TOPK

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SOURCE_IDENTITIES = {}
EXE_IDENTITIES = {}
_INVOCATION_COUNTER = itertools.count(1)

DEFAULT_SOURCES = (
    ROOT / "tests/block/ratio1_block_exec.cpp",
    ROOT / "tests/block/ratio1_block_scalar_numeric.py",
    ROOT / "tests/block/test_ratio1_block_scalar.py",
    ROOT / "tests/block/ratio1_block_production_fixture.h",
    ROOT / "include/df/block/ratio1_block.h",
    ROOT / "src/block/ratio1_block.cpp",
    ROOT / "src/block/ratio1_block_detail.h",
    ROOT / "src/attn/ratio1_attention_sublayer.cpp",
    ROOT / "src/core/ffn.cpp",
    ROOT / "ref/ratio1_block.py",
    ROOT / "ref/ratio1_attention_sublayer.py",
    ROOT / "ref/swa_block.py",
    ROOT / "ref/ffn.py",
)

WRONG_CASES = (
    "wrong-block-residual", "wrong-block-pre", "skip-ffn",
    "wrong-returnpre", "wrong-kv",
)

EXTERNAL_VARIANTS = (
    "bad-position", "bad-state-position", "bad-residual", "bad-incoming",
    "bad-hc-fn", "bad-hc-scale", "bad-hc-base", "bad-norm", "bad-history",
    "bad-main-scale", "bad-index-scale", "bad-sink", "bad-weight",
    "bad-kv-weight", "bad-ffn-norm", "bad-ffn-gate", "bad-ffn-bias",
    "bad-ffn-expert", "bad-ffn-shared", "short-state-main",
    "short-state-swa", "short-residual", "short-current", "short-selected",
    "short-blocks", "short-collapsed", "short-normalized", "short-norm",
    "short-hc-fn", "short-ffn-norm", "short-ffn-gate", "short-ffn-bias",
    "short-ffn-expert", "short-ffn-shared", "alias-state", "alias-work",
    "alias-out", "alias-nested", "alias-ffn-work", "alias-ffn-out",
    "short-seam-residual", "short-seam-pre", "bad-capacity",
)

RUNTIME_VARIANTS = (
    ("runtime-mhc", False, tuple(numeric.ERROR_KINDS)),
    ("late-ffn-failure", False, tuple(numeric.ERROR_KINDS)),
    ("cert-exhaust", False, ("runtime_error", "invalid_argument")),
)


def _digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _digest(path):
    return _digest_bytes(Path(path).read_bytes())


def _identity_map(paths):
    identities = {}
    for path in paths:
        candidate = Path(path)
        if not candidate.is_file():
            raise AssertionError(f"identity source is missing: {candidate}")
        identities[str(candidate.resolve())] = _digest(candidate)
    return identities


def _exe_identity(path):
    candidate = Path(path)
    return _digest(candidate) if candidate.is_file() else None


def _exe_identities(paths):
    return {str(Path(path).resolve()): _exe_identity(path) for path in paths}


def _material(position=3, **options):
    return numeric.material(position=position, **options)


def _case(name, material, *, trace, variant="correct", expected_error=None,
          external=True, note=""):
    return Case(name, material, trace=trace, variant=variant,
                expected_error=expected_error, external=external, note=note)


def _pair(prefix, material, **options):
    return (_case(f"{prefix}-ordinary", material, trace=False, **options),
            _case(f"{prefix}-trace", material, trace=True, **options))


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
    environment["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:exitcode=86"
    environment["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    return environment


def _environment_snapshot(environment):
    keys = ("PATH", "LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS",
            "PYTHONDONTWRITEBYTECODE", "TZ", "LANG", "LC_ALL")
    snapshot = {key: environment.get(key) for key in keys
                if key in environment}
    snapshot.update({
        "python": sys.version,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
    })
    return snapshot


class ExecutorFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _private_write(path, data):
    path.write_bytes(data)
    path.chmod(0o600)


def _save_invocation(exe, cases, request_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    exe_path = Path(exe).resolve()
    profile = "asan" if exe_path in ASAN_EXES else "plain"
    try:
        exe_hash = _digest(exe_path)
    except OSError:
        exe_hash = None
    serial = next(_INVOCATION_COUNTER)
    stem = (f"{serial:05d}-{exe_path.name}-"
            f"{(exe_hash or 'nohash')[:12]}-{profile}")
    request_path = ARTIFACTS / f"{stem}.stdin"
    stdout_path = ARTIFACTS / f"{stem}.stdout"
    stderr_path = ARTIFACTS / f"{stem}.stderr"
    meta_path = ARTIFACTS / f"{stem}.json"
    stdout_bytes = evidence.get("stdout_bytes", b"") or b""
    stderr_bytes = evidence.get("stderr_bytes", b"") or b""
    _private_write(request_path, request_bytes)
    _private_write(stdout_path, stdout_bytes)
    _private_write(stderr_path, stderr_bytes)
    started = evidence.get("started_ns")
    finished = evidence.get("finished_ns")
    metadata = {
        "invocation": serial,
        "cases": [case.name for case in cases],
        "trace": [case.trace for case in cases],
        "variants": [case.variant for case in cases],
        "exe": str(exe_path),
        "exe_name": exe_path.name,
        "exe_sha256": exe_hash,
        "profile": profile,
        "argv": evidence.get("argv"),
        "returncode": evidence.get("returncode"),
        "execution_error": evidence.get("execution_error"),
        "timeout": bool(evidence.get("timeout", False)),
        "started_ns": started,
        "finished_ns": finished,
        "duration_ns": (None if started is None or finished is None
                        else finished - started),
        "environment": evidence.get("environment"),
        "protocol": protocol_identity(),
        "driver": str(Path(__file__).resolve()),
        "driver_sha256": _digest(Path(__file__).resolve()),
        "sources": dict(SOURCE_IDENTITIES),
        "executables": dict(EXE_IDENTITIES),
        "stdout_sha256": _digest_bytes(stdout_bytes),
        "stderr_sha256": _digest_bytes(stderr_bytes),
        "stdin_sha256": _digest_bytes(request_bytes),
        "stdin_length": len(request_bytes),
        "stdout_length": len(stdout_bytes),
        "stderr_length": len(stderr_bytes),
        "stdin_file": str(request_path),
        "stdout_file": str(stdout_path),
        "stderr_file": str(stderr_path),
        "metadata_file": str(meta_path),
    }
    _private_write(meta_path,
                   (json.dumps(metadata, indent=2) + "\n").encode("utf-8"))
    evidence["artifacts"] = metadata
    return metadata


def _new_evidence(argv):
    return {
        "argv": list(argv),
        "returncode": None,
        "stdout_bytes": b"",
        "stderr_bytes": b"",
        "execution_error": None,
        "timeout": False,
        "started_ns": None,
        "finished_ns": None,
        "environment": None,
    }


def _probe(exe, cases, request_bytes, preload=None, extra=(), timeout=120):
    """Run one arbitrary request and archive its raw invocation evidence."""
    binary = Path(exe)
    evidence = _new_evidence([str(binary), *extra])
    environment = launch_env(binary, preload)
    evidence["environment"] = _environment_snapshot(
        environment if environment is not None else dict(os.environ))

    def raw(value):
        if value is None:
            return b""
        if isinstance(value, bytes):
            return value
        return value.encode()

    evidence["started_ns"] = time.time_ns()
    try:
        process = subprocess.run(
            [str(binary), *extra], input=request_bytes, capture_output=True,
            timeout=timeout, env=environment)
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
        evidence["finished_ns"] = time.time_ns()
        _save_invocation(binary, list(cases), request_bytes, evidence)
        raise ExecutorFailure(
            f"executor timed out after {timeout}s: {binary}", evidence
        ) from error
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        evidence["finished_ns"] = time.time_ns()
        _save_invocation(binary, list(cases), request_bytes, evidence)
        raise ExecutorFailure(
            f"cannot run executor {binary}: {error}", evidence) from error
    evidence["finished_ns"] = time.time_ns()
    _save_invocation(binary, list(cases), request_bytes, evidence)
    return process, evidence


def raw_execution(exe, cases, preload=None, extra=(), timeout=3600):
    """Run cases through one executor and retain raw bytes before decoding."""
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    if not batch:
        return []
    request_bytes = b"".join(
        (case.line() + "\n").encode("utf-8") for case in batch)
    process, evidence = _probe(
        exe, batch, request_bytes, preload, extra, timeout)
    try:
        stdout_text = evidence["stdout_bytes"].decode("utf-8")
        stderr_text = evidence["stderr_bytes"].decode("utf-8")
    except UnicodeDecodeError as error:
        evidence["execution_error"] = "UnicodeDecodeError"
        raise ExecutorFailure(
            "executor streams are not valid UTF-8", evidence) from error
    evidence.update({"stdout": stdout_text, "stderr": stderr_text})
    if process.returncode or stderr_text:
        raise ExecutorFailure(
            f"executor failed {process.returncode}: {stderr_text[-2000:]}",
            evidence)
    if not stdout_text.endswith("\n") or any(
            character in stdout_text
            for character in ("\r", "\v", "\f", "\x85", "\u2028", "\u2029")):
        raise ExecutorFailure("executor responses require LF framing", evidence)
    lines = stdout_text[:-1].split("\n")
    if len(lines) != len(batch):
        raise ExecutorFailure(
            f"expected {len(batch)} responses, got {len(lines)}", evidence)
    try:
        responses = [numeric.parse(case, line)
                     for case, line in zip(batch, lines)]
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise ExecutorFailure(str(error), evidence) from error
    evidence["responses"] = responses
    return (responses[0] if single else responses), evidence


def execute(exe, cases, preload=None, extra=(), timeout=3600):
    return raw_execution(exe, cases, preload, extra, timeout)[0]


def execute_all(cases, extra=()):
    """Run the same batch through every executable and require equal results."""
    if not EXES:
        raise AssertionError("no executor configured")
    batch = list(cases)
    runs = [execute(exe, batch, extra=extra) for exe in EXES]
    for index, case in enumerate(batch):
        first = runs[0][index]
        for other in runs[1:]:
            if first != other[index]:
                raise AssertionError(
                    f"{case.name}: executables disagree on the response")
    return runs[0]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response, wanted=None):
    """Compare one response with the reviewed upper reference."""
    if wanted is None:
        wanted = numeric.expected_case(case)
    if "error" in wanted:
        expected_kind = wanted["error"]
        allowed = (expected_kind if isinstance(expected_kind, tuple)
                   else (expected_kind,))
        test.assertIn(response.get("error"), allowed, response)
        test.assertNotIn("residual", response)
        test.assertNotIn("current_kv", response)
        test.assertNotIn("seam_residual", response)
        for name in ("state_changed", "formal_changed", "trace_changed"):
            test.assertEqual(response.get(name), 0, (case.name, name, response))
        expected_workspace = wanted["workspace_changed"]
        if expected_workspace is not None:
            test.assertEqual(response.get("workspace_changed"),
                             expected_workspace, (case.name, response))
        return
    test.assertNotIn("error", response, response)
    self_readonly = response.get("readonly_changed")
    test.assertEqual(self_readonly, 0, (case.name, response))
    test.assertEqual(response.get("tail_intact"), 1, (case.name, response))
    test.assertEqual(response.get("mxcsr_changed"), 0, (case.name, response))
    for name in numeric.STATE_FIELDS:
        if name == "state_position":
            test.assertEqual(response[name], wanted[name],
                             f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    for name in numeric.OUTPUT_FIELDS:
        if name in ("pool_position", "pool_visible"):
            test.assertEqual(response[name], wanted[name],
                             f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    if case.trace:
        for name in numeric.TRACE_FIELDS:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])


def _fixed_pairs():
    cases = []
    for position in (0, 1, 2, 3):
        cases.extend(_pair(f"private-p{position}",
                           _material(position=position)))
    return tuple(cases)


class ParityTests(unittest.TestCase):
    def test_fixed_positions_ordinary_and_trace_match_upper_reference(self):
        cases = _fixed_pairs()
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        indexed = {case.name: response
                   for case, response in zip(cases, responses)}
        for position in (0, 1, 2, 3):
            ordinary = indexed[f"private-p{position}-ordinary"]
            traced = indexed[f"private-p{position}-trace"]
            for name in numeric.OUTPUT_FIELDS:
                self.assertEqual(ordinary[name], traced[name], name)
            self.assertNotEqual(traced["seam_residual"], traced["residual"])
            self.assertNotEqual(traced["seam_pre"], traced["next_pre"])

    def test_continuous_chain_uses_each_executable_own_state(self):
        self.assertTrue(EXES)
        chains = {}
        for exe in EXES:
            wire_state = numeric.empty_state()
            reference_state = numeric.empty_state()
            steps = []
            for position in range(5):
                wire_material = numeric.material_from_state(wire_state,
                                                            position)
                reference_material = numeric.material_from_state(
                    reference_state, position)
                case = _case(f"chain-p{position}", wire_material, trace=True)
                wanted = numeric.expected_case(
                    _case(f"chain-ref-p{position}", reference_material,
                          trace=True))
                response = execute(exe, case)
                check_case(self, case, response, wanted)
                self.assertEqual(response["state_position"], position + 1)
                wire_state = numeric.state_from_response(response)
                reference_state = numeric.state_from_response(wanted)
                steps.append(response)
            chains[str(Path(exe).resolve())] = steps
        baseline = next(iter(chains.values()))
        for steps in chains.values():
            for position, (expected, actual) in enumerate(zip(baseline, steps)):
                self.assertEqual(expected, actual,
                                 f"chain step {position} differs")


    def test_window_boundaries_reach_the_composition(self):
        cases = tuple(
            _case(f"window-p{position}", _material(position=position),
                  trace=True)
            for position in (126, 127, 129))
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertEqual(len({response["swa"] for response in responses}), 3)

    def test_n513_selection_reaches_the_cap(self):
        case = _case("selection-p512", _material(position=512), trace=True)
        response = execute_all((case,))[0]
        check_case(self, case, response)
        self.assertEqual(len(response["selected"]), min(TOPK, 513))
        self.assertEqual(len(response["blocks"]), (513 + 7) // 8)

    def test_nondefault_pre_text_and_image_paths(self):
        materials = {
            "text": _material(position=3, image_token=False, bias_vl=True),
            "image": _material(position=3, image_token=True, bias_vl=True),
            "no-vl": _material(position=3, image_token=False, bias_vl=False),
            "image-no-vl": _material(position=3, image_token=True,
                                     bias_vl=False),
        }
        cases = tuple(
            _case(f"media-{name}", material, trace=True)
            for name, material in materials.items())
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertNotEqual(responses[0]["residual"], responses[1]["residual"])

    def test_wrong_wiring_seams_are_simulated_and_detected(self):
        baseline_case = _case("baseline-p1", _material(position=1), trace=True)
        baseline = execute_all((baseline_case,))[0]
        check_case(self, baseline_case, baseline)
        cases = tuple(
            _case(variant, _material(position=1), trace=True, variant=variant)
            for variant in WRONG_CASES)
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["seam_residual"],
                                 baseline["seam_residual"])
                self.assertEqual(response["seam_pre"], baseline["seam_pre"])
                self.assertNotEqual(
                    (response["residual"], response["next_pre"],
                     response["current_kv"]),
                    (baseline["residual"], baseline["next_pre"],
                     baseline["current_kv"]))

    def test_ordinary_and_trace_share_one_reference_evaluation(self):
        material = _material(position=2)
        numeric.trace_reference.cache_clear()
        numeric.trace_reference(material)
        misses = numeric.trace_reference.cache_info().misses
        ordinary = numeric.expected_case(
            _case("shared-ordinary", material, trace=False))
        traced = numeric.expected_case(
            _case("shared-trace", material, trace=True))
        self.assertEqual(numeric.trace_reference.cache_info().misses, misses)
        for name in numeric.OUTPUT_FIELDS:
            self.assertEqual(ordinary[name], traced[name])


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        cases = tuple(
            _case(variant, _material(position=3), trace=True,
                  variant=variant, expected_error="invalid_argument")
            for variant in EXTERNAL_VARIANTS)
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["readonly_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)

    def test_runtime_failures_do_not_deliver_formal_results(self):
        cases = tuple(
            _case(variant, _material(position=3), trace=True,
                  variant=variant, expected_error=kinds, external=False)
            for variant, external, kinds in RUNTIME_VARIANTS)
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["state_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)
                if case.variant != "cert-exhaust":
                    self.assertEqual(response["workspace_changed"], 1)
                self.assertNotIn("residual", response)
                self.assertNotIn("current_kv", response)
                self.assertNotIn("seam_residual", response)

    def test_late_ffn_failure_keeps_attention_staging_private(self):
        for variant in ("late-ffn-failure", "runtime-mhc"):
            case = _case(variant, _material(position=2), trace=True,
                         variant=variant,
                         expected_error=tuple(numeric.ERROR_KINDS),
                         external=False)
            with self.subTest(variant=variant):
                response = execute(EXES[0], case)
                check_case(self, case, response)
                self.assertEqual(response["state_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)
                self.assertEqual(response["workspace_changed"], 1)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
        global EXE_IDENTITIES
        saved = (list(EXES), set(ASAN_EXES), ASAN_PRELOAD, ARTIFACTS,
                 dict(SOURCE_IDENTITIES), dict(EXE_IDENTITIES))
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            (EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS,
             SOURCE_IDENTITIES, EXE_IDENTITIES) = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_missing_executable_faults_and_real_baseline_faults_are_detected(self):
        case = _case("sample", _material(position=0), trace=True)
        with self.assertRaises((AssertionError, ExecutorFailure)):
            execute(Path("/nonexistent/df_ratio1_block_exec"), [case])
        baseline = execute(EXES[0], case)
        check_case(self, case, baseline)
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "short"):
            with self.subTest(fault=fault), \
                    self.assertRaises((AssertionError, ExecutorFailure)):
                response = execute(EXES[0], case,
                                   extra=[f"--fault={fault}"])
                check_case(self, case, response)

    def test_malformed_protocol_after_legal_baseline_is_nonzero(self):
        case = _case("sample", _material(position=0), trace=True)
        baseline_process, _ = _probe(
            EXES[0], [case], (case.line() + "\n").encode("utf-8"))
        self.assertEqual(baseline_process.returncode, 0)
        self.assertFalse(baseline_process.stderr)
        line = case.line()
        header, payload = line.split(" : ", 1)
        malformed = (
            ("unknown-op", header.replace("op=evaluate", "op=bogus") + " : "
             + payload, "unknown op"),
            ("unknown-variant",
             header.replace("variant=correct", "variant=bogus") + " : "
             + payload, "unknown variant"),
            ("bad-token", header + " : zz" + payload[payload.find(" "):],
             "malformed number"),
            ("truncated-payload",
             header + " : " + payload.rsplit(" ; ", 1)[0],
             "section count does not match"),
            ("extra-payload", header + " : " + payload + " ; 00",
             "section count does not match"),
            ("wrong-version",
             header.replace(VERSION, "ratio1-block-v0") + " : " + payload,
             "expected ratio1-block-v1 request"),
        )
        for label, request, detail in malformed:
            with self.subTest(label=label):
                process, evidence = _probe(
                    EXES[0], [], (request + "\n").encode("utf-8"))
                self.assertNotEqual(process.returncode, 0, label)
                self.assertIn("ratio1_block_exec:", evidence["stderr_bytes"].decode())

    def test_no_match_unknown_suite_error_and_skip_are_nonzero(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "__p0065_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        with self.assertRaises(SystemExit) as raised:
            with contextlib.redirect_stderr(io.StringIO()):
                main(["--exe", str(EXES[0]), "--suite", "unknown"])
        self.assertEqual(raised.exception.code, 2)
        for control in ("error", "skip"):
            code, _, _ = self.invoke(["--control", control])
            self.assertEqual(code, 1)

    def test_repeated_executable_and_case_filters_are_honoured(self):
        plain = [path for path in EXES
                 if Path(path).resolve() not in ASAN_EXES]
        selected = plain or list(EXES)
        self.assertTrue(selected)
        first = selected[0]
        second = selected[-1] if len(selected) > 1 else selected[0]
        arguments = ["--suite", "parity", "--case", "n513"]
        sanitizer = False
        for path in (first, second):
            if Path(path).resolve() in ASAN_EXES:
                arguments += ["--asan-exe", str(path)]
                sanitizer = True
            else:
                arguments += ["--exe", str(path)]
        if sanitizer:
            self.assertIsNotNone(ASAN_PRELOAD)
            arguments += ["--asan-preload", str(ASAN_PRELOAD)]
        code, output, _ = self.invoke(arguments)
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        self.assertNotIn("FAILED", output)

    def test_asan_preload_is_applied_only_to_marked_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libasan.so"
            library.write_bytes(b"stub")
            plain = Path(directory) / "plain"
            asan = Path(directory) / "asan"
            plain.write_bytes(b"x")
            asan.write_bytes(b"x")
            plain.chmod(0o755)
            asan.chmod(0o755)
            self.assertIsNone(launch_env(plain))
            environment = launch_env(asan, preload=library)
            self.assertIsNotNone(environment)
            self.assertIn(str(library), environment["LD_PRELOAD"])
            self.assertNotEqual(os.environ.get("LD_PRELOAD"),
                                environment["LD_PRELOAD"])
            self.assertIsNone(launch_env(plain, preload=None))

    def test_artifacts_keep_raw_bytes_private_and_identified(self):
        global ARTIFACTS
        case = _case("artifact", _material(position=0), trace=True)
        saved = ARTIFACTS
        with tempfile.TemporaryDirectory() as directory:
            ARTIFACTS = Path(directory) / "evidence"
            ARTIFACTS.mkdir()
            ARTIFACTS.chmod(0o700)
            try:
                execute(EXES[0], [case])
            finally:
                ARTIFACTS = saved
            files = sorted(path for path in (Path(directory) / "evidence").iterdir())
            self.assertTrue(files)
            for path in files:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600, path)
            metadata = [path for path in files if path.suffix == ".json"][0]
            record = numeric.strict_json_loads(metadata.read_text())
            self.assertEqual(record["returncode"], 0)
            self.assertEqual(record["protocol"]["version"], VERSION)
            self.assertEqual(record["sources"], SOURCE_IDENTITIES)
            self.assertTrue(record["stdin_sha256"])
            self.assertTrue(record["stdout_sha256"])

    def test_summary_is_strict_and_success_is_the_only_boolean(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case", "n513"])
        self.assertEqual(code, 0)
        lines = [line for line in output.splitlines()
                 if line.startswith(SUMMARY_MARKER + " ")]
        self.assertEqual(len(lines), 1)
        summary = numeric.strict_json_loads(
            lines[0][len(SUMMARY_MARKER) + 1:])
        numeric.validate_summary(summary)
        self.assertIs(summary["success"], True)
        self.assertEqual(
            {key for key, value in summary.items()
             if isinstance(value, bool)}, {"success"})
        with self.assertRaises(ValueError):
            numeric.strict_json_loads('{"a": 1, "a": 2}')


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
    if arguments.case:
        tests = list(iter_tests(suite))
        for text in arguments.case:
            if not any(text in test.id() for test in tests):
                return unittest.TestSuite()
        suite = unittest.TestSuite(
            test for test in tests
            if any(text in test.id() for text in arguments.case))
    return suite


class RecordingResult(unittest.TextTestResult):
    def __init__(self, stream, descriptions, verbosity):
        super().__init__(stream, descriptions, verbosity)
        self.records = []

    def _record(self, test_id, status):
        for record in self.records:
            if record["id"] == test_id:
                if record["status"] == "passed" and status != "passed":
                    record["status"] = status
                return
        self.records.append({"id": test_id, "status": status})

    def addSuccess(self, test):
        super().addSuccess(test)
        self._record(test.id(), "passed")

    def addFailure(self, test, error):
        super().addFailure(test, error)
        self._record(test.id(), "failure")

    def addError(self, test, error):
        super().addError(test, error)
        self._record(test.id(), "error")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._record(test.id(), "skipped")

    def addSubTest(self, test, subtest, error):
        super().addSubTest(test, subtest, error)
        if error is not None:
            status = ("failure"
                      if issubclass(error[0], test.failureException)
                      else "error")
            self._record(test.id(), status)


def protocol_identity():
    return {
        "version": VERSION,
        "header": ["op", "dimensions", "position", "state", "trace", "media",
                   "capacity", "budget", "variant"],
        "state_fields": list(numeric.STATE_FIELDS),
        "output_fields": list(numeric.OUTPUT_FIELDS),
        "trace_fields": list(numeric.TRACE_FIELDS),
        "flags": list(numeric.FLAGS),
    }


def run_suite_json(suite, arguments, started):
    result = RecordingResult(stream=io.StringIO(), descriptions=True,
                             verbosity=0)
    cases = suite.countTestCases()
    suite.run(result)
    identity_errors = []
    try:
        if _identity_map(SOURCE_IDENTITIES.keys()) != SOURCE_IDENTITIES:
            identity_errors.append("source identity changed during the run")
    except AssertionError as error:
        identity_errors.append(str(error))
    if _exe_identities(EXES + list(ASAN_EXES)) != EXE_IDENTITIES:
        identity_errors.append("executable identity changed during the run")
    passed = len([record for record in result.records
                  if record["status"] == "passed"])
    success = bool(
        cases and passed == cases and not result.failures and not result.errors
        and not result.skipped and not identity_errors)
    summary = {
        "marker": MARKER,
        "suite": arguments.suite,
        "cases": cases,
        "passed": passed,
        "success": success,
        "failures": len(result.failures),
        "failure_details": [text for _, text in result.failures],
        "errors": [text for _, text in result.errors] + identity_errors,
        "error_details": [text for _, text in result.errors],
        "skipped": len(result.skipped),
        "tests": result.records,
        "executables": sorted(str(path) for path in EXES),
        "asan_executables": sorted(str(path) for path in ASAN_EXES),
        "asan_preload": (None if ASAN_PRELOAD is None
                         else str(Path(ASAN_PRELOAD).resolve())),
        "artifacts": None if ARTIFACTS is None else str(ARTIFACTS.resolve()),
        "protocol": protocol_identity(),
        "sources": dict(SOURCE_IDENTITIES),
        "executable_identities": dict(EXE_IDENTITIES),
        "duration": round(time.time() - started, 6),
    }
    print(SUMMARY_MARKER + " " + json.dumps(summary, sort_keys=True))
    return 0 if success else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
    global EXE_IDENTITIES
    parser = argparse.ArgumentParser(
        description="P0065 production ratio-1 Full Block scalar acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path,
                        help="executor to run with the sanitizer runtime "
                             "preloaded (requires --asan-preload)")
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--json", action="store_true",
                        help="emit the structured summary (always enabled)")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--artifacts", type=Path,
                        help="new directory for raw invocation evidence")
    parser.add_argument("--source-identity", action="append", default=[],
                        type=Path,
                        help="additional reviewed source to record")
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    started = time.time()

    EXES = list(dict.fromkeys([*arguments.exe, *arguments.asan_exe]))
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if ASAN_EXES and ASAN_PRELOAD is None:
        parser.error("--asan-exe requires --asan-preload")
    if ASAN_PRELOAD is not None and not ASAN_EXES:
        parser.error("--asan-preload requires --asan-exe")
    if ASAN_PRELOAD is not None and not ASAN_PRELOAD.is_file():
        parser.error("--asan-preload must name an existing library")
    if arguments.artifacts is not None:
        arguments.artifacts.mkdir(parents=True, exist_ok=True)
        arguments.artifacts.chmod(0o700)
        ARTIFACTS = arguments.artifacts
    else:
        ARTIFACTS = None

    try:
        SOURCE_IDENTITIES = _identity_map(
            [*DEFAULT_SOURCES, *arguments.source_identity])
    except AssertionError as error:
        parser.error(str(error))
    EXE_IDENTITIES = _exe_identities(EXES)

    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0065 skip control")
                raise RuntimeError("P0065 error control")

        suite = unittest.TestSuite([RunnerControl()])
        print(f"{MARKER} {suite.countTestCases()}", flush=True)
        return run_suite_json(suite, arguments, started)

    if not EXES:
        parser.error("--exe is required")
    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    return run_suite_json(suite, arguments, started)


if __name__ == "__main__":
    sys.exit(main())
