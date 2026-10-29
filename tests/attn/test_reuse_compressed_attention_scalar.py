#!/usr/bin/env python3
"""P0054 production Reuse/Full-publish scalar acceptance.

Numeric truth comes only from the newly reviewed
``ref/reuse_compressed_attention.py`` and
``ref/compressed_attention_publish.py`` cores. One trace evaluation is cached
per material and shared by the ordinary response, the observing response and
every ``--exe`` executable. The accepted independent Python suites are never
rerun here.

Entry points:
    python3 tests/attn/test_reuse_compressed_attention_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_reuse_compressed_attention_scalar.py --exe <a> --exe <b> --suite contract
    python3 tests/attn/test_reuse_compressed_attention_scalar.py --exe <path> --suite harness --json
    python3 tests/attn/test_reuse_compressed_attention_scalar.py --exe <path> \
        --asan-exe <path> --asan-preload <libasan> --suite parity

Directed API for production-mutant runs:
    import test_reuse_compressed_attention_scalar as t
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
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import reuse_compressed_attention_fixture as fixture  # noqa: E402
import reuse_compressed_attention_numeric as numeric  # noqa: E402

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
_INVOCATION_COUNTER = itertools.count()
VERSION = numeric.VERSION
MARKER = "P0054_REUSE_COMPRESSED_ATTENTION_SCALAR_CASES"
SHAPE = numeric.SHAPE
SHAPE_FULL = numeric.SHAPE_FULL
MODEL_SHAPE = numeric.MODEL_SHAPE
MODEL_SHAPE_FULL = numeric.MODEL_SHAPE_FULL
WINDOW, TOPK, RATIO = numeric.WINDOW, numeric.TOPK, numeric.RATIO
CONTEXT = numeric.CONTEXT
INF16, INF32 = fixture.INF16, fixture.INF32
ERROR_KINDS = numeric.ERROR_KINDS
Case = numeric.Case


def _case(name, material, *, op, trace, variant="correct",
          expected_error=None, external=True, position_override=None):
    return Case(name, op, material, trace=trace, variant=variant,
                expected_error=expected_error, external=external,
                position_override=position_override)


def _invalid(name, material, *, op, variant, trace=True, external=True,
             position_override=None):
    return _case(name, material, op=op, trace=trace, variant=variant,
                 expected_error="invalid_argument", external=external,
                 position_override=position_override)


def build_fixtures():
    fixtures = {}

    # Shared Reuse cases: one material per position feeds ordinary and trace.
    for position in (0, 1, 2, 3, 126, 127, 128, 129):
        material = numeric.reuse_material(position)
        fixtures[f"reuse-p{position}-trace"] = _case(
            f"reuse-p{position}-trace", material, op="reuse", trace=True)
        if position in (0, 3, 129):
            fixtures[f"reuse-p{position}-ordinary"] = _case(
                f"reuse-p{position}-ordinary", material, op="reuse",
                trace=False)

    # Synthetic N=513: more than top-k visible rows, only a representative.
    n513 = numeric.reuse_material(1025, selection_variant=1)
    fixtures["reuse-n513-trace"] = _case(
        "reuse-n513-trace", n513, op="reuse", trace=True)
    fixtures["reuse-n513-ordinary"] = _case(
        "reuse-n513-ordinary", n513, op="reuse", trace=False)

    # Full publish cases, same-input ordinary/trace pairs.
    for position in (0, 1, 2, 3):
        material = numeric.publish_material(position)
        fixtures[f"publish-p{position}-trace"] = _case(
            f"publish-p{position}-trace", material, op="publish", trace=True)
        if position in (0, 3):
            fixtures[f"publish-p{position}-ordinary"] = _case(
                f"publish-p{position}-ordinary", material, op="publish",
                trace=False)

    reuse_base = numeric.reuse_material(3)
    for variant, name in (
            ("bad-input", "reuse-bad-input"),
            ("bad-history", "reuse-bad-history"),
            ("bad-scale", "reuse-bad-scale"),
            ("bad-sink", "reuse-bad-sink"),
            ("bad-weight", "reuse-bad-weight"),
            ("bad-selection-position", "reuse-bad-selection-position"),
            ("bad-selection-visible", "reuse-bad-selection-visible"),
            ("bad-selection-short", "reuse-bad-selection-short"),
            ("bad-selection-long", "reuse-bad-selection-long"),
            ("bad-slot", "reuse-bad-slot"),
            ("bad-order", "reuse-bad-order")):
        fixtures[name] = _invalid(
            name, reuse_base, op="reuse", variant=variant)
    fixtures["reuse-capacity-short"] = _invalid(
        "reuse-capacity-short",
        numeric.reuse_material(3, capacity_rows=1), op="reuse",
        variant="correct")
    for variant in ("short-history", "short-swa", "short-hidden",
                    "short-current", "short-work-candidates",
                    "short-work-indices", "short-work-attention",
                    "short-work-inverse", "short-work-hidden", "alias-work",
                    "alias-selection"):
        name = f"reuse-{variant}"
        fixtures[name] = _invalid(
            name, reuse_base, op="reuse", variant=variant)
    fixtures["reuse-bad-position"] = _invalid(
        "reuse-bad-position", numeric.reuse_material(0), op="reuse",
        variant="bad-position", trace=False, position_override=CONTEXT)
    fixtures["reuse-runtime-failure"] = _case(
        "reuse-runtime-failure", reuse_base, op="reuse", trace=True,
        variant="runtime-failure", expected_error="invalid_argument",
        external=False)
    fixtures["reuse-exhaust"] = _case(
        "reuse-exhaust", dataclasses.replace(reuse_base, budget=1),
        op="reuse", trace=False, variant="exhaust",
        expected_error="runtime_error", external=False)

    publish_base = numeric.publish_material(3)
    for variant in ("bad-input", "bad-pending", "bad-history", "bad-scale",
                    "bad-index-scale", "bad-sink", "bad-weight",
                    "bad-state-position", "short-state-main",
                    "short-state-swa", "short-work-latent",
                    "short-work-new-main", "short-work-runtime-attention",
                    "alias-work", "alias-state", "short-hidden",
                    "short-current", "short-selected", "alias-selected-out"):
        name = f"publish-{variant}"
        fixtures[name] = _invalid(
            name, publish_base, op="publish", variant=variant)
    fixtures["publish-bad-pending-phase"] = _invalid(
        "publish-bad-pending-phase", numeric.publish_material(2),
        op="publish", variant="bad-pending-phase")
    fixtures["publish-bad-position"] = _invalid(
        "publish-bad-position", numeric.publish_material(0), op="publish",
        variant="bad-position", trace=False, position_override=CONTEXT)
    fixtures["publish-runtime-failure"] = _case(
        "publish-runtime-failure", publish_base, op="publish", trace=True,
        variant="runtime-failure", expected_error="invalid_argument",
        external=False)
    fixtures["publish-exhaust"] = _case(
        "publish-exhaust", dataclasses.replace(publish_base, budget=1),
        op="publish", trace=False, variant="exhaust",
        expected_error="runtime_error", external=False)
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
    environment.setdefault("ASAN_OPTIONS", "detect_leaks=1")
    environment.setdefault("UBSAN_OPTIONS", "print_stacktrace=1")
    return environment


class ExecutorFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _save_invocation(exe, cases, stdin_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    exe_path = Path(exe).resolve()
    profile = "asan" if exe_path in ASAN_EXES else "plain"
    try:
        exe_hash = _digest(exe_path.read_bytes())
    except OSError:
        exe_hash = None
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
    metadata = {
        "invocation": serial,
        "cases": [case.name for case in cases],
        "ops": [case.op for case in cases],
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
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n",
                         encoding="utf-8")
    evidence["artifacts"] = metadata
    return metadata


def raw_execution(exe, cases, preload=None, extra=(), timeout=1800):
    """Run cases through one executor and retain raw bytes before decoding."""
    batch = [cases] if isinstance(cases, Case) else list(cases)
    stdin_bytes = "".join(item.line() + "\n" for item in batch).encode()
    binary = Path(exe)
    evidence = {
        "argv": [str(binary), *extra],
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

    try:
        process = subprocess.run(
            [str(binary), *extra], input=stdin_bytes, capture_output=True,
            timeout=timeout, env=launch_env(binary, preload),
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
        _save_invocation(binary, batch, stdin_bytes, evidence)
        raise ExecutorFailure(
            f"executor timed out after {timeout}s: {binary}", evidence
        ) from error
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        _save_invocation(binary, batch, stdin_bytes, evidence)
        raise ExecutorFailure(
            f"cannot run executor {binary}: {error}", evidence) from error

    # Save the complete invocation before the return-code, stderr and parse
    # verdicts so failed or malformed runs retain their raw bytes.
    _save_invocation(binary, batch, stdin_bytes, evidence)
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
        if name in ("state_position", "selection_position",
                    "selection_visible"):
            test.assertEqual(response[name], target, f"{case.name}.{name}")
        else:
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
    def test_reuse_short_positions_ordinary_and_trace(self):
        names = ("reuse-p0-ordinary", "reuse-p0-trace", "reuse-p1-trace",
                 "reuse-p2-trace", "reuse-p3-ordinary", "reuse-p3-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_reuse_window_boundaries(self):
        cases = [FIXTURES[f"reuse-p{position}-trace"]
                 for position in (126, 127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(
                    len(response["candidates"]),
                    (case.material.local_rows + 1
                     + case.material.selected_rows) * SHAPE[3])

    def test_reuse_empty_and_odd_visibility(self):
        cases = [FIXTURES["reuse-p0-trace"], FIXTURES["reuse-p1-trace"],
                 FIXTURES["reuse-p3-trace"]]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(case.material.selected_rows,
                                 min(TOPK, (case.material.position + 1) // 2))

    def test_reuse_synthetic_n513_above_topk(self):
        for name in ("reuse-n513-trace", "reuse-n513-ordinary"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertEqual(case.material.selection_visible, 513)
                self.assertEqual(len(case.material.selected), TOPK)
                self.assertEqual(
                    len(set(case.material.selected)), TOPK)

    def test_reuse_ordinary_and_trace_share_the_same_result(self):
        ordinary = FIXTURES["reuse-p3-ordinary"]
        traced = FIXTURES["reuse-p3-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in ("hidden", "current_kv"):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_reuse_p129_ordinary_matches_trace(self):
        ordinary = FIXTURES["reuse-p129-ordinary"]
        traced = FIXTURES["reuse-p129-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in ("hidden", "current_kv"):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_publish_p3_ordinary_matches_trace(self):
        ordinary = FIXTURES["publish-p3-ordinary"]
        traced = FIXTURES["publish-p3-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in (numeric.PUBLISH_STATE_FIELDS
                     + numeric.PUBLISH_OUTPUT_FIELDS):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_publish_short_chain_ordinary_and_trace(self):
        names = ("publish-p0-ordinary", "publish-p0-trace",
                 "publish-p1-trace", "publish-p2-trace", "publish-p3-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_short_chain_shared_handoff_p0_to_p3(self):
        """Publish then consume the same main prefix and selection in Reuse."""
        state = fixture.runtime_state(0, SHAPE_FULL)
        local_window = []
        head_dim = SHAPE[3]
        for position in range(4):
            publish = _case(
                f"handoff-publish-p{position}",
                numeric.publish_material(position, state=state), op="publish",
                trace=True)
            publish_response = execute_all([publish])[0]
            check_case(self, publish, publish_response)

            visible = publish_response["selection_visible"]
            self.assertEqual(visible, (position + 1) // RATIO)
            self.assertEqual(tuple(publish_response["selected"]),
                             tuple(range(visible)))
            material = numeric.ReuseMaterial(
                shape=SHAPE, position=position, capacity_rows=visible,
                budget=12288, input=fixture.input_token(position, SHAPE),
                swa=tuple(local_window),
                main_packed=tuple(publish_response["main_packed"]),
                main_scales=tuple(publish_response["main_scales"]),
                selection_position=position, selection_visible=visible,
                selected=tuple(publish_response["selected"]),
                params=fixture.reuse_params(SHAPE))
            reuse = _case(
                f"handoff-reuse-p{position}", material, op="reuse", trace=True)
            reuse_response = execute_all([reuse])[0]
            check_case(self, reuse, reuse_response)

            local_window = (list(local_window)
                            + list(reuse_response["current_kv"]))
            keep = (WINDOW - 1) * head_dim
            local_window = local_window[-keep:]
            state = numeric.state_from_payload(publish_response)

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            self.assertNotEqual(tuple(case.material.shape), MODEL_SHAPE)
            self.assertNotEqual(tuple(case.material.shape), MODEL_SHAPE_FULL)


class ContractTests(unittest.TestCase):
    def test_reuse_external_rejections_are_atomic(self):
        names = ("reuse-bad-input", "reuse-bad-history", "reuse-bad-scale",
                 "reuse-bad-sink", "reuse-bad-weight",
                 "reuse-bad-selection-position",
                 "reuse-bad-selection-visible",
                 "reuse-bad-selection-short", "reuse-bad-selection-long",
                 "reuse-bad-slot", "reuse-bad-order")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["state"], 0)
                self.assertEqual(response["workspace"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)
                self.assertEqual(response["tail"], 1)

    def test_reuse_capacity_and_storage_probes_are_rejected(self):
        names = ("reuse-capacity-short", "reuse-short-history",
                 "reuse-short-swa", "reuse-short-hidden",
                 "reuse-short-current", "reuse-short-work-candidates",
                 "reuse-short-work-indices", "reuse-short-work-attention",
                 "reuse-short-work-inverse", "reuse-short-work-hidden",
                 "reuse-alias-work", "reuse-alias-selection")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace"], 0)

    def test_reuse_runtime_failure_and_exhaustion(self):
        for name in ("reuse-runtime-failure", "reuse-exhaust"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["state"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)
                self.assertEqual(response["tail"], 1)

    def test_publish_external_and_storage_rejections_are_atomic(self):
        names = ("publish-bad-position", "publish-bad-input", "publish-bad-pending",
                 "publish-bad-pending-phase", "publish-bad-history",
                 "publish-bad-scale", "publish-bad-index-scale",
                 "publish-bad-sink", "publish-bad-weight",
                 "publish-bad-state-position", "publish-short-state-main",
                 "publish-short-state-swa", "publish-short-work-latent",
                 "publish-short-work-new-main",
                 "publish-short-work-runtime-attention",
                 "publish-alias-work", "publish-alias-state",
                 "publish-short-hidden", "publish-short-current",
                 "publish-short-selected", "publish-alias-selected-out")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["state"], 0)
                self.assertEqual(response["workspace"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)
                self.assertEqual(response["tail"], 1)

    def test_publish_runtime_failure_and_exhaustion(self):
        for name in ("publish-runtime-failure", "publish-exhaust"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)
                self.assertEqual(response["tail"], 1)

    def test_publish_descriptor_borrows_the_formal_buffer(self):
        case = FIXTURES["publish-p3-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["selection_position"], 3)
        self.assertEqual(response["selection_visible"], 2)
        self.assertEqual(tuple(response["selected"]), (0, 1))

    def test_success_reference_rejection_cannot_pass_parity(self):
        case = FIXTURES["reuse-p3-trace"]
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
            raise RuntimeError("P0054 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0054 skip control")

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
                         "--case", "p3"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe", str(EXES[0]),
                         "--suite", "harness", "--case", "p3"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe",
                         "/nonexistent/other", "--asan-preload",
                         "/tmp/libasan.so", "--suite", "harness",
                         "--case", "p3"])

    def test_fake_executables_are_detected(self):
        sample = FIXTURES["reuse-p3-trace"]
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
        case = FIXTURES["reuse-p3-trace"]
        material = dataclasses.replace(
            case.material, input=(0x10000,) + case.material.input[1:])
        with self.assertRaises(ValueError):
            Case("too-wide", "reuse", material, trace=True).line()

    def test_malformed_requests_exit_nonzero(self):
        sample = FIXTURES["reuse-p3-trace"]
        line = sample.line()
        header, _, payload = line.partition(" : ")
        fields = payload.split(" ; ")
        shape = sample.material.token()

        def joined(parts):
            return header + " : " + " ; ".join(parts)

        tokens = header.split(" ")
        malformed = (
            line.replace(VERSION, "reuse-compressed-attention-v0", 1),
            line.replace("op=reuse", "op=other", 1),
            line.replace(f"shape={shape}", "shape=32x32x1x65x1x32", 1),
            line.replace(f"shape={shape}", "shape=32x32x1x64x1x32x1", 1),
            line.replace(f"shape={shape}", "shape=64x64x1x64x1x32", 1),
            line.replace("trace=1", "trace=2", 1),
            line.replace("variant=correct", "variant=bogus", 1),
            line.replace("capacity=2", "capacity=abc", 1),
            line.replace("budget=12288", "budget=abc", 1),
            line.replace("position=3", "position=-1", 1),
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
                self.assertIn("reuse_compressed_attention_exec:",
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
            "reuse-p3-trace"])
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
                "reuse-p3-trace", "--json", "--artifacts", directory])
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
            self.assertEqual(record["cases"], ["reuse-p3-trace"])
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
            # A successful run has empty stderr; its hash still covers it.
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
            "publish-p3-ordinary"])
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
        description="P0054 Reuse/publish production acceptance")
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
