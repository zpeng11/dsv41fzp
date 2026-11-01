#!/usr/bin/env python3
"""P0059 production Reindex main-attention scalar acceptance.

Numeric truth comes only from the reviewed upper reference
``ref/reindex_attention.py`` through ``reindex_attention_numeric.trace_reference``.
One observed evaluation is cached per material and reused by the ordinary
response, the trace response and every ``--exe`` executable.  The accepted
reference suite and its independent expectation module are never run; the
fixture module is imported only for its encoded material generators.

The executor wire is ``reindex-attention-v1``: one request and one response per
line, a fixed nine-token header (including explicit pool position and visible
rows), `` ; `` separated fields, lowercase contiguous hex and a trailing
``blocks`` payload.  ``reindex_attention_numeric`` is the only place that knows
the payload syntax; execution, raw-artifact capture and unittest routing stay
independent of it.

A library rejection is a completed response (exit code zero) carrying an
``err`` line.  It passes only a designated rejection case; a success case that
receives ``err`` fails.  Protocol and executor faults exit non-zero with no
stdout.  Raw requests, stdout, stderr, return codes and identities are archived
when ``--artifacts`` is given.

Entry points:
    python3 tests/attn/test_reindex_attention_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_reindex_attention_scalar.py --exe <a> --exe <b> --suite all
    python3 tests/attn/test_reindex_attention_scalar.py --exe <asan> \\
        --asan-exe <asan> --asan-preload <libasan.so> --suite all --json \\
        --artifacts <newdir>

Reusable directed API for production-mutant runs:
    import test_reindex_attention_scalar as t
    case = t.FIXTURES["private-p7-trace"]
    response, evidence = t.raw_execution(mutant_exe, case)
    t.check(case, response)
    t.numeric_mismatches(case, response)
"""

import argparse
import contextlib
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

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import reindex_attention_numeric as numeric  # noqa: E402

MARKER = "P0059_REINDEX_ATTENTION_SCALAR_CASES"
SUMMARY_MARKER = "P0059_REINDEX_ATTENTION_SCALAR_CASES_SUMMARY"
DRIVER_PATH = Path(__file__).resolve()
VERSION = numeric.VERSION
CONTEXT = numeric.CONTEXT
ERROR_KINDS = numeric.ERROR_KINDS
OUTPUT_FIELDS = numeric.OUTPUT_FIELDS
TRACE_FIELDS = numeric.TRACE_FIELDS
FLAGS = numeric.FLAGS
Case = numeric.Case
Material = numeric.Material
SHAPE = numeric.SHAPE
WIDE_SHAPE = numeric.WIDE_SHAPE
LARGE_SHAPE = numeric.LARGE_SHAPE
MODEL_SHAPE = numeric.MODEL_SHAPE
ONE_HEAD_WIDE = (32, 32, 1, 96, 2, 32, 1, 96)

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SOURCE_IDENTITIES = {}
EXE_IDENTITIES = {}
_INVOCATION_COUNTER = itertools.count()

DEFAULT_IDENTITY_PATHS = (
    DRIVER_PATH,
    ROOT / "tests" / "attn" / "reindex_attention_numeric.py",
    ROOT / "tests" / "attn" / "reindex_attention_exec.cpp",
    ROOT / "tests" / "attn" / "reindex_attention_fixture.py",
    ROOT / "tests" / "attn" / "ratio1_attention_fixture.py",
    ROOT / "tests" / "attn" / "candidate_indexer_fixture.py",
    ROOT / "ref" / "reindex_attention.py",
    ROOT / "ref" / "reindex_indexer.py",
    ROOT / "ref" / "_reuse_compressed_attention_core.py",
    ROOT / "include" / "df" / "attn" / "reindex_attention.h",
    ROOT / "include" / "df" / "attn" / "reindex_indexer.h",
    ROOT / "include" / "df" / "attn" / "candidate_pool.h",
    ROOT / "include" / "df" / "attn" / "full_indexer.h",
    ROOT / "include" / "df" / "attn" / "sparse_attention.h",
    ROOT / "include" / "df" / "core" / "attention_projection.h",
    ROOT / "include" / "df" / "core" / "attention_output_projection.h",
    ROOT / "include" / "df" / "core" / "rope.h",
    ROOT / "src" / "attn" / "reindex_attention.cpp",
    ROOT / "src" / "attn" / "reindex_attention_detail.h",
    ROOT / "src" / "attn" / "reindex_indexer.cpp",
    ROOT / "src" / "attn" / "reindex_indexer_detail.h",
    ROOT / "src" / "attn" / "compressed_attention_core.cpp",
    ROOT / "src" / "attn" / "candidate_indexer.cpp",
    ROOT / "src" / "attn" / "full_indexer.cpp",
    ROOT / "src" / "attn" / "attn_preflight.h",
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


def read_report(path):
    """Read one JSON summary/report produced by ``--json`` or ``--artifacts``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_fixtures():
    fixtures = {}

    def add(name, material_value, trace, variant="correct",
            expected_error=None, external=True, call_position=None,
            numeric_check=True, note=""):
        if name in fixtures:
            raise AssertionError(f"duplicate fixture {name}")
        fixtures[name] = Case(
            name, material_value, trace=trace, variant=variant,
            expected_error=expected_error, external=external,
            call_position=call_position, numeric=numeric_check, note=note)

    def add_pair(label, material_value, **options):
        add(f"{label}-ordinary", material_value, False, **options)
        add(f"{label}-trace", material_value, True, **options)

    for position in (0, 1, 2, 7, 8):
        material_value = numeric.material(position=position)
        add_pair(f"private-p{position}", material_value)

    for position in (126, 127, 128, 129):
        material_value = numeric.material(position=position)
        add(f"private-window-p{position}-trace", material_value, True,
            note="full local window and first overflow")

    for position in (510, 511, 512):
        material_value = numeric.material(position=position, offset=0,
                                          early_index=True)
        add(f"private-p{position}-n{position + 1}-trace", material_value, True,
            note="ratio-1 history at the selection cap")

    material_value = numeric.material(position=511, offset=0,
                                      early_index=True)
    add("private-p511-n512-ordinary", material_value, False)
    qr_material = numeric.material(position=512, mutation=True)
    add("private-qr-p512-trace", qr_material, True,
        note="reviewed mutation=True retrieval prefix for the qr cross-wire "
             "class")

    mutation_material = numeric.material(position=7, mutation=True)
    add("private-mutation-p7-trace", mutation_material, True,
        note="balanced mutation=True main-KV consumption baseline")

    material_value = numeric.material(position=520, early_index=True)
    add_pair("private-pool-p520", material_value)

    material_value = numeric.material(shape=WIDE_SHAPE, position=7)
    add_pair("wide-p7", material_value)

    material_value = numeric.material(shape=ONE_HEAD_WIDE, position=7)
    add_pair("one-head-wide-p7", material_value)

    material_value = numeric.extreme_material(position=3)
    add("private-inf-nan-p3-trace", material_value, True,
        note="legal final hidden Inf/NaN")

    add("private-noncontiguous-trace", numeric.noncontiguous_material(), True,
        note="real cropped N=16386 pool; excluded rows carry illegal payload; "
             "one actual upper-reference query and pool score pass")
    add("private-guarded-large-pool-ordinary", numeric.guarded_material(),
        False, variant="guarded-history", numeric_check=False,
        note="end-aligned native PROT_NONE read-domain probe; counts only")

    base = numeric.material(position=7)
    errors = (
        ("bad-input", "invalid_argument", True, None, True),
        ("bad-history", "invalid_argument", True, None, False),
        ("bad-scale", "invalid_argument", True, None, False),
        ("bad-index-scale", "invalid_argument", True, None, False),
        ("bad-sink", "invalid_argument", True, None, False),
        ("bad-weight", "invalid_argument", True, None, False),
        ("bad-position", "invalid_argument", True, CONTEXT, False),
        ("bad-metadata", "invalid_argument", True, None, True),
        ("short-hidden", "invalid_argument", True, None, False),
        ("short-current", "invalid_argument", True, None, False),
        ("short-selected", "invalid_argument", True, None, False),
        ("alias-work", "invalid_argument", True, None, False),
        ("alias-selected", "invalid_argument", True, None, False),
        ("alias-out", "invalid_argument", True, None, False),
        ("late-failure", "invalid_argument", False, None, True),
        ("runtime-failure", "invalid_argument", False, None, True),
    )
    for variant, kind, external, position, traced in errors:
        note = ("post-preflight rejection and no formal/trace publication; "
                "deep stage reach is owned by the C++ contract"
                if variant == "late-failure" else "")
        add(f"{variant}-ordinary", base, False, variant=variant,
            expected_error=kind, external=external, call_position=position,
            note=note)
        if traced:
            add(f"{variant}-trace", base, True, variant=variant,
                expected_error=kind, external=external,
                call_position=position, note=note)

    pool_base = numeric.material(position=16)
    pool_errors = (
        ("bad-pool-position",
         numeric.replace(pool_base, pool_position=17)),
        ("bad-pool-visible",
         numeric.replace(pool_base, pool_visible=18)),
        ("bad-pool-count",
         numeric.replace(pool_base, blocks=(0, 1))),
        ("bad-pool-duplicate",
         numeric.replace(pool_base, blocks=(0, 0, 2))),
        ("bad-pool-descending",
         numeric.replace(pool_base, blocks=(1, 0, 2))),
        ("bad-pool-out-of-range",
         numeric.replace(pool_base, blocks=(0, 1, 3))),
        ("bad-pool-negative",
         numeric.replace(pool_base, blocks=(-1, 1, 2))),
    )
    for variant, material_value in pool_errors:
        add(f"{variant}-ordinary", material_value, False, variant=variant,
            expected_error="invalid_argument")

    latest = numeric.replace(numeric.noncontiguous_material(),
                             blocks=tuple(range(2048)))
    add("bad-pool-latest-ordinary", latest, False, variant="bad-pool-latest",
        expected_error="invalid_argument", note="latest block is absent")

    add("bad-pool-main-scale-ordinary", base, False,
        variant="bad-pool-main-scale", expected_error="invalid_argument")
    add("bad-pool-index-scale-ordinary", base, False,
        variant="bad-pool-index-scale", expected_error="invalid_argument")

    exhaust = numeric.replace(base, budget=1)
    add("exhaust-ordinary", exhaust, False, variant="exhaust",
        expected_error="runtime_error", external=False)
    add("exhaust-trace", exhaust, True, variant="exhaust",
        expected_error="runtime_error", external=False)
    return fixtures


FIXTURES = build_fixtures()


def protocol_identity():
    return {
        "version": VERSION,
        "max_request_bytes": numeric.MAX_REQUEST_BYTES,
        "shapes": ["x".join(str(value) for value in shape)
                   for shape in (SHAPE, WIDE_SHAPE, ONE_HEAD_WIDE,
                                 LARGE_SHAPE, MODEL_SHAPE)],
        "variants": sorted({case.variant for case in FIXTURES.values()}),
        "payload": list(numeric.PAYLOAD_NAMES),
        "output_fields": list(OUTPUT_FIELDS),
        "trace_fields": list(TRACE_FIELDS),
        "rejections": sorted({case.variant for case in FIXTURES.values()
                              if case.rejection}),
    }


def _validate_response(case, response):
    if not isinstance(response, dict):
        raise AssertionError(f"{case.name}: response is not a mapping")
    for flag in FLAGS:
        if flag not in response:
            raise AssertionError(f"{case.name}: missing flag {flag}")
    if response["readonly_changed"] != 0:
        raise AssertionError(f"{case.name}: read-only material changed")
    if response["tail_intact"] != 1:
        raise AssertionError(f"{case.name}: output tails differ")
    if response["mxcsr_changed"] != 0:
        raise AssertionError(f"{case.name}: MXCSR changed")
    if "error" in response:
        if response["formal_changed"] != 0:
            raise AssertionError(f"{case.name}: rejection wrote formal output")
        if response["trace_changed"] != 0:
            raise AssertionError(f"{case.name}: rejection wrote trace output")
        return
    if response["formal_changed"] != 1:
        raise AssertionError(f"{case.name}: formal output was not committed")
    if response["trace_changed"] != int(case.trace):
        raise AssertionError(f"{case.name}: trace write flag differs")


def parse(case, line):
    response = numeric.parse(case, line)
    _validate_response(case, response)
    return response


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


def _save_invocation(exe, cases, request_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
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
    request_path.write_bytes(request_bytes)
    stdout_path.write_bytes(stdout_bytes)
    stderr_path.write_bytes(stderr_bytes)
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
        "protocol": protocol_identity(),
        "driver": str(DRIVER_PATH),
        "driver_sha256": _digest(DRIVER_PATH),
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
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n",
                         encoding="utf-8")
    evidence["artifacts"] = metadata
    return metadata


def _raw_probe(exe, case, request, preload=None, timeout=120):
    """Run one arbitrary request and archive its raw invocation evidence."""
    binary = Path(exe)
    evidence = {
        "argv": [str(binary)],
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
            [str(binary)], input=request, capture_output=True, timeout=timeout,
            env=launch_env(binary, preload))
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
        _save_invocation(binary, [case], request, evidence)
        raise
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        _save_invocation(binary, [case], request, evidence)
        raise
    _save_invocation(binary, [case], request, evidence)
    return process


def raw_execution(exe, cases, preload=None, extra=(), timeout=3600):
    """Run cases through one executor and retain raw bytes before decoding."""
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    if not batch:
        return []
    request_bytes = b"".join(
        (case.line() + "\n").encode("utf-8") for case in batch)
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
            [str(binary), *extra], input=request_bytes, capture_output=True,
            timeout=timeout, env=launch_env(binary, preload))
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
        _save_invocation(binary, batch, request_bytes, evidence)
        raise ExecutorFailure(
            f"executor timed out after {timeout}s: {binary}", evidence
        ) from error
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        _save_invocation(binary, batch, request_bytes, evidence)
        raise ExecutorFailure(
            f"cannot run executor {binary}: {error}", evidence) from error

    # Save the complete invocation before return-code, stderr and parse
    # verdicts so failed or malformed runs retain their raw bytes.
    _save_invocation(binary, batch, request_bytes, evidence)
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
    lines = stdout_text.splitlines()
    if len(lines) != len(batch):
        raise ExecutorFailure(
            f"expected {len(batch)} responses, got {len(lines)}", evidence)
    try:
        responses = [parse(case, line) for case, line in zip(batch, lines)]
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise ExecutorFailure(str(error), evidence) from error
    evidence["responses"] = responses
    return (responses[0] if single else responses), evidence


def execute(exe, cases, preload=None, extra=(), timeout=3600):
    return raw_execution(exe, cases, preload, extra, timeout)[0]


def response_equal(first, second):
    if set(first) != set(second):
        return False
    for name, value in first.items():
        if name == "hidden":
            if not numeric.field_equal("hidden", value, second[name]):
                return False
        elif value != second[name]:
            return False
    return True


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
    if isinstance(actual, int) or isinstance(wanted, int):
        test.fail(f"{label}: {actual!r} != {wanted!r}")
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def _check_counts(test, case, response):
    test.assertNotIn("error", response, response)
    for name, count in numeric.expected_counts(case.material, case.trace).items():
        test.assertEqual(len(response[name]), count, f"{case.name}.{name}")
    test.assertEqual(response["n"], len(response["selected"]), case.name)
    test.assertEqual(response["selection_position"], case.material.position,
                     case.name)
    test.assertEqual(response["selection_visible"], case.material.rows,
                     case.name)
    slots = set(numeric.pool_slots(case.material))
    test.assertTrue(set(response["selected"]).issubset(slots), case.name)


def check_case(test, case, response):
    """Assert either the designated rejection or full upper-reference equality."""
    wanted = numeric.expected_case(case) if case.numeric or case.rejection else None
    if wanted is not None and "error" in wanted:
        test.assertIn("error", response, response)
        allowed = wanted["error"]
        if isinstance(allowed, str):
            allowed = (allowed,)
        test.assertIn(response["error"], allowed, response)
        test.assertEqual(response.get("formal_changed"), 0, response)
        test.assertEqual(response.get("trace_changed"), 0, response)
        if wanted.get("workspace_changed") is not None:
            test.assertEqual(response.get("workspace_changed"),
                             wanted["workspace_changed"], response)
        return
    if not case.numeric:
        _check_counts(test, case, response)
        return
    test.assertNotIn("error", response, response)
    for name in OUTPUT_FIELDS:
        test.assertIn(name, response, case.name)
        if not numeric.field_equal(name, response[name], wanted[name]):
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    if case.trace:
        for name in TRACE_FIELDS:
            test.assertIn(name, response, case.name)
            if not numeric.field_equal(name, response[name], wanted[name]):
                compare(test, f"{case.name}.{name}", response[name], wanted[name])
    test.assertEqual(response["n"], len(wanted["selected"]), case.name)
    for name, count in numeric.expected_counts(case.material, case.trace).items():
        test.assertEqual(len(response[name]), count, f"{case.name}.{name}")


def check(case, response):
    """Standalone check for directed mutant runs."""
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    """Return differing numeric fields; raise if the case did not complete."""
    if not case.numeric:
        raise AssertionError(f"{case.name}: case has no numeric expectation")
    wanted = numeric.expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    fields = list(OUTPUT_FIELDS) + (list(TRACE_FIELDS) if case.trace else [])
    return [name for name in fields
            if not numeric.field_equal(name, response.get(name), wanted[name])]


class ParityTests(unittest.TestCase):
    def test_private_positions_ordinary_and_trace(self):
        names = tuple(f"private-p{position}-{kind}"
                      for position in (0, 1, 2, 7, 8)
                      for kind in ("ordinary", "trace"))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_window_boundaries_keep_ratio1_row_counts(self):
        names = tuple(f"private-window-p{position}-trace"
                      for position in (126, 127, 128, 129))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                local_rows = min(case.material.position, numeric.WINDOW - 1)
                self.assertEqual(
                    len(response["candidates"]),
                    (local_rows + 1 + len(response["selected"])) *
                    case.material.shape[3])

    def test_selection_boundaries_and_above_topk(self):
        names = (
            "private-p510-n511-trace", "private-p511-n512-trace",
            "private-p512-n513-trace", "private-p511-n512-ordinary",
            "private-qr-p512-trace",
        )
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(len(response["selected"]),
                                 min(numeric.TOPK, case.material.rows))
                self.assertEqual(response["selection_visible"],
                                 case.material.rows)

    def test_candidate_pool_selection_is_global_and_ordered(self):
        case = FIXTURES["private-pool-p520-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["selection_visible"], 521)
        self.assertEqual(len(response["selected"]), numeric.TOPK)
        self.assertEqual(tuple(sorted(set(response["selected"]))),
                         response["selected"])
        self.assertTrue(set(response["selected"]).issubset(
            set(numeric.pool_slots(case.material))))

    def test_wide_and_one_head_shapes(self):
        for name in ("wide-p7-ordinary", "wide-p7-trace",
                     "one-head-wide-p7-ordinary", "one-head-wide-p7-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                shape = case.material.shape
                self.assertEqual(len(response["hidden"]), shape[0])
                self.assertEqual(len(response["current_kv"]), shape[3])
                if case.trace:
                    self.assertEqual(len(response["qr"]), shape[1])
                    self.assertEqual(len(response["rotated_q"]),
                                     shape[2] * shape[3])
                    self.assertEqual(len(response["attention"]),
                                     shape[2] * shape[3])

    def test_final_hidden_accepts_legal_inf_and_nan(self):
        case = FIXTURES["private-inf-nan-p3-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        hidden = response["hidden"]
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in hidden))
        self.assertTrue(any(numeric.is_bf16_nan(bits) for bits in hidden))

    def test_mutation_and_qr_fixtures_have_correct_baseline(self):
        for name in ("private-mutation-p7-trace", "private-qr-p512-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertEqual(len(response["hidden"]),
                                 case.material.shape[0])
                self.assertEqual(len(response["current_kv"]),
                                 case.material.shape[3])

    def test_ordinary_and_trace_share_the_same_material(self):
        ordinary = FIXTURES["private-p7-ordinary"]
        traced = FIXTURES["private-p7-trace"]
        self.assertIs(ordinary.material, traced.material)
        responses = execute_all([ordinary, traced])
        for case, response in zip((ordinary, traced), responses):
            check_case(self, case, response)
        for name in OUTPUT_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)

    def test_upper_reference_is_computed_once_per_material(self):
        cases = [FIXTURES["private-p7-ordinary"],
                 FIXTURES["private-p7-trace"]]
        before = numeric.trace_reference.cache_info()
        for case in cases:
            numeric.expected_case(case)
        after = numeric.trace_reference.cache_info()
        self.assertGreaterEqual(after.hits - before.hits, 1)

    def test_noncontiguous_pool_uses_true_global_slots(self):
        case = FIXTURES["private-noncontiguous-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["selection_visible"], 16386)
        self.assertEqual(len(response["selected"]), numeric.TOPK)
        self.assertEqual(response["selected"], tuple(range(8, 8 + numeric.TOPK)))
        self.assertNotIn(0, response["selected"])


class ContractTests(unittest.TestCase):
    def _run(self, names):
        cases = [FIXTURES[name] for name in names]
        return list(zip(cases, execute_all(cases)))

    def test_external_rejections_are_atomic(self):
        names = tuple(f"{variant}-ordinary"
                      for variant in (
                          "bad-input", "bad-history", "bad-scale",
                          "bad-index-scale", "bad-sink", "bad-weight",
                          "bad-position", "bad-metadata", "short-hidden",
                          "short-current", "short-selected", "alias-work",
                          "alias-selected", "alias-out"))
        names += ("bad-input-trace", "bad-metadata-trace")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_pool_metadata_rejections(self):
        names = ("bad-pool-position-ordinary", "bad-pool-visible-ordinary",
                 "bad-pool-count-ordinary", "bad-pool-duplicate-ordinary",
                 "bad-pool-descending-ordinary",
                 "bad-pool-out-of-range-ordinary",
                 "bad-pool-negative-ordinary", "bad-pool-latest-ordinary")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["formal_changed"], 0)

    def test_pooled_scale_rejections(self):
        names = ("bad-scale-ordinary", "bad-index-scale-ordinary",
                 "bad-pool-main-scale-ordinary",
                 "bad-pool-index-scale-ordinary")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)

    def test_runtime_failures_publish_no_formal_result(self):
        """Rejection is post-preflight; deep stage reach is not claimed here."""
        names = ("late-failure-ordinary", "late-failure-trace",
                 "runtime-failure-ordinary", "runtime-failure-trace")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertFalse(case.external)
                if case.variant == "late-failure":
                    self.assertEqual(
                        response["workspace_changed"], 1,
                        "late failure was rejected before any workspace write")

    def test_certification_exhaustion_is_runtime(self):
        for name in ("exhaust-ordinary", "exhaust-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertEqual(response["error"], "runtime_error")
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_three_formal_roles_commit_together(self):
        case = FIXTURES["private-p7-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        for name in OUTPUT_FIELDS:
            self.assertIn(name, response)
        self.assertEqual(response["selection_position"], case.material.position)
        self.assertEqual(response["selection_visible"], case.material.rows)
        self.assertEqual(response["n"], len(response["selected"]))

    def test_guarded_large_history_read_domain(self):
        case = FIXTURES["private-guarded-large-pool-ordinary"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["selection_visible"], 16386)
        self.assertEqual(len(response["selected"]), numeric.TOPK)
        self.assertTrue(set(response["selected"]).issubset(
            set(numeric.pool_slots(case.material))))


FAKE_SCRIPT = """#!/usr/bin/env python3
import os
import signal
import sys

mode = {mode!r}
payload = open({payload!r}, encoding="utf-8").read().rstrip("\\n")
data = sys.stdin.read()
lines = [line for line in data.splitlines() if line]
if mode == "crash":
    os.kill(os.getpid(), signal.SIGSEGV)
elif mode == "exit":
    print(payload)
    sys.exit(3)
elif mode == "stderr":
    print(payload)
    sys.stderr.write("noise")
elif mode == "garbage":
    print("not-the-protocol")
elif mode == "drop":
    pass
elif mode == "extra":
    print(payload)
    print(payload)
elif mode == "short":
    print(payload[:-1])
elif mode == "missing":
    print(payload.rsplit(" ; ", 1)[0])
elif mode == "drift":
    for _ in lines:
        print(payload)
    with open(__file__, "ab") as stream:
        stream.write(b"\\n# drift\\n")
elif mode == "mismatch":
    marker = payload.find(" ; hidden=")
    start = payload.find("=", marker) + 1
    chars = list(payload)
    chars[start] = "0" if chars[start] != "0" else "1"
    print("".join(chars))
else:
    for _ in lines:
        print(payload)
"""


def public_short_request_chars(shape=MODEL_SHAPE, position=7):
    """Count one full-model short-N request line without building its payload."""
    dim, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
    rows = position + 1
    local = min(position, numeric.WINDOW - 1)
    middle = groups * o_rank
    return (
        dim * 4 + local * head_dim * 4
        + rows * head_dim // 2 * 2 + rows * head_dim // 16 * 2
        + rows * index_dim // 2 * 2 + rows * index_dim // 32 * 2
        + q_rank * 4 + head_dim * 4 + index_heads * dim * 4
        + q_rank * dim * 2 + (q_rank // 32) * (dim // 32) * 2
        + heads * head_dim * q_rank * 2
        + (heads * head_dim // 32) * (q_rank // 32) * 2
        + head_dim * dim * 2 + (head_dim // 32) * (dim // 32) * 2
        + dim * middle * 2 + (dim // 32) * (middle // 32) * 2
        + o_rank * heads * head_dim * 4
        + index_heads * index_dim * q_rank * 2
        + (index_heads * index_dim // 32) * (q_rank // 32) * 2
        + heads * 8 + 8
    )


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0059 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0059 skip control")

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
            (EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES,
             EXE_IDENTITIES) = saved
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
                with _patched_environ({"LD_PRELOAD": "/existing.so"}):
                    environment = launch_env(marked)
            finally:
                ASAN_EXES, ASAN_PRELOAD = saved
        self.assertEqual(environment["LD_PRELOAD"],
                         f"{library}:/existing.so")
        self.assertIn("ASAN_OPTIONS", environment)
        self.assertIn("UBSAN_OPTIONS", environment)

    def test_asan_arguments_require_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fake"
            library = Path(directory) / "libasan.so"
            fake.write_text("")
            library.write_text("")
            for arguments in (
                    ["--exe", str(fake), "--asan-preload", str(library),
                     "--suite", "harness", "--case", "no-match"],
                    ["--exe", str(fake), "--asan-exe", str(fake),
                     "--suite", "harness", "--case", "no-match"],
                    ["--asan-exe", str(fake), "--asan-preload",
                     str(Path(directory) / "missing"),
                     "--suite", "harness", "--case", "no-match"]):
                with self.assertRaises(SystemExit):
                    self.invoke(arguments)

    def test_missing_executable_and_bad_runs(self):
        class WireNamesOnly:
            qr = ()
            rotated_q = ()
            candidates = ()
            indices = ()
            attention = ()
            inverse = ()

        with self.assertRaises(AttributeError):
            numeric._trace_observation(WireNamesOnly())

        class NamedTrace:
            qr_bf16 = (0x7FC0,)
            rotated_q_bf16 = (0x3F80,)
            candidates_bf16 = (0x3F80,)
            indices = (-1,)
            attention_bf16 = (0x3F80,)
            inverse_bf16 = (0x3F80,)

        self.assertEqual(
            numeric._trace_observation(NamedTrace()),
            {"qr": (0x7FC0,), "rotated_q": (0x3F80,),
             "candidates": (0x3F80,), "indices": (-1,),
             "attention": (0x3F80,), "inverse": (0x3F80,)})

        case = FIXTURES["private-p7-trace"]
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaises(ExecutorFailure):
                execute(missing, case)
            raw = _raw_response(case)
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            for mode in ("crash", "exit", "stderr", "garbage", "drop",
                         "extra", "short", "missing"):
                path = Path(directory) / mode
                path.write_text(_fake_source(payload, mode))
                path.chmod(0o755)
                with self.subTest(mode=mode):
                    with self.assertRaises(ExecutorFailure) as caught:
                        execute(path, case)
                    evidence = caught.exception.evidence
                    if mode == "crash":
                        self.assertLess(evidence["returncode"], 0)
                    elif mode == "exit":
                        self.assertEqual(evidence["returncode"], 3)
                        self.assertTrue(evidence["stdout_bytes"])
                    elif mode == "stderr":
                        self.assertEqual(evidence["returncode"], 0)
                        self.assertEqual(evidence["stderr_bytes"], b"noise")
                    else:
                        self.assertEqual(evidence["returncode"], 0)
                        self.assertEqual(evidence["stderr_bytes"], b"")
            path = Path(directory) / "mismatch"
            path.write_text(_fake_source(payload, "mismatch"))
            path.chmod(0o755)
            response = execute(path, case)
            self.assertNotIn("error", response)
            with self.assertRaises(AssertionError):
                check(case, response)

    def test_artifacts_capture_raw_bytes_and_identity(self):
        global ARTIFACTS
        self.assertTrue(EXES)
        saved = ARTIFACTS
        case = FIXTURES["private-p7-trace"]
        try:
            with tempfile.TemporaryDirectory() as directory:
                ARTIFACTS = Path(directory)
                execute(EXES[0], case)
                records = [json.loads(path.read_text())
                           for path in sorted(ARTIFACTS.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(record["cases"], ["private-p7-trace"])
                self.assertEqual(record["returncode"], 0)
                self.assertFalse(record["timeout"])
                self.assertIsNotNone(record["exe_sha256"])
                self.assertIsNotNone(record["driver_sha256"])
                self.assertEqual(record["protocol"]["version"], VERSION)
                for stem in ("stdin", "stdout", "stderr"):
                    path = Path(record[f"{stem}_file"])
                    data = path.read_bytes()
                    self.assertEqual(_digest_bytes(data),
                                     record[f"{stem}_sha256"])
                self.assertGreater(Path(record["stdin_file"]).stat().st_size,
                                   0)
                self.assertGreater(Path(record["stdout_file"]).stat().st_size,
                                   0)
                self.assertEqual(Path(record["stderr_file"]).read_bytes(), b"")
        finally:
            ARTIFACTS = saved

    def test_failure_cannot_be_checked_as_success(self):
        case = FIXTURES["bad-input-ordinary"]
        response = {
            "n": 1,
            "workspace_changed": 0,
            "formal_changed": 1,
            "trace_changed": 1,
            "readonly_changed": 0,
            "tail_intact": 1,
            "mxcsr_changed": 0,
            "hidden": (0,) * SHAPE[0],
            "current_kv": (0,) * SHAPE[3],
            "selected": (0,),
            "selection_position": 7,
            "selection_visible": 8,
        }
        with self.assertRaises(AssertionError):
            check(case, response)

    def test_response_equal_classifies_only_legal_hidden_nan(self):
        def response(hidden, **changes):
            value = {
                "n": 1,
                "workspace_changed": 1,
                "formal_changed": 1,
                "trace_changed": 1,
                "readonly_changed": 0,
                "tail_intact": 1,
                "mxcsr_changed": 0,
                "hidden": hidden,
                "current_kv": (0x3F80,),
                "selected": (0,),
                "selection_position": 7,
                "selection_visible": 8,
            }
            value.update(changes)
            return value

        self.assertTrue(response_equal(
            response((0x7FC0, 0xFFC1, 0x3F80)),
            response((0xFFC1, 0x7FC0, 0x3F80))))
        self.assertFalse(response_equal(
            response((0x17FC0,)), response((0x7FC0,))))
        self.assertFalse(response_equal(
            response((0x7F80,)), response((0x7FC0,))))
        self.assertFalse(response_equal(
            response((0x3F80,)), response((0x3F81,))))
        self.assertFalse(response_equal(
            response((0x0000,)), response((0x8000,))))
        self.assertFalse(response_equal(
            response((0x7FC0,)), response((0x7FC0,), trace_changed=0)))

    def test_no_match_and_partial_filters_are_nonzero(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "__p0059_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "private_p7_trace", "--case", "__p0059_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_fixture_filter_respects_suite(self):
        for suite, expected in (("parity", 2), ("contract", 0),
                                ("harness", 2)):
            code, output, _ = self.invoke([
                "--exe", str(EXES[0]), "--suite", suite, "--case",
                "bad-input-ordinary"])
            self.assertEqual(code, expected, suite)
            if expected == 2:
                self.assertIn(f"{MARKER} 0", output)

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run_suite(unittest.TestSuite([case]))
                self.assertEqual(code, 1)

    def test_json_summary(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "harness", "--case",
            "artifacts_capture", "--json"])
        self.assertEqual(code, 0)
        summaries = [line for line in output.splitlines()
                     if line.startswith(SUMMARY_MARKER + " ")]
        self.assertEqual(len(summaries), 1)
        summary = json.loads(summaries[0][len(SUMMARY_MARKER) + 1:])
        self.assertEqual(summary["marker"], SUMMARY_MARKER)
        self.assertEqual(summary["suite"], "harness")
        self.assertEqual(summary["cases"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertIs(summary["success"], True)
        self.assertEqual(summary["failures"], [])
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["skipped"], [])
        self.assertEqual(summary["protocol"]["version"], VERSION)

    def test_protocol_faults_are_nonzero_and_library_errors_are_rc0(self):
        global ARTIFACTS
        sample = FIXTURES["private-p7-trace"]
        requests = malformed(sample)
        self.assertTrue(requests)
        saved = ARTIFACTS
        with tempfile.TemporaryDirectory() as directory:
            if ARTIFACTS is None:
                ARTIFACTS = Path(directory)
            try:
                for request in requests:
                    with self.subTest(request=request[:60]):
                        process = _raw_probe(EXES[0], sample, request)
                        self.assertNotEqual(process.returncode, 0)
                        self.assertEqual(process.stdout, b"")
                        self.assertNotEqual(process.stderr, b"")
                rejection = FIXTURES["bad-input-ordinary"]
                process = _raw_probe(EXES[0], rejection,
                                     (rejection.line() + "\n").encode())
                self.assertEqual(process.returncode, 0)
                self.assertEqual(process.stderr, b"")
                self.assertTrue(process.stdout.startswith(
                    f"{VERSION} err invalid_argument ".encode()))
            finally:
                ARTIFACTS = saved

    def test_valid_prefix_then_malformed_tail_has_empty_stdout(self):
        case = FIXTURES["private-p7-trace"]
        request = (case.line() + "\n").encode() + malformed(case)[0]
        process = _raw_probe(EXES[0], case, request)
        self.assertNotEqual(process.returncode, 0)
        self.assertEqual(process.stdout, b"")
        self.assertNotEqual(process.stderr, b"")

    def test_json_identity_drift_is_final_verdict(self):
        case = FIXTURES["private-p7-trace"]
        raw = _raw_response(case)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            fake = Path(directory) / "drift"
            fake.write_text(_fake_source(payload, "drift"))
            fake.chmod(0o755)
            code, output, _ = self.invoke([
                "--exe", str(fake), "--suite", "harness", "--case",
                "artifacts_capture", "--json"])
        self.assertEqual(code, 1)
        summaries = [line for line in output.splitlines()
                     if line.startswith(SUMMARY_MARKER + " ")]
        self.assertEqual(len(summaries), 1)
        summary = json.loads(summaries[0][len(SUMMARY_MARKER) + 1:])
        self.assertIs(summary["success"], False)
        self.assertIn("executable identity changed during the run",
                      summary["errors"])
        self.assertEqual(
            [item["status"] for item in summary["tests"]
             if item["id"].endswith(
                 "test_artifacts_capture_raw_bytes_and_identity")],
            ["pass"])

    def test_public_short_request_length_fits_supported_cap(self):
        characters = public_short_request_chars()
        self.assertGreater(characters, 288 * 1024 * 1024)
        self.assertLess(characters + 512, numeric.MAX_REQUEST_BYTES)
        self.assertGreater(numeric.MAX_REQUEST_BYTES, 256 * 1024 * 1024)

    def test_repeated_executable_disagreement_is_detected(self):
        global EXES
        case = FIXTURES["private-p7-trace"]
        raw = _raw_response(case)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            fake = Path(directory) / "mismatch"
            fake.write_text(_fake_source(payload, "mismatch"))
            fake.chmod(0o755)
            real_response = execute(EXES[0], case)
            fake_response = execute(fake, case)
            self.assertNotIn("error", fake_response)
            self.assertFalse(response_equal(real_response, fake_response))
            saved = list(EXES)
            try:
                EXES = [saved[0], fake]
                with self.assertRaises(AssertionError):
                    execute_all([case])
            finally:
                EXES = saved
        check(case, execute(EXES[0], case))

    def test_artifacts_target_must_be_new(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                self.invoke(["--exe", str(EXES[0]), "--suite", "harness",
                             "--case", "no-match", "--artifacts", directory])

    def test_exe_identity_drift_and_raw_bytes_capture(self):
        global ARTIFACTS, EXE_IDENTITIES
        saved_artifacts = ARTIFACTS
        saved_executables = dict(EXE_IDENTITIES)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            script = root / "fake"
            script.write_bytes(
                b"#!/usr/bin/env python3\n"
                b"import sys\n"
                b"sys.stdin.buffer.read()\n"
                b"sys.stdout.buffer.write(b'\\xff\\x00raw')\n"
                b"sys.stderr.buffer.write(b'\\xfe\\x01err')\n"
                b"raise SystemExit(2)\n")
            script.chmod(0o755)
            missing = root / "missing"
            before = _exe_identity(script)
            self.assertIsNotNone(before)
            self.assertIsNone(_exe_identity(missing))
            identities = _exe_identities([script, missing])
            self.assertEqual(identities[str(script.resolve())], before)
            self.assertIsNone(identities[str(missing.resolve())])
            ARTIFACTS = artifacts
            EXE_IDENTITIES = identities
            try:
                request = b"not the protocol\n"
                process = _raw_probe(
                    script, Case("fake-capture", FIXTURES["private-p7-trace"]
                                 .material), request)
                self.assertEqual(process.returncode, 2)
                records = [json.loads(path.read_text())
                           for path in sorted(artifacts.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(Path(record["stdin_file"]).read_bytes(),
                                 request)
                self.assertEqual(Path(record["stdout_file"]).read_bytes(),
                                 b"\xff\x00raw")
                self.assertEqual(Path(record["stderr_file"]).read_bytes(),
                                 b"\xfe\x01err")
                self.assertEqual(record["stdout_sha256"],
                                 _digest_bytes(b"\xff\x00raw"))
                self.assertEqual(record["stderr_sha256"],
                                 _digest_bytes(b"\xfe\x01err"))
                self.assertEqual(record["executables"][str(script.resolve())],
                                 before)
            finally:
                ARTIFACTS = saved_artifacts
                EXE_IDENTITIES = saved_executables
            script.write_bytes(script.read_bytes() + b"\n# drift\n")
            self.assertNotEqual(
                _exe_identities([script]),
                {str(script.resolve()): before})
            self.assertIsNone(_exe_identity(missing))


def _fake_source(payload, mode):
    """Format one fake executor and prove the template is valid Python."""
    source = FAKE_SCRIPT.format(payload=str(payload), mode=mode)
    compile(source, f"<fake:{mode}>", "exec")
    return source


class _patched_environ:
    def __init__(self, values):
        self.values = values
        self.saved = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.saved[key] = os.environ.get(key)
            os.environ[key] = value
        return self

    def __exit__(self, *args):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _raw_response(case):
    process = _raw_probe(EXES[0], case, (case.line() + "\n").encode(),
                         timeout=3600)
    if process.returncode or process.stderr or not process.stdout.strip():
        raise AssertionError(
            f"cannot read a raw response: {process.returncode} "
            f"{process.stderr[-2000:]}")
    return process.stdout.decode("utf-8").strip()


def malformed(case):
    """Protocol-invalid requests for the harness suite."""
    valid = case.line()
    head, _, payload = valid.partition(" : ")
    tokens = head.split(" ")
    probes = [
        head.replace(VERSION, "reindex-attention-v0", 1) + " : " + payload,
        " ".join([tokens[0], "op=other"] + tokens[2:]) + " : " + payload,
        _replace_shape(head, payload, "32x32x2x64x2x32x2x65"),
        _replace_shape(head, payload, "32x32x2x64x2x32x2"),
        _replace_shape(head, payload, "32x32x2x64x2x32x2x64x2"),
        _replace_shape(head, payload, "32x32x3x64x2x32x2x64"),
        head.replace(f"position={case.position}", "position=-1", 1)
        + " : " + payload,
        head.replace(f"position={case.position}", "position=4294967296", 1)
        + " : " + payload,
        head.replace(f"pool_position={case.material.pool_position}",
                     "pool_position=-1", 1) + " : " + payload,
        head.replace(f"pool_visible={case.material.pool_visible}",
                     "pool_visible=4294967296", 1) + " : " + payload,
        " ".join(tokens[:6] + ["trace=2"] + tokens[7:]) + " : " + payload,
        " ".join(tokens[:7] + ["variant=bogus"] + tokens[8:])
        + " : " + payload,
        " ".join(tokens[:7] + ["variant="] + tokens[8:]) + " : " + payload,
        " ".join(tokens[:7] + ["variant=negative-control"] + tokens[8:])
        + " : " + payload,
        " ".join(tokens[:8] + ["budget=abc"]) + " : " + payload,
        " ".join(tokens[:8] + ["budget=4294967296"]) + " : " + payload,
        " ".join(tokens + ["extra=1"]) + " : " + payload,
        " ".join(tokens[:-1]) + " : " + payload,
        head + " " + payload,
        valid.replace(" : ", " :  : ", 1),
        valid.replace(" : ", " ", 1),
        head + " : " + payload + " ; bogus=00",
        head + " : " + payload + " ; ",
        head + " : " + payload.upper(),
    ]
    parts = payload.split(" ; ")
    if len(parts) > 1:
        probes.append(head + " : " + " ; ".join([parts[1], parts[0]] +
                                                parts[2:]))
    first_name, _, first_value = parts[0].partition("=")
    if first_value:
        probes.append(head + " : " + " ; ".join(
            [first_name + "=" + first_value[:-4]] + parts[1:]))
        probes.append(head + " : " + " ; ".join(
            [first_name + "=" + first_value + "0000"] + parts[1:]))
    return tuple((probe + "\n").encode("utf-8") for probe in probes)


def _replace_shape(head, payload, shape):
    tokens = head.split(" ")
    for index, token in enumerate(tokens):
        if token.startswith("shape="):
            tokens[index] = "shape=" + shape
            break
    return " ".join(tokens) + " : " + payload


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
    case = FIXTURES[name]
    if suite == "parity":
        return not case.rejection and case.numeric
    if suite == "contract":
        return case.rejection or not case.numeric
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


class RecordingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self._started = {}
        self.subtest_status = {}

    def addSubTest(self, test, subtest, err):
        if err is not None:
            status = ("fail" if isinstance(err[1], test.failureException)
                      else "error")
            if self.subtest_status.get(test.id()) != "error":
                self.subtest_status[test.id()] = status
        super().addSubTest(test, subtest, err)

    def startTest(self, test):
        self._started[test.id()] = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        self.records.append(
            (test.id(), time.perf_counter() - self._started.pop(test.id())))
        super().stopTest(test)


def run_suite(suite):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def collect_suite_json(suite, arguments):
    stream = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(
        stream=stream, verbosity=2,
        resultclass=RecordingResult).run(suite)
    duration = time.perf_counter() - started
    failed = {test.id() for test, _ in result.failures}
    errored = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errored or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failed or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    passed = sum(1 for item in tests if item["status"] == "pass")
    summary = {
        "marker": SUMMARY_MARKER,
        "suite": arguments.suite,
        "cases": len(tests),
        "passed": passed,
        "success": bool(result.wasSuccessful() and not result.skipped),
        "failures": [text for _, text in result.failures],
        "errors": [text for _, text in result.errors],
        "skipped": [text for _, text in result.skipped],
        "tests": tests,
        "executables": [str(Path(path).resolve()) for path in EXES],
        "asan_executables": sorted(str(path) for path in ASAN_EXES),
        "asan_preload": (None if ASAN_PRELOAD is None
                         else str(Path(ASAN_PRELOAD).resolve())),
        "artifacts": (None if ARTIFACTS is None else str(ARTIFACTS)),
        "protocol": protocol_identity(),
        "sources": dict(SOURCE_IDENTITIES),
        "executable_identities": dict(EXE_IDENTITIES),
        "duration": round(duration, 6),
    }
    return summary, stream.getvalue()


def run_suite_json(suite, arguments):
    summary, text = collect_suite_json(suite, arguments)
    print(SUMMARY_MARKER + " " + json.dumps(summary, sort_keys=True),
          flush=True)
    if not summary["success"]:
        sys.stderr.write(text)
        return 1
    return 0


def _identity_drift():
    errors = []
    if _identity_map(SOURCE_IDENTITIES.keys()) != SOURCE_IDENTITIES:
        errors.append("source identity changed during the run")
    if _exe_identities(EXES) != EXE_IDENTITIES:
        errors.append("executable identity changed during the run")
    return errors


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
    global EXE_IDENTITIES
    parser = argparse.ArgumentParser(
        description="P0059 Reindex main-attention production acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path,
                        help="append and mark this executable for sanitizer "
                             "preloading (requires --asan-preload)")
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--artifacts", type=Path,
                        help="new directory for raw stdin/stdout/stderr/rc")
    parser.add_argument("--source", action="append", default=[], type=Path,
                        help="reviewed source/module identity to record")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path, help="C++ executor/consumer source identity")
    arguments = parser.parse_args(argv)
    EXES = list(dict.fromkeys([*arguments.exe, *arguments.asan_exe]))
    EXE_IDENTITIES = _exe_identities(EXES)
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None and not ASAN_PRELOAD.is_file():
        parser.error("--asan-preload must name an existing library")
    if not EXES:
        parser.error("--exe is required")
    for path in (*arguments.source, *arguments.executor_source):
        if not path.is_file():
            parser.error(f"identity source is missing: {path}")
    SOURCE_IDENTITIES = _identity_map(
        (*DEFAULT_IDENTITY_PATHS, *arguments.source,
         *arguments.executor_source))
    if arguments.artifacts is not None:
        if arguments.artifacts.exists():
            parser.error("--artifacts must name a new directory")
        arguments.artifacts.mkdir(parents=True, exist_ok=False)
    ARTIFACTS = arguments.artifacts

    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        print("unmatched case filters: " + repr(arguments.case),
              file=sys.stderr, flush=True)
        return 2
    if arguments.json:
        summary, text = collect_suite_json(suite, arguments)
        drift = _identity_drift()
        if drift:
            summary["errors"].extend(drift)
            summary["success"] = False
        print(SUMMARY_MARKER + " " + json.dumps(summary, sort_keys=True),
              flush=True)
        if not summary["success"]:
            sys.stderr.write(text)
            for message in drift:
                print(message, file=sys.stderr, flush=True)
            return 1
        return 0
    code = run_suite(suite)
    drift = _identity_drift()
    if drift:
        for message in drift:
            print(message, file=sys.stderr, flush=True)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
