#!/usr/bin/env python3
"""P0062 production Reindex runtime-step scalar acceptance.

Numeric truth comes only from the reviewed upper reference
``ref/reindex_attention_runtime.py``.  One observed evaluation is cached per
material and shared by the ordinary response, the observing response and every
``--exe`` executable.  The accepted independent expectation module and its test
suite are never imported or rerun.

The executor wire is ``reindex-runtime-v1``: one request and one response per
line, a fixed nine-token header, `` ; `` separated fields and lowercase
contiguous hex.  ``reindex_attention_runtime_scalar_numeric`` is the only place
that knows the payload syntax; execution, raw-artifact capture and unittest
routing stay independent of it.

A library rejection is a completed response (exit code zero) carrying an
``err`` line.  It passes only a designated rejection case; a success case that
receives ``err`` fails.  Protocol and executor faults exit non-zero with no
stdout.  Raw requests, stdout, stderr, return codes, environment, timing and
source/binary identities are archived when ``--artifacts`` is given.

Entry points:
    python3 tests/attn/test_reindex_attention_runtime_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_reindex_attention_runtime_scalar.py --exe <a> --exe <b> --suite all
    python3 tests/attn/test_reindex_attention_runtime_scalar.py --exe <asan> \\
        --asan-exe <asan> --asan-preload <libasan.so> --suite all --json \\
        --artifacts <newdir>

``--json`` and ``--summary`` both emit the same one-line machine summary;
``--summary`` is a boolean switch and takes no value.  The summary is built
and printed only after the final source/executable identity gate.

Reusable directed API for production-mutant runs:
    import test_reindex_attention_runtime_scalar as t
    case = t.FIXTURES["private-p3-trace"]
    response, evidence = t.raw_execution(mutant_exe, case)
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
import platform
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

import reindex_attention_runtime_scalar_numeric as numeric  # noqa: E402

MARKER = "P0062_REINDEX_ATTENTION_RUNTIME_SCALAR_CASES"
SUMMARY_MARKER = "P0062_REINDEX_ATTENTION_RUNTIME_SCALAR_CASES_SUMMARY"
DRIVER_PATH = Path(__file__).resolve()
VERSION = numeric.VERSION
MAX_REQUEST_BYTES = numeric.MAX_REQUEST_BYTES
CONTEXT = numeric.CONTEXT
ERROR_KINDS = numeric.ERROR_KINDS
STATE_FIELDS = numeric.STATE_FIELDS
OUTPUT_FIELDS = numeric.OUTPUT_FIELDS
TRACE_FIELDS = numeric.TRACE_FIELDS
FLAGS = numeric.FLAGS
Case = numeric.Case
SHAPE = numeric.SHAPE
WIDE_SHAPE = numeric.WIDE_SHAPE
HEAD1_64_SHAPE = numeric.HEAD1_64_SHAPE
HEAD1_96_SHAPE = numeric.HEAD1_96_SHAPE
HEAD2_64_SHAPE = numeric.HEAD2_64_SHAPE
HEAD2_96_SHAPE = numeric.HEAD2_96_SHAPE
MODEL_SHAPE = numeric.MODEL_SHAPE
WINDOW, TOPK = numeric.WINDOW, numeric.TOPK
BLOCK_SIZE = numeric.BLOCK_SIZE
POISON_FILL = 0x7F7F

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SOURCE_IDENTITIES = {}
EXE_IDENTITIES = {}
_INVOCATION_COUNTER = itertools.count()

STRICT_ASAN_OPTIONS = (
    "detect_leaks=1:halt_on_error=1:abort_on_error=1:strict_string_checks=1")
STRICT_UBSAN_OPTIONS = (
    "print_stacktrace=1:halt_on_error=1:abort_on_error=1")

DEFAULT_IDENTITY_PATHS = (
    DRIVER_PATH,
    ROOT / "tests" / "attn" / "reindex_attention_runtime_scalar_numeric.py",
    ROOT / "tests" / "attn" / "reindex_attention_runtime_scalar_fixture.py",
    ROOT / "tests" / "attn" / "ratio1_attention_fixture.py",
    ROOT / "tests" / "attn" / "reindex_indexer_fixture.py",
    ROOT / "ref" / "reindex_attention_runtime.py",
    ROOT / "ref" / "reindex_attention.py",
    ROOT / "ref" / "_reuse_compressed_attention_core.py",
    ROOT / "include" / "df" / "attn" / "reindex_attention_runtime.h",
    ROOT / "include" / "df" / "attn" / "reindex_attention.h",
    ROOT / "src" / "attn" / "reindex_attention_runtime_detail.h",
    ROOT / "src" / "attn" / "reindex_attention_detail.h",
    ROOT / "src" / "attn" / "reindex_attention_runtime.cpp",
    ROOT / "src" / "attn" / "reindex_attention.cpp",
    ROOT / "src" / "attn" / "compressed_attention_core.cpp",
    ROOT / "src" / "attn" / "candidate_indexer.cpp",
    ROOT / "src" / "attn" / "full_indexer.cpp",
    ROOT / "tests" / "attn" / "reindex_attention_runtime_exec.cpp",
    ROOT / "tests" / "attn" /
    "reindex_attention_runtime_production_fixture.h",
    ROOT / "tests" / "attn" / "reindex_attention_production_fixture.h",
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


def _write_private(path, data):
    """Write raw invocation material with owner-only permissions."""
    payload = data.encode("utf-8") if isinstance(data, str) else data
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
    os.chmod(path, 0o600)


def _material(shape=SHAPE, position=3, **options):
    return numeric.material(shape, position, **options)


def _case(name, material, *, trace, variant="correct", expected_error=None,
          external=True, call_position=None, note=""):
    return Case(name, material, trace=trace, variant=variant,
                expected_error=expected_error, external=external,
                call_position=call_position, note=note)


def _pair(prefix, material, **options):
    return (
        _case(f"{prefix}-ordinary", material, trace=False, **options),
        _case(f"{prefix}-trace", material, trace=True, **options),
    )


def _replace(material, **changes):
    return dataclasses.replace(material, **changes)


def _long_pool_blocks():
    """Every block except three early ones; the latest block stays last."""
    return tuple(block for block in range(2051)
                 if block not in (1, 1002, 2003))


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (0, 1, 2, 3):
        for case in _pair(f"private-p{position}",
                          _material(position=position)):
            add(case)

    for position in (126, 127, 128, 129):
        add(_case(f"private-window-p{position}-trace",
                  _material(position=position), trace=True,
                  note="full local window and first overflow"))

    for position in (510, 511, 512):
        add(_case(f"private-n{position + 1}-trace",
                  _material(position=position, early_index=True), trace=True,
                  note="selection cap with an encoded 513-row prefix"))

    wide = _material(shape=WIDE_SHAPE, position=3)
    for case in _pair("wide96-p3", wide):
        add(case)
    add(_case("wide96-p129-trace",
              _material(shape=WIDE_SHAPE, position=129), trace=True,
              note="96-wide heads at the first window overflow"))
    add(_case("head1-p3-trace",
              _material(shape=HEAD1_64_SHAPE, position=3), trace=True,
              note="single attention/index head at the private shape"))
    add(_case("head2-p3-trace",
              _material(shape=HEAD2_64_SHAPE, position=3), trace=True,
              note="two heads at the base private shape"))
    add(_case("private-mutation-p3-trace",
              _material(position=3, mutation=True), trace=True,
              note="balanced material for the shared-main sensitivity class"))
    add(_case("private-poison-tail-trace",
              _material(position=3, tail_fill=POISON_FILL), trace=True,
              variant="poison-tail",
              note="caller tail differs from the executor's own fill"))
    add(_case("private-long-pool-p16400-trace",
              _material(position=16400, blocks=_long_pool_blocks()),
              trace=True,
              note="non-contiguous candidate blocks; only pooled rows are "
                   "visible to selection"))

    base = _material(position=3)
    pool = _material(position=16)
    inf16, inf32 = 0x7F80, 0x7F800000
    errors = (
        ("bad-input", _replace(base, input=(inf16,) + base.input[1:]),
         "invalid_argument", True, None),
        ("bad-history", _replace(base, window=(inf16,) + base.window[1:]),
         "invalid_argument", True, None),
        ("bad-scale",
         _replace(base, main_scales=(0,) + base.main_scales[1:]),
         "invalid_argument", True, None),
        ("bad-index-scale",
         _replace(base, index_scales=(0xFF,) + base.index_scales[1:]),
         "invalid_argument", True, None),
        ("bad-sink", _replace(base, sink=(inf32,) + base.sink[1:]),
         "invalid_argument", True, None),
        ("bad-weight",
         _replace(base, wq_a_codes=(0x7F,) + base.wq_a_codes[1:]),
         "invalid_argument", True, None),
        ("bad-position", _material(position=0), "invalid_argument", True,
         CONTEXT),
        ("bad-state-position", _replace(base, state_position=4),
         "invalid_argument", True, None),
        ("bad-metadata", base, "invalid_argument", True, None),
        ("short-state-swa", base, "invalid_argument", True, None),
        ("short-hidden", base, "invalid_argument", True, None),
        ("short-current", base, "invalid_argument", True, None),
        ("short-selected", base, "invalid_argument", True, None),
        ("alias-work", base, "invalid_argument", True, None),
        ("alias-selected", base, "invalid_argument", True, None),
        ("alias-out", base, "invalid_argument", True, None),
        ("alias-state", base, "invalid_argument", True, None),
        ("stale-pool", pool, "invalid_argument", True, None),
        ("bad-pool-visible", pool, "invalid_argument", True, None),
        ("bad-pool-count", pool, "invalid_argument", True, None),
        ("bad-pool-duplicate", pool, "invalid_argument", True, None),
        ("bad-pool-descending", pool, "invalid_argument", True, None),
        ("bad-pool-out-of-range", pool, "invalid_argument", True, None),
        ("bad-pool-negative", pool, "invalid_argument", True, None),
        ("bad-pool-latest", pool, "invalid_argument", True, None),
        ("runtime-failure", base, ERROR_KINDS, False, None),
        ("late-failure", base, ERROR_KINDS, False, None),
        ("exhaust", _replace(base, budget=1),
         ("runtime_error", "overflow_error"), False, None),
    )
    for variant, material, kind, external, call_position in errors:
        note = ("post-preflight rejection; deep stage reach is owned by the "
                "C++ contract" if variant == "late-failure" else "")
        add(_case(variant, material, trace=True, variant=variant,
                  expected_error=kind, external=external,
                  call_position=call_position, note=note))
    return fixtures


FIXTURES = build_fixtures()


def protocol_identity():
    shapes = sorted({"x".join(str(value) for value in shape)
                     for shape in (SHAPE, WIDE_SHAPE, HEAD1_64_SHAPE,
                                   HEAD1_96_SHAPE, HEAD2_64_SHAPE,
                                   HEAD2_96_SHAPE, MODEL_SHAPE)})
    return {
        "version": VERSION,
        "max_request_bytes": MAX_REQUEST_BYTES,
        "shapes": shapes,
        "variants": sorted({case.variant for case in FIXTURES.values()}),
        "payload": list(numeric.PAYLOAD_NAMES),
        "state_fields": list(STATE_FIELDS),
        "output_fields": list(OUTPUT_FIELDS),
        "trace_fields": list(TRACE_FIELDS),
        "flags": list(FLAGS),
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
        raise AssertionError(f"{case.name}: protected tails differ")
    if response["mxcsr_changed"] != 0:
        raise AssertionError(f"{case.name}: MXCSR changed")
    if "error" in response:
        if response["state_changed"] != 0:
            raise AssertionError(f"{case.name}: rejection changed the state")
        if response["formal_changed"] != 0:
            raise AssertionError(f"{case.name}: rejection wrote formal output")
        if response["trace_changed"] != 0:
            raise AssertionError(f"{case.name}: rejection wrote trace output")
        return
    if response["state_changed"] != 1:
        raise AssertionError(f"{case.name}: state was not committed")
    if response["formal_changed"] != 1:
        raise AssertionError(f"{case.name}: formal output was not committed")
    if response["trace_changed"] != int(case.trace):
        raise AssertionError(f"{case.name}: trace write flag differs")


def parse(case, line):
    response = numeric.parse(case, line)
    _validate_response(case, response)
    return response


def launch_env(exe, preload=None):
    """Apply strict sanitizer settings to one marked C++ subprocess only."""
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
    environment["ASAN_OPTIONS"] = STRICT_ASAN_OPTIONS
    environment["UBSAN_OPTIONS"] = STRICT_UBSAN_OPTIONS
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


def _verify_invocation_identity(exe, evidence):
    """Reject a verdict when the executable or reviewed sources moved."""
    path = str(Path(exe).resolve())
    before = evidence.get("exe_sha256_before")
    after = evidence.get("exe_sha256_after")
    if before is None or after is None or before != after:
        raise ExecutorFailure(
            "executor identity is missing or changed during invocation",
            evidence)
    locked = EXE_IDENTITIES.get(path)
    if locked is not None and before != locked:
        raise ExecutorFailure(
            "executor identity differs from the locked identity", evidence)
    source_before = evidence.get("source_identities_before")
    source_after = evidence.get("source_identities_after")
    if source_before is None or source_after is None:
        raise ExecutorFailure("source identity snapshot is missing", evidence)
    if source_before != source_after:
        raise ExecutorFailure(
            "source identity changed during invocation", evidence)
    if SOURCE_IDENTITIES and source_before != SOURCE_IDENTITIES:
        raise ExecutorFailure(
            "source identity differs from the locked identity", evidence)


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
        "exe_sha256_before": None,
        "exe_sha256_after": None,
    }


def _save_invocation(exe, cases, request_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    os.chmod(ARTIFACTS, 0o700)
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
    _write_private(request_path, request_bytes)
    _write_private(stdout_path, stdout_bytes)
    _write_private(stderr_path, stderr_bytes)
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
        "exe_sha256_before": evidence.get("exe_sha256_before"),
        "exe_sha256_after": evidence.get("exe_sha256_after"),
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
        "driver": str(DRIVER_PATH),
        "driver_sha256": _digest(DRIVER_PATH),
        "sources": dict(SOURCE_IDENTITIES),
        "source_identities_at_start": (
            evidence.get("source_identities_before") or
            _identity_map(SOURCE_IDENTITIES)),
        "source_identities_at_end": (
            evidence.get("source_identities_after") or
            _identity_map(SOURCE_IDENTITIES)),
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
    _write_private(meta_path, json.dumps(metadata, indent=2) + "\n")
    evidence["artifacts"] = metadata
    return metadata


def _raw_probe(exe, case, request, preload=None, timeout=120):
    """Run one arbitrary request and archive its raw invocation evidence."""
    binary = Path(exe)
    evidence = _new_evidence([str(binary)])
    evidence["exe_sha256_before"] = _exe_identity(binary)
    environment = launch_env(binary, preload)
    evidence["environment"] = _environment_snapshot(
        environment if environment is not None else dict(os.environ))
    evidence["source_identities_before"] = _identity_map(SOURCE_IDENTITIES)

    def raw(value):
        if value is None:
            return b""
        if isinstance(value, bytes):
            return value
        return value.encode()

    evidence["started_ns"] = time.time_ns()
    try:
        process = subprocess.run(
            [str(binary)], input=request, capture_output=True, timeout=timeout,
            env=environment)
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
        evidence["exe_sha256_after"] = _exe_identity(binary)
        evidence["source_identities_after"] = _identity_map(SOURCE_IDENTITIES)
        _save_invocation(binary, [case], request, evidence)
        raise
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        evidence["finished_ns"] = time.time_ns()
        evidence["exe_sha256_after"] = _exe_identity(binary)
        evidence["source_identities_after"] = _identity_map(SOURCE_IDENTITIES)
        _save_invocation(binary, [case], request, evidence)
        raise
    evidence["finished_ns"] = time.time_ns()
    evidence["exe_sha256_after"] = _exe_identity(binary)
    evidence["source_identities_after"] = _identity_map(SOURCE_IDENTITIES)
    _save_invocation(binary, [case], request, evidence)
    _verify_invocation_identity(binary, evidence)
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
    evidence = _new_evidence([str(binary), *extra])
    evidence["exe_sha256_before"] = _exe_identity(binary)
    environment = launch_env(binary, preload)
    evidence["environment"] = _environment_snapshot(
        environment if environment is not None else dict(os.environ))
    evidence["source_identities_before"] = _identity_map(SOURCE_IDENTITIES)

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
        evidence["exe_sha256_after"] = _exe_identity(binary)
        evidence["source_identities_after"] = _identity_map(SOURCE_IDENTITIES)
        _save_invocation(binary, batch, request_bytes, evidence)
        raise ExecutorFailure(
            f"executor timed out after {timeout}s: {binary}", evidence
        ) from error
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        evidence["finished_ns"] = time.time_ns()
        evidence["exe_sha256_after"] = _exe_identity(binary)
        evidence["source_identities_after"] = _identity_map(SOURCE_IDENTITIES)
        _save_invocation(binary, batch, request_bytes, evidence)
        raise ExecutorFailure(
            f"cannot run executor {binary}: {error}", evidence) from error

    evidence["finished_ns"] = time.time_ns()
    evidence["exe_sha256_after"] = _exe_identity(binary)
    evidence["source_identities_after"] = _identity_map(SOURCE_IDENTITIES)
    _save_invocation(binary, batch, request_bytes, evidence)
    _verify_invocation_identity(binary, evidence)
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


def check_case(test, case, response):
    """Assert either the designated rejection or full upper-reference equality."""
    wanted = numeric.expected_case(case)
    if "error" in wanted:
        test.assertIn("error", response, response)
        allowed = wanted["error"]
        if isinstance(allowed, str):
            allowed = (allowed,)
        test.assertIn(response["error"], allowed, response)
        test.assertEqual(response.get("state_changed"), 0, response)
        test.assertEqual(response.get("formal_changed"), 0, response)
        test.assertEqual(response.get("trace_changed"), 0, response)
        test.assertEqual(response.get("readonly_changed"), 0, response)
        test.assertEqual(response.get("tail_intact"), 1, response)
        test.assertEqual(response.get("mxcsr_changed"), 0, response)
        if wanted.get("workspace_changed") is not None:
            test.assertEqual(response.get("workspace_changed"),
                             wanted["workspace_changed"], response)
        return
    test.assertNotIn("error", response, response)
    test.assertEqual(response["state_changed"], 1, case.name)
    test.assertEqual(response["formal_changed"], 1, case.name)
    test.assertEqual(response["trace_changed"], int(case.trace), case.name)
    for name in STATE_FIELDS + OUTPUT_FIELDS:
        test.assertIn(name, response, case.name)
        if name == "state_position":
            test.assertEqual(response[name], wanted[name], case.name)
        elif not numeric.field_equal(name, response[name], wanted[name]):
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    if case.trace:
        for name in TRACE_FIELDS:
            test.assertIn(name, response, case.name)
            if not numeric.field_equal(name, response[name], wanted[name]):
                compare(test, f"{case.name}.{name}", response[name], wanted[name])
    else:
        for name in TRACE_FIELDS:
            test.assertNotIn(name, response, case.name)
    test.assertEqual(response["n"], len(wanted["selected"]), case.name)
    for name, count in numeric.expected_counts(
            case.material, case.trace).items():
        if count is not None:
            test.assertEqual(len(response[name]), count, f"{case.name}.{name}")


def check(case, response):
    """Standalone check for directed mutant runs."""
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    """Return differing numeric fields; raise if the case did not complete."""
    wanted = numeric.expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    names = list(STATE_FIELDS) + list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    return [name for name in names
            if not numeric.field_equal(name, response.get(name), wanted[name])]


class ParityTests(unittest.TestCase):
    def test_base_positions_ordinary_and_trace(self):
        names = tuple(f"private-p{position}-{kind}"
                      for position in (0, 1, 2, 3)
                      for kind in ("ordinary", "trace"))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_continuous_chain_passes_the_committed_state_forward(self):
        state = numeric.empty_state(SHAPE)
        for position in range(4):
            case = Case(
                f"chain-p{position}",
                numeric.material_from_state(state, position),
                trace=True)
            wanted = numeric.expected_case(case)
            response = execute_all([case])[0]
            with self.subTest(position=position):
                check_case(self, case, response)
                self.assertEqual(response["state_position"], position + 1)
                self.assertEqual(response["swa"], wanted["swa"])
                state = numeric.state_from_response(response)
        self.assertEqual(state[0], 4)

    def test_window_chain_carries_committed_state(self):
        case = FIXTURES["private-window-p126-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        state = numeric.state_from_response(response)
        for position in (127, 128, 129):
            case = Case(
                f"window-chain-p{position}",
                numeric.material_from_state(state, position),
                trace=True)
            response = execute_all([case])[0]
            with self.subTest(position=position):
                check_case(self, case, response)
                self.assertEqual(response["state_position"], position + 1)
                self.assertEqual(
                    len(response["swa"]),
                    min(position + 1, WINDOW - 1) * SHAPE[3])
                state = numeric.state_from_response(response)
        self.assertEqual(state[0], 130)

    def test_window_boundaries_126_127_128_129(self):
        cases = [FIXTURES[f"private-window-p{position}-trace"]
                 for position in (126, 127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(
                    len(response["swa"]),
                    min(case.material.position + 1, WINDOW - 1) * SHAPE[3])
                self.assertEqual(response["state_position"],
                                 case.material.position + 1)

    def test_selection_cap_rows_511_512_513(self):
        cases = [FIXTURES[f"private-n{rows}-trace"]
                 for rows in (511, 512, 513)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(case.material.rows, response["selection_visible"])
                self.assertEqual(len(response["selected"]),
                                 min(TOPK, case.material.rows))
                self.assertEqual(tuple(sorted(set(response["selected"]))),
                                 response["selected"])
                self.assertTrue(all(0 <= slot < case.material.rows
                                    for slot in response["selected"]))

    def test_private_64_96_and_two_head_shapes(self):
        names = ("wide96-p3-ordinary", "wide96-p3-trace",
                 "wide96-p129-trace", "head1-p3-trace", "head2-p3-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                shape = case.material.shape
                self.assertEqual(len(response["hidden"]), shape[0])
                self.assertEqual(len(response["current_kv"]), shape[3])
                if case.trace:
                    self.assertEqual(len(response["qr"]), shape[1])

    def test_ordinary_and_trace_share_one_material_and_one_reference(self):
        ordinary = FIXTURES["private-p3-ordinary"]
        traced = FIXTURES["private-p3-trace"]
        self.assertIs(ordinary.material, traced.material)
        before = numeric.trace_reference.cache_info()
        responses = execute_all([ordinary, traced])
        for case, response in zip((ordinary, traced), responses):
            check_case(self, case, response)
        for name in STATE_FIELDS + OUTPUT_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)
        after = numeric.trace_reference.cache_info()
        self.assertGreaterEqual(after.hits - before.hits, 1)

    def test_noncontiguous_candidate_blocks_are_borrowed(self):
        case = FIXTURES["private-long-pool-p16400-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        material = case.material
        self.assertEqual(material.rows, 16401)
        self.assertEqual(len(material.blocks), 2048)
        self.assertTrue(any(right - left > 1
                            for left, right in zip(material.blocks,
                                                   material.blocks[1:])))
        visible = set()
        for block in material.blocks:
            begin = block * BLOCK_SIZE
            visible.update(range(begin, min(begin + BLOCK_SIZE, material.rows)))
        self.assertTrue(all(slot in visible for slot in response["selected"]))
        self.assertEqual(len(response["selected"]), TOPK)

    def test_success_delivers_complete_state_and_formal_roles(self):
        case = FIXTURES["private-p3-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        material = case.material
        self.assertEqual(response["state_position"], material.position + 1)
        self.assertEqual(len(response["swa"]),
                         min(material.position + 1, WINDOW - 1) * SHAPE[3])
        self.assertEqual(response["selection_position"], material.position)
        self.assertEqual(response["selection_visible"], material.rows)
        self.assertEqual(response["n"], len(response["selected"]))
        self.assertEqual(len(response["hidden"]), SHAPE[0])
        self.assertEqual(len(response["current_kv"]), SHAPE[3])
        self.assertEqual(len(response["qr"]), SHAPE[1])

    def test_poison_tail_is_a_success_case(self):
        case = FIXTURES["private-poison-tail-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["tail_intact"], 1)
        self.assertEqual(response["state_position"], 4)


class ContractTests(unittest.TestCase):
    def _run(self, names):
        cases = [FIXTURES[name] for name in names]
        return list(zip(cases, execute_all(cases)))

    def test_external_material_rejections_are_atomic(self):
        names = (
            "bad-input", "bad-history", "bad-scale", "bad-index-scale",
            "bad-sink", "bad-weight", "bad-position", "bad-state-position",
        )
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["state_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_descriptor_rejections_are_atomic(self):
        names = ("bad-metadata", "short-state-swa", "short-hidden",
                 "short-current", "short-selected")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["state_changed"], 0)

    def test_alias_rejections_are_atomic(self):
        names = ("alias-work", "alias-selected", "alias-out", "alias-state")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["state_changed"], 0)

    def test_pool_rejections_are_atomic(self):
        names = ("stale-pool", "bad-pool-visible", "bad-pool-count",
                 "bad-pool-duplicate", "bad-pool-descending",
                 "bad-pool-out-of-range", "bad-pool-negative",
                 "bad-pool-latest")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["state_changed"], 0)

    def test_runtime_failure_and_late_failure_keep_protected_storage(self):
        for name in ("runtime-failure", "late-failure"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["state_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)

    def test_certification_exhaustion_is_reported(self):
        case = FIXTURES["exhaust"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertIn(response["error"], ("runtime_error", "overflow_error"))
        self.assertEqual(response["state_changed"], 0)
        self.assertEqual(response["formal_changed"], 0)
        self.assertEqual(response["tail_intact"], 1)

    def test_terminal_position_cannot_be_called(self):
        case = FIXTURES["bad-position"]
        self.assertEqual(case.position, CONTEXT)
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["error"], "invalid_argument")
        self.assertEqual(response["state_changed"], 0)

    def test_success_reference_rejection_cannot_pass_parity(self):
        case = FIXTURES["private-p3-trace"]
        with patch.object(numeric, "trace_reference",
                          return_value={"error": "invalid_argument"}):
            with self.assertRaisesRegex(AssertionError,
                                        "success case rejected"):
                numeric.expected_case(case)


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


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0062 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0062 skip control")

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
                with _patched_environ({
                        "LD_PRELOAD": "/existing.so",
                        "ASAN_OPTIONS": "weak=1",
                        "UBSAN_OPTIONS": "weak=1"}):
                    before = dict(os.environ)
                    self.assertIsNone(launch_env(plain))
                    self.assertIsNone(launch_env(fake))
                    self.assertEqual(dict(os.environ), before)
                    environment = launch_env(marked)
            finally:
                ASAN_EXES, ASAN_PRELOAD = saved
        self.assertEqual(environment["LD_PRELOAD"],
                         f"{library}:/existing.so")
        self.assertEqual(environment["ASAN_OPTIONS"], STRICT_ASAN_OPTIONS)
        self.assertEqual(environment["UBSAN_OPTIONS"], STRICT_UBSAN_OPTIONS)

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
                    ["--exe", str(fake), "--asan-exe", str(fake),
                     "--asan-preload", str(Path(directory) / "missing"),
                     "--suite", "harness", "--case", "no-match"]):
                with self.assertRaises(SystemExit):
                    self.invoke(arguments)

    def test_fake_executables_are_detected(self):
        case = FIXTURES["private-p3-trace"]
        raw = _raw_response(case)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            for mode in ("crash", "exit", "stderr", "garbage", "drop",
                         "extra", "short", "missing"):
                path = Path(directory) / mode
                path.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                                   mode=mode))
                path.chmod(0o755)
                with self.subTest(mode=mode):
                    with self.assertRaises(ExecutorFailure):
                        execute(path, case)
            path = Path(directory) / "mismatch"
            path.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                               mode="mismatch"))
            path.chmod(0o755)
            response = execute(path, case)
            with self.assertRaises(AssertionError):
                check(case, response)
        check(case, execute(EXES[0], case))

    def test_artifacts_capture_raw_bytes_environment_time_and_identity(self):
        global ARTIFACTS
        saved = ARTIFACTS
        case = FIXTURES["private-p3-trace"]
        try:
            with tempfile.TemporaryDirectory() as directory:
                ARTIFACTS = Path(directory)
                execute(EXES[0], case)
                records = [numeric.strict_json_loads(path.read_text())
                           for path in sorted(ARTIFACTS.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(record["cases"], ["private-p3-trace"])
                self.assertEqual(record["returncode"], 0)
                self.assertFalse(record["timeout"])
                self.assertIsNotNone(record["exe_sha256"])
                self.assertNotEqual(record["exe_sha256_before"], None)
                self.assertEqual(record["exe_sha256_before"],
                                 record["exe_sha256_after"])
                self.assertIsNotNone(record["driver_sha256"])
                self.assertIsNotNone(record["started_ns"])
                self.assertIsNotNone(record["finished_ns"])
                self.assertGreater(record["duration_ns"], 0)
                self.assertIsInstance(record["environment"], dict)
                self.assertEqual(record["protocol"]["version"], VERSION)
                self.assertIn(str(Path(EXES[0]).resolve()),
                              record["executables"])
                self.assertTrue(record["source_identities_at_start"])
                self.assertEqual(record["source_identities_at_start"],
                                 record["source_identities_at_end"])
                for stem in ("stdin", "stdout", "stderr"):
                    path = Path(record[f"{stem}_file"])
                    data = path.read_bytes()
                    self.assertEqual(_digest_bytes(data),
                                     record[f"{stem}_sha256"])
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(
                    Path(record["metadata_file"]).stat().st_mode & 0o777,
                    0o600)
                self.assertGreater(Path(record["stdin_file"]).stat().st_size,
                                   0)
                self.assertGreater(Path(record["stdout_file"]).stat().st_size,
                                   0)
                self.assertEqual(Path(record["stderr_file"]).read_bytes(), b"")
                self.assertTrue(
                    Path(record["stdin_file"]).read_bytes().startswith(
                        VERSION.encode()))
        finally:
            ARTIFACTS = saved

    def test_identity_gate_precedes_verdict(self):
        global EXE_IDENTITIES, SOURCE_IDENTITIES
        case = FIXTURES["private-p3-trace"]
        saved_exe = dict(EXE_IDENTITIES)
        saved_source = dict(SOURCE_IDENTITIES)
        with tempfile.TemporaryDirectory() as directory:
            noop = Path(directory) / "noop"
            noop.write_text("#!/usr/bin/env python3\npass\n")
            noop.chmod(0o755)
            try:
                EXE_IDENTITIES = {str(noop.resolve()): "00" * 32}
                with self.assertRaises(ExecutorFailure):
                    execute(noop, case)
                EXE_IDENTITIES = saved_exe
                SOURCE_IDENTITIES = {str(DRIVER_PATH): "11" * 32}
                with self.assertRaises(ExecutorFailure):
                    execute(EXES[0], case)
            finally:
                EXE_IDENTITIES = saved_exe
                SOURCE_IDENTITIES = saved_source

    def test_strict_json_rejects_duplicate_and_unknown_fields(self):
        with self.assertRaises(ValueError):
            numeric.strict_json_loads('{"a": 1, "a": 2}')
        summary = {
            "marker": SUMMARY_MARKER, "suite": "harness", "cases": 0,
            "passed": 0, "success": True, "failures": [], "errors": [],
            "skipped": [], "tests": [], "executables": [],
            "asan_executables": [], "asan_preload": None, "artifacts": None,
            "protocol": {}, "sources": {}, "executable_identities": {},
            "duration": 0.0,
        }
        numeric.validate_summary(summary)
        duplicate = dict(summary, extra=True)
        with self.assertRaises(ValueError):
            numeric.validate_summary(duplicate)
        for flag in ("--json", "--summary"):
            with self.subTest(flag=flag):
                code, output, _ = self.invoke([
                    "--exe", str(EXES[0]), "--suite", "harness", "--case",
                    "artifacts_capture", flag])
                self.assertEqual(code, 0)
                summaries = [line for line in output.splitlines()
                             if line.startswith(SUMMARY_MARKER + " ")]
                self.assertEqual(len(summaries), 1)
                decoded = numeric.strict_json_loads(
                    summaries[0][len(SUMMARY_MARKER) + 1:])
                numeric.validate_summary(decoded)
                self.assertEqual(decoded["marker"], SUMMARY_MARKER)
                self.assertEqual(decoded["suite"], "harness")
                self.assertEqual(decoded["cases"], 1)
                self.assertEqual(decoded["passed"], 1)
                self.assertIs(decoded["success"], True)
                self.assertEqual(decoded["failures"], [])
                self.assertEqual(decoded["errors"], [])
                self.assertEqual(decoded["skipped"], [])
                self.assertEqual(decoded["protocol"]["version"], VERSION)

    def test_protocol_faults_are_nonzero_and_library_errors_are_rc0(self):
        global ARTIFACTS
        sample = FIXTURES["private-p3-trace"]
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
                rejection = FIXTURES["bad-input"]
                process = _raw_probe(EXES[0], rejection,
                                     (rejection.line() + "\n").encode())
                self.assertEqual(process.returncode, 0)
                self.assertEqual(process.stderr, b"")
                self.assertTrue(process.stdout.startswith(
                    f"{VERSION} err invalid_argument ".encode()))
            finally:
                ARTIFACTS = saved

    def test_no_match_partial_filters_and_arbitrary_cwd(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "__p0062_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "private_p3_trace", "--case", "__p0062_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "private_p3_trace"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "base_positions"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run(
                [sys.executable, str(DRIVER_PATH), "--exe", str(EXES[0]),
                 "--suite", "parity", "--case", "no-such-case"],
                text=True, capture_output=True, timeout=120, cwd=directory)
        self.assertEqual(process.returncode, 2)
        self.assertIn(f"{MARKER} 0", process.stdout)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                self.invoke(["--exe", str(EXES[0]), "--suite", "harness",
                             "--case", "no-match", "--artifacts", directory])

    def test_out_of_range_payload_is_rejected_before_formatting(self):
        case = FIXTURES["private-p3-trace"]
        material = dataclasses.replace(
            case.material,
            input=(0x10000,) + case.material.input[1:])
        with self.assertRaises(ValueError):
            Case("too-wide", material, trace=True).line()

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run_suite(unittest.TestSuite([case]))
                self.assertEqual(code, 1)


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
        head.replace(VERSION, "reindex-runtime-v0", 1) + " : " + payload,
        " ".join([tokens[0], "op=other"] + tokens[2:]) + " : " + payload,
        _replace_shape(head, payload, "32x32x2x96x2x32x2x65"),
        _replace_shape(head, payload, "32x32x2x96x2x32x2"),
        _replace_shape(head, payload, "32x32x2x96x2x32x2x96x2"),
        head.replace(f"position={case.position}", "position=-1", 1)
        + " : " + payload,
        head.replace(f"position={case.position}", "position=4294967296", 1)
        + " : " + payload,
        " ".join(tokens[:5] + ["trace=2"] + tokens[6:]) + " : " + payload,
        " ".join(tokens[:6] + ["variant=bogus"] + tokens[7:])
        + " : " + payload,
        " ".join(tokens[:7] + ["capacity=abc"] + tokens[8:]) + " : " + payload,
        " ".join(tokens[:8] + ["budget=abc"] + tokens[9:]) + " : " + payload,
        " ".join(tokens[:8] + ["budget=4294967296"] + tokens[9:])
        + " : " + payload,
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
    rejection = FIXTURES[name].rejection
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
        return suite, []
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
    failed = []
    for index, (text, hit) in enumerate(zip(wanted, matched)):
        if hit:
            continue
        allowed = [name for name in FIXTURES
                   if _fixture_allowed(name, arguments.suite)]
        exact = [name for name in allowed
                 if name.replace("-", "_") == text]
        names = exact or [name for name in allowed
                          if text in name.replace("-", "_")]
        if not names:
            failed.append(arguments.case[index])
            continue
        matched[index] = True
        for name in names:
            case = FIXTURES[name]

            def run(case=case):
                check_case(unittest.TestCase(), case, execute_all([case])[0])

            selected.addTest(unittest.FunctionTestCase(
                run, description=f"directed:{name}"))
    if failed:
        return unittest.TestSuite(), failed
    return selected, []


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


def capture_suite(suite):
    """Run the suite without emitting the summary; keep the verbose stream."""
    stream = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(
        stream=stream, verbosity=2,
        resultclass=RecordingResult).run(suite)
    duration = time.perf_counter() - started
    return result, duration, stream


def build_summary(result, duration, arguments):
    """Build the summary only after the outer identity gate has passed."""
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
    numeric.validate_summary(summary)
    return summary


def emit_summary(summary, stream):
    print(SUMMARY_MARKER + " " + json.dumps(summary, sort_keys=True),
          flush=True)
    if not summary["success"]:
        sys.stderr.write(stream.getvalue())
        return 1
    return 0


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
    global EXE_IDENTITIES
    parser = argparse.ArgumentParser(
        description="P0062 Reindex runtime-step production acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path,
                        help="append and mark this executable for sanitizer "
                             "preloading (requires --asan-preload)")
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--summary", action="store_true",
                        help="boolean switch: emit the same machine-readable "
                             "summary line as --json")
    parser.add_argument("--artifacts", type=Path,
                        help="new directory for raw stdin/stdout/stderr/rc")
    arguments = parser.parse_args(argv)
    for path in (*arguments.exe, *arguments.asan_exe):
        if not path.is_file():
            parser.error(f"executable is missing: {path}")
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
    SOURCE_IDENTITIES = _identity_map(DEFAULT_IDENTITY_PATHS)
    if arguments.artifacts is not None:
        if arguments.artifacts.exists():
            parser.error("--artifacts must name a new directory")
        arguments.artifacts.mkdir(parents=True, exist_ok=False)
        os.chmod(arguments.artifacts, 0o700)
    ARTIFACTS = arguments.artifacts

    suite, unmatched = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        print("unmatched case filters: " + repr(unmatched),
              file=sys.stderr, flush=True)
        return 2
    result = duration = stream = None
    if arguments.json or arguments.summary:
        result, duration, stream = capture_suite(suite)
        code = 0 if result.wasSuccessful() and not result.skipped else 1
    else:
        code = run_suite(suite)
    if _identity_map(SOURCE_IDENTITIES.keys()) != SOURCE_IDENTITIES:
        print("source identity changed during the run", file=sys.stderr,
              flush=True)
        return 1
    if _exe_identities(EXES) != EXE_IDENTITIES:
        print("executable identity changed during the run", file=sys.stderr,
              flush=True)
        return 1
    if result is not None:
        summary = build_summary(result, duration, arguments)
        code = emit_summary(summary, stream)
    return code


if __name__ == "__main__":
    sys.exit(main())
