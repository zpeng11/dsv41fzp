#!/usr/bin/env python3
"""P0063 production ratio-1 Reuse runtime scalar acceptance.

Numeric truth comes only from the reviewed
``ref/ratio1_reuse_attention_runtime.py`` step.  Material construction borrows
the accepted P0060 fixture and wire layout; the independent test-side
expectation module is never evaluated here.  One reference result is cached per
immutable material/state and shared by every ``--exe`` executable, including
Debug, Release and the marked sanitizer build.  No Full/Reindex producer chain,
old reference suite or old trace is replayed.

Entry points:
    python3 tests/attn/test_ratio1_reuse_attention_runtime_scalar.py \
        --exe <path> --suite parity
    python3 tests/attn/test_ratio1_reuse_attention_runtime_scalar.py \
        --exe <a> --exe <b> --suite contract
    python3 tests/attn/test_ratio1_reuse_attention_runtime_scalar.py \
        --exe <path> --asan-exe <path> --asan-preload <libasan> --suite parity
    python3 tests/attn/test_ratio1_reuse_attention_runtime_scalar.py \
        --exe <path> --json --artifacts <new dir>

Directed API for production-mutant runs:
    import test_ratio1_reuse_attention_runtime_scalar as t
    case = t.FIXTURES["runtime-p7"]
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

import ratio1_reuse_attention_fixture as fx  # noqa: E402
import ratio1_reuse_attention_numeric as numeric  # noqa: E402
from ref import ratio1_reuse_attention_runtime as impl  # noqa: E402

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SAVE_REQUESTS = None
_INVOCATION_COUNTER = itertools.count()

VERSION = "ratio1-reuse-attention-runtime-v1"
MARKER = "P0063_RATIO1_REUSE_ATTENTION_RUNTIME_SCALAR_CASES_SUMMARY"
MODEL_SHAPE = tuple(numeric.MODEL_SHAPE)
SHAPE = tuple(numeric.SHAPE)
SHAPE_SINGLE = tuple(numeric.SHAPE_SINGLE)
SHAPE_WIDE = tuple(numeric.SHAPE_WIDE)
WINDOW, TOPK, CONTEXT = numeric.WINDOW, numeric.TOPK, numeric.CONTEXT
HEAD_DIM = SHAPE[3]
SENT16 = numeric.SENT16
FULL_STATE_PAD = 2
OUTPUT_FIELDS = ("hidden", "current_kv")
WIDTHS = {"window": 4, "hidden": 4, "current_kv": 4}
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) "
    r"state=([01]) workspace=([01]) formal=([01]) tail=([01])$")
OK_PREFIX = f"{VERSION} ok "
STRICT_ASAN = "detect_leaks=1:halt_on_error=1:exitcode=86"
STRICT_UBSAN = "halt_on_error=1:print_stacktrace=1"


@dataclasses.dataclass(frozen=True)
class StepCase:
    name: str
    material: object
    state_window: tuple
    state_capacity: str = "prefix"
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    position_override: object = None

    @property
    def position(self):
        return (self.material.position if self.position_override is None
                else self.position_override)

    @property
    def state_position(self):
        return self.position

    def token(self):
        return "x".join(str(value) for value in self.material.shape)

    def state_length(self):
        if self.state_capacity == "full":
            return ((WINDOW - 1) * self.material.shape[3] + FULL_STATE_PAD)
        return min(self.position + 1, WINDOW - 1) * self.material.shape[3]

    def line(self):
        segments = []
        for segment_name, values, width in self.material.segments():
            if segment_name == "swa":
                values = self.state_window
            segments.append(
                f"{segment_name}={numeric.hexline(values, width)}")
        header = (
            f"{VERSION} op=reuse-runtime shape={self.token()} "
            f"position={self.position} state={self.state_capacity} "
            f"variant={self.variant}")
        return header + " : " + " ; ".join(segments)


def _case(name, material, *, state_window=None, state_capacity="prefix",
          variant="correct", expected_error=None, external=True,
          position_override=None):
    if state_window is None:
        state_window = tuple(material.swa)
    return StepCase(name, material, tuple(state_window), state_capacity,
                    variant, expected_error, external, position_override)


def _invalid(name, material, *, variant, state_window=None,
             state_capacity="prefix", external=True, position_override=None):
    return _case(name, material, state_window=state_window,
                 state_capacity=state_capacity, variant=variant,
                 expected_error="invalid_argument", external=external,
                 position_override=position_override)


def _replace_params(material, **changes):
    return dataclasses.replace(
        material, params=dataclasses.replace(material.params, **changes))


def _bad_weight(material):
    params = material.params
    wq_a = dataclasses.replace(params.wq_a,
                               w_codes=(0x7F,) + tuple(params.wq_a.w_codes[1:]))
    return dataclasses.replace(
        material, params=dataclasses.replace(params, wq_a=wq_a))


def _window_mutations(material):
    """Return material edits shared by the structured rejection fixtures."""
    return {
        "bad-scale": dataclasses.replace(
            material, main_scales=(0,) + tuple(material.main_scales[1:])),
        "bad-sink": _replace_params(
            material, sink_bits=(0x7F800000,) + tuple(
                material.params.sink_bits[1:])),
        "bad-weight": _bad_weight(material),
        "bad-selection-position": dataclasses.replace(
            material, selection_position=material.selection_position + 1),
        "bad-selection-visible": dataclasses.replace(
            material, selection_visible=material.selection_visible + 1),
        "bad-selection-short": dataclasses.replace(
            material, selected=tuple(material.selected[:-1])),
        "bad-selection-long": dataclasses.replace(
            material,
            selected=tuple(material.selected) + (material.selected[-1],)),
        "bad-slot": dataclasses.replace(
            material,
            selected=(material.selection_visible,)
            + tuple(material.selected[1:])),
        "bad-order": dataclasses.replace(
            material,
            selected=(material.selected[0], material.selected[0])
            + tuple(material.selected[2:])),
    }


def _reference_step(case):
    state = impl.Ratio1ReuseAttentionRuntimeState(
        case.state_position, tuple(case.state_window))
    shared = impl.Ratio1ReuseAttentionSharedHistory(
        tuple(case.material.main_packed), tuple(case.material.main_scales))
    return impl._ratio1_reuse_attention_step(
        case.material.input, case.position, state, shared,
        case.material.selection(), case.material.params,
        shape=case.material.shape, max_precision=case.material.budget)


_EXPECTED = {}


def _expected(case):
    if case.expected_error is not None:
        raise AssertionError("structured rejection has no numeric expectation")
    key = (id(case.material), case.state_window, case.state_capacity,
           case.variant, case.position)
    if key in _EXPECTED:
        return _EXPECTED[key]
    try:
        result = _reference_step(case)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        raise AssertionError(
            f"{case.name}: success case rejected by the runtime reference: "
            f"{type(error).__name__}: {error}") from error
    prefix = tuple(result.state.swa_bf16)
    if case.state_capacity == "full":
        count = case.state_length()
        if len(prefix) > count:
            raise AssertionError(f"{case.name}: state prefix exceeds capacity")
        window = prefix + (SENT16,) * (count - len(prefix))
    else:
        window = prefix
    expected = {
        "state_position": result.state.next_position,
        "window": window,
        "hidden": tuple(result.attention.hidden_bf16),
        "current_kv": tuple(result.attention.current_kv_bf16),
    }
    _EXPECTED[key] = expected
    return expected


def expected_counts(case):
    shape = case.material.shape
    return {
        "window": case.state_length(),
        "hidden": shape[0],
        "current_kv": shape[3],
    }


def parse(case, line):
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {
            "error": match.group(1),
            "state": int(match.group(2)),
            "workspace": int(match.group(3)),
            "formal": int(match.group(4)),
            "tail": int(match.group(5)),
        }
    if line.endswith(" ; tail=1"):
        tail = 1
        body = line[:-len(" ; tail=1")]
    elif line.endswith(" ; tail=0"):
        tail = 0
        body = line[:-len(" ; tail=0")]
    else:
        raise AssertionError(f"{case.name}: response lacks a tail flag")
    segments = body.split(" ; ")
    if not segments or not segments[0].startswith(OK_PREFIX):
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    position_text = segments[0][len(OK_PREFIX):]
    if not position_text.startswith("state_position="):
        raise AssertionError(f"{case.name}: response lacks state_position")
    digits = position_text[len("state_position="):]
    if not re.fullmatch(r"[0-9]+", digits):
        raise AssertionError(f"{case.name}: malformed state_position")
    result = {"state_position": int(digits)}
    names = list(OUTPUT_FIELDS)
    if len(segments) - 1 != len(names) + 1:
        raise AssertionError(f"{case.name}: response field count differs")
    counts = expected_counts(case)
    for segment, name in zip(segments[1:], ("window", *names)):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = WIDTHS[name]
        if not re.fullmatch(r"[0-9a-f]*", payload) or len(payload) % width:
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    result["tail"] = tail
    return result


def build_fixtures():
    fixtures = {}

    for position in (3, 7):
        case = _case(f"runtime-p{position}", numeric.reuse_material(position))
        fixtures[case.name] = case

    for position in (126, 127, 128, 129):
        case = _case(f"runtime-p{position}", numeric.reuse_material(position))
        fixtures[case.name] = case

    for position in (510, 511, 512, 520):
        material = numeric.reuse_material(position, selection_variant=1)
        case = _case(f"runtime-p{position}", material)
        fixtures[case.name] = case

    for tag, shape in (("2x64", SHAPE), ("1x64", SHAPE_SINGLE),
                       ("1x96", SHAPE_WIDE)):
        case = _case(f"runtime-shape-{tag}",
                     numeric.reuse_material(3, shape=shape))
        fixtures[case.name] = case

    sensitive = numeric.sensitive_material(7, distinct=True)
    common = numeric.sensitive_material(7)
    fixtures["runtime-sensitive"] = _case("runtime-sensitive", sensitive)
    fixtures["runtime-sensitive-common"] = _case(
        "runtime-sensitive-common", common)

    fixtures["runtime-p3-full-state"] = _case(
        "runtime-p3-full-state", numeric.reuse_material(3),
        state_capacity="full")
    fixtures["runtime-p128-full-state"] = _case(
        "runtime-p128-full-state", numeric.reuse_material(128),
        state_capacity="full")

    base = numeric.reuse_material(3)
    mutations = _window_mutations(base)
    for variant, material in mutations.items():
        name = f"runtime-{variant}"
        fixtures[name] = _invalid(name, material, variant=variant)
    fixtures["runtime-bad-input"] = _invalid(
        "runtime-bad-input",
        dataclasses.replace(base,
                            input=(fx.INF16,) + tuple(base.input[1:])),
        variant="bad-input")
    fixtures["runtime-bad-history"] = _invalid(
        "runtime-bad-history", base,
        state_window=(fx.INF16,) + tuple(base.swa[1:]),
        variant="bad-history")
    fixtures["runtime-bad-position"] = _invalid(
        "runtime-bad-position", numeric.reuse_material(0),
        variant="bad-position", position_override=CONTEXT)
    fixtures["runtime-bad-state-position"] = _invalid(
        "runtime-bad-state-position", base, variant="bad-state-position")
    fixtures["runtime-bad-state-past-end"] = _invalid(
        "runtime-bad-state-past-end", base, variant="bad-state-past-end")
    fixtures["runtime-short-state"] = _invalid(
        "runtime-short-state", base, variant="short-state")
    fixtures["runtime-short-state-capacity"] = _invalid(
        "runtime-short-state-capacity", base, variant="short-state-capacity")
    for variant in ("short-main-packed", "short-main-scales", "short-selected",
                    "short-hidden", "short-current", "short-work-candidates",
                    "short-work-indices", "short-work-attention",
                    "short-work-inverse", "short-work-hidden", "alias-work",
                    "short-wo-a", "short-wo-b-codes", "short-sink"):
        name = f"runtime-{variant}"
        fixtures[name] = _invalid(name, base, variant=variant)

    fixtures["runtime-runtime-failure"] = _case(
        "runtime-runtime-failure", base, variant="runtime-failure",
        expected_error=ERROR_KINDS, external=False)
    fixtures["runtime-exhaust"] = _case(
        "runtime-exhaust", dataclasses.replace(base, budget=1),
        variant="exhaust", expected_error=ERROR_KINDS, external=False)
    unselected = numeric.reuse_material(512, selection_variant=1)
    unselected = dataclasses.replace(
        unselected, main_scales=(0,) + tuple(unselected.main_scales[1:]))
    fixtures["runtime-unselected-illegal-scale"] = _case(
        "runtime-unselected-illegal-scale", unselected,
        variant="unselected-illegal-scale")
    return fixtures


FIXTURES = build_fixtures()

_TRAJECTORY_CASES = None


def trajectory_cases():
    """Build the p=0..3 reference trajectory only when a test asks for it."""
    global _TRAJECTORY_CASES
    if _TRAJECTORY_CASES is None:
        cases = []
        state_window = ()
        for position in (0, 1, 2, 3):
            case = _case(f"runtime-traj-p{position}",
                         numeric.reuse_material(position),
                         state_window=state_window)
            cases.append(case)
            state_window = tuple(_expected(case)["window"])
        _TRAJECTORY_CASES = tuple(cases)
    return _TRAJECTORY_CASES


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
    environment["ASAN_OPTIONS"] = STRICT_ASAN
    environment["UBSAN_OPTIONS"] = STRICT_UBSAN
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
    "tests/attn/ratio1_reuse_attention_runtime_exec.cpp",
    "tests/attn/test_ratio1_reuse_attention_runtime_scalar.py",
    "tests/attn/ratio1_reuse_attention_fixture.h",
    "tests/attn/ratio1_reuse_attention_fixture.py",
    "tests/attn/ratio1_reuse_attention_numeric.py",
    "tests/attn/compressed_attention_fixture.h",
    "include/df/attn/ratio1_reuse_attention.h",
    "include/df/attn/ratio1_reuse_attention_runtime.h",
    "include/df/attn/ratio1_reuse_selection.h",
    "src/attn/ratio1_reuse_attention.cpp",
    "src/attn/ratio1_reuse_attention_detail.h",
    "src/attn/ratio1_reuse_attention_runtime.cpp",
    "src/attn/ratio1_reuse_attention_runtime_detail.h",
    "ref/ratio1_reuse_attention_runtime.py",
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


def _write_private(path, data):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
    os.chmod(path, 0o600)


def _write_private_text(path, text):
    _write_private(path, text.encode("utf-8"))


def _save_invocation(exe, cases, stdin_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    exe_path = Path(exe).resolve()
    profile = "asan" if exe_path in ASAN_EXES else "plain"
    exe_hash = evidence.get("exe_before_sha256")
    serial = next(_INVOCATION_COUNTER)
    stem = (f"{serial:05d}-{exe_path.name}-"
            f"{(exe_hash or 'nohash')[:12]}-{profile}")
    directory = Path(ARTIFACTS) / stem
    directory.mkdir(parents=True, exist_ok=False)
    stdin_path = directory / "stdin.bin"
    stdout_path = directory / "stdout.bin"
    stderr_path = directory / "stderr.bin"
    environment_path = directory / "environment.json"
    meta_path = directory / "metadata.json"
    stdout_bytes = evidence.get("stdout_bytes", b"") or b""
    stderr_bytes = evidence.get("stderr_bytes", b"") or b""
    _write_private(stdin_path, stdin_bytes)
    _write_private(stdout_path, stdout_bytes)
    _write_private(stderr_path, stderr_bytes)
    _write_private_text(
        environment_path,
        json.dumps(evidence.get("launch_environment") or {}, indent=2,
                   sort_keys=True) + "\n")
    metadata = {
        "invocation": serial,
        "cases": [case.name for case in cases],
        "variants": [case.variant for case in cases],
        "state_capacity": [case.state_capacity for case in cases],
        "exe": str(exe_path),
        "exe_sha256": exe_hash,
        "exe_before_sha256": exe_hash,
        "exe_after_sha256": evidence.get("exe_after_sha256"),
        "source_before_sha256": evidence.get("source_before"),
        "source_after_sha256": evidence.get("source_after"),
        "start_time_ns": evidence.get("start_time_ns"),
        "end_time_ns": evidence.get("end_time_ns"),
        "elapsed_ns": (None if evidence.get("start_time_ns") is None or
                       evidence.get("end_time_ns") is None
                       else evidence["end_time_ns"] - evidence["start_time_ns"]),
        "profile": profile,
        "argv": evidence.get("argv"),
        "returncode": evidence.get("returncode"),
        "execution_error": evidence.get("execution_error"),
        "timeout": bool(evidence.get("timeout", False)),
        "launch_env_explicit": evidence.get("launch_env_explicit"),
        "stdin_sha256": _digest(stdin_bytes),
        "stdout_sha256": _digest(stdout_bytes),
        "stderr_sha256": _digest(stderr_bytes),
        "stdin_length": len(stdin_bytes),
        "stdout_length": len(stdout_bytes),
        "stderr_length": len(stderr_bytes),
        "stdin_file": str(stdin_path),
        "stdout_file": str(stdout_path),
        "stderr_file": str(stderr_path),
        "environment_file": str(environment_path),
        "metadata_file": str(meta_path),
    }
    _write_private_text(meta_path, json.dumps(metadata, indent=2) + "\n")
    evidence["artifacts"] = metadata
    return metadata


def raw_execution(exe, cases, preload=None, extra=(), timeout=1800):
    """Run cases through one executor and retain raw bytes before decoding."""
    batch = [cases] if isinstance(cases, StepCase) else list(cases)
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
        responses = [parse(item, line) for item, line in zip(batch, lines)]
    except AssertionError as error:
        raise ExecutorFailure(str(error), evidence) from error
    evidence["responses"] = responses
    return (responses[0] if isinstance(cases, StepCase) else responses), evidence


def execute(exe, cases, preload=None, extra=(), timeout=1800):
    return raw_execution(exe, cases, preload, extra, timeout)[0]


def response_equal(first, second):
    return set(first) == set(second) and all(
        value == second[name] for name, value in first.items())


def execute_all(cases, extra=()):
    if not EXES:
        raise AssertionError("no executor configured")
    single = isinstance(cases, StepCase)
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


def _allowed_errors(allowed):
    return (allowed,) if isinstance(allowed, str) else tuple(allowed)


def _assert_error(test, case, response, wanted):
    test.assertIn("error", response, response)
    test.assertIn(response["error"], _allowed_errors(wanted["error"]), response)
    test.assertEqual(response["state"], 0, response)
    test.assertEqual(response["formal"], 0, response)
    test.assertEqual(response["tail"], 1, response)
    if wanted["workspace"] is not None:
        test.assertEqual(response["workspace"], wanted["workspace"], response)


def check_case(test, case, response):
    if case.expected_error is not None:
        _assert_error(test, case, response, {
            "error": case.expected_error,
            "workspace": 0 if case.external else None,
        })
        return
    wanted = _expected(case)
    test.assertNotIn("error", response, response)
    test.assertEqual(response["tail"], 1, case.name)
    for name, target in wanted.items():
        if name == "state_position":
            test.assertEqual(response[name], target, f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", response[name], target)


def check(case, response):
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    if case.expected_error is not None:
        raise AssertionError("rejection case has no numeric expectation")
    wanted = _expected(case)
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    return [name for name in wanted if response.get(name) != wanted[name]]


class ParityTests(unittest.TestCase):
    def test_empty_state_trajectory_p0_to_p3(self):
        reference_cases = trajectory_cases()
        for binary in EXES:
            state_window = ()
            for reference_case in reference_cases:
                case = _case(reference_case.name, reference_case.material,
                             state_window=state_window)
                with self.subTest(executable=str(binary), case=case.name):
                    response = execute(binary, case)
                    if "window" in response:
                        state_window = response["window"]
                    check_case(self, reference_case, response)
                    self.assertEqual(response["state_position"],
                                     reference_case.position + 1)

    def test_window_boundaries_126_to_129(self):
        cases = [FIXTURES[f"runtime-p{position}"]
                 for position in (126, 127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(
                    len(response["window"]),
                    min(case.position + 1, WINDOW - 1) * case.material.shape[3])

    def test_topk_boundaries_511_512_513_521(self):
        for position in (510, 511, 512, 520):
            case = FIXTURES[f"runtime-p{position}"]
            response = execute_all(case)
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(case.material.rows, position + 1)
                self.assertEqual(len(case.material.selected),
                                 min(TOPK, position + 1))

    def test_shape_2x64(self):
        case = FIXTURES["runtime-shape-2x64"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertEqual(len(response["current_kv"]), 64)

    def test_shape_1x64(self):
        case = FIXTURES["runtime-shape-1x64"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertEqual(len(response["current_kv"]), 64)

    def test_shape_1x96(self):
        case = FIXTURES["runtime-shape-1x96"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertEqual(len(response["current_kv"]), 96)

    def test_full_capacity_tail_is_preserved(self):
        cases = [FIXTURES["runtime-p3-full-state"],
                 FIXTURES["runtime-p128-full-state"]]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(len(response["window"]), case.state_length())

    def test_unselected_payload_scale_is_not_touched(self):
        case = FIXTURES["runtime-unselected-illegal-scale"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertNotIn(0, case.material.selected)
        self.assertEqual(case.material.main_scales[0], 0)

    def test_sensitive_material_distinguishes_outputs(self):
        distinct = FIXTURES["runtime-sensitive"]
        common = FIXTURES["runtime-sensitive-common"]
        responses = execute_all([distinct, common])
        check_case(self, distinct, responses[0])
        check_case(self, common, responses[1])
        self.assertNotEqual(responses[0]["hidden"], responses[1]["hidden"])
        self.assertEqual(distinct.material.selected, common.material.selected)

    def test_executables_share_one_reference_per_material(self):
        cases = [FIXTURES["runtime-p3"], FIXTURES["runtime-p128"]]
        responses = execute_all(cases)
        for case, response in zip(cases, responses):
            check_case(self, case, response)
        before = len(_EXPECTED)
        execute_all(cases)
        self.assertEqual(len(_EXPECTED), before)

    def test_comparator_negative_control_detects_changed_state(self):
        case = FIXTURES["runtime-p128"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertEqual(numeric_mismatches(case, response), [])
        changed = dict(response)
        window = list(response["window"])
        window[0] ^= 0x0001
        changed["window"] = tuple(window)
        self.assertIn("window", numeric_mismatches(case, changed))
        changed = dict(response)
        changed["state_position"] += 1
        self.assertIn("state_position", numeric_mismatches(case, changed))

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            self.assertNotEqual(tuple(case.material.shape), MODEL_SHAPE)


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        names = ("runtime-bad-input", "runtime-bad-history",
                 "runtime-bad-scale", "runtime-bad-sink",
                 "runtime-bad-weight", "runtime-bad-selection-position",
                 "runtime-bad-selection-visible", "runtime-bad-selection-short",
                 "runtime-bad-selection-long", "runtime-bad-slot",
                 "runtime-bad-order")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["state"], 0)
                self.assertEqual(response["workspace"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["tail"], 1)

    def test_position_and_progress_are_rejected(self):
        names = ("runtime-bad-position", "runtime-bad-state-position",
                 "runtime-bad-state-past-end")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["state"], 0)
                self.assertEqual(response["workspace"], 0)

    def test_capacity_and_storage_probes_are_rejected(self):
        names = ("runtime-short-state", "runtime-short-state-capacity",
                 "runtime-short-main-packed", "runtime-short-main-scales",
                 "runtime-short-selected", "runtime-short-hidden",
                 "runtime-short-current", "runtime-short-work-candidates",
                 "runtime-short-work-indices", "runtime-short-work-attention",
                 "runtime-short-work-inverse", "runtime-short-work-hidden",
                 "runtime-alias-work", "runtime-short-wo-a",
                 "runtime-short-wo-b-codes", "runtime-short-sink")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace"], 0)

    def test_selected_scale_rejected_before_numeric(self):
        case = FIXTURES["runtime-bad-scale"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertEqual(response["error"], "invalid_argument")

    def test_unselected_illegal_scale_can_succeed(self):
        case = FIXTURES["runtime-unselected-illegal-scale"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertNotIn("error", response)

    def test_runtime_failure_and_exhaust_publish_nothing(self):
        for name in ("runtime-runtime-failure", "runtime-exhaust"):
            case = FIXTURES[name]
            response = execute_all(case)
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["state"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["tail"], 1)

    def test_failure_does_not_change_external_material_or_state(self):
        case = FIXTURES["runtime-bad-state-position"]
        response = execute_all(case)
        check_case(self, case, response)
        self.assertEqual(response["state"], 0)
        self.assertEqual(response["workspace"], 0)
        self.assertEqual(response["formal"], 0)

    def test_success_reference_rejection_cannot_pass_parity(self):
        case = FIXTURES["runtime-p7"]
        _EXPECTED.clear()
        with patch.object(impl, "_ratio1_reuse_attention_step",
                          side_effect=ValueError("rejected")):
            with self.assertRaisesRegex(AssertionError,
                                        "success case rejected"):
                _expected(case)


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
            raise RuntimeError("P0063 runtime error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0063 runtime skip control")

    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SAVE_REQUESTS
        saved = (list(EXES), set(ASAN_EXES), ASAN_PRELOAD, ARTIFACTS,
                 SAVE_REQUESTS)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            (EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS,
             SAVE_REQUESTS) = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_asan_arguments_and_preload_scope(self):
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
                with patch.dict(os.environ, {
                        "LD_PRELOAD": "/existing.so",
                        "ASAN_OPTIONS": "detect_leaks=0",
                        "UBSAN_OPTIONS": "halt_on_error=0"}):
                    environment = launch_env(marked)
                    parent = dict(os.environ)
            finally:
                ASAN_EXES, ASAN_PRELOAD = saved
        self.assertEqual(environment["LD_PRELOAD"],
                         f"{library}:/existing.so")
        self.assertEqual(environment["ASAN_OPTIONS"], STRICT_ASAN)
        self.assertEqual(environment["UBSAN_OPTIONS"], STRICT_UBSAN)
        self.assertEqual(parent["ASAN_OPTIONS"], "detect_leaks=0")
        self.assertEqual(parent["UBSAN_OPTIONS"], "halt_on_error=0")
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-preload",
                         str(library), "--suite", "harness",
                         "--case", "p7"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe", str(EXES[0]),
                         "--suite", "harness", "--case", "p7"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe",
                         "/nonexistent/other", "--asan-preload",
                         str(library), "--suite", "harness",
                         "--case", "p7"])

    def test_fake_executables_are_detected(self):
        sample = FIXTURES["runtime-p7"]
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

    def test_malformed_requests_exit_nonzero(self):
        sample = FIXTURES["runtime-p7"]
        line = sample.line()
        header, _, payload = line.partition(" : ")
        fields = payload.split(" ; ")
        shape = sample.token()

        def joined(parts):
            return header + " : " + " ; ".join(parts)

        tokens = header.split(" ")
        malformed = (
            line.replace(VERSION, "ratio1-reuse-attention-runtime-v0", 1),
            line.replace("op=reuse-runtime", "op=reuse", 1),
            line.replace(f"shape={shape}", "shape=32x32x1x65x1x32", 1),
            line.replace(f"shape={shape}", "shape=32x32x1x64x1x32x1", 1),
            line.replace(f"shape={shape}", "shape=64x64x1x64x1x32", 1),
            line.replace("state=prefix", "state=bogus", 1),
            line.replace("variant=correct", "variant=bogus", 1),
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
                self.assertIn("ratio1_reuse_attention_runtime_exec:",
                              process.stderr)

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run_suite(unittest.TestSuite([case]))
                self.assertEqual(code, 1)

    def test_no_match_any_filter_arbitrary_cwd(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "empty_state", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "all", "--case",
            "empty_state"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "runtime-p7"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--exe",
                 str(EXES[0]), "--suite", "parity", "--case", "no-such-case"],
                text=True, capture_output=True, timeout=120, cwd=directory)
        self.assertEqual(process.returncode, 2)
        self.assertIn(f"{MARKER} 0", process.stdout)

    def test_fixture_filter_respects_suite(self):
        for suite, expected in (("parity", 2), ("contract", 0),
                                ("harness", 2)):
            with self.subTest(suite=suite):
                code, output, _ = self.invoke([
                    "--exe", str(EXES[0]), "--suite", suite, "--case",
                    "runtime-bad-input"])
                self.assertEqual(code, expected)
                if expected == 2:
                    self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "runtime-p7"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)

    def test_json_summary_artifacts_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory) / "artifacts"
            requests = Path(directory) / "requests"
            code, output, _ = self.invoke([
                "--exe", str(EXES[0]), "--suite", "parity", "--case",
                "runtime-p7", "--json", "--artifacts", str(artifacts),
                "--save-request", str(requests)])
            metadata = json.loads("\n".join(output.splitlines()[1:]))
            self.assertEqual(code, 0)
            self.assertEqual(metadata["suite"], "parity")
            self.assertEqual(metadata["count"], 1)
            self.assertEqual(metadata["success"], 1)
            self.assertEqual(metadata["failures"], [])
            records = [json.loads(path.read_text())
                       for path in sorted(artifacts.glob("*/metadata.json"))]
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["cases"], ["runtime-p7"])
            self.assertEqual(record["returncode"], 0)
            self.assertFalse(record["timeout"])
            self.assertIsNotNone(record["exe_sha256"])
            self.assertEqual(record["exe_sha256"], record["exe_after_sha256"])
            self.assertEqual(record["source_before_sha256"],
                             record["source_after_sha256"])
            for name in ("stdin", "stdout", "stderr"):
                path = Path(record[f"{name}_file"])
                data = path.read_bytes()
                self.assertEqual(_digest(data), record[f"{name}_sha256"])
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            environment = Path(record["environment_file"])
            self.assertEqual(environment.stat().st_mode & 0o777, 0o600)
            self.assertEqual(
                Path(record["metadata_file"]).stat().st_mode & 0o777, 0o600)
            self.assertGreater(Path(record["stdin_file"]).stat().st_size, 0)
            self.assertGreater(Path(record["stdout_file"]).stat().st_size, 0)
            self.assertEqual(Path(record["stderr_file"]).read_bytes(), b"")
            self.assertEqual(record["stderr_sha256"], _digest(b""))
            self.assertTrue((requests / "runtime-p7.txt").is_file())


def _raw_response(case):
    process = subprocess.run(
        [str(EXES[0])], input=case.line() + "\n", text=True,
        capture_output=True, timeout=60, env=launch_env(EXES[0]))
    if process.returncode or process.stderr or not process.stdout.strip():
        raise AssertionError(
            f"cannot read a raw response: {process.returncode} {process.stderr}")
    return process.stdout.strip()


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
                check_case(unittest.TestCase(), case, execute_all(case))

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
        "requests": (None if SAVE_REQUESTS is None else str(SAVE_REQUESTS)),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if not result.wasSuccessful() or result.skipped:
        sys.stderr.write(stream.getvalue())
        return 1
    return 0


def _save_requests(directory):
    if directory is None:
        return
    directory = Path(directory)
    if directory.exists():
        raise SystemExit("--save-request target must not already exist")
    directory.mkdir(parents=True)
    for name, case in FIXTURES.items():
        _write_private_text(directory / f"{name}.txt", case.line() + "\n")


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SAVE_REQUESTS
    parser = argparse.ArgumentParser(
        description="P0063 ratio-1 Reuse runtime production acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--save-request", type=Path)
    arguments = parser.parse_args(argv)
    EXES = list(arguments.exe)
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    ARTIFACTS = arguments.artifacts
    SAVE_REQUESTS = arguments.save_request
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None:
        if not ASAN_PRELOAD.is_file():
            parser.error("--asan-preload must name an existing library")
        if not ASAN_EXES <= {path.resolve() for path in EXES}:
            parser.error("every --asan-exe must also be passed as --exe")
    if not EXES:
        parser.error("--exe is required")
    if ARTIFACTS is not None:
        if ARTIFACTS.exists():
            parser.error("--artifacts target must not already exist")
        ARTIFACTS.mkdir(parents=True)
    _save_requests(SAVE_REQUESTS)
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
