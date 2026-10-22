#!/usr/bin/env python3
"""P0042 production SWA-attention parity through the versioned executor.

Correct expectations come only from the reviewed ``ref/swa_attention.py``
``_evaluate(..., observe=True)`` at the same private shape.  Wrong-wiring
expectations call that same reviewed composition while replacing exactly one
seam (sparse window/candidates, KV write-back, forward/inverse rotation); the
executor's own arithmetic is never the expectation.  One cached oracle run per
profile feeds ordinary, trace and every repeated ``--exe``.

Private reduced matrix shape: D=32, Q rank=32, A=64, L=512, G=64, O=1.  The
model's heads, head_dim, window and RoPE width stay real, so all 64 heads and
512 channels are actually evaluated and all 64 output groups carry payload.
"""

import argparse
import contextlib
import dataclasses
import io
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "attn")]

from ref import swa_attention as impl  # noqa: E402

EXES = []
VERSION = "swa-attention-v1"
MARKER = "P0042_SWA_ATTENTION_SCALAR_CASES"
SHAPE = (32, 32, 64, 512, 64, 1)
PROFILES = {"p0": 0, "p1": 1, "p65": 65, "p127": 127, "p128": 128}
WINDOW = 128
D, QRANK, HEADS, HEAD_DIM, GROUPS, ORANK = SHAPE
QCOUNT = HEADS * HEAD_DIM
L = HEAD_DIM

INPUT_ANCHORS = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81,
                 0x8000, 0x0001, 0x4123, 0xC0A0, 0x3F00, 0xBF80)
NORM_ANCHORS = (0x3F80, 0xBF40, 0x4040, 0x3F00, 0xBE80, 0x3E80,
                0x4080, 0xC000, 0x3FC0, 0x4000, 0xBF00, 0x3F20)
GROUP_ANCHORS = (0x3F80, 0xBF00, 0x3E80, 0xBE00, 0x4000, 0xBF80,
                 0x3D80, 0xBD00, 0x4080, 0xC000, 0x3F40, 0xBE80)
SINK_ANCHORS = (0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000)
VALID_CODES = tuple(code for code in range(256) if code not in (0x7F, 0xFF))

WIRE = {
    "hidden": "hidden_bf16", "current": "current_kv_bf16",
    "projected_q": "projected_q_bf16", "projected_kv": "projected_kv_bf16",
    "rotated_q": "rotated_q_bf16", "rotated_kv": "rotated_kv_bf16",
    "kv_codes": "kv_codes", "kv_scales": "kv_scales",
    "window": "window_bf16", "indices": "indices",
    "attention": "attention_bf16", "inverse": "inverse_bf16",
}
SPARSE_VARIANTS = frozenset(("omit-current", "duplicate-current",
                             "history-reversed", "compact-padding",
                             "moved-padding"))
DEQUANT_VARIANTS = frozenset(("stale-old-row", "bypass-quant"))
ROPE_VARIANTS = frozenset(("forward-position-zero", "inverse-position-zero",
                           "omit-inverse"))
# Layout (window/indices) is not a numerical fault signal. Every wrong wiring
# must move at least one actual computed landing point.
NUMERIC_FIELDS = ("hidden", "current", "projected_q", "projected_kv",
                  "rotated_q", "rotated_kv", "kv_codes", "kv_scales",
                  "attention", "inverse")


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


def history_sequence(rows):
    return tuple(INPUT_ANCHORS[(channel + 7 + row * 5) % len(INPUT_ANCHORS)]
                 for row in range(rows) for channel in range(L))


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
    return (
        sequence(D, INPUT_ANCHORS),
        position,
        history_sequence(rows),
        matrix(QRANK, D, 1),
        sequence(QRANK, NORM_ANCHORS, 2),
        matrix(QCOUNT, QRANK, 2, scale_base=0x74),
        matrix(HEAD_DIM, D, 7),
        sequence(HEAD_DIM, NORM_ANCHORS, 7),
        grouped(GROUPS, ORANK, QCOUNT // GROUPS, 2),
        matrix(D, GROUPS * ORANK, 3),
        sequence(HEADS, SINK_ANCHORS),
    )


def window_rows(profile):
    position = PROFILES[profile]
    return (0 if position == 0 else min(position, WINDOW - 1)) + 1


def slots(profile):
    return 1 if PROFILES[profile] == 0 else WINDOW


@lru_cache(maxsize=None)
def oracle(profile):
    """The reviewed composition, observed once per profile and reused."""
    return impl._evaluate(*fixture_args(profile), shape=SHAPE, observe=True)


@lru_cache(maxsize=None)
def oracle_variant(profile, variant):
    """Reviewed composition with exactly one wrong seam; returns (trace, consumed)."""
    args = fixture_args(profile)
    base = oracle(profile)
    rows = window_rows(profile)
    if variant in SPARSE_VARIANTS:
        window = base.window_bf16
        indices = base.indices
        if variant == "history-reversed":
            history = [window[row * L:(row + 1) * L] for row in range(rows - 1)]
            window = tuple(value for row in reversed(history) for value in row) + \
                tuple(window[-L:])
            mapped = tuple(indices)
        else:
            mapped = list(indices)
            if variant == "omit-current":
                mapped = [-1 if value == rows - 1 else value for value in mapped]
            elif variant == "duplicate-current":
                first = next((value for value in mapped if value != -1), None)
                if first is not None:
                    first_slot = mapped.index(first)
                    mapped = [rows - 1 if slot == first_slot else value
                              for slot, value in enumerate(mapped)]
            elif variant == "compact-padding":
                mapped = [value for value in mapped if value != -1]
            elif variant == "moved-padding":
                valid = [value for value in mapped if value != -1]
                mapped = valid + [-1] * (len(mapped) - len(valid))
            mapped = tuple(mapped)
        real = impl.sparse._evaluate

        def hooked(q, kv, kv_rows, selected, sink, *, shape, **kwargs):
            return real(q, tuple(window), kv_rows, tuple(mapped), sink,
                        shape=shape, **kwargs)

        with patch.object(impl.sparse, "_evaluate", side_effect=hooked):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
        return trace, tuple(window), tuple(mapped)

    if variant in DEQUANT_VARIANTS:
        if variant == "stale-old-row":
            row = base.window_bf16[(rows - 2) * L:(rows - 1) * L]
        else:
            row = base.rotated_kv_bf16

        def dequant_hook(*values, **kwargs):
            return SimpleNamespace(data=tuple(row))

        with patch.object(impl, "dequantize_swa", side_effect=dequant_hook):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
        return trace, None, None

    if variant in ROPE_VARIANTS:
        real = impl.rope._evaluate

        def rope_hook(position, profile_name, q, kv=None, *, inverse=False,
                      observe=False, shape=None, max_precision=12288, **kwargs):
            if inverse:
                if variant == "omit-inverse":
                    return tuple(q)
                if variant == "inverse-position-zero":
                    position = 0
                return real(position, profile_name, q, inverse=True, shape=shape,
                            max_precision=max_precision, **kwargs)
            if variant == "forward-position-zero":
                position = 0
            return real(position, profile_name, q, kv, shape=shape,
                        max_precision=max_precision, **kwargs)

        with patch.object(impl.rope, "_evaluate", side_effect=rope_hook):
            trace = impl._evaluate(*args, shape=SHAPE, observe=True)
        return trace, None, None

    raise AssertionError(variant)


def expected_lengths(case):
    result = {"hidden": D, "current": L}
    if case.trace:
        result.update(
            projected_q=QCOUNT, projected_kv=L, rotated_q=QCOUNT,
            rotated_kv=L, kv_codes=L, kv_scales=L // 32,
            window=window_rows(case.profile) * L,
            indices=(window_rows(case.profile)
                     if case.variant == "compact-padding"
                     else slots(case.profile)),
            attention=QCOUNT, inverse=QCOUNT,
        )
    return result


def parse(case, line):
    if line.startswith(f"{VERSION} err "):
        parts = line.split()
        if (len(parts) != 5 or parts[:2] != [VERSION, "err"]
                or parts[2] not in ("invalid_argument", "runtime_error",
                                    "overflow_error")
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
        width = 2 if name in ("kv_codes", "kv_scales") else 8 if name == "indices" else 4
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(token, 16) for token in tokens)
        if len(values) != lengths[name]:
            raise AssertionError(f"{case.name}: {name} length {len(values)} != {lengths[name]}")
        if name == "indices":
            values = tuple(value - (1 << 32) if value >= (1 << 31) else value
                           for value in values)
        result[name] = values
    if set(result) != set(lengths):
        raise AssertionError(f"{case.name}: response fields differ {set(result) ^ set(lengths)}")
    return result


def response_equal(first, second):
    if set(first) != set(second):
        return False
    for name, value in first.items():
        other = second[name]
        if name == "hidden":
            if not hidden_equal(value, other):
                return False
        elif value != other:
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


def is_bf16_nan(bits):
    return (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0


def hidden_equal(actual, wanted):
    if len(actual) != len(wanted):
        return False
    return all((is_bf16_nan(left) and is_bf16_nan(right)) or left == right
               for left, right in zip(actual, wanted))


def reference_value(reference, name):
    if name in ("hidden_bf16", "current_kv_bf16"):
        return tuple(getattr(reference.output, name))
    return tuple(getattr(reference, name))


def compare(test, label, actual, wanted, *, nan_class_equal=False):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    if nan_class_equal and hidden_equal(actual, wanted):
        return
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if nan_class_equal and is_bf16_nan(got) and is_bf16_nan(want):
            continue
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_trace(test, case, response, reference):
    test.assertNotIn("error", response, response)
    names = WIRE if case.trace else {"hidden": "hidden_bf16",
                                     "current": "current_kv_bf16"}
    for wire, name in names.items():
        if wire not in response:
            test.fail(f"{case.name}: missing {wire}")
        compare(test, f"{case.name}.{wire}", response[wire],
                reference_value(reference, name), nan_class_equal=wire == "hidden")


def check_variant(test, case, response, reference, consumed_window,
                  consumed_indices):
    test.assertNotIn("error", response, response)
    sparse = case.variant in SPARSE_VARIANTS
    for wire, name in WIRE.items():
        if sparse and wire in ("window", "indices"):
            continue
        compare(test, f"{case.name}.{wire}", response[wire],
                reference_value(reference, name), nan_class_equal=wire == "hidden")
    if sparse:
        compare(test, f"{case.name}.window", response["window"], consumed_window)
        compare(test, f"{case.name}.indices", response["indices"], consumed_indices)


def divergence(case, response, baseline):
    """Numerical difference from the same-case C++ correct baseline.

    Window/indices are layout only; final hidden compares NaN by class only.
    """
    for wire in NUMERIC_FIELDS:
        got, want = response[wire], baseline[wire]
        if wire == "hidden":
            if not hidden_equal(got, want):
                return wire
        elif got != want:
            return wire
    return None


CORRECT_CASES = (
    Case("p0.ordinary", "p0", False),
    Case("p0.trace", "p0", True),
    Case("p1.trace", "p1", True),
    Case("p65.trace", "p65", True),
    Case("p127.trace", "p127", True),
    Case("p128.trace", "p128", True),
)

VARIANT_CASES = (
    Case("omit-current", "p1", True, "omit-current"),
    Case("duplicate-current", "p1", True, "duplicate-current"),
    Case("history-reversed", "p65", True, "history-reversed"),
    Case("stale-old-row", "p1", True, "stale-old-row"),
    Case("bypass-quant", "p1", True, "bypass-quant"),
    Case("forward-position-zero", "p1", True, "forward-position-zero"),
    Case("inverse-position-zero", "p1", True, "inverse-position-zero"),
    Case("omit-inverse", "p1", True, "omit-inverse"),
    Case("compact-padding", "p65", True, "compact-padding"),
    Case("moved-padding", "p65", True, "moved-padding"),
)


class ParityTests(unittest.TestCase):
    def test_reduced_shape_parity_across_representative_positions(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_trace(self, case, response, oracle(case.profile))
        indexed = {case.name: response for case, response in zip(CORRECT_CASES, responses)}
        self.assertEqual(indexed["p0.ordinary"]["hidden"], indexed["p0.trace"]["hidden"])
        self.assertEqual(indexed["p0.ordinary"]["current"], indexed["p0.trace"]["current"])
        self.assertEqual(indexed["p0.trace"]["indices"], (0,))
        self.assertEqual(indexed["p1.trace"]["indices"], (-1,) * 126 + (0, 1))
        self.assertEqual(indexed["p65.trace"]["indices"], (-1,) * 62 + tuple(range(66)))
        self.assertEqual(indexed["p127.trace"]["indices"], tuple(range(WINDOW)))
        self.assertEqual(indexed["p128.trace"]["indices"], tuple(range(WINDOW)))
        self.assertNotEqual(indexed["p128.trace"]["rotated_q"],
                            indexed["p127.trace"]["rotated_q"])
        self.assertNotEqual(indexed["p128.trace"]["rotated_kv"],
                            indexed["p127.trace"]["rotated_kv"])

    def test_all_64_heads_and_512_channels_are_actually_evaluated(self):
        responses = run_cached(CORRECT_CASES)
        response = {case.name: item for case, item in zip(CORRECT_CASES, responses)}["p65.trace"]
        for field in ("rotated_q", "attention", "inverse"):
            values = response[field]
            self.assertEqual(len(values), QCOUNT)
            rows = [values[head * L:(head + 1) * L] for head in range(HEADS)]
            self.assertTrue(all(any(row) for row in rows), field)
            self.assertGreater(len(set(rows)), 1, field)
        self.assertEqual(len(response["hidden"]), D)
        self.assertTrue(any(response["hidden"]))
        self.assertEqual(len(response["current"]), L)
        self.assertTrue(any(response["current"]))
        self.assertEqual(len(response["kv_codes"]), L)
        self.assertEqual(len(response["kv_scales"]), L // 32)
        self.assertTrue(any(response["kv_codes"]))
        self.assertGreater(len(set(response["kv_scales"])), 1)

    def test_current_writeback_row_is_the_consumed_window_tail(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            if not case.trace:
                continue
            with self.subTest(case=case.name):
                trace = oracle(case.profile)
                self.assertEqual(len(response["window"]), window_rows(case.profile) * L)
                self.assertEqual(response["window"][-L:], response["current"])
                self.assertEqual(response["current"],
                                 tuple(trace.output.current_kv_bf16))
                if case.profile in ("p0", "p1", "p65"):
                    self.assertNotEqual(response["current"], response["rotated_kv"])
                self.assertEqual(response["kv_codes"], tuple(trace.kv_codes))
                self.assertEqual(response["kv_scales"], tuple(trace.kv_scales))
                history = fixture_args(case.profile)[2]
                self.assertEqual(response["window"][:len(history)], history)


class VariantTests(unittest.TestCase):
    def test_wrong_wiring_completes_matches_reference_and_differs_from_baseline(self):
        profiles = tuple(sorted({case.profile for case in VARIANT_CASES},
                                key=lambda profile: PROFILES[profile]))
        baseline_cases = tuple(Case(f"{profile}.trace", profile, True)
                               for profile in profiles)
        baselines = run_cached(baseline_cases)
        baseline_by_profile = {}
        for base_case, base_response in zip(baseline_cases, baselines):
            with self.subTest(baseline=base_case.name):
                check_trace(self, base_case, base_response, oracle(base_case.profile))
            baseline_by_profile[base_case.profile] = base_response
        responses = run_cached(VARIANT_CASES)
        for case, response in zip(VARIANT_CASES, responses):
            with self.subTest(case=case.name):
                reference, consumed_window, consumed_indices = oracle_variant(
                    case.profile, case.variant)
                check_variant(self, case, response, reference, consumed_window,
                              consumed_indices)
                baseline = baseline_by_profile[case.profile]
                self.assertIsNotNone(divergence(case, response, baseline),
                                     f"{case.name} has no numerical landing difference")
                base = oracle(case.profile)
                l = L
                if case.variant == "stale-old-row":
                    rows = window_rows(case.profile)
                    stale = base.window_bf16[(rows - 2) * l:(rows - 1) * l]
                    self.assertEqual(response["current"], stale)
                    self.assertNotEqual(response["current"],
                                        base.output.current_kv_bf16)
                    self.assertEqual(response["window"][-l:], response["current"])
                elif case.variant == "bypass-quant":
                    self.assertEqual(response["current"], response["rotated_kv"])
                    self.assertNotEqual(response["current"],
                                        base.output.current_kv_bf16)
                    self.assertEqual(response["window"][-l:], response["current"])
                elif case.variant == "forward-position-zero":
                    self.assertNotEqual(response["rotated_q"], base.rotated_q_bf16)
                    self.assertNotEqual(response["rotated_kv"], base.rotated_kv_bf16)
                    self.assertEqual(response["window"][-l:], response["current"])
                elif case.variant == "inverse-position-zero":
                    self.assertEqual(response["attention"], base.attention_bf16)
                    self.assertNotEqual(response["inverse"], base.inverse_bf16)
                elif case.variant == "omit-inverse":
                    self.assertEqual(response["inverse"], response["attention"])
                    self.assertNotEqual(response["inverse"], base.inverse_bf16)
                elif case.variant == "omit-current":
                    self.assertEqual(response["current"], base.output.current_kv_bf16)
                    self.assertEqual(response["indices"][-1], -1)
                elif case.variant == "duplicate-current":
                    self.assertEqual(response["current"], base.output.current_kv_bf16)
                    rows = window_rows(case.profile)
                    first_slot = slots(case.profile) - rows
                    self.assertEqual(response["indices"][first_slot], rows - 1)
                    self.assertEqual(response["indices"].count(rows - 1), 2)
                elif case.variant == "history-reversed":
                    reversed_window = tuple(
                        value for row in reversed(
                            [base.window_bf16[index * l:(index + 1) * l]
                             for index in range(window_rows(case.profile) - 1)])
                        for value in row) + tuple(base.window_bf16[-l:])
                    self.assertEqual(response["window"], reversed_window)
                elif case.variant == "compact-padding":
                    self.assertEqual(len(response["indices"]),
                                     window_rows(case.profile))
                elif case.variant == "moved-padding":
                    self.assertEqual(response["indices"][-1], -1)


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic_and_runtime_failure_only_changes_workspace(self):
        cases = [
            Case("bad-input", "p1", True, "bad-input"),
            Case("bad-history", "p65", True, "bad-history"),
            Case("bad-sink", "p0", True, "bad-sink"),
            Case("bad-precision", "p0", True, "correct", precision=100),
            Case("runtime-overflow", "p1", True, "runtime-overflow"),
        ]
        responses = run_cached(cases)
        for response in responses[:4]:
            with self.subTest(case="external"):
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertEqual(response.get("workspace"), 0, response)
                self.assertEqual(response.get("formal"), 0, response)
        runtime = responses[4]
        self.assertIn(runtime.get("error"),
                      ("invalid_argument", "runtime_error", "overflow_error"), runtime)
        self.assertEqual(runtime.get("workspace"), 1, runtime)
        self.assertEqual(runtime.get("formal"), 0, runtime)
        self.assertNotIn("hidden", runtime)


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
            execute([sample], exe=Path("/nonexistent/df_swa_attention_exec"))
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra",
                      "missing", "short"):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                response = execute([sample], extra=[f"--fault={fault}"],
                                   exe=EXES[0])[0]
                check_trace(self, sample, response, oracle(sample.profile))
        malformed = (
            "swa-attention-v0 op=evaluate profile=p0 trace=0 variant=correct",
            "swa-attention-v1",
            "swa-attention-v1 op=bogus profile=p0 trace=0 variant=correct",
            "swa-attention-v1 op=evaluate profile=p0 trace=0",
            "swa-attention-v1 op=evaluate profile=p0 profile=p1 trace=0 variant=correct",
            "swa-attention-v1 op=evaluate profile=bad trace=0 variant=correct",
            "swa-attention-v1 op=evaluate profile=p0 trace=2 variant=correct",
            "swa-attention-v1 op=evaluate profile=p0 trace=0 variant=bad",
            "swa-attention-v1 op=evaluate profile=p0 trace=0 variant=correct extra=1",
            "swa-attention-v1 op=evaluate profile=p0 trace=x variant=correct",
            "swa-attention-v1 op=evaluate profile=p0 trace=0 variant=correct precision=abc",
        )
        for line in malformed:
            with self.subTest(line=line):
                process = subprocess.run([str(EXES[0])], input=line + "\n",
                                         text=True, capture_output=True,
                                         timeout=60)
                self.assertNotEqual(process.returncode, 0, line)
                self.assertIn("swa_attention_exec:", process.stderr)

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


SUITES = {
    "parity": (ParityTests, VariantTests),
    "contract": (ContractTests,),
    "harness": (ContractTests, HarnessTests, ControlTests),
    "all": (ParityTests, VariantTests, ContractTests, HarnessTests, ControlTests),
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
        description="P0042 production SWA-attention scalar acceptance")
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
                    self.skipTest("P0042 skip control")
                raise RuntimeError("P0042 error control")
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
