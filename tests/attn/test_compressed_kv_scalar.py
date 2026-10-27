#!/usr/bin/env python3
"""P0050 production compressed-KV scalar parity through a versioned executor.

Numeric truth comes only from the reviewed ``ref/compressed_kv.py``.  The
executor's ordinary, trace, private-shape and natural-failure paths are compared
with the same singly-cached reference result, so three configuration executables
share one evaluation.

Entry points:
    python3 tests/attn/test_compressed_kv_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_compressed_kv_scalar.py --exe <path> --suite contract
    python3 tests/attn/test_compressed_kv_scalar.py --exe <path> --suite harness
    python3 tests/attn/test_compressed_kv_scalar.py --exe <a> --exe <b> --suite all

Reusable directed API for production-mutant runs:
    import test_compressed_kv_scalar as t
    case = t.FIXTURES["base-trace"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)                 # success and numeric equality
    t.numeric_mismatches(case, response)    # [] only when it matches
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

from ref import compressed_kv as impl  # noqa: E402
from compressed_kv_numeric import fixture as numeric_fixture  # noqa: E402

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
VERSION = "compressed-kv-v1"
MARKER = "P0050_COMPRESSED_KV_SCALAR_CASES"
FULL_STEP, FULL_INDEX = 512, 128
PRIVATE_STEP, PRIVATE_INDEX = 96, 64
WIDE_STEP, WIDE_INDEX = 128, 96
CONTEXT = impl._CONTEXT
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) "
    r"workspace=([01]) formal=([01]) trace=([01])$")
OK_RE = re.compile(rf"^{re.escape(VERSION)} ok start=(\d+) slot=(\d+)$")
OUTPUT_FIELDS = ("main_packed", "main_scales", "index_packed", "index_scales")
TRACE_FIELDS = ("index_projected_bf16", "index_normalized_bf16",
                "index_rotated_bf16", "main_rotated_bf16")


@dataclasses.dataclass(frozen=True)
class Material:
    latent: tuple
    wk: tuple
    norm: tuple
    head_dim: int = PRIVATE_STEP
    index_head_dim: int = PRIVATE_INDEX
    position: int = 7
    budget: int = 12288


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = False
    variant: str = "correct"
    external: bool = False

    def line(self):
        m = self.material
        header = (f"{VERSION} op=evaluate shape=l{m.head_dim}i{m.index_head_dim} "
                  f"position={m.position} trace={int(self.trace)} "
                  f"variant={self.variant} budget={m.budget}")
        return (header + " : latent=" + hexline(m.latent, 4)
                + " ; wk=" + hexline(m.wk, 4)
                + " ; norm=" + hexline(m.norm, 4))


def hexline(values, width):
    return "".join(f"{value:0{width}x}" for value in values)


@lru_cache(maxsize=None)
def base_material(head_dim, index_head_dim):
    """Reuse the reviewed numeric fixture at one private shape."""
    latent, params = numeric_fixture(head_dim, index_head_dim)
    return Material(tuple(latent), tuple(params.wk_weight_bf16),
                    tuple(params.k_norm_weight_bf16), head_dim, index_head_dim)


def shaped(head_dim, index_head_dim, **changes):
    return dataclasses.replace(base_material(head_dim, index_head_dim), **changes)


def zero_material(head_dim=PRIVATE_STEP, index_head_dim=PRIVATE_INDEX,
                  position=3, budget=12288):
    return Material(tuple([0] * head_dim),
                    tuple([0] * (head_dim * index_head_dim)),
                    tuple([0x3F80] * index_head_dim), head_dim, index_head_dim,
                    position, budget)


def signed_zero_material():
    material = base_material(PRIVATE_STEP, PRIVATE_INDEX)
    latent = list(material.latent)
    weights = list(material.wk)
    norm = list(material.norm)
    latent[0], latent[1] = 0x8000, 0x0000
    for index in (0, 1, 16, 17):
        weights[index] = 0x8000 if index % 2 else 0x0000
    norm[0], norm[1] = 0x0000, 0x8000
    return Material(tuple(latent), tuple(weights), tuple(norm), PRIVATE_STEP,
                    PRIVATE_INDEX, 3)


def amplitude_material():
    material = base_material(WIDE_STEP, WIDE_INDEX)
    latent = list(material.latent)
    weights = list(material.wk)
    for block in range(0, WIDE_STEP, 16):
        latent[block] = (0x4080, 0x3B00, 0x3F80, 0xC080)[(block // 16) % 4]
        latent[block + 1] = (0xC020, 0x3C40, 0x4000, 0xBB00)[(block // 16) % 4]
    for block in range(0, len(weights), 16):
        weights[block] = (0x4000, 0x3B00, 0xBF00, 0xC000)[(block // 16) % 4]
    return Material(tuple(latent), tuple(weights), tuple(material.norm),
                    WIDE_STEP, WIDE_INDEX, 5)


def pre_rotation_material():
    latent = [0] * PRIVATE_STEP
    latent[PRIVATE_STEP - 64] = 0x4529
    return Material(tuple(latent), tuple([0] * (PRIVATE_STEP * PRIVATE_INDEX)),
                    tuple([0x3F80] * PRIVATE_INDEX), PRIVATE_STEP,
                    PRIVATE_INDEX, 3)


def index_inf_material():
    weights = [0] * (WIDE_INDEX * WIDE_STEP)
    for row in range(WIDE_INDEX):
        weights[row * WIDE_STEP] = 0x3F80
    norm = (0x7F7F,) + (0x3F80,) * (WIDE_INDEX - 1)
    latent = (0x3F80,) + (0,) * (WIDE_STEP - 1)
    return Material(latent, tuple(weights), norm, WIDE_STEP, WIDE_INDEX, 1)


def projected_material(values, norm):
    weights = [0] * (PRIVATE_STEP * PRIVATE_INDEX)
    for index, value in enumerate(values):
        weights[index * PRIVATE_STEP] = value
    latent = (0x3F80,) + (0,) * (PRIVATE_STEP - 1)
    return Material(latent, tuple(weights), tuple(norm), PRIVATE_STEP,
                    PRIVATE_INDEX, 7)


def failure_material(kind):
    if kind == "bad-latent":
        material = base_material(PRIVATE_STEP, PRIVATE_INDEX)
        latent = list(material.latent)
        latent[0] = 0x7F80
        return dataclasses.replace(material, latent=tuple(latent))
    if kind == "bad-wk":
        material = base_material(PRIVATE_STEP, PRIVATE_INDEX)
        weights = list(material.wk)
        weights[0] = 0x7FC1
        return dataclasses.replace(material, wk=tuple(weights))
    if kind == "bad-norm":
        material = base_material(PRIVATE_STEP, PRIVATE_INDEX)
        norm = list(material.norm)
        norm[-1] = 0xFF80
        return dataclasses.replace(material, norm=tuple(norm))
    if kind == "even-position":
        return dataclasses.replace(base_material(PRIVATE_STEP, PRIVATE_INDEX),
                                   position=2)
    if kind == "context-position":
        return dataclasses.replace(base_material(PRIVATE_STEP, PRIVATE_INDEX),
                                   position=CONTEXT)
    if kind == "main-overflow":
        latent = [0] * PRIVATE_STEP
        latent[PRIVATE_STEP - 64:] = [0x7F7F] * 64
        return Material(tuple(latent),
                        tuple([0] * (PRIVATE_STEP * PRIVATE_INDEX)),
                        tuple([0x3F80] * PRIVATE_INDEX), PRIVATE_STEP,
                        PRIVATE_INDEX, 3)
    if kind == "main-scale-domain":
        latent = [0] * PRIVATE_STEP
        latent[0] = 0x4529
        return Material(tuple(latent),
                        tuple([0] * (PRIVATE_STEP * PRIVATE_INDEX)),
                        tuple([0x3F80] * PRIVATE_INDEX), PRIVATE_STEP,
                        PRIVATE_INDEX, 3)
    if kind == "normalized-inf":
        values = (0x3F80,) * 16 + (0x3E00,) + (0,) * (PRIVATE_INDEX - 17)
        norm = (0x7F00,) + (0x3F80,) * (PRIVATE_INDEX - 1)
        return projected_material(values, norm)
    if kind == "cert-exhaust":
        return dataclasses.replace(base_material(PRIVATE_STEP, PRIVATE_INDEX),
                                   budget=1)
    if kind == "bad-budget-zero":
        return dataclasses.replace(base_material(PRIVATE_STEP, PRIVATE_INDEX),
                                   budget=0)
    if kind == "bad-budget-high":
        return dataclasses.replace(base_material(PRIVATE_STEP, PRIVATE_INDEX),
                                   budget=12289)
    raise AssertionError(kind)


def rejection(name, material, variant, trace=True):
    return Case(name, material, trace=trace, variant=variant, external=True)


def build_fixtures():
    fixtures = {}
    for name, material, trace, external in (
            ("base-ordinary", shaped(PRIVATE_STEP, PRIVATE_INDEX), False, False),
            ("base-trace", shaped(PRIVATE_STEP, PRIVATE_INDEX), True, False),
            ("position-one-trace",
             shaped(PRIVATE_STEP, PRIVATE_INDEX, position=1), True, False),
            ("endpoint-trace",
             shaped(PRIVATE_STEP, PRIVATE_INDEX, position=CONTEXT - 1), True,
             False),
            ("wide-ordinary", shaped(WIDE_STEP, WIDE_INDEX), False, False),
            ("wide-trace", shaped(WIDE_STEP, WIDE_INDEX), True, False),
            ("public-ordinary", shaped(FULL_STEP, FULL_INDEX), False, False),
            ("public-trace", shaped(FULL_STEP, FULL_INDEX), True, False),
            ("signed-zero-trace", signed_zero_material(), True, False),
            ("block-amplitude-trace", amplitude_material(), True, False),
            ("pre-rotation-limit-trace", pre_rotation_material(), True, False),
            ("index-dequant-inf-trace", index_inf_material(), True, False)):
        fixtures[name] = Case(name, material, trace=trace, external=external)
    for name, external in (
            ("bad-latent", True), ("bad-wk", True), ("bad-norm", True),
            ("even-position", True), ("context-position", True),
            ("main-overflow", False), ("main-scale-domain", False),
            ("normalized-inf", False), ("cert-exhaust", False),
            ("bad-budget-zero", True), ("bad-budget-high", True)):
        fixtures[name] = Case(name, failure_material(name), trace=True,
                              external=external)
    fixtures["bad-capacity"] = rejection(
        "bad-capacity", shaped(PRIVATE_STEP, PRIVATE_INDEX), "bad-capacity")
    fixtures["bad-alias"] = rejection(
        "bad-alias", shaped(PRIVATE_STEP, PRIVATE_INDEX), "bad-alias")
    return fixtures


FIXTURES = build_fixtures()


def _map_reference_error(case, error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


@lru_cache(maxsize=None)
def expected_case(case):
    """Evaluate the reviewed reference once for one case and cache the result."""
    material = case.material
    if case.variant in ("bad-capacity", "bad-alias"):
        return {"error": "invalid_argument", "external": True}
    params = impl.CompressedKvParams(material.wk, material.norm)
    try:
        if ((material.head_dim, material.index_head_dim) ==
                (FULL_STEP, FULL_INDEX) and material.budget == 12288):
            if case.trace:
                result = impl.trace_compressed_kv(
                    material.latent, material.position, params)
            else:
                result = impl.compressed_kv(
                    material.latent, material.position, params)
        else:
            result = impl._compressed_kv(
                material.latent, material.position, params,
                head_dim=material.head_dim,
                index_head_dim=material.index_head_dim, observe=case.trace,
                max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _map_reference_error(case, error),
                "external": case.external}
    output = result.output if case.trace else result
    wanted = {
        "start": output.location.group_start_position,
        "slot": output.location.cache_slot,
        "main_packed": tuple(output.main_packed),
        "main_scales": tuple(output.main_scales),
        "index_packed": tuple(output.index_packed),
        "index_scales": tuple(output.index_scales),
    }
    if case.trace:
        wanted.update({
            "index_projected_bf16": tuple(result.index_projected_bf16),
            "index_normalized_bf16": tuple(result.index_normalized_bf16),
            "index_rotated_bf16": tuple(result.index_rotated_bf16),
            "main_rotated_bf16": tuple(result.main_rotated_bf16),
        })
    return wanted


def parse(case, line):
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {"error": match.group(1), "workspace": int(match.group(2)),
                "formal": int(match.group(3)), "trace": int(match.group(4))}

    segments = line.split(" ; ")
    header = OK_RE.fullmatch(segments[0] if segments else "")
    if header is None:
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    names = list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    result = {"start": int(header.group(1)), "slot": int(header.group(2))}
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = 4 if name.endswith("_bf16") else 2
        if (not payload or len(payload) % width
                or not re.fullmatch(r"[0-9a-f]+", payload)):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        expected_count = {
            "main_packed": case.material.head_dim // 2,
            "main_scales": case.material.head_dim // 16,
            "index_packed": case.material.index_head_dim // 2,
            "index_scales": case.material.index_head_dim // 32,
            "index_projected_bf16": case.material.index_head_dim,
            "index_normalized_bf16": case.material.index_head_dim,
            "index_rotated_bf16": case.material.index_head_dim,
            "main_rotated_bf16": case.material.head_dim,
        }[name]
        if len(values) != expected_count:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {expected_count}")
        result[name] = values
    return result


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


def execute(exe, cases, preload=None, extra=(), timeout=1800):
    """Run cases through one executor and return parsed responses.

    A single ``Case`` returns one response; a sequence returns a list.  Any
    process, protocol, or field-shape fault raises ``AssertionError``.
    """
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    if not batch:
        return []
    binary = Path(exe)
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(item.line() + "\n" for item in batch),
            text=True, capture_output=True, timeout=timeout,
            env=launch_env(binary, preload),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {binary}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(batch):
        raise AssertionError(
            f"expected {len(batch)} responses, got {len(lines)}")
    responses = [parse(item, line) for item, line in zip(batch, lines)]
    return responses[0] if single else responses


def response_equal(first, second):
    return set(first) == set(second) and all(
        value == second[name] for name, value in first.items())


def execute_all(cases, extra=()):
    if not EXES:
        raise AssertionError("no executor configured")
    runs = [execute(binary, cases, extra=extra) for binary in EXES]
    for index in range(len(cases)):
        for other in runs[1:]:
            if not response_equal(runs[0][index], other[index]):
                raise AssertionError(f"{cases[index].name}: executables disagree")
    return runs[0]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response):
    """Assert either the contracted rejection or full numeric equality."""
    wanted = expected_case(case)
    if "error" in wanted:
        test.assertIn("error", response, response)
        test.assertEqual(response["error"], wanted["error"], response)
        test.assertEqual(response["formal"], 0, response)
        test.assertEqual(response["trace"], 0, response)
        if wanted["external"]:
            test.assertEqual(response["workspace"], 0, response)
        return
    test.assertNotIn("error", response, response)
    test.assertEqual(response["start"], wanted["start"], case.name)
    test.assertEqual(response["slot"], wanted["slot"], case.name)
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
    if case.variant != "correct":
        raise AssertionError("case expects a rejection")
    wanted = expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    names = list(OUTPUT_FIELDS) + (list(TRACE_FIELDS) if case.trace else [])
    return [name for name in names if response.get(name) != wanted[name]]


class ParityTests(unittest.TestCase):
    def test_base_ordinary_and_trace_match_reference(self):
        for name in ("base-ordinary", "base-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                check_case(self, case, execute_all([case])[0])

    def test_trace_reuses_the_ordinary_rows(self):
        ordinary = FIXTURES["base-ordinary"]
        traced = FIXTURES["base-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in OUTPUT_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual((responses[0]["start"], responses[0]["slot"]),
                         (responses[1]["start"], responses[1]["slot"]))

    def test_private_shapes_and_position_anchors(self):
        names = ("position-one-trace", "endpoint-trace", "wide-ordinary",
                 "wide-trace")
        for case, response in zip(
                (FIXTURES[name] for name in names), execute_all(
                    [FIXTURES[name] for name in names])):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["start"],
                                 case.material.position - 1)
                self.assertEqual(response["slot"],
                                 case.material.position // 2)

    def test_public_model_shape_ordinary_and_trace(self):
        ordinary = FIXTURES["public-ordinary"]
        traced = FIXTURES["public-trace"]
        responses = execute_all([ordinary, traced])
        for case, response in zip((ordinary, traced), responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(len(response["main_packed"]),
                                 FULL_STEP // 2)
                self.assertEqual(len(response["main_scales"]),
                                 FULL_STEP // 16)
                self.assertEqual(len(response["index_packed"]),
                                 FULL_INDEX // 2)
                self.assertEqual(len(response["index_scales"]),
                                 FULL_INDEX // 32)
        for name in OUTPUT_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)

    def test_signed_zero_and_block_amplitudes(self):
        names = ("signed-zero-trace", "block-amplitude-trace")
        for case, response in zip(
                (FIXTURES[name] for name in names), execute_all(
                    [FIXTURES[name] for name in names])):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_pre_rotation_limit_is_deferred_to_the_rotated_row(self):
        case = FIXTURES["pre-rotation-limit-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["main_rotated_bf16"][:PRIVATE_STEP - 64],
                         case.material.latent[:PRIVATE_STEP - 64])

    def test_index_legal_reconstruction_can_be_inf(self):
        from ref.dequant import Tensor, dequantize_index_k

        case = FIXTURES["index-dequant-inf-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        packed = response["index_packed"]
        scales = response["index_scales"]
        decoded = dequantize_index_k(
            Tensor(packed, (1, len(packed))), Tensor(scales, (1, len(scales))),
            output="bf16").data
        self.assertIn(0x7F80, decoded)


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        names = ("bad-latent", "bad-wk", "bad-norm", "even-position",
                 "context-position", "bad-budget-zero", "bad-budget-high",
                 "bad-capacity", "bad-alias")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace"], 0)
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)

    def test_runtime_failures_keep_formal_and_trace(self):
        names = ("main-overflow", "main-scale-domain", "normalized-inf")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["formal"], 0)
                self.assertEqual(response["trace"], 0)

    def test_certification_exhaustion_is_runtime(self):
        case = FIXTURES["cert-exhaust"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["error"], "runtime_error")
        self.assertEqual(response["formal"], 0)
        self.assertEqual(response["trace"], 0)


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
            raise RuntimeError("P0050 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0050 skip control")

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
                         "--case", "base-trace"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe", str(EXES[0]),
                         "--suite", "harness", "--case", "base-trace"])
        with self.assertRaises(SystemExit):
            self.invoke(["--exe", str(EXES[0]), "--asan-exe",
                         "/nonexistent/other", "--asan-preload",
                         "/tmp/libasan.so", "--suite", "harness",
                         "--case", "base-trace"])

    def test_fake_executables_are_detected(self):
        sample = FIXTURES["base-trace"]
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
                        with self.assertRaises(AssertionError):
                            execute(path, sample)
                    self.assertIsNone(launch_env(path))
        check(sample, execute(EXES[0], sample))

    def test_malformed_requests_exit_nonzero(self):
        sample = FIXTURES["base-trace"]
        line = sample.line()
        header, _, payload = line.partition(" : ")
        fields = payload.split(" ; ")
        shape = f"l{sample.material.head_dim}i{sample.material.index_head_dim}"

        def joined(parts):
            return header + " : " + " ; ".join(parts)

        tokens = header.split(" ")
        malformed = (
            line.replace(VERSION, "compressed-kv-v0", 1),
            line.replace("op=evaluate", "op=other", 1),
            line.replace(f"shape={shape}", "shape=l64i64", 1),
            line.replace(f"shape={shape}", "shape=l96i65", 1),
            line.replace(f"shape={shape}", "shape=l128i128", 1),
            line.replace(f"shape={shape}", "shape=l96", 1),
            line.replace(f"shape={shape}", "shape=96i64", 1),
            line.replace("trace=1", "trace=2", 1),
            line.replace("variant=correct", "variant=bogus", 1),
            line.replace("budget=12288", "budget=abc", 1),
            line.replace("budget=12288", "budget=4294967296", 1),
            line.replace("position=7", "position=-1", 1),
            line.replace("position=7", "position=4294967296", 1),
            " ".join(tokens + ["extra=1"]) + " : " + payload,
            " ".join(tokens + ["op=evaluate"]) + " : " + payload,
            " ".join(tokens[:-1]) + " : " + payload,
            line.replace(" : ", " ", 1),
            joined(fields[:-1]),
            joined(fields + [fields[-1]]),
            joined([fields[0], fields[2], fields[1]]),
            joined(["latent=z" + fields[0].split("=", 1)[1][1:]] + fields[1:]),
            joined([fields[0][:-4]] + fields[1:]),
            joined([fields[0] + "0000"] + fields[1:]),
            joined(["latent=" + fields[0].split("=", 1)[1].upper()]
                   + fields[1:]),
            payload,
        )
        for request in malformed:
            with self.subTest(line=request[:60]):
                process = subprocess.run(
                    [str(EXES[0])], input=request + "\n", text=True,
                    capture_output=True, timeout=60, env=launch_env(EXES[0]))
                self.assertNotEqual(process.returncode, 0, request[:200])
                self.assertIn("compressed_kv_exec:", process.stderr)

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    self.assertEqual(run_suite(unittest.TestSuite([case])), 1)

    def test_no_match_repeated_filters_and_arbitrary_cwd(self):
        def preload_options(executables):
            marked = [exe for exe in dict.fromkeys(executables)
                      if exe.resolve() in ASAN_EXES]
            if ASAN_PRELOAD is None or not marked:
                return []
            options = ["--asan-preload", str(ASAN_PRELOAD)]
            for executable in marked:
                options += ["--asan-exe", str(executable)]
            return options
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "base_ordinary_and_trace", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--exe", str(EXES[-1]), "--suite",
            "parity", "--case", "base-trace",
            *preload_options([EXES[0], EXES[-1]])])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "all", "--case",
            "base_ordinary_and_trace", *preload_options([EXES[0]])])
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
                check_case(unittest.TestCase(),
                           case, execute_all([case])[0])

            selected.addTest(unittest.FunctionTestCase(
                run, description=f"directed:{name}"))
    return selected


def run_suite(suite):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD
    parser = argparse.ArgumentParser(
        description="P0050 production compressed-KV scalar acceptance")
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
