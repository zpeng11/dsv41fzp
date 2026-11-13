#!/usr/bin/env python3
"""P0049 production Compressor scalar parity through a versioned executor.

Correct expectations come only from the reviewed ``ref/compressor.py`` private
same-core entry at bounded test shapes (D, L each 1..8).  State is explicit in
both directions: the next request carries the actual returned pending rows and
position, while the expected chain advances on the reference's own state so a
divergence cannot hide behind the executor's output.

Entry points:
    python3 tests/attn/test_compressor_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_compressor_scalar.py --exe <path> --suite environment

Reusable directed API for production-mutant runs:
    import test_compressor_scalar as t
    case = t.FIXTURES["mixed-group"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)                 # success and numeric equality
    t.numeric_mismatches(case, response)    # [] only when it matches
"""

import argparse
import dataclasses
import re
import struct
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from ref import compressor as impl  # noqa: E402

EXE = None
VERSION = "compressor-v1"
MARKER = "P0049_COMPRESSOR_SCALAR_CASES"
DIM = 4
HEAD_DIM = 3
CONTEXT = impl._CONTEXT
INF16 = 0x7F80
NAN16 = 0x7FC1
INF32 = 0x7F800000
NAN32 = 0x7FC00001
ZERO = 0
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
NUMERIC_FIELDS = ("pending_kv", "pending_score", "latent", "kv", "score",
                  "pooled", "norminput")
BF16_FIELDS = ("latent", "norminput")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error)$")


def f32(value):
    """Return the binary32 bits of an exactly represented fixture value."""
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


INPUT0 = (0x3F80, 0xBE99, 0x3F33, 0x0000)
INPUT1 = (0xBFC0, 0x3E99, 0xBF80, 0x4000)
ANCHORS = (0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
           0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0)


def sequence(length, offset=0):
    return tuple(ANCHORS[(index + offset) % len(ANCHORS)]
                 for index in range(length))


STD_WKV = sequence(HEAD_DIM * DIM, 1)
STD_WGATE = sequence(HEAD_DIM * DIM, 5)
STD_NORM = sequence(HEAD_DIM, 7)


def zeros(length):
    return (ZERO,) * length


@dataclasses.dataclass(frozen=True)
class Material:
    input: tuple
    wkv: tuple
    wgate: tuple
    norm: tuple
    pending_kv: tuple = ()
    pending_score: tuple = ()
    position: int = 0
    next_position: int = 0
    dim: int = DIM
    head_dim: int = HEAD_DIM


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = False
    variant: str = "correct"
    budget: int = 12288
    error: str | None = None

    def line(self):
        m = self.material
        head = (f"{VERSION} op=evaluate shape=d{m.dim}h{m.head_dim} "
                f"position={m.position} next={m.next_position} "
                f"trace={int(self.trace)} variant={self.variant} "
                f"budget={self.budget}")
        sections = (
            ("input", m.input, 4),
            ("wkv", m.wkv, 4),
            ("wgate", m.wgate, 4),
            ("norm", m.norm, 4),
            ("pending_kv", m.pending_kv, 8),
            ("pending_score", m.pending_score, 8),
        )
        return head + " : " + " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in sections)


def hexline(values, width):
    return "".join(f"{value:0{width}x}" for value in values)


def rotate_rows(weight, dim, head_dim):
    return tuple(weight[((row + 1) % head_dim) * dim + index]
                 for row in range(head_dim) for index in range(dim))


def rewire(material, variant):
    """Apply the same material miswiring as the executor's wrong variants."""
    if variant == "wrong-kv-weight":
        return dataclasses.replace(material, wkv=material.wgate,
                                   wgate=material.wkv)
    if variant == "wrong-input-rotate":
        return dataclasses.replace(material,
                                   input=material.input[1:] + material.input[:1])
    if variant == "wrong-norm-reverse":
        return dataclasses.replace(material, norm=material.norm[::-1])
    if variant == "wrong-pending-swap":
        return dataclasses.replace(material,
                                   pending_kv=material.pending_score,
                                   pending_score=material.pending_kv)
    if variant == "wrong-channel-rotate":
        return dataclasses.replace(
            material,
            wkv=rotate_rows(material.wkv, material.dim, material.head_dim),
            wgate=rotate_rows(material.wgate, material.dim, material.head_dim))
    return material


@lru_cache(maxsize=None)
def expected_case(case):
    """Evaluate the reviewed reference for one case, including wrong wiring."""
    if case.error is not None:
        raise ValueError("rejection cases have no numeric expectation")
    material = rewire(case.material, case.variant)
    state = impl.CompressorState(material.next_position, material.pending_kv,
                                 material.pending_score)
    params = impl.CompressorParams(material.wkv, material.wgate, material.norm)
    result = impl._compressor_step(
        material.input, material.position, state, params,
        dim=material.dim, head_dim=material.head_dim,
        observe=case.trace, max_precision=case.budget,
    )
    output = result.output if case.trace else result
    wanted = {
        "next": output.state.next_position,
        "completed": int(output.latent_bf16 is not None),
        "pending_kv": tuple(output.state.pending_kv_bits),
        "pending_score": tuple(output.state.pending_score_bits),
    }
    if output.latent_bf16 is not None:
        wanted["latent"] = tuple(output.latent_bf16)
    if case.trace:
        wanted["kv"] = tuple(result.kv_projected_bits)
        wanted["score"] = tuple(result.score_projected_bits)
        if result.pooled_bits is not None:
            wanted["pooled"] = tuple(result.pooled_bits)
            wanted["norminput"] = tuple(result.norm_input_bf16)
    return wanted


def parse(case, line):
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {"error": match.group(1)}

    segments = line.split(" ; ")
    header = re.fullmatch(rf"{re.escape(VERSION)} ok next=(\d+) completed=([01])",
                          segments[0] if segments else "")
    if header is None:
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    completed = int(header.group(2))
    names = ["pending_kv", "pending_score"]
    if completed:
        names.append("latent")
    if case.trace:
        names += ["kv", "score"]
        if completed:
            names += ["pooled", "norminput"]
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    result = {"next": int(header.group(1)), "completed": completed}
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = 4 if name in BF16_FIELDS else 8
        if (not payload or len(payload) % width
                or not re.fullmatch(r"[0-9a-f]+", payload)):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if len(values) != case.material.head_dim:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != "
                f"{case.material.head_dim}")
        result[name] = values
    return result


def execute(exe, cases, extra=(), timeout=1800):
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


def execute_all(cases, extra=()):
    return execute(EXE, cases, extra=extra)


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response):
    """Assert either the contracted rejection or full numeric equality."""
    if case.error is not None:
        test.assertEqual(response.get("error"), case.error, response)
        return
    test.assertNotIn("error", response, response)
    wanted = expected_case(case)
    test.assertEqual(response["next"], wanted["next"], case.name)
    test.assertEqual(response["completed"], wanted["completed"], case.name)
    for name in NUMERIC_FIELDS:
        if name in wanted:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
        else:
            test.assertNotIn(name, response, case.name)


def check(case, response):
    """Standalone numeric check for directed mutant runs."""
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    """Return differing numeric fields; raise if the case did not succeed."""
    if case.error is not None:
        raise AssertionError("case expects a rejection")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    wanted = expected_case(case)
    return [name for name in wanted if response.get(name) != wanted[name]]


def _standard_material():
    return Material(input=INPUT0, wkv=STD_WKV, wgate=STD_WGATE, norm=STD_NORM,
                    pending_kv=zeros(HEAD_DIM), pending_score=zeros(HEAD_DIM),
                    position=0, next_position=0)


STD0 = _standard_material()
STD0_CASE = Case("standard-even-trace", STD0, trace=True)
_STD0_REF = expected_case(STD0_CASE)
STD1 = dataclasses.replace(
    STD0, input=INPUT1, position=1, next_position=1,
    pending_kv=_STD0_REF["pending_kv"],
    pending_score=_STD0_REF["pending_score"])


def followed(material, input_bits=None):
    """Build the completed step after an even step at ``material.position``."""
    first = dataclasses.replace(material, position=material.position,
                                next_position=material.position)
    pending = expected_case(Case("_followed", first, trace=True))
    return dataclasses.replace(
        material,
        input=material.input if input_bits is None else input_bits,
        position=material.position + 1,
        next_position=material.position + 1,
        pending_kv=pending["pending_kv"],
        pending_score=pending["pending_score"])


ENDPOINT0 = Material(
    input=(0x3F80,), wkv=(0x3F80,), wgate=(ZERO,), norm=(0x3F80,),
    pending_kv=(ZERO,), pending_score=(ZERO,),
    position=CONTEXT - 2, next_position=CONTEXT - 2, dim=1, head_dim=1)
ENDPOINT1 = followed(ENDPOINT0)

INF0 = Material(
    input=(0x3F80, ZERO, ZERO, ZERO),
    wkv=(0x3F80, ZERO, ZERO, ZERO,
         0x3D00, ZERO, ZERO, ZERO,
         0x3D00, ZERO, ZERO, ZERO,
         0x3D00, ZERO, ZERO, ZERO),
    wgate=zeros(16), norm=(0x7F00,) * 4,
    pending_kv=zeros(4), pending_score=zeros(4),
    position=0, next_position=0, dim=4, head_dim=4)
INF1 = followed(INF0)

TIE = Material(
    input=(0x3F80,), wkv=(0x3F80,), wgate=(ZERO,), norm=(0x3F80,),
    pending_kv=(0x3F800000,), pending_score=(0x80000000,),
    position=1, next_position=1, dim=1, head_dim=1)
SUBNORMAL = Material(
    input=(0x3F80,), wkv=(0x7F00,), wgate=(0xC2CE,), norm=(0x3F80,),
    pending_kv=(ZERO,), pending_score=(ZERO,),
    position=1, next_position=1, dim=1, head_dim=1)
UNDERFLOW = Material(
    input=(0x3F80,), wkv=(0x3F80,), wgate=(ZERO,), norm=(0x3F80,),
    pending_kv=(0x3F800000,), pending_score=(f32(-110),),
    position=1, next_position=1, dim=1, head_dim=1)
ZERO_BUDGET = Material(
    input=(0x3F80,), wkv=(0x3F80,), wgate=(ZERO,), norm=(0x3F80,),
    pending_kv=(ZERO,), pending_score=(ZERO,),
    position=1, next_position=1, dim=1, head_dim=1)

PRODUCT_OVERFLOW = Material(
    input=(0x7F7F,), wkv=(0x7F7F,), wgate=(ZERO,), norm=(0x3F80,),
    pending_kv=(ZERO,), pending_score=(ZERO,),
    position=0, next_position=0, dim=1, head_dim=1)
PREFIX_OVERFLOW = Material(
    input=(0x3F80, 0x3F80), wkv=(0x7F7F, 0x7F7F), wgate=(ZERO, ZERO),
    norm=(0x3F80,), pending_kv=(ZERO,), pending_score=(ZERO,),
    position=0, next_position=0, dim=2, head_dim=1)
SCORE0 = Material(
    input=(0x3F80,), wkv=(0x3F80,), wgate=(0x7F7F,), norm=(0x3F80,),
    pending_kv=(ZERO,), pending_score=(ZERO,),
    position=0, next_position=0, dim=1, head_dim=1)
SCORE1 = followed(SCORE0, input_bits=(0xBF80,))
POOL0 = Material(
    input=(0x3F81,), wkv=(0x7F7E,), wgate=(ZERO,), norm=(0x3F80,),
    pending_kv=(ZERO,), pending_score=(ZERO,),
    position=0, next_position=0, dim=1, head_dim=1)
POOL1 = followed(POOL0)
CERT_EXHAUST = Material(
    input=(0x3F80,), wkv=(0x3F80,), wgate=(0xBF80,), norm=(0x3F80,),
    pending_kv=(0x3F800000,), pending_score=(ZERO,),
    position=1, next_position=1, dim=1, head_dim=1)


def rejected_material(name):
    if name == "bad-input":
        return dataclasses.replace(STD0, input=(INF16,) + STD0.input[1:])
    if name == "bad-wkv":
        return dataclasses.replace(STD0, wkv=(NAN16,) + STD0.wkv[1:])
    if name == "bad-norm":
        return dataclasses.replace(STD0, norm=(INF16,) + STD0.norm[1:])
    if name == "bad-pending":
        return dataclasses.replace(
            STD1, pending_kv=(INF32,) + STD1.pending_kv[1:])
    if name == "even-nonzero":
        return dataclasses.replace(STD0, pending_kv=(1,) + zeros(HEAD_DIM - 1))
    if name == "even-negative-zero":
        return dataclasses.replace(
            STD0, pending_kv=(0x80000000,) + zeros(HEAD_DIM - 1))
    raise AssertionError(name)


def rejection(name, material, **options):
    return Case(name, material, error="invalid_argument", **options)


FIXTURES = {
    "standard-even": Case("standard-even", STD0, trace=False),
    "standard-even-trace": Case("standard-even-trace", STD0, trace=True),
    "mixed-group": Case("mixed-group", STD1, trace=True),
    "mixed-group-ordinary": Case("mixed-group-ordinary", STD1, trace=False),
    "tie-signed-zero": Case("tie-signed-zero", TIE, trace=True),
    "subnormal": Case("subnormal", SUBNORMAL, trace=True),
    "underflow": Case("underflow", UNDERFLOW, trace=True),
    "zero-budget": Case("zero-budget", ZERO_BUDGET, trace=True, budget=0),
    "inf-p0": Case("inf-p0", INF0, trace=True),
    "inf-p1": Case("inf-p1", INF1, trace=True),
    "endpoint-p0": Case("endpoint-p0", ENDPOINT0, trace=True),
    "endpoint-p1": Case("endpoint-p1", ENDPOINT1, trace=True),
    "product-overflow": Case("product-overflow", PRODUCT_OVERFLOW, trace=True,
                             error="invalid_argument"),
    "prefix-overflow": Case("prefix-overflow", PREFIX_OVERFLOW, trace=True,
                            error="invalid_argument"),
    "score-overflow": Case("score-overflow", SCORE1, trace=True,
                           error="invalid_argument"),
    "pooled-inf": Case("pooled-inf", POOL1, trace=True,
                       error="invalid_argument"),
    "cert-exhaust": Case("cert-exhaust", CERT_EXHAUST, trace=True, budget=0,
                         error="runtime_error"),
}
REJECTIONS = ("bad-input", "bad-wkv", "bad-norm", "bad-pending",
              "even-nonzero", "even-negative-zero")
for _name in REJECTIONS:
    FIXTURES[_name] = rejection(_name, rejected_material(_name), trace=True)
NUMERIC_FAILURES = ("product-overflow", "prefix-overflow", "score-overflow",
                    "pooled-inf", "cert-exhaust")


def differs(first, second):
    keys = set(first) | set(second)
    return any(first.get(name) != second.get(name) for name in keys)


class ParityTests(unittest.TestCase):
    def test_standard_even_and_odd_match_reference(self):
        for name in ("standard-even", "mixed-group-ordinary"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                check_case(self, case, execute_all([case])[0])

    def test_trace_seams_and_shared_core(self):
        ordinary = FIXTURES["mixed-group-ordinary"]
        traced = FIXTURES["mixed-group"]
        responses = execute_all([ordinary, traced,
                                 FIXTURES["standard-even-trace"]])
        for case, response in zip(
                (ordinary, traced, FIXTURES["standard-even-trace"]), responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertEqual(responses[0]["pending_kv"], responses[1]["pending_kv"])
        self.assertEqual(responses[0]["pending_score"],
                         responses[1]["pending_score"])
        self.assertEqual(responses[0]["latent"], responses[1]["latent"])
        self.assertNotIn("pooled", responses[2])
        self.assertNotIn("norminput", responses[2])

    def test_even_to_odd_uses_the_returned_state(self):
        even = FIXTURES["standard-even"]
        first = execute_all([even])[0]
        check_case(self, even, first)
        carried = dataclasses.replace(
            STD1, pending_kv=tuple(first["pending_kv"]),
            pending_score=tuple(first["pending_score"]))
        odd = Case("carry-odd", carried, trace=True)
        second = execute_all([odd])[0]
        check_case(self, odd, second)
        self.assertEqual(second["completed"], 1)
        self.assertEqual(second["pending_kv"], zeros(HEAD_DIM))
        self.assertEqual(second["pending_score"], zeros(HEAD_DIM))

    def test_continuous_groups_and_unfinished_tail(self):
        inputs = (INPUT0, INPUT1, INPUT1, INPUT0, INPUT0, INPUT1, INPUT0)
        wire = (zeros(HEAD_DIM), zeros(HEAD_DIM))
        reference = (zeros(HEAD_DIM), zeros(HEAD_DIM))
        for position, input_bits in enumerate(inputs):
            material = Material(
                input=input_bits, wkv=STD_WKV, wgate=STD_WGATE, norm=STD_NORM,
                pending_kv=wire[0], pending_score=wire[1],
                position=position, next_position=position)
            case = Case(f"tail-{position}", material, trace=position % 2 == 1)
            response = execute_all([case])[0]
            reference_material = dataclasses.replace(
                material, pending_kv=reference[0], pending_score=reference[1])
            reference_case = Case(f"tail-ref-{position}", reference_material,
                                  trace=position % 2 == 1)
            with self.subTest(position=position):
                check_case(self, reference_case, response)
                self.assertEqual(response["completed"], position % 2)
            wire = (tuple(response["pending_kv"]),
                    tuple(response["pending_score"]))
            wanted = expected_case(reference_case)
            reference = (wanted["pending_kv"], wanted["pending_score"])
        self.assertEqual(reference_case.material.position, 6)
        self.assertEqual(response["completed"], 0)
        self.assertEqual(wire[0], reference[0])
        self.assertEqual(wire[1], reference[1])

    def test_context_endpoint_returns_terminal_state(self):
        for name, next_position, completed in (
                ("endpoint-p0", CONTEXT - 1, 0),
                ("endpoint-p1", CONTEXT, 1)):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertEqual(response["next"], next_position)
                self.assertEqual(response["completed"], completed)

    def test_signed_zero_tie_subnormal_and_exp_underflow(self):
        responses = execute_all([FIXTURES[name] for name in
                                 ("tie-signed-zero", "subnormal", "underflow")])
        for name, response in zip(("tie-signed-zero", "subnormal", "underflow"),
                                  responses):
            with self.subTest(case=name):
                check_case(self, FIXTURES[name], response)
        self.assertEqual(expected_case(FIXTURES["tie-signed-zero"])["pooled"],
                         (0x3F800000,))
        self.assertEqual(expected_case(FIXTURES["underflow"])["pooled"],
                         (0x3F800000,))
        self.assertNotEqual(expected_case(FIXTURES["subnormal"])["pooled"][0],
                            ZERO)
        self.assertTrue(0 < impl.exp_bits(f32(-103)) < 0x00800000)
        self.assertEqual(impl.exp_bits(f32(-110)), ZERO)

    def test_legal_bf16_inf_latent_is_preserved(self):
        responses = execute_all(
            [FIXTURES["inf-p0"], FIXTURES["inf-p1"]])
        for name, response in zip(("inf-p0", "inf-p1"), responses):
            with self.subTest(case=name):
                check_case(self, FIXTURES[name], response)
        latent = responses[1]["latent"]
        self.assertEqual(latent[0], INF16)
        self.assertFalse(any((bits & 0x7F80) == 0x7F80 and (bits & 0x7F)
                             for bits in latent))

    def test_wrong_wiring_matches_erroneous_reference(self):
        correct = expected_case(FIXTURES["mixed-group"])
        for variant in ("wrong-kv-weight", "wrong-input-rotate",
                        "wrong-norm-reverse", "wrong-pending-swap",
                        "wrong-channel-rotate"):
            case = dataclasses.replace(FIXTURES["mixed-group"],
                                       name=f"mixed-{variant}", variant=variant)
            response = execute_all([case])[0]
            with self.subTest(variant=variant):
                check_case(self, case, response)
                self.assertTrue(differs(expected_case(case), correct),
                                f"{variant} does not change the baseline")


class RejectionTests(unittest.TestCase):
    def test_nonfinite_and_nonzero_pending_inputs_are_rejected(self):
        cases = [FIXTURES[name] for name in REJECTIONS]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_numeric_domain_and_certification_failures(self):
        cases = [FIXTURES[name] for name in NUMERIC_FAILURES]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_zero_budget_exact_arguments_still_succeed(self):
        case = FIXTURES["zero-budget"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["pooled"], (0x3F000000,))


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = ("standard-even-trace", "mixed-group", "tie-signed-zero",
                     "subnormal", "underflow", "zero-budget", "inf-p1",
                     "endpoint-p1", "bad-input", "even-nonzero",
                     "product-overflow", "pooled-inf", "cert-exhaust")


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        cases = [FIXTURES[name] for name in ENVIRONMENT_CASES]
        baseline = execute_all(cases)
        for case, response in zip(cases, baseline):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertTrue(0 < impl.exp_bits(f32(-103)) < 0x00800000)
        self.assertEqual(impl.exp_bits(f32(-110)), ZERO)
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(
                        execute_all(cases, (f"--mxcsr={mode}",
                                            f"--status={status}")),
                        baseline)


SUITES = {
    "parity": (ParityTests, RejectionTests),
    "environment": (EnvironmentTests,),
    "all": (ParityTests, RejectionTests, EnvironmentTests),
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
    return unittest.TestSuite(
        test for test in iter_tests(suite)
        if any(text in test.id().replace("-", "_") for text in wanted))


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0049 production Compressor scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
