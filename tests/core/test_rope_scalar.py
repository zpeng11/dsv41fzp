#!/usr/bin/env python3
"""P0040 production RoPE scalar acceptance through the rope-v1 executor."""

import argparse
import dataclasses
import re
import subprocess
from functools import lru_cache
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "core")]

import rope_expected as independent  # noqa: E402
from ref import _rope_math as oracle_math  # noqa: E402
from ref import rope as oracle  # noqa: E402

EXE = None
MARKER = "P0040_ROPE_SCALAR_CASES"
VERSION = "rope-v1"
HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
Q_COUNT, KV_COUNT = HEADS * HEAD_DIM, HEAD_DIM
PAIR_COUNT = ROPE_DIM // 2
CONTEXT = 1_048_576
TRAINING = 65_536
POSITIONS = (0, 12_345, TRAINING - 1, TRAINING, CONTEXT - 1)
ANCHORS = (
    0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81, 0x8000, 0x0001,
    0x8001, 0x4123, 0xC0A0, 0x3F00, 0xBF80, 0x0080, 0x8080, 0x7E80,
)


def sequence(length, offset):
    return tuple(ANCHORS[(index * 5 + index // 17 + offset) % len(ANCHORS)]
                 for index in range(length))


def inputs(pattern, variant="correct", operation="qkv"):
    if variant == "inf-landing":
        q = [0] * Q_COUNT
        q[Q_COUNT - ROPE_DIM] = 0x7F7F
        q[Q_COUNT - ROPE_DIM + 1] = 0xFE99 if operation == "inverse" else 0xFF0C
        return tuple(q), (0,) * KV_COUNT
    return sequence(Q_COUNT, pattern), sequence(KV_COUNT, pattern + 7)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    operation: str
    profile: str = "base"
    position: int = 0
    trace: bool = False
    pattern: int = 0
    variant: str = "correct"
    phase: int = 0
    precision: int = 0
    max_precision: int = 12288

    def line(self):
        fields = [VERSION, f"op={self.operation}"]
        if self.operation in ("qkv", "inverse"):
            fields += [f"profile={self.profile}", f"position={self.position}",
                       f"trace={int(self.trace)}", f"pattern={self.pattern}",
                       f"variant={self.variant}"]
            if self.max_precision != 12288:
                fields.append(f"max_precision={self.max_precision}")
        elif self.operation == "frequencies":
            fields.append(f"profile={self.profile}")
        elif self.operation == "sincos":
            fields += [f"phase={self.phase:08x}",
                       f"max_precision={self.max_precision}"]
        elif self.operation == "bounds":
            fields += [f"phase={self.phase:08x}", f"precision={self.precision}"]
        else:
            raise AssertionError(f"unknown operation {self.operation}")
        return " ".join(fields)


def expected_lengths(case):
    if case.operation == "qkv":
        result = {"q": Q_COUNT, "kv": KV_COUNT}
        rotated = (HEADS + 1) * ROPE_DIM
    elif case.operation == "inverse":
        result = {"out": Q_COUNT}
        rotated = HEADS * ROPE_DIM
    elif case.operation == "frequencies":
        return {"frequency": PAIR_COUNT}
    elif case.operation == "sincos":
        return {"cos": 1, "sin": 1}
    elif case.operation == "bounds":
        return {"reduced": 1, "cos_lower": 1, "cos_upper": 1,
                "sin_lower": 1, "sin_upper": 1}
    else:
        raise AssertionError(case.operation)
    if case.trace:
        result.update(frequency=PAIR_COUNT, phase=PAIR_COUNT, cos=PAIR_COUNT,
                      sin=PAIR_COUNT, rotated=rotated)
    return result


def parse(case, line):
    if line.startswith(f"{VERSION} err "):
        parts = line.split()
        if (len(parts) != 5 or parts[:2] != [VERSION, "err"]
                or parts[2] not in ("invalid_argument", "runtime_error", "overflow_error")
                or not re.fullmatch(r"changed=[01]", parts[3])
                or not re.fullmatch(r"formal=[01]", parts[4])):
            raise AssertionError(f"{case.name}: malformed error {line!r}")
        return {"error": parts[2], "changed": int(parts[3][-1]),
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
        if name == "reduced":
            if payload not in ("0", "1"):
                raise AssertionError(f"{case.name}: malformed reduced flag")
            values = (int(payload),)
        else:
            width = 4 if name in ("q", "kv", "out") else 8
            tokens = payload.split()
            if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token)
                   for token in tokens):
                raise AssertionError(f"{case.name}: malformed {name} encoding")
            values = tuple(int(token, 16) for token in tokens)
        if len(values) != lengths[name]:
            raise AssertionError(
                f"{case.name}: {name} length {len(values)} != {lengths[name]}")
        result[name] = values[0] if lengths[name] == 1 else values
    if set(result) != set(lengths):
        raise AssertionError(f"{case.name}: fields differ {set(result) ^ set(lengths)}")
    return result


def execute(cases, extra=(), exe=None, timeout=900):
    binary = Path(exe) if exe is not None else EXE
    try:
        process = subprocess.run([str(binary), *extra],
                                 input="".join(case.line() + "\n" for case in cases),
                                 text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


@lru_cache(maxsize=None)
def oracle_trace(operation, profile, position, pattern, variant="correct"):
    q, kv = inputs(pattern, variant, operation)
    if operation == "qkv":
        return oracle.trace_rope_qkv(position, profile, q, kv)
    if operation == "inverse":
        return oracle.trace_rope_attention_inverse(position, profile, q)
    raise AssertionError(operation)


@lru_cache(maxsize=None)
def oracle_expected(case):
    result = oracle_trace(case.operation, case.profile, case.position, case.pattern,
                          case.variant)
    if case.operation == "qkv":
        values = {"q": tuple(result.output[0]), "kv": tuple(result.output[1])}
    elif case.operation == "inverse":
        values = {"out": tuple(result.output)}
    else:
        raise AssertionError(case.operation)
    if case.trace:
        values.update(frequency=tuple(result.frequency_bits),
                      phase=tuple(result.phase_bits), cos=tuple(result.cos_bits),
                      sin=tuple(result.sin_bits), rotated=tuple(result.rotated_bits))
    return values


def check_parity(case, response):
    if "error" in response:
        raise AssertionError(f"{case.name}: unexpected rejection {response}")
    wanted = oracle_expected(case)
    for field, values in wanted.items():
        if response[field] != values:
            for index, (actual, expected) in enumerate(zip(response[field], values)):
                if actual != expected:
                    raise AssertionError(
                        f"{case.name}.{field}[{index}]: {actual:#x} != {expected:#x}")
            raise AssertionError(f"{case.name}.{field}: length mismatch")


class ParityTests(unittest.TestCase):
    def test_full_model_qkv_and_inverse_ordinary_and_trace_match_ref_rope(self):
        cases = []
        for profile_index, profile in enumerate(("base", "yarn")):
            for position in POSITIONS:
                pattern = 3 + profile_index * 5 + position % 7
                for operation in ("qkv", "inverse"):
                    for trace in (False, True):
                        cases.append(Case(
                            f"{profile}.{position}.{operation}.{int(trace)}", operation,
                            profile=profile, position=position, trace=trace,
                            pattern=pattern))
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_parity(case, response)

        indexed = {(case.profile, case.position, case.operation, case.trace): response
                   for case, response in zip(cases, responses)}
        for profile in ("base", "yarn"):
            for position in POSITIONS:
                for operation, output in (("qkv", ("q", "kv")),
                                          ("inverse", ("out",))):
                    ordinary = indexed[(profile, position, operation, False)]
                    traced = indexed[(profile, position, operation, True)]
                    for field in output:
                        self.assertEqual(ordinary[field], traced[field])

    def test_finite_rotation_landing_on_bf16_inf_matches_ref_rope(self):
        cases = [Case(f"inf-landing.{operation}.{int(trace)}", operation, profile="base",
                      position=1, trace=trace, variant="inf-landing")
                 for operation in ("qkv", "inverse") for trace in (False, True)]
        tail = Q_COUNT - ROPE_DIM
        rotated = (HEADS - 1) * ROPE_DIM
        for case, response in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                check_parity(case, response)
                out = response["q" if case.operation == "qkv" else "out"]
                self.assertTrue((out[tail] & 0x7FFF) == 0x7F80
                                or (out[tail + 1] & 0x7FFF) == 0x7F80)
                if case.trace:
                    self.assertTrue(all((value & 0x7FFFFFFF) < 0x7F800000
                                        for value in response["rotated"][rotated:rotated + 2]))


class NumericTests(unittest.TestCase):
    def test_private_frequency_and_sincos_match_independent_expected(self):
        frequency_cases = [Case(profile, "frequencies", profile=profile)
                           for profile in ("base", "yarn")]
        for case, response in zip(frequency_cases, execute(frequency_cases)):
            with self.subTest(profile=case.profile):
                reference = tuple(oracle_math.frequency_bits(case.profile))
                self.assertEqual(response["frequency"], reference)
                self.assertEqual(reference, independent.frequencies(case.profile))

        phases = []
        for position in (0, TRAINING - 1, TRAINING, 777_777, CONTEXT - 1):
            for profile in ("base", "yarn"):
                factors = independent.factors(position, profile)
                phases.extend((factors["phase_bits"][0], factors["phase_bits"][15],
                               factors["phase_bits"][25], factors["phase_bits"][-1]))
        phases = tuple(dict.fromkeys(phases))
        cases = [Case(f"phase.{phase:08x}", "sincos", phase=phase)
                 for phase in phases]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(phase=f"{case.phase:08x}"):
                reference = oracle_math.sincos_bits(case.phase)
                self.assertEqual((response["cos"], response["sin"]), reference)
                self.assertEqual(reference, independent.sincos_bits(case.phase))

    def test_bounded_192_384_samples_bracket_reference_rounding_near_reduction_and_extrema(self):
        candidates = []
        for position in (TRAINING - 1, TRAINING, 262_144, 777_777, CONTEXT - 1):
            candidates.extend(independent.factors(position, "yarn")["phase_bits"])
        pi_low, pi_high = independent._pi_interval(576)
        pi_mid = (pi_low + pi_high) / 2

        def reduction_distance(bits):
            value = independent.fp32_value(bits)
            estimate = int(2 * value / pi_mid)
            odd = min((candidate for candidate in range(max(1, estimate - 4),
                                                         estimate + 5)
                       if candidate % 2),
                      key=lambda candidate: abs(value - Fraction(candidate) * pi_mid / 4))
            return abs(value - Fraction(odd) * pi_mid / 4)

        def extremum_distance(bits):
            value = independent.fp32_value(bits)
            nearest = round(float(2 * value / pi_mid))
            return abs(value - Fraction(nearest) * pi_mid / 2)

        selected = tuple(dict.fromkeys((min(candidates, key=reduction_distance),
                                        min(candidates, key=extremum_distance))))
        cases = [Case(f"bounds.{precision}.{phase:08x}", "bounds", phase=phase,
                      precision=precision)
                 for precision in (192, 384) for phase in selected]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(precision=case.precision, phase=f"{case.phase:08x}"):
                self.assertEqual(response["reduced"], 1)
                wanted_cos, wanted_sin = independent.sincos_bits(case.phase)
                for name, wanted in (("cos", wanted_cos), ("sin", wanted_sin)):
                    lower = independent.fp32_value(response[f"{name}_lower"])
                    upper = independent.fp32_value(response[f"{name}_upper"])
                    truth = independent.fp32_value(wanted)
                    self.assertLessEqual(lower, truth)
                    self.assertLessEqual(truth, upper)


class WiringTests(unittest.TestCase):
    def test_valid_profile_position_and_direction_changes_are_numerically_visible(self):
        cases = (
            Case("baseline", "qkv", profile="yarn", position=12_345,
                 trace=True, pattern=9),
            Case("profile", "qkv", profile="base", position=12_345,
                 trace=True, pattern=9),
            Case("position", "qkv", profile="yarn", position=12_346,
                 trace=True, pattern=9),
            Case("direction", "inverse", profile="yarn", position=12_345,
                 trace=True, pattern=9),
        )
        responses = execute(cases)
        for case, response in zip(cases, responses):
            check_parity(case, response)
        baseline, wrong_profile, wrong_position, wrong_direction = responses
        self.assertNotEqual(baseline["frequency"], wrong_profile["frequency"])
        self.assertNotEqual(baseline["phase"], wrong_position["phase"])
        self.assertNotEqual(baseline["q"], wrong_profile["q"])
        self.assertNotEqual(baseline["q"], wrong_position["q"])
        self.assertNotEqual(baseline["q"], wrong_direction["out"])
        self.assertNotEqual(baseline["rotated"][:HEADS * ROPE_DIM],
                            wrong_direction["rotated"])

    def test_ref_vector_is_sensitive_to_bf16_truncation_and_single_fma(self):
        case = Case("witness-baseline", "qkv", profile="yarn", position=12_345,
                    trace=True, pattern=9)
        response = execute([case])[0]
        check_parity(case, response)
        q, _kv = inputs(9)
        trace = oracle_trace("qkv", "yarn", 12_345, 9)
        self.assertEqual(response["rotated"], tuple(trace.rotated_bits))
        truncation_differences = 0
        fma_differences = 0
        bf16_differences = 0
        tail_start = HEAD_DIM - ROPE_DIM
        for head in range(HEADS):
            source = head * HEAD_DIM + tail_start
            rotated = head * ROPE_DIM
            for pair in range(PAIR_COUNT):
                a = independent.bf16_value(q[source + 2 * pair])
                b = independent.bf16_value(q[source + 2 * pair + 1])
                cosine = independent.fp32_value(response["cos"][pair])
                sine = independent.fp32_value(response["sin"][pair])
                correct_re = response["rotated"][rotated + 2 * pair]
                correct_im = response["rotated"][rotated + 2 * pair + 1]
                truncated_re = (correct_re >> 16) & 0xFFFF
                truncated_im = (correct_im >> 16) & 0xFFFF
                output_pair = (response["q"][source + 2 * pair],
                               response["q"][source + 2 * pair + 1])
                if (truncated_re, truncated_im) != output_pair:
                    bf16_differences += 1
                if (correct_re >> 16, correct_im >> 16) != output_pair:
                    truncation_differences += 1
                rounded_bs = independent.fp32_value(independent.round_fp32(b * sine))
                rounded_bc = independent.fp32_value(independent.round_fp32(b * cosine))
                fused_re = independent.round_fp32(a * cosine - rounded_bs)
                fused_im = independent.round_fp32(a * sine + rounded_bc)
                if (fused_re, fused_im) != (correct_re, correct_im):
                    fma_differences += 1
        self.assertGreater(truncation_differences, 0)
        self.assertEqual(truncation_differences, bf16_differences)
        self.assertGreater(fma_differences, 0)


def rejection_cases():
    cases = [Case(f"bad-input.{operation}.{int(trace)}", operation, profile="base",
                  position=1, trace=trace, pattern=4, variant="bad-input")
             for operation in ("qkv", "inverse") for trace in (False, True)]
    cases += [Case(f"overflow.{operation}", operation, profile="base", position=1,
                   trace=True, pattern=5, variant="overflow")
              for operation in ("qkv", "inverse")]
    cases += [Case(f"exhaust.{operation}", operation, profile="yarn", position=999_979,
                   trace=True, pattern=5, max_precision=1)
              for operation in ("qkv", "inverse")]
    return cases


class RejectionTests(unittest.TestCase):
    def test_nonfinite_input_overflow_and_exhaustion_do_not_write_formal_outputs(self):
        for case, response in zip(rejection_cases(), execute(rejection_cases())):
            with self.subTest(case=case.name):
                kind = "runtime_error" if case.name.startswith("exhaust") else "invalid_argument"
                self.assertEqual(response.get("error"), kind, response)
                self.assertEqual(response.get("formal"), 0, response)
                if case.variant == "bad-input":
                    self.assertEqual(response.get("changed"), 0, response)


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")


class EnvironmentTests(unittest.TestCase):
    def test_results_and_rejections_are_identical_under_every_mxcsr_mode(self):
        successes = [Case(f"{operation}.{int(trace)}", operation, profile="yarn",
                          position=12_345, trace=trace, pattern=9)
                     for operation in ("qkv", "inverse") for trace in (False, True)]
        successes += [Case(f"inf-landing.{operation}", operation, profile="base",
                           position=1, trace=True, variant="inf-landing")
                      for operation in ("qkv", "inverse")]
        sincos = [Case(f"sincos.{phase:08x}", "sincos", phase=phase)
                  for phase in independent.factors(777_777, "yarn")["phase_bits"][::8]]
        rejections = rejection_cases()
        requests = successes + sincos + rejections
        baseline = execute(requests)
        for case, response in zip(successes, baseline):
            with self.subTest(case=case.name):
                check_parity(case, response)
        for case, response in zip(sincos, baseline[len(successes):]):
            with self.subTest(case=case.name):
                self.assertEqual((response["cos"], response["sin"]),
                                 oracle_math.sincos_bits(case.phase))
        for case, response in zip(rejections, baseline[len(successes) + len(sincos):]):
            with self.subTest(case=case.name):
                self.assertIn("error", response)

        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(
                        execute(requests, (f"--mxcsr={mode}", f"--status={status}")),
                        baseline)


SUITES = {
    "parity": (ParityTests, RejectionTests),
    "numeric": (NumericTests,),
    "wiring": (WiringTests,),
    "environment": (EnvironmentTests,),
    "all": (ParityTests, RejectionTests, NumericTests, WiringTests, EnvironmentTests),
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
    if arguments.cases:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(text in test.id() for text in arguments.cases))
    return suite


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description="P0040 production RoPE scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", dest="cases", action="append", default=[])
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
