#!/usr/bin/env python3
"""P0041 production sparse-attention parity through the versioned executor."""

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

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "attn")]

from ref import _sparse_attention_math as refmath  # noqa: E402
from ref import sparse_attention as oracle  # noqa: E402
import test_sparse_attention as independent  # noqa: E402

EXE = None
VERSION = "sparse-attention-v1"
MARKER = "P0041_SPARSE_ATTENTION_SCALAR_CASES"
FIELDS = (
    "output_bf16", "score_bits", "exp_bits", "weight_bf16", "max_bits",
    "rescale_bits", "block_sum_bits", "running_sum_bits", "numerator_bits",
    "normalized_bits", "sink_exp_bits", "normalizer_bits",
)
WIRE = {
    "output_bf16": "output", "score_bits": "score", "exp_bits": "exp",
    "weight_bf16": "weight", "max_bits": "max", "rescale_bits": "rescale",
    "block_sum_bits": "block_sum", "running_sum_bits": "running_sum",
    "numerator_bits": "numerator", "normalized_bits": "normalized",
    "sink_exp_bits": "sink_exp", "normalizer_bits": "normalizer",
}


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    operation: str = "evaluate"
    profile: str = "multiblock"
    trace: bool = False
    variant: str = "correct"
    bits: int = 0
    precision: int = 12288

    def line(self):
        fields = [VERSION, f"op={self.operation}"]
        if self.operation == "evaluate":
            fields += [f"profile={self.profile}", f"trace={int(self.trace)}",
                       f"variant={self.variant}"]
            if self.precision != 12288:
                fields.append(f"precision={self.precision}")
        elif self.operation in ("exp", "bounds"):
            fields += [f"bits={self.bits:08x}", f"precision={self.precision}"]
        elif self.operation != "constants":
            raise AssertionError(self.operation)
        return " ".join(fields)


def profile_shape(profile):
    if profile == "multiblock":
        return oracle._Shape(2, 4, 8, 130), 66
    if profile == "weights":
        return oracle._Shape(1, 4, 4, 130), 2
    if profile == "empty":
        return oracle._Shape(1, 4, 4, 130), 65
    if profile == "full":
        return oracle._MODEL, 4
    raise AssertionError(profile)


def expected_lengths(case):
    if case.operation == "exp":
        return {"value": 1}
    if case.operation == "bounds":
        return {"lower": 1, "upper": 1}
    if case.operation == "constants":
        return {"initial": 1, "scale": 1}
    shape, slots = profile_shape(case.profile)
    result = {"output": shape.heads * shape.head_dim}
    if case.trace:
        blocks = (slots + 63) // 64
        result.update(
            score=shape.heads * slots, exp=shape.heads * slots,
            weight=shape.heads * slots, max=shape.heads * blocks,
            rescale=shape.heads * blocks, block_sum=shape.heads * blocks,
            running_sum=shape.heads * blocks,
            numerator=shape.heads * shape.head_dim,
            normalized=shape.heads * shape.head_dim,
            sink_exp=shape.heads, normalizer=shape.heads,
        )
    return result


def parse(case, line):
    if line.startswith(f"{VERSION} err "):
        parts = line.split()
        if (len(parts) != 5 or parts[:2] != [VERSION, "err"]
                or parts[2] not in ("invalid_argument", "runtime_error", "overflow_error")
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
        width = 4 if name in ("output", "weight") else 8
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(token, 16) for token in tokens)
        if len(values) != lengths[name]:
            raise AssertionError(f"{case.name}: {name} length {len(values)} != {lengths[name]}")
        result[name] = values[0] if lengths[name] == 1 else values
    if set(result) != set(lengths):
        raise AssertionError(f"{case.name}: response fields differ {set(result) ^ set(lengths)}")
    return result


def execute(cases, extra=(), exe=None, timeout=900):
    binary = Path(exe) if exe is not None else EXE
    try:
        process = subprocess.run(
            [str(binary), *extra], input="".join(case.line() + "\n" for case in cases),
            text=True, capture_output=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def fixture(profile):
    if profile == "multiblock":
        q = (0x3F80, 0x3F00, 0x3E80, 0x0000,
             0x3F00, 0x3F80, 0x0000, 0x3E80)
        kv = (0x3F00, 0x3F80, 0x3E80, 0x3F00,
              0x3F80, 0x3F00, 0x3F80, 0x3E80,
              0x4080, 0x4000, 0x4040, 0x3F80)
        indices = tuple(0 if slot in (0, 62) else
                        1 if slot in (1, 63) else
                        2 if slot in (64, 65) else -1
                        for slot in range(66))
        return q, kv, 3, indices, (0x00000000, 0xBF800000), oracle._Shape(2, 4, 8, 130)
    if profile == "weights":
        q = (0x3F80, 0, 0, 0)
        kv = (0x3E80, 0x4000, 0xBF80, 0x3F00,
              0xBF00, 0xBF80, 0x4040, 0x3F80)
        return q, kv, 2, (0, 1), (0x3F800000,), oracle._Shape(1, 4, 4, 130)
    if profile == "empty":
        return ((0x3F80, 0xBF80, 0, 0), (), 0, (-1,) * 65,
                (0x42B00000,), oracle._Shape(1, 4, 4, 130))
    if profile == "full":
        heads, width = oracle._MODEL.heads, oracle._MODEL.head_dim
        q = [0] * (heads * width)
        first = (0x3F80, 0x4000, 0x4040, 0x4080)
        for head in range(heads):
            q[head * width] = first[head % len(first)]
        row0 = tuple(0x3F80 if channel == 0 else (0xBF80 if channel % 3 else 0x3F80)
                     for channel in range(width))
        row1 = tuple(0x3F80 if channel == 0 else (0x4000 if channel % 5 else 0x3F00)
                     for channel in range(width))
        sink = tuple(0xBF800000 if head % 2 else 0x3F800000 for head in range(heads))
        return tuple(q), row0 + row1, 2, (1, -1, 0, 1), sink, oracle._MODEL
    raise AssertionError(profile)


@lru_cache(maxsize=None)
def expected(profile):
    q, kv, rows, indices, sink, shape = fixture(profile)
    return oracle._evaluate(q, kv, rows, indices, sink, shape=shape, trace=True)


def check_parity(test, case, response):
    test.assertNotIn("error", response, response)
    wanted = expected(case.profile)
    names = FIELDS if case.trace else ("output_bf16",)
    for name in names:
        actual = response[WIRE[name]]
        if isinstance(actual, int):
            actual = (actual,)
        reference = tuple(getattr(wanted, name))
        if actual != reference:
            for index, (got, want) in enumerate(zip(actual, reference)):
                if got != want:
                    test.fail(f"{case.name}.{name}[{index}]: {got:#x} != {want:#x}")
            test.fail(f"{case.name}.{name}: length mismatch")


class ParityTests(unittest.TestCase):
    def test_multiblock_mask_tail_repeat_zero_sink_and_bf16_weight_landings(self):
        cases = [Case(f"{profile}.{int(trace)}", profile=profile, trace=trace)
                 for profile in ("multiblock", "weights", "empty")
                 for trace in (False, True)]
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_parity(self, case, response)
        indexed = {(case.profile, case.trace): response for case, response in zip(cases, responses)}
        for profile in ("multiblock", "weights", "empty"):
            self.assertEqual(indexed[(profile, False)]["output"],
                             indexed[(profile, True)]["output"])
        multiblock = indexed[("multiblock", True)]
        self.assertEqual(len(multiblock["max"]), 4)
        for head in range(2):
            self.assertEqual(multiblock["score"][head * 66 + 2], 0xFF800000)
            self.assertEqual(multiblock["exp"][head * 66 + 2], 0)
            self.assertEqual(multiblock["weight"][head * 66 + 2], 0)
            rho = multiblock["rescale"][head * 2 + 1]
            self.assertGreater(independent.fp32_value(rho), 0)
            self.assertLess(independent.fp32_value(rho), 1)
        args = fixture("multiblock")[:5]
        wrong = independent.expected_evaluate(
            *args, oracle._Shape(2, 4, 8, 130), omit_rescale=True)
        self.assertNotEqual(multiblock["output"], wrong["output_bf16"])
        self.assertNotEqual(multiblock["running_sum"], wrong["running_sum_bits"])
        self.assertNotEqual(multiblock["numerator"], wrong["numerator_bits"])
        weights = indexed[("weights", True)]
        self.assertTrue(any((bits & 0xFFFF) != 0 for bits in weights["exp"]))
        self.assertTrue(any((bits >> 16) != weight
                            for bits, weight in zip(weights["exp"], weights["weight"])))
        self.assertGreaterEqual(len(set(weights["weight"])), 2)
        empty = indexed[("empty", True)]
        self.assertEqual(set(empty["output"]), {0})
        self.assertEqual(set(empty["score"]), {0xFF800000})
        self.assertEqual(set(empty["exp"]), {0})

    def test_full_public_model_consumes_every_head_and_channel_with_few_candidates(self):
        cases = [Case("full.ordinary", profile="full", trace=False),
                 Case("full.trace", profile="full", trace=True)]
        responses = execute(cases)
        for case, response in zip(cases, responses):
            check_parity(self, case, response)
        self.assertEqual(responses[0]["output"], responses[1]["output"])
        output = responses[0]["output"]
        for head in range(64):
            row = output[head * 512:(head + 1) * 512]
            self.assertEqual(len(row), 512)
            self.assertTrue(any(row))
            self.assertNotEqual(row[-1], 0xA55A)


class MathTests(unittest.TestCase):
    def test_constants_positive_negative_thresholds_and_reference_math(self):
        arguments = (0x00000000, 0x80000000, 0xBF800000, 0x3E000000,
                     0x3F800000, 0xC2C80000, 0xC2D00000,
                     0x42B17217, 0x42B17218, 0x42B20000)
        cases = [Case("constants", operation="constants")]
        cases += [Case(f"exp.{bits:08x}", operation="exp", bits=bits)
                  for bits in arguments]
        responses = execute(cases)
        self.assertEqual(responses[0], {"initial": refmath.INITIAL_MAX_BITS,
                                        "scale": refmath.scale_bits(512)})
        for bits, response in zip(arguments, responses[1:]):
            with self.subTest(bits=f"{bits:08x}"):
                try:
                    wanted = refmath.exp_bits(bits)
                except ValueError:
                    self.assertEqual(response.get("error"), "invalid_argument", response)
                else:
                    self.assertEqual(response.get("value"), wanted, response)

        zero_budget = [
            Case("plus-zero", operation="exp", bits=0, precision=0),
            Case("minus-zero", operation="exp", bits=0x80000000, precision=0),
            Case("underflow", operation="exp", bits=0xC2D00000, precision=0),
            Case("overflow", operation="exp", bits=0x42B20000, precision=0),
            Case("exhaust", operation="exp", bits=0x3F800000, precision=0),
        ]
        results = execute(zero_budget)
        self.assertEqual(results[0].get("value"), 0x3F800000)
        self.assertEqual(results[1].get("value"), 0x3F800000)
        self.assertEqual(results[2].get("value"), 0)
        self.assertEqual(results[3].get("error"), "invalid_argument")
        self.assertEqual(results[4].get("error"), "runtime_error")

    def test_exp_bounds_bracket_reference_rounding_for_positive_and_negative(self):
        cases = [Case(f"bounds.{bits:08x}.{precision}", operation="bounds",
                      bits=bits, precision=precision)
                 for bits in (0xBF800000, 0x3EAAAAAB, 0x3F800000, 0x42B17217)
                 for precision in (192, 384)]
        for case, response in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                self.assertNotIn("error", response, response)
                wanted = refmath.exp_bits(case.bits)
                low, high = response["lower"], response["upper"]
                self.assertLessEqual(independent.fp32_value(low),
                                     independent.fp32_value(wanted))
                self.assertLessEqual(independent.fp32_value(wanted),
                                     independent.fp32_value(high))


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic_and_runtime_failure_only_changes_workspace(self):
        cases = [
            Case("bad-index", variant="bad-index", trace=True),
            Case("bad-q", variant="bad-q", trace=True),
            Case("bad-kv", variant="bad-selected-kv", trace=True),
            Case("short-score", variant="short-score", trace=False),
            Case("alias", profile="full", variant="alias-out-kv", trace=False),
            Case("runtime", variant="runtime-overflow", trace=True),
            Case("exhaust", profile="multiblock", trace=True, precision=0),
        ]
        responses = execute(cases)
        for response in responses[:5]:
            self.assertEqual(response.get("error"), "invalid_argument", response)
            self.assertEqual(response.get("workspace"), 0, response)
            self.assertEqual(response.get("formal"), 0, response)
        self.assertEqual(responses[5].get("error"), "invalid_argument", responses[5])
        self.assertEqual(responses[5].get("workspace"), 1, responses[5])
        self.assertEqual(responses[5].get("formal"), 0, responses[5])
        self.assertEqual(responses[6].get("error"), "runtime_error", responses[6])
        self.assertEqual(responses[6].get("workspace"), 1, responses[6])
        self.assertEqual(responses[6].get("formal"), 0, responses[6])


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_missing_executable_faults_and_malformed_protocol_are_detected(self):
        sample = Case("sample", trace=True)
        with self.assertRaises(AssertionError):
            execute([sample], exe=Path("/nonexistent/df_sparse_attention_exec"))
        for fault in ("crash", "exit", "garbage", "mismatch", "drop", "extra", "missing"):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                response = execute([sample], extra=[f"--fault={fault}"])[0]
                check_parity(self, sample, response)
        malformed = (
            "sparse-attention-v0 op=constants",
            "sparse-attention-v1",
            "sparse-attention-v1 op=bogus",
            "sparse-attention-v1 op=evaluate profile=multiblock trace=0",
            "sparse-attention-v1 op=evaluate profile=bad trace=0 variant=correct",
            "sparse-attention-v1 op=evaluate profile=multiblock trace=2 variant=correct",
            "sparse-attention-v1 op=exp bits=xyz precision=192",
            "sparse-attention-v1 op=constants extra=1",
        )
        for line in malformed:
            process = subprocess.run([str(EXE)], input=line + "\n", text=True,
                                     capture_output=True, timeout=30)
            self.assertNotEqual(process.returncode, 0, line)
            self.assertIn("sparse_attention_exec:", process.stderr)

    def test_no_match_error_skip_and_repeated_filters_are_nonzero_or_counted(self):
        code, output, _ = self.invoke([
            "--exe", str(EXE), "--suite", "math", "--case", "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            code, _, _ = self.invoke(["--exe", str(EXE), "--control", control])
            self.assertEqual(code, 1)
        code, output, _ = self.invoke([
            "--exe", str(EXE), "--suite", "harness", "--case", "malformed",
            "--case", "external_rejections"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 2", output)


SUITES = {
    "parity": (ParityTests,),
    "math": (MathTests,),
    "contract": (ContractTests,),
    "harness": (ContractTests, HarnessTests),
    "all": (ParityTests, MathTests, ContractTests, HarnessTests),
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
    global EXE
    parser = argparse.ArgumentParser(description="P0041 production sparse-attention acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"), help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0041 skip control")
                raise RuntimeError("P0041 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
