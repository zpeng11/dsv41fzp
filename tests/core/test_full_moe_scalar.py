#!/usr/bin/env python3
"""P0032 production single-token full-MoE acceptance.

The production library is reached only through the test executor
(tests/core/full_moe_exec.cpp).  Expectations come from ref/full_moe.py on the
validation chain plus the independent P0031 constructions in
tests/core/test_full_moe.py; older suites are imported for fixtures and
independent expectations, never collected.
"""

import argparse
import dataclasses
import functools
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_expert as independent_expert
import test_formats as fmt
import test_full_moe as full_expected
import test_moe as routed_expected
import test_shared_expert as shared_expected
from ref import full_moe as oracle
from ref import moe as routed_impl
from ref import router as router_impl
from test_codec_parity import HarnessError

EXE = None
EXE_ARGS = []
SUCCESS_FIELDS = ("routed_bits", "shared_output", "merged", "out")
TRACE_FIELDS = ("trace_routed", "trace_shared", "trace_merged")
WIDTHS = {"routed_bits": 8, "shared_output": 4, "merged": 8, "out": 4,
          "trace_routed": 8, "trace_shared": 4, "trace_merged": 8, "value": 8}


def is_nan32(bits):
    return (bits & 0x7FFFFFFF) > 0x7F800000


def is_nan16(bits):
    return (bits & 0x7FFF) > 0x7F80


def equal_value(actual, expected, width):
    """Finite values, zeros and infinities compare exactly; NaNs compare by class."""
    wanted_nan = is_nan32(expected) if width == 32 else is_nan16(expected)
    got_nan = is_nan32(actual) if width == 32 else is_nan16(actual)
    return got_nan if wanted_nan else (not got_nan and actual == expected)


def compare(actual, expected, label, width, differences):
    if len(actual) != len(expected):
        differences.append(f"{label}.length")
        return
    differences += [f"{label}[{index}]" for index, (got, want) in enumerate(zip(actual, expected))
                    if not equal_value(got, want, width)]


@dataclasses.dataclass
class RawRequest:
    """`fields` is the exact expected response key set; None accepts any known keys."""

    name: str
    text: str
    fields: object = ("value",)

    def line(self):
        return self.text


def parse_response(request, line):
    if line.startswith("err "):
        match = re.fullmatch(r"err kind=(invalid_argument|overflow_error|runtime_error)", line)
        if not match:
            raise HarnessError(f"{request.name}: malformed error response {line!r}")
        return {"error": match[1]}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise HarnessError(f"{request.name}: malformed response {line[:200]!r}")
    result = {}
    for segment in segments[1:]:
        if "=" not in segment:
            raise HarnessError(f"{request.name}: response field lacks '='")
        key, value = segment.split("=", 1)
        if key in result or key not in WIDTHS:
            raise HarnessError(f"{request.name}: unknown or duplicate field {key!r}")
        width = WIDTHS[key]
        tokens = value.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise HarnessError(f"{request.name}: malformed {key} bit pattern")
        result[key] = tuple(int(token, 16) for token in tokens)
    wanted = request.fields if isinstance(request, RawRequest) else request.response_fields()
    if wanted is not None and set(result) != set(wanted):
        raise HarnessError(f"{request.name}: response fields differ: {set(result) ^ set(wanted)}")
    return result


def execute(exe, requests, args=()):
    try:
        process = subprocess.run(
            [str(exe), *args], input="".join(item.line() + "\n" for item in requests),
            capture_output=True, text=True, timeout=3600)
    except OSError as error:
        raise HarnessError(f"cannot launch executor {exe}: {error}") from error
    if process.returncode:
        raise HarnessError(f"executor exited {process.returncode}: {process.stderr[-2000:]}")
    if process.stderr:
        raise HarnessError(f"executor emitted diagnostics: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(requests):
        raise HarnessError(f"expected {len(requests)} responses, got {len(lines)}")
    return [parse_response(request, line) for request, line in zip(requests, lines)]


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def codes_of(matrix):
    return matrix.w_codes if hasattr(matrix, "w_codes") else matrix.w_packed


def matrix_sections(matrices):
    result = []
    for matrix in matrices:
        result += [[matrix.n, matrix.k], list(codes_of(matrix)), list(matrix.scale_b)]
    return result


@dataclasses.dataclass
class MoECase:
    """One `full_moe` request on exactly sized executor storage."""

    name: str
    args: tuple
    kwargs: dict = dataclasses.field(default_factory=dict)
    traced: bool = False
    rejected: bool = False

    def __post_init__(self):
        inputs, gate, self.bias, self.experts, self.w1, self.w2, self.w3 = self.args
        self.inputs = inputs
        self.gate = gate
        self.vision = self.kwargs.get("bias_vl_bits")
        self.image = bool(self.kwargs.get("image_token"))
        self.d = gate.k
        self.h = self.experts[0].w1.n if self.experts else self.w1.n
        self.n = gate.n

    def response_fields(self):
        return SUCCESS_FIELDS + (TRACE_FIELDS if self.traced else ())

    def line(self):
        head = (
            f"full_moe n={self.n} k={self.d} h={self.h} image={int(self.image)} "
            f"vl={int(self.vision is not None)} trace={int(self.traced)}")
        parts = [list(self.inputs), list(self.gate.weight_bf16), list(self.bias),
                 list(self.vision) if self.vision is not None else []]
        for expert in self.experts:
            parts += matrix_sections((expert.w1, expert.w2, expert.w3))
        parts += matrix_sections((self.w1, self.w2, self.w3))
        return head + " : " + " ; ".join(hexline(part) for part in parts)

    @property
    def w4(self):
        return self.args[4]

    @property
    def w5(self):
        return self.args[5]

    @property
    def w6(self):
        return self.args[6]

    @functools.cached_property
    def expectation(self):
        reference = oracle.trace_moe(*self.args, **self.kwargs)
        merged, final = full_expected.independent_merge(
            reference.routed.output_bits, reference.shared.output_bf16)
        if oracle.moe(*self.args, **self.kwargs) != final:
            raise AssertionError(f"{self.name}: ordinary and trace oracle entries disagree")
        return {"routed": reference.routed.output_bits,
                "shared": reference.shared.output_bf16,
                "merged": merged, "output": final}

    def mismatches(self, response):
        if "error" in response:
            return [f"production rejected with {response['error']}"]
        expected = self.expectation
        differences = []
        compare(response["routed_bits"], expected["routed"], "routed_bits", 32, differences)
        compare(response["shared_output"], expected["shared"], "shared_output", 16, differences)
        compare(response["merged"], expected["merged"], "merged", 32, differences)
        compare(response["out"], expected["output"], "out", 16, differences)
        if self.traced:
            compare(response["trace_routed"], expected["routed"], "trace_routed", 32,
                    differences)
            compare(response["trace_shared"], expected["shared"], "trace_shared", 16,
                    differences)
            compare(response["trace_merged"], expected["merged"], "trace_merged", 32,
                    differences)
        return differences


def gate_matrix(n, d, codes):
    return router_impl.GateMatrix(n, d, tuple(code for code in codes[:n] for _ in range(d)))


def fixture_text():
    return full_expected.make_text_case()


def fixture_image():
    return full_expected.make_image_case()


def fixture_rectangular():
    """D=64, H=96, N=8: two input groups, three hidden groups, unselected experts."""
    d, h, n = 64, 96, 8
    anchors = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81, 0x8000, 0x0001)
    inputs = tuple(anchors[index % len(anchors)] for index in range(d))
    codes = (0x3D00, 0x3D80, 0x3DC0, 0x3E00, 0x3E20, 0x3E40, 0x3E60, 0x3E80)
    bias = (0x41800000,) * 6 + (0xC1800000,) * (n - 6)
    experts = tuple(routed_impl.FP4Expert(
        independent_expert.matrix(h, d, 1 + 3 * index, scale=119 + index),
        independent_expert.matrix(d, h, 2 + 5 * index, scale=120 + index),
        independent_expert.matrix(h, d, 7 + 7 * index, scale=121 + index))
        for index in range(n))
    return ((inputs, gate_matrix(n, d, codes), bias, experts,
             shared_expected.matrix(h, d, 1), shared_expected.matrix(d, h, 2),
             shared_expected.matrix(h, d, 7)), {})


REAL_BUILDERS = {"text": fixture_text, "image": fixture_image,
                 "rect.text": fixture_rectangular, "rect.image": fixture_rectangular}


def real_cases():
    cases = []
    for label, maker in REAL_BUILDERS.items():
        args, kwargs = maker()
        if label.startswith("rect"):
            kwargs = ({"image_token": True, "bias_vl_bits": args[2]}
                      if label.endswith("image") else {})
        for mode, traced in (("ordinary", False), ("trace", True)):
            cases.append(MoECase(f"real-{label}.{mode}", args, kwargs, traced=traced))
    # An absent vision bias is a legal fallback, not a rejection.
    args, _ = fixture_text()
    for mode, traced in (("ordinary", False), ("trace", True)):
        cases.append(MoECase(f"real-text-fallback.{mode}", args, {"image_token": True},
                             traced=traced))
    return cases


def shared_overflow_case(traced, kwargs):
    """Routed branch succeeds, then the shared hidden quantization rejects."""
    args, _ = fixture_text()
    overflow = shared_expected.constant_matrix(args[1].k, args[1].k, 0xFE, 0xFE)
    return MoECase(f"runtime.shared-hidden.{int(traced)}",
                   ((0x3F80,) * args[1].k,) + args[1:4] + (overflow,) + args[5:],
                   dict(kwargs), traced=traced, rejected=True)


def routed_overflow_case(traced):
    """A selected routed expert overflows after the router has already run."""
    _, gate, bias, experts = routed_expected.zero_fixture()
    bad = routed_impl.FP4Expert(
        independent_expert.constant_matrix(gate.k, gate.k, 0xE, 254),
        independent_expert.constant_matrix(gate.k, gate.k, 0x2, 127),
        independent_expert.constant_matrix(gate.k, gate.k, 0x2, 127))
    args = ((0x7F7F,) * gate.k, gate, bias, experts[:-1] + (bad,),
            shared_expected.matrix(32, 32, 1), shared_expected.matrix(32, 32, 2),
            shared_expected.matrix(32, 32, 7))
    return MoECase(f"runtime.routed.{int(traced)}", args, {}, traced=traced, rejected=True)


def encoding_rejection_cases():
    """Nonfinite or NaN encodings anywhere in the input union, including unused material."""
    args, kwargs = fixture_text()
    inputs, gate, bias, experts, w1, w2, w3 = args
    vision = kwargs.get("bias_vl_bits") or routed_expected.fixture()[3]
    cases = []
    for index, field, code in ((4, "w_codes", 0x7F), (5, "scale_b", 0xFF), (6, "w_codes", 0x7F)):
        values = getattr(args[index], field)
        broken = dataclasses.replace(args[index], **{field: values[:-1] + (code,)})
        cases.append(MoECase(f"shared.{index}.{field}",
                             args[:index] + (broken,) + args[index + 1:], dict(kwargs),
                             rejected=True))
    cases += [
        MoECase("unselected-expert.nan", args[:3] + (
            tuple(list(experts[:-1]) + [dataclasses.replace(
                experts[-1], w2=dataclasses.replace(
                    experts[-1].w2, scale_b=experts[-1].w2.scale_b[:-1] + (0xFF,)))]),) + args[4:],
            dict(kwargs), rejected=True),
        MoECase("unused-text-bias", args[:2] + (bias[:-1] + (0x7F800000,),) + args[3:],
                dict(kwargs), rejected=True),
        MoECase("unused-vision-bias", args, {"image_token": False,
                                             "bias_vl_bits": vision[:-1] + (0x7F800000,)},
                rejected=True),
        MoECase("nonfinite-input", (inputs[:-1] + (0x7F80,),) + args[1:], dict(kwargs),
                rejected=True),
    ]
    return cases


def build_environment_cases():
    args, kwargs = fixture_text()
    return [MoECase("environment.ordinary", args, dict(kwargs)),
            MoECase("environment.trace", args, dict(kwargs), traced=True),
            MoECase("environment.reject-ordinary", args[:4] + (
                dataclasses.replace(args[4], w_codes=args[4].w_codes[:-1] + (0x7F,)), args[5],
                args[6]), dict(kwargs), rejected=True),
            MoECase("environment.reject-trace", args[:4] + (
                dataclasses.replace(args[4], w_codes=args[4].w_codes[:-1] + (0x7F,)), args[5],
                args[6]), dict(kwargs), traced=True, rejected=True),
            routed_overflow_case(False), routed_overflow_case(True),
            shared_overflow_case(False, kwargs), shared_overflow_case(True, kwargs)]


def responses_for(cases):
    """Run one batch per test through the real case objects.

    The cases are passed to `execute` themselves, so the declared field set of every
    MoECase is enforced by the parser.
    """
    return tuple(execute(EXE, list(cases), EXE_ARGS))


class ProductionParity(unittest.TestCase):
    def test_real_ordinary_and_trace_agree_with_the_oracle_at_every_boundary(self):
        cases = real_cases()
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertEqual(case.mismatches(response), [])
                expected = case.expectation
                self.assertTrue(any(expected["routed"]), case.name)
                self.assertTrue(any(expected["shared"]), case.name)
                self.assertTrue(any(expected["output"]), case.name)
                without_shared = tuple(fmt.nearest_bf16_bits(bits) for bits in expected["routed"])
                self.assertNotEqual(response["out"][:len(without_shared)], without_shared,
                                    case.name)

    def test_ordinary_and_trace_commit_the_same_result(self):
        cases = real_cases()
        results = {}
        for case, response in zip(cases, responses_for(tuple(cases))):
            label, mode = case.name.rsplit(".", 1)
            results.setdefault(label, {})[mode] = response
        for label, pair in results.items():
            with self.subTest(case=label):
                self.assertEqual(pair["ordinary"]["out"], pair["trace"]["out"])
                self.assertEqual(pair["ordinary"]["routed_bits"], pair["trace"]["trace_routed"])
                self.assertEqual(pair["ordinary"]["shared_output"], pair["trace"]["trace_shared"])
                self.assertEqual(pair["ordinary"]["merged"], pair["trace"]["trace_merged"])

    def test_text_and_image_select_different_experts(self):
        cases = [case for case in real_cases() if case.name.startswith("real-text") or
                 case.name.startswith("real-image")]
        results = {}
        for case, response in zip(cases, responses_for(tuple(cases))):
            results[case.name] = response
        self.assertNotEqual(results["real-text.ordinary"]["routed_bits"],
                            results["real-image.ordinary"]["routed_bits"])

    def test_joined_result_is_neither_branch(self):
        case = real_cases()[0]
        response = responses_for(tuple([case]))[0]
        expected = case.expectation
        self.assertEqual(response["merged"][:case.d], expected["merged"])
        self.assertNotEqual(expected["merged"], expected["routed"])
        self.assertNotEqual(expected["merged"],
                            tuple(value << 16 for value in expected["shared"]))

    def test_reused_p0031_fixtures_still_match_their_independent_expectations(self):
        for name, maker in (("text", fixture_text), ("image", fixture_image)):
            args, kwargs = maker()
            with self.subTest(case=name):
                independent = full_expected.case_expectation(name)
                traced = oracle.trace_moe(*args, **kwargs)
                self.assertEqual(independent["output_bf16"], oracle.moe(*args, **kwargs))
                self.assertEqual(independent["routed"]["output_bits"], traced.routed.output_bits)
                self.assertEqual(independent["shared"]["output_bf16"], traced.shared.output_bf16)

    def test_trace_matches_the_reference_trace_before_the_independent_join(self):
        for name, maker in (("text", fixture_text), ("image", fixture_image)):
            args, kwargs = maker()
            with self.subTest(case=name):
                reference = oracle.trace_moe(*args, **kwargs)
                independent = full_expected.independent_merge(reference.routed.output_bits,
                                                              reference.shared.output_bf16)
                self.assertEqual(reference.merged_bits, independent[0])
                self.assertEqual(reference.output_bf16, independent[1])
                case = MoECase(f"trace-reference.{name}", args, kwargs, traced=True)
                response = responses_for((case,))[0]
                self.assertEqual(case.mismatches(response), [])
                self.assertEqual(response["trace_routed"][:case.d], reference.routed.output_bits)
                self.assertEqual(response["trace_shared"][:case.d], reference.shared.output_bf16)
                self.assertEqual(response["trace_merged"][:case.d], reference.merged_bits)
                self.assertEqual(response["out"][:case.d], reference.output_bf16)

    def test_routed_and_shared_reads_use_the_same_input_snapshot(self):
        """Both branches must see one input and one read-only payload set."""
        args, kwargs = fixture_text()
        case = MoECase("read-binding.text", args, dict(kwargs))
        response = responses_for((case,))[0]
        self.assertEqual(case.mismatches(response), [])
        reference = oracle.trace_moe(*args, **kwargs)
        routed_only = oracle.trace_routed(*args[:4], **kwargs)
        shared_only = oracle.trace_shared_expert(args[0], *args[4:])
        self.assertEqual(routed_only.output_bits, reference.routed.output_bits)
        self.assertEqual(shared_only.output_bf16, reference.shared.output_bf16)
        self.assertEqual(response["routed_bits"][:case.d], routed_only.output_bits)
        self.assertEqual(response["shared_output"][:case.d], shared_only.output_bf16)

    def test_private_merge_node_matches_independent_special_values(self):
        directed = full_expected.MergeBoundaryTests.CASES
        routed = tuple(item[0] for item in directed) * 2
        shared = tuple(item[1] for item in directed) * 2
        merged, output = full_expected.independent_merge(routed, shared)
        request = RawRequest(
            "merge.directed",
            f"full_moe_merge : {hexline(routed)} ; {hexline(shared)}", ("merged", "out"))
        response = execute(EXE, [request], EXE_ARGS)[0]
        # NaN compares by class, so the QNaN and signalling payload rows in the
        # directed table are judged by classification, not by raw payload equality.
        differences = []
        compare(response["merged"], merged, "merged", 32, differences)
        compare(response["out"], output, "out", 16, differences)
        self.assertEqual(differences, [])
        for index, (routed_value, shared_value, want_merged, want_out) in enumerate(directed):
            with self.subTest(routed=hex(routed_value), shared=hex(shared_value)):
                self.assertEqual(full_expected.independent_merge((routed_value,),
                                                                 (shared_value,)),
                                 ((want_merged,), (want_out,)))
                row = []
                compare((response["merged"][index],), (want_merged,), "merged", 32, row)
                compare((response["out"][index],), (want_out,), "out", 16, row)
                self.assertEqual(row, [])

    def test_nonfinite_encodings_and_runtime_failures_reject(self):
        cases = encoding_rejection_cases() + [
            routed_overflow_case(False), routed_overflow_case(True)] + [
            shared_overflow_case(traced, fixture_text()[1]) for traced in (False, True)]
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertEqual(response, {"error": "invalid_argument"})


class Environment(unittest.TestCase):
    ENVIRONMENTS = {"default": 0x1F80, "up": 0x5F80, "down": 0x3F80, "zero": 0x7F80,
                    "ftz": 0x9F80, "daz": 0x1FC0, "ftz_daz": 0x9FC0,
                    "overflow_unmasked": 0x1B80}

    def test_every_control_mode_and_sticky_start_is_preserved(self):
        cases = build_environment_cases()
        probes = (RawRequest("before", "mxcsr :"), RawRequest("after", "mxcsr :"))
        calls = 0
        for name, control in self.ENVIRONMENTS.items():
            for status in (0, 0x3F):
                responses = execute(EXE, [probes[0], *cases, probes[1]],
                                    [*EXE_ARGS, f"--mxcsr={name}", f"--status={status:x}"])
                self.assertEqual(responses[0], {"value": (control | status,)}, name)
                self.assertEqual(responses[-1], {"value": (control | status,)}, name)
                for case, response in zip(cases, responses[1:-1]):
                    calls += 1
                    with self.subTest(environment=name, status=status, case=case.name):
                        if case.rejected:
                            self.assertEqual(response.get("error"), "invalid_argument")
                        else:
                            self.assertEqual(case.mismatches(response), [])
        self.assertEqual(calls, len(cases) * len(self.ENVIRONMENTS) * 2)
        print(f"P0032_ENV_CALLS {calls}", flush=True)


SUITES = {
    "parity": (ProductionParity,),
    "environment": (Environment,),
    "all": (ProductionParity, Environment),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def executable_error(path):
    if not path.exists():
        return f"executor does not exist: {path}"
    if not path.is_file():
        return f"executor is not a file: {path}"
    if not os.access(path, os.X_OK):
        return f"executor is not executable: {path}"
    return None


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--exe-arg", action="append", default=[])
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    error = executable_error(arguments.exe)
    if error:
        parser.error(error)
    EXE = arguments.exe.resolve()
    EXE_ARGS.extend(arguments.exe_arg)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in SUITES[arguments.suite])
    if arguments.case:
        suite = unittest.TestSuite(test for test in iter_tests(suite)
                                   if any(token in test.id() for token in arguments.case))
    count = suite.countTestCases()
    print(f"P0032_FULL_MOE_SCALAR {arguments.suite} {count}", flush=True)
    if not count:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
