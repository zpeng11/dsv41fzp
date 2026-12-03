#!/usr/bin/env python3
"""P0046 production layer.1 composition scalar acceptance.

Correct expectations come only from the reviewed upper-level
``ref/layer1_block`` entry at one private shape whose heads and head_dim remain
64/512.  Wrong-wiring expectations reuse the same reviewed Engram and SWA-Block
entries with exactly one seam changed; the executor's arithmetic is never the
expectation.  One cached reference run per position feeds the ordinary and
trace cases.

Entry points:
    python3 tests/block/test_layer1_block_scalar.py --exe <path> --suite parity
    python3 tests/block/test_layer1_block_scalar.py --exe <path> --suite contract
    python3 tests/block/test_layer1_block_scalar.py --exe <path> --suite certification
"""

import argparse
import dataclasses
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import engram_expected  # noqa: E402
import test_engram as engram_fixtures  # noqa: E402
import test_swa_block as block_fixtures  # noqa: E402
from ref import engram as engram_impl  # noqa: E402
from ref import layer1_block as impl  # noqa: E402

VERSION = "layer1-block-v1"
SHAPE = (32, 32, 64, 512, 64, 1)
FFN_SHAPE = (32, 9)
ENGRAM_TINY = engram_impl._Shape(4, 32, 3, 32, engram_impl._MODEL.t)
H = 4
D, QRANK, HEADS, HEAD_DIM, GROUPS, ORANK = SHAPE
INTERMEDIATE, EXPERTS = FFN_SHAPE
C, J = ENGRAM_TINY.c, ENGRAM_TINY.j
L = HEAD_DIM
PROFILES = {"p0": 0, "p1": 1, "p128": 128}
INCOMING = block_fixtures.INCOMING
INITIAL = block_fixtures.INITIAL
SHARED_BEGIN = 33 + 6 * EXPERTS
FIELDS = ("next_pre", "out", "current", "engram_residual", "seam_residual",
          "seam_pre")
WIDTHS = {"next_pre": 8, "out": 4, "current": 4, "engram_residual": 4,
          "seam_residual": 4, "seam_pre": 8}
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
EXE = None


def sections(values, image=False):
    residual, incoming, position, history, params = values
    engram = params.engram
    attention = params.block.attention
    ffn = params.block.ffn
    result = [
        tuple(residual), tuple(incoming), tuple(history),
        tuple(engram.rows.hash_ids), tuple(engram.rows.w_codes),
        tuple(engram.rows.scales), tuple(engram.wkv.w_codes),
        tuple(engram.wkv.scale_b), tuple(engram.q_weight_bf16),
        tuple(engram.k_weight_bf16),
        tuple(attention.hc_params.fn_bits),
        tuple(attention.hc_params.scale_bits),
        tuple(attention.hc_params.base_bits),
        tuple(attention.norm_weight_bf16),
        tuple(attention.wq_a.w_codes), tuple(attention.wq_a.scale_b),
        tuple(attention.wq_b.w_codes), tuple(attention.wq_b.scale_b),
        tuple(attention.wkv.w_codes), tuple(attention.wkv.scale_b),
        tuple(attention.q_norm_weight_bf16),
        tuple(attention.kv_norm_weight_bf16),
        tuple(attention.wo_a.weight_bf16),
        tuple(attention.wo_b.w_codes), tuple(attention.wo_b.scale_b),
        tuple(attention.sink_bits),
        tuple(ffn.hc_params.fn_bits), tuple(ffn.hc_params.scale_bits),
        tuple(ffn.hc_params.base_bits), tuple(ffn.norm_weight_bf16),
        tuple(ffn.gate.weight_bf16), tuple(ffn.bias_bits),
        tuple(ffn.bias_vl_bits or ()),
    ]
    for expert in ffn.experts:
        for matrix in (expert.w1, expert.w2, expert.w3):
            result.extend((tuple(matrix.w_packed), tuple(matrix.scale_b)))
    for matrix in (ffn.shared_w1, ffn.shared_w2, ffn.shared_w3):
        result.extend((tuple(matrix.w_codes), tuple(matrix.scale_b)))
    return tuple(result)


@lru_cache(maxsize=None)
def fixture(position, image=False):
    """Real small component materials joined by the public parameter type."""
    incoming = INITIAL if position == 0 else INCOMING
    engram_values = engram_fixtures.standard_args(ENGRAM_TINY)
    engram_params = engram_fixtures.params(engram_values)
    block_values = block_fixtures.fixture(
        position, SHAPE, FFN_SHAPE, incoming, image_token=image)
    params = impl.Layer1BlockParams(engram_params, block_values[4])
    values = (engram_values[0], block_values[1], block_values[2],
              block_values[3], params)
    return values, sections(values, image)


@lru_cache(maxsize=None)
def oracle(position, image=False):
    values, _ = fixture(position, image)
    return impl._evaluate(*values, observe=True, shape=SHAPE,
                          ffn_shape=FFN_SHAPE, engram_shape=ENGRAM_TINY)


def fields_of(trace):
    return {
        "next_pre": tuple(trace.output.next_pre_bits),
        "out": tuple(trace.output.output_bf16),
        "current": tuple(trace.output.current_kv_bf16),
        "engram_residual": tuple(trace.engram_residual_bf16),
        "seam_residual": tuple(trace.attention_residual_bf16),
        "seam_pre": tuple(trace.attention_pre_bits),
    }


def variant_fields(position, variant, image=False):
    values, _ = fixture(position, image)
    residual, incoming, position_value, history, params = values
    if variant == "bypass-engram":
        trace = impl.block._evaluate(
            residual, incoming, position_value, history, params.block,
            observe=True, shape=SHAPE, ffn_shape=FFN_SHAPE)
        return {
            "next_pre": tuple(trace.output.next_pre_bits),
            "out": tuple(trace.output.output_bf16),
            "current": tuple(trace.output.current_kv_bf16),
            "engram_residual": tuple(residual),
            "seam_residual": tuple(trace.attention_residual_bf16),
            "seam_pre": tuple(trace.attention_pre_bits),
        }
    if variant == "wrong-pre":
        engram = impl.engram._evaluate(
            residual, params.engram, shape=ENGRAM_TINY, observe=False)
        reversed_pre = tuple(incoming)[::-1]
        trace = impl.block._evaluate(
            engram, reversed_pre, position_value, history, params.block,
            observe=True, shape=SHAPE, ffn_shape=FFN_SHAPE)
        return {
            "next_pre": tuple(trace.output.next_pre_bits),
            "out": tuple(trace.output.output_bf16),
            "current": tuple(trace.output.current_kv_bf16),
            "engram_residual": tuple(engram),
            "seam_residual": tuple(trace.attention_residual_bf16),
            "seam_pre": tuple(trace.attention_pre_bits),
        }
    if variant == "reorder":
        first = impl.block._evaluate(
            residual, incoming, position_value, history, params.block,
            observe=False, shape=SHAPE, ffn_shape=FFN_SHAPE)
        engram = impl.engram._evaluate(
            first.output_bf16, params.engram, shape=ENGRAM_TINY, observe=False)
        final = impl.block._evaluate(
            engram, incoming, position_value, history, params.block,
            observe=True, shape=SHAPE, ffn_shape=FFN_SHAPE)
        return {
            "next_pre": tuple(final.output.next_pre_bits),
            "out": tuple(final.output.output_bf16),
            "current": tuple(final.output.current_kv_bf16),
            "engram_residual": tuple(engram),
            "seam_residual": tuple(final.attention_residual_bf16),
            "seam_pre": tuple(final.attention_pre_bits),
        }
    raise AssertionError(f"unknown variant {variant}")


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    profile: str
    trace: bool = True
    variant: str = "correct"
    engram_precision: int = 12288
    swa_precision: int = 12288
    image: bool = False
    mutations: tuple = ()

    def header(self):
        position = PROFILES[self.profile]
        return (f"{VERSION} op=evaluate profile={self.profile} "
                f"trace={int(self.trace)} variant={self.variant} "
                f"position={position} d={D} q={QRANK} a={HEADS} l={L} "
                f"g={GROUPS} o={ORANK} i={INTERMEDIATE} e={EXPERTS} "
                f"c={C} j={J} image={int(self.image)} "
                f"engram_precision={self.engram_precision} "
                f"swa_precision={self.swa_precision}")

    @lru_cache(maxsize=None)
    def line(self):
        _, base = fixture(PROFILES[self.profile], self.image)
        blocks = [list(section) for section in base]
        for index, mode, value in self.mutations:
            if mode == "short":
                blocks[index] = blocks[index][:-1]
            elif mode == "last":
                blocks[index][-1] = value
            elif mode == "set":
                blocks[index] = list(value)
            elif mode == "truncate":
                blocks[index] = blocks[index][:value]
            else:
                raise AssertionError(mode)
        return self.header() + " : " + " ; ".join(
            " ".join(f"{value:x}" for value in section) for section in blocks)


def expected_lengths(case):
    result = {"next_pre": H, "out": H * D, "current": L}
    if case.trace:
        result.update(engram_residual=H * D, seam_residual=H * D, seam_pre=H)
    return result


def parse(case, line):
    if line.startswith(f"{VERSION} err "):
        parts = line.split()
        if (len(parts) != 5 or parts[:2] != [VERSION, "err"]
                or parts[2] not in ERROR_KINDS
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
        width = WIDTHS[name]
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token)
               for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(token, 16) for token in tokens)
        if len(values) != lengths[name]:
            raise AssertionError(
                f"{case.name}: {name} length {len(values)} != {lengths[name]}")
        result[name] = values
    if set(result) != set(lengths):
        raise AssertionError(
            f"{case.name}: response fields differ {set(result) ^ set(lengths)}")
    return result


def execute(cases):
    lines = "".join(case.line() + "\n" for case in cases)
    try:
        process = subprocess.run([str(EXE)], input=lines, text=True,
                                 capture_output=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {EXE}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines_out = process.stdout.splitlines()
    if len(lines_out) != len(cases):
        raise AssertionError(
            f"expected {len(cases)} responses, got {len(lines_out)}")
    return [parse(case, line) for case, line in zip(cases, lines_out)]


_CASE_CACHE = {}


def run_cached(cases):
    missing = []
    for case in cases:
        if case not in _CASE_CACHE and case not in missing:
            missing.append(case)
    if missing:
        for case, response in zip(missing, execute(missing)):
            _CASE_CACHE[case] = response
    return [_CASE_CACHE[case] for case in cases]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response, wanted):
    test.assertNotIn("error", response, response)
    for field in ("next_pre", "out", "current"):
        compare(test, f"{case.name}.{field}", response[field], wanted[field])
    if case.trace:
        for field in ("engram_residual", "seam_residual", "seam_pre"):
            compare(test, f"{case.name}.{field}", response[field], wanted[field])


CORRECT_CASES = (
    Case("p0.ordinary", "p0", False),
    Case("p0.trace", "p0", True),
    Case("p1.trace", "p1", True),
    Case("p128.trace", "p128", True),
)

VARIANT_CASES = (
    Case("bypass-engram", "p1", True, "bypass-engram"),
    Case("wrong-pre", "p1", True, "wrong-pre"),
    Case("reorder", "p1", True, "reorder"),
)

@lru_cache(maxsize=None)
def external_cases():
    # The fixture biases put experts 0..5 ahead of 6..8 for top-6 routing, so
    # expert 8 is the routed-away payload checked by the joint preflight.
    unused = 33 + 6 * (EXPERTS - 1) + 3
    return (
        Case("short-residual", "p1", True, mutations=((0, "short", None),)),
        Case("short-incoming", "p1", True, mutations=((1, "short", None),)),
        Case("short-history", "p1", True, mutations=((2, "short", None),)),
        Case("short-engram-hash", "p1", True, mutations=((3, "short", None),)),
        Case("short-engram-codes", "p1", True, mutations=((4, "short", None),)),
        Case("short-engram-scales", "p1", True, mutations=((5, "short", None),)),
        Case("short-engram-wkv-codes", "p1", True,
             mutations=((6, "short", None),)),
        Case("short-engram-wkv-scales", "p1", True,
             mutations=((7, "short", None),)),
        Case("short-engram-q", "p1", True, mutations=((8, "short", None),)),
        Case("nonfinite-engram-q", "p1", True, mutations=((8, "last", 0x7FC1),)),
        Case("nonfinite-residual", "p1", True, mutations=((0, "last", 0x7F80),)),
        Case("short-attention-norm", "p1", True,
             mutations=((13, "short", None),)),
        Case("late-wo-b-code", "p1", True, mutations=((23, "last", 0x7F),)),
        Case("short-gate", "p1", True, mutations=((30, "short", None),)),
        Case("late-unselected-expert", "p1", True,
             mutations=((unused, "short", None),)),
        Case("late-unselected-expert-scale-ff", "p1", True,
             mutations=((unused, "last", 0xFF),)),
        Case("unused-vision-bias", "p1", True, image=False,
             mutations=((32, "last", 0x7FC00001),)),
        Case("short-shared", "p1", True,
             mutations=((SHARED_BEGIN + 5, "short", None),)),
        Case("image-token-rejected", "p1", True, image=True),
    )

RUNTIME_CASES = (
    Case("cert-engram", "p1", False, "cert-engram", engram_precision=0),
    Case("cert-engram-trace", "p1", True, "cert-engram", engram_precision=0),
    Case("cert-swa", "p1", False, "cert-swa", swa_precision=0),
    Case("cert-swa-trace", "p1", True, "cert-swa", swa_precision=0),
)


class ParityTests(unittest.TestCase):
    def test_ordinary_and_trace_match_the_upper_reference(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           fields_of(oracle(PROFILES[case.profile], case.image)))
        indexed = {case.name: response
                   for case, response in zip(CORRECT_CASES, responses)}
        self.assertEqual(indexed["p0.ordinary"]["out"],
                         indexed["p0.trace"]["out"])
        self.assertEqual(indexed["p0.ordinary"]["current"],
                         indexed["p0.trace"]["current"])
        self.assertEqual(indexed["p0.ordinary"]["next_pre"],
                         indexed["p0.trace"]["next_pre"])
        self.assertNotEqual(indexed["p1.trace"]["engram_residual"],
                            indexed["p1.trace"]["out"])
        self.assertNotEqual(indexed["p1.trace"]["seam_residual"],
                            indexed["p1.trace"]["out"])
        self.assertNotEqual(indexed["p1.trace"]["seam_pre"],
                            indexed["p1.trace"]["next_pre"])

    def test_positions_reach_the_composition(self):
        results = {}
        for profile in ("p1", "p128"):
            case = Case(profile + ".trace", profile, True)
            response = run_cached((case,))[0]
            wanted = fields_of(oracle(PROFILES[profile], False))
            check_case(self, case, response, wanted)
            results[profile] = response["current"]
        self.assertNotEqual(results["p1"], results["p128"])
        self.assertEqual(fixture(0)[0][3], ())
        self.assertEqual(fixture(0)[0][1], INITIAL)

    def test_wrong_wiring_completes_matches_its_seam_and_diverges(self):
        baseline_case = Case("p1.trace", "p1", True)
        baseline = run_cached((baseline_case,))[0]
        check_case(self, baseline_case, baseline,
                   fields_of(oracle(1, False)))
        responses = run_cached(VARIANT_CASES)
        for case, response in zip(VARIANT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           variant_fields(1, case.variant, False))
                self.assertNotEqual(
                    (response["next_pre"], response["out"], response["current"]),
                    (baseline["next_pre"], baseline["out"], baseline["current"]))
                if case.variant != "wrong-pre":
                    self.assertNotEqual(response["engram_residual"],
                                        baseline["engram_residual"])

    def test_reference_reuses_one_engram_stage(self):
        values, _ = fixture(1, True)
        expected_engram = engram_expected.expected_chain(
            tuple(values[0]), tuple(values[4].engram.rows.hash_ids),
            tuple(values[4].engram.rows.w_codes),
            tuple(values[4].engram.rows.scales), values[4].engram.wkv,
            tuple(values[4].engram.q_weight_bf16),
            tuple(values[4].engram.k_weight_bf16), shape=ENGRAM_TINY)["output_bf16"]
        self.assertEqual(tuple(oracle(1, False).engram_residual_bf16),
                         expected_engram)


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        cases = external_cases()
        responses = run_cached(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument",
                                 response)
                self.assertEqual(response.get("workspace"), 0, response)
                self.assertEqual(response.get("formal"), 0, response)

    def test_runtime_failures_do_not_deliver_formal_results(self):
        responses = run_cached(RUNTIME_CASES)
        for case, response in zip(RUNTIME_CASES, responses):
            with self.subTest(case=case.name):
                # A zero budget is a legal private budget: the executor must
                # surface the certification runtime_error, not a rejection.
                self.assertEqual(response.get("error"), "runtime_error", response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)
                self.assertNotIn("current", response)
                self.assertNotIn("next_pre", response)
                self.assertNotIn("engram_residual", response)
                self.assertNotIn("seam_residual", response)
                self.assertNotIn("seam_pre", response)


class CertificationTests(unittest.TestCase):
    """Fast directed suite: no oracle and no environment matrix."""

    def test_both_budget_enumerations_are_runtime_failures(self):
        responses = run_cached(RUNTIME_CASES)
        for case, response in zip(RUNTIME_CASES, responses):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "runtime_error", response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)
                self.assertNotIn("current", response)
                self.assertNotIn("next_pre", response)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
    "certification": (CertificationTests,),
}


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0046 production layer.1 composition scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    parser.add_argument("--case", action="append", default=[])
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    loader = unittest.TestLoader()
    classes = SUITES[arguments.suite]
    if arguments.case:
        tests = {f"{case.__name__}.{name}": case(name) for case in classes
                 for name in loader.getTestCaseNames(case)}
        if any(name not in tests for name in arguments.case):
            parser.error("--case must name a test in the selected suite")
        suite = unittest.TestSuite(tests[name] for name in dict.fromkeys(arguments.case))
    else:
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(case) for case in classes)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun else 1


if __name__ == "__main__":
    sys.exit(main())
