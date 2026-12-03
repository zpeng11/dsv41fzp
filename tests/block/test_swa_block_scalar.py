#!/usr/bin/env python3
"""P0044 production SWA Block scalar acceptance through the versioned executor.

Correct expectations come only from the reviewed upper-level ``ref/swa_block``
entry at one private shape whose heads and head_dim remain 64/512. Wrong-wiring
expectations reuse the same reviewed sublayer entries with exactly one seam
changed; the executor's own arithmetic is never the expectation. One cached
reference run per position feeds the ordinary and trace cases.

Entry points:
    python3 tests/block/test_swa_block_scalar.py --exe <path> --suite parity
    python3 tests/block/test_swa_block_scalar.py --exe <path> --suite contract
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

import test_ffn as ffn_fixtures  # noqa: E402
import test_swa_sublayer as sublayer_fixtures  # noqa: E402
from ref import ffn as ffn_ref  # noqa: E402
from ref import mhc as mhc_ref  # noqa: E402
from ref import swa_block as impl  # noqa: E402

EXE = None
VERSION = "swa-block-v1"
SHAPE = (32, 32, 64, 512, 64, 1)
FFN_SHAPE = (32, 9)
H = 4
D, QRANK, HEADS, HEAD_DIM, GROUPS, ORANK = SHAPE
INTERMEDIATE, EXPERTS = FFN_SHAPE
L = HEAD_DIM
WINDOW = 128
PROFILES = {"p0": 0, "p1": 1, "p65": 65, "p127": 127, "p128": 128}
INCOMING = sublayer_fixtures.INCOMING
INITIAL = sublayer_fixtures.INITIAL
ROWS = 2 * H + H * H
SHARED_BEGIN = 26 + 6 * EXPERTS
LAST_EXPERT_W2_SCALE = 26 + 6 * (EXPERTS - 1) + 3
FIELDS = ("next_pre", "out", "current", "seam_residual", "seam_pre")
WIDTHS = {"next_pre": 8, "out": 4, "current": 4, "seam_residual": 4,
          "seam_pre": 8}
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
WRONG_VARIANTS = ("wrong-block-residual", "wrong-block-pre", "skip-residual",
                  "double-residual", "wrong-returnpre", "wrong-kv")


def sequence(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)] for index in range(length))


def sections(values, image=True):
    residual, incoming, position, history, params = values
    attention = params.attention
    ffn = params.ffn
    result = [
        tuple(residual), tuple(incoming), tuple(history),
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
def fixture(position, image=True):
    """Real small components at the fixed 64-head/512-channel private shape."""
    incoming = INITIAL if position == 0 else INCOMING
    (
        residual, pre, position, history, hc, norm, wq_a, q_norm, wq_b, wkv,
        kv_norm, wo_a, wo_b, sink,
    ) = sublayer_fixtures.standard_args(position, SHAPE, incoming)
    ffn_args, ffn_kwargs = ffn_fixtures.fixture()
    (_r, _p, ffn_hc, ffn_norm, gate, bias, experts, shared_w1, shared_w2,
     shared_w3) = ffn_args
    attention = impl.SwaBlockAttentionParams(
        hc_params=hc,
        norm_weight_bf16=norm,
        wq_a=wq_a,
        q_norm_weight_bf16=q_norm,
        wq_b=wq_b,
        wkv=wkv,
        kv_norm_weight_bf16=kv_norm,
        wo_a=wo_a,
        wo_b=wo_b,
        sink_bits=sink,
    )
    ffn = impl.SwaBlockFfnParams(
        hc_params=ffn_hc,
        norm_weight_bf16=ffn_norm,
        gate=gate,
        bias_bits=bias,
        experts=experts,
        shared_w1=shared_w1,
        shared_w2=shared_w2,
        shared_w3=shared_w3,
        image_token=image,
        bias_vl_bits=ffn_kwargs["bias_vl_bits"],
    )
    values = (residual, pre, position, history,
              impl.SwaBlockParams(attention=attention, ffn=ffn))
    return values, sections(values, image)


@lru_cache(maxsize=None)
def oracle(position, image=True):
    values, _ = fixture(position, image)
    return impl._evaluate(*values, observe=True, shape=SHAPE,
                          ffn_shape=FFN_SHAPE)


def fields_of(trace):
    return {
        "next_pre": tuple(trace.output.next_pre_bits),
        "out": tuple(trace.output.output_bf16),
        "current": tuple(trace.output.current_kv_bf16),
        "seam_residual": tuple(trace.attention_residual_bf16),
        "seam_pre": tuple(trace.attention_pre_bits),
    }


def run_ffn(residual, incoming, params):
    """Use the reviewed upper FFN entry on an explicitly controlled seam."""
    ffn = params.ffn
    return ffn_ref.trace_ffn(
        residual, incoming, ffn.hc_params, ffn.norm_weight_bf16, ffn.gate,
        ffn.bias_bits, ffn.experts, ffn.shared_w1, ffn.shared_w2,
        ffn.shared_w3, image_token=ffn.image_token,
        bias_vl_bits=ffn.bias_vl_bits)


@lru_cache(maxsize=None)
def variant_fields(position, variant, image=True):
    values, _ = fixture(position, image)
    correct = fields_of(oracle(position, image))
    if variant == "wrong-block-residual":
        result = run_ffn(values[0], correct["seam_pre"], values[4])
        return {"next_pre": tuple(result.output.next_pre_bits),
                "out": tuple(result.output.output_bf16),
                "current": correct["current"],
                "seam_residual": correct["seam_residual"],
                "seam_pre": correct["seam_pre"]}
    if variant == "wrong-block-pre":
        result = run_ffn(correct["seam_residual"], values[1], values[4])
        return {"next_pre": tuple(result.output.next_pre_bits),
                "out": tuple(result.output.output_bf16),
                "current": correct["current"],
                "seam_residual": correct["seam_residual"],
                "seam_pre": correct["seam_pre"]}
    if variant in ("skip-residual", "double-residual"):
        result = run_ffn(correct["seam_residual"], correct["seam_pre"],
                         values[4])
        if variant == "skip-residual":
            out = mhc_ref.hc_post(result.moe_bf16, (0,) * (H * D),
                                  result.post_bits, result.comb_bits)
        else:
            doubled = tuple(
                mhc_ref._multiply(bits, 0x40000000, "duplicate residual comb")
                for bits in result.comb_bits)
            out = mhc_ref.hc_post(result.moe_bf16, correct["seam_residual"],
                                  result.post_bits, doubled)
        return {"next_pre": tuple(result.output.next_pre_bits),
                "out": tuple(out),
                "current": correct["current"],
                "seam_residual": correct["seam_residual"],
                "seam_pre": correct["seam_pre"]}
    if variant == "wrong-returnpre":
        return dict(correct, next_pre=correct["seam_pre"])
    if variant == "wrong-kv":
        return dict(correct, current=tuple(values[3][:L]))
    raise AssertionError(f"unknown variant {variant}")


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    profile: str
    trace: bool = True
    variant: str = "correct"
    precision: int = 12288
    image: bool = True
    mutations: tuple = ()

    def header(self):
        position = PROFILES[self.profile]
        return (f"{VERSION} op=evaluate profile={self.profile} "
                f"trace={int(self.trace)} variant={self.variant} "
                f"position={position} d={D} q={QRANK} a={HEADS} l={L} "
                f"g={GROUPS} o={ORANK} i={INTERMEDIATE} e={EXPERTS} "
                f"image={int(self.image)} vl=1 precision={self.precision}")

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
        result.update(seam_residual=H * D, seam_pre=H)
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
        for field in ("seam_residual", "seam_pre"):
            compare(test, f"{case.name}.{field}", response[field], wanted[field])


CORRECT_CASES = (
    Case("p0.ordinary", "p0", False),
    Case("p0.trace", "p0", True),
    Case("p1.trace", "p1", True),
    Case("p65.trace", "p65", True),
    Case("p127.trace", "p127", True),
    Case("p128.trace", "p128", True),
)

VARIANT_CASES = (
    Case("wrong-block-residual", "p1", True, "wrong-block-residual"),
    Case("wrong-block-pre", "p1", True, "wrong-block-pre"),
    Case("skip-residual", "p1", True, "skip-residual"),
    Case("double-residual", "p1", True, "double-residual"),
    Case("wrong-returnpre", "p1", True, "wrong-returnpre"),
    Case("wrong-kv", "p1", True, "wrong-kv"),
)

EXTERNAL_CASES = (
    Case("short-residual", "p1", True, mutations=((0, "short", None),)),
    Case("short-attention-norm", "p1", True, mutations=((6, "short", None),)),
    Case("late-wo-b-code", "p1", True, mutations=((16, "last", 0x7F),)),
    Case("late-wo-b-scale", "p1", True, mutations=((17, "last", 0xFF),)),
    Case("short-ffn-norm", "p1", True, mutations=((22, "short", None),)),
    Case("short-gate", "p1", True, mutations=((23, "short", None),)),
    Case("short-bias", "p1", True, mutations=((24, "short", None),)),
    Case("late-unselected-expert", "p1", True,
         mutations=((LAST_EXPERT_W2_SCALE, "short", None),)),
    Case("unused-vision-bias", "p1", True, image=False,
         mutations=((25, "last", 0x7FC00001),)),
    Case("short-shared", "p1", True,
         mutations=((SHARED_BEGIN + 5, "short", None),)),
)

RUNTIME_CASES = (
    Case("runtime-mhc", "p1", False, "runtime-mhc"),
    Case("runtime-mhc-trace", "p1", True, "runtime-mhc"),
    Case("cert-exhaust", "p1", False, "cert-exhaust", precision=0),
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
        self.assertNotEqual(indexed["p1.trace"]["seam_residual"],
                            indexed["p1.trace"]["out"])
        self.assertNotEqual(indexed["p1.trace"]["seam_pre"],
                            indexed["p1.trace"]["next_pre"])

    def test_positions_reach_the_composition(self):
        results = {}
        for profile in ("p1", "p65", "p127", "p128"):
            case = Case(profile + ".trace", profile, True)
            response = run_cached((case,))[0]
            wanted = fields_of(oracle(PROFILES[profile], True))
            check_case(self, case, response, wanted)
            results[profile] = response["current"]
        self.assertEqual(len(set(results.values())), len(results))
        self.assertEqual(fixture(0)[0][3], ())
        self.assertEqual(fixture(0)[0][1], INITIAL)

    def test_wrong_wiring_completes_matches_its_seam_and_diverges(self):
        baseline_case = Case("p1.trace", "p1", True)
        baseline = run_cached((baseline_case,))[0]
        check_case(self, baseline_case, baseline,
                   fields_of(oracle(1, True)))
        responses = run_cached(VARIANT_CASES)
        for case, response in zip(VARIANT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           variant_fields(1, case.variant, True))
                self.assertNotEqual(
                    (response["next_pre"], response["out"], response["current"]),
                    (baseline["next_pre"], baseline["out"], baseline["current"]))


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        responses = run_cached(EXTERNAL_CASES)
        for case, response in zip(EXTERNAL_CASES, responses):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument",
                                 response)
                self.assertEqual(response.get("workspace"), 0, response)
                self.assertEqual(response.get("formal"), 0, response)

    def test_runtime_failures_do_not_deliver_formal_results(self):
        responses = run_cached(RUNTIME_CASES)
        for case, response in zip(RUNTIME_CASES, responses):
            with self.subTest(case=case.name):
                self.assertIn(response.get("error"), ERROR_KINDS, response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)
                self.assertNotIn("current", response)
                self.assertNotIn("next_pre", response)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
}


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0044 production SWA Block scalar acceptance")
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
