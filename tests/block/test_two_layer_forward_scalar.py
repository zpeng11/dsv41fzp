#!/usr/bin/env python3
"""P0047 production layer.0 -> layer.1 composition scalar acceptance.

Correct expectations come only from the reviewed ``ref/two_layer_forward``
entry at the production tiny shape (fixed 64 heads / 512 head_dim).  Wrong
wiring is assembled by the executor from the accepted single-layer entries and
compared with the same accepted entries composed on its own wrong seam; the
executor's arithmetic is never the expectation.  One cached reference run per
position feeds the ordinary and trace cases.

Entry points:
    python3 tests/block/test_two_layer_forward_scalar.py --exe <path> \
        --suite parity
    python3 tests/block/test_two_layer_forward_scalar.py --exe <path> \
        --suite contract
    python3 tests/block/test_two_layer_forward_scalar.py --exe <path> \
        --suite certification
"""

import argparse
import dataclasses
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import test_engram as engram_fixtures  # noqa: E402
import test_swa_block as block_fixtures  # noqa: E402
import test_two_layer_forward as reference_fixtures  # noqa: E402
from ref import engram as engram_impl  # noqa: E402
from ref import layer1_block as layer1_impl  # noqa: E402
from ref import router as router_impl  # noqa: E402
from ref import swa_block as swa_impl  # noqa: E402
from ref import two_layer_forward as impl  # noqa: E402

VERSION = "two-layer-forward-v1"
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
FIELDS = ("next_pre", "out", "layer0_current", "layer1_current",
          "seam_residual", "seam_pre")
WIDTHS = {"next_pre": 8, "out": 4, "layer0_current": 4, "layer1_current": 4,
          "seam_residual": 4, "seam_pre": 8}
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
EXE = None

BLOCK_FIELDS = (
    "attn_fn", "attn_scale", "attn_base", "attn_norm",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "q_norm", "kv_norm", "wo_a",
    "wo_b_codes", "wo_b_scales", "sink",
    "ffn_fn", "ffn_scale", "ffn_base", "ffn_norm", "gate", "bias",
    "bias_vl",
) + tuple(
    f"expert{expert}_{matrix}_{kind}"
    for expert in range(EXPERTS)
    for matrix in ("w1", "w2", "w3")
    for kind in ("packed", "scale")
) + ("shared_w1_codes", "shared_w1_scales", "shared_w2_codes",
     "shared_w2_scales", "shared_w3_codes", "shared_w3_scales")
ENGRAM_FIELDS = ("hash", "row_codes", "row_scales", "wkv_codes",
                 "wkv_scales", "q", "k")


def section_names():
    names = ["residual", "incoming", "layer0_history", "layer1_history"]
    names += ["l0_" + field for field in BLOCK_FIELDS]
    names += ["l1_engram_" + field for field in ENGRAM_FIELDS]
    names += ["l1_" + field for field in BLOCK_FIELDS]
    return tuple(names)


INDEX = {name: index for index, name in enumerate(section_names())}


def block_sections(params):
    attention = params.attention
    ffn = params.ffn
    result = [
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


def engram_sections(params):
    return (tuple(params.rows.hash_ids), tuple(params.rows.w_codes),
            tuple(params.rows.scales), tuple(params.wkv.w_codes),
            tuple(params.wkv.scale_b), tuple(params.q_weight_bf16),
            tuple(params.k_weight_bf16))


def sections(values):
    residual, incoming, _position, layer0_history, layer1_history, params = \
        values
    return ((tuple(residual), tuple(incoming), tuple(layer0_history),
             tuple(layer1_history))
            + block_sections(params.layer0)
            + engram_sections(params.layer1.engram)
            + block_sections(params.layer1.block))


@lru_cache(maxsize=None)
def fixture(position, image=False):
    """Production tiny materials with distinguishable layer parameters."""
    incoming = INITIAL if position == 0 else INCOMING
    residual, pre, position_value, layer0_history, block = \
        block_fixtures.fixture(position, SHAPE, FFN_SHAPE, incoming,
                               image_token=image)
    engram_values = engram_fixtures.standard_args(ENGRAM_TINY)
    engram_params = engram_fixtures.params(engram_values)
    layer1 = layer1_impl.Layer1BlockParams(engram_params, block)
    layer0 = reference_fixtures._reverse_block(
        block, reference_fixtures._reverse)
    params = impl.TwoLayerForwardParams(layer0, layer1)
    layer1_history = reference_fixtures.history_variant(position_value, HEAD_DIM)
    return (residual, pre, position_value, layer0_history, layer1_history,
            params)


_ROUTE_TRACE = {}


@lru_cache(maxsize=None)
def oracle(position):
    """Compute the one reference trace per position and capture its routing."""
    values = fixture(position)
    records = []
    real = router_impl._evaluate

    def capture(*arguments, **options):
        result = real(*arguments, **options)
        records.append(tuple(result.indices) if options.get("observe")
                       else tuple(result[0]))
        return result

    with patch.object(router_impl, "_evaluate", side_effect=capture):
        trace = impl._evaluate(*values, observe=True, shape=SHAPE,
                               ffn_shape=FFN_SHAPE,
                               engram_shape=ENGRAM_TINY)
    _ROUTE_TRACE[position] = tuple(records)
    return trace


def fields_of(trace):
    output = trace.output
    return {
        "next_pre": tuple(output.next_pre_bits),
        "out": tuple(output.output_bf16),
        "layer0_current": tuple(output.layer0_current_kv_bf16),
        "layer1_current": tuple(output.layer1_current_kv_bf16),
        "seam_residual": tuple(trace.layer0_residual_bf16),
        "seam_pre": tuple(trace.layer0_next_pre_bits),
    }


def variant_fields(position, variant):
    residual, incoming, position_value, layer0_history, layer1_history, params = \
        fixture(position)
    if variant == "layer-identity":
        first = swa_impl._evaluate(
            residual, incoming, position_value, layer0_history,
            params.layer1.block, observe=False, shape=SHAPE,
            ffn_shape=FFN_SHAPE)
        layer1_params = layer1_impl.Layer1BlockParams(
            params.layer1.engram, params.layer0)
    else:
        first = swa_impl._evaluate(
            residual, incoming, position_value, layer0_history,
            params.layer0, observe=False, shape=SHAPE,
            ffn_shape=FFN_SHAPE)
        layer1_params = params.layer1

    layer1_residual = first.output_bf16
    layer1_pre = first.next_pre_bits
    history = layer1_history
    if variant == "residual-reset":
        layer1_residual = residual
    elif variant == "pre-reset":
        layer1_pre = incoming
    elif variant == "history-crossed":
        history = layer0_history
    last = layer1_impl._evaluate(
        layer1_residual, layer1_pre, position_value, history, layer1_params,
        observe=False, shape=SHAPE, ffn_shape=FFN_SHAPE,
        engram_shape=ENGRAM_TINY)
    return {
        "next_pre": tuple(last.next_pre_bits),
        "out": tuple(last.output_bf16),
        "layer0_current": tuple(first.current_kv_bf16),
        "layer1_current": tuple(last.current_kv_bf16),
        "seam_residual": tuple(first.output_bf16),
        "seam_pre": tuple(first.next_pre_bits),
    }


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    profile: str
    trace: bool = True
    variant: str = "correct"
    layer0_swa_precision: int = 12288
    engram_precision: int = 12288
    layer1_swa_precision: int = 12288
    image: bool = False
    mutations: tuple = ()
    overrides: tuple = ()

    def header(self):
        values = {
            "profile": self.profile,
            "trace": int(self.trace),
            "variant": self.variant,
            "position": PROFILES[self.profile],
            "d": D, "q": QRANK, "a": HEADS, "l": L, "g": GROUPS, "o": ORANK,
            "i": INTERMEDIATE, "e": EXPERTS, "c": C, "j": J,
            "image": int(self.image),
            "layer0_swa_precision": self.layer0_swa_precision,
            "engram_precision": self.engram_precision,
            "layer1_swa_precision": self.layer1_swa_precision,
        }
        values.update(dict(self.overrides))
        return VERSION + " op=evaluate " + " ".join(
            f"{name}={value}" for name, value in values.items())

    @lru_cache(maxsize=None)
    def line(self):
        base = sections(fixture(PROFILES[self.profile]))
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
    result = {"next_pre": H, "out": H * D, "layer0_current": L,
              "layer1_current": L}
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
    for field in ("next_pre", "out", "layer0_current", "layer1_current"):
        compare(test, f"{case.name}.{field}", response[field], wanted[field])
    if case.trace:
        for field in ("seam_residual", "seam_pre"):
            compare(test, f"{case.name}.{field}", response[field], wanted[field])


CORRECT_CASES = (
    Case("p0.ordinary", "p0", False),
    Case("p0.trace", "p0", True),
    Case("p1.trace", "p1", True),
    Case("p128.trace", "p128", True),
)

VARIANT_CASES = (
    Case("residual-reset", "p1", True, "residual-reset"),
    Case("pre-reset", "p1", True, "pre-reset"),
    Case("history-crossed", "p1", True, "history-crossed"),
    Case("layer-identity", "p1", True, "layer-identity"),
)

RUNTIME_CASES = (
    Case("cert-layer0-swa", "p1", True, "cert-layer0-swa",
         layer0_swa_precision=0),
    Case("cert-layer0-swa-ordinary", "p1", False, "cert-layer0-swa",
         layer0_swa_precision=0),
    Case("cert-engram", "p1", True, "cert-engram", engram_precision=0),
    Case("cert-layer1-swa", "p1", True, "cert-layer1-swa",
         layer1_swa_precision=0),
)


@lru_cache(maxsize=None)
def external_cases():
    # Layer.0 is the reversed Block: reversing bias and expert order leaves its
    # first three experts with the low bias and the last six high, so expert 0
    # is routed away there while layer.1 (original order) routes away expert 8.
    # The parity route trace asserts both indices are truly unselected.
    unused_layer0 = "expert0_w2_scale"
    unused_layer1 = "expert8_w2_scale"
    return (
        Case("short-residual", "p1", True,
             mutations=((INDEX["residual"], "short", None),)),
        Case("short-incoming", "p1", True,
             mutations=((INDEX["incoming"], "short", None),)),
        Case("short-layer0-history", "p1", True,
             mutations=((INDEX["layer0_history"], "short", None),)),
        Case("short-layer1-history", "p1", True,
             mutations=((INDEX["layer1_history"], "short", None),)),
        Case("nonfinite-residual", "p1", True,
             mutations=((INDEX["residual"], "last", 0x7F80),)),
        Case("short-layer0-attention-norm", "p1", True,
             mutations=((INDEX["l0_attn_norm"], "short", None),)),
        Case("late-layer0-wo-b-code", "p1", True,
             mutations=((INDEX["l0_wo_b_codes"], "last", 0x7F),)),
        Case("short-layer0-gate", "p1", True,
             mutations=((INDEX["l0_gate"], "short", None),)),
        Case("late-layer0-unselected-expert", "p1", True,
             mutations=((INDEX["l0_" + unused_layer0], "short", None),)),
        Case("late-layer0-unused-vision-bias", "p1", True,
             mutations=((INDEX["l0_bias_vl"], "last", 0x7FC00001),)),
        Case("short-layer0-shared", "p1", True,
             mutations=((INDEX["l0_shared_w2_codes"], "short", None),)),
        Case("short-engram-hash", "p1", True,
             mutations=((INDEX["l1_engram_hash"], "short", None),)),
        Case("short-engram-codes", "p1", True,
             mutations=((INDEX["l1_engram_row_codes"], "short", None),)),
        Case("short-engram-scales", "p1", True,
             mutations=((INDEX["l1_engram_row_scales"], "short", None),)),
        Case("short-engram-wkv-codes", "p1", True,
             mutations=((INDEX["l1_engram_wkv_codes"], "short", None),)),
        Case("nonfinite-engram-q", "p1", True,
             mutations=((INDEX["l1_engram_q"], "last", 0x7FC1),)),
        Case("short-layer1-attention-norm", "p1", True,
             mutations=((INDEX["l1_attn_norm"], "short", None),)),
        Case("late-layer1-wo-b-code", "p1", True,
             mutations=((INDEX["l1_wo_b_codes"], "last", 0x7F),)),
        Case("short-layer1-gate", "p1", True,
             mutations=((INDEX["l1_gate"], "short", None),)),
        Case("late-layer1-unselected-expert", "p1", True,
             mutations=((INDEX["l1_" + unused_layer1], "short", None),)),
        Case("late-layer1-unused-vision-bias", "p1", True,
             mutations=((INDEX["l1_bias_vl"], "last", 0x7FC00001),)),
        Case("short-layer1-shared", "p1", True,
             mutations=((INDEX["l1_shared_w2_codes"], "short", None),)),
        Case("metadata-q-mismatch", "p1", True, overrides=(("q", 16),)),
        Case("metadata-o-mismatch", "p1", True, overrides=(("o", 2),)),
        Case("metadata-position-limit", "p1", True,
             overrides=(("position", 1 << 20),)),
        Case("image-token-rejected", "p1", True, image=True),
    )


class ParityTests(unittest.TestCase):
    def test_ordinary_and_trace_match_reference_and_both_seams(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           fields_of(oracle(PROFILES[case.profile])))
        indexed = {case.name: response
                   for case, response in zip(CORRECT_CASES, responses)}
        for field in ("out", "next_pre", "layer0_current", "layer1_current"):
            self.assertEqual(indexed["p0.ordinary"][field],
                             indexed["p0.trace"][field])
        self.assertNotEqual(indexed["p1.trace"]["seam_residual"],
                            indexed["p1.trace"]["out"])
        self.assertNotEqual(indexed["p1.trace"]["seam_pre"],
                            indexed["p1.trace"]["next_pre"])
        self.assertNotEqual(indexed["p1.trace"]["layer0_current"],
                            indexed["p1.trace"]["layer1_current"])

    def test_positions_reach_the_composition(self):
        results = {}
        for profile in ("p1", "p128"):
            case = Case(profile + ".trace", profile, True)
            response = run_cached((case,))[0]
            check_case(self, case, response,
                       fields_of(oracle(PROFILES[profile])))
            results[profile] = response["layer1_current"]
        self.assertNotEqual(results["p1"], results["p128"])
        values = fixture(0)
        self.assertEqual(values[3], ())
        self.assertEqual(values[4], ())
        self.assertEqual(tuple(values[1]), INITIAL)

    def test_wrong_wiring_completes_matches_its_seam_and_diverges(self):
        baseline_case = Case("p1.trace", "p1", True)
        baseline = run_cached((baseline_case,))[0]
        check_case(self, baseline_case, baseline,
                   fields_of(oracle(1)))
        responses = run_cached(VARIANT_CASES)
        for case, response in zip(VARIANT_CASES, responses):
            with self.subTest(case=case.name):
                wanted = variant_fields(1, case.variant)
                check_case(self, case, response, wanted)
                self.assertNotEqual(
                    (response["next_pre"], response["out"],
                     response["layer1_current"]),
                    (baseline["next_pre"], baseline["out"],
                     baseline["layer1_current"]))
                self.assertEqual(response["seam_residual"],
                                 wanted["seam_residual"])
                self.assertEqual(response["seam_pre"], wanted["seam_pre"])
                if case.variant != "layer-identity":
                    self.assertEqual(response["seam_residual"],
                                     baseline["seam_residual"])
                    self.assertEqual(response["seam_pre"],
                                     baseline["seam_pre"])

    def test_reference_uses_the_actual_layer0_handoff(self):
        # Reuse the one cached reference run; do not replay either accepted
        # single-layer reference. The routing trace captured during that same
        # run proves which expert each layer actually routes away.
        values = fixture(1)
        residual, incoming, _position, layer0_history, layer1_history, _ = \
            values
        traced = oracle(1)
        self.assertIs(traced, oracle(1))
        seam_residual = tuple(traced.layer0_residual_bf16)
        seam_pre = tuple(traced.layer0_next_pre_bits)
        self.assertEqual(len(seam_residual), H * D)
        self.assertEqual(len(seam_pre), H)
        self.assertNotEqual(seam_residual, tuple(residual))
        self.assertNotEqual(seam_pre, tuple(incoming))
        self.assertNotEqual(tuple(traced.output.output_bf16), seam_residual)
        self.assertNotEqual(tuple(traced.output.next_pre_bits), seam_pre)
        self.assertNotEqual(layer0_history, layer1_history)
        selected = _ROUTE_TRACE[1]
        self.assertEqual(len(selected), 2)
        layer0_selected, layer1_selected = selected
        self.assertEqual(len(layer0_selected), 6)
        self.assertEqual(len(layer1_selected), 6)
        self.assertNotIn(0, layer0_selected)
        self.assertIn(8, layer0_selected)
        self.assertNotIn(8, layer1_selected)
        self.assertIn(0, layer1_selected)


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
                for field in FIELDS:
                    self.assertNotIn(field, response)


class CertificationTests(unittest.TestCase):
    """Fast directed suite: no oracle and no environment matrix."""

    def test_both_layer_and_engram_budgets_are_runtime_failures(self):
        responses = run_cached(RUNTIME_CASES)
        for case, response in zip(RUNTIME_CASES, responses):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "runtime_error", response)
                self.assertEqual(response.get("formal"), 0, response)
                for field in FIELDS:
                    self.assertNotIn(field, response)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
    "certification": (CertificationTests,),
}


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0047 production two-layer forwarding scalar acceptance")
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
