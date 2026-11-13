#!/usr/bin/env python3
"""P0065 production ratio-1 Full Block scalar acceptance.

Correct expectations come only from the reviewed upper-level
``ref/ratio1_block`` entry, evaluated once with trace per material and shared by
the ordinary and trace responses.  The executor's own arithmetic is never the
expectation.  The five-step chain drives the executor with its own previous
response state.

Entry points:
    python3 tests/block/test_ratio1_block_scalar.py --exe <path> --suite parity
    python3 tests/block/test_ratio1_block_scalar.py --exe <path> --suite contract
"""

import argparse
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_block_scalar_numeric as numeric  # noqa: E402

Case = numeric.Case
TOPK = numeric.TOPK

EXE = None

WRONG_CASES = (
    "wrong-block-residual", "wrong-block-pre", "skip-ffn",
    "wrong-returnpre", "wrong-kv",
)

EXTERNAL_VARIANTS = (
    "bad-position", "bad-state-position", "bad-residual", "bad-incoming",
    "bad-hc-fn", "bad-hc-scale", "bad-hc-base", "bad-norm", "bad-history",
    "bad-main-scale", "bad-index-scale", "bad-sink", "bad-weight",
    "bad-kv-weight", "bad-ffn-norm", "bad-ffn-gate", "bad-ffn-bias",
    "bad-ffn-expert", "bad-ffn-shared", "short-state-main",
    "short-state-swa", "short-residual", "short-current", "short-selected",
    "short-blocks", "short-collapsed", "short-normalized", "short-norm",
    "short-hc-fn", "short-ffn-norm", "short-ffn-gate", "short-ffn-bias",
    "short-ffn-expert", "short-ffn-shared", "short-seam-residual",
    "short-seam-pre", "bad-capacity",
)

RUNTIME_VARIANTS = (
    ("runtime-mhc", False, tuple(numeric.ERROR_KINDS)),
    ("late-ffn-failure", False, tuple(numeric.ERROR_KINDS)),
    ("cert-exhaust", False, ("runtime_error", "invalid_argument")),
)


def _material(position=3, **options):
    return numeric.material(position=position, **options)


def _case(name, material, *, trace, variant="correct", expected_error=None,
          external=True, note=""):
    return Case(name, material, trace=trace, variant=variant,
                expected_error=expected_error, external=external, note=note)


def _pair(prefix, material, **options):
    return (_case(f"{prefix}-ordinary", material, trace=False, **options),
            _case(f"{prefix}-trace", material, trace=True, **options))


def execute(cases):
    """Run one case or a batch through the executor and parse each line."""
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    request = "".join(case.line() + "\n" for case in batch)
    try:
        process = subprocess.run([str(EXE)], input=request, text=True,
                                 capture_output=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {EXE}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(batch):
        raise AssertionError(
            f"expected {len(batch)} responses, got {len(lines)}")
    responses = [numeric.parse(case, line) for case, line in zip(batch, lines)]
    return responses[0] if single else responses


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response, wanted=None):
    """Compare one response with the reviewed upper reference."""
    if wanted is None:
        wanted = numeric.expected_case(case)
    if "error" in wanted:
        expected_kind = wanted["error"]
        allowed = (expected_kind if isinstance(expected_kind, tuple)
                   else (expected_kind,))
        test.assertIn(response.get("error"), allowed, response)
        test.assertNotIn("residual", response)
        test.assertNotIn("current_kv", response)
        test.assertNotIn("seam_residual", response)
        for name in ("state_changed", "formal_changed", "trace_changed"):
            test.assertEqual(response.get(name), 0, (case.name, name, response))
        expected_workspace = wanted["workspace_changed"]
        if expected_workspace is not None:
            test.assertEqual(response.get("workspace_changed"),
                             expected_workspace, (case.name, response))
        return
    test.assertNotIn("error", response, response)
    self_readonly = response.get("readonly_changed")
    test.assertEqual(self_readonly, 0, (case.name, response))
    test.assertEqual(response.get("tail_intact"), 1, (case.name, response))
    test.assertEqual(response.get("mxcsr_changed"), 0, (case.name, response))
    for name in numeric.STATE_FIELDS:
        if name == "state_position":
            test.assertEqual(response[name], wanted[name],
                             f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    for name in numeric.OUTPUT_FIELDS:
        if name in ("pool_position", "pool_visible"):
            test.assertEqual(response[name], wanted[name],
                             f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    if case.trace:
        for name in numeric.TRACE_FIELDS:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])


def _fixed_pairs():
    cases = []
    for position in (0, 1, 2, 3):
        cases.extend(_pair(f"private-p{position}",
                           _material(position=position)))
    return tuple(cases)


class ParityTests(unittest.TestCase):
    def test_fixed_positions_ordinary_and_trace_match_upper_reference(self):
        cases = _fixed_pairs()
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        indexed = {case.name: response
                   for case, response in zip(cases, responses)}
        for position in (0, 1, 2, 3):
            ordinary = indexed[f"private-p{position}-ordinary"]
            traced = indexed[f"private-p{position}-trace"]
            for name in numeric.OUTPUT_FIELDS:
                self.assertEqual(ordinary[name], traced[name], name)
            self.assertNotEqual(traced["seam_residual"], traced["residual"])
            self.assertNotEqual(traced["seam_pre"], traced["next_pre"])

    def test_continuous_chain_feeds_back_executor_state(self):
        wire_state = numeric.empty_state()
        reference_state = numeric.empty_state()
        for position in range(5):
            wire_material = numeric.material_from_state(wire_state, position)
            reference_material = numeric.material_from_state(
                reference_state, position)
            case = _case(f"chain-p{position}", wire_material, trace=True)
            wanted = numeric.expected_case(
                _case(f"chain-ref-p{position}", reference_material,
                      trace=True))
            response = execute(case)
            check_case(self, case, response, wanted)
            self.assertEqual(response["state_position"], position + 1)
            wire_state = numeric.state_from_response(response)
            reference_state = numeric.state_from_response(wanted)

    def test_window_boundaries_reach_the_composition(self):
        cases = tuple(
            _case(f"window-p{position}", _material(position=position),
                  trace=True)
            for position in (126, 127, 129))
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertEqual(len({response["swa"] for response in responses}), 3)

    def test_n513_selection_reaches_the_cap(self):
        case = _case("selection-p512", _material(position=512), trace=True)
        response = execute((case,))[0]
        check_case(self, case, response)
        self.assertEqual(len(response["selected"]), min(TOPK, 513))
        self.assertEqual(len(response["blocks"]), (513 + 7) // 8)

    def test_nondefault_pre_text_and_image_paths(self):
        materials = {
            "text": _material(position=3, image_token=False, bias_vl=True),
            "image": _material(position=3, image_token=True, bias_vl=True),
            "no-vl": _material(position=3, image_token=False, bias_vl=False),
            "image-no-vl": _material(position=3, image_token=True,
                                     bias_vl=False),
        }
        cases = tuple(
            _case(f"media-{name}", material, trace=True)
            for name, material in materials.items())
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertNotEqual(responses[0]["residual"], responses[1]["residual"])

    def test_wrong_wiring_seams_are_simulated_and_detected(self):
        baseline_case = _case("baseline-p1", _material(position=1), trace=True)
        baseline = execute((baseline_case,))[0]
        check_case(self, baseline_case, baseline)
        cases = tuple(
            _case(variant, _material(position=1), trace=True, variant=variant)
            for variant in WRONG_CASES)
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["seam_residual"],
                                 baseline["seam_residual"])
                self.assertEqual(response["seam_pre"], baseline["seam_pre"])
                self.assertNotEqual(
                    (response["residual"], response["next_pre"],
                     response["current_kv"]),
                    (baseline["residual"], baseline["next_pre"],
                     baseline["current_kv"]))

class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        cases = tuple(
            _case(variant, _material(position=3), trace=True,
                  variant=variant, expected_error="invalid_argument")
            for variant in EXTERNAL_VARIANTS)
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["readonly_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)

    def test_runtime_failures_do_not_deliver_formal_results(self):
        cases = tuple(
            _case(variant, _material(position=3), trace=True,
                  variant=variant, expected_error=kinds, external=False)
            for variant, external, kinds in RUNTIME_VARIANTS)
        responses = execute(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["state_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)
                if case.variant != "cert-exhaust":
                    self.assertEqual(response["workspace_changed"], 1)
                self.assertNotIn("residual", response)
                self.assertNotIn("current_kv", response)
                self.assertNotIn("seam_residual", response)

    def test_late_ffn_failure_keeps_attention_staging_private(self):
        for variant in ("late-ffn-failure", "runtime-mhc"):
            case = _case(variant, _material(position=2), trace=True,
                         variant=variant,
                         expected_error=tuple(numeric.ERROR_KINDS),
                         external=False)
            with self.subTest(variant=variant):
                response = execute(case)
                check_case(self, case, response)
                self.assertEqual(response["state_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertEqual(response["tail_intact"], 1)
                self.assertEqual(response["workspace_changed"], 1)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
}


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(
        description="P0065 production ratio-1 Full Block scalar acceptance")
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    arguments = parser.parse_args(argv)
    EXE = arguments.exe
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                               for case in SUITES[arguments.suite])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun else 1


if __name__ == "__main__":
    sys.exit(main())
