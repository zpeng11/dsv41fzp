#!/usr/bin/env python3
"""P0054 production Reuse/Full-publish scalar acceptance.

Numeric truth comes only from the newly reviewed
``ref/reuse_compressed_attention.py`` and
``ref/compressed_attention_publish.py`` cores. One trace evaluation is cached
per material and shared by the ordinary and observing responses. The accepted
independent Python suites are never rerun here.

Entry points:
    python3 tests/attn/test_reuse_compressed_attention_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_reuse_compressed_attention_scalar.py --exe <path> --suite environment

Directed API for production-mutant runs:
    import test_reuse_compressed_attention_scalar as t
    case = t.FIXTURES["reuse-p3-trace"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)
    t.numeric_mismatches(case, response)
"""

import argparse
import dataclasses
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import reuse_compressed_attention_fixture as fixture  # noqa: E402
import reuse_compressed_attention_numeric as numeric  # noqa: E402

EXE = None
VERSION = numeric.VERSION
MARKER = "P0054_REUSE_COMPRESSED_ATTENTION_SCALAR_CASES"
SHAPE = numeric.SHAPE
SHAPE_FULL = numeric.SHAPE_FULL
MODEL_SHAPE = numeric.MODEL_SHAPE
MODEL_SHAPE_FULL = numeric.MODEL_SHAPE_FULL
WINDOW, TOPK, RATIO = numeric.WINDOW, numeric.TOPK, numeric.RATIO
INF16, INF32 = fixture.INF16, fixture.INF32
ERROR_KINDS = numeric.ERROR_KINDS
Case = numeric.Case


def _case(name, material, *, op, trace, variant="correct",
          expected_error=None, position_override=None):
    return Case(name, op, material, trace=trace, variant=variant,
                expected_error=expected_error,
                position_override=position_override)


def _invalid(name, material, *, op, variant, trace=True):
    return _case(name, material, op=op, trace=trace, variant=variant,
                 expected_error="invalid_argument")


def build_fixtures():
    fixtures = {}

    # Shared Reuse cases: one material per position feeds ordinary and trace.
    for position in (0, 1, 2, 3, 126, 127, 128, 129):
        material = numeric.reuse_material(position)
        fixtures[f"reuse-p{position}-trace"] = _case(
            f"reuse-p{position}-trace", material, op="reuse", trace=True)
        if position in (0, 3, 129):
            fixtures[f"reuse-p{position}-ordinary"] = _case(
                f"reuse-p{position}-ordinary", material, op="reuse",
                trace=False)

    # Synthetic N=513: more than top-k visible rows, only a representative.
    n513 = numeric.reuse_material(1025, selection_variant=1)
    fixtures["reuse-n513-trace"] = _case(
        "reuse-n513-trace", n513, op="reuse", trace=True)
    fixtures["reuse-n513-ordinary"] = _case(
        "reuse-n513-ordinary", n513, op="reuse", trace=False)

    # Full publish cases, same-input ordinary/trace pairs.
    for position in (0, 1, 2, 3):
        material = numeric.publish_material(position)
        fixtures[f"publish-p{position}-trace"] = _case(
            f"publish-p{position}-trace", material, op="publish", trace=True)
        if position in (0, 3):
            fixtures[f"publish-p{position}-ordinary"] = _case(
                f"publish-p{position}-ordinary", material, op="publish",
                trace=False)

    reuse_base = numeric.reuse_material(3)
    for variant, name in (
            ("bad-input", "reuse-bad-input"),
            ("bad-history", "reuse-bad-history"),
            ("bad-scale", "reuse-bad-scale"),
            ("bad-sink", "reuse-bad-sink"),
            ("bad-weight", "reuse-bad-weight")):
        fixtures[name] = _invalid(
            name, reuse_base, op="reuse", variant=variant)
    fixtures["reuse-runtime-failure"] = _case(
        "reuse-runtime-failure", reuse_base, op="reuse", trace=True,
        variant="runtime-failure", expected_error="invalid_argument")
    fixtures["reuse-exhaust"] = _case(
        "reuse-exhaust", dataclasses.replace(reuse_base, budget=1),
        op="reuse", trace=False, variant="exhaust",
        expected_error="runtime_error")

    publish_base = numeric.publish_material(3)
    for variant in ("bad-input", "bad-pending", "bad-history", "bad-scale",
                    "bad-index-scale", "bad-sink", "bad-weight"):
        name = f"publish-{variant}"
        fixtures[name] = _invalid(
            name, publish_base, op="publish", variant=variant)
    fixtures["publish-bad-pending-phase"] = _invalid(
        "publish-bad-pending-phase", numeric.publish_material(2),
        op="publish", variant="bad-pending-phase")
    fixtures["publish-runtime-failure"] = _case(
        "publish-runtime-failure", publish_base, op="publish", trace=True,
        variant="runtime-failure", expected_error="invalid_argument")
    fixtures["publish-exhaust"] = _case(
        "publish-exhaust", dataclasses.replace(publish_base, budget=1),
        op="publish", trace=False, variant="exhaust",
        expected_error="runtime_error")
    return fixtures


FIXTURES = build_fixtures()


def execute(exe, cases, extra=(), timeout=1800):
    """Run cases through one executor and return parsed responses."""
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    binary = Path(exe)
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(item.line() + "\n" for item in batch),
            text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {binary}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(batch):
        raise AssertionError(
            f"expected {len(batch)} responses, got {len(lines)}")
    responses = [numeric.parse(item, line) for item, line in zip(batch, lines)]
    return responses[0] if single else responses


def execute_all(cases, extra=()):
    return execute(EXE, cases, extra=extra)


def expected(case):
    return numeric.expected_case(case)


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def _assert_error(test, case, response, wanted):
    test.assertIn("error", response, response)
    allowed = wanted["error"]
    if isinstance(allowed, str):
        allowed = (allowed,)
    test.assertIn(response["error"], allowed, response)


def check_case(test, case, response):
    wanted = expected(case)
    if "error" in wanted:
        _assert_error(test, case, response, wanted)
        return
    test.assertNotIn("error", response, response)
    test.assertEqual(response["tail"], 1, case.name)
    for name, target in wanted.items():
        if name == "error":
            continue
        if name in ("state_position", "selection_position",
                    "selection_visible"):
            test.assertEqual(response[name], target, f"{case.name}.{name}")
        else:
            compare(test, f"{case.name}.{name}", response[name], target)


def check(case, response):
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    wanted = expected(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    return [name for name in wanted
            if name != "error" and response.get(name) != wanted[name]]


class ParityTests(unittest.TestCase):
    def test_reuse_short_positions_ordinary_and_trace(self):
        names = ("reuse-p0-ordinary", "reuse-p0-trace", "reuse-p1-trace",
                 "reuse-p2-trace", "reuse-p3-ordinary", "reuse-p3-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_reuse_window_boundaries(self):
        cases = [FIXTURES[f"reuse-p{position}-trace"]
                 for position in (126, 127, 128, 129)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(
                    len(response["candidates"]),
                    (case.material.local_rows + 1
                     + case.material.selected_rows) * SHAPE[3])

    def test_reuse_empty_and_odd_visibility(self):
        cases = [FIXTURES["reuse-p0-trace"], FIXTURES["reuse-p1-trace"],
                 FIXTURES["reuse-p3-trace"]]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(case.material.selected_rows,
                                 min(TOPK, (case.material.position + 1) // 2))

    def test_reuse_synthetic_n513_above_topk(self):
        for name in ("reuse-n513-trace", "reuse-n513-ordinary"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertEqual(case.material.selection_visible, 513)
                self.assertEqual(len(case.material.selected), TOPK)
                self.assertEqual(
                    len(set(case.material.selected)), TOPK)

    def test_reuse_ordinary_and_trace_share_the_same_result(self):
        ordinary = FIXTURES["reuse-p3-ordinary"]
        traced = FIXTURES["reuse-p3-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in ("hidden", "current_kv"):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_reuse_p129_ordinary_matches_trace(self):
        ordinary = FIXTURES["reuse-p129-ordinary"]
        traced = FIXTURES["reuse-p129-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in ("hidden", "current_kv"):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_publish_p3_ordinary_matches_trace(self):
        ordinary = FIXTURES["publish-p3-ordinary"]
        traced = FIXTURES["publish-p3-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        for name in (numeric.PUBLISH_STATE_FIELDS
                     + numeric.PUBLISH_OUTPUT_FIELDS):
            self.assertEqual(responses[0][name], responses[1][name], name)
        self.assertEqual(responses[0]["tail"], 1)
        self.assertEqual(responses[1]["tail"], 1)

    def test_publish_short_chain_ordinary_and_trace(self):
        names = ("publish-p0-ordinary", "publish-p0-trace",
                 "publish-p1-trace", "publish-p2-trace", "publish-p3-trace")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_short_chain_shared_handoff_p0_to_p3(self):
        """Publish then consume the same main prefix and selection in Reuse."""
        state = fixture.runtime_state(0, SHAPE_FULL)
        local_window = []
        head_dim = SHAPE[3]
        for position in range(4):
            publish = _case(
                f"handoff-publish-p{position}",
                numeric.publish_material(position, state=state), op="publish",
                trace=True)
            publish_response = execute_all([publish])[0]
            check_case(self, publish, publish_response)

            visible = publish_response["selection_visible"]
            self.assertEqual(visible, (position + 1) // RATIO)
            self.assertEqual(tuple(publish_response["selected"]),
                             tuple(range(visible)))
            material = numeric.ReuseMaterial(
                shape=SHAPE, position=position, capacity_rows=visible,
                budget=12288, input=fixture.input_token(position, SHAPE),
                swa=tuple(local_window),
                main_packed=tuple(publish_response["main_packed"]),
                main_scales=tuple(publish_response["main_scales"]),
                selection_position=position, selection_visible=visible,
                selected=tuple(publish_response["selected"]),
                params=fixture.reuse_params(SHAPE))
            reuse = _case(
                f"handoff-reuse-p{position}", material, op="reuse", trace=True)
            reuse_response = execute_all([reuse])[0]
            check_case(self, reuse, reuse_response)

            local_window = (list(local_window)
                            + list(reuse_response["current_kv"]))
            keep = (WINDOW - 1) * head_dim
            local_window = local_window[-keep:]
            state = numeric.state_from_payload(publish_response)

    def test_publish_descriptor_borrows_the_formal_buffer(self):
        case = FIXTURES["publish-p3-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["selection_position"], 3)
        self.assertEqual(response["selection_visible"], 2)
        self.assertEqual(tuple(response["selected"]), (0, 1))

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            self.assertNotEqual(tuple(case.material.shape), MODEL_SHAPE)
            self.assertNotEqual(tuple(case.material.shape), MODEL_SHAPE_FULL)


REJECTIONS = ("reuse-bad-input", "reuse-bad-history", "reuse-bad-scale",
              "reuse-bad-sink", "reuse-bad-weight", "publish-bad-input",
              "publish-bad-pending", "publish-bad-pending-phase",
              "publish-bad-history", "publish-bad-scale",
              "publish-bad-index-scale", "publish-bad-sink",
              "publish-bad-weight")
NUMERIC_FAILURES = ("reuse-runtime-failure", "reuse-exhaust",
                    "publish-runtime-failure", "publish-exhaust")


class RejectionTests(unittest.TestCase):
    def test_nonfinite_nan_and_nonpositive_scale_payloads_are_rejected(self):
        cases = [FIXTURES[name] for name in REJECTIONS]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_numeric_domain_and_certification_failures(self):
        cases = [FIXTURES[name] for name in NUMERIC_FAILURES]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = ("reuse-p0-trace", "reuse-p3-ordinary", "reuse-p3-trace",
                     "reuse-p129-trace", "publish-p0-trace",
                     "publish-p2-trace", "publish-p3-trace") + REJECTIONS + \
    NUMERIC_FAILURES


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        cases = [FIXTURES[name] for name in ENVIRONMENT_CASES]
        baseline = execute_all(cases)
        for case, response in zip(cases, baseline):
            with self.subTest(case=case.name):
                check_case(self, case, response)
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
        description="P0054 Reuse/publish production acceptance")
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
