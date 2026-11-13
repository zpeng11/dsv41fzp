#!/usr/bin/env python3
"""P0059 production Reindex main-attention scalar acceptance.

Drives tests/attn/reindex_attention_exec.cpp.  Numeric truth comes only from the
upper reference ``ref/reindex_attention.py`` through
``reindex_attention_numeric.trace_reference``; one traced evaluation is cached
per material and projected onto the ordinary and trace responses.

Suites (``--suite``; ``--case <token>`` selects test methods by substring):
  parity       reference parity over private positions, window and selection
               boundaries, contiguous and noncontiguous pools, wide shapes and
               legal final Inf/NaN; numeric rejections report invalid_argument
               and certification exhaustion reports runtime_error
  environment  representative success, rejection and exhaustion responses are
               identical under every MXCSR rounding/FTZ/DAZ mode and sticky state
"""

import argparse
import os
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

import reindex_attention_numeric as numeric  # noqa: E402

OUTPUT_FIELDS = numeric.OUTPUT_FIELDS
TRACE_FIELDS = numeric.TRACE_FIELDS
Case = numeric.Case
WIDE_SHAPE = numeric.WIDE_SHAPE
ONE_HEAD_WIDE = (32, 32, 1, 96, 2, 32, 1, 96)

EXE = None
NUMERIC_REJECTIONS = (
    "bad-input", "bad-history", "bad-scale", "bad-index-scale",
    "bad-pool-index-scale", "bad-sink", "bad-weight", "late-failure",
    "runtime-failure",
)


def build_fixtures():
    fixtures = {}

    def add(name, material_value, trace, variant="correct",
            expected_error=None, note=""):
        if name in fixtures:
            raise AssertionError(f"duplicate fixture {name}")
        fixtures[name] = Case(name, material_value, trace=trace,
                              variant=variant, expected_error=expected_error,
                              note=note)

    def add_pair(label, material_value, **options):
        add(f"{label}-ordinary", material_value, False, **options)
        add(f"{label}-trace", material_value, True, **options)

    for position in (0, 1, 2, 7, 8):
        add_pair(f"private-p{position}", numeric.material(position=position))

    for position in (126, 127, 128, 129):
        add(f"private-window-p{position}-trace",
            numeric.material(position=position), True,
            note="full local window and first overflow")

    for position in (510, 511, 512):
        material_value = numeric.material(position=position, offset=0,
                                          early_index=True)
        add(f"private-p{position}-n{position + 1}-trace", material_value, True,
            note="ratio-1 history at the selection cap")

    add("private-p511-n512-ordinary",
        numeric.material(position=511, offset=0, early_index=True), False)
    add("private-qr-p512-trace", numeric.material(position=512, mutation=True),
        True, note="mutation=True retrieval prefix for the qr cross-wire class")
    add("private-mutation-p7-trace",
        numeric.material(position=7, mutation=True), True,
        note="balanced mutation=True main-KV consumption baseline")
    add_pair("private-pool-p520",
             numeric.material(position=520, early_index=True))
    add_pair("wide-p7", numeric.material(shape=WIDE_SHAPE, position=7))
    add_pair("one-head-wide-p7",
             numeric.material(shape=ONE_HEAD_WIDE, position=7))
    add("private-inf-nan-p3-trace", numeric.extreme_material(position=3), True,
        note="legal final hidden Inf/NaN")
    add("private-noncontiguous-trace", numeric.noncontiguous_material(), True,
        note="cropped N=16386 pool; excluded rows carry illegal payload")

    base = numeric.material(position=7)
    for variant in NUMERIC_REJECTIONS:
        add_pair(variant, base, variant=variant,
                 expected_error="invalid_argument")
    add_pair("exhaust", numeric.replace(base, budget=1), variant="exhaust",
             expected_error="runtime_error")
    return fixtures


FIXTURES = build_fixtures()


def execute(cases, extra=()):
    """Run cases through the executor in one process and parse each response."""
    request = "".join(case.line() + "\n" for case in cases).encode("utf-8")
    process = subprocess.run([str(EXE), *extra], input=request,
                             capture_output=True, timeout=3600)
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: "
            f"{process.stderr.decode(errors='replace')[-2000:]}")
    lines = process.stdout.decode("utf-8").splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [numeric.parse(case, line) for case, line in zip(cases, lines)]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response):
    """Assert either the designated error kind or full upper-reference equality."""
    wanted = numeric.expected_case(case)
    if "error" in wanted:
        test.assertEqual(response, {"error": wanted["error"]}, case.name)
        return
    test.assertNotIn("error", response, case.name)
    names = OUTPUT_FIELDS + (TRACE_FIELDS if case.trace else ())
    for name in names:
        if not numeric.field_equal(name, response[name], wanted[name]):
            if isinstance(wanted[name], int):
                test.fail(f"{case.name}.{name}: {response[name]} != {wanted[name]}")
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
    test.assertEqual(response["n"], len(wanted["selected"]), case.name)


def run_cases(test, names):
    cases = [FIXTURES[name] for name in names]
    responses = execute(cases)
    for case, response in zip(cases, responses):
        with test.subTest(case=case.name):
            check_case(test, case, response)
    return responses


class ParityTests(unittest.TestCase):
    def test_private_positions_ordinary_and_trace(self):
        run_cases(self, [f"private-p{position}-{kind}"
                         for position in (0, 1, 2, 7, 8)
                         for kind in ("ordinary", "trace")])

    def test_window_boundaries_keep_ratio1_row_counts(self):
        names = [f"private-window-p{position}-trace"
                 for position in (126, 127, 128, 129)]
        for name, response in zip(names, run_cases(self, names)):
            material_value = FIXTURES[name].material
            local_rows = min(material_value.position, numeric.WINDOW - 1)
            self.assertEqual(len(response["candidates"]),
                             (local_rows + 1 + len(response["selected"])) *
                             material_value.shape[3])

    def test_selection_boundaries_and_above_topk(self):
        names = ["private-p510-n511-trace", "private-p511-n512-trace",
                 "private-p512-n513-trace", "private-p511-n512-ordinary",
                 "private-qr-p512-trace"]
        for name, response in zip(names, run_cases(self, names)):
            rows = FIXTURES[name].material.rows
            self.assertEqual(len(response["selected"]), min(numeric.TOPK, rows))
            self.assertEqual(response["selection_visible"], rows)

    def test_candidate_pool_selection_is_global_and_ordered(self):
        name = "private-pool-p520-trace"
        response = run_cases(self, [name])[0]
        self.assertEqual(response["selection_visible"], 521)
        self.assertEqual(len(response["selected"]), numeric.TOPK)
        self.assertEqual(tuple(sorted(set(response["selected"]))),
                         response["selected"])
        self.assertTrue(set(response["selected"]).issubset(
            set(numeric.pool_slots(FIXTURES[name].material))))

    def test_noncontiguous_pool_uses_true_global_slots(self):
        response = run_cases(self, ["private-noncontiguous-trace"])[0]
        self.assertEqual(response["selection_visible"], 16386)
        self.assertEqual(response["selected"],
                         tuple(range(8, 8 + numeric.TOPK)))

    def test_wide_and_one_head_shapes(self):
        run_cases(self, ["wide-p7-ordinary", "wide-p7-trace",
                         "one-head-wide-p7-ordinary", "one-head-wide-p7-trace"])

    def test_final_hidden_accepts_legal_inf_and_nan(self):
        hidden = run_cases(self, ["private-inf-nan-p3-trace"])[0]["hidden"]
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in hidden))
        self.assertTrue(any(numeric.is_bf16_nan(bits) for bits in hidden))

    def test_mutation_fixture_baseline(self):
        run_cases(self, ["private-mutation-p7-trace"])

    def test_numeric_rejections(self):
        run_cases(self, [f"{variant}-{kind}" for variant in NUMERIC_REJECTIONS
                         for kind in ("ordinary", "trace")])

    def test_certification_exhaustion_is_runtime(self):
        run_cases(self, ["exhaust-ordinary", "exhaust-trace"])


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "private-p0-ordinary", "private-p7-trace", "private-window-p128-trace",
    "private-inf-nan-p3-trace", "bad-pool-index-scale-trace",
    "late-failure-ordinary", "runtime-failure-trace", "exhaust-trace",
)


def responses_equal(first, second):
    if set(first) != set(second):
        return False
    return all(numeric.field_equal(name, first[name], second[name])
               for name in first)


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        cases = [FIXTURES[name] for name in ENVIRONMENT_CASES]
        baseline = run_cases(self, ENVIRONMENT_CASES)
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    responses = execute(
                        cases, (f"--mxcsr={mode}", f"--status={status}"))
                    for case, got, want in zip(cases, responses, baseline):
                        self.assertTrue(responses_equal(got, want), case.name)


SUITES = {
    "parity": (ParityTests,),
    "environment": (EnvironmentTests,),
    "all": (ParityTests, EnvironmentTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    if not args.exe.is_file() or not os.access(args.exe, os.X_OK):
        parser.error(f"executor is not an executable file: {args.exe}")
    EXE = args.exe.resolve()
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(cls) for cls in SUITES[args.suite])
    if args.case:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(token in test.id() for token in args.case))
    if suite.countTestCases() == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
