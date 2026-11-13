#!/usr/bin/env python3
"""P0060 production ratio-1 Reuse attention scalar acceptance.

Drives tests/attn/ratio1_reuse_attention_exec.cpp.  Numeric truth comes only
from the upper reference ``ref/ratio1_reuse_attention.py`` through
``ratio1_reuse_attention_numeric.reuse_trace``; one traced evaluation is cached
per material and projected onto the ordinary and trace responses.

Suites (``--suite``; ``--case <token>`` selects test methods by substring):
  parity       reference parity over short positions, window and top-k
               boundaries, three private shapes and the sensitive material; an
               illegal scale on an unselected row still succeeds; numeric
               rejections report invalid_argument and certification exhaustion
               reports runtime_error
  environment  representative success, rejection and exhaustion responses are
               identical under every MXCSR rounding/FTZ/DAZ mode and sticky state
"""

import argparse
import dataclasses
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

import ratio1_reuse_attention_numeric as numeric  # noqa: E402

SHAPE = numeric.SHAPE
SHAPE_SINGLE = numeric.SHAPE_SINGLE
SHAPE_WIDE = numeric.SHAPE_WIDE
TOPK = numeric.TOPK
Case = numeric.Case

EXE = None
NUMERIC_REJECTIONS = (
    "bad-input", "bad-history", "bad-scale", "bad-sink", "bad-weight",
    "runtime-failure",
)


def build_fixtures():
    fixtures = {}

    def add(name, material, trace, variant="correct", expected_error=None):
        if name in fixtures:
            raise AssertionError(f"duplicate fixture {name}")
        fixtures[name] = Case(name, material, trace=trace, variant=variant,
                              expected_error=expected_error)

    for position in (0, 1, 7, 8, 126, 127, 128, 129):
        material = numeric.reuse_material(position)
        add(f"reuse-p{position}-trace", material, True)
        if position in (0, 8, 129):
            add(f"reuse-p{position}-ordinary", material, False)

    # N=511,512,513,521; above top-k the selected set is the upper window, so
    # row 0 stays unselected.
    for position in (510, 511, 512, 520):
        add(f"reuse-p{position}-trace",
            numeric.reuse_material(position, selection_variant=1), True)
    add("reuse-p511-ordinary", numeric.reuse_material(511), False)

    add("reuse-shape-2x64-trace", numeric.reuse_material(3, shape=SHAPE), True)
    add("reuse-shape-1x64-trace",
        numeric.reuse_material(3, shape=SHAPE_SINGLE), True)
    add("reuse-shape-1x96-trace",
        numeric.reuse_material(3, shape=SHAPE_WIDE), True)
    add("reuse-sensitive-p7-trace", numeric.sensitive_material(7), True)
    add("reuse-sensitive-p7-distinct",
        numeric.sensitive_material(7, distinct=True), True)
    add("reuse-unselected-illegal-scale",
        numeric.reuse_material(512, selection_variant=1), True,
        variant="unselected-illegal-scale")

    base = numeric.reuse_material(3)
    for variant in NUMERIC_REJECTIONS:
        for trace in (False, True):
            suffix = "trace" if trace else "ordinary"
            add(f"reuse-{variant}-{suffix}", base, trace, variant=variant,
                expected_error="invalid_argument")
    for trace in (False, True):
        suffix = "trace" if trace else "ordinary"
        add(f"reuse-exhaust-{suffix}", dataclasses.replace(base, budget=1),
            trace, variant="exhaust", expected_error="runtime_error")
    return fixtures


FIXTURES = build_fixtures()


def execute(cases, extra=()):
    """Run cases through the executor in one process and parse each response."""
    request = "".join(case.line() + "\n" for case in cases).encode("utf-8")
    process = subprocess.run([str(EXE), *extra], input=request,
                             capture_output=True, timeout=1800)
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
    for name, target in wanted.items():
        compare(test, f"{case.name}.{name}", response[name], target)


def run_cases(test, names):
    cases = [FIXTURES[name] for name in names]
    responses = execute(cases)
    for case, response in zip(cases, responses):
        with test.subTest(case=case.name):
            check_case(test, case, response)
    return responses


class ParityTests(unittest.TestCase):
    def test_short_positions_ordinary_and_trace(self):
        run_cases(self, ["reuse-p0-ordinary", "reuse-p0-trace",
                         "reuse-p1-trace", "reuse-p7-trace",
                         "reuse-p8-ordinary", "reuse-p8-trace"])

    def test_window_boundaries_126_to_129(self):
        names = [f"reuse-p{position}-trace" for position in (126, 127, 128, 129)]
        for name, response in zip(names, run_cases(self, names)):
            material = FIXTURES[name].material
            self.assertEqual(len(response["candidates"]),
                             (material.local_rows + 1 + material.selected_rows)
                             * SHAPE[3])

    def test_topk_boundaries_511_512_513_521(self):
        run_cases(self, [f"reuse-p{position}-trace"
                         for position in (510, 511, 512, 520)]
                  + ["reuse-p511-ordinary", "reuse-p129-ordinary"])

    def test_private_shapes(self):
        names = ["reuse-shape-2x64-trace", "reuse-shape-1x64-trace",
                 "reuse-shape-1x96-trace"]
        for response, head_dim in zip(run_cases(self, names), (64, 64, 96)):
            self.assertEqual(len(response["current_kv"]), head_dim)

    def test_sensitive_zero_q_strong_output_material(self):
        common, distinct = run_cases(
            self, ["reuse-sensitive-p7-trace", "reuse-sensitive-p7-distinct"])
        self.assertNotEqual(common["hidden"], distinct["hidden"])

    def test_unselected_illegal_scale_succeeds(self):
        run_cases(self, ["reuse-unselected-illegal-scale"])
        self.assertNotIn(
            0, FIXTURES["reuse-unselected-illegal-scale"].material.selected)

    def test_numeric_rejections(self):
        run_cases(self, [f"reuse-{variant}-{kind}"
                         for variant in NUMERIC_REJECTIONS
                         for kind in ("ordinary", "trace")])

    def test_certification_exhaustion_is_runtime(self):
        run_cases(self, ["reuse-exhaust-ordinary", "reuse-exhaust-trace"])


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "reuse-p0-ordinary", "reuse-p8-trace", "reuse-p128-trace",
    "reuse-sensitive-p7-trace", "reuse-unselected-illegal-scale",
    "reuse-bad-scale-trace", "reuse-runtime-failure-ordinary",
    "reuse-exhaust-trace",
)


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        cases = [FIXTURES[name] for name in ENVIRONMENT_CASES]
        baseline = run_cases(self, ENVIRONMENT_CASES)
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(
                        execute(cases, (f"--mxcsr={mode}", f"--status={status}")),
                        baseline)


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
