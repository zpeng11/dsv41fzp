#!/usr/bin/env python3
"""P0062 production ratio-1 Reindex runtime-step scalar acceptance.

Drives tests/attn/reindex_attention_runtime_exec.cpp.  Numeric truth comes only
from the upper reference ``ref/reindex_attention_runtime.py`` through
``reindex_attention_runtime_scalar_numeric.trace_reference``; one observed
evaluation is cached per material and projected onto the ordinary and trace
responses, including the advanced local window.

Suites (``--suite``; ``--case <token>`` selects test methods by substring):
  parity       reference parity over base positions, chains that carry the
               returned window, window and selection-cap boundaries, private
               shapes, a noncontiguous long pool and a poisoned caller tail;
               numeric rejections report invalid_argument and certification
               exhaustion runtime_error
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

import reindex_attention_runtime_scalar_numeric as numeric  # noqa: E402

STATE_FIELDS = numeric.STATE_FIELDS
OUTPUT_FIELDS = numeric.OUTPUT_FIELDS
TRACE_FIELDS = numeric.TRACE_FIELDS
SHAPE = numeric.SHAPE
WIDE_SHAPE = numeric.WIDE_SHAPE
HEAD1_64_SHAPE = numeric.HEAD1_64_SHAPE
HEAD2_64_SHAPE = numeric.HEAD2_64_SHAPE
WINDOW, TOPK = numeric.WINDOW, numeric.TOPK
BLOCK_SIZE = numeric.BLOCK_SIZE
Case = numeric.Case
POISON_FILL = 0x7F7F

EXE = None
NUMERIC_REJECTIONS = (
    "bad-input", "bad-history", "bad-scale", "bad-index-scale", "bad-sink",
    "bad-weight", "runtime-failure", "late-failure",
)


def _material(shape=SHAPE, position=3, **options):
    return numeric.material(shape, position, **options)


def _long_pool_blocks():
    """Every block except three early ones; the latest block stays last."""
    return tuple(block for block in range(2051)
                 if block not in (1, 1002, 2003))


def build_fixtures():
    fixtures = {}

    def add(name, material, trace, variant="correct", expected_error=None,
            note=""):
        if name in fixtures:
            raise AssertionError(f"duplicate fixture {name}")
        fixtures[name] = Case(name, material, trace=trace, variant=variant,
                              expected_error=expected_error, note=note)

    for position in (0, 1, 2, 3):
        material = _material(position=position)
        add(f"private-p{position}-ordinary", material, False)
        add(f"private-p{position}-trace", material, True)
    for position in (126, 127, 128, 129):
        add(f"private-window-p{position}-trace", _material(position=position),
            True, note="full local window and first overflow")
    for position in (510, 511, 512):
        add(f"private-n{position + 1}-trace",
            _material(position=position, early_index=True), True,
            note="selection cap")
    wide = _material(shape=WIDE_SHAPE, position=3)
    add("wide96-p3-ordinary", wide, False)
    add("wide96-p3-trace", wide, True)
    add("wide96-p129-trace", _material(shape=WIDE_SHAPE, position=129), True)
    add("head1-p3-trace", _material(shape=HEAD1_64_SHAPE, position=3), True)
    add("head2-p3-trace", _material(shape=HEAD2_64_SHAPE, position=3), True)
    add("private-mutation-p3-trace", _material(position=3, mutation=True), True)
    add("private-poison-tail-trace",
        _material(position=3, tail_fill=POISON_FILL), True,
        variant="poison-tail",
        note="the state window beyond the used rows is never read")
    add("private-long-pool-p16400-trace",
        _material(position=16400, blocks=_long_pool_blocks()), True,
        note="noncontiguous candidate blocks")

    base = _material(position=3)
    inf16, inf32 = 0x7F80, 0x7F800000
    materials = {
        "bad-input": dataclasses.replace(base, input=(inf16,) + base.input[1:]),
        "bad-history": dataclasses.replace(
            base, window=(inf16,) + base.window[1:]),
        "bad-scale": dataclasses.replace(
            base, main_scales=(0,) + base.main_scales[1:]),
        "bad-index-scale": dataclasses.replace(
            base, index_scales=(0xFF,) + base.index_scales[1:]),
        "bad-sink": dataclasses.replace(base, sink=(inf32,) + base.sink[1:]),
        "bad-weight": dataclasses.replace(
            base, wq_a_codes=(0x7F,) + base.wq_a_codes[1:]),
        "runtime-failure": base,
        "late-failure": base,
    }
    for variant in NUMERIC_REJECTIONS:
        add(variant, materials[variant], True, variant=variant,
            expected_error="invalid_argument")
    add("exhaust", dataclasses.replace(base, budget=1), True, variant="exhaust",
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
    if isinstance(actual, int) or isinstance(wanted, int):
        test.fail(f"{label}: {actual!r} != {wanted!r}")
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
    names = STATE_FIELDS + OUTPUT_FIELDS + (TRACE_FIELDS if case.trace else ())
    for name in names:
        if not numeric.field_equal(name, response[name], wanted[name]):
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
    def test_base_positions_ordinary_and_trace(self):
        run_cases(self, [f"private-p{position}-{kind}"
                         for position in (0, 1, 2, 3)
                         for kind in ("ordinary", "trace")])

    def _chain(self, state, positions):
        for position in positions:
            case = Case(f"chain-p{position}",
                        numeric.material_from_state(state, position), trace=True)
            response = execute([case])[0]
            with self.subTest(position=position):
                check_case(self, case, response)
                self.assertEqual(response["state_position"], position + 1)
            state = numeric.state_from_response(response)
        return state

    def test_continuous_chain_passes_the_committed_state_forward(self):
        state = self._chain(numeric.empty_state(SHAPE), range(4))
        self.assertEqual(state[0], 4)

    def test_window_chain_carries_committed_state(self):
        response = run_cases(self, ["private-window-p126-trace"])[0]
        state = self._chain(numeric.state_from_response(response),
                            (127, 128, 129))
        self.assertEqual(state[0], 130)

    def test_window_boundaries_126_127_128_129(self):
        names = [f"private-window-p{position}-trace"
                 for position in (126, 127, 128, 129)]
        for name, response in zip(names, run_cases(self, names)):
            position = FIXTURES[name].material.position
            self.assertEqual(len(response["swa"]),
                             min(position + 1, WINDOW - 1) * SHAPE[3])

    def test_selection_cap_rows_511_512_513(self):
        names = [f"private-n{rows}-trace" for rows in (511, 512, 513)]
        for name, response in zip(names, run_cases(self, names)):
            rows = FIXTURES[name].material.rows
            self.assertEqual(response["selection_visible"], rows)
            self.assertEqual(len(response["selected"]), min(TOPK, rows))

    def test_private_64_96_and_two_head_shapes(self):
        run_cases(self, ["wide96-p3-ordinary", "wide96-p3-trace",
                         "wide96-p129-trace", "head1-p3-trace",
                         "head2-p3-trace"])

    def test_mutation_and_poison_tail_baselines(self):
        run_cases(self, ["private-mutation-p3-trace",
                         "private-poison-tail-trace"])

    def test_noncontiguous_candidate_blocks(self):
        name = "private-long-pool-p16400-trace"
        response = run_cases(self, [name])[0]
        material = FIXTURES[name].material
        visible = set()
        for block in material.blocks:
            begin = block * BLOCK_SIZE
            visible.update(range(begin, min(begin + BLOCK_SIZE, material.rows)))
        self.assertTrue(all(slot in visible for slot in response["selected"]))
        self.assertEqual(len(response["selected"]), TOPK)

    def test_numeric_rejections(self):
        run_cases(self, list(NUMERIC_REJECTIONS))

    def test_certification_exhaustion_is_runtime(self):
        run_cases(self, ["exhaust"])


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "private-p0-ordinary", "private-p3-trace", "private-window-p128-trace",
    "private-poison-tail-trace", "bad-index-scale", "runtime-failure",
    "late-failure", "exhaust",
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
