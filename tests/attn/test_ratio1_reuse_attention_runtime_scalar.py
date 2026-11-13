#!/usr/bin/env python3
"""P0063 production ratio-1 Reuse runtime-step scalar acceptance.

Drives tests/attn/ratio1_reuse_attention_runtime_exec.cpp.  Numeric truth comes
only from the upper reference ``ref/ratio1_reuse_attention_runtime.py``; one
reference step is cached per material and state window.  Materials reuse the
P0060 fixture and wire layout.

Suites (``--suite``; ``--case <token>`` selects test methods by substring):
  parity       reference parity over an empty-state trajectory, window and top-k
               boundaries, three private shapes, full-capacity windows and the
               sensitive material; an illegal scale on an unselected row still
               succeeds; numeric rejections report invalid_argument and
               certification exhaustion runtime_error
  environment  representative success, rejection and exhaustion responses are
               identical under every MXCSR rounding/FTZ/DAZ mode and sticky state
"""

import argparse
import dataclasses
import os
import re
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

import ratio1_reuse_attention_fixture as fx  # noqa: E402
import ratio1_reuse_attention_numeric as numeric  # noqa: E402
from ref import ratio1_reuse_attention_runtime as impl  # noqa: E402

EXE = None
VERSION = "ratio1-reuse-attention-runtime-v1"
SHAPE = tuple(numeric.SHAPE)
SHAPE_SINGLE = tuple(numeric.SHAPE_SINGLE)
SHAPE_WIDE = tuple(numeric.SHAPE_WIDE)
WINDOW, TOPK = numeric.WINDOW, numeric.TOPK
SENT16 = numeric.SENT16
FULL_STATE_PAD = 2
FIELDS = ("window", "hidden", "current_kv")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error)$")
OK_PREFIX = f"{VERSION} ok "


@dataclasses.dataclass(frozen=True)
class StepCase:
    name: str
    material: object
    state_window: tuple
    state_capacity: str = "prefix"
    variant: str = "correct"
    expected_error: object = None

    @property
    def position(self):
        return self.material.position

    def state_length(self):
        if self.state_capacity == "full":
            return (WINDOW - 1) * self.material.shape[3] + FULL_STATE_PAD
        return min(self.position + 1, WINDOW - 1) * self.material.shape[3]

    def line(self):
        segments = []
        for segment_name, values, width in self.material.segments():
            if segment_name == "swa":
                values = self.state_window
            segments.append(f"{segment_name}={numeric.hexline(values, width)}")
        token = "x".join(str(value) for value in self.material.shape)
        header = (f"{VERSION} op=reuse-runtime shape={token} "
                  f"position={self.position} state={self.state_capacity} "
                  f"variant={self.variant}")
        return header + " : " + " ; ".join(segments)


def _case(name, material, *, state_window=None, state_capacity="prefix",
          variant="correct", expected_error=None):
    if state_window is None:
        state_window = tuple(material.swa)
    return StepCase(name, material, tuple(state_window), state_capacity,
                    variant, expected_error)


_EXPECTED = {}


def expected(case):
    """Reference state window, hidden and current KV of one successful step."""
    if case.expected_error is not None:
        return {"error": case.expected_error}
    key = (id(case.material), case.state_window, case.state_capacity)
    if key not in _EXPECTED:
        state = impl.Ratio1ReuseAttentionRuntimeState(
            case.position, tuple(case.state_window))
        shared = impl.Ratio1ReuseAttentionSharedHistory(
            tuple(case.material.main_packed), tuple(case.material.main_scales))
        result = impl._ratio1_reuse_attention_step(
            case.material.input, case.position, state, shared,
            case.material.selection(), case.material.params,
            shape=case.material.shape, max_precision=case.material.budget)
        window = tuple(result.state.swa_bf16)
        if case.state_capacity == "full":
            window += (SENT16,) * (case.state_length() - len(window))
        _EXPECTED[key] = {
            "state_position": result.state.next_position,
            "window": window,
            "hidden": tuple(result.attention.hidden_bf16),
            "current_kv": tuple(result.attention.current_kv_bf16),
        }
    return _EXPECTED[key]


def parse(case, line):
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {"error": match.group(1)}
    segments = line.split(" ; ")
    head = segments[0]
    if not head.startswith(OK_PREFIX + "state_position="):
        raise AssertionError(f"{case.name}: malformed response {line[:200]!r}")
    digits = head[len(OK_PREFIX + "state_position="):]
    if not re.fullmatch(r"[0-9]+", digits):
        raise AssertionError(f"{case.name}: malformed state_position")
    if len(segments) - 1 != len(FIELDS):
        raise AssertionError(f"{case.name}: response field count differs")
    counts = {"window": case.state_length(), "hidden": case.material.shape[0],
              "current_kv": case.material.shape[3]}
    result = {"state_position": int(digits)}
    for segment, name in zip(segments[1:], FIELDS):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        if not re.fullmatch(r"[0-9a-f]*", payload) or len(payload) % 4:
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + 4], 16)
                       for index in range(0, len(payload), 4))
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    return result


NUMERIC_REJECTIONS = (
    "bad-input", "bad-history", "bad-scale", "bad-sink", "bad-weight",
    "runtime-failure",
)


def _numeric_rejection(variant, base):
    params = base.params
    if variant == "bad-input":
        return _case("runtime-bad-input", dataclasses.replace(
            base, input=(fx.INF16,) + tuple(base.input[1:])),
            variant=variant, expected_error="invalid_argument")
    if variant == "bad-history":
        return _case("runtime-bad-history", base,
                     state_window=(fx.INF16,) + tuple(base.swa[1:]),
                     variant=variant, expected_error="invalid_argument")
    if variant == "bad-scale":
        material = dataclasses.replace(
            base, main_scales=(0,) + tuple(base.main_scales[1:]))
    elif variant == "bad-sink":
        material = dataclasses.replace(base, params=dataclasses.replace(
            params, sink_bits=(0x7F800000,) + tuple(params.sink_bits[1:])))
    elif variant == "bad-weight":
        wq_a = dataclasses.replace(
            params.wq_a, w_codes=(0x7F,) + tuple(params.wq_a.w_codes[1:]))
        material = dataclasses.replace(
            base, params=dataclasses.replace(params, wq_a=wq_a))
    else:
        material = base
    return _case(f"runtime-{variant}", material, variant=variant,
                 expected_error="invalid_argument")


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (3, 7, 126, 127, 128, 129):
        add(_case(f"runtime-p{position}", numeric.reuse_material(position)))
    for position in (510, 511, 512, 520):
        add(_case(f"runtime-p{position}",
                  numeric.reuse_material(position, selection_variant=1)))
    for tag, shape in (("2x64", SHAPE), ("1x64", SHAPE_SINGLE),
                       ("1x96", SHAPE_WIDE)):
        add(_case(f"runtime-shape-{tag}", numeric.reuse_material(3, shape=shape)))
    add(_case("runtime-sensitive", numeric.sensitive_material(7, distinct=True)))
    add(_case("runtime-sensitive-common", numeric.sensitive_material(7)))
    add(_case("runtime-p3-full-state", numeric.reuse_material(3),
              state_capacity="full"))
    add(_case("runtime-p128-full-state", numeric.reuse_material(128),
              state_capacity="full"))
    unselected = numeric.reuse_material(512, selection_variant=1)
    add(_case("runtime-unselected-illegal-scale", dataclasses.replace(
        unselected, main_scales=(0,) + tuple(unselected.main_scales[1:])),
        variant="unselected-illegal-scale"))

    base = numeric.reuse_material(3)
    for variant in NUMERIC_REJECTIONS:
        add(_numeric_rejection(variant, base))
    add(_case("runtime-exhaust", dataclasses.replace(base, budget=1),
              variant="exhaust", expected_error="runtime_error"))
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
    return [parse(case, line) for case, line in zip(cases, lines)]


def compare(test, label, actual, wanted):
    if isinstance(actual, int) or isinstance(wanted, int):
        test.assertEqual(actual, wanted, label)
        return
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response):
    """Assert either the designated error kind or full upper-reference equality."""
    wanted = expected(case)
    if "error" in wanted:
        test.assertEqual(response, wanted, case.name)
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
    def test_empty_state_trajectory_p0_to_p3(self):
        state_window = ()
        for position in range(4):
            case = _case(f"runtime-traj-p{position}",
                         numeric.reuse_material(position),
                         state_window=state_window)
            response = execute([case])[0]
            with self.subTest(position=position):
                check_case(self, case, response)
                self.assertEqual(response["state_position"], position + 1)
            state_window = response["window"]

    def test_window_boundaries_126_to_129(self):
        run_cases(self, [f"runtime-p{position}"
                         for position in (3, 7, 126, 127, 128, 129)])

    def test_topk_boundaries_511_512_513_521(self):
        run_cases(self, [f"runtime-p{position}"
                         for position in (510, 511, 512, 520)])

    def test_private_shapes(self):
        run_cases(self, ["runtime-shape-2x64", "runtime-shape-1x64",
                         "runtime-shape-1x96"])

    def test_full_capacity_tail_is_preserved(self):
        run_cases(self, ["runtime-p3-full-state", "runtime-p128-full-state"])

    def test_unselected_illegal_scale_succeeds(self):
        run_cases(self, ["runtime-unselected-illegal-scale"])

    def test_sensitive_material_distinguishes_outputs(self):
        distinct, common = run_cases(
            self, ["runtime-sensitive", "runtime-sensitive-common"])
        self.assertNotEqual(distinct["hidden"], common["hidden"])

    def test_numeric_rejections(self):
        run_cases(self, [f"runtime-{variant}" for variant in NUMERIC_REJECTIONS])

    def test_certification_exhaustion_is_runtime(self):
        run_cases(self, ["runtime-exhaust"])


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "runtime-p3", "runtime-p128-full-state", "runtime-sensitive",
    "runtime-unselected-illegal-scale", "runtime-bad-scale",
    "runtime-runtime-failure", "runtime-exhaust",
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
