#!/usr/bin/env python3
"""P0051 production Full indexer scalar parity through a versioned executor.

Numeric truth comes only from the reviewed ``ref/full_indexer.py`` shared core.
The executor's ordinary, trace, private-shape and natural-failure paths are
compared with the same singly-cached reference result.  No reference suite is
rerun here.

Entry points:
    python3 tests/attn/test_full_indexer_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_full_indexer_scalar.py --exe <path> --suite environment

Reusable directed API for production-mutant runs:
    import test_full_indexer_scalar as t
    case = t.FIXTURES["base-trace"]
    response = t.execute(mutant_exe, case)
    t.check(case, response)                 # success and numeric equality
    t.numeric_mismatches(case, response)    # [] only when it matches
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
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from ref import full_indexer as impl  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402
import full_indexer_numeric as numeric  # noqa: E402

EXE = None
VERSION = "full-indexer-v1"
MARKER = "P0051_FULL_INDEXER_SCALAR_CASES"
TOP_K = 512
CONTEXT = impl._CONTEXT
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error)$")
OK_RE = re.compile(rf"^{re.escape(VERSION)} ok n=(\d+)$")
TRACE_FIELDS = ("q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
                "weights_projected_bf16", "weights_scaled_bf16", "score_bf16")


@dataclasses.dataclass(frozen=True)
class Shape:
    dim: int = 32
    q_rank: int = 32
    heads: int = 2
    index_head_dim: int = 64

    def token(self):
        return f"{self.dim}x{self.q_rank}x{self.heads}x{self.index_head_dim}"


@dataclasses.dataclass(frozen=True)
class Material:
    shape: Shape
    position: int
    x: tuple
    qr: tuple
    wq_codes: tuple
    wq_scales: tuple
    weights_proj: tuple
    history_packed: tuple
    history_scales: tuple
    budget: int = 12288

    def rows(self):
        return (self.position + 1) // 2

    def capacity(self):
        return min(TOP_K, self.rows())


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = False
    variant: str = "correct"

    def line(self):
        m = self.material
        shape = m.shape
        header = (f"{VERSION} op=evaluate shape={shape.token()} "
                  f"position={m.position} trace={int(self.trace)} "
                  f"variant={self.variant} budget={m.budget}")
        return (header + " : x=" + hexline(m.x, 4)
                + " ; qr=" + hexline(m.qr, 4)
                + " ; wq_codes=" + hexline(m.wq_codes, 2)
                + " ; wq_scales=" + hexline(m.wq_scales, 2)
                + " ; weights_proj=" + hexline(m.weights_proj, 4)
                + " ; history_packed=" + hexline(m.history_packed, 2)
                + " ; history_scales=" + hexline(m.history_scales, 2))


def hexline(values, width):
    """Reject an out-of-range value before any narrowing to the wire width."""
    limit = 1 << (4 * width)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or \
                not 0 <= value < limit:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
    return "".join(f"{value:0{width}x}" for value in values)


def _material(shape, position, *, zero_history=False, offset=0):
    x, qr, history, params = numeric.fixture(
        shape.dim, shape.q_rank, shape.heads, shape.index_head_dim,
        position=position, zero_history=zero_history, offset=offset)
    return Material(shape, position, tuple(x), tuple(qr),
                    tuple(params.wq_b.w_codes), tuple(params.wq_b.scale_b),
                    tuple(params.weights_proj_bf16), tuple(history.packed),
                    tuple(history.scales))


def _distinguished(position=7):
    x, qr, history, params = numeric._distinguished_fixture(position)
    shape = Shape()
    return Material(shape, position, tuple(x), tuple(qr),
                    tuple(params.wq_b.w_codes), tuple(params.wq_b.scale_b),
                    tuple(params.weights_proj_bf16), tuple(history.packed),
                    tuple(history.scales))


def _distinguished_shape(shape, position=7):
    """Head-distinguishing material for an arbitrary private head count."""
    rows = (position + 1) // 2
    x = (0x3F80,) * shape.dim
    qr = (0x3F80,) * shape.q_rank
    weights = tuple((0x3F00 if head % 2 == 0 else 0x3F80)
                    for head in range(shape.heads) for _ in range(shape.dim))
    codes = [0] * (shape.heads * shape.index_head_dim * shape.q_rank)
    anchors = (0x38, 0x30, 0x3C, 0x40)
    for row in range(shape.heads * shape.index_head_dim):
        base = row * shape.q_rank
        block = row // 32
        for step in range(4):
            codes[base + (row * 37 + step * 101 + block * 7)
                  % shape.q_rank] = anchors[(step + block) % 4]
    scales = tuple(
        118 + ((index * 2 + 1) % 5)
        for index in range((shape.heads * shape.index_head_dim // 32)
                           * (shape.q_rank // 32)))
    history = numeric.history_fixture(rows, shape.index_head_dim, 1)
    return Material(shape, position, tuple(x), tuple(qr), tuple(codes),
                    scales, weights, tuple(history.packed),
                    tuple(history.scales))


def _negative_weights():
    base = _material(Shape(), 7)
    weights = tuple([0xBF80] * 32 + [0x3F80] * 32)
    return dataclasses.replace(base, weights_proj=weights)


def _varied_scales(material):
    """Vary FP8 block and history scale codes without changing the layout."""
    scales = tuple(116 + (index % 5) for index in range(len(material.wq_scales)))
    history = tuple(124 + (index % 5)
                    for index in range(len(material.history_scales)))
    return dataclasses.replace(material, wq_scales=scales,
                               history_scales=history)


def _weights_overflow(position=7):
    """Finite BF16 operands whose grouped product overflows binary32."""
    base = _material(Shape(), position)
    x = [0] * base.shape.dim
    x[0] = 0x7F7F
    weights = [0] * (base.shape.heads * base.shape.dim)
    weights[0] = 0x7F7F
    return dataclasses.replace(base, x=tuple(x), weights_proj=tuple(weights))


def _cert_exhaust(position=7):
    return dataclasses.replace(_material(Shape(), position), budget=1)


def _decode_inf(position=7):
    """Only the last visible row is non-finite after legal index decoding."""
    base = _material(Shape(), position)
    packed = list(base.history_packed)
    scales = list(base.history_scales)
    rows = base.rows()
    width = base.shape.index_head_dim
    last = rows - 1
    for byte in range(width // 2):
        packed[last * (width // 2) + byte] = 0x77
    for group in range(width // 32):
        scales[last * (width // 32) + group] = 254
    return dataclasses.replace(base, history_packed=tuple(packed),
                               history_scales=tuple(scales))


def _late_nan_scale(position=7):
    base = _material(Shape(), position)
    scales = list(base.history_scales)
    scales[-1] = 0xFF
    return dataclasses.replace(base, history_scales=tuple(scales))


def _replace(material, **changes):
    return dataclasses.replace(material, **changes)


def build_fixtures():
    private = Shape()
    wide = Shape(index_head_dim=96)
    fixtures = {}
    for name, shape, position, trace, zero in (
            ("base-ordinary", private, 7, False, False),
            ("base-trace", private, 7, True, False),
            ("empty-history", private, 0, True, False),
            ("single-row", private, 1, True, False),
            ("odd-position", private, 5, True, False),
            ("even-position", private, 6, True, False),
            ("wide-i96", wide, 7, True, False),
            ("count-511", private, 1021, True, False),
            ("count-512", private, 1023, True, False),
            ("count-513", private, 1025, True, False),
            ("count-513-tie", private, 1025, True, True)):
        fixtures[name] = Case(name, _material(shape, position,
                                             zero_history=zero), trace=trace)
    fixtures["negative-weights"] = Case(
        "negative-weights", _negative_weights(), trace=True)
    fixtures["distinguished-heads"] = Case(
        "distinguished-heads", _distinguished(), trace=True)
    fixtures["three-heads"] = Case(
        "three-heads", _distinguished_shape(Shape(heads=3)), trace=True)
    fixtures["wide-i96-varied"] = Case(
        "wide-i96-varied", _varied_scales(_material(wide, 7)), trace=True)
    fixtures["weights-overflow"] = Case(
        "weights-overflow", _weights_overflow(), trace=False)
    fixtures["weights-overflow-trace"] = Case(
        "weights-overflow-trace", _weights_overflow(), trace=True)
    fixtures["cert-exhaust"] = Case(
        "cert-exhaust", _cert_exhaust(), trace=False)
    fixtures["cert-exhaust-trace"] = Case(
        "cert-exhaust-trace", _cert_exhaust(), trace=True)

    def bad(name, material):
        fixtures[name] = Case(name, material, trace=True)

    bad("bad-x", _replace(_material(private, 7), x=(0x7F80,) + _material(
        private, 7).x[1:]))
    bad("bad-qr", _replace(_material(private, 7), qr=(0xFF80,) + _material(
        private, 7).qr[1:]))
    bad("bad-wq-codes", _replace(
        _material(private, 7),
        wq_codes=(0x7F,) + _material(private, 7).wq_codes[1:]))
    bad("bad-wq-scales", _replace(
        _material(private, 7),
        wq_scales=(0xFF,) + _material(private, 7).wq_scales[1:]))
    bad("bad-weights-proj", _replace(
        _material(private, 7),
        weights_proj=(0x7F80,) + _material(private, 7).weights_proj[1:]))
    bad("late-decode-inf", _decode_inf())
    bad("late-nan-scale", _late_nan_scale())
    return fixtures


FIXTURES = build_fixtures()


def _map_reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


@lru_cache(maxsize=None)
def _trace_reference(material):
    """Evaluate the reviewed core once per material, with trace enabled."""
    params = impl.FullIndexerParams(
        FP8Matrix(material.shape.heads * material.shape.index_head_dim,
                  material.shape.q_rank, material.wq_codes,
                  material.wq_scales),
        material.weights_proj,
    )
    history = impl.FullIndexerHistory(material.history_packed,
                                      material.history_scales)
    try:
        result = impl._full_indexer(
            material.x, material.qr, material.position, history, params,
            dim=material.shape.dim, q_rank=material.shape.q_rank,
            heads=material.shape.heads,
            index_head_dim=material.shape.index_head_dim,
            observe=True, max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _map_reference_error(error)}
    expected = {"output": tuple(result.output)}
    for name in TRACE_FIELDS:
        expected[name] = tuple(getattr(result, name))
    return expected


def expected_case(case):
    """Project the one cached trace reference onto an ordinary or trace case."""
    reference = _trace_reference(case.material)
    if "error" in reference:
        return {"error": reference["error"]}
    expected = {"n": len(reference["output"]), "out": reference["output"]}
    if case.trace:
        for name in TRACE_FIELDS:
            expected[name] = reference[name]
    return expected


def _expected_counts(case):
    shape = case.material.shape
    rows = case.material.rows()
    if rows == 0:
        return {"out": 0, "q_projected_bf16": 0, "q_rotated_bf16": 0,
                "q_packed": 0, "q_scales": 0, "weights_projected_bf16": 0,
                "weights_scaled_bf16": 0, "score_bf16": 0}
    return {
        "out": case.material.capacity(),
        "q_projected_bf16": shape.heads * shape.index_head_dim,
        "q_rotated_bf16": shape.heads * shape.index_head_dim,
        "q_packed": shape.heads * shape.index_head_dim // 2,
        "q_scales": shape.heads * shape.index_head_dim // 32,
        "weights_projected_bf16": shape.heads,
        "weights_scaled_bf16": shape.heads,
        "score_bf16": rows,
    }


def parse(case, line):
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {"error": match.group(1)}

    segments = line.split(" ; ")
    header = OK_RE.fullmatch(segments[0] if segments else "")
    if header is None:
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    names = ["out"] + (list(TRACE_FIELDS) if case.trace else [])
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    result = {"n": int(header.group(1))}
    counts = _expected_counts(case)
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = 8 if name == "out" else 4 if name.endswith("_bf16") else 2
        if (not re.fullmatch(r"[0-9a-f]*", payload)
                or len(payload) % width):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    return result


def execute(exe, cases, extra=(), timeout=1800):
    """Run cases through one executor and return parsed responses."""
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    if not batch:
        return []
    binary = Path(exe)
    try:
        process = subprocess.run(
            [str(binary), *extra],
            input="".join(item.line() + "\n" for item in batch),
            text=True, capture_output=True, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise AssertionError(f"cannot run executor {binary}: {error}") from error
    if process.returncode or process.stderr:
        raise AssertionError(
            f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(batch):
        raise AssertionError(
            f"expected {len(batch)} responses, got {len(lines)}")
    responses = [parse(item, line) for item, line in zip(batch, lines)]
    return responses[0] if single else responses


def execute_all(cases, extra=()):
    return execute(EXE, cases, extra=extra)


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response):
    """Assert either the contracted rejection or full numeric equality."""
    wanted = expected_case(case)
    if "error" in wanted:
        test.assertEqual(response.get("error"), wanted["error"], response)
        return
    test.assertNotIn("error", response, response)
    test.assertEqual(response["n"], wanted["n"], case.name)
    test.assertEqual(response["n"], case.material.capacity(), case.name)
    compare(test, f"{case.name}.out", response["out"], wanted["out"])
    for name in TRACE_FIELDS:
        if case.trace:
            compare(test, f"{case.name}.{name}", response[name], wanted[name])
        else:
            test.assertNotIn(name, response, case.name)
    if case.material.rows() == 0:
        test.assertEqual(response["out"], ())
        for name in TRACE_FIELDS:
            if case.trace:
                test.assertEqual(response[name], (), name)


def check(case, response):
    """Standalone numeric check for directed mutant runs."""
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    """Return differing numeric fields; raise if the case did not succeed."""
    if case.variant != "correct":
        raise AssertionError("case expects a rejection")
    wanted = expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    names = ["n", "out"] + (list(TRACE_FIELDS) if case.trace else [])
    return [name for name in names if response.get(name) != wanted[name]]


class ParityTests(unittest.TestCase):
    def test_base_ordinary_and_trace_match_reference(self):
        for name in ("base-ordinary", "base-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                check_case(self, case, execute_all([case])[0])

    def test_trace_reuses_the_ordinary_result(self):
        ordinary = FIXTURES["base-ordinary"]
        traced = FIXTURES["base-trace"]
        responses = execute_all([ordinary, traced])
        check_case(self, ordinary, responses[0])
        check_case(self, traced, responses[1])
        self.assertEqual(responses[0]["out"], responses[1]["out"])

    def test_empty_single_and_visibility(self):
        names = ("empty-history", "single-row", "odd-position",
                 "even-position")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                expected_rows = case.material.rows()
                self.assertEqual(len(response.get("score_bf16", ())),
                                 expected_rows if case.trace else 0)
                self.assertEqual(response["n"],
                                 min(TOP_K, expected_rows))
                if expected_rows:
                    self.assertLessEqual(len(response["out"]), expected_rows)

    def test_private_i96_tail_and_packing(self):
        for name in ("wide-i96", "wide-i96-varied"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                shape = case.material.shape
                self.assertEqual(len(response["q_projected_bf16"]),
                                 shape.heads * shape.index_head_dim)
                self.assertEqual(len(response["q_packed"]),
                                 shape.heads * shape.index_head_dim // 2)
                self.assertEqual(len(response["q_scales"]),
                                 shape.heads * shape.index_head_dim // 32)
        varied = FIXTURES["wide-i96-varied"].material
        self.assertGreater(len(set(varied.wq_scales)), 1)
        self.assertGreater(len(set(varied.history_scales)), 1)

    def test_three_heads_are_independent(self):
        case = FIXTURES["three-heads"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        shape = case.material.shape
        self.assertEqual(shape.heads, 3)
        self.assertEqual(len(response["weights_projected_bf16"]), 3)
        width = shape.index_head_dim
        heads = [response["q_projected_bf16"][head * width:(head + 1) * width]
                 for head in range(3)]
        self.assertNotEqual(heads[0], heads[1])
        self.assertNotEqual(heads[1], heads[2])

    def test_visible_counts_511_512_513_and_real_truncation(self):
        cases = [FIXTURES[name] for name in
                 ("count-511", "count-512", "count-513")]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                rows = case.material.rows()
                selected = response["out"]
                self.assertEqual(len(response["score_bf16"]), rows)
                self.assertEqual(len(selected), min(TOP_K, rows))
                self.assertEqual(selected, tuple(sorted(set(selected))))
                self.assertTrue(all(0 <= slot < rows for slot in selected))
                if rows > TOP_K:
                    self.assertEqual(len(set(selected)), TOP_K)
                    self.assertEqual(len(set(range(rows)) - set(selected)),
                                     rows - TOP_K)

    def test_full_topk_ties_select_lowest_slots(self):
        case = FIXTURES["count-513-tie"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(set(response["score_bf16"]), {0})
        self.assertEqual(response["out"], tuple(range(TOP_K)))
        self.assertNotIn(TOP_K, response["out"])

    def test_negative_and_distinguished_heads(self):
        negative = FIXTURES["negative-weights"]
        distinguished = FIXTURES["distinguished-heads"]
        responses = execute_all([negative, distinguished])
        for case, response in zip((negative, distinguished), responses):
            with self.subTest(case=case.name):
                check_case(self, case, response)
        self.assertTrue(responses[0]["weights_scaled_bf16"][0] & 0x8000)
        self.assertFalse(responses[0]["weights_scaled_bf16"][1] & 0x8000)
        width = negative.material.shape.index_head_dim
        self.assertNotEqual(responses[1]["q_projected_bf16"][:width],
                            responses[1]["q_projected_bf16"][width:2 * width])
        self.assertNotEqual(responses[1]["weights_projected_bf16"][0],
                            responses[1]["weights_projected_bf16"][1])


REJECTIONS = ("bad-x", "bad-qr", "bad-wq-codes", "bad-wq-scales",
              "bad-weights-proj", "late-decode-inf", "late-nan-scale")
NUMERIC_FAILURES = ("weights-overflow", "weights-overflow-trace",
                    "cert-exhaust", "cert-exhaust-trace")


class RejectionTests(unittest.TestCase):
    def test_nonfinite_and_nan_coded_payloads_are_rejected(self):
        cases = [FIXTURES[name] for name in REJECTIONS]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                self.assertEqual(expected_case(case).get("error"),
                                 "invalid_argument")
                check_case(self, case, response)

    def test_numeric_domain_and_certification_failures(self):
        cases = [FIXTURES[name] for name in NUMERIC_FAILURES]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                self.assertIn(expected_case(case).get("error"), ERROR_KINDS)
                check_case(self, case, response)


MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = ("base-trace", "empty-history", "single-row",
                     "wide-i96-varied", "three-heads", "negative-weights",
                     "count-513-tie") + REJECTIONS + NUMERIC_FAILURES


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
        description="P0051 production Full indexer scalar acceptance")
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
