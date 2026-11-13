#!/usr/bin/env python3
"""P0056 production driver for the explicit-pool ratio-1 Reindex entry.

Drives tests/attn/reindex_indexer_exec.cpp, which links the production
df_attn.  Numeric truth comes only from the reviewed ``ref/reindex_indexer.py``
core; one trace evaluation is cached per material and shared by the ordinary
and observing responses.

Suites (selectable with --suite, and --case <token> for single-method
selection):
  parity       pooled retrieval and the shared pool selection versus ref,
               numeric rejection and certification exhaustion with the ref's
               error class
  environment  a representative batch, including subnormal scaled weights and
               scores, is identical under every MXCSR rounding/FTZ/DAZ mode and
               sticky state
"""

import argparse
import dataclasses
import os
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

import reindex_indexer_fixture as fixture  # noqa: E402
from ref import reindex_indexer as impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

TOP_K = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048

INDEX_FIELDS = ("selected",)
TRACE_FIELDS = ("q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
                "weights_projected_bf16", "weights_scaled_bf16", "pool_slots",
                "pool_score_bf16")
FIELD_WIDTH = {"q_packed": 2, "q_scales": 2, "selected": 8, "pool_slots": 8}


class HarnessError(Exception):
    """Any executor protocol violation; never a test skip."""


@dataclasses.dataclass(frozen=True)
class IndexShape:
    dim: int = 32
    q_rank: int = 32
    heads: int = 2
    index_head_dim: int = 64

    @property
    def q_width(self):
        return self.heads * self.index_head_dim


@dataclasses.dataclass(frozen=True)
class IndexMaterial:
    shape: IndexShape
    position: int
    x: tuple
    qr: tuple
    wq_codes: tuple
    wq_scales: tuple
    weights_proj: tuple
    history_packed: tuple
    history_scales: tuple
    pool_blocks: tuple
    budget: int = 12288

    @property
    def rows(self):
        return self.position + 1


@dataclasses.dataclass(frozen=True)
class PoolMaterial:
    scores: tuple
    slots: tuple


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    op: str
    material: object
    trace: bool = False
    expected_error: str = None


def _expand_blocks(blocks, rows):
    return tuple(slot for block in blocks
                 for slot in range(block * BLOCK_SIZE,
                                   min((block + 1) * BLOCK_SIZE, rows)))


def _material(position=7, *, shape=IndexShape(), zero=False, blocks=None,
              poison_rows=()):
    x, qr, _, history, pool, params = fixture.make_fixture(
        position=position, index_head_dim=shape.index_head_dim,
        heads=shape.heads, zero=zero, blocks=blocks)
    packed = list(history.packed)
    scales = list(history.scales)
    stride = shape.index_head_dim // 2
    scale_stride = shape.index_head_dim // 32
    for row in poison_rows:
        for byte in range(stride):
            packed[row * stride + byte] = 0x77
        for group in range(scale_stride):
            scales[row * scale_stride + group] = 0xFE
    return IndexMaterial(
        shape, position, tuple(x), tuple(qr), tuple(params.wq_b.w_codes),
        tuple(params.wq_b.scale_b), tuple(params.weights_proj_bf16),
        tuple(packed), tuple(scales), tuple(pool.blocks))


def _poison(material, field, value):
    values = getattr(material, field)
    return dataclasses.replace(material, **{field: (value,) + values[1:]})


def _poison_pooled_row(material, row, scale):
    packed = list(material.history_packed)
    scales = list(material.history_scales)
    stride = material.shape.index_head_dim // 2
    scale_stride = material.shape.index_head_dim // 32
    for byte in range(stride):
        packed[row * stride + byte] = 0x77
    for group in range(scale_stride):
        scales[row * scale_stride + group] = scale
    return dataclasses.replace(material, history_packed=tuple(packed),
                               history_scales=tuple(scales))


def _subnormal(material):
    """2**-125 mixing weights land scaled weights and scores in subnormals."""
    weights = tuple(((0x0100 if value & 0x7FFF else 0) | (value & 0x8000))
                    for value in material.weights_proj)
    return dataclasses.replace(material, weights_proj=weights)


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (0, 7, 8):
        material = _material(position=position)
        add(Case(f"index-p{position}-trace", "index", material, trace=True))
        add(Case(f"index-p{position}-ordinary", "index", material))
    i96 = _material(position=7, shape=IndexShape(index_head_dim=96))
    add(Case("index-p7-i96-trace", "index", i96, trace=True))
    add(Case("index-p7-i96-ordinary", "index", i96))
    for visible in (511, 512, 513):
        add(Case(f"index-n{visible}-trace", "index",
                 _material(position=visible - 1), trace=True))
    add(Case("index-n513-ordinary", "index",
             fixtures["index-n513-trace"].material))
    add(Case("index-n2049-head1-trace", "index",
             _material(position=2048, shape=IndexShape(heads=1)), trace=True))
    add(Case("index-zero-p23-trace", "index", _material(23, zero=True),
             trace=True))
    add(Case("index-subnormal-p7-trace", "index", _subnormal(_material(7)),
             trace=True))
    crop_rows = 16385
    crop_blocks = tuple(range(1, (crop_rows + BLOCK_SIZE - 1) // BLOCK_SIZE))
    add(Case("index-cropped-poison-outside-n16385-head1-trace", "index",
             _material(crop_rows - 1, shape=IndexShape(heads=1),
                       blocks=crop_blocks, poison_rows=tuple(range(8))),
             trace=True))

    base = _material(position=7)
    for name, field, value in (("x", "x", 0x7F80), ("qr", "qr", 0xFF80),
                               ("codes", "wq_codes", 0x7F),
                               ("scales", "wq_scales", 0xFF),
                               ("weights", "weights_proj", 0x7F80)):
        add(Case(f"index-bad-{name}-trace", "index",
                 _poison(base, field, value), trace=True,
                 expected_error="invalid_argument"))
    add(Case("index-bad-x-ordinary", "index", _poison(base, "x", 0x7F80),
             expected_error="invalid_argument"))
    add(Case("index-pooled-nan-scale-trace", "index",
             _poison_pooled_row(base, 7, 0xFF), trace=True,
             expected_error="invalid_argument"))
    add(Case("index-pooled-infinite-trace", "index",
             _poison_pooled_row(base, 7, 0xFE), trace=True,
             expected_error="invalid_argument"))
    add(Case("index-overflow", "index",
             _poison(_poison(base, "x", 0x7F7F), "weights_proj", 0x7F7F),
             trace=True, expected_error="invalid_argument"))
    add(Case("index-exhaust", "index", dataclasses.replace(base, budget=1),
             expected_error="runtime_error"))

    cropped = _expand_blocks(range(1, 2049), 16385)
    add(Case("pool-synthetic-n16385-cropped", "pool",
             PoolMaterial((0x0000,) * len(cropped), cropped)))
    slots = tuple(range(10, 523))
    add(Case("pool-k512-all-tie", "pool", PoolMaterial((0x0000,) * 513, slots)))
    add(Case("pool-k512-signed-zero", "pool",
             PoolMaterial((0x8000,) * 513, slots)))
    add(Case("pool-k512-negative-boundary", "pool",
             PoolMaterial((0xBF80,) * 512 + (0x3F80,), slots)))
    mapping_slots = tuple(range(0, 8)) + tuple(range(16, 1032))
    add(Case("pool-nonidentity-mapping", "pool", PoolMaterial(
        tuple(0x3F80 if index < 8 or 16 <= index < 528 else 0x0000
              for index in range(len(mapping_slots))), mapping_slots)))
    add(Case("pool-small-a7", "pool",
             PoolMaterial((0x3F80,) * 7, tuple(range(7)))))
    return fixtures


FIXTURES = build_fixtures()


def _map_error(error):
    if isinstance(error, ArithmeticError) and not isinstance(error,
                                                              OverflowError):
        return "runtime_error"
    return "invalid_argument"


@lru_cache(maxsize=None)
def _index_reference(material):
    shape = material.shape
    params = FullIndexerParams(
        FP8Matrix(shape.q_width, shape.q_rank, material.wq_codes,
                  material.wq_scales),
        material.weights_proj)
    try:
        trace = impl._reindex_indexer(
            material.x, material.qr, material.position,
            FullIndexerHistory(material.history_packed,
                               material.history_scales),
            CandidatePool(material.position, material.rows,
                          material.pool_blocks),
            params, dim=shape.dim, q_rank=shape.q_rank, heads=shape.heads,
            index_head_dim=shape.index_head_dim, observe=True,
            max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"error": _map_error(error)}
    return {"selected": tuple(trace.output),
            **{name: tuple(getattr(trace, name)) for name in TRACE_FIELDS}}


def _reference(case):
    if case.op == "pool":
        return {"selected": tuple(impl._select_pool(case.material.scores,
                                                    case.material.slots))}
    return _index_reference(case.material)


def fields(case):
    return INDEX_FIELDS + (TRACE_FIELDS if case.trace else ())


def expected_case(case):
    reference = _reference(case)
    if case.expected_error is not None:
        return {"error": case.expected_error}
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: reviewed reference failed: {reference['error']}")
    return {name: reference[name] for name in fields(case)}


# ---------------------------------------------------------------- protocol ---

def _hex(values, width):
    mask = (1 << (4 * width)) - 1
    return "".join(f"{value & mask:0{width}x}" for value in values)


def request_line(case):
    material = case.material
    if case.op == "pool":
        return (f"pool shape=- position=0 trace=0 budget=12288 : "
                f"score_bf16={_hex(material.scores, 4)} ; "
                f"pool_slots={_hex(material.slots, 8)}")
    shape = material.shape
    payload = (("x", material.x, 4), ("qr", material.qr, 4),
               ("wq_codes", material.wq_codes, 2),
               ("wq_scales", material.wq_scales, 2),
               ("weights_proj_bf16", material.weights_proj, 4),
               ("history_packed", material.history_packed, 2),
               ("history_scales", material.history_scales, 2),
               ("pool_blocks", material.pool_blocks, 8))
    return (f"index shape={shape.dim}x{shape.q_rank}x{shape.heads}x"
            f"{shape.index_head_dim} position={material.position} "
            f"trace={int(case.trace)} budget={material.budget} : " +
            " ; ".join(f"{name}={_hex(values, width)}"
                       for name, values, width in payload))


def parse_response(case, line):
    if line in ("err kind=invalid_argument", "err kind=runtime_error"):
        return {"error": line.split("=", 1)[1]}
    segments = line.split(" ; ")
    names = fields(case)
    if segments[0] != "ok" or len(segments) - 1 != len(names):
        raise HarnessError(f"{case.name}: malformed response {line[:200]!r}")
    response = {}
    for name, segment in zip(names, segments[1:]):
        key, _, value = segment.partition("=")
        if key != name:
            raise HarnessError(f"{case.name}: field order differs at {key!r}")
        width = FIELD_WIDTH.get(name, 4)
        if len(value) % width:
            raise HarnessError(f"{case.name}: malformed {name} encoding")
        values = [int(value[index:index + width], 16)
                  for index in range(0, len(value), width)]
        if width == 8:
            values = [raw - (1 << 32) if raw & 0x80000000 else raw
                      for raw in values]
        response[name] = tuple(values)
    return response


EXE = None


def execute(cases, extra_args=()):
    payload = "".join(request_line(case) + "\n" for case in cases)
    process = subprocess.run([str(EXE), *extra_args], input=payload,
                             capture_output=True, text=True, timeout=1800)
    if process.returncode or process.stderr:
        raise HarnessError(
            f"executor exited {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise HarnessError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse_response(case, line) for case, line in zip(cases, lines)]


def run_named(names, extra_args=()):
    cases = [FIXTURES[name] for name in names]
    return list(zip(cases, execute(cases, extra_args)))


def check_case(test, case, response):
    wanted = expected_case(case)
    if "error" in wanted:
        test.assertEqual(response, wanted, case.name)
        test.assertEqual(_reference(case).get("error"), wanted["error"],
                         f"{case.name}: ref class differs")
        return
    test.assertNotIn("error", response, case.name)
    for name, target in wanted.items():
        test.assertEqual(response[name], target, f"{case.name}.{name}")


def subnormal16(bits):
    return (bits & 0x7F80) == 0 and (bits & 0x007F) != 0


# ------------------------------------------------------------- parity suite --

class ParityTests(unittest.TestCase):
    def check_named(self, names):
        responses = run_named(names)
        for case, response in responses:
            with self.subTest(case=case.name):
                check_case(self, case, response)
        return responses

    def test_small_positions_and_i96(self):
        self.check_named([f"index-p{position}-{kind}"
                          for position in (0, 7, 8)
                          for kind in ("ordinary", "trace")] +
                         ["index-p7-i96-trace", "index-p7-i96-ordinary"])

    def test_selection_counts_511_512_513_and_long_n2049(self):
        for case, response in self.check_named(
                ["index-n511-trace", "index-n512-trace", "index-n513-trace",
                 "index-n513-ordinary", "index-n2049-head1-trace"]):
            self.assertEqual(len(response["selected"]),
                             min(TOP_K, case.material.rows))

    def test_zero_material_keeps_current_row_visible(self):
        (_, response), = self.check_named(["index-zero-p23-trace"])
        self.assertEqual(set(response["pool_score_bf16"]), {0})
        self.assertEqual(response["selected"], tuple(range(24)))
        self.assertIn(23, response["pool_slots"])

    def test_subnormal_mixing_weights(self):
        (_, response), = self.check_named(["index-subnormal-p7-trace"])
        self.assertTrue(any(map(subnormal16, response["pool_score_bf16"])))

    def test_cropped_pool_ignores_outside_invalid_payload(self):
        (_, response), = self.check_named(
            ["index-cropped-poison-outside-n16385-head1-trace"])
        self.assertEqual(response["pool_slots"], tuple(range(8, 16385)))

    def test_ordinary_and_trace_share_the_same_result(self):
        for ordinary, traced in (("index-p7-ordinary", "index-p7-trace"),
                                 ("index-n513-ordinary", "index-n513-trace")):
            responses = self.check_named([ordinary, traced])
            self.assertEqual(responses[0][1]["selected"],
                             responses[1][1]["selected"])

    def test_pool_shared_core_global_mapping(self):
        for case, response in self.check_named(
                [name for name, case in FIXTURES.items() if case.op == "pool"]):
            self.assertTrue(set(response["selected"]) <=
                            set(case.material.slots))

    def test_numeric_rejection_and_certification_exhaustion(self):
        self.check_named([name for name, case in FIXTURES.items()
                          if case.expected_error is not None])


# -------------------------------------------------------- environment suite --

MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "index-p7-trace", "index-p7-ordinary", "index-subnormal-p7-trace",
    "index-zero-p23-trace", "pool-nonidentity-mapping", "index-bad-x-trace",
    "index-pooled-nan-scale-trace", "index-exhaust",
)


class EnvironmentTests(unittest.TestCase):
    def test_results_are_identical_under_every_mxcsr_mode(self):
        baseline = run_named(ENVIRONMENT_CASES)
        for case, response in baseline:
            check_case(self, case, response)
        for mode in MXCSR_MODES:
            for status in MXCSR_STATUSES:
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(
                        run_named(ENVIRONMENT_CASES,
                                  (f"--mxcsr={mode}", f"--status={status}")),
                        baseline)


# ------------------------------------------------------------------- main ----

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
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls)
                               for cls in SUITES[args.suite])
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
