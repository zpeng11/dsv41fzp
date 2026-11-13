#!/usr/bin/env python3
"""P0055 production driver for ratio-1 index rows and candidate retrieval.

Drives tests/attn/candidate_indexer_exec.cpp, which links the production
df_attn.  Numeric truth comes only from the reviewed ``ref/ratio1_index_k.py``
and ``ref/candidate_indexer.py`` cores; one trace evaluation is cached per
material and shared by the ordinary and observing responses.

Suites (selectable with --suite, and --case <token> for single-method
selection):
  parity       row, retrieval and pure block selection versus ref, the
               row-to-retrieval handoff, numeric rejection and certification
               exhaustion with the ref's error class
  environment  a representative batch, including subnormal latent rows and
               subnormal scores, is identical under every MXCSR
               rounding/FTZ/DAZ mode and sticky state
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

import candidate_indexer_fixture as fixture  # noqa: E402
import full_indexer_numeric as fin  # noqa: E402
from ref import candidate_indexer as candidate_ref  # noqa: E402
from ref import ratio1_index_k as row_ref  # noqa: E402
from ref.fp8_linear import fp8_linear  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.mhc import rms_norm  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

TOP_K = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048

ROW_FORMAL_FIELDS = ("packed", "scales", "row_position")
ROW_TRACE_FIELDS = ("projected_bf16", "latent_bf16", "index_projected_bf16",
                    "index_normalized_bf16", "index_rotated_bf16")
INDEX_FORMAL_FIELDS = ("selected", "blocks", "pool_position", "visible_rows")
INDEX_TRACE_FIELDS = ("q_projected_bf16", "q_rotated_bf16", "q_packed",
                      "q_scales", "weights_projected_bf16",
                      "weights_scaled_bf16", "score_bf16", "block_score_bf16")
POOL_FIELDS = ("block_score_bf16", "blocks")
SCALAR_FIELDS = frozenset(("row_position", "pool_position", "visible_rows"))
FIELD_WIDTH = {"packed": 2, "scales": 2, "q_packed": 2, "q_scales": 2,
               "selected": 8, "blocks": 8}


class HarnessError(Exception):
    """Any executor protocol violation; never a test skip."""


@dataclasses.dataclass(frozen=True)
class RowShape:
    dim: int = 32
    head_dim: int = 64
    index_head_dim: int = 96


@dataclasses.dataclass(frozen=True)
class IndexShape:
    dim: int = 32
    q_rank: int = 32
    heads: int = 2
    index_head_dim: int = 64


@dataclasses.dataclass(frozen=True)
class RowMaterial:
    shape: RowShape
    position: int
    x: tuple
    wkv: tuple
    norm: tuple
    wk: tuple
    k_norm: tuple
    budget: int = 12288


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
    budget: int = 12288

    @property
    def rows(self):
        return self.position + 1

    @property
    def block_count(self):
        return (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE


@dataclasses.dataclass(frozen=True)
class PoolMaterial:
    visible_rows: int
    score_bf16: tuple = None
    source_case: str = None

    @property
    def block_count(self):
        return (self.visible_rows + BLOCK_SIZE - 1) // BLOCK_SIZE


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    op: str
    material: object
    trace: bool = False
    expected_error: str = None


def _row_material(position=7, *, shape=RowShape(), offset=0, zero=False):
    if zero:
        x, position, params = fixture.ratio1_zero_fixture(
            dim=shape.dim, head_dim=shape.head_dim,
            index_head_dim=shape.index_head_dim, position=position)
    else:
        x, position, params = fixture.ratio1_fixture(
            dim=shape.dim, head_dim=shape.head_dim,
            index_head_dim=shape.index_head_dim, position=position,
            offset=offset)
    return RowMaterial(
        shape, position, tuple(x), tuple(params.wkv_weight_bf16),
        tuple(params.norm_weight_bf16), tuple(params.wk_weight_bf16),
        tuple(params.k_norm_weight_bf16))


def _index_material(position=7, *, shape=IndexShape(), offset=0, zero=False,
                    distinguished=False):
    if zero:
        x, qr, position, history, params = fixture.candidate_zero_fixture(
            dim=shape.dim, q_rank=shape.q_rank, heads=shape.heads,
            index_head_dim=shape.index_head_dim, position=position)
    elif distinguished:
        x, qr, position, history, params = \
            fixture.candidate_distinguished_fixture(
                dim=shape.dim, q_rank=shape.q_rank, heads=shape.heads,
                index_head_dim=shape.index_head_dim, position=position)
    else:
        x, qr, position, history, params = fixture.candidate_fixture(
            dim=shape.dim, q_rank=shape.q_rank, heads=shape.heads,
            index_head_dim=shape.index_head_dim, position=position,
            offset=offset)
    return IndexMaterial(
        shape, position, tuple(x), tuple(qr), tuple(params.wq_b.w_codes),
        tuple(params.wq_b.scale_b), tuple(params.weights_proj_bf16),
        tuple(history.packed), tuple(history.scales))


def _negative_index_material(position=7):
    base = _index_material(position)
    weights = tuple(0xBF80 if index % 3 == 0 else 0x3F80
                    for index in range(len(base.weights_proj)))
    return dataclasses.replace(base, weights_proj=weights)


def _subnormal_row(position=7):
    """A 2**-129 norm gain lands the latent and index projection in subnormals."""
    base = _row_material(position, offset=position)
    return dataclasses.replace(base, norm=(0x0010,) * len(base.norm))


def _subnormal_index(position=7):
    """2**-125 mixing weights land scaled weights and scores in subnormals."""
    base = _index_material(position, offset=position)
    weights = tuple(((0x0100 if value & 0x7FFF else 0) | (value & 0x8000))
                    for value in base.weights_proj)
    return dataclasses.replace(base, weights_proj=weights)


def _decode_inf(material):
    packed = list(material.history_packed)
    scales = list(material.history_scales)
    packed_stride = material.shape.index_head_dim // 2
    scale_stride = material.shape.index_head_dim // 32
    last = material.rows - 1
    for byte in range(packed_stride):
        packed[last * packed_stride + byte] = 0x77
    for group in range(scale_stride):
        scales[last * scale_stride + group] = 0xFE
    return dataclasses.replace(material, history_packed=tuple(packed),
                               history_scales=tuple(scales))


def _nan_scale(material):
    scales = list(material.history_scales)
    scales[-1] = 0xFF
    return dataclasses.replace(material, history_scales=tuple(scales))


def _extreme_history_scale(material):
    """Legal E8M0 scale 254 with zero codes stays finite and is accepted."""
    return dataclasses.replace(
        material,
        history_packed=(0,) * len(material.history_packed),
        history_scales=(0xFE,) * len(material.history_scales))


def _extreme_wq_scale(material):
    """Legal E8M0 scale 254 with zero FP8 codes produces finite zero scores."""
    return dataclasses.replace(
        material,
        wq_codes=(0,) * len(material.wq_codes),
        wq_scales=(0xFE,) * len(material.wq_scales))


def _overflow(material, field):
    values = list(getattr(material, field))
    values[0] = 0x7F7F
    return dataclasses.replace(material, x=(0x7F7F,) + material.x[1:],
                               **{field: tuple(values)})


def _poison(material, field, value):
    values = getattr(material, field)
    return dataclasses.replace(material, **{field: (value,) + values[1:]})


def _synthetic_scores(length):
    scores = [0x3F80] * length
    low = length % BLOCK_SIZE or BLOCK_SIZE
    scores[-low:] = [0x0000] * low
    return tuple(scores)


def _partial_tie_scores():
    scores = [0x3F80] * 19
    scores[1] = 0x4000
    scores[8], scores[9] = 0x0000, 0x8000
    scores[10], scores[11] = 0x3F80, 0x3F80
    scores[16], scores[17], scores[18] = 0xBF80, 0x8000, 0x0000
    return tuple(scores)


def _last_block_zero_tie_scores():
    """Last block's maximum is a -0/+0 tie; the other slots are negative."""
    scores = [0xBF80] * 19
    scores[16] = 0x8000
    scores[17] = 0x0000
    return tuple(scores)


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (0, 7, 8):
        material = _row_material(position=position, offset=position)
        add(Case(f"row-p{position}-trace", "row", material, trace=True))
        add(Case(f"row-p{position}-ordinary", "row", material))
    add(Case("row-zero-p7-trace", "row", _row_material(7, zero=True),
             trace=True))
    add(Case("row-subnormal-p7-trace", "row", _subnormal_row(), trace=True))
    handoff_shape = RowShape(32, 64, 64)
    for position in (0, 1):
        add(Case(f"row-handoff-p{position}", "row",
                 _row_material(position, shape=handoff_shape,
                               offset=position + 2)))

    row_base = _row_material(position=7, offset=7)
    for field in ("x", "wkv", "norm", "wk", "k_norm"):
        add(Case(f"row-bad-{field}-trace", "row",
                 _poison(row_base, field, 0x7F80), trace=True,
                 expected_error="invalid_argument"))
    add(Case("row-bad-x-ordinary", "row", _poison(row_base, "x", 0x7F80),
             expected_error="invalid_argument"))
    add(Case("row-overflow", "row", _overflow(row_base, "wkv"), trace=True,
             expected_error="invalid_argument"))
    add(Case("row-exhaust", "row", dataclasses.replace(row_base, budget=1),
             expected_error="runtime_error"))

    for position in (0, 7, 8):
        material = _index_material(position=position, offset=position)
        add(Case(f"index-p{position}-trace", "index", material, trace=True))
        add(Case(f"index-p{position}-ordinary", "index", material))
    add(Case("index-p7-i96-trace", "index",
             _index_material(7, shape=IndexShape(index_head_dim=96),
                             offset=7), trace=True))
    for position, visible in ((510, 511), (511, 512), (512, 513)):
        material = _index_material(position=position, offset=position % 13)
        add(Case(f"index-n{visible}-trace", "index", material, trace=True))
    add(Case("index-n513-ordinary", "index",
             fixtures["index-n513-trace"].material))
    add(Case("index-distinguished-p7-trace", "index",
             _index_material(7, distinguished=True), trace=True))
    add(Case("index-negative-p7-trace", "index", _negative_index_material(7),
             trace=True))
    add(Case("index-zero-p23-trace", "index", _index_material(23, zero=True),
             trace=True))
    add(Case("index-subnormal-p7-trace", "index", _subnormal_index(),
             trace=True))
    add(Case("index-history-extreme-scale", "index",
             _extreme_history_scale(_index_material(7, offset=3)), trace=True))
    add(Case("index-wq-extreme-scale", "index",
             _extreme_wq_scale(_index_material(7, offset=4)), trace=True))

    index_base = _index_material(position=7, offset=7)
    index_bad = {
        "index-bad-x": _poison(index_base, "x", 0x7F80),
        "index-bad-qr": _poison(index_base, "qr", 0xFF80),
        "index-bad-wq-codes": _poison(index_base, "wq_codes", 0x7F),
        "index-bad-wq-scales": _poison(index_base, "wq_scales", 0xFF),
        "index-bad-weights": _poison(index_base, "weights_proj", 0x7F80),
        "index-decode-inf": _decode_inf(index_base),
        "index-nan-scale": _nan_scale(index_base),
    }
    for name, material in index_bad.items():
        add(Case(name + "-trace", "index", material, trace=True,
                 expected_error="invalid_argument"))
    add(Case("index-bad-x-ordinary", "index", index_bad["index-bad-x"],
             expected_error="invalid_argument"))
    add(Case("index-overflow", "index", _overflow(index_base, "weights_proj"),
             trace=True, expected_error="invalid_argument"))
    add(Case("index-exhaust", "index",
             dataclasses.replace(index_base, budget=1),
             expected_error="runtime_error"))

    for source in ("index-n511-trace", "index-n512-trace", "index-n513-trace",
                   "index-zero-p23-trace", "index-p7-i96-trace"):
        add(Case(f"pool-real-{source}", "pool",
                 PoolMaterial(fixtures[source].material.rows,
                              source_case=source)))

    def pool(name, scores):
        add(Case(name, "pool", PoolMaterial(len(scores), tuple(scores))))

    pool("pool-partial-ties", _partial_tie_scores())
    pool("pool-both-zeros", tuple([0x0000, 0x8000] * 9 + [0x3F80]))
    pool("pool-last-block-zero-tie", _last_block_zero_tie_scores())
    pool("pool-negative", (0x3F80,) + (0xBF80,) * 18)
    pool("pool-not-from-selection",
         tuple(0x3F80 if slot < TOP_K else 0xBF80 for slot in range(520)))
    for length in (16376, 16384, 16385, 16392):
        pool(f"pool-blocks-{length}", _synthetic_scores(length))
    return fixtures


FIXTURES = build_fixtures()


def _map_error(error):
    if isinstance(error, ArithmeticError) and not isinstance(error,
                                                              OverflowError):
        return "runtime_error"
    return "invalid_argument"


@lru_cache(maxsize=None)
def _row_reference(material):
    params = row_ref.Ratio1IndexKParams(
        material.wkv, material.norm, material.wk, material.k_norm)
    try:
        trace = row_ref._ratio1_index_k(
            material.x, material.position, params,
            dim=material.shape.dim, head_dim=material.shape.head_dim,
            index_head_dim=material.shape.index_head_dim, observe=True,
            max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"error": _map_error(error)}
    return {
        "row_position": trace.output.position,
        "packed": tuple(trace.output.packed),
        "scales": tuple(trace.output.scales),
        **{name: tuple(getattr(trace, name)) for name in ROW_TRACE_FIELDS},
    }


@lru_cache(maxsize=None)
def _index_reference(material):
    shape = material.shape
    params = FullIndexerParams(
        FP8Matrix(shape.heads * shape.index_head_dim, shape.q_rank,
                  material.wq_codes, material.wq_scales),
        material.weights_proj)
    history = FullIndexerHistory(material.history_packed,
                                 material.history_scales)
    try:
        trace = candidate_ref._candidate_indexer(
            material.x, material.qr, material.position, history, params,
            dim=shape.dim, q_rank=shape.q_rank, heads=shape.heads,
            index_head_dim=shape.index_head_dim, observe=True,
            max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"error": _map_error(error)}
    output = trace.output
    return {
        "selected": tuple(output.selected),
        "blocks": tuple(output.pool.blocks),
        "pool_position": output.pool.position,
        "visible_rows": output.pool.visible_rows,
        **{name: tuple(getattr(trace, name)) for name in INDEX_TRACE_FIELDS},
    }


def pool_scores(material):
    if material.score_bf16 is not None:
        return material.score_bf16
    return _index_reference(FIXTURES[material.source_case].material)[
        "score_bf16"]


def _reference(case):
    if case.op == "row":
        return _row_reference(case.material)
    if case.op == "index":
        return _index_reference(case.material)
    block_scores, blocks = candidate_ref._candidate_blocks(
        pool_scores(case.material))
    return {"block_score_bf16": tuple(block_scores), "blocks": tuple(blocks)}


def fields(case):
    if case.op == "row":
        return ROW_FORMAL_FIELDS + (ROW_TRACE_FIELDS if case.trace else ())
    if case.op == "index":
        return INDEX_FORMAL_FIELDS + (INDEX_TRACE_FIELDS if case.trace else ())
    return POOL_FIELDS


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
    if case.op == "row":
        shape = material.shape
        head = (f"row shape={shape.dim}x{shape.head_dim}x"
                f"{shape.index_head_dim} position={material.position}")
        payload = (("x", material.x, 4), ("wkv_weight_bf16", material.wkv, 4),
                   ("norm_weight_bf16", material.norm, 4),
                   ("wk_weight_bf16", material.wk, 4),
                   ("k_norm_weight_bf16", material.k_norm, 4))
        budget = material.budget
    elif case.op == "index":
        shape = material.shape
        head = (f"index shape={shape.dim}x{shape.q_rank}x{shape.heads}x"
                f"{shape.index_head_dim} position={material.position}")
        payload = (("x", material.x, 4), ("qr", material.qr, 4),
                   ("wq_codes", material.wq_codes, 2),
                   ("wq_scales", material.wq_scales, 2),
                   ("weights_proj_bf16", material.weights_proj, 4),
                   ("history_packed", material.history_packed, 2),
                   ("history_scales", material.history_scales, 2))
        budget = material.budget
    else:
        head = f"pool shape=- position={material.visible_rows - 1}"
        payload = (("score_bf16", pool_scores(material), 4),)
        budget = 12288
    return (f"{head} trace={int(case.trace)} budget={budget} : " +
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
        if name in SCALAR_FIELDS:
            response[name] = int(value)
            continue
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


def _qr_from_input(x):
    """Actually generate qr from x through the reviewed FP8/RMSNorm cores."""
    shape = IndexShape()
    wq_a = fin._fp8_matrix(shape.q_rank, shape.dim, 3)
    return tuple(rms_norm(fp8_linear(x, wq_a), (0x3F80,) * shape.q_rank))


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

    def test_row_positions_ordinary_and_trace(self):
        self.check_named([f"row-p{position}-{kind}" for position in (0, 7, 8)
                          for kind in ("ordinary", "trace")])

    def test_row_i96_tail_zero_and_subnormal(self):
        responses = dict(self.check_named(
            ["row-p7-trace", "row-zero-p7-trace", "row-subnormal-p7-trace"]))
        traced = responses[FIXTURES["row-p7-trace"]]
        prefix = FIXTURES["row-p7-trace"].material.shape.index_head_dim - 64
        self.assertEqual(traced["index_rotated_bf16"][:prefix],
                         traced["index_normalized_bf16"][:prefix])
        zero = responses[FIXTURES["row-zero-p7-trace"]]
        self.assertTrue(all(bits & 0x7FFF == 0
                            for bits in zero["index_rotated_bf16"]))
        self.assertTrue(any(byte & 0x88 for byte in zero["packed"]))
        subnormal = responses[FIXTURES["row-subnormal-p7-trace"]]
        self.assertTrue(any(map(subnormal16, subnormal["latent_bf16"])))

    def test_index_positions_shapes_and_counts(self):
        self.check_named(
            [f"index-p{position}-{kind}" for position in (0, 7, 8)
             for kind in ("ordinary", "trace")] +
            ["index-p7-i96-trace", "index-n511-trace", "index-n512-trace",
             "index-n513-trace", "index-n513-ordinary"])

    def test_index_distinguished_negative_zero_and_subnormal(self):
        responses = dict(self.check_named(
            ["index-distinguished-p7-trace", "index-negative-p7-trace",
             "index-zero-p23-trace", "index-subnormal-p7-trace"]))
        zero = responses[FIXTURES["index-zero-p23-trace"]]
        self.assertEqual(set(zero["score_bf16"]), {0})
        self.assertEqual(zero["selected"], tuple(range(24)))
        subnormal = responses[FIXTURES["index-subnormal-p7-trace"]]
        self.assertTrue(any(map(subnormal16, subnormal["score_bf16"])))

    def test_legal_extreme_decoder_scales_are_accepted(self):
        self.check_named(["index-history-extreme-scale",
                          "index-wq-extreme-scale"])

    def test_pool_real_and_synthetic_scores(self):
        self.check_named([name for name, case in FIXTURES.items()
                          if case.op == "pool"])

    def test_pool_is_not_derived_from_position_selection(self):
        (case, response), = self.check_named(["pool-not-from-selection"])
        selected = candidate_ref._select(case.material.score_bf16)
        from_selection = tuple(sorted({slot // BLOCK_SIZE
                                       for slot in selected}))
        self.assertNotEqual(response["blocks"], from_selection)

    def test_ordinary_and_trace_share_the_same_result(self):
        for ordinary, traced, names in (
                ("row-p7-ordinary", "row-p7-trace", ROW_FORMAL_FIELDS),
                ("index-p7-ordinary", "index-p7-trace", INDEX_FORMAL_FIELDS)):
            responses = self.check_named([ordinary, traced])
            for name in names:
                self.assertEqual(responses[0][1][name], responses[1][1][name],
                                 name)

    def test_formal_rows_and_actual_qr_feed_retrieval(self):
        history_packed, history_scales = [], []
        base = _index_material(position=0)
        for position in (0, 1):
            (row_case, row), = self.check_named([f"row-handoff-p{position}"])
            history_packed.extend(row["packed"])
            history_scales.extend(row["scales"])
            x = row_case.material.x
            material = IndexMaterial(
                IndexShape(), position, tuple(x), _qr_from_input(x),
                base.wq_codes, base.wq_scales, base.weights_proj,
                tuple(history_packed), tuple(history_scales))
            case = Case(f"handoff-candidate-p{position}", "index", material,
                        trace=True)
            response = execute([case])[0]
            check_case(self, case, response)
            self.assertEqual(response["visible_rows"], position + 1)

    def test_numeric_rejection_and_certification_exhaustion(self):
        self.check_named([name for name, case in FIXTURES.items()
                          if case.expected_error is not None])


# -------------------------------------------------------- environment suite --

MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "row-p7-trace", "row-p7-ordinary", "row-subnormal-p7-trace",
    "index-p7-trace", "index-p7-ordinary", "index-subnormal-p7-trace",
    "index-zero-p23-trace", "pool-partial-ties", "row-bad-x-trace",
    "index-nan-scale-trace", "index-exhaust",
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
