#!/usr/bin/env python3
"""P0055 joint production driver for ratio-1 rows and candidate retrieval.

Numeric truth comes only from the reviewed ``ref/ratio1_index_k.py`` and
``ref/candidate_indexer.py`` cores.  One trace evaluation is cached per material
and shared by the ordinary response, the observing response and every
``--exe`` executable.  The accepted independent Python suites are never rerun
here.

The executor wire is ``candidate-indexer-v1``: one request and one response per
line, a fixed seven-token header, `` ; `` separated fields and lowercase
contiguous hex.  ``CandidateIndexerWire`` is the only place that knows that
syntax; material, expected values, checks and raw-artifact capture stay
independent of it.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import time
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

MARKER = "P0055_CANDIDATE_INDEXER_SCALAR_CASES"
SUMMARY_MARKER = "P0055_CANDIDATE_INDEXER_SCALAR_CASES_SUMMARY"
DRIVER_PATH = Path(__file__).resolve()
VERSION = "candidate-indexer-v1"
MAX_REQUEST_BYTES = 32 * 1024 * 1024
CONTEXT = 1_048_576
TOP_K = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
CASE_VARIANTS = ("correct", "short-out", "alias-work")
FLAGS = ("workspace_changed", "formal_changed", "trace_changed",
         "readonly_changed", "tails_intact", "mxcsr_changed")

ROW_TRACE_FIELDS = (
    "projected_bf16", "latent_bf16", "index_projected_bf16",
    "index_normalized_bf16", "index_rotated_bf16",
)
INDEX_TRACE_FIELDS = (
    "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "score_bf16",
    "block_score_bf16",
)
ROW_FORMAL_FIELDS = ("packed", "scales", "row_position")
INDEX_FORMAL_FIELDS = ("selected", "blocks", "pool_position", "visible_rows",
                       "block_count")
POOL_FORMAL_FIELDS = ("block_score_bf16", "blocks", "pool_position",
                      "visible_rows", "block_count")
SCALAR_FIELDS = frozenset(("row_position", "pool_position", "visible_rows",
                           "block_count"))

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SOURCE_IDENTITIES = {}
EXE_IDENTITIES = {}
_INVOCATION_COUNTER = itertools.count()
HANDOFF_REGISTRY = {}


def _digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _digest(path):
    return _digest_bytes(Path(path).read_bytes())


DEFAULT_IDENTITY_PATHS = (
    DRIVER_PATH,
    ROOT / "ref" / "ratio1_index_k.py",
    ROOT / "ref" / "candidate_indexer.py",
    ROOT / "ref" / "full_indexer.py",
    ROOT / "tests" / "attn" / "candidate_indexer_fixture.py",
    ROOT / "tests" / "attn" / "full_indexer_numeric.py",
    ROOT / "tests" / "attn" / "full_indexer_expected.py",
)


def _identity_map(paths):
    identities = {}
    for path in paths:
        candidate = Path(path)
        if not candidate.is_file():
            raise AssertionError(f"identity source is missing: {candidate}")
        identities[str(candidate.resolve())] = _digest(candidate)
    return identities


def _exe_identity(path):
    candidate = Path(path)
    return _digest(candidate) if candidate.is_file() else None


def _exe_identities(paths):
    return {str(Path(path).resolve()): _exe_identity(path) for path in paths}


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

    @property
    def packed_length(self):
        return self.shape.index_head_dim // 2

    @property
    def scales_length(self):
        return self.shape.index_head_dim // 32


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
    def selected_capacity(self):
        return min(TOP_K, self.rows)

    @property
    def block_count(self):
        return (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE

    @property
    def block_capacity(self):
        return min(TOPK_BLOCKS, self.block_count)


@dataclasses.dataclass(frozen=True)
class PoolMaterial:
    visible_rows: int
    score_bf16: tuple = None
    block_size: int = BLOCK_SIZE
    topk_blocks: int = TOPK_BLOCKS
    synthetic: bool = True
    source_case: str = None

    @property
    def block_count(self):
        return (self.visible_rows + self.block_size - 1) // self.block_size

    @property
    def block_capacity(self):
        return min(self.topk_blocks, self.block_count)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    op: str
    material: object
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    register: str = None
    note: str = ""

    @property
    def rejection(self):
        return self.expected_error is not None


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


def _decode_inf(material):
    packed = list(material.history_packed)
    scales = list(material.history_scales)
    rows = material.rows
    packed_stride = material.shape.index_head_dim // 2
    scale_stride = material.shape.index_head_dim // 32
    last = rows - 1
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


def _overflow_row(position=7):
    base = _row_material(position=position, offset=position)
    x = list(base.x)
    wkv = list(base.wkv)
    x[0] = 0x7F7F
    wkv[0] = 0x7F7F
    return dataclasses.replace(base, x=tuple(x), wkv=tuple(wkv))


def _overflow_index(position=7):
    base = _index_material(position=position, offset=position)
    x = list(base.x)
    weights = list(base.weights_proj)
    x[0] = 0x7F7F
    weights[0] = 0x7F7F
    return dataclasses.replace(base, x=tuple(x), weights_proj=tuple(weights))


def _synthetic_scores(length, *, default=0x3F80, latest_low=False):
    scores = [default] * length
    if latest_low:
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


def _negative_pool_scores():
    scores = [0xBF80] * 19
    scores[0] = 0x3F80
    return tuple(scores)


def _last_block_zero_tie_scores():
    """Last block's maximum is a -0/+0 tie; the other slots are negative."""
    scores = [0xBF80] * 19
    scores[16] = 0x8000
    scores[17] = 0x0000
    return tuple(scores)


def _not_from_selection_scores():
    return tuple(0x3F80 if slot < TOP_K else 0xBF80 for slot in range(520))


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    # Ratio-1 rows: representative 32/64/96 positions and ordinary/trace pairs.
    for position in (0, 7, 8):
        material = _row_material(position=position, offset=position)
        add(Case(f"row-p{position}-trace", "row", material, trace=True))
        add(Case(f"row-p{position}-ordinary", "row", material, trace=False))
    add(Case("row-zero-p7-trace", "row",
             _row_material(position=7, zero=True), trace=True))

    # Two-step handoff rows share the retrieval index width (I=64).
    handoff_row_shape = RowShape(32, 64, 64)
    for position in (0, 1):
        material = _row_material(position=position, shape=handoff_row_shape,
                                 offset=position + 2)
        add(Case(f"row-handoff-p{position}", "row", material, trace=False,
                 register=f"handoff-p{position}"))

    row_base = _row_material(position=7, offset=7)
    row_bad = {
        "row-bad-x": dataclasses.replace(
            row_base, x=(0x7F80,) + row_base.x[1:]),
        "row-bad-wkv": dataclasses.replace(
            row_base, wkv=(0x7F80,) + row_base.wkv[1:]),
        "row-bad-norm": dataclasses.replace(
            row_base, norm=(0x7F80,) + row_base.norm[1:]),
        "row-bad-wk": dataclasses.replace(
            row_base, wk=(0x7F80,) + row_base.wk[1:]),
        "row-bad-k-norm": dataclasses.replace(
            row_base, k_norm=(0x7F80,) + row_base.k_norm[1:]),
    }
    for name, material in row_bad.items():
        add(Case(name + "-trace", "row", material, trace=True,
                 expected_error="invalid_argument"))
    add(Case("row-bad-x-ordinary", "row", row_bad["row-bad-x"],
             trace=False, expected_error="invalid_argument"))
    add(Case("row-bad-position", "row",
             dataclasses.replace(row_base, position=CONTEXT), trace=True,
             expected_error="invalid_argument"))
    add(Case("row-short-out", "row", row_base, trace=True,
             variant="short-out", expected_error="invalid_argument"))
    add(Case("row-alias-work", "row", row_base, trace=True,
             variant="alias-work", expected_error="invalid_argument"))
    add(Case("row-overflow", "row", _overflow_row(), trace=True,
             expected_error="invalid_argument", external=False))
    add(Case("row-exhaust", "row",
             dataclasses.replace(row_base, budget=1), trace=False,
             expected_error="runtime_error", external=False))

    # Candidate retrieval: small positions and real N=511/512/513 scoring.
    for position in (0, 7, 8):
        material = _index_material(position=position, offset=position)
        add(Case(f"index-p{position}-trace", "index", material, trace=True))
        add(Case(f"index-p{position}-ordinary", "index", material,
                 trace=False))
    add(Case("index-p7-i96-trace", "index",
             _index_material(position=7, shape=IndexShape(index_head_dim=96),
                             offset=7), trace=True))
    for position, visible in ((510, 511), (511, 512), (512, 513)):
        material = _index_material(position=position, offset=position % 13)
        add(Case(f"index-n{visible}-trace", "index", material, trace=True))
        if visible == 513:
            add(Case("index-n513-ordinary", "index", material, trace=False))
    add(Case("index-distinguished-p7-trace", "index",
             _index_material(7, distinguished=True), trace=True))
    add(Case("index-negative-p7-trace", "index",
             _negative_index_material(7), trace=True))
    add(Case("index-zero-p23-trace", "index",
             _index_material(23, zero=True), trace=True))
    add(Case("index-history-extreme-scale", "index",
             _extreme_history_scale(_index_material(7, offset=3)), trace=True))
    add(Case("index-wq-extreme-scale", "index",
             _extreme_wq_scale(_index_material(7, offset=4)), trace=True))

    index_base = _index_material(position=7, offset=7)
    index_bad = {
        "index-bad-x": dataclasses.replace(
            index_base, x=(0x7F80,) + index_base.x[1:]),
        "index-bad-qr": dataclasses.replace(
            index_base, qr=(0xFF80,) + index_base.qr[1:]),
        "index-bad-wq-codes": dataclasses.replace(
            index_base, wq_codes=(0x7F,) + index_base.wq_codes[1:]),
        "index-bad-wq-scales": dataclasses.replace(
            index_base, wq_scales=(0xFF,) + index_base.wq_scales[1:]),
        "index-bad-weights": dataclasses.replace(
            index_base, weights_proj=(0x7F80,) + index_base.weights_proj[1:]),
        "index-late-decode-inf": _decode_inf(index_base),
        "index-late-nan-scale": _nan_scale(index_base),
    }
    for name, material in index_bad.items():
        add(Case(name + "-trace", "index", material, trace=True,
                 expected_error="invalid_argument"))
    add(Case("index-bad-x-ordinary", "index", index_bad["index-bad-x"],
             trace=False, expected_error="invalid_argument"))
    add(Case("index-short-out", "index", index_base, trace=True,
             variant="short-out", expected_error="invalid_argument"))
    add(Case("index-alias-work", "index", index_base, trace=True,
             variant="alias-work", expected_error="invalid_argument"))
    add(Case("index-overflow", "index", _overflow_index(), trace=True,
             expected_error="invalid_argument", external=False))
    add(Case("index-exhaust", "index",
             dataclasses.replace(index_base, budget=1), trace=False,
             expected_error="runtime_error", external=False))

    # Pool helper: real score lists from the cached retrieval traces.
    for source in ("index-n511-trace", "index-n512-trace", "index-n513-trace",
                   "index-zero-p23-trace", "index-p7-i96-trace"):
        rows = fixtures[source].material.rows
        add(Case(f"pool-real-{source}", "pool",
                 PoolMaterial(rows, synthetic=False, source_case=source)))

    def pool(name, scores):
        add(Case(name, "pool", PoolMaterial(len(scores), tuple(scores),
                                           synthetic=True)))

    pool("pool-partial-ties", _partial_tie_scores())
    pool("pool-both-zeros", tuple([0x0000, 0x8000] * 9 + [0x3F80]))
    pool("pool-last-block-zero-tie", _last_block_zero_tie_scores())
    pool("pool-negative", _negative_pool_scores())
    pool("pool-not-from-selection", _not_from_selection_scores())
    for length in (16376, 16384, 16385, 16392):
        pool(f"pool-blocks-{length}", _synthetic_scores(
            length, latest_low=True))
    pool("pool-latest-full-low", _synthetic_scores(16384, latest_low=True))
    pool("pool-latest-unfilled-low", _synthetic_scores(
        16385, latest_low=True))

    pool_base = fixtures["pool-real-index-n513-trace"].material
    add(Case("pool-short-out", "pool", pool_base, variant="short-out",
             expected_error="invalid_argument"))
    add(Case("pool-alias-work", "pool", pool_base, variant="alias-work",
             expected_error="invalid_argument"))
    return fixtures


FIXTURES = build_fixtures()


def _map_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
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
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _map_error(error)}
    return {
        "row_position": trace.output.position,
        "packed": tuple(trace.output.packed),
        "scales": tuple(trace.output.scales),
        "projected_bf16": tuple(trace.projected_bf16),
        "latent_bf16": tuple(trace.latent_bf16),
        "index_projected_bf16": tuple(trace.index_projected_bf16),
        "index_normalized_bf16": tuple(trace.index_normalized_bf16),
        "index_rotated_bf16": tuple(trace.index_rotated_bf16),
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
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _map_error(error)}
    output = trace.output
    visible = output.pool.visible_rows
    return {
        "selected": tuple(output.selected),
        "blocks": tuple(output.pool.blocks),
        "pool_position": output.pool.position,
        "visible_rows": visible,
        "block_count": (visible + BLOCK_SIZE - 1) // BLOCK_SIZE,
        "q_projected_bf16": tuple(trace.q_projected_bf16),
        "q_rotated_bf16": tuple(trace.q_rotated_bf16),
        "q_packed": tuple(trace.q_packed),
        "q_scales": tuple(trace.q_scales),
        "weights_projected_bf16": tuple(trace.weights_projected_bf16),
        "weights_scaled_bf16": tuple(trace.weights_scaled_bf16),
        "score_bf16": tuple(trace.score_bf16),
        "block_score_bf16": tuple(trace.block_score_bf16),
    }


def pool_scores(material):
    if material.score_bf16 is not None:
        return material.score_bf16
    source = FIXTURES.get(material.source_case)
    if source is None:
        raise AssertionError(f"unknown pool source {material.source_case!r}")
    reference = _index_reference(source.material)
    if "error" in reference:
        raise AssertionError(
            f"pool source {material.source_case} does not complete")
    return reference["score_bf16"]


@lru_cache(maxsize=None)
def _pool_blocks(material):
    scores = pool_scores(material)
    if len(scores) != material.visible_rows:
        raise AssertionError("pool visible_rows must match its score list")
    return candidate_ref._candidate_blocks(scores)


def _reference_projection(reference, requested, trace_fields):
    if "error" in reference:
        raise AssertionError(
            "reviewed reference failed for a success case: "
            f"{reference['error']}")
    expected = {name: reference[name] for name in requested}
    if trace_fields:
        for name in trace_fields:
            expected[name] = reference[name]
    return expected


def expected_case(case):
    """Project the one cached reference trace onto an ordinary/trace case."""
    if case.expected_error is not None:
        return {"error": case.expected_error, "external": case.external}
    if case.op == "row":
        reference = _row_reference(case.material)
        return _reference_projection(
            reference, ROW_FORMAL_FIELDS,
            ROW_TRACE_FIELDS if case.trace else ())
    if case.op == "index":
        reference = _index_reference(case.material)
        return _reference_projection(
            reference, INDEX_FORMAL_FIELDS,
            INDEX_TRACE_FIELDS if case.trace else ())
    material = case.material
    if material.source_case is not None:
        source = FIXTURES[material.source_case]
        return _reference_projection(
            _index_reference(source.material), POOL_FORMAL_FIELDS, ())
    block_scores, blocks = _pool_blocks(material)
    return {"block_score_bf16": block_scores, "blocks": blocks,
            "pool_position": material.visible_rows - 1,
            "visible_rows": material.visible_rows,
            "block_count": material.block_count}


def expected_counts(case):
    """Field lengths independent of the wire spelling."""
    if case.op == "row":
        shape = case.material.shape
        counts = {"packed": shape.index_head_dim // 2,
                  "scales": shape.index_head_dim // 32}
        if case.trace:
            counts.update({
                "projected_bf16": shape.head_dim,
                "latent_bf16": shape.head_dim,
                "index_projected_bf16": shape.index_head_dim,
                "index_normalized_bf16": shape.index_head_dim,
                "index_rotated_bf16": shape.index_head_dim,
            })
        return counts
    if case.op == "index":
        material = case.material
        counts = {"selected": material.selected_capacity,
                  "blocks": material.block_capacity}
        if case.trace:
            shape = material.shape
            counts.update({
                "q_projected_bf16": shape.heads * shape.index_head_dim,
                "q_rotated_bf16": shape.heads * shape.index_head_dim,
                "q_packed": shape.heads * shape.index_head_dim // 2,
                "q_scales": shape.heads * shape.index_head_dim // 32,
                "weights_projected_bf16": shape.heads,
                "weights_scaled_bf16": shape.heads,
                "score_bf16": material.rows,
                "block_score_bf16": material.block_count,
            })
        return counts
    material = case.material
    return {"block_score_bf16": material.block_count,
            "blocks": material.block_capacity}


def _field_width(name):
    if name in ("selected", "blocks"):
        return 8
    if name in ("packed", "scales", "q_packed", "q_scales"):
        return 2
    return 4


def _validate_payload(name, values):
    width = _field_width(name)
    if isinstance(values, (str, bytes, bytearray)):
        raise AssertionError(f"{name}: payload is not numeric")
    if width == 8:
        low, high = -(1 << 31), (1 << 31) - 1
    else:
        low, high = 0, (1 << (4 * width)) - 1
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool) or \
                not low <= value <= high:
            raise AssertionError(
                f"{name}: value {value!r} is outside the {width}-digit domain")


def _validate_sorted_ids(case, name, values, limit):
    """Require in-range, strictly ascending (therefore unique) slot/block IDs."""
    previous = -1
    for value in values:
        if not 0 <= value < limit:
            raise AssertionError(
                f"{case.name}.{name}: ID {value} is outside [0,{limit})")
        if value <= previous:
            raise AssertionError(
                f"{case.name}.{name}: IDs are not strictly ascending")
        previous = value


def _hexline(values, width, *, signed=False):
    """Strictly format raw values without narrowing; reject out-of-domain."""
    if width == 8:
        low, high = (-(1 << 31), (1 << 31) - 1) if signed else (0, (1 << 32) - 1)
        mask = (1 << 32) - 1
    else:
        low, high = 0, (1 << (4 * width)) - 1
        mask = high
    rendered = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or \
                not low <= value <= high:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
        rendered.append(f"{value & mask:0{width}x}")
    return "".join(rendered)


class CandidateIndexerWire:
    """The reviewed ``candidate-indexer-v1`` line protocol."""

    version = VERSION

    def identity(self):
        return {"version": VERSION, "max_request_bytes": MAX_REQUEST_BYTES}

    def _shape(self, case):
        material = case.material
        if case.op == "row":
            shape = material.shape
            return f"{shape.dim}x{shape.head_dim}x{shape.index_head_dim}"
        if case.op == "index":
            shape = material.shape
            return (f"{shape.dim}x{shape.q_rank}x{shape.heads}x"
                    f"{shape.index_head_dim}")
        return f"{material.block_size}x{material.topk_blocks}"

    def _position(self, case):
        if case.op == "pool":
            return case.material.visible_rows - 1
        return case.material.position

    def _budget(self, case):
        if case.op == "pool":
            return 12288
        return case.material.budget

    def _payload(self, case):
        material = case.material
        if case.op == "row":
            shape = material.shape
            return " ; ".join((
                "x=" + _hexline(material.x, 4),
                "wkv_weight_bf16=" + _hexline(material.wkv, 4),
                "norm_weight_bf16=" + _hexline(material.norm, 4),
                "wk_weight_bf16=" + _hexline(material.wk, 4),
                "k_norm_weight_bf16=" + _hexline(material.k_norm, 4),
            ))
        if case.op == "index":
            shape = material.shape
            return " ; ".join((
                "x=" + _hexline(material.x, 4),
                "qr=" + _hexline(material.qr, 4),
                "wq_codes=" + _hexline(material.wq_codes, 2),
                "wq_scales=" + _hexline(material.wq_scales, 2),
                "weights_proj_bf16=" + _hexline(material.weights_proj, 4),
                "history_packed=" + _hexline(material.history_packed, 2),
                "history_scales=" + _hexline(material.history_scales, 2),
            ))
        return "score_bf16=" + _hexline(pool_scores(material), 4)

    def request(self, case):
        if case.op not in ("row", "index", "pool"):
            raise ValueError(f"unknown op {case.op!r}")
        if case.variant not in CASE_VARIANTS:
            raise ValueError(f"unknown variant {case.variant!r}")
        header = (f"{VERSION} op={case.op} shape={self._shape(case)} "
                  f"position={self._position(case)} trace={int(case.trace)} "
                  f"variant={case.variant} budget={self._budget(case)}")
        line = header + " : " + self._payload(case) + "\n"
        data = line.encode("utf-8")
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError("request line exceeds 32 MiB")
        return data

    @staticmethod
    def _parse_flags(tokens):
        if len(tokens) != len(FLAGS):
            raise AssertionError("response flag count differs")
        flags = {}
        for expected, token in zip(FLAGS, tokens):
            name, separator, value = token.partition("=")
            if not separator or name != expected or value not in ("0", "1"):
                raise AssertionError(f"malformed response flag {token!r}")
            flags[name] = int(value)
        return flags

    def _expected_fields(self, case):
        if case.op == "row":
            names = ["packed", "scales", "row_position"]
            if case.trace:
                names += list(ROW_TRACE_FIELDS)
            return names
        if case.op == "index":
            names = ["selected", "blocks", "pool_position", "visible_rows",
                     "block_count"]
            if case.trace:
                names += list(INDEX_TRACE_FIELDS)
            return names
        return ["block_score_bf16", "blocks", "pool_position",
                "visible_rows", "block_count"]

    def parse(self, case, line):
        if not line or line.rstrip("\n") != line or "\r" in line:
            raise AssertionError(f"{case.name}: malformed response line")
        segments = line.split(" ; ")
        tokens = segments[0].split(" ")
        if not tokens or tokens[0] != VERSION:
            raise AssertionError(f"{case.name}: protocol version differs")
        if len(tokens) < 2:
            raise AssertionError(f"{case.name}: response header is short")
        if tokens[1] == "ok":
            if len(tokens) != 3 + len(FLAGS) or not tokens[2].startswith("n="):
                raise AssertionError(f"{case.name}: success header differs")
            try:
                count = int(tokens[2][2:])
            except ValueError as error:
                raise AssertionError(
                    f"{case.name}: malformed n") from error
            if count < 0 or str(count) != tokens[2][2:]:
                raise AssertionError(f"{case.name}: non-canonical n")
            response = {"n": count}
            response.update(self._parse_flags(tokens[3:]))
        elif tokens[1] == "err":
            if len(segments) != 1:
                raise AssertionError(f"{case.name}: error has a payload")
            if len(tokens) != 3 + len(FLAGS) or \
                    tokens[2] not in ERROR_KINDS:
                raise AssertionError(f"{case.name}: error header differs")
            response = {"error": tokens[2]}
            response.update(self._parse_flags(tokens[3:]))
            return response
        else:
            raise AssertionError(f"{case.name}: unknown response status")

        segments = segments[1:]
        names = self._expected_fields(case)
        if len(segments) != len(names):
            raise AssertionError(
                f"{case.name}: field count {len(segments)} != {len(names)}")
        for expected, segment in zip(names, segments):
            name, equals, value = segment.partition("=")
            if not equals or name != expected:
                raise AssertionError(
                    f"{case.name}: field order differs at {segment!r}")
            if name in SCALAR_FIELDS:
                if not re.fullmatch(r"(?:0|[1-9][0-9]*)", value):
                    raise AssertionError(
                        f"{case.name}: malformed decimal {name}")
                response[name] = int(value)
                continue
            width = _field_width(name)
            if not re.fullmatch(r"[0-9a-f]*", value) or len(value) % width:
                raise AssertionError(
                    f"{case.name}: malformed {name} encoding")
            if width == 8:
                values = []
                for index in range(0, len(value), 8):
                    raw = int(value[index:index + 8], 16)
                    if raw & 0x80000000:
                        raw -= 1 << 32
                    values.append(raw)
                response[name] = tuple(values)
            else:
                response[name] = tuple(
                    int(value[index:index + width], 16)
                    for index in range(0, len(value), width))
        return response

    def malformed(self, case):
        """Protocol-invalid requests for the harness suite."""
        valid = self.request(case).decode("utf-8").rstrip("\n")
        head, separator, payload = valid.partition(" : ")
        tokens = head.split(" ")
        probes = [
            head.replace(VERSION, "candidate-indexer-v0", 1) + " : " + payload,
            " ".join([tokens[0], "op=other"] + tokens[2:]) + " : " + payload,
            head.replace(f"shape={self._shape(case)}", "shape=32x32x2x32", 1)
            + " : " + payload,
            head.replace(f"position={self._position(case)}", "position=-1", 1)
            + " : " + payload,
            " ".join(tokens[:4] + ["trace=2"] + tokens[5:]) + " : " + payload,
            " ".join(tokens[:5] + ["variant=bogus"] + tokens[6:])
            + " : " + payload,
            " ".join(tokens[:6] + ["budget=abc"]) + " : " + payload,
            " ".join(tokens + ["extra=1"]) + " : " + payload,
            " ".join(tokens[:-1]) + " : " + payload,
            head + " " + payload,
            valid.replace(" : ", " :  : ", 1),
            valid.replace(" : ", " ", 1),
            head + " : " + payload + " ; bogus=00",
            head + " : " + payload + " ; ",
        ]
        parts = payload.split(" ; ")
        if len(parts) > 1:
            probes.append(head + " : " + " ; ".join([parts[1], parts[0]] +
                                                    parts[2:]))
        if parts and "=" in parts[0]:
            first_name, _, first_value = parts[0].partition("=")
            if first_value:
                odd = " ; ".join([first_name + "=" + first_value[:-1]] +
                                 parts[1:])
                probes.append(head + " : " + odd)
        probes.append(head + " : " + payload.upper())
        if case.op == "pool":
            probes.append(head.replace("budget=12288", "budget=1", 1)
                          + " : " + payload)
        return tuple((probe + "\n").encode("utf-8") for probe in probes)


WIRE = CandidateIndexerWire()


def wire():
    return WIRE


def _validate_response(case, response):
    if not isinstance(response, dict):
        raise AssertionError(f"{case.name}: response is not a mapping")
    for flag in ("readonly_changed", "tails_intact", "mxcsr_changed"):
        if flag not in response:
            raise AssertionError(f"{case.name}: missing flag {flag}")
    if response["readonly_changed"] != 0:
        raise AssertionError(f"{case.name}: read-only material changed")
    if response["tails_intact"] != 1:
        raise AssertionError(f"{case.name}: output tails differ")
    if response["mxcsr_changed"] != 0:
        raise AssertionError(f"{case.name}: MXCSR changed")
    if "error" in response:
        if response.get("formal_changed") != 0:
            raise AssertionError(f"{case.name}: rejection wrote formal output")
        if response.get("trace_changed") != 0:
            raise AssertionError(f"{case.name}: rejection wrote trace output")
        if case.external and response.get("workspace_changed") != 0:
            raise AssertionError(f"{case.name}: external rejection wrote work")
        return
    if response.get("formal_changed") != 1:
        raise AssertionError(f"{case.name}: formal output was not committed")
    if response.get("trace_changed") != int(case.trace):
        raise AssertionError(f"{case.name}: trace write flag differs")
    counts = expected_counts(case)
    if case.op == "row":
        expected_n = counts["packed"]
        if response["row_position"] != case.material.position:
            raise AssertionError(f"{case.name}: row position differs")
    elif case.op == "index":
        expected_n = counts["selected"]
        if response["pool_position"] != case.material.position:
            raise AssertionError(f"{case.name}: pool position differs")
        if response["visible_rows"] != case.material.rows:
            raise AssertionError(f"{case.name}: visible rows differ")
        if response["block_count"] != case.material.block_count:
            raise AssertionError(f"{case.name}: block count differs")
    else:
        expected_n = counts["blocks"]
        if response["pool_position"] != case.material.visible_rows - 1:
            raise AssertionError(f"{case.name}: pool position differs")
        if response["visible_rows"] != case.material.visible_rows:
            raise AssertionError(f"{case.name}: visible rows differ")
        if response["block_count"] != case.material.block_count:
            raise AssertionError(f"{case.name}: block count differs")
    if response.get("n") != expected_n:
        raise AssertionError(f"{case.name}: n differs")
    for name, count in counts.items():
        if name not in response:
            raise AssertionError(f"{case.name}: missing field {name}")
        _validate_payload(name, response[name])
        if len(response[name]) != count:
            raise AssertionError(
                f"{case.name}.{name}: count {len(response[name])} != {count}")
    if case.op == "index":
        _validate_sorted_ids(case, "selected", response["selected"],
                             case.material.rows)
        _validate_sorted_ids(case, "blocks", response["blocks"],
                             case.material.block_count)
    elif case.op == "pool":
        _validate_sorted_ids(case, "blocks", response["blocks"],
                             case.material.block_count)


def parse(case, line):
    response = wire().parse(case, line)
    _validate_response(case, response)
    return response


def launch_env(exe, preload=None):
    """Apply a sanitizer runtime to one C++ subprocess, never to Python."""
    path = Path(exe).resolve()
    selected = preload
    if selected is None:
        if ASAN_PRELOAD is None or path not in ASAN_EXES:
            return None
        selected = ASAN_PRELOAD
    environment = dict(os.environ)
    inherited = environment.get("LD_PRELOAD")
    environment["LD_PRELOAD"] = (
        str(selected) + (":" + inherited if inherited else ""))
    environment.setdefault("ASAN_OPTIONS", "detect_leaks=1")
    environment.setdefault("UBSAN_OPTIONS", "print_stacktrace=1")
    return environment


class ExecutorFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _save_invocation(exe, cases, request_bytes, evidence):
    """Archive one whole executor invocation before any verdict is formed."""
    if ARTIFACTS is None:
        return None
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    exe_path = Path(exe).resolve()
    profile = "asan" if exe_path in ASAN_EXES else "plain"
    try:
        exe_hash = _digest(exe_path)
    except OSError:
        exe_hash = None
    serial = next(_INVOCATION_COUNTER)
    stem = (f"{serial:05d}-{exe_path.name}-"
            f"{(exe_hash or 'nohash')[:12]}-{profile}")
    request_path = ARTIFACTS / f"{stem}.stdin"
    stdout_path = ARTIFACTS / f"{stem}.stdout"
    stderr_path = ARTIFACTS / f"{stem}.stderr"
    meta_path = ARTIFACTS / f"{stem}.json"
    stdout_bytes = evidence.get("stdout_bytes", b"") or b""
    stderr_bytes = evidence.get("stderr_bytes", b"") or b""
    request_path.write_bytes(request_bytes)
    stdout_path.write_bytes(stdout_bytes)
    stderr_path.write_bytes(stderr_bytes)
    metadata = {
        "invocation": serial,
        "cases": [case.name for case in cases],
        "ops": [case.op for case in cases],
        "trace": [case.trace for case in cases],
        "variants": [case.variant for case in cases],
        "register": [case.register for case in cases if case.register],
        "exe": str(exe_path),
        "exe_name": exe_path.name,
        "exe_sha256": exe_hash,
        "profile": profile,
        "argv": evidence.get("argv"),
        "returncode": evidence.get("returncode"),
        "execution_error": evidence.get("execution_error"),
        "timeout": bool(evidence.get("timeout", False)),
        "protocol": wire().identity(),
        "driver": str(DRIVER_PATH),
        "driver_sha256": _digest(DRIVER_PATH),
        "sources": dict(SOURCE_IDENTITIES),
        "executables": dict(EXE_IDENTITIES),
        "stdout_sha256": _digest_bytes(stdout_bytes),
        "stderr_sha256": _digest_bytes(stderr_bytes),
        "stdin_sha256": _digest_bytes(request_bytes),
        "stdin_length": len(request_bytes),
        "stdout_length": len(stdout_bytes),
        "stderr_length": len(stderr_bytes),
        "stdin_file": str(request_path),
        "stdout_file": str(stdout_path),
        "stderr_file": str(stderr_path),
        "metadata_file": str(meta_path),
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n",
                         encoding="utf-8")
    evidence["artifacts"] = metadata
    return metadata


def _raw_probe(exe, case, request, preload=None, timeout=60):
    """Run one malformed request and archive its raw invocation evidence."""
    binary = Path(exe)
    evidence = {
        "argv": [str(binary)],
        "returncode": None,
        "stdout_bytes": b"",
        "stderr_bytes": b"",
        "execution_error": None,
        "timeout": False,
    }

    def raw(value):
        if value is None:
            return b""
        if isinstance(value, bytes):
            return value
        return value.encode()

    try:
        process = subprocess.run(
            [str(binary)], input=request, capture_output=True, timeout=timeout,
            env=launch_env(binary, preload))
        evidence.update({
            "returncode": process.returncode,
            "stdout_bytes": process.stdout or b"",
            "stderr_bytes": process.stderr or b"",
        })
    except subprocess.TimeoutExpired as error:
        evidence.update({
            "stdout_bytes": raw(getattr(error, "stdout", None)),
            "stderr_bytes": raw(getattr(error, "stderr", None)),
            "execution_error": type(error).__name__,
            "timeout": True,
        })
        _save_invocation(binary, [case], request, evidence)
        raise
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        _save_invocation(binary, [case], request, evidence)
        raise
    _save_invocation(binary, [case], request, evidence)
    return process


def raw_execution(exe, cases, preload=None, extra=(), timeout=1800):
    """Run cases through one executor and retain raw bytes before decoding."""
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    if not batch:
        return []
    request_bytes = b"".join(wire().request(case) for case in batch)
    binary = Path(exe)
    evidence = {
        "argv": [str(binary), *extra],
        "returncode": None,
        "stdout_bytes": b"",
        "stderr_bytes": b"",
        "execution_error": None,
        "timeout": False,
    }

    def raw(value):
        if value is None:
            return b""
        if isinstance(value, bytes):
            return value
        return value.encode()

    try:
        process = subprocess.run(
            [str(binary), *extra], input=request_bytes, capture_output=True,
            timeout=timeout, env=launch_env(binary, preload))
        evidence.update({
            "returncode": process.returncode,
            "stdout_bytes": process.stdout or b"",
            "stderr_bytes": process.stderr or b"",
        })
    except subprocess.TimeoutExpired as error:
        evidence.update({
            "stdout_bytes": raw(getattr(error, "stdout", None)),
            "stderr_bytes": raw(getattr(error, "stderr", None)),
            "execution_error": type(error).__name__,
            "timeout": True,
        })
        _save_invocation(binary, batch, request_bytes, evidence)
        raise ExecutorFailure(
            f"executor timed out after {timeout}s: {binary}", evidence
        ) from error
    except OSError as error:
        evidence["execution_error"] = type(error).__name__
        _save_invocation(binary, batch, request_bytes, evidence)
        raise ExecutorFailure(
            f"cannot run executor {binary}: {error}", evidence) from error

    # Save the complete invocation before return-code, stderr and parse
    # verdicts so failed or malformed runs retain their raw bytes.
    _save_invocation(binary, batch, request_bytes, evidence)
    try:
        stdout_text = evidence["stdout_bytes"].decode("utf-8")
        stderr_text = evidence["stderr_bytes"].decode("utf-8")
    except UnicodeDecodeError as error:
        evidence["execution_error"] = "UnicodeDecodeError"
        raise ExecutorFailure(
            "executor streams are not valid UTF-8", evidence) from error
    evidence.update({"stdout": stdout_text, "stderr": stderr_text})
    if process.returncode or stderr_text:
        raise ExecutorFailure(
            f"executor failed {process.returncode}: {stderr_text[-2000:]}",
            evidence)
    lines = stdout_text.splitlines()
    if len(lines) != len(batch):
        raise ExecutorFailure(
            f"expected {len(batch)} responses, got {len(lines)}", evidence)
    try:
        responses = [parse(case, line) for case, line in zip(batch, lines)]
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise ExecutorFailure(str(error), evidence) from error
    evidence["responses"] = responses
    return (responses[0] if single else responses), evidence


def execute(exe, cases, preload=None, extra=(), timeout=1800):
    return raw_execution(exe, cases, preload, extra, timeout)[0]


def response_equal(first, second):
    return set(first) == set(second) and all(
        value == second[name] for name, value in first.items())


def execute_all(cases, extra=()):
    if not EXES:
        raise AssertionError("no executor configured")
    single = isinstance(cases, Case)
    batch = [cases] if single else list(cases)
    runs = [execute(binary, batch, extra=extra) for binary in EXES]
    for index in range(len(batch)):
        for other in runs[1:]:
            if not response_equal(runs[0][index], other[index]):
                raise AssertionError(f"{batch[index].name}: executables disagree")
    return runs[0][0] if single else runs[0]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response):
    wanted = expected_case(case)
    if "error" in wanted:
        test.assertIn("error", response, response)
        allowed = wanted["error"]
        if isinstance(allowed, str):
            allowed = (allowed,)
        test.assertIn(response["error"], allowed, response)
        test.assertEqual(response.get("formal_changed"), 0, response)
        test.assertEqual(response.get("trace_changed"), 0, response)
        if wanted.get("external"):
            test.assertEqual(response.get("workspace_changed"), 0, response)
        return
    test.assertNotIn("error", response, response)
    for name, target in wanted.items():
        if name == "error":
            continue
        if name in SCALAR_FIELDS:
            test.assertEqual(response.get(name), target, f"{case.name}.{name}")
        else:
            test.assertIn(name, response, case.name)
            compare(test, f"{case.name}.{name}", response[name], target)
    for name, count in expected_counts(case).items():
        test.assertEqual(len(response[name]), count, f"{case.name}.{name}")


def check(case, response):
    """Standalone check for directed mutant runs."""
    check_case(unittest.TestCase(), case, response)


def numeric_mismatches(case, response):
    """Return differing numeric fields; raise if the case did not succeed."""
    wanted = expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    return [name for name in wanted
            if name != "error" and response.get(name) != wanted[name]]


def _qr_from_input(x):
    """Actually generate qr from x through the reviewed FP8/RMSNorm cores."""
    shape = IndexShape()
    wq_a = fin._fp8_matrix(shape.q_rank, shape.dim, 3)
    return tuple(rms_norm(fp8_linear(x, wq_a), (0x3F80,) * shape.q_rank))


class ParityTests(unittest.TestCase):
    def test_row_positions_ordinary_and_trace(self):
        names = tuple(f"row-p{position}-{kind}"
                      for position in (0, 7, 8)
                      for kind in ("ordinary", "trace"))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_row_i96_tail_and_packing(self):
        case = FIXTURES["row-p7-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        shape = case.material.shape
        self.assertEqual(shape.index_head_dim, 96)
        self.assertEqual(len(response["packed"]), shape.index_head_dim // 2)
        self.assertEqual(len(response["scales"]), shape.index_head_dim // 32)
        prefix = shape.index_head_dim - 64
        self.assertEqual(response["index_rotated_bf16"][:prefix],
                         response["index_normalized_bf16"][:prefix])

    def test_row_zero_projection(self):
        case = FIXTURES["row-zero-p7-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertTrue(all(bits & 0x7FFF == 0 for bits in
                            response["index_rotated_bf16"]))
        self.assertTrue(all(byte & 0x77 == 0 for byte in response["packed"]))
        self.assertTrue(any(byte & 0x88 for byte in response["packed"]))

    def test_index_positions_ordinary_and_trace(self):
        names = tuple(f"index-p{position}-{kind}"
                      for position in (0, 7, 8)
                      for kind in ("ordinary", "trace"))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["visible_rows"],
                                 case.material.rows)

    def test_index_i96_tail_and_packing(self):
        case = FIXTURES["index-p7-i96-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        shape = case.material.shape
        self.assertEqual(shape.index_head_dim, 96)
        self.assertEqual(len(response["q_projected_bf16"]),
                         shape.heads * shape.index_head_dim)
        self.assertEqual(len(response["q_packed"]),
                         shape.heads * shape.index_head_dim // 2)
        self.assertEqual(len(response["q_scales"]),
                         shape.heads * shape.index_head_dim // 32)

    def test_index_real_counts_511_512_513(self):
        cases = [FIXTURES[f"index-n{visible}-trace"]
                 for visible in (511, 512, 513)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                rows = case.material.rows
                self.assertEqual(len(response["score_bf16"]), rows)
                self.assertEqual(len(response["selected"]), min(TOP_K, rows))
                self.assertEqual(tuple(response["selected"]),
                                 tuple(sorted(set(response["selected"]))))
                self.assertTrue(all(0 <= slot < rows
                                    for slot in response["selected"]))
                if rows > TOP_K:
                    self.assertEqual(len(set(response["selected"])), TOP_K)
                    self.assertEqual(response["visible_rows"], rows)

    def test_index_zero_scores_are_ties(self):
        case = FIXTURES["index-zero-p23-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(set(response["score_bf16"]), {0})
        self.assertEqual(tuple(response["selected"]),
                         tuple(range(min(TOP_K, case.material.rows))))

    def test_pool_real_scores_reuse_retrieval_trace(self):
        for source in ("index-n511-trace", "index-n512-trace",
                       "index-n513-trace", "index-zero-p23-trace",
                       "index-p7-i96-trace"):
            case = FIXTURES[f"pool-real-{source}"]
            with self.subTest(case=case.name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertFalse(case.material.synthetic)
                self.assertEqual(len(response["block_score_bf16"]),
                                 case.material.block_count)

    def test_pool_block_capacity_boundaries(self):
        cases = [FIXTURES[name] for name in
                 ("pool-blocks-16376", "pool-blocks-16384",
                  "pool-blocks-16385", "pool-blocks-16392")]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                blocks = tuple(response["blocks"])
                self.assertEqual(len(blocks), case.material.block_capacity)
                self.assertEqual(blocks, tuple(sorted(set(blocks))))
                self.assertEqual(blocks, tuple(sorted(blocks)))
                self.assertIn(case.material.block_count - 1, blocks)

    def test_pool_latest_pin_for_full_and_unfilled_blocks(self):
        for name in ("pool-latest-full-low", "pool-latest-unfilled-low"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                latest = case.material.block_count - 1
                self.assertIn(latest, response["blocks"])
                self.assertEqual(response["block_score_bf16"][latest], 0x0000)

    def test_pool_partial_ties_and_both_zeros(self):
        for name in ("pool-partial-ties", "pool-both-zeros",
                     "pool-last-block-zero-tie", "pool-negative"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                check_case(self, case, execute_all([case])[0])

    def test_pool_is_not_derived_from_position_selection(self):
        case = FIXTURES["pool-not-from-selection"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        scores = case.material.score_bf16
        selected = candidate_ref._select(scores)
        from_selection = tuple(sorted({slot // BLOCK_SIZE
                                       for slot in selected}))
        self.assertEqual(len(response["blocks"]),
                         case.material.block_count)
        self.assertNotEqual(tuple(response["blocks"]), from_selection)

    def test_ordinary_and_trace_share_the_same_result(self):
        pairs = (("row-p7-ordinary", "row-p7-trace", ROW_FORMAL_FIELDS),
                 ("index-p7-ordinary", "index-p7-trace",
                  INDEX_FORMAL_FIELDS))
        for ordinary_name, traced_name, fields in pairs:
            ordinary = FIXTURES[ordinary_name]
            traced = FIXTURES[traced_name]
            responses = execute_all([ordinary, traced])
            check_case(self, ordinary, responses[0])
            check_case(self, traced, responses[1])
            for name in fields:
                self.assertEqual(responses[0][name], responses[1][name], name)

    def test_formal_rows_and_actual_qr_feed_retrieval(self):
        """Each executor produces formal rows; the first drives the shared request."""
        history_packed, history_scales = [], []
        for position in (0, 1):
            row_case = FIXTURES[f"row-handoff-p{position}"]
            row_response = execute_all([row_case])[0]
            check_case(self, row_case, row_response)
            self.assertEqual(row_response["row_position"], position)
            history_packed.extend(row_response["packed"])
            history_scales.extend(row_response["scales"])

            x = row_case.material.x
            qr = _qr_from_input(x)
            base = _index_material(position=0)
            material = IndexMaterial(
                IndexShape(), position, tuple(x), tuple(qr),
                base.wq_codes, base.wq_scales, base.weights_proj,
                tuple(history_packed), tuple(history_scales))
            case = Case(f"handoff-candidate-p{position}", "index", material,
                        trace=True, register=f"handoff-p{position}")
            response = execute_all([case])[0]
            check_case(self, case, response)
            self.assertEqual(response["visible_rows"], position + 1)
            HANDOFF_REGISTRY[case.register] = {
                "row_case": row_case.name,
                "candidate_case": case.name,
                "exe": str(Path(EXES[0]).resolve()),
                "exe_sha256": _digest(EXES[0]),
            }
        self.assertEqual(set(HANDOFF_REGISTRY),
                         {"handoff-p0", "handoff-p1"})

    def test_no_dense_public_shape_is_requested(self):
        for case in FIXTURES.values():
            material = case.material
            if case.op == "row":
                self.assertNotEqual(
                    (material.shape.dim, material.shape.head_dim,
                     material.shape.index_head_dim), (5120, 512, 128))
            elif case.op == "index":
                self.assertNotEqual(
                    (material.shape.dim, material.shape.q_rank,
                     material.shape.heads, material.shape.index_head_dim),
                    (5120, 1280, 32, 128))
            else:
                self.assertEqual((material.block_size, material.topk_blocks),
                                 (8, 2048))


class ContractTests(unittest.TestCase):
    def test_row_external_rejections_are_atomic(self):
        names = ("row-bad-x-trace", "row-bad-x-ordinary",
                 "row-bad-wkv-trace", "row-bad-norm-trace",
                 "row-bad-wk-trace", "row-bad-k-norm-trace",
                 "row-bad-position", "row-short-out", "row-alias-work")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_row_runtime_failure_and_exhaustion(self):
        for name in ("row-overflow", "row-exhaust"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_index_external_rejections_are_atomic(self):
        names = ("index-bad-x-trace", "index-bad-x-ordinary",
                 "index-bad-qr-trace", "index-bad-wq-codes-trace",
                 "index-bad-wq-scales-trace", "index-bad-weights-trace",
                 "index-late-decode-inf-trace",
                 "index-late-nan-scale-trace", "index-short-out",
                 "index-alias-work")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_index_late_preflight_precedes_evaluation(self):
        for name in ("index-late-decode-inf-trace",
                     "index-late-nan-scale-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertEqual(response["workspace_changed"], 0)

    def test_index_runtime_failure_and_exhaustion(self):
        for name in ("index-overflow", "index-exhaust"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_legal_extreme_decoder_scales_are_accepted(self):
        names = ("index-history-extreme-scale", "index-wq-extreme-scale")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertNotIn("error", response)
                self.assertEqual(response["visible_rows"],
                                 case.material.rows)

    def test_pool_external_rejections(self):
        for name in ("pool-short-out", "pool-alias-work"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)


FAKE_SCRIPT = """#!/usr/bin/env python3
import os
import signal
import sys

mode = {mode!r}
data = sys.stdin.read()
lines = [line for line in data.splitlines() if line]
if mode == "crash":
    os.kill(os.getpid(), signal.SIGSEGV)
elif mode == "exit":
    for line in lines:
        print("candidate-indexer-v1 ok n=1")
    sys.exit(3)
elif mode == "stderr":
    for line in lines:
        print("candidate-indexer-v1 ok n=1")
    sys.stderr.write("noise")
elif mode == "garbage":
    print("not-the-protocol")
elif mode == "drop":
    pass
elif mode == "extra":
    print("candidate-indexer-v1 ok n=1")
    print("candidate-indexer-v1 ok n=1")
else:
    for line in lines:
        print("candidate-indexer-v1 ok n=1")
"""


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0055 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0055 skip control")

    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
        global EXE_IDENTITIES
        saved = (list(EXES), set(ASAN_EXES), ASAN_PRELOAD, ARTIFACTS,
                 dict(SOURCE_IDENTITIES), dict(EXE_IDENTITIES))
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            (EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES,
             EXE_IDENTITIES) = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_asan_preload_only_marked_executable(self):
        global ASAN_EXES, ASAN_PRELOAD
        saved = (set(ASAN_EXES), ASAN_PRELOAD)
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libasan.so"
            plain = Path(directory) / "plain"
            marked = Path(directory) / "marked"
            fake = Path(directory) / "fake"
            for path in (library, plain, marked, fake):
                path.write_text("")
            try:
                ASAN_PRELOAD = library
                ASAN_EXES = {marked.resolve()}
                self.assertIsNone(launch_env(plain))
                self.assertIsNone(launch_env(fake))
                with contextlib.ExitStack() as stack:
                    stack.enter_context(_patched_environ(
                        {"LD_PRELOAD": "/existing.so"}))
                    environment = launch_env(marked)
            finally:
                ASAN_EXES, ASAN_PRELOAD = saved
        self.assertEqual(environment["LD_PRELOAD"],
                         f"{library}:/existing.so")
        self.assertIn("ASAN_OPTIONS", environment)
        self.assertIn("UBSAN_OPTIONS", environment)

    def test_asan_arguments_require_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fake"
            library = Path(directory) / "libasan.so"
            fake.write_text("")
            library.write_text("")
            for arguments in (
                    ["--exe", str(fake), "--asan-preload", str(library),
                     "--suite", "harness", "--case", "no-match"],
                    ["--exe", str(fake), "--asan-exe", str(fake),
                     "--suite", "harness", "--case", "no-match"],
                    ["--exe", str(fake), "--asan-exe",
                     str(Path(directory) / "other"),
                     "--asan-preload", str(library), "--suite", "harness",
                     "--case", "no-match"]):
                with self.assertRaises(SystemExit):
                    self.invoke(arguments)

    def test_missing_executable_and_bad_runs_are_failures(self):
        case = FIXTURES["row-p7-trace"]
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaises(ExecutorFailure):
                execute(missing, case)
            for mode in ("crash", "exit", "stderr", "garbage", "drop",
                         "extra"):
                path = Path(directory) / mode
                path.write_text(FAKE_SCRIPT.format(mode=mode))
                path.chmod(0o755)
                with self.subTest(mode=mode):
                    with self.assertRaises(ExecutorFailure):
                        execute(path, case)

    def test_artifacts_capture_raw_bytes_and_identity(self):
        global ARTIFACTS
        self.assertTrue(EXES)
        saved = ARTIFACTS
        case = FIXTURES["row-p7-trace"]
        try:
            with tempfile.TemporaryDirectory() as directory:
                ARTIFACTS = Path(directory)
                execute(EXES[0], case)
                records = [json.loads(path.read_text())
                           for path in sorted(ARTIFACTS.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(record["cases"], ["row-p7-trace"])
                self.assertEqual(record["ops"], ["row"])
                self.assertEqual(record["returncode"], 0)
                self.assertFalse(record["timeout"])
                self.assertIsNotNone(record["exe_sha256"])
                self.assertIsNotNone(record["driver_sha256"])
                self.assertEqual(record["protocol"]["version"], VERSION)
                for stem in ("stdin", "stdout", "stderr"):
                    path = Path(record[f"{stem}_file"])
                    data = path.read_bytes()
                    self.assertEqual(_digest_bytes(data),
                                     record[f"{stem}_sha256"])
                self.assertGreater(Path(record["stdin_file"]).stat().st_size,
                                   0)
                self.assertGreater(Path(record["stdout_file"]).stat().st_size,
                                   0)
                self.assertEqual(Path(record["stderr_file"]).read_bytes(),
                                 b"")
        finally:
            ARTIFACTS = saved

    def test_failure_cannot_be_checked_as_success(self):
        case = FIXTURES["row-bad-x-trace"]
        response = {
            "n": case.material.packed_length,
            "workspace_changed": 0,
            "formal_changed": 1,
            "trace_changed": 1,
            "readonly_changed": 0,
            "tails_intact": 1,
            "mxcsr_changed": 0,
            "packed": (0,) * case.material.packed_length,
            "scales": (0,) * case.material.scales_length,
            "row_position": 7,
        }
        with self.assertRaises(AssertionError):
            check(case, response)

    def test_unmatched_case_filter_is_nonzero(self):
        code, output, error = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "__p0055_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        self.assertIn("unmatched", error)

    def test_any_unmatched_filter_is_nonzero(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "row_p7", "--case", "__p0055_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_fixture_filter_respects_suite(self):
        for suite, expected in (("parity", 2), ("contract", 0),
                                ("harness", 2)):
            code, output, _ = self.invoke([
                "--exe", str(EXES[0]), "--suite", suite, "--case",
                "row-bad-x-trace"])
            self.assertEqual(code, expected, suite)
            if expected == 2:
                self.assertIn(f"{MARKER} 0", output)

    def test_runner_error_and_skip_are_nonzero(self):
        for case in (self.ErrorCase(), self.SkipCase()):
            with self.subTest(case=type(case).__name__):
                with contextlib.redirect_stderr(io.StringIO()):
                    code = run_suite(unittest.TestSuite([case]))
                self.assertEqual(code, 1)

    def test_json_summary(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "harness", "--case",
            "artifacts_capture", "--json"])
        self.assertEqual(code, 0)
        summaries = [line for line in output.splitlines()
                     if line.startswith(SUMMARY_MARKER + " ")]
        self.assertEqual(len(summaries), 1)
        summary = json.loads(summaries[0][len(SUMMARY_MARKER) + 1:])
        self.assertEqual(summary["marker"], SUMMARY_MARKER)
        self.assertEqual(summary["suite"], "harness")
        self.assertEqual(summary["cases"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertIs(summary["success"], True)
        self.assertEqual(summary["failures"], [])
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["skipped"], [])
        self.assertEqual(len(summary["tests"]), 1)
        self.assertEqual(summary["tests"][0]["status"], "pass")
        self.assertEqual(summary["protocol"]["version"], VERSION)

    def test_exe_identity_drift_and_raw_bytes_capture(self):
        global ARTIFACTS, EXE_IDENTITIES
        saved_artifacts = ARTIFACTS
        saved_executables = dict(EXE_IDENTITIES)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            script = root / "fake"
            script.write_bytes(
                b"#!/usr/bin/env python3\n"
                b"import sys\n"
                b"sys.stdin.buffer.read()\n"
                b"sys.stdout.buffer.write(b'\\xff\\x00raw')\n"
                b"sys.stderr.buffer.write(b'\\xfe\\x01err')\n"
                b"raise SystemExit(2)\n")
            script.chmod(0o755)
            missing = root / "missing"
            before = _exe_identity(script)
            self.assertIsNotNone(before)
            self.assertIsNone(_exe_identity(missing))
            identities = _exe_identities([script, missing])
            self.assertEqual(identities[str(script.resolve())], before)
            self.assertIsNone(identities[str(missing.resolve())])
            ARTIFACTS = artifacts
            EXE_IDENTITIES = identities
            try:
                request = b"not the protocol\n"
                process = _raw_probe(
                    script, Case("fake-capture", "row", None), request)
                self.assertEqual(process.returncode, 2)
                records = [json.loads(path.read_text())
                           for path in sorted(artifacts.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(Path(record["stdin_file"]).read_bytes(),
                                 request)
                self.assertEqual(Path(record["stdout_file"]).read_bytes(),
                                 b"\xff\x00raw")
                self.assertEqual(Path(record["stderr_file"]).read_bytes(),
                                 b"\xfe\x01err")
                self.assertEqual(record["stdout_sha256"],
                                 _digest_bytes(b"\xff\x00raw"))
                self.assertEqual(record["stderr_sha256"],
                                 _digest_bytes(b"\xfe\x01err"))
                self.assertEqual(record["executables"][str(script.resolve())],
                                 before)
                import candidate_indexer_sensitivity as sensitivity
                compile_evidence = sensitivity._archive_compile_streams(
                    artifacts, "fake-compile", b"\xff\x00c", b"\xfe\x01d")
                self.assertEqual(
                    Path(compile_evidence["stdout_file"]).read_bytes(),
                    b"\xff\x00c")
                self.assertEqual(
                    Path(compile_evidence["stderr_file"]).read_bytes(),
                    b"\xfe\x01d")
                self.assertEqual(compile_evidence["stdout_sha256"],
                                 _digest_bytes(b"\xff\x00c"))
                self.assertEqual(compile_evidence["stderr_sha256"],
                                 _digest_bytes(b"\xfe\x01d"))
            finally:
                ARTIFACTS = saved_artifacts
                EXE_IDENTITIES = saved_executables
            script.write_bytes(script.read_bytes() + b"\n# drift\n")
            self.assertNotEqual(
                _exe_identities([script]),
                {str(script.resolve()): before})
            self.assertIsNone(_exe_identity(missing))

    def test_malformed_requests_exit_nonzero(self):
        global ARTIFACTS
        self.assertTrue(EXES)
        sample = FIXTURES["row-p7-trace"]
        requests = wire().malformed(sample)
        self.assertTrue(requests)
        saved = ARTIFACTS
        with tempfile.TemporaryDirectory() as directory:
            if ARTIFACTS is None:
                ARTIFACTS = Path(directory)
            try:
                for request in requests:
                    with self.subTest(request=request[:60]):
                        process = _raw_probe(EXES[0], sample, request)
                        self.assertNotEqual(process.returncode, 0)
                        self.assertNotEqual(process.stderr, b"")
                        self.assertEqual(process.stdout, b"")
            finally:
                ARTIFACTS = saved


class _patched_environ:
    def __init__(self, values):
        self.values = values
        self.saved = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.saved[key] = os.environ.get(key)
            os.environ[key] = value
        return self

    def __exit__(self, *args):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
    "harness": (HarnessTests,),
    "all": (ParityTests, ContractTests, HarnessTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def _fixture_allowed(name, suite):
    rejection = FIXTURES[name].rejection
    if suite == "parity":
        return not rejection
    if suite == "contract":
        return rejection
    if suite == "harness":
        return False
    return True


def gather(arguments):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case)
                               for case in SUITES[arguments.suite])
    if not arguments.case:
        return suite
    wanted = [text.replace("-", "_") for text in arguments.case]
    selected = unittest.TestSuite()
    matched = [False] * len(wanted)
    for test in iter_tests(suite):
        hits = [index for index, text in enumerate(wanted)
                if text in test.id().replace("-", "_")]
        if hits:
            selected.addTest(test)
            for index in hits:
                matched[index] = True
    for text, hit in zip(wanted, matched):
        if hit:
            continue
        allowed = [name for name in FIXTURES
                   if _fixture_allowed(name, arguments.suite)]
        exact = [name for name in allowed
                 if name.replace("-", "_") == text]
        names = exact or [name for name in allowed
                          if text in name.replace("-", "_")]
        if not names:
            return unittest.TestSuite()
        for name in names:
            case = FIXTURES[name]

            def run(case=case):
                check_case(unittest.TestCase(), case, execute_all([case])[0])

            selected.addTest(unittest.FunctionTestCase(
                run, description=f"directed:{name}"))
    return selected


def run_suite(suite):
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


def run_suite_json(suite, arguments):
    stream = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(
        stream=stream, verbosity=2,
        resultclass=fixture.RecordingResult).run(suite)
    duration = time.perf_counter() - started
    failed = {test.id() for test, _ in result.failures}
    errored = {test.id() for test, _ in result.errors}
    skipped = {test.id() for test, _ in result.skipped}
    subtest = getattr(result, "subtest_status", {})
    tests = []
    for identifier, elapsed in result.records:
        status = ("error" if identifier in errored or
                  subtest.get(identifier) == "error" else
                  "fail" if identifier in failed or
                  subtest.get(identifier) == "fail" else
                  "skip" if identifier in skipped else "pass")
        tests.append({"id": identifier, "status": status,
                      "duration": round(elapsed, 6)})
    passed = sum(1 for item in tests if item["status"] == "pass")
    summary = {
        "marker": SUMMARY_MARKER,
        "suite": arguments.suite,
        "cases": len(tests),
        "passed": passed,
        "success": bool(result.wasSuccessful() and not result.skipped),
        "failures": [text for _, text in result.failures],
        "errors": [text for _, text in result.errors],
        "skipped": [text for _, text in result.skipped],
        "tests": tests,
        "executables": [str(Path(path).resolve()) for path in EXES],
        "asan_executables": sorted(str(path) for path in ASAN_EXES),
        "asan_preload": (None if ASAN_PRELOAD is None
                         else str(Path(ASAN_PRELOAD).resolve())),
        "artifacts": (None if ARTIFACTS is None else str(ARTIFACTS)),
        "protocol": wire().identity(),
        "sources": dict(SOURCE_IDENTITIES),
        "executable_identities": dict(EXE_IDENTITIES),
        "duration": round(duration, 6),
    }
    print(SUMMARY_MARKER + " " + json.dumps(summary, sort_keys=True),
          flush=True)
    if not summary["success"]:
        sys.stderr.write(stream.getvalue())
        return 1
    return 0


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
    global EXE_IDENTITIES
    parser = argparse.ArgumentParser(
        description="P0055 ratio-1 row/candidate production acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--source", action="append", default=[], type=Path,
                        help="reviewed source/module identity to record")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path, help="C++ executor/consumer source identity")
    arguments = parser.parse_args(argv)
    EXES = list(arguments.exe)
    EXE_IDENTITIES = _exe_identities(EXES)
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None:
        if not ASAN_PRELOAD.is_file():
            parser.error("--asan-preload must name an existing library")
        if not ASAN_EXES <= {path.resolve() for path in EXES}:
            parser.error("every --asan-exe must also be passed as --exe")
    if not EXES:
        parser.error("--exe is required")
    for path in (*arguments.source, *arguments.executor_source):
        if not path.is_file():
            parser.error(f"identity source is missing: {path}")
    identities = _identity_map(
        (*DEFAULT_IDENTITY_PATHS, *arguments.source,
         *arguments.executor_source))
    SOURCE_IDENTITIES = identities
    if arguments.artifacts is not None:
        if arguments.artifacts.exists():
            parser.error("--artifacts must name a new directory")
        arguments.artifacts.mkdir(parents=True, exist_ok=False)
    ARTIFACTS = arguments.artifacts

    suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        print("unmatched case filters: " + repr(arguments.case),
              file=sys.stderr, flush=True)
        return 2
    if arguments.json:
        code = run_suite_json(suite, arguments)
    else:
        code = run_suite(suite)
    if _identity_map(SOURCE_IDENTITIES.keys()) != SOURCE_IDENTITIES:
        print("source identity changed during the run", file=sys.stderr,
              flush=True)
        return 1
    if _exe_identities(EXES) != EXE_IDENTITIES:
        print("executable identity changed during the run", file=sys.stderr,
              flush=True)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
