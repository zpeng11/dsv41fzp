#!/usr/bin/env python3
"""P0056 joint production driver for the explicit-pool ratio-1 Reindex entry.

Numeric truth comes only from the reviewed ``ref/reindex_indexer.py`` core.  One
trace evaluation is cached per material and shared by the ordinary response, the
observing response and every ``--exe`` executable.  A successful ordinary
response must equal the output of that same trace; no result is repaired or
recomputed from a previous report.

The executor wire is ``reindex-indexer-v1``: one request and one response per
line, a fixed seven-token header, `` ; `` separated fields and lowercase
contiguous hex.  ``ReindexIndexerWire`` is the only place that knows that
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

import reindex_indexer_expected as expected  # noqa: E402
import reindex_indexer_fixture as fixture  # noqa: E402
from ref import reindex_indexer as impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402
from ref.shared_expert import FP8Matrix  # noqa: E402

MARKER = "P0056_REINDEX_INDEXER_SCALAR_CASES"
SUMMARY_MARKER = "P0056_REINDEX_INDEXER_SCALAR_CASES_SUMMARY"
DRIVER_PATH = Path(__file__).resolve()
VERSION = "reindex-indexer-v1"
MAX_REQUEST_BYTES = 32 * 1024 * 1024
CONTEXT = 1_048_576
TOP_K = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
CASE_VARIANTS = ("correct", "short-out", "alias-work")
FLAGS = ("workspace_changed", "formal_changed", "trace_changed",
         "readonly_changed", "tails_intact", "mxcsr_changed")

TRACE_FIELDS = (
    "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "pool_slots",
    "pool_score_bf16",
)
INDEX_FORMAL_FIELDS = ("selected", "pool_position", "visible_rows",
                       "block_count", "pool_size")
POOL_FORMAL_FIELDS = ("selected", "pool_position", "pool_size")
SCALAR_FIELDS = frozenset(("pool_position", "visible_rows", "block_count",
                           "pool_size"))

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SOURCE_IDENTITIES = {}
EXE_IDENTITIES = {}
_INVOCATION_COUNTER = itertools.count()

DEFAULT_IDENTITY_PATHS = (
    DRIVER_PATH,
    ROOT / "ref" / "reindex_indexer.py",
    ROOT / "ref" / "candidate_indexer.py",
    ROOT / "ref" / "full_indexer.py",
    ROOT / "tests" / "attn" / "reindex_indexer_fixture.py",
    ROOT / "tests" / "attn" / "reindex_indexer_expected.py",
    ROOT / "tests" / "attn" / "candidate_indexer_fixture.py",
    ROOT / "tests" / "attn" / "full_indexer_expected.py",
    ROOT / "tests" / "attn" / "full_indexer_numeric.py",
)


def _digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _digest(path):
    return _digest_bytes(Path(path).read_bytes())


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

    @property
    def selected_capacity(self):
        return min(TOP_K, self.rows)

    @property
    def block_count(self):
        return (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE

    @property
    def pool_size(self):
        return len(_expand_blocks(self.pool_blocks, self.rows))


@dataclasses.dataclass(frozen=True)
class PoolMaterial:
    position: int
    scores: tuple
    slots: tuple

    @property
    def pool_size(self):
        return len(self.slots)

    @property
    def selected_capacity(self):
        return min(TOP_K, self.pool_size)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    op: str
    material: object
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    note: str = ""

    @property
    def rejection(self):
        return self.expected_error is not None


def _expand_blocks(blocks, rows):
    return tuple(
        slot
        for block in blocks
        for slot in range(block * BLOCK_SIZE,
                           min((block + 1) * BLOCK_SIZE, rows))
    )


def _material(position=7, *, shape=IndexShape(), offset=0, zero=False,
              blocks=None, poison_rows=(), budget=12288):
    args = fixture.make_fixture(
        position=position, index_head_dim=shape.index_head_dim,
        heads=shape.heads, zero=zero, blocks=blocks)
    x, qr, _, history, pool, params = args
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
        tuple(packed), tuple(scales), tuple(pool.blocks), budget)


def _replace(material, **changes):
    return dataclasses.replace(material, **changes)


def _bad_encoding(material, *, role, value):
    field = {"x": "x", "qr": "qr", "weights": "weights_proj",
             "codes": "wq_codes", "scales": "wq_scales"}[role]
    values = list(getattr(material, field))
    values[0] = value
    return _replace(material, **{field: tuple(values)})


def _pool_bad_blocks(material, blocks):
    return _replace(material, pool_blocks=tuple(blocks))


def _poison_pooled_row(material, row, *, scales=None):
    packed = list(material.history_packed)
    scale_values = list(material.history_scales)
    stride = material.shape.index_head_dim // 2
    scale_stride = material.shape.index_head_dim // 32
    for byte in range(stride):
        packed[row * stride + byte] = 0x77
    for group in range(scale_stride):
        scale_values[row * scale_stride + group] = (
            0xFF if scales is None else scales)
    return _replace(material, history_packed=tuple(packed),
                    history_scales=tuple(scale_values))


def _synthetic_pool(rows, excluded):
    position = rows - 1
    count = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    expected_count = min(TOPK_BLOCKS, count)
    excluded = set(excluded)
    blocks = tuple(block for block in range(count) if block not in excluded)
    if len(blocks) != expected_count:
        raise AssertionError("synthetic pool does not match the pool limit")
    slots = _expand_blocks(blocks, rows)
    return position, slots


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (0, 7, 8):
        material = _material(position=position, offset=position)
        add(Case(f"index-p{position}-trace", "index", material, trace=True))
        add(Case(f"index-p{position}-ordinary", "index", material,
                 trace=False))
    add(Case("index-p7-i96-trace", "index",
             _material(position=7, shape=IndexShape(index_head_dim=96),
                       offset=7), trace=True))
    add(Case("index-p7-i96-ordinary", "index",
             _material(position=7, shape=IndexShape(index_head_dim=96),
                       offset=7), trace=False))
    for visible, position in ((511, 510), (512, 511), (513, 512)):
        material = _material(position=position, offset=position % 13)
        add(Case(f"index-n{visible}-trace", "index", material, trace=True))
        if visible == 513:
            add(Case("index-n513-ordinary", "index", material, trace=False))
    add(Case("index-n2049-head1-trace", "index",
             _material(position=2048, shape=IndexShape(heads=1)), trace=True))
    add(Case("index-zero-p23-trace", "index",
             _material(position=23, zero=True), trace=True))
    crop_rows = 16385
    crop_blocks = tuple(range(1, (crop_rows + BLOCK_SIZE - 1) // BLOCK_SIZE))
    add(Case("index-cropped-poison-outside-n16385-head1-trace", "index",
             _material(position=crop_rows - 1,
                       shape=IndexShape(heads=1), blocks=crop_blocks,
                       poison_rows=tuple(range(8))), trace=True))

    base = _material(position=7, offset=7)
    bad = {
        "index-bad-x-trace": _bad_encoding(base, role="x", value=0x7F80),
        "index-bad-x-ordinary": _bad_encoding(base, role="x", value=0x7F80),
        "index-bad-qr-trace": _bad_encoding(base, role="qr", value=0xFF80),
        "index-bad-codes-trace": _bad_encoding(base, role="codes", value=0x7F),
        "index-bad-scales-trace": _bad_encoding(base, role="scales",
                                                value=0xFF),
        "index-bad-weights-trace": _bad_encoding(base, role="weights",
                                                 value=0x7F80),
    }
    for name, material in bad.items():
        add(Case(name, "index", material, trace=name.endswith("-trace"),
                 expected_error="invalid_argument"))
    add(Case("index-pooled-nan-scale-trace", "index",
             _poison_pooled_row(base, 7), trace=True,
             expected_error="invalid_argument"))
    add(Case("index-pooled-infinite-trace", "index",
             _poison_pooled_row(base, 7, scales=0xFE), trace=True,
             expected_error="invalid_argument"))

    pool_base = _material(position=16, offset=3)
    for name, blocks in (
            ("index-pool-short-count-trace", (0, 1)),
            ("index-pool-duplicate-trace", (0, 0, 2)),
            ("index-pool-descending-trace", (1, 0, 2)),
            ("index-pool-out-of-range-trace", (0, 1, 3)),
            ("index-pool-negative-trace", (-1, 1, 2))):
        add(Case(name, "index", _pool_bad_blocks(pool_base, blocks),
                 trace=True, expected_error="invalid_argument"))
    add(Case("index-short-out", "index", base, trace=True,
             variant="short-out", expected_error="invalid_argument"))
    add(Case("index-alias-work", "index", base, trace=True,
             variant="alias-work", expected_error="invalid_argument"))
    add(Case("index-overflow", "index",
             _bad_encoding(_bad_encoding(base, role="x", value=0x7F7F),
                           role="weights", value=0x7F7F),
             trace=True, expected_error="invalid_argument", external=False))
    add(Case("index-exhaust", "index",
             _replace(base, budget=1), trace=False,
             expected_error="runtime_error", external=False))

    position, slots = _synthetic_pool(16385, (0,))
    add(Case("pool-synthetic-n16385-cropped", "pool",
             PoolMaterial(position, (0x0000,) * len(slots), slots)))
    slots = tuple(range(10, 523))
    add(Case("pool-k512-all-tie", "pool",
             PoolMaterial(522, (0x0000,) * 513, slots)))
    add(Case("pool-k512-signed-zero", "pool",
             PoolMaterial(522, (0x8000,) * 513, slots)))
    add(Case("pool-k512-negative-boundary", "pool",
             PoolMaterial(522, (0xBF80,) * 512 + (0x3F80,), slots)))
    mapping_slots = tuple(range(0, 8)) + tuple(range(16, 1032))
    mapping_scores = tuple(
        0x3F80 if index < 8 or 16 <= index < 528 else 0x0000
        for index in range(len(mapping_slots)))
    add(Case("pool-nonidentity-mapping", "pool",
             PoolMaterial(1031, mapping_scores, mapping_slots)))
    add(Case("pool-small-a7", "pool",
             PoolMaterial(6, (0x3F80,) * 7, tuple(range(7)))))
    add(Case("pool-short-out", "pool",
             PoolMaterial(6, (0x3F80,) * 7, tuple(range(7))),
             variant="short-out", expected_error="invalid_argument"))
    return fixtures


FIXTURES = build_fixtures()


def _map_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


def _history(material):
    return FullIndexerHistory(material.history_packed,
                              material.history_scales)


def _params(material):
    shape = material.shape
    return FullIndexerParams(
        FP8Matrix(shape.q_width, shape.q_rank, material.wq_codes,
                  material.wq_scales),
        material.weights_proj)


def _pool(material):
    return CandidatePool(material.position, material.rows,
                         material.pool_blocks)


@lru_cache(maxsize=None)
def _index_reference(material):
    shape = material.shape
    try:
        trace = impl._reindex_indexer(
            material.x, material.qr, material.position, _history(material),
            _pool(material), _params(material), dim=shape.dim,
            q_rank=shape.q_rank, heads=shape.heads,
            index_head_dim=shape.index_head_dim, observe=True,
            max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _map_error(error)}
    return {
        "selected": tuple(trace.output),
        "pool_position": material.position,
        "visible_rows": material.rows,
        "block_count": material.block_count,
        "pool_size": material.pool_size,
        "q_projected_bf16": tuple(trace.q_projected_bf16),
        "q_rotated_bf16": tuple(trace.q_rotated_bf16),
        "q_packed": tuple(trace.q_packed),
        "q_scales": tuple(trace.q_scales),
        "weights_projected_bf16": tuple(trace.weights_projected_bf16),
        "weights_scaled_bf16": tuple(trace.weights_scaled_bf16),
        "pool_slots": tuple(trace.pool_slots),
        "pool_score_bf16": tuple(trace.pool_score_bf16),
    }


@lru_cache(maxsize=None)
def _pool_reference(material):
    selected = impl._select_pool(material.scores, material.slots)
    return {
        "selected": tuple(selected),
        "pool_position": material.position,
        "pool_size": material.pool_size,
    }


def expected_case(case):
    """Project the one cached reference trace onto an ordinary/trace case."""
    if case.expected_error is not None:
        return {"error": case.expected_error, "external": case.external}
    if case.op == "pool":
        return dict(_pool_reference(case.material))
    reference = _index_reference(case.material)
    if "error" in reference:
        raise AssertionError(
            f"reviewed reference failed for a success case: "
            f"{reference['error']}")
    names = list(INDEX_FORMAL_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    return {name: reference[name] for name in names}


def expected_counts(case):
    if case.op == "pool":
        return {"selected": case.material.selected_capacity}
    counts = {"selected": case.material.selected_capacity}
    if case.trace:
        shape = case.material.shape
        counts.update({
            "q_projected_bf16": shape.q_width,
            "q_rotated_bf16": shape.q_width,
            "q_packed": shape.q_width // 2,
            "q_scales": shape.q_width // 32,
            "weights_projected_bf16": shape.heads,
            "weights_scaled_bf16": shape.heads,
            "pool_slots": case.material.pool_size,
            "pool_score_bf16": case.material.pool_size,
        })
    return counts


def _field_width(name):
    if name in ("selected", "pool_slots"):
        return 8
    if name in ("q_packed", "q_scales"):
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


class ReindexIndexerWire:
    """The reviewed ``reindex-indexer-v1`` line protocol."""

    version = VERSION

    def identity(self):
        return {"version": VERSION, "max_request_bytes": MAX_REQUEST_BYTES}

    def _shape(self, case):
        if case.op == "pool":
            return f"{BLOCK_SIZE}x{TOPK_BLOCKS}"
        shape = case.material.shape
        return (f"{shape.dim}x{shape.q_rank}x{shape.heads}x"
                f"{shape.index_head_dim}")

    def _payload(self, case):
        material = case.material
        if case.op == "pool":
            return " ; ".join((
                "score_bf16=" + _hexline(material.scores, 4),
                "pool_slots=" + _hexline(material.slots, 8, signed=True),
            ))
        shape = material.shape
        return " ; ".join((
            "x=" + _hexline(material.x, 4),
            "qr=" + _hexline(material.qr, 4),
            "wq_codes=" + _hexline(material.wq_codes, 2),
            "wq_scales=" + _hexline(material.wq_scales, 2),
            "weights_proj_bf16=" + _hexline(material.weights_proj, 4),
            "history_packed=" + _hexline(material.history_packed, 2),
            "history_scales=" + _hexline(material.history_scales, 2),
            "pool_blocks=" + _hexline(material.pool_blocks, 8, signed=True),
        ))

    def request(self, case):
        if case.op not in ("index", "pool"):
            raise ValueError(f"unknown op {case.op!r}")
        if case.variant not in CASE_VARIANTS:
            raise ValueError(f"unknown variant {case.variant!r}")
        if case.op == "pool" and case.trace:
            raise ValueError("pool requests do not trace")
        budget = 12288 if case.op == "pool" else case.material.budget
        header = (f"{VERSION} op={case.op} shape={self._shape(case)} "
                  f"position={case.material.position} "
                  f"trace={int(case.trace)} variant={case.variant} "
                  f"budget={budget}")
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
        for expected_name, token in zip(FLAGS, tokens):
            name, separator, value = token.partition("=")
            if not separator or name != expected_name or value not in ("0", "1"):
                raise AssertionError(f"malformed response flag {token!r}")
            flags[name] = int(value)
        return flags

    def _expected_fields(self, case):
        if case.op == "pool":
            return list(POOL_FORMAL_FIELDS)
        names = list(INDEX_FORMAL_FIELDS)
        if case.trace:
            names += list(TRACE_FIELDS)
        return names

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
        for expected_name, segment in zip(names, segments):
            name, equals, value = segment.partition("=")
            if not equals or name != expected_name:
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
        del separator
        tokens = head.split(" ")
        probes = [
            head.replace(VERSION, "reindex-indexer-v0", 1) + " : " + payload,
            " ".join([tokens[0], "op=other"] + tokens[2:]) + " : " + payload,
            head.replace(f"shape={self._shape(case)}", "shape=32x32x2x32", 1)
            + " : " + payload,
            head.replace(f"position={case.material.position}",
                         "position=-1", 1) + " : " + payload,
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
        else:
            probes.append(head.replace("trace=0", "trace=1", 1)
                          .replace("trace=1", "trace=2", 1) + " : " + payload)
        return tuple((probe + "\n").encode("utf-8") for probe in probes)


WIRE = ReindexIndexerWire()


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
    counts = expected_counts(case)
    if response.get("n") != counts["selected"]:
        raise AssertionError(f"{case.name}: n differs")
    for name, count in counts.items():
        if name not in response:
            raise AssertionError(f"{case.name}: missing field {name}")
        _validate_payload(name, response[name])
        if len(response[name]) != count:
            raise AssertionError(
                f"{case.name}.{name}: count {len(response[name])} != {count}")
    if case.op == "pool":
        if response["pool_position"] != case.material.position:
            raise AssertionError(f"{case.name}: pool position differs")
        if response["pool_size"] != case.material.pool_size:
            raise AssertionError(f"{case.name}: pool size differs")
        allowed = set(case.material.slots)
        for slot in response["selected"]:
            if slot not in allowed:
                raise AssertionError(
                    f"{case.name}: selected slot {slot} is outside the pool")
        _validate_sorted_ids(case, "selected", response["selected"],
                             max(case.material.slots) + 1)
        return
    if response["pool_position"] != case.material.position:
        raise AssertionError(f"{case.name}: pool position differs")
    if response["visible_rows"] != case.material.rows:
        raise AssertionError(f"{case.name}: visible rows differ")
    if response["block_count"] != case.material.block_count:
        raise AssertionError(f"{case.name}: block count differs")
    if response["pool_size"] != case.material.pool_size:
        raise AssertionError(f"{case.name}: pool size differs")
    _validate_sorted_ids(case, "selected", response["selected"],
                         case.material.rows)
    if case.trace:
        _validate_sorted_ids(case, "pool_slots", response["pool_slots"],
                             case.material.rows)
        if len(response["pool_slots"]) != case.material.pool_size:
            raise AssertionError(f"{case.name}: pool_slots length differs")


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


class ParityTests(unittest.TestCase):
    def test_small_positions_ordinary_and_trace(self):
        names = tuple(f"index-p{position}-{kind}"
                      for position in (0, 7, 8)
                      for kind in ("ordinary", "trace"))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_i96_seams(self):
        for name in ("index-p7-i96-trace", "index-p7-i96-ordinary"):
            case = FIXTURES[name]
            response = execute_all([case])[0]
            with self.subTest(case=name):
                check_case(self, case, response)
                self.assertEqual(len(response["selected"]), min(TOP_K, 8))

    def test_selection_counts_511_512_513(self):
        cases = [FIXTURES[f"index-n{visible}-trace"]
                 for visible in (511, 512, 513)]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(len(response["selected"]),
                                 min(TOP_K, case.material.rows))
                self.assertEqual(len(response["pool_score_bf16"]),
                                 case.material.rows)
                self.assertEqual(tuple(response["selected"]),
                                 tuple(sorted(set(response["selected"]))))

    def test_long_n2049_head1_once(self):
        case = FIXTURES["index-n2049-head1-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(len(response["pool_score_bf16"]), 2049)
        self.assertEqual(len(response["selected"]), TOP_K)

    def test_zero_material_keeps_current_row_visible(self):
        case = FIXTURES["index-zero-p23-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(set(response["pool_score_bf16"]), {0})
        self.assertEqual(tuple(response["selected"]), tuple(range(24)))
        self.assertIn(23, response["pool_slots"])

    def test_cropped_pool_ignores_outside_invalid_payload(self):
        case = FIXTURES["index-cropped-poison-outside-n16385-head1-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(tuple(response["pool_slots"]),
                         tuple(range(8, 16385)))

    def test_ordinary_and_trace_share_the_same_result(self):
        for ordinary_name, traced_name in (
                ("index-p7-ordinary", "index-p7-trace"),
                ("index-n513-ordinary", "index-n513-trace")):
            ordinary = FIXTURES[ordinary_name]
            traced = FIXTURES[traced_name]
            responses = execute_all([ordinary, traced])
            check_case(self, ordinary, responses[0])
            check_case(self, traced, responses[1])
            self.assertEqual(responses[0]["selected"],
                             responses[1]["selected"])

    def test_pool_shared_core_global_mapping(self):
        for name in ("pool-synthetic-n16385-cropped", "pool-k512-all-tie",
                     "pool-k512-signed-zero", "pool-k512-negative-boundary",
                     "pool-nonidentity-mapping", "pool-small-a7"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertTrue(all(slot in set(case.material.slots)
                                    for slot in response["selected"]))
                self.assertEqual(len(response["selected"]),
                                 min(TOP_K, case.material.pool_size))


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        names = (
            "index-bad-x-trace", "index-bad-x-ordinary", "index-bad-qr-trace",
            "index-bad-codes-trace", "index-bad-scales-trace",
            "index-bad-weights-trace", "index-pooled-nan-scale-trace",
            "index-pooled-infinite-trace", "index-short-out",
            "index-alias-work", "index-pool-short-count-trace",
            "index-pool-duplicate-trace", "index-pool-descending-trace",
            "index-pool-out-of-range-trace", "index-pool-negative-trace",
            "pool-short-out")
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_runtime_failure_and_exhaustion(self):
        for name in ("index-overflow", "index-exhaust"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertIn(response["error"], ERROR_KINDS)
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
        print("reindex-indexer-v1 ok n=1")
    sys.exit(3)
elif mode == "stderr":
    for line in lines:
        print("reindex-indexer-v1 ok n=1")
    sys.stderr.write("noise")
elif mode == "garbage":
    print("not-the-protocol")
elif mode == "drop":
    pass
elif mode == "extra":
    print("reindex-indexer-v1 ok n=1")
    print("reindex-indexer-v1 ok n=1")
else:
    for line in lines:
        print("reindex-indexer-v1 ok n=1")
"""


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0056 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0056 skip control")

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
        case = FIXTURES["index-p7-trace"]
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
        case = FIXTURES["index-p7-trace"]
        try:
            with tempfile.TemporaryDirectory() as directory:
                ARTIFACTS = Path(directory)
                execute(EXES[0], case)
                records = [json.loads(path.read_text())
                           for path in sorted(ARTIFACTS.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(record["cases"], ["index-p7-trace"])
                self.assertEqual(record["ops"], ["index"])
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
        case = FIXTURES["index-bad-x-trace"]
        response = {
            "n": case.material.selected_capacity,
            "workspace_changed": 0,
            "formal_changed": 1,
            "trace_changed": 1,
            "readonly_changed": 0,
            "tails_intact": 1,
            "mxcsr_changed": 0,
            "selected": (0,) * case.material.selected_capacity,
            "pool_position": 7,
            "visible_rows": 8,
            "block_count": 1,
            "pool_size": 8,
        }
        with self.assertRaises(AssertionError):
            check(case, response)

    def test_unmatched_case_filter_is_nonzero(self):
        code, output, error = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "__p0056_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        self.assertIn("unmatched", error)

    def test_any_unmatched_filter_is_nonzero(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "small_positions", "--case", "__p0056_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_fixture_filter_respects_suite(self):
        for suite, expected_code in (("parity", 2), ("contract", 0),
                                     ("harness", 2)):
            code, output, _ = self.invoke([
                "--exe", str(EXES[0]), "--suite", suite, "--case",
                "index-bad-x-trace"])
            self.assertEqual(code, expected_code, suite)
            if expected_code == 2:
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
                    script, Case("fake-capture", "index", None), request)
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
                import reindex_indexer_sensitivity as sensitivity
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
        sample = FIXTURES["index-p7-trace"]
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
                        self.assertEqual(process.returncode, 2)
                        self.assertEqual(process.stdout, b"")
                        self.assertTrue(process.stderr.startswith(
                            b"reindex_indexer_exec: "))
                        text = process.stderr.decode("utf-8")
                        self.assertEqual(len(text.splitlines()), 1)
                        self.assertNotIn("Sanitizer", text)
                        self.assertNotIn("runtime error", text)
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


def _identity_after_run():
    source_error = executable_error = None
    try:
        sources = _identity_map(SOURCE_IDENTITIES.keys())
    except Exception as error:  # noqa: BLE001 - recorded in the summary
        sources = {}
        source_error = f"source identity: {type(error).__name__}: {error}"
    try:
        executables = _exe_identities(EXES)
    except Exception as error:  # noqa: BLE001 - recorded in the summary
        executables = {}
        executable_error = (
            f"executable identity: {type(error).__name__}: {error}")
    return sources, executables, source_error, executable_error


def run_suite_json(suite, arguments):
    stream = io.StringIO()
    started = time.perf_counter()
    result = unittest.TextTestRunner(
        stream=stream, verbosity=2,
        resultclass=fixture.shared.RecordingResult).run(suite)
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
    sources_before = dict(SOURCE_IDENTITIES)
    executables_before = dict(EXE_IDENTITIES)
    sources_after, executables_after, source_error, executable_error = \
        _identity_after_run()
    source_stable = source_error is None and sources_after == sources_before
    executable_stable = (executable_error is None and
                         executables_after == executables_before)
    identity_errors = [error for error in (source_error, executable_error)
                       if error is not None]
    failures = [text for _, text in result.failures]
    if not source_stable:
        failures.append("source identity changed or became unavailable")
    if not executable_stable:
        failures.append("executable identity changed or became unavailable")
    success = bool(result.wasSuccessful() and not result.skipped and
                   source_stable and executable_stable)
    summary = {
        "marker": SUMMARY_MARKER,
        "suite": arguments.suite,
        "cases": len(tests),
        "passed": passed,
        "success": success,
        "failures": failures,
        "errors": [text for _, text in result.errors],
        "skipped": [text for _, text in result.skipped],
        "tests": tests,
        "executables": [str(Path(path).resolve()) for path in EXES],
        "asan_executables": sorted(str(path) for path in ASAN_EXES),
        "asan_preload": (None if ASAN_PRELOAD is None
                         else str(Path(ASAN_PRELOAD).resolve())),
        "artifacts": (None if ARTIFACTS is None else str(ARTIFACTS)),
        "protocol": wire().identity(),
        "sources": sources_before,
        "executable_identities": executables_before,
        "sources_before": sources_before,
        "sources_after": sources_after,
        "executable_identities_before": executables_before,
        "executable_identities_after": executables_after,
        "source_identity_stable": source_stable,
        "executable_identity_stable": executable_stable,
        "identity_errors": identity_errors,
        "duration": round(duration, 6),
    }
    print(SUMMARY_MARKER + " " + json.dumps(summary, sort_keys=True),
          flush=True)
    if not success:
        sys.stderr.write(stream.getvalue())
        for error in identity_errors:
            sys.stderr.write(error + "\n")
        return 1
    return 0


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD, ARTIFACTS, SOURCE_IDENTITIES
    global EXE_IDENTITIES
    parser = argparse.ArgumentParser(
        description="P0056 explicit-pool Reindex production acceptance")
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
        return run_suite_json(suite, arguments)
    code = run_suite(suite)
    try:
        sources_after = _identity_map(SOURCE_IDENTITIES.keys())
    except Exception as error:  # noqa: BLE001 - final identity check
        print(f"source identity became unavailable: {error}",
              file=sys.stderr, flush=True)
        return 1
    if sources_after != SOURCE_IDENTITIES:
        print("source identity changed during the run", file=sys.stderr,
              flush=True)
        return 1
    try:
        executables_after = _exe_identities(EXES)
    except Exception as error:  # noqa: BLE001 - final identity check
        print(f"executable identity became unavailable: {error}",
              file=sys.stderr, flush=True)
        return 1
    if executables_after != EXE_IDENTITIES:
        print("executable identity changed during the run", file=sys.stderr,
              flush=True)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
