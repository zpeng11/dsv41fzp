#!/usr/bin/env python3
"""P0057 production ratio-1 same-latent dual-row scalar acceptance.

Numeric truth comes only from the reviewed ``ref/ratio1_kv.py`` ordinary/trace
common core.  One observed evaluation is cached per material and reused by the
ordinary response, the trace response and every ``--exe`` executable.  The
accepted reference suite and its independent expectation module are never run
or imported here.

The executor wire is ``ratio1-kv-v1``: one request and one response per line, a
fixed seven-token header, `` ; `` separated fields and lowercase contiguous
hex.  ``Ratio1KvWire`` is the only place that knows that syntax; material,
expected values, checks and raw-artifact capture stay independent of it.

The bounded private shapes are the default suite.  The complete 5120x512x128
shape exists as a directed case (``--case public-p7-trace``); its request is a
10.3 MiB line and one observed reference costs 2.6M main products, so it is
never part of the default aggregate.  The C++ consumer/contract smoke covers
the complete shape without repeating that Python cost.

A library rejection is a completed response (exit code zero) carrying an
``err`` line.  It passes only a designated rejection case; a success case that
receives ``err`` fails.  Protocol and executor faults exit non-zero with no
stdout.  Raw requests, stdout, stderr, return codes and identities are archived
when ``--artifacts`` is given.

Entry points:
    python3 tests/attn/test_ratio1_kv_scalar.py --exe <path> --suite parity
    python3 tests/attn/test_ratio1_kv_scalar.py --exe <a> --exe <b> --suite all
    python3 tests/attn/test_ratio1_kv_scalar.py --exe <asan> --asan-exe <asan> \\
        --asan-preload <libasan.so> --suite all --json --artifacts <newdir>

Reusable directed API for production-mutant runs:
    import test_ratio1_kv_scalar as t
    case = t.FIXTURES["private-p7-trace"]
    response, evidence = t.raw_execution(mutant_exe, case)
    t.check(case, response)
    t.numeric_mismatches(case, response)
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

import candidate_indexer_fixture as seeded  # noqa: E402
from ref import ratio1_kv as impl  # noqa: E402

MARKER = "P0057_RATIO1_KV_SCALAR_CASES"
SUMMARY_MARKER = "P0057_RATIO1_KV_SCALAR_CASES_SUMMARY"
DRIVER_PATH = Path(__file__).resolve()
VERSION = "ratio1-kv-v1"
MAX_REQUEST_BYTES = 32 * 1024 * 1024
CONTEXT = impl._CONTEXT
ROPE_DIM = impl._ROPE_DIM
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
CASE_VARIANTS = ("correct", "short-out", "alias-work")
FLAGS = ("workspace_changed", "formal_changed", "trace_changed",
         "readonly_changed", "tails_intact", "mxcsr_changed")
FORMAL_FIELDS = ("position", "main_packed", "main_scales", "index_packed",
                 "index_scales")
TRACE_FIELDS = ("latent_bf16", "main_rotated_bf16", "index_projected_bf16",
                "index_normalized_bf16", "index_rotated_bf16")
SCALAR_FIELDS = frozenset(("position",))
PRIVATE = (32, 96, 64)
WIDE = (32, 128, 96)
PUBLIC = (5120, 512, 128)

EXES = []
ASAN_EXES = set()
ASAN_PRELOAD = None
ARTIFACTS = None
SOURCE_IDENTITIES = {}
EXE_IDENTITIES = {}
_INVOCATION_COUNTER = itertools.count()

DEFAULT_IDENTITY_PATHS = (
    DRIVER_PATH,
    ROOT / "ref" / "ratio1_kv.py",
    ROOT / "tests" / "attn" / "candidate_indexer_fixture.py",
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
class Shape:
    dim: int = PRIVATE[0]
    head_dim: int = PRIVATE[1]
    index_head_dim: int = PRIVATE[2]

    @property
    def packed_length(self):
        return self.head_dim // 2

    @property
    def scale_length(self):
        return self.head_dim // 16

    @property
    def index_packed_length(self):
        return self.index_head_dim // 2

    @property
    def index_scale_length(self):
        return self.index_head_dim // 32


@dataclasses.dataclass(frozen=True)
class Material:
    shape: Shape
    position: int
    x: tuple
    wkv: tuple
    norm: tuple
    wk: tuple
    k_norm: tuple
    budget: int = 12288


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    note: str = ""

    @property
    def rejection(self):
        return self.expected_error is not None


def _params(material):
    return impl.Ratio1KvParams(material.wkv, material.norm, material.wk,
                               material.k_norm)


def _normal(position, shape=Shape(), offset=0):
    x, position, params = seeded.ratio1_fixture(
        dim=shape.dim, head_dim=shape.head_dim,
        index_head_dim=shape.index_head_dim, position=position, offset=offset)
    return Material(shape, position, tuple(x), tuple(params.wkv_weight_bf16),
                    tuple(params.norm_weight_bf16),
                    tuple(params.wk_weight_bf16),
                    tuple(params.k_norm_weight_bf16))


def _zero(position, shape=Shape()):
    x, position, params = seeded.ratio1_zero_fixture(
        dim=shape.dim, head_dim=shape.head_dim,
        index_head_dim=shape.index_head_dim, position=position)
    return Material(shape, position, tuple(x), tuple(params.wkv_weight_bf16),
                    tuple(params.norm_weight_bf16),
                    tuple(params.wk_weight_bf16),
                    tuple(params.k_norm_weight_bf16))


def _signed_zero(position=7, shape=Shape()):
    x = (0x3F80,) + (0,) * (shape.dim - 1)
    return Material(shape, position, x, (0,) * (shape.head_dim * shape.dim),
                    (0xBF80,) * shape.head_dim,
                    (0,) * (shape.index_head_dim * shape.head_dim),
                    (0xBF80,) * shape.index_head_dim)


def _index_inf(position=7, shape=Shape()):
    """One finite index row whose legal encoding reconstructs Inf.

    A constant unit latent makes every index projection equal.  Unit norm
    gains leave only the last rotary pair's first channel at the maximum finite
    BF16 value; the certified small-phase rotation keeps it finite, and the
    index profile encodes it at the largest E2M1 code with a 2**126 scale.
    """
    dim, head, index = shape.dim, shape.head_dim, shape.index_head_dim
    x = (0x3F80,) + (0,) * (dim - 1)
    wkv = [0] * (head * dim)
    wkv[0] = 0x3F80
    norm = [0] * head
    norm[0] = 0x3F80
    wk = [0] * (index * head)
    for row in range(index):
        wk[row * head] = 0x3F80
    k_norm = [0x3F80] * index
    k_norm[index - 2] = 0x7F7F
    k_norm[index - 1] = 0x0000
    return Material(shape, position, tuple(x), tuple(wkv), tuple(norm),
                    tuple(wk), tuple(k_norm))


def _projected_constant(position, norm, *, shape=Shape()):
    """Every latent channel equals its norm gain because the projection is one."""
    dim, head, index = shape.dim, shape.head_dim, shape.index_head_dim
    x = (0x3F80,) + (0,) * (dim - 1)
    wkv = [0] * (head * dim)
    for row in range(head):
        wkv[row * dim] = 0x3F80
    wk = [0] * (index * head)
    for row in range(index):
        wk[row * head] = 0x3F80
    return Material(shape, position, tuple(x), tuple(wkv), tuple(norm),
                    tuple(wk), (0x3F80,) * index)


def _main_overflow(position=3, shape=Shape()):
    dim, head = shape.dim, shape.head_dim
    norm = [0] * head
    norm[0] = 0x3F80
    tail = head - ROPE_DIM
    norm[tail] = 0x7F7F
    norm[tail + 1] = 0x7F7F
    return _projected_constant(position, norm, shape=shape)


def _main_scale_domain(position=3, shape=Shape()):
    head = shape.head_dim
    norm = [0] * head
    norm[0] = 0x4529
    return _projected_constant(position, norm, shape=shape)


def _failure(kind):
    base = _normal(7, offset=7)
    if kind == "bad-x":
        return dataclasses.replace(base, x=(0x7F80,) + base.x[1:])
    if kind == "bad-wkv":
        return dataclasses.replace(base, wkv=(0x7F80,) + base.wkv[1:])
    if kind == "bad-norm":
        return dataclasses.replace(base, norm=(0x7F80,) + base.norm[1:])
    if kind == "bad-wk":
        return dataclasses.replace(base, wk=(0x7F80,) + base.wk[1:])
    if kind == "bad-k-norm":
        return dataclasses.replace(base,
                                   k_norm=(0x7F80,) + base.k_norm[1:])
    if kind == "context-position":
        return dataclasses.replace(base, position=CONTEXT)
    if kind == "budget-zero":
        return dataclasses.replace(base, budget=0)
    if kind == "budget-high":
        return dataclasses.replace(base, budget=12289)
    if kind == "cert-exhaust":
        return dataclasses.replace(base, budget=1)
    raise AssertionError(kind)


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (0, 1, 2, 7, 8):
        material = _normal(position, offset=position)
        add(Case(f"private-p{position}-trace", material, trace=True))
        add(Case(f"private-p{position}-ordinary", material, trace=False))
    add(Case("private-zero-p7-trace", _zero(7), trace=True))
    add(Case("private-signed-zero-p7-trace", _signed_zero(), trace=True))
    add(Case("private-index-inf-p7-trace", _index_inf(), trace=True))
    add(Case("private-endpoint-trace",
             _normal(CONTEXT - 1, offset=5), trace=True))

    wide = Shape(*WIDE)
    for position in (7,):
        material = _normal(position, shape=wide, offset=position)
        add(Case(f"wide-p{position}-trace", material, trace=True))
        add(Case(f"wide-p{position}-ordinary", material, trace=False))

    public = Shape(*PUBLIC)
    material = _normal(7, shape=public, offset=7)
    add(Case("public-p7-ordinary", material, trace=False))
    add(Case("public-p7-trace", material, trace=True))

    for kind in ("bad-x", "bad-wkv", "bad-norm", "bad-wk", "bad-k-norm"):
        add(Case(f"{kind}-trace", _failure(kind), trace=True,
                 expected_error="invalid_argument"))
    add(Case("bad-x-ordinary", _failure("bad-x"), trace=False,
             expected_error="invalid_argument"))
    add(Case("context-position-trace", _failure("context-position"),
             trace=True, expected_error="invalid_argument"))
    add(Case("budget-zero-trace", _failure("budget-zero"), trace=True,
             expected_error="invalid_argument"))
    add(Case("budget-high-trace", _failure("budget-high"), trace=True,
             expected_error="invalid_argument"))
    add(Case("short-out-trace", _normal(7, offset=7), trace=True,
             variant="short-out", expected_error="invalid_argument"))
    add(Case("alias-work-trace", _normal(7, offset=7), trace=True,
             variant="alias-work", expected_error="invalid_argument"))
    add(Case("main-overflow-trace", _main_overflow(), trace=True,
             expected_error="invalid_argument", external=False))
    add(Case("main-scale-domain-trace", _main_scale_domain(), trace=True,
             expected_error="invalid_argument", external=False))
    add(Case("cert-exhaust-ordinary", _failure("cert-exhaust"), trace=False,
             expected_error="runtime_error", external=False))
    return fixtures


FIXTURES = build_fixtures()


def _map_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


@lru_cache(maxsize=None)
def _reference(material):
    """Evaluate the reviewed core once, observed, for ordinary/trace/all exes."""
    shape = material.shape
    try:
        trace = impl._ratio1_kv(
            material.x, material.position, _params(material),
            dim=shape.dim, head_dim=shape.head_dim,
            index_head_dim=shape.index_head_dim, observe=True,
            max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _map_error(error)}
    output = trace.output
    return {
        "position": output.position,
        "main_packed": tuple(output.main_packed),
        "main_scales": tuple(output.main_scales),
        "index_packed": tuple(output.index_packed),
        "index_scales": tuple(output.index_scales),
        "latent_bf16": tuple(trace.latent_bf16),
        "main_rotated_bf16": tuple(trace.main_rotated_bf16),
        "index_projected_bf16": tuple(trace.index_projected_bf16),
        "index_normalized_bf16": tuple(trace.index_normalized_bf16),
        "index_rotated_bf16": tuple(trace.index_rotated_bf16),
    }


def expected_case(case):
    if case.expected_error is not None:
        return {"error": case.expected_error, "external": case.external}
    reference = _reference(case.material)
    if "error" in reference:
        raise AssertionError(
            "reviewed reference failed for a success case: "
            f"{reference['error']}")
    wanted = {name: reference[name] for name in FORMAL_FIELDS}
    if case.trace:
        wanted.update({name: reference[name] for name in TRACE_FIELDS})
    return wanted


def expected_counts(case):
    shape = case.material.shape
    counts = {
        "main_packed": shape.packed_length,
        "main_scales": shape.scale_length,
        "index_packed": shape.index_packed_length,
        "index_scales": shape.index_scale_length,
    }
    if case.trace:
        counts.update({
            "latent_bf16": shape.head_dim,
            "main_rotated_bf16": shape.head_dim,
            "index_projected_bf16": shape.index_head_dim,
            "index_normalized_bf16": shape.index_head_dim,
            "index_rotated_bf16": shape.index_head_dim,
        })
    return counts


def _field_width(name):
    return 2 if name in ("main_packed", "main_scales", "index_packed",
                         "index_scales") else 4


def _hexline(values, width):
    low, high = 0, (1 << (4 * width)) - 1
    rendered = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or \
                not low <= value <= high:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
        rendered.append(f"{value:0{width}x}")
    return "".join(rendered)


class Ratio1KvWire:
    """The reviewed ``ratio1-kv-v1`` line protocol."""

    version = VERSION

    def identity(self):
        return {
            "version": VERSION,
            "max_request_bytes": MAX_REQUEST_BYTES,
            "shapes": [f"{dim}x{head}x{index}"
                       for dim, head, index in (PRIVATE, WIDE, PUBLIC)],
            "variants": list(CASE_VARIANTS),
        }

    @staticmethod
    def _shape(case):
        shape = case.material.shape
        return f"{shape.dim}x{shape.head_dim}x{shape.index_head_dim}"

    def request(self, case):
        if case.variant not in CASE_VARIANTS:
            raise ValueError(f"unknown variant {case.variant!r}")
        material = case.material
        header = (f"{VERSION} op=evaluate shape={self._shape(case)} "
                  f"position={material.position} trace={int(case.trace)} "
                  f"variant={case.variant} budget={material.budget}")
        payload = " ; ".join((
            "x=" + _hexline(material.x, 4),
            "wkv_weight_bf16=" + _hexline(material.wkv, 4),
            "norm_weight_bf16=" + _hexline(material.norm, 4),
            "wk_weight_bf16=" + _hexline(material.wk, 4),
            "k_norm_weight_bf16=" + _hexline(material.k_norm, 4),
        ))
        line = header + " : " + payload + "\n"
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

    def _fields(self, case):
        names = list(FORMAL_FIELDS)
        if case.trace:
            names += list(TRACE_FIELDS)
        return names

    def parse(self, case, line):
        if not line or line.rstrip("\n") != line or "\r" in line:
            raise AssertionError(f"{case.name}: malformed response line")
        segments = line.split(" ; ")
        tokens = segments[0].split(" ")
        if len(tokens) < 2 or tokens[0] != VERSION:
            raise AssertionError(f"{case.name}: protocol version differs")
        if tokens[1] == "ok":
            if len(tokens) != 3 + len(FLAGS) or not tokens[2].startswith("n="):
                raise AssertionError(f"{case.name}: success header differs")
            try:
                count = int(tokens[2][2:])
            except ValueError as error:
                raise AssertionError(f"{case.name}: malformed n") from error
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
        names = self._fields(case)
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
            response[name] = tuple(
                int(value[index:index + width], 16)
                for index in range(0, len(value), width))
        return response

    def malformed(self, case):
        """Protocol-invalid requests for the harness suite."""
        valid = self.request(case).decode("utf-8").rstrip("\n")
        head, _, payload = valid.partition(" : ")
        tokens = head.split(" ")
        probes = [
            head.replace(VERSION, "ratio1-kv-v0", 1) + " : " + payload,
            " ".join([tokens[0], "op=other"] + tokens[2:]) + " : " + payload,
            self._replace_shape(head, payload, "32x96x65"),
            self._replace_shape(head, payload, "32x96"),
            self._replace_shape(head, payload, "96x64"),
            head.replace(f"position={case.material.position}",
                         "position=-1", 1) + " : " + payload,
            head.replace(f"position={case.material.position}",
                         "position=4294967296", 1) + " : " + payload,
            " ".join(tokens[:4] + ["trace=2"] + tokens[5:]) + " : " + payload,
            " ".join(tokens[:5] + ["variant=bogus"] + tokens[6:])
            + " : " + payload,
            " ".join(tokens[:6] + ["budget=abc"]) + " : " + payload,
            " ".join(tokens[:6] + ["budget=4294967296"]) + " : " + payload,
            " ".join(tokens + ["extra=1"]) + " : " + payload,
            " ".join(tokens[:-1]) + " : " + payload,
            head + " " + payload,
            valid.replace(" : ", " :  : ", 1),
            valid.replace(" : ", " ", 1),
            head + " : " + payload + " ; bogus=00",
            head + " : " + payload + " ; ",
            head + " : " + payload.upper(),
        ]
        parts = payload.split(" ; ")
        if len(parts) > 1:
            probes.append(head + " : " + " ; ".join([parts[1], parts[0]] +
                                                    parts[2:]))
        first_name, _, first_value = parts[0].partition("=")
        if first_value:
            probes.append(head + " : " + " ; ".join(
                [first_name + "=" + first_value[:-4]] + parts[1:]))
            probes.append(head + " : " + " ; ".join(
                [first_name + "=" + first_value + "0000"] + parts[1:]))
        return tuple((probe + "\n").encode("utf-8") for probe in probes)

    @staticmethod
    def _replace_shape(head, payload, shape):
        tokens = head.split(" ")
        for index, token in enumerate(tokens):
            if token.startswith("shape="):
                tokens[index] = "shape=" + shape
                break
        return " ".join(tokens) + " : " + payload


WIRE = Ratio1KvWire()


def wire():
    return WIRE


def _validate_payload(name, values):
    width = _field_width(name)
    low, high = 0, (1 << (4 * width)) - 1
    if isinstance(values, (str, bytes, bytearray)):
        raise AssertionError(f"{name}: payload is not numeric")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool) or \
                not low <= value <= high:
            raise AssertionError(
                f"{name}: value {value!r} is outside the {width}-digit domain")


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
        return
    if response.get("formal_changed") != 1:
        raise AssertionError(f"{case.name}: formal output was not committed")
    if response.get("trace_changed") != int(case.trace):
        raise AssertionError(f"{case.name}: trace write flag differs")
    counts = expected_counts(case)
    if response.get("n") != counts["main_packed"]:
        raise AssertionError(f"{case.name}: n differs")
    for name, count in counts.items():
        if name not in response:
            raise AssertionError(f"{case.name}: missing field {name}")
        _validate_payload(name, response[name])
        if len(response[name]) != count:
            raise AssertionError(
                f"{case.name}.{name}: count {len(response[name])} != {count}")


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


def _raw_probe(exe, case, request, preload=None, timeout=120):
    """Run one arbitrary request and archive its raw invocation evidence."""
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
    """Assert either the designated rejection or full oracle equality."""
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
    """Return differing numeric fields; raise if the case did not complete."""
    wanted = expected_case(case)
    if "error" in wanted:
        raise AssertionError("reference case does not complete")
    if "error" in response:
        raise AssertionError(f"executor rejected a numeric case: {response}")
    return [name for name in wanted
            if response.get(name) != wanted[name]]


def _decoded(packed, scales, profile):
    from ref.dequant import Tensor
    if profile == "main_kv":
        from ref.dequant import dequantize_main_kv as decoder
    else:
        from ref.dequant import dequantize_index_k as decoder
    return decoder(Tensor(tuple(packed), (len(packed),)),
                   Tensor(tuple(scales), (len(scales),)),
                   output="bf16").data


class ParityTests(unittest.TestCase):
    def test_private_positions_ordinary_and_trace(self):
        names = tuple(f"private-p{position}-{kind}"
                      for position in (0, 1, 2, 7, 8)
                      for kind in ("ordinary", "trace"))
        cases = [FIXTURES[name] for name in names]
        for case, response in zip(cases, execute_all(cases)):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_rotary_seams_and_formal_lengths(self):
        case = FIXTURES["private-p7-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        shape = case.material.shape
        tail = shape.head_dim - ROPE_DIM
        index_tail = shape.index_head_dim - ROPE_DIM
        self.assertEqual(response["main_rotated_bf16"][:tail],
                         response["latent_bf16"][:tail])
        self.assertEqual(response["index_rotated_bf16"][:index_tail],
                         response["index_normalized_bf16"][:index_tail])
        self.assertNotEqual(response["main_rotated_bf16"][tail:],
                            response["latent_bf16"][tail:])
        self.assertNotEqual(response["index_rotated_bf16"][index_tail:],
                            response["index_normalized_bf16"][index_tail:])
        self.assertEqual(len(response["main_packed"]),
                         shape.head_dim // 2)
        self.assertEqual(len(response["main_scales"]),
                         shape.head_dim // 16)
        self.assertEqual(len(response["index_packed"]),
                         shape.index_head_dim // 2)
        self.assertEqual(len(response["index_scales"]),
                         shape.index_head_dim // 32)

    def test_second_private_shape(self):
        for name in ("wide-p7-ordinary", "wide-p7-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
                self.assertEqual(len(response["main_packed"]), WIDE[1] // 2)
                self.assertEqual(len(response["index_packed"]), WIDE[2] // 2)

    def test_context_endpoint(self):
        case = FIXTURES["private-endpoint-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["position"], CONTEXT - 1)

    def test_zero_and_signed_zero(self):
        for name in ("private-zero-p7-trace", "private-signed-zero-p7-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                check_case(self, case, response)
        signed = execute_all([FIXTURES["private-signed-zero-p7-trace"]])[0]
        self.assertTrue(any(byte & 0x88 for byte in signed["index_packed"]))
        self.assertTrue(all(bits & 0x7FFF == 0
                            for bits in signed["index_rotated_bf16"]))

    def test_natural_index_row_reconstructs_inf(self):
        case = FIXTURES["private-index-inf-p7-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        decoded = _decoded(response["index_packed"], response["index_scales"],
                           "index_qk")
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in decoded))
        reference = expected_case(case)
        self.assertEqual(
            decoded,
            _decoded(reference["index_packed"], reference["index_scales"],
                     "index_qk"))

    def test_public_shape_is_explicitly_dispatched(self):
        """The full model shape is a directed opt-in numerical case.

        Building its request and one observed reference costs a 10.3 MiB line
        and 2.6M main-weight products, so the default suites exercise only the
        bounded private shapes; the C++ consumer/contract smoke covers the
        complete shape.  ``--case public-p7-trace`` opts into the full oracle.
        """
        ordinary = FIXTURES["public-p7-ordinary"]
        traced = FIXTURES["public-p7-trace"]
        self.assertEqual((ordinary.material.shape.dim,
                          ordinary.material.shape.head_dim,
                          ordinary.material.shape.index_head_dim), PUBLIC)
        self.assertFalse(ordinary.trace)
        self.assertTrue(traced.trace)
        self.assertEqual(wire()._shape(ordinary), "5120x512x128")
        self.assertEqual(wire()._shape(FIXTURES["private-p7-trace"]),
                         "32x96x64")
        self.assertEqual(wire()._shape(FIXTURES["wide-p7-trace"]),
                         "32x128x96")
        self.assertNotEqual(wire()._shape(ordinary),
                            wire()._shape(FIXTURES["private-p7-trace"]))

    def test_ordinary_and_trace_share_the_same_rows(self):
        ordinary = FIXTURES["private-p7-ordinary"]
        traced = FIXTURES["private-p7-trace"]
        responses = execute_all([ordinary, traced])
        for case, response in zip((ordinary, traced), responses):
            check_case(self, case, response)
        for name in FORMAL_FIELDS:
            self.assertEqual(responses[0][name], responses[1][name], name)

    def test_position_is_the_library_result(self):
        for name in ("private-p0-trace", "private-p8-ordinary",
                     "private-endpoint-trace"):
            case = FIXTURES[name]
            with self.subTest(case=name):
                response = execute_all([case])[0]
                self.assertEqual(response["position"], case.material.position)

    def test_existing_decoders_accept_the_formal_rows(self):
        case = FIXTURES["private-p7-trace"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        reference = expected_case(case)
        for profile, packed_name, scale_name in (
                ("main_kv", "main_packed", "main_scales"),
                ("index_qk", "index_packed", "index_scales")):
            with self.subTest(profile=profile):
                actual = _decoded(response[packed_name], response[scale_name],
                                  profile)
                wanted = _decoded(reference[packed_name],
                                  reference[scale_name], profile)
                self.assertEqual(actual, wanted)
                self.assertEqual(
                    len(actual),
                    case.material.shape.head_dim if profile == "main_kv"
                    else case.material.shape.index_head_dim)


class ContractTests(unittest.TestCase):
    def _run(self, names):
        cases = [FIXTURES[name] for name in names]
        return list(zip(cases, execute_all(cases)))

    def test_external_rejections_are_atomic(self):
        names = ("bad-x-trace", "bad-x-ordinary", "bad-wkv-trace",
                 "bad-norm-trace", "bad-wk-trace", "bad-k-norm-trace",
                 "context-position-trace", "budget-zero-trace",
                 "budget-high-trace", "short-out-trace", "alias-work-trace")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["workspace_changed"], 0)
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)

    def test_main_domain_failures_do_not_publish(self):
        names = ("main-overflow-trace", "main-scale-domain-trace")
        for case, response in self._run(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["error"], "invalid_argument")
                self.assertEqual(response["formal_changed"], 0)
                self.assertEqual(response["trace_changed"], 0)
                self.assertFalse(case.external)

    def test_certification_exhaustion_is_runtime(self):
        case = FIXTURES["cert-exhaust-ordinary"]
        response = execute_all([case])[0]
        check_case(self, case, response)
        self.assertEqual(response["error"], "runtime_error")
        self.assertEqual(response["formal_changed"], 0)
        self.assertEqual(response["trace_changed"], 0)


FAKE_SCRIPT = """#!/usr/bin/env python3
import os
import signal
import sys

mode = {mode!r}
payload = open({payload!r}, encoding="utf-8").read().rstrip("\\n")
data = sys.stdin.read()
lines = [line for line in data.splitlines() if line]
if mode == "crash":
    os.kill(os.getpid(), signal.SIGSEGV)
elif mode == "exit":
    print(payload)
    sys.exit(3)
elif mode == "stderr":
    print(payload)
    sys.stderr.write("noise")
elif mode == "garbage":
    print("not-the-protocol")
elif mode == "drop":
    pass
elif mode == "extra":
    print(payload)
    print(payload)
elif mode == "short":
    print(payload[:-1])
elif mode == "missing":
    print(payload.rsplit(" ; ", 1)[0])
elif mode == "mismatch":
    marker = payload.find(" ; main_packed=")
    start = payload.find("=", marker) + 1
    chars = list(payload)
    chars[start] = "0" if chars[start] != "0" else "1"
    print("".join(chars))
else:
    for _ in lines:
        print(payload)
"""


class HarnessTests(unittest.TestCase):
    class ErrorCase(unittest.TestCase):
        def runTest(self):
            raise RuntimeError("P0057 error control")

    class SkipCase(unittest.TestCase):
        def runTest(self):
            self.skipTest("P0057 skip control")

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
                with _patched_environ({"LD_PRELOAD": "/existing.so"}):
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
                    ["--asan-exe", str(fake), "--asan-preload",
                     str(Path(directory) / "missing"),
                     "--suite", "harness", "--case", "no-match"]):
                with self.assertRaises(SystemExit):
                    self.invoke(arguments)

    def test_missing_executable_and_bad_runs(self):
        case = FIXTURES["private-p7-trace"]
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaises(ExecutorFailure):
                execute(missing, case)
            raw = _raw_response(case)
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            for mode in ("crash", "exit", "stderr", "garbage", "drop",
                         "extra", "short", "missing"):
                path = Path(directory) / mode
                path.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                                   mode=mode))
                path.chmod(0o755)
                with self.subTest(mode=mode):
                    with self.assertRaises(ExecutorFailure):
                        execute(path, case)
            path = Path(directory) / "mismatch"
            path.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                               mode="mismatch"))
            path.chmod(0o755)
            response = execute(path, case)
            with self.assertRaises(AssertionError):
                check(case, response)

    def test_artifacts_capture_raw_bytes_and_identity(self):
        global ARTIFACTS
        self.assertTrue(EXES)
        saved = ARTIFACTS
        case = FIXTURES["private-p7-trace"]
        try:
            with tempfile.TemporaryDirectory() as directory:
                ARTIFACTS = Path(directory)
                execute(EXES[0], case)
                records = [json.loads(path.read_text())
                           for path in sorted(ARTIFACTS.glob("*.json"))]
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(record["cases"], ["private-p7-trace"])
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
                self.assertEqual(Path(record["stderr_file"]).read_bytes(), b"")
        finally:
            ARTIFACTS = saved

    def test_failure_cannot_be_checked_as_success(self):
        case = FIXTURES["bad-x-trace"]
        shape = case.material.shape
        response = {
            "n": shape.packed_length,
            "workspace_changed": 0,
            "formal_changed": 1,
            "trace_changed": 1,
            "readonly_changed": 0,
            "tails_intact": 1,
            "mxcsr_changed": 0,
            "position": 7,
            "main_packed": (0,) * shape.packed_length,
            "main_scales": (0,) * shape.scale_length,
            "index_packed": (0,) * shape.index_packed_length,
            "index_scales": (0,) * shape.index_scale_length,
            "latent_bf16": (0,) * shape.head_dim,
            "main_rotated_bf16": (0,) * shape.head_dim,
            "index_projected_bf16": (0,) * shape.index_head_dim,
            "index_normalized_bf16": (0,) * shape.index_head_dim,
            "index_rotated_bf16": (0,) * shape.index_head_dim,
        }
        with self.assertRaises(AssertionError):
            check(case, response)

    def test_no_match_and_partial_filters_are_nonzero(self):
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity", "--case",
            "__p0057_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        code, output, _ = self.invoke([
            "--exe", str(EXES[0]), "--suite", "parity",
            "--case", "private_p7_trace", "--case", "__p0057_no_match__"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)

    def test_fixture_filter_respects_suite(self):
        for suite, expected in (("parity", 2), ("contract", 0),
                                ("harness", 2)):
            code, output, _ = self.invoke([
                "--exe", str(EXES[0]), "--suite", suite, "--case",
                "bad-x-trace"])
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
        self.assertEqual(summary["protocol"]["version"], VERSION)

    def test_protocol_faults_are_nonzero_and_library_errors_are_rc0(self):
        global ARTIFACTS
        sample = FIXTURES["private-p7-trace"]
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
                        self.assertEqual(process.stdout, b"")
                        self.assertNotEqual(process.stderr, b"")
                rejection = FIXTURES["context-position-trace"]
                process = _raw_probe(EXES[0], rejection,
                                     wire().request(rejection))
                self.assertEqual(process.returncode, 0)
                self.assertEqual(process.stderr, b"")
                self.assertTrue(process.stdout.startswith(
                    f"{VERSION} err invalid_argument ".encode()))
            finally:
                ARTIFACTS = saved

    def test_repeated_executable_disagreement_is_detected(self):
        global EXES
        case = FIXTURES["private-p7-trace"]
        raw = _raw_response(case)
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "raw.txt"
            payload.write_text(raw + "\n")
            fake = Path(directory) / "mismatch"
            fake.write_text(FAKE_SCRIPT.format(payload=str(payload),
                                               mode="mismatch"))
            fake.chmod(0o755)
            saved = list(EXES)
            try:
                EXES = [saved[0], fake]
                with self.assertRaises(AssertionError):
                    execute_all([case])
            finally:
                EXES = saved
        check(case, execute(EXES[0], case))

    def test_artifacts_target_must_be_new(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                self.invoke(["--exe", str(EXES[0]), "--suite", "harness",
                             "--case", "no-match", "--artifacts", directory])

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
                    script, Case("fake-capture", FIXTURES["private-p7-trace"]
                                 .material), request)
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
            finally:
                ARTIFACTS = saved_artifacts
                EXE_IDENTITIES = saved_executables
            script.write_bytes(script.read_bytes() + b"\n# drift\n")
            self.assertNotEqual(
                _exe_identities([script]),
                {str(script.resolve()): before})
            self.assertIsNone(_exe_identity(missing))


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


def _raw_response(case):
    process = _raw_probe(EXES[0], case, wire().request(case), timeout=1800)
    if process.returncode or process.stderr or not process.stdout.strip():
        raise AssertionError(
            f"cannot read a raw response: {process.returncode} "
            f"{process.stderr[-2000:]}")
    return process.stdout.decode("utf-8").strip()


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
        resultclass=seeded.RecordingResult).run(suite)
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
        description="P0057 ratio-1 dual-row production acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path,
                        help="append and mark this executable for sanitizer "
                             "preloading (requires --asan-preload)")
    parser.add_argument("--asan-preload", type=Path)
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--artifacts", type=Path,
                        help="new directory for raw stdin/stdout/stderr/rc")
    parser.add_argument("--source", action="append", default=[], type=Path,
                        help="reviewed source/module identity to record")
    parser.add_argument("--executor-source", action="append", default=[],
                        type=Path, help="C++ executor/consumer source identity")
    arguments = parser.parse_args(argv)
    EXES = list(dict.fromkeys([*arguments.exe, *arguments.asan_exe]))
    EXE_IDENTITIES = _exe_identities(EXES)
    ASAN_EXES = {path.resolve() for path in arguments.asan_exe}
    ASAN_PRELOAD = arguments.asan_preload
    if bool(ASAN_EXES) != (ASAN_PRELOAD is not None):
        parser.error("--asan-exe and --asan-preload must be used together")
    if ASAN_PRELOAD is not None and not ASAN_PRELOAD.is_file():
        parser.error("--asan-preload must name an existing library")
    if not EXES:
        parser.error("--exe is required")
    for path in (*arguments.source, *arguments.executor_source):
        if not path.is_file():
            parser.error(f"identity source is missing: {path}")
    SOURCE_IDENTITIES = _identity_map(
        (*DEFAULT_IDENTITY_PATHS, *arguments.source,
         *arguments.executor_source))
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
