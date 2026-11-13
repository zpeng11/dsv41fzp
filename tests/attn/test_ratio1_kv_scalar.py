#!/usr/bin/env python3
"""P0057 production ratio-1 same-latent dual-row scalar acceptance.

Drives tests/attn/ratio1_kv_exec.cpp, which links the production df_attn and
returns the formal rows and every observed stage.  Numeric truth comes only
from the reviewed ``ref/ratio1_kv.py`` ordinary/trace common core; one observed
evaluation is cached per material and shared by the ordinary and trace
responses.

Suites (selectable with --suite, and --case <token> for single-method
selection):
  parity       bounded private shapes, ordinary and trace, versus ref; numeric
               rejection and certification exhaustion report the ref's class
  environment  a representative batch, including subnormal latent rows, is
               identical under every MXCSR rounding/FTZ/DAZ mode and sticky state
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

import candidate_indexer_fixture as seeded  # noqa: E402
from ref import ratio1_kv as impl  # noqa: E402

CONTEXT = impl._CONTEXT
ROPE_DIM = impl._ROPE_DIM
FORMAL_FIELDS = ("position", "main_packed", "main_scales", "index_packed",
                 "index_scales")
TRACE_FIELDS = ("latent_bf16", "main_rotated_bf16", "index_projected_bf16",
                "index_normalized_bf16", "index_rotated_bf16")
BYTE_FIELDS = frozenset(("main_packed", "main_scales", "index_packed",
                         "index_scales"))
PRIVATE = (32, 96, 64)
WIDE = (32, 128, 96)


class HarnessError(Exception):
    """Any executor protocol violation; never a test skip."""


@dataclasses.dataclass(frozen=True)
class Shape:
    dim: int = PRIVATE[0]
    head_dim: int = PRIVATE[1]
    index_head_dim: int = PRIVATE[2]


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
    expected_error: str = None


def _from_params(shape, position, x, params):
    return Material(shape, position, tuple(x), tuple(params.wkv_weight_bf16),
                    tuple(params.norm_weight_bf16),
                    tuple(params.wk_weight_bf16),
                    tuple(params.k_norm_weight_bf16))


def _normal(position, shape=Shape(), offset=0):
    x, position, params = seeded.ratio1_fixture(
        dim=shape.dim, head_dim=shape.head_dim,
        index_head_dim=shape.index_head_dim, position=position, offset=offset)
    return _from_params(shape, position, x, params)


def _zero(position, shape=Shape()):
    x, position, params = seeded.ratio1_zero_fixture(
        dim=shape.dim, head_dim=shape.head_dim,
        index_head_dim=shape.index_head_dim, position=position)
    return _from_params(shape, position, x, params)


def _signed_zero(position=7, shape=Shape()):
    x = (0x3F80,) + (0,) * (shape.dim - 1)
    return Material(shape, position, x, (0,) * (shape.head_dim * shape.dim),
                    (0xBF80,) * shape.head_dim,
                    (0,) * (shape.index_head_dim * shape.head_dim),
                    (0xBF80,) * shape.index_head_dim)


def _subnormal(position=7, shape=Shape()):
    """A 2**-129 norm gain lands the latent and main rotation in subnormals."""
    base = _normal(position, shape, offset=position)
    return dataclasses.replace(base, norm=(0x0010,) * shape.head_dim)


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
    norm = [0] * shape.head_dim
    norm[0] = 0x3F80
    tail = shape.head_dim - ROPE_DIM
    norm[tail] = 0x7F7F
    norm[tail + 1] = 0x7F7F
    return _projected_constant(position, norm, shape=shape)


def _main_scale_domain(position=3, shape=Shape()):
    norm = [0] * shape.head_dim
    norm[0] = 0x4529
    return _projected_constant(position, norm, shape=shape)


def _projection_overflow(position=7, shape=Shape()):
    base = _zero(position, shape)
    return dataclasses.replace(
        base, x=(0x7F7F,) + base.x[1:], wkv=(0x7F7F,) + base.wkv[1:])


def _poison(field, base=None):
    base = base or _normal(7, offset=7)
    values = getattr(base, field)
    return dataclasses.replace(base, **{field: (0x7F80,) + values[1:]})


def build_fixtures():
    fixtures = {}

    def add(case):
        if case.name in fixtures:
            raise AssertionError(f"duplicate fixture {case.name}")
        fixtures[case.name] = case

    for position in (0, 1, 2, 7, 8):
        material = _normal(position, offset=position)
        add(Case(f"private-p{position}-trace", material, trace=True))
        add(Case(f"private-p{position}-ordinary", material))
    add(Case("private-zero-p7-trace", _zero(7), trace=True))
    add(Case("private-signed-zero-p7-trace", _signed_zero(), trace=True))
    add(Case("private-subnormal-p7-trace", _subnormal(), trace=True))
    add(Case("private-subnormal-p7-ordinary", _subnormal()))
    add(Case("private-index-inf-p7-trace", _index_inf(), trace=True))
    add(Case("private-endpoint-trace", _normal(CONTEXT - 1, offset=5),
             trace=True))
    wide = Shape(*WIDE)
    material = _normal(7, shape=wide, offset=7)
    add(Case("wide-p7-trace", material, trace=True))
    add(Case("wide-p7-ordinary", material))

    for field in ("x", "wkv", "norm", "wk", "k_norm"):
        add(Case(f"bad-{field}-trace", _poison(field), trace=True,
                 expected_error="invalid_argument"))
    add(Case("bad-x-ordinary", _poison("x"),
             expected_error="invalid_argument"))
    add(Case("projection-overflow-trace", _projection_overflow(), trace=True,
             expected_error="invalid_argument"))
    add(Case("main-overflow-trace", _main_overflow(), trace=True,
             expected_error="invalid_argument"))
    add(Case("main-scale-domain-trace", _main_scale_domain(), trace=True,
             expected_error="invalid_argument"))
    add(Case("cert-exhaust-ordinary",
             dataclasses.replace(_normal(7, offset=7), budget=1),
             expected_error="runtime_error"))
    return fixtures


FIXTURES = build_fixtures()


def _map_error(error):
    if isinstance(error, ArithmeticError) and not isinstance(error,
                                                              OverflowError):
        return "runtime_error"
    return "invalid_argument"


@lru_cache(maxsize=None)
def _reference(material):
    """Evaluate the reviewed core once, observed, for ordinary and trace."""
    shape = material.shape
    try:
        trace = impl._ratio1_kv(
            material.x, material.position,
            impl.Ratio1KvParams(material.wkv, material.norm, material.wk,
                                material.k_norm),
            dim=shape.dim, head_dim=shape.head_dim,
            index_head_dim=shape.index_head_dim, observe=True,
            max_precision=material.budget)
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"error": _map_error(error)}
    output = trace.output
    return {
        "position": output.position,
        "main_packed": tuple(output.main_packed),
        "main_scales": tuple(output.main_scales),
        "index_packed": tuple(output.index_packed),
        "index_scales": tuple(output.index_scales),
        **{name: tuple(getattr(trace, name)) for name in TRACE_FIELDS},
    }


def expected_case(case):
    reference = _reference(case.material)
    if case.expected_error is not None:
        return {"error": case.expected_error}
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: reviewed reference failed: {reference['error']}")
    names = FORMAL_FIELDS + (TRACE_FIELDS if case.trace else ())
    return {name: reference[name] for name in names}


# ---------------------------------------------------------------- protocol ---

def _hex(values, width):
    return "".join(f"{value:0{width}x}" for value in values)


def request_line(case):
    material = case.material
    shape = material.shape
    header = (f"evaluate shape={shape.dim}x{shape.head_dim}x"
              f"{shape.index_head_dim} position={material.position} "
              f"trace={int(case.trace)} budget={material.budget}")
    payload = " ; ".join((
        "x=" + _hex(material.x, 4),
        "wkv_weight_bf16=" + _hex(material.wkv, 4),
        "norm_weight_bf16=" + _hex(material.norm, 4),
        "wk_weight_bf16=" + _hex(material.wk, 4),
        "k_norm_weight_bf16=" + _hex(material.k_norm, 4),
    ))
    return header + " : " + payload


def parse_response(case, line):
    if line in ("err kind=invalid_argument", "err kind=runtime_error"):
        return {"error": line.split("=", 1)[1]}
    segments = line.split(" ; ")
    if segments[0] != "ok":
        raise HarnessError(f"{case.name}: malformed response {line[:200]!r}")
    names = FORMAL_FIELDS + (TRACE_FIELDS if case.trace else ())
    if len(segments) - 1 != len(names):
        raise HarnessError(f"{case.name}: response field count differs")
    response = {}
    for name, segment in zip(names, segments[1:]):
        key, _, value = segment.partition("=")
        if key != name:
            raise HarnessError(f"{case.name}: field order differs at {key!r}")
        if name == "position":
            response[name] = int(value)
            continue
        width = 2 if name in BYTE_FIELDS else 4
        if len(value) % width:
            raise HarnessError(f"{case.name}: malformed {name} encoding")
        response[name] = tuple(int(value[index:index + width], 16)
                               for index in range(0, len(value), width))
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
        test.assertEqual(_reference(case.material).get("error"),
                         wanted["error"], f"{case.name}: ref class differs")
        return
    test.assertNotIn("error", response, case.name)
    for name, target in wanted.items():
        test.assertEqual(response[name], target, f"{case.name}.{name}")


def _decoded(packed, scales, profile):
    from ref.dequant import Tensor
    if profile == "main_kv":
        from ref.dequant import dequantize_main_kv as decoder
    else:
        from ref.dequant import dequantize_index_k as decoder
    return decoder(Tensor(tuple(packed), (len(packed),)),
                   Tensor(tuple(scales), (len(scales),)),
                   output="bf16").data


# ------------------------------------------------------------- parity suite --

class ParityTests(unittest.TestCase):
    def test_private_positions_ordinary_and_trace(self):
        names = tuple(f"private-p{position}-{kind}"
                      for position in (0, 1, 2, 7, 8)
                      for kind in ("ordinary", "trace"))
        for case, response in run_named(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)

    def test_rotary_seams_and_formal_lengths(self):
        (case, response), = run_named(["private-p7-trace"])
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
        self.assertEqual(len(response["main_packed"]), shape.head_dim // 2)
        self.assertEqual(len(response["main_scales"]), shape.head_dim // 16)
        self.assertEqual(len(response["index_packed"]),
                         shape.index_head_dim // 2)
        self.assertEqual(len(response["index_scales"]),
                         shape.index_head_dim // 32)

    def test_second_private_shape_and_context_endpoint(self):
        for case, response in run_named(["wide-p7-ordinary", "wide-p7-trace",
                                         "private-endpoint-trace"]):
            with self.subTest(case=case.name):
                check_case(self, case, response)
                self.assertEqual(response["position"], case.material.position)

    def test_zero_signed_zero_and_subnormal(self):
        names = ("private-zero-p7-trace", "private-signed-zero-p7-trace",
                 "private-subnormal-p7-trace", "private-subnormal-p7-ordinary")
        responses = dict(run_named(names))
        for case, response in responses.items():
            with self.subTest(case=case.name):
                check_case(self, case, response)
        signed = responses[FIXTURES["private-signed-zero-p7-trace"]]
        self.assertTrue(any(byte & 0x88 for byte in signed["index_packed"]))
        self.assertTrue(all(bits & 0x7FFF == 0
                            for bits in signed["index_rotated_bf16"]))
        subnormal = responses[FIXTURES["private-subnormal-p7-trace"]]
        self.assertTrue(any(subnormal16(bits)
                            for bits in subnormal["main_rotated_bf16"]))

    def test_natural_index_row_reconstructs_inf(self):
        (case, response), = run_named(["private-index-inf-p7-trace"])
        check_case(self, case, response)
        decoded = _decoded(response["index_packed"], response["index_scales"],
                           "index_qk")
        self.assertTrue(any((bits & 0x7FFF) == 0x7F80 for bits in decoded))

    def test_ordinary_and_trace_share_the_same_rows(self):
        responses = run_named(["private-p7-ordinary", "private-p7-trace"])
        for case, response in responses:
            check_case(self, case, response)
        for name in FORMAL_FIELDS:
            self.assertEqual(responses[0][1][name], responses[1][1][name], name)

    def test_existing_decoders_accept_the_formal_rows(self):
        (case, response), = run_named(["private-p7-trace"])
        check_case(self, case, response)
        for profile, packed, scales, width in (
                ("main_kv", "main_packed", "main_scales",
                 case.material.shape.head_dim),
                ("index_qk", "index_packed", "index_scales",
                 case.material.shape.index_head_dim)):
            with self.subTest(profile=profile):
                self.assertEqual(len(_decoded(response[packed],
                                              response[scales], profile)),
                                 width)

    def test_numeric_rejection_and_certification_exhaustion(self):
        names = tuple(name for name, case in FIXTURES.items()
                      if case.expected_error is not None)
        for case, response in run_named(names):
            with self.subTest(case=case.name):
                check_case(self, case, response)


# -------------------------------------------------------- environment suite --

MXCSR_MODES = ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz")
MXCSR_STATUSES = ("0", "3f")
ENVIRONMENT_CASES = (
    "private-p7-trace", "private-p7-ordinary", "private-subnormal-p7-trace",
    "private-subnormal-p7-ordinary", "private-index-inf-p7-trace",
    "bad-x-trace", "main-overflow-trace", "cert-exhaust-ordinary",
)


def subnormal16(bits):
    return (bits & 0x7F80) == 0 and (bits & 0x007F) != 0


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
