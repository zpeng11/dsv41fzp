#!/usr/bin/env python3
"""P0036 production mHC / RMSNorm scalar acceptance (executor-backed).

Drives tests/core/mhc_exec.cpp, which links the production df_core scalar and
returns every contracted stage.  Ordinary and trace entry points are compared
field by field against the previous level ref/mhc.py and the accepted independent
expectations of tests/core/mhc_expected.py; no expectation calls a ref/mhc.py
entry, Decimal exponential or libm, and each expectation stage consumes only the
bits of the earlier expected stage.  The old P0035 suite is never re-collected;
only mhc_expected fixtures/expectations are reused.

Suites (selectable with --suite, and --case <token> for exact single-method
selection; an unknown token is a non-zero "no tests selected" error):
  parity      all five public entries, ordinary and trace, versus both levels
  nonlinear   rsqrt/exp/sigmoid certified rounding, bounds, saturation, subnormal,
              stepwise non-finite rejection, final BF16, certification budget
  wiring      test-side Single-Pass orchestration over actual C++ base results
  sensitivity fault fixtures proven to move a named completed stage, plus test-side
              completed mis-wiring variants; the same fixture makes a production
              source mutation of that stage observable
  harness     executor protocol faults fail closed; skip and error are rejected

Reuse for other test modules (e.g. a source-mutation gate): import this module and
build a Client from an executor path, then call the stage methods; the same Client
is what the suites here drive.  Single discriminating case, e.g.
  python3 tests/core/test_mhc_scalar.py --exe <df_mhc_exec> --suite sensitivity \
      --case projection
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(ROOT / "tests" / "core"))

import mhc_expected as expected
import test_formats as fmt
from ref import mhc as ref

H = expected.H
T = expected.T
ROWS = expected.ROWS
ROUNDS = T - 1
DEPTH = 4
WIDTH = H * DEPTH
NORM_EPS = expected.NORM_EPS


class HarnessError(Exception):
    """Any executor protocol violation; never a test skip."""


def fp32(exact, negative_zero=False):
    return expected.fp32(exact, negative_zero)


def bf16(exact, negative_zero=False):
    return fmt.nearest_bf16_bits(fp32(exact, negative_zero))


def widen16(bits):
    return bits << 16


# ---------------------------------------------------------------- protocol ---

RMS_ORD = ("output",)
RMS_TRACE = expected.RMS_FIELDS
MIXES_ORD = ("pre", "post", "comb")
FLAT_SPLIT = (
    "pre_logits_bits", "pre_sigmoid_bits", "post_logits_bits", "post_sigmoid_bits",
    "comb_logits_bits", "row_max_bits", "shifted_bits", "exp_bits",
    "initial_row_denominators_bits", "softmax_bits",
    "initial_column_denominators_bits", "initial_comb_bits",
)
ROUND_SPLIT = (
    "iteration_row_denominators_bits", "iteration_row_comb_bits",
    "iteration_column_denominators_bits", "iteration_column_comb_bits",
)
SPLIT_TRACE = FLAT_SPLIT + ROUND_SPLIT
SPLIT_FIELDS = ("pre", "post", "comb") + SPLIT_TRACE
MIXES_TRACE = ("pre", "post", "comb", "mean_bits", "denominator_bits", "inverse_bits",
               "linear_bits", "mixes_bits") + SPLIT_TRACE
PRE_TRACE = expected.PRE_FIELDS
POST_TRACE = expected.POST_FIELDS


def widths(names):
    return {name: (16 if name == "output" else 32) for name in names}


def split_lengths():
    """Exact token count of every split/Sinkhorn stage from the fixed H and T."""
    return {
        "pre": H, "post": H, "comb": H * H,
        "pre_logits_bits": H, "pre_sigmoid_bits": H, "post_logits_bits": H,
        "post_sigmoid_bits": H, "comb_logits_bits": H * H, "row_max_bits": H,
        "shifted_bits": H * H, "exp_bits": H * H,
        "initial_row_denominators_bits": H, "softmax_bits": H * H,
        "initial_column_denominators_bits": H, "initial_comb_bits": H * H,
        "iteration_row_denominators_bits": ROUNDS * H,
        "iteration_row_comb_bits": ROUNDS * H * H,
        "iteration_column_denominators_bits": ROUNDS * H,
        "iteration_column_comb_bits": ROUNDS * H * H,
    }


def rms_lengths(dim, traced):
    lengths = {"output": dim}
    if traced:
        lengths.update({"mean_bits": 1, "denominator_bits": 1, "inverse_bits": 1,
                        "normalized_bits": dim, "weighted_bits": dim})
    return lengths


def mixes_lengths(traced):
    lengths = {"pre": H, "post": H, "comb": H * H}
    if traced:
        lengths.update({"mean_bits": 1, "denominator_bits": 1, "inverse_bits": 1,
                        "linear_bits": ROWS, "mixes_bits": ROWS})
        lengths.update(split_lengths())
    return lengths


def pre_lengths(dim, traced):
    lengths = {"output": dim}
    if traced:
        lengths["collapsed_bits"] = dim
    return lengths


def post_lengths(dim, traced):
    lengths = {"output": H * dim}
    if traced:
        lengths.update({"expanded_bits": H * dim, "mixed_bits": H * dim,
                        "merged_bits": H * dim})
    return lengths


@dataclass
class Call:
    name: str
    op: str
    sections: tuple
    keys: tuple = ()
    fields: tuple = ()
    lengths: dict = None
    width: dict = None

    def line(self):
        head = self.op + "".join(f" {key}={value}" for key, value in self.keys)
        body = " ; ".join(self._section(values, bits) for values, bits in self.sections)
        return f"{head} : {body}"

    @staticmethod
    def _section(values, bits):
        digits = bits // 4
        return " ".join(f"{value:0{digits}x}" for value in values)


def S16(values):
    return (tuple(values), 16)


def S32(values):
    return (tuple(values), 32)


def call(name, op, sections, keys=(), fields=(), lengths=None):
    """Build one request; ``lengths`` is the exact token count of every field."""
    if fields and not lengths:
        raise ValueError("a response-schema request needs per-field token counts")
    if lengths and set(lengths) != set(fields):
        raise ValueError("lengths must cover exactly the response fields")
    return Call(name, op, tuple(sections), tuple(keys), tuple(fields),
                None if lengths is None else dict(lengths), widths(fields))


_ERR = re.compile(r"err kind=(invalid_argument|overflow_error|runtime_error)")


def parse_response(request, line):
    if line.startswith("err "):
        match = _ERR.fullmatch(line)
        if not match:
            raise HarnessError(f"{request.name}: malformed error response {line!r}")
        return {"error": match.group(1)}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise HarnessError(f"{request.name}: malformed response {line[:200]!r}")
    result = {}
    for segment in segments[1:]:
        if "=" not in segment:
            raise HarnessError(f"{request.name}: response field lacks '='")
        key, value = segment.split("=", 1)
        if key in result or key not in request.lengths:
            raise HarnessError(f"{request.name}: unknown or duplicate field {key!r}")
        tokens = value.split()
        if len(tokens) != request.lengths[key]:
            raise HarnessError(
                f"{request.name}: {key} has {len(tokens)} tokens, expected "
                f"{request.lengths[key]}")
        digits = request.width[key] // 4
        if any(not re.fullmatch(rf"[0-9a-f]{{{digits}}}", token) for token in tokens):
            raise HarnessError(f"{request.name}: malformed {key} bit pattern")
        result[key] = tuple(int(token, 16) for token in tokens)
    if set(result) != set(request.fields):
        raise HarnessError(
            f"{request.name}: response fields differ: {set(result) ^ set(request.fields)}")
    return result


class Client:
    """Executor client: importable, holds one executable path and its arguments."""

    def __init__(self, exe, args=()):
        self.exe = Path(exe)
        self.args = list(args)

    def raw(self, texts, extra_args=()):
        payload = "".join(f"{text}\n" for text in texts)
        try:
            process = subprocess.run(
                [str(self.exe), *self.args, *extra_args], input=payload,
                capture_output=True, text=True, timeout=900)
        except OSError as error:
            raise HarnessError(f"cannot launch executor {self.exe}: {error}") from error
        if process.returncode:
            raise HarnessError(
                f"executor exited {process.returncode}: {process.stderr[-2000:]}")
        if process.stderr:
            raise HarnessError(f"executor emitted diagnostics: {process.stderr[-2000:]}")
        return process.stdout.splitlines()

    def call(self, requests, extra_args=()):
        lines = self.raw([request.line() for request in requests], extra_args)
        if len(lines) != len(requests):
            raise HarnessError(f"expected {len(requests)} responses, got {len(lines)}")
        return [parse_response(request, line) for request, line in zip(requests, lines)]

    def rms_norm(self, x, weight, traced=False):
        return self.call([call("rms", "trace_rms_norm" if traced else "rms_norm",
                               [S16(x), S16(weight)],
                               fields=RMS_TRACE if traced else RMS_ORD,
                               lengths=rms_lengths(len(x), traced))])[0]

    def mixes(self, residual, fn, scale, base, traced=False, depth=DEPTH, cert=None):
        keys = [("dim", depth)] + ([] if cert is None else [("cert", cert)])
        return self.call([call("mixes", "trace_hc_mixes" if traced else "hc_mixes",
                               [S16(residual), S32(fn), S32(scale), S32(base)],
                               keys=keys, fields=MIXES_TRACE if traced else MIXES_ORD,
                               lengths=mixes_lengths(traced))])[0]

    def split(self, mixes, scale, base, traced=False, cert=None):
        keys = [] if cert is None else [("cert", cert)]
        fields = SPLIT_FIELDS if traced else MIXES_ORD
        return self.call([call("split", "trace_hc_split_sinkhorn" if traced
                               else "hc_split_sinkhorn",
                               [S32(mixes), S32(scale), S32(base)],
                               keys=keys, fields=fields,
                               lengths=split_lengths() if traced
                               else {"pre": H, "post": H, "comb": H * H})])[0]

    def pre(self, residual, pre, traced=False):
        dim = len(residual) // H
        return self.call([call("pre", "trace_hc_pre" if traced else "hc_pre",
                               [S16(residual), S32(pre)],
                               fields=PRE_TRACE if traced else RMS_ORD,
                               lengths=pre_lengths(dim, traced))])[0]

    def post(self, x, residual, post, comb, traced=False):
        return self.call([call("post", "trace_hc_post" if traced else "hc_post",
                               [S16(x), S16(residual), S32(post), S32(comb)],
                               fields=POST_TRACE if traced else RMS_ORD,
                               lengths=post_lengths(len(x), traced))])[0]

    def nonlinear(self, op, argument, precision=None, bounds=False):
        keys = [] if precision is None else [("precision", precision)]
        fields = ("lower", "upper") if bounds else ("value",)
        response = self.call([call("nonlinear", op, [S32((argument,))],
                                   keys=keys, fields=fields,
                                   lengths={name: 1 for name in fields})])[0]
        if "error" in response:
            return response
        return {name: value[0] for name, value in response.items()}


_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None or isinstance(_CLIENT, Path):
        _CLIENT = Client(_CLIENT)
    return _CLIENT


def execute(requests, extra_args=()):
    return client().call(requests, extra_args)


# ------------------------------------------------------------- assembling ----

def _rows(flat, count, width):
    if len(flat) != count * width:
        raise HarnessError(f"iteration matrix has {len(flat)} tokens, expected {count * width}")
    return tuple(tuple(flat[index * width:(index + 1) * width]) for index in range(count))


def assemble_split(response):
    record = {name: response[name] for name in FLAT_SPLIT}
    record["output"] = (response["pre"], response["post"], response["comb"])
    record["iteration_row_denominators_bits"] = _rows(
        response["iteration_row_denominators_bits"], ROUNDS, H)
    record["iteration_row_comb_bits"] = _rows(
        response["iteration_row_comb_bits"], ROUNDS, H * H)
    record["iteration_column_denominators_bits"] = _rows(
        response["iteration_column_denominators_bits"], ROUNDS, H)
    record["iteration_column_comb_bits"] = _rows(
        response["iteration_column_comb_bits"], ROUNDS, H * H)
    return record


def assemble_mixes(response):
    return {
        "output": (response["pre"], response["post"], response["comb"]),
        "mean_bits": response["mean_bits"], "denominator_bits": response["denominator_bits"],
        "inverse_bits": response["inverse_bits"], "linear_bits": response["linear_bits"],
        "mixes_bits": response["mixes_bits"],
        "split": assemble_split(response),
    }


def ref_split_record(trace):
    return {name: getattr(trace, name) for name in expected.SPLIT_FIELDS}


def ref_mixes_record(trace):
    return {
        "output": trace.output, "mean_bits": trace.mean_bits,
        "denominator_bits": trace.denominator_bits, "inverse_bits": trace.inverse_bits,
        "linear_bits": trace.linear_bits, "mixes_bits": trace.mixes_bits,
        "split": ref_split_record(trace.split),
    }


def ref_record(trace, fields):
    return {name: getattr(trace, name) for name in fields}


def check_record(test, got, wanted, fields, prefix=""):
    for name in fields:
        if name == "split":
            check_record(test, got["split"], wanted["split"], expected.SPLIT_FIELDS,
                         prefix + "split.")
        else:
            got_value, wanted_value = got[name], wanted[name]
            if isinstance(wanted_value, int):
                # A scalar stage must carry exactly its one token.
                test.assertEqual(got_value, (wanted_value,), prefix + name)
            else:
                test.assertEqual(got_value, wanted_value, prefix + name)


# --------------------------------------------------------------- fixtures ----

def seed_fixture(depth=DEPTH, seed=1):
    """Residual and fn rows whose projection order is numerically observable."""
    state = seed * 2654435761 % (2 ** 32)

    def next_value():
        nonlocal state
        state = (1103515245 * state + 12345) % (2 ** 31)
        return state

    residual = tuple(bf16(Fraction((next_value() % 97) - 48, 1 << (next_value() % 9)))
                     for _ in range(H * depth))
    fn = tuple(fp32(Fraction((next_value() % 101) - 50, 1 << (next_value() % 9)))
               for _ in range(ROWS * H * depth))
    return residual, fn


def seed_scale():
    return (fp32(Fraction(3, 2)), fp32(Fraction(1)), fp32(Fraction(-1)))


def seed_base():
    return tuple(fp32(Fraction((index % 5) - 2, 2)) for index in range(ROWS))


def rms_fixture():
    x = tuple(bf16(Fraction(value)) for value in (1, -2, Fraction(1, 2), 0, 3))
    weight = tuple(bf16(Fraction(value))
                   for value in (1, Fraction(-1, 4), 2, Fraction(3, 2), -3))
    return x, weight


def tail_mixes():
    """Mixes spanning sigmoid and exp tails for split/Sinkhorn directed cases."""
    pre = [-200, -1, 0, 200]
    post = [0, -100, 100, 3]
    comb = ((0, -103, -104, -105),
            (-10, -10, -10, -10),
            (-200, -150, Fraction(-1, 2), 0),
            (-1000, -50, -20, Fraction(-1, 2)))
    values = [fp32(Fraction(value)) for value in pre + post]
    values += [fp32(Fraction(value)) for row in comb for value in row]
    scale = (fp32(Fraction(1)),) * 3
    base = tuple(fp32(Fraction(0)) for _ in range(ROWS))
    return tuple(values), scale, base


def block_fixture():
    hidden = tuple(bf16(Fraction((h + 1) * (d + 1) - 6, 8))
                   for h in range(H) for d in range(DEPTH))
    incoming = (fp32(Fraction(1)), fp32(Fraction(0)), fp32(Fraction(0)), fp32(Fraction(0)))
    attn_weight = tuple(bf16(Fraction(value))
                        for value in (1, Fraction(-1, 2), 2, Fraction(3, 2)))
    ffn_weight = tuple(bf16(Fraction(value))
                       for value in (Fraction(1, 2), -2, 1, -1))
    return hidden, incoming, attn_weight, ffn_weight


def block_fn(offset):
    return tuple(fp32(Fraction(((index + offset) % 7) - 3, 16)
                      + Fraction(((index * 3 + k) % 5) - 2, 32))
                 for index in range(ROWS) for k in range(WIDTH))


def block_base(offset):
    return tuple(fp32(Fraction(((index + offset) % 5) - 2, 4)) for index in range(ROWS))


BLOCK_SCALE = (fp32(Fraction(3, 2)), fp32(Fraction(1)), fp32(Fraction(-1)))

RSQRT_EXTRA_ROUNDING_ANCHOR = 899416064
SIGMOID_EXTRA_ROUNDING_ANCHOR = 1070146706


def exp_interval(bits):
    """Outward bracket of the real exp of a nonpositive finite FP32 argument."""
    argument = expected.value(bits)
    if argument > 0:
        raise ValueError("exp_interval expects a nonpositive argument")
    return expected._exp_negative_interval(-argument)


def sqrt_bits(radicand):
    """Correctly rounded FP32 square root by grid search and squared midpoints."""
    low, high = 1, 0x7F7FFFFF
    while low < high:
        middle = (low + high) // 2
        if fmt.expected_binary(middle, 23) ** 2 < radicand:
            low = middle + 1
        else:
            high = middle
    upper = low
    upper_value = fmt.expected_binary(upper, 23)
    if upper_value * upper_value == radicand:
        return upper
    lower = upper - 1
    midpoint = (fmt.expected_binary(lower, 23) + upper_value) / 2
    comparison = midpoint * midpoint
    if comparison > radicand:
        return lower
    if comparison < radicand:
        return upper
    return lower if lower % 2 == 0 else upper


def rsqrt_extra_rounding(bits):
    """Two-step R(1/R(sqrt(x))) variant, which a single-rounded rsqrt must differ from."""
    return fp32(Fraction(1) / expected.value(sqrt_bits(expected.value(bits))))


def normalize_before_projection(residual, fn, inverse_bits):
    """Landing variant that scales each residual input before projecting, not after."""
    flat = [widen16(bits) for bits in residual]
    linear = []
    for row in range(ROWS):
        offset = row * len(flat)
        terms = [expected.mul_bits(expected.mul_bits(flat[k], inverse_bits), fn[offset + k])
                 for k in range(len(flat))]
        linear.append(expected.sequential_sum(terms))
    return tuple(linear)


def sigmoid_extra_rounding(bits):
    """Two-step R(1/(1+R(exp(-x)))) variant for a nonnegative argument."""
    inner = expected.exp_bits(fp32(-expected.value(bits)))
    return fp32(Fraction(1) / (1 + expected.value(inner)))


# ------------------------------------------------------------- parity suite --

class ParityTests(unittest.TestCase):
    def test_rms_norm_ordinary_and_trace_against_both_levels(self):
        x, weight = rms_fixture()
        wanted = expected.expected_rms_norm(x, weight)
        ordinary = client().rms_norm(x, weight)
        trace = client().rms_norm(x, weight, traced=True)
        self.assertEqual(ordinary["output"], wanted["output"])
        check_record(self, trace, wanted, RMS_TRACE)
        check_record(self, trace, ref_record(ref.trace_rms_norm(x, weight), RMS_TRACE),
                     RMS_TRACE)
        self.assertEqual(trace["output"], ordinary["output"])

    def test_hc_mixes_ordinary_and_trace_against_both_levels(self):
        for depth in (DEPTH, 2):
            with self.subTest(depth=depth):
                residual, fn = seed_fixture(depth)
                scale, base = seed_scale(), seed_base()
                wanted = expected.expected_hc_mixes(residual, fn, scale, base)
                ordinary = client().mixes(residual, fn, scale, base, depth=depth)
                trace = client().mixes(residual, fn, scale, base, traced=True, depth=depth)
                self.assertEqual((ordinary["pre"], ordinary["post"], ordinary["comb"]),
                                 wanted["output"])
                check_record(self, assemble_mixes(trace), wanted, expected.MIXES_FIELDS)
                check_record(self, assemble_mixes(trace),
                             ref_mixes_record(ref.trace_hc_mixes(
                                 residual, ref.HcParams(depth, fn, scale, base))),
                             expected.MIXES_FIELDS)
                self.assertEqual(assemble_mixes(trace)["output"], wanted["output"])

    def test_hc_split_sinkhorn_ordinary_and_trace_against_both_levels(self):
        mixes, scale, base = tail_mixes()
        wanted = expected.expected_split_sinkhorn(mixes, scale, base)
        ordinary = client().split(mixes, scale, base)
        trace = client().split(mixes, scale, base, traced=True)
        self.assertEqual((ordinary["pre"], ordinary["post"], ordinary["comb"]),
                         wanted["output"])
        check_record(self, assemble_split(trace), wanted, expected.SPLIT_FIELDS)
        check_record(self, assemble_split(trace),
                     ref_split_record(ref.trace_hc_split_sinkhorn(mixes, scale, base)),
                     expected.SPLIT_FIELDS)

    def test_hc_pre_and_post_ordinary_and_trace_against_both_levels(self):
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        pre, post, comb = expected.expected_hc_mixes(residual, fn, scale, base)["output"]
        x = (bf16(Fraction(1)),) * DEPTH
        wanted_pre = expected.expected_hc_pre(residual, pre)
        wanted_post = expected.expected_hc_post(x, residual, post, comb)
        ordinary_pre = client().pre(residual, pre)
        trace_pre = client().pre(residual, pre, traced=True)
        ordinary_post = client().post(x, residual, post, comb)
        trace_post = client().post(x, residual, post, comb, traced=True)
        self.assertEqual(ordinary_pre["output"], wanted_pre["output"])
        check_record(self, trace_pre, wanted_pre, PRE_TRACE)
        check_record(self, trace_pre, ref_record(ref.trace_hc_pre(residual, pre), PRE_TRACE),
                     PRE_TRACE)
        self.assertEqual(ordinary_post["output"], wanted_post["output"])
        check_record(self, trace_post, wanted_post, POST_TRACE)
        check_record(self, trace_post,
                     ref_record(ref.trace_hc_post(x, residual, post, comb), POST_TRACE),
                     POST_TRACE)

    def test_final_bf16_inf_allowed_and_reentry_rejected(self):
        residual = (bf16(0),) * (H * DEPTH)
        post = (fp32(Fraction(1842, 100) * 10 ** 18),) * H
        comb = (fp32(Fraction(0)),) * (H * H)
        x = (bf16(Fraction(2) ** 64),) * DEPTH
        wanted = expected.expected_hc_post(x, residual, post, comb)
        ordinary = client().post(x, residual, post, comb)
        trace = client().post(x, residual, post, comb, traced=True)
        self.assertEqual(ordinary["output"], wanted["output"])
        check_record(self, trace, wanted, POST_TRACE)
        self.assertTrue(expected.finite32(wanted["merged_bits"][0]))
        self.assertEqual(ordinary["output"][0], 0x7F80)
        rejected = client().pre(residual[:-1] + (0x7F80,), (fp32(Fraction(1)),) * H)
        self.assertEqual(rejected, {"error": "invalid_argument"})


# ---------------------------------------------------------- nonlinear suite --

class NonlinearTests(unittest.TestCase):
    def test_rsqrt_certified_grid_and_domain_rejection(self):
        for exponent in range(-20, 20):
            for mantissa in (1, 3, 5, 7, 9, 11, 13, 15):
                bits = fp32(fmt.expected_binary((127 + exponent) << 23 | (mantissa << 18), 23))
                self.assertEqual(client().nonlinear("mhc_rsqrt", bits)["value"],
                                 expected.rsqrt_bits(bits))
        for magnitude in (Fraction(2) ** -126, Fraction(3) * Fraction(2) ** -128):
            bits = fp32(magnitude)
            self.assertEqual(client().nonlinear("mhc_rsqrt", bits)["value"],
                             expected.rsqrt_bits(bits))
        for bits in (0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000):
            with self.subTest(reject=hex(bits)):
                self.assertEqual(client().nonlinear("mhc_rsqrt", bits),
                                 {"error": "invalid_argument"})

    def test_rsqrt_is_a_single_rounding_not_a_rounded_sqrt_reciprocal(self):
        single = expected.rsqrt_bits(RSQRT_EXTRA_ROUNDING_ANCHOR)
        self.assertNotEqual(single, rsqrt_extra_rounding(RSQRT_EXTRA_ROUNDING_ANCHOR))
        self.assertEqual(client().nonlinear("mhc_rsqrt", RSQRT_EXTRA_ROUNDING_ANCHOR)["value"],
                         single)

    def test_exp_and_sigmoid_certified_rounding_and_saturation(self):
        for argument in (0, -1, -2, -10, -50, -103, -104, -105, -200, -1000):
            bits = fp32(Fraction(argument))
            with self.subTest(exp=argument):
                self.assertEqual(client().nonlinear("mhc_exp", bits)["value"],
                                 expected.exp_bits(bits))
            with self.subTest(sigmoid=argument):
                self.assertEqual(client().nonlinear("mhc_sigmoid", bits)["value"],
                                 expected.sigmoid_bits(bits))
        for argument in (Fraction(1, 3), Fraction(1), 3, 10, 50, 104, 200, 1000):
            bits = fp32(argument)
            with self.subTest(sigmoid_pos=argument):
                self.assertEqual(client().nonlinear("mhc_sigmoid", bits)["value"],
                                 expected.sigmoid_bits(bits))
        self.assertEqual(client().nonlinear("mhc_exp", fp32(Fraction(-200)))["value"], 0)
        self.assertEqual(client().nonlinear("mhc_sigmoid", fp32(Fraction(-200)))["value"], 0)
        self.assertEqual(client().nonlinear("mhc_sigmoid", fp32(Fraction(200)))["value"],
                         0x3F800000)

    def test_sigmoid_is_a_single_rounding_not_two(self):
        single = expected.sigmoid_bits(SIGMOID_EXTRA_ROUNDING_ANCHOR)
        self.assertNotEqual(single, sigmoid_extra_rounding(SIGMOID_EXTRA_ROUNDING_ANCHOR))
        self.assertEqual(client().nonlinear("mhc_sigmoid", SIGMOID_EXTRA_ROUNDING_ANCHOR)["value"],
                         single)

    def test_bounds_bracket_and_agree_at_full_precision(self):
        # MhcBounds holds rounded endpoints: the independently correctly rounded
        # value must lie between the two rounded endpoints (rounding is monotone),
        # and at full precision both endpoints must round alike to that value.
        for argument in (Fraction(0), Fraction(-1, 2), Fraction(-1), Fraction(-3), -10):
            bits = fp32(argument)
            with self.subTest(exp=argument):
                certified = expected.exp_bits(bits)
                coarse = client().nonlinear("mhc_exp_bounds", bits, precision=192, bounds=True)
                low, high = expected.value(coarse["lower"]), expected.value(coarse["upper"])
                self.assertLessEqual(low, high)
                self.assertLessEqual(low, expected.value(certified))
                self.assertGreaterEqual(high, expected.value(certified))
                full = client().nonlinear("mhc_exp_bounds", bits, precision=12288, bounds=True)
                self.assertEqual(expected.fp32(expected.value(full["lower"])), certified)
                self.assertEqual(expected.fp32(expected.value(full["upper"])), certified)
        for argument in (Fraction(0), Fraction(1, 2), Fraction(-1), 3, -7):
            bits = fp32(argument)
            with self.subTest(sigmoid=argument):
                certified = expected.sigmoid_bits(bits)
                coarse = client().nonlinear("mhc_sigmoid_bounds", bits,
                                            precision=192, bounds=True)
                low, high = expected.value(coarse["lower"]), expected.value(coarse["upper"])
                self.assertLessEqual(low, high)
                self.assertLessEqual(low, expected.value(certified))
                self.assertGreaterEqual(high, expected.value(certified))
                full = client().nonlinear("mhc_sigmoid_bounds", bits,
                                          precision=12288, bounds=True)
                self.assertEqual(expected.fp32(expected.value(full["lower"])), certified)
                self.assertEqual(expected.fp32(expected.value(full["upper"])), certified)

    def test_stepwise_nonfinite_and_domain_rejection(self):
        for bits in (0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001):
            with self.subTest(bits=hex(bits)):
                self.assertEqual(client().nonlinear("mhc_exp", bits),
                                 {"error": "invalid_argument"})
                self.assertEqual(client().nonlinear("mhc_sigmoid", bits),
                                 {"error": "invalid_argument"})
        self.assertEqual(client().nonlinear("mhc_exp", fp32(Fraction(100))),
                         {"error": "invalid_argument"})

    def test_certification_budget_exhaustion_is_a_runtime_error(self):
        # Budget zero is the explicit exhaustion policy; non-saturating arguments
        # only, since a saturation shortcut bypasses certification.
        for op in ("mhc_exp", "mhc_sigmoid"):
            with self.subTest(op=op):
                self.assertEqual(client().nonlinear(op, fp32(Fraction(-1)), precision=0),
                                 {"error": "runtime_error"})
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        self.assertEqual(client().mixes(residual, fn, scale, base, traced=True, cert=0),
                         {"error": "runtime_error"})
        mixes, sscale, sbase = tail_mixes()
        self.assertEqual(client().split(mixes, sscale, sbase, traced=True, cert=0),
                         {"error": "runtime_error"})

    def test_illegal_certification_budget_is_invalid_argument(self):
        for op in ("mhc_exp", "mhc_sigmoid"):
            with self.subTest(op=op):
                self.assertEqual(client().nonlinear(op, fp32(Fraction(-1)), precision=1),
                                 {"error": "invalid_argument"})
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        self.assertEqual(client().mixes(residual, fn, scale, base, traced=True, cert=1),
                         {"error": "invalid_argument"})
        mixes, sscale, sbase = tail_mixes()
        self.assertEqual(client().split(mixes, sscale, sbase, traced=True, cert=1),
                         {"error": "invalid_argument"})

    def test_exp_saturation_threshold_rests_on_an_exact_partial_sum(self):
        # One bounded proof, no host float: the exact rational Taylor partial sum
        # S = sum_{k=0..200} 104**k / k! is below the full series exp(104), so
        # S > 2**150 already forces exp(-104) = 1/exp(104) < 2**-150, which is
        # exactly half the least positive FP32 subnormal 2**-149 and thus rounds
        # to positive zero.  No binary32 value is claimed to sit on a tie.
        total = sum((Fraction(104) ** k / factorial(k) for k in range(201)), Fraction(0))
        self.assertGreater(total, Fraction(2) ** 150)
        self.assertLess(Fraction(1) / total, Fraction(2) ** -150)
        self.assertEqual(Fraction(2) ** -150, Fraction(1, 2) * Fraction(2) ** -149)
        self.assertEqual(client().nonlinear("mhc_exp", fp32(Fraction(-104)))["value"], 0)
        self.assertEqual(client().nonlinear("mhc_exp", fp32(Fraction(-105)))["value"], 0)
        self.assertEqual(client().nonlinear("mhc_sigmoid", fp32(Fraction(-104)))["value"], 0)
        self.assertEqual(client().nonlinear("mhc_sigmoid", fp32(Fraction(104)))["value"],
                         0x3F800000)

    def test_subnormal_and_near_underflow_outputs_are_finite(self):
        for argument in (-87, -103, -104, -105):
            bits = fp32(Fraction(argument))
            low, high = exp_interval(bits)
            self.assertEqual(expected.fp32(low), expected.fp32(high))
            rounded = client().nonlinear("mhc_exp", bits)["value"]
            self.assertTrue((rounded & 0x7FFFFFFF) < 0x7F800000)


# ------------------------------------------------------------- wiring suite --

class SubLayer:
    """Controlled sublayer: records inputs, optionally verifies them, reverses."""

    def __init__(self, label):
        self.label = label
        self.inputs = []

    def strict(self, wanted):
        def run(bits):
            got = tuple(bits)
            self.inputs.append(got)
            if got != wanted:
                raise AssertionError(
                    f"{self.label} input is not the expected RMSNorm output: {got!r}")
            return tuple(reversed(got))
        return run

    def plain(self):
        def run(bits):
            got = tuple(bits)
            self.inputs.append(got)
            return tuple(reversed(got))
        return run


def transpose(comb):
    return tuple(comb[column * H + row] for row in range(H) for column in range(H))


def double_residual(residual):
    return tuple(bf16(expected.value(widen16(bits)) * 2) for bits in residual)


def cpp_block(hidden, incoming, attn, ffn, attn_sub, ffn_sub,
              upstream="attn", residual="current", duplicate_residual=False,
              transpose_comb=False):
    residual_a = tuple(hidden)
    attn_mixes = client().mixes(residual_a, attn[0], attn[1], attn[2])
    attn_pre, attn_post, attn_comb = attn_mixes["pre"], attn_mixes["post"], attn_mixes["comb"]
    folded = client().pre(residual_a, incoming)["output"]
    activated = attn_sub(client().rms_norm(folded, attn[3])["output"])
    hidden_attn = tuple(client().post(activated, residual_a, attn_post, attn_comb)["output"])

    residual_f = hidden_attn
    ffn_mixes = client().mixes(residual_f, ffn[0], ffn[1], ffn[2])
    ffn_pre, ffn_post, ffn_comb = ffn_mixes["pre"], ffn_mixes["post"], ffn_mixes["comb"]
    upstream_pre = attn_pre if upstream == "attn" else ffn_pre
    folded_ffn = client().pre(residual_f, upstream_pre)["output"]
    activated_ffn = ffn_sub(client().rms_norm(folded_ffn, ffn[3])["output"])
    residual_ffn = residual_a if residual == "stale" else residual_f
    if duplicate_residual:
        residual_ffn = double_residual(residual_ffn)
    if transpose_comb:
        ffn_comb = transpose(ffn_comb)
    output = client().post(activated_ffn, residual_ffn, ffn_post, ffn_comb)["output"]
    return tuple(output), ffn_pre, residual_a, residual_f


def expected_block(hidden, incoming, attn, ffn, attn_sub, ffn_sub,
                   upstream="attn", residual="current", duplicate_residual=False,
                   transpose_comb=False):
    residual_a = tuple(hidden)
    attn_mixes = expected.expected_hc_mixes(residual_a, attn[0], attn[1], attn[2])
    attn_pre, attn_post, attn_comb = attn_mixes["output"]
    folded = expected.expected_hc_pre(residual_a, incoming)["output"]
    rms_attn = expected.expected_rms_norm(folded, attn[3])["output"]
    activated = attn_sub(rms_attn)
    hidden_attn = expected.expected_hc_post(activated, residual_a, attn_post, attn_comb)["output"]

    residual_f = tuple(hidden_attn)
    ffn_mixes = expected.expected_hc_mixes(residual_f, ffn[0], ffn[1], ffn[2])
    ffn_pre, ffn_post, ffn_comb = ffn_mixes["output"]
    upstream_pre = attn_pre if upstream == "attn" else ffn_pre
    folded_ffn = expected.expected_hc_pre(residual_f, upstream_pre)["output"]
    rms_ffn = expected.expected_rms_norm(folded_ffn, ffn[3])["output"]
    activated_ffn = ffn_sub(rms_ffn)
    residual_ffn = residual_a if residual == "stale" else residual_f
    if duplicate_residual:
        residual_ffn = double_residual(residual_ffn)
    if transpose_comb:
        ffn_comb = transpose(ffn_comb)
    output = expected.expected_hc_post(activated_ffn, residual_ffn,
                                       ffn_post, ffn_comb)["output"]
    return tuple(output), ffn_pre, residual_a, residual_f, rms_attn, rms_ffn


class WiringTests(unittest.TestCase):
    def test_single_pass_initial_one_hot_and_cross_layer_transfer(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (block_fn(0), BLOCK_SCALE, block_base(0), attn_w)
        ffn = (block_fn(1), BLOCK_SCALE, block_base(2), ffn_w)
        dry = lambda label: SubLayer(label).plain()
        _, _, _, _, rms_attn, rms_ffn = expected_block(
            hidden, incoming, attn, ffn, dry("a1"), dry("f1"))

        attn_layer, ffn_layer = SubLayer("attn"), SubLayer("ffn")
        source = list(hidden)
        first, first_pre, residual_a, residual_f = cpp_block(
            source, incoming, attn, ffn,
            attn_layer.strict(rms_attn), ffn_layer.strict(rms_ffn))
        self.assertEqual(source, list(hidden), "orchestration mutated its input")
        wanted, wanted_pre, wanted_a, wanted_f, _, _ = expected_block(
            hidden, incoming, attn, ffn,
            SubLayer("e1a").strict(rms_attn), SubLayer("e1f").strict(rms_ffn))
        self.assertEqual(residual_a, wanted_a)
        self.assertEqual(residual_f, wanted_f)
        self.assertNotEqual(residual_f, tuple(hidden))
        self.assertEqual(residual_a, tuple(hidden))
        self.assertEqual(first, wanted)
        self.assertEqual(first_pre, wanted_pre)
        self.assertNotEqual(first, tuple(hidden))
        self.assertEqual(attn_layer.inputs, [rms_attn])
        self.assertEqual(ffn_layer.inputs, [rms_ffn])

        snapshot_f = tuple(residual_f)
        _, _, _, _, rms_attn_2, rms_ffn_2 = expected_block(
            first, first_pre, attn, ffn, dry("a2"), dry("f2"))
        second, second_pre, _, second_f = cpp_block(
            first, first_pre, attn, ffn,
            attn_layer.strict(rms_attn_2), ffn_layer.strict(rms_ffn_2))
        wanted_second, wanted_second_pre, _, wanted_second_f, _, _ = expected_block(
            wanted, wanted_pre, attn, ffn,
            SubLayer("e2a").strict(rms_attn_2), SubLayer("e2f").strict(rms_ffn_2))
        self.assertEqual(second, wanted_second)
        self.assertEqual(second_pre, wanted_second_pre)
        self.assertEqual(second_f, wanted_second_f)
        self.assertEqual(residual_f, snapshot_f,
                         "first-layer residual snapshot changed after later stages")
        self.assertEqual(attn_layer.inputs, [rms_attn, rms_attn_2])
        self.assertEqual(ffn_layer.inputs, [rms_ffn, rms_ffn_2])

    def test_second_parameter_set_and_comb_direction(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (block_fn(0), BLOCK_SCALE, block_base(1), attn_w)
        ffn = (block_fn(3), BLOCK_SCALE, block_base(4), ffn_w)
        dry = lambda label: SubLayer(label).plain()
        _, _, _, _, rms_attn, rms_ffn = expected_block(
            hidden, incoming, attn, ffn, dry("a"), dry("f"))
        wanted, wanted_pre, _, _, _, _ = expected_block(
            hidden, incoming, attn, ffn,
            SubLayer("a").strict(rms_attn), SubLayer("f").strict(rms_ffn))
        got, got_pre, _, _ = cpp_block(hidden, incoming, attn, ffn,
                                       SubLayer("a").plain(), SubLayer("f").plain())
        self.assertEqual(got, wanted)
        self.assertEqual(got_pre, wanted_pre)
        comb = client().mixes(hidden, attn[0], attn[1], attn[2])["comb"]
        self.assertNotEqual(tuple(comb), transpose(comb))


# -------------------------------------------------------- sensitivity suite --

class SensitivityTests(unittest.TestCase):
    def test_projection_order_and_reduction_axis_move_a_named_stage(self):
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        correct = expected.expected_hc_mixes(residual, fn, scale, base)
        trace = assemble_mixes(client().mixes(residual, fn, scale, base, traced=True))
        for fault, field in (("reverse-projection", "linear_bits"),
                             ("mean-over-hidden", "mixes_bits")):
            with self.subTest(fault=fault):
                faulted = expected.expected_hc_mixes(residual, fn, scale, base, fault=fault)
                self.assertEqual(trace[field], correct[field])
                self.assertNotEqual(faulted[field], correct[field])
                self.assertNotEqual(faulted[field], trace[field])

    def test_projection_landing_point_moves_a_named_stage(self):
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        correct = expected.expected_hc_mixes(residual, fn, scale, base)
        trace = assemble_mixes(client().mixes(residual, fn, scale, base, traced=True))
        self.assertEqual(trace["linear_bits"], correct["linear_bits"])
        landing = normalize_before_projection(residual, fn, correct["inverse_bits"])
        self.assertNotEqual(landing, correct["linear_bits"])
        self.assertNotEqual(landing, trace["linear_bits"])

    def test_split_axis_order_and_epsilon_move_a_named_stage(self):
        mixes, scale, base = tail_mixes()
        correct = expected.expected_split_sinkhorn(mixes, scale, base)
        trace = assemble_split(client().split(mixes, scale, base, traced=True))
        for fault, field in (("axis-swap", "initial_comb_bits"),
                             ("iteration-order", "iteration_row_comb_bits"),
                             ("init-skip-column", "initial_comb_bits"),
                             ("eps-before-divide", "softmax_bits"),
                             ("omit-eps", "output"),
                             ("eps-is-norm-eps", "initial_comb_bits")):
            with self.subTest(fault=fault):
                faulted = expected.expected_split_sinkhorn(mixes, scale, base, fault=fault)
                self.assertEqual(trace[field], correct[field])
                self.assertNotEqual(faulted[field], correct[field])

    def test_comb_transpose_landing_and_premature_bf16_move_a_named_stage(self):
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        pre, post, comb = expected.expected_hc_mixes(residual, fn, scale, base)["output"]
        x = (bf16(Fraction(1)),) * DEPTH
        correct_post = expected.expected_hc_post(x, residual, post, comb)
        trace_post = client().post(x, residual, post, comb, traced=True)
        self.assertEqual(trace_post["merged_bits"], correct_post["merged_bits"])
        for fault in ("comb-transpose", "omit-residual", "duplicate-residual"):
            with self.subTest(post=fault):
                self.assertNotEqual(
                    expected.expected_hc_post(x, residual, post, comb,
                                              fault=fault)["merged_bits"],
                    correct_post["merged_bits"])
        correct_pre = expected.expected_hc_pre(residual, pre)
        self.assertEqual(client().pre(residual, pre, traced=True)["collapsed_bits"],
                         correct_pre["collapsed_bits"])
        self.assertNotEqual(
            expected.expected_hc_pre(residual, pre, fault="duplicate-residual")["collapsed_bits"],
            correct_pre["collapsed_bits"])
        x_rms, weight = rms_fixture()
        correct_rms = expected.expected_rms_norm(x_rms, weight)
        self.assertEqual(client().rms_norm(x_rms, weight, traced=True)["weighted_bits"],
                         correct_rms["weighted_bits"])
        self.assertNotEqual(
            expected.expected_rms_norm(x_rms, weight, fault="premature-bf16")["weighted_bits"],
            correct_rms["weighted_bits"])
        self.assertNotEqual(
            expected.expected_hc_mixes(residual, fn, scale, base,
                                       fault="premature-bf16")["mixes_bits"],
            expected.expected_hc_mixes(residual, fn, scale, base)["mixes_bits"])

    def test_extra_nonlinear_rounding_moves_a_named_result(self):
        single = expected.rsqrt_bits(RSQRT_EXTRA_ROUNDING_ANCHOR)
        self.assertEqual(client().nonlinear("mhc_rsqrt", RSQRT_EXTRA_ROUNDING_ANCHOR)["value"],
                         single)
        self.assertNotEqual(single, rsqrt_extra_rounding(RSQRT_EXTRA_ROUNDING_ANCHOR))
        single_s = expected.sigmoid_bits(SIGMOID_EXTRA_ROUNDING_ANCHOR)
        self.assertEqual(client().nonlinear("mhc_sigmoid", SIGMOID_EXTRA_ROUNDING_ANCHOR)["value"],
                         single_s)
        self.assertNotEqual(single_s, sigmoid_extra_rounding(SIGMOID_EXTRA_ROUNDING_ANCHOR))

    def test_completed_wiring_variants_move_the_result_without_exceptions(self):
        hidden, incoming, attn_w, ffn_w = block_fixture()
        attn = (block_fn(0), BLOCK_SCALE, block_base(0), attn_w)
        ffn = (block_fn(1), BLOCK_SCALE, block_base(2), ffn_w)
        plain = lambda: SubLayer("p").plain()
        correct, correct_pre, _, _ = cpp_block(hidden, incoming, attn, ffn, plain(), plain())
        expected_correct, _, _, _, _, _ = expected_block(hidden, incoming, attn, ffn,
                                                         plain(), plain())
        self.assertEqual(correct, expected_correct)
        for label, options in (("current-pre", dict(upstream="ffn")),
                               ("stale-residual", dict(residual="stale")),
                               ("duplicate-residual", dict(duplicate_residual=True)),
                               ("comb-transpose", dict(transpose_comb=True))):
            with self.subTest(variant=label):
                faulty, faulty_pre, _, _ = cpp_block(hidden, incoming, attn, ffn,
                                                     plain(), plain(), **options)
                expected_faulty, _, _, _, _, _ = expected_block(
                    hidden, incoming, attn, ffn, plain(), plain(), **options)
                self.assertEqual(faulty, expected_faulty)
                self.assertNotEqual(faulty, correct,
                                    f"{label} must complete with a numeric difference")

    def test_omit_residual_is_a_completed_numeric_variant(self):
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        _, post, comb = expected.expected_hc_mixes(residual, fn, scale, base)["output"]
        x = (bf16(Fraction(1)),) * DEPTH
        zeros = (bf16(0),) * (H * DEPTH)
        correct = client().post(x, residual, post, comb)["output"]
        omitted = client().post(x, zeros, post, comb)["output"]
        self.assertEqual(omitted, expected.expected_hc_post(x, zeros, post, comb)["output"])
        self.assertNotEqual(omitted, correct)


# ------------------------------------------------------------ harness suite --

class HarnessTests(unittest.TestCase):
    def test_unknown_op_key_arity_and_malformed_token_fail_nonzero(self):
        x, weight = rms_fixture()
        x_hex = " ".join(f"{value:04x}" for value in x)
        weight_hex = " ".join(f"{value:04x}" for value in weight)
        cases = {
            "unknown-op": f"no_such_op : {x_hex} ; {weight_hex}",
            "unknown-key": f"rms_norm bogus=1 : {x_hex} ; {weight_hex}",
            "duplicate-key": f"rms_norm dim=1 dim=2 : {x_hex} ; {weight_hex}",
            "wrong-arity": f"rms_norm : {x_hex}",
            "malformed-token": f"rms_norm : zz ; {weight_hex}",
            "missing-colon": f"rms_norm {x_hex}",
        }
        for name, text in cases.items():
            with self.subTest(case=name), self.assertRaises(HarnessError):
                client().raw([text])

    def test_response_cardinality_is_enforced_per_field(self):
        x, weight = rms_fixture()
        request = call("rms", "rms_norm", [S16(x), S16(weight)], fields=RMS_ORD,
                       lengths={"output": len(x)})
        good = "ok ; output=" + " ".join(f"{value:04x}" for value in x)
        self.assertEqual(parse_response(request, good)["output"], tuple(x))
        extras = (
            "ok",                                       # missing field
            "ok ; output",                              # field lacks '='
            "ok ; output=",                             # zero tokens
            "ok ; output=3f80",                         # one token short
            good + " 3f80",                             # one token long
            "ok ; output=3f80 3f80 ; bogus=0001",       # unknown field and short
            "ok ; output=3f80 3f80 ; output=3f80",      # duplicate field
            "ok ; OUTPUT=3f80 3f80",                    # unknown key
        )
        for line in extras:
            with self.subTest(line=line), self.assertRaises(HarnessError):
                parse_response(request, line)
        # Cardinality and scalability hold for every trace field from the fixed H and T.
        residual, fn = seed_fixture()
        scale, base = seed_scale(), seed_base()
        trace = call("mixes", "trace_hc_mixes",
                     [S16(residual), S32(fn), S32(scale), S32(base)],
                     keys=(("dim", DEPTH),), fields=MIXES_TRACE, lengths=mixes_lengths(True))
        line = client().raw([trace.line()])[0]
        parsed = parse_response(trace, line)
        for field, count in trace.lengths.items():
            self.assertEqual(len(parsed[field]), count, field)
        segments = line.split(" ; ")
        for index, segment in enumerate(segments):
            if segment.startswith("iteration_row_comb_bits="):
                name, _, value = segment.partition("=")
                segments[index] = name + "=" + " ".join(value.split()[:-1])
                break
        with self.assertRaises(HarnessError):
            parse_response(trace, " ; ".join(segments))
        scalar = call("nonlinear", "mhc_rsqrt", [S32((0x40800000,))], fields=("value",),
                      lengths={"value": 1})
        for line_text in ("ok ; value=", "ok ; value=3f000000 3f000000"):
            with self.subTest(scalar=line_text), self.assertRaises(HarnessError):
                parse_response(scalar, line_text)

    def test_protocol_faults_fail_closed_and_wrong_result_is_detectable(self):
        x, weight = rms_fixture()
        request = call("rms", "rms_norm", [S16(x), S16(weight)], fields=RMS_ORD,
                       lengths={"output": len(x)})
        wanted = expected.expected_rms_norm(x, weight)["output"]
        for fault in ("crash", "exit", "malformed", "missing"):
            with self.subTest(fault=fault), self.assertRaises(HarnessError):
                client().call([request], [f"--fault={fault}"])
        wrong = client().call([request], ["--fault=wrong"])[0]
        self.assertNotEqual(wrong["output"], wanted)

    def test_missing_nonexecutable_and_unrelated_executor(self):
        x, weight = rms_fixture()
        request = call("rms", "rms_norm", [S16(x), S16(weight)], fields=RMS_ORD,
                       lengths={"output": len(x)})
        with tempfile.TemporaryDirectory() as directory:
            missing = Client(Path(directory) / "missing")
            with self.assertRaises(HarnessError):
                missing.call([request])
            path = Path(directory) / "not-executable"
            path.write_text("not executable\n", encoding="utf-8")
            with self.assertRaises(HarnessError):
                Client(path).call([request])
        with self.assertRaises(HarnessError):
            Client("/bin/true").call([request])

    def test_private_budget_probe_and_no_skip_policy(self):
        self.assertEqual(client().nonlinear("mhc_exp", fp32(Fraction(-1)), precision=0),
                         {"error": "runtime_error"})
        self.assertIsInstance(client(), Client)

    def test_nonlinear_scalar_probe_reaches_success(self):
        self.assertEqual(client().nonlinear("mhc_rsqrt", fp32(Fraction(4)))["value"],
                         expected.rsqrt_bits(fp32(Fraction(4))))


# ------------------------------------------------------------------- main ----

SUITES = {
    "parity": (ParityTests,),
    "nonlinear": (NonlinearTests,),
    "wiring": (WiringTests,),
    "sensitivity": (SensitivityTests,),
    "harness": (HarnessTests,),
    "all": (ParityTests, NonlinearTests, WiringTests, SensitivityTests, HarnessTests),
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def executable_error(path):
    if not path.exists():
        return f"executor does not exist: {path}"
    if not path.is_file():
        return f"executor is not a file: {path}"
    if not os.access(path, os.X_OK):
        return f"executor is not executable: {path}"
    return None


def main(argv=None):
    global _CLIENT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--exe-arg", action="append", default=[])
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args(argv)
    error = executable_error(args.exe)
    if error:
        parser.error(error)
    _CLIENT = Client(args.exe.resolve(), args.exe_arg)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in SUITES[args.suite])
    if args.case:
        all_tests = list(iter_tests(suite))
        unmatched = [token for token in args.case
                     if not any(token in test.id() for test in all_tests)]
        if unmatched:
            print(f"unknown case token(s): {' '.join(unmatched)}", file=sys.stderr)
            return 2
        suite = unittest.TestSuite(test for test in all_tests
                                   if any(token in test.id() for token in args.case))
    if suite.countTestCases() == 0:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
