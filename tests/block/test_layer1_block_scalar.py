#!/usr/bin/env python3
"""P0046 production layer.1 composition scalar acceptance.

Correct expectations come only from the reviewed upper-level
``ref/layer1_block`` entry at one private shape whose heads and head_dim remain
64/512.  Wrong-wiring expectations reuse the same reviewed Engram and SWA-Block
entries with exactly one seam changed; the executor's arithmetic is never the
expectation.  One cached reference run per position feeds ordinary, trace and
every repeated executor, including ASan executables.

Entry points:
    python3 tests/block/test_layer1_block_scalar.py --exe <path>
    python3 tests/block/test_layer1_block_scalar.py --exe <a> --exe <b> --suite parity
    python3 tests/block/test_layer1_block_scalar.py --exe <path> --suite contract
    python3 tests/block/test_layer1_block_scalar.py --exe <path> --suite harness
    python3 tests/block/test_layer1_block_scalar.py --asan-exe <asan> \
        --asan-preload /path/libasan.so --suite parity

``--asan-preload`` is applied only to C++ subprocesses launched from
``--asan-exe``; this Python process, CTest and any compiler never receive it.
"""

import argparse
import contextlib
import dataclasses
import io
import os
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import engram_expected  # noqa: E402
import test_engram as engram_fixtures  # noqa: E402
import test_swa_block as block_fixtures  # noqa: E402
from ref import engram as engram_impl  # noqa: E402
from ref import layer1_block as impl  # noqa: E402

MARKER = "P0046_LAYER1_BLOCK_SCALAR_CASES"
VERSION = "layer1-block-v1"
SHAPE = (32, 32, 64, 512, 64, 1)
FFN_SHAPE = (32, 9)
ENGRAM_TINY = engram_impl._Shape(4, 32, 3, 32, engram_impl._MODEL.t)
H = 4
D, QRANK, HEADS, HEAD_DIM, GROUPS, ORANK = SHAPE
INTERMEDIATE, EXPERTS = FFN_SHAPE
C, J = ENGRAM_TINY.c, ENGRAM_TINY.j
L = HEAD_DIM
PROFILES = {"p0": 0, "p1": 1, "p128": 128}
INCOMING = block_fixtures.INCOMING
INITIAL = block_fixtures.INITIAL
SHARED_BEGIN = 33 + 6 * EXPERTS
FIELDS = ("next_pre", "out", "current", "engram_residual", "seam_residual",
          "seam_pre")
WIDTHS = {"next_pre": 8, "out": 4, "current": 4, "engram_residual": 4,
          "seam_residual": 4, "seam_pre": 8}
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
EXES = []
ASAN_EXES = []
ASAN_PRELOAD = None


def sections(values, image=False):
    residual, incoming, position, history, params = values
    engram = params.engram
    attention = params.block.attention
    ffn = params.block.ffn
    result = [
        tuple(residual), tuple(incoming), tuple(history),
        tuple(engram.rows.hash_ids), tuple(engram.rows.w_codes),
        tuple(engram.rows.scales), tuple(engram.wkv.w_codes),
        tuple(engram.wkv.scale_b), tuple(engram.q_weight_bf16),
        tuple(engram.k_weight_bf16),
        tuple(attention.hc_params.fn_bits),
        tuple(attention.hc_params.scale_bits),
        tuple(attention.hc_params.base_bits),
        tuple(attention.norm_weight_bf16),
        tuple(attention.wq_a.w_codes), tuple(attention.wq_a.scale_b),
        tuple(attention.wq_b.w_codes), tuple(attention.wq_b.scale_b),
        tuple(attention.wkv.w_codes), tuple(attention.wkv.scale_b),
        tuple(attention.q_norm_weight_bf16),
        tuple(attention.kv_norm_weight_bf16),
        tuple(attention.wo_a.weight_bf16),
        tuple(attention.wo_b.w_codes), tuple(attention.wo_b.scale_b),
        tuple(attention.sink_bits),
        tuple(ffn.hc_params.fn_bits), tuple(ffn.hc_params.scale_bits),
        tuple(ffn.hc_params.base_bits), tuple(ffn.norm_weight_bf16),
        tuple(ffn.gate.weight_bf16), tuple(ffn.bias_bits),
        tuple(ffn.bias_vl_bits or ()),
    ]
    for expert in ffn.experts:
        for matrix in (expert.w1, expert.w2, expert.w3):
            result.extend((tuple(matrix.w_packed), tuple(matrix.scale_b)))
    for matrix in (ffn.shared_w1, ffn.shared_w2, ffn.shared_w3):
        result.extend((tuple(matrix.w_codes), tuple(matrix.scale_b)))
    return tuple(result)


@lru_cache(maxsize=None)
def fixture(position, image=False):
    """Real small component materials joined by the public parameter type."""
    incoming = INITIAL if position == 0 else INCOMING
    engram_values = engram_fixtures.standard_args(ENGRAM_TINY)
    engram_params = engram_fixtures.params(engram_values)
    block_values = block_fixtures.fixture(
        position, SHAPE, FFN_SHAPE, incoming, image_token=image)
    params = impl.Layer1BlockParams(engram_params, block_values[4])
    values = (engram_values[0], block_values[1], block_values[2],
              block_values[3], params)
    return values, sections(values, image)


@lru_cache(maxsize=None)
def oracle(position, image=False):
    values, _ = fixture(position, image)
    return impl._evaluate(*values, observe=True, shape=SHAPE,
                          ffn_shape=FFN_SHAPE, engram_shape=ENGRAM_TINY)


def fields_of(trace):
    return {
        "next_pre": tuple(trace.output.next_pre_bits),
        "out": tuple(trace.output.output_bf16),
        "current": tuple(trace.output.current_kv_bf16),
        "engram_residual": tuple(trace.engram_residual_bf16),
        "seam_residual": tuple(trace.attention_residual_bf16),
        "seam_pre": tuple(trace.attention_pre_bits),
    }


def variant_fields(position, variant, image=False):
    values, _ = fixture(position, image)
    residual, incoming, position_value, history, params = values
    if variant == "bypass-engram":
        trace = impl.block._evaluate(
            residual, incoming, position_value, history, params.block,
            observe=True, shape=SHAPE, ffn_shape=FFN_SHAPE)
        return {
            "next_pre": tuple(trace.output.next_pre_bits),
            "out": tuple(trace.output.output_bf16),
            "current": tuple(trace.output.current_kv_bf16),
            "engram_residual": tuple(residual),
            "seam_residual": tuple(trace.attention_residual_bf16),
            "seam_pre": tuple(trace.attention_pre_bits),
        }
    if variant == "wrong-pre":
        engram = impl.engram._evaluate(
            residual, params.engram, shape=ENGRAM_TINY, observe=False)
        reversed_pre = tuple(incoming)[::-1]
        trace = impl.block._evaluate(
            engram, reversed_pre, position_value, history, params.block,
            observe=True, shape=SHAPE, ffn_shape=FFN_SHAPE)
        return {
            "next_pre": tuple(trace.output.next_pre_bits),
            "out": tuple(trace.output.output_bf16),
            "current": tuple(trace.output.current_kv_bf16),
            "engram_residual": tuple(engram),
            "seam_residual": tuple(trace.attention_residual_bf16),
            "seam_pre": tuple(trace.attention_pre_bits),
        }
    if variant == "reorder":
        first = impl.block._evaluate(
            residual, incoming, position_value, history, params.block,
            observe=False, shape=SHAPE, ffn_shape=FFN_SHAPE)
        engram = impl.engram._evaluate(
            first.output_bf16, params.engram, shape=ENGRAM_TINY, observe=False)
        final = impl.block._evaluate(
            engram, incoming, position_value, history, params.block,
            observe=True, shape=SHAPE, ffn_shape=FFN_SHAPE)
        return {
            "next_pre": tuple(final.output.next_pre_bits),
            "out": tuple(final.output.output_bf16),
            "current": tuple(final.output.current_kv_bf16),
            "engram_residual": tuple(engram),
            "seam_residual": tuple(final.attention_residual_bf16),
            "seam_pre": tuple(final.attention_pre_bits),
        }
    raise AssertionError(f"unknown variant {variant}")


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    profile: str
    trace: bool = True
    variant: str = "correct"
    engram_precision: int = 12288
    swa_precision: int = 12288
    image: bool = False
    mutations: tuple = ()

    def header(self):
        position = PROFILES[self.profile]
        return (f"{VERSION} op=evaluate profile={self.profile} "
                f"trace={int(self.trace)} variant={self.variant} "
                f"position={position} d={D} q={QRANK} a={HEADS} l={L} "
                f"g={GROUPS} o={ORANK} i={INTERMEDIATE} e={EXPERTS} "
                f"c={C} j={J} image={int(self.image)} "
                f"engram_precision={self.engram_precision} "
                f"swa_precision={self.swa_precision}")

    @lru_cache(maxsize=None)
    def line(self):
        _, base = fixture(PROFILES[self.profile], self.image)
        blocks = [list(section) for section in base]
        for index, mode, value in self.mutations:
            if mode == "short":
                blocks[index] = blocks[index][:-1]
            elif mode == "last":
                blocks[index][-1] = value
            elif mode == "set":
                blocks[index] = list(value)
            elif mode == "truncate":
                blocks[index] = blocks[index][:value]
            else:
                raise AssertionError(mode)
        return self.header() + " : " + " ; ".join(
            " ".join(f"{value:x}" for value in section) for section in blocks)


def expected_lengths(case):
    result = {"next_pre": H, "out": H * D, "current": L}
    if case.trace:
        result.update(engram_residual=H * D, seam_residual=H * D, seam_pre=H)
    return result


def parse(case, line):
    if line.startswith(f"{VERSION} err "):
        parts = line.split()
        if (len(parts) != 5 or parts[:2] != [VERSION, "err"]
                or parts[2] not in ERROR_KINDS
                or not re.fullmatch(r"workspace=[01]", parts[3])
                or not re.fullmatch(r"formal=[01]", parts[4])):
            raise AssertionError(f"{case.name}: malformed error response {line!r}")
        return {"error": parts[2], "workspace": int(parts[3][-1]),
                "formal": int(parts[4][-1])}
    segments = line.split(" ; ")
    if not segments or segments[0] != f"{VERSION} ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    lengths = expected_lengths(case)
    result = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        if not separator or name not in lengths or name in result:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = WIDTHS[name]
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token)
               for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(token, 16) for token in tokens)
        if len(values) != lengths[name]:
            raise AssertionError(
                f"{case.name}: {name} length {len(values)} != {lengths[name]}")
        result[name] = values
    if set(result) != set(lengths):
        raise AssertionError(
            f"{case.name}: response fields differ {set(result) ^ set(lengths)}")
    return result


def environment(asan):
    if not asan:
        return None
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1:exitcode=86"
    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    if ASAN_PRELOAD:
        env["LD_PRELOAD"] = str(ASAN_PRELOAD)
    return env


def execute(cases, extra=(), binaries=None):
    if binaries is None:
        binaries = [(path, False) for path in EXES] + [
            (path, True) for path in ASAN_EXES]
    if not binaries:
        raise AssertionError("no executor configured")
    lines = "".join(case.line() + "\n" for case in cases)
    runs = []
    for binary, asan in binaries:
        try:
            process = subprocess.run(
                [str(binary), *extra], input=lines, text=True,
                capture_output=True, timeout=3600, env=environment(asan))
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AssertionError(f"cannot run executor {binary}: {error}") from error
        if process.returncode or process.stderr:
            raise AssertionError(
                f"executor failed {process.returncode}: {process.stderr[-2000:]}")
        lines_out = process.stdout.splitlines()
        if len(lines_out) != len(cases):
            raise AssertionError(
                f"expected {len(cases)} responses, got {len(lines_out)}")
        runs.append([parse(case, line) for case, line in zip(cases, lines_out)])
    for index, case in enumerate(cases):
        first = runs[0][index]
        for other in runs[1:]:
            if first != other[index]:
                raise AssertionError(f"{case.name}: executables disagree")
    return runs[0]


_CASE_CACHE = {}


def run_cached(cases):
    exe_key = (tuple(str(path) for path in EXES),
               tuple(str(path) for path in ASAN_EXES),
               str(ASAN_PRELOAD))
    missing = []
    for case in cases:
        if (case, exe_key) not in _CASE_CACHE and case not in missing:
            missing.append(case)
    if missing:
        responses = execute(missing)
        for case, response in zip(missing, responses):
            _CASE_CACHE[(case, exe_key)] = response
    return [_CASE_CACHE[(case, exe_key)] for case in cases]


def compare(test, label, actual, wanted):
    if len(actual) != len(wanted):
        test.fail(f"{label}: length {len(actual)} != {len(wanted)}")
    for index, (got, want) in enumerate(zip(actual, wanted)):
        if got != want:
            test.fail(f"{label}[{index}]: {got:#x} != {want:#x}")


def check_case(test, case, response, wanted):
    test.assertNotIn("error", response, response)
    for field in ("next_pre", "out", "current"):
        compare(test, f"{case.name}.{field}", response[field], wanted[field])
    if case.trace:
        for field in ("engram_residual", "seam_residual", "seam_pre"):
            compare(test, f"{case.name}.{field}", response[field], wanted[field])


CORRECT_CASES = (
    Case("p0.ordinary", "p0", False),
    Case("p0.trace", "p0", True),
    Case("p1.trace", "p1", True),
    Case("p128.trace", "p128", True),
)

VARIANT_CASES = (
    Case("bypass-engram", "p1", True, "bypass-engram"),
    Case("wrong-pre", "p1", True, "wrong-pre"),
    Case("reorder", "p1", True, "reorder"),
)

@lru_cache(maxsize=None)
def external_cases():
    # The fixture biases put experts 0..5 ahead of 6..8 for top-6 routing, so
    # expert 8 is the routed-away payload checked by the joint preflight.
    unused = 33 + 6 * (EXPERTS - 1) + 3
    return (
        Case("short-residual", "p1", True, mutations=((0, "short", None),)),
        Case("short-incoming", "p1", True, mutations=((1, "short", None),)),
        Case("short-history", "p1", True, mutations=((2, "short", None),)),
        Case("short-engram-hash", "p1", True, mutations=((3, "short", None),)),
        Case("short-engram-codes", "p1", True, mutations=((4, "short", None),)),
        Case("short-engram-scales", "p1", True, mutations=((5, "short", None),)),
        Case("short-engram-wkv-codes", "p1", True,
             mutations=((6, "short", None),)),
        Case("short-engram-wkv-scales", "p1", True,
             mutations=((7, "short", None),)),
        Case("short-engram-q", "p1", True, mutations=((8, "short", None),)),
        Case("nonfinite-engram-q", "p1", True, mutations=((8, "last", 0x7FC1),)),
        Case("nonfinite-residual", "p1", True, mutations=((0, "last", 0x7F80),)),
        Case("short-attention-norm", "p1", True,
             mutations=((13, "short", None),)),
        Case("late-wo-b-code", "p1", True, mutations=((23, "last", 0x7F),)),
        Case("short-gate", "p1", True, mutations=((30, "short", None),)),
        Case("late-unselected-expert", "p1", True,
             mutations=((unused, "short", None),)),
        Case("late-unselected-expert-scale-ff", "p1", True,
             mutations=((unused, "last", 0xFF),)),
        Case("unused-vision-bias", "p1", True, image=False,
             mutations=((32, "last", 0x7FC00001),)),
        Case("short-shared", "p1", True,
             mutations=((SHARED_BEGIN + 5, "short", None),)),
        Case("image-token-rejected", "p1", True, image=True),
    )

RUNTIME_CASES = (
    Case("cert-engram", "p1", False, "cert-engram", engram_precision=0),
    Case("cert-engram-trace", "p1", True, "cert-engram", engram_precision=0),
    Case("cert-swa", "p1", False, "cert-swa", swa_precision=0),
    Case("cert-swa-trace", "p1", True, "cert-swa", swa_precision=0),
)


class ParityTests(unittest.TestCase):
    def test_ordinary_and_trace_match_the_upper_reference(self):
        responses = run_cached(CORRECT_CASES)
        for case, response in zip(CORRECT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           fields_of(oracle(PROFILES[case.profile], case.image)))
        indexed = {case.name: response
                   for case, response in zip(CORRECT_CASES, responses)}
        self.assertEqual(indexed["p0.ordinary"]["out"],
                         indexed["p0.trace"]["out"])
        self.assertEqual(indexed["p0.ordinary"]["current"],
                         indexed["p0.trace"]["current"])
        self.assertEqual(indexed["p0.ordinary"]["next_pre"],
                         indexed["p0.trace"]["next_pre"])
        self.assertNotEqual(indexed["p1.trace"]["engram_residual"],
                            indexed["p1.trace"]["out"])
        self.assertNotEqual(indexed["p1.trace"]["seam_residual"],
                            indexed["p1.trace"]["out"])
        self.assertNotEqual(indexed["p1.trace"]["seam_pre"],
                            indexed["p1.trace"]["next_pre"])

    def test_positions_reach_the_composition(self):
        results = {}
        for profile in ("p1", "p128"):
            case = Case(profile + ".trace", profile, True)
            response = run_cached((case,))[0]
            wanted = fields_of(oracle(PROFILES[profile], False))
            check_case(self, case, response, wanted)
            results[profile] = response["current"]
        self.assertNotEqual(results["p1"], results["p128"])
        self.assertEqual(fixture(0)[0][3], ())
        self.assertEqual(fixture(0)[0][1], INITIAL)

    def test_wrong_wiring_completes_matches_its_seam_and_diverges(self):
        baseline_case = Case("p1.trace", "p1", True)
        baseline = run_cached((baseline_case,))[0]
        check_case(self, baseline_case, baseline,
                   fields_of(oracle(1, False)))
        responses = run_cached(VARIANT_CASES)
        for case, response in zip(VARIANT_CASES, responses):
            with self.subTest(case=case.name):
                check_case(self, case, response,
                           variant_fields(1, case.variant, False))
                self.assertNotEqual(
                    (response["next_pre"], response["out"], response["current"]),
                    (baseline["next_pre"], baseline["out"], baseline["current"]))
                if case.variant != "wrong-pre":
                    self.assertNotEqual(response["engram_residual"],
                                        baseline["engram_residual"])

    def test_reference_reuses_one_engram_stage(self):
        values, _ = fixture(1, True)
        expected_engram = engram_expected.expected_chain(
            tuple(values[0]), tuple(values[4].engram.rows.hash_ids),
            tuple(values[4].engram.rows.w_codes),
            tuple(values[4].engram.rows.scales), values[4].engram.wkv,
            tuple(values[4].engram.q_weight_bf16),
            tuple(values[4].engram.k_weight_bf16), shape=ENGRAM_TINY)["output_bf16"]
        self.assertEqual(tuple(oracle(1, False).engram_residual_bf16),
                         expected_engram)


class ContractTests(unittest.TestCase):
    def test_external_rejections_are_atomic(self):
        cases = external_cases()
        responses = run_cached(cases)
        for case, response in zip(cases, responses):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument",
                                 response)
                self.assertEqual(response.get("workspace"), 0, response)
                self.assertEqual(response.get("formal"), 0, response)

    def test_runtime_failures_do_not_deliver_formal_results(self):
        responses = run_cached(RUNTIME_CASES)
        for case, response in zip(RUNTIME_CASES, responses):
            with self.subTest(case=case.name):
                # A zero budget is a legal private budget: the executor must
                # surface the certification runtime_error, not a rejection.
                self.assertEqual(response.get("error"), "runtime_error", response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)
                self.assertNotIn("current", response)
                self.assertNotIn("next_pre", response)
                self.assertNotIn("engram_residual", response)
                self.assertNotIn("seam_residual", response)
                self.assertNotIn("seam_pre", response)


class CertificationTests(unittest.TestCase):
    """Fast directed suite: no oracle and no environment matrix."""

    def test_both_budget_enumerations_are_runtime_failures(self):
        responses = run_cached(RUNTIME_CASES)
        for case, response in zip(RUNTIME_CASES, responses):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "runtime_error", response)
                self.assertEqual(response.get("formal"), 0, response)
                self.assertNotIn("out", response)
                self.assertNotIn("current", response)
                self.assertNotIn("next_pre", response)


class ControlTests(unittest.TestCase):
    """Runner-only probes: they never execute a query."""

    def test_control_marker_one(self):
        pass

    def test_control_marker_two(self):
        pass


class HarnessTests(unittest.TestCase):
    @staticmethod
    def invoke(arguments):
        global EXES, ASAN_EXES, ASAN_PRELOAD
        saved = (list(EXES), list(ASAN_EXES), ASAN_PRELOAD)
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(arguments)
        finally:
            EXES, ASAN_EXES, ASAN_PRELOAD = saved
        return code, stdout.getvalue(), stderr.getvalue()

    def test_executor_path_aliases_are_rejected_without_oracle(self):
        first = (EXES + ASAN_EXES)[0]
        alias = Path(os.path.relpath(first, Path.cwd()))
        for arguments in (
                ["--control", "error", "--exe", str(first), "--exe", str(alias)],
                ["--control", "error", "--exe", str(first),
                 "--asan-exe", str(alias)],
                ["--control", "error", "--asan-exe", str(first),
                 "--asan-exe", str(alias)]):
            with self.subTest(arguments=arguments):
                with self.assertRaises(SystemExit):
                    self.invoke(arguments)

    def test_missing_executable_faults_and_malformed_protocol_are_detected(self):
        sample = Case("sample", "p0", True)
        with self.assertRaises(AssertionError):
            execute([sample], binaries=[(Path("/nonexistent/df_layer1_block_exec"),
                                         False)])
        first = (EXES + ASAN_EXES)[0]
        asan = bool(ASAN_EXES and first in ASAN_EXES)
        with self.assertRaises(AssertionError):
            execute([sample], extra=["--fault=crash"], binaries=[(first, asan)])
        for fault in ("exit", "garbage", "mismatch", "drop", "extra", "missing",
                      "short"):
            with self.subTest(fault=fault), self.assertRaises(AssertionError):
                response = execute([sample], extra=[f"--fault={fault}"],
                                   binaries=[(first, asan)])[0]
                check_case(self, sample, response,
                           fields_of(oracle(0, False)))
        base = Case("sample", "p0", True).line()
        header, payload = base.split(" : ", 1)

        def replace(text, old, new):
            self.assertIn(old, text)
            return text.replace(old, new, 1)

        def with_payload(text):
            return text + " : " + payload

        malformed = (
            ("unknown-op",
             with_payload(replace(header, "op=evaluate", "op=bogus")),
             "unknown op"),
            ("missing-op",
             with_payload(replace(header, "op=evaluate ", "")),
             "evaluate requires op"),
            ("duplicate-op",
             with_payload(replace(header, "op=evaluate",
                                  "op=evaluate op=evaluate")),
             "duplicate op"),
            ("extra-field", with_payload(header + " extra=1"),
             "unknown request field"),
            ("duplicate-trace",
             with_payload(replace(header, "trace=1", "trace=1 trace=0")),
             "duplicate trace"),
            ("trace-range",
             with_payload(replace(header, "trace=1", "trace=2")),
             "trace must be 0 or 1"),
            ("trace-number",
             with_payload(replace(header, "trace=1", "trace=x")),
             "malformed number"),
            ("unknown-variant",
             with_payload(replace(header, "variant=correct", "variant=bad")),
             "unknown variant"),
            ("precision-number",
             with_payload(replace(header, "engram_precision=12288",
                                  "engram_precision=abc")),
             "malformed number"),
            ("bad-token", header + " : zz" + payload[payload.find(" "):],
             "malformed number"),
            ("truncated-payload", header + " : " + payload.rsplit(" ; ", 1)[0],
             "section count does not match"),
            ("extra-payload", header + " : " + payload + " ; 00",
             "section count does not match"),
            ("wrong-version",
             with_payload(replace(header, VERSION, "layer1-block-v0")),
             "expected layer1-block-v1 request"),
        )
        for label, line, detail in malformed:
            with self.subTest(label=label):
                process = subprocess.run(
                    [str(first)], input=line + "\n", text=True,
                    capture_output=True, timeout=60,
                    env=environment(asan))
                self.assertNotEqual(process.returncode, 0, label)
                self.assertIn("layer1_block_exec:", process.stderr)
                self.assertIn(detail, process.stderr)

    def test_no_match_error_skip_and_repeated_filters_are_nonzero_or_counted(self):
        first = (EXES + ASAN_EXES)[0]
        first_flag = "--asan-exe" if (not EXES and ASAN_EXES) else "--exe"
        code, output, _ = self.invoke([
            first_flag, str(first), "--suite", "parity", "--case",
            "no-such-case"])
        self.assertEqual(code, 2)
        self.assertIn(f"{MARKER} 0", output)
        for control in ("error", "skip"):
            code, _, _ = self.invoke(["--control", control])
            self.assertEqual(code, 1)
        arguments = ["--suite", "harness", "--case", "control_marker_one"]
        for path in EXES:
            arguments += ["--exe", str(path)]
        for path in ASAN_EXES:
            arguments += ["--asan-exe", str(path)]
        code, output, _ = self.invoke(arguments)
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 1", output)
        code, output, _ = self.invoke([
            first_flag, str(first), "--suite", "harness", "--case",
            "control_marker"])
        self.assertEqual(code, 0)
        self.assertIn(f"{MARKER} 2", output)


SUITES = {
    "parity": (ParityTests,),
    "contract": (ContractTests,),
    "certification": (CertificationTests,),
    "harness": (HarnessTests, ControlTests),
    "all": (ParityTests, ContractTests, CertificationTests, HarnessTests,
            ControlTests),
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
    if arguments.case:
        suite = unittest.TestSuite(
            test for test in iter_tests(suite)
            if any(text in test.id() for text in arguments.case))
    return suite


def main(argv=None):
    global EXES, ASAN_EXES, ASAN_PRELOAD
    parser = argparse.ArgumentParser(
        description="P0046 production layer.1 composition scalar acceptance")
    parser.add_argument("--exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-exe", action="append", default=[], type=Path)
    parser.add_argument("--asan-preload", type=Path,
                        help="preload only in C++ subprocesses")
    parser.add_argument("--suite", choices=tuple(SUITES), default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--control", choices=("error", "skip"),
                        help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    EXES = [path.resolve() for path in arguments.exe]
    ASAN_EXES = [path.resolve() for path in arguments.asan_exe]
    ASAN_PRELOAD = (arguments.asan_preload.resolve()
                    if arguments.asan_preload is not None else None)
    if len(set(EXES)) != len(EXES) or len(set(ASAN_EXES)) != len(ASAN_EXES):
        parser.error("duplicate executor path within --exe or --asan-exe")
    duplicate = set(EXES) & set(ASAN_EXES)
    if duplicate:
        parser.error("executor listed in both --exe and --asan-exe: "
                     + ", ".join(str(path) for path in sorted(duplicate)))
    if arguments.control:
        class RunnerControl(unittest.TestCase):
            def runTest(self):
                if arguments.control == "skip":
                    self.skipTest("P0046 skip control")
                raise RuntimeError("P0046 error control")
        suite = unittest.TestSuite([RunnerControl()])
    else:
        if not EXES and not ASAN_EXES:
            parser.error("--exe or --asan-exe is required")
        suite = gather(arguments)
    count = suite.countTestCases()
    print(f"{MARKER} {count}", flush=True)
    if count == 0:
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
