#!/usr/bin/env python3
"""P0037 production FFN scalar acceptance against the accepted ref/ffn trace."""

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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ref import ffn as oracle
import test_ffn as fixture_source

EXE = None
FIELDS = ("out", "next", "post", "comb", "collapsed", "normalized", "moe")
WIDTHS = {"out": 4, "next": 8, "post": 8, "comb": 8,
          "collapsed": 4, "normalized": 4, "moe": 4}


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def matrix_sections(matrix):
    payload = matrix.w_codes if hasattr(matrix, "w_codes") else matrix.w_packed
    return ([matrix.n, matrix.k], payload, matrix.scale_b)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    args: tuple
    kwargs: dict
    trace: bool = False
    variant: str = "correct"

    def line(self):
        residual, incoming, hc, norm, gate, bias, experts, w1, w2, w3 = self.args
        sections = [residual, incoming, hc.fn_bits, hc.scale_bits, hc.base_bits, norm,
                    gate.weight_bf16, bias, self.kwargs.get("bias_vl_bits") or ()]
        for expert in experts:
            for matrix in (expert.w1, expert.w2, expert.w3):
                sections.extend(matrix_sections(matrix))
        for matrix in (w1, w2, w3):
            sections.extend(matrix_sections(matrix))
        intermediate = experts[0].w1.n
        head = (f"ffn d={hc.dim} n={gate.n} i={intermediate} "
                f"trace={int(self.trace)} "
                f"image={int(bool(self.kwargs.get('image_token')))} "
                f"vl={int(self.kwargs.get('bias_vl_bits') is not None)} variant={self.variant}")
        return head + " : " + " ; ".join(hexline(section) for section in sections)


def parse(case, line):
    if line.startswith("err kind="):
        return {"error": line.removeprefix("err kind=")}
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    result = {}
    for segment in segments[1:]:
        name, separator, payload = segment.partition("=")
        if not separator or name in result or name not in WIDTHS:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        tokens = payload.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{WIDTHS[name]}}}", token) for token in tokens):
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        result[name] = tuple(int(token, 16) for token in tokens)
    if set(result) != set(FIELDS):
        raise AssertionError(f"{case.name}: fields differ: {set(result) ^ set(FIELDS)}")
    return result


def execute(cases, extra=(), env=None, unset=()):
    environment = None
    if env is not None or unset:
        environment = {key: value for key, value in os.environ.items() if key not in unset}
        if env:
            environment.update(env)
    process = subprocess.run([str(EXE), *extra],
                             input="".join(case.line() + "\n" for case in cases),
                             text=True, capture_output=True, timeout=3600, env=environment)
    if process.returncode or process.stderr:
        raise AssertionError(f"executor failed {process.returncode}: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(cases):
        raise AssertionError(f"expected {len(cases)} responses, got {len(lines)}")
    return [parse(case, line) for case, line in zip(cases, lines)]


def expected(args, kwargs):
    trace = oracle.trace_ffn(*args, **kwargs)
    return {"out": trace.output.output_bf16,
            "next": trace.output.next_pre_bits,
            "post": trace.post_bits,
            "comb": trace.comb_bits,
            "collapsed": trace.collapsed_bf16,
            "normalized": trace.normalized_bf16,
            "moe": trace.moe_bf16}


_BASELINES = None


def baselines():
    global _BASELINES
    if _BASELINES is None:
        args, image_kwargs = fixture_source.fixture()
        text_kwargs = {"image_token": False, "bias_vl_bits": image_kwargs["bias_vl_bits"]}
        _BASELINES = ((args, text_kwargs, expected(args, text_kwargs)),
                      (args, image_kwargs, expected(args, image_kwargs)))
    return _BASELINES


class ParityTests(unittest.TestCase):
    def test_ordinary_and_trace_match_one_oracle_at_every_boundary(self):
        cases = []
        wanted = []
        for label, (args, kwargs, result) in zip(("text", "image"), baselines()):
            cases.extend((Case(label + "-ordinary", args, kwargs),
                          Case(label + "-trace", args, kwargs, trace=True)))
            wanted.extend((result, result))
        actual = execute(cases)
        self.assertEqual(actual, wanted)
        text = wanted[0]
        self.assertNotEqual(baselines()[0][0][1], text["next"])
        self.assertNotEqual(text["collapsed"], text["normalized"])
        self.assertNotEqual(text["normalized"], text["moe"])
        self.assertNotEqual(wanted[0]["moe"], wanted[2]["moe"])

    def test_all_composition_bf16_boundaries_are_exact(self):
        args, kwargs, result = baselines()[1]
        actual = execute([Case("boundary-trace", args, kwargs, trace=True)])[0]
        for field in ("collapsed", "normalized", "moe", "out"):
            self.assertEqual(actual[field], result[field], field)

    def test_nonfinite_parameter_encodings_reject(self):
        args, kwargs, _ = baselines()[1]
        residual, incoming, hc, norm, gate, bias, experts, w1, w2, w3 = args
        bad_experts = list(experts)
        bad_experts[-1] = dataclasses.replace(
            bad_experts[-1], w2=dataclasses.replace(
                bad_experts[-1].w2, scale_b=bad_experts[-1].w2.scale_b[:-1] + (0xFF,)))
        bad_vl = kwargs["bias_vl_bits"][:-1] + (0x7F800000,)
        cases = (
            Case("unselected-expert", args[:6] + (tuple(bad_experts),) + args[7:], kwargs),
            Case("shared-code", args[:-1] + (
                dataclasses.replace(w3, w_codes=w3.w_codes[:-1] + (0x7F,)),), kwargs, trace=True),
            Case("hc-base", args[:2] + (fixture_source.forge_hc(
                hc.dim, hc.fn_bits, hc.scale_bits, hc.base_bits[:-1] + (0x7F800000,)),)
                + args[3:], kwargs),
            Case("norm", args[:3] + (norm[:-1] + (0x7F80,),) + args[4:], kwargs, trace=True),
            Case("unused-vl", args, {"image_token": False, "bias_vl_bits": bad_vl}),
        )
        for case in cases:
            with self.assertRaises(ValueError, msg=case.name):
                oracle.trace_ffn(*case.args, **case.kwargs)
        for case, result in zip(cases, execute(cases)):
            with self.subTest(case=case.name):
                self.assertEqual(result, {"error": "invalid_argument"})


class WiringTests(unittest.TestCase):
    def test_faulty_real_component_wirings_are_discriminated(self):
        args, kwargs, correct = baselines()[1]
        variants = ("current-pre", "wrong-residual", "omit-residual", "duplicate-residual",
                    "wrong-intermediate", "wrong-nextpre")
        cases = [Case(variant, args, kwargs, variant=variant) for variant in variants]
        for variant, actual in zip(variants, execute(cases)):
            with self.subTest(variant=variant):
                self.assertNotIn("error", actual)
                self.assertNotEqual((actual["out"], actual["next"]),
                                    (correct["out"], correct["next"]))


class EnvironmentTests(unittest.TestCase):
    def test_ordinary_and_trace_match_under_sixteen_mxcsr_modes(self):
        args, kwargs, result = baselines()[0]
        cases = (Case("ordinary", args, kwargs), Case("trace", args, kwargs, trace=True))
        for mode in ("default", "up", "down", "zero", "ftz", "daz", "ftz_daz"):
            for status in ("0", "3f"):
                with self.subTest(mode=mode, status=status):
                    self.assertEqual(execute(cases, (f"--mxcsr={mode}", f"--status={status}")),
                                     [result, result])

    def test_row_parallel_matches_serial_at_every_worker_split(self):
        args, kwargs, result = baselines()[0]
        cases = (Case("ordinary", args, kwargs), Case("trace", args, kwargs, trace=True))
        variables = ("DF_EXPERT_ROW_PARALLEL", "DF_EXPERT_ROW_WORKERS")
        serial = execute(cases, unset=variables)
        self.assertEqual(serial, [result, result])
        for workers in ("1", "2", "3", "5", "256"):
            with self.subTest(workers=workers):
                self.assertEqual(execute(cases, env={"DF_EXPERT_ROW_PARALLEL": "1",
                                                     "DF_EXPERT_ROW_WORKERS": workers},
                                         unset=variables),
                                 serial)
        with self.subTest(workers="default"):
            self.assertEqual(execute(cases, env={"DF_EXPERT_ROW_PARALLEL": "1"},
                                     unset=variables),
                             serial)


SUITES = {"parity": (ParityTests,), "wiring": (WiringTests,),
          "environment": (EnvironmentTests,)}


def main():
    global EXE
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--suite", required=True, choices=SUITES)
    options = parser.parse_args()
    EXE = options.exe
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case) for case in SUITES[options.suite])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
