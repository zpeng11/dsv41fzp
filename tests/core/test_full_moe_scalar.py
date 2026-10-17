#!/usr/bin/env python3
"""P0032 production single-token full-MoE acceptance.

The production library is reached only through the test executor
(tests/core/full_moe_exec.cpp).  Expectations come from ref/full_moe.py on the
validation chain plus the independent P0031 constructions in
tests/core/test_full_moe.py; older suites are imported for fixtures and
independent expectations, never collected.  Source mutations live in
full_moe_scalar_sensitivity.py.
"""

import argparse
import dataclasses
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_expert as independent_expert
import test_formats as fmt
import test_full_moe as full_expected
import test_moe as routed_expected
import test_shared_expert as shared_expected
from ref import full_moe as oracle
from ref import moe as routed_impl
from ref import router as router_impl
from test_codec_parity import HarnessError

EXE = None
EXE_ARGS = []
FILL16 = 0xA5A5
FILL32 = 0xA5A5A5A5
SUCCESS_FIELDS = ("routed_bits", "shared_output", "merged", "out")
TRACE_FIELDS = ("trace_routed", "trace_shared", "trace_merged")
WIDTHS = {"routed_bits": 8, "shared_output": 4, "merged": 8, "out": 4,
          "trace_routed": 8, "trace_shared": 4, "trace_merged": 8, "value": 8}
TAIL_FILL = {"routed_bits": (FILL32, 32), "merged": (FILL32, 32), "trace_routed": (FILL32, 32),
             "trace_merged": (FILL32, 32), "shared_output": (FILL16, 16), "out": (FILL16, 16),
             "trace_shared": (FILL16, 16)}
# Response field to the declared capacity that must equal its full length.
_CAP_FIELD = {"routed_bits": "routed_bits_cap", "shared_output": "shared_out_cap",
              "merged": "merged_cap", "out": "out_cap",
              "trace_routed": "trace_routed_cap", "trace_shared": "trace_shared_cap",
              "trace_merged": "trace_merged_cap"}


def is_nan32(bits):
    return (bits & 0x7FFFFFFF) > 0x7F800000


def is_nan16(bits):
    return (bits & 0x7FFF) > 0x7F80


def equal_value(actual, expected, width):
    """Finite values, zeros and infinities compare exactly; NaNs compare by class."""
    wanted_nan = is_nan32(expected) if width == 32 else is_nan16(expected)
    got_nan = is_nan32(actual) if width == 32 else is_nan16(actual)
    return got_nan if wanted_nan else (not got_nan and actual == expected)


def compare(actual, expected, label, width, differences):
    if len(actual) != len(expected):
        differences.append(f"{label}.length")
        return
    differences += [f"{label}[{index}]" for index, (got, want) in enumerate(zip(actual, expected))
                    if not equal_value(got, want, width)]


@dataclasses.dataclass
class RawRequest:
    """`fields` is the exact expected response key set; None accepts any known keys."""

    name: str
    text: str
    fields: object = ("value",)

    def line(self):
        return self.text


PROGRESS_SPANS = ("routed_bits", "shared_output", "shared_input_codes", "shared_input_scales",
                  "shared_gate", "shared_up", "shared_hidden", "selection")
PROGRESS_WIDTHS = {"routed_bits": 8, "shared_output": 4, "shared_input_codes": 2,
                   "shared_input_scales": 2, "shared_gate": 4, "shared_up": 4,
                   "shared_hidden": 4, "selection": 8}


def parse_response(request, line):
    if line.startswith("err "):
        head, _, tail = line.partition(" ; ")
        match = re.fullmatch(
            r"err kind=(invalid_argument|overflow_error|runtime_error) changed=([01]) "
            r"inputchanged=([01]) guardchanged=([01]) tracechanged=([01]) "
            r"workchanged=([01]) outchanged=([01])(?: routedprogress=([01]) "
            r"sharedprogress=([01]) expertschanged=([01]))?", head)
        if not match:
            raise HarnessError(f"{request.name}: malformed error response {line!r}")
        names = ("inputchanged", "guardchanged", "tracechanged", "workchanged", "outchanged")
        result = {"error": match[1], "changed": bool(int(match[2])), "progress": {}}
        result.update({name: bool(int(value)) for name, value in zip(names, match.groups()[2:7])})
        # Groups are 1-based: 1 kind, 2 changed, 3..7 the five change flags,
        # 8 routedprogress, 9 sharedprogress, 10 expertschanged.
        result["routedprogress"] = bool(int(match[8])) if match[8] is not None else None
        result["sharedprogress"] = bool(int(match[9])) if match[9] is not None else None
        result["expertschanged"] = bool(int(match[10])) if match[10] is not None else None
        for segment in (tail.split(" ; ") if tail else ()):
            if "=" not in segment:
                raise HarnessError(f"{request.name}: malformed error segment {segment!r}")
            key, value = segment.split("=", 1)
            if key not in PROGRESS_SPANS:
                raise HarnessError(f"{request.name}: unexpected error field {key!r}")
            width = PROGRESS_WIDTHS[key]
            tokens = value.split()
            expected = request.progress_count(key) if isinstance(request, MoECase) else None
            if not tokens or any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token)
                                 for token in tokens):
                raise HarnessError(f"{request.name}: malformed {key} bit pattern")
            if expected is not None and len(tokens) != expected:
                raise HarnessError(
                    f"{request.name}: progress field {key} has {len(tokens)} values, "
                    f"expected {expected}")
            if key in result["progress"]:
                raise HarnessError(f"{request.name}: duplicate progress field {key!r}")
            result["progress"][key] = tuple(int(token, 16) for token in tokens)
        # Only the full-MoE entry reports branch progress; probe ops report none.
        if isinstance(request, MoECase) and set(result["progress"]) != set(PROGRESS_SPANS):
            raise HarnessError(
                f"{request.name}: error response is missing progress spans: "
                f"{set(PROGRESS_SPANS) ^ set(result['progress'])}")
        return result
    segments = line.split(" ; ")
    if not segments or segments[0] != "ok":
        raise HarnessError(f"{request.name}: malformed response {line[:200]!r}")
    result = {}
    for segment in segments[1:]:
        if "=" not in segment:
            raise HarnessError(f"{request.name}: response field lacks '='")
        key, value = segment.split("=", 1)
        if key in result or key not in WIDTHS:
            raise HarnessError(f"{request.name}: unknown or duplicate field {key!r}")
        width = WIDTHS[key]
        tokens = value.split()
        if any(not re.fullmatch(rf"[0-9a-f]{{{width}}}", token) for token in tokens):
            raise HarnessError(f"{request.name}: malformed {key} bit pattern")
        result[key] = tuple(int(token, 16) for token in tokens)
    wanted = request.fields if isinstance(request, RawRequest) else request.response_fields()
    if wanted is not None and set(result) != set(wanted):
        raise HarnessError(f"{request.name}: response fields differ: {set(result) ^ set(wanted)}")
    # Every declared field must have the full length the request asked for, otherwise a
    # short vector would silently pass a prefix-only comparison.
    lengths = request.caps if isinstance(request, MoECase) else {}
    if isinstance(request, MoECase):
        if not request.rejected:
            for key in request.response_fields():
                count = lengths[_CAP_FIELD[key]]
                if len(result[key]) != count:
                    raise HarnessError(
                        f"{request.name}: field {key} has {len(result[key])} values, "
                        f"expected {count}")
    return result


def run_raw(exe, requests, args=()):
    """Run the executor without interpreting the result, for exit-code and stderr checks."""
    try:
        return subprocess.run(
            [str(exe), *args], input="".join(item.line() + "\n" for item in requests),
            capture_output=True, text=True, timeout=3600)
    except OSError as error:
        raise HarnessError(f"cannot launch executor {exe}: {error}") from error


def execute(exe, requests, args=()):
    try:
        process = subprocess.run(
            [str(exe), *args], input="".join(item.line() + "\n" for item in requests),
            capture_output=True, text=True, timeout=3600)
    except OSError as error:
        raise HarnessError(f"cannot launch executor {exe}: {error}") from error
    if process.returncode:
        raise HarnessError(f"executor exited {process.returncode}: {process.stderr[-2000:]}")
    if process.stderr:
        raise HarnessError(f"executor emitted diagnostics: {process.stderr[-2000:]}")
    lines = process.stdout.splitlines()
    if len(lines) != len(requests):
        raise HarnessError(f"expected {len(requests)} responses, got {len(lines)}")
    return [parse_response(request, line) for request, line in zip(requests, lines)]


def hexline(values):
    return " ".join(f"{value:x}" for value in values)


def codes_of(matrix):
    return matrix.w_codes if hasattr(matrix, "w_codes") else matrix.w_packed


def matrix_sections(matrices):
    result = []
    for matrix in matrices:
        result += [[matrix.n, matrix.k], list(codes_of(matrix)), list(matrix.scale_b)]
    return result


@dataclasses.dataclass
class MoECase:
    """One `full_moe` request with its declared capacities and optional overlap."""

    name: str
    args: tuple
    kwargs: dict = dataclasses.field(default_factory=dict)
    traced: bool = False
    caps: dict = dataclasses.field(default_factory=dict)
    poison: bool = False
    overlap: tuple = ()
    rejected: bool = False

    def __post_init__(self):
        inputs, gate, self.bias, self.experts, self.w1, self.w2, self.w3 = self.args
        self.inputs = inputs
        self.gate = gate
        self.vision = self.kwargs.get("bias_vl_bits")
        self.image = bool(self.kwargs.get("image_token"))
        self.d = gate.k
        self.h = self.experts[0].w1.n if self.experts else self.w1.n
        self.n = gate.n
        defaults = {
            "routed_bits_cap": self.d + 3, "shared_out_cap": self.d + 3,
            "merged_cap": self.d + 3, "out_cap": self.d + 3,
            "expert_out_cap": self.d + 3, "accumulator_cap": self.d + 3,
            "router_caps": (self.n + 2,) * 5,
            "expert_caps": (self.d + 3, self.d // 32 + 2, self.h + 3, self.h + 3, self.h + 3,
                            self.h + 3, self.h // 32 + 2),
            "shared_caps": (self.d + 3, self.d // 32 + 2, self.h + 3, self.h + 3, self.h + 3,
                            self.h + 3, self.h // 32 + 2),
            "trace_routed_cap": self.d + 3, "trace_shared_cap": self.d + 3,
            "trace_merged_cap": self.d + 3,
        }
        defaults.update(self.caps)
        self.caps = defaults

    def response_fields(self):
        return SUCCESS_FIELDS + (TRACE_FIELDS if self.traced else ())

    def progress_count(self, key):
        """Declared effective length of a workspace span reported on a failed call.

        A span is reported at its writable prefix, which is the declared capacity when
        that capacity is smaller than the effective length the call would need, because
        a short capacity is exactly what the preflight rejects.
        """
        effective = {"routed_bits": self.d, "shared_output": self.d,
                     "shared_input_codes": self.d, "shared_input_scales": self.d // 32,
                     "shared_gate": self.h, "shared_up": self.h, "shared_hidden": self.h,
                     "selection": self.n}[key]
        declared = {"routed_bits": self.caps["routed_bits_cap"],
                    "shared_output": self.caps["shared_out_cap"],
                    "shared_input_codes": self.caps["shared_caps"][0],
                    "shared_input_scales": self.caps["shared_caps"][1],
                    "shared_gate": self.caps["shared_caps"][2],
                    "shared_up": self.caps["shared_caps"][3],
                    "shared_hidden": self.caps["shared_caps"][4],
                    "selection": self.caps["router_caps"][4]}[key]
        return min(effective, declared)

    def line(self):
        caps = self.caps
        head = (
            f"full_moe n={self.n} k={self.d} h={self.h} image={int(self.image)} "
            f"vl_present={int(self.vision is not None)} trace={int(self.traced)} "
            f"routed_bits_cap={caps['routed_bits_cap']} shared_out_cap={caps['shared_out_cap']} "
            f"merged_cap={caps['merged_cap']} out_cap={caps['out_cap']} "
            f"router_caps={','.join(map(str, caps['router_caps']))} "
            f"expert_caps={','.join(map(str, caps['expert_caps']))} "
            f"shared_caps={','.join(map(str, caps['shared_caps']))} "
            f"expert_out_cap={caps['expert_out_cap']} "
            f"accumulator_cap={caps['accumulator_cap']}")
        if self.traced:
            head += (f" trace_routed_cap={caps['trace_routed_cap']} "
                     f"trace_shared_cap={caps['trace_shared_cap']} "
                     f"trace_merged_cap={caps['trace_merged_cap']}")
        if self.poison:
            head += " poison"
        if self.overlap:
            first, second, in_offset, out_offset = self.overlap
            head += f" overlap={first},{second} in_offset={in_offset} out_offset={out_offset}"
        parts = [list(self.inputs), list(self.gate.weight_bf16), list(self.bias),
                 list(self.vision) if self.vision is not None else []]
        for expert in self.experts:
            parts += matrix_sections((expert.w1, expert.w2, expert.w3))
        parts += matrix_sections((self.w1, self.w2, self.w3))
        return head + " : " + " ; ".join(hexline(part) for part in parts)

    @property
    def w4(self):
        return self.args[4]

    @property
    def w5(self):
        return self.args[5]

    @property
    def w6(self):
        return self.args[6]

    @functools.cached_property
    def expectation(self):
        reference = oracle.trace_moe(*self.args, **self.kwargs)
        merged, final = full_expected.independent_merge(
            reference.routed.output_bits, reference.shared.output_bf16)
        if oracle.moe(*self.args, **self.kwargs) != final:
            raise AssertionError(f"{self.name}: ordinary and trace oracle entries disagree")
        return {"routed": reference.routed.output_bits,
                "shared": reference.shared.output_bf16,
                "merged": merged, "output": final}

    def mismatches(self, response):
        if "error" in response:
            return [f"production rejected with {response['error']}"]
        expected = self.expectation
        differences = []
        compare(response["routed_bits"][:self.d], expected["routed"], "routed_bits", 32,
                differences)
        compare(response["shared_output"][:self.d], expected["shared"], "shared_output", 16,
                differences)
        compare(response["merged"][:self.d], expected["merged"], "merged", 32, differences)
        compare(response["out"][:self.d], expected["output"], "out", 16, differences)
        if self.traced:
            compare(response["trace_routed"][:self.d], expected["routed"], "trace_routed", 32,
                    differences)
            compare(response["trace_shared"][:self.d], expected["shared"], "trace_shared", 16,
                    differences)
            compare(response["trace_merged"][:self.d], expected["merged"], "trace_merged", 32,
                    differences)
        overlapped = set(self.overlap[:2]) if self.overlap else set()
        # Field name to span name: the response reports workspace outputs and the
        # declared observation spans, so only non-overlapped slots keep a strict tail.
        names = {"routed_bits": "routed_bits", "shared_output": "shared_output",
                 "merged": "merged", "out": "out", "trace_routed": "trace_routed",
                 "trace_shared": "trace_shared", "trace_merged": "trace_merged"}
        for key, (fill, _) in TAIL_FILL.items():
            if names.get(key) in overlapped:
                continue
            if key in response and any(value != fill for value in response[key][self.d:]):
                differences.append(f"{key}.tail")
        return differences


def gate_matrix(n, d, codes):
    return router_impl.GateMatrix(n, d, tuple(code for code in codes[:n] for _ in range(d)))


def fixture_text():
    return full_expected.make_text_case()


def fixture_image():
    return full_expected.make_image_case()


def fixture_rectangular():
    """D=64, H=96, N=8: two input groups, three hidden groups, unselected experts."""
    d, h, n = 64, 96, 8
    anchors = (0x3F81, 0xBF42, 0x3EA7, 0x4001, 0xBE93, 0x3D81, 0x8000, 0x0001)
    inputs = tuple(anchors[index % len(anchors)] for index in range(d))
    codes = (0x3D00, 0x3D80, 0x3DC0, 0x3E00, 0x3E20, 0x3E40, 0x3E60, 0x3E80)
    bias = (0x41800000,) * 6 + (0xC1800000,) * (n - 6)
    experts = tuple(routed_impl.FP4Expert(
        independent_expert.matrix(h, d, 1 + 3 * index, scale=119 + index),
        independent_expert.matrix(d, h, 2 + 5 * index, scale=120 + index),
        independent_expert.matrix(h, d, 7 + 7 * index, scale=121 + index))
        for index in range(n))
    return ((inputs, gate_matrix(n, d, codes), bias, experts,
             shared_expected.matrix(h, d, 1), shared_expected.matrix(d, h, 2),
             shared_expected.matrix(h, d, 7)), {})


REAL_BUILDERS = {"text": fixture_text, "image": fixture_image,
                 "rect.text": fixture_rectangular, "rect.image": fixture_rectangular}


def real_cases():
    cases = []
    for label, maker in REAL_BUILDERS.items():
        args, kwargs = maker()
        if label.startswith("rect"):
            kwargs = ({"image_token": True, "bias_vl_bits": args[2]}
                      if label.endswith("image") else {})
        for mode, traced in (("ordinary", False), ("trace", True)):
            cases.append(MoECase(f"real-{label}.{mode}", args, kwargs, traced=traced))
    # An absent vision bias is a legal fallback, not a rejection.
    args, _ = fixture_text()
    for mode, traced in (("ordinary", False), ("trace", True)):
        cases.append(MoECase(f"real-text-fallback.{mode}", args, {"image_token": True},
                             traced=traced))
    return cases


def selected_real_cases(tokens=()):
    """The four real text/image cases the sensitivity runner names, plus any token filter."""
    names = ("real-text.ordinary", "real-text.trace", "real-image.ordinary", "real-image.trace")
    by_name = {case.name: case for case in real_cases()}
    chosen = [by_name[name] for name in names]
    if tokens:
        chosen = [case for case in chosen
                  if any(token in case.name for token in tokens)]
    return chosen


def shared_overflow_case(traced, kwargs):
    """Routed branch succeeds, then the shared hidden quantization rejects."""
    args, _ = fixture_text()
    overflow = shared_expected.constant_matrix(args[1].k, args[1].k, 0xFE, 0xFE)
    return MoECase(f"runtime.shared-hidden.{int(traced)}",
                   ((0x3F80,) * args[1].k,) + args[1:4] + (overflow,) + args[5:],
                   dict(kwargs), traced=traced, rejected=True)


def routed_overflow_case(traced):
    """A selected routed expert overflows after the router has already run."""
    _, gate, bias, experts = routed_expected.zero_fixture()
    bad = routed_impl.FP4Expert(
        independent_expert.constant_matrix(gate.k, gate.k, 0xE, 254),
        independent_expert.constant_matrix(gate.k, gate.k, 0x2, 127),
        independent_expert.constant_matrix(gate.k, gate.k, 0x2, 127))
    args = ((0x7F7F,) * gate.k, gate, bias, experts[:-1] + (bad,),
            shared_expected.matrix(32, 32, 1), shared_expected.matrix(32, 32, 2),
            shared_expected.matrix(32, 32, 7))
    return MoECase(f"runtime.routed.{int(traced)}", args, {}, traced=traced, rejected=True)


def rejection_cases():
    """Parameter and preflight rejections; every one must leave storage unchanged."""
    args, kwargs = fixture_text()
    inputs, gate, bias, experts, w1, w2, w3 = args
    vision = kwargs.get("bias_vl_bits") or routed_expected.fixture()[3]
    cases = []
    for index, field, code in ((4, "w_codes", 0x7F), (5, "scale_b", 0xFF), (6, "w_codes", 0x7F)):
        values = getattr(args[index], field)
        broken = dataclasses.replace(args[index], **{field: values[:-1] + (code,)})
        cases.append(MoECase(f"late-shared.{index}.{field}",
                             args[:index] + (broken,) + args[index + 1:], dict(kwargs),
                             rejected=True))
    cases += [
        MoECase("late-shared.short", args[:4] + (
            dataclasses.replace(w1, w_codes=w1.w_codes[:-1]), w2, w3), dict(kwargs),
            rejected=True),
        MoECase("late-shared.wrong-h", args[:4] + (
            dataclasses.replace(w1, n=w1.n + 32), w2, w3), dict(kwargs), rejected=True),
        MoECase("late-shared.wrong-d", args[:4] + (
            w1, dataclasses.replace(w2, k=w2.k + 32), w3), dict(kwargs), rejected=True),
        MoECase("late-shared.isolated", args[:4] + (
            shared_expected.matrix(64, 32, 3), shared_expected.matrix(32, 64, 4),
            shared_expected.matrix(64, 32, 5)), dict(kwargs), rejected=True),
        MoECase("late-shared.nan-weight", args[:4] + (
            dataclasses.replace(w1, w_codes=w1.w_codes[:-1] + (0x7F,)), w2, w3), dict(kwargs),
            rejected=True),
        MoECase("unselected-expert.payload", args[:3] + (
            tuple(list(experts[:-1]) + [dataclasses.replace(
                experts[-1], w1=dataclasses.replace(experts[-1].w1,
                                                    w_packed=experts[-1].w1.w_packed[:-1]))]),)
            + args[4:], dict(kwargs), rejected=True),
        MoECase("unselected-expert.nan", args[:3] + (
            tuple(list(experts[:-1]) + [dataclasses.replace(
                experts[-1], w2=dataclasses.replace(
                    experts[-1].w2, scale_b=experts[-1].w2.scale_b[:-1] + (0xFF,)))]),) + args[4:],
            dict(kwargs), rejected=True),
        MoECase("expert-count", args[:3] + (tuple(experts[:-1]),) + args[4:], dict(kwargs),
                rejected=True),
        MoECase("unused-text-bias", args[:2] + (bias[:-1] + (0x7F800000,),) + args[3:],
                dict(kwargs), rejected=True),
        MoECase("unused-vision-bias", args, {"image_token": False,
                                             "bias_vl_bits": vision[:-1] + (0x7F800000,)},
                rejected=True),
        MoECase("nonfinite-input", (inputs[:-1] + (0x7F80,),) + args[1:], dict(kwargs),
                rejected=True),
        MoECase("empty-input", ((),) + args[1:], dict(kwargs), rejected=True),
        MoECase("poison.metadata-first", args[:4] + (
            dataclasses.replace(w1, w_codes=w1.w_codes[:-1]), w2, w3), dict(kwargs),
            poison=True, rejected=True),
    ]
    for name, traced, caps in (
            ("routed-bits-cap", False, {"routed_bits_cap": 31}),
            ("shared-out-cap", False, {"shared_out_cap": 31}),
            ("merged-cap", False, {"merged_cap": 31}),
            ("out-cap", False, {"out_cap": 31}),
            ("accumulator-cap", False, {"accumulator_cap": 31}),
            ("expert-out-cap", False, {"expert_out_cap": 31}),
            ("shared-hidden-codes-cap", False, {"shared_caps": (35, 33, 35, 35, 35, 31, 33)}),
            ("router-cap", False, {"router_caps": (8, 10, 10, 10, 10)}),
            ("trace-routed-cap", True, {"trace_routed_cap": 31}),
            ("trace-shared-cap", True, {"trace_shared_cap": 31}),
            ("trace-merged-cap", True, {"trace_merged_cap": 31})):
        cases.append(MoECase(f"capacity.{name}", args, dict(kwargs), traced=traced, caps=caps,
                             rejected=True))
    return cases


def alias_cases():
    """Cross-branch aliasing rejects; adjacency and read-only sharing are accepted."""
    args, kwargs = fixture_text()
    d = args[1].k
    cases = []
    for name, first, second, traced in (
            ("merged/routed-bits", "merged", "routed_bits", False),
            ("merged/routed-bits-shifted", "merged", "routed_bits", False),
            ("out/shared-output", "out", "shared_output", False),
            ("routed-bits/accumulator", "routed_bits", "accumulator", False),
            ("merged/accumulator", "merged", "accumulator", False),
            ("shared-gate/shared-hidden", "shared_gate", "shared_hidden", False),
            ("shared-hidden/expert-hidden", "shared_hidden", "expert_hidden", False),
            ("shared-input-codes/shared-hidden-codes", "shared_input_codes",
             "shared_hidden_codes", False),
            ("shared-output/out-observation", "shared_output", "trace_shared", True),
            ("routed-bits/observation", "routed_bits", "trace_routed", True),
            ("merged/observation", "merged", "trace_merged", True),
            # Observation spans must not overlap each other over their full ranges.
            ("observation/observation", "trace_routed", "trace_merged", True),
            ("observation/observation-shared", "trace_shared", "trace_merged", True)):
        offset = 4 if name.endswith("shifted") else 0
        cases.append(MoECase(f"alias.{name}", args, dict(kwargs), traced=traced,
                             overlap=(first, second, 0, offset), rejected=True))
    # Exact adjacency: each span starts where the previous one ends. Offsets stay
    # aligned for the wider element type, so a uint32 span never lands on an odd byte.
    for name, first, second, traced, caps, offset in (
            ("merged/routed-bits-exact-adjacent", "merged", "routed_bits", False,
             {"routed_bits_cap": d + 3, "merged_cap": d + 3}, (d + 3) * 4),
            ("merged/out-exact-adjacent", "merged", "out", False,
             {"merged_cap": d + 3, "out_cap": d + 3}, (d + 3) * 4),
            ("observation/shared-output-adjacent", "trace_shared", "shared_output", True,
             {"shared_out_cap": d + 3, "trace_shared_cap": d + 3}, (d + 3) * 2)):
        cases.append(MoECase(f"alias.{name}", args, dict(kwargs), traced=traced,
                             caps=dict(caps), overlap=(first, second, 0, offset)))
    shared_w3 = dataclasses.replace(args[6], w_codes=args[4].w_codes,
                                    scale_b=args[4].scale_b)
    cases.append(MoECase("readonly.shared-matrix-reuse", args[:6] + (shared_w3,), dict(kwargs)))
    expert_share = list(args[3])
    expert_share[5] = dataclasses.replace(expert_share[5], w1=expert_share[0].w1)
    cases.append(MoECase("readonly.expert-matrix-reuse", args[:3] + (tuple(expert_share),)
                         + args[4:], dict(kwargs)))
    # One backing buffer holds the routed expert's W1 payload and the shared expert's
    # W1 codes, so the two branches genuinely read the same bytes rather than two
    # value-equal copies.
    bound_args, _ = fixture_shared_read_binding()
    cases.append(MoECase("readonly.cross-branch-payload", bound_args, dict(kwargs),
                         overlap=("e0m1p", "sm1c", 0, 0)))
    # A formal result may share bytes with a workspace span only outside its effective
    # prefix: `merged` starts one word past the routed bits' D-word prefix, and the
    # output starts one element past the shared output's, so the two overlap solely in a
    # non-effective tail, which is not a write range of its own and stays accepted.
    cases.append(MoECase("tail-only.merged-after-routed", args, dict(kwargs),
                         overlap=("routed_bits", "merged", 0, d * 4)))
    cases.append(MoECase("tail-only.out-after-shared", args, dict(kwargs),
                         overlap=("shared_output", "out", 0, d * 2)))
    # The reverse direction is a real violation: the first span keeps its full capacity
    # (D+3) so its effective prefix reaches into the second span's prefix, which means a
    # formal output or observation span would have to write bytes the other one owns.
    # These must reject, and they are distinct from the accepted workspace-tail cases.
    cases.append(MoECase("formal-tail.out-over-shared", args, dict(kwargs),
                         overlap=("out", "shared_output", 0, d * 2), rejected=True))
    cases.append(MoECase("formal-tail.observation-over-routed", args, dict(kwargs), traced=True,
                         overlap=("trace_routed", "routed_bits", 0, d * 4), rejected=True))
    cases.append(MoECase("formal-tail.observation-over-observation", args, dict(kwargs),
                         traced=True, overlap=("trace_routed", "trace_merged", 0, d * 4),
                         rejected=True))
    cases.append(MoECase("formal-tail.out-over-observation", args, dict(kwargs), traced=True,
                         overlap=("out", "trace_shared", 0, d * 2), rejected=True))
    return cases


def fixture_shared_read_binding():
    """A text case whose routed W1 payload and shared W1 codes share one buffer.

    The routed W1 packs two FP4 codes per byte, so the byte pattern 0x38 keeps every
    nibble valid, and the shared FP8 codes repeat the same byte; one buffer therefore
    satisfies both declared spans and both branches read it.
    """
    args, kwargs = fixture_text()
    inputs, gate, bias, experts, w1, w2, w3 = args
    d, h = w1.k, w1.n
    packed = bytes([0x38]) * (h * d // 2)
    codes = bytes([0x38]) * (h * d)
    routed_scales = bytes([119]) * (h * d // 32)
    shared_scales = bytes([119]) * ((h // 32) * (d // 32))
    routed_w1 = routed_impl.FP4Matrix(h, d, packed, routed_scales)
    bound_experts = tuple([routed_impl.FP4Expert(routed_w1, experts[0].w2, experts[0].w3)]
                          + list(experts[1:]))
    bound_w1 = shared_expected.impl.FP8Matrix(h, d, codes, shared_scales)
    return (inputs, gate, bias, bound_experts, bound_w1, w2, w3), kwargs


def build_environment_cases():
    args, kwargs = fixture_text()
    return [MoECase("environment.ordinary", args, dict(kwargs)),
            MoECase("environment.trace", args, dict(kwargs), traced=True),
            MoECase("environment.reject-ordinary", args[:4] + (
                dataclasses.replace(args[4], w_codes=args[4].w_codes[:-1]), args[5], args[6]),
                dict(kwargs), rejected=True),
            MoECase("environment.reject-trace", args[:4] + (
                dataclasses.replace(args[4], w_codes=args[4].w_codes[:-1]), args[5], args[6]),
                dict(kwargs), traced=True, rejected=True),
            routed_overflow_case(False), routed_overflow_case(True),
            shared_overflow_case(False, kwargs), shared_overflow_case(True, kwargs)]


def responses_for(cases):
    """Run one batch per test through the real case objects.

    The cases are passed to `execute` themselves, so every MoECase-specific obligation
    (declared field set, declared lengths, progress spans on failure) is enforced by the
    parser; degrading them to RawRequest would skip those checks.
    """
    return tuple(execute(EXE, list(cases), EXE_ARGS))


class ProductionParity(unittest.TestCase):
    def test_real_ordinary_and_trace_agree_with_the_oracle_at_every_boundary(self):
        cases = real_cases()
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertEqual(case.mismatches(response), [])
                expected = case.expectation
                self.assertTrue(any(expected["routed"]), case.name)
                self.assertTrue(any(expected["shared"]), case.name)
                self.assertTrue(any(expected["output"]), case.name)
                without_shared = tuple(fmt.nearest_bf16_bits(bits) for bits in expected["routed"])
                self.assertNotEqual(response["out"][:len(without_shared)], without_shared,
                                    case.name)

    def test_ordinary_and_trace_commit_the_same_result(self):
        cases = real_cases()
        results = {}
        for case, response in zip(cases, responses_for(tuple(cases))):
            label, mode = case.name.rsplit(".", 1)
            results.setdefault(label, {})[mode] = response
        for label, pair in results.items():
            with self.subTest(case=label):
                self.assertEqual(pair["ordinary"]["out"], pair["trace"]["out"])
                self.assertEqual(pair["ordinary"]["routed_bits"], pair["trace"]["trace_routed"])
                self.assertEqual(pair["ordinary"]["shared_output"], pair["trace"]["trace_shared"])
                self.assertEqual(pair["ordinary"]["merged"], pair["trace"]["trace_merged"])

    def test_text_and_image_select_different_experts(self):
        cases = [case for case in real_cases() if case.name.startswith("real-text") or
                 case.name.startswith("real-image")]
        results = {}
        for case, response in zip(cases, responses_for(tuple(cases))):
            results[case.name] = response
        self.assertNotEqual(results["real-text.ordinary"]["routed_bits"],
                            results["real-image.ordinary"]["routed_bits"])

    def test_joined_result_is_neither_branch(self):
        case = real_cases()[0]
        response = responses_for(tuple([case]))[0]
        expected = case.expectation
        self.assertEqual(response["merged"][:case.d], expected["merged"])
        self.assertNotEqual(expected["merged"], expected["routed"])
        self.assertNotEqual(expected["merged"],
                            tuple(value << 16 for value in expected["shared"]))

    def test_reused_p0031_fixtures_still_match_their_independent_expectations(self):
        for name, maker in (("text", fixture_text), ("image", fixture_image)):
            args, kwargs = maker()
            with self.subTest(case=name):
                independent = full_expected.case_expectation(name)
                traced = oracle.trace_moe(*args, **kwargs)
                self.assertEqual(independent["output_bf16"], oracle.moe(*args, **kwargs))
                self.assertEqual(independent["routed"]["output_bits"], traced.routed.output_bits)
                self.assertEqual(independent["shared"]["output_bf16"], traced.shared.output_bf16)

    def test_trace_matches_the_reference_trace_before_the_independent_join(self):
        for name, maker in (("text", fixture_text), ("image", fixture_image)):
            args, kwargs = maker()
            with self.subTest(case=name):
                reference = oracle.trace_moe(*args, **kwargs)
                independent = full_expected.independent_merge(reference.routed.output_bits,
                                                              reference.shared.output_bf16)
                self.assertEqual(reference.merged_bits, independent[0])
                self.assertEqual(reference.output_bf16, independent[1])
                case = MoECase(f"trace-reference.{name}", args, kwargs, traced=True)
                response = responses_for((case,))[0]
                self.assertEqual(case.mismatches(response), [])
                self.assertEqual(response["trace_routed"][:case.d], reference.routed.output_bits)
                self.assertEqual(response["trace_shared"][:case.d], reference.shared.output_bf16)
                self.assertEqual(response["trace_merged"][:case.d], reference.merged_bits)
                self.assertEqual(response["out"][:case.d], reference.output_bf16)

    def test_routed_and_shared_reads_use_the_same_input_snapshot(self):
        """Both branches must see one input and one read-only payload set."""
        args, kwargs = fixture_text()
        case = MoECase("read-binding.text", args, dict(kwargs))
        response = responses_for((case,))[0]
        self.assertEqual(case.mismatches(response), [])
        reference = oracle.trace_moe(*args, **kwargs)
        routed_only = oracle.trace_routed(*args[:4], **kwargs)
        shared_only = oracle.trace_shared_expert(args[0], *args[4:])
        self.assertEqual(routed_only.output_bits, reference.routed.output_bits)
        self.assertEqual(shared_only.output_bf16, reference.shared.output_bf16)
        self.assertEqual(response["routed_bits"][:case.d], routed_only.output_bits)
        self.assertEqual(response["shared_output"][:case.d], shared_only.output_bf16)

    def test_private_merge_node_matches_independent_special_values(self):
        directed = full_expected.MergeBoundaryTests.CASES
        routed = tuple(item[0] for item in directed) * 2
        shared = tuple(item[1] for item in directed) * 2
        merged, output = full_expected.independent_merge(routed, shared)
        cap = len(routed) + 2
        request = RawRequest(
            "merge.directed",
            f"full_moe_merge merged_cap={cap} out_cap={cap} : {hexline(routed)} ; "
            f"{hexline(shared)}", ("merged", "out"))
        response = execute(EXE, [request], EXE_ARGS)[0]
        # NaN compares by class, so the QNaN and signalling payload rows in the
        # directed table are judged by classification, not by raw payload equality.
        differences = []
        compare(response["merged"][:len(merged)], merged, "merged", 32, differences)
        compare(response["out"][:len(output)], output, "out", 16, differences)
        self.assertEqual(differences, [])
        self.assertEqual(response["merged"][len(merged):], (FILL32,) * (cap - len(merged)))
        self.assertEqual(response["out"][len(output):], (FILL16,) * (cap - len(output)))
        for index, (routed_value, shared_value, want_merged, want_out) in enumerate(directed):
            with self.subTest(routed=hex(routed_value), shared=hex(shared_value)):
                self.assertEqual(full_expected.independent_merge((routed_value,),
                                                                 (shared_value,)),
                                 ((want_merged,), (want_out,)))
                row = []
                compare((response["merged"][index],), (want_merged,), "merged", 32, row)
                compare((response["out"][index],), (want_out,), "out", 16, row)
                self.assertEqual(row, [])

    def test_private_merge_node_rejects_short_capacity_and_bad_requests(self):
        for merged_cap, out_cap in ((3, 4), (4, 3), (0, 0)):
            with self.subTest(merged_cap=merged_cap, out_cap=out_cap):
                response = execute(EXE, [RawRequest(
                    "merge.short",
                    f"full_moe_merge merged_cap={merged_cap} out_cap={out_cap} : "
                    f"{hexline((0x3F800000,) * 4)} ; {hexline((0x3C00,) * 4)}", ())], EXE_ARGS)[0]
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertFalse(response["changed"], response)
        response = execute(EXE, [RawRequest(
            "merge.short-shared",
            "full_moe_merge merged_cap=4 out_cap=4 : 1 2 3 4 ; 3c00", ())], EXE_ARGS)[0]
        self.assertEqual(response.get("error"), "invalid_argument", response)
        with self.assertRaises(HarnessError):
            execute(EXE, [RawRequest("merge.bad", "full_moe_merge merged_cap=4 : 1 2 3 4", ())],
                    EXE_ARGS)


class Contract(unittest.TestCase):
    def test_parameter_rejections_leave_every_caller_object_unchanged(self):
        cases = rejection_cases()
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertFalse(response["changed"], response)

    def test_cross_branch_aliases_reject_and_allowed_sharing_succeeds(self):
        cases = alias_cases()
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                if case.rejected:
                    self.assertEqual(response.get("error"), "invalid_argument", response)
                    self.assertFalse(response["changed"], response)
                else:
                    self.assertEqual(case.mismatches(response), [])

    def test_runtime_failures_move_only_workspace_and_keep_formal_results(self):
        cases = [routed_overflow_case(False), routed_overflow_case(True)] + [
            shared_overflow_case(traced, fixture_text()[1]) for traced in (False, True)]
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertTrue(response["workchanged"], response)
                for field in ("inputchanged", "guardchanged", "tracechanged", "outchanged"):
                    self.assertFalse(response[field], (case.name, field))

    def test_shared_hidden_rejection_happens_after_the_routed_branch_succeeded(self):
        """The routed branch must complete correctly before the shared branch rejects.

        The partially completed call is compared against the independent expectations:
        the routed prefix that survived must equal ref/moe's routed result for the same
        input, and the shared branch must have written its own first quantization output
        (the activation codes and scales the hidden rejection is raised from) rather than
        merely having changed some bytes.
        """
        args, kwargs = fixture_text()
        cases = [routed_overflow_case(traced) for traced in (False, True)] + [
            shared_overflow_case(traced, kwargs) for traced in (False, True)]
        exercised = 0
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertTrue(response["workchanged"], response)
                self.assertFalse(response["expertschanged"], response)
                if case.name.startswith("runtime.routed"):
                    # A routed failure writes routed scratch but never a shared or joined
                    # boundary, and it stops before committing a routed result.
                    self.assertFalse(response["sharedprogress"], response)
                    self.assertEqual(response["progress"]["routed_bits"][:case.d],
                                     (FILL32,) * case.d, case.name)
                    # The router stage itself ran: the recorded selection is the real
                    # routing for this input, compared against the router oracle rather
                    # than merely being non-empty, so the failure came from the expert
                    # evaluation rather than from the preflight.
                    inputs, gate, bias = case.args[:3]
                    reference = router_impl.trace_route(inputs, gate, bias)
                    selection = response["progress"]["selection"]
                    self.assertEqual(len(selection), case.n, case.name)
                    self.assertEqual(tuple(selection), tuple(reference.selected_bits),
                                     case.name)
                    self.assertTrue(response["workchanged"], response)
                    continue
                inputs, gate, bias, experts, w1, w2, w3 = case.args
                routed_reference = oracle.trace_routed(inputs, gate, bias, experts, **kwargs)
                differences = []
                compare(response["progress"]["routed_bits"][:case.d],
                        routed_reference.output_bits, "routed_progress", 32, differences)
                self.assertEqual(differences, [], (case.name, response["error"]))
                self.assertTrue(response["routedprogress"], response)
                # The shared branch ran its whole first stage and reached the second
                # quantization boundary on the same validated snapshot. Every reported
                # value is compared against the independent P0031 constructions rather
                # than merely observed: the input quantization from the activation
                # quantizer, the gate/up projections from the FP8 dot expectation, and
                # the bridge output, which here is nonfinite and is exactly what the
                # second quantization must reject.
                _, input_codes, input_scales = shared_expected.quant_expected.expected_trace(
                    inputs)
                compare(response["progress"]["shared_input_codes"][:case.d], input_codes,
                        "shared_input_codes", 8, differences)
                compare(response["progress"]["shared_input_scales"][:case.d // 32],
                        input_scales, "shared_input_scales", 8, differences)
                gate = shared_expected.expected_linear(input_codes, input_scales, w1)
                up = shared_expected.expected_linear(input_codes, input_scales, w3)
                compare(response["progress"]["shared_gate"][:case.h], gate, "shared_gate", 16,
                        differences)
                compare(response["progress"]["shared_up"][:case.h], up, "shared_up", 16,
                        differences)
                self.assertEqual(differences, [], (case.name, response["error"]))
                # The nonlinearity of this fixture drives the gate to negative infinity,
                # so the bridge is nonfinite and the hidden boundary is the stage that
                # rejects; the hidden bridge must therefore be nonfinite, in the NaN
                # class the invalid-input rule covers, and never committed.
                hidden = response["progress"]["shared_hidden"][:case.h]
                self.assertTrue(all(is_nan16(value) for value in hidden),
                                (case.name, [hex(value) for value in hidden[:4]]))
                self.assertFalse(response["sharedprogress"], response)
                self.assertFalse(response["outchanged"], response)
                exercised += 1
        self.assertTrue(exercised, "no shared-hidden case was exercised")

    def test_read_only_material_may_be_shared_between_branches(self):
        cases = [case for case in alias_cases() if case.name.startswith("readonly.")]
        for case, response in zip(cases, responses_for(tuple(cases))):
            with self.subTest(case=case.name):
                self.assertEqual(case.mismatches(response), [])

    def test_scalar_byte_range_check_counts_and_addresses(self):
        """The private scalar helper must reject overflow without an invalid span."""
        def probe(read_offset, read_size, write_size):
            return RawRequest(
                "range",
                f"full_moe_range read_offset={read_offset} read_size={read_size} "
                f"write_size={write_size} :", ())

        accepted = ((0x1000, 32, 4), (0x1000, 1, 8), (0x7FFFFFFF00000000, 1, 1),
                    (0x7FFFFFFF0000, 1, 1))
        for read_offset, read_size, write_size in accepted:
            with self.subTest(kind="accepted", read_offset=read_offset, read_size=read_size,
                              write_size=write_size):
                response = execute(EXE, [probe(read_offset, read_size, write_size)],
                                   EXE_ARGS)[0]
                self.assertNotIn("error", response)
        # A zero width is rejected for every count, including zero, and the count*width
        # product and address end are both checked without constructing any span.
        rejected = ((0x1000, 1 << 63, 4), (0xFFFFFFFFFFFFFFFF, 2, 4), (0x1000, 32, 0),
                    (0, 0, 0), (0x1000, 1, 0))
        for read_offset, read_size, write_size in rejected:
            with self.subTest(kind="rejected", read_offset=read_offset, read_size=read_size,
                              write_size=write_size):
                response = execute(EXE, [probe(read_offset, read_size, write_size)],
                                   EXE_ARGS)[0]
                self.assertEqual(response.get("error"), "invalid_argument", response)
                self.assertFalse(response["changed"], response)

    def test_poison_control_matches_the_build_sanitizer_state(self):
        """The ASan probe reports 0/1 only, and a poisoned read must fail as ASan does."""
        probe = RawRequest("asan", "asan :")
        raw = run_raw(EXE, [probe], EXE_ARGS)
        self.assertEqual(raw.returncode, 0, raw.stderr[-500:])
        self.assertRegex(raw.stdout.strip(), r"^ok ; value=[0-9a-f]{8}$")
        asan_enabled = int(raw.stdout.strip().split("value=")[1], 16) in (0, 1)
        self.assertTrue(asan_enabled, raw.stdout)
        asan_enabled = int(raw.stdout.strip().split("value=")[1], 16) == 1
        poisoned = run_raw(EXE, [RawRequest("poison", "poison_probe :", ())], EXE_ARGS)
        if asan_enabled:
            # The sanitizer's own exit code and diagnostic, not merely "some failure".
            self.assertEqual(poisoned.returncode, 86, poisoned.stderr[-500:])
            self.assertIn("AddressSanitizer", poisoned.stderr)
            self.assertIn("use-after-poison", poisoned.stderr)
        else:
            self.assertEqual(poisoned.returncode, 0)
            self.assertEqual(poisoned.stdout.strip(), "ok")


class Environment(unittest.TestCase):
    ENVIRONMENTS = {"default": 0x1F80, "up": 0x5F80, "down": 0x3F80, "zero": 0x7F80,
                    "ftz": 0x9F80, "daz": 0x1FC0, "ftz_daz": 0x9FC0,
                    "overflow_unmasked": 0x1B80}

    def test_every_control_mode_and_sticky_start_is_preserved(self):
        cases = build_environment_cases()
        probes = (RawRequest("before", "mxcsr :"), RawRequest("after", "mxcsr :"))
        calls = 0
        for name, control in self.ENVIRONMENTS.items():
            for status in (0, 0x3F):
                responses = execute(EXE, [probes[0], *cases, probes[1]],
                                    [*EXE_ARGS, f"--mxcsr={name}", f"--status={status:x}"])
                self.assertEqual(responses[0], {"value": (control | status,)}, name)
                self.assertEqual(responses[-1], {"value": (control | status,)}, name)
                for case, response in zip(cases, responses[1:-1]):
                    calls += 1
                    with self.subTest(environment=name, status=status, case=case.name):
                        if case.rejected:
                            self.assertEqual(response.get("error"), "invalid_argument")
                        else:
                            self.assertEqual(case.mismatches(response), [])
        self.assertEqual(calls, len(cases) * len(self.ENVIRONMENTS) * 2)
        print(f"P0032_ENV_CALLS {calls}", flush=True)


class Harness(unittest.TestCase):
    def test_executor_faults_never_yield_a_verdict(self):
        case = real_cases()[0]
        for fault in ("crash", "exit", "malformed", "missing", "short"):
            with self.subTest(fault=fault), self.assertRaises(HarnessError):
                execute(EXE, [case], [*EXE_ARGS, f"--fault={fault}"])
        with self.assertRaises(HarnessError):
            execute(EXE, [case], [*EXE_ARGS, "--mxcsr=bogus"])
        wrong = execute(EXE, [case], [*EXE_ARGS, "--fault=wrong"])[0]
        self.assertTrue(case.mismatches(wrong), "an altered response was accepted")

    def test_malformed_requests_fail_closed(self):
        for text in ("", "not_an_op :", "full_moe :", "full_moe n=9 :",
                     "full_moe n=9 n=9 :",
                     "full_moe n=9 k=32 h=32 image=2 vl_present=0 trace=0 :",
                     "full_moe unknown=1 :",
                     "full_moe_merge merged_cap=4 out_cap=4 :"):
            with self.subTest(text=text), self.assertRaises(HarnessError):
                execute(EXE, [RawRequest("malformed", text, ())], EXE_ARGS)

    def test_batched_short_response_and_missing_progress_are_rejected(self):
        """A batch must not weaken the per-case obligations the parser enforces."""
        # The truncating fault shortens a successful response; the per-case declared
        # length check must still catch it when several cases run in one process.
        with self.assertRaises(HarnessError):
            execute(EXE, real_cases()[:2], [*EXE_ARGS, "--fault=short"])
        # A failure response must carry every progress span at its declared length.
        failure = shared_overflow_case(False, fixture_text()[1])
        raw = run_raw(EXE, [failure], EXE_ARGS)
        self.assertEqual(raw.returncode, 0, raw.stderr[-400:])
        self.assertTrue(raw.stdout.startswith("err "), raw.stdout[:200])
        parsed = parse_response(failure, raw.stdout.strip())
        self.assertEqual(set(parsed["progress"]), set(PROGRESS_SPANS))
        # Dropping one of those spans must be a harness fault, never a silent pass.
        without = " ; ".join(part for part in raw.stdout.strip().split(" ; ")
                             if not part.startswith("shared_hidden="))
        self.assertNotEqual(without, raw.stdout.strip())
        with self.assertRaises(HarnessError):
            parse_response(failure, without)

    def test_missing_unusable_and_unrelated_executors_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaises(HarnessError):
                execute(missing, [RawRequest("missing", "mxcsr :")])
            missing.write_text("not executable\n", encoding="utf-8")
            with self.assertRaises(HarnessError):
                execute(missing, [RawRequest("missing", "mxcsr :")])
        with self.assertRaises(HarnessError):
            execute(Path("/bin/true"), [RawRequest("unrelated", "mxcsr :")])


SUITES = {
    "parity": (ProductionParity,),
    "contract": (Contract,),
    "environment": (Environment,),
    "harness": (Harness,),
    "all": (ProductionParity, Contract, Environment, Harness),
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


def numeric_report(tokens):
    """Report completed numeric calls, their formal BF16 differences, and harness causes.

    A call is `completed` only when production returned a full successful response and
    every contract obligation held: read-only material and declared write prefixes are
    intact and the formal output is a complete D-element BF16 vector.  Rejections,
    storage violations and executor faults are `errors`, never completed calls; boundary
    differences are reported only explain, while the verdict rests on the final BF16
    output prefix.  NaNs compare by class, so payload differences are never detections.
    """
    cases = ([case for case in real_cases() if any(token in case.name for token in tokens)]
             if tokens else selected_real_cases())
    payload = {"completed": [], "errors": [], "pending": []}
    verdict = 1
    if not cases:
        payload["errors"].append("NoCasesSelected: no case matched the requested tokens")
        verdict = 2
    else:
        try:
            responses = execute(EXE, cases, EXE_ARGS)
        except Exception as failure:  # noqa: BLE001 - reported, never swallowed
            payload["errors"].append(f"{type(failure).__name__}: {failure}")
            payload["pending"] = [case.name for case in cases]
        else:
            for case, response in zip(cases, responses):
                if "error" in response:
                    payload["errors"].append(
                        f"Rejected: {case.name} returned {response['error']} "
                        f"(changed={response['changed']})")
                    continue
                # A completed call must satisfy the whole contract, not just be
                # successful: the response carries every declared field at its declared
                # length (checked by the parser), the run-only pages hold their fill and
                # the read-only material and declared prefixes were untouched.
                contract_problems = []
                present = case.response_fields()
                for key, (fill, _) in TAIL_FILL.items():
                    if key in present and any(value != fill for value in response[key][case.d:]):
                        contract_problems.append(f"{key}.tail")
                for key, cap in (("routed_bits", "routed_bits_cap"),
                                 ("merged", "merged_cap"), ("out", "out_cap"),
                                 ("shared_output", "shared_out_cap"),
                                 ("trace_routed", "trace_routed_cap"),
                                 ("trace_shared", "trace_shared_cap"),
                                 ("trace_merged", "trace_merged_cap")):
                    if key in present and len(response[key]) != case.caps[cap]:
                        contract_problems.append(f"{key}.length")
                if contract_problems:
                    payload["errors"].append(
                        f"ContractViolation: {case.name} {sorted(contract_problems)}")
                    continue
                expected = case.expectation
                formal = [index for index, (got, want) in
                          enumerate(zip(response["out"][:case.d], expected["output"]))
                          if not equal_value(got, want, 16)]
                boundaries = {}
                for key, want, width in (("routed_bits", expected["routed"], 32),
                                         ("shared_output", expected["shared"], 16),
                                         ("merged", expected["merged"], 32)):
                    differences = []
                    compare(response[key][:case.d], want, key, width, differences)
                    boundaries[key] = differences
                entry = {"case": case.name, "formal_output_diff": formal,
                         "boundary_diff": boundaries}
                if case.traced:
                    trace = {}
                    for key, want, width in (("trace_routed", expected["routed"], 32),
                                             ("trace_shared", expected["shared"], 16),
                                             ("trace_merged", expected["merged"], 32)):
                        differences = []
                        compare(response[key][:case.d], want, key, width, differences)
                        trace[key] = differences
                    entry["trace_diff"] = trace
                payload["completed"].append(entry)
            if payload["errors"] or any(entry["formal_output_diff"]
                                        for entry in payload["completed"]):
                verdict = 1
            else:
                verdict = 0
    print("P0032_NUMERIC " + json.dumps(payload, sort_keys=True))
    return verdict


def main(argv=None):
    global EXE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--exe-arg", action="append", default=[])
    parser.add_argument("--suite", choices=tuple(SUITES), default="parity")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--numeric-report", action="store_true")
    arguments = parser.parse_args(argv)
    error = executable_error(arguments.exe)
    if error:
        parser.error(error)
    EXE = arguments.exe.resolve()
    EXE_ARGS.extend(arguments.exe_arg)
    if arguments.numeric_report:
        return numeric_report(tuple(arguments.case))
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in SUITES[arguments.suite])
    if arguments.case:
        suite = unittest.TestSuite(test for test in iter_tests(suite)
                                   if any(token in test.id() for token in arguments.case))
    count = suite.countTestCases()
    print(f"P0032_FULL_MOE_SCALAR {arguments.suite} {count}", flush=True)
    if not count:
        print("no tests selected", file=sys.stderr)
        return 2
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
