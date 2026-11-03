#!/usr/bin/env python3
"""P0062 Reindex runtime-step wire materials and reviewed-reference projection.

Numeric truth comes only from the reviewed upper reference
``ref/reindex_attention_runtime.py``.  One observed evaluation is cached per
material and shared by the ordinary response, the observing response and every
configured executable.  The accepted fixture module supplies encoded materials;
its import closure includes independent expectation definitions, but no
test-side expectation function or accepted suite is executed here.

The C++ executor owns ``reindex-runtime-v1``.  This module is the single Python
place that knows the wire: one fixed header, `` ; `` separated payloads, and a
response whose committed state prefix, formal roles and optional qr observation
are checked by exact length, order and width.
"""

import dataclasses
import functools
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import reindex_attention_runtime_scalar_fixture as fixture  # noqa: E402
from ref import bf16_grouped_linear as grouped  # noqa: E402
from ref import fp8_linear as fp8  # noqa: E402
from ref import reindex_attention as attention_impl  # noqa: E402
from ref import reindex_attention_runtime as impl  # noqa: E402
from ref.candidate_indexer import CandidatePool  # noqa: E402
from ref.full_indexer import FullIndexerHistory, FullIndexerParams  # noqa: E402

MODEL_SHAPE = tuple(fixture.MODEL_SHAPE)
SHAPE = tuple(fixture.SHAPE)
WIDE_SHAPE = tuple(fixture.WIDE_SHAPE)
HEAD1_64_SHAPE = tuple(fixture.HEAD1_64_SHAPE)
HEAD1_96_SHAPE = tuple(fixture.HEAD1_96_SHAPE)
HEAD2_64_SHAPE = tuple(fixture.HEAD2_64_SHAPE)
HEAD2_96_SHAPE = tuple(fixture.HEAD2_96_SHAPE)
WINDOW = fixture.WINDOW
TOPK = fixture.TOPK
BLOCK_SIZE = fixture.BLOCK_SIZE
TOPK_BLOCKS = fixture.TOPK_BLOCKS
CONTEXT = fixture.CONTEXT
VERSION = "reindex-runtime-v1"
MAX_CAPACITY_ROWS = 4096
MAX_REQUEST_BYTES = 512 << 20

STATE_FIELDS = ("state_position", "swa")
OUTPUT_FIELDS = (
    "hidden", "current_kv", "selection_position", "selection_visible",
    "selected",
)
TRACE_FIELDS = ("qr",)
PAYLOAD_NAMES = tuple(fixture.PAYLOAD_NAMES)
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
SCALAR_FIELDS = frozenset((
    "state_position", "selection_position", "selection_visible",
))
WIDTHS = {
    "state_position": 0,
    "swa": 4, "hidden": 4, "current_kv": 4, "selected": 8,
    "selection_position": 0, "selection_visible": 0, "qr": 4,
}
FLAGS = (
    "state_changed", "workspace_changed", "formal_changed", "trace_changed",
    "readonly_changed", "tail_intact", "mxcsr_changed",
)
_FLAG_RE = " ".join(rf"{name}=([01])" for name in FLAGS)
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) " + _FLAG_RE + r"$")
OK_RE = re.compile(
    rf"^{re.escape(VERSION)} ok n=(0|[1-9][0-9]*) " + _FLAG_RE + r"$")

SUMMARY_FIELDS = frozenset((
    "marker", "suite", "cases", "passed", "success", "failures", "errors",
    "skipped", "tests", "executables", "asan_executables", "asan_preload",
    "artifacts", "protocol", "sources", "executable_identities", "duration",
))


def _model_p0_wire_bytes(capacity_rows):
    """Return the p=0 model wire payload width at one local-window capacity."""
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        MODEL_SHAPE
    rows = 1
    q_count = heads * head_dim
    middle = groups * o_rank
    index_width = index_heads * index_dim
    counts = (
        hidden,
        capacity_rows * head_dim,
        rows * (head_dim // 2),
        rows * (head_dim // 16),
        rows * (index_dim // 2),
        rows * (index_dim // 32),
        q_rank,
        head_dim,
        index_heads * hidden,
        q_rank * hidden,
        (q_rank // 32) * (hidden // 32),
        q_count * q_rank,
        (q_count // 32) * (q_rank // 32),
        head_dim * hidden,
        (head_dim // 32) * (hidden // 32),
        hidden * middle,
        (hidden // 32) * (middle // 32),
        o_rank * q_count,
        index_width * q_rank,
        (index_width // 32) * (q_rank // 32),
        heads,
        1,
    )
    return sum(count * width
               for count, width in zip(counts, fixture.PAYLOAD_WIDTHS))


MAX_MODEL_P0_BYTES = _model_p0_wire_bytes(MAX_CAPACITY_ROWS)
assert MAX_MODEL_P0_BYTES + (1 << 20) <= MAX_REQUEST_BYTES, (
    "model p=0 wire exceeds the request cap")


def hexline(values, width):
    """Reject an out-of-range value before any narrowing to the wire width."""
    return fixture.hexline(values, width)


def strict_json_loads(text):
    """Decode JSON while rejecting duplicate object keys."""
    def hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=hook)


def validate_summary(summary):
    """Reject an unknown or duplicate summary field before using its values."""
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    unknown = set(summary) - SUMMARY_FIELDS
    if unknown:
        raise ValueError("unknown summary fields: " + ", ".join(sorted(unknown)))
    missing = SUMMARY_FIELDS - set(summary)
    if missing:
        raise ValueError("missing summary fields: " + ", ".join(sorted(missing)))
    return summary


def is_bf16_nan(bits):
    return (isinstance(bits, int) and not isinstance(bits, bool) and
            0 <= bits <= 0xFFFF and
            (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: fixture.Material
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    call_position: object = None
    note: str = ""

    @property
    def position(self):
        return (self.material.position if self.call_position is None
                else self.call_position)

    @property
    def rejection(self):
        return self.expected_error is not None

    def line(self):
        material = self.material
        header = (
            f"{VERSION} op=evaluate shape={material.token()} "
            f"position={self.position} state={material.state_position} "
            f"trace={int(self.trace)} variant={self.variant} "
            f"capacity={material.capacity_rows} budget={material.budget}")
        payload = " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in material.segments())
        return header + " : " + payload


def material(shape=SHAPE, position=3, **options):
    return fixture.material(shape, position, **options)


def material_from_state(state, position, shape=SHAPE, **options):
    return fixture.material_from_state(state, position, shape, **options)


def empty_state(shape=SHAPE):
    return fixture.empty_state()


def state_from_response(response):
    return fixture.state_from_response(response)


def replace(material_value, **changes):
    return fixture.replace(material_value, **changes)


def _reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


def _params(material_value):
    shape = material_value.shape
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
        shape)
    middle = groups * o_rank
    return impl.ReindexAttentionParams(
        wq_a=fp8.FP8Matrix(
            q_rank, hidden, material_value.wq_a_codes,
            material_value.wq_a_scales),
        q_norm_weight_bf16=material_value.q_norm,
        wq_b=fp8.FP8Matrix(
            heads * head_dim, q_rank, material_value.wq_b_codes,
            material_value.wq_b_scales),
        wkv=fp8.FP8Matrix(
            head_dim, hidden, material_value.wkv_codes,
            material_value.wkv_scales),
        kv_norm_weight_bf16=material_value.kv_norm,
        indexer=FullIndexerParams(
            fp8.FP8Matrix(
                index_heads * index_dim, q_rank,
                material_value.index_wq_b_codes,
                material_value.index_wq_b_scales),
            material_value.index_weights),
        wo_a=grouped.Bf16GroupedMatrix(
            groups, o_rank, heads * head_dim // groups, material_value.wo_a),
        wo_b=fp8.FP8Matrix(
            hidden, middle, material_value.wo_b_codes,
            material_value.wo_b_scales),
        sink_bits=material_value.sink,
    )


def _state(material_value):
    return impl.ReindexAttentionRuntimeState(
        material_value.state_position, material_value.state_swa)


def _shared(material_value):
    return impl.ReindexAttentionSharedHistory(
        material_value.main_packed,
        material_value.main_scales,
        FullIndexerHistory(material_value.index_packed,
                           material_value.index_scales),
    )


def _pool(material_value):
    return CandidatePool(
        material_value.position, material_value.rows, material_value.blocks)


@functools.lru_cache(maxsize=None)
def trace_reference(material_value):
    """Evaluate the reviewed runtime once with trace enabled for one material."""
    try:
        result = impl._reindex_attention_step(
            material_value.input, material_value.position,
            _state(material_value), _shared(material_value),
            _pool(material_value), _params(material_value),
            shape=material_value.shape,
            max_precision=material_value.budget,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _reference_error(error)}
    state = result.output.state
    output = result.output.attention
    return {
        "state_position": state.next_position,
        "swa": tuple(state.swa_bf16),
        "hidden": tuple(output.hidden_bf16),
        "current_kv": tuple(output.current_kv_bf16),
        "selection_position": output.selection.position,
        "selection_visible": output.selection.visible_rows,
        "selected": tuple(output.selection.selected),
        "qr": tuple(result.qr_bf16),
    }


def expected_case(case):
    """Project the cached trace onto one ordinary or trace wire expectation."""
    if case.expected_error is not None:
        return {
            "error": case.expected_error,
            "workspace_changed": 0 if case.external else None,
            "state_changed": 0,
            "formal_changed": 0,
            "trace_changed": 0,
        }
    reference = trace_reference(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the upper reference: "
            f"{reference['error']}")
    expected = {name: reference[name] for name in STATE_FIELDS}
    expected.update({name: reference[name] for name in OUTPUT_FIELDS})
    if case.trace:
        expected.update({name: reference[name] for name in TRACE_FIELDS})
    return expected


def expected_counts(material_value, trace):
    shape = material_value.shape
    hidden, q_rank, _, head_dim, _, _, _, index_dim = shape
    rows = material_value.rows
    counts = {
        "state_position": None,
        "swa": min(rows, WINDOW - 1) * head_dim,
        "hidden": hidden,
        "current_kv": head_dim,
        "selection_position": None,
        "selection_visible": None,
        "selected": material_value.selected_capacity,
    }
    if trace:
        counts["qr"] = q_rank
    return counts


def _flags(match, offset):
    return {name: int(match.group(offset + index))
            for index, name in enumerate(FLAGS)}


def parse(case, line):
    """Parse one executor line, checking header flags, order and width."""
    if not line or line.rstrip("\n") != line or "\r" in line:
        raise AssertionError(f"{case.name}: malformed response line")
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        if " ; " in line:
            raise AssertionError(f"{case.name}: error response has a payload")
        result = {"error": match.group(1)}
        result.update(_flags(match, 2))
        return result
    segments = line.split(" ; ")
    match = OK_RE.fullmatch(segments[0])
    if match is None:
        raise AssertionError(f"{case.name}: malformed success header")
    result = {"n": int(match.group(1))}
    result.update(_flags(match, 2))
    names = list(STATE_FIELDS) + list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    counts = expected_counts(case.material, case.trace)
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        if name in SCALAR_FIELDS:
            if not re.fullmatch(r"(?:0|[1-9][0-9]*)", payload):
                raise AssertionError(f"{case.name}: malformed {name}")
            result[name] = int(payload)
            continue
        width = WIDTHS[name]
        if not re.fullmatch(r"[0-9a-f]*", payload) or len(payload) % width:
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if name == "selected":
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    if result["n"] != len(result["selected"]):
        raise AssertionError(f"{case.name}: n header differs from selected")
    return result


def field_equal(name, actual, expected):
    """Finite values and Inf match bitwise; only hidden NaN classifies by kind."""
    if name == "hidden":
        if len(actual) != len(expected):
            return False
        for got, want in zip(actual, expected):
            if is_bf16_nan(want):
                if not is_bf16_nan(got):
                    return False
            elif got != want:
                return False
        return True
    return actual == expected


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "Case", "ERROR_KINDS", "FLAGS",
    "HEAD1_64_SHAPE", "HEAD1_96_SHAPE", "HEAD2_64_SHAPE", "HEAD2_96_SHAPE",
    "MODEL_SHAPE", "MAX_CAPACITY_ROWS", "MAX_MODEL_P0_BYTES",
    "MAX_REQUEST_BYTES", "OUTPUT_FIELDS", "PAYLOAD_NAMES", "SCALAR_FIELDS",
    "SHAPE",
    "STATE_FIELDS", "SUMMARY_FIELDS", "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS",
    "VERSION", "WIDE_SHAPE", "WINDOW", "empty_state", "expected_case",
    "expected_counts", "field_equal", "hexline", "is_bf16_nan", "material",
    "material_from_state", "parse", "replace", "state_from_response",
    "strict_json_loads", "trace_reference", "validate_summary",
)
