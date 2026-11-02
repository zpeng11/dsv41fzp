#!/usr/bin/env python3
"""P0060 ratio-1 Reuse wire material and reviewed-reference projection.

Numeric truth comes only from the reviewed ``ref/ratio1_reuse_attention.py``
core.  One trace is evaluated and cached per immutable material; the ordinary
response, the observing response and every ``--exe`` executable project the
same cached trace.  The independent expectation suite is never executed here.
Payload construction reuses the accepted P0060 Python fixture and never imports
production code.
"""

import dataclasses
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_reuse_attention_fixture as fixture  # noqa: E402
from ref import ratio1_reuse_attention as reuse_impl  # noqa: E402

MODEL_SHAPE = tuple(fixture.MODEL_SHAPE)
SHAPE = tuple(fixture.SHAPE)
SHAPE_SINGLE = tuple(fixture.SHAPE_SINGLE)
SHAPE_WIDE = (32, 32, 1, 96, 1, 32)
WINDOW, TOPK, CONTEXT = fixture.WINDOW, fixture.TOPK, fixture.CONTEXT
HEAD_DIM = SHAPE[3]
VERSION = "ratio1-reuse-attention-v1"

SENT8 = 0xA5
SENT16 = 0xA5A5
SENT32 = 0xA5A5A5A5
SENT_I32 = 0x5A5A5A5A

ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) "
    r"state=([01]) workspace=([01]) formal=([01]) trace=([01]) tail=([01])$")
OK_PREFIX = f"{VERSION} ok"

OUTPUT_FIELDS = ("hidden", "current_kv")
TRACE_FIELDS = (
    "rotated_q", "candidates", "indices", "attention", "inverse",
)
WIDTHS = {
    "hidden": 4, "current_kv": 4, "rotated_q": 4, "candidates": 4,
    "indices": 8, "attention": 4, "inverse": 4,
}
PAYLOAD_NAMES = (
    "input", "swa", "main_packed", "main_scales", "selection",
    "q_norm", "kv_norm", "wq_a_codes", "wq_a_scales", "wq_b_codes",
    "wq_b_scales", "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales",
    "wo_a", "sink",
)


@dataclasses.dataclass(frozen=True)
class Material:
    shape: tuple
    position: int
    budget: int
    input: tuple
    swa: tuple
    main_packed: tuple
    main_scales: tuple
    selection_position: int
    selection_visible: int
    selected: tuple
    params: object

    @property
    def rows(self):
        return self.position + 1

    @property
    def local_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def selected_rows(self):
        return min(TOPK, self.rows)

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def history(self):
        return reuse_impl.Ratio1ReuseAttentionHistory(
            self.swa, self.main_packed, self.main_scales)

    def selection(self):
        return reuse_impl.Ratio1ReuseSelection(
            self.selection_position, self.selection_visible, self.selected)

    def segments(self):
        params = self.params
        return (
            ("input", self.input, 4),
            ("swa", self.swa, 4),
            ("main_packed", self.main_packed, 2),
            ("main_scales", self.main_scales, 2),
            ("selection",
             (self.selection_position, self.selection_visible)
             + self.selected, 8),
            ("q_norm", tuple(params.q_norm_weight_bf16), 4),
            ("kv_norm", tuple(params.kv_norm_weight_bf16), 4),
            ("wq_a_codes", tuple(params.wq_a.w_codes), 2),
            ("wq_a_scales", tuple(params.wq_a.scale_b), 2),
            ("wq_b_codes", tuple(params.wq_b.w_codes), 2),
            ("wq_b_scales", tuple(params.wq_b.scale_b), 2),
            ("wkv_codes", tuple(params.wkv.w_codes), 2),
            ("wkv_scales", tuple(params.wkv.scale_b), 2),
            ("wo_b_codes", tuple(params.wo_b.w_codes), 2),
            ("wo_b_scales", tuple(params.wo_b.scale_b), 2),
            ("wo_a", tuple(params.wo_a.weight_bf16), 4),
            ("sink", tuple(params.sink_bits), 8),
        )


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: object
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    position_override: object = None

    def line(self):
        material = self.material
        position = (material.position if self.position_override is None
                    else self.position_override)
        header = (
            f"{VERSION} op=reuse shape={material.token()} "
            f"position={position} trace={int(self.trace)} "
            f"variant={self.variant} budget={material.budget}")
        payload = " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in material.segments())
        return header + " : " + payload


def hexline(values, width):
    limit = 1 << (4 * width)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or \
                not 0 <= value < limit:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
    return "".join(f"{value:0{width}x}" for value in values)


def reuse_material(position, *, shape=SHAPE, variant=0, budget=12288,
                   selection_variant=0, selected=None, visible_rows=None,
                   zero=False, mutation=False, offset=0):
    """Return one immutable Reuse material with exactly N main rows."""
    row_count = (position + 1 if visible_rows is None else int(visible_rows))
    x = fixture.input_token(position, shape, variant)
    history_value = fixture.history(
        position, shape=shape, zero=zero, offset=offset)
    if selected is None:
        selection_value = fixture.selection(
            position, shape=shape, variant=selection_variant)
        chosen = tuple(selection_value.selected)
    else:
        chosen = tuple(selected)
    config = (fixture.mutation_params(shape) if mutation
              else fixture.params(shape))
    return Material(
        shape=tuple(shape),
        position=position,
        budget=budget,
        input=tuple(x),
        swa=tuple(history_value.swa_bf16),
        main_packed=tuple(history_value.main_packed),
        main_scales=tuple(history_value.main_scales),
        selection_position=position,
        selection_visible=row_count,
        selected=chosen,
        params=config,
    )


def sensitive_material(position=1, *, distinct=False, shape=SHAPE,
                       budget=12288):
    """Zero main Q, low-amplitude main rows and a strong output map.

    The common rows are zero so the local/current branch keeps weight; the
    distinct variant uses small different rows so changing the consumed
    multiset is visible.  This is test-only synthetic material, not claimed as
    ratio-1 KV output.
    """
    head_dim = tuple(shape)[3]
    rows = position + 1
    packed_stride, scale_stride = head_dim // 2, head_dim // 16
    if distinct:
        patterns = (0x00, 0x11, 0x22, 0x33)
        main_packed = tuple(
            patterns[row % len(patterns)]
            for row in range(rows) for _ in range(packed_stride))
    else:
        main_packed = (0,) * (rows * packed_stride)
    main_scales = (0x30,) * (rows * scale_stride)
    history_value = fixture.HISTORY_TYPE(
        fixture.local_rows(position, head_dim, 0), main_packed, main_scales)
    return Material(
        shape=tuple(shape),
        position=position,
        budget=budget,
        input=tuple(fixture.input_token(position, shape, 0)),
        swa=tuple(history_value.swa_bf16),
        main_packed=tuple(history_value.main_packed),
        main_scales=tuple(history_value.main_scales),
        selection_position=position,
        selection_visible=rows,
        selected=tuple(fixture.selection(position, shape=shape).selected),
        params=fixture.mutation_params(shape),
    )


def _error_kind(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


def _canonical(value):
    """Freeze payload descriptors (including SimpleNamespace) for caching."""
    if isinstance(value, SimpleNamespace):
        return tuple(sorted((name, _canonical(item))
                            for name, item in vars(value).items()))
    if dataclasses.is_dataclass(value):
        return tuple((field.name, _canonical(getattr(value, field.name)))
                     for field in dataclasses.fields(value))
    if isinstance(value, (tuple, list)):
        return tuple(_canonical(item) for item in value)
    return value


_CACHE = {}


def _trace(material):
    try:
        result = reuse_impl._evaluate(
            material.input, material.position, material.history(),
            material.selection(), material.params, shape=material.shape,
            observe=True, max_precision=material.budget,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _error_kind(error)}
    return {
        "hidden": tuple(result.output.hidden_bf16),
        "current_kv": tuple(result.output.current_kv_bf16),
        "rotated_q": tuple(result.rotated_q_bf16),
        "candidates": tuple(result.candidates_bf16),
        "indices": tuple(result.indices),
        "attention": tuple(result.attention_bf16),
        "inverse": tuple(result.inverse_bf16),
    }


def reuse_trace(material):
    key = _canonical(material)
    if key not in _CACHE:
        _CACHE[key] = _trace(material)
    return _CACHE[key]


def _error_expected(case):
    return {
        "error": case.expected_error,
        "state": 0,
        "workspace": 0 if case.external else 1,
        "formal": 0,
        "trace": 0,
        "tail": 1,
    }


def expected_case(case):
    """Project the cached reference trace onto one ordinary/trace response."""
    if case.expected_error is not None:
        return _error_expected(case)
    reference = reuse_trace(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the Reuse reference: "
            f"{reference['error']}")
    expected = {
        "hidden": reference["hidden"],
        "current_kv": reference["current_kv"],
    }
    if case.trace:
        for name in TRACE_FIELDS:
            expected[name] = reference[name]
    return expected


def expected_counts(case):
    material = case.material
    hidden, _, heads, head_dim = material.shape[:4]
    qcount = heads * head_dim
    local_slots = 1 if material.position == 0 else WINDOW
    counts = {
        "hidden": hidden,
        "current_kv": head_dim,
    }
    if case.trace:
        counts.update({
            "rotated_q": qcount,
            "candidates": (material.local_rows + 1
                           + material.selected_rows) * head_dim,
            "indices": local_slots + material.selected_rows,
            "attention": qcount,
            "inverse": qcount,
        })
    return counts


def parse(case, line):
    match = ERROR_RE.fullmatch(line)
    if match is not None:
        return {
            "error": match.group(1),
            "state": int(match.group(2)),
            "workspace": int(match.group(3)),
            "formal": int(match.group(4)),
            "trace": int(match.group(5)),
            "tail": int(match.group(6)),
        }
    if line.endswith(" ; tail=1"):
        tail = 1
        body = line[:-len(" ; tail=1")]
    elif line.endswith(" ; tail=0"):
        tail = 0
        body = line[:-len(" ; tail=0")]
    else:
        raise AssertionError(f"{case.name}: response lacks a tail flag")
    segments = body.split(" ; ")
    if not segments or segments[0] != OK_PREFIX:
        raise AssertionError(f"{case.name}: malformed response {line!r}")
    names = list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    counts = expected_counts(case)
    result = {}
    for segment, name in zip(segments[1:], names):
        prefix, separator, payload = segment.partition("=")
        if not separator or prefix != name:
            raise AssertionError(f"{case.name}: malformed field {segment!r}")
        width = WIDTHS[name]
        if not re.fullmatch(r"[0-9a-f]*", payload) or len(payload) % width:
            raise AssertionError(f"{case.name}: malformed {name} encoding")
        values = tuple(int(payload[index:index + width], 16)
                       for index in range(0, len(payload), width))
        if name == "indices":
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    result["tail"] = tail
    return result


__all__ = (
    "CONTEXT", "Case", "ERROR_KINDS", "MODEL_SHAPE", "OUTPUT_FIELDS",
    "PAYLOAD_NAMES", "SHAPE", "SHAPE_SINGLE", "SHAPE_WIDE", "TOPK",
    "TRACE_FIELDS", "VERSION", "WINDOW", "Material", "expected_case",
    "expected_counts", "hexline", "parse", "reuse_material", "reuse_trace",
    "sensitive_material",
)
