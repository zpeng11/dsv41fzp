#!/usr/bin/env python3
"""P0054 Reuse/publish wire materials and the reviewed-reference projection.

Numeric truth comes only from the newly reviewed entries:
``ref.reuse_compressed_attention._evaluate`` and
``ref.compressed_attention_publish._evaluate``.  One trace per material is
cached and projected onto the ordinary and observing wire responses; the
independent expectation suite is never executed here.  Payload construction
reuses the accepted P0054 Python fixture and never imports production code.
"""

import copy
import dataclasses
import functools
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

import reuse_compressed_attention_fixture as fixture  # noqa: E402
from ref import compressed_attention as full_impl  # noqa: E402
from ref import compressed_attention_publish as publish_impl  # noqa: E402
from ref import compressed_attention_runtime as runtime_impl  # noqa: E402
from ref import reuse_compressed_attention as reuse_impl  # noqa: E402
from ref.bf16_grouped_linear import Bf16GroupedMatrix  # noqa: E402
from ref.compressed_attention_selection import (  # noqa: E402
    CompressedAttentionSelection,
)
from ref.compressed_kv import CompressedKvParams  # noqa: E402
from ref.compressor import CompressorParams  # noqa: E402
from ref.fp8_linear import FP8Matrix  # noqa: E402

MODEL_SHAPE = tuple(fixture.MODEL_SHAPE)
MODEL_SHAPE_FULL = tuple(fixture.MODEL_SHAPE_FULL)
SHAPE = tuple(fixture.SHAPE)
SHAPE_FULL = tuple(fixture.SHAPE_FULL)
WINDOW, TOPK, RATIO, CONTEXT = (
    fixture.WINDOW, fixture.TOPK, fixture.RATIO, fixture.CONTEXT)
HEAD_DIM = SHAPE[3]
VERSION = "reuse-compressed-attention-v1"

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

REUSE_OUTPUT_FIELDS = ("hidden", "current_kv")
REUSE_TRACE_FIELDS = (
    "rotated_q", "candidates", "indices", "attention", "inverse",
)
PUBLISH_STATE_FIELDS = (
    "state_position", "pending_kv", "pending_score", "main_packed",
    "main_scales", "index_packed", "index_scales", "swa",
)
PUBLISH_OUTPUT_FIELDS = (
    "hidden", "current_kv", "selection_position", "selection_visible",
    "selected",
)
PUBLISH_TRACE_FIELDS = ("latent",)
WIDTHS = {
    "state_position": 8, "pending_kv": 8, "pending_score": 8,
    "main_packed": 2, "main_scales": 2, "index_packed": 2,
    "index_scales": 2, "swa": 4, "hidden": 4, "current_kv": 4,
    "selection_position": 8, "selection_visible": 8, "selected": 8,
    "rotated_q": 4, "candidates": 4, "indices": 8, "attention": 4,
    "inverse": 4, "latent": 4,
}

REUSE_PAYLOAD_NAMES = (
    "input", "swa", "main_packed", "main_scales", "selection",
    "q_norm", "kv_norm", "wq_a_codes", "wq_a_scales", "wq_b_codes",
    "wq_b_scales", "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales",
    "wo_a", "sink",
)
PUBLISH_PAYLOAD_NAMES = (
    "input", "pending_kv", "pending_score", "main_packed", "main_scales",
    "index_packed", "index_scales", "swa",
    "compressor_wkv", "compressor_wgate", "compressor_norm",
    "kv_wk", "kv_k_norm", "q_norm", "kv_norm", "index_weights",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales", "wo_a",
    "index_wq_b_codes", "index_wq_b_scales", "sink", "state_position",
)


def _replace(value, **changes):
    result = copy.copy(value)
    for name, change in changes.items():
        setattr(result, name, change)
    return result


def _fp8(matrix):
    return FP8Matrix(matrix.n, matrix.k, tuple(matrix.w_codes),
                     tuple(matrix.scale_b))


def _grouped(matrix):
    return Bf16GroupedMatrix(matrix.g, matrix.n, matrix.k,
                             tuple(matrix.weight_bf16))


def reuse_params_ref(payload):
    return reuse_impl.ReuseCompressedAttentionParams(
        wq_a=_fp8(payload.wq_a),
        q_norm_weight_bf16=tuple(payload.q_norm_weight_bf16),
        wq_b=_fp8(payload.wq_b),
        wkv=_fp8(payload.wkv),
        kv_norm_weight_bf16=tuple(payload.kv_norm_weight_bf16),
        wo_a=_grouped(payload.wo_a),
        wo_b=_fp8(payload.wo_b),
        sink_bits=tuple(payload.sink_bits),
    )


def publish_params_ref(payload):
    attention = payload.attention
    return runtime_impl.CompressedAttentionRuntimeParams(
        compressor=CompressorParams(
            tuple(payload.compressor.wkv_weight_bf16),
            tuple(payload.compressor.wgate_weight_bf16),
            tuple(payload.compressor.norm_weight_bf16),
        ),
        compressed_kv=CompressedKvParams(
            tuple(payload.compressed_kv.wk_weight_bf16),
            tuple(payload.compressed_kv.k_norm_weight_bf16),
        ),
        attention=full_impl.CompressedAttentionParams(
            wq_a=_fp8(attention.wq_a),
            q_norm_weight_bf16=tuple(attention.q_norm_weight_bf16),
            wq_b=_fp8(attention.wq_b),
            wkv=_fp8(attention.wkv),
            kv_norm_weight_bf16=tuple(attention.kv_norm_weight_bf16),
            indexer=full_impl.FullIndexerParams(
                _fp8(attention.indexer.wq_b),
                tuple(attention.indexer.weights_proj_bf16),
            ),
            wo_a=_grouped(attention.wo_a),
            wo_b=_fp8(attention.wo_b),
            sink_bits=tuple(attention.sink_bits),
        ),
    )


def publish_state_ref(state):
    return runtime_impl.CompressedAttentionRuntimeState(
        state.next_position, tuple(state.pending_kv_bits),
        tuple(state.pending_score_bits), tuple(state.main_packed),
        tuple(state.main_scales), tuple(state.index_packed),
        tuple(state.index_scales), tuple(state.swa_bf16))


def _padded(values, used_rows, capacity_rows, row_bytes, sentinel):
    used = used_rows * row_bytes
    needed = capacity_rows * row_bytes
    if len(values) < used:
        raise ValueError("payload is shorter than its valid history")
    prefix = tuple(values[:min(used, needed)])
    return prefix + (sentinel,) * (needed - len(prefix))


@dataclasses.dataclass(frozen=True)
class ReuseMaterial:
    shape: tuple
    position: int
    capacity_rows: int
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
    def visible_rows(self):
        return (self.position + 1) // RATIO

    @property
    def local_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def selected_rows(self):
        return min(TOPK, self.visible_rows)

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def history(self):
        return reuse_impl.ReuseCompressedAttentionHistory(
            self.swa, self.main_packed, self.main_scales)

    def selection(self):
        return CompressedAttentionSelection(
            self.selection_position, self.selection_visible, self.selected)

    def params_ref(self):
        return reuse_params_ref(self.params)

    def segments(self):
        head_dim = self.shape[3]
        return (
            ("input", self.input, 4),
            ("swa", self.swa, 4),
            ("main_packed",
             _padded(self.main_packed, self.visible_rows, self.capacity_rows,
                     head_dim // 2, SENT8), 2),
            ("main_scales",
             _padded(self.main_scales, self.visible_rows, self.capacity_rows,
                     head_dim // 16, SENT8), 2),
            ("selection",
             (self.selection_position, self.selection_visible) + self.selected,
             8),
            ("q_norm", tuple(self.params.q_norm_weight_bf16), 4),
            ("kv_norm", tuple(self.params.kv_norm_weight_bf16), 4),
            ("wq_a_codes", tuple(self.params.wq_a.w_codes), 2),
            ("wq_a_scales", tuple(self.params.wq_a.scale_b), 2),
            ("wq_b_codes", tuple(self.params.wq_b.w_codes), 2),
            ("wq_b_scales", tuple(self.params.wq_b.scale_b), 2),
            ("wkv_codes", tuple(self.params.wkv.w_codes), 2),
            ("wkv_scales", tuple(self.params.wkv.scale_b), 2),
            ("wo_b_codes", tuple(self.params.wo_b.w_codes), 2),
            ("wo_b_scales", tuple(self.params.wo_b.scale_b), 2),
            ("wo_a", tuple(self.params.wo_a.weight_bf16), 4),
            ("sink", tuple(self.params.sink_bits), 8),
        )


@dataclasses.dataclass(frozen=True)
class PublishMaterial:
    shape: tuple
    position: int
    capacity_rows: int
    budget: int
    input: tuple
    state: object
    params: object

    @property
    def next_rows(self):
        return (self.position + 1) // RATIO

    @property
    def local_rows_after(self):
        return min(self.position + 1, WINDOW - 1)

    @property
    def selected_rows(self):
        return min(TOPK, self.next_rows)

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def state_ref(self):
        return publish_state_ref(self.state)

    def params_ref(self):
        return publish_params_ref(self.params)

    def segments(self):
        head_dim, index_dim = self.shape[3], self.shape[7]
        return (
            ("input", self.input, 4),
            ("pending_kv", tuple(self.state.pending_kv_bits), 8),
            ("pending_score", tuple(self.state.pending_score_bits), 8),
            ("main_packed",
             _padded(self.state.main_packed, self.position // RATIO,
                     self.capacity_rows, head_dim // 2, SENT8), 2),
            ("main_scales",
             _padded(self.state.main_scales, self.position // RATIO,
                     self.capacity_rows, head_dim // 16, SENT8), 2),
            ("index_packed",
             _padded(self.state.index_packed, self.position // RATIO,
                     self.capacity_rows, index_dim // 2, SENT8), 2),
            ("index_scales",
             _padded(self.state.index_scales, self.position // RATIO,
                     self.capacity_rows, index_dim // 32, SENT8), 2),
            ("swa", tuple(self.state.swa_bf16), 4),
            ("compressor_wkv",
             tuple(self.params.compressor.wkv_weight_bf16), 4),
            ("compressor_wgate",
             tuple(self.params.compressor.wgate_weight_bf16), 4),
            ("compressor_norm", tuple(self.params.compressor.norm_weight_bf16),
             4),
            ("kv_wk", tuple(self.params.compressed_kv.wk_weight_bf16), 4),
            ("kv_k_norm",
             tuple(self.params.compressed_kv.k_norm_weight_bf16), 4),
            ("q_norm", tuple(self.params.attention.q_norm_weight_bf16), 4),
            ("kv_norm", tuple(self.params.attention.kv_norm_weight_bf16), 4),
            ("index_weights",
             tuple(self.params.attention.indexer.weights_proj_bf16), 4),
            ("wq_a_codes", tuple(self.params.attention.wq_a.w_codes), 2),
            ("wq_a_scales", tuple(self.params.attention.wq_a.scale_b), 2),
            ("wq_b_codes", tuple(self.params.attention.wq_b.w_codes), 2),
            ("wq_b_scales", tuple(self.params.attention.wq_b.scale_b), 2),
            ("wkv_codes", tuple(self.params.attention.wkv.w_codes), 2),
            ("wkv_scales", tuple(self.params.attention.wkv.scale_b), 2),
            ("wo_b_codes", tuple(self.params.attention.wo_b.w_codes), 2),
            ("wo_b_scales", tuple(self.params.attention.wo_b.scale_b), 2),
            ("wo_a", tuple(self.params.attention.wo_a.weight_bf16), 4),
            ("index_wq_b_codes",
             tuple(self.params.attention.indexer.wq_b.w_codes), 2),
            ("index_wq_b_scales",
             tuple(self.params.attention.indexer.wq_b.scale_b), 2),
            ("sink", tuple(self.params.attention.sink_bits), 8),
            ("state_position", (self.state.next_position,), 8),
        )


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    op: str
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
            f"{VERSION} op={self.op} shape={material.token()} "
            f"position={position} trace={int(self.trace)} "
            f"variant={self.variant} capacity={material.capacity_rows} "
            f"budget={material.budget}")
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


def _selection(position, visible_rows, selected):
    return CompressedAttentionSelection(
        position, visible_rows, tuple(selected))


def reuse_material(position, *, shape=SHAPE, variant=0, capacity_rows=0,
                   budget=12288, selection_variant=0, selected=None,
                   visible_rows=None):
    head_dim = tuple(shape)[3]
    rows = ((position + 1) // RATIO if visible_rows is None
            else int(visible_rows))
    main_packed, main_scales = fixture.compressed_rows(rows, shape, variant)
    swa = fixture.local_rows(min(position, WINDOW - 1), head_dim, variant)
    if selected is None:
        chosen = fixture.selection(position, shape,
                                   variant=selection_variant).selected
    else:
        chosen = tuple(selected)
    capacity = rows if capacity_rows == 0 else capacity_rows
    return ReuseMaterial(
        shape=tuple(shape),
        position=position,
        capacity_rows=capacity,
        budget=budget,
        input=fixture.input_token(position, shape, variant),
        swa=tuple(swa),
        main_packed=tuple(main_packed),
        main_scales=tuple(main_scales),
        selection_position=position,
        selection_visible=rows,
        selected=tuple(chosen),
        params=fixture.reuse_params(shape),
    )


def publish_material(position, *, shape=SHAPE_FULL, variant=0,
                     capacity_rows=0, budget=12288, state=None, params=None):
    state = (fixture.runtime_state(position, shape, variant=variant)
             if state is None else state)
    capacity = ((position + 1) // RATIO if capacity_rows == 0
                else capacity_rows)
    return PublishMaterial(
        shape=tuple(shape),
        position=position,
        capacity_rows=capacity,
        budget=budget,
        input=fixture.input_token(position, shape[:6], variant),
        state=state,
        params=fixture.runtime_params(shape) if params is None else params,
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


_REUSE_CACHE = {}
_PUBLISH_CACHE = {}


def _reuse_trace(material):
    try:
        result = reuse_impl._evaluate(
            material.input, material.position, material.history(),
            material.selection(), material.params_ref(), shape=material.shape,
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


def _publish_trace(material):
    try:
        result = publish_impl._evaluate(
            material.input, material.position, material.state_ref(),
            material.params_ref(), shape=material.shape, observe=True,
            max_precision=material.budget,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _error_kind(error)}
    published = result.output
    output = published.output
    selection = published.selection
    return {
        "state": output.state,
        "hidden": tuple(output.hidden_bf16),
        "current_kv": tuple(output.current_kv_bf16),
        "selection_position": selection.position,
        "selection_visible": selection.visible_rows,
        "selected": tuple(selection.selected),
        "latent": (None if result.latent_bf16 is None
                   else tuple(result.latent_bf16)),
    }


def reuse_trace(material):
    key = _canonical(material)
    if key not in _REUSE_CACHE:
        _REUSE_CACHE[key] = _reuse_trace(material)
    return _REUSE_CACHE[key]


def publish_trace(material):
    key = _canonical(material)
    if key not in _PUBLISH_CACHE:
        _PUBLISH_CACHE[key] = _publish_trace(material)
    return _PUBLISH_CACHE[key]


def _error_expected(case):
    return {
        "error": case.expected_error,
        "state": 0,
        "workspace": 0 if case.external else None,
        "formal": 0,
        "trace": 0,
        "tail": 1,
    }


def expected_case(case):
    """Project the cached reference trace onto one ordinary/trace response."""
    if case.expected_error is not None:
        return _error_expected(case)
    if case.op == "reuse":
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
            for name in REUSE_TRACE_FIELDS:
                expected[name] = reference[name]
        return expected
    reference = publish_trace(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the publish reference: "
            f"{reference['error']}")
    state = reference["state"]
    expected = {
        "state_position": state.next_position,
        "pending_kv": tuple(state.pending_kv_bits),
        "pending_score": tuple(state.pending_score_bits),
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa": tuple(state.swa_bf16),
        "hidden": reference["hidden"],
        "current_kv": reference["current_kv"],
        "selection_position": reference["selection_position"],
        "selection_visible": reference["selection_visible"],
        "selected": reference["selected"],
    }
    if case.trace:
        expected["latent"] = (() if reference["latent"] is None
                              else reference["latent"])
    return expected


def expected_counts(case):
    material = case.material
    if case.op == "reuse":
        hidden, _, heads, head_dim = material.shape[:4]
        qcount = heads * head_dim
        rows = material.local_rows + 1 + material.selected_rows
        local_slots = 1 if material.position == 0 else WINDOW
        counts = {
            "hidden": hidden,
            "current_kv": head_dim,
        }
        if case.trace:
            counts.update({
                "rotated_q": qcount,
                "candidates": rows * head_dim,
                "indices": local_slots + material.selected_rows,
                "attention": qcount,
                "inverse": qcount,
            })
        return counts
    hidden, _, _, head_dim, _, _, _, index_dim = material.shape
    counts = {
        "state_position": 1,
        "pending_kv": head_dim,
        "pending_score": head_dim,
        "main_packed": material.next_rows * head_dim // 2,
        "main_scales": material.next_rows * head_dim // 16,
        "index_packed": material.next_rows * index_dim // 2,
        "index_scales": material.next_rows * index_dim // 32,
        "swa": material.local_rows_after * head_dim,
        "hidden": hidden,
        "current_kv": head_dim,
        "selection_position": 1,
        "selection_visible": 1,
        "selected": min(TOPK, material.next_rows),
    }
    if case.trace:
        counts["latent"] = head_dim if material.position % RATIO else 0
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
    if case.op == "reuse":
        names = list(REUSE_OUTPUT_FIELDS)
        if case.trace:
            names += list(REUSE_TRACE_FIELDS)
    else:
        names = (list(PUBLISH_STATE_FIELDS) + list(PUBLISH_OUTPUT_FIELDS))
        if case.trace:
            names += list(PUBLISH_TRACE_FIELDS)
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
        if name in ("indices", "selected"):
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values[0] if name in (
            "state_position", "selection_position", "selection_visible"
        ) else values
    result["tail"] = tail
    return result


def state_from_payload(payload):
    return runtime_impl.CompressedAttentionRuntimeState(
        payload["state_position"], tuple(payload["pending_kv"]),
        tuple(payload["pending_score"]), tuple(payload["main_packed"]),
        tuple(payload["main_scales"]), tuple(payload["index_packed"]),
        tuple(payload["index_scales"]), tuple(payload["swa"]))


__all__ = (
    "CONTEXT", "Case", "ERROR_KINDS", "MODEL_SHAPE", "MODEL_SHAPE_FULL",
    "PUBLISH_OUTPUT_FIELDS", "PUBLISH_PAYLOAD_NAMES", "PUBLISH_STATE_FIELDS",
    "PUBLISH_TRACE_FIELDS", "PublishMaterial", "RATIO", "REUSE_OUTPUT_FIELDS",
    "REUSE_PAYLOAD_NAMES", "REUSE_TRACE_FIELDS", "ReuseMaterial", "SHAPE",
    "SHAPE_FULL", "TOPK", "VERSION", "WINDOW", "expected_case",
    "expected_counts", "hexline", "parse", "publish_material", "publish_trace",
    "reuse_material", "reuse_trace", "state_from_payload",
)
