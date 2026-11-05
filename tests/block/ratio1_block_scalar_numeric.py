#!/usr/bin/env python3
"""P0065 ratio-1 Full Block scalar wire materials and reference projection.

Numeric truth comes only from the reviewed upper reference
``ref/ratio1_block.py``.  The accepted ratio-1 residual-sublayer scalar module
supplies the deterministic attention material and the wire encoding already
shared with ``ratio1-sublayer-v1``; the accepted FFN fixture supplies the FFN
half.  One observed Block evaluation is cached per material and shared by the
ordinary response, the trace response and every configured executable.

The C++ executor owns ``ratio1-block-v1``.  This module is the single Python
place that knows the Block wire: one fixed header, `` ; `` separated payloads,
and a response whose six committed state fields, formal Block results, the two
Attention-to-FFN seams and their counts are checked by exact order and width.
"""

import dataclasses
import functools
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn", ROOT / "tests" / "block"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_sublayer_scalar_numeric as attention_numeric  # noqa: E402
import test_ffn as ffn_fixtures  # noqa: E402
from ref import ratio1_block as impl  # noqa: E402
from ref.swa_block import SwaBlockFfnParams  # noqa: E402

MODEL_SHAPE = tuple(attention_numeric.MODEL_SHAPE)
SHAPE = tuple(attention_numeric.SHAPE)
FFN_SHAPE = (32, 9)
WINDOW = attention_numeric.WINDOW
TOPK = attention_numeric.TOPK
BLOCK_SIZE = attention_numeric.BLOCK_SIZE
TOPK_BLOCKS = attention_numeric.TOPK_BLOCKS
CONTEXT = attention_numeric.CONTEXT
VERSION = "ratio1-block-v1"
MHC_COPIES = attention_numeric.MHC_COPIES
MHC_MIX_COUNT = attention_numeric.MHC_MIX_COUNT

STATE_FIELDS = tuple(attention_numeric.STATE_FIELDS)
OUTPUT_FIELDS = (
    "residual", "next_pre", "current_kv", "selected", "pool_position",
    "pool_visible", "blocks",
)
TRACE_FIELDS = ("seam_residual", "seam_pre")
WRONG_VARIANTS = ("wrong-block-residual", "wrong-block-pre", "skip-ffn",
                  "wrong-returnpre", "wrong-kv")
ERROR_KINDS = attention_numeric.ERROR_KINDS
FLAGS = attention_numeric.FLAGS
SCALAR_FIELDS = frozenset(("state_position", "pool_position", "pool_visible"))
WIDTHS = {
    "state_position": 0,
    "main_packed": 2, "main_scales": 2, "index_packed": 2,
    "index_scales": 2, "swa": 4, "residual": 4, "next_pre": 8,
    "current_kv": 4, "selected": 8, "pool_position": 0,
    "pool_visible": 0, "blocks": 8, "seam_residual": 4, "seam_pre": 8,
}

_FLAG_RE = " ".join(rf"{name}=([01])" for name in FLAGS)
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) " + _FLAG_RE + r"$")
OK_RE = re.compile(
    rf"^{re.escape(VERSION)} ok n=(0|[1-9][0-9]*) "
    rf"blocks=(0|[1-9][0-9]*) " + _FLAG_RE + r"$")

SUMMARY_FIELDS = frozenset((
    "marker", "suite", "cases", "passed", "success", "failures", "errors",
    "failure_details", "error_details", "skipped", "tests", "executables",
    "asan_executables", "asan_preload", "artifacts", "protocol", "sources",
    "executable_identities", "duration",
))

# Reuse the accepted wire helpers instead of defining a second encoding.
hexline = attention_numeric.hexline
strict_json_loads = attention_numeric.strict_json_loads


def validate_summary(summary):
    """Reject an unknown or missing Block summary field before using it."""
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    unknown = set(summary) - SUMMARY_FIELDS
    if unknown:
        raise ValueError("unknown summary fields: " + ", ".join(sorted(unknown)))
    missing = SUMMARY_FIELDS - set(summary)
    if missing:
        raise ValueError("missing summary fields: " + ", ".join(sorted(missing)))
    return summary


@functools.lru_cache(maxsize=None)
def ffn_params(image_token=True, bias_vl=True):
    """Build the accepted FFN parameter group from its own small fixture."""
    args, kwargs = ffn_fixtures.fixture()
    (_residual, _incoming, hc, norm, gate, bias, experts,
     shared_w1, shared_w2, shared_w3) = args
    return SwaBlockFfnParams(
        hc_params=hc,
        norm_weight_bf16=norm,
        gate=gate,
        bias_bits=bias,
        experts=experts,
        shared_w1=shared_w1,
        shared_w2=shared_w2,
        shared_w3=shared_w3,
        image_token=image_token,
        bias_vl_bits=tuple(kwargs["bias_vl_bits"]) if bias_vl else None,
    )


@functools.lru_cache(maxsize=None)
def ffn_segments(image_token=True, bias_vl=True):
    """Encode the FFN half in the executor's fixed wire order."""
    params = ffn_params(image_token, bias_vl)
    hc = params.hc_params
    result = [
        ("ffn_hc_fn", tuple(hc.fn_bits), 8),
        ("ffn_hc_scale", tuple(hc.scale_bits), 8),
        ("ffn_hc_base", tuple(hc.base_bits), 8),
        ("ffn_norm", tuple(params.norm_weight_bf16), 4),
        ("ffn_gate", tuple(params.gate.weight_bf16), 4),
        ("ffn_bias", tuple(params.bias_bits), 8),
        ("ffn_bias_vl", tuple(params.bias_vl_bits or ()), 8),
    ]
    for index, expert in enumerate(params.experts):
        for name, matrix in (("w1", expert.w1), ("w2", expert.w2),
                             ("w3", expert.w3)):
            result.extend((
                (f"ffn_expert{index}_{name}_codes", tuple(matrix.w_packed), 2),
                (f"ffn_expert{index}_{name}_scales", tuple(matrix.scale_b), 2),
            ))
    for index, matrix in enumerate(
            (params.shared_w1, params.shared_w2, params.shared_w3), 1):
        result.extend((
            (f"ffn_shared_w{index}_codes", tuple(matrix.w_codes), 2),
            (f"ffn_shared_w{index}_scales", tuple(matrix.scale_b), 2),
        ))
    return tuple(result)


@dataclasses.dataclass(frozen=True)
class Material:
    """One attention material plus the FFN half and text/image choice."""

    attention: object
    image_token: bool = True
    bias_vl: bool = True

    @property
    def shape(self):
        return self.attention.shape

    @property
    def position(self):
        return self.attention.position

    @property
    def state_position(self):
        return self.attention.state_position

    @property
    def capacity_rows(self):
        return self.attention.capacity_rows

    @property
    def budget(self):
        return self.attention.budget

    @property
    def rows(self):
        return self.position + 1

    @property
    def selected_capacity(self):
        return min(TOPK, self.rows)

    @property
    def pool_capacity(self):
        return min(TOPK_BLOCKS,
                   (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE)

    def token(self):
        return self.attention.token()

    def segments(self):
        return self.attention.segments() + ffn_segments(
            self.image_token, self.bias_vl)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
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
        d, q, a, l, g, o, ih, ij = material.shape
        i, e = FFN_SHAPE
        header = (
            f"{VERSION} op=evaluate d={d} q={q} a={a} l={l} g={g} o={o} "
            f"ih={ih} ij={ij} i={i} e={e} position={self.position} "
            f"state={material.state_position} trace={int(self.trace)} "
            f"image={int(material.image_token)} vl={int(material.bias_vl)} "
            f"capacity={material.capacity_rows} budget={material.budget} "
            f"variant={self.variant}")
        payload = " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in material.segments())
        return header + " : " + payload


def material(shape=SHAPE, position=3, *, image_token=True, bias_vl=True,
             variant=0, mutation=False, early_index=False, capacity_rows=0,
             budget=12288, residual_offset=0, norm_offset=1):
    """Return one deterministic Block material (cached by active inputs)."""
    attention = attention_numeric.material(
        shape, position, variant=variant, mutation=mutation,
        early_index=early_index, capacity_rows=capacity_rows, budget=budget,
        residual_offset=residual_offset, norm_offset=norm_offset)
    return Material(attention, image_token, bias_vl)


def material_from_state(state, position, shape=SHAPE, *, image_token=True,
                        bias_vl=True, variant=0, mutation=False,
                        early_index=False, capacity_rows=0, budget=12288,
                        residual_offset=0, norm_offset=1, state_position=None):
    """Build a step whose committed prefix is the previous response state."""
    attention = attention_numeric.material_from_state(
        state, position, shape=shape, variant=variant, mutation=mutation,
        early_index=early_index, capacity_rows=capacity_rows, budget=budget,
        residual_offset=residual_offset, norm_offset=norm_offset,
        state_position=state_position)
    return Material(attention, image_token, bias_vl)


def empty_state(shape=SHAPE):
    """Return the canonical p=0 state with every valid prefix empty."""
    return attention_numeric.empty_state(shape)


def state_from_response(response):
    """Project a success response onto the six committed state fields."""
    return attention_numeric.state_from_response(response)


def replace(material_value, **changes):
    return dataclasses.replace(material_value, **changes)


def _params(material_value):
    return impl.Ratio1BlockParams(
        attention=attention_numeric._params(material_value.attention),
        ffn=ffn_params(material_value.image_token, material_value.bias_vl),
    )


def _state(material_value):
    return attention_numeric._state(material_value.attention)


def _reference_error(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


@functools.lru_cache(maxsize=None)
def trace_reference(material_value):
    """Evaluate the reviewed Block once with trace enabled for one material."""
    try:
        result = impl._evaluate(
            material_value.attention.residual,
            material_value.attention.incoming,
            material_value.position, _state(material_value),
            _params(material_value), shape=material_value.shape,
            ffn_shape=FFN_SHAPE, observe=True,
            max_precision=material_value.budget,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _reference_error(error)}
    output = result.output
    state = output.state
    return {
        "state_position": state.next_position,
        "main_packed": tuple(state.main_packed),
        "main_scales": tuple(state.main_scales),
        "index_packed": tuple(state.index_packed),
        "index_scales": tuple(state.index_scales),
        "swa": tuple(state.swa_bf16),
        "residual": tuple(output.residual_bf16),
        "next_pre": tuple(output.next_pre_bits),
        "current_kv": tuple(output.current_kv_bf16),
        "selected": tuple(output.selection.selected),
        "pool_position": output.selection.pool.position,
        "pool_visible": output.selection.pool.visible_rows,
        "blocks": tuple(output.selection.pool.blocks),
        "seam_residual": tuple(result.attention_residual_bf16),
        "seam_pre": tuple(result.attention_pre_bits),
    }


def _run_ffn(material_value, residual, incoming):
    """Run only the reviewed FFN half on one deliberately wrong seam."""
    params = ffn_params(material_value.image_token, material_value.bias_vl)
    return impl.ffn_sublayer.ffn(
        residual, incoming, params.hc_params, params.norm_weight_bf16,
        params.gate, params.bias_bits, params.experts, params.shared_w1,
        params.shared_w2, params.shared_w3,
        image_token=params.image_token, bias_vl_bits=params.bias_vl_bits,
    )


def wrong_reference(material_value, variant):
    """Simulate one declared wiring fault after a legal Block completion.

    This is a test-side seam simulation, not a naturally reachable production
    path: only the formal result named by the variant is replaced, while the
    committed state, selection and the two actual seams stay those of the
    reviewed Block.
    """
    if variant not in WRONG_VARIANTS:
        raise AssertionError(f"unknown wrong variant {variant}")
    correct = trace_reference(material_value)
    if "error" in correct:
        raise AssertionError(
            f"wrong variant {variant} has no legal baseline: {correct['error']}")
    result = dict(correct)
    if variant == "skip-ffn":
        result["residual"] = correct["seam_residual"]
        result["next_pre"] = correct["seam_pre"]
        return result
    if variant == "wrong-returnpre":
        result["next_pre"] = correct["seam_pre"]
        return result
    if variant == "wrong-kv":
        history = tuple(material_value.attention.swa)
        if len(history) < len(correct["current_kv"]):
            raise AssertionError("wrong-kv requires a committed history row")
        result["current_kv"] = history[:len(correct["current_kv"])]
        return result
    if variant == "wrong-block-residual":
        seam = _run_ffn(
            material_value, material_value.attention.residual,
            correct["seam_pre"])
    else:
        seam = _run_ffn(
            material_value, correct["seam_residual"],
            material_value.attention.incoming)
    result["residual"] = tuple(seam.output_bf16)
    result["next_pre"] = tuple(seam.next_pre_bits)
    return result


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
    if case.variant in WRONG_VARIANTS:
        reference = wrong_reference(case.material, case.variant)
    else:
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
    hidden, _, _, head_dim, _, _, _, index_dim = material_value.shape
    rows = material_value.rows
    counts = {
        "state_position": None,
        "main_packed": rows * head_dim // 2,
        "main_scales": rows * head_dim // 16,
        "index_packed": rows * index_dim // 2,
        "index_scales": rows * index_dim // 32,
        "swa": min(rows, WINDOW - 1) * head_dim,
        "residual": MHC_COPIES * hidden,
        "next_pre": MHC_COPIES,
        "current_kv": head_dim,
        "selected": material_value.selected_capacity,
        "blocks": material_value.pool_capacity,
    }
    if trace:
        counts["seam_residual"] = MHC_COPIES * hidden
        counts["seam_pre"] = MHC_COPIES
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
    result = {"n": int(match.group(1)),
              "block_count": int(match.group(2))}
    result.update(_flags(match, 3))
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
        if name in ("selected", "blocks"):
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values
    if result["n"] != len(result["selected"]):
        raise AssertionError(f"{case.name}: n header differs from selected")
    if result["block_count"] != len(result["blocks"]):
        raise AssertionError(f"{case.name}: blocks header differs from field")
    return result


def field_equal(name, actual, expected):
    """Successful values match bitwise; no NaN exception is admitted."""
    if isinstance(expected, int) or isinstance(actual, int):
        return actual == expected
    return tuple(actual) == tuple(expected)


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "Case", "ERROR_KINDS", "FFN_SHAPE", "FLAGS",
    "MHC_COPIES", "MHC_MIX_COUNT", "MODEL_SHAPE", "OUTPUT_FIELDS",
    "SCALAR_FIELDS", "SHAPE", "STATE_FIELDS", "SUMMARY_FIELDS", "TOPK",
    "TOPK_BLOCKS", "TRACE_FIELDS", "VERSION", "WINDOW", "WRONG_VARIANTS",
    "empty_state", "expected_case", "expected_counts", "ffn_params",
    "field_equal", "hexline", "material", "material_from_state", "parse",
    "replace", "state_from_response", "strict_json_loads",
    "trace_reference", "validate_summary", "wrong_reference",
)
