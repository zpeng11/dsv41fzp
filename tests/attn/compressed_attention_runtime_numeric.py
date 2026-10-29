#!/usr/bin/env python3
"""P0053 runtime wire materials and the reviewed-reference projection.

The only numeric entry used here is ``ref.compressed_attention_runtime._evaluate``
with ``observe=True``; its trace is cached per material and projected onto both
the ordinary and observing wire responses.  Payload construction reuses the
accepted test fixture generators but never executes any older test.
"""

import dataclasses
import functools
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import test_compressed_attention as reviewed  # noqa: E402
from ref import compressed_attention_runtime as impl  # noqa: E402

MODEL_SHAPE = tuple(reviewed.MODEL_SHAPE)
SHAPE = (32, 32, 1, 64, 1, 32, 1, 64)
WIDE_SHAPE = (32, 32, 1, 96, 1, 32, 1, 96)
WINDOW = reviewed.WINDOW
TOPK = reviewed.TOPK
RATIO = 2
CONTEXT = impl._CONTEXT
VERSION = "compressed-attention-runtime-v1"

SENT8 = 0xA5
SENT16 = 0xA5A5
SENT32 = 0xA5A5A5A5
SENT_I32 = 0x5A5A5A5A

# Component fixtures use these anchor tables; the sequences below are the same
# deterministic materials as tests/attn/compressor_fixture.h and
# tests/attn/compressed_kv_fixture.h.
COMPRESSOR_ANCHORS = (
    0x3F80, 0xBF80, 0x3F33, 0xBF33, 0x3E99, 0xBE99,
    0x3F00, 0xBF00, 0x3D80, 0xBD80, 0x3FC0, 0xBFC0,
)
COMPRESSED_KV_ANCHORS = (
    0x3F80, 0xBF00, 0x3FC0, 0x0000, 0x8000, 0x3B00, 0xBB00, 0x4000,
    0xC020, 0x3F40, 0x4040, 0xC040, 0x3C40, 0xBC40, 0x4080, 0xC080,
)

ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) "
    r"state=([01]) workspace=([01]) formal=([01]) trace=([01]) tail=([01])$")
OK_PREFIX = f"{VERSION} ok"

OUTPUT_FIELDS = ("hidden", "current_kv")
STATE_FIELDS = (
    "state_position", "pending_kv", "pending_score", "main_packed",
    "main_scales", "index_packed", "index_scales", "swa",
)
TRACE_FIELDS = ("latent", "selected")
WIDTHS = {
    "state_position": 8, "pending_kv": 8, "pending_score": 8,
    "main_packed": 2, "main_scales": 2, "index_packed": 2,
    "index_scales": 2, "swa": 4, "hidden": 4, "current_kv": 4,
    "latent": 4, "selected": 8,
}

PAYLOAD_NAMES = (
    "input", "pending_kv", "pending_score", "main_packed", "main_scales",
    "index_packed", "index_scales", "swa",
    "compressor_wkv", "compressor_wgate", "compressor_norm",
    "kv_wk", "kv_k_norm", "q_norm", "kv_norm", "index_weights",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales", "wo_a",
    "index_wq_b_codes", "index_wq_b_scales", "sink",
)


def _seq(length, anchors, offset=0):
    return tuple(anchors[(index + offset) % len(anchors)]
                 for index in range(length))


def _synthetic_state(position, shape):
    _, _, _, head_dim, _, _, _, index_dim = shape
    rows = position // RATIO
    local = min(position, WINDOW - 1)
    main_packed = tuple(
        ((row * 53 + byte * 29) ^ (byte * 11)) & 0xFF
        for row in range(rows) for byte in range(head_dim // 2)
    )
    main_scales = tuple(
        118 + ((row * 3 + 1) % 5)
        for row in range(rows) for _ in range(head_dim // 16)
    )
    index_packed = tuple(
        ((row * 37 + byte * 17) ^ (byte * 5)) & 0xFF
        for row in range(rows) for byte in range(index_dim // 2)
    )
    index_scales = tuple(
        125 + ((row * 3 + 1) % 4)
        for row in range(rows) for _ in range(index_dim // 32)
    )
    swa = reviewed.local_history(local, head_dim)
    if position % RATIO:
        pending_kv = tuple(
            0x3F800000 if index % 3 == 0 else (
                0xBF000000 if index % 3 == 1 else 0x3F000000)
            for index in range(head_dim)
        )
        pending_score = tuple(
            0xBF000000 if index % 2 else 0x3F800000
            for index in range(head_dim)
        )
    else:
        pending_kv = (0,) * head_dim
        pending_score = (0,) * head_dim
    return impl.CompressedAttentionRuntimeState(
        next_position=position,
        pending_kv_bits=pending_kv,
        pending_score_bits=pending_score,
        main_packed=main_packed,
        main_scales=main_scales,
        index_packed=index_packed,
        index_scales=index_scales,
        swa_bf16=swa,
    )


def _padded(values, used_rows, capacity_rows, row_bytes, sentinel):
    used = used_rows * row_bytes
    needed = capacity_rows * row_bytes
    if len(values) < used:
        raise ValueError("state payload is shorter than its valid history")
    prefix = tuple(values[:min(used, needed)])
    return prefix + (sentinel,) * (needed - len(prefix))


def _attention_fields(shape):
    params = reviewed.params(tuple(shape))
    return {
        "q_norm": tuple(params.q_norm_weight_bf16),
        "kv_norm": tuple(params.kv_norm_weight_bf16),
        "index_weights": tuple(params.indexer.weights_proj_bf16),
        "wq_a_codes": tuple(params.wq_a.w_codes),
        "wq_a_scales": tuple(params.wq_a.scale_b),
        "wq_b_codes": tuple(params.wq_b.w_codes),
        "wq_b_scales": tuple(params.wq_b.scale_b),
        "wkv_codes": tuple(params.wkv.w_codes),
        "wkv_scales": tuple(params.wkv.scale_b),
        "wo_b_codes": tuple(params.wo_b.w_codes),
        "wo_b_scales": tuple(params.wo_b.scale_b),
        "wo_a": tuple(params.wo_a.weight_bf16),
        "index_wq_b_codes": tuple(params.indexer.wq_b.w_codes),
        "index_wq_b_scales": tuple(params.indexer.wq_b.scale_b),
        "sink": tuple(params.sink_bits),
    }


def _state_key(state):
    return (
        state.next_position,
        tuple(state.pending_kv_bits), tuple(state.pending_score_bits),
        tuple(state.main_packed), tuple(state.main_scales),
        tuple(state.index_packed), tuple(state.index_scales),
        tuple(state.swa_bf16),
    )


@dataclasses.dataclass(frozen=True)
class Material:
    shape: tuple
    position: int
    capacity_rows: int
    budget: int
    state: object
    input: tuple
    compressor_wkv: tuple
    compressor_wgate: tuple
    compressor_norm: tuple
    kv_wk: tuple
    kv_k_norm: tuple
    q_norm: tuple
    kv_norm: tuple
    index_weights: tuple
    wq_a_codes: tuple
    wq_a_scales: tuple
    wq_b_codes: tuple
    wq_b_scales: tuple
    wkv_codes: tuple
    wkv_scales: tuple
    wo_b_codes: tuple
    wo_b_scales: tuple
    wo_a: tuple
    index_wq_b_codes: tuple
    index_wq_b_scales: tuple
    sink: tuple

    @property
    def history_rows(self):
        return self.position // RATIO

    @property
    def next_rows(self):
        return (self.position + 1) // RATIO

    @property
    def local_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def local_rows_after(self):
        return min(self.position + 1, WINDOW - 1)

    @property
    def selected_rows(self):
        return min(TOPK, self.next_rows)

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def state_payloads(self):
        head_dim, index_dim = self.shape[3], self.shape[7]
        return (
            _padded(self.state.main_packed, self.history_rows,
                    self.capacity_rows, head_dim // 2, SENT8),
            _padded(self.state.main_scales, self.history_rows,
                    self.capacity_rows, head_dim // 16, SENT8),
            _padded(self.state.index_packed, self.history_rows,
                    self.capacity_rows, index_dim // 2, SENT8),
            _padded(self.state.index_scales, self.history_rows,
                    self.capacity_rows, index_dim // 32, SENT8),
        )

    def segments(self):
        main_packed, main_scales, index_packed, index_scales = (
            self.state_payloads())
        return (
            ("input", self.input, 4),
            ("pending_kv", self.state.pending_kv_bits, 8),
            ("pending_score", self.state.pending_score_bits, 8),
            ("main_packed", main_packed, 2),
            ("main_scales", main_scales, 2),
            ("index_packed", index_packed, 2),
            ("index_scales", index_scales, 2),
            ("swa", self.state.swa_bf16, 4),
            ("compressor_wkv", self.compressor_wkv, 4),
            ("compressor_wgate", self.compressor_wgate, 4),
            ("compressor_norm", self.compressor_norm, 4),
            ("kv_wk", self.kv_wk, 4),
            ("kv_k_norm", self.kv_k_norm, 4),
            ("q_norm", self.q_norm, 4),
            ("kv_norm", self.kv_norm, 4),
            ("index_weights", self.index_weights, 4),
            ("wq_a_codes", self.wq_a_codes, 2),
            ("wq_a_scales", self.wq_a_scales, 2),
            ("wq_b_codes", self.wq_b_codes, 2),
            ("wq_b_scales", self.wq_b_scales, 2),
            ("wkv_codes", self.wkv_codes, 2),
            ("wkv_scales", self.wkv_scales, 2),
            ("wo_b_codes", self.wo_b_codes, 2),
            ("wo_b_scales", self.wo_b_scales, 2),
            ("wo_a", self.wo_a, 4),
            ("index_wq_b_codes", self.index_wq_b_codes, 2),
            ("index_wq_b_scales", self.index_wq_b_scales, 2),
            ("sink", self.sink, 8),
        )

    def params(self):
        hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = (
            self.shape)
        attention = impl.CompressedAttentionParams(
            wq_a=impl.FP8Matrix(q_rank, hidden, self.wq_a_codes,
                                self.wq_a_scales),
            q_norm_weight_bf16=self.q_norm,
            wq_b=impl.FP8Matrix(heads * head_dim, q_rank, self.wq_b_codes,
                                self.wq_b_scales),
            wkv=impl.FP8Matrix(head_dim, hidden, self.wkv_codes,
                               self.wkv_scales),
            kv_norm_weight_bf16=self.kv_norm,
            indexer=impl.FullIndexerParams(
                impl.FP8Matrix(index_heads * index_dim, q_rank,
                               self.index_wq_b_codes,
                               self.index_wq_b_scales),
                self.index_weights,
            ),
            wo_a=impl.Bf16GroupedMatrix(groups, o_rank,
                                        heads * head_dim // groups, self.wo_a),
            wo_b=impl.FP8Matrix(hidden, groups * o_rank, self.wo_b_codes,
                                self.wo_b_scales),
            sink_bits=self.sink,
        )
        return impl.CompressedAttentionRuntimeParams(
            compressor=impl.CompressorParams(
                self.compressor_wkv, self.compressor_wgate,
                self.compressor_norm),
            compressed_kv=impl.CompressedKvParams(
                self.kv_wk, self.kv_k_norm),
            attention=attention,
        )


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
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
            f"{VERSION} op=step shape={material.token()} "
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


def _build_material(shape, position, capacity_arg, budget, state_key):
    shape = tuple(shape)
    hidden, _, _, head_dim, _, _, index_heads, index_dim = shape
    state = (impl.CompressedAttentionRuntimeState(
        next_position=state_key[0],
        pending_kv_bits=state_key[1],
        pending_score_bits=state_key[2],
        main_packed=state_key[3],
        main_scales=state_key[4],
        index_packed=state_key[5],
        index_scales=state_key[6],
        swa_bf16=state_key[7],
    ) if state_key is not None else _synthetic_state(position, shape))
    capacity = ((position + 1) // RATIO if capacity_arg == 0
                else capacity_arg)
    fields = _attention_fields(shape)
    return Material(
        shape=shape,
        position=position,
        capacity_rows=capacity,
        budget=budget,
        state=state,
        input=reviewed.sequence(
            hidden, reviewed.INPUT_ANCHORS, position % len(reviewed.INPUT_ANCHORS)),
        compressor_wkv=_seq(head_dim * hidden, COMPRESSOR_ANCHORS, 1),
        compressor_wgate=_seq(head_dim * hidden, COMPRESSOR_ANCHORS, 5),
        compressor_norm=_seq(head_dim, COMPRESSOR_ANCHORS, 7),
        kv_wk=_seq(index_dim * head_dim, COMPRESSED_KV_ANCHORS, 1),
        kv_k_norm=_seq(index_dim, COMPRESSED_KV_ANCHORS, 2),
        q_norm=fields["q_norm"],
        kv_norm=fields["kv_norm"],
        index_weights=fields["index_weights"],
        wq_a_codes=fields["wq_a_codes"],
        wq_a_scales=fields["wq_a_scales"],
        wq_b_codes=fields["wq_b_codes"],
        wq_b_scales=fields["wq_b_scales"],
        wkv_codes=fields["wkv_codes"],
        wkv_scales=fields["wkv_scales"],
        wo_b_codes=fields["wo_b_codes"],
        wo_b_scales=fields["wo_b_scales"],
        wo_a=fields["wo_a"],
        index_wq_b_codes=fields["index_wq_b_codes"],
        index_wq_b_scales=fields["index_wq_b_scales"],
        sink=fields["sink"],
    )


@functools.lru_cache(maxsize=None)
def _material(shape, position, capacity_arg, budget, state_key):
    return _build_material(shape, position, capacity_arg, budget, state_key)


def material(shape=SHAPE, position=3, *, capacity_rows=0, budget=12288):
    """Return one deterministic synthetic-state material (cached)."""
    return _material(tuple(shape), position, capacity_rows, budget, None)


def material_from_state(state, position, shape=SHAPE, *, capacity_rows=0,
                        budget=12288):
    """Build a material whose state is the supplied valid-prefix payload."""
    if state.next_position != position:
        raise ValueError("state.next_position must equal position")
    return _material(tuple(shape), position, capacity_rows, budget,
                     _state_key(state))


def replace_state(material_value, state):
    return material_from_state(
        state, material_value.position, material_value.shape,
        capacity_rows=material_value.capacity_rows, budget=material_value.budget)


def _error_kind(error):
    if isinstance(error, OverflowError):
        return "overflow_error"
    if isinstance(error, ArithmeticError):
        return "runtime_error"
    return "invalid_argument"


@functools.lru_cache(maxsize=None)
def _trace_reference(material_value):
    try:
        result = impl._evaluate(
            material_value.input, material_value.position, material_value.state,
            material_value.params(), shape=material_value.shape,
            max_precision=material_value.budget, observe=True,
        )
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _error_kind(error)}
    return {
        "state": result.output.state,
        "hidden": tuple(result.output.hidden_bf16),
        "current_kv": tuple(result.output.current_kv_bf16),
        "latent": (None if result.latent_bf16 is None
                   else tuple(result.latent_bf16)),
        "selected": tuple(result.selected),
    }


def trace_reference(material_value):
    """Evaluate the reviewed runtime core once with trace enabled."""
    return _trace_reference(material_value)


def state_from_payload(payload):
    """Build a valid-prefix state from an expected or wire response mapping."""
    return impl.CompressedAttentionRuntimeState(
        next_position=payload["state_position"],
        pending_kv_bits=tuple(payload["pending_kv"]),
        pending_score_bits=tuple(payload["pending_score"]),
        main_packed=tuple(payload["main_packed"]),
        main_scales=tuple(payload["main_scales"]),
        index_packed=tuple(payload["index_packed"]),
        index_scales=tuple(payload["index_scales"]),
        swa_bf16=tuple(payload["swa"]),
    )


def state_from_expected(expected):
    return state_from_payload(expected)


def state_from_response(response):
    return state_from_payload(response)


def empty_state(shape=SHAPE):
    return _synthetic_state(0, tuple(shape))


def expected_case(case):
    """Project the cached trace onto one ordinary or observing expectation."""
    if case.expected_error is not None:
        return {
            "error": case.expected_error,
            "state": 0,
            "workspace": 0 if case.external else None,
            "formal": 0,
            "trace": 0,
            "tail": 1,
        }
    reference = trace_reference(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the runtime reference: "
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
    }
    if case.trace:
        expected["latent"] = (() if reference["latent"] is None
                              else reference["latent"])
        expected["selected"] = reference["selected"]
    return expected


def expected_counts(material_value, trace):
    hidden, _, _, head_dim, _, _, _, index_dim = material_value.shape
    counts = {
        "state_position": 1,
        "pending_kv": head_dim,
        "pending_score": head_dim,
        "main_packed": material_value.next_rows * head_dim // 2,
        "main_scales": material_value.next_rows * head_dim // 16,
        "index_packed": material_value.next_rows * index_dim // 2,
        "index_scales": material_value.next_rows * index_dim // 32,
        "swa": material_value.local_rows_after * head_dim,
        "hidden": hidden,
        "current_kv": head_dim,
    }
    if trace:
        counts["latent"] = head_dim if material_value.position % RATIO else 0
        counts["selected"] = material_value.selected_rows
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
    names = list(STATE_FIELDS) + list(OUTPUT_FIELDS)
    if case.trace:
        names += list(TRACE_FIELDS)
    if len(segments) - 1 != len(names):
        raise AssertionError(f"{case.name}: response field count differs")
    counts = expected_counts(case.material, case.trace)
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
        if name == "selected":
            values = tuple(value - (1 << 32) if value & 0x80000000 else value
                           for value in values)
        if len(values) != counts[name]:
            raise AssertionError(
                f"{case.name}: {name} count {len(values)} != {counts[name]}")
        result[name] = values[0] if name == "state_position" else values
    result["tail"] = tail
    return result


__all__ = (
    "CONTEXT", "Case", "ERROR_KINDS", "MODEL_SHAPE", "Material",
    "OUTPUT_FIELDS", "PAYLOAD_NAMES", "RATIO", "SHAPE", "STATE_FIELDS",
    "TOPK", "TRACE_FIELDS", "VERSION", "WIDE_SHAPE", "WINDOW",
    "expected_case", "expected_counts", "hexline", "material",
    "material_from_state", "parse", "replace_state", "state_from_expected",
    "state_from_payload", "state_from_response", "empty_state",
    "trace_reference",
)
