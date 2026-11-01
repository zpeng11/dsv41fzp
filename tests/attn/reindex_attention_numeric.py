#!/usr/bin/env python3
"""P0059 Reindex main-attention wire materials and reviewed-reference projection.

Numeric truth comes only from the reviewed upper reference
``ref.reindex_attention._reindex_attention(..., trace=True)``.  One trace
evaluation is cached per material and projected onto both the ordinary and trace
wire responses and every configured executor; no executor triggers a second
numeric evaluation.  Material construction reuses only the accepted P0059
fixture encodings (``reindex_attention_fixture.fixture``), never its independent
expectation module.

The C++ executor owns the ``reindex-attention-v1`` syntax; this module is the
single Python place that knows it.  The request carries the explicit pool
position, visible-row count and block ids as inputs.  The five formal outputs
(hidden, current_kv, selected, selection_position, selection_visible) and the
six trace fields are checked by exact length, field order and bit width.  The
pool itself is never an output.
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

import reindex_attention_fixture as reviewed  # noqa: E402
from ref import reindex_attention as impl  # noqa: E402

MODEL_SHAPE = tuple(reviewed.MODEL_SHAPE)
SHAPE = tuple(reviewed.SHAPE)
LARGE_SHAPE = tuple(reviewed.LARGE_SHAPE)
WIDE_SHAPE = (32, 32, 2, 96, 2, 32, 2, 96)
WINDOW = 128
TOPK = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048
CONTEXT = impl._CONTEXT
VERSION = "reindex-attention-v1"
MAX_REQUEST_BYTES = 1 << 30

OUTPUT_FIELDS = (
    "hidden", "current_kv", "selected", "selection_position",
    "selection_visible",
)
TRACE_FIELDS = (
    "qr", "rotated_q", "candidates", "indices", "attention", "inverse",
)
PAYLOAD_NAMES = (
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "q_norm", "kv_norm", "index_weights", "wq_a_codes",
    "wq_a_scales", "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales",
    "wo_b_codes", "wo_b_scales", "wo_a", "index_wq_b_codes",
    "index_wq_b_scales", "sink", "blocks",
)
ERROR_KINDS = ("invalid_argument", "runtime_error", "overflow_error")
SCALAR_FIELDS = frozenset(("selection_position", "selection_visible"))
WIDTHS = {
    "hidden": 4, "current_kv": 4, "selected": 8,
    "qr": 4, "rotated_q": 4, "candidates": 4, "indices": 8,
    "attention": 4, "inverse": 4,
}
FLAGS = (
    "workspace_changed", "formal_changed", "trace_changed",
    "readonly_changed", "tail_intact", "mxcsr_changed",
)
_ERROR_FLAGS = " ".join(rf"{name}=([01])" for name in FLAGS)
_OK_FLAGS = " ".join(rf"{name}=([01])" for name in FLAGS)
ERROR_RE = re.compile(
    rf"^{re.escape(VERSION)} err "
    r"(invalid_argument|runtime_error|overflow_error) " + _ERROR_FLAGS + r"$")
OK_RE = re.compile(
    rf"^{re.escape(VERSION)} ok n=(0|[1-9][0-9]*) " + _OK_FLAGS + r"$")


def hexline(values, width):
    """Reject an out-of-range value before any narrowing to the wire width."""
    limit = 1 << (4 * width)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or \
                not 0 <= value < limit:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
    return "".join(f"{value:0{width}x}" for value in values)


def is_bf16_nan(bits):
    return (isinstance(bits, int) and not isinstance(bits, bool) and
            0 <= bits <= 0xFFFF and
            (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0)


@dataclasses.dataclass(frozen=True)
class Material:
    """Every read-only payload of one Reindex main-attention call."""

    shape: tuple
    position: int
    pool_position: int
    pool_visible: int
    input: tuple
    swa: tuple
    main_packed: tuple
    main_scales: tuple
    index_packed: tuple
    index_scales: tuple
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
    blocks: tuple
    budget: int = 12288

    @property
    def rows(self):
        return self.position + 1

    @property
    def local_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def source_rows(self):
        return self.local_rows + 1

    @property
    def selected_capacity(self):
        return min(TOPK, self.rows)

    @property
    def pool_capacity(self):
        return min(TOPK_BLOCKS,
                   (self.rows + BLOCK_SIZE - 1) // BLOCK_SIZE)

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def segments(self):
        return (
            ("input", self.input, 4),
            ("swa", self.swa, 4),
            ("main_packed", self.main_packed, 2),
            ("main_scales", self.main_scales, 2),
            ("index_packed", self.index_packed, 2),
            ("index_scales", self.index_scales, 2),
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
            ("blocks", tuple(value & 0xFFFFFFFF for value in self.blocks), 8),
        )


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    material: Material
    trace: bool = False
    variant: str = "correct"
    expected_error: object = None
    external: bool = True
    call_position: object = None
    numeric: bool = True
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
            f"position={self.position} pool_position={material.pool_position} "
            f"pool_visible={material.pool_visible} trace={int(self.trace)} "
            f"variant={self.variant} budget={material.budget}")
        payload = " ; ".join(
            f"{name}={hexline(values, width)}"
            for name, values, width in material.segments())
        return header + " : " + payload


def _from_parts(shape, position, x, history, pool, params, budget=12288):
    return Material(
        shape=tuple(shape),
        position=position,
        pool_position=pool.position,
        pool_visible=pool.visible_rows,
        input=tuple(x),
        swa=tuple(history.swa_bf16),
        main_packed=tuple(history.main_packed),
        main_scales=tuple(history.main_scales),
        index_packed=tuple(history.index.packed),
        index_scales=tuple(history.index.scales),
        q_norm=tuple(params.q_norm_weight_bf16),
        kv_norm=tuple(params.kv_norm_weight_bf16),
        index_weights=tuple(params.indexer.weights_proj_bf16),
        wq_a_codes=tuple(params.wq_a.w_codes),
        wq_a_scales=tuple(params.wq_a.scale_b),
        wq_b_codes=tuple(params.wq_b.w_codes),
        wq_b_scales=tuple(params.wq_b.scale_b),
        wkv_codes=tuple(params.wkv.w_codes),
        wkv_scales=tuple(params.wkv.scale_b),
        wo_b_codes=tuple(params.wo_b.w_codes),
        wo_b_scales=tuple(params.wo_b.scale_b),
        wo_a=tuple(params.wo_a.weight_bf16),
        index_wq_b_codes=tuple(params.indexer.wq_b.w_codes),
        index_wq_b_scales=tuple(params.indexer.wq_b.scale_b),
        sink=tuple(params.sink_bits),
        blocks=tuple(pool.blocks),
        budget=budget,
    )


@functools.lru_cache(maxsize=None)
def _material(shape, position, zero, mutation, early_index, offset, blocks,
              budget):
    x, _, history, pool, params = reviewed.fixture(
        position, shape=shape, zero=zero, mutation=mutation,
        early_index=early_index, offset=offset, blocks=blocks)
    return _from_parts(shape, position, x, history, pool, params, budget)


def material(shape=SHAPE, position=3, *, zero=False, mutation=False,
             early_index=False, offset=0, blocks=None, budget=12288):
    """Return one deterministic material (cached by every encoding input)."""
    blocks = None if blocks is None else tuple(blocks)
    return _material(tuple(shape), position, zero, mutation, early_index,
                     offset, blocks, budget)


def extreme_material(shape=SHAPE, position=3):
    """Return the accepted legal Inf/NaN output-projection probe."""
    base = material(shape=shape, position=position)
    hidden, _, _, _, groups, o_rank, _, _ = base.shape
    width = groups * o_rank
    positive = (0x7E,) * width
    mixed = tuple(0x7E if column < width // 2 else 0xFE
                  for column in range(width))
    codes = []
    for row in range(hidden):
        if row == 0:
            codes.extend(positive)
        elif row == 1:
            codes.extend(mixed)
        else:
            codes.extend(base.wo_b_codes[row * width:(row + 1) * width])
    return dataclasses.replace(
        base, wo_b_codes=tuple(codes),
        wo_b_scales=(0xFE,) * len(base.wo_b_scales))


def replace(material_value, **changes):
    return dataclasses.replace(material_value, **changes)


def _poison_outside(history, blocks, shape):
    """Make every excluded pool row illegal; only the pool is ever read."""
    hidden_rows = history.main_scales
    index_scales = history.index.scales
    _, _, _, head_dim, _, _, _, index_dim = shape
    main_stride = head_dim // 16
    index_stride = index_dim // 32
    slots = tuple(
        slot
        for block in blocks
        for slot in range(block * BLOCK_SIZE,
                          min((block + 1) * BLOCK_SIZE, HISTORY_ROWS))
    )
    inside = frozenset(slots)
    main = list(hidden_rows)
    index = list(index_scales)
    for row in range(len(main) // main_stride):
        if row not in inside:
            base = row * main_stride
            main[base:base + main_stride] = [0x7F] * main_stride
    for row in range(len(index) // index_stride):
        if row not in inside:
            base = row * index_stride
            index[base:base + index_stride] = [0xFF] * index_stride
    return dataclasses.replace(
        history, main_scales=tuple(main),
        index=dataclasses.replace(history.index, scales=tuple(index)))


HISTORY_ROWS = 16386


@functools.lru_cache(maxsize=1)
def noncontiguous_material():
    """One real cropped N=16386 pool whose excluded rows are illegal.

    The excluded first block (global slots 0..7) is outside the pool and carries
    an illegal main scale and an impossible index scale.  The upper reference
    still evaluates the actual query and every pooled score because it only
    reads, validates and reconstructs the 16378 pooled rows.
    """
    shape = LARGE_SHAPE
    position = HISTORY_ROWS - 1
    blocks = tuple(range(1, 2049))
    x, _, history, pool, params = reviewed.fixture(
        position, shape=shape, zero=True, blocks=blocks)
    history = _poison_outside(history, blocks, shape)
    params = dataclasses.replace(params,
                                 indexer=reviewed.zero_indexer(shape))
    return _from_parts(shape, position, x, history, pool, params)


@functools.lru_cache(maxsize=1)
def guarded_material():
    """Same payload, but the excluded block is 1024 (page-aligned payload).

    Block 0 is inside this pool, so the two poisoned outside rows are restored
    to the legal zero-material encodings; the excluded block itself stays valid
    and is never read by the production call.
    """
    base = noncontiguous_material()
    blocks = tuple(block for block in range(2049) if block != 1024)
    main = list(base.main_scales)
    index = list(base.index_scales)
    main[:8 * (base.shape[3] // 16)] = [0x38] * (8 * (base.shape[3] // 16))
    index[:8 * (base.shape[7] // 32)] = [0x7F] * (8 * (base.shape[7] // 32))
    return dataclasses.replace(
        base, blocks=blocks, main_scales=tuple(main),
        index_scales=tuple(index))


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
        wq_a=impl.FP8Matrix(
            q_rank, hidden, material_value.wq_a_codes,
            material_value.wq_a_scales),
        q_norm_weight_bf16=material_value.q_norm,
        wq_b=impl.FP8Matrix(
            heads * head_dim, q_rank, material_value.wq_b_codes,
            material_value.wq_b_scales),
        wkv=impl.FP8Matrix(
            head_dim, hidden, material_value.wkv_codes,
            material_value.wkv_scales),
        kv_norm_weight_bf16=material_value.kv_norm,
        indexer=impl.FullIndexerParams(
            impl.FP8Matrix(
                index_heads * index_dim, q_rank,
                material_value.index_wq_b_codes,
                material_value.index_wq_b_scales),
            material_value.index_weights),
        wo_a=impl.Bf16GroupedMatrix(
            groups, o_rank, heads * head_dim // groups,
            material_value.wo_a),
        wo_b=impl.FP8Matrix(
            hidden, middle, material_value.wo_b_codes,
            material_value.wo_b_scales),
        sink_bits=material_value.sink,
    )


def _history(material_value):
    return impl.ReindexAttentionHistory(
        material_value.swa,
        material_value.main_packed,
        material_value.main_scales,
        impl.FullIndexerHistory(
            material_value.index_packed, material_value.index_scales),
    )


def _pool(material_value):
    return impl.CandidatePool(
        material_value.pool_position, material_value.pool_visible,
        material_value.blocks)


def invoke(material_value, *, observe):
    """Call only the reviewed composition core, never the independent oracle."""
    return impl._reindex_attention(
        material_value.input, material_value.position,
        _history(material_value), _pool(material_value),
        _params(material_value),
        shape=material_value.shape, max_precision=material_value.budget,
        trace=observe,
    )


_TRACE_ATTRIBUTES = (
    ("qr", "qr_bf16"),
    ("rotated_q", "rotated_q_bf16"),
    ("candidates", "candidates_bf16"),
    ("indices", "indices"),
    ("attention", "attention_bf16"),
    ("inverse", "inverse_bf16"),
)


def _trace_observation(result):
    return {name: tuple(getattr(result, attribute))
            for name, attribute in _TRACE_ATTRIBUTES}


@functools.lru_cache(maxsize=None)
def trace_reference(material_value):
    """Evaluate the reviewed core once with trace enabled for one material."""
    try:
        result = invoke(material_value, observe=True)
    except (TypeError, ValueError, ArithmeticError, OverflowError) as error:
        return {"error": _reference_error(error)}
    selection = result.output.selection
    expected = {
        "hidden": tuple(result.output.hidden_bf16),
        "current_kv": tuple(result.output.current_kv_bf16),
        "selected": tuple(selection.selected),
        "selection_position": selection.position,
        "selection_visible": selection.visible_rows,
    }
    expected.update(_trace_observation(result))
    return expected


def expected_case(case):
    """Project the cached trace onto one ordinary or trace wire expectation."""
    if case.expected_error is not None:
        return {
            "error": case.expected_error,
            "workspace_changed": 0 if case.external else None,
            "formal_changed": 0,
            "trace_changed": 0,
        }
    if not case.numeric:
        raise AssertionError(f"{case.name}: case has no numeric expectation")
    reference = trace_reference(case.material)
    if "error" in reference:
        raise AssertionError(
            f"{case.name}: success case rejected by the upper reference: "
            f"{reference['error']}")
    expected = {}
    for name in OUTPUT_FIELDS:
        expected[name] = reference[name]
    if case.trace:
        for name in TRACE_FIELDS:
            expected[name] = reference[name]
    return expected


def expected_counts(material_value, trace):
    shape = material_value.shape
    hidden, q_rank, heads, head_dim, _, _, _, _ = shape
    local = material_value.local_rows
    source_rows = local + 1
    selected = material_value.selected_capacity
    local_slots = 1 if material_value.position == 0 else WINDOW
    counts = {
        "hidden": hidden,
        "current_kv": head_dim,
        "selected": selected,
    }
    if trace:
        counts.update({
            "qr": q_rank,
            "rotated_q": heads * head_dim,
            "candidates": (source_rows + selected) * head_dim,
            "indices": local_slots + selected,
            "attention": heads * head_dim,
            "inverse": heads * head_dim,
        })
    return counts


def pool_slots(material_value):
    """Expand the request pool exactly as the reference contract does."""
    rows = material_value.rows
    return tuple(
        slot
        for block in material_value.blocks
        for slot in range(block * BLOCK_SIZE,
                          min((block + 1) * BLOCK_SIZE, rows))
    )


def _flags(match, offset):
    return {name: int(match.group(offset + index))
            for index, name in enumerate(FLAGS)}


def parse(case, line):
    """Parse one executor line, checking header flags, field order and width."""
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
    names = list(OUTPUT_FIELDS) + (list(TRACE_FIELDS) if case.trace else [])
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
        if name in ("selected", "indices"):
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
    "BLOCK_SIZE", "CONTEXT", "Case", "ERROR_KINDS", "FLAGS", "LARGE_SHAPE",
    "MAX_REQUEST_BYTES", "MODEL_SHAPE", "Material", "OUTPUT_FIELDS", "PAYLOAD_NAMES", "SCALAR_FIELDS", "SHAPE",
    "TOPK", "TOPK_BLOCKS", "TRACE_FIELDS", "VERSION", "WIDE_SHAPE", "WINDOW",
    "expected_case", "expected_counts", "extreme_material", "field_equal",
    "guarded_material", "hexline", "invoke", "is_bf16_nan", "material",
    "noncontiguous_material", "parse", "pool_slots", "replace",
    "trace_reference",
)
