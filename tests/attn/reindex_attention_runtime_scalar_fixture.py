#!/usr/bin/env python3
"""P0062 material encoding for the Reindex runtime-step scalar wire.

Only material is encoded here: one fixed-model prefix, the caller-owned local
window, the passive shared main/index rows, the source-layer ``CandidatePool``
block ids and the component parameters.  No projection, retrieval, attention
or state rule is evaluated.

The accepted ratio-1 attention fixture supplies the audited x/history/weight
encoding and the accepted Reindex-indexer fixture validates the block pool.
Their import closure defines independent expectation helpers, but this module
never calls an expectation function and never imports the reference runtime.
The reviewed runtime reference is executed exactly once per material by
``reindex_attention_runtime_scalar_numeric``.

Wire payload order (``reindex-runtime-v1``)::

    input swa main_packed main_scales index_packed index_scales q_norm
    kv_norm index_weights wq_a_codes wq_a_scales wq_b_codes wq_b_scales
    wkv_codes wkv_scales wo_b_codes wo_b_scales wo_a index_wq_b_codes
    index_wq_b_scales sink blocks
"""

import dataclasses
import functools
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "tests" / "quant", ROOT / "tests" / "core",
               ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import ratio1_attention_fixture as attention_fixture  # noqa: E402
import reindex_indexer_fixture as pool_fixture  # noqa: E402
from ref import reindex_attention as attention_impl  # noqa: E402

MODEL_SHAPE = tuple(attention_fixture.MODEL_SHAPE)
SHAPE = tuple(attention_fixture.SHAPE)
WIDE_SHAPE = (32, 32, 2, 96, 2, 32, 2, 96)
HEAD1_64_SHAPE = (32, 32, 1, 64, 2, 32, 1, 64)
HEAD1_96_SHAPE = (32, 32, 1, 96, 2, 32, 1, 96)
HEAD2_64_SHAPE = (32, 32, 2, 64, 2, 32, 2, 64)
HEAD2_96_SHAPE = WIDE_SHAPE
WINDOW = attention_impl._WINDOW
TOPK = attention_impl._TOPK if hasattr(attention_impl, "_TOPK") else 512
BLOCK_SIZE = pool_fixture.BLOCK_SIZE
TOPK_BLOCKS = pool_fixture.TOPK_BLOCKS
CONTEXT = attention_impl._CONTEXT

DEFAULT_BUDGET = 12288
TAIL_FILL = 0xA5A5
POISON_FILL = 0x7F7F

PAYLOAD_NAMES = (
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "q_norm", "kv_norm", "index_weights", "wq_a_codes",
    "wq_a_scales", "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales",
    "wo_b_codes", "wo_b_scales", "wo_a", "index_wq_b_codes",
    "index_wq_b_scales", "sink", "blocks",
)
PAYLOAD_WIDTHS = (
    4, 4, 2, 2, 2, 2, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 4, 2, 2, 8, 8,
)


def div_ceil(value, divisor):
    return value // divisor + (value % divisor != 0)


def default_blocks(position):
    """Return the accepted full or cropped block-id sequence for ``position``."""
    rows = position + 1
    count = div_ceil(rows, BLOCK_SIZE)
    limit = min(TOPK_BLOCKS, count)
    if limit == count:
        return tuple(range(count))
    return tuple(range(limit - 1)) + (count - 1,)


def default_capacity_rows(position):
    """Capacity rows used by the wire: new visible window plus two tail rows."""
    rows = min(max(position + 1, 4), WINDOW - 1)
    return rows + 2


def hexline(values, width):
    """Encode values as lowercase contiguous hex; signed int32 wraps."""
    limit = 1 << (4 * width)
    parts = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"payload value {value!r} is not an integer")
        if width == 8 and -(1 << 31) <= value < 0:
            value &= 0xFFFFFFFF
        elif not 0 <= value < limit:
            raise ValueError(
                f"payload value {value!r} does not fit {width} hex digits")
        parts.append(f"{value:0{width}x}")
    return "".join(parts)


def _tuple(value):
    return tuple(int(item) for item in value)


@dataclass(frozen=True)
class Material:
    """Every wire payload plus the logical committed state of one step."""

    shape: tuple
    position: int
    state_position: int
    capacity_rows: int
    tail_fill: int
    input: tuple
    window: tuple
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
    budget: int = DEFAULT_BUDGET
    pool_valid: bool = True
    note: str = ""

    @property
    def rows(self):
        return self.position + 1

    @property
    def old_rows(self):
        return min(self.position, WINDOW - 1)

    @property
    def next_local(self):
        return min(self.position + 1, WINDOW - 1)

    @property
    def selected_capacity(self):
        return min(TOPK, self.rows)

    @property
    def block_count(self):
        return div_ceil(self.rows, BLOCK_SIZE)

    @property
    def pool_capacity(self):
        return min(TOPK_BLOCKS, self.block_count)

    @property
    def state_swa(self):
        return self.window[:self.old_rows * self.shape[3]]

    def token(self):
        return "x".join(str(value) for value in self.shape)

    def segments(self):
        head_dim, index_dim = self.shape[3], self.shape[7]
        return (
            ("input", self.input, 4),
            ("swa", self.window, 4),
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
            ("blocks", self.blocks, 8),
        )


def _validated_blocks(position, blocks, pool_valid):
    if blocks is None:
        return default_blocks(position)
    blocks = tuple(int(block) for block in blocks)
    if pool_valid:
        # The accepted helper checks count, range, uniqueness and latest block.
        return tuple(pool_fixture.make_pool(position, blocks=blocks).blocks)
    return blocks


@functools.lru_cache(maxsize=None)
def _material(shape, position, state_position, capacity_rows, tail_fill,
              zero, mutation, early_index, offset, blocks, budget,
              pool_valid, note):
    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = \
        shape
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    if capacity_rows < 1:
        raise ValueError("capacity_rows must be positive")
    old_rows = min(position, WINDOW - 1)
    if capacity_rows < old_rows:
        raise ValueError("capacity_rows cannot hide the committed prefix")
    base_x, _, history, params = attention_fixture.fixture(
        position, shape=shape, zero=zero, mutation=mutation,
        early_index=early_index, offset=offset)
    prefix = _tuple(history.swa_bf16)
    expected = old_rows * head_dim
    if len(prefix) != expected:
        raise AssertionError("history prefix length does not match position")
    window = prefix + (tail_fill,) * (capacity_rows * head_dim - expected)
    resolved_blocks = _validated_blocks(position, blocks, pool_valid)
    return Material(
        shape=tuple(shape),
        position=position,
        state_position=state_position,
        capacity_rows=capacity_rows,
        tail_fill=tail_fill,
        input=_tuple(base_x),
        window=window,
        main_packed=_tuple(history.main_packed),
        main_scales=_tuple(history.main_scales),
        index_packed=_tuple(history.index.packed),
        index_scales=_tuple(history.index.scales),
        q_norm=_tuple(params.q_norm_weight_bf16),
        kv_norm=_tuple(params.kv_norm_weight_bf16),
        index_weights=_tuple(params.indexer.weights_proj_bf16),
        wq_a_codes=_tuple(params.wq_a.w_codes),
        wq_a_scales=_tuple(params.wq_a.scale_b),
        wq_b_codes=_tuple(params.wq_b.w_codes),
        wq_b_scales=_tuple(params.wq_b.scale_b),
        wkv_codes=_tuple(params.wkv.w_codes),
        wkv_scales=_tuple(params.wkv.scale_b),
        wo_b_codes=_tuple(params.wo_b.w_codes),
        wo_b_scales=_tuple(params.wo_b.scale_b),
        wo_a=_tuple(params.wo_a.weight_bf16),
        index_wq_b_codes=_tuple(params.indexer.wq_b.w_codes),
        index_wq_b_scales=_tuple(params.indexer.wq_b.scale_b),
        sink=_tuple(params.sink_bits),
        blocks=resolved_blocks,
        budget=int(budget),
        pool_valid=pool_valid,
        note=note,
    )


def material(shape=SHAPE, position=3, *, state_position=None,
             capacity_rows=None, tail_fill=TAIL_FILL, zero=False,
             mutation=False, early_index=False, offset=0, blocks=None,
             budget=DEFAULT_BUDGET, pool_valid=True, note=""):
    """Return one deterministic material (cached by every encoding input)."""
    shape = tuple(int(value) for value in shape)
    if state_position is None:
        state_position = position
    if capacity_rows is None:
        capacity_rows = default_capacity_rows(position)
    return _material(
        shape, int(position), int(state_position), int(capacity_rows),
        int(tail_fill), bool(zero), bool(mutation), bool(early_index),
        int(offset), None if blocks is None else tuple(blocks), int(budget),
        bool(pool_valid), note,
    )


def material_from_state(state, position, shape=SHAPE, *, capacity_rows=None,
                        tail_fill=TAIL_FILL, zero=False, mutation=False,
                        early_index=False, offset=0, blocks=None,
                        budget=DEFAULT_BUDGET, note=""):
    """Build a step whose committed window is the previous response window."""
    next_position, swa = state
    if next_position != position:
        raise ValueError("state progress does not match position")
    swa = tuple(swa)
    shape = tuple(int(value) for value in shape)
    expected = min(position, WINDOW - 1) * shape[3]
    if len(swa) != expected:
        raise ValueError("state window length does not match position")
    base = material(
        shape, position, state_position=position,
        capacity_rows=capacity_rows, tail_fill=tail_fill, zero=zero,
        mutation=mutation, early_index=early_index, offset=offset,
        blocks=blocks, budget=budget, note=note,
    )
    if base.capacity_rows < len(swa) // shape[3]:
        raise ValueError("material capacity cannot hold the state window")
    window = swa + (base.tail_fill,) * (len(base.window) - len(swa))
    return dataclasses.replace(base, window=window)


def empty_state():
    return (0, ())


def state_from_response(response):
    return (int(response["state_position"]), tuple(response["swa"]))


def replace(material_value, **changes):
    return dataclasses.replace(material_value, **changes)


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "DEFAULT_BUDGET", "HEAD1_64_SHAPE",
    "HEAD1_96_SHAPE", "HEAD2_64_SHAPE", "HEAD2_96_SHAPE", "MODEL_SHAPE",
    "POISON_FILL", "PAYLOAD_NAMES", "PAYLOAD_WIDTHS", "SHAPE", "TAIL_FILL",
    "TOPK", "TOPK_BLOCKS", "WIDE_SHAPE", "WINDOW", "Material",
    "default_blocks", "div_ceil", "empty_state", "hexline", "material",
    "material_from_state", "replace", "state_from_response",
)
