#!/usr/bin/env python3
"""P0056 independent expectations for the explicit-pool ratio-1 Reindex entry.

The Q/mixing/quantization/wiring stages reuse the already-accepted exact
expectation helpers in ``full_indexer_expected`` and
``compressed_kv_expected``; YaRN factors and rotation come from
``tests/core/rope_expected``.  This module adds only the pool expansion, the
global-slot score domain and the global mapping/selection of the compact pool
workspace.

No helper from ``ref/`` is imported, no host floating-point operation forms an
expectation, and no expectation calls the module under test.  Completed wrong
variants are evaluated here as well, so a fault is comparable with an
implementation patched to make the same mistake rather than with a rejection.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import candidate_indexer_expected as cie  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import full_indexer_expected as fiq  # noqa: E402
import rope_expected  # noqa: E402

ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = fiq.CONTEXT
TOPK = fiq.TOPK
BLOCK_SIZE = cie.BLOCK_SIZE
TOPK_BLOCKS = cie.TOPK_BLOCKS
MIXING_SCALE = fiq.MIXING_SCALE

TRACE_FIELDS = (
    "output", "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "pool_slots",
    "pool_score_bf16",
)

SCORE_FAULTS = (
    "truncate-stage-bf16", "truncate-dot", "truncate-weighted",
    "truncate-headsum", "skip-dot-bf16", "fp32-reduction",
)
SELECTION_FAULTS = ("tie-high", "keep-rank-order")
MAPPING_FAULTS = ("local-index", "wrong-slot")
VISIBILITY_FAULTS = ("tail-row", "current-row", "ratio2")
FAULTS = (
    "qr-uses-x", "weights-use-qr", "query-position", "slot-position",
    "index-main-profile", "mix-scale",
) + SCORE_FAULTS + SELECTION_FAULTS + MAPPING_FAULTS + \
    ("pool-bypass",) + VISIBILITY_FAULTS


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _dimension(value, name, minimum, multiple):
    value = _integer(value, name)
    if value < minimum or value % multiple:
        raise ValueError(f"{name} has an unsupported private shape")
    return value


def _sequence(value, name):
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    return tuple(value)


def _finite(value, name, width):
    limit = 0x7F80 if width == 16 else 0x7F800000
    mask = 0x7FFF if width == 16 else 0x7FFFFFFF
    if any(not isinstance(bits, int) or isinstance(bits, bool) or
           not 0 <= bits <= (0xFFFF if width == 16 else 0xFFFFFFFF) or
           (bits & mask) >= limit for bits in value):
        raise ValueError(f"{name} must contain finite encoded values")


def _pool_field(pool, name):
    if isinstance(pool, dict):
        if name not in pool:
            raise TypeError(f"pool must describe {name}")
        return pool[name]
    if not hasattr(pool, name):
        raise TypeError(f"pool must describe {name}")
    return getattr(pool, name)


def _block_count(rows):
    return (rows + BLOCK_SIZE - 1) // BLOCK_SIZE


def _expand(blocks, rows):
    return tuple(
        slot
        for block in blocks
        for slot in range(block * BLOCK_SIZE,
                           min((block + 1) * BLOCK_SIZE, rows))
    )


def _validated_blocks(position, pool):
    claimed_position = _integer(_pool_field(pool, "position"), "pool.position")
    visible = _integer(_pool_field(pool, "visible_rows"), "pool.visible_rows")
    if claimed_position != position:
        raise ValueError("pool.position does not match the query position")
    if visible != position + 1:
        raise ValueError("pool.visible_rows must equal position+1")
    blocks = _sequence(_pool_field(pool, "blocks"), "pool.blocks")
    if any(not isinstance(block, int) or isinstance(block, bool)
           for block in blocks):
        raise TypeError("pool.blocks must contain integers")
    count = _block_count(visible)
    expected = min(TOPK_BLOCKS, count)
    if len(blocks) != expected:
        raise ValueError("pool.blocks does not contain the derived block count")
    if any(block < 0 or block >= count for block in blocks):
        raise ValueError("pool block id is outside the visible block range")
    if any(blocks[index] >= blocks[index + 1]
           for index in range(len(blocks) - 1)):
        raise ValueError("pool.blocks must be strictly ascending and unique")
    latest = (visible - 1) // BLOCK_SIZE
    if blocks[-1] != latest:
        raise ValueError("the latest block must be present and last")
    return blocks


def _ratio2_blocks(pool, rows):
    count = _block_count(rows)
    expected = min(TOPK_BLOCKS, count)
    latest = (rows - 1) // BLOCK_SIZE
    try:
        blocks = _sequence(_pool_field(pool, "blocks"), "pool.blocks")
    except TypeError:
        return tuple(range(expected))
    kept = tuple(block for block in blocks
                 if isinstance(block, int) and not isinstance(block, bool) and
                 0 <= block < count)
    if len(kept) == expected and kept and kept[-1] == latest:
        return kept
    return tuple(range(expected))


def pool_slots(position, pool, *, fault=None):
    """Expand the contracted block IDs to the ascending global pool slots."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown reindex expectation fault")
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")
    rows = position + 1
    if fault == "pool-bypass":
        return tuple(range(rows))
    if fault == "ratio2":
        reduced = (position + 1) // 2
        if reduced == 0:
            return ()
        return _expand(_ratio2_blocks(pool, reduced), reduced)

    slots = _expand(_validated_blocks(position, pool), rows)
    if len(slots) < min(TOPK, rows):
        raise ValueError("the pool does not cover the selection minimum")
    if fault == "tail-row":
        return slots + (rows,)
    if fault == "current-row":
        return slots[:-1]
    return slots


def select_pool(scores, slots, *, limit=None, fault=None):
    """Choose in compact order, map every compact index back to its global slot."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown reindex expectation fault")
    scores = _sequence(scores, "pool_score_bf16")
    slots = _sequence(slots, "pool_slots")
    if len(scores) != len(slots):
        raise ValueError("pool scores and global slots must have equal length")
    if any(not isinstance(slot, int) or isinstance(slot, bool) for slot in slots):
        raise TypeError("pool slots must be integers")
    if any(slots[index] >= slots[index + 1]
           for index in range(len(slots) - 1)):
        raise ValueError("pool slots must be strictly ascending")
    if limit is None:
        limit = min(TOPK, len(scores))
    limit = _integer(limit, "limit")
    if limit < 0 or limit > len(scores):
        raise ValueError("selection limit is outside the pool size")

    selection_fault = fault if fault in SELECTION_FAULTS else None
    local = fiq.select_scores(scores, limit, selection_fault)
    if fault == "local-index":
        return local
    if fault == "wrong-slot":
        if not slots:
            return ()
        return tuple(sorted(slots[(index + 1) % len(slots)]
                            for index in local))
    if fault == "keep-rank-order":
        return tuple(slots[index] for index in local)
    return tuple(sorted(slots[index] for index in local))


def _history_rows_at(packed, scales, slots, rows, index_head_dim):
    """Decode only the requested global history slots, never the whole history."""
    stride = index_head_dim // 2
    scale_stride = index_head_dim // 32
    if len(packed) != rows * stride or len(scales) != rows * scale_stride:
        raise ValueError("history lengths do not match the derived row count")
    result = []
    for slot in slots:
        if not 0 <= slot < rows:
            raise ValueError("pool slot is outside the visible history")
        result.append(fiq._reconstruct(
            packed[slot * stride:(slot + 1) * stride],
            scales[slot * scale_stride:(slot + 1) * scale_stride],
            "index_qk"))
    return tuple(result)


def _query_seams(x, qr, params, position, *, dim, q_rank, heads,
                 index_head_dim, fault):
    q_input = x if fault == "qr-uses-x" else qr
    if len(q_input) != q_rank:
        raise ValueError("the requested Q wiring fault needs D equal to R")
    q_projected = fiq._fp8_projection(q_input, params.wq_b)

    if fault == "query-position":
        factor_position = max(position - 1, 0)
    elif fault == "slot-position":
        factor_position = position // 2
    else:
        factor_position = position
    factors = rope_expected.factors(factor_position, "yarn")
    q_rotated, _ = rope_expected.rotate(
        q_projected, factors["cos_bits"], factors["sin_bits"], heads=heads,
        head_dim=index_head_dim, rope_dim=ROPE_DIM)
    _finite(q_rotated, "q_rotated", 16)

    mixed_input = qr if fault == "weights-use-qr" else x
    if len(mixed_input) != dim:
        raise ValueError("the requested mixing wiring fault needs D equal to R")
    mix_scale = Fraction(1, 32) if fault == "mix-scale" else MIXING_SCALE
    weights_projected, weights_scaled = fiq._mixing_weights(
        mixed_input, dim, heads, tuple(params.weights_proj_bf16), mix_scale,
        fault)

    profile = "main_kv" if fault == "index-main-profile" else "index_qk"
    packed_q, scales_q, reconstructed = [], [], []
    for head in range(heads):
        row = q_rotated[head * index_head_dim:(head + 1) * index_head_dim]
        head_packed, head_scales = kv_expected.expected_fp4_quant(row, profile)
        head_reconstructed = fiq._reconstruct(head_packed, head_scales, profile)
        _finite(head_reconstructed, "q reconstruction", 16)
        packed_q.extend(head_packed)
        scales_q.extend(head_scales)
        reconstructed.extend(head_reconstructed)
    return (q_projected, q_rotated, tuple(packed_q), tuple(scales_q),
            tuple(reconstructed), weights_projected, weights_scaled)


def _score_slots(reconstructed, k_rows, weights_scaled, heads,
                 index_head_dim, slots, fault):
    last = len(k_rows) - 1
    scores = []
    for index in range(len(slots)):
        # Decoded rows follow the slot order; a defined tail variant repeats the
        # last decoded row instead of reading an out-of-range history offset.
        row = index if index <= last else last
        scores.append(fiq._score_slot(
            reconstructed, k_rows[row], weights_scaled, heads,
            index_head_dim, fault))
    return tuple(scores)


def expected_reindex_indexer(x_bf16, qr_bf16, position, history, pool, params, *,
                             dim=32, q_rank=32, heads=2, index_head_dim=64,
                             max_precision=12288, fault=None):
    """Rebuild the pool-only Reindex result and every contracted trace seam."""
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown reindex expectation fault")
    dim = _dimension(dim, "dim", 1, 1)
    q_rank = _dimension(q_rank, "q_rank", 32, 32)
    heads = _dimension(heads, "heads", 1, 1)
    index_head_dim = _dimension(index_head_dim, "index_head_dim", ROPE_DIM, 32)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")

    x = _sequence(x_bf16, "x_bf16")
    qr = _sequence(qr_bf16, "qr_bf16")
    if len(x) != dim or len(qr) != q_rank:
        raise ValueError("x_bf16/qr_bf16 lengths must equal dim/q_rank")
    _finite(x, "x_bf16", 16)
    _finite(qr, "qr_bf16", 16)
    if not hasattr(params, "wq_b") or not hasattr(params, "weights_proj_bf16"):
        raise TypeError("params must describe wq_b and weights_proj_bf16")
    weights = _sequence(params.weights_proj_bf16, "weights_proj_bf16")
    if len(weights) != heads * dim:
        raise ValueError("weights_proj_bf16 length must equal heads*dim")
    _finite(weights, "weights_proj_bf16", 16)
    fiq._matrix_shape(params.wq_b, heads, q_rank, index_head_dim)
    if not hasattr(history, "packed") or not hasattr(history, "scales"):
        raise TypeError("history must describe packed and scales")
    packed = _sequence(history.packed, "history.packed")
    scales = _sequence(history.scales, "history.scales")

    rows = position + 1
    slots = pool_slots(position, pool, fault=fault)
    decode_slots = tuple(slot for slot in slots if slot < rows)
    k_rows = _history_rows_at(
        packed, scales, decode_slots, rows, index_head_dim)

    (q_projected, q_rotated, q_packed, q_scales, reconstructed,
     weights_projected, weights_scaled) = _query_seams(
        x, qr, params, position, dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim, fault=fault)

    scores = _score_slots(
        reconstructed, k_rows, weights_scaled, heads, index_head_dim, slots,
        fault)
    selected = select_pool(
        scores, slots, limit=min(TOPK, len(slots)), fault=fault)
    return {
        "output": selected,
        "q_projected_bf16": q_projected,
        "q_rotated_bf16": q_rotated,
        "q_packed": q_packed,
        "q_scales": q_scales,
        "weights_projected_bf16": weights_projected,
        "weights_scaled_bf16": weights_scaled,
        "pool_slots": slots,
        "pool_score_bf16": scores,
    }


__all__ = (
    "BLOCK_SIZE", "CONTEXT", "FAULTS", "MAPPING_FAULTS", "MIXING_SCALE",
    "ROPE_DIM", "SCORE_FAULTS", "SELECTION_FAULTS", "TOPK", "TOPK_BLOCKS",
    "TRACE_FIELDS", "VISIBILITY_FAULTS", "expected_reindex_indexer",
    "pool_slots", "select_pool",
)
