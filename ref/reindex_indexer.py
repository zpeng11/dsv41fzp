"""P0056: pooled ratio-1 Reindex retrieval under docs/REINDEX_INDEXER.md.

The reference validates the explicit candidate-pool structure and only the
pooled history rows, snapshots every consumed payload before decoding, then
reuses the audited Q/mixing-weight, row-score and selection cores. Ordinary and
trace entries share the same execution core and differ only in what it returns.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref._rope_math import _DEFAULT_MAX_PRECISION, _validate_precision
from ref.candidate_indexer import (
    _BLOCK_SIZE,
    _TOPK_BLOCKS,
    CandidatePool,
    _query_and_weights,
)
from ref.dequant import Tensor, dequantize_index_k
from ref.fp8_linear import _matrix_metadata, _matrix_snapshot
from ref.full_indexer import (
    _CONTEXT,
    _HEADS,
    _HIDDEN,
    _INDEX_HEAD_DIM,
    _Q_RANK,
    _TOPK,
    FullIndexerHistory,
    FullIndexerParams,
    _integer,
    _score_row,
    _select,
    _shape,
)
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


@dataclass(frozen=True)
class ReindexIndexerTrace:
    output: tuple[int, ...]
    q_projected_bf16: tuple[int, ...]
    q_rotated_bf16: tuple[int, ...]
    q_packed: tuple[int, ...]
    q_scales: tuple[int, ...]
    weights_projected_bf16: tuple[int, ...]
    weights_scaled_bf16: tuple[int, ...]
    pool_slots: tuple[int, ...]
    pool_score_bf16: tuple[int, ...]


def _row_snapshot(values, offset: int, width: int,
                  name: str) -> tuple[int, ...]:
    """Take one fixed-width immutable row snapshot by index, not by slicing."""
    _sequence_metadata(values, name)
    return tuple(values[offset + index] for index in range(width))


def _pool_slots(position: int, pool: CandidatePool) -> tuple[int, ...]:
    """Validate the passive pool structure and expand its ascending global slots."""
    if not isinstance(pool, CandidatePool):
        raise TypeError("pool must be CandidatePool")
    position = _integer(position, "position")
    if _integer(pool.position, "pool.position") != position:
        raise ValueError("pool.position does not match position")
    rows = position + 1
    if _integer(pool.visible_rows, "pool.visible_rows") != rows:
        raise ValueError("pool.visible_rows does not match the current history")

    _sequence_metadata(pool.blocks, "pool.blocks")
    block_count = (rows + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    pool_block_count = min(_TOPK_BLOCKS, block_count)
    latest = (rows - 1) // _BLOCK_SIZE
    if len(pool.blocks) != pool_block_count:
        raise ValueError("pool.blocks count does not match the candidate spec")
    blocks = tuple(pool.blocks)

    previous = -1
    for index, value in enumerate(blocks):
        block = _integer(value, "pool.blocks entry")
        if not 0 <= block <= 0x7FFFFFFF:
            raise ValueError("pool.blocks entry must be a non-negative int32")
        if block >= block_count:
            raise ValueError("pool.blocks entry is outside the visible blocks")
        if block <= previous:
            raise ValueError("pool.blocks must be strictly ascending and unique")
        if index == pool_block_count - 1 and block != latest:
            raise ValueError("pool.blocks must end with the latest block")
        previous = block

    slots = tuple(
        slot
        for block in blocks
        for slot in range(
            block * _BLOCK_SIZE, min((block + 1) * _BLOCK_SIZE, rows),
        )
    )
    expected = (
        (pool_block_count - 1) * _BLOCK_SIZE
        + (rows - latest * _BLOCK_SIZE)
    )
    if len(slots) != expected:
        raise ValueError("pool expansion does not match the pool structure")
    if len(slots) > _TOPK_BLOCKS * _BLOCK_SIZE:
        raise ValueError("candidate pool exceeds the model pool limit")
    if len(slots) < min(_TOPK, rows):
        raise ValueError("candidate pool cannot cover the required selection")
    return slots


def _prepare(x_bf16, qr_bf16, position, history, pool, params, *, dim,
             q_rank, heads, index_head_dim):
    """Validate all metadata, then snapshot and validate every consumed payload."""
    if not isinstance(params, FullIndexerParams):
        raise TypeError("params must be FullIndexerParams")
    if not isinstance(history, FullIndexerHistory):
        raise TypeError("history must be FullIndexerHistory")
    position = _integer(position, "position")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position is outside the model context")

    (n, k), matrix_sequences = _matrix_metadata(params.wq_b, "params.wq_b")
    if (n, k) != (heads * index_head_dim, q_rank):
        raise ValueError("wq_b shape does not match the indexer head layout")

    rows = position + 1
    packed_stride = index_head_dim // 2
    scale_stride = index_head_dim // 32
    sequences = (
        (x_bf16, "x_bf16", dim),
        (qr_bf16, "qr_bf16", q_rank),
        (params.weights_proj_bf16, "weights_proj_bf16", heads * dim),
        (matrix_sequences[0][0], matrix_sequences[0][1],
         matrix_sequences[0][2]),
        (matrix_sequences[1][0], matrix_sequences[1][1],
         matrix_sequences[1][2]),
        (history.packed, "history.packed", rows * packed_stride),
        (history.scales, "history.scales", rows * scale_stride),
    )
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match its metadata")

    slots = _pool_slots(position, pool)

    snapshots = tuple(
        _snapshot(values, name, expected, length)
        for (values, name, expected), length in zip(sequences[:5], lengths[:5])
    )
    x = _encoded(snapshots[0], 16)
    qr = _encoded(snapshots[1], 16)
    weights_proj = _encoded(snapshots[2], 16)
    _require_finite_bf16(x, "x")
    _require_finite_bf16(qr, "qr")
    _require_finite_bf16(weights_proj, "weights_proj")
    matrix = _matrix_snapshot(n, k, snapshots[3], snapshots[4])

    packed_rows = []
    scale_rows = []
    for slot in slots:
        packed_offset = slot * packed_stride
        scale_offset = slot * scale_stride
        packed_rows.append(_row_snapshot(
            history.packed, packed_offset, packed_stride,
            "history.packed pool row",
        ))
        scale_rows.append(_row_snapshot(
            history.scales, scale_offset, scale_stride,
            "history.scales pool row",
        ))

    k_rows = []
    for packed_row, scale_row in zip(packed_rows, scale_rows):
        packed = _encoded(packed_row, 8)
        scales = _encoded(scale_row, 8)
        if 0xFF in scales:
            raise ValueError("NaN history scale codes are not accepted")
        reconstructed = dequantize_index_k(
            Tensor(packed, (packed_stride,)),
            Tensor(scales, (scale_stride,)),
            output="bf16",
        ).data
        _require_finite_bf16(reconstructed, "history reconstructed pool row")
        k_rows.append(reconstructed)
    return position, slots, x, qr, weights_proj, matrix, tuple(k_rows)


def _select_pool(scores, slots):
    """Select pooled scores and map the compact order back to global slots."""
    scores = _encoded(tuple(scores), 16)
    slots = tuple(slots)
    if len(scores) != len(slots):
        raise ValueError("pool scores and slots must have the same length")
    _require_finite_bf16(scores, "pool score")
    return tuple(slots[index] for index in _select(scores))


def _reindex_indexer(x_bf16, qr_bf16, position, history, pool, params, *,
                     dim, q_rank, heads, index_head_dim, observe=False,
                     max_precision=_DEFAULT_MAX_PRECISION):
    """Run the pooled Reindex core at component-compatible private dimensions."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    dim, q_rank, heads, index_head_dim = _shape(
        dim, q_rank, heads, index_head_dim,
    )
    max_precision = _validate_precision(max_precision, "max_precision")
    position, slots, x, qr, weights_proj, matrix, k_rows = _prepare(
        x_bf16, qr_bf16, position, history, pool, params,
        dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim,
    )
    (
        q_projected, q_rotated, q_packed, q_scales, q_reconstructed,
        weights_projected, weights_scaled,
    ) = _query_and_weights(
        position, x, qr, weights_proj, matrix, heads=heads, dim=dim,
        index_head_dim=index_head_dim, max_precision=max_precision,
    )

    scores = tuple(
        _score_row(q_reconstructed, k_row, weights_scaled, heads,
                   index_head_dim)
        for k_row in k_rows
    )
    selected = _select_pool(scores, slots)
    if observe:
        return ReindexIndexerTrace(
            selected, q_projected, q_rotated, q_packed, q_scales,
            weights_projected, weights_scaled, slots, scores,
        )
    return selected


def reindex_indexer(x_bf16: Sequence[int], qr_bf16: Sequence[int],
                    position: int, history: FullIndexerHistory,
                    pool: CandidatePool,
                    params: FullIndexerParams) -> tuple[int, ...]:
    """Return the ascending global slots selected from the explicit pool."""
    return _reindex_indexer(
        x_bf16, qr_bf16, position, history, pool, params,
        dim=_HIDDEN, q_rank=_Q_RANK, heads=_HEADS,
        index_head_dim=_INDEX_HEAD_DIM, observe=False,
    )


def trace_reindex_indexer(x_bf16: Sequence[int], qr_bf16: Sequence[int],
                          position: int, history: FullIndexerHistory,
                          pool: CandidatePool,
                          params: FullIndexerParams) -> ReindexIndexerTrace:
    """Observe the same pooled execution core at the contracted seams."""
    return _reindex_indexer(
        x_bf16, qr_bf16, position, history, pool, params,
        dim=_HIDDEN, q_rank=_Q_RANK, heads=_HEADS,
        index_head_dim=_INDEX_HEAD_DIM, observe=True,
    )
