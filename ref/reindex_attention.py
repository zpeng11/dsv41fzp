"""P0059: ratio-1 Reindex main attention over an explicit candidate pool.

Every external descriptor and exact length is checked before any payload is
read.  Only the pool's index and main rows are snapshotted; the shared
projection and compact-consumption cores then run from those snapshots.  The
pooled retrieval reuses the audited query, row-score and selection components,
and the ordinary and trace entries share one execution core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import compressed_attention as attention
from ref import sparse_attention as sparse
from ref._rope_math import _DEFAULT_MAX_PRECISION
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.candidate_indexer import CandidatePool
from ref.dequant import Tensor, dequantize_index_k
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.full_indexer import FullIndexerHistory, FullIndexerParams
from ref.reindex_indexer import (
    _pool_slots,
    _query_and_weights,
    _row_snapshot,
    _score_row,
    _select_pool,
)
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_MODEL_SHAPE = attention._MODEL_SHAPE
_WINDOW = attention._WINDOW
_CONTEXT = attention._CONTEXT


@dataclass(frozen=True)
class ReindexAttentionHistory:
    swa_bf16: Sequence[int]
    main_packed: Sequence[int]
    main_scales: Sequence[int]
    index: FullIndexerHistory


@dataclass(frozen=True)
class ReindexAttentionParams:
    wq_a: FP8Matrix
    q_norm_weight_bf16: Sequence[int]
    wq_b: FP8Matrix
    wkv: FP8Matrix
    kv_norm_weight_bf16: Sequence[int]
    indexer: FullIndexerParams
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    sink_bits: Sequence[int]


@dataclass(frozen=True)
class ReindexAttentionSelection:
    position: int
    visible_rows: int
    selected: tuple[int, ...]


@dataclass(frozen=True)
class ReindexAttentionOutput:
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]
    selection: ReindexAttentionSelection


@dataclass(frozen=True)
class ReindexAttentionTrace:
    output: ReindexAttentionOutput
    qr_bf16: tuple[int, ...]
    rotated_q_bf16: tuple[int, ...]
    candidates_bf16: tuple[int, ...]
    indices: tuple[int, ...]
    attention_bf16: tuple[int, ...]
    inverse_bf16: tuple[int, ...]


@dataclass(frozen=True)
class _Prepared:
    position: int
    inputs: tuple[int, ...]
    swa: tuple[int, ...]
    q_weight: tuple[int, ...]
    kv_weight: tuple[int, ...]
    sink: tuple[int, ...]
    main_packed: tuple[int, ...]
    main_scales: tuple[int, ...]
    slots: tuple[int, ...]
    k_rows: tuple[tuple[int, ...], ...]
    index_weights: tuple[int, ...]
    index_matrix: FP8Matrix
    wq_a: FP8Matrix
    wq_b: FP8Matrix
    wkv: FP8Matrix
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix


def _prepare(input_bf16, position, history, pool, params, *, shape):
    """Check every descriptor and length before snapshotting only pool payloads."""
    if not isinstance(params, ReindexAttentionParams):
        raise TypeError("params must be ReindexAttentionParams")
    if not isinstance(history, ReindexAttentionHistory):
        raise TypeError("history must be ReindexAttentionHistory")
    if not isinstance(history.index, FullIndexerHistory):
        raise TypeError("history.index must be FullIndexerHistory")
    if not isinstance(params.indexer, FullIndexerParams):
        raise TypeError("params.indexer must be FullIndexerParams")

    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_head_dim = (
        shape
    )
    position = attention._integer(position, "position")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position is outside the model context")

    expected = (
        (q_rank, hidden),
        (heads * head_dim, q_rank),
        (head_dim, hidden),
        (hidden, groups * o_rank),
    )
    matrices = (
        (params.wq_a, "wq_a"),
        (params.wq_b, "wq_b"),
        (params.wkv, "wkv"),
        (params.wo_b, "wo_b"),
    )
    metadata = tuple(_matrix_metadata(matrix, name) for matrix, name in matrices)
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the reindex-attention shape")
    index_shape, index_sequences = _matrix_metadata(
        params.indexer.wq_b, "indexer.wq_b"
    )
    if index_shape != (index_heads * index_head_dim, q_rank):
        raise ValueError("indexer.wq_b shape does not match the index head layout")
    grouped_shape, grouped_sequence = _grouped_matrix_metadata(params.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the attention output groups")

    local_rows = min(position, _WINDOW - 1)
    rows = position + 1
    sequences = (
        (input_bf16, "input_bf16", hidden),
        (history.swa_bf16, "history.swa_bf16", local_rows * head_dim),
        (params.q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (params.kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (params.sink_bits, "sink_bits", heads),
        (params.indexer.weights_proj_bf16, "indexer.weights_proj_bf16",
         index_heads * hidden),
        (history.main_packed, "history.main_packed", rows * head_dim // 2),
        (history.main_scales, "history.main_scales", rows * head_dim // 16),
        (history.index.packed, "history.index.packed", rows * index_head_dim // 2),
        (history.index.scales, "history.index.scales", rows * index_head_dim // 32),
    )
    sequences += tuple(entry for _, entries in metadata for entry in entries)
    sequences += tuple(index_sequences) + (grouped_sequence,)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected_length) in zip(lengths, sequences):
        if length != expected_length:
            raise ValueError(
                f"{name} length does not match reindex-attention metadata"
            )

    slots = _pool_slots(position, pool)

    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    index_packed_stride = index_head_dim // 2
    index_scale_stride = index_head_dim // 32
    main_packed, main_scales = [], []
    index_packed, index_scales = [], []
    for slot in slots:
        main_packed.extend(_row_snapshot(
            history.main_packed, slot * packed_stride, packed_stride,
            "history.main_packed pool row",
        ))
        main_scales.extend(_row_snapshot(
            history.main_scales, slot * scale_stride, scale_stride,
            "history.main_scales pool row",
        ))
        index_packed.extend(_row_snapshot(
            history.index.packed, slot * index_packed_stride,
            index_packed_stride, "history.index.packed pool row",
        ))
        index_scales.extend(_row_snapshot(
            history.index.scales, slot * index_scale_stride,
            index_scale_stride, "history.index.scales pool row",
        ))
    main_packed = _encoded(tuple(main_packed), 8)
    main_scales = _encoded(tuple(main_scales), 8)
    index_packed = _encoded(tuple(index_packed), 8)
    index_scales = _encoded(tuple(index_scales), 8)

    attention._require_positive_main_scales(main_scales)
    if 0xFF in index_scales:
        raise ValueError("NaN history scale codes are not accepted")
    k_rows = []
    for offset in range(len(slots)):
        reconstructed = dequantize_index_k(
            Tensor(
                index_packed[offset * index_packed_stride:
                             (offset + 1) * index_packed_stride],
                (index_packed_stride,),
            ),
            Tensor(
                index_scales[offset * index_scale_stride:
                             (offset + 1) * index_scale_stride],
                (index_scale_stride,),
            ),
            output="bf16",
        ).data
        _require_finite_bf16(reconstructed, "history reconstructed pool row")
        k_rows.append(reconstructed)

    snapshots = {}
    for index in (0, 1, 2, 3, 4, 5) + tuple(range(10, len(sequences))):
        values, name, expected_length = sequences[index]
        snapshots[index] = _snapshot(
            values, name, expected_length, lengths[index],
        )
    inputs = _encoded(snapshots[0], 16)
    swa = _encoded(snapshots[1], 16)
    q_weight = _encoded(snapshots[2], 16)
    kv_weight = _encoded(snapshots[3], 16)
    sink = _encoded(snapshots[4], 32)
    index_weights = _encoded(snapshots[5], 16)
    for values, name in (
        (inputs, "input"),
        (swa, "history.swa"),
        (q_weight, "q norm weight"),
        (kv_weight, "kv norm weight"),
        (index_weights, "indexer weights_proj"),
    ):
        _require_finite_bf16(values, name)
    sparse._finite_values(sink, 32, "sink_bits")
    fp8 = tuple(
        _matrix_snapshot(n, k, snapshots[offset], snapshots[offset + 1])
        for (n, k), offset in zip(expected, (10, 12, 14, 16))
    )
    index_matrix = _matrix_snapshot(
        index_heads * index_head_dim, q_rank, snapshots[18], snapshots[19]
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[20], "wo_a.weight_bf16")
    )
    return _Prepared(
        position, inputs, swa, q_weight, kv_weight, sink, main_packed,
        main_scales, slots, tuple(k_rows), index_weights, index_matrix,
        fp8[0], fp8[1], fp8[2], grouped, fp8[3],
    )


def _select(prepared, qr, *, shape, max_precision):
    """Score every pooled index row and return ascending global selected slots."""
    hidden, _, _, _, _, _, index_heads, index_head_dim = shape
    (
        _, _, _, _, q_reconstructed, _, weights_scaled,
    ) = _query_and_weights(
        prepared.position, prepared.inputs, qr, prepared.index_weights,
        prepared.index_matrix, heads=index_heads, dim=hidden,
        index_head_dim=index_head_dim, max_precision=max_precision,
    )
    scores = tuple(
        _score_row(q_reconstructed, row, weights_scaled, index_heads,
                   index_head_dim)
        for row in prepared.k_rows
    )
    return _select_pool(scores, prepared.slots)


def _compact_selected(slots, selected):
    """Map ascending global pool slots to their compact source-row indices."""
    lookup = {slot: index for index, slot in enumerate(slots)}
    try:
        return tuple(lookup[slot] for slot in selected)
    except KeyError as error:
        raise ValueError("selection must name visible pool slots") from error


def _reindex_attention(input_bf16, position, history, pool, params, *,
                       shape=_MODEL_SHAPE,
                       max_precision=_DEFAULT_MAX_PRECISION, trace=False):
    """Run the fixed composition core with private component-compatible probes."""
    if not isinstance(trace, bool):
        raise TypeError("trace must be bool")
    shape = attention._shape(shape)
    max_precision = attention._precision(max_precision)
    prepared = _prepare(
        input_bf16, position, history, pool, params, shape=shape,
    )
    hidden, _, heads, head_dim, groups, o_rank, _, _ = shape
    qr, rotated_q, current_kv = _shared_core._project(
        prepared.inputs, prepared.wq_a, prepared.q_weight, prepared.wq_b,
        prepared.wkv, prepared.kv_weight, prepared.position,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    selected = _select(
        prepared, qr, shape=shape, max_precision=max_precision,
    )
    compact = _compact_selected(prepared.slots, selected)
    candidates, indices, attention_out, inverse, hidden_result = (
        _shared_core._consume(
            rotated_q, prepared.swa, current_kv, prepared.main_packed,
            prepared.main_scales, compact, prepared.position,
            prepared.sink, prepared.wo_a, prepared.wo_b,
            hidden=hidden, heads=heads, head_dim=head_dim, groups=groups,
            o_rank=o_rank, max_precision=max_precision,
        )
    )
    selection = ReindexAttentionSelection(
        prepared.position, prepared.position + 1, selected,
    )
    output = ReindexAttentionOutput(hidden_result, current_kv, selection)
    if trace:
        return ReindexAttentionTrace(
            output, qr, rotated_q, candidates, indices, attention_out, inverse,
        )
    return output


def reindex_attention(
    input_bf16: Sequence[int], position: int,
    history: ReindexAttentionHistory, pool: CandidatePool,
    params: ReindexAttentionParams,
) -> ReindexAttentionOutput:
    """Return the fixed model's attention output, local row and formal selection."""
    return _reindex_attention(
        input_bf16, position, history, pool, params,
        shape=_MODEL_SHAPE, trace=False,
    )


def trace_reindex_attention(
    input_bf16: Sequence[int], position: int,
    history: ReindexAttentionHistory, pool: CandidatePool,
    params: ReindexAttentionParams,
) -> ReindexAttentionTrace:
    """Observe the contracted seams from the same execution core."""
    return _reindex_attention(
        input_bf16, position, history, pool, params,
        shape=_MODEL_SHAPE, trace=True,
    )
