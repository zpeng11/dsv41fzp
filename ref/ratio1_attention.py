"""P0058: ratio-1 Full attention over explicit same-source two-way histories.

Every external material is validated and snapshotted before evaluation. The
reference shares the existing projection and compact-consumption cores; its
single candidate-indexer execution supplies both the consumed slots and the
formally returned pool. Ordinary and trace entries share one execution core.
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
from ref.candidate_indexer import (
    CandidateIndexerOutput,
    _candidate_indexer,
    candidate_indexer,
)
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.full_indexer import FullIndexerHistory, FullIndexerParams
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_MODEL_SHAPE = attention._MODEL_SHAPE
_WINDOW = attention._WINDOW
_TOPK = attention._TOPK
_CONTEXT = attention._CONTEXT


@dataclass(frozen=True)
class Ratio1AttentionHistory:
    swa_bf16: Sequence[int]
    main_packed: Sequence[int]
    main_scales: Sequence[int]
    index: FullIndexerHistory


@dataclass(frozen=True)
class Ratio1AttentionParams:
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
class Ratio1AttentionOutput:
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]
    selection: CandidateIndexerOutput


@dataclass(frozen=True)
class Ratio1AttentionTrace:
    output: Ratio1AttentionOutput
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
    index_history: FullIndexerHistory
    wq_a: FP8Matrix
    wq_b: FP8Matrix
    wkv: FP8Matrix
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    indexer: FullIndexerParams


def _prepare(input_bf16, position, history, params, *, shape):
    """Check every descriptor and snapshot all external payloads before evaluation."""
    if not isinstance(params, Ratio1AttentionParams):
        raise TypeError("params must be Ratio1AttentionParams")
    if not isinstance(history, Ratio1AttentionHistory):
        raise TypeError("history must be Ratio1AttentionHistory")
    if not isinstance(history.index, FullIndexerHistory):
        raise TypeError("history.index must be FullIndexerHistory")
    if not isinstance(params.indexer, FullIndexerParams):
        raise TypeError("params.indexer must be FullIndexerParams")

    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_dim = shape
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
        raise ValueError("FP8 matrices do not match the ratio-1 attention shape")
    index_shape, index_sequences = _matrix_metadata(
        params.indexer.wq_b, "indexer.wq_b"
    )
    if index_shape != (index_heads * index_dim, q_rank):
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
        (history.index.packed, "history.index.packed", rows * index_dim // 2),
        (history.index.scales, "history.index.scales", rows * index_dim // 32),
    )
    sequences += tuple(entry for _, entries in metadata for entry in entries)
    sequences += tuple(index_sequences) + (grouped_sequence,)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected_length) in zip(lengths, sequences):
        if length != expected_length:
            raise ValueError(f"{name} length does not match ratio-1 attention metadata")
    snapshots = tuple(
        _snapshot(values, name, expected_length, length)
        for (values, name, expected_length), length in zip(sequences, lengths)
    )

    inputs = _encoded(snapshots[0], 16)
    swa = _encoded(snapshots[1], 16)
    q_weight = _encoded(snapshots[2], 16)
    kv_weight = _encoded(snapshots[3], 16)
    sink = _encoded(snapshots[4], 32)
    index_weights = _encoded(snapshots[5], 16)
    main_packed = _encoded(snapshots[6], 8)
    main_scales = _encoded(snapshots[7], 8)
    index_packed = _encoded(snapshots[8], 8)
    index_scales = _encoded(snapshots[9], 8)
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
        index_heads * index_dim, q_rank, snapshots[18], snapshots[19]
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[20], "wo_a.weight_bf16")
    )
    attention._require_positive_main_scales(main_scales)
    attention._check_index_history(index_packed, index_scales, rows, index_dim)
    return _Prepared(
        position, inputs, swa, q_weight, kv_weight, sink, main_packed,
        main_scales, FullIndexerHistory(index_packed, index_scales),
        fp8[0], fp8[1], fp8[2], grouped, fp8[3],
        FullIndexerParams(index_matrix, index_weights),
    )


def _select(inputs, qr, position, history, params, *, shape, max_precision):
    """Return the same candidate-indexer execution's two formal exits."""
    hidden, q_rank, _, _, _, _, index_heads, index_dim = shape
    if (hidden, q_rank, index_heads, index_dim) == (
        _MODEL_SHAPE[0], _MODEL_SHAPE[1], _MODEL_SHAPE[6], _MODEL_SHAPE[7]
    ) and max_precision == _DEFAULT_MAX_PRECISION:
        return candidate_indexer(inputs, qr, position, history, params)
    return _candidate_indexer(
        inputs, qr, position, history, params,
        dim=hidden, q_rank=q_rank, heads=index_heads,
        index_head_dim=index_dim, observe=False, max_precision=max_precision,
    )


def _ratio1_attention(input_bf16, position, history, params, *,
                      shape=_MODEL_SHAPE, max_precision=_DEFAULT_MAX_PRECISION,
                      trace=False):
    """Run the fixed composition core with private component-compatible probes."""
    if not isinstance(trace, bool):
        raise TypeError("trace must be bool")
    shape = attention._shape(shape)
    max_precision = attention._precision(max_precision)
    prepared = _prepare(input_bf16, position, history, params, shape=shape)
    hidden, _, heads, head_dim, groups, o_rank, _, _ = shape
    qr, rotated_q, current_kv = _shared_core._project(
        prepared.inputs, prepared.wq_a, prepared.q_weight, prepared.wq_b,
        prepared.wkv, prepared.kv_weight, prepared.position,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    selection = _select(
        prepared.inputs, qr, prepared.position, prepared.index_history,
        prepared.indexer, shape=shape, max_precision=max_precision,
    )
    candidates, indices, attention_out, inverse, hidden_result = _shared_core._consume(
        rotated_q, prepared.swa, current_kv, prepared.main_packed,
        prepared.main_scales, selection.selected, prepared.position,
        prepared.sink, prepared.wo_a, prepared.wo_b,
        hidden=hidden, heads=heads, head_dim=head_dim, groups=groups,
        o_rank=o_rank, max_precision=max_precision,
    )
    output = Ratio1AttentionOutput(hidden_result, current_kv, selection)
    if trace:
        return Ratio1AttentionTrace(
            output, qr, rotated_q, candidates, indices, attention_out, inverse,
        )
    return output


def ratio1_attention(
    input_bf16: Sequence[int], position: int,
    history: Ratio1AttentionHistory, params: Ratio1AttentionParams,
) -> Ratio1AttentionOutput:
    """Return the fixed model's attention output, local row and formal selection."""
    return _ratio1_attention(
        input_bf16, position, history, params, shape=_MODEL_SHAPE, trace=False,
    )


def trace_ratio1_attention(
    input_bf16: Sequence[int], position: int,
    history: Ratio1AttentionHistory, params: Ratio1AttentionParams,
) -> Ratio1AttentionTrace:
    """Observe the contracted seams from the same execution core."""
    return _ratio1_attention(
        input_bf16, position, history, params, shape=_MODEL_SHAPE, trace=True,
    )
