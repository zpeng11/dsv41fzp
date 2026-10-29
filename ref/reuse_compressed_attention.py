"""P0054: single-token Reuse attention over explicit shared Full results.

The layer consumes the source layer's committed main compressed rows and the
published selection, computes only its own local Q/SWA/output stages, and never
runs a Compressor, index-K projection or Indexer.  Every external material is
validated and snapshotted before numerical work; ordinary and trace entries share
one core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import attention_output_projection as output_projection
from ref import compressed_attention as attention
from ref import rope, sparse_attention as sparse
from ref._reuse_compressed_attention_core import _consume, _project
from ref._rope_math import _DEFAULT_MAX_PRECISION, _MODEL
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.compressed_attention_selection import CompressedAttentionSelection
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.mhc import _STATISTIC_LIMIT
from ref.shared_expert import (
    _dimension,
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


# D, R, A, L, G and O rank from docs/MODEL.md.
_MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
_WINDOW = attention._WINDOW
_TOPK = attention._TOPK
_RATIO = 2
_ROPE_DIM = _MODEL["rope_dim"]
_CONTEXT = _MODEL["context_limit"]


@dataclass(frozen=True)
class ReuseCompressedAttentionHistory:
    swa_bf16: Sequence[int]
    main_packed: Sequence[int]
    main_scales: Sequence[int]


@dataclass(frozen=True)
class ReuseCompressedAttentionParams:
    wq_a: FP8Matrix
    q_norm_weight_bf16: Sequence[int]
    wq_b: FP8Matrix
    wkv: FP8Matrix
    kv_norm_weight_bf16: Sequence[int]
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    sink_bits: Sequence[int]


@dataclass(frozen=True)
class ReuseCompressedAttentionOutput:
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class ReuseCompressedAttentionTrace:
    output: ReuseCompressedAttentionOutput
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
    main_packed: tuple[int, ...]
    main_scales: tuple[int, ...]
    selected: tuple[int, ...]
    wq_a: FP8Matrix
    q_weight: tuple[int, ...]
    wq_b: FP8Matrix
    wkv: FP8Matrix
    kv_weight: tuple[int, ...]
    wo_a: Bf16GroupedMatrix
    wo_b: FP8Matrix
    sink: tuple[int, ...]


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _shape(shape):
    """Validate a private model-like shape against every reused component."""
    try:
        values = tuple(shape)
    except TypeError as error:
        raise TypeError("shape must be a six-dimensional sequence") from error
    if len(values) != 6:
        raise ValueError("shape must contain D, R, A, L, G and O rank")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("shape dimensions must be integers")
        if value <= 0:
            raise ValueError("shape dimensions must be positive")

    hidden, q_rank, heads, head_dim, groups, o_rank = values
    _dimension(hidden)
    _dimension(q_rank)
    _dimension(head_dim)
    if (heads * head_dim) % 32:
        raise ValueError("A*L must satisfy the FP8 row group")
    if q_rank > _STATISTIC_LIMIT or head_dim > _STATISTIC_LIMIT:
        raise ValueError("normalization lengths must be at most 2**24")
    output_projection._shape((heads, head_dim, groups, o_rank, hidden))
    rope._shape((heads, head_dim, _ROPE_DIM))
    return values


def _selection(selection, position, visible_rows):
    """Check the observable descriptor metadata before any payload snapshot."""
    if not isinstance(selection, CompressedAttentionSelection):
        raise TypeError("selection must be a CompressedAttentionSelection")
    if _integer(selection.position, "selection.position") != position:
        raise ValueError("selection.position must equal position")
    if _integer(selection.visible_rows, "selection.visible_rows") != visible_rows:
        raise ValueError("selection.visible_rows must equal the visible rows")
    _sequence_metadata(selection.selected, "selection.selected")
    expected = min(_TOPK, visible_rows)
    if len(selection.selected) != expected:
        raise ValueError(
            "selection.selected must contain min(K, visible rows) slots"
        )
    return expected


def _prepare(input_bf16, position, history, selection, params, *, shape):
    """Validate all metadata, snapshot every payload and check external domains."""
    if not isinstance(params, ReuseCompressedAttentionParams):
        raise TypeError("params must be ReuseCompressedAttentionParams")
    if not isinstance(history, ReuseCompressedAttentionHistory):
        raise TypeError("history must be ReuseCompressedAttentionHistory")

    hidden, q_rank, heads, head_dim, groups, o_rank = _shape(shape)
    position = _integer(position, "position")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position is outside the model context")
    local_rows = min(position, _WINDOW - 1)
    compressed_rows = (position + 1) // _RATIO
    selection_length = _selection(selection, position, compressed_rows)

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
        raise ValueError("FP8 matrices do not match the compressed-attention shape")
    grouped_shape, grouped_sequence = _grouped_matrix_metadata(params.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the compressed-attention groups")

    sequences = (
        (input_bf16, "input_bf16", hidden),
        (history.swa_bf16, "history.swa_bf16", local_rows * head_dim),
        (params.q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (params.kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (params.sink_bits, "sink_bits", heads),
        (history.main_packed, "history.main_packed", compressed_rows * head_dim // 2),
        (history.main_scales, "history.main_scales", compressed_rows * head_dim // 16),
    )
    sequences += tuple(entry for _, entries in metadata for entry in entries)
    sequences += (grouped_sequence,)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected_length) in zip(lengths, sequences):
        if length != expected_length:
            raise ValueError(f"{name} length does not match compressed-attention metadata")
    snapshots = tuple(
        _snapshot(values, name, expected_length, length)
        for (values, name, expected_length), length in zip(sequences, lengths)
    )
    selected = _snapshot(
        selection.selected, "selection.selected", selection_length, selection_length
    )

    inputs = _encoded(snapshots[0], 16)
    local_history = _encoded(snapshots[1], 16)
    q_weight = _encoded(snapshots[2], 16)
    kv_weight = _encoded(snapshots[3], 16)
    sink = _encoded(snapshots[4], 32)
    main_packed = _encoded(snapshots[5], 8)
    main_scales = _encoded(snapshots[6], 8)

    for values, name in (
        (inputs, "input"),
        (local_history, "history.swa"),
        (q_weight, "q norm weight"),
        (kv_weight, "kv norm weight"),
    ):
        _require_finite_bf16(values, name)
    sparse._finite_values(sink, 32, "sink_bits")

    fp8 = tuple(
        _matrix_snapshot(n, k, snapshots[offset], snapshots[offset + 1])
        for (n, k), offset in zip(expected, (7, 9, 11, 13))
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[15], "wo_a.weight_bf16")
    )
    attention._require_positive_main_scales(main_scales)

    previous = -1
    for slot in selected:
        _integer(slot, "selection.selected slot")
        if not 0 <= slot < compressed_rows:
            raise ValueError("selection slots must name visible compressed rows")
        if slot <= previous:
            raise ValueError("selection slots must be strictly ascending")
        previous = slot

    return _Prepared(
        position,
        inputs,
        local_history,
        main_packed,
        main_scales,
        selected,
        fp8[0],
        q_weight,
        fp8[1],
        fp8[2],
        kv_weight,
        grouped,
        fp8[3],
        sink,
    )


def _evaluate(input_bf16, position, history, selection, params, *,
              shape=_MODEL_SHAPE, observe=False,
              max_precision=_DEFAULT_MAX_PRECISION):
    """Run the shared Reuse core; private shapes support small probes."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = _shape(shape)
    max_precision = attention._precision(max_precision)

    prepared = _prepare(
        input_bf16, position, history, selection, params, shape=shape,
    )
    hidden, _, heads, head_dim, groups, o_rank = shape
    p = prepared.position

    _, rotated_q, current_kv = _project(
        prepared.inputs, prepared.wq_a, prepared.q_weight, prepared.wq_b,
        prepared.wkv, prepared.kv_weight, p,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    candidates, indices, attention_out, inverse, hidden_result = _consume(
        rotated_q, prepared.swa, current_kv, prepared.main_packed,
        prepared.main_scales, prepared.selected, p, prepared.sink,
        prepared.wo_a, prepared.wo_b,
        hidden=hidden, heads=heads, head_dim=head_dim, groups=groups,
        o_rank=o_rank, max_precision=max_precision,
    )
    output = ReuseCompressedAttentionOutput(hidden_result, current_kv)
    if observe:
        return ReuseCompressedAttentionTrace(
            output, rotated_q, candidates, indices, attention_out, inverse,
        )
    return output


def reuse_compressed_attention(
    input_bf16: Sequence[int], position: int,
    history: ReuseCompressedAttentionHistory,
    selection: CompressedAttentionSelection,
    params: ReuseCompressedAttentionParams,
) -> ReuseCompressedAttentionOutput:
    """Return the layer's output projection and consumed local KV row."""
    return _evaluate(
        input_bf16, position, history, selection, params,
        shape=_MODEL_SHAPE, observe=False,
    )


def trace_reuse_compressed_attention(
    input_bf16: Sequence[int], position: int,
    history: ReuseCompressedAttentionHistory,
    selection: CompressedAttentionSelection,
    params: ReuseCompressedAttentionParams,
) -> ReuseCompressedAttentionTrace:
    """Observe the same execution core at the contracted seams."""
    return _evaluate(
        input_bf16, position, history, selection, params,
        shape=_MODEL_SHAPE, observe=True,
    )
