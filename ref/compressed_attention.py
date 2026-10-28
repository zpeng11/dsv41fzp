"""P0052: single-token Full compressed attention over an explicit two-way history.

The reference composes the existing projection, normalization, fixed YaRN,
quantization/dequantization, Full indexer, sparse attention and output projection
cores under docs/COMPRESSED_ATTENTION.md.  Every external material is validated
and snapshotted before numerical work.  Ordinary and trace entries share one
core and differ only in which actual seams that execution returns.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ref import attention_output_projection as output_projection
from ref import rope, sparse_attention as sparse
from ref import swa_attention as swa
from ref._rope_math import (
    _DEFAULT_MAX_PRECISION,
    _MODEL,
    _validate_precision,
)
from ref.act_quant import act_quant
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_matrix_metadata,
    _validated_snapshot,
)
from ref.dequant import (
    Tensor,
    dequantize_index_k,
    dequantize_main_kv,
    dequantize_swa,
)
from ref.formats import decode_e4m3fn
from ref.fp8_linear import (
    FP8Matrix,
    _matrix_metadata,
    _matrix_snapshot,
    fp8_linear,
)
from ref.full_indexer import (
    FullIndexerHistory,
    FullIndexerParams,
    _full_indexer,
    _shape as _index_shape,
    full_indexer,
)
from ref.mhc import _STATISTIC_LIMIT, rms_norm
from ref.shared_expert import (
    _dimension,
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


# D, R, A, L, G, O rank, index heads and index row width from docs/MODEL.md.
_MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024, 32, 128)
_HIDDEN, _Q_RANK, _HEADS, _HEAD_DIM, _GROUPS, _O_RANK, _INDEX_HEADS, _INDEX_HEAD_DIM = (
    _MODEL_SHAPE
)
_WINDOW = 128
_TOPK = 512
_RATIO = 2
_ROPE_DIM = _MODEL["rope_dim"]
_CONTEXT = _MODEL["context_limit"]
_PRECISIONS = (192, 384, 768, 1536, 3072, 6144, 12288)


@dataclass(frozen=True)
class CompressedAttentionHistory:
    swa_bf16: Sequence[int]
    main_packed: Sequence[int]
    main_scales: Sequence[int]
    index: FullIndexerHistory


@dataclass(frozen=True)
class CompressedAttentionParams:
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
class CompressedAttentionOutput:
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class CompressedAttentionTrace:
    output: CompressedAttentionOutput
    qr_bf16: tuple[int, ...]
    projected_q_bf16: tuple[int, ...]
    projected_kv_bf16: tuple[int, ...]
    rotated_q_bf16: tuple[int, ...]
    rotated_kv_bf16: tuple[int, ...]
    kv_codes: tuple[int, ...]
    kv_scales: tuple[int, ...]
    selected: tuple[int, ...]
    candidates_bf16: tuple[int, ...]
    indices: tuple[int, ...]
    attention_bf16: tuple[int, ...]
    inverse_bf16: tuple[int, ...]


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _shape(shape):
    """Validate a private model-like shape against every reused component."""
    try:
        values = tuple(shape)
    except TypeError as error:
        raise TypeError("shape must be an eight-dimensional sequence") from error
    if len(values) != 8:
        raise ValueError("shape must contain D, R, A, L, G, O rank, index heads and I")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("shape dimensions must be integers")
        if value <= 0:
            raise ValueError("shape dimensions must be positive")

    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_head_dim = (
        values
    )
    _dimension(hidden)
    _dimension(q_rank)
    _dimension(head_dim)
    if (heads * head_dim) % 32:
        raise ValueError("A*L must satisfy the FP8 row group")
    if q_rank > _STATISTIC_LIMIT or head_dim > _STATISTIC_LIMIT:
        raise ValueError("normalization lengths must be at most 2**24")
    output_projection._shape((heads, head_dim, groups, o_rank, hidden))
    rope._shape((heads, head_dim, _ROPE_DIM))
    _index_shape(hidden, q_rank, index_heads, index_head_dim)
    return values


def _precision(max_precision):
    max_precision = _validate_precision(max_precision, "max_precision")
    if max_precision not in _PRECISIONS:
        raise ValueError("max_precision must be one of the certified budgets")
    return max_precision


def _require_positive_main_scales(values):
    """Accept exactly the decoder's positive finite E4M3FN scale encodings."""
    for code in values:
        value = decode_e4m3fn(code)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("main KV scales must be strictly positive E4M3FN")


def _check_index_history(packed, scales, rows, index_head_dim):
    """Reconstruct every declared index row with the existing decoder."""
    packed_stride = index_head_dim // 2
    scale_stride = index_head_dim // 32
    for row in range(rows):
        reconstructed = dequantize_index_k(
            Tensor(
                packed[row * packed_stride:(row + 1) * packed_stride],
                (packed_stride,),
            ),
            Tensor(
                scales[row * scale_stride:(row + 1) * scale_stride],
                (scale_stride,),
            ),
            output="bf16",
        ).data
        _require_finite_bf16(reconstructed, "history reconstructed index row")


def _prepare(input_bf16, position, history, params, *, shape):
    """Validate all metadata, snapshot every payload and check external domains."""
    if not isinstance(params, CompressedAttentionParams):
        raise TypeError("params must be CompressedAttentionParams")
    if not isinstance(history, CompressedAttentionHistory):
        raise TypeError("history must be CompressedAttentionHistory")
    if not isinstance(history.index, FullIndexerHistory):
        raise TypeError("history.index must be FullIndexerHistory")
    if not isinstance(params.indexer, FullIndexerParams):
        raise TypeError("params.indexer must be FullIndexerParams")

    hidden, q_rank, heads, head_dim, groups, o_rank, index_heads, index_head_dim = (
        _shape(shape)
    )
    position = _integer(position, "position")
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
        raise ValueError("FP8 matrices do not match the compressed-attention shape")
    index_shape, index_sequences = _matrix_metadata(
        params.indexer.wq_b, "indexer.wq_b"
    )
    if index_shape != (index_heads * index_head_dim, q_rank):
        raise ValueError("indexer.wq_b shape does not match the index head layout")
    grouped_shape, grouped_sequence = _grouped_matrix_metadata(
        params.wo_a, "wo_a"
    )
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the compressed-attention groups")

    local_rows = min(position, _WINDOW - 1)
    compressed_rows = (position + 1) // _RATIO
    sequences = (
        (input_bf16, "input_bf16", hidden),
        (history.swa_bf16, "history.swa_bf16", local_rows * head_dim),
        (params.q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (params.kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (params.sink_bits, "sink_bits", heads),
        (
            params.indexer.weights_proj_bf16,
            "indexer.weights_proj_bf16",
            index_heads * hidden,
        ),
        (history.main_packed, "history.main_packed", compressed_rows * head_dim // 2),
        (history.main_scales, "history.main_scales", compressed_rows * head_dim // 16),
        (history.index.packed, "history.index.packed", compressed_rows * index_head_dim // 2),
        (history.index.scales, "history.index.scales", compressed_rows * index_head_dim // 32),
    )
    sequences += tuple(
        entry for _, entries in metadata for entry in entries
    )
    sequences += tuple(index_sequences) + (grouped_sequence,)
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

    inputs = _encoded(snapshots[0], 16)
    local_history = _encoded(snapshots[1], 16)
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
        (local_history, "history.swa"),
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

    _require_positive_main_scales(main_scales)
    _check_index_history(
        index_packed, index_scales, compressed_rows, index_head_dim
    )

    indexer = FullIndexerParams(index_matrix, index_weights)
    history_snapshot = FullIndexerHistory(index_packed, index_scales)
    return (
        position,
        inputs,
        local_history,
        q_weight,
        kv_weight,
        sink,
        main_packed,
        main_scales,
        history_snapshot,
        fp8[0],
        fp8[1],
        fp8[2],
        grouped,
        fp8[3],
        indexer,
    )


def _select_slots(inputs, qr, position, index_history, indexer, *, shape,
                  max_precision):
    hidden, q_rank, _, _, _, _, index_heads, index_head_dim = shape
    if (hidden, q_rank, index_heads, index_head_dim) == (
        _HIDDEN, _Q_RANK, _INDEX_HEADS, _INDEX_HEAD_DIM
    ) and max_precision == _DEFAULT_MAX_PRECISION:
        return full_indexer(inputs, qr, position, index_history, indexer)
    return _full_indexer(
        inputs, qr, position, index_history, indexer,
        dim=hidden, q_rank=q_rank, heads=index_heads,
        index_head_dim=index_head_dim, observe=False,
        max_precision=max_precision,
    )


def _evaluate(input_bf16, position, history, params, *, observe=False,
              shape=_MODEL_SHAPE, max_precision=_DEFAULT_MAX_PRECISION):
    """Run the public composition core; private shapes support small probes."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = _shape(shape)
    max_precision = _precision(max_precision)
    (position, inputs, local_history, q_weight, kv_weight, sink,
     main_packed, main_scales, index_history, wq_a, wq_b, wkv, wo_a, wo_b,
     indexer) = _prepare(
        input_bf16, position, history, params, shape=shape,
    )
    hidden, q_rank, heads, head_dim, groups, o_rank, _, _ = shape

    q_a = fp8_linear(inputs, wq_a)
    qr = rms_norm(q_a, q_weight)
    projected_q = fp8_linear(qr, wq_b)
    kv_projected = fp8_linear(inputs, wkv)
    projected_kv = rms_norm(kv_projected, kv_weight)

    rotated_q, rotated_kv = rope._evaluate(
        position, "yarn", projected_q, projected_kv,
        shape=(heads, head_dim, _ROPE_DIM), max_precision=max_precision,
    )
    kv_codes, kv_scales = act_quant(rotated_kv)
    current_kv = dequantize_swa(
        Tensor(kv_codes, (head_dim,)),
        Tensor(kv_scales, (head_dim // 32,)),
        output="bf16",
    ).data

    selected = _select_slots(
        inputs, qr, position, index_history, indexer,
        shape=shape, max_precision=max_precision,
    )

    local_rows = min(position, _WINDOW - 1)
    source_rows = local_rows + 1
    candidates = tuple(local_history) + tuple(current_kv)
    packed_stride = head_dim // 2
    scale_stride = head_dim // 16
    for slot in selected:
        row = dequantize_main_kv(
            Tensor(
                main_packed[slot * packed_stride:(slot + 1) * packed_stride],
                (packed_stride,),
            ),
            Tensor(
                main_scales[slot * scale_stride:(slot + 1) * scale_stride],
                (scale_stride,),
            ),
            output="bf16",
        ).data
        candidates += tuple(row)
    indices = swa._indices(position) + tuple(
        source_rows + offset for offset in range(len(selected))
    )

    attention = sparse._evaluate(
        rotated_q, candidates, source_rows + len(selected), indices, sink,
        shape=sparse._Shape(
            heads, head_dim, _CONTEXT + _WINDOW, _WINDOW + _TOPK,
        ),
        max_precision=max_precision,
    )
    inverse = rope._evaluate(
        position, "yarn", attention, inverse=True,
        shape=(heads, head_dim, _ROPE_DIM), max_precision=max_precision,
    )
    hidden_result = output_projection._evaluate(
        inverse, wo_a, wo_b, observe=False,
        shape=(heads, head_dim, groups, o_rank, hidden),
    )
    output = CompressedAttentionOutput(hidden_result, current_kv)
    if observe:
        return CompressedAttentionTrace(
            output, qr, projected_q, projected_kv, rotated_q, rotated_kv,
            kv_codes, kv_scales, selected, candidates, indices, attention,
            inverse,
        )
    return output


def compressed_attention(
    input_bf16: Sequence[int], position: int,
    history: CompressedAttentionHistory,
    params: CompressedAttentionParams,
) -> CompressedAttentionOutput:
    """Return the fixed model's full output and consumed local KV row."""
    return _evaluate(
        input_bf16, position, history, params, observe=False,
        shape=_MODEL_SHAPE,
    )


def trace_compressed_attention(
    input_bf16: Sequence[int], position: int,
    history: CompressedAttentionHistory,
    params: CompressedAttentionParams,
) -> CompressedAttentionTrace:
    """Observe the same execution core at the contracted seams."""
    return _evaluate(
        input_bf16, position, history, params, observe=True,
        shape=_MODEL_SHAPE,
    )
