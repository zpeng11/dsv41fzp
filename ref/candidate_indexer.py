"""P0055: ratio-1 explicit-history candidate indexer under docs/CANDIDATE_INDEXER.md.

The reference composes the existing FP8 projection, BF16 grouped linear, fixed
RoPE and index quantization/dequantization cores, then scores every visible
history row once. Slot selection and the block-level candidate pool are
independent exits of that single score vector. Ordinary and trace entries
differ only in what the same execution core returns.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref._rope_math import _DEFAULT_MAX_PRECISION, _validate_precision
from ref.dequant import Tensor, dequantize_index_k
from ref.expert import _multiply_fp32_bits
from ref.formats import fp32_bits_to_bf16
from ref.fp4_act_quant import fp4_act_quant
from ref.fp8_linear import _matrix_metadata, _matrix_snapshot, fp8_linear
from ref.rope import _factors, _rotate
from ref.bf16_grouped_linear import Bf16GroupedMatrix, bf16_grouped_linear
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)
from ref.full_indexer import (
    _CONTEXT,
    _HEADS,
    _HIDDEN,
    _INDEX_HEAD_DIM,
    _MIXING_SCALE,
    _Q_RANK,
    _ROPE_DIM,
    FullIndexerHistory,
    FullIndexerParams,
    _flatten,
    _require_finite_fp32,
    _score_row,
    _select,
    _shape,
)


_BLOCK_SIZE = 8
_TOPK_BLOCKS = 2_048


@dataclass(frozen=True)
class CandidatePool:
    position: int
    visible_rows: int
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class CandidateIndexerOutput:
    selected: tuple[int, ...]
    pool: CandidatePool


@dataclass(frozen=True)
class CandidateIndexerTrace:
    output: CandidateIndexerOutput
    q_projected_bf16: tuple[int, ...]
    q_rotated_bf16: tuple[int, ...]
    q_packed: tuple[int, ...]
    q_scales: tuple[int, ...]
    weights_projected_bf16: tuple[int, ...]
    weights_scaled_bf16: tuple[int, ...]
    score_bf16: tuple[int, ...]
    block_score_bf16: tuple[int, ...]


def _numeric_key(bits: int) -> int:
    """Order one finite BF16 encoding numerically, treating both zeros as equal."""
    if bits & 0x8000:
        return -(bits & 0x7FFF)
    return bits & 0x7FFF


def _candidate_blocks(scores: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return per-block maxima and the selected block ids from validated scores."""
    _sequence_metadata(scores, "score_bf16")
    length = len(scores)
    if length == 0:
        raise ValueError("score_bf16 must not be empty")
    snapshot = _encoded(_snapshot(scores, "score_bf16", length, length), 16)
    _require_finite_bf16(snapshot, "score_bf16")

    block_count = (length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    block_scores = []
    for block in range(block_count):
        start = block * _BLOCK_SIZE
        stop = min(start + _BLOCK_SIZE, length)
        best = snapshot[start]
        best_key = _numeric_key(best)
        for slot in range(start + 1, stop):
            key = _numeric_key(snapshot[slot])
            if key > best_key:
                best, best_key = snapshot[slot], key
        block_scores.append(best)

    latest = block_count - 1
    ranked = sorted(
        (block for block in range(block_count) if block != latest),
        key=lambda block: (-_numeric_key(block_scores[block]), block),
    )
    limit = min(_TOPK_BLOCKS, block_count)
    chosen = (latest, *ranked[:limit - 1])
    return tuple(block_scores), tuple(sorted(chosen))


def _candidate_prepare(x_bf16, qr_bf16, position, history, params, *,
             dim, q_rank, heads, index_head_dim):
    """Validate all metadata and take every payload snapshot before encoding."""
    if not isinstance(params, FullIndexerParams):
        raise TypeError("params must be FullIndexerParams")
    if not isinstance(history, FullIndexerHistory):
        raise TypeError("history must be FullIndexerHistory")
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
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
        (matrix_sequences[0][0], matrix_sequences[0][1], matrix_sequences[0][2]),
        (matrix_sequences[1][0], matrix_sequences[1][1], matrix_sequences[1][2]),
        (history.packed, "history.packed", rows * packed_stride),
        (history.scales, "history.scales", rows * scale_stride),
    )
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match its metadata")

    snapshots = tuple(
        _snapshot(values, name, expected, length)
        for (values, name, expected), length in zip(sequences, lengths)
    )
    x = _encoded(snapshots[0], 16)
    qr = _encoded(snapshots[1], 16)
    weights_proj = _encoded(snapshots[2], 16)
    packed = _encoded(snapshots[5], 8)
    history_scales = _encoded(snapshots[6], 8)

    _require_finite_bf16(x, "x")
    _require_finite_bf16(qr, "qr")
    _require_finite_bf16(weights_proj, "weights_proj")
    if 0xFF in history_scales:
        raise ValueError("NaN history scale codes are not accepted")

    matrix = _matrix_snapshot(n, k, snapshots[3], snapshots[4])
    k_rows = []
    for row in range(rows):
        reconstructed = dequantize_index_k(
            Tensor(packed[row * packed_stride:(row + 1) * packed_stride],
                   (packed_stride,)),
            Tensor(history_scales[row * scale_stride:(row + 1) * scale_stride],
                   (scale_stride,)),
            output="bf16",
        ).data
        _require_finite_bf16(reconstructed, "history reconstructed row")
        k_rows.append(reconstructed)
    return position, rows, x, qr, weights_proj, matrix, tuple(k_rows)


def _query_and_weights(position, x, qr, weights_proj, matrix, *, heads, dim,
                       index_head_dim, max_precision):
    """Compose the contracted Q and mixing-weight stages from upstream cores."""
    q_projected = fp8_linear(qr, matrix)
    _require_finite_bf16(q_projected, "q projected")
    _, _, cosines, sines = _factors(position, "yarn", max_precision)
    q_rotated, _ = _rotate(
        q_projected, cosines, sines, heads=heads,
        head_dim=index_head_dim, rope_dim=_ROPE_DIM, inverse=False,
    )
    _require_finite_bf16(q_rotated, "q rotated")

    packed_parts, scale_parts, reconstructed_parts = [], [], []
    for head in range(heads):
        base = head * index_head_dim
        packed, scales = fp4_act_quant(
            q_rotated[base:base + index_head_dim], "index_qk",
        )
        reconstructed = dequantize_index_k(
            Tensor(packed, (index_head_dim // 2,)),
            Tensor(scales, (index_head_dim // 32,)),
            output="bf16",
        ).data
        _require_finite_bf16(reconstructed, "q reconstructed")
        packed_parts.append(packed)
        scale_parts.append(scales)
        reconstructed_parts.append(reconstructed)
    q_packed = _flatten(packed_parts)
    q_scales = _flatten(scale_parts)
    q_reconstructed = _flatten(reconstructed_parts)

    weights_projected = bf16_grouped_linear(
        x, Bf16GroupedMatrix(1, heads, dim, weights_proj),
    )
    _require_finite_bf16(weights_projected, "weights projected")
    weights_scaled = []
    for head in range(heads):
        weighted = _multiply_fp32_bits(
            weights_projected[head] << 16, _MIXING_SCALE,
        )
        _require_finite_fp32(weighted, "indexer mixing product")
        scaled_bf16 = fp32_bits_to_bf16(weighted)
        if (scaled_bf16 & 0x7F80) == 0x7F80:
            raise ValueError("indexer scaled weight is nonfinite")
        weights_scaled.append(scaled_bf16)
    return (
        q_projected, q_rotated, q_packed, q_scales, q_reconstructed,
        weights_projected, tuple(weights_scaled),
    )


def _candidate_indexer(x_bf16, qr_bf16, position, history, params, *, dim,
                       q_rank, heads, index_head_dim, observe=False,
                       max_precision=_DEFAULT_MAX_PRECISION):
    """Run the public composition core at component-compatible private dimensions."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    dim, q_rank, heads, index_head_dim = _shape(
        dim, q_rank, heads, index_head_dim,
    )
    max_precision = _validate_precision(max_precision, "max_precision")
    position, rows, x, qr, weights_proj, matrix, k_rows = _candidate_prepare(
        x_bf16, qr_bf16, position, history, params,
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
    selected = _select(scores)
    block_scores, blocks = _candidate_blocks(scores)
    output = CandidateIndexerOutput(
        selected, CandidatePool(position, rows, blocks),
    )
    if observe:
        return CandidateIndexerTrace(
            output, q_projected, q_rotated, q_packed, q_scales,
            weights_projected, weights_scaled, scores, block_scores,
        )
    return output


def candidate_indexer(x_bf16: Sequence[int], qr_bf16: Sequence[int],
                      position: int, history: FullIndexerHistory,
                      params: FullIndexerParams) -> CandidateIndexerOutput:
    """Return the current slot selection and its candidate pool."""
    return _candidate_indexer(
        x_bf16, qr_bf16, position, history, params,
        dim=_HIDDEN, q_rank=_Q_RANK, heads=_HEADS,
        index_head_dim=_INDEX_HEAD_DIM, observe=False,
    )


def trace_candidate_indexer(x_bf16: Sequence[int], qr_bf16: Sequence[int],
                            position: int, history: FullIndexerHistory,
                            params: FullIndexerParams) -> CandidateIndexerTrace:
    """Observe the same execution core at the contracted seams."""
    return _candidate_indexer(
        x_bf16, qr_bf16, position, history, params,
        dim=_HIDDEN, q_rank=_Q_RANK, heads=_HEADS,
        index_head_dim=_INDEX_HEAD_DIM, observe=True,
    )
