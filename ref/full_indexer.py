"""P0051: explicit-history single-query Full indexer reference under docs/ATTENTION.md.

The reference composes the existing FP8 projection, BF16 grouped linear, fixed
RoPE and index quantization/dequantization cores. Every payload is snapshotted
and externally checked before the shared numerical core runs; ordinary and trace
entries differ only in what that same execution returns.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref._rope_math import _DEFAULT_MAX_PRECISION, _MODEL, _validate_precision
from ref.bf16_grouped_linear import Bf16GroupedMatrix, bf16_grouped_linear
from ref.dequant import Tensor, dequantize_index_k
from ref.expert import _multiply_fp32_bits
from ref.formats import fp32_bits_to_bf16
from ref.fp4_act_quant import fp4_act_quant
from ref.fp8_compute import _add_bits
from ref.fp8_linear import _matrix_metadata, _matrix_snapshot, fp8_linear
from ref.rope import _factors, _rotate
from ref.shared_expert import (
    FP8Matrix,
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_HIDDEN = 5120
_Q_RANK = 1280
_HEADS = 32
_INDEX_HEAD_DIM = 128
_TOPK = 512
_RATIO = 2
_ROPE_DIM = _MODEL["rope_dim"]
_CONTEXT = _MODEL["context_limit"]
_MIXING_SCALE = 0x3C800000
_INF = 0x7F800000


@dataclass(frozen=True)
class FullIndexerParams:
    wq_b: FP8Matrix
    weights_proj_bf16: Sequence[int]


@dataclass(frozen=True)
class FullIndexerHistory:
    packed: Sequence[int]
    scales: Sequence[int]


@dataclass(frozen=True)
class FullIndexerTrace:
    output: tuple[int, ...]
    q_projected_bf16: tuple[int, ...]
    q_rotated_bf16: tuple[int, ...]
    q_packed: tuple[int, ...]
    q_scales: tuple[int, ...]
    weights_projected_bf16: tuple[int, ...]
    weights_scaled_bf16: tuple[int, ...]
    score_bf16: tuple[int, ...]


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _positive(value, name):
    value = _integer(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _shape(dim, q_rank, heads, index_head_dim):
    dim = _positive(dim, "dim")
    q_rank = _positive(q_rank, "q_rank")
    heads = _positive(heads, "heads")
    index_head_dim = _positive(index_head_dim, "index_head_dim")
    if dim % 32 or q_rank % 32:
        raise ValueError("dim and q_rank must be positive multiples of 32")
    if index_head_dim < _ROPE_DIM or index_head_dim % 32:
        raise ValueError("index_head_dim must preserve the rotary tail and FP4 groups")
    if (heads * index_head_dim) % 32:
        raise ValueError("heads*index_head_dim must satisfy the FP8 row group")
    return dim, q_rank, heads, index_head_dim


def _require_finite_fp32(bits, name):
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError(f"{name} is nonfinite")


def _prepare(x_bf16, qr_bf16, position, history, params, *,
             dim, q_rank, heads, index_head_dim):
    """Validate all metadata and take every payload snapshot before encoding."""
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

    rows = (position + 1) // _RATIO
    sequences = (
        (x_bf16, "x_bf16", dim),
        (qr_bf16, "qr_bf16", q_rank),
        (params.weights_proj_bf16, "weights_proj_bf16", heads * dim),
        (matrix_sequences[0][0], matrix_sequences[0][1], matrix_sequences[0][2]),
        (matrix_sequences[1][0], matrix_sequences[1][1], matrix_sequences[1][2]),
        (history.packed, "history.packed", rows * index_head_dim // 2),
        (history.scales, "history.scales", rows * index_head_dim // 32),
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
    packed_stride = index_head_dim // 2
    scale_stride = index_head_dim // 32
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


def _score_row(q, k, scaled_weights, heads, I):
    """Score one history row with the staged binary32/BF16 reduction."""
    head_sum = 0
    for head in range(heads):
        base = head * I
        dot = 0
        for channel in range(I):
            product = _multiply_fp32_bits(
                q[base + channel] << 16,
                k[channel] << 16,
            )
            _require_finite_fp32(product, "indexer dot product")
            dot = _add_bits(dot, product)
            _require_finite_fp32(dot, "indexer dot accumulator")
        dot_bf16 = fp32_bits_to_bf16(dot)
        if (dot_bf16 & 0x7F80) == 0x7F80:
            raise ValueError("indexer dot is nonfinite")
        relu_bf16 = 0 if (dot_bf16 & 0x8000 or
                          (dot_bf16 & 0x7FFF) == 0) else dot_bf16
        weighted = _multiply_fp32_bits(
            relu_bf16 << 16, scaled_weights[head] << 16,
        )
        _require_finite_fp32(weighted, "indexer weighted product")
        weighted_bf16 = fp32_bits_to_bf16(weighted)
        if (weighted_bf16 & 0x7F80) == 0x7F80:
            raise ValueError("indexer weighted score is nonfinite")
        head_sum = _add_bits(head_sum, weighted_bf16 << 16)
        _require_finite_fp32(head_sum, "indexer head sum")
    score_bf16 = fp32_bits_to_bf16(head_sum)
    if (score_bf16 & 0x7F80) == 0x7F80:
        raise ValueError("indexer score is nonfinite")
    return score_bf16


def _select(scores):
    """Return ascending slots chosen by score descending and slot ascending."""
    def order_key(index):
        bits = scores[index]
        magnitude = bits & 0x7FFF
        numeric = -magnitude if bits & 0x8000 else magnitude
        return -numeric, index

    return tuple(sorted(sorted(range(len(scores)), key=order_key)[:_TOPK]))


def _flatten(parts):
    return tuple(value for part in parts for value in part)


def _full_indexer(x_bf16, qr_bf16, position, history, params, *, dim, q_rank,
                  heads, index_head_dim, observe=False,
                  max_precision=_DEFAULT_MAX_PRECISION):
    """Run the public composition core at component-compatible private dimensions."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    dim, q_rank, heads, index_head_dim = _shape(
        dim, q_rank, heads, index_head_dim,
    )
    max_precision = _validate_precision(max_precision, "max_precision")
    position, rows, x, qr, weights_proj, matrix, k_rows = _prepare(
        x_bf16, qr_bf16, position, history, params,
        dim=dim, q_rank=q_rank, heads=heads,
        index_head_dim=index_head_dim,
    )
    if rows == 0:
        empty = ()
        if observe:
            return FullIndexerTrace(
                empty, empty, empty, empty, empty, empty, empty, empty,
            )
        return empty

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
    weights_scaled = tuple(weights_scaled)

    scores = tuple(
        _score_row(q_reconstructed, k_row, weights_scaled, heads,
                   index_head_dim)
        for k_row in k_rows
    )
    selected = _select(scores)
    if observe:
        return FullIndexerTrace(
            selected, q_projected, q_rotated, q_packed, q_scales,
            weights_projected, weights_scaled, scores,
        )
    return selected


def full_indexer(x_bf16: Sequence[int], qr_bf16: Sequence[int], position: int,
                 history: FullIndexerHistory,
                 params: FullIndexerParams) -> tuple[int, ...]:
    """Return the selected compressed slots for the current token."""
    return _full_indexer(
        x_bf16, qr_bf16, position, history, params,
        dim=_HIDDEN, q_rank=_Q_RANK, heads=_HEADS,
        index_head_dim=_INDEX_HEAD_DIM, observe=False,
    )


def trace_full_indexer(x_bf16: Sequence[int], qr_bf16: Sequence[int],
                       position: int, history: FullIndexerHistory,
                       params: FullIndexerParams) -> FullIndexerTrace:
    """Observe the same execution core at the contracted seams."""
    return _full_indexer(
        x_bf16, qr_bf16, position, history, params,
        dim=_HIDDEN, q_rank=_Q_RANK, heads=_HEADS,
        index_head_dim=_INDEX_HEAD_DIM, observe=True,
    )
