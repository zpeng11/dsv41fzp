"""P0042: single-token pure SWA composition under docs/SWA_ATTENTION.md.

History is a caller-owned chronological snapshot. All external material is
validated and snapshotted before numerical work; hidden output and the current
quantized-back KV row are returned together, only after every stage succeeds.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import attention_output_projection as output_projection
from ref import attention_projection as projection
from ref import rope, sparse_attention as sparse
from ref.act_quant import act_quant
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_metadata,
    _validated_snapshot,
)
from ref.dequant import Tensor, dequantize_swa
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.mhc import _STATISTIC_LIMIT
from ref.shared_expert import (
    _dimension,
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


# D, Q rank, A, L, G, O rank and window follow docs/MODEL.md.
_MODEL_SHAPE = (5120, 1280, 64, 512, 8, 1024)
_WINDOW = 128


@dataclass(frozen=True)
class SwaAttentionOutput:
    hidden_bf16: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class SwaAttentionTrace:
    output: SwaAttentionOutput
    projected_q_bf16: tuple[int, ...]
    projected_kv_bf16: tuple[int, ...]
    rotated_q_bf16: tuple[int, ...]
    rotated_kv_bf16: tuple[int, ...]
    kv_codes: tuple[int, ...]
    kv_scales: tuple[int, ...]
    window_bf16: tuple[int, ...]
    indices: tuple[int, ...]
    attention_bf16: tuple[int, ...]
    inverse_bf16: tuple[int, ...]


def _shape(shape):
    """Private probes keep the model's window, position domain and RoPE width."""
    values = tuple(shape)
    if len(values) != 6:
        raise ValueError("shape must contain D, Q rank, A, L, G and O rank")
    hidden, q_rank, heads, head_dim, groups, o_rank = values
    output_projection._shape((heads, head_dim, groups, o_rank, hidden))
    _dimension(hidden)
    _dimension(q_rank)
    _dimension(head_dim)
    rope._shape((heads, head_dim, 64))
    if q_rank > _STATISTIC_LIMIT or head_dim > _STATISTIC_LIMIT:
        raise ValueError("normalization lengths must be at most 2**24")
    return values


def _prepare(input_bf16, position, history_bf16, wq_a, q_norm_weight_bf16,
             wq_b, wkv, kv_norm_weight_bf16, wo_a, wo_b, sink_bits, *, shape):
    """Validate the complete metadata union before snapshotting any payload."""
    hidden, q_rank, heads, head_dim, groups, o_rank = _shape(shape)
    position = sparse._integer(position, "position")
    if not 0 <= position < rope._CONTEXT_LIMIT:
        raise ValueError("position is outside the model context")
    history_rows = min(position, _WINDOW - 1)
    matrices = ((wq_a, "wq_a"), (wq_b, "wq_b"), (wkv, "wkv"), (wo_b, "wo_b"))
    metadata = tuple(_matrix_metadata(matrix, name) for matrix, name in matrices)
    expected = ((q_rank, hidden), (heads * head_dim, q_rank),
                (head_dim, hidden), (hidden, groups * o_rank))
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the SWA model shape")
    grouped_shape, grouped_sequence = _grouped_metadata(wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the SWA model groups")

    sequences = (
        (input_bf16, "input_bf16", hidden),
        (history_bf16, "history_bf16", history_rows * head_dim),
        (q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (sink_bits, "sink_bits", heads),
    ) + tuple(entry for _, entries in metadata[:3] for entry in entries)
    sequences += (grouped_sequence,) + metadata[3][1]
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, count) in zip(lengths, sequences):
        if length != count:
            raise ValueError(f"{name} length does not match SWA metadata")
    snapshots = tuple(
        _snapshot(values, name, count, length)
        for (values, name, count), length in zip(sequences, lengths)
    )

    inputs, history, q_weight, kv_weight = (
        _encoded(values, 16) for values in snapshots[:4]
    )
    for values, name in ((inputs, "input"), (history, "history"),
                         (q_weight, "q norm weight"), (kv_weight, "kv norm weight")):
        _require_finite_bf16(values, name)
    sink = snapshots[4]
    sparse._finite_values(sink, 32, "sink_bits")
    fp8 = tuple(
        _matrix_snapshot(n, k, snapshots[offset], snapshots[offset + 1])
        for (n, k), offset in zip(expected, (5, 7, 9, 12))
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[11], "wo_a.weight_bf16")
    )
    return (inputs, position, history, fp8[0], q_weight, fp8[1], fp8[2],
            kv_weight, grouped, fp8[3], sink)


def _indices(position):
    """Preserve official single-token candidate slots, including leading masks."""
    if position == 0:
        return (0,)
    rows = min(position + 1, _WINDOW)
    return (-1,) * (_WINDOW - rows) + tuple(range(rows))


def _evaluate(input_bf16, position, history_bf16, wq_a, q_norm_weight_bf16,
              wq_b, wkv, kv_norm_weight_bf16, wo_a, wo_b, sink_bits,
              *, observe=False, shape=_MODEL_SHAPE):
    """Compose real component results; private shapes only reduce matrix sizes."""
    shape = _shape(shape)
    (inputs, position, history, wq_a, q_weight, wq_b, wkv, kv_weight,
     wo_a, wo_b, sink) = _prepare(
        input_bf16, position, history_bf16, wq_a, q_norm_weight_bf16,
        wq_b, wkv, kv_norm_weight_bf16, wo_a, wo_b, sink_bits, shape=shape,
    )
    hidden, q_rank, heads, head_dim, groups, o_rank = shape
    projected = projection._evaluate(
        inputs, wq_a, q_weight, wq_b, wkv, kv_weight,
        observe=False, shape=(hidden, q_rank, heads, head_dim),
    )
    rope_shape = (heads, head_dim, 64)
    rotated_q, rotated_kv = rope._evaluate(
        position, "base", projected.q_bf16, projected.kv_bf16, shape=rope_shape,
    )
    codes, scales = act_quant(rotated_kv)
    current = dequantize_swa(
        Tensor(codes, (head_dim,)), Tensor(scales, (head_dim // 32,)), output="bf16",
    ).data
    window = history + current
    indices = _indices(position)
    attention = sparse._evaluate(
        rotated_q, window, len(window) // head_dim, indices, sink,
        shape=sparse._Shape(heads, head_dim, _WINDOW, _WINDOW),
    )
    inverse = rope._evaluate(
        position, "base", attention, inverse=True, shape=rope_shape,
    )
    hidden_result = output_projection._evaluate(
        inverse, wo_a, wo_b, observe=False,
        shape=(heads, head_dim, groups, o_rank, hidden),
    )
    result = SwaAttentionOutput(hidden_result, current)
    if observe:
        return SwaAttentionTrace(
            result, projected.q_bf16, projected.kv_bf16, rotated_q, rotated_kv,
            codes, scales, window, indices, attention, inverse,
        )
    return result


def swa_attention(
    input_bf16: Sequence[int], position: int, history_bf16: Sequence[int],
    wq_a: FP8Matrix, q_norm_weight_bf16: Sequence[int], wq_b: FP8Matrix,
    wkv: FP8Matrix, kv_norm_weight_bf16: Sequence[int], wo_a: Bf16GroupedMatrix,
    wo_b: FP8Matrix, sink_bits: Sequence[int],
) -> SwaAttentionOutput:
    """Return complete hidden output and the same step's consumed SWA KV row."""
    return _evaluate(
        input_bf16, position, history_bf16, wq_a, q_norm_weight_bf16,
        wq_b, wkv, kv_norm_weight_bf16, wo_a, wo_b, sink_bits,
        observe=False, shape=_MODEL_SHAPE,
    )


def trace_swa_attention(
    input_bf16: Sequence[int], position: int, history_bf16: Sequence[int],
    wq_a: FP8Matrix, q_norm_weight_bf16: Sequence[int], wq_b: FP8Matrix,
    wkv: FP8Matrix, kv_norm_weight_bf16: Sequence[int], wo_a: Bf16GroupedMatrix,
    wo_b: FP8Matrix, sink_bits: Sequence[int],
) -> SwaAttentionTrace:
    """Observe actual composition boundaries without rebuilding upstream traces."""
    return _evaluate(
        input_bf16, position, history_bf16, wq_a, q_norm_weight_bf16,
        wq_b, wkv, kv_norm_weight_bf16, wo_a, wo_b, sink_bits,
        observe=True, shape=_MODEL_SHAPE,
    )
