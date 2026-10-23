"""P0043: single-token SWA sublayer composition under docs/SWA_SUBLAYER.md.

All external metadata and shapes are checked before any payload snapshot. Every
material is then snapshotted and validated before the ordinary mHC, RMSNorm,
and SWA entry points are wired in their contracted order. The ordinary and
observing interfaces share one numerical core; observation retains only the
sublayer boundaries.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import rope, sparse_attention as sparse
from ref import swa_attention as attention
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_metadata,
    _validated_snapshot,
)
from ref.fp8_linear import FP8Matrix, _matrix_metadata, _matrix_snapshot
from ref.mhc import (
    HcParams,
    _H,
    _MIX,
    _STATISTIC_LIMIT,
    _hc_params,
    hc_mixes,
    hc_post,
    hc_pre,
    rms_norm,
)
from ref.router import _require_finite_fp32
from ref.shared_expert import (
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


_MODEL_SHAPE = attention._MODEL_SHAPE
_WINDOW = attention._WINDOW


@dataclass(frozen=True)
class SwaSublayerOutput:
    output_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class SwaSublayerTrace:
    output: SwaSublayerOutput
    post_bits: tuple[int, ...]
    comb_bits: tuple[int, ...]
    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]
    swa_hidden_bf16: tuple[int, ...]


def _hc_metadata(hc_params):
    """Check only the mHC descriptor metadata, without snapshotting its payload."""
    if not isinstance(hc_params, HcParams):
        raise TypeError("hc_params must be an HcParams")
    dim = hc_params.dim
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("dim must be an integer")
    if dim <= 0 or _H * dim > _STATISTIC_LIMIT:
        raise ValueError("dim must be positive with H*D at most 2**24")
    sequences = (
        (hc_params.fn_bits, "fn", _MIX * _H * dim),
        (hc_params.scale_bits, "scale", 3),
        (hc_params.base_bits, "base", _MIX),
    )
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    for values, name, expected in sequences:
        if len(values) != expected:
            raise ValueError(f"{name} length does not match its metadata")
    return dim


def _prepare(
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    hc_params,
    norm_weight_bf16,
    wq_a,
    q_norm_weight_bf16,
    wq_b,
    wkv,
    kv_norm_weight_bf16,
    wo_a,
    wo_b,
    sink_bits,
    *,
    shape,
):
    """Validate the complete metadata union, then snapshot and check every payload."""
    hidden, q_rank, heads, head_dim, groups, o_rank = attention._shape(shape)
    position = sparse._integer(position, "position")
    if not 0 <= position < rope._CONTEXT_LIMIT:
        raise ValueError("position is outside the model context")
    history_rows = min(position, _WINDOW - 1)

    if _hc_metadata(hc_params) != hidden:
        raise ValueError("hc_params.dim must equal D")

    matrices = ((wq_a, "wq_a"), (wq_b, "wq_b"), (wkv, "wkv"), (wo_b, "wo_b"))
    metadata = tuple(_matrix_metadata(matrix, name) for matrix, name in matrices)
    expected = (
        (q_rank, hidden),
        (heads * head_dim, q_rank),
        (head_dim, hidden),
        (hidden, groups * o_rank),
    )
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the SWA model shape")
    grouped_shape, grouped_sequence = _grouped_metadata(wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the SWA model groups")

    sequences = (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
        (norm_weight_bf16, "norm_weight_bf16", hidden),
        (history_bf16, "history_bf16", history_rows * head_dim),
        (q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (sink_bits, "sink_bits", heads),
    ) + tuple(entry for _, entries in metadata[:3] for entry in entries)
    sequences += (grouped_sequence,) + metadata[3][1]
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected_length) in zip(lengths, sequences):
        if length != expected_length:
            raise ValueError(f"{name} length does not match SWA metadata")

    snapshots = tuple(
        _snapshot(values, name, expected_length, length)
        for (values, name, expected_length), length in zip(sequences, lengths)
    )
    residual = _encoded(snapshots[0], 16)
    incoming_pre = _encoded(snapshots[1], 32)
    norm_weight = _encoded(snapshots[2], 16)
    history = _encoded(snapshots[3], 16)
    q_weight = _encoded(snapshots[4], 16)
    kv_weight = _encoded(snapshots[5], 16)
    sink = _encoded(snapshots[6], 32)
    for values, name in ((residual, "residual"), (norm_weight, "norm weight"),
                         (history, "history"), (q_weight, "q norm weight"),
                         (kv_weight, "kv norm weight")):
        _require_finite_bf16(values, name)
    _require_finite_fp32(incoming_pre, "incoming pre")
    _require_finite_fp32(sink, "sink_bits")

    dim, fn, scale, base = _hc_params(hc_params)
    hc = HcParams(dim, fn, scale, base)
    fp8 = tuple(
        _matrix_snapshot(n, k, snapshots[offset], snapshots[offset + 1])
        for (n, k), offset in zip(expected, (7, 9, 11, 14))
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[13], "wo_a.weight_bf16")
    )
    return (
        residual,
        incoming_pre,
        position,
        history,
        hc,
        norm_weight,
        fp8[0],
        q_weight,
        fp8[1],
        fp8[2],
        kv_weight,
        grouped,
        fp8[3],
        sink,
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    hc_params,
    norm_weight_bf16,
    wq_a,
    q_norm_weight_bf16,
    wq_b,
    wkv,
    kv_norm_weight_bf16,
    wo_a,
    wo_b,
    sink_bits,
    *,
    observe=False,
    shape=_MODEL_SHAPE,
):
    """Evaluate one validated SWA sublayer once for both public entry points."""
    shape = attention._shape(shape)
    (
        residual,
        incoming_pre,
        position,
        history,
        hc,
        norm_weight,
        wq_a,
        q_weight,
        wq_b,
        wkv,
        kv_weight,
        wo_a,
        wo_b,
        sink,
    ) = _prepare(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        hc_params,
        norm_weight_bf16,
        wq_a,
        q_norm_weight_bf16,
        wq_b,
        wkv,
        kv_norm_weight_bf16,
        wo_a,
        wo_b,
        sink_bits,
        shape=shape,
    )

    next_pre, post, comb = hc_mixes(residual, hc)
    collapsed = hc_pre(residual, incoming_pre)
    normalized = rms_norm(collapsed, norm_weight)
    swa = attention._evaluate(
        normalized,
        position,
        history,
        wq_a,
        q_weight,
        wq_b,
        wkv,
        kv_weight,
        wo_a,
        wo_b,
        sink,
        observe=False,
        shape=shape,
    )
    output = SwaSublayerOutput(
        hc_post(swa.hidden_bf16, residual, post, comb),
        next_pre,
        swa.current_kv_bf16,
    )
    if observe:
        return SwaSublayerTrace(
            output, post, comb, collapsed, normalized, swa.hidden_bf16
        )
    return output


def swa_sublayer(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    history_bf16: Sequence[int],
    hc_params: HcParams,
    norm_weight_bf16: Sequence[int],
    wq_a: FP8Matrix,
    q_norm_weight_bf16: Sequence[int],
    wq_b: FP8Matrix,
    wkv: FP8Matrix,
    kv_norm_weight_bf16: Sequence[int],
    wo_a: Bf16GroupedMatrix,
    wo_b: FP8Matrix,
    sink_bits: Sequence[int],
) -> SwaSublayerOutput:
    """Evaluate one pure SWA sublayer and return the residual, pre, and KV row."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        hc_params,
        norm_weight_bf16,
        wq_a,
        q_norm_weight_bf16,
        wq_b,
        wkv,
        kv_norm_weight_bf16,
        wo_a,
        wo_b,
        sink_bits,
        observe=False,
        shape=_MODEL_SHAPE,
    )


def trace_swa_sublayer(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    history_bf16: Sequence[int],
    hc_params: HcParams,
    norm_weight_bf16: Sequence[int],
    wq_a: FP8Matrix,
    q_norm_weight_bf16: Sequence[int],
    wq_b: FP8Matrix,
    wkv: FP8Matrix,
    kv_norm_weight_bf16: Sequence[int],
    wo_a: Bf16GroupedMatrix,
    wo_b: FP8Matrix,
    sink_bits: Sequence[int],
) -> SwaSublayerTrace:
    """Observe only SWA sublayer boundaries on the ordinary execution core."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        hc_params,
        norm_weight_bf16,
        wq_a,
        q_norm_weight_bf16,
        wq_b,
        wkv,
        kv_norm_weight_bf16,
        wo_a,
        wo_b,
        sink_bits,
        observe=True,
        shape=_MODEL_SHAPE,
    )
