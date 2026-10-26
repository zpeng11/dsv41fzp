"""P0047: layer.0 to layer.1 single-token composition under docs/TWO_LAYER_FORWARD.md.

All external metadata is checked across both layers first, then every external
payload is snapshotted and validated before layer.0 runs. Layer.1 parameter
snapshots use parameter-only adapters, since its residual and pre do not exist
yet. The ordinary and observing entries share one core built from the two
accepted layer cores; observation adds only the actual cross-layer handoff.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import engram, layer1_block, rope, sparse_attention as sparse
from ref import swa_block as block
from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _matrix_metadata as _grouped_metadata,
    _validated_snapshot,
)
from ref.fp8_linear import _matrix_metadata as _fp8_metadata, _matrix_snapshot
from ref.mhc import HcParams, _H, _hc_params
from ref.router import _require_finite_bf16, _require_finite_fp32
from ref.shared_expert import _encoded, _sequence_metadata, _snapshot


@dataclass(frozen=True)
class TwoLayerForwardParams:
    """The layer.0 Block and layer.1 Engram-plus-Block parameter groups."""

    layer0: block.SwaBlockParams
    layer1: layer1_block.Layer1BlockParams


@dataclass(frozen=True)
class TwoLayerForwardOutput:
    """The four formal results of one successful two-layer evaluation."""

    output_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    layer0_current_kv_bf16: tuple[int, ...]
    layer1_current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class TwoLayerForwardTrace:
    """Formal results plus the layer.0 handoff actually consumed by layer.1."""

    output: TwoLayerForwardOutput
    layer0_residual_bf16: tuple[int, ...]
    layer0_next_pre_bits: tuple[int, ...]


def _attention_param_sequences(params, *, shape):
    """Scan one Attention parameter group without reading any token input."""
    if not isinstance(params, block.SwaBlockAttentionParams):
        raise TypeError("attention params must be SwaBlockAttentionParams")
    hidden, q_rank, heads, head_dim, groups, o_rank = block.attention._shape(shape)
    if block.sublayer._hc_metadata(params.hc_params) != hidden:
        raise ValueError("hc_params.dim must equal D")

    matrices = (
        (params.wq_a, "wq_a"),
        (params.wq_b, "wq_b"),
        (params.wkv, "wkv"),
        (params.wo_b, "wo_b"),
    )
    metadata = tuple(_fp8_metadata(matrix, name) for matrix, name in matrices)
    expected = (
        (q_rank, hidden),
        (heads * head_dim, q_rank),
        (head_dim, hidden),
        (hidden, groups * o_rank),
    )
    if tuple(item[0] for item in metadata) != expected:
        raise ValueError("FP8 matrices do not match the SWA model shape")
    grouped_shape, grouped_sequence = _grouped_metadata(params.wo_a, "wo_a")
    if grouped_shape != (groups, o_rank, heads * head_dim // groups):
        raise ValueError("wo_a does not match the SWA model groups")

    sequences = (
        (params.norm_weight_bf16, "norm_weight_bf16", hidden),
        (params.q_norm_weight_bf16, "q_norm_weight_bf16", q_rank),
        (params.kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
        (params.sink_bits, "sink_bits", heads),
    ) + tuple(entry for _, entries in metadata[:3] for entry in entries)
    sequences += (grouped_sequence,) + metadata[3][1]
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    for values, name, count in sequences:
        if len(values) != count:
            raise ValueError(f"{name} length does not match SWA metadata")
    return expected, grouped_shape, sequences


def _snapshot_attention_params(params, *, shape):
    """Freeze and content-check an Attention group after its metadata scan."""
    expected, grouped_shape, sequences = _attention_param_sequences(
        params, shape=shape
    )
    snapshots = tuple(
        _snapshot(values, name, count, len(values))
        for values, name, count in sequences
    )
    norm = _encoded(snapshots[0], 16)
    q_norm = _encoded(snapshots[1], 16)
    kv_norm = _encoded(snapshots[2], 16)
    sink = _encoded(snapshots[3], 32)
    for values, name in (
        (norm, "norm weight"),
        (q_norm, "q norm weight"),
        (kv_norm, "kv norm weight"),
    ):
        _require_finite_bf16(values, name)
    _require_finite_fp32(sink, "sink_bits")

    dim, fn, scale, base = _hc_params(params.hc_params)
    fp8 = tuple(
        _matrix_snapshot(n, k, snapshots[offset], snapshots[offset + 1])
        for (n, k), offset in zip(expected, (4, 6, 8, 11))
    )
    grouped = Bf16GroupedMatrix(
        *grouped_shape, _validated_snapshot(snapshots[10], "wo_a.weight_bf16")
    )
    return block.SwaBlockAttentionParams(
        HcParams(dim, fn, scale, base),
        norm,
        fp8[0],
        q_norm,
        fp8[1],
        fp8[2],
        kv_norm,
        grouped,
        fp8[3],
        sink,
    )


def _engram_param_sequences(params, *, shape):
    """Scan one Engram parameter group without reading the residual input."""
    shape = engram._shape(shape)
    if not isinstance(params, engram.EngramParams):
        raise TypeError("engram params must be an EngramParams")
    if not isinstance(params.rows, engram.EngramRows):
        raise TypeError("engram params.rows must be an EngramRows")

    hidden = shape.h * shape.d
    key_length = shape.c * shape.j
    scale_length = shape.c * (shape.j // 32)
    expected_shape = ((shape.h + 1) * shape.d, key_length)
    matrix_shape, matrix_sequences = _fp8_metadata(params.wkv, "params.wkv")
    if matrix_shape != expected_shape:
        raise ValueError("wkv must have shape [(H+1)*D, C*J]")

    rows = params.rows
    sequences = (
        (rows.hash_ids, "rows.hash_ids", shape.c),
        (rows.w_codes, "rows.w_codes", key_length),
        (rows.scales, "rows.scales", scale_length),
        (params.q_weight_bf16, "q_weight_bf16", hidden),
        (params.k_weight_bf16, "k_weight_bf16", hidden),
    ) + tuple(matrix_sequences)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    for values, name, count in sequences:
        if len(values) != count:
            raise ValueError(f"{name} length does not match its metadata")
    return shape, expected_shape, sequences


def _snapshot_engram_params(params, *, shape):
    """Freeze and content-check an Engram group after its metadata scan."""
    shape, expected_shape, sequences = _engram_param_sequences(
        params, shape=shape
    )
    snapshots = tuple(
        _snapshot(values, name, count, len(values))
        for values, name, count in sequences
    )
    hash_ids = engram._hash_ids(snapshots[0], shape.t)
    w_codes = _encoded(snapshots[1], 8)
    scales = _encoded(snapshots[2], 8)
    q_weight = _encoded(snapshots[3], 16)
    k_weight = _encoded(snapshots[4], 16)
    if any(code in (0x7F, 0xFF) for code in w_codes):
        raise ValueError("NaN Engram row codes are not accepted")
    if 0xFF in scales:
        raise ValueError("NaN Engram scale codes are not accepted")
    wkv = _matrix_snapshot(
        expected_shape[0], expected_shape[1], snapshots[5], snapshots[6]
    )
    _require_finite_bf16(q_weight, "q_weight_bf16")
    _require_finite_bf16(k_weight, "k_weight_bf16")
    return engram.EngramParams(
        engram.EngramRows(hash_ids, w_codes, scales), wkv, q_weight, k_weight
    )


def _history_metadata(history_bf16, *, expected):
    """Scan one layer history against the shared position window."""
    _sequence_metadata(history_bf16, "history_bf16")
    if len(history_bf16) != expected:
        raise ValueError("history_bf16 length does not match the position window")


def _snapshot_history(history_bf16, *, expected):
    snapshot = _snapshot(history_bf16, "history_bf16", expected, len(history_bf16))
    history = _encoded(snapshot, 16)
    _require_finite_bf16(history, "history")
    return history


def _prepare(
    residual_bf16,
    incoming_pre_bits,
    position,
    layer0_history_bf16,
    layer1_history_bf16,
    params,
    *,
    shape,
    ffn_shape,
    engram_shape,
):
    """Check the full metadata union, then freeze and validate all external material."""
    shape = block.attention._shape(shape)
    ffn_shape = block._ffn_shape(ffn_shape)
    engram_shape = engram._shape(engram_shape)
    hidden, _, _, head_dim, _, _ = shape
    if engram_shape.h != _H or engram_shape.d != hidden:
        raise ValueError("Engram and Block must share H and D")
    if not isinstance(params, TwoLayerForwardParams):
        raise TypeError("params must be a TwoLayerForwardParams")
    if not isinstance(params.layer0, block.SwaBlockParams):
        raise TypeError("params.layer0 must be a SwaBlockParams")
    if not isinstance(params.layer1, layer1_block.Layer1BlockParams):
        raise TypeError("params.layer1 must be a Layer1BlockParams")
    if not isinstance(params.layer1.block, block.SwaBlockParams):
        raise TypeError("params.layer1.block must be a SwaBlockParams")

    position = sparse._integer(position, "position")
    if not 0 <= position < rope._CONTEXT_LIMIT:
        raise ValueError("position is outside the model context")
    history_length = min(position, block._WINDOW - 1) * head_dim

    block._attention_metadata(
        params.layer0.attention,
        residual_bf16,
        incoming_pre_bits,
        position,
        layer0_history_bf16,
        shape=shape,
    )
    block._ffn_metadata(params.layer0.ffn, hidden=hidden, ffn_shape=ffn_shape)
    if params.layer0.ffn.image_token:
        raise ValueError("two-layer composition only accepts text tokens")
    _attention_param_sequences(params.layer1.block.attention, shape=shape)
    block._ffn_metadata(params.layer1.block.ffn, hidden=hidden, ffn_shape=ffn_shape)
    if params.layer1.block.ffn.image_token:
        raise ValueError("two-layer composition only accepts text tokens")
    _engram_param_sequences(params.layer1.engram, shape=engram_shape)
    _history_metadata(layer1_history_bf16, expected=history_length)

    layer0_attention, layer0_inputs = block._snapshot_attention(
        params.layer0.attention,
        residual_bf16,
        incoming_pre_bits,
        position,
        layer0_history_bf16,
        shape=shape,
    )
    layer0_ffn = block._snapshot_ffn(
        params.layer0.ffn, hidden=hidden, ffn_shape=ffn_shape
    )
    layer1_attention = _snapshot_attention_params(
        params.layer1.block.attention, shape=shape
    )
    layer1_ffn = block._snapshot_ffn(
        params.layer1.block.ffn, hidden=hidden, ffn_shape=ffn_shape
    )
    layer1_engram = _snapshot_engram_params(
        params.layer1.engram, shape=engram_shape
    )
    layer1_history = _snapshot_history(
        layer1_history_bf16, expected=history_length
    )

    layer0_params = block.SwaBlockParams(layer0_attention, layer0_ffn)
    layer1_params = layer1_block.Layer1BlockParams(
        layer1_engram, block.SwaBlockParams(layer1_attention, layer1_ffn)
    )
    return (
        shape,
        ffn_shape,
        engram_shape,
        position,
        layer0_inputs,
        layer0_params,
        layer1_history,
        layer1_params,
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    layer0_history_bf16,
    layer1_history_bf16,
    params,
    *,
    observe=False,
    shape=block._MODEL_SHAPE,
    ffn_shape=block._MODEL_FFN_SHAPE,
    engram_shape=engram._MODEL,
):
    """Run layer.0 and layer.1 once each on the same frozen material."""
    (
        shape,
        ffn_shape,
        engram_shape,
        position,
        layer0_inputs,
        layer0_params,
        layer1_history,
        layer1_params,
    ) = _prepare(
        residual_bf16,
        incoming_pre_bits,
        position,
        layer0_history_bf16,
        layer1_history_bf16,
        params,
        shape=shape,
        ffn_shape=ffn_shape,
        engram_shape=engram_shape,
    )

    layer0 = block._evaluate(
        *layer0_inputs,
        layer0_params,
        observe=False,
        shape=shape,
        ffn_shape=ffn_shape,
    )
    _require_finite_bf16(layer0.output_bf16, "layer.0 residual entering layer.1")
    layer1 = layer1_block._evaluate(
        layer0.output_bf16,
        layer0.next_pre_bits,
        position,
        layer1_history,
        layer1_params,
        observe=False,
        shape=shape,
        ffn_shape=ffn_shape,
        engram_shape=engram_shape,
    )

    output = TwoLayerForwardOutput(
        layer1.output_bf16,
        layer1.next_pre_bits,
        layer0.current_kv_bf16,
        layer1.current_kv_bf16,
    )
    if observe:
        return TwoLayerForwardTrace(
            output, layer0.output_bf16, layer0.next_pre_bits
        )
    return output


def two_layer_forward(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    layer0_history_bf16: Sequence[int],
    layer1_history_bf16: Sequence[int],
    params: TwoLayerForwardParams,
) -> TwoLayerForwardOutput:
    """Return the four formal results of the fixed layer.0-to-layer.1 path."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        layer0_history_bf16,
        layer1_history_bf16,
        params,
        observe=False,
        shape=block._MODEL_SHAPE,
        ffn_shape=block._MODEL_FFN_SHAPE,
        engram_shape=engram._MODEL,
    )


def trace_two_layer_forward(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    layer0_history_bf16: Sequence[int],
    layer1_history_bf16: Sequence[int],
    params: TwoLayerForwardParams,
) -> TwoLayerForwardTrace:
    """Observe the layer.0-to-layer.1 handoff on the ordinary core."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        layer0_history_bf16,
        layer1_history_bf16,
        params,
        observe=True,
        shape=block._MODEL_SHAPE,
        ffn_shape=block._MODEL_FFN_SHAPE,
        engram_shape=engram._MODEL,
    )
