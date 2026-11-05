"""P0065: single-sequence ratio-1 Full block composition under docs/RATIO1_BLOCK.md.

Both sublayer parameter groups are checked as metadata and cross-shape facts
before any payload is read. Every external material is then snapshotted and
validated, including the late FFN table, unselected experts and bias, and the
effective old state, and only frozen material is consumed by the accepted
ratio-1 Attention sublayer and FFN sublayer. The ordinary and observing
interfaces share that core; observation retains only the residual and pre
actually crossing from Attention into FFN.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref import ffn as ffn_sublayer
from ref import ratio1_attention as full
from ref import ratio1_attention_runtime as runtime
from ref import ratio1_attention_sublayer as attention_sublayer
from ref import ratio1_kv as kv
from ref.candidate_indexer import CandidateIndexerOutput
from ref.full_indexer import FullIndexerParams
from ref.mhc import HcParams, _H
from ref.ratio1_attention_runtime import (
    Ratio1AttentionRuntimeParams,
    Ratio1AttentionRuntimeState,
)
from ref.ratio1_attention_sublayer import Ratio1AttentionSublayerParams
from ref.shared_expert import _sequence_metadata
from ref.swa_block import (
    SwaBlockFfnParams,
    _MODEL_FFN_SHAPE,
    _ffn_metadata,
    _ffn_shape,
    _snapshot_ffn,
)
from ref.swa_sublayer import _hc_metadata


_MODEL_SHAPE = runtime._MODEL_SHAPE
_WINDOW = runtime._WINDOW
_DEFAULT_MAX_PRECISION = runtime._DEFAULT_MAX_PRECISION


@dataclass(frozen=True)
class Ratio1BlockParams:
    """The ratio-1 Attention and FFN parameter groups of one full block."""

    attention: Ratio1AttentionSublayerParams
    ffn: SwaBlockFfnParams


@dataclass(frozen=True)
class Ratio1BlockOutput:
    """The committed state, FFN final residual and pre, and Attention publication."""

    state: Ratio1AttentionRuntimeState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]
    selection: CandidateIndexerOutput


@dataclass(frozen=True)
class Ratio1BlockTrace:
    """The block result plus the two seams actually handed from Attention to FFN."""

    output: Ratio1BlockOutput
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]


def _attention_metadata(
    params, residual_bf16, incoming_pre_bits, position, state, *, shape,
):
    """Check the Attention parameter union, inputs and progress metadata."""
    if not isinstance(params, Ratio1AttentionSublayerParams):
        raise TypeError("attention params must be Ratio1AttentionSublayerParams")
    if not isinstance(params.hc, HcParams):
        raise TypeError("params.hc must be HcParams")
    if not isinstance(params.attention, Ratio1AttentionRuntimeParams):
        raise TypeError(
            "params.attention must be Ratio1AttentionRuntimeParams"
        )
    if not isinstance(params.attention.kv, kv.Ratio1KvParams):
        raise TypeError("params.attention.kv must be Ratio1KvParams")
    if not isinstance(params.attention.attention, full.Ratio1AttentionParams):
        raise TypeError(
            "params.attention.attention must be Ratio1AttentionParams"
        )
    if not isinstance(params.attention.attention.indexer, FullIndexerParams):
        raise TypeError(
            "params.attention.attention.indexer must be FullIndexerParams"
        )
    if not isinstance(state, Ratio1AttentionRuntimeState):
        raise TypeError("state must be Ratio1AttentionRuntimeState")
    hidden = runtime._shape(shape)[0]
    if _hc_metadata(params.hc) != hidden:
        raise ValueError("params.hc.dim must equal D")
    runtime._position(position, state)
    for values, name, count in (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(f"{name} length does not match block metadata")


def _snapshot_attention(
    params, residual_bf16, incoming_pre_bits, position, state, *, shape,
):
    """Snapshot and validate the whole Attention group and the effective old state."""
    prepared = attention_sublayer._prepare(
        residual_bf16, incoming_pre_bits, position, state, params, shape=shape,
    )
    snapshot = Ratio1AttentionSublayerParams(
        prepared.hc, prepared.norm_weight, prepared.attention,
    )
    return snapshot, (
        prepared.residual, prepared.incoming_pre, prepared.position,
        prepared.state,
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    state,
    params,
    *,
    observe=False,
    shape=_MODEL_SHAPE,
    ffn_shape=_MODEL_FFN_SHAPE,
    max_precision=_DEFAULT_MAX_PRECISION,
):
    """Validate both halves first, then wire their actual outputs on one core."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = runtime._shape(shape)
    ffn_shape = _ffn_shape(ffn_shape)
    max_precision = attention._precision(max_precision)
    if not isinstance(params, Ratio1BlockParams):
        raise TypeError("params must be Ratio1BlockParams")
    if not isinstance(params.attention, Ratio1AttentionSublayerParams):
        raise TypeError(
            "params.attention must be Ratio1AttentionSublayerParams"
        )
    if not isinstance(params.ffn, SwaBlockFfnParams):
        raise TypeError("params.ffn must be SwaBlockFfnParams")

    hidden = shape[0]
    _attention_metadata(
        params.attention, residual_bf16, incoming_pre_bits, position, state,
        shape=shape,
    )
    _ffn_metadata(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    attention_params, attention_inputs = _snapshot_attention(
        params.attention, residual_bf16, incoming_pre_bits, position, state,
        shape=shape,
    )
    ffn_params = _snapshot_ffn(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    attention_result = attention_sublayer._evaluate(
        *attention_inputs, attention_params,
        shape=shape, observe=False, max_precision=max_precision,
    )
    ffn_result = ffn_sublayer.ffn(
        attention_result.residual_bf16,
        attention_result.next_pre_bits,
        ffn_params.hc_params,
        ffn_params.norm_weight_bf16,
        ffn_params.gate,
        ffn_params.bias_bits,
        ffn_params.experts,
        ffn_params.shared_w1,
        ffn_params.shared_w2,
        ffn_params.shared_w3,
        image_token=ffn_params.image_token,
        bias_vl_bits=ffn_params.bias_vl_bits,
    )
    output = Ratio1BlockOutput(
        attention_result.state,
        ffn_result.output_bf16,
        ffn_result.next_pre_bits,
        attention_result.current_kv_bf16,
        attention_result.selection,
    )
    if observe:
        return Ratio1BlockTrace(
            output,
            attention_result.residual_bf16,
            attention_result.next_pre_bits,
        )
    return output


def ratio1_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1AttentionRuntimeState,
    params: Ratio1BlockParams,
) -> Ratio1BlockOutput:
    """Evaluate one complete ratio-1 Full block and return all formal results."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=False, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_ratio1_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1AttentionRuntimeState,
    params: Ratio1BlockParams,
) -> Ratio1BlockTrace:
    """Observe only the Attention-to-FFN residual and pre on the same core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=True, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )
