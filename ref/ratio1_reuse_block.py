"""P0067: single-sequence ratio-1 Reuse block composition under
docs/RATIO1_REUSE_BLOCK.md.

Both sublayer parameter groups are checked as metadata and cross-shape facts
before any payload is read. Every external material is then snapshotted and
validated, including the late FFN table, unselected experts and bias, the
effective old window, and only selected shared rows. The ordinary and observing
interfaces share that core; observation retains only the residual and pre
actually crossing from Attention into FFN.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref import ffn as ffn_sublayer
from ref import ratio1_reuse_attention as reuse
from ref import ratio1_reuse_attention_sublayer as attention_sublayer
from ref.mhc import _H
from ref.ratio1_reuse_attention import Ratio1ReuseSelection
from ref.ratio1_reuse_attention_runtime import (
    Ratio1ReuseAttentionRuntimeState,
    Ratio1ReuseAttentionSharedHistory,
)
from ref.ratio1_reuse_attention_sublayer import (
    Ratio1ReuseAttentionSublayerParams,
)
from ref.shared_expert import _sequence_metadata
from ref.swa_block import (
    SwaBlockFfnParams,
    _MODEL_FFN_SHAPE,
    _ffn_metadata,
    _ffn_shape,
    _snapshot_ffn,
)


_MODEL_SHAPE = reuse._MODEL_SHAPE
_DEFAULT_MAX_PRECISION = attention_sublayer._DEFAULT_MAX_PRECISION


@dataclass(frozen=True)
class Ratio1ReuseBlockParams:
    """The ratio-1 Reuse Attention and FFN parameter groups of one block."""

    attention: Ratio1ReuseAttentionSublayerParams
    ffn: SwaBlockFfnParams


@dataclass(frozen=True)
class Ratio1ReuseBlockOutput:
    """The committed state, FFN final residual and pre, and Attention current KV."""

    state: Ratio1ReuseAttentionRuntimeState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class Ratio1ReuseBlockTrace:
    """The block result plus the two seams actually handed from Attention to FFN."""

    output: Ratio1ReuseBlockOutput
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]


def _metadata(
    residual_bf16, incoming_pre_bits, position, state, shared, selection,
    params, *, shape,
):
    """Check both parameter groups, inputs and progress metadata first."""
    if not isinstance(params, Ratio1ReuseBlockParams):
        raise TypeError("params must be Ratio1ReuseBlockParams")
    if not isinstance(params.attention, Ratio1ReuseAttentionSublayerParams):
        raise TypeError(
            "params.attention must be Ratio1ReuseAttentionSublayerParams"
        )
    if not isinstance(params.ffn, SwaBlockFfnParams):
        raise TypeError("params.ffn must be SwaBlockFfnParams")
    if not isinstance(state, Ratio1ReuseAttentionRuntimeState):
        raise TypeError("state must be Ratio1ReuseAttentionRuntimeState")
    if not isinstance(shared, Ratio1ReuseAttentionSharedHistory):
        raise TypeError("shared must be Ratio1ReuseAttentionSharedHistory")
    if not isinstance(selection, Ratio1ReuseSelection):
        raise TypeError("selection must be Ratio1ReuseSelection")

    hidden = shape[0]
    for values, name, count in (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(f"{name} length does not match block metadata")


def _snapshot_attention(
    residual_bf16, incoming_pre_bits, position, state, shared, selection,
    params, *, shape,
):
    """Snapshot and validate the whole Attention group and effective window."""
    return attention_sublayer._prepare(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=shape,
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    state,
    shared,
    selection,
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
    shape = reuse._shape(shape)
    ffn_shape = _ffn_shape(ffn_shape)
    max_precision = attention._precision(max_precision)
    _metadata(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=shape,
    )

    hidden = shape[0]
    _ffn_metadata(params.ffn, hidden=hidden, ffn_shape=ffn_shape)
    prepared = _snapshot_attention(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params.attention, shape=shape,
    )
    ffn_params = _snapshot_ffn(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    attention_params = attention_sublayer.Ratio1ReuseAttentionSublayerParams(
        hc=prepared.hc,
        norm_weight_bf16=prepared.norm_weight,
        attention=prepared.attention,
    )
    attention_result = attention_sublayer._run(
        prepared.residual, prepared.incoming_pre, prepared.position,
        prepared.state, prepared.shared, prepared.selection, attention_params,
        shape=shape, max_precision=max_precision, trace=False,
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
    output = Ratio1ReuseBlockOutput(
        attention_result.state,
        ffn_result.output_bf16,
        ffn_result.next_pre_bits,
        attention_result.current_kv_bf16,
    )
    if observe:
        return Ratio1ReuseBlockTrace(
            output,
            attention_result.residual_bf16,
            attention_result.next_pre_bits,
        )
    return output


def ratio1_reuse_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1ReuseAttentionRuntimeState,
    shared: Ratio1ReuseAttentionSharedHistory,
    selection: Ratio1ReuseSelection,
    params: Ratio1ReuseBlockParams,
) -> Ratio1ReuseBlockOutput:
    """Evaluate one complete ratio-1 Reuse block and return all formal results."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, observe=False, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_ratio1_reuse_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio1ReuseAttentionRuntimeState,
    shared: Ratio1ReuseAttentionSharedHistory,
    selection: Ratio1ReuseSelection,
    params: Ratio1ReuseBlockParams,
) -> Ratio1ReuseBlockTrace:
    """Observe only the Attention-to-FFN residual and pre on the same core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, observe=True, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )
