"""P0076: single-sequence ratio-1 Reindex block composition under docs/BLOCK.md.

Reindex Attention is the existing mHC/RMSNorm plus pooled ratio-1 runtime; the
FFN half is the accepted FFN sublayer.  Metadata is checked before snapshots,
and the ordinary and observing entries share one numerical core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref import ffn as ffn_sublayer
from ref import reindex_attention_runtime as runtime
from ref.candidate_indexer import CandidatePool
from ref.mhc import HcParams, _H, hc_mixes, hc_post, hc_pre, rms_norm
from ref.reindex_attention import (
    ReindexAttentionParams,
    ReindexAttentionSelection,
)
from ref.reindex_attention_runtime import (
    ReindexAttentionRuntimeState,
    ReindexAttentionSharedHistory,
)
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
_DEFAULT_MAX_PRECISION = runtime._DEFAULT_MAX_PRECISION


@dataclass(frozen=True)
class ReindexAttentionSublayerParams:
    """The mHC, norm and pooled ratio-1 runtime parameter groups."""

    hc: HcParams
    norm_weight_bf16: Sequence[int]
    attention: ReindexAttentionParams


@dataclass(frozen=True)
class ReindexBlockParams:
    """The ratio-1 Reindex Attention and FFN parameter groups of one block."""

    attention: ReindexAttentionSublayerParams
    ffn: SwaBlockFfnParams


@dataclass(frozen=True)
class ReindexBlockOutput:
    """The committed state, FFN final residual and pre, and Attention results."""

    state: ReindexAttentionRuntimeState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]
    selection: ReindexAttentionSelection


@dataclass(frozen=True)
class ReindexBlockTrace:
    """The block result plus the two seams actually handed from Attention to FFN."""

    output: ReindexBlockOutput
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]


def _metadata(
    residual_bf16, incoming_pre_bits, position, state, shared, pool, params, *,
    shape,
):
    """Check both parameter groups, borrowed descriptors and input metadata."""
    if not isinstance(params, ReindexBlockParams):
        raise TypeError("params must be ReindexBlockParams")
    if not isinstance(params.attention, ReindexAttentionSublayerParams):
        raise TypeError(
            "params.attention must be ReindexAttentionSublayerParams"
        )
    if not isinstance(params.attention.hc, HcParams):
        raise TypeError("params.attention.hc must be HcParams")
    if not isinstance(params.attention.attention, ReindexAttentionParams):
        raise TypeError(
            "params.attention.attention must be ReindexAttentionParams"
        )
    if not isinstance(params.ffn, SwaBlockFfnParams):
        raise TypeError("params.ffn must be SwaBlockFfnParams")
    if not isinstance(state, ReindexAttentionRuntimeState):
        raise TypeError("state must be ReindexAttentionRuntimeState")
    if not isinstance(shared, ReindexAttentionSharedHistory):
        raise TypeError("shared must be ReindexAttentionSharedHistory")
    if not isinstance(pool, CandidatePool):
        raise TypeError("pool must be CandidatePool")

    hidden = shape[0]
    if _hc_metadata(params.attention.hc) != hidden:
        raise ValueError("params.attention.hc.dim must equal D")
    runtime._position(position, state)
    for values, name, count in (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(f"{name} length does not match block metadata")


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    state,
    shared,
    pool,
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
    shape = attention._shape(shape)
    ffn_shape = _ffn_shape(ffn_shape)
    max_precision = attention._precision(max_precision)
    _metadata(
        residual_bf16, incoming_pre_bits, position, state, shared, pool, params,
        shape=shape,
    )

    hidden = shape[0]
    _ffn_metadata(params.ffn, hidden=hidden, ffn_shape=ffn_shape)
    ffn_params = _snapshot_ffn(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    next_pre, post, comb = hc_mixes(residual_bf16, params.attention.hc)
    collapsed = hc_pre(residual_bf16, incoming_pre_bits)
    normalized = rms_norm(collapsed, params.attention.norm_weight_bf16)
    step = runtime._reindex_attention_step(
        normalized, position, state, shared, pool, params.attention.attention,
        shape=shape, max_precision=max_precision,
    )
    attention_output = step.output.attention
    attention_residual = hc_post(
        attention_output.hidden_bf16, residual_bf16, post, comb,
    )
    ffn_result = ffn_sublayer.ffn(
        attention_residual,
        next_pre,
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
    output = ReindexBlockOutput(
        step.output.state,
        ffn_result.output_bf16,
        ffn_result.next_pre_bits,
        attention_output.current_kv_bf16,
        attention_output.selection,
    )
    if observe:
        return ReindexBlockTrace(output, attention_residual, next_pre)
    return output


def reindex_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: ReindexAttentionRuntimeState,
    shared: ReindexAttentionSharedHistory,
    pool: CandidatePool,
    params: ReindexBlockParams,
) -> ReindexBlockOutput:
    """Evaluate one complete ratio-1 Reindex block and return all formal results."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, shared, pool, params,
        observe=False, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_reindex_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: ReindexAttentionRuntimeState,
    shared: ReindexAttentionSharedHistory,
    pool: CandidatePool,
    params: ReindexBlockParams,
) -> ReindexBlockTrace:
    """Observe only the Attention-to-FFN residual and pre on the same core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, shared, pool, params,
        observe=True, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )
