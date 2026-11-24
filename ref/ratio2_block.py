"""P0077: single-sequence ratio-2 Full/Reuse block composition under BLOCK.

The Full block wires mHC/RMSNorm, the accepted published ratio-2 runtime step,
mHC residual write-back and FFN.  The Reuse block borrows the group's committed
main prefix and same-step selection and computes only its own projection,
SWA/output stages and FFN.  The committed attention state is returned only after
FFN succeeds; a failed FFN therefore returns no new state.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import compressed_attention as attention
from ref import compressed_attention_publish as publish
from ref import compressed_attention_runtime as runtime
from ref import ffn as ffn_sublayer
from ref import reuse_compressed_attention as reuse
from ref.compressed_attention_selection import CompressedAttentionSelection
from ref.mhc import HcParams, _H, hc_mixes, hc_post, hc_pre, rms_norm
from ref.reuse_compressed_attention import (
    ReuseCompressedAttentionHistory,
    ReuseCompressedAttentionParams,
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
_REUSE_MODEL_SHAPE = reuse._MODEL_SHAPE
_WINDOW = runtime._WINDOW
_DEFAULT_MAX_PRECISION = runtime._DEFAULT_MAX_PRECISION


# ---------------------------------------------------------------- Full block


@dataclass(frozen=True)
class Ratio2FullAttentionParams:
    """The mHC/RMSNorm boundary and the ratio-2 Full runtime weights."""

    hc: HcParams
    norm_weight_bf16: Sequence[int]
    attention: runtime.CompressedAttentionRuntimeParams


@dataclass(frozen=True)
class Ratio2BlockParams:
    """The ratio-2 Full Attention and FFN parameter groups of one block."""

    attention: Ratio2FullAttentionParams
    ffn: SwaBlockFfnParams


@dataclass(frozen=True)
class Ratio2BlockOutput:
    """The committed state, FFN final residual and pre, and Full publication."""

    state: runtime.CompressedAttentionRuntimeState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]
    selection: CompressedAttentionSelection


@dataclass(frozen=True)
class Ratio2BlockTrace:
    """The block result plus the Attention seams and mHC/RMSNorm boundaries."""

    output: Ratio2BlockOutput
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]
    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]


def _attention_metadata(
    params, residual_bf16, incoming_pre_bits, position, state, *, shape,
):
    """Check the Full Attention parameter union, inputs and progress metadata."""
    if not isinstance(params, Ratio2FullAttentionParams):
        raise TypeError("attention params must be Ratio2FullAttentionParams")
    if not isinstance(params.hc, HcParams):
        raise TypeError("params.hc must be HcParams")
    if not isinstance(params.attention, runtime.CompressedAttentionRuntimeParams):
        raise TypeError(
            "params.attention must be CompressedAttentionRuntimeParams"
        )
    if not isinstance(state, runtime.CompressedAttentionRuntimeState):
        raise TypeError("state must be CompressedAttentionRuntimeState")
    hidden = shape[0]
    if _hc_metadata(params.hc) != hidden:
        raise ValueError("params.hc.dim must equal D")
    position = runtime._position(position, state)
    for values, name, count in (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
        (params.norm_weight_bf16, "norm_weight_bf16", hidden),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(f"{name} length does not match block metadata")
    return position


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
    """Validate both halves, then wire their actual outputs on one core."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = runtime._shape(shape)
    ffn_shape = _ffn_shape(ffn_shape)
    max_precision = attention._precision(max_precision)
    if not isinstance(params, Ratio2BlockParams):
        raise TypeError("params must be Ratio2BlockParams")
    if not isinstance(params.ffn, SwaBlockFfnParams):
        raise TypeError("params.ffn must be SwaBlockFfnParams")

    hidden = shape[0]
    position = _attention_metadata(
        params.attention, residual_bf16, incoming_pre_bits, position, state,
        shape=shape,
    )
    _ffn_metadata(params.ffn, hidden=hidden, ffn_shape=ffn_shape)
    ffn_params = _snapshot_ffn(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    hc = params.attention.hc
    next_pre, post, comb = hc_mixes(residual_bf16, hc)
    collapsed = hc_pre(residual_bf16, incoming_pre_bits)
    normalized = rms_norm(collapsed, params.attention.norm_weight_bf16)
    published = publish._evaluate(
        normalized, position, state, params.attention.attention,
        shape=shape, observe=False, max_precision=max_precision,
    )
    attention_output = published.output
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
    output = Ratio2BlockOutput(
        attention_output.state,
        ffn_result.output_bf16,
        ffn_result.next_pre_bits,
        attention_output.current_kv_bf16,
        published.selection,
    )
    if observe:
        return Ratio2BlockTrace(
            output, attention_residual, next_pre, collapsed, normalized,
        )
    return output


def ratio2_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: runtime.CompressedAttentionRuntimeState,
    params: Ratio2BlockParams,
) -> Ratio2BlockOutput:
    """Evaluate one complete ratio-2 Full block and return all formal results."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=False, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_ratio2_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: runtime.CompressedAttentionRuntimeState,
    params: Ratio2BlockParams,
) -> Ratio2BlockTrace:
    """Observe only the Attention-to-FFN residual and pre on the same core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=True, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )


# --------------------------------------------------------------- Reuse block


@dataclass(frozen=True)
class Ratio2ReuseState:
    """The Reuse layer's own progress and local SWA window."""

    next_position: int
    swa_bf16: Sequence[int]


@dataclass(frozen=True)
class Ratio2ReuseSharedHistory:
    """The source Full layer's committed main compressed rows."""

    main_packed: Sequence[int]
    main_scales: Sequence[int]


@dataclass(frozen=True)
class Ratio2ReuseAttentionParams:
    """The mHC/RMSNorm boundary and the ratio-2 Reuse weights."""

    hc: HcParams
    norm_weight_bf16: Sequence[int]
    attention: ReuseCompressedAttentionParams


@dataclass(frozen=True)
class Ratio2ReuseBlockParams:
    """The ratio-2 Reuse Attention and FFN parameter groups of one block."""

    attention: Ratio2ReuseAttentionParams
    ffn: SwaBlockFfnParams


@dataclass(frozen=True)
class Ratio2ReuseBlockOutput:
    """The committed Reuse state, FFN final residual and pre, and current KV."""

    state: Ratio2ReuseState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]
    current_kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class Ratio2ReuseBlockTrace:
    """The block result plus the Attention seams and mHC/RMSNorm boundaries."""

    output: Ratio2ReuseBlockOutput
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]
    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]


def _reuse_position(position, state):
    """Validate the local progress before touching any external payload."""
    if not isinstance(state, Ratio2ReuseState):
        raise TypeError("state must be Ratio2ReuseState")
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    next_position = state.next_position
    if not isinstance(next_position, int) or isinstance(next_position, bool):
        raise TypeError("state.next_position must be an integer")
    if not 0 <= next_position <= runtime._CONTEXT:
        raise ValueError("state.next_position must be in [0, C]")
    if not 0 <= position < runtime._CONTEXT:
        raise ValueError("position must be in [0, C)")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    return position


def _reuse_metadata(
    residual_bf16, incoming_pre_bits, position, state, shared, selection,
    params, *, shape,
):
    """Check both parameter groups, inputs, progress and borrowed metadata."""
    if not isinstance(params, Ratio2ReuseBlockParams):
        raise TypeError("params must be Ratio2ReuseBlockParams")
    if not isinstance(params.attention, Ratio2ReuseAttentionParams):
        raise TypeError(
            "params.attention must be Ratio2ReuseAttentionParams"
        )
    if not isinstance(params.attention.hc, HcParams):
        raise TypeError("params.attention.hc must be HcParams")
    if not isinstance(params.attention.attention, ReuseCompressedAttentionParams):
        raise TypeError(
            "params.attention.attention must be ReuseCompressedAttentionParams"
        )
    if not isinstance(params.ffn, SwaBlockFfnParams):
        raise TypeError("params.ffn must be SwaBlockFfnParams")
    if not isinstance(shared, Ratio2ReuseSharedHistory):
        raise TypeError("shared must be Ratio2ReuseSharedHistory")
    if not isinstance(selection, CompressedAttentionSelection):
        raise TypeError("selection must be CompressedAttentionSelection")

    hidden, _, _, head_dim, _, _ = shape
    if _hc_metadata(params.attention.hc) != hidden:
        raise ValueError("params.attention.hc.dim must equal D")
    position = _reuse_position(position, state)
    for values, name, count in (
        (residual_bf16, "residual_bf16", _H * hidden),
        (incoming_pre_bits, "incoming_pre_bits", _H),
        (params.attention.norm_weight_bf16, "norm_weight_bf16", hidden),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(f"{name} length does not match block metadata")
    _sequence_metadata(state.swa_bf16, "state.swa_bf16")
    if len(state.swa_bf16) != min(position, _WINDOW - 1) * head_dim:
        raise ValueError("state.swa_bf16 length does not match position")
    _sequence_metadata(shared.main_packed, "shared.main_packed")
    _sequence_metadata(shared.main_scales, "shared.main_scales")
    return position


def _evaluate_reuse(
    residual_bf16,
    incoming_pre_bits,
    position,
    state,
    shared,
    selection,
    params,
    *,
    observe=False,
    shape=_REUSE_MODEL_SHAPE,
    ffn_shape=_MODEL_FFN_SHAPE,
    max_precision=_DEFAULT_MAX_PRECISION,
):
    """Validate both halves, then wire their actual outputs on one core."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = reuse._shape(shape)
    ffn_shape = _ffn_shape(ffn_shape)
    max_precision = attention._precision(max_precision)

    hidden, _, _, head_dim, _, _ = shape
    position = _reuse_metadata(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, shape=shape,
    )
    _ffn_metadata(params.ffn, hidden=hidden, ffn_shape=ffn_shape)
    ffn_params = _snapshot_ffn(params.ffn, hidden=hidden, ffn_shape=ffn_shape)

    hc = params.attention.hc
    next_pre, post, comb = hc_mixes(residual_bf16, hc)
    collapsed = hc_pre(residual_bf16, incoming_pre_bits)
    normalized = rms_norm(collapsed, params.attention.norm_weight_bf16)
    history = ReuseCompressedAttentionHistory(
        state.swa_bf16, shared.main_packed, shared.main_scales,
    )
    reused = reuse._evaluate(
        normalized, position, history, selection, params.attention.attention,
        shape=shape, observe=False, max_precision=max_precision,
    )
    attention_residual = hc_post(
        reused.hidden_bf16, residual_bf16, post, comb,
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
    window = (state.swa_bf16 + reused.current_kv_bf16)[
        -(_WINDOW - 1) * head_dim:
    ]
    output = Ratio2ReuseBlockOutput(
        Ratio2ReuseState(position + 1, window),
        ffn_result.output_bf16,
        ffn_result.next_pre_bits,
        reused.current_kv_bf16,
    )
    if observe:
        return Ratio2ReuseBlockTrace(
            output, attention_residual, next_pre, collapsed, normalized,
        )
    return output


def ratio2_reuse_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio2ReuseState,
    shared: Ratio2ReuseSharedHistory,
    selection: CompressedAttentionSelection,
    params: Ratio2ReuseBlockParams,
) -> Ratio2ReuseBlockOutput:
    """Evaluate one complete ratio-2 Reuse block and return all formal results."""
    return _evaluate_reuse(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, observe=False, shape=_REUSE_MODEL_SHAPE,
        ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_ratio2_reuse_block_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: Ratio2ReuseState,
    shared: Ratio2ReuseSharedHistory,
    selection: CompressedAttentionSelection,
    params: Ratio2ReuseBlockParams,
) -> Ratio2ReuseBlockTrace:
    """Observe only the Attention-to-FFN residual and pre on the same core."""
    return _evaluate_reuse(
        residual_bf16, incoming_pre_bits, position, state, shared, selection,
        params, observe=True, shape=_REUSE_MODEL_SHAPE,
        ffn_shape=_MODEL_FFN_SHAPE,
    )
