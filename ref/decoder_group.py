"""P0074: fixed Full plus three Reuse decoder-group composition under
docs/BLOCK.md.

Full runs first each step and publishes the committed shared main rows and the
formal selection; every Reuse Block consumes that same material and the actual
BF16 residual and FP32 pre of the preceding layer.  The entry is a pure
function over per-layer state: group metadata and common progress are checked
before any layer runs, a successful call returns the next immutable state, and
a failed call returns nothing.  Session invalidation and retry policy belong to
the caller.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import ratio1_block as full_block
from ref import ratio1_reuse_block as reuse_block
from ref.ratio1_attention_runtime import Ratio1AttentionRuntimeState
from ref.ratio1_reuse_attention import Ratio1ReuseSelection
from ref.ratio1_reuse_attention_runtime import (
    Ratio1ReuseAttentionRuntimeState,
    Ratio1ReuseAttentionSharedHistory,
)


_MODEL_SHAPE = full_block._MODEL_SHAPE
_MODEL_FFN_SHAPE = full_block._MODEL_FFN_SHAPE
_DEFAULT_MAX_PRECISION = full_block._DEFAULT_MAX_PRECISION
_REUSE_LAYERS = 3


@dataclass(frozen=True)
class DecoderGroupParams:
    """The one Full block and the fixed three Reuse blocks of the group."""

    full: full_block.Ratio1BlockParams
    reuse: tuple[reuse_block.Ratio1ReuseBlockParams, ...]


@dataclass(frozen=True)
class DecoderGroupState:
    """Committed per-layer state of the fixed Full plus three Reuse group."""

    full: Ratio1AttentionRuntimeState
    reuse: tuple[Ratio1ReuseAttentionRuntimeState, ...]


@dataclass(frozen=True)
class DecoderGroupOutput:
    """The final residual and pre together with the next group state."""

    state: DecoderGroupState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]


@dataclass(frozen=True)
class DecoderGroupTrace:
    """The group result plus every layer's seams, window, and Full material."""

    output: DecoderGroupOutput
    layer_residual_bf16: tuple[tuple[int, ...], ...]
    layer_next_pre_bits: tuple[tuple[int, ...], ...]
    layer_current_kv_bf16: tuple[tuple[int, ...], ...]
    layer_state_swa_bf16: tuple[tuple[int, ...], ...]
    shared: Ratio1ReuseAttentionSharedHistory
    selection: Ratio1ReuseSelection
    candidate_blocks: tuple[int, ...]


def _metadata(position, state, params):
    """Check the fixed group shape and common progress before any layer."""
    if not isinstance(state, DecoderGroupState):
        raise TypeError("state must be DecoderGroupState")
    if not isinstance(params, DecoderGroupParams):
        raise TypeError("params must be DecoderGroupParams")
    if not isinstance(state.full, Ratio1AttentionRuntimeState):
        raise TypeError("state.full must be Ratio1AttentionRuntimeState")
    if not isinstance(params.full, full_block.Ratio1BlockParams):
        raise TypeError("params.full must be Ratio1BlockParams")
    if len(state.reuse) != _REUSE_LAYERS:
        raise ValueError("state.reuse must hold three layers")
    if len(params.reuse) != _REUSE_LAYERS:
        raise ValueError("params.reuse must hold three layers")
    for index, layer_state in enumerate(state.reuse):
        if not isinstance(layer_state, Ratio1ReuseAttentionRuntimeState):
            raise TypeError(
                f"state.reuse[{index}] must be Ratio1ReuseAttentionRuntimeState"
            )
    for index, layer_params in enumerate(params.reuse):
        if not isinstance(layer_params, reuse_block.Ratio1ReuseBlockParams):
            raise TypeError(
                f"params.reuse[{index}] must be Ratio1ReuseBlockParams"
            )
    if any(getattr(layer.ffn, "image_token", False) is True
           for layer in (params.full, *params.reuse)):
        raise ValueError("decoder group only accepts text tokens")
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if any(layer.next_position != position
           for layer in (state.full, *state.reuse)):
        raise ValueError("every layer state must match position")


def _reuse_selection(selection):
    """Adapt the Full block's formal candidate output for Reuse consumers."""
    return Ratio1ReuseSelection(
        selection.pool.position,
        selection.pool.visible_rows,
        selection.selected,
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
    """Run Full once and then the three Reuse blocks on their actual handoffs."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    _metadata(position, state, params)
    shape = tuple(shape)
    ffn_shape = tuple(ffn_shape)

    full = full_block._evaluate(
        residual_bf16, incoming_pre_bits, position, state.full, params.full,
        observe=False, shape=shape, ffn_shape=ffn_shape,
        max_precision=max_precision,
    )
    shared = Ratio1ReuseAttentionSharedHistory(
        full.state.main_packed, full.state.main_scales,
    )
    selection = _reuse_selection(full.selection)
    residual, pre = full.residual_bf16, full.next_pre_bits
    layer_residuals = [residual]
    layer_pres = [pre]
    layer_current_kv = [full.current_kv_bf16]
    layer_windows = [full.state.swa_bf16]
    reuse_states = []
    for layer_state, layer_params in zip(state.reuse, params.reuse):
        layer = reuse_block._evaluate(
            residual, pre, position, layer_state, shared, selection,
            layer_params, observe=False, shape=shape[:6],
            ffn_shape=ffn_shape, max_precision=max_precision,
        )
        residual, pre = layer.residual_bf16, layer.next_pre_bits
        reuse_states.append(layer.state)
        layer_residuals.append(residual)
        layer_pres.append(pre)
        layer_current_kv.append(layer.current_kv_bf16)
        layer_windows.append(layer.state.swa_bf16)
    output = DecoderGroupOutput(
        DecoderGroupState(full.state, tuple(reuse_states)), residual, pre,
    )
    if observe:
        return DecoderGroupTrace(
            output, tuple(layer_residuals), tuple(layer_pres),
            tuple(layer_current_kv), tuple(layer_windows), shared, selection,
            tuple(full.selection.pool.blocks),
        )
    return output


def decoder_group_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: DecoderGroupState,
    params: DecoderGroupParams,
) -> DecoderGroupOutput:
    """Advance the fixed decoder group one token at the model shape."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=False, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )


def trace_decoder_group_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: DecoderGroupState,
    params: DecoderGroupParams,
) -> DecoderGroupTrace:
    """Observe the per-layer seams and shared Full material on the same core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=True, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )
