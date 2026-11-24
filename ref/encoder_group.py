"""P0077: fixed layer.0..19 encoder-group composition under docs/BLOCK.md.

Layer 0 is pure SWA, layer 1 is Engram then SWA, layers 2/8/14 are ratio-2 Full
and the remaining layers are ratio-2 Reuse.  Each Full layer owns its compressor
history and publishes the group's main prefix and selection to the five Reuse
layers that follow it.  The two Engram layers receive their already-selected
table rows as explicit per-step material; layer 14 validates them against its
own model table bound.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import engram, layer1_block, ratio2_block, swa_block
from ref.compressed_attention_runtime import CompressedAttentionRuntimeState
from ref.compressed_attention_selection import CompressedAttentionSelection
from ref.fp8_linear import FP8Matrix
from ref.mhc import _H
from ref.ratio2_block import (
    Ratio2BlockParams,
    Ratio2ReuseBlockParams,
    Ratio2ReuseSharedHistory,
    Ratio2ReuseState,
)
from ref.router import _require_finite_bf16
from ref.shared_expert import _sequence_metadata


_MODEL_SHAPE = ratio2_block._MODEL_SHAPE
_MODEL_SWA_SHAPE = swa_block._MODEL_SHAPE
_MODEL_FFN_SHAPE = ratio2_block._MODEL_FFN_SHAPE
_DEFAULT_MAX_PRECISION = ratio2_block._DEFAULT_MAX_PRECISION
_WINDOW = ratio2_block._WINDOW
_CONTEXT = ratio2_block.runtime._CONTEXT

# Layer 1 and layer 14 share fixed Engram dimensions but not table row counts.
_MODEL_ENGRAM = engram._MODEL
_MODEL_ENGRAM_LAYER14 = engram._Shape(
    engram._MODEL.h, 5120, 24, 256, 384_016_682,
)

_LAYER_PLAN = (
    "swa", "engram",
    "full", "reuse", "reuse", "reuse", "reuse", "reuse",
    "full", "reuse", "reuse", "reuse", "reuse", "reuse",
    "engram-full", "reuse", "reuse", "reuse", "reuse", "reuse",
)
_FULL_LAYERS = _LAYER_PLAN.count("full") + _LAYER_PLAN.count("engram-full")
_REUSE_LAYERS = _LAYER_PLAN.count("reuse")
_ENGRAM_FULL = _LAYER_PLAN.index("engram-full")


@dataclass(frozen=True)
class EngramStaticParams:
    """The Engram weights shared by every step of one layer."""

    wkv: FP8Matrix
    q_weight_bf16: Sequence[int]
    k_weight_bf16: Sequence[int]


@dataclass(frozen=True)
class EncoderGroupEngramRows:
    """The layer.1 and layer.14 table rows selected for the current token."""

    layer1: engram.EngramRows
    layer14: engram.EngramRows


@dataclass(frozen=True)
class EncoderGroupParams:
    """The fixed twenty-layer weights and the two Engram weight groups."""

    swa0: swa_block.SwaBlockParams
    layer1: swa_block.SwaBlockParams
    engram1: EngramStaticParams
    full: tuple[Ratio2BlockParams, ...]
    reuse: tuple[Ratio2ReuseBlockParams, ...]
    engram14: EngramStaticParams


@dataclass(frozen=True)
class EncoderGroupState:
    """Committed per-layer state of the fixed layer.0..19 encoder group."""

    swa0: Sequence[int]
    swa1: Sequence[int]
    full: tuple[CompressedAttentionRuntimeState, ...]
    reuse: tuple[Ratio2ReuseState, ...]


@dataclass(frozen=True)
class EncoderGroupOutput:
    """The final residual and pre together with the next group state."""

    state: EncoderGroupState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]


@dataclass(frozen=True)
class EncoderGroupTrace:
    """The group result plus every layer's seam, window and borrow evidence."""

    output: EncoderGroupOutput
    layer_residual_bf16: tuple[tuple[int, ...], ...]
    layer_next_pre_bits: tuple[tuple[int, ...], ...]
    layer_current_kv_bf16: tuple[tuple[int, ...], ...]
    layer_state_swa_bf16: tuple[tuple[int, ...], ...]
    layer_selected: tuple[tuple[int, ...], ...]
    layer_collapsed_bf16: tuple[tuple[int, ...], ...]
    layer_normalized_bf16: tuple[tuple[int, ...], ...]
    layer1_engram_residual_bf16: tuple[int, ...]
    layer14_engram_residual_bf16: tuple[int, ...]


def _roll(history, current_kv, position, head_dim):
    """Append the current row and retain the last min(p+1, W-1) rows."""
    combined = tuple(history) + tuple(current_kv)
    keep = min(position + 1, _WINDOW - 1)
    return combined[len(combined) - keep * head_dim:] if keep else ()


def _metadata(
    residual_bf16, incoming_pre_bits, position, state, params, engram_rows, *,
    shape, swa_shape, ffn_shape, engram1_shape, engram14_shape,
):
    """Check the fixed group shape, all layer states and per-step rows first."""
    if not isinstance(state, EncoderGroupState):
        raise TypeError("state must be EncoderGroupState")
    if not isinstance(params, EncoderGroupParams):
        raise TypeError("params must be EncoderGroupParams")
    if not isinstance(engram_rows, EncoderGroupEngramRows):
        raise TypeError("engram_rows must be EncoderGroupEngramRows")
    if not isinstance(engram_rows.layer1, engram.EngramRows):
        raise TypeError("engram_rows.layer1 must be EngramRows")
    if not isinstance(engram_rows.layer14, engram.EngramRows):
        raise TypeError("engram_rows.layer14 must be EngramRows")
    if not isinstance(params.swa0, swa_block.SwaBlockParams):
        raise TypeError("params.swa0 must be SwaBlockParams")
    if not isinstance(params.layer1, swa_block.SwaBlockParams):
        raise TypeError("params.layer1 must be SwaBlockParams")
    if not isinstance(params.engram1, EngramStaticParams):
        raise TypeError("params.engram1 must be EngramStaticParams")
    if not isinstance(params.engram14, EngramStaticParams):
        raise TypeError("params.engram14 must be EngramStaticParams")
    if len(params.full) != _FULL_LAYERS:
        raise ValueError("params must describe the three ratio-2 Full layers")
    if len(params.reuse) != _REUSE_LAYERS:
        raise ValueError("params must describe the fifteen ratio-2 Reuse layers")
    if len(state.full) != _FULL_LAYERS:
        raise ValueError("state must describe the three ratio-2 Full layers")
    if len(state.reuse) != _REUSE_LAYERS:
        raise ValueError("state must describe the fifteen ratio-2 Reuse layers")
    for layer in params.full:
        if not isinstance(layer, Ratio2BlockParams):
            raise TypeError("params.full entries must be Ratio2BlockParams")
    for layer in params.reuse:
        if not isinstance(layer, Ratio2ReuseBlockParams):
            raise TypeError("params.reuse entries must be Ratio2ReuseBlockParams")
    for layer in state.full:
        if not isinstance(layer, CompressedAttentionRuntimeState):
            raise TypeError(
                "state.full entries must be CompressedAttentionRuntimeState"
            )
    for layer in state.reuse:
        if not isinstance(layer, Ratio2ReuseState):
            raise TypeError("state.reuse entries must be Ratio2ReuseState")
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position is outside the model context")

    hidden, q_rank, swa_heads, swa_head_dim, swa_groups, swa_o_rank = swa_shape
    if (hidden, q_rank) != (shape[0], shape[1]):
        raise ValueError("SWA and ratio-2 shapes must share D and Q rank")
    if (swa_heads, swa_head_dim) != (_MODEL_SWA_SHAPE[2], _MODEL_SWA_SHAPE[3]):
        raise ValueError("SWA heads and head_dim stay at the model values")
    if shape[0] != engram1_shape.d or shape[0] != engram14_shape.d:
        raise ValueError("Engram depth must equal D")
    if engram1_shape.h != _H or engram14_shape.h != _H:
        raise ValueError("Engram residual copies must equal H")

    for values, name, count in (
        (residual_bf16, "residual_bf16", _H * shape[0]),
        (incoming_pre_bits, "incoming_pre_bits", _H),
    ):
        _sequence_metadata(values, name)
        if len(values) != count:
            raise ValueError(f"{name} length does not match encoder metadata")
    for values, name in ((state.swa0, "state.swa0"), (state.swa1, "state.swa1")):
        _sequence_metadata(values, name)
        if len(values) != min(position, _WINDOW - 1) * swa_head_dim:
            raise ValueError(f"{name} length does not match position")
    for layer in state.full:
        if layer.next_position != position:
            raise ValueError("every Full state must match position")
    for layer in state.reuse:
        if layer.next_position != position:
            raise ValueError("every Reuse state must match position")
    layers = (
        params.swa0, params.layer1, *params.full, *params.reuse,
    )
    if any(getattr(layer.ffn, "image_token", False) is True for layer in layers):
        raise ValueError("encoder group only accepts text tokens")
    _sequence_metadata(ffn_shape, "ffn_shape")


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    state,
    params,
    engram_rows,
    *,
    observe=False,
    shape=_MODEL_SHAPE,
    swa_shape=_MODEL_SWA_SHAPE,
    ffn_shape=_MODEL_FFN_SHAPE,
    engram1_shape=_MODEL_ENGRAM,
    engram14_shape=_MODEL_ENGRAM_LAYER14,
    max_precision=_DEFAULT_MAX_PRECISION,
):
    """Run the fixed layer.0..19 plan on the actual per-layer handoffs."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = ratio2_block.runtime._shape(shape)
    swa_shape = swa_block.attention._shape(swa_shape)
    ffn_shape = swa_block._ffn_shape(ffn_shape)
    engram1_shape = engram._shape(engram1_shape)
    engram14_shape = engram._shape(engram14_shape)
    _metadata(
        residual_bf16, incoming_pre_bits, position, state, params, engram_rows,
        shape=shape, swa_shape=swa_shape, ffn_shape=ffn_shape,
        engram1_shape=engram1_shape, engram14_shape=engram14_shape,
    )

    head_dim = swa_shape[3]
    residual = tuple(residual_bf16)
    pre = tuple(incoming_pre_bits)
    layer_residuals = []
    layer_pres = []
    layer_current_kv = []
    layer_windows = []
    layer_selected = []
    layer_collapsed = []
    layer_normalized = []

    swa0 = swa_block._evaluate(
        residual, pre, position, state.swa0, params.swa0,
        observe=False, shape=swa_shape, ffn_shape=ffn_shape,
    )
    residual, pre = swa0.output_bf16, swa0.next_pre_bits
    next_swa0 = _roll(state.swa0, swa0.current_kv_bf16, position, head_dim)
    layer_residuals.append(residual)
    layer_pres.append(pre)
    layer_current_kv.append(swa0.current_kv_bf16)
    layer_windows.append(next_swa0)
    layer_selected.append(())
    layer_collapsed.append(())
    layer_normalized.append(())

    engram1_params = engram.EngramParams(
        engram_rows.layer1, params.engram1.wkv,
        params.engram1.q_weight_bf16, params.engram1.k_weight_bf16,
    )
    layer1_params = layer1_block.Layer1BlockParams(engram1_params, params.layer1)
    layer1 = layer1_block._evaluate(
        residual, pre, position, state.swa1, layer1_params,
        observe=observe, shape=swa_shape, ffn_shape=ffn_shape,
        engram_shape=engram1_shape,
    )
    if observe:
        layer1_output = layer1.output
        layer1_engram_residual = layer1.engram_residual_bf16
    else:
        layer1_output = layer1
        layer1_engram_residual = ()
    residual, pre = layer1_output.output_bf16, layer1_output.next_pre_bits
    next_swa1 = _roll(state.swa1, layer1_output.current_kv_bf16, position, head_dim)
    layer_residuals.append(residual)
    layer_pres.append(pre)
    layer_current_kv.append(layer1_output.current_kv_bf16)
    layer_windows.append(next_swa1)
    layer_selected.append(())
    layer_collapsed.append(())
    layer_normalized.append(())

    full_states = []
    reuse_states = []
    full_index = 0
    reuse_index = 0
    shared = None
    selection = None
    layer14_engram_residual = ()
    for kind in _LAYER_PLAN[2:]:
        if kind in ("full", "engram-full"):
            if kind == "engram-full":
                engram14_params = engram.EngramParams(
                    engram_rows.layer14, params.engram14.wkv,
                    params.engram14.q_weight_bf16,
                    params.engram14.k_weight_bf16,
                )
                layer14_engram_residual = engram._evaluate(
                    residual, engram14_params, shape=engram14_shape,
                    observe=False,
                )
                _require_finite_bf16(
                    layer14_engram_residual, "layer.14 Engram residual",
                )
                residual = layer14_engram_residual
            layer = ratio2_block._evaluate(
                residual, pre, position, state.full[full_index],
                params.full[full_index], observe=observe, shape=shape,
                ffn_shape=ffn_shape, max_precision=max_precision,
            )
            if observe:
                collapsed = layer.collapsed_bf16
                normalized = layer.normalized_bf16
                layer = layer.output
            else:
                collapsed, normalized = (), ()
            full_states.append(layer.state)
            shared = Ratio2ReuseSharedHistory(
                layer.state.main_packed, layer.state.main_scales,
            )
            selection = layer.selection
            full_index += 1
            current = layer.current_kv_bf16
            window = layer.state.swa_bf16
            selected = tuple(selection.selected)
        else:
            layer = ratio2_block._evaluate_reuse(
                residual, pre, position, state.reuse[reuse_index], shared,
                selection, params.reuse[reuse_index], observe=observe,
                shape=shape[:6], ffn_shape=ffn_shape,
                max_precision=max_precision,
            )
            if observe:
                collapsed = layer.collapsed_bf16
                normalized = layer.normalized_bf16
                layer = layer.output
            else:
                collapsed, normalized = (), ()
            reuse_states.append(layer.state)
            reuse_index += 1
            current = layer.current_kv_bf16
            window = layer.state.swa_bf16
            selected = tuple(selection.selected)
        residual, pre = layer.residual_bf16, layer.next_pre_bits
        layer_residuals.append(residual)
        layer_pres.append(pre)
        layer_current_kv.append(current)
        layer_windows.append(window)
        layer_selected.append(selected)
        layer_collapsed.append(collapsed)
        layer_normalized.append(normalized)

    output = EncoderGroupOutput(
        EncoderGroupState(
            next_swa0, next_swa1, tuple(full_states), tuple(reuse_states),
        ),
        residual,
        pre,
    )
    if observe:
        return EncoderGroupTrace(
            output, tuple(layer_residuals), tuple(layer_pres),
            tuple(layer_current_kv), tuple(layer_windows),
            tuple(layer_selected), tuple(layer_collapsed),
            tuple(layer_normalized), tuple(layer1_engram_residual),
            tuple(layer14_engram_residual),
        )
    return output


def encoder_group_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: EncoderGroupState,
    params: EncoderGroupParams,
    engram_rows: EncoderGroupEngramRows,
) -> EncoderGroupOutput:
    """Advance the fixed layer.0..19 encoder group one token at model shape."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params, engram_rows,
        observe=False, shape=_MODEL_SHAPE, swa_shape=_MODEL_SWA_SHAPE,
        ffn_shape=_MODEL_FFN_SHAPE, engram1_shape=_MODEL_ENGRAM,
        engram14_shape=_MODEL_ENGRAM_LAYER14,
    )


def trace_encoder_group_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: EncoderGroupState,
    params: EncoderGroupParams,
    engram_rows: EncoderGroupEngramRows,
) -> EncoderGroupTrace:
    """Observe every layer's seam, window and borrow evidence on the same core."""
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params, engram_rows,
        observe=True, shape=_MODEL_SHAPE, swa_shape=_MODEL_SWA_SHAPE,
        ffn_shape=_MODEL_FFN_SHAPE, engram1_shape=_MODEL_ENGRAM,
        engram14_shape=_MODEL_ENGRAM_LAYER14,
    )
