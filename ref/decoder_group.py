"""P0076: fixed layer.20..39 decoder-group composition under docs/BLOCK.md.

Full runs once and publishes the shared rows, selection and pool; Reindex
re-scores in that same-step pool and publishes a new selection; Reuse borrows
the shared rows and the latest index source's selection.  The public entries
are fixed at twenty layers; the private core also evaluates shorter prefixes.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import ratio1_block as full_block
from ref import ratio1_reuse_block as reuse_block
from ref import reindex_block
from ref.full_indexer import FullIndexerHistory
from ref.ratio1_attention_runtime import Ratio1AttentionRuntimeState
from ref.ratio1_reuse_attention import Ratio1ReuseSelection
from ref.ratio1_reuse_attention_runtime import (
    Ratio1ReuseAttentionRuntimeState,
    Ratio1ReuseAttentionSharedHistory,
)
from ref.reindex_attention_runtime import (
    ReindexAttentionRuntimeState,
    ReindexAttentionSharedHistory,
)


_MODEL_SHAPE = full_block._MODEL_SHAPE
_MODEL_FFN_SHAPE = full_block._MODEL_FFN_SHAPE
_DEFAULT_MAX_PRECISION = full_block._DEFAULT_MAX_PRECISION
_LAYER_PLAN = (
    "full", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
    "reindex", "reuse", "reuse", "reuse",
)
_REUSE_LAYERS = _LAYER_PLAN.count("reuse")
_REINDEX_LAYERS = _LAYER_PLAN.count("reindex")


@dataclass(frozen=True)
class DecoderGroupParams:
    """The Full block, the Reuse blocks and the Reindex blocks of the group."""

    full: full_block.Ratio1BlockParams
    reuse: tuple[reuse_block.Ratio1ReuseBlockParams, ...]
    reindex: tuple[reindex_block.ReindexBlockParams, ...] = ()


@dataclass(frozen=True)
class DecoderGroupState:
    """Committed per-layer state of the fixed layer.20..39 decoder group."""

    full: Ratio1AttentionRuntimeState
    reuse: tuple[Ratio1ReuseAttentionRuntimeState, ...]
    reindex: tuple[ReindexAttentionRuntimeState, ...] = ()


@dataclass(frozen=True)
class DecoderGroupOutput:
    """The final residual and pre together with the next group state."""

    state: DecoderGroupState
    residual_bf16: tuple[int, ...]
    next_pre_bits: tuple[int, ...]


@dataclass(frozen=True)
class DecoderGroupTrace:
    """The group result plus every layer's seams, selection and pool evidence."""

    output: DecoderGroupOutput
    layer_residual_bf16: tuple[tuple[int, ...], ...]
    layer_next_pre_bits: tuple[tuple[int, ...], ...]
    layer_current_kv_bf16: tuple[tuple[int, ...], ...]
    layer_state_swa_bf16: tuple[tuple[int, ...], ...]
    shared: Ratio1ReuseAttentionSharedHistory
    selection: Ratio1ReuseSelection
    candidate_blocks: tuple[int, ...]
    layer_selected: tuple[tuple[int, ...], ...]
    layer_candidate_blocks: tuple[tuple[int, ...], ...]


def _layer_plan(state, params):
    """Check that both tuples describe the same fixed layer-plan prefix."""
    total = 1 + len(params.reuse) + len(params.reindex)
    if total > len(_LAYER_PLAN):
        raise ValueError("params describe more than the fixed decoder layers")
    plan = _LAYER_PLAN[:total]
    if (plan.count("reuse") != len(params.reuse)
            or plan.count("reindex") != len(params.reindex)):
        raise ValueError(
            "params must describe a prefix of the fixed decoder layer plan"
        )
    if (len(state.reuse) != len(params.reuse)
            or len(state.reindex) != len(params.reindex)):
        raise ValueError("state and params must describe the same layer prefix")
    return plan


def _public_metadata(state, params):
    """Require the fixed twenty-layer public shape before any layer."""
    if not isinstance(state, DecoderGroupState):
        raise TypeError("state must be DecoderGroupState")
    if not isinstance(params, DecoderGroupParams):
        raise TypeError("params must be DecoderGroupParams")
    if ((len(params.reuse), len(params.reindex))
            != (_REUSE_LAYERS, _REINDEX_LAYERS)):
        raise ValueError("params must describe the fixed twenty decoder layers")
    if ((len(state.reuse), len(state.reindex))
            != (_REUSE_LAYERS, _REINDEX_LAYERS)):
        raise ValueError("state must describe the fixed twenty decoder layers")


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
    plan = _layer_plan(state, params)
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
    for index, layer_state in enumerate(state.reindex):
        if not isinstance(layer_state, ReindexAttentionRuntimeState):
            raise TypeError(
                f"state.reindex[{index}] must be ReindexAttentionRuntimeState"
            )
    for index, layer_params in enumerate(params.reindex):
        if not isinstance(layer_params, reindex_block.ReindexBlockParams):
            raise TypeError(
                f"params.reindex[{index}] must be ReindexBlockParams"
            )
    if any(getattr(layer.ffn, "image_token", False) is True
           for layer in (params.full, *params.reuse, *params.reindex)):
        raise ValueError("decoder group only accepts text tokens")
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if any(layer.next_position != position
           for layer in (state.full, *state.reuse, *state.reindex)):
        raise ValueError("every layer state must match position")
    return plan


def _reuse_selection(selection):
    """Adapt a Full or Reindex formal selection for Reuse consumers."""
    if isinstance(selection, Ratio1ReuseSelection):
        return selection
    pool = getattr(selection, "pool", None)
    if pool is not None:
        return Ratio1ReuseSelection(
            pool.position, pool.visible_rows, selection.selected,
        )
    return Ratio1ReuseSelection(
        selection.position, selection.visible_rows, selection.selected,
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
    """Run the fixed layer-plan prefix on the actual per-layer handoffs."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    plan = _metadata(position, state, params)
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
    reindex_shared = ReindexAttentionSharedHistory(
        full.state.main_packed, full.state.main_scales,
        FullIndexerHistory(full.state.index_packed, full.state.index_scales),
    )
    pool = full.selection.pool
    selection = _reuse_selection(full.selection)
    residual, pre = full.residual_bf16, full.next_pre_bits
    layer_residuals = [residual]
    layer_pres = [pre]
    layer_current_kv = [full.current_kv_bf16]
    layer_windows = [full.state.swa_bf16]
    layer_selected = [tuple(full.selection.selected)]
    layer_candidates = [tuple(pool.blocks)]
    reuse_states = []
    reindex_states = []
    reuse_index = 0
    reindex_index = 0
    for kind in plan[1:]:
        if kind == "reuse":
            layer = reuse_block._evaluate(
                residual, pre, position, state.reuse[reuse_index], shared,
                selection, params.reuse[reuse_index],
                observe=False, shape=shape[:6], ffn_shape=ffn_shape,
                max_precision=max_precision,
            )
            reuse_states.append(layer.state)
            reuse_index += 1
            selected = tuple(selection.selected)
            candidates = ()
        else:
            layer = reindex_block._evaluate(
                residual, pre, position, state.reindex[reindex_index],
                reindex_shared, pool, params.reindex[reindex_index],
                observe=False, shape=shape, ffn_shape=ffn_shape,
                max_precision=max_precision,
            )
            reindex_states.append(layer.state)
            reindex_index += 1
            selection = _reuse_selection(layer.selection)
            selected = tuple(layer.selection.selected)
            candidates = tuple(pool.blocks)
        residual, pre = layer.residual_bf16, layer.next_pre_bits
        layer_residuals.append(residual)
        layer_pres.append(pre)
        layer_current_kv.append(layer.current_kv_bf16)
        layer_windows.append(layer.state.swa_bf16)
        layer_selected.append(selected)
        layer_candidates.append(candidates)
    output = DecoderGroupOutput(
        DecoderGroupState(
            full.state, tuple(reuse_states), tuple(reindex_states),
        ),
        residual, pre,
    )
    if observe:
        return DecoderGroupTrace(
            output, tuple(layer_residuals), tuple(layer_pres),
            tuple(layer_current_kv), tuple(layer_windows), shared,
            _reuse_selection(full.selection), tuple(pool.blocks),
            tuple(layer_selected), tuple(layer_candidates),
        )
    return output


def decoder_group_step(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    state: DecoderGroupState,
    params: DecoderGroupParams,
) -> DecoderGroupOutput:
    """Advance the fixed layer.20..39 decoder group one token at model shape."""
    _public_metadata(state, params)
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
    """Observe the per-layer seams, selection and pool evidence on the same core."""
    _public_metadata(state, params)
    return _evaluate(
        residual_bf16, incoming_pre_bits, position, state, params,
        observe=True, shape=_MODEL_SHAPE, ffn_shape=_MODEL_FFN_SHAPE,
    )
