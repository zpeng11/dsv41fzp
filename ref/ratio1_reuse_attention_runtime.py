"""P0063: explicit local state for single-sequence ratio-1 Reuse attention.

The source main rows and latest formal selection stay passive borrows.  The
existing Reuse preparation and numerical cores run once, and only their verified
local snapshot and formal current KV construct the next immutable state.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import compressed_attention as attention
from ref import ratio1_reuse_attention as reuse
from ref._rope_math import _DEFAULT_MAX_PRECISION
from ref.ratio1_reuse_attention import (
    Ratio1ReuseAttentionHistory,
    Ratio1ReuseAttentionOutput,
    Ratio1ReuseAttentionParams,
    Ratio1ReuseSelection,
)
from ref.shared_expert import _sequence_metadata


_MODEL_SHAPE = reuse._MODEL_SHAPE
_WINDOW = reuse._WINDOW
_CONTEXT = reuse._CONTEXT


@dataclass(frozen=True)
class Ratio1ReuseAttentionRuntimeState:
    next_position: int
    swa_bf16: Sequence[int]


@dataclass(frozen=True)
class Ratio1ReuseAttentionSharedHistory:
    main_packed: Sequence[int]
    main_scales: Sequence[int]


@dataclass(frozen=True)
class Ratio1ReuseAttentionRuntimeOutput:
    state: Ratio1ReuseAttentionRuntimeState
    attention: Ratio1ReuseAttentionOutput


def _position(position, state):
    """Validate explicit progress before touching external payloads."""
    if not isinstance(state, Ratio1ReuseAttentionRuntimeState):
        raise TypeError("state must be Ratio1ReuseAttentionRuntimeState")
    position = attention._integer(position, "position")
    next_position = attention._integer(
        state.next_position, "state.next_position",
    )
    if not 0 <= next_position <= _CONTEXT:
        raise ValueError("state.next_position must be in [0, C]")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position must be in [0, C)")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    return position


def _ratio1_reuse_attention_step(
    input_bf16, position, state, shared, selection, params, *,
    shape=_MODEL_SHAPE, max_precision=_DEFAULT_MAX_PRECISION,
):
    """Run one Reuse evaluation and construct its committed local state."""
    position = _position(position, state)
    if not isinstance(shared, Ratio1ReuseAttentionSharedHistory):
        raise TypeError("shared must be Ratio1ReuseAttentionSharedHistory")
    if not isinstance(params, Ratio1ReuseAttentionParams):
        raise TypeError("params must be Ratio1ReuseAttentionParams")
    shape = reuse._shape(shape)
    max_precision = attention._precision(max_precision)
    _sequence_metadata(state.swa_bf16, "state.swa_bf16")
    if len(state.swa_bf16) != min(position, _WINDOW - 1) * shape[3]:
        raise ValueError("state.swa_bf16 length does not match position")
    history = Ratio1ReuseAttentionHistory(
        state.swa_bf16, shared.main_packed, shared.main_scales,
    )
    prepared = reuse._prepare(
        input_bf16, position, history, selection, params, shape=shape,
    )
    hidden, _, heads, head_dim, groups, o_rank = shape
    _, rotated_q, current_kv = _shared_core._project(
        prepared.inputs, prepared.wq_a, prepared.q_weight, prepared.wq_b,
        prepared.wkv, prepared.kv_weight, prepared.position,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    _, _, _, _, hidden_result = _shared_core._consume(
        rotated_q, prepared.swa, current_kv, prepared.main_packed,
        prepared.main_scales, prepared.selected, prepared.position,
        prepared.sink, prepared.wo_a, prepared.wo_b, hidden=hidden,
        heads=heads, head_dim=head_dim, groups=groups, o_rank=o_rank,
        max_precision=max_precision,
    )
    window = (prepared.swa + current_kv)[-(_WINDOW - 1) * head_dim:]
    return Ratio1ReuseAttentionRuntimeOutput(
        Ratio1ReuseAttentionRuntimeState(prepared.position + 1, window),
        Ratio1ReuseAttentionOutput(hidden_result, current_kv),
    )


def ratio1_reuse_attention_step(
    input_bf16: Sequence[int], position: int,
    state: Ratio1ReuseAttentionRuntimeState,
    shared: Ratio1ReuseAttentionSharedHistory,
    selection: Ratio1ReuseSelection, params: Ratio1ReuseAttentionParams,
) -> Ratio1ReuseAttentionRuntimeOutput:
    """Advance one fixed-model step and return its complete formal result."""
    return _ratio1_reuse_attention_step(
        input_bf16, position, state, shared, selection, params,
        shape=_MODEL_SHAPE,
    )
