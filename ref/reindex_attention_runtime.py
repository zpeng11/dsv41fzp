"""P0062: explicit single-sequence state for ratio-1 Reindex main attention.

The step owns only the local window and progress; shared main/index rows and the
source pool stay passive borrows.  Every descriptor, the local prefix and the
pooled payloads are checked before the existing projection, retrieval and
compact-consumption cores run once, and the committed state is built only after
the last fallible stage.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import compressed_attention as attention
from ref import reindex_attention as reindex
from ref._rope_math import _DEFAULT_MAX_PRECISION
from ref.candidate_indexer import CandidatePool
from ref.full_indexer import FullIndexerHistory
from ref.reindex_attention import (
    ReindexAttentionHistory,
    ReindexAttentionOutput,
    ReindexAttentionParams,
    ReindexAttentionSelection,
)
from ref.shared_expert import _sequence_metadata


_MODEL_SHAPE = reindex._MODEL_SHAPE
_WINDOW = reindex._WINDOW
_CONTEXT = reindex._CONTEXT


@dataclass(frozen=True)
class ReindexAttentionRuntimeState:
    next_position: int
    swa_bf16: Sequence[int]


@dataclass(frozen=True)
class ReindexAttentionSharedHistory:
    main_packed: Sequence[int]
    main_scales: Sequence[int]
    index: FullIndexerHistory


@dataclass(frozen=True)
class ReindexAttentionRuntimeOutput:
    state: ReindexAttentionRuntimeState
    attention: ReindexAttentionOutput


@dataclass(frozen=True)
class ReindexAttentionRuntimeTrace:
    output: ReindexAttentionRuntimeOutput
    qr_bf16: tuple[int, ...]


def _position(position, state):
    """Check the progress scalar against the state before touching any payload."""
    if not isinstance(state, ReindexAttentionRuntimeState):
        raise TypeError("state must be ReindexAttentionRuntimeState")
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


def _window(state, position, shape):
    """Check only the local window's encoding and exact visible length."""
    expected = min(position, _WINDOW - 1) * shape[3]
    _sequence_metadata(state.swa_bf16, "state.swa_bf16")
    if len(state.swa_bf16) != expected:
        raise ValueError("state.swa_bf16 length does not match position")


def _reindex_attention_step(input_bf16, position, state, shared, pool, params, *,
                            shape=_MODEL_SHAPE,
                            max_precision=_DEFAULT_MAX_PRECISION):
    """Run one immutable step and return its full contracted observation."""
    position = _position(position, state)
    if not isinstance(shared, ReindexAttentionSharedHistory):
        raise TypeError("shared must be ReindexAttentionSharedHistory")
    if not isinstance(shared.index, FullIndexerHistory):
        raise TypeError("shared.index must be FullIndexerHistory")
    if not isinstance(params, ReindexAttentionParams):
        raise TypeError("params must be ReindexAttentionParams")
    shape = attention._shape(shape)
    max_precision = attention._precision(max_precision)
    _window(state, position, shape)
    history = ReindexAttentionHistory(
        state.swa_bf16, shared.main_packed, shared.main_scales, shared.index,
    )
    prepared = reindex._prepare(
        input_bf16, position, history, pool, params, shape=shape,
    )
    hidden, _, heads, head_dim, groups, o_rank, _, _ = shape
    qr, rotated_q, current_kv = _shared_core._project(
        prepared.inputs, prepared.wq_a, prepared.q_weight, prepared.wq_b,
        prepared.wkv, prepared.kv_weight, prepared.position,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    selected = reindex._select(
        prepared, qr, shape=shape, max_precision=max_precision,
    )
    compact = reindex._compact_selected(prepared.slots, selected)
    _, _, _, _, hidden_result = _shared_core._consume(
        rotated_q, prepared.swa, current_kv, prepared.main_packed,
        prepared.main_scales, compact, prepared.position, prepared.sink,
        prepared.wo_a, prepared.wo_b, hidden=hidden, heads=heads,
        head_dim=head_dim, groups=groups, o_rank=o_rank,
        max_precision=max_precision,
    )
    selection = ReindexAttentionSelection(
        prepared.position, prepared.position + 1, selected,
    )
    window = (prepared.swa + current_kv)[-(_WINDOW - 1) * head_dim:]
    committed = ReindexAttentionRuntimeState(prepared.position + 1, window)
    result = ReindexAttentionRuntimeOutput(
        committed,
        ReindexAttentionOutput(hidden_result, current_kv, selection),
    )
    return ReindexAttentionRuntimeTrace(result, qr)


def reindex_attention_step(
    input_bf16: Sequence[int], position: int,
    state: ReindexAttentionRuntimeState,
    shared: ReindexAttentionSharedHistory, pool: CandidatePool,
    params: ReindexAttentionParams,
) -> ReindexAttentionRuntimeOutput:
    """Advance one fixed-model step and return the committed result."""
    return _reindex_attention_step(
        input_bf16, position, state, shared, pool, params,
        shape=_MODEL_SHAPE,
    ).output


def trace_reindex_attention_step(
    input_bf16: Sequence[int], position: int,
    state: ReindexAttentionRuntimeState,
    shared: ReindexAttentionSharedHistory, pool: CandidatePool,
    params: ReindexAttentionParams,
) -> ReindexAttentionRuntimeTrace:
    """Observe the single qr seam from the same fixed-model step core."""
    return _reindex_attention_step(
        input_bf16, position, state, shared, pool, params,
        shape=_MODEL_SHAPE,
    )
