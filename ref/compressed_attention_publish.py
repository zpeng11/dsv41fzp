"""P0054: Full compressed-attention step with the same-step selection published.

The new orchestration composes the existing Compressor, compressed-KV, projection,
RoPE, quantization, Full indexer, sparse attention and output projection results.
The published slots come from that single indexer execution, so the same-step qr is
never regenerated and no old Full/runtime trace is read or reused.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _reuse_compressed_attention_core as _shared_core
from ref import compressed_attention as attention
from ref import compressed_attention_runtime as runtime
from ref._reuse_compressed_attention_core import _consume, _project
from ref.compressed_attention_runtime import (
    CompressedAttentionRuntimeOutput,
    CompressedAttentionRuntimeParams,
    CompressedAttentionRuntimeState,
)
from ref.compressed_attention_selection import CompressedAttentionSelection
from ref.compressed_kv import _compressed_kv
from ref.compressor import CompressorState, _compressor_step
from ref.full_indexer import FullIndexerHistory


_MODEL_SHAPE = runtime._MODEL_SHAPE
_DEFAULT_MAX_PRECISION = runtime._DEFAULT_MAX_PRECISION
_WINDOW = runtime._WINDOW
_RATIO = 2


@dataclass(frozen=True)
class CompressedAttentionPublishedOutput:
    """The unchanged runtime output together with its selection descriptor."""

    output: CompressedAttentionRuntimeOutput
    selection: CompressedAttentionSelection


@dataclass(frozen=True)
class CompressedAttentionPublishedTrace:
    """The published result and the same execution's pre-RoPE latent."""

    output: CompressedAttentionPublishedOutput
    latent_bf16: tuple[int, ...] | None


def _evaluate(input_bf16, position, state, params, *, shape=_MODEL_SHAPE,
              observe=False, max_precision=_DEFAULT_MAX_PRECISION):
    """Run one published step on the shared core for both entry points."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    shape = runtime._shape(shape)
    max_precision = attention._precision(max_precision)
    if not isinstance(state, CompressedAttentionRuntimeState):
        raise TypeError("state must be a CompressedAttentionRuntimeState")
    if not isinstance(params, CompressedAttentionRuntimeParams):
        raise TypeError("params must be a CompressedAttentionRuntimeParams")

    prepared = runtime._prepare(input_bf16, position, state, params, shape=shape)
    hidden, _, heads, head_dim, groups, o_rank, _, index_head_dim = shape
    p = prepared.position

    compressor_state = CompressorState(
        p, prepared.pending_kv, prepared.pending_score
    )
    compressor_output = _compressor_step(
        prepared.inputs, p, compressor_state, prepared.compressor,
        dim=hidden, head_dim=head_dim, observe=False,
        max_precision=max_precision,
    )
    latent = compressor_output.latent_bf16

    main_packed = prepared.main_packed
    main_scales = prepared.main_scales
    index_packed = prepared.index_packed
    index_scales = prepared.index_scales
    if latent is not None:
        new_rows = _compressed_kv(
            latent, p, prepared.compressed_kv,
            head_dim=head_dim, index_head_dim=index_head_dim,
            observe=False, max_precision=max_precision,
        )
        main_packed = main_packed + new_rows.main_packed
        main_scales = main_scales + new_rows.main_scales
        index_packed = index_packed + new_rows.index_packed
        index_scales = index_scales + new_rows.index_scales

    qr, rotated_q, current_kv = _project(
        prepared.inputs, prepared.attention.wq_a,
        prepared.attention.q_norm_weight_bf16, prepared.attention.wq_b,
        prepared.attention.wkv, prepared.attention.kv_norm_weight_bf16, p,
        heads=heads, head_dim=head_dim, max_precision=max_precision,
    )
    selected = attention._select_slots(
        prepared.inputs, qr, p, FullIndexerHistory(index_packed, index_scales),
        prepared.attention.indexer, shape=shape, max_precision=max_precision,
    )
    _, _, _, _, hidden_result = _consume(
        rotated_q, prepared.swa, current_kv, main_packed, main_scales, selected,
        p, prepared.attention.sink_bits, prepared.attention.wo_a,
        prepared.attention.wo_b,
        hidden=hidden, heads=heads, head_dim=head_dim, groups=groups,
        o_rank=o_rank, max_precision=max_precision,
    )

    limit = (_WINDOW - 1) * head_dim
    next_state = CompressedAttentionRuntimeState(
        p + 1,
        compressor_output.state.pending_kv_bits,
        compressor_output.state.pending_score_bits,
        main_packed,
        main_scales,
        index_packed,
        index_scales,
        (prepared.swa + current_kv)[-limit:],
    )
    output = CompressedAttentionRuntimeOutput(
        next_state, hidden_result, current_kv
    )
    published = CompressedAttentionPublishedOutput(
        output,
        CompressedAttentionSelection(p, (p + 1) // _RATIO, selected),
    )
    if observe:
        return CompressedAttentionPublishedTrace(published, latent)
    return published


def compressed_attention_step_publish(
    input_bf16: Sequence[int],
    position: int,
    state: CompressedAttentionRuntimeState,
    params: CompressedAttentionRuntimeParams,
) -> CompressedAttentionPublishedOutput:
    """Advance one Full runtime step and publish its same-step selection."""
    return _evaluate(
        input_bf16, position, state, params, shape=_MODEL_SHAPE, observe=False
    )


def trace_compressed_attention_step_publish(
    input_bf16: Sequence[int],
    position: int,
    state: CompressedAttentionRuntimeState,
    params: CompressedAttentionRuntimeParams,
) -> CompressedAttentionPublishedTrace:
    """Observe the same published execution's pre-RoPE latent."""
    return _evaluate(
        input_bf16, position, state, params, shape=_MODEL_SHAPE, observe=True
    )
