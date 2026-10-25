"""P0046: explicit-material layer.1 composition under docs/LAYER1_BLOCK.md.

All Engram and Block metadata and payloads are checked before numerical work.
Only immutable snapshots reach the accepted component cores; observation keeps
actual handoff values from that execution, not component-internal trajectories.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import engram, swa_block as block
from ref.mhc import _H
from ref.router import _require_finite_bf16


@dataclass(frozen=True)
class Layer1BlockParams:
    """Borrowed material for the Engram prefix and pure SWA Block."""

    engram: engram.EngramParams
    block: block.SwaBlockParams


@dataclass(frozen=True)
class Layer1BlockTrace:
    output: block.SwaBlockOutput
    engram_residual_bf16: tuple[int, ...]
    attention_residual_bf16: tuple[int, ...]
    attention_pre_bits: tuple[int, ...]


def _prepare(
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    params,
    *,
    shape,
    ffn_shape,
    engram_shape,
):
    """Check the metadata union, then freeze and validate every external payload."""
    shape = block.attention._shape(shape)
    ffn_shape = block._ffn_shape(ffn_shape)
    engram_shape = engram._shape(engram_shape)
    if engram_shape.h != _H or engram_shape.d != shape[0]:
        raise ValueError("Engram and Block must share H and D")
    if not isinstance(params, Layer1BlockParams):
        raise TypeError("params must be a Layer1BlockParams")
    if not isinstance(params.block, block.SwaBlockParams):
        raise TypeError("params.block must be a SwaBlockParams")

    block._attention_metadata(
        params.block.attention,
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        shape=shape,
    )
    block._ffn_metadata(params.block.ffn, hidden=shape[0], ffn_shape=ffn_shape)
    if params.block.ffn.image_token:
        raise ValueError("layer.1 composition only accepts text tokens")

    (
        _, hash_ids, w_codes, scales, wkv, residual, q_weight, k_weight
    ) = engram._prepare(residual_bf16, params.engram, shape=engram_shape)
    engram_params = engram.EngramParams(
        engram.EngramRows(hash_ids, w_codes, scales), wkv, q_weight, k_weight
    )
    attention_params, inputs = block._snapshot_attention(
        params.block.attention,
        residual,
        incoming_pre_bits,
        position,
        history_bf16,
        shape=shape,
    )
    ffn_params = block._snapshot_ffn(
        params.block.ffn, hidden=shape[0], ffn_shape=ffn_shape
    )
    return (
        shape,
        ffn_shape,
        engram_shape,
        inputs,
        Layer1BlockParams(
            engram_params, block.SwaBlockParams(attention_params, ffn_params)
        ),
    )


def _evaluate(
    residual_bf16,
    incoming_pre_bits,
    position,
    history_bf16,
    params,
    *,
    observe=False,
    shape=block._MODEL_SHAPE,
    ffn_shape=block._MODEL_FFN_SHAPE,
    engram_shape=engram._MODEL,
):
    """Run the actual Engram output through the pure SWA core on frozen material."""
    shape, ffn_shape, engram_shape, inputs, params = _prepare(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        params,
        shape=shape,
        ffn_shape=ffn_shape,
        engram_shape=engram_shape,
    )
    residual, incoming_pre, position, history = inputs
    engram_residual = engram._evaluate(
        residual, params.engram, shape=engram_shape, observe=False
    )
    _require_finite_bf16(engram_residual, "Engram residual entering Block")
    result = block._evaluate(
        engram_residual,
        incoming_pre,
        position,
        history,
        params.block,
        observe=observe,
        shape=shape,
        ffn_shape=ffn_shape,
    )
    if observe:
        return Layer1BlockTrace(
            result.output,
            engram_residual,
            result.attention_residual_bf16,
            result.attention_pre_bits,
        )
    return result


def layer1_block(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    history_bf16: Sequence[int],
    params: Layer1BlockParams,
) -> block.SwaBlockOutput:
    """Return all three formal results of the fixed layer.1 text composition."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        params,
        observe=False,
        shape=block._MODEL_SHAPE,
        ffn_shape=block._MODEL_FFN_SHAPE,
        engram_shape=engram._MODEL,
    )


def trace_layer1_block(
    residual_bf16: Sequence[int],
    incoming_pre_bits: Sequence[int],
    position: int,
    history_bf16: Sequence[int],
    params: Layer1BlockParams,
) -> Layer1BlockTrace:
    """Observe the three inter-component handoffs on the ordinary numerical core."""
    return _evaluate(
        residual_bf16,
        incoming_pre_bits,
        position,
        history_bf16,
        params,
        observe=True,
        shape=block._MODEL_SHAPE,
        ffn_shape=block._MODEL_FFN_SHAPE,
        engram_shape=engram._MODEL,
    )
