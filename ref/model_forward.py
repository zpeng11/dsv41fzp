"""P0078: fixed model-level single-token numeric reference.

The model owns only the first and last stages: token embedding, the four-copy
mHC residual expansion with the per-token one-hot initial pre, and the closing
hc_pre / RMSNorm / head projection.  The forty layers stay inside the accepted
encoder and decoder groups.  This module is a pure state advance over validated
material: it defines no capacity, retry or invalidation protocol of its own.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import decoder_group, encoder_group, model_io
from ref import engram
from ref.compressed_attention_runtime import CompressedAttentionRuntimeState
from ref.mhc import _H
from ref.ratio1_attention_runtime import Ratio1AttentionRuntimeState
from ref.ratio1_reuse_attention_runtime import Ratio1ReuseAttentionRuntimeState
from ref.ratio2_block import Ratio2ReuseState
from ref.reindex_attention_runtime import ReindexAttentionRuntimeState

# The identity mix used at the start of every token (docs/MODEL.md §2.8).
_INITIAL_PRE_BITS = (0x3F800000, 0, 0, 0)


@dataclass(frozen=True)
class EncoderShape:
    """Private shape of the twenty-layer encoder group."""

    attention: tuple[int, ...]
    swa: tuple[int, ...]
    ffn: tuple[int, int]
    engram1: engram._Shape
    engram14: engram._Shape


@dataclass(frozen=True)
class ModelShape:
    """Private fixed shape of the complete model."""

    encoder: EncoderShape
    decoder: tuple[int, ...]
    vocabulary: int


@dataclass(frozen=True)
class ModelParams:
    """The encoder/decoder weights and the three endpoint weight tables."""

    encoder: encoder_group.EncoderGroupParams
    decoder: decoder_group.DecoderGroupParams
    embedding_bf16: Sequence[int]
    norm_bf16: Sequence[int]
    head_bf16: Sequence[int]


@dataclass(frozen=True)
class ModelInput:
    """One token plus the pre-selected layer.1 and layer.14 Engram rows."""

    token_id: int
    engram_layer1: engram.EngramRows
    engram_layer14: engram.EngramRows


@dataclass(frozen=True)
class ModelStepResult:
    """The model's formal per-token result."""

    logits_bits: tuple[int, ...]
    greedy_token: int


@dataclass(frozen=True)
class ModelObservation:
    """Only the model seams: the endpoint rows and the two group handoffs."""

    embedding_bf16: tuple[int, ...]
    encoder_residual_bf16: tuple[int, ...]
    decoder_residual_bf16: tuple[int, ...]
    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]
    initial_pre_bits: tuple[int, ...]
    encoder_pre_bits: tuple[int, ...]
    decoder_pre_bits: tuple[int, ...]
    encoder_position: int
    decoder_position: int
    encoder_valid: bool
    decoder_valid: bool


@dataclass(frozen=True)
class ModelStepTrace:
    """The formal result together with the model seams that produced it."""

    result: ModelStepResult
    observation: ModelObservation


@dataclass(frozen=True)
class ModelState:
    """Committed group states and the shared model position."""

    encoder: encoder_group.EncoderGroupState
    decoder: decoder_group.DecoderGroupState
    position: int


def _initial_encoder_state(shape: ModelShape) -> encoder_group.EncoderGroupState:
    """The encoder starts empty at position zero."""
    head_dim = shape.encoder.attention[3]
    pending = (0,) * head_dim
    full = tuple(
        CompressedAttentionRuntimeState(
            0, pending, pending, (), (), (), (), ()
        )
        for _ in range(encoder_group._FULL_LAYERS)
    )
    reuse = tuple(
        Ratio2ReuseState(0, ()) for _ in range(encoder_group._REUSE_LAYERS)
    )
    return encoder_group.EncoderGroupState((), (), full, reuse)


def _initial_decoder_state() -> decoder_group.DecoderGroupState:
    """The decoder starts empty at position zero."""
    full = Ratio1AttentionRuntimeState(0, (), (), (), (), ())
    reuse = tuple(
        Ratio1ReuseAttentionRuntimeState(0, ())
        for _ in range(decoder_group._REUSE_LAYERS)
    )
    reindex = tuple(
        ReindexAttentionRuntimeState(0, ())
        for _ in range(decoder_group._REINDEX_LAYERS)
    )
    return decoder_group.DecoderGroupState(full, reuse, reindex)


def initial_state(shape: ModelShape) -> ModelState:
    """Return the empty model state shared by the two accepted groups."""
    return ModelState(
        _initial_encoder_state(shape), _initial_decoder_state(), 0
    )


def advance(
    state: ModelState,
    model_input: ModelInput,
    params: ModelParams,
    shape: ModelShape,
):
    """Run one token and return the next numeric state plus the model seams."""
    position = state.position
    dim = shape.encoder.attention[0]
    row = tuple(model_io.embed(
        model_input.token_id, params.embedding_bf16,
        dim=dim, vocabulary=shape.vocabulary,
    ))
    residual = row * _H
    initial_pre = _INITIAL_PRE_BITS

    encoder_output = encoder_group._evaluate(
        residual, initial_pre, position, state.encoder, params.encoder,
        encoder_group.EncoderGroupEngramRows(
            model_input.engram_layer1, model_input.engram_layer14),
        observe=False,
        shape=shape.encoder.attention,
        swa_shape=shape.encoder.swa,
        ffn_shape=shape.encoder.ffn,
        engram1_shape=shape.encoder.engram1,
        engram14_shape=shape.encoder.engram14,
    )

    decoder_output = decoder_group._evaluate(
        encoder_output.residual_bf16, encoder_output.next_pre_bits, position,
        state.decoder, params.decoder, observe=False, shape=shape.decoder,
        ffn_shape=shape.encoder.ffn,
    )

    finished = model_io.finish(
        decoder_output.residual_bf16, decoder_output.next_pre_bits,
        params.norm_bf16, params.head_bf16,
        dim=shape.decoder[0], vocabulary=shape.vocabulary,
    )

    result = ModelStepResult(
        tuple(finished.logits_bits), int(finished.greedy_token)
    )
    observation = ModelObservation(
        embedding_bf16=row,
        encoder_residual_bf16=tuple(encoder_output.residual_bf16),
        decoder_residual_bf16=tuple(decoder_output.residual_bf16),
        collapsed_bf16=tuple(finished.collapsed_bf16),
        normalized_bf16=tuple(finished.normalized_bf16),
        initial_pre_bits=initial_pre,
        encoder_pre_bits=tuple(encoder_output.next_pre_bits),
        decoder_pre_bits=tuple(decoder_output.next_pre_bits),
        encoder_position=encoder_output.state.full[0].next_position,
        decoder_position=decoder_output.state.full.next_position,
        encoder_valid=True,
        decoder_valid=True,
    )
    next_state = ModelState(
        encoder_output.state, decoder_output.state, position + 1
    )
    return next_state, ModelStepTrace(result, observation)
