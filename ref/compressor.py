"""P0049: ratio-2 single-token Compressor latent CPU oracle under docs/COMPRESSOR.md.

The public entry fixes the model hidden size, head dimension, context limit, and
ratio. BF16 storage is widened exactly to binary32 for every projection product;
the two projections and the cross-step pending rows remain binary32 until the
completed group pools them. The ordinary and observing entries share one core,
which validates all metadata, snapshots every external payload, checks every
encoded value, and only then evaluates. Exact exponential rounding and RMSNorm
are reused from the existing references.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref._sparse_attention_math import (
    _DEFAULT_MAX_PRECISION,
    _validate_precision,
    exp_bits,
)
from ref.formats import fp32_bits_to_bf16
from ref.mhc import (
    _divide,
    _multiply,
    _positive,
    _subtract,
    _sum,
    rms_norm,
)
from ref.router import (
    _finite_fraction,
    _require_finite_bf16,
    _require_finite_fp32,
)
from ref.shared_expert import _encoded, _sequence_metadata, _snapshot


_RATIO = 2
_DIM = 5120
_HEAD_DIM = 512
_CONTEXT = 1_048_576


@dataclass(frozen=True)
class CompressorParams:
    """BF16 storage for the two projections and the post-pool RMSNorm weight."""

    wkv_weight_bf16: Sequence[int]
    wgate_weight_bf16: Sequence[int]
    norm_weight_bf16: Sequence[int]


@dataclass(frozen=True)
class CompressorState:
    """The position and two binary32 pending rows of one incomplete group."""

    next_position: int
    pending_kv_bits: Sequence[int]
    pending_score_bits: Sequence[int]


@dataclass(frozen=True)
class CompressorOutput:
    """The next state and, only for a completed group, the pre-RoPE latent."""

    state: CompressorState
    latent_bf16: tuple[int, ...] | None


@dataclass(frozen=True)
class CompressorTrace:
    """Contracted seams from the same execution as ``compressor_step``."""

    output: CompressorOutput
    kv_projected_bits: tuple[int, ...]
    score_projected_bits: tuple[int, ...]
    pooled_bits: tuple[int, ...] | None
    norm_input_bf16: tuple[int, ...] | None


def _integer(value, name: str) -> int:
    """Require a non-bool integer metadata value."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _shape(dim, head_dim) -> tuple[int, int]:
    """Validate the private component dimensions without widening the public domain."""
    dim = _integer(dim, "dim")
    head_dim = _integer(head_dim, "head_dim")
    if dim <= 0:
        raise ValueError("dim must be positive")
    if not 0 < head_dim <= 1 << 24:
        raise ValueError("head_dim must be positive and at most 2**24")
    return dim, head_dim


def _position(position, state) -> int:
    """Check the caller position against the state before any payload is read."""
    position = _integer(position, "position")
    next_position = _integer(state.next_position, "state.next_position")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position must be in [0, C)")
    if not 0 <= next_position <= _CONTEXT:
        raise ValueError("state.next_position must be in [0, C]")
    if next_position != position:
        raise ValueError("state.next_position must equal position")
    return position


def _metadata(input_bf16, state, params, dim: int, head_dim: int):
    """Scan every external sequence's type and length before taking snapshots."""
    sequences = (
        (input_bf16, "input_bf16", dim, 16),
        (params.wkv_weight_bf16, "wkv_weight_bf16", head_dim * dim, 16),
        (params.wgate_weight_bf16, "wgate_weight_bf16", head_dim * dim, 16),
        (params.norm_weight_bf16, "norm_weight_bf16", head_dim, 16),
        (state.pending_kv_bits, "pending_kv_bits", head_dim, 32),
        (state.pending_score_bits, "pending_score_bits", head_dim, 32),
    )
    for values, name, _, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _, _ in sequences)
    for length, (_, name, expected, _) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match its metadata")
    return sequences, lengths


def _inputs(input_bf16, position, state, params, dim: int, head_dim: int):
    """Snapshot payloads after the metadata scan, then validate all content."""
    sequences, lengths = _metadata(input_bf16, state, params, dim, head_dim)
    snapshots = tuple(
        _snapshot(values, name, expected, length)
        for (values, name, expected, _), length in zip(sequences, lengths)
    )
    encoded = tuple(
        _encoded(snapshot, width)
        for snapshot, (_, _, _, width) in zip(snapshots, sequences)
    )
    inputs, wkv, wgate, norm, pending_kv, pending_score = encoded

    _require_finite_bf16(inputs, "input")
    _require_finite_bf16(wkv, "wkv weight")
    _require_finite_bf16(wgate, "wgate weight")
    _require_finite_bf16(norm, "norm weight")
    _require_finite_fp32(pending_kv, "pending kv")
    _require_finite_fp32(pending_score, "pending score")
    if position % _RATIO == 0 and (
        any(pending_kv) or any(pending_score)
    ):
        raise ValueError("even-position pending rows must be positive zero")
    return inputs, wkv, wgate, norm, pending_kv, pending_score


def _project(inputs, weight, dim: int, head_dim: int, stage: str):
    """Project one widened token row with an independent ordered FP32 reduction."""
    output = []
    for channel in range(head_dim):
        offset = channel * dim
        output.append(_sum(
            (
                _multiply(
                    inputs[index] << 16,
                    weight[offset + index] << 16,
                    f"{stage} product",
                )
                for index in range(dim)
            ),
            f"{stage} prefix sum",
        ))
    return output


def _maximum(left: int, right: int) -> int:
    """Select the larger binary32 value, keeping slot 0 for equal values and zeros."""
    return left if _finite_fraction(left) >= _finite_fraction(right) else right


def _pool(pending_kv, pending_score, kv, score, head_dim: int, max_precision: int):
    """Pool the pending slot and current slot channel by channel."""
    pooled, norm_input = [], []
    for channel in range(head_dim):
        maximum = _maximum(pending_score[channel], score[channel])
        shifted = (
            _subtract(pending_score[channel], maximum, "score shifted"),
            _subtract(score[channel], maximum, "score shifted"),
        )
        exponentials = tuple(
            exp_bits(value, max_precision=max_precision) for value in shifted
        )
        denominator = _positive(
            _sum(exponentials, "softmax denominator"), "softmax denominator"
        )
        probabilities = tuple(
            _divide(value, denominator, "probability")
            for value in exponentials
        )
        total = _sum(
            (
                _multiply(pending_kv[channel], probabilities[0], "pooled product"),
                _multiply(kv[channel], probabilities[1], "pooled product"),
            ),
            "pooled prefix sum",
        )
        pooled.append(total)
        norm_input.append(fp32_bits_to_bf16(total))
    return pooled, norm_input


def _evaluate(input_bf16, position, state, params, *, dim, head_dim, observe, max_precision):
    """Run one Compressor step on the shared core for both entry points."""
    inputs, wkv, wgate, norm, pending_kv, pending_score = _inputs(
        input_bf16, position, state, params, dim, head_dim
    )
    kv = _project(inputs, wkv, dim, head_dim, "kv")
    score = _project(inputs, wgate, dim, head_dim, "score")

    if position % _RATIO == 0:
        next_state = CompressorState(position + 1, tuple(kv), tuple(score))
        output = CompressorOutput(next_state, None)
        if observe:
            return CompressorTrace(output, tuple(kv), tuple(score), None, None)
        return output

    pooled, norm_input = _pool(
        pending_kv, pending_score, kv, score, head_dim, max_precision
    )
    latent = rms_norm(norm_input, norm)
    next_state = CompressorState(
        position + 1, (0,) * head_dim, (0,) * head_dim
    )
    output = CompressorOutput(next_state, latent)
    if observe:
        return CompressorTrace(
            output, tuple(kv), tuple(score), tuple(pooled), tuple(norm_input)
        )
    return output


def _compressor_step(
    input_bf16: Sequence[int],
    position: int,
    state: CompressorState,
    params: CompressorParams,
    *,
    dim: int,
    head_dim: int,
    observe: bool = False,
    max_precision: int = _DEFAULT_MAX_PRECISION,
):
    """Run the shared core at private component dimensions for direct tests."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    dim, head_dim = _shape(dim, head_dim)
    max_precision = _validate_precision(max_precision, "max_precision")
    if not isinstance(state, CompressorState):
        raise TypeError("state must be a CompressorState")
    if not isinstance(params, CompressorParams):
        raise TypeError("params must be a CompressorParams")
    position = _position(position, state)
    return _evaluate(
        input_bf16,
        position,
        state,
        params,
        dim=dim,
        head_dim=head_dim,
        observe=observe,
        max_precision=max_precision,
    )


def compressor_step(
    input_bf16: Sequence[int],
    position: int,
    state: CompressorState,
    params: CompressorParams,
) -> CompressorOutput:
    """Advance one ratio-2 model-shaped Compressor step and return its latent when complete."""
    return _compressor_step(
        input_bf16,
        position,
        state,
        params,
        dim=_DIM,
        head_dim=_HEAD_DIM,
        observe=False,
    )


def trace_compressor_step(
    input_bf16: Sequence[int],
    position: int,
    state: CompressorState,
    params: CompressorParams,
) -> CompressorTrace:
    """Observe the contracted projection and pooling seams on the ordinary core."""
    return _compressor_step(
        input_bf16,
        position,
        state,
        params,
        dim=_DIM,
        head_dim=_HEAD_DIM,
        observe=True,
    )
