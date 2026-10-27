"""P0050: ratio-2 compressed main-KV and index-K row composition.

Both branches consume one immutable pre-RoPE latent. Existing projection,
RMSNorm, rotation and quantization cores retain their numerical boundaries;
only completed rows and their location are returned.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref._rope_math import _DEFAULT_MAX_PRECISION, _MODEL, _validate_precision
from ref.bf16_grouped_linear import Bf16GroupedMatrix, bf16_grouped_linear
from ref.fp4_act_quant import fp4_act_quant
from ref.mhc import rms_norm
from ref.rope import _factors, _rotate
from ref.router import _require_finite_bf16
from ref.shared_expert import _encoded, _sequence_metadata, _snapshot


_HEAD_DIM = 512
_INDEX_HEAD_DIM = 128
_ROPE_DIM = _MODEL["rope_dim"]
_CONTEXT = _MODEL["context_limit"]
_RATIO = 2


@dataclass(frozen=True)
class CompressedKvParams:
    wk_weight_bf16: Sequence[int]
    k_norm_weight_bf16: Sequence[int]


@dataclass(frozen=True)
class CompressedKvLocation:
    group_start_position: int
    cache_slot: int


@dataclass(frozen=True)
class CompressedKvOutput:
    location: CompressedKvLocation
    main_packed: tuple[int, ...]
    main_scales: tuple[int, ...]
    index_packed: tuple[int, ...]
    index_scales: tuple[int, ...]


@dataclass(frozen=True)
class CompressedKvTrace:
    output: CompressedKvOutput
    index_projected_bf16: tuple[int, ...]
    index_normalized_bf16: tuple[int, ...]
    index_rotated_bf16: tuple[int, ...]
    main_rotated_bf16: tuple[int, ...]


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _shape(head_dim, index_head_dim):
    head_dim = _integer(head_dim, "head_dim")
    index_head_dim = _integer(index_head_dim, "index_head_dim")
    if head_dim < _ROPE_DIM or head_dim % 16:
        raise ValueError("head_dim must preserve the rotary width and main-KV groups")
    if not _ROPE_DIM <= index_head_dim <= 1 << 24 or index_head_dim % 32:
        raise ValueError("index_head_dim must preserve rotary width, index groups and RMSNorm domain")
    return head_dim, index_head_dim


def _prepare(latent_bf16, position, params, head_dim, index_head_dim):
    if not isinstance(params, CompressedKvParams):
        raise TypeError("params must be CompressedKvParams")
    position = _integer(position, "position")
    if not 0 <= position < _CONTEXT or position % _RATIO != 1:
        raise ValueError("position must be a completed ratio-2 group's odd token in [0, C)")
    sequences = (
        (latent_bf16, "latent_bf16", head_dim),
        (params.wk_weight_bf16, "wk_weight_bf16", index_head_dim * head_dim),
        (params.k_norm_weight_bf16, "k_norm_weight_bf16", index_head_dim),
    )
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match its metadata")
    snapshots = tuple(
        _snapshot(values, name, expected, length)
        for (values, name, expected), length in zip(sequences, lengths)
    )
    encoded = tuple(_encoded(values, 16) for values in snapshots)
    for values, (_, name, _) in zip(encoded, sequences):
        _require_finite_bf16(values, name)
    return encoded


def _compressed_kv(latent_bf16, position, params, *, head_dim, index_head_dim,
                   observe=False, max_precision=_DEFAULT_MAX_PRECISION):
    """Run the public composition core at component-compatible private dimensions."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    head_dim, index_head_dim = _shape(head_dim, index_head_dim)
    max_precision = _validate_precision(max_precision, "max_precision")
    latent, wk, norm = _prepare(
        latent_bf16, position, params, head_dim, index_head_dim,
    )
    projected = bf16_grouped_linear(
        latent, Bf16GroupedMatrix(1, index_head_dim, head_dim, wk),
    )
    normalized = rms_norm(projected, norm)
    _require_finite_bf16(normalized, "normalized index K")
    group_start = position - 1
    _, _, cosines, sines = _factors(group_start, "yarn", max_precision)
    index_rotated, _ = _rotate(
        normalized, cosines, sines, heads=1, head_dim=index_head_dim,
        rope_dim=_ROPE_DIM, inverse=False,
    )
    _require_finite_bf16(index_rotated, "rotated index K")
    index_packed, index_scales = fp4_act_quant(index_rotated, "index_qk")
    main_rotated, _ = _rotate(
        latent, cosines, sines, heads=1, head_dim=head_dim,
        rope_dim=_ROPE_DIM, inverse=False,
    )
    main_packed, main_scales = fp4_act_quant(main_rotated, "main_kv")
    location = CompressedKvLocation(group_start, position // _RATIO)
    output = CompressedKvOutput(
        location, main_packed, main_scales, index_packed, index_scales,
    )
    if observe:
        return CompressedKvTrace(output, projected, normalized, index_rotated, main_rotated)
    return output


def compressed_kv(latent_bf16: Sequence[int], position: int,
                  params: CompressedKvParams) -> CompressedKvOutput:
    """Derive both fixed-model compressed rows from one completed latent group."""
    return _compressed_kv(
        latent_bf16, position, params,
        head_dim=_HEAD_DIM, index_head_dim=_INDEX_HEAD_DIM, observe=False,
    )


def trace_compressed_kv(latent_bf16: Sequence[int], position: int,
                        params: CompressedKvParams) -> CompressedKvTrace:
    """Observe the four BF16 seams from the ordinary composition core."""
    return _compressed_kv(
        latent_bf16, position, params,
        head_dim=_HEAD_DIM, index_head_dim=_INDEX_HEAD_DIM, observe=True,
    )
