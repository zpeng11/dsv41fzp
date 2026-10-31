"""P0057: ratio-1 same-latent main-KV and index-K row production.

One projection/normalization supplies the unrotated latent. The accepted
index row is computed first from that latent, then the main row is rotated and
quantized from the same latent and the same certified factors. Ordinary and
trace entries differ only in what one execution returns.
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


_DIM = 5120
_HEAD_DIM = 512
_INDEX_HEAD_DIM = 128
_ROPE_DIM = _MODEL["rope_dim"]
_CONTEXT = _MODEL["context_limit"]
_STATISTIC_LIMIT = 1 << 24


@dataclass(frozen=True)
class Ratio1KvParams:
    wkv_weight_bf16: Sequence[int]
    norm_weight_bf16: Sequence[int]
    wk_weight_bf16: Sequence[int]
    k_norm_weight_bf16: Sequence[int]


@dataclass(frozen=True)
class Ratio1KvOutput:
    position: int
    main_packed: tuple[int, ...]
    main_scales: tuple[int, ...]
    index_packed: tuple[int, ...]
    index_scales: tuple[int, ...]


@dataclass(frozen=True)
class Ratio1KvTrace:
    output: Ratio1KvOutput
    latent_bf16: tuple[int, ...]
    main_rotated_bf16: tuple[int, ...]
    index_projected_bf16: tuple[int, ...]
    index_normalized_bf16: tuple[int, ...]
    index_rotated_bf16: tuple[int, ...]


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _shape(dim, head_dim, index_head_dim):
    dim = _integer(dim, "dim")
    head_dim = _integer(head_dim, "head_dim")
    index_head_dim = _integer(index_head_dim, "index_head_dim")
    if dim <= 0:
        raise ValueError("dim must be positive")
    if not _ROPE_DIM <= head_dim <= _STATISTIC_LIMIT or head_dim % 16:
        raise ValueError(
            "head_dim must preserve the rotary width, main groups and RMSNorm domain"
        )
    if not _ROPE_DIM <= index_head_dim <= _STATISTIC_LIMIT or index_head_dim % 32:
        raise ValueError(
            "index_head_dim must preserve the rotary width, index groups and "
            "RMSNorm domain"
        )
    return dim, head_dim, index_head_dim


def _prepare(x_bf16, position, params, dim, head_dim, index_head_dim):
    """Check the complete metadata union and snapshot every payload first."""
    if not isinstance(params, Ratio1KvParams):
        raise TypeError("params must be Ratio1KvParams")
    position = _integer(position, "position")
    if not 0 <= position < _CONTEXT:
        raise ValueError("position is outside the model context")
    sequences = (
        (x_bf16, "x_bf16", dim),
        (params.wkv_weight_bf16, "wkv_weight_bf16", head_dim * dim),
        (params.norm_weight_bf16, "norm_weight_bf16", head_dim),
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
    return position, encoded


def _ratio1_kv(x_bf16, position, params, *, dim, head_dim, index_head_dim,
               observe=False, max_precision=_DEFAULT_MAX_PRECISION):
    """Run the composition core at component-compatible private dimensions."""
    if not isinstance(observe, bool):
        raise TypeError("observe must be bool")
    dim, head_dim, index_head_dim = _shape(dim, head_dim, index_head_dim)
    max_precision = _validate_precision(max_precision, "max_precision")
    position, (x, wkv, norm, wk, k_norm) = _prepare(
        x_bf16, position, params, dim, head_dim, index_head_dim,
    )
    projected = bf16_grouped_linear(
        x, Bf16GroupedMatrix(1, head_dim, dim, wkv),
    )
    latent = rms_norm(projected, norm)
    index_projected = bf16_grouped_linear(
        latent, Bf16GroupedMatrix(1, index_head_dim, head_dim, wk),
    )
    index_normalized = rms_norm(index_projected, k_norm)
    _require_finite_bf16(index_normalized, "normalized index K")
    _, _, cosines, sines = _factors(position, "yarn", max_precision)
    index_rotated, _ = _rotate(
        index_normalized, cosines, sines, heads=1,
        head_dim=index_head_dim, rope_dim=_ROPE_DIM, inverse=False,
    )
    _require_finite_bf16(index_rotated, "rotated index K")
    index_packed, index_scales = fp4_act_quant(index_rotated, "index_qk")
    main_rotated, _ = _rotate(
        latent, cosines, sines, heads=1, head_dim=head_dim,
        rope_dim=_ROPE_DIM, inverse=False,
    )
    _require_finite_bf16(main_rotated, "rotated main KV")
    main_packed, main_scales = fp4_act_quant(main_rotated, "main_kv")
    output = Ratio1KvOutput(
        position, main_packed, main_scales, index_packed, index_scales,
    )
    if observe:
        return Ratio1KvTrace(
            output, latent, main_rotated, index_projected,
            index_normalized, index_rotated,
        )
    return output


def ratio1_kv(x_bf16: Sequence[int], position: int,
              params: Ratio1KvParams) -> Ratio1KvOutput:
    """Return both fixed-model rows from one same-source latent."""
    return _ratio1_kv(
        x_bf16, position, params,
        dim=_DIM, head_dim=_HEAD_DIM, index_head_dim=_INDEX_HEAD_DIM,
        observe=False,
    )


def trace_ratio1_kv(x_bf16: Sequence[int], position: int,
                    params: Ratio1KvParams) -> Ratio1KvTrace:
    """Observe the contracted BF16 seams from the ordinary execution core."""
    return _ratio1_kv(
        x_bf16, position, params,
        dim=_DIM, head_dim=_HEAD_DIM, index_head_dim=_INDEX_HEAD_DIM,
        observe=True,
    )
