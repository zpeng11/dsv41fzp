"""P0040: fixed-model position-to-RoPE reference under docs/ATTENTION.md.

Public entries snapshot complete BF16 inputs before numerical work. Private
shapes reduce the number of rows for directed verification, not the frequency
profile or the model's rotary width.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _rope_math as arithmetic
from ref.formats import _unsigned, fp32_bits_to_bf16


# A, L, d and the context limit are model facts from docs/MODEL.md.
_MODEL_SHAPE = (64, 512, arithmetic._MODEL["rope_dim"])
_CONTEXT_LIMIT = arithmetic._MODEL["context_limit"]
_SIGN = 0x80000000


@dataclass(frozen=True)
class RopeTrace:
    output: tuple[int, ...] | tuple[tuple[int, ...], tuple[int, ...]]
    frequency_bits: tuple[int, ...]
    phase_bits: tuple[int, ...]
    cos_bits: tuple[int, ...]
    sin_bits: tuple[int, ...]
    rotated_bits: tuple[int, ...]


def _shape(shape):
    if not isinstance(shape, Sequence):
        raise TypeError("shape must be a sequence")
    dimensions = tuple(shape)
    if len(dimensions) != 3:
        raise ValueError("shape must contain heads, head_dim and rope_dim")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in dimensions):
        raise TypeError("shape dimensions must be integers")
    heads, head_dim, rope_dim = dimensions
    if heads <= 0 or head_dim < _MODEL_SHAPE[2] or rope_dim != _MODEL_SHAPE[2]:
        raise ValueError("shape must preserve the model rotary width")
    return dimensions


def _metadata(values, name):
    if not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a one-dimensional encoded sequence")
    if isinstance(values, memoryview) and values.ndim != 1:
        raise TypeError(f"{name} must be one-dimensional")


def _snapshot(values, expected, name):
    snapshot = tuple(values)
    if len(snapshot) != expected:
        raise ValueError(f"{name} changed length during snapshot")
    for value in snapshot:
        _unsigned(value, 16)
        if value & 0x7F80 == 0x7F80:
            raise ValueError(f"{name} contains nonfinite BF16 values")
    return snapshot


def _prepare(position, profile, q, kv, inverse, shape):
    """Check the complete metadata union before reading encoded payloads."""
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < _CONTEXT_LIMIT:
        raise ValueError("position is outside the model context")
    if not isinstance(profile, str):
        raise TypeError("profile must be a string")
    if profile not in ("base", "yarn"):
        raise ValueError("unknown RoPE profile")
    heads, head_dim, rope_dim = _shape(shape)
    if not isinstance(inverse, bool):
        raise TypeError("inverse must be a boolean")
    if inverse and kv is not None:
        raise ValueError("inverse rotation does not accept a KV input")
    inputs = ((q, heads * head_dim, "input" if inverse else "q"),)
    if not inverse:
        inputs += ((kv, head_dim, "kv"),)
    for values, _, name in inputs:
        _metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in inputs)
    for length, (_, expected, name) in zip(lengths, inputs):
        if length != expected:
            raise ValueError(f"{name} length does not match the model layout")
    snapshots = tuple(_snapshot(values, expected, name) for values, expected, name in inputs)
    return snapshots, (heads, head_dim, rope_dim)


def _factors(position, profile, max_precision):
    frequencies = arithmetic.frequency_bits(profile)
    position_bits = arithmetic.integer_bits(position)
    phases = tuple(arithmetic.multiply_bits(position_bits, value) for value in frequencies)
    pairs = tuple(arithmetic.sincos_bits(value, max_precision=max_precision) for value in phases)
    return frequencies, phases, tuple(pair[0] for pair in pairs), tuple(pair[1] for pair in pairs)


def _rotate(inputs, cosines, sines, *, heads, head_dim, rope_dim, inverse):
    output = list(inputs)
    rotated = []
    for head in range(heads):
        start = head * head_dim + head_dim - rope_dim
        for pair in range(rope_dim // 2):
            index = start + pair * 2
            a, b = inputs[index] << 16, inputs[index + 1] << 16
            cosine = cosines[pair]
            sine = sines[pair] ^ (_SIGN if inverse else 0)
            ac = arithmetic.multiply_bits(a, cosine)
            bt = arithmetic.multiply_bits(b, sine)
            at = arithmetic.multiply_bits(a, sine)
            bc = arithmetic.multiply_bits(b, cosine)
            real = arithmetic.add_bits(ac, bt ^ _SIGN)
            imaginary = arithmetic.add_bits(at, bc)
            rotated.extend((real, imaginary))
            output[index] = fp32_bits_to_bf16(real)
            output[index + 1] = fp32_bits_to_bf16(imaginary)
    return tuple(output), tuple(rotated)


def _evaluate(position, profile, q, kv=None, *, inverse=False, observe=False,
              shape=_MODEL_SHAPE, max_precision=12288):
    """One numerical core for ordinary and traced fixed-layout operations."""
    inputs, (heads, head_dim, rope_dim) = _prepare(position, profile, q, kv, inverse, shape)
    frequencies, phases, cosines, sines = _factors(position, profile, max_precision)
    output, rotated = _rotate(
        inputs[0], cosines, sines, heads=heads, head_dim=head_dim,
        rope_dim=rope_dim, inverse=inverse,
    )
    if not inverse:
        kv_output, kv_rotated = _rotate(
            inputs[1], cosines, sines, heads=1, head_dim=head_dim,
            rope_dim=rope_dim, inverse=False,
        )
        output = (output, kv_output)
        rotated += kv_rotated
    if observe:
        return RopeTrace(output, frequencies, phases, cosines, sines, rotated)
    return output


def rope_qkv(position: int, profile: str, q_bf16: Sequence[int],
             kv_bf16: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Rotate complete Q and shared KV with one position and model profile."""
    return _evaluate(position, profile, q_bf16, kv_bf16, shape=_MODEL_SHAPE)


def trace_rope_qkv(position: int, profile: str, q_bf16: Sequence[int],
                   kv_bf16: Sequence[int]) -> RopeTrace:
    """Observe actual factors and the pre-BF16 rotated tails of both outputs."""
    return _evaluate(position, profile, q_bf16, kv_bf16, observe=True, shape=_MODEL_SHAPE)


def rope_attention_inverse(position: int, profile: str,
                           input_bf16: Sequence[int]) -> tuple[int, ...]:
    """Apply the conjugate rotation to the complete attention output."""
    return _evaluate(position, profile, input_bf16, inverse=True, shape=_MODEL_SHAPE)


def trace_rope_attention_inverse(position: int, profile: str,
                                 input_bf16: Sequence[int]) -> RopeTrace:
    """Observe inverse rotation without changing its numerical execution core."""
    return _evaluate(position, profile, input_bf16, inverse=True, observe=True, shape=_MODEL_SHAPE)
