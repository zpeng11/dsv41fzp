"""P0038: single-token FP8 matrix projection under docs/COMPUTE.md §9.

The reference composes one public activation quantization with the public FP8
grouped dot for each row. Metadata, immutable snapshots, and all content checks
complete before any numeric work; no host floating point is used.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.act_quant import act_quant
from ref.fp8_compute import fp8_grouped_dot
from ref.shared_expert import (
    FP8Matrix,
    _dimension,
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


@dataclass(frozen=True)
class Fp8LinearTrace:
    input_codes: tuple[int, ...]
    input_scales: tuple[int, ...]
    output_bf16: tuple[int, ...]


def _matrix_metadata(matrix, name: str):
    """Validate only the descriptor type and dimensions, leaving sequence checks to the caller."""
    if not isinstance(matrix, FP8Matrix):
        raise TypeError(f"{name} must be an FP8Matrix instance")
    n, k = _dimension(matrix.n), _dimension(matrix.k)
    return (n, k), (
        (matrix.w_codes, f"{name}.w_codes", n * k),
        (matrix.scale_b, f"{name}.scale_b", (n // 32) * (k // 32)),
    )


def _matrix_snapshot(n: int, k: int, codes, scales) -> FP8Matrix:
    """Encode validated immutable weight snapshots and return a frozen descriptor."""
    w_codes = _encoded(codes, 8)
    scale_b = _encoded(scales, 8)
    if len(w_codes) != n * k or len(scale_b) != (n // 32) * (k // 32):
        raise ValueError("matrix snapshot length does not match its dimensions")
    if any(code in (0x7F, 0xFF) for code in w_codes):
        raise ValueError("NaN weight codes are not accepted")
    if 0xFF in scale_b:
        raise ValueError("NaN weight scale codes are not accepted")
    return FP8Matrix(n, k, w_codes, scale_b)


def _inputs(input_bf16, matrix) -> tuple[tuple[int, ...], FP8Matrix]:
    (n, k), sequences = _matrix_metadata(matrix, "matrix")
    _sequence_metadata(input_bf16, "input_bf16")
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    input_length = len(input_bf16)
    if input_length != k:
        raise ValueError("input_bf16 length does not match K")
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match its matrix metadata")

    snapshots = (
        _snapshot(input_bf16, "input_bf16", k, input_length),
        _snapshot(sequences[0][0], sequences[0][1], sequences[0][2], lengths[0]),
        _snapshot(sequences[1][0], sequences[1][1], sequences[1][2], lengths[1]),
    )
    inputs = _encoded(snapshots[0], 16)
    _require_finite_bf16(inputs, "input")
    return inputs, _matrix_snapshot(n, k, snapshots[1], snapshots[2])


def _evaluate(input_bf16, matrix, *, observe: bool):
    inputs, matrix = _inputs(input_bf16, matrix)
    input_codes, input_scales = act_quant(inputs)
    scale_stride = matrix.k // 32
    output = []
    for row in range(matrix.n):
        weight_offset = row * matrix.k
        scale_offset = (row // 32) * scale_stride
        output.append(fp8_grouped_dot(
            input_codes,
            matrix.w_codes[weight_offset:weight_offset + matrix.k],
            input_scales,
            matrix.scale_b[scale_offset:scale_offset + scale_stride],
            output="bf16",
        ))
    output = tuple(output)
    if observe:
        return Fp8LinearTrace(input_codes, input_scales, output)
    return output


def fp8_linear(input_bf16: Sequence[int], matrix: FP8Matrix) -> tuple[int, ...]:
    """Evaluate one FP8 matrix projection and return N BF16 raw bit patterns."""
    return _evaluate(input_bf16, matrix, observe=False)


def trace_fp8_linear(input_bf16: Sequence[int], matrix: FP8Matrix) -> Fp8LinearTrace:
    """Observe the same projection core and the quantization it consumed."""
    return _evaluate(input_bf16, matrix, observe=True)
