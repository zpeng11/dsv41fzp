"""P0039: integer-only BF16 grouped single-vector linear reference."""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.expert import _multiply_fp32_bits
from ref.formats import _unsigned, fp32_bits_to_bf16
from ref.fp8_compute import _add_bits


_INF = 0x7F800000


@dataclass(frozen=True)
class Bf16GroupedMatrix:
    """G groups of row-major N-by-K finite BF16 weights."""

    g: int
    n: int
    k: int
    weight_bf16: Sequence[int]


@dataclass(frozen=True)
class Bf16GroupedLinearTrace:
    """BF16 outputs and FP32 row accumulators from one grouped evaluation."""

    output_bf16: tuple[int, ...]
    accumulator_bits: tuple[int, ...]


def _dimension(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _sequence_metadata(values, name: str) -> None:
    if not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a one-dimensional encoded sequence")
    if isinstance(values, memoryview) and values.ndim != 1:
        raise TypeError(f"{name} must be a one-dimensional encoded sequence")


def _matrix_metadata(matrix, name: str = "matrix"):
    """Validate descriptor metadata without reading its payload or length."""
    if not isinstance(matrix, Bf16GroupedMatrix):
        raise TypeError(f"{name} must be a Bf16GroupedMatrix instance")
    g = _dimension(matrix.g, f"{name}.g")
    n = _dimension(matrix.n, f"{name}.n")
    k = _dimension(matrix.k, f"{name}.k")
    payload_name = f"{name}.weight_bf16"
    _sequence_metadata(matrix.weight_bf16, payload_name)
    return (g, n, k), (matrix.weight_bf16, payload_name, g * n * k)


def _snapshot(values, name: str, expected_length: int, prechecked_length: int) -> tuple:
    snapshot = tuple(values)
    if len(snapshot) != prechecked_length or len(snapshot) != expected_length:
        raise ValueError(f"{name} length changed while taking its snapshot")
    return snapshot


def _validated_snapshot(snapshot: tuple, name: str) -> tuple[int, ...]:
    encoded = tuple(_unsigned(value, 16) for value in snapshot)
    if any((value & 0x7F80) == 0x7F80 for value in encoded):
        raise ValueError(f"{name} contains nonfinite BF16 values")
    return encoded


def _validate_matrix(matrix) -> Bf16GroupedMatrix:
    """Validate and immutably snapshot all grouped matrix material."""
    (g, n, k), (values, name, expected_length) = _matrix_metadata(matrix)
    actual_length = len(values)
    if actual_length != expected_length:
        raise ValueError(f"{name} length does not match G*N*K")
    snapshot = _snapshot(values, name, expected_length, actual_length)
    return Bf16GroupedMatrix(g, n, k, _validated_snapshot(snapshot, name))


def _validated_input(input_bf16, expected_length: int) -> tuple[int, ...]:
    """Validate and immutably snapshot one finite BF16 input vector."""
    _sequence_metadata(input_bf16, "input_bf16")
    actual_length = len(input_bf16)
    if actual_length != expected_length:
        raise ValueError("input_bf16 length does not match G*K")
    snapshot = _snapshot(
        input_bf16, "input_bf16", expected_length, actual_length
    )
    return _validated_snapshot(snapshot, "input_bf16")


def _prepare(input_bf16, matrix):
    """Complete all metadata and length checks before reading either payload."""
    (g, n, k), (weights, weight_name, weight_length) = _matrix_metadata(matrix)
    _sequence_metadata(input_bf16, "input_bf16")
    input_length = len(input_bf16)
    actual_weight_length = len(weights)
    if input_length != g * k:
        raise ValueError("input_bf16 length does not match G*K")
    if actual_weight_length != weight_length:
        raise ValueError(f"{weight_name} length does not match G*N*K")
    matrix_snapshot = _validate_matrix(matrix)
    input_snapshot = _validated_input(input_bf16, g * k)
    return input_snapshot, matrix_snapshot


def _evaluate(
    input_snapshot: tuple[int, ...],
    matrix_snapshot: Bf16GroupedMatrix,
) -> Bf16GroupedLinearTrace:
    """Evaluate already-validated immutable material on one shared core."""
    accumulators = []
    for group in range(matrix_snapshot.g):
        input_offset = group * matrix_snapshot.k
        for row in range(matrix_snapshot.n):
            weight_offset = (group * matrix_snapshot.n + row) * matrix_snapshot.k
            accumulator = 0
            for column in range(matrix_snapshot.k):
                product = _multiply_fp32_bits(
                    input_snapshot[input_offset + column] << 16,
                    matrix_snapshot.weight_bf16[weight_offset + column] << 16,
                )
                if (product & 0x7FFFFFFF) >= _INF:
                    raise ValueError("nonfinite grouped-linear product")
                accumulator = _add_bits(accumulator, product)
                if (accumulator & 0x7FFFFFFF) >= _INF:
                    raise ValueError("nonfinite grouped-linear accumulator")
            accumulators.append(accumulator)
    accumulator_bits = tuple(accumulators)
    output_bf16 = tuple(fp32_bits_to_bf16(value) for value in accumulator_bits)
    return Bf16GroupedLinearTrace(output_bf16, accumulator_bits)


def bf16_grouped_linear(
    input_bf16: Sequence[int], matrix: Bf16GroupedMatrix,
) -> tuple[int, ...]:
    """Return G*N BF16 row results in group-major, row-major order."""
    return _evaluate(*_prepare(input_bf16, matrix)).output_bf16


def trace_bf16_grouped_linear(
    input_bf16: Sequence[int], matrix: Bf16GroupedMatrix,
) -> Bf16GroupedLinearTrace:
    """Return the output and same-execution FP32 row accumulators."""
    return _evaluate(*_prepare(input_bf16, matrix))
