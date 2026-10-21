"""P0039: fixed-model single-token attention output projection.

The composition snapshots and validates both weight stages before numerical work,
then feeds the actual BF16 grouped result through the established FP8 matrix
projection.  Public entries expose only the complete model shape; ``_evaluate``
accepts private shapes for directed tests of the same composition core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.bf16_grouped_linear import (
    Bf16GroupedMatrix,
    _evaluate as _evaluate_grouped,
    _matrix_metadata as _grouped_matrix_metadata,
    _validate_matrix,
    _validated_input,
)
from ref.fp8_linear import (
    FP8Matrix,
    _matrix_metadata as _fp8_matrix_metadata,
    _matrix_snapshot,
    fp8_linear,
    trace_fp8_linear,
)
from ref.shared_expert import _sequence_metadata, _snapshot


# A, L, G, R, D from docs/MODEL.md; K=A*L/G and M=G*R are derived.
_MODEL_SHAPE = (64, 512, 8, 1024, 5120)


@dataclass(frozen=True)
class AttentionOutputProjectionTrace:
    output_bf16: tuple[int, ...]
    wo_a_accumulator_bits: tuple[int, ...]
    wo_a_bf16: tuple[int, ...]
    wo_b_codes: tuple[int, ...]
    wo_b_scales: tuple[int, ...]


def _shape(shape) -> tuple[int, int, int, int, int, int, int]:
    """Validate a private model-like shape and derive K and M."""
    try:
        values = tuple(shape)
    except TypeError as error:
        raise TypeError("shape must be a five-dimensional sequence") from error
    if len(values) != 5:
        raise ValueError("shape must contain A, L, G, R and D")
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("shape dimensions must be integers")
        if value <= 0:
            raise ValueError("shape dimensions must be positive")
    heads, head_dim, groups, rank, hidden = values
    total = heads * head_dim
    if total % groups:
        raise ValueError("A*L must be divisible by G")
    group_width = total // groups
    middle = groups * rank
    if hidden % 32 or middle % 32:
        raise ValueError("D and G*R must be multiples of 32")
    return heads, head_dim, groups, rank, hidden, group_width, middle


def _prepare(input_bf16, wo_a, wo_b, *, shape):
    """Complete union metadata checks before snapshotting either stage."""
    _, _, groups, rank, hidden, group_width, middle = _shape(shape)
    grouped_shape, grouped_sequences = _grouped_matrix_metadata(wo_a, "wo_a")
    fp8_shape, fp8_sequences = _fp8_matrix_metadata(wo_b, "wo_b")
    if grouped_shape != (groups, rank, group_width):
        raise ValueError("expected wo_a [G,R,K]")
    if fp8_shape != (hidden, middle):
        raise ValueError("expected wo_b [D,G*R]")

    sequences = ((input_bf16, "input_bf16", groups * group_width), grouped_sequences)
    sequences += tuple(fp8_sequences)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match projection metadata")

    # The component helpers take their own immutable snapshots and perform all
    # content checks.  They are reached only after the complete metadata union.
    inputs = _validated_input(input_bf16, groups * group_width)
    grouped = _validate_matrix(wo_a)
    code_values, code_name, code_expected = fp8_sequences[0]
    scale_values, scale_name, scale_expected = fp8_sequences[1]
    codes = _snapshot(code_values, code_name, code_expected, lengths[2])
    scales = _snapshot(scale_values, scale_name, scale_expected, lengths[3])
    fp8 = _matrix_snapshot(hidden, middle, codes, scales)
    return inputs, grouped, fp8


def _evaluate(input_bf16, wo_a, wo_b, *, observe: bool, shape):
    """Run the shared composition core; private shapes support directed probes."""
    inputs, grouped, fp8 = _prepare(input_bf16, wo_a, wo_b, shape=shape)
    first = _evaluate_grouped(inputs, grouped)
    if observe:
        second = trace_fp8_linear(first.output_bf16, fp8)
        return AttentionOutputProjectionTrace(
            second.output_bf16,
            first.accumulator_bits,
            first.output_bf16,
            second.input_codes,
            second.input_scales,
        )
    return fp8_linear(first.output_bf16, fp8)


def attention_output_projection(
    input_bf16: Sequence[int], wo_a: Bf16GroupedMatrix, wo_b: FP8Matrix,
) -> tuple[int, ...]:
    """Return the fixed model's complete single-token output projection."""
    return _evaluate(input_bf16, wo_a, wo_b, observe=False, shape=_MODEL_SHAPE)


def trace_attention_output_projection(
    input_bf16: Sequence[int], wo_a: Bf16GroupedMatrix, wo_b: FP8Matrix,
) -> AttentionOutputProjectionTrace:
    """Observe actual grouped, BF16 and FP8 quantization boundaries."""
    return _evaluate(input_bf16, wo_a, wo_b, observe=True, shape=_MODEL_SHAPE)
