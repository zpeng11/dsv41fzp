"""P0029: single-token FP8 shared-expert oracle under docs/EXPERT.md §7.

The oracle composes the public activation quantizer, FP8 grouped dot, and
unweighted SwiGLU bridge after snapshotting and validating every input. It
inherits EXPERT's environment boundary, including permitted Decimal sticky flags.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.act_quant import act_quant
from ref.expert import BridgeTrace, swiglu, trace_swiglu
from ref.formats import _unsigned
from ref.fp8_compute import fp8_grouped_dot


@dataclass(frozen=True)
class FP8Matrix:
    """Row-major E4M3FN weights with E8M0 scales laid out as [N/32, K/32]."""

    n: int
    k: int
    w_codes: Sequence[int]
    scale_b: Sequence[int]


@dataclass(frozen=True)
class SharedExpertTrace:
    input_codes: tuple[int, ...]
    input_scales: tuple[int, ...]
    gate_bf16: tuple[int, ...]
    up_bf16: tuple[int, ...]
    bridge: BridgeTrace
    hidden_codes: tuple[int, ...]
    hidden_scales: tuple[int, ...]
    output_bf16: tuple[int, ...]


def _dimension(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("matrix dimensions must be integers")
    if value <= 0 or value % 32:
        raise ValueError("matrix dimensions must be positive multiples of 32")
    return value


def _sequence_metadata(values, name: str) -> None:
    if not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a one-dimensional encoded sequence")
    if isinstance(values, memoryview) and values.ndim != 1:
        raise TypeError(f"{name} must be a one-dimensional encoded sequence")


def _metadata(input_bf16, w1, w2, w3):
    matrices = (w1, w2, w3)
    if not all(isinstance(matrix, FP8Matrix) for matrix in matrices):
        raise TypeError("weights must be FP8Matrix instances")

    dimensions = tuple((_dimension(matrix.n), _dimension(matrix.k)) for matrix in matrices)
    (h, d), (w2_n, w2_k), (w3_n, w3_k) = dimensions
    if (w3_n, w3_k) != (h, d) or (w2_n, w2_k) != (d, h):
        raise ValueError("expected w1/w3 H-by-D and w2 D-by-H")

    sequences = (
        (input_bf16, "input_bf16", d),
        (w1.w_codes, "w1.w_codes", h * d),
        (w1.scale_b, "w1.scale_b", (h // 32) * (d // 32)),
        (w2.w_codes, "w2.w_codes", d * h),
        (w2.scale_b, "w2.scale_b", (d // 32) * (h // 32)),
        (w3.w_codes, "w3.w_codes", h * d),
        (w3.scale_b, "w3.scale_b", (h // 32) * (d // 32)),
    )
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match its matrix metadata")
    return dimensions, sequences, lengths


def _snapshot(values, name: str, expected: int, prechecked: int) -> tuple:
    snapshot = tuple(values)
    if len(snapshot) != prechecked or len(snapshot) != expected:
        raise ValueError(f"{name} length changed while taking its snapshot")
    return snapshot


def _encoded(values: tuple, width: int) -> tuple[int, ...]:
    return tuple(_unsigned(value, width) for value in values)


def _require_finite_bf16(values: tuple[int, ...], name: str) -> None:
    if any((value & 0x7F80) == 0x7F80 for value in values):
        raise ValueError(f"{name} contains nonfinite BF16 values")


def _inputs(input_bf16, w1, w2, w3):
    dimensions, sequences, lengths = _metadata(input_bf16, w1, w2, w3)
    snapshots = tuple(
        _snapshot(values, name, expected, prechecked)
        for (values, name, expected), prechecked in zip(sequences, lengths)
    )

    inputs = _encoded(snapshots[0], 16)
    w1_codes = _encoded(snapshots[1], 8)
    w1_scales = _encoded(snapshots[2], 8)
    w2_codes = _encoded(snapshots[3], 8)
    w2_scales = _encoded(snapshots[4], 8)
    w3_codes = _encoded(snapshots[5], 8)
    w3_scales = _encoded(snapshots[6], 8)

    _require_finite_bf16(inputs, "input")
    if any(code in (0x7F, 0xFF) for codes in (w1_codes, w2_codes, w3_codes) for code in codes):
        raise ValueError("NaN weight codes are not accepted")
    if any(0xFF in scales for scales in (w1_scales, w2_scales, w3_scales)):
        raise ValueError("NaN weight scale codes are not accepted")

    (w1_n, w1_k), (w2_n, w2_k), (w3_n, w3_k) = dimensions
    return (
        inputs,
        FP8Matrix(w1_n, w1_k, w1_codes, w1_scales),
        FP8Matrix(w2_n, w2_k, w2_codes, w2_scales),
        FP8Matrix(w3_n, w3_k, w3_codes, w3_scales),
    )


def _linear(codes, scales, matrix: FP8Matrix) -> tuple[int, ...]:
    scale_stride = matrix.k // 32
    output = []
    for row in range(matrix.n):
        weight_offset = row * matrix.k
        scale_offset = (row // 32) * scale_stride
        output.append(fp8_grouped_dot(
            codes,
            matrix.w_codes[weight_offset:weight_offset + matrix.k],
            scales,
            matrix.scale_b[scale_offset:scale_offset + scale_stride],
            output="bf16",
        ))
    return tuple(output)


def _evaluate(input_bf16, w1, w2, w3, *, observe: bool):
    inputs, w1, w2, w3 = _inputs(input_bf16, w1, w2, w3)
    input_codes, input_scales = act_quant(inputs)
    gate = _linear(input_codes, input_scales, w1)
    up = _linear(input_codes, input_scales, w3)
    bridge = trace_swiglu(gate, up) if observe else swiglu(gate, up)
    hidden = bridge.bf16_bits if observe else bridge
    _require_finite_bf16(hidden, "bridge output")
    hidden_codes, hidden_scales = act_quant(hidden)
    output = _linear(hidden_codes, hidden_scales, w2)
    if observe:
        return SharedExpertTrace(
            input_codes, input_scales, gate, up, bridge,
            hidden_codes, hidden_scales, output,
        )
    return output


def shared_expert(
    input_bf16: Sequence[int], w1: FP8Matrix, w2: FP8Matrix, w3: FP8Matrix,
) -> tuple[int, ...]:
    """Evaluate one FP8 shared expert and return D BF16 raw bit patterns."""
    return _evaluate(input_bf16, w1, w2, w3, observe=False)


def trace_shared_expert(
    input_bf16: Sequence[int], w1: FP8Matrix, w2: FP8Matrix, w3: FP8Matrix,
) -> SharedExpertTrace:
    """Observe the same shared-expert core and its boundary tensors."""
    return _evaluate(input_bf16, w1, w2, w3, observe=True)
