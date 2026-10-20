"""P0038: single-token pre-RoPE Q and shared-KV projection under docs/ATTENTION_PROJECTION.md.

All external metadata and payloads are validated and snapshotted before numerical
work. The ordinary and observing entries share the same component boundaries;
neither branch is returned until both branches have completed.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref.fp8_linear import (
    FP8Matrix,
    _matrix_metadata,
    _matrix_snapshot,
    fp8_linear,
    trace_fp8_linear,
)
from ref.mhc import _STATISTIC_LIMIT, rms_norm
from ref.shared_expert import (
    _dimension,
    _encoded,
    _require_finite_bf16,
    _sequence_metadata,
    _snapshot,
)


# Fixed public dimensions follow docs/MODEL.md §1.
_MODEL_SHAPE = (5120, 1280, 64, 512)


@dataclass(frozen=True)
class AttentionProjectionOutput:
    q_bf16: tuple[int, ...]
    kv_bf16: tuple[int, ...]


@dataclass(frozen=True)
class AttentionProjectionTrace:
    output: AttentionProjectionOutput
    q_a_codes: tuple[int, ...]
    q_a_scales: tuple[int, ...]
    q_a_bf16: tuple[int, ...]
    qr_bf16: tuple[int, ...]
    q_b_codes: tuple[int, ...]
    q_b_scales: tuple[int, ...]
    kv_codes: tuple[int, ...]
    kv_scales: tuple[int, ...]
    kv_projected_bf16: tuple[int, ...]


def _prepare(input_bf16, wq_a, q_norm_weight_bf16, wq_b, wkv,
             kv_norm_weight_bf16, *, shape):
    """Validate the whole parameter union before snapshotting or evaluating it."""
    d, r, heads, head_dim = shape
    d, r, head_dim = (_dimension(value) for value in (d, r, head_dim))
    if not isinstance(heads, int) or isinstance(heads, bool):
        raise TypeError("head count must be an integer")
    if heads <= 0:
        raise ValueError("head count must be positive")
    if r > _STATISTIC_LIMIT or head_dim > _STATISTIC_LIMIT:
        raise ValueError("normalization lengths must be at most 2**24")

    metadata = tuple(
        _matrix_metadata(matrix, name)
        for matrix, name in ((wq_a, "wq_a"), (wq_b, "wq_b"), (wkv, "wkv"))
    )
    expected_shapes = ((r, d), (heads * head_dim, r), (head_dim, d))
    if tuple(item[0] for item in metadata) != expected_shapes:
        raise ValueError("expected wq_a [R,D], wq_b [A*L,R] and wkv [L,D]")

    sequences = (
        (input_bf16, "input_bf16", d),
        (q_norm_weight_bf16, "q_norm_weight_bf16", r),
        (kv_norm_weight_bf16, "kv_norm_weight_bf16", head_dim),
    ) + tuple(sequence for _, entries in metadata for sequence in entries)
    for values, name, _ in sequences:
        _sequence_metadata(values, name)
    lengths = tuple(len(values) for values, _, _ in sequences)
    for length, (_, name, expected) in zip(lengths, sequences):
        if length != expected:
            raise ValueError(f"{name} length does not match projection metadata")
    snapshots = tuple(
        _snapshot(values, name, expected, length)
        for (values, name, expected), length in zip(sequences, lengths)
    )

    inputs, q_weight, kv_weight = tuple(_encoded(value, 16) for value in snapshots[:3])
    for values, name in ((inputs, "input"), (q_weight, "q norm weight"),
                         (kv_weight, "kv norm weight")):
        _require_finite_bf16(values, name)
    matrices = tuple(
        _matrix_snapshot(n, k, snapshots[3 + 2 * index], snapshots[4 + 2 * index])
        for index, (n, k) in enumerate(expected_shapes)
    )
    return inputs, matrices[0], q_weight, matrices[1], matrices[2], kv_weight


def _evaluate(input_bf16, wq_a, q_norm_weight_bf16, wq_b, wkv,
              kv_norm_weight_bf16, *, observe: bool, shape):
    """Run one composition core; private shapes support small numerical probes."""
    inputs, wq_a, q_weight, wq_b, wkv, kv_weight = _prepare(
        input_bf16, wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16,
        shape=shape,
    )
    linear = trace_fp8_linear if observe else fp8_linear
    q_a = linear(inputs, wq_a)
    q_a_bf16 = q_a.output_bf16 if observe else q_a
    qr = rms_norm(q_a_bf16, q_weight)
    q = linear(qr, wq_b)
    projected = linear(inputs, wkv)
    projected_bf16 = projected.output_bf16 if observe else projected
    kv = rms_norm(projected_bf16, kv_weight)
    output = AttentionProjectionOutput(q.output_bf16 if observe else q, kv)
    if observe:
        return AttentionProjectionTrace(
            output, q_a.input_codes, q_a.input_scales, q_a_bf16, qr,
            q.input_codes, q.input_scales, projected.input_codes,
            projected.input_scales, projected_bf16,
        )
    return output


def attention_projection(
    input_bf16: Sequence[int], wq_a: FP8Matrix,
    q_norm_weight_bf16: Sequence[int], wq_b: FP8Matrix, wkv: FP8Matrix,
    kv_norm_weight_bf16: Sequence[int],
) -> AttentionProjectionOutput:
    """Return the fixed model's complete unrotated Q and shared latent KV."""
    return _evaluate(
        input_bf16, wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16,
        observe=False, shape=_MODEL_SHAPE,
    )


def trace_attention_projection(
    input_bf16: Sequence[int], wq_a: FP8Matrix,
    q_norm_weight_bf16: Sequence[int], wq_b: FP8Matrix, wkv: FP8Matrix,
    kv_norm_weight_bf16: Sequence[int],
) -> AttentionProjectionTrace:
    """Observe actual quantization, projection and normalization boundaries."""
    return _evaluate(
        input_bf16, wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16,
        observe=True, shape=_MODEL_SHAPE,
    )
