"""P0045: single-token layer.1 Engram consumption under docs/ENGRAM.md.

The fixed public entry consumes one token's already-selected Engram rows. All
cross-component metadata is checked before any payload is read; every external
sequence is then snapshotted and completely validated before row dequantization,
the FP8 matrix projection, or the gated residual update. The ordinary and
observing entries share one numerical core, and observation retains only the
contracted seam values from that same execution.
"""

import ctypes
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction

from ref._sparse_attention_math import scale_bits as _scale_bits
from ref.dequant import Tensor, dequantize_engram
from ref.expert import _fraction_to_fp32_bits
from ref.formats import fp32_bits_to_bf16
from ref.fp8_linear import (
    FP8Matrix,
    _matrix_metadata,
    _matrix_snapshot,
    fp8_linear,
)
from ref.mhc import (
    _NORM_EPSILON_BITS,
    _STATISTIC_LIMIT,
    _add,
    _divide,
    _integer_bits,
    _multiply,
    _rsqrt_fp32_bits,
    _sigmoid_fp32_bits,
    _sum,
)
from ref.router import _require_finite_bf16, _sqrt_fp32_bits
from ref.shared_expert import (
    _encoded,
    _sequence_metadata,
    _snapshot,
)


_SIGN = 0x80000000
_CLAMP_BITS = _fraction_to_fp32_bits(Fraction(1, 10 ** 6))


class _Fenv(ctypes.Structure):
    _fields_ = [
        ("control", ctypes.c_ushort), ("reserved1", ctypes.c_ushort),
        ("status", ctypes.c_ushort), ("reserved2", ctypes.c_ushort),
        ("tags", ctypes.c_ushort), ("reserved3", ctypes.c_ushort),
        ("eip", ctypes.c_uint), ("cs", ctypes.c_ushort),
        ("opcode", ctypes.c_ushort), ("data", ctypes.c_uint),
        ("selector", ctypes.c_ushort), ("reserved4", ctypes.c_ushort),
        ("mxcsr", ctypes.c_uint),
    ]


if ctypes.sizeof(_Fenv) != 32 or _Fenv.mxcsr.offset != 28:
    raise RuntimeError("the ENV-A fenv_t layout is required")


_FENV_LIBRARY = ctypes.CDLL("libm.so.6")
_FENV_LIBRARY.fegetenv.argtypes = (ctypes.POINTER(_Fenv),)
_FENV_LIBRARY.fegetenv.restype = ctypes.c_int
_FENV_LIBRARY.fesetenv.argtypes = (ctypes.POINTER(_Fenv),)
_FENV_LIBRARY.fesetenv.restype = ctypes.c_int


# Row dequantization carries subnormal FP32 products through the reused
# component; mask caller DAZ/FTZ for that call and merge the resulting flags.
@contextmanager
def _plain_denormals():
    saved = _Fenv()
    if _FENV_LIBRARY.fegetenv(ctypes.byref(saved)):
        raise RuntimeError("failed to save the floating-point environment")
    masked = _Fenv.from_buffer_copy(bytes(saved))
    masked.mxcsr &= ~0x8040
    if _FENV_LIBRARY.fesetenv(ctypes.byref(masked)):
        raise RuntimeError("failed to mask DAZ/FTZ")
    try:
        yield
    finally:
        current = _Fenv()
        read = _FENV_LIBRARY.fegetenv(ctypes.byref(current))
        if not read:
            saved.status |= current.status & 0x3F
            saved.mxcsr |= current.mxcsr & 0x3F
        restored = _FENV_LIBRARY.fesetenv(ctypes.byref(saved))
        if read or restored:
            raise RuntimeError("failed to restore the floating-point environment")


@dataclass(frozen=True)
class _Shape:
    """Private model-like dimensions used to exercise the shared core."""

    h: int
    d: int
    c: int
    j: int
    t: int


# Fixed layer.1 dimensions follow docs/MODEL.md §1 and §2.6.
_MODEL = _Shape(4, 5120, 24, 256, 384_006_168)


@dataclass(frozen=True)
class EngramRows:
    """Caller-selected table rows in their given column order."""

    hash_ids: Sequence[int]
    w_codes: Sequence[int]
    scales: Sequence[int]


@dataclass(frozen=True)
class EngramParams:
    """All external material of one Engram consumption call."""

    rows: EngramRows
    wkv: FP8Matrix
    q_weight_bf16: Sequence[int]
    k_weight_bf16: Sequence[int]


@dataclass(frozen=True)
class EngramTrace:
    """Contracted seam values from the same execution as ``engram_consume``."""

    output_bf16: tuple[int, ...]
    rows_bf16: tuple[int, ...]
    kv_bf16: tuple[int, ...]
    h_mean_bits: tuple[int, ...]
    h_denominator_bits: tuple[int, ...]
    h_inverse_bits: tuple[int, ...]
    key_mean_bits: tuple[int, ...]
    key_denominator_bits: tuple[int, ...]
    key_inverse_bits: tuple[int, ...]
    rstd_bits: tuple[int, ...]
    dot_accumulator_bits: tuple[int, ...]
    dot_rstd_bits: tuple[int, ...]
    dot_bits: tuple[int, ...]
    sqrt_bits: tuple[int, ...]
    gate_bits: tuple[int, ...]
    merged_bits: tuple[int, ...]


def _shape(shape):
    if not isinstance(shape, _Shape):
        raise TypeError("shape must be a private Engram shape")
    for name in ("h", "d", "c", "j", "t"):
        value = getattr(shape, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if shape.d > _STATISTIC_LIMIT:
        raise ValueError("D must be at most 2**24")
    if shape.d % 32 or shape.j % 32:
        raise ValueError("D and J must be positive multiples of 32")
    return shape


def _hash_ids(ids: tuple[int, ...], limit: int) -> tuple[int, ...]:
    for row in ids:
        if not isinstance(row, int) or isinstance(row, bool):
            raise TypeError("hash_ids must contain non-bool integers")
        if not 0 <= row < limit:
            raise ValueError("hash id is outside the Engram table")
    return ids


def _prepare(residual_bf16, params, *, shape):
    """Check all metadata, then snapshot and validate every external payload."""
    shape = _shape(shape)
    if not isinstance(params, EngramParams):
        raise TypeError("params must be an EngramParams")
    if not isinstance(params.rows, EngramRows):
        raise TypeError("params.rows must be an EngramRows")

    hidden = shape.h * shape.d
    key_length = shape.c * shape.j
    scale_length = shape.c * (shape.j // 32)
    expected_shape = ((shape.h + 1) * shape.d, key_length)
    matrix_shape, matrix_sequences = _matrix_metadata(params.wkv, "params.wkv")
    if matrix_shape != expected_shape:
        raise ValueError("wkv must have shape [(H+1)*D, C*J]")

    rows = params.rows
    sequences = (
        (residual_bf16, "residual_bf16", hidden),
        (rows.hash_ids, "rows.hash_ids", shape.c),
        (rows.w_codes, "rows.w_codes", key_length),
        (rows.scales, "rows.scales", scale_length),
        (params.q_weight_bf16, "q_weight_bf16", hidden),
        (params.k_weight_bf16, "k_weight_bf16", hidden),
    ) + tuple(matrix_sequences)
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
    residual = _encoded(snapshots[0], 16)
    hash_ids = _hash_ids(snapshots[1], shape.t)
    w_codes = _encoded(snapshots[2], 8)
    scales = _encoded(snapshots[3], 8)
    q_weight = _encoded(snapshots[4], 16)
    k_weight = _encoded(snapshots[5], 16)
    if any(code in (0x7F, 0xFF) for code in w_codes):
        raise ValueError("NaN Engram row codes are not accepted")
    if 0xFF in scales:
        raise ValueError("NaN Engram scale codes are not accepted")
    wkv = _matrix_snapshot(
        expected_shape[0], expected_shape[1], snapshots[6], snapshots[7]
    )

    for values, name in (
        (residual, "residual_bf16"),
        (q_weight, "q_weight_bf16"),
        (k_weight, "k_weight_bf16"),
    ):
        _require_finite_bf16(values, name)
    return shape, hash_ids, w_codes, scales, wkv, residual, q_weight, k_weight


def _rows_bf16(shape, w_codes, scales):
    with _plain_denormals():
        values = dequantize_engram(
            Tensor(w_codes, (shape.c, shape.j)),
            Tensor(scales, (shape.c, shape.j // 32)),
            output="bf16",
        ).data
    _require_finite_bf16(values, "rows_bf16")
    return values


def _evaluate(residual_bf16, params, *, shape, observe: bool):
    """Consume one token through the shared core; private shapes direct tests."""
    shape, _, w_codes, scales, wkv, residual, q_weight, k_weight = _prepare(
        residual_bf16, params, shape=shape
    )
    rows = _rows_bf16(shape, w_codes, scales)
    kv = fp8_linear(rows, wkv)
    _require_finite_bf16(kv, "kv_bf16")

    hidden = shape.h * shape.d
    inverse_scale = _scale_bits(shape.d)
    key = kv[:hidden]
    value = kv[hidden:]

    h_mean_bits, h_denominator_bits, h_inverse_bits = [], [], []
    key_mean_bits, key_denominator_bits, key_inverse_bits = [], [], []
    rstd_bits, dot_accumulator_bits, dot_rstd_bits, dot_bits = [], [], [], []
    sqrt_bits, gate_bits, merged_bits = [], [], []

    for copy in range(shape.h):
        offset = copy * shape.d
        h_row = residual[offset:offset + shape.d]
        key_row = key[offset:offset + shape.d]
        q_row = q_weight[offset:offset + shape.d]
        k_row = k_weight[offset:offset + shape.d]

        h_mean = _divide(
            _sum(
                (_multiply(value << 16, value << 16, "squared residual") for value in h_row),
                "squared-residual prefix sum",
            ),
            _integer_bits(shape.d),
            "residual mean",
        )
        h_denominator = _add(h_mean, _NORM_EPSILON_BITS, "residual denominator")
        h_inverse = _rsqrt_fp32_bits(h_denominator)

        key_mean = _divide(
            _sum(
                (_multiply(value << 16, value << 16, "squared key") for value in key_row),
                "squared-key prefix sum",
            ),
            _integer_bits(shape.d),
            "key mean",
        )
        key_denominator = _add(key_mean, _NORM_EPSILON_BITS, "key denominator")
        key_inverse = _rsqrt_fp32_bits(key_denominator)

        rstd = _multiply(h_inverse, key_inverse, "rstd")
        accumulator = _sum(
            (
                _multiply(
                    _multiply(
                        h_row[index] << 16,
                        _multiply(q_row[index] << 16, k_row[index] << 16, "qk product"),
                        "gated query product",
                    ),
                    key_row[index] << 16,
                    "dot product",
                )
                for index in range(shape.d)
            ),
            "dot prefix sum",
        )
        dot_rstd = _multiply(accumulator, rstd, "dot rstd product")
        dot = _multiply(dot_rstd, inverse_scale, "scaled dot")

        magnitude = dot & 0x7FFFFFFF
        clamped = magnitude if magnitude > _CLAMP_BITS else _CLAMP_BITS
        root = _sqrt_fp32_bits(clamped)
        gate = _sigmoid_fp32_bits(root | (dot & _SIGN))

        h_mean_bits.append(h_mean)
        h_denominator_bits.append(h_denominator)
        h_inverse_bits.append(h_inverse)
        key_mean_bits.append(key_mean)
        key_denominator_bits.append(key_denominator)
        key_inverse_bits.append(key_inverse)
        rstd_bits.append(rstd)
        dot_accumulator_bits.append(accumulator)
        dot_rstd_bits.append(dot_rstd)
        dot_bits.append(dot)
        sqrt_bits.append(root)
        gate_bits.append(gate)
        for index in range(shape.d):
            merged_bits.append(_add(
                h_row[index] << 16,
                _multiply(gate, value[index] << 16, "gated value"),
                "merged value",
            ))

    output = tuple(fp32_bits_to_bf16(value) for value in merged_bits)
    if not observe:
        return output
    return EngramTrace(
        output,
        tuple(rows),
        tuple(kv),
        tuple(h_mean_bits),
        tuple(h_denominator_bits),
        tuple(h_inverse_bits),
        tuple(key_mean_bits),
        tuple(key_denominator_bits),
        tuple(key_inverse_bits),
        tuple(rstd_bits),
        tuple(dot_accumulator_bits),
        tuple(dot_rstd_bits),
        tuple(dot_bits),
        tuple(sqrt_bits),
        tuple(gate_bits),
        tuple(merged_bits),
    )


def engram_consume(
    residual_bf16: Sequence[int], params: EngramParams
) -> tuple[int, ...]:
    """Return the fixed layer.1 H*D BF16 residual after Engram consumption."""
    return _evaluate(residual_bf16, params, shape=_MODEL, observe=False)


def trace_engram_consume(
    residual_bf16: Sequence[int], params: EngramParams
) -> EngramTrace:
    """Observe the contracted seams on the ordinary consumption core."""
    return _evaluate(residual_bf16, params, shape=_MODEL, observe=True)
