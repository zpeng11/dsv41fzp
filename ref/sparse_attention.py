"""P0041 single-query sparse attention reference under docs/SPARSE_ATTENTION.md.

Only selected KV rows are snapshotted. The ordinary and observed entries share
one ordered numerical core; private shapes exist for directed verification.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import _rope_math as arithmetic
from ref import _sparse_attention_math as math
from ref.formats import _unsigned, fp32_bits_to_bf16


@dataclass(frozen=True)
class _Shape:
    heads: int
    head_dim: int
    kv_row_limit: int
    slot_limit: int


# Fixed dimensions and capacity bounds come from docs/MODEL.md §1, §2.4–§2.5.
_MODEL = _Shape(64, 512, 1_048_576 + 128, 128 + 512)
_BLOCK = 64
_SIGN = 0x80000000
_ONE = 0x3F800000
_MASK = 0xFF800000


@dataclass(frozen=True)
class SparseAttentionTrace:
    output_bf16: tuple[int, ...]
    score_bits: tuple[int, ...]
    exp_bits: tuple[int, ...]
    weight_bf16: tuple[int, ...]
    max_bits: tuple[int, ...]
    rescale_bits: tuple[int, ...]
    block_sum_bits: tuple[int, ...]
    running_sum_bits: tuple[int, ...]
    numerator_bits: tuple[int, ...]
    normalized_bits: tuple[int, ...]
    sink_exp_bits: tuple[int, ...]
    normalizer_bits: tuple[int, ...]


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _shape(shape):
    if not isinstance(shape, _Shape):
        raise TypeError("shape must be a private attention shape")
    for name in ("heads", "head_dim", "kv_row_limit", "slot_limit"):
        value = _integer(getattr(shape, name), name)
        if value < (1 if name in ("heads", "head_dim") else 0):
            raise ValueError(f"invalid {name}")
    return shape


def _metadata(values, name):
    if not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a one-dimensional encoded sequence")
    if isinstance(values, memoryview) and values.ndim != 1:
        raise TypeError(f"{name} must be one-dimensional")


def _snapshot(values, expected, name):
    snapshot = tuple(values)
    if len(snapshot) != expected:
        raise ValueError(f"{name} changed length during snapshot")
    return snapshot


def _finite_values(values, width, name):
    exponent_mask = 0x7F80 if width == 16 else 0x7F800000
    for value in values:
        _unsigned(value, width)
        if value & exponent_mask == exponent_mask:
            raise ValueError(f"{name} must contain only finite encodings")


def _prepare(q, kv, kv_rows, indices, sink, shape):
    """Validate all metadata and indices before gathering only the consumed rows."""
    shape = _shape(shape)
    kv_rows = _integer(kv_rows, "kv_rows")
    if not 0 <= kv_rows <= shape.kv_row_limit:
        raise ValueError("kv_rows is outside the model capacity")
    for values, name in ((q, "q"), (kv, "kv"), (indices, "indices"), (sink, "sink")):
        _metadata(values, name)
    slots = len(indices)
    if slots > shape.slot_limit:
        raise ValueError("indices exceed the model candidate capacity")
    for values, expected, name in (
        (q, shape.heads * shape.head_dim, "q"),
        (kv, kv_rows * shape.head_dim, "kv"),
        (sink, shape.heads, "sink"),
    ):
        if len(values) != expected:
            raise ValueError(f"{name} length does not match its declared layout")

    q = _snapshot(q, shape.heads * shape.head_dim, "q")
    sink = _snapshot(sink, shape.heads, "sink")
    indices = _snapshot(indices, slots, "indices")
    for index in indices:
        _integer(index, "index")
        if index < -1 or index >= kv_rows:
            raise ValueError("index must be -1 or name a declared KV row")
    _finite_values(q, 16, "q")
    _finite_values(sink, 32, "sink")

    selected = {}
    for index in indices:
        if index != -1 and index not in selected:
            offset = index * shape.head_dim
            row = tuple(kv[offset + channel] for channel in range(shape.head_dim))
            _finite_values(row, 16, "selected KV row")
            selected[index] = row
    if len(kv) != kv_rows * shape.head_dim:
        raise ValueError("kv changed length during snapshot")
    return q, selected, indices, sink, shape


def _order(bits):
    magnitude = bits & 0x7FFFFFFF
    return -magnitude if bits & _SIGN else magnitude


def _evaluate(q_bf16, kv_bf16, kv_rows, indices, sink_bits, *, shape=_MODEL,
              trace=False, max_precision=12288):
    """Evaluate every formal boundary once, retaining only the contracted trace."""
    q, selected, indices, sink, shape = _prepare(
        q_bf16, kv_bf16, kv_rows, indices, sink_bits, shape
    )
    if not isinstance(trace, bool):
        raise TypeError("trace must be boolean")
    _integer(max_precision, "max_precision")
    if max_precision not in (0, 192, 384, 768, 1536, 3072, 6144, 12288):
        raise ValueError("precision must be zero or 192 doubled through 12288")

    heads, width = shape.heads, shape.head_dim
    slots = len(indices)
    blocks = (slots + _BLOCK - 1) // _BLOCK
    scores = [_MASK] * (heads * slots)
    exponentials = [0] * (heads * slots)
    weights = [0] * (heads * slots)
    maxima = [math.INITIAL_MAX_BITS] * (heads * blocks)
    rescales = [_ONE] * (heads * blocks)
    block_sums = [0] * (heads * blocks)
    running_sums = [0] * (heads * blocks)
    numerator = [0] * (heads * width)
    normalized = [0] * (heads * width)
    sink_exp = [0] * heads
    normalizer = [0] * heads

    if selected:
        scale = math.scale_bits(width)
        current_max = [math.INITIAL_MAX_BITS] * heads
        current_sum = [0] * heads
        for block in range(blocks):
            begin = block * _BLOCK
            end = min(begin + _BLOCK, slots)
            for head in range(heads):
                q_offset = head * width
                slot_offset = head * slots
                history = head * blocks + block
                new_max = current_max[head]
                for slot in range(begin, end):
                    index = indices[slot]
                    if index == -1:
                        continue
                    row = selected[index]
                    dot = 0
                    for channel in range(width):
                        product = arithmetic.multiply_bits(
                            q[q_offset + channel] << 16, row[channel] << 16
                        )
                        dot = arithmetic.add_bits(dot, product)
                    score = arithmetic.multiply_bits(dot, scale)
                    scores[slot_offset + slot] = score
                    if _order(score) > _order(new_max):
                        new_max = score
                rho = math.exp_bits(
                    arithmetic.add_bits(current_max[head], new_max ^ _SIGN),
                    max_precision=max_precision,
                )
                total = 0
                for slot in range(begin, begin + _BLOCK):
                    weight = 0
                    if slot < slots and indices[slot] != -1:
                        weight = math.exp_bits(
                            arithmetic.add_bits(scores[slot_offset + slot], new_max ^ _SIGN),
                            max_precision=max_precision,
                        )
                        exponentials[slot_offset + slot] = weight
                        weights[slot_offset + slot] = fp32_bits_to_bf16(weight)
                    total = arithmetic.add_bits(total, weight)
                current_sum[head] = arithmetic.add_bits(
                    arithmetic.multiply_bits(current_sum[head], rho), total
                )
                for channel in range(width):
                    output_index = q_offset + channel
                    acc = arithmetic.multiply_bits(numerator[output_index], rho)
                    for slot in range(begin, begin + _BLOCK):
                        weight, value = 0, 0
                        if slot < slots and indices[slot] != -1:
                            weight = weights[slot_offset + slot] << 16
                            value = selected[indices[slot]][channel] << 16
                        product = arithmetic.multiply_bits(weight, value)
                        acc = arithmetic.add_bits(acc, product)
                    numerator[output_index] = acc
                current_max[head] = new_max
                maxima[history] = new_max
                rescales[history] = rho
                block_sums[history] = total
                running_sums[history] = current_sum[head]

        for head in range(heads):
            sink_exp[head] = math.exp_bits(
                arithmetic.add_bits(sink[head], current_max[head] ^ _SIGN),
                max_precision=max_precision,
            )
            denominator = arithmetic.add_bits(current_sum[head], sink_exp[head])
            if denominator & _SIGN or denominator == 0:
                raise ValueError("attention normalizer must be strictly positive")
            normalizer[head] = denominator
            for channel in range(width):
                index = head * width + channel
                normalized[index] = arithmetic.divide_bits(numerator[index], denominator)

    output = tuple(fp32_bits_to_bf16(value) for value in normalized)
    if not trace:
        return output
    return SparseAttentionTrace(
        output, tuple(scores), tuple(exponentials), tuple(weights),
        tuple(maxima), tuple(rescales), tuple(block_sums), tuple(running_sums),
        tuple(numerator), tuple(normalized), tuple(sink_exp), tuple(normalizer),
    )


def sparse_attention(q_bf16: Sequence[int], kv_bf16: Sequence[int], kv_rows: int,
                     indices: Sequence[int], sink_bits: Sequence[int]) -> tuple[int, ...]:
    """Return the complete pre-inverse-RoPE attention output for one query."""
    return _evaluate(q_bf16, kv_bf16, kv_rows, indices, sink_bits, shape=_MODEL)


def trace_sparse_attention(q_bf16: Sequence[int], kv_bf16: Sequence[int], kv_rows: int,
                           indices: Sequence[int], sink_bits: Sequence[int]) -> SparseAttentionTrace:
    """Observe the same evaluation without replaying dot products or online states."""
    return _evaluate(q_bf16, kv_bf16, kv_rows, indices, sink_bits, shape=_MODEL, trace=True)
