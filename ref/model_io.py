"""P0078 model-level first/last numeric oracle.

The embedding is a BF16 row copy. The final path collapses the four residual
copies with the last pre coefficients, normalises through the verified RMSNorm
oracle, widens BF16 exactly and accumulates FP32 logits in ascending column
order, then selects the greedy token. Every generated value is finite-checked;
a nonfinite stage is an error rather than a saturated result. The head entry is
shared with checkpoint tools that evaluate a selected subset of head rows.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ref import mhc
from ref.expert import _multiply_fp32_bits
from ref.formats import _unsigned
from ref.router import (
    _add_fp32_bits,
    _encoded_sequence,
    _finite_fraction,
    _require_finite_bf16,
    _require_finite_fp32,
)


_H = 4
_INF = 0x7F800000
_STATISTIC_LIMIT = 1 << 24


@dataclass(frozen=True)
class ModelFinish:
    """BF16 collapsed row, BF16 normalised row, FP32 logits and greedy token."""

    collapsed_bf16: tuple[int, ...]
    normalized_bf16: tuple[int, ...]
    logits_bits: tuple[int, ...]
    greedy_token: int


def _dimensions(dim, vocabulary):
    """Reject booleans and nonpositive dimensions before any payload is read."""
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("dim must be an integer")
    if not isinstance(vocabulary, int) or isinstance(vocabulary, bool):
        raise TypeError("vocabulary must be an integer")
    if dim <= 0:
        raise ValueError("dim must be positive")
    if vocabulary <= 0:
        raise ValueError("vocabulary must be positive")
    return dim, vocabulary


def _add(left: int, right: int, stage: str) -> int:
    bits = _add_fp32_bits(left, right)
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError(f"{stage} must be finite FP32")
    return bits


def _multiply(left: int, right: int, stage: str) -> int:
    bits = _multiply_fp32_bits(left, right)
    if (bits & 0x7FFFFFFF) >= _INF:
        raise ValueError(f"{stage} must be finite FP32")
    return bits


def _widen(bits: int) -> int:
    return _unsigned(bits, 16) << 16


def embed(
    token_id: int, embedding_bf16: Sequence[int], *, dim: int, vocabulary: int
) -> tuple[int, ...]:
    """Return the selected finite BF16 embedding row."""
    dim, vocabulary = _dimensions(dim, vocabulary)
    if not isinstance(token_id, int) or isinstance(token_id, bool):
        raise TypeError("token_id must be an integer")
    if not 0 <= token_id < vocabulary:
        raise ValueError("token_id must be in [0, vocabulary)")
    embedding = _encoded_sequence(embedding_bf16, 16)
    if len(embedding) != vocabulary * dim:
        raise ValueError("embedding length must be vocabulary * dim")
    _require_finite_bf16(embedding, "embedding")
    start = token_id * dim
    return embedding[start:start + dim]


def head(
    normalized_bf16: Sequence[int], head_bf16: Sequence[int], *, dim: int
) -> tuple[int, ...]:
    """Accumulate one FP32 logit per head row in ascending column order."""
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("dim must be an integer")
    if dim <= 0:
        raise ValueError("dim must be positive")
    normalized = _encoded_sequence(normalized_bf16, 16)
    weights = _encoded_sequence(head_bf16, 16)
    if len(normalized) != dim:
        raise ValueError("normalized length must equal dim")
    if not weights or len(weights) % dim:
        raise ValueError("head length must be a positive multiple of dim")
    _require_finite_bf16(normalized, "normalized")
    _require_finite_bf16(weights, "head")

    rows = len(weights) // dim
    logits = []
    for row in range(rows):
        offset = row * dim
        total = 0
        for column in range(dim):
            product = _multiply(
                _widen(normalized[column]), _widen(weights[offset + column]),
                "head product",
            )
            total = _add(total, product, "head accumulation")
        logits.append(total)
    return tuple(logits)


def argmax(logits_bits: Sequence[int]) -> int:
    """Return the lowest id among finite maxima; signed zeros compare equal."""
    logits = _encoded_sequence(logits_bits, 32)
    if not logits:
        raise ValueError("logits must not be empty")
    _require_finite_fp32(logits, "logits")
    best = 0
    best_value = _finite_fraction(logits[0])
    for index in range(1, len(logits)):
        value = _finite_fraction(logits[index])
        if value > best_value:
            best = index
            best_value = value
    return best


def finish(
    residual_bf16: Sequence[int],
    pre_bits: Sequence[int],
    norm_bf16: Sequence[int],
    head_bf16: Sequence[int],
    *,
    dim: int,
    vocabulary: int,
) -> ModelFinish:
    """Run final hc_pre, RMSNorm, the full head and greedy selection."""
    dim, vocabulary = _dimensions(dim, vocabulary)
    if _H * dim > _STATISTIC_LIMIT:
        raise ValueError("dim must be positive with H*D at most 2**24")
    residual = _encoded_sequence(residual_bf16, 16)
    pre = _encoded_sequence(pre_bits, 32)
    norm = _encoded_sequence(norm_bf16, 16)
    head_weights = _encoded_sequence(head_bf16, 16)
    if len(residual) != _H * dim:
        raise ValueError("residual length must be H * dim")
    if len(pre) != _H:
        raise ValueError("pre length must be H")
    if len(norm) != dim:
        raise ValueError("norm length must equal dim")
    if len(head_weights) != vocabulary * dim:
        raise ValueError("head length must be vocabulary * dim")

    collapsed = mhc.hc_pre(residual, pre)
    normalized = mhc.rms_norm(collapsed, norm)
    logits = head(normalized, head_weights, dim=dim)
    return ModelFinish(collapsed, normalized, logits, argmax(logits))
