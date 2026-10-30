#!/usr/bin/env python3
"""P0055 independent expectations for ratio-1 index rows and the candidate pool.

The ratio-1 row rebuilds its four accepted component expectations directly:

* ``tests/core/bf16_grouped_expected`` for the compressor and index projections,
* ``tests/core/mhc_expected`` for both RMSNorm landings,
* ``tests/core/rope_expected`` for the certified YaRN factors and tail rotation,
* ``tests/attn/compressed_kv_expected`` for index_qk FP4 packing.

The retrieval expectation reuses the already-accepted exact Full-indexer
expectation helpers (``_fp8_projection``, ``_mixing_weights``, ``_score_slot``,
``_history_rows`` and ``select_scores``) rather than the module under test.  The
block pool is derived here from the same independent ``score_bf16`` bits; it is
never inferred from the position selection.  No helper from ``ref/`` is
imported, no host floating-point operation forms an expectation, and no
expectation calls the module under test.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import full_indexer_expected as fiq  # noqa: E402
import mhc_expected  # noqa: E402
import rope_expected  # noqa: E402

ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = fiq.CONTEXT
TOPK = fiq.TOPK
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048
MIXING_SCALE = fiq.MIXING_SCALE

ROW_FIELDS = ("position", "packed", "scales")
RATIO1_TRACE_FIELDS = (
    "output", "projected_bf16", "latent_bf16", "index_projected_bf16",
    "index_normalized_bf16", "index_rotated_bf16",
)
CANDIDATE_TRACE_FIELDS = (
    "output", "q_projected_bf16", "q_rotated_bf16", "q_packed", "q_scales",
    "weights_projected_bf16", "weights_scaled_bf16", "score_bf16",
    "block_score_bf16",
)
POOL_FIELDS = ("position", "visible_rows", "blocks")
OUTPUT_FIELDS = ("selected", "pool")

RATIO1_FAULTS = (
    "position-zero", "query-position", "slot-position", "rotate-before-wk",
    "skip-latent-norm", "index-main-profile", "truncate-projection",
    "reverse-nibbles",
)
CANDIDATE_FAULTS = (
    "qr-uses-x", "weights-use-qr", "query-position", "slot-position",
    "index-main-profile", "mix-scale", "truncate-stage-bf16",
)
POOL_FAULTS = (
    "latest-unpinned", "pin-unfilled", "block-last", "block-min",
    "block-order-rank", "block-order-desc",
)


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _dimension(value, name, minimum, multiple):
    value = _integer(value, name)
    if value < minimum or value % multiple:
        raise ValueError(f"{name} has an unsupported private shape")
    return value


def _sequence(value, name):
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    return tuple(value)


def _finite(value, name, width):
    limit = 0x7F80 if width == 16 else 0x7F800000
    mask = 0x7FFF if width == 16 else 0x7FFFFFFF
    if any(not isinstance(bits, int) or isinstance(bits, bool) or
           not 0 <= bits <= (0xFFFF if width == 16 else 0xFFFFFFFF) or
           (bits & mask) >= limit for bits in value):
        raise ValueError(f"{name} must contain finite encoded values")


def _ratio1_shape(dim, head_dim, index_head_dim):
    dim = _dimension(dim, "dim", 1, 1)
    head_dim = _dimension(head_dim, "head_dim", 1, 1)
    index_head_dim = _dimension(index_head_dim, "index_head_dim", ROPE_DIM, 32)
    if head_dim > 1 << 24 or index_head_dim > 1 << 24:
        raise ValueError("head_dim/index_head_dim exceed the RMSNorm domain")
    return dim, head_dim, index_head_dim


def expected_ratio1_index_k(x_bf16, position, params, *, dim=32, head_dim=64,
                            index_head_dim=64, max_precision=12288, fault=None):
    """Rebuild one ratio-1 index row and every contracted row seam."""
    del max_precision
    if fault is not None and fault not in RATIO1_FAULTS:
        raise ValueError("unknown ratio-1 expectation fault")
    dim, head_dim, index_head_dim = _ratio1_shape(dim, head_dim, index_head_dim)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")

    x = _sequence(x_bf16, "x_bf16")
    if len(x) != dim:
        raise ValueError("x_bf16 length must equal dim")
    _finite(x, "x_bf16", 16)
    for attribute in ("wkv_weight_bf16", "norm_weight_bf16", "wk_weight_bf16",
                      "k_norm_weight_bf16"):
        if not hasattr(params, attribute):
            raise TypeError(f"params must describe {attribute}")
    wkv = _sequence(params.wkv_weight_bf16, "wkv_weight_bf16")
    norm = _sequence(params.norm_weight_bf16, "norm_weight_bf16")
    wk = _sequence(params.wk_weight_bf16, "wk_weight_bf16")
    k_norm = _sequence(params.k_norm_weight_bf16, "k_norm_weight_bf16")
    for values, name, length in (
            (wkv, "wkv_weight_bf16", head_dim * dim),
            (norm, "norm_weight_bf16", head_dim),
            (wk, "wk_weight_bf16", index_head_dim * head_dim),
            (k_norm, "k_norm_weight_bf16", index_head_dim)):
        if len(values) != length:
            raise ValueError(f"{name} length does not match its metadata")
        _finite(values, name, 16)

    grouped_fault = "truncate-bf16" if fault == "truncate-projection" else None
    projected, _ = grouped_expected.expected_grouped(
        x, 1, head_dim, dim, wkv, fault=grouped_fault)
    if fault == "skip-latent-norm":
        latent = projected
    else:
        latent = mhc_expected.expected_rms_norm(projected, norm)["output"]
    _finite(latent, "latent", 16)

    if fault == "position-zero":
        factor_position = 0
    elif fault == "query-position":
        factor_position = max(position - 1, 0)
    elif fault == "slot-position":
        factor_position = position // 2
    else:
        factor_position = position
    factors = rope_expected.factors(factor_position, "yarn")

    index_input = latent
    if fault == "rotate-before-wk":
        index_input, _ = rope_expected.rotate(
            latent, factors["cos_bits"], factors["sin_bits"], heads=1,
            head_dim=head_dim, rope_dim=ROPE_DIM)
    index_projected, _ = grouped_expected.expected_grouped(
        index_input, 1, index_head_dim, head_dim, wk, fault=grouped_fault)
    index_normalized = mhc_expected.expected_rms_norm(
        index_projected, k_norm)["output"]
    _finite(index_normalized, "index_normalized", 16)

    index_rotated, _ = rope_expected.rotate(
        index_normalized, factors["cos_bits"], factors["sin_bits"], heads=1,
        head_dim=index_head_dim, rope_dim=ROPE_DIM)
    _finite(index_rotated, "index_rotated", 16)

    profile = "main_kv" if fault == "index-main-profile" else "index_qk"
    packed, scales = kv_expected.expected_fp4_quant(index_rotated, profile)
    if fault == "reverse-nibbles":
        packed = kv_expected._reverse_nibbles(packed)
    return {
        "output": {"position": position, "packed": packed, "scales": scales},
        "projected_bf16": projected,
        "latent_bf16": latent,
        "index_projected_bf16": index_projected,
        "index_normalized_bf16": index_normalized,
        "index_rotated_bf16": index_rotated,
    }


def block_scores(score_bf16, visible_rows, *, block_size=BLOCK_SIZE, fault=None):
    """Return each visible block's numeric maximum in slot-ordered raw BF16 bits.

    Equal values keep the lowest slot's original bits, so both zeros and equal
    non-zero encodings retain the earliest representation.
    """
    scores = _sequence(score_bf16, "score_bf16")
    visible_rows = _integer(visible_rows, "visible_rows")
    if visible_rows <= 0 or visible_rows != len(scores):
        raise ValueError("visible_rows must match a non-empty score prefix")
    _finite(scores, "score_bf16", 16)
    result = []
    for start in range(0, visible_rows, block_size):
        end = min(start + block_size, visible_rows)
        if fault == "block-last":
            chosen = scores[end - 1]
        elif fault == "block-min":
            chosen = scores[start]
            best = fiq.score_value(chosen)
            for slot in range(start + 1, end):
                value = fiq.score_value(scores[slot])
                if value < best:
                    chosen, best = scores[slot], value
        else:
            chosen = scores[start]
            best = fiq.score_value(chosen)
            for slot in range(start + 1, end):
                value = fiq.score_value(scores[slot])
                if value > best:
                    chosen, best = scores[slot], value
        result.append(chosen)
    return tuple(result)


def blocks_from_selected(selected, visible_rows, *, block_size=BLOCK_SIZE):
    """Expand selected slots to their block IDs, for illustrating the wrong rule."""
    visible_rows = _integer(visible_rows, "visible_rows")
    blocks = {slot // block_size for slot in selected}
    if any(not 0 <= block < (visible_rows + block_size - 1) // block_size
           for block in blocks):
        raise ValueError("selected slot is outside the visible rows")
    return tuple(sorted(blocks))


def select_blocks(block_score_bf16, visible_rows, *, block_size=BLOCK_SIZE,
                  topk_blocks=TOPK_BLOCKS, fault=None):
    """Select P blocks: latest pinned, then numeric descending and block ascending."""
    scores = _sequence(block_score_bf16, "block_score_bf16")
    visible_rows = _integer(visible_rows, "visible_rows")
    if visible_rows <= 0:
        raise ValueError("visible_rows must be positive")
    count = (visible_rows + block_size - 1) // block_size
    if len(scores) != count:
        raise ValueError("block score count must equal ceil(visible_rows/block_size)")
    _finite(scores, "block_score_bf16", 16)
    limit = min(topk_blocks, count)
    latest = (visible_rows - 1) // block_size
    values = tuple(fiq.score_value(bits) for bits in scores)
    if fault == "block-order-desc":
        order = sorted(range(count), key=lambda block: (values[block], -block),
                       reverse=True)
        return tuple(order[:limit])
    if fault == "latest-unpinned":
        order = sorted(range(count), key=lambda block: (-values[block], block))
        return tuple(sorted(order[:limit]))
    if fault == "pin-unfilled":
        pinned = [] if visible_rows % block_size == 0 else [latest]
    else:
        pinned = [latest]
    others = sorted((block for block in range(count) if block not in pinned),
                    key=lambda block: (-values[block], block))
    chosen = (pinned + others)[:limit]
    if fault == "block-order-rank":
        return tuple(chosen)
    return tuple(sorted(chosen))


def _candidate_fault_frame(fault):
    if fault is not None and fault not in CANDIDATE_FAULTS + POOL_FAULTS:
        raise ValueError("unknown candidate expectation fault")
    pool_fault = fault if fault in POOL_FAULTS else None
    score_fault = "truncate-stage-bf16" \
        if fault == "truncate-stage-bf16" else None
    return pool_fault, score_fault, None


def expected_candidate_indexer(x_bf16, qr_bf16, position, history, params, *,
                               dim=32, q_rank=32, heads=2, index_head_dim=64,
                               rows_override=None,
                               max_precision=12288, fault=None):
    """Rebuild the ratio-1 Full retrieval, its position selection and block pool.

    ``rows_override`` expresses the completed wrong variant that treats the
    ratio-1 history as a ratio-2 prefix; it changes the visible score prefix and
    every downstream output without changing the validated row storage.
    """
    del max_precision
    pool_fault, score_fault, select_fault = _candidate_fault_frame(fault)
    dim = _dimension(dim, "dim", 1, 1)
    q_rank = _dimension(q_rank, "q_rank", 32, 32)
    heads = _dimension(heads, "heads", 1, 1)
    index_head_dim = _dimension(index_head_dim, "index_head_dim", ROPE_DIM, 32)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")

    x = _sequence(x_bf16, "x_bf16")
    qr = _sequence(qr_bf16, "qr_bf16")
    if len(x) != dim or len(qr) != q_rank:
        raise ValueError("x_bf16/qr_bf16 lengths must equal dim/q_rank")
    _finite(x, "x_bf16", 16)
    _finite(qr, "qr_bf16", 16)
    if not hasattr(params, "wq_b") or not hasattr(params, "weights_proj_bf16"):
        raise TypeError("params must describe wq_b and weights_proj_bf16")
    weights = _sequence(params.weights_proj_bf16, "weights_proj_bf16")
    if len(weights) != heads * dim:
        raise ValueError("weights_proj_bf16 length must equal heads*dim")
    _finite(weights, "weights_proj_bf16", 16)
    fiq._matrix_shape(params.wq_b, heads, q_rank, index_head_dim)
    if not hasattr(history, "packed") or not hasattr(history, "scales"):
        raise TypeError("history must describe packed and scales")
    packed_history = _sequence(history.packed, "history.packed")
    scale_history = _sequence(history.scales, "history.scales")

    rows = position + 1
    k_rows = fiq._history_rows(
        packed_history, scale_history, rows, index_head_dim, "index_qk")
    if rows_override is not None:
        rows_override = _integer(rows_override, "rows_override")
        if not 1 <= rows_override <= rows:
            raise ValueError("rows_override must select a non-empty visible prefix")
        rows = rows_override
        k_rows = k_rows[:rows]

    q_input = x if fault == "qr-uses-x" else qr
    if len(q_input) != q_rank:
        raise ValueError("the requested Q wiring fault needs D equal to R")
    q_projected = fiq._fp8_projection(q_input, params.wq_b)

    if fault == "query-position":
        factor_position = max(position - 1, 0)
    elif fault == "slot-position":
        factor_position = position // 2
    else:
        factor_position = position
    factors = rope_expected.factors(factor_position, "yarn")
    q_rotated, _ = rope_expected.rotate(
        q_projected, factors["cos_bits"], factors["sin_bits"], heads=heads,
        head_dim=index_head_dim, rope_dim=ROPE_DIM)
    _finite(q_rotated, "q_rotated", 16)

    mixed_input = qr if fault == "weights-use-qr" else x
    if len(mixed_input) != dim:
        raise ValueError("the requested mixing wiring fault needs D equal to R")
    mix_scale = Fraction(1, 32) if fault == "mix-scale" else MIXING_SCALE
    weights_projected, weights_scaled = fiq._mixing_weights(
        mixed_input, dim, heads, weights, mix_scale,
        "truncate-stage-bf16" if fault == "truncate-stage-bf16" else None)

    profile = "main_kv" if fault == "index-main-profile" else "index_qk"
    packed_q, scales_q, reconstructed = [], [], []
    for head in range(heads):
        row = q_rotated[head * index_head_dim:(head + 1) * index_head_dim]
        head_packed, head_scales = kv_expected.expected_fp4_quant(row, profile)
        head_reconstructed = fiq._reconstruct(
            head_packed, head_scales, profile)
        _finite(head_reconstructed, "q reconstruction", 16)
        packed_q.extend(head_packed)
        scales_q.extend(head_scales)
        reconstructed.extend(head_reconstructed)

    score = tuple(
        fiq._score_slot(tuple(reconstructed), k_row, weights_scaled, heads,
                        index_head_dim, score_fault)
        for k_row in k_rows)
    selected = fiq.select_scores(score, min(TOPK, rows), select_fault)
    block_score = block_scores(score, rows, fault=pool_fault)
    blocks = select_blocks(block_score, rows, fault=pool_fault)
    return {
        "output": {
            "selected": selected,
            "pool": {"position": position, "visible_rows": rows,
                     "blocks": blocks},
        },
        "q_projected_bf16": q_projected,
        "q_rotated_bf16": q_rotated,
        "q_packed": tuple(packed_q),
        "q_scales": tuple(scales_q),
        "weights_projected_bf16": weights_projected,
        "weights_scaled_bf16": weights_scaled,
        "score_bf16": score,
        "block_score_bf16": block_score,
    }


__all__ = (
    "BLOCK_SIZE", "CANDIDATE_FAULTS", "CANDIDATE_TRACE_FIELDS", "CONTEXT",
    "MIXING_SCALE", "OUTPUT_FIELDS", "POOL_FAULTS", "POOL_FIELDS",
    "RATIO1_FAULTS", "RATIO1_TRACE_FIELDS", "ROPE_DIM", "ROW_FIELDS",
    "TOPK", "TOPK_BLOCKS", "block_scores", "blocks_from_selected",
    "expected_candidate_indexer", "expected_ratio1_index_k", "select_blocks",
)
