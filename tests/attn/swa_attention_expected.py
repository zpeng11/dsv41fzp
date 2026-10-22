#!/usr/bin/env python3
"""P0042 independent exact expectations for the SWA composition tests.

Every stage is rebuilt from already accepted independent helpers: activation
quantization and FP8 dots from tests/quant, RMSNorm and grouped-BF16 rows from
tests/core, RoPE factors/rotation from tests/core/rope_expected, and the online
sparse-attention evaluator from tests/attn/test_sparse_attention.  The SWA KV
write-back (E4M3FN x exact E8M0 power of two, then the QUANT §4/§7 BF16 landing)
is reproduced with Fraction arithmetic and test_formats lattice rounding.

Nothing here imports ref/swa_attention or replays the composition under test.
"""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
_ATTN = Path(__file__).resolve().parent
for _entry in (_ATTN.parents[1], _ATTN.parents[1] / "tests" / "quant",
               _ATTN.parents[1] / "tests" / "core"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import mhc_expected  # noqa: E402
import rope_expected  # noqa: E402
import test_act_quant as quant_expected  # noqa: E402
import test_formats as fmt  # noqa: E402
import test_fp8_compute as dot_expected  # noqa: E402
import test_sparse_attention as sparse_expected  # noqa: E402

WINDOW = 128
TRACE_FIELDS = (
    "output", "projected_q_bf16", "projected_kv_bf16", "rotated_q_bf16",
    "rotated_kv_bf16", "kv_codes", "kv_scales", "window_bf16", "indices",
    "attention_bf16", "inverse_bf16",
)


def expected_quant(bits):
    """Independent activation quantization: (codes, scales)."""
    return quant_expected.expected_trace(tuple(bits))[1:]


def expected_linear_codes(codes, scales, matrix):
    """Independent FP8 row traversal with [row // 32, block] scale selection."""
    stride = matrix.k // 32
    output = []
    for row in range(matrix.n):
        start = row * matrix.k
        band = (row // 32) * stride
        _, _, bf16 = dot_expected.expected_trace(
            tuple(codes), tuple(matrix.w_codes[start:start + matrix.k]),
            tuple(scales), tuple(matrix.scale_b[band:band + stride]),
        )
        output.append(bf16)
    return tuple(output)


def expected_rms(bits, weight):
    return mhc_expected.expected_rms_norm(tuple(bits), tuple(weight))["output"]


def expected_dequant_row(codes, scales):
    """E4M3FN x exact power-of-two E8M0 scale, BF16 landing, signed zeros kept.

    The exact power-of-two product never rounds before the FP32/BF16 boundary,
    matching the QUANT §4/§7 landing the float-valued oracle must reproduce.
    """
    row = []
    for index, code in enumerate(codes):
        value = fmt.expected_e4m3fn(code)
        factor = fmt.expected_e8m0(scales[index // 32])
        if value is None or factor is None:
            raise ValueError("SWA write-back codes must be finite E4M3FN/E8M0")
        product = value * factor
        bits = fmt.nearest_fp32_bits(
            product, negative_zero=bool(code & 0x80) if product == 0 else False
        )
        row.append(fmt.nearest_bf16_bits(bits))
    return tuple(row)


def expected_indices(position, window=WINDOW):
    """Contract candidate slots: p0 single slot, else W-1-p masks then 0..p."""
    if position == 0:
        return (0,)
    rows = min(position + 1, window)
    return (-1,) * (window - rows) + tuple(range(rows))


def _geometry(heads, head_dim):
    return SimpleNamespace(heads=heads, head_dim=head_dim)


def expected_sparse(rotated_q, window, kv_rows, indices, sink, heads, head_dim):
    return sparse_expected.expected_evaluate(
        tuple(rotated_q), tuple(window), kv_rows, tuple(indices), tuple(sink),
        _geometry(heads, head_dim),
    )


@lru_cache(maxsize=None)
def _upstream(input_bf16, position, wq_a, q_norm, wq_b, wkv, kv_norm,
              forward_position, heads, head_dim):
    """Projection, forward RoPE, write-back quantization; cached per materials."""
    input_codes, input_scales = expected_quant(input_bf16)
    q_a = expected_linear_codes(input_codes, input_scales, wq_a)
    qr = expected_rms(q_a, q_norm)
    q_codes, q_scales = expected_quant(qr)
    q = expected_linear_codes(q_codes, q_scales, wq_b)
    projected_kv = expected_linear_codes(input_codes, input_scales, wkv)
    kv = expected_rms(projected_kv, kv_norm)
    factors = rope_expected.factors(forward_position, "base")
    rotated_q, _ = rope_expected.rotate(
        q, factors["cos_bits"], factors["sin_bits"], heads=heads, head_dim=head_dim
    )
    rotated_kv, _ = rope_expected.rotate(
        kv, factors["cos_bits"], factors["sin_bits"], heads=1, head_dim=head_dim
    )
    codes, scales = expected_quant(rotated_kv)
    current = expected_dequant_row(codes, scales)
    return q, kv, rotated_q, rotated_kv, codes, scales, current


def expected_upstream(input_bf16, position, wq_a, q_norm, wq_b, wkv, kv_norm,
                      *, shape, forward_position=None):
    """Cached projection, forward rotation and write-back boundaries only."""
    heads, head_dim = shape[2], shape[3]
    forward_position = position if forward_position is None else forward_position
    return _upstream(
        tuple(input_bf16), position, wq_a, tuple(q_norm), wq_b, wkv,
        tuple(kv_norm), forward_position, heads, head_dim,
    )


def stages(input_bf16, position, history_bf16, wq_a, q_norm, wq_b, wkv,
           kv_norm, wo_a, wo_b, sink_bits, *, shape, forward_position=None,
           inverse_position=None, omit_inverse=False, current_override=None,
           window_override=None, indices_override=None):
    """Independent boundary chain; each stage consumes only the previous bits.

    Optional overrides replay completed wrong wirings (wrong positions, stale
    or bypassed current row, altered window/candidates) without recomputing
    the unchanged upstream stages.
    """
    hidden_dim, _q_rank, heads, head_dim, groups, o_rank = shape
    forward_position = position if forward_position is None else forward_position
    inverse_position = position if inverse_position is None else inverse_position
    (q, kv, rotated_q, rotated_kv, codes, scales, current) = _upstream(
        tuple(input_bf16), position, wq_a, tuple(q_norm), wq_b, wkv,
        tuple(kv_norm), forward_position, heads, head_dim,
    )
    if current_override is not None:
        current = tuple(current_override)
    history = tuple(history_bf16)
    window = history + current if window_override is None else tuple(window_override)
    kv_rows = len(window) // head_dim
    indices = expected_indices(position) if indices_override is None else tuple(indices_override)
    attention = expected_sparse(
        rotated_q, window, kv_rows, indices, sink_bits, heads, head_dim
    )["output_bf16"]
    if omit_inverse:
        inverse = attention
    else:
        factors = rope_expected.factors(inverse_position, "base")
        inverse, _ = rope_expected.rotate(
            attention, factors["cos_bits"], factors["sin_bits"],
            heads=heads, head_dim=head_dim, inverse=True,
        )
    middle, _accumulators = grouped_expected.expected_grouped(
        inverse, groups, o_rank, heads * head_dim // groups, tuple(wo_a.weight_bf16)
    )
    middle_codes, middle_scales = expected_quant(middle)
    hidden = expected_linear_codes(middle_codes, middle_scales, wo_b)
    return {
        "hidden_bf16": hidden,
        "current_kv_bf16": current,
        "projected_q_bf16": q,
        "projected_kv_bf16": kv,
        "rotated_q_bf16": rotated_q,
        "rotated_kv_bf16": rotated_kv,
        "kv_codes": codes,
        "kv_scales": scales,
        "window_bf16": window,
        "indices": indices,
        "attention_bf16": attention,
        "inverse_bf16": inverse,
    }
