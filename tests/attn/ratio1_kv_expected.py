#!/usr/bin/env python3
"""P0057 independent expectations for the ratio-1 dual-row composition.

The whole chain is rebuilt from the accepted test-side components:

* ``tests/core/bf16_grouped_expected`` for both BF16 projections,
* ``tests/core/mhc_expected`` for the compressor and index RMSNorm landings,
* ``tests/core/rope_expected`` for the certified YaRN factors and tail rotation,
* ``tests/attn/compressed_kv_expected`` for both FP4 profile encodings.

One latent is computed and consumed by both branches, mirroring the reviewed
composition without calling any helper from ``ref/``. Each recorded fault
executes the wrong arithmetic to completion so a patched implementation can be
compared field by field instead of being treated as a rejection.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core",
               _ROOT / "tests" / "attn"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import compressed_kv_expected as kv_expected  # noqa: E402
import mhc_expected  # noqa: E402
import rope_expected  # noqa: E402

ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = rope_expected.CONTEXT

OUTPUT_FIELDS = ("position", "main_packed", "main_scales",
                 "index_packed", "index_scales")
TRACE_FIELDS = ("output", "latent_bf16", "main_rotated_bf16",
                "index_projected_bf16", "index_normalized_bf16",
                "index_rotated_bf16")

FAULTS = (
    "position-zero", "previous-position", "slot-position",
    "rotate-before-wk", "skip-latent-norm", "main-index-profile",
    "index-main-profile", "truncate-projection", "reverse-nibbles",
)


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _dimension(value, name, minimum, multiple):
    value = _integer(value, name)
    if value < minimum or value > 1 << 24 or value % multiple:
        raise ValueError(f"{name} has an unsupported private shape")
    return value


def _sequence(value, name):
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an encoded sequence")
    return tuple(value)


def _finite(value, name):
    if any(not isinstance(bits, int) or isinstance(bits, bool) or
           not 0 <= bits <= 0xFFFF or (bits & 0x7FFF) >= 0x7F80
           for bits in value):
        raise ValueError(f"{name} must contain finite BF16 values")


def _shape(dim, head_dim, index_head_dim):
    dim = _dimension(dim, "dim", 1, 1)
    head_dim = _dimension(head_dim, "head_dim", ROPE_DIM, 16)
    index_head_dim = _dimension(index_head_dim, "index_head_dim", ROPE_DIM, 32)
    return dim, head_dim, index_head_dim


def _factor_position(position, fault):
    if fault == "position-zero":
        return 0
    if fault == "previous-position":
        return max(position - 1, 0)
    if fault == "slot-position":
        return position // 2
    return position


def expected_ratio1_kv(x_bf16, position, params, *, dim=32, head_dim=96,
                       index_head_dim=64, max_precision=12288, fault=None):
    """Rebuild both rows and every contracted seam from one independent latent."""
    del max_precision
    if fault is not None and fault not in FAULTS:
        raise ValueError("unknown ratio-1 KV expectation fault")
    dim, head_dim, index_head_dim = _shape(dim, head_dim, index_head_dim)
    position = _integer(position, "position")
    if not 0 <= position < CONTEXT:
        raise ValueError("position is outside the model context")

    x = _sequence(x_bf16, "x_bf16")
    if len(x) != dim:
        raise ValueError("x_bf16 length must equal dim")
    _finite(x, "x_bf16")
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
        _finite(values, name)

    grouped_fault = "truncate-bf16" if fault == "truncate-projection" else None
    projected, _ = grouped_expected.expected_grouped(
        x, 1, head_dim, dim, wkv, fault=grouped_fault)
    if fault == "skip-latent-norm":
        latent = projected
    else:
        latent = mhc_expected.expected_rms_norm(projected, norm)["output"]
    _finite(latent, "latent")

    factors = rope_expected.factors(_factor_position(position, fault), "yarn")
    cosines, sines = factors["cos_bits"], factors["sin_bits"]

    index_input = latent
    if fault == "rotate-before-wk":
        index_input, _ = rope_expected.rotate(
            latent, cosines, sines, heads=1, head_dim=head_dim,
            rope_dim=ROPE_DIM)
    index_projected, _ = grouped_expected.expected_grouped(
        index_input, 1, index_head_dim, head_dim, wk, fault=grouped_fault)
    index_normalized = mhc_expected.expected_rms_norm(
        index_projected, k_norm)["output"]
    _finite(index_normalized, "index_normalized")
    index_rotated, _ = rope_expected.rotate(
        index_normalized, cosines, sines, heads=1, head_dim=index_head_dim,
        rope_dim=ROPE_DIM)
    _finite(index_rotated, "index_rotated")

    index_profile = "main_kv" if fault == "index-main-profile" else "index_qk"
    index_packed, index_scales = kv_expected.expected_fp4_quant(
        index_rotated, index_profile)

    main_rotated, _ = rope_expected.rotate(
        latent, cosines, sines, heads=1, head_dim=head_dim, rope_dim=ROPE_DIM)
    _finite(main_rotated, "main_rotated")
    main_profile = "index_qk" if fault == "main-index-profile" else "main_kv"
    main_packed, main_scales = kv_expected.expected_fp4_quant(
        main_rotated, main_profile)

    if fault == "reverse-nibbles":
        main_packed = kv_expected._reverse_nibbles(main_packed)
        index_packed = kv_expected._reverse_nibbles(index_packed)

    return {
        "output": {
            "position": position,
            "main_packed": main_packed,
            "main_scales": main_scales,
            "index_packed": index_packed,
            "index_scales": index_scales,
        },
        "latent_bf16": latent,
        "main_rotated_bf16": main_rotated,
        "index_projected_bf16": index_projected,
        "index_normalized_bf16": index_normalized,
        "index_rotated_bf16": index_rotated,
    }


__all__ = (
    "CONTEXT", "FAULTS", "OUTPUT_FIELDS", "ROPE_DIM", "TRACE_FIELDS",
    "expected_ratio1_kv",
)
