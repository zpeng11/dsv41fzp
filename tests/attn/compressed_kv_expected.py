#!/usr/bin/env python3
"""P0050 independent expectations for the compressed-KV dual-path composition.

The chain is rebuilt from the accepted exact expectation components of
tests/core/bf16_grouped_expected.py, mhc_expected.py and rope_expected.py.
FP4 scale selection, E2M1 encoding, packing and BF16 reconstruction are derived
here from exact rationals and enumerated code points.  No numerical helper from
ref/ is used; test_formats contributes only its independent encoding searches.
"""

import bisect
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
_ROOT = Path(__file__).resolve().parents[2]
for _entry in (_ROOT / "tests" / "quant", _ROOT / "tests" / "core"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import bf16_grouped_expected as grouped_expected  # noqa: E402
import mhc_expected  # noqa: E402
import rope_expected  # noqa: E402
import test_formats as fmt  # noqa: E402

OUTPUT_FIELDS = ("location", "main_packed", "main_scales",
                 "index_packed", "index_scales")
LOCATION_FIELDS = ("group_start_position", "cache_slot")
TRACE_FIELDS = ("output", "index_projected_bf16", "index_normalized_bf16",
                "index_rotated_bf16", "main_rotated_bf16")

SIGN32 = 0x80000000
INF16 = 0x7F80
ROPE_DIM = rope_expected.ROPE_DIM
CONTEXT = rope_expected.CONTEXT

_MAIN_GROUP = 16
_INDEX_GROUP = 32
_MAIN_FLOOR = 0x3C400000
_INDEX_FLOOR = 0x01C00000
_SIX_BITS = 0x40C00000
_SIXTH_BITS = 0x3E2AAAAB
_E2M1 = tuple(fmt.expected_e2m1(code) for code in range(8))
_E4M3 = tuple((code, fmt.expected_e4m3fn(code)) for code in range(1, 0x7F))
_E4M3_VALUES = tuple(value for _, value in _E4M3)


def _power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def _finite_bf16(bits):
    return isinstance(bits, int) and not isinstance(bits, bool) and \
        0 <= bits <= 0xFFFF and (bits & 0x7FFF) < INF16


def _require_finite_bf16(row, name):
    if any(not _finite_bf16(bits) for bits in row):
        raise ValueError(f"{name} must contain finite BF16 values")


def _dimension(value, name, minimum, multiple, group):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < minimum or value % multiple or value % group:
        raise ValueError(f"{name} has an unsupported private shape")
    return value


def _e4m3_scale(value):
    """Encode a positive exact value as the nearest finite E4M3FN scale."""
    if value <= _E4M3_VALUES[0]:
        code = 1
    elif value >= _E4M3_VALUES[-1]:
        code = 0x7E
    else:
        position = bisect.bisect_left(_E4M3_VALUES, value)
        upper_code, upper = _E4M3[position]
        if upper == value:
            code = upper_code
        else:
            lower_code, lower = _E4M3[position - 1]
            lower_distance = value - lower
            upper_distance = upper - value
            if lower_distance < upper_distance:
                code = lower_code
            elif upper_distance < lower_distance:
                code = upper_code
            else:
                code = lower_code if lower_code % 2 == 0 else upper_code
    exact = fmt.expected_e4m3fn(code)
    bits = fmt.nearest_fp32_bits(exact)
    if fmt.expected_binary(bits, 23) != exact:
        raise ArithmeticError("E4M3FN scale is not exactly representable in FP32")
    return code, bits, exact


def _index_scale(bits):
    value = mhc_expected.value(bits)
    powers = tuple(_power2(exponent) for exponent in range(-126, 127))
    index = bisect.bisect_left(powers, value)
    if value <= 0 or index == len(powers):
        raise ValueError("index scale input is outside the generated range")
    code, scale = index + 1, powers[index]
    return code, fmt.nearest_fp32_bits(scale), scale


def _absmax(group):
    return max((code & 0x7FFF) << 16 for code in group)


def _e2m1_encode(bits):
    sign = 8 if bits & SIGN32 else 0
    magnitude = mhc_expected.value(bits & 0x7FFFFFFF)
    chosen, chosen_distance = 0, abs(magnitude - _E2M1[0])
    for code, value in enumerate(_E2M1[1:], 1):
        distance = abs(magnitude - value)
        if distance < chosen_distance or (
                distance == chosen_distance and code % 2 == 0 and chosen % 2):
            chosen, chosen_distance = code, distance
    return sign | chosen


def _quantize_row(bf16_bits, profile):
    group_size = _MAIN_GROUP if profile == "main_kv" else _INDEX_GROUP
    codes = tuple(bf16_bits)
    if not codes or len(codes) % group_size:
        raise ValueError("row length must be positive and divisible by the group size")
    for code in codes:
        if not _finite_bf16(code):
            raise ValueError("quantization inputs must be finite BF16")
        if profile == "main_kv" and (code & 0x7FFF) > 0x4528:
            raise ValueError("main KV input exceeds the conservative scale domain")
    packed, scales = [], []
    for offset in range(0, len(codes), group_size):
        group = codes[offset:offset + group_size]
        bounded = max(_absmax(group),
                      _MAIN_FLOOR if profile == "main_kv" else _INDEX_FLOOR)
        if profile == "main_kv":
            scale_input = mhc_expected.div_bits(bounded, _SIX_BITS)
            scale_code, scale_bits, _ = _e4m3_scale(
                mhc_expected.value(scale_input))
        else:
            scale_input = mhc_expected.mul_bits(bounded, _SIXTH_BITS)
            scale_code, scale_bits, _ = _index_scale(scale_input)
        scales.append(scale_code)
        low = 0
        for index, code in enumerate(group):
            quotient = mhc_expected.div_bits(code << 16, scale_bits)
            clamped = (quotient & SIGN32) | min(quotient & 0x7FFFFFFF, _SIX_BITS)
            encoded = _e2m1_encode(clamped)
            if index % 2:
                packed.append(low | (encoded << 4))
            else:
                low = encoded
    return tuple(packed), tuple(scales)


def expected_fp4_quant(bf16_bits, profile):
    """Independent ``fp4_act_quant`` for the two fixed profiles."""
    if profile not in ("main_kv", "index_qk"):
        raise ValueError("unknown FP4 quantization profile")
    return _quantize_row(bf16_bits, profile)


def _scale_value(code, profile):
    if profile == "main_kv":
        value = fmt.expected_e4m3fn(code)
        if value is None or value <= 0:
            raise ValueError("main KV scale code is not finite and positive")
        return value
    if not 1 <= code <= 0xFE:
        raise ValueError("index scale code is outside the finite range")
    return _power2(code - 127)


def expected_reconstruct(packed, scales, profile):
    """Rebuild the row exactly as the documented E2M1/scale BF16 composition."""
    if profile not in ("main_kv", "index_qk"):
        raise ValueError("unknown FP4 quantization profile")
    group_size = _MAIN_GROUP if profile == "main_kv" else _INDEX_GROUP
    if len(packed) * 2 != len(scales) * group_size:
        raise ValueError("packed and scale lengths do not describe one row")
    result = []
    for group, scale_code in enumerate(scales):
        scale = _scale_value(scale_code, profile)
        for index in range(group_size):
            byte = packed[group * group_size // 2 + index // 2]
            nibble = byte & 0xF if index % 2 == 0 else byte >> 4
            magnitude = fmt.expected_e2m1(nibble & 7)
            negative = bool(nibble & 8)
            exact = (-magnitude if negative else magnitude) * scale
            fp32 = fmt.nearest_fp32_bits(exact, negative_zero=negative and magnitude == 0)
            result.append(fmt.nearest_bf16_bits(fp32))
    return tuple(result)


def _reverse_nibbles(packed):
    return tuple((byte >> 4) | ((byte & 0xF) << 4) for byte in packed)


def _rotate(row, factors, head_dim):
    output, _ = rope_expected.rotate(
        row, factors["cos_bits"], factors["sin_bits"],
        heads=1, head_dim=head_dim, rope_dim=ROPE_DIM,
    )
    return output


def expected_compressed_kv(latent_bf16, position, wk_weight_bf16,
                           k_norm_weight_bf16, *, head_dim, index_head_dim,
                           fault=None):
    """Rebuild the dual path and every contracted trace seam.

    Faults complete the corresponding wrong arithmetic, so the returned values
    are comparable with an implementation that is patched to execute the same
    mistake rather than to a rejection path.
    """
    _dimension(head_dim, "head_dim", ROPE_DIM, 16, 16)
    _dimension(index_head_dim, "index_head_dim", ROPE_DIM, 32, 16)
    if not isinstance(position, int) or isinstance(position, bool):
        raise TypeError("position must be an integer")
    if not 0 <= position < CONTEXT or position % 2 == 0:
        raise ValueError("position must be odd and inside the model context")
    latent = tuple(latent_bf16)
    weights = tuple(wk_weight_bf16)
    norm_weight = tuple(k_norm_weight_bf16)
    if len(latent) != head_dim:
        raise ValueError("latent length must equal head_dim")
    if len(weights) != index_head_dim * head_dim:
        raise ValueError("wk weight length must equal index_head_dim*head_dim")
    if len(norm_weight) != index_head_dim:
        raise ValueError("k_norm weight length must equal index_head_dim")
    _require_finite_bf16(latent, "latent")
    _require_finite_bf16(weights, "wk weight")
    _require_finite_bf16(norm_weight, "k_norm weight")

    group_start, cache_slot = position - 1, position // 2
    if fault == "current-position":
        factor_position = position
    elif fault == "slot-position":
        factor_position = cache_slot
    else:
        factor_position = group_start
    factors = rope_expected.factors(factor_position, "yarn")

    if fault == "rotate-before-wk":
        index_input = _rotate(
            latent, rope_expected.factors(group_start, "yarn"), head_dim)
    else:
        index_input = latent
    grouped_fault = "truncate-bf16" if fault == "truncate-projection" else None
    projected, _ = grouped_expected.expected_grouped(
        index_input, 1, index_head_dim, head_dim, weights, fault=grouped_fault)
    normalized = mhc_expected.expected_rms_norm(
        projected, norm_weight)["output"]
    _require_finite_bf16(normalized, "index normalized row")
    index_rotated = _rotate(normalized, factors, index_head_dim)
    main_rotated = _rotate(latent, factors, head_dim)
    _require_finite_bf16(index_rotated, "index rotated row")
    _require_finite_bf16(main_rotated, "main rotated row")

    main_profile = "index_qk" if fault in (
        "swap-profiles", "wrong-main-group") else "main_kv"
    index_profile = "main_kv" if fault == "swap-profiles" else "index_qk"
    main_packed, main_scales = expected_fp4_quant(main_rotated, main_profile)
    index_packed, index_scales = expected_fp4_quant(
        index_rotated, index_profile)
    if fault == "reverse-nibbles":
        main_packed = _reverse_nibbles(main_packed)
        index_packed = _reverse_nibbles(index_packed)

    return {
        "location": {"group_start_position": group_start,
                     "cache_slot": cache_slot},
        "main_packed": main_packed,
        "main_scales": main_scales,
        "index_packed": index_packed,
        "index_scales": index_scales,
        "index_projected_bf16": projected,
        "index_normalized_bf16": normalized,
        "index_rotated_bf16": index_rotated,
        "main_rotated_bf16": main_rotated,
    }


__all__ = (
    "CONTEXT", "LOCATION_FIELDS", "OUTPUT_FIELDS", "ROPE_DIM", "TRACE_FIELDS",
    "expected_compressed_kv", "expected_fp4_quant", "expected_reconstruct",
)
