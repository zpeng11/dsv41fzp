"""P0048: fixed-profile BF16 to packed FP4 under docs/FP4_ACTQUANT.md.

Integer arithmetic defines every binary32 and low-precision rounding boundary;
this CPU contract does not imply device cast or cache equivalence.
"""

from collections.abc import Sequence
from dataclasses import dataclass


_MAIN_FLOOR = 0x3C400000
_INDEX_FLOOR = 0x01C00000
_SIXTH = 0x3E2AAAAB
_SIX = 0x40C00000
_SIGN = 0x80000000


@dataclass(frozen=True)
class Fp4QuantTrace:
    packed: tuple[int, ...]
    scales: tuple[int, ...]
    amax_bits: tuple[int, ...]
    bounded_amax_bits: tuple[int, ...]
    scale_input_bits: tuple[int, ...]
    quotient_bits: tuple[int, ...]
    clamped_bits: tuple[int, ...]


def _round_ratio(numerator: int, denominator: int, shift: int) -> int:
    if shift >= 0:
        numerator <<= shift
    else:
        denominator <<= -shift
    whole, remainder = divmod(numerator, denominator)
    return whole + (2 * remainder > denominator or
                    (2 * remainder == denominator and whole & 1))


def _ratio_bits(sign: int, numerator: int, denominator: int, exponent: int) -> int:
    """Round sign * numerator / denominator * 2**exponent to binary32."""
    if numerator == 0:
        return sign
    relative = numerator.bit_length() - denominator.bit_length()
    if relative >= 0:
        relative -= numerator < denominator << relative
    else:
        relative -= numerator << -relative < denominator
    top = relative + exponent
    if top < -126:
        return sign | _round_ratio(numerator, denominator, exponent + 149)
    rounded = _round_ratio(numerator, denominator, exponent + 23 - top)
    if rounded == 1 << 24:
        rounded >>= 1
        top += 1
    if top > 127:
        return sign | 0x7F800000
    return sign | ((top + 127) << 23) | (rounded & 0x7FFFFF)


def _finite_parts(bits: int) -> tuple[int, int]:
    field = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    return (fraction, -149) if field == 0 else ((1 << 23) | fraction, field - 150)


def _encode_e4m3fn(bits: int) -> int:
    """RNE of a positive binary32 scale in [2**-9, 448]."""
    significand, exponent = _finite_parts(bits)
    top = significand.bit_length() - 1 + exponent
    if top < -6:
        return _round_ratio(significand, 1, exponent + 9)
    rounded = _round_ratio(significand, 1, 3 - (significand.bit_length() - 1))
    if rounded == 16:
        rounded >>= 1
        top += 1
    return ((top + 7) << 3) | (rounded & 7)


def _scale_bits(code: int, profile: str) -> int:
    if profile == "index_qk":
        return code << 23
    field, fraction = code >> 3, code & 7
    significand, exponent = (fraction, -9) if field == 0 else (8 | fraction, field - 10)
    return _ratio_bits(0, significand, 1, exponent)


def _group_scale(group: tuple[int, ...], profile: str) -> tuple[int, int, int, int, int]:
    amax = max((code & 0x7FFF) << 16 for code in group)
    bounded = max(amax, _MAIN_FLOOR if profile == "main_kv" else _INDEX_FLOOR)
    significand, exponent = _finite_parts(bounded)
    if profile == "main_kv":
        scale_input = _ratio_bits(0, significand, 6, exponent)
        scale_code = _encode_e4m3fn(scale_input)
    else:
        inverse, inverse_exponent = _finite_parts(_SIXTH)
        scale_input = _ratio_bits(0, significand * inverse, 1, exponent + inverse_exponent)
        scale_code = (scale_input >> 23) + bool(scale_input & 0x7FFFFF)
    return amax, bounded, scale_input, scale_code, _scale_bits(scale_code, profile)


def _quotient_bits(code: int, scale_bits: int) -> int:
    bits = code << 16
    numerator, exponent = _finite_parts(bits)
    denominator, scale_exponent = _finite_parts(scale_bits)
    return _ratio_bits(bits & _SIGN, numerator, denominator, exponent - scale_exponent)


def _clamp_bits(bits: int) -> int:
    return (bits & _SIGN) | min(bits & 0x7FFFFFFF, _SIX)


def _encode_e2m1(bits: int) -> int:
    """Encode a finite clamped binary32 magnitude by E2M1 RNE with signed zero."""
    sign = (bits >> 28) & 8
    significand, exponent = _finite_parts(bits)
    if significand == 0:
        return sign
    top = significand.bit_length() - 1 + exponent
    if top < 0:
        return sign | _round_ratio(significand, 1, exponent + 1)
    rounded = _round_ratio(significand, 1, 1 - (significand.bit_length() - 1))
    if rounded == 4:
        rounded >>= 1
        top += 1
    return sign | ((top + 1) << 1) | (rounded & 1)


def _inputs(bf16_bits: Sequence[int], profile: str) -> tuple[int, ...]:
    if not isinstance(profile, str):
        raise TypeError("profile must be a string")
    if profile not in ("main_kv", "index_qk"):
        raise ValueError("unknown FP4 quantization profile")
    if not isinstance(bf16_bits, Sequence):
        raise TypeError("a one-dimensional BF16 encoded sequence is required")
    if isinstance(bf16_bits, memoryview) and bf16_bits.ndim != 1:
        raise TypeError("a one-dimensional BF16 encoded sequence is required")
    group_size = 16 if profile == "main_kv" else 32
    length = len(bf16_bits)
    if length == 0 or length % group_size:
        raise ValueError("K must be positive and divisible by the profile group size")
    inputs = tuple(bf16_bits[index] for index in range(length))
    for code in inputs:
        if not isinstance(code, int) or isinstance(code, bool):
            raise TypeError("an integer BF16 bit pattern is required")
        if not 0 <= code <= 0xFFFF:
            raise ValueError("bit pattern must fit in 16 bits")
        if (code & 0x7F80) == 0x7F80:
            raise ValueError("nonfinite BF16 activations are not accepted")
        if profile == "main_kv" and (code & 0x7FFF) > 0x4528:
            raise ValueError("main KV input exceeds the conservative scale domain")
    return inputs


def _evaluate(bf16_bits: Sequence[int], profile: str, *, observe: bool):
    inputs = _inputs(bf16_bits, profile)
    group_size = 16 if profile == "main_kv" else 32
    packed, scales = [], []
    amax_bits, bounded_bits, scale_inputs = [], [], []
    quotients, clamped = [], []
    for offset in range(0, len(inputs), group_size):
        group = inputs[offset:offset + group_size]
        amax, bounded, scale_input, scale_code, scale_bits = _group_scale(group, profile)
        scales.append(scale_code)
        low = 0
        for index, code in enumerate(group):
            quotient = _quotient_bits(code, scale_bits)
            before_encode = _clamp_bits(quotient)
            encoded = _encode_e2m1(before_encode)
            if index % 2:
                packed.append(low | (encoded << 4))
            else:
                low = encoded
            if observe:
                quotients.append(quotient)
                clamped.append(before_encode)
        if observe:
            amax_bits.append(amax)
            bounded_bits.append(bounded)
            scale_inputs.append(scale_input)
    result = tuple(packed), tuple(scales)
    if observe:
        return Fp4QuantTrace(*result, tuple(amax_bits), tuple(bounded_bits),
                             tuple(scale_inputs), tuple(quotients), tuple(clamped))
    return result


def fp4_act_quant(bf16_bits: Sequence[int], profile: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Quantize one encoded BF16 row with the fixed main-KV or index-Q/K profile."""
    return _evaluate(bf16_bits, profile, observe=False)


def trace_fp4_act_quant(bf16_bits: Sequence[int], profile: str) -> Fp4QuantTrace:
    """Observe the same execution path without introducing reconstruction arithmetic."""
    return _evaluate(bf16_bits, profile, observe=True)
