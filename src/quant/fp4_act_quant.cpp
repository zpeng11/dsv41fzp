#include "df/quant/fp4_act_quant.h"

#include "detail.h"
#include "fp4_act_quant_detail.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>

namespace df::quant {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kMainFloor = 0x3C400000u;
constexpr std::uint32_t kIndexFloor = 0x01C00000u;
constexpr std::uint32_t kSixth = 0x3E2AAAABu;
constexpr std::uint32_t kSix = 0x40C00000u;

struct Parts {
  std::uint32_t significand;
  int exponent;
};

Parts finite_parts(std::uint32_t bits) noexcept {
  const unsigned field = (bits >> 23) & 0xFFu;
  const std::uint32_t fraction = bits & 0x7FFFFFu;
  return field == 0 ? Parts{fraction, -149}
                    : Parts{fraction | 0x800000u, static_cast<int>(field) - 150};
}

std::uint64_t rounded_ratio(std::uint64_t numerator, std::uint64_t denominator,
                            int shift) noexcept {
  if (shift >= 0) {
    numerator <<= shift;
  } else {
    if (std::bit_width(denominator) - shift > 64) {
      return 0;
    }
    denominator <<= -shift;
  }
  const std::uint64_t whole = numerator / denominator;
  const std::uint64_t remainder = numerator % denominator;
  return whole + (remainder > denominator - remainder ||
                  (remainder == denominator - remainder && (whole & 1)));
}

// Operands have at most 24 significant bits. Normal rounding shifts the numerator
// to at most 48 bits in total; subnormal scaling either fits one limb or is below
// half its least bit. No fixed-profile division requires a wide integer or heap.
std::uint32_t divide_finite(std::uint32_t left, std::uint32_t right) noexcept {
  const Parts numerator = finite_parts(left);
  const Parts denominator = finite_parts(right);
  const std::uint32_t sign = (left ^ right) & kSign;
  if (numerator.significand == 0) {
    return sign;
  }
  int relative = static_cast<int>(std::bit_width(numerator.significand)) -
                 static_cast<int>(std::bit_width(denominator.significand));
  if (relative >= 0) {
    relative -= static_cast<std::uint64_t>(numerator.significand) <
                (static_cast<std::uint64_t>(denominator.significand) << relative);
  } else {
    relative -= (static_cast<std::uint64_t>(numerator.significand) << -relative) <
                denominator.significand;
  }
  const int exponent = numerator.exponent - denominator.exponent;
  int top = relative + exponent;
  if (top < -126) {
    return sign | static_cast<std::uint32_t>(rounded_ratio(
                      numerator.significand, denominator.significand, exponent + 149));
  }
  std::uint64_t rounded = rounded_ratio(numerator.significand, denominator.significand,
                                         23 - relative);
  if (rounded == (std::uint64_t{1} << 24)) {
    rounded >>= 1;
    ++top;
  }
  if (top > 127) {
    return sign | 0x7F800000u;
  }
  return sign | (static_cast<std::uint32_t>(top + 127) << 23) |
         (static_cast<std::uint32_t>(rounded) & 0x7FFFFFu);
}

std::uint8_t encode_e2m1(std::uint32_t bits) noexcept {
  const std::uint32_t sign = (bits >> 28) & 8u;
  const Parts parts = finite_parts(bits);
  if (parts.significand == 0) {
    return static_cast<std::uint8_t>(sign);
  }
  const int width = std::bit_width(parts.significand);
  int top = width - 1 + parts.exponent;
  if (top < 0) {
    return static_cast<std::uint8_t>(sign | detail::round_shift(parts.significand,
                                                               -1 - parts.exponent));
  }
  std::uint64_t rounded = detail::round_shift(parts.significand, width - 2);
  if (rounded == 4) {
    rounded >>= 1;
    ++top;
  }
  return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(top + 1) << 1) |
                                   (rounded & 1u));
}

struct Range {
  std::uintptr_t begin;
  std::size_t bytes;
};

template <class T>
Range checked_range(std::span<T> values) {
  if (values.size() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::invalid_argument("FP4 quantization byte count overflows size_t");
  }
  const Range result{reinterpret_cast<std::uintptr_t>(values.data()),
                     values.size() * sizeof(T)};
  detail::check_fp4_quant_range(result.begin, result.bytes);
  return result;
}

void disjoint(Range left, Range right) {
  if (left.bytes == 0 || right.bytes == 0) {
    return;
  }
  if (left.begin <= right.begin ? right.begin - left.begin < left.bytes
                                : left.begin - right.begin < right.bytes) {
    throw std::invalid_argument("FP4 quantization buffers overlap");
  }
}

std::size_t check_metadata(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
                            std::span<std::uint8_t> packed, std::span<std::uint8_t> scales,
                            const detail::Fp4QuantTrace* trace) {
  const std::size_t k = input.size();
  const std::size_t groups = detail::check_fp4_quant_counts(k, profile, trace != nullptr);
  if (packed.size() < k / 2 || scales.size() < groups) {
    throw std::invalid_argument("FP4 quantization output capacity is too small");
  }
  if (trace != nullptr &&
      (trace->amax_bits.size() != groups || trace->bounded_amax_bits.size() != groups ||
       trace->scale_input_bits.size() != groups || trace->quotient_bits.size() != k ||
       trace->clamped_bits.size() != k)) {
    throw std::invalid_argument("FP4 quantization trace lengths do not match the input");
  }
  const Range read = checked_range(input);
  std::array<Range, 7> writes{};
  writes[0] = checked_range(packed.first(k / 2));
  writes[1] = checked_range(scales.first(groups));
  if (trace != nullptr) {
    writes[2] = checked_range(trace->amax_bits);
    writes[3] = checked_range(trace->bounded_amax_bits);
    writes[4] = checked_range(trace->scale_input_bits);
    writes[5] = checked_range(trace->quotient_bits);
    writes[6] = checked_range(trace->clamped_bits);
  }
  for (std::size_t i = 0; i < writes.size(); ++i) {
    disjoint(read, writes[i]);
    for (std::size_t j = 0; j < i; ++j) {
      disjoint(writes[j], writes[i]);
    }
  }
  return groups;
}

void check_contents(std::span<const std::uint16_t> input, Fp4QuantProfile profile) {
  for (std::uint16_t code : input) {
    const std::uint16_t magnitude = code & 0x7FFFu;
    if (magnitude >= 0x7F80u ||
        (profile == Fp4QuantProfile::kMainKv && magnitude > 0x4528u)) {
      throw std::invalid_argument("FP4 quantization input is nonfinite or outside its profile domain");
    }
  }
}

void quantize(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
               std::span<std::uint8_t> packed, std::span<std::uint8_t> scales,
               std::size_t groups, const detail::Fp4QuantTrace* trace) noexcept {
  const bool main_kv = profile == Fp4QuantProfile::kMainKv;
  const std::size_t group_size = input.size() / groups;
  for (std::size_t group = 0; group < groups; ++group) {
    const std::size_t offset = group * group_size;
    std::uint32_t amax = 0;
    for (std::size_t i = 0; i < group_size; ++i) {
      amax = std::max(amax, static_cast<std::uint32_t>(input[offset + i] & 0x7FFFu) << 16);
    }
    const std::uint32_t bounded = std::max(amax, main_kv ? kMainFloor : kIndexFloor);
    const std::uint32_t scale_input = main_kv ? divide_finite(bounded, kSix)
                                              : detail::multiply_finite(bounded, kSixth);
    const std::uint8_t scale_code = main_kv
        ? detail::encode_e4m3fn(scale_input)
        : static_cast<std::uint8_t>((scale_input >> 23) + ((scale_input & 0x7FFFFFu) != 0));
    const std::uint32_t scale = main_kv ? detail::e4m3fn_bits(scale_code)
                                        : detail::e8m0_bits(scale_code);
    scales[group] = scale_code;
    if (trace != nullptr) {
      trace->amax_bits[group] = amax;
      trace->bounded_amax_bits[group] = bounded;
      trace->scale_input_bits[group] = scale_input;
    }
    std::uint8_t low = 0;
    for (std::size_t i = 0; i < group_size; ++i) {
      const std::size_t index = offset + i;
      const std::uint32_t quotient = divide_finite(static_cast<std::uint32_t>(input[index]) << 16, scale);
      const std::uint32_t clamped = (quotient & kSign) | std::min(quotient & kMagnitude, kSix);
      const std::uint8_t code = encode_e2m1(clamped);
      if (i % 2 == 0) {
        low = code;
      } else {
        packed[index / 2] = static_cast<std::uint8_t>(low | (code << 4));
      }
      if (trace != nullptr) {
        trace->quotient_bits[index] = quotient;
        trace->clamped_bits[index] = clamped;
      }
    }
  }
}

void evaluate(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
               std::span<std::uint8_t> packed, std::span<std::uint8_t> scales,
               const detail::Fp4QuantTrace* trace) {
  const std::size_t groups = check_metadata(input, profile, packed, scales, trace);
  check_contents(input, profile);
  quantize(input, profile, packed, scales, groups, trace);
}

}  // namespace

namespace detail {

std::size_t check_fp4_quant_counts(std::size_t k, Fp4QuantProfile profile, bool traced) {
  if (profile != Fp4QuantProfile::kMainKv && profile != Fp4QuantProfile::kIndexQk) {
    throw std::invalid_argument("unknown FP4 quantization profile");
  }
  const std::size_t group = profile == Fp4QuantProfile::kMainKv ? 16 : 32;
  const std::size_t width = traced ? sizeof(std::uint32_t) : sizeof(std::uint16_t);
  if (k == 0 || k % group != 0 || k > std::numeric_limits<std::size_t>::max() / width) {
    throw std::invalid_argument("invalid FP4 quantization length or byte count");
  }
  return k / group;
}

void check_fp4_quant_range(std::uintptr_t begin, std::size_t bytes) {
  if (bytes != 0 && (begin == 0 || bytes > std::numeric_limits<std::uintptr_t>::max() - begin)) {
    throw std::invalid_argument("invalid FP4 quantization address range");
  }
}

void trace_fp4_act_quant(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
                         std::span<std::uint8_t> packed, std::span<std::uint8_t> scales,
                         const Fp4QuantTrace& trace) {
  const Fp4QuantTrace snapshot = trace;
  evaluate(input, profile, packed, scales, &snapshot);
}

}  // namespace detail

void fp4_act_quant(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
                   std::span<std::uint8_t> packed, std::span<std::uint8_t> scales) {
  evaluate(input, profile, packed, scales, nullptr);
}

}  // namespace df::quant
