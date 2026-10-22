#include "sparse_attention_math.h"

#include "../core/mhc_detail.h"
#include "../core/router_fixed.h"
#include "../quant/detail.h"

#include <cstdint>
#include <stdexcept>

namespace df::attn::detail {
namespace {

using df::core::detail::fixed::Big;

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kNegativeThreshold = 0x42D00000u;
constexpr std::uint32_t kPositiveThreshold = 0x42B20000u;
constexpr unsigned kWorkGuard = 32;
constexpr unsigned kSquarings = 8;

struct Binary {
  std::uint64_t significand;
  int exponent;
};

struct Interval {
  Big lower;
  Big upper;
};

struct Scaled {
  Big mantissa;
  int exponent;
};

Binary unpack(std::uint32_t magnitude) noexcept {
  const unsigned field = (magnitude >> 23) & 0xFFu;
  const std::uint64_t fraction = magnitude & 0x7FFFFFu;
  if (field == 0) {
    return {fraction, -149};
  }
  return {fraction | 0x800000u, static_cast<int>(field) - 150};
}

void require_finite(std::uint32_t bits) {
  if ((bits & kMagnitude) >= kInf) {
    throw std::invalid_argument("sparse-attention exponential input must be finite FP32");
  }
}

void require_precision(unsigned precision) {
  if (!df::core::detail::fixed::valid_precision(precision)) {
    throw std::invalid_argument(
        "sparse-attention precision must be 192 doubled through 12288");
  }
}

Big exact_fixed(std::uint32_t magnitude, unsigned precision) {
  const Binary value = unpack(magnitude);
  return df::core::detail::fixed::shift_left(
      Big::from_u64(value.significand),
      static_cast<unsigned>(value.exponent + static_cast<int>(precision)));
}

Big shift_right_outward(const Big& value, unsigned shift, bool upward) {
  Big result = df::core::detail::fixed::shift_right(value, shift);
  if (upward && value.any_below(shift)) {
    df::core::detail::fixed::add_small(result, 1);
  }
  return result;
}

// The reduced positive series uses a p+32 grid. Each term and sum update can
// widen either endpoint by fewer than two grid units, so p+64 iterations add
// fewer than 4(p+64) units; at p<=12288 this is below 2^-(p+16). The first
// omitted term has ratio below 1/2, so twice that term is a strict geometric-tail
// bound; the loop therefore terminates within p+64 steps.
Interval positive_reduced_exp(const Big& argument, unsigned precision) {
  const unsigned work_precision = precision + kWorkGuard;
  Interval term{df::core::detail::fixed::one(work_precision),
                df::core::detail::fixed::one(work_precision)};
  Interval sum = term;
  const Big tail_threshold =
      df::core::detail::fixed::one(work_precision - precision - 12);

  for (unsigned index = 1; index <= precision + 64; ++index) {
    term = {
        df::core::detail::fixed::divide_small(
            df::core::detail::fixed::multiply_fixed(term.lower, argument,
                                                     work_precision, false),
            index, false),
        df::core::detail::fixed::divide_small(
            df::core::detail::fixed::multiply_fixed(term.upper, argument,
                                                     work_precision, true),
            index, true)};
    df::core::detail::fixed::add_assign(sum.lower, term.lower);
    df::core::detail::fixed::add_assign(sum.upper, term.upper);

    Big omitted = df::core::detail::fixed::divide_small(
        df::core::detail::fixed::multiply_fixed(term.upper, argument,
                                                 work_precision, true),
        index + 1, true);
    Big tail = omitted;
    df::core::detail::fixed::add_assign(tail, omitted);
    if (df::core::detail::fixed::compare(tail, tail_threshold) <= 0) {
      df::core::detail::fixed::add_assign(sum.upper, tail);
      return {shift_right_outward(sum.lower, kWorkGuard, false),
              shift_right_outward(sum.upper, kWorkGuard, true)};
    }
  }
  throw std::runtime_error("sparse-attention exponential series did not converge");
}

// A scaled endpoint denotes mantissa * 2^(exponent-p). Normalizing after every
// square keeps each mantissa at no more than p+1 bits, so the next exact product
// needs at most 2p+2 bits and fits router_fixed's 2p+128 product storage.
Scaled square_scaled(Scaled value, unsigned precision, bool upward) {
  Big squared = df::core::detail::fixed::multiply_fixed(
      value.mantissa, value.mantissa, precision, upward);
  int exponent = 2 * value.exponent;
  while (squared.bit_width() > static_cast<std::size_t>(precision) + 1) {
    const unsigned shift = static_cast<unsigned>(
        squared.bit_width() - (static_cast<std::size_t>(precision) + 1));
    squared = shift_right_outward(squared, shift, upward);
    exponent += static_cast<int>(shift);
  }
  return {squared, exponent};
}

std::uint32_t scaled_to_fp32(const Scaled& value, unsigned precision) {
  if (value.mantissa.empty()) {
    return 0;
  }
  const int top = static_cast<int>(value.mantissa.bit_width()) - 1 + value.exponent -
                  static_cast<int>(precision);
  const int unit = top >= -126 ? top - 23 : -149;
  const int shift = static_cast<int>(precision) + unit - value.exponent;
  if (shift < 0) {
    throw std::overflow_error(
        "sparse-attention exponential lacks binary32 conversion capacity");
  }
  return df::quant::detail::binary_to_fp32(
      0, df::core::detail::fixed::rounded_right(value.mantissa,
                                                static_cast<unsigned>(shift)),
      unit);
}

ExpBounds certify_positive(std::uint32_t magnitude, unsigned precision) {
  const unsigned work_precision = precision + kWorkGuard;
  const Big reduced = df::core::detail::fixed::shift_right(
      exact_fixed(magnitude, work_precision), kSquarings);
  const Interval initial = positive_reduced_exp(reduced, precision);
  Scaled lower{initial.lower, 0};
  Scaled upper{initial.upper, 0};
  for (unsigned i = 0; i < kSquarings; ++i) {
    lower = square_scaled(lower, precision, false);
    upper = square_scaled(upper, precision, true);
  }
  return {scaled_to_fp32(lower, precision), scaled_to_fp32(upper, precision)};
}

ExpBounds bounds_at_precision(std::uint32_t bits, unsigned precision) {
  if ((bits & kSign) != 0) {
    const df::core::detail::MhcBounds bounds =
        df::core::detail::mhc_exp_bounds(bits, precision);
    return {bounds.lower_bits, bounds.upper_bits};
  }
  return certify_positive(bits, precision);
}

}  // namespace

ExpBounds attention_exp_bounds(std::uint32_t bits, unsigned precision) {
  require_finite(bits);
  if (precision != 0) {
    require_precision(precision);
  }
  const std::uint32_t magnitude = bits & kMagnitude;
  if (magnitude == 0) {
    return {kOne, kOne};
  }
  if ((bits & kSign) != 0 && magnitude >= kNegativeThreshold) {
    return {0, 0};
  }
  if ((bits & kSign) == 0 && magnitude >= kPositiveThreshold) {
    throw std::invalid_argument("sparse-attention exponential result is nonfinite");
  }
  if (precision == 0) {
    throw std::runtime_error(
        "sparse-attention exponential binary32 rounding interval did not converge");
  }
  return bounds_at_precision(bits, precision);
}

std::uint32_t attention_exp(std::uint32_t bits, unsigned max_precision) {
  require_finite(bits);
  if (max_precision != 0) {
    require_precision(max_precision);
  }
  const std::uint32_t magnitude = bits & kMagnitude;
  if (magnitude == 0) {
    return kOne;
  }
  if ((bits & kSign) != 0 && magnitude >= kNegativeThreshold) {
    return 0;
  }
  if ((bits & kSign) == 0 && magnitude >= kPositiveThreshold) {
    throw std::invalid_argument("sparse-attention exponential result is nonfinite");
  }
  if (max_precision == 0) {
    throw std::runtime_error(
        "sparse-attention exponential binary32 rounding interval did not converge");
  }

  for (unsigned precision = df::core::detail::fixed::kInitialPrecision;; precision *= 2) {
    const ExpBounds bounds = bounds_at_precision(bits, precision);
    if (bounds.lower_bits == bounds.upper_bits) {
      if ((bounds.lower_bits & kMagnitude) >= kInf) {
        throw std::invalid_argument("sparse-attention exponential result is nonfinite");
      }
      return bounds.lower_bits;
    }
    if (precision == max_precision) {
      break;
    }
  }
  throw std::runtime_error(
      "sparse-attention exponential binary32 rounding interval did not converge");
}

}  // namespace df::attn::detail
