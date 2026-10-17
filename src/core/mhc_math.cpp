#include "mhc_detail.h"

#include "router_fixed.h"
#include "../quant/detail.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>

// Private integer certification for the mHC nonlinearities (P0036, D0028). Each
// entry returns the RNE binary32 encoding of the real result. Fixed-point
// intervals are refined until both endpoints round to the same encoding; no host
// floating point is used and the FP environment is left untouched.
namespace df::core::detail {
namespace {

using fixed::Big;

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kSaturation = 0x42D00000u;

struct Binary {
  std::uint64_t significand;
  int exponent;
};

// Exact binary32 decomposition of a finite magnitude; subnormals share the fixed
// exponent -149 so value = significand * 2^exponent holds throughout.
Binary unpack(std::uint32_t magnitude) noexcept {
  const unsigned field = (magnitude >> 23) & 0xFFu;
  const std::uint64_t fraction = magnitude & 0x7FFFFFu;
  if (field == 0) {
    return {fraction, -149};
  }
  return {fraction | 0x800000u, static_cast<int>(field) - 150};
}

void require_finite(std::uint32_t bits, const char* message) {
  if ((bits & kMagnitude) >= kInf) {
    throw std::invalid_argument(message);
  }
}

// Exact value * 2^precision for a finite binary32 magnitude; every supported
// precision (>= 192) keeps this shift nonnegative.
Big exact_fixed(std::uint32_t magnitude, unsigned precision) {
  const Binary value = unpack(magnitude);
  return fixed::shift_left(Big::from_u64(value.significand),
                           static_cast<unsigned>(value.exponent + static_cast<int>(precision)));
}

// RNE of one nonnegative fixed value; an empty value collapses to positive zero.
std::uint32_t fixed_to_fp32(const Big& value, unsigned precision) {
  if (value.empty()) {
    return 0;
  }
  const int top = static_cast<int>(value.bit_width()) - 1 - static_cast<int>(precision);
  const int unit = top >= -126 ? top - 23 : -149;
  const int shift = static_cast<int>(precision) + unit;
  if (shift < 0) {
    throw std::overflow_error("mHC fixed-point value lacks binary32 conversion capacity");
  }
  return df::quant::detail::binary_to_fp32(
      0, fixed::rounded_right(value, static_cast<unsigned>(shift)), unit);
}

struct Interval {
  Big lower;
  Big upper;
};

// Outward fixed-point bracket of exp(argument) for 0 <= argument < 1/2. Terms are
// summed until the next one falls below the precision unit; the remaining series is
// bounded by twice that term, which is valid while each successive ratio is < 1/2.
Interval exp_small(const Big& argument, unsigned precision) {
  Interval term{fixed::one(precision), fixed::one(precision)};
  Interval sum = term;
  for (std::uint32_t denominator = 1;; ++denominator) {
    Interval next{
        fixed::divide_small(fixed::multiply_fixed(term.lower, argument, precision, false),
                            denominator, false),
        fixed::divide_small(fixed::multiply_fixed(term.upper, argument, precision, true),
                            denominator, true)};
    if (next.upper.bit_width() <= 1) {
      fixed::add_assign(sum.upper, next.upper);
      fixed::add_assign(sum.upper, next.upper);
      return sum;
    }
    fixed::add_assign(sum.lower, next.lower);
    fixed::add_assign(sum.upper, next.upper);
    term = next;
    if (denominator == std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("mHC exponential series did not converge");
    }
  }
}

// Bracket of exp(-absolute) from the identity exp(-a) = exp(-a/256)^256. Dividing
// by 256 is exact: every binary32 value has at most 149 fractional places and every
// supported precision is at least 192, so the fixed encoding keeps >= 43 zero low bits.
Interval exp_negative_abs(const Big& absolute, unsigned precision) {
  const Interval positive = exp_small(fixed::shift_right(absolute, 8), precision);
  const Big unit = fixed::one(precision);
  Interval result{fixed::divide_fixed(unit, positive.upper, precision, false),
                  fixed::divide_fixed(unit, positive.lower, precision, true)};
  for (unsigned i = 0; i < 8; ++i) {
    result = {fixed::multiply_fixed(result.lower, result.lower, precision, false),
              fixed::multiply_fixed(result.upper, result.upper, precision, true)};
  }
  return result;
}

MhcBounds certify_exp(std::uint32_t magnitude, unsigned precision) {
  const Interval result = exp_negative_abs(exact_fixed(magnitude, precision), precision);
  return {fixed_to_fp32(result.lower, precision), fixed_to_fp32(result.upper, precision)};
}

// Sigmoid is certified with E = exp(-|t|) so the transform never evaluates
// exp(positive): t >= 0 gives 1/(1+E) (decreasing in E) and t < 0 gives E/(1+E)
// (increasing in E). The exponential argument is not rounded before the transform.
MhcBounds certify_sigmoid(std::uint32_t bits, unsigned precision) {
  const Interval e = exp_negative_abs(exact_fixed(bits & kMagnitude, precision), precision);
  const Big unit = fixed::one(precision);
  Big lower_denominator = unit;
  Big upper_denominator = unit;
  fixed::add_assign(lower_denominator, e.lower);
  fixed::add_assign(upper_denominator, e.upper);
  if ((bits & kSign) == 0) {
    return {fixed_to_fp32(fixed::divide_fixed(unit, upper_denominator, precision, false),
                          precision),
            fixed_to_fp32(fixed::divide_fixed(unit, lower_denominator, precision, true),
                          precision)};
  }
  return {fixed_to_fp32(fixed::divide_fixed(e.lower, lower_denominator, precision, false),
                        precision),
          fixed_to_fp32(fixed::divide_fixed(e.upper, upper_denominator, precision, true),
                        precision)};
}

// Sign of t * value^2 - 1 for positive binary32 t and value, evaluated as an exact
// integer product of significands scaled by a power of two.
int compare_recip_square(std::uint64_t tsig, int texp, std::uint64_t vsig, int vexp) {
  Big product = fixed::multiply_fixed(Big::from_u64(vsig), Big::from_u64(vsig), 0, false);
  product = fixed::multiply_fixed(product, Big::from_u64(tsig), 0, false);
  const int shift = texp + 2 * vexp;
  if (shift >= 0) {
    return fixed::compare(fixed::shift_left(product, static_cast<unsigned>(shift)),
                          Big::from_u64(1));
  }
  return fixed::compare(product,
                        fixed::shift_left(Big::from_u64(1), static_cast<unsigned>(-shift)));
}

// Sign of t * (sum * 2^exponent)^2 - 4, where sum is the exact significand sum of
// two adjacent binary32 magnitudes, i.e. twice their midpoint.
int compare_midpoint_square(std::uint64_t tsig, int texp, std::uint64_t sum, int exponent) {
  Big product = fixed::multiply_fixed(Big::from_u64(sum), Big::from_u64(sum), 0, false);
  product = fixed::multiply_fixed(product, Big::from_u64(tsig), 0, false);
  const int shift = texp + 2 * exponent;
  if (shift >= 0) {
    return fixed::compare(fixed::shift_left(product, static_cast<unsigned>(shift)),
                          Big::from_u64(4));
  }
  return fixed::compare(product,
                        fixed::shift_left(Big::from_u64(4), static_cast<unsigned>(-shift)));
}

}  // namespace

std::uint32_t mhc_rsqrt(std::uint32_t bits) {
  require_finite(bits, "mHC rsqrt input must be finite FP32");
  if ((bits & kSign) != 0 || (bits & kMagnitude) == 0) {
    throw std::invalid_argument("mHC rsqrt input must be finite and positive");
  }
  const Binary radicand = unpack(bits);
  // Positive binary32 magnitudes are monotone in their bit pattern, so the largest
  // value with radicand * value^2 <= 1 comes from bisection. The result is always
  // normal: 2^-126 always qualifies and the largest finite never does.
  std::uint32_t low = 0x00800000u;
  std::uint32_t high = 0x7F7FFFFFu;
  while (low + 1 < high) {
    const std::uint32_t middle = low + (high - low) / 2;
    const Binary candidate = unpack(middle);
    if (compare_recip_square(radicand.significand, radicand.exponent,
                             candidate.significand, candidate.exponent) <= 0) {
      low = middle;
    } else {
      high = middle;
    }
  }
  const Binary lower = unpack(low);
  const Binary upper = unpack(low + 1);
  const int common = std::min(lower.exponent, upper.exponent);
  const std::uint64_t sum = (lower.significand << (lower.exponent - common)) +
                            (upper.significand << (upper.exponent - common));
  const int comparison =
      compare_midpoint_square(radicand.significand, radicand.exponent, sum, common);
  if (comparison < 0) {
    return low + 1;
  }
  if (comparison > 0) {
    return low;
  }
  return (low & 1u) == 0 ? low : low + 1;
}

MhcBounds mhc_exp_bounds(std::uint32_t bits, unsigned precision) {
  require_finite(bits, "mHC exponential input must be finite FP32");
  if (!fixed::valid_precision(precision)) {
    throw std::invalid_argument("mHC precision must be 192 doubled through 12288");
  }
  const std::uint32_t magnitude = bits & kMagnitude;
  if (magnitude == 0) {
    return {kOne, kOne};
  }
  if ((bits & kSign) == 0) {
    throw std::invalid_argument("mHC exponential input must be nonpositive");
  }
  if (magnitude >= kSaturation) {
    return {0, 0};
  }
  return certify_exp(magnitude, precision);
}

std::uint32_t mhc_exp(std::uint32_t bits, unsigned max_precision) {
  require_finite(bits, "mHC exponential input must be finite FP32");
  const std::uint32_t magnitude = bits & kMagnitude;
  if (magnitude == 0) {
    return kOne;
  }
  if ((bits & kSign) == 0) {
    throw std::invalid_argument("mHC exponential input must be nonpositive");
  }
  if (magnitude >= kSaturation) {
    return 0;
  }
  if (max_precision == 0) {
    throw std::runtime_error("mHC exponential binary32 rounding interval did not converge");
  }
  if (!fixed::valid_precision(max_precision)) {
    throw std::invalid_argument("mHC precision must be 192 doubled through 12288");
  }
  for (unsigned precision = fixed::kInitialPrecision;; precision *= 2) {
    const MhcBounds bounds = certify_exp(magnitude, precision);
    if (bounds.lower_bits == bounds.upper_bits) {
      return bounds.lower_bits;
    }
    if (precision == max_precision) {
      break;
    }
  }
  throw std::runtime_error("mHC exponential binary32 rounding interval did not converge");
}

MhcBounds mhc_sigmoid_bounds(std::uint32_t bits, unsigned precision) {
  require_finite(bits, "mHC sigmoid input must be finite FP32");
  if (!fixed::valid_precision(precision)) {
    throw std::invalid_argument("mHC precision must be 192 doubled through 12288");
  }
  if ((bits & kMagnitude) >= kSaturation) {
    const std::uint32_t saturated = (bits & kSign) == 0 ? kOne : 0;
    return {saturated, saturated};
  }
  return certify_sigmoid(bits, precision);
}

std::uint32_t mhc_sigmoid(std::uint32_t bits, unsigned max_precision) {
  require_finite(bits, "mHC sigmoid input must be finite FP32");
  if ((bits & kMagnitude) >= kSaturation) {
    return (bits & kSign) == 0 ? kOne : 0;
  }
  if (max_precision == 0) {
    throw std::runtime_error("mHC sigmoid binary32 rounding interval did not converge");
  }
  if (!fixed::valid_precision(max_precision)) {
    throw std::invalid_argument("mHC precision must be 192 doubled through 12288");
  }
  for (unsigned precision = fixed::kInitialPrecision;; precision *= 2) {
    const MhcBounds bounds = certify_sigmoid(bits, precision);
    if (bounds.lower_bits == bounds.upper_bits) {
      return bounds.lower_bits;
    }
    if (precision == max_precision) {
      break;
    }
  }
  throw std::runtime_error("mHC sigmoid binary32 rounding interval did not converge");
}

}  // namespace df::core::detail
