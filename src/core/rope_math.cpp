#include "rope_detail.h"

#include "router_fixed.h"
#include "../quant/detail.h"

#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>

// P0040 fixed-model frequency tables and integer interval certification for
// correctly rounded binary32 sine and cosine on the production RoPE phase domain.
namespace df::core::detail {
namespace {

using fixed::Big;

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kPhaseLimit = 0x49800000u;

constexpr std::array<std::uint32_t, kRopePairs> kBaseFrequencies{
    0x3F800000u, 0x3F3FF911u, 0x3F0FF59Au, 0x3ED7E89Bu, 0x3EA1E89Bu, 0x3E72D423u,
    0x3E361887u, 0x3E088D77u, 0x3DCCCCCDu, 0x3D99940Du, 0x3D6655C2u, 0x3D2CBA15u,
    0x3D0186E3u, 0x3CC2434Fu, 0x3C91AD39u, 0x3C5A7BF2u, 0x3C23D70Au, 0x3BF5B9B0u,
    0x3BB8449Cu, 0x3B8A2E77u, 0x3B4F3E38u, 0x3B1B690Du, 0x3AE91528u, 0x3AAEC98Eu,
    0x3A83126Fu, 0x3A44948Cu, 0x3A136A16u, 0x39DD1725u, 0x39A5CB60u, 0x3978A815u,
    0x393A7753u, 0x390BD472u};

constexpr std::array<std::uint32_t, kRopePairs> kYarnFrequencies{
    0x3F800000u, 0x3F300A3Au, 0x3EF21C1Fu, 0x3EA67D01u, 0x3E64F92Eu, 0x3E1D7475u,
    0x3DD88CB4u, 0x3D94E963u, 0x3D4CCCCDu, 0x3D0CD4FBu, 0x3CC1B019u, 0x3C8530CEu,
    0x3C372DBFu, 0x3BFBED88u, 0x3BAD3D5Eu, 0x3B6E4237u, 0x3B147AE1u, 0x3AB714E0u,
    0x3A5EBDB6u, 0x3A0530CEu, 0x399BB3AFu, 0x39305978u, 0x38BE904Du, 0x383E9B5Fu,
    0x37A3D70Cu, 0x36B443D0u, 0x3677EBA6u, 0x362A7BE8u, 0x35EA77FFu, 0x35A13BDCu,
    0x355DBF30u, 0x35187C4Du};

struct Binary {
  std::uint64_t significand;
  int exponent;
};

struct Signed {
  bool negative{};
  Big magnitude{};
};

struct Interval {
  Signed lower;
  Signed upper;
};

struct PositiveInterval {
  Big lower;
  Big upper;
};

Binary unpack(std::uint32_t magnitude) noexcept {
  const unsigned field = (magnitude >> 23) & 0xFFu;
  const std::uint64_t fraction = magnitude & 0x7FFFFFu;
  if (field == 0) {
    return {fraction, -149};
  }
  return {fraction | 0x800000u, static_cast<int>(field) - 150};
}

Signed normalized(bool negative, Big magnitude) noexcept {
  return {!magnitude.empty() && negative, magnitude};
}

int compare_signed(const Signed& left, const Signed& right) noexcept {
  if (left.negative != right.negative) {
    return left.negative ? -1 : 1;
  }
  const int magnitude = fixed::compare(left.magnitude, right.magnitude);
  return left.negative ? -magnitude : magnitude;
}

Signed negate(Signed value) noexcept {
  if (!value.magnitude.empty()) {
    value.negative = !value.negative;
  }
  return value;
}

Signed add_signed(const Signed& left, const Signed& right) {
  if (left.negative == right.negative) {
    Big magnitude = left.magnitude;
    fixed::add_assign(magnitude, right.magnitude);
    return normalized(left.negative, magnitude);
  }
  const int order = fixed::compare(left.magnitude, right.magnitude);
  if (order == 0) {
    return {};
  }
  Big magnitude = order > 0 ? left.magnitude : right.magnitude;
  fixed::subtract_assign(magnitude, order > 0 ? right.magnitude : left.magnitude);
  return normalized(order > 0 ? left.negative : right.negative, magnitude);
}

Signed subtract_signed(const Signed& left, const Signed& right) {
  return add_signed(left, negate(right));
}

Big multiply_small(const Big& value, std::uint32_t multiplier) {
  Big result;
  std::uint64_t carry = 0;
  for (std::size_t index = 0; index < result.limb.size(); ++index) {
    const std::uint64_t product = static_cast<std::uint64_t>(value.limb[index]) * multiplier + carry;
    result.limb[index] = static_cast<std::uint32_t>(product);
    carry = product >> 32;
  }
  if (carry != 0) {
    throw std::overflow_error("RoPE fixed-point small product exceeds private capacity");
  }
  return result;
}

Big exact_fixed(std::uint32_t magnitude, unsigned precision) {
  const Binary value = unpack(magnitude);
  if (value.significand == 0) {
    return {};
  }
  const int shift = value.exponent + static_cast<int>(precision);
  if (shift < 0) {
    throw std::overflow_error("RoPE phase lacks fixed-point conversion capacity");
  }
  return fixed::shift_left(Big::from_u64(value.significand), static_cast<unsigned>(shift));
}

std::uint32_t fixed_to_fp32(const Signed& value, unsigned precision) {
  if (value.magnitude.empty()) {
    return 0;
  }
  const int top = static_cast<int>(value.magnitude.bit_width()) - 1 - static_cast<int>(precision);
  const int unit = top >= -126 ? top - 23 : -149;
  const int shift = static_cast<int>(precision) + unit;
  if (shift < 0) {
    throw std::overflow_error("RoPE fixed-point value lacks binary32 conversion capacity");
  }
  return df::quant::detail::binary_to_fp32(
      value.negative ? kSign : 0u,
      fixed::rounded_right(value.magnitude, static_cast<unsigned>(shift)), unit);
}

Interval add_interval(const Interval& left, const Interval& right) {
  return {add_signed(left.lower, right.lower), add_signed(left.upper, right.upper)};
}

Interval negate_interval(const Interval& value) {
  return {negate(value.upper), negate(value.lower)};
}

Interval hull(const Interval& left, const Interval& right) {
  return {compare_signed(left.lower, right.lower) <= 0 ? left.lower : right.lower,
          compare_signed(left.upper, right.upper) >= 0 ? left.upper : right.upper};
}

Interval signed_term(const PositiveInterval& magnitude, bool negative) {
  if (negative) {
    return {normalized(true, magnitude.upper), normalized(true, magnitude.lower)};
  }
  return {normalized(false, magnitude.lower), normalized(false, magnitude.upper)};
}

PositiveInterval reciprocal_small(std::uint32_t denominator, unsigned precision) {
  const Big unit = fixed::one(precision);
  return {fixed::divide_small(unit, denominator, false),
          fixed::divide_small(unit, denominator, true)};
}

PositiveInterval next_scaled_term(const PositiveInterval& term, std::uint32_t numerator,
                                  std::uint32_t denominator) {
  return {fixed::divide_small(multiply_small(term.lower, numerator), denominator, false),
          fixed::divide_small(multiply_small(term.upper, numerator), denominator, true)};
}

// Alternation brackets both atan and Taylor remainders by the first omitted term.
// The explicit limits follow from ratios below 1/25 for Machin and below 1/2 after
// the first reduced Taylor step; reaching a limit indicates an implementation fault.
PositiveInterval atan_reciprocal(std::uint32_t reciprocal, unsigned precision) {
  PositiveInterval term = reciprocal_small(reciprocal, precision);
  Interval total = signed_term(term, false);
  const std::uint32_t square = reciprocal * reciprocal;
  const unsigned limit = precision / 4 + 4;
  for (unsigned index = 0; index < limit; ++index) {
    const std::uint32_t odd = 2 * index + 1;
    const std::uint32_t next_odd = odd + 2;
    const PositiveInterval next = next_scaled_term(term, odd, square * next_odd);
    const Interval omitted = signed_term(next, (index & 1u) == 0);
    if (next.upper.bit_width() <= 1) {
      const Interval result = hull(total, add_interval(total, omitted));
      if (result.lower.negative || result.upper.negative) {
        throw std::runtime_error("RoPE Machin interval lost positivity");
      }
      return {result.lower.magnitude, result.upper.magnitude};
    }
    total = add_interval(total, omitted);
    term = next;
  }
  throw std::runtime_error("RoPE Machin series did not converge within its bound");
}

PositiveInterval pi_interval(unsigned precision) {
  const PositiveInterval fifth = atan_reciprocal(5, precision);
  const PositiveInterval two_thirty_ninth = atan_reciprocal(239, precision);
  const Signed lower = subtract_signed(normalized(false, multiply_small(fifth.lower, 16)),
                                       normalized(false, multiply_small(two_thirty_ninth.upper, 4)));
  const Signed upper = subtract_signed(normalized(false, multiply_small(fifth.upper, 16)),
                                       normalized(false, multiply_small(two_thirty_ninth.lower, 4)));
  if (lower.negative || upper.negative || compare_signed(lower, upper) > 0) {
    throw std::runtime_error("RoPE Machin identity produced an invalid interval");
  }
  return {lower.magnitude, upper.magnitude};
}

std::uint64_t nearest_integer(const Big& value, unsigned precision) {
  return fixed::rounded_right(value, precision);
}

PositiveInterval square_point(const Big& value, unsigned precision) {
  return {fixed::multiply_fixed(value, value, precision, false),
          fixed::multiply_fixed(value, value, precision, true)};
}

PositiveInterval next_taylor_term(const PositiveInterval& term, const PositiveInterval& square,
                                  std::uint32_t denominator, unsigned precision) {
  return {fixed::divide_small(
              fixed::multiply_fixed(term.lower, square.lower, precision, false), denominator,
              false),
          fixed::divide_small(
              fixed::multiply_fixed(term.upper, square.upper, precision, true), denominator,
              true)};
}

Interval taylor_point(const Signed& value, bool cosine, unsigned precision) {
  const PositiveInterval square = square_point(value.magnitude, precision);
  PositiveInterval term = cosine ? PositiveInterval{fixed::one(precision), fixed::one(precision)}
                                 : PositiveInterval{value.magnitude, value.magnitude};
  Interval total = signed_term(term, false);
  const unsigned limit = precision + 8;
  for (unsigned index = 0; index < limit; ++index) {
    const std::uint32_t denominator = cosine
        ? static_cast<std::uint32_t>((2 * index + 1) * (2 * index + 2))
        : static_cast<std::uint32_t>((2 * index + 2) * (2 * index + 3));
    const PositiveInterval next = next_taylor_term(term, square, denominator, precision);
    const Interval omitted = signed_term(next, (index & 1u) == 0);
    if (next.upper.bit_width() <= 1) {
      Interval result = hull(total, add_interval(total, omitted));
      if (!cosine && value.negative) {
        result = negate_interval(result);
      }
      return result;
    }
    total = add_interval(total, omitted);
    term = next;
  }
  throw std::runtime_error("RoPE Taylor series did not converge within its bound");
}

Interval reduced_sine(const Interval& reduced, unsigned precision) {
  const Interval lower = taylor_point(reduced.lower, false, precision);
  const Interval upper = taylor_point(reduced.upper, false, precision);
  return {lower.lower, upper.upper};
}

Interval reduced_cosine(const Interval& reduced, unsigned precision) {
  const Interval at_lower = taylor_point(reduced.lower, true, precision);
  const Interval at_upper = taylor_point(reduced.upper, true, precision);
  const Signed lower = compare_signed(at_lower.lower, at_upper.lower) <= 0
                           ? at_lower.lower
                           : at_upper.lower;
  Signed upper;
  if (compare_signed(reduced.lower, {}) <= 0 && compare_signed(reduced.upper, {}) >= 0) {
    upper = normalized(false, fixed::one(precision));
  } else if (fixed::compare(reduced.lower.magnitude, reduced.upper.magnitude) <= 0) {
    upper = at_lower.upper;
  } else {
    upper = at_upper.upper;
  }
  return {lower, upper};
}

Interval restore_cosine(std::uint64_t quadrant, const Interval& sine, const Interval& cosine) {
  switch (quadrant & 3u) {
    case 0: return cosine;
    case 1: return negate_interval(sine);
    case 2: return negate_interval(cosine);
    default: return sine;
  }
}

Interval restore_sine(std::uint64_t quadrant, const Interval& sine, const Interval& cosine) {
  switch (quadrant & 3u) {
    case 0: return sine;
    case 1: return cosine;
    case 2: return negate_interval(sine);
    default: return negate_interval(cosine);
  }
}

void require_phase(std::uint32_t bits) {
  const std::uint32_t magnitude = bits & kMagnitude;
  if (magnitude >= kInf || (magnitude != 0 && (bits & kSign) != 0) || magnitude >= kPhaseLimit) {
    throw std::invalid_argument("RoPE phase must be finite and in [0, 2^20)");
  }
}

RopeSinCosBounds certify(std::uint32_t phase_bits, unsigned precision) {
  if ((phase_bits & kMagnitude) == 0) {
    return {true, kOne, kOne, phase_bits, phase_bits};
  }
  const Big phase = exact_fixed(phase_bits, precision);
  const PositiveInterval pi = pi_interval(precision);
  const Big twice_phase = multiply_small(phase, 2);
  const Big quotient_lower = fixed::divide_fixed(twice_phase, pi.upper, precision, false);
  const Big quotient_upper = fixed::divide_fixed(twice_phase, pi.lower, precision, true);
  const std::uint64_t lower_quadrant = nearest_integer(quotient_lower, precision);
  const std::uint64_t upper_quadrant = nearest_integer(quotient_upper, precision);
  if (lower_quadrant != upper_quadrant || lower_quadrant > 0xFFFFFFFFu) {
    return {false, 0, 0, 0, 0};
  }

  const auto quadrant = static_cast<std::uint32_t>(lower_quadrant);
  const Big half_pi_lower = fixed::shift_right(pi.lower, 1);
  Big half_pi_upper = fixed::shift_right(pi.upper, 1);
  if (pi.upper.bit(0)) {
    fixed::add_small(half_pi_upper, 1);
  }
  const Signed product_lower = normalized(false, multiply_small(half_pi_lower, quadrant));
  const Signed product_upper = normalized(false, multiply_small(half_pi_upper, quadrant));
  const Signed exact_phase = normalized(false, phase);
  const Interval reduced{subtract_signed(exact_phase, product_upper),
                         subtract_signed(exact_phase, product_lower)};
  const Big quarter_pi = fixed::shift_right(pi.lower, 2);
  const Signed negative_limit = normalized(true, quarter_pi);
  const Signed positive_limit = normalized(false, quarter_pi);
  if (compare_signed(reduced.lower, negative_limit) < 0 ||
      compare_signed(reduced.upper, positive_limit) > 0) {
    return {false, 0, 0, 0, 0};
  }

  const Interval sine = reduced_sine(reduced, precision);
  const Interval cosine = reduced_cosine(reduced, precision);
  const Interval restored_cosine = restore_cosine(quadrant, sine, cosine);
  const Interval restored_sine = restore_sine(quadrant, sine, cosine);
  return {true,
          fixed_to_fp32(restored_cosine.lower, precision),
          fixed_to_fp32(restored_cosine.upper, precision),
          fixed_to_fp32(restored_sine.lower, precision),
          fixed_to_fp32(restored_sine.upper, precision)};
}

}  // namespace

const std::array<std::uint32_t, kRopePairs>& rope_frequencies(RopeProfile profile) {
  switch (profile) {
    case RopeProfile::kBase: return kBaseFrequencies;
    case RopeProfile::kYarn: return kYarnFrequencies;
  }
  throw std::invalid_argument("RoPE profile is outside the fixed model domain");
}

RopeSinCosBounds rope_sincos_bounds(std::uint32_t phase_bits, unsigned precision) {
  require_phase(phase_bits);
  if (!fixed::valid_precision(precision)) {
    throw std::invalid_argument("RoPE precision must be 192 doubled through 12288");
  }
  return certify(phase_bits, precision);
}

RopeSinCos rope_sincos(std::uint32_t phase_bits, unsigned max_precision) {
  require_phase(phase_bits);
  if (max_precision == 0 || max_precision > fixed::kMaximumPrecision) {
    throw std::invalid_argument("RoPE certification budget must be between 1 and 12288");
  }
  if (max_precision < fixed::kInitialPrecision) {
    throw std::runtime_error("RoPE sine/cosine rounding interval did not converge");
  }
  for (unsigned precision = fixed::kInitialPrecision; precision <= max_precision;) {
    const RopeSinCosBounds bounds = certify(phase_bits, precision);
    if (bounds.reduced && bounds.cos_lower_bits == bounds.cos_upper_bits &&
        bounds.sin_lower_bits == bounds.sin_upper_bits) {
      return {bounds.cos_lower_bits, bounds.sin_lower_bits};
    }
    if (precision > max_precision / 2) {
      break;
    }
    precision *= 2;
  }
  throw std::runtime_error("RoPE sine/cosine rounding interval did not converge");
}

}  // namespace df::core::detail
