#include "df/core/mhc.h"

#include "../quant/detail.h"
#include "mhc_detail.h"
#include "router_detail.h"
#include "router_fixed.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// Production scalar mHC / RMSNorm core under docs/BLOCK.md section 1 (P0036, D0028).
// The ordinary entries and the private observing entries share every core here. A
// core validates all metadata, storage separation and input encodings before it
// evaluates, keeps every variable-length stage in the caller workspace, and commits
// the formal output and observations only after the whole numeric path succeeded.
namespace df::core {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kTwo = 0x40000000u;

// Correctly rounded binary32 encodings of the MODEL section 2.8 decimals.
constexpr std::uint32_t kNormEpsilonBits = 0x1E3CE508u;
constexpr std::uint32_t kHcEpsilonBits = 0x358637BDu;

constexpr unsigned kCertificationBits = 12288;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr std::size_t kSplitIterations = kMhcIterations - 1;
constexpr std::size_t kSplitTraceSpans = 16;

const char* const kCertificationMessage =
    "mHC certification precision must be 192 doubled through 12288";
const char* const kSplitTraceMessage = "mHC split trace capacity is smaller than its stage";

using ConstBytes = std::span<const std::byte>;
using MutableBytes = std::span<std::byte>;

bool is_finite(std::uint32_t bits) noexcept {
  return (bits & kMagnitude) < kInf;
}

void require_finite(std::uint32_t bits, const char* message) {
  if (!is_finite(bits)) {
    throw std::invalid_argument(message);
  }
}

std::uint32_t add_checked(std::uint32_t left, std::uint32_t right, const char* message) {
  const std::uint32_t result = df::quant::detail::add_fp32(left, right);
  require_finite(result, message);
  return result;
}

std::uint32_t subtract_checked(std::uint32_t left, std::uint32_t right, const char* message) {
  const std::uint32_t result = df::quant::detail::add_fp32(left, right ^ kSign);
  require_finite(result, message);
  return result;
}

std::uint32_t multiply_checked(std::uint32_t left, std::uint32_t right, const char* message) {
  const std::uint32_t result = df::quant::detail::multiply_finite(left, right);
  require_finite(result, message);
  return result;
}

std::uint32_t require_positive(std::uint32_t bits, const char* message) {
  if ((bits & kSign) != 0 || (bits & kMagnitude) == 0 || (bits & kMagnitude) >= kInf) {
    throw std::invalid_argument(message);
  }
  return bits;
}

std::uint32_t divide_checked(std::uint32_t numerator, std::uint32_t denominator,
                             const char* message) {
  require_positive(denominator, message);
  const std::uint32_t result = detail::divide_fp32(numerator, denominator);
  require_finite(result, message);
  return result;
}

std::uint32_t integer_bits(std::size_t value) noexcept {
  return df::quant::detail::binary_to_fp32(0, static_cast<std::uint64_t>(value), 0);
}

std::uint32_t widen(std::uint16_t bits) noexcept {
  return static_cast<std::uint32_t>(bits) << 16;
}

int compare_finite(std::uint32_t left, std::uint32_t right) noexcept {
  const std::uint32_t left_magnitude = left & kMagnitude;
  const std::uint32_t right_magnitude = right & kMagnitude;
  if (left_magnitude == 0 && right_magnitude == 0) {
    return 0;
  }
  const bool left_negative = (left >> 31) != 0;
  const bool right_negative = (right >> 31) != 0;
  if (left_negative != right_negative) {
    return left_negative ? -1 : 1;
  }
  if (left_magnitude == right_magnitude) {
    return 0;
  }
  const int order = left_magnitude < right_magnitude ? -1 : 1;
  return left_negative ? -order : order;
}

std::size_t checked_product(std::size_t left, std::size_t right, const char* message) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

void require_capacity(std::size_t have, std::size_t need, const char* message) {
  if (have < need) {
    throw std::invalid_argument(message);
  }
}

template <class T, std::size_t Extent>
void check_span(std::span<T, Extent> values) {
  detail::check_mhc_range(reinterpret_cast<std::uintptr_t>(values.data()), values.size(),
                          sizeof(T));
}

void require_finite_bf16(std::span<const std::uint16_t> values, const char* message) {
  for (const std::uint16_t bits : values) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values, const char* message) {
  for (const std::uint32_t bits : values) {
    if (!is_finite(bits)) {
      throw std::invalid_argument(message);
    }
  }
}

void require_pairwise(const MutableBytes* writes, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      df::quant::detail::require_disjoint(writes[j], writes[j].size(), writes[i], writes[i].size());
    }
  }
}

void require_disjoint_from_reads(const ConstBytes* reads, std::size_t read_count,
                                 const MutableBytes* writes, std::size_t write_count) {
  for (std::size_t w = 0; w < write_count; ++w) {
    for (std::size_t r = 0; r < read_count; ++r) {
      df::quant::detail::require_disjoint(reads[r], reads[r].size(), writes[w], writes[w].size());
    }
  }
}

void require_separate(const MutableBytes* left, std::size_t left_count, const MutableBytes* right,
                      std::size_t right_count) {
  for (std::size_t l = 0; l < left_count; ++l) {
    for (std::size_t r = 0; r < right_count; ++r) {
      df::quant::detail::require_disjoint(left[l], left[l].size(), right[r], right[r].size());
    }
  }
}

// Every split/Sinkhorn stage fits fixed automatic storage: the projections and the
// coefficients depend only on the fixed H and T dimensions.
struct SplitStorage {
  std::array<std::uint32_t, kMhcCopies> pre{};
  std::array<std::uint32_t, kMhcCopies> post{};
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> comb{};
  std::array<std::uint32_t, kMhcCopies> pre_logits{};
  std::array<std::uint32_t, kMhcCopies> pre_sigmoid{};
  std::array<std::uint32_t, kMhcCopies> post_logits{};
  std::array<std::uint32_t, kMhcCopies> post_sigmoid{};
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> comb_logits{};
  std::array<std::uint32_t, kMhcCopies> row_max{};
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> shifted{};
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> exp{};
  std::array<std::uint32_t, kMhcCopies> initial_row_den{};
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> softmax{};
  std::array<std::uint32_t, kMhcCopies> initial_column_den{};
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> initial_comb{};
  std::array<std::uint32_t, kSplitIterations * kMhcCopies> iteration_row_den{};
  std::array<std::uint32_t, kSplitIterations * kMhcCopies * kMhcCopies> iteration_row_comb{};
  std::array<std::uint32_t, kSplitIterations * kMhcCopies> iteration_column_den{};
  std::array<std::uint32_t, kSplitIterations * kMhcCopies * kMhcCopies> iteration_column_comb{};
};

void check_split_trace_addresses(const detail::SplitSinkhornTrace& trace) {
  check_span(trace.pre_logits_bits);
  check_span(trace.pre_sigmoid_bits);
  check_span(trace.post_logits_bits);
  check_span(trace.post_sigmoid_bits);
  check_span(trace.comb_logits_bits);
  check_span(trace.row_max_bits);
  check_span(trace.shifted_bits);
  check_span(trace.exp_bits);
  check_span(trace.initial_row_denominators_bits);
  check_span(trace.softmax_bits);
  check_span(trace.initial_column_denominators_bits);
  check_span(trace.initial_comb_bits);
  check_span(trace.iteration_row_denominators_bits);
  check_span(trace.iteration_row_comb_bits);
  check_span(trace.iteration_column_denominators_bits);
  check_span(trace.iteration_column_comb_bits);
}

void validate_split_trace(const detail::SplitSinkhornTrace& trace) {
  require_capacity(trace.pre_logits_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.pre_sigmoid_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.post_logits_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.post_sigmoid_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.comb_logits_bits.size(), kMhcCopies * kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.row_max_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.shifted_bits.size(), kMhcCopies * kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.exp_bits.size(), kMhcCopies * kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.initial_row_denominators_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.softmax_bits.size(), kMhcCopies * kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.initial_column_denominators_bits.size(), kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.initial_comb_bits.size(), kMhcCopies * kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.iteration_row_denominators_bits.size(), kSplitIterations * kMhcCopies,
                   kSplitTraceMessage);
  require_capacity(trace.iteration_row_comb_bits.size(),
                   kSplitIterations * kMhcCopies * kMhcCopies, kSplitTraceMessage);
  require_capacity(trace.iteration_column_denominators_bits.size(), kSplitIterations * kMhcCopies,
                   kSplitTraceMessage);
  require_capacity(trace.iteration_column_comb_bits.size(),
                   kSplitIterations * kMhcCopies * kMhcCopies, kSplitTraceMessage);
}

// Collects the complete trace spans and their written prefixes so one place defines
// what a storage preflight compares. The prefix is always the effective stage width.
void fill_split_spans(const detail::SplitSinkhornTrace& trace, std::size_t offset,
                      MutableBytes* fulls, MutableBytes* prefixes) {
  fulls[offset + 0] = std::as_writable_bytes(trace.pre_logits_bits);
  fulls[offset + 1] = std::as_writable_bytes(trace.pre_sigmoid_bits);
  fulls[offset + 2] = std::as_writable_bytes(trace.post_logits_bits);
  fulls[offset + 3] = std::as_writable_bytes(trace.post_sigmoid_bits);
  fulls[offset + 4] = std::as_writable_bytes(trace.comb_logits_bits);
  fulls[offset + 5] = std::as_writable_bytes(trace.row_max_bits);
  fulls[offset + 6] = std::as_writable_bytes(trace.shifted_bits);
  fulls[offset + 7] = std::as_writable_bytes(trace.exp_bits);
  fulls[offset + 8] = std::as_writable_bytes(trace.initial_row_denominators_bits);
  fulls[offset + 9] = std::as_writable_bytes(trace.softmax_bits);
  fulls[offset + 10] = std::as_writable_bytes(trace.initial_column_denominators_bits);
  fulls[offset + 11] = std::as_writable_bytes(trace.initial_comb_bits);
  fulls[offset + 12] = std::as_writable_bytes(trace.iteration_row_denominators_bits);
  fulls[offset + 13] = std::as_writable_bytes(trace.iteration_row_comb_bits);
  fulls[offset + 14] = std::as_writable_bytes(trace.iteration_column_denominators_bits);
  fulls[offset + 15] = std::as_writable_bytes(trace.iteration_column_comb_bits);

  prefixes[offset + 0] = std::as_writable_bytes(trace.pre_logits_bits.first(kMhcCopies));
  prefixes[offset + 1] = std::as_writable_bytes(trace.pre_sigmoid_bits.first(kMhcCopies));
  prefixes[offset + 2] = std::as_writable_bytes(trace.post_logits_bits.first(kMhcCopies));
  prefixes[offset + 3] = std::as_writable_bytes(trace.post_sigmoid_bits.first(kMhcCopies));
  prefixes[offset + 4] =
      std::as_writable_bytes(trace.comb_logits_bits.first(kMhcCopies * kMhcCopies));
  prefixes[offset + 5] = std::as_writable_bytes(trace.row_max_bits.first(kMhcCopies));
  prefixes[offset + 6] = std::as_writable_bytes(trace.shifted_bits.first(kMhcCopies * kMhcCopies));
  prefixes[offset + 7] = std::as_writable_bytes(trace.exp_bits.first(kMhcCopies * kMhcCopies));
  prefixes[offset + 8] =
      std::as_writable_bytes(trace.initial_row_denominators_bits.first(kMhcCopies));
  prefixes[offset + 9] = std::as_writable_bytes(trace.softmax_bits.first(kMhcCopies * kMhcCopies));
  prefixes[offset + 10] =
      std::as_writable_bytes(trace.initial_column_denominators_bits.first(kMhcCopies));
  prefixes[offset + 11] =
      std::as_writable_bytes(trace.initial_comb_bits.first(kMhcCopies * kMhcCopies));
  prefixes[offset + 12] = std::as_writable_bytes(
      trace.iteration_row_denominators_bits.first(kSplitIterations * kMhcCopies));
  prefixes[offset + 13] = std::as_writable_bytes(
      trace.iteration_row_comb_bits.first(kSplitIterations * kMhcCopies * kMhcCopies));
  prefixes[offset + 14] = std::as_writable_bytes(
      trace.iteration_column_denominators_bits.first(kSplitIterations * kMhcCopies));
  prefixes[offset + 15] = std::as_writable_bytes(
      trace.iteration_column_comb_bits.first(kSplitIterations * kMhcCopies * kMhcCopies));
}

void commit_split(const SplitStorage& storage, const detail::SplitSinkhornTrace& trace) {
  std::copy(storage.pre_logits.begin(), storage.pre_logits.end(), trace.pre_logits_bits.begin());
  std::copy(storage.pre_sigmoid.begin(), storage.pre_sigmoid.end(), trace.pre_sigmoid_bits.begin());
  std::copy(storage.post_logits.begin(), storage.post_logits.end(), trace.post_logits_bits.begin());
  std::copy(storage.post_sigmoid.begin(), storage.post_sigmoid.end(),
            trace.post_sigmoid_bits.begin());
  std::copy(storage.comb_logits.begin(), storage.comb_logits.end(),
            trace.comb_logits_bits.begin());
  std::copy(storage.row_max.begin(), storage.row_max.end(), trace.row_max_bits.begin());
  std::copy(storage.shifted.begin(), storage.shifted.end(), trace.shifted_bits.begin());
  std::copy(storage.exp.begin(), storage.exp.end(), trace.exp_bits.begin());
  std::copy(storage.initial_row_den.begin(), storage.initial_row_den.end(),
            trace.initial_row_denominators_bits.begin());
  std::copy(storage.softmax.begin(), storage.softmax.end(), trace.softmax_bits.begin());
  std::copy(storage.initial_column_den.begin(), storage.initial_column_den.end(),
            trace.initial_column_denominators_bits.begin());
  std::copy(storage.initial_comb.begin(), storage.initial_comb.end(),
            trace.initial_comb_bits.begin());
  std::copy(storage.iteration_row_den.begin(), storage.iteration_row_den.end(),
            trace.iteration_row_denominators_bits.begin());
  std::copy(storage.iteration_row_comb.begin(), storage.iteration_row_comb.end(),
            trace.iteration_row_comb_bits.begin());
  std::copy(storage.iteration_column_den.begin(), storage.iteration_column_den.end(),
            trace.iteration_column_denominators_bits.begin());
  std::copy(storage.iteration_column_comb.begin(), storage.iteration_column_comb.end(),
            trace.iteration_column_comb_bits.begin());
}

// Runs the split, sigmoid and finite Sinkhorn rounds on validated inputs. Every stage
// is finite-checked as it is produced, and every denominator is positive before a
// division; the stages stay in fixed private storage.
void compute_split(std::span<const std::uint32_t> mixes, std::span<const std::uint32_t> scale,
                   std::span<const std::uint32_t> base, unsigned certification_bits,
                   SplitStorage& storage) {
  for (std::size_t j = 0; j < kMhcCopies; ++j) {
    const std::uint32_t logit = add_checked(
        multiply_checked(mixes[j], scale[0], "pre logit product"), base[j], "pre logit");
    const std::uint32_t sigmoid = detail::mhc_sigmoid(logit, certification_bits);
    require_finite(sigmoid, "sigmoid result");
    storage.pre_logits[j] = logit;
    storage.pre_sigmoid[j] = sigmoid;
    storage.pre[j] = add_checked(sigmoid, kHcEpsilonBits, "pre coefficient");
  }
  for (std::size_t j = 0; j < kMhcCopies; ++j) {
    const std::uint32_t logit =
        add_checked(multiply_checked(mixes[kMhcCopies + j], scale[1], "post logit product"),
                    base[kMhcCopies + j], "post logit");
    const std::uint32_t sigmoid = detail::mhc_sigmoid(logit, certification_bits);
    require_finite(sigmoid, "sigmoid result");
    storage.post_logits[j] = logit;
    storage.post_sigmoid[j] = sigmoid;
    storage.post[j] = multiply_checked(sigmoid, kTwo, "post coefficient");
  }
  for (std::size_t j = 0; j < kMhcCopies; ++j) {
    for (std::size_t k = 0; k < kMhcCopies; ++k) {
      const std::size_t index = 2 * kMhcCopies + j * kMhcCopies + k;
      storage.comb_logits[j * kMhcCopies + k] = add_checked(
          multiply_checked(mixes[index], scale[2], "comb logit product"), base[index],
          "comb logit");
    }
  }
  storage.comb = storage.comb_logits;

  for (std::size_t j = 0; j < kMhcCopies; ++j) {
    std::size_t maximum = 0;
    for (std::size_t k = 1; k < kMhcCopies; ++k) {
      if (compare_finite(storage.comb[j * kMhcCopies + k],
                         storage.comb[j * kMhcCopies + maximum]) > 0) {
        maximum = k;
      }
    }
    storage.row_max[j] = storage.comb[j * kMhcCopies + maximum];
    std::uint32_t row_sum = 0;
    for (std::size_t k = 0; k < kMhcCopies; ++k) {
      const std::uint32_t difference =
          subtract_checked(storage.comb[j * kMhcCopies + k], storage.row_max[j],
                           "shifted comb logit");
      storage.shifted[j * kMhcCopies + k] = difference;
      const std::uint32_t value = detail::mhc_exp(difference, certification_bits);
      require_finite(value, "exponential result");
      storage.exp[j * kMhcCopies + k] = value;
      row_sum = add_checked(row_sum, value, "initial row denominator");
    }
    const std::uint32_t denominator = require_positive(row_sum, "initial row denominator");
    storage.initial_row_den[j] = denominator;
    for (std::size_t k = 0; k < kMhcCopies; ++k) {
      const std::uint32_t quotient =
          divide_checked(storage.exp[j * kMhcCopies + k], denominator, "softmax quotient");
      const std::uint32_t updated = add_checked(quotient, kHcEpsilonBits, "softmax coefficient");
      storage.comb[j * kMhcCopies + k] = updated;
      storage.softmax[j * kMhcCopies + k] = updated;
    }
  }

  for (std::size_t k = 0; k < kMhcCopies; ++k) {
    std::uint32_t column_sum = 0;
    for (std::size_t j = 0; j < kMhcCopies; ++j) {
      column_sum =
          add_checked(column_sum, storage.comb[j * kMhcCopies + k], "initial column denominator");
    }
    const std::uint32_t denominator = require_positive(
        add_checked(column_sum, kHcEpsilonBits, "initial column denominator"),
        "initial column denominator");
    storage.initial_column_den[k] = denominator;
    for (std::size_t j = 0; j < kMhcCopies; ++j) {
      const std::uint32_t updated = divide_checked(storage.comb[j * kMhcCopies + k], denominator,
                                                   "initial column coefficient");
      storage.comb[j * kMhcCopies + k] = updated;
      storage.initial_comb[j * kMhcCopies + k] = updated;
    }
  }

  for (std::size_t iteration = 0; iteration < kSplitIterations; ++iteration) {
    for (std::size_t j = 0; j < kMhcCopies; ++j) {
      std::uint32_t row_sum = 0;
      for (std::size_t k = 0; k < kMhcCopies; ++k) {
        row_sum = add_checked(row_sum, storage.comb[j * kMhcCopies + k], "row denominator");
      }
      const std::uint32_t denominator =
          require_positive(add_checked(row_sum, kHcEpsilonBits, "row denominator"),
                           "row denominator");
      storage.iteration_row_den[iteration * kMhcCopies + j] = denominator;
      for (std::size_t k = 0; k < kMhcCopies; ++k) {
        storage.comb[j * kMhcCopies + k] =
            divide_checked(storage.comb[j * kMhcCopies + k], denominator, "row coefficient");
      }
    }
    for (std::size_t index = 0; index < kMhcCopies * kMhcCopies; ++index) {
      storage.iteration_row_comb[iteration * kMhcCopies * kMhcCopies + index] = storage.comb[index];
    }
    for (std::size_t k = 0; k < kMhcCopies; ++k) {
      std::uint32_t column_sum = 0;
      for (std::size_t j = 0; j < kMhcCopies; ++j) {
        column_sum = add_checked(column_sum, storage.comb[j * kMhcCopies + k], "column denominator");
      }
      const std::uint32_t denominator =
          require_positive(add_checked(column_sum, kHcEpsilonBits, "column denominator"),
                           "column denominator");
      storage.iteration_column_den[iteration * kMhcCopies + k] = denominator;
      for (std::size_t j = 0; j < kMhcCopies; ++j) {
        storage.comb[j * kMhcCopies + k] =
            divide_checked(storage.comb[j * kMhcCopies + k], denominator, "column coefficient");
      }
    }
    for (std::size_t index = 0; index < kMhcCopies * kMhcCopies; ++index) {
      storage.iteration_column_comb[iteration * kMhcCopies * kMhcCopies + index] =
          storage.comb[index];
    }
  }
}

HcMixes split_core(std::span<const std::uint32_t> mixes, std::span<const std::uint32_t> scale,
                   std::span<const std::uint32_t> base, const detail::SplitSinkhornTrace* trace,
                   unsigned certification_bits) {
  const detail::SplitSinkhornTrace snapshot =
      trace != nullptr ? *trace : detail::SplitSinkhornTrace{};
  check_span(mixes);
  check_span(scale);
  check_span(base);
  if (mixes.size() != kMhcMixCount) {
    throw std::invalid_argument("mixes length must be (2+H)*H");
  }
  if (scale.size() != 3) {
    throw std::invalid_argument("scale length must be 3");
  }
  if (base.size() != kMhcMixCount) {
    throw std::invalid_argument("base length must be (2+H)*H");
  }
  if (trace != nullptr) {
    check_split_trace_addresses(snapshot);
    validate_split_trace(snapshot);
  }
  if (certification_bits != 0 && !detail::fixed::valid_precision(certification_bits)) {
    throw std::invalid_argument(kCertificationMessage);
  }

  std::array<ConstBytes, 3> reads{std::as_bytes(mixes), std::as_bytes(scale), std::as_bytes(base)};
  std::array<MutableBytes, kSplitTraceSpans> prefixes{};
  std::array<MutableBytes, kSplitTraceSpans> fulls{};
  if (trace != nullptr) {
    fill_split_spans(snapshot, 0, fulls.data(), prefixes.data());
    require_disjoint_from_reads(reads.data(), reads.size(), prefixes.data(), kSplitTraceSpans);
    require_pairwise(prefixes.data(), kSplitTraceSpans);
    require_pairwise(fulls.data(), kSplitTraceSpans);
  }

  require_finite_fp32(mixes, "mixes");
  require_finite_fp32(scale, "scale");
  require_finite_fp32(base, "base");

  SplitStorage storage;
  compute_split(mixes, scale, base, certification_bits, storage);
  HcMixes result;
  result.pre_bits = storage.pre;
  result.post_bits = storage.post;
  result.comb_bits = storage.comb;
  if (trace != nullptr) {
    commit_split(storage, snapshot);
  }
  return result;
}

HcMixes mixes_core(std::span<const std::uint16_t> residual, HcParams params,
                   const detail::HcMixesTrace* trace, unsigned certification_bits) {
  const HcParams params_snapshot = params;
  const detail::HcMixesTrace snapshot =
      trace != nullptr ? *trace : detail::HcMixesTrace{};
  check_span(residual);
  check_span(params_snapshot.fn_bits);
  check_span(params_snapshot.scale_bits);
  check_span(params_snapshot.base_bits);

  const std::size_t dim = params_snapshot.dim;
  if (dim == 0) {
    throw std::invalid_argument("dim must be positive");
  }
  if (dim > kStatisticLimit / kMhcCopies) {
    throw std::invalid_argument("dim must be positive with H*D at most 2**24");
  }
  const std::size_t length = kMhcCopies * dim;
  if (params_snapshot.scale_bits.size() != 3) {
    throw std::invalid_argument("scale length must be 3");
  }
  if (params_snapshot.base_bits.size() != kMhcMixCount) {
    throw std::invalid_argument("base length must be (2+H)*H");
  }
  const std::size_t fn_count =
      checked_product(kMhcMixCount, length, "fn length must be (2+H)*H*H*D");
  if (params_snapshot.fn_bits.size() != fn_count) {
    throw std::invalid_argument("fn length must be (2+H)*H*H*D");
  }
  if (residual.size() != length) {
    throw std::invalid_argument("residual length must be H*D");
  }

  std::array<ConstBytes, 4> reads{std::as_bytes(residual), std::as_bytes(params_snapshot.fn_bits),
                                  std::as_bytes(params_snapshot.scale_bits),
                                  std::as_bytes(params_snapshot.base_bits)};
  std::array<MutableBytes, 21> prefixes{};
  std::array<MutableBytes, 21> fulls{};
  std::size_t write_count = 0;
  if (trace != nullptr) {
    check_span(snapshot.mean_bits);
    check_span(snapshot.denominator_bits);
    check_span(snapshot.inverse_bits);
    check_span(snapshot.linear_bits);
    check_span(snapshot.mixes_bits);
    check_split_trace_addresses(snapshot.split);
    require_capacity(snapshot.mean_bits.size(), 1, "mHC mixes trace capacity is smaller than its stage");
    require_capacity(snapshot.denominator_bits.size(), 1,
                     "mHC mixes trace capacity is smaller than its stage");
    require_capacity(snapshot.inverse_bits.size(), 1,
                     "mHC mixes trace capacity is smaller than its stage");
    require_capacity(snapshot.linear_bits.size(), kMhcMixCount,
                     "mHC mixes trace capacity is smaller than its stage");
    require_capacity(snapshot.mixes_bits.size(), kMhcMixCount,
                     "mHC mixes trace capacity is smaller than its stage");
    validate_split_trace(snapshot.split);

    fulls[write_count] = std::as_writable_bytes(snapshot.mean_bits);
    prefixes[write_count++] = std::as_writable_bytes(snapshot.mean_bits.first(1));
    fulls[write_count] = std::as_writable_bytes(snapshot.denominator_bits);
    prefixes[write_count++] = std::as_writable_bytes(snapshot.denominator_bits.first(1));
    fulls[write_count] = std::as_writable_bytes(snapshot.inverse_bits);
    prefixes[write_count++] = std::as_writable_bytes(snapshot.inverse_bits.first(1));
    fulls[write_count] = std::as_writable_bytes(snapshot.linear_bits);
    prefixes[write_count++] = std::as_writable_bytes(snapshot.linear_bits.first(kMhcMixCount));
    fulls[write_count] = std::as_writable_bytes(snapshot.mixes_bits);
    prefixes[write_count++] = std::as_writable_bytes(snapshot.mixes_bits.first(kMhcMixCount));
    fill_split_spans(snapshot.split, write_count, fulls.data(), prefixes.data());
    write_count += kSplitTraceSpans;

    require_disjoint_from_reads(reads.data(), reads.size(), prefixes.data(), write_count);
    require_pairwise(prefixes.data(), write_count);
    require_pairwise(fulls.data(), write_count);
  }
  if (certification_bits != 0 && !detail::fixed::valid_precision(certification_bits)) {
    throw std::invalid_argument(kCertificationMessage);
  }

  require_finite_bf16(residual, "residual");
  require_finite_fp32(params_snapshot.fn_bits, "fn");
  require_finite_fp32(params_snapshot.scale_bits, "scale");
  require_finite_fp32(params_snapshot.base_bits, "base");

  std::uint32_t square_sum = 0;
  for (std::size_t index = 0; index < length; ++index) {
    const std::uint32_t value = widen(residual[index]);
    square_sum = add_checked(square_sum, multiply_checked(value, value, "squared residual"),
                             "squared-residual prefix sum");
  }
  const std::uint32_t mean = divide_checked(square_sum, integer_bits(length), "mean");
  const std::uint32_t denominator = add_checked(mean, kNormEpsilonBits, "denominator");
  const std::uint32_t inverse = detail::mhc_rsqrt(denominator);
  require_finite(inverse, "inverse");

  std::array<std::uint32_t, kMhcMixCount> linear{};
  std::array<std::uint32_t, kMhcMixCount> mixes{};
  for (std::size_t row = 0; row < kMhcMixCount; ++row) {
    const std::size_t offset = row * length;
    std::uint32_t accumulator = 0;
    for (std::size_t index = 0; index < length; ++index) {
      const std::uint32_t value = widen(residual[index]);
      accumulator = add_checked(
          accumulator,
          multiply_checked(value, params_snapshot.fn_bits[offset + index], "projection product"),
          "projection prefix sum");
    }
    linear[row] = accumulator;
  }
  for (std::size_t row = 0; row < kMhcMixCount; ++row) {
    mixes[row] = multiply_checked(linear[row], inverse, "mix coefficient");
  }

  SplitStorage storage;
  compute_split(mixes, params_snapshot.scale_bits, params_snapshot.base_bits, certification_bits,
                storage);
  HcMixes result;
  result.pre_bits = storage.pre;
  result.post_bits = storage.post;
  result.comb_bits = storage.comb;
  if (trace != nullptr) {
    snapshot.mean_bits[0] = mean;
    snapshot.denominator_bits[0] = denominator;
    snapshot.inverse_bits[0] = inverse;
    std::copy(linear.begin(), linear.end(), snapshot.linear_bits.begin());
    std::copy(mixes.begin(), mixes.end(), snapshot.mixes_bits.begin());
    commit_split(storage, snapshot.split);
  }
  return result;
}

void rms_norm_core(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
                   RmsNormWorkspace work, std::span<std::uint16_t> out,
                   const detail::RmsNormTrace* trace) {
  const RmsNormWorkspace work_snapshot = work;
  const detail::RmsNormTrace snapshot = trace != nullptr ? *trace : detail::RmsNormTrace{};
  check_span(x);
  check_span(weight);
  check_span(work_snapshot.normalized_bits);
  check_span(work_snapshot.weighted_bits);
  check_span(out);

  if (x.size() != weight.size()) {
    throw std::invalid_argument("weight length must equal input length");
  }
  const std::size_t d = x.size();
  if (d == 0 || d > kStatisticLimit) {
    throw std::invalid_argument("D must be positive and at most 2**24");
  }
  require_capacity(work_snapshot.normalized_bits.size(), d,
                   "RMSNorm workspace capacity is smaller than D");
  require_capacity(work_snapshot.weighted_bits.size(), d,
                   "RMSNorm workspace capacity is smaller than D");
  require_capacity(out.size(), d, "RMSNorm output capacity is smaller than D");

  const auto normalized = work_snapshot.normalized_bits.first(d);
  const auto weighted = work_snapshot.weighted_bits.first(d);
  std::array<ConstBytes, 2> reads{std::as_bytes(x), std::as_bytes(weight)};
  std::array<MutableBytes, 2> workspace_prefixes{std::as_writable_bytes(normalized),
                                                 std::as_writable_bytes(weighted)};
  std::array<MutableBytes, 8> write_prefixes{};
  std::array<MutableBytes, 6> full_outputs{};
  std::size_t write_count = 0;
  std::size_t full_count = 0;
  full_outputs[full_count++] = std::as_writable_bytes(out);
  write_prefixes[write_count++] = std::as_writable_bytes(out.first(d));
  if (trace != nullptr) {
    check_span(snapshot.mean_bits);
    check_span(snapshot.denominator_bits);
    check_span(snapshot.inverse_bits);
    check_span(snapshot.normalized_bits);
    check_span(snapshot.weighted_bits);
    require_capacity(snapshot.mean_bits.size(), 1,
                     "RMSNorm trace capacity is smaller than its stage");
    require_capacity(snapshot.denominator_bits.size(), 1,
                     "RMSNorm trace capacity is smaller than its stage");
    require_capacity(snapshot.inverse_bits.size(), 1,
                     "RMSNorm trace capacity is smaller than its stage");
    require_capacity(snapshot.normalized_bits.size(), d,
                     "RMSNorm trace capacity is smaller than its stage");
    require_capacity(snapshot.weighted_bits.size(), d,
                     "RMSNorm trace capacity is smaller than its stage");

    full_outputs[full_count++] = std::as_writable_bytes(snapshot.mean_bits);
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.denominator_bits);
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.inverse_bits);
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.normalized_bits);
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.weighted_bits);
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.mean_bits.first(1));
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.denominator_bits.first(1));
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.inverse_bits.first(1));
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.normalized_bits.first(d));
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.weighted_bits.first(d));
  }

  require_disjoint_from_reads(reads.data(), reads.size(), workspace_prefixes.data(),
                              workspace_prefixes.size());
  require_pairwise(workspace_prefixes.data(), workspace_prefixes.size());
  require_separate(workspace_prefixes.data(), workspace_prefixes.size(), full_outputs.data(),
                   full_count);
  require_disjoint_from_reads(reads.data(), reads.size(), write_prefixes.data(), write_count);
  require_pairwise(write_prefixes.data(), write_count);
  require_pairwise(full_outputs.data(), full_count);

  require_finite_bf16(x, "input");
  require_finite_bf16(weight, "weight");

  std::uint32_t square_sum = 0;
  for (std::size_t index = 0; index < d; ++index) {
    const std::uint32_t value = widen(x[index]);
    square_sum = add_checked(square_sum, multiply_checked(value, value, "squared input"),
                             "squared-input prefix sum");
  }
  const std::uint32_t mean = divide_checked(square_sum, integer_bits(d), "mean");
  const std::uint32_t denominator = add_checked(mean, kNormEpsilonBits, "denominator");
  const std::uint32_t inverse = detail::mhc_rsqrt(denominator);
  require_finite(inverse, "inverse");
  for (std::size_t index = 0; index < d; ++index) {
    const std::uint32_t norm = multiply_checked(widen(x[index]), inverse, "normalized value");
    const std::uint32_t scaled = multiply_checked(widen(weight[index]), norm, "weighted value");
    normalized[index] = norm;
    weighted[index] = scaled;
  }
  for (std::size_t index = 0; index < d; ++index) {
    out[index] = df::quant::detail::bf16_rne(weighted[index]);
  }
  if (trace != nullptr) {
    snapshot.mean_bits[0] = mean;
    snapshot.denominator_bits[0] = denominator;
    snapshot.inverse_bits[0] = inverse;
    std::copy(normalized.begin(), normalized.end(), snapshot.normalized_bits.begin());
    std::copy(weighted.begin(), weighted.end(), snapshot.weighted_bits.begin());
  }
}

void pre_core(std::span<const std::uint16_t> residual, std::span<const std::uint32_t> pre,
              HcPreWorkspace work, std::span<std::uint16_t> out,
              const detail::HcPreTrace* trace) {
  const HcPreWorkspace work_snapshot = work;
  const detail::HcPreTrace snapshot = trace != nullptr ? *trace : detail::HcPreTrace{};
  check_span(residual);
  check_span(pre);
  check_span(work_snapshot.collapsed_bits);
  check_span(out);

  if (pre.size() != kMhcCopies) {
    throw std::invalid_argument("pre length must be H");
  }
  const std::size_t length = residual.size();
  if (length == 0 || length % kMhcCopies != 0 || length > kStatisticLimit) {
    throw std::invalid_argument("residual length must be a positive multiple of H and at most 2**24");
  }
  const std::size_t d = length / kMhcCopies;
  require_capacity(work_snapshot.collapsed_bits.size(), d,
                   "hc_pre workspace capacity is smaller than D");
  require_capacity(out.size(), d, "hc_pre output capacity is smaller than D");

  const auto collapsed = work_snapshot.collapsed_bits.first(d);
  std::array<ConstBytes, 2> reads{std::as_bytes(residual), std::as_bytes(pre)};
  std::array<MutableBytes, 1> workspace_prefixes{std::as_writable_bytes(collapsed)};
  std::array<MutableBytes, 2> write_prefixes{};
  std::array<MutableBytes, 2> full_outputs{};
  std::size_t write_count = 0;
  std::size_t full_count = 0;
  full_outputs[full_count++] = std::as_writable_bytes(out);
  write_prefixes[write_count++] = std::as_writable_bytes(out.first(d));
  if (trace != nullptr) {
    check_span(snapshot.collapsed_bits);
    require_capacity(snapshot.collapsed_bits.size(), d,
                     "hc_pre trace capacity is smaller than its stage");
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.collapsed_bits);
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.collapsed_bits.first(d));
  }

  require_disjoint_from_reads(reads.data(), reads.size(), workspace_prefixes.data(),
                              workspace_prefixes.size());
  require_pairwise(workspace_prefixes.data(), workspace_prefixes.size());
  require_separate(workspace_prefixes.data(), workspace_prefixes.size(), full_outputs.data(),
                   full_count);
  require_disjoint_from_reads(reads.data(), reads.size(), write_prefixes.data(), write_count);
  require_pairwise(write_prefixes.data(), write_count);
  require_pairwise(full_outputs.data(), full_count);

  require_finite_bf16(residual, "residual");
  require_finite_fp32(pre, "pre");

  for (std::size_t column = 0; column < d; ++column) {
    std::uint32_t accumulator = 0;
    for (std::size_t copy = 0; copy < kMhcCopies; ++copy) {
      const std::uint32_t value = widen(residual[copy * d + column]);
      accumulator = add_checked(accumulator,
                                multiply_checked(pre[copy], value, "collapse product"),
                                "collapse prefix sum");
    }
    collapsed[column] = accumulator;
  }
  for (std::size_t column = 0; column < d; ++column) {
    out[column] = df::quant::detail::bf16_rne(collapsed[column]);
  }
  if (trace != nullptr) {
    std::copy(collapsed.begin(), collapsed.end(), snapshot.collapsed_bits.begin());
  }
}

void post_core(std::span<const std::uint16_t> x, std::span<const std::uint16_t> residual,
               std::span<const std::uint32_t> post, std::span<const std::uint32_t> comb,
               HcPostWorkspace work, std::span<std::uint16_t> out,
               const detail::HcPostTrace* trace) {
  const HcPostWorkspace work_snapshot = work;
  const detail::HcPostTrace snapshot = trace != nullptr ? *trace : detail::HcPostTrace{};
  check_span(x);
  check_span(residual);
  check_span(post);
  check_span(comb);
  check_span(work_snapshot.expanded_bits);
  check_span(work_snapshot.mixed_bits);
  check_span(work_snapshot.merged_bits);
  check_span(out);

  const std::size_t d = x.size();
  if (d == 0 || d > kStatisticLimit / kMhcCopies) {
    throw std::invalid_argument("D must be positive with H*D at most 2**24");
  }
  if (post.size() != kMhcCopies) {
    throw std::invalid_argument("post length must be H");
  }
  if (comb.size() != kMhcCopies * kMhcCopies) {
    throw std::invalid_argument("comb length must be H*H");
  }
  const std::size_t length = kMhcCopies * d;
  if (residual.size() != length) {
    throw std::invalid_argument("residual length must be H*D");
  }
  require_capacity(work_snapshot.expanded_bits.size(), length,
                   "hc_post workspace capacity is smaller than H*D");
  require_capacity(work_snapshot.mixed_bits.size(), length,
                   "hc_post workspace capacity is smaller than H*D");
  require_capacity(work_snapshot.merged_bits.size(), length,
                   "hc_post workspace capacity is smaller than H*D");
  require_capacity(out.size(), length, "hc_post output capacity is smaller than H*D");

  const auto expanded = work_snapshot.expanded_bits.first(length);
  const auto mixed = work_snapshot.mixed_bits.first(length);
  const auto merged = work_snapshot.merged_bits.first(length);
  std::array<ConstBytes, 4> reads{std::as_bytes(x), std::as_bytes(residual), std::as_bytes(post),
                                  std::as_bytes(comb)};
  std::array<MutableBytes, 3> workspace_prefixes{std::as_writable_bytes(expanded),
                                                 std::as_writable_bytes(mixed),
                                                 std::as_writable_bytes(merged)};
  std::array<MutableBytes, 7> write_prefixes{};
  std::array<MutableBytes, 4> full_outputs{};
  std::size_t write_count = 0;
  std::size_t full_count = 0;
  full_outputs[full_count++] = std::as_writable_bytes(out);
  write_prefixes[write_count++] = std::as_writable_bytes(out.first(length));
  if (trace != nullptr) {
    check_span(snapshot.expanded_bits);
    check_span(snapshot.mixed_bits);
    check_span(snapshot.merged_bits);
    require_capacity(snapshot.expanded_bits.size(), length,
                     "hc_post trace capacity is smaller than its stage");
    require_capacity(snapshot.mixed_bits.size(), length,
                     "hc_post trace capacity is smaller than its stage");
    require_capacity(snapshot.merged_bits.size(), length,
                     "hc_post trace capacity is smaller than its stage");
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.expanded_bits);
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.mixed_bits);
    full_outputs[full_count++] = std::as_writable_bytes(snapshot.merged_bits);
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.expanded_bits.first(length));
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.mixed_bits.first(length));
    write_prefixes[write_count++] = std::as_writable_bytes(snapshot.merged_bits.first(length));
  }

  require_disjoint_from_reads(reads.data(), reads.size(), workspace_prefixes.data(),
                              workspace_prefixes.size());
  require_pairwise(workspace_prefixes.data(), workspace_prefixes.size());
  require_separate(workspace_prefixes.data(), workspace_prefixes.size(), full_outputs.data(),
                   full_count);
  require_disjoint_from_reads(reads.data(), reads.size(), write_prefixes.data(), write_count);
  require_pairwise(write_prefixes.data(), write_count);
  require_pairwise(full_outputs.data(), full_count);

  require_finite_bf16(x, "input");
  require_finite_bf16(residual, "residual");
  require_finite_fp32(post, "post");
  require_finite_fp32(comb, "comb");

  for (std::size_t copy = 0; copy < kMhcCopies; ++copy) {
    for (std::size_t column = 0; column < d; ++column) {
      const std::uint32_t expanded_value =
          multiply_checked(post[copy], widen(x[column]), "expanded value");
      std::uint32_t mixed_value = 0;
      for (std::size_t source = 0; source < kMhcCopies; ++source) {
        mixed_value = add_checked(
            mixed_value,
            multiply_checked(comb[source * kMhcCopies + copy], widen(residual[source * d + column]),
                             "mixed product"),
            "mixed prefix sum");
      }
      const std::uint32_t merged_value = add_checked(expanded_value, mixed_value, "merged value");
      const std::size_t index = copy * d + column;
      expanded[index] = expanded_value;
      mixed[index] = mixed_value;
      merged[index] = merged_value;
    }
  }
  for (std::size_t index = 0; index < length; ++index) {
    out[index] = df::quant::detail::bf16_rne(merged[index]);
  }
  if (trace != nullptr) {
    std::copy(expanded.begin(), expanded.end(), snapshot.expanded_bits.begin());
    std::copy(mixed.begin(), mixed.end(), snapshot.mixed_bits.begin());
    std::copy(merged.begin(), merged.end(), snapshot.merged_bits.begin());
  }
}

}  // namespace

void rms_norm(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
              RmsNormWorkspace work, std::span<std::uint16_t> out) {
  rms_norm_core(x, weight, work, out, nullptr);
}

HcMixes hc_mixes(std::span<const std::uint16_t> residual, HcParams params) {
  return mixes_core(residual, params, nullptr, kCertificationBits);
}

HcMixes hc_split_sinkhorn(std::span<const std::uint32_t> mixes,
                          std::span<const std::uint32_t> scale,
                          std::span<const std::uint32_t> base) {
  return split_core(mixes, scale, base, nullptr, kCertificationBits);
}

void hc_pre(std::span<const std::uint16_t> residual, std::span<const std::uint32_t> pre,
            HcPreWorkspace work, std::span<std::uint16_t> out) {
  pre_core(residual, pre, work, out, nullptr);
}

void hc_post(std::span<const std::uint16_t> x, std::span<const std::uint16_t> residual,
             std::span<const std::uint32_t> post, std::span<const std::uint32_t> comb,
             HcPostWorkspace work, std::span<std::uint16_t> out) {
  post_core(x, residual, post, comb, work, out, nullptr);
}

namespace detail {

void check_mhc_range(std::uintptr_t address, std::size_t count, std::size_t width) {
  if (width == 0) {
    throw std::invalid_argument("mHC element width must be nonzero");
  }
  if (count > std::numeric_limits<std::size_t>::max() / width) {
    throw std::invalid_argument("mHC element or byte count overflows size_t");
  }
  const std::size_t bytes = count * width;
  if (bytes == 0) {
    return;
  }
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) {
    throw std::invalid_argument("mHC address range overflows uintptr_t");
  }
}

void trace_rms_norm(std::span<const std::uint16_t> x,
                    std::span<const std::uint16_t> weight, RmsNormWorkspace work,
                    std::span<std::uint16_t> out, const RmsNormTrace& trace) {
  rms_norm_core(x, weight, work, out, &trace);
}

HcMixes trace_hc_mixes(std::span<const std::uint16_t> residual, HcParams params,
                       const HcMixesTrace& trace, unsigned certification_bits) {
  return mixes_core(residual, params, &trace, certification_bits);
}

HcMixes trace_hc_split_sinkhorn(std::span<const std::uint32_t> mixes,
                               std::span<const std::uint32_t> scale,
                               std::span<const std::uint32_t> base,
                               const SplitSinkhornTrace& trace, unsigned certification_bits) {
  return split_core(mixes, scale, base, &trace, certification_bits);
}

void trace_hc_pre(std::span<const std::uint16_t> residual, std::span<const std::uint32_t> pre,
                  HcPreWorkspace work, std::span<std::uint16_t> out, const HcPreTrace& trace) {
  pre_core(residual, pre, work, out, &trace);
}

void trace_hc_post(std::span<const std::uint16_t> x, std::span<const std::uint16_t> residual,
                   std::span<const std::uint32_t> post, std::span<const std::uint32_t> comb,
                   HcPostWorkspace work, std::span<std::uint16_t> out, const HcPostTrace& trace) {
  post_core(x, residual, post, comb, work, out, &trace);
}

}  // namespace detail

}  // namespace df::core
