#include "df/core/mhc.h"

#include "../kernels/cpu/avx512_bf16.h"
#include "../kernels/cpu/avx512_mhc.h"
#include "../platform/cpu_thread_pool.h"
#include "../profile.h"
#include "../quant/detail.h"
#include "../quant/row_parallel.h"
#include "mhc_detail.h"
#include "router_detail.h"
#include "router_fixed.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// Production scalar mHC / RMSNorm core under docs/BLOCK.md section 1 (P0036, D0028).
// The ordinary entries and the private observing entries share every core here.
// Shapes and capacities are preconditions; a core rejects nonfinite input encodings
// before it evaluates and every nonfinite generated stage as it is produced, keeps
// every variable-length stage in the caller workspace, and writes the formal output
// and observations only after the whole numeric path succeeded.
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
[[maybe_unused]] constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr std::size_t kSplitIterations = kMhcIterations - 1;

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

// Runs the split, sigmoid and finite Sinkhorn rounds on finite inputs. Every stage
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
  assert(mixes.size() == kMhcMixCount && scale.size() == 3 && base.size() == kMhcMixCount);
  assert(certification_bits == 0 || detail::fixed::valid_precision(certification_bits));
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
    commit_split(storage, *trace);
  }
  return result;
}

HcMixes mixes_core(std::span<const std::uint16_t> residual, HcParams params,
                   const detail::HcMixesTrace* trace, unsigned certification_bits,
                   bool parameters_bound) {
  const std::size_t dim = params.dim;
  const std::size_t length = kMhcCopies * dim;
  assert(dim != 0 && dim <= kStatisticLimit / kMhcCopies);
  assert(residual.size() == length && params.fn_bits.size() == kMhcMixCount * length);
  assert(params.scale_bits.size() == 3 && params.base_bits.size() == kMhcMixCount);
  assert(certification_bits == 0 || detail::fixed::valid_precision(certification_bits));
  require_finite_bf16(residual, "residual");
  if (!parameters_bound) {
    require_finite_fp32(params.fn_bits, "fn");
    require_finite_fp32(params.scale_bits, "scale");
    require_finite_fp32(params.base_bits, "base");
  }

  const bool use_simd = trace == nullptr && df::quant::detail::avx512_simd_enabled();
  auto sum_squares_scalar = [&]() {
    std::uint32_t sum = 0;
    for (std::size_t index = 0; index < length; ++index) {
      const std::uint32_t value = widen(residual[index]);
      sum = add_checked(sum, multiply_checked(value, value, "squared residual"),
                        "squared-residual prefix sum");
    }
    return sum;
  };
  std::uint32_t square_sum = 0;
  if (!use_simd || !df::kernels::cpu::fp32_sum_squares_bf16_hw(
                       residual.data(), length, square_sum)) {
    square_sum = sum_squares_scalar();
  }
  const std::uint32_t mean = divide_checked(square_sum, integer_bits(length), "mean");
  const std::uint32_t denominator = add_checked(mean, kNormEpsilonBits, "denominator");
  const std::uint32_t inverse = detail::mhc_rsqrt(denominator);
  require_finite(inverse, "inverse");

  std::array<std::uint32_t, kMhcMixCount> linear{};
  std::array<std::uint32_t, kMhcMixCount> mixes{};
  auto linear_row_scalar = [&](std::size_t row) {
    const std::size_t offset = row * length;
    std::uint32_t accumulator = 0;
    for (std::size_t index = 0; index < length; ++index) {
      const std::uint32_t value = widen(residual[index]);
      accumulator = add_checked(
          accumulator,
          multiply_checked(value, params.fn_bits[offset + index], "projection product"),
          "projection prefix sum");
    }
    linear[row] = accumulator;
  };
  if (use_simd) {
    df::platform::parallel_for_domain(
        "DF_MHC_PARALLEL", kMhcMixCount, 16,
        [&](df::platform::ParallelRange range) {
          std::size_t row = df::kernels::cpu::bf16_fp32_matvec_fp32_rows_avx512(
              residual.data(), params.fn_bits.data(), range.begin, range.end, length,
              linear.data());
          const std::size_t fail_end = std::min(row + 16, range.end);
          for (; row < fail_end; ++row) {
            linear_row_scalar(row);
          }
        });
  } else {
    for (std::size_t row = 0; row < kMhcMixCount; ++row) {
      linear_row_scalar(row);
    }
  }
  for (std::size_t row = 0; row < kMhcMixCount; ++row) {
    mixes[row] = multiply_checked(linear[row], inverse, "mix coefficient");
  }

  SplitStorage storage;
  compute_split(mixes, params.scale_bits, params.base_bits, certification_bits, storage);
  HcMixes result;
  result.pre_bits = storage.pre;
  result.post_bits = storage.post;
  result.comb_bits = storage.comb;
  if (trace != nullptr) {
    trace->mean_bits[0] = mean;
    trace->denominator_bits[0] = denominator;
    trace->inverse_bits[0] = inverse;
    std::copy(linear.begin(), linear.end(), trace->linear_bits.begin());
    std::copy(mixes.begin(), mixes.end(), trace->mixes_bits.begin());
    commit_split(storage, trace->split);
  }
  return result;
}

void rms_norm_core(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
                   RmsNormWorkspace work, std::span<std::uint16_t> out,
                   const detail::RmsNormTrace* trace, bool parameters_bound) {
  const std::size_t d = x.size();
  assert(weight.size() == d && d != 0 && d <= kStatisticLimit);
  assert(work.normalized_bits.size() >= d && work.weighted_bits.size() >= d && out.size() >= d);
  require_finite_bf16(x, "input");
  if (!parameters_bound) {
    require_finite_bf16(weight, "weight");
  }

  const auto normalized = work.normalized_bits.first(d);
  const auto weighted = work.weighted_bits.first(d);
  const bool use_simd = trace == nullptr && df::quant::detail::avx512_simd_enabled();
  auto sum_squares_scalar = [&]() {
    std::uint32_t sum = 0;
    for (std::size_t index = 0; index < d; ++index) {
      const std::uint32_t value = widen(x[index]);
      sum = add_checked(sum, multiply_checked(value, value, "squared input"),
                        "squared-input prefix sum");
    }
    return sum;
  };
  std::uint32_t square_sum = 0;
  if (!use_simd || !df::kernels::cpu::fp32_sum_squares_bf16_hw(x.data(), d, square_sum)) {
    square_sum = sum_squares_scalar();
  }
  const std::uint32_t mean = divide_checked(square_sum, integer_bits(d), "mean");
  const std::uint32_t denominator = add_checked(mean, kNormEpsilonBits, "denominator");
  const std::uint32_t inverse = detail::mhc_rsqrt(denominator);
  require_finite(inverse, "inverse");
  std::size_t scaled_begin = 0;
  if (use_simd) {
    scaled_begin = df::kernels::cpu::mhc_rms_norm_scale_avx512(
        x.data(), weight.data(), d, inverse, normalized.data(), weighted.data());
  }
  const std::size_t scalar_end = use_simd ? std::min(scaled_begin + 16, d) : d;
  for (std::size_t index = scaled_begin; index < scalar_end; ++index) {
    const std::uint32_t norm = multiply_checked(widen(x[index]), inverse, "normalized value");
    const std::uint32_t scaled = multiply_checked(widen(weight[index]), norm, "weighted value");
    normalized[index] = norm;
    weighted[index] = scaled;
  }
  if (use_simd) {
    df::kernels::cpu::fp32_to_bf16_avx512(weighted.data(), d, out.data());
  } else {
    for (std::size_t index = 0; index < d; ++index) {
      out[index] = df::quant::detail::bf16_rne(weighted[index]);
    }
  }
  if (trace != nullptr) {
    trace->mean_bits[0] = mean;
    trace->denominator_bits[0] = denominator;
    trace->inverse_bits[0] = inverse;
    std::copy(normalized.begin(), normalized.end(), trace->normalized_bits.begin());
    std::copy(weighted.begin(), weighted.end(), trace->weighted_bits.begin());
  }
}

void pre_core(std::span<const std::uint16_t> residual, std::span<const std::uint32_t> pre,
              HcPreWorkspace work, std::span<std::uint16_t> out,
              const detail::HcPreTrace* trace) {
  const std::size_t length = residual.size();
  const std::size_t d = length / kMhcCopies;
  assert(pre.size() == kMhcCopies);
  assert(length != 0 && length % kMhcCopies == 0 && length <= kStatisticLimit);
  assert(work.collapsed_bits.size() >= d && out.size() >= d);
  require_finite_bf16(residual, "residual");
  require_finite_fp32(pre, "pre");

  const auto collapsed = work.collapsed_bits.first(d);
  const bool use_simd = trace == nullptr && df::quant::detail::avx512_simd_enabled();
  std::size_t done = 0;
  if (use_simd) {
    done = df::kernels::cpu::mhc_pre_avx512(residual.data(), d, pre.data(), collapsed.data());
  }
  const std::size_t scalar_end = use_simd ? std::min(done + 16, d) : d;
  for (std::size_t column = done; column < scalar_end; ++column) {
    std::uint32_t accumulator = 0;
    for (std::size_t copy = 0; copy < kMhcCopies; ++copy) {
      const std::uint32_t value = widen(residual[copy * d + column]);
      accumulator = add_checked(accumulator,
                                multiply_checked(pre[copy], value, "collapse product"),
                                "collapse prefix sum");
    }
    collapsed[column] = accumulator;
  }
  if (use_simd) {
    df::kernels::cpu::fp32_to_bf16_avx512(collapsed.data(), d, out.data());
  } else {
    for (std::size_t column = 0; column < d; ++column) {
      out[column] = df::quant::detail::bf16_rne(collapsed[column]);
    }
  }
  if (trace != nullptr) {
    std::copy(collapsed.begin(), collapsed.end(), trace->collapsed_bits.begin());
  }
}

void post_core(std::span<const std::uint16_t> x, std::span<const std::uint16_t> residual,
               std::span<const std::uint32_t> post, std::span<const std::uint32_t> comb,
               HcPostWorkspace work, std::span<std::uint16_t> out,
               const detail::HcPostTrace* trace) {
  const std::size_t d = x.size();
  const std::size_t length = kMhcCopies * d;
  assert(d != 0 && d <= kStatisticLimit / kMhcCopies);
  assert(post.size() == kMhcCopies && comb.size() == kMhcCopies * kMhcCopies);
  assert(residual.size() == length && out.size() >= length);
  assert(work.expanded_bits.size() >= length && work.mixed_bits.size() >= length &&
         work.merged_bits.size() >= length);
  require_finite_bf16(x, "input");
  require_finite_bf16(residual, "residual");
  require_finite_fp32(post, "post");
  require_finite_fp32(comb, "comb");

  const auto expanded = work.expanded_bits.first(length);
  const auto mixed = work.mixed_bits.first(length);
  const auto merged = work.merged_bits.first(length);
  const bool use_simd = trace == nullptr && df::quant::detail::avx512_simd_enabled();
  std::size_t fail_idx = 0;
  if (use_simd) {
    fail_idx = df::kernels::cpu::mhc_post_avx512(
        x.data(), residual.data(), d, post.data(), comb.data(),
        expanded.data(), mixed.data(), merged.data());
  }
  if (!use_simd || fail_idx < length) {
    const std::size_t start_copy = use_simd ? fail_idx / d : 0;
    const std::size_t start_col = use_simd ? fail_idx % d : 0;
    const std::size_t end_col = use_simd ? std::min(start_col + 16, d) : d;
    for (std::size_t copy = start_copy; copy < kMhcCopies; ++copy) {
      for (std::size_t column = (copy == start_copy ? start_col : 0); column < end_col; ++column) {
        const std::uint32_t expanded_value =
            multiply_checked(post[copy], widen(x[column]), "expanded value");
        std::uint32_t mixed_value = 0;
        for (std::size_t source = 0; source < kMhcCopies; ++source) {
          mixed_value = add_checked(
              mixed_value,
              multiply_checked(comb[source * kMhcCopies + copy],
                               widen(residual[source * d + column]),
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
  }
  if (use_simd) {
    df::kernels::cpu::fp32_to_bf16_avx512(merged.data(), length, out.data());
  } else {
    for (std::size_t index = 0; index < length; ++index) {
      out[index] = df::quant::detail::bf16_rne(merged[index]);
    }
  }
  if (trace != nullptr) {
    std::copy(expanded.begin(), expanded.end(), trace->expanded_bits.begin());
    std::copy(mixed.begin(), mixed.end(), trace->mixed_bits.begin());
    std::copy(merged.begin(), merged.end(), trace->merged_bits.begin());
  }
}

}  // namespace

void rms_norm(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
              RmsNormWorkspace work, std::span<std::uint16_t> out) {
  rms_norm_core(x, weight, work, out, nullptr, false);
}

HcMixes hc_mixes(std::span<const std::uint16_t> residual, HcParams params) {
  profile::Scope scope(profile::Component::mhc);
  return mixes_core(residual, params, nullptr, kCertificationBits, false);
}

HcMixes hc_split_sinkhorn(std::span<const std::uint32_t> mixes,
                          std::span<const std::uint32_t> scale,
                          std::span<const std::uint32_t> base) {
  return split_core(mixes, scale, base, nullptr, kCertificationBits);
}

void hc_pre(std::span<const std::uint16_t> residual, std::span<const std::uint32_t> pre,
            HcPreWorkspace work, std::span<std::uint16_t> out) {
  profile::Scope scope(profile::Component::mhc);
  pre_core(residual, pre, work, out, nullptr);
}

void hc_post(std::span<const std::uint16_t> x, std::span<const std::uint16_t> residual,
             std::span<const std::uint32_t> post, std::span<const std::uint32_t> comb,
             HcPostWorkspace work, std::span<std::uint16_t> out) {
  profile::Scope scope(profile::Component::mhc);
  post_core(x, residual, post, comb, work, out, nullptr);
}

namespace detail {

void trace_rms_norm(std::span<const std::uint16_t> x,
                    std::span<const std::uint16_t> weight, RmsNormWorkspace work,
                    std::span<std::uint16_t> out, const RmsNormTrace& trace) {
  rms_norm_core(x, weight, work, out, &trace, false);
}

HcMixes trace_hc_mixes(std::span<const std::uint16_t> residual, HcParams params,
                       const HcMixesTrace& trace, unsigned certification_bits) {
  return mixes_core(residual, params, &trace, certification_bits, false);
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

// P0077 construction-bound seam: once the caller has validated fixed parameters at
// the construction boundary, these narrow entries reuse the ordinary numeric core
// without rescanning them (fn/scale/base and the RMSNorm weight). Per-step input
// encodings, every generated product/accumulator/certification failure check and
// the output publication order are unchanged; shapes and capacities are debug
// preconditions. The ordinary and observing entries above keep the full preflight.
HcMixes run_hc_mixes(std::span<const std::uint16_t> residual, HcParams params,
                     unsigned certification_bits) {
  profile::Scope scope(profile::Component::mhc);
  return mixes_core(residual, params, nullptr, certification_bits, true);
}

void run_rms_norm(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
                  RmsNormWorkspace work, std::span<std::uint16_t> out) {
  rms_norm_core(x, weight, work, out, nullptr, true);
}

}  // namespace detail

}  // namespace df::core
