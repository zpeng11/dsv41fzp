#include "model_io.h"

#include "df/core/mhc.h"

#include "../core/mhc_detail.h"
#include "../platform/cpu_thread_pool.h"
#include "../profile.h"
#include "../quant/detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0078 model first/last numeric core. All arithmetic is integer bit
// manipulation over finite FP32 encodings, so MXCSR modes and FTZ cannot change
// a result. Weight payloads were validated at construction; the run entries
// only recheck per-step encodings and every value they generate.
namespace df::block::detail {
namespace {

constexpr std::size_t kCopies = df::core::kMhcCopies;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;

bool is_finite(std::uint32_t bits) noexcept {
  return (bits & kMagnitude) < kInf;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t bits : values) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_bf16_rows(std::span<const std::uint16_t> values,
                              std::size_t rows, std::size_t d,
                              const char* message) {
  df::platform::parallel_for_domain(
      "DF_SESSION_INIT_PARALLEL", rows, 1,
      [&](df::platform::ParallelRange range) {
        const std::size_t begin = range.begin * d;
        const std::size_t slice = (range.end - range.begin) * d;
        require_finite_bf16(values.subspan(begin, slice), message);
      });
}

std::uint32_t widen(std::uint16_t bits) noexcept {
  return static_cast<std::uint32_t>(bits) << 16;
}

std::uint32_t multiply_checked(std::uint32_t left, std::uint32_t right,
                               const char* message) {
  const std::uint32_t result = df::quant::detail::multiply_finite(left, right);
  if (!is_finite(result)) {
    throw std::invalid_argument(message);
  }
  return result;
}

std::uint32_t add_checked(std::uint32_t left, std::uint32_t right,
                          const char* message) {
  const std::uint32_t result = df::quant::detail::add_fp32(left, right);
  if (!is_finite(result)) {
    throw std::invalid_argument(message);
  }
  return result;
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

}  // namespace

void validate_model_io_weights(ModelIoWeights weights, ModelIoShape shape) {
  assert(shape.d != 0 && shape.vocabulary != 0);
  assert(shape.d <= kStatisticLimit / kCopies);
  assert(shape.vocabulary <=
         std::numeric_limits<std::size_t>::max() / shape.d);
  const std::size_t count = shape.vocabulary * shape.d;
  if (weights.embedding_bf16.size() != count ||
      weights.head_bf16.size() != count ||
      weights.norm_bf16.size() != shape.d ||
      weights.embedding_bf16.data() == nullptr ||
      weights.head_bf16.data() == nullptr ||
      weights.norm_bf16.data() == nullptr) {
    throw std::invalid_argument(
        "model IO weights must hold vocabulary x D rows and D normalisation");
  }
  require_finite_bf16_rows(weights.embedding_bf16, shape.vocabulary, shape.d,
                           "model IO embedding weights must be finite BF16");
  require_finite_bf16(weights.norm_bf16,
                      "model IO norm weights must be finite BF16");
  require_finite_bf16_rows(weights.head_bf16, shape.vocabulary, shape.d,
                           "model IO head weights must be finite BF16");
}

void run_model_embedding(std::uint32_t token_id, ModelIoWeights weights,
                         ModelIoShape shape, std::span<std::uint16_t> residual_bf16) {
  assert(shape.d != 0 && shape.vocabulary != 0);
  assert(weights.embedding_bf16.size() == shape.vocabulary * shape.d);
  assert(residual_bf16.size() == kCopies * shape.d);
  assert(token_id < shape.vocabulary);
  const auto row = weights.embedding_bf16.subspan(
      static_cast<std::size_t>(token_id) * shape.d, shape.d);
  for (std::size_t copy = 0; copy < kCopies; ++copy) {
    std::copy(row.begin(), row.end(), residual_bf16.begin() + copy * shape.d);
  }
}

void run_model_head(std::span<const std::uint16_t> normalized_bf16,
                    std::span<const std::uint16_t> head_bf16, std::size_t d,
                    std::span<std::uint32_t> logits_bits) {
  assert(d != 0);
  assert(normalized_bf16.size() == d);
  assert(!head_bf16.empty() && head_bf16.size() % d == 0);
  const std::size_t rows = head_bf16.size() / d;
  assert(logits_bits.size() >= rows);
  require_finite_bf16(normalized_bf16,
                      "model head normalised input must be finite BF16");
  profile::Scope scope(profile::Component::head);
  df::platform::parallel_for_domain("DF_HEAD_PARALLEL", rows, 1,
                                    [&](df::platform::ParallelRange range) {
    for (std::size_t row = range.begin; row < range.end; ++row) {
      const auto row_weight = head_bf16.subspan(row * d, d);
      std::uint32_t accumulator = 0;
      for (std::size_t column = 0; column < d; ++column) {
        accumulator = add_checked(
            accumulator,
            multiply_checked(widen(normalized_bf16[column]),
                             widen(row_weight[column]),
                             "model head product must be finite FP32"),
            "model head accumulation must be finite FP32");
      }
      logits_bits[row] = accumulator;
    }
  });
}

std::uint32_t run_model_finish(std::span<const std::uint16_t> residual_bf16,
                               std::span<const std::uint32_t> pre_bits,
                               ModelIoWeights weights, ModelIoShape shape,
                               ModelIoWorkspace work,
                               std::span<std::uint32_t> logits_bits) {
  const std::size_t d = shape.d;
  assert(d != 0 && shape.vocabulary != 0);
  assert(shape.vocabulary <=
         std::numeric_limits<std::uint32_t>::max());
  assert(residual_bf16.size() == kCopies * d);
  assert(pre_bits.size() == kCopies);
  assert(weights.norm_bf16.size() == d);
  assert(weights.head_bf16.size() == shape.vocabulary * d);
  assert(work.collapsed_bits.size() >= d &&
         work.normalized_bits.size() >= d &&
         work.weighted_bits.size() >= d &&
         work.collapsed_bf16.size() >= d &&
         work.normalized_bf16.size() >= d);
  assert(logits_bits.size() >= shape.vocabulary);

  const auto collapsed_bits = work.collapsed_bits.first(d);
  const auto normalized_bits = work.normalized_bits.first(d);
  const auto weighted_bits = work.weighted_bits.first(d);
  const auto collapsed_bf16 = work.collapsed_bf16.first(d);
  const auto normalized_bf16 = work.normalized_bf16.first(d);

  df::core::hc_pre(residual_bf16, pre_bits, df::core::HcPreWorkspace{collapsed_bits},
                   collapsed_bf16);
  df::core::detail::run_rms_norm(
      collapsed_bf16, weights.norm_bf16.first(d),
      df::core::RmsNormWorkspace{normalized_bits, weighted_bits}, normalized_bf16);
  run_model_head(normalized_bf16, weights.head_bf16.first(shape.vocabulary * d), d,
                 logits_bits.first(shape.vocabulary));

  std::uint32_t greedy = 0;
  for (std::size_t index = 1; index < shape.vocabulary; ++index) {
    assert(is_finite(logits_bits[index]) && is_finite(logits_bits[greedy]));
    if (compare_finite(logits_bits[index], logits_bits[greedy]) > 0) {
      greedy = static_cast<std::uint32_t>(index);
    }
  }
  return greedy;
}

}  // namespace df::block::detail
