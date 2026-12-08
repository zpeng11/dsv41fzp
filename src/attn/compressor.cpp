#include "df/attn/compressor.h"

#include "compressor_detail.h"
#include "sparse_attention_math.h"
#include "../core/mhc_detail.h"
#include "../core/router_detail.h"
#include "../core/router_fixed.h"
#include "../kernels/cpu/avx512_bf16.h"
#include "../platform/cpu_thread_pool.h"
#include "../profile.h"
#include "../quant/detail.h"
#include "../quant/row_parallel.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0049 production scalar ratio-2 Compressor under docs/ATTENTION.md. The
// ordinary and observing entries share one core. Shapes, the position and the
// state progress are preconditions; the core checks the encodings it consumes
// before projecting, and the pending state and latent are written as the
// numerical path produces them.
namespace df::attn {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;

bool is_finite(std::uint32_t bits) noexcept {
  return (bits & kMagnitude) < kInf;
}

void require_finite(std::uint32_t bits, const char* message) {
  if (!is_finite(bits)) {
    throw std::invalid_argument(message);
  }
}

std::uint32_t add_checked(std::uint32_t left, std::uint32_t right,
                          const char* message) {
  const std::uint32_t result = df::quant::detail::add_fp32(left, right);
  require_finite(result, message);
  return result;
}

std::uint32_t subtract_checked(std::uint32_t left, std::uint32_t right,
                               const char* message) {
  const std::uint32_t result = df::quant::detail::add_fp32(left, right ^ kSign);
  require_finite(result, message);
  return result;
}

std::uint32_t multiply_checked(std::uint32_t left, std::uint32_t right,
                               const char* message) {
  const std::uint32_t result = df::quant::detail::multiply_finite(left, right);
  require_finite(result, message);
  return result;
}

std::uint32_t require_positive(std::uint32_t bits, const char* message) {
  if ((bits & kSign) != 0 || (bits & kMagnitude) == 0 || !is_finite(bits)) {
    throw std::invalid_argument(message);
  }
  return bits;
}

std::uint32_t divide_checked(std::uint32_t numerator, std::uint32_t denominator,
                             const char* message) {
  require_positive(denominator, message);
  const std::uint32_t result =
      df::core::detail::divide_fp32(numerator, denominator);
  require_finite(result, message);
  return result;
}

std::uint32_t widen(std::uint16_t bits) noexcept {
  return static_cast<std::uint32_t>(bits) << 16;
}

// Orders finite binary32 values numerically; zeros of either sign compare equal.
int compare_finite(std::uint32_t left, std::uint32_t right) noexcept {
  const std::uint32_t left_magnitude = left & kMagnitude;
  const std::uint32_t right_magnitude = right & kMagnitude;
  if (left_magnitude == 0 && right_magnitude == 0) {
    return 0;
  }
  const bool left_negative = (left & kSign) != 0;
  const bool right_negative = (right & kSign) != 0;
  if (left_negative != right_negative) {
    return left_negative ? -1 : 1;
  }
  if (left_magnitude == right_magnitude) {
    return 0;
  }
  const int order = left_magnitude < right_magnitude ? -1 : 1;
  return left_negative ? -order : order;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t bits : values) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values,
                         const char* message) {
  for (const std::uint32_t bits : values) {
    if (!is_finite(bits)) {
      throw std::invalid_argument(message);
    }
  }
}

void require_zero(std::span<const std::uint32_t> values, const char* message) {
  for (const std::uint32_t bits : values) {
    if (bits != 0) {
      throw std::invalid_argument(message);
    }
  }
}

void check_contents(std::span<const std::uint16_t> input_bf16,
                    const CompressorParams& params,
                    CompressorStateIn state, std::uint32_t position,
                    bool parameters_bound) {
  require_finite_bf16(input_bf16,
                      "Compressor input contains nonfinite BF16 values");
  if (!parameters_bound) {
    require_finite_bf16(params.wkv_weight_bf16,
                        "Compressor wkv weight contains nonfinite BF16 values");
    require_finite_bf16(params.wgate_weight_bf16,
                        "Compressor wgate weight contains nonfinite BF16 values");
    require_finite_bf16(params.norm_weight_bf16,
                        "Compressor norm weight contains nonfinite BF16 values");
  }
  require_finite_fp32(state.pending_kv_bits,
                      "Compressor pending kv contains nonfinite FP32 values");
  require_finite_fp32(state.pending_score_bits,
                      "Compressor pending score contains nonfinite FP32 values");
  if (position % kCompressorRatio == 0) {
    require_zero(state.pending_kv_bits,
                 "Compressor even-position pending kv must be positive zero");
    require_zero(state.pending_score_bits,
                 "Compressor even-position pending score must be positive zero");
  }
}

void project(std::span<const std::uint16_t> input_bf16,
             std::span<const std::uint16_t> weight,
             std::span<std::uint32_t> output, std::size_t dim,
             const char* product_message, const char* prefix_message,
             bool allow_parallel) {
  auto scalar_channel = [&](std::size_t channel) {
    const std::size_t offset = channel * dim;
    std::uint32_t accumulator = 0;
    for (std::size_t index = 0; index < dim; ++index) {
      accumulator = add_checked(
          accumulator,
          multiply_checked(widen(input_bf16[index]),
                           widen(weight[offset + index]), product_message),
          prefix_message);
    }
    output[channel] = accumulator;
  };
  const bool use_simd = allow_parallel && df::quant::detail::avx512_simd_enabled();
  if (allow_parallel) {
    df::platform::parallel_for_domain(
        "DF_ATTENTION_PARALLEL", output.size(), use_simd ? 16 : 1,
        [&](df::platform::ParallelRange range) {
          std::size_t channel = range.begin;
          if (use_simd) {
            channel = df::kernels::cpu::bf16_matvec_fp32_rows_avx512(
                input_bf16.data(), weight.data(), range.begin, range.end, dim,
                output.data());
            const std::size_t fail_end = std::min(channel + 16, range.end);
            for (; channel < fail_end; ++channel) {
              scalar_channel(channel);
            }
          } else {
            for (; channel < range.end; ++channel) {
              scalar_channel(channel);
            }
          }
        });
  } else {
    for (std::size_t channel = 0; channel < output.size(); ++channel) {
      scalar_channel(channel);
    }
  }
}

std::uint32_t pool_channel(std::uint32_t pending_kv,
                           std::uint32_t pending_score,
                           std::uint32_t current_kv, std::uint32_t current_score,
                           unsigned max_precision) {
  const std::uint32_t maximum =
      compare_finite(pending_score, current_score) >= 0 ? pending_score
                                                        : current_score;
  const std::uint32_t shifted_pending =
      subtract_checked(pending_score, maximum, "Compressor score shifted");
  const std::uint32_t shifted_current =
      subtract_checked(current_score, maximum, "Compressor score shifted");
  const std::uint32_t exp_pending =
      detail::attention_exp(shifted_pending, max_precision);
  const std::uint32_t exp_current =
      detail::attention_exp(shifted_current, max_precision);

  std::uint32_t denominator = add_checked(0u, exp_pending,
                                          "Compressor softmax denominator");
  denominator = add_checked(denominator, exp_current,
                            "Compressor softmax denominator");
  require_positive(denominator, "Compressor softmax denominator");

  const std::uint32_t probability_pending =
      divide_checked(exp_pending, denominator, "Compressor probability");
  const std::uint32_t probability_current =
      divide_checked(exp_current, denominator, "Compressor probability");

  std::uint32_t total = add_checked(
      0u,
      multiply_checked(pending_kv, probability_pending,
                       "Compressor pooled product"),
      "Compressor pooled prefix sum");
  total = add_checked(
      total,
      multiply_checked(current_kv, probability_current,
                       "Compressor pooled product"),
      "Compressor pooled prefix sum");
  return total;
}

// Even positions project straight into the next pending state. Odd positions
// read the pending group before clearing it, so next_state may alias state.
CompressorStep evaluate(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const detail::CompressorTrace* trace,
    detail::CompressorShape shape, unsigned max_precision,
    bool parameters_bound) {
  profile::DetailScope scope(profile::Component::attention_compressor);
  const std::size_t dim = shape.dim;
  const std::size_t length = shape.head_dim;
  assert(dim != 0 && length != 0 && length <= kStatisticLimit);
  assert(max_precision == 0 ||
         df::core::detail::fixed::valid_precision(max_precision));
  assert(position < kCompressorContext && state.next_position == position);
  assert(input_bf16.size() == dim && params.wkv_weight_bf16.size() == length * dim &&
         params.wgate_weight_bf16.size() == length * dim &&
         params.norm_weight_bf16.size() == length);
  assert(state.pending_kv_bits.size() == length &&
         state.pending_score_bits.size() == length &&
         next_state.pending_kv_bits.size() == length &&
         next_state.pending_score_bits.size() == length);
  assert(work.kv_projected_bits.size() >= length &&
         work.score_projected_bits.size() >= length &&
         work.pooled_bits.size() >= length && work.norm_input_bf16.size() >= length &&
         work.norm.normalized_bits.size() >= length &&
         work.norm.weighted_bits.size() >= length && latent_out.size() >= length);
  assert(trace == nullptr ||
         (trace->kv_projected_bits.size() >= length &&
          trace->score_projected_bits.size() >= length &&
          trace->pooled_bits.size() >= length &&
          trace->norm_input_bf16.size() >= length));
  check_contents(input_bf16, params, state, position, parameters_bound);

  const bool completes = position % kCompressorRatio != 0;
  const auto kv = completes ? work.kv_projected_bits.first(length)
                            : next_state.pending_kv_bits.first(length);
  const auto score = completes ? work.score_projected_bits.first(length)
                               : next_state.pending_score_bits.first(length);
  const bool allow_parallel = trace == nullptr;
  project(input_bf16, params.wkv_weight_bf16, kv, dim,
          "Compressor kv product", "Compressor kv prefix sum", allow_parallel);
  project(input_bf16, params.wgate_weight_bf16, score, dim,
          "Compressor score product", "Compressor score prefix sum", allow_parallel);
  if (trace != nullptr) {
    std::copy(kv.begin(), kv.end(), trace->kv_projected_bits.begin());
    std::copy(score.begin(), score.end(), trace->score_projected_bits.begin());
  }
  if (!completes) {
    return CompressorStep{position + 1u, false};
  }

  const auto pooled = work.pooled_bits.first(length);
  const auto norm_input = work.norm_input_bf16.first(length);
  auto pool_range = [&](std::size_t begin, std::size_t end) {
    for (std::size_t channel = begin; channel < end; ++channel) {
      pooled[channel] =
          pool_channel(state.pending_kv_bits[channel],
                       state.pending_score_bits[channel], kv[channel],
                       score[channel], max_precision);
      norm_input[channel] = df::quant::detail::bf16_rne(pooled[channel]);
    }
  };
  if (allow_parallel) {
    df::platform::parallel_for_domain(
        "DF_ATTENTION_PARALLEL", length, 1, [&](df::platform::ParallelRange range) {
          pool_range(range.begin, range.end);
        });
  } else {
    pool_range(0, length);
  }
  if (parameters_bound) {
    df::core::detail::run_rms_norm(norm_input, params.norm_weight_bf16,
                                   work.norm, latent_out);
  } else {
    df::core::rms_norm(norm_input, params.norm_weight_bf16, work.norm,
                       latent_out);
  }

  std::fill(next_state.pending_kv_bits.begin(),
            next_state.pending_kv_bits.end(), std::uint32_t{0});
  std::fill(next_state.pending_score_bits.begin(),
            next_state.pending_score_bits.end(), std::uint32_t{0});
  if (trace != nullptr) {
    std::copy(pooled.begin(), pooled.end(), trace->pooled_bits.begin());
    std::copy(norm_input.begin(), norm_input.end(),
              trace->norm_input_bf16.begin());
  }
  return CompressorStep{position + 1u, true};
}

}  // namespace

namespace detail {

CompressorStep evaluate_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision, bool parameters_bound) {
  return evaluate(input_bf16, position, state, params, next_state, work,
                  latent_out, trace, shape, max_precision, parameters_bound);
}

CompressorStep trace_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, CompressorTrace trace,
    CompressorShape shape, unsigned max_precision) {
  return evaluate(input_bf16, position, state, params, next_state, work,
                  latent_out, &trace, shape, max_precision, false);
}

}  // namespace detail

CompressorStep compressor_step(std::span<const std::uint16_t> input_bf16,
                               std::uint32_t position, CompressorStateIn state,
                               CompressorParams params,
                               CompressorStateOut next_state,
                               CompressorWorkspace work,
                               std::span<std::uint16_t> latent_out) {
  return detail::evaluate_compressor_step(input_bf16, position, state, params,
                                          next_state, work, latent_out, nullptr);
}

}  // namespace df::attn
