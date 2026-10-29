#include "df/attn/compressor.h"

#include "compressor_detail.h"
#include "sparse_attention_math.h"
#include "../core/router_detail.h"
#include "../core/router_fixed.h"
#include "../quant/detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0049 production scalar ratio-2 Compressor under docs/COMPRESSOR.md.
// The ordinary and observing entries share one core: all external metadata,
// capacities, ranges and storage separation are checked first, every external
// payload is then validated, and caller outputs commit only after the complete
// numerical path has succeeded.
namespace df::attn {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;

struct Counts {
  std::size_t dim, head_dim, projection;
};

std::size_t product(std::size_t left, std::size_t right, const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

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

Counts counts(detail::CompressorShape shape) {
  if (shape.dim == 0) {
    throw std::invalid_argument("Compressor dim must be positive");
  }
  if (shape.head_dim == 0 || shape.head_dim > kStatisticLimit) {
    throw std::invalid_argument(
        "Compressor head_dim must be positive and at most 2**24");
  }
  return {shape.dim, shape.head_dim,
          product(shape.dim, shape.head_dim,
                  "Compressor D*L count overflows size_t")};
}

void check_precision(unsigned max_precision) {
  if (max_precision != 0 &&
      !df::core::detail::fixed::valid_precision(max_precision)) {
    throw std::invalid_argument(
        "Compressor precision must be zero or 192 doubled through 12288");
  }
}

void check_position(std::uint32_t position, const CompressorStateIn& state) {
  if (position >= kCompressorContext) {
    throw std::invalid_argument("Compressor position must be in [0, C)");
  }
  if (state.next_position > kCompressorContext) {
    throw std::invalid_argument("Compressor state.next_position must be in [0, C]");
  }
  if (state.next_position != position) {
    throw std::invalid_argument(
        "Compressor state.next_position must equal position");
  }
}

template <class T>
detail::ByteRange range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  detail::check_compressor_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("Compressor nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_exact(std::span<T> values, std::size_t required, const char* message) {
  (void)range(values);
  if (values.size() != required) {
    throw std::invalid_argument(message);
  }
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

void check_metadata(std::span<const std::uint16_t> input_bf16,
                    const CompressorParams& params,
                    const CompressorStateIn& state,
                    const CompressorStateOut& next_state,
                    const CompressorWorkspace& work,
                    std::span<std::uint16_t> latent_out,
                    const detail::CompressorTrace* trace, const Counts& size) {
  require_exact(input_bf16, size.dim,
                "Compressor input length must equal D");
  require_exact(params.wkv_weight_bf16, size.projection,
                "Compressor wkv weight length must equal L*D");
  require_exact(params.wgate_weight_bf16, size.projection,
                "Compressor wgate weight length must equal L*D");
  require_exact(params.norm_weight_bf16, size.head_dim,
                "Compressor norm weight length must equal L");
  require_exact(state.pending_kv_bits, size.head_dim,
                "Compressor pending kv length must equal L");
  require_exact(state.pending_score_bits, size.head_dim,
                "Compressor pending score length must equal L");
  require_exact(next_state.pending_kv_bits, size.head_dim,
                "Compressor next pending kv length must equal L");
  require_exact(next_state.pending_score_bits, size.head_dim,
                "Compressor next pending score length must equal L");

  require_capacity(work.kv_projected_bits, size.head_dim,
                   "Compressor kv workspace capacity is smaller than L");
  require_capacity(work.score_projected_bits, size.head_dim,
                   "Compressor score workspace capacity is smaller than L");
  require_capacity(work.pooled_bits, size.head_dim,
                   "Compressor pooled workspace capacity is smaller than L");
  require_capacity(work.norm_input_bf16, size.head_dim,
                   "Compressor norm input workspace capacity is smaller than L");
  require_capacity(work.norm.normalized_bits, size.head_dim,
                   "Compressor RMSNorm normalized workspace capacity is smaller than L");
  require_capacity(work.norm.weighted_bits, size.head_dim,
                   "Compressor RMSNorm weighted workspace capacity is smaller than L");
  require_capacity(latent_out, size.head_dim,
                   "Compressor latent output capacity is smaller than L");

  if (trace != nullptr) {
    require_capacity(trace->kv_projected_bits, size.head_dim,
                     "Compressor kv trace capacity is smaller than L");
    require_capacity(trace->score_projected_bits, size.head_dim,
                     "Compressor score trace capacity is smaller than L");
    require_capacity(trace->pooled_bits, size.head_dim,
                     "Compressor pooled trace capacity is smaller than L");
    require_capacity(trace->norm_input_bf16, size.head_dim,
                     "Compressor norm input trace capacity is smaller than L");
  }
}

void register_storage(std::span<const std::uint16_t> input_bf16,
                      const CompressorParams& params,
                      const CompressorStateIn& state,
                      const CompressorStateOut& next_state,
                      const CompressorWorkspace& work,
                      std::span<std::uint16_t> latent_out,
                      const detail::CompressorTrace* trace,
                      const Counts& size, detail::RangeCollector& ranges,
                      bool outputs_are_workspace, bool latent_written) {
  constexpr const char* kOverlap = "Compressor storage ranges overlap";
  ranges.add_read(input_bf16, kOverlap);
  ranges.add_read(params.wkv_weight_bf16, kOverlap);
  ranges.add_read(params.wgate_weight_bf16, kOverlap);
  ranges.add_read(params.norm_weight_bf16, kOverlap);
  ranges.add_read(state.pending_kv_bits, kOverlap);
  ranges.add_read(state.pending_score_bits, kOverlap);

  const std::size_t length = size.head_dim;
  ranges.add_write(work.kv_projected_bits, length, kOverlap);
  ranges.add_write(work.score_projected_bits, length, kOverlap);
  ranges.add_write(work.pooled_bits, length, kOverlap);
  ranges.add_write(work.norm_input_bf16, length, kOverlap);
  ranges.add_write(work.norm.normalized_bits, length, kOverlap);
  ranges.add_write(work.norm.weighted_bits, length, kOverlap);

  ranges.add_output(next_state.pending_kv_bits, length, outputs_are_workspace,
                    kOverlap);
  ranges.add_output(next_state.pending_score_bits, length,
                    outputs_are_workspace, kOverlap);
  if (latent_written) {
    ranges.add_output(latent_out, length, outputs_are_workspace, kOverlap);
  }
  if (trace != nullptr) {
    ranges.add_observation(trace->kv_projected_bits, length, kOverlap);
    ranges.add_observation(trace->score_projected_bits, length, kOverlap);
    ranges.add_observation(trace->pooled_bits, length, kOverlap);
    ranges.add_observation(trace->norm_input_bf16, length, kOverlap);
  }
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

void check_contents(std::span<const std::uint16_t> input_bf16,
                    const CompressorParams& params,
                    const CompressorStateIn& state, std::uint32_t position) {
  require_finite_bf16(input_bf16,
                      "Compressor input contains nonfinite BF16 values");
  require_finite_bf16(params.wkv_weight_bf16,
                      "Compressor wkv weight contains nonfinite BF16 values");
  require_finite_bf16(params.wgate_weight_bf16,
                      "Compressor wgate weight contains nonfinite BF16 values");
  require_finite_bf16(params.norm_weight_bf16,
                      "Compressor norm weight contains nonfinite BF16 values");
  require_finite_fp32(state.pending_kv_bits,
                      "Compressor pending kv contains nonfinite FP32 values");
  require_finite_fp32(state.pending_score_bits,
                      "Compressor pending score contains nonfinite FP32 values");
  if (position % kCompressorRatio == 0) {
    for (const std::uint32_t bits : state.pending_kv_bits) {
      if (bits != 0) {
        throw std::invalid_argument(
            "Compressor even-position pending kv must be positive zero");
      }
    }
    for (const std::uint32_t bits : state.pending_score_bits) {
      if (bits != 0) {
        throw std::invalid_argument(
            "Compressor even-position pending score must be positive zero");
      }
    }
  }
}

void project(std::span<const std::uint16_t> input_bf16,
             std::span<const std::uint16_t> weight,
             std::span<std::uint32_t> output, const Counts& size,
             const char* product_message, const char* prefix_message) {
  for (std::size_t channel = 0; channel < size.head_dim; ++channel) {
    const std::size_t offset = channel * size.dim;
    std::uint32_t accumulator = 0;
    for (std::size_t index = 0; index < size.dim; ++index) {
      accumulator = add_checked(
          accumulator,
          multiply_checked(widen(input_bf16[index]),
                           widen(weight[offset + index]), product_message),
          prefix_message);
    }
    output[channel] = accumulator;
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

void commit_projections(std::span<const std::uint32_t> kv,
                        std::span<const std::uint32_t> score,
                        const CompressorStateOut& next_state,
                        const detail::CompressorTrace* trace,
                        std::size_t length) {
  std::copy_n(kv.begin(), length, next_state.pending_kv_bits.begin());
  std::copy_n(score.begin(), length, next_state.pending_score_bits.begin());
  if (trace != nullptr) {
    std::copy_n(kv.begin(), length, trace->kv_projected_bits.begin());
    std::copy_n(score.begin(), length, trace->score_projected_bits.begin());
  }
}

void commit_completed(std::span<const std::uint32_t> kv,
                      std::span<const std::uint32_t> score,
                      std::span<const std::uint32_t> pooled,
                      std::span<const std::uint16_t> norm_input,
                      const CompressorStateOut& next_state,
                      const detail::CompressorTrace* trace,
                      std::size_t length) {
  std::fill_n(next_state.pending_kv_bits.begin(), length, std::uint32_t{0});
  std::fill_n(next_state.pending_score_bits.begin(), length, std::uint32_t{0});
  if (trace != nullptr) {
    std::copy_n(kv.begin(), length, trace->kv_projected_bits.begin());
    std::copy_n(score.begin(), length, trace->score_projected_bits.begin());
    std::copy_n(pooled.begin(), length, trace->pooled_bits.begin());
    std::copy_n(norm_input.begin(), length, trace->norm_input_bf16.begin());
  }
}

CompressorStep run_compressor(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const detail::CompressorTrace* trace,
    detail::CompressorShape shape, unsigned max_precision) {
  const CompressorStateIn state_snapshot = state;
  const CompressorParams params_snapshot = params;
  const CompressorStateOut next_state_snapshot = next_state;
  const CompressorWorkspace work_snapshot = work;
  const detail::CompressorTrace trace_snapshot =
      trace != nullptr ? *trace : detail::CompressorTrace{};
  const detail::CompressorTrace* const observation =
      trace != nullptr ? &trace_snapshot : nullptr;
  const Counts size = counts(shape);

  const std::size_t length = size.head_dim;
  const auto kv = work_snapshot.kv_projected_bits.first(length);
  const auto score = work_snapshot.score_projected_bits.first(length);

  project(input_bf16, params_snapshot.wkv_weight_bf16, kv, size,
          "Compressor kv product", "Compressor kv prefix sum");
  project(input_bf16, params_snapshot.wgate_weight_bf16, score, size,
          "Compressor score product", "Compressor score prefix sum");

  if (position % kCompressorRatio == 0) {
    commit_projections(kv, score, next_state_snapshot, observation, length);
    return CompressorStep{position + 1u, false};
  }

  const auto pooled = work_snapshot.pooled_bits.first(length);
  const auto norm_input = work_snapshot.norm_input_bf16.first(length);
  for (std::size_t channel = 0; channel < length; ++channel) {
    const std::uint32_t total =
        pool_channel(state_snapshot.pending_kv_bits[channel],
                     state_snapshot.pending_score_bits[channel], kv[channel],
                     score[channel], max_precision);
    pooled[channel] = total;
    norm_input[channel] = df::quant::detail::bf16_rne(total);
  }

  df::core::rms_norm(norm_input, params_snapshot.norm_weight_bf16,
                     work_snapshot.norm, latent_out);

  commit_completed(kv, score, pooled, norm_input, next_state_snapshot,
                   observation, length);
  return CompressorStep{position + 1u, true};
}

void preflight_compressor_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const detail::CompressorTrace* trace,
    detail::CompressorShape shape, unsigned max_precision,
    detail::RangeCollector& ranges, bool outputs_are_workspace) {
  const CompressorStateIn state_snapshot = state;
  const CompressorParams params_snapshot = params;
  const CompressorStateOut next_state_snapshot = next_state;
  const CompressorWorkspace work_snapshot = work;
  const detail::CompressorTrace trace_snapshot =
      trace != nullptr ? *trace : detail::CompressorTrace{};
  const detail::CompressorTrace* const observation =
      trace != nullptr ? &trace_snapshot : nullptr;

  const Counts size = counts(shape);
  check_precision(max_precision);
  check_position(position, state_snapshot);
  check_metadata(input_bf16, params_snapshot, state_snapshot,
                 next_state_snapshot, work_snapshot, latent_out, observation,
                 size);
  const bool latent_written =
      !outputs_are_workspace || position % kCompressorRatio != 0;
  register_storage(input_bf16, params_snapshot, state_snapshot,
                   next_state_snapshot, work_snapshot, latent_out, observation,
                   size, ranges, outputs_are_workspace, latent_written);
}

void validate_compressor_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const detail::CompressorTrace* trace,
    detail::CompressorShape shape, unsigned max_precision) {
  (void)next_state;
  (void)work;
  (void)latent_out;
  (void)trace;
  (void)shape;
  (void)max_precision;
  check_contents(input_bf16, params, state, position);
}

CompressorStep evaluate(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const detail::CompressorTrace* trace,
    detail::CompressorShape shape, unsigned max_precision) {
  detail::RangeCollector ranges;
  preflight_compressor_metadata(input_bf16, position, state, params,
                                next_state, work, latent_out, trace, shape,
                                max_precision, ranges, false);
  validate_compressor_contents(input_bf16, position, state, params, next_state,
                               work, latent_out, trace, shape, max_precision);
  return run_compressor(input_bf16, position, state, params, next_state, work,
                        latent_out, trace, shape, max_precision);
}

}  // namespace

namespace detail {

void check_compressor_range(std::uintptr_t begin, std::size_t count,
                            std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument("Compressor element size must be positive");
  }
  const std::size_t bytes =
      product(count, element_bytes, "Compressor element or byte count overflows size_t");
  if (bytes == 0) {
    return;
  }
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument("Compressor address range overflows uintptr_t");
  }
}

CompressorStep evaluate_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision) {
  return evaluate(input_bf16, position, state, params, next_state, work,
                  latent_out, trace, shape, max_precision);
}

void preflight_compressor_step_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  preflight_compressor_metadata(input_bf16, position, state, params,
                                next_state, work, latent_out, trace, shape,
                                max_precision, ranges, outputs_are_workspace);
}

void validate_compressor_step_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision) {
  validate_compressor_contents(input_bf16, position, state, params, next_state,
                               work, latent_out, trace, shape, max_precision);
}

CompressorStep preflight_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  preflight_compressor_step_metadata(
      input_bf16, position, state, params, next_state, work, latent_out, trace,
      shape, max_precision, ranges, outputs_are_workspace);
  validate_compressor_step_contents(input_bf16, position, state, params,
                                    next_state, work, latent_out, trace, shape,
                                    max_precision);
  return CompressorStep{position + 1u, position % kCompressorRatio != 0};
}

CompressorStep run_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision) {
  return run_compressor(input_bf16, position, state, params, next_state, work,
                        latent_out, trace, shape, max_precision);
}

CompressorStep trace_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, CompressorTrace trace,
    CompressorShape shape, unsigned max_precision) {
  return evaluate(input_bf16, position, state, params, next_state, work,
                  latent_out, &trace, shape, max_precision);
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
