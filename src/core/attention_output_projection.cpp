#include "df/core/attention_output_projection.h"

#include "attention_output_projection_detail.h"
#include "../quant/fp8_linear_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace df::core {
namespace {

using Shape = detail::AttentionOutputProjectionShape;
using Trace = detail::AttentionOutputProjectionTrace;

constexpr Shape kModelShape{5120, 8, 1024, 4096};

// wo_a and wo_b check the encodings they consume; out is written only after
// both stages succeed.
void evaluate(std::span<const std::uint16_t> input,
              AttentionOutputProjectionParams params,
              AttentionOutputProjectionWorkspace work,
              std::span<std::uint16_t> out, const Trace* trace, Shape shape) {
  const std::size_t middle = shape.g * shape.n;
  assert(params.wo_a.g == shape.g && params.wo_a.n == shape.n &&
         params.wo_a.k == shape.k && params.wo_b.n == shape.d && params.wo_b.k == middle);
  assert(work.wo_a.accumulator_bits.size() >= middle && work.wo_a_bf16.size() >= middle &&
         work.wo_b.input_codes.size() >= middle &&
         work.wo_b.input_scales.size() >= middle / 32 &&
         work.result_bf16.size() >= shape.d && out.size() >= shape.d);
  assert(trace == nullptr ||
         (trace->wo_a_accumulator_bits.size() >= middle && trace->wo_a_bf16.size() >= middle &&
          trace->wo_b_codes.size() >= middle && trace->wo_b_scales.size() >= middle / 32));

  const auto accumulator_work =
      work.wo_a.accumulator_bits.first(middle);
  const auto middle_bf16 = work.wo_a_bf16.first(middle);
  const auto code_work = work.wo_b.input_codes.first(middle);
  const auto scale_work = work.wo_b.input_scales.first(middle / 32);
  const auto result = work.result_bf16.first(shape.d);

  bf16_grouped_linear(
      input, params.wo_a, Bf16GroupedLinearWorkspace{accumulator_work},
      middle_bf16);
  df::quant::fp8_linear(
      middle_bf16, params.wo_b,
      df::quant::Fp8LinearWorkspace{code_work, scale_work}, result);

  std::copy(result.begin(), result.end(), out.begin());
  if (trace != nullptr) {
    std::copy(accumulator_work.begin(), accumulator_work.end(),
              trace->wo_a_accumulator_bits.begin());
    std::copy(middle_bf16.begin(), middle_bf16.end(),
              trace->wo_a_bf16.begin());
    std::copy(code_work.begin(), code_work.end(),
              trace->wo_b_codes.begin());
    std::copy(scale_work.begin(), scale_work.end(),
              trace->wo_b_scales.begin());
  }
}

}  // namespace

namespace detail {

std::size_t check_attention_output_projection_shape(
    AttentionOutputProjectionShape shape) {
  if (shape.g == 0 || shape.n == 0 || shape.k == 0) {
    throw std::invalid_argument(
        "attention output projection dimensions must be positive");
  }
  const std::size_t middle = shape.g * shape.n;
  (void)df::quant::detail::check_fp8_linear_counts(shape.d, middle);
  return middle;
}

void attention_output_projection_for_shape(
    std::span<const std::uint16_t> input,
    AttentionOutputProjectionParams params,
    AttentionOutputProjectionWorkspace work, std::span<std::uint16_t> out,
    AttentionOutputProjectionShape shape) {
  evaluate(input, params, work, out, nullptr, shape);
}

void trace_attention_output_projection_for_shape(
    std::span<const std::uint16_t> input,
    AttentionOutputProjectionParams params,
    AttentionOutputProjectionWorkspace work, std::span<std::uint16_t> out,
    AttentionOutputProjectionTrace trace,
    AttentionOutputProjectionShape shape) {
  evaluate(input, params, work, out, &trace, shape);
}

void trace_attention_output_projection(
    std::span<const std::uint16_t> input,
    AttentionOutputProjectionParams params,
    AttentionOutputProjectionWorkspace work, std::span<std::uint16_t> out,
    AttentionOutputProjectionTrace trace) {
  evaluate(input, params, work, out, &trace, kModelShape);
}

}  // namespace detail

void attention_output_projection(std::span<const std::uint16_t> input,
                                 AttentionOutputProjectionParams params,
                                 AttentionOutputProjectionWorkspace work,
                                 std::span<std::uint16_t> out) {
  evaluate(input, params, work, out, nullptr, kModelShape);
}

}  // namespace df::core
