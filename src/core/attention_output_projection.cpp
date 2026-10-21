#include "df/core/attention_output_projection.h"

#include "attention_output_projection_detail.h"
#include "bf16_grouped_linear_detail.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace df::core {
namespace {

using ConstBytes = std::span<const std::byte>;
using MutableBytes = std::span<std::byte>;
using Shape = detail::AttentionOutputProjectionShape;
using Trace = detail::AttentionOutputProjectionTrace;

constexpr Shape kModelShape{5120, 8, 1024, 4096};

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("attention output projection count overflows size_t");
  }
  return left * right;
}

template <class T>
void check_range(std::span<T> values) {
  const std::size_t bytes = checked_product(values.size(), sizeof(T));
  const auto address = reinterpret_cast<std::uintptr_t>(values.data());
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) {
    throw std::invalid_argument(
        "attention output projection address range overflows uintptr_t");
  }
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument(
        "attention output projection nonempty span is null");
  }
}

template <class T>
void check_capacity(std::span<T> values, std::size_t required) {
  check_range(values);
  if (values.size() < required) {
    throw std::invalid_argument(
        "attention output projection capacity is too small");
  }
}

void require_disjoint(ConstBytes left, MutableBytes right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

void require_disjoint(MutableBytes left, MutableBytes right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

void validate_metadata(std::span<const std::uint16_t> input,
                       const AttentionOutputProjectionParams& params,
                       const AttentionOutputProjectionWorkspace& work,
                       std::span<std::uint16_t> out, const Trace* trace,
                       Shape shape, std::size_t middle) {
  if (params.wo_a.g != shape.g || params.wo_a.n != shape.n ||
      params.wo_a.k != shape.k || params.wo_b.n != shape.d ||
      params.wo_b.k != middle) {
    throw std::invalid_argument(
        "attention output projection parameter shapes do not match");
  }

  const auto grouped_counts = detail::check_bf16_grouped_counts(
      params.wo_a.g, params.wo_a.n, params.wo_a.k);
  if (input.size() != grouped_counts.input_count ||
      params.wo_a.weight_bf16.size() != grouped_counts.weight_count) {
    throw std::invalid_argument(
        "attention output projection payload lengths do not match shape");
  }
  df::quant::detail::validate_fp8_matrix(params.wo_b);

  check_range(input);
  check_range(params.wo_a.weight_bf16);
  check_capacity(work.wo_a.accumulator_bits, middle);
  check_capacity(work.wo_a_bf16, middle);
  check_capacity(work.wo_b.input_codes, middle);
  check_capacity(work.wo_b.input_scales, middle / 32);
  check_capacity(work.result_bf16, shape.d);
  check_capacity(out, shape.d);
  if (trace != nullptr) {
    check_capacity(trace->wo_a_accumulator_bits, middle);
    check_capacity(trace->wo_a_bf16, middle);
    check_capacity(trace->wo_b_codes, middle);
    check_capacity(trace->wo_b_scales, middle / 32);
  }
}

std::array<ConstBytes, 4> readonly_ranges(
    std::span<const std::uint16_t> input,
    const AttentionOutputProjectionParams& params) {
  return {std::as_bytes(input), std::as_bytes(params.wo_a.weight_bf16),
          std::as_bytes(params.wo_b.w_codes),
          std::as_bytes(params.wo_b.scale_b)};
}

std::array<MutableBytes, 5> workspace_prefixes(
    const AttentionOutputProjectionWorkspace& work, Shape shape,
    std::size_t middle) {
  return {std::as_writable_bytes(
              work.wo_a.accumulator_bits.first(middle)),
          std::as_writable_bytes(work.wo_a_bf16.first(middle)),
          std::as_writable_bytes(work.wo_b.input_codes.first(middle)),
          std::as_writable_bytes(work.wo_b.input_scales.first(middle / 32)),
          std::as_writable_bytes(work.result_bf16.first(shape.d))};
}

void validate_storage(std::span<const std::uint16_t> input,
                      const AttentionOutputProjectionParams& params,
                      const AttentionOutputProjectionWorkspace& work,
                      std::span<std::uint16_t> out, const Trace* trace,
                      Shape shape, std::size_t middle) {
  const auto reads = readonly_ranges(input, params);
  const auto scratch = workspace_prefixes(work, shape, middle);
  std::array<MutableBytes, 5> full_outputs{};
  std::array<MutableBytes, 5> output_prefixes{};
  std::size_t output_count = 0;
  const auto add_output = [&](auto values, std::size_t count) {
    full_outputs[output_count] = std::as_writable_bytes(values);
    output_prefixes[output_count++] =
        std::as_writable_bytes(values.first(count));
  };
  add_output(out, shape.d);
  if (trace != nullptr) {
    add_output(trace->wo_a_accumulator_bits, middle);
    add_output(trace->wo_a_bf16, middle);
    add_output(trace->wo_b_codes, middle);
    add_output(trace->wo_b_scales, middle / 32);
  }

  for (std::size_t index = 0; index < scratch.size(); ++index) {
    for (const auto read : reads) {
      require_disjoint(read, scratch[index]);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      require_disjoint(scratch[previous], scratch[index]);
    }
    for (std::size_t output = 0; output < output_count; ++output) {
      require_disjoint(scratch[index], full_outputs[output]);
    }
  }
  for (std::size_t index = 0; index < output_count; ++index) {
    for (const auto read : reads) {
      require_disjoint(read, output_prefixes[index]);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      require_disjoint(full_outputs[previous], full_outputs[index]);
    }
  }
}

void require_finite(std::span<const std::uint16_t> values) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(
          "attention output projection requires finite external BF16");
    }
  }
}

void evaluate(std::span<const std::uint16_t> input,
              AttentionOutputProjectionParams params,
              AttentionOutputProjectionWorkspace work,
              std::span<std::uint16_t> out, const Trace* trace, Shape shape) {
  const std::size_t middle =
      detail::check_attention_output_projection_shape(shape);
  validate_metadata(input, params, work, out, trace, shape, middle);
  validate_storage(input, params, work, out, trace, shape, middle);
  require_finite(input);
  require_finite(params.wo_a.weight_bf16);
  df::quant::detail::validate_fp8_matrix_contents(params.wo_b);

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
  const Bf16GroupedCounts grouped =
      check_bf16_grouped_counts(shape.g, shape.n, shape.k);
  const std::size_t middle = grouped.output_count;
  (void)df::quant::detail::check_fp8_linear_counts(shape.d, middle);
  (void)checked_product(shape.d, sizeof(std::uint16_t));
  (void)checked_product(middle, sizeof(std::uint8_t));
  (void)checked_product(middle / 32, sizeof(std::uint8_t));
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
