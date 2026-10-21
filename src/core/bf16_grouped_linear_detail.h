#pragma once

#include "df/core/bf16_grouped_linear.h"

namespace df::core::detail {

struct Bf16GroupedLinearTrace {
  std::span<std::uint32_t> accumulator_bits;
};

struct Bf16GroupedCounts {
  std::size_t input_count, weight_count, output_count;
};

Bf16GroupedCounts check_bf16_grouped_counts(std::size_t g, std::size_t n,
                                             std::size_t k);

void check_bf16_grouped_range(std::uintptr_t address, std::size_t count,
                              std::size_t element_size);

void trace_bf16_grouped_linear(std::span<const std::uint16_t> input,
                               Bf16GroupedMatrix matrix,
                               Bf16GroupedLinearWorkspace work,
                               std::span<std::uint16_t> out,
                               Bf16GroupedLinearTrace trace);

}  // namespace df::core::detail
