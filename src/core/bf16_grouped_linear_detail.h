#pragma once

#include "df/core/bf16_grouped_linear.h"

namespace df::core::detail {

struct Bf16GroupedLinearTrace {
  std::span<std::uint32_t> accumulator_bits;
};

void trace_bf16_grouped_linear(std::span<const std::uint16_t> input,
                               Bf16GroupedMatrix matrix,
                               Bf16GroupedLinearWorkspace work,
                               std::span<std::uint16_t> out,
                               Bf16GroupedLinearTrace trace);

}  // namespace df::core::detail
