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

// P0077 construction-bound seam: the matrix was validated once at construction,
// so this narrow entry skips the full weight rescan. It shares the ordinary core,
// keeps the per-step input check and every generated product/accumulator failure
// check, and treats shapes and capacities as debug preconditions.
void run_bf16_grouped_linear(std::span<const std::uint16_t> input,
                             Bf16GroupedMatrix matrix,
                             Bf16GroupedLinearWorkspace work,
                             std::span<std::uint16_t> out);

}  // namespace df::core::detail
