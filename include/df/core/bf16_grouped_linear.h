#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0039 grouped single-vector BF16 projection under docs/ATTENTION_PROJECTION.md.
namespace df::core {

struct Bf16GroupedMatrix {
  std::size_t g, n, k;
  std::span<const std::uint16_t> weight_bf16;
};

struct Bf16GroupedLinearWorkspace {
  std::span<std::uint32_t> accumulator_bits;
};

void bf16_grouped_linear(std::span<const std::uint16_t> input,
                         Bf16GroupedMatrix matrix,
                         Bf16GroupedLinearWorkspace work,
                         std::span<std::uint16_t> out);

}  // namespace df::core
