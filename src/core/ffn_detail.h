#pragma once

#include "df/core/ffn.h"

#include <array>
#include <cstdint>
#include <span>

namespace df::core::detail {

struct FfnTrace {
  std::span<std::uint32_t> post_bits;
  std::span<std::uint32_t> comb_bits;
  std::span<std::uint16_t> collapsed_bf16;
  std::span<std::uint16_t> normalized_bf16;
  std::span<std::uint16_t> moe_bf16;
};

std::array<std::uint32_t, kMhcCopies> trace_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out,
    const FfnTrace& trace);

}  // namespace df::core::detail
