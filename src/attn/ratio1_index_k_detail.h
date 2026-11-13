#pragma once

#include "df/attn/ratio1_index_k.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0055 private same-core shape, observation and certification boundary.
namespace df::attn::detail {

struct Ratio1IndexKShape {
  std::size_t dim = kRatio1IndexKDim;
  std::size_t head_dim = kRatio1IndexKHeadDim;
  std::size_t index_head_dim = kRatio1IndexKIndexHeadDim;
};

struct Ratio1IndexKTrace {
  std::span<std::uint16_t> projected_bf16, latent_bf16;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16;
};

// Ordinary and observing entries share one core. A max_precision of 1 through
// 12288 is a precondition; the public entry passes 12288.
Ratio1IndexKRow evaluate_ratio1_index_k(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1IndexKParams params, Ratio1IndexKWorkspace work,
    std::span<std::uint8_t> packed_out, std::span<std::uint8_t> scales_out,
    const Ratio1IndexKTrace* trace = nullptr, Ratio1IndexKShape shape = {},
    unsigned max_precision = 12288);

Ratio1IndexKRow trace_ratio1_index_k(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1IndexKParams params, Ratio1IndexKWorkspace work,
    std::span<std::uint8_t> packed_out, std::span<std::uint8_t> scales_out,
    Ratio1IndexKTrace trace, Ratio1IndexKShape shape = {},
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
