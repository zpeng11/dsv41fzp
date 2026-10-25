#pragma once

#include "df/block/layer1_block.h"

#include "../attn/engram_detail.h"
#include "swa_block_detail.h"

#include <array>
#include <cstdint>
#include <span>

// P0046 private same-core observation and reduced-matrix test shape. The
// Engram copies and the Block heads/head_dim stay fixed; the shared D and the
// remaining matrix dimensions may shrink for the same numerical core.
namespace df::block::detail {

struct Layer1BlockShape {
  SwaBlockShape block;
  df::attn::detail::EngramShape engram;
};

inline constexpr Layer1BlockShape kLayer1BlockModelShape{
    kSwaBlockModelShape, df::attn::detail::kEngramModelShape};

// The Engram residual seam and the two existing Attention-to-FFN observations.
// Only effective prefixes are written, and only after the complete call succeeds.
struct Layer1BlockTrace {
  std::span<std::uint16_t> engram_residual_bf16;
  std::span<std::uint16_t> attention_residual_bf16;
  std::span<std::uint32_t> attention_pre_bits;
};

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    Layer1BlockParams params, Layer1BlockWorkspace work,
    std::span<std::uint16_t> out, std::span<std::uint16_t> current_kv_out,
    const Layer1BlockTrace* trace,
    Layer1BlockShape shape = kLayer1BlockModelShape,
    unsigned engram_max_precision = 12288,
    unsigned swa_max_precision = 12288);

std::array<std::uint32_t, df::core::kMhcCopies> trace_layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    Layer1BlockParams params, Layer1BlockWorkspace work,
    std::span<std::uint16_t> out, std::span<std::uint16_t> current_kv_out,
    Layer1BlockTrace trace, unsigned engram_max_precision = 12288,
    unsigned swa_max_precision = 12288);

}  // namespace df::block::detail
