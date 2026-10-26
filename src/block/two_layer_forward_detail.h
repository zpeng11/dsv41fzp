#pragma once

#include "df/block/two_layer_forward.h"

#include "layer1_block_detail.h"
#include "swa_block_detail.h"

#include <array>
#include <cstdint>
#include <span>

// P0047 private same-core observation and reduced-matrix test shape. The two
// layers share one SWA Block shape; Engram may shrink only its D/C/J. The trace
// holds only the actual cross-layer residual and pre handoff.
namespace df::block::detail {

using TwoLayerForwardShape = Layer1BlockShape;

inline constexpr TwoLayerForwardShape kTwoLayerForwardModelShape =
    kLayer1BlockModelShape;

struct TwoLayerForwardTrace {
  std::span<std::uint16_t> layer0_residual_bf16;
  std::span<std::uint32_t> layer0_next_pre_bits;
};

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    const TwoLayerForwardTrace* trace,
    TwoLayerForwardShape shape = kTwoLayerForwardModelShape,
    unsigned layer0_swa_max_precision = 12288,
    unsigned engram_max_precision = 12288,
    unsigned layer1_swa_max_precision = 12288);

std::array<std::uint32_t, df::core::kMhcCopies> trace_two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    TwoLayerForwardTrace trace, unsigned layer0_swa_max_precision = 12288,
    unsigned engram_max_precision = 12288,
    unsigned layer1_swa_max_precision = 12288);

}  // namespace df::block::detail
