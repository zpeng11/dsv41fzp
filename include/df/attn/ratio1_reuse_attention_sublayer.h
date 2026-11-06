#pragma once

#include "df/attn/ratio1_reuse_attention_runtime.h"
#include "df/core/mhc.h"

#include <array>
#include <cstdint>
#include <span>

// P0066 Reuse residual sublayer under docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md.
// Caller-owned state and results are published only after hc_post succeeds.
namespace df::attn {

struct Ratio1ReuseAttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  Ratio1ReuseAttentionParams attention;
};

struct Ratio1ReuseAttentionSublayerWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  Ratio1ReuseAttentionWorkspace attention;
};

struct Ratio1ReuseAttentionSublayerBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
};

struct Ratio1ReuseAttentionSublayerResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
};

Ratio1ReuseAttentionSublayerResult ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out);

}  // namespace df::attn
