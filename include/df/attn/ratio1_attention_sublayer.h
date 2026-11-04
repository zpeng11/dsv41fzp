#pragma once

#include "df/attn/ratio1_attention_runtime.h"
#include "df/core/mhc.h"

#include <array>
#include <cstdint>
#include <span>

// P0064 single-sequence ratio-1 Full residual sublayer under
// docs/RATIO1_ATTENTION_SUBLAYER.md. Descriptors are copied; borrowed payloads
// stay stable for the call. The union preflight validates every external
// material before any caller storage is written; the updated state, residual,
// next pre, current KV row and selection commit only after the whole sublayer
// succeeded.
namespace df::attn {

struct Ratio1AttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  Ratio1AttentionRuntimeParams attention;
};

struct Ratio1AttentionSublayerWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  Ratio1AttentionRuntimeWorkspace attention;
};

struct Ratio1AttentionSublayerBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};

struct Ratio1AttentionSublayerResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
  CandidateIndexerOutput selection;
};

Ratio1AttentionSublayerResult ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out);

}  // namespace df::attn
