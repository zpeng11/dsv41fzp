#pragma once

#include "df/attn/ratio1_reuse_attention_sublayer.h"
#include "df/core/ffn.h"

#include <array>
#include <cstdint>
#include <span>

// P0067 single-token ratio-1 Reuse complete block under
// docs/RATIO1_REUSE_BLOCK.md. Both half-layer descriptor groups are snapshotted
// by value and validated before evaluation. The Attention state advance and
// current-KV publication happen only after the complete block succeeds; this
// block produces no selection or candidate output.
namespace df::block {

struct Ratio1ReuseBlockParams {
  df::attn::Ratio1ReuseAttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

// Caller-owned storage. attention_residual_bf16 is the only new block
// temporary: it receives the Attention residual consumed by FFN. The Reuse
// current KV stays in the attention workspace until the FFN output exists.
struct Ratio1ReuseBlockWorkspace {
  df::attn::Ratio1ReuseAttentionSublayerWorkspace attention;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
};

struct Ratio1ReuseBlockBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
};

struct Ratio1ReuseBlockResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
};

Ratio1ReuseBlockResult ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out);

}  // namespace df::block
