#pragma once

#include "df/block/weights.h"
#include "df/core/ffn.h"

#include "../attn/ratio1_reuse_attention_sublayer.h"

#include <array>
#include <cstdint>
#include <span>

// Single-token Reuse Block. Attention state and current KV are committed after
// FFN succeeds; selection and shared main rows are borrowed from the Full layer.
namespace df::block {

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
