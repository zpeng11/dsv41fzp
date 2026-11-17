#pragma once

#include "df/block/weights.h"
#include "df/core/ffn.h"

#include "../attn/ratio1_attention_sublayer.h"

#include <array>
#include <cstdint>
#include <span>

// Single-token Full Block. Attention state, current KV and selection are
// committed after FFN succeeds.
namespace df::block {

// Caller-owned storage. attention_residual_bf16 is the only new block
// temporary: it receives the Attention residual consumed by FFN. Current KV and
// selection stay in the runtime staged workspace until the FFN output exists.
struct Ratio1BlockWorkspace {
  df::attn::Ratio1AttentionSublayerWorkspace attention;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
};

struct Ratio1BlockBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};

struct Ratio1BlockResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
  df::attn::CandidateIndexerOutput selection;
};

Ratio1BlockResult ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out);

}  // namespace df::block
