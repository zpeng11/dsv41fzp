#pragma once

#include "df/attn/ratio1_attention_sublayer.h"
#include "df/core/ffn.h"

#include <array>
#include <cstdint>
#include <span>

// P0065 single-token ratio-1 Full complete block under docs/RATIO1_BLOCK.md.
// Both half-layer descriptor groups are snapshotted by value and validated
// before evaluation. The Attention state advance, FFN final residual and pre,
// and the Attention current KV/selection publication happen only after the
// complete block succeeds.
namespace df::block {

struct Ratio1BlockParams {
  df::attn::Ratio1AttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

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
