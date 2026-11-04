#pragma once

#include "df/attn/reindex_attention.h"

#include <cstdint>
#include <span>

// P0062 caller-owned ratio-1 Reindex step state. The local window and progress
// advance with the existing formal result under docs/REINDEX_ATTENTION_RUNTIME.md;
// shared main/index rows and the source pool stay passive borrows.
namespace df::attn {

struct ReindexAttentionRuntimeState {
  std::uint32_t next_position;
  std::span<std::uint16_t> swa_bf16;
};

struct ReindexAttentionSharedHistory {
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};

struct ReindexAttentionRuntimeWorkspace {
  ReindexAttentionWorkspace attention;
  ReindexAttentionBuffers staged;
};

ReindexAttentionResult reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out);

}  // namespace df::attn
