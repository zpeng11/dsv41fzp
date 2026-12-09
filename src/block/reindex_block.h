#pragma once

#include "df/attn/reindex_attention.h"
#include "df/attn/reindex_attention_runtime.h"
#include "df/block/weights.h"
#include "df/core/ffn.h"

#include "../attn/reindex_attention_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// Single-token ratio-1 Reindex complete block. The Attention half runs
// uncommitted into block-owned temporaries; the layer window, position and
// formal current KV and selection are published only after the FFN succeeds.
namespace df::block::detail {

struct ReindexBlockWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  df::attn::ReindexAttentionWorkspace attention;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
};

struct ReindexBlockBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
  std::span<std::int32_t> selected;
};

struct ReindexBlockResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
  df::attn::ReindexAttentionSelection selection;
};

// Binding pass: validates layer weights and the FFN table once. Storage is
// owned by the session.
void validate_reindex_block_binding(
    const ReindexBlockParams& params, const ReindexBlockWorkspace& work,
    const ReindexBlockBuffers& out,
    df::attn::detail::ReindexAttentionShape shape =
        df::attn::detail::kReindexAttentionModelShape,
    std::size_t intermediate = 2304, std::size_t expert_count = 384,
    unsigned max_precision = 12288);

// Numeric core for a binding already accepted by validate and a state at
// `position`. It retains the finite-domain rejections of the composed stages
// but repeats no shape or weight checks.
ReindexBlockResult run_reindex_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::ReindexAttentionRuntimeState& state,
    df::attn::ReindexAttentionSharedHistory shared,
    df::attn::CandidatePool pool, ReindexBlockParams params,
    ReindexBlockWorkspace work, ReindexBlockBuffers out,
    df::attn::detail::ReindexAttentionShape shape =
        df::attn::detail::kReindexAttentionModelShape,
    unsigned max_precision = 12288,
    std::optional<std::size_t> local_rows_override = std::nullopt);

}  // namespace df::block::detail
