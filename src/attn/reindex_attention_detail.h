#pragma once

#include "df/attn/reindex_attention.h"

#include "attn_preflight.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0059 private same-core model shape, observation and certification boundary.
namespace df::attn::detail {

struct ReindexAttentionShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
};

inline constexpr ReindexAttentionShape kReindexAttentionModelShape{
    kReindexAttentionDim, kReindexAttentionQRank, kReindexAttentionHeads,
    kReindexAttentionHeadDim, kReindexAttentionGroups, kReindexAttentionORank,
    kReindexAttentionIndexHeads, kReindexAttentionIndexHeadDim};

struct ReindexAttentionTrace {
  std::span<std::uint16_t> qr_bf16, rotated_q_bf16, candidates_bf16;
  std::span<std::int32_t> indices;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
};

ReindexAttentionResult evaluate_reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, const ReindexAttentionTrace* trace = nullptr,
    ReindexAttentionShape shape = kReindexAttentionModelShape,
    unsigned max_precision = 12288,
    std::optional<std::size_t> local_rows_override = std::nullopt);

ReindexAttentionResult trace_reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, ReindexAttentionTrace trace,
    ReindexAttentionShape shape = kReindexAttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
