#pragma once

#include "df/attn/candidate_pool.h"
#include "df/attn/reindex_indexer.h"
#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0059 single-token ratio-1 Reindex main attention under
// docs/REINDEX_ATTENTION.md. The entry scores only the explicit source-layer
// candidate pool, consumes the selected global main rows and returns the new
// formal selection. Histories, pool and workspace are caller-owned; hidden,
// current KV and selection commit together after every numerical stage.
namespace df::attn {

inline constexpr std::size_t kReindexAttentionDim = 5120;
inline constexpr std::size_t kReindexAttentionQRank = 1280;
inline constexpr std::size_t kReindexAttentionHeads = 64;
inline constexpr std::size_t kReindexAttentionHeadDim = 512;
inline constexpr std::size_t kReindexAttentionGroups = 8;
inline constexpr std::size_t kReindexAttentionORank = 1024;
inline constexpr std::size_t kReindexAttentionIndexHeads = 32;
inline constexpr std::size_t kReindexAttentionIndexHeadDim = 128;
inline constexpr std::size_t kReindexAttentionWindow = 128;
inline constexpr std::size_t kReindexAttentionTopk = 512;

struct ReindexAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};

struct ReindexAttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct ReindexAttentionSelection {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> selected;
};

struct ReindexAttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> qr_bf16, projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> current_kv_bf16;
  ReindexIndexerWorkspace indexer;
  std::span<std::int32_t> selected;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};

struct ReindexAttentionBuffers {
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
  std::span<std::int32_t> selected;
};

struct ReindexAttentionResult {
  std::span<const std::uint16_t> hidden_bf16, current_kv_bf16;
  ReindexAttentionSelection selection;
};

ReindexAttentionResult reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out);

}  // namespace df::attn
