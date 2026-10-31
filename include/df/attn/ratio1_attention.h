#pragma once

#include "df/attn/candidate_indexer.h"
#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0058 single-token ratio-1 Full attention under docs/RATIO1_ATTENTION.md.
// Histories, workspace and all formal buffers are caller-owned. The four result
// roles commit together after every potentially failing numerical stage.
namespace df::attn {

inline constexpr std::size_t kRatio1AttentionDim = 5120;
inline constexpr std::size_t kRatio1AttentionQRank = 1280;
inline constexpr std::size_t kRatio1AttentionHeads = 64;
inline constexpr std::size_t kRatio1AttentionHeadDim = 512;
inline constexpr std::size_t kRatio1AttentionGroups = 8;
inline constexpr std::size_t kRatio1AttentionORank = 1024;
inline constexpr std::size_t kRatio1AttentionIndexHeads = 32;
inline constexpr std::size_t kRatio1AttentionIndexHeadDim = 128;
inline constexpr std::size_t kRatio1AttentionWindow = 128;
inline constexpr std::size_t kRatio1AttentionTopk = 512;

struct Ratio1AttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};

struct Ratio1AttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct Ratio1AttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> qr_bf16, projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> current_kv_bf16;
  CandidateIndexerWorkspace indexer;
  std::span<std::int32_t> selected, candidate_blocks;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};

struct Ratio1AttentionBuffers {
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};

struct Ratio1AttentionResult {
  std::span<const std::uint16_t> hidden_bf16, current_kv_bf16;
  CandidateIndexerOutput selection;
};

Ratio1AttentionResult ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out);

}  // namespace df::attn
