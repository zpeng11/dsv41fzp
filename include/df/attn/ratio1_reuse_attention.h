#pragma once

#include "df/attn/ratio1_reuse_selection.h"
#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0060 single-token ratio-1 Reuse attention over a formal selection and a
// source layer's shared main rows under docs/RATIO1_REUSE_ATTENTION.md. The
// entry fixes the complete model shape and ratio 1; it never runs a Compressor,
// index-K projection, Indexer or candidate-pool expansion.
namespace df::attn {

inline constexpr std::size_t kRatio1ReuseAttentionDim = 5120;
inline constexpr std::size_t kRatio1ReuseAttentionQRank = 1280;
inline constexpr std::size_t kRatio1ReuseAttentionHeads = 64;
inline constexpr std::size_t kRatio1ReuseAttentionHeadDim = 512;
inline constexpr std::size_t kRatio1ReuseAttentionGroups = 8;
inline constexpr std::size_t kRatio1ReuseAttentionORank = 1024;
inline constexpr std::size_t kRatio1ReuseAttentionWindow = 128;
inline constexpr std::size_t kRatio1ReuseAttentionTopk = 512;

struct Ratio1ReuseAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
};

struct Ratio1ReuseAttentionParams {
  df::core::AttentionProjectionParams projection;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct Ratio1ReuseAttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> current_kv_bf16, candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};

void ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);

}  // namespace df::attn
