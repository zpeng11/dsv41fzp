#pragma once

#include "df/attn/compressed_attention.h"
#include "df/attn/compressed_attention_selection.h"
#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0054 single-token Reuse attention over a source layer's explicit shared
// main rows and published selection under docs/ATTENTION.md.
// The entry fixes the complete model shape and ratio 2; it never runs a
// Compressor, index-K projection or Indexer. History lengths, a selection
// published for this position with strictly ascending visible slots and
// workspace capacities are preconditions. Each stage checks the encodings it
// consumes; shared main-history scales must be strictly positive E4M3FN.
// current_kv_out and hidden_out are written by the shared core.
namespace df::attn {

inline constexpr std::size_t kReuseCompressedAttentionDim =
    kCompressedAttentionDim;
inline constexpr std::size_t kReuseCompressedAttentionQRank =
    kCompressedAttentionQRank;
inline constexpr std::size_t kReuseCompressedAttentionHeads =
    kCompressedAttentionHeads;
inline constexpr std::size_t kReuseCompressedAttentionHeadDim =
    kCompressedAttentionHeadDim;
inline constexpr std::size_t kReuseCompressedAttentionGroups =
    kCompressedAttentionGroups;
inline constexpr std::size_t kReuseCompressedAttentionORank =
    kCompressedAttentionORank;

struct ReuseCompressedAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
};

struct ReuseCompressedAttentionParams {
  df::core::AttentionProjectionParams projection;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct ReuseCompressedAttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
};

void reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection,
    ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);

}  // namespace df::attn
