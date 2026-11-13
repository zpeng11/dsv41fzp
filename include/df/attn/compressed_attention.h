#pragma once

#include "df/attn/full_indexer.h"
#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0052 single-token Full compressed attention over an explicit two-way history
// under docs/ATTENTION.md. The public entry fixes the complete model
// shape, ratio 2 and top-k; every payload, history and workspace is caller-owned.
// Payload and history lengths and capacities are preconditions. Each stage
// checks the encodings it consumes and throws std::invalid_argument; external
// main-history scales must be strictly positive E4M3FN; certification
// exhaustion throws std::runtime_error. current_kv_out is written by the
// projection stage and hidden_out by the output projection.
namespace df::attn {

inline constexpr std::size_t kCompressedAttentionDim = 5120;
inline constexpr std::size_t kCompressedAttentionQRank = 1280;
inline constexpr std::size_t kCompressedAttentionHeads = 64;
inline constexpr std::size_t kCompressedAttentionHeadDim = 512;
inline constexpr std::size_t kCompressedAttentionGroups = 8;
inline constexpr std::size_t kCompressedAttentionORank = 1024;
inline constexpr std::size_t kCompressedAttentionIndexHeads = 32;
inline constexpr std::size_t kCompressedAttentionIndexHeadDim = 128;
inline constexpr std::size_t kCompressedAttentionWindow = 128;
inline constexpr std::size_t kCompressedAttentionTopk = 512;

struct CompressedAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};

struct CompressedAttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct CompressedAttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> qr_bf16, projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> current_kv_bf16;
  FullIndexerWorkspace indexer;
  std::span<std::int32_t> selected;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};

void compressed_attention(std::span<const std::uint16_t> input_bf16,
                          std::uint32_t position,
                          CompressedAttentionHistory history,
                          CompressedAttentionParams params,
                          CompressedAttentionWorkspace work,
                          std::span<std::uint16_t> hidden_out,
                          std::span<std::uint16_t> current_kv_out);

}  // namespace df::attn
