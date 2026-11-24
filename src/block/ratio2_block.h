#pragma once

#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/reuse_compressed_attention.h"
#include "df/block/weights.h"
#include "df/core/ffn.h"

#include <array>
#include <cstdint>
#include <span>

// P0077 single-token ratio-2 Full and Reuse complete Blocks. Attention state and
// the current KV/selection are committed only after FFN succeeds.
namespace df::block {

// Session-owned one-step staging. new_rows holds one generated compressed row
// and is independent of the committed history slots; commit copies it.
struct Ratio2BlockStaging {
  std::span<std::uint32_t> pending_kv_bits, pending_score_bits;
  df::attn::CompressedKvRows new_rows;
  std::span<std::uint16_t> attention_hidden_bf16;
  std::span<std::uint16_t> current_kv_bf16;
  std::span<std::int32_t> selected;
};

struct Ratio2BlockWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  df::attn::CompressedAttentionRuntimeWorkspace attention;
  Ratio2BlockStaging staging;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
};

struct Ratio2BlockBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
  std::span<std::int32_t> selected;
};

struct Ratio2BlockResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
  df::attn::CompressedAttentionSelection selection;
};

// Reuse keeps only its own progress and local window; main rows and the
// selection are borrowed from the Full layer of the same group.
struct Ratio2ReuseBlockState {
  std::uint32_t next_position;
  std::span<std::uint16_t> swa_bf16;
};

struct Ratio2ReuseSharedHistory {
  std::span<const std::uint8_t> main_packed, main_scales;
};

struct Ratio2ReuseBlockWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  df::attn::ReuseCompressedAttentionWorkspace attention;
  std::span<std::uint16_t> attention_hidden_bf16;
  std::span<std::uint16_t> current_kv_bf16;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
};

struct Ratio2ReuseBlockBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
};

struct Ratio2ReuseBlockResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
};

// Committed main prefix published to the Reuse layers after a Full step.
Ratio2ReuseSharedHistory ratio2_reuse_shared_history(
    const df::attn::CompressedAttentionRuntimeState& state,
    std::uint32_t position) noexcept;

}  // namespace df::block
