#pragma once

#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0042 single-token pure SWA composition under docs/SWA_ATTENTION.md.
// Caller-owned workspaces cover every stage; both formal outputs commit only
// after every numerical stage succeeds. Model dimensions follow docs/MODEL.md.
namespace df::attn {

inline constexpr std::size_t kSwaWindow = 128;

struct SwaAttentionParams {
  df::core::AttentionProjectionParams projection;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct SwaAttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> projected_q_bf16;
  std::span<std::uint16_t> projected_kv_bf16;
  df::core::RopeWorkspace forward_rope;
  df::core::RopeWorkspace inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16;
  std::span<std::uint16_t> rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes;
  std::span<std::uint8_t> kv_scales;
  std::span<std::uint16_t> current_kv_bf16;
  std::span<std::uint16_t> window_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16;
  std::span<std::uint16_t> inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};

void swa_attention(std::span<const std::uint16_t> input, std::uint32_t position,
                   std::span<const std::uint16_t> history,
                   SwaAttentionParams params, SwaAttentionWorkspace work,
                   std::span<std::uint16_t> hidden_out,
                   std::span<std::uint16_t> current_kv_out);

}  // namespace df::attn
