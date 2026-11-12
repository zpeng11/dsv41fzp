#pragma once

#include "df/core/mhc.h"
#include "df/quant/fp8_linear.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0038 pre-RoPE projection under docs/ATTENTION.md. Matrix shapes, payload
// lengths and workspace capacities are preconditions; each stage checks the
// encodings it consumes, so a failure may change workspace prefixes only, while
// both outputs are written after both branches succeed. Model dimensions follow
// docs/MODEL.md section 1.
namespace df::core {

inline constexpr std::size_t kAttentionDim = 5120;
inline constexpr std::size_t kAttentionRank = 1280;
inline constexpr std::size_t kAttentionHeads = 64;
inline constexpr std::size_t kAttentionHeadDim = 512;

struct AttentionProjectionParams {
  df::quant::Fp8Matrix wq_a, wq_b, wkv;
  std::span<const std::uint16_t> q_norm_weight, kv_norm_weight;
};

struct AttentionProjectionWorkspace {
  df::quant::Fp8LinearWorkspace q_a_linear, q_b_linear, kv_linear;
  RmsNormWorkspace q_norm, kv_norm;
  std::span<std::uint16_t> q_a_bf16, qr_bf16, kv_projected_bf16;
  std::span<std::uint16_t> q_bf16, kv_bf16;
};

void attention_projection(std::span<const std::uint16_t> input,
                          AttentionProjectionParams params,
                          AttentionProjectionWorkspace work,
                          std::span<std::uint16_t> q_out,
                          std::span<std::uint16_t> kv_out);

}  // namespace df::core
