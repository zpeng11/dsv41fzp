#pragma once

#include "df/core/bf16_grouped_linear.h"
#include "df/core/mhc.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0057: one pre-RoPE latent supplies both rows; detailed contracts are in
// docs/ATTENTION.md. Shapes, the position and capacities are preconditions.
// Each stage checks the encodings it consumes; a numerical failure may leave
// effective workspace and out prefixes partially written.
namespace df::attn {

inline constexpr std::size_t kRatio1KvDim = 5120;
inline constexpr std::size_t kRatio1KvHeadDim = 512;
inline constexpr std::size_t kRatio1KvIndexHeadDim = 128;
inline constexpr std::uint32_t kRatio1KvContext = 1'048'576;

struct Ratio1KvParams {
  std::span<const std::uint16_t> wkv_weight_bf16, norm_weight_bf16;
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};

struct Ratio1KvRows {
  std::span<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
};

struct Ratio1KvResult {
  std::uint32_t position;
  std::span<const std::uint8_t> main_packed, main_scales;
  std::span<const std::uint8_t> index_packed, index_scales;
};

struct Ratio1KvWorkspace {
  df::core::Bf16GroupedLinearWorkspace projection, index_projection;
  df::core::RmsNormWorkspace norm, index_norm;
  df::core::RopeWorkspace index_rope, main_rope;
  std::span<std::uint16_t> projected_bf16, latent_bf16;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16, main_rotated_bf16;
  Ratio1KvRows staged;
};

// The returned rows borrow the effective prefixes of out, not the workspace.
Ratio1KvResult ratio1_kv(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out);

}  // namespace df::attn
