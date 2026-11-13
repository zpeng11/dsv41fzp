#pragma once

#include "df/core/bf16_grouped_linear.h"
#include "df/core/mhc.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0050 fixed-model compressed rows under docs/ATTENTION.md. An odd position
// below kCompressedKvContext, the model payload lengths and workspace and row
// capacities are preconditions. Each stage checks the encodings it consumes and
// throws std::invalid_argument on nonfinite inputs or generated values; the row
// prefixes are written as they are quantized.
namespace df::attn {

inline constexpr std::size_t kCompressedKvHeadDim = 512;
inline constexpr std::size_t kCompressedKvIndexHeadDim = 128;
inline constexpr std::uint32_t kCompressedKvContext = 1'048'576;

struct CompressedKvParams {
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};
struct CompressedKvLocation {
  std::uint32_t group_start_position, cache_slot;
};
struct CompressedKvRows {
  std::span<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
};
struct CompressedKvWorkspace {
  df::core::Bf16GroupedLinearWorkspace wk;
  df::core::RmsNormWorkspace k_norm;
  df::core::RopeWorkspace index_rope, main_rope;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16, main_rotated_bf16;
};

CompressedKvLocation compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out);

}  // namespace df::attn
