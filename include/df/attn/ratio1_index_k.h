#pragma once

#include "df/core/bf16_grouped_linear.h"
#include "df/core/mhc.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0055 ratio-1 index-K row production under docs/ATTENTION.md
// sections 1, 2.1 and 4. The fixed model shape produces the row for one token:
// the position is both the row slot and the RoPE anchor, and no gate, pending
// pair or main KV is involved. Storage is engine-owned; shapes, the position
// and capacities are preconditions. Each stage checks the encodings it
// consumes and throws std::invalid_argument on a nonfinite encoding or
// numerical-domain failure, after which effective workspace and output
// prefixes may have changed; certification exhaustion throws
// std::runtime_error. The successful integer path allocates no storage, uses
// no recursion and never reads or changes the floating-point environment.
namespace df::attn {

inline constexpr std::size_t kRatio1IndexKDim = 5120;
inline constexpr std::size_t kRatio1IndexKHeadDim = 512;
inline constexpr std::size_t kRatio1IndexKIndexHeadDim = 128;
inline constexpr std::uint32_t kRatio1IndexKContext = 1'048'576;

struct Ratio1IndexKParams {
  std::span<const std::uint16_t> wkv_weight_bf16, norm_weight_bf16;
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};

struct Ratio1IndexKRow {
  std::uint32_t position;
  std::span<const std::uint8_t> packed, scales;
};

struct Ratio1IndexKWorkspace {
  df::core::Bf16GroupedLinearWorkspace projection, index_projection;
  df::core::RmsNormWorkspace norm, index_norm;
  df::core::RopeWorkspace rope;
  std::span<std::uint16_t> projected_bf16, latent_bf16;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16;
};

// The returned row borrows the effective prefixes of packed_out and scales_out.
Ratio1IndexKRow ratio1_index_k(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1IndexKParams params, Ratio1IndexKWorkspace work,
    std::span<std::uint8_t> packed_out, std::span<std::uint8_t> scales_out);

}  // namespace df::attn
