#pragma once

#include "df/core/bf16_grouped_linear.h"
#include "df/core/rope.h"
#include "df/quant/fp8_linear.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0051 explicit-history single-query Full indexer under docs/ATTENTION.md.
// The public entry uses the fixed model shape, ratio 2 and top-k 512. Callers
// supply every payload and the complete workspace; only the returned prefix of
// out is written. Metadata, capacities and storage separation are checked before
// content, and all external content before the first caller write. External
// rejection throws std::invalid_argument and leaves caller storage unchanged;
// runtime numerical-domain failure throws std::invalid_argument after only
// effective workspace prefixes may have changed; certification exhaustion throws
// std::runtime_error and internal fixed-capacity exhaustion throws
// std::overflow_error. The successful integer path allocates no storage, uses no
// recursion and never reads or changes the floating-point environment.
namespace df::attn {

inline constexpr std::size_t kFullIndexerDim = 5120;
inline constexpr std::size_t kFullIndexerQRank = 1280;
inline constexpr std::size_t kFullIndexerHeads = 32;
inline constexpr std::size_t kFullIndexerIndexHeadDim = 128;
inline constexpr std::size_t kFullIndexerTopk = 512;
inline constexpr std::uint32_t kFullIndexerContext = 1'048'576;

struct FullIndexerParams {
  df::quant::Fp8Matrix wq_b;
  std::span<const std::uint16_t> weights_proj_bf16;
};

struct FullIndexerHistory {
  std::span<const std::uint8_t> packed, scales;
};

struct FullIndexerWorkspace {
  df::quant::Fp8LinearWorkspace q_projection;
  df::core::Bf16GroupedLinearWorkspace weights_projection;
  df::core::RopeWorkspace q_rope;
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16, q_reconstructed_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> k_row_bf16, score_bf16;
  std::span<std::int32_t> selected;
};

std::size_t full_indexer(std::span<const std::uint16_t> x_bf16,
                         std::span<const std::uint16_t> qr_bf16,
                         std::uint32_t position, FullIndexerHistory history,
                         FullIndexerParams params, FullIndexerWorkspace work,
                         std::span<std::int32_t> out);

}  // namespace df::attn
