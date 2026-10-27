#pragma once

#include "df/attn/full_indexer.h"

// P0051 same-core private shape, observation and certification boundary.
namespace df::attn::detail {

struct FullIndexerShape {
  std::size_t dim = kFullIndexerDim;
  std::size_t q_rank = kFullIndexerQRank;
  std::size_t heads = kFullIndexerHeads;
  std::size_t index_head_dim = kFullIndexerIndexHeadDim;
};

struct FullIndexerTrace {
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> score_bf16;
};

std::size_t evaluate_full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace = nullptr, FullIndexerShape shape = {},
    unsigned max_precision = 12288);

std::size_t trace_full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    FullIndexerTrace trace, FullIndexerShape shape = {},
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
