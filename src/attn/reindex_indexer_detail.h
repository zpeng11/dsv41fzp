#pragma once

#include "df/attn/reindex_indexer.h"

#include "full_indexer_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0056 same-core private shape, observation, pool expansion and selection
// seams. The public entry fixes the complete model shape.
namespace df::attn::detail {

using ReindexIndexerShape = FullIndexerShape;

struct ReindexIndexerTrace {
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::int32_t> pool_slots;
  std::span<std::uint16_t> pool_score_bf16;
};

std::span<const std::int32_t> evaluate_reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    const ReindexIndexerTrace* trace = nullptr, ReindexIndexerShape shape = {},
    unsigned max_precision = 12288);

std::span<const std::int32_t> trace_reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    ReindexIndexerTrace trace, ReindexIndexerShape shape = {},
    unsigned max_precision = 12288);

// Selection over an already validated finite score prefix and a strictly
// ascending nonnegative global-slot map. The helper validates lengths,
// capacities and ranges before writing only the actual M prefix and returns M.
std::size_t select_reindex_pool(std::span<const std::uint16_t> scores,
                                std::span<const std::int32_t> slots,
                                std::span<std::int32_t> selected);

// Expands validated ascending block ids into their ascending global slots
// without any history-sized storage and returns the expanded count.
std::size_t expand_reindex_pool(std::span<const std::int32_t> blocks,
                                std::size_t visible_rows,
                                std::span<std::int32_t> slots);

}  // namespace df::attn::detail
