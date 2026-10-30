#pragma once

#include "df/attn/candidate_pool.h"
#include "df/attn/full_indexer.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0056 pooled ratio-1 Reindex retrieval under docs/REINDEX_INDEXER.md.
// The entry reuses the Full Q/mixing-weight and row-score stages while scoring
// only the globally ascending slots expanded from the source-layer candidate
// pool. Metadata, capacities and storage separation are checked before content;
// the pool structure and every consumed external payload before any caller
// write. Rejection throws std::invalid_argument without changing caller
// storage, certification exhaustion throws std::runtime_error, and internal
// fixed-capacity exhaustion throws std::overflow_error. The successful path
// allocates no storage, uses no recursion and never reads or changes the
// floating-point environment; the returned span borrows exactly the selection
// prefix of selected_out.
namespace df::attn {

struct ReindexIndexerWorkspace {
  df::quant::Fp8LinearWorkspace q_projection;
  df::core::Bf16GroupedLinearWorkspace weights_projection;
  df::core::RopeWorkspace q_rope;
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16,
      q_reconstructed_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> k_row_bf16, pool_score_bf16;
  std::span<std::int32_t> pool_slots, selected;
};

std::span<const std::int32_t> reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out);

}  // namespace df::attn
