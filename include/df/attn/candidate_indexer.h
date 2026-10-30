#pragma once

#include "df/attn/candidate_pool.h"
#include "df/attn/full_indexer.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0055 ratio-1 explicit-history candidate indexer under
// docs/CANDIDATE_INDEXER.md. The entry scores every visible history row once
// (N=position+1) and publishes two independent exits: the M slot selection and
// the P block-id candidate pool. Callers supply every payload, the complete
// workspace and both formal outputs. Metadata, capacities and storage
// separation are checked before content; all N reconstructed history rows and
// every external payload are checked before evaluation writes the workspace.
// All potentially failing work completes before either formal output or the
// trace is written. External rejection throws std::invalid_argument and leaves
// caller storage unchanged; runtime numerical-domain failure throws
// std::invalid_argument after only effective workspace prefixes may have
// changed; certification exhaustion throws std::runtime_error and internal
// fixed-capacity exhaustion throws std::overflow_error. The successful path
// allocates no storage, uses no recursion and never reads or changes the
// floating-point environment.
namespace df::attn {

struct CandidateIndexerOutput {
  std::span<const std::int32_t> selected;
  CandidatePool pool;
};

struct CandidateIndexerWorkspace {
  FullIndexerWorkspace indexer;
  std::span<std::uint16_t> block_score_bf16;
  std::span<std::int32_t> candidate_blocks;
};

CandidateIndexerOutput candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out);

}  // namespace df::attn
