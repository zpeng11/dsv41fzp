#pragma once

#include "df/attn/candidate_pool.h"
#include "df/attn/full_indexer.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0055 ratio-1 explicit-history candidate indexer under
// docs/ATTENTION.md. The entry scores every visible history row once
// (N=position+1) and publishes two independent exits: the M slot selection and
// the P block-id candidate pool. Storage is engine-owned; shapes, the position
// and capacities are preconditions. Each stage checks the encodings it
// consumes, including every reconstructed history row; a nonfinite encoding or
// numerical-domain failure throws std::invalid_argument and certification
// exhaustion throws std::runtime_error, after which effective workspace and
// output prefixes may have changed. The successful path allocates no storage,
// uses no recursion and never reads or changes the floating-point environment.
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
