#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0055 passive block-id candidate pool under docs/CANDIDATE_INDEXER.md.
// Blocks are int32 ids into the fixed 8-row block grid; the descriptor borrows
// caller-owned storage and carries no runtime or workspace dependency.
namespace df::attn {

inline constexpr std::size_t kCandidateBlockSize = 8;
inline constexpr std::size_t kCandidateTopkBlocks = 2'048;

struct CandidatePool {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> blocks;
};

}  // namespace df::attn
