#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0060 read-only ratio-1 formal selection borrowed by the Reuse consumer.
// The descriptor snapshots only these fields; all payload storage stays with
// the caller for the whole call.
namespace df::attn {

struct Ratio1ReuseSelection {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> selected;
};

}  // namespace df::attn
