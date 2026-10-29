#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0054 passive Full selection descriptor under
// docs/COMPRESSED_ATTENTION_RUNTIME.md section 6. It borrows the producer's
// storage, owns no state and performs no authentication.
namespace df::attn {

struct CompressedAttentionSelection {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> selected;
};

}  // namespace df::attn
