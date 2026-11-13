#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0053 private history views shared by the attention components and the
// cross-step runtime.
namespace df::attn::detail {

// One committed contiguous prefix plus an optional single generated row. Row
// access never copies history: prefix bytes stay in the caller's state, the
// optional tail stays in the step workspace.
struct SplitRows {
  std::span<const std::uint8_t> prefix;
  std::span<const std::uint8_t> tail;
  std::size_t prefix_rows = 0;

  bool has_tail() const noexcept { return !tail.empty(); }
  std::size_t rows() const noexcept { return prefix_rows + (has_tail() ? 1 : 0); }

  std::span<const std::uint8_t> row(std::size_t index,
                                    std::size_t stride) const noexcept {
    if (index < prefix_rows) {
      return prefix.subspan(index * stride, stride);
    }
    return tail.first(stride);
  }
};

struct FullIndexerHistoryView {
  SplitRows packed, scales;
  bool check_prefix_contents = true;
  bool tail_generated = false;
};

struct CompressedAttentionHistoryView {
  std::span<const std::uint16_t> swa_bf16;
  SplitRows main_packed, main_scales, index_packed, index_scales;
  bool check_prefix_contents = true;
  bool tail_generated = false;
};

}  // namespace df::attn::detail
