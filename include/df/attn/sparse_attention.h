#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0041 single-query sparse attention; model dimensions are defined by docs/MODEL.md.
namespace df::attn {

inline constexpr std::size_t kAttentionHeads = 64;
inline constexpr std::size_t kAttentionHeadDim = 512;
inline constexpr std::size_t kAttentionKvRows = 1'048'576 + 128;
inline constexpr std::size_t kAttentionSlots = 128 + 512;
inline constexpr std::size_t kAttentionBlock = 64;

struct SparseAttentionWorkspace {
  std::span<std::uint32_t> score_bits;
  std::span<std::uint32_t> exp_bits;
  std::span<std::uint16_t> weight_bf16;
  std::span<std::uint32_t> max_bits;
  std::span<std::uint32_t> rescale_bits;
  std::span<std::uint32_t> block_sum_bits;
  std::span<std::uint32_t> running_sum_bits;
  std::span<std::uint32_t> numerator_bits;
  std::span<std::uint32_t> normalized_bits;
  std::span<std::uint32_t> sink_exp_bits;
  std::span<std::uint32_t> normalizer_bits;
};

void sparse_attention(std::span<const std::uint16_t> q,
                      std::span<const std::uint16_t> kv, std::size_t kv_rows,
                      std::span<const std::int32_t> indices,
                      std::span<const std::uint32_t> sink,
                      SparseAttentionWorkspace work,
                      std::span<std::uint16_t> out);

}  // namespace df::attn
