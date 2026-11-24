#pragma once

#include "df/attn/reuse_compressed_attention.h"

#include "attn_preflight.h"
#include "compressed_attention_core.h"

#include <cstddef>
#include <cstdint>

// P0054 private same-core shape and observation boundary.
namespace df::attn::detail {

struct ReuseCompressedAttentionShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
};

inline constexpr ReuseCompressedAttentionShape
    kReuseCompressedAttentionModelShape{
        kReuseCompressedAttentionDim,    kReuseCompressedAttentionQRank,
        kReuseCompressedAttentionHeads,  kReuseCompressedAttentionHeadDim,
        kReuseCompressedAttentionGroups, kReuseCompressedAttentionORank};

struct ReuseCompressedAttentionTrace {
  std::span<std::uint16_t> rotated_q_bf16;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  std::span<std::uint16_t> attention_bf16;
  std::span<std::uint16_t> inverse_bf16;
};

void evaluate_reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection,
    ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const ReuseCompressedAttentionTrace* trace = nullptr,
    ReuseCompressedAttentionShape shape = kReuseCompressedAttentionModelShape,
    unsigned max_precision = 12288, bool parameters_bound = false);

void trace_reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection,
    ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    ReuseCompressedAttentionTrace trace,
    ReuseCompressedAttentionShape shape = kReuseCompressedAttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
