#pragma once

#include "df/attn/ratio1_attention.h"

#include "attn_preflight.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0058 private same-core model shape, observation and certification boundary.
namespace df::attn::detail {

struct Ratio1AttentionShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
};

inline constexpr Ratio1AttentionShape kRatio1AttentionModelShape{
    kRatio1AttentionDim, kRatio1AttentionQRank, kRatio1AttentionHeads,
    kRatio1AttentionHeadDim, kRatio1AttentionGroups, kRatio1AttentionORank,
    kRatio1AttentionIndexHeads, kRatio1AttentionIndexHeadDim};

struct Ratio1AttentionTrace {
  std::span<std::uint16_t> qr_bf16, rotated_q_bf16, candidates_bf16;
  std::span<std::int32_t> indices;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
};

void check_ratio1_attention_range(std::uintptr_t begin, std::size_t count,
                                std::size_t element_bytes);

Ratio1AttentionResult evaluate_ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace = nullptr,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

Ratio1AttentionResult trace_ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    Ratio1AttentionTrace trace,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

// Split preflight and execution over a committed prefix plus an optional
// generated tail row. The view changes only row addressing; the candidate
// selection, block pool and numerical stages stay identical. outputs_are_workspace
// registers the staged formal prefixes as workspace writes.
void preflight_ratio1_attention_view_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace);

void validate_ratio1_attention_view_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionShape shape, unsigned max_precision);

Ratio1AttentionResult run_ratio1_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
