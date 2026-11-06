#pragma once

#include "df/attn/ratio1_reuse_attention.h"

#include "attn_preflight.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0060 private same-core model shape, observation and certification boundary.
namespace df::attn::detail {

struct Ratio1ReuseAttentionShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
};

inline constexpr Ratio1ReuseAttentionShape kRatio1ReuseAttentionModelShape{
    kRatio1ReuseAttentionDim,    kRatio1ReuseAttentionQRank,
    kRatio1ReuseAttentionHeads,  kRatio1ReuseAttentionHeadDim,
    kRatio1ReuseAttentionGroups, kRatio1ReuseAttentionORank};

struct Ratio1ReuseAttentionTrace {
  std::span<std::uint16_t> rotated_q_bf16, candidates_bf16;
  std::span<std::int32_t> indices;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
};

void check_ratio1_reuse_attention_range(std::uintptr_t begin,
                                        std::size_t count,
                                        std::size_t element_bytes);

void evaluate_ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const Ratio1ReuseAttentionTrace* trace = nullptr,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288);

void trace_ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    Ratio1ReuseAttentionTrace trace,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288);

// P0063 callers register all local-state roles before content validation and
// retain the existing final workspace values until their own no-fail commit.
void preflight_ratio1_reuse_attention_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const Ratio1ReuseAttentionTrace* trace, Ratio1ReuseAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool input_is_generated = false, bool outputs_are_workspace = false);

void validate_ratio1_reuse_attention_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionShape shape,
    unsigned max_precision, bool input_is_generated = false);

void run_ratio1_reuse_attention_uncommitted(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    Ratio1ReuseAttentionShape shape, unsigned max_precision);

}  // namespace df::attn::detail
