#pragma once

#include "df/block/ratio1_reuse_block.h"

#include "../attn/ratio1_reuse_attention_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0067 private same-core observation and reduced-shape boundary. shape reduces
// only the Attention matrix dimensions; intermediate and expert_count pin the
// FFN table, while the Attention heads/head_dim stay model-fixed. max_precision
// reaches only the Attention certification budget; mHC, RMSNorm and FFN keep
// their fixed budgets.
namespace df::block::detail {

struct Ratio1ReuseBlockTrace {
  std::span<std::uint16_t> attention_residual_bf16;
  std::span<std::uint32_t> attention_pre_bits;
};

Ratio1ReuseBlockResult evaluate_ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out,
    const Ratio1ReuseBlockTrace* trace = nullptr,
    df::attn::detail::Ratio1ReuseAttentionShape shape =
        df::attn::detail::kRatio1ReuseAttentionModelShape,
    std::size_t intermediate = 2304, std::size_t expert_count = 384,
    unsigned max_precision = 12288);

Ratio1ReuseBlockResult trace_ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out,
    Ratio1ReuseBlockTrace trace,
    df::attn::detail::Ratio1ReuseAttentionShape shape =
        df::attn::detail::kRatio1ReuseAttentionModelShape,
    std::size_t intermediate = 2304, std::size_t expert_count = 384,
    unsigned max_precision = 12288);

}  // namespace df::block::detail
