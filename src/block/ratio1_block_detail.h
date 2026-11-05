#pragma once

#include "df/block/ratio1_block.h"

#include "../attn/ratio1_attention_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0065 private same-core observation and reduced-shape boundary. shape reduces
// only the Attention matrix dimensions; intermediate and expert_count pin the
// FFN table, while the Attention heads/head_dim stay model-fixed. max_precision
// reaches only the Attention certification budget; mHC, RMSNorm and FFN keep
// their fixed budgets.
namespace df::block::detail {

struct Ratio1BlockTrace {
  std::span<std::uint16_t> attention_residual_bf16;
  std::span<std::uint32_t> attention_pre_bits;
};

Ratio1BlockResult evaluate_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out,
    const Ratio1BlockTrace* trace = nullptr,
    df::attn::detail::Ratio1AttentionShape shape =
        df::attn::detail::kRatio1AttentionModelShape,
    std::size_t intermediate = 2304, std::size_t expert_count = 384,
    unsigned max_precision = 12288);

Ratio1BlockResult trace_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out, Ratio1BlockTrace trace,
    df::attn::detail::Ratio1AttentionShape shape =
        df::attn::detail::kRatio1AttentionModelShape,
    std::size_t intermediate = 2304, std::size_t expert_count = 384,
    unsigned max_precision = 12288);

}  // namespace df::block::detail
