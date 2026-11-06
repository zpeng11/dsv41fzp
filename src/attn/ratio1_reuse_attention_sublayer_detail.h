#pragma once

#include "df/attn/ratio1_reuse_attention_sublayer.h"

#include "ratio1_reuse_attention_runtime_detail.h"

// P0066 private same-core shape, observation and certification boundary.
namespace df::attn::detail {

struct Ratio1ReuseAttentionSublayerTrace {
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16,
      attention_hidden_bf16;
};

Ratio1ReuseAttentionSublayerResult evaluate_ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out,
    const Ratio1ReuseAttentionSublayerTrace* trace = nullptr,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288);

Ratio1ReuseAttentionSublayerResult trace_ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out,
    Ratio1ReuseAttentionSublayerTrace trace,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
