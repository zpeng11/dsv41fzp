#pragma once

#include "df/attn/ratio1_attention_runtime.h"

#include "ratio1_attention_detail.h"

#include <cstdint>
#include <span>

// P0061 private same-core shape, minimal observation and certification boundary.
namespace df::attn::detail {

struct Ratio1AttentionRuntimeTrace {
  std::span<std::uint16_t> qr_bf16;
};

Ratio1AttentionResult evaluate_ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionRuntimeTrace* trace = nullptr,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

Ratio1AttentionResult trace_ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out,
    Ratio1AttentionRuntimeTrace trace,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
