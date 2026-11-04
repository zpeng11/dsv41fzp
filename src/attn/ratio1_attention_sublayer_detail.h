#pragma once

#include "df/attn/ratio1_attention_sublayer.h"

#include "attn_preflight.h"
#include "ratio1_attention_runtime_detail.h"

#include <cstdint>
#include <span>

// P0064 private same-core observation, reduced-shape and certification
// boundary. max_precision reaches only the ratio-1 runtime certification budget;
// mHC and RMSNorm keep their fixed budgets.
namespace df::attn::detail {

struct Ratio1AttentionSublayerTrace {
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16,
      attention_hidden_bf16;
};

Ratio1AttentionSublayerResult evaluate_ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out,
    const Ratio1AttentionSublayerTrace* trace = nullptr,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

Ratio1AttentionSublayerResult trace_ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out,
    Ratio1AttentionSublayerTrace trace,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
