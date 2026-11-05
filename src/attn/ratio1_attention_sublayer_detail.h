#pragma once

#include "df/attn/ratio1_attention_sublayer.h"

#include "attn_preflight.h"
#include "ratio1_attention_runtime_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0064 private same-core observation, reduced-shape and certification
// boundary. max_precision reaches only the ratio-1 runtime certification budget;
// mHC and RMSNorm keep their fixed budgets.
//
// P0065 adds the metadata/contents/uncommitted split used by the complete Block
// union preflight. The split is additive: the ordinary and observed entries keep
// their previous order and rejected-argument behavior.
namespace df::attn::detail {

struct Ratio1AttentionSublayerTrace {
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16,
      attention_hidden_bf16;
};

struct Ratio1AttentionSublayerCounts {
  std::size_t d, length;
};

Ratio1AttentionSublayerCounts validate_ratio1_attention_sublayer_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params,
    const Ratio1AttentionSublayerWorkspace& work,
    const Ratio1AttentionSublayerBuffers& out,
    const Ratio1AttentionSublayerTrace* trace,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape);

void validate_ratio1_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params);

// Runs the accepted numerical path through hc_post without committing the
// runtime state or publishing current KV/selection. Preflighted by the caller.
void evaluate_ratio1_attention_sublayer_uncommitted(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint32_t> next_pre,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288);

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
