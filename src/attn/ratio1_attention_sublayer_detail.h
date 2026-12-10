#pragma once

#include "ratio1_attention_sublayer.h"

#include "attn_preflight.h"
#include "ratio1_attention_runtime_detail.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0064 private same-core observation, reduced-shape and certification
// boundary. max_precision reaches only the ratio-1 runtime certification budget;
// mHC and RMSNorm keep their fixed budgets.
//
// The metadata, contents and uncommitted entries are the complete Block's seams:
// it checks shapes and payloads first and commits the runtime state through the
// runtime seams after its FFN half.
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

// Runs the numerical path through hc_post without committing the runtime state
// or publishing current KV/selection.
void evaluate_ratio1_attention_sublayer_uncommitted(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint32_t> next_pre,
    Ratio1AttentionShape shape = kRatio1AttentionModelShape,
    unsigned max_precision = 12288,
    std::optional<std::size_t> local_rows_override = std::nullopt);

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
