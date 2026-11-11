#pragma once

#include "df/attn/ratio1_reuse_attention_sublayer.h"

#include "attn_preflight.h"
#include "ratio1_reuse_attention_runtime_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0066 private same-core shape, observation and certification boundary.
// P0067 adds the metadata/contents/uncommitted/commit split used by the
// complete Reuse Block union preflight. The split is additive: the ordinary
// and observed entries keep their previous order and rejected-argument
// behavior.
namespace df::attn::detail {

struct Ratio1ReuseAttentionSublayerTrace {
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16,
      attention_hidden_bf16;
};

struct Ratio1ReuseAttentionSublayerCounts {
  std::size_t d, length;
};

Ratio1ReuseAttentionSublayerCounts
validate_ratio1_reuse_attention_sublayer_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    const Ratio1ReuseAttentionSublayerBuffers& out,
    const Ratio1ReuseAttentionSublayerTrace* trace,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape);

void preflight_ratio1_reuse_attention_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint16_t> current_kv,
    const Ratio1ReuseAttentionSublayerTrace* trace,
    Ratio1ReuseAttentionShape shape, unsigned max_precision,
    RangeCollector& ranges, bool residual_is_output);

void validate_ratio1_reuse_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    Ratio1ReuseAttentionShape shape,
    unsigned max_precision = 12288);

// Runs the accepted numerical path through hc_post without committing the
// runtime state or publishing current KV/observation copies. Preflighted by the
// caller.
void evaluate_ratio1_reuse_attention_sublayer_uncommitted(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint32_t> next_pre,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288);

// Commits the state advance and copies the already-computed current KV. No
// numeric failure is possible after this entry starts.
void commit_ratio1_reuse_attention_sublayer(
    Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionWorkspace& work,
    Ratio1ReuseAttentionShape shape, std::uint32_t position,
    std::span<std::uint16_t> current_kv);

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
