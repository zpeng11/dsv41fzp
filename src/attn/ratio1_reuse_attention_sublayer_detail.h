#pragma once

#include "ratio1_reuse_attention_sublayer.h"

#include "attn_preflight.h"
#include "ratio1_reuse_attention_runtime_detail.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0066 private same-core shape, observation and certification boundary.
// The metadata, preflight, contents, uncommitted and commit entries are the
// complete Reuse Block's seams: it checks shapes and payloads first and commits
// the window advance and current KV after its FFN half.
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
    std::uint32_t position, const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    std::span<std::uint16_t> attention_residual,
    Ratio1ReuseAttentionShape shape, unsigned max_precision);

void validate_ratio1_reuse_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    Ratio1ReuseAttentionShape shape,
    unsigned max_precision = 12288);

// Runs the numerical path through hc_post without committing the runtime state
// or publishing current KV/observation copies.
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
    unsigned max_precision = 12288,
    std::optional<std::size_t> local_rows_override = std::nullopt);

// Commits the state advance and copies the already-computed current KV.
void commit_ratio1_reuse_attention_sublayer(
    Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionWorkspace& work,
    Ratio1ReuseAttentionShape shape, std::uint32_t position,
    std::span<std::uint16_t> current_kv,
    std::optional<std::size_t> local_rows_override = std::nullopt);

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
