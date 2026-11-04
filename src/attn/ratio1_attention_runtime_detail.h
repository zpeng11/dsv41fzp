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

// P0064 composing seam. The step input may be produced by the caller in its own
// workspace; input_is_generated keeps that write out of the external read set
// while still requiring it to be disjoint from every caller read. The state
// prefixes remain reads, while the state's full payload capacity is protected.
struct Ratio1AttentionRuntimePublished {
  std::span<std::uint16_t> current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};

void preflight_ratio1_runtime_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params,
    const Ratio1AttentionRuntimeWorkspace& work,
    Ratio1AttentionRuntimePublished out,
    const Ratio1AttentionRuntimeTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision, RangeCollector& ranges, bool input_is_generated);

void validate_ratio1_runtime_prefix_contents(
    std::uint32_t position, const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params, Ratio1AttentionShape shape);

void run_ratio1_runtime_uncommitted(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    unsigned max_precision);

void commit_ratio1_runtime_state(
    Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    std::uint32_t position) noexcept;

CandidateIndexerOutput publish_ratio1_runtime_selection(
    const Ratio1AttentionRuntimeWorkspace& work,
    Ratio1AttentionRuntimePublished out, Ratio1AttentionShape shape,
    std::uint32_t position) noexcept;

}  // namespace df::attn::detail
