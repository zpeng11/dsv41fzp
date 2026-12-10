#pragma once

#include "df/attn/reindex_attention_runtime.h"

#include "reindex_attention_detail.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0062 private same-core shape, minimal observation and certification boundary.
namespace df::attn::detail {

struct ReindexAttentionRuntimeTrace {
  std::span<std::uint16_t> qr_bf16;
};

ReindexAttentionResult evaluate_reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out,
    const ReindexAttentionRuntimeTrace* trace = nullptr,
    ReindexAttentionShape shape = kReindexAttentionModelShape,
    unsigned max_precision = 12288,
    std::optional<std::size_t> local_rows_override = std::nullopt);

ReindexAttentionResult trace_reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out,
    ReindexAttentionRuntimeTrace trace,
    ReindexAttentionShape shape = kReindexAttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
