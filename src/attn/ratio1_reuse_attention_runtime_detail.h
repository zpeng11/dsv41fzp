#pragma once

#include "ratio1_reuse_attention_runtime.h"

#include "ratio1_reuse_attention_detail.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0063 private same-core shape and certification boundary, without a trace API.
namespace df::attn::detail {

// Slides the local window by one current KV row and advances progress.
void advance_ratio1_reuse_runtime_window(
    Ratio1ReuseAttentionRuntimeState& state,
    std::span<const std::uint16_t> current_kv, std::size_t head_dim,
    std::uint32_t position,
    std::optional<std::size_t> local_rows_override = std::nullopt) noexcept;

void evaluate_ratio1_reuse_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288,
    std::optional<std::size_t> local_rows_override = std::nullopt);

}  // namespace df::attn::detail
