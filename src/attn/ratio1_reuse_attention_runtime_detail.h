#pragma once

#include "df/attn/ratio1_reuse_attention_runtime.h"

#include "ratio1_reuse_attention_detail.h"

#include <cstdint>
#include <span>

// P0063 private same-core shape and certification boundary, without a trace API.
namespace df::attn::detail {

void evaluate_ratio1_reuse_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    Ratio1ReuseAttentionShape shape = kRatio1ReuseAttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
