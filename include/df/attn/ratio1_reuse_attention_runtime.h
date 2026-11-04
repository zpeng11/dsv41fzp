#pragma once

#include "df/attn/ratio1_reuse_attention.h"

#include <cstdint>
#include <span>

// P0063 local progress and window under docs/RATIO1_REUSE_ATTENTION_RUNTIME.md.
// Shared main rows and the latest formal selection remain passive borrows;
// only a successful local step changes state and the two formal outputs.
namespace df::attn {

struct Ratio1ReuseAttentionRuntimeState {
  std::uint32_t next_position;
  std::span<std::uint16_t> swa_bf16;
};

struct Ratio1ReuseAttentionSharedHistory {
  std::span<const std::uint8_t> main_packed, main_scales;
};

void ratio1_reuse_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);

}  // namespace df::attn
