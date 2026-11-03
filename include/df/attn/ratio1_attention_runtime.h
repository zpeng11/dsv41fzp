#pragma once

#include "df/attn/ratio1_attention.h"
#include "df/attn/ratio1_kv.h"

#include <cstdint>
#include <span>

// P0061 caller-owned ratio-1 Full state. The current dual row, window and
// existing formal results commit together under docs/RATIO1_ATTENTION_RUNTIME.md.
namespace df::attn {

struct Ratio1AttentionRuntimeState {
  std::uint32_t next_position;
  Ratio1KvRows compressed;
  std::span<std::uint16_t> swa_bf16;
};

struct Ratio1AttentionRuntimeParams {
  Ratio1KvParams kv;
  Ratio1AttentionParams attention;
};

struct Ratio1AttentionRuntimeWorkspace {
  Ratio1KvWorkspace kv;
  Ratio1AttentionWorkspace attention;
  Ratio1KvRows new_rows;
  Ratio1AttentionBuffers staged;
};

Ratio1AttentionResult ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out);

}  // namespace df::attn
