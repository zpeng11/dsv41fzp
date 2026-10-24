#pragma once

#include "df/attn/swa_sublayer.h"
#include "df/core/ffn.h"

#include <array>
#include <cstdint>
#include <span>

// P0044 single-token layer.0 pure SWA block composition under docs/SWA_BLOCK.md.
// Both half-layer parameters are snapshotted by value; borrowed payloads stay
// stable for the call. The union preflight validates both halves and every
// caller range before numerical evaluation. The formal residual, next pre and
// current KV row commit only after the complete block succeeds.
namespace df::block {

struct SwaBlockParams {
  df::attn::SwaSublayerParams attention;
  df::core::FfnParams ffn;
};

// Caller-owned storage. The two block temporaries are separate from every
// nested sublayer workspace: attention_residual receives the Attention formal
// residual consumed by FFN, and current_kv receives the Attention current row
// until the complete block succeeds.
struct SwaBlockWorkspace {
  df::attn::SwaSublayerWorkspace attention;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
  std::span<std::uint16_t> current_kv_bf16;
};

std::array<std::uint32_t, df::core::kMhcCopies> swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaBlockParams params, SwaBlockWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out);

}  // namespace df::block
