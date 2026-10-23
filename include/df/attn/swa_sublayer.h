#pragma once

#include "df/attn/swa_attention.h"
#include "df/core/mhc.h"

#include <array>
#include <cstdint>
#include <span>

// P0043 single-token pure SWA sublayer composition under docs/SWA_SUBLAYER.md.
// Descriptors are copied; borrowed payloads stay stable for the call. The union
// preflight validates every external material before any caller storage is written,
// and all three formal results commit only after the whole numerical path succeeds.
namespace df::attn {

struct SwaSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  SwaAttentionParams attention;
};

struct SwaSublayerWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  SwaAttentionWorkspace attention;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16;
  std::span<std::uint16_t> normalized_bf16;
  std::span<std::uint16_t> swa_hidden_bf16;
  std::span<std::uint16_t> current_kv_bf16;
};

std::array<std::uint32_t, df::core::kMhcCopies> swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaSublayerParams params, SwaSublayerWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out);

}  // namespace df::attn
