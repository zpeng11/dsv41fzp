#pragma once

#include "df/core/full_moe.h"
#include "df/core/mhc.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>

// Single-token FFN composition under docs/FFN.md section 5 (P0037). Descriptors are
// copied by value and borrowed payloads stay stable for the call. The union preflight
// validates every external parameter before numerical evaluation; runtime failure may
// change effective workspace prefixes only, while output is committed by hc_post after
// every earlier stage succeeds. The successful numerical path allocates no storage.
namespace df::core {

struct FfnParams {
  HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  GateMatrix gate;
  std::span<const std::uint32_t> bias;
  std::span<const RoutedExpert> experts;
  df::quant::SharedExpertMatrix shared_w1;
  df::quant::SharedExpertMatrix shared_w2;
  df::quant::SharedExpertMatrix shared_w3;
  bool image_token = false;
  std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt;
};

struct FfnWorkspace {
  HcPreWorkspace pre;
  RmsNormWorkspace norm;
  FullMoEWorkspace moe;
  HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16;
  std::span<std::uint16_t> normalized_bf16;
  std::span<std::uint16_t> moe_bf16;
};

std::array<std::uint32_t, kMhcCopies> ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out);

}  // namespace df::core
