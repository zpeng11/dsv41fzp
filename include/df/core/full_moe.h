#pragma once

#include "df/core/moe.h"
#include "df/quant/shared_expert.h"

#include <cstdint>
#include <optional>
#include <span>

// Single-token full MoE under docs/FFN.md section 4 (P0032): the production routed
// FP4 branch, one production FP8 shared expert and the integer join of both into D
// BF16 bits. Both branches consume the same stable read-only input and keep separate
// workspaces; FullMoEWorkspace adds the D-element routed FP32 bits, the shared BF16
// output and the joined FP32 bits. Out holds at least D BF16 elements and only that
// prefix is written.
//
// Shapes follow the routed and shared-expert preconditions with one common D and H;
// the three new work spans hold at least D elements. Each branch checks the encodings
// it consumes; a rejection may change workspace prefixes only. The successful
// default serial path allocates no storage; opt-in expert row workers may allocate OS
// thread resources (see docs/BUILD.md). The integer path never reads or changes the
// floating-point environment.
namespace df::core {

struct FullMoEWorkspace {
  RoutedWorkspace routed;
  df::quant::SharedExpertWorkspace shared;
  std::span<std::uint32_t> routed_bits;
  std::span<std::uint16_t> shared_output;
  std::span<std::uint32_t> merged_bits;
};

void full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              df::quant::SharedExpertMatrix shared_w1, df::quant::SharedExpertMatrix shared_w2,
              df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
              std::span<std::uint16_t> out, bool image_token = false,
              std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

}  // namespace df::core
