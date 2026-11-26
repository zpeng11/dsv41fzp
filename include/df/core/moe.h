#pragma once

#include "df/core/router.h"
#include "df/core/weights.h"
#include "df/quant/expert.h"

#include <cstdint>
#include <optional>
#include <span>

// Single-token routed branch under docs/FFN.md section 4 (P0026), combining
// the production router and FP4 experts. Shapes follow the router and expert
// preconditions with one expert per gate row and D = gate.k; out, expert_output and
// accumulator hold at least D elements. Every expert's encodings are checked before
// routing; a numeric failure may change workspace prefixes, and out is written only
// after every selected expert succeeds. The default serial path allocates no storage;
// opt-in expert row workers may allocate OS thread resources (see docs/BUILD.md).
namespace df::core {

struct RoutedWorkspace {
  RouterWorkspace router;
  df::quant::ExpertWorkspace expert;
  std::span<std::uint16_t> expert_output;
  std::span<std::uint32_t> accumulator_bits;
};

void routed(std::span<const std::uint16_t> input, GateMatrix gate,
            std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
            RoutedWorkspace work, std::span<std::uint32_t> out, bool image_token = false,
            std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

}  // namespace df::core
