#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// Single-token mainline Gate under docs/FFN.md section 1. Storage is engine-owned;
// N >= 6, K >= 1, input, gate and bias lengths and workspace capacities of at
// least N are preconditions. Nonfinite encodings and numeric or certification
// failures throw; workspace prefixes may change, and no partial result is
// returned. Valid calls do not alter the floating environment.
namespace df::core {

inline constexpr std::size_t kRouterTopK = 6;

struct GateMatrix {
  std::size_t n;
  std::size_t k;
  std::span<const std::uint16_t> weight_bf16;
};

struct RouterWorkspace {
  std::span<std::uint32_t> linear_bits;
  std::span<std::uint32_t> temp_bits;
  std::span<std::uint32_t> softplus_bits;
  std::span<std::uint32_t> score_bits;
  std::span<std::uint32_t> selection_bits;
};

struct RouteResult {
  std::array<std::size_t, kRouterTopK> indices;
  std::array<std::uint32_t, kRouterTopK> weights_bits;
};

RouteResult route(std::span<const std::uint16_t> input, GateMatrix gate,
                  std::span<const std::uint32_t> bias, RouterWorkspace work,
                  bool image_token = false,
                  std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

}  // namespace df::core
