#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0040 model-specialized RoPE under docs/ATTENTION.md. A position below
// kRopeContext, a valid profile, the complete model Q and KV lengths and output and
// workspace capacities are preconditions. Nonfinite inputs and nonfinite rotated
// values throw std::invalid_argument; formal outputs are written only after every
// rotated tail succeeds.
namespace df::core {

// Fixed model dimensions and position limit are defined in docs/MODEL.md.
inline constexpr std::size_t kRopeHeads = 64;
inline constexpr std::size_t kRopeHeadDim = 512;
inline constexpr std::size_t kRopeDim = 64;
inline constexpr std::size_t kRopePairs = kRopeDim / 2;
inline constexpr std::uint32_t kRopeContext = 1048576;

enum class RopeProfile : std::uint8_t { kBase, kYarn };

struct RopeWorkspace {
  std::span<std::uint32_t> rotated_bits;
};

void rope_qkv(std::uint32_t position, RopeProfile profile,
              std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
              RopeWorkspace work, std::span<std::uint16_t> q_out,
              std::span<std::uint16_t> kv_out);
void rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                            std::span<const std::uint16_t> input, RopeWorkspace work,
                            std::span<std::uint16_t> out);

}  // namespace df::core
