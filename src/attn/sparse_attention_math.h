#pragma once

#include <cstdint>

namespace df::attn::detail {

inline constexpr std::uint32_t kInitialMaxBits = 0xF149F2CAu;
inline constexpr std::uint32_t kScaleBits = 0x3D3504F3u;

struct ExpBounds {
  std::uint32_t lower_bits, upper_bits;
};

std::uint32_t attention_exp(std::uint32_t bits, unsigned max_precision = 12288);
ExpBounds attention_exp_bounds(std::uint32_t bits, unsigned precision);

}  // namespace df::attn::detail
