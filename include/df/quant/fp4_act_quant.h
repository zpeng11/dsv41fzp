#pragma once

#include <cstdint>
#include <span>

// P0048 fixed-profile single-row FP4 quantization under docs/FP4_ACTQUANT.md.
// Input is finite BF16 raw bits; main KV additionally requires magnitude <= 2688.
// Metadata and complete content preflight precede all writes. Actual read/write
// ranges must be disjoint; unused output tails are untouched. Invalid arguments
// leave both outputs unchanged. The successful integer path allocates no storage
// and neither reads nor changes the calling floating-point environment.
namespace df::quant {

enum class Fp4QuantProfile : std::uint8_t { kMainKv, kIndexQk };

void fp4_act_quant(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
                   std::span<std::uint8_t> packed, std::span<std::uint8_t> scales);

}  // namespace df::quant
