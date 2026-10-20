#pragma once

#include "df/quant/shared_expert.h"

#include <cstdint>
#include <span>

// Single-token FP8 matrix projection under docs/COMPUTE.md §9 (P0038).
// A matrix holds row-major E4M3FN weights [N,K] and E8M0 scales [N/32,K/32];
// N and K are positive multiples of 32. The input is K finite BF16 raw bits.
// One activation quantization feeds every output row, and each row applies the
// block-scaled FP8 dot. Caller-owned workspace covers K codes and K/32 scales;
// out covers N BF16 raw bits and only that prefix is written. No dynamic
// allocation, no floating-point environment access, and descriptors are copied
// by value.
//
// Counts, capacities and storage separation are checked before content, and all
// external content before the first write. Effective write prefixes are pairwise
// disjoint and disjoint from reads and the complete out span. Contract failures
// throw std::invalid_argument and leave all caller storage unchanged; Inf/NaN
// produced by legal inputs are results, not failures.
namespace df::quant {

using Fp8Matrix = SharedExpertMatrix;

struct Fp8LinearWorkspace {
  std::span<std::uint8_t> input_codes;
  std::span<std::uint8_t> input_scales;
};

void fp8_linear(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                Fp8LinearWorkspace work, std::span<std::uint16_t> out);

}  // namespace df::quant
