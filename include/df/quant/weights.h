#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// Read-only quantized matrix descriptors. Every payload is borrowed and stays
// stable for the lifetime of its consumer.
namespace df::quant {

struct ExpertMatrix {
  std::size_t n;
  std::size_t k;
  std::span<const std::uint8_t> w_packed;
  std::span<const std::uint8_t> scale_b;
};

struct SharedExpertMatrix {
  std::size_t n;
  std::size_t k;
  std::span<const std::uint8_t> w_codes;
  std::span<const std::uint8_t> scale_b;
};

using Fp8Matrix = SharedExpertMatrix;

}  // namespace df::quant
