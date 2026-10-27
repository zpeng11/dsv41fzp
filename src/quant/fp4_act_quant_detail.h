#pragma once

#include "df/quant/fp4_act_quant.h"

#include <cstddef>

namespace df::quant::detail {

// P0048 same-core observation: the first three spans contain K/G entries,
// the remaining spans K. Exact lengths and separation from every other write
// and the input are checked before reading input or changing any output.
struct Fp4QuantTrace {
  std::span<std::uint32_t> amax_bits;
  std::span<std::uint32_t> bounded_amax_bits;
  std::span<std::uint32_t> scale_input_bits;
  std::span<std::uint32_t> quotient_bits;
  std::span<std::uint32_t> clamped_bits;
};

std::size_t check_fp4_quant_counts(std::size_t k, Fp4QuantProfile profile, bool traced);
void check_fp4_quant_range(std::uintptr_t begin, std::size_t bytes);
void trace_fp4_act_quant(std::span<const std::uint16_t> input, Fp4QuantProfile profile,
                         std::span<std::uint8_t> packed, std::span<std::uint8_t> scales,
                         const Fp4QuantTrace& trace);

}  // namespace df::quant::detail
