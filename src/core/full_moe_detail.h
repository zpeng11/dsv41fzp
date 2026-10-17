#pragma once

#include "df/core/full_moe.h"

#include <cstdint>
#include <optional>
#include <span>

namespace df::core::detail {

struct FullMoETrace {
  std::span<std::uint32_t> routed_bits;
  std::span<std::uint16_t> shared_bf16;
  std::span<std::uint32_t> merged_bits;
};

// The observation descriptor is read-only: its own bytes are neither written nor
// required to be disjoint from anything, and it is snapshotted by value. Only the
// D-element prefixes of its three spans are written, and only after the whole call
// succeeds; the complete formal spans are protected from every scratch write and from
// the complete output span, and the three of them are pairwise disjoint.
void trace_full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
                    std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
                    df::quant::SharedExpertMatrix shared_w1,
                    df::quant::SharedExpertMatrix shared_w2,
                    df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
                    std::span<std::uint16_t> out, const FullMoETrace& trace,
                    bool image_token = false,
                    std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

// The join node shared by the ordinary and observed entries: merged_bits receives
// routed_bits plus the exactly widened shared BF16 row through one FP32 RNE addition,
// and out receives one BF16 RNE conversion of it. D is routed_bits.size(); the other
// spans must hold at least D elements, and the merged write prefix must stay disjoint
// from both reads and from the complete out span while the out write prefix must stay
// disjoint from both reads. Invalid arguments leave all storage unchanged.
void merge_full_moe(std::span<const std::uint32_t> routed_bits,
                    std::span<const std::uint16_t> shared_bf16,
                    std::span<std::uint32_t> merged_bits, std::span<std::uint16_t> out);

// Byte-range check behind every effective scratch prefix of the union preflight.
// Scalar address, count and width keep a count that cannot exist testable without
// constructing an invalid span; a zero width, a count*width byte overflow or a range
// that cannot be addressed throws std::invalid_argument. Non-effective tail elements
// are never part of any range.
void check_scratch_range(std::uintptr_t address, std::size_t count, std::size_t width);

}  // namespace df::core::detail
