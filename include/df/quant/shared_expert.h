#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// Single-token FP8 shared-expert MLP under docs/EXPERT.md §7 (P0030).
// W1/W3 are H-by-D and W2 is D-by-H; every dimension is a positive multiple of 32.
// E4M3FN weights hold N*K row-major bytes; E8M0 scales hold (N/32)*(K/32) bytes,
// with each scale row shared by 32 output rows. Caller-owned workspace capacities
// cover both activation-quantization boundaries and all H-element BF16 bridge tensors.
// Out holds at least D BF16 elements and only that prefix is written. There is no
// route-weight multiplication, dynamic allocation or ownership transfer; descriptors
// are snapshotted by value.
//
// Metadata, capacities, byte counts and storage separation are checked before content;
// finite BF16 input and all matrix weight/scale codes are checked before the first write.
// Effective workspace writes are pairwise disjoint and disjoint from all reads. The
// complete out span, including its tail, is disjoint from workspace writes. Parameter
// rejection throws std::invalid_argument and leaves all storage unchanged. Nonfinite
// hidden rejects at the second quantization boundary after workspace prefixes may have
// changed, while the complete out span remains unchanged. Final W2 Inf/NaN is accepted.
// The integer numerical path never reads or changes the floating-point environment.
namespace df::quant {

struct SharedExpertMatrix {
  std::size_t n;
  std::size_t k;
  std::span<const std::uint8_t> w_codes;
  std::span<const std::uint8_t> scale_b;
};

struct SharedExpertWorkspace {
  std::span<std::uint8_t> input_codes;
  std::span<std::uint8_t> input_scales;
  std::span<std::uint16_t> gate;
  std::span<std::uint16_t> up;
  std::span<std::uint16_t> hidden;
  std::span<std::uint8_t> hidden_codes;
  std::span<std::uint8_t> hidden_scales;
};

void shared_expert(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                   SharedExpertMatrix w2, SharedExpertMatrix w3, SharedExpertWorkspace work,
                   std::span<std::uint16_t> out);

}  // namespace df::quant
