#pragma once

#include "df/core/rope.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// P0040 private numerical certification and same-core observation boundaries.
namespace df::core::detail {

struct RopeTrace {
  std::span<std::uint32_t> frequency_bits, phase_bits, cos_bits, sin_bits, rotated_bits;
};

struct RopeSinCos {
  std::uint32_t cos_bits, sin_bits;
};

struct RopeSinCosBounds {
  bool reduced;
  std::uint32_t cos_lower_bits, cos_upper_bits, sin_lower_bits, sin_upper_bits;
};

// Per-position factors for a fixed rotary width. Callers own factor reuse
// across rows of the same position.
struct RopeFactors {
  std::array<std::uint32_t, kRopePairs> frequency{}, phase{}, cosine{}, sine{};
};

const std::array<std::uint32_t, kRopePairs>& rope_frequencies(RopeProfile profile);

// A position below kRopeContext, a valid profile and a certification budget
// between 1 and 12288 are preconditions. A budget below 192 exercises bounded
// certification; nonconvergence is reported by the sine/cosine core.
RopeFactors make_rope_factors(std::uint32_t position, RopeProfile profile,
                              unsigned max_precision = 12288);

// Forward rotation of one row whose last kRopeDim channels form the tail. A row
// of at least kRopeDim elements, scratch for one tail and output capacity for
// the complete row are preconditions. The full row's finite domain is checked
// before any write, and the output is written only after every rotated value
// succeeds.
void rotate_rope_row(std::span<const std::uint16_t> input,
                     const RopeFactors& factors,
                     std::span<std::uint32_t> rotated_bits,
                     std::span<std::uint16_t> out);

RopeSinCos rope_sincos(std::uint32_t phase_bits, unsigned max_precision = 12288);
RopeSinCosBounds rope_sincos_bounds(std::uint32_t phase_bits, unsigned precision);

void trace_rope_qkv(std::uint32_t position, RopeProfile profile,
                    std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
                    RopeWorkspace work, std::span<std::uint16_t> q_out,
                    std::span<std::uint16_t> kv_out, RopeTrace trace,
                    unsigned max_precision = 12288);
void trace_rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                                  std::span<const std::uint16_t> input, RopeWorkspace work,
                                  std::span<std::uint16_t> out, RopeTrace trace,
                                  unsigned max_precision = 12288);

// P0052 private shape seam: the same numerical core accepts a caller-supplied
// heads/head_dim pair so small private compositions can certify the new wiring.
void evaluate_rope_qkv(std::uint32_t position, RopeProfile profile,
                       std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
                       RopeWorkspace work, std::span<std::uint16_t> q_out,
                       std::span<std::uint16_t> kv_out, std::size_t heads,
                       std::size_t head_dim, unsigned max_precision = 12288);
void evaluate_rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                                     std::span<const std::uint16_t> input,
                                     RopeWorkspace work, std::span<std::uint16_t> out,
                                     std::size_t heads, std::size_t head_dim,
                                     unsigned max_precision = 12288);

}  // namespace df::core::detail
