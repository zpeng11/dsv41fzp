#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// Single-token mHC and RMSNorm under docs/BLOCK.md section 1 (P0036, D0028).
// Shapes and capacities are preconditions checked by the df::block entries; each
// entry checks the encodings it consumes, so a failure may change workspace
// prefixes only, while formal output is written after all numerical stages succeed.
namespace df::core {

inline constexpr std::size_t kMhcCopies = 4;
inline constexpr std::size_t kMhcIterations = 20;
inline constexpr std::size_t kMhcMixCount = (2 + kMhcCopies) * kMhcCopies;

struct HcParams {
  std::size_t dim;
  std::span<const std::uint32_t> fn_bits;
  std::span<const std::uint32_t> scale_bits;
  std::span<const std::uint32_t> base_bits;
};

struct HcMixes {
  std::array<std::uint32_t, kMhcCopies> pre_bits;
  std::array<std::uint32_t, kMhcCopies> post_bits;
  std::array<std::uint32_t, kMhcCopies * kMhcCopies> comb_bits;
};

struct RmsNormWorkspace {
  std::span<std::uint32_t> normalized_bits;
  std::span<std::uint32_t> weighted_bits;
};

struct HcPreWorkspace {
  std::span<std::uint32_t> collapsed_bits;
};

struct HcPostWorkspace {
  std::span<std::uint32_t> expanded_bits;
  std::span<std::uint32_t> mixed_bits;
  std::span<std::uint32_t> merged_bits;
};

void rms_norm(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
              RmsNormWorkspace work, std::span<std::uint16_t> out);
HcMixes hc_mixes(std::span<const std::uint16_t> residual, HcParams params);
HcMixes hc_split_sinkhorn(std::span<const std::uint32_t> mixes,
                          std::span<const std::uint32_t> scale,
                          std::span<const std::uint32_t> base);
void hc_pre(std::span<const std::uint16_t> residual, std::span<const std::uint32_t> pre,
            HcPreWorkspace work, std::span<std::uint16_t> out);
void hc_post(std::span<const std::uint16_t> x, std::span<const std::uint16_t> residual,
             std::span<const std::uint32_t> post, std::span<const std::uint32_t> comb,
             HcPostWorkspace work, std::span<std::uint16_t> out);

}  // namespace df::core
