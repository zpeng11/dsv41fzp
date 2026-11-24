#pragma once

#include "df/core/mhc.h"

namespace df::core::detail {

struct RmsNormTrace {
  std::span<std::uint32_t> mean_bits, denominator_bits, inverse_bits;
  std::span<std::uint32_t> normalized_bits, weighted_bits;
};
struct HcPreTrace {
  std::span<std::uint32_t> collapsed_bits;
};
struct HcPostTrace {
  std::span<std::uint32_t> expanded_bits, mixed_bits, merged_bits;
};
struct SplitSinkhornTrace {
  std::span<std::uint32_t> pre_logits_bits, pre_sigmoid_bits;
  std::span<std::uint32_t> post_logits_bits, post_sigmoid_bits;
  std::span<std::uint32_t> comb_logits_bits, row_max_bits, shifted_bits, exp_bits;
  std::span<std::uint32_t> initial_row_denominators_bits, softmax_bits;
  std::span<std::uint32_t> initial_column_denominators_bits, initial_comb_bits;
  std::span<std::uint32_t> iteration_row_denominators_bits, iteration_row_comb_bits;
  std::span<std::uint32_t> iteration_column_denominators_bits, iteration_column_comb_bits;
};
struct HcMixesTrace {
  std::span<std::uint32_t> mean_bits, denominator_bits, inverse_bits;
  std::span<std::uint32_t> linear_bits, mixes_bits;
  SplitSinkhornTrace split;
};

// Each observation span holds at least its stage width; only successful calls
// write the effective span prefixes. A reduced private budget exercises
// certification failure through the same core used by the public entries.
void trace_rms_norm(std::span<const std::uint16_t> x,
                    std::span<const std::uint16_t> weight, RmsNormWorkspace work,
                    std::span<std::uint16_t> out, const RmsNormTrace& trace);
HcMixes trace_hc_mixes(std::span<const std::uint16_t> residual, HcParams params,
                       const HcMixesTrace& trace, unsigned certification_bits = 12288);
HcMixes trace_hc_split_sinkhorn(std::span<const std::uint32_t> mixes,
                               std::span<const std::uint32_t> scale,
                               std::span<const std::uint32_t> base,
                               const SplitSinkhornTrace& trace,
                               unsigned certification_bits = 12288);
void trace_hc_pre(std::span<const std::uint16_t> residual,
                  std::span<const std::uint32_t> pre, HcPreWorkspace work,
                  std::span<std::uint16_t> out, const HcPreTrace& trace);
void trace_hc_post(std::span<const std::uint16_t> x,
                   std::span<const std::uint16_t> residual,
                   std::span<const std::uint32_t> post,
                   std::span<const std::uint32_t> comb, HcPostWorkspace work,
                   std::span<std::uint16_t> out, const HcPostTrace& trace);

// P0077 construction-bound seam: the fixed parameters were validated once at the
// construction boundary, so these narrow entries skip rescanning fn/scale/base or
// the RMSNorm weight. They share the ordinary core, keep every per-step input and
// generated-stage failure check, and treat shapes and capacities as debug
// preconditions. The ordinary and trace entries keep the full preflight.
HcMixes run_hc_mixes(std::span<const std::uint16_t> residual, HcParams params,
                     unsigned certification_bits = 12288);
void run_rms_norm(std::span<const std::uint16_t> x, std::span<const std::uint16_t> weight,
                  RmsNormWorkspace work, std::span<std::uint16_t> out);

// RNE encodings of rigorous interval endpoints, not outward FP32 real bounds.
struct MhcBounds {
  std::uint32_t lower_bits, upper_bits;
};
std::uint32_t mhc_rsqrt(std::uint32_t bits);
std::uint32_t mhc_exp(std::uint32_t bits, unsigned max_precision = 12288);
std::uint32_t mhc_sigmoid(std::uint32_t bits, unsigned max_precision = 12288);
MhcBounds mhc_exp_bounds(std::uint32_t bits, unsigned precision);
MhcBounds mhc_sigmoid_bounds(std::uint32_t bits, unsigned precision);

}  // namespace df::core::detail
