#pragma once

#include "df/core/attention_output_projection.h"

namespace df::core::detail {

struct AttentionOutputProjectionShape {
  std::size_t d, g, n, k;
};

struct AttentionOutputProjectionTrace {
  std::span<std::uint32_t> wo_a_accumulator_bits;
  std::span<std::uint16_t> wo_a_bf16;
  std::span<std::uint8_t> wo_b_codes, wo_b_scales;
};

// Positive G, N and K with D and G*N positive multiples of 32; returns G*N and
// throws std::invalid_argument otherwise.
std::size_t check_attention_output_projection_shape(
    AttentionOutputProjectionShape shape);

// P0077 construction-bound seam: parameters_bound=true selects the narrow leaves
// for wo_a/wo_b that were validated once at construction. The default keeps the
// full preflight used by the existing callers.
void attention_output_projection_for_shape(
    std::span<const std::uint16_t> input,
    AttentionOutputProjectionParams params,
    AttentionOutputProjectionWorkspace work, std::span<std::uint16_t> out,
    AttentionOutputProjectionShape shape, bool parameters_bound = false);

void trace_attention_output_projection_for_shape(
    std::span<const std::uint16_t> input,
    AttentionOutputProjectionParams params,
    AttentionOutputProjectionWorkspace work, std::span<std::uint16_t> out,
    AttentionOutputProjectionTrace trace,
    AttentionOutputProjectionShape shape);

void trace_attention_output_projection(
    std::span<const std::uint16_t> input,
    AttentionOutputProjectionParams params,
    AttentionOutputProjectionWorkspace work, std::span<std::uint16_t> out,
    AttentionOutputProjectionTrace trace);

}  // namespace df::core::detail
