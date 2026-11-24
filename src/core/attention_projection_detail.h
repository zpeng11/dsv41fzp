#pragma once

#include "df/core/attention_projection.h"

namespace df::core::detail {

struct AttentionProjectionShape {
  std::size_t d, r, heads, head_dim;
};

struct AttentionProjectionTrace {
  std::span<std::uint8_t> q_a_codes, q_a_scales;
  std::span<std::uint16_t> q_a_bf16, qr_bf16;
  std::span<std::uint8_t> q_b_codes, q_b_scales, kv_codes, kv_scales;
  std::span<std::uint16_t> kv_projected_bf16;
};

void trace_attention_projection(std::span<const std::uint16_t> input,
                                AttentionProjectionParams params,
                                AttentionProjectionWorkspace work,
                                std::span<std::uint16_t> q_out,
                                std::span<std::uint16_t> kv_out,
                                AttentionProjectionTrace trace);

// Small shape probes share the public core (P0038). The shape check requires
// positive D, R, heads and head_dim, multiples of 32 for D, R and head_dim, and R
// and head_dim at most 2**24; it returns heads*head_dim and throws
// std::invalid_argument otherwise.
std::size_t check_attention_projection_shape(AttentionProjectionShape shape);

// P0077 construction-bound seam: parameters_bound=true selects the narrow leaves
// for matrices, scales and norm weights that were validated once at construction.
// The default keeps the full preflight used by the existing callers.
void attention_projection_for_shape(std::span<const std::uint16_t> input,
                                    AttentionProjectionParams params,
                                    AttentionProjectionWorkspace work,
                                    std::span<std::uint16_t> q_out,
                                    std::span<std::uint16_t> kv_out,
                                    AttentionProjectionShape shape,
                                    bool parameters_bound = false);
// P0052 private result seam: the shared q_norm(wq_a(input)) output is a formal
// third result; workspace and trace remain observations, not production inputs.
void attention_projection_with_qr_for_shape(std::span<const std::uint16_t> input,
                                            AttentionProjectionParams params,
                                            AttentionProjectionWorkspace work,
                                            std::span<std::uint16_t> q_out,
                                            std::span<std::uint16_t> kv_out,
                                            std::span<std::uint16_t> qr_out,
                                            AttentionProjectionShape shape,
                                            bool parameters_bound = false);
void trace_attention_projection_for_shape(std::span<const std::uint16_t> input,
                                          AttentionProjectionParams params,
                                          AttentionProjectionWorkspace work,
                                          std::span<std::uint16_t> q_out,
                                          std::span<std::uint16_t> kv_out,
                                          AttentionProjectionTrace trace,
                                          AttentionProjectionShape shape);

}  // namespace df::core::detail
