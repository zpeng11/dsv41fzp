#pragma once

#include "df/attn/swa_attention.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0042 private same-core observation and reduced-matrix test shapes. Model
// heads and head_dim stay fixed because RoPE and sparse attention are
// model-specialized; only the remaining matrix dimensions may shrink. P0077
// parameters_bound reuses construction-validated projection weights.
namespace df::attn::detail {

struct SwaAttentionShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
};

// Named apart from sparse attention's df::attn::detail::kModelShape so that
// both private headers can share one translation unit.
inline constexpr SwaAttentionShape kSwaModelShape{5120, 1280, 64, 512, 8, 1024};

struct SwaAttentionTrace {
  std::span<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> window_bf16;
  std::span<std::int32_t> indices;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
};

void evaluate_swa_attention(std::span<const std::uint16_t> input,
                            std::uint32_t position,
                            std::span<const std::uint16_t> history,
                            SwaAttentionParams params, SwaAttentionWorkspace work,
                            std::span<std::uint16_t> hidden_out,
                            std::span<std::uint16_t> current_kv_out,
                            const SwaAttentionTrace* trace,
                            SwaAttentionShape shape = kSwaModelShape,
                            unsigned max_precision = 12288,
                            bool parameters_bound = false);

void trace_swa_attention(std::span<const std::uint16_t> input,
                         std::uint32_t position,
                         std::span<const std::uint16_t> history,
                         SwaAttentionParams params, SwaAttentionWorkspace work,
                         std::span<std::uint16_t> hidden_out,
                         std::span<std::uint16_t> current_kv_out,
                         SwaAttentionTrace trace, unsigned max_precision = 12288);

}  // namespace df::attn::detail
