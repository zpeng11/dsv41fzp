#pragma once

#include "attn_preflight.h"
#include "df/attn/sparse_attention.h"
#include "df/core/attention_output_projection.h"
#include "df/core/attention_projection.h"
#include "df/core/rope.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0054 projection, candidate-consumption and preflight core shared by the Full
// publish entry and the Reuse consumer.
namespace df::attn::detail {

struct AttentionCoreShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
};

struct AttentionCoreCounts {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
  std::size_t q_count, group_k, middle;
  std::size_t local_rows, source_rows, compressed_rows, selected;
  std::size_t local_slots, slots, blocks, candidate_rows;
  std::size_t main_packed_stride, main_scale_stride;
  std::uint32_t scale_bits;
};

// Shared counts for one position; Full adds its index dimensions. The rows
// form takes an explicit visible main-history count, while the plain form keeps
// the ratio-2 derivation used by the existing entries.
AttentionCoreCounts attention_core_counts_rows(AttentionCoreShape shape,
                                               std::uint32_t position,
                                               std::size_t visible_rows);
AttentionCoreCounts attention_core_counts(AttentionCoreShape shape,
                                          std::uint32_t position);

// Full-capacity views; the core trims each nested workspace to its prefix.
struct AttentionCoreWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> current_kv_bf16;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};

void validate_attention_core_metadata(
    const AttentionCoreCounts& size,
    const df::core::AttentionProjectionParams& projection,
    const df::core::AttentionOutputProjectionParams& output_projection,
    std::span<const std::uint32_t> sink);

void validate_attention_core_contents(
    const df::core::AttentionProjectionParams& projection,
    const df::core::AttentionOutputProjectionParams& output_projection,
    std::span<const std::uint32_t> sink);

void check_attention_core_capacity(const AttentionCoreCounts& size,
                                   const AttentionCoreWorkspace& work,
                                   std::span<std::uint16_t> hidden_out,
                                   std::span<std::uint16_t> current_kv_out,
                                   const char* message);

// The stages take counts from attention_core_counts_rows and workspace views of
// at least those counts. Each stage checks the encodings it consumes; the
// metadata, contents and capacity checks above serve callers that validate a
// whole composition up front. An empty qr span selects the normal projection;
// both branches keep qr.
void run_projection_stage(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          const df::core::AttentionProjectionParams& params,
                          const AttentionCoreWorkspace& work,
                          std::span<std::uint16_t> qr,
                          const AttentionCoreCounts& size,
                          unsigned max_precision,
                          bool parameters_bound = false);

void run_consume_stage(
    const AttentionCoreCounts& size, std::span<const std::uint16_t> rotated_q,
    std::span<const std::uint16_t> local_swa, SplitRows main_packed,
    SplitRows main_scales, bool tail_generated,
    std::span<const std::int32_t> selected, std::uint32_t position,
    std::span<const std::uint32_t> sink,
    const df::core::AttentionOutputProjectionParams& params,
    const AttentionCoreWorkspace& work, std::span<std::uint16_t> hidden,
    unsigned max_precision, bool parameters_bound = false);

void check_attention_main_scales(SplitRows scales, std::size_t rows,
                                 std::size_t stride);

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message);
void require_finite_fp32(std::span<const std::uint32_t> values,
                         const char* message);

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char* message);
std::size_t checked_sum(std::size_t left, std::size_t right,
                        const char* message);

}  // namespace df::attn::detail
