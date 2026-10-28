#pragma once

#include "df/attn/compressed_attention.h"

#include "attn_preflight.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0052 private same-core shape, observation and certification boundary. The
// model shape is the default; reduced shapes share the complete numerical core
// and only shrink the matrix, head and index dimensions.
namespace df::attn::detail {

struct CompressedAttentionShape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
};

inline constexpr CompressedAttentionShape kCompressedAttentionModelShape{
    kCompressedAttentionDim,      kCompressedAttentionQRank,
    kCompressedAttentionHeads,    kCompressedAttentionHeadDim,
    kCompressedAttentionGroups,   kCompressedAttentionORank,
    kCompressedAttentionIndexHeads, kCompressedAttentionIndexHeadDim};

struct CompressedAttentionTrace {
  std::span<std::uint16_t> qr_bf16;
  std::span<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::int32_t> selected;
  std::span<std::uint16_t> candidates_bf16;
  std::span<std::int32_t> indices;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
};

void check_compressed_attention_range(std::uintptr_t begin, std::size_t count,
                                      std::size_t element_bytes);

// max_precision accepts 1 through 12288; a budget below the first certified
// precision fails inside the shared RoPE core. The public entry passes 12288.
void evaluate_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace = nullptr,
    CompressedAttentionShape shape = kCompressedAttentionModelShape,
    unsigned max_precision = 12288);

void trace_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, CompressedAttentionTrace trace,
    unsigned max_precision = 12288);

// Split preflight and execution over a committed prefix plus an optional
// generated tail row. The view changes only row addressing; N, slot numbers,
// scoring, selection, main-row decoding, candidate order and reduction order
// stay identical.
void preflight_compressed_attention_view_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace);

void validate_compressed_attention_view_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision);

void preflight_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace);

void run_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision);

}  // namespace df::attn::detail
