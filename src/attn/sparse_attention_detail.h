#pragma once

#include "df/attn/sparse_attention.h"
#include "sparse_attention_math.h"

// P0041 private same-core observation and bounded test shapes.
namespace df::attn::detail {

using SparseAttentionTrace = SparseAttentionWorkspace;

struct Shape {
  std::size_t heads, head_dim, kv_row_limit, slot_limit;
  std::uint32_t scale_bits;
};

inline constexpr Shape kModelShape{
    kAttentionHeads, kAttentionHeadDim, kAttentionKvRows, kAttentionSlots, kScaleBits};

void check_sparse_attention_range(std::uintptr_t begin, std::size_t count,
                                  std::size_t element_bytes);
void evaluate_sparse_attention(std::span<const std::uint16_t> q,
                               std::span<const std::uint16_t> kv, std::size_t kv_rows,
                               std::span<const std::int32_t> indices,
                               std::span<const std::uint32_t> sink,
                               SparseAttentionWorkspace work, std::span<std::uint16_t> out,
                               const SparseAttentionTrace* trace,
                               Shape shape = kModelShape, unsigned max_precision = 12288);
void trace_sparse_attention(std::span<const std::uint16_t> q,
                            std::span<const std::uint16_t> kv, std::size_t kv_rows,
                            std::span<const std::int32_t> indices,
                            std::span<const std::uint32_t> sink,
                            SparseAttentionWorkspace work, std::span<std::uint16_t> out,
                            SparseAttentionTrace trace, unsigned max_precision = 12288);

}  // namespace df::attn::detail
