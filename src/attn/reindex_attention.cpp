#include "df/attn/reindex_attention.h"

#include "attn_preflight.h"
#include "compressed_attention_core.h"
#include "reindex_attention_detail.h"
#include "reindex_indexer_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0059 single-token ratio-1 Reindex main attention over an explicit source
// pool. The pooled indexer selection is copied into the formal selection and
// the shared core writes hidden and current KV straight into the caller's
// buffers; each stage checks the encodings it consumes.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::AttentionCoreWorkspace;
using detail::ReindexAttentionShape;
using detail::ReindexAttentionTrace;
using detail::ReindexIndexerShape;

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kIndexGroup = 32;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr unsigned kMaximumPrecision = 12288;

[[maybe_unused]] bool in_domain(ReindexAttentionShape shape,
                                std::uint32_t position,
                                unsigned max_precision) {
  return max_precision != 0 && max_precision <= kMaximumPrecision &&
         position < df::core::kRopeContext &&
         shape.index_head_dim >= kRopeWidth &&
         shape.index_head_dim % kIndexGroup == 0 &&
         shape.index_head_dim <= kPrivateRowCapacity;
}

AttentionCoreWorkspace core_workspace(const ReindexAttentionWorkspace& work,
                                      std::span<std::uint16_t> current_kv) {
  return {work.projection,
          work.projected_q_bf16,
          work.projected_kv_bf16,
          work.forward_rope,
          work.inverse_rope,
          work.rotated_q_bf16,
          work.rotated_kv_bf16,
          work.kv_codes,
          work.kv_scales,
          current_kv,
          work.candidates_bf16,
          work.indices,
          work.attention,
          work.attention_bf16,
          work.inverse_bf16,
          work.output_projection,
          work.hidden_bf16};
}

ReindexIndexerShape index_shape(ReindexAttentionShape shape) {
  return {shape.d, shape.q_rank, shape.index_heads, shape.index_head_dim};
}

}  // namespace

namespace detail {

ReindexAttentionResult evaluate_reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, const ReindexAttentionTrace* trace,
    ReindexAttentionShape shape, unsigned max_precision,
    std::optional<std::size_t> local_rows_override) {
  assert(in_domain(shape, position, max_precision));
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const AttentionCoreCounts core = attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, rows, local_rows_override);
  assert(input_bf16.size() == core.d &&
         history.swa_bf16.size() == core.local_rows * core.head_dim &&
         history.main_packed.size() == rows * core.main_packed_stride &&
         history.main_scales.size() == rows * core.main_scale_stride);
  assert(out.hidden_bf16.size() >= core.d &&
         out.current_kv_bf16.size() >= core.head_dim &&
         out.selected.size() >= core.selected);
  const auto hidden = out.hidden_bf16.first(core.d);
  const auto current_kv = out.current_kv_bf16.first(core.head_dim);
  const auto selected = out.selected.first(core.selected);
  const AttentionCoreWorkspace workspace = core_workspace(work, current_kv);
  const auto qr = work.qr_bf16.first(core.q_rank);

  run_projection_stage(input_bf16, position, params.projection, workspace, qr,
                       core, max_precision);
  run_reindex_indexer_core_rows(input_bf16, qr, position, history.index, pool,
                                params.indexer, work.indexer,
                                index_shape(shape), max_precision);
  std::copy_n(work.indexer.selected.begin(), core.selected, selected.begin());
  run_consume_stage(core, work.rotated_q_bf16.first(core.q_count),
                    history.swa_bf16, {history.main_packed, {}, rows},
                    {history.main_scales, {}, rows}, false, selected, position,
                    params.sink, params.output_projection, workspace, hidden,
                    max_precision);

  if (trace != nullptr) {
    const std::size_t candidate_values = core.candidate_rows * core.head_dim;
    assert(trace->qr_bf16.size() >= core.q_rank &&
           trace->rotated_q_bf16.size() >= core.q_count &&
           trace->candidates_bf16.size() >= candidate_values &&
           trace->indices.size() >= core.slots &&
           trace->attention_bf16.size() >= core.q_count &&
           trace->inverse_bf16.size() >= core.q_count);
    std::copy_n(work.qr_bf16.begin(), core.q_rank, trace->qr_bf16.begin());
    std::copy_n(work.rotated_q_bf16.begin(), core.q_count,
                trace->rotated_q_bf16.begin());
    std::copy_n(work.candidates_bf16.begin(), candidate_values,
                trace->candidates_bf16.begin());
    std::copy_n(work.indices.begin(), core.slots, trace->indices.begin());
    std::copy_n(work.attention_bf16.begin(), core.q_count,
                trace->attention_bf16.begin());
    std::copy_n(work.inverse_bf16.begin(), core.q_count,
                trace->inverse_bf16.begin());
  }
  return {hidden, current_kv, ReindexAttentionSelection{position, rows, selected}};
}

ReindexAttentionResult trace_reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, ReindexAttentionTrace trace,
    ReindexAttentionShape shape, unsigned max_precision) {
  return evaluate_reindex_attention(input_bf16, position, history, pool,
                                    params, work, out, &trace, shape,
                                    max_precision);
}

}  // namespace detail

ReindexAttentionResult reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out) {
  return detail::evaluate_reindex_attention(
      input_bf16, position, history, pool, params, work, out);
}

}  // namespace df::attn
