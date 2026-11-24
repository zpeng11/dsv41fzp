#include "df/attn/compressed_attention.h"

#include "compressed_attention_core.h"
#include "compressed_attention_detail.h"
#include "full_indexer_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

// P0052 single-token Full compressed attention. Shapes, history rows and
// capacities are preconditions. The projection, indexer, sparse attention and
// output projection check the encodings they consume; this layer adds only the
// strictly positive scale check over external main history. The shared core
// writes hidden_out and current_kv_out directly.
namespace df::attn {
namespace {

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kRatio = 2;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr unsigned kMaximumPrecision = 12288;

detail::AttentionCoreWorkspace core_workspace(
    const CompressedAttentionWorkspace& work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  return {work.projection,     work.projected_q_bf16, work.projected_kv_bf16,
          work.forward_rope,   work.inverse_rope,     work.rotated_q_bf16,
          work.rotated_kv_bf16, work.kv_codes,        work.kv_scales,
          current_kv_out,      work.candidates_bf16,  work.indices,
          work.attention,      work.attention_bf16,   work.inverse_bf16,
          work.output_projection, hidden_out};
}

[[maybe_unused]] bool holds_rows(const detail::SplitRows& rows,
                                 std::size_t total, std::size_t stride) {
  return rows.prefix_rows <= total && total <= rows.prefix_rows + 1 &&
         rows.has_tail() == (total != rows.prefix_rows) &&
         rows.prefix.size() == rows.prefix_rows * stride &&
         (!rows.has_tail() || rows.tail.size() == stride);
}

void copy_trace(const CompressedAttentionWorkspace& work,
                const detail::CompressedAttentionTrace& trace,
                const detail::AttentionCoreCounts& core) {
  const auto copy = [](auto source, std::size_t count, auto destination) {
    std::copy_n(source.begin(), count, destination.begin());
  };
  copy(work.qr_bf16, core.q_rank, trace.qr_bf16);
  copy(work.projected_q_bf16, core.q_count, trace.projected_q_bf16);
  copy(work.projected_kv_bf16, core.head_dim, trace.projected_kv_bf16);
  copy(work.rotated_q_bf16, core.q_count, trace.rotated_q_bf16);
  copy(work.rotated_kv_bf16, core.head_dim, trace.rotated_kv_bf16);
  copy(work.kv_codes, core.head_dim, trace.kv_codes);
  copy(work.kv_scales, core.head_dim / 32, trace.kv_scales);
  copy(work.selected, core.selected, trace.selected);
  copy(work.candidates_bf16, core.candidate_rows * core.head_dim,
       trace.candidates_bf16);
  copy(work.indices, core.slots, trace.indices);
  copy(work.attention_bf16, core.q_count, trace.attention_bf16);
  copy(work.inverse_bf16, core.q_count, trace.inverse_bf16);
}

void evaluate_view(std::span<const std::uint16_t> input, std::uint32_t position,
                   const detail::CompressedAttentionHistoryView& history,
                   const CompressedAttentionParams& params,
                   const CompressedAttentionWorkspace& work,
                   std::span<std::uint16_t> hidden_out,
                   std::span<std::uint16_t> current_kv_out,
                   const detail::CompressedAttentionTrace* trace,
                   detail::CompressedAttentionShape shape,
                   unsigned max_precision, bool parameters_bound) {
  assert(max_precision != 0 && max_precision <= kMaximumPrecision);
  assert(shape.index_head_dim >= kRopeWidth && shape.index_head_dim % 32 == 0 &&
         shape.index_head_dim <= kPrivateRowCapacity);
  const detail::AttentionCoreCounts core = detail::attention_core_counts(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position);
  assert(input.size() == core.d &&
         history.swa_bf16.size() == core.local_rows * core.head_dim);
  assert(holds_rows(history.main_packed, core.compressed_rows,
                    core.main_packed_stride) &&
         holds_rows(history.main_scales, core.compressed_rows,
                    core.main_scale_stride) &&
         holds_rows(history.index_packed, core.compressed_rows,
                    shape.index_head_dim / 2) &&
         holds_rows(history.index_scales, core.compressed_rows,
                    shape.index_head_dim / 32));
  assert(work.qr_bf16.size() >= core.q_rank && work.selected.size() >= core.selected &&
         hidden_out.size() >= core.d && current_kv_out.size() >= core.head_dim);

  if (history.check_prefix_contents) {
    const auto& scales = history.main_scales;
    detail::check_attention_main_scales(
        scales,
        scales.prefix_rows + (scales.has_tail() && !history.tail_generated),
        core.main_scale_stride);
  }

  const detail::AttentionCoreWorkspace workspace =
      core_workspace(work, hidden_out, current_kv_out);
  const auto qr = work.qr_bf16.first(core.q_rank);
  const auto selected = work.selected.first(core.selected);
  detail::run_projection_stage(input, position, params.projection, workspace,
                               qr, core, max_precision, parameters_bound);
  detail::evaluate_full_indexer_view(
      input, qr, position,
      {history.index_packed, history.index_scales,
       history.check_prefix_contents, history.tail_generated},
      params.indexer, work.indexer, selected,
      {shape.d, shape.q_rank, shape.index_heads, shape.index_head_dim},
      max_precision, false, parameters_bound);
  detail::run_consume_stage(
      core, work.rotated_q_bf16.first(core.q_count), history.swa_bf16,
      history.main_packed, history.main_scales, history.tail_generated,
      selected, position, params.sink, params.output_projection, workspace,
      hidden_out.first(core.d), max_precision, parameters_bound);
  if (trace != nullptr) {
    copy_trace(work, *trace, core);
  }
}

void evaluate(std::span<const std::uint16_t> input, std::uint32_t position,
              CompressedAttentionHistory history,
              const CompressedAttentionParams& params,
              const CompressedAttentionWorkspace& work,
              std::span<std::uint16_t> hidden_out,
              std::span<std::uint16_t> current_kv_out,
              const detail::CompressedAttentionTrace* trace,
              detail::CompressedAttentionShape shape,
              unsigned max_precision) {
  const std::size_t rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  const detail::CompressedAttentionHistoryView view{
      history.swa_bf16,
      {history.main_packed, {}, rows},
      {history.main_scales, {}, rows},
      {history.index.packed, {}, rows},
      {history.index.scales, {}, rows},
      true,
      false};
  evaluate_view(input, position, view, params, work, hidden_out,
                current_kv_out, trace, shape, max_precision, false);
}

}  // namespace

namespace detail {

void evaluate_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  evaluate(input_bf16, position, history, params, work, hidden_out,
           current_kv_out, trace, shape, max_precision);
}

void trace_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, CompressedAttentionTrace trace,
    unsigned max_precision) {
  evaluate(input_bf16, position, history, params, work, hidden_out,
           current_kv_out, &trace, kCompressedAttentionModelShape,
           max_precision);
}

void evaluate_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, CompressedAttentionShape shape,
    unsigned max_precision, bool parameters_bound) {
  evaluate_view(input_bf16, position, history, params, work, hidden_out,
                current_kv_out, nullptr, shape, max_precision,
                parameters_bound);
}

}  // namespace detail

void compressed_attention(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          CompressedAttentionHistory history,
                          CompressedAttentionParams params,
                          CompressedAttentionWorkspace work,
                          std::span<std::uint16_t> hidden_out,
                          std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_compressed_attention(input, position, history, params, work,
                                        hidden_out, current_kv_out);
}

}  // namespace df::attn
