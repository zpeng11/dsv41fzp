#include "df/attn/reuse_compressed_attention.h"

#include "compressed_attention_core.h"
#include "reuse_compressed_attention_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

// P0054 Reuse consumption. Shapes, history lengths, the published selection and
// capacities are preconditions. The shared projection and candidate-consumption
// core is identical to Full's and checks the encodings it consumes; this layer
// adds only the strictly positive scale check over the shared main history.
namespace df::attn {
namespace {

constexpr unsigned kMaximumPrecision = 12288;

detail::AttentionCoreWorkspace core_workspace(
    const ReuseCompressedAttentionWorkspace& work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  return {work.projection,     work.projected_q_bf16, work.projected_kv_bf16,
          work.forward_rope,   work.inverse_rope,     work.rotated_q_bf16,
          work.rotated_kv_bf16, work.kv_codes,        work.kv_scales,
          current_kv_out,      work.candidates_bf16,  work.indices,
          work.attention,      work.attention_bf16,   work.inverse_bf16,
          work.output_projection, hidden_out};
}

[[maybe_unused]] bool ascending_visible(std::span<const std::int32_t> selected,
                                        std::size_t rows) {
  std::int32_t previous = -1;
  for (const std::int32_t slot : selected) {
    if (slot <= previous || static_cast<std::size_t>(slot) >= rows) {
      return false;
    }
    previous = slot;
  }
  return true;
}

}  // namespace

namespace detail {

void evaluate_reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection,
    ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const ReuseCompressedAttentionTrace* trace,
    ReuseCompressedAttentionShape shape, unsigned max_precision,
    bool parameters_bound) {
  assert(max_precision != 0 && max_precision <= kMaximumPrecision);
  const AttentionCoreCounts core = attention_core_counts(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position);
  assert(input_bf16.size() == core.d &&
         history.swa_bf16.size() == core.local_rows * core.head_dim &&
         history.main_packed.size() == core.compressed_rows * core.main_packed_stride &&
         history.main_scales.size() == core.compressed_rows * core.main_scale_stride);
  assert(selection.position == position &&
         selection.visible_rows == core.compressed_rows &&
         selection.selected.size() == core.selected &&
         ascending_visible(selection.selected, core.compressed_rows));
  assert(hidden_out.size() >= core.d && current_kv_out.size() >= core.head_dim);

  const SplitRows main_scales{history.main_scales, {}, core.compressed_rows};
  check_attention_main_scales(main_scales, core.compressed_rows,
                              core.main_scale_stride);

  const AttentionCoreWorkspace workspace =
      core_workspace(work, hidden_out, current_kv_out);
  run_projection_stage(input_bf16, position, params.projection, workspace, {},
                       core, max_precision, parameters_bound);
  run_consume_stage(core, work.rotated_q_bf16.first(core.q_count),
                    history.swa_bf16,
                    SplitRows{history.main_packed, {}, core.compressed_rows},
                    main_scales, false, selection.selected, position,
                    params.sink, params.output_projection, workspace,
                    hidden_out.first(core.d), max_precision, parameters_bound);

  if (trace != nullptr) {
    std::copy_n(work.rotated_q_bf16.begin(), core.q_count,
                trace->rotated_q_bf16.begin());
    std::copy_n(work.candidates_bf16.begin(), core.candidate_rows * core.head_dim,
                trace->candidates_bf16.begin());
    std::copy_n(work.indices.begin(), core.slots, trace->indices.begin());
    std::copy_n(work.attention_bf16.begin(), core.q_count,
                trace->attention_bf16.begin());
    std::copy_n(work.inverse_bf16.begin(), core.q_count,
                trace->inverse_bf16.begin());
  }
}

void trace_reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection,
    ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    ReuseCompressedAttentionTrace trace,
    ReuseCompressedAttentionShape shape, unsigned max_precision) {
  evaluate_reuse_compressed_attention(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out, &trace, shape, max_precision);
}

}  // namespace detail

void reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection,
    ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_reuse_compressed_attention(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out);
}

}  // namespace df::attn
