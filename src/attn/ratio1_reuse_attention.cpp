#include "ratio1_reuse_attention.h"

#include "compressed_attention_core.h"
#include "ratio1_reuse_attention_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

// P0060 ratio-1 Reuse consumption. Only the selected main rows are decoded; the
// shared projection and consumption core is identical to ratio-1 Full's and
// writes hidden and current KV straight into the caller's buffers.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::AttentionCoreWorkspace;
using detail::Ratio1ReuseAttentionShape;
using detail::Ratio1ReuseAttentionTrace;

constexpr std::uint8_t kPositiveScaleLimit = 0x7Fu;
constexpr unsigned kMaximumPrecision = 12288;

AttentionCoreCounts core_counts(
    Ratio1ReuseAttentionShape shape, std::uint32_t position,
    std::optional<std::size_t> local_rows_override = std::nullopt) {
  return detail::attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, static_cast<std::size_t>(position) + 1, local_rows_override);
}

AttentionCoreWorkspace core_workspace(const Ratio1ReuseAttentionWorkspace& work,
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

void check_domain(std::uint32_t position, unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "ratio1 reuse attention precision must be between 1 and 12288");
  }
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument(
        "ratio1 reuse attention position is outside the model context");
  }
}

}  // namespace

namespace detail {

void evaluate_ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const Ratio1ReuseAttentionTrace* trace, Ratio1ReuseAttentionShape shape,
    unsigned max_precision, std::optional<std::size_t> local_rows_override) {
  assert(max_precision != 0 && max_precision <= kMaximumPrecision &&
         position < df::core::kRopeContext);
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const AttentionCoreCounts core =
      core_counts(shape, position, local_rows_override);
  assert(input_bf16.size() == core.d &&
         history.swa_bf16.size() == core.local_rows * core.head_dim &&
         history.main_packed.size() == rows * core.main_packed_stride &&
         history.main_scales.size() == rows * core.main_scale_stride);
  assert(selection.position == position && selection.visible_rows == rows &&
         selection.selected.size() == core.selected);
  assert(hidden_out.size() >= core.d && current_kv_out.size() >= core.head_dim);
  const AttentionCoreWorkspace workspace =
      core_workspace(work, current_kv_out.first(core.head_dim));

  run_projection_stage(input_bf16, position, params.projection, workspace, {},
                       core, max_precision);
  run_consume_stage(core, work.rotated_q_bf16.first(core.q_count),
                    history.swa_bf16, {history.main_packed, {}, rows},
                    {history.main_scales, {}, rows}, false, selection.selected,
                    position, params.sink, params.output_projection, workspace,
                    hidden_out.first(core.d), max_precision);

  if (trace != nullptr) {
    const std::size_t candidate_values = core.candidate_rows * core.head_dim;
    assert(trace->rotated_q_bf16.size() >= core.q_count &&
           trace->candidates_bf16.size() >= candidate_values &&
           trace->indices.size() >= core.slots &&
           trace->attention_bf16.size() >= core.q_count &&
           trace->inverse_bf16.size() >= core.q_count);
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
}

void trace_ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    Ratio1ReuseAttentionTrace trace, Ratio1ReuseAttentionShape shape,
    unsigned max_precision) {
  evaluate_ratio1_reuse_attention(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out, &trace, shape, max_precision);
}

void preflight_ratio1_reuse_attention_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, Ratio1ReuseAttentionShape shape,
    unsigned max_precision) {
  check_domain(position, max_precision);
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const AttentionCoreCounts core = core_counts(shape, position);
  constexpr const char* kCount = "ratio1 reuse attention count overflows size_t";
  const std::size_t packed_bytes =
      checked_product(rows, core.main_packed_stride, kCount);
  const std::size_t scale_bytes =
      checked_product(rows, core.main_scale_stride, kCount);
  (void)checked_product(core.candidate_rows, core.head_dim, kCount);
  if (input_bf16.size() != core.d) {
    throw std::invalid_argument(
        "ratio1 reuse attention input length does not match the shape");
  }
  if (history.swa_bf16.size() !=
      checked_product(core.local_rows, core.head_dim, kCount)) {
    throw std::invalid_argument(
        "ratio1 reuse attention local history length does not match the position");
  }
  if (history.main_packed.size() != packed_bytes ||
      history.main_scales.size() != scale_bytes) {
    throw std::invalid_argument(
        "ratio1 reuse attention main history length does not match the position");
  }
  if (selection.position != position || selection.visible_rows != rows) {
    throw std::invalid_argument(
        "ratio1 reuse attention selection does not match the position");
  }
  if (selection.selected.size() != core.selected) {
    throw std::invalid_argument(
        "ratio1 reuse attention selection length does not match the visible rows");
  }
  validate_attention_core_metadata(core, params.projection,
                                   params.output_projection, params.sink);
  check_attention_core_capacity(
      core, core_workspace(work, work.current_kv_bf16), hidden_out,
      current_kv_out, "ratio1 reuse attention workspace capacity is too small");
}

void validate_ratio1_reuse_attention_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionShape shape,
    unsigned max_precision, bool input_is_generated) {
  check_domain(position, max_precision);
  const AttentionCoreCounts core = core_counts(shape, position);
  std::int32_t previous = -1;
  for (const std::int32_t slot : selection.selected) {
    if (slot < 0 || static_cast<std::size_t>(slot) >= core.compressed_rows) {
      throw std::invalid_argument(
          "ratio1 reuse attention selection slot is outside the visible rows");
    }
    if (slot <= previous) {
      throw std::invalid_argument(
          "ratio1 reuse attention selection slots must be strictly ascending");
    }
    previous = slot;
  }
  if (!input_is_generated) {
    require_finite_bf16(input_bf16,
                        "ratio1 reuse attention requires finite input BF16");
  }
  require_finite_bf16(history.swa_bf16,
                      "ratio1 reuse attention requires finite local history");
  validate_attention_core_contents(params.projection, params.output_projection,
                                   params.sink);
  const std::size_t stride = core.main_scale_stride;
  for (const std::int32_t slot : selection.selected) {
    const auto codes = history.main_scales.subspan(
        static_cast<std::size_t>(slot) * stride, stride);
    for (const std::uint8_t code : codes) {
      if (code == 0 || code >= kPositiveScaleLimit) {
        throw std::invalid_argument(
            "ratio1 reuse attention selected main KV scales must be strictly "
            "positive E4M3FN");
      }
    }
  }
}

}  // namespace detail

void ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_ratio1_reuse_attention(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out);
}

}  // namespace df::attn
