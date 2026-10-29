#include "df/attn/reuse_compressed_attention.h"

#include "compressed_attention_core.h"
#include "reuse_compressed_attention_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

// P0054 Reuse consumption. Every external descriptor, payload domain and
// storage relation is preflighted before the first caller write; the shared
// projection and candidate-consumption core is identical to Full's.
namespace df::attn {
namespace {

constexpr unsigned kMaximumPrecision = 12288;
const char* const kOverlap =
    "reuse compressed attention storage ranges overlap";
const char* const kWorkspace =
    "reuse compressed attention workspace capacity is too small";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(
      left, right, "reuse compressed attention count overflows size_t");
}

struct Counts {
  detail::AttentionCoreCounts core;
  std::size_t compressed_bytes, compressed_scale_bytes;
};

Counts counts(detail::ReuseCompressedAttentionShape shape,
              std::uint32_t position, unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "reuse compressed attention precision must be between 1 and 12288");
  }
  Counts size{};
  size.core = detail::attention_core_counts(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position);
  size.compressed_bytes =
      product(size.core.compressed_rows, size.core.main_packed_stride);
  size.compressed_scale_bytes =
      product(size.core.compressed_rows, size.core.main_scale_stride);
  return size;
}

detail::AttentionCoreWorkspace core_workspace(
    const ReuseCompressedAttentionWorkspace& work) {
  return {work.projection,
          work.projected_q_bf16,
          work.projected_kv_bf16,
          work.forward_rope,
          work.inverse_rope,
          work.rotated_q_bf16,
          work.rotated_kv_bf16,
          work.kv_codes,
          work.kv_scales,
          work.current_kv_bf16,
          work.candidates_bf16,
          work.indices,
          work.attention,
          work.attention_bf16,
          work.inverse_bf16,
          work.output_projection,
          work.hidden_bf16};
}

void validate_metadata(std::span<const std::uint16_t> input,
                       std::uint32_t position,
                       const ReuseCompressedAttentionHistory& history,
                       CompressedAttentionSelection selection,
                       const ReuseCompressedAttentionParams& params,
                       const Counts& size) {
  const detail::AttentionCoreCounts& core = size.core;
  if (input.size() != core.d) {
    throw std::invalid_argument(
        "reuse compressed attention input length does not match the shape");
  }
  if (history.swa_bf16.size() != product(core.local_rows, core.head_dim)) {
    throw std::invalid_argument(
        "reuse compressed attention local history length does not match the position");
  }
  if (history.main_packed.size() != size.compressed_bytes ||
      history.main_scales.size() != size.compressed_scale_bytes) {
    throw std::invalid_argument(
        "reuse compressed attention main history length does not match the position");
  }
  if (selection.position != position ||
      selection.visible_rows != core.compressed_rows) {
    throw std::invalid_argument(
        "reuse compressed attention selection does not match the position");
  }
  if (selection.selected.size() != core.selected) {
    throw std::invalid_argument(
        "reuse compressed attention selection length does not match the visible rows");
  }
  detail::validate_attention_core_metadata(core, params.projection,
                                           params.output_projection,
                                           params.sink);
}

void validate_contents(std::span<const std::uint16_t> input,
                       const ReuseCompressedAttentionHistory& history,
                       CompressedAttentionSelection selection,
                       const ReuseCompressedAttentionParams& params,
                       const Counts& size) {
  std::int32_t previous = -1;
  for (const std::int32_t slot : selection.selected) {
    if (slot < 0 || static_cast<std::size_t>(slot) >= size.core.compressed_rows) {
      throw std::invalid_argument(
          "reuse compressed attention selection slot is outside the visible rows");
    }
    if (slot <= previous) {
      throw std::invalid_argument(
          "reuse compressed attention selection slots must be strictly ascending");
    }
    previous = slot;
  }
  detail::require_finite_bf16(
      input, "reuse compressed attention requires finite input BF16");
  detail::require_finite_bf16(
      history.swa_bf16,
      "reuse compressed attention requires finite local history");
  detail::validate_attention_core_contents(
      params.projection, params.output_projection, params.sink);
  detail::check_attention_main_scales(
      {history.main_scales, {}, size.core.compressed_rows},
      size.core.compressed_rows, size.core.main_scale_stride);
}

void register_storage(std::span<const std::uint16_t> input,
                      const ReuseCompressedAttentionHistory& history,
                      CompressedAttentionSelection selection,
                      const ReuseCompressedAttentionParams& params,
                      const ReuseCompressedAttentionWorkspace& work,
                      std::span<std::uint16_t> hidden_out,
                      std::span<std::uint16_t> current_kv_out,
                      const detail::ReuseCompressedAttentionTrace* trace,
                      const Counts& size, detail::RangeCollector& ranges) {
  ranges.add_read(history.swa_bf16, kWorkspace);
  ranges.add_read(history.main_packed, kWorkspace);
  ranges.add_read(history.main_scales, kWorkspace);
  ranges.add_read(selection.selected, kWorkspace);
  detail::register_attention_core_storage(
      size.core, input, params.projection, params.output_projection,
      params.sink, core_workspace(work), hidden_out, current_kv_out, ranges,
      false, kWorkspace);

  if (trace != nullptr) {
    const std::size_t candidate_values =
        product(size.core.candidate_rows, size.core.head_dim);
    ranges.add_observation(trace->rotated_q_bf16, size.core.q_count, kOverlap);
    ranges.add_observation(trace->candidates_bf16, candidate_values, kOverlap);
    ranges.add_observation(trace->indices, size.core.slots, kOverlap);
    ranges.add_observation(trace->attention_bf16, size.core.q_count, kOverlap);
    ranges.add_observation(trace->inverse_bf16, size.core.q_count, kOverlap);
  }
}

void commit(const ReuseCompressedAttentionWorkspace& work,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out,
            const detail::ReuseCompressedAttentionTrace* trace,
            const Counts& size) {
  std::copy_n(work.hidden_bf16.begin(), size.core.d, hidden_out.begin());
  std::copy_n(work.current_kv_bf16.begin(), size.core.head_dim,
              current_kv_out.begin());
  if (trace == nullptr) {
    return;
  }
  const std::size_t candidate_values =
      product(size.core.candidate_rows, size.core.head_dim);
  std::copy_n(work.rotated_q_bf16.begin(), size.core.q_count,
              trace->rotated_q_bf16.begin());
  std::copy_n(work.candidates_bf16.begin(), candidate_values,
              trace->candidates_bf16.begin());
  std::copy_n(work.indices.begin(), size.core.slots,
              trace->indices.begin());
  std::copy_n(work.attention_bf16.begin(), size.core.q_count,
              trace->attention_bf16.begin());
  std::copy_n(work.inverse_bf16.begin(), size.core.q_count,
              trace->inverse_bf16.begin());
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
    ReuseCompressedAttentionShape shape, unsigned max_precision) {
  const ReuseCompressedAttentionTrace trace_snapshot =
      trace != nullptr ? *trace : ReuseCompressedAttentionTrace{};
  const ReuseCompressedAttentionTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;

  const Counts size = counts(shape, position, max_precision);
  validate_metadata(input_bf16, position, history, selection, params, size);

  detail::AttentionCoreWorkspace core = core_workspace(work);
  detail::require_attention_core_capacity(size.core, core);

  detail::RangeCollector ranges;
  register_storage(input_bf16, history, selection, params, work, hidden_out,
                   current_kv_out, observation, size, ranges);
  validate_contents(input_bf16, history, selection, params, size);

  detail::run_projection_stage(input_bf16, position, params.projection, core,
                               {}, size.core, max_precision);
  detail::run_consume_stage(
      size.core, core.rotated_q_bf16.first(size.core.q_count),
      history.swa_bf16,
      detail::SplitRows{history.main_packed, {}, size.core.compressed_rows},
      detail::SplitRows{history.main_scales, {}, size.core.compressed_rows},
      false, selection.selected, position, params.sink,
      params.output_projection, core, core.hidden_bf16.first(size.core.d),
      max_precision);

  commit(work, hidden_out, current_kv_out, observation, size);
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
