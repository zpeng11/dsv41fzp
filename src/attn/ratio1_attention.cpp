#include "df/attn/ratio1_attention.h"

#include "attn_preflight.h"
#include "candidate_indexer_detail.h"
#include "compressed_attention_core.h"
#include "full_indexer_detail.h"
#include "ratio1_attention_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0058 single-token ratio-1 Full attention over explicit two-way histories.
// Every descriptor, external payload, capacity and storage relation is
// preflighted before the first caller write; the candidate selection, block
// pool, hidden, current KV and observation spans commit only after every
// numerical stage succeeds.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::AttentionCoreWorkspace;
using detail::CompressedAttentionHistoryView;
using detail::FullIndexerHistoryView;
using detail::FullIndexerShape;
using detail::RangeCollector;
using detail::Ratio1AttentionShape;
using detail::Ratio1AttentionTrace;

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kIndexGroup = 32;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr unsigned kMaximumPrecision = 12288;

struct Counts {
  AttentionCoreCounts core;
  std::size_t rows, blocks, pool;
  std::size_t index_packed_stride, index_scale_stride;
};

Counts counts(Ratio1AttentionShape shape, std::uint32_t position,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "ratio1 attention precision must be between 1 and 12288");
  }
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument(
        "ratio1 attention position is outside the model context");
  }
  if (shape.index_head_dim < kRopeWidth ||
      shape.index_head_dim % kIndexGroup != 0) {
    throw std::invalid_argument(
        "ratio1 attention index_head_dim is outside the index domain");
  }
  if (shape.index_head_dim > kPrivateRowCapacity) {
    throw std::overflow_error(
        "ratio1 attention private index row capacity is insufficient");
  }

  Counts size{};
  size.rows = static_cast<std::size_t>(position) + 1;
  size.core = detail::attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, size.rows);
  size.index_packed_stride = shape.index_head_dim / 2;
  size.index_scale_stride = shape.index_head_dim / kIndexGroup;
  size.blocks = size.rows / kCandidateBlockSize +
                (size.rows % kCandidateBlockSize != 0);
  size.pool = std::min(size.blocks, kCandidateTopkBlocks);
  (void)detail::checked_product(size.rows, size.index_packed_stride,
                                "ratio1 attention count overflows size_t");
  (void)detail::checked_product(size.rows, size.index_scale_stride,
                                "ratio1 attention count overflows size_t");
  return size;
}

AttentionCoreWorkspace core_workspace(const Ratio1AttentionWorkspace& work) {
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

FullIndexerShape index_shape(Ratio1AttentionShape shape) {
  return {shape.d, shape.q_rank, shape.index_heads, shape.index_head_dim};
}

FullIndexerHistoryView index_view(
    const CompressedAttentionHistoryView& history) {
  return {history.index_packed, history.index_scales,
          history.prefix_is_external, history.check_prefix_contents,
          history.tail_generated};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)detail::checked_byte_range(values, message);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

void require_history_rows(const detail::SplitRows& rows, std::size_t total,
                          std::size_t stride, const char* message) {
  if (rows.prefix_rows > total || total > rows.prefix_rows + 1 ||
      (!rows.tail.empty()) != (total != rows.prefix_rows)) {
    throw std::invalid_argument(message);
  }
  if (rows.prefix.size() != rows.prefix_rows * stride) {
    throw std::invalid_argument(message);
  }
  if (!rows.tail.empty() && rows.tail.size() != stride) {
    throw std::invalid_argument(message);
  }
}

void metadata(std::span<const std::uint16_t> input,
              const CompressedAttentionHistoryView& history,
              const Ratio1AttentionParams& params, const Counts& size) {
  const AttentionCoreCounts& core = size.core;
  constexpr const char* kRows =
      "ratio1 attention history rows do not match the position";
  if (input.size() != core.d) {
    throw std::invalid_argument(
        "ratio1 attention input length does not match the shape");
  }
  if (history.swa_bf16.size() != core.local_rows * core.head_dim) {
    throw std::invalid_argument(
        "ratio1 attention local history length does not match the position");
  }
  require_history_rows(history.main_packed, size.rows,
                       core.main_packed_stride, kRows);
  require_history_rows(history.main_scales, size.rows,
                       core.main_scale_stride, kRows);
  require_history_rows(history.index_packed, size.rows,
                       size.index_packed_stride, kRows);
  require_history_rows(history.index_scales, size.rows,
                       size.index_scale_stride, kRows);
  if (history.main_packed.prefix_rows != history.main_scales.prefix_rows ||
      history.main_packed.prefix_rows != history.index_packed.prefix_rows ||
      history.main_packed.prefix_rows != history.index_scales.prefix_rows ||
      history.main_packed.has_tail() != history.main_scales.has_tail() ||
      history.main_packed.has_tail() != history.index_packed.has_tail() ||
      history.main_packed.has_tail() != history.index_scales.has_tail()) {
    throw std::invalid_argument(kRows);
  }
  detail::validate_attention_core_metadata(
      core, params.projection, params.output_projection, params.sink);
}

void register_trace(const Ratio1AttentionTrace* trace, const Counts& size,
                    RangeCollector& ranges) {
  constexpr const char* kCapacity =
      "ratio1 attention trace capacity is too small";
  constexpr const char* kOverlap =
      "ratio1 attention storage ranges overlap";
  const std::size_t candidate_values = detail::checked_product(
      size.core.candidate_rows, size.core.head_dim,
      "ratio1 attention count overflows size_t");
  require_capacity(trace->qr_bf16, size.core.q_rank, kCapacity);
  require_capacity(trace->rotated_q_bf16, size.core.q_count, kCapacity);
  require_capacity(trace->candidates_bf16, candidate_values, kCapacity);
  require_capacity(trace->indices, size.core.slots, kCapacity);
  require_capacity(trace->attention_bf16, size.core.q_count, kCapacity);
  require_capacity(trace->inverse_bf16, size.core.q_count, kCapacity);
  ranges.add_observation(trace->qr_bf16, size.core.q_rank, kOverlap);
  ranges.add_observation(trace->rotated_q_bf16, size.core.q_count, kOverlap);
  ranges.add_observation(trace->candidates_bf16, candidate_values, kOverlap);
  ranges.add_observation(trace->indices, size.core.slots, kOverlap);
  ranges.add_observation(trace->attention_bf16, size.core.q_count, kOverlap);
  ranges.add_observation(trace->inverse_bf16, size.core.q_count, kOverlap);
}

void register_storage(std::span<const std::uint16_t> input,
                      std::uint32_t position,
                      const CompressedAttentionHistoryView& history,
                      const Ratio1AttentionParams& params,
                      const Ratio1AttentionWorkspace& work,
                      Ratio1AttentionBuffers out,
                      const Ratio1AttentionTrace* trace, const Counts& size,
                      Ratio1AttentionShape shape, RangeCollector& ranges,
                      bool outputs_are_workspace, unsigned max_precision) {
  constexpr const char* kWorkspace =
      "ratio1 attention workspace capacity is too small";
  ranges.add_read(history.swa_bf16, kWorkspace);
  if (history.prefix_is_external) {
    ranges.add_read(history.main_packed.prefix, kWorkspace);
    ranges.add_read(history.main_scales.prefix, kWorkspace);
    ranges.add_read(history.index_packed.prefix, kWorkspace);
    ranges.add_read(history.index_scales.prefix, kWorkspace);
    if (history.main_packed.has_tail() && !history.tail_generated) {
      ranges.add_read(history.main_packed.tail, kWorkspace);
      ranges.add_read(history.main_scales.tail, kWorkspace);
      ranges.add_read(history.index_packed.tail, kWorkspace);
      ranges.add_read(history.index_scales.tail, kWorkspace);
    }
  }
  detail::register_attention_core_storage(
      size.core, input, params.projection, params.output_projection,
      params.sink, core_workspace(work), out.hidden_bf16, out.current_kv_bf16,
      ranges, outputs_are_workspace, kWorkspace);

  require_capacity(work.qr_bf16, size.core.q_rank, kWorkspace);
  ranges.add_write(work.qr_bf16, size.core.q_rank, kWorkspace);
  ranges.add_output(out.selected, size.core.selected, outputs_are_workspace,
                    kWorkspace);
  ranges.add_output(out.candidate_blocks, size.pool, outputs_are_workspace,
                    kWorkspace);

  detail::preflight_candidate_indexer_rows_metadata(
      input, work.qr_bf16.first(size.core.q_rank), position,
      index_view(history), params.indexer, work.indexer, work.selected,
      work.candidate_blocks, nullptr, index_shape(shape), size.rows,
      max_precision, ranges, true, false, true);

  if (trace != nullptr) {
    register_trace(trace, size, ranges);
  }
}

void contents(std::span<const std::uint16_t> input, std::uint32_t position,
              const CompressedAttentionHistoryView& history,
              const Ratio1AttentionParams& params, Ratio1AttentionShape shape,
              const Counts& size) {
  detail::require_finite_bf16(
      input, "ratio1 attention requires finite input BF16");
  detail::require_finite_bf16(
      history.swa_bf16, "ratio1 attention requires finite local history");
  detail::validate_attention_core_contents(
      params.projection, params.output_projection, params.sink);
  if (history.check_prefix_contents) {
    const std::size_t checked_scales =
        history.main_scales.prefix_rows +
        (history.main_scales.has_tail() && !history.tail_generated ? 1 : 0);
    detail::check_attention_main_scales(history.main_scales, checked_scales,
                                        size.core.main_scale_stride);
  }
  detail::validate_full_indexer_rows_contents(
      input, {}, position, index_view(history), params.indexer,
      index_shape(shape), size.rows, false);
}

Ratio1AttentionResult run(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          const CompressedAttentionHistoryView& history,
                          const Ratio1AttentionParams& params,
                          const Ratio1AttentionWorkspace& work,
                          Ratio1AttentionBuffers out,
                          const Ratio1AttentionTrace* trace,
                          Ratio1AttentionShape shape, const Counts& size,
                          unsigned max_precision) {
  const AttentionCoreCounts& core = size.core;
  const AttentionCoreWorkspace workspace = core_workspace(work);
  const auto candidates = work.candidates_bf16.first(
      detail::checked_product(core.candidate_rows, core.head_dim,
                              "ratio1 attention count overflows size_t"));
  const auto indices = work.indices.first(core.slots);
  const auto attention = work.attention_bf16.first(core.q_count);
  const auto inverse = work.inverse_bf16.first(core.q_count);

  detail::run_projection_stage(input, position, params.projection, workspace,
                               work.qr_bf16.first(core.q_rank), core,
                               max_precision);

  const CandidateIndexerOutput selection =
      detail::run_candidate_indexer_rows(
          input, work.qr_bf16.first(core.q_rank), position,
          index_view(history), params.indexer, work.indexer,
          index_shape(shape), size.rows, max_precision, work.selected,
          work.candidate_blocks);

  detail::run_consume_stage(
      core, work.rotated_q_bf16.first(core.q_count), history.swa_bf16,
      history.main_packed, history.main_scales, history.tail_generated,
      selection.selected, position, params.sink, params.output_projection,
      workspace, work.hidden_bf16.first(core.d), max_precision);

  std::copy_n(work.hidden_bf16.begin(), core.d, out.hidden_bf16.begin());
  std::copy_n(work.current_kv_bf16.begin(), core.head_dim,
              out.current_kv_bf16.begin());
  std::copy_n(selection.selected.begin(), selection.selected.size(),
              out.selected.begin());
  std::copy_n(selection.pool.blocks.begin(), selection.pool.blocks.size(),
              out.candidate_blocks.begin());
  if (trace != nullptr) {
    std::copy_n(work.qr_bf16.begin(), core.q_rank, trace->qr_bf16.begin());
    std::copy_n(work.rotated_q_bf16.begin(), core.q_count,
                trace->rotated_q_bf16.begin());
    std::copy_n(candidates.begin(), core.candidate_rows * core.head_dim,
                trace->candidates_bf16.begin());
    std::copy_n(indices.begin(), core.slots, trace->indices.begin());
    std::copy_n(attention.begin(), core.q_count, trace->attention_bf16.begin());
    std::copy_n(inverse.begin(), core.q_count, trace->inverse_bf16.begin());
  }

  return {out.hidden_bf16.first(core.d),
          out.current_kv_bf16.first(core.head_dim),
          CandidateIndexerOutput{
              out.selected.first(selection.selected.size()),
              CandidatePool{position, size.rows,
                            out.candidate_blocks.first(
                                selection.pool.blocks.size())}}};
}

}  // namespace

namespace detail {

void check_ratio1_attention_range(std::uintptr_t begin, std::size_t count,
                                  std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument(
        "ratio1 attention element size must be positive");
  }
  const std::size_t bytes = checked_product(
      count, element_bytes, "ratio1 attention address range overflows size_t");
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument(
        "ratio1 attention address range overflows uintptr_t");
  }
}

Ratio1AttentionResult evaluate_ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  const Ratio1AttentionTrace snapshot =
      trace != nullptr ? *trace : Ratio1AttentionTrace{};
  const Ratio1AttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;
  const Counts size = counts(shape, position, max_precision);
  const CompressedAttentionHistoryView view{
      history.swa_bf16,
      {history.main_packed, {}, size.rows},
      {history.main_scales, {}, size.rows},
      {history.index.packed, {}, size.rows},
      {history.index.scales, {}, size.rows},
      true,
      true,
      false};
  metadata(input_bf16, view, params, size);
  RangeCollector ranges;
  register_storage(input_bf16, position, view, params, work, out, observation,
                   size, shape, ranges, false, max_precision);
  contents(input_bf16, position, view, params, shape, size);
  return run(input_bf16, position, view, params, work, out, observation, shape,
             size, max_precision);
}

void preflight_ratio1_attention_view_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  const Ratio1AttentionTrace snapshot =
      trace != nullptr ? *trace : Ratio1AttentionTrace{};
  const Ratio1AttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;
  const Counts size = counts(shape, position, max_precision);
  metadata(input_bf16, history, params, size);
  register_storage(input_bf16, position, history, params, work, out,
                   observation, size, shape, ranges, outputs_are_workspace,
                   max_precision);
}

void validate_ratio1_attention_view_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, max_precision);
  contents(input_bf16, position, history, params, shape, size);
}

Ratio1AttentionResult run_ratio1_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  const Ratio1AttentionTrace snapshot =
      trace != nullptr ? *trace : Ratio1AttentionTrace{};
  const Ratio1AttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;
  const Counts size = counts(shape, position, max_precision);
  return run(input_bf16, position, history, params, work, out, observation,
             shape, size, max_precision);
}

Ratio1AttentionResult trace_ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    Ratio1AttentionTrace trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  return evaluate_ratio1_attention(input_bf16, position, history, params, work,
                                   out, &trace, shape, max_precision);
}

}  // namespace detail

Ratio1AttentionResult ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out) {
  return detail::evaluate_ratio1_attention(input_bf16, position, history,
                                           params, work, out);
}

}  // namespace df::attn
