#include "df/attn/reindex_attention.h"

#include "attn_preflight.h"
#include "compressed_attention_core.h"
#include "reindex_attention_detail.h"
#include "reindex_indexer_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0059 single-token ratio-1 Reindex main attention over an explicit source
// pool. Every descriptor, external payload, capacity and storage relation is
// preflighted before the first caller write; the pooled selection is staged in
// the workspace and hidden, current KV, selection and observation spans commit
// only after every numerical stage succeeds.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::AttentionCoreWorkspace;
using detail::RangeCollector;
using detail::ReindexAttentionShape;
using detail::ReindexAttentionTrace;
using detail::ReindexIndexerShape;

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kIndexGroup = 32;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr std::uint8_t kPositiveScaleLimit = 0x7Fu;
constexpr unsigned kMaximumPrecision = 12288;

struct Counts {
  AttentionCoreCounts core;
  std::size_t rows;
  std::size_t index_packed_stride, index_scale_stride;
};

Counts counts(ReindexAttentionShape shape, std::uint32_t position,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "reindex attention precision must be between 1 and 12288");
  }
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument(
        "reindex attention position is outside the model context");
  }
  if (shape.index_head_dim < kRopeWidth ||
      shape.index_head_dim % kIndexGroup != 0) {
    throw std::invalid_argument(
        "reindex attention index_head_dim is outside the index domain");
  }
  if (shape.index_head_dim > kPrivateRowCapacity) {
    throw std::overflow_error(
        "reindex attention private index row capacity is insufficient");
  }

  Counts size{};
  size.rows = static_cast<std::size_t>(position) + 1;
  size.core = detail::attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, size.rows);
  size.index_packed_stride = shape.index_head_dim / 2;
  size.index_scale_stride = shape.index_head_dim / kIndexGroup;
  (void)detail::checked_product(
      size.rows, size.index_packed_stride,
      "reindex attention count overflows size_t");
  (void)detail::checked_product(
      size.rows, size.index_scale_stride,
      "reindex attention count overflows size_t");
  return size;
}

AttentionCoreWorkspace core_workspace(const ReindexAttentionWorkspace& work) {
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

ReindexIndexerShape index_shape(ReindexAttentionShape shape) {
  return {shape.d, shape.q_rank, shape.index_heads, shape.index_head_dim};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)detail::checked_byte_range(values, message);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

void metadata(std::span<const std::uint16_t> input,
              const ReindexAttentionHistory& history,
              const ReindexAttentionParams& params, const Counts& size) {
  const AttentionCoreCounts& core = size.core;
  if (input.size() != core.d) {
    throw std::invalid_argument(
        "reindex attention input length does not match the shape");
  }
  if (history.swa_bf16.size() != core.local_rows * core.head_dim) {
    throw std::invalid_argument(
        "reindex attention local history length does not match the position");
  }
  if (history.main_packed.size() != size.rows * core.main_packed_stride) {
    throw std::invalid_argument(
        "reindex attention main history length does not match the position");
  }
  if (history.main_scales.size() != size.rows * core.main_scale_stride) {
    throw std::invalid_argument(
        "reindex attention main scales length does not match the position");
  }
  if (history.index.packed.size() !=
      size.rows * size.index_packed_stride) {
    throw std::invalid_argument(
        "reindex attention index history length does not match the position");
  }
  if (history.index.scales.size() !=
      size.rows * size.index_scale_stride) {
    throw std::invalid_argument(
        "reindex attention index scales length does not match the position");
  }
  detail::validate_attention_core_metadata(
      core, params.projection, params.output_projection, params.sink);
}

void register_trace(const ReindexAttentionTrace* trace, const Counts& size,
                    RangeCollector& ranges) {
  constexpr const char* kCapacity =
      "reindex attention trace capacity is too small";
  constexpr const char* kOverlap =
      "reindex attention storage ranges overlap";
  const std::size_t candidate_values = detail::checked_product(
      size.core.candidate_rows, size.core.head_dim,
      "reindex attention count overflows size_t");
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
                      const ReindexAttentionHistory& history,
                      CandidatePool pool,
                      const ReindexAttentionParams& params,
                      const ReindexAttentionWorkspace& work,
                      ReindexAttentionBuffers out,
                      const ReindexAttentionTrace* trace, const Counts& size,
                      ReindexAttentionShape shape, RangeCollector& ranges,
                      unsigned max_precision, bool outputs_are_workspace) {
  constexpr const char* kWorkspace =
      "reindex attention workspace capacity is too small";
  ranges.add_read(history.swa_bf16, kWorkspace);
  ranges.add_read(history.main_packed, kWorkspace);
  ranges.add_read(history.main_scales, kWorkspace);
  detail::register_attention_core_storage(
      size.core, input, params.projection, params.output_projection,
      params.sink, core_workspace(work), out.hidden_bf16, out.current_kv_bf16,
      ranges, outputs_are_workspace, kWorkspace);

  require_capacity(work.qr_bf16, size.core.q_rank, kWorkspace);
  ranges.add_write(work.qr_bf16, size.core.q_rank, kWorkspace);
  ranges.add_output(out.selected, size.core.selected, outputs_are_workspace,
                    kWorkspace);

  detail::preflight_reindex_indexer_rows_metadata(
      input, work.qr_bf16.first(size.core.q_rank), position, history.index,
      pool, params.indexer, work.indexer, work.selected, nullptr,
      index_shape(shape), max_precision, ranges, true, true);

  if (trace != nullptr) {
    register_trace(trace, size, ranges);
  }
}

void check_main_pool_scales(std::span<const std::uint8_t> scales,
                            CandidatePool pool, const Counts& size) {
  for (const std::int32_t block : pool.blocks) {
    const std::size_t begin =
        static_cast<std::size_t>(block) * kCandidateBlockSize;
    const std::size_t end = std::min(begin + kCandidateBlockSize, size.rows);
    for (std::size_t slot = begin; slot < end; ++slot) {
      const auto codes = scales.subspan(
          slot * size.core.main_scale_stride, size.core.main_scale_stride);
      for (const std::uint8_t code : codes) {
        if (code == 0 || code >= kPositiveScaleLimit) {
          throw std::invalid_argument(
              "reindex attention main KV scales must be strictly positive "
              "E4M3FN");
        }
      }
    }
  }
}

void contents(std::span<const std::uint16_t> input, std::uint32_t position,
              const ReindexAttentionHistory& history, CandidatePool pool,
              const ReindexAttentionParams& params,
              ReindexAttentionShape shape, const Counts& size) {
  detail::require_finite_bf16(
      input, "reindex attention requires finite input BF16");
  detail::require_finite_bf16(
      history.swa_bf16, "reindex attention requires finite local history");
  detail::validate_attention_core_contents(
      params.projection, params.output_projection, params.sink);
  detail::validate_reindex_indexer_rows_contents(
      input, {}, position, history.index, pool, params.indexer,
      index_shape(shape), true);
  check_main_pool_scales(history.main_scales, pool, size);
}

ReindexAttentionResult run(std::span<const std::uint16_t> input,
                           std::uint32_t position,
                           const ReindexAttentionHistory& history,
                           CandidatePool pool,
                           const ReindexAttentionParams& params,
                           const ReindexAttentionWorkspace& work,
                           ReindexAttentionBuffers out,
                           const ReindexAttentionTrace* trace,
                           ReindexAttentionShape shape, const Counts& size,
                           unsigned max_precision) {
  const AttentionCoreCounts& core = size.core;
  const AttentionCoreWorkspace workspace = core_workspace(work);
  const auto qr = work.qr_bf16.first(core.q_rank);
  const auto candidates = work.candidates_bf16.first(
      detail::checked_product(core.candidate_rows, core.head_dim,
                              "reindex attention count overflows size_t"));
  const auto indices = work.indices.first(core.slots);
  const auto attention = work.attention_bf16.first(core.q_count);
  const auto inverse = work.inverse_bf16.first(core.q_count);

  detail::run_projection_stage(input, position, params.projection, workspace,
                               qr, core, max_precision);

  detail::run_reindex_indexer_core_rows(
      input, qr, position, history.index, pool, params.indexer, work.indexer,
      index_shape(shape), max_precision);
  std::copy_n(work.indexer.selected.begin(), core.selected,
              work.selected.begin());

  detail::run_consume_stage(
      core, work.rotated_q_bf16.first(core.q_count), history.swa_bf16,
      {history.main_packed, {}, size.rows},
      {history.main_scales, {}, size.rows}, false,
      work.selected.first(core.selected), position, params.sink,
      params.output_projection, workspace, work.hidden_bf16.first(core.d),
      max_precision);

  std::copy_n(work.hidden_bf16.begin(), core.d, out.hidden_bf16.begin());
  std::copy_n(work.current_kv_bf16.begin(), core.head_dim,
              out.current_kv_bf16.begin());
  std::copy_n(work.selected.begin(), core.selected, out.selected.begin());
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
          ReindexAttentionSelection{position, size.rows,
                                    out.selected.first(core.selected)}};
}

}  // namespace

namespace detail {

void check_reindex_attention_range(std::uintptr_t begin, std::size_t count,
                                   std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument(
        "reindex attention element size must be positive");
  }
  const std::size_t bytes = checked_product(
      count, element_bytes,
      "reindex attention address range overflows size_t");
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument(
        "reindex attention address range overflows uintptr_t");
  }
}

ReindexAttentionResult evaluate_reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, const ReindexAttentionTrace* trace,
    ReindexAttentionShape shape, unsigned max_precision) {
  const ReindexAttentionTrace snapshot =
      trace != nullptr ? *trace : ReindexAttentionTrace{};
  const ReindexAttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;
  const Counts size = counts(shape, position, max_precision);
  metadata(input_bf16, history, params, size);
  RangeCollector ranges;
  register_storage(input_bf16, position, history, pool, params, work, out,
                   observation, size, shape, ranges, max_precision, false);
  contents(input_bf16, position, history, pool, params, shape, size);
  return run(input_bf16, position, history, pool, params, work, out,
             observation, shape, size, max_precision);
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

void preflight_reindex_attention_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, const ReindexAttentionTrace* trace,
    ReindexAttentionShape shape, unsigned max_precision,
    RangeCollector& ranges, bool outputs_are_workspace) {
  const Counts size = counts(shape, position, max_precision);
  metadata(input_bf16, history, params, size);
  register_storage(input_bf16, position, history, pool, params, work, out,
                   trace, size, shape, ranges, max_precision,
                   outputs_are_workspace);
}

void validate_reindex_attention_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionShape shape,
    unsigned max_precision) {
  const Counts size = counts(shape, position, max_precision);
  contents(input_bf16, position, history, pool, params, shape, size);
}

ReindexAttentionResult run_reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out, const ReindexAttentionTrace* trace,
    ReindexAttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, max_precision);
  return run(input_bf16, position, history, pool, params, work, out, trace,
             shape, size, max_precision);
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
