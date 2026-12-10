#include "ratio1_attention.h"

#include "attn_preflight.h"
#include "candidate_indexer_detail.h"
#include "compressed_attention_core.h"
#include "full_indexer_detail.h"
#include "ratio1_attention_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

// P0058 single-token ratio-1 Full attention over explicit two-way histories.
// The candidate indexer writes the formal selection and block pool, and the
// shared core writes hidden and current KV straight into the caller's buffers;
// each stage checks the encodings it consumes.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::AttentionCoreWorkspace;
using detail::CompressedAttentionHistoryView;
using detail::FullIndexerHistoryView;
using detail::FullIndexerShape;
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

[[maybe_unused]] bool in_domain(Ratio1AttentionShape shape,
                                std::uint32_t position,
                                unsigned max_precision) {
  return max_precision != 0 && max_precision <= kMaximumPrecision &&
         position < df::core::kRopeContext &&
         shape.index_head_dim >= kRopeWidth &&
         shape.index_head_dim % kIndexGroup == 0 &&
         shape.index_head_dim <= kPrivateRowCapacity;
}

Counts counts(Ratio1AttentionShape shape, std::uint32_t position,
              std::optional<std::size_t> local_rows_override = std::nullopt) {
  Counts size{};
  size.rows = static_cast<std::size_t>(position) + 1;
  size.core = detail::attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, size.rows, local_rows_override);
  size.index_packed_stride = shape.index_head_dim / 2;
  size.index_scale_stride = shape.index_head_dim / kIndexGroup;
  size.blocks = size.rows / kCandidateBlockSize +
                (size.rows % kCandidateBlockSize != 0);
  size.pool = std::min(size.blocks, kCandidateTopkBlocks);
  return size;
}

AttentionCoreWorkspace core_workspace(const Ratio1AttentionWorkspace& work,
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

FullIndexerShape index_shape(Ratio1AttentionShape shape) {
  return {shape.d, shape.q_rank, shape.index_heads, shape.index_head_dim};
}

FullIndexerHistoryView index_view(
    const CompressedAttentionHistoryView& history) {
  return {history.index_packed, history.index_scales,
          history.check_prefix_contents, history.tail_generated};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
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

Ratio1AttentionResult run(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          const CompressedAttentionHistoryView& history,
                          const Ratio1AttentionParams& params,
                          const Ratio1AttentionWorkspace& work,
                          Ratio1AttentionBuffers out,
                          const Ratio1AttentionTrace* trace,
                          Ratio1AttentionShape shape, unsigned max_precision,
                          std::optional<std::size_t> local_rows_override =
                              std::nullopt) {
  assert(in_domain(shape, position, max_precision));
  const Counts size = counts(shape, position, local_rows_override);
  const AttentionCoreCounts& core = size.core;
  assert(input.size() == core.d &&
         history.swa_bf16.size() == core.local_rows * core.head_dim);
  assert(out.hidden_bf16.size() >= core.d &&
         out.current_kv_bf16.size() >= core.head_dim &&
         out.selected.size() >= core.selected &&
         out.candidate_blocks.size() >= size.pool);
  const auto hidden = out.hidden_bf16.first(core.d);
  const auto current_kv = out.current_kv_bf16.first(core.head_dim);
  const AttentionCoreWorkspace workspace = core_workspace(work, current_kv);
  const auto qr = work.qr_bf16.first(core.q_rank);

  detail::run_projection_stage(input, position, params.projection, workspace,
                               qr, core, max_precision);
  const CandidateIndexerOutput selection = detail::run_candidate_indexer_rows(
      input, qr, position, index_view(history), params.indexer, work.indexer,
      index_shape(shape), size.rows, max_precision, out.selected,
      out.candidate_blocks);
  detail::run_consume_stage(
      core, work.rotated_q_bf16.first(core.q_count), history.swa_bf16,
      history.main_packed, history.main_scales, history.tail_generated,
      selection.selected, position, params.sink, params.output_projection,
      workspace, hidden, max_precision);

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
  return {hidden, current_kv, selection};
}

}  // namespace

namespace detail {

Ratio1AttentionResult evaluate_ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const CompressedAttentionHistoryView view{
      history.swa_bf16,
      {history.main_packed, {}, rows},
      {history.main_scales, {}, rows},
      {history.index.packed, {}, rows},
      {history.index.scales, {}, rows},
      true,
      false};
  return run(input_bf16, position, view, params, work, out, trace, shape,
             max_precision);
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

Ratio1AttentionResult run_ratio1_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    Ratio1AttentionShape shape, unsigned max_precision,
    std::optional<std::size_t> local_rows_override) {
  return run(input_bf16, position, history, params, work, out, nullptr, shape,
             max_precision, local_rows_override);
}

void preflight_ratio1_attention_view_metadata(
    std::span<const std::uint16_t> input, std::uint32_t position,
    CompressedAttentionHistoryView history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out,
    Ratio1AttentionShape shape, unsigned max_precision,
    std::optional<std::size_t> local_rows_override) {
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
  const Counts size = counts(shape, position, local_rows_override);
  const AttentionCoreCounts& core = size.core;
  (void)checked_product(size.rows, size.index_packed_stride,
                        "ratio1 attention count overflows size_t");
  (void)checked_product(size.rows, size.index_scale_stride,
                        "ratio1 attention count overflows size_t");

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
  validate_attention_core_metadata(core, params.projection,
                                   params.output_projection, params.sink);

  constexpr const char* kWorkspace =
      "ratio1 attention workspace capacity is too small";
  check_attention_core_capacity(core, core_workspace(work, work.current_kv_bf16),
                                out.hidden_bf16, out.current_kv_bf16,
                                kWorkspace);
  require_capacity(work.qr_bf16, core.q_rank, kWorkspace);
  require_capacity(out.selected, core.selected, kWorkspace);
  require_capacity(out.candidate_blocks, size.pool, kWorkspace);
  preflight_candidate_indexer_rows_metadata(
      input, work.qr_bf16.first(core.q_rank), position, index_view(history),
      params.indexer, work.indexer, work.selected, work.candidate_blocks,
      nullptr, index_shape(shape), size.rows, max_precision);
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
