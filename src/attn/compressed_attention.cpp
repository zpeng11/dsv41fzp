#include "df/attn/compressed_attention.h"

#include "compressed_attention_core.h"
#include "compressed_attention_detail.h"
#include "full_indexer_detail.h"
#include "sparse_attention_detail.h"
#include "../core/attention_output_projection_detail.h"
#include "../core/attention_projection_detail.h"
#include "../core/bf16_grouped_linear_detail.h"
#include "../core/rope_detail.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"
#include "df/quant/act_quant.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

// P0052 single-token Full compressed attention. Every descriptor, external
// payload, capacity and storage relation is preflighted before the first
// caller write; both formal outputs and observation spans commit only after
// every numerical stage succeeds.
namespace df::attn {
namespace {

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kRatio = 2;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr std::size_t kMaximumPrecision = 12288;
constexpr std::uint32_t kPositiveScaleLimit = 0x7Fu;

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("compressed attention count overflows size_t");
  }
  return left * right;
}

struct Counts {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
  std::size_t q_count, group_k, middle;
  std::size_t local_rows, source_rows, compressed_rows, selected;
  std::size_t local_slots, slots, blocks, candidate_rows;
  std::size_t index_q_count, index_weight_count;
  std::size_t main_packed_stride, main_scale_stride;
  std::size_t index_packed_stride, index_scale_stride;
  std::size_t index_q_packed, index_q_scales;
  std::uint32_t scale_bits;
};

Counts counts(detail::CompressedAttentionShape shape, std::uint32_t position,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "compressed attention precision must be between 1 and 12288");
  }
  if (shape.index_head_dim < kRopeWidth || shape.index_head_dim % 32 != 0) {
    throw std::invalid_argument(
        "compressed attention index_head_dim is outside the index domain");
  }
  if (shape.index_head_dim > kPrivateRowCapacity) {
    throw std::overflow_error(
        "compressed attention private index row capacity is insufficient");
  }

  const detail::AttentionCoreCounts core = detail::attention_core_counts(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position);
  Counts size{};
  size.d = core.d;
  size.q_rank = core.q_rank;
  size.heads = core.heads;
  size.head_dim = core.head_dim;
  size.groups = core.groups;
  size.o_rank = core.o_rank;
  size.index_heads = shape.index_heads;
  size.index_head_dim = shape.index_head_dim;
  size.q_count = core.q_count;
  size.group_k = core.group_k;
  size.middle = core.middle;
  size.local_rows = core.local_rows;
  size.source_rows = core.source_rows;
  size.compressed_rows = core.compressed_rows;
  size.selected = core.selected;
  size.local_slots = core.local_slots;
  size.slots = core.slots;
  size.blocks = core.blocks;
  size.candidate_rows = core.candidate_rows;
  size.main_packed_stride = core.main_packed_stride;
  size.main_scale_stride = core.main_scale_stride;
  size.index_packed_stride = shape.index_head_dim / 2;
  size.index_scale_stride = shape.index_head_dim / 32;
  size.index_q_count = product(shape.index_heads, shape.index_head_dim);
  size.index_weight_count = product(shape.index_heads, shape.d);
  (void)df::quant::detail::check_fp8_linear_counts(size.index_q_count,
                                                   shape.q_rank);
  size.index_q_packed = product(shape.index_heads, size.index_packed_stride);
  size.index_q_scales = product(shape.index_heads, size.index_scale_stride);
  size.scale_bits = core.scale_bits;

  (void)product(size.local_rows, size.head_dim);
  (void)product(size.compressed_rows, size.main_packed_stride);
  (void)product(size.compressed_rows, size.main_scale_stride);
  (void)product(size.compressed_rows, size.index_packed_stride);
  (void)product(size.compressed_rows, size.index_scale_stride);
  (void)product(size.candidate_rows, size.head_dim);
  (void)product(size.heads, size.slots);
  (void)product(size.heads, size.blocks);
  (void)product(size.heads, size.head_dim);
  (void)product(size.index_q_count, sizeof(std::uint16_t));
  (void)product(size.compressed_rows, sizeof(std::uint16_t));
  return size;
}

struct Range {
  std::uintptr_t begin, end;
};

detail::AttentionCoreCounts core_counts(const Counts& size) {
  return {size.d,           size.q_rank,        size.heads,
          size.head_dim,    size.groups,        size.o_rank,
          size.q_count,     size.group_k,       size.middle,
          size.local_rows,  size.source_rows,   size.compressed_rows,
          size.selected,    size.local_slots,   size.slots,
          size.blocks,      size.candidate_rows, size.main_packed_stride,
          size.main_scale_stride, size.scale_bits};
}

detail::AttentionCoreWorkspace core_workspace(
    const CompressedAttentionWorkspace& work) {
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

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  detail::check_compressed_attention_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("compressed attention nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

void require_history_rows(const detail::SplitRows& rows, std::size_t total,
                          std::size_t stride, const char* message) {
  if (rows.prefix_rows > total || total > rows.prefix_rows + 1 ||
      (!rows.tail.empty()) != (total != rows.prefix_rows) ||
      rows.prefix.size() != rows.prefix_rows * stride ||
      (!rows.tail.empty() && rows.tail.size() != stride)) {
    throw std::invalid_argument(message);
  }
}

void validate_metadata(std::span<const std::uint16_t> input,
                       const detail::CompressedAttentionHistoryView& history,
                       const CompressedAttentionParams& params,
                       const Counts& size) {
  if (input.size() != size.d) {
    throw std::invalid_argument(
        "compressed attention input length does not match the shape");
  }
  if (history.swa_bf16.size() != product(size.local_rows, size.head_dim)) {
    throw std::invalid_argument(
        "compressed attention local history length does not match the position");
  }
  if (history.main_packed.prefix_rows != history.main_scales.prefix_rows ||
      history.index_packed.prefix_rows != history.index_scales.prefix_rows ||
      history.main_packed.prefix_rows != history.index_packed.prefix_rows ||
      history.main_packed.has_tail() != history.main_scales.has_tail() ||
      history.index_packed.has_tail() != history.index_scales.has_tail() ||
      history.main_packed.has_tail() != history.index_packed.has_tail()) {
    throw std::invalid_argument(
        "compressed attention history rows do not match the position");
  }
  require_history_rows(history.main_packed, size.compressed_rows,
                       size.main_packed_stride,
                       "compressed attention main history length does not match the position");
  require_history_rows(history.main_scales, size.compressed_rows,
                       size.main_scale_stride,
                       "compressed attention main history length does not match the position");
  require_history_rows(history.index_packed, size.compressed_rows,
                       size.index_packed_stride,
                       "compressed attention index history length does not match the position");
  require_history_rows(history.index_scales, size.compressed_rows,
                       size.index_scale_stride,
                       "compressed attention index history length does not match the position");

  detail::validate_attention_core_metadata(
      core_counts(size), params.projection, params.output_projection,
      params.sink);

  if (params.indexer.weights_proj_bf16.size() != size.index_weight_count) {
    throw std::invalid_argument(
        "compressed attention indexer weights do not match the shape");
  }
  if (params.indexer.wq_b.n != size.index_q_count ||
      params.indexer.wq_b.k != size.q_rank) {
    throw std::invalid_argument(
        "compressed attention indexer matrix does not match the shape");
  }
  df::quant::detail::validate_fp8_matrix(params.indexer.wq_b);
}

void require_capacity_metadata(const Counts& size,
                               const CompressedAttentionWorkspace& work) {
  const detail::AttentionCoreCounts core = core_counts(size);
  const detail::AttentionCoreWorkspace workspace = core_workspace(work);
  detail::require_attention_core_capacity(core, workspace);
  require_capacity(work.qr_bf16, size.q_rank,
                   "compressed attention qr workspace is too small");
  require_capacity(work.selected, size.selected,
                   "compressed attention selected workspace is too small");

  if (size.compressed_rows == 0) {
    return;
  }
  const auto& indexer = work.indexer;
  require_capacity(indexer.q_projection.input_codes, size.q_rank,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_projection.input_scales, size.q_rank / 32,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.weights_projection.accumulator_bits,
                   size.index_heads,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_rope.rotated_bits, kRopeWidth,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_projected_bf16, size.index_q_count,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_rotated_bf16, size.index_q_count,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_reconstructed_bf16, size.index_q_count,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_packed, size.index_q_packed,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_scales, size.index_q_scales,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.weights_projected_bf16, size.index_heads,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.weights_scaled_bf16, size.index_heads,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.k_row_bf16, size.index_head_dim,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.score_bf16, size.compressed_rows,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.selected, size.selected,
                   "compressed attention indexer workspace is too small");
}

FullIndexerWorkspace indexer_work(const CompressedAttentionWorkspace& work,
                                  const Counts& size);

void register_storage(std::span<const std::uint16_t> input,
                      const detail::CompressedAttentionHistoryView& history,
                      std::uint32_t position,
                      const CompressedAttentionParams& params,
                      const CompressedAttentionWorkspace& work,
                      std::span<std::uint16_t> hidden_out,
                      std::span<std::uint16_t> current_kv_out,
                      const detail::CompressedAttentionTrace* trace,
                      const Counts& size, detail::RangeCollector& ranges,
                      bool outputs_are_workspace, unsigned max_precision) {
  constexpr const char* kWorkspace =
      "compressed attention workspace or trace capacity is too small";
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
  ranges.add_read(params.indexer.wq_b.w_codes, kWorkspace);
  ranges.add_read(params.indexer.wq_b.scale_b, kWorkspace);
  ranges.add_read(params.indexer.weights_proj_bf16, kWorkspace);
  detail::register_attention_core_storage(
      core_counts(size), input, params.projection, params.output_projection,
      params.sink, core_workspace(work), hidden_out, current_kv_out, ranges,
      outputs_are_workspace, kWorkspace);
  ranges.add_write(work.qr_bf16, size.q_rank, kWorkspace);

  const std::size_t candidate_values =
      product(size.candidate_rows, size.head_dim);

  if (trace != nullptr) {
    ranges.add_observation(trace->qr_bf16, size.q_rank,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->projected_q_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->projected_kv_bf16, size.head_dim,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->rotated_q_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->rotated_kv_bf16, size.head_dim,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->kv_codes, size.head_dim,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->kv_scales, size.head_dim / 32,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->selected, size.selected,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->candidates_bf16, candidate_values,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->indices, size.slots,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->attention_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->inverse_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
  }

  const detail::FullIndexerHistoryView index_view{
      history.index_packed, history.index_scales, history.prefix_is_external,
      history.check_prefix_contents, history.tail_generated};
  if (size.compressed_rows == 0) {
    detail::preflight_full_indexer_view_metadata(
        input, work.qr_bf16.first(size.q_rank), position, index_view,
        params.indexer, FullIndexerWorkspace{}, {}, nullptr,
        {size.d, size.q_rank, size.index_heads, size.index_head_dim},
        max_precision, ranges, true, false);
  } else {
    detail::preflight_full_indexer_view_metadata(
        input, work.qr_bf16.first(size.q_rank), position, index_view,
        params.indexer, indexer_work(work, size),
        work.selected.first(size.selected), nullptr,
        {size.d, size.q_rank, size.index_heads, size.index_head_dim},
        max_precision, ranges, true, false);
  }
}

void check_external_index_history(
    const detail::CompressedAttentionHistoryView& history,
    const Counts& size) {
  if (!history.check_prefix_contents) {
    return;
  }
  std::array<std::uint16_t, kPrivateRowCapacity> row{};
  const std::size_t data_shape_values[1] = {size.index_packed_stride};
  const std::size_t scale_shape_values[1] = {size.index_scale_stride};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  const std::size_t rows =
      history.index_packed.prefix_rows +
      (history.index_packed.has_tail() && !history.tail_generated ? 1 : 0);
  for (std::size_t index = 0; index < rows; ++index) {
    const auto reconstructed =
        std::span<std::uint16_t>(row).first(size.index_head_dim);
    df::quant::dequantize_index_k(
        history.index_packed.row(index, size.index_packed_stride), data_shape,
        history.index_scales.row(index, size.index_scale_stride), scale_shape,
        reconstructed);
    require_finite_bf16(
        reconstructed,
        "compressed attention index history row is nonfinite");
  }
}

void check_main_scales(const detail::CompressedAttentionHistoryView& history,
                       const Counts& size) {
  if (!history.check_prefix_contents) {
    return;
  }
  const std::size_t rows =
      history.main_scales.prefix_rows +
      (history.main_scales.has_tail() && !history.tail_generated ? 1 : 0);
  for (std::size_t index = 0; index < rows; ++index) {
    const auto codes =
        history.main_scales.row(index, size.main_scale_stride);
    for (const std::uint8_t code : codes) {
      if (code == 0 || code >= kPositiveScaleLimit) {
        throw std::invalid_argument(
            "compressed attention main KV scales must be strictly positive "
            "E4M3FN");
      }
    }
  }
}

void validate_contents(std::span<const std::uint16_t> input,
                       const detail::CompressedAttentionHistoryView& history,
                       std::uint32_t position,
                       const CompressedAttentionParams& params,
                       const Counts& size, unsigned max_precision) {
  require_finite_bf16(
      input, "compressed attention requires finite input BF16");
  require_finite_bf16(
      history.swa_bf16, "compressed attention requires finite local history");
  require_finite_bf16(
      params.indexer.weights_proj_bf16,
      "compressed attention requires finite indexer weights");
  detail::validate_attention_core_contents(
      params.projection, params.output_projection, params.sink);
  df::quant::detail::validate_fp8_matrix_contents(params.indexer.wq_b);
  check_main_scales(history, size);
  check_external_index_history(history, size);

  const detail::FullIndexerHistoryView index_view{
      history.index_packed, history.index_scales, history.prefix_is_external,
      history.check_prefix_contents, history.tail_generated};
  detail::validate_full_indexer_view_contents(
      input, std::span<const std::uint16_t>{}, position, index_view,
      params.indexer, FullIndexerWorkspace{}, {},
      nullptr, {size.d, size.q_rank, size.index_heads, size.index_head_dim},
      max_precision, false);
}

FullIndexerWorkspace indexer_work(const CompressedAttentionWorkspace& work,
                                  const Counts& size) {
  const auto& indexer = work.indexer;
  return {df::quant::Fp8LinearWorkspace{
              indexer.q_projection.input_codes.first(size.q_rank),
              indexer.q_projection.input_scales.first(size.q_rank / 32)},
          df::core::Bf16GroupedLinearWorkspace{
              indexer.weights_projection.accumulator_bits.first(
                  size.index_heads)},
          df::core::RopeWorkspace{
              indexer.q_rope.rotated_bits.first(kRopeWidth)},
          indexer.q_projected_bf16.first(size.index_q_count),
          indexer.q_rotated_bf16.first(size.index_q_count),
          indexer.q_reconstructed_bf16.first(size.index_q_count),
          indexer.q_packed.first(size.index_q_packed),
          indexer.q_scales.first(size.index_q_scales),
          indexer.weights_projected_bf16.first(size.index_heads),
          indexer.weights_scaled_bf16.first(size.index_heads),
          indexer.k_row_bf16.first(size.index_head_dim),
          indexer.score_bf16.first(size.compressed_rows),
          indexer.selected.first(size.selected)};
}

void commit(std::span<const std::uint16_t> hidden,
            std::span<const std::uint16_t> current,
            std::span<const std::uint16_t> qr,
            std::span<const std::uint16_t> projected_q,
            std::span<const std::uint16_t> projected_kv,
            std::span<const std::uint16_t> rotated_q,
            std::span<const std::uint16_t> rotated_kv,
            std::span<const std::uint8_t> codes,
            std::span<const std::uint8_t> scales,
            std::span<const std::int32_t> selected,
            std::span<const std::uint16_t> candidates,
            std::span<const std::int32_t> indices,
            std::span<const std::uint16_t> attention,
            std::span<const std::uint16_t> inverse,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out,
            const detail::CompressedAttentionTrace* trace,
            const Counts& size) {
  const std::size_t candidate_values =
      product(size.candidate_rows, size.head_dim);
  std::copy_n(hidden.begin(), size.d, hidden_out.begin());
  std::copy_n(current.begin(), size.head_dim, current_kv_out.begin());
  if (trace == nullptr) {
    return;
  }
  std::copy_n(qr.begin(), size.q_rank, trace->qr_bf16.begin());
  std::copy_n(projected_q.begin(), size.q_count,
              trace->projected_q_bf16.begin());
  std::copy_n(projected_kv.begin(), size.head_dim,
              trace->projected_kv_bf16.begin());
  std::copy_n(rotated_q.begin(), size.q_count,
              trace->rotated_q_bf16.begin());
  std::copy_n(rotated_kv.begin(), size.head_dim,
              trace->rotated_kv_bf16.begin());
  std::copy_n(codes.begin(), size.head_dim, trace->kv_codes.begin());
  std::copy_n(scales.begin(), size.head_dim / 32, trace->kv_scales.begin());
  std::copy_n(selected.begin(), size.selected, trace->selected.begin());
  std::copy_n(candidates.begin(), candidate_values,
              trace->candidates_bf16.begin());
  std::copy_n(indices.begin(), size.slots, trace->indices.begin());
  std::copy_n(attention.begin(), size.q_count,
              trace->attention_bf16.begin());
  std::copy_n(inverse.begin(), size.q_count, trace->inverse_bf16.begin());
}

void preflight_metadata_impl(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const detail::CompressedAttentionHistoryView& history,
    CompressedAttentionParams params, CompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const detail::CompressedAttentionTrace* trace,
    detail::CompressedAttentionShape shape, unsigned max_precision,
    detail::RangeCollector& ranges, bool outputs_are_workspace) {
  const Counts size = counts(shape, position, max_precision);
  validate_metadata(input, history, params, size);
  require_capacity_metadata(size, work);
  register_storage(input, history, position, params, work, hidden_out,
                   current_kv_out, trace, size, ranges, outputs_are_workspace,
                   max_precision);
}

void validate_contents_impl(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const detail::CompressedAttentionHistoryView& history,
    CompressedAttentionParams params,
    detail::CompressedAttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, max_precision);
  validate_contents(input, history, position, params, size, max_precision);
}

void run_compressed_attention(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const detail::CompressedAttentionHistoryView& history,
    CompressedAttentionParams params, CompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const detail::CompressedAttentionTrace* trace,
    detail::CompressedAttentionShape shape, unsigned max_precision) {
  const detail::CompressedAttentionTrace snapshot =
      trace != nullptr ? *trace : detail::CompressedAttentionTrace{};
  const detail::CompressedAttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;
  const Counts size = counts(shape, position, max_precision);

  const auto qr = work.qr_bf16.first(size.q_rank);
  const auto projected_q = work.projected_q_bf16.first(size.q_count);
  const auto projected_kv = work.projected_kv_bf16.first(size.head_dim);
  const auto rotated_q = work.rotated_q_bf16.first(size.q_count);
  const auto rotated_kv = work.rotated_kv_bf16.first(size.head_dim);
  const auto codes = work.kv_codes.first(size.head_dim);
  const auto scales = work.kv_scales.first(size.head_dim / 32);
  const auto current = work.current_kv_bf16.first(size.head_dim);
  const auto selected = work.selected.first(size.selected);
  const auto candidates =
      work.candidates_bf16.first(product(size.candidate_rows, size.head_dim));
  const auto indices = work.indices.first(size.slots);
  const auto attention = work.attention_bf16.first(size.q_count);
  const auto inverse = work.inverse_bf16.first(size.q_count);
  const auto hidden = work.hidden_bf16.first(size.d);
  const detail::AttentionCoreCounts core = core_counts(size);
  const detail::AttentionCoreWorkspace workspace = core_workspace(work);

  detail::run_projection_stage(input, position, params.projection, workspace,
                               qr, core, max_precision);

  if (size.compressed_rows != 0) {
    const detail::FullIndexerHistoryView index_view{
        history.index_packed, history.index_scales,
        history.prefix_is_external, history.check_prefix_contents,
        history.tail_generated};
    df::attn::detail::run_full_indexer_view(
        input, qr, position, index_view, params.indexer,
        indexer_work(work, size), selected, nullptr,
        {size.d, size.q_rank, size.index_heads, size.index_head_dim},
        max_precision);
  }

  detail::run_consume_stage(
      core, rotated_q, history.swa_bf16, history.main_packed,
      history.main_scales, history.tail_generated, selected, position,
      params.sink, params.output_projection, workspace, hidden,
      max_precision);

  commit(hidden, current, qr, projected_q, projected_kv, rotated_q, rotated_kv,
         codes, scales, selected, candidates, indices, attention, inverse,
         hidden_out, current_kv_out, observation, size);
}

void evaluate(std::span<const std::uint16_t> input, std::uint32_t position,
              CompressedAttentionHistory history,
              CompressedAttentionParams params,
              CompressedAttentionWorkspace work,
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
      true,
      false};
  detail::RangeCollector ranges;
  preflight_metadata_impl(input, position, view, params, work, hidden_out,
                          current_kv_out, trace, shape, max_precision, ranges,
                          false);
  validate_contents_impl(input, position, view, params, shape, max_precision);
  run_compressed_attention(input, position, view, params, work, hidden_out,
                           current_kv_out, trace, shape, max_precision);
}

}  // namespace

namespace detail {

void check_compressed_attention_range(std::uintptr_t begin, std::size_t count,
                                      std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument(
        "compressed attention element size must be positive");
  }
  const std::size_t bytes = product(count, element_bytes);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument(
        "compressed attention address range overflows uintptr_t");
  }
}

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

void preflight_compressed_attention_view_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  preflight_metadata_impl(input_bf16, position, history, params, work,
                          hidden_out, current_kv_out, trace, shape,
                          max_precision, ranges, outputs_are_workspace);
}

void validate_compressed_attention_view_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  (void)work;
  (void)hidden_out;
  (void)current_kv_out;
  (void)trace;
  validate_contents_impl(input_bf16, position, history, params, shape,
                         max_precision);
}

void preflight_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  preflight_metadata_impl(input_bf16, position, history, params, work,
                          hidden_out, current_kv_out, trace, shape,
                          max_precision, ranges, outputs_are_workspace);
  validate_contents_impl(input_bf16, position, history, params, shape,
                         max_precision);
}

void run_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  run_compressed_attention(input_bf16, position, history, params, work,
                           hidden_out, current_kv_out, trace, shape,
                           max_precision);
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
