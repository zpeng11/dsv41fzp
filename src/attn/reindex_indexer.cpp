#include "df/attn/reindex_indexer.h"

#include "full_indexer_detail.h"
#include "reindex_indexer_detail.h"

#include "df/quant/dequant.h"
#include "../quant/fp8_linear_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace df::attn {
namespace {

using Dims = detail::ReindexIndexerShape;
using detail::RangeCollector;
using detail::ReindexIndexerTrace;

constexpr std::size_t kGroup = 32;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr std::size_t kTopk = kFullIndexerTopk;
constexpr std::size_t kBlockSize = kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = kCandidateTopkBlocks;
constexpr unsigned kMaximumPrecision = 12288;

struct Counts {
  std::size_t dim, q_rank, heads, index_head_dim;
  std::size_t q_count, weight_count;
  std::size_t packed_stride, scale_stride;
  std::size_t q_packed_count, q_scale_count;
  std::size_t rows;
  std::size_t block_count, pool_blocks, latest, pool_slots, emitted;
  std::size_t history_packed, history_scales;
};

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("reindex indexer count overflows size_t");
  }
  return left * right;
}

Counts counts(Dims shape, std::uint32_t position) {
  if (shape.dim == 0 || shape.q_rank == 0 || shape.heads == 0 ||
      shape.index_head_dim == 0) {
    throw std::invalid_argument("reindex indexer shape must be positive");
  }
  if (shape.dim % kGroup != 0 || shape.q_rank % kGroup != 0) {
    throw std::invalid_argument(
        "reindex indexer dim and q_rank must be multiples of 32");
  }
  if (shape.index_head_dim < df::core::kRopeDim ||
      shape.index_head_dim % kGroup != 0) {
    throw std::invalid_argument(
        "reindex indexer index head dim is outside the component domain");
  }
  if (shape.index_head_dim > kPrivateRowCapacity) {
    throw std::overflow_error(
        "reindex indexer private row capacity is insufficient");
  }
  if (position >= kFullIndexerContext) {
    throw std::invalid_argument(
        "reindex indexer position is outside the model context");
  }

  Counts size{};
  size.dim = shape.dim;
  size.q_rank = shape.q_rank;
  size.heads = shape.heads;
  size.index_head_dim = shape.index_head_dim;
  size.q_count = checked_product(shape.heads, shape.index_head_dim);
  size.weight_count = checked_product(shape.heads, shape.dim);
  size.packed_stride = shape.index_head_dim / 2;
  size.scale_stride = shape.index_head_dim / kGroup;
  size.q_packed_count = checked_product(shape.heads, size.packed_stride);
  size.q_scale_count = checked_product(shape.heads, size.scale_stride);
  size.rows = static_cast<std::size_t>(position) + 1;
  size.block_count = size.rows / kBlockSize + (size.rows % kBlockSize != 0);
  size.pool_blocks = std::min(kTopkBlocks, size.block_count);
  size.latest = (size.rows - 1) / kBlockSize;
  size.pool_slots = (size.pool_blocks - 1) * kBlockSize +
                    (size.rows - size.latest * kBlockSize);
  size.emitted = std::min(kTopk, size.rows);
  if (size.pool_slots > kTopkBlocks * kBlockSize) {
    throw std::invalid_argument(
        "reindex indexer pool exceeds the model pool limit");
  }
  if (size.pool_slots < size.emitted) {
    throw std::invalid_argument(
        "reindex indexer pool cannot cover the required selection");
  }
  size.history_packed = checked_product(size.rows, size.packed_stride);
  size.history_scales = checked_product(size.rows, size.scale_stride);
  (void)checked_product(size.q_count, sizeof(std::uint16_t));
  (void)checked_product(size.weight_count, sizeof(std::uint16_t));
  (void)checked_product(size.rows, sizeof(std::uint16_t));
  (void)checked_product(size.rows, sizeof(std::int32_t));
  return size;
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t value : values) {
    if (!finite_bf16(value)) {
      throw std::invalid_argument(message);
    }
  }
}

template <class T>
void check_descriptor(std::span<T> values) {
  (void)detail::checked_byte_range(
      values, "reindex indexer storage range is invalid");
}

void metadata(std::span<const std::uint16_t> x,
              std::span<const std::uint16_t> qr,
              FullIndexerHistory history, CandidatePool pool,
              const FullIndexerParams& params,
              const ReindexIndexerWorkspace& work,
              std::span<std::int32_t> selected_out,
              const ReindexIndexerTrace* trace, const Counts& size,
              RangeCollector& ranges, bool output_as_workspace,
              bool qr_generated) {
  df::quant::detail::validate_fp8_matrix(params.wq_b);
  check_descriptor(x);
  check_descriptor(qr);
  check_descriptor(params.weights_proj_bf16);
  check_descriptor(history.packed);
  check_descriptor(history.scales);
  check_descriptor(pool.blocks);
  check_descriptor(work.q_projection.input_codes);
  check_descriptor(work.q_projection.input_scales);
  check_descriptor(work.weights_projection.accumulator_bits);
  check_descriptor(work.q_rope.rotated_bits);
  check_descriptor(work.q_projected_bf16);
  check_descriptor(work.q_rotated_bf16);
  check_descriptor(work.q_reconstructed_bf16);
  check_descriptor(work.q_packed);
  check_descriptor(work.q_scales);
  check_descriptor(work.weights_projected_bf16);
  check_descriptor(work.weights_scaled_bf16);
  check_descriptor(work.k_row_bf16);
  check_descriptor(work.pool_score_bf16);
  check_descriptor(work.pool_slots);
  check_descriptor(work.selected);
  check_descriptor(selected_out);
  if (trace != nullptr) {
    check_descriptor(trace->q_projected_bf16);
    check_descriptor(trace->q_rotated_bf16);
    check_descriptor(trace->q_packed);
    check_descriptor(trace->q_scales);
    check_descriptor(trace->weights_projected_bf16);
    check_descriptor(trace->weights_scaled_bf16);
    check_descriptor(trace->pool_slots);
    check_descriptor(trace->pool_score_bf16);
  }

  if (x.size() != size.dim || qr.size() != size.q_rank ||
      params.weights_proj_bf16.size() != size.weight_count ||
      params.wq_b.n != size.q_count || params.wq_b.k != size.q_rank) {
    throw std::invalid_argument(
        "reindex indexer parameter lengths do not match shape");
  }
  if (pool.position != static_cast<std::uint32_t>(size.rows - 1) ||
      pool.visible_rows != size.rows ||
      pool.blocks.size() != size.pool_blocks) {
    throw std::invalid_argument(
        "reindex indexer pool metadata does not match the current history");
  }
  if (history.packed.size() != size.history_packed ||
      history.scales.size() != size.history_scales) {
    throw std::invalid_argument(
        "reindex indexer history lengths do not match shape");
  }

  if (work.q_projection.input_codes.size() < size.q_rank ||
      work.q_projection.input_scales.size() < size.q_rank / kGroup ||
      work.weights_projection.accumulator_bits.size() < size.heads ||
      work.q_rope.rotated_bits.size() < df::core::kRopeDim ||
      work.q_projected_bf16.size() < size.q_count ||
      work.q_rotated_bf16.size() < size.q_count ||
      work.q_reconstructed_bf16.size() < size.q_count ||
      work.q_packed.size() < size.q_packed_count ||
      work.q_scales.size() < size.q_scale_count ||
      work.weights_projected_bf16.size() < size.heads ||
      work.weights_scaled_bf16.size() < size.heads ||
      work.k_row_bf16.size() < size.index_head_dim ||
      work.pool_score_bf16.size() < size.pool_slots ||
      work.pool_slots.size() < size.pool_slots ||
      work.selected.size() < size.emitted) {
    throw std::invalid_argument(
        "reindex indexer workspace capacity is too small");
  }
  if (selected_out.size() < size.emitted) {
    throw std::invalid_argument(
        "reindex indexer output capacity is too small");
  }
  if (trace != nullptr &&
      (trace->q_projected_bf16.size() < size.q_count ||
       trace->q_rotated_bf16.size() < size.q_count ||
       trace->q_packed.size() < size.q_packed_count ||
       trace->q_scales.size() < size.q_scale_count ||
       trace->weights_projected_bf16.size() < size.heads ||
       trace->weights_scaled_bf16.size() < size.heads ||
       trace->pool_slots.size() < size.pool_slots ||
       trace->pool_score_bf16.size() < size.pool_slots)) {
    throw std::invalid_argument(
        "reindex indexer trace capacity is too small");
  }

  constexpr const char* kOverlap = "reindex indexer storage ranges overlap";
  ranges.add_read(x, kOverlap);
  if (!qr_generated) {
    ranges.add_read(qr, kOverlap);
  }
  ranges.add_read(params.weights_proj_bf16, kOverlap);
  ranges.add_read(params.wq_b.w_codes, kOverlap);
  ranges.add_read(params.wq_b.scale_b, kOverlap);
  ranges.add_read(history.packed, kOverlap);
  ranges.add_read(history.scales, kOverlap);
  ranges.add_read(pool.blocks, kOverlap);

  ranges.add_write(work.q_projection.input_codes, size.q_rank, kOverlap);
  ranges.add_write(work.q_projection.input_scales, size.q_rank / kGroup,
                   kOverlap);
  ranges.add_write(work.weights_projection.accumulator_bits, size.heads,
                   kOverlap);
  ranges.add_write(work.q_rope.rotated_bits, df::core::kRopeDim, kOverlap);
  ranges.add_write(work.q_projected_bf16, size.q_count, kOverlap);
  ranges.add_write(work.q_rotated_bf16, size.q_count, kOverlap);
  ranges.add_write(work.q_reconstructed_bf16, size.q_count, kOverlap);
  ranges.add_write(work.q_packed, size.q_packed_count, kOverlap);
  ranges.add_write(work.q_scales, size.q_scale_count, kOverlap);
  ranges.add_write(work.weights_projected_bf16, size.heads, kOverlap);
  ranges.add_write(work.weights_scaled_bf16, size.heads, kOverlap);
  ranges.add_write(work.k_row_bf16, size.index_head_dim, kOverlap);
  ranges.add_write(work.pool_score_bf16, size.pool_slots, kOverlap);
  ranges.add_write(work.pool_slots, size.pool_slots, kOverlap);
  ranges.add_write(work.selected, size.emitted, kOverlap);
  ranges.add_output(selected_out, size.emitted, output_as_workspace,
                    kOverlap);
  if (trace != nullptr) {
    ranges.add_observation(trace->q_projected_bf16, size.q_count, kOverlap);
    ranges.add_observation(trace->q_rotated_bf16, size.q_count, kOverlap);
    ranges.add_observation(trace->q_packed, size.q_packed_count, kOverlap);
    ranges.add_observation(trace->q_scales, size.q_scale_count, kOverlap);
    ranges.add_observation(trace->weights_projected_bf16, size.heads,
                          kOverlap);
    ranges.add_observation(trace->weights_scaled_bf16, size.heads, kOverlap);
    ranges.add_observation(trace->pool_slots, size.pool_slots, kOverlap);
    ranges.add_observation(trace->pool_score_bf16, size.pool_slots, kOverlap);
  }
}

void contents(std::span<const std::uint16_t> x,
              std::span<const std::uint16_t> qr,
              FullIndexerHistory history, CandidatePool pool,
              const FullIndexerParams& params, const Counts& size,
              bool qr_generated) {
  std::int32_t previous = -1;
  for (std::size_t index = 0; index < size.pool_blocks; ++index) {
    const std::int32_t block = pool.blocks[index];
    if (block < 0 || static_cast<std::size_t>(block) >= size.block_count) {
      throw std::invalid_argument(
          "reindex indexer pool block is outside the visible range");
    }
    if (block <= previous) {
      throw std::invalid_argument(
          "reindex indexer pool blocks must be strictly ascending");
    }
    if (index + 1 == size.pool_blocks &&
        block != static_cast<std::int32_t>(size.latest)) {
      throw std::invalid_argument(
          "reindex indexer pool must end with the latest block");
    }
    previous = block;
  }

  require_finite_bf16(x, "reindex indexer x is nonfinite");
  if (qr_generated) {
    df::quant::detail::validate_fp8_matrix_contents(params.wq_b);
  } else {
    df::quant::detail::validate_fp8_linear_contents(qr, params.wq_b);
  }
  require_finite_bf16(params.weights_proj_bf16,
                      "reindex indexer weights are nonfinite");

  std::array<std::uint16_t, kPrivateRowCapacity> row{};
  const std::size_t data_shape_values[1] = {size.packed_stride};
  const std::size_t scale_shape_values[1] = {size.scale_stride};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  for (std::size_t index = 0; index < size.pool_blocks; ++index) {
    const std::size_t begin =
        static_cast<std::size_t>(pool.blocks[index]) * kBlockSize;
    const std::size_t end = std::min(begin + kBlockSize, size.rows);
    for (std::size_t slot = begin; slot < end; ++slot) {
      const auto row_out =
          std::span<std::uint16_t>(row).first(size.index_head_dim);
      df::quant::dequantize_index_k(
          history.packed.subspan(slot * size.packed_stride,
                                 size.packed_stride),
          data_shape,
          history.scales.subspan(slot * size.scale_stride,
                                 size.scale_stride),
          scale_shape, row_out);
      require_finite_bf16(row_out,
                          "reindex indexer history row is nonfinite");
    }
  }
}

std::size_t run_reindex_core(std::span<const std::uint16_t> x,
                             std::span<const std::uint16_t> qr,
                             std::uint32_t position,
                             FullIndexerHistory history, CandidatePool pool,
                             FullIndexerParams params,
                             ReindexIndexerWorkspace work,
                             Dims shape,
                             unsigned max_precision, const Counts& size) {
  const std::size_t expanded = detail::expand_reindex_pool(
      pool.blocks, size.rows, work.pool_slots.first(size.pool_slots));
  if (expanded != size.pool_slots) {
    throw std::invalid_argument(
        "reindex indexer pool expansion does not match its structure");
  }

  FullIndexerWorkspace query_work{};
  query_work.q_projection = work.q_projection;
  query_work.weights_projection = work.weights_projection;
  query_work.q_rope = work.q_rope;
  query_work.q_projected_bf16 = work.q_projected_bf16;
  query_work.q_rotated_bf16 = work.q_rotated_bf16;
  query_work.q_reconstructed_bf16 = work.q_reconstructed_bf16;
  query_work.q_packed = work.q_packed;
  query_work.q_scales = work.q_scales;
  query_work.weights_projected_bf16 = work.weights_projected_bf16;
  query_work.weights_scaled_bf16 = work.weights_scaled_bf16;
  query_work.k_row_bf16 = work.k_row_bf16;
  detail::run_full_query_weights(x, qr, position, params, query_work, shape,
                                 max_precision);

  const auto reconstructed =
      work.q_reconstructed_bf16.first(size.q_count);
  const auto weights_scaled =
      work.weights_scaled_bf16.first(size.heads);
  const auto k_row = work.k_row_bf16.first(size.index_head_dim);
  const auto slots = work.pool_slots.first(size.pool_slots);
  const auto scores = work.pool_score_bf16.first(size.pool_slots);
  const std::size_t data_shape_values[1] = {size.packed_stride};
  const std::size_t scale_shape_values[1] = {size.scale_stride};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  for (std::size_t index = 0; index < size.pool_slots; ++index) {
    const std::size_t lookup = static_cast<std::size_t>(slots[index]);
    df::quant::dequantize_index_k(
        history.packed.subspan(lookup * size.packed_stride,
                               size.packed_stride),
        data_shape,
        history.scales.subspan(lookup * size.scale_stride,
                               size.scale_stride),
        scale_shape, k_row);
    require_finite_bf16(k_row,
                        "reindex indexer history row is nonfinite");
    scores[index] = detail::score_full_indexer_row(
        reconstructed, k_row, weights_scaled, size.heads,
        size.index_head_dim);
  }

  return detail::select_reindex_pool(scores, slots,
                                     work.selected.first(size.emitted));
}

std::span<const std::int32_t> commit_reindex(
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    const ReindexIndexerTrace* observation, const Counts& size,
    std::size_t emitted) {
  std::copy(work.selected.begin(),
            work.selected.begin() + static_cast<std::ptrdiff_t>(emitted),
            selected_out.begin());
  if (observation != nullptr) {
    const auto projected = work.q_projected_bf16.first(size.q_count);
    const auto rotated = work.q_rotated_bf16.first(size.q_count);
    const auto packed = work.q_packed.first(size.q_packed_count);
    const auto scales = work.q_scales.first(size.q_scale_count);
    const auto weights_projected =
        work.weights_projected_bf16.first(size.heads);
    const auto weights_scaled =
        work.weights_scaled_bf16.first(size.heads);
    const auto slots = work.pool_slots.first(size.pool_slots);
    const auto scores = work.pool_score_bf16.first(size.pool_slots);
    std::copy(projected.begin(), projected.end(),
              observation->q_projected_bf16.begin());
    std::copy(rotated.begin(), rotated.end(),
              observation->q_rotated_bf16.begin());
    std::copy(packed.begin(), packed.end(),
              observation->q_packed.begin());
    std::copy(scales.begin(), scales.end(),
              observation->q_scales.begin());
    std::copy(weights_projected.begin(), weights_projected.end(),
              observation->weights_projected_bf16.begin());
    std::copy(weights_scaled.begin(), weights_scaled.end(),
              observation->weights_scaled_bf16.begin());
    std::copy(slots.begin(), slots.end(),
              observation->pool_slots.begin());
    std::copy(scores.begin(), scores.end(),
              observation->pool_score_bf16.begin());
  }
  return selected_out.first(emitted);
}

std::span<const std::int32_t> evaluate(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    const ReindexIndexerTrace* trace, Dims shape,
    unsigned max_precision) {
  const ReindexIndexerTrace trace_snapshot =
      trace != nullptr ? *trace : ReindexIndexerTrace{};
  const ReindexIndexerTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "reindex indexer certification budget is outside [1,12288]");
  }
  const Counts size = counts(shape, position);
  RangeCollector ranges;
  metadata(x_bf16, qr_bf16, history, pool, params, work, selected_out,
           observation, size, ranges, false, false);
  contents(x_bf16, qr_bf16, history, pool, params, size, false);
  const std::size_t emitted =
      run_reindex_core(x_bf16, qr_bf16, position, history, pool, params, work,
                       shape, max_precision, size);
  return commit_reindex(work, selected_out, observation, size, emitted);
}

}  // namespace

namespace detail {

std::span<const std::int32_t> evaluate_reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    const ReindexIndexerTrace* trace, Dims shape,
    unsigned max_precision) {
  return evaluate(x_bf16, qr_bf16, position, history, pool, params, work,
                  selected_out, trace, shape, max_precision);
}

std::span<const std::int32_t> trace_reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    ReindexIndexerTrace trace, Dims shape,
    unsigned max_precision) {
  return evaluate(x_bf16, qr_bf16, position, history, pool, params, work,
                  selected_out, &trace, shape, max_precision);
}

std::size_t run_reindex_indexer_core_rows(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, ReindexIndexerShape shape,
    unsigned max_precision) {
  const Counts size = counts(shape, position);
  return run_reindex_core(x_bf16, qr_bf16, position, history, pool, params,
                          work, shape, max_precision, size);
}

void preflight_reindex_indexer_rows_metadata(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out,
    const ReindexIndexerTrace* trace, ReindexIndexerShape shape,
    unsigned max_precision, RangeCollector& ranges, bool output_as_workspace,
    bool qr_generated) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "reindex indexer certification budget is outside [1,12288]");
  }
  const Counts size = counts(shape, position);
  metadata(x_bf16, qr_bf16, history, pool, params, work, selected_out, trace,
           size, ranges, output_as_workspace, qr_generated);
}

void validate_reindex_indexer_rows_contents(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerShape shape, bool qr_generated) {
  const Counts size = counts(shape, position);
  contents(x_bf16, qr_bf16, history, pool, params, size, qr_generated);
}

std::size_t select_reindex_pool(std::span<const std::uint16_t> scores,
                                std::span<const std::int32_t> slots,
                                std::span<std::int32_t> selected) {
  if (scores.empty()) {
    throw std::invalid_argument(
        "reindex indexer pool scores must not be empty");
  }
  if (scores.size() != slots.size()) {
    throw std::invalid_argument(
        "reindex indexer scores and global slots must have equal length");
  }
  const std::size_t emitted = std::min(kTopk, scores.size());
  if (selected.size() < emitted) {
    throw std::invalid_argument(
        "reindex indexer selection capacity is too small");
  }
  constexpr const char* kOverlap = "reindex indexer selection ranges overlap";
  const auto selected_range = checked_byte_range(selected, kOverlap);
  const auto scores_range = checked_byte_range(scores, kOverlap);
  const auto slots_range = checked_byte_range(slots, kOverlap);
  if (overlaps(selected_range, scores_range) ||
      overlaps(selected_range, slots_range)) {
    throw std::invalid_argument(kOverlap);
  }
  for (const std::uint16_t score : scores) {
    if (!finite_bf16(score)) {
      throw std::invalid_argument(
          "reindex indexer pool score is nonfinite");
    }
  }
  std::int32_t previous = -1;
  for (const std::int32_t slot : slots) {
    if (slot < 0) {
      throw std::invalid_argument(
          "reindex indexer global slot must be nonnegative");
    }
    if (slot <= previous) {
      throw std::invalid_argument(
          "reindex indexer global slots must be strictly ascending");
    }
    previous = slot;
  }
  select_topk(scores, selected.first(emitted));
  for (std::size_t index = 0; index < emitted; ++index) {
    selected[index] = slots[static_cast<std::size_t>(selected[index])];
  }
  return emitted;
}

std::size_t expand_reindex_pool(std::span<const std::int32_t> blocks,
                                std::size_t visible_rows,
                                std::span<std::int32_t> slots) {
  if (visible_rows == 0) {
    throw std::invalid_argument(
        "reindex indexer pool visible rows must be nonzero");
  }
  const std::size_t block_count =
      visible_rows / kBlockSize + (visible_rows % kBlockSize != 0);
  std::size_t total = 0;
  std::int32_t previous = -1;
  for (const std::int32_t block : blocks) {
    if (block < 0 || static_cast<std::size_t>(block) >= block_count) {
      throw std::invalid_argument(
          "reindex indexer pool block is outside the visible range");
    }
    if (block <= previous) {
      throw std::invalid_argument(
          "reindex indexer pool blocks must be strictly ascending");
    }
    previous = block;
    const std::size_t begin = static_cast<std::size_t>(block) * kBlockSize;
    const std::size_t end = std::min(begin + kBlockSize, visible_rows);
    const std::size_t width = end - begin;
    if (total > std::numeric_limits<std::size_t>::max() - width) {
      throw std::invalid_argument(
          "reindex indexer pool expansion count overflows size_t");
    }
    total += width;
  }
  if (slots.size() < total) {
    throw std::invalid_argument(
        "reindex indexer pool slot capacity is too small");
  }
  std::size_t count = 0;
  for (const std::int32_t block : blocks) {
    const std::size_t begin = static_cast<std::size_t>(block) * kBlockSize;
    const std::size_t end = std::min(begin + kBlockSize, visible_rows);
    for (std::size_t slot = begin; slot < end; ++slot) {
      slots[count++] = static_cast<std::int32_t>(slot);
    }
  }
  return count;
}

}  // namespace detail

std::span<const std::int32_t> reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out) {
  return detail::evaluate_reindex_indexer(
      x_bf16, qr_bf16, position, history, pool, params, work, selected_out);
}

}  // namespace df::attn
