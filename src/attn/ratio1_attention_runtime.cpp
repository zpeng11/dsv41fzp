#include "df/attn/ratio1_attention_runtime.h"

#include "../quant/fp8_linear_detail.h"
#include "attn_preflight.h"
#include "compressed_attention_core.h"
#include "df/quant/dequant.h"
#include "ratio1_attention_runtime_detail.h"
#include "ratio1_kv_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

// P0061 single-step transaction. Component metadata and storage are checked
// together, then all external contents, then the shared numerical cores. State
// and formal publications remain untouched until the no-fail commit.
namespace df::attn {
namespace {

using detail::ByteRange;
using detail::RangeCollector;
using detail::Ratio1AttentionShape;
using detail::Ratio1AttentionRuntimeTrace;
using detail::Ratio1KvShape;
using detail::run_ratio1_kv;

constexpr const char* kOverlap = "ratio1 runtime storage ranges overlap";
constexpr const char* kCapacity = "ratio1 runtime capacity is too small";
constexpr const char* kCount = "ratio1 runtime count overflows size_t";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(left, right, kCount);
}

template <class T>
void require_capacity(std::span<T> values, std::size_t count) {
  (void)detail::checked_byte_range(values, kCapacity);
  if (values.size() < count) {
    throw std::invalid_argument(kCapacity);
  }
}

struct Counts {
  std::size_t old_rows, rows, local, next_local;
  std::size_t main_packed, main_scales, index_packed, index_scales;
  std::size_t selected, pool;
};

Counts counts(Ratio1AttentionShape shape, std::uint32_t position) {
  Counts size{};
  size.old_rows = position;
  size.rows = static_cast<std::size_t>(position) + 1;
  size.local = std::min<std::size_t>(position, kRatio1AttentionWindow - 1);
  size.next_local = std::min(size.rows, kRatio1AttentionWindow - 1);
  size.main_packed = shape.head_dim / 2;
  size.main_scales = shape.head_dim / 16;
  size.index_packed = shape.index_head_dim / 2;
  size.index_scales = shape.index_head_dim / 32;
  size.selected = std::min(size.rows, kRatio1AttentionTopk);
  const std::size_t blocks = size.rows / kCandidateBlockSize +
                            (size.rows % kCandidateBlockSize != 0);
  size.pool = std::min(blocks, kCandidateTopkBlocks);
  return size;
}

void capacities(const Ratio1AttentionRuntimeState& state,
                const Ratio1AttentionRuntimeWorkspace& work,
                Ratio1AttentionBuffers out,
                const Ratio1AttentionRuntimeTrace* trace,
                Ratio1AttentionShape shape, const Counts& size) {
  require_capacity(state.compressed.main_packed, product(size.rows, size.main_packed));
  require_capacity(state.compressed.main_scales, product(size.rows, size.main_scales));
  require_capacity(state.compressed.index_packed, product(size.rows, size.index_packed));
  require_capacity(state.compressed.index_scales, product(size.rows, size.index_scales));
  require_capacity(state.swa_bf16, product(size.next_local, shape.head_dim));
  require_capacity(work.new_rows.main_packed, size.main_packed);
  require_capacity(work.new_rows.main_scales, size.main_scales);
  require_capacity(work.new_rows.index_packed, size.index_packed);
  require_capacity(work.new_rows.index_scales, size.index_scales);
  for (const Ratio1AttentionBuffers buffers : {work.staged, out}) {
    require_capacity(buffers.hidden_bf16, shape.d);
    require_capacity(buffers.current_kv_bf16, shape.head_dim);
    require_capacity(buffers.selected, size.selected);
    require_capacity(buffers.candidate_blocks, size.pool);
  }
  if (trace != nullptr) {
    require_capacity(trace->qr_bf16, shape.q_rank);
  }
}

Ratio1KvRows row_buffers(const Ratio1AttentionRuntimeWorkspace& work,
                        const Counts& size) {
  return {work.new_rows.main_packed.first(size.main_packed),
          work.new_rows.main_scales.first(size.main_scales),
          work.new_rows.index_packed.first(size.index_packed),
          work.new_rows.index_scales.first(size.index_scales)};
}

Ratio1AttentionBuffers staged_buffers(
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    const Counts& size) {
  return {work.staged.hidden_bf16.first(shape.d),
          work.staged.current_kv_bf16.first(shape.head_dim),
          work.staged.selected.first(size.selected),
          work.staged.candidate_blocks.first(size.pool)};
}

detail::CompressedAttentionHistoryView history_view(
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    const Counts& size) {
  detail::CompressedAttentionHistoryView history{};
  history.swa_bf16 = state.swa_bf16.first(product(size.local, shape.head_dim));
  history.main_packed = {
      state.compressed.main_packed.first(product(size.old_rows, size.main_packed)),
      work.new_rows.main_packed.first(size.main_packed), size.old_rows};
  history.main_scales = {
      state.compressed.main_scales.first(product(size.old_rows, size.main_scales)),
      work.new_rows.main_scales.first(size.main_scales), size.old_rows};
  history.index_packed = {
      state.compressed.index_packed.first(product(size.old_rows, size.index_packed)),
      work.new_rows.index_packed.first(size.index_packed), size.old_rows};
  history.index_scales = {
      state.compressed.index_scales.first(product(size.old_rows, size.index_scales)),
      work.new_rows.index_scales.first(size.index_scales), size.old_rows};
  history.prefix_is_external = false;
  history.check_prefix_contents = true;
  history.tail_generated = true;
  return history;
}

detail::CompressedAttentionHistoryView prefix_history_view(
    const Ratio1AttentionRuntimeState& state, Ratio1AttentionShape shape,
    const Counts& size) {
  detail::CompressedAttentionHistoryView history{};
  history.swa_bf16 = state.swa_bf16.first(product(size.local, shape.head_dim));
  history.main_packed = {
      state.compressed.main_packed.first(product(size.old_rows, size.main_packed)),
      {}, size.old_rows};
  history.main_scales = {
      state.compressed.main_scales.first(product(size.old_rows, size.main_scales)),
      {}, size.old_rows};
  history.index_packed = {
      state.compressed.index_packed.first(product(size.old_rows, size.index_packed)),
      {}, size.old_rows};
  history.index_scales = {
      state.compressed.index_scales.first(product(size.old_rows, size.index_scales)),
      {}, size.old_rows};
  history.prefix_is_external = true;
  history.check_prefix_contents = true;
  history.tail_generated = true;
  return history;
}

void register_external(
    std::span<const std::uint16_t> input,
    const Ratio1AttentionRuntimeParams& params,
    const std::array<ByteRange, 5>& state_ranges, RangeCollector& ranges) {
  const auto add = [&](auto values) {
    const ByteRange value = detail::checked_byte_range(values, kOverlap);
    for (const ByteRange state : state_ranges) {
      if (detail::overlaps(value, state)) {
        throw std::invalid_argument(kOverlap);
      }
    }
    ranges.add(RangeCollector::kRead, value, kOverlap);
  };
  add(input);
  add(params.kv.wkv_weight_bf16);
  add(params.kv.norm_weight_bf16);
  add(params.kv.wk_weight_bf16);
  add(params.kv.k_norm_weight_bf16);
  const auto& attention = params.attention;
  add(attention.projection.q_norm_weight);
  add(attention.projection.kv_norm_weight);
  add(attention.projection.wq_a.w_codes);
  add(attention.projection.wq_a.scale_b);
  add(attention.projection.wq_b.w_codes);
  add(attention.projection.wq_b.scale_b);
  add(attention.projection.wkv.w_codes);
  add(attention.projection.wkv.scale_b);
  add(attention.indexer.wq_b.w_codes);
  add(attention.indexer.wq_b.scale_b);
  add(attention.indexer.weights_proj_bf16);
  add(attention.output_projection.wo_a.weight_bf16);
  add(attention.output_projection.wo_b.w_codes);
  add(attention.output_projection.wo_b.scale_b);
  add(attention.sink);
}

Ratio1AttentionResult commit(
    Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionBuffers out,
    Ratio1AttentionResult staged, const Ratio1AttentionRuntimeTrace* trace,
    Ratio1AttentionShape shape, const Counts& size,
    std::uint32_t position) noexcept {
  std::copy_n(work.new_rows.main_packed.begin(), size.main_packed,
              state.compressed.main_packed.begin() + size.old_rows * size.main_packed);
  std::copy_n(work.new_rows.main_scales.begin(), size.main_scales,
              state.compressed.main_scales.begin() + size.old_rows * size.main_scales);
  std::copy_n(work.new_rows.index_packed.begin(), size.index_packed,
              state.compressed.index_packed.begin() + size.old_rows * size.index_packed);
  std::copy_n(work.new_rows.index_scales.begin(), size.index_scales,
              state.compressed.index_scales.begin() + size.old_rows * size.index_scales);
  if (size.local == kRatio1AttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + shape.head_dim,
                 (size.local - 1) * shape.head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(staged.current_kv_bf16.begin(), shape.head_dim,
              state.swa_bf16.begin() + (size.next_local - 1) * shape.head_dim);
  std::copy_n(staged.hidden_bf16.begin(), shape.d, out.hidden_bf16.begin());
  std::copy_n(staged.current_kv_bf16.begin(), shape.head_dim,
              out.current_kv_bf16.begin());
  std::copy_n(staged.selection.selected.begin(), size.selected, out.selected.begin());
  std::copy_n(staged.selection.pool.blocks.begin(), size.pool,
              out.candidate_blocks.begin());
  if (trace != nullptr) {
    std::copy_n(work.attention.qr_bf16.begin(), shape.q_rank, trace->qr_bf16.begin());
  }
  state.next_position = position + 1u;
  return {out.hidden_bf16.first(shape.d), out.current_kv_bf16.first(shape.head_dim),
          {out.selected.first(size.selected),
           {position, size.rows, out.candidate_blocks.first(size.pool)}}};
}

// P0064 composing seam helpers. The ordinary path above stays unchanged; the
// helpers below repeat only the state advance, staged evaluation and staged
// publication pieces needed to compose the sublayer without committing early.
void require_runtime_state_workspace(
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    const Counts& size) {
  require_capacity(state.compressed.main_packed,
                   product(size.rows, size.main_packed));
  require_capacity(state.compressed.main_scales,
                   product(size.rows, size.main_scales));
  require_capacity(state.compressed.index_packed,
                   product(size.rows, size.index_packed));
  require_capacity(state.compressed.index_scales,
                   product(size.rows, size.index_scales));
  require_capacity(state.swa_bf16, product(size.next_local, shape.head_dim));
  require_capacity(work.new_rows.main_packed, size.main_packed);
  require_capacity(work.new_rows.main_scales, size.main_scales);
  require_capacity(work.new_rows.index_packed, size.index_packed);
  require_capacity(work.new_rows.index_scales, size.index_scales);
  require_capacity(work.staged.hidden_bf16, shape.d);
  require_capacity(work.staged.current_kv_bf16, shape.head_dim);
  require_capacity(work.staged.selected, size.selected);
  require_capacity(work.staged.candidate_blocks, size.pool);
}

void require_published(detail::Ratio1AttentionRuntimePublished out,
                       Ratio1AttentionShape shape, const Counts& size) {
  require_capacity(out.current_kv_bf16, shape.head_dim);
  require_capacity(out.selected, size.selected);
  require_capacity(out.candidate_blocks, size.pool);
}

// The generated step input is a workspace output in the composing caller. When
// input_is_generated is set the runtime components still register their reads of
// it, so it is never registered as a write here; every other read is required
// to be disjoint from it instead.
void register_external_generated(
    std::span<const std::uint16_t> input,
    const Ratio1AttentionRuntimeParams& params,
    const std::array<ByteRange, 5>& state_ranges, RangeCollector& ranges) {
  const ByteRange input_range = detail::checked_byte_range(input, kOverlap);
  const auto add = [&](auto values, bool is_input) {
    const ByteRange value = detail::checked_byte_range(values, kOverlap);
    for (const ByteRange state : state_ranges) {
      if (detail::overlaps(value, state)) {
        throw std::invalid_argument(kOverlap);
      }
    }
    if (!is_input && detail::overlaps(value, input_range)) {
      throw std::invalid_argument(kOverlap);
    }
    if (!is_input) {
      ranges.add(RangeCollector::kRead, value, kOverlap);
    }
  };
  add(input, true);
  add(params.kv.wkv_weight_bf16, false);
  add(params.kv.norm_weight_bf16, false);
  add(params.kv.wk_weight_bf16, false);
  add(params.kv.k_norm_weight_bf16, false);
  const auto& attention = params.attention;
  add(attention.projection.q_norm_weight, false);
  add(attention.projection.kv_norm_weight, false);
  add(attention.projection.wq_a.w_codes, false);
  add(attention.projection.wq_a.scale_b, false);
  add(attention.projection.wq_b.w_codes, false);
  add(attention.projection.wq_b.scale_b, false);
  add(attention.projection.wkv.w_codes, false);
  add(attention.projection.wkv.scale_b, false);
  add(attention.indexer.wq_b.w_codes, false);
  add(attention.indexer.wq_b.scale_b, false);
  add(attention.indexer.weights_proj_bf16, false);
  add(attention.output_projection.wo_a.weight_bf16, false);
  add(attention.output_projection.wo_b.w_codes, false);
  add(attention.output_projection.wo_b.scale_b, false);
  add(attention.sink, false);
}

void register_runtime_ranges(
    const Ratio1AttentionRuntimeState& state,
    std::span<const std::uint16_t> input,
    const Ratio1AttentionRuntimeParams& params,
    const Ratio1AttentionRuntimeWorkspace& work,
    std::span<std::uint16_t> hidden_out,
    detail::Ratio1AttentionRuntimePublished out,
    const Ratio1AttentionRuntimeTrace* trace, Ratio1AttentionShape shape,
    std::uint32_t position, const Counts& size, unsigned max_precision,
    RangeCollector& ranges, bool input_is_generated) {
  ranges.add_protected(std::span<const Ratio1AttentionRuntimeState>(&state, 1),
                       kOverlap);
  const std::array<ByteRange, 5> state_ranges = {
      detail::checked_byte_range(state.compressed.main_packed, kOverlap),
      detail::checked_byte_range(state.compressed.main_scales, kOverlap),
      detail::checked_byte_range(state.compressed.index_packed, kOverlap),
      detail::checked_byte_range(state.compressed.index_scales, kOverlap),
      detail::checked_byte_range(state.swa_bf16, kOverlap)};
  for (const ByteRange value : state_ranges) {
    ranges.add(RangeCollector::kStateFull, value, kOverlap);
  }
  if (input_is_generated) {
    register_external_generated(input, params, state_ranges, ranges);
  } else {
    register_external(input, params, state_ranges, ranges);
  }
  if (!hidden_out.empty()) {
    ranges.add_strict_output(hidden_out, kOverlap);
  }
  ranges.add_strict_output(out.current_kv_bf16, kOverlap);
  ranges.add_strict_output(out.selected, kOverlap);
  ranges.add_strict_output(out.candidate_blocks, kOverlap);
  if (trace != nullptr) {
    ranges.add_strict_observation(trace->qr_bf16, kOverlap);
  }
  const Ratio1KvShape kv_shape{shape.d, shape.head_dim, shape.index_head_dim};
  const Ratio1KvRows new_rows = row_buffers(work, size);
  const Ratio1AttentionBuffers staged = staged_buffers(work, shape, size);
  const detail::CompressedAttentionHistoryView history =
      history_view(state, work, shape, size);
  preflight_ratio1_kv_metadata(input, position, params.kv, work.kv, new_rows,
                               nullptr, kv_shape, max_precision, ranges, true);
  preflight_ratio1_attention_view_metadata(
      input, position, history, params.attention, work.attention, staged,
      nullptr, shape, max_precision, ranges, true);
  if (staged.hidden_bf16.data() == work.attention.hidden_bf16.data() ||
      staged.current_kv_bf16.data() == work.attention.current_kv_bf16.data()) {
    throw std::invalid_argument(kOverlap);
  }
}

Ratio1AttentionResult run_uncommitted(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    const Counts& size, unsigned max_precision) {
  const Ratio1KvShape kv_shape{shape.d, shape.head_dim, shape.index_head_dim};
  const Ratio1KvRows new_rows = row_buffers(work, size);
  const Ratio1AttentionBuffers staged = staged_buffers(work, shape, size);
  const detail::CompressedAttentionHistoryView history =
      history_view(state, work, shape, size);
  (void)run_ratio1_kv(input, position, params.kv, work.kv, new_rows, nullptr,
                      kv_shape, max_precision);
  return run_ratio1_attention_view(input, position, history, params.attention,
                                   work.attention, staged, nullptr, shape,
                                   max_precision);
}

void commit_state(Ratio1AttentionRuntimeState& state,
                  const Ratio1AttentionRuntimeWorkspace& work,
                  Ratio1AttentionShape shape, const Counts& size,
                  std::uint32_t position) noexcept {
  std::copy_n(work.new_rows.main_packed.begin(), size.main_packed,
              state.compressed.main_packed.begin() +
                  size.old_rows * size.main_packed);
  std::copy_n(work.new_rows.main_scales.begin(), size.main_scales,
              state.compressed.main_scales.begin() +
                  size.old_rows * size.main_scales);
  std::copy_n(work.new_rows.index_packed.begin(), size.index_packed,
              state.compressed.index_packed.begin() +
                  size.old_rows * size.index_packed);
  std::copy_n(work.new_rows.index_scales.begin(), size.index_scales,
              state.compressed.index_scales.begin() +
                  size.old_rows * size.index_scales);
  if (size.local == kRatio1AttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + shape.head_dim,
                 (size.local - 1) * shape.head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(work.staged.current_kv_bf16.begin(), shape.head_dim,
              state.swa_bf16.begin() +
                  (size.next_local - 1) * shape.head_dim);
  state.next_position = position + 1u;
}

CandidateIndexerOutput copy_selection(
    const Ratio1AttentionRuntimeWorkspace& work,
    std::span<std::int32_t> selected_out, std::span<std::int32_t> blocks_out,
    const Counts& size, std::uint32_t position) noexcept {
  std::copy_n(work.staged.selected.begin(), size.selected,
              selected_out.begin());
  std::copy_n(work.staged.candidate_blocks.begin(), size.pool,
              blocks_out.begin());
  return {selected_out.first(size.selected),
          {position, size.rows, blocks_out.first(size.pool)}};
}

// Reconstructs every committed index row from the state prefix. The generated
// step input does not exist yet, so only the stored rows are inspected.
void check_committed_index_history(
    const detail::CompressedAttentionHistoryView& history,
    Ratio1AttentionShape shape, const Counts& size) {
  if (shape.index_head_dim > kRatio1AttentionIndexHeadDim) {
    throw std::invalid_argument(
        "ratio1 runtime index head dimension exceeds the private row capacity");
  }
  std::array<std::uint16_t, kRatio1AttentionIndexHeadDim> row{};
  const std::size_t data_shape_values[1] = {size.index_packed};
  const std::size_t scale_shape_values[1] = {size.index_scales};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  for (std::size_t index = 0; index < history.index_packed.prefix_rows;
       ++index) {
    const auto reconstructed =
        std::span<std::uint16_t>(row).first(shape.index_head_dim);
    df::quant::dequantize_index_k(
        history.index_packed.row(index, size.index_packed), data_shape,
        history.index_scales.row(index, size.index_scales), scale_shape,
        reconstructed);
    detail::require_finite_bf16(
        reconstructed, "ratio1 runtime index history row is nonfinite");
  }
}

}  // namespace

namespace detail {

Ratio1AttentionResult evaluate_ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out,
    const Ratio1AttentionRuntimeTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  const Ratio1AttentionRuntimeState snapshot = state;
  const Ratio1AttentionRuntimeTrace trace_snapshot =
      trace != nullptr ? *trace : Ratio1AttentionRuntimeTrace{};
  const Ratio1AttentionRuntimeTrace* observation = trace != nullptr ? &trace_snapshot : nullptr;
  if (position >= kRatio1KvContext || snapshot.next_position > kRatio1KvContext ||
      snapshot.next_position != position) {
    throw std::invalid_argument("ratio1 runtime position does not match valid progress");
  }
  if (max_precision == 0 || max_precision > 12288) {
    throw std::invalid_argument("ratio1 runtime precision must be in [1,12288]");
  }
  const Counts size = counts(shape, position);
  capacities(snapshot, work, out, observation, shape, size);
  RangeCollector ranges;
  ranges.add_protected(std::span<const Ratio1AttentionRuntimeState>(&state, 1), kOverlap);
  const std::array<ByteRange, 5> state_ranges = {
      checked_byte_range(snapshot.compressed.main_packed, kOverlap),
      checked_byte_range(snapshot.compressed.main_scales, kOverlap),
      checked_byte_range(snapshot.compressed.index_packed, kOverlap),
      checked_byte_range(snapshot.compressed.index_scales, kOverlap),
      checked_byte_range(snapshot.swa_bf16, kOverlap)};
  for (const ByteRange value : state_ranges) {
    ranges.add(RangeCollector::kStateFull, value, kOverlap);
  }
  register_external(input_bf16, params, state_ranges, ranges);
  ranges.add_strict_output(out.hidden_bf16, kOverlap);
  ranges.add_strict_output(out.current_kv_bf16, kOverlap);
  ranges.add_strict_output(out.selected, kOverlap);
  ranges.add_strict_output(out.candidate_blocks, kOverlap);
  if (observation != nullptr) {
    ranges.add_strict_observation(observation->qr_bf16, kOverlap);
  }
  const Ratio1KvShape kv_shape{shape.d, shape.head_dim, shape.index_head_dim};
  const Ratio1KvRows new_rows = row_buffers(work, size);
  const Ratio1AttentionBuffers staged = staged_buffers(work, shape, size);
  const CompressedAttentionHistoryView history = history_view(snapshot, work, shape, size);
  preflight_ratio1_kv_metadata(input_bf16, position, params.kv, work.kv,
                               new_rows, nullptr, kv_shape, max_precision,
                               ranges, true);
  preflight_ratio1_attention_view_metadata(
      input_bf16, position, history, params.attention, work.attention, staged,
      nullptr, shape, max_precision, ranges, true);
  if (staged.hidden_bf16.data() == work.attention.hidden_bf16.data() ||
      staged.current_kv_bf16.data() == work.attention.current_kv_bf16.data()) {
    throw std::invalid_argument(kOverlap);
  }
  validate_ratio1_kv_contents(input_bf16, params.kv);
  validate_ratio1_attention_view_contents(input_bf16, position, history,
                                         params.attention, shape, max_precision);
  (void)run_ratio1_kv(input_bf16, position, params.kv, work.kv, new_rows,
                       nullptr, kv_shape, max_precision);
  const Ratio1AttentionResult result = run_ratio1_attention_view(
      input_bf16, position, history, params.attention, work.attention, staged,
      nullptr, shape, max_precision);
  return commit(state, work, out, result, observation, shape, size, position);
}

Ratio1AttentionResult trace_ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out,
    Ratio1AttentionRuntimeTrace trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  return evaluate_ratio1_attention_step(input_bf16, position, state, params,
                                        work, out, &trace, shape, max_precision);
}

void preflight_ratio1_runtime_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params,
    const Ratio1AttentionRuntimeWorkspace& work,
    Ratio1AttentionRuntimePublished out,
    const Ratio1AttentionRuntimeTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision, RangeCollector& ranges, bool input_is_generated) {
  if (position >= kRatio1KvContext || state.next_position > kRatio1KvContext ||
      state.next_position != position) {
    throw std::invalid_argument(
        "ratio1 runtime position does not match valid progress");
  }
  if (max_precision == 0 || max_precision > 12288) {
    throw std::invalid_argument("ratio1 runtime precision must be in [1,12288]");
  }
  const Counts size = counts(shape, position);
  require_runtime_state_workspace(state, work, shape, size);
  require_published(out, shape, size);
  if (trace != nullptr) {
    require_capacity(trace->qr_bf16, shape.q_rank);
  }
  register_runtime_ranges(state, input_bf16, params, work, {}, out, trace, shape,
                          position, size, max_precision, ranges,
                          input_is_generated);
}

void validate_ratio1_runtime_prefix_contents(
    std::uint32_t position, const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params, Ratio1AttentionShape shape) {
  const Counts size = counts(shape, position);
  const CompressedAttentionHistoryView history =
      prefix_history_view(state, shape, size);
  require_finite_bf16(params.kv.wkv_weight_bf16,
                      "ratio1 KV wkv weight is nonfinite");
  require_finite_bf16(params.kv.norm_weight_bf16,
                      "ratio1 KV norm weight is nonfinite");
  require_finite_bf16(params.kv.wk_weight_bf16,
                      "ratio1 KV wk weight is nonfinite");
  require_finite_bf16(params.kv.k_norm_weight_bf16,
                      "ratio1 KV k_norm weight is nonfinite");
  require_finite_bf16(history.swa_bf16,
                      "ratio1 runtime requires finite local history");
  validate_attention_core_contents(params.attention.projection,
                                   params.attention.output_projection,
                                   params.attention.sink);
  df::quant::detail::validate_fp8_matrix_contents(params.attention.indexer.wq_b);
  require_finite_bf16(params.attention.indexer.weights_proj_bf16,
                      "ratio1 runtime requires finite indexer weights");
  check_attention_main_scales(history.main_scales,
                              history.main_scales.prefix_rows,
                              size.main_scales);
  check_committed_index_history(history, shape, size);
}

void run_ratio1_runtime_uncommitted(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    unsigned max_precision) {
  (void)run_uncommitted(input_bf16, position, state, params, work, shape,
                        counts(shape, position), max_precision);
}

void commit_ratio1_runtime_state(
    Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    std::uint32_t position) noexcept {
  commit_state(state, work, shape, counts(shape, position), position);
}

CandidateIndexerOutput publish_ratio1_runtime_selection(
    const Ratio1AttentionRuntimeWorkspace& work,
    Ratio1AttentionRuntimePublished out, Ratio1AttentionShape shape,
    std::uint32_t position) noexcept {
  const Counts size = counts(shape, position);
  std::copy_n(work.staged.current_kv_bf16.begin(), shape.head_dim,
              out.current_kv_bf16.begin());
  return copy_selection(work, out.selected, out.candidate_blocks, size,
                        position);
}

}  // namespace detail

Ratio1AttentionResult ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out) {
  return detail::evaluate_ratio1_attention_step(input_bf16, position, state,
                                                params, work, out);
}

}  // namespace df::attn
