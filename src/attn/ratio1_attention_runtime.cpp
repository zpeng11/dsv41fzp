#include "ratio1_attention_runtime.h"

#include "../quant/fp8_linear_detail.h"
#include "attn_preflight.h"
#include "compressed_attention_core.h"
#include "df/quant/dequant.h"
#include "ratio1_attention_runtime_detail.h"
#include "ratio1_kv_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>

// P0061 single ratio-1 Full step. The public step writes the new dual row into
// the state, attends over it and advances the window. The Block entry's seams
// run the same evaluation into the workspace's new rows and staged buffers and
// commit them after its FFN half.
namespace df::attn {
namespace {

using detail::Ratio1AttentionShape;
using detail::Ratio1AttentionRuntimeTrace;
using detail::Ratio1KvShape;

constexpr const char* kCapacity = "ratio1 runtime capacity is too small";
constexpr const char* kCount = "ratio1 runtime count overflows size_t";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(left, right, kCount);
}

template <class T>
void require_capacity(std::span<T> values, std::size_t count) {
  if (values.size() < count) {
    throw std::invalid_argument(kCapacity);
  }
}

struct Counts {
  std::size_t old_rows, rows, local, next_local;
  std::size_t main_packed, main_scales, index_packed, index_scales;
  std::size_t selected, pool;
};

Counts counts(Ratio1AttentionShape shape, std::uint32_t position,
              std::optional<std::size_t> local_rows_override = std::nullopt) {
  Counts size{};
  size.old_rows = position;
  size.rows = static_cast<std::size_t>(position) + 1;
  const std::size_t max_local =
      std::min<std::size_t>(position, kRatio1AttentionWindow - 1);
  if (local_rows_override.has_value()) {
    assert(*local_rows_override <= max_local);
  }
  size.local = local_rows_override.value_or(max_local);
  size.next_local = std::min(size.local + 1, kRatio1AttentionWindow - 1);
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

Ratio1KvRows state_rows(const Ratio1AttentionRuntimeState& state,
                        const Counts& size) {
  const Ratio1KvRows& rows = state.compressed;
  return {rows.main_packed.subspan(size.old_rows * size.main_packed, size.main_packed),
          rows.main_scales.subspan(size.old_rows * size.main_scales, size.main_scales),
          rows.index_packed.subspan(size.old_rows * size.index_packed, size.index_packed),
          rows.index_scales.subspan(size.old_rows * size.index_scales, size.index_scales)};
}

Ratio1KvRows workspace_rows(const Ratio1AttentionRuntimeWorkspace& work,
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

// The committed state prefix plus the generated row of this step, which may live
// in the state itself or in the workspace.
detail::CompressedAttentionHistoryView history_view(
    const Ratio1AttentionRuntimeState& state, const Ratio1KvRows& tail,
    Ratio1AttentionShape shape, const Counts& size) {
  const Ratio1KvRows& rows = state.compressed;
  detail::CompressedAttentionHistoryView history{};
  history.swa_bf16 = state.swa_bf16.first(size.local * shape.head_dim);
  history.main_packed = {rows.main_packed.first(size.old_rows * size.main_packed),
                         tail.main_packed, size.old_rows};
  history.main_scales = {rows.main_scales.first(size.old_rows * size.main_scales),
                         tail.main_scales, size.old_rows};
  history.index_packed = {rows.index_packed.first(size.old_rows * size.index_packed),
                          tail.index_packed, size.old_rows};
  history.index_scales = {rows.index_scales.first(size.old_rows * size.index_scales),
                          tail.index_scales, size.old_rows};
  history.check_prefix_contents = true;
  history.tail_generated = true;
  return history;
}

Ratio1AttentionResult run(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          const Ratio1AttentionRuntimeState& state,
                          const Ratio1AttentionRuntimeParams& params,
                          const Ratio1AttentionRuntimeWorkspace& work,
                          const Ratio1KvRows& new_rows,
                          Ratio1AttentionBuffers out,
                          Ratio1AttentionShape shape, const Counts& size,
                          unsigned max_precision,
                          std::optional<std::size_t> local_rows_override =
                              std::nullopt) {
  assert(position < kRatio1KvContext && state.next_position == position);
  assert(state.compressed.main_packed.size() >= size.rows * size.main_packed &&
         state.compressed.main_scales.size() >= size.rows * size.main_scales &&
         state.compressed.index_packed.size() >= size.rows * size.index_packed &&
         state.compressed.index_scales.size() >= size.rows * size.index_scales &&
         state.swa_bf16.size() >= size.next_local * shape.head_dim);
  const Ratio1KvShape kv_shape{shape.d, shape.head_dim, shape.index_head_dim};
  (void)detail::run_ratio1_kv(input, position, params.kv, work.kv, new_rows,
                              nullptr, kv_shape, max_precision);
  return detail::run_ratio1_attention_view(
      input, position, history_view(state, new_rows, shape, size),
      params.attention, work.attention, out, shape, max_precision,
      local_rows_override);
}

void copy_rows(Ratio1AttentionRuntimeState& state, const Ratio1KvRows& rows,
               const Counts& size) noexcept {
  std::copy_n(rows.main_packed.begin(), size.main_packed,
              state.compressed.main_packed.begin() + size.old_rows * size.main_packed);
  std::copy_n(rows.main_scales.begin(), size.main_scales,
              state.compressed.main_scales.begin() + size.old_rows * size.main_scales);
  std::copy_n(rows.index_packed.begin(), size.index_packed,
              state.compressed.index_packed.begin() + size.old_rows * size.index_packed);
  std::copy_n(rows.index_scales.begin(), size.index_scales,
              state.compressed.index_scales.begin() + size.old_rows * size.index_scales);
}

void advance_window(Ratio1AttentionRuntimeState& state,
                    std::span<const std::uint16_t> current_kv,
                    Ratio1AttentionShape shape, const Counts& size,
                    std::uint32_t position) noexcept {
  if (size.local == kRatio1AttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + shape.head_dim,
                 (size.local - 1) * shape.head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(current_kv.begin(), shape.head_dim,
              state.swa_bf16.begin() + (size.next_local - 1) * shape.head_dim);
  state.next_position = position + 1u;
}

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
  const Counts size = counts(shape, position);
  const Ratio1AttentionResult result =
      run(input_bf16, position, state, params, work, state_rows(state, size),
          out, shape, size, max_precision);
  advance_window(state, result.current_kv_bf16, shape, size, position);
  if (trace != nullptr) {
    assert(trace->qr_bf16.size() >= shape.q_rank);
    std::copy_n(work.attention.qr_bf16.begin(), shape.q_rank,
                trace->qr_bf16.begin());
  }
  return result;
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
    unsigned max_precision) {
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
  const Ratio1KvShape kv_shape{shape.d, shape.head_dim, shape.index_head_dim};
  const Ratio1KvRows new_rows = workspace_rows(work, size);
  preflight_ratio1_kv_metadata(input_bf16, position, params.kv, work.kv,
                               new_rows, nullptr, kv_shape, max_precision);
  preflight_ratio1_attention_view_metadata(
      input_bf16, position, history_view(state, new_rows, shape, size),
      params.attention, work.attention, staged_buffers(work, shape, size),
      shape, max_precision);
}

void validate_ratio1_runtime_prefix_contents(
    std::uint32_t position, const Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeParams& params, Ratio1AttentionShape shape) {
  const Counts size = counts(shape, position);
  const CompressedAttentionHistoryView history =
      history_view(state, Ratio1KvRows{}, shape, size);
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
    unsigned max_precision, std::optional<std::size_t> local_rows_override) {
  const Counts size = counts(shape, position, local_rows_override);
  (void)run(input_bf16, position, state, params, work,
            workspace_rows(work, size), staged_buffers(work, shape, size),
            shape, size, max_precision, local_rows_override);
}

void commit_ratio1_runtime_state(
    Ratio1AttentionRuntimeState& state,
    const Ratio1AttentionRuntimeWorkspace& work, Ratio1AttentionShape shape,
    std::uint32_t position,
    std::optional<std::size_t> local_rows_override) noexcept {
  const Counts size = counts(shape, position, local_rows_override);
  copy_rows(state, work.new_rows, size);
  advance_window(state, work.staged.current_kv_bf16, shape, size, position);
}

CandidateIndexerOutput publish_ratio1_runtime_selection(
    const Ratio1AttentionRuntimeWorkspace& work,
    Ratio1AttentionRuntimePublished out, Ratio1AttentionShape shape,
    std::uint32_t position) noexcept {
  const Counts size = counts(shape, position);
  std::copy_n(work.staged.current_kv_bf16.begin(), shape.head_dim,
              out.current_kv_bf16.begin());
  std::copy_n(work.staged.selected.begin(), size.selected,
              out.selected.begin());
  std::copy_n(work.staged.candidate_blocks.begin(), size.pool,
              out.candidate_blocks.begin());
  return {out.selected.first(size.selected),
          {position, size.rows, out.candidate_blocks.first(size.pool)}};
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
