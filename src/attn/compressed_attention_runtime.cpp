#include "df/attn/compressed_attention_runtime.h"

#include "attn_preflight.h"
#include "compressed_attention_detail.h"
#include "compressed_attention_runtime_detail.h"
#include "compressed_kv_detail.h"
#include "compressor_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// P0053 cross-step runtime. Shapes, state progress and capacities are
// preconditions, and each component checks the encodings it consumes. The
// Compressor advances the pending state in place, a completed group's row is
// written straight into its compressed history slot, and the local window
// advances only after the attention core has consumed it.
namespace df::attn {
namespace {

constexpr std::size_t kRatio = 2;
constexpr std::size_t kWindow = kCompressedAttentionWindow;
constexpr std::size_t kTopk = kCompressedAttentionTopk;
constexpr unsigned kMaximumPrecision = 12288;

struct Strides {
  std::size_t main_packed, main_scales, index_packed, index_scales;
};

CompressedKvRows row_at(const CompressedKvRows& rows, std::size_t row,
                        const Strides& stride) {
  return {rows.main_packed.subspan(row * stride.main_packed, stride.main_packed),
          rows.main_scales.subspan(row * stride.main_scales, stride.main_scales),
          rows.index_packed.subspan(row * stride.index_packed, stride.index_packed),
          rows.index_scales.subspan(row * stride.index_scales, stride.index_scales)};
}

detail::SplitRows split_rows(std::span<const std::uint8_t> rows,
                             std::span<const std::uint8_t> tail,
                             std::size_t prefix_rows, std::size_t stride) {
  return {rows.first(prefix_rows * stride), tail, prefix_rows};
}

// Runs the same evaluation as the public step but writes only staging: the
// pending projection, the completed row and the attention results. The state is
// read-only here.
void run_staged(std::span<const std::uint16_t> input_bf16, std::uint32_t position,
                const CompressedAttentionRuntimeState& state,
                CompressedAttentionRuntimeParams params,
                CompressedAttentionRuntimeWorkspace work,
                detail::CompressedAttentionRuntimeStaging staging,
                const detail::CompressedAttentionRuntimeTrace* trace,
                detail::CompressedAttentionShape shape,
                unsigned max_precision, bool parameters_bound) {
  const std::size_t l = shape.head_dim;
  const Strides stride{l / 2, l / 16, shape.index_head_dim / 2,
                       shape.index_head_dim / 32};
  const std::size_t rows = static_cast<std::size_t>(position) / kRatio;
  const std::size_t visible = (static_cast<std::size_t>(position) + 1) / kRatio;
  const std::size_t selected = std::min(visible, kTopk);
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
  const bool completes = position % kRatio != 0;

  assert(staging.pending_kv_bits.size() == l &&
         staging.pending_score_bits.size() == l);
  assert(staging.hidden_bf16.size() >= shape.d &&
         staging.current_kv_bf16.size() >= l &&
         staging.selected.size() >= selected);
  assert(!completes ||
         (staging.new_rows.main_packed.size() >= stride.main_packed &&
          staging.new_rows.main_scales.size() >= stride.main_scales &&
          staging.new_rows.index_packed.size() >= stride.index_packed &&
          staging.new_rows.index_scales.size() >= stride.index_scales));

  const auto latent = work.latent_bf16.first(l);
  const unsigned compressor_precision = max_precision < 192 ? 0 : max_precision;
  detail::evaluate_compressor_step(
      input_bf16, position,
      {position, state.pending_kv_bits, state.pending_score_bits},
      params.compressor,
      {staging.pending_kv_bits, staging.pending_score_bits},
      work.compressor, latent, nullptr, {shape.d, l}, compressor_precision,
      parameters_bound);

  CompressedKvRows new_row{};
  if (completes) {
    new_row = staging.new_rows;
    detail::evaluate_compressed_kv(latent, position, params.compressed_kv,
                                   work.compressed_kv, new_row, nullptr,
                                   {l, shape.index_head_dim}, max_precision,
                                   parameters_bound);
  }

  const detail::CompressedAttentionHistoryView history{
      state.swa_bf16.first(local * l),
      split_rows(state.compressed.main_packed, new_row.main_packed, rows,
                 stride.main_packed),
      split_rows(state.compressed.main_scales, new_row.main_scales, rows,
                 stride.main_scales),
      split_rows(state.compressed.index_packed, new_row.index_packed, rows,
                 stride.index_packed),
      split_rows(state.compressed.index_scales, new_row.index_scales, rows,
                 stride.index_scales),
      true, completes};
  CompressedAttentionWorkspace attention = work.attention;
  attention.selected = staging.selected;
  detail::evaluate_compressed_attention_view(
      input_bf16, position, history, params.attention, attention,
      staging.hidden_bf16, staging.current_kv_bf16, shape, max_precision,
      parameters_bound);

  if (trace != nullptr) {
    if (completes) {
      std::copy(latent.begin(), latent.end(), trace->latent_bf16.begin());
    }
    if (!trace->selected.empty()) {
      std::copy_n(staging.selected.begin(), selected, trace->selected.begin());
    }
  }
}

// Copies the staged pending projection and completed row into the state slot.
void copy_pending_and_row(CompressedAttentionRuntimeState& state,
                          detail::CompressedAttentionRuntimeStaging staging,
                          detail::CompressedAttentionShape shape,
                          std::uint32_t position) noexcept {
  const std::size_t l = shape.head_dim;
  const Strides stride{l / 2, l / 16, shape.index_head_dim / 2,
                       shape.index_head_dim / 32};
  const std::size_t rows = static_cast<std::size_t>(position) / kRatio;
  const bool completes = position % kRatio != 0;
  std::copy_n(staging.pending_kv_bits.begin(), l, state.pending_kv_bits.begin());
  std::copy_n(staging.pending_score_bits.begin(), l,
              state.pending_score_bits.begin());
  if (completes) {
    std::copy_n(staging.new_rows.main_packed.begin(), stride.main_packed,
                state.compressed.main_packed.begin() +
                    rows * stride.main_packed);
    std::copy_n(staging.new_rows.main_scales.begin(), stride.main_scales,
                state.compressed.main_scales.begin() +
                    rows * stride.main_scales);
    std::copy_n(staging.new_rows.index_packed.begin(), stride.index_packed,
                state.compressed.index_packed.begin() +
                    rows * stride.index_packed);
    std::copy_n(staging.new_rows.index_scales.begin(), stride.index_scales,
                state.compressed.index_scales.begin() +
                    rows * stride.index_scales);
  }
}

// Appends the committed current KV to the local window and advances the one
// progress scalar.
void advance_window(CompressedAttentionRuntimeState& state,
                    std::span<const std::uint16_t> current_kv,
                    detail::CompressedAttentionShape shape,
                    std::uint32_t position) noexcept {
  const std::size_t l = shape.head_dim;
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
  if (local < kWindow - 1) {
    std::copy_n(current_kv.begin(), l, state.swa_bf16.begin() + local * l);
  } else {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + l,
                 (local - 1) * l * sizeof(std::uint16_t));
    std::copy_n(current_kv.begin(), l,
                state.swa_bf16.begin() + (local - 1) * l);
  }
  state.next_position = position + 1u;
}

CompressedAttentionSelection evaluate_step_impl(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out, bool publish,
    const detail::CompressedAttentionRuntimeTrace* trace,
    detail::CompressedAttentionShape shape, unsigned max_precision) {
  const std::size_t l = shape.head_dim;
  const Strides stride{l / 2, l / 16, shape.index_head_dim / 2,
                       shape.index_head_dim / 32};
  const std::size_t rows = static_cast<std::size_t>(position) / kRatio;
  const std::size_t visible = (static_cast<std::size_t>(position) + 1) / kRatio;
  const std::size_t selected = std::min(visible, kTopk);
  const bool completes = position % kRatio != 0;
  assert(position < kCompressorContext && state.next_position == position);
  assert(max_precision != 0 && max_precision <= kMaximumPrecision);
  assert(state.pending_kv_bits.size() == l && state.pending_score_bits.size() == l);
  assert(state.compressed.main_packed.size() >= visible * stride.main_packed &&
         state.compressed.main_scales.size() >= visible * stride.main_scales &&
         state.compressed.index_packed.size() >= visible * stride.index_packed &&
         state.compressed.index_scales.size() >= visible * stride.index_scales &&
         state.swa_bf16.size() >=
             std::min<std::size_t>(position + 1u, kWindow - 1) * l);
  assert(work.latent_bf16.size() >= l && hidden_out.size() >= shape.d &&
         current_kv_out.size() >= l);
  assert(!publish || selected_out.size() >= selected);
  assert(trace == nullptr ||
         (trace->latent_bf16.size() >= l &&
          (publish || trace->selected.size() >= selected)));

  CompressedKvRows new_row{};
  if (completes) {
    new_row = row_at(state.compressed, rows, stride);
  }
  detail::CompressedAttentionRuntimeStaging staging{
      state.pending_kv_bits,
      state.pending_score_bits,
      new_row,
      hidden_out,
      current_kv_out,
      publish ? selected_out : work.attention.selected};
  run_staged(input_bf16, position, state, params, work, staging, trace,
             shape, max_precision, false);

  advance_window(state, current_kv_out, shape, position);
  return {position, visible,
          publish ? selected_out.first(selected)
                  : std::span<const std::int32_t>{}};
}

}  // namespace

namespace detail {

void evaluate_compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionRuntimeTrace* trace,
    CompressedAttentionShape shape, unsigned max_precision) {
  (void)evaluate_step_impl(input_bf16, position, state, params, work,
                           hidden_out, current_kv_out, {}, false, trace, shape,
                           max_precision);
}

void trace_compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    CompressedAttentionRuntimeTrace trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  (void)evaluate_step_impl(input_bf16, position, state, params, work,
                           hidden_out, current_kv_out, {}, false, &trace, shape,
                           max_precision);
}

CompressedAttentionSelection evaluate_compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out,
    const CompressedAttentionPublishTrace* trace,
    CompressedAttentionShape shape, unsigned max_precision) {
  const CompressedAttentionRuntimeTrace observation =
      trace != nullptr ? CompressedAttentionRuntimeTrace{trace->latent_bf16, {}}
                       : CompressedAttentionRuntimeTrace{};
  return evaluate_step_impl(
      input_bf16, position, state, params, work, hidden_out, current_kv_out,
      selected_out, true, trace != nullptr ? &observation : nullptr, shape,
      max_precision);
}

CompressedAttentionSelection trace_compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out,
    CompressedAttentionPublishTrace trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  return evaluate_compressed_attention_step_publish(
      input_bf16, position, state, params, work, hidden_out, current_kv_out,
      selected_out, &trace, shape, max_precision);
}

void run_compressed_attention_runtime_uncommitted(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    const CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    CompressedAttentionRuntimeStaging staging,
    CompressedAttentionShape shape, unsigned max_precision,
    bool parameters_bound) {
  [[maybe_unused]] const std::size_t visible =
      (static_cast<std::size_t>(position) + 1) / kRatio;
  const std::size_t l = shape.head_dim;
  [[maybe_unused]] const Strides stride{
      l / 2, l / 16, shape.index_head_dim / 2, shape.index_head_dim / 32};
  assert(position < kCompressorContext && state.next_position == position);
  assert(max_precision != 0 && max_precision <= kMaximumPrecision);
  assert(state.pending_kv_bits.size() == l &&
         state.pending_score_bits.size() == l);
  assert(state.compressed.main_packed.size() >= visible * stride.main_packed &&
         state.compressed.main_scales.size() >= visible * stride.main_scales &&
         state.compressed.index_packed.size() >= visible * stride.index_packed &&
         state.compressed.index_scales.size() >= visible * stride.index_scales);
  assert(work.latent_bf16.size() >= l);
  run_staged(input_bf16, position, state, params, work, staging, nullptr, shape,
             max_precision, parameters_bound);
}

void commit_compressed_attention_runtime(
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeStaging staging,
    CompressedAttentionShape shape, std::uint32_t position) noexcept {
  const std::size_t l = shape.head_dim;
  [[maybe_unused]] const Strides stride{
      l / 2, l / 16, shape.index_head_dim / 2, shape.index_head_dim / 32};
  [[maybe_unused]] const std::size_t rows =
      static_cast<std::size_t>(position) / kRatio;
  assert(staging.pending_kv_bits.size() == l &&
         staging.pending_score_bits.size() == l);
  assert(staging.current_kv_bf16.size() >= l);
  assert(position % kRatio == 0 ||
         (staging.new_rows.main_packed.size() >= stride.main_packed &&
          staging.new_rows.main_scales.size() >= stride.main_scales &&
          staging.new_rows.index_packed.size() >= stride.index_packed &&
          staging.new_rows.index_scales.size() >= stride.index_scales));
  assert(state.compressed.main_packed.size() >=
             (rows + (position % kRatio != 0)) * stride.main_packed &&
         state.compressed.main_scales.size() >=
             (rows + (position % kRatio != 0)) * stride.main_scales &&
         state.compressed.index_packed.size() >=
             (rows + (position % kRatio != 0)) * stride.index_packed &&
         state.compressed.index_scales.size() >=
             (rows + (position % kRatio != 0)) * stride.index_scales);
  assert(state.swa_bf16.size() >=
         std::min<std::size_t>(position + 1u, kWindow - 1) * l);
  copy_pending_and_row(state, staging, shape, position);
  advance_window(state, staging.current_kv_bf16, shape, position);
}

CompressedAttentionSelection publish_compressed_attention_runtime(
    CompressedAttentionRuntimeStaging staging,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out,
    CompressedAttentionShape shape, std::uint32_t position) noexcept {
  const std::size_t l = shape.head_dim;
  const std::size_t visible = (static_cast<std::size_t>(position) + 1) / kRatio;
  const std::size_t selected = std::min(visible, kTopk);
  assert(staging.current_kv_bf16.size() >= l && staging.selected.size() >= selected);
  assert(current_kv_out.size() >= l && selected_out.size() >= selected);
  std::copy_n(staging.current_kv_bf16.begin(), l, current_kv_out.begin());
  std::copy_n(staging.selected.begin(), selected, selected_out.begin());
  return {position, visible, selected_out.first(selected)};
}

}  // namespace detail

void compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_compressed_attention_step(
      input_bf16, position, state, params, work, hidden_out, current_kv_out);
}

CompressedAttentionSelection compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out) {
  return detail::evaluate_compressed_attention_step_publish(
      input_bf16, position, state, params, work, hidden_out, current_kv_out,
      selected_out);
}

}  // namespace df::attn
