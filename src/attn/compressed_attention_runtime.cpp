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
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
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

  const auto latent = work.latent_bf16.first(l);
  const unsigned compressor_precision = max_precision < 192 ? 0 : max_precision;
  detail::evaluate_compressor_step(
      input_bf16, position,
      {position, state.pending_kv_bits, state.pending_score_bits},
      params.compressor, {state.pending_kv_bits, state.pending_score_bits},
      work.compressor, latent, nullptr, {shape.d, l}, compressor_precision);

  CompressedKvRows new_row{};
  if (completes) {
    new_row = row_at(state.compressed, rows, stride);
    detail::evaluate_compressed_kv(latent, position, params.compressed_kv,
                           work.compressed_kv, new_row, nullptr,
                           {l, shape.index_head_dim}, max_precision);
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
  if (publish) {
    attention.selected = selected_out;
  }
  detail::evaluate_compressed_attention_view(input_bf16, position, history,
                                     params.attention, attention, hidden_out,
                                     current_kv_out, shape, max_precision);

  if (local < kWindow - 1) {
    std::copy_n(current_kv_out.begin(), l, state.swa_bf16.begin() + local * l);
  } else {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + l,
                 (local - 1) * l * sizeof(std::uint16_t));
    std::copy_n(current_kv_out.begin(), l,
                state.swa_bf16.begin() + (local - 1) * l);
  }
  if (trace != nullptr) {
    if (completes) {
      std::copy(latent.begin(), latent.end(), trace->latent_bf16.begin());
    }
    if (!publish) {
      std::copy_n(attention.selected.begin(), selected, trace->selected.begin());
    }
  }
  state.next_position = position + 1u;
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
