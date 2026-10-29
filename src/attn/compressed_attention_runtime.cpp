#include "df/attn/compressed_attention_runtime.h"

#include "attn_preflight.h"
#include "compressed_attention_detail.h"
#include "compressed_attention_runtime_detail.h"
#include "compressed_kv_detail.h"
#include "compressor_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

// P0053 cross-step transaction. Every external descriptor, capacity, range and
// content is checked before the first caller write; all component metadata and
// storage are registered first, then all external contents, then the shared
// numerical cores, and only then the no-fail commit.
namespace df::attn {
namespace {

constexpr std::size_t kRatio = 2;
constexpr std::size_t kWindow = kCompressedAttentionWindow;
constexpr std::size_t kTopk = kCompressedAttentionTopk;
constexpr unsigned kMaximumPrecision = 12288;
constexpr const char* kOverlap = "compressed attention runtime storage ranges overlap";

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(
        "compressed attention runtime count overflows size_t");
  }
  return left * right;
}

template <class T>
void require_exact(std::span<T> values, std::size_t required,
                   const char* message) {
  (void)detail::checked_byte_range(values, message);
  if (values.size() != required) {
    throw std::invalid_argument(message);
  }
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)detail::checked_byte_range(values, message);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

struct Counts {
  std::size_t d, head_dim, index_head_dim;
  std::size_t rows, visible, selected, local, next_local;
  std::size_t main_packed_stride, main_scale_stride;
  std::size_t index_packed_stride, index_scale_stride;
  bool completes;
};

Counts counts(detail::CompressedAttentionShape shape, std::uint32_t position,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "compressed attention runtime precision must be between 1 and 12288");
  }
  Counts size{};
  size.d = shape.d;
  size.head_dim = shape.head_dim;
  size.index_head_dim = shape.index_head_dim;
  size.rows = static_cast<std::size_t>(position) / kRatio;
  size.visible = (static_cast<std::size_t>(position) + 1) / kRatio;
  size.selected = std::min(size.visible, kTopk);
  size.local = std::min<std::size_t>(position, kWindow - 1);
  size.next_local = std::min<std::size_t>(position + 1u, kWindow - 1);
  size.completes = position % kRatio != 0;
  size.main_packed_stride = shape.head_dim / 2;
  size.main_scale_stride = shape.head_dim / 16;
  size.index_packed_stride = shape.index_head_dim / 2;
  size.index_scale_stride = shape.index_head_dim / 32;
  (void)product(size.rows, size.main_packed_stride);
  (void)product(size.rows, size.main_scale_stride);
  (void)product(size.rows, size.index_packed_stride);
  (void)product(size.rows, size.index_scale_stride);
  (void)product(size.visible, size.main_packed_stride);
  (void)product(size.visible, size.main_scale_stride);
  (void)product(size.visible, size.index_packed_stride);
  (void)product(size.visible, size.index_scale_stride);
  (void)product(size.local, size.head_dim);
  (void)product(size.next_local, size.head_dim);
  return size;
}

void validate_position(const CompressedAttentionRuntimeState& state,
                       std::uint32_t position) {
  if (state.next_position > kCompressorContext) {
    throw std::invalid_argument(
        "compressed attention runtime state.next_position is outside [0, C]");
  }
  if (position >= kCompressorContext) {
    throw std::invalid_argument(
        "compressed attention runtime position is outside [0, C)");
  }
  if (state.next_position != position) {
    throw std::invalid_argument(
        "compressed attention runtime state.next_position must equal position");
  }
}

void validate_capacities(
    const CompressedAttentionRuntimeState& state,
    const CompressedAttentionRuntimeWorkspace& work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const detail::CompressedAttentionRuntimeTrace* trace,
    std::span<std::int32_t> selected_out, bool publish,
    const Counts& size) {
  require_exact(state.pending_kv_bits, size.head_dim,
                "compressed attention runtime pending kv length must equal L");
  require_exact(state.pending_score_bits, size.head_dim,
                "compressed attention runtime pending score length must equal L");
  require_capacity(state.compressed.main_packed,
                   product(size.visible, size.main_packed_stride),
                   "compressed attention runtime main history capacity is too small");
  require_capacity(state.compressed.main_scales,
                   product(size.visible, size.main_scale_stride),
                   "compressed attention runtime main history capacity is too small");
  require_capacity(state.compressed.index_packed,
                   product(size.visible, size.index_packed_stride),
                   "compressed attention runtime index history capacity is too small");
  require_capacity(state.compressed.index_scales,
                   product(size.visible, size.index_scale_stride),
                   "compressed attention runtime index history capacity is too small");
  require_capacity(state.swa_bf16, product(size.next_local, size.head_dim),
                   "compressed attention runtime local history capacity is too small");

  require_capacity(work.next_pending_kv_bits, size.head_dim,
                   "compressed attention runtime next pending capacity is too small");
  require_capacity(work.next_pending_score_bits, size.head_dim,
                   "compressed attention runtime next pending capacity is too small");
  require_capacity(work.latent_bf16, size.head_dim,
                   "compressed attention runtime latent capacity is too small");
  require_capacity(work.new_rows.main_packed, size.main_packed_stride,
                   "compressed attention runtime new row capacity is too small");
  require_capacity(work.new_rows.main_scales, size.main_scale_stride,
                   "compressed attention runtime new row capacity is too small");
  require_capacity(work.new_rows.index_packed, size.index_packed_stride,
                   "compressed attention runtime new row capacity is too small");
  require_capacity(work.new_rows.index_scales, size.index_scale_stride,
                   "compressed attention runtime new row capacity is too small");
  require_capacity(work.hidden_bf16, size.d,
                   "compressed attention runtime hidden workspace is too small");
  require_capacity(work.current_kv_bf16, size.head_dim,
                   "compressed attention runtime current KV workspace is too small");
  require_capacity(hidden_out, size.d,
                   "compressed attention runtime hidden output capacity is too small");
  require_capacity(current_kv_out, size.head_dim,
                   "compressed attention runtime current KV output capacity is too small");

  if (trace != nullptr) {
    require_capacity(trace->latent_bf16, size.head_dim,
                     "compressed attention runtime latent trace capacity is too small");
    if (!publish) {
      require_capacity(trace->selected, size.selected,
                       "compressed attention runtime selected trace capacity is too small");
    }
  }
  if (publish) {
    require_capacity(selected_out, size.selected,
                     "compressed attention runtime selected output capacity is too small");
  }
}

struct RangeList {
  std::array<detail::ByteRange, 24> values{};
  std::size_t size = 0;
};

void add_external(std::span<const detail::ByteRange> state_full,
                  detail::RangeCollector& ranges, RangeList& external,
                  detail::ByteRange value) {
  for (const detail::ByteRange state : state_full) {
    if (detail::overlaps(value, state)) {
      throw std::invalid_argument(
          "compressed attention runtime external material overlaps state");
    }
  }
  ranges.add(detail::RangeCollector::kRead, value, kOverlap);
  if (external.size == external.values.size()) {
    throw std::overflow_error(
        "compressed attention runtime external range capacity is insufficient");
  }
  external.values[external.size++] = value;
}

detail::CompressedAttentionHistoryView history_view(
    const CompressedAttentionRuntimeState& state,
    const CompressedAttentionRuntimeWorkspace& work, const Counts& size) {
  const std::span<const std::uint8_t> no_tail{};
  const std::span<const std::uint8_t> main_packed_tail =
      size.completes
          ? std::span<const std::uint8_t>(
                work.new_rows.main_packed.first(size.main_packed_stride))
          : no_tail;
  const std::span<const std::uint8_t> main_scales_tail =
      size.completes
          ? std::span<const std::uint8_t>(
                work.new_rows.main_scales.first(size.main_scale_stride))
          : no_tail;
  const std::span<const std::uint8_t> index_packed_tail =
      size.completes
          ? std::span<const std::uint8_t>(
                work.new_rows.index_packed.first(size.index_packed_stride))
          : no_tail;
  const std::span<const std::uint8_t> index_scales_tail =
      size.completes
          ? std::span<const std::uint8_t>(
                work.new_rows.index_scales.first(size.index_scale_stride))
          : no_tail;
  detail::CompressedAttentionHistoryView view{};
  view.swa_bf16 =
      state.swa_bf16.first(product(size.local, size.head_dim));
  view.main_packed = {
      state.compressed.main_packed.first(
          product(size.rows, size.main_packed_stride)),
      main_packed_tail, size.rows};
  view.main_scales = {
      state.compressed.main_scales.first(
          product(size.rows, size.main_scale_stride)),
      main_scales_tail, size.rows};
  view.index_packed = {
      state.compressed.index_packed.first(
          product(size.rows, size.index_packed_stride)),
      index_packed_tail, size.rows};
  view.index_scales = {
      state.compressed.index_scales.first(
          product(size.rows, size.index_scale_stride)),
      index_scales_tail, size.rows};
  view.prefix_is_external = false;
  view.check_prefix_contents = true;
  view.tail_generated = size.completes;
  return view;
}

void commit(CompressedAttentionRuntimeState& state,
            const CompressedAttentionRuntimeWorkspace& work,
            const detail::CompressedAttentionRuntimeTrace* trace,
            std::span<std::int32_t> selected_out, bool publish,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out, const Counts& size) {
  std::copy_n(work.next_pending_kv_bits.begin(), size.head_dim,
              state.pending_kv_bits.begin());
  std::copy_n(work.next_pending_score_bits.begin(), size.head_dim,
              state.pending_score_bits.begin());

  if (size.completes) {
    std::copy_n(work.new_rows.main_packed.begin(), size.main_packed_stride,
                state.compressed.main_packed.begin() +
                    size.rows * size.main_packed_stride);
    std::copy_n(work.new_rows.main_scales.begin(), size.main_scale_stride,
                state.compressed.main_scales.begin() +
                    size.rows * size.main_scale_stride);
    std::copy_n(work.new_rows.index_packed.begin(), size.index_packed_stride,
                state.compressed.index_packed.begin() +
                    size.rows * size.index_packed_stride);
    std::copy_n(work.new_rows.index_scales.begin(), size.index_scale_stride,
                state.compressed.index_scales.begin() +
                    size.rows * size.index_scale_stride);
  }

  if (kWindow > 1) {
    if (size.local < kWindow - 1) {
      std::copy_n(work.current_kv_bf16.begin(), size.head_dim,
                  state.swa_bf16.begin() + size.local * size.head_dim);
    } else {
      std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + size.head_dim,
                   (size.local - 1) * size.head_dim * sizeof(std::uint16_t));
      std::copy_n(work.current_kv_bf16.begin(), size.head_dim,
                  state.swa_bf16.begin() +
                      (size.local - 1) * size.head_dim);
    }
  }

  std::copy_n(work.hidden_bf16.begin(), size.d, hidden_out.begin());
  std::copy_n(work.current_kv_bf16.begin(), size.head_dim,
              current_kv_out.begin());

  if (trace != nullptr) {
    if (size.completes) {
      std::copy_n(work.latent_bf16.begin(), size.head_dim,
                  trace->latent_bf16.begin());
    }
    if (!publish && size.selected != 0) {
      std::copy_n(work.attention.selected.begin(), size.selected,
                  trace->selected.begin());
    }
  }
  if (publish && size.selected != 0) {
    std::copy_n(work.attention.selected.begin(), size.selected,
                selected_out.begin());
  }
}

}  // namespace

namespace detail {

CompressedAttentionSelection evaluate_step_impl(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out, bool publish,
    const CompressedAttentionRuntimeTrace* trace,
    CompressedAttentionShape shape, unsigned max_precision) {
  const CompressedAttentionRuntimeState state_snapshot = state;
  const CompressedAttentionRuntimeTrace trace_snapshot =
      trace != nullptr ? *trace : CompressedAttentionRuntimeTrace{};
  const CompressedAttentionRuntimeTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;

  validate_position(state_snapshot, position);
  const Counts size = counts(shape, position, max_precision);
  validate_capacities(state_snapshot, work, hidden_out, current_kv_out,
                      observation, selected_out, publish, size);

  detail::RangeCollector ranges;
  const auto state_begin = reinterpret_cast<std::uintptr_t>(&state);
  if (sizeof(state) >
      std::numeric_limits<std::uintptr_t>::max() - state_begin) {
    throw std::invalid_argument(
        "compressed attention runtime state address overflows uintptr_t");
  }
  ranges.add(detail::RangeCollector::kProtected,
             {state_begin, state_begin + sizeof(state)}, kOverlap);

  std::array<detail::ByteRange, 7> state_full{};
  std::size_t state_full_count = 0;
  const auto add_state = [&](auto values) {
    const auto value = detail::checked_byte_range(values, kOverlap);
    ranges.add(detail::RangeCollector::kStateFull, value, kOverlap);
    state_full[state_full_count++] = value;
  };
  add_state(state_snapshot.pending_kv_bits);
  add_state(state_snapshot.pending_score_bits);
  add_state(state_snapshot.compressed.main_packed);
  add_state(state_snapshot.compressed.main_scales);
  add_state(state_snapshot.compressed.index_packed);
  add_state(state_snapshot.compressed.index_scales);
  add_state(state_snapshot.swa_bf16);
  const std::span<const detail::ByteRange> state_view(state_full.data(),
                                                     state_full_count);

  RangeList external{};
  const auto external_value = [&](auto values) {
    const auto value = detail::checked_byte_range(values, kOverlap);
    add_external(state_view, ranges, external, value);
  };
  external_value(input_bf16);
  external_value(params.compressor.wkv_weight_bf16);
  external_value(params.compressor.wgate_weight_bf16);
  external_value(params.compressor.norm_weight_bf16);
  external_value(params.compressed_kv.wk_weight_bf16);
  external_value(params.compressed_kv.k_norm_weight_bf16);
  external_value(params.attention.projection.q_norm_weight);
  external_value(params.attention.projection.kv_norm_weight);
  external_value(params.attention.projection.wq_a.w_codes);
  external_value(params.attention.projection.wq_a.scale_b);
  external_value(params.attention.projection.wq_b.w_codes);
  external_value(params.attention.projection.wq_b.scale_b);
  external_value(params.attention.projection.wkv.w_codes);
  external_value(params.attention.projection.wkv.scale_b);
  external_value(params.attention.indexer.wq_b.w_codes);
  external_value(params.attention.indexer.wq_b.scale_b);
  external_value(params.attention.indexer.weights_proj_bf16);
  external_value(params.attention.output_projection.wo_a.weight_bf16);
  external_value(params.attention.output_projection.wo_b.w_codes);
  external_value(params.attention.output_projection.wo_b.scale_b);
  external_value(params.attention.sink);

  ranges.add_strict_output(hidden_out, kOverlap);
  ranges.add_strict_output(current_kv_out, kOverlap);
  if (publish) {
    ranges.add_strict_output(selected_out, kOverlap);
  }
  if (observation != nullptr) {
    ranges.add_strict_observation(observation->latent_bf16, kOverlap);
    if (!publish) {
      ranges.add_strict_observation(observation->selected, kOverlap);
    }
  }

  const CompressorStateIn compressor_in{
      position, state_snapshot.pending_kv_bits,
      state_snapshot.pending_score_bits};
  const CompressorStateOut compressor_out{
      work.next_pending_kv_bits.first(size.head_dim),
      work.next_pending_score_bits.first(size.head_dim)};
  const unsigned compressor_precision = max_precision < 192 ? 0 : max_precision;
  preflight_compressor_step_metadata(
      input_bf16, position, compressor_in, params.compressor, compressor_out,
      work.compressor, work.latent_bf16.first(size.head_dim), nullptr,
      {size.d, size.head_dim}, compressor_precision, ranges, true);

  preflight_compressed_kv_metadata(
      work.latent_bf16.first(size.head_dim), position, params.compressed_kv,
      work.compressed_kv, work.new_rows, nullptr,
      {size.head_dim, size.index_head_dim}, max_precision, ranges, true,
      size.completes, false);

  const CompressedAttentionHistoryView history =
      history_view(state_snapshot, work, size);
  preflight_compressed_attention_view_metadata(
      input_bf16, position, history, params.attention, work.attention,
      work.hidden_bf16.first(size.d),
      work.current_kv_bf16.first(size.head_dim), nullptr, shape,
      max_precision, ranges, true);

  validate_compressor_step_contents(
      input_bf16, position, compressor_in, params.compressor, compressor_out,
      work.compressor, work.latent_bf16.first(size.head_dim), nullptr,
      {size.d, size.head_dim}, compressor_precision);
  validate_compressed_kv_contents(
      work.latent_bf16.first(size.head_dim), position, params.compressed_kv,
      work.compressed_kv, work.new_rows, nullptr,
      {size.head_dim, size.index_head_dim}, max_precision, false);
  validate_compressed_attention_view_contents(
      input_bf16, position, history, params.attention, work.attention,
      work.hidden_bf16.first(size.d),
      work.current_kv_bf16.first(size.head_dim), nullptr, shape,
      max_precision);

  run_compressor_step(input_bf16, position, compressor_in, params.compressor,
                      compressor_out, work.compressor,
                      work.latent_bf16.first(size.head_dim), nullptr,
                      {size.d, size.head_dim}, compressor_precision);
  if (size.completes) {
    run_compressed_kv(work.latent_bf16.first(size.head_dim), position,
                      params.compressed_kv, work.compressed_kv,
                      work.new_rows, nullptr,
                      {size.head_dim, size.index_head_dim}, max_precision);
  }
  run_compressed_attention_view(
      input_bf16, position, history, params.attention, work.attention,
      work.hidden_bf16.first(size.d),
      work.current_kv_bf16.first(size.head_dim), nullptr, shape,
      max_precision);

  commit(state, work, observation, selected_out, publish, hidden_out,
         current_kv_out, size);
  state.next_position = position + 1u;
  return {position, size.visible,
          publish ? selected_out.first(size.selected)
                  : std::span<const std::int32_t>{}};
}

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
