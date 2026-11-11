#include "df/attn/ratio1_reuse_attention_sublayer.h"

#include "compressed_attention_core.h"
#include "ratio1_reuse_attention_sublayer_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0066 joint external preflight and one Reuse residual evaluation. P0067
// exposes the preflight, uncommitted evaluation and no-fail commit as private
// seams so a complete Block can delay the state advance and current-KV copy
// until FFN has written the final residual.
namespace df::attn {
namespace {

constexpr const char* kOverlap = "ratio1 reuse sublayer storage ranges overlap";
constexpr const char* kCapacity = "ratio1 reuse sublayer capacity is too small";
constexpr const char* kShape = "ratio1 reuse sublayer shape does not match the model";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(left, right,
      "ratio1 reuse sublayer count overflows size_t");
}

template <class T>
void capacity(std::span<T> values, std::size_t used) {
  (void)detail::checked_byte_range(values, kCapacity);
  if (values.size() < used) throw std::invalid_argument(kCapacity);
}

void check_metadata(std::span<const std::uint16_t> residual,
                    std::span<const std::uint32_t> incoming,
                    const Ratio1ReuseAttentionSublayerParams& params,
                    const Ratio1ReuseAttentionSublayerWorkspace& work,
                    const Ratio1ReuseAttentionSublayerBuffers& out,
                    const detail::Ratio1ReuseAttentionSublayerTrace* trace,
                    detail::Ratio1ReuseAttentionShape shape) {
  if (shape.d == 0 || shape.d > (std::size_t{1} << 24) / df::core::kMhcCopies ||
      params.hc.dim != shape.d) throw std::invalid_argument(kShape);
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  if (residual.size() != length || incoming.size() != df::core::kMhcCopies ||
      params.norm_weight.size() != shape.d || params.hc.scale_bits.size() != 3 ||
      params.hc.base_bits.size() != df::core::kMhcMixCount ||
      params.hc.fn_bits.size() != product(df::core::kMhcMixCount, length)) {
    throw std::invalid_argument(kShape);
  }
  capacity(work.pre.collapsed_bits, shape.d);
  capacity(work.norm.normalized_bits, shape.d);
  capacity(work.norm.weighted_bits, shape.d);
  capacity(work.post.expanded_bits, length);
  capacity(work.post.mixed_bits, length);
  capacity(work.post.merged_bits, length);
  capacity(work.collapsed_bf16, shape.d);
  capacity(work.normalized_bf16, shape.d);
  capacity(out.residual_bf16, length);
  capacity(out.current_kv_bf16, shape.head_dim);
  if (trace != nullptr) {
    capacity(trace->collapsed_bf16, shape.d);
    capacity(trace->normalized_bf16, shape.d);
    capacity(trace->attention_hidden_bf16, shape.d);
  }
}

void check_contents(std::span<const std::uint16_t> residual,
                    std::span<const std::uint32_t> incoming,
                    const Ratio1ReuseAttentionSublayerParams& params) {
  detail::require_finite_bf16(residual, "ratio1 reuse sublayer residual must be finite");
  detail::require_finite_fp32(incoming, "ratio1 reuse sublayer pre must be finite");
  detail::require_finite_fp32(params.hc.fn_bits, "ratio1 reuse sublayer hc fn must be finite");
  detail::require_finite_fp32(params.hc.scale_bits, "ratio1 reuse sublayer hc scale must be finite");
  detail::require_finite_fp32(params.hc.base_bits, "ratio1 reuse sublayer hc base must be finite");
  detail::require_finite_bf16(params.norm_weight, "ratio1 reuse sublayer norm must be finite");
}

Ratio1ReuseAttentionHistory history(
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, std::uint32_t position,
    detail::Ratio1ReuseAttentionShape shape) {
  const std::size_t local = std::min<std::size_t>(position,
      kRatio1ReuseAttentionWindow - 1);
  return {state.swa_bf16.first(product(local, shape.head_dim)),
          shared.main_packed, shared.main_scales};
}

}  // namespace

namespace detail {

Ratio1ReuseAttentionSublayerCounts
validate_ratio1_reuse_attention_sublayer_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    const Ratio1ReuseAttentionSublayerBuffers& out,
    const Ratio1ReuseAttentionSublayerTrace* trace,
    Ratio1ReuseAttentionShape shape) {
  check_metadata(residual, incoming_pre, params, work, out, trace, shape);
  if (position >= df::core::kRopeContext || state.next_position != position) {
    throw std::invalid_argument("ratio1 reuse sublayer position does not match progress");
  }
  const std::size_t next = std::min<std::size_t>(position + 1u,
      kRatio1ReuseAttentionWindow - 1);
  capacity(state.swa_bf16, product(next, shape.head_dim));
  return {shape.d, product(df::core::kMhcCopies, shape.d)};
}

void preflight_ratio1_reuse_attention_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint16_t> current_kv,
    const Ratio1ReuseAttentionSublayerTrace* trace,
    Ratio1ReuseAttentionShape shape, unsigned max_precision,
    RangeCollector& ranges, bool residual_is_output) {
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  const auto normalized = work.normalized_bf16.first(shape.d);
  ranges.add_protected(
      std::span<const Ratio1ReuseAttentionRuntimeState>(&state, 1), kOverlap);
  ranges.add_state_full(state.swa_bf16, kOverlap);
  ranges.add_strict_output(current_kv, kOverlap);
  if (residual_is_output) {
    ranges.add_strict_output(attention_residual, kOverlap);
  } else {
    ranges.add_write(attention_residual, length, kOverlap);
  }
  if (trace != nullptr) {
    ranges.add_strict_observation(trace->collapsed_bf16, kOverlap);
    ranges.add_strict_observation(trace->normalized_bf16, kOverlap);
    ranges.add_strict_observation(trace->attention_hidden_bf16, kOverlap);
  }
  const ByteRange window = checked_byte_range(state.swa_bf16, kOverlap);
  const auto read = [&](auto values) {
    const ByteRange value = checked_byte_range(values, kOverlap);
    if (overlaps(value, window)) throw std::invalid_argument(kOverlap);
    ranges.add_read(values, kOverlap);
  };
  read(residual);
  read(incoming_pre);
  read(params.hc.fn_bits);
  read(params.hc.scale_bits);
  read(params.hc.base_bits);
  read(params.norm_weight);
  read(shared.main_packed);
  read(shared.main_scales);
  read(selection.selected);
  const auto& projection = params.attention.projection;
  read(projection.q_norm_weight);
  read(projection.kv_norm_weight);
  read(projection.wq_a.w_codes);
  read(projection.wq_a.scale_b);
  read(projection.wq_b.w_codes);
  read(projection.wq_b.scale_b);
  read(projection.wkv.w_codes);
  read(projection.wkv.scale_b);
  read(params.attention.output_projection.wo_a.weight_bf16);
  read(params.attention.output_projection.wo_b.w_codes);
  read(params.attention.output_projection.wo_b.scale_b);
  read(params.attention.sink);
  capacity(work.attention.hidden_bf16, shape.d);
  capacity(work.attention.current_kv_bf16, shape.head_dim);
  preflight_ratio1_reuse_attention_metadata(
      normalized, position, history(state, shared, position, shape), selection,
      params.attention, work.attention,
      work.attention.hidden_bf16.first(shape.d),
      work.attention.current_kv_bf16.first(shape.head_dim), nullptr, shape,
      max_precision, ranges, true, true);
  ranges.add_write(work.pre.collapsed_bits, shape.d, kOverlap);
  ranges.add_write(work.norm.normalized_bits, shape.d, kOverlap);
  ranges.add_write(work.norm.weighted_bits, shape.d, kOverlap);
  ranges.add_write(work.post.expanded_bits, length, kOverlap);
  ranges.add_write(work.post.mixed_bits, length, kOverlap);
  ranges.add_write(work.post.merged_bits, length, kOverlap);
  ranges.add_write(work.collapsed_bf16, shape.d, kOverlap);
}

void validate_ratio1_reuse_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    Ratio1ReuseAttentionShape shape, unsigned max_precision) {
  check_contents(residual, incoming_pre, params);
  validate_ratio1_reuse_attention_contents(
      work.normalized_bf16.first(shape.d), position,
      history(state, shared, position, shape), selection, params.attention,
      shape, max_precision, true);
}

void evaluate_ratio1_reuse_attention_sublayer_uncommitted(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint32_t> next_pre, Ratio1ReuseAttentionShape shape,
    unsigned max_precision) {
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  capacity(attention_residual, length);
  capacity(next_pre, df::core::kMhcCopies);
  const auto collapsed = work.collapsed_bf16.first(shape.d);
  const auto normalized = work.normalized_bf16.first(shape.d);
  const df::core::HcMixes mixes = df::core::hc_mixes(residual, params.hc);
  df::core::hc_pre(residual, incoming_pre,
      {work.pre.collapsed_bits.first(shape.d)}, collapsed);
  df::core::rms_norm(collapsed, params.norm_weight,
      {work.norm.normalized_bits.first(shape.d),
       work.norm.weighted_bits.first(shape.d)}, normalized);
  require_finite_bf16(normalized, "ratio1 reuse sublayer normalized must be finite");
  run_ratio1_reuse_attention_uncommitted(
      normalized, position, history(state, shared, position, shape), selection,
      params.attention, work.attention, shape, max_precision);
  const auto hidden = work.attention.hidden_bf16.first(shape.d);
  require_finite_bf16(hidden, "ratio1 reuse sublayer hidden must be finite");
  df::core::hc_post(hidden, residual, mixes.post_bits, mixes.comb_bits,
      {work.post.expanded_bits.first(length), work.post.mixed_bits.first(length),
       work.post.merged_bits.first(length)}, attention_residual.first(length));
  std::copy_n(mixes.pre_bits.begin(), df::core::kMhcCopies, next_pre.begin());
}

void commit_ratio1_reuse_attention_sublayer(
    Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionWorkspace& work,
    Ratio1ReuseAttentionShape shape, std::uint32_t position,
    std::span<std::uint16_t> current_kv) {
  capacity(current_kv, shape.head_dim);
  commit_ratio1_reuse_runtime_state(state, work, shape, position);
  std::copy_n(work.current_kv_bf16.begin(), shape.head_dim,
              current_kv.begin());
}

Ratio1ReuseAttentionSublayerResult evaluate_ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out,
    const Ratio1ReuseAttentionSublayerTrace* trace,
    Ratio1ReuseAttentionShape shape, unsigned max_precision) {
  const Ratio1ReuseAttentionRuntimeState snapshot = state;
  const Ratio1ReuseAttentionSublayerTrace observation =
      trace != nullptr ? *trace : Ratio1ReuseAttentionSublayerTrace{};
  const auto* observed = trace != nullptr ? &observation : nullptr;
  (void)validate_ratio1_reuse_attention_sublayer_metadata(
      residual, incoming_pre, position, snapshot, params, work, out, observed,
      shape);
  RangeCollector ranges;
  preflight_ratio1_reuse_attention_sublayer(
      residual, incoming_pre, position, snapshot, shared, selection, params,
      work, out.residual_bf16, out.current_kv_bf16, observed, shape,
      max_precision, ranges, true);
  validate_ratio1_reuse_attention_sublayer_contents(
      residual, incoming_pre, position, snapshot, shared, selection, params,
      work, shape, max_precision);
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre{};
  evaluate_ratio1_reuse_attention_sublayer_uncommitted(
      residual, incoming_pre, position, snapshot, shared, selection, params,
      work, out.residual_bf16, next_pre, shape, max_precision);
  commit_ratio1_reuse_attention_sublayer(
      state, work.attention, shape, position, out.current_kv_bf16);
  if (observed != nullptr) {
    std::copy_n(work.collapsed_bf16.begin(), shape.d,
                observation.collapsed_bf16.begin());
    std::copy_n(work.normalized_bf16.begin(), shape.d,
                observation.normalized_bf16.begin());
    std::copy_n(work.attention.hidden_bf16.begin(), shape.d,
                observation.attention_hidden_bf16.begin());
  }
  return {next_pre, out.current_kv_bf16.first(shape.head_dim)};
}

Ratio1ReuseAttentionSublayerResult trace_ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out, Ratio1ReuseAttentionSublayerTrace trace,
    Ratio1ReuseAttentionShape shape, unsigned max_precision) {
  return evaluate_ratio1_reuse_attention_sublayer_step(residual, incoming_pre,
      position, state, shared, selection, params, work, out, &trace, shape,
      max_precision);
}

}  // namespace detail

Ratio1ReuseAttentionSublayerResult ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out) {
  return detail::evaluate_ratio1_reuse_attention_sublayer_step(residual,
      incoming_pre, position, state, shared, selection, params, work, out);
}

}  // namespace df::attn
