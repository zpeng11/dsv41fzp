#include "df/attn/ratio1_reuse_attention_sublayer.h"

#include "compressed_attention_core.h"
#include "ratio1_reuse_attention_sublayer_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0066 joint external preflight and one Reuse residual evaluation. The existing
// attention workspace retains its results until hc_post has written the final
// residual; the remaining state and observation publications cannot fail.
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

void metadata(std::span<const std::uint16_t> residual,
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

void contents(std::span<const std::uint16_t> residual,
              std::span<const std::uint32_t> incoming,
              const Ratio1ReuseAttentionSublayerParams& params) {
  detail::require_finite_bf16(residual, "ratio1 reuse sublayer residual must be finite");
  detail::require_finite_fp32(incoming, "ratio1 reuse sublayer pre must be finite");
  detail::require_finite_fp32(params.hc.fn_bits, "ratio1 reuse sublayer hc fn must be finite");
  detail::require_finite_fp32(params.hc.scale_bits, "ratio1 reuse sublayer hc scale must be finite");
  detail::require_finite_fp32(params.hc.base_bits, "ratio1 reuse sublayer hc base must be finite");
  detail::require_finite_bf16(params.norm_weight, "ratio1 reuse sublayer norm must be finite");
}

}  // namespace

namespace detail {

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
  metadata(residual, incoming_pre, params, work, out, observed, shape);
  if (position >= df::core::kRopeContext || snapshot.next_position != position) {
    throw std::invalid_argument("ratio1 reuse sublayer position does not match progress");
  }
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  const std::size_t local = std::min<std::size_t>(position,
      kRatio1ReuseAttentionWindow - 1);
  const std::size_t next = std::min<std::size_t>(position + 1u,
      kRatio1ReuseAttentionWindow - 1);
  capacity(snapshot.swa_bf16, product(next, shape.head_dim));
  const Ratio1ReuseAttentionHistory history{
      snapshot.swa_bf16.first(product(local, shape.head_dim)),
      shared.main_packed, shared.main_scales};
  const auto normalized = work.normalized_bf16.first(shape.d);
  RangeCollector ranges;
  ranges.add_protected(std::span<const Ratio1ReuseAttentionRuntimeState>(&state, 1), kOverlap);
  ranges.add_state_full(snapshot.swa_bf16, kOverlap);
  ranges.add_strict_output(out.residual_bf16, kOverlap);
  ranges.add_strict_output(out.current_kv_bf16, kOverlap);
  if (observed != nullptr) {
    ranges.add_strict_observation(observation.collapsed_bf16, kOverlap);
    ranges.add_strict_observation(observation.normalized_bf16, kOverlap);
    ranges.add_strict_observation(observation.attention_hidden_bf16, kOverlap);
  }
  const ByteRange window = checked_byte_range(snapshot.swa_bf16, kOverlap);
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
      normalized, position, history, selection, params.attention, work.attention,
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
  contents(residual, incoming_pre, params);
  validate_ratio1_reuse_attention_contents(
      normalized, position, history, selection, params.attention, shape,
      max_precision, true);

  const auto collapsed = work.collapsed_bf16.first(shape.d);
  const df::core::HcMixes mixes = df::core::hc_mixes(residual, params.hc);
  df::core::hc_pre(residual, incoming_pre,
      {work.pre.collapsed_bits.first(shape.d)}, collapsed);
  df::core::rms_norm(collapsed, params.norm_weight,
      {work.norm.normalized_bits.first(shape.d), work.norm.weighted_bits.first(shape.d)},
      normalized);
  require_finite_bf16(normalized, "ratio1 reuse sublayer normalized must be finite");
  run_ratio1_reuse_attention_uncommitted(normalized, position, history, selection,
      params.attention, work.attention, shape, max_precision);
  const auto hidden = work.attention.hidden_bf16.first(shape.d);
  require_finite_bf16(hidden, "ratio1 reuse sublayer hidden must be finite");
  df::core::hc_post(hidden, residual, mixes.post_bits, mixes.comb_bits,
      {work.post.expanded_bits.first(length), work.post.mixed_bits.first(length),
       work.post.merged_bits.first(length)}, out.residual_bf16.first(length));
  commit_ratio1_reuse_runtime_state(state, work.attention, shape, position);
  std::copy_n(work.attention.current_kv_bf16.begin(), shape.head_dim,
              out.current_kv_bf16.begin());
  if (observed != nullptr) {
    std::copy_n(collapsed.begin(), shape.d, observation.collapsed_bf16.begin());
    std::copy_n(normalized.begin(), shape.d, observation.normalized_bf16.begin());
    std::copy_n(hidden.begin(), shape.d, observation.attention_hidden_bf16.begin());
  }
  return {mixes.pre_bits, out.current_kv_bf16.first(shape.head_dim)};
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
