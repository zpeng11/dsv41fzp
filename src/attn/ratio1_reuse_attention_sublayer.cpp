#include "ratio1_reuse_attention_sublayer.h"

#include "../profile.h"
#include "compressed_attention_core.h"
#include "ratio1_reuse_attention_sublayer_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

// P0066 single-token ratio-1 Reuse residual sublayer: hc_mixes, hc_pre, RMSNorm,
// the Reuse runtime step and hc_post. Each stage checks the encodings it
// consumes; the normalized input and the attention hidden are rejected when
// nonfinite. P0067 exposes the Block entry's preflight, uncommitted evaluation
// and commit seams.
namespace df::attn {
namespace {

constexpr const char* kCapacity = "ratio1 reuse sublayer capacity is too small";
constexpr const char* kShape = "ratio1 reuse sublayer shape does not match the model";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(left, right,
      "ratio1 reuse sublayer count overflows size_t");
}

template <class T>
void capacity(std::span<T> values, std::size_t used) {
  if (values.size() < used) throw std::invalid_argument(kCapacity);
}

Ratio1ReuseAttentionHistory history(
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, std::uint32_t position,
    detail::Ratio1ReuseAttentionShape shape,
    std::optional<std::size_t> local_rows_override = std::nullopt) {
  const std::size_t max_local =
      std::min<std::size_t>(position, kRatio1ReuseAttentionWindow - 1);
  if (local_rows_override.has_value()) {
    assert(*local_rows_override <= max_local);
  }
  const std::size_t local = local_rows_override.value_or(max_local);
  return {state.swa_bf16.first(product(local, shape.head_dim)),
          shared.main_packed, shared.main_scales};
}

// Collapses and normalizes the residual, runs the attention through `runtime`
// and writes hc_post into `attention_residual`; returns the next pre mix.
template <class Runtime>
std::array<std::uint32_t, df::core::kMhcCopies> run(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    std::span<std::uint16_t> attention_residual,
    detail::Ratio1ReuseAttentionShape shape, Runtime runtime) {
  const std::size_t length = df::core::kMhcCopies * shape.d;
  assert(residual.size() == length &&
         incoming_pre.size() == df::core::kMhcCopies &&
         attention_residual.size() >= length);
  const auto collapsed = work.collapsed_bf16.first(shape.d);
  const auto normalized = work.normalized_bf16.first(shape.d);
  const df::core::HcMixes mixes = df::core::hc_mixes(residual, params.hc);
  df::core::hc_pre(residual, incoming_pre,
      {work.pre.collapsed_bits.first(shape.d)}, collapsed);
  df::core::rms_norm(collapsed, params.norm_weight,
      {work.norm.normalized_bits.first(shape.d),
       work.norm.weighted_bits.first(shape.d)}, normalized);
  detail::require_finite_bf16(normalized,
                              "ratio1 reuse sublayer normalized must be finite");
  {
    profile::Scope scope(profile::Component::attention_body);
    runtime(normalized);
  }
  const auto hidden = work.attention.hidden_bf16.first(shape.d);
  detail::require_finite_bf16(hidden, "ratio1 reuse sublayer hidden must be finite");
  df::core::hc_post(hidden, residual, mixes.post_bits, mixes.comb_bits,
      {work.post.expanded_bits.first(length), work.post.mixed_bits.first(length),
       work.post.merged_bits.first(length)}, attention_residual.first(length));
  return mixes.pre_bits;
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
  assert(out.current_kv_bf16.size() >= shape.head_dim);
  const auto current_kv = out.current_kv_bf16.first(shape.head_dim);
  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre = run(
      residual, incoming_pre, params, work, out.residual_bf16, shape,
      [&](std::span<const std::uint16_t> normalized) {
        evaluate_ratio1_reuse_attention_step(
            normalized, position, state, shared, selection, params.attention,
            work.attention, work.attention.hidden_bf16, current_kv, shape,
            max_precision);
      });
  if (trace != nullptr) {
    assert(trace->collapsed_bf16.size() >= shape.d &&
           trace->normalized_bf16.size() >= shape.d &&
           trace->attention_hidden_bf16.size() >= shape.d);
    std::copy_n(work.collapsed_bf16.begin(), shape.d,
                trace->collapsed_bf16.begin());
    std::copy_n(work.normalized_bf16.begin(), shape.d,
                trace->normalized_bf16.begin());
    std::copy_n(work.attention.hidden_bf16.begin(), shape.d,
                trace->attention_hidden_bf16.begin());
  }
  return {next_pre, current_kv};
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
  if (shape.d == 0 || shape.d > (std::size_t{1} << 24) / df::core::kMhcCopies ||
      params.hc.dim != shape.d) throw std::invalid_argument(kShape);
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  if (residual.size() != length || incoming_pre.size() != df::core::kMhcCopies ||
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
  if (position >= df::core::kRopeContext || state.next_position != position) {
    throw std::invalid_argument("ratio1 reuse sublayer position does not match progress");
  }
  const std::size_t next = std::min<std::size_t>(position + 1u,
      kRatio1ReuseAttentionWindow - 1);
  capacity(state.swa_bf16, product(next, shape.head_dim));
  return {shape.d, length};
}

void preflight_ratio1_reuse_attention_sublayer(
    std::uint32_t position, const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    std::span<std::uint16_t> attention_residual,
    Ratio1ReuseAttentionShape shape, unsigned max_precision) {
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  const auto normalized = work.normalized_bf16.first(shape.d);
  capacity(attention_residual, length);
  capacity(work.attention.hidden_bf16, shape.d);
  capacity(work.attention.current_kv_bf16, shape.head_dim);
  preflight_ratio1_reuse_attention_metadata(
      normalized, position, history(state, shared, position, shape), selection,
      params.attention, work.attention,
      work.attention.hidden_bf16.first(shape.d),
      work.attention.current_kv_bf16.first(shape.head_dim), shape,
      max_precision);
  capacity(work.pre.collapsed_bits, shape.d);
  capacity(work.norm.normalized_bits, shape.d);
  capacity(work.norm.weighted_bits, shape.d);
  capacity(work.post.expanded_bits, length);
  capacity(work.post.mixed_bits, length);
  capacity(work.post.merged_bits, length);
  capacity(work.collapsed_bf16, shape.d);
}

void validate_ratio1_reuse_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    const Ratio1ReuseAttentionSublayerParams& params,
    const Ratio1ReuseAttentionSublayerWorkspace& work,
    Ratio1ReuseAttentionShape shape, unsigned max_precision) {
  require_finite_bf16(residual, "ratio1 reuse sublayer residual must be finite");
  require_finite_fp32(incoming_pre, "ratio1 reuse sublayer pre must be finite");
  require_finite_fp32(params.hc.fn_bits, "ratio1 reuse sublayer hc fn must be finite");
  require_finite_fp32(params.hc.scale_bits, "ratio1 reuse sublayer hc scale must be finite");
  require_finite_fp32(params.hc.base_bits, "ratio1 reuse sublayer hc base must be finite");
  require_finite_bf16(params.norm_weight, "ratio1 reuse sublayer norm must be finite");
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
    unsigned max_precision, std::optional<std::size_t> local_rows_override) {
  assert(next_pre.size() >= df::core::kMhcCopies);
  const std::array<std::uint32_t, df::core::kMhcCopies> pre = run(
      residual, incoming_pre, params, work, attention_residual, shape,
      [&](std::span<const std::uint16_t> normalized) {
        evaluate_ratio1_reuse_attention(
            normalized, position,
            history(state, shared, position, shape, local_rows_override),
            selection, params.attention, work.attention,
            work.attention.hidden_bf16, work.attention.current_kv_bf16,
            nullptr, shape, max_precision, local_rows_override);
      });
  std::copy_n(pre.begin(), df::core::kMhcCopies, next_pre.begin());
}

void commit_ratio1_reuse_attention_sublayer(
    Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionWorkspace& work,
    Ratio1ReuseAttentionShape shape, std::uint32_t position,
    std::span<std::uint16_t> current_kv,
    std::optional<std::size_t> local_rows_override) {
  assert(current_kv.size() >= shape.head_dim);
  advance_ratio1_reuse_runtime_window(state, work.current_kv_bf16,
                                      shape.head_dim, position,
                                      local_rows_override);
  std::copy_n(work.current_kv_bf16.begin(), shape.head_dim,
              current_kv.begin());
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
