#include "ratio1_attention_sublayer.h"

#include "../profile.h"
#include "compressed_attention_core.h"
#include "ratio1_attention_sublayer_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

// P0064 single-token ratio-1 Full residual sublayer: hc_mixes, hc_pre, RMSNorm,
// the Full runtime step and hc_post. Each stage checks the encodings it
// consumes; the normalized input and the attention hidden are rejected when
// nonfinite.
namespace df::attn {
namespace {

constexpr const char* kCapacity = "ratio1 sublayer capacity is too small";
constexpr const char* kShape = "ratio1 sublayer shape does not match the model";
constexpr const char* kCount = "ratio1 sublayer count overflows size_t";

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(kCount);
  }
  return left * right;
}

template <class T>
void require_capacity(std::span<T> values, std::size_t count) {
  if (values.size() < count) {
    throw std::invalid_argument(kCapacity);
  }
}

// Collapses and normalizes the residual, runs the attention through `runtime`
// and writes hc_post into `attention_residual`; returns the next pre mix.
template <class Runtime>
std::array<std::uint32_t, df::core::kMhcCopies> run(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params,
    const Ratio1AttentionSublayerWorkspace& work,
    std::span<std::uint16_t> attention_residual,
    detail::Ratio1AttentionShape shape, Runtime runtime) {
  const std::size_t length = df::core::kMhcCopies * shape.d;
  assert(residual.size() == length &&
         incoming_pre.size() == df::core::kMhcCopies &&
         attention_residual.size() >= length);
  const auto normalized = work.normalized_bf16.first(shape.d);
  const auto collapsed = work.collapsed_bf16.first(shape.d);
  const df::core::HcMixes mixes = df::core::hc_mixes(residual, params.hc);
  df::core::hc_pre(residual, incoming_pre,
                   df::core::HcPreWorkspace{
                       work.pre.collapsed_bits.first(shape.d)},
                   collapsed);
  df::core::rms_norm(
      collapsed, params.norm_weight,
      df::core::RmsNormWorkspace{
          work.norm.normalized_bits.first(shape.d),
          work.norm.weighted_bits.first(shape.d)},
      normalized);
  detail::require_finite_bf16(
      normalized, "ratio1 sublayer requires finite normalized BF16");
  const std::span<const std::uint16_t> hidden = [&] {
    profile::Scope scope(profile::Component::attention_body);
    return runtime(normalized);
  }();
  detail::require_finite_bf16(
      hidden, "ratio1 sublayer requires finite attention hidden BF16");
  df::core::hc_post(
      hidden, residual, mixes.post_bits, mixes.comb_bits,
      df::core::HcPostWorkspace{
          work.post.expanded_bits.first(length),
          work.post.mixed_bits.first(length),
          work.post.merged_bits.first(length)},
      attention_residual.first(length));
  return mixes.pre_bits;
}

}  // namespace

namespace detail {

Ratio1AttentionSublayerResult evaluate_ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out,
    const Ratio1AttentionSublayerTrace* trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  const Ratio1AttentionBuffers attention_out{
      work.attention.staged.hidden_bf16, out.current_kv_bf16, out.selected,
      out.candidate_blocks};
  Ratio1AttentionResult attention{};
  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre = run(
      residual, incoming_pre, params, work, out.residual_bf16, shape,
      [&](std::span<const std::uint16_t> normalized) {
        attention = evaluate_ratio1_attention_step(
            normalized, position, state, params.attention, work.attention,
            attention_out, nullptr, shape, max_precision);
        return attention.hidden_bf16;
      });
  if (trace != nullptr) {
    assert(trace->collapsed_bf16.size() >= shape.d &&
           trace->normalized_bf16.size() >= shape.d &&
           trace->attention_hidden_bf16.size() >= shape.d);
    std::copy_n(work.collapsed_bf16.begin(), shape.d,
                trace->collapsed_bf16.begin());
    std::copy_n(work.normalized_bf16.begin(), shape.d,
                trace->normalized_bf16.begin());
    std::copy_n(attention.hidden_bf16.begin(), shape.d,
                trace->attention_hidden_bf16.begin());
  }
  return {next_pre, attention.current_kv_bf16, attention.selection};
}

Ratio1AttentionSublayerResult trace_ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out,
    Ratio1AttentionSublayerTrace trace, Ratio1AttentionShape shape,
    unsigned max_precision) {
  return evaluate_ratio1_attention_sublayer_step(
      residual, incoming_pre, position, state, params, work, out, &trace, shape,
      max_precision);
}

Ratio1AttentionSublayerCounts validate_ratio1_attention_sublayer_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params,
    const Ratio1AttentionSublayerWorkspace& work,
    const Ratio1AttentionSublayerBuffers& out,
    const Ratio1AttentionSublayerTrace* trace, Ratio1AttentionShape shape) {
  if (shape.d == 0 || shape.d > ((std::size_t{1} << 24) / df::core::kMhcCopies)) {
    throw std::invalid_argument(kShape);
  }
  if (params.hc.dim != shape.d) {
    throw std::invalid_argument("ratio1 sublayer hc dim must equal D");
  }
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  if (residual.size() != length) {
    throw std::invalid_argument("ratio1 sublayer residual length must be H*D");
  }
  if (incoming_pre.size() != df::core::kMhcCopies) {
    throw std::invalid_argument("ratio1 sublayer incoming pre length must be H");
  }
  if (params.norm_weight.size() != shape.d) {
    throw std::invalid_argument("ratio1 sublayer norm weight length must be D");
  }
  if (params.hc.scale_bits.size() != 3 ||
      params.hc.base_bits.size() != df::core::kMhcMixCount) {
    throw std::invalid_argument("ratio1 sublayer mHC scale or base shape is invalid");
  }
  if (params.hc.fn_bits.size() !=
      product(df::core::kMhcMixCount, length)) {
    throw std::invalid_argument(
        "ratio1 sublayer mHC projection length must be (2+H)*H*H*D");
  }
  require_capacity(work.pre.collapsed_bits, shape.d);
  require_capacity(work.norm.normalized_bits, shape.d);
  require_capacity(work.norm.weighted_bits, shape.d);
  require_capacity(work.post.expanded_bits, length);
  require_capacity(work.post.mixed_bits, length);
  require_capacity(work.post.merged_bits, length);
  require_capacity(work.collapsed_bf16, shape.d);
  require_capacity(work.normalized_bf16, shape.d);
  require_capacity(out.residual_bf16, length);
  if (trace != nullptr) {
    require_capacity(trace->collapsed_bf16, shape.d);
    require_capacity(trace->normalized_bf16, shape.d);
    require_capacity(trace->attention_hidden_bf16, shape.d);
  }
  return {shape.d, length};
}

void validate_ratio1_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params) {
  require_finite_bf16(residual, "ratio1 sublayer requires finite residual BF16");
  require_finite_fp32(incoming_pre,
                      "ratio1 sublayer requires finite incoming pre FP32");
  require_finite_fp32(params.hc.fn_bits,
                      "ratio1 sublayer requires finite mHC projection FP32");
  require_finite_fp32(params.hc.scale_bits,
                      "ratio1 sublayer requires finite mHC scale FP32");
  require_finite_fp32(params.hc.base_bits,
                      "ratio1 sublayer requires finite mHC base FP32");
  require_finite_bf16(params.norm_weight,
                      "ratio1 sublayer requires finite norm weight BF16");
}

void evaluate_ratio1_attention_sublayer_uncommitted(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint32_t> next_pre, Ratio1AttentionShape shape,
    unsigned max_precision, std::optional<std::size_t> local_rows_override) {
  assert(next_pre.size() >= df::core::kMhcCopies);
  const std::array<std::uint32_t, df::core::kMhcCopies> pre = run(
      residual, incoming_pre, params, work, attention_residual, shape,
      [&](std::span<const std::uint16_t> normalized) {
        run_ratio1_runtime_uncommitted(normalized, position, state,
                                       params.attention, work.attention, shape,
                                       max_precision, local_rows_override);
        return std::span<const std::uint16_t>(
            work.attention.staged.hidden_bf16.first(shape.d));
      });
  std::copy_n(pre.begin(), df::core::kMhcCopies, next_pre.begin());
}

}  // namespace detail

Ratio1AttentionSublayerResult ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out) {
  return detail::evaluate_ratio1_attention_sublayer_step(
      residual, incoming_pre, position, state, params, work, out);
}

}  // namespace df::attn
