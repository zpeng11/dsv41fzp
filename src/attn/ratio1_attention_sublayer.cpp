#include "df/attn/ratio1_attention_sublayer.h"

#include "compressed_attention_core.h"
#include "ratio1_attention_sublayer_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0064 single-token ratio-1 Full residual sublayer. The union preflight covers
// mHC, RMSNorm, the Full runtime and every caller buffer before any caller
// storage is written; the state advance and all formal publications run only
// after the whole numerical path succeeded.
namespace df::attn {
namespace {

using detail::ByteRange;
using detail::RangeCollector;

constexpr const char* kOverlap = "ratio1 sublayer storage ranges overlap";
constexpr const char* kCapacity = "ratio1 sublayer capacity is too small";
constexpr const char* kShape = "ratio1 sublayer shape does not match the model";
constexpr const char* kCount = "ratio1 sublayer count overflows size_t";
constexpr const char* kPrecision =
    "ratio1 sublayer precision must be in [1,12288]";

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(kCount);
  }
  return left * right;
}

template <class T>
void require_capacity(std::span<T> values, std::size_t count) {
  (void)detail::checked_byte_range(values, kCapacity);
  if (values.size() < count) {
    throw std::invalid_argument(kCapacity);
  }
}

void validate_metadata(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       const Ratio1AttentionSublayerParams& params,
                       detail::Ratio1AttentionShape shape) {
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
}

void require_capacity(const Ratio1AttentionSublayerWorkspace& work,
                      const Ratio1AttentionSublayerBuffers& out,
                      const detail::Ratio1AttentionSublayerTrace* trace,
                      detail::Ratio1AttentionShape shape) {
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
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
}

void validate_contents(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       const Ratio1AttentionSublayerParams& params) {
  detail::require_finite_bf16(
      residual, "ratio1 sublayer requires finite residual BF16");
  detail::require_finite_fp32(
      incoming_pre, "ratio1 sublayer requires finite incoming pre FP32");
  detail::require_finite_fp32(
      params.hc.fn_bits, "ratio1 sublayer requires finite mHC projection FP32");
  detail::require_finite_fp32(
      params.hc.scale_bits, "ratio1 sublayer requires finite mHC scale FP32");
  detail::require_finite_fp32(
      params.hc.base_bits, "ratio1 sublayer requires finite mHC base FP32");
  detail::require_finite_bf16(
      params.norm_weight, "ratio1 sublayer requires finite norm weight BF16");
}

// Shared numerical core through hc_post. The caller has already completed the
// union preflight; state stays unmodified here.
std::array<std::uint32_t, df::core::kMhcCopies> run_uncommitted_core(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual, detail::Ratio1AttentionShape shape,
    unsigned max_precision) {
  const std::size_t length = product(df::core::kMhcCopies, shape.d);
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
  run_ratio1_runtime_uncommitted(normalized, position, state, params.attention,
                                 work.attention, shape, max_precision);
  const auto hidden = work.attention.staged.hidden_bf16.first(shape.d);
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
  const Ratio1AttentionSublayerParams params_snapshot = params;
  const Ratio1AttentionSublayerWorkspace work_snapshot = work;
  const Ratio1AttentionSublayerBuffers out_snapshot = out;
  const Ratio1AttentionSublayerTrace trace_snapshot =
      trace != nullptr ? *trace : Ratio1AttentionSublayerTrace{};
  const Ratio1AttentionSublayerTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;

  if (max_precision == 0 || max_precision > 12288) {
    throw std::invalid_argument(kPrecision);
  }
  validate_metadata(residual, incoming_pre, params_snapshot, shape);
  require_capacity(work_snapshot, out_snapshot, observation, shape);

  const std::size_t length = product(df::core::kMhcCopies, shape.d);
  const auto normalized = work_snapshot.normalized_bf16.first(shape.d);
  const Ratio1AttentionRuntimePublished published{
      out_snapshot.current_kv_bf16, out_snapshot.selected,
      out_snapshot.candidate_blocks};

  RangeCollector ranges;
  // normalized is produced into the caller workspace below; the runtime treats
  // it as its step input, so it must stay disjoint from every caller read while
  // the collector checks it against every write.
  preflight_ratio1_runtime_metadata(
      normalized, position, state, params_snapshot.attention,
      work_snapshot.attention, published, nullptr, shape, max_precision, ranges,
      true);

  const std::array<ByteRange, 5> state_full = {
      checked_byte_range(state.compressed.main_packed, kOverlap),
      checked_byte_range(state.compressed.main_scales, kOverlap),
      checked_byte_range(state.compressed.index_packed, kOverlap),
      checked_byte_range(state.compressed.index_scales, kOverlap),
      checked_byte_range(state.swa_bf16, kOverlap)};
  const ByteRange generated_write = checked_byte_range(normalized, kOverlap);
  const auto add_read = [&](auto values) {
    const ByteRange value = checked_byte_range(values, kOverlap);
    for (const ByteRange state_range : state_full) {
      if (overlaps(value, state_range)) {
        throw std::invalid_argument(kOverlap);
      }
    }
    if (overlaps(value, generated_write)) {
      throw std::invalid_argument(kOverlap);
    }
    ranges.add(RangeCollector::kRead, value, kOverlap);
  };
  add_read(residual);
  add_read(incoming_pre);
  add_read(params_snapshot.hc.fn_bits);
  add_read(params_snapshot.hc.scale_bits);
  add_read(params_snapshot.hc.base_bits);
  add_read(params_snapshot.norm_weight);

  ranges.add_write(work_snapshot.pre.collapsed_bits, shape.d, kOverlap);
  ranges.add_write(work_snapshot.norm.normalized_bits, shape.d, kOverlap);
  ranges.add_write(work_snapshot.norm.weighted_bits, shape.d, kOverlap);
  ranges.add_write(work_snapshot.post.expanded_bits, length, kOverlap);
  ranges.add_write(work_snapshot.post.mixed_bits, length, kOverlap);
  ranges.add_write(work_snapshot.post.merged_bits, length, kOverlap);
  ranges.add_write(work_snapshot.collapsed_bf16, shape.d, kOverlap);
  ranges.add_strict_output(out_snapshot.residual_bf16, kOverlap);
  if (observation != nullptr) {
    ranges.add_strict_observation(observation->collapsed_bf16, kOverlap);
    ranges.add_strict_observation(observation->normalized_bf16, kOverlap);
    ranges.add_strict_observation(observation->attention_hidden_bf16, kOverlap);
  }

  validate_contents(residual, incoming_pre, params_snapshot);
  validate_ratio1_runtime_prefix_contents(position, state,
                                          params_snapshot.attention, shape);

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre =
      run_uncommitted_core(residual, incoming_pre, position, state,
                           params_snapshot, work_snapshot,
                           out_snapshot.residual_bf16.first(length), shape,
                           max_precision);

  commit_ratio1_runtime_state(state, work_snapshot.attention, shape, position);
  const CandidateIndexerOutput selection = publish_ratio1_runtime_selection(
      work_snapshot.attention, published, shape, position);
  if (observation != nullptr) {
    std::copy_n(work_snapshot.collapsed_bf16.begin(), shape.d,
                observation->collapsed_bf16.begin());
    std::copy_n(work_snapshot.normalized_bf16.begin(), shape.d,
                observation->normalized_bf16.begin());
    std::copy_n(work_snapshot.attention.staged.hidden_bf16.begin(), shape.d,
                observation->attention_hidden_bf16.begin());
  }
  return {next_pre, out_snapshot.current_kv_bf16.first(shape.head_dim),
          selection};
}

Ratio1AttentionSublayerCounts validate_ratio1_attention_sublayer_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params,
    const Ratio1AttentionSublayerWorkspace& work,
    const Ratio1AttentionSublayerBuffers& out,
    const Ratio1AttentionSublayerTrace* trace, Ratio1AttentionShape shape) {
  validate_metadata(residual, incoming_pre, params, shape);
  require_capacity(work, out, trace, shape);
  return {shape.d, product(df::core::kMhcCopies, shape.d)};
}

void validate_ratio1_attention_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    const Ratio1AttentionSublayerParams& params) {
  validate_contents(residual, incoming_pre, params);
}

void evaluate_ratio1_attention_sublayer_uncommitted(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const Ratio1AttentionRuntimeState& state,
    Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work,
    std::span<std::uint16_t> attention_residual,
    std::span<std::uint32_t> next_pre, Ratio1AttentionShape shape,
    unsigned max_precision) {
  require_capacity(attention_residual, product(df::core::kMhcCopies, shape.d));
  require_capacity(next_pre, df::core::kMhcCopies);
  const std::array<std::uint32_t, df::core::kMhcCopies> pre =
      run_uncommitted_core(residual, incoming_pre, position, state, params, work,
                           attention_residual, shape, max_precision);
  std::copy_n(pre.begin(), df::core::kMhcCopies, next_pre.begin());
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
