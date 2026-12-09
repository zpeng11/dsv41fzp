#include "ratio1_reuse_block.h"

#include "../attn/ratio1_reuse_attention_detail.h"
#include "../attn/ratio1_reuse_attention_runtime_detail.h"
#include "../attn/ratio1_reuse_attention_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "ratio1_reuse_block_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

// P0067 single-token ratio-1 Reuse complete block. Both half-layer shapes and
// capacities and the Attention history window are checked before any payload is
// inspected, then all external payloads are checked before evaluation.
// Attention runs uncommitted into the block's only new temporary; FFN writes the
// formal final residual last, and only then are the state advance and current-KV
// copy published.
namespace df::block {
namespace {

using Shape = df::attn::detail::Ratio1ReuseAttentionShape;

constexpr const char* kCapacity = "ratio1 reuse block capacity is too small";
constexpr const char* kShape = "ratio1 reuse block shape does not match the model";
constexpr const char* kExperts =
    "ratio1 reuse block expert count must equal the shape";
constexpr const char* kIntermediate =
    "ratio1 reuse block expert intermediate dimension must equal I";

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  if (values.size() < required) {
    throw std::invalid_argument(kCapacity);
  }
}

struct Counts {
  std::size_t d, length, head_dim;
};

Counts validate_metadata(std::span<const std::uint16_t> residual,
                         std::span<const std::uint32_t> incoming_pre,
                         std::uint32_t position,
                         const df::attn::Ratio1ReuseAttentionRuntimeState& state,
                         const Ratio1ReuseBlockParams& params,
                         const Ratio1ReuseBlockWorkspace& work,
                         const Ratio1ReuseBlockBuffers& out,
                         const detail::Ratio1ReuseBlockTrace* trace, Shape shape,
                         std::size_t intermediate, std::size_t expert_count) {
  if (shape.d == 0 ||
      shape.d > (std::size_t{1} << 24) / df::core::kMhcCopies) {
    throw std::invalid_argument(kShape);
  }
  const std::span<const df::core::RoutedExpert> experts = params.ffn.experts;
  if (!experts.empty() && experts.data() == nullptr) {
    throw std::invalid_argument("ratio1 reuse block expert descriptor table is null");
  }
  if (expert_count == 0 || experts.size() != expert_count) {
    throw std::invalid_argument(kExperts);
  }
  if (params.ffn.gate.n != expert_count) {
    throw std::invalid_argument(
        "ratio1 reuse block gate N must equal the expert count");
  }
  if (intermediate == 0 || experts.front().w1.n != intermediate ||
      params.ffn.shared_w1.n != intermediate) {
    throw std::invalid_argument(kIntermediate);
  }

  const df::attn::Ratio1ReuseAttentionSublayerBuffers attention_out{
      work.attention_residual_bf16, out.current_kv_bf16};
  const df::attn::detail::Ratio1ReuseAttentionSublayerCounts attention =
      df::attn::detail::validate_ratio1_reuse_attention_sublayer_metadata(
          residual, incoming_pre, position, state, params.attention,
          work.attention, attention_out, nullptr, shape);

  const df::core::detail::FfnShape ffn =
      df::core::detail::validate_ffn_shapes(params.ffn, work.ffn, out.residual_bf16);
  if (ffn.d != attention.d || ffn.length != attention.length ||
      ffn.intermediate != intermediate) {
    throw std::invalid_argument(
        "ratio1 reuse block FFN dimensions must equal D and I");
  }
  if (trace != nullptr) {
    require_capacity(trace->attention_residual_bf16, attention.length);
    require_capacity(trace->attention_pre_bits, df::core::kMhcCopies);
  }
  return {attention.d, attention.length, shape.head_dim};
}

// The Reuse sublayer preflight checks the Attention component shapes, the
// history window and the sublayer workspace capacities.
void check_attention(
    std::uint32_t position,
    const df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, const Ratio1ReuseBlockParams& params,
    const Ratio1ReuseBlockWorkspace& work, const Counts& counts, Shape shape,
    unsigned max_precision) {
  df::attn::detail::preflight_ratio1_reuse_attention_sublayer(
      position, state, shared, selection, params.attention, work.attention,
      work.attention_residual_bf16.first(counts.length), shape, max_precision);
}

}  // namespace

namespace detail {

void validate_ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection,
    const Ratio1ReuseBlockParams& params, const Ratio1ReuseBlockWorkspace& work,
    const Ratio1ReuseBlockBuffers& out,
    const Ratio1ReuseBlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  const Counts counts = validate_metadata(
      residual, incoming_pre, position, state, params, work, out, trace, shape,
      intermediate, expert_count);
  check_attention(position, state, shared, selection, params, work, counts,
                  shape, max_precision);

  df::attn::detail::validate_ratio1_reuse_attention_sublayer_contents(
      residual, incoming_pre, position, state, shared, selection,
      params.attention, work.attention, shape, max_precision);
  df::core::detail::validate_ffn_parameter_contents(params.ffn);
}

// Pure numeric core for a binding already accepted by validate and a state at
// `position`; it computes, commits and publishes without repeating shape or
// weight checks.
Ratio1ReuseBlockResult run_ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out,
    const Ratio1ReuseBlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision,
    std::optional<std::size_t> local_rows_override) {
  (void)intermediate;
  (void)expert_count;
  const std::size_t length = df::core::kMhcCopies * shape.d;
  const auto attention_residual = work.attention_residual_bf16.first(length);
  std::array<std::uint32_t, df::core::kMhcCopies> future_pre{};
  df::attn::detail::evaluate_ratio1_reuse_attention_sublayer_uncommitted(
      residual, incoming_pre, position, state, shared, selection,
      params.attention, work.attention, attention_residual,
      std::span<std::uint32_t>(future_pre), shape, max_precision,
      local_rows_override);

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre = df::core::ffn(
      attention_residual,
      std::span<const std::uint32_t>(future_pre.data(), df::core::kMhcCopies),
      params.ffn, work.ffn, out.residual_bf16.first(length));

  df::attn::detail::commit_ratio1_reuse_attention_sublayer(
      state, work.attention.attention, shape, position, out.current_kv_bf16,
      local_rows_override);
  if (trace != nullptr) {
    std::copy_n(attention_residual.begin(), length,
                trace->attention_residual_bf16.begin());
    std::copy_n(future_pre.begin(), df::core::kMhcCopies,
                trace->attention_pre_bits.begin());
  }
  return {next_pre, out.current_kv_bf16.first(shape.head_dim)};
}

namespace {

// The complete Block keeps the validated precheck and the numeric core in one
// call; the session may separate them because its binding is validated once.
Ratio1ReuseBlockResult evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out,
    const Ratio1ReuseBlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  validate_ratio1_reuse_block_step(
      residual, incoming_pre, position, state, shared, selection, params, work,
      out, trace, shape, intermediate, expert_count, max_precision);
  return run_ratio1_reuse_block_step(
      residual, incoming_pre, position, state, shared, selection, params, work,
      out, trace, shape, intermediate, expert_count, max_precision);
}

}  // namespace

Ratio1ReuseBlockResult evaluate_ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out,
    const Ratio1ReuseBlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  return evaluate(residual, incoming_pre, position, state, shared, selection,
                  params, work, out, trace, shape, intermediate, expert_count,
                  max_precision);
}

Ratio1ReuseBlockResult trace_ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out,
    Ratio1ReuseBlockTrace trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  const Ratio1ReuseBlockTrace snapshot = trace;
  return evaluate(residual, incoming_pre, position, state, shared, selection,
                  params, work, out, &snapshot, shape, intermediate,
                  expert_count, max_precision);
}

}  // namespace detail

Ratio1ReuseBlockResult ratio1_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1ReuseAttentionRuntimeState& state,
    df::attn::Ratio1ReuseAttentionSharedHistory shared,
    df::attn::Ratio1ReuseSelection selection, Ratio1ReuseBlockParams params,
    Ratio1ReuseBlockWorkspace work, Ratio1ReuseBlockBuffers out) {
  return detail::evaluate_ratio1_reuse_block_step(
      residual, incoming_pre, position, state, shared, selection, params, work,
      out);
}

}  // namespace df::block
