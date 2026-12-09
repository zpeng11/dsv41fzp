#include "ratio1_block.h"

#include "../attn/ratio1_attention_runtime_detail.h"
#include "../attn/ratio1_attention_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "ratio1_block_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

// P0065 single-token ratio-1 Full complete block. Both half-layer shapes and
// capacities and the Attention runtime state are checked before any payload is
// inspected, then all external payloads are checked before evaluation.
// Attention runs uncommitted into the block's only new temporary; FFN writes the
// formal final residual last, and only then are the state advance and
// publications copied.
namespace df::block {
namespace {

using Shape = df::attn::detail::Ratio1AttentionShape;

constexpr const char* kCapacity = "ratio1 block capacity is too small";
constexpr const char* kShape = "ratio1 block shape does not match the model";
constexpr const char* kExperts =
    "ratio1 block expert count must equal the shape";
constexpr const char* kIntermediate =
    "ratio1 block expert intermediate dimension must equal I";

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
                         const Ratio1BlockParams& params,
                         const Ratio1BlockWorkspace& work,
                         const Ratio1BlockBuffers& out,
                         const detail::Ratio1BlockTrace* trace, Shape shape,
                         std::size_t intermediate, std::size_t expert_count) {
  if (shape.d == 0 ||
      shape.d > (std::size_t{1} << 24) / df::core::kMhcCopies) {
    throw std::invalid_argument(kShape);
  }
  const std::span<const df::core::RoutedExpert> experts = params.ffn.experts;
  if (!experts.empty() && experts.data() == nullptr) {
    throw std::invalid_argument("ratio1 block expert descriptor table is null");
  }
  if (expert_count == 0 || experts.size() != expert_count) {
    throw std::invalid_argument(kExperts);
  }
  if (params.ffn.gate.n != expert_count) {
    throw std::invalid_argument("ratio1 block gate N must equal the expert count");
  }
  if (intermediate == 0 || experts.front().w1.n != intermediate ||
      params.ffn.shared_w1.n != intermediate) {
    throw std::invalid_argument(kIntermediate);
  }

  const df::attn::Ratio1AttentionSublayerBuffers attention_out{
      work.attention_residual_bf16, out.current_kv_bf16, out.selected,
      out.candidate_blocks};
  const df::attn::detail::Ratio1AttentionSublayerCounts attention =
      df::attn::detail::validate_ratio1_attention_sublayer_metadata(
          residual, incoming_pre, params.attention, work.attention,
          attention_out, nullptr, shape);

  const df::core::detail::FfnShape ffn =
      df::core::detail::validate_ffn_shapes(params.ffn, work.ffn, out.residual_bf16);
  if (ffn.d != attention.d || ffn.length != attention.length ||
      ffn.intermediate != intermediate) {
    throw std::invalid_argument("ratio1 block FFN dimensions must equal D and I");
  }
  if (trace != nullptr) {
    require_capacity(trace->attention_residual_bf16, attention.length);
    require_capacity(trace->attention_pre_bits, df::core::kMhcCopies);
  }
  return {attention.d, attention.length, shape.head_dim};
}

// The Attention runtime preflight checks the runtime position, state and
// workspace capacities and the component shapes.
void check_runtime(std::uint32_t position,
                   const df::attn::Ratio1AttentionRuntimeState& state,
                   const Ratio1BlockParams& params,
                   const Ratio1BlockWorkspace& work,
                   const Ratio1BlockBuffers& out, const Counts& counts,
                   Shape shape, unsigned max_precision) {
  const df::attn::detail::Ratio1AttentionRuntimePublished published{
      out.current_kv_bf16, out.selected, out.candidate_blocks};
  df::attn::detail::preflight_ratio1_runtime_metadata(
      work.attention.normalized_bf16.first(counts.d), position, state,
      params.attention.attention, work.attention.attention, published,
      nullptr, shape, max_precision);
}

}  // namespace

namespace detail {

void validate_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    const df::attn::Ratio1AttentionRuntimeState& state,
    const Ratio1BlockParams& params, const Ratio1BlockWorkspace& work,
    const Ratio1BlockBuffers& out, const Ratio1BlockTrace* trace, Shape shape,
    std::size_t intermediate, std::size_t expert_count,
    unsigned max_precision) {
  const Counts counts = validate_metadata(
      residual, incoming_pre, params, work, out, trace, shape, intermediate,
      expert_count);
  check_runtime(position, state, params, work, out, counts, shape,
                max_precision);

  df::attn::detail::validate_ratio1_attention_sublayer_contents(
      residual, incoming_pre, params.attention);
  df::attn::detail::validate_ratio1_runtime_prefix_contents(
      position, state, params.attention.attention, shape);
  df::core::detail::validate_ffn_parameter_contents(params.ffn);
}

// Pure numeric core: the binding has already been validated, so only the
// workspace rows and the formal outputs are produced before publication.
Ratio1BlockResult run_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out,
    const Ratio1BlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision,
    std::optional<std::size_t> local_rows_override) {
  (void)intermediate;
  (void)expert_count;
  const std::size_t length = df::core::kMhcCopies * shape.d;
  const auto attention_residual = work.attention_residual_bf16.first(length);
  std::array<std::uint32_t, df::core::kMhcCopies> future_pre{};
  df::attn::detail::evaluate_ratio1_attention_sublayer_uncommitted(
      residual, incoming_pre, position, state, params.attention,
      work.attention, attention_residual,
      std::span<std::uint32_t>(future_pre), shape, max_precision,
      local_rows_override);

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre = df::core::ffn(
      attention_residual,
      std::span<const std::uint32_t>(future_pre.data(), df::core::kMhcCopies),
      params.ffn, work.ffn, out.residual_bf16.first(length));

  df::attn::detail::commit_ratio1_runtime_state(
      state, work.attention.attention, shape, position, local_rows_override);
  const df::attn::detail::Ratio1AttentionRuntimePublished published{
      out.current_kv_bf16, out.selected, out.candidate_blocks};
  const df::attn::CandidateIndexerOutput selection =
      df::attn::detail::publish_ratio1_runtime_selection(
          work.attention.attention, published, shape, position);
  if (trace != nullptr) {
    std::copy_n(attention_residual.begin(), length,
                trace->attention_residual_bf16.begin());
    std::copy_n(future_pre.begin(), df::core::kMhcCopies,
                trace->attention_pre_bits.begin());
  }
  return {next_pre, out.current_kv_bf16.first(shape.head_dim), selection};
}

namespace {

// The complete Block keeps the validated precheck and the numeric core in one
// call; the session may separate them because its binding is validated once.
Ratio1BlockResult evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out,
    const Ratio1BlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  validate_ratio1_block_step(residual, incoming_pre, position, state, params,
                             work, out, trace, shape, intermediate,
                             expert_count, max_precision);
  return run_ratio1_block_step(residual, incoming_pre, position, state, params,
                               work, out, trace, shape, intermediate,
                               expert_count, max_precision);
}

}  // namespace

Ratio1BlockResult evaluate_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out,
    const Ratio1BlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  return evaluate(residual, incoming_pre, position, state, params, work, out,
                  trace, shape, intermediate, expert_count, max_precision);
}

Ratio1BlockResult trace_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out, Ratio1BlockTrace trace,
    Shape shape, std::size_t intermediate, std::size_t expert_count,
    unsigned max_precision) {
  const Ratio1BlockTrace snapshot = trace;
  return evaluate(residual, incoming_pre, position, state, params, work, out,
                  &snapshot, shape, intermediate, expert_count, max_precision);
}

}  // namespace detail

Ratio1BlockResult ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out) {
  return detail::evaluate_ratio1_block_step(
      residual, incoming_pre, position, state, params, work, out);
}

}  // namespace df::block
