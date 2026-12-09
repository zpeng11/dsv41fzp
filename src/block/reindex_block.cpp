#include "reindex_block.h"

#include "../attn/compressed_attention_core.h"
#include "../attn/reindex_attention_detail.h"
#include "../core/ffn_detail.h"
#include "../profile.h"
#include "../quant/fp8_linear_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>

// Reindex Block: mHC/RMSNorm, pooled attention, residual merge and FFN. State,
// current KV and selection are committed only after the whole Block succeeds.
namespace df::block::detail {
namespace {

using Shape = df::attn::detail::ReindexAttentionShape;

constexpr unsigned kMaximumPrecision = 12288;
constexpr std::size_t kIndexGroup = 32;
constexpr std::size_t kIndexHeadCapacity = 128;

constexpr const char* kShape = "reindex block shape does not match the model";
constexpr const char* kCount = "reindex block count overflows size_t";
constexpr const char* kExperts =
    "reindex block expert count must equal the shape";
constexpr const char* kIntermediate =
    "reindex block expert intermediate dimension must equal I";

void validate_attention_shapes(const df::attn::ReindexAttentionSublayerParams& params,
                               const df::attn::detail::AttentionCoreCounts& counts,
                               Shape shape) {
  if (params.hc.dim != shape.d) {
    throw std::invalid_argument("reindex block mHC dim must equal D");
  }
  if (params.norm_weight.size() != shape.d) {
    throw std::invalid_argument("reindex block norm weight length must equal D");
  }
  const std::size_t length = df::core::kMhcCopies * shape.d;
  if (params.hc.scale_bits.size() != 3 ||
      params.hc.base_bits.size() != df::core::kMhcMixCount) {
    throw std::invalid_argument("reindex block mHC scale or base shape is invalid");
  }
  if (params.hc.fn_bits.size() != df::core::kMhcMixCount * length) {
    throw std::invalid_argument(
        "reindex block mHC projection length must be (2+H)*H*H*D");
  }

  const df::attn::ReindexAttentionParams& attention = params.attention;
  df::attn::detail::validate_attention_core_metadata(
      counts, attention.projection, attention.output_projection,
      attention.sink);

  if (shape.index_heads == 0 || shape.index_head_dim < df::core::kRopeDim ||
      shape.index_head_dim % kIndexGroup != 0 ||
      shape.index_head_dim > kIndexHeadCapacity) {
    throw std::invalid_argument(kShape);
  }
  const std::size_t index_width = df::attn::detail::checked_product(
      shape.index_heads, shape.index_head_dim, kCount);
  const std::size_t index_weight_count = df::attn::detail::checked_product(
      shape.index_heads, shape.d, kCount);
  const df::quant::Fp8Matrix& matrix = attention.indexer.wq_b;
  if (matrix.n != index_width || matrix.k != shape.q_rank ||
      attention.indexer.weights_proj_bf16.size() != index_weight_count) {
    throw std::invalid_argument(
        "reindex block indexer lengths do not match the shape");
  }
  df::quant::detail::validate_fp8_matrix(matrix);
}

void validate_attention_contents(
    const df::attn::ReindexAttentionSublayerParams& params) {
  const df::attn::ReindexAttentionParams& attention = params.attention;
  df::attn::detail::require_finite_bf16(
      params.norm_weight, "reindex block requires finite norm weight BF16");
  df::attn::detail::require_finite_fp32(
      params.hc.fn_bits, "reindex block requires finite mHC projection FP32");
  df::attn::detail::require_finite_fp32(
      params.hc.scale_bits, "reindex block requires finite mHC scale FP32");
  df::attn::detail::require_finite_fp32(
      params.hc.base_bits, "reindex block requires finite mHC base FP32");
  df::attn::detail::validate_attention_core_contents(
      attention.projection, attention.output_projection, attention.sink);
  df::quant::detail::validate_fp8_matrix_contents(attention.indexer.wq_b);
  df::attn::detail::require_finite_bf16(
      attention.indexer.weights_proj_bf16,
      "reindex block requires finite indexer weights BF16");
}

}  // namespace

void validate_reindex_block_binding(
    const ReindexBlockParams& params, const ReindexBlockWorkspace& work,
    const ReindexBlockBuffers& out, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "reindex block precision must be between 1 and 12288");
  }
  if (shape.d == 0 ||
      shape.d > (std::size_t{1} << 24) / df::core::kMhcCopies) {
    throw std::invalid_argument(kShape);
  }
  const std::size_t length = df::core::kMhcCopies * shape.d;

  const df::attn::detail::AttentionCoreCounts counts =
      df::attn::detail::attention_core_counts(
          {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
           shape.o_rank},
          0);
  validate_attention_shapes(params.attention, counts, shape);

  const df::core::detail::FfnShape ffn =
      df::core::detail::validate_ffn_shapes(params.ffn, work.ffn,
                                            out.residual_bf16);
  if (expert_count == 0 || params.ffn.experts.size() != expert_count ||
      params.ffn.gate.n != expert_count) {
    throw std::invalid_argument(kExperts);
  }
  if (intermediate == 0 || ffn.d != shape.d || ffn.length != length ||
      ffn.intermediate != intermediate) {
    throw std::invalid_argument(kIntermediate);
  }

  validate_attention_contents(params.attention);
  df::core::detail::validate_ffn_parameter_contents(params.ffn);
}

ReindexBlockResult run_reindex_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::ReindexAttentionRuntimeState& state,
    df::attn::ReindexAttentionSharedHistory shared,
    df::attn::CandidatePool pool, ReindexBlockParams params,
    ReindexBlockWorkspace work, ReindexBlockBuffers out, Shape shape,
    unsigned max_precision, std::optional<std::size_t> local_rows_override) {
  const std::size_t d = shape.d;
  const std::size_t length = df::core::kMhcCopies * d;
  const std::size_t head_dim = shape.head_dim;
  const std::size_t max_local =
      std::min<std::size_t>(position, df::attn::kReindexAttentionWindow - 1);
  if (local_rows_override.has_value()) {
    assert(*local_rows_override <= max_local);
  }
  const std::size_t local = local_rows_override.value_or(max_local);
  const std::size_t next_local = std::min<std::size_t>(
      local + 1, df::attn::kReindexAttentionWindow - 1);
  assert(position < df::core::kRopeContext && state.next_position == position);
  assert(residual.size() == length &&
         incoming_pre.size() == df::core::kMhcCopies);
  assert(state.swa_bf16.size() >= next_local * head_dim);

  const auto collapsed = work.collapsed_bf16.first(d);
  const auto normalized = work.normalized_bf16.first(d);
  const df::core::HcMixes mixes =
      df::core::hc_mixes(residual, params.attention.hc);
  df::core::hc_pre(residual, incoming_pre,
                   df::core::HcPreWorkspace{
                       work.pre.collapsed_bits.first(d)},
                   collapsed);
  df::core::rms_norm(
      collapsed, params.attention.norm_weight,
      df::core::RmsNormWorkspace{work.norm.normalized_bits.first(d),
                                 work.norm.weighted_bits.first(d)},
      normalized);
  df::attn::detail::require_finite_bf16(
      normalized, "reindex block requires finite normalized BF16");

  const df::attn::ReindexAttentionHistory history{
      state.swa_bf16.first(local * head_dim), shared.main_packed,
      shared.main_scales, shared.index};
  const df::attn::ReindexAttentionBuffers staged{
      work.attention.hidden_bf16, work.attention.current_kv_bf16,
      work.attention.selected};
  const df::attn::ReindexAttentionResult attention = [&] {
    profile::Scope scope(profile::Component::attention_body);
    return df::attn::detail::evaluate_reindex_attention(
        normalized, position, history, pool, params.attention.attention,
        work.attention, staged, nullptr, shape, max_precision,
        local_rows_override);
  }();

  df::attn::detail::require_finite_bf16(
      attention.hidden_bf16,
      "reindex block requires finite attention hidden BF16");
  df::core::hc_post(
      attention.hidden_bf16, residual, mixes.post_bits, mixes.comb_bits,
      df::core::HcPostWorkspace{work.post.expanded_bits.first(length),
                                work.post.mixed_bits.first(length),
                                work.post.merged_bits.first(length)},
      work.attention_residual_bf16.first(length));

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre =
      df::core::ffn(work.attention_residual_bf16.first(length),
                    mixes.pre_bits, params.ffn, work.ffn,
                    out.residual_bf16.first(length));

  if (local == df::attn::kReindexAttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + head_dim,
                 (local - 1) * head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(attention.current_kv_bf16.begin(), head_dim,
              state.swa_bf16.begin() + (next_local - 1) * head_dim);
  state.next_position = position + 1u;
  std::copy_n(attention.current_kv_bf16.begin(), head_dim,
              out.current_kv_bf16.begin());
  const std::span<const std::int32_t> selected =
      attention.selection.selected;
  std::copy_n(selected.begin(), selected.size(), out.selected.begin());
  return {next_pre, out.current_kv_bf16.first(head_dim),
          {attention.selection.position, attention.selection.visible_rows,
           out.selected.first(selected.size())}};
}

}  // namespace df::block::detail
