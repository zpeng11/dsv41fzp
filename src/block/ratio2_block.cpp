#include "ratio2_block.h"

#include "../attn/compressed_attention_core.h"
#include "../attn/compressed_attention_detail.h"
#include "../attn/compressed_attention_runtime_detail.h"
#include "../attn/reuse_compressed_attention_detail.h"
#include "../core/ffn_detail.h"
#include "../core/mhc_detail.h"
#include "../profile.h"
#include "../quant/fp8_linear_detail.h"
#include "ratio2_block_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

// P0077 single-token ratio-2 Full and Reuse complete Blocks. Attention runs
// uncommitted into session-owned staging; FFN writes the formal residual last,
// and only then are the pending projection, generated row and window committed
// and the current KV/selection published. A failed FFN leaves the state intact.
namespace df::block {
namespace {

using CompressedShape = df::attn::detail::CompressedAttentionShape;
using ReuseShape = df::attn::detail::ReuseCompressedAttentionShape;
using RuntimeState = df::attn::CompressedAttentionRuntimeState;
using RuntimeStaging = df::attn::detail::CompressedAttentionRuntimeStaging;
using CoreShape = df::attn::detail::AttentionCoreShape;

constexpr std::size_t kCopies = df::core::kMhcCopies;
constexpr std::size_t kWindow = df::attn::kCompressedAttentionWindow;
[[maybe_unused]] constexpr std::size_t kTopk =
    df::attn::kCompressedAttentionTopk;
constexpr std::size_t kRatio = 2;

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 &&
      left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("ratio2 block count overflows size_t");
  }
  return left * right;
}

CoreShape core_shape(CompressedShape shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank};
}

CoreShape core_shape(ReuseShape shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank};
}

RuntimeStaging runtime_staging(const Ratio2BlockStaging& staging) {
  return {staging.pending_kv_bits, staging.pending_score_bits,
          staging.new_rows,        staging.attention_hidden_bf16,
          staging.current_kv_bf16, staging.selected};
}

void validate_mhc(const df::core::HcParams& hc, std::size_t d,
                  std::span<const std::uint16_t> norm_weight) {
  if (hc.dim != d) {
    throw std::invalid_argument("ratio2 block hC dim must equal D");
  }
  if (norm_weight.size() != d) {
    throw std::invalid_argument("ratio2 block norm weight length must equal D");
  }
  if (hc.scale_bits.size() != 3 ||
      hc.base_bits.size() != df::core::kMhcMixCount ||
      hc.fn_bits.size() !=
          product(df::core::kMhcMixCount, product(kCopies, d))) {
    throw std::invalid_argument("ratio2 block mHC shapes are invalid");
  }
}

void validate_mhc_contents(const df::core::HcParams& hc,
                           std::span<const std::uint16_t> norm_weight) {
  df::attn::detail::require_finite_fp32(
      hc.fn_bits, "ratio2 block mHC projection is nonfinite");
  df::attn::detail::require_finite_fp32(hc.scale_bits,
                                        "ratio2 block mHC scale is nonfinite");
  df::attn::detail::require_finite_fp32(hc.base_bits,
                                        "ratio2 block mHC base is nonfinite");
  df::attn::detail::require_finite_bf16(
      norm_weight, "ratio2 block norm weight is nonfinite");
}

df::core::detail::FfnShape validate_ffn(
    const df::core::FfnParams& ffn, const df::core::FfnWorkspace& work,
    std::span<std::uint16_t> residual, std::size_t d,
    std::size_t intermediate, std::size_t experts) {
  const auto result =
      df::core::detail::validate_ffn_shapes(ffn, work, residual);
  if (result.d != d || result.length != product(kCopies, d) ||
      result.intermediate != intermediate) {
    throw std::invalid_argument("ratio2 block FFN dimensions must equal D and I");
  }
  if (experts == 0 || ffn.experts.size() != experts) {
    throw std::invalid_argument(
        "ratio2 block expert count must equal the shape");
  }
  return result;
}

void validate_compressor_params(const df::attn::CompressorParams& params,
                                std::size_t d, std::size_t l) {
  if (params.wkv_weight_bf16.size() != product(l, d) ||
      params.wgate_weight_bf16.size() != product(l, d) ||
      params.norm_weight_bf16.size() != l) {
    throw std::invalid_argument(
        "ratio2 block compressor weight lengths do not match the shape");
  }
  df::attn::detail::require_finite_bf16(
      params.wkv_weight_bf16, "ratio2 block compressor wkv is nonfinite");
  df::attn::detail::require_finite_bf16(
      params.wgate_weight_bf16, "ratio2 block compressor wgate is nonfinite");
  df::attn::detail::require_finite_bf16(
      params.norm_weight_bf16, "ratio2 block compressor norm is nonfinite");
}

void validate_compressed_kv_params(const df::attn::CompressedKvParams& params,
                                   std::size_t l, std::size_t index) {
  if (params.wk_weight_bf16.size() != product(index, l) ||
      params.k_norm_weight_bf16.size() != index) {
    throw std::invalid_argument(
        "ratio2 block compressed-KV weight lengths do not match the shape");
  }
  df::attn::detail::require_finite_bf16(
      params.wk_weight_bf16, "ratio2 block index-K wk is nonfinite");
  df::attn::detail::require_finite_bf16(
      params.k_norm_weight_bf16, "ratio2 block index-K norm is nonfinite");
}

void validate_indexer(const df::attn::FullIndexerParams& indexer,
                      std::size_t d, std::size_t q_rank,
                      std::size_t index_heads, std::size_t index_head_dim) {
  if (indexer.wq_b.n != product(index_heads, index_head_dim) ||
      indexer.wq_b.k != q_rank ||
      indexer.weights_proj_bf16.size() != product(index_heads, d)) {
    throw std::invalid_argument(
        "ratio2 block indexer weight lengths do not match the shape");
  }
  df::quant::detail::validate_fp8_matrix(indexer.wq_b);
  df::quant::detail::validate_fp8_matrix_contents(indexer.wq_b);
  df::attn::detail::require_finite_bf16(
      indexer.weights_proj_bf16, "ratio2 block indexer weights are nonfinite");
}

[[maybe_unused]] bool ascending_visible(
    std::span<const std::int32_t> selected, std::size_t rows) {
  std::int32_t previous = -1;
  for (const std::int32_t slot : selected) {
    if (slot <= previous || static_cast<std::size_t>(slot) >= rows) {
      return false;
    }
    previous = slot;
  }
  return true;
}

template <class Attention>
std::array<std::uint32_t, kCopies> run_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, const df::core::HcParams& hc,
    std::span<const std::uint16_t> norm_weight,
    const df::core::HcPreWorkspace& pre, const df::core::RmsNormWorkspace& norm,
    const df::core::HcPostWorkspace& post, std::span<std::uint16_t> collapsed_bf16,
    std::span<std::uint16_t> normalized_bf16,
    std::span<std::uint16_t> attention_residual, std::size_t d,
    Attention attention) {
  assert(d != 0 && d <= std::numeric_limits<std::size_t>::max() / kCopies);
  const std::size_t length = kCopies * d;
  assert(residual.size() == length && incoming_pre.size() == kCopies &&
         attention_residual.size() >= length);
  assert(pre.collapsed_bits.size() >= d && norm.normalized_bits.size() >= d &&
         norm.weighted_bits.size() >= d && post.expanded_bits.size() >= length &&
         post.mixed_bits.size() >= length && post.merged_bits.size() >= length &&
         collapsed_bf16.size() >= d && normalized_bf16.size() >= d);
  const auto normalized = normalized_bf16.first(d);
  const auto collapsed = collapsed_bf16.first(d);
  const df::core::HcMixes mixes = df::core::detail::run_hc_mixes(residual, hc);
  df::core::hc_pre(
      residual, incoming_pre,
      df::core::HcPreWorkspace{pre.collapsed_bits.first(d)}, collapsed);
  df::core::detail::run_rms_norm(
      collapsed, norm_weight,
      df::core::RmsNormWorkspace{norm.normalized_bits.first(d),
                                 norm.weighted_bits.first(d)},
      normalized);
  df::attn::detail::require_finite_bf16(
      normalized, "ratio2 block requires finite normalized BF16");
  const std::span<const std::uint16_t> hidden = [&] {
    profile::Scope scope(profile::Component::attention_body);
    return attention(normalized);
  }();
  df::attn::detail::require_finite_bf16(
      hidden, "ratio2 block requires finite attention hidden BF16");
  df::core::hc_post(
      hidden, residual, mixes.post_bits, mixes.comb_bits,
      df::core::HcPostWorkspace{post.expanded_bits.first(length),
                                post.mixed_bits.first(length),
                                post.merged_bits.first(length)},
      attention_residual.first(length));
  return mixes.pre_bits;
}

// Appends the current KV to the Reuse layer's own window and advances progress.
void commit_reuse(Ratio2ReuseBlockState& state,
                  std::span<const std::uint16_t> current_kv, std::size_t l,
                  std::uint32_t position) noexcept {
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
  if (local < kWindow - 1) {
    std::copy_n(current_kv.begin(), l, state.swa_bf16.begin() + local * l);
  } else {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + l,
                 (local - 1) * l * sizeof(std::uint16_t));
    std::copy_n(current_kv.begin(), l,
                state.swa_bf16.begin() + (local - 1) * l);
  }
  state.next_position = position + 1u;
}

Ratio2BlockResult run_full(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    RuntimeState& state, Ratio2BlockParams params, Ratio2BlockWorkspace work,
    Ratio2BlockBuffers out, detail::Ratio2BlockShape shape,
    unsigned max_precision) {
  const std::size_t d = shape.attention.d;
  const std::size_t l = shape.attention.head_dim;
  const std::size_t length = kCopies * d;
  [[maybe_unused]] const std::size_t visible =
      (static_cast<std::size_t>(position) + 1) / kRatio;
  assert(position < df::attn::kCompressorContext &&
         state.next_position == position);
  assert(state.pending_kv_bits.size() == l &&
         state.pending_score_bits.size() == l);
  assert(work.staging.pending_kv_bits.size() == l &&
         work.staging.pending_score_bits.size() == l);
  assert(work.staging.attention_hidden_bf16.size() >= d &&
         work.staging.current_kv_bf16.size() >= l);
  assert(out.current_kv_bf16.size() >= l &&
         out.selected.size() >= std::min(visible, kTopk));
  const auto attention_pre = run_sublayer(
      residual, incoming_pre, params.attention.hc, params.attention.norm_weight,
      work.pre, work.norm, work.post, work.collapsed_bf16, work.normalized_bf16,
      work.attention_residual_bf16, d,
      [&](std::span<const std::uint16_t> normalized) {
        df::attn::detail::run_compressed_attention_runtime_uncommitted(
            normalized, position, state, params.attention.attention,
            work.attention, runtime_staging(work.staging), shape.attention,
            max_precision);
        return std::span<const std::uint16_t>(
            work.staging.attention_hidden_bf16.first(d));
      });

  const std::array<std::uint32_t, kCopies> next_pre = df::core::detail::run_ffn(
      work.attention_residual_bf16.first(length),
      std::span<const std::uint32_t>(attention_pre.data(), kCopies),
      params.ffn, work.ffn, out.residual_bf16.first(length));

  const RuntimeStaging staging = runtime_staging(work.staging);
  df::attn::detail::commit_compressed_attention_runtime(
      state, staging, shape.attention, position);
  const df::attn::CompressedAttentionSelection selection =
      df::attn::detail::publish_compressed_attention_runtime(
          staging, out.current_kv_bf16, out.selected, shape.attention,
          position);
  return {next_pre, out.current_kv_bf16.first(l), selection};
}

Ratio2ReuseBlockResult run_reuse(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio2ReuseBlockState& state, Ratio2ReuseSharedHistory shared,
    df::attn::CompressedAttentionSelection selection,
    Ratio2ReuseBlockParams params, Ratio2ReuseBlockWorkspace work,
    Ratio2ReuseBlockBuffers out, detail::Ratio2ReuseBlockShape shape,
    unsigned max_precision) {
  const std::size_t d = shape.attention.d;
  const std::size_t l = shape.attention.head_dim;
  const std::size_t length = kCopies * d;
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
  [[maybe_unused]] const std::size_t visible =
      (static_cast<std::size_t>(position) + 1) / kRatio;
  assert(position < df::attn::kCompressorContext &&
         state.next_position == position);
  assert(state.swa_bf16.size() >=
         std::min<std::size_t>(position + 1u, kWindow - 1) * l);
  assert(shared.main_packed.size() == visible * (l / 2) &&
         shared.main_scales.size() == visible * (l / 16));
  assert(selection.position == position && selection.visible_rows == visible &&
         selection.selected.size() == std::min(visible, kTopk) &&
         ascending_visible(selection.selected, visible));
  assert(work.attention_hidden_bf16.size() >= d &&
         work.current_kv_bf16.size() >= l && out.current_kv_bf16.size() >= l);
  const auto attention_pre = run_sublayer(
      residual, incoming_pre, params.attention.hc, params.attention.norm_weight,
      work.pre, work.norm, work.post, work.collapsed_bf16, work.normalized_bf16,
      work.attention_residual_bf16, d,
      [&](std::span<const std::uint16_t> normalized) {
        const df::attn::ReuseCompressedAttentionHistory history{
            state.swa_bf16.first(local * l), shared.main_packed,
            shared.main_scales};
        df::attn::detail::evaluate_reuse_compressed_attention(
            normalized, position, history, selection,
            params.attention.attention, work.attention,
            work.attention_hidden_bf16.first(d),
            work.current_kv_bf16.first(l), nullptr, shape.attention,
            max_precision, true);
        return std::span<const std::uint16_t>(
            work.attention_hidden_bf16.first(d));
      });

  const std::array<std::uint32_t, kCopies> next_pre = df::core::detail::run_ffn(
      work.attention_residual_bf16.first(length),
      std::span<const std::uint32_t>(attention_pre.data(), kCopies),
      params.ffn, work.ffn, out.residual_bf16.first(length));

  commit_reuse(state, work.current_kv_bf16.first(l), l, position);
  std::copy_n(work.current_kv_bf16.begin(), l,
              out.current_kv_bf16.begin());
  return {next_pre, out.current_kv_bf16.first(l)};
}

}  // namespace

namespace detail {

void validate_ratio2_block_binding(
    const Ratio2BlockParams& params, const Ratio2BlockWorkspace& work,
    const Ratio2BlockBuffers& out, Ratio2BlockShape shape,
    [[maybe_unused]] unsigned max_precision) {
  const CompressedShape a = shape.attention;
  const std::size_t d = a.d;
  const std::size_t l = a.head_dim;
  const std::size_t index = a.index_head_dim;
  assert(d != 0 && d <= (std::size_t{1} << 24) / kCopies);
  assert(max_precision != 0 && max_precision <= 12288);

  validate_mhc(params.attention.hc, d, params.attention.norm_weight);

  const auto& attention = params.attention.attention;
  validate_compressor_params(attention.compressor, d, l);
  validate_compressed_kv_params(attention.compressed_kv, l, index);
  validate_indexer(attention.attention.indexer, d, a.q_rank, a.index_heads,
                   index);

  const auto counts =
      df::attn::detail::attention_core_counts(core_shape(a), 0);
  df::attn::detail::validate_attention_core_metadata(
      counts, attention.attention.projection,
      attention.attention.output_projection, attention.attention.sink);

  validate_ffn(params.ffn, work.ffn, out.residual_bf16, d, shape.intermediate,
               shape.experts);

  validate_mhc_contents(params.attention.hc, params.attention.norm_weight);
  df::attn::detail::validate_attention_core_contents(
      attention.attention.projection, attention.attention.output_projection,
      attention.attention.sink);
  df::core::detail::validate_ffn_parameter_contents(params.ffn);
}

Ratio2BlockResult run_ratio2_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::CompressedAttentionRuntimeState& state, Ratio2BlockParams params,
    Ratio2BlockWorkspace work, Ratio2BlockBuffers out, Ratio2BlockShape shape,
    unsigned max_precision) {
  return run_full(residual, incoming_pre, position, state, params, work, out,
                  shape, max_precision);
}

void validate_ratio2_reuse_block_binding(
    const Ratio2ReuseBlockParams& params,
    const Ratio2ReuseBlockWorkspace& work, const Ratio2ReuseBlockBuffers& out,
    Ratio2ReuseBlockShape shape, [[maybe_unused]] unsigned max_precision) {
  const ReuseShape a = shape.attention;
  const std::size_t d = a.d;
  assert(d != 0 && d <= (std::size_t{1} << 24) / kCopies);
  assert(max_precision != 0 && max_precision <= 12288);

  validate_mhc(params.attention.hc, d, params.attention.norm_weight);

  const auto& attention = params.attention.attention;
  const auto counts =
      df::attn::detail::attention_core_counts(core_shape(a), 0);
  df::attn::detail::validate_attention_core_metadata(
      counts, attention.projection, attention.output_projection,
      attention.sink);

  validate_ffn(params.ffn, work.ffn, out.residual_bf16, d, shape.intermediate,
               shape.experts);

  validate_mhc_contents(params.attention.hc, params.attention.norm_weight);
  df::attn::detail::validate_attention_core_contents(
      attention.projection, attention.output_projection, attention.sink);
  df::core::detail::validate_ffn_parameter_contents(params.ffn);
}

Ratio2ReuseBlockResult run_ratio2_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio2ReuseBlockState& state, Ratio2ReuseSharedHistory shared,
    df::attn::CompressedAttentionSelection selection,
    Ratio2ReuseBlockParams params, Ratio2ReuseBlockWorkspace work,
    Ratio2ReuseBlockBuffers out, Ratio2ReuseBlockShape shape,
    unsigned max_precision) {
  return run_reuse(residual, incoming_pre, position, state, shared, selection,
                   params, work, out, shape, max_precision);
}

}  // namespace detail

Ratio2ReuseSharedHistory ratio2_reuse_shared_history(
    const df::attn::CompressedAttentionRuntimeState& state,
    std::uint32_t position) noexcept {
  const std::size_t l = state.pending_kv_bits.size();
  const std::size_t rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  assert(state.compressed.main_packed.size() >= rows * (l / 2) &&
         state.compressed.main_scales.size() >= rows * (l / 16));
  return {state.compressed.main_packed.first(rows * (l / 2)),
          state.compressed.main_scales.first(rows * (l / 16))};
}

}  // namespace df::block
