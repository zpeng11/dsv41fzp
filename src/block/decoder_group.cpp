#include "df/block/decoder_group.h"

#include "decoder_group_detail.h"
#include "decoder_group_storage.h"
#include "ratio1_block_detail.h"
#include "ratio1_reuse_block_detail.h"
#include "reindex_block.h"
#include "session_init_parallel.h"
#include "../attn/compressed_attention_core.h"
#include "../attn/ratio1_kv_detail.h"
#include "../core/mhc_detail.h"
#include "../profile.h"
#include "../trace.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

// Fixed Full/Reindex/Reuse decoder. Blocks commit independently in layer order;
// a failed evaluation invalidates the session instead of rolling back history.
namespace df::block {
namespace {

using Shape = df::attn::detail::Ratio1AttentionShape;
using ReuseShape = df::attn::detail::Ratio1ReuseAttentionShape;
using ReindexShape = df::attn::detail::ReindexAttentionShape;
constexpr std::size_t kCopies = df::core::kMhcCopies;

bool is_reindex(std::size_t layer) { return layer != 0 && layer % 4 == 0; }
std::size_t reuse_index(std::size_t layer) { return layer - 1 - layer / 4; }
std::size_t reindex_index(std::size_t layer) { return layer / 4 - 1; }

ReuseShape reuse_shape(Shape shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank};
}

ReindexShape reindex_shape(Shape shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, shape.index_heads, shape.index_head_dim};
}

std::uint32_t checked_capacity(std::uint32_t capacity) {
  if (capacity == 0 || capacity > df::core::kRopeContext) {
    throw std::invalid_argument("decoder group capacity is outside the context");
  }
  return capacity;
}

template <class T>
void require_payload(std::span<T> values) {
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("decoder group weight payload is null");
  }
}

void require_payload(const df::quant::ExpertMatrix& matrix) {
  require_payload(matrix.w_packed);
  require_payload(matrix.scale_b);
}

void require_payload(const df::quant::SharedExpertMatrix& matrix) {
  require_payload(matrix.w_codes);
  require_payload(matrix.scale_b);
}

void require_payload(const df::core::HcParams& params) {
  require_payload(params.fn_bits);
  require_payload(params.scale_bits);
  require_payload(params.base_bits);
}

void require_payload(const df::core::AttentionProjectionParams& params) {
  require_payload(params.wq_a);
  require_payload(params.wq_b);
  require_payload(params.wkv);
  require_payload(params.q_norm_weight);
  require_payload(params.kv_norm_weight);
}

void require_payload(const df::core::AttentionOutputProjectionParams& params) {
  require_payload(params.wo_a.weight_bf16);
  require_payload(params.wo_b);
}

void require_payload(const df::attn::FullIndexerParams& params) {
  require_payload(params.wq_b);
  require_payload(params.weights_proj_bf16);
}

void require_payload(const df::core::FfnParams& params, std::size_t experts) {
  require_payload(params.hc);
  require_payload(params.norm_weight);
  require_payload(params.gate.weight_bf16);
  require_payload(params.bias);
  require_payload(params.experts);
  require_payload(params.shared_w1);
  require_payload(params.shared_w2);
  require_payload(params.shared_w3);
  if (params.bias_vl) require_payload(*params.bias_vl);
  if (params.image_token || params.experts.size() != experts) {
    throw std::invalid_argument("decoder group requires text FFN and the model expert count");
  }
  for (const auto& expert : params.experts) {
    require_payload(expert.w1);
    require_payload(expert.w2);
    require_payload(expert.w3);
  }
}

void require_payload(const df::attn::Ratio1AttentionSublayerParams& params) {
  require_payload(params.hc);
  require_payload(params.norm_weight);
  const auto& runtime = params.attention;
  require_payload(runtime.kv.wkv_weight_bf16);
  require_payload(runtime.kv.norm_weight_bf16);
  require_payload(runtime.kv.wk_weight_bf16);
  require_payload(runtime.kv.k_norm_weight_bf16);
  require_payload(runtime.attention.projection);
  require_payload(runtime.attention.output_projection);
  require_payload(runtime.attention.sink);
  require_payload(runtime.attention.indexer);
}

void require_payload(const df::attn::Ratio1ReuseAttentionSublayerParams& params) {
  require_payload(params.hc);
  require_payload(params.norm_weight);
  require_payload(params.attention.projection);
  require_payload(params.attention.output_projection);
  require_payload(params.attention.sink);
}

void require_payload(const df::attn::ReindexAttentionSublayerParams& params) {
  require_payload(params.hc);
  require_payload(params.norm_weight);
  require_payload(params.attention.projection);
  require_payload(params.attention.indexer);
  require_payload(params.attention.output_projection);
  require_payload(params.attention.sink);
}

}  // namespace

struct DecoderGroupSession::Impl {
  Shape shape;
  std::size_t intermediate, expert_count, layer_count;
  unsigned max_precision;
  std::uint32_t capacity, position = 0;
  std::size_t swa_valid_rows = 0;
  bool usable = true;
  DecoderGroupWeights weights;
  std::array<std::vector<df::core::RoutedExpert>, kDecoderGroupLayers> expert_descriptors;
  detail::FullStorage full;
  std::array<std::unique_ptr<detail::ReuseStorage>, 15> reuse;
  std::array<std::unique_ptr<detail::ReindexStorage>, 4> reindex;
  detail::FfnStorage ffn;
  std::vector<std::uint16_t> attention_residual;
  std::array<std::vector<std::uint16_t>, kDecoderGroupLayers> residuals, current_kv;
  std::array<std::array<std::uint32_t, kCopies>, kDecoderGroupLayers> next_pre{};
  std::array<std::vector<std::int32_t>, 5> selected;
  std::vector<std::int32_t> candidate_blocks;
  std::array<std::span<const std::int32_t>, kDecoderGroupLayers> layer_selected{}, layer_pools{};

  Impl(DecoderGroupWeights bound, std::uint32_t limit, Shape dimensions,
       std::size_t hidden, std::size_t experts, unsigned precision,
       std::size_t layers)
      : shape(dimensions), intermediate(hidden), expert_count(experts),
        layer_count(layers), max_precision(precision),
        capacity(checked_capacity(limit)), weights(bound), full(shape, capacity),
        ffn(expert_count, shape.d, intermediate),
        attention_residual(kCopies * shape.d),
        candidate_blocks(std::min<std::size_t>(
            detail::div_ceil(capacity, df::attn::kCandidateBlockSize),
            df::attn::kCandidateTopkBlocks)) {
    assert(layer_count > 0 && layer_count <= kDecoderGroupLayers);
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
      if (layer == 0) {
        require_payload(weights.full.attention);
      } else if (is_reindex(layer)) {
        require_payload(weights.reindex[reindex_index(layer)].attention);
        reindex[reindex_index(layer)] =
            std::make_unique<detail::ReindexStorage>(shape, capacity);
      } else {
        require_payload(weights.reuse[reuse_index(layer)].attention);
        reuse[reuse_index(layer)] =
            std::make_unique<detail::ReuseStorage>(shape, capacity);
      }
      auto& params = ffn_params(layer);
      require_payload(params, expert_count);
      expert_descriptors[layer].assign(params.experts.begin(), params.experts.end());
      params.experts = expert_descriptors[layer];
      residuals[layer].resize(kCopies * shape.d);
      current_kv[layer].resize(shape.head_dim);
      if (layer % 4 == 0) {
        selected[layer / 4].resize(
            std::min<std::size_t>(capacity, df::attn::kRatio1AttentionTopk));
      }
    }
    validate_binding();
  }

  df::core::FfnParams& ffn_params(std::size_t layer) {
    if (layer == 0) return weights.full.ffn;
    if (is_reindex(layer)) return weights.reindex[reindex_index(layer)].ffn;
    return weights.reuse[reuse_index(layer)].ffn;
  }

  std::uint32_t& layer_position(std::size_t layer) {
    if (layer == 0) return full.state().next_position;
    if (is_reindex(layer)) return reindex[reindex_index(layer)]->state().next_position;
    return reuse[reuse_index(layer)]->state().next_position;
  }

  std::span<std::uint16_t> window(std::size_t layer) {
    if (layer == 0) return full.state().swa_bf16;
    if (is_reindex(layer)) return reindex[reindex_index(layer)]->state().swa_bf16;
    return reuse[reuse_index(layer)]->state().swa_bf16;
  }

  Ratio1BlockWorkspace full_work() {
    return {full.view(), ffn.view(), attention_residual};
  }

  Ratio1BlockBuffers full_out() {
    return {residuals[0], current_kv[0], selected[0], candidate_blocks};
  }

  Ratio1ReuseBlockWorkspace reuse_work(std::size_t index) {
    return {reuse[index]->view(), ffn.view(), attention_residual};
  }

  Ratio1ReuseBlockBuffers reuse_out(std::size_t layer) {
    return {residuals[layer], current_kv[layer]};
  }

  detail::ReindexBlockWorkspace reindex_work(std::size_t index) {
    return reindex[index]->view(ffn.view(), attention_residual);
  }

  detail::ReindexBlockBuffers reindex_out(std::size_t layer) {
    return {residuals[layer], current_kv[layer], selected[layer / 4]};
  }

  void validate_binding() {
    if (detail::session_init_parallel_enabled()) {
      validate_binding_parallel();
      return;
    }
    const std::array<std::uint32_t, kCopies> pre{};
    detail::validate_ratio1_block_step(
        residuals[0], pre, 0, full.state(), weights.full, full_work(), full_out(),
        nullptr, shape, intermediate, expert_count, max_precision);
    const std::vector<std::uint8_t> packed(shape.head_dim / 2);
    const std::vector<std::uint8_t> scales(shape.head_dim / 16, 0x01u);
    const std::array<std::int32_t, 1> slot{0};
    const df::attn::Ratio1ReuseAttentionSharedHistory shared{packed, scales};
    const df::attn::Ratio1ReuseSelection selection{0, 1, slot};
    for (std::size_t layer = 1; layer < layer_count; ++layer) {
      if (is_reindex(layer)) {
        const std::size_t index = reindex_index(layer);
        detail::validate_reindex_block_binding(
            weights.reindex[index], reindex_work(index), reindex_out(layer),
            reindex_shape(shape), intermediate, expert_count, max_precision);
      } else {
        const std::size_t index = reuse_index(layer);
        detail::validate_ratio1_reuse_block_step(
            residuals[layer], pre, 0, reuse[index]->state(), shared, selection,
            weights.reuse[index], reuse_work(index), reuse_out(layer), nullptr,
            reuse_shape(shape), intermediate, expert_count, max_precision);
      }
    }
  }

  void validate_binding_parallel() {
    detail::require_meta(max_precision != 0 && max_precision <= 12288,
                         "decoder group precision must be in [1, 12288]");
    std::vector<detail::ScanChunk> chunks;
    chunks.reserve(layer_count * 1200);
    {
      const auto& p = weights.full;
      const auto& rt = p.attention.attention;
      detail::collect_hc(chunks, p.attention.hc, p.attention.norm_weight,
                         shape.d);
      detail::require_meta(
          rt.kv.wkv_weight_bf16.size() ==
                  detail::checked_mul(shape.head_dim, shape.d,
                                      "ratio1 kv count overflows") &&
              rt.kv.norm_weight_bf16.size() == shape.head_dim &&
              rt.kv.wk_weight_bf16.size() ==
                  detail::checked_mul(shape.index_head_dim, shape.head_dim,
                                      "ratio1 kv count overflows") &&
              rt.kv.k_norm_weight_bf16.size() == shape.index_head_dim,
          "ratio1 kv weight lengths do not match shape");
      detail::append_bf16(chunks, rt.kv.wkv_weight_bf16,
                          "ratio1 KV wkv weight is nonfinite");
      detail::append_bf16(chunks, rt.kv.norm_weight_bf16,
                          "ratio1 KV norm weight is nonfinite");
      detail::append_bf16(chunks, rt.kv.wk_weight_bf16,
                          "ratio1 KV wk weight is nonfinite");
      detail::append_bf16(chunks, rt.kv.k_norm_weight_bf16,
                          "ratio1 KV k_norm weight is nonfinite");
      detail::collect_indexer(chunks, rt.attention.indexer, shape.d,
                              shape.q_rank, shape.index_heads,
                              shape.index_head_dim);
      detail::collect_attention_core(
          chunks, rt.attention.projection, rt.attention.output_projection,
          rt.attention.sink, shape.d, shape.q_rank, shape.heads, shape.head_dim,
          shape.groups, shape.o_rank);
      detail::collect_ffn(chunks, p.ffn, shape.d, intermediate, expert_count);
    }
    for (std::size_t layer = 1; layer < layer_count; ++layer) {
      if (is_reindex(layer)) {
        const auto& p = weights.reindex[reindex_index(layer)];
        detail::collect_hc(chunks, p.attention.hc, p.attention.norm_weight,
                           shape.d);
        detail::collect_indexer(chunks, p.attention.attention.indexer, shape.d,
                                shape.q_rank, shape.index_heads,
                                shape.index_head_dim);
        detail::collect_attention_core(
            chunks, p.attention.attention.projection,
            p.attention.attention.output_projection,
            p.attention.attention.sink, shape.d, shape.q_rank, shape.heads,
            shape.head_dim, shape.groups, shape.o_rank);
        detail::collect_ffn(chunks, p.ffn, shape.d, intermediate, expert_count);
      } else {
        const auto& p = weights.reuse[reuse_index(layer)];
        detail::collect_hc(chunks, p.attention.hc, p.attention.norm_weight,
                           shape.d);
        detail::collect_attention_core(
            chunks, p.attention.attention.projection,
            p.attention.attention.output_projection,
            p.attention.attention.sink, shape.d, shape.q_rank, shape.heads,
            shape.head_dim, shape.groups, shape.o_rank);
        detail::collect_ffn(chunks, p.ffn, shape.d, intermediate, expert_count);
      }
    }
    detail::parallel_scan_chunks(chunks);
  }

  // Observations keep the exact borrows passed to the numeric Blocks. They share
  // the producers' stable buffers rather than rebuilding source labels later.
  void run_reuse(std::size_t layer, df::attn::Ratio1ReuseAttentionSharedHistory shared,
                 df::attn::Ratio1ReuseSelection selection) {
    const std::size_t index = reuse_index(layer);
    layer_selected[layer] = selection.selected;
    layer_pools[layer] = {};
    const auto result = detail::run_ratio1_reuse_block_step(
        residuals[layer - 1], next_pre[layer - 1], position, reuse[index]->state(),
        shared, selection, weights.reuse[index], reuse_work(index),
        reuse_out(layer), nullptr, reuse_shape(shape), intermediate, expert_count,
        max_precision, swa_valid_rows);
    next_pre[layer] = result.next_pre_bits;
  }

  df::attn::Ratio1ReuseSelection run_reindex(
      std::size_t layer, df::attn::ReindexAttentionSharedHistory shared,
      df::attn::CandidatePool pool) {
    const std::size_t index = reindex_index(layer);
    layer_pools[layer] = pool.blocks;
    const auto result = detail::run_reindex_block_step(
        residuals[layer - 1], next_pre[layer - 1], position, reindex[index]->state(),
        shared, pool, weights.reindex[index], reindex_work(index),
        reindex_out(layer), reindex_shape(shape), max_precision, swa_valid_rows);
    next_pre[layer] = result.next_pre_bits;
    layer_selected[layer] = result.selection.selected;
    return {result.selection.position, result.selection.visible_rows,
            result.selection.selected};
  }

  DecoderGroupStepResult step(std::span<const std::uint16_t> residual,
                              std::span<const std::uint32_t> incoming_pre) {
    if (!usable) throw std::logic_error("decoder group session is invalid");
    if (position == capacity) {
      throw std::out_of_range("decoder group capacity is exhausted");
    }
    if (residual.size() != kCopies * shape.d || residual.data() == nullptr ||
        incoming_pre.size() != kCopies || incoming_pre.data() == nullptr) {
      throw std::invalid_argument("decoder group input shape does not match the model");
    }
    df::attn::detail::require_finite_bf16(residual,
        "decoder group residual must be finite");
    df::attn::detail::require_finite_fp32(incoming_pre,
        "decoder group pre must be finite");

    try {
      const auto first = [&] {
        profile::Layer guard(20);
        trace::Layer trace_guard(20);
        return detail::run_ratio1_block_step(
            residual, incoming_pre, position, full.state(), weights.full,
            full_work(), full_out(), nullptr, shape, intermediate, expert_count,
            max_precision, swa_valid_rows);
      }();
      next_pre[0] = first.next_pre_bits;
      layer_selected[0] = first.selection.selected;
      layer_pools[0] = first.selection.pool.blocks;
      df::attn::Ratio1ReuseSelection selection{
          first.selection.pool.position, first.selection.pool.visible_rows,
          first.selection.selected};
      const std::size_t rows = static_cast<std::size_t>(position) + 1;
      const auto shared = full.shared_history(rows);
      const auto dual = full.reindex_shared_history(rows);
      for (std::size_t layer = 1; layer < layer_count; ++layer) {
        profile::Layer guard(20 + static_cast<int>(layer));
        trace::Layer trace_guard(20 + static_cast<int>(layer));
        if (is_reindex(layer)) {
          selection = run_reindex(layer, dual, first.selection.pool);
        } else {
          run_reuse(layer, shared, selection);
        }
      }
      swa_valid_rows = std::min<std::size_t>(
          swa_valid_rows + 1, df::attn::kRatio1AttentionWindow - 1);
      ++position;
      return {residuals[layer_count - 1], next_pre[layer_count - 1]};
    } catch (...) {
      usable = false;
      throw;
    }
  }

  void reset() noexcept {
    position = 0;
    swa_valid_rows = 0;
    usable = true;
    full.reset_state();
    for (std::size_t layer = 1; layer < layer_count; ++layer) {
      if (is_reindex(layer)) {
        reindex[reindex_index(layer)]->reset_state();
      } else {
        reuse[reuse_index(layer)]->reset_state();
      }
    }
    next_pre.fill({});
    layer_selected.fill({});
    layer_pools.fill({});
  }

  // CED prefix KV-only step: runs layer-20 hc_pre -> rms_norm -> ratio1_kv,
  // validates generated global rows, commits to compressed history, and clears
  // decoder SWA valid-row count so replay warms up from leading -1 slots.
  void step_kv_only(std::span<const std::uint16_t> residual,
                    std::span<const std::uint32_t> incoming_pre) {
    if (!usable) throw std::logic_error("decoder group session is invalid");
    if (position == capacity) {
      throw std::out_of_range("decoder group capacity is exhausted");
    }
    assert(residual.size() == kCopies * shape.d && residual.data() != nullptr &&
           incoming_pre.size() == kCopies && incoming_pre.data() != nullptr);

    try {
      profile::Layer guard(20);
      auto work = full.view();
      const auto collapsed = work.collapsed_bf16.first(shape.d);
      df::core::hc_pre(
          residual, incoming_pre,
          df::core::HcPreWorkspace{work.pre.collapsed_bits.first(shape.d)},
          collapsed);
      const auto normalized = work.normalized_bf16.first(shape.d);
      df::core::detail::run_rms_norm(
          collapsed, weights.full.attention.norm_weight,
          df::core::RmsNormWorkspace{work.norm.normalized_bits.first(shape.d),
                                     work.norm.weighted_bits.first(shape.d)},
          normalized);
      df::attn::detail::require_finite_bf16(
          normalized, "decoder group kv-only normalized must be finite");

      const std::size_t main_packed_stride = shape.head_dim / 2;
      const std::size_t main_scale_stride = shape.head_dim / 16;
      const std::size_t index_packed_stride = shape.index_head_dim / 2;
      const std::size_t index_scale_stride = shape.index_head_dim / 32;
      const df::attn::Ratio1KvRows new_rows{
          work.attention.new_rows.main_packed.first(main_packed_stride),
          work.attention.new_rows.main_scales.first(main_scale_stride),
          work.attention.new_rows.index_packed.first(index_packed_stride),
          work.attention.new_rows.index_scales.first(index_scale_stride)};
      {
        profile::Scope scope(profile::Component::attention_body);
        (void)df::attn::detail::run_ratio1_kv(
            normalized, position, weights.full.attention.attention.kv,
            work.attention.kv, new_rows, nullptr,
            {shape.d, shape.head_dim, shape.index_head_dim}, max_precision);
      }

      for (const std::uint8_t code : new_rows.main_scales) {
        if (code == 0 || code >= 0x7Fu) {
          throw std::invalid_argument(
              "decoder group kv-only generated main KV scale is invalid");
        }
      }
      const auto index_row =
          work.attention.attention.indexer.indexer.k_row_bf16.first(
              shape.index_head_dim);
      const std::size_t data_shape_values[1] = {index_packed_stride};
      const std::size_t scale_shape_values[1] = {index_scale_stride};
      df::quant::dequantize_index_k(
          new_rows.index_packed, std::span<const std::size_t>(data_shape_values, 1),
          new_rows.index_scales, std::span<const std::size_t>(scale_shape_values, 1),
          index_row);
      df::attn::detail::require_finite_bf16(
          index_row, "decoder group kv-only generated index row is nonfinite");

      const std::size_t row = position;
      auto& compressed = full.state().compressed;
      std::copy_n(new_rows.main_packed.begin(), main_packed_stride,
                  compressed.main_packed.begin() + row * main_packed_stride);
      std::copy_n(new_rows.main_scales.begin(), main_scale_stride,
                  compressed.main_scales.begin() + row * main_scale_stride);
      std::copy_n(new_rows.index_packed.begin(), index_packed_stride,
                  compressed.index_packed.begin() + row * index_packed_stride);
      std::copy_n(new_rows.index_scales.begin(), index_scale_stride,
                  compressed.index_scales.begin() + row * index_scale_stride);
      for (std::size_t layer = 0; layer < layer_count; ++layer) {
        layer_position(layer) = position + 1u;
      }
      swa_valid_rows = 0;
      ++position;
    } catch (...) {
      usable = false;
      throw;
    }
  }
};

DecoderGroupSession::DecoderGroupSession(DecoderGroupWeights weights,
                                         std::uint32_t capacity)
    : impl_(std::make_unique<Impl>(weights, capacity,
          df::attn::detail::kRatio1AttentionModelShape, 2304, 384, 12288,
          kDecoderGroupLayers)) {}

DecoderGroupSession::DecoderGroupSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DecoderGroupSession::~DecoderGroupSession() = default;

DecoderGroupStepResult DecoderGroupSession::step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre) {
  return impl_->step(residual, incoming_pre);
}

void DecoderGroupSession::reset() noexcept { impl_->reset(); }

std::uint32_t DecoderGroupSession::next_position() const noexcept {
  return impl_->position;
}

bool DecoderGroupSession::valid() const noexcept { return impl_->usable; }

namespace detail {

std::unique_ptr<DecoderGroupSession> DecoderGroupAccess::create(
    DecoderGroupWeights weights, std::uint32_t capacity, Shape shape,
    std::size_t intermediate, std::size_t experts, unsigned max_precision,
    std::size_t layer_count) {
  auto impl = std::make_unique<DecoderGroupSession::Impl>(
      weights, capacity, shape, intermediate, experts, max_precision, layer_count);
  return std::unique_ptr<DecoderGroupSession>(new DecoderGroupSession(std::move(impl)));
}

DecoderGroupObservation DecoderGroupAccess::observe(
    const DecoderGroupSession& session) {
  auto& impl = *session.impl_;
  assert(impl.usable && impl.position != 0);
  const std::size_t rows = impl.position;
  const std::size_t local = impl.swa_valid_rows * impl.shape.head_dim;
  DecoderGroupObservation result{};
  result.layers.reserve(impl.layer_count);
  for (std::size_t layer = 0; layer < impl.layer_count; ++layer) {
    result.layers.push_back({impl.layer_position(layer),
        impl.window(layer).first(local), impl.residuals[layer],
        impl.current_kv[layer], impl.next_pre[layer],
        impl.layer_selected[layer], impl.layer_pools[layer]});
  }
  const auto& compressed = impl.full.state().compressed;
  result.main_packed = compressed.main_packed.first(rows * impl.shape.head_dim / 2);
  result.main_scales = compressed.main_scales.first(rows * impl.shape.head_dim / 16);
  result.index_packed = compressed.index_packed.first(rows * impl.shape.index_head_dim / 2);
  result.index_scales = compressed.index_scales.first(rows * impl.shape.index_head_dim / 32);
  result.selected = impl.layer_selected[0];
  result.candidate_blocks = impl.layer_pools[0];
  return result;
}

std::vector<std::uint32_t> DecoderGroupAccess::layer_positions(
    const DecoderGroupSession& session) {
  auto& impl = *session.impl_;
  std::vector<std::uint32_t> result;
  for (std::size_t layer = 0; layer < impl.layer_count; ++layer) {
    result.push_back(impl.layer_position(layer));
  }
  return result;
}

void DecoderGroupAccess::seed(DecoderGroupSession& session,
                               const DecoderGroupInitialState& initial) {
  auto& impl = *session.impl_;
  assert(impl.usable && impl.position == 0 && initial.position < impl.capacity);
  assert(initial.swa_bf16.size() == impl.layer_count);
  const std::size_t rows = initial.position;
  const std::size_t local = std::min<std::size_t>(rows,
      df::attn::kRatio1AttentionWindow - 1) * impl.shape.head_dim;
  auto& compressed = impl.full.state().compressed;
  const auto copy = [](auto from, auto to, std::size_t count) {
    assert(from.size() == count && to.size() >= count);
    std::copy_n(from.begin(), count, to.begin());
  };
  copy(initial.main_packed, compressed.main_packed, rows * impl.shape.head_dim / 2);
  copy(initial.main_scales, compressed.main_scales, rows * impl.shape.head_dim / 16);
  copy(initial.index_packed, compressed.index_packed, rows * impl.shape.index_head_dim / 2);
  copy(initial.index_scales, compressed.index_scales, rows * impl.shape.index_head_dim / 32);
  for (std::size_t layer = 0; layer < impl.layer_count; ++layer) {
    copy(initial.swa_bf16[layer], impl.window(layer), local);
    impl.layer_position(layer) = initial.position;
  }
  impl.swa_valid_rows = std::min<std::size_t>(
      rows, df::attn::kRatio1AttentionWindow - 1);
  impl.position = initial.position;
}

void DecoderGroupAccess::step_kv_only(
    DecoderGroupSession& session, std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre) {
  session.impl_->step_kv_only(residual, incoming_pre);
}

std::size_t DecoderGroupAccess::swa_valid_rows(
    const DecoderGroupSession& session) noexcept {
  return session.impl_->swa_valid_rows;
}

void DecoderGroupAccess::fill_swa(DecoderGroupSession& session,
                                  std::uint16_t bits) noexcept {
  auto& impl = *session.impl_;
  for (std::size_t layer = 0; layer < impl.layer_count; ++layer) {
    const auto buf = impl.window(layer);
    std::fill(buf.begin(), buf.end(), bits);
  }
}

}  // namespace detail
}  // namespace df::block
