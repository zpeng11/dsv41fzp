#include "df/block/decoder_group.h"

#include "decoder_group_detail.h"
#include "decoder_group_storage.h"
#include "ratio1_block_detail.h"
#include "ratio1_reuse_block_detail.h"
#include "../attn/compressed_attention_core.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

// P0074 fixed Full/Reuse group. Each successful Block commits independently;
// a failed evaluation invalidates the session instead of rolling back history.
namespace df::block {
namespace {

using Shape = df::attn::detail::Ratio1AttentionShape;
using ReuseShape = df::attn::detail::Ratio1ReuseAttentionShape;
constexpr std::size_t kCopies = 4;

ReuseShape reuse_shape(Shape shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank};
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
  require_payload(runtime.attention.indexer.wq_b);
  require_payload(runtime.attention.indexer.weights_proj_bf16);
}

void require_payload(const df::attn::Ratio1ReuseAttentionSublayerParams& params) {
  require_payload(params.hc);
  require_payload(params.norm_weight);
  require_payload(params.attention.projection);
  require_payload(params.attention.output_projection);
  require_payload(params.attention.sink);
}

}  // namespace

struct DecoderGroupSession::Impl {
  Shape shape;
  std::size_t intermediate, expert_count;
  unsigned max_precision;
  std::uint32_t capacity, position = 0;
  bool usable = true;
  DecoderGroupWeights weights;
  std::array<std::vector<df::core::RoutedExpert>, 4> expert_descriptors;
  detail::FullStorage full;
  std::array<std::unique_ptr<detail::ReuseStorage>, 3> reuse;
  detail::FfnStorage ffn;
  std::vector<std::uint16_t> attention_residual;
  std::array<std::vector<std::uint16_t>, 4> residuals, current_kv;
  std::array<std::array<std::uint32_t, kCopies>, 4> next_pre{};
  std::vector<std::int32_t> selected, candidate_blocks;

  Impl(DecoderGroupWeights bound, std::uint32_t limit, Shape dimensions,
       std::size_t hidden, std::size_t experts, unsigned precision)
      : shape(dimensions), intermediate(hidden), expert_count(experts),
        max_precision(precision), capacity(checked_capacity(limit)),
        weights(bound), full(shape, capacity),
        ffn(expert_count, shape.d, intermediate),
        attention_residual(kCopies * shape.d),
        selected(std::min<std::size_t>(capacity, df::attn::kRatio1AttentionTopk)),
        candidate_blocks(std::min<std::size_t>(
            (static_cast<std::size_t>(capacity) + df::attn::kCandidateBlockSize - 1) /
                df::attn::kCandidateBlockSize,
            df::attn::kCandidateTopkBlocks)) {
    require_payload(weights.full.attention);
    require_payload(weights.full.ffn, expert_count);
    for (const auto& layer : weights.reuse) {
      require_payload(layer.attention);
      require_payload(layer.ffn, expert_count);
    }
    for (std::size_t layer = 0; layer < 4; ++layer) {
      auto& params = layer == 0 ? weights.full.ffn : weights.reuse[layer - 1].ffn;
      expert_descriptors[layer].assign(params.experts.begin(), params.experts.end());
      params.experts = expert_descriptors[layer];
      residuals[layer].resize(kCopies * shape.d);
      current_kv[layer].resize(shape.head_dim);
      if (layer != 0) {
        reuse[layer - 1] = std::make_unique<detail::ReuseStorage>(shape, capacity);
      }
    }
    validate_binding();
  }

  Ratio1BlockWorkspace full_work() {
    return {full.view(), ffn.view(), attention_residual};
  }

  Ratio1BlockBuffers full_out() {
    return {residuals[0], current_kv[0], selected, candidate_blocks};
  }

  Ratio1ReuseBlockWorkspace reuse_work(std::size_t index) {
    return {reuse[index]->view(), ffn.view(), attention_residual};
  }

  Ratio1ReuseBlockBuffers reuse_out(std::size_t index) {
    return {residuals[index + 1], current_kv[index + 1]};
  }

  void validate_binding() {
    const std::array<std::uint32_t, kCopies> pre{};
    detail::validate_ratio1_block_step(
        residuals[0], pre, 0, full.state(), weights.full, full_work(), full_out(),
        nullptr, shape, intermediate, expert_count, max_precision);
    const std::vector<std::uint8_t> packed(shape.head_dim / 2);
    const std::vector<std::uint8_t> scales(shape.head_dim / 16, 0x01u);
    const std::array<std::int32_t, 1> slot{0};
    const df::attn::Ratio1ReuseAttentionSharedHistory shared{packed, scales};
    const df::attn::Ratio1ReuseSelection selection{0, 1, slot};
    for (std::size_t index = 0; index < 3; ++index) {
      detail::validate_ratio1_reuse_block_step(
          residuals[index + 1], pre, 0, reuse[index]->state(), shared, selection,
          weights.reuse[index], reuse_work(index), reuse_out(index), nullptr,
          reuse_shape(shape), intermediate, expert_count, max_precision);
    }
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
      const auto first = detail::run_ratio1_block_step(
          residual, incoming_pre, position, full.state(), weights.full,
          full_work(), full_out(), nullptr, shape, intermediate, expert_count,
          max_precision);
      next_pre[0] = first.next_pre_bits;
      const df::attn::Ratio1ReuseSelection selection{
          first.selection.pool.position, first.selection.pool.visible_rows,
          first.selection.selected};
      const auto shared = full.shared_history(static_cast<std::size_t>(position) + 1);
      for (std::size_t index = 0; index < 3; ++index) {
        const auto result = detail::run_ratio1_reuse_block_step(
            residuals[index], next_pre[index], position, reuse[index]->state(),
            shared, selection, weights.reuse[index], reuse_work(index),
            reuse_out(index), nullptr, reuse_shape(shape), intermediate, expert_count,
            max_precision);
        next_pre[index + 1] = result.next_pre_bits;
      }
      ++position;
      return {residuals.back(), next_pre.back()};
    } catch (...) {
      usable = false;
      throw;
    }
  }
};

DecoderGroupSession::DecoderGroupSession(DecoderGroupWeights weights,
                                         std::uint32_t capacity)
    : impl_(std::make_unique<Impl>(weights, capacity,
          df::attn::detail::kRatio1AttentionModelShape, 2304, 384, 12288)) {}

DecoderGroupSession::DecoderGroupSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DecoderGroupSession::~DecoderGroupSession() = default;

DecoderGroupStepResult DecoderGroupSession::step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre) {
  return impl_->step(residual, incoming_pre);
}

std::uint32_t DecoderGroupSession::next_position() const noexcept {
  return impl_->position;
}

bool DecoderGroupSession::valid() const noexcept { return impl_->usable; }

namespace detail {

std::unique_ptr<DecoderGroupSession> DecoderGroupAccess::create(
    DecoderGroupWeights weights, std::uint32_t capacity, Shape shape,
    std::size_t intermediate, std::size_t experts, unsigned max_precision) {
  auto impl = std::make_unique<DecoderGroupSession::Impl>(
      weights, capacity, shape, intermediate, experts, max_precision);
  return std::unique_ptr<DecoderGroupSession>(new DecoderGroupSession(std::move(impl)));
}

DecoderGroupObservation DecoderGroupAccess::observe(
    const DecoderGroupSession& session) {
  const auto& impl = *session.impl_;
  assert(impl.usable && impl.position != 0);
  const std::size_t rows = impl.position;
  const std::size_t local = std::min<std::size_t>(rows,
      df::attn::kRatio1AttentionWindow - 1) * impl.shape.head_dim;
  DecoderGroupObservation result{};
  result.layers[0] = {impl.full.state().next_position,
      impl.full.state().swa_bf16.first(local), impl.residuals[0],
      impl.current_kv[0], impl.next_pre[0]};
  for (std::size_t index = 0; index < 3; ++index) {
    result.layers[index + 1] = {impl.reuse[index]->state().next_position,
        impl.reuse[index]->state().swa_bf16.first(local), impl.residuals[index + 1],
        impl.current_kv[index + 1], impl.next_pre[index + 1]};
  }
  const auto& compressed = impl.full.state().compressed;
  result.main_packed = compressed.main_packed.first(rows * impl.shape.head_dim / 2);
  result.main_scales = compressed.main_scales.first(rows * impl.shape.head_dim / 16);
  result.index_packed = compressed.index_packed.first(rows * impl.shape.index_head_dim / 2);
  result.index_scales = compressed.index_scales.first(rows * impl.shape.index_head_dim / 32);
  result.selected = std::span<const std::int32_t>(impl.selected).first(
      std::min<std::size_t>(rows, df::attn::kRatio1AttentionTopk));
  result.candidate_blocks = std::span<const std::int32_t>(impl.candidate_blocks).first(
      std::min<std::size_t>((rows + df::attn::kCandidateBlockSize - 1) /
          df::attn::kCandidateBlockSize, df::attn::kCandidateTopkBlocks));
  return result;
}

void DecoderGroupAccess::seed(DecoderGroupSession& session,
                               const DecoderGroupInitialState& initial) {
  auto& impl = *session.impl_;
  assert(impl.usable && impl.position == 0 && initial.position < impl.capacity);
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
  copy(initial.swa_bf16[0], impl.full.state().swa_bf16, local);
  impl.full.state().next_position = initial.position;
  for (std::size_t index = 0; index < 3; ++index) {
    copy(initial.swa_bf16[index + 1], impl.reuse[index]->state().swa_bf16, local);
    impl.reuse[index]->state().next_position = initial.position;
  }
  impl.position = initial.position;
}

}  // namespace detail
}  // namespace df::block
