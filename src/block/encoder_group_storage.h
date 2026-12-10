#pragma once

#include "df/attn/engram.h"
#include "df/attn/swa_attention.h"
#include "ratio2_block.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Encoder state and workspaces. Views borrow the owning vectors; owners cannot
// be copied or moved.
namespace df::block::detail {

namespace attn = df::attn;
namespace core = df::core;

inline std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

// One layer.0/1 SWA window and its complete Block workspace.
class EncoderSwaStorage {
 public:
  EncoderSwaStorage(attn::detail::SwaAttentionShape shape, std::size_t capacity)
      : shape_(shape), capacity_(capacity), position_(0) {
    assert(capacity_ > 0 && shape_.d != 0 && shape_.q_rank != 0 &&
           shape_.heads != 0 && shape_.head_dim != 0 && shape_.groups != 0 &&
           shape_.o_rank != 0);
    const std::size_t q_count = shape_.heads * shape_.head_dim;
    const std::size_t middle = shape_.groups * shape_.o_rank;
    const std::size_t window_rows = std::min(capacity_, attn::kSwaWindow - 1);
    const std::size_t slots = capacity_ == 1 ? 1 : attn::kSwaWindow;
    const std::size_t blocks = div_ceil(slots, attn::kAttentionBlock);

    window_.assign(window_rows * shape_.head_dim, 0);
    attention_window_.assign(
        std::min<std::size_t>(capacity_, attn::kSwaWindow) * shape_.head_dim, 0);

    pre_bits_.assign(shape_.d, 0);
    norm_normalized_.assign(shape_.d, 0);
    norm_weighted_.assign(shape_.d, 0);
    post_expanded_.assign(core::kMhcCopies * shape_.d, 0);
    post_mixed_.assign(core::kMhcCopies * shape_.d, 0);
    post_merged_.assign(core::kMhcCopies * shape_.d, 0);
    collapsed_.assign(shape_.d, 0);
    normalized_.assign(shape_.d, 0);
    swa_hidden_.assign(q_count, 0);
    current_kv_.assign(shape_.head_dim, 0);

    q_a_codes_.assign(shape_.d, 0);
    q_a_scales_.assign(shape_.d / 32, 0);
    q_b_codes_.assign(shape_.q_rank, 0);
    q_b_scales_.assign(shape_.q_rank / 32, 0);
    kv_linear_codes_.assign(shape_.d, 0);
    kv_linear_scales_.assign(shape_.d / 32, 0);
    q_norm_normalized_.assign(shape_.q_rank, 0);
    q_norm_weighted_.assign(shape_.q_rank, 0);
    kv_norm_normalized_.assign(shape_.head_dim, 0);
    kv_norm_weighted_.assign(shape_.head_dim, 0);
    q_a_bf16_.assign(shape_.q_rank, 0);
    qr_bf16_.assign(shape_.q_rank, 0);
    kv_projected_bf16_.assign(shape_.head_dim, 0);
    q_bf16_.assign(q_count, 0);
    kv_bf16_.assign(shape_.head_dim, 0);

    projected_q_.assign(q_count, 0);
    projected_kv_.assign(shape_.head_dim, 0);
    forward_rope_bits_.assign((shape_.heads + 1) * core::kRopeDim, 0);
    inverse_rope_bits_.assign(shape_.heads * core::kRopeDim, 0);
    rotated_q_.assign(q_count, 0);
    rotated_kv_.assign(shape_.head_dim, 0);
    work_current_kv_.assign(shape_.head_dim, 0);
    kv_codes_.assign(shape_.head_dim, 0);
    kv_scales_.assign(shape_.head_dim / 32, 0);
    indices_.assign(slots, 0);

    score_bits_.assign(shape_.heads * slots, 0);
    exp_bits_.assign(shape_.heads * slots, 0);
    weight_bf16_.assign(shape_.heads * slots, 0);
    max_bits_.assign(shape_.heads * blocks, 0);
    rescale_bits_.assign(shape_.heads * blocks, 0);
    block_sum_bits_.assign(shape_.heads * blocks, 0);
    running_sum_bits_.assign(shape_.heads * blocks, 0);
    numerator_bits_.assign(q_count, 0);
    normalized_bits_.assign(q_count, 0);
    sink_exp_bits_.assign(shape_.heads, 0);
    normalizer_bits_.assign(shape_.heads, 0);
    attention_bf16_.assign(q_count, 0);
    inverse_bf16_.assign(q_count, 0);

    wo_a_accumulator_bits_.assign(middle, 0);
    wo_a_bf16_.assign(middle, 0);
    wo_b_input_codes_.assign(middle, 0);
    wo_b_input_scales_.assign(middle / 32, 0);
    wo_b_result_bf16_.assign(shape_.d, 0);
    hidden_bf16_.assign(shape_.d, 0);

    residual_.assign(core::kMhcCopies * shape_.d, 0);
    attention_residual_.assign(core::kMhcCopies * shape_.d, 0);
    block_current_kv_.assign(shape_.head_dim, 0);
  }

  EncoderSwaStorage(const EncoderSwaStorage&) = delete;
  EncoderSwaStorage& operator=(const EncoderSwaStorage&) = delete;
  EncoderSwaStorage(EncoderSwaStorage&&) = delete;
  EncoderSwaStorage& operator=(EncoderSwaStorage&&) = delete;

  // Attaches the shared FFN workspace and this layer's formal output rows.
  SwaBlockWorkspace view(core::FfnWorkspace ffn) {
    attn::SwaSublayerWorkspace sublayer{};
    sublayer.pre.collapsed_bits = pre_bits_;
    sublayer.norm.normalized_bits = norm_normalized_;
    sublayer.norm.weighted_bits = norm_weighted_;
    sublayer.post.expanded_bits = post_expanded_;
    sublayer.post.mixed_bits = post_mixed_;
    sublayer.post.merged_bits = post_merged_;
    sublayer.collapsed_bf16 = collapsed_;
    sublayer.normalized_bf16 = normalized_;
    sublayer.swa_hidden_bf16 = swa_hidden_;
    sublayer.current_kv_bf16 = block_current_kv_;
    sublayer.attention = attention_workspace();
    return {sublayer, ffn, attention_residual_, block_current_kv_};
  }

  std::span<std::uint16_t> window() { return window_; }
  std::span<const std::uint16_t> window() const { return window_; }
  std::span<std::uint16_t> residual() { return residual_; }
  std::span<const std::uint16_t> residual() const { return residual_; }
  std::span<std::uint16_t> current_kv() { return current_kv_; }
  std::span<const std::uint16_t> current_kv() const { return current_kv_; }
  std::span<const std::uint16_t> collapsed() const { return collapsed_; }
  std::span<const std::uint16_t> normalized() const { return normalized_; }
  std::uint32_t& position() { return position_; }
  std::uint32_t position() const { return position_; }
  void reset_state() noexcept {
    position_ = 0;
    std::fill(window_.begin(), window_.end(), std::uint16_t{0});
  }

 private:
  attn::SwaAttentionWorkspace attention_workspace() {
    attn::SwaAttentionWorkspace work{};
    work.projection.q_a_linear = {q_a_codes_, q_a_scales_};
    work.projection.q_b_linear = {q_b_codes_, q_b_scales_};
    work.projection.kv_linear = {kv_linear_codes_, kv_linear_scales_};
    work.projection.q_norm = {q_norm_normalized_, q_norm_weighted_};
    work.projection.kv_norm = {kv_norm_normalized_, kv_norm_weighted_};
    work.projection.q_a_bf16 = q_a_bf16_;
    work.projection.qr_bf16 = qr_bf16_;
    work.projection.kv_projected_bf16 = kv_projected_bf16_;
    work.projection.q_bf16 = q_bf16_;
    work.projection.kv_bf16 = kv_bf16_;
    work.projected_q_bf16 = projected_q_;
    work.projected_kv_bf16 = projected_kv_;
    work.forward_rope.rotated_bits = forward_rope_bits_;
    work.inverse_rope.rotated_bits = inverse_rope_bits_;
    work.rotated_q_bf16 = rotated_q_;
    work.rotated_kv_bf16 = rotated_kv_;
    work.kv_codes = kv_codes_;
    work.kv_scales = kv_scales_;
    work.current_kv_bf16 = work_current_kv_;
    work.window_bf16 = attention_window_;
    work.indices = indices_;
    work.attention = {score_bits_,          exp_bits_,
                      weight_bf16_,         max_bits_,
                      rescale_bits_,        block_sum_bits_,
                      running_sum_bits_,    numerator_bits_,
                      normalized_bits_,     sink_exp_bits_,
                      normalizer_bits_};
    work.attention_bf16 = attention_bf16_;
    work.inverse_bf16 = inverse_bf16_;
    work.output_projection.wo_a.accumulator_bits = wo_a_accumulator_bits_;
    work.output_projection.wo_a_bf16 = wo_a_bf16_;
    work.output_projection.wo_b.input_codes = wo_b_input_codes_;
    work.output_projection.wo_b.input_scales = wo_b_input_scales_;
    work.output_projection.result_bf16 = wo_b_result_bf16_;
    work.hidden_bf16 = hidden_bf16_;
    return work;
  }

  attn::detail::SwaAttentionShape shape_;
  std::size_t capacity_;
  std::uint32_t position_;

  std::vector<std::uint16_t> window_;
  std::vector<std::uint16_t> attention_window_;
  std::vector<std::uint32_t> pre_bits_, norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_, swa_hidden_,
      current_kv_;
  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_,
      kv_linear_codes_, kv_linear_scales_, kv_codes_, kv_scales_;
  std::vector<std::uint32_t> q_norm_normalized_, q_norm_weighted_,
      kv_norm_normalized_, kv_norm_weighted_;
  std::vector<std::uint16_t> q_a_bf16_, qr_bf16_, kv_projected_bf16_, q_bf16_,
      kv_bf16_;
  std::vector<std::uint16_t> projected_q_, projected_kv_;
  std::vector<std::uint32_t> forward_rope_bits_, inverse_rope_bits_;
  std::vector<std::uint16_t> rotated_q_, rotated_kv_, work_current_kv_;
  std::vector<std::int32_t> indices_;
  std::vector<std::uint32_t> score_bits_, exp_bits_, max_bits_, rescale_bits_,
      block_sum_bits_, running_sum_bits_, numerator_bits_, normalized_bits_,
      sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> weight_bf16_, attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> wo_b_result_bf16_, hidden_bf16_;
  std::vector<std::uint16_t> residual_, attention_residual_, block_current_kv_;
};

// One Engram projection workspace and its staged BF16 output.
class EncoderEngramStorage {
 public:
  EncoderEngramStorage(attn::detail::EngramShape shape, std::size_t d)
      : shape_(shape), d_(d) {
    assert(shape_.c != 0 && shape_.j != 0 && d_ != 0);
    const std::size_t hidden = core::kMhcCopies * d_;
    const std::size_t key_length = shape_.c * shape_.j;
    const std::size_t scale_length = shape_.c * (shape_.j / 32);
    rows_bf16_.assign(key_length, 0);
    input_codes_.assign(key_length, 0);
    input_scales_.assign(scale_length, 0);
    kv_bf16_.assign(hidden + d_, 0);
    merged_bits_.assign(hidden, 0);
    residual_.assign(hidden, 0);
  }

  EncoderEngramStorage(const EncoderEngramStorage&) = delete;
  EncoderEngramStorage& operator=(const EncoderEngramStorage&) = delete;
  EncoderEngramStorage(EncoderEngramStorage&&) = delete;
  EncoderEngramStorage& operator=(EncoderEngramStorage&&) = delete;

  attn::EngramWorkspace view() {
    return {rows_bf16_, {input_codes_, input_scales_}, kv_bf16_, merged_bits_};
  }
  attn::detail::EngramShape shape() const { return shape_; }
  std::span<std::uint16_t> residual() { return residual_; }
  std::span<const std::uint16_t> residual() const { return residual_; }

 private:
  attn::detail::EngramShape shape_;
  std::size_t d_;
  std::vector<std::uint16_t> rows_bf16_, kv_bf16_, residual_;
  std::vector<std::uint8_t> input_codes_, input_scales_;
  std::vector<std::uint32_t> merged_bits_;
};

// One ratio-2 Full layer: independent compressed history, pending and window.
class EncoderFullStorage {
 public:
  EncoderFullStorage(attn::detail::CompressedAttentionShape shape, std::size_t capacity)
      : shape_(shape), capacity_(capacity) {
    assert(capacity_ > 0 && shape_.d != 0 && shape_.q_rank != 0 &&
           shape_.heads != 0 && shape_.head_dim != 0 && shape_.groups != 0 &&
           shape_.o_rank != 0 && shape_.index_heads != 0 &&
           shape_.index_head_dim != 0 && shape_.head_dim >= core::kRopeDim &&
           shape_.index_head_dim >= core::kRopeDim);
    const std::size_t q_count = shape_.heads * shape_.head_dim;
    const std::size_t middle = shape_.groups * shape_.o_rank;
    const std::size_t head_dim = shape_.head_dim;
    const std::size_t index_head_dim = shape_.index_head_dim;
    const std::size_t rows = div_ceil(capacity_, 2);
    const std::size_t local_rows = std::min(capacity_, attn::kCompressedAttentionWindow - 1);
    const std::size_t selected_rows = std::min(attn::kCompressedAttentionTopk, rows);
    const std::size_t local_slots =
        capacity_ == 1 ? 1 : attn::kCompressedAttentionWindow;
    candidate_rows_ = local_rows + 1 + selected_rows;
    slots_ = local_slots + selected_rows;
    blocks_ = div_ceil(slots_, attn::kAttentionBlock);

    main_packed_.assign(rows * (head_dim / 2), 0);
    main_scales_.assign(rows * (head_dim / 16), 0);
    index_packed_.assign(rows * (index_head_dim / 2), 0);
    index_scales_.assign(rows * (index_head_dim / 32), 0);
    swa_.assign(local_rows * head_dim, 0);
    pending_kv_.assign(head_dim, 0);
    pending_score_.assign(head_dim, 0);
    staged_pending_kv_.assign(head_dim, 0);
    staged_pending_score_.assign(head_dim, 0);
    new_main_packed_.assign(head_dim / 2, 0);
    new_main_scales_.assign(head_dim / 16, 0);
    new_index_packed_.assign(index_head_dim / 2, 0);
    new_index_scales_.assign(index_head_dim / 32, 0);
    selected_.assign(selected_rows, 0);
    staged_selected_.assign(selected_rows, 0);

    pre_bits_.assign(shape_.d, 0);
    norm_normalized_.assign(shape_.d, 0);
    norm_weighted_.assign(shape_.d, 0);
    post_expanded_.assign(core::kMhcCopies * shape_.d, 0);
    post_mixed_.assign(core::kMhcCopies * shape_.d, 0);
    post_merged_.assign(core::kMhcCopies * shape_.d, 0);
    collapsed_.assign(shape_.d, 0);
    normalized_.assign(shape_.d, 0);
    attention_hidden_.assign(shape_.d, 0);

    compressor_kv_.assign(head_dim, 0);
    compressor_score_.assign(head_dim, 0);
    compressor_pooled_.assign(head_dim, 0);
    compressor_norm_input_.assign(head_dim, 0);
    compressor_norm_normalized_.assign(head_dim, 0);
    compressor_norm_weighted_.assign(head_dim, 0);
    kv_wk_accumulator_.assign(index_head_dim, 0);
    kv_norm_normalized_.assign(index_head_dim, 0);
    kv_norm_weighted_.assign(index_head_dim, 0);
    kv_index_rope_.assign(core::kRopeDim, 0);
    kv_main_rope_.assign(core::kRopeDim, 0);
    kv_index_projected_.assign(index_head_dim, 0);
    kv_index_normalized_.assign(index_head_dim, 0);
    kv_index_rotated_.assign(index_head_dim, 0);
    kv_main_rotated_.assign(head_dim, 0);
    latent_.assign(head_dim, 0);

    q_a_codes_.assign(shape_.d, 0);
    q_a_scales_.assign(shape_.d / 32, 0);
    q_b_codes_.assign(shape_.q_rank, 0);
    q_b_scales_.assign(shape_.q_rank / 32, 0);
    kv_linear_codes_.assign(shape_.d, 0);
    kv_linear_scales_.assign(shape_.d / 32, 0);
    q_norm_projection_normalized_.assign(shape_.q_rank, 0);
    q_norm_projection_weighted_.assign(shape_.q_rank, 0);
    kv_norm_projection_normalized_.assign(head_dim, 0);
    kv_norm_projection_weighted_.assign(head_dim, 0);
    q_a_bf16_.assign(shape_.q_rank, 0);
    qr_bf16_.assign(shape_.q_rank, 0);
    kv_projected_bf16_.assign(head_dim, 0);
    q_bf16_.assign(q_count, 0);
    kv_bf16_.assign(head_dim, 0);
    projected_q_.assign(q_count, 0);
    projected_kv_.assign(head_dim, 0);
    forward_rope_.assign((shape_.heads + 1) * core::kRopeDim, 0);
    inverse_rope_.assign(shape_.heads * core::kRopeDim, 0);
    rotated_q_.assign(q_count, 0);
    rotated_kv_.assign(head_dim, 0);
    kv_codes_.assign(head_dim, 0);
    kv_scales_.assign(head_dim / 32, 0);
    work_current_kv_.assign(head_dim, 0);

    index_q_codes_.assign(shape_.q_rank, 0);
    index_q_scales_.assign(shape_.q_rank / 32, 0);
    index_weights_accumulator_.assign(shape_.index_heads, 0);
    index_q_rope_.assign(core::kRopeDim, 0);
    index_width_ = shape_.index_heads * index_head_dim;
    index_q_projected_.assign(index_width_, 0);
    index_q_rotated_.assign(index_width_, 0);
    index_q_reconstructed_.assign(index_width_, 0);
    index_q_packed_.assign(index_width_ / 2, 0);
    index_q_scales_packed_.assign(index_width_ / 32, 0);
    index_weights_projected_.assign(shape_.index_heads, 0);
    index_weights_scaled_.assign(shape_.index_heads, 0);
    index_k_row_.assign(index_head_dim, 0);
    index_score_.assign(rows, 0);

    candidates_.assign(candidate_rows_ * head_dim, 0);
    indices_.assign(slots_, 0);
    score_bits_.assign(shape_.heads * slots_, 0);
    exp_bits_.assign(shape_.heads * slots_, 0);
    weight_bf16_.assign(shape_.heads * slots_, 0);
    max_bits_.assign(shape_.heads * blocks_, 0);
    rescale_bits_.assign(shape_.heads * blocks_, 0);
    block_sum_bits_.assign(shape_.heads * blocks_, 0);
    running_sum_bits_.assign(shape_.heads * blocks_, 0);
    numerator_bits_.assign(q_count, 0);
    normalized_bits_.assign(q_count, 0);
    sink_exp_bits_.assign(shape_.heads, 0);
    normalizer_bits_.assign(shape_.heads, 0);
    attention_bf16_.assign(q_count, 0);
    inverse_bf16_.assign(q_count, 0);
    wo_a_accumulator_bits_.assign(middle, 0);
    wo_a_bf16_.assign(middle, 0);
    wo_b_input_codes_.assign(middle, 0);
    wo_b_input_scales_.assign(middle / 32, 0);
    wo_b_result_bf16_.assign(shape_.d, 0);
    hidden_bf16_.assign(shape_.d, 0);
    residual_.assign(core::kMhcCopies * shape_.d, 0);
    current_kv_.assign(head_dim, 0);
    attention_residual_.assign(core::kMhcCopies * shape_.d, 0);

    state_.next_position = 0;
    state_.pending_kv_bits = pending_kv_;
    state_.pending_score_bits = pending_score_;
    state_.compressed = {main_packed_, main_scales_, index_packed_,
                         index_scales_};
    state_.swa_bf16 = swa_;
  }

  EncoderFullStorage(const EncoderFullStorage&) = delete;
  EncoderFullStorage& operator=(const EncoderFullStorage&) = delete;
  EncoderFullStorage(EncoderFullStorage&&) = delete;
  EncoderFullStorage& operator=(EncoderFullStorage&&) = delete;

  // The staged pending and new row are independent of the committed state; the
  // Block copies them into their slots only after FFN succeeds.
  Ratio2BlockWorkspace view(core::FfnWorkspace ffn) {
    Ratio2BlockWorkspace work{};
    work.pre.collapsed_bits = pre_bits_;
    work.norm.normalized_bits = norm_normalized_;
    work.norm.weighted_bits = norm_weighted_;
    work.post.expanded_bits = post_expanded_;
    work.post.mixed_bits = post_mixed_;
    work.post.merged_bits = post_merged_;
    work.collapsed_bf16 = collapsed_;
    work.normalized_bf16 = normalized_;

    work.attention.compressor = {compressor_kv_, compressor_score_,
                                 compressor_pooled_, compressor_norm_input_,
                                 {compressor_norm_normalized_,
                                  compressor_norm_weighted_}};
    work.attention.compressed_kv = {
        {kv_wk_accumulator_},
        {kv_norm_normalized_, kv_norm_weighted_},
        {kv_index_rope_},
        {kv_main_rope_},
        kv_index_projected_,
        kv_index_normalized_,
        kv_index_rotated_,
        kv_main_rotated_};
    work.attention.attention = attention_workspace();
    work.attention.latent_bf16 = latent_;

    work.staging = {staged_pending_kv_,
                    staged_pending_score_,
                    {new_main_packed_, new_main_scales_, new_index_packed_,
                     new_index_scales_},
                    attention_hidden_,
                    work_current_kv_,
                    staged_selected_};
    work.ffn = ffn;
    work.attention_residual_bf16 = attention_residual_;
    return work;
  }

  Ratio2BlockBuffers out() { return {residual_, current_kv_, selected_}; }

  attn::CompressedAttentionRuntimeState& state() { return state_; }
  const attn::CompressedAttentionRuntimeState& state() const {
    return state_;
  }
  std::uint32_t& position() { return state_.next_position; }
  std::uint32_t position() const { return state_.next_position; }
  std::span<std::uint16_t> window() { return swa_; }
  std::span<const std::uint16_t> window() const { return swa_; }
  std::span<const std::uint16_t> residual() const { return residual_; }
  std::span<const std::uint16_t> current_kv() const { return current_kv_; }
  std::span<const std::uint16_t> collapsed() const { return collapsed_; }
  std::span<const std::uint16_t> normalized() const { return normalized_; }
  std::span<const std::int32_t> selected() const { return selected_; }
  const std::vector<std::uint32_t>& pending_kv() const { return pending_kv_; }
  const std::vector<std::uint32_t>& pending_score() const {
    return pending_score_;
  }
  std::span<const std::uint8_t> main_packed(std::size_t rows) const {
    return std::span<const std::uint8_t>(main_packed_)
        .first(rows * (shape_.head_dim / 2));
  }
  std::span<const std::uint8_t> main_scales(std::size_t rows) const {
    return std::span<const std::uint8_t>(main_scales_)
        .first(rows * (shape_.head_dim / 16));
  }
  std::span<const std::uint8_t> index_packed(std::size_t rows) const {
    return std::span<const std::uint8_t>(index_packed_)
        .first(rows * (shape_.index_head_dim / 2));
  }
  std::span<const std::uint8_t> index_scales(std::size_t rows) const {
    return std::span<const std::uint8_t>(index_scales_)
        .first(rows * (shape_.index_head_dim / 32));
  }
  std::size_t local_window_rows(std::uint32_t position) const {
    return std::min<std::size_t>(position,
                                 attn::kCompressedAttentionWindow - 1);
  }
  void reset_state() noexcept {
    state_.next_position = 0;
    std::fill(swa_.begin(), swa_.end(), std::uint16_t{0});
    std::fill(pending_kv_.begin(), pending_kv_.end(), std::uint32_t{0});
    std::fill(pending_score_.begin(), pending_score_.end(), std::uint32_t{0});
  }

 private:
  attn::CompressedAttentionWorkspace attention_workspace() {
    attn::CompressedAttentionWorkspace work{};
    work.projection.q_a_linear = {q_a_codes_, q_a_scales_};
    work.projection.q_b_linear = {q_b_codes_, q_b_scales_};
    work.projection.kv_linear = {kv_linear_codes_, kv_linear_scales_};
    work.projection.q_norm = {q_norm_projection_normalized_,
                              q_norm_projection_weighted_};
    work.projection.kv_norm = {kv_norm_projection_normalized_,
                               kv_norm_projection_weighted_};
    work.projection.q_a_bf16 = q_a_bf16_;
    work.projection.qr_bf16 = qr_bf16_;
    work.projection.kv_projected_bf16 = kv_projected_bf16_;
    work.projection.q_bf16 = q_bf16_;
    work.projection.kv_bf16 = kv_bf16_;
    work.qr_bf16 = qr_bf16_;
    work.projected_q_bf16 = projected_q_;
    work.projected_kv_bf16 = projected_kv_;
    work.forward_rope.rotated_bits = forward_rope_;
    work.inverse_rope.rotated_bits = inverse_rope_;
    work.rotated_q_bf16 = rotated_q_;
    work.rotated_kv_bf16 = rotated_kv_;
    work.kv_codes = kv_codes_;
    work.kv_scales = kv_scales_;
    work.current_kv_bf16 = work_current_kv_;
    work.indexer.q_projection = {index_q_codes_, index_q_scales_};
    work.indexer.weights_projection.accumulator_bits =
        index_weights_accumulator_;
    work.indexer.q_rope.rotated_bits = index_q_rope_;
    work.indexer.q_projected_bf16 = index_q_projected_;
    work.indexer.q_rotated_bf16 = index_q_rotated_;
    work.indexer.q_reconstructed_bf16 = index_q_reconstructed_;
    work.indexer.q_packed = index_q_packed_;
    work.indexer.q_scales = index_q_scales_packed_;
    work.indexer.weights_projected_bf16 = index_weights_projected_;
    work.indexer.weights_scaled_bf16 = index_weights_scaled_;
    work.indexer.k_row_bf16 = index_k_row_;
    work.indexer.score_bf16 = index_score_;
    work.indexer.selected = staged_selected_;
    work.selected = staged_selected_;
    work.candidates_bf16 = candidates_;
    work.indices = indices_;
    work.attention = {score_bits_,       exp_bits_,
                      weight_bf16_,      max_bits_,
                      rescale_bits_,     block_sum_bits_,
                      running_sum_bits_, numerator_bits_,
                      normalized_bits_,  sink_exp_bits_,
                      normalizer_bits_};
    work.attention_bf16 = attention_bf16_;
    work.inverse_bf16 = inverse_bf16_;
    work.output_projection.wo_a.accumulator_bits = wo_a_accumulator_bits_;
    work.output_projection.wo_a_bf16 = wo_a_bf16_;
    work.output_projection.wo_b.input_codes = wo_b_input_codes_;
    work.output_projection.wo_b.input_scales = wo_b_input_scales_;
    work.output_projection.result_bf16 = wo_b_result_bf16_;
    work.hidden_bf16 = hidden_bf16_;
    return work;
  }

  attn::detail::CompressedAttentionShape shape_;
  std::size_t capacity_, candidate_rows_, slots_, blocks_, index_width_;

  std::vector<std::uint8_t> main_packed_, main_scales_, index_packed_,
      index_scales_;
  std::vector<std::uint16_t> swa_;
  std::vector<std::uint32_t> pending_kv_, pending_score_,
      staged_pending_kv_, staged_pending_score_;
  std::vector<std::uint8_t> new_main_packed_, new_main_scales_,
      new_index_packed_, new_index_scales_;
  std::vector<std::int32_t> selected_, staged_selected_;
  attn::CompressedAttentionRuntimeState state_{};

  std::vector<std::uint32_t> pre_bits_, norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_, attention_hidden_;
  std::vector<std::uint32_t> compressor_kv_, compressor_score_,
      compressor_pooled_, compressor_norm_normalized_,
      compressor_norm_weighted_;
  std::vector<std::uint16_t> compressor_norm_input_;
  std::vector<std::uint32_t> kv_wk_accumulator_, kv_norm_normalized_,
      kv_norm_weighted_, kv_index_rope_, kv_main_rope_;
  std::vector<std::uint16_t> kv_index_projected_, kv_index_normalized_,
      kv_index_rotated_, kv_main_rotated_, latent_;
  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_,
      kv_linear_codes_, kv_linear_scales_, kv_codes_, kv_scales_;
  std::vector<std::uint32_t> q_norm_projection_normalized_,
      q_norm_projection_weighted_, kv_norm_projection_normalized_,
      kv_norm_projection_weighted_;
  std::vector<std::uint16_t> q_a_bf16_, qr_bf16_, kv_projected_bf16_, q_bf16_,
      kv_bf16_, projected_q_, projected_kv_, rotated_q_, rotated_kv_,
      work_current_kv_;
  std::vector<std::uint32_t> forward_rope_, inverse_rope_;
  std::vector<std::uint8_t> index_q_codes_, index_q_scales_,
      index_q_packed_, index_q_scales_packed_;
  std::vector<std::uint32_t> index_weights_accumulator_, index_q_rope_;
  std::vector<std::uint16_t> index_q_projected_, index_q_rotated_,
      index_q_reconstructed_, index_weights_projected_,
      index_weights_scaled_, index_k_row_, index_score_;
  std::vector<std::uint16_t> candidates_;
  std::vector<std::int32_t> indices_;
  std::vector<std::uint32_t> score_bits_, exp_bits_, max_bits_, rescale_bits_,
      block_sum_bits_, running_sum_bits_, numerator_bits_, normalized_bits_,
      sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> weight_bf16_, attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> wo_b_result_bf16_, hidden_bf16_;
  std::vector<std::uint16_t> residual_, current_kv_, attention_residual_;
};

// One ratio-2 Reuse layer: own window, borrowed Full prefix and selection.
class EncoderReuseStorage {
 public:
  EncoderReuseStorage(attn::detail::ReuseCompressedAttentionShape shape,
               std::size_t capacity)
      : shape_(shape), capacity_(capacity) {
    assert(capacity_ > 0 && shape_.d != 0 && shape_.q_rank != 0 &&
           shape_.heads != 0 && shape_.head_dim != 0 && shape_.groups != 0 &&
           shape_.o_rank != 0 && shape_.head_dim >= core::kRopeDim);
    const std::size_t q_count = shape_.heads * shape_.head_dim;
    const std::size_t middle = shape_.groups * shape_.o_rank;
    const std::size_t head_dim = shape_.head_dim;
    const std::size_t rows = div_ceil(capacity_, 2);
    const std::size_t local_rows = std::min(capacity_, attn::kCompressedAttentionWindow - 1);
    const std::size_t selected_rows = std::min(attn::kCompressedAttentionTopk, rows);
    const std::size_t local_slots =
        capacity_ == 1 ? 1 : attn::kCompressedAttentionWindow;
    candidate_rows_ = local_rows + 1 + selected_rows;
    slots_ = local_slots + selected_rows;
    blocks_ = div_ceil(slots_, attn::kAttentionBlock);

    swa_.assign(local_rows * head_dim, 0);
    pre_bits_.assign(shape_.d, 0);
    norm_normalized_.assign(shape_.d, 0);
    norm_weighted_.assign(shape_.d, 0);
    post_expanded_.assign(core::kMhcCopies * shape_.d, 0);
    post_mixed_.assign(core::kMhcCopies * shape_.d, 0);
    post_merged_.assign(core::kMhcCopies * shape_.d, 0);
    collapsed_.assign(shape_.d, 0);
    normalized_.assign(shape_.d, 0);
    attention_hidden_.assign(shape_.d, 0);

    q_a_codes_.assign(shape_.d, 0);
    q_a_scales_.assign(shape_.d / 32, 0);
    q_b_codes_.assign(shape_.q_rank, 0);
    q_b_scales_.assign(shape_.q_rank / 32, 0);
    kv_linear_codes_.assign(shape_.d, 0);
    kv_linear_scales_.assign(shape_.d / 32, 0);
    q_norm_normalized_.assign(shape_.q_rank, 0);
    q_norm_weighted_.assign(shape_.q_rank, 0);
    kv_norm_normalized_.assign(head_dim, 0);
    kv_norm_weighted_.assign(head_dim, 0);
    q_a_bf16_.assign(shape_.q_rank, 0);
    qr_bf16_.assign(shape_.q_rank, 0);
    kv_projected_bf16_.assign(head_dim, 0);
    q_bf16_.assign(q_count, 0);
    kv_bf16_.assign(head_dim, 0);
    projected_q_.assign(q_count, 0);
    projected_kv_.assign(head_dim, 0);
    forward_rope_.assign((shape_.heads + 1) * core::kRopeDim, 0);
    inverse_rope_.assign(shape_.heads * core::kRopeDim, 0);
    rotated_q_.assign(q_count, 0);
    rotated_kv_.assign(head_dim, 0);
    kv_codes_.assign(head_dim, 0);
    kv_scales_.assign(head_dim / 32, 0);
    work_current_kv_.assign(head_dim, 0);

    candidates_.assign(candidate_rows_ * head_dim, 0);
    indices_.assign(slots_, 0);
    score_bits_.assign(shape_.heads * slots_, 0);
    exp_bits_.assign(shape_.heads * slots_, 0);
    weight_bf16_.assign(shape_.heads * slots_, 0);
    max_bits_.assign(shape_.heads * blocks_, 0);
    rescale_bits_.assign(shape_.heads * blocks_, 0);
    block_sum_bits_.assign(shape_.heads * blocks_, 0);
    running_sum_bits_.assign(shape_.heads * blocks_, 0);
    numerator_bits_.assign(q_count, 0);
    normalized_bits_.assign(q_count, 0);
    sink_exp_bits_.assign(shape_.heads, 0);
    normalizer_bits_.assign(shape_.heads, 0);
    attention_bf16_.assign(q_count, 0);
    inverse_bf16_.assign(q_count, 0);
    wo_a_accumulator_bits_.assign(middle, 0);
    wo_a_bf16_.assign(middle, 0);
    wo_b_input_codes_.assign(middle, 0);
    wo_b_input_scales_.assign(middle / 32, 0);
    wo_b_result_bf16_.assign(shape_.d, 0);
    hidden_bf16_.assign(shape_.d, 0);
    residual_.assign(core::kMhcCopies * shape_.d, 0);
    current_kv_.assign(head_dim, 0);
    attention_residual_.assign(core::kMhcCopies * shape_.d, 0);

    state_.next_position = 0;
    state_.swa_bf16 = swa_;
  }

  EncoderReuseStorage(const EncoderReuseStorage&) = delete;
  EncoderReuseStorage& operator=(const EncoderReuseStorage&) = delete;
  EncoderReuseStorage(EncoderReuseStorage&&) = delete;
  EncoderReuseStorage& operator=(EncoderReuseStorage&&) = delete;

  Ratio2ReuseBlockWorkspace view(core::FfnWorkspace ffn) {
    Ratio2ReuseBlockWorkspace work{};
    work.pre.collapsed_bits = pre_bits_;
    work.norm.normalized_bits = norm_normalized_;
    work.norm.weighted_bits = norm_weighted_;
    work.post.expanded_bits = post_expanded_;
    work.post.mixed_bits = post_mixed_;
    work.post.merged_bits = post_merged_;
    work.collapsed_bf16 = collapsed_;
    work.normalized_bf16 = normalized_;
    work.attention = attention_workspace();
    work.attention_hidden_bf16 = attention_hidden_;
    work.current_kv_bf16 = work_current_kv_;
    work.ffn = ffn;
    work.attention_residual_bf16 = attention_residual_;
    return work;
  }

  Ratio2ReuseBlockBuffers out() { return {residual_, current_kv_}; }

  Ratio2ReuseBlockState& state() { return state_; }
  const Ratio2ReuseBlockState& state() const { return state_; }
  std::uint32_t& position() { return state_.next_position; }
  std::uint32_t position() const { return state_.next_position; }
  std::span<std::uint16_t> window() { return swa_; }
  std::span<const std::uint16_t> window() const { return swa_; }
  std::span<const std::uint16_t> residual() const { return residual_; }
  std::span<const std::uint16_t> current_kv() const { return current_kv_; }
  std::span<const std::uint16_t> collapsed() const { return collapsed_; }
  std::span<const std::uint16_t> normalized() const { return normalized_; }
  std::size_t local_window_rows(std::uint32_t position) const {
    return std::min<std::size_t>(position,
                                 attn::kCompressedAttentionWindow - 1);
  }
  void reset_state() noexcept {
    state_.next_position = 0;
    std::fill(swa_.begin(), swa_.end(), std::uint16_t{0});
  }

 private:
  attn::ReuseCompressedAttentionWorkspace attention_workspace() {
    attn::ReuseCompressedAttentionWorkspace work{};
    work.projection.q_a_linear = {q_a_codes_, q_a_scales_};
    work.projection.q_b_linear = {q_b_codes_, q_b_scales_};
    work.projection.kv_linear = {kv_linear_codes_, kv_linear_scales_};
    work.projection.q_norm = {q_norm_normalized_, q_norm_weighted_};
    work.projection.kv_norm = {kv_norm_normalized_, kv_norm_weighted_};
    work.projection.q_a_bf16 = q_a_bf16_;
    work.projection.qr_bf16 = qr_bf16_;
    work.projection.kv_projected_bf16 = kv_projected_bf16_;
    work.projection.q_bf16 = q_bf16_;
    work.projection.kv_bf16 = kv_bf16_;
    work.projected_q_bf16 = projected_q_;
    work.projected_kv_bf16 = projected_kv_;
    work.forward_rope.rotated_bits = forward_rope_;
    work.inverse_rope.rotated_bits = inverse_rope_;
    work.rotated_q_bf16 = rotated_q_;
    work.rotated_kv_bf16 = rotated_kv_;
    work.kv_codes = kv_codes_;
    work.kv_scales = kv_scales_;
    work.candidates_bf16 = candidates_;
    work.indices = indices_;
    work.attention = {score_bits_,       exp_bits_,
                      weight_bf16_,      max_bits_,
                      rescale_bits_,     block_sum_bits_,
                      running_sum_bits_, numerator_bits_,
                      normalized_bits_,  sink_exp_bits_,
                      normalizer_bits_};
    work.attention_bf16 = attention_bf16_;
    work.inverse_bf16 = inverse_bf16_;
    work.output_projection.wo_a.accumulator_bits = wo_a_accumulator_bits_;
    work.output_projection.wo_a_bf16 = wo_a_bf16_;
    work.output_projection.wo_b.input_codes = wo_b_input_codes_;
    work.output_projection.wo_b.input_scales = wo_b_input_scales_;
    work.output_projection.result_bf16 = wo_b_result_bf16_;
    return work;
  }

  attn::detail::ReuseCompressedAttentionShape shape_;
  Ratio2ReuseBlockState state_{};
  std::size_t capacity_, candidate_rows_, slots_, blocks_;

  std::vector<std::uint16_t> swa_;
  std::vector<std::uint32_t> pre_bits_, norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_, attention_hidden_;
  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_,
      kv_linear_codes_, kv_linear_scales_, kv_codes_, kv_scales_;
  std::vector<std::uint32_t> q_norm_normalized_, q_norm_weighted_,
      kv_norm_normalized_, kv_norm_weighted_;
  std::vector<std::uint16_t> q_a_bf16_, qr_bf16_, kv_projected_bf16_, q_bf16_,
      kv_bf16_, projected_q_, projected_kv_, rotated_q_, rotated_kv_,
      work_current_kv_;
  std::vector<std::uint32_t> forward_rope_, inverse_rope_;
  std::vector<std::uint16_t> candidates_;
  std::vector<std::int32_t> indices_;
  std::vector<std::uint32_t> score_bits_, exp_bits_, max_bits_, rescale_bits_,
      block_sum_bits_, running_sum_bits_, numerator_bits_, normalized_bits_,
      sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> weight_bf16_, attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> wo_b_result_bf16_, hidden_bf16_;
  std::vector<std::uint16_t> residual_, current_kv_, attention_residual_;
};

}  // namespace df::block::detail
