#pragma once

#include "df/core/ffn.h"

#include "../attn/ratio1_attention_detail.h"
#include "../attn/ratio1_attention_sublayer.h"
#include "../attn/ratio1_reuse_attention_sublayer.h"
#include "reindex_block.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Decoder state and workspaces. Views borrow the owning vectors; owners cannot
// be copied or moved.
namespace df::block::detail {

namespace attn = df::attn;
namespace core = df::core;

using Shape = attn::detail::Ratio1AttentionShape;

inline std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

// Capacities derived from the fixed model shape and the greatest number of rows
// the session will step. selected_rows and candidate_blocks are the component
// caps; index_blocks stays the uncapped row grid used by the indexer scores.
struct StorageGeometry {
  std::size_t d, q_rank, heads, head_dim, q_count, index_width, middle;
  std::size_t selected_rows, index_blocks, candidate_blocks;
  std::size_t source_rows, candidate_rows, slots, attention_blocks;
  std::size_t window_rows;
};

inline StorageGeometry storage_geometry(const Shape& shape,
                                        std::size_t capacity) {
  assert(capacity > 0);
  assert(shape.d != 0 && shape.q_rank != 0 && shape.heads != 0 &&
         shape.head_dim != 0 && shape.groups != 0 && shape.o_rank != 0 &&
         shape.index_heads != 0 && shape.index_head_dim != 0);
  const std::size_t q_count = shape.heads * shape.head_dim;
  StorageGeometry size{};
  size.d = shape.d;
  size.q_rank = shape.q_rank;
  size.heads = shape.heads;
  size.head_dim = shape.head_dim;
  size.q_count = q_count;
  size.index_width = shape.index_heads * shape.index_head_dim;
  size.middle = shape.groups * shape.o_rank;
  size.selected_rows = std::min(attn::kRatio1AttentionTopk, capacity);
  size.index_blocks = div_ceil(capacity, attn::kCandidateBlockSize);
  size.candidate_blocks = std::min(attn::kCandidateTopkBlocks, size.index_blocks);
  size.source_rows = std::min(capacity, attn::kRatio1AttentionWindow);
  size.candidate_rows = size.source_rows + size.selected_rows;
  size.slots = (capacity == 1 ? 1 : attn::kRatio1AttentionWindow) +
               size.selected_rows;
  size.attention_blocks = div_ceil(size.slots, attn::kAttentionBlock);
  size.window_rows = std::min(capacity, attn::kRatio1AttentionWindow - 1);
  return size;
}

// Full-layer history, local window and attention workspace.
class FullStorage {
 public:
  FullStorage(Shape shape, std::size_t capacity)
      : shape_(shape), capacity_(capacity) {
    const StorageGeometry size = storage_geometry(shape_, capacity_);
    const std::size_t main_packed = shape_.head_dim / 2;
    const std::size_t main_scales = shape_.head_dim / 16;
    const std::size_t index_packed = shape_.index_head_dim / 2;
    const std::size_t index_scales = shape_.index_head_dim / 32;

    main_packed_.assign(capacity_ * main_packed, 0);
    main_scales_.assign(capacity_ * main_scales, 0);
    index_packed_.assign(capacity_ * index_packed, 0);
    index_scales_.assign(capacity_ * index_scales, 0);
    swa_.assign(size.window_rows * shape_.head_dim, 0);

    pre_collapsed_.assign(size.d, 0);
    norm_normalized_.assign(size.d, 0);
    norm_weighted_.assign(size.d, 0);
    post_expanded_.assign(core::kMhcCopies * size.d, 0);
    post_mixed_.assign(core::kMhcCopies * size.d, 0);
    post_merged_.assign(core::kMhcCopies * size.d, 0);
    collapsed_.assign(size.d, 0);
    normalized_.assign(size.d, 0);

    kv_projection_bits_.assign(size.head_dim, 0);
    kv_index_projection_bits_.assign(shape_.index_head_dim, 0);
    kv_norm_normalized_.assign(size.head_dim, 0);
    kv_norm_weighted_.assign(size.head_dim, 0);
    kv_index_norm_normalized_.assign(shape_.index_head_dim, 0);
    kv_index_norm_weighted_.assign(shape_.index_head_dim, 0);
    kv_index_rope_bits_.assign(core::kRopeDim, 0);
    kv_main_rope_bits_.assign(core::kRopeDim, 0);
    kv_projected_.assign(size.head_dim, 0);
    kv_latent_.assign(size.head_dim, 0);
    kv_index_projected_.assign(shape_.index_head_dim, 0);
    kv_index_normalized_.assign(shape_.index_head_dim, 0);
    kv_index_rotated_.assign(shape_.index_head_dim, 0);
    kv_main_rotated_.assign(size.head_dim, 0);
    kv_staged_main_packed_.assign(main_packed, 0);
    kv_staged_main_scales_.assign(main_scales, 0);
    kv_staged_index_packed_.assign(index_packed, 0);
    kv_staged_index_scales_.assign(index_scales, 0);
    new_main_packed_.assign(main_packed, 0);
    new_main_scales_.assign(main_scales, 0);
    new_index_packed_.assign(index_packed, 0);
    new_index_scales_.assign(index_scales, 0);

    q_a_codes_.assign(size.d, 0);
    q_a_scales_.assign(size.d / 32, 0);
    q_b_codes_.assign(size.q_rank, 0);
    q_b_scales_.assign(size.q_rank / 32, 0);
    kv_linear_codes_.assign(size.d, 0);
    kv_linear_scales_.assign(size.d / 32, 0);
    q_norm_normalized_.assign(size.q_rank, 0);
    q_norm_weighted_.assign(size.q_rank, 0);
    kv_norm_normalized_linear_.assign(size.head_dim, 0);
    kv_norm_weighted_linear_.assign(size.head_dim, 0);
    q_a_bf16_.assign(size.q_rank, 0);
    proj_qr_bf16_.assign(size.q_rank, 0);
    kv_projected_bf16_.assign(size.head_dim, 0);
    q_bf16_.assign(size.q_count, 0);
    kv_bf16_.assign(size.head_dim, 0);

    qr_bf16_.assign(size.q_rank, 0);
    projected_q_.assign(size.q_count, 0);
    projected_kv_.assign(size.head_dim, 0);
    forward_rope_bits_.assign((size.heads + 1) * core::kRopeDim, 0);
    inverse_rope_bits_.assign(size.heads * core::kRopeDim, 0);
    rotated_q_.assign(size.q_count, 0);
    rotated_kv_.assign(size.head_dim, 0);
    kv_codes_.assign(size.head_dim, 0);
    kv_scales_.assign(size.head_dim / 32, 0);
    current_kv_.assign(size.head_dim, 0);

    index_q_codes_.assign(size.q_rank, 0);
    index_q_scales_.assign(size.q_rank / 32, 0);
    index_weights_accumulator_.assign(shape_.index_heads, 0);
    index_q_rope_bits_.assign(core::kRopeDim, 0);
    index_q_projected_.assign(size.index_width, 0);
    index_q_rotated_.assign(size.index_width, 0);
    index_q_reconstructed_.assign(size.index_width, 0);
    index_q_packed_.assign(size.index_width / 2, 0);
    index_q_scales_packed_.assign(size.index_width / 32, 0);
    index_weights_projected_.assign(shape_.index_heads, 0);
    index_weights_scaled_.assign(shape_.index_heads, 0);
    index_k_row_.assign(shape_.index_head_dim, 0);
    index_score_.assign(capacity_, 0);
    index_selected_.assign(size.selected_rows, 0);
    index_block_score_.assign(size.index_blocks, 0);
    index_candidate_blocks_.assign(size.candidate_blocks, 0);

    selected_.assign(size.selected_rows, 0);
    candidate_blocks_.assign(size.candidate_blocks, 0);
    candidates_.assign(size.candidate_rows * size.head_dim, 0);
    indices_.assign(size.slots, 0);

    score_bits_.assign(size.heads * size.slots, 0);
    exp_bits_.assign(size.heads * size.slots, 0);
    weight_bf16_.assign(size.heads * size.slots, 0);
    max_bits_.assign(size.heads * size.attention_blocks, 0);
    rescale_bits_.assign(size.heads * size.attention_blocks, 0);
    block_sum_bits_.assign(size.heads * size.attention_blocks, 0);
    running_sum_bits_.assign(size.heads * size.attention_blocks, 0);
    numerator_bits_.assign(size.q_count, 0);
    normalized_bits_.assign(size.q_count, 0);
    sink_exp_bits_.assign(size.heads, 0);
    normalizer_bits_.assign(size.heads, 0);
    attention_bf16_.assign(size.q_count, 0);
    inverse_bf16_.assign(size.q_count, 0);

    wo_a_accumulator_bits_.assign(size.middle, 0);
    wo_a_bf16_.assign(size.middle, 0);
    wo_b_input_codes_.assign(size.middle, 0);
    wo_b_input_scales_.assign(size.middle / 32, 0);
    wo_b_result_bf16_.assign(size.d, 0);
    hidden_bf16_.assign(size.d, 0);

    staged_hidden_.assign(size.d, 0);
    staged_current_kv_.assign(size.head_dim, 0);
    staged_selected_.assign(size.selected_rows, 0);
    staged_candidate_blocks_.assign(size.candidate_blocks, 0);

    state_.next_position = 0;
    state_.compressed = {main_packed_, main_scales_, index_packed_,
                         index_scales_};
    state_.swa_bf16 = swa_;
  }

  FullStorage(const FullStorage&) = delete;
  FullStorage& operator=(const FullStorage&) = delete;
  FullStorage(FullStorage&&) = delete;
  FullStorage& operator=(FullStorage&&) = delete;

  attn::Ratio1AttentionSublayerWorkspace view() {
    attn::Ratio1AttentionSublayerWorkspace work{};
    work.pre.collapsed_bits = pre_collapsed_;
    work.norm.normalized_bits = norm_normalized_;
    work.norm.weighted_bits = norm_weighted_;
    work.post.expanded_bits = post_expanded_;
    work.post.mixed_bits = post_mixed_;
    work.post.merged_bits = post_merged_;
    work.collapsed_bf16 = collapsed_;
    work.normalized_bf16 = normalized_;

    work.attention.kv = kv_workspace();
    work.attention.attention = attention_workspace();
    work.attention.new_rows = {new_main_packed_, new_main_scales_,
                               new_index_packed_, new_index_scales_};
    work.attention.staged = {staged_hidden_, staged_current_kv_,
                             staged_selected_, staged_candidate_blocks_};
    return work;
  }

  attn::Ratio1AttentionRuntimeState& state() { return state_; }
  const attn::Ratio1AttentionRuntimeState& state() const { return state_; }

  // Capacity-sized main rows, trimmed to the committed visible rows so the
  // Reuse layers see the same history the Full layer has appended.
  attn::Ratio1ReuseAttentionSharedHistory shared_history(std::size_t rows) const {
    assert(rows <= capacity_);
    const std::size_t head_dim = shape_.head_dim;
    return {std::span<const std::uint8_t>(main_packed_).first(
                rows * (head_dim / 2)),
            std::span<const std::uint8_t>(main_scales_).first(
                rows * (head_dim / 16))};
  }

  // Reindex reads the same committed main and index prefixes without a copy or
  // a second history.
  attn::ReindexAttentionSharedHistory reindex_shared_history(
      std::size_t rows) const {
    assert(rows <= capacity_);
    const std::size_t head_dim = shape_.head_dim;
    const std::size_t index_head_dim = shape_.index_head_dim;
    return {std::span<const std::uint8_t>(main_packed_).first(
                rows * (head_dim / 2)),
            std::span<const std::uint8_t>(main_scales_).first(
                rows * (head_dim / 16)),
            {std::span<const std::uint8_t>(index_packed_).first(
                 rows * (index_head_dim / 2)),
             std::span<const std::uint8_t>(index_scales_).first(
                 rows * (index_head_dim / 32))}};
  }

  std::size_t capacity() const { return capacity_; }

 private:
  attn::Ratio1KvWorkspace kv_workspace() {
    attn::Ratio1KvWorkspace work{};
    work.projection.accumulator_bits = kv_projection_bits_;
    work.index_projection.accumulator_bits = kv_index_projection_bits_;
    work.norm.normalized_bits = kv_norm_normalized_;
    work.norm.weighted_bits = kv_norm_weighted_;
    work.index_norm.normalized_bits = kv_index_norm_normalized_;
    work.index_norm.weighted_bits = kv_index_norm_weighted_;
    work.index_rope.rotated_bits = kv_index_rope_bits_;
    work.main_rope.rotated_bits = kv_main_rope_bits_;
    work.projected_bf16 = kv_projected_;
    work.latent_bf16 = kv_latent_;
    work.index_projected_bf16 = kv_index_projected_;
    work.index_normalized_bf16 = kv_index_normalized_;
    work.index_rotated_bf16 = kv_index_rotated_;
    work.main_rotated_bf16 = kv_main_rotated_;
    work.staged = {kv_staged_main_packed_, kv_staged_main_scales_,
                   kv_staged_index_packed_, kv_staged_index_scales_};
    return work;
  }

  attn::Ratio1AttentionWorkspace attention_workspace() {
    attn::Ratio1AttentionWorkspace work{};
    work.projection.q_a_linear = {q_a_codes_, q_a_scales_};
    work.projection.q_b_linear = {q_b_codes_, q_b_scales_};
    work.projection.kv_linear = {kv_linear_codes_, kv_linear_scales_};
    work.projection.q_norm = {q_norm_normalized_, q_norm_weighted_};
    work.projection.kv_norm = {kv_norm_normalized_linear_,
                               kv_norm_weighted_linear_};
    work.projection.q_a_bf16 = q_a_bf16_;
    work.projection.qr_bf16 = proj_qr_bf16_;
    work.projection.kv_projected_bf16 = kv_projected_bf16_;
    work.projection.q_bf16 = q_bf16_;
    work.projection.kv_bf16 = kv_bf16_;
    work.qr_bf16 = qr_bf16_;
    work.projected_q_bf16 = projected_q_;
    work.projected_kv_bf16 = projected_kv_;
    work.forward_rope.rotated_bits = forward_rope_bits_;
    work.inverse_rope.rotated_bits = inverse_rope_bits_;
    work.rotated_q_bf16 = rotated_q_;
    work.rotated_kv_bf16 = rotated_kv_;
    work.kv_codes = kv_codes_;
    work.kv_scales = kv_scales_;
    work.current_kv_bf16 = current_kv_;
    work.indexer.indexer.q_projection = {index_q_codes_, index_q_scales_};
    work.indexer.indexer.weights_projection.accumulator_bits =
        index_weights_accumulator_;
    work.indexer.indexer.q_rope.rotated_bits = index_q_rope_bits_;
    work.indexer.indexer.q_projected_bf16 = index_q_projected_;
    work.indexer.indexer.q_rotated_bf16 = index_q_rotated_;
    work.indexer.indexer.q_reconstructed_bf16 = index_q_reconstructed_;
    work.indexer.indexer.q_packed = index_q_packed_;
    work.indexer.indexer.q_scales = index_q_scales_packed_;
    work.indexer.indexer.weights_projected_bf16 = index_weights_projected_;
    work.indexer.indexer.weights_scaled_bf16 = index_weights_scaled_;
    work.indexer.indexer.k_row_bf16 = index_k_row_;
    work.indexer.indexer.score_bf16 = index_score_;
    work.indexer.indexer.selected = index_selected_;
    work.indexer.block_score_bf16 = index_block_score_;
    work.indexer.candidate_blocks = index_candidate_blocks_;
    work.selected = selected_;
    work.candidate_blocks = candidate_blocks_;
    work.candidates_bf16 = candidates_;
    work.indices = indices_;
    work.attention.score_bits = score_bits_;
    work.attention.exp_bits = exp_bits_;
    work.attention.weight_bf16 = weight_bf16_;
    work.attention.max_bits = max_bits_;
    work.attention.rescale_bits = rescale_bits_;
    work.attention.block_sum_bits = block_sum_bits_;
    work.attention.running_sum_bits = running_sum_bits_;
    work.attention.numerator_bits = numerator_bits_;
    work.attention.normalized_bits = normalized_bits_;
    work.attention.sink_exp_bits = sink_exp_bits_;
    work.attention.normalizer_bits = normalizer_bits_;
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

  Shape shape_;
  std::size_t capacity_;

  // Full state: capacity compressed rows and a 127-row local window.
  std::vector<std::uint8_t> main_packed_, main_scales_, index_packed_,
      index_scales_;
  std::vector<std::uint16_t> swa_;
  attn::Ratio1AttentionRuntimeState state_{};

  // Outer sublayer workspace and the KV runtime workspace.
  std::vector<std::uint32_t> pre_collapsed_, norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_;
  std::vector<std::uint32_t> kv_projection_bits_, kv_index_projection_bits_;
  std::vector<std::uint32_t> kv_norm_normalized_, kv_norm_weighted_;
  std::vector<std::uint32_t> kv_index_norm_normalized_, kv_index_norm_weighted_;
  std::vector<std::uint32_t> kv_index_rope_bits_, kv_main_rope_bits_;
  std::vector<std::uint16_t> kv_projected_, kv_latent_;
  std::vector<std::uint16_t> kv_index_projected_, kv_index_normalized_;
  std::vector<std::uint16_t> kv_index_rotated_, kv_main_rotated_;
  std::vector<std::uint8_t> kv_staged_main_packed_, kv_staged_main_scales_,
      kv_staged_index_packed_, kv_staged_index_scales_;
  std::vector<std::uint8_t> new_main_packed_, new_main_scales_,
      new_index_packed_, new_index_scales_;

  // Attention projection and consume workspace.
  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_,
      kv_linear_codes_, kv_linear_scales_;
  std::vector<std::uint32_t> q_norm_normalized_, q_norm_weighted_,
      kv_norm_normalized_linear_, kv_norm_weighted_linear_;
  std::vector<std::uint16_t> q_a_bf16_, proj_qr_bf16_, kv_projected_bf16_,
      q_bf16_, kv_bf16_;
  std::vector<std::uint16_t> qr_bf16_, projected_q_, projected_kv_;
  std::vector<std::uint32_t> forward_rope_bits_, inverse_rope_bits_;
  std::vector<std::uint16_t> rotated_q_, rotated_kv_;
  std::vector<std::uint8_t> kv_codes_, kv_scales_;
  std::vector<std::uint16_t> current_kv_;
  std::vector<std::uint32_t> score_bits_, exp_bits_, max_bits_, rescale_bits_,
      block_sum_bits_, running_sum_bits_, numerator_bits_, normalized_bits_,
      sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> weight_bf16_, attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> wo_b_result_bf16_, hidden_bf16_;
  std::vector<std::uint16_t> candidates_;
  std::vector<std::int32_t> indices_, selected_, candidate_blocks_;

  // Full candidate-indexer workspace.
  std::vector<std::uint8_t> index_q_codes_, index_q_scales_, index_q_packed_,
      index_q_scales_packed_;
  std::vector<std::uint32_t> index_weights_accumulator_, index_q_rope_bits_;
  std::vector<std::uint16_t> index_q_projected_, index_q_rotated_,
      index_q_reconstructed_, index_weights_projected_, index_weights_scaled_,
      index_k_row_, index_score_, index_block_score_;
  std::vector<std::int32_t> index_selected_, index_candidate_blocks_;

  // Runtime staged buffers (the Block seam publishes to session-owned outputs).
  std::vector<std::uint16_t> staged_hidden_, staged_current_kv_;
  std::vector<std::int32_t> staged_selected_, staged_candidate_blocks_;
};

// One Reuse layer. Its window and attention workspace are independent per
// instance; main rows are borrowed from the Full layer through shared_history().
class ReuseStorage {
 public:
  ReuseStorage(Shape shape, std::size_t capacity)
      : shape_(shape), capacity_(capacity) {
    const StorageGeometry size = storage_geometry(shape_, capacity_);

    swa_.assign(size.window_rows * shape_.head_dim, 0);

    pre_collapsed_.assign(size.d, 0);
    norm_normalized_.assign(size.d, 0);
    norm_weighted_.assign(size.d, 0);
    post_expanded_.assign(core::kMhcCopies * size.d, 0);
    post_mixed_.assign(core::kMhcCopies * size.d, 0);
    post_merged_.assign(core::kMhcCopies * size.d, 0);
    collapsed_.assign(size.d, 0);
    normalized_.assign(size.d, 0);

    q_a_codes_.assign(size.d, 0);
    q_a_scales_.assign(size.d / 32, 0);
    q_b_codes_.assign(size.q_rank, 0);
    q_b_scales_.assign(size.q_rank / 32, 0);
    kv_linear_codes_.assign(size.d, 0);
    kv_linear_scales_.assign(size.d / 32, 0);
    q_norm_normalized_.assign(size.q_rank, 0);
    q_norm_weighted_.assign(size.q_rank, 0);
    kv_norm_normalized_.assign(size.head_dim, 0);
    kv_norm_weighted_.assign(size.head_dim, 0);
    q_a_bf16_.assign(size.q_rank, 0);
    proj_qr_bf16_.assign(size.q_rank, 0);
    kv_projected_bf16_.assign(size.head_dim, 0);
    q_bf16_.assign(size.q_count, 0);
    kv_bf16_.assign(size.head_dim, 0);

    projected_q_.assign(size.q_count, 0);
    projected_kv_.assign(size.head_dim, 0);
    forward_rope_bits_.assign((size.heads + 1) * core::kRopeDim, 0);
    inverse_rope_bits_.assign(size.heads * core::kRopeDim, 0);
    rotated_q_.assign(size.q_count, 0);
    rotated_kv_.assign(size.head_dim, 0);
    kv_codes_.assign(size.head_dim, 0);
    kv_scales_.assign(size.head_dim / 32, 0);
    current_kv_.assign(size.head_dim, 0);

    candidates_.assign(size.candidate_rows * size.head_dim, 0);
    indices_.assign(size.slots, 0);

    score_bits_.assign(size.heads * size.slots, 0);
    exp_bits_.assign(size.heads * size.slots, 0);
    weight_bf16_.assign(size.heads * size.slots, 0);
    max_bits_.assign(size.heads * size.attention_blocks, 0);
    rescale_bits_.assign(size.heads * size.attention_blocks, 0);
    block_sum_bits_.assign(size.heads * size.attention_blocks, 0);
    running_sum_bits_.assign(size.heads * size.attention_blocks, 0);
    numerator_bits_.assign(size.q_count, 0);
    normalized_bits_.assign(size.q_count, 0);
    sink_exp_bits_.assign(size.heads, 0);
    normalizer_bits_.assign(size.heads, 0);
    attention_bf16_.assign(size.q_count, 0);
    inverse_bf16_.assign(size.q_count, 0);

    wo_a_accumulator_bits_.assign(size.middle, 0);
    wo_a_bf16_.assign(size.middle, 0);
    wo_b_input_codes_.assign(size.middle, 0);
    wo_b_input_scales_.assign(size.middle / 32, 0);
    wo_b_result_bf16_.assign(size.d, 0);
    hidden_bf16_.assign(size.d, 0);

    state_.next_position = 0;
    state_.swa_bf16 = swa_;
  }

  ReuseStorage(const ReuseStorage&) = delete;
  ReuseStorage& operator=(const ReuseStorage&) = delete;
  ReuseStorage(ReuseStorage&&) = delete;
  ReuseStorage& operator=(ReuseStorage&&) = delete;

  attn::Ratio1ReuseAttentionSublayerWorkspace view() {
    attn::Ratio1ReuseAttentionSublayerWorkspace work{};
    work.pre.collapsed_bits = pre_collapsed_;
    work.norm.normalized_bits = norm_normalized_;
    work.norm.weighted_bits = norm_weighted_;
    work.post.expanded_bits = post_expanded_;
    work.post.mixed_bits = post_mixed_;
    work.post.merged_bits = post_merged_;
    work.collapsed_bf16 = collapsed_;
    work.normalized_bf16 = normalized_;
    work.attention = attention_workspace();
    return work;
  }

  attn::Ratio1ReuseAttentionRuntimeState& state() { return state_; }
  const attn::Ratio1ReuseAttentionRuntimeState& state() const { return state_; }

  std::size_t capacity() const { return capacity_; }

 private:
  attn::Ratio1ReuseAttentionWorkspace attention_workspace() {
    attn::Ratio1ReuseAttentionWorkspace work{};
    work.projection.q_a_linear = {q_a_codes_, q_a_scales_};
    work.projection.q_b_linear = {q_b_codes_, q_b_scales_};
    work.projection.kv_linear = {kv_linear_codes_, kv_linear_scales_};
    work.projection.q_norm = {q_norm_normalized_, q_norm_weighted_};
    work.projection.kv_norm = {kv_norm_normalized_, kv_norm_weighted_};
    work.projection.q_a_bf16 = q_a_bf16_;
    work.projection.qr_bf16 = proj_qr_bf16_;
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
    work.current_kv_bf16 = current_kv_;
    work.candidates_bf16 = candidates_;
    work.indices = indices_;
    work.attention.score_bits = score_bits_;
    work.attention.exp_bits = exp_bits_;
    work.attention.weight_bf16 = weight_bf16_;
    work.attention.max_bits = max_bits_;
    work.attention.rescale_bits = rescale_bits_;
    work.attention.block_sum_bits = block_sum_bits_;
    work.attention.running_sum_bits = running_sum_bits_;
    work.attention.numerator_bits = numerator_bits_;
    work.attention.normalized_bits = normalized_bits_;
    work.attention.sink_exp_bits = sink_exp_bits_;
    work.attention.normalizer_bits = normalizer_bits_;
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

  Shape shape_;
  std::size_t capacity_;

  std::vector<std::uint16_t> swa_;
  attn::Ratio1ReuseAttentionRuntimeState state_{};

  std::vector<std::uint32_t> pre_collapsed_, norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_;
  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_,
      kv_linear_codes_, kv_linear_scales_;
  std::vector<std::uint32_t> q_norm_normalized_, q_norm_weighted_,
      kv_norm_normalized_, kv_norm_weighted_;
  std::vector<std::uint16_t> q_a_bf16_, proj_qr_bf16_, kv_projected_bf16_,
      q_bf16_, kv_bf16_;
  std::vector<std::uint16_t> projected_q_, projected_kv_;
  std::vector<std::uint32_t> forward_rope_bits_, inverse_rope_bits_;
  std::vector<std::uint16_t> rotated_q_, rotated_kv_;
  std::vector<std::uint8_t> kv_codes_, kv_scales_;
  std::vector<std::uint16_t> current_kv_, candidates_;
  std::vector<std::int32_t> indices_;
  std::vector<std::uint32_t> score_bits_, exp_bits_, max_bits_, rescale_bits_,
      block_sum_bits_, running_sum_bits_, numerator_bits_, normalized_bits_,
      sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> weight_bf16_, attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> wo_b_result_bf16_, hidden_bf16_;
};

// One Reindex layer. A Reuse workspace provides the shared projection, sparse
// attention and outer mHC storage; the layer adds only its own progress, the
// local window view and the pooled Indexer query workspace. No Full history or
// Compressor storage is duplicated.
class ReindexStorage {
 public:
  ReindexStorage(Shape shape, std::size_t capacity)
      : common_(shape, capacity) {
    const StorageGeometry size = storage_geometry(shape, capacity);
    const std::size_t selected_rows =
        std::min(attn::kReindexAttentionTopk, capacity);
    const std::size_t pool_slots = std::min(
        capacity, attn::kCandidateTopkBlocks * attn::kCandidateBlockSize);

    qr_.assign(size.q_rank, 0);
    index_q_codes_.assign(size.q_rank, 0);
    index_q_scales_.assign(size.q_rank / 32, 0);
    index_weights_accumulator_.assign(shape.index_heads, 0);
    index_q_rope_bits_.assign(core::kRopeDim, 0);
    index_q_projected_.assign(size.index_width, 0);
    index_q_rotated_.assign(size.index_width, 0);
    index_q_reconstructed_.assign(size.index_width, 0);
    index_q_packed_.assign(size.index_width / 2, 0);
    index_q_scales_packed_.assign(size.index_width / 32, 0);
    index_weights_projected_.assign(shape.index_heads, 0);
    index_weights_scaled_.assign(shape.index_heads, 0);
    index_k_row_.assign(shape.index_head_dim, 0);
    index_pool_score_.assign(pool_slots, 0);
    index_pool_slots_.assign(pool_slots, 0);
    index_selected_.assign(selected_rows, 0);
    selected_.assign(selected_rows, 0);

    state_.next_position = 0;
    state_.swa_bf16 = common_.state().swa_bf16;
    assert(state_.swa_bf16.size() == size.window_rows * shape.head_dim);
  }

  ReindexStorage(const ReindexStorage&) = delete;
  ReindexStorage& operator=(const ReindexStorage&) = delete;
  ReindexStorage(ReindexStorage&&) = delete;
  ReindexStorage& operator=(ReindexStorage&&) = delete;

  attn::ReindexAttentionRuntimeState& state() { return state_; }
  const attn::ReindexAttentionRuntimeState& state() const { return state_; }

  ReindexBlockWorkspace view(core::FfnWorkspace ffn,
                             std::span<std::uint16_t> attention_residual) {
    const attn::Ratio1ReuseAttentionSublayerWorkspace reuse = common_.view();
    ReindexBlockWorkspace work{};
    work.pre = reuse.pre;
    work.norm = reuse.norm;
    work.post = reuse.post;
    work.collapsed_bf16 = reuse.collapsed_bf16;
    work.normalized_bf16 = reuse.normalized_bf16;

    attn::ReindexAttentionWorkspace& attention = work.attention;
    attention.projection = reuse.attention.projection;
    attention.qr_bf16 = qr_;
    attention.projected_q_bf16 = reuse.attention.projected_q_bf16;
    attention.projected_kv_bf16 = reuse.attention.projected_kv_bf16;
    attention.forward_rope = reuse.attention.forward_rope;
    attention.inverse_rope = reuse.attention.inverse_rope;
    attention.rotated_q_bf16 = reuse.attention.rotated_q_bf16;
    attention.rotated_kv_bf16 = reuse.attention.rotated_kv_bf16;
    attention.kv_codes = reuse.attention.kv_codes;
    attention.kv_scales = reuse.attention.kv_scales;
    attention.current_kv_bf16 = reuse.attention.current_kv_bf16;
    attention.indexer = indexer_workspace();
    attention.selected = selected_;
    attention.candidates_bf16 = reuse.attention.candidates_bf16;
    attention.indices = reuse.attention.indices;
    attention.attention = reuse.attention.attention;
    attention.attention_bf16 = reuse.attention.attention_bf16;
    attention.inverse_bf16 = reuse.attention.inverse_bf16;
    attention.output_projection = reuse.attention.output_projection;
    attention.hidden_bf16 = reuse.attention.hidden_bf16;

    work.ffn = ffn;
    work.attention_residual_bf16 = attention_residual;
    return work;
  }

 private:
  attn::ReindexIndexerWorkspace indexer_workspace() {
    attn::ReindexIndexerWorkspace work{};
    work.q_projection = {index_q_codes_, index_q_scales_};
    work.weights_projection = {index_weights_accumulator_};
    work.q_rope = {index_q_rope_bits_};
    work.q_projected_bf16 = index_q_projected_;
    work.q_rotated_bf16 = index_q_rotated_;
    work.q_reconstructed_bf16 = index_q_reconstructed_;
    work.q_packed = index_q_packed_;
    work.q_scales = index_q_scales_packed_;
    work.weights_projected_bf16 = index_weights_projected_;
    work.weights_scaled_bf16 = index_weights_scaled_;
    work.k_row_bf16 = index_k_row_;
    work.pool_score_bf16 = index_pool_score_;
    work.pool_slots = index_pool_slots_;
    work.selected = index_selected_;
    return work;
  }

  ReuseStorage common_;
  attn::ReindexAttentionRuntimeState state_{};

  std::vector<std::uint16_t> qr_;
  std::vector<std::uint8_t> index_q_codes_, index_q_scales_, index_q_packed_,
      index_q_scales_packed_;
  std::vector<std::uint32_t> index_weights_accumulator_, index_q_rope_bits_;
  std::vector<std::uint16_t> index_q_projected_, index_q_rotated_,
      index_q_reconstructed_, index_weights_projected_, index_weights_scaled_,
      index_k_row_, index_pool_score_;
  std::vector<std::int32_t> index_pool_slots_, index_selected_, selected_;
};

// Decoder-wide FFN workspace. Layers run through this one instance in order,
// so each view() borrow is stable for exactly one Block step.
class FfnStorage {
 public:
  FfnStorage(std::size_t experts, std::size_t dim, std::size_t intermediate)
      : experts_(experts), dim_(dim), intermediate_(intermediate) {
    assert(experts_ > 0 && dim_ > 0 && intermediate_ > 0);
    const std::size_t length = core::kMhcCopies * dim_;

    pre_collapsed_.assign(dim_, 0);
    norm_normalized_.assign(dim_, 0);
    norm_weighted_.assign(dim_, 0);
    router_linear_.assign(experts_, 0);
    router_temp_.assign(experts_, 0);
    router_softplus_.assign(experts_, 0);
    router_score_.assign(experts_, 0);
    router_selection_.assign(experts_, 0);
    expert_input_codes_.assign(dim_, 0);
    expert_input_scales_.assign(dim_ / 32, 0);
    expert_gate_.assign(intermediate_, 0);
    expert_up_.assign(intermediate_, 0);
    expert_hidden_.assign(intermediate_, 0);
    expert_hidden_codes_.assign(intermediate_, 0);
    expert_hidden_scales_.assign(intermediate_ / 32, 0);
    expert_output_.assign(dim_, 0);
    accumulator_.assign(dim_, 0);
    shared_input_codes_.assign(dim_, 0);
    shared_input_scales_.assign(dim_ / 32, 0);
    shared_gate_.assign(intermediate_, 0);
    shared_up_.assign(intermediate_, 0);
    shared_hidden_.assign(intermediate_, 0);
    shared_hidden_codes_.assign(intermediate_, 0);
    shared_hidden_scales_.assign(intermediate_ / 32, 0);
    routed_bits_.assign(dim_, 0);
    merged_.assign(dim_, 0);
    shared_output_.assign(dim_, 0);
    post_expanded_.assign(length, 0);
    post_mixed_.assign(length, 0);
    post_merged_.assign(length, 0);
    collapsed_.assign(dim_, 0);
    normalized_.assign(dim_, 0);
    moe_.assign(dim_, 0);
  }

  FfnStorage(const FfnStorage&) = delete;
  FfnStorage& operator=(const FfnStorage&) = delete;
  FfnStorage(FfnStorage&&) = delete;
  FfnStorage& operator=(FfnStorage&&) = delete;

  core::FfnWorkspace view() {
    const core::RouterWorkspace router{
        router_linear_, router_temp_, router_softplus_, router_score_,
        router_selection_};
    const df::quant::ExpertWorkspace expert{
        expert_input_codes_, expert_input_scales_, expert_gate_, expert_up_,
        expert_hidden_, expert_hidden_codes_, expert_hidden_scales_};
    const core::RoutedWorkspace routed{router, expert, expert_output_,
                                       accumulator_};
    const df::quant::SharedExpertWorkspace shared{
        shared_input_codes_, shared_input_scales_, shared_gate_, shared_up_,
        shared_hidden_, shared_hidden_codes_, shared_hidden_scales_};
    return {core::HcPreWorkspace{pre_collapsed_},
            core::RmsNormWorkspace{norm_normalized_, norm_weighted_},
            core::FullMoEWorkspace{routed, shared, routed_bits_,
                                   shared_output_, merged_},
            core::HcPostWorkspace{post_expanded_, post_mixed_, post_merged_},
            collapsed_, normalized_, moe_};
  }

 private:
  std::size_t experts_, dim_, intermediate_;
  std::vector<std::uint32_t> pre_collapsed_, norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> router_linear_, router_temp_, router_softplus_,
      router_score_, router_selection_;
  std::vector<std::uint8_t> expert_input_codes_, expert_input_scales_;
  std::vector<std::uint16_t> expert_gate_, expert_up_, expert_hidden_;
  std::vector<std::uint8_t> expert_hidden_codes_, expert_hidden_scales_;
  std::vector<std::uint16_t> expert_output_;
  std::vector<std::uint32_t> accumulator_;
  std::vector<std::uint8_t> shared_input_codes_, shared_input_scales_;
  std::vector<std::uint16_t> shared_gate_, shared_up_, shared_hidden_;
  std::vector<std::uint8_t> shared_hidden_codes_, shared_hidden_scales_;
  std::vector<std::uint32_t> routed_bits_, merged_;
  std::vector<std::uint16_t> shared_output_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_, moe_;
};

}  // namespace df::block::detail
