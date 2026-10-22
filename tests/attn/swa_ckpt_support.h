#pragma once

#include "df/attn/swa_attention.h"
#include "swa_attention_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0042 checkpoint executor storage owner. It borrows every real-weight payload
// from the caller's mapped files and allocates only the production workspaces,
// so weights are never copied. Capacities follow docs/SWA_ATTENTION.md §5.1.
namespace df::test::swa_ckpt {

struct Shape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
};

class Workspace {
 public:
  Workspace(Shape shape, std::uint32_t position)
      : shape_(shape), position_(position),
        q_count_(shape.heads * shape.head_dim),
        middle_(shape.groups * shape.o_rank),
        history_rows_(position == 0 ? 0
                                    : std::min<std::size_t>(position, df::attn::kSwaWindow - 1)),
        rows_(history_rows_ + 1),
        slots_(position == 0 ? 1 : df::attn::kSwaWindow),
        blocks_(slots_ / df::attn::kAttentionBlock +
                (slots_ % df::attn::kAttentionBlock != 0)),
        q_a_codes_(shape.d), q_a_scales_(shape.d / 32),
        q_b_codes_(shape.q_rank), q_b_scales_(shape.q_rank / 32),
        kv_linear_codes_(shape.d), kv_linear_scales_(shape.d / 32),
        q_norm_normalized_(shape.q_rank), q_norm_weighted_(shape.q_rank),
        kv_norm_normalized_(shape.head_dim), kv_norm_weighted_(shape.head_dim),
        q_a_bf16_(shape.q_rank), qr_bf16_(shape.q_rank),
        kv_projected_bf16_(shape.head_dim), q_bf16_(q_count_), kv_bf16_(shape.head_dim),
        projected_q_bf16_(q_count_), projected_kv_bf16_(shape.head_dim),
        forward_rope_bits_((shape.heads + 1) * df::core::kRopeDim),
        inverse_rope_bits_(shape.heads * df::core::kRopeDim),
        rotated_q_bf16_(q_count_), rotated_kv_bf16_(shape.head_dim),
        kv_codes_(shape.head_dim), kv_scales_(shape.head_dim / 32),
        current_kv_bf16_(shape.head_dim), window_bf16_(rows_ * shape.head_dim),
        indices_(slots_), score_bits_(shape.heads * slots_),
        exp_bits_(shape.heads * slots_), weight_bf16_(shape.heads * slots_),
        max_bits_(shape.heads * blocks_), rescale_bits_(shape.heads * blocks_),
        block_sum_bits_(shape.heads * blocks_), running_sum_bits_(shape.heads * blocks_),
        numerator_bits_(q_count_), normalized_bits_(q_count_),
        sink_exp_bits_(shape.heads), normalizer_bits_(shape.heads),
        attention_bf16_(q_count_), inverse_bf16_(q_count_),
        wo_a_accumulator_bits_(middle_), wo_a_bf16_(middle_),
        wo_b_input_codes_(middle_), wo_b_input_scales_(middle_ / 32),
        result_bf16_(shape.d), hidden_bf16_(shape.d),
        t_projected_q_bf16_(q_count_), t_projected_kv_bf16_(shape.head_dim),
        t_rotated_q_bf16_(q_count_), t_rotated_kv_bf16_(shape.head_dim),
        t_kv_codes_(shape.head_dim), t_kv_scales_(shape.head_dim / 32),
        t_window_bf16_(rows_ * shape.head_dim), t_indices_(slots_),
        t_attention_bf16_(q_count_), t_inverse_bf16_(q_count_) {}

  const Shape& shape() const { return shape_; }
  std::uint32_t position() const { return position_; }
  std::size_t history_rows() const { return history_rows_; }
  std::size_t rows() const { return rows_; }
  std::size_t slots() const { return slots_; }
  std::size_t blocks() const { return blocks_; }
  std::size_t q_count() const { return q_count_; }
  std::size_t middle() const { return middle_; }

  df::attn::SwaAttentionWorkspace view() {
    df::attn::SwaAttentionWorkspace work{};
    work.projection = {
        {{q_a_codes_.data(), q_a_codes_.size()},
         {q_a_scales_.data(), q_a_scales_.size()}},
        {{q_b_codes_.data(), q_b_codes_.size()},
         {q_b_scales_.data(), q_b_scales_.size()}},
        {{kv_linear_codes_.data(), kv_linear_codes_.size()},
         {kv_linear_scales_.data(), kv_linear_scales_.size()}},
        {{q_norm_normalized_.data(), q_norm_normalized_.size()},
         {q_norm_weighted_.data(), q_norm_weighted_.size()}},
        {{kv_norm_normalized_.data(), kv_norm_normalized_.size()},
         {kv_norm_weighted_.data(), kv_norm_weighted_.size()}},
        {q_a_bf16_.data(), q_a_bf16_.size()},
        {qr_bf16_.data(), qr_bf16_.size()},
        {kv_projected_bf16_.data(), kv_projected_bf16_.size()},
        {q_bf16_.data(), q_bf16_.size()},
        {kv_bf16_.data(), kv_bf16_.size()}};
    work.projected_q_bf16 = {projected_q_bf16_.data(), projected_q_bf16_.size()};
    work.projected_kv_bf16 = {projected_kv_bf16_.data(), projected_kv_bf16_.size()};
    work.forward_rope.rotated_bits = {forward_rope_bits_.data(),
                                      forward_rope_bits_.size()};
    work.inverse_rope.rotated_bits = {inverse_rope_bits_.data(),
                                      inverse_rope_bits_.size()};
    work.rotated_q_bf16 = {rotated_q_bf16_.data(), rotated_q_bf16_.size()};
    work.rotated_kv_bf16 = {rotated_kv_bf16_.data(), rotated_kv_bf16_.size()};
    work.kv_codes = {kv_codes_.data(), kv_codes_.size()};
    work.kv_scales = {kv_scales_.data(), kv_scales_.size()};
    work.current_kv_bf16 = {current_kv_bf16_.data(), current_kv_bf16_.size()};
    work.window_bf16 = {window_bf16_.data(), window_bf16_.size()};
    work.indices = {indices_.data(), indices_.size()};
    work.attention = {
        {score_bits_.data(), score_bits_.size()},
        {exp_bits_.data(), exp_bits_.size()},
        {weight_bf16_.data(), weight_bf16_.size()},
        {max_bits_.data(), max_bits_.size()},
        {rescale_bits_.data(), rescale_bits_.size()},
        {block_sum_bits_.data(), block_sum_bits_.size()},
        {running_sum_bits_.data(), running_sum_bits_.size()},
        {numerator_bits_.data(), numerator_bits_.size()},
        {normalized_bits_.data(), normalized_bits_.size()},
        {sink_exp_bits_.data(), sink_exp_bits_.size()},
        {normalizer_bits_.data(), normalizer_bits_.size()}};
    work.attention_bf16 = {attention_bf16_.data(), attention_bf16_.size()};
    work.inverse_bf16 = {inverse_bf16_.data(), inverse_bf16_.size()};
    work.output_projection = {
        {{wo_a_accumulator_bits_.data(), wo_a_accumulator_bits_.size()}},
        {wo_a_bf16_.data(), wo_a_bf16_.size()},
        {{wo_b_input_codes_.data(), wo_b_input_codes_.size()},
         {wo_b_input_scales_.data(), wo_b_input_scales_.size()}},
        {result_bf16_.data(), result_bf16_.size()}};
    work.hidden_bf16 = {hidden_bf16_.data(), hidden_bf16_.size()};
    return work;
  }

  df::attn::detail::SwaAttentionTrace trace() {
    return {{t_projected_q_bf16_.data(), t_projected_q_bf16_.size()},
            {t_projected_kv_bf16_.data(), t_projected_kv_bf16_.size()},
            {t_rotated_q_bf16_.data(), t_rotated_q_bf16_.size()},
            {t_rotated_kv_bf16_.data(), t_rotated_kv_bf16_.size()},
            {t_kv_codes_.data(), t_kv_codes_.size()},
            {t_kv_scales_.data(), t_kv_scales_.size()},
            {t_window_bf16_.data(), t_window_bf16_.size()},
            {t_indices_.data(), t_indices_.size()},
            {t_attention_bf16_.data(), t_attention_bf16_.size()},
            {t_inverse_bf16_.data(), t_inverse_bf16_.size()}};
  }

  std::span<std::uint16_t> hidden_prefix() { return {hidden_bf16_.data(), shape_.d}; }
  std::span<std::uint16_t> current_prefix() {
    return {current_kv_bf16_.data(), shape_.head_dim};
  }
  std::span<std::uint16_t> hidden_span() { return hidden_bf16_; }
  std::span<std::uint16_t> current_span() { return current_kv_bf16_; }
  std::span<const std::uint16_t> window_span() const { return window_bf16_; }
  std::span<const std::int32_t> index_span() const { return indices_; }
  std::span<const std::uint16_t> trace_window_span() const { return t_window_bf16_; }
  std::span<const std::int32_t> trace_index_span() const { return t_indices_; }

  const std::vector<std::uint16_t>& t_projected_q() const { return t_projected_q_bf16_; }
  const std::vector<std::uint16_t>& t_projected_kv() const { return t_projected_kv_bf16_; }
  const std::vector<std::uint16_t>& t_rotated_q() const { return t_rotated_q_bf16_; }
  const std::vector<std::uint16_t>& t_rotated_kv() const { return t_rotated_kv_bf16_; }
  const std::vector<std::uint8_t>& t_kv_codes() const { return t_kv_codes_; }
  const std::vector<std::uint8_t>& t_kv_scales() const { return t_kv_scales_; }
  const std::vector<std::uint16_t>& t_attention() const { return t_attention_bf16_; }
  const std::vector<std::uint16_t>& t_inverse() const { return t_inverse_bf16_; }

 private:
  Shape shape_;
  std::uint32_t position_;
  std::size_t q_count_, middle_, history_rows_, rows_, slots_, blocks_;
  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_;
  std::vector<std::uint8_t> kv_linear_codes_, kv_linear_scales_;
  std::vector<std::uint32_t> q_norm_normalized_, q_norm_weighted_;
  std::vector<std::uint32_t> kv_norm_normalized_, kv_norm_weighted_;
  std::vector<std::uint16_t> q_a_bf16_, qr_bf16_, kv_projected_bf16_, q_bf16_, kv_bf16_;
  std::vector<std::uint16_t> projected_q_bf16_, projected_kv_bf16_;
  std::vector<std::uint32_t> forward_rope_bits_, inverse_rope_bits_;
  std::vector<std::uint16_t> rotated_q_bf16_, rotated_kv_bf16_;
  std::vector<std::uint8_t> kv_codes_, kv_scales_;
  std::vector<std::uint16_t> current_kv_bf16_, window_bf16_;
  std::vector<std::int32_t> indices_;
  std::vector<std::uint32_t> score_bits_, exp_bits_;
  std::vector<std::uint16_t> weight_bf16_;
  std::vector<std::uint32_t> max_bits_, rescale_bits_, block_sum_bits_, running_sum_bits_;
  std::vector<std::uint32_t> numerator_bits_, normalized_bits_;
  std::vector<std::uint32_t> sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> result_bf16_, hidden_bf16_;
  std::vector<std::uint16_t> t_projected_q_bf16_, t_projected_kv_bf16_;
  std::vector<std::uint16_t> t_rotated_q_bf16_, t_rotated_kv_bf16_;
  std::vector<std::uint8_t> t_kv_codes_, t_kv_scales_;
  std::vector<std::uint16_t> t_window_bf16_;
  std::vector<std::int32_t> t_indices_;
  std::vector<std::uint16_t> t_attention_bf16_, t_inverse_bf16_;
};

}  // namespace df::test::swa_ckpt
